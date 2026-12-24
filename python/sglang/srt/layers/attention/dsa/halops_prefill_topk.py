from __future__ import annotations

import functools
import logging
from typing import List, Optional, Tuple

import msgspec
import torch

from sglang.kernels.ops.attention.dsa.litetopk_prefill import (
    halops_indexer_topk_candidate_capacity,
    halops_indexer_topk_unsupported_reason,
    halops_indexer_topk_workspace_bytes,
    warmup_halops_indexer_topk,
)

logger = logging.getLogger(__name__)


class _Thresholds(msgspec.Struct, frozen=True, kw_only=True):
    """``max_requests`` None means no cap."""

    min_rows: int
    min_visible_scores: int
    min_kv_per_row: int = 0
    max_requests: Optional[int] = None


# Measured on SM100: the 8-head row, score and KV floors on ERNIE 5.5 FlashIndexer prefill replays,
# the rest on B300 operator timings, where 8 heads mostly lost to dense on multi-request batches.
_MEASURED_THRESHOLDS = {
    ("fp8", 8, 2048): _Thresholds(
        min_rows=3072, min_visible_scores=1 << 25, min_kv_per_row=98304, max_requests=1
    ),
    ("mxfp4", 8, 2048): _Thresholds(
        min_rows=256, min_visible_scores=1 << 23, max_requests=1
    ),
    ("mxfp4", 32, 2048): _Thresholds(min_rows=8192, min_visible_scores=1 << 25),
    ("mxfp4", 64, 2048): _Thresholds(min_rows=8192, min_visible_scores=1 << 25),
}
# Untuned; configs without a measured row take it.
_DEFAULT_THRESHOLDS = _Thresholds(min_rows=512, min_visible_scores=1 << 25)


@functools.cache
def warmup_halops_prefill_topk(
    *, qkv_dtype: str, num_heads: int, head_dim: int, topk: int, num_sms: int
) -> bool:
    """False when HALOps cannot serve the config."""
    config = f"{qkv_dtype} index K, {num_heads} heads, top-{topk}, {num_sms} SMs"
    reason = halops_indexer_topk_unsupported_reason(
        num_heads, head_dim, topk, qkv_dtype=qkv_dtype
    )
    if reason is not None:
        logger.info("HALOps prefill top-k not used for %s: %s", config, reason)
        return False
    try:
        warmup_halops_indexer_topk(
            qkv_dtype=qkv_dtype, num_heads=num_heads, topk=topk, num_sms=num_sms
        )
    except Exception:
        logger.warning(
            "HALOps prefill top-k warmup failed for %s; keeping logits + top-k.",
            config,
            exc_info=True,
        )
        return False
    logger.info("HALOps prefill top-k on for %s.", config)
    return True


def halops_prefill_topk_pays_off(
    *,
    qkv_dtype: str,
    num_heads: int,
    topk: int,
    num_rows: int,
    row_lo: int,
    row_hi: int,
    num_kv_rows: int,
    seq_lens_cpu: torch.Tensor,
    extend_lens_cpu: List[int],
    cp_size: int,
    cp_rank: int,
) -> bool:
    """Whether HALOps should score rows ``[row_lo, row_hi)`` of this rank's ``num_rows``."""
    work = _estimate_ragged_work(
        seq_lens_cpu,
        extend_lens_cpu,
        num_rows,
        cp_size=cp_size,
        cp_rank=cp_rank,
        row_lo=row_lo,
        row_hi=row_hi,
    )
    if work is None:
        return False
    visible_scores, request_kv, num_requests = work
    scored_rows = row_hi - row_lo
    thresholds = _MEASURED_THRESHOLDS.get(
        (qkv_dtype, num_heads, topk), _DEFAULT_THRESHOLDS
    )
    min_kv_per_row = max(
        thresholds.min_kv_per_row, 8 * halops_indexer_topk_candidate_capacity(topk)
    )
    if (
        scored_rows < thresholds.min_rows
        or visible_scores < thresholds.min_visible_scores
        or request_kv < scored_rows * min_kv_per_row
        or (
            thresholds.max_requests is not None
            and num_requests > thresholds.max_requests
        )
    ):
        return False
    workspace = halops_indexer_topk_workspace_bytes(
        scored_rows, num_kv_rows, topk, qkv_dtype=qkv_dtype
    )
    # Never more memory than the fp32 logits it replaces.
    return workspace is not None and workspace < scored_rows * num_kv_rows * 4


def _estimate_ragged_work(
    seq_lens_cpu: torch.Tensor,
    extend_lens_cpu: List[int],
    num_rows: int,
    *,
    cp_size: int,
    cp_rank: int,
    row_lo: int,
    row_hi: int,
) -> Optional[Tuple[int, int, int]]:
    """(keys visible to this rank's rows [row_lo, row_hi), their summed KV length,
    how many requests they come from), or None when the rows miss ``num_rows``."""
    visible_scores = request_kv = num_requests = total_rows = q_offset = 0
    for seq_len, extend_len in zip(seq_lens_cpu.tolist(), extend_lens_cpu, strict=True):
        # Prefill CP deals the rows round-robin over the ranks; this rank's first row of the request.
        first = (cp_rank - q_offset) % cp_size
        q_offset += extend_len
        local_rows = max(0, (extend_len - first + cp_size - 1) // cp_size)
        # [lo, hi): the request's local rows inside this rank's scored rows [row_lo, row_hi).
        lo = max(row_lo - total_rows, 0)
        hi = min(row_hi - total_rows, local_rows)
        total_rows += local_rows
        if hi <= lo:
            continue
        scored = hi - lo
        num_requests += 1
        request_kv += scored * seq_len
        # Local row i of the request sees seq_len - extend_len + 1 + first + i * cp_size keys.
        first_keys = seq_len - extend_len + 1 + first
        visible_scores += scored * first_keys + cp_size * scored * (lo + hi - 1) // 2
    if total_rows != num_rows:
        return None
    return visible_scores, request_kv, num_requests
