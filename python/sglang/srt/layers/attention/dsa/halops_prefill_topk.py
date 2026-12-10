"""When a DSA indexer's ragged prefill top-k runs on HALOps: a config warmed up once at startup, and
a batch whose work, judged from host metadata, beats dense logits + top-k."""

from __future__ import annotations

import functools
import logging
from typing import List, Optional, Tuple

import torch

from sglang.kernels.ops.attention.dsa.litetopk_prefill import (
    halops_indexer_topk_candidate_capacity,
    halops_indexer_topk_unsupported_reason,
    halops_indexer_topk_workspace_bytes,
    warmup_halops_indexer_topk,
)

logger = logging.getLogger(__name__)

# (min rows, min visible scores, min KV per row) by (index-K dtype, heads, top-k): measured on SM100
# replays of ERNIE 5.5 prefill with FlashIndexer's 8 heads; other configs take the untuned default.
_MEASURED_FLOORS = {
    ("fp8", 8, 2048): (3072, 1 << 25, 98304),
    ("mxfp4", 8, 2048): (256, 1 << 23, 0),
}
_DEFAULT_FLOORS = (512, 1 << 25, 0)


@functools.cache
def warm_up_halops_prefill_topk(
    *, qkv_dtype: str, num_heads: int, head_dim: int, topk: int, num_sms: int
) -> bool:
    """Warm HALOps up for one config, once per process; False when it cannot serve the config."""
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
    num_kv_rows: int,
    seq_lens_cpu: torch.Tensor,
    extend_lens_cpu: List[int],
    cp_size: int,
    cp_rank: int,
) -> bool:
    """Whether HALOps beats dense logits + top-k on these ``num_rows`` rows over ``num_kv_rows`` keys."""
    work = _estimate_ragged_work(
        seq_lens_cpu, extend_lens_cpu, num_rows, cp_size=cp_size, cp_rank=cp_rank
    )
    if work is None:
        return False
    visible_scores, request_kv = work
    min_rows, min_scores, min_kv_per_row = _MEASURED_FLOORS.get(
        (qkv_dtype, num_heads, topk), _DEFAULT_FLOORS
    )
    # Every config also wants at least 8 candidate capacities of keys per row.
    min_kv_per_row = max(
        min_kv_per_row, 8 * halops_indexer_topk_candidate_capacity(topk)
    )
    if (
        num_rows < min_rows
        or visible_scores < min_scores
        or request_kv < num_rows * min_kv_per_row
    ):
        return False
    workspace = halops_indexer_topk_workspace_bytes(
        num_rows, num_kv_rows, topk, qkv_dtype=qkv_dtype
    )
    # Never more memory than the fp32 logits it replaces.
    return workspace is not None and workspace < num_rows * num_kv_rows * 4


def _estimate_ragged_work(
    seq_lens_cpu: torch.Tensor,
    extend_lens_cpu: List[int],
    num_rows: int,
    *,
    cp_size: int,
    cp_rank: int,
) -> Optional[Tuple[int, int]]:
    """(keys visible to this rank's rows, KV length summed over them), or None when the
    rows do not add up to ``num_rows``."""
    visible_scores = request_kv = total_rows = q_offset = 0
    for seq_len, extend_len in zip(seq_lens_cpu.tolist(), extend_lens_cpu, strict=True):
        # Prefill CP deals the rows round-robin over the ranks; this rank's first row of the request.
        first = (cp_rank - q_offset) % cp_size
        q_offset += extend_len
        local_rows = max(0, (extend_len - first + cp_size - 1) // cp_size)
        if local_rows == 0:
            continue
        total_rows += local_rows
        request_kv += local_rows * seq_len
        # Row i of the request sees seq_len - extend_len + 1 + i keys.
        last = seq_len - extend_len + 1 + first + (local_rows - 1) * cp_size
        visible_scores += local_rows * (2 * last - (local_rows - 1) * cp_size) // 2
    if total_rows != num_rows:
        return None
    return visible_scores, request_kv
