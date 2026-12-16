"""SM90 QSA tile-union prefill for Qwen4-35B-A3B at TP1 (16 q / 2 KV heads, head_dim 256,
bf16 KV, 512 4-token blocks + causal tail = 2051 positions per row); any call outside
that contract or the scratch reservation returns None and keeps the Triton path."""

from __future__ import annotations

import logging
import time
from typing import Optional, Tuple

import msgspec
import torch
import torch.nn.functional as F

from sglang.kernels.ops.attention.qsa_prefill.tile_union_sm90 import (
    TileUnionPlan,
    TileUnionScratch,
    qsa_tile_union_prefill_sm90,
    tile_union_batch_plan,
    tile_union_check_tensors,
    tile_union_cute_ready,
    tile_union_scratch,
    tile_union_sm90_precompile,
)

logger = logging.getLogger(__name__)


class QsaSm90PrefillGate(msgspec.Struct, frozen=True):
    enabled: bool
    # Name of the first failed condition, "" when the path is enabled.
    reason: str


def resolve_qsa_sm90_prefill(
    *,
    is_hip: bool,
    device_capability: Tuple[Optional[int], Optional[int]],
    kv_dtype: Optional[torch.dtype],
    kv_quantized: bool,
    kv_head_num: int,
    kv_head_dim: int,
    compress_ratio: int,
    block_topk: int,
    kv_sharded: bool,
    two_batch_overlap: bool,
    deterministic: bool,
    pd_decode_worker: bool,
) -> QsaSm90PrefillGate:
    conditions = [
        # gfx90a also reports capability (9, 0)
        ("cuda_sm90", not is_hip and tuple(device_capability) == (9, 0)),
        ("kv_cache_bf16", kv_dtype == torch.bfloat16 and not kv_quantized),
        ("kv_heads_2_dim_256", kv_head_num == 2 and kv_head_dim == 256),
        ("compress_ratio_4_topk_512", compress_ratio == 4 and block_topk == 512),
        # the prefix lives in the KV-shard scratch, not the pool req_to_token addresses
        ("no_kv_sharding", not kv_sharded),
        # one scratch per device: two micro-batches must not run prefill attention at once
        ("no_two_batch_overlap", not two_batch_overlap),
        # the call's tile count picks the attention kernel, so a row's reduction order
        # would depend on its batch; the Triton prefill is batch-invariant in this mode
        ("not_deterministic", not deterministic),
        # receives prefilled KV and never runs an ordinary extend
        ("not_pd_decode_worker", not pd_decode_worker),
    ]
    reason = next((name for name, ok in conditions if not ok), "")
    return QsaSm90PrefillGate(enabled=not reason, reason=reason)


class QsaSm90Prefill:
    """Per-device scratch shared by every QSA layer and backend; prefill attention is eager
    and stream-ordered on one stream, so no two calls use it at once."""

    def __init__(
        self,
        *,
        max_tokens: int,
        max_requests: int,
        max_context_tokens: int,
        device: torch.device,
    ):
        t0 = time.perf_counter()
        self.scratch: TileUnionScratch = tile_union_scratch(
            max_tokens=max_tokens,
            max_requests=max_requests,
            max_context_tokens=max_context_tokens,
            device=device,
        )
        self.cute_ready = tile_union_cute_ready(self.scratch.bitmap.device)
        variants = tile_union_sm90_precompile(scratch=self.scratch)
        logger.info(
            "QSA SM90 tile-union prefill: %.0f MiB scratch (%d tokens, %d tiles, context %d), "
            "%d kernel variants precompiled in %.1f s, CuTe union attention %s",
            self.scratch.nbytes() / 2**20,
            max_tokens,
            self.scratch.max_tiles,
            self.scratch.max_context_tokens,
            variants,
            time.perf_counter() - t0,
            "on" if self.cute_ready else "OFF",
        )
        # Per-forward state: every QSA layer of a forward has the same batch, so the
        # length tensors and the plan are built once (keyed by the batch shape).
        self._batch_key: Optional[tuple] = None
        self._batch: Optional[_ForwardBatchPlan] = None

    def _batch_plan(
        self,
        *,
        extend_lens: list[int],
        seq_lens: list[int],
        extend_lens_dev: torch.Tensor,
        seq_lens_dev: torch.Tensor,
        kv_rows: int,
        r2t_width: Optional[int],
    ) -> _ForwardBatchPlan:
        key = (tuple(extend_lens), tuple(seq_lens), kv_rows, r2t_width)
        if key != self._batch_key:
            B = len(extend_lens)
            plan = tile_union_batch_plan(
                q_lens=extend_lens, kv_lens_cpu=seq_lens, num_tokens=sum(extend_lens),
                kv_rows=kv_rows, r2t_width=r2t_width, scratch=self.scratch,
                cute_ready=self.cute_ready,
            )  # fmt: skip
            cu_q = None
            if not plan.fallback:
                cu_q = F.pad(extend_lens_dev[:B].cumsum(0, dtype=torch.int64), (1, 0))
            self._batch = _ForwardBatchPlan(
                plan=plan, cu_q=cu_q, kv_lens=seq_lens_dev[:B]
            )
            self._batch_key = key
        return self._batch

    def forward(
        self,
        *,
        q: torch.Tensor,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        indices: torch.Tensor,
        extend_lens: list[int],
        seq_lens: list[int],
        extend_lens_dev: torch.Tensor,
        seq_lens_dev: torch.Tensor,
        scale: float,
        req_to_token: torch.Tensor,
        req_pool_indices: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Attention of one extend, or None for the Triton path. Without a prefix it reads
        k_new / v_new; otherwise the KV pool in place (the extend's K / V already stored).
        seq_lens_dev is int32 (the backend's metadata lengths)."""
        if extend_lens == seq_lens:
            # V is a column slice of the model's qkv projection output (row stride > 512)
            k, v, r2t, req = k_new.contiguous(), v_new.contiguous(), None, None
        else:
            k, v, r2t = k_cache, v_cache, req_to_token
            req = req_pool_indices.to(torch.int64)
        fb = self._batch_plan(
            extend_lens=extend_lens, seq_lens=seq_lens, extend_lens_dev=extend_lens_dev,
            seq_lens_dev=seq_lens_dev, kv_rows=k.shape[0],
            r2t_width=None if r2t is None else r2t.shape[1],
        )  # fmt: skip
        plan = fb.plan
        if not plan.fallback:
            bad = tile_union_check_tensors(
                q=q, k=k, v=v, indices=indices, cu_seqlens_q=fb.cu_q, cu_seqlens_k=fb.cu_q,
                kv_lens=fb.kv_lens, req_to_token=r2t, req_pool_indices=req,
            )  # fmt: skip
            if bad:
                plan = TileUnionPlan(fallback=bad)
        if plan.fallback:
            return None
        return qsa_tile_union_prefill_sm90(
            plan=plan, q=q, k=k, v=v, indices=indices, cu_seqlens_q=fb.cu_q, cu_seqlens_k=fb.cu_q,
            kv_lens=fb.kv_lens, scale=scale, scratch=self.scratch, req_to_token=r2t,
            req_pool_indices=req,
        )  # fmt: skip


class _ForwardBatchPlan(msgspec.Struct, frozen=True):
    plan: TileUnionPlan
    cu_q: Optional[torch.Tensor]  # int64 [B + 1]; None for a fallback plan
    kv_lens: torch.Tensor  # int32 [B]


_INSTANCES: dict = {}


def get_qsa_sm90_prefill(
    *, max_tokens: int, max_requests: int, max_context_tokens: int, device: torch.device
) -> QsaSm90Prefill:
    """One scratch per device and reservation (target and draft backends share it)."""
    device = torch.device(device)
    key = (device.index, max_tokens, max_requests, max_context_tokens)
    if key not in _INSTANCES:
        _INSTANCES[key] = QsaSm90Prefill(
            max_tokens=max_tokens,
            max_requests=max_requests,
            max_context_tokens=max_context_tokens,
            device=device,
        )
    return _INSTANCES[key]
