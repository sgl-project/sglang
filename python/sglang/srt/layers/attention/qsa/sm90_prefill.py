"""Selection and scratch of the SM90 QSA tile-union sparse prefill.

The kernel (``kernels.ops.attention.qsa_prefill.tile_union_sm90``) serves one
configuration: Qwen4-35B-A3B's QSA layers at TP1 on Hopper (16 q / 2 KV heads,
head_dim 256, bf16 KV pool, 512 4-token blocks + causal tail = 2051 positions per
row). ``resolve_qsa_sm90_prefill`` admits it only when every static property holds;
``QsaSm90Prefill.forward`` returns None for any call outside the contract or the
scratch reservation, and the caller keeps the Triton path for it.
"""

from __future__ import annotations

import logging
import time
from typing import Optional, Tuple

import msgspec
import torch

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
from sglang.srt.layers.attention.qsa import prefill_branch_stats as stats

logger = logging.getLogger(__name__)

_BRANCH = {
    "cute": "cute_union",
    "triton": "triton_union",
    "triton_split": "triton_split",
}


class QsaSm90PrefillGate(msgspec.Struct, frozen=True):
    enabled: bool
    # Name of the first failed condition, "" when the path is enabled.
    reason: str


def resolve_qsa_sm90_prefill(
    *,
    enable: bool,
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
) -> QsaSm90PrefillGate:
    conditions = [
        ("enabled", enable),
        # gfx90a also reports capability (9, 0)
        ("cuda_sm90", not is_hip and tuple(device_capability) == (9, 0)),
        ("kv_cache_bf16", kv_dtype == torch.bfloat16 and not kv_quantized),
        ("kv_heads_2_dim_256", kv_head_num == 2 and kv_head_dim == 256),
        ("compress_ratio_4_topk_512", compress_ratio == 4 and block_topk == 512),
        # the prefix lives in the KV-shard scratch, not the pool req_to_token addresses
        ("no_kv_sharding", not kv_sharded),
        # one scratch per device: two micro-batches must not run prefill attention at once
        ("no_two_batch_overlap", not two_batch_overlap),
    ]
    reason = next((name for name, ok in conditions if not ok), "")
    return QsaSm90PrefillGate(enabled=not reason, reason=reason)


class QsaSm90Prefill:
    """Scratch of the tile-union prefill, allocated and precompiled once per device and
    shared by every QSA layer (and backend) of the process.

    Sized for extends of up to ``max_tokens`` tokens over up to ``max_requests``
    requests, contexts up to ``max_context_tokens``. Prefill attention is eager and
    stream-ordered on one stream, so the scratch is never used by two calls at once.
    """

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
        kv_rows: int,
        r2t_width: Optional[int],
    ) -> _ForwardBatchPlan:
        key = (tuple(extend_lens), tuple(seq_lens), kv_rows, r2t_width)
        if key != self._batch_key:
            cu = [0]
            for n in extend_lens:
                cu.append(cu[-1] + n)
            dev = self.scratch.bitmap.device
            plan = tile_union_batch_plan(
                q_lens=extend_lens, kv_lens_cpu=seq_lens, num_tokens=cu[-1], kv_rows=kv_rows,
                r2t_width=r2t_width, scratch=self.scratch, cute_ready=self.cute_ready,
            )  # fmt: skip
            self._batch = _ForwardBatchPlan(
                plan=plan,
                cu_q=torch.tensor(cu, dtype=torch.int64, device=dev),
                kv_lens=torch.tensor(seq_lens, dtype=torch.int32, device=dev),
                shape=dict(
                    num_tokens=cu[-1],
                    num_requests=len(extend_lens),
                    max_seqlen_k=max(seq_lens, default=0),
                ),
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
        scale: float,
        req_to_token: torch.Tensor,
        req_pool_indices: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Attention of one extend, or None when the call must take the Triton path.

        Without any prefix the kernel reads this extend's K / V rows (k_new / v_new);
        otherwise it reads the KV pool in place (the extend's K / V already stored)."""
        if extend_lens == seq_lens:
            k, v, r2t, req = k_new, v_new, None, None
        else:
            k, v, r2t = k_cache, v_cache, req_to_token
            req = req_pool_indices.to(torch.int64)
        fb = self._batch_plan(
            extend_lens=extend_lens, seq_lens=seq_lens, kv_rows=k.shape[0],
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
            if stats.ENABLED:
                stats.count(f"fallback.{plan.fallback}", **fb.shape)
                stats.maybe_dump()
            return None
        out = qsa_tile_union_prefill_sm90(
            plan=plan, q=q, k=k, v=v, indices=indices, cu_seqlens_q=fb.cu_q, cu_seqlens_k=fb.cu_q,
            kv_lens=fb.kv_lens, scale=scale, scratch=self.scratch, req_to_token=r2t,
            req_pool_indices=req,
        )  # fmt: skip
        if stats.ENABLED:
            branch = "direct" if plan.direct else _BRANCH[plan.attn]
            stats.count(f"{branch}.{'slots' if plan.slots else 'packed'}", **fb.shape)
            if not plan.direct:
                stats.count_per_row(
                    branch, counter=self.scratch.counter, n_tiles=plan.n_tiles
                )
            stats.maybe_dump()
        return out


class _ForwardBatchPlan(msgspec.Struct, frozen=True):
    plan: TileUnionPlan
    cu_q: torch.Tensor  # int64 [B + 1]
    kv_lens: torch.Tensor  # int32 [B]
    shape: dict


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
