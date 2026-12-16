"""Native gfx950 DSA prefill for BF16 queries and packed MXFP4 KV rows."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_ROW_BYTES = 400
_MAX_GRID_WORK_ITEMS = (1 << 32) - 1


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "sparse_mla_prefill_mxfp4_gfx950",
        cuda_files=["attention/sparse_mla_prefill_mxfp4_gfx950.cuh"],
        cuda_wrappers=[
            ("run", "SparseMlaPrefillMxfp4Gfx950Kernel::run"),
            ("run_split", "SparseMlaPrefillMxfp4Gfx950Kernel::run_split"),
        ],
    )


def supports_sparse_mla_prefill_mxfp4_gfx950(
    q_nope: torch.Tensor, q_rope: torch.Tensor, kv: torch.Tensor, d_v: int
) -> bool:
    """Check the layout contract; the caller gates on gfx950 separately."""
    return (
        d_v == 512
        and q_nope.dtype == q_rope.dtype == torch.bfloat16
        and q_nope.device == q_rope.device == kv.device
        and q_nope.ndim == 3
        and q_nope.shape[2] == d_v
        and 1 <= q_nope.shape[1] <= 16
        and q_rope.shape == (*q_nope.shape[:2], 64)
        and q_nope.stride(-1) == q_rope.stride(-1) == 1
        and all(s % 8 == 0 for s in (*q_nope.stride()[:2], *q_rope.stride()[:2]))
        and q_nope.data_ptr() % 16 == q_rope.data_ptr() % 16 == 0
        and kv.dtype == torch.uint8
        and kv.shape[1:] == (1, _ROW_BYTES)
        and kv.stride(-1) == 1
        and kv.stride(0) >= _ROW_BYTES
        and kv.stride(0) % 16 == 0
        and kv.data_ptr() % 16 == 0
    )


def _prepare(q_nope, q_rope, kv, indices, d_v, return_lse, topk_length, *, split=False):
    if (
        d_v != 512
        or not q_nope.is_cuda
        or q_nope.device != q_rope.device
        or q_nope.device != kv.device
        or q_nope.dtype != torch.bfloat16
        or q_rope.dtype != torch.bfloat16
    ):
        raise ValueError("Unsupported native MXFP4 prefill query or KV layout")
    seq, heads, _ = q_nope.shape
    if seq > _MAX_GRID_WORK_ITEMS // 256:
        raise ValueError("T exceeds HIP grid X limit")
    if split and seq * heads > _MAX_GRID_WORK_ITEMS // 128:
        raise ValueError("T * H exceeds combine HIP grid X limit")
    if topk_length is not None and (
        topk_length.ndim != 1
        or topk_length.shape[0] != seq
        or topk_length.dtype != torch.int32
        or topk_length.device != q_nope.device
        or not topk_length.is_contiguous()
    ):
        raise ValueError(
            "Expected contiguous 1-D int32 topk_length [T] on query device"
        )
    idx = indices.squeeze(1) if indices.ndim == 3 else indices
    if idx.device != q_nope.device:
        raise ValueError("Expected indices on query device")
    idx = idx.to(torch.int32).contiguous()
    out = torch.empty((seq, heads, d_v), device=q_nope.device, dtype=torch.bfloat16)
    lse = (
        torch.empty((seq, heads), dtype=torch.float32, device=q_nope.device)
        if return_lse
        else None
    )
    return idx, out, lse


def sparse_mla_prefill_mxfp4_gfx950(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
    return_lse: bool = False,
    topk_length: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Return [1,T,H,512] BF16 and optionally [T,H] FP32 natural-log LSE.

    The uint8 KV view is [N,1,400], possibly with padded physical rows.
    Indices [T,1,topk] or [T,topk] use -1 for masked keys. Optional contiguous
    int32 topk_length [T] clamps per-row active keys to [0, topk].
    """
    idx, out, lse = _prepare(q_nope, q_rope, kv, indices, d_v, return_lse, topk_length)
    _jit_module().run(q_nope, q_rope, kv, idx, out, lse, float(sm_scale), topk_length)
    return (out.unsqueeze(0), lse) if return_lse else out.unsqueeze(0)


def sparse_mla_mxfp4_decode_splits(rows: int, topk: int) -> int:
    """Split count tuned on MI355X for 16 <= rows <= 512, capped by 32-key tiles."""
    splits = 8 if rows <= 128 else 4
    return min(splits, max(1, (topk + 31) // 32))


def sparse_mla_split_mxfp4_gfx950(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    splits: int,
    d_v: int = 512,
    return_lse: bool = False,
    topk_length: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Native MXFP4 attention with split-key CTAs and FP32 partial combine.

    Optional contiguous int32 topk_length [T] clamps per-row active keys to [0, topk].
    """
    if not 1 <= splits <= 65535:
        raise ValueError("splits must fit grid.y")
    idx, out, lse = _prepare(
        q_nope, q_rope, kv, indices, d_v, return_lse, topk_length, split=True
    )
    seq, heads, _ = q_nope.shape
    part_acc = torch.empty(
        (seq, splits, heads, d_v), device=q_nope.device, dtype=torch.float32
    )
    part_ml = torch.empty(
        (2, seq, splits, heads), device=q_nope.device, dtype=torch.float32
    )
    _jit_module().run_split(
        q_nope,
        q_rope,
        kv,
        idx,
        out,
        lse,
        part_acc,
        part_ml,
        float(sm_scale),
        splits,
        topk_length,
    )
    return (out.unsqueeze(0), lse) if return_lse else out.unsqueeze(0)
