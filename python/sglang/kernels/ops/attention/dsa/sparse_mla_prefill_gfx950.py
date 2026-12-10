"""DSA sparse MLA prefill for fp8_ds_mla KV on gfx950: same contract as
`triton_sparse_mla_fwd` for H <= 16 heads and 656-byte KV rows.

Set SGLANG_OPT_K31_SPARSE_MLA_PREFILL_SINGLE_TILE=1 to try a single LDS tile
for non-split prefill with T >= 1024, H = 12, d_v = 512 and topk = 2048.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_ROW_BYTES = 656


@cache_once
def _jit_module(single_tile: bool) -> Module:
    if single_tile:
        return load_jit(
            "sparse_mla_prefill_gfx950_single_tile",
            cuda_files=["attention/sparse_mla_prefill_gfx950.cuh"],
            cuda_wrappers=[("run", "SparseMlaPrefillGfx950Kernel::run<true>")],
        )
    return load_jit(
        "sparse_mla_prefill_gfx950",
        cuda_files=["attention/sparse_mla_prefill_gfx950.cuh"],
        cuda_wrappers=[
            ("run", "SparseMlaPrefillGfx950Kernel::run<false>"),
            ("run_split", "SparseMlaPrefillGfx950Kernel::run_split"),
        ],
    )


def supports_sparse_mla_prefill_gfx950(
    q_nope: torch.Tensor, q_rope: torch.Tensor, kv: torch.Tensor, d_v: int
) -> bool:
    return (
        q_nope.dtype == torch.bfloat16
        and q_rope.dtype == torch.bfloat16
        and d_v == 512
        and q_rope.shape[-1] == 64
        and q_nope.shape[1] <= 16
        and q_nope.stride(-1) == 1
        and q_rope.stride(-1) == 1
        and all(s % 8 == 0 for s in (*q_nope.stride()[:2], *q_rope.stride()[:2]))
        and kv.shape[-1] == _ROW_BYTES
        and kv.element_size() == 1
        and kv.stride(0) == _ROW_BYTES
        # rows are addressed by a 31-bit buffer offset
        and kv.shape[0] * _ROW_BYTES <= 0x7FFFFFFF
    )


def sparse_mla_prefill_gfx950(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """q_nope [T, H, 512] / q_rope [T, H, 64] bf16, kv [N, 1, 656] fp8_ds_mla rows,
    indices [T, 1, topk] or [T, topk] int32 (-1 = no key).
    Returns [1, T, H, 512] bf16 and, with return_lse, the [T, H] fp32 natural-log LSE."""
    seq, H, _ = q_nope.shape
    idx = indices.squeeze(1) if indices.dim() == 3 else indices
    if idx.dtype != torch.int32:
        idx = idx.to(torch.int32)
    idx = idx.contiguous()
    kv_rows = kv.view(torch.uint8).reshape(kv.shape[0], _ROW_BYTES)
    out = torch.empty(seq, H, d_v, device=q_nope.device, dtype=torch.bfloat16)
    lse = torch.empty(seq, H, device=q_nope.device, dtype=torch.float32)
    # The single-tile schedule was measured on the Kimi-K3.1 TP8 prefill shape.
    single_tile = (
        seq >= 1024
        and H == 12
        and d_v == 512
        and idx.shape[1] == 2048
        and envs.SGLANG_OPT_K31_SPARSE_MLA_PREFILL_SINGLE_TILE.get()
        and (hip := current_arch().hip) is not None
        and hip.gcn_arch == "gfx950"
    )
    _jit_module(single_tile).run(
        q_nope, q_rope, kv_rows, idx, out, lse, float(sm_scale), int(return_lse)
    )
    return (out.unsqueeze(0), lse) if return_lse else out.unsqueeze(0)


def sparse_mla_decode_splits(rows: int) -> int:
    """CTAs per row for sparse_mla_split_gfx950 on a decode / verify batch of ``rows`` query
    rows (tuned on MI355X, top-2048, 12 heads)."""
    if rows <= 6:
        return 16
    if rows <= 128:
        return 8
    if rows <= 512:
        return 4
    return 2


def sparse_mla_split_gfx950(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    splits: int,
    d_v: int = 512,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """sparse_mla_prefill_gfx950 with each row's top-k split over ``splits`` CTAs and an
    fp32 log-sum-exp combine: for decode / verify batches too small to fill the GPU at
    one CTA per row. Returns [1, T, H, 512] bf16 and, with return_lse, the [T, H] fp32
    natural-log LSE."""
    seq, H, _ = q_nope.shape
    idx = indices.squeeze(1) if indices.dim() == 3 else indices
    if idx.dtype != torch.int32:
        idx = idx.to(torch.int32)
    idx = idx.contiguous()
    kv_rows = kv.view(torch.uint8).reshape(kv.shape[0], _ROW_BYTES)
    out = torch.empty(seq, H, d_v, device=q_nope.device, dtype=torch.bfloat16)
    lse = torch.empty(seq, H, device=q_nope.device, dtype=torch.float32)
    part_acc = torch.empty(
        seq, splits, H, d_v, device=q_nope.device, dtype=torch.float32
    )
    part_ml = torch.empty(2, seq, splits, H, device=q_nope.device, dtype=torch.float32)
    _jit_module(False).run_split(
        q_nope,
        q_rope,
        kv_rows,
        idx,
        out,
        lse,
        part_acc,
        part_ml,
        float(sm_scale),
        int(return_lse),
        splits,
    )
    return (out.unsqueeze(0), lse) if return_lse else out.unsqueeze(0)
