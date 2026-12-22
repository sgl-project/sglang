"""DSA sparse MLA prefill for fp8_ds_mla KV on gfx950: same contract as
`triton_sparse_mla_fwd` for H <= 16 heads and 656-byte KV rows."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_ROW_BYTES = 656
_SPLIT_SCRATCH: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _use_fp8() -> int:
    if os.environ.get("SGLANG_ROCM_SPARSE_MLA_PREFILL_FP8", "1") == "0":
        return 0
    return 1 if os.environ.get("SGLANG_ROCM_SPARSE_MLA_PREFILL_1W", "1") == "0" else 3


def _get_split_scratch(
    device: torch.device, need_acc: int, need_ml: int, need_barrier: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Persistent scratch (part_acc, part_ml, barrier) for single-launch split combine.
    Pre-sizes for common decode/verify batches so capture/replay allocate nothing.
    Returns None if growing would happen inside an active graph capture."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    entry = _SPLIT_SCRATCH.get(idx)
    if (
        entry is not None
        and entry[0].numel() >= need_acc
        and entry[1].numel() >= need_ml
        and entry[2].numel() >= need_barrier
    ):
        return entry
    if torch.cuda.is_current_stream_capturing():
        return None
    cap_acc = max(need_acc, 16 * 16 * 16 * 512)
    cap_ml = max(need_ml, 2 * 16 * 16 * 16)
    cap_bar = max(need_barrier, 512 * 32)
    if entry is not None:
        cap_acc = max(cap_acc, entry[0].numel())
        cap_ml = max(cap_ml, entry[1].numel())
        cap_bar = max(cap_bar, entry[2].numel())
    part_acc = torch.empty(cap_acc, device=device, dtype=torch.float32)
    part_ml = torch.empty(cap_ml, device=device, dtype=torch.float32)
    barrier = torch.zeros(cap_bar, device=device, dtype=torch.int32)
    entry = (part_acc, part_ml, barrier)
    _SPLIT_SCRATCH[idx] = entry
    return entry


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "sparse_mla_prefill_gfx950",
        cuda_files=["attention/sparse_mla_prefill_gfx950.cuh"],
        cuda_wrappers=[
            ("run", "SparseMlaPrefillGfx950Kernel::run"),
            ("run_split", "SparseMlaPrefillGfx950Kernel::run_split"),
            ("run_split_fused", "SparseMlaPrefillGfx950Kernel::run_split_fused"),
            ("run_dcp_remap", "SparseMlaPrefillGfx950Kernel::run_dcp_remap"),
            ("run_split_dcp_remap", "SparseMlaPrefillGfx950Kernel::run_split_dcp_remap"),
            (
                "run_split_fused_dcp_remap",
                "SparseMlaPrefillGfx950Kernel::run_split_fused_dcp_remap",
            ),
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
    )


def sparse_mla_prefill_gfx950(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
    return_lse: bool = False,
    dcp_remap: tuple[torch.Tensor, torch.Tensor, int, int, int] | None = None,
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
    use_fp8 = _use_fp8()
    if dcp_remap is not None:
        dcp_kv_start, dcp_slot_base, dcp_mask, dcp_shift, dcp_num_slots = dcp_remap
        _jit_module().run_dcp_remap(
            q_nope,
            q_rope,
            kv_rows,
            idx,
            out,
            lse,
            dcp_kv_start,
            dcp_slot_base,
            float(sm_scale),
            int(return_lse),
            int(dcp_mask),
            int(dcp_shift),
            int(dcp_num_slots),
            use_fp8,
        )
    else:
        _jit_module().run(
            q_nope,
            q_rope,
            kv_rows,
            idx,
            out,
            lse,
            float(sm_scale),
            int(return_lse),
            use_fp8,
        )
    return (out.unsqueeze(0), lse) if return_lse else out.unsqueeze(0)


def sparse_mla_decode_splits(rows: int) -> int:
    """CTAs per row for sparse_mla_split_gfx950 on a decode / verify batch of ``rows`` query
    rows (tuned on MI355X, top-2048, 12 heads)."""
    if rows <= 8:
        return 16
    if rows <= 96:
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
    dcp_remap: tuple[torch.Tensor, torch.Tensor, int, int, int] | None = None,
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
    need_acc = seq * splits * H * d_v
    need_ml = 2 * seq * splits * H
    scratch = (
        _get_split_scratch(q_nope.device, need_acc, need_ml, seq * 32)
        if seq <= 8 and 2 <= splits <= 32 and (splits & (splits - 1)) == 0
        else None
    )
    use_fp8 = _use_fp8()
    if scratch is not None:
        part_acc, part_ml, barrier = scratch
        if dcp_remap is not None:
            dcp_kv_start, dcp_slot_base, dcp_mask, dcp_shift, dcp_num_slots = dcp_remap
            _jit_module().run_split_fused_dcp_remap(
                q_nope,
                q_rope,
                kv_rows,
                idx,
                out,
                lse,
                part_acc,
                part_ml,
                barrier,
                dcp_kv_start,
                dcp_slot_base,
                float(sm_scale),
                int(return_lse),
                splits,
                int(dcp_mask),
                int(dcp_shift),
                int(dcp_num_slots),
                use_fp8,
            )
        else:
            _jit_module().run_split_fused(
                q_nope,
                q_rope,
                kv_rows,
                idx,
                out,
                lse,
                part_acc,
                part_ml,
                barrier,
                float(sm_scale),
                int(return_lse),
                splits,
                use_fp8,
            )
    else:
        part_acc = torch.empty(
            seq, splits, H, d_v, device=q_nope.device, dtype=torch.float32
        )
        part_ml = torch.empty(
            2, seq, splits, H, device=q_nope.device, dtype=torch.float32
        )
        if dcp_remap is not None:
            dcp_kv_start, dcp_slot_base, dcp_mask, dcp_shift, dcp_num_slots = dcp_remap
            _jit_module().run_split_dcp_remap(
                q_nope,
                q_rope,
                kv_rows,
                idx,
                out,
                lse,
                part_acc,
                part_ml,
                dcp_kv_start,
                dcp_slot_base,
                float(sm_scale),
                int(return_lse),
                splits,
                int(dcp_mask),
                int(dcp_shift),
                int(dcp_num_slots),
                use_fp8,
            )
        else:
            _jit_module().run_split(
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
                use_fp8,
            )
    return (out.unsqueeze(0), lse) if return_lse else out.unsqueeze(0)
