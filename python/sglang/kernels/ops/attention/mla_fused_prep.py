from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit
from sglang.kernels.ops.kvcache.paged_rows import paged_layout

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_mla_fused_prep_compiled = False


def mla_fused_prep_ready() -> bool:
    return current_arch().is_sm_at_least(10) and (
        _mla_fused_prep_compiled or not torch.cuda.is_current_stream_capturing()
    )


@cache_once
def _jit_mla_fused_prep_module() -> Module:
    global _mla_fused_prep_compiled
    if not current_arch().is_sm_at_least(10):
        raise RuntimeError("mla_fused_prep requires CUDA SM100+")
    pdl = str(is_arch_support_pdl()).lower()
    cls = f"MlaFusedPrepKernel<{pdl}>"
    mod = load_jit(
        "mla_fused_prep",
        pdl,
        cuda_files=["attention/mla_fused_prep.cuh"],
        cuda_wrappers=[
            ("run_qka_norm", f"{cls}::run_qka_norm"),
            ("run_rope_kv_qpad", f"{cls}::run_rope_kv_qpad"),
        ],
    )
    _mla_fused_prep_compiled = True
    return mod


def _as_2d_rows(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.squeeze(1) if tensor.ndim == 3 and tensor.shape[1] == 1 else tensor


def fused_mla_qka_rmsnorm(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    q_eps: float,
    k_eps: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    mod = _jit_mla_fused_prep_module()
    q_out = torch.empty(q_in.shape, dtype=q_in.dtype, device=q_in.device)
    k_out = torch.empty(k_in.shape, dtype=k_in.dtype, device=k_in.device)
    mod.run_qka_norm(q_in, k_in, q_weight, k_weight, q_out, k_out, q_eps, k_eps)
    return q_out, k_out


def fused_mla_rope64_kv512_qpad(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    out_loc: torch.Tensor,
    q_out: torch.Tensor,
    kv_buffer: torch.Tensor,
    *,
    reserved_skip_index: int = 0,
) -> None:
    mod = _jit_mla_fused_prep_module()
    src_k_nope = _as_2d_rows(k_nope)
    src_k_pe = _as_2d_rows(k_pe)
    paged = paged_layout(kv_buffer)
    if paged is None:
        page_size, row_stride = 1, 0
        if kv_buffer.ndim == 4 and kv_buffer.shape[2] == 1:
            buf = kv_buffer.view(
                kv_buffer.shape[0] * kv_buffer.shape[1], kv_buffer.shape[3]
            )
        else:
            buf = _as_2d_rows(kv_buffer)
    else:
        page_size, _, row_stride = paged
        buf = kv_buffer[:, 0, 0, :]
    mod.run_rope_kv_qpad(
        q_nope,
        q_pe,
        src_k_nope,
        src_k_pe,
        cos_sin_cache,
        positions,
        out_loc,
        q_out,
        buf,
        page_size,
        row_stride,
        reserved_skip_index,
    )
