from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_ROW_TILE = 128
_MAX_ROW_TILES = 65535
_MAX_ROWS = _MAX_ROW_TILES * _ROW_TILE
_MAX_GRID_X = (1 << 31) - 1
_UINT32_MAX = (1 << 32) - 1
# Unpack loops `for (uint32_t idx = threadIdx.x; idx < 128u * aux_words; idx += 256u)`.
_MAX_AUX_TOTAL_WORDS = (1 << 32) - 256


def is_supported_arch() -> bool:
    arch = current_arch()
    return arch.is_sm(10, 0) or arch.is_sm(10, 3)


@cache_once
def _jit_module() -> Module:
    if not is_supported_arch():
        raise RuntimeError("mxfp8_cp_meta requires SM100 or SM103")
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "mxfp8_cp_meta",
        *args,
        cuda_files=["gemm/mxfp8_cp_meta.cuh"],
        cuda_wrappers=[
            ("pack", f"pack_cp_mxfp8_meta<{args}>"),
            ("unpack", f"unpack_cp_mxfp8_meta_swizzle<{args}>"),
        ],
        extra_cuda_cflags=["-O3"],
    )


def _as_u8_2d(t: torch.Tensor) -> torch.Tensor:
    return t.reshape(-1).view(torch.uint8).reshape(t.shape[0], -1)


def _fits_kernel_domain(
    *,
    local_rows: int,
    gathered_rows: int,
    sf_bytes: int,
    tw_bytes: int,
    ti_bytes: int,
    pk_bytes: int,
) -> bool:
    if (
        local_rows <= 0
        or local_rows % _ROW_TILE != 0
        or gathered_rows < local_rows
        or gathered_rows % _ROW_TILE != 0
        or gathered_rows > _MAX_ROWS
    ):
        return False
    if (
        sf_bytes <= 0
        or tw_bytes <= 0
        or ti_bytes <= 0
        or pk_bytes < 0
        or sf_bytes % 4 != 0
        or tw_bytes % 4 != 0
        or ti_bytes % 4 != 0
        or pk_bytes % 4 != 0
    ):
        return False
    sf_words = sf_bytes // 4
    aux_words = (tw_bytes + ti_bytes + pk_bytes) // 4
    row_words = sf_words + aux_words
    return (
        sf_words + 1 <= _MAX_GRID_X
        and _ROW_TILE * aux_words <= _MAX_AUX_TOTAL_WORDS
        and row_words <= _UINT32_MAX
        and (local_rows * row_words + 255) // 256 <= _MAX_GRID_X
    )


def can_use_mxfp8_cp_meta(
    sf_lin: torch.Tensor,
    tw: torch.Tensor,
    ti: torch.Tensor,
    pk: Optional[torch.Tensor] = None,
    total_rows: Optional[int] = None,
) -> bool:
    """Return True when CP scale and routing metadata can be packed into one all-gather."""
    if not (is_supported_arch() and sf_lin.is_cuda and sf_lin.dtype == torch.uint8):
        return False
    m = sf_lin.shape[0] if sf_lin.ndim == 2 else -1
    gathered_rows = m if total_rows is None else total_rows
    if isinstance(gathered_rows, bool) or not isinstance(gathered_rows, int):
        return False
    tensors = (sf_lin, tw, ti) if pk is None else (sf_lin, tw, ti, pk)
    for t in tensors:
        if (
            t.device != sf_lin.device
            or t.ndim != 2
            or t.shape[0] != m
            or t.shape[1] <= 0
            or not t.is_contiguous()
            or t.data_ptr() % 4 != 0
            or (t.shape[1] * t.dtype.itemsize) % 4 != 0
        ):
            return False
    if tw.shape[1] != ti.shape[1] or (pk is not None and pk.shape[1] != ti.shape[1]):
        return False
    return _fits_kernel_domain(
        local_rows=m,
        gathered_rows=gathered_rows,
        sf_bytes=sf_lin.shape[1],
        tw_bytes=tw.shape[1] * tw.dtype.itemsize,
        ti_bytes=ti.shape[1] * ti.dtype.itemsize,
        pk_bytes=pk.shape[1] * pk.dtype.itemsize if pk is not None else 0,
    )


def pack_cp_mxfp8_meta(
    sf_lin: torch.Tensor,
    tw: torch.Tensor,
    ti: torch.Tensor,
    pk: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Pack row-major MXFP8 linear scales and routing tensors into one `[M, row_bytes]` buffer."""
    m = sf_lin.shape[0]
    sf_u8 = _as_u8_2d(sf_lin)
    tw_u8 = _as_u8_2d(tw)
    ti_u8 = _as_u8_2d(ti)
    pk_u8 = _as_u8_2d(pk) if pk is not None else None
    row_bytes = (
        sf_u8.shape[1]
        + tw_u8.shape[1]
        + ti_u8.shape[1]
        + (pk_u8.shape[1] if pk_u8 is not None else 0)
    )
    out = torch.empty((m, row_bytes), dtype=torch.uint8, device=sf_lin.device)
    _jit_module().pack(sf_u8, tw_u8, ti_u8, pk_u8, out)
    return out


def unpack_cp_mxfp8_meta_swizzle(
    packed: torch.Tensor,
    sf_cols: int,
    topk: int,
    tw_dtype: torch.dtype,
    ti_dtype: torch.dtype,
    pk_dtype: Optional[torch.dtype] = None,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
]:
    """Unpack gathered CP metadata and emit both linear and 128x4-swizzled MXFP8 scales."""
    m = packed.shape[0]
    dev = packed.device
    sf_lin = torch.empty((m, sf_cols), dtype=torch.uint8, device=dev)
    sf_swz = torch.empty(m * sf_cols, dtype=torch.uint8, device=dev)
    tw = torch.empty((m, topk), dtype=tw_dtype, device=dev)
    ti = torch.empty((m, topk), dtype=ti_dtype, device=dev)
    pk = (
        torch.empty((m, topk), dtype=pk_dtype, device=dev)
        if pk_dtype is not None
        else None
    )
    _jit_module().unpack(
        packed,
        sf_lin,
        sf_swz,
        _as_u8_2d(tw),
        _as_u8_2d(ti),
        _as_u8_2d(pk) if pk is not None else None,
    )
    return sf_lin, sf_swz, tw, ti, pk
