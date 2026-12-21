"""JIT bindings for the NVFP4 MLA row (layout: nvfp4_mla_row360_layout.py; stride 360 or 368).

Both take one layer's rows as ``kv_rows`` [slots, (1,) row_stride] uint8 (the per-layer base;
row stride = its last dimension), plus ``page_size`` / ``page_stride_bytes`` for a paged pool
(defaults: flat, page_size 1).
quantize_write: ONE kernel per call (per layer): reads the nope / RoPE halves where the caller
holds them, quantizes every 16-value group (TensorRT-LLM numerics), scatters the rows to their
slots and zeroes a 368 stride's pad. No allocation, no host sync.
gather_dequant: out[i] = FP8 dequant(row of slot indices[i]) with the global scale folded in.
pack_layers / unpack_layers: device rows <-> 324-byte host rows (the row minus the RoPE residual), one
kernel per staged chunk covering all its layers; byte shuffles only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.attention.dsa.nvfp4_mla_row360_layout import (
    HEAD_DIM,
    RESIDUAL_DIM,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _module() -> Module:
    if torch.cuda.get_device_capability()[0] != 10:
        raise RuntimeError("The NVFP4 MLA row kernels require SM10x")
    return load_jit(
        "nvfp4_mla_row360_sm10x",
        cuda_files=[
            "dsa/nvfp4_mla_row360_quant.cuh",
            "dsa/nvfp4_mla_row360_dequant.cuh",
            "dsa/nvfp4_mla_row360_host.cuh",
        ],
        cuda_wrappers=[
            ("write", "nvfp4_mla_r360::WriteKernel::run"),
            ("gather", "nvfp4_mla_r360::GatherKernel::run"),
            ("pack", "nvfp4_mla_r360::PackKernel::run"),
            ("unpack", "nvfp4_mla_r360::UnpackKernel::run"),
        ],
        extra_cuda_cflags=["-O3", "-DNDEBUG"],
    )


def _rows_2d(kv_rows: torch.Tensor) -> torch.Tensor:
    return kv_rows.view(kv_rows.shape[0], kv_rows.shape[-1])


def quantize_write(
    kv_rows: torch.Tensor,
    loc: torch.Tensor,
    k_nope: torch.Tensor,
    k_rope: torch.Tensor | None,
    quant_scale: torch.Tensor,
    page_size: int = 1,
    page_stride_bytes: int | None = None,
) -> None:
    """Quantize BF16 ``k_nope`` [T, (1,) 512] + ``k_rope`` [T, (1,) 64] (or ``k_nope`` [T, (1,) 576]
    with ``k_rope`` None) into the rows of slots ``loc``."""
    n = loc.shape[0]
    k_nope = k_nope.view(n, -1)
    if k_rope is None or k_rope.numel() == 0:
        k_nope, k_rope = (
            k_nope[:, : HEAD_DIM - RESIDUAL_DIM],
            k_nope[:, HEAD_DIM - RESIDUAL_DIM :],
        )
    rows = _rows_2d(kv_rows)
    if page_stride_bytes is None:
        page_stride_bytes = page_size * rows.stride(0)
    _module().write(
        rows, loc, k_nope, k_rope.view(n, -1), quant_scale, page_size, page_stride_bytes
    )


def gather_dequant(
    kv_rows: torch.Tensor,
    indices: torch.Tensor,
    global_scale: torch.Tensor,
    output: torch.Tensor,
    page_size: int = 1,
    page_stride_bytes: int | None = None,
) -> torch.Tensor:
    """FP8 rows ``output[:n]`` ([>= n, (1,) 576]) from the rows of slots ``indices``."""
    rows = _rows_2d(kv_rows)
    if page_stride_bytes is None:
        page_stride_bytes = page_size * rows.stride(0)
    _module().gather(
        rows,
        indices.reshape(-1),
        output.view(output.shape[0], HEAD_DIM),
        global_scale,
        page_size,
        page_stride_bytes,
    )
    return output


def pack_layers(
    layer_ptrs: torch.Tensor,
    indices: torch.Tensor,
    stage: torch.Tensor,
    row_stride: int,
    page_size: int = 1,
    page_stride_bytes: int | None = None,
) -> None:
    """stage [pages, layers, units, 324] = host rows of device layers 0.. (``layer_ptrs``: device int64 bases)
    at slots ``indices`` (pages * units, device)."""
    if page_stride_bytes is None:
        page_stride_bytes = page_size * row_stride
    _module().pack(
        stage, layer_ptrs, indices, 0, row_stride, page_size, page_stride_bytes
    )


def unpack_layers(
    stage: torch.Tensor,
    layer_ptrs: torch.Tensor,
    indices: torch.Tensor,
    first_layer: int,
    row_stride: int,
    page_size: int = 1,
    page_stride_bytes: int | None = None,
) -> None:
    """Device rows of layers first_layer.. at slots ``indices`` = device form of the staged host rows
    (residual data, residual scales and pad written as 0)."""
    if page_stride_bytes is None:
        page_stride_bytes = page_size * row_stride
    _module().unpack(
        stage,
        layer_ptrs,
        indices,
        first_layer,
        row_stride,
        page_size,
        page_stride_bytes,
    )
