"""JIT bindings for the full-row HiCache stage of the device NVFP4 MLA row (SGLANG_NVFP4_HOST_FULL_ROW=1, lead 11-24).

copy_layers_to_stage / copy_layers_from_stage: whole device rows (360 / 368 B: data, RoPE residual, every scale, pad)
<-> the stage [pages, layers, units, row_stride], one kernel per staged chunk covering all its layers, with the same
layer-pointer table and stage order as nvfp4_mla_row360.pack_layers / unpack_layers; copies only, no byte shuffle.
row_stride RECORD_ROW_BYTES (352, SGLANG_DSA_P_RECORDS) runs the same kernel from its own module
(nvfp4_mla_record_stage.cuh), so the 360 / 368 B build is unchanged.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _module() -> Module:
    if torch.cuda.get_device_capability()[0] != 10:
        raise RuntimeError("The NVFP4 MLA full-row stage kernels require SM10x")
    return load_jit(
        "nvfp4_mla_fullrow_stage_sm10x",
        cuda_files=["dsa/nvfp4_mla_fullrow_stage.cuh"],
        cuda_wrappers=[
            ("to_stage", "sglang::nvfp4_mla_fullrow::ToStageKernel::run"),
            ("from_stage", "sglang::nvfp4_mla_fullrow::FromStageKernel::run"),
        ],
        extra_cuda_cflags=["-O3", "-DNDEBUG"],
    )


RECORD_ROW_BYTES = 352


@cache_once
def _record_module() -> Module:
    if torch.cuda.get_device_capability()[0] != 10:
        raise RuntimeError("The NVFP4 MLA record stage kernels require SM10x")
    return load_jit(
        "nvfp4_mla_record_stage_sm10x",
        cuda_files=["dsa/nvfp4_mla_record_stage.cuh"],
        cuda_wrappers=[
            ("to_stage", "sglang::nvfp4_mla_record_stage::ToStageKernel::run"),
            ("from_stage", "sglang::nvfp4_mla_record_stage::FromStageKernel::run"),
        ],
        extra_cuda_cflags=["-O3", "-DNDEBUG"],
    )


def _module_for(row_stride: int):
    return _record_module() if row_stride == RECORD_ROW_BYTES else _module()


def copy_layers_to_stage(
    layer_ptrs: torch.Tensor,
    indices: torch.Tensor,
    stage: torch.Tensor,
    row_stride: int,
    page_size: int = 1,
    page_stride_bytes: int | None = None,
) -> None:
    """stage [pages, layers, units, row_stride] = whole device rows of layers 0.. (``layer_ptrs``: device int64
    bases) at slots ``indices`` (pages * units, device)."""
    if page_stride_bytes is None:
        page_stride_bytes = page_size * row_stride
    _module_for(row_stride).to_stage(
        stage, layer_ptrs, indices, 0, row_stride, page_size, page_stride_bytes
    )


def copy_layers_from_stage(
    stage: torch.Tensor,
    layer_ptrs: torch.Tensor,
    indices: torch.Tensor,
    first_layer: int,
    row_stride: int,
    page_size: int = 1,
    page_stride_bytes: int | None = None,
) -> None:
    """Whole device rows of layers first_layer.. at slots ``indices`` = the staged rows."""
    if page_stride_bytes is None:
        page_stride_bytes = page_size * row_stride
    _module_for(row_stride).from_stage(
        stage,
        layer_ptrs,
        indices,
        first_layer,
        row_stride,
        page_size,
        page_stride_bytes,
    )
