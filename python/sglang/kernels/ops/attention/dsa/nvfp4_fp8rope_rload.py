"""rload: P-side load of D-written 352 B "nvfp4.fp8rope" records into TRT NVFP4 MLA rows (368 B stride), K1 in reverse, ALL layers in one launch.

load_records_to_rows(src_bases, dst_bases, src_pages, dst_pages, *, row_global_scale, src_page_stride=22528, dst_page_stride=23552,
                     rows_per_page=64, max_ctas=0, saturated=None)
  src_bases / dst_bases  int64 [layers] device tensors of per-layer base addresses (records / P row pool), see pointer_table
  src_pages / dst_pages  int64 [n] device page indices, shared by all layers
  row_global_scale       g of the destination rows (row value = E2M1 * scale * g); must equal the P pool's kv_global_dequant_scale.
                         NoPE is exact (bytes copied, scales permuted and scaled by 1/g) unless a scale passes 448 (counted in `saturated`);
                         RoPE is re-encoded by P's row writer from the record's exact E4M3 values.
Only valid when P and D run the same SGLANG_MLA_LATENT_SCALE setting (records and rows then hold the same scaled latent)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _module() -> Module:
    if torch.cuda.get_device_capability()[0] != 10:
        raise RuntimeError("The fp8rope record loader requires SM10x")
    return load_jit(
        "nvfp4_fp8rope_rload_sm10x",
        cuda_files=[
            "dsa/nvfp4_fp8rope_core.cuh",
            "dsa/nvfp4_mla_row360_layout.cuh",
            "dsa/nvfp4_mla_row360_cvt.cuh",
            "dsa/nvfp4_mla_row360_quant.cuh",
            "dsa/nvfp4_fp8rope_rload.cuh",
        ],
        cuda_wrappers=[("rload", "nvfp4_fp8rope_rload::RLoadKernel::run")],
        extra_cuda_cflags=["-O3", "-DNDEBUG"],
    )


def load_records_to_rows(
    src_bases,
    dst_bases,
    src_pages,
    dst_pages,
    *,
    row_global_scale: float,
    src_page_stride: int = 64 * 352,
    dst_page_stride: int = 64 * 368,
    rows_per_page: int = 64,
    max_ctas: int = 0,
    saturated: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launches on the current stream, no host sync. Returns the int32 [1] saturation counter (accumulated, not reset)."""
    if saturated is None:
        saturated = torch.zeros(1, dtype=torch.int32, device=src_pages.device)
    _module().rload(
        src_bases,
        dst_bases,
        src_pages,
        dst_pages,
        saturated,
        src_page_stride,
        dst_page_stride,
        rows_per_page,
        max_ctas,
        float(row_global_scale),
    )
    return saturated
