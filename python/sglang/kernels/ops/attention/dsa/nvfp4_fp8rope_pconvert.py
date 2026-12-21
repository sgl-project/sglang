"""pconvert (K1 bulk): P-side send-time conversion, TRT NVFP4 MLA pool (368 B rows, 64-row pages) -> compact 352 B "nvfp4.fp8rope" records, ALL layers in one launch; no host sync, eager-stream use (side stream).

convert_pages_to_records(src_bases, dst_bases, src_pages, dst_pages, src_page_stride=23552, dst_page_stride=22528, rows_per_page=64, max_ctas=0, global_dequant_scale=100/(448*6), recip_scale=True)
  src_bases / dst_bases  int64 [layers] device tensors of per-layer base addresses (see pointer_table); sources 8-byte aligned, destinations 16-byte aligned
  src_pages / dst_pages  int64 [n] device tensors: page index (in units of the page stride) read from / written to, shared by all layers
  max_ctas               >0 caps the grid (grid-stride loop), e.g. 16-32 so a side-stream launch leaves SMs to P's GEMMs; 0 = one warp per row, no cap
Per row bit-exact vs nvfp4_fp8rope_convert_d (K1)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

GLOBAL_DEQUANT_SCALE = 100.0 / (448.0 * 6.0)


@cache_once
def _module() -> Module:
    if torch.cuda.get_device_capability()[0] != 10:
        raise RuntimeError("The fp8rope bulk converter requires SM10x")
    return load_jit(
        "nvfp4_fp8rope_pconvert_sm10x",
        cuda_files=["dsa/nvfp4_fp8rope_core.cuh", "dsa/nvfp4_fp8rope_pconvert.cuh"],
        cuda_wrappers=[
            ("convert", "nvfp4_fp8rope_pconvert::BulkKernel<true>::run"),
            ("convert_div", "nvfp4_fp8rope_pconvert::BulkKernel<false>::run"),
            ("psend", "nvfp4_fp8rope_pconvert::PSendKernel<true>::run"),
            ("psend_div", "nvfp4_fp8rope_pconvert::PSendKernel<false>::run"),
        ],
        extra_cuda_cflags=["-O3", "-DNDEBUG"],
    )


def pointer_table(tensors: Sequence[torch.Tensor], device) -> torch.Tensor:
    """int64 device array of the tensors' data pointers (built once per pool; one H2D copy)."""
    return torch.tensor([t.data_ptr() for t in tensors], dtype=torch.int64).to(
        device, non_blocking=False
    )


def convert_pages_to_records(
    src_bases,
    dst_bases,
    src_pages,
    dst_pages,
    src_page_stride: int = 64 * 368,
    dst_page_stride: int = 64 * 352,
    rows_per_page: int = 64,
    max_ctas: int = 0,
    global_dequant_scale: float = GLOBAL_DEQUANT_SCALE,
    recip_scale: bool = True,
) -> None:
    m = _module()
    (m.convert if recip_scale else m.convert_div)(
        src_bases,
        dst_bases,
        src_pages,
        dst_pages,
        src_page_stride,
        dst_page_stride,
        rows_per_page,
        max_ctas,
        global_dequant_scale,
    )


def convert_rows_to_records_bulk(
    src_ptrs: torch.Tensor,
    dst: torch.Tensor,
    src_pages: torch.Tensor,
    *,
    page_stride_bytes: int = 64 * 368,
    rows_per_page: int = 64,
    global_dequant_scale: float = GLOBAL_DEQUANT_SCALE,
    max_ctas: int = 0,
    recip_scale: bool = True,
) -> None:
    """P send path. src_ptrs int64 [L] (device): per-layer pool base pointers (uint8 [slots, 368], 64-row pages); dst uint8 [L, n_pages, rows_per_page*352] contiguous staging;
    src_pages int64 [n_pages] (device). dst[l][i][r] = record(row r of page src_pages[i] in layer l). Launches on the current stream, no host sync. max_ctas 0 = auto (one persistent CTA per SM); source pools and pages 16-byte aligned (page stride 23552)."""
    m = _module()
    (m.psend if recip_scale else m.psend_div)(
        src_ptrs,
        dst,
        src_pages,
        page_stride_bytes,
        rows_per_page,
        max_ctas,
        global_dequant_scale,
    )
