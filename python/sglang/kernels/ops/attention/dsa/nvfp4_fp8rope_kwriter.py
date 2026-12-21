"""P-side K-only writer of the 352 B "nvfp4.fp8rope" MLA record (no global scale), the format the D side writes with K2
(nvfp4_fp8rope_fused2_d.rope_quantize_write_record). Bytes are identical to K2's K part for the same k_nope and RoPE'd BF16 k_pe.

write_records(kv_rows, loc, k_nope, k_pe, page_size=1, page_stride_bytes=None, reserved_skip_index=-1)
  kv_rows  uint8 [slots, 352] (or [slots, 1, 352]): one layer's record pool
  loc      int32/int64 [T] slots
  k_nope   bf16 [T, (1,) 512]; k_pe bf16 [T, (1,) 64], already rotated. k_pe None/empty: k_nope is [T, (1,) 576]
  reserved_skip_index  slots equal to it are not written (-1: write all; K2's default is 0)"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

RECORD_BYTES = 352
NOPE_DIM = 512
ROPE_DIM = 64


@cache_once
def _module(use_pdl: bool) -> Module:
    if torch.cuda.get_device_capability()[0] != 10:
        raise RuntimeError("The fp8rope record K writer requires SM10x")
    args = make_cpp_args(use_pdl)
    return load_jit(
        "nvfp4_fp8rope_kwriter_sm10x",
        *args,
        cuda_files=["dsa/nvfp4_fp8rope_core.cuh", "dsa/nvfp4_fp8rope_kwriter.cuh"],
        cuda_wrappers=[("write", f"nvfp4_fp8rope_kwriter::KWriterKernel<{args}>::run")],
        extra_cuda_cflags=["-O3", "-DNDEBUG"],
    )


def write_records(
    kv_rows: torch.Tensor,
    loc: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor | None,
    page_size: int = 1,
    page_stride_bytes: int | None = None,
    reserved_skip_index: int = -1,
) -> None:
    n = loc.shape[0]
    if n == 0:
        return
    k_nope = k_nope.view(n, -1)
    if k_pe is None or k_pe.numel() == 0:
        k_nope, k_pe = k_nope[:, :NOPE_DIM], k_nope[:, NOPE_DIM:]
    rows = kv_rows.view(kv_rows.shape[0], kv_rows.shape[-1])
    if page_stride_bytes is None:
        page_stride_bytes = page_size * rows.stride(0)
    _module(is_arch_support_pdl()).write(
        rows,
        loc,
        k_nope,
        k_pe.view(n, -1),
        reserved_skip_index,
        page_size,
        page_stride_bytes,
    )
