"""K1: receive-side conversion, TensorRT-LLM NVFP4 MLA row (368 B compact stride, or 360) -> 352 B "nvfp4.fp8rope" record, one launch, int64 row lists, graph-safe, no host sync.

convert_trtrow_to_records(src, dst, src_rows, dst_rows, global_dequant_scale=100/(448*6), recip_scale=True)
  src       uint8 [rows_in, 368 or 360] (view a pool as [rows, stride]); dst uint8 [rows, 352] contiguous
  src_rows / dst_rows  int64 [n] contiguous: dst[dst_rows[i]] = convert(src[src_rows[i]]); entries < 0 are skipped
Numerics = e9's micro "column 3" (FP32 decode with the global scale, RoPE main + residual summed in FP32, one record quantization). recip_scale=True: block scale = amax * fl(1/6) (torch's scalar divide);
False: IEEE amax / 6.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

GLOBAL_DEQUANT_SCALE = 100.0 / (448.0 * 6.0)


@cache_once
def _module() -> Module:
    if torch.cuda.get_device_capability()[0] != 10:
        raise RuntimeError("The fp8rope converter requires SM10x")
    return load_jit(
        "nvfp4_fp8rope_convert_d_sm10x",
        cuda_files=["dsa/nvfp4_fp8rope_core.cuh", "dsa/nvfp4_fp8rope_convert_d.cuh"],
        cuda_wrappers=[
            ("convert", "nvfp4_fp8rope_convert_d::ConvertKernel<true>::run"),
            ("convert_div", "nvfp4_fp8rope_convert_d::ConvertKernel<false>::run"),
        ],
        extra_cuda_cflags=["-O3", "-DNDEBUG"],
    )


def convert_trtrow_to_records(
    src: torch.Tensor,
    dst: torch.Tensor,
    src_rows: torch.Tensor,
    dst_rows: torch.Tensor,
    global_dequant_scale: float = GLOBAL_DEQUANT_SCALE,
    recip_scale: bool = True,
) -> None:
    m = _module()
    (m.convert if recip_scale else m.convert_div)(
        src, dst, src_rows, dst_rows, global_dequant_scale
    )
