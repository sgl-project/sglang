from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)


@cache_once
def _jit_awq_dequantize_module(dtype: torch.dtype) -> Module:
    if dtype not in _SUPPORTED_DTYPES:
        raise ValueError(
            f"Unsupported dtype {dtype} for awq_dequantize. Supported: {_SUPPORTED_DTYPES}"
        )
    min_sm = (8, 0) if dtype == torch.bfloat16 else (7, 5)
    if not current_arch().is_sm_at_least(*min_sm):
        raise RuntimeError(
            f"awq_dequantize ({dtype}) requires CUDA SM{min_sm[0]}{min_sm[1]}+"
        )
    args = make_cpp_args(dtype)
    return load_jit(
        "awq_dequantize",
        *args,
        cuda_files=["gemm/awq_dequantize.cuh"],
        cuda_wrappers=[("awq_dequantize", f"awq_dequantize<{args}>")],
    )


def awq_dequantize(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor,
) -> torch.Tensor:
    module = _jit_awq_dequantize_module(scales.dtype)
    qweight_rows, qweight_cols = qweight.shape
    output = torch.empty(
        (qweight_rows, qweight_cols * 8),
        dtype=scales.dtype,
        device=scales.device,
    )
    module.awq_dequantize(output, qweight, scales, qzeros)
    return output
