from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.jit.utils.common import is_sail_runtime
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module


def _load_per_token_quant_fp8_module(
    dtype: torch.dtype, *, global_dispatch: bool
) -> Module:
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise RuntimeError(
            f"Unsupported dtype {dtype}. Supported: float16, bfloat16, float32"
        )
    use_fast_math = current_arch().is_sm(9, 0)
    math_mode = "fast_math" if use_fast_math else "precise_math"
    # SAIL ships its own persistent-prefill / small-batch-decode kernels.
    cuda_file = (
        "sail/per_token_quant_fp8.cuh"
        if is_sail_runtime()
        else "gemm/per_token_quant_fp8.cuh"
    )
    args = make_cpp_args(dtype)
    wrappers = [("per_token_quant_fp8", f"per_token_quant_fp8<{args}>")]
    if global_dispatch:
        if is_sail_runtime():
            raise NotImplementedError("Global quantization dispatch requires CUDA")
        wrappers.append(
            (
                "per_token_quant_fp8_with_dispatch",
                f"per_token_quant_fp8_with_dispatch<{args}>",
            )
        )
    return load_jit(
        "per_token_quant_fp8",
        math_mode,
        *(("global_dispatch",) if global_dispatch else ()),
        *args,
        cuda_files=[cuda_file],
        cuda_wrappers=wrappers,
        extra_cuda_cflags=["--use_fast_math"] if use_fast_math else [],
    )


@cache_once
def _jit_per_token_quant_fp8_module(dtype: torch.dtype) -> Module:
    return _load_per_token_quant_fp8_module(dtype, global_dispatch=False)


@cache_once
def _jit_per_token_quant_fp8_with_dispatch_module(dtype: torch.dtype) -> Module:
    return _load_per_token_quant_fp8_module(dtype, global_dispatch=True)


@register_custom_op(
    op_name="per_token_quant_fp8",
    mutates_args=["output_q", "output_s"],
)
def per_token_quant_fp8(
    input: torch.Tensor,
    output_q: torch.Tensor,
    output_s: torch.Tensor,
) -> None:
    """Dynamically quantize each row to FP8 E4M3."""
    module = _jit_per_token_quant_fp8_module(input.dtype)
    module.per_token_quant_fp8(input, output_q, output_s.view(output_s.shape[0], 1))


def per_token_quant_fp8_with_dispatch(
    input: torch.Tensor,
    output_q: torch.Tensor,
    output_s: torch.Tensor,
    dispatch_num_tokens: int,
) -> None:
    """Quantize local rows using the gathered row count for dispatch.

    CP shards must retain the global CTA/warp choice, including its legacy
    zero-scale behavior, instead of dispatching by the smaller local count.
    """
    module = _jit_per_token_quant_fp8_with_dispatch_module(input.dtype)
    module.per_token_quant_fp8_with_dispatch(
        input, output_q, output_s.view(output_s.shape[0], 1), dispatch_num_tokens
    )
