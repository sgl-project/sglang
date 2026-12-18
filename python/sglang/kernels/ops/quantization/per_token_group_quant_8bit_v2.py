"""JIT port of ``sgl_per_token_group_quant_8bit_v2``.

``sglang.kernels.ops.quantization.per_token_group_quant`` is the default CUDA
path. This kernel still serves the row-major UE8M0 layout stored as fp32
power-of-two scales outside the Hopper BF16 group32 fast path (see
``fp8_kernel._run_per_token_group_quant_8bit_kernel``), and is the perf baseline
for the per_token_group_quant benchmarks.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.kernel_api_logging import debug_kernel_api
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_module(in_dtype: torch.dtype, out_dtype: torch.dtype, use_pdl: bool) -> Module:
    args = make_cpp_args(in_dtype, out_dtype, use_pdl)
    return load_jit(
        "per_token_group_quant_8bit_v2",
        *args,
        cuda_files=["gemm/per_token_group_quant_8bit_v2.cuh"],
        cuda_wrappers=[
            (
                "per_token_group_quant_8bit_v2",
                f"PerTokenGroupQuant8bitV2Kernel<{args}>::run",
            )
        ],
        # Match the AOT sgl-kernel build (-use_fast_math) so the FP8 scale
        # division/rounding is bit-identical to sgl_per_token_group_quant_8bit_v2.
        extra_cuda_cflags=["--use_fast_math"],
    )


@register_custom_op(
    op_name="per_token_group_quant_8bit_v2",
    mutates_args=["output_q", "output_s"],
)
def _per_token_group_quant_8bit_v2_custom_op(
    input: torch.Tensor,
    output_q: torch.Tensor,
    output_s: torch.Tensor,
    group_size: int,
    scale_ue8m0: bool = False,
    fuse_silu_and_mul: bool = False,
    masked_m: Optional[torch.Tensor] = None,
) -> None:
    """Opaque custom-op boundary around the JIT v2 kernel.

    Registering this as a custom op (instead of calling the tvm-ffi module
    directly) keeps torch.compile / piecewise-CUDA-graph from tracing into the
    tvm-ffi ``Function.__call__`` (which Dynamo cannot trace). All shape-derived
    scalars are computed here and passed to the kernel.

    Layouts (matching the AOT v2):
      vanilla:                   input (num_tokens, hidden), output_q (num_tokens, hidden)
      fuse_silu_and_mul:         input (num_tokens, hidden*2), output_q (num_tokens, hidden)
      fuse_silu_and_mul+masked:  input (num_experts, tokens_pad, hidden*2),
                                 output_q (num_experts, tokens_pad, hidden), masked_m (num_experts,)
    """
    masked_layout = masked_m is not None
    if masked_layout:
        if input.dim() != 3 or output_q.dim() != 3 or output_s.dim() != 3:
            raise ValueError(
                "masked_m layout requires 3D input, output_q, and output_s, "
                f"got input={input.dim()}D, output_q={output_q.dim()}D, "
                f"output_s={output_s.dim()}D"
            )
        if (
            output_s.shape[0] < input.shape[0]
            or masked_m.dim() < 1
            or masked_m.shape[0] < input.shape[0]
        ):
            raise ValueError(
                "output_s/masked_m expert dim is smaller than input.shape[0]"
            )
    else:
        if (
            input.dim() < 2
            or output_q.dim() != input.dim()
            or output_s.dim() != input.dim()
        ):
            raise ValueError(
                "input, output_q, and output_s must have matching rank >= 2, "
                f"got input={input.dim()}D, output_q={output_q.dim()}D, "
                f"output_s={output_s.dim()}D"
            )
    if input.shape[:-1] != output_q.shape[:-1]:
        raise ValueError(
            f"input leading shape {tuple(input.shape[:-1])} must match "
            f"output_q leading shape {tuple(output_q.shape[:-1])}"
        )
    if output_q.shape[-1] % group_size != 0:
        raise ValueError(
            f"output_q last dim ({output_q.shape[-1]}) must be divisible "
            f"by group_size ({group_size})"
        )
    expected_in_last = output_q.shape[-1] * (2 if fuse_silu_and_mul else 1)
    if input.shape[-1] != expected_in_last:
        raise ValueError(
            f"input last dim ({input.shape[-1]}) must equal {expected_in_last} "
            f"(fuse_silu_and_mul={fuse_silu_and_mul})"
        )
    numel = input.numel()
    num_groups = numel // group_size // (2 if fuse_silu_and_mul else 1)
    if num_groups == 0:  # empty input -> grid 0 -> cudaErrorInvalidConfiguration
        return
    num_local_experts = input.shape[0] if masked_layout else 1
    last = output_q.dim() - 1
    hidden_dim_num_groups = output_q.shape[last] // group_size
    num_tokens_per_expert = output_q.shape[last - 1]
    expected_scale_cols = (
        (hidden_dim_num_groups + 3) // 4
        if output_s.dtype == torch.int32
        else hidden_dim_num_groups
    )

    # Validate output_s dtype, capacity, and physical layout:
    # 1) Packed UE8M0 uses column-major int32 storage (unit token stride and
    #    non-overlapping column stride), including tight T == 1 (1, 1) views.
    # 2) Contiguous FP32 UE8M0 scales (including transposed singleton [T, 1]
    #    views with stride (1, T) and unmasked 3D+ batches) use row-major FP32.
    if output_s.dtype == torch.int32:
        if not scale_ue8m0:
            raise ValueError("int32 packed output_s requires scale_ue8m0=True")
        if num_tokens_per_expert > 1 and output_s.stride(last - 1) != 1:
            raise ValueError(
                "Packed int32 UE8M0 output_s must be column-major "
                "with unit token stride"
            )
        if (
            expected_scale_cols > 1
            and output_s.stride(last) < num_tokens_per_expert
        ):
            raise ValueError(
                "Packed int32 UE8M0 output_s column stride must be "
                ">= num_tokens_per_expert"
            )
        is_column_major = True
    elif output_s.dtype == torch.float32:
        if scale_ue8m0:
            if output_s.is_contiguous():
                is_column_major = False
            elif output_s.stride(last - 1) < output_s.stride(last):
                raise ValueError(
                    "Column-major UE8M0 scales require int32 packed output_s; "
                    "got float32"
                )
            else:
                is_column_major = False
        else:
            is_column_major = output_s.stride(last - 1) < output_s.stride(last)
    else:
        raise ValueError(f"Unsupported output_s dtype: {output_s.dtype}")

    if is_column_major:
        if not masked_layout and input.dim() > 2:
            raise ValueError("Unmasked column-major scales require 2D tensors")
        if (
            output_s.shape[last - 1] < num_tokens_per_expert
            or output_s.shape[last] < expected_scale_cols
        ):
            raise ValueError(
                f"output_s shape {tuple(output_s.shape)} is too small for "
                f"({num_tokens_per_expert}, {expected_scale_cols})"
            )
    else:
        # Row-major kernel indexes output_s flat by offset_num_groups.
        if not output_s.is_contiguous():
            raise ValueError("Row-major float32 output_s must be contiguous")
        if not masked_layout and input.dim() > 2:
            if output_s.shape[:-2] != output_q.shape[:-2]:
                raise ValueError(
                    f"output_s batch shape {tuple(output_s.shape[:-2])} must "
                    f"match output_q batch shape {tuple(output_q.shape[:-2])}"
                )
        row_tokens_ok = (
            output_s.shape[last - 1] == num_tokens_per_expert
            if input.dim() > 2
            else output_s.shape[last - 1] >= num_tokens_per_expert
        )
        if not row_tokens_ok or output_s.shape[last] != hidden_dim_num_groups:
            raise ValueError(
                f"Row-major output_s shape {tuple(output_s.shape)} does not "
                f"match output_q ({num_tokens_per_expert}, "
                f"{hidden_dim_num_groups})"
            )
    scale_expert_stride = output_s.stride(0) if masked_layout else 0
    scale_hidden_stride = output_s.stride(last)

    module = _jit_module(input.dtype, output_q.dtype, is_arch_support_pdl())
    module.per_token_group_quant_8bit_v2(
        input,
        output_q,
        output_s,
        masked_m if masked_layout else input,  # unused (nullptr) when not masked
        int(group_size),
        bool(scale_ue8m0),
        bool(fuse_silu_and_mul),
        bool(masked_layout),
        int(num_groups),
        int(num_local_experts),
        bool(is_column_major),
        int(hidden_dim_num_groups),
        int(num_tokens_per_expert),
        int(scale_expert_stride),
        int(scale_hidden_stride),
    )


@debug_kernel_api
def per_token_group_quant_8bit_v2(
    input: torch.Tensor,
    output_q: torch.Tensor,
    output_s: torch.Tensor,
    group_size: int,
    scale_ue8m0: bool = False,
    fuse_silu_and_mul: bool = False,
    masked_m: Optional[torch.Tensor] = None,
) -> None:
    """JIT port of sgl_per_token_group_quant_8bit_v2.

    Wraps the registered custom op so torch.compile / piecewise CUDA graph treat
    the tvm-ffi kernel call as an opaque boundary. The kernel uses a fixed absmax
    floor of 1e-10 and the output dtype's quantization range: [-448, 448] for
    FP8 E4M3 or [-128, 127] for INT8.
    """
    _per_token_group_quant_8bit_v2_custom_op(
        input=input,
        output_q=output_q,
        output_s=output_s,
        group_size=group_size,
        scale_ue8m0=scale_ue8m0,
        fuse_silu_and_mul=fuse_silu_and_mul,
        masked_m=masked_m,
    )
