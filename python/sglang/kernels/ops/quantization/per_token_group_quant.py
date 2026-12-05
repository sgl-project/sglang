from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    get_activation_cuda_cflags,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.kernel_api_logging import debug_kernel_api
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SUPPORTED_INPUT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_SUPPORTED_OUTPUT_DTYPES = (torch.float8_e4m3fn, torch.int8)
_SUPPORTED_GROUP_SIZES = (16, 32, 64, 128, 256)
_V2_SUPPORTED_GROUP_SIZES = (16, 32, 64, 128)


@cache_once
def _jit_module(
    in_dtype: torch.dtype,
    out_dtype: torch.dtype,
    group_size: int,
    scale_ue8m0: bool,
    scale_packed: bool,
    row_major: bool,
    aligned: bool,
    fuse_silu_and_mul: bool,
    masked_layout: bool,
    use_pdl: bool,
    sorted_layout: bool = False,
    silu_and_mul_mode: str = "legacy",
) -> Module:
    assert in_dtype in _SUPPORTED_INPUT_DTYPES
    assert out_dtype in _SUPPORTED_OUTPUT_DTYPES
    assert group_size in _SUPPORTED_GROUP_SIZES
    if silu_and_mul_mode not in ("legacy", "dense"):
        raise ValueError(f"Unknown silu_and_mul_mode: {silu_and_mul_mode}")
    dense = silu_and_mul_mode == "dense"
    if dense and not (
        fuse_silu_and_mul
        and in_dtype in (torch.bfloat16, torch.float16)
        and out_dtype == torch.float8_e4m3fn
        and group_size == 128
        and not sorted_layout
    ):
        raise ValueError(
            "dense mode requires flat or masked BF16/FP16 SiLU+mul, FP8 output and "
            "group_size=128"
        )
    # Only the dense variants add a flag; legacy launcher arguments stay intact.
    trait_args = make_cpp_args(
        in_dtype,
        out_dtype,
        group_size,
        scale_ue8m0,
        scale_packed,
        row_major,
        aligned,
        fuse_silu_and_mul,
        use_pdl,
        *([True] if dense else []),
    )
    assert not (masked_layout and sorted_layout)
    layout = "masked" if masked_layout else ("sorted" if sorted_layout else "flat")
    launcher = f"PerTokenGroupQuant{layout.capitalize()}Kernel"
    return load_jit(
        "per_token_group_quant",
        *trait_args,
        layout,
        cuda_files=["gemm/per_token_group_quant.cuh"],
        cuda_wrappers=[("per_token_group_quant", f"{launcher}<{trait_args}>::run")],
        extra_cuda_cflags=get_activation_cuda_cflags()
        if dense
        else ["--use_fast_math"],
    )


def _infer_scale_layout(
    output_s: torch.Tensor, scale_ue8m0: bool, num_groups: int
) -> Tuple[bool, bool]:
    """Return ``(row_major, aligned)`` for ``output_s``.

    Column-major (transposed) scale buffers have token stride 1 and a larger
    group stride; row-major buffers are contiguous.
    """
    row_major = output_s.stride(-2) >= output_s.stride(-1)
    if output_s.dtype == torch.int32:
        if not scale_ue8m0:
            raise ValueError("int32-packed scale buffers require scale_ue8m0=True")
        aligned = num_groups % 4 == 0
        return row_major, aligned
    if output_s.dtype == torch.float32:
        return row_major, True
    raise ValueError(f"Unsupported output_s dtype {output_s.dtype}")


def _run_v2_fp32_ue8m0_fallback(
    input: torch.Tensor,
    output_q: torch.Tensor,
    output_s: torch.Tensor,
    group_size: int,
    *,
    fuse_silu_and_mul: bool = False,
    masked_m: Optional[torch.Tensor] = None,
) -> None:
    """Run v2 FP32 UE8M0 quantization, staging non-contiguous views safely.

    v2 assumes contiguous output_q and treats column-major UE8M0 scales
    (stride(-2) < stride(-1)) as packed uint8-in-int32, so stage any
    non-contiguous or column-major output buffers and copy back into place.
    """
    from sglang.kernels.ops.quantization.per_token_group_quant_8bit_v2 import (
        per_token_group_quant_8bit_v2,
    )

    copy_q = not output_q.is_contiguous()
    v2_q = (
        torch.empty(output_q.shape, device=output_q.device, dtype=output_q.dtype)
        if copy_q
        else output_q
    )
    copy_s = (
        not output_s.is_contiguous()
        or output_s.stride(-1) != 1
        or (output_s.ndim >= 2 and output_s.stride(-2) < output_s.stride(-1))
    )
    v2_s = (
        torch.empty(output_s.shape, device=output_s.device, dtype=torch.float32)
        if copy_s
        else output_s
    )
    per_token_group_quant_8bit_v2(
        input,
        v2_q,
        v2_s,
        group_size,
        scale_ue8m0=True,
        fuse_silu_and_mul=fuse_silu_and_mul,
        masked_m=masked_m,
    )
    if copy_q:
        output_q.copy_(v2_q)
    if copy_s:
        output_s.copy_(v2_s)


@register_custom_op(
    op_name="per_token_group_quant",
    mutates_args=["output_q", "output_s"],
)
def _per_token_group_quant_custom_op(
    input: torch.Tensor,
    output_q: torch.Tensor,
    output_s: torch.Tensor,
    group_size: int,
    scale_ue8m0: bool = False,
    fuse_silu_and_mul: bool = False,
    masked_m: Optional[torch.Tensor] = None,
    expected_m: Optional[int] = None,
    sorted_token_ids: Optional[torch.Tensor] = None,
    num_tokens_post_padded: Optional[torch.Tensor] = None,
    num_valid_tokens: int = 0,
    silu_and_mul_mode: str = "legacy",
) -> None:
    if (
        scale_ue8m0
        and output_s.dtype == torch.float32
        and output_s.ndim == 2
        and input.is_contiguous()
        and not fuse_silu_and_mul
        and masked_m is None
        and sorted_token_ids is None
    ):
        needs_v2_align = bool(
            input.data_ptr() % 32 or (input.stride(-2) * input.element_size()) % 32
        )
        if output_s.is_contiguous():
            # Contiguity ignores singleton strides. Give both launchers a row-major
            # view of the same FP32 storage so v2 cannot mistake it for packed scales.
            scale_strides = (max(output_s.shape[1], 1), 1)
            if output_s.stride() != scale_strides:
                output_s = output_s.as_strided(output_s.shape, scale_strides)
            # Query the input device at execution time: no import-time CUDA/NVML
            # dependency and no device/pointer introspection in Dynamo tracing.
            if group_size in _V2_SUPPORTED_GROUP_SIZES and (
                torch.cuda.get_device_capability(input.device)[0] != 9
                or needs_v2_align
                or input.dtype == torch.float16
            ):
                _run_v2_fp32_ue8m0_fallback(input, output_q, output_s, group_size)
                return
        elif group_size in _V2_SUPPORTED_GROUP_SIZES and (
            needs_v2_align or input.dtype == torch.float16
        ):
            _run_v2_fp32_ue8m0_fallback(input, output_q, output_s, group_size)
            return
    num_groups = output_q.shape[-1] // group_size
    row_major, aligned = _infer_scale_layout(output_s, scale_ue8m0, num_groups)
    module = _jit_module(
        input.dtype,
        output_q.dtype,
        int(group_size),
        bool(scale_ue8m0),
        output_s.dtype == torch.int32,
        row_major,
        aligned,
        bool(fuse_silu_and_mul),
        masked_m is not None,
        is_arch_support_pdl(),
        sorted_token_ids is not None,
        silu_and_mul_mode,
    )
    if masked_m is not None:
        module.per_token_group_quant(
            input, output_q, output_s, masked_m, int(expected_m or -1)
        )
    elif sorted_token_ids is not None:
        module.per_token_group_quant(
            input,
            output_q,
            output_s,
            sorted_token_ids,
            num_tokens_post_padded,
            num_valid_tokens,
        )
    else:
        module.per_token_group_quant(input, output_q, output_s)


def _allocate_outputs(
    input: torch.Tensor,
    group_size: int,
    out_dtype: torch.dtype,
    scale_ue8m0: bool,
    column_major_scales: bool,
    fuse_silu_and_mul: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Allocate ``(output_q, output_s)`` in the requested major mode / scale
    format, selected by ``(column_major_scales, scale_ue8m0)``."""
    hidden = input.shape[-1] // (2 if fuse_silu_and_mul else 1)
    out_shape = (*input.shape[:-1], hidden)
    output_q = torch.empty(out_shape, device=input.device, dtype=out_dtype)

    num_groups = hidden // group_size
    if scale_ue8m0 and not column_major_scales:
        # Row-major packed UE8M0: int32 [..., ceil(ng/4)] contiguous (an
        # unaligned ng leaves a partially-used last int32 that the kernel zero-
        # pads). The shared create_*_output_scale helper does not produce this
        # layout.
        output_s = torch.empty(
            (*out_shape[:-1], (num_groups + 3) // 4),
            device=input.device,
            dtype=torch.int32,
        )
    else:
        from sglang.kernels.ops.quantization.fp8_kernel import (
            create_per_token_group_quant_fp8_output_scale,
        )

        output_s = create_per_token_group_quant_fp8_output_scale(
            x_shape=out_shape,
            device=input.device,
            group_size=group_size,
            column_major_scales=column_major_scales,
            scale_tma_aligned=column_major_scales,
            scale_ue8m0=scale_ue8m0,
        )
    return output_q, output_s


@debug_kernel_api
def per_token_group_quant(
    input: torch.Tensor,
    output_q: Optional[torch.Tensor] = None,
    output_s: Optional[torch.Tensor] = None,
    group_size: int = 128,
    scale_ue8m0: bool = False,
    fuse_silu_and_mul: bool = False,
    masked_m: Optional[torch.Tensor] = None,
    expected_m: Optional[int] = None,
    *,
    out_dtype: Optional[torch.dtype] = None,
    column_major_scales: bool = False,
    sorted_token_ids: Optional[torch.Tensor] = None,
    num_tokens_post_padded: Optional[torch.Tensor] = None,
    num_valid_tokens: int = 0,
    silu_and_mul_mode: Literal["legacy", "dense"] = "legacy",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-token-group quantization. Returns ``(output_q, output_s)``.

    ``output_q`` / ``output_s`` are optional: pass them to quantize into
    caller-owned buffers, or omit both to have them allocated per ``out_dtype``
    (default fp8_e4m3), ``scale_ue8m0`` and ``column_major_scales``. Either way
    the two tensors are returned.

    Input / output shapes:
      vanilla:            input [T, hidden],      output_q [T, hidden]
      fuse_silu_and_mul:  input [T, hidden*2],    output_q [T, hidden]
      masked (+ above):   input [E, T_pad, ...],  output_q [E, T_pad, hidden],
                          masked_m [E] int32
    ``output_s`` scale layouts (inferred from a supplied buffer's dtype/strides,
    or allocated to match when omitted):
      float32 contiguous  -> row-major fp32 scales
      float32 transposed  -> col-major fp32 scales (TMA-aligned view)
      int32 transposed    -> col-major UE8M0 bytes packed 4-per-int32
      int32 contiguous    -> row-major UE8M0 bytes packed 4-per-int32
    The packed layouts require ``scale_ue8m0=True``. With a supplied contiguous
    float32 buffer, this flag instead stores the power-of-two scales as FP32.
    Input and FP32 scales must be contiguous. Output rows need unit inner
    stride and 16B alignment; v2 additionally requires contiguous output.
    All buffers must be non-overlapping CUDA tensors. The public
    FP8 dispatch selects this specialization for flat BF16 group32 inputs on
    Hopper with 32B alignment; other architectures and 16B-aligned input views
    use v2. FP16 stays on v2 because the trait kernel's FP16 quantization
    multiplier can overflow. Automatic allocation with ``scale_ue8m0=True``
    continues to produce packed scales.

    With ``fuse_silu_and_mul=True``, ``silu_and_mul_mode="dense"`` matches the
    dense CUDA activation: FP32 SiLU and multiply, then one source-dtype round
    before quantizing. The default retains the existing early SiLU rounding.
    Dense mode supports flat or masked BF16/FP16 inputs, FP8 output and groups
    of 128.

    ``expected_m`` (masked only) is an optional expected-tokens-per-expert hint.

    ``sorted_token_ids`` selects the sorted layout: ``input`` rows follow
    ``moe_align_block_size`` (with ``num_tokens_post_padded`` and
    ``num_valid_tokens = topk_ids.numel()``), and rows the MoE GEMM never reads
    may be skipped and left unwritten.

    Inputs are bf16/fp16; group size is one of 16/32/64/128/256; the quant range
    follows ``output_q.dtype`` (fp8_e4m3: +-448, int8: [-128, 127]).
    """
    if output_q is None:
        assert output_s is None
        output_q, output_s = _allocate_outputs(
            input,
            group_size,
            out_dtype or torch.float8_e4m3fn,
            scale_ue8m0,
            column_major_scales,
            fuse_silu_and_mul,
        )
    else:
        assert output_s is not None
        assert out_dtype is None or out_dtype == output_q.dtype
    _per_token_group_quant_custom_op(
        input=input,
        output_q=output_q,
        output_s=output_s,
        group_size=group_size,
        scale_ue8m0=scale_ue8m0,
        fuse_silu_and_mul=fuse_silu_and_mul,
        masked_m=masked_m,
        expected_m=expected_m,
        sorted_token_ids=sorted_token_ids,
        num_tokens_post_padded=num_tokens_post_padded,
        num_valid_tokens=num_valid_tokens,
        silu_and_mul_mode=silu_and_mul_mode,
    )
    return output_q, output_s
