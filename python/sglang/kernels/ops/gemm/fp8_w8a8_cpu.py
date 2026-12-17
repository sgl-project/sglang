"""CPU W8A8 FP8 GEMM entry points backed by the ``sgl_kernel`` CPU extension."""

import torch


def fp8_w8a8_supported_cpu() -> bool:
    """Whether this build and CPU can run the native AMX-FP8 W8A8 GEMM."""
    import sgl_kernel  # noqa: F401

    try:
        supported = torch.ops.sgl_kernel.fp8_w8a8_supported_cpu
    except AttributeError:
        # Older CPU wheels provide W8A16 but not the W8A8 probe.
        return False
    return supported()


def fp8_scaled_mm_with_quant_cpu(
    act: torch.Tensor,
    act_scales: torch.Tensor | None,
    channelwise: bool,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    bias: torch.Tensor | None,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Quantize ``act`` to FP8 (dynamic per-row or static) and run the packed GEMM."""
    import sgl_kernel  # noqa: F401

    return torch.ops.sgl_kernel.fp8_scaled_mm_with_quant(
        act, act_scales, channelwise, weight, weight_scales, bias, output_dtype
    )


def float8_linear_cpu(
    input: torch.Tensor,
    input_scales: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    bias: torch.Tensor | None,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Packed FP8 GEMM on already-quantized activations."""
    import sgl_kernel  # noqa: F401

    return torch.ops.sgl_kernel.float8_linear_cpu(
        input, input_scales, weight, weight_scales, bias, output_dtype
    )
