"""CPU FP8 activation quantization and weight packing for the W8A8 GEMM."""

import torch


def quantize_fp8e4m3_cpu(
    input: torch.Tensor,
    channelwise: bool,
    scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize to FP8 E4M3: per row over the last dim, or per tensor with ``scale``."""
    import sgl_kernel  # noqa: F401

    return torch.ops.sgl_kernel.quantize_fp8e4m3(input, channelwise, scale)


def float8_linear_prepack_cpu(
    weight: torch.Tensor, scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack an [N, K] FP8 weight and its scales into the native BRGEMM layout."""
    import sgl_kernel  # noqa: F401

    return torch.ops.sgl_kernel.float8_linear_prepack_cpu(weight, scales)
