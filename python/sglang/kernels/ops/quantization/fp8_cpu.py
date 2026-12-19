"""CPU FP8 weight and scale packing."""

import torch


def fp8_linear_prepack_cpu(
    weight: torch.Tensor,
    scales: torch.Tensor,
    block_size: list[int],
    weight_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    import sgl_kernel  # noqa: F401

    try:
        prepack = torch.ops.sgl_kernel.fp8_linear_prepack_cpu
    except AttributeError:
        return torch.ops.sgl_kernel.convert_weight_packed(weight), scales
    return prepack(weight, scales, block_size, weight_only)
