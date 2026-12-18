"""CPU FP8 linear with ISA dispatch in the AOT extension."""

import torch


def fp8_scaled_mm_cpu(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    block_size: list[int],
    bias: torch.Tensor | None,
    input_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    import sgl_kernel  # noqa: F401

    ops = torch.ops.sgl_kernel
    try:
        ops.fp8_linear_prepack_cpu
    except AttributeError:
        # Older CPU wheels have separate block and per-tensor W8A16 schemas.
        if bias is not None:
            bias = bias.float().contiguous()
        flat = x.reshape(-1, x.shape[-1])
        if not block_size:
            out = ops.fp8_per_tensor_scaled_mm_cpu(
                flat.contiguous(), weight, scales, bias, x.dtype, True
            )
        else:
            out = ops.fp8_scaled_mm_cpu(
                flat, weight, scales, block_size, bias, x.dtype, True
            )
        return out.view(*x.shape[:-1], weight.shape[0])
    return ops.fp8_scaled_mm_cpu(
        x, weight, scales, block_size, bias, x.dtype, True, input_scale
    )
