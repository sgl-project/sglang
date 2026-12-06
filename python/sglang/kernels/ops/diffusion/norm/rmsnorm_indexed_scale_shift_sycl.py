"""sgl-kernel-xpu RMSNorm + indexed AdaLN with the eager chain's bf16 roundings."""

import torch

try:
    from sgl_kernel import rmsnorm_indexed_scale_shift as _rmsnorm_indexed_scale_shift
except ImportError:  # sgl-kernel-xpu builds before sgl-project/sgl-kernel-xpu#623
    _rmsnorm_indexed_scale_shift = None


def can_use_rmsnorm_indexed_scale_shift_sycl(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
) -> bool:
    # Mirrors the op's input checks; it raises on anything else.
    return (
        _rmsnorm_indexed_scale_shift is not None
        and x.is_xpu
        and x.dtype == torch.bfloat16
        and x.dim() == 2
        and x.is_contiguous()
        and x.shape[1] > 0
        and weight is not None
        and weight.device == x.device
        and weight.dtype == x.dtype
        and weight.shape == (x.shape[1],)
        and weight.is_contiguous()
        and shift.device == scale.device == indices.device == x.device
        and shift.dtype == scale.dtype == x.dtype
        and shift.dim() == scale.dim() == 2
        and shift.shape == scale.shape
        and shift.shape[1] == x.shape[1]
        and (x.shape[0] == 0 or shift.shape[0] > 0)
        and shift.stride(1) == scale.stride(1) == 1
        and indices.dim() == 1
        and indices.numel() == x.shape[0]
        and indices.dtype in (torch.int32, torch.int64)
        and indices.stride(0) == 1
    )


def rmsnorm_indexed_scale_shift_sycl(
    x: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return _rmsnorm_indexed_scale_shift(x, weight, shift, scale, indices, eps)
