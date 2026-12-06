"""sgl-kernel-xpu in-place indexed AdaLN modulation and gated residual (bf16)."""

import torch

try:
    from sgl_kernel import indexed_gate_bf16_ as _indexed_gate_bf16_
    from sgl_kernel import indexed_scale_shift_bf16_ as _indexed_scale_shift_bf16_
except ImportError:  # sgl-kernel-xpu builds before sgl-project/sgl-kernel-xpu#627
    _indexed_gate_bf16_ = _indexed_scale_shift_bf16_ = None


def can_use_indexed_modulation_sycl() -> bool:
    """Whether the ops exist; their shape and dtype contract is the Triton kernels'."""
    return _indexed_scale_shift_bf16_ is not None


def indexed_scale_shift_bf16_sycl_(
    x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, indices: torch.Tensor
) -> torch.Tensor:
    """In place: ``x = bf16(x * (1 + scale[indices]) + shift[indices])``."""
    return _indexed_scale_shift_bf16_(x, shift, scale, indices)


def indexed_gate_bf16_sycl_(
    x: torch.Tensor, gate: torch.Tensor, other: torch.Tensor, indices: torch.Tensor
) -> torch.Tensor:
    """In place: ``x += bf16(gate[indices] * other)``; ``other`` is a reduced tensor."""
    return _indexed_gate_bf16_(x, gate, other, indices)
