"""NPU page2d RoPE dispatch; the compute is the reusable rope op from sgl-kernel-npu."""

from __future__ import annotations

import os

import torch


def _impl() -> str:
    return os.environ.get("UOCR2_PAGE2D_ROPE_IMPL", "lossless")


def _bf16_exact(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, head_dim: int
) -> torch.Tensor:
    t = x.shape[0]
    v = x.view(t, -1, head_dim)
    half = head_dim // 2
    xl, xh = v[..., :half], v[..., half:]
    out = torch.empty_like(v)
    out[..., :half] = xl * cos[:, None, :half] - xh * sin[:, None, :half]
    out[..., half:] = xh * cos[:, None, half:] + xl * sin[:, None, half:]
    return out.view_as(x)


def _single(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, head_dim: int
) -> torch.Tensor:
    if _impl() == "bf16_exact":
        return _bf16_exact(x, cos, sin, head_dim)
    from sgl_kernel_npu.operators.rope.rotary_mul import rotary_mul

    t = x.shape[0]
    out = rotary_mul(
        x.view(1, t, x.shape[1] // head_dim, head_dim),
        cos.view(1, t, 1, head_dim),
        sin.view(1, t, 1, head_dim),
        "half",
    )
    return out.reshape(x.shape)


def apply_page2d_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, head_dim: int
) -> torch.Tensor:
    return _single(x, cos, sin, head_dim)


def apply_page2d_rope_pair(x, y, cos, sin, head_dim):
    return _single(x, cos, sin, head_dim), _single(y, cos, sin, head_dim)


def apply_page2d_rope_quad(
    x1, y1, cos1, sin1, head_dim1, x2, y2, cos2, sin2, head_dim2
):
    return (
        _single(x1, cos1, sin1, head_dim1),
        _single(y1, cos1, sin1, head_dim1),
        _single(x2, cos2, sin2, head_dim2),
        _single(y2, cos2, sin2, head_dim2),
    )
