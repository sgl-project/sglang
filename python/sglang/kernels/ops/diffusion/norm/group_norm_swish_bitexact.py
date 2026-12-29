# SPDX-License-Identifier: Apache-2.0
"""Bit-exact fp32 swish fused after aten GroupNorm (HunyuanImage-3 VAE).

The HunyuanImage-3 VAE runs ``conv(swish(norm(x)))`` blocks through
``nn.GroupNorm(32, C, eps=1e-6, affine=True)`` followed by the model's own
``swish(x) = x * torch.sigmoid(x)`` (not ``F.silu``) in plain fp32: the
HunyuanImage-3 pipeline pins ``vae_precision="fp32"`` with autocast disabled.

aten ``native_group_norm`` keeps its own fp32 Welford statistics (a fixed
thread-block tree that a two-pass ``sum`` / ``sum of squares`` reduction does
not reproduce bit for bit), so this path keeps aten's GroupNorm and fuses only
the two elementwise kernels that follow it -- ``torch.sigmoid`` and the
multiply -- into one pass over the activation:

- sigmoid is aten's CUDA fp32 ``1 / (1 + expf(-x))``: a correctly-rounded
  ``div.rn`` of one over ``1 + cuda_expf(-x)``. ``tl.exp`` is an ``ex2``
  approximation and ``silu_f32`` is a single division ``x / (1 + expf(-x))``,
  which differs from ``x * sigmoid(x)`` by up to one ulp, so neither is used;
- the multiply is the same fp32 multiply the model's ``swish`` performs.

Both ops are pure elementwise IEEE operations on fp32 data, so the fused
kernel matches ``x * torch.sigmoid(x)`` bit for bit on aten's CUDA dispatch.
Callers verify the first call per signature with ``BitExactFusionGate`` and
keep the eager chain as the reference.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.kernels.numerics import cuda_expf

_MAX_NUMEL = 1 << 31
_BLOCK = 1024


@triton.jit
def _swish_f32_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # aten CUDA sigmoid: 1 / (1 + expf(-x)) with correctly-rounded division;
    # swish: x * sigmoid(x) (the model's own helper, not F.silu).
    sig = tl.inline_asm_elementwise(
        asm="div.rn.f32 $0, 0f3F800000, $1;",
        constraints="=f,f",
        args=[1.0 + cuda_expf(-x)],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    tl.store(out_ptr + offs, x * sig, mask=mask)


def can_use_group_norm_swish(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    eps: float,
) -> bool:
    """True when :func:`group_norm_swish` can reproduce the eager chain. Never raises."""
    return (
        isinstance(x, torch.Tensor)
        and x.is_cuda
        and torch.version.hip is None
        and not torch.compiler.is_compiling()
        and not (torch.is_grad_enabled() and x.requires_grad)
        and x.dim() >= 2
        and x.dtype == torch.float32
        and x.is_contiguous()
        and 0 < x.numel() < _MAX_NUMEL
        and isinstance(num_groups, int)
        and num_groups >= 1
        and x.shape[1] % num_groups == 0
        and isinstance(weight, torch.Tensor)
        and isinstance(bias, torch.Tensor)
        and weight.device == bias.device == x.device
        and weight.dtype == bias.dtype == torch.float32
        and weight.shape == bias.shape == (x.shape[1],)
        and weight.is_contiguous()
        and bias.is_contiguous()
        and isinstance(eps, float)
    )


def group_norm_swish(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    num_groups: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """``x * sigmoid(x)`` applied to aten ``F.group_norm(x, ...)`` in one fused pass.

    The GroupNorm itself is aten's (its fp32 statistics are the reference);
    the returned tensor is GroupNorm's fresh output overwritten in place by the
    fused swish kernel. Guard with :func:`can_use_group_norm_swish`.
    """
    if not can_use_group_norm_swish(x, weight, bias, num_groups, eps):
        raise ValueError(
            "unsupported input for group_norm_swish: got x "
            f"{tuple(x.shape)}/{x.dtype} contiguous={x.is_contiguous()}, "
            f"num_groups={num_groups}, eps={eps}"
        )
    out = F.group_norm(x, num_groups, weight=weight, bias=bias, eps=eps)
    n = out.numel()
    with torch.get_device_module().device(x.device):
        _swish_f32_kernel[(triton.cdiv(n, _BLOCK),)](out, out, n, BLOCK=_BLOCK)
    return out


__all__ = ["can_use_group_norm_swish", "group_norm_swish"]
