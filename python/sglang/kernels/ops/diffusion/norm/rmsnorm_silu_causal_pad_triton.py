# SPDX-License-Identifier: Apache-2.0
"""Bit-exact affine RMS norm + SiLU written straight into a 3x3 causal conv's
replicate-padded input.

The HunyuanVideo-1.5 VAE runs ``conv3x3(pad_replicate(silu(norm(x))))`` with
``norm(x) = F.normalize(x, dim=1) * scale * gamma + bias`` (``bias = 0``).
Under autocast ``x`` and ``gamma`` are half precision, the norm promotes the
activation to fp32, and everything up to the conv stays fp32, so eager spends
seven full-size fp32 passes per norm (divide, scale, affine, add, SiLU, the
replicate pad, and the conv's autocast cast) before the conv reads it.

``rmsnorm_silu_causal_pad(x, denominator, gamma, scale, out)`` keeps aten's
``x.norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)`` reduction (its order is
the reference's) and replays the rest with aten's own IEEE operations, writing
the fp32 result rounded once to ``out.dtype`` at its replicate-padded position:

- ``fp32(x) / denominator`` with ``div.rn.f32``;
- times ``fp32(scale)`` and ``fp32(gamma)`` with ``mul.rn.f32``;
- plus ``0.0`` with ``add.rn.f32`` (keeps the sign of zero);
- aten's SiLU ``y / (1 + expf(-y))`` (``tl.exp`` is an approximation;
  ``silu_f32`` replays CUDA's ``expf``), rounded once to ``out.dtype`` -- the
  single rounding the conv's autocast cast applies to the padded fp32
  activation.

``out`` is the destination ``[B, C, T + 2, H + 2, W + 2]``: the
``(1, 1, 1, 1, 2, 0)`` replicate padding of a causal 3x3 kernel, i.e. spatial
replicate by one on each side and two leading temporal frames replicated from
frame 0. Its dtype is the dtype the following conv reads the activation in --
under autocast that is the autocast dtype, which may differ from ``x.dtype``;
the store is then the single rounding the eager conv's autocast cast performs.
Callers verify the first call with ``BitExactFusionGate`` and keep the
eager chain as the fallback.

Reference: ``F.pad(F.silu(F.normalize(x, dim=1) * scale * gamma + 0.0),
(1, 1, 1, 1, 2, 0), mode="replicate").to(out.dtype)``.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.kernels.numerics import div_rn_f32, mul_rn_f32, silu_f32

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_TILE = 1024
_MAX_BLOCK_W = 128
_CAUSAL_PAD = (1, 1, 1, 1, 2, 0)


@triton.jit
def _add_rn_zero(y):
    # aten's ``+ 0.0`` is a rounding-free add that still normalises -0.0 to +0.0.
    return tl.inline_asm_elementwise(
        asm="add.rn.f32 $0, $1, 0f00000000;",
        constraints="=f,f",
        args=[y],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _rmsnorm_silu_causal_pad_kernel(
    x_ptr,
    den_ptr,
    gamma_ptr,
    out_ptr,
    T,
    H,
    W,
    scale,
    C: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_w = tl.program_id(0)
    pid_r = tl.program_id(1)
    plane = tl.program_id(2)
    b = plane // C
    c = plane - b * C

    T_OUT = T + 2
    H_OUT = H + 2
    W_OUT = W + 2
    rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    row_mask = rows < T_OUT * H_OUT
    t_out = rows // H_OUT
    h_out = rows - t_out * H_OUT
    # causal time pad: two leading frames replicate frame 0, no trailing pad.
    src_t = tl.maximum(t_out - 2, 0)
    src_h = tl.minimum(tl.maximum(h_out - 1, 0), H - 1)
    ws = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = ws < W_OUT
    src_w = tl.minimum(tl.maximum(ws - 1, 0), W - 1)

    spatial = T * H * W
    src_off = ((src_t[:, None] * H + src_h[:, None]) * W + src_w[None, :]).to(tl.int64)
    mask = row_mask[:, None] & w_mask[None, :]
    denominator = tl.load(
        den_ptr + b.to(tl.int64) * spatial + src_off, mask=mask, other=1.0
    ).to(tl.float32)
    x = tl.load(
        x_ptr + plane.to(tl.int64) * spatial + src_off, mask=mask, other=0.0
    ).to(tl.float32)
    gamma = tl.load(gamma_ptr + c).to(tl.float32)

    y = div_rn_f32(x, denominator)
    y = mul_rn_f32(y, scale)
    y = mul_rn_f32(y, gamma)
    y = _add_rn_zero(y)
    y = silu_f32(y)

    spatial_out = T_OUT * H_OUT * W_OUT
    dst_off = (rows[:, None] * W_OUT + ws[None, :]).to(tl.int64)
    tl.store(
        out_ptr + plane.to(tl.int64) * spatial_out + dst_off,
        y.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def can_use_rmsnorm_silu_causal_pad(
    x: torch.Tensor,
    denominator: torch.Tensor,
    gamma: torch.Tensor,
    out: torch.Tensor,
) -> bool:
    """True when :func:`rmsnorm_silu_causal_pad` can fill ``out`` from ``x``.

    ``denominator`` must be FP32: it carries the chain's dtype (autocast
    promotes the norm on half activations; the half chain outside autocast is
    not replayed here). ``out`` carries the dtype the following conv reads the
    activation in -- under autocast that is the autocast dtype and may differ
    from ``x.dtype``; the store is then the one rounding the eager conv cast
    performs. Never raises.
    """
    return (
        isinstance(x, torch.Tensor)
        and isinstance(denominator, torch.Tensor)
        and isinstance(gamma, torch.Tensor)
        and isinstance(out, torch.Tensor)
        and x.is_cuda
        and torch.version.hip is None
        and not torch.compiler.is_compiling()
        and x.dim() == 5
        and x.numel() > 0
        and x.dtype in _SUPPORTED_DTYPES
        and x.is_contiguous()
        and denominator.device == x.device
        and denominator.dtype == torch.float32
        and denominator.shape == (x.shape[0], 1, x.shape[2], x.shape[3], x.shape[4])
        and denominator.is_contiguous()
        and gamma.device == x.device
        and gamma.dtype in _SUPPORTED_DTYPES
        and gamma.numel() == x.shape[1]
        and gamma.is_contiguous()
        and out.device == x.device
        and out.dtype in _SUPPORTED_DTYPES
        and out.shape == (x.shape[0], x.shape[1], *(s + 2 for s in x.shape[2:]))
        and out.is_contiguous()
        # CUDA grid limits and 32-bit per-plane offsets (#54919).
        and x.shape[0] * x.shape[1] <= 65535
        and x.shape[2] * x.shape[3] * x.shape[4] < 2**31
        and out.shape[2] * out.shape[3] * out.shape[4] < 2**31
    )


def rmsnorm_silu_causal_pad(
    x: torch.Tensor,
    denominator: torch.Tensor,
    gamma: torch.Tensor,
    scale: float,
    out: torch.Tensor,
) -> None:
    """Fill ``out`` with the replicate-padded causal input of the next conv.

    ``out[..., t + 1, h + 1, w + 1] = silu((x / denominator) * scale * gamma + 0.0)``
    in fp32, rounded once to ``out.dtype``, with the ``(1, 1, 1, 1, 2, 0)``
    replicate border. Guard with :func:`can_use_rmsnorm_silu_causal_pad`.
    """
    if not can_use_rmsnorm_silu_causal_pad(x, denominator, gamma, out):
        raise ValueError("unsupported RMSNorm+SiLU causal-pad inputs")
    _, channels, t, h, w = x.shape
    w_out = w + _CAUSAL_PAD[0] + _CAUSAL_PAD[1]
    block_w = min(triton.next_power_of_2(w_out), _MAX_BLOCK_W)
    block_r = max(1, _TILE // block_w)
    grid = (
        triton.cdiv(w_out, block_w),
        triton.cdiv((t + 2) * (h + 2), block_r),
        x.shape[0] * channels,
    )
    _rmsnorm_silu_causal_pad_kernel[grid](
        x,
        denominator,
        gamma,
        out,
        t,
        h,
        w,
        float(scale),
        C=channels,
        BLOCK_W=block_w,
        BLOCK_R=block_r,
        num_warps=4,
    )
