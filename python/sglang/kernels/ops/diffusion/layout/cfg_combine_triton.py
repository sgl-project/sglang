# SPDX-License-Identifier: Apache-2.0
"""One-pass classifier-free-guidance combine for the denoising loop.

``CFGPolicy.combine`` applies the serial CFG formula ``n + s * (p - n)`` to
the positive / negative branch predictions once per denoising step. On the
latent (``[1, 16, 21, 60, 104]`` Wan bf16 or ``[1, 16, 128, 128]`` FLUX bf16)
aten runs it as three elementwise kernels and materializes two latent-sized
temporaries: ``p - n``, then ``s * t``, then ``n + t``.

The serial chain keeps the scalar in fp32 and rounds each of the three
intermediate results back to the latent dtype (RNE, as aten's
``BinaryFunctor<float>`` / ``AUnaryFunctor<float>`` dispatch does for bf16 and
fp16; fp32 needs no rounding). The kernel replays exactly that: subtract in
fp32, round to the storage dtype, multiply by the fp32 scalar, round, add the
negative prediction in fp32, round, and store. Every rounding boundary is
reproduced with inline-asm ``sub.rn.f32`` / ``add.rn.f32`` (blocking FMA
contraction), ``mul_rn_f32`` and ``cvt.rn.{bf16,f16}.f32``, so the output is
bit-identical to the eager chain.

The caller verifies the first call per signature with ``BitExactFusionGate``
and keeps the untouched eager chain as the fallback.
"""

from __future__ import annotations

import math

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.kernels.numerics import mul_rn_f32

_BLOCK = 2048
_MAX_INT32 = 2**31 - 1
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

_ROUND_FP32 = 0
_ROUND_BF16 = 1
_ROUND_FP16 = 2
_ROUND_BY_DTYPE = {
    torch.float32: _ROUND_FP32,
    torch.bfloat16: _ROUND_BF16,
    torch.float16: _ROUND_FP16,
}


@triton.jit
def _round_bf16_f32(value):
    """RNE-round fp32 to bf16 precision, matching torch's CUDA cast.

    ``cvt.rn.bf16.f32`` canonicalizes any NaN to bf16 ``0x7fff`` like the
    eager cast.
    """
    bf = tl.inline_asm_elementwise(
        asm="cvt.rn.bf16.f32 $0, $1;",
        constraints="=h,f",
        args=[value],
        dtype=tl.bfloat16,
        is_pure=True,
        pack=1,
    )
    return bf.to(tl.float32)


@triton.jit
def _round_f16_f32(value):
    """RNE-round fp32 to fp16 precision, matching torch's CUDA cast."""
    hf = tl.inline_asm_elementwise(
        asm="cvt.rn.f16.f32 $0, $1;",
        constraints="=h,f",
        args=[value],
        dtype=tl.float16,
        is_pure=True,
        pack=1,
    )
    return hf.to(tl.float32)


@triton.jit
def _add_rn_f32(x, y):
    return tl.inline_asm_elementwise(
        asm="add.rn.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[x, y],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _sub_rn_f32(x, y):
    return tl.inline_asm_elementwise(
        asm="sub.rn.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[x, y],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _cfg_combine_kernel(
    pos_ptr,
    neg_ptr,
    out_ptr,
    n_elements,
    cfg_scale,
    BLOCK: tl.constexpr,
    ROUND: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    pos = tl.load(pos_ptr + offs, mask=mask).to(tl.float32)
    neg = tl.load(neg_ptr + offs, mask=mask).to(tl.float32)

    # n + s * (p - n), each step rounded to the latent dtype exactly as aten
    # rounds its three elementwise outputs.
    diff = _sub_rn_f32(pos, neg)
    if ROUND == 1:
        diff = _round_bf16_f32(diff)
        scaled = _round_bf16_f32(mul_rn_f32(diff, cfg_scale))
        out = _round_bf16_f32(_add_rn_f32(neg, scaled))
        tl.store(out_ptr + offs, out.to(tl.bfloat16), mask=mask)
    elif ROUND == 2:
        diff = _round_f16_f32(diff)
        scaled = _round_f16_f32(mul_rn_f32(diff, cfg_scale))
        out = _round_f16_f32(_add_rn_f32(neg, scaled))
        tl.store(out_ptr + offs, out.to(tl.float16), mask=mask)
    else:
        scaled = mul_rn_f32(diff, cfg_scale)
        out = _add_rn_f32(neg, scaled)
        tl.store(out_ptr + offs, out, mask=mask)


def _same_layout(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.device == b.device
        and a.dtype is b.dtype
        and a.shape == b.shape
        and a.is_contiguous()
        and b.is_contiguous()
    )


def can_use_cfg_combine(pos: torch.Tensor, neg: torch.Tensor, cfg_scale: float) -> bool:
    """True when ``neg + cfg_scale * (pos - neg)`` can take the fused kernel
    and stays bit-identical. Never raises."""
    try:
        return (
            isinstance(pos, torch.Tensor)
            and isinstance(neg, torch.Tensor)
            and pos.is_cuda
            and pos.dtype in _SUPPORTED_DTYPES
            and _same_layout(pos, neg)
            and 0 < pos.numel() * pos.element_size() <= _MAX_INT32
            and isinstance(cfg_scale, (int, float))
            and not isinstance(cfg_scale, bool)
            and math.isfinite(float(cfg_scale))
            and not (pos.requires_grad or neg.requires_grad)
            and not torch.compiler.is_compiling()
        )
    except Exception:
        return False


def cfg_combine(
    pos: torch.Tensor,
    neg: torch.Tensor,
    cfg_scale: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """``neg + cfg_scale * (pos - neg)`` in one launch, bit-exact vs eager.

    Raises on input the predicate rejects; ``out`` may be a preallocated
    contiguous tensor of the same shape and dtype.
    """
    if not can_use_cfg_combine(pos, neg, cfg_scale):
        raise ValueError(
            "cfg_combine needs contiguous CUDA pos/neg tensors of one dtype "
            f"(bf16/fp16/fp32) under {_MAX_INT32} bytes, a finite cfg_scale and "
            f"no grad tensors; got {getattr(pos, 'dtype', None)} "
            f"{tuple(getattr(pos, 'shape', ()))}"
        )
    if out is None:
        out = torch.empty_like(pos)
    elif (
        out.shape != pos.shape
        or out.dtype is not pos.dtype
        or out.device != pos.device
        or not out.is_contiguous()
    ):
        raise ValueError("cfg_combine out must be contiguous and match pos")
    total = pos.numel()
    grid = (triton.cdiv(total, _BLOCK),)
    with torch.get_device_module().device(pos.device):
        _cfg_combine_kernel[grid](
            pos,
            neg,
            out,
            total,
            float(cfg_scale),
            BLOCK=_BLOCK,
            ROUND=_ROUND_BY_DTYPE[pos.dtype],
        )
    return out
