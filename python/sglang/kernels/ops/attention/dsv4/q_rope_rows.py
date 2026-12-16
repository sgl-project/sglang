"""Forward RoPE of DeepSeek-V4.1 queries in place, several heads per program.

Bitwise ``fused_rope_inplace(q[..., -64:], None, freqs_cis, positions)`` (the
expressions of deepseek_rope_kernel with NVCC's contraction and IEEE negation,
signed zeros included), with one program per (row, block of heads) instead of a
warp per (row, head).

Also provides ``q_rope_rows_to_fp8`` for Q8KV8 prefill: fuses forward RoPE of
``q[..., 448:]`` with direct saturating BF16->FP8 (``float8_e4m3fn``) output of
all 512 columns (and zeroing of any padded query heads) in a single kernel.
"""

import os
from typing import Optional

import torch
import triton
import triton.language as tl

@triton.jit
def _q_rope_rows_kernel(X, F, POS, SX, HEADS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    heads = block * HEADS + tl.arange(0, HEADS)
    offsets = heads[:, None] * 512 + 448 + tl.arange(0, 64)[None, :]
    base = X + row * SX
    x = tl.load(base + offsets).to(tl.float32)
    position = tl.load(POS + row).to(tl.int64)
    pair = tl.arange(0, 32)
    cos = tl.load(F + position * 64 + pair * 2)[None, :]
    sin = tl.load(F + position * 64 + pair * 2 + 1)[None, :]
    real, imag = tl.split(tl.reshape(x, (HEADS, 32, 2)))
    # Triton's unary minus is 0 - x and would turn -0 into +0.
    even = tl.fma(real, cos, (imag * sin) * -1.0)
    odd = tl.fma(real, sin, imag * cos)
    tl.store(
        base + offsets, tl.reshape(tl.join(even, odd), (HEADS, 64)).to(tl.bfloat16)
    )


@triton.jit
def _clamp_for_fp8_q(
    value,
    FP8_MAX: tl.constexpr = 448.0,
):
    # Match CUDA fp8_output.copy_(q_output) saturation on H20: +-inf and
    # |v| > 448.0 saturate to +-448.0 (0x7e / 0xfe), NaN -> 0x7f, -0.0 -> 0x80,
    # and finite |v| <= 448.0 passes through unchanged.
    clamped = tl.minimum(tl.maximum(value, -FP8_MAX), FP8_MAX)
    return tl.where(value == value, clamped, value)


@triton.jit
def _q_rope_rows_fp8_active_block(
    X, F, POS, OUT, row, head_offs, SX, SY, HEADS: tl.constexpr
):
    x_base = X + row * SX
    out_base = OUT + row * SY
    out_ty = OUT.dtype.element_ty

    # NoPE columns 0..384 in 3 coalesced 128-col chunks.
    cols128 = tl.arange(0, 128)[None, :]
    for chunk in tl.static_range(0, 3):
        offs = head_offs + chunk * 128 + cols128
        nope = tl.load(x_base + offs).to(tl.float32)
        tl.store(out_base + offs, _clamp_for_fp8_q(nope).to(out_ty))

    # Remaining NoPE columns 384..448.
    cols64 = tl.arange(0, 64)[None, :]
    offs_nope_tail = head_offs + 384 + cols64
    nope_tail = tl.load(x_base + offs_nope_tail).to(tl.float32)
    tl.store(
        out_base + offs_nope_tail, _clamp_for_fp8_q(nope_tail).to(out_ty)
    )

    # RoPE columns 448..512: exact _q_rope_rows_kernel rotation + BF16 rounding,
    # then saturating FP8 cast directly into OUT.
    offs_rope = head_offs + 448 + cols64
    x_rope = tl.load(x_base + offs_rope).to(tl.float32)
    position = tl.load(POS + row).to(tl.int64)
    pair = tl.arange(0, 32)
    cos = tl.load(F + position * 64 + pair * 2)[None, :]
    sin = tl.load(F + position * 64 + pair * 2 + 1)[None, :]
    real, imag = tl.split(tl.reshape(x_rope, (HEADS, 32, 2)))
    # Triton's unary minus is 0 - x and would turn -0 into +0.
    even = tl.fma(real, cos, (imag * sin) * -1.0)
    odd = tl.fma(real, sin, imag * cos)
    rope_bf16 = tl.reshape(tl.join(even, odd), (HEADS, 64)).to(tl.bfloat16)
    rope_fp8 = _clamp_for_fp8_q(rope_bf16.to(tl.float32)).to(out_ty)
    tl.store(out_base + offs_rope, rope_fp8)


@triton.jit
def _q_rope_rows_fp8_kernel(
    X,
    F,
    POS,
    OUT,
    SX,
    SY,
    NUM_HEADS: tl.constexpr,
    HAS_PAD: tl.constexpr,
    HEADS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1).to(tl.int64)
    head_start = block * HEADS
    heads = head_start + tl.arange(0, HEADS).to(tl.int64)
    head_offs = heads[:, None] * 512

    if HAS_PAD:
        if head_start >= NUM_HEADS:
            out_base = OUT + row * SY
            zeros128 = tl.full((HEADS, 128), 0.0, dtype=OUT.dtype.element_ty)
            cols128 = tl.arange(0, 128)[None, :]
            for chunk in tl.static_range(0, 4):
                tl.store(out_base + head_offs + chunk * 128 + cols128, zeros128)
        else:
            _q_rope_rows_fp8_active_block(
                X, F, POS, OUT, row, head_offs, SX, SY, HEADS=HEADS
            )
    else:
        _q_rope_rows_fp8_active_block(
            X, F, POS, OUT, row, head_offs, SX, SY, HEADS=HEADS
        )


_q_rope_rows_tuned_cache: Optional[int] = None


def _reset_q_rope_rows_env_cache() -> None:
    """Clear cached ``SGLANG_OPT_DSV41_Q_ROPE_ROWS_TUNED`` flag (for tests)."""
    global _q_rope_rows_tuned_cache
    _q_rope_rows_tuned_cache = None


def _q_rope_rows_fp8_tuned_max_heads() -> int:
    """Max heads per program for ``SGLANG_OPT_DSV41_Q_ROPE_ROWS_TUNED``:
    0 (OFF, default), 32 (``1``/``true``/``32``), or 16 (``16``)."""
    global _q_rope_rows_tuned_cache
    cached = _q_rope_rows_tuned_cache
    if cached is not None:
        return cached
    raw = os.environ.get("SGLANG_OPT_DSV41_Q_ROPE_ROWS_TUNED", "0").strip().lower()
    if raw in ("1", "true", "yes", "on", "32"):
        val = 32
    elif raw == "16":
        val = 16
    else:
        val = 0
    _q_rope_rows_tuned_cache = val
    return val


@triton.jit
def _q_rope_rows_fp8_tuned_active_block(
    X, F, POS, OUT, row, head_offs, SX, SY, HEADS: tl.constexpr
):
    x_base = X + row * SX
    out_base = OUT + row * SY
    out_ty = OUT.dtype.element_ty

    # NoPE columns 0..256 in one 256-col vectorized pass.
    cols256 = tl.arange(0, 256)[None, :]
    offs_256 = head_offs + cols256
    nope_0 = tl.load(x_base + offs_256).to(tl.float32)
    tl.store(out_base + offs_256, _clamp_for_fp8_q(nope_0).to(out_ty))

    # NoPE columns 256..384 in one 128-col pass.
    cols128 = tl.arange(0, 128)[None, :]
    offs_128 = head_offs + 256 + cols128
    nope_1 = tl.load(x_base + offs_128).to(tl.float32)
    tl.store(out_base + offs_128, _clamp_for_fp8_q(nope_1).to(out_ty))

    # NoPE columns 384..448.
    cols64_1d = tl.arange(0, 64)
    cols64 = cols64_1d[None, :]
    offs_nope_tail = head_offs + 384 + cols64
    nope_tail = tl.load(x_base + offs_nope_tail).to(tl.float32)
    tl.store(out_base + offs_nope_tail, _clamp_for_fp8_q(nope_tail).to(out_ty))

    # RoPE columns 448..512: single coalesced 64-float freqs load + exact
    # _q_rope_rows_kernel rotation + BF16 rounding + saturating FP8 cast.
    offs_rope = head_offs + 448 + cols64
    x_rope = tl.load(x_base + offs_rope).to(tl.float32)
    position = tl.load(POS + row).to(tl.int64)
    f_vec = tl.load(F + position * 64 + cols64_1d)
    cos_1d, sin_1d = tl.split(tl.reshape(f_vec, (32, 2)))
    cos = cos_1d[None, :]
    sin = sin_1d[None, :]
    real, imag = tl.split(tl.reshape(x_rope, (HEADS, 32, 2)))
    # Triton's unary minus is 0 - x and would turn -0 into +0.
    even = tl.fma(real, cos, (imag * sin) * -1.0)
    odd = tl.fma(real, sin, imag * cos)
    rope_bf16 = tl.reshape(tl.join(even, odd), (HEADS, 64)).to(tl.bfloat16)
    rope_fp8 = _clamp_for_fp8_q(rope_bf16.to(tl.float32)).to(out_ty)
    tl.store(out_base + offs_rope, rope_fp8)


@triton.jit
def _q_rope_rows_fp8_tuned_kernel(
    X,
    F,
    POS,
    OUT,
    SX,
    SY,
    NUM_HEADS: tl.constexpr,
    HAS_PAD: tl.constexpr,
    HEADS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1).to(tl.int64)
    head_start = block * HEADS
    heads = head_start + tl.arange(0, HEADS).to(tl.int64)
    head_offs = heads[:, None] * 512

    if HAS_PAD:
        if head_start >= NUM_HEADS:
            out_base = OUT + row * SY
            zeros256 = tl.full((HEADS, 256), 0.0, dtype=OUT.dtype.element_ty)
            cols256 = tl.arange(0, 256)[None, :]
            for chunk in tl.static_range(0, 2):
                tl.store(out_base + head_offs + chunk * 256 + cols256, zeros256)
        else:
            _q_rope_rows_fp8_tuned_active_block(
                X, F, POS, OUT, row, head_offs, SX, SY, HEADS=HEADS
            )
    else:
        _q_rope_rows_fp8_tuned_active_block(
            X, F, POS, OUT, row, head_offs, SX, SY, HEADS=HEADS
        )


def can_use_q_rope_rows(
    q: torch.Tensor, freqs_cis: torch.Tensor, positions: torch.Tensor
) -> bool:
    return (
        q.is_cuda
        and q.dim() == 3
        and q.shape[2] == 512
        and q.shape[1] % 8 == 0
        and q.dtype == torch.bfloat16
        and q.stride(2) == 1
        and q.stride(1) == 512
        and freqs_cis.dtype == torch.complex64
        and freqs_cis.is_contiguous()
        and freqs_cis.shape[1] == 32
        and positions.shape == (q.shape[0],)
        and positions.dtype in (torch.int32, torch.int64)
        and positions.is_contiguous()
    )


def can_use_q_rope_rows_fp8(
    q: torch.Tensor,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    out: torch.Tensor,
) -> bool:
    return (
        can_use_q_rope_rows(q, freqs_cis, positions)
        and out.is_cuda
        and out.device == q.device
        and out.dtype == torch.float8_e4m3fn
        and out.dim() == 3
        and out.shape[0] == q.shape[0]
        and out.shape[2] == 512
        and out.shape[1] >= q.shape[1]
        and out.shape[1] % 8 == 0
        and out.stride(2) == 1
        and out.stride(1) == 512
    )


def q_rope_rows_inplace(
    q: torch.Tensor, freqs_cis: torch.Tensor, positions: torch.Tensor
) -> None:
    """q [T, H, 512] bf16 (H % 8 == 0): forward RoPE of q[..., 448:] in place."""
    assert can_use_q_rope_rows(q, freqs_cis, positions)
    t, h, _ = q.shape
    if t == 0:
        return
    # 32 heads per program measured fastest at 4096 rows x 64 heads (H20-3e).
    heads = next(b for b in (32, 16, 8) if h % b == 0)
    _q_rope_rows_kernel[(t, h // heads)](
        q,
        torch.view_as_real(freqs_cis),
        positions,
        q.stride(0),
        HEADS=heads,
        num_warps=4,
    )


def q_rope_rows_to_fp8(
    q: torch.Tensor,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """q [T, H, 512] bf16 -> out [T, PADDED_H, 512] float8_e4m3fn (H, PADDED_H % 8 == 0).

    Applies forward RoPE to q[..., 448:] with BF16 intermediate rounding, writes
    all 512 columns directly to ``out`` in FP8 with saturating PyTorch cast
    semantics, and zeros any padded heads ``out[:, H:PADDED_H, :]`` in one launch.
    """
    assert can_use_q_rope_rows_fp8(q, freqs_cis, positions, out)
    t, h, _ = q.shape
    padded_h = out.shape[1]
    if t == 0:
        return out
    max_heads = _q_rope_rows_fp8_tuned_max_heads()
    if max_heads:
        candidates = (32, 16, 8) if max_heads >= 32 else (16, 8)
        # HEADS must divide both h and padded_h so every block is either all-active
        # or all-padded under HAS_PAD.
        heads = next(b for b in candidates if h % b == 0 and padded_h % b == 0)
        num_warps = 8 if heads >= 32 else 4
        _q_rope_rows_fp8_tuned_kernel[(t, padded_h // heads)](
            q,
            torch.view_as_real(freqs_cis),
            positions,
            out,
            q.stride(0),
            out.stride(0),
            NUM_HEADS=h,
            HAS_PAD=padded_h > h,
            HEADS=heads,
            num_warps=num_warps,
        )
        return out
    # 8 heads per program matches the n_local_heads % 8 == 0 guard (pending H20 tuning if needed).
    heads = 8
    _q_rope_rows_fp8_kernel[(t, padded_h // heads)](
        q,
        torch.view_as_real(freqs_cis),
        positions,
        out,
        q.stride(0),
        out.stride(0),
        NUM_HEADS=h,
        HAS_PAD=padded_h > h,
        HEADS=heads,
        num_warps=4,
    )
    return out
