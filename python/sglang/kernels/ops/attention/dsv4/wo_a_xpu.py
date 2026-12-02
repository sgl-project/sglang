"""XPU front end of the MXFP8 wo_a absorb GEMM: inverse RoPE + MXFP8 quantization of
the attention output in one Triton launch, written group-major so each group's
``torch._scaled_mm`` reads contiguous operands.

Bytes match what the unfused path feeds the GEMM: ``apply_rotary_emb_triton``
(inverse, fp32, stored as bf16) on the 64-dim RoPE tail of every head, then
``xpu_mxfp8_quantize`` per group: per 32 values an e8m0 scale
``2 ** ceil(log2(max(amax / 448, 1e-10)))`` and the e4m3 codes (round to nearest
even, saturating at 448) of ``x / scale``. The rounding is done on the fp32 bits,
so it does not depend on how the backend lowers bf16 / fp8 conversions.
"""

import math
from typing import Tuple

import torch
import triton
import triton.language as tl

_MXFP8_BLOCK = 32
_E4M3_MAX = 448.0
# The sgl-kernel quantizer floors amax / 448 here.
_SCALE_MIN = 1e-10


@triton.jit
def _round_half_even(v):
    """Round non-negative fp32 to the nearest integer, ties to even."""
    r = tl.floor(v + 0.5)
    tie_to_odd = ((r - v) == 0.5) & ((r - 2.0 * tl.floor(r * 0.5)) == 1.0)
    return tl.where(tie_to_odd, r - 1.0, r)


@triton.jit
def _round_to_bf16(v):
    """fp32 -> bf16 -> fp32, round to nearest even on the bits (finite v)."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + (((bits >> 16) & 1) + 0x7FFF)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _e4m3_codes(mag, negative):
    """e4m3fn bytes of fp32 magnitudes in [0, 448], round to nearest even:
    3 mantissa bits for normals (>= 2**-6), a fixed 2**-9 step below. The steps
    are powers of two, so scaling by them is exact."""
    exp = ((mag.to(tl.int32, bitcast=True) >> 23) & 0xFF) - 127
    step_exp = tl.maximum(exp, -6) - 3
    inv_step = ((127 - step_exp) << 23).to(tl.float32, bitcast=True)
    step = ((127 + step_exp) << 23).to(tl.float32, bitcast=True)
    r = _round_half_even(mag * inv_step) * step
    rbits = r.to(tl.int32, bitcast=True)
    normal = ((((rbits >> 23) & 0xFF) - 120) << 3) | ((rbits >> 20) & 7)
    subnormal = (r * 512.0).to(tl.int32)
    code = tl.where(r >= 0.015625, normal, subnormal)
    return (code | (negative.to(tl.int32) << 7)).to(tl.uint8)


@triton.jit
def _inv_rope_mxfp8_quant_kernel(
    o_ptr,
    freqs_ptr,
    positions_ptr,
    codes_ptr,
    scales_ptr,
    o_token_stride,
    o_group_stride,
    freqs_row_stride,
    num_tokens,
    HEADS_PER_GROUP: tl.constexpr,
    HEADS_PER_PROGRAM: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    E4M3_MAX: tl.constexpr,
    SCALE_MIN: tl.constexpr,
    HW_CONVERT: tl.constexpr = False,
):
    # One (token, group, HEADS_PER_PROGRAM consecutive heads) per program, as a
    # [HEADS_PER_PROGRAM * HEAD_DIM // BLOCK, BLOCK] tile: every MXFP8 block is a
    # row and no value changes lanes, the layout vllm-xpu-kernels'
    # deepseek_inv_rope_fp8_quant uses per sub-group register. A RoPE value's
    # pair partner (index ^ 1) is read again from memory instead of shuffled in.
    token = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1).to(tl.int64)
    first_head = tl.program_id(2) * HEADS_PER_PROGRAM
    BLOCKS_PER_HEAD: tl.constexpr = HEAD_DIM // BLOCK
    NUM_ROWS: tl.constexpr = HEADS_PER_PROGRAM * BLOCKS_PER_HEAD
    NOPE_DIM: tl.constexpr = HEAD_DIM - ROPE_DIM
    rows = tl.arange(0, NUM_ROWS)
    # Offsets from the first head; heads are contiguous inside a group.
    offsets = rows[:, None] * BLOCK + tl.arange(0, BLOCK)[None, :]
    cols = (rows[:, None] % BLOCKS_PER_HEAD) * BLOCK + tl.arange(0, BLOCK)[None, :]
    base_ptr = (
        o_ptr + token * o_token_stride + group * o_group_stride + first_head * HEAD_DIM
    )
    x = tl.load(base_ptr + offsets).to(tl.float32)

    # Inverse RoPE of the tail pairs (re, im) = (x[2j], x[2j + 1]), with the
    # expressions of apply_rotary_emb_triton_kernel, rounded to bf16 as its
    # in-place store does. HEAD_DIM is even, so offsets ^ 1 stays in the head.
    is_rope = cols >= NOPE_DIM
    partner = tl.load(base_ptr + (offsets ^ 1), mask=is_rope, other=0.0).to(tl.float32)
    pair = tl.maximum(cols - NOPE_DIM, 0) >> 1
    freqs_row = (
        freqs_ptr + tl.load(positions_ptr + token).to(tl.int64) * freqs_row_stride
    )
    f_re = tl.load(freqs_row + 2 * pair, mask=is_rope, other=1.0)
    f_im = tl.load(freqs_row + 2 * pair + 1, mask=is_rope, other=0.0)
    is_re = (cols & 1) == 0
    rotated = tl.where(
        is_re,
        x * f_re + partner * f_im,  # re' = re * c + im * s
        x * f_re - partner * f_im,  # im' = im * c - re * s
    )
    x = tl.where(is_rope, _round_to_bf16(rotated), x)

    # MXFP8: scale 2 ** ceil(log2(max(amax / 448, 1e-10))) from the fp32 bits.
    amax = tl.max(tl.abs(x), axis=1)
    s_bits = tl.maximum(amax / E4M3_MAX, SCALE_MIN).to(tl.int32, bitcast=True)
    exp = ((s_bits >> 23) & 0xFF) - 127 + ((s_bits & 0x7FFFFF) != 0).to(tl.int32)
    inv_scale = ((127 - exp) << 23).to(tl.float32, bitcast=True)
    if HW_CONVERT:
        # The hardware conversion (fp32 -> fp16 -> e4m3, as mxfp8_act_quant does);
        # rounds twice, so a tie may land one code away from _e4m3_codes.
        v = tl.minimum(tl.maximum(x * inv_scale[:, None], -E4M3_MAX), E4M3_MAX)
        codes = v.to(tl.float16).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    else:
        mag = tl.minimum(tl.abs(x) * inv_scale[:, None], E4M3_MAX)
        # The sign of x, -0.0 included, as the fp32 -> e4m3 conversion keeps it.
        codes = _e4m3_codes(mag, x.to(tl.int32, bitcast=True) < 0)

    K: tl.constexpr = HEADS_PER_GROUP * HEAD_DIM
    row = group * num_tokens + token
    tl.store(codes_ptr + row * K + first_head * HEAD_DIM + offsets, codes)
    tl.store(
        scales_ptr + row * (K // BLOCK) + first_head * BLOCKS_PER_HEAD + rows,
        (exp + 127).to(tl.uint8),
    )


def inv_rope_mxfp8_quantize_grouped(
    o: torch.Tensor,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    *,
    head_dim: int,
    rope_dim: int,
    heads_per_program: int = 4,
    num_warps: int = 4,
    hw_convert: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Inverse-RoPE and MXFP8-quantize the attention output for the wo_a GEMM.

    ``o``: ``[T, G, K]`` bf16, ``K = heads_per_group * head_dim``, ``K`` contiguous;
    each head's last ``rope_dim`` values are rotated pairs (re, im).
    ``freqs_cis``: ``[max_pos, rope_dim // 2]`` complex64 or ``[max_pos, rope_dim]``
    fp32 (re / im interleaved); ``positions``: ``[T]``.

    Returns e4m3 codes ``[G, T, K]`` and e8m0 scales ``[G, T, K // 32]``, both
    contiguous, so ``codes[g]`` / ``scales[g]`` are the operands
    ``torch._scaled_mm`` takes for group ``g``. ``o`` is not modified.
    ``heads_per_program`` and ``num_warps`` only change the launch, not the bytes;
    ``hw_convert`` uses the hardware e4m3 conversion instead of the bit-exact one.
    """
    assert o.dim() == 3 and o.stride(2) == 1, (o.shape, o.stride())
    assert o.dtype == torch.bfloat16, o.dtype
    num_tokens, num_groups, k = o.shape
    assert head_dim % _MXFP8_BLOCK == 0 and k % head_dim == 0, (k, head_dim)
    assert head_dim & (head_dim - 1) == 0, head_dim
    assert positions.shape == (num_tokens,), positions.shape
    heads_per_group = k // head_dim
    heads_per_program = math.gcd(heads_per_program, heads_per_group)
    assert heads_per_program & (heads_per_program - 1) == 0, heads_per_program
    if freqs_cis.is_complex():
        freqs_cis = torch.view_as_real(freqs_cis)
    freqs = freqs_cis.reshape(freqs_cis.shape[0], -1)
    assert freqs.shape[1] == rope_dim and freqs.dtype == torch.float32
    assert freqs.stride(1) == 1

    codes = torch.empty(
        (num_groups, num_tokens, k), dtype=torch.float8_e4m3fn, device=o.device
    )
    scales = torch.empty(
        (num_groups, num_tokens, k // _MXFP8_BLOCK),
        dtype=torch.float8_e8m0fnu,
        device=o.device,
    )
    if num_tokens == 0:
        return codes, scales
    grid = (num_tokens, num_groups, heads_per_group // heads_per_program)
    _inv_rope_mxfp8_quant_kernel[grid](
        o,
        freqs,
        positions,
        codes.view(torch.uint8),
        scales.view(torch.uint8),
        o.stride(0),
        o.stride(1),
        freqs.stride(0),
        num_tokens,
        HEADS_PER_GROUP=heads_per_group,
        HEADS_PER_PROGRAM=heads_per_program,
        HEAD_DIM=head_dim,
        ROPE_DIM=rope_dim,
        BLOCK=_MXFP8_BLOCK,
        E4M3_MAX=_E4M3_MAX,
        SCALE_MIN=_SCALE_MIN,
        HW_CONVERT=hw_convert,
        # Defaults are a guess (2048 values per program), not tuned on CRI yet;
        # benchmark/kernels/deepseek/benchmark_wo_a_xpu.py sweeps both.
        num_warps=num_warps,
    )
    return codes, scales
