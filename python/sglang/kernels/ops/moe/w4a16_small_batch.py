"""The routed experts of a Quark MXFP4 W4A16 MoE layer for small batches, in two
Triton launches that read the weights in place, in one of two layouts: the row-major
one of triton_kernels, or AITER's preshuffled one (``w4a16_grouped``).

``gate_up``: one program a (token, top-k slot) pair and block of intermediate
columns computes ``silu(x @ W13_gate[e]) * (x @ W13_up[e])`` for its expert.
``down``: one program a token and block of hidden columns adds
``weight * W2[e] @ act`` over the token's top-k slots and writes x.dtype.

This replaces routing, ragged metadata, the two grouped GEMMs, the activation and
the top-k reduction of the triton_kernels path, whose fixed per-launch costs
dominate a decode step. Each pair reads its expert's weights on its own, so the
work grows with the rows, and the caller keeps triton_kernels for larger batches.

Numerics. Products of an MXFP4 weight and a BF16 activation are exact in f32 and
summed in f32 as triton_kernels does, in another order. As on that path, the gate/up
outputs, SiLU of the gate and its product with up are each rounded to x.dtype, and the
weighted down outputs are summed in f32 and rounded once. In AITER's layout SiLU itself
is not rounded, as in the grouped GEMM that serves that layout's larger batches. A
token's output does not depend on the batch's other rows.
"""

import math
from typing import Optional

import torch
import triton
import triton.language as tl

__all__ = ["MAX_SCALE_CODE", "can_use_w4a16_small_batch", "w4a16_small_batch"]

# 2^14: an fp16 subnormal's exponent offset, added to the scale code. 254 is the
# largest exponent of a finite f32, so a scale code past this limit reads as inf.
_FP16_BIAS_SHIFT = tl.constexpr(14)
MAX_SCALE_CODE = 254 - 14


@triton.jit
def _expert_ptrs(
    w_ptr,
    s_ptr,
    expert,
    ROWS: tl.constexpr,
    K_BYTES: tl.constexpr,
    SHUFFLED: tl.constexpr,
):
    """An expert's weights and scales, ROWS rows (a multiple of 32) of K_BYTES."""
    if SHUFFLED:
        SCALES: tl.constexpr = ROWS // 32 * 64 * ((K_BYTES + 127) // 128)
    else:
        SCALES: tl.constexpr = ROWS * K_BYTES // 16
    return w_ptr + expert * (ROWS * K_BYTES), s_ptr + expert * SCALES


@triton.jit
def _row_ptrs(w_ptr, rows, g, K_BYTES: tl.constexpr, SHUFFLED: tl.constexpr):
    """The 16 bytes of K 32 g .. 32 g + 31 of each row: pointers [N, G, 16].
    AITER's layout (shuffle_weight 16 x 16) keeps 16 rows x 32 K together."""
    offs_b = tl.arange(0, 16)[None, None, :]
    if SHUFFLED:
        at = (rows // 16 * 16 * K_BYTES + rows % 16 * 16)[:, None] + g[None, :] * 256
    else:
        at = rows[:, None] * K_BYTES + g[None, :] * 16
    return w_ptr + at[:, :, None] + offs_b


@triton.jit
def _scale_codes(
    s_ptr,
    rows,
    g0,
    mask,
    N: tl.constexpr,
    G: tl.constexpr,
    K_BYTES: tl.constexpr,
    SHUFFLED: tl.constexpr,
):
    """The E8M0 codes of K groups g0 .. g0 + G - 1 of each row, int32 [N, G]."""
    if SHUFFLED:
        # AITER's e8m0_shuffle keeps 32 rows x 256 K in 64 dwords: a dword has K
        # groups q and q + 4 of rows r and r + 16, in bytes 0 and 2, 1 and 3.
        tl.static_assert(G % 8 == 0)
        PAIRS: tl.constexpr = (K_BYTES + 127) // 128
        row = (rows // 32 * 64 * PAIRS + rows % 16)[:, None, None]
        pair = (g0 // 8 + tl.arange(0, G // 8))[None, :, None]
        words = tl.load(
            s_ptr + row + pair * 64 + tl.arange(0, 4)[None, None, :] * 16,
            mask=mask[:, None, None] & (pair < PAIRS),
            other=0,
        )
        shift = tl.arange(0, 2)[None, None, :, None] * 16
        shift = shift + (rows // 16 % 2 * 8)[:, None, None, None]
        codes = tl.reshape((words[:, :, None, :] >> shift) & 0xFF, (N, G))
    else:
        offs_g = g0 + tl.arange(0, G)
        codes = tl.load(
            s_ptr + rows[:, None] * (K_BYTES // 16) + offs_g[None, :],
            mask=mask[:, None] & (offs_g < K_BYTES // 16)[None, :],
            other=0,
        ).to(tl.int32)
    return codes


@triton.jit
def _dot_rows(w_ptrs, s, a_even, a_odd, mask_w):
    """sum_k W[n, k] * a[k] for MXFP4 rows: w_ptrs [N, G, 16] bytes, s [N, G]
    E8M0 codes, a_even / a_odd [G, 16] the even / odd k of each byte."""
    w = tl.load(w_ptrs, mask=mask_w, other=0).to(tl.int32)
    # e2m1 placed in an fp16's low exponent bits and top mantissa bit reads 2^-14
    # times the fp4 value (0.5 lands on a subnormal); the scale takes the 2^14.
    lo = ((w & 7) << 9) | ((w & 8) << 12)
    hi = ((w & 0x70) << 5) | ((w & 0x80) << 8)
    lo = lo.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
    hi = hi.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
    scale = ((s + _FP16_BIAS_SHIFT) << 23).to(tl.float32, bitcast=True)
    part = tl.sum(lo * a_even[None, :, :] + hi * a_odd[None, :, :], axis=2)
    return tl.sum(part * scale, axis=1)


@triton.jit
def _gate_up_kernel(
    x_ptr,
    ids_ptr,
    w_ptr,
    s_ptr,
    act_ptr,
    HIDDEN: tl.constexpr,
    INTER: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PADDED: tl.constexpr,
    SHUFFLED: tl.constexpr,
):
    pair = tl.program_id(0)
    token = pair // TOP_K
    expert = tl.load(ids_ptr + pair)
    valid = expert >= 0
    expert = tl.maximum(expert, 0).to(tl.int64)

    tl.static_assert(HIDDEN % BLOCK_K == 0)
    G: tl.constexpr = BLOCK_K // 32
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = (offs_n < INTER) & valid
    offs_g = tl.arange(0, G)
    offs_b = tl.arange(0, 16)

    # An expert's gate rows, then its up rows, each padded to PADDED.
    row_u = offs_n + PADDED
    mask_w = mask_n[:, None, None]
    KB: tl.constexpr = HIDDEN // 2
    w_ptr, s_ptr = _expert_ptrs(w_ptr, s_ptr, expert, 2 * PADDED, KB, SHUFFLED)

    x_row = x_ptr + token.to(tl.int64) * HIDDEN
    offs_x = offs_g[:, None] * 32 + offs_b[None, :] * 2
    acc_g = tl.zeros([BLOCK_N], dtype=tl.float32)
    acc_u = tl.zeros([BLOCK_N], dtype=tl.float32)
    for k0 in tl.static_range(0, HIDDEN, BLOCK_K):
        a_even = tl.load(x_row + k0 + offs_x).to(tl.float32)
        a_odd = tl.load(x_row + k0 + offs_x + 1).to(tl.float32)
        g0 = k0 // 32
        w = _row_ptrs(w_ptr, offs_n, g0 + offs_g, KB, SHUFFLED)
        sc = _scale_codes(s_ptr, offs_n, g0, mask_n, BLOCK_N, G, KB, SHUFFLED)
        acc_g += _dot_rows(w, sc, a_even, a_odd, mask_w)
        w = _row_ptrs(w_ptr, row_u, g0 + offs_g, KB, SHUFFLED)
        sc = _scale_codes(s_ptr, row_u, g0, mask_n, BLOCK_N, G, KB, SHUFFLED)
        acc_u += _dot_rows(w, sc, a_even, a_odd, mask_w)

    gate = acc_g.to(act_ptr.dtype.element_ty).to(tl.float32)
    up = acc_u.to(act_ptr.dtype.element_ty).to(tl.float32)
    silu = gate / (1.0 + tl.exp(-gate))
    if not SHUFFLED:
        # Larger batches run sgl_kernel's silu_and_mul, which returns SiLU in x.dtype
        # before it multiplies by up. AITER's GEMM rounds the product only.
        silu = silu.to(act_ptr.dtype.element_ty).to(tl.float32)
    act = silu * up
    tl.store(
        act_ptr + pair.to(tl.int64) * INTER + offs_n,
        act.to(act_ptr.dtype.element_ty),
        mask=offs_n < INTER,
    )


@triton.jit
def _down_kernel(
    act_ptr,
    ids_ptr,
    weights_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    HIDDEN: tl.constexpr,
    INTER: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_G: tl.constexpr,
    PADDED: tl.constexpr,
    SHUFFLED: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    NUM_G: tl.constexpr = INTER // 32
    offs_h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < HIDDEN
    offs_b = tl.arange(0, 16)

    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for j in tl.static_range(TOP_K):
        pair = token * TOP_K + j
        expert = tl.load(ids_ptr + pair)
        weight = tl.load(weights_ptr + pair).to(tl.float32)
        valid = expert >= 0
        expert = tl.maximum(expert, 0).to(tl.int64)
        a_row = act_ptr + pair * INTER
        w_e, s_e = _expert_ptrs(w_ptr, s_ptr, expert, HIDDEN, PADDED // 2, SHUFFLED)
        mask_n = mask_h & valid
        y = tl.zeros([BLOCK_H], dtype=tl.float32)
        for g0 in tl.static_range(0, NUM_G, BLOCK_G):
            offs_g = g0 + tl.arange(0, BLOCK_G)
            mask_g = offs_g < NUM_G
            offs_a = offs_g[:, None] * 32 + offs_b[None, :] * 2
            a_even = tl.load(a_row + offs_a, mask=mask_g[:, None], other=0.0)
            a_odd = tl.load(a_row + offs_a + 1, mask=mask_g[:, None], other=0.0)
            y += _dot_rows(
                _row_ptrs(w_e, offs_h, offs_g, PADDED // 2, SHUFFLED),
                _scale_codes(
                    s_e, offs_h, g0, mask_n, BLOCK_H, BLOCK_G, PADDED // 2, SHUFFLED
                ),
                a_even.to(tl.float32),
                a_odd.to(tl.float32),
                mask_n[:, None, None] & mask_g[None, :, None],
            )
        acc += tl.where(valid, y * weight, 0.0)
    tl.store(
        out_ptr + token * HIDDEN + offs_h,
        acc.to(out_ptr.dtype.element_ty),
        mask=mask_h,
    )


def _row_major(t: torch.Tensor) -> Optional[torch.Tensor]:
    """The row-major [E, N, K'] tensor under a triton_kernels [E, K', N] view."""
    if t.dim() != 3 or t.dtype != torch.uint8:
        return None
    rm = t.transpose(1, 2)
    return rm if rm.is_contiguous() else None


def can_use_w4a16_small_batch(
    *,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    hidden_size: int,
    intermediate_size: int,
) -> bool:
    """Whether the triton_kernels weights (``.storage.data``) can be read here:
    row-major MXFP4 bytes and E8M0 scales up to ``MAX_SCALE_CODE``, hidden a
    multiple of 256 and the intermediate width of 32. Reads the scales once."""
    if hidden_size % 256 or intermediate_size % 32:
        return False
    tensors = [_row_major(t) for t in (w13, s13, w2, s2)]
    if any(t is None or t.numel() == 0 for t in tensors):
        return False
    w13, s13, w2, s2 = tensors
    e = w13.shape[0]
    return (
        tuple(w13.shape) == (e, 2 * intermediate_size, hidden_size // 2)
        and tuple(s13.shape) == (e, 2 * intermediate_size, hidden_size // 32)
        and tuple(w2.shape) == (e, hidden_size, intermediate_size // 2)
        and tuple(s2.shape) == (e, hidden_size, intermediate_size // 32)
        and max(int(s13.max()), int(s2.max())) <= MAX_SCALE_CODE
    )


def w4a16_small_batch(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    intermediate_size: int,
    *,
    preshuffled_intermediate: int = 0,
) -> torch.Tensor:
    """``out[t] = sum_j topk_weights[t, j] * W2[e] @ silu_and_mul(W13[e] @ x[t])``,
    e = topk_ids[t, j]; a negative id (an expert of another rank) adds nothing.
    The weights are the triton_kernels ``.storage.data`` tensors that
    ``can_use_w4a16_small_batch`` accepted, an expert's gate rows before its up rows.
    With ``preshuffled_intermediate`` they are ``w4a16_grouped.preshuffle``'s, the
    intermediate columns padded to that many."""
    num_tokens, hidden = x.shape
    top_k = topk_ids.shape[1]
    shuffled = preshuffled_intermediate > 0
    padded = preshuffled_intermediate or intermediate_size
    if shuffled:
        s13, s2 = s13.view(-1).view(torch.int32), s2.view(-1).view(torch.int32)
    else:
        w13, s13, w2, s2 = (t.transpose(1, 2) for t in (w13, s13, w2, s2))
    ids = topk_ids.contiguous()
    act = x.new_empty((num_tokens * top_k, intermediate_size))
    out = x.new_empty((num_tokens, hidden))
    if num_tokens == 0:
        return out
    launch_config = _shuffled_launch_config if shuffled else _launch_config
    cfg = launch_config(num_tokens, hidden, intermediate_size)
    block_n = cfg["block_n"]
    _gate_up_kernel[(num_tokens * top_k, triton.cdiv(intermediate_size, block_n))](
        x.contiguous(),
        ids,
        w13,
        s13,
        act,
        HIDDEN=hidden,
        INTER=intermediate_size,
        TOP_K=top_k,
        BLOCK_N=block_n,
        BLOCK_K=math.gcd(512, hidden),
        PADDED=padded,
        SHUFFLED=shuffled,
        num_warps=cfg["gate_up_warps"],
    )
    block_h = cfg["block_h"]
    _down_kernel[(num_tokens, triton.cdiv(hidden, block_h))](
        act,
        ids,
        topk_weights.contiguous(),
        w2,
        s2,
        out,
        HIDDEN=hidden,
        INTER=intermediate_size,
        TOP_K=top_k,
        BLOCK_H=block_h,
        BLOCK_G=triton.next_power_of_2(intermediate_size // 32),
        PADDED=padded,
        SHUFFLED=shuffled,
        num_warps=cfg["down_warps"],
    )
    return out


def _shuffled_launch_config(rows: int, hidden: int, inter: int) -> dict:
    # Tuned on MI300X for Qwen3.8-Flash-Next's experts in AITER's layout. A 128-byte
    # cache line has 8 weight rows, so blocks of 8 and 16 read whole lines. The fewest
    # tokens take smaller blocks, for more programs.
    if inter > 160:
        block_h = 4 if rows == 1 else 8 if rows == 2 else 16
        block_n = 8 if rows <= 2 else 16
        return dict(block_n=block_n, gate_up_warps=4, block_h=block_h, down_warps=4)
    if rows == 1:
        return dict(block_n=4, gate_up_warps=1, block_h=4, down_warps=1)
    if rows <= 3:
        return dict(block_n=8, gate_up_warps=4, block_h=4, down_warps=1)
    return dict(block_n=16, gate_up_warps=4, block_h=8, down_warps=1)


def _launch_config(rows: int, hidden: int, inter: int) -> dict:
    # More programs for fewer rows, larger blocks for wider experts.
    if hidden == 2048:
        # Fastest on MI300X for Qwen4-35B-A3B's and Qwen3.5-35B-A3B's experts, with
        # 128, 256 or 512 intermediate columns a rank.
        if inter > 256:
            block_h = 4 if rows == 1 else 8 if rows == 2 else 16
            return dict(block_n=16, gate_up_warps=4, block_h=block_h, down_warps=4)
        if rows == 1:
            return dict(block_n=2, gate_up_warps=1, block_h=4, down_warps=1)
        if rows <= 4:
            return dict(block_n=8, gate_up_warps=4, block_h=4, down_warps=1)
        if inter > 128:
            return dict(block_n=16, gate_up_warps=4, block_h=16, down_warps=2)
        return dict(block_n=16, gate_up_warps=4, block_h=4, down_warps=1)
    # Fastest on MI325X for Qwen3.8-Flash-Next's experts (hidden 2560, 160 and
    # 320 intermediate columns a rank).
    if rows == 1:
        return dict(block_n=2, gate_up_warps=8, block_h=2, down_warps=4)
    if rows <= 4:
        return dict(block_n=4, gate_up_warps=4, block_h=4, down_warps=1)
    return dict(block_n=8, gate_up_warps=4, block_h=4, down_warps=1)
