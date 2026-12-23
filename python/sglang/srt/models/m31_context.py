# SPDX-License-Identifier: Apache-2.0
"""Five-layer M3.1 DSpark prefix commit from an existing stacked projection."""
import torch
import triton
import triton.language as tl
from sgl_kernel import rotary_embedding
from sglang.kernels.ops.kvcache.cache_move import _saturate_to_fp8_range


@triton.jit
def _norm5(X, W, O, D, eps):
    # Same 128-element, four-warp reduction as minimax_m3_rmsnorm.gemma_rmsnorm.
    row = tl.program_id(0)
    cols = tl.arange(0, 128)
    mask = cols < D
    x = tl.load(X + row * 256 + cols, mask=mask, other=0.).to(tl.float32)
    var = tl.sum(x * x, axis=0) / D
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(W + (row % 5) * D + cols, mask=mask, other=0.).to(tl.float32)
    y = x * rstd * (1.0 + w)
    tl.store(O + row * D + cols, y.to(tl.bfloat16), mask=mask)


@triton.jit
def _commit5(K, KV, Buffers, Loc, Length, Capacity, WIDTH: tl.constexpr):
    tok = tl.program_id(0)
    layer = tl.program_id(1)
    b = tok // WIDTH
    if tok % WIDTH < tl.load(Length + b):
        slot = tl.load(Loc + tok).to(tl.int64)
        valid = (slot > 0) & (slot < Capacity)
        tl.device_assert(valid, "invalid live prefix slot")
        if valid:
            cols = tl.arange(0, 128)
            row = tok * 5 + layer
            k = tl.load(K + row * 128 + cols)
            v = tl.load(KV + row * 256 + 128 + cols)
            kp = tl.load(Buffers + layer * 2).to(tl.pointer_type(tl.float8e4nv))
            vp = tl.load(Buffers + layer * 2 + 1).to(tl.pointer_type(tl.float8e4nv))
            # Unit scales only. Preserve stock saturation before the FP8 cast.
            kk = _saturate_to_fp8_range(k, 448., tl.bfloat16)
            vv = _saturate_to_fp8_range(v, 448., tl.bfloat16)
            tl.store(kp + slot * 128 + cols, kk.to(tl.float8e4nv))
            tl.store(vp + slot * 128 + cols, vv.to(tl.float8e4nv))


def norm(x, weights, eps):
    k = x.new_empty((x.shape[0], 640))
    _norm5[(x.shape[0] * 5,)](x, weights, k, 128, eps, num_warps=4)
    return k


def rotate(k, positions, trig):
    rotary_embedding(positions, torch.empty_like(k), k, 128, trig, True)


def scatter(k, x, ptrs, loc, lengths, cap):
    _commit5[(x.shape[0], 5)](k, x, ptrs, loc, lengths, cap, loc.shape[1],
                              num_warps=1, debug=True)


def run(x, weights, eps, positions, trig, ptrs, loc, lengths, cap):
    k = norm(x, weights, eps)
    rotate(k, positions, trig)
    scatter(k, x, ptrs, loc, lengths, cap)
    return k


# SPDX-License-Identifier: Apache-2.0
# Adapted from sgl-project/sglang b3f0ed59344291ed188eb4680fd891f44c71f90a,
# kernels/ops/{layernorm/minimax_m3_rmsnorm,kvcache/cache_move}.py and
# kernels/aot/csrc/elementwise/pos_enc.cu. Joined at the original BF16 boundaries.
# The job generator prepends the pinned imports and reference operations.


@triton.jit
def _planes(i, a, b, c, d, e):
    return tl.where(i == 0, a, tl.where(i == 1, b, tl.where(i == 2, c, tl.where(i == 3, d, e))))


@triton.jit
def _five_prefix(
    kv, weights, cs, positions, locations, lengths,
    k0,k1,k2,k3,k4, v0,v1,v2,v3,v4,
    rows, capacity, trig_rows, n_cols, stride_row, stride_col, eps,
    raw_norm, raw_rope,
    ROUND_PRODUCTS: tl.constexpr, DEBUG_VALUES: tl.constexpr, BLOCK_N: tl.constexpr, WIDTH: tl.constexpr,
    HEADS: tl.constexpr = 1, PREFILL: tl.constexpr = False,
):
    row = tl.program_id(0)
    layer = tl.program_id(1) // HEADS
    head = tl.program_id(1) % HEADS
    if not PREFILL:
        count = tl.load(lengths + row // WIDTH)
        if (row % WIDTH >= count) | (count > WIDTH):
            return
    slot = tl.load(locations + row).to(tl.int64)
    if PREFILL:
        # The prefill placer discards obsolete occupants of a wrapped ring
        # into page zero. Never race on padding or copy discarded tokens.
        if slot < 128:
            return
    pos = tl.load(positions + row).to(tl.int64)
    if (slot < 0) | (slot >= capacity) | (pos < 0) | (pos >= trig_rows):
        return
    x_ptr = kv + layer * (256 * HEADS) + head * 128
    w_ptr = weights + layer*128
    # Keep the reference reduction, launch width, argument types and division.
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * stride_row + cols * stride_col, mask=mask, other=0.0).to(
        tl.float32
    )
    var = tl.sum(x * x, axis=0) / n_cols
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    out = x * rstd * (1.0 + w)
    a = out.to(tl.bfloat16).to(tl.float32)
    # NeoX pairs column i with i xor 32 over the first 64 columns.
    mate = cols ^ 32
    y = tl.load(x_ptr + row * stride_row + mate, mask=cols < 64, other=0.0).to(tl.float32)
    z = tl.load(w_ptr + mate, mask=cols < 64, other=0.0).to(tl.float32)
    b = (y * rstd * (1.0 + z)).to(tl.bfloat16).to(tl.float32)
    trig = cs + pos * 64 + cols % 32
    p = a * tl.load(trig).to(tl.float32)
    q = b * tl.load(trig + 32).to(tl.float32)
    if ROUND_PRODUCTS:
        p = p.to(tl.bfloat16).to(tl.float32)
        q = q.to(tl.bfloat16).to(tl.float32)
    rotated = tl.where(cols < 32, p - q, p + q)
    key = tl.where(cols < 64, rotated, a).to(tl.bfloat16)
    val = tl.load(x_ptr + row * stride_row + 128 * HEADS + cols)
    if DEBUG_VALUES:
        off = ((layer * rows + row) * HEADS + head) * 128 + cols
        tl.store(raw_norm + off, a.to(tl.bfloat16))
        tl.store(raw_rope + off, key)
    # The only admitted K/V divisors are +1.0. Reuse the original BF16 clamp
    # before E4M3 conversion. Keep the two independent per-layer NHD planes.
    kp = _planes(layer, k0,k1,k2,k3,k4)
    vp = _planes(layer, v0,v1,v2,v3,v4)
    dst = (slot * HEADS + head) * 128 + cols
    k8 = _saturate_to_fp8_range(key, 448.0, tl.bfloat16).to(k0.dtype.element_ty)
    v8 = _saturate_to_fp8_range(val, 448.0, tl.bfloat16).to(v0.dtype.element_ty)
    tl.store(kp + dst, k8)
    tl.store(vp + dst, v8)


