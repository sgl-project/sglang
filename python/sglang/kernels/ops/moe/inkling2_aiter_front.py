"""Fused decode MoE front for Inkling2's experts on AITER's fused MoE.

One launch after the router's k-group partials replaces route_topk, AITER's moe_sorting and its MX activation
quantization: per-token programs take the top-8 (as route_topk), mark their local experts in per-expert token
bitmasks, wait for every token once, and write their rows of AITER's sorted layout plus their e8m0 scales in its
swizzled sorted-scale layout; the other programs quantize x per row (unsorted, as AITER's stage 1 reads it) and zero
the output that AITER's atomic stage 2 accumulates into.

Coverage: 1-16 tokens, top-8, block_m 32, hidden a multiple of 512, at most 64 local experts; MXFP4 (A4W4) or MXFP8
(a8w8) activations; gfx950 (AITER's FlyDSL MX MoE). AITER's layout, as moe_sorting and
fused_dynamic_mxfp4_quant_moe_sort write it: every active local expert holds one 32-row block, experts ascending,
tokens ascending inside it; entries are token | (slot << 24), padding token_num | (topk << 24); sorted_expert_ids =
local expert index per block; num_valid_ids = [blocks * 32, token_num]; the scale of sorted row r, column c sits at
mx_scale_shuffle_idx(pad8(H / 32), r, c) (aiter csrc/include/mx_quant_utils.h).
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.moe.inkling2_route import _topk_row

MAX_TOKENS = 16
BLOCK_M = 32
MAX_LOCAL_EXPERTS = 64  # one int32 token bitmask per local expert in FrontState
QUANT_CHUNK = 512  # elements per quantizing program (16 MX blocks)


@triton.jit
def _spin_until(Counter, value):
    while tl.atomic_add(Counter, 0, sem="acquire") < value:
        pass


@triton.jit
def _e8m0(amax, FP8: tl.constexpr):
    """AITER's RoundUp e8m0 exponent, ceil_pow2(amax / max_pos) from the float bits of amax * fp32(1 / max_pos)
    (max_pos 6 for e2m1, 448 for e4m3fn), with amax floored at 1e-10 as AITER does for all-zero blocks. Returns
    (biased exponent, 1 / scale)."""
    amax = tl.maximum(amax, 1e-10)
    if FP8:
        bits = (amax * 0.002232142863795161).to(tl.uint32, bitcast=True)
    else:
        bits = (amax * 0.16666667163372040).to(tl.uint32, bitcast=True)
    e = (bits >> 23) & 0xFF
    e = tl.where((e < 0xFF) & ((bits & 0x7FFFFF) != 0), e + 1, e)
    inv = ((254 - e) << 23).to(tl.float32, bitcast=True)
    return e, inv


@triton.jit
def _e2m1_codes(v):
    """Round-to-nearest-even e2m1 code (sign in bit 3), saturating at 6; negative values that round to zero keep
    the sign bit (code 8), as AITER's conversion does."""
    a = tl.abs(v)
    mag = tl.where(a <= 0.25, 0, tl.where(a < 0.75, 1, tl.where(a <= 1.25, 2,
          tl.where(a < 1.75, 3, tl.where(a <= 2.5, 4, tl.where(a < 3.5, 5,
          tl.where(a <= 5.0, 6, 7)))))))  # fmt: skip
    return tl.where(v < 0, mag + 8, mag)


@triton.jit
def _popc(v):
    """Population count of int32 bitmasks (SWAR)."""
    v = v - ((v >> 1) & 0x55555555)
    v = (v & 0x33333333) + ((v >> 2) & 0x33333333)
    v = (v + (v >> 4)) & 0x0F0F0F0F
    return (v * 0x01010101) >> 24


@triton.jit
def _shuffle_idx(npad, x, y):
    # mx_scale_shuffle_idx (aiter csrc/include/mx_quant_utils.h): sorted row x, scale column y
    return (
        (x // 32 * npad) * 32
        + (y // 8) * 256
        + (y % 4) * 64
        + (x % 16) * 4
        + (y % 8) // 4 * 2
        + (x % 32) // 16
    )


@triton.jit
def _quantize_chunk(
    X, Q, MoeBuf, q, H: tl.constexpr, CHUNK: tl.constexpr, FP8: tl.constexpr
):
    """Quantize one CHUNK of one row of x (unsorted) and zero the same slice of the output."""
    chunks: tl.constexpr = H // CHUNK
    row = (q // chunks).to(tl.int64)
    c0 = (q % chunks) * CHUNK
    cols = c0 + tl.arange(0, CHUNK)
    x = tl.load(X + row * H + cols).to(tl.float32)
    blocks = tl.reshape(x, (CHUNK // 32, 32))
    _, inv = _e8m0(tl.max(tl.abs(blocks), 1), FP8)
    if FP8:
        # e4m3fn, round to nearest even, saturating at +-448 (AITER clamps before its non-saturating convert)
        v = tl.minimum(tl.maximum(blocks * inv[:, None], -448.0), 448.0)
        f8 = tl.reshape(v, (CHUNK,)).to(tl.float8e4nv, fp_downcast_rounding="rtne")
        tl.store(Q + row * H + cols, f8.to(tl.uint8, bitcast=True))
    else:
        codes = _e2m1_codes(blocks * inv[:, None]).to(tl.uint8)
        lo, hi = tl.split(tl.reshape(codes, (CHUNK // 2, 2)))
        qcols = c0 // 2 + tl.arange(0, CHUNK // 2)
        tl.store(Q + row * (H // 2) + qcols, lo | (hi << 4))
    tl.store(MoeBuf + row * H + cols, tl.zeros((CHUNK,), tl.bfloat16))


@triton.jit
def _front_kernel(
    P, Bias, GlobalScale, route_scale, Logits, Ids, Weights,
    X, Q, MoeBuf, SortedIds, SortedW, SortedE, NValid, SortedScales,
    Masks, Counters, T, start,
    E: tl.constexpr, E_POW2: tl.constexpr, GROUPS: tl.constexpr, TOPK: tl.constexpr,
    NUM_LOCAL: tl.constexpr, LOCAL_POW2: tl.constexpr, H: tl.constexpr, NPAD: tl.constexpr,
    SCALE_COLS: tl.constexpr, SCALE_POW2: tl.constexpr, CHUNK: tl.constexpr, FP8: tl.constexpr,
    SlotMap=None, MAPPED: tl.constexpr = False,
):  # fmt: skip
    token = tl.program_id(0)
    if token >= T:
        _quantize_chunk(X, Q, MoeBuf, token - T, H, CHUNK, FP8)
        return
    _topk_row(P, Bias, Logits, Ids, Weights, GlobalScale, route_scale, T, token,
              E, GROUPS, True, TOPK, TOPK, E_POW2, True, SlotMap, MAPPED)  # fmt: skip
    tl.debug_barrier()
    slots = tl.arange(0, TOPK)
    ids = tl.load(Ids + token * TOPK + slots)
    weights = tl.load(Weights + token * TOPK + slots)
    local = tl.where((ids >= start) & (ids < start + NUM_LOCAL), ids - start, -1)
    tl.atomic_or(Masks + local, 1 << token, mask=local >= 0, sem="relaxed")
    # The ORs complete before the count: Triton's AMD barrier is s_waitcnt vmcnt(0) lgkmcnt(0) then s_barrier, so a
    # program that acquires the count T reads every token's bits.
    tl.debug_barrier()
    tl.atomic_add(Counters + 0, 1, sem="release")
    # this token's e8m0 scales, while the other tokens are marked
    scols = tl.arange(0, SCALE_POW2)
    j = tl.arange(0, 32)
    xb = tl.load(X + token.to(tl.int64) * H + scols[:, None] * 32 + j[None, :],
                 mask=(scols < SCALE_COLS)[:, None], other=0.0).to(tl.float32)  # fmt: skip
    sexp, _ = _e8m0(tl.max(tl.abs(xb), 1), FP8)
    # The T token programs are the grid's first T (<= 16) and the quantizing programs never wait: all co-resident.
    _spin_until(Counters + 0, T)
    experts = tl.arange(0, LOCAL_POW2)
    masks = tl.load(
        Masks + experts, mask=experts < NUM_LOCAL, other=0, cache_modifier=".cg"
    )
    active = masks != 0
    # block of each local expert = number of active experts below it
    block_of = tl.cumsum(active.to(tl.int32), 0) - active.to(tl.int32)
    mine = tl.load(Masks + local, mask=local >= 0, other=0, cache_modifier=".cg")
    lmask = tl.where(local >= 0, local, 0)
    blk = tl.sum(tl.where(experts[None, :] == lmask[:, None], block_of[None, :], 0), 1)
    rank = _popc(mine & ((1 << token) - 1))
    dst = tl.where(local >= 0, blk * 32 + rank, -1)
    tl.store(SortedIds + dst, token | (slots << 24), mask=dst >= 0)
    tl.store(SortedW + dst, weights, mask=dst >= 0)
    for s in tl.static_range(TOPK):
        d = tl.sum(tl.where(slots == s, dst, 0), 0)
        if d >= 0:
            tl.store(
                SortedScales + _shuffle_idx(NPAD, d, scols),
                sexp.to(tl.uint8),
                mask=scols < SCALE_COLS,
            )
    if token == 0:
        counts = _popc(masks)
        tl.store(SortedE + block_of, experts, mask=active)
        nblocks = tl.sum(active.to(tl.int32), 0)
        tl.store(NValid, nblocks * 32)
        tl.store(NValid + 1, T)
        pad = T | (TOPK << 24)
        r = tl.arange(0, 32)
        rows = block_of[:, None] * 32 + r[None, :]
        is_pad = active[:, None] & (r[None, :] >= counts[:, None])
        tl.store(SortedIds + rows, pad, mask=is_pad)
        tl.store(SortedW + rows, 0.0, mask=is_pad)
    # the last token program resets the masks and counters for the next launch
    tl.debug_barrier()
    if tl.atomic_add(Counters + 1, 1, sem="acq_rel") == T - 1:
        tl.store(Masks + experts, 0, mask=experts < NUM_LOCAL)
        tl.store(Counters + 0, 0)
        tl.store(Counters + 1, 0)


class FrontState:
    """Zeroed sync words, persistent per layer: CUDA-graph replays reuse them and each launch resets them, so at most
    one launch per layer may be in flight (one stream per layer, as the model runs)."""

    def __init__(self, device, num_local):
        assert num_local <= MAX_LOCAL_EXPERTS
        self.masks = torch.zeros(MAX_LOCAL_EXPERTS, dtype=torch.int32, device=device)
        self.counters = torch.zeros(2, dtype=torch.int32, device=device)
        self.num_local = num_local


def fused_front(
    state,
    partials,
    bias,
    global_scale,
    route_scale,
    x,
    start,
    num_experts,
    topk=8,
    fp8=False,
    slot_map=None,
):
    """Router partials (GROUPS, T, E) + bf16 x (T, H) -> (weights, ids, sorted_ids, sorted_weights,
    sorted_expert_ids, num_valid_ids, q, sorted_scales, moe_buf) in AITER's layouts for block_m 32. q is packed
    MXFP4 (T, H / 2), or with fp8 MXFP8 e4m3 bytes (T, H); experts [start, start + state.num_local) are local.
    slot_map is route_topk's."""
    groups, t, e = partials.shape
    h = x.shape[1]
    assert (
        1 <= t <= MAX_TOKENS and e == num_experts and topk == 8 and h % QUANT_CHUNK == 0
    )
    assert x.is_contiguous() and x.dtype == torch.bfloat16
    dev = x.device
    padded = t * topk + num_experts * BLOCK_M - topk
    padded = (padded + BLOCK_M - 1) // BLOCK_M * BLOCK_M
    npad = ((h // 32) + 7) // 8 * 8
    logits = torch.empty((t, e), dtype=torch.float32, device=dev)
    ids = torch.empty((t, topk), dtype=torch.int32, device=dev)
    weights = torch.empty((t, topk), dtype=torch.float32, device=dev)
    sorted_ids = torch.empty(padded, dtype=torch.int32, device=dev)
    sorted_w = torch.empty(padded, dtype=torch.float32, device=dev)
    sorted_e = torch.empty(padded // BLOCK_M, dtype=torch.int32, device=dev)
    nvalid = torch.empty(2, dtype=torch.int32, device=dev)
    q = torch.empty((t, h if fp8 else h // 2), dtype=torch.uint8, device=dev)
    scales = torch.empty(
        ((padded + 31) // 32 * 32, npad), dtype=torch.uint8, device=dev
    )
    moe_buf = torch.empty((t, h), dtype=torch.bfloat16, device=dev)
    _front_kernel[(t + t * (h // QUANT_CHUNK),)](
        partials, bias, global_scale, route_scale, logits, ids, weights,
        x, q, moe_buf, sorted_ids, sorted_w, sorted_e, nvalid, scales,
        state.masks, state.counters, t, start,
        e, triton.next_power_of_2(e), groups, topk,
        state.num_local, triton.next_power_of_2(state.num_local), h, npad,
        h // 32, triton.next_power_of_2(h // 32), QUANT_CHUNK, fp8,
        SlotMap=slot_map,
        MAPPED=slot_map is not None,
        num_warps=4,
        enable_fp_fusion=False,  # as route_topk, for bitwise routing
    )  # fmt: skip
    return weights, ids, sorted_ids, sorted_w, sorted_e, nvalid, q, scales, moe_buf
