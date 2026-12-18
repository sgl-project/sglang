"""Decode MoE of one EP8 rank of Inkling-2-Small (384 experts, top-8, hidden 4608, intermediate 2304, SiTUv2,
MXFP4 weights and activations). At token buckets 1 and 2 (and 4 without FUSE_S2_BUCKETS' one launch), two launches:

1. the front and stage 1 in one launch (FlyDSL, compile_front_s1): every workgroup routes the tokens itself; the
   stage 1 workgroups (32-column tiles of an active expert's gate/up weights) quantize their block's rows of x into
   LDS and run the gate/up GEMM, SiTUv2 and the MXFP4 requantization of the intermediate; workgroup 0 writes
   AITER's sorted layout for stage 2 and zeroes the output. No workgroup waits for another.
2. stage 2 (FlyDSL, compile_stage2_decode): the down GEMM, weighted by the routing weights and accumulated into the
   output with bf16 atomics.

At bucket 4 (FUSE_S2_BUCKETS) one launch: compile_front_s1 with stage 2 inside, each stage 1 workgroup's waves then
computing stage 2's columns of its blocks from the intermediate the block's workgroups hand over in tagged records;
on a device with too few CUs for all its workgroups at once, the two launches above.

At bucket 8 (WIDE_FRONT_BUCKETS), also two launches: the front and stage 1 in one launch (compile_front_s1_wide:
workgroups of eight waves that find only the local experts' token masks, four of which then run stage 1 tiles, and
token workgroups that write the sorted layout and zero the output), then stage 2 (AITER's compile_gemm2_a4w4_port
with gemm2_body_v2). At bucket 16 (FUSE_S2_BUCKETS) one launch: compile_front_s1_wide with stage 2 inside, each wide
workgroup's waves then computing stage 2's columns of its blocks from the intermediate other workgroups hand over in
tagged records; on a device with too few CUs for all its workgroups at once, the two launches of bucket 8 instead.
Every token count pads to a bucket (1, 2, 4, 8, 16) with its own stage kernels.

The sorted layout is AITER's, as moe_sorting writes it: every active local expert holds one 32-row block, experts
ascending (at bucket 1 in the order of the token's routes instead), tokens ascending inside it; entries are
token | (slot << 24), padding token_num | (topk << 24);
sorted_expert_ids = local expert index per block; num_valid_ids = [blocks * 32, token_num]; the scale of sorted
row r, column c sits at mx_scale_shuffle_idx(pad8(H / 32), r, c) (aiter csrc/include/mx_quant_utils.h).

Vendored byte-for-byte from the Inkling-2 decode MoE package (inkling_moe_decode.py, sha256 29dffcb0), so
pre-commit leaves it unformatted; inkling2_moe_aiter runs it under SGLANG_INKLING2_FLYDSL_DECODE.
"""

import functools
import os

import torch

MAX_TOKENS = 16
BLOCK_M = 32
TOPK = 8
GATE_CAP = 4.0
UP_CAP = 25.0

# The stage kernels of each padded token bucket: stage 1 waves along K per tile, 128-K steps a wave keeps in flight
# and (bucket 4) tiles per fused workgroup; stage 2 tile N, tile K, persistent grid and nontemporal loads.
S1_K_WAVES_T1 = 6
S1_LOOKAHEAD_T1 = 6
S2_TILE_N_T1 = 128
S2_TILE_K_T1 = 256
S2_PERSIST_T1 = 1
S2_NT_T1 = 1

S1_K_WAVES_T4 = 2
S1_LOOKAHEAD_T4 = 6
# 2 tiles of 2 waves: 252 workgroups of 4 waves for 7 active experts, one per CU and a wave per SIMD (two 2-wave
# workgroups on a CU share a SIMD, whose younger wave cannot issue its loads until the older one has issued all of
# its own)
S1_TILES_T4 = 2
S2_TILE_N_T4 = 128
S2_TILE_K_T4 = 256
S2_PERSIST_T4 = 0
S2_NT_T4 = 1

S1_K_WAVES_T16 = 1
S1_LOOKAHEAD_T16 = 9
S2_TILE_N_T16 = 256
S2_TILE_K_T16 = 256
S2_PERSIST_T16 = 0
S2_NT_T16 = 1

# The buckets without knobs: stage 1 (waves along K, steps in flight) as its neighbouring timed bucket, and
# SGLang PR 55901's stage 2 (tile N, tile K, persistent, nontemporal).
FIXED_KERNELS = {
    2: ((6, 6), (128, 256, 0, 0)),
    8: ((1, 9), (128, 256, 0, 1)),
}


# A bucket with a decode stage 2 (16-column tiles per wave, waves along K, nontemporal weight loads, blocks in the
# grid or 0 for every block that can be active, intermediate loads of valid rows only, optionally a CU's tile pairs)
# runs compile_stage2_decode instead of AITER's stage 2; None keeps AITER's.
S2_DECODE_T1 = (1, 1, 1, 4, 3, True)
S2_DECODE_T4 = (4, 3, 1, 8, 2)
S2_DECODE_T16 = None


def _bucket_kernels():
    def stage2(decode, *aiter):
        return ("decode", *decode) if decode is not None else aiter

    kernels = dict(FIXED_KERNELS)
    kernels[1] = (
        (S1_K_WAVES_T1, S1_LOOKAHEAD_T1),
        stage2(S2_DECODE_T1, S2_TILE_N_T1, S2_TILE_K_T1, S2_PERSIST_T1, S2_NT_T1),
    )
    kernels[4] = (
        (S1_K_WAVES_T4, S1_LOOKAHEAD_T4, S1_TILES_T4),
        stage2(S2_DECODE_T4, S2_TILE_N_T4, S2_TILE_K_T4, S2_PERSIST_T4, S2_NT_T4),
    )
    kernels[16] = (
        (S1_K_WAVES_T16, S1_LOOKAHEAD_T16),
        stage2(S2_DECODE_T16, S2_TILE_N_T16, S2_TILE_K_T16, S2_PERSIST_T16, S2_NT_T16),
    )
    return kernels


def _bucket(tokens):
    return 1 << (tokens - 1).bit_length()



import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.act import SituParams, gate_up_act


# -----------------------------------------------------------------------------------------------------------------
# the front inside the stage 1 launch

# The token buckets whose front runs inside the stage 1 launch of compile_front_s1 (the others: compile_front_s1_wide).
FUSE_FRONT_BUCKETS = (1, 2, 4)
# Stage 1 workgroups per n tile in the fused launch: workgroup g runs m blocks g, g + G, ... (G per bucket), so that
# every workgroup is resident at once and none finds no block after the others have finished.
FRONT_BLOCK_GROUPS = {1: 4, 2: 8, 4: 8}
# LDS words of the front workgroup's routing scratch: each (token, slot)'s expert, then per local expert its token
# mask and block, the active local experts in block order, and their number.
R_IDS, R_MASK, R_BLOCK, R_SORTED_E, R_NACT = 0, 128, 192, 256, 320
ROUTE_LDS_BYTES = 1536
# The stage 1 workgroups' routing (_route_tile): the token groups their waves split the tokens into per bucket, and
# the LDS words of each token's local expert mask (two words per token) when there is more than one group.
ROUTE_TOKEN_GROUPS = {1: 1, 2: 1, 4: 4}
R_TMASK = 0
# Bucket 1 (_route_layout_ordered): the top-8 rounds after which a stage 1 workgroup whose block's expert is among
# the popped ones issues its prologue for it, the wave that finishes the rounds and checks that expert, and the
# prologue step after whose loads the wave quantizes its K slice of x.
T1_SPEC_ROUNDS = 3
T1_VERIFY_WAVE = 2
T1_X_QUANT_STEP = 3
# Leading kernel arguments of compile_front_s1 that the hardware preloads into SGPRs (one more, arg_x, when the
# x loads go out at the kernel's start).
KERNARG_PRELOAD = 5
_LOG2E = 1.4426950408889634
# Debug: each workgroup's thread 0 writes timestamps (s_memrealtime, 100 MHz) at
# _front_debug_buf[workgroup * FRONT_DEBUG_SLOTS].
FRONT_DEBUG = False
FRONT_DEBUG_SLOTS = 16


@functools.cache
def _front_debug_buf(device):
    return torch.zeros(8192 * FRONT_DEBUG_SLOTS, dtype=torch.int64, device=device)


def _gptr(addr_i64, elem=fx.Int32, align=4):
    return fx.inttoptr(fx.PointerType.get(elem.ir_type, fx.AddressSpace.Global, align), fx.Int64(addr_i64))


def _now():
    return fx.Int64(llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], []))


def _hw_reg(reg):
    return fx.Int32(llvm.InlineAsmOp(T.i32, [], f"s_getreg_b32 $0, {reg}", "=s", has_side_effects=True).result)


@flyc.jit
def _stamp_at(dbg, tx, slot, t):
    if tx == fx.Int32(0):
        fx.ptr_store(t, _gptr(dbg + fx.Int64(slot * 8), fx.Int64, 8))


@flyc.jit
def _stamp(dbg, tx, slot):
    if const_expr(FRONT_DEBUG):
        rocdl.sched_barrier(0)
        _stamp_at(dbg, tx, slot, _now())
        rocdl.sched_barrier(0)


def _u32_gt(a, b):
    return fx.Uint32(a) > fx.Uint32(b)


def _u64(hi, lo):
    return (fx.Uint64(fx.Uint32(hi)) << fx.Uint64(32)) | fx.Uint64(fx.Uint32(lo))


# DPP steps of a wave max into lane 63: xor 1, xor 2, the half-row and row mirrors (each 16-lane row then holds its
# max), then the row broadcasts of lane 15 into rows 1 and 3 and of lane 31 into rows 2 and 3.
_WAVE_MAX_DPP = ((177, 0xF), (78, 0xF), (321, 0xF), (320, 0xF), (322, 0xA), (323, 0xC))


def _dpp(v, ctrl, row_mask=0xF):
    return fx.Int32(fx.rocdl.update_dpp(T.i32, fx.Int32(v).ir_value(), fx.Int32(v).ir_value(), ctrl, row_mask, 0xF,
                                        False))  # fmt: skip


def _wave_umax(v):
    # old = 0, the identity of the unsigned max, lets LLVM fold each DPP move into the v_max_u32
    for ctrl, row_mask in _WAVE_MAX_DPP:
        o = fx.Int32(fx.rocdl.update_dpp(T.i32, fx.Int32(0).ir_value(), fx.Int32(v).ir_value(), ctrl, row_mask, 0xF,
                                         False))  # fmt: skip
        v = _u32_gt(o, v).select(o, v)
    return fx.Int32(rocdl.readlane(T.i32, v.ir_value(), 63))


def _ucx(a, b):
    gt = _u32_gt(a, b)
    return gt.select(a, b), gt.select(b, a)


def _usort6(k):
    """The 6 keys of a lane in descending (unsigned) order."""
    k = list(k)
    for i, j in ((0, 5), (1, 3), (2, 4), (1, 2), (3, 4), (0, 3), (2, 5), (0, 1), (2, 3), (4, 5), (1, 2), (3, 4)):
        k[i], k[j] = _ucx(k[i], k[j])
    return k


@flyc.jit
def _store_ids(r_lds, lane, t, ids):
    if lane == fx.Int32(0):
        for s in range_constexpr(TOPK):
            fx.ptr_store(fx.Int32(ids[s]), r_lds + (t * fx.Int32(TOPK) + fx.Int32(R_IDS + s)))


def _exact_ids(lane, logits, bias):
    """A token's exact top-8 (wave-uniform expert ids, in order), ordered as torch orders sigmoid + bias (NaN as
    -inf, ties to the lower expert): eight rounds of a 64-bit (key << 32 | 0xFFFF - expert) wave max."""
    his, los = [], []
    for j in range_constexpr(len(logits)):
        sel = fx.Float32(1.0) / (fx.Float32(1.0) + fx.math.exp(fx.Float32(0.0) - logits[j])) + bias[j]
        bits = sel.bitcast(fx.Int32)
        is_nan = _u32_gt(bits & fx.Int32(0x7FFFFFFF), fx.Int32(0x7F800000))
        bits = is_nan.select(fx.Int32(-8388608), bits)  # -inf
        his.append(bits ^ (bits < fx.Int32(0)).select(fx.Int32(-1), fx.Int32(-2147483648)))
        los.append(fx.Int32(0xFFFF - 64 * j) - lane)
    ids = []
    for _ in range_constexpr(TOPK):
        bh, bl = his[0], los[0]
        for j in range_constexpr(1, len(logits)):
            gt = _u64(his[j], los[j]) > _u64(bh, bl)
            bh = gt.select(his[j], bh)
            bl = gt.select(los[j], bl)
        for ctrl, row_mask in _WAVE_MAX_DPP:
            oh = _dpp(bh, ctrl, row_mask)
            ol = _dpp(bl, ctrl, row_mask)
            gt = _u64(oh, ol) > _u64(bh, bl)
            bh = gt.select(oh, bh)
            bl = gt.select(ol, bl)
        wl = fx.Int32(rocdl.readlane(T.i32, bl.ir_value(), 63))
        ids.append(fx.Int32(0xFFFF) - wl)
        for j in range_constexpr(len(logits)):
            his[j] = (los[j] == wl).select(fx.Int32(0), his[j])
    return ids


@flyc.jit
def _route_exact(r_lds, lane, t, logits, bias):
    _store_ids(r_lds, lane, t, _exact_ids(lane, logits, bias))


def _route_load(lane, t, i32_tokens, a_partials, groups, num_experts):
    """The router logits of token t (or of token 0 past T) in expert 64 j + lane of each lane, j < E / 64."""
    t = (t < i32_tokens).select(t, fx.Int32(0))
    logits = []
    for j in range_constexpr(num_experts // 64):
        col = lane + fx.Int32(64 * j)
        lg = None
        for g in range_constexpr(groups):
            v = fx.Float32(fx.generic_load(
                _gptr(fx.Int64(a_partials) + (fx.Int64(fx.Int32(g) * i32_tokens + t) * fx.Int64(num_experts)
                                              + fx.Int64(col)) * fx.Int64(4), fx.Float32), dtype=fx.Float32))  # fmt: skip
            lg = v if g == 0 else lg + v
        logits.append(lg)
    return logits


def _fast_keys(logits, bias, lane):
    """The Gluon front's keys: (sigmoid + bias + 8) * 2^19 from the hardware exp2 and reciprocal, clamped to 23
    bits, above the 9 bits of 511 - expert (expert 64 j + lane)."""
    keys = []
    for j in range_constexpr(len(logits)):
        e = fx.math.exp2(logits[j] * fx.Float32(-_LOG2E), fastmath="afn")
        sel = fx.Float32(rocdl.rcp(T.f32, (fx.Float32(1.0) + e).ir_value())) + bias[j]
        f = fx.math.fma(sel, fx.Float32(524288.0), fx.Float32(4194304.0))
        f = (f > fx.Float32(0.0)).select(f, fx.Float32(0.0))
        f = (f < fx.Float32(8388607.0)).select(f, fx.Float32(8388607.0))
        keys.append((fx.Int32(f) << fx.Int32(9)) | (fx.Int32(511 - 64 * j) - lane))
    return _usort6(keys)


def _fast_top8(lane, logits, bias, dbg, tx):
    """The top-8 of each token of logits by one wave (expert 64 j + lane in lane), as the Gluon front picks them:
    each lane's keys sorted, then eight rounds of a wave max whose lane pops its head, the tokens interleaved.
    Returns each token's 8 experts and whether its 8th and 9th keys are within 3 units (then only the exact order is
    right). After the 8 pops every lane's head is below the 8th key and the 9th key is the largest head, so the 9th
    is close iff some head is: one ballot instead of a ninth wave max."""
    n = len(logits)
    cols = len(logits[0])
    keys = [_fast_keys(logits[u], bias, lane) for u in range(n)]
    ids = [[] for _ in range(n)]
    top = [_wave_umax(keys[u][0]) for u in range(n)]
    _stamp(dbg, tx, 4)
    for r in range_constexpr(TOPK):
        for u in range_constexpr(n):
            ids[u].append(fx.Int32(511) - (top[u] & fx.Int32(511)))
            win = keys[u][0] == top[u]
            for j in range_constexpr(cols - 1):
                keys[u][j] = win.select(keys[u][j + 1], keys[u][j])
            keys[u][cols - 1] = win.select(fx.Int32(0), keys[u][cols - 1])
        if const_expr(r < TOPK - 1):
            top = [_wave_umax(keys[u][0]) for u in range(n)]
    _stamp(dbg, tx, 5)
    slow = [
        fx.Int64(rocdl.ballot(T.i64, (fx.Uint32(top[u]) >> fx.Uint32(9))
                              < (fx.Uint32(keys[u][0]) >> fx.Uint32(9)) + fx.Uint32(3))) != fx.Int64(0)
        for u in range(n)
    ]  # fmt: skip
    return ids, slow


@flyc.jit
def _route_wave(r_lds, lane, ts, i32_tokens, logits, bias, dbg, tx):
    """The routes of tokens ts by one wave into r_lds[R_IDS]."""
    if ts[0] < i32_tokens:
        ids, slow = _fast_top8(lane, logits, bias, dbg, tx)
        for u in range_constexpr(len(ts)):
            _route_finish(r_lds, lane, ts[u], i32_tokens, ids[u], slow[u], logits[u], bias)


@flyc.jit
def _route_finish(r_lds, lane, t, i32_tokens, ids, slow, logits, bias):
    if t < i32_tokens:
        _store_ids(r_lds, lane, t, ids)
        if slow:
            _route_exact(r_lds, lane, t, logits, bias)


@flyc.jit
def _route_layout(r_lds, tx_i32, nthreads, i32_tokens, i32_start, t_max, num_local):
    """From the routes in r_lds: each local expert's token mask, its block (the active experts below it) and the
    active experts in block order. Ends with a barrier."""
    for i in range_constexpr((t_max * TOPK + nthreads - 1) // nthreads):
        e = fx.Int32(i * nthreads) + tx_i32
        if e < i32_tokens * fx.Int32(TOPK):
            local = fx.Int32(fx.ptr_load(r_lds + (e + fx.Int32(R_IDS)))) - i32_start
            if fx.Uint32(local) < fx.Uint32(num_local):
                fx.atomic_or(r_lds + (local + fx.Int32(R_MASK)), fx.Int32(1) << (e >> fx.Int32(3)),
                             syncscope=fx.rocdl.SyncScope.Workgroup)  # fmt: skip
    gpu.barrier()
    if tx_i32 < fx.Int32(64):
        mask = fx.Int32(fx.ptr_load(r_lds + (tx_i32 + fx.Int32(R_MASK))))
        active = (mask != fx.Int32(0)) & (tx_i32 < fx.Int32(num_local))
        ballot = fx.Int64(rocdl.ballot(T.i64, active))
        below = ballot & ((fx.Int64(1) << fx.Int64(tx_i32)) - fx.Int64(1))
        block = fx.Int32(fx.math.ctpop(below))
        if active:
            fx.ptr_store(tx_i32, r_lds + (block + fx.Int32(R_SORTED_E)))
            fx.ptr_store(block, r_lds + (tx_i32 + fx.Int32(R_BLOCK)))
        if tx_i32 == fx.Int32(0):
            fx.ptr_store(fx.Int32(fx.math.ctpop(ballot)), r_lds + fx.Int32(R_NACT))
    gpu.barrier()


@flyc.jit
def _route_layout_ordered(r_lds, tx_i32, i32_start, num_local):
    """_route_layout of one token with the blocks in the order of its routes (R_IDS slots) instead of ascending
    experts: block b holds the b-th local expert among the token's eight. Ends with a barrier."""
    if tx_i32 < fx.Int32(64):
        ok = tx_i32 < fx.Int32(TOPK)
        local = fx.Int32(fx.ptr_load(r_lds + (fx.min(tx_i32, fx.Int32(TOPK - 1)) + fx.Int32(R_IDS)))) - i32_start
        is_local = ok & (fx.Uint32(local) < fx.Uint32(num_local))
        ballot = fx.Int64(rocdl.ballot(T.i64, is_local))
        block = fx.Int32(fx.math.ctpop(ballot & ((fx.Int64(1) << fx.Int64(tx_i32)) - fx.Int64(1))))
        if is_local:
            fx.ptr_store(fx.Int32(1), r_lds + (local + fx.Int32(R_MASK)))
            fx.ptr_store(block, r_lds + (local + fx.Int32(R_BLOCK)))
            fx.ptr_store(local, r_lds + (block + fx.Int32(R_SORTED_E)))
        if tx_i32 == fx.Int32(0):
            fx.ptr_store(fx.Int32(fx.math.ctpop(ballot)), r_lds + fx.Int32(R_NACT))
    gpu.barrier()


def _pop(keys, top):
    """The lane whose head key is the wave's top drops it: its sorted keys shift up."""
    win = keys[0] == top
    keys = list(keys)
    for j in range_constexpr(len(keys) - 1):
        keys[j] = win.select(keys[j + 1], keys[j])
    keys[-1] = win.select(fx.Int32(0), keys[-1])
    return keys


def _nth_local(ids, i32_start, num_local, n):
    """The local index of the n-th local expert of ids (from 0, in their order), or -1, and the number of local
    experts in ids."""
    res = fx.Int32(-1)
    cnt = fx.Int32(0)
    for e in ids:
        local = e - i32_start
        is_local = fx.Uint32(local) < fx.Uint32(num_local)
        res = (is_local & (cnt == n)).select(local, res)
        cnt = cnt + is_local.select(fx.Int32(1), fx.Int32(0))
    return res, cnt


@flyc.jit
def _ordered_experts(lane, ids, slow, logits, bias, i32_start, num_local, n0, n1):
    """The local experts of blocks n0 and n1 (-1 if none) and the number of blocks, the blocks in the order of the
    token's routes (_route_layout_ordered): the fast top-8's, or the exact one's when its 8th and 9th keys are
    close."""
    e0, nact = _nth_local(ids, i32_start, num_local, n0)
    e1, _ = _nth_local(ids, i32_start, num_local, n1)
    if slow:
        exact = _exact_ids(lane, logits, bias)
        e0, nact = _nth_local(exact, i32_start, num_local, n0)
        e1, _ = _nth_local(exact, i32_start, num_local, n1)
    return e0, e1, nact


@flyc.jit
def _clear_masks(r_lds, tx_i32):
    if tx_i32 < fx.Int32(64):
        fx.ptr_store(fx.Int32(0), r_lds + (tx_i32 + fx.Int32(R_MASK)))


def _route_all(r_lds, tx_i32, nthreads, t_max, i32_tokens, i32_start, a_partials, a_bias, groups, num_experts,
               num_local, dbg, ordered=False):  # fmt: skip
    """Every token's top-8 (wave w takes tokens w, w + waves, ..., together) and the layout; returns the active
    blocks."""
    waves = nthreads // 64
    lane = tx_i32 % fx.Int32(64)
    wave = fx.Int32(rocdl.readfirstlane(T.i32, (tx_i32 // fx.Int32(64)).ir_value()))
    _clear_masks(r_lds, tx_i32)
    # every load first: the bias and each pass's logits
    bias = [
        fx.Float32(fx.generic_load(_gptr(fx.Int64(a_bias) + fx.Int64(lane + fx.Int32(64 * j)) * fx.Int64(4),
                                         fx.Float32), dtype=fx.Float32))
        for j in range_constexpr(num_experts // 64)
    ]  # fmt: skip
    passes = (t_max + waves - 1) // waves
    logits = [
        _route_load(lane, fx.Int32(p * waves) + wave, i32_tokens, a_partials, groups, num_experts)
        for p in range_constexpr(passes)
    ]
    _route_wave(r_lds, lane, [fx.Int32(p * waves) + wave for p in range(passes)], i32_tokens, logits, bias, dbg,
                tx_i32)  # fmt: skip
    gpu.barrier()
    _stamp(dbg, tx_i32, 6)
    if const_expr(ordered):
        _route_layout_ordered(r_lds, tx_i32, i32_start, num_local)
    else:
        _route_layout(r_lds, tx_i32, nthreads, i32_tokens, i32_start, t_max, num_local)
    return fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(r_lds + fx.Int32(R_NACT))))


def _local_mask(lane, ids, i32_start, num_local):
    """Bit e: local expert e (expert start + e) is one of ids."""
    m = fx.Int64(0)
    for s in range_constexpr(TOPK):
        m = m | fx.Int64(rocdl.ballot(T.i64, lane + i32_start == ids[s]))
    return m & fx.Int64((1 << num_local) - 1 if num_local < 64 else -1)


@flyc.jit
def _token_mask(lane, ids, slow, logits, bias, i32_start, num_local):
    m = _local_mask(lane, ids, i32_start, num_local)
    if slow:
        m = _local_mask(lane, _exact_ids(lane, logits, bias), i32_start, num_local)
    return m


@flyc.jit
def _store_masks(r_lds, lane, wave, tw, ts, masks):
    if (lane == fx.Int32(0)) & (wave < fx.Int32(tw)):
        for u in range_constexpr(len(ts)):
            fx.ptr_store(fx.Int32(masks[u]), r_lds + (ts[u] * fx.Int32(2) + fx.Int32(R_TMASK)))
            fx.ptr_store(fx.Int32(masks[u] >> fx.Int64(32)), r_lds + (ts[u] * fx.Int32(2) + fx.Int32(R_TMASK + 1)))


def _route_loads(tx_i32, nthreads, t_max, i32_tokens, a_partials, a_bias, groups, num_experts):
    """_route_tile's bias and router logits. Each wave's tokens come from the thread id in VGPRs, so that at the
    kernel's start no SGPR is written while the loads of the other kernel arguments are in flight (a write into
    their registers would wait for them)."""
    lane = tx_i32 % fx.Int32(64)
    tw = min(ROUTE_TOKEN_GROUPS[t_max], nthreads // 64)
    w0 = (tx_i32 // fx.Int32(64)) % fx.Int32(tw) if tw > 1 else fx.Int32(0)
    bias = [
        fx.Float32(fx.generic_load(_gptr(fx.Int64(a_bias) + fx.Int64(lane + fx.Int32(64 * j)) * fx.Int64(4),
                                         fx.Float32), dtype=fx.Float32))
        for j in range_constexpr(num_experts // 64)
    ]  # fmt: skip
    logits = [
        _route_load(lane, w0 + fx.Int32(p * tw), i32_tokens, a_partials, groups, num_experts)
        for p in range((t_max + tw - 1) // tw)
    ]
    return bias, logits


def _pin(vals):
    """Keeps the loads of vals ahead of this point: an empty inline asm reads them (after waiting for them)."""
    llvm.InlineAsmOp(None, [v.ir_value() for v in vals], "", ",".join(["v"] * len(vals)), has_side_effects=True)


def _route_tile(r_lds, tx_i32, nthreads, t_max, i32_tokens, i32_start, loads, dbg, num_local):
    """A stage 1 workgroup's routes, from _route_loads' loads: per token t < t_max the mask of its local experts
    (_local_mask; zero past T). The waves split the tokens into ROUTE_TOKEN_GROUPS[t_max] groups (wave w routes
    group w % groups): with one group every wave routes every token and nothing crosses waves; with more the masks
    go through LDS and one barrier."""
    waves = nthreads // 64
    lane = tx_i32 % fx.Int32(64)
    wave = fx.Int32(rocdl.readfirstlane(T.i32, (tx_i32 // fx.Int32(64)).ir_value()))
    tw = min(ROUTE_TOKEN_GROUPS[t_max], waves)
    passes = (t_max + tw - 1) // tw
    w0 = wave % fx.Int32(tw) if tw > 1 else fx.Int32(0)
    ts = [w0 + fx.Int32(p * tw) for p in range(passes)]
    bias, logits = loads
    ids, slow = _fast_top8(lane, logits, bias, dbg, tx_i32)
    masks = [
        (ts[u] < i32_tokens).select(_token_mask(lane, ids[u], slow[u], logits[u], bias, i32_start, num_local),
                                    fx.Int64(0))
        for u in range(passes)
    ]  # fmt: skip
    if tw == 1:
        return masks
    _store_masks(r_lds, lane, wave, tw, ts, masks)
    gpu.barrier()
    _stamp(dbg, tx_i32, 6)
    out = []
    for t in range_constexpr(t_max):
        lo = rocdl.readfirstlane(T.i32, fx.ptr_load(r_lds + fx.Int32(R_TMASK + 2 * t)))
        hi = rocdl.readfirstlane(T.i32, fx.ptr_load(r_lds + fx.Int32(R_TMASK + 2 * t + 1)))
        out.append(_u64(hi, lo))
    return out


def _block_expert(lane, active, by):
    """The local expert of block by: the by-th set bit of active (blocks hold the active experts ascending)."""
    below = rocdl.mbcnt_hi(T.i32, fx.Int32(active >> fx.Int64(32)).ir_value(),
                           rocdl.mbcnt_lo(T.i32, fx.Int32(active).ir_value(), fx.Int32(0).ir_value()))  # fmt: skip
    is_set = ((active >> fx.Int64(lane)) & fx.Int64(1)) != fx.Int64(0)
    hit = fx.Int64(rocdl.ballot(T.i64, is_set & (fx.Int32(below) == by)))
    return fx.Int32(fx.math.ctpop((hit - fx.Int64(1)) & ~hit))


def _e8m0_fx(amax):
    """_e8m0 of the front (AITER's RoundUp): the biased exponent of ceil_pow2(amax / 6)."""
    amax = (amax > fx.Float32(1e-10)).select(amax, fx.Float32(1e-10))
    bits = (amax * fx.Float32(0.16666667163372040)).bitcast(fx.Int32)
    e = (bits >> fx.Int32(23)) & fx.Int32(0xFF)
    bump = (e < fx.Int32(0xFF)) & ((bits & fx.Int32(0x7FFFFF)) != fx.Int32(0))
    return bump.select(e + fx.Int32(1), e)


@flyc.jit
def _front_outputs(r_lds, tx_i32, nthreads, t_max, i32_tokens, i32_start, nact, a_partials, a_gscale,
                   f32_route_scale, groups, num_experts, num_local, model_dim, a_sorted_ids, a_sorted_w, a_sorted_e,
                   a_nvalid, a_out):  # fmt: skip
    """The front workgroup: AITER's sorted layout for stage 2 (sorted_ids, the renormalized sigmoid weights in
    sorted_w, sorted_expert_ids, num_valid_ids) and the zeroed output. Thread i holds token i // 8's slot i % 8, so
    a token's 8 sigmoids sum over an 8-lane group."""
    gscale = fx.Float32(fx.generic_load(_gptr(a_gscale, fx.Float32), dtype=fx.Float32))
    for rr in range_constexpr((t_max * TOPK + nthreads - 1) // nthreads):
        i = fx.Int32(rr * nthreads) + tx_i32
        ok = i < i32_tokens * fx.Int32(TOPK)
        i_safe = ok.select(i, fx.Int32(0))
        t = i_safe >> fx.Int32(3)
        e = fx.Int32(fx.ptr_load(r_lds + (i_safe + fx.Int32(R_IDS))))
        lg = None
        for g in range_constexpr(groups):
            v = fx.Float32(fx.generic_load(
                _gptr(fx.Int64(a_partials) + (fx.Int64(fx.Int32(g) * i32_tokens + t) * fx.Int64(num_experts)
                                              + fx.Int64(e)) * fx.Int64(4), fx.Float32), dtype=fx.Float32))  # fmt: skip
            lg = v if g == 0 else lg + v
        sig = fx.Float32(1.0) / (fx.Float32(1.0) + fx.math.exp2(lg * fx.Float32(-_LOG2E)))
        total = sig
        for ctrl in (177, 78, 321):
            total = total + _dpp(total.bitcast(fx.Int32), ctrl).bitcast(fx.Float32)
        w = sig * ((fx.Float32(1.0) / total) * (f32_route_scale * gscale))
        local = e - i32_start
        if ok & (fx.Uint32(local) < fx.Uint32(num_local)):
            mask = fx.Int32(fx.ptr_load(r_lds + (local + fx.Int32(R_MASK))))
            block = fx.Int32(fx.ptr_load(r_lds + (local + fx.Int32(R_BLOCK))))
            dst = block * fx.Int32(BLOCK_M) + fx.Int32(fx.math.ctpop(mask & ((fx.Int32(1) << t) - fx.Int32(1))))
            fx.ptr_store(t | ((i_safe & fx.Int32(7)) << fx.Int32(24)), _gptr(fx.Int64(a_sorted_ids) + fx.Int64(dst) * 4))
            fx.ptr_store(w, _gptr(fx.Int64(a_sorted_w) + fx.Int64(dst) * 4, fx.Float32))
    pad = i32_tokens | fx.Int32(TOPK << 24)
    for rr in range_constexpr((num_local * BLOCK_M + nthreads - 1) // nthreads):
        k = fx.Int32(rr * nthreads) + tx_i32
        b = k >> fx.Int32(5)
        if b < nact:
            l = fx.Int32(fx.ptr_load(r_lds + (b + fx.Int32(R_SORTED_E))))
            cnt = fx.Int32(fx.math.ctpop(fx.Int32(fx.ptr_load(r_lds + (l + fx.Int32(R_MASK))))))
            if (k & fx.Int32(31)) >= cnt:
                fx.ptr_store(pad, _gptr(fx.Int64(a_sorted_ids) + fx.Int64(k) * 4))
                fx.ptr_store(fx.Float32(0.0), _gptr(fx.Int64(a_sorted_w) + fx.Int64(k) * 4, fx.Float32))
    for rr in range_constexpr((num_local + nthreads - 1) // nthreads):
        b = fx.Int32(rr * nthreads) + tx_i32
        if b < nact:
            fx.ptr_store(fx.Int32(fx.ptr_load(r_lds + (b + fx.Int32(R_SORTED_E)))),
                         _gptr(fx.Int64(a_sorted_e) + fx.Int64(b) * 4))  # fmt: skip
    if tx_i32 == fx.Int32(0):
        fx.ptr_store(nact * fx.Int32(BLOCK_M), _gptr(fx.Int64(a_nvalid)))
        fx.ptr_store(i32_tokens, _gptr(fx.Int64(a_nvalid) + fx.Int64(4)))
    chunks = model_dim * 2 // 16
    for rr in range_constexpr((t_max * chunks + nthreads - 1) // nthreads):
        k = fx.Int32(rr * nthreads) + tx_i32
        if k < i32_tokens * fx.Int32(chunks):
            fx.generic_store(_gptr(fx.Int64(a_out) + fx.Int64(k) * fx.Int64(16), fx.Int32, 16),
                             fx.Vector.from_elements([fx.Int32(0)] * 4, fx.Int32))  # fmt: skip


@flyc.jit
def _front_fused(r_lds, tx_i32, nthreads, t_max, i32_tokens, i32_start, a_partials, a_gscale, f32_route_scale, groups,
                 num_experts, num_local, model_dim, a_out, a_wrecs, slots, tag):  # fmt: skip
    """The front workgroup of a launch with stage 2 inside: the output zeroed (written through), then per active
    block row its routing weight record (the renormalized sigmoid weight, as _front_outputs's sorted_w). A stage 2
    part that sees a weight record of this call adds to the zeroed output. Thread i holds token i // 8's slot i % 8,
    so a token's 8 sigmoids sum over an 8-lane group."""
    chunks = model_dim * 2 // 16
    out_rsrc = buffer_ops.create_buffer_resource_from_addr(a_out, num_records_bytes=i32_tokens * fx.Int32(model_dim * 2))
    for rr in range_constexpr((t_max * chunks + nthreads - 1) // nthreads):
        k = fx.Int32(rr * nthreads) + tx_i32
        buffer_ops.buffer_store(fx.Vector.from_elements([fx.Int32(0)] * 4, fx.Int32), out_rsrc, k * fx.Int32(16),
                                offset_is_bytes=True, cache_modifier=17)  # fmt: skip
    gscale = fx.Float32(fx.generic_load(_gptr(a_gscale, fx.Float32), dtype=fx.Float32))
    ws = []
    for rr in range_constexpr((t_max * TOPK + nthreads - 1) // nthreads):
        i = fx.Int32(rr * nthreads) + tx_i32
        ok = i < i32_tokens * fx.Int32(TOPK)
        i_safe = ok.select(i, fx.Int32(0))
        t = i_safe >> fx.Int32(3)
        e = fx.Int32(fx.ptr_load(r_lds + (i_safe + fx.Int32(R_IDS))))
        lg = None
        for g in range_constexpr(groups):
            v = fx.Float32(fx.generic_load(
                _gptr(fx.Int64(a_partials) + (fx.Int64(fx.Int32(g) * i32_tokens + t) * fx.Int64(num_experts)
                                              + fx.Int64(e)) * fx.Int64(4), fx.Float32), dtype=fx.Float32))  # fmt: skip
            lg = v if g == 0 else lg + v
        sig = fx.Float32(1.0) / (fx.Float32(1.0) + fx.math.exp2(lg * fx.Float32(-_LOG2E)))
        total = sig
        for ctrl in (177, 78, 321):
            total = total + _dpp(total.bitcast(fx.Int32), ctrl).bitcast(fx.Float32)
        w = sig * ((fx.Float32(1.0) / total) * (f32_route_scale * gscale))
        local = e - i32_start
        live = ok & (fx.Uint32(local) < fx.Uint32(num_local))
        local = live.select(local, fx.Int32(0))
        mask = fx.Int32(fx.ptr_load(r_lds + (local + fx.Int32(R_MASK))))
        block = fx.Int32(fx.ptr_load(r_lds + (local + fx.Int32(R_BLOCK))))
        row = fx.Int32(fx.math.ctpop(mask & ((fx.Int32(1) << t) - fx.Int32(1))))
        ws.append((live, block * fx.Int32(16) + row, w))
    # every wave's zero stores are in memory before any weight record
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    w_rsrc = buffer_ops.create_buffer_resource_from_addr(a_wrecs, num_records_bytes=slots * 16 * 8)
    for live, at, w in ws:
        _store_record(w_rsrc, at * fx.Int32(8), w.bitcast(fx.Int32), tag, live)


def _w13_blocks(bx, inter_dim, row_bytes):
    """The byte offsets in an expert's codes of 32-column tile bx's four 16-row blocks gate 2 bx, gate 2 bx + 1,
    up 2 bx, up 2 bx + 1; a block holds its 128-K steps one after another, 1 KB each (shuffle_weight's layout)."""
    run = bx * fx.Int32(32 * row_bytes)
    return [run + ((t % 2) + (t // 2) * (inter_dim // 16)) * (16 * row_bytes) for t in range(4)]


@functools.cache
def compile_front_s1(*, model_dim, inter_dim, experts, kw, la, t_max, groups, num_experts, tpw=1, fuse_s2=False):
    """The front and stage 1 in one launch, with no wait between workgroups (without fuse_s2). Workgroup 0 is the
    front workgroup; workgroups 1 + (block, n group) are stage 1 workgroups of tpw tiles, whose wave tile * kw + k runs K slice k of
    its tile. Every workgroup routes all T tokens itself: the front workgroup into the LDS layout (_route_all), a
    stage 1 workgroup into per-token local expert masks in registers (_route_tile), from which each wave finds its
    block's expert and tokens and issues its weight loads at once. Each wave then quantizes its own K slice of the
    block's rows of x to MXFP4 (AITER's RoundUp e8m0, the hardware round-to-nearest-even e2m1) into LDS, where its
    MFMA lanes take their operand and scale: no MXFP4 copy of x goes through memory. With tpw > 1 the tiles' waves
    of a K slice share it: they load every token's x of the slice at the kernel's start, behind the routing's loads
    and ahead of the wait for the kernel arguments, and quantize half of it each, during the weight prologue; at
    one token each wave loads its slice there too. The front workgroup writes what only stage 2 reads (AITER's
    sorted layout and weights) and zeroes the output. At one token the blocks follow the token's routes instead of
    ascending experts, so that a stage 1 workgroup can issue its prologue a few top-8 rounds in (tile_ordered).

    With fuse_s2 (_fuse_s2, tpw 2) stage 2 runs here too (no stage 2 launch): the rows epilogue writes the
    intermediate as records (_REC_ROW) instead of AITER's layout, the front workgroup (_front_fused) zeroes out and
    writes weight records, and after each block's stage 1 every wave of the workgroup computes 32 out columns of the
    block over all K: S2F_EARLY of its down-weight steps go out in the K loop's last iterations, the others after
    the workgroup's records, with the first read of the block's records among them; the MFMAs follow the down
    weights' arrival when every wave's first read was all this call's, after polls otherwise. A workgroup waits for
    others' records, so every workgroup must be resident at once (at most one per CU)."""
    K, I = model_dim, inter_dim
    steps = K // 128
    if steps % kw or (steps // kw) % 2:
        raise ValueError(f"K steps {steps} do not split in kw {kw} even runs")
    SW = steps // kw
    LA = max(1, min(la, SW))
    NT = I // 32
    if NT % tpw or tpw > 2:
        raise ValueError(f"{NT} n tiles do not split in groups of {tpw} (at most 2)")
    NTG = NT // tpw
    waves = kw * tpw
    row_bytes = K // 2
    expert_bytes = 2 * I * row_bytes
    sc_group = (K // 256) * 256
    out_row = I // 2
    out_scale_cols = (I // 32 + 7) // 8 * 8
    RS = 36
    rows_max = min(t_max, 16)
    # the epilogue's groups of 4 rows that can hold a block row, spread over the first waves
    row_groups = (rows_max + 3) // 4
    ew = min(kw, row_groups)
    n_gi = (row_groups + ew - 1) // ew
    nthreads = 64 * waves
    max_blocks = min(t_max * TOPK, experts)
    block_groups = min((S2F_BLOCK_GROUPS if fuse_s2 else FRONT_BLOCK_GROUPS)[t_max], max_blocks)
    persist = (max_blocks + block_groups - 1) // block_groups
    nb = SW * 4  # 32-element blocks of a row in a wave's K slice
    q_rounds = (rows_max * nb + 63) // 64
    shared_x = tpw > 1 or t_max == 1
    t1_epi = t_max == 1 and tpw == 1
    ordered = t1_epi and kw > 1
    if ordered and persist > 2:
        raise ValueError("the ordered blocks of one token take at most two block rounds per workgroup")
    red_bytes = waves * 2 * 16 * RS * 4 if kw > 1 else 0
    route_off = red_bytes
    a16_off = route_off + ROUTE_LDS_BYTES
    e8_off = a16_off + kw * rows_max * nb * 16
    lds_bytes = e8_off + kw * rows_max * nb * 4
    slots = block_groups * persist
    # stage 2 part (fuse_s2): wave w of workgroup (group, n group j) takes out columns [32 (waves j + w), + 32) over
    # all K; the block's intermediate goes to LDS over the reduction area (the quantized x serves the later blocks):
    # codes [tile][row][16 B], then e8m0 dwords [tile][row], each with a dummy slot after the last, then the waves'
    # stale flags
    S2_FLAGS = ((NT * rows_max + 1) * 20 + 15) // 16 * 16
    # the down-weight K steps issued in each of the stage 1 K loop's last LA iterations
    early_at = {}
    if fuse_s2:
        assert waves * 32 * NTG == K and kw > 1 and waves <= 4 and S2_FLAGS + 16 <= red_bytes
        for s in range(S2F_EARLY):
            early_at.setdefault(SW - LA + s * LA // S2F_EARLY, []).append(s)
    name = (f"front_s1_t{t_max}_g{groups}_bg{block_groups}_k{K}_i{I}_kw{kw}_la{LA}" + (f"_tp{tpw}" if tpw > 1 else "")
            + ("_s2f" if fuse_s2 else "") + ("_dbg" if FRONT_DEBUG else ""))

    @fx.struct
    class Smem:
        buf: fx.Array[fx.Uint8, lds_bytes, 16]

    @flyc.kernel(name=name, known_block_size=[nthreads, 1, 1])
    def kernel(
        arg_partials: fx.Int64,
        arg_bias: fx.Int64,
        i32_tokens: fx.Int32,
        i32_start: fx.Int32,
        arg_dbg: fx.Int64,
        arg_x: fx.Int64,
        arg_out: fx.Int64,
        arg_out_scale: fx.Int64,
        arg_w: fx.Int64,
        arg_ws: fx.Int64,
        arg_gscale: fx.Int64,
        arg_sorted_ids: fx.Int64,
        arg_sorted_w: fx.Int64,
        arg_sorted_e: fx.Int64,
        arg_nvalid: fx.Int64,
        arg_y: fx.Int64,
        i32_blocks: fx.Int32,
        f32_route_scale: fx.Float32,
        f32_beta: fx.Float32,
        f32_beta_rcp: fx.Float32,
        f32_lbeta: fx.Float32,
        f32_lbeta_rcp: fx.Float32,
        f32_limit: fx.Float32,
        arg_w2: fx.Int64,
        arg_w2s: fx.Int64,
        arg_calls: fx.Int64,
        arg_recs: fx.Int64,
        arg_wrecs: fx.Int64,
    ):
        i32 = fx.Int32
        tx = i32(gpu.thread_id("x"))
        wg = i32(gpu.block_id("x"))
        dbg = arg_dbg + fx.Int64(wg) * fx.Int64(8 * FRONT_DEBUG_SLOTS)

        def stamp(slot):
            _stamp(dbg, tx, slot)

        # slot 0 is stored after the routing, so that its store does not wait for the kernarg load
        t_start = _now() if const_expr(FRONT_DEBUG) else None
        route_pre = None
        x_pre = []
        if const_expr(shared_x):
            # the routing's loads, then every token's x of the wave's K slice, addressed from VGPRs only
            route_pre = _route_loads(tx, nthreads, t_max, i32_tokens, arg_partials, arg_bias, groups, num_experts)
            wv = tx // i32(64)
            rocdl.sched_barrier(0)
            x_pre.extend(_x_tokens_load(tx % i32(64), wv % i32(kw), wv // i32(kw), i32_tokens, arg_x, K, SW, nb,
                                        t_max, tpw))  # fmt: skip
            rocdl.sched_barrier(0)
            _pin(route_pre[0] + [v for lg in route_pre[1] for v in lg])
        lane = tx % 64
        wave = i32(rocdl.readfirstlane(T.i32, (tx // 64).ir_value())) if waves > 1 else i32(0)
        # the wave's K slice, and the first wave of its tile
        ks = wave % i32(kw) if tpw > 1 else wave
        w_tile = wave - ks if tpw > 1 else i32(0)
        l16 = lane % 16
        q16 = lane // 16
        lds = fx.SharedAllocator().allocate(Smem).peek()
        red = fx.recast_iter(fx.Float32, lds.buf.ptr)
        r_lds = fx.recast_iter(fx.Int32, lds.buf.ptr) + fx.Int64(route_off // 4)
        a16 = fx.recast_iter(fx.Int32, lds.buf.ptr) + fx.Int64(a16_off // 4)
        e8 = fx.recast_iter(fx.Int32, lds.buf.ptr) + fx.Int64(e8_off // 4)
        tile = wg - i32(1)
        bx = tile % NT if tpw == 1 else (tile % NTG) * tpw + wave // i32(kw)
        group = tile // NTG

        def loader(expert, valid=None):
            """The weight loads of the wave's K slice of tile bx of expert; with valid false, out of range (no
            memory access)."""
            w_bytes = expert_bytes if valid is None else valid.select(i32(expert_bytes), i32(0))
            s_bytes = experts * 2 * I * (K // 32) if valid is None else valid.select(i32(experts * 2 * I * (K // 32)),
                                                                                       i32(0))  # fmt: skip
            w_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_w + fx.Int64(expert) * fx.Int64(expert_bytes), num_records_bytes=w_bytes
            )
            ws_rsrc = buffer_ops.create_buffer_resource_from_addr(arg_ws, num_records_bytes=s_bytes)
            s0 = ks * SW
            lane_w = q16 * 64 + l16 * 4
            lane_sc = q16 * 16 + l16
            blocks = _w13_blocks(bx, I, row_bytes)
            sc_base = [(expert * (2 * NT) + bx) * sc_group, (expert * (2 * NT) + NT + bx) * sc_group]

            def load_w(i):
                """Step i's four weight blocks, and at an even step the weight scale dwords of its 256-K block."""
                s = s0 + i
                w = [
                    buffer_ops.buffer_load(
                        w_rsrc, lane_w, vec_width=4, dtype=T.i32, cache_modifier=2, soffset_bytes=blocks[t] + s * 1024
                    )
                    for t in range_constexpr(4)
                ]
                sc = None
                if const_expr(i % 2 == 0):
                    sc = [
                        buffer_ops.buffer_load(
                            ws_rsrc, lane_sc, vec_width=1, dtype=T.i32, soffset_bytes=sc_base[g] + (s // 2) * 256
                        )
                        for g in range_constexpr(2)
                    ]
                return w, sc

            return load_w

        def issue_prologue(load_w, quantize):
            """The first LA steps' loads; with quantize, every token's x of the K slice (loaded behind the
            routing's loads) quantized in the gaps between them, which wait for room in the memory queues (at one
            token after step T1_X_QUANT_STEP's)."""
            pending = list(x_pre) if quantize else []
            if const_expr(t_max == 1 and quantize):
                pending = [None] * T1_X_QUANT_STEP + pending
            q = []
            for i in range_constexpr(LA):
                q.append(load_w(i))
                rocdl.sched_barrier(0)
                if const_expr(i < len(pending) and pending[i] is not None):
                    _quantize_compute(a16, e8, [pending[i]])
                    rocdl.sched_barrier(0)
            _quantize_compute(a16, e8, pending[LA:])
            return q

        def verified(spec):
            """After a barrier behind T1_VERIFY_WAVE's results: whether block `group`'s expert is spec."""
            return i32(rocdl.readfirstlane(T.i32, fx.ptr_load(r_lds + i32(0)))) == spec

        def body(by, masks, active, first, tag=None, expert=None, pre=None, quantize=True, verify=None):
            """Block by of tile bx: of expert (else the by-th active local expert), from the issued prologue pre
            (its load_w and loads) if given; with verify, its stores only if verified(verify)."""
            if const_expr(expert is None):
                expert = _block_expert(lane, active, by)
            # one token: an active block holds it alone, so its x loads need not wait for the expert
            emask = i32(1)
            if const_expr(t_max > 1):
                emask = i32(0)
                for t in range_constexpr(t_max):
                    emask = emask | (i32((masks[t] >> fx.Int64(expert)) & fx.Int64(1)) << i32(t))
            count = i32(fx.math.ctpop(emask))
            queue = [None] * SW
            stamp(10)
            if const_expr(pre is not None):
                load_w = pre[0]
                queue[:LA] = pre[1]
            elif const_expr(shared_x):
                load_w = loader(expert)
                queue[:LA] = issue_prologue(load_w, first and quantize)
                if const_expr(first and tpw > 1):
                    # the other tile's wave of this K slice quantized the other half of its rounds
                    gpu.barrier()
            else:
                load_w = loader(expert)
                # the block's rows of x first, then the weights; the x loads, being older, land first
                x_loaded = _quantize_load(lane, wave, count, emask, arg_x, K, SW, nb, rows_max, q_rounds, t_max)
                rocdl.sched_barrier(0)
                for i in range_constexpr(LA):
                    queue[i] = load_w(i)
                rocdl.sched_barrier(0)
                _quantize_compute(a16, e8, x_loaded)
            stamp(2)
            row_ok = l16 < count
            row_ok_e = [(ks + gi * ew) * 4 + lane // 16 < count for gi in range_constexpr(n_gi if kw > 1 else 0)]
            # the quantized rows are the block's rows, or with shared_x every token's (row l16 holds token a_row)
            a_row = _row_token(emask, l16, t_max) if shared_x else fx.min(l16, i32(rows_max - 1))
            a_off = (ks * rows_max + a_row) * nb + q16

            def load_a(i):
                """Step i's x operand of row l16 and its e8m0, from this wave's quantized slice (zero past the
                block's rows)."""
                off = a_off + i * 4
                a = fx.Vector(fx.ptr_load(a16 + fx.Int64(off * 4), result_type=T.vec(4, T.i32)))
                sc = fx.Int32(fx.ptr_load(e8 + fx.Int64(off)))
                zero = fx.Vector.from_elements([i32(0)] * 4, i32)
                return row_ok.select(a, zero), row_ok.select(sc, i32(0))

            def op8(v):
                v = fx.Vector(v)
                return fx.Vector.from_elements([v[k] for k in range(4)] + [i32(0)] * 4, i32).ir_value()

            acc = [fx.full(4, 0.0, fx.Float32).ir_value() for _ in range_constexpr(4)]
            a_queue = [load_a(i) for i in range_constexpr(LA)] + [None] * (SW - LA)
            scales = None
            s2w = s2_weights(expert) if const_expr(fuse_s2) else None
            for i in range_constexpr(SW):
                if const_expr(i + LA < SW):
                    queue[i + LA] = load_w(i + LA)
                    a_queue[i + LA] = load_a(i + LA)
                rocdl.sched_barrier(0)
                (w, sc), (a, asc) = queue[i], a_queue[i]
                queue[i] = a_queue[i] = None
                if const_expr(sc is not None):
                    scales = sc
                a8 = op8(a)
                kh = i % 2
                for t in range_constexpr(4):
                    acc[t] = rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                        T.vec(4, T.f32), [op8(w[t]), a8, acc[t], 4, 4, (t % 2) + 2 * kh, scales[t // 2], 0, asc]
                    )
                rocdl.sched_barrier(0)
                if const_expr(i in early_at):
                    for s in range_constexpr(len(early_at[i])):
                        s2w[0](early_at[i][s])
                    rocdl.sched_barrier(0)
            stamp(7)

            params = SituParams(f32_beta, f32_beta_rcp, f32_lbeta, f32_lbeta_rcp, -f32_limit)
            out_rsrc = buffer_ops.create_buffer_resource_from_addr(arg_out, num_records_bytes=i32_blocks * 32 * out_row)
            sc_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_out_scale, num_records_bytes=(i32_blocks * 32 + 255) // 256 * 256 * out_scale_cols
            )

            def group_scale(amax):
                rounded = (amax.bitcast(fx.Uint32) + fx.Uint32(0x400000)) & fx.Uint32(0xFF800000)
                e8m0 = fx.max(i32(rounded >> 23) - i32(2), i32(0))
                return e8m0, (e8m0 << 23).bitcast(fx.Float32)

            def store_scale(e8m0, r, mask):
                off = by * (out_scale_cols * 32) + (bx >> 3) * 256 + (bx & 3) * 64 + r * 4 + ((bx >> 2) & 1) * 2
                buffer_ops.buffer_store(fx.Int8(e8m0), sc_rsrc, off, mask=mask, offset_is_bytes=True)

            def lane_epilogue(vals):
                gs = [fx.Vector(vals[j])[c] for j in range_constexpr(2) for c in range_constexpr(4)]
                us = [fx.Vector(vals[2 + j])[c] for j in range_constexpr(2) for c in range_constexpr(4)]
                act = gate_up_act("situv2", gs, us, params)
                amax = fx.Float32(0.0)
                for v in act:
                    amax = fx.maximumf(amax, fx.math.absf(v))
                for off in (16, 32):
                    amax = fx.maximumf(amax, amax.shuffle_xor(i32(off), i32(64)))
                e8m0, scale = group_scale(amax)
                row = by * 32 + l16
                for j in range_constexpr(2):
                    packed = i32(0)
                    for k in range_constexpr(2):
                        packed = i32(
                            rocdl.cvt_scalef32_pk_fp4_f32(
                                T.i32, fx.as_ir_value(packed), act[4 * j + 2 * k].ir_value(),
                                act[4 * j + 2 * k + 1].ir_value(), scale.ir_value(), k,
                            )
                        )  # fmt: skip
                    buffer_ops.buffer_store(
                        fx.Int16(packed), out_rsrc, row * out_row + bx * 16 + j * 8 + q16 * 2,
                        mask=row_ok, offset_is_bytes=True,
                    )  # fmt: skip
                store_scale(e8m0, l16, row_ok & (q16 == i32(0)))

            def rows_epilogue():
                m = lane % 16
                for gi in range_constexpr(n_gi):
                    r = (ks + gi * ew) * 4 + lane // 16
                    r_lds_row = fx.min(r, i32(15))
                    sums = []
                    for g in range_constexpr(2):
                        s = None
                        for w in range_constexpr(kw):
                            v = fx.Vector(
                                fx.ptr_load(
                                    red + fx.Int64((((w if tpw == 1 else w_tile + w) * 2 + g) * 16 + r_lds_row) * RS
                                                   + 2 * m),
                                    result_type=T.vec(2, T.f32),
                                )
                            )
                            s = v if s is None else s + v
                        sums.append(s)
                    act = gate_up_act("situv2", [sums[0][0], sums[0][1]], [sums[1][0], sums[1][1]], params)
                    amax = fx.maximumf(fx.math.absf(act[0]), fx.math.absf(act[1]))
                    # the row's max over its 16 lanes by DPP: xor 1, xor 2, the half-row and row mirrors
                    for ctrl in (177, 78, 321, 320):
                        amax = fx.maximumf(amax, _dpp(amax.bitcast(i32), ctrl).bitcast(fx.Float32))
                    e8m0, scale = group_scale(amax)
                    code = rocdl.cvt_scalef32_pk_fp4_f32(
                        T.i32, fx.as_ir_value(i32(0)), act[0].ir_value(), act[1].ir_value(), scale.ir_value(), 0
                    )
                    if const_expr(fuse_s2):
                        # lane 4 c of the row stores code record c (the code bytes of lanes 4 c .. 4 c + 3), lane 0
                        # the e8m0 record
                        v = i32(code) & i32(0xFF)
                        word = v
                        for d in range_constexpr(1, 4):
                            word = word | (i32(v.shuffle_xor(i32(d), i32(64))) << i32(8 * d))
                        rec = (by * NT + bx) * _rec_tile(rows_max) + fx.min(r, i32(rows_max - 1)) * _REC_ROW
                        _store_record(s2_rec_rsrc(), rec + (m >> 2) * 8, word, tag,
                                      row_ok_e[gi] & ((m & i32(3)) == i32(0)))  # fmt: skip
                        _store_record(s2_rec_rsrc(), rec + 32, e8m0, tag, row_ok_e[gi] & (m == i32(0)))
                    else:
                        row = by * 32 + r
                        buffer_ops.buffer_store(
                            fx.Int8(i32(code)), out_rsrc, row * out_row + bx * 16 + m, mask=row_ok_e[gi],
                            offset_is_bytes=True,
                        )  # fmt: skip
                        store_scale(e8m0, r, row_ok_e[gi] & (m == i32(0)))

            def t1_addresses():
                """t1_epilogue's addresses, computed ahead of the reduction barrier (an empty inline asm reads
                them there): the LDS word of column lane % 32, the code and scale byte offsets, the code store
                mask."""
                c = lane % 32
                code_off = by * 32 * out_row + bx * 16 + c // 2
                scale_off = by * (out_scale_cols * 32) + (bx >> 3) * 256 + (bx & 3) * 64 + ((bx >> 2) & 1) * 2
                code_ok = (lane < i32(32)) & ((lane & i32(1)) == i32(0))
                llvm.InlineAsmOp(None, [c.ir_value(), code_off.ir_value(), scale_off.ir_value()], "", "v,v,s",
                                 has_side_effects=True)  # fmt: skip
                return c, code_off, scale_off, code_ok

            def t1_epilogue(addr, ok):
                """rows_epilogue of the one token: lane c < 32 takes column c (lanes 32-63 repeat it), the max over
                each 16-lane row by DPP and over the two rows by readlanes, the code pair with lane c ^ 1's. With
                ok, the stores only if ok."""
                c, code_off, scale_off, code_ok = addr
                sums = []
                for g in range_constexpr(2):
                    s = None
                    for w in range_constexpr(kw):
                        v = fx.Float32(fx.ptr_load(red + fx.Int64((w * 2 + g) * 16 * RS + c)))
                        s = v if s is None else s + v
                    sums.append(s)
                act = gate_up_act("situv2", [sums[0]], [sums[1]], params)[0]
                amax = fx.math.absf(act)
                for ctrl in (177, 78, 321, 320):
                    amax = fx.maximumf(amax, _dpp(amax.bitcast(i32), ctrl).bitcast(fx.Float32))
                a_lo = i32(rocdl.readlane(T.i32, amax.bitcast(i32).ir_value(), 15)).bitcast(fx.Float32)
                a_hi = i32(rocdl.readlane(T.i32, amax.bitcast(i32).ir_value(), 31)).bitcast(fx.Float32)
                e8m0, scale = group_scale(fx.maximumf(a_lo, a_hi))
                pair = _dpp(act.bitcast(i32), 177).bitcast(fx.Float32)
                code = rocdl.cvt_scalef32_pk_fp4_f32(
                    T.i32, fx.as_ir_value(i32(0)), act.ir_value(), pair.ir_value(), scale.ir_value(), 0
                )
                scale_ok = lane == i32(0)
                if const_expr(ok is not None):
                    code_ok = code_ok & ok
                    scale_ok = scale_ok & ok
                buffer_ops.buffer_store(fx.Int8(i32(code)), out_rsrc, code_off, mask=code_ok, offset_is_bytes=True)
                buffer_ops.buffer_store(fx.Int8(e8m0), sc_rsrc, scale_off, mask=scale_ok, offset_is_bytes=True)

            if const_expr(kw == 1):
                lane_epilogue(acc)
            else:
                for t in range_constexpr(4):
                    fx.ptr_store(
                        fx.Vector(acc[t]),
                        red + fx.Int64(((wave * 2 + t // 2) * 16 + l16) * RS + 16 * (t % 2) + 4 * q16),
                    )
                addr = t1_addresses() if t1_epi else None
                gpu.barrier()
                ok = verified(verify) if verify is not None else None

                @flyc.jit
                def rows_dispatch():
                    if ks < i32(ew):
                        if const_expr(t1_epi):
                            # the check only masks the stores, so that its LDS read hides behind the math
                            t1_epilogue(addr, ok)
                        else:
                            rows_epilogue()

                rows_dispatch()
            if const_expr(FRONT_DEBUG):
                rocdl.s_waitcnt(vmcnt=0)
            stamp(8)
            if const_expr(fuse_s2):
                s2_part(by, emask, count, tag, s2w)

        @flyc.jit
        def run_block(m, masks, active, nact, tag):
            by = group + i32(m * block_groups)
            if by < nact:
                if const_expr(m > 0):
                    # the previous block's LDS reads are done
                    gpu.barrier()
                body(by, masks, active, m == 0, tag)

        S2_KB = I // 2
        S2_KC = I // 256
        S2_STEPS = I // 128
        NREC = NT * rows_max * 3  # 16-byte record chunks of a block: (tile, row, k)
        s2_code = fx.recast_iter(fx.Int32, lds.buf.ptr)
        s2_sc = s2_code + fx.Int64((NT * rows_max + 1) * 4)

        def s2_rec_rsrc():
            return buffer_ops.create_buffer_resource_from_addr(arg_recs, num_records_bytes=slots * NT * _rec_tile(rows_max))

        def s2_chunks():
            out = []
            for i in range_constexpr((NREC + nthreads - 1) // nthreads):
                j = tx + i32(nthreads * i)
                t = j // i32(rows_max * 3)
                rem = j - t * i32(rows_max * 3)
                r = rem // i32(3)
                out.append((j < i32(NREC), t, r, rem - r * i32(3)))
            return out

        def s2_load(by, count, wrec_rsrc):
            rec_rsrc = s2_rec_rsrc()
            words = []
            for ok, t, r, k in s2_chunks():
                off = (by * NT + t) * _rec_tile(rows_max) + r * _REC_ROW + k * 16
                v = fx.Vector(buffer_ops.buffer_load(rec_rsrc, off >> i32(2), vec_width=4, dtype=fx.Int32,
                                                     mask=ok & (r < count), cache_modifier=17))  # fmt: skip
                words += [v[e] for e in range_constexpr(4)]
            v = fx.Vector(buffer_ops.buffer_load(wrec_rsrc, (by * 16 + l16) * 2, vec_width=2, dtype=fx.Int32,
                                                 mask=l16 < count, cache_modifier=17))  # fmt: skip
            words += [v[0], v[1]]
            return fx.Vector.from_elements(words, i32)

        def s2_stale(words, count, tag):
            bad = fx.Boolean(False)
            for i, (ok, t, r, k) in enumerate(s2_chunks()):
                old = (i32(words[4 * i + 1]) != tag) | ((k < i32(2)) & (i32(words[4 * i + 3]) != tag))
                bad = bad | (ok & (r < count) & old)
            n = len(s2_chunks()) * 4
            bad = bad | ((l16 < count) & (i32(words[n + 1]) != tag))
            return fx.Int64(rocdl.ballot(T.i64, bad)) != fx.Int64(0)

        col0 = (tile % NTG) * (waves * 32) + wave * 32

        def s2_weights(expert):
            """This wave's down weights of out columns [col0, + 32) of an expert: issue(s) loads K step s (both 16-column
            halves) into bq[s] and, at an even step, its 256-K chunk's scale dword into bsc[s // 2]."""
            b_rsrc = buffer_ops.create_buffer_resource_from_addr(arg_w2, num_records_bytes=experts * K * S2_KB)
            bs_rsrc = buffer_ops.create_buffer_resource_from_addr(arg_w2s, num_records_bytes=experts * K * S2_KC * 8)
            n_row = expert * K + col0
            bq = [None] * S2_STEPS
            bsc = [None] * S2_KC

            def issue(s):
                bq[s] = [buffer_ops.buffer_load(b_rsrc, q16 * 64 + l16 * 4, vec_width=4, dtype=fx.Int32, cache_modifier=2,
                                                soffset_bytes=(n_row + ni * 16) * S2_KB + s * 1024)
                         for ni in range_constexpr(2)]  # fmt: skip
                if const_expr(s % 2 == 0):
                    bsc[s // 2] = buffer_ops.buffer_load(bs_rsrc, lane, vec_width=1, dtype=fx.Int32,
                                                         soffset_bytes=((n_row // 32) * S2_KC + s // 2) * 256)

            return issue, bq, bsc

        def s2_part(by, emask, count, tag, s2w):
            # the block's stage 2 for out columns [col0, + 32) of this wave: its down weights over all K (those not
            # issued in the K loop's tail), the block's intermediate from its records through LDS, the routing
            # weights from their records. The rows epilogue is done with the reduction area and this workgroup's
            # records are issued before the other down weights go out.
            gpu.barrier()
            stamp(11)
            issue, bq, bsc = s2w
            wrec_rsrc = buffer_ops.create_buffer_resource_from_addr(arg_wrecs, num_records_bytes=slots * 16 * 8)
            words = None
            for s in range_constexpr(S2F_EARLY, S2_STEPS):
                if const_expr(s == min(S2F_EARLY + S2F_POLL_AT, S2_STEPS - 1)):
                    rocdl.sched_barrier(0)
                    words = s2_load(by, count, wrec_rsrc)
                    rocdl.sched_barrier(0)
                issue(s)
            rocdl.sched_barrier(0)

            @flyc.jit
            def probe():
                # lane l reads tiles l and l + 64's row 0 e8m0 records until all are this call's
                rec_rsrc = s2_rec_rsrc()
                offs = [(by * NT + lane + i32(64 * h)) * _rec_tile(rows_max) + 32 for h in range_constexpr(2)]
                masks_p = [lane + i32(64 * h) < i32(NT) for h in range_constexpr(2)]

                def read():
                    return [fx.Vector(buffer_ops.buffer_load(rec_rsrc, offs[h] >> i32(2), vec_width=2,
                                                             dtype=fx.Int32, mask=masks_p[h],
                                                             cache_modifier=17)) for h in range_constexpr(2)]  # fmt: skip

                def stale(vs):
                    bad = fx.Boolean(False)
                    for h in range_constexpr(2):
                        bad = bad | (masks_p[h] & (i32(vs[h][1]) != tag))
                    return fx.Int64(rocdl.ballot(T.i64, bad)) != fx.Int64(0)

                vs = read()
                v0 = vs[0]
                v1 = vs[1]
                while stale([v0, v1]):
                    rocdl.s_sleep(S2F_SLEEP)
                    vs = read()
                    v0 = vs[0]
                    v1 = vs[1]

            @flyc.jit
            def poll():
                words = s2_load(by, count, wrec_rsrc)
                if s2_stale(words, count, tag):
                    probe()
                    words = s2_load(by, count, wrec_rsrc)
                    while s2_stale(words, count, tag):
                        rocdl.s_sleep(S2F_SLEEP)
                        words = s2_load(by, count, wrec_rsrc)
                return words

            def stage(words):
                # the codes and e8m0 of this wave's record chunks into LDS; a chunk past the rows writes the dummy slot
                dummy = i32(NT * rows_max)
                for i, (ok, t, r, k) in enumerate(s2_chunks()):
                    live = ok & (r < count)
                    slot = live.select(t * i32(rows_max) + r, dummy)
                    code_at = slot * i32(4) + (k & i32(1)) * i32(2)
                    is_sc = k == i32(2)
                    fx.ptr_store(fx.Vector.from_elements([i32(words[4 * i]), i32(words[4 * i + 2])], i32),
                                 s2_code + fx.Int64(is_sc.select(dummy * i32(4), code_at)))  # fmt: skip
                    fx.ptr_store(i32(words[4 * i]), s2_sc + fx.Int64(is_sc.select(slot, dummy)))

            @flyc.jit
            def settle(words, stale_any):
                # some wave's first read saw a record of an earlier call: every wave polls until all of its records
                # are this call's, stages them again, and meets the others
                if stale_any:
                    words = poll()
                    stage(words)
                    gpu.barrier()
                return words

            # the first read's records into LDS while the down weights stream in, and whether every wave's were all
            # this call's (a workgroup-uniform choice: settle has a barrier)
            words = fx.Vector(words)
            stage(words)
            flags = s2_code + fx.Int64(S2_FLAGS // 4)
            fx.ptr_store(s2_stale(words, count, tag).select(i32(1), i32(0)), flags + fx.Int64(wave))
            gpu.barrier()
            fl = fx.Vector(fx.ptr_load(flags, result_type=T.vec(4, T.i32)))
            stale_any = i32(rocdl.readfirstlane(T.i32, (fl[0] | fl[1] | fl[2] | fl[3]).ir_value())) != i32(0)
            words = fx.Vector(settle(words, stale_any))
            stamp(12)
            wgt = i32(words[len(s2_chunks()) * 4]).bitcast(fx.Float32)
            row_ok = l16 < count
            r_lds_row = fx.min(l16, i32(rows_max - 1))

            def load_a(s):
                # step s's operand of row l16 and its e8m0; a row past the block's count only feeds an output row
                # that the atomics skip
                tl = i32(4 * s) + q16
                a = fx.Vector(fx.ptr_load(s2_code + fx.Int64((tl * i32(rows_max) + r_lds_row) * i32(4)),
                                          result_type=T.vec(4, T.i32)))  # fmt: skip
                return a, i32(fx.ptr_load(s2_sc + fx.Int64(tl * i32(rows_max) + r_lds_row)))

            # the MFMAs of each step follow its down weights' arrival
            acc2 = [Vec.filled(4, 0.0, Float32) for _ in range_constexpr(2)]
            a_queue = [load_a(s) for s in range_constexpr(S2F_A_LA)] + [None] * (S2_STEPS - S2F_A_LA)
            for s in range_constexpr(S2_STEPS):
                if const_expr(s + S2F_A_LA < S2_STEPS):
                    a_queue[s + S2F_A_LA] = load_a(s + S2F_A_LA)
                rocdl.sched_barrier(0)
                a, sa = a_queue[s]
                a_queue[s] = None
                for ni in range_constexpr(2):
                    acc2[ni] = rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                        T.vec(4, T.f32), [bq[s][ni], a.ir_value(), acc2[ni], 4, 4, 2 * (s % 2) + ni,
                                          i32(bsc[s // 2]), 0, sa])  # fmt: skip
                rocdl.sched_barrier(0)
            stamp(13)
            token = _row_token(emask, r_lds_row, t_max)
            y_rsrc = buffer_ops.create_buffer_resource_from_addr(arg_y, num_records_bytes=i32_tokens * (K * 2))
            for ni in range_constexpr(2):
                v = fx.Vector(acc2[ni])
                off = (token * K + col0 + ni * 16 + q16 * 4) * 2
                for h in range_constexpr(2):
                    pk = Vec.from_elements([v[2 * h] * wgt, v[2 * h + 1] * wgt], Float32).to(BFloat16)
                    rocdl.raw_ptr_buffer_atomic_fadd(pk, y_rsrc, row_ok.select(off + 4 * h, i32(0x7FFFFFF0)),
                                                     i32(0))  # fmt: skip
            if const_expr(FRONT_DEBUG):
                rocdl.s_waitcnt(vmcnt=0)
            stamp(9)

        @flyc.jit
        def run_ordered_next(m, e, nact):
            by = group + i32(m * block_groups)
            if by < nact:
                # the previous block's LDS reads are done
                gpu.barrier()
                body(by, None, None, False, expert=e)

        @flyc.jit
        def verify_wave(keys, top, ids, lg, bias):
            """Wave T1_VERIFY_WAVE finishes the top-8 from the state after T1_SPEC_ROUNDS rounds and leaves the
            experts of the workgroup's blocks (_ordered_experts) and their number in r_lds[0..2]."""
            if wave == i32(T1_VERIFY_WAVE):
                ids_all = list(ids)
                kk = list(keys)
                tt = top
                for r in range_constexpr(T1_SPEC_ROUNDS, TOPK):
                    ids_all.append(i32(511) - (tt & i32(511)))
                    kk = _pop(kk, tt)
                    if const_expr(r < TOPK - 1):
                        tt = _wave_umax(kk[0])
                # as _fast_top8's
                slow = fx.Int64(rocdl.ballot(T.i64, (fx.Uint32(tt) >> fx.Uint32(9))
                                             < (fx.Uint32(kk[0]) >> fx.Uint32(9)) + fx.Uint32(3))) != fx.Int64(0)  # fmt: skip
                e0, e1, nact = _ordered_experts(lane, ids_all, slow, lg, bias, i32_start, experts, group,
                                                group + i32(block_groups))  # fmt: skip
                if lane == i32(0):
                    fx.ptr_store(e0, r_lds + i32(0))
                    fx.ptr_store(e1, r_lds + i32(1))
                    fx.ptr_store(nact, r_lds + i32(2))

        @flyc.jit
        def run_ordered(spec, pre):
            """Block `group` from the speculative prologue pre when there is one (spec >= 0), its stores only if
            the verifying wave confirms spec; else, or unconfirmed, from its own prologue; then the block of the
            second round."""
            if spec >= i32(0):
                body(group, None, None, True, expert=spec, pre=pre, verify=spec)
            else:
                gpu.barrier()
                rocdl.s_waitcnt(vmcnt=0)
            e0 = i32(rocdl.readfirstlane(T.i32, fx.ptr_load(r_lds + i32(0))))
            e1 = i32(rocdl.readfirstlane(T.i32, fx.ptr_load(r_lds + i32(1))))
            nact = i32(rocdl.readfirstlane(T.i32, fx.ptr_load(r_lds + i32(2))))
            if (e0 >= i32(0)) & (e0 != spec):
                # the previous block's LDS reads are done
                gpu.barrier()
                body(group, None, None, True, expert=e0, quantize=False)
            for m in range_constexpr(1, persist):
                run_ordered_next(m, e1, nact)

        def tile_ordered():
            """One token, blocks in the order of its routes (_route_layout_ordered): after T1_SPEC_ROUNDS rounds of
            the top-8 the workgroup issues its prologue for its block's expert if the rounds popped it (else out of
            range loads, no memory access), and quantizes its K slice of x; T1_VERIFY_WAVE then finishes the rounds.
            The speculative expert is wrong only when the exact order replaces the fast one (8th and 9th keys
            within 3 units); its block then runs again from its own prologue."""
            bias, logits = route_pre
            lg = logits[0]
            keys = _fast_keys(lg, bias, lane)
            top = _wave_umax(keys[0])
            ids = []
            spec = i32(-1)
            cnt = i32(0)
            for r in range_constexpr(T1_SPEC_ROUNDS):
                e = i32(511) - (top & i32(511))
                ids.append(e)
                local = e - i32_start
                is_local = fx.Uint32(local) < fx.Uint32(experts)
                spec = (is_local & (cnt == group)).select(local, spec)
                cnt = cnt + is_local.select(i32(1), i32(0))
                keys = _pop(keys, top)
                top = _wave_umax(keys[0])
            stamp(1)
            if const_expr(FRONT_DEBUG):
                _stamp_at(dbg, tx, 0, t_start)
            load_w = loader(fx.max(spec, i32(0)), spec >= i32(0))
            queue = issue_prologue(load_w, True)
            verify_wave(keys, top, ids, lg, bias)
            run_ordered(spec, (load_w, queue))

        @flyc.jit
        def dispatch():
            if wg == i32(0):
                nact = _route_all(r_lds, tx, nthreads, t_max, i32_tokens, i32_start, arg_partials, arg_bias, groups,
                                  num_experts, experts, dbg, ordered=ordered)  # fmt: skip
                stamp(1)
                if const_expr(FRONT_DEBUG):
                    _stamp_at(dbg, tx, 0, t_start)
                if const_expr(fuse_s2):
                    tag = _call_tag(arg_calls, wg)
                    _front_fused(r_lds, tx, nthreads, t_max, i32_tokens, i32_start, arg_partials, arg_gscale,
                                 f32_route_scale, groups, num_experts, experts, K, arg_y, arg_wrecs, slots, tag)  # fmt: skip
                    stamp(12)
                    _call_done(arg_calls, wg, tx, tag)
                else:
                    _front_outputs(r_lds, tx, nthreads, t_max, i32_tokens, i32_start, nact, arg_partials, arg_gscale,
                                   f32_route_scale, groups, num_experts, experts, K, arg_sorted_ids, arg_sorted_w,
                                   arg_sorted_e, arg_nvalid, arg_y)  # fmt: skip
            elif const_expr(ordered):
                tile_ordered()
            else:
                loads = route_pre if shared_x else _route_loads(tx, nthreads, t_max, i32_tokens, arg_partials,
                                                                arg_bias, groups, num_experts)  # fmt: skip
                masks = _route_tile(r_lds, tx, nthreads, t_max, i32_tokens, i32_start, loads, dbg, experts)
                stamp(1)
                if const_expr(FRONT_DEBUG):
                    _stamp_at(dbg, tx, 0, t_start)
                active = masks[0]
                for t in range_constexpr(1, t_max):
                    active = active | masks[t]
                nact = i32(fx.math.ctpop(active))
                tag = _call_tag(arg_calls, wg) if const_expr(fuse_s2) else None
                if const_expr(FRONT_DEBUG):
                    _stamp_at(dbg, tx, 14, fx.Int64(_hw_reg("hwreg(HW_REG_HW_ID)")))
                    _stamp_at(dbg, tx, 15, fx.Int64(_hw_reg("hwreg(HW_REG_XCC_ID, 0, 4)")))
                for m in range_constexpr(persist):
                    run_block(m, masks, active, nact, tag)
                if const_expr(fuse_s2):
                    _call_done(arg_calls, wg, tx, tag)

        dispatch()
        stamp(3)

    @flyc.jit
    def launch(
        arg_out: fx.Int64,
        arg_out_scale: fx.Int64,
        arg_x: fx.Int64,
        arg_w: fx.Int64,
        arg_ws: fx.Int64,
        arg_partials: fx.Int64,
        arg_bias: fx.Int64,
        arg_gscale: fx.Int64,
        arg_sorted_ids: fx.Int64,
        arg_sorted_w: fx.Int64,
        arg_sorted_e: fx.Int64,
        arg_nvalid: fx.Int64,
        arg_y: fx.Int64,
        arg_dbg: fx.Int64,
        i32_tokens: fx.Int32,
        i32_blocks: fx.Int32,
        i32_start: fx.Int32,
        f32_route_scale: fx.Float32,
        f32_beta: fx.Float32,
        f32_beta_rcp: fx.Float32,
        f32_lbeta: fx.Float32,
        f32_lbeta_rcp: fx.Float32,
        f32_limit: fx.Float32,
        arg_w2: fx.Int64,
        arg_w2s: fx.Int64,
        arg_calls: fx.Int64,
        arg_recs: fx.Int64,
        arg_wrecs: fx.Int64,
        stream: fx.Stream,
    ):
        kernel(
            arg_partials, arg_bias, i32_tokens, i32_start, arg_dbg, arg_x, arg_out, arg_out_scale, arg_w, arg_ws,
            arg_gscale, arg_sorted_ids, arg_sorted_w, arg_sorted_e, arg_nvalid, arg_y, i32_blocks, f32_route_scale,
            f32_beta, f32_beta_rcp, f32_lbeta, f32_lbeta_rcp, f32_limit, arg_w2, arg_w2s, arg_calls, arg_recs,
            arg_wrecs,
        ).launch(grid=(block_groups * NTG + 1, 1, 1), block=(nthreads, 1, 1), stream=stream)  # fmt: skip

    # the routing's pointers and scalars arrive in SGPRs with the wave instead of through a kernarg load
    preload = KERNARG_PRELOAD + 1 if shared_x else KERNARG_PRELOAD
    launch.compile_hints["llvm_options"] = {"amdgpu-kernarg-preload-count": preload}
    return launch


def _row_token(emask, row, t_max):
    """The token of block row `row`: the row-th set bit of the block's token mask (tokens ascending)."""
    tok = fx.Int32(0)
    for t in range_constexpr(t_max - 1):
        below = fx.Int32(fx.math.ctpop(emask & fx.Int32((2 << t) - 1)))
        tok = tok + (below <= row).select(fx.Int32(1), fx.Int32(0))
    return tok


def _quantize_load(lane, wave, count, emask, a_x, K, SW, nb, rows_max, q_rounds, t_max):
    """The x loads of this wave's K slice [wave * SW * 128, + SW * 128) of the block's count rows (tokens emask):
    lane j of round r takes 32-element block (r * 64 + j) % nb of row (r * 64 + j) // nb. A round past the rows loads
    nothing."""
    total = count * fx.Int32(nb)
    loaded = []
    for rr in range_constexpr(q_rounds):
        it = fx.Int32(rr * 64) + lane
        ok = it < total
        it = ok.select(it, fx.Int32(0))
        row = it // fx.Int32(nb)
        blk = it - row * fx.Int32(nb)
        tok = _row_token(emask, row, t_max)
        src = fx.Int64(a_x) + (fx.Int64(tok) * fx.Int64(K) + fx.Int64(wave * fx.Int32(SW * 128) + blk * fx.Int32(32))) * 2
        # an active block has a row, so round 0 always runs
        live = None if rr == 0 else fx.Int32(rr * 64) < total
        vecs = _x_block_load(src) if rr == 0 else _x_block_load_if(live, src)
        loaded.append((live, ok, (wave * fx.Int32(rows_max) + row) * fx.Int32(nb) + blk, vecs))
    return loaded


def _x_tokens_load(lane, ks, part, i32_tokens, a_x, K, SW, nb, t_max, parts):
    """_quantize_load's entries for every token's row (row = token) of K slice ks, rounds part, part + parts, ...
    (the slice's other waves take the others). Every round loads (lanes past the rows at token 0's first block,
    stored nowhere): a round behind a branch would make the routing's waits on its own older loads count these."""
    total = i32_tokens * fx.Int32(nb)
    loaded = []
    for rr in range_constexpr((t_max * nb + 64 * parts - 1) // (64 * parts)):
        it = (fx.Int32(parts * rr) + part) * fx.Int32(64) + lane
        ok = it < total
        it = ok.select(it, fx.Int32(0))
        tok = it // fx.Int32(nb)
        blk = it - tok * fx.Int32(nb)
        src = fx.Int64(a_x) + (fx.Int64(tok) * fx.Int64(K) + fx.Int64(ks * fx.Int32(SW * 128) + blk * fx.Int32(32))) * 2
        loaded.append((None, ok, (ks * fx.Int32(t_max) + tok) * fx.Int32(nb) + blk, _x_block_load(src)))
    return loaded


def _x_block_load(src):
    return [fx.Vector(fx.generic_load(_gptr(src + fx.Int64(v * 16), fx.Int32, 16), dtype=fx.Int32, count=4))
            for v in range_constexpr(4)]  # fmt: skip


@flyc.jit
def _x_block_load_if(live, src):
    """_x_block_load when the round has a row; undefined otherwise (a round without one is never computed)."""
    v0 = fx.Vector(llvm.mlir_undef(T.vec(4, T.i32)))
    v1 = v0
    v2 = v0
    v3 = v0
    if live:
        vs = _x_block_load(src)
        v0 = vs[0]
        v1 = vs[1]
        v2 = vs[2]
        v3 = vs[3]
    return [v0, v1, v2, v3]


def _quantize_compute(a16, e8, loaded):
    """The MXFP4 of the loaded blocks: codes into a16 (16 bytes per block), e8m0 into e8 (a dword per block), at
    (wave * rows_max + row) * nb + block."""
    for live, ok, slot, vecs in loaded:
        if live is None:
            _quantize_block(ok, a16, e8, slot, vecs)
        else:
            _quantize_block_if(live, ok, a16, e8, slot, vecs)


def _quantize_block(ok, a16, e8, slot, vecs):
    """AITER's RoundUp e8m0 and the hardware round-to-nearest-even e2m1 of one 32-element block."""
    vals = []
    for vec in vecs:
        for k in range_constexpr(4):
            w = fx.Int32(fx.Vector(vec)[k])
            vals.append((w << fx.Int32(16)).bitcast(fx.Float32))
            vals.append((w & fx.Int32(-65536)).bitcast(fx.Float32))
    amax = fx.math.absf(vals[0])
    for v in vals[1:]:
        amax = fx.maximumf(amax, fx.math.absf(v))
    e = _e8m0_fx(amax)
    scale = (e << fx.Int32(23)).bitcast(fx.Float32)
    codes = []
    for d in range_constexpr(4):
        word = fx.Int32(0)
        for b in range_constexpr(4):
            word = fx.Int32(rocdl.cvt_scalef32_pk_fp4_f32(T.i32, word.ir_value(), vals[8 * d + 2 * b].ir_value(),
                                                          vals[8 * d + 2 * b + 1].ir_value(), scale.ir_value(), b))  # fmt: skip
        codes.append(word)
    _store_block(ok, a16, e8, slot, codes, e)


@flyc.jit
def _quantize_block_if(live, ok, a16, e8, slot, vecs):
    if live:
        _quantize_block(ok, a16, e8, slot, vecs)


@flyc.jit
def _store_block(ok, a16, e8, slot, codes, e):
    if ok:
        fx.ptr_store(fx.Vector.from_elements(codes, fx.Int32), a16 + fx.Int64(slot * fx.Int32(4)))
        fx.ptr_store(e, e8 + fx.Int64(slot))


@functools.cache
def _front_s1_launcher(kw, la, tpw, t_max, groups, num_experts, model_dim, inter_dim, experts, fuse_s2):
    return compile_front_s1(model_dim=model_dim, inter_dim=inter_dim, experts=experts, kw=kw, la=la, t_max=t_max,
                            groups=groups, num_experts=num_experts, tpw=tpw, fuse_s2=fuse_s2)  # fmt: skip


def _front_s1(config1, partials, bias, global_scale, route_scale, x, out, start, w13, w13_scale, w2, w2_scale):
    """The front and stage 1 in one launch: AITER's sorted layout for stage 2, the zeroed output, and the MXFP4
    intermediate with its scales."""
    kw, la, tpw = (*config1, 1)[:3]
    groups, t, e = partials.shape
    num_local, h = w13.shape[0], x.shape[1]
    inter_dim = w13.shape[1] // 2
    assert 1 <= t <= MAX_TOKENS and num_local <= 64 and e % 64 == 0 and e // 64 == 6
    dev = x.device
    padded = t * TOPK + e * BLOCK_M - TOPK
    padded = (padded + BLOCK_M - 1) // BLOCK_M * BLOCK_M
    sorted_ids = torch.empty(padded, dtype=torch.int32, device=dev)
    sorted_w = torch.empty(padded, dtype=torch.float32, device=dev)
    sorted_e = torch.empty(padded // BLOCK_M, dtype=torch.int32, device=dev)
    nvalid = torch.empty(2, dtype=torch.int32, device=dev)
    sorted_rows = max(sorted_ids.shape[0], sorted_e.shape[0] * BLOCK_M)
    inter = torch.empty((sorted_rows, inter_dim // 2), dtype=torch.uint8, device=dev)
    scale_rows = (sorted_rows + 255) // 256 * 256
    scale_cols = (inter_dim // 32 + 7) // 8 * 8
    inter_scale = torch.empty((scale_rows, scale_cols), dtype=torch.uint8, device=dev)
    # one block per active expert
    blocks = min(t * TOPK, num_local)
    fused = _fuse_s2(_bucket(t), num_local, inter_dim, dev)
    if _bucket(t) in WIDE_FRONT_BUCKETS:
        assert kw == 1
        launch = _front_s1_wide_launcher(la, _bucket(t), groups, e, h, inter_dim, num_local, fused)
    else:
        launch = _front_s1_launcher(kw, la, tpw, _bucket(t), groups, e, h, inter_dim, num_local, fused)
    state = (0, 0, 0)
    if fused:
        state = tuple(s.data_ptr() for s in _s2f_state(dev, _bucket(t), num_local, inter_dim))
    s2 = (w2.data_ptr(), w2_scale.data_ptr(), *state)
    run_compiled(
        launch, inter.data_ptr(), inter_scale.data_ptr(), x.data_ptr(), w13.data_ptr(), w13_scale.data_ptr(),
        partials.data_ptr(), bias.data_ptr(), global_scale.data_ptr(), sorted_ids.data_ptr(), sorted_w.data_ptr(),
        sorted_e.data_ptr(), nvalid.data_ptr(), out.data_ptr(), _front_debug_buf(dev).data_ptr() if FRONT_DEBUG else 0,
        t, blocks, int(start), float(route_scale), GATE_CAP,
        1.0 / GATE_CAP, UP_CAP, 1.0 / UP_CAP, float("inf"), *s2, _stream(dev),
    )  # fmt: skip
    return sorted_ids, sorted_w, sorted_e, nvalid, inter, inter_scale

# -----------------------------------------------------------------------------------------------------------------
# the front inside the stage 1 launch at buckets 8 and 16

# The token buckets whose fused launch runs compile_front_s1_wide: workgroups of WIDE_ROUTE_WAVES waves that route
# the tokens, of which the first WIDE_WAVES then run stage 1, each one 32-column tile over all of K (two waves per
# SIMD route faster; one per SIMD streams faster); workgroups per n tile group as FRONT_BLOCK_GROUPS.
WIDE_FRONT_BUCKETS = (8, 16)
WIDE_ROUTE_WAVES = 8
WIDE_WAVES = 4
# 14 groups of 18 workgroups and the token workgroups fill at most 256 CUs: a workgroup of eight waves takes a CU,
# and one dispatched later would wait for stage 1 to end.
WIDE_BLOCK_GROUPS = {8: 14, 16: 14}
# Rounds of the block's x loads (a 32-element block per thread) that go out before the weights; 3 cover 5 rows.
WIDE_X_ROUNDS = 3
# K steps of the A operand read ahead from LDS
WIDE_A_LA = 2
# K steps of weights issued before the quantization of the block's rows of x
WIDE_B_FIRST = 2
# 256-K blocks of weight scales a stage 1 wave loads at once: a 32-row group's blocks lie side by side in
# e8m0_shuffle's layout, and 256-B reads spread over the groups cost DRAM time beyond their bytes
WIDE_SCALE_BURST = 4
# A selection value (sigmoid + bias) computed from the hardware exp2 and reciprocal is within 1e-6 of torch's, so
# one more than this above another's is above it in torch's order.
WIDE_MARGIN = 2.0**-17
# Leading kernel arguments of compile_front_s1_wide that the hardware preloads into SGPRs.
WIDE_KERNARG_PRELOAD = 6


def _selections(logits, bias):
    """sigmoid + bias of expert 64 j + lane in entry j, from the hardware exp2 and reciprocal. A NaN is never above
    anything, as torch's order puts it last."""
    sel = []
    for j in range_constexpr(len(logits)):
        e = fx.math.exp2(logits[j] * fx.Float32(-_LOG2E), fastmath="afn")
        sel.append(fx.Float32(rocdl.rcp(T.f32, (fx.Float32(1.0) + e).ir_value())) + bias[j])
    return sel


def _count_above(sel, c):
    """How many of the wave's selection values are above c."""
    n = None
    for s in sel:
        k = fx.Int32(fx.math.ctpop(fx.Int64(rocdl.ballot(T.i64, s > c))))
        n = k if n is None else n + k
    return n


def _readlane_f32(v, lane):
    return fx.Int32(rocdl.readlane(T.i32, v.bitcast(fx.Int32), lane)).bitcast(fx.Float32)


def _dpp_all(v, ctrl):
    """_dpp of a pattern that every lane reads from, with an undefined old value so that the move folds into its
    consumer."""
    return fx.Int32(rocdl.update_dpp(T.i32, llvm.mlir_undef(T.i32), fx.Int32(v).ir_value(), ctrl, 0xF, 0xF, True))


def _wave_tau(sel):
    """The least of the maxima of the wave's eight 8-lane groups (DPP max within a group, then the min steps of
    _WAVE_MAX_DPP): at least 8 selection values reach it. NaN when a group holds only NaN."""
    m = sel[0]
    for s in sel[1:]:
        m = fx.arith.maxnumf(m, s)
    for k, (ctrl, row_mask) in enumerate(_WAVE_MAX_DPP):
        o = (_dpp_all(m.bitcast(fx.Int32), ctrl) if row_mask == 0xF else _dpp(m.bitcast(fx.Int32), ctrl, row_mask))
        o = o.bitcast(fx.Float32)
        m = fx.arith.maxnumf(m, o) if k < 3 else fx.arith.minimumf(m, o)
    return _readlane_f32(m, fx.Int32(63))


def _mbcnt(bits):
    """Set bits of the 64-bit bits below this lane."""
    lo = rocdl.mbcnt_lo(T.i32, fx.Int32(bits).ir_value(), fx.Int32(0).ir_value())
    return fx.Int32(rocdl.mbcnt_hi(T.i32, fx.Int32(bits >> fx.Int64(32)).ir_value(), lo))


def _compact_near(sel, lo, area):
    """The selection values above lo packed into one value per lane (lane i the i-th, -inf past them) through
    area (65 LDS words, the last a sink), and how many there are (above 64 they do not fit)."""
    n = fx.Int32(0)
    for s in sel:
        above = s > lo
        bits = fx.Int64(rocdl.ballot(T.i64, above))
        dst = fx.min(above.select(n + _mbcnt(bits), fx.Int32(64)), fx.Int32(64))
        fx.ptr_store(s.bitcast(fx.Int32), area + fx.Int64(dst))
        n = n + fx.Int32(fx.math.ctpop(bits))
    # the other lanes of the wave read these words next
    rocdl.s_waitcnt(lgkmcnt=0)
    return n


@flyc.jit
def _local_picks(ts, i32_tokens, sels, lvs, is_local, lane, near_lds):
    """Bit t of the result is set when token t = ts[u] picks this lane's local expert, whose selection value is
    lvs[u]; slow[u] is 1 when the fast values cannot decide for token ts[u]. Only local experts within WIDE_MARGIN
    of the token's _wave_tau can be picked (8 values lie above the others); each such candidate is picked when at
    most 8 values come within WIDE_MARGIN of its own (its own included), and is not when 8 lie WIDE_MARGIN above
    it. Those counts see only values above tau - 2 WIDE_MARGIN, which go to one value per lane first (near_lds:
    65 words per token)."""
    i32 = fx.Int32
    margin = fx.Float32(WIDE_MARGIN)
    pm = i32(0)
    slow = [i32(0) for _ in range(len(ts))]
    # every token's candidates before the first loop, so that the tokens' selection values are computed together
    all_cands, nears = [], []
    for u in range_constexpr(len(ts)):
        tau = _wave_tau(sels[u])
        live = ts[u] < i32_tokens
        c = fx.Int64(rocdl.ballot(T.i64, is_local & (lvs[u] >= tau - margin)))
        area = near_lds + fx.Int64(u * 65)
        n = _compact_near(sels[u], tau - margin - margin, area)
        near = fx.Int32(fx.ptr_load(area + fx.Int64(lane))).bitcast(fx.Float32)
        nears.append((lane < n).select(near, fx.Float32(float("-inf"))))
        # a group of NaN or -inf only, or more values above tau than fit: the exact path decides
        fast = (tau > fx.Float32(float("-inf"))) & (n <= i32(64))
        slow[u] = (live & ~fast).select(i32(1), slow[u])
        all_cands.append((live & fast).select(c, fx.Int64(0)))
    for u in range_constexpr(len(ts)):
        cands = all_cands[u]
        picked = fx.Int64(0)
        while cands != fx.Int64(0):
            c = i32(fx.math.cttz(cands))
            cands = cands & (cands - fx.Int64(1))
            v = _readlane_f32(lvs[u], c)
            maybe = _count_above([nears[u]], v - margin)
            sure = _count_above([nears[u]], v + margin)
            picked = (maybe <= i32(TOPK)).select(picked | (fx.Int64(1) << fx.Int64(c)), picked)
            slow[u] = ((maybe > i32(TOPK)) & (sure < i32(TOPK))).select(i32(1), slow[u])
        pm = (((picked >> fx.Int64(lane)) & fx.Int64(1)) != fx.Int64(0)).select(pm | (i32(1) << ts[u]), pm)
    return pm, slow


@flyc.jit
def _local_picks_exact(pm, slow, ts, my_expert, is_local, lane, logits, bias):
    """pm with the exact local picks of each token the fast values could not decide."""
    for u in range_constexpr(len(ts)):
        if slow[u] != fx.Int32(0):
            ids = _exact_ids(lane, logits[u], bias)
            hit = ids[0] == my_expert
            for s in range_constexpr(1, TOPK):
                hit = hit | (ids[s] == my_expert)
            pm = (is_local & hit).select(pm | (fx.Int32(1) << ts[u]), pm)
    return pm


def _route_bias(lane, a_bias, num_experts):
    return [
        fx.Float32(fx.generic_load(_gptr(fx.Int64(a_bias) + fx.Int64(lane + fx.Int32(64 * j)) * fx.Int64(4),
                                         fx.Float32), dtype=fx.Float32))
        for j in range_constexpr(num_experts // 64)
    ]  # fmt: skip


def _route_local(pm_lds, near_lds, lane, wave, waves, t_max, i32_tokens, i32_start, a_partials, a_bias, groups,
                 num_experts, num_local, before_barrier=None):  # fmt: skip
    """Every token's local picks (wave w takes tokens w, w + waves, ...): lane i returns the token mask of local
    expert i (0 from num_local on), with the 64-bit ballot of the active ones. Lane l holds expert 64 j + l of each
    j, so its local expert (if any) is the one with i = (l - start) mod 64 < num_local. near_lds: 65 words per
    token of each wave. before_barrier() runs before the workgroup barrier that publishes the per-wave masks."""
    bias = _route_bias(lane, a_bias, num_experts)
    ts = [fx.Int32(p * waves) + wave for p in range(t_max // waves)]
    logits = [_route_load(lane, t, i32_tokens, a_partials, groups, num_experts) for t in ts]
    i_loc = (lane - i32_start) & fx.Int32(63)
    is_local = i_loc < fx.Int32(num_local)
    my_expert = i32_start + i_loc
    slot = my_expert >> fx.Int32(6)
    sels = [_selections(lg, bias) for lg in logits]
    lvs = []
    for sel in sels:
        lv = sel[0]
        for j in range(1, len(sel)):
            lv = (slot == fx.Int32(j)).select(sel[j], lv)
        lvs.append(lv)
    pm, slow = _local_picks(ts, i32_tokens, sels, lvs, is_local, lane,
                            near_lds + fx.Int64(wave * fx.Int32(len(ts) * 65)))  # fmt: skip
    pm = _local_picks_exact(pm, slow, ts, my_expert, is_local, lane, logits, bias)
    fx.ptr_store(pm, pm_lds + (wave * fx.Int32(64) + i_loc))
    if before_barrier is not None:
        before_barrier()
    gpu.barrier()
    mask = None
    for w in range_constexpr(waves):
        v = fx.Int32(fx.ptr_load(pm_lds + (fx.Int32(w * 64) + lane)))
        mask = v if mask is None else mask | v
    return mask, fx.Int64(rocdl.ballot(T.i64, mask != fx.Int32(0)))


def _nth_set_bit(bits, r):
    """The position of set bit r (counting from 0) of bits < 2^16, per lane."""
    pos = fx.Int32(0)
    for width in (8, 4, 2, 1):
        c = fx.Int32(fx.math.ctpop((bits >> pos) & fx.Int32((1 << width) - 1)))
        up = r >= c
        pos = up.select(pos + fx.Int32(width), pos)
        r = up.select(r - c, r)
    return pos


def _x_round(x_rsrc, emask, count, k, model_dim, nb, rs):
    """32-element block k % nb of the block's row k // nb (zero past its count rows, without traffic) as one entry
    of _quantize_compute's list: always computed, at slot row * rs + block of the quantized rows."""
    ok = k < count * fx.Int32(nb)
    row = k // fx.Int32(nb)
    blk = k - row * fx.Int32(nb)
    tok = _nth_set_bit(emask, fx.min(row, fx.Int32(15)))
    off = ok.select(tok * fx.Int32(model_dim // 2) + blk * fx.Int32(16), fx.Int32(0x1FFFFFFF))
    vecs = [buffer_ops.buffer_load(x_rsrc, off, vec_width=4, dtype=T.i32, soffset_bytes=v * 16)
            for v in range_constexpr(4)]  # fmt: skip
    return None, ok, row * fx.Int32(rs) + blk, vecs


@flyc.jit
def _quantize_rounds(x_rsrc, emask, count, tx, a16, e8, first, nthreads, model_dim, nb, rs):
    """The rounds of the block's x from round first on, each loaded and quantized in turn."""
    rounds = (count * fx.Int32(nb) + fx.Int32(nthreads - 1)) // fx.Int32(nthreads)
    for r in range(fx.Int32(first), rounds):
        k = r * fx.Int32(nthreads) + tx
        _quantize_compute(a16, e8, [_x_round(x_rsrc, emask, count, k, model_dim, nb, rs)])


# The buckets whose stage 2 also runs inside the fused launch (no stage 2 launch) where the device can hold all its
# workgroups at once (_fuse_s2; otherwise their S2_* stage 2 runs): once its stage 1 tiles are done, every wave of a
# stage 1 workgroup computes 32 of stage 2's out columns of each of the workgroup's active blocks over all K (at
# bucket 16 in the wide launch, at bucket 4 in compile_front_s1's). Stage 1 hands the intermediate over in records,
# the token (front) workgroups the routing weights; a stage 2 part reads its block's records until all are this
# call's.
FUSE_S2_BUCKETS = (4, 16)
# compile_front_s1's block groups with stage 2 inside: one workgroup per CU at most (grid 1 + 7 * 36)
S2F_BLOCK_GROUPS = {4: 7}
# compile_front_s1 with stage 2 inside: the down-weight K steps (of 18) a wave issues in its stage 1 K loop's last
# iterations, into the registers its draining queue frees (its CU's loads then do not drain before the others go
# out; they also go out ahead of its records); the others' steps issued before the first read of the block's records
# (which then returns while the rest stream in); the stage 2 A steps read ahead from LDS
S2F_EARLY = 6
S2F_POLL_AT = 6
S2F_A_LA = 4
# s_sleep between two reads of records that are not all this call's yet
S2F_SLEEP = 2
# compile_front_s1_wide with stage 2 inside: the 128-K steps of a stage 1 wave's own down weights that its K loop's
# last steps issue
S2F_PREFETCH_STEPS = 10
# A record is one aligned 8-byte store [data dword | 32-bit tag] (single-copy atomic: a reader sees all of it or
# none of it), written through to memory (sc0 sc1) and read past the caches (sc0 sc1). Per (block slot, 32-column
# tile, row) six: four of MXFP4 codes, one of the e8m0, one unused; per (block slot, row) one of the routing weight.
# The tag is the call number + 1, the call number each workgroup's own count of its finished calls; no record is
# ever reset, so one of an earlier call never carries the current tag (before 2^32 calls).
_REC_ROW = 48


def _rec_tile(rows):
    """Bytes of one (block slot, tile)'s records: whole 128-byte lines, so that no line has two writers."""
    return (rows * _REC_ROW + 127) // 128 * 128


def _s2f_sizes(t_max, experts, inter_dim):
    """Workgroups of the fused launch with stage 2 inside, its block slots and rows per block at bucket t_max."""
    max_blocks = min(t_max * TOPK, experts)
    if t_max in WIDE_FRONT_BUCKETS:
        block_groups = min(WIDE_BLOCK_GROUPS[t_max], max_blocks)
        persist = (max_blocks + block_groups - 1) // block_groups
        return block_groups * (inter_dim // 32 // WIDE_WAVES) + t_max // WIDE_ROUTE_WAVES, block_groups * persist, 16
    tpw = (*_bucket_kernels()[t_max][0], 1)[2]
    block_groups = min(S2F_BLOCK_GROUPS[t_max], max_blocks)
    persist = (max_blocks + block_groups - 1) // block_groups
    return block_groups * (inter_dim // 32 // tpw) + 1, block_groups * persist, min(t_max, 16)


def _fuse_s2(bucket, experts, inter_dim, device):
    """Whether bucket's stage 2 runs inside the fused launch: its workgroups wait for one another, so all of them
    (at most one per CU) must be resident at once."""
    return bucket in FUSE_S2_BUCKETS and _s2f_sizes(bucket, experts, inter_dim)[0] <= _cu_num(device)


@functools.cache
def _s2f_state(device, t_max, experts, inter_dim):
    """Each workgroup's count of its finished calls, the intermediate's records, the weight records: zero once,
    never reset."""
    workgroups, slots, rows = _s2f_sizes(t_max, experts, inter_dim)
    sizes = (workgroups * 4, slots * (inter_dim // 32) * _rec_tile(rows), slots * 16 * 8)
    return tuple(torch.zeros(n // 4, dtype=torch.int32, device=device) for n in sizes)


def _call_tag(a_calls, wg):
    """This call's tag: one more than the calls this workgroup finished (its own dword, which _call_done advances;
    no other workgroup writes it, and the last write was an earlier launch's). A scalar load, which the waits for
    the vector loads do not wait for."""
    rsrc = buffer_ops.create_buffer_resource_from_addr(fx.Int64(a_calls))
    return fx.Int32(buffer_ops.buffer_load(rsrc, wg, vec_width=1, is_scalar=True)) + fx.Int32(1)


@flyc.jit
def _call_done(a_calls, wg, tx, tag):
    """The workgroup's call is done: its dword becomes tag, once every wave has read it (they used their tag)."""
    from aiter.ops.flydsl.kernels import communication_ops_utils as comm_ops

    gpu.barrier()
    if tx == fx.Int32(0):
        comm_ops.store_i32_global_system_monotonic(fx.Int64(a_calls) + fx.Int64(wg) * fx.Int64(4), tag)


def _store_record(rsrc, off, word, tag, mask):
    buffer_ops.buffer_store(
        fx.Vector.from_elements([fx.Int32(word), fx.Int32(tag)], fx.Int32), rsrc, off, mask=mask,
        offset_is_bytes=True, cache_modifier=17,
    )  # fmt: skip


@flyc.jit
def _token_fused(ids_lds, lane, wave, waves, tx, k, mask, block_of, i32_tokens, i32_start, a_partials, a_bias,
                 a_gscale, f32_route_scale, groups, num_experts, num_local, model_dim, a_out, a_wrecs, slots, tag,
                 dbg):  # fmt: skip
    """Token workgroup k of a wide launch with stage 2 inside: wave w routes token t = k * waves + w in full, zeroes
    its output row (written through), then writes the weight record of each of its local experts' rows (the
    renormalized sigmoid weight, as _token_outputs's sorted_w): a stage 2 part that sees it adds to the zeroed row."""
    t = k * fx.Int32(waves) + wave
    if t < i32_tokens:
        bias = _route_bias(lane, a_bias, num_experts)
        logits = _route_load(lane, t, i32_tokens, a_partials, groups, num_experts)
        _route_wave(ids_lds, lane, [t], i32_tokens, [logits], bias, dbg, tx)
    gpu.barrier()
    if t < i32_tokens:
        chunks = model_dim * 2 // 16
        out_rsrc = buffer_ops.create_buffer_resource_from_addr(a_out, num_records_bytes=i32_tokens * (model_dim * 2))
        for rr in range_constexpr((chunks + 63) // 64):
            c = fx.Int32(rr * 64) + lane
            buffer_ops.buffer_store(fx.Vector.from_elements([fx.Int32(0)] * 4, fx.Int32), out_rsrc,
                                    (t * fx.Int32(chunks) + c) * fx.Int32(16), mask=c < fx.Int32(chunks),
                                    offset_is_bytes=True, cache_modifier=17)  # fmt: skip
        s = lane & fx.Int32(TOPK - 1)
        e = fx.Int32(fx.ptr_load(ids_lds + (t * fx.Int32(TOPK) + s)))
        lg = None
        for g in range_constexpr(groups):
            v = fx.Float32(fx.generic_load(
                _gptr(fx.Int64(a_partials) + (fx.Int64(fx.Int32(g) * i32_tokens + t) * fx.Int64(num_experts)
                                              + fx.Int64(e)) * fx.Int64(4), fx.Float32), dtype=fx.Float32))  # fmt: skip
            lg = v if g == 0 else lg + v
        sig = fx.Float32(1.0) / (fx.Float32(1.0) + fx.math.exp2(lg * fx.Float32(-_LOG2E)))
        total = sig
        for ctrl in (177, 78, 321):
            total = total + _dpp(total.bitcast(fx.Int32), ctrl).bitcast(fx.Float32)
        gscale = fx.Float32(fx.generic_load(_gptr(a_gscale, fx.Float32), dtype=fx.Float32))
        w = sig * ((fx.Float32(1.0) / total) * (f32_route_scale * gscale))
        local = e - i32_start
        lmask = fx.Int32(rocdl.ds_bpermute(T.i32, local << fx.Int32(2), mask))
        lblock = fx.Int32(rocdl.ds_bpermute(T.i32, local << fx.Int32(2), block_of))
        live = (lane < fx.Int32(TOPK)) & (fx.Uint32(local) < fx.Uint32(num_local))
        row = fx.Int32(fx.math.ctpop(lmask & ((fx.Int32(1) << t) - fx.Int32(1))))
        # this wave's zero stores are in memory before its weight records
        rocdl.s_waitcnt(vmcnt=0)
        w_rsrc = buffer_ops.create_buffer_resource_from_addr(a_wrecs, num_records_bytes=slots * 16 * 8)
        _store_record(w_rsrc, (lblock * fx.Int32(16) + row) * fx.Int32(8), w.bitcast(fx.Int32), tag, live)


@flyc.jit
def _token_outputs(ids_lds, lane, wave, waves, tx, k, mask, nact, block_of, i32_tokens, i32_start, a_partials,
                   a_bias, a_gscale, f32_route_scale, groups, num_experts, num_local, model_dim, a_sorted_ids,
                   a_sorted_w, a_sorted_e, a_nvalid, a_out, dbg):  # fmt: skip
    """Token workgroup k: wave w routes token t = k * waves + w in full and writes what only stage 2 reads of it
    (its sorted ids and renormalized sigmoid weights, as _front_outputs) and its zeroed output row; workgroup 0
    also the padding of every active block, sorted_expert_ids and num_valid_ids."""
    t = k * fx.Int32(waves) + wave
    if t < i32_tokens:
        bias = _route_bias(lane, a_bias, num_experts)
        logits = _route_load(lane, t, i32_tokens, a_partials, groups, num_experts)
        _route_wave(ids_lds, lane, [t], i32_tokens, [logits], bias, dbg, tx)
    gpu.barrier()
    if t < i32_tokens:
        s = lane & fx.Int32(TOPK - 1)
        e = fx.Int32(fx.ptr_load(ids_lds + (t * fx.Int32(TOPK) + s)))
        lg = None
        for g in range_constexpr(groups):
            v = fx.Float32(fx.generic_load(
                _gptr(fx.Int64(a_partials) + (fx.Int64(fx.Int32(g) * i32_tokens + t) * fx.Int64(num_experts)
                                              + fx.Int64(e)) * fx.Int64(4), fx.Float32), dtype=fx.Float32))  # fmt: skip
            lg = v if g == 0 else lg + v
        sig = fx.Float32(1.0) / (fx.Float32(1.0) + fx.math.exp2(lg * fx.Float32(-_LOG2E)))
        total = sig
        for ctrl in (177, 78, 321):
            total = total + _dpp(total.bitcast(fx.Int32), ctrl).bitcast(fx.Float32)
        gscale = fx.Float32(fx.generic_load(_gptr(a_gscale, fx.Float32), dtype=fx.Float32))
        w = sig * ((fx.Float32(1.0) / total) * (f32_route_scale * gscale))
        local = e - i32_start
        lmask = fx.Int32(rocdl.ds_bpermute(T.i32, local << fx.Int32(2), mask))
        lblock = fx.Int32(rocdl.ds_bpermute(T.i32, local << fx.Int32(2), block_of))
        if (lane < fx.Int32(TOPK)) & (fx.Uint32(local) < fx.Uint32(num_local)):
            dst = lblock * fx.Int32(BLOCK_M) + fx.Int32(fx.math.ctpop(lmask & ((fx.Int32(1) << t) - fx.Int32(1))))
            fx.ptr_store(t | (s << fx.Int32(24)), _gptr(fx.Int64(a_sorted_ids) + fx.Int64(dst) * 4))
            fx.ptr_store(w, _gptr(fx.Int64(a_sorted_w) + fx.Int64(dst) * 4, fx.Float32))
        chunks = model_dim * 2 // 16
        for rr in range_constexpr((chunks + 63) // 64):
            c = fx.Int32(rr * 64) + lane
            if c < fx.Int32(chunks):
                fx.generic_store(_gptr(fx.Int64(a_out) + (fx.Int64(t) * chunks + fx.Int64(c)) * fx.Int64(16),
                                       fx.Int32, 16),
                                 fx.Vector.from_elements([fx.Int32(0)] * 4, fx.Int32))  # fmt: skip
    if k == fx.Int32(0):
        active = mask != fx.Int32(0)
        cnt = fx.Int32(fx.math.ctpop(mask))
        pad = i32_tokens | fx.Int32(TOPK << 24)
        for r in range_constexpr(BLOCK_M // waves):
            row = wave * fx.Int32(BLOCK_M // waves) + fx.Int32(r)
            if active & (row >= cnt):
                dst = block_of * fx.Int32(BLOCK_M) + row
                fx.ptr_store(pad, _gptr(fx.Int64(a_sorted_ids) + fx.Int64(dst) * 4))
                fx.ptr_store(fx.Float32(0.0), _gptr(fx.Int64(a_sorted_w) + fx.Int64(dst) * 4, fx.Float32))
        if active & (wave == fx.Int32(0)):
            fx.ptr_store(lane, _gptr(fx.Int64(a_sorted_e) + fx.Int64(block_of) * 4))
        if tx == fx.Int32(0):
            fx.ptr_store(nact * fx.Int32(BLOCK_M), _gptr(fx.Int64(a_nvalid)))
            fx.ptr_store(i32_tokens, _gptr(fx.Int64(a_nvalid) + fx.Int64(4)))


@functools.cache
def compile_front_s1_wide(*, model_dim, inter_dim, experts, la, t_max, groups, num_experts, fuse_s2=False):
    """The front and stage 1 in one launch at buckets 8 and 16, with no wait between workgroups. The first
    t_max / WIDE_ROUTE_WAVES workgroups are token workgroups (_token_outputs); then (group, n) are stage 1
    workgroups, whose wave w < WIDE_WAVES runs the 32-column tile n * WIDE_WAVES + w of blocks group, group + G, ...
    Every workgroup finds the local experts' token masks itself (_route_local, WIDE_ROUTE_WAVES waves, two tokens
    per wave at 16), which is all a stage 1 workgroup needs to know its expert and its block's tokens before its
    weight loads; the other routing waves then end. Its stage 1 waves quantize the block's rows of x into LDS
    (AITER's RoundUp e8m0, the hardware e2m1), where each wave's MFMA lanes take their operand and scale. While the
    tokens are routed, each workgroup reads a slice of x into its XCD's L2, so that the block's x loads later do not
    queue behind the weights in HBM.

    With fuse_s2 (_fuse_s2) stage 2 runs here too (no stage 2 launch): stage 1 writes the intermediate as records
    (_REC_ROW) instead of AITER's layout, the token workgroups (_token_fused) zero out and write weight records, and
    all eight waves of a stage 1 workgroup stay: each takes 32 out columns of each of the workgroup's blocks, loads
    their down weights, reads the block's records until all are this call's, and adds its weighted columns to out.
    A CU serves its loads in order, so its memory queue is kept full from stage 1 into stage 2: the stage 1 waves
    of a group's only block issue S2F_PREFETCH_STEPS steps of their own down weights in their K loop's last steps,
    and the routing waves (whose loads issue after the stage 1 waves') read their records before their down
    weights. A workgroup waits for others' records, so every workgroup must be resident at once (at most one per
    CU)."""
    K, I = model_dim, inter_dim
    W, WR = WIDE_WAVES, WIDE_ROUTE_WAVES
    SW = K // 128
    LA = max(1, min(la, SW))
    NT = I // 32
    if NT % W or SW % 2 or t_max % WR or WR < W:
        raise ValueError(f"{NT} n tiles, {SW} K steps or {t_max} tokens do not split over {W} / {WR} waves")
    NTW = NT // W
    row_bytes = K // 2
    expert_bytes = 2 * I * row_bytes
    sc_group = (K // 256) * 256
    out_row = I // 2
    out_scale_cols = (I // 32 + 7) // 8 * 8
    nthreads = 64 * WR
    ns = 64 * W  # threads of the stage 1 waves
    rows_max = min(t_max, 16)
    max_blocks = min(t_max * TOPK, experts)
    block_groups = min(WIDE_BLOCK_GROUPS[t_max], max_blocks)
    persist = (max_blocks + block_groups - 1) // block_groups
    tiles = block_groups * NTW
    nb = SW * 4  # 32-element blocks of a row
    rs = nb + 1  # row stride of the quantized rows in LDS, in blocks: an odd stride spreads the MFMA reads' banks
    x_first = min(WIDE_X_ROUNDS, (rows_max * nb + ns - 1) // ns)
    ids_off = WR * 64 * 4
    a16_off = ids_off + t_max * TOPK * 4
    e8_off = a16_off + rows_max * rs * 16
    near_off = e8_off + rows_max * rs * 4
    lds_bytes = near_off + t_max * 65 * 4
    slots = block_groups * persist
    if fuse_s2:
        # stage 2 part: wave w of workgroup (group, n) takes out columns [32 (WR n + w), + 32) over all K; the
        # block's intermediate goes to LDS over the quantized x, its e8m0 over their e8m0
        assert WR * 32 * NTW == K and rows_max == 16
        assert (NT * rows_max + 1) * 16 <= rows_max * rs * 16 and (NT * rows_max + 1) * 4 <= rows_max * rs * 4
    name = (f"front_s1w_t{t_max}_g{groups}_bg{block_groups}_k{K}_i{I}_w{W}r{WR}_la{LA}" + ("_s2f" if fuse_s2 else "")
            + ("_dbg" if FRONT_DEBUG else ""))

    @fx.struct
    class Smem:
        buf: fx.Array[fx.Uint8, lds_bytes, 16]

    @flyc.kernel(name=name, known_block_size=[nthreads, 1, 1])
    def kernel(
        arg_partials: fx.Int64,
        arg_bias: fx.Int64,
        i32_tokens: fx.Int32,
        i32_start: fx.Int32,
        arg_dbg: fx.Int64,
        arg_x: fx.Int64,
        arg_out: fx.Int64,
        arg_out_scale: fx.Int64,
        arg_w: fx.Int64,
        arg_ws: fx.Int64,
        arg_gscale: fx.Int64,
        arg_sorted_ids: fx.Int64,
        arg_sorted_w: fx.Int64,
        arg_sorted_e: fx.Int64,
        arg_nvalid: fx.Int64,
        arg_y: fx.Int64,
        i32_blocks: fx.Int32,
        f32_route_scale: fx.Float32,
        f32_beta: fx.Float32,
        f32_beta_rcp: fx.Float32,
        f32_lbeta: fx.Float32,
        f32_lbeta_rcp: fx.Float32,
        f32_limit: fx.Float32,
        arg_w2: fx.Int64,
        arg_w2s: fx.Int64,
        arg_calls: fx.Int64,
        arg_recs: fx.Int64,
        arg_wrecs: fx.Int64,
    ):
        i32 = fx.Int32
        tx = i32(gpu.thread_id("x"))
        wg = i32(gpu.block_id("x"))
        dbg = arg_dbg + fx.Int64(wg) * fx.Int64(8 * FRONT_DEBUG_SLOTS)

        @flyc.jit
        def stamp_value(slot, v):
            if const_expr(FRONT_DEBUG):
                if tx == i32(0):
                    fx.ptr_store(fx.Int64(v), _gptr(dbg + fx.Int64(slot * 8), fx.Int64, 8))

        def stamp(slot):
            if const_expr(FRONT_DEBUG):
                rocdl.sched_barrier(0)
                stamp_value(slot, _now())
                rocdl.sched_barrier(0)

        t_start = _now() if const_expr(FRONT_DEBUG) else None
        lane = tx % 64
        wave = i32(rocdl.readfirstlane(T.i32, (tx // 64).ir_value()))
        l16 = lane % 16
        q16 = lane // 16
        lds = fx.SharedAllocator().allocate(Smem).peek()
        base = fx.recast_iter(fx.Int32, lds.buf.ptr)
        ids_lds = base + fx.Int64(ids_off // 4)
        a16 = base + fx.Int64(a16_off // 4)
        e8 = base + fx.Int64(e8_off // 4)
        near_lds = base + fx.Int64(near_off // 4)
        # this workgroup's slice of x into the L2 of its XCD (workgroups go to the XCDs in turn), so that the
        # block's x loads do not queue behind the weights in HBM
        xp_rsrc = buffer_ops.create_buffer_resource_from_addr(arg_x, num_records_bytes=i32_tokens * (K * 2))
        xp = buffer_ops.buffer_load(xp_rsrc, (wg >> 3) * (nthreads * 4) + tx * 4, vec_width=4, dtype=T.i32)

        def keep_prefetch():
            # the quantized rows overwrite these words after the barrier
            fx.ptr_store(fx.Vector(xp), a16 + fx.Int64(tx * 4))

        mask, active = _route_local(base, near_lds, lane, wave, WR, t_max, i32_tokens, i32_start, arg_partials,
                                    arg_bias, groups, num_experts, experts, keep_prefetch)  # fmt: skip
        nact = i32(fx.math.ctpop(active))
        block_of = i32(fx.math.ctpop(active & ((fx.Int64(1) << fx.Int64(lane)) - fx.Int64(1))))
        stamp(1)
        tile = wg - i32(t_max // WR)
        group = tile // NTW
        bx = (tile % NTW) * W + wave
        if const_expr(FRONT_DEBUG):
            stamp_value(0, t_start)
            stamp_value(12, _hw_reg("hwreg(HW_REG_XCC_ID, 0, 4)"))
            stamp_value(13, _hw_reg("hwreg(HW_REG_HW_ID)"))
            stamp_value(14, group)
            stamp_value(15, bx // W)

        S2W_KB = I // 2
        S2W_KC = I // 256
        NSTEP = I // 128
        col0 = (tile % NTW) * (WR * 32) + wave * 32

        def s2w_bsrc(expert, live):
            """The buffers of this wave's down weights of expert (out columns [col0, + 32)), empty unless live."""
            b_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_w2, num_records_bytes=live.select(i32(experts * K * S2W_KB), i32(0))
            )
            bs_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_w2s, num_records_bytes=live.select(i32(experts * K * S2W_KC * 8), i32(0))
            )
            return b_rsrc, bs_rsrc, expert * K + col0

        def s2w_bstep(src, st):
            b_rsrc, _, n_row = src
            return [buffer_ops.buffer_load(b_rsrc, q16 * 64 + l16 * 4, vec_width=4, dtype=fx.Int32, cache_modifier=2,
                                           soffset_bytes=(n_row + ni * 16) * S2W_KB + st * 1024)
                    for ni in range_constexpr(2)]  # fmt: skip

        def s2w_bscale(src, c):
            _, bs_rsrc, n_row = src
            return buffer_ops.buffer_load(bs_rsrc, lane, vec_width=1, dtype=fx.Int32,
                                          soffset_bytes=((n_row // 32) * S2W_KC + c) * 256)  # fmt: skip

        def body(by, tag, m):
            """Stage 1 of block by. At the first block of a fused launch, the K loop's last LA steps also issue the
            wave's down weights of stage 2's block by when it is the group's only block (to no memory otherwise),
            returned."""
            mine = fx.Int64(rocdl.ballot(T.i64, (mask != i32(0)) & (block_of == by)))
            expert = i32(fx.math.cttz(mine))
            emask = i32(rocdl.readlane(T.i32, mask, expert))
            count = i32(fx.math.ctpop(emask))
            w_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_w + fx.Int64(expert) * fx.Int64(expert_bytes), num_records_bytes=expert_bytes
            )
            ws_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_ws, num_records_bytes=experts * 2 * I * (K // 32)
            )
            x_rsrc = buffer_ops.create_buffer_resource_from_addr(arg_x, num_records_bytes=i32_tokens * (K * 2))
            lane_w = q16 * 64 + l16 * 4
            lane_sc = q16 * 16 + l16
            blocks = _w13_blocks(bx, I, row_bytes)
            sc_base = [(expert * (2 * NT) + bx) * sc_group, (expert * (2 * NT) + NT + bx) * sc_group]

            def load_w(i):
                """Step i's four weight blocks, and at every WIDE_SCALE_BURST-th 256-K block the weight scale dwords
                of the burst's blocks from there, a (gate, up) pair per block."""
                w = [
                    buffer_ops.buffer_load(
                        w_rsrc, lane_w, vec_width=4, dtype=T.i32, cache_modifier=2, soffset_bytes=blocks[t] + i * 1024
                    )
                    for t in range_constexpr(4)
                ]
                sc = None
                if const_expr(i % (2 * WIDE_SCALE_BURST) == 0):
                    sc = [
                        [
                            buffer_ops.buffer_load(
                                ws_rsrc, lane_sc, vec_width=1, dtype=T.i32, soffset_bytes=sc_base[g] + c * 256
                            )
                            for g in range_constexpr(2)
                        ]
                        for c in range_constexpr(i // 2, min(SW // 2, i // 2 + WIDE_SCALE_BURST))
                    ]
                return w, sc

            # the block's rows of x first, then the first weight steps; the x loads, being older, land first. The
            # other steps go out after the quantization: a wave whose loads wait for room in the memory queues
            # cannot quantize meanwhile.
            x_loaded = [
                _x_round(x_rsrc, emask, count, i32(r * ns) + tx, K, nb, rs) for r in range_constexpr(x_first)
            ]
            rocdl.sched_barrier(0)
            queue = [None] * SW
            for i in range_constexpr(min(WIDE_B_FIRST, LA)):
                queue[i] = load_w(i)
            rocdl.sched_barrier(0)
            _quantize_compute(a16, e8, x_loaded)
            _quantize_rounds(x_rsrc, emask, count, tx, a16, e8, x_first, ns, K, nb, rs)
            gpu.barrier()
            stamp(2)
            for i in range_constexpr(min(WIDE_B_FIRST, LA), LA):
                queue[i] = load_w(i)
            row_ok = l16 < count
            a_off = fx.min(l16, count - i32(1)) * i32(rs) + q16

            def load_a(i):
                """Step i's x operand of row l16 (the block's last row past its count) and its e8m0."""
                off = a_off + i * 4
                a = fx.Vector(fx.ptr_load(a16 + fx.Int64(off * 4), result_type=T.vec(4, T.i32)))
                return a, fx.Int32(fx.ptr_load(e8 + fx.Int64(off)))

            def op8(v):
                v = fx.Vector(v)
                return fx.Vector.from_elements([v[k] for k in range(4)] + [i32(0)] * 4, i32).ir_value()

            acc = [fx.full(4, 0.0, fx.Float32).ir_value() for _ in range_constexpr(4)]
            a_queue = [load_a(i) for i in range_constexpr(WIDE_A_LA)] + [None] * (SW - WIDE_A_LA)
            block_scales = {}
            pf = None
            npf = min(S2F_PREFETCH_STEPS, NSTEP)
            if const_expr(fuse_s2 and m == 0 and npf > 0):
                pf_src = s2w_bsrc(expert, by + i32(block_groups) >= nact)
                pf = ([None] * NSTEP, [None] * S2W_KC)
            for i in range_constexpr(SW):
                if const_expr(i + LA < SW):
                    queue[i + LA] = load_w(i + LA)
                if const_expr(i + WIDE_A_LA < SW):
                    a_queue[i + WIDE_A_LA] = load_a(i + WIDE_A_LA)
                rocdl.sched_barrier(0)
                (w, sc), (a, asc) = queue[i], a_queue[i]
                queue[i] = a_queue[i] = None
                if const_expr(sc is not None):
                    for c in range_constexpr(len(sc)):
                        block_scales[i // 2 + c] = sc[c]
                scales = block_scales[i // 2]
                if const_expr(i % 2 == 1):
                    block_scales.pop(i // 2)
                a8 = op8(a)
                kh = i % 2
                for t in range_constexpr(4):
                    acc[t] = rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                        T.vec(4, T.f32), [op8(w[t]), a8, acc[t], 4, 4, (t % 2) + 2 * kh, scales[t // 2], 0, asc]
                    )
                rocdl.sched_barrier(0)
                if const_expr(pf is not None and i + LA >= SW):
                    # the registers of the steps this loop no longer refills take the down weights
                    j = i + LA - SW
                    for st in range_constexpr(npf):
                        if const_expr(st * LA // npf == j):
                            if const_expr(st % 2 == 0):
                                pf[1][st // 2] = s2w_bscale(pf_src, st // 2)
                            pf[0][st] = s2w_bstep(pf_src, st)
                    rocdl.sched_barrier(0)
                if const_expr(i == 0):
                    stamp(4)
            stamp(5)

            params = SituParams(f32_beta, f32_beta_rcp, f32_lbeta, f32_lbeta_rcp, -f32_limit)
            out_rsrc = buffer_ops.create_buffer_resource_from_addr(arg_out, num_records_bytes=i32_blocks * 32 * out_row)
            sc_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_out_scale, num_records_bytes=(i32_blocks * 32 + 255) // 256 * 256 * out_scale_cols
            )
            gs = [fx.Vector(acc[j])[c] for j in range_constexpr(2) for c in range_constexpr(4)]
            us = [fx.Vector(acc[2 + j])[c] for j in range_constexpr(2) for c in range_constexpr(4)]
            act = gate_up_act("situv2", gs, us, params)
            amax = fx.Float32(0.0)
            for v in act:
                amax = fx.maximumf(amax, fx.math.absf(v))
            for off in (16, 32):
                amax = fx.maximumf(amax, amax.shuffle_xor(i32(off), i32(64)))
            rounded = (amax.bitcast(fx.Uint32) + fx.Uint32(0x400000)) & fx.Uint32(0xFF800000)
            e8m0 = fx.max(i32(rounded >> 23) - i32(2), i32(0))
            scale = (e8m0 << 23).bitcast(fx.Float32)
            row = by * 32 + l16
            for j in range_constexpr(2):
                packed = i32(0)
                for k in range_constexpr(2):
                    packed = i32(
                        rocdl.cvt_scalef32_pk_fp4_f32(
                            T.i32, fx.as_ir_value(packed), act[4 * j + 2 * k].ir_value(),
                            act[4 * j + 2 * k + 1].ir_value(), scale.ir_value(), k,
                        )
                    )  # fmt: skip
                if const_expr(fuse_s2):
                    # an even lane q16 = 2 h stores code record 2 j + h: its bytes and those of lane q16 + 1
                    word = (packed & i32(0xFFFF)) | (i32(packed.shuffle_xor(i32(16), i32(64))) << i32(16))
                    rec = (by * NT + bx) * _rec_tile(rows_max) + l16 * _REC_ROW
                    _store_record(s2w_rec_rsrc(), rec + (j * 2 + (q16 >> 1)) * 8, word, tag,
                                  row_ok & ((q16 & i32(1)) == i32(0)))  # fmt: skip
                else:
                    buffer_ops.buffer_store(
                        fx.Int16(packed), out_rsrc, row * out_row + bx * 16 + j * 8 + q16 * 2,
                        mask=row_ok, offset_is_bytes=True,
                    )  # fmt: skip
            if const_expr(fuse_s2):
                _store_record(s2w_rec_rsrc(), (by * NT + bx) * _rec_tile(rows_max) + l16 * _REC_ROW + 32, e8m0, tag,
                              row_ok & (q16 == i32(0)))  # fmt: skip
            else:
                off = by * (out_scale_cols * 32) + (bx >> 3) * 256 + (bx & 3) * 64 + l16 * 4 + ((bx >> 2) & 1) * 2
                buffer_ops.buffer_store(fx.Int8(e8m0), sc_rsrc, off, mask=row_ok & (q16 == i32(0)),
                                        offset_is_bytes=True)  # fmt: skip
            return pf

        @flyc.jit
        def run_block(m, tag):
            by = group + i32(m * block_groups)
            if by < nact:
                if const_expr(m > 0):
                    # the previous block's LDS reads are done
                    gpu.barrier()
                pf = body(by, tag, m)
                if const_expr(pf is not None):
                    if by + i32(block_groups) >= nact:
                        # the group's only block: its stage 2 right away (LDS free), part of the down weights in flight
                        gpu.barrier()
                        s2w_block(0, tag, False, pf)

        @flyc.jit
        def mirror(m):
            # a routing wave that stays for stage 2 meets the stage 1 waves' barriers: body's one after the x
            # quantization and run_block's between blocks. rocdl.s_barrier, since MLIR folds two adjacent
            # gpu.barrier ops into one, which would leave these waves a barrier behind from a group's second block on
            by = group + i32(m * block_groups)
            if by < nact:
                if const_expr(m > 0):
                    rocdl.s_barrier()
                rocdl.s_barrier()

        NREC = NT * rows_max * 3  # 16-byte record chunks of a block: (tile, row, k)

        def s2w_rec_rsrc():
            return buffer_ops.create_buffer_resource_from_addr(
                arg_recs, num_records_bytes=slots * NT * _rec_tile(rows_max)
            )

        def s2w_chunks():
            out = []
            for i in range_constexpr((NREC + nthreads - 1) // nthreads):
                j = tx + i32(nthreads * i)
                t = j // i32(rows_max * 3)
                rem = j - t * i32(rows_max * 3)
                r = rem // i32(3)
                out.append((j < i32(NREC), t, r, rem - r * i32(3)))
            return out

        def s2w_load(by, count, wrec_rsrc):
            rec_rsrc = s2w_rec_rsrc()
            words = []
            for ok, t, r, k in s2w_chunks():
                off = (by * NT + t) * _rec_tile(rows_max) + r * _REC_ROW + k * 16
                v = fx.Vector(buffer_ops.buffer_load(rec_rsrc, off >> i32(2), vec_width=4, dtype=fx.Int32,
                                                     mask=ok & (r < count), cache_modifier=17))  # fmt: skip
                words += [v[e] for e in range_constexpr(4)]
            v = fx.Vector(buffer_ops.buffer_load(wrec_rsrc, (by * 16 + l16) * 2, vec_width=2, dtype=fx.Int32,
                                                 mask=l16 < count, cache_modifier=17))  # fmt: skip
            words += [v[0], v[1]]
            return fx.Vector.from_elements(words, i32)

        def s2w_stale(words, count, tag):
            bad = fx.Boolean(False)
            for i, (ok, t, r, k) in enumerate(s2w_chunks()):
                old = (i32(words[4 * i + 1]) != tag) | ((k < i32(2)) & (i32(words[4 * i + 3]) != tag))
                bad = bad | (ok & (r < count) & old)
            n = len(s2w_chunks()) * 4
            bad = bad | ((l16 < count) & (i32(words[n + 1]) != tag))
            return fx.Int64(rocdl.ballot(T.i64, bad)) != fx.Int64(0)

        @flyc.jit
        def s2w_block(m, tag, records_first, pre=None):
            # the block's stage 2 for out columns [32 (WR n + w), + 32) of wave w: its down weights over all K (pre:
            # those already issued), the block's intermediate from its records through LDS, the routing weights from
            # their records. With records_first the records go out before the down weights, so that the staging
            # overlaps the down weights and each MFMA step waits only for its own step's weights
            by = group + i32(m * block_groups)
            if by < nact:
                if const_expr(m > 0):
                    # the previous block's LDS reads are done
                    gpu.barrier()
                mine = fx.Int64(rocdl.ballot(T.i64, (mask != i32(0)) & (block_of == by)))
                expert = i32(fx.math.cttz(mine))
                emask = i32(rocdl.readlane(T.i32, mask, expert))
                count = i32(fx.math.ctpop(emask))
                stamp(7)
                wrec_rsrc = buffer_ops.create_buffer_resource_from_addr(arg_wrecs, num_records_bytes=slots * 16 * 8)
                if const_expr(records_first):
                    words0 = s2w_load(by, count, wrec_rsrc)
                bq, bsc = ([None] * NSTEP, [None] * S2W_KC) if const_expr(pre is None) else (list(pre[0]),
                                                                                            list(pre[1]))
                src = s2w_bsrc(expert, by < nact)
                rocdl.sched_barrier(0)
                # each 256-K scale dword ahead of its two steps of weights
                for c in range_constexpr(S2W_KC):
                    if const_expr(bsc[c] is None):
                        bsc[c] = s2w_bscale(src, c)
                    for st in range_constexpr(2 * c, 2 * c + 2):
                        if const_expr(bq[st] is None):
                            bq[st] = s2w_bstep(src, st)
                    rocdl.sched_barrier(0)
                if const_expr(not records_first):
                    words0 = s2w_load(by, count, wrec_rsrc)

                @flyc.jit
                def probe():
                    # lane l reads tiles l and l + 64's row 0 e8m0 records until all are this call's
                    rec_rsrc = s2w_rec_rsrc()
                    offs = [(by * NT + lane + i32(64 * h)) * _rec_tile(rows_max) + 32 for h in range_constexpr(2)]
                    masks = [lane + i32(64 * h) < i32(NT) for h in range_constexpr(2)]

                    def read():
                        return [fx.Vector(buffer_ops.buffer_load(rec_rsrc, offs[h] >> i32(2), vec_width=2,
                                                                 dtype=fx.Int32, mask=masks[h],
                                                                 cache_modifier=17)) for h in range_constexpr(2)]  # fmt: skip

                    def stale(vs):
                        bad = fx.Boolean(False)
                        for h in range_constexpr(2):
                            bad = bad | (masks[h] & (i32(vs[h][1]) != tag))
                        return fx.Int64(rocdl.ballot(T.i64, bad)) != fx.Int64(0)

                    vs = read()
                    v0 = vs[0]
                    v1 = vs[1]
                    while stale([v0, v1]):
                        rocdl.s_sleep(S2F_SLEEP)
                        vs = read()
                        v0 = vs[0]
                        v1 = vs[1]

                @flyc.jit
                def poll():
                    words = words0
                    if s2w_stale(words, count, tag):
                        probe()
                        words = s2w_load(by, count, wrec_rsrc)
                        while s2w_stale(words, count, tag):
                            rocdl.s_sleep(S2F_SLEEP)
                            words = s2w_load(by, count, wrec_rsrc)
                    return words

                words = fx.Vector(poll())
                stamp(8)
                dummy = i32(NT * rows_max)
                for i, (ok, t, r, k) in enumerate(s2w_chunks()):
                    live = ok & (r < count)
                    slot = live.select(t * i32(rows_max) + r, dummy)
                    code_at = slot * i32(4) + (k & i32(1)) * i32(2)
                    is_sc = k == i32(2)
                    fx.ptr_store(fx.Vector.from_elements([i32(words[4 * i]), i32(words[4 * i + 2])], i32),
                                 a16 + fx.Int64(is_sc.select(dummy * i32(4), code_at)))  # fmt: skip
                    fx.ptr_store(i32(words[4 * i]), e8 + fx.Int64(is_sc.select(slot, dummy)))
                wgt = i32(words[len(s2w_chunks()) * 4]).bitcast(fx.Float32)
                # every wave's share of the block's intermediate is in LDS
                gpu.barrier()
                row_ok = l16 < count
                r_lds_row = fx.min(l16, i32(rows_max - 1))
                acc2 = [Vec.filled(4, 0.0, Float32) for _ in range_constexpr(2)]
                for s in range_constexpr(NSTEP):
                    tl = i32(4 * s) + q16
                    a = fx.Vector(fx.ptr_load(a16 + fx.Int64((tl * i32(rows_max) + r_lds_row) * i32(4)),
                                              result_type=T.vec(4, T.i32)))  # fmt: skip
                    # rows past count hold stale words, which reach only their own output rows (not added)
                    sa = i32(fx.ptr_load(e8 + fx.Int64(tl * i32(rows_max) + r_lds_row)))
                    for ni in range_constexpr(2):
                        acc2[ni] = rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                            T.vec(4, T.f32), [bq[s][ni], a.ir_value(), acc2[ni], 4, 4, 2 * (s % 2) + ni,
                                              i32(bsc[s // 2]), 0, sa])  # fmt: skip
                token = _nth_set_bit(emask, r_lds_row)
                y_rsrc = buffer_ops.create_buffer_resource_from_addr(arg_y, num_records_bytes=i32_tokens * (K * 2))
                for ni in range_constexpr(2):
                    v = fx.Vector(acc2[ni])
                    off = (token * K + col0 + ni * 16 + q16 * 4) * 2
                    for h in range_constexpr(2):
                        pk = Vec.from_elements([v[2 * h] * wgt, v[2 * h + 1] * wgt], Float32).to(BFloat16)
                        rocdl.raw_ptr_buffer_atomic_fadd(pk, y_rsrc, row_ok.select(off + 4 * h, i32(0x7FFFFFF0)),
                                                         i32(0))  # fmt: skip
                if const_expr(FRONT_DEBUG):
                    rocdl.s_waitcnt(vmcnt=0)
                stamp(9)

        @flyc.jit
        def dispatch():
            if wg >= i32(t_max // WR):
                tag = _call_tag(arg_calls, wg) if const_expr(fuse_s2) else None

                def stage2(records_first):
                    # this workgroup's stage 1 is done (LDS free)
                    gpu.barrier()
                    for m in range_constexpr(persist):
                        s2w_block(m, tag, records_first)

                if wave < i32(W):
                    for m in range_constexpr(persist):
                        run_block(m, tag)
                    if const_expr(fuse_s2):
                        # unless run_block ran the group's only block's stage 2
                        if (group >= nact) | (group + i32(block_groups) < nact):
                            stage2(False)
                else:
                    # without stage 2 here the other routing waves end; a barrier waits only for running waves
                    if const_expr(fuse_s2):
                        for m in range_constexpr(persist):
                            mirror(m)
                        stage2(True)
                if const_expr(fuse_s2):
                    _call_done(arg_calls, wg, tx, tag)
            else:
                if const_expr(fuse_s2):
                    tag = _call_tag(arg_calls, wg)
                    _token_fused(ids_lds, lane, wave, WR, tx, wg, mask, block_of, i32_tokens, i32_start,
                                 arg_partials, arg_bias, arg_gscale, f32_route_scale, groups, num_experts, experts,
                                 K, arg_y, arg_wrecs, slots, tag, dbg)  # fmt: skip
                    _call_done(arg_calls, wg, tx, tag)
                else:
                    _token_outputs(ids_lds, lane, wave, WR, tx, wg, mask, nact, block_of, i32_tokens,
                                   i32_start, arg_partials, arg_bias, arg_gscale, f32_route_scale, groups,
                                   num_experts, experts, K, arg_sorted_ids, arg_sorted_w, arg_sorted_e, arg_nvalid,
                                   arg_y, dbg)  # fmt: skip

        dispatch()
        stamp(3)

    @flyc.jit
    def launch(
        arg_out: fx.Int64,
        arg_out_scale: fx.Int64,
        arg_x: fx.Int64,
        arg_w: fx.Int64,
        arg_ws: fx.Int64,
        arg_partials: fx.Int64,
        arg_bias: fx.Int64,
        arg_gscale: fx.Int64,
        arg_sorted_ids: fx.Int64,
        arg_sorted_w: fx.Int64,
        arg_sorted_e: fx.Int64,
        arg_nvalid: fx.Int64,
        arg_y: fx.Int64,
        arg_dbg: fx.Int64,
        i32_tokens: fx.Int32,
        i32_blocks: fx.Int32,
        i32_start: fx.Int32,
        f32_route_scale: fx.Float32,
        f32_beta: fx.Float32,
        f32_beta_rcp: fx.Float32,
        f32_lbeta: fx.Float32,
        f32_lbeta_rcp: fx.Float32,
        f32_limit: fx.Float32,
        arg_w2: fx.Int64,
        arg_w2s: fx.Int64,
        arg_calls: fx.Int64,
        arg_recs: fx.Int64,
        arg_wrecs: fx.Int64,
        stream: fx.Stream,
    ):
        kernel(
            arg_partials, arg_bias, i32_tokens, i32_start, arg_dbg, arg_x, arg_out, arg_out_scale, arg_w, arg_ws,
            arg_gscale, arg_sorted_ids, arg_sorted_w, arg_sorted_e, arg_nvalid, arg_y, i32_blocks, f32_route_scale,
            f32_beta, f32_beta_rcp, f32_lbeta, f32_lbeta_rcp, f32_limit, arg_w2, arg_w2s, arg_calls, arg_recs,
            arg_wrecs,
        ).launch(grid=(tiles + t_max // WR, 1, 1), block=(nthreads, 1, 1), stream=stream)  # fmt: skip

    # the routing's and the x prefetch's pointers and scalars arrive in SGPRs with the wave
    launch.compile_hints["llvm_options"] = {"amdgpu-kernarg-preload-count": WIDE_KERNARG_PRELOAD}
    return launch


@functools.cache
def _front_s1_wide_launcher(la, t_max, groups, num_experts, model_dim, inter_dim, experts, fuse_s2):
    return compile_front_s1_wide(model_dim=model_dim, inter_dim=inter_dim, experts=experts, la=la, t_max=t_max,
                                 groups=groups, num_experts=num_experts, fuse_s2=fuse_s2)  # fmt: skip

# -----------------------------------------------------------------------------------------------------------------
# stage 2: AITER's gemm2 device body (mxmoe_gemm_v2.py) and its compile (mxmoe_dispatcher.py)

from flydsl.expr import arith as _arith
from flydsl.expr.typing import (
    BFloat16,
    Float4E2M1FN,
    Float8E4M3FN,
    Float32,
    Int8,
    Int16,
    Int32,
    T,
)
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.typing import as_ir_value as _raw

from aiter.ops.flydsl.kernels.mxfp4_gemm_common import (
    _e8m0_from_amax,
    _inline_dpp_pair_amax,
    _inline_dpp_quad_amax,
    _udiv,
    flat_buffer_view,
    global_typed_ptr,
    kBS_stride_k0_dw,
    kStages,
    lds_dma_atom_128,
    lds_dma_dst,
    lds_swizzle_mask_f8,
    lds_typed_ptr,
    lds_vec_load,
)
from aiter.ops.flydsl.kernels.mxfp4_gemm_common import _fabs_f32 as fabs_f32
from aiter.ops.flydsl.kernels.mxfp4_gemm_common import _lds_swizzle_mask as lds_swizzle_mask

_FP8_E8M0_SHIFT = 7
_FP4_E8M0_SHIFT = 2

_G2_EPI_LANES = 32


def bq_view(
    arg_bq,
    row_elems,
    KH4,
    K_TILES_TOTAL,
    K_HALVES,
):
    """Layout view over preshuffled B for one N-row tile."""
    col_base = rocdl.readfirstlane(T.i32, _raw(row_elems) * fx.Int32(KH4))
    i32_ptr_ty = fx.PointerType.get(
        T.i32, address_space=fx.AddressSpace.Global, alignment=16
    )
    off_i64 = fx.Int64(col_base)
    base_iter = fx.inttoptr(i32_ptr_ty, fx.Int64(arg_bq) + off_i64 * 4)
    # i32 strides: klane[0,4)->64, nlane[0,16)->4,
    # K_tile->K_HALVES*256, half->256, kpack4->1.
    shape = (4, 16, K_TILES_TOTAL, K_HALVES, 4)
    view = fx.Tensor(
        fx.make_view(
            base_iter,
            fx.make_layout(shape, (64, 4, K_HALVES * 256, 256, 1)),
        )
    )
    return fx.rocdl.make_buffer_tensor(view, max_size=False)


def bq_view_fp8(
    arg_bq,
    row_elems,
    KH4,
    K_TILES_TOTAL,
    K_HALVES,
):
    """Layout view over preshuffled FP8 B; pair selects two 16B cells per MFMA."""
    base = bq_view(
        arg_bq,
        row_elems,
        KH4,
        K_TILES_TOTAL * 2,
        K_HALVES,
    )
    shape = (4, 16, K_TILES_TOTAL, K_HALVES, 2, 4)
    stride = (64, 4, K_HALVES * 2 * 256, 2 * 256, 256, 1)
    return fx.Tensor(fx.make_view(fx.get_iter(base), fx.make_layout(shape, stride)))


def scale_view(
    arg_scale, base_dw, K_TILES_TOTAL, k0_stride_dw=64, num_records_bytes=None
):
    """Layout view over an e8m0 scale buffer with an optional byte bound."""
    base_dw = rocdl.readfirstlane(T.i32, _raw(base_dw))
    i32_ptr_ty = fx.PointerType.get(
        T.i32, address_space=fx.AddressSpace.Global, alignment=4
    )
    off_i64 = fx.Int64(base_dw)
    base_iter = fx.inttoptr(i32_ptr_ty, fx.Int64(arg_scale) + off_i64 * 4)
    shape = (4, 16, K_TILES_TOTAL, 1)
    stride = (16, 1, k0_stride_dw, 1)
    view = fx.Tensor(fx.make_view(base_iter, fx.make_layout(shape, stride)))
    if num_records_bytes is not None:
        return fx.rocdl.make_buffer_tensor(view, num_records_bytes=num_records_bytes)
    return fx.rocdl.make_buffer_tensor(view, max_size=False)


def scale_mma_atoms(a_dtype, b_dtype):
    """16 (opselA,opselB) scaled-MFMA atoms for FP4/FP8 operands."""
    elem_a = Float8E4M3FN if a_dtype == "fp8" else Float4E2M1FN
    elem_b = Float8E4M3FN if b_dtype == "fp8" else Float4E2M1FN
    return {
        (osa, osb): fx.make_mma_atom(
            fx.rocdl.cdna4.MFMA_Scale(
                16, 16, 128, elem_a, elem_b, opsel_a=osa, opsel_b=osb
            )
        )
        for osa in range(4)
        for osb in range(4)
    }


def mma_one_j(
    J,
    in_b,
    sa,
    sb,
    bq_frags_kt,
    a_frags,
    c_frags,
    atoms,
    i0=0,
    single_rg=False,
    rg_off=0,
    k_halves=2,
):
    """One J-cluster of scaled MFMAs over a 32-row A-scale group (row-groups i0, i0+1); each is
    an fx.gemm on i32 A/B frags (fp8 A = i32<8:1>, fp4 A = i32<4:1>), e8m0 words on scale_a/scale_b.
    sa: 32-row A-scale reg. single_rg (BM16): one 16-row group, rg_off picks its byte.
    """
    row_groups = (rg_off,) if const_expr(single_rg) else range(2)
    for k in range(k_halves):
        for im in row_groups:
            i = i0 if const_expr(single_rg) else i0 + im
            fx.gemm(
                atoms[(2 * k + im, 2 * k + in_b)],
                c_frags[i][J],
                a_frags[i][k],
                bq_frags_kt[J][k],
                c_frags[i][J],
                scale_a=sa,
                scale_b=sb,
            )


def issue_a_load_lds_dt(
    arg_aq,
    aq_num_records,
    s_aq_base,
    slot,
    kt,
    m_row,
    wave,
    lane,
    is_f8,
    KH_TILE_A,
    K_BYTES,
    BM=32,
    resolved_rows=(),
):
    """A->LDS DMA for one K-tile; gemm2 A is the already-sorted row, OOB-zero via the flat buffer view bounds."""
    lanes_per_row = KH_TILE_A // 16  # 8 (fp4) / 16 (fp8)
    rows_per_call = 64 // lanes_per_row  # 8 (fp4) / 4 (fp8)
    a_lane_row = lane // lanes_per_row
    rows_per_wave = BM // 4
    partial_wave_gather = rows_per_wave < rows_per_call
    if const_expr(partial_wave_gather):
        n_gather_calls = BM // rows_per_call
        gather_base_row = (wave % fx.Int32(n_gather_calls)) * rows_per_call
        n_row_groups = 1
    else:
        gather_base_row = wave * rows_per_wave
        n_row_groups = rows_per_wave // rows_per_call
    lane_col = (lane % lanes_per_row) * 16
    atom = lds_dma_atom_128()
    src = flat_buffer_view(
        arg_aq,
        None,
        T.i32,
        align=16,
        elem_bytes=4,
        fold=False,
        num_records_bytes=aq_num_records,
    )
    for g in range_constexpr(n_row_groups):
        lds_row = gather_base_row + g * rows_per_call
        mask = (
            lds_swizzle_mask_f8(lds_row + a_lane_row, KH_TILE_A)
            if const_expr(is_f8)
            else lds_swizzle_mask(lds_row + a_lane_row, KH_TILE_A)
        )
        sorted_row = m_row + lds_row + a_lane_row
        car = resolved_rows[g] if const_expr(len(resolved_rows) > 0) else sorted_row
        voffset = (lane_col ^ mask) + car * K_BYTES
        off = fx.Int32(slot * (BM * KH_TILE_A)) + lds_row * KH_TILE_A
        # The byte offset is non-negative and 4-byte aligned; avoid signed-division fixup VGPRs.
        v_e = (voffset + kt * KH_TILE_A).shrui(fx.Int32(2))
        fx.copy(
            atom, src[v_e, None], lds_dma_dst(s_aq_base, off, elem_ty=T.i32, align=16)
        )


@flyc.jit
def gemm2_body_v2(
    lds_base_i32,
    arg_ascale,
    arg_bq,
    arg_bscale,
    arg_eids,
    arg_stids,
    arg_sweights,
    arg_bias,
    i32_M,
    i32_max_m_blocks,
    arg_out,
    bx_i32,
    lane,
    wave,
    arg_aq,
    i32_inter,
    i32_hidden,
    *,
    BM,
    BN=256,
    BK=256,
    use_nt,
    INTER_MAX,
    aStages,
    a_slot_alias=False,
    a_dtype,
    b_dtype,
    use_reduce=False,
    topk=1,
    SBM=None,
    mn_idx=None,
    g2_bhoist=True,
    g2_ascale_pf=True,
    g2_bf16_lds=False,
    route_out_fp8=False,
    route_out_fp4=False,
    g2_defer_weight=0,
    g2_out_pitch_align=0,
    g2_scale_blk=8,
    g2_epi_lanes=None,
    g2_apre=False,
    enable_bias=False,
    nonatomic=False,
    scatter_out_fp4=False,
    scatter_lds_pairs=False,
    arg_out_scale=None,
    g2_prefetch_ids=False,
    reduce_store_cache_modifier=None,
    resolved_input_rows=(),
    output_n_base=0,
    output_width=None,
    write_limit=None,
):
    # GEMM2 double-buffers B weight and scale one tile ahead. bhoist issues that
    # prefetch above the LDS barrier; ascale_pf prefetches A-scale one tile ahead.
    # SBM (sort padding unit) >= BM (compute tile); SBM==BM default byte-identical.
    if SBM is None:
        SBM = BM
    kMChunks = BM // 16  # 16-row MFMA row-groups
    kHalves = BK // 128  # 16x16x128 MFMA K-steps per K-tile
    tilesPerScaleChunk = 256 // BK  # K-tiles sharing one 256-K E8M0 word
    numAccN = (BN // 4) // 16  # 16-column MFMA subblocks per wave
    nPairs = max(1, numAccN // 2)  # one B-scale per two 16-column subblocks
    # BM16: single 16-row block owning a 32-row scale chunk (chunk==m_block_idx, rg0-only).
    is_bm16 = BM < 32
    kScaleSubBlocks = max(1, kMChunks // 2)
    is_f8_a = a_dtype == "fp8"  # only the A path differs
    is_f8_b = b_dtype == "fp8"
    B_NDW = 8 if is_f8_b else 4
    a_pack = 1 if is_f8_a else 2
    KH_TILE_A = BK // a_pack
    slot_bytes = BM * KH_TILE_A
    # Contraction K = inter_dim (i32_inter); the K-loop is unrolled over INTER_MAX // BK tiles, so i32_inter must equal INTER_MAX.
    K_rt = fx.Int32(i32_inter)
    K_BYTES = _udiv(K_rt, fx.Int32(a_pack))
    kc_rt = _udiv(K_rt + 255, fx.Int32(256))
    kAS_per_chunk_dw = kc_rt * fx.Int32(64)
    kBS_stride_n0_dw = kc_rt * fx.Int32(64)
    # N_OUT = model_dim/hidden is the gemm2 output N dim; runtime via i32_hidden (no K-loop dependency).
    N_OUT_rt = fx.Int32(i32_hidden)
    kbs_per_expert_dw = _udiv(N_OUT_rt, fx.Int32(32)) * kBS_stride_n0_dw
    num_n_blocks = _udiv(N_OUT_rt, fx.Int32(BN))
    KH4 = _udiv(K_rt, fx.Int32(4 if is_f8_b else 8))
    K_TILES_MAX = INTER_MAX // BK
    K_SCALE_CHUNKS_MAX = (INTER_MAX + 255) // 256

    # block -> (m_block_idx, n_block_idx); e = sorted_expert_ids[SBM-padded sort block] (SBM==BM: sort_block==m_block_idx).
    if const_expr(mn_idx is not None):
        m_block_idx, n_block_idx = mn_idx
    else:
        m_block_idx = _udiv(bx_i32, num_n_blocks)
        n_block_idx = bx_i32 - m_block_idx * num_n_blocks
    eids_ptr = global_typed_ptr(arg_eids, T.i32)
    m_row = m_block_idx * BM
    if const_expr(SBM == BM):
        e = rocdl.readfirstlane(T.i32, _raw(eids_ptr[m_block_idx]))
    else:
        e = rocdl.readfirstlane(T.i32, _raw(eids_ptr[_udiv(m_row, fx.Int32(SBM))]))

    lane_div_16 = lane // 16
    lane_mod_16 = lane % 16

    s_aq_base = lds_base_i32
    lds_acc_base = lds_base_i32
    mma_atoms = scale_mma_atoms(a_dtype, b_dtype)

    if const_expr(len(resolved_input_rows) > 0):
        aq_num_records = fx.Int64(i32_M) * fx.Int64(topk) * fx.Int64(K_BYTES)
    else:
        aq_num_records = fx.Int64(i32_max_m_blocks) * fx.Int64(BM) * fx.Int64(K_BYTES)
    A_NDW = 8 if is_f8_a else 4
    a_frags = [
        [fx.make_rmem_tensor(A_NDW, Int32) for _ in range_constexpr(kHalves)]
        for _ in range_constexpr(kMChunks)
    ]

    def issue_a_load_lds(slot, kt):
        issue_a_load_lds_dt(
            arg_aq,
            aq_num_records,
            s_aq_base,
            slot,
            kt,
            m_row,
            wave,
            lane,
            is_f8_a,
            KH_TILE_A,
            K_BYTES,
            BM=BM,
            resolved_rows=resolved_input_rows,
        )

    def issue_a_ds_read(slot):
        # A ds-read for one slot into a_frags: fp8 -> i32<8:1> (two 128-K halves), fp4 -> i32<4:1>.
        for k in range_constexpr(kHalves):
            for i in range_constexpr(kMChunks):
                lds_row = lane_mod_16 + i * 16
                row_off = fx.Int32(slot * slot_bytes) + lds_row * KH_TILE_A
                if const_expr(is_f8_a):
                    mask = lds_swizzle_mask_f8(lane_mod_16, KH_TILE_A)
                    col0 = lane_div_16 * 16 + k * 128
                    col_lo = col0 ^ mask
                    col_hi = (col0 + 64) ^ mask
                    lo = Vec(
                        lds_vec_load(
                            s_aq_base,
                            row_off + col_lo,
                            Vec.make_type(2, fx.Int64),
                            fx.Int64,
                            align=16,
                        )
                    )
                    hi = Vec(
                        lds_vec_load(
                            s_aq_base,
                            row_off + col_hi,
                            Vec.make_type(2, fx.Int64),
                            fx.Int64,
                            align=16,
                        )
                    )
                    a64 = Vec.from_elements([lo[0], lo[1], hi[0], hi[1]], fx.Int64)
                    a_frags[i][k].store(a64.bitcast(fx.Int32))
                else:
                    mask = lds_swizzle_mask(lane_mod_16, KH_TILE_A)
                    lds_col = (lane_div_16 * 16 + k * 64) ^ mask
                    vec = lds_vec_load(
                        s_aq_base,
                        row_off + lds_col,
                        Vec.make_type(4, fx.Int32),
                        fx.Int32,
                        align=16,
                    )
                    a_frags[i][k].store(Vec(vec))

    # Scale words (e8m0): shared scale_view / copy atom for both A and B. A-scale is one
    # word per 32-row chunk, each view bounded to bytes remaining after its baked base.
    sc_copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(0), 32)

    asc_per_mb = fx.Int32(kScaleSubBlocks) * kAS_per_chunk_dw * fx.Int32(4)
    asc_num = fx.Int64(i32_max_m_blocks) * fx.Int64(asc_per_mb)
    scale_chunk0 = (
        m_block_idx if const_expr(is_bm16 and SBM == BM) else m_row // fx.Int32(32)
    )

    def make_ascale_view(sub):
        base_dw = (scale_chunk0 + fx.Int32(sub)) * kAS_per_chunk_dw
        nrec = asc_num - fx.Int64(base_dw) * 4
        return scale_view(
            arg_ascale,
            base_dw,
            K_SCALE_CHUNKS_MAX,
            k0_stride_dw=64,
            num_records_bytes=nrec,
        )

    ascale_views = [make_ascale_view(sub) for sub in range_constexpr(kScaleSubBlocks)]
    sc_frag_tmpl = ascale_views[0][0, 0, 0, None]  # i32<1:1> (one e8m0 word)

    def scale_chunk_tile(kt):
        return (
            kt
            if const_expr(tilesPerScaleChunk == 1)
            else _udiv(kt, fx.Int32(tilesPerScaleChunk))
        )

    def load_a_scale_tile(kt):
        chunk_kt = scale_chunk_tile(kt)
        out = []
        for sub in range_constexpr(kScaleSubBlocks):
            saf = fx.make_fragment_like(sc_frag_tmpl)
            fx.copy(
                sc_copy_atom,
                ascale_views[sub][lane_div_16, lane_mod_16, chunk_kt, None],
                saf,
            )
            scale = Vec(saf.load())[0]
            if const_expr(is_bm16 and SBM != BM):
                scale_shift = ((m_row // 16) & fx.Int32(1)) * fx.Int32(8)
                scale = scale.shrui(scale_shift) & fx.Int32(0x00FF00FF)
            out.append(scale)
        return out

    # B-weight + B-scale: global->register, streamed per K-tile (not LDS-staged).
    # b128 weight copy atom; cache modifier 2=nontemporal, 0=default.
    b_catom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(2 if use_nt else 0), 32)

    def make_bq_view(j):
        col = n_block_idx * BN + wave * (BN // 4) + j * 16
        if const_expr(is_f8_b):
            return bq_view_fp8(
                arg_bq,
                e * N_OUT_rt + col,
                KH4,
                K_TILES_MAX,
                kHalves,
            )
        return bq_view(
            arg_bq,
            e * N_OUT_rt + col,
            KH4,
            K_TILES_MAX,
            kHalves,
        )

    bq_views = [make_bq_view(j) for j in range_constexpr(numAccN)]

    mni_base = n_block_idx * (BN // 16 // 2) + wave * (BN // 64 // 2)
    bscale_views = [
        scale_view(
            arg_bscale,
            e * kbs_per_expert_dw + (mni_base + mw) * kBS_stride_n0_dw,
            K_SCALE_CHUNKS_MAX,
            k0_stride_dw=kBS_stride_k0_dw,
        )
        for mw in range_constexpr(nPairs)
    ]

    frag_tmpl = (
        None
        if const_expr(is_f8_b)
        else bq_views[0][0, 0, 0, 0, None]  # i32<4:1> (16B = 32 fp4)
    )
    # B-scale word template shares the A-scale layout (sc_frag_tmpl).

    def issue_b_value_load(dst, j, half, kt_rt):
        if const_expr(is_f8_b):
            lo = fx.make_rmem_tensor(4, Int32)
            hi = fx.make_rmem_tensor(4, Int32)
            fx.copy(
                b_catom,
                bq_views[j][lane_div_16, lane_mod_16, kt_rt, half, 0, None],
                lo,
            )
            fx.copy(
                b_catom,
                bq_views[j][lane_div_16, lane_mod_16, kt_rt, half, 1, None],
                hi,
            )
            lo_v = fx.memref_load_vec(lo)
            hi_v = fx.memref_load_vec(hi)
            dst.store(lo_v.shuffle(hi_v, list(range(B_NDW))))
        else:
            fx.copy(
                b_catom,
                bq_views[j][lane_div_16, lane_mod_16, kt_rt, half, None],
                dst,
            )

    def issue_bscale_into(bsf, chunk_kt):
        for mw in range_constexpr(nPairs):
            fx.copy(
                sc_copy_atom,
                bscale_views[mw][lane_div_16, lane_mod_16, chunk_kt, None],
                bsf[mw],
            )

    def issue_b_load_into(bqf, bsf, kt_rt):
        for j in range_constexpr(numAccN):
            for half in range_constexpr(kHalves):
                issue_b_value_load(bqf[j][half], j, half, kt_rt)
        if const_expr(bsf is not None):
            issue_bscale_into(bsf, scale_chunk_tile(kt_rt))

    def make_bq_fragments():
        if const_expr(is_f8_b):
            return [
                [fx.make_rmem_tensor(B_NDW, Int32) for _ in range_constexpr(kHalves)]
                for _ in range_constexpr(numAccN)
            ]
        return [
            [fx.make_fragment_like(frag_tmpl) for _ in range_constexpr(kHalves)]
            for _ in range_constexpr(numAccN)
        ]

    def make_scale_fragments(count):
        return [fx.make_fragment_like(sc_frag_tmpl) for _ in range_constexpr(count)]

    def shift_scale_word(scale, kt_rt):
        if const_expr(tilesPerScaleChunk == 1):
            return scale
        scale_shift = (kt_rt % fx.Int32(tilesPerScaleChunk)) * fx.Int32(16)
        return scale.shrui(scale_shift)

    def mfma_cluster(bqf, bsf, sa, kt_rt, interleave=None):
        # opsel (no gate/up split): mni=J//2, in_b=J%2; sa is a per-32-row-chunk list.
        sa = [
            shift_scale_word(sa[sub], kt_rt) for sub in range_constexpr(kScaleSubBlocks)
        ]
        sb_words = [
            shift_scale_word(Vec(bsf[mni].load())[0], kt_rt)
            for mni in range_constexpr(nPairs)
        ]
        for J in range_constexpr(numAccN):
            mni, in_b = J // 2, J % 2
            sb = sb_words[mni]
            if const_expr(is_bm16):
                mma_one_j(
                    J,
                    in_b,
                    sa[0],
                    sb,
                    bqf,
                    a_frags,
                    c_frags,
                    mma_atoms,
                    i0=0,
                    single_rg=True,
                    k_halves=kHalves,
                )
            else:
                for sub in range_constexpr(kScaleSubBlocks):
                    mma_one_j(
                        J,
                        in_b,
                        sa[sub],
                        sb,
                        bqf,
                        a_frags,
                        c_frags,
                        mma_atoms,
                        i0=2 * sub,
                        k_halves=kHalves,
                    )
            if const_expr(interleave is not None and J > 0):
                interleave[J - 1]()
        if const_expr(interleave is not None):
            interleave[numAccN - 1]()

    # C accumulator: register fragments, zeroed then accumulated in place.
    zero4 = fx.full(4, 0.0, Float32)
    c_frags = [
        [fx.make_rmem_tensor(4, Float32) for _ in range_constexpr(numAccN)]
        for _ in range_constexpr(kMChunks)
    ]
    for i in range_constexpr(kMChunks):
        for J in range_constexpr(numAccN):
            c_frags[i][J].store(zero4)

    def _epilog(accm, **kw):
        atomic_bf16_epilog(
            lds_acc_base,
            accm,
            arg_out,
            arg_stids,
            arg_sweights,
            arg_bias,
            e,
            m_row,
            n_block_idx,
            wave,
            lane,
            i32_M,
            BM,
            N_OUT_rt,
            BN=BN,
            use_reduce=use_reduce,
            topk=topk,
            SBM=SBM,
            g2_bf16_lds=g2_bf16_lds,
            route_out_fp8=route_out_fp8,
            route_out_fp4=route_out_fp4,
            g2_defer_weight=g2_defer_weight,
            g2_out_pitch_align=g2_out_pitch_align,
            g2_scale_blk=g2_scale_blk,
            g2_epi_lanes=g2_epi_lanes,
            enable_bias=enable_bias,
            output_n_base=output_n_base,
            output_width=output_width,
            reduce_store_cache_modifier=reduce_store_cache_modifier,
            write_limit=write_limit,
            **kw,
        )

    def load_epilog_ids():
        EPI_LANES = _G2_EPI_LANES if g2_epi_lanes is None else int(g2_epi_lanes)
        EPI_ROWS = 256 // EPI_LANES
        M_REPS = BM // EPI_ROWS
        m_lane = fx.Int32(gpu.thread_id("x")) // EPI_LANES
        stids = flat_buffer_view(
            arg_stids, None, T.i32, align=4, elem_bytes=4, fold=False
        )
        load_i32 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), Int32)
        packed = []
        for mr in range_constexpr(M_REPS):
            sorted_pos = m_row + mr * EPI_ROWS + m_lane
            frag = fx.make_rmem_tensor(1, Int32)
            fx.copy(load_i32, stids[None, sorted_pos], frag)
            packed.append(frag.load()[0])
        return packed

    g2_interleave = const_expr(g2_bf16_lds and not nonatomic and output_width is None)
    g2_prefetch_ids = const_expr(
        g2_prefetch_ids
        and g2_interleave
        and use_reduce
        and route_out_fp8
        and bool(g2_defer_weight)
    )
    prefetched_ids = None
    epi_thunks = [] if const_expr(g2_interleave) else None
    if const_expr(g2_interleave):
        _epilog(c_frags, emit_thunks=epi_thunks)

    if const_expr(nonatomic):
        KT = K_TILES_MAX
        a_all_resident = const_expr((aStages if g2_apre else kStages) >= KT)

        if const_expr(a_all_resident):
            sa = [load_a_scale_tile(fx.Int32(S)) for S in range_constexpr(KT)]
            b = [make_bq_fragments() for _ in range_constexpr(KT)]
            bs = []
            for S in range_constexpr(KT):
                bsf = make_scale_fragments(nPairs)
                issue_bscale_into(bsf, scale_chunk_tile(fx.Int32(S)))
                bs.append(bsf)
            issue_b_load_into(b[0], None, fx.Int32(0))
            gpu.barrier()
            nDsPerTile = kMChunks * kHalves
            nBPerTile = numAccN * kHalves
            nMfmaPerTile = numAccN * kScaleSubBlocks * 2 * kHalves
            nNextB = (KT - 1) * nBPerTile
            for n in range_constexpr(nDsPerTile):
                rocdl.sched_dsrd(2)
                if const_expr(n < nNextB):
                    rocdl.sched_vmem(1)
            for _ in range_constexpr(KT * nMfmaPerTile):
                rocdl.sched_dsrd(2)
                rocdl.sched_mfma(1)
            for S in range_constexpr(KT):
                issue_a_ds_read(fx.Int32(S % aStages))
                if const_expr(S + 1 < KT):
                    issue_b_load_into(b[S + 1], None, fx.Int32(S + 1))
                mfma_cluster(b[S], bs[S], sa[S], fx.Int32(S))
        else:
            sa = [load_a_scale_tile(fx.Int32(S)) for S in range_constexpr(KT)]
            bs = []
            for S in range_constexpr(KT):
                bsf = make_scale_fragments(nPairs)
                issue_bscale_into(bsf, scale_chunk_tile(fx.Int32(S)))
                bs.append(bsf)
            cur_bqf = make_bq_fragments()
            nxt_bqf = make_bq_fragments()
            issue_b_load_into(cur_bqf, None, fx.Int32(0))
            nDsPerTile = kMChunks * kHalves
            nBPerTile = numAccN * kHalves
            nMfmaPerJ = kHalves if is_bm16 else kScaleSubBlocks * 2 * kHalves
            nMfmaPerTile = numAccN * nMfmaPerJ
            rows_per_call = 64 // (KH_TILE_A // 16)
            rows_per_wave = BM // 4
            nA = 1 if rows_per_wave < rows_per_call else rows_per_wave // rows_per_call
            nDsPerGroup = max(1, (nDsPerTile + numAccN - 1) // numAccN)
            nDsGroups = (nDsPerTile + nDsPerGroup - 1) // nDsPerGroup
            nMfmaPerVmem = 4
            nPrologueVmem = kStages * nA + KT * (kScaleSubBlocks + nPairs) + nBPerTile
            nVmem0 = nPrologueVmem + (nBPerTile if const_expr(KT > 1) else 0)
            nVmemPerDs0 = max(1, (nVmem0 + nDsPerTile - 1) // nDsPerTile)
            fenced = -1
            issued = kStages - 1
            for kt in range_constexpr(KT):
                prefetch_a = const_expr(kt + kStages < KT)
                if const_expr(kt > fenced):
                    gpu.barrier()
                    fenced = issued
                if const_expr(kt == 0):
                    for _ in range_constexpr(nDsPerTile):
                        rocdl.sched_vmem(nVmemPerDs0)
                        rocdl.sched_dsrd(1)
                else:
                    nAVmem = nA if const_expr(kt - 1 + kStages < KT) else 0
                    nBVmem = nBPerTile if const_expr(kt + 1 < KT) else 0
                    for _ in range_constexpr(nAVmem + nBVmem):
                        rocdl.sched_mfma(nMfmaPerVmem)
                        rocdl.sched_vmem(1)
                    nMfmaLeft = max(
                        1,
                        (nMfmaPerTile - nMfmaPerVmem * (nAVmem + nBVmem)) // nDsGroups,
                    )
                    for _ in range_constexpr(nDsGroups):
                        rocdl.sched_mfma(nMfmaLeft)
                        rocdl.sched_dsrd(nDsPerGroup)
                if const_expr(kt + 1 < KT):
                    issue_b_load_into(nxt_bqf, None, fx.Int32(kt + 1))
                issue_a_ds_read(fx.Int32(kt % aStages))
                if prefetch_a:
                    if const_expr(a_slot_alias):
                        gpu.barrier()
                        fenced = issued
                    issue_a_load_lds(
                        fx.Int32((kt + kStages) % aStages),
                        fx.Int32(kt + kStages),
                    )
                    issued = kt + kStages
                mfma_cluster(cur_bqf, bs[kt], sa[kt], fx.Int32(kt))
                cur_bqf, nxt_bqf = nxt_bqf, cur_bqf
    else:
        KT = K_TILES_MAX
        for i in range_constexpr(kMChunks):
            for J in range_constexpr(numAccN):
                c_frags[i][J].store(zero4)
        cur_bqf = make_bq_fragments()
        nxt_bqf = make_bq_fragments()
        chunk_of = [kt // tilesPerScaleChunk for kt in range(KT)]
        n_slots = min(2, chunk_of[-1] + 1)
        bsf_slots = [make_scale_fragments(nPairs) for _ in range_constexpr(n_slots)]
        saf_slots = None
        if const_expr(g2_ascale_pf):
            saf_slots = [
                make_scale_fragments(kScaleSubBlocks) for _ in range_constexpr(n_slots)
            ]

        def _ks_issue_ascale(saf, kt_rt):
            sa_t = load_a_scale_tile(kt_rt)
            for sub in range_constexpr(kScaleSubBlocks):
                saf[sub].store(Vec.from_elements([sa_t[sub]], Int32))

        def _ks_issue_scales(kt):
            slot = chunk_of[kt] % n_slots
            issue_bscale_into(bsf_slots[slot], scale_chunk_tile(fx.Int32(kt)))
            if const_expr(g2_ascale_pf):
                _ks_issue_ascale(saf_slots[slot], fx.Int32(kt))

        def _ks_prefetch(kt):
            issue_b_load_into(nxt_bqf, None, fx.Int32(kt))
            if const_expr(kt == 0 or chunk_of[kt] != chunk_of[kt - 1]):
                _ks_issue_scales(kt)

        issue_b_load_into(cur_bqf, None, fx.Int32(0))
        _ks_issue_scales(0)
        rocdl.sched_barrier(0)

        a_all_resident = const_expr((aStages if g2_apre else kStages) >= KT)
        if const_expr(a_all_resident):
            gpu.barrier()

        for kt in range_constexpr(KT):
            kt_rt = fx.Int32(kt)
            cur_bsf = bsf_slots[chunk_of[kt] % n_slots]
            if const_expr(g2_bhoist) and const_expr(kt + 1 < KT):
                _ks_prefetch(kt + 1)
            if const_expr(not a_all_resident):
                gpu.barrier()
            issue_a_ds_read(fx.Int32(kt % aStages))
            if const_expr(not a_all_resident and kt + kStages < KT):
                if const_expr(a_slot_alias):
                    gpu.barrier()  # prefetch rewrites the slot just ds_read
                issue_a_load_lds(
                    fx.Int32((kt + kStages) % aStages), fx.Int32(kt + kStages)
                )
            if const_expr(g2_ascale_pf):
                cur_saf = saf_slots[chunk_of[kt] % n_slots]
                sa = [
                    Vec(cur_saf[sub].load())[0]
                    for sub in range_constexpr(kScaleSubBlocks)
                ]
            else:
                sa = load_a_scale_tile(kt_rt)
            if const_expr(not g2_bhoist) and const_expr(kt + 1 < KT):
                _ks_prefetch(kt + 1)
            _il = epi_thunks if const_expr(kt == KT - 1) else None
            if const_expr(g2_interleave and kt == KT - 1):
                rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
                gpu.barrier()
            rocdl.sched_barrier(0)
            if const_expr(g2_prefetch_ids and kt == KT - 1):
                prefetched_ids = load_epilog_ids()
                rocdl.sched_barrier(0)
            rocdl.s_setprio(1)
            mfma_cluster(cur_bqf, cur_bsf, sa, kt_rt, interleave=_il)
            rocdl.s_setprio(0)
            rocdl.sched_barrier(0)
            cur_bqf, nxt_bqf = nxt_bqf, cur_bqf
    if const_expr(nonatomic and scatter_out_fp4):
        nonatomic_mxfp4_epilog(
            lds_acc_base,
            [[c_frags[i][J].load() for J in range(numAccN)] for i in range(kMChunks)],
            arg_out,
            arg_out_scale,
            m_row,
            n_block_idx,
            wave,
            lane,
            N_OUT_rt,
            BN,
            kMChunks,
        )
    elif const_expr(nonatomic and scatter_lds_pairs):
        # C uses the LDS of the A slots, so all waves must finish their A reads.
        gpu.barrier()
        nonatomic_bf16_epilog_lds_pairs(
            [[c_frags[i][J].load() for J in range(numAccN)] for i in range(kMChunks)],
            lds_base_i32,
            arg_out,
            m_row,
            n_block_idx,
            wave,
            lane,
            N_OUT_rt,
            BM,
            BN,
            kMChunks,
        )
    elif const_expr(nonatomic):
        nonatomic_bf16_epilog(
            [[c_frags[i][J].load() for J in range(numAccN)] for i in range(kMChunks)],
            arg_out,
            m_row,
            n_block_idx,
            wave,
            lane,
            N_OUT_rt,
            BN,
            kMChunks,
            arg_bias=arg_bias,
            expert_id=e,
            enable_bias=enable_bias,
        )
    elif const_expr(g2_interleave):
        rocdl.s_waitcnt(lgkmcnt=0)
        gpu.barrier()
        _epilog(None, lds_ready=True, prefetched_ids=prefetched_ids)
    else:
        _epilog(
            [[c_frags[i][J].load() for J in range(numAccN)] for i in range(kMChunks)]
        )


# ---- Atomic bf16 epilogue (shared store path; gemm2 down-proj) ----
def atomic_bf16_epilog(
    lds_acc_base,
    accm,
    arg_out,
    arg_stids,
    arg_sweights,
    arg_bias,
    expert_id,
    m_row,
    n_block_idx,
    wave,
    lane,
    i32_M,
    BM,
    N_OUT,
    *,
    BN=256,
    use_reduce=False,
    topk=1,
    SBM=None,
    g2_bf16_lds=False,
    route_out_fp8=False,
    route_out_fp4=False,
    g2_defer_weight=0,
    g2_out_pitch_align=0,
    g2_scale_blk=8,
    g2_epi_lanes=None,
    emit_thunks=None,
    lds_ready=False,
    enable_bias=False,
    prefetched_ids=None,
    output_n_base=0,
    output_width=None,
    reduce_store_cache_modifier=None,
    write_limit=None,
):
    if SBM is None:
        SBM = BM
    EPI_LANES = _G2_EPI_LANES if g2_epi_lanes is None else int(g2_epi_lanes)
    EPI_ROWS = 256 // EPI_LANES
    M_REPS = BM // EPI_ROWS
    ROUTE_VEC = BN // EPI_LANES
    # fp4 route rows reuse the fp8 route-out path: packed e2m1 values, same e8m0 blocks.
    route_out_q = route_out_fp8 or route_out_fp4
    if const_expr(use_reduce and route_out_q):
        assert BM % EPI_ROWS == 0, (EPI_LANES, EPI_ROWS, BM)
        assert ROUTE_VEC % 4 == 0, (EPI_LANES, BN, ROUTE_VEC)
        assert not route_out_fp4 or ROUTE_VEC % 8 == 0, (EPI_LANES, BN, ROUTE_VEC)
        assert g2_scale_blk in (ROUTE_VEC, 2 * ROUTE_VEC, 4 * ROUTE_VEC), (
            EPI_LANES,
            ROUTE_VEC,
            g2_scale_blk,
        )
    bf16_src = const_expr(bool(g2_bf16_lds) and bool(route_out_q))
    numAccN = (BN // 4) // 16  # 16-column MFMA subblocks per wave
    lane_div_16 = lane // 16
    lane_mod_16 = lane % 16
    lds_base_fptr = lds_typed_ptr(lds_acc_base, T.f32)
    lds_base_bf16 = (
        lds_typed_ptr(lds_acc_base, T.bf16, align=2)
        if const_expr(g2_bf16_lds)
        else None
    )

    tx_i32 = fx.Int32(gpu.thread_id("x"))
    m_lane = tx_i32 // EPI_LANES
    n_lane = tx_i32 % EPI_LANES
    if reduce_store_cache_modifier is not None and (
        not use_reduce or route_out_q or enable_bias or g2_defer_weight
    ):
        raise ValueError("custom BF16 store policies require unweighted reduce output")
    output_width = N_OUT if const_expr(output_width is None) else fx.Int32(output_width)
    val_width = (
        _udiv(output_width, fx.Int32(2)) if const_expr(route_out_fp4) else output_width
    )
    output_n_base = fx.Int32(output_n_base)
    store_vec = 8 if reduce_store_cache_modifier is not None else 2
    store_group_n = EPI_LANES * store_vec
    col_start = n_lane * store_vec
    wave_n = BN // 4

    def flat_buffer(arg, elem_ty, align):
        ptr = global_typed_ptr(arg, elem_ty, align=align)
        view = fx.Tensor(fx.make_view(ptr, fx.make_layout((1, 1), (1, 1))))
        return fx.rocdl.make_buffer_tensor(view, max_size=True)

    stids = flat_buffer(arg_stids, T.i32, 4)
    sweights = flat_buffer(arg_sweights, T.f32, 4)
    bias_f32 = None
    if const_expr(enable_bias):
        bias_f32 = flat_buffer(arg_bias, T.f32, 4)
    out_bf16 = flat_buffer(arg_out, T.bf16, 4)
    out_bf16_ptr = global_typed_ptr(arg_out, T.bf16, align=2)
    out_i8_ptr = global_typed_ptr(arg_out, T.i8, align=1)

    load_i32 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), Int32)
    load_f32 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), Float32)
    atomic_bf16x2 = fx.make_copy_atom(fx.rocdl.BufferAtomicPkAdd(BFloat16), BFloat16)
    reduce_bf16x8 = (
        fx.make_copy_atom(
            fx.rocdl.BufferCopy128b(reduce_store_cache_modifier), BFloat16
        )
        if reduce_store_cache_modifier is not None
        else None
    )

    def load_scalar(atom, src, index, elem_ty):
        frag = fx.make_rmem_tensor(1, elem_ty)
        fx.copy(atom, src[None, index], frag)
        return frag.load()[0]

    def load_bias(col):
        return load_scalar(
            load_f32,
            bias_f32,
            expert_id * N_OUT + col,
            Float32,
        )

    defer_w = bool(g2_defer_weight)

    # Prefetch sorted_token_ids / sorted_weights (invariant); latency overlaps stores+barriers.
    packed = [] if const_expr(prefetched_ids is None) else prefetched_ids
    weight = []
    for mr in range_constexpr(M_REPS):
        sorted_pos = m_row + mr * EPI_ROWS + m_lane
        if const_expr(prefetched_ids is None):
            packed.append(load_scalar(load_i32, stids, sorted_pos, Int32))
        if const_expr(not defer_w):
            weight.append(load_scalar(load_f32, sweights, sorted_pos, Float32))

    if const_expr(not lds_ready):
        if const_expr(emit_thunks is None):
            gpu.barrier()
        if const_expr(g2_bf16_lds):

            def _write_i(i, only_j=None):
                row_base = fx.Int32(i * 16) + lane_div_16 * 4
                w_row = (
                    None
                    if const_expr(defer_w)
                    else [
                        load_scalar(load_f32, sweights, m_row + row_base + v, Float32)
                        for v in range_constexpr(4)
                    ]
                )
                for J in range_constexpr(numAccN):
                    if const_expr(only_j is not None and J != only_j):
                        continue
                    col = wave * wave_n + J * 16 + lane_mod_16
                    vec = (
                        Vec(accm[i][J].load())
                        if const_expr(emit_thunks is not None)
                        else Vec(accm[i][J])
                    )

                    def _scaled(v, vec=vec):
                        f = fx.Float32(vec[v])
                        return f if const_expr(defer_w) else f * fx.Float32(w_row[v])

                    for v0 in range_constexpr(0, 4, 2):
                        pk = Vec.from_elements(
                            [_scaled(v0), _scaled(v0 + 1)], Float32
                        ).to(BFloat16)
                        for h in range_constexpr(2):
                            lds_base_bf16[(row_base + v0 + h) * BN + col] = pk[h]

            if const_expr(emit_thunks is not None):
                for J in range_constexpr(numAccN):
                    emit_thunks.append(
                        lambda J=J: [_write_i(i, J) for i in range_constexpr(BM // 16)]
                    )
            else:
                for i in range_constexpr(BM // 16):
                    _write_i(i)
        else:
            for i in range_constexpr(BM // 16):
                row_base = fx.Int32(i * 16) + lane_div_16 * 4
                for J in range_constexpr(numAccN):
                    col = wave * wave_n + J * 16 + lane_mod_16
                    vec = Vec(accm[i][J])
                    for v in range_constexpr(4):
                        idx = (row_base + v) * BN + col
                        lds_base_fptr[idx] = fx.Float32(vec[v])
        if const_expr(emit_thunks is not None):
            return
        gpu.barrier()

    def store_one_mr(mr):
        row_in_block = fx.Int32(mr * EPI_ROWS) + m_lane
        token_id = packed[mr] & fx.Int32(0x00FFFFFF)
        if const_expr(use_reduce):
            # reduce out_row can reach tokens*topk (large-M) so compute the element base in i64 (atomic i32 path byte-identical).
            out_row = fx.Int64(token_id * fx.Int32(topk) + (packed[mr] >> fx.Int32(24)))
            if const_expr(route_out_q):
                row_pitch = val_width + _udiv(output_width, fx.Int32(g2_scale_blk))
                if const_expr(g2_out_pitch_align > 0):
                    al = fx.Int32(g2_out_pitch_align)
                    row_pitch = ((row_pitch + al - fx.Int32(1)) // al) * al
                row_base_addr = out_row * fx.Int64(row_pitch)
            else:
                row_base_addr = out_row * fx.Int64(output_width) + fx.Int64(
                    n_block_idx * BN + col_start - output_n_base
                )
        else:
            out_row = token_id
            row_base_addr = out_row * N_OUT + n_block_idx * BN + col_start
        if const_expr(use_reduce and route_out_q):
            route_vec = ROUTE_VEC
            route_group_n = EPI_LANES * route_vec
            n_rg = (BN + route_group_n - 1) // route_group_n
            for rg in range_constexpr(n_rg):
                col_lane8 = rg * route_group_n + n_lane * fx.Int32(route_vec)

                def store_route_group(col_lane8, rg=rg):
                    global_col = n_block_idx * BN + col_lane8
                    output_col = global_col - output_n_base
                    bvals = []
                    vals = []
                    for q in range_constexpr(route_vec):
                        idx_q = row_in_block * BN + col_lane8 + fx.Int32(q)
                        if const_expr(bf16_src):
                            bval = lds_base_bf16[idx_q]
                            if const_expr(enable_bias):
                                bias_val = load_bias(global_col + q)
                                if const_expr(not defer_w):
                                    bias_val = bias_val * weight[mr]
                                bval = (fx.Float32(bval) + bias_val).to(BFloat16)
                            bvals.append(bval)
                        elif const_expr(g2_bf16_lds):
                            val = fx.Float32(lds_base_bf16[idx_q])
                            if const_expr(enable_bias):
                                bias_val = load_bias(global_col + q)
                                if const_expr(not defer_w):
                                    bias_val = bias_val * weight[mr]
                                val = val + bias_val
                            vals.append(val)
                        elif const_expr(defer_w):
                            val = fx.Float32(lds_base_fptr[idx_q])
                            if const_expr(enable_bias):
                                val = val + load_bias(global_col + q)
                            vals.append(val)
                        else:
                            val = fx.Float32(lds_base_fptr[idx_q])
                            if const_expr(enable_bias):
                                val = val + load_bias(global_col + q)
                            vals.append(val * weight[mr])
                    if const_expr(bf16_src):
                        msk = fx.full([2], 0x7FFF, Int16)
                        acc = None
                        for h in range_constexpr(route_vec // 2):
                            p = (
                                Vec.from_elements(
                                    [bvals[2 * h], bvals[2 * h + 1]], BFloat16
                                ).bitcast(Int16)
                                & msk
                            )
                            acc = p if h == 0 else Vec(_arith.maxui(_raw(acc), _raw(p)))
                        a0, a1 = fx.Int32(acc[0]), fx.Int32(acc[1])
                        amax_bits = (a0 > a1).select(a0, a1) << fx.Int32(16)
                    else:
                        local_max = fabs_f32(vals[0])
                        for q in range_constexpr(1, route_vec):
                            local_max = local_max.maximumf(fabs_f32(vals[q]))
                        amax_bits = fx.Int32(_raw(local_max).bitcast(T.i32))
                    if const_expr(g2_scale_blk == route_vec):
                        pass
                    elif const_expr(g2_scale_blk == 2 * route_vec):
                        amax_bits = _inline_dpp_pair_amax(amax_bits)
                    elif const_expr(g2_scale_blk == 4 * route_vec):
                        amax_bits = _inline_dpp_quad_amax(amax_bits)
                    ax_e = (amax_bits >> fx.Int32(23)) & fx.Int32(0xFF)
                    e8m0 = ax_e - fx.Int32(
                        _FP4_E8M0_SHIFT
                        if const_expr(route_out_fp4)
                        else _FP8_E8M0_SHIFT
                    )
                    e8m0 = (e8m0 < fx.Int32(1)).select(fx.Int32(1), e8m0)
                    e8m0 = (amax_bits == fx.Int32(0)).select(fx.Int32(0), e8m0)
                    block_scale = (amax_bits == fx.Int32(0)).select(
                        fx.Float32(1.0),
                        fx.Float32(_raw(e8m0 << fx.Int32(23)).bitcast(T.f32)),
                    )
                    bs_raw = _raw(block_scale)
                    pk_ty = T.vec(2, T.i16)

                    def pk_seed():
                        return _raw(fx.full([2], 0, fx.Int16))

                    words = []
                    if const_expr(route_out_fp4):
                        for d in range_constexpr(route_vec // 8):
                            w = _raw(fx.Int32(0))
                            for h in range_constexpr(4):
                                e = 8 * d + 2 * h
                                if const_expr(bf16_src):
                                    src2 = Vec.from_elements(
                                        [bvals[e], bvals[e + 1]], BFloat16
                                    )
                                    w = rocdl.cvt_scalef32_pk_fp4_bf16(
                                        T.i32, w, _raw(src2), bs_raw, h
                                    )
                                else:
                                    w = rocdl.cvt_scalef32_pk_fp4_f32(
                                        T.i32,
                                        w,
                                        _raw(vals[e]),
                                        _raw(vals[e + 1]),
                                        bs_raw,
                                        h,
                                    )
                            words.append(Vec.from_elements([fx.Int32(w)], Int32))
                    for d in range_constexpr(0 if route_out_fp4 else route_vec // 4):
                        w = pk_seed()
                        for h in range_constexpr(2):
                            e = 4 * d + 2 * h
                            if const_expr(bf16_src):
                                src2 = Vec.from_elements(
                                    [bvals[e], bvals[e + 1]], BFloat16
                                )
                                w = rocdl.cvt_scalef32_pk_fp8_bf16(
                                    pk_ty, w, _raw(src2), bs_raw, h
                                )
                            else:
                                w = rocdl.cvt_scalef32_pk_fp8_f32(
                                    pk_ty,
                                    w,
                                    _raw(vals[e]),
                                    _raw(vals[e + 1]),
                                    bs_raw,
                                    h,
                                )
                        words.append(w)
                    emit_stores(output_col, words, e8m0)

                def emit_stores(output_col, words, e8m0, rg=rg):
                    row_val_off = row_base_addr + fx.Int64(
                        _udiv(output_col, fx.Int32(2))
                        if const_expr(route_out_fp4)
                        else output_col
                    )
                    for d in range_constexpr(len(words)):
                        fx.ptr_store(
                            Vec(words[d]).bitcast(Int8),
                            out_i8_ptr + (row_val_off + fx.Int64(4 * d)),
                        )
                    scale_off = (
                        row_base_addr
                        + fx.Int64(val_width)
                        + fx.Int64(_udiv(output_col, fx.Int32(g2_scale_blk)))
                    )
                    fx.ptr_store(e8m0.to(Int8), out_i8_ptr + scale_off)

                @flyc.jit
                def store_route_group_if_valid(col_lane8):
                    if col_lane8 < fx.Int32(BN):
                        store_route_group(col_lane8)

                store_route_group_if_valid(col_lane8)
        elif const_expr(reduce_store_cache_modifier is not None):
            for s in range_constexpr(BN // store_group_n):
                idx0 = row_in_block * BN + col_start + s * store_group_n
                if const_expr(g2_bf16_lds):
                    pk = Vec(
                        lds_vec_load(
                            lds_acc_base,
                            idx0 * 2,
                            Vec.make_type(store_vec, BFloat16),
                            BFloat16,
                            align=16,
                        )
                    )
                else:
                    values = Vec(
                        lds_vec_load(
                            lds_acc_base,
                            idx0 * 4,
                            Vec.make_type(store_vec, Float32),
                            Float32,
                            align=16,
                        )
                    )
                    pk = Vec.from_elements(
                        [
                            fx.Float32(values[i]) * weight[mr]
                            for i in range_constexpr(8)
                        ],
                        Float32,
                    ).to(BFloat16)
                out_off = row_base_addr + fx.Int64(s * store_group_n)
                out_frag = fx.make_rmem_tensor(store_vec, BFloat16)
                out_frag.store(pk)
                fx.copy(reduce_bf16x8, out_frag, out_bf16[None, out_off])
        else:
            for s in range_constexpr(BN // store_group_n):
                if const_expr(g2_bf16_lds):
                    pk = lds_pre[mr][s]
                    if const_expr(enable_bias):
                        bias_col = n_block_idx * BN + col_start + s * store_group_n
                        bias0 = load_bias(bias_col)
                        bias1 = load_bias(bias_col + 1)
                        if const_expr(not defer_w):
                            bias0 = bias0 * weight[mr]
                            bias1 = bias1 * weight[mr]
                        pk = Vec.from_elements(
                            [
                                fx.Float32(pk[0]) + bias0,
                                fx.Float32(pk[1]) + bias1,
                            ],
                            Float32,
                        ).to(BFloat16)
                else:
                    v2 = lds_pre[mr][s]
                    v0 = fx.Float32(v2[0])
                    v1 = fx.Float32(v2[1])
                    if const_expr(enable_bias):
                        bias_col = n_block_idx * BN + col_start + s * store_group_n
                        v0 = v0 + load_bias(bias_col)
                        v1 = v1 + load_bias(bias_col + 1)
                    if const_expr(defer_w):
                        pk = Vec.from_elements([v0, v1], Float32).to(BFloat16)
                    else:
                        pk = Vec.from_elements(
                            [v0 * weight[mr], v1 * weight[mr]], Float32
                        ).to(BFloat16)
                out_frag = fx.make_rmem_tensor(store_vec, BFloat16)
                out_frag.store(pk)
                out_off = row_base_addr + fx.Int64(s * store_group_n)
                if const_expr(use_reduce):
                    fx.ptr_store(pk, out_bf16_ptr + out_off)
                else:
                    fx.copy(atomic_bf16x2, out_frag, out_bf16[None, out_off])

    def lds_pk_load(mr, s):
        # adjacent ee=0,1 contiguous -> one 2-wide load.
        idx0 = (fx.Int32(mr * EPI_ROWS) + m_lane) * BN + col_start + s * store_group_n
        if const_expr(g2_bf16_lds):
            return Vec(
                lds_vec_load(
                    lds_acc_base,
                    idx0 * 2,
                    Vec.make_type(store_vec, BFloat16),
                    BFloat16,
                    align=4,
                )
            )
        return Vec(
            lds_vec_load(
                lds_acc_base,
                idx0 * 4,
                Vec.make_type(store_vec, Float32),
                Float32,
                align=8,
            )
        )

    # Read every row group's C from LDS before the per-row validity branches, so
    # the LDS latency overlaps instead of serializing read -> wait -> store per row.
    lds_pre = None
    if const_expr(
        not (use_reduce and route_out_q) and reduce_store_cache_modifier is None
    ):
        lds_pre = [
            [lds_pk_load(mr, s) for s in range_constexpr(BN // store_group_n)]
            for mr in range_constexpr(M_REPS)
        ]

    if const_expr(prefetched_ids is not None or (use_reduce and route_out_q)):
        rocdl.s_waitcnt(vmcnt=0)

    for mr in range_constexpr(M_REPS):
        token_id = packed[mr] & fx.Int32(0x00FFFFFF)
        route_slot = packed[mr] >> fx.Int32(24)

        @flyc.jit
        def store_if_valid(token_id, route_slot, mr):
            token_limit = i32_M if const_expr(write_limit is None) else write_limit
            valid = token_id < token_limit
            if const_expr(use_reduce):
                valid = valid & (route_slot < fx.Int32(topk))
            if valid:
                store_one_mr(mr)

        store_if_valid(token_id, route_slot, mr)


def nonatomic_bf16_epilog(
    accm,
    arg_out,
    m_row,
    n_block_idx,
    wave,
    lane,
    N_OUT,
    BN,
    kMChunks,
    arg_bias=None,
    expert_id=None,
    enable_bias=False,
):
    numAccN = (BN // 4) // 16
    row_base = m_row + (lane // 16) * 4
    gn_base = n_block_idx * BN + wave * (BN // 4) + (lane % 16)
    out_ptr = global_typed_ptr(arg_out, T.bf16, align=2) + (
        fx.Int64(row_base) * fx.Int64(N_OUT) + fx.Int64(gn_base)
    )
    bias = None
    if const_expr(enable_bias):
        bias_ptr = global_typed_ptr(arg_bias, T.f32) + (
            fx.Int64(expert_id) * fx.Int64(N_OUT) + fx.Int64(gn_base)
        )
        bias = [
            fx.Float32(bias_ptr[fx.Int32(J * 16)]) for J in range_constexpr(numAccN)
        ]
    for i in range_constexpr(kMChunks):
        for J in range_constexpr(numAccN):
            vec = Vec(accm[i][J])
            for v in range_constexpr(4):
                val = vec[v]
                if const_expr(enable_bias):
                    val = fx.Float32(val) + bias[J]
                bf = Vec.from_elements([val], Float32).to(BFloat16)
                out_ptr[fx.Int32(i * 16 + v) * N_OUT + J * 16] = bf[0]


# Pad of each LDS row-pair line, in dwords. It puts the row pairs of one
# ds_write_b32 16 banks apart.
SCATTER_PAIR_PAD_DW = 8


def scatter_lds_pairs_bytes(BM, BN):
    """LDS bytes of the row-pair staged [BM, BN] bf16 C tile."""
    return (BM // 2) * (BN + SCATTER_PAIR_PAD_DW) * 4


def nonatomic_bf16_epilog_lds_pairs(
    accm,
    lds_c_base_i32,
    arg_out,
    m_row,
    n_block_idx,
    wave,
    lane,
    N_OUT,
    BM,
    BN,
    kMChunks,
):
    """Scatter epilogue for bf16 rows that writes C through LDS (``_ldspa``).

    Each dword in LDS holds the bf16 values of rows 2rp and 2rp+1 of one column.
    Each thread then reads 8 columns of one row pair and writes two 16-byte
    non-temporal row chunks, in place of 2-byte stores per element.
    """
    numAccN = (BN // 4) // 16
    pitch_dw = BN + SCATTER_PAIR_PAD_DW
    c_i32 = lds_typed_ptr(lds_c_base_i32, T.i32, align=4)
    rp_base = (lane // 16) * 2
    col_base = wave * (BN // 4) + (lane % 16)
    for i in range_constexpr(kMChunks):
        for J in range_constexpr(numAccN):
            vec = Vec(accm[i][J])
            for h in range_constexpr(2):
                pk = Vec.from_elements([vec[2 * h], vec[2 * h + 1]], Float32).to(
                    BFloat16
                )
                c_i32[
                    (rp_base + fx.Int32(i * 8 + h)) * pitch_dw + col_base + J * 16
                ] = pk.bitcast(Int32)[0]
    gpu.barrier()

    lanes_per_rp = BN // 8
    rp_per_pass = 256 // lanes_per_rp
    tx = fx.Int32(gpu.thread_id("x"))
    rp_in = tx // lanes_per_rp
    c8 = (tx % lanes_per_rp) * 8
    # The buffer base is the first tile element, so the lane offsets stay small.
    tile_addr = fx.Int64(arg_out) + (
        fx.Int64(m_row) * fx.Int64(N_OUT) + fx.Int64(n_block_idx * BN)
    ) * fx.Int64(2)
    out_tile = flat_buffer_view(
        tile_addr, None, T.bf16, align=16, elem_bytes=2, fold=False
    )
    st_nt = fx.make_copy_atom(fx.rocdl.BufferCopy128b(2), BFloat16)
    m_lo = fx.Int32(0xFFFF)
    m_hi = fx.Int32(-65536)
    for p in range_constexpr(BM // 2 // rp_per_pass):
        rp = rp_in + fx.Int32(p * rp_per_pass)
        base_b = (rp * pitch_dw + c8) * 4
        d = []
        for q in range_constexpr(2):
            v = Vec(
                lds_vec_load(
                    lds_c_base_i32,
                    base_b + q * 16,
                    Vec.make_type(4, Int32),
                    Int32,
                    align=16,
                )
            )
            d.extend([v[j] for j in range_constexpr(4)])
        even = [
            (d[2 * j] & m_lo) | (d[2 * j + 1] << fx.Int32(16))
            for j in range_constexpr(4)
        ]
        odd = [
            fx.Int32(fx.Uint32(d[2 * j]) >> fx.Uint32(16)) | (d[2 * j + 1] & m_hi)
            for j in range_constexpr(4)
        ]
        for r_off, words in ((0, even), (1, odd)):
            row = rp * fx.Int32(2) + fx.Int32(r_off)
            frag = fx.make_rmem_tensor(8, BFloat16)
            frag.store(Vec.from_elements(words, Int32).bitcast(BFloat16))
            fx.copy(st_nt, frag, out_tile[None, row * N_OUT + c8])


def nonatomic_mxfp4_epilog(
    lds_acc_base,
    accm,
    arg_out_q,
    arg_out_scale,
    m_row,
    n_block_idx,
    wave,
    lane,
    N_OUT,
    BN,
    kMChunks,
):
    """Scatter epilog with MXFP4 output: q [max_sorted, N/2] + e8m0 [max_sorted, N/32], unweighted.

    fp32 C is staged through LDS (aliases the A slots) so each lane reads 8 contiguous
    columns; a lane quad owns one 32-column scale block.
    """
    assert BN % 128 == 0, f"mxfp4 scatter epilog needs BN % 128 == 0, got {BN}"
    numAccN = (BN // 4) // 16
    wave_n = BN // 4
    lds_base_fptr = lds_typed_ptr(lds_acc_base, T.f32)
    # C aliases the A slots: every wave must be done ds_reading A before C lands.
    gpu.barrier()
    for i in range_constexpr(kMChunks):
        row_base = fx.Int32(i * 16) + (lane // 16) * 4
        for J in range_constexpr(numAccN):
            col = wave * wave_n + J * 16 + lane % 16
            vec = Vec(accm[i][J])
            for v in range_constexpr(4):
                lds_base_fptr[(row_base + v) * BN + col] = fx.Float32(vec[v])
    gpu.barrier()

    NBLK = BN // 32
    tx_i32 = fx.Int32(gpu.thread_id("x"))
    m_lane = tx_i32 // 16
    n_lane = tx_i32 % 16
    wave_grp = n_lane // 4
    kk = n_lane % 4
    out_q = flat_buffer_view(arg_out_q, None, T.i32, align=4, elem_bytes=4, fold=False)
    store_q_nt = fx.make_copy_atom(fx.rocdl.BufferCopy32b(2), Int32)
    out_scale_ptr = global_typed_ptr(arg_out_scale, T.i8, align=1)
    q_row0 = fx.Int64(m_row + m_lane) * fx.Int64(_udiv(N_OUT, fx.Int32(8)))
    s_row0 = fx.Int64(m_row + m_lane) * fx.Int64(_udiv(N_OUT, fx.Int32(32)))
    blocks = [(mr, half) for mr in range(kMChunks) for half in range(NBLK // 4)]

    def issue_load(mr, half):
        group = wave_grp + half * 4
        col0 = group * 32 + kk * 8
        idx = (fx.Int32(mr * 16) + m_lane) * BN + col0
        v0 = Vec(lds_vec_load(lds_acc_base, idx * 4, T.vec(4, T.f32), T.f32, align=16))
        v1 = Vec(
            lds_vec_load(lds_acc_base, (idx + 4) * 4, T.vec(4, T.f32), T.f32, align=16)
        )
        return (
            [fx.Float32(v0[e]) for e in range(4)]
            + [fx.Float32(v1[e]) for e in range(4)],
            group,
            col0,
        )

    r_next = issue_load(*blocks[0])
    for bi in range_constexpr(len(blocks)):
        mr, _half = blocks[bi]
        r, group, col0 = r_next
        if const_expr(bi + 1 < len(blocks)):
            r_next = issue_load(*blocks[bi + 1])
        local_max = fabs_f32(r[0])
        for e in range_constexpr(1, 8):
            local_max = local_max.maximumf(fabs_f32(r[e]))
        amax_bits = _inline_dpp_quad_amax(fx.Int32(_raw(local_max).bitcast(T.i32)))
        e8m0, qscale = _e8m0_from_amax(amax_bits.bitcast(Float32))
        packed = _raw(fx.Int32(0))
        for h in range_constexpr(4):
            packed = rocdl.cvt_scalef32_pk_fp4_f32(
                T.i32, packed, _raw(r[2 * h]), _raw(r[2 * h + 1]), _raw(qscale), h
            )
        global_col = n_block_idx * BN + col0
        q_idx = (
            q_row0
            + fx.Int64(mr * 16) * fx.Int64(_udiv(N_OUT, fx.Int32(8)))
            + fx.Int64(global_col // 8)
        )
        q_frag = fx.make_rmem_tensor(1, Int32)
        q_frag.store(Vec.from_elements([packed], Int32))
        fx.copy(store_q_nt, q_frag, out_q[None, q_idx])
        s_off = (
            s_row0
            + fx.Int64(mr * 16) * fx.Int64(_udiv(N_OUT, fx.Int32(32)))
            + fx.Int64(n_block_idx * NBLK + group)
        )

        @flyc.jit
        def store_scale_if_leader(kk, e8m0, s_off):
            if kk == fx.Int32(0):
                fx.ptr_store(e8m0.to(Int8), out_scale_ptr + s_off)

        store_scale_if_leader(kk, e8m0, s_off)


from flydsl.expr.typing import Int8, T

from aiter.jit.utils.chip_info import get_cu_num

from aiter.ops.flydsl.kernels.mxfp4_gemm_common import _udiv
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled as run_compiled



def _norm_sbm(SBM, BM):
    """Resolve SBM (sort_block_m): None -> SBM==BM."""
    return BM if SBM is None else SBM


def _active_m_blocks_upper_bound(M_logical, topk, NE, BM, SBM):
    """Host-side upper bound for non-persistent GEMM2 M tiles."""
    routes = M_logical * topk
    active_experts = min(routes, NE)
    sort_blocks = (routes + active_experts * (SBM - 1) + SBM - 1) // SBM
    return sort_blocks * (SBM // BM)


def _validate_v2_gemm2_dtypes(a_dtype: str, b_dtype: str) -> None:
    if (a_dtype, b_dtype) not in {
        ("fp4", "fp4"),
        ("fp8", "fp4"),
        ("fp8", "fp8"),
    }:
        raise AssertionError(f"unsupported v2 GEMM2 dtype pair {(a_dtype, b_dtype)!r}")


# ---- gemm2 (down-proj) compile ----
def _spart_output_tile_index(block_1d_id, M0, N0, group_num, m01, nmajor=False):
    """ck_tile GemmSpatiallyLocalTilePartitioner::GetOutputTileIndex: 1D block id -> spatially-local (m_block_idx, n_block_idx). block_1d_id/M0 runtime; N0/group_num/m01 compile-time."""
    gn = fx.Int32(group_num)
    n0 = fx.Int32(N0)
    m01c = fx.Int32(m01)

    # group_size = ceil(M0*N0 / GroupNum); big_group_num = GroupNum - (group_size*GroupNum - M0*N0)
    mn = M0 * n0
    group_size = _udiv(mn + gn - fx.Int32(1), gn)
    big_group_num = gn - (group_size * gn - mn)

    group_id_y = _udiv(block_1d_id, gn)
    group_id_x = block_1d_id - group_id_y * gn

    # remap = group_id_x <= big_group_num ? gx*gs + gy : gx*gs + big - gx + gy
    remap_a = group_id_x * group_size + group_id_y
    remap_b = group_id_x * group_size + big_group_num - group_id_x + group_id_y
    remap = (group_id_x <= big_group_num).select(remap_a, remap_b)

    if nmajor:
        if m01 != 1:
            raise AssertionError("nmajor requires m01==1")
        idx_N0 = _udiv(remap, M0)
        return remap - idx_N0 * M0, idx_N0

    idx_M0 = _udiv(remap, n0)
    idx_N0 = remap - idx_M0 * n0

    # M0_tmp = M0 / M01 ; M0_mod_M01 = M0 - M0_tmp*M01 ; M01_adapt = (idx_M0 < M0 - M0_mod) ? M01 : M0_mod
    M0_tmp = _udiv(M0, m01c)
    M0_mod = M0 - M0_tmp * m01c
    M01_adapt = (idx_M0 < (M0 - M0_mod)).select(m01c, M0_mod)

    idx_M00 = _udiv(idx_M0, m01c)
    idx_M01 = idx_M0 - idx_M00 * m01c
    idx_local = idx_N0 + idx_M01 * n0

    N_out = _udiv(idx_local, M01_adapt)
    loc_mod = idx_local - N_out * M01_adapt

    m_block_idx = loc_mod + idx_M00 * m01c
    n_block_idx = N_out
    return m_block_idx, n_block_idx


def _flat_persistent_tile(pid, bound):
    nxcd = fx.Int32(8)
    xc = fx.Int32(fx.Uint32(pid) % fx.Uint32(nxcd))
    xr = fx.Int32(fx.Uint32(bound) % fx.Uint32(nxcd))
    return xc * _udiv(bound, nxcd) + fx.min(xc, xr) + _udiv(pid, nxcd)


def _pick_epi_lanes(BM, BN, route_out_fp8, g2_scale_blk, nthreads=256):
    if not route_out_fp8:
        return None
    order = (32, 16, 8) if BN >= 512 else (16, 8, 32)
    for lanes in order:
        epi_rows = nthreads // lanes
        route_vec = BN // lanes
        if BM % epi_rows or BN % lanes or route_vec % 4:
            continue
        if g2_scale_blk in (route_vec, 2 * route_vec, 4 * route_vec):
            return lanes
    return None


def compile_gemm2_a4w4_port(
    BM=32,
    BN=256,
    BK=256,
    use_nt=False,
    HIDDEN_MAX=8192,
    epilog="atomic",
    INTER_MAX=8192,
    a_dtype="fp4",
    b_dtype="fp4",
    topk=1,
    SBM=None,
    persist=False,
    cu_num=0,
    g2_bhoist=None,
    g2_ascale_pf=None,
    g2_spart=None,
    g2_bf16_lds=None,
    out_dtype="bf16",
    enable_bias=False,
    g2_prefetch_ids=False,
    _composition=None,
    _reduce_store_cache_modifier=None,
    _input_row_resolver=None,
    _output_n_range=None,
    use_valid_token_count=False,
    g2_scatter_lds_pairs=False,
):
    """Compile gemm2 a4w4 down-proj; epilog 'atomic' (weighted atomic-fadd) or 'reduce' (store into out[token_id*topk+slot]). INTER_MAX must equal the runtime inter_dim (unrolled K-loop); SBM None -> SBM==BM byte-identical."""
    SBM = _norm_sbm(SBM, BM)
    if BM not in (16, 32, 64, 128) or epilog not in ("atomic", "reduce", "scatter"):
        raise AssertionError(
            f"mxfp4_moe_gemm2 supports only (BM in {{16,32,64,128}}, "
            f"epilog in {{'atomic','reduce','scatter'}}); "
            f"got (BM={BM}, epilog={epilog})"
        )
    if BN not in (128, 256, 512) or BK not in (128, 256):
        raise AssertionError(
            "mxfp4_moe_gemm2 supports only "
            f"(BN in {{128,256,512}}, BK in {{128,256}}); got (BN={BN}, BK={BK})"
        )
    if SBM % BM != 0:
        raise AssertionError(f"SBM ({SBM}) must be a multiple of BM ({BM})")
    if _composition is None and _input_row_resolver is not None:
        raise ValueError("an input row resolver requires a composition")
    if _reduce_store_cache_modifier is not None and _composition is None:
        raise ValueError("a custom reduce-store cache policy requires a composition")
    use_reduce = epilog == "reduce"
    use_scatter = epilog == "scatter"
    if use_scatter and BM != 128:
        raise AssertionError(f"epilog='scatter' supports only BM=128 (got BM={BM})")
    if use_scatter and _composition is not None:
        raise ValueError("epilog='scatter' does not support a composition")
    # Composed tiles have no count pointer; their cumsum argument is a placeholder.
    use_valid_token_count = bool(
        use_valid_token_count and epilog == "atomic" and _composition is None
    )
    out_dtype = str(out_dtype).strip().lower()
    if out_dtype not in ("bf16", "fp8", "fp4"):
        raise AssertionError(
            f"out_dtype must be 'bf16', 'fp8' or 'fp4', got {out_dtype!r}"
        )
    route_out_fp8 = out_dtype == "fp8"
    if route_out_fp8 and not use_reduce:
        raise AssertionError("out_dtype='fp8' is supported only with epilog='reduce'")
    scatter_out_fp4 = out_dtype == "fp4" and use_scatter
    # MXFP4 route rows: the fp8 route-out epilogue with packed e2m1 values.
    route_out_fp4 = out_dtype == "fp4" and use_reduce
    if out_dtype == "fp4" and not (use_scatter or use_reduce):
        raise AssertionError("out_dtype='fp4' requires epilog='scatter' or 'reduce'")
    if scatter_out_fp4 and BN not in (128, 256):
        # fp32 C staging is BM*BN*4 bytes of LDS; BN=512 would need 256KB.
        raise AssertionError(
            f"out_dtype='fp4' supports only BN in (128, 256), got {BN}"
        )
    compact_route = _output_n_range is not None
    if compact_route:
        if not route_out_fp8:
            raise ValueError("weighted compact routes require FP8 reduce output")
        g2_defer_weight = False
        g2_out_pitch_align = 0
        g2_scale_blk = 8
    elif route_out_fp8 or route_out_fp4:
        from .mxfp4_gemm_common import FP8OUT_PITCH_ALIGN, FP8OUT_SCALE_BLK

        g2_defer_weight = True
        g2_out_pitch_align = FP8OUT_PITCH_ALIGN
        g2_scale_blk = FP8OUT_SCALE_BLK
    else:
        g2_defer_weight = False
        g2_out_pitch_align = 0
        g2_scale_blk = 8
    if g2_bhoist is None:
        g2_bhoist = os.environ.get("MXFP4_G2_BHOIST", "1") == "1"
    g2_bhoist = bool(g2_bhoist)
    if g2_ascale_pf is None:
        g2_ascale_pf = os.environ.get("MXFP4_G2_ASCALE_PF", "1") == "1"
    g2_ascale_pf = bool(g2_ascale_pf)
    if g2_spart is None:
        g2_spart = int(os.environ.get("MXFP4_G2_SPART", "402"))
    g2_spart = int(g2_spart)
    g2_group_num = g2_spart // 100 if g2_spart > 0 else 0
    g2_m01 = g2_spart % 100 if g2_spart > 0 else 0
    if g2_spart > 0 and (g2_group_num < 1 or g2_m01 < 1):
        raise AssertionError(
            f"g2_spart={g2_spart} must encode GroupNum>=1,M01>=1 as GroupNum*100+M01 (e.g. 402)"
        )
    _validate_v2_gemm2_dtypes(a_dtype, b_dtype)
    assert INTER_MAX % BK == 0, f"INTER_MAX must be a multiple of {BK}, got {INTER_MAX}"
    is_f8 = a_dtype == "fp8"
    if g2_bf16_lds is None:
        g2_bf16_lds = os.environ.get("MXFP4_G2_BF16_LDS", "1") == "1"
    g2_bf16_lds = bool(g2_bf16_lds)
    g2_prefetch_ids = bool(g2_prefetch_ids and g2_bf16_lds)
    KH_TILE_A = BK // (1 if is_f8 else 2)  # A LDS K-tile bytes (fp8 256, fp4 128)
    slot_bytes = BM * KH_TILE_A
    if use_scatter:
        aStages = 3
        # fp4 out stages fp32 C in LDS (aliasing the A slots) for the block-32 quant.
        c_lds_bytes = BM * BN * 4 if scatter_out_fp4 else 0
    else:
        c_lds_bytes = BM * BN * (2 if g2_bf16_lds else 4)
        # aStages must exceed kStages: the K-loop ds_reads slot kt%aStages then
        # prefetches kt+kStages into (kt+kStages)%aStages, so equal counts make that
        # DMA rewrite the slot being read (cross-wave: waves DMA their own rows but
        # ds_read all BM rows). Only bump to 3 when the C region already covers it,
        # so lds_bytes and occupancy are unchanged; otherwise keep 2 and let
        # a_slot_alias fence the prefetch instead.
        aStages = 3 if (not g2_bf16_lds or 3 * slot_bytes <= c_lds_bytes) else 2
    a_slot_alias = aStages <= kStages
    lds_bytes = max(c_lds_bytes, aStages * slot_bytes)
    # _ldspa: the bf16 scatter epilogue writes C through LDS with 16-byte nt stores.
    g2_scatter_lds_pairs = bool(g2_scatter_lds_pairs)
    if g2_scatter_lds_pairs:
        if not use_scatter or scatter_out_fp4 or enable_bias:
            raise AssertionError(
                "g2_scatter_lds_pairs (_ldspa) needs epilog='scatter', bf16 output and no bias"
            )
        lds_bytes = max(lds_bytes, scatter_lds_pairs_bytes(BM, BN))
    K_TILES_RT_MAX = INTER_MAX // BK
    g2_apre = aStages >= K_TILES_RT_MAX
    a_preload = min(aStages, K_TILES_RT_MAX) if g2_apre else kStages
    # N_OUT = model_dim/hidden is runtime; HIDDEN_MAX is a compile/cache bucket
    # so different runtime hidden sizes can reuse one compiled launcher.
    assert (
        HIDDEN_MAX % BN == 0
    ), f"HIDDEN_MAX must be a multiple of {BN}, got {HIDDEN_MAX}"
    if _output_n_range is None:
        output_n_base = 0
        output_width = None
        output_range_tag = ""
    else:
        output_n_base, output_n_end = _output_n_range
        if (
            output_n_base < 0
            or output_n_end > HIDDEN_MAX
            or output_n_base >= output_n_end
            or output_n_base % BN
            or output_n_end % BN
        ):
            raise ValueError(
                f"invalid output N range {_output_n_range} for "
                f"HIDDEN_MAX={HIDDEN_MAX}, BN={BN}"
            )
        if _composition is None:
            raise ValueError("output N range requires a composition")
        output_width = output_n_end - output_n_base
        output_range_tag = f"_nr{output_n_base}x{output_n_end}"

    # Kernel-name tags empty on the default so its name/IR stays byte-identical (each variant distinct).
    atag = "_a8" if is_f8 else ""
    btag = "_w8" if b_dtype == "fp8" else ""
    if use_scatter:
        etag = "scatter"
    elif use_reduce:
        etag = f"reduce_tk{topk}"
    else:
        etag = "atomic"
    sbm_tag = "" if SBM == BM else f"_sbm{SBM}"
    shared_scale_tag = "_shared_scale" if BM < 32 and SBM != BM else ""
    persist_flat = use_scatter
    persist = bool(persist or persist_flat)
    if persist and cu_num <= 0:
        raise AssertionError(f"persist=True requires cu_num>0, got {cu_num}")
    if persist and is_f8 and not persist_flat:
        # fp8-A gemm2 persist is a known-broken F2 combo (cos=0 at large M); fail fast.
        raise AssertionError(
            "a8w4/fp8-A gemm2 persist is not supported (known-broken F2 path: cos=0 at large M). "
            "Use persist only with a_dtype='fp4', or run a8w4 with persist=False."
        )
    if persist_flat:
        persist_tag = f"_pflat_cu{cu_num}"
    elif persist:
        persist_tag = f"_persist_cu{cu_num}"
    else:
        persist_tag = ""
    bh_tag = "_bhoist" if g2_bhoist else ""
    apf_tag = "_apf" if g2_ascale_pf else ""
    spart_tag = f"_spart{g2_group_num}x{g2_m01}" if g2_spart > 0 else ""
    bf16lds_tag = "_bf16lds" if g2_bf16_lds else ""
    noil_tag = "_noil" if g2_bf16_lds and compact_route else ""
    dw_tag = "_dw" if g2_defer_weight else ""
    pitch_tag = (
        f"_pa{g2_out_pitch_align}"
        if ((route_out_fp8 or route_out_fp4) and g2_out_pitch_align)
        else ""
    )
    sblk_tag = (
        f"_sblk{g2_scale_blk}"
        if ((route_out_fp8 or route_out_fp4) and g2_scale_blk != 8)
        else ""
    )
    out_tag = "_fp8out" if route_out_fp8 else ("_f4out" if out_dtype == "fp4" else "")
    compact_tag = "_weighted_compact_s8" if compact_route else ""
    route_guard_tag = "_routeguard" if use_reduce else ""
    valid_tokens_tag = "_valid_tokens" if use_valid_token_count else ""
    tile_tag = "" if (BN, BK) == (256, 256) else f"_bn{BN}_bk{BK}"
    bias_tag = "_bias" if enable_bias else ""
    ldspa_tag = "_ldspa" if g2_scatter_lds_pairs else ""
    g2_epi_lanes = _pick_epi_lanes(BM, BN, route_out_fp8 or route_out_fp4, g2_scale_blk)
    tag = f"hmax{HIDDEN_MAX}_imax{INTER_MAX}_bm{BM}{tile_tag}{'_nt' if use_nt else ''}_{etag}{atag}{btag}{sbm_tag}{shared_scale_tag}{persist_tag}{bh_tag}{apf_tag}{spart_tag}{bf16lds_tag}{noil_tag}{dw_tag}{pitch_tag}{sblk_tag}{out_tag}{compact_tag}{bias_tag}{output_range_tag}{ldspa_tag}_v2_biasabi7{route_guard_tag}"
    name = f"gemm2_a4w4_port_{tag}{valid_tokens_tag}" + (
        "_idpf" if g2_prefetch_ids else ""
    )

    @fx.struct
    class SharedStorage:
        buf: fx.Array[Int8, lds_bytes, 16]

    def resolve_input_rows(arg_stids, i32_M, m_row, wave, lane):
        lanes_per_row = KH_TILE_A // 16
        rows_per_call = 64 // lanes_per_row
        rows_per_wave = BM // 4
        if rows_per_wave < rows_per_call:
            gather_base_row = (wave % fx.Int32(BM // rows_per_call)) * rows_per_call
            n_row_groups = 1
        else:
            gather_base_row = wave * rows_per_wave
            n_row_groups = rows_per_wave // rows_per_call
        lane_row = lane // lanes_per_row
        rows = []
        for g in range_constexpr(n_row_groups):
            local_row = gather_base_row + g * rows_per_call + lane_row
            packed = global_typed_ptr(arg_stids, T.i32)[m_row + local_row]
            rows.append(_input_row_resolver(packed, i32_M))
        return rows

    @flyc.jit
    def _gemm2_kernel_body(
        arg_aq,
        arg_ascale,
        arg_bq,
        arg_bscale,
        arg_eids,
        arg_cumsum,
        arg_stids,
        arg_sweights,
        arg_bias,
        arg_out,
        arg_out_scale,
        bx_i32,
        lane,
        wave,
        i32_M,
        i32_max_m_blocks,
        i32_inter,
        i32_hidden,
        i32_grid_blocks,
        lds,
        mn_idx=None,
        resolved_input_rows=(),
    ):
        if const_expr(use_scatter):
            i32_inter = fx.Int32(INTER_MAX)
            i32_hidden = fx.Int32(HIDDEN_MAX)
        num_n_blocks = _udiv(i32_hidden, BN)
        k_bytes = _udiv(i32_inter, 1 if is_f8 else 2)
        aq_rows = (
            fx.Int64(i32_M) * fx.Int64(topk)
            if len(resolved_input_rows) > 0
            else fx.Int64(i32_max_m_blocks) * fx.Int64(BM)
        )
        aq_num = aq_rows * fx.Int64(k_bytes)
        lds_base_i32 = fx.Int32(fx.ptrtoint(lds.buf.ptr))

        def issue_all_a_loads(m_row0):
            for slot in range_constexpr(a_preload):
                issue_a_load_lds_dt(
                    arg_aq,
                    aq_num,
                    lds_base_i32,
                    slot,
                    slot,
                    m_row0,
                    wave,
                    lane,
                    is_f8,
                    KH_TILE_A,
                    k_bytes,
                    BM=BM,
                    resolved_rows=resolved_input_rows,
                )

        # Keep capacity for addressing and scheduling. Only atomic writes use
        # the EP valid token count, read on device on every Graph replay.
        write_limit = i32_M
        if const_expr(use_valid_token_count):
            valid_tokens = global_typed_ptr(arg_cumsum, T.i32)[1]
            write_limit = (valid_tokens < i32_M).select(valid_tokens, i32_M)

        def run_unit(unit_bx, mn_idx=None):
            gemm2_body_v2(
                lds_base_i32,
                arg_ascale,
                arg_bq,
                arg_bscale,
                arg_eids,
                arg_stids,
                arg_sweights,
                arg_bias,
                i32_M,
                i32_max_m_blocks,
                arg_out,
                unit_bx,
                lane,
                wave,
                arg_aq,
                i32_inter,
                i32_hidden,
                BM=BM,
                BN=BN,
                BK=BK,
                use_nt=use_nt,
                INTER_MAX=INTER_MAX,
                aStages=aStages,
                a_slot_alias=a_slot_alias,
                a_dtype=a_dtype,
                b_dtype=b_dtype,
                use_reduce=use_reduce,
                topk=topk,
                SBM=SBM,
                g2_bhoist=g2_bhoist,
                g2_ascale_pf=g2_ascale_pf,
                g2_bf16_lds=g2_bf16_lds,
                g2_defer_weight=g2_defer_weight,
                g2_out_pitch_align=g2_out_pitch_align,
                g2_scale_blk=g2_scale_blk,
                route_out_fp8=route_out_fp8,
                route_out_fp4=route_out_fp4,
                g2_epi_lanes=g2_epi_lanes,
                g2_apre=g2_apre,
                enable_bias=enable_bias,
                nonatomic=use_scatter,
                scatter_out_fp4=scatter_out_fp4,
                scatter_lds_pairs=g2_scatter_lds_pairs,
                arg_out_scale=arg_out_scale,
                g2_prefetch_ids=g2_prefetch_ids,
                mn_idx=mn_idx,
                reduce_store_cache_modifier=_reduce_store_cache_modifier,
                resolved_input_rows=resolved_input_rows,
                output_n_base=output_n_base,
                output_width=output_width,
                write_limit=write_limit,
            )

        if const_expr(mn_idx is not None):
            issue_all_a_loads(mn_idx[0] * fx.Int32(BM))
            rocdl.sched_barrier(0)
            run_unit(fx.Int32(0), mn_idx=mn_idx)
        elif const_expr(persist_flat):
            cumsum0 = global_typed_ptr(arg_cumsum, T.i32)[0]
            bound = _udiv(cumsum0, BM) * num_n_blocks
            grid_nb = fx.Int32(gpu.grid_dim.x)
            if bx_i32 < bound:
                unit_bx = _flat_persistent_tile(bx_i32, bound)
                issue_all_a_loads(_udiv(unit_bx, num_n_blocks) * fx.Int32(BM))
                rocdl.sched_barrier(0)
                run_unit(unit_bx)
            for iv in range(bx_i32 + grid_nb, bound, gpu.grid_dim.x):
                gpu.barrier()
                unit_bx = _flat_persistent_tile(fx.Int32(iv), bound)
                issue_all_a_loads(_udiv(unit_bx, num_n_blocks) * fx.Int32(BM))
                rocdl.sched_barrier(0)
                run_unit(unit_bx)
        elif const_expr(not persist and g2_spart <= 0):
            # One-shot naive linear block->(m,n): issue A->LDS before the cumsum load (latency overlap).
            issue_all_a_loads(_udiv(bx_i32, num_n_blocks) * fx.Int32(BM))
            rocdl.sched_barrier(0)

            cumsum0 = global_typed_ptr(arg_cumsum, T.i32)[0]
            total_m_blocks = _udiv(cumsum0, BM)
            bound = total_m_blocks * fx.Int32(num_n_blocks)

            if fx.Int32(bx_i32) < bound:
                run_unit(bx_i32)
        elif const_expr(not persist):
            # One-shot with spatial-partitioner remap (g2_spart>0): needs M0=total_m_blocks so cumsum is read FIRST.
            cumsum0 = global_typed_ptr(arg_cumsum, T.i32)[0]
            total_m_blocks = _udiv(cumsum0, BM)
            bound = total_m_blocks * fx.Int32(num_n_blocks)

            if fx.Int32(bx_i32) < bound:
                m_block_idx, n_block_idx = _spart_output_tile_index(
                    bx_i32,
                    total_m_blocks,
                    num_n_blocks,
                    g2_group_num,
                    g2_m01,
                )
                unit_bx = m_block_idx * fx.Int32(num_n_blocks) + n_block_idx
                issue_all_a_loads(m_block_idx * fx.Int32(BM))
                rocdl.sched_barrier(0)
                run_unit(unit_bx, mn_idx=(m_block_idx, n_block_idx))
        else:
            # Persistent-m: fixed cu_num*num_n_blocks grid; each block grid-strides m-tiles by cu_num (aiter `_persist`).
            m_tile0 = _udiv(bx_i32, num_n_blocks)
            n_block = bx_i32 - m_tile0 * fx.Int32(num_n_blocks)
            c_stride = fx.Int32(cu_num)

            cumsum0 = global_typed_ptr(arg_cumsum, T.i32)[0]
            total_m_blocks = _udiv(cumsum0, BM)
            # ceil((total_m_blocks - m_tile0) / cu_num), clamped to 0 when m_tile0 >= total_m_blocks.
            diff = total_m_blocks - m_tile0
            rem = (diff > fx.Int32(0)).select(diff, fx.Int32(0))
            n_iters = _udiv(rem + c_stride - fx.Int32(1), c_stride)
            for _it in range(
                fx.Int32(0),
                n_iters,
                fx.Int32(1),
            ):
                m_block = m_tile0 + fx.Int32(_it) * c_stride
                unit_bx = m_block * fx.Int32(num_n_blocks) + n_block
                gpu.barrier()  # persist: separate prev-iter epilog C-slab LDS reads from this iter's A-load into the shared LDS union
                issue_all_a_loads(m_block * fx.Int32(BM))
                rocdl.sched_barrier(0)
                if fx.Int32(m_block) < total_m_blocks:
                    run_unit(unit_bx)

    @flyc.jit
    def _gemm2_tile(
        arg_aq,
        arg_ascale,
        arg_bq,
        arg_bscale,
        arg_eids,
        arg_stids,
        arg_sweights,
        arg_bias,
        arg_out,
        m_block_idx,
        n_block_idx,
        lane,
        wave,
        i32_M,
        i32_max_m_blocks,
        i32_inter,
        i32_hidden,
        lds,
    ):
        m_row = m_block_idx * fx.Int32(BM)
        resolved_rows = (
            ()
            if _input_row_resolver is None
            else resolve_input_rows(arg_stids, i32_M, m_row, wave, lane)
        )
        _gemm2_kernel_body(
            arg_aq,
            arg_ascale,
            arg_bq,
            arg_bscale,
            arg_eids,
            arg_stids,
            arg_stids,
            arg_sweights,
            arg_bias,
            arg_out,
            arg_out,
            fx.Int32(0),
            lane,
            wave,
            i32_M,
            i32_max_m_blocks,
            i32_inter,
            i32_hidden,
            fx.Int32(0),
            lds,
            mn_idx=(m_block_idx, n_block_idx),
            resolved_input_rows=resolved_rows,
        )

    if _composition is not None:
        launch_gemm2 = _composition(
            module_name=name,
            emit_gemm2_tile=_gemm2_tile,
            shared_storage=SharedStorage,
        )
        if BM == 16:
            launch_gemm2.compile_hints["llvm_options"] = {"enable-post-misched": False}
        if is_f8:
            launch_gemm2.compile_hints.setdefault("llvm_options", {})[
                "greedy-reverse-local-assignment"
            ] = True
        return launch_gemm2

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def gemm2_kernel(
        arg_aq: fx.Int64,
        arg_ascale: fx.Int64,
        arg_bq: fx.Int64,
        arg_bscale: fx.Int64,
        arg_eids: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_stids: fx.Int64,
        arg_sweights: fx.Int64,
        arg_bias: fx.Int64,
        i32_M: fx.Int32,
        i32_max_m_blocks: fx.Int32,
        i32_inter: fx.Int32,
        i32_hidden: fx.Int32,
        arg_out: fx.Int64,
        arg_out_scale: fx.Int64,  # e8m0 scales for out_dtype='fp4' scatter; unused otherwise
        i32_grid_blocks: fx.Int32,
    ):
        tx = gpu.thread_id("x")
        bx = gpu.block_id("x")
        tx_i32 = fx.Int32(tx)
        bx_i32 = fx.Int32(bx)
        lane = tx_i32 % 64
        wave = rocdl.readfirstlane(T.i32, tx_i32 // 64)
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        _gemm2_kernel_body(
            arg_aq,
            arg_ascale,
            arg_bq,
            arg_bscale,
            arg_eids,
            arg_cumsum,
            arg_stids,
            arg_sweights,
            arg_bias,
            arg_out,
            arg_out_scale,
            bx_i32,
            lane,
            wave,
            i32_M,
            i32_max_m_blocks,
            i32_inter,
            i32_hidden,
            i32_grid_blocks,
            lds,
        )

    @flyc.jit
    def launch_gemm2(
        arg_aq: fx.Int64,
        arg_ascale: fx.Int64,
        arg_bq: fx.Int64,
        arg_bscale: fx.Int64,
        arg_eids: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_stids: fx.Int64,
        arg_sweights: fx.Int64,
        arg_bias: fx.Int64,
        i32_M: fx.Int32,
        i32_max_m_blocks: fx.Int32,
        i32_grid_blocks: fx.Int32,
        i32_inter: fx.Int32,
        i32_hidden: fx.Int32,
        arg_out: fx.Int64,
        arg_out_scale: fx.Int64,
        stream: fx.Stream,
    ):
        # i32_max_m_blocks sizes buffer resources; i32_grid_blocks bounds the launch to real m-blocks.
        num_n_blocks = fx.Int32(fx.Uint32(i32_hidden) // fx.Uint32(BN))
        if const_expr(persist_flat):
            total_work = i32_max_m_blocks * num_n_blocks
            grid_x = (total_work > fx.Int32(4 * cu_num)).select(
                fx.Int32(cu_num), total_work
            )
        else:
            grid_x = i32_grid_blocks * num_n_blocks
        gemm2_kernel(
            arg_aq,
            arg_ascale,
            arg_bq,
            arg_bscale,
            arg_eids,
            arg_cumsum,
            arg_stids,
            arg_sweights,
            arg_bias,
            i32_M,
            i32_max_m_blocks,
            i32_inter,
            i32_hidden,
            arg_out,
            arg_out_scale,
            i32_grid_blocks,
        ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)

    if is_f8:
        # a8w4 stage 2: reverse local assignment (see mxfp4_gemm1.py), new LLVM only.
        launch_gemm2.compile_hints.setdefault("llvm_options", {})[
            "greedy-reverse-local-assignment"
        ] = True
    return launch_gemm2


# ---- stage 2 of the decode buckets ----
# A block holds at most MAX_TOKENS (16) valid rows, so only its first 16-row MFMA group carries output. A wave
# computes that group against NI 16-column tiles of its expert's down weights over a run of whole 256-K scale chunks,
# with the weights, the intermediate and both scales loaded straight into registers, all issued before the first
# MFMA. The NWK waves of a workgroup split K and sum their partials in LDS in a fixed order; the weighted sums go
# to `out` with packed bf16 atomics, as gemm2_body_v2 does. A CU's vector loads complete in order at a fixed rate,
# lanes masked by out-of-range offsets included, so at bucket 1 (amask 3, cus) the token's intermediate is
# gathered with three loads and the tiles are spread so that every CU streams about the same lines.


def _s2d_chunks(kc, nwk):
    """The 256-K scale chunks of each wave along K, as even as whole chunks allow."""
    base, extra = divmod(kc, nwk)
    runs, c = [], 0
    for w in range(nwk):
        n = base + (1 if w < extra else 0)
        runs.append(range(c, c + n))
        c += n
    return runs


def compile_stage2_decode(NI, NWK, model_dim, inter_dim, experts, nt, amask, stride, rows=16, cus=0, preload=True):
    N, K = model_dim, inter_dim
    KB = K // 2  # bytes of one MXFP4 row
    KC = K // 256  # 256-K scale chunks (64 dwords per 32 rows or columns each)
    BN = 16 * NI
    n_tiles = N // BN
    # a tile of NI > 1 must start on a 32-column scale pair
    assert (NI == 1 or NI % 2 == 0) and N % 32 == 0 and N % BN == 0 and K % 256 == 0 and 1 <= NWK <= KC
    runs = _s2d_chunks(KC, NWK)
    # amask 3 gathers the block's first `rows` rows: a load holds spi 128-K steps of them, one scale load spi chunks
    spi = 16 // rows
    assert amask != 3 or (16 % rows == 0 and all(len(run) <= spi for run in runs))
    # cus: workgroup bx runs on CU bx mod cus; workgroups bx and bx + cus take the tiles 2 c, 2 c + 1 of one block,
    # and when the tiles past the first 2 cus fit as 8-column halves into the next cus workgroups, those take them,
    # so that no CU streams a third whole tile (else the workgroups past 2 cus take whole tiles)
    assert not cus or (NI == 1 and NWK == 1 and amask == 3)
    cpol = 2 if nt else 0
    pairs = (NI + 1) // 2
    part_bytes = NI * 64 * 16
    lds_bytes = NWK * part_bytes if NWK > 1 else 16
    name = (
        f"stage2_decode_n{N}_k{K}_ni{NI}_kw{NWK}"
        + ("_nt" if nt else "")
        + (f"_am{amask}" if amask else "")
        + (f"_r{rows}" if amask == 3 else "")
        + ("_stride" if stride else "")
        + (f"_pair{cus}" if cus else "")
    )

    @fx.struct
    class SharedStorage:
        buf: fx.Array[Int8, lds_bytes, 16]

    # the arguments in the order the kernel needs them: the first 16 dwords are preloaded into SGPRs
    @flyc.kernel(name=name, known_block_size=[64 * NWK, 1, 1])
    def kernel(
        arg_cumsum: fx.Int64,
        arg_eids: fx.Int64,
        arg_bq: fx.Int64,
        arg_bscale: fx.Int64,
        arg_stids: fx.Int64,
        arg_sweights: fx.Int64,
        i32_M: fx.Int32,
        i32_grid_m: fx.Int32,
        arg_aq: fx.Int64,
        arg_ascale: fx.Int64,
        arg_out: fx.Int64,
    ):
        tx = fx.Int32(fx.thread_idx.x)
        bx = fx.Int32(fx.block_idx.x)
        lane = tx % 64
        q = lane // 16
        r = lane % 16
        unit_id = bx
        if const_expr(cus):
            # a CU's two workgroups read one 32-column scale pair and one block's intermediate: the second one's
            # lines hit in the CU's L1
            unit_id = (bx < fx.Int32(2 * cus)).select((bx % cus) * 2 + bx // cus, bx)
        m_first = _udiv(unit_id, n_tiles)
        tile = unit_id - m_first * n_tiles
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        lds_base = fx.Int32(fx.ptrtoint(lds.buf.ptr))
        cs_rsrc = buffer_ops.create_buffer_resource_from_addr(arg_cumsum, num_records_bytes=8)
        e_rsrc = buffer_ops.create_buffer_resource_from_addr(arg_eids)
        nblocks = fx.Int32(buffer_ops.buffer_load(cs_rsrc, fx.Int32(0), vec_width=1, is_scalar=True)) >> 5

        def unit(m_block, e, tile, half=None):
            """Block m_block's (expert e's) 16-column tile, or with half its 8 columns [8 half, +8)."""
            row0 = m_block * 32
            st_rsrc = buffer_ops.create_buffer_resource_from_addr(arg_stids)
            sw_rsrc = buffer_ops.create_buffer_resource_from_addr(arg_sweights)
            sid = fx.Int32(buffer_ops.buffer_load(st_rsrc, row0 + r, vec_width=1, dtype=fx.Int32))
            wgt = fx.Float32(buffer_ops.buffer_load(sw_rsrc, row0 + r, vec_width=1, dtype=fx.Float32))

            def row_token():
                token = sid & fx.Int32(0x00FFFFFF)
                return token, token < i32_M

            if const_expr(amask != 3):
                token, valid = row_token()
            b_rsrc = buffer_ops.create_buffer_resource_from_addr(arg_bq, num_records_bytes=experts * N * KB)
            bs_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_bscale, **({"num_records_bytes": experts * N * (K // 32)} if cus else {})
            )
            # the block's first 16 rows and their scale chunks, so that the lanes of padding rows read nothing
            a_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_aq + fx.Int64(row0) * KB, num_records_bytes=16 * KB
            )
            as_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_ascale + fx.Int64(m_block) * (KC * 256), num_records_bytes=KC * 256
            )
            n_row = e * N + tile * BN  # first weight row (output column) of the tile, over all experts
            b_lane = q * 64 + r * 4  # dwords: column r, K bytes [16 q, +16) of a 1 KB (16 x 128-K) block
            a_lane = r * (KB // 4) + q * 4  # dwords: row r, the same K bytes of a 64-byte row step
            # amask 1: the rows of valid tokens; 2: the first M rows, where a block's tokens sit (no wait on the ids);
            # 3: the first `rows` rows, gathered (gather_a)
            a_mask = None if const_expr(amask in (0, 3)) else (valid if const_expr(amask == 1) else r < i32_M)
            # NI = 1 takes one half of a 32-column scale pair: move its bytes (h, h + 2) down to (0, 2)
            b_shift = (tile % 2) * 8 if const_expr(NI == 1) else None

            def load_a(c, aq, asc, mask):
                for k in range_constexpr(2):
                    s = 2 * c + k
                    aq[s] = buffer_ops.buffer_load(
                        a_rsrc, a_lane, vec_width=4, dtype=fx.Int32, mask=mask, soffset_bytes=s * 64
                    )
                asc[c] = buffer_ops.buffer_load(
                    as_rsrc, lane, vec_width=1, dtype=fx.Int32, mask=mask, soffset_bytes=c * 256
                )

            def gather_a(run):
                """The run's x operands and e8m0 of the block's first `rows` rows in a few loads instead of a masked
                one per step: lane ((j, row) * 4 + q) holds step j's K bytes [16 q, +16) of the row, or chunk j's
                e8m0 dword of the MFMA lane (q, row)."""
                nst = 2 * len(run)
                g_step = lane // (4 * rows)
                g_row = (lane // 4) % rows
                g_q = lane % 4
                codes = []
                for j in range_constexpr((nst + spi - 1) // spi):
                    sl = g_step + j * spi
                    codes.append(buffer_ops.buffer_load(
                        a_rsrc, g_row * (KB // 4) + sl * 16 + g_q * 4, vec_width=4, dtype=fx.Int32,
                        mask=sl < nst if const_expr((j + 1) * spi > nst) else None, soffset_bytes=run[0] * 128,
                    ))  # fmt: skip
                scales = buffer_ops.buffer_load(
                    as_rsrc, g_step * 64 + g_q * 16 + g_row, vec_width=1, dtype=fx.Int32,
                    mask=g_step < len(run) if const_expr(len(run) < spi) else None, soffset_bytes=run[0] * 256,
                )  # fmt: skip
                return codes, scales

            def spread_a(run, codes, scales, aq, asc):
                """Each MFMA lane's x operand and e8m0 from the gathered loads. Rows past `rows` repeat the last one:
                a row only feeds its own output column, which the epilogue drops unless it holds a token."""
                src = (fx.min(r, fx.Int32(rows - 1)) if const_expr(rows > 1) else 0) * 4 + q
                for i, c in enumerate(run):
                    asc[c] = fx.Int32(rocdl.ds_bpermute(T.i32, (src + i * 4 * rows) * 4, scales))
                    for k in range_constexpr(2):
                        j, sj = divmod(2 * i + k, spi)
                        v = Vec(codes[j])
                        idx = (src + sj * 4 * rows) * 4
                        aq[2 * c + k] = Vec.from_elements(
                            [fx.Int32(rocdl.ds_bpermute(T.i32, idx, v[d])) for d in range_constexpr(4)], fx.Int32
                        )

            def half_loads(c, raw, sraw):
                """An 8-column unit's loads of chunk c: lane (q, 8 j + i) of code load c holds step 2 c + j's K bytes
                [16 q, +16) of column 8 half + i, and of scale load h chunk 2 h + j's dword of the MFMA lane
                (q, 8 half + i)."""
                u_j = r // 8
                u_col = half * 8 + r % 8
                raw[c] = buffer_ops.buffer_load(
                    b_rsrc, q * 64 + u_col * 4 + u_j * 256, vec_width=4, dtype=fx.Int32, cache_modifier=cpol,
                    soffset_bytes=n_row * KB + c * 2048,
                )  # fmt: skip
                if const_expr(c % 2 == 0):
                    sraw[c // 2] = buffer_ops.buffer_load(
                        bs_rsrc, q * 16 + u_col + u_j * 64, vec_width=1, dtype=fx.Int32,
                        mask=u_j == 0 if const_expr(c + 1 == KC) else None,
                        soffset_bytes=((n_row // 32) * KC + c) * 256,
                    )  # fmt: skip

            def upper(v, j):
                """Lane (q, i) takes lane (q, i + 8 j): step (chunk) j of an 8-column unit's load in its MFMA rows."""
                if const_expr(j == 0):
                    return v
                return fx.Int32(fx.rocdl.update_dpp(T.i32, v.ir_value(), v.ir_value(), 0x128, 0xF, 0xF, False))

            def wave_partial(w, half=None):
                acc = [Vec.filled(4, 0.0, Float32) for _ in range_constexpr(NI)]
                bq, aq, bsc, asc = {}, {}, {}, {}
                raw, sraw = {}, {}
                if const_expr(amask == 3):
                    # older than the weight loads, so that they land first
                    gathered = gather_a(runs[w])
                    rocdl.sched_barrier(0)
                for c in runs[w]:
                    if const_expr(half is not None):
                        half_loads(c, raw, sraw)
                        rocdl.sched_barrier(0)
                        continue
                    for k in range_constexpr(2):
                        s = 2 * c + k
                        for ni in range_constexpr(NI):
                            bq[ni, s] = buffer_ops.buffer_load(
                                b_rsrc, b_lane, vec_width=4, dtype=fx.Int32, cache_modifier=cpol,
                                soffset_bytes=(n_row + ni * 16) * KB + s * 1024,
                            )  # fmt: skip
                    for p in range_constexpr(pairs):
                        bsc[p, c] = buffer_ops.buffer_load(
                            bs_rsrc, lane, vec_width=1, dtype=fx.Int32,
                            soffset_bytes=((n_row // 32 + p) * KC + c) * 256,
                        )  # fmt: skip
                    if const_expr(amask in (0, 2)):
                        load_a(c, aq, asc, a_mask)
                    if const_expr(amask == 3):
                        # in chunk order, so that each chunk's MFMAs wait only for its own loads
                        rocdl.sched_barrier(0)
                if const_expr(amask == 1):
                    # the A loads wait for the row ids: behind every weight load, which do not
                    rocdl.sched_barrier(0)
                    for c in runs[w]:
                        load_a(c, aq, asc, a_mask)
                # every load in flight before the first MFMA waits on one
                rocdl.sched_barrier(0)
                if const_expr(amask == 3):
                    # while the weights are in flight, so that no MFMA waits on a permute
                    spread_a(runs[w], *gathered, aq, asc)
                    rocdl.sched_barrier(0)
                for c in runs[w]:
                    if const_expr(half is not None):
                        bsc[0, c] = upper(fx.Int32(sraw[c // 2]), c % 2)
                        for k in range_constexpr(2):
                            v = Vec(raw[c])
                            bq[0, 2 * c + k] = Vec.from_elements([upper(fx.Int32(v[d]), k) for d in range_constexpr(4)],
                                                                 fx.Int32)  # fmt: skip
                    sa = fx.Int32(asc[c])
                    sb = [fx.Int32(bsc[p, c]) for p in range_constexpr(pairs)]
                    if const_expr(NI == 1):
                        sb = [sb[0].shrui(b_shift)]
                    for k in range_constexpr(2):
                        s = 2 * c + k
                        for ni in range_constexpr(NI):
                            acc[ni] = rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                                T.vec(4, T.f32),
                                [bq[ni, s], aq[s], acc[ni], 4, 4, 2 * k + ni % 2, sb[ni // 2], 2 * k, sa],
                            )
                    if const_expr(amask == 3):
                        rocdl.sched_barrier(0)
                return acc

            def epilogue(acc, half=None):
                if const_expr(amask == 3):
                    # its wait on the row ids stays behind the weight loads
                    tok, ok = row_token()
                else:
                    tok, ok = token, valid
                if const_expr(half is not None):
                    # an 8-column unit's MFMA rows 0-7 are the lanes q < 2
                    ok = ok & (q < fx.Int32(2))
                out_rsrc = buffer_ops.create_buffer_resource_from_addr(arg_out, num_records_bytes=i32_M * (N * 2))
                for ni in range_constexpr(NI):
                    v = Vec(acc[ni])
                    off = (tok * N + tile * BN + ni * 16 + q * 4) * 2
                    if const_expr(half is not None):
                        off = off + half * 16
                    for h in range_constexpr(2):
                        pk = Vec.from_elements([v[2 * h] * wgt, v[2 * h + 1] * wgt], Float32).to(BFloat16)
                        rocdl.raw_ptr_buffer_atomic_fadd(
                            pk, out_rsrc, ok.select(off + 4 * h, fx.Int32(0x7FFFFFF0)), fx.Int32(0)
                        )

            if const_expr(NWK == 1):
                epilogue(wave_partial(0, half), half)
            else:
                wk = fx.Int32(rocdl.readfirstlane(T.i32, _raw(tx // 64)))
                parts = lds_typed_ptr(lds_base, T.f32, align=16)

                def part_vec(w, ni):
                    return Vec(
                        lds_vec_load(
                            lds_base, ((w * NI + ni) * 64 + lane) * 16, Vec.make_type(4, Float32), Float32, align=16
                        )
                    )

                for w in range_constexpr(NWK):
                    if wk == fx.Int32(w):
                        acc = wave_partial(w)
                        for ni in range_constexpr(NI):
                            fx.ptr_store(Vec(acc[ni]), parts + ((w * NI + ni) * 64 + lane) * 4)
                gpu.barrier()
                if wk == fx.Int32(0):
                    acc = []
                    for ni in range_constexpr(NI):
                        a = part_vec(0, ni)
                        for w in range_constexpr(1, NWK):
                            a = a + part_vec(w, ni)
                        acc.append(a)
                    epilogue(acc)

        # read before the block is known to be active, and tested with it, so that both loads overlap (an inactive
        # block's id is garbage)
        e_first = fx.Int32(buffer_ops.buffer_load(e_rsrc, m_first, vec_width=1, is_scalar=True))

        def whole_tiles():
            if (m_first < nblocks) & (e_first >= fx.Int32(0)):
                unit(m_first, e_first, tile)
            if const_expr(stride):
                # a grid of fewer blocks than can be active strides over the rest
                for m_block in range(m_first + i32_grid_m, nblocks, i32_grid_m):
                    if const_expr(NWK > 1):
                        gpu.barrier()
                    unit(m_block, fx.Int32(buffer_ops.buffer_load(e_rsrc, m_block, vec_width=1, is_scalar=True)),
                         tile)  # fmt: skip

        if const_expr(cus):
            # half i of the tiles past the first 2 cus runs on workgroup 3 cus - 1 - i, with the last CUs' pairs of
            # the same block
            h_id = fx.max(fx.Int32(3 * cus - 1) - bx, fx.Int32(0))
            h_unit = h_id // 2 + 2 * cus
            h_m = _udiv(h_unit, n_tiles)
            e_half = fx.Int32(buffer_ops.buffer_load(e_rsrc, h_m, vec_width=1, is_scalar=True))
            # the asm use keeps both expert loads next to nblocks's instead of behind the first branch
            rocdl.sched_barrier(0)
            llvm.InlineAsmOp(None, [e_first.ir_value(), e_half.ir_value()], "; $0 $1", "s,s", has_side_effects=True)
            units = nblocks * n_tiles
            if (bx >= fx.Int32(2 * cus)) & (units * 2 <= 5 * cus):
                if (bx < fx.Int32(3 * cus)) & (h_unit < units):
                    unit(h_m, e_half, h_unit - h_m * n_tiles, h_id % 2)
            else:
                whole_tiles()
        else:
            whole_tiles()

    @flyc.jit
    def launch(
        arg_aq: fx.Int64,
        arg_ascale: fx.Int64,
        arg_bq: fx.Int64,
        arg_bscale: fx.Int64,
        arg_eids: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_stids: fx.Int64,
        arg_sweights: fx.Int64,
        arg_out: fx.Int64,
        i32_M: fx.Int32,
        i32_grid_blocks: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            arg_cumsum, arg_eids, arg_bq, arg_bscale, arg_stids, arg_sweights, i32_M, i32_grid_blocks, arg_aq,
            arg_ascale, arg_out,
        ).launch(grid=(i32_grid_blocks * n_tiles, 1, 1), block=(64 * NWK, 1, 1), stream=stream)  # fmt: skip

    if preload:
        launch.compile_hints = {
            "llvm_options": {"amdgpu-kernarg-preload": True, "amdgpu-kernarg-preload-count": 16}
        }
    return launch


# ---- launcher cache + dispatch (compile once per config, fast-dispatch after) ----


# -----------------------------------------------------------------------------------------------------------------
# launches


@functools.cache
def _empty(device):
    return torch.empty(0, dtype=torch.float32, device=device)


@functools.cache
def _cu_num(device):
    # the build tool compiles on placeholders in host memory, for MI355X
    return get_cu_num() if device.type == "cuda" else 256


def _stream(device):
    return torch.cuda.current_stream(device) if device.type == "cuda" else None


@functools.cache
def _stage2_launcher(tile_n, tile_k, persist, nt, inter_dim, cu_num):
    return compile_gemm2_a4w4_port(
        BM=BLOCK_M, BN=tile_n, BK=tile_k, use_nt=bool(nt), HIDDEN_MAX=8192, epilog="atomic", INTER_MAX=inter_dim,
        a_dtype="fp4", b_dtype="fp4", topk=1, SBM=BLOCK_M, persist=bool(persist), cu_num=cu_num if persist else 0,
        g2_bhoist=True, g2_ascale_pf=True, g2_spart=402, g2_bf16_lds=True, out_dtype="bf16", enable_bias=False,
        g2_prefetch_ids=False, use_valid_token_count=False, g2_scatter_lds_pairs=False,
    )  # fmt: skip


@functools.cache
def _stage2_decode_launcher(ni, nwk, nt, amask, stride, rows, cus, model_dim, inter_dim, experts):
    return compile_stage2_decode(ni, nwk, model_dim, inter_dim, experts, nt, amask, stride, rows, cus)


def _stage2(config, w2, w2_scale, inter, inter_scale, sorted_ids, sorted_w, sorted_e, nvalid, out, num_local):
    tokens, model_dim = out.shape
    inter_dim = inter.shape[1] * 2
    max_m_blocks = (inter.shape[0] + BLOCK_M - 1) // BLOCK_M
    if config[0] == "decode":
        _, ni, nwk, nt, grid_m, amask, *pair = config
        blocks = min(max_m_blocks, _active_m_blocks_upper_bound(tokens, TOPK, num_local, BLOCK_M, BLOCK_M))
        stride = bool(grid_m) and grid_m < blocks
        if stride:
            blocks = grid_m
        cus = _cu_num(out.device) if pair and pair[0] else 0
        if blocks * (model_dim // (16 * ni)) < 3 * cus:
            cus = 0
        rows = _bucket(tokens) if amask == 3 else 16
        launch = _stage2_decode_launcher(ni, nwk, nt, amask, stride, rows, cus, model_dim, inter_dim, num_local)
        run_compiled(
            launch, inter.data_ptr(), inter_scale.data_ptr(), w2.data_ptr(), w2_scale.data_ptr(), sorted_e.data_ptr(),
            nvalid.data_ptr(), sorted_ids.data_ptr(), sorted_w.data_ptr(), out.data_ptr(), tokens, blocks,
            _stream(out.device),
        )  # fmt: skip
        return
    tile_n, tile_k, persist, nt = config
    cu_num = _cu_num(out.device)
    launch = _stage2_launcher(tile_n, tile_k, persist, nt, inter_dim, cu_num)
    if persist:
        grid = cu_num
    else:
        grid = min(max_m_blocks, _active_m_blocks_upper_bound(tokens, TOPK, num_local, BLOCK_M, BLOCK_M))
    run_compiled(
        launch, inter.data_ptr(), inter_scale.data_ptr(), w2.data_ptr(), w2_scale.data_ptr(), sorted_e.data_ptr(),
        nvalid.data_ptr(), sorted_ids.data_ptr(), sorted_w.data_ptr(), out.data_ptr(), tokens, max_m_blocks, grid,
        inter_dim, model_dim, out.data_ptr(), out.data_ptr(), _stream(out.device),
    )  # fmt: skip


def prepare(w13, w13_scale, w2, w2_scale):
    """MXFP4 weights as the checkpoint stores them (codes (E, N, K / 2) and e8m0 exponents (E, N, K / 32), uint8)
    in the layouts the stage kernels read."""
    from aiter import dtypes
    from aiter.ops.shuffle import shuffle_weight
    from aiter.utility import fp4_utils

    def shuffled(codes, exps):
        num, n, half_k = codes.shape
        weight = shuffle_weight(codes.view(dtypes.fp4x2), layout=(16, 16)).view(torch.uint8)
        scale = fp4_utils.e8m0_shuffle(exps.reshape(num * n, half_k // 16).view(dtypes.fp8_e8m0))
        return weight, scale.contiguous().view(torch.uint8)

    return (*shuffled(w13, w13_scale), *shuffled(w2, w2_scale))


def moe_decode(prepared, x, partials, bias, global_scale, route_scale, start, num_global, out):
    """out (T, H) bf16 = this rank's share of the MoE of x (T, H) bf16; the router's partials (GROUPS, T, E) fp32
    pick each token's experts, of which [start, start + num_local) are this rank's."""
    w13, w13_scale, w2, w2_scale = prepared
    num_local, model_dim = w13.shape[0], x.shape[1]
    inter_dim = w2.shape[2] * 2
    tokens = x.shape[0]
    config1, config2 = _bucket_kernels()[_bucket(tokens)]
    sorted_ids, sorted_w, sorted_e, nvalid, inter, inter_scale = _front_s1(
        config1, partials, bias, global_scale, route_scale, x, out, start, w13, w13_scale, w2, w2_scale
    )
    if _fuse_s2(_bucket(tokens), num_local, inter_dim, x.device):
        return out
    _stage2(config2, w2, w2_scale, inter, inter_scale, sorted_ids, sorted_w, sorted_e, nvalid, out, num_local)
    return out
