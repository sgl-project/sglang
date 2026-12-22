# SPDX-License-Identifier: Apache-2.0
"""K1 ``kda_pre``: one Kimi-K3 KDA layer from the AttnRes seam to the gated core
output, for a spec-verify step (R requests x L tokens, S = R L rows).

One launch a layer, ``BLOCKS`` CTAs x ``THREADS`` threads, in three roles. A CTA
that polls a mailbox has no weight loads in flight (a wave's loads are served in
issue order: a poll's load retires behind every earlier one):

    attn CTAs 0 .. 55   slice (128 hidden columns each): prefix (+ delta) ->
                        bf16 prefix out, per-source partial sum of squares and
                        qk dot (PART); gate (token t on CTA t): softmax weights
                        (WGT); mix: the softmax mix, its partial sum of squares
                        (MSQ), every slice's -> output RMSNorm -> bf16 x rows
                        (plain device-scope stores, an XRDY flag a slice)
    gemv                in_proj's 16-row groups -> q|k|v|g|f_a|beta (PROJ): one
                        group on each CTA that holds a KDA task (after its
                        seam, behind the task's own loads), two on each CTA
                        after those (the first group's weights issued at
                        kernel start, the second's once x is in LDS; both
                        groups' rows out after the last weight)
    kda tasks           (R x 12 heads x 8 v-chunks) on CTAs 0 ..: inputs that
                        need no hand-off loaded first (metadata, conv window,
                        state rows, f_b rows), then from PROJ alone (one poll)
                        the conv of the head's q / k and the chunk's v, f_b
                        MFMA + lower-bound gate, l2norm, the recurrence on 16
                        state rows (a state a token written), partial norms
                        (ONRM), the owned channels' new conv state, gated
                        RMSNorm -> core_out

Rounding follows the original path where it is elementwise (the AttnRes prefix
add, every bf16 hand-off between the original kernels); split-K reductions
differ only in their order.
"""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64, T

from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_NT,
    butterfly,
    hw_exp2,
    hw_rsq,
    ld_i32,
    mfma_bf16,
    row_sum,
    rsrc,
    uniform,
)
from sgl_amd_mono.common.plan import (
    BLOCKS,
    THREADS,
    WAVES,
    kernel_sources,
    key_tuple,
    pair_layout,
)
from sgl_amd_mono.common.sync import Mailbox, sreg
from sgl_amd_mono.kimi_k3.gfx950.stages import wfmt
from sgl_amd_mono.kimi_k3.gfx950.stages.dims import (
    COLS,
    GSL,
    HD,
    HIDDEN,
    LDS_PAD,
    LOG2E,
    NA,
    NH,
    PROJ,
    ROWS,
)
from sgl_amd_mono.kimi_k3.gfx950.stages.seam import (
    bf4_words,
    bf16r,
    f32_of,
    ld_bf4,
    slice_loads,
    stage_gate,
    stage_mix,
    stage_slice,
)
from sgl_amd_mono.kimi_k3.gfx950.stamps import (
    stamp,
    stamp_begin,
    stamp_flush,
)
from sgl_amd_mono.kimi_k3.gfx950.tag import step_tag

SOURCES = kernel_sources(__name__)

QKV = 3 * PROJ
G2_0 = QKV
FA_0 = G2_0 + PROJ  # 6144
BETA_0 = FA_0 + HD  # 6272
NPROJ = 6288  # in_proj rows a rank holds (6284 + 4 pad)
GEMV_TASKS = NPROJ // ROWS  # 393
# A CTA with a KDA task takes one row group, behind the task's own loads, and
# the others two each: at most this many take one for the grid to cover in_proj.
MAX_ONE = 2 * BLOCKS - GEMV_TASKS
KCH = 128  # K a chunk: 4 MFMAs of 32
NKCH = HIDDEN // KCH  # 56
PER_WAVE = NKCH // WAVES  # 7
GACC = WAVES * 64 * 4  # fp32 a row group's MFMA accumulators (a CTA's waves)
VCH = 16  # state rows a KDA task
NVCH = HD // VCH  # 8
CONV_W = 4
NQK = 2 * HD  # a head's q / k conv channels: a thread each on every one of its tasks
NCV = NQK + VCH  # ... and the task's own v channels
# The conv threads' first: waves 0 and 1 poll the norm's partials, and a wave's
# poll waits behind the stores it issued (the conv threads' are the task's most).
CV0 = 2 * 64
# fp32 a token's conv inputs take in a KDA task's LDS (NCV used): a multiple of
# 64, so that a channel's reads of two tokens pair up (ds_read2st64)
CIN = 320
# in_proj's weight formats (``key.wfmt``), [NPROJ, HIDDEN]: see stages.wfmt. An
# FP8 one may have more rows (SGLang pads its merged Quark FP8 in-proj to a
# multiple of 64 rows, which is what it preshuffles).
W_BF16, W_FP8, W_FP8_SHUFFLED = wfmt.BF16, wfmt.FP8, wfmt.FP8_SHUFFLED
W_BF16_TILED = wfmt.BF16_TILED
# timeline points: start, slice, gate, mix, x in LDS and both groups' weights
# issued, the second group's MFMAs, PROJ out, k.stage, k.front's inputs,
# k.front, k.recur, k.norm
TL_POINTS = 12

assert 0 < MAX_ONE and NA == 8 * GSL

_STREAM = fx.Stream(None)
# every mono source file: in every build's JIT cache key


@dataclass(frozen=True)
class KdaPreBuild:
    tokens: int  # S
    qlen: int  # L, tokens a request
    nblocks: int  # AttnRes block sources (the prefix is one more)
    delta: bool
    state_len: int  # conv state entries: CONV_W - 1 + num_spec
    eps: float = 1e-5  # AttnRes norm
    out_eps: float = 1e-5  # input_layernorm
    onorm_eps: float = 1e-5
    lower_bound: float = -5.0
    debug: bool = False
    timeline: bool = False
    write_idx: int = -1  # a block-write layer's block: the updated prefix stored there
    # the initial state read from the committed pool (``rstate0`` at the request's
    # ``init_slot``) instead of the speculative scratch's first row: no staging copy
    init_committed: bool = False
    # ReplaySSM ring (--enable-linear-replayssm-spec): rstate is the committed
    # state, read and never written; each token's conv k / v, gate and beta go
    # to the ring rows SGLang's commit replays, instead of a state a token.
    ring: bool = False
    wfmt: int = W_BF16  # in_proj's weight format
    # the recurrent state rows (rstate, rstate0), read and written, are bf16
    # (--mamba-ssm-dtype bfloat16)
    state_bf16: bool = False
    # FP8 in_proj split across fused_qkvg_proj [6144, H] and packed [f_a|b|pad] [144, H]
    split_fab: bool = False


# The recurrent state's dtype (rstate, rstate0, SGLang's pools).
def state_dtype(key: KdaPreBuild) -> torch.dtype:
    return torch.bfloat16 if key.state_bf16 else torch.float32


def scratch_layout(key: KdaPreBuild) -> dict:
    s, ns = key.tokens, key.nblocks + 1
    assert s % key.qlen == 0
    pairs = {
        "part": NA * s * ns * 2,
        "wgt": s * (ns + 1),
        "msq": NA * s,
        "xrdy": NA,
        "proj": s * NPROJ,
        "onrm": s * NH * NVCH,
    }
    lay = pair_layout(pairs.items())
    end = max(o + n for o, n in lay.values())
    # the plain bf16 x rows (not pairs), 16 B aligned
    lay["x"] = ((end + 15) // 16 * 16, s * HIDDEN * 2)
    return lay


def scratch_bytes(key: KdaPreBuild) -> int:
    return max(o + n for o, n in scratch_layout(key).values())


def ld_bf(ptr, i, cm=0):
    return fx.Float32(
        fx.BFloat16(
            bo.buffer_load(rsrc(ptr), i, vec_width=1, dtype=T.bf16, cache_modifier=cm)
        )
    )


def ld_f32(ptr, i):
    return fx.Float32(bo.buffer_load(rsrc(ptr), i, vec_width=1, dtype=T.f32))


def sigmoid(z):
    return fx.Float32(1.0) / (fx.Float32(1.0) + hw_exp2(z * fx.Float32(-LOG2E)))


# ---------------------------------------------------------------- gemv CTAs
def gemv_loads(c, rg, chunks):
    """This wave's weight operands of rows 16 rg .. for its K chunks ``chunks``
    (indices into wave, wave + 8, ..), a lane's slice of its row a chunk: bf16
    4 x 16 B, FP8 4 x 8 B. ``rg`` past the last group loads the last group."""
    lane, wave = c["lane"], c["wave"]
    if c["wfmt"] == W_BF16_TILED:
        # a load 1 KB in one piece: the tile of (group, chunk, q), lane l's
        # 16 B at 16 l (wfmt.tile_bf16)
        r_w = rsrc(c["args"]["w_in"])
        rg_c = fx.min(rg, GEMV_TASKS - 1)
        out = []
        for i in chunks:
            tile = (rg_c * NKCH + (wave + WAVES * i)) * 4
            out.append(
                [
                    fx.Vector(
                        bo.buffer_load(
                            r_w,
                            (tile + q) * 256 + lane * 4,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CM_NT,
                        )
                    )
                    for q in range(4)
                ]
            )
        return out
    if c["wfmt"] != W_BF16:
        if const_expr(c["split_fab"]):
            rg_c = fx.min(rg, GEMV_TASKS - 1)
            is_fab = rg_c >= (FA_0 // ROWS)
            w_ptr = is_fab.select(c["args"]["w_in_fab"], c["args"]["w_in"])
            rg_use = is_fab.select(rg_c - (FA_0 // ROWS), rg_c)
            return wfmt.fp8_loads(
                w=w_ptr,
                fmt=c["wfmt"],
                lane=lane,
                rg=rg_use,
                chunks=(wave + WAVES * i for i in chunks),
                k=HIDDEN,
                rg_max=None,
            )
        return wfmt.fp8_loads(
            w=c["args"]["w_in"],
            fmt=c["wfmt"],
            lane=lane,
            rg=rg,
            chunks=(wave + WAVES * i for i in chunks),
            k=HIDDEN,
            rg_max=GEMV_TASKS - 1,
        )
    r_w = rsrc(c["args"]["w_in"])
    row = fx.min(rg, GEMV_TASKS - 1) * ROWS + lane % ROWS
    g = lane // ROWS
    out = []
    for i in chunks:
        k = (wave + WAVES * i) * KCH + g * 8
        base = (row * HIDDEN + k) // 2  # dwords
        out.append(
            [
                fx.Vector(
                    bo.buffer_load(
                        r_w,
                        base + 16 * q,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_NT,
                    )
                )
                for q in range(4)
            ]
        )
    return out


# Row 16 rg + r's fp32 sum, an FP8 in_proj's per-channel scale applied as
# its GEMM applies it. A plain function, as stages.oproj's o_scaled.
def w_scaled(c, rg, r, v):
    if c["wfmt"] in (W_BF16, W_BF16_TILED):
        return v
    return v * ld_f32(c["args"]["w_ins"], fx.min(rg, GEMV_TASKS - 1) * ROWS + r)


@flyc.jit
def load_x(c):
    """Every slice's x ready -> the bf16 x rows into LDS (rows padded)."""
    s, tid = c["S"], c["tid"]
    if tid < NA:
        c["poll"]([(c["xrdy"], tid, 1)])
    gpu.barrier()
    words = s * HIDDEN // 8  # 16 B chunks
    row = HIDDEN + LDS_PAD
    for i in range_constexpr((words + THREADS - 1) // THREADS):
        e = fx.min(tid + THREADS * i, words - 1)
        v = fx.Vector(
            bo.buffer_load(
                rsrc(c["xbuf"]), e * 4, vec_width=4, dtype=T.i32, cache_modifier=CM_DEV
            )
        )
        t = e // (HIDDEN // 8)
        k = e % (HIDDEN // 8) * 8
        if tid + THREADS * i < words:
            fx.ptr_store(v, c["xl"] + (t * row + k) // 2)
    gpu.barrier()


def gemv_chunk(c, i, w, acc):
    """``acc`` plus this wave's K chunk ``i`` (of ``PER_WAVE``) of a row group:
    its weight operands ``w`` (a chunk of ``gemv_loads``) against the LDS x."""
    s, lane, wave = c["S"], c["lane"], c["wave"]
    t = fx.min(lane % ROWS, s - 1)
    k = (wave + WAVES * i) * KCH + (lane // ROWS) * 8
    for q in range_constexpr(4):
        xb = fx.Vector(
            fx.ptr_load(
                c["xl"] + (t * (HIDDEN + LDS_PAD) + k + 32 * q) // 2,
                result_type=fx.Vector.make_type(4, fx.Int32),
            )
        )
        acc = mfma_bf16(
            wfmt.operand(fmt=c["wfmt"], w=w[q]), xb.bitcast(fx.BFloat16), acc
        )
    return acc


@flyc.jit
def gemv_put(c, rg0, accs):
    """Rows 16 rg0 .. of ``len(accs)`` row groups: the waves' accumulators ->
    bf16 PROJ (and proj_dbg). Thread ``n 16 S + 16 t + r`` sums group n's row r
    of token t, in wave order."""
    s, tid, lane, wave, gacc = c["S"], c["tid"], c["lane"], c["wave"], c["gacc"]
    for n in range_constexpr(len(accs)):
        fx.ptr_store(accs[n], gacc + (n * GACC + (wave * 64 + lane) * 4))
    gpu.barrier()
    n = tid // (ROWS * s)
    rg = rg0 + n
    if (tid < len(accs) * ROWS * s) & (rg < GEMV_TASKS):
        r = tid % ROWS
        tt = (tid // ROWS) % s
        v = bf16r(w_scaled(c, rg=rg, r=r, v=row_sum(gacc + n * GACC, r, tt)))
        c["put"](c["proj"], tt * NPROJ + rg * ROWS + r, v)
        if const_expr(c["debug"]):
            bo.buffer_store(
                v.to(fx.BFloat16),
                rsrc(c["args"]["proj_dbg"]),
                tt * NPROJ + rg * ROWS + r,
            )
    gpu.barrier()


@flyc.jit
def gemv_one(c, rg, ops):
    """Rows 16 rg .. of in_proj, a CTA that holds a KDA task: -> PROJ, from
    the row group's weight operands ``ops`` (``gemv_loads``, issued earlier)."""
    on, tls, tid = c["on"], c["tls"], c["tid"]
    load_x(c)
    stamp(on, tls, tid, 4)
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    for i in range_constexpr(PER_WAVE):
        acc = gemv_chunk(c, i, ops[i], acc)
    stamp(on, tls, tid, 5)
    gemv_put(c, rg, [acc])
    stamp(on, tls, tid, 6)


@flyc.jit
def gemv_two(c, rg0):
    """Rows 16 rg0 .. and the group after it, a CTA with no KDA task: -> PROJ.

    A wave's loads are served one at a time, in issue order, and a store queues
    behind them. So x goes to LDS between the groups, the first group's MFMAs
    run a chunk at a time between the issues of the second's weights (which
    then arrive under them), and both groups' PROJ stores come after the last
    weight."""
    on, tls, tid = c["on"], c["tls"], c["tid"]
    ops0 = gemv_loads(c, rg0, range(PER_WAVE))
    load_x(c)
    ops1 = []
    acc0 = fx.Vector.filled(4, 0.0, fx.Float32)
    for i in range_constexpr(PER_WAVE):
        ops1 += gemv_loads(c, rg0 + 1, [i])
        # (the scheduler otherwise sinks the loads below the MFMAs)
        rocdl.sched_barrier(0)
        acc0 = gemv_chunk(c, i, ops0[i], acc0)
        rocdl.sched_barrier(0)
    stamp(on, tls, tid, 4)
    acc1 = fx.Vector.filled(4, 0.0, fx.Float32)
    for i in range_constexpr(PER_WAVE):
        acc1 = gemv_chunk(c, i, ops1[i], acc1)
    stamp(on, tls, tid, 5)
    gemv_put(c, rg0, [acc0, acc1])
    stamp(on, tls, tid, 6)


# ---------------------------------------------------------------- kda
# The address of recurrent state row ``slot`` of the pool at ``base``
# (``seq`` elements a slot, fp32 or bf16 ones).
def state_row(c, base, seq, slot):
    size = 2 if c["state_bf16"] else 4
    return base + fx.Int64(fx.max(slot, 0)) * fx.Int64(seq) * fx.Int64(size)


# Four state entries of rstate row ``slot`` at ``off``, in the state's dtype.
def store_state(c, slot, off, stv):
    a = c["args"]
    dst = rsrc(state_row(c, base=a["rstate"], seq=a["rs_seq"], slot=slot))
    if c["state_bf16"]:
        bo.buffer_store(bf4_words(stv), dst, off // 2)
    else:
        bo.buffer_store(fx.Vector.from_elements(stv, fx.Float32), dst, off)


def pin_layout(L):
    """What a KDA task polls from PROJ, as pairs of adjacent rows (a load an
    item): name -> (items, the fp32 offset in LDS ``pin`` its values land at).
    f_a [token][128]; the conv inputs [token][CIN] of the head's q / k and the
    chunk's v; beta [token][2] (the second is the next head's, unused); the
    chunk's g2 [token][16]."""
    lay, at = {}, 0
    for name, items, words in (
        ("fa", L * HD // 2, L * HD),
        ("cin", L * NCV // 2, L * CIN),
        ("beta", L, 2 * L),
        ("g2", L * VCH // 2, L * VCH),
    ):
        lay[name] = (items, at)
        at += words
    lay["end"] = (sum(n for n, _ in lay.values()), at)
    return lay


def front_item(c, req, h, ch, u):
    """Pair item ``u`` of a KDA task's PROJ poll (``pin_layout`` order): (the
    PROJ row pair's first index, its fp32 offset in ``pin``)."""
    L = c["L"]
    lay = pin_layout(L)
    (na, _), (nb, pb), (nc, pc), (nd, pd) = (
        lay["fa"],
        lay["cin"],
        lay["beta"],
        lay["g2"],
    )
    ua = fx.min(u, na - 1)
    ia = (req * L + ua // (HD // 2)) * NPROJ + FA_0 + 2 * (ua % (HD // 2))
    ub = fx.min(fx.max(u - na, 0), nb - 1)
    j, m = ub // (NCV // 2), ub % (NCV // 2)
    col = (m >= NQK // 2).select(
        2 * PROJ + h * HD + ch * VCH + 2 * (m - NQK // 2),
        (m // (HD // 2)) * PROJ + h * HD + 2 * (m % (HD // 2)),
    )
    ib = (req * L + j) * NPROJ + col
    uc = fx.min(fx.max(u - na - nb, 0), nc - 1)
    ic = (req * L + uc) * NPROJ + BETA_0 + h
    ud = fx.min(fx.max(u - na - nb - nc, 0), nd - 1)
    jd, e2 = ud // (VCH // 2), ud % (VCH // 2)
    i_d = (req * L + jd) * NPROJ + G2_0 + h * HD + ch * VCH + 2 * e2
    in_a, in_b, in_c = u < na, u < na + nb, u < na + nb + nc
    idx = in_a.select(ia, in_b.select(ib, in_c.select(ic, i_d)))
    dst = in_a.select(
        2 * ua,
        in_b.select(
            pb + j * CIN + 2 * m, in_c.select(pc + 2 * uc, pd + jd * VCH + 2 * e2)
        ),
    )
    return idx, dst


def kda_stage(c, req, h, ch):
    """The task's inputs that need no hand-off and that come first: metadata and
    the conv channels' window / weights (the window before the CTA's row group
    is out: see ``kda_tasks``). ``kda_stage_late`` loads the rest."""
    L, sl, tid, lane, wave = c["L"], c["SL"], c["tid"], c["lane"], c["wave"]
    a = c["args"]
    k = {}
    # every value a buffer resource is built on wave-uniform (else a waterfall)
    k["acc_idx"] = uniform(ld_i32(a["num_acc"], req)) - 1
    # the request's L state slots, four a load (a wave's loads are served one at
    # a time); the slot of the last accepted token picked from them
    k["slots"] = []
    for j0 in range(0, L - L % 4, 4):
        w = fx.Vector(
            bo.buffer_load(
                rsrc(a["st_idx"]), req * a["st_stride"] + j0, vec_width=4, dtype=T.i32
            )
        )
        k["slots"] += [uniform(w[e]) for e in range(4)]
    k["slots"] += [
        uniform(ld_i32(a["st_idx"], req * a["st_stride"] + j))
        for j in range(L - L % 4, L)
    ]
    k["slot_c"] = k["slots"][0]
    k["slot0"] = k["slots"][0]
    for j in range(1, L):
        k["slot0"] = (k["acc_idx"] == j).select(k["slots"][j], k["slot0"])
    # conv: thread CV0 + ct takes, ct < 256, the head's q / k channel (part, d)
    # = (ct / 128, ct % 128) and, 256 <= ct < 272, this chunk's v channel. Every
    # task of the head convolves all its q / k (the gates need them: no
    # hand-off between the tasks); a channel's state and ring rows are stored
    # by the task of its chunk (``own``).
    ct = fx.min(fx.max(tid - CV0, 0), NCV - 1)
    isv = ct >= NQK
    part = isv.select(fx.Int32(2), ct // HD)
    d = isv.select(ch * VCH + (ct - NQK), ct % HD)
    chan = part * PROJ + h * HD + d
    cs = a["conv_st"] + fx.Int64(fx.max(k["slot_c"], 0)) * fx.Int64(a["cs_seq"]) * 2
    co = chan * a["cs_dim"]  # the channel's first entry (bf16 elements)
    k["cs"], k["co"], k["chan"], k["part"], k["d"] = cs, co, chan, part, d
    k["ct"] = ct
    k["conv"] = (tid >= CV0) & (tid < CV0 + NCV)
    k["own"] = k["conv"] & (d // VCH == ch)
    k["cw"] = fx.Vector(
        bo.buffer_load(rsrc(a["conv_w"]), chan * CONV_W, vec_width=4, dtype=T.f32)
    )
    k["win"] = [
        ld_bf(cs, co + (k["acc_idx"] + j) * a["cs_tok"]) for j in range(CONV_W - 1)
    ]
    # the entries the new state keeps: the window's again, and any past it
    k["old"] = [
        k["win"][j + 1]
        if j + 1 < CONV_W - 1
        else ld_bf(cs, co + (k["acc_idx"] + 1 + j) * a["cs_tok"])
        for j in range(sl - L)
    ]
    return k


def kda_stage_late(c, k, req, h, ch):
    """The task's inputs that need no hand-off and are first used after the conv:
    the initial state rows, the f_b rows of this wave and the per-head
    constants. Behind the CTA's row group, whose weights a wave's loads would
    otherwise wait behind these."""
    tid, lane, wave = c["tid"], c["lane"], c["wave"]
    a = c["args"]
    # recurrence: thread -> state row v = tid / 32, k columns (tid % 32) 4 ..
    vr = ch * VCH + tid // 32
    k0 = (tid % 32) * 4
    k["head_off"] = (h * HD + vr) * HD + k0
    if const_expr(c["init_committed"]):
        # the committed state itself: nothing staged it into the scratch
        islot = uniform(ld_i32(a["init_slot"], req))
        base0 = state_row(c, base=a["rstate0"], seq=a["rs0_seq"], slot=islot)
    else:
        base0 = state_row(c, base=a["rstate"], seq=a["rs_seq"], slot=k["slot0"])
    if c["state_bf16"]:
        k["st"] = ld_bf4(base0, k["head_off"])
    else:
        k["st"] = fx.Vector(
            bo.buffer_load(rsrc(base0), k["head_off"], vec_width=4, dtype=T.f32)
        )
    # f_b: wave w's rows 16 w .. of head h, a lane 64 B of its row
    fr = h * HD + wave * 16 + lane % 16
    fb = (fr * HD + (lane // 16) * 32) // 2
    k["fb"] = [
        fx.Vector(bo.buffer_load(rsrc(a["w_fb"]), fb + 4 * q, vec_width=4, dtype=T.i32))
        for q in range(4)
    ]
    k["aa"] = hw_exp2(ld_f32(a["a_log"], h) * fx.Float32(LOG2E))
    k["on_w"] = ld_bf(a["on_w"], ch * VCH + tid % VCH)
    k["dtb"] = fx.Vector(
        bo.buffer_load(
            rsrc(a["dt_bias"]),
            h * HD + wave * 16 + 4 * (lane // 16),
            vec_width=4,
            dtype=T.f32,
        )
    )


@flyc.jit
def kda_front(c, k, req, h, ch):
    """The head's conv outputs and gates, from PROJ alone. One poll batch: f_a,
    the conv inputs of the head's q / k and the chunk's v, beta and the chunk's
    g2 as pairs of adjacent PROJ rows spread over the CTA's threads (a wave's
    loads are served one at a time: 4 a wave at 8 tokens), through LDS ``pin``
    to the threads that use them. Then q / k of the whole head and this chunk's
    v into LDS; g1 = f_b f_a by MFMA (a wave 16 rows) -> lower-bound gate ->
    decay in LDS; q / k l2-normed (q scaled). Every chunk of the head computes
    the head's q / k and the whole gate; under the ring the channel's own chunk
    stores its raw k / v here, and chunk 0 leaves the gate in LDS for
    ``kda_ring``. Leaves the conv inputs in ``k["xv"]`` for ``kda_conv_store``."""
    L, tid, lane, wave = c["L"], c["tid"], c["lane"], c["wave"]
    a = c["args"]
    pin = c["fa"]
    lay = pin_layout(L)
    n = lay["end"][0]
    ring_out = (k["slot_c"] >= 0) & (ch == 0)
    per = (n + THREADS - 1) // THREADS
    specs, dsts = [], []
    for r in range_constexpr(per):
        idx, dst = front_item(c, req, h, ch, tid + THREADS * r)
        specs.append((c["proj"], idx, 2))
        dsts.append(dst)
    got = c["poll"](specs)
    stamp(c["on"], c["tls"], tid, 8)
    for r in range_constexpr(per):
        if tid + THREADS * r < n:
            fx.ptr_store(f32_of(got[r][0]), pin + dsts[r])
            fx.ptr_store(f32_of(got[r][1]), pin + (dsts[r] + 1))
    gpu.barrier()
    if tid < L:
        sb = sigmoid(fx.ptr_load(pin + (lay["beta"][1] + 2 * tid)))
        fx.ptr_store(sb, c["beta"] + tid)
    xv = [fx.ptr_load(pin + (lay["cin"][1] + j * CIN + k["ct"])) for j in range(L)]
    k["xv"] = xv
    if k["conv"]:
        seq = k["win"] + xv
        outs = []
        for j in range_constexpr(L):
            acc = fx.Float32(0.0)
            for q in range_constexpr(CONV_W):
                acc = acc + k["cw"][q] * seq[j + q]
            o = bf16r(acc * sigmoid(acc))
            outs.append(o)
            if const_expr(c["ring"]):
                # ring rows [slot][head][token][128]: k is stored before its l2norm
                at = (h * a["ring_len"] + j) * HD + k["d"]
                if (k["slot_c"] >= 0) & (k["part"] == 1) & k["own"]:
                    bo.buffer_store(
                        fx.Float32(o).to(fx.BFloat16),
                        rsrc(
                            a["ring_k"]
                            + fx.Int64(k["slot_c"]) * fx.Int64(a["rk_seq"]) * 2
                        ),
                        at,
                    )
                if (k["slot_c"] >= 0) & (k["part"] == 2):
                    bo.buffer_store(
                        fx.Float32(o).to(fx.BFloat16),
                        rsrc(
                            a["ring_v"]
                            + fx.Int64(k["slot_c"]) * fx.Int64(a["rv_seq"]) * 2
                        ),
                        at,
                    )
        if k["part"] < 2:
            for j in range_constexpr(L):
                fx.ptr_store(outs[j], c["qkl"] + ((2 * j + k["part"]) * HD + k["d"]))
        if k["part"] == 2:
            for j in range_constexpr(L):
                fx.ptr_store(outs[j], c["vloc"] + ((k["d"] % VCH) * L + j))
    gpu.barrier()
    # g1 rows 16 wave .. x tokens: A = f_b rows (staged), B = f_a [token][K]
    t = fx.min(lane % 16, L - 1)
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    for q in range_constexpr(4):
        kb = (lane // 16) * 32 + 8 * q
        xs = [fx.ptr_load(c["fa"] + (t * HD + kb + e)) for e in range(8)]
        xb = fx.Vector.from_elements(xs, fx.Float32).to(fx.BFloat16)
        acc = mfma_bf16(k["fb"][q].bitcast(fx.BFloat16), xb, acc)
    kk = wave * 16 + 4 * (lane // 16)
    gates = []
    for i in range_constexpr(4):
        g = bf16r(acc[i]) + k["dtb"][i]
        gates.append(fx.Float32(c["lb"]) * sigmoid(k["aa"] * g))
    if lane % 16 < L:
        fx.ptr_store(
            fx.Vector.from_elements(
                [hw_exp2(g * fx.Float32(LOG2E)) for g in gates], fx.Float32
            ),
            c["decay"] + (t * HD + kk),
        )
        if const_expr(c["ring"]):
            # the ring's gate rows through LDS: ``kda_ring`` stores them
            if ring_out:
                fx.ptr_store(
                    fx.Vector.from_elements(gates, fx.Float32),
                    c["gl"] + (t * HD + kk),
                )
    # l2norm: q / k row r (2 L rows of 128) on wave r % 8
    for rr in range_constexpr((2 * L + WAVES - 1) // WAVES):
        row = fx.min(wave + WAVES * rr, 2 * L - 1)
        x0 = fx.ptr_load(c["qkl"] + (row * HD + lane))
        x1 = fx.ptr_load(c["qkl"] + (row * HD + 64 + lane))
        ss = butterfly(x0 * x0 + x1 * x1, (32, 16, 8, 4, 2, 1))
        sc = hw_rsq(ss + fx.Float32(1e-6))
        sc = (row % 2 == 0).select(sc * fx.Float32(HD**-0.5), sc)
        if wave + WAVES * rr < 2 * L:
            fx.ptr_store(x0 * sc, c["qkl"] + (row * HD + lane))
            fx.ptr_store(x1 * sc, c["qkl"] + (row * HD + 64 + lane))
    gpu.barrier()


@flyc.jit
def kda_recur(c, k, req, h, ch):
    """State rows 16 ch .. of head h: the recurrence over the L tokens, a state
    written a token, bf16 outputs to LDS ``ol`` and their partial norms (ONRM).
    A token costs three LDS reads (q, k, decay): the row's v and the betas are
    read for every token first, the outputs stored after the last."""
    L, tid, lane = c["L"], c["tid"], c["lane"]
    v = tid // 32
    k0 = (tid % 32) * 4
    # See kda_conv_store: negative is the "no state" marker, row 0 a real slot.
    live0 = k["slot0"] >= 0
    stv = [live0.select(k["st"][e], fx.Float32(0.0)) for e in range(4)]
    vl = [fx.ptr_load(c["vloc"] + (v * L + j)) for j in range(L)]
    bt = [fx.ptr_load(c["beta"] + j) for j in range(L)]

    def ld4(at):
        w = fx.Vector(fx.ptr_load(at, result_type=fx.Vector.make_type(4, fx.Float32)))
        return [w[e] for e in range(4)]

    # every token's q / k / decay words read before the first token's math: one
    # LDS round trip, not two a token on the recurrence's chain (the scheduler
    # otherwise reads them a token at a time into the same registers)
    qs = [ld4(c["qkl"] + ((2 * j) * HD + k0)) for j in range(L)]
    ks = [ld4(c["qkl"] + ((2 * j + 1) * HD + k0)) for j in range(L)]
    ds = [ld4(c["decay"] + (j * HD + k0)) for j in range(L)]
    rocdl.sched_barrier(0)
    outs = []
    for j in range_constexpr(L):
        qv, kv, dk = qs[j], ks[j], ds[j]
        stv = [stv[e] * dk[e] for e in range(4)]
        p = stv[0] * kv[0] + stv[1] * kv[1] + stv[2] * kv[2] + stv[3] * kv[3]
        p = butterfly(p, (16, 8, 4, 2, 1))
        vn = (vl[j] - p) * bt[j]
        stv = [stv[e] + vn * kv[e] for e in range(4)]
        o = stv[0] * qv[0] + stv[1] * qv[1] + stv[2] * qv[2] + stv[3] * qv[3]
        o = bf16r(butterfly(o, (16, 8, 4, 2, 1)))
        o = live0.select(o, fx.Float32(0.0))
        if const_expr(not c["ring"]):
            slot = k["slots"][j]
            if (slot >= 0) & live0:
                store_state(c, slot=slot, off=k["head_off"], stv=stv)
        outs.append(o)
    if lane % 32 == 0:
        for j in range_constexpr(L):
            fx.ptr_store(outs[j], c["ol"] + (j * VCH + v))
    gpu.barrier()
    if tid < L:
        ss = fx.Float32(0.0)
        for e in range_constexpr(VCH):
            x = fx.ptr_load(c["ol"] + (tid * VCH + e))
            ss = ss + x * x
        c["put"](c["onrm"], ((req * NH + h) * L + tid) * NVCH + ch, ss)
    gpu.barrier()


@flyc.jit
def kda_ring(c, k, h, ch):
    """Chunk 0's ring rows of the head's gate and beta, from LDS, on the conv
    threads' waves (they poll nothing after ``kda_front``)."""
    L, tid = c["L"], c["tid"]
    a = c["args"]
    x = tid - CV0
    if (k["slot_c"] >= 0) & (ch == 0):
        if (x >= 0) & (x < L * 32):
            t = x // 32
            kk = (x % 32) * 4
            bo.buffer_store(
                fx.Vector(
                    fx.ptr_load(
                        c["gl"] + (t * HD + kk),
                        result_type=fx.Vector.make_type(4, fx.Float32),
                    )
                ),
                rsrc(a["ring_g"] + fx.Int64(k["slot_c"]) * fx.Int64(a["rg_seq"]) * 4),
                (h * a["ring_len"] + t) * HD + kk,
            )
        if (x >= 0) & (x < L):
            bo.buffer_store(
                fx.ptr_load(c["beta"] + x),
                rsrc(a["ring_b"] + fx.Int64(k["slot_c"]) * fx.Int64(a["rb_seq"]) * 4),
                h * a["ring_len"] + x,
            )


@flyc.jit
def kda_conv_store(c, k):
    """The spec conv update's new state of the owned channels. A negative slot
    is the "no state" marker, matching SGLang's null_block_id = -1 convention;
    row 0 is an ordinary slot. The address already clamps with max(slot, 0), so
    the two agree."""
    L, sl = c["L"], c["SL"]
    a = c["args"]
    if k["own"] & (k["slot_c"] >= 0):
        rs = rsrc(k["cs"])
        for j in range_constexpr(sl):
            nv = k["old"][j] if j < sl - L else k["xv"][j - (sl - L)]
            bo.buffer_store(
                fx.Float32(nv).to(fx.BFloat16), rs, k["co"] + j * a["cs_tok"]
            )


@flyc.jit
def kda_norm(c, k, req, h, ch):
    """Rows 16 ch ..: gated RMSNorm over the head's 128 (every chunk's partial,
    summed in chunk order; g2 from ``kda_front``'s poll) -> core_out."""
    L, tid = c["L"], c["tid"]
    a = c["args"]
    g2 = pin_layout(L)["g2"][1]
    if tid < L * VCH:
        j = tid // VCH
        e = tid % VCH
        # the head's 8 partials of token j, two a thread (a load a wave)
        q2 = 2 * (e % (NVCH // 2))
        got = c["poll"]([(c["onrm"], ((req * NH + h) * L + j) * NVCH + q2, 2)])
        if e < NVCH // 2:
            fx.ptr_store(f32_of(got[0][0]), c["nrm"] + (j * NVCH + q2))
            fx.ptr_store(f32_of(got[0][1]), c["nrm"] + (j * NVCH + q2 + 1))
    gpu.barrier()
    if tid < L * VCH:
        j = tid // VCH
        e = tid % VCH
        vr = ch * VCH + e
        ss = fx.ptr_load(c["nrm"] + j * NVCH)
        for q in range_constexpr(1, NVCH):
            ss = ss + fx.ptr_load(c["nrm"] + (j * NVCH + q))
        r = hw_rsq(ss * fx.Float32(1.0 / HD) + fx.Float32(c["onorm_eps"]))
        y = (
            fx.ptr_load(c["ol"] + (j * VCH + e))
            * r
            * k["on_w"]
            * sigmoid(fx.ptr_load(c["fa"] + (g2 + j * VCH + e)))
        )
        bo.buffer_store(
            y.to(fx.BFloat16), rsrc(a["core_out"]), (req * L + j) * PROJ + h * HD + vr
        )
    gpu.barrier()


@flyc.jit
def kda_tasks(c, on, tls):
    s, L, tid, bid = c["S"], c["L"], c["tid"], c["bid"]
    for task in range(bid, c["tasks"], BLOCKS):
        req = task // (NH * NVCH)
        h = (task // NVCH) % NH
        ch = task % NVCH
        if const_expr(c["one"] == c["tasks"]):
            # every task's CTA holds a row group (group = task = CTA, one task
            # a CTA): its weights go out first, at kernel start or (a seam
            # CTA) right after the seam, and the task's own loads queue behind
            # them; x is polled after both, as before
            ops = gemv_loads(c, task, range(PER_WAVE))
            k = kda_stage(c, req, h, ch)
            stamp(on, tls, tid, 7)
            gemv_one(c, task, ops)
        else:
            k = kda_stage(c, req, h, ch)
            stamp(on, tls, tid, 7)
            # this CTA's row group of in_proj (group ``bid``), behind its first
            # task's loads: the task then waits on PROJ with everything else in
            if task < c["one"]:
                gemv_one(c, task, gemv_loads(c, task, range(PER_WAVE)))
        kda_stage_late(c, k, req, h, ch)
        kda_front(c, k, req, h, ch)
        stamp(on, tls, tid, 9)
        kda_recur(c, k, req, h, ch)
        stamp(on, tls, tid, 10)
        # The task's last stores, on the conv threads' waves, which only wait
        # from here on: they drain under the norm's hand-off. The new conv
        # state overwrites the window every chunk of the head read in its
        # ``kda_stage``. With a row group on every task's CTA (group = task =
        # CTA) that is safe here: this task's ``kda_front`` returned the head's
        # q rows, which the head's 8 CTAs put in ``gemv_one``, each after x was
        # in its LDS, so behind its ``kda_stage`` loads (a wave's loads return
        # in issue order; x is loaded after the task's loads in either order
        # of the row group's weights and ``kda_stage``). Otherwise it waits for the norm's poll: every chunk
        # of the head had its window before the partial that poll sees.
        if const_expr(c["ring"]):
            kda_ring(c, k, h, ch)
        if const_expr(c["one"] == c["tasks"]):
            kda_conv_store(c, k)
        kda_norm(c, k, req, h, ch)
        if const_expr(c["one"] != c["tasks"]):
            kda_conv_store(c, k)
        stamp(on, tls, tid, 11)


# ---------------------------------------------------------------- kernel
_BUILDS: dict = {}


def build(key: KdaPreBuild):
    if key in _BUILDS:
        return _BUILDS[key]
    s, L = key.tokens, key.qlen
    ns = key.nblocks + 1
    lay = scratch_layout(key)
    xrow = HIDDEN + LDS_PAD
    assert s * xrow * 2 + 2 * GACC * 4 <= 150 * 1024, "x rows exceed LDS"
    assert L <= 16 and key.nblocks >= 1
    pin_words = pin_layout(L)["end"][1]
    assert CV0 + max(NCV, L * 32) <= THREADS

    @fx.struct
    class AttnLds:
        vals: fx.Array[fx.Float32, s * ns * COLS, 16]

    @fx.struct
    class GemvLds:
        xl: fx.Array[fx.Int32, s * xrow // 2, 16]
        gacc: fx.Array[fx.Float32, 2 * GACC, 16]

    @fx.struct
    class KdaLds:
        pin: fx.Array[fx.Float32, pin_words, 16]
        qkl: fx.Array[fx.Float32, L * 2 * HD, 16]
        decay: fx.Array[fx.Float32, L * HD, 16]
        vloc: fx.Array[fx.Float32, L * VCH, 16]
        ol: fx.Array[fx.Float32, L * VCH, 16]
        beta: fx.Array[fx.Float32, 16, 16]
        nrm: fx.Array[fx.Float32, L * NVCH, 16]
        gl: fx.Array[fx.Float32, L * HD if key.ring else 4, 16]

    @fx.union
    class RoleLds:
        attn: AttnLds
        gemv: GemvLds
        kda: KdaLds

    @fx.struct
    class Smem:
        red: fx.Array[fx.Float32, WAVES * 64 * 4, 16]
        tls: fx.Array[fx.Int64, TL_POINTS, 16]

    keyed = key_tuple(key, SOURCES)
    name = (
        f"k3_mono_kda_pre_s{s}_l{L}_nb{key.nblocks}_d{int(key.delta)}"
        f"_g{int(key.debug)}_t{int(key.timeline)}_r{int(key.ring)}"
        + ("_ic" if key.init_committed else "")
        + (f"_w{key.wfmt}" if key.wfmt != W_BF16 else "")
        + ("_b1" if key.state_bf16 else "")
        + ("_sf" if key.split_fab else "")
    )

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kda_pre(
        prefix: Int64,
        delta: Int64,
        blocks: Int64,
        blk_sm: Int32,
        blk_sr: Int32,
        ares_nw: Int64,
        ares_qk: Int64,
        in_nw: Int64,
        w_in: Int64,
        w_fb: Int64,
        conv_w: Int64,
        conv_st: Int64,
        cs_seq: Int32,
        cs_dim: Int32,
        cs_tok: Int32,
        a_log: Int64,
        dt_bias: Int64,
        on_w: Int64,
        rstate: Int64,
        rs_seq: Int32,
        st_idx: Int64,
        st_stride: Int32,
        num_acc: Int64,
        ring_k: Int64,
        ring_v: Int64,
        ring_g: Int64,
        ring_b: Int64,
        rk_seq: Int32,
        rv_seq: Int32,
        rg_seq: Int32,
        rb_seq: Int32,
        ring_len: Int32,
        rstate0: Int64,
        rs0_seq: Int32,
        init_slot: Int64,
        core_out: Int64,
        x_dbg: Int64,
        proj_dbg: Int64,
        w_ins: Int64,
        w_in_fab: Int64,
        scratch: Int64,
        layer: Int32,
        epoch: Int64,
        tl: Int64,
    ):
        _ = keyed
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        alloc = fx.SharedAllocator()
        lds = alloc.allocate(Smem).peek()
        role = alloc.allocate(RoleLds)
        al, gl, kl = role.attn.peek(), role.gemv.peek(), role.kda.peek()
        mb = Mailbox(step_tag(epoch, layer) - 1)
        c = {
            "S": s,
            "L": L,
            "NS": ns,
            "NB": key.nblocks,
            "SL": key.state_len,
            "tid": tid,
            "bid": bid,
            "lane": tid % 64,
            "wave": tid // 64,
            "delta": key.delta,
            "debug": key.debug,
            "eps": key.eps,
            "out_eps": key.out_eps,
            "onorm_eps": key.onorm_eps,
            "lb": key.lower_bound,
            "tasks": (s // L) * NH * NVCH,
            "one": min((s // L) * NH * NVCH, MAX_ONE),
            "write_idx": key.write_idx,
            "ring": key.ring,
            "init_committed": key.init_committed,
            "wfmt": key.wfmt,
            "state_bf16": key.state_bf16,
            "split_fab": key.split_fab,
            "gate_local": False,
            "put": mb.put,
            "poll": mb.poll,
            "red": lds.red.ptr,
            "vals": al.vals.ptr,
            "xl": gl.xl.ptr,
            "gacc": gl.gacc.ptr,
            "fa": kl.pin.ptr,  # f_a is the head of pin
            "nrm": kl.nrm.ptr,
            "gl": kl.gl.ptr,
            "qkl": kl.qkl.ptr,
            "decay": kl.decay.ptr,
            "vloc": kl.vloc.ptr,
            "ol": kl.ol.ptr,
            "beta": kl.beta.ptr,
            "xbuf": scratch + fx.Int64(lay["x"][0]),
            "args": {
                "prefix": prefix,
                "delta": delta,
                "blocks": blocks,
                "blk_sm": blk_sm,
                "blk_sr": blk_sr,
                "ares_nw": ares_nw,
                "ares_qk": ares_qk,
                "in_nw": in_nw,
                "w_in": w_in,
                "w_fb": w_fb,
                "conv_w": conv_w,
                "conv_st": conv_st,
                "cs_seq": cs_seq,
                "cs_dim": cs_dim,
                "cs_tok": cs_tok,
                "a_log": a_log,
                "dt_bias": dt_bias,
                "on_w": on_w,
                "rstate": rstate,
                "rs_seq": rs_seq,
                "st_idx": st_idx,
                "st_stride": st_stride,
                "num_acc": num_acc,
                "ring_k": ring_k,
                "ring_v": ring_v,
                "ring_g": ring_g,
                "ring_b": ring_b,
                "rk_seq": rk_seq,
                "rv_seq": rv_seq,
                "rg_seq": rg_seq,
                "rb_seq": rb_seq,
                "ring_len": ring_len,
                "rstate0": rstate0,
                "rs0_seq": rs0_seq,
                "init_slot": init_slot,
                "core_out": core_out,
                "x_dbg": x_dbg,
                "proj_dbg": proj_dbg,
                "w_ins": w_ins,
                "w_in_fab": w_in_fab,
            },
        }
        for region in ("part", "wgt", "msq", "xrdy", "proj", "onrm"):
            c[region] = sreg(scratch, lay[region][0], region)
        on, tls = key.timeline, lds.tls.ptr
        c["on"], c["tls"] = on, tls
        stamp_begin(on, tls, tid, TL_POINTS)
        if bid < NA:
            # every round's block / prefix words before the first LDS store, and
            # the mix's norm words across the seam's waits
            sld = slice_loads(c, bid)
            stage_slice(c, bid, sld)
            stamp(on, tls, tid, 1)
            if bid < s:
                stage_gate(c, bid)
            stamp(on, tls, tid, 2)
            stage_mix(c, bid, sld)
            stamp(on, tls, tid, 3)
        # in_proj's row groups: group ``bid`` on a CTA with a KDA task (in
        # ``kda_tasks``), two each on the CTAs after those
        rg0 = c["one"] + 2 * (bid - c["one"])
        if (bid >= c["one"]) & (rg0 < GEMV_TASKS):
            gemv_two(c, rg0)
        kda_tasks(c, on, tls)
        stamp_flush(on, tls, tl, tid, bid, TL_POINTS)

    @flyc.jit
    def launch(
        prefix: Int64,
        delta: Int64,
        blocks: Int64,
        blk_sm: Int32,
        blk_sr: Int32,
        ares_nw: Int64,
        ares_qk: Int64,
        in_nw: Int64,
        w_in: Int64,
        w_fb: Int64,
        conv_w: Int64,
        conv_st: Int64,
        cs_seq: Int32,
        cs_dim: Int32,
        cs_tok: Int32,
        a_log: Int64,
        dt_bias: Int64,
        on_w: Int64,
        rstate: Int64,
        rs_seq: Int32,
        st_idx: Int64,
        st_stride: Int32,
        num_acc: Int64,
        ring_k: Int64,
        ring_v: Int64,
        ring_g: Int64,
        ring_b: Int64,
        rk_seq: Int32,
        rv_seq: Int32,
        rg_seq: Int32,
        rb_seq: Int32,
        ring_len: Int32,
        rstate0: Int64,
        rs0_seq: Int32,
        init_slot: Int64,
        core_out: Int64,
        x_dbg: Int64,
        proj_dbg: Int64,
        w_ins: Int64,
        w_in_fab: Int64,
        scratch: Int64,
        layer: Int32,
        epoch: Int64,
        tl: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        kda_pre(
            prefix,
            delta,
            blocks,
            blk_sm,
            blk_sr,
            ares_nw,
            ares_qk,
            in_nw,
            w_in,
            w_fb,
            conv_w,
            conv_st,
            cs_seq,
            cs_dim,
            cs_tok,
            a_log,
            dt_bias,
            on_w,
            rstate,
            rs_seq,
            st_idx,
            st_stride,
            num_acc,
            ring_k,
            ring_v,
            ring_g,
            ring_b,
            rk_seq,
            rv_seq,
            rg_seq,
            rb_seq,
            ring_len,
            rstate0,
            rs0_seq,
            init_slot,
            core_out,
            x_dbg,
            proj_dbg,
            w_ins,
            w_in_fab,
            scratch,
            layer,
            epoch,
            tl,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    _BUILDS[key] = launch
    return launch


def ptr(t):
    return 0 if t is None else t.data_ptr()


def kda_pre(
    key: KdaPreBuild,
    *,
    prefix,
    delta,
    blocks,
    ares_nw,
    ares_qk,
    in_nw,
    w_in,
    w_fb,
    conv_w,
    conv_state,
    a_log,
    dt_bias,
    on_w,
    rstate,
    st_idx,
    num_acc,
    core_out,
    scratch,
    layer,
    epoch,
    x_dbg=None,
    proj_dbg=None,
    tl=None,
    ring=None,
    rstate0=None,
    init_slot=None,
    w_in_scale=None,
    w_in_fab=None,
):
    """Host launcher. ``conv_state`` [slots, dim, state_len] or a transposed view
    of [slots, state_len, dim] (strides read); ``rstate`` [slots, 12, 128, 128]
    fp32, or bf16 with ``key.state_bf16`` (``rstate0`` likewise); ``st_idx``
    [R, >= L] int32; ``scratch`` zeroed before the step's first layer (tags are
    a layer's); ``epoch`` a device int32 bumped once a step and ``layer`` this
    launch's slot below ``TAG_SLOTS``. ``w_in`` is in ``key.wfmt``, with
    ``w_in_scale`` its fp32 scale a row when that is FP8. ``blocks`` is
    [tokens, rows, hidden]; a block-write layer stores the updated prefix at
    row ``write_idx``, so the bank has to be longer than that index. The store
    is not bounds-checked."""
    if key.write_idx >= 0:
        assert blocks.size(1) > key.write_idx, (
            f"the block-write row is {key.write_idx}, past a bank of "
            f"{blocks.size(1)} rows {tuple(blocks.shape)}"
        )
    if key.split_fab:
        assert key.wfmt != W_BF16 and w_in_fab is not None
        assert w_in.dtype == torch.float8_e4m3fn and tuple(w_in.shape) == (FA_0, HIDDEN)
        assert w_in.is_contiguous()
        assert w_in_fab.dtype == torch.float8_e4m3fn and tuple(w_in_fab.shape) == (
            NPROJ - FA_0,
            HIDDEN,
        )
        assert w_in_fab.is_contiguous()
        assert (
            w_in_scale is not None
            and w_in_scale.dtype == torch.float32
            and w_in_scale.numel() >= NPROJ
            and w_in_scale.is_contiguous()
        )
    else:
        wfmt.check(fmt=key.wfmt, w=w_in, scale=w_in_scale, rows=NPROJ, k=HIDDEN)
    want = state_dtype(key)
    assert rstate.dtype == want and rstate[0].numel() == NH * HD * HD, rstate.dtype
    assert rstate[0].is_contiguous(), (
        "a slot's state must be dense; slots may be strided"
    )
    if key.init_committed:
        assert rstate0 is not None and init_slot is not None
        assert rstate0.dtype == want and rstate0[0].numel() == NH * HD * HD
        assert rstate0[0].is_contiguous()
    assert conv_state.dtype == torch.bfloat16
    # the launch writes its whole layout; a short buffer is overrun, not refused
    assert scratch.numel() >= scratch_bytes(key), (scratch.numel(), scratch_bytes(key))
    assert (ring is not None) == key.ring, (
        "a ring build takes the ring rows, and only it"
    )
    if ring is None:
        rk = rv = rg = rb = None
        seqs, ring_len = (0, 0, 0, 0), 0
    else:
        # [slots, heads, ring_len, 128] bf16 k / v and fp32 g; [slots, heads, ring_len] fp32 beta
        rk, rv, rg, rb = ring
        ring_len = rk.shape[2]
        assert (
            rk.dtype == rv.dtype == torch.bfloat16
            and rg.dtype == rb.dtype == torch.float32
        )
        assert ring_len >= key.qlen, f"a ring of {ring_len} rows for {key.qlen} tokens"
        for t in (rk, rv, rg):
            assert t.shape[1:] == (NH, ring_len, HD) and t[0].is_contiguous()
        assert rb.shape[1:] == (NH, ring_len) and rb[0].is_contiguous()
        seqs = (rk.stride(0), rv.stride(0), rg.stride(0), rb.stride(0))
    _run_compiled(
        build(key),
        prefix.data_ptr(),
        ptr(delta),
        blocks.data_ptr(),
        blocks.stride(0),
        blocks.stride(1),
        ares_nw.data_ptr(),
        ares_qk.data_ptr(),
        in_nw.data_ptr(),
        w_in.data_ptr(),
        w_fb.data_ptr(),
        conv_w.data_ptr(),
        conv_state.data_ptr(),
        conv_state.stride(0),
        conv_state.stride(1),
        conv_state.stride(2),
        a_log.data_ptr(),
        dt_bias.data_ptr(),
        on_w.data_ptr(),
        rstate.data_ptr(),
        rstate.stride(0),
        st_idx.data_ptr(),
        st_idx.stride(0),
        num_acc.data_ptr(),
        ptr(rk),
        ptr(rv),
        ptr(rg),
        ptr(rb),
        *seqs,
        ring_len,
        ptr(rstate0),
        0 if rstate0 is None else rstate0.stride(0),
        ptr(init_slot),
        core_out.data_ptr(),
        ptr(x_dbg),
        ptr(proj_dbg),
        ptr(w_in_scale),
        ptr(w_in_fab),
        scratch.data_ptr(),
        layer,
        epoch.data_ptr(),
        ptr(tl),
        torch.cuda.current_stream(),
    )
