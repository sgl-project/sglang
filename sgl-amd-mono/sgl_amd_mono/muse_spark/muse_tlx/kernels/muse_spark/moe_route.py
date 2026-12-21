"""The router and top-8 expert choice of one Muse Spark rank.

* router, 16 tasks of 16 experts (for each pair of rows past one row): each rank computes the logits' partial
  sums over its 1024 owned hidden columns, split into the ``alpha h`` term (``lg2``, ready before attention ends)
  and the ``beta b`` term (``lg``), and puts them into every rank. It sums ``b`` from the ranks' o_proj partials
  (``red``) itself, so it does not wait for tail1.
* topk, one task per row: the logits from every rank's partial sums and the norm scales from ``ss1``, the
  sigmoid scores plus the bias, and the 8 best choices by an asm loop over the wave; it publishes the 8 expert ids
  and their normalized weights in ``route``.

Notes:
  * topk polls ``lg`` and ``ss1`` in two asm calls: their index tensors have different shapes, and one
    ``tl.inline_asm_elementwise`` takes operands of one shape.
  * The top-8 asm runs as ``tl.inline_asm_elementwise(pack=4)`` over the 4 choices a lane holds: every output gets
    4 registers per thread.
"""

from __future__ import annotations

import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from .. import schedule
from .._tlx import asm_multi, fma_in_layout
from ..glayouts import blocked, pin, sliced
from ..plan import Stage, placement

WORLD = tl.constexpr(8)
HIDDEN = tl.constexpr(8192)
OWNED = tl.constexpr(1024)
TAIL_TASKS = tl.constexpr(8)
SUMS = tl.constexpr(4)
POST_EPS = tl.constexpr(1e-8)
PRE_EPS = tl.constexpr(1e-5)

EXPERTS = tl.constexpr(256)
TOP_K = tl.constexpr(8)
ROUTER_TASKS = tl.constexpr(16)
ROUTER_ROWS = tl.constexpr(16)
ROW_PAIR = tl.constexpr(2)
ROUTER_SCALE = tl.constexpr(0.17677669529663687)
LOWEST_CHOICE = tl.constexpr(-3.4028234663852886e38)  # -FLT_MAX

PEERS = ("lg", "lg2")


def regions():
    return (("lg", int(WORLD) * int(EXPERTS)), ("lg2", int(WORLD) * int(EXPERTS)), ("route", 2 * int(TOP_K)))


def stages(bases, rows):
    router, topk = placement(bases, ("router", "topk"))
    return (
        Stage("router", int(ROUTER_TASKS) * (1 if rows == 1 else -(-rows // int(ROW_PAIR))), router, reads=("red", ),
              writes=("lg", "lg2")),
        Stage("topk", rows, topk, reads=("lg", "lg2", "ss1"), writes=("route", )),
    )


# ----------------------------------------------------------------------------------------- attn_tail helpers
@triton.jit
def cvt(x, L: tl.constexpr):
    return pin(tlx.release_layout(x), L)


@triton.jit
def _ld(base, off, L: tl.constexpr):
    """``base[off]`` in layout ``L`` as a buffer load: Triton's coalesce pass re-lays out every tensor-of-pointers
    load to its own blocked layout (then converts back to the pinned one through LDS); buffer loads keep ``L``."""
    return pin(tlx.buffer_load(base, pin(off, L)), L)


@triton.constexpr_function
def sums_layout(num_warps):
    return blocked([1, int(SUMS)], [64, 1], [num_warps, 1], [1, 0])


@triton.jit
def sums_index(num_warps: tl.constexpr):
    sl: tl.constexpr = sums_layout(num_warps)
    rt_ = pin(tl.arange(0, WORLD * TAIL_TASKS), sliced(1, sl))[:, None]
    q = pin(tl.arange(0, SUMS), sliced(0, sl))[None, :]
    return pin(rt_ * SUMS + q, sl)


@triton.jit
def norm_scales(got):
    sl: tl.constexpr = sums_layout(tlx.num_warps())
    total = tl.sum(pin(got.to(tl.float32, bitcast=True), sl), axis=0)  # [SUMS]
    q = pin(tl.arange(0, SUMS), sliced(0, sl))
    ss_b = tl.sum(tl.where(q == 0, total, 0.0), axis=0)
    ss_bb = tl.sum(tl.where(q == 1, total, 0.0), axis=0)
    ss_x = tl.sum(tl.where(q == 2, total, 0.0), axis=0)
    ss_ah = tl.sum(tl.where(q == 3, total, 0.0), axis=0)
    inv = tl.rsqrt(ss_b / HIDDEN + POST_EPS)
    ss_h = tl.maximum(inv * inv * ss_bb + 2.0 * inv * ss_x + ss_ah, 0.0)
    return inv, tl.rsqrt(ss_h / HIDDEN + PRE_EPS)


# ----------------------------------------------------------------------------------------- router
@triton.jit
def _owned_b(got, src, L: tl.constexpr, AX: tl.constexpr):
    """``b`` (FP32 of the BF16 rounding) from the 8 ranks' o_proj partial pairs ``got``
    of ``red`` (``src`` along axis ``AX``), summed in rank order as tail1 sums them; returns ``(lo, hi)``. tail1
    starts from zeros: 0 + x is x (and +0 for -0), as is rank 0's term summed with zeros, so rank 0's term starts
    the sum."""
    lo_all = (got << 16).to(tl.float32, bitcast=True)
    hi_all = (got & -65536).to(tl.float32, bitcast=True)
    sel = pin(tl.broadcast_to(src, got.shape), L)
    lo = tl.sum(tl.where(sel == 0, lo_all, 0.0), axis=AX)
    hi = tl.sum(tl.where(sel == 0, hi_all, 0.0), axis=AX)
    for p in tl.static_range(1, WORLD):
        lo += tl.sum(tl.where(sel == p, lo_all, 0.0), axis=AX)
        hi += tl.sum(tl.where(sel == p, hi_all, 0.0), axis=AX)
    return lo.to(tl.bfloat16).to(tl.float32), hi.to(tl.bfloat16).to(tl.float32)


@triton.jit
def router_stage(mb, task, w, pre_gain, h, alpha, beta, RANK: tl.constexpr):
    if schedule.rows(mb.plan) == 1:
        _router_row(mb, task, w, pre_gain, h, alpha, beta, RANK)
    else:
        _router_rows(mb, task, w, pre_gain, h, alpha, beta, RANK)


@triton.jit
def _router_row(mb, task, w, pre_gain, h, alpha, beta, RANK: tl.constexpr):
    nw: tl.constexpr = tlx.num_warps()
    wl: tl.constexpr = blocked([1, 4], [2, 32], [1, nw], [1, 0])
    e = task * ROUTER_ROWS + pin(tl.arange(0, ROUTER_ROWS), sliced(1, wl))
    k = pin(tl.arange(0, OWNED), sliced(0, wl))
    weights = _ld(w, e[:, None] * OWNED + k[None, :], wl)
    S: tl.constexpr = sliced(0, wl)
    gain = _ld(pre_gain, k, S)
    ahg = _ld(alpha, k, S) * _ld(h, k, S) * gain
    bg = _ld(beta, k, S) * gain
    # The puts go out from one value a lane (the layout Triton's coalesce pass gives a 16-value put).
    PL: tl.constexpr = blocked([1], [64], [nw], [0])
    e_p = cvt(e, PL)
    word2 = cvt(tl.sum(weights * ahg[None, :], axis=1).to(tl.int32, bitcast=True), PL)
    for p in tl.static_range(WORLD):
        mb.put_peer("lg2", p, RANK * EXPERTS + e_p, word2)
    # b of each column in the columns' own layout: every column polls its pair of red from the 8 ranks and takes
    # its half (the router sums b itself, without a hop through tail1).
    src = pin(tl.arange(0, WORLD), sliced(1, wl))[:, None]
    got = mb.poll_pinned("red", pin(src * (OWNED // 2) + k[None, :] // 2, wl), wl)
    lo, hi = _owned_b(got, src, wl, 0)
    v = tl.where(k % 2 == 0, lo, hi) * bg
    word = cvt(tl.sum(weights * v[None, :], axis=1).to(tl.int32, bitcast=True), PL)
    for p in tl.static_range(WORLD):
        mb.put_peer("lg", p, RANK * EXPERTS + e_p, word)


@triton.jit
def _router_rows(mb, task, w, pre_gain, h, alpha, beta, RANK: tl.constexpr):
    R: tl.constexpr = schedule.rows(mb.plan)
    RP: tl.constexpr = ROW_PAIR
    nw: tl.constexpr = tlx.num_warps()
    first = (task // ROUTER_TASKS) * ROW_PAIR
    task = task % ROUTER_TASKS
    wl: tl.constexpr = blocked([2, 16], [1, 64], [nw, 1], [1, 0])
    e = task * ROUTER_ROWS + pin(tl.arange(0, ROUTER_ROWS), sliced(1, wl))
    k = pin(tl.arange(0, OWNED), sliced(0, wl))
    col = pin(pin(tl.arange(0, RP), sliced(0, wl))[None, :], wl)
    S: tl.constexpr = sliced(0, wl)
    weights = _ld(w, e[:, None] * OWNED + k[None, :], wl)
    gain = _ld(pre_gain, k, S)
    ag = _ld(alpha, k, S) * gain
    bg = _ld(beta, k, S) * gain
    at = pin(mb.row_offset(first + col) + RANK * EXPERTS + e[:, None], wl)
    put = pin((first + col < R) & (e[:, None] >= 0), wl)
    lg2 = pin(tl.zeros([ROUTER_ROWS, RP], tl.float32), wl)
    for r in tl.static_range(RP):
        ahg = pin(ag * _ld(h, tl.minimum(first + r, R - 1) * OWNED + k, S), S)
        lg2 = pin(tl.where(pin(tl.broadcast_to(col == r, [ROUTER_ROWS, RP]), wl), pin(tl.sum(pin(weights * ahg[None, :], wl), axis=1)[:, None], wl), lg2), wl)
    cl: tl.constexpr = blocked([1, 1], [32, 2], [nw, 1], [1, 0])
    at_c = pin(tlx.release_layout(at), cl)
    put_c = pin(tlx.release_layout(put), cl)
    word2 = pin(tlx.release_layout(lg2.to(tl.int32, bitcast=True)), cl)
    for p in tl.static_range(WORLD):
        mb.put_peer("lg2", p, at_c, word2, mask=put_c)
    # Every row's b, summed here from the ranks' partials in red (one poll), through LDS into the column layout.
    bl: tl.constexpr = blocked([1, 1, 1], [1, 1, 64], [1, 1, nw], [2, 1, 0])
    br = pin(tl.arange(0, RP), sliced(1, sliced(2, bl)))[:, None, None]
    bs = pin(tl.arange(0, WORLD), sliced(0, sliced(2, bl)))[None, :, None]
    bj = pin(tl.arange(0, OWNED // 2), sliced(0, sliced(1, bl)))[None, None, :]
    got = mb.poll_pinned("red", pin(mb.row_offset(first + br) + bs * (OWNED // 2) + bj, bl), bl)
    lo, hi = _owned_b(got, bs, bl, 1)
    b_smem = tlx.local_view(tlx.local_alloc((RP * OWNED, ), tl.float32, 1), 0)
    tlx.local_store(b_smem, tl.reshape(tl.join(lo, hi), [RP * OWNED]))
    tl.debug_barrier()
    lg = pin(tl.zeros([ROUTER_ROWS, RP], tl.float32), wl)
    for r in tl.static_range(RP):
        v = pin(pin(tlx.local_load(tlx.local_slice(b_smem, [r * OWNED], [OWNED])), S) * bg, S)
        lg = pin(tl.where(pin(tl.broadcast_to(col == r, [ROUTER_ROWS, RP]), wl), pin(tl.sum(pin(weights * v[None, :], wl), axis=1)[:, None], wl), lg), wl)
    word = pin(tlx.release_layout(lg.to(tl.int32, bitcast=True)), cl)
    for p in tl.static_range(WORLD):
        mb.put_peer("lg", p, at_c, word, mask=put_c)


# ----------------------------------------------------------------------------------------- top 8
@triton.constexpr_function
def _top8_asm_text():
    """The top-8 asm for ``tl.inline_asm_elementwise(pack=4)``: a lane's 4 choices are one invocation. Eight passes
    each take the wave's largest choice (a DPP max reduction), pick its lowest lane and register, record its id and
    score in lane ``k``'s register 0, and clear it to -inf; the 8 scores' sum ends in ``t``. Operands, 4 each: outputs ids, picks, cw, t (VGPR), masks (SGPR i64: masks[0..3]), any
    (SGPR i64), 3 x SGPR i32 (lane, j, k, best, sid, spick, r[0..3]); inputs choice, score."""
    o = [f"${i}" for i in range(44)]
    ids, picks, cw, t = o[0], o[4], o[8:12], o[12]
    masks = o[16:20]
    any_ = o[20]
    s32 = o[24:36]
    lane, j, k, best, sid, spick = s32[0:6]
    r = s32[6:10]
    c_in, score = o[36:40], o[40:44]
    nop = "s_nop 1"
    a = [f"v_mov_b32 {d}, {x}" for d, x in zip(cw, c_in)]
    a += [
        f"v_mov_b32 {ids}, 0",
        f"v_mov_b32 {picks}, 0",
        f"s_mov_b32 {k}, 0",
        "top8_${:uid}:",
        f"v_max3_f32 {t}, {cw[0]}, {cw[1]}, {cw[2]}",
        f"v_max_f32 {t}, {t}, {cw[3]}",
    ]
    for ctrl in (
            "quad_perm:[1,0,3,2]",
            "quad_perm:[2,3,0,1]",
            "row_half_mirror",
            "row_mirror",
            "row_bcast:15 row_mask:0xa",
            "row_bcast:31 row_mask:0xc",
    ):
        a += [nop, f"v_max_f32_dpp {t}, {t}, {t} {ctrl}"]
    # A VALU reads an SGPR that a VALU (v_readlane) wrote only 2 wait states later, so the compares read
    # a SALU copy (sid, set again below); VALU VGPR -> v_readlane needs one wait state (CDNA4 ISA Table 11).
    a += ["s_nop 0", f"v_readlane_b32 {best}, {t}, 63", f"s_mov_b32 {sid}, {best}"]
    for jj in range(4):
        a += [f"v_cmp_eq_f32_e64 {masks[jj]}, {cw[jj]}, {sid}"]
    a += [
        f"s_or_b64 {any_}, {masks[0]}, {masks[1]}",
        f"s_or_b64 {any_}, {any_}, {masks[2]}",
        f"s_or_b64 {any_}, {any_}, {masks[3]}",
        f"s_ff1_i32_b64 {lane}, {any_}",
        f"s_mov_b32 {j}, 3",
    ]
    for jj in (2, 1, 0):
        a += [f"s_bitcmp1_b64 {masks[jj]}, {lane}", f"s_cselect_b32 {j}, {jj}, {j}"]
    # SALU-written lane selects need no software wait.
    a += [f"s_lshl_b32 {sid}, {lane}, 2", f"s_add_u32 {sid}, {sid}, {j}"]
    for jj in range(4):
        a += [f"v_readlane_b32 {r[jj]}, {score[jj]}, {lane}"]
    a += [f"s_mov_b32 {spick}, {r[3]}"]
    for jj in (2, 1, 0):
        a += [f"s_cmp_eq_u32 {j}, {jj}", f"s_cselect_b32 {spick}, {r[jj]}, {spick}"]
    a += [
        f"s_lshl_b64 {any_}, 1, {k}",
        f"v_mov_b32 {t}, {sid}",
        f"v_cndmask_b32_e64 {ids}, {ids}, {t}, {any_}",
        f"v_mov_b32 {t}, {spick}",
        f"v_cndmask_b32_e64 {picks}, {picks}, {t}, {any_}",
    ]
    a += [f"v_mov_b32 {t}, 0xff800000", f"s_lshl_b64 {any_}, 1, {lane}"]
    for jj in range(4):
        a += [
            f"s_cmp_eq_u32 {j}, {jj}",
            f"s_cselect_b64 {masks[jj]}, {any_}, 0",
            f"v_cndmask_b32_e64 {cw[jj]}, {cw[jj]}, {t}, {masks[jj]}",
        ]
    a += [
        f"s_add_u32 {k}, {k}, 1",
        f"s_cmp_lt_u32 {k}, 8",
        "s_cbranch_scc1 top8_${:uid}",
    ]
    p = r + [best, sid, spick, j]
    a += ["s_nop 0"] + [f"v_readlane_b32 {p[i]}, {picks}, {i}" for i in range(8)]
    a += [
        f"v_mov_b32 {t}, {p[0]}",
        f"v_add_f32 {t}, {p[1]}, {t}",
        f"v_mov_b32 {cw[0]}, {p[2]}",
        f"v_add_f32 {cw[0]}, {p[3]}, {cw[0]}",
        f"v_add_f32 {t}, {t}, {cw[0]}",
        f"v_mov_b32 {cw[0]}, {p[4]}",
        f"v_add_f32 {cw[0]}, {p[5]}, {cw[0]}",
        f"v_mov_b32 {cw[1]}, {p[6]}",
        f"v_add_f32 {cw[1]}, {p[7]}, {cw[1]}",
        f"v_add_f32 {cw[0]}, {cw[0]}, {cw[1]}",
        f"v_add_f32 {t}, {t}, {cw[0]}",
    ]
    return "\n".join(a)


@triton.constexpr_function
def _top8_constraints():
    return ",".join(["=&v"] * 16 + ["=&s"] * 8 + ["=&s"] * 12 + ["v"] * 8) + ",~{scc}"


@triton.jit
def _reg0(x):
    """Register 0 of each lane of a ``[256]`` tensor in ``blocked([4], [64], [nw], [0])``: ``[64]``."""
    a, _ = tl.split(tl.reshape(x, [64, 2, 2]))
    b, _ = tl.split(a)
    return b


@triton.jit
def topk_stage(mb, task, bias):
    mb = mb.row(task)
    nw: tl.constexpr = tlx.num_warps()
    ll: tl.constexpr = blocked([WORLD, 1], [1, 64], [1, nw], [0, 1])
    src = pin(tl.arange(0, WORLD), sliced(1, ll))
    e = pin(tl.arange(0, EXPERTS), sliced(0, ll))
    wl: tl.constexpr = blocked([EXPERTS // 64], [64], [nw], [0])
    ew = pin(tl.arange(0, EXPERTS), wl)
    bias_w = _ld(bias, ew, wl)
    at = pin(src[:, None] * EXPERTS + e[None, :], ll)
    got2 = mb.poll_pinned("lg2", at, ll)
    parts2 = pin(got2.to(tl.float32, bitcast=True), ll)
    h0 = tl.sum(tl.where(src[:, None] == 0, parts2, 0.0), axis=0)
    h1 = tl.sum(tl.where(src[:, None] == 1, parts2, 0.0), axis=0)
    h2 = tl.sum(tl.where(src[:, None] == 2, parts2, 0.0), axis=0)
    h3 = tl.sum(tl.where(src[:, None] == 3, parts2, 0.0), axis=0)
    h4 = tl.sum(tl.where(src[:, None] == 4, parts2, 0.0), axis=0)
    h5 = tl.sum(tl.where(src[:, None] == 5, parts2, 0.0), axis=0)
    h6 = tl.sum(tl.where(src[:, None] == 6, parts2, 0.0), axis=0)
    h7 = tl.sum(tl.where(src[:, None] == 7, parts2, 0.0), axis=0)
    # lg and ss1 have index tensors of different shapes, so they poll one after the other, both at system scope
    # (lg and ss1 are peer regions).
    got = mb.poll_scoped("lg", at, "system", ll)
    ss = mb.poll_scoped("ss1", sums_index(nw), "system", sums_layout(nw))
    inv, s = norm_scales(ss)
    parts = pin(got.to(tl.float32, bitcast=True), ll)
    logit = pin(tl.zeros([EXPERTS], tl.float32), sliced(0, ll))
    logit += fma_in_layout(tl.sum(tl.where(src[:, None] == 0, parts, 0.0), axis=0), inv, h0)
    logit += fma_in_layout(tl.sum(tl.where(src[:, None] == 1, parts, 0.0), axis=0), inv, h1)
    logit += fma_in_layout(tl.sum(tl.where(src[:, None] == 2, parts, 0.0), axis=0), inv, h2)
    logit += fma_in_layout(tl.sum(tl.where(src[:, None] == 3, parts, 0.0), axis=0), inv, h3)
    logit += fma_in_layout(tl.sum(tl.where(src[:, None] == 4, parts, 0.0), axis=0), inv, h4)
    logit += fma_in_layout(tl.sum(tl.where(src[:, None] == 5, parts, 0.0), axis=0), inv, h5)
    logit += fma_in_layout(tl.sum(tl.where(src[:, None] == 6, parts, 0.0), axis=0), inv, h6)
    logit += fma_in_layout(tl.sum(tl.where(src[:, None] == 7, parts, 0.0), axis=0), inv, h7)
    logit = pin(logit * s, wl)
    score = pin(1.0 / (1.0 + tl.exp(-(logit * ROUTER_SCALE))), wl)
    # Non-finite low choices (NaN, -inf) clamp to -FLT_MAX, so the top-8 always picks 8
    # distinct experts (the asm removes a pick by writing -inf).
    choice = pin(score + bias_w, wl)
    choice = pin(tl.where(choice >= LOWEST_CHOICE, choice, LOWEST_CHOICE), wl)
    res = asm_multi(
        _top8_asm_text(), _top8_constraints(), [choice, score],
        dtype=(tl.int32, tl.float32, tl.float32, tl.float32, tl.int64, tl.int64, tl.int32, tl.int32, tl.int32),
        is_pure=True, pack=4)
    ids = pin(res[0], wl)
    picked = pin(res[1], wl)
    total = pin(res[3], wl)
    # Register 0 of lane k holds pass k's id and score.
    weight = picked / tl.where(total == 0.0, 1.0, total)
    # Each lane's register 0 as a [64] tensor: one value a lane, the layout Triton's coalesce pass picks for the
    # put, so the put converts nothing.
    slot = _reg0(ew) // 4
    first = slot < TOP_K
    mb.put("route", slot, _reg0(ids), mask=first)
    mb.put("route", TOP_K + slot, _reg0(weight.to(tl.int32, bitcast=True)), mask=first)
