"""Combine, post-expert projection and layer boundary of one Muse Spark rank.

Rank ``r`` owns pooled columns ``512 r ..`` of the expert outputs and hidden columns ``1024 r ..`` of the residual.

* comb1, comb2, 8 tasks of 64 owned pooled columns per row (same CTAs): the rank-order sum of the 8 ranks' BF16 route
  partials, rounded to BF16, times the post-expert gain; then each route's RMS norm over all 4096 columns (one
  exchange of partial sums of squares per route), and the weighted sum of the 8 routes, rounded to BF16, put into
  every rank's ``cmb``.
* unpool, 64 tasks of 16 owned hidden columns (two row groups at 8 or 16 rows): the post-expert projection (BF16
  ``[1024, 4096]``) of every whole combined row, rounded to BF16 (``p``), and ``y = p`` times the post-FFN gain. For
  each row a task puts ``p`` (two BF16 a word), ``alpha h'`` and four partial sums into every rank's ``ffn``, in one
  store per rank.
* out, 16 tasks of 512 hidden columns per row (8 with the fused next-layer QKV projection): the post-FFN norm and
  the next layer's input norm from every rank's ``ffn`` sums, the residual gate ``h'' = beta y inv + alpha h'``, and
  the next attention input, BF16.

Notes:

* every layout is pinned (``glayouts``), including the replicated ones (comb's ``[source, route, pair]`` layout
  repeats the pairs over 2 waves; unpool's ``[row, kind, pair]`` layout repeats rows over waves below 8 rows); their
  polls and puts are pinned (``poll_pinned`` / ``put_peer_pinned``), each thread polling / storing the pairs its
  registers hold;
* a ``where`` on a broadcast condition (``src == p``, ``j2 == 0``, ``k == 0``, ...) takes the condition broadcast to
  the full shape and pinned first (TLXFixup loops on a broadcast pinned condition);
* a poll of index tensors of one layout is one asm and one round trip (``Mailbox.poll_group``); comb2 polls ``ss3``
  and ``route`` in two layouts, so two polls, both at system scope (``ss3`` is a peer region), the route weights
  first.
"""

from __future__ import annotations

import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from .. import bf16, schedule
from .._tlx import barrier, fma_in_layout, lanes, next_pow2
from ..glayouts import blocked, convert, pin, sliced
from ..plan import Stage, placement
from .attn_tail import OWNED
from .dims import HIDDEN, WORLD
from .moe_pool import POOLED, pairs_layout

# As muse_spark/moe_experts.py.
TOP_K = tl.constexpr(8)
OWNED_OUT = tl.constexpr(512)  # output columns a rank reduces: POOLED / WORLD

COMB_TASKS = tl.constexpr(8)
COMB_COLS = tl.constexpr(64)
UNPOOL_TASKS = tl.constexpr(64)
UNPOOL_COLS = tl.constexpr(16)
SUMS = tl.constexpr(4)
OUT_TASKS = tl.constexpr(16)
POST_EPS = tl.constexpr(1e-8)
PRE_EPS = tl.constexpr(1e-5)
AH_AT = tl.constexpr(int(HIDDEN) // 2)  # where ``alpha h'`` starts in ``ffn``
SUMS_AT = tl.constexpr(3 * int(HIDDEN) // 2)  # where the sums start in ``ffn``

PEERS = ("ss3", "cmb", "ffn")


def regions() -> tuple[tuple[str, int], ...]:
    world, k = int(WORLD), int(TOP_K)
    return (
        ("ss3", world * int(COMB_TASKS) * k),  # FP32 [rank][task][route]
        ("cmb", int(POOLED) // 2),  # BF16 pairs of the combined row
        # BF16 pairs of p, FP32 alpha h' [column], then the FP32 sums: [rank][task][sum].
        ("ffn", int(SUMS_AT) + world * int(UNPOOL_TASKS) * int(SUMS)),
        # BF16 words of the next attention input, and a flag per out task: the input of the fused next-layer QKV
        # projection (qnext, not enabled by the runner yet).
        ("anx", int(HIDDEN) // 4),
        ("anxf", int(OUT_TASKS)),
    )


def stages(bases: dict[str, int], rows: int, out_per_row: int, publish: bool) -> tuple[Stage, ...]:
    """Comb1, comb2, unpool and out of ``rows`` token rows, placed by ``bases``. ``out_per_row``: out tasks a row;
    ``publish``: the out tasks also publish the row in ``anx`` / ``anxf`` for a fused next-layer QKV projection."""
    if out_per_row not in (8, 16):
        raise ValueError(f"out tasks a row: 8 or 16, got {out_per_row}")
    comb, unpool, out = placement(bases, ("comb", "unpool", "out"))
    c, u = int(COMB_TASKS) * rows, int(UNPOOL_TASKS) * unpool_halves(rows)
    return (
        Stage("comb1", c, comb, reads=("rr", "route"), writes=("ss3", )),
        Stage("comb2", c, comb, reads=("ss3", ), writes=("cmb", )),
        Stage("unpool", u, unpool, reads=("cmb", "hp"), writes=("ffn", )),
        Stage("out", out_per_row * rows, out, reads=("ffn", ), writes=("anx", "anxf") if publish else ()),
    )


@triton.jit
def _bf16_word(lo, hi):
    return (lo.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF) | (
        hi.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32) << 16)


@triton.constexpr_function
def _comb_layout(num_warps):
    """Comb's ``[source, route, pair]`` layout: the 8 source ranks in a thread's registers, the routes over 2 lanes and
    4 waves, the pairs over 32 lanes (2 waves repeat them)."""
    assert num_warps == 8, "comb lays out 8 waves"
    return blocked([8, 1, 1], [1, 2, 32], [1, 4, 2], [2, 1, 0])


@triton.jit
def comb_stages(mb, task, pen_gain, RANK: tl.constexpr):
    """Comb1 and comb2 task ``task``: owned pooled columns ``64 (task % 8) ..`` of row ``task // 8``.

    Args:
        pen_gain: FP32 ``bf16(w + 1)`` of the post-expert norm, owned columns.
    """
    row, task, _ = schedule.row_task(mb.plan, task, COMB_TASKS)
    mb = mb.row(row)
    nw: tl.constexpr = tlx.num_warps()
    L3: tl.constexpr = _comb_layout(nw)
    L2: tl.constexpr = sliced(0, L3)
    SHAPE: tl.constexpr = [WORLD, TOP_K, COMB_COLS // 2]
    src = pin(tl.arange(0, WORLD), sliced(1, sliced(2, L3)))[:, None, None]
    k = pin(tl.arange(0, TOP_K), sliced(0, sliced(2, L3)))[None, :, None]
    j = pin(tl.arange(0, COMB_COLS // 2), sliced(0, sliced(1, L3)))[None, None, :]
    # The gains load before the poll: a load after a poll would start only when the poll returns.
    jj = pin(tl.arange(0, COMB_COLS // 2), sliced(0, L2))
    c = task * COMB_COLS + 2 * jj
    gain_lo = tl.load(pen_gain + c)
    gain_hi = tl.load(pen_gain + c + 1)
    got = mb.poll_pinned("rr", pin(((src * TOP_K + k) * OWNED_OUT + task * COMB_COLS) // 2 + j, L3), L3)
    lo_all = (got << 16).to(tl.float32, bitcast=True)
    hi_all = (got & -65536).to(tl.float32, bitcast=True)
    # The rank order of the regular path's reduction: 0, then 1, ...
    lo = pin(tl.zeros([TOP_K, COMB_COLS // 2], tl.float32), L2)
    hi = pin(tl.zeros([TOP_K, COMB_COLS // 2], tl.float32), L2)
    sel = pin(tl.broadcast_to(src, SHAPE), L3)  # the condition at the full shape (TLXFixup)
    for p in tl.static_range(WORLD):
        lo += tl.sum(tl.where(sel == p, lo_all, 0.0), axis=0)
        hi += tl.sum(tl.where(sel == p, hi_all, 0.0), axis=0)
    lo = lo.to(tl.bfloat16).to(tl.float32) * gain_lo[None, :]
    hi = hi.to(tl.bfloat16).to(tl.float32) * gain_hi[None, :]
    ssq = tl.sum(lo * lo + hi * hi, axis=1)  # [8 routes]
    RL: tl.constexpr = sliced(1, L2)
    kk = pin(tl.arange(0, TOP_K), RL)
    word = pin(ssq, RL).to(tl.int32, bitcast=True)
    for p in tl.static_range(WORLD):
        mb.put_peer_pinned("ss3", p, (RANK * COMB_TASKS + task) * TOP_K + kk, word, RL)

    tl_: tl.constexpr = blocked([1, 1], [8, 8], [nw, 1], [1, 0])
    rt = pin(tl.arange(0, WORLD * COMB_TASKS), sliced(1, tl_))[:, None]
    kt = pin(tl.arange(0, TOP_K), sliced(0, tl_))[None, :]
    LANES: tl.constexpr = blocked([1], [64], [nw], [0])
    # Two polls at system scope (``ss3`` is a peer region; their layouts differ). The route weights (published
    # before the launch's MoE stages) go first, so the second round trip is not after the wait for the peers' sums.
    got_w = mb.poll_scoped("route", pin(TOP_K + tl.arange(0, TOP_K), LANES), "system", LANES)
    got_s = mb.poll_scoped("ss3", pin(rt * TOP_K + kt, tl_), "system", tl_)
    total = tl.sum(got_s.to(tl.float32, bitcast=True), axis=0)  # [8 routes]
    inv = tl.rsqrt(total / POOLED + POST_EPS)
    scale = convert(inv, RL) * convert(got_w.to(tl.float32, bitcast=True), RL)
    out_lo = tl.sum(lo * scale[:, None], axis=0)
    out_hi = tl.sum(hi * scale[:, None], axis=0)
    CL: tl.constexpr = sliced(0, L2)
    word = pin(_bf16_word(out_lo, out_hi), CL)
    for p in tl.static_range(WORLD):
        mb.put_peer_pinned("cmb", p, (RANK * OWNED_OUT + task * COMB_COLS) // 2 + jj, word, CL)


@triton.constexpr_function
def _sums_layout(num_warps):
    return blocked([1, SUMS], [64, 1], [num_warps, 1], [1, 0])


@triton.jit
def _ffn_norms(mb):
    """The inverse RMS of the post-FFN norm and of the next layer's input norm of ``mb``'s row, from every rank's
    sums in ``ffn``."""
    _pre_poll_sums(mb)
    got = mb.poll_pinned("ffn", _ffn_sums_index(), _sums_layout(tlx.num_warps()))
    return _ffn_scales(got)


@triton.jit
def _pre_poll_sums(mb):
    """``pre_poll`` on 64 of ``ffn``'s sums, spread evenly (each unpool task puts its sums last in its one put)."""
    N: tl.constexpr = WORLD * UNPOOL_TASKS * SUMS
    mb.pre_poll("ffn", SUMS_AT + tl.minimum(lanes() * N // 64, N - 1))


@triton.jit
def _ffn_sums_index():
    """The ``ffn`` pair index of every rank's and task's 4 sums."""
    sl: tl.constexpr = _sums_layout(tlx.num_warps())
    rt = pin(tl.arange(0, WORLD * UNPOOL_TASKS), sliced(1, sl))[:, None]
    qt = pin(tl.arange(0, SUMS), sliced(0, sl))[None, :]
    return pin(SUMS_AT + rt * SUMS + qt, sl)


@triton.jit
def _ffn_scales(got):
    """:func:`_ffn_norms` from the polled sums (:func:`_ffn_sums_index`)."""
    qt = pin(tl.arange(0, SUMS), sliced(0, _sums_layout(tlx.num_warps())))
    total = tl.sum(got.to(tl.float32, bitcast=True), axis=0)  # [4 sums]
    ss_y = tl.sum(tl.where(qt == 0, total, 0.0), axis=0)
    ss_by = tl.sum(tl.where(qt == 1, total, 0.0), axis=0)
    ss_x = tl.sum(tl.where(qt == 2, total, 0.0), axis=0)
    ss_ah = tl.sum(tl.where(qt == 3, total, 0.0), axis=0)
    inv = tl.rsqrt(ss_y / HIDDEN + POST_EPS)
    # The sum of h''^2 over all columns: inv^2 ss_by + 2 inv ss_x + ss_ah.
    ss_h = tl.maximum(inv * inv * ss_by + 2.0 * inv * ss_x + ss_ah, 0.0)
    return inv, tl.rsqrt(ss_h / HIDDEN + PRE_EPS)


@triton.constexpr_function
def unpool_halves(rows):
    """Row groups of unpool: past 4 rows (8 or 16), two tasks of each column block take half the rows each."""
    rows = int(rows)
    return 2 if rows in (8, 16) else 1


@triton.constexpr_function
def _unpool_layout(num_warps):
    """Unpool's ``[row, kind, pair]`` layout: a wave per row, the kinds and the pairs over 8 x 8 lanes."""
    return blocked([1, 1, 1], [1, 8, 8], [num_warps, 1, 1], [2, 1, 0])


@triton.jit
def unpool_stages(mb, task, w, post_gain, alpha, beta, RANK: tl.constexpr):
    """Unpool task ``task``: owned hidden columns ``16 (task % 64) ..`` of row group ``task // 64``.

    Args:
        w: This rank's post-expert projection rows, BF16 ``[1024, 4096]`` (``weights.bf16_tiles``).
        post_gain: FP32 ``bf16(w + 1)`` of the post-FFN norm, all 8192 columns.
        alpha: FP32 residual-gate coefficient of the FFN, owned columns.
        beta: FP32 residual-gate coefficient of the FFN, all 8192 columns.
    """
    H: tl.constexpr = unpool_halves(schedule.rows(mb.plan))
    R: tl.constexpr = schedule.rows(mb.plan) // H
    nw: tl.constexpr = tlx.num_warps()
    # The task's row group: the mailbox view of its first row.
    mb = mb.row((task // UNPOOL_TASKS) * R)
    task = task % UNPOOL_TASKS
    tiles = bf16.load_weight_tiles(
        w,
        nb0=task,
        K=POOLED,
        kit0=0,
        KITS=POOLED // 32,
        SPLIT=8,
        NW=1,
        GROUP=1,
        GROUP_STRIDE=0,
    )
    # The parameters load before the polls: a load after a poll would start only when the poll returns.
    LANES: tl.constexpr = blocked([1], [64], [nw], [0])
    j = pin(tl.arange(0, UNPOOL_COLS // 2), LANES)
    c = task * UNPOOL_COLS + 2 * j
    post_lo = tl.load(post_gain + RANK * OWNED + c)
    post_hi = tl.load(post_gain + RANK * OWNED + c + 1)
    b_lo = tl.load(beta + RANK * OWNED + c)
    b_hi = tl.load(beta + RANK * OWNED + c + 1)
    a_lo = tl.load(alpha + c)
    a_hi = tl.load(alpha + c + 1)
    # Every row's h' of the task's pairs, in the epilogue's [row, pair] layout. Polled before cmb: h' landed long
    # before, so the poll costs no round trip after cmb's; its vmcnt wait covers the weight tiles and parameters
    # issued above, which the GEMV needs before cmb's rows anyway.
    RPP: tl.constexpr = next_pow2(R)
    L3: tl.constexpr = _unpool_layout(nw)
    P2: tl.constexpr = sliced(1, L3)
    hr = pin(tl.arange(0, RPP), sliced(1, P2))[:, None]
    hc = task * UNPOOL_COLS + 2 * pin(tl.arange(0, UNPOOL_COLS // 2), sliced(0, P2))
    hat = pin(mb.row_offset(hr) + hc[None, :], P2)
    hp_lo_w, hp_hi_w = mb.poll_group(("hp", "hp"), (hat, hat + 1), P2)
    if R > 1:
        # Past one row every wave of many CTAs polls several whole rows: one wave spins on hints first.
        mb.row(R - 1).pre_poll_spread("cmb", POOLED // 2)
    x_smem = bf16.load_rows(mb, "cmb", 0, POOLED, R)
    out = bf16.gemv(x_smem, tiles, FIRST=0, ROWS=R)  # [RP, 16]
    RP: tl.constexpr = out.shape[0]
    # split needs a pair's two values in one thread.
    lo, hi = tl.split(tl.reshape(convert(out, pairs_layout(nw)), [RP, UNPOOL_COLS // 2, 2]))
    # Every row at once: [row, kind, pair], a wave per row. Kinds 0 .. 2 are p (both columns), (alpha h')_lo,
    # (alpha h')_hi of the 8 pairs; kind 3 holds the row's 4 sums. One put per peer serves every row.
    SH2: tl.constexpr = [RP, UNPOOL_COLS // 2]
    j2 = pin(tl.broadcast_to(pin(tl.arange(0, UNPOOL_COLS // 2), sliced(0, P2))[None, :], SH2), P2)
    hp_lo = hp_lo_w.to(tl.float32, bitcast=True)
    hp_hi = hp_hi_w.to(tl.float32, bitcast=True)
    p_lo = convert(lo, P2).to(tl.bfloat16).to(tl.float32)
    p_hi = convert(hi, P2).to(tl.bfloat16).to(tl.float32)
    p_word = _bf16_word(p_lo, p_hi).to(tl.float32, bitcast=True)
    CP: tl.constexpr = sliced(0, P2)
    # Each [None, :] of a converted vector is pinned to the parent layout before it meets a [row, pair] tensor:
    # unpinned, TLXFixup's layout reconciliation loops.
    y_lo = p_lo * pin(convert(post_lo, CP)[None, :], P2)
    y_hi = p_hi * pin(convert(post_hi, CP)[None, :], P2)
    a2_lo = pin(convert(a_lo, CP)[None, :], P2)
    a2_hi = pin(convert(a_hi, CP)[None, :], P2)
    b2_lo = pin(convert(b_lo, CP)[None, :], P2)
    b2_hi = pin(convert(b_hi, CP)[None, :], P2)
    ah_lo = a2_lo * hp_lo
    ah_hi = a2_hi * hp_hi
    by_lo = b2_lo * y_lo
    by_hi = b2_hi * y_hi
    s_y = pin(tl.broadcast_to(tl.sum(y_lo * y_lo + y_hi * y_hi, axis=1)[:, None], SH2), P2)
    s_by = pin(tl.broadcast_to(tl.sum(by_lo * by_lo + by_hi * by_hi, axis=1)[:, None], SH2), P2)
    s_x = pin(tl.broadcast_to(tl.sum(ah_lo * by_lo + ah_hi * by_hi, axis=1)[:, None], SH2), P2)
    s_ah = pin(tl.broadcast_to(tl.sum(ah_lo * ah_lo + ah_hi * ah_hi, axis=1)[:, None], SH2), P2)
    sr = tl.where(j2 == 0, s_y, tl.where(j2 == 1, s_by, tl.where(j2 == 2, s_x, s_ah)))
    SH3: tl.constexpr = [RP, 8, UNPOOL_COLS // 2]
    k = pin(tl.broadcast_to(pin(tl.arange(0, 8), sliced(0, sliced(2, L3)))[None, :, None], SH3), L3)
    j3 = pin(tl.broadcast_to(j2[:, None, :], SH3), L3)
    r3 = pin(tl.broadcast_to(pin(tl.arange(0, RP), sliced(1, P2))[:, None][:, None, :], SH3), L3)
    vals = tl.where(
        k == 0,
        pin(tl.broadcast_to(p_word[:, None, :], SH3), L3),
        tl.where(
            k == 1,
            pin(tl.broadcast_to(ah_lo[:, None, :], SH3), L3),
            tl.where(k == 2, pin(tl.broadcast_to(ah_hi[:, None, :], SH3), L3), pin(tl.broadcast_to(sr[:, None, :],
                                                                                                    SH3), L3)),
        ),
    )
    col = RANK * OWNED + task * UNPOOL_COLS + 2 * j3
    idx = mb.row_offset(r3) + tl.where(
        k == 0,
        col // 2,
        tl.where(k < 3, AH_AT + col + k - 1, SUMS_AT + (RANK * UNPOOL_TASKS + task) * SUMS + j3),
    )
    word = pin(vals.to(tl.int32, bitcast=True), L3)
    put = pin(((k < 3) | ((k == 3) & (j3 < SUMS))) & (r3 < R), L3)
    idx = pin(idx, L3)
    for p in tl.static_range(WORLD):
        mb.put_peer_pinned("ffn", p, idx, word, L3, mask=put)


@triton.jit
def out_stage(
    mb,
    task,
    post_gain,
    beta,
    in_gain,
    a_out,
    h_next,
    tap,
    tap_col,
    tap_row,
    RANK: tl.constexpr,
    TAP: tl.constexpr,
    WHOLE_ROWS: tl.constexpr,
    PER_ROW: tl.constexpr,
    PUBLISH: tl.constexpr,
):
    """Out task ``task``: next attention input values ``(8192 / PER_ROW) (task % PER_ROW) ..`` of row ``task //
    PER_ROW`` to ``a_out`` (BF16 ``[rows, 8192]``), from every rank's ``ffn``.

    Args:
        post_gain, beta, in_gain: FP32 post-FFN norm gain, FFN residual-gate coefficient and next layer's input norm
            gain, all 8192 columns.
        h_next: FP32 residual out: whole rows ``[rows, 8192]`` (``WHOLE_ROWS``), else the rank's owned columns
            ``[rows, 1024]``.
        tap, tap_col, tap_row: With ``TAP``, every task also stores its columns of ``bf16(h'')`` at ``tap + row *
            tap_row + tap_col``.
        PUBLISH: Also publish the words in ``anx`` and raise ``anxf`` (the fused next-layer QKV projection).
    """
    row, task, _ = schedule.row_task(mb.plan, task, PER_ROW)
    mb = mb.row(row)
    a_out = a_out + row * HIDDEN
    LANES: tl.constexpr = blocked([1], [64], [tlx.num_warps()], [0])
    WORDS: tl.constexpr = HIDDEN // 2 // PER_ROW
    i = pin(task * WORDS + tl.arange(0, WORDS), LANES)
    c = 2 * i
    post_lo = tl.load(post_gain + c)
    post_hi = tl.load(post_gain + c + 1)
    b_lo = tl.load(beta + c)
    b_hi = tl.load(beta + c + 1)
    in_lo = tl.load(in_gain + c)
    in_hi = tl.load(in_gain + c + 1)
    # Each unpool task puts its columns and its sums in one store, so the columns' poll after the sums' barely waits.
    inv, inv2 = _ffn_norms(mb)
    pw, ah_lo, ah_hi = mb.poll_group(("ffn", "ffn", "ffn"), (i, AH_AT + c, AH_AT + c + 1), LANES)
    # y as unpool computed it: the BF16 projection times the gain.
    y_lo = (pw << 16).to(tl.float32, bitcast=True) * post_lo
    y_hi = (pw & -65536).to(tl.float32, bitcast=True) * post_hi
    h_lo = fma_in_layout(b_lo, y_lo * inv, ah_lo.to(tl.float32, bitcast=True))
    h_hi = fma_in_layout(b_hi, y_hi * inv, ah_hi.to(tl.float32, bitcast=True))
    word = _bf16_word(h_lo * inv2 * in_lo, h_hi * inv2 * in_hi)
    if PUBLISH:
        # First: raise_flag waits for every earlier store of the wave.
        mb.store_words("anx", i, word)
        mb.raise_flag("anxf", task)
    tl.store(a_out.to(tl.pointer_type(tl.int32), bitcast=True) + i, word)
    if WHOLE_ROWS:
        at = h_next + row * HIDDEN + c
        tl.store(at, h_lo)
        tl.store(at + 1, h_hi)
    if not WHOLE_ROWS and task // (PER_ROW // WORLD) == RANK:
        # The owned columns of the residual output.
        at = h_next + row * OWNED + c - RANK * OWNED
        tl.store(at, h_lo)
        tl.store(at + 1, h_hi)
    if TAP:
        # Every task stores its columns of bf16(h'') to its own rank's tap (each rank computes the
        # whole row the same way), written through: the draft reads the tap past the caches.
        t_at = tap + row.to(tl.int64) * tap_row + tap_col
        tl.store(t_at.to(tl.pointer_type(tl.int32), bitcast=True) + i, _bf16_word(h_lo, h_hi), cache_modifier=".wt")
