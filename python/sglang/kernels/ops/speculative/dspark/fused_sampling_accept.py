"""The DSpark chain sampling accept in five kinds of launch, from the target logits.

The eager accept builds the target probabilities with a one-CTA-a-row softmax and
2 x 11 top-p renorm launches (the verify rows, then the simulated bonus row again),
the draft probabilities with their own softmax, and samples the simulated bonus with
``torch.multinomial`` and its checks. Here no probability row is materialized:

1. ``_stats_kernel``: per (row, vocab chunk) the max and sum-exp of logits /
   temperature, for the target rows and the draft rows. With a grammar bitmask it
   writes -inf into the disallowed target logits first, in place, as
   ``apply_token_bitmask`` does.
2. ``_top_p_pass_kernel`` x ``PASSES`` (top-p steps only): the renorm pivot of every
   target row, by the bisection of ``renorm_triton.top_p_renorm_probs_triton`` (the
   smallest probability v with mass(probs <= v) >= 1 - top_p; ties kept; the same 8
   candidates a pass) over p recomputed from the row statistics, so no probability
   row is written; the simulated bonus row reuses its row's pivot. The last pass also
   sums each candidate's kept mass.
3. ``_mass_kernel``: per (row, chunk) the mass of the final-sample weights: the
   residual max(p - q, 0) of draft row i for target row i < gamma, the target
   probabilities p for the last row; and, with a simulated length, p for every row.
4. ``_sample_kernel``: per (request, chunk) the chain walk (slot i accepted while
   coin * q < p, q a probability), then the inverse-CDF sample in the chunk that holds
   coin x total mass; with a simulated length, a second sample from the target
   probabilities of the simulated row (the bonus the simulated accept commits).

p is the top-p renormed target probability (where(p >= pivot, p / kept, 0); kept = 1
without top-p, the plain softmax), q the draft softmax. The accept rule and the
residual fallback (vocab - 1 for an empty residual) follow
``reject_sampling.speculative_sampling_classic_kernel``. Every reduction runs in a
fixed order: the result depends only on the inputs and the uniform draws.

On a vocabulary split (``VocabSplit``) each TP rank holds its own columns of the
target logits, a whole number of chunks. Every launch then runs this rank's chunks
only, and between launches the ranks all-gather their per-chunk records (row
statistics, top-p candidate masses, final-sample masses, drawn tokens), so each rank
folds the same per-chunk values in the same order as a single rank holding the whole
vocabulary: the drawn tokens are the same as without the split, bit for bit, for the
same uniforms. 13 exchanges a top-p step, 3 without top-p. The draft step logits
may be whole or this rank's columns too; on the columns, the rank that holds a
drafted token's column also puts its draft logit in the row-statistics records.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Callable, Optional

import torch
import triton
import triton.language as tl

_CHUNK = VOCAB_CHUNK = 4096  # vocabulary chunk a program; a split's share is whole chunks
_BLOCK = 1024  # elements a step
_FANOUT = 8  # top-p candidates a pass: 8 ** 10 = 2 ** 30 > _ONE_KEY, so the
_PASSES = 10  # last pass leaves single keys
_ONE_KEY = 0x3F800000  # fp32 bits of 1.0: probabilities' keys lie in [0, _ONE_KEY]
_ALIGN = 64  # exchange records per rank are padded to this many 4-byte words

# The kernels below take the row count, per-request vectors and every row-count
# dependent stride without Triton's divisibility or alignment specialization, so one
# build of each serves every batch size; warm_fused_sampling_accept builds them all
# at load.


@dataclass(frozen=True)
class VocabSplit:
    """This TP rank's share of the vocabulary: columns [rank * width, (rank + 1) *
    width) of ``world`` equal shares, and the TP group's all-gather ``gather(out,
    inp)``: ``out`` [world * n] receives every rank's ``inp`` [n] in rank order
    (both contiguous float32; integer records travel bitcast)."""

    rank: int
    world: int
    gather: Callable[[torch.Tensor, torch.Tensor], None]


@triton.jit
def _at(row, t, rank_stride, NTL: tl.constexpr, K: tl.constexpr):
    """Offset of ``row``'s K-element record of vocabulary chunk ``t`` in a buffer of
    per-rank [rows, NTL, K] blocks laid ``rank_stride`` elements apart."""
    return (t // NTL) * rank_stride + (row * NTL + t % NTL) * K


@triton.jit
def _fold_stats(
    stats_ptr, row, rank_stride, NT: tl.constexpr, NTL: tl.constexpr,
    NT_P2: tl.constexpr,
):  # fmt: skip
    """(M, Z) of a row from its chunks' (max, sum): softmax = exp(x - M) / Z."""
    t = tl.arange(0, NT_P2)
    at = _at(row, t, rank_stride, NTL, 2)
    m = tl.load(stats_ptr + at, mask=t < NT, other=-float("inf"))
    s = tl.load(stats_ptr + at + 1, mask=t < NT, other=0.0)
    M = tl.max(m, axis=0)
    Z = tl.sum(tl.where(m > -float("inf"), s * tl.exp(m - M), 0.0), axis=0)
    return M, Z


@triton.jit
def _row_base(logits_ptr, row, ld, col0):
    """Pointer that global column c of target ``row`` sits at, as base + c."""
    return logits_ptr + row.to(tl.int64) * ld - col0


@triton.jit(
    do_not_specialize=["num_rows", "mask_words", "stride_cand", "dcol0"],
    do_not_specialize_on_alignment=["temp_ptr", "draft_temp_ptr", "cand_ptr"],
)
def _stats_kernel(
    logits_ptr, mask_ptr, temp_ptr, draft_ptr, draft_temp_ptr, stats_ptr,
    cand_ptr, xtok_ptr,
    num_rows, vocab, mask_words, draft_row_stride, ld, col0, tile0, stride_cand,
    dcol0,
    SLOTS: tl.constexpr, GAMMA: tl.constexpr, HAS_MASK: tl.constexpr,
    NT: tl.constexpr, NTL: tl.constexpr, WORLD: tl.constexpr,
    CHUNK: tl.constexpr, BLOCK: tl.constexpr, DRAFT_SPLIT: tl.constexpr = False,
):  # fmt: skip
    """stats[row, t] = (max, sum exp(x - max)) of chunk t of x = logits / temperature.
    Rows [0, num_rows) are the target's, then bs x gamma draft rows. On a split
    (WORLD > 1), xtok[row] = the (masked) target logit of the token the row's draft
    slot proposes, written by the rank that holds that token's column; with the draft
    logits on the split too (DRAFT_SPLIT), xtok[num_rows + draft row] = the draft
    logit of the token that draft row proposed, likewise. ``dcol0``: the global
    column of the draft logits' first column."""
    draft_ptr = draft_ptr - dcol0
    row = tl.program_id(0)
    tile = tile0 + tl.program_id(1)
    start = tile * CHUNK
    end = tl.minimum(start + CHUNK, vocab)
    m = tl.full([BLOCK], -float("inf"), tl.float32)
    acc = tl.zeros([BLOCK], tl.float32)
    if row < num_rows:
        temp = tl.load(temp_ptr + row // SLOTS)
        base = _row_base(logits_ptr, row, ld, col0)
        slot = row % SLOTS
        tok = -1
        if WORLD > 1:
            tok = tl.load(
                cand_ptr + (row // SLOTS) * stride_cand + 1 + slot,
                mask=slot < SLOTS - 1,
                other=-1,
            )
        for v0 in range(start, end, BLOCK):
            offs = v0 + tl.arange(0, BLOCK)
            inb = offs < end
            x = tl.load(base + offs, mask=inb, other=-float("inf"))
            if HAS_MASK:
                # Past the bitmask's vocabulary every token is allowed.
                word = tl.load(
                    mask_ptr + row.to(tl.int64) * mask_words + offs // 32,
                    mask=inb & (offs // 32 < mask_words),
                    other=-1,
                )
                banned = inb & (((word >> (offs % 32)) & 1) == 0)
                tl.store(base + offs, -float("inf"), mask=banned)
                x = tl.where(banned, -float("inf"), x)
            if WORLD > 1:
                tl.store(xtok_ptr + row + offs * 0, x, mask=offs == tok)
            x = x / temp
            m_new = tl.maximum(m, x)
            live = m_new > -float("inf")
            acc = tl.where(live, acc * tl.exp(m - m_new) + tl.exp(x - m_new), 0.0)
            m = m_new
    else:
        drow = row - num_rows
        dtemp = tl.load(draft_temp_ptr + drow // GAMMA)
        dbase = draft_ptr + drow.to(tl.int64) * draft_row_stride
        dtok = -1
        if DRAFT_SPLIT:
            dtok = tl.load(cand_ptr + (drow // GAMMA) * stride_cand + 1 + drow % GAMMA)
        for v0 in range(start, end, BLOCK):
            offs = v0 + tl.arange(0, BLOCK)
            y = tl.load(dbase + offs, mask=offs < end, other=-float("inf"))
            if DRAFT_SPLIT:
                tl.store(xtok_ptr + row + offs * 0, y.to(tl.float32), mask=offs == dtok)
            x = y.to(tl.float32) / dtemp
            m_new = tl.maximum(m, x)
            live = m_new > -float("inf")
            acc = tl.where(live, acc * tl.exp(m - m_new) + tl.exp(x - m_new), 0.0)
            m = m_new
    row_max = tl.max(m, axis=0)
    total = tl.sum(tl.where(m > -float("inf"), acc * tl.exp(m - row_max), 0.0), axis=0)
    out = stats_ptr + (row * NTL + tl.program_id(1)) * 2
    tl.store(out, row_max)
    tl.store(out + 1, total)


@triton.jit
def _target_probs(logits_ptr, row, offs, inb, temp, M, Z, ld, col0):
    x = tl.load(_row_base(logits_ptr, row, ld, col0) + offs, mask=inb, other=-float("inf"))
    return tl.where(inb, tl.exp(x / temp - M) / Z, 0.0)


@triton.jit(
    do_not_specialize=["num_rows", "stats_rs", "prev_rs"],
    do_not_specialize_on_alignment=["temp_ptr", "top_ps_ptr"],
)
def _top_p_pass_kernel(
    logits_ptr, temp_ptr, stats_ptr, top_ps_ptr, prev_ptr, out_ptr, tail_ptr,
    bounds_ptr,
    num_rows, vocab, ld, col0, tile0, stats_rs, prev_rs,
    SLOTS: tl.constexpr, PASS: tl.constexpr, PASSES: tl.constexpr,
    NT: tl.constexpr, NTL: tl.constexpr, NT_P2: tl.constexpr, CHUNK: tl.constexpr,
    BLOCK: tl.constexpr, FANOUT: tl.constexpr, ONE_KEY: tl.constexpr,
):  # fmt: skip
    """One bisection pass of the top-p pivot of ``renorm_triton._top_p_pass_kernel``
    (same candidates, folds and bounds), over p recomputed from the row statistics.
    Reads the previous pass's candidate masses of every chunk (``prev_ptr``) and
    writes this rank's chunks' (``out_ptr``, and ``tail_ptr`` in the last pass)."""
    row = tl.program_id(0)
    tile = tile0 + tl.program_id(1)
    j = tl.arange(0, FANOUT)
    t = tl.arange(0, NT_P2)
    if PASS == 0:
        lo = 0
        hi = ONE_KEY
    else:
        if PASS == 1:
            lo = 0
            hi = ONE_KEY
        else:
            lo = tl.load(bounds_ptr + ((PASS - 1) * num_rows + row) * 2)
            hi = tl.load(bounds_ptr + ((PASS - 1) * num_rows + row) * 2 + 1)
        step = (hi - lo + FANOUT) // FANOUT
        cand = tl.minimum(lo + (j + 1) * step - 1, hi)
        mass = tl.load(
            prev_ptr + _at(row, t, prev_rs, NTL, FANOUT)[:, None] + j[None, :],
            mask=(t < NT)[:, None],
            other=0.0,
        )
        mass = tl.sum(mass, axis=0)
        target = 1.0 - tl.load(top_ps_ptr + row // SLOTS)
        first = tl.minimum(
            tl.min(tl.where(mass >= target, j, FANOUT), axis=0), FANOUT - 1
        )
        prev_cand = tl.sum(tl.where(j == first - 1, cand, 0), axis=0)
        hi = tl.sum(tl.where(j == first, cand, 0), axis=0)
        lo = tl.where(first == 0, lo, prev_cand + 1)
        if tl.program_id(1) == 0:
            tl.store(bounds_ptr + (PASS * num_rows + row) * 2, lo)
            tl.store(bounds_ptr + (PASS * num_rows + row) * 2 + 1, hi)

    temp = tl.load(temp_ptr + row // SLOTS)
    M, Z = _fold_stats(stats_ptr, row, stats_rs, NT, NTL, NT_P2)
    step = (hi - lo + FANOUT) // FANOUT
    cand = tl.minimum(lo + (j + 1) * step - 1, hi)
    cand_lo = tl.minimum(lo + j * step, hi + 1)
    mass = tl.zeros([BLOCK, FANOUT], dtype=tl.float32)
    tail = tl.zeros([BLOCK, FANOUT], dtype=tl.float32)
    start = tile * CHUNK
    end = tl.minimum(start + CHUNK, vocab)
    for v0 in range(start, end, BLOCK):
        offs = v0 + tl.arange(0, BLOCK)
        p = _target_probs(logits_ptr, row, offs, offs < end, temp, M, Z, ld, col0)
        key = p.to(tl.int32, bitcast=True)
        mass += tl.where(key[:, None] <= cand[None, :], p[:, None], 0.0)
        if PASS == PASSES - 1:
            tail += tl.where(key[:, None] >= cand_lo[None, :], p[:, None], 0.0)
    out = (row * NTL + tl.program_id(1)) * FANOUT + j
    tl.store(out_ptr + out, tl.sum(mass, axis=0))
    if PASS == PASSES - 1:
        tl.store(tail_ptr + out, tl.sum(tail, axis=0))


@triton.jit
def _final_pivot(
    part_ptr, tail_ptr, bounds_ptr, top_ps_ptr, row, num_rows, part_rs,
    SLOTS: tl.constexpr, PASSES: tl.constexpr, NT: tl.constexpr, NTL: tl.constexpr,
    NT_P2: tl.constexpr, FANOUT: tl.constexpr,
):  # fmt: skip
    """(pivot key, kept mass) of a row after the last pass: the fold of
    ``_top_p_pass_kernel``'s PASS == PASSES branch over the last pass's candidate
    masses (``part_ptr``) and kept masses (``tail_ptr``), both ``part_rs`` apart."""
    j = tl.arange(0, FANOUT)
    t = tl.arange(0, NT_P2)
    lo = tl.load(bounds_ptr + ((PASSES - 1) * num_rows + row) * 2)
    hi = tl.load(bounds_ptr + ((PASSES - 1) * num_rows + row) * 2 + 1)
    step = (hi - lo + FANOUT) // FANOUT
    cand = tl.minimum(lo + (j + 1) * step - 1, hi)
    at = _at(row, t, part_rs, NTL, FANOUT)
    mass = tl.load(
        part_ptr + at[:, None] + j[None, :], mask=(t < NT)[:, None], other=0.0
    )
    mass = tl.sum(mass, axis=0)
    target = 1.0 - tl.load(top_ps_ptr + row // SLOTS)
    first = tl.minimum(tl.min(tl.where(mass >= target, j, FANOUT), axis=0), FANOUT - 1)
    prev_cand = tl.sum(tl.where(j == first - 1, cand, 0), axis=0)
    lo = tl.where(first == 0, lo, prev_cand + 1)
    tail = tl.load(tail_ptr + at + first, mask=t < NT, other=0.0)
    return lo, tl.sum(tail, axis=0)


@triton.jit
def _kept_probs(logits_ptr, row, offs, inb, temp, M, Z, pivot, kept, ld, col0):
    """The top-p renormed target probabilities on ``offs``: where(p >= pivot,
    p / kept, 0) on the softmax p (pivot 0 and kept 1 without top-p)."""
    p = _target_probs(logits_ptr, row, offs, inb, temp, M, Z, ld, col0)
    return tl.where(p.to(tl.int32, bitcast=True) >= pivot, p / kept, 0.0)


@triton.jit
def _residual(p, draft_ptr, drow, offs, inb, dtemp, DM, DZ, draft_row_stride):
    """max(p - q, 0) for the draft probabilities q of draft row ``drow``; a q that is
    not a probability reads as 0."""
    y = tl.load(
        draft_ptr + drow.to(tl.int64) * draft_row_stride + offs,
        mask=inb,
        other=-float("inf"),
    )
    q = tl.where(inb, tl.exp(y.to(tl.float32) / dtemp - DM) / DZ, 0.0)
    q = tl.where((q >= 0.0) & (q <= 1.0), q, 0.0)
    diff = p - q
    return tl.where(diff > 0.0, diff, 0.0)


@triton.jit
def _row_pivot(
    part_ptr, tail_ptr, bounds_ptr, top_ps_ptr, row, num_rows, part_rs,
    SLOTS: tl.constexpr, PASSES: tl.constexpr, NT: tl.constexpr, NTL: tl.constexpr,
    NT_P2: tl.constexpr, FANOUT: tl.constexpr, TOP_P: tl.constexpr,
):  # fmt: skip
    if TOP_P:
        pivot, kept = _final_pivot(part_ptr, tail_ptr, bounds_ptr, top_ps_ptr, row, num_rows, part_rs, SLOTS, PASSES, NT, NTL, NT_P2, FANOUT)  # fmt: skip
    else:
        pivot = tl.full([], 0, tl.int32)
        kept = tl.full([], 1.0, tl.float32)
    return pivot, kept


@triton.jit
def _load_info(info_ptr, row):
    """(M, Z, pivot, kept, DM, DZ) that ``_mass_kernel`` stored for target ``row``."""
    base = info_ptr + row * 6
    M = tl.load(base)
    Z = tl.load(base + 1)
    pivot = tl.load(base + 2).to(tl.int32, bitcast=True)
    kept = tl.load(base + 3)
    DM = tl.load(base + 4)
    DZ = tl.load(base + 5)
    return M, Z, pivot, kept, DM, DZ


@triton.jit(
    do_not_specialize=["num_rows", "stats_rs", "part_rs", "dcol0"],
    do_not_specialize_on_alignment=["temp_ptr", "draft_temp_ptr", "top_ps_ptr"],
)
def _mass_kernel(
    logits_ptr, temp_ptr, draft_ptr, draft_temp_ptr, stats_ptr, top_ps_ptr,
    part_ptr, tail_ptr, bounds_ptr, rmass_ptr, pmass_ptr, info_ptr,
    num_rows, vocab, draft_row_stride, ld, col0, tile0, stats_rs, part_rs, dcol0,
    SLOTS: tl.constexpr, PASSES: tl.constexpr, NT: tl.constexpr, NTL: tl.constexpr,
    NT_P2: tl.constexpr, CHUNK: tl.constexpr, BLOCK: tl.constexpr,
    FANOUT: tl.constexpr, TOP_P: tl.constexpr, SIM: tl.constexpr,
):  # fmt: skip
    """info[row] = (M, Z, pivot, kept, DM, DZ): the row's softmax and top-p and its
    draft row's softmax, for ``_sample_kernel``. rmass[row, t]: chunk t's mass of the
    final-sample weights the chain walk would draw from at target row ``row`` (the
    residual against its draft row, or p at the last row). pmass[row, t] (SIM):
    chunk t's mass of p. This rank's chunks only."""
    draft_ptr = draft_ptr - dcol0
    row = tl.program_id(0)
    tile = tile0 + tl.program_id(1)
    req = row // SLOTS
    slot = row % SLOTS
    temp = tl.load(temp_ptr + req)
    M, Z = _fold_stats(stats_ptr, row, stats_rs, NT, NTL, NT_P2)
    pivot, kept = _row_pivot(part_ptr, tail_ptr, bounds_ptr, top_ps_ptr, row, num_rows, part_rs, SLOTS, PASSES, NT, NTL, NT_P2, FANOUT, TOP_P)  # fmt: skip
    drow = req * (SLOTS - 1) + tl.minimum(slot, SLOTS - 2)
    dtemp = tl.load(draft_temp_ptr + req)
    DM, DZ = _fold_stats(stats_ptr, num_rows + drow, stats_rs, NT, NTL, NT_P2)
    if tl.program_id(1) == 0:
        info = info_ptr + row * 6
        tl.store(info, M)
        tl.store(info + 1, Z)
        tl.store(info + 2, pivot.to(tl.float32, bitcast=True))
        tl.store(info + 3, kept)
        tl.store(info + 4, DM)
        tl.store(info + 5, DZ)
    start = tile * CHUNK
    end = tl.minimum(start + CHUNK, vocab)
    racc = 0.0
    pacc = 0.0
    for v0 in range(start, end, BLOCK):
        offs = v0 + tl.arange(0, BLOCK)
        inb = offs < end
        p = _kept_probs(logits_ptr, row, offs, inb, temp, M, Z, pivot, kept, ld, col0)
        if slot < SLOTS - 1:
            r = _residual(p, draft_ptr, drow, offs, inb, dtemp, DM, DZ, draft_row_stride)  # fmt: skip
        else:
            r = p
        racc += tl.sum(r, axis=0)
        if SIM:
            pacc += tl.sum(p, axis=0)
    out = row * NTL + tl.program_id(1)
    tl.store(rmass_ptr + out, racc)
    if SIM:
        tl.store(pmass_ptr + out, pacc)


@triton.jit
def _draw_in_chunk(
    logits_ptr, draft_ptr, info_ptr, row, drow, residual, temp, dtemp, start, end,
    prefix, target, ld, col0, draft_row_stride, BLOCK: tl.constexpr,
):  # fmt: skip
    """The token of the chunk [start, end) of ``row``'s final-sample weights where
    their running sum from ``prefix`` first passes ``target``. Rounding can leave the
    chunk's running sum short of its total: its last positive weight then holds the
    target."""
    M, Z, pivot, kept, DM, DZ = _load_info(info_ptr, row)
    cum = prefix
    token = -1
    last_live = start
    for v0 in range(start, end, BLOCK):
        if token < 0:
            offs = v0 + tl.arange(0, BLOCK)
            inb = offs < end
            w = _kept_probs(logits_ptr, row, offs, inb, temp, M, Z, pivot, kept, ld, col0)  # fmt: skip
            if residual:
                w = _residual(w, draft_ptr, drow, offs, inb, dtemp, DM, DZ, draft_row_stride)  # fmt: skip
            above = (cum + tl.cumsum(w, axis=0)) > target
            if tl.max(above.to(tl.int32), axis=0) > 0:
                token = v0 + tl.argmax(above.to(tl.int32), axis=0)
            live = tl.max(tl.where(w > 0.0, offs, -1), axis=0)
            last_live = tl.maximum(last_live, live)
            cum += tl.sum(w, axis=0)
    return tl.where(token >= 0, token, last_live).to(tl.int64)


@triton.jit(
    do_not_specialize=[
        "num_rows", "stride_cand", "mass_rs", "stats_rs", "xtok_off", "dcol0",
    ],
    do_not_specialize_on_alignment=[
        "temp_ptr", "draft_temp_ptr", "cand_ptr", "uni_ptr", "sim_len_ptr",
        "correct_len_ptr", "cap_trim_ptr", "bonus_ptr",
    ],
)  # fmt: skip
def _sample_kernel(
    logits_ptr, temp_ptr, draft_ptr, draft_temp_ptr,
    rmass_ptr, pmass_ptr, info_ptr, stats_ptr,
    cand_ptr, uni_ptr, sim_len_ptr, correct_len_ptr, cap_trim_ptr, bonus_ptr,
    num_rows, vocab, draft_row_stride, stride_cand, ld, col0, tile0, width,
    mass_rs, stats_rs, xtok_off, dcol0,
    SLOTS: tl.constexpr, PASSES: tl.constexpr, NT: tl.constexpr, NTL: tl.constexpr,
    NT_P2: tl.constexpr, WORLD: tl.constexpr, CHUNK: tl.constexpr,
    BLOCK: tl.constexpr, FANOUT: tl.constexpr, TOP_P: tl.constexpr, SIM: tl.constexpr,
    SLOTS_P2: tl.constexpr, DRAFT_SPLIT: tl.constexpr = False,
):  # fmt: skip
    """Program (req, t, which): which 0 walks the chain of request ``req`` and samples
    its final token, which 1 (SIM) samples the target at the simulated row. One chunk
    writes the token (with SIM, bonus gets which 1's): every program picks the same one,
    the first chunk t whose range [prefix_t, prefix_t + mass_t), as program t rounds
    it, holds target = coin x total mass. The separately rounded ranges can overlap or
    leave a gap of about an ulp at a boundary: an overlap goes to the first chunk, and a
    target in a gap to the last chunk with mass that starts at or below it (its walk
    ends on its last positive weight). With target >= total, vocab - 1. On a split
    (WORLD > 1) each of this rank's chunks writes its claim (that token if it is the
    chunk that writes it, else -1) to bonus[(req, which), local chunk], for
    ``_resolve_kernel``."""
    draft_ptr = draft_ptr - dcol0
    req = tl.program_id(0)
    tile = tile0 + tl.program_id(1)
    which = tl.program_id(2)
    temp = tl.load(temp_ptr + req)
    dtemp = tl.load(draft_temp_ptr + req)
    uni = uni_ptr + req * (SLOTS + SIM)
    if which == 0:
        # Slot i + 1 is accepted while coin_i * q_i < p_i, q_i a probability; all
        # slots at once, then the first rejection.
        i = tl.arange(0, SLOTS_P2)
        live = i < SLOTS - 1
        row = req * SLOTS + i
        info = info_ptr + row * 6
        tok = tl.load(cand_ptr + req * stride_cand + 1 + i, mask=live, other=0)
        M = tl.load(info, mask=live, other=0.0)
        Z = tl.load(info + 1, mask=live, other=1.0)
        pivot = tl.load(info + 2, mask=live, other=0.0).to(tl.int32, bitcast=True)
        kept = tl.load(info + 3, mask=live, other=1.0)
        DM = tl.load(info + 4, mask=live, other=0.0)
        DZ = tl.load(info + 5, mask=live, other=1.0)
        if WORLD == 1:
            x = tl.load(logits_ptr + row.to(tl.int64) * vocab + tok, mask=live, other=0.0)  # fmt: skip
        else:
            x = tl.load(
                stats_ptr + (tok // width) * stats_rs + xtok_off + row,
                mask=live,
                other=0.0,
            )
        p = tl.exp(x / temp - M) / Z
        p = tl.where(p.to(tl.int32, bitcast=True) >= pivot, p / kept, 0.0)
        drow = req * (SLOTS - 1) + i
        if DRAFT_SPLIT:
            y = tl.load(
                stats_ptr + (tok // width) * stats_rs + xtok_off + num_rows + drow,
                mask=live,
                other=0.0,
            )
        else:
            y = tl.load(
                draft_ptr + drow.to(tl.int64) * draft_row_stride + tok,
                mask=live,
                other=0.0,
            )
        q = tl.exp(y.to(tl.float32) / dtemp - DM) / DZ
        coin = tl.load(uni + i, mask=live, other=1.0)
        accepted = ((q > 0.0) & (q <= 1.0)) & (coin * q < p)
        num_accept = tl.min(tl.where(accepted & live, SLOTS - 1, i), axis=0)
        if tl.program_id(1) == 0:
            tl.store(correct_len_ptr + req, num_accept)
            tl.store(cap_trim_ptr + req, 0)
        slot = num_accept
        residual = num_accept < SLOTS - 1
        mass_ptr = rmass_ptr
        coin = tl.load(uni + SLOTS - 1)
    else:
        slot = tl.load(sim_len_ptr).to(tl.int32)
        residual = slot < 0
        mass_ptr = pmass_ptr
        coin = tl.load(uni + SLOTS)
    row = req * SLOTS + slot
    t = tl.arange(0, NT_P2)
    parts = tl.load(mass_ptr + _at(row, t, mass_rs, NTL, 1), mask=t < NT, other=0.0)
    total = tl.sum(parts, axis=0)
    prefix = tl.sum(tl.where(t < tile, parts, 0.0), axis=0)
    target = coin * total
    # every chunk j's claim, its prefix rounded as program j rounds its own (prefix)
    first = tl.full((), NT, tl.int32)
    last_at = tl.full((), 0, tl.int32)
    for j in range(NT):
        pj = tl.sum(tl.where(t < j, parts, 0.0), axis=0)
        mj = tl.sum(tl.where(t == j, parts, 0.0), axis=0)
        claims = (pj <= target) & (target < pj + mj)
        first = tl.where(claims & (first == NT), j, first)
        last_at = tl.where((mj > 0.0) & (pj <= target), j, last_at)
    owner = tl.where(first < NT, first, last_at)
    writes = (tile == owner) & (target < total)
    drow = req * (SLOTS - 1) + tl.minimum(slot, SLOTS - 2)
    start = tile * CHUNK
    end = tl.minimum(start + CHUNK, vocab)
    if WORLD == 1:
        out = bonus_ptr + req * (1 + SIM) + which
        if writes:
            token = _draw_in_chunk(logits_ptr, draft_ptr, info_ptr, row, drow, residual, temp, dtemp, start, end, prefix, target, ld, col0, draft_row_stride, BLOCK)  # fmt: skip
            tl.store(out, token)
        if (tile == NT - 1) & (target >= total):
            tl.store(out, (vocab - 1).to(tl.int64))
    else:
        claim = tl.zeros([], tl.int64) - 1
        if writes:
            claim = _draw_in_chunk(logits_ptr, draft_ptr, info_ptr, row, drow, residual, temp, dtemp, start, end, prefix, target, ld, col0, draft_row_stride, BLOCK)  # fmt: skip
        claim = tl.where((tile == NT - 1) & (target >= total), vocab - 1, claim)
        tl.store(
            bonus_ptr + (req * (1 + SIM) + which) * NTL + tl.program_id(1), claim
        )


@triton.jit(do_not_specialize=["rank_stride"])
def _resolve_kernel(
    claims_ptr, bonus_ptr, rank_stride, vocab,
    NT: tl.constexpr, NTL: tl.constexpr, NT_P2: tl.constexpr,
):  # fmt: skip
    """bonus[i] = the claim of the one chunk that wrote draw i's token (the chunk
    ``_sample_kernel`` picks, or the last chunk with vocab - 1 for a target at or
    past the total mass)."""
    i = tl.program_id(0)
    t = tl.arange(0, NT_P2)
    claim = tl.load(claims_ptr + _at(i, t, rank_stride, NTL, 1), mask=t < NT, other=-1)
    first = tl.min(tl.where(claim >= 0, t, NT), axis=0)
    token = tl.sum(tl.where(t == first, claim, 0), axis=0)
    tl.store(bonus_ptr + i, tl.where(first < NT, token, vocab - 1))


def _padded(n: int) -> int:
    return triton.cdiv(n, _ALIGN) * _ALIGN


def _exchange(split: Optional[VocabSplit], local: torch.Tensor) -> torch.Tensor:
    """Every rank's ``local`` in rank order, flat ([world * numel]); ``local`` itself
    without a split."""
    if split is None:
        return local
    out = torch.empty(
        split.world * local.numel(), dtype=local.dtype, device=local.device
    )
    split.gather(out.view(torch.float32), local.view(-1).view(torch.float32))
    return out


def fused_sampling_accept(
    *,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ps: Optional[torch.Tensor],
    draft_logits: torch.Tensor,
    draft_temperatures: torch.Tensor,
    grammar_mask: Optional[torch.Tensor] = None,
    simulated_correct_len: Optional[torch.Tensor] = None,
    uniforms: Optional[torch.Tensor] = None,
    vocab_split: Optional[VocabSplit] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(correct_len int32, bonus int64, cap_trim_lens int32), each [bs], of the chain
    sampling accept.

    candidates [bs, slots] int64 (slot 0 the last committed token); target_logits
    [bs x slots, vocab] fp32, contiguous (with ``grammar_mask`` [bs x slots, words]
    int32, its disallowed entries are set to -inf in place); temperatures [bs] or
    [bs, 1]; top_ps [bs] or None (no top-p: the plain softmax); draft_logits
    [bs, slots - 1, vocab], the draft's step logits (on a split, this rank's
    columns [bs, slots - 1, vocab / world] also do); draft_temperatures [bs].
    ``simulated_correct_len`` [1]: the bonus is drawn from the target probabilities
    of that row instead (the chain accept still runs, as served). ``uniforms``
    [bs, slots (+ 1 with a simulated length)]: the coins, the final-sample draw (and
    the simulated bonus draw); drawn from torch's default generator when None.
    ``vocab_split``: target_logits hold only this rank's columns [bs x slots, vocab /
    world] (a whole number of chunks); every rank of the split calls this with the
    same other arguments and gets the same outputs.
    """
    bs, slots = candidates.shape
    num_rows, width = target_logits.shape
    gamma = slots - 1
    world = 1 if vocab_split is None else vocab_split.world
    rank = 0 if vocab_split is None else vocab_split.rank
    vocab = width * world
    assert num_rows == bs * slots and target_logits.is_contiguous()
    assert candidates.stride(1) == 1
    assert target_logits.dtype == torch.float32
    assert draft_logits.shape[:2] == (bs, gamma) and draft_logits.stride(2) == 1
    draft_split = draft_logits.shape[2] < vocab
    assert not draft_split or (world > 1 and draft_logits.shape[2] == width)
    assert world == 1 or width % _CHUNK == 0
    device = target_logits.device
    sim = simulated_correct_len is not None
    top_p = top_ps is not None
    if uniforms is None:
        uniforms = torch.rand(
            (bs, slots + int(sim)), dtype=torch.float32, device=device
        )
    temps = temperatures.reshape(-1).to(torch.float32).contiguous()
    dtemps = draft_temperatures.reshape(-1).to(torch.float32).contiguous()
    top_ps = (
        top_ps.reshape(-1).to(torch.float32).contiguous() if top_p else temps
    )  # unread without top-p
    draft_row_stride = draft_logits.stride(1)
    assert draft_logits.stride(0) == gamma * draft_row_stride

    nt = triton.cdiv(vocab, _CHUNK)
    ntl = nt // world
    nt_p2 = triton.next_power_of_2(nt)
    rows_all = num_rows + bs * gamma
    f32 = partial(torch.empty, dtype=torch.float32, device=device)
    i32 = partial(torch.empty, dtype=torch.int32, device=device)
    # Per-rank exchange records; without a split, the buffers the folds read.
    split = vocab_split
    pad = (lambda n: n) if split is None else _padded
    stats_rs = pad(
        rows_all * ntl * 2
        + (0 if split is None else num_rows)
        + (bs * gamma if draft_split else 0)
    )
    stats = f32((stats_rs,))
    xtok = stats[rows_all * ntl * 2 :]
    part_rs = pad(num_rows * ntl * _FANOUT)
    last_rs = part_rs if split is None else pad(2 * num_rows * ntl * _FANOUT)
    if top_p:
        part = f32((_PASSES - 1, part_rs))
        last = f32((last_rs if split else 2 * part_rs,))
        bounds = i32((_PASSES + 1, num_rows, 2))
    else:  # unread
        part = last = stats.view(1, -1)
        bounds = i32((1,))
    mass_rs = pad((1 + int(sim)) * num_rows * ntl)
    masses = f32((mass_rs,))
    info = f32((num_rows, 6))
    correct_len = i32((bs,))
    cap_trim_lens = i32((bs,))
    if split is None:
        bonus = torch.empty((bs, 1 + int(sim)), dtype=torch.int64, device=device)
    else:
        bonus = torch.empty(
            (pad(2 * bs * (1 + int(sim)) * ntl) // 2,), dtype=torch.int64, device=device
        )
    shard = dict(ld=width, col0=rank * width, tile0=rank * ntl)
    dcol0 = rank * width if draft_split else 0
    has_mask = grammar_mask is not None
    _stats_kernel[(rows_all, ntl)](
        target_logits, grammar_mask if has_mask else target_logits, temps,
        draft_logits, dtemps, stats, candidates, xtok,
        num_rows, vocab, grammar_mask.shape[1] if has_mask else 0, draft_row_stride,
        **shard, stride_cand=candidates.stride(0), dcol0=dcol0,
        SLOTS=slots, GAMMA=gamma, HAS_MASK=has_mask, NT=nt, NTL=ntl, WORLD=world,
        CHUNK=_CHUNK, BLOCK=_BLOCK, DRAFT_SPLIT=draft_split, num_warps=4,
    )  # fmt: skip
    stats_all = _exchange(split, stats)
    tail_off = 0 if not top_p else num_rows * ntl * _FANOUT if split else part_rs
    if top_p:
        prev = part[0]
        for pass_id in range(_PASSES):
            out = part[pass_id] if pass_id < _PASSES - 1 else last
            _top_p_pass_kernel[(num_rows, ntl)](
                target_logits, temps, stats_all, top_ps, prev, out, last[tail_off:],
                bounds,
                num_rows, vocab, **shard, stats_rs=stats_rs, prev_rs=part_rs,
                SLOTS=slots, PASS=pass_id, PASSES=_PASSES, NT=nt, NTL=ntl,
                NT_P2=nt_p2, CHUNK=_CHUNK, BLOCK=_BLOCK, FANOUT=_FANOUT,
                ONE_KEY=_ONE_KEY, num_warps=4,
            )  # fmt: skip
            prev = _exchange(split, out)
        last_all = prev
    else:
        last_all = last.view(-1)
    consts = dict(
        SLOTS=slots, PASSES=_PASSES, NT=nt, NTL=ntl, NT_P2=nt_p2, CHUNK=_CHUNK,
        BLOCK=_BLOCK, FANOUT=_FANOUT, TOP_P=top_p, SIM=sim,
    )  # fmt: skip
    pmass_off = num_rows * ntl if sim else 0
    _mass_kernel[(num_rows, ntl)](
        target_logits, temps, draft_logits, dtemps, stats_all, top_ps,
        last_all, last_all[tail_off:], bounds, masses, masses[pmass_off:], info,
        num_rows, vocab, draft_row_stride, **shard, stats_rs=stats_rs,
        part_rs=last_rs, dcol0=dcol0, **consts, num_warps=4,
    )  # fmt: skip
    masses_all = _exchange(split, masses)
    _sample_kernel[(bs, ntl, 1 + int(sim))](
        target_logits, temps, draft_logits, dtemps,
        masses_all, masses_all[pmass_off:], info, stats_all,
        candidates, uniforms, simulated_correct_len if sim else correct_len,
        correct_len, cap_trim_lens, bonus,
        num_rows, vocab, draft_row_stride, candidates.stride(0), **shard,
        width=width, mass_rs=mass_rs, stats_rs=stats_rs, xtok_off=rows_all * ntl * 2,
        dcol0=dcol0, WORLD=world, **consts, SLOTS_P2=triton.next_power_of_2(slots),
        DRAFT_SPLIT=draft_split, num_warps=4,
    )  # fmt: skip
    if split is not None:
        claims = _exchange(split, bonus)
        bonus = torch.empty((bs, 1 + int(sim)), dtype=torch.int64, device=device)
        _resolve_kernel[(bs * (1 + int(sim)),)](
            claims, bonus, claims.numel() // world, vocab,
            NT=nt, NTL=ntl, NT_P2=nt_p2, num_warps=1,
        )  # fmt: skip
    return correct_len, bonus[:, -1], cap_trim_lens


def warm_fused_sampling_accept(
    *,
    device: torch.device,
    vocab: int,
    slots: int,
    draft_vocab: int,
    draft_dtype: torch.dtype,
    simulated_correct_len: Optional[torch.Tensor],
    vocab_split: Optional[VocabSplit] = None,
    draft_on_split: bool = False,
) -> None:
    """Build every Triton variant ``fused_sampling_accept`` launches for this server:
    top-p on and off, with and without a grammar mask, with the server's simulated
    length buffer (read only) or none; with ``vocab_split``, the split's variants
    too (every rank of the split calls this together), and with ``draft_on_split``
    the split's variants for draft logits on this rank's columns. ``draft_vocab`` and
    ``draft_dtype``: the width and dtype of the draft step logits (the row stride is
    the one specialized draft argument). Runs one request on zero logits with fixed
    draws, so no random state is used; the outputs are discarded."""
    simulated = simulated_correct_len is not None
    one = torch.ones((1,), dtype=torch.float32, device=device)
    draft = torch.zeros((1, slots - 1, draft_vocab), dtype=draft_dtype, device=device)
    uniforms = torch.full((1, slots + int(simulated)), 0.5, device=device)
    candidates = torch.zeros((1, slots), dtype=torch.int64, device=device)
    mask = torch.full(
        (slots, triton.cdiv(vocab, 32)), -1, dtype=torch.int32, device=device
    )
    runs = [(None, draft)]
    if vocab_split is not None:
        runs.append((vocab_split, draft))
        if draft_on_split:
            width = vocab // vocab_split.world
            runs.append((vocab_split, draft.new_zeros((1, slots - 1, width))))
    for split, draft_logits in runs:
        width = vocab if split is None else vocab // split.world
        for top_p in (True, False):
            for masked in (True, False):
                logits = torch.zeros((slots, width), dtype=torch.float32, device=device)
                fused_sampling_accept(
                    candidates=candidates,
                    target_logits=logits,
                    temperatures=one,
                    top_ps=one * 0.99 if top_p else None,
                    draft_logits=draft_logits,
                    draft_temperatures=one,
                    grammar_mask=mask if masked else None,
                    simulated_correct_len=simulated_correct_len,
                    uniforms=uniforms,
                    vocab_split=split,
                )


def fused_top_p_probs(
    *,
    target_logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ps: Optional[torch.Tensor],
    slots: int,
    grammar_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """[rows, vocab] fp32 top-p renormed target probabilities as the fused accept
    computes them (for tests; the accept itself never materializes them)."""
    num_rows, vocab = target_logits.shape
    bs = num_rows // slots
    device = target_logits.device
    nt = triton.cdiv(vocab, _CHUNK)
    nt_p2 = triton.next_power_of_2(nt)
    draft = torch.zeros((bs, slots - 1, 1), dtype=torch.bfloat16, device=device)
    candidates = torch.zeros((bs, slots), dtype=torch.int64, device=device)
    temps = temperatures.reshape(-1).to(torch.float32).contiguous()
    top_p = top_ps is not None
    tps = top_ps.reshape(-1).to(torch.float32).contiguous() if top_p else temps
    stats = torch.empty((num_rows, nt, 2), dtype=torch.float32, device=device)
    has_mask = grammar_mask is not None
    shard = dict(ld=vocab, col0=0, tile0=0)
    _stats_kernel[(num_rows, nt)](
        target_logits, grammar_mask if has_mask else target_logits, temps,
        draft, temps, stats, candidates, stats, num_rows, vocab,
        grammar_mask.shape[1] if has_mask else 0, 1, **shard, stride_cand=slots, dcol0=0,
        SLOTS=slots, GAMMA=slots - 1, HAS_MASK=has_mask, NT=nt, NTL=nt, WORLD=1,
        CHUNK=_CHUNK, BLOCK=_BLOCK, num_warps=4,
    )  # fmt: skip
    f32 = partial(torch.empty, dtype=torch.float32, device=device)
    part = f32((_PASSES, num_rows, nt, _FANOUT))
    tail = f32((num_rows, nt, _FANOUT))
    bounds = torch.empty((_PASSES + 1, num_rows, 2), dtype=torch.int32, device=device)
    rs = num_rows * nt * _FANOUT
    if top_p:
        for pass_id in range(_PASSES):
            _top_p_pass_kernel[(num_rows, nt)](
                target_logits, temps, stats, tps, part[max(pass_id - 1, 0)],
                part[pass_id], tail, bounds, num_rows, vocab, **shard,
                stats_rs=num_rows * nt * 2, prev_rs=rs,
                SLOTS=slots, PASS=pass_id, PASSES=_PASSES, NT=nt, NTL=nt,
                NT_P2=nt_p2, CHUNK=_CHUNK, BLOCK=_BLOCK, FANOUT=_FANOUT,
                ONE_KEY=_ONE_KEY, num_warps=4,
            )  # fmt: skip
    out = torch.empty_like(target_logits)
    _probs_kernel[(num_rows, nt)](
        target_logits, temps, stats, tps, part[_PASSES - 1], tail, bounds, out,
        num_rows, vocab, rs,
        SLOTS=slots, PASSES=_PASSES, NT=nt, NT_P2=nt_p2, CHUNK=_CHUNK, BLOCK=_BLOCK,
        FANOUT=_FANOUT, TOP_P=top_p, num_warps=4,
    )  # fmt: skip
    return out


@triton.jit
def _probs_kernel(
    logits_ptr, temp_ptr, stats_ptr, top_ps_ptr, part_ptr, tail_ptr, bounds_ptr,
    out_ptr, num_rows, vocab, part_rs,
    SLOTS: tl.constexpr, PASSES: tl.constexpr, NT: tl.constexpr, NT_P2: tl.constexpr,
    CHUNK: tl.constexpr, BLOCK: tl.constexpr, FANOUT: tl.constexpr, TOP_P: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0)
    tile = tl.program_id(1)
    temp = tl.load(temp_ptr + row // SLOTS)
    M, Z = _fold_stats(stats_ptr, row, num_rows * NT * 2, NT, NT, NT_P2)
    pivot, kept = _row_pivot(part_ptr, tail_ptr, bounds_ptr, top_ps_ptr, row, num_rows, part_rs, SLOTS, PASSES, NT, NT, NT_P2, FANOUT, TOP_P)  # fmt: skip
    start = tile * CHUNK
    end = tl.minimum(start + CHUNK, vocab)
    for v0 in range(start, end, BLOCK):
        offs = v0 + tl.arange(0, BLOCK)
        inb = offs < end
        p = _kept_probs(logits_ptr, row, offs, inb, temp, M, Z, pivot, kept, vocab, 0)
        tl.store(out_ptr + row.to(tl.int64) * vocab + offs, p, mask=inb)
