# Vendored from facebookexperimental/triton third_party/tlx/ops/kernels/collectives/fused/tpmoe_mxfp4/gfx950.py at 6f4f919e0 (MIT); see kernels/README.md.
"""Decode MoE block with tensor-parallel MXFP4 experts in one persistent launch, on gfx950.

Every rank holds ``1 / W`` of every expert: the gate and up rows of its ``I_R = I / W`` intermediate columns and the
down rows of its ``C = H / W`` output columns. One call takes the pooled rows ``x`` (identical on every rank) and the
routing, and returns this rank's ``C`` finalized columns. All CTAs are resident at once (two per CU with at most 256
VGPRs each above T = 2, one per CU with up to 512 registers at T <= 2):

1. CTAs ``0 .. 8 T - 1`` quantize one 512-value chunk of ``x`` each to MXFP4 (``moe_mxfp._mxfp4_quant``);
2. every CTA marks the active experts from ``topk_ids`` (no sort, ``_early``) and issues the weights of its first
   work unit (a stage-1 unit of one of the first ``ceil(G / NT1)`` active experts by id, ``NT1`` stage-1 units per
   expert; they lead every unit order), then builds the routing tables in LDS (the slots sorted by expert, each
   expert's range, the order of the experts' units) while those weights stream in;
3. the expert work is cut into units of 64 weight rows x K: a stage-1 unit (expert, 32 gate + 32 up rows) makes 32
   MXFP4 mid columns of the expert's rows (by the ``mids_quant`` rule) and pushes them to every rank; a stage-2 unit
   (expert, 64 output columns) reads the expert's gathered mids and writes BF16 slot rows. A unit covers up to
   ``ROW_CAP`` of its expert's rows in 16-row blocks that all use the unit's weights from registers; an expert with
   more rows gets a second set of units for the rest. Units are dealt round-robin over the CTAs, stage 1 first, and
   within a stage the early experts (step 2) first, then the experts with more than 16 rows (their units take
   longest). A CTA issues unit ``i + 1``'s K-step ``s`` right after unit ``i``'s K-step ``s`` is consumed, across the
   stage-1 / stage-2 boundary; the CU's other CTA computes while one waits;
4. token ``t`` is finalized by one CTA with ``moe_finalize_sharded``'s math and summation order (its row and word
   layouts), so the result is bit-identical to it: the per-slot partial sums of squares over the rank's columns are
   exchanged with the other ranks, then the slots are normalized and summed in slot order.

With ``boundary=`` the same launch also runs the FFN boundary that follows the block in the decoder layer (TP8,
``C`` = 512): CTAs after the finalize CTAs compute the K-sharded unpooler partials of 64-column tiles from the finalized
rows and push them to each tile's owner rank, other CTAs sum the 8 partials of an owned tile in rank order (as
``all_reduce``) and push the reduced tile to every rank, and each finalize CTA then runs ``norm_residual_norm`` on its
token's reduced row, with the same results as those three ops. These two exchanges move plain BF16 pairs into
receive buffers filled with a sentinel (0xFFFF in every BF16; a NaN of that pattern is sent as 0x7FFF, as aiter's
Lamport all-reduce does); the receiver polls the data and writes the sentinel back once it has read it.

Every other handoff is a 64-bit word holding a 32-bit payload over the call's tag, so a consumer polls the data itself
and no fence or flag round trip is needed: the quantized rows (local), the mids (every rank's receive buffer, two
halves by call parity), the slot rows (local) and the sums of squares (two halves). A quantized or gathered row is 128
groups of 5 words (four words of FP4 values and the group's E8M0 scale), so a stage-1 unit sends a row's group to a
rank in one store. All of these buffers are uncached, so CTAs on different XCDs see each other's stores. The tag is the
call count, kept per CTA on the device (skipping 0, the tag of a cleared word), so CUDA graph replays need no host
state.

Every wait is bounded by a poll count and by ``timeout_s`` of the real-time counter. A CTA whose wait gives up skips its
later waits and stores no more words or pairs, so the CTAs that wait for them give up too instead of taking data built
from stale inputs; at its end it sets the error word of every rank (``workspace.err``, uncached) and, with ``trap`` (the
default), traps, so a stalled peer aborts the processes. Every 64th poll also checks the error word. A CTA whose wait
gave up does not write its output rows either, and a call that starts with the error word set skips every wait and
store (no output; it traps at its end), until ``workspace.reset()`` (collective) clears the buffers and refills the
sentinels, so data that a late peer stores after a timeout cannot reach a later call. Routing ids outside ``[0, E)``,
or more rows of one expert than the units cover (only possible with repeated ids in a token), set the error word to 2
(and trap) instead of hanging. As every CTA waits for others, another kernel that holds CUs at the same time (on
another stream, an RCCL collective say) can keep CTAs of the launch from starting until the waits time out.
"""

from __future__ import annotations

import ctypes
import math
import re
from typing import NamedTuple

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from sglang.kernels.ops.moe.tlx_moe_mxfp4 import (_mxfp4_quant, _pack_scales, _scale_pair_off, _shuf_off,
                                                    _shuffle_weights, _silu, _unpack_pair)

from sglang.kernels.jit.utils.tlx_runtime import InvalidInput, UnsupportedBackward, tpmoe_mxfp4_accepts

from sglang.kernels.ops.communication.tlx_hip_ipc import HipIpcWorkspace, _check
from sglang.kernels.ops.communication import tlx_all_reduce as comm
from sglang.kernels.ops.moe.tlx_moe_finalize_sharded import ACCUMULATE, _sum_sq, _weighted_add, next_tag, row_layout, sq, word_layout

MAX_TOKENS = 64
MAX_TOPK = 8
MAX_SLOTS = MAX_TOKENS * MAX_TOPK
UNIT_ROWS = 64
# At most this many of an expert's rows per unit (each 16-row block reuses the unit's weights from registers); the
# rows above it form a second set of units dealt after the first, so no CTA computes more than ROW_CAP rows per unit.
ROW_CAP = 32
_ROW_CAP_C = tl.constexpr(ROW_CAP)
_WORD_TOPK = 16  # word slots per token of the sum-of-squares exchange (as ``moe_finalize_sharded``)
# The kernels' copies: a jitted function may read only constexpr globals (fbcode's Triton allows others).
_MAX_TOKENS_C = tl.constexpr(MAX_TOKENS)
_MAX_SLOTS_C = tl.constexpr(MAX_SLOTS)
_WORD_TOPK_C = tl.constexpr(_WORD_TOPK)
# At most this many tokens, one CTA per CU: twice the registers (AGPRs) per wave, enough to read the activation
# operand A_AHEAD_CPC1 K-steps ahead of its MFMAs (with two CTAs per CU the reads spill); more tokens give each CTA
# more units, and two CTAs per CU overlap one's weight wait with the other's MFMAs.
CPC1_MAX_TOKENS = 2
_NW_C = tl.constexpr(4)  # warps per CTA
A_AHEAD_CPC1 = 2
# Contiguous columns a lane in the finalized row's stores (``_out_layout``, C < 2048): 2 (C = 512) spreads the row
# over the four waves, one 4-byte store per lane.
OUT_VEC = 2
# Rules for quantizing the stage-1 intermediate ``silu(gate) * up`` to MXFP4 (``mids_quant``).
MIDS_QUANT = ("aiter", "flydsl")
# Orders of the experts' units within a stage (``unit_order``): None = the experts with more than 16 rows first, then
# by id; "count" = by descending row count of the call (ties by id), so the busiest experts' units go first.
UNIT_ORDER = (None, "count")
# Widths of the FFN boundary (``boundary=``) that the tail's row layouts and its tests cover.
BOUNDARY_COLS = (8192, )


@triton.jit
def _or(a, b):
    return a | b


@triton.jit
def _early(ids_v, act, j, NE, E: tl.constexpr):
    """The active experts by ascending id, from the routing ids alone (no sort): marks them in LDS ``act`` [2 E]
    ([0, E]: 1 if active; [E, 2 E): their exclusive rank by id). Returns the j-th active expert (-1 if none), the id of
    the NE-th one (E if there are at most NE), and the number of active experts. The first NE active experts by id are
    the "early" experts: their stage-1 unit sets come first in every unit order, so CTA ``pid < NT1 NE`` knows its
    first unit (expert j = pid / NT1, column tile pid % NT1) before the routing tables are built."""
    tl.static_assert(E < 512, "_early packs expert ids + 1 into 9-bit fields")
    e = tl.arange(0, E)
    tlx.local_store(tlx.local_slice(act, [0], [E]), tl.zeros((E, ), tl.int32))
    tlx.workgroup_barrier()
    tlx.local_scatter(act, tl.full(ids_v.shape, 1, tl.int32), tl.minimum(ids_v, E), 0)
    tlx.workgroup_barrier()
    a = (tlx.local_load(tlx.local_slice(act, [0], [E])) != 0).to(tl.int32)
    r = tl.cumsum(a, 0) - a
    tlx.local_store(tlx.local_slice(act, [E], [E]), r)
    on = a != 0
    v = tl.sum(tl.where(on & (r == j), e + 1, 0) | tl.where(on & (r == NE), (e + 1) << 9, 0) | (a << 18), 0)
    tlx.workgroup_barrier()
    e_j = tlx.assume_uniform((v & 511) - 1)
    thr = (v >> 9) & 511
    e_thr = tlx.assume_uniform(tl.where(thr == 0, E, thr - 1))
    return e_j, e_thr, tlx.assume_uniform(v >> 18)


@triton.jit
def _routing(ids, tab, E: tl.constexpr, S_PAD: tl.constexpr, ORDER: tl.constexpr = False, COUNT: tl.constexpr = False,
             act=None, e_thr=None, ne=None):
    """Routing tables in LDS (one int32 buffer ``tab``): the slots sorted by (expert, slot) at [0, S_PAD), each
    active expert's first and past-the-end sorted position at [S_PAD + e] and [S_PAD + 2 E + e], and the order of
    the experts' unit sets at [S_PAD + 4 E + j]: the active experts in ascending order, or with ``ORDER`` the early
    experts of ``_early`` (``ne`` of them, the active ids below ``e_thr``, by id; ``act`` holds their ranks; none
    without ``act``), then the other experts with more than 16 slots (more than one 16-row block per unit), then
    those with more than ``ROW_CAP`` (their rows ``ROW_CAP`` ..), then the other non-early experts, each in
    ascending order (without ``ORDER`` the order by id puts the early experts first anyway). With ``COUNT`` (needs
    ``ORDER`` and E a power of two) the experts are sorted by descending row count (ties by ascending id) instead of
    ascending id, in the tables too; the groups stay the same. Returns the number of active experts, where the
    experts with more than ``ROW_CAP`` slots start in the order and their number (0 without ``ORDER``), and 1 if an
    expert has more rows than its units cover (2 ``ROW_CAP`` with ``ORDER``, else ``ROW_CAP``; distinct ids per
    token never exceed it). The ids are in ``[0, E]``, E marking padding, as ``_bad_ids`` leaves them."""
    s = tl.arange(0, S_PAD)
    if COUNT:
        valid = (ids >= 0) & (ids < E)
        cnt = tl.gather(tl.histogram(ids, E, mask=valid), tl.where(valid, ids, 0), 0)
        # (S_PAD - count, expert): at most S_PAD * E - 1 for a valid slot, S_PAD * E for padding.
        keys = tl.sort(tl.where(valid, (S_PAD - cnt) * E + ids, S_PAD * E) * S_PAD + s)
        kh = keys // S_PAD
        e_s = tl.where(kh < S_PAD * E, kh % E, E)
    else:
        keys = tl.sort(ids * S_PAD + s)
        e_s = keys // S_PAD
    prev = tl.gather(e_s, tl.maximum(s - 1, 0), 0)
    nxt = tl.gather(e_s, tl.minimum(s + 1, S_PAD - 1), 0)
    first = (e_s < E) & ((s == 0) | (prev != e_s))
    last = (e_s < E) & ((s == S_PAD - 1) | (nxt != e_s))
    CAP: tl.constexpr = 2 * _ROW_CAP_C if ORDER else _ROW_CAP_C
    over = 0
    if S_PAD > CAP:
        over = tl.max(
            (first & (tl.gather(e_s, tl.minimum(s + CAP, S_PAD - 1), 0) == e_s) & (s + CAP < S_PAD)).to(tl.int32), 0)
    # Entries that are not written go to the unused slot E of each table.
    tlx.local_scatter(tab, keys % S_PAD, s, 0)
    tlx.local_scatter(tab, s, S_PAD + tl.where(first, e_s, E), 0)
    tlx.local_scatter(tab, s + 1, S_PAD + 2 * E + tl.where(last, e_s, E), 0)
    if ORDER:
        # An expert's slots are contiguous in sorted order: it has more than n slots iff slot s + n is still its own.
        lng = first & (tl.gather(e_s, tl.minimum(s + 16, S_PAD - 1), 0) == e_s) & (s + 16 < S_PAD)
        hot = first & (tl.gather(e_s, tl.minimum(s + _ROW_CAP_C, S_PAD - 1), 0) == e_s) & (s + _ROW_CAP_C < S_PAD)
        # The early experts (``_early``) first, by id; then the others' groups. The three counts of the others in one
        # scan and one sum (10 bits each: at most S_PAD <= 512).
        if act is None:
            early = first & False
            ne = 0
        else:
            early = first & (e_s < e_thr)
        packed = (first & ~early).to(tl.int32) | ((lng & ~early).to(tl.int32) << 10) | (hot.to(tl.int32) << 20)
        ranks = tl.cumsum(packed, 0) - packed
        tot = tl.sum(packed, 0)
        n_act = ne + (tot & 1023)
        n_long = ne + ((tot >> 10) & 1023)
        n_hot = tot >> 20
        r_all = ranks & 1023
        r_lng = (ranks >> 10) & 1023
        pos = tl.where(lng, ne + r_lng, n_long + n_hot + r_all - r_lng)
        if act is not None:
            pos = tl.where(early, tlx.local_gather(act, E + tl.minimum(e_s, E - 1), 0), pos)
        dump = S_PAD + 6 * E - 1
        tlx.local_scatter(tab, e_s, tl.where(first, S_PAD + 4 * E + pos, dump), 0)
        tlx.local_scatter(tab, e_s, tl.where(hot, S_PAD + 4 * E + n_long + (ranks >> 20), dump), 0)
        tlx.workgroup_barrier()
    else:
        rank = tl.cumsum(first.to(tl.int32), 0) - 1
        tlx.local_scatter(tab, e_s, S_PAD + 4 * E + tl.where(first, rank, E), 0)
        tlx.workgroup_barrier()
        n_act = tl.sum(first.to(tl.int32), 0)
        n_long = 0
        n_hot = 0
    return n_act, n_long, n_hot, over


@triton.jit
def _lds1(tab, idx):
    """One int32 of an LDS table."""
    return tl.sum(tlx.local_gather(tab, tl.full((1, ), 0, tl.int32) + idx, 0), 0)


@triton.jit
def _decode(u, n_act, n_long, n_hot, tab, E: tl.constexpr, NT1: tl.constexpr, NT2: tl.constexpr, S_PAD: tl.constexpr,
            ORDER: tl.constexpr):
    """Unit u -> (stage 0/1, expert, column tile, first row). Per stage, the experts' unit sets in ``_routing``'s
    order."""
    u1 = (n_act + n_hot) * NT1
    st = (u >= u1).to(tl.int32)
    v = tl.where(st == 0, u, u - u1)
    nt = tl.where(st == 0, NT1, NT2)
    j = tl.minimum(v // nt, n_act + n_hot - 1)
    e = _lds1(tab, S_PAD + 4 * E + j)
    if ORDER:
        rb = tl.where((j >= n_long) & (j < n_long + n_hot), _ROW_CAP_C, 0)
    else:
        rb = 0
    return st, tlx.assume_uniform(e), v % nt, rb


@triton.jit
def _unit_bases(st, e, nn, W13, S13, W2, S2, K: tl.constexpr, I_R: tl.constexpr, C: tl.constexpr):
    """Base of the unit's 64 weight rows, of its packed scales, and the scales' K-pair stride."""
    e64 = e.to(tl.int64)
    if st == 0:
        wb = W13 + e64 * (2 * I_R * (K // 2)) + nn * (64 * (K // 2))
        sb = S13 + e64 * ((K // 512) * 2 * I_R * 16) + nn * (64 * 16)
    else:
        wb = W2 + e64 * (C * (K // 2)) + nn * (64 * (K // 2))
        sb = S2 + e64 * ((K // 512) * C * 16) + nn * (64 * 16)
    return wb, sb, tl.multiple_of(tl.where(st == 0, 2 * I_R * 16, C * 16), 16)


@triton.jit
def _group_slots(tab, e, base, R: tl.constexpr, S_PAD: tl.constexpr, E: tl.constexpr):
    """Slots of expert e's rows base .. base + R - 1 (its slots in slot order), their validity, and e's count."""
    first = _lds1(tab, S_PAD + e)
    count = _lds1(tab, S_PAD + 2 * E + e) - first
    m = tl.arange(0, R)
    valid = (base + m) < count
    return tlx.local_gather(tab, tl.where(valid, first + base + m, 0), 0), valid, count


@triton.jit
def _pack4(q, R: tl.constexpr, NW: tl.constexpr):
    """uint8 [R, 4 NW] -> int32 [R, NW], little-endian."""
    sh = 8 * tl.arange(0, 4)
    return tl.sum(tl.reshape(q, (R, NW, 4)).to(tl.int32) << sh[None, None, :], 2)


@triton.jit
def _unpack4(p, R: tl.constexpr, NW: tl.constexpr):
    """int32 [R, NW] -> uint8 [R, 4 NW], little-endian (inverse of ``_pack4``)."""
    b0 = (p & 0xFF).to(tl.uint8)
    b1 = ((p >> 8) & 0xFF).to(tl.uint8)
    b2 = ((p >> 16) & 0xFF).to(tl.uint8)
    b3 = ((p >> 24) & 0xFF).to(tl.uint8)
    return tl.reshape(tl.join(tl.join(b0, b2), tl.join(b1, b3)), (R, 4 * NW))


@triton.jit
def _word(payload, tag):
    return (payload.to(tl.int64) << 32) | (tag.to(tl.int64) & 0xFFFFFFFF)


@triton.jit
def _scale_pos(g):
    """Position of group g's scale among a row's packed scale bytes: per 512 values, [g % 4][g // 4 % 2][g // 8 % 2]
    (the packed pair order of ``moe_mxfp._scale_off``)."""
    return (g // 16) * 16 + (g % 4) * 4 + ((g // 4) % 2) * 2 + (g // 8) % 2


@triton.jit
def _pos_group(q):
    """Inverse of ``_scale_pos``."""
    r = q % 16
    return (q // 16) * 16 + r // 4 + 4 * ((r // 2) % 2) + 8 * (r % 2)


@triton.jit
def _fin_row(ybuf, kk: tl.constexpr, nw, HAS_NORM_W: tl.constexpr, C: tl.constexpr, L: tl.constexpr):
    """Slot row ``kk`` of the token (BF16 bits in LDS), times the norm weight (in layout ``L``), in FP32, in layout
    ``L``."""
    bits = tlx.local_load(tlx.local_slice(ybuf, [kk * C], [C]), layout=L)
    x = bits.to(tl.bfloat16, bitcast=True).to(tl.float32)
    if HAS_NORM_W:
        x = (x * nw).to(tl.bfloat16).to(tl.float32)
    return x


@triton.constexpr_function
def _out_layout(C, VEC):
    """A [C] finalized row of a 4-wave program: VEC contiguous columns a lane (one vector store per row and lane), the
    lanes then the waves over the next columns, registers over the rest. The finalized row is elementwise in the slot
    rows, so its layout does not change its bits; only the sums of squares need ``row_layout``. VEC = 0 keeps
    ``row_layout(C)`` (for C >= 2048, where the final loop applies the norm weight read in that layout)."""
    if VEC == 0:
        return row_layout(C)
    assert C >= 64 * VEC
    span = 64 * VEC
    warps = []
    for _ in range(2):
        warps.append(span if span < C else 0)
        span = span * 2 if span < C else span
    regs = [1 << i for i in range(VEC.bit_length() - 1)]
    while span < C:
        regs.append(span)
        span *= 2
    return tlx.layout(shape=(tuple([2] * 8), tuple([2] * len(regs))),
                      stride=(tuple([VEC << i for i in range(6)] + warps), tuple(regs)))


@triton.constexpr_function
def _rows_layout(KP, C):
    """[KP, C] slot rows: each row distributed as ``row_layout(C)`` (C < 2048), the rows over registers."""
    assert C < 2048
    regs = [64 << i for i in range((C // 64).bit_length() - 1)] + [C << i for i in range(KP.bit_length() - 1)]
    return tlx.layout(shape=(tuple([2] * 8), tuple([2] * len(regs))),
                      stride=(tuple([1 << i for i in range(6)] + [0, 0]), tuple(regs)))


@triton.constexpr_function
def _a_tile_layout(K):
    """The LDS A tile [16, K / 2] with 16 bytes of padding after each row. Unpadded rows are K / 2 bytes apart, so the
    16 rows an MFMA operand read touches fall in one bank group (a 16-way conflict on every K-step)."""
    return tlx.padded_shared_layout_encoding.with_identity_for([(K // 2, 16)], [16, K // 2], [1, 0])


@triton.constexpr_function
def _mma_layout():
    return tlx.amd_mfma_layout(version=4, instr_shape=[16, 16, 128], transposed=True, warps_per_cta=[1, 4])


@triton.constexpr_function
def _bsp_layout():
    """Packed B scale pairs [64, 4, 2, 2]: lanes over (row % 16, g % 4), waves over row // 16, registers over
    (step, g // 4)."""
    return tlx.layout(shape=((2, 2, 2, 2, 2, 2, 2, 2), (2, 2)), stride=((16, 32, 64, 128, 4, 8, 256, 512), (1, 2)))


@triton.constexpr_function
def _asp_layout():
    """Packed A scale pairs [16, 4, 2, 2], the same in every wave."""
    return tlx.layout(shape=((2, 2, 2, 2, 2, 2, 2, 2), (2, 2)), stride=((16, 32, 64, 128, 4, 8, 0, 0), (1, 2)))


@triton.constexpr_function
def _gate_up_layout():
    """[16, 64] with columns c and c + 32 in one thread, so the gate / up split stays in registers."""
    return tlx.layout(shape=((2, 2, 2, 2, 2, 2, 2, 2), (2, 2)), stride=((2, 4, 8, 16, 64, 128, 256, 512), (1, 32)))


@triton.constexpr_function
def _row_layout():
    """[16, 64] with four consecutive columns per thread."""
    return tlx.layout(shape=((2, 2, 2, 2, 2, 2, 2, 2), (2, 2)), stride=((4, 8, 16, 32, 64, 128, 256, 512), (1, 2)))


@triton.jit
def _b_offsets(K: tl.constexpr):
    """Pinned offsets of one 64-row x 128-byte K-step of a unit, and of its packed scale pairs."""
    b_op: tl.constexpr = tlx.dot_operand_layout(1, _mma_layout(), k_width=16)
    b_off = tlx.require_layout(
        _shuf_off(tl.arange(0, 64)[None, :],
                  tl.arange(0, 128)[:, None], K // 2).to(tl.int32), b_op, pin=True)
    bsp_off = tlx.require_layout(_scale_pair_off(tl.arange(0, 64)).to(tl.int32), _bsp_layout(), pin=True)
    return b_off, bsp_off


@triton.jit
def _load_unit(wb, sb, ps, has, b_off, bsp_off, K: tl.constexpr, LO: tl.constexpr = 0, HI: tl.constexpr = 0):
    """Issue one unit's 64 x K weights (K / 256 steps) and its K / 512 packed scale pairs; with HI > 0 only steps
    LO .. HI - 1 (even bounds) and their scale pairs."""
    lo: tl.constexpr = LO
    hi: tl.constexpr = HI if HI > 0 else K // 256
    Bt = tl.tuple([])
    for s in tl.static_range(lo, hi):
        Bt += tl.tuple([tlx.buffer_load(wb + s * 2048, b_off, mask=has, cache=".cg", contiguity=16)])
    BS = tl.tuple([])
    for p in tl.static_range(lo // 2, hi // 2):
        BS += tl.tuple([tlx.buffer_load(sb + p * ps, bsp_off, mask=has, cache=".cg", contiguity=4)])
    return Bt, BS


@triton.jit
def _unit_mma(Bt, BS, a_data, a_sc, nwb, nsb, nps, has_n, b_off, bsp_off, K: tl.constexpr, ISSUE: tl.constexpr = True,
              AHEAD: tl.constexpr = 0):
    """acc[16, 64] = A (LDS: 16 rows of K FP4 values + packed scales) x the unit's weights (registers), one K-step of
    two 16x16x128 scaled MFMAs at a time, in K order. The next unit's step s is issued right after step s is consumed
    (masked off without ``has_n``). With ``AHEAD`` > 0 each step's activation operand and scales are read ``AHEAD``
    steps before its MFMAs, each step in its own scheduling region (the LDS round trip off the MFMA
    chain; needs the registers of one CTA per CU). The MFMA order is the same, so every engine of this op agrees bit
    for bit."""
    a_op: tl.constexpr = tlx.dot_operand_layout(0, _mma_layout(), k_width=16)
    NS: tl.constexpr = K // 256
    acc = tlx.zeros((16, 64), tl.float32, layout=_mma_layout())
    NB = tl.tuple([])
    NBS = tl.tuple([])
    if AHEAD == 0:
        for s in tl.static_range(NS):
            if s % 2 == 0:
                asp = tlx.local_load(tlx.local_slice(a_sc, [0, (s // 2) * 4, 0, 0], [16, 4, 2, 2]),
                                     layout=_asp_layout())
                a_pair = _unpack_pair(asp, 16)
                b_pair = _unpack_pair(BS[s // 2], 64)
                if ISSUE:
                    NBS += tl.tuple(
                        [tlx.buffer_load(nsb + (s // 2) * nps, bsp_off, mask=has_n, cache=".cg", contiguity=4)])
            a = tlx.local_load(tlx.local_slice(a_data, [0, s * 128], [16, 128]), layout=a_op)
            if ISSUE:
                NB += tl.tuple([tlx.buffer_load(nwb + s * 2048, b_off, mask=has_n, cache=".cg", contiguity=16)])
            acc = tl.dot_scaled(a, a_pair[s % 2], "e2m1", Bt[s], b_pair[s % 2], "e2m1", acc)
            if ISSUE:
                # Step s's two MFMAs, then the next unit's step-s loads (two weight dwordx4 and, every other step, the
                # scale loads). Left free, the scheduler can sink the loads past half of the MFMAs, which delays the
                # next unit's weights.
                tlx.amd_sched_group_barrier(0x8, 2, 0)
                tlx.amd_sched_group_barrier(0x20, 4 if s % 2 == 0 else 2, 0)
    else:
        ASC = tl.tuple([])
        A = tl.tuple([])
        # Iteration i reads step i's operand (and scales) and runs step i - AHEAD.
        for i in tl.static_range(NS + AHEAD):
            if i < NS:
                A += tl.tuple([tlx.local_load(tlx.local_slice(a_data, [0, i * 128], [16, 128]), layout=a_op)])
                if i % 2 == 0:
                    ASC += tl.tuple([
                        tlx.local_load(tlx.local_slice(a_sc, [0, (i // 2) * 4, 0, 0], [16, 4, 2, 2]),
                                       layout=_asp_layout())
                    ])
            if i >= AHEAD:
                if (i - AHEAD) % 2 == 0:
                    a_pair = _unpack_pair(ASC[(i - AHEAD) // 2], 16)
                    b_pair = _unpack_pair(BS[(i - AHEAD) // 2], 64)
                    if ISSUE:
                        NBS += tl.tuple([
                            tlx.buffer_load(nsb + ((i - AHEAD) // 2) * nps, bsp_off, mask=has_n, cache=".cg",
                                            contiguity=4)
                        ])
                if ISSUE:
                    NB += tl.tuple(
                        [tlx.buffer_load(nwb + (i - AHEAD) * 2048, b_off, mask=has_n, cache=".cg", contiguity=16)])
                acc = tl.dot_scaled(A[i - AHEAD], a_pair[(i - AHEAD) % 2], "e2m1", Bt[i - AHEAD],
                                    b_pair[(i - AHEAD) % 2], "e2m1", acc)
            tlx.amd_sched_barrier(0)
    return acc, NB, NBS


@triton.jit
def _mxfp4_quant_flydsl(x, BM: tl.constexpr, BN: tl.constexpr):
    """fp32 [BM, BN] -> (packed E2M1 uint8 [BM, BN // 2], E8M0 uint8 [BM, BN // 32]) with the scale rule of AITER
    FlyDSL's stage-1 FP4 output: E8M0 = max(biased exponent of (bits(amax) + 0x400000) - 2, 0); values rounded to
    E2M1 by the scaled pack (RNE, saturating), no zeroing of overflowing groups."""
    NG: tl.constexpr = BN // 32
    x = tl.reshape(x, (BM, NG, 32))
    amax = tl.max(tl.abs(x), axis=2)
    bits = (amax.to(tl.int32, bitcast=True) + 0x400000).to(tl.uint32, bitcast=True)
    sb = tl.maximum(((bits >> 23) & 0xFF).to(tl.int32) - 2, 0)
    sf = (sb << 23).to(tl.float32, bitcast=True)
    lo, hi = tl.split(tl.reshape(x, (BM, NG, 16, 2)))
    sf = tl.broadcast_to(sf[:, :, None], (BM, NG, 16))
    packed = tl.inline_asm_elementwise("v_cvt_scalef32_pk_fp4_f32 $0, $1, $2, $3", "=v,v,v,v", [lo, hi, sf],
                                       dtype=tl.int32, is_pure=True, pack=1)
    return tl.reshape(packed.to(tl.uint8), (BM, BN // 2)), tl.reshape(sb.to(tl.uint8), (BM, NG))


@triton.jit
def _mids_quant(h, BM: tl.constexpr, BN: tl.constexpr, MIDS_FLYDSL: tl.constexpr):
    """The stage-1 intermediate ``h = silu(gate) * up`` (fp32) -> MXFP4 by the ``mids_quant`` rule: ``"aiter"``
    rounds ``h`` to BF16 and quantizes it as AITER's ``dynamic_mxfp4_quant`` (``moe_mxfp4``'s stage 1);
    ``"flydsl"`` quantizes the fp32 ``h`` as AITER FlyDSL's fused stage 1."""
    if MIDS_FLYDSL:
        return _mxfp4_quant_flydsl(h, BM, BN)
    else:
        return _mxfp4_quant(h.to(tl.bfloat16).to(tl.float32), BM, BN)


@triton.jit
def _swiglu_mxfp4(acc, MIDS_FLYDSL: tl.constexpr):
    """Stage-1 unit accumulator [16, 32 gate | 32 up] -> MXFP4 mids (uint8 [16, 16]) and E8M0 scales (uint8 [16, 1])."""
    g, u = tl.split(tl.permute(tl.reshape(tlx.require_layout(acc, _gate_up_layout()), (16, 2, 32)), (0, 2, 1)))
    return _mids_quant(_silu(g) * u, 16, 32, MIDS_FLYDSL)


@triton.jit
def _a_group_ptrs(rows_ptr, ids, e, base, st, ROWW: tl.constexpr, K: tl.constexpr, TOP_K: tl.constexpr,
                  S_PAD: tl.constexpr, E: tl.constexpr):
    """Word offsets (from rows_ptr) of expert e's rows base .. base + 3 (data [4, K / 8], scales [4, K / 32]) and
    their validity [4, 1]."""
    slots, valid, count = _group_slots(ids, e, base, 4, S_PAD, E)
    arow = tl.where(st == 0, slots // TOP_K, slots) * ROWW
    w = tl.arange(0, K // 8)
    doff = arow[:, None] + ((w // 4) * 5 + w % 4)[None, :]
    soff = arow[:, None] + (_pos_group(tl.arange(0, K // 32)) * 5 + 4)[None, :]
    return doff, soff, valid[:, None]


@triton.jit
def _peek(base, offs, mask, VEC: tl.constexpr = 1):
    """One uncached, branch-free read of tagged words (the first poll; masked words read as 0)."""
    return tlx.buffer_load(base, offs, mask=mask, other=0, cache=".cv", contiguity=VEC)


@triton.jit
def _respin(w, base, offs, mask, tag, failed, ERR, MAX_SPINS: tl.constexpr, TIMEOUT: tl.constexpr,
            SMALL: tl.constexpr = False):
    """Poll tagged words (already read once into ``w``) until every masked word carries ``tag``; returns them and the
    CTA's failed flag, set when the wait gives up (MAX_SPINS polls, TIMEOUT ticks, or the error word set elsewhere).
    Skipped once ``failed`` is set. Keep ``w`` the loop's only consumer (no check before the loop): with a second use
    the compiler may issue the first read twice, in two layouts, and a wave can return words read before the CTA's
    check passed on the other read. The poll state folds ``failed`` and the late flag into the reduction of the words
    (see ``comm.poll_late``); with SMALL (fewer words than threads, so every warp reads them) it is then reduced over
    the program's warps as well (``comm.program_max``), so all warps leave the poll together."""
    n = 0
    late = failed * 2
    st = 1
    t0 = tl.to_tensor(0).to(tl.int64)
    while (st == 1) & (n < MAX_SPINS):
        st = tl.max(tl.where(mask, w.to(tl.int32) != tag, False).to(tl.int32) | late)
        if SMALL:
            st = comm.program_max(st, _NW_C)
        if st == 1:
            w = tl.load(base + offs, mask=mask, other=0, volatile=True)
            n += 1
            late, t0 = comm.poll_late(t0, n, ERR, TIMEOUT, _NW_C)
    return w, failed | (st != 0).to(tl.int32)


@triton.jit
def _fail(ERR_PTRS, code, W: tl.constexpr, TRAP: tl.constexpr):
    """Raise every rank's error word to ``code`` (1: a wait gave up, 2: invalid routing ids) and, with TRAP, trap."""
    comm.raise_err(ERR_PTRS, code, W)
    if TRAP:
        comm.trap()


@triton.jit
def _a_group_store(words, swords, rg: tl.constexpr, a_data, a_sc, K: tl.constexpr):
    """Rows 4 rg .. of the LDS A tile from their tagged words: the FP4 bytes and the packed scale bytes."""
    tlx.local_store(tlx.local_slice(a_data, [4 * rg, 0], [4, K // 2]), _unpack4((words >> 32).to(tl.int32), 4, K // 8))
    sb = ((swords >> 32) & 0xFF).to(tl.uint8)
    tlx.local_store(tlx.local_slice(a_sc, [4 * rg, 0, 0, 0], [4, K // 128, 2, 2]), tl.reshape(sb, (4, K // 128, 2, 2)))


@triton.jit
def _load_a_group(rows_ptr, ids, e, rg: tl.constexpr, st, a_data, a_sc, tag, failed, ERR, ROWW: tl.constexpr,
                  K: tl.constexpr, TOP_K: tl.constexpr, S_PAD: tl.constexpr, MAX_SPINS: tl.constexpr,
                  TIMEOUT: tl.constexpr, base, E: tl.constexpr):
    """Rows base + 4 rg .. of expert e: wait for their tagged words, then put them into rows 4 rg .. of the A tile."""
    doff, soff, valid = _a_group_ptrs(rows_ptr, ids, e, base + 4 * rg, st, ROWW, K, TOP_K, S_PAD, E)
    words = _peek(rows_ptr, doff, valid)
    swords = _peek(rows_ptr, soff, valid)
    words, failed = _respin(words, rows_ptr, doff, valid, tag, failed, ERR, MAX_SPINS, TIMEOUT)
    swords, failed = _respin(swords, rows_ptr, soff, valid, tag, failed, ERR, MAX_SPINS, TIMEOUT)
    _a_group_store(words, swords, rg, a_data, a_sc, K)
    return failed


@triton.jit
def _load_a(rows_ptr, ids, e, st, a_data, a_sc, tag, failed, ERR, ROWW: tl.constexpr, K: tl.constexpr,
            TOP_K: tl.constexpr, S_PAD: tl.constexpr, MAX_SPINS: tl.constexpr, TIMEOUT: tl.constexpr, base, count,
            E: tl.constexpr):
    for rg in tl.static_range(4):
        if base + 4 * rg < count:
            failed = _load_a_group(rows_ptr, ids, e, rg, st, a_data, a_sc, tag, failed, ERR, ROWW, K, TOP_K, S_PAD,
                                   MAX_SPINS, TIMEOUT, base, E)
    tlx.workgroup_barrier()
    return failed


@triton.jit
def _epilogue(st, acc, ids, e, nn, base, MID_PTRS, YS, tag, half, rank, drop, ebuf, K: tl.constexpr, I_R: tl.constexpr,
              C: tl.constexpr, W: tl.constexpr, ROWW: tl.constexpr, S_PAD: tl.constexpr, E: tl.constexpr,
              MIDS_FLYDSL: tl.constexpr):
    slots, valid, count = _group_slots(ids, e, base, 16, S_PAD, E)
    slot64 = slots.to(tl.int64)
    if st == 0:
        q, qs = _swiglu_mxfp4(acc, MIDS_FLYDSL)
        # The row's group (4 data words and the scale word, contiguous) as one [16, 8] store per rank: bytes 0..15
        # the FP4 values, byte 16 the scale.
        q32 = tl.reshape(tl.permute(tl.join(q, tl.zeros_like(q)), (0, 2, 1)), (16, 32))
        b = tl.arange(0, 32)[None, :]
        q32 = tl.where(b == 16, tl.broadcast_to(qs, (16, 32)), q32)
        words = _word(_pack4(q32, 16, 8), tag)  # [16, 8], words 5 .. 7 unused
        # Through LDS, so each group of 4 rows goes to all ranks in one [W, 4, 8] store: few store instructions,
        # which queue behind the next unit's weight loads.
        tlx.local_store(ebuf, words)
        tlx.workgroup_barrier()
        peers = tl.load(MID_PTRS + tl.arange(0, W)).to(tl.pointer_type(tl.int64)) + half
        k8 = tl.arange(0, 8)[None, :]
        for g in tl.static_range(4):
            if base + 4 * g < count:
                w4 = tlx.local_load(tlx.local_slice(ebuf, [4 * g, 0], [4, 8]))
                s4, v4, _ = _group_slots(ids, e, base + 4 * g, 4, S_PAD, E)
                keep = (v4 & (drop == 0))[:, None] & (k8 < 5)
                dst = s4.to(tl.int64)[:, None] * ROWW + (rank * (I_R // 32) + nn) * 5 + k8
                tl.store(peers[:, None, None] + dst[None, :, :], tl.broadcast_to(w4[None, :, :], (W, 4, 8)),
                         mask=tl.broadcast_to(keep[None, :, :], (W, 4, 8)))
    else:
        y0, y1 = tl.split(tl.reshape(tlx.require_layout(acc, _row_layout()).to(tl.bfloat16), (16, 32, 2)))
        p = (y0.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF) | (y1.to(tl.int16, bitcast=True).to(tl.int32) << 16)
        j = tl.arange(0, 32)
        tl.store(YS + slot64[:, None] * (C // 2) + nn * 32 + j[None, :], _word(p, tag),
                 mask=valid[:, None] & (drop == 0))


# ---- The FFN-boundary tail: unpooler partial, two-shot reduction over the ranks, boundary norms ----


@triton.jit
def _pairs(x, R: tl.constexpr, N: tl.constexpr):
    """BF16 [R, N] -> int32 [R, N / 2] (column 2 j in the low half, 2 j + 1 in the high half)."""
    a, b = tl.split(tl.reshape(x, (R, N // 2, 2)))
    return (a.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF) | (b.to(tl.int16, bitcast=True).to(tl.int32) << 16)


@triton.jit
def _unpairs32(p, SHAPE: tl.constexpr):
    """BF16 pairs (int32) -> BF16 of shape ``SHAPE`` (the pairs' shape, last dimension doubled; inverse of
    ``_pairs``)."""
    return tl.reshape(tl.join((p & 0xFFFF).to(tl.int16), ((p >> 16) & 0xFFFF).to(tl.int16)),
                      SHAPE).to(tl.bfloat16, bitcast=True)


@triton.jit
def _stores_done(x):
    """Wait until this thread's memory operations have completed (``s_waitcnt vmcnt(0)``). ``tl.debug_barrier()``
    alone does not wait for them on gfx950, so a flag stored after the barrier could become visible before the other
    threads' data stores."""
    return tl.inline_asm_elementwise("s_waitcnt vmcnt(0)", "=v,0,~{memory}", [x], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _nap(n):
    """A short sleep; its memory clobber keeps the rereads after it inside the polling loop."""
    return tl.inline_asm_elementwise("s_sleep 1", "=v,0,~{memory}", [n], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _probe(base, poffs, tag, failed, ERR, MAX_SPINS: tl.constexpr, TIMEOUT: tl.constexpr):
    """Wait until a few probe words carry ``tag`` (light polling traffic while the data is far from ready). Every
    reread is a branch-free uncached load (a volatile load waits for each element in turn). Bounded and returns the
    failed flag as ``_respin``; the probe words are few, so the state is reduced over the program's warps."""
    w = tlx.buffer_load(base, poffs, cache=".cv")
    n = 0
    late = failed * 2
    st = 1
    t0 = tl.to_tensor(0).to(tl.int64)
    while (st == 1) & (n < MAX_SPINS):
        st = comm.program_max(tl.max((w.to(tl.int32) != tag).to(tl.int32) | late), _NW_C)
        if st == 1:
            n = _nap(n)
            w = tlx.buffer_load(base, poffs, cache=".cv")
            n += 1
            late, t0 = comm.poll_late(t0, n, ERR, TIMEOUT, _NW_C)
    return failed | (st != 0).to(tl.int32)


@triton.jit
def _no_sentinel(p):
    """1 where neither BF16 of a pair is the receive buffers' sentinel 0xFFFF."""
    return (((p & 0xFFFF) != 0xFFFF) & (((p >> 16) & 0xFFFF) != 0xFFFF)).to(tl.int32)


@triton.jit
def _probe_sentinel(base, poffs, failed, ERR, MAX_SPINS: tl.constexpr, TIMEOUT: tl.constexpr):
    """Wait until a few probe pairs of a sentinel-filled buffer hold data. Bounded and returns the failed flag as
    ``_respin``; the state is reduced over the program's warps, as in ``_probe``."""
    w = tlx.buffer_load(base, poffs, cache=".cv")
    n = 0
    late = failed * 2
    st = 1
    t0 = tl.to_tensor(0).to(tl.int64)
    while (st == 1) & (n < MAX_SPINS):
        st = comm.program_max(tl.max((1 - _no_sentinel(w)) | late), _NW_C)
        if st == 1:
            n = _nap(n)
            w = tlx.buffer_load(base, poffs, cache=".cv")
            n += 1
            late, t0 = comm.poll_late(t0, n, ERR, TIMEOUT, _NW_C)
    return failed | (st != 0).to(tl.int32)


@triton.jit
def _spin_sentinel(w, base, offs, failed, ERR, MAX_SPINS: tl.constexpr, TIMEOUT: tl.constexpr, VEC: tl.constexpr = 2):
    """Reread pairs of a sentinel-filled buffer (read once into ``w``; ``base`` wave-uniform) with one branch-free
    uncached load each time until none holds the sentinel. Bounded and returns the failed flag as ``_respin``; as
    there, ``w`` stays the loop's only consumer."""
    n = 0
    late = failed * 2
    st = 1
    t0 = tl.to_tensor(0).to(tl.int64)
    while (st == 1) & (n < MAX_SPINS):
        st = tl.max((1 - _no_sentinel(w)) | late)
        if st == 1:
            n = _nap(n)
            w = tlx.buffer_load(base, offs, cache=".cv", contiguity=VEC)
            n += 1
            late, t0 = comm.poll_late(t0, n, ERR, TIMEOUT, _NW_C)
    return w, failed | (st != 0).to(tl.int32)


@triton.constexpr_function
def _unp_mma_layout():
    """``unpool``'s BF16 16x16x32 MFMA layout (as the standalone [16, C] x [C, 64] dot picks it)."""
    return tlx.amd_mfma_layout(version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[1, 4])


@triton.constexpr_function
def _bnd_half_layout(H):
    """Half ``h`` of a boundary row as [4, H / 8]: element (w, a) is ``norm_residual_norm``'s 8-wave row element of
    wave ``w + 4 h``, lane ``a / 8 % 64``, registers ``a % 8`` and ``a / 512``, so every thread holds the same elements
    in the same register order as the 8-wave kernel."""
    regs = [1, 2, 4] + [512 << i for i in range((H // 4096).bit_length() - 1)]
    return tlx.layout(shape=(tuple([2] * 8), tuple([2] * len(regs))),
                      stride=((8, 16, 32, 64, 128, 256, H // 8, H // 4), tuple(regs)))


@triton.constexpr_function
def _bnd_word_half_layout(H):
    """The BF16-pair words of ``_bnd_half_layout``: [4, H / 16], four words (eight elements) per lane."""
    regs = [1, 2] + [256 << i for i in range((H // 4096).bit_length() - 1)]
    return tlx.layout(shape=(tuple([2] * 8), tuple([2] * len(regs))),
                      stride=((4, 8, 16, 32, 64, 128, H // 16, H // 8), tuple(regs)))


@triton.jit
def _bnd_offsets(H: tl.constexpr, h: tl.constexpr, WORDS: tl.constexpr):
    """Row offsets of half h in ``_bnd_half_layout`` (elements) or ``_bnd_word_half_layout`` (words)."""
    if WORDS:
        w = tl.arange(0, 4)[:, None]
        a = tl.arange(0, H // 16)[None, :]
        o = (a % 256) + 256 * (w + 4 * h) + 2048 * (a // 256)
        return tlx.require_layout(o, _bnd_word_half_layout(H), pin=True)
    else:
        w = tl.arange(0, 4)[:, None]
        a = tl.arange(0, H // 8)[None, :]
        o = (a % 512) + 512 * (w + 4 * h) + 4096 * (a // 512)
        return tlx.require_layout(o, _bnd_half_layout(H), pin=True)


@triton.jit
def _bnd_sum(y0, y1):
    """The sum of a row held as two ``_bnd_half_layout`` halves, in the order of ``norm_residual_norm``'s 8-wave
    ``tl.sum``: each wave's sum (in-thread, then the 64-lane reduction), then the 8 wave sums by the count-down
    shuffle tree (waves w, w + 4 first, then w, w + 2, then w, w + 1)."""
    p = tl.sum(y0, axis=1) + tl.sum(y1, axis=1)
    return tl.sum(tl.sum(tl.reshape(p, (2, 2)), axis=0))


@triton.jit
def _bnd_half_load(base, o, layout: tl.constexpr):
    return tlx.require_layout(tlx.buffer_load(base, o, contiguity=4), layout, pin=True)


@triton.constexpr_function
def _xs_rows_layout(C):
    """[16, C] finalized rows (C >= 512): eight consecutive columns per lane, the waves over rows, each element held
    once (the dot operand layout would replicate the block in every wave)."""
    regs = [1, 2, 4] + [512 << i for i in range((C // 512).bit_length() - 1)] + [4 * C, 8 * C]
    return tlx.layout(shape=(tuple([2] * 8), tuple([2] * len(regs))),
                      stride=((8, 16, 32, 64, 128, 256, C, 2 * C), tuple(regs)))


@triton.constexpr_function
def _rs_word_layout(W):
    """Partial-tile words [W, 512] (16 rows x 32 words from each source): two consecutive words per lane and the W
    sources in registers, so the unpaired [W, 1024] is ``all_reduce``'s lane layout (VEC 4, NW 4)."""
    regs = [1] + [512 << i for i in range(W.bit_length() - 1)]
    return tlx.layout(shape=(tuple([2] * 8), tuple([2] * len(regs))),
                      stride=((2, 4, 8, 16, 32, 64, 128, 256), tuple(regs)))


@triton.jit
def _sentinel_free(x):
    """BF16 -> BF16 with the receive buffers' sentinel 0xFFFF (a NaN) replaced by the NaN 0x7FFF, as aiter's
    Lamport all-reduce sends it."""
    b = x.to(tl.int16, bitcast=True)
    return tl.where(b == -1, 0x7FFF, b).to(tl.int16).to(tl.bfloat16, bitcast=True)


@triton.jit
def _tail_unpool(q, XS, UNP_W, RS_PTRS, YS, y_last, T, rank, tag, par, failed, ERR, C: tl.constexpr, HO: tl.constexpr,
                 W: tl.constexpr, M_PAD: tl.constexpr, MAX_SPINS: tl.constexpr, TIMEOUT: tl.constexpr):
    """Unpooler tile q (64 output columns): the partial [T, 64] of this rank's finalized columns (``XS``) times its
    K slice of the unpooler, as the standalone K-sharded unpooler rounds it, pushed as BF16 pairs into the tile
    owner's sentinel-filled receive buffer."""
    mma: tl.constexpr = _unp_mma_layout()
    b_op: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=8)
    a_op: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=8)
    boff = tlx.require_layout((q * 64 + tl.arange(0, 64))[None, :] * C + tl.arange(0, C)[:, None], b_op, pin=True)
    # The weights wait for the last unit's slot row: issued earlier they take memory bandwidth from the last expert
    # units, and they still land before the finalized rows do.
    failed = _probe(YS, y_last + tl.zeros((1, ), tl.int32), tag, failed, ERR, MAX_SPINS, TIMEOUT)
    # Loaded straight into the MFMA operand layout (eight consecutive K per lane): a coalesced load would go through
    # a 64 KB LDS layout conversion, above the block's own LDS.
    wt = tlx.require_layout(tlx.buffer_load(UNP_W, boff, contiguity=8), b_op, pin=True)
    tlx.amd_sched_barrier(0)
    QW: tl.constexpr = HO // 64 // W
    RSH: tl.constexpr = W * QW * _MAX_TOKENS_C * 32
    owner = q // QW
    ql = q % QW
    # Loaded pointers are wave-uniform: without the hint every buffer access on them is a waterfall loop.
    rs_dst = tlx.assume_uniform(tl.load(RS_PTRS + owner)).to(tl.pointer_type(tl.int32)) + par * RSH
    NMB: tl.constexpr = M_PAD // 16
    r0 = 0
    xr = tl.arange(0, 16)[:, None]
    xc = tl.arange(0, C)[None, :]
    j = tl.arange(0, 32)
    # The finalized rows are plain BF16 behind one tagged flag word per row (written after the row's stores
    # completed): wait for the flags, read every row block, then compute and push (a read issued after a push would
    # wait for it). Rows past T read row T - 1 and are dropped at the stores.
    XSD = XS.to(tl.pointer_type(tl.bfloat16))
    XSF = XS + _MAX_TOKENS_C * C // 4
    failed = _probe(XSF, tl.minimum(r0 + tl.arange(0, NMB * 16), T - 1), tag, failed, ERR, MAX_SPINS, TIMEOUT)
    # Block mb + 1's rows are read before block mb's dot; every push waits until all blocks are computed.
    XR = tl.tuple([
        tlx.buffer_load(XSD, tlx.require_layout(tl.minimum(r0 + xr, T - 1) * C + xc, _xs_rows_layout(C), pin=True),
                        cache=".cv", contiguity=8)
    ])
    PW = tl.tuple([])
    for mb in tl.static_range(NMB):
        if mb + 1 < NMB:
            xo = tlx.require_layout(tl.minimum(r0 + (mb + 1) * 16 + xr, T - 1) * C + xc, _xs_rows_layout(C), pin=True)
            XR += tl.tuple([tlx.buffer_load(XSD, xo, cache=".cv", contiguity=8)])
        tlx.amd_sched_barrier(0)
        xs = tlx.require_layout(XR[mb], a_op)
        p = tl.dot(xs, wt, tlx.zeros((16, 64), tl.float32, layout=mma), out_dtype=tl.float32).to(tl.bfloat16)
        PW += tl.tuple([_pairs(_sentinel_free(tlx.require_layout(p, _row_layout())), 16, 64)])
    for mb in tl.static_range(NMB):
        m = r0 + mb * 16 + tl.arange(0, 16)
        dst = ((rank * QW + ql) * _MAX_TOKENS_C + m)[:, None] * 32 + j[None, :]
        tl.store(rs_dst + dst, PW[mb], mask=(m < T)[:, None] & (failed == 0))
    return failed


@triton.jit
def _tail_reduce(u, RS_PTRS, BR_PTRS, T, rank, par, failed, ERR, HO: tl.constexpr, W: tl.constexpr, M_PAD: tl.constexpr,
                 MAX_SPINS: tl.constexpr, TIMEOUT: tl.constexpr):
    """Reduction unit u = (owned tile, 16-row block) of this rank: the W sources' partials summed in rank order as
    ``all_reduce`` does, pushed as BF16 pairs into every rank's sentinel-filled row buffer. Runs on a CTA with no
    other tail role, so no store of its own is in flight when it polls (a load issued after a store waits for that
    store)."""
    NMB: tl.constexpr = M_PAD // 16
    QW: tl.constexpr = HO // 64 // W
    RSH: tl.constexpr = W * QW * _MAX_TOKENS_C * 32
    BRH: tl.constexpr = _MAX_TOKENS_C * (HO // 2)
    ql = u // NMB
    mb = u % NMB
    if mb * 16 < T:
        BRP = tl.tuple([])
        for r in tl.static_range(W):
            BRP += tl.tuple([tlx.assume_uniform(tl.load(BR_PTRS + r)).to(tl.pointer_type(tl.int32)) + par * BRH])
        rs_own = tlx.assume_uniform(tl.load(RS_PTRS + rank)).to(tl.pointer_type(tl.int32)) + par * RSH
        red_l: tl.constexpr = comm._lane_layout(W, 1024, 4, 4)
        src = tl.arange(0, W)[:, None]
        e = tl.arange(0, 512)[None, :]
        # Rows past T read row T - 1 (every source writes it) and are dropped at the stores.
        off = ((src * QW + ql) * _MAX_TOKENS_C + tl.minimum(mb * 16 + e // 32, T - 1)) * 32 + e % 32
        off = tlx.require_layout(off, _rs_word_layout(W), pin=True)
        # One pair of the last source first (light traffic), then all the pairs until none holds the sentinel; then
        # the sentinel back for the call after next, which uses this half again.
        last = (((rank + W - 1) % W * QW + ql) * _MAX_TOKENS_C + tl.minimum(mb * 16 + 15, T - 1)) * 32 + 31
        failed = _probe_sentinel(rs_own, last + tl.zeros((1, ), tl.int32), failed, ERR, MAX_SPINS, TIMEOUT)
        pairs, failed = _spin_sentinel(tlx.buffer_load(rs_own, off, cache=".cv", contiguity=2), rs_own, off, failed,
                                       ERR, MAX_SPINS, TIMEOUT)
        tlx.buffer_store(tlx.require_layout(off * 0 - 1, _rs_word_layout(W), pin=True), rs_own, off, contiguity=2)
        vals = tlx.require_layout(_unpairs32(pairs, (W, 1024)), red_l)
        red = tl.reshape(tl.sum(vals.to(tl.float32), axis=0).to(tl.bfloat16), (16, 64))
        rp = _pairs(_sentinel_free(tlx.require_layout(red, _row_layout())), 16, 64)
        m = mb * 16 + tl.arange(0, 16)
        dstb = m[:, None] * (HO // 2) + (rank * QW + ql) * 32 + tl.arange(0, 32)[None, :]
        for r in tl.static_range(W):
            tl.store(BRP[r] + dstb, rp, mask=(m < T)[:, None] & (failed == 0))
    return failed


@triton.jit
def _tail_boundary(t, BR_PTRS, BSTREAM, BOUT, BNEW, POST_W, PRE_W, ALPHA, BETA, post_eps, pre_eps, rank, par, failed,
                   ERR, HO: tl.constexpr, POST_INPUT_SCALE: tl.constexpr, HAS_POST_WEIGHT: tl.constexpr,
                   HAS_PRE_WEIGHT: tl.constexpr, GATE: tl.constexpr, GATE_PER_CHANNEL: tl.constexpr,
                   PRE_NORM_BF16: tl.constexpr, MAX_SPINS: tl.constexpr, TIMEOUT: tl.constexpr):
    """``norm_residual_norm`` of token t's reduced unpooler row (polled from ``BR``), bit for bit: the row is held
    as two halves of the 8-wave kernel's per-thread elements and reduced in its order (``_bnd_sum``)."""
    L: tl.constexpr = _bnd_half_layout(HO)
    row = t.to(tl.int64)
    o0 = _bnd_offsets(HO, 0, False)
    o1 = _bnd_offsets(HO, 1, False)
    # The other operands first: loads return in order, so issued after the poll they would return after it.
    s0 = _bnd_half_load(BSTREAM + row * HO, o0, L)
    s1 = _bnd_half_load(BSTREAM + row * HO, o1, L)
    if GATE_PER_CHANNEL:
        al0 = _bnd_half_load(ALPHA, o0, L)
        al1 = _bnd_half_load(ALPHA, o1, L)
        be0 = _bnd_half_load(BETA, o0, L)
        be1 = _bnd_half_load(BETA, o1, L)
    elif GATE:
        al0 = tl.load(ALPHA)
        al1 = al0
        be0 = tl.load(BETA)
        be1 = be0
    if HAS_PRE_WEIGHT:
        pw0 = tlx.buffer_load(PRE_W, o0, contiguity=8).to(tl.float32)
        pw1 = tlx.buffer_load(PRE_W, o1, contiguity=8).to(tl.float32)
    if HAS_POST_WEIGHT:
        qw0 = tlx.buffer_load(POST_W, o0, contiguity=8).to(tl.float32)
        qw1 = tlx.buffer_load(POST_W, o1, contiguity=8).to(tl.float32)
    BRH: tl.constexpr = _MAX_TOKENS_C * (HO // 2)
    # Row t of this rank's sentinel-filled row buffer: HO / 2 BF16 pairs.
    br = tlx.assume_uniform(tl.load(BR_PTRS + rank)).to(tl.pointer_type(tl.int32)) + par * BRH + row * (HO // 2)
    wo0 = _bnd_offsets(HO, 0, True)
    wo1 = _bnd_offsets(HO, 1, True)
    failed = _probe_sentinel(br, HO // 2 - 1 + tl.zeros((1, ), tl.int32), failed, ERR, MAX_SPINS, TIMEOUT)
    p0, failed = _spin_sentinel(tlx.buffer_load(br, wo0, cache=".cv", contiguity=4), br, wo0, failed, ERR, MAX_SPINS,
                                TIMEOUT, 4)
    p1, failed = _spin_sentinel(tlx.buffer_load(br, wo1, cache=".cv", contiguity=4), br, wo1, failed, ERR, MAX_SPINS,
                                TIMEOUT, 4)
    # The sentinel back for the call after next, which uses this half again.
    WL: tl.constexpr = _bnd_word_half_layout(HO)
    tlx.buffer_store(tlx.require_layout(wo0 * 0 - 1, WL, pin=True), br, wo0, contiguity=4)
    tlx.buffer_store(tlx.require_layout(wo1 * 0 - 1, WL, pin=True), br, wo1, contiguity=4)
    x0 = tlx.require_layout(_unpairs32(p0, (4, HO // 8)), L, pin=True).to(tl.float32)
    x1 = tlx.require_layout(_unpairs32(p1, (4, HO // 8)), L, pin=True).to(tl.float32)
    if HAS_POST_WEIGHT and POST_INPUT_SCALE:
        x0 = (x0 * qw0).to(tl.bfloat16).to(tl.float32)
        x1 = (x1 * qw1).to(tl.bfloat16).to(tl.float32)
    # The squares and the gate pinned to what norm_residual_norm compiles to (its 8-wave kernel rounds each square and
    # fuses the gate's first product into an FMA): left free, the squares of the two halves can be contracted into the
    # reduction's adds.
    r = tl.rsqrt(_bnd_sum(sq(x0), sq(x1)) / HO + post_eps)
    n0 = x0 * r
    n1 = x1 * r
    if HAS_POST_WEIGHT and not POST_INPUT_SCALE:
        n0 = n0 * qw0
        n1 = n1 * qw1
    n0 = n0.to(tl.bfloat16).to(tl.float32)
    n1 = n1.to(tl.bfloat16).to(tl.float32)
    if GATE:
        ns0 = tl.fma(al0, s0, be0 * n0)
        ns1 = tl.fma(al1, s1, be1 * n1)
    else:
        ns0 = s0 + n0
        ns1 = s1 + n1
    ns0 = tlx.require_layout(ns0, L, pin=True)
    ns1 = tlx.require_layout(ns1, L, pin=True)
    if failed == 0:
        tlx.buffer_store(ns0, BNEW + row * HO, o0, contiguity=4)
        tlx.buffer_store(ns1, BNEW + row * HO, o1, contiguity=4)
    p0 = ns0
    p1 = ns1
    if PRE_NORM_BF16:
        p0 = p0.to(tl.bfloat16).to(tl.float32)
        p1 = p1.to(tl.bfloat16).to(tl.float32)
    r2 = tl.rsqrt(_bnd_sum(sq(p0), sq(p1)) / HO + pre_eps)
    m0 = p0 * r2
    m1 = p1 * r2
    if HAS_PRE_WEIGHT:
        m0 = m0 * pw0
        m1 = m1 * pw1
    if failed == 0:
        tlx.buffer_store(tlx.require_layout(m0.to(tl.bfloat16), L, pin=True), BOUT + row * HO, o0, contiguity=8)
        tlx.buffer_store(tlx.require_layout(m1.to(tl.bfloat16), L, pin=True), BOUT + row * HO, o1, contiguity=8)
    return failed


@triton.jit
def _bad_ids(ids_v, S, E: tl.constexpr, S_PAD: tl.constexpr):
    """1 if a routing id is outside [0, E); the ids with out-of-range ones replaced by the padding id E."""
    sl = tl.arange(0, S_PAD)
    bad = (sl < S) & ((ids_v < 0) | (ids_v >= E))
    return tl.max(bad.to(tl.int32), 0), tl.where(bad, E, ids_v)


# T and the rank stay runtime values (no specialization on 1 or multiples of 16): every rank, and every token count
# that selects the same variant (S_PAD, the unit order, CTAs per CU), runs one binary.
@triton.jit(do_not_specialize=["T", "rank"])
def _tp_experts_kernel(X, IDS, WTS, W13, S13, W2, S2, NORM_W, OUT, XQ, YS, MID_PTRS, WORD_PTRS, EPOCH, ERR, ERR_PTRS, T,
                       rank, eps, gain, E: tl.constexpr, K: tl.constexpr, I_R: tl.constexpr, C: tl.constexpr,
                       TOP_K: tl.constexpr, TOP_K_PAD: tl.constexpr, W: tl.constexpr, S_PAD: tl.constexpr,
                       HAS_NORM_W: tl.constexpr, MAX_SPINS: tl.constexpr, TIMEOUT: tl.constexpr, TRAP: tl.constexpr,
                       FAULT: tl.constexpr, TAB: tl.constexpr, MIDS_FLYDSL: tl.constexpr, FP32_ACC: tl.constexpr,
                       ROWS2D: tl.constexpr, A_AHEAD: tl.constexpr, EPOCH_COPIES: tl.constexpr, EPOCHS: tl.constexpr,
                       ORDER: tl.constexpr, XS=None, RS_PTRS=None, BR_PTRS=None, UNP_W=None, BSTREAM=None, BOUT=None,
                       BNEW=None, POST_W=None, PRE_W=None, ALPHA=None, BETA=None, post_eps=None, pre_eps=None,
                       TAIL: tl.constexpr = False, HO: tl.constexpr = 0, M_PAD: tl.constexpr = 16,
                       POST_INPUT_SCALE: tl.constexpr = True, HAS_POST_WEIGHT: tl.constexpr = False,
                       HAS_PRE_WEIGHT: tl.constexpr = False, GATE: tl.constexpr = False,
                       GATE_PER_CHANNEL: tl.constexpr = False, PRE_NORM_BF16: tl.constexpr = False,
                       COUNT: tl.constexpr = False, OUT_VEC: tl.constexpr = 2, EARLY_STEPS: tl.constexpr = 8):
    failed = comm.entry_failed(ERR, _NW_C)
    pid = tl.program_id(0)
    G = tl.num_programs(0)
    ROWW: tl.constexpr = K // 8 + K // 32
    NT1: tl.constexpr = I_R // 32
    NT2: tl.constexpr = C // 64
    QCH: tl.constexpr = K // 512

    tag = next_tag(tl.load(EPOCH + pid))
    # & 1, not % 2: the int32 counter wraps to negative values after 2^31 calls, where % 2 is -1.
    par = tag & 1
    S = T * TOP_K
    half = par.to(tl.int64) * (_MAX_SLOTS_C * ROWW)
    mids_own = tl.load(MID_PTRS + rank).to(tl.pointer_type(tl.int64)) + half

    # 1. The routing ids, then the first two quantization chunks' inputs, so these loads do not queue behind the
    # weights.
    sl = tl.arange(0, S_PAD)
    ids_v = tl.load(IDS + sl, mask=sl < S, other=E)
    bad, ids_v = _bad_ids(ids_v, S, E, S_PAD)
    xv = tl.load(X + (pid // QCH) * K + (pid % QCH) * 512 + tl.arange(0, 512), mask=pid < T * QCH, other=0.0)
    xv2 = tl.load(X + ((pid + G) // QCH) * K + ((pid + G) % QCH) * 512 + tl.arange(0, 512), mask=pid + G < T * QCH,
                  other=0.0)

    # 2. Quantize chunks pid, pid + G, ... (512 values of row qt) into tagged words of XQ row qt, ahead of the
    # weights (the stores do not queue behind them).
    for qi in range(pid, T * QCH, G):
        if qi == pid + G:
            xv = xv2
        elif qi != pid:
            xv = tl.load(X + (qi // QCH) * K + (qi % QCH) * 512 + tl.arange(0, 512))
        qt = qi // QCH
        qc = qi % QCH
        q, qs = _mxfp4_quant(tl.reshape(xv.to(tl.float32), (1, 512)), 1, 512)
        xrow = XQ + qt.to(tl.int64) * ROWW
        wd = tl.arange(0, 64)
        tl.store(xrow + (qc * 16 + wd // 4) * 5 + wd % 4, _word(tl.reshape(_pack4(q, 1, 64), (64, )), tag))
        gi = tl.arange(0, 16)
        tl.store(xrow + (qc * 16 + gi) * 5 + 4, _word(tl.reshape(qs, (16, )).to(tl.int32), tag))

    # 3. The first unit's weights: an early expert's stage-1 unit (``_early``) is known before the routing tables.
    act = tlx.local_alloc((2 * E, ), tl.int32, 1)[0]
    NE = (G + NT1 - 1) // NT1
    j0 = pid // NT1
    e_j, e_thr, n_all = _early(ids_v, act, j0, NE, E)
    ne = tl.minimum(NE, n_all)
    b_off, bsp_off = _b_offsets(K)
    wb, sb, ps = _unit_bases(0, tl.maximum(e_j, 0), pid % NT1, W13, S13, W2, S2, K, I_R, C)
    # Its first EARLY_STEPS K-steps, then the routing tables while they stream in, then the rest: issued at once, the
    # loads back-pressure the CTA for several us and the tables would come late.
    tl.static_assert(EARLY_STEPS % 2 == 0 and 0 < EARLY_STEPS <= K // 256,
                     "EARLY_STEPS must be an even number of K-steps in (0, K / 256]")
    Bt, BS = _load_unit(wb, sb, ps, j0 < ne, b_off, bsp_off, K, 0, EARLY_STEPS)
    tlx.amd_sched_barrier(0)

    # Routing layout.
    ids = tlx.local_alloc((TAB * 1, ), tl.int32, 1)[0]
    n_act, n_long, n_hot, over = _routing(ids_v, ids, E, S_PAD, ORDER, COUNT, act, e_thr, ne)
    if EARLY_STEPS < K // 256:
        tlx.amd_sched_barrier(0)
        Bt2, BS2 = _load_unit(wb, sb, ps, j0 < ne, b_off, bsp_off, K, EARLY_STEPS, K // 256)
        Bt = Bt + Bt2
        BS = BS + BS2
    if (bad | over) != 0:
        # Every CTA of every rank sees the same ids: all skip their waits and stores, and raise code 2 at the end.
        failed = failed | 2
    U = (n_act + n_hot) * (NT1 + NT2)
    if j0 >= ne:
        # Fewer active experts than early slots: this CTA's first unit (if any) comes from the tables.
        st0, e0, nn0, _rb0 = _decode(pid, n_act, n_long, n_hot, ids, E, NT1, NT2, S_PAD, ORDER)
        wb, sb, ps = _unit_bases(st0, e0, nn0, W13, S13, W2, S2, K, I_R, C)
        Bt, BS = _load_unit(wb, sb, ps, pid < U, b_off, bsp_off, K)
    tlx.amd_sched_barrier(0)

    # 4. Units.
    a_data = tlx.local_alloc((16, K // 2), tl.uint8, 1, layout=_a_tile_layout(K))[0]
    a_sc = tlx.local_alloc((16, K // 128, 2, 2), tl.uint8, 1)[0]
    ebuf = tlx.local_alloc((16, 8), tl.int64, 1)[0]
    n_my = tl.where(pid < U, (U - pid + G - 1) // G, 0)
    for i in range(n_my):
        u = pid + i * G
        st, e, nn, rb = _decode(u, n_act, n_long, n_hot, ids, E, NT1, NT2, S_PAD, ORDER)
        count = _lds1(ids, S_PAD + 2 * E + e) - _lds1(ids, S_PAD + e)
        if st == 0:
            rows_ptr = XQ
        else:
            rows_ptr = mids_own
        # An expert with more than 16 slots: its 16-row blocks but the last reuse the unit's weights, held in
        # registers (one weight read per unit); the last block issues the next unit's weights as it consumes them.
        nb = (tl.minimum(count - rb, _ROW_CAP_C) + 15) // 16
        for mb in range(nb - 1):
            failed = _load_a(rows_ptr, ids, e, st, a_data, a_sc, tag, failed, ERR, ROWW, K, TOP_K, S_PAD, MAX_SPINS,
                             TIMEOUT, rb + mb * 16, count, E)
            acc_h, _, _ = _unit_mma(Bt, BS, a_data, a_sc, W13, S13, 0, False, b_off, bsp_off, K, False, A_AHEAD)
            _epilogue(st, acc_h, ids, e, nn, rb + mb * 16, MID_PTRS, YS, tag, half, rank, failed, ebuf, K, I_R, C, W,
                      ROWW, S_PAD, E, MIDS_FLYDSL)
            tlx.workgroup_barrier()
        lb = rb + (nb - 1) * 16
        wtag = tag
        if FAULT == 2:
            wtag = tag + ((u == (n_act + n_hot) * NT1) & (rank == 0)).to(tl.int32)
        failed = _load_a(rows_ptr, ids, e, st, a_data, a_sc, wtag, failed, ERR, ROWW, K, TOP_K, S_PAD, MAX_SPINS,
                         TIMEOUT, lb, count, E)
        nu = u + G
        stn, en, nnn, _rbn = _decode(nu, n_act, n_long, n_hot, ids, E, NT1, NT2, S_PAD, ORDER)
        nwb, nsb, nps = _unit_bases(stn, en, nnn, W13, S13, W2, S2, K, I_R, C)
        acc, NB, NBS = _unit_mma(Bt, BS, a_data, a_sc, nwb, nsb, nps, nu < U, b_off, bsp_off, K, True, A_AHEAD)
        fault_hit = 0
        if FAULT == 1:
            fault_hit = ((st == 0) & (nn == 0) & (u == 0) & (rank == 0)).to(tl.int32)
        # A CTA whose wait gave up stores no words (its consumers then give up too, instead of taking words built
        # from stale inputs).
        _epilogue(st, acc, ids, e, nn, lb, MID_PTRS, YS, tag, half, rank, fault_hit | failed, ebuf, K, I_R, C, W, ROWW,
                  S_PAD, E, MIDS_FLYDSL)
        Bt = NB
        BS = NBS
        tlx.workgroup_barrier()
    # 5. Finalize: token t on the t-th CTA after the last unit's CTA, row by row in the order and the layouts of
    # moe_finalize_sharded, so the result is bit-identical to it.
    t = (pid - U % G + G) % G
    if t < T:
        k = tl.arange(0, TOP_K_PAD)
        kmask = k < TOP_K
        # The norm weight and the routing weights first: loads return in order, so issued after the polls they
        # would return only after them.
        c = tlx.require_layout(tl.arange(0, C), row_layout(C))
        if HAS_NORM_W and ROWS2D:
            nw = (tl.load(NORM_W + rank * C + tl.arange(0, C)).to(tl.float32) + gain).to(tl.bfloat16).to(tl.float32)
        elif HAS_NORM_W:
            nw = (tl.load(NORM_W + rank * C + c).to(tl.float32) + gain).to(tl.bfloat16).to(tl.float32)
        else:
            nw = tl.zeros((C, ), tl.float32)
        sw = tl.load(WTS + t * TOP_K + k, mask=kmask, other=0.0)
        WH: tl.constexpr = W * _MAX_TOKENS_C * _WORD_TOPK_C
        whalf = par.to(tl.int64) * WH
        wpeers = tl.load(WORD_PTRS + tl.arange(0, W)).to(tl.pointer_type(tl.int64)) + whalf
        wown = tl.load(WORD_PTRS + rank).to(tl.pointer_type(tl.int64)) + whalf
        c2 = tl.arange(0, C // 2)
        yoff = (t * TOP_K + k)[:, None] * (C // 2) + c2[None, :]
        yw, failed = _respin(_peek(YS, yoff, kmask[:, None]), YS, yoff, kmask[:, None], tag, failed, ERR, MAX_SPINS,
                             TIMEOUT)
        # The token's slot rows go through LDS once; each pass reads them back a row at a time.
        yp = (yw >> 32).to(tl.int32)
        ybits = tl.reshape(tl.join((yp & 0xFFFF).to(tl.int16), ((yp >> 16) & 0xFFFF).to(tl.int16)), (TOP_K_PAD * C, ))
        if ROWS2D and HAS_NORM_W:
            # Stage the rows already multiplied by the norm weight (an elementwise BF16 rounding, so the same bits as
            # ``_fin_row``'s).
            yb2 = tl.reshape(ybits, (TOP_K_PAD, C)).to(tl.bfloat16, bitcast=True).to(tl.float32)
            ybits = tl.reshape((yb2 * nw[None, :]).to(tl.bfloat16).to(tl.int16, bitcast=True), (TOP_K_PAD * C, ))
        ybuf = tlx.local_alloc((TOP_K_PAD * C, ), tl.int16, 1)[0]
        tlx.local_store(ybuf, ybits)
        tlx.workgroup_barrier()
        if ROWS2D:
            # Every slot row's sum of squares in one reduction: each row keeps row_layout's element order, so the
            # sums equal the per-row ``_sum_sq``.
            L2: tl.constexpr = _rows_layout(TOP_K_PAD, C)
            bits2 = tlx.local_load(tlx.local_reshape(ybuf, [TOP_K_PAD, C]), layout=L2)
            x2 = bits2.to(tl.bfloat16, bitcast=True).to(tl.float32)
            p2 = tl.sum(sq(x2), axis=1)
            k2 = tl.arange(0, TOP_K_PAD)
            # Back to the plain layout of ``k`` (a slice of the linear layout cannot be broadcast below).
            partial = tl.zeros((TOP_K_PAD, ), tl.float32)
            for kk in tl.static_range(TOP_K):
                partial = tl.where(k == kk, tl.sum(tl.where(k2 == kk, p2, 0.0)), partial)
        else:
            partial = tl.zeros((TOP_K_PAD, ), tl.float32)
            for kk in tl.static_range(TOP_K):
                n = _fin_row(ybuf, kk, nw, HAS_NORM_W, C, row_layout(C))
                partial = tl.where(k == kk, _sum_sq(n, C, True), partial)
        word = _word(partial.to(tl.int32, bitcast=True), tag)
        slot_off = (rank * _MAX_TOKENS_C + t) * _WORD_TOPK_C + k
        tl.atomic_store(wpeers[:, None] + slot_off[None, :], tl.broadcast_to(word[None, :], (W, TOP_K_PAD)),
                        mask=kmask[None, :] & (failed == 0), sem="relaxed", scope="sys")
        soff = (tl.arange(0, W)[:, None] * _MAX_TOKENS_C + t) * _WORD_TOPK_C + k[None, :]
        words, failed = _respin(_peek(wown, soff, kmask[None, :]), wown, soff, kmask[None, :], tag, failed, ERR,
                                MAX_SPINS, TIMEOUT, True)
        total = tl.sum(
            tlx.require_layout((words >> 32).to(tl.int32).to(tl.float32, bitcast=True), word_layout(W, TOP_K_PAD),
                               pin=True), axis=0)
        scale = tl.rsqrt(total / (C * W) + eps)
        # The finalized row in ``_out_layout``: its stores are a few wide ones instead of 2-byte ones, so the wait
        # before the row's flag drains less.
        OL: tl.constexpr = _out_layout(C, OUT_VEC)
        co = tlx.require_layout(tl.arange(0, C), OL)
        acc_o = tlx.zeros((C, ), tl.float32, layout=OL)
        for kk in tl.static_range(TOP_K):
            n = _fin_row(ybuf, kk, nw, HAS_NORM_W and not ROWS2D, C, OL)
            acc_o = _weighted_add(acc_o, n, tl.sum(tl.where(k == kk, scale, 0.0)), tl.sum(tl.where(k == kk, sw, 0.0)),
                                  FP32_ACC)
        o = acc_o.to(tl.bfloat16)
        if TAIL:
            # The finalized row (plain BF16), then its flag once the row's stores completed; ``OUT`` after the flag,
            # so the wait does not include its stores.
            tl.store(XS.to(tl.pointer_type(tl.bfloat16)) + t.to(tl.int64) * C + co, o, mask=failed == 0)
            _stores_done(t)
            tl.debug_barrier()
            tl.store(XS + _MAX_TOKENS_C * C // 4 + t, _word(t * 0, tag), mask=failed == 0)
        if failed == 0:
            tl.store(OUT + t.to(tl.int64) * C + co, o)
    if TAIL:
        # 6. The FFN boundary: CTAs T .. T + HO / 64 - 1 after the last unit's CTA run the unpooler tiles and their
        # reduction; the finalize CTAs then run the boundary of their token.
        q = t - T
        if (q >= 0) & (q < HO // 64):
            # A slot row word of the last unit (the last unit set's last column tile, its first row).
            # (No unit at all only with every id invalid: then the call has failed and the probe is skipped.)
            _st_l, e_last, _nn_l, rb_last = _decode(tl.maximum(U - 1, 0), n_act, n_long, n_hot, ids, E, NT1, NT2, S_PAD,
                                                    ORDER)
            y_last = _lds1(ids, _lds1(ids, S_PAD + e_last) + rb_last) * (C // 2) + (NT2 - 1) * 32 + 31
            y_last = tl.where(U > 0, tl.minimum(tl.maximum(y_last, 0), _MAX_SLOTS_C * (C // 2) - 1), 0)
            failed = _tail_unpool(q, XS, UNP_W, RS_PTRS, YS, y_last, T, rank, tag, par, failed, ERR, C, HO, W, M_PAD,
                                  MAX_SPINS, TIMEOUT)
        ur = q - HO // 64
        if (ur >= 0) & (ur < (HO // 64 // W) * (M_PAD // 16)):
            failed = _tail_reduce(ur, RS_PTRS, BR_PTRS, T, rank, par, failed, ERR, HO, W, M_PAD, MAX_SPINS, TIMEOUT)
        if t < T:
            failed = _tail_boundary(t, BR_PTRS, BSTREAM, BOUT, BNEW, POST_W, PRE_W, ALPHA, BETA, post_eps, pre_eps,
                                    rank, par, failed, ERR, HO, POST_INPUT_SCALE, HAS_POST_WEIGHT, HAS_PRE_WEIGHT, GATE,
                                    GATE_PER_CHANNEL, PRE_NORM_BF16, MAX_SPINS, TIMEOUT)
    # Every counter of the workspace (the slots of a larger grid too) advances, so calls with different grids can
    # follow each other.
    for j in tl.static_range(EPOCH_COPIES):
        tl.store(EPOCH + pid + j * G, tag, mask=pid + j * G < EPOCHS)
    if failed != 0:
        # Code 2 (invalid routing) over 1 (a wait gave up). The only trap of the kernel is here, at its end.
        _fail(ERR_PTRS, 1 + ((failed >> 1) & 1), W, TRAP)


# ---- The same work as separate launches, on the existing ops' formats (the comparison chain) ----


@triton.jit
def _chain_rows(SIDS, NV, pid_m, h: tl.constexpr, T, TOP_K: tl.constexpr):
    """Rows 16 h .. of sorted block pid_m: (token, slot, valid)."""
    r = pid_m * 32 + h * 16 + tl.arange(0, 16)
    sid = tl.load(SIDS + r, mask=r < tl.load(NV), other=T)
    tok = sid & 0xFFFFFF
    valid = tok < T
    return tl.where(valid, tok, 0), tl.where(valid, tok * TOP_K + (sid >> 24), 0), valid


@triton.jit
def _stage1_kernel(XQ, XS, SIDS, SEIDS, NV, W13, S13, MIDS, MS, T, K: tl.constexpr, I_R: tl.constexpr,
                   TOP_K: tl.constexpr, MIDS_FLYDSL: tl.constexpr):
    """One stage-1 unit (sorted 32-row block, 32 gate + 32 up rows) from ``moe_mxfp4_sort_quant``'s outputs; mids
    [T * TOP_K, I_R / 2] and their scales [rows, I_R / 32] in slot order."""
    pid_m = tl.program_id(0)
    nn = tl.program_id(1)
    if pid_m * 32 >= tl.load(NV):
        return
    e = tl.load(SEIDS + pid_m)
    b_off, bsp_off = _b_offsets(K)
    wb, sb, ps = _unit_bases(0, e, nn, W13, S13, W13, S13, K, I_R, 64)
    Bt, BS = _load_unit(wb, sb, ps, True, b_off, bsp_off, K)
    a_data = tlx.local_alloc((16, K // 2), tl.uint8, 1, layout=_a_tile_layout(K))[0]
    a_sc = tlx.local_alloc((16, K // 128, 2, 2), tl.uint8, 1)[0]
    for h in tl.static_range(2):
        tok, slot, valid = _chain_rows(SIDS, NV, pid_m, h, T, TOP_K)
        if tl.max(valid.to(tl.int32), 0) > 0:
            cb = tl.arange(0, K // 2)
            tlx.local_store(
                a_data, tl.load(XQ + tok.to(tl.int64)[:, None] * (K // 2) + cb[None, :], mask=valid[:, None], other=0))
            # sort_quant's scale tiles: byte (row r, group g) of [M/32, N/8, 4, 16] uint32 words.
            r = (pid_m * 32 + h * 16 + tl.arange(0, 16))[:, None]
            g = _pos_group(tl.arange(0, K // 32))[None, :]
            word = (r // 32) * ((K // 256) * 64) + (g // 8) * 64 + (g % 4) * 16 + (r % 16)
            sc = tl.load(XS + word * 4 + (r // 16) % 2 + 2 * ((g // 4) % 2), mask=valid[:, None], other=0)
            tlx.local_store(a_sc, tl.reshape(sc, (16, K // 128, 2, 2)))
            tlx.workgroup_barrier()
            acc, _, _ = _unit_mma(Bt, BS, a_data, a_sc, wb, sb, ps, False, b_off, bsp_off, K, False)
            q, qs = _swiglu_mxfp4(acc, MIDS_FLYDSL)
            j = tl.arange(0, 16)
            tl.store(MIDS + slot.to(tl.int64)[:, None] * (I_R // 2) + nn * 16 + j[None, :], q, mask=valid[:, None])
            tl.store(MS + slot.to(tl.int64) * (I_R // 32) + nn, tl.reshape(qs, (16, )), mask=valid)
            tlx.workgroup_barrier()


@triton.jit
def _stage2_kernel(A, AS, SIDS, SEIDS, NV, W2, S2, Y, T, K: tl.constexpr, C: tl.constexpr, W: tl.constexpr,
                   TOP_K: tl.constexpr):
    """One stage-2 unit (sorted 32-row block, 64 output columns) from ``moe_mxfp4_mids_all_gather``'s views: mids
    [T * TOP_K, K / 2], scales in 32-row blocks of [W][32][K / (32 W)]; BF16 slot rows Y [T * TOP_K, C]."""
    pid_m = tl.program_id(0)
    nn = tl.program_id(1)
    if pid_m * 32 >= tl.load(NV):
        return
    e = tl.load(SEIDS + pid_m)
    b_off, bsp_off = _b_offsets(K)
    wb, sb, ps = _unit_bases(1, e, nn, W2, S2, W2, S2, K, 64, C)
    Bt, BS = _load_unit(wb, sb, ps, True, b_off, bsp_off, K)
    a_data = tlx.local_alloc((16, K // 2), tl.uint8, 1, layout=_a_tile_layout(K))[0]
    a_sc = tlx.local_alloc((16, K // 128, 2, 2), tl.uint8, 1)[0]
    SR: tl.constexpr = K // 32 // W
    for h in tl.static_range(2):
        tok, slot, valid = _chain_rows(SIDS, NV, pid_m, h, T, TOP_K)
        if tl.max(valid.to(tl.int32), 0) > 0:
            s64 = slot.to(tl.int64)[:, None]
            cb = tl.arange(0, K // 2)
            tlx.local_store(a_data, tl.load(A + s64 * (K // 2) + cb[None, :], mask=valid[:, None], other=0))
            g = _pos_group(tl.arange(0, K // 32))[None, :]
            off = (s64 // 32) * (W * 32 * SR) + (g // SR) * (32 * SR) + (s64 % 32) * SR + g % SR
            tlx.local_store(a_sc, tl.reshape(tl.load(AS + off, mask=valid[:, None], other=0), (16, K // 128, 2, 2)))
            tlx.workgroup_barrier()
            acc, _, _ = _unit_mma(Bt, BS, a_data, a_sc, wb, sb, ps, False, b_off, bsp_off, K, False)
            cc = tl.arange(0, 64)
            tl.store(Y + s64 * C + nn * 64 + cc[None, :], acc.to(tl.bfloat16), mask=valid[:, None])
            tlx.workgroup_barrier()


def prepare_tp_w13(w13: torch.Tensor, w13_scale: torch.Tensor):
    """This rank's natural stage-1 slice (uint8 [E, 2 I_R, K/2], gate rows then up rows, and E8M0 [E, 2 I_R, K/32])
    -> the kernel layout: 64-row units of 32 gate + 32 up rows, pre-shuffled, packed scales [E, K/512, 2 I_R, 16]."""
    E, two_ir, kp = w13.shape
    ir = two_ir // 2
    if ir % 32 or (2 * kp) % 512:
        raise InvalidInput("prepare_tp_w13 expects I_R a multiple of 32 and K a multiple of 512")

    def units(t):
        g, u = t[:, :ir], t[:, ir:]
        return torch.stack([g.reshape(E, ir // 32, 32, -1), u.reshape(E, ir // 32, 32, -1)], 2).reshape(E, two_ir, -1)

    return _shuffle_weights(units(w13).contiguous()), _pack_scales(units(w13_scale).contiguous())


def prepare_tp_w2(w2: torch.Tensor, w2_scale: torch.Tensor):
    """This rank's natural stage-2 slice (uint8 [E, C, I/2], E8M0 [E, C, I/32]) -> pre-shuffled, packed scales."""
    if w2.shape[1] % 64:
        raise InvalidInput("prepare_tp_w2 expects C a multiple of 64")
    return _shuffle_weights(w2.contiguous()), _pack_scales(w2_scale.contiguous())


class TpExpertsWorkspace(HipIpcWorkspace):
    """Buffers of ``tpmoe_mxfp4`` for one process group: uncached local rows (the quantized input and the
    slot rows), uncached peer-mapped receive buffers (the mids and the sums of squares, two halves each), the per-CTA
    call counters, an uncached peer-mapped error word (``err``, int32: 1 after a wait gave up, 2 after routing ids
    that the units cannot cover; set on every rank). Calls must not overlap. Setup is
    collective."""

    def __init__(self, K: int = 4096, C: int = 512, group=None, boundary_cols: int = 0):
        import torch.distributed as dist

        if boundary_cols not in (0, ) + BOUNDARY_COLS:
            raise InvalidInput(f"TpExpertsWorkspace: boundary_cols must be one of {BOUNDARY_COLS} (or 0)")
        self.group = group or dist.group.WORLD
        self.world = dist.get_world_size(self.group)
        self.rank = dist.get_rank(self.group)
        self.K, self.C = K, C
        self.row_words = K // 8 + K // 32
        super().__init__(torch.device("cuda", torch.cuda.current_device()), self.rank)
        self._sizes = []
        try:
            self._setup(C, boundary_cols)
        except BaseException:
            self._free()
            raise

    def _setup(self, C, boundary_cols):
        # Every rank learns whether every other rank's allocations and mappings succeeded: a rank that raised alone
        # would leave the others waiting in the next collective.
        local = error = None
        try:
            grid_max = 4 * torch.cuda.get_device_properties(self.device).multi_processor_count
            xq = self._alloc(MAX_TOKENS * self.row_words * 8)
            ys = self._alloc(MAX_SLOTS * (C // 2) * 8)
            mids = self._alloc(2 * MAX_SLOTS * self.row_words * 8)
            words = self._alloc(2 * self.world * MAX_TOKENS * _WORD_TOPK * 8)
            errs = self._alloc(256)
            self.xq = comm._device_bytes(xq, MAX_TOKENS * self.row_words * 8, self.device).view(torch.int64)
            self.ys = comm._device_bytes(ys, MAX_SLOTS * (C // 2) * 8, self.device).view(torch.int64)
            self.epoch = torch.zeros(grid_max, dtype=torch.int32, device=self.device)
            self.err = comm._device_bytes(errs, 4, self.device).view(torch.int32)
            _check(self._hip.hipDeviceSynchronize(), "hipDeviceSynchronize")
            # The FFN-boundary tail (``boundary=``): finalized rows (local), the unpooler partials each tile owner
            # receives, and the reduced rows every rank receives; the peer buffers in two halves.
            self.boundary_cols = boundary_cols
            peer = [mids, words, errs]
            if boundary_cols:
                xs = self._alloc(MAX_TOKENS * (C // 2) * 8)
                self.xs = comm._device_bytes(xs, MAX_TOKENS * (C // 2) * 8, self.device).view(torch.int64)
                # Receive buffers of BF16 pairs, two halves each, filled with the sentinel: the unpooler partials of
                # the tiles this rank owns, and the reduced rows.
                rs_bytes = 2 * (boundary_cols // 64) * MAX_TOKENS * 32 * 4
                br_bytes = 2 * MAX_TOKENS * (boundary_cols // 2) * 4
                rs, br = self._alloc(rs_bytes), self._alloc(br_bytes)
                self._sentinel = [(rs, rs_bytes), (br, br_bytes)]
                peer += [rs, br]
            self._fill_sentinel()
            local = tuple(self._ipc_handle(p) for p in peer)
        except Exception as exc:
            error = exc
        handles = self._agree(local, error)
        try:
            self.mid_ptrs = self._open_peers(mids, [h[0] for h in handles])
            self.word_ptrs = self._open_peers(words, [h[1] for h in handles])
            self.err_ptrs = self._open_peers(errs, [h[2] for h in handles])
            if boundary_cols:
                self.rs_ptrs = self._open_peers(peer[3], [h[3] for h in handles])
                self.br_ptrs = self._open_peers(peer[4], [h[4] for h in handles])
            torch.cuda.synchronize(self.device)
        except Exception as exc:
            error = exc
        self._agree(True, error)

    def _agree(self, value, error):
        """Every rank's ``value``, or an error on every rank when any rank failed."""
        import torch.distributed as dist

        gathered = [None] * self.world
        dist.all_gather_object(gathered, None if error is not None else value, group=self.group)
        failed = [rank for rank, item in enumerate(gathered) if item is None]
        if failed:
            if error is not None:
                raise error
            raise RuntimeError(f"tpmoe_mxfp4_workspace: setup failed on rank(s) {failed}")
        return gathered

    def _fill_sentinel(self):
        for ptr, nbytes in getattr(self, "_sentinel", []):
            _check(self._hip.hipMemset(ctypes.c_void_p(ptr), 0xFF, ctypes.c_size_t(nbytes)), "hipMemset")

    def _alloc(self, nbytes):
        ptr = self._uncached_alloc(nbytes)
        self._sizes.append((ptr, nbytes))
        return ptr

    @property
    def closed(self):
        return self._closed

    def reset(self):
        """After a timeout (``err`` set): clear every buffer, counter and the error word and refill the sentinels on
        every rank. Collective: every rank's calls have finished (and a late peer's stores landed) before any rank
        clears."""
        import torch.distributed as dist

        if self.closed:
            raise ValueError("workspace is closed")
        torch.cuda.synchronize(self.device)
        dist.barrier(self.group)
        for ptr, nbytes in self._sizes:
            _check(self._hip.hipMemset(ctypes.c_void_p(ptr), 0, ctypes.c_size_t(nbytes)), "hipMemset")
        self._fill_sentinel()
        self.epoch.zero_()
        self.err.zero_()
        torch.cuda.synchronize(self.device)
        dist.barrier(self.group)

    def close(self):
        """Release the buffers (collective; a second call does nothing)."""
        import torch.distributed as dist

        if self.closed:
            return
        torch.cuda.synchronize(self.device)
        dist.barrier(self.group)
        self._free()

    def _free(self):
        super()._free()
        self._sizes = []


_LDS_PER_CU = 160 * 1024
_VGPRS_PER_SIMD_LANE = 512
_VGPR_GRANULE = 8
_WAVES_PER_SIMD = 8
_SIMDS_PER_CU = 4


def wave_vgprs(compiled):
    """VGPRs one wave of ``compiled`` allocates. Architectural and accumulation registers (AGPRs) share one file of 512
    per lane, the AGPRs after the 4-aligned ``accum_offset``, allocated in granules of 8. Takes the largest count the
    code object reports, so it errs on the side of fewer resident waves. Raises when the code object does not report
    ``.amdhsa_next_free_vgpr``: ``n_regs`` alone leaves out the AGPRs and would admit too many CTAs."""
    asm = compiled.asm.get("amdgcn", "") if hasattr(compiled, "asm") else ""

    def field(name):
        m = re.search(rf"\.{name}:?\s+(\d+)", asm)
        return int(m.group(1)) if m else 0

    if not re.search(r"\.amdhsa_next_free_vgpr\s+\d+", asm):
        raise RuntimeError("tpmoe_mxfp4: the code object reports no .amdhsa_next_free_vgpr, so the co-resident CTAs "
                           "cannot be bounded")
    total = max(compiled.n_regs, field("vgpr_count"), field("amdhsa_next_free_vgpr"),
                field("amdhsa_accum_offset") + field("agpr_count"))
    return triton.cdiv(max(total, 1), _VGPR_GRANULE) * _VGPR_GRANULE


def resident_ctas(compiled, num_warps, num_cus):
    """CTAs the device keeps resident at once for a compiled kernel: per CU, the LDS bound and the VGPR bound (one SIMD
    runs ``512 // wave_vgprs`` waves, at most 8; a CTA's waves spread over the 4 SIMDs)."""
    lds = compiled.metadata.shared
    by_lds = _LDS_PER_CU // lds if lds else 1 << 20
    by_vgpr = min(_VGPRS_PER_SIMD_LANE // wave_vgprs(compiled), _WAVES_PER_SIMD) * _SIMDS_PER_CU // num_warps
    return min(by_lds, by_vgpr) * num_cus


_checked = {}
_barriered = set()


def _tensor(t):
    return isinstance(t, torch.Tensor)


def _validate(x, topk_ids, topk_weights, w13, w13_scale, w2, w2_scale, workspace, norm_weight, out, max_spins, grid,
              ctas_per_cu, mids_quant, accumulate, timeout_s, gain):
    """The launch's preconditions, as InvalidInput (they hold under ``python -O`` too)."""
    name = "tpmoe_mxfp4"
    if getattr(workspace, "closed", True) or not hasattr(workspace, "mid_ptrs"):
        raise InvalidInput(f"{name} expects an open TpExpertsWorkspace")
    tensors = (x, topk_ids, topk_weights, w13, w13_scale, w2, w2_scale)
    if not all(_tensor(t) for t in tensors) or not all(t.is_contiguous() for t in tensors):
        raise InvalidInput(f"{name} expects contiguous tensors")
    if len({t.device for t in tensors}) != 1 or x.device != workspace.device:
        raise InvalidInput(f"{name} expects every tensor on the workspace's GPU")
    if x.ndim != 2 or x.dtype != torch.bfloat16 or not 1 <= x.shape[0] <= MAX_TOKENS:
        raise InvalidInput(f"{name} expects BF16 x (T, H) with 1 <= T <= {MAX_TOKENS}")
    T, H = x.shape
    if (topk_ids.ndim != 2 or topk_ids.shape[0] != T or topk_ids.dtype != torch.int32
            or not 1 <= topk_ids.shape[1] <= MAX_TOPK or topk_weights.shape != topk_ids.shape
            or topk_weights.dtype != torch.float32):
        raise InvalidInput(f"{name} expects int32 topk_ids and fp32 topk_weights (T, topk), topk <= {MAX_TOPK}")
    W = workspace.world
    C = workspace.C
    if w13.ndim != 3 or not tpmoe_mxfp4_accepts(T, H, topk_ids.shape[1], w13.shape[0], W):
        raise InvalidInput(f"{name} covers H = 4096, world 2, 4 or 8, top 1-8 of 32-256 experts (a power of two) and "
                           f"1-64 tokens; got T = {T}, H = {H}, top {topk_ids.shape[1]} of {w13.shape[0]}, world {W}")
    if (w13.ndim != 3 or w13.dtype != torch.uint8 or H != workspace.K or C * W != H or w13.shape[0] % 32
            or w13.shape[1:] != (2 * H // W, H // 2) or w2.dtype != torch.uint8 or w2.shape != (w13.shape[0], C, H // 2)
            or w13_scale.shape != (w13.shape[0], H // 512, 2 * H // W, 16) or w13_scale.dtype != torch.uint8
            or w2_scale.shape != (w13.shape[0], H // 512, C, 16) or w2_scale.dtype != torch.uint8 or C > 4096):
        raise InvalidInput(f"{name} expects weights from prepare_tp_w13 / prepare_tp_w2 for H = {workspace.K} over "
                           f"{W} ranks, with a multiple of 32 experts")
    if norm_weight is not None and (not _tensor(norm_weight) or norm_weight.shape != (H, )
                                    or norm_weight.dtype not in (torch.bfloat16, torch.float32)
                                    or not norm_weight.is_contiguous() or norm_weight.device != x.device):
        raise InvalidInput(f"{name} expects a contiguous BF16 or FP32 norm_weight of shape ({H},)")
    if norm_weight is None and gain != 0.0:
        raise InvalidInput(f"{name}: gain needs norm_weight")
    if out is not None and (not _tensor(out) or out.shape != (T, C) or out.dtype != torch.bfloat16
                            or not out.is_contiguous() or out.device != x.device):
        raise InvalidInput(f"{name} expects a contiguous BF16 out of shape ({T}, {C})")
    if mids_quant not in MIDS_QUANT or accumulate not in ACCUMULATE:
        raise InvalidInput(f"{name} expects mids_quant in {MIDS_QUANT} and accumulate in {ACCUMULATE}")
    if not 1 <= max_spins < 1 << 31 or (timeout_s is not None and not 0 < timeout_s < math.inf):
        raise InvalidInput(f"{name} expects 1 <= max_spins < 2^31 and a positive finite timeout_s or None")
    # One CTA finalizes each token: a smaller grid would leave rows unwritten.
    if (grid is not None and not T <= grid <= workspace.epoch.numel()) or ctas_per_cu not in (None, 1, 2):
        raise InvalidInput(f"{name} expects T <= grid <= {workspace.epoch.numel()} and ctas_per_cu 1 or 2")
    if any(t is not None and t.data_ptr() % 16 for t in tensors + (norm_weight, out)):
        raise InvalidInput(f"{name} expects 16-byte aligned tensors")
    if torch.is_grad_enabled() and any(getattr(t, "requires_grad", False) for t in (x, topk_weights, norm_weight, out)):
        raise UnsupportedBackward(f"{name} does not support backward")


class TpBoundary(NamedTuple):
    """The FFN boundary after the block (``tpmoe_mxfp4(boundary=...)``): this rank's K slice of the
    unpooler (BF16 [HO, C], the columns of its finalized slice), then ``norm_residual_norm`` on the all-reduced unpooler
    rows with these operands (as ``norm_residual_norm``: per-channel or scalar gate, optional weights)."""
    unpool_weight: torch.Tensor
    stream: torch.Tensor
    post_weight: torch.Tensor | None
    pre_weight: torch.Tensor | None
    alpha: torch.Tensor | None
    beta: torch.Tensor | None
    post_eps: float
    pre_eps: float
    post_norm_input_scale: bool = True
    pre_norm_bf16: bool = False
    out: torch.Tensor | None = None
    new_stream: torch.Tensor | None = None


def _validate_boundary(bnd, T, C, workspace, G, device):
    """The preconditions of ``boundary=``, as InvalidInput / UnsupportedBackward."""
    name = "tpmoe_mxfp4(boundary=)"
    if not isinstance(bnd, TpBoundary) or not _tensor(bnd.unpool_weight) or not _tensor(bnd.stream):
        raise InvalidInput(f"{name} expects a TpBoundary")
    HO = bnd.unpool_weight.shape[0] if bnd.unpool_weight.ndim == 2 else -1
    dev = device
    # An unpooler tile holds 64 columns x C of weights in registers: C = 512 (TP8 of a 4096 expert dimension). The
    # boundary row's layouts take HO = 8192, the width the tests cover bitwise.
    if C != 512 or HO not in BOUNDARY_COLS or HO != workspace.boundary_cols:
        raise InvalidInput(
            f"{name} needs C == 512, HO in {BOUNDARY_COLS} and a workspace made with boundary_cols == HO")
    if (bnd.unpool_weight.shape != (HO, C) or bnd.unpool_weight.dtype != torch.bfloat16 or bnd.stream.shape != (T, HO)
            or bnd.stream.dtype != torch.float32):
        raise InvalidInput(f"{name} expects a BF16 unpool_weight ({HO}, {C}) and an FP32 stream ({T}, {HO})")
    for t, shape, dtypes in ((bnd.post_weight, (HO, ), (torch.bfloat16, )), (bnd.pre_weight, (HO, ),
                                                                             (torch.bfloat16, )),
                             (bnd.out, (T, HO), (torch.bfloat16, )), (bnd.new_stream, (T, HO), (torch.float32, ))):
        if t is not None and (not _tensor(t) or t.shape != shape or t.dtype not in dtypes):
            raise InvalidInput(f"{name} expects BF16 weights ({HO},), a BF16 out and an FP32 new_stream ({T}, {HO})")
    gate = (bnd.alpha, bnd.beta)
    if (gate[0] is None) != (gate[1] is None) or (gate[0] is not None and not all(
            _tensor(g) and g.dtype == torch.float32 and g.shape in ((1, ), (HO, )) and g.shape == gate[0].shape
            for g in gate)):
        raise InvalidInput(f"{name} expects alpha and beta both None, or both FP32 of shape (1,) or ({HO},)")
    tensors = [
        t for t in (bnd.unpool_weight, bnd.stream, bnd.post_weight, bnd.pre_weight, bnd.alpha, bnd.beta, bnd.out,
                    bnd.new_stream) if t is not None
    ]
    if any(t.device != dev or not t.is_contiguous() or t.data_ptr() % 16 for t in tensors):
        raise InvalidInput(f"{name} expects contiguous, 16-byte aligned tensors on the device of x")
    # Roles after the last unit's CTA: T finalize (and boundary) CTAs, one per unpooler tile, one per reduction unit.
    if T + HO // 64 + HO // 64 // workspace.world * (max(16, triton.next_power_of_2(T)) // 16) > G:
        raise InvalidInput(f"{name}: {T} rows need more than the grid's {G} CTAs")
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        raise UnsupportedBackward(f"{name} does not support backward")


def tpmoe_mxfp4(x, topk_ids, topk_weights, w13, w13_scale, w2, w2_scale, workspace, norm_weight=None, eps=1e-6,
                gain=0.0, out=None, max_spins=None, fault=0, grid=None, ctas_per_cu=None, mids_quant="aiter",
                accumulate="bf16", a_ahead=None, boundary=None, unit_order=None, timeout_s=comm.TIMEOUT_S, trap=True):
    """One call of the block (see the module docstring); the arguments of the public ``tlx.ops`` op plus launch controls
    and the FFN ``boundary``. ``timeout_s`` (seconds, or None) bounds every wait, counted from its 64th poll, so calls
    that start more than ``timeout_s`` apart on two ranks (a host stall) also give up; ``max_spins`` bounds the polls of
    a wait (default: 2^22 with ``timeout_s=None``, else 2^30); with ``trap`` a wait that gives up traps (every process
    aborts), else the caller checks ``workspace.err`` and calls ``workspace.reset()``. Tensors start 16-byte aligned.
    ``fault`` is a test hook: 1 drops rank 0's first stage-1 store, 2 makes rank 0's first stage-2 unit wait for a tag
    no word carries while every input exists."""
    if max_spins is None:
        max_spins = comm.max_spins(timeout_s)
    _validate(x, topk_ids, topk_weights, w13, w13_scale, w2, w2_scale, workspace, norm_weight, out, max_spins, grid,
              ctas_per_cu, mids_quant, accumulate, timeout_s, gain)
    if unit_order not in UNIT_ORDER:
        raise InvalidInput(f"tpmoe_mxfp4 expects unit_order in {UNIT_ORDER}")
    T, H = x.shape
    topk = topk_ids.shape[1]
    E, two_ir, kp = w13.shape
    C = w2.shape[1]
    K = 2 * kp
    W = workspace.world
    if out is None:
        out = torch.empty((T, C), dtype=torch.bfloat16, device=x.device)
    num_cus = torch.cuda.get_device_properties(x.device).multi_processor_count
    if ctas_per_cu is None:
        ctas_per_cu = 1 if T <= CPC1_MAX_TOKENS else 2
    if a_ahead is None:
        a_ahead = A_AHEAD_CPC1 if ctas_per_cu == 1 else 0
    G = grid or ctas_per_cu * num_cus
    if boundary is not None:
        _validate_boundary(boundary, T, C, workspace, G, x.device)
    args = (x, topk_ids, topk_weights, w13, w13_scale, w2, w2_scale, norm_weight if norm_weight is not None else x, out,
            workspace.xq, workspace.ys, workspace.mid_ptrs, workspace.word_ptrs, workspace.epoch, workspace.err,
            workspace.err_ptrs, T, workspace.rank, float(eps), float(gain))
    meta = dict(E=E, K=K, I_R=two_ir // 2, C=C, TOP_K=topk, TOP_K_PAD=triton.next_power_of_2(topk), W=W,
                S_PAD=max(triton.next_power_of_2(T * topk), 64), HAS_NORM_W=norm_weight is not None,
                MAX_SPINS=max_spins, TIMEOUT=comm.timeout_ticks(timeout_s), TRAP=bool(trap), FAULT=int(fault),
                MIDS_FLYDSL=mids_quant == "flydsl", FP32_ACC=accumulate == "fp32", A_AHEAD=a_ahead, num_warps=4,
                num_stages=1, matrix_instr_nonkdim=16)
    # The finalized row's store layout (``_out_layout``); C >= 2048 keeps ``row_layout``.
    meta["OUT_VEC"] = OUT_VEC if C < 2048 else 0
    # An expert has more than 16 rows (more than one block per unit) only if T does.
    meta["ORDER"] = T > 16 or unit_order == "count"
    if unit_order == "count":
        if E & (E - 1):
            raise InvalidInput("tpmoe_mxfp4: unit_order='count' needs a power-of-two expert count")
        meta["COUNT"] = True
    meta["TAB"] = triton.next_power_of_2(meta["S_PAD"] + 6 * E)
    # CTA pid keeps counters pid, pid + G, ... current: every counter of the workspace, whatever the grid.
    meta["EPOCHS"] = workspace.epoch.numel()
    meta["EPOCH_COPIES"] = triton.cdiv(meta["EPOCHS"], G)
    # The slot rows' sums of squares in one reduction where a row is one wave's (C < 2048, see ``row_layout``).
    meta["ROWS2D"] = C < 2048
    # Two CTAs a CU (at most 256 VGPRs each): while one waits for its weights the other computes.
    meta["waves_per_eu"] = ctas_per_cu
    if boundary is not None:
        bnd = boundary
        HO = bnd.unpool_weight.shape[0]
        b_out = bnd.out if bnd.out is not None else torch.empty((T, HO), dtype=torch.bfloat16, device=x.device)
        b_new = bnd.new_stream if bnd.new_stream is not None else torch.empty(
            (T, HO), dtype=torch.float32, device=x.device)
        meta.update(XS=workspace.xs, RS_PTRS=workspace.rs_ptrs, BR_PTRS=workspace.br_ptrs, UNP_W=bnd.unpool_weight,
                    BSTREAM=bnd.stream, BOUT=b_out, BNEW=b_new,
                    POST_W=bnd.post_weight if bnd.post_weight is not None else bnd.unpool_weight,
                    PRE_W=bnd.pre_weight if bnd.pre_weight is not None else bnd.unpool_weight,
                    ALPHA=bnd.alpha if bnd.alpha is not None else bnd.stream,
                    BETA=bnd.beta if bnd.beta is not None else bnd.stream, post_eps=float(bnd.post_eps),
                    pre_eps=float(bnd.pre_eps))
        meta.update(TAIL=True, HO=HO, M_PAD=max(16, triton.next_power_of_2(T)),
                    POST_INPUT_SCALE=bnd.post_norm_input_scale, HAS_POST_WEIGHT=bnd.post_weight is not None,
                    HAS_PRE_WEIGHT=bnd.pre_weight is not None, GATE=bnd.alpha is not None,
                    GATE_PER_CHANNEL=bnd.alpha is not None and bnd.alpha.numel() == HO, PRE_NORM_BF16=bnd.pre_norm_bf16)
    ptrs = [a for a in list(args) + list(meta.values()) if _tensor(a)]
    key = (x.device, G, tuple(a.data_ptr() % 16 == 0 for a in ptrs),
           tuple(sorted((k, v) for k, v in meta.items() if not isinstance(v, (torch.Tensor, float)))))
    if key not in _checked:
        # Every CTA spins on others: a grid the device cannot hold at once would deadlock, so refuse it.
        ck = _tp_experts_kernel.warmup(*args, grid=(G, ), **meta)
        ck._init_handles()
        resident = resident_ctas(ck, 4, num_cus)
        if G > resident:
            raise InvalidInput(f"tpmoe_mxfp4: grid {G} exceeds the {resident} co-resident CTAs")
        _checked[key] = resident
    # A rank still compiling would keep the others in their bounded waits: start together (graph capture only records
    # the launch). The key holds only what is the same on every rank, and the group itself (not its id, which a later
    # group could reuse).
    bkey = (workspace.group, G, comm.meta_key(meta))
    if bkey not in _barriered:
        if not torch.cuda.is_current_stream_capturing():
            import torch.distributed as dist

            dist.barrier(workspace.group)
        _barriered.add(bkey)
    _tp_experts_kernel[(G, )](*args, **meta)
    if boundary is not None:
        return b_out, b_new
    return out


def stage1(x_fp4, sorted_scales, sorted_ids, sorted_expert_ids, num_valid, w13, w13_scale, T, topk, mids_quant="aiter"):
    """Chain stage 1 on ``moe_mxfp4_sort_quant``'s outputs -> (mids uint8 [T, topk, I_R / 2], scales uint8
    [rows, I_R / 32] in slot order, rows = T * topk rounded up to 32), quantized by the ``mids_quant`` rule."""
    assert mids_quant in MIDS_QUANT
    E, two_ir, kp = w13.shape
    ir = two_ir // 2
    rows = triton.cdiv(T * topk, 32) * 32
    mids = torch.empty((T, topk, ir // 2), dtype=torch.uint8, device=x_fp4.device)
    ms = torch.empty((rows, ir // 32), dtype=torch.uint8, device=x_fp4.device)
    blocks = min(sorted_expert_ids.numel(), T * topk)
    _stage1_kernel[(blocks, ir // 32)](x_fp4, sorted_scales, sorted_ids, sorted_expert_ids, num_valid, w13, w13_scale,
                                       mids, ms, T, K=2 * kp, I_R=ir, TOP_K=topk, MIDS_FLYDSL=mids_quant == "flydsl",
                                       num_warps=4, num_stages=1, matrix_instr_nonkdim=16)
    return mids, ms


def stage2(mids, mid_scales, sorted_ids, sorted_expert_ids, num_valid, w2, w2_scale, T, topk, world):
    """Chain stage 2 on ``moe_mxfp4_mids_all_gather``'s views -> BF16 slot rows [T * topk, C]."""
    E, C, kp = w2.shape
    y = torch.empty((T * topk, C), dtype=torch.bfloat16, device=mids.device)
    blocks = min(sorted_expert_ids.numel(), T * topk)
    _stage2_kernel[(blocks, C // 64)](mids, mid_scales, sorted_ids, sorted_expert_ids, num_valid, w2, w2_scale, y, T,
                                      K=2 * kp, C=C, W=world, TOP_K=topk, num_warps=4, num_stages=1,
                                      matrix_instr_nonkdim=16)
    return y
