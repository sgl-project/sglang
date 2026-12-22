"""The MXFP4 experts of one rank (MoE TP8: every expert's slices): slt, xq, ex1, exr, ex2.

* slt, 1 task: the slot table. The launch's picks (``TOP_K`` a row) become a union of distinct experts, one slot
  each, and a ``[pick, row]`` table of every row's pick of each slot's expert.
* xq, :func:`xq_tasks`: the pooled rows' RMS norm and MXFP4 quantization, a K quarter and a row group a task.
* ex1, ``EX1_TASKS``: w13 products of every slot, a lane (``LANES`` slots apart), a column block and a K quarter a
  task; FP32 partial sums to ``p1``.
* exr: the K sums of ``p1``, SiLU(gate) * up, and its MXFP4 quantization to ``h1``.
* ex2, ``EX2_TASKS``: w2 products of every slot from one gather of ``h1``; BF16 outputs to the owning rank's ``rr``.

Covers up to 16 rows and MXFP4 experts only. Up to 8 rows (``NP <= 64`` picks) the slot table is a ballot
(:func:`_ballot_slots`) and ex2 runs every slot from one gather; past 8 rows the slot table of 128 picks is built by
compares (:func:`_wide_slots`) and ex2 gathers a lane's slots in two batches (:func:`_ex2_tail_batch`); ex1 and exr
look the slots up in the union as up to 8 rows.

Layouts are pinned (``glayouts.G``): ``cvt(x, L)`` re-lays out ``x`` (``pin(tlx.release_layout(x), L)``) and
``ar(n, L)`` is an ``arange`` in ``L``. ``tl.inline_asm_elementwise`` needs one shape for all of its operands, so the
slot table's asm runs over the picks a lane each, its ``RP`` table registers as ``RP`` outputs (rejoined by
``where``) and the SGPR slot count as a per-element output; and polls of several shapes are one poll each.
"""

from __future__ import annotations

import triton
import triton.experimental.gluon.language as gl
import triton.language as tl
import triton.language.extra.tlx as tlx
from triton.experimental.gluon.language.amd.cdna4 import get_mfma_scale_layout

from .. import schedule
from .._tlx import asm_multi, in_layout_of, swizzled_linear, utlx, where_in_layout
from ..glayouts import G, local_load, pin

TOP_K = tl.constexpr(8)
EXPERTS = tl.constexpr(256)
LANES = tl.constexpr(8)
INTER = tl.constexpr(512)
W13_N = tl.constexpr(1024)
BLOCK_N = tl.constexpr(128)
M_DUP = tl.constexpr(16)
KSPLIT = tl.constexpr(4)
K_SLICE = tl.constexpr(1024)
NB1 = tl.constexpr(8)
NB2 = tl.constexpr(32)
EXR_LANE_TASKS = tl.constexpr(64)
H1_WORDS = tl.constexpr(72)
EX2_BLOCKS = tl.constexpr(1)
EX2_GATHER = tl.constexpr(8)
OWNED_OUT = tl.constexpr(512)
PRE_EPS = tl.constexpr(1e-5)
POOLED = tl.constexpr(4096)
SLT_PICKS = tl.constexpr(128)
XQ_QUARTER_WORDS = tl.constexpr(136)
EX1_TASKS = tl.constexpr(256)  # LANES * NB1 * KSPLIT
EXR_PARTS = tl.constexpr(4)
H1_BF16_WORDS = tl.constexpr(256)
EX2_TASKS = tl.constexpr(256)  # LANES * NB2 // EX2_BLOCKS
SLT_WORDS = tl.constexpr(128 + 128 * 16)
XQ_GROUPS = tl.constexpr(8)  # xq row groups: one row a group up to 8 rows
# An ex2 task issues its first EX2_AHEAD slots' weights before the gather, then each slot's that many slots ahead of
# its product. More would not fit the layer's VGPR budget: the weights in flight spill.
EX2_AHEAD = tl.constexpr(2)
WORLD = tl.constexpr(8)
PEERS = ("rr", )


# ---------------------------------------------------------------------------------------------------- host side
def regions():
    """The mailbox regions of the expert stages, per row."""
    k, nb1, ks, bn = int(TOP_K), int(NB1), int(KSPLIT), int(BLOCK_N)
    return (
        ("slt", int(SLT_WORDS) // 2),
        ("sltf", 1),
        ("xq", int(KSPLIT) * int(XQ_QUARTER_WORDS) // 2),
        ("xqf", int(KSPLIT) * int(XQ_GROUPS)),
        ("p1", k * nb1 * ks * bn),
        ("h1", k * max(int(H1_WORDS), int(H1_BF16_WORDS))),
        ("rr", int(WORLD) * k * int(OWNED_OUT) // 2),
    )


def xq_tasks(rows):
    """xq tasks of a launch of ``rows`` rows: a K quarter of a group of :func:`xq_rows` rows each."""
    rp = 1 << (rows - 1).bit_length()
    return int(KSPLIT) * (rp // max(1, rp // int(XQ_GROUPS)))


def stages(bases, rows, exr_parts, bf16_experts):
    """slt, xq, ex1, exr (``exr_parts`` tasks a lane and block) and ex2, placed by ``bases`` (MXFP4 experts
    only)."""
    from ..plan import Stage, placement
    if exr_parts not in (1, 2, int(EXR_PARTS)):
        raise ValueError(f"exr parts: 1, 2 or {int(EXR_PARTS)}, got {exr_parts}")
    if bf16_experts:
        raise NotImplementedError("the TLX layer covers the MXFP4 experts")
    slt, xq, ex1, exr, ex2 = placement(bases, ("slt", "xq", "ex1", "exr", "ex2"))
    head = (
        Stage("xq", xq_tasks(rows), xq, reads=("cg", ), writes=("xq", "xqf")),
        Stage("ex1", int(EX1_TASKS), ex1, reads=("slt", "sltf", "xq", "xqf", "route"), writes=("p1", )),
    )
    return ((Stage("slt", 1, slt, reads=("route", ), writes=("slt", "sltf")), ) + head + (
        Stage("exr", int(EXR_LANE_TASKS) * exr_parts, exr, reads=("route", "p1"), writes=("h1", )),
        Stage("ex2", int(EX2_TASKS), ex2, reads=("route", "h1"), writes=("rr", )),
    ))

NW = 8  # num_warps of every stage (the layer's)


@triton.constexpr_function
def _b(spt, tpw, wpc, order):
    return G(gl.BlockedLayout([int(v) for v in spt], [int(v) for v in tpw], [int(v) for v in wpc],
                              [int(v) for v in order]))


# The direct MXFP4 MFMA layouts: M_DUP rows, BLOCK_N columns, 8 warps along N.
_MFMA = gl.amd.AMDMFMALayout(version=4, instr_shape=[16, 16, 128], transposed=True, warps_per_cta=[1, NW])
_DOT_A = gl.DotOperandLayout(operand_index=0, parent=_MFMA, k_width=16)
_DOT_B = gl.DotOperandLayout(operand_index=1, parent=_MFMA, k_width=16)
L_MFMA = tl.constexpr(G(_MFMA))
L_DOT_A = tl.constexpr(G(_DOT_A))
L_DOT_B = tl.constexpr(G(_DOT_B))
L_A_SCALE = tl.constexpr(G(get_mfma_scale_layout(_DOT_A, [16, 4])))
L_B_SCALE = tl.constexpr(G(get_mfma_scale_layout(_DOT_B, [128, 4])))
L_MFMA_M = tl.constexpr(G(gl.SliceLayout(1, _MFMA)))
L_MFMA_N = tl.constexpr(G(gl.SliceLayout(0, _MFMA)))
L_DOT_B_K = tl.constexpr(G(gl.SliceLayout(1, _DOT_B)))
L_DOT_B_N = tl.constexpr(G(gl.SliceLayout(0, _DOT_B)))

_LANES_G = gl.BlockedLayout([1], [64], [NW], [0])
L_LANES = tl.constexpr(G(_LANES_G))
_CG = gl.BlockedLayout([1, 1, 1], [1, 1, 64], [1, 1, NW], [2, 1, 0])
L_CG = tl.constexpr(G(_CG))
L_CG_G = tl.constexpr(G(gl.SliceLayout(1, gl.SliceLayout(2, _CG))))
L_CG_Q = tl.constexpr(G(gl.SliceLayout(0, gl.SliceLayout(2, _CG))))
L_CG_J = tl.constexpr(G(gl.SliceLayout(0, gl.SliceLayout(1, _CG))))
L_CG_GJ = tl.constexpr(G(gl.SliceLayout(1, _CG)))
_PL = gl.BlockedLayout([1, 4, 2], [1, 1, 64], [NW, 1, 1], [2, 1, 0])  # exr [row, K quarter, column]
L_PL = tl.constexpr(G(_PL))
L_PL_R = tl.constexpr(G(gl.SliceLayout(1, gl.SliceLayout(2, _PL))))
L_PL_K = tl.constexpr(G(gl.SliceLayout(0, gl.SliceLayout(2, _PL))))
L_PL_N = tl.constexpr(G(gl.SliceLayout(0, gl.SliceLayout(1, _PL))))
L_PL_RN = tl.constexpr(G(gl.SliceLayout(1, _PL)))
L_XQ_SC = tl.constexpr(G(gl.BlockedLayout([1, 4], [8, 8], [NW, 1], [1, 0])))  # xq scales: a word's 4 bytes a thread
L_XQ_W = tl.constexpr(G(gl.BlockedLayout([1, 1], [1, 64], [NW, 1], [1, 0])))  # xq words: a word a thread
L_P1_PUT = tl.constexpr(G(gl.BlockedLayout([1, 1], [1, 64], [NW // 2, 2], [1, 0])))  # ex1 p1 put: a value a thread
# A pair (the split axis) in one thread.
L_PAIRS2 = tl.constexpr(G(gl.BlockedLayout([1, 2], [64, 1], [NW, 1], [1, 0])))
L_PAIRS3 = tl.constexpr(G(gl.BlockedLayout([1, 1, 2], [1, 64, 1], [NW, 1, 1], [2, 1, 0])))
L_PAIRS4 = tl.constexpr(G(gl.BlockedLayout([1, 1, 2, 2], [1, 64, 1, 1], [NW, 1, 1, 1], [3, 2, 1, 0])))
# ex1_prefetch: a B tile ``[64 packed K, 128 columns]`` copied global -> LDS, a thread's 16 K-contiguous bytes one
# 16-byte copy (the preshuffled weights keep 16 K bytes of a column contiguous), stored K-contiguous so that the dot_b
# read is one 16-byte LDS read (k_width 16). One 16-byte copy a lane covers the [64, 128] tile exactly with 8 warps
# (no lane copies a duplicate).
# The prefetch starts at EX1_PREFETCH_ROWS rows, past the layer's 8: up to 8 rows it does not pay for itself in the
# layer, so the layer never takes it.
EX1_PREFETCH_ROWS = tl.constexpr(16)
L_B_LD = tl.constexpr(G(gl.BlockedLayout([16, 1], [4, 16], [1, 8], [0, 1])))
# A function, not a module global: the JIT re-checks a global constexpr by equality, and uTLX's shared encodings
# have no __eq__ (a global would read as changed since the compile).
@triton.constexpr_function
def b_smem():
    """The ex1 prefetch buffer: ``vec = 16`` swizzled (no phases), as a shared-linear layout so that uTLX keeps it
    and its copies stay direct to LDS."""
    return swizzled_linear(16, 1, 1, [0, 1], [64, BLOCK_N])

# A slot's 16 row picks in LDS (ex2, past one row): a row a wave.
L_PICKS_ROW = tl.constexpr(G(gl.BlockedLayout([1, 1], [1, 64], [NW, 1], [1, 0])))


@triton.constexpr_function
def _table_layout(RP):
    """``[pick, row]`` of the slot table: a pick's row picks in its lane's registers."""
    return _b([1, int(RP)], [64, 1], [NW, 1], [1, 0])


@triton.constexpr_function
def _sl(dim, L):
    return G(gl.SliceLayout(int(dim), L.g))


@triton.constexpr_function
def _words_layout(cols):
    lanes = min(64, int(cols))
    return _b([1, 1], [64 // lanes, lanes], [NW, 1], [1, 0])


@triton.constexpr_function
def _downcast_layout(block_m, block_n):
    """The layout the FP4 downcast takes: up to 16 consecutive values a thread."""
    block_m, block_n = int(block_m), int(block_n)
    per_thread = min(16, block_n)
    lanes_n = max(1, min(8, block_n // per_thread))
    lanes_m = 64 // lanes_n
    warps_m = max(1, min(NW, block_m // lanes_m))
    return _b([1, per_thread], [lanes_m, lanes_n], [warps_m, NW // warps_m], [1, 0])


@triton.constexpr_function
def _half_layout(block_m, block_n):
    """The downcast's result layout: the downcast layout with half the values a thread (two a byte)."""
    L = _downcast_layout(block_m, block_n).g
    return _b([1, L.size_per_thread[1] // 2], L.threads_per_warp, L.warps_per_cta, L.order)


@triton.constexpr_function
def _l3(RP):
    return _b([1, 1, int(RP)], [1, 64, 1], [NW, 1, 1], [2, 1, 0])


@triton.constexpr_function
def _next_pow2(n):
    n = int(n)  # not triton.next_power_of_2: SGLang replaces it with a plain function (see _tlx.next_pow2)
    return 1 << (n - 1).bit_length() if n > 0 else 0


@triton.constexpr_function
def _cmin(a, b):
    return min(int(a), int(b))


@triton.constexpr_function
def _ex2_ahead(S):
    """ex2's slots of weights in flight ahead of the products: max(2, min(S, EX2_AHEAD)), 1 at S = 1."""
    S = int(S)
    return max(2, min(S, int(EX2_AHEAD))) if S > 1 else 1


@triton.constexpr_function
def xq_rows(rows):
    """Rows of an xq row group in a launch of ``rows`` rows."""
    rp = 1 << (int(rows) - 1).bit_length()
    return max(1, rp // int(XQ_GROUPS))


@triton.jit
def cvt(x, L: tl.constexpr):
    """``x`` re-laid out to ``L``."""
    return pin(tlx.release_layout(x), L)


@triton.jit
def ar(N: tl.constexpr, L: tl.constexpr):
    """``arange(0, N)`` in layout ``L``."""
    return pin(tl.arange(0, N), L)


# ---------------------------------------------------------------------------------------------------- slot table
@triton.constexpr_function
def _slots_asm_text(RP):
    """The slot table's asm, in the operand numbering of ``inline_asm_elementwise(pack=1)``: owner, slot, count
    (SGPR), table (RP), lane, row, seen, hit, t, sq (SGPR); input ident.

    Lane ``p`` holds pick ``p``'s expert id. It owns a slot unless an earlier row picked the same expert; ``slot`` is
    its index among the owners (a prefix count of the owners' ballot), ``count`` the number of slots, and ``table[r]``
    the pick in row ``r`` of the lane's expert (-1: none)."""
    RP = int(RP)
    owner, slot, count = "$0", "$1", "$2"
    table = [f"${3 + r}" for r in range(RP)]
    lane, row, seen, hit, t = (f"${3 + RP + i}" for i in range(5))
    sq = f"${8 + RP}"
    ident = f"${9 + RP}"
    NP = RP * 8
    a = [
        # Five independent VALUs precede the first input lane read.
        f"v_mbcnt_lo_u32_b32 {lane}, -1, 0",
        f"v_mbcnt_hi_u32_b32 {lane}, -1, {lane}",
        f"v_and_b32 {lane}, {NP - 1}, {lane}",
        f"v_lshrrev_b32 {row}, 3, {lane}",
        f"v_mov_b32 {seen}, 0",
    ]
    # A VALU reads an SGPR that a VALU (v_readlane) wrote only 2 wait states later: pick q + 1's id is read right
    # after pick q's compare, and its two v_cndmask pass before the next compare.
    a += [f"v_readlane_b32 {sq}, {ident}, 0"]
    a += [f"v_mov_b32 {x}, -1" for x in table]
    for r in range(RP):
        a += [f"v_mov_b32 {hit}, 0"]
        for k in range(8):
            q = r * 8 + k
            a += [f"v_cmp_eq_u32_e32 vcc, {sq}, {ident}"]
            if q + 1 < NP:
                a += [f"v_readlane_b32 {sq}, {ident}, {q + 1}"]
            a += [
                f"v_cndmask_b32_e64 {table[r]}, {table[r]}, {k}, vcc",
                f"v_cndmask_b32_e64 {hit}, {hit}, 1, vcc",
            ]
        a += [
            f"v_cmp_lt_u32_e32 vcc, {r}, {row}",
            f"v_or_b32 {t}, {seen}, {hit}",
            f"v_cndmask_b32_e32 {seen}, {seen}, {t}, vcc",
        ]
    a += [f"v_sub_u32 {owner}, 1, {seen}", f"v_cmp_ne_u32_e32 vcc, 0, {owner}"]
    if NP == 64:
        a += [
            # CDNA4 ISA Table 11: VALU VCC -> mbcnt constant; s_bcnt fills state 2.
            "s_nop 0",
            f"s_bcnt1_i32_b64 {count}, vcc",
            f"v_mbcnt_lo_u32_b32 {slot}, vcc_lo, 0",
            f"v_mbcnt_hi_u32_b32 {slot}, vcc_hi, {slot}",
        ]
    else:
        a += [
            # VALU -> SALU is interlocked; later VALUs read SALU-written VCC.
            f"s_and_b32 vcc_lo, vcc_lo, {(1 << NP) - 1:#x}",
            f"s_bcnt1_i32_b32 {count}, vcc_lo",
            f"v_bfm_b32 {t}, {lane}, 0",
            f"v_and_b32 {t}, vcc_lo, {t}",
            f"v_bcnt_u32_b32 {slot}, {t}, 0",
        ]
    return "\n".join(a)


@triton.constexpr_function
def _slots_constraints(RP):
    return ",".join(["=&v", "=&v", "=&s"] + ["=&v"] * int(RP) + ["=&v"] * 5 + ["=&s"] + ["v"]) + ",~{vcc},~{scc}"


@triton.constexpr_function
def _slots_dtypes(RP):
    return (tl.int32, ) * (9 + int(RP))


@triton.jit
def _ballot_slots(ids, RP: tl.constexpr):
    """The slot table of ``ids``, a pick a lane (up to 64 picks): ``(ids, owner, slot, count, table)``."""
    NP: tl.constexpr = ids.shape[0]
    ids = pin(ids, L_LANES)
    out = asm_multi(_slots_asm_text(RP), _slots_constraints(RP), [ids], dtype=_slots_dtypes(RP), is_pure=True,
                    pack=1)
    owner = pin(out[0], L_LANES)
    slot = pin(out[1], L_LANES)
    count = tl.max(pin(out[2], L_LANES), axis=0)
    TL: tl.constexpr = _table_layout(RP)
    col = ar(RP, _sl(0, TL))[None, :]
    table = pin(tl.full([NP, RP], -1, tl.int32), TL)
    for r in tl.static_range(RP):
        table = pin(tl.where(col == r, cvt(out[3 + r], _sl(1, TL))[:, None], table), TL)
    return ids, owner, slot, count, table


# [pick p, row r, pick k of row r] of the slot table past 64 picks (16 rows): the picks over 4 lanes and the 8 waves,
# the rows over 16 lanes, a row's 8 picks in a thread.
@triton.constexpr_function
def _wide_l3(RP):
    return _b([1, 1, 8], [64 // int(RP), int(RP), 1], [NW, 1, 1], [2, 1, 0])


# [pick p, pick q] for the slots' prefix count past 64 picks.
L_WIDE_PQ = tl.constexpr(G(gl.BlockedLayout([1, 8], [8, 8], [NW, 1], [1, 0])))


@triton.jit
def _wide_table_by_pick(ids, RP: tl.constexpr):
    """uTLX: ``table`` of :func:`_wide_slots` a row pick ``k`` at a time (``[pick, row]`` compares and a running max
    instead of one ``[pick, row, k]`` compare and a max over ``k``; the same largest matching ``k``, or -1). uTLX
    does not keep the broadcasts of the one-shot form in their pinned layout, and their copies spill."""
    NP: tl.constexpr = ids.shape[0]
    T2: tl.constexpr = _sl(2, _wide_l3(RP))
    mine = pin(tl.broadcast_to(cvt(ids, _sl(1, T2))[:, None], [NP, RP]), T2)
    by_row = tl.reshape(ids, [RP, 8])  # [row, k]: row r's pick k
    kk = tl.arange(0, 8)[None, :]
    table = pin(tl.full([NP, RP], -1, tl.int32), T2)
    for k in tl.static_range(8):
        theirs = cvt(tl.sum(where_in_layout(kk == k, by_row, 0), axis=1), _sl(0, T2))
        table = pin(tl.maximum(table, pin(where_in_layout(mine == theirs[None, :], k, -1), T2)), T2)
    return table


@triton.jit
def _wide_slots(ids, RP: tl.constexpr):
    """The slot table past 64 picks (16 rows of 8 picks), by compares of every pick
    with every pick instead of wave ballots: ``table[p, r]`` is row ``r``'s pick (``k`` of 8) of pick ``p``'s expert,
    or -1; a pick owns its expert unless an earlier row picked it; its slot counts the owner picks below it; ``count``
    all owner picks. Returns the same ``(ids, owner, slot, count, table)`` as :func:`_ballot_slots`."""
    NP: tl.constexpr = ids.shape[0]
    L3: tl.constexpr = _wide_l3(RP)
    SH: tl.constexpr = [NP, RP, 8]
    T2: tl.constexpr = _sl(2, L3)
    if utlx():
        table = _wide_table_by_pick(ids, RP)
    else:
        mine = pin(tl.broadcast_to(cvt(ids, _sl(1, _sl(2, L3)))[:, None, None], SH), L3)
        theirs = pin(tl.broadcast_to(tl.reshape(cvt(ids, _sl(0, _sl(2, L3))), [1, RP, 8]), SH), L3)
        k = pin(tl.broadcast_to(ar(8, _sl(0, _sl(1, L3)))[None, None, :], SH), L3)
        table = pin(tl.max(pin(tl.where(mine == theirs, k, -1), L3), axis=2), T2)  # [NP, RP]
    p2 = pin(tl.broadcast_to(ar(NP, _sl(1, T2))[:, None], [NP, RP]), T2)
    r2 = pin(tl.broadcast_to(ar(RP, _sl(0, T2))[None, :], [NP, RP]), T2)
    seen = tl.max(pin(where_in_layout((r2 < p2 // TOP_K) & (table >= 0), 1, 0), T2), axis=1)
    owner = cvt(1 - seen, L_LANES)
    PQ: tl.constexpr = L_WIDE_PQ
    pp = pin(tl.broadcast_to(ar(NP, _sl(1, PQ))[:, None], [NP, NP]), PQ)
    qq = pin(tl.broadcast_to(ar(NP, _sl(0, PQ))[None, :], [NP, NP]), PQ)
    oq = pin(tl.broadcast_to(cvt(owner, _sl(0, PQ))[None, :], [NP, NP]), PQ)
    slot = cvt(tl.sum(pin(tl.where(qq < pp, oq, 0), PQ), axis=1), L_LANES)
    count = tl.sum(owner, axis=0)
    return ids, owner, slot, count, cvt(table, _table_layout(RP))


@triton.jit
def slot_table_stage(mb):
    """The slot table: polls every row's picks (``route``), builds the union of their experts (:func:`_ballot_slots`
    up to 64 picks, 8 rows; :func:`_wide_slots` past them, up to 16 rows) and publishes a word a pick
    (``id | slot << 8 | owner << 15 | count << 16``) and the ``[pick, row]`` table in ``slt``, then the ``sltf``
    flag."""
    R: tl.constexpr = schedule.rows(mb.plan)
    RP: tl.constexpr = _next_pow2(R)
    NP: tl.constexpr = RP * TOP_K
    tl.static_assert(NP <= 128, "the slot table covers up to 16 rows")
    pk = ar(NP, L_LANES)
    row_at = mb.row_offset(tl.minimum(pk // TOP_K, R - 1))
    ids = mb.poll_pinned("route", row_at + in_layout_of(pk % TOP_K, row_at), L_LANES)
    if NP <= 64:
        ids, owner, slot, count, table = _ballot_slots(ids, RP)
    else:
        ids, owner, slot, count, table = _wide_slots(ids, RP)
    p = ar(NP, L_LANES)
    word = pin(ids | in_layout_of(slot << 8, ids) | in_layout_of(owner << 15, ids) | in_layout_of(count << 16, ids),
               L_LANES)
    mb.store_words("slt", p, word)
    TL: tl.constexpr = _table_layout(RP)
    tp = ar(NP, _sl(1, TL))[:, None]
    tr = ar(RP, _sl(0, TL))[None, :]
    mb.store_words("slt", pin(SLT_PICKS + tp * RP + tr, TL), table)
    mb.raise_flag("sltf", 0)


@triton.jit
def union_of(polled):
    words, table = polled
    ids = words & 0xFF
    slot = (words >> 8) & 0x7F
    owner = (words >> 15) & 1
    count = tl.max(words >> 16, axis=0)
    return ids, owner, slot, count, table


@triton.jit
def _slot_expert(union, i):
    ids, owner, slot, _, _ = union
    return tl.max(tl.where((owner > 0) & (slot == i), ids, -1), axis=0)


@triton.jit
def _row_picks(union, expert, R: tl.constexpr):
    ids, owner, _, _, table = union
    RP: tl.constexpr = table.shape[1]
    TL: tl.constexpr = _table_layout(RP)
    mine = cvt(ids, _sl(1, TL))
    own = cvt(owner, _sl(1, TL))
    hit = ((own > 0) & (mine == expert))[:, None]
    row = tl.max(tl.where(hit, table, -1), axis=0)
    r = ar(RP, _sl(0, TL))
    picks = ()
    for i in tl.static_range(R):
        picks += (tl.max(tl.where(r == i, row, -1), axis=0), )
    return picks


# ---------------------------------------------------------------------------------------------------- MFMA
@triton.jit
def _w_offset(w_expert_off, k_pack, n_col, n_phys):
    """Byte offset of packed K ``k_pack``, column ``n_col`` in the preshuffled MXFP4 weights: 128 x 128 tiles, in a
    tile 16-column blocks of 64-byte K halves, each four 16-byte K quads of 16 columns."""
    k_in_block = k_pack % 128
    n_in_block = n_col % 128
    k_within = k_in_block % 16
    k_quad = (k_in_block // 16) % 4
    k_block = k_in_block // 64
    n_in_sub = n_in_block % 16
    n_block = n_in_block // 16
    # In int32: the caller truncates to the 32-bit buffer offset, and upstream Triton's axis analysis loses the
    # 16-byte contiguity of an offset built in int64 and truncated (a tile load becomes byte loads).
    in_tile = n_block * 2048 + k_block * 1024 + k_quad * 256 + n_in_sub * 16 + k_within
    n_tiles = n_phys // 128
    tile_id = (k_pack // 128) * n_tiles + (n_col // 128)
    return w_expert_off + tile_id * (128 * 128) + in_tile


@triton.jit
def _s_offset(scale_expert_off, n_col, k_scale, stride_slin, stride_snb):
    """Offset of the scale of column ``n_col``, scale K ``k_scale`` in CDNA4's swizzled MXFP4 scale layout."""
    n_block = n_col // 32
    n_mix = (n_col % 16) * 4 + ((n_col % 32) // 16)
    k_lin = ((k_scale // 8).to(tl.int64) * 256 + (k_scale % 4).to(tl.int64) * 64 +
             ((k_scale % 8) // 4).to(tl.int64) * 2 + n_mix.to(tl.int64))
    return scale_expert_off + k_lin * stride_slin + n_block.to(tl.int64) * stride_snb


@triton.jit
def _load_b(w, ws, expert, stride_we, stride_se, stride_slin, stride_snb, n0, kt0, KT: tl.constexpr,
            N_PHYS: tl.constexpr, active):
    bk = ar(64, _sl(1, L_DOT_B))[:, None]
    bn = n0 + ar(BLOCK_N, _sl(0, L_DOT_B))[None, :]
    sn = n0 + ar(BLOCK_N, _sl(1, L_B_SCALE))[:, None]
    sk = ar(4, _sl(0, L_B_SCALE))[None, :]
    on = active & (expert >= 0)
    expert = tl.maximum(expert, 0)
    w_off = expert * stride_we  # int32, as in _w_offset
    s_off = expert.to(tl.int64) * stride_se
    tiles = ()
    for i in tl.static_range(KT):
        kt = kt0 + i
        boff = pin(_w_offset(w_off, kt * 64 + bk, bn, N_PHYS).to(tl.int32), L_DOT_B)
        bmask = pin(tl.broadcast_to((bk >= 0) & on, [64, BLOCK_N]), L_DOT_B)
        b = tlx.buffer_load(w, boff, mask=bmask, cache=".cg")
        soff = pin(_s_offset(s_off, sn, kt * 4 + sk, stride_slin, stride_snb).to(tl.int32), L_B_SCALE)
        smask = pin(tl.broadcast_to((sk >= 0) & on, [BLOCK_N, 4]), L_B_SCALE)
        s = tlx.buffer_load(ws, soff, mask=smask)
        tiles += ((b, s), )
    return tiles


@triton.jit
def _mma_rows(packed_smem, scale_smem, tiles, ROW0: tl.constexpr = 0):
    """MFMA rows ``ROW0 ..`` of the LDS A (one slice of the whole buffer: a slice of a slice fails to verify)."""
    acc = tl.zeros([M_DUP, BLOCK_N], tl.float32)
    for i in tl.static_range(len(tiles)):
        a = local_load(tlx.local_slice(packed_smem, [ROW0, i * 64], [M_DUP, 64]), L_DOT_A)
        a_s = local_load(tlx.local_slice(scale_smem, [ROW0, i * 4], [M_DUP, 4]), L_A_SCALE)
        acc = tl.dot_scaled(a, a_s, "e2m1", tiles[i][0], tiles[i][1], "e2m1", acc)
    return acc


# ---------------------------------------------------------------------------------------------------- xq
@triton.jit
def _words(x):
    """Bytes ``[M, 4 W]`` as little-endian int32 words ``[M, W]``."""
    M: tl.constexpr = x.shape[0]
    W: tl.constexpr = x.shape[1] // 4
    lo, hi = tl.split(tl.reshape(x.to(tl.int32), [M, W, 2, 2]))
    lo, hi = tl.split(lo | (hi << 8))
    return lo | (hi << 16)


@triton.jit
def _quantize_impl(vals):
    """MXFP4 quantization of ``vals`` (FP32, in the downcast layout): a power-of-two scale a 32-value group from its
    absolute maximum, then the FP4 downcast. Returns the packed bytes and the scale bytes."""
    BLOCK_M: tl.constexpr = vals.shape[0]
    N: tl.constexpr = vals.shape[1]
    Q: tl.constexpr = N // 32
    grouped = tl.reshape(vals, (BLOCK_M, Q, 32))
    amax = tl.max(tl.abs(grouped), axis=2)
    amax_bits = amax.to(tl.uint32, bitcast=True)
    rounded_bits = (amax_bits + 0x200000) & 0x7F800000
    exp_biased = (rounded_bits >> 23).to(tl.int32)
    scale_i = tl.minimum(tl.maximum(exp_biased - 2, 0), 254)
    scale_byte = scale_i.to(tl.uint8)
    packed = pin(_downcast_fp4(vals, scale_byte), _half_layout(BLOCK_M, N))
    return packed, scale_byte


@triton.constexpr_function
def _has_downcast_fp4():
    return hasattr(tlx, "amd_scaled_downcast_fp4")


@triton.jit
def _downcast_fp4(vals, scale_byte):
    """``tlx.amd_scaled_downcast_fp4(vals, scale_byte, axis=1)``. Without it (uTLX), the instruction fbtriton lowers it
    to on gfx950, ``v_cvt_scalef32_pk_fp4_f32``, a value pair an instance with the E8M0 byte as the FP32 scale
    ``byte << 23``: the same bytes, without the fork's four pairs a dword."""
    if _has_downcast_fp4():
        return tlx.amd_scaled_downcast_fp4(vals, scale_byte, axis=1)
    else:
        BLOCK_M: tl.constexpr = vals.shape[0]
        N: tl.constexpr = vals.shape[1]
        lo, hi = tl.split(tl.reshape(vals, (BLOCK_M, N // 32, 16, 2)))
        scale = (scale_byte.to(tl.int32) << 23).to(tl.float32, bitcast=True)[:, :, None]
        word = tl.inline_asm_elementwise("v_cvt_scalef32_pk_fp4_f32 $0, $1, $2, $3", "=v,v,v,v", [lo, hi, scale],
                                         dtype=tl.int32, is_pure=True, pack=1)
        return tl.reshape((word & 0xFF).to(tl.uint8), (BLOCK_M, N // 2))


@triton.jit
def _quantize_tile(out):
    """:func:`_quantize_impl` of ``out`` rounded to BF16."""
    DL: tl.constexpr = _downcast_layout(out.shape[0], out.shape[1])
    return _quantize_impl(cvt(out.to(tl.bfloat16).to(tl.float32), DL))


@triton.jit
def _xq_quantize(got, ks, pre_gain):
    G_: tl.constexpr = got.shape[0]
    q = ar(KSPLIT, L_CG_Q)[None, :, None]
    j = ar(K_SLICE // 2, L_CG_J)
    c = ks * K_SLICE + 2 * j
    # Buffer loads: Triton's coalesce pass relays out a pointer-tensor tl.load and converts it back through LDS.
    gain_lo = pin(tlx.buffer_load(pre_gain, pin(c, L_CG_J)), L_CG_J)
    gain_hi = pin(tlx.buffer_load(pre_gain, pin(c + 1, L_CG_J)), L_CG_J)
    got = pin(got, L_CG)
    lo = pin((got << 16).to(tl.float32, bitcast=True), L_CG)
    hi = pin((got & -65536).to(tl.float32, bitcast=True), L_CG)
    sq = pin(lo * lo + hi * hi, L_CG)
    inv = tl.rsqrt(tl.sum(pin(tl.sum(sq, axis=1), L_CG_GJ), axis=1) / POOLED + PRE_EPS)[:, None]
    mine = pin(tl.broadcast_to(q == ks, got.shape), L_CG)
    # Explicit broadcasts: with one row (G = 1) the implicit [1, 1] / [1, N] broadcasts make TLXFixup loop.
    inv = pin(tl.broadcast_to(inv, [G_, K_SLICE // 2]), L_CG_GJ)
    glo = pin(tl.broadcast_to(gain_lo[None, :], [G_, K_SLICE // 2]), L_CG_GJ)
    ghi = pin(tl.broadcast_to(gain_hi[None, :], [G_, K_SLICE // 2]), L_CG_GJ)
    lo = pin(pin(pin(tl.sum(pin(tl.where(mine, lo, 0.0), L_CG), axis=1), L_CG_GJ) * inv, L_CG_GJ) * glo, L_CG_GJ)
    hi = pin(pin(pin(tl.sum(pin(tl.where(mine, hi, 0.0), L_CG), axis=1), L_CG_GJ) * inv, L_CG_GJ) * ghi, L_CG_GJ)
    x = tl.reshape(tl.join(lo, hi), [G_, K_SLICE]).to(tl.bfloat16)
    DL: tl.constexpr = _downcast_layout(G_, K_SLICE)
    packed, scales = _quantize_impl(cvt(x, DL).to(tl.float32))
    return _words(packed), _words(cvt(scales, L_XQ_SC))


@triton.jit
def xq_stage(mb, task, pre_gain):
    R: tl.constexpr = schedule.rows(mb.plan)
    RP: tl.constexpr = _next_pow2(R)
    G_: tl.constexpr = xq_rows(R)
    ks = task % KSPLIT
    grp = task // KSPLIT
    gr = ar(G_, L_CG_G)[:, None, None]
    q = ar(KSPLIT, L_CG_Q)[None, :, None]
    j = ar(K_SLICE // 2, L_CG_J)
    pair = q * (K_SLICE // 2) + j[None, None, :]
    got = mb.poll_pinned("cg", mb.row_offset(grp * G_ + gr) + pair, L_CG)
    words, scales = _xq_quantize(got, ks, pre_gain)
    words = cvt(words, L_XQ_W)
    scales = cvt(scales, L_XQ_W)
    pr = grp * G_ + ar(G_, _sl(1, L_XQ_W))[:, None]
    pw = ar(K_SLICE // 8, _sl(0, L_XQ_W))[None, :]
    mb.store_words("xq", pin(2 * mb.row_offset(pr) + ks * XQ_QUARTER_WORDS + pw, L_XQ_W), words,
                   mask=pin((pr < R) & (pw >= 0), L_XQ_W))
    sr = grp * G_ + ar(G_, _sl(1, L_XQ_W))[:, None]
    sw = ar(K_SLICE // 128, _sl(0, L_XQ_W))[None, :]
    mb.store_words("xq", pin(2 * mb.row_offset(sr) + ks * XQ_QUARTER_WORDS + K_SLICE // 8 + sw, L_XQ_W), scales,
                   mask=pin((sr < R) & (sw >= 0), L_XQ_W))
    mb.raise_flag("xqf", ks * XQ_GROUPS + grp)


# ---------------------------------------------------------------------------------------------------- ex1
@triton.jit
def ex1_poll_slt(mb):
    """The slot table (after its flag): the picks a lane, and the ``[pick, row]`` table."""
    R: tl.constexpr = schedule.rows(mb.plan)
    RP: tl.constexpr = _next_pow2(R)
    NP: tl.constexpr = RP * TOP_K
    pk = ar(NP, L_LANES)
    TL: tl.constexpr = _table_layout(RP)
    tp = ar(NP, _sl(1, TL))[:, None]
    tr = ar(RP, _sl(0, TL))[None, :]
    i = ar(2, L_LANES)
    mb.poll_pinned("sltf", i * 0, L_LANES)
    tl.debug_barrier()
    return (pin(mb.load_words("slt", pk), L_LANES), pin(mb.load_words("slt", pin(SLT_PICKS + tp * RP + tr, TL)), TL))


@triton.jit
def ex1_first_experts(mb, task, task2):
    """The first expert of the task's ex1 and ex2 lanes: slot ``lane`` (< LANES) of the union is row 0's pick
    ``lane``, so it is read from ``route`` without waiting for the slot table, and the first weight loads need not
    wait behind the slot-table stage."""
    i = ar(2, L_LANES)
    first = where_in_layout(i == 0, task // (NB1 * KSPLIT), task2 // (NB2 // EX2_BLOCKS))
    firsts = mb.poll_pinned("route", first, L_LANES)
    e1 = tl.max(tl.where(i == 0, firsts, -1), axis=0)
    e2 = tl.max(tl.where(i == 1, firsts, -1), axis=0)
    return e1, e2


@triton.jit
def ex1_xq(mb, task):
    R: tl.constexpr = schedule.rows(mb.plan)
    RP: tl.constexpr = _next_pow2(R)
    NG: tl.constexpr = RP // xq_rows(R)
    ks = task % KSPLIT
    f = ar(XQ_GROUPS, L_LANES)
    mb.poll_pinned("xqf", ks * XQ_GROUPS + tl.minimum(f, NG - 1), L_LANES)
    tl.debug_barrier()
    PW: tl.constexpr = K_SLICE // 8
    SW: tl.constexpr = K_SLICE // 128
    PL: tl.constexpr = _words_layout(PW)
    SL: tl.constexpr = _words_layout(SW)
    pr = ar(M_DUP, _sl(1, PL))[:, None]
    pw = ar(PW, _sl(0, PL))[None, :]
    sr = ar(M_DUP, _sl(1, SL))[:, None]
    sw = ar(SW, _sl(0, SL))[None, :]
    base = ks * XQ_QUARTER_WORDS
    words = pin(mb.load_words("xq", pin(2 * mb.row_offset(pr) + base + pw, PL)), PL)
    scales = pin(mb.load_words("xq", pin(2 * mb.row_offset(sr) + base + PW + sw, SL)), SL)
    p_smem = tlx.local_view(tlx.local_alloc((M_DUP, K_SLICE // 2), tl.uint8, 1), 0)
    s_smem = tlx.local_view(tlx.local_alloc((M_DUP, K_SLICE // 32), tl.uint8, 1), 0)
    tlx.local_store(tlx.local_reinterpret(p_smem, tl.int32, [M_DUP, PW]), pin(tl.where(pr < RP, words, 0), PL))
    tlx.local_store(tlx.local_reinterpret(s_smem, tl.int32, [M_DUP, SW]), pin(tl.where(sr < RP, scales, 0), SL))
    tl.debug_barrier()
    return p_smem, s_smem


@triton.jit
def ex1_issue(task, active, expert, w13, w13s, stride_we, stride_se, stride_slin, stride_snb):
    blk = (task // KSPLIT) % NB1
    ks = task % KSPLIT
    return _load_b(w13, w13s, expert, stride_we, stride_se, stride_slin, stride_snb, blk * BLOCK_N,
                   ks * (K_SLICE // 128), K_SLICE // 128, W13_N, active)


@triton.jit
def ex1_prefetch(mb, task, active, union, w13, stride_we):
    """From EX1_PREFETCH_ROWS rows, copy the w13 B tiles (not the scales) of the lane's second slot into LDS (8
    tiles of 8 KiB) while the CTA waits for its A operand. They count in ``vmcnt`` in order, so ex1_xq's poll waits
    for them. Fewer rows: nothing (``0``)."""
    R: tl.constexpr = schedule.rows(mb.plan)
    out = 0
    if R >= EX1_PREFETCH_ROWS:
        KT: tl.constexpr = K_SLICE // 128
        lane = task // (NB1 * KSPLIT)
        blk = (task // KSPLIT) % NB1
        ks = task % KSPLIT
        expert = _slot_expert(union, lane + LANES)
        on = active & (expert >= 0)
        w_off = tl.maximum(expert, 0) * stride_we  # int32, as in _w_offset
        bk = ar(64, _sl(1, L_B_LD))[:, None]
        bn = blk * BLOCK_N + ar(BLOCK_N, _sl(0, L_B_LD))[None, :]
        mask = pin(tl.broadcast_to((bk >= 0) & on, [64, BLOCK_N]), L_B_LD)
        pre = tlx.local_alloc((64, BLOCK_N), tl.uint8, KT, layout=b_smem())
        for t in tl.static_range(KT):
            offs = pin(_w_offset(w_off, (ks * KT + t) * 64 + bk, bn, W13_N).to(tl.int32), L_B_LD)
            tlx.buffer_load_to_local(tlx.local_view(pre, t), w13, offs, mask=mask, cache_modifier=".cg",
                                     contiguity=16)
        tlx.async_load_commit_group()
        out = pre
    return out


@triton.jit
def _load_scales(ws, expert, stride_se, stride_slin, stride_snb, n0, kt0, KT: tl.constexpr):
    """``_load_b``'s scale loads alone (nothing loads when ``expert`` is -1)."""
    sn = n0 + ar(BLOCK_N, _sl(1, L_B_SCALE))[:, None]
    sk = ar(4, _sl(0, L_B_SCALE))[None, :]
    on = expert >= 0
    s_off = tl.maximum(expert, 0).to(tl.int64) * stride_se
    scales = ()
    for i in tl.static_range(KT):
        soff = pin(_s_offset(s_off, sn, (kt0 + i) * 4 + sk, stride_slin, stride_snb).to(tl.int32), L_B_SCALE)
        smask = pin(tl.broadcast_to((sk >= 0) & on, [BLOCK_N, 4]), L_B_SCALE)
        scales += (tlx.buffer_load(ws, soff, mask=smask), )
    return scales


@triton.jit
def _lds_b_tiles(pre, scales):
    """A slot's B tiles from LDS (ex1_prefetch) with its scales from registers."""
    tiles = ()
    for t in tl.static_range(len(scales)):
        tiles += ((local_load(tlx.local_view(pre, t), L_DOT_B), scales[t]), )
    return tiles


@triton.jit
def _ex1_slot(mb, task, a, tiles, union, expert):
    R: tl.constexpr = schedule.rows(mb.plan)
    blk = (task // KSPLIT) % NB1
    ks = task % KSPLIT
    p_smem, s_smem = a
    acc = _mma_rows(p_smem, s_smem, tiles)
    picks = _row_picks(union, expert, R)
    # Put from one value a thread (the layout Triton's coalesce pass gives this atomic store): from the MFMA layout
    # it converted the pointers and the mask through LDS as well as the value.
    m = ar(M_DUP, _sl(1, L_P1_PUT))
    k = pin(tl.full([M_DUP], -1, tl.int32), _sl(1, L_P1_PUT))
    for r in tl.static_range(R):
        k = where_in_layout(m == r, picks[r], k)
    n = pin(tl.broadcast_to(ar(BLOCK_N, _sl(0, L_P1_PUT))[None, :], [M_DUP, BLOCK_N]), L_P1_PUT)
    kk = pin(tl.broadcast_to(k[:, None], [M_DUP, BLOCK_N]), L_P1_PUT)
    mm = pin(tl.broadcast_to(m[:, None], [M_DUP, BLOCK_N]), L_P1_PUT)
    at = pin(((kk * NB1 + blk) * KSPLIT + ks) * BLOCK_N + n, L_P1_PUT)
    val = cvt(acc, L_P1_PUT).to(tl.int32, bitcast=True)
    mb.put("p1", pin(mb.row_offset(mm) + at, L_P1_PUT), val, mask=pin(kk >= 0, L_P1_PUT))


@triton.jit
def ex1_finish(mb, task, a, tiles, expert, union, pre, w13, w13s, stride_we, stride_se, stride_slin, stride_snb):
    """The products of the task's slots (``lane``, ``lane + LANES``, ..), each slot's weights issued one slot ahead.
    ``pre``: from EX1_PREFETCH_ROWS rows, the second slot's B tiles in LDS (ex1_prefetch)."""
    lane = task // (NB1 * KSPLIT)
    count = union[3]
    R: tl.constexpr = schedule.rows(mb.plan)
    if R >= EX1_PREFETCH_ROWS:
        # Slot 1's B tiles landed in LDS during the A poll, so the wait is free; its scales load after slot 0's
        # product, and slot 2's tiles go out into registers before it.
        tlx.async_load_wait_group(0)
        tl.debug_barrier()
        blk = (task // KSPLIT) % NB1
        ks = task % KSPLIT
        following = _slot_expert(union, lane + 2 * LANES)
        more = ex1_issue(task, True, following, w13, w13s, stride_we, stride_se, stride_slin, stride_snb)
        _ex1_slot(mb, task, a, tiles, union, expert)
        if lane + LANES < count:
            expert1 = _slot_expert(union, lane + LANES)
            second = _load_scales(w13s, expert1, stride_se, stride_slin, stride_snb, blk * BLOCK_N,
                                  ks * (K_SLICE // 128), K_SLICE // 128)
            _ex1_slot(mb, task, a, _lds_b_tiles(pre, second), union, expert1)
        for i in range(lane + 2 * LANES, count, LANES):
            expert = following
            tiles = more
            following = _slot_expert(union, i + LANES)
            more = ex1_issue(task, True, following, w13, w13s, stride_we, stride_se, stride_slin, stride_snb)
            _ex1_slot(mb, task, a, tiles, union, expert)
    else:
        following = _slot_expert(union, lane + LANES)
        more = ex1_issue(task, True, following, w13, w13s, stride_we, stride_se, stride_slin, stride_snb)
        _ex1_slot(mb, task, a, tiles, union, expert)
        for i in range(lane + LANES, count, LANES):
            expert = following
            tiles = more
            following = _slot_expert(union, i + LANES)
            more = ex1_issue(task, True, following, w13, w13s, stride_we, stride_se, stride_slin, stride_snb)
            _ex1_slot(mb, task, a, tiles, union, expert)


# ---------------------------------------------------------------------------------------------------- exr
@triton.jit
def _slot_rows(picks, RP: tl.constexpr, R: tl.constexpr):
    """``(row, pick, routed)`` ``[RP]`` of a slot's row picks: unrouted rows repeat the first routed row and its pick
    (``routed`` masks their puts). Layout left to the compiler (integers)."""
    i = tl.arange(0, RP)
    pick = tl.full([RP], -1, tl.int32)
    first = picks[0] * 0 - 1
    first_pick = picks[0] * 0 - 1
    for r in tl.static_range(R - 1, -1, -1):
        pick = tl.where(i == r, picks[r], pick)
        first = tl.where(picks[r] >= 0, r, first)
        first_pick = tl.where(picks[r] >= 0, picks[r], first_pick)
    routed = pick >= 0
    return tl.where(routed, i, first), tl.where(routed, pick, first_pick), routed


@triton.jit
def exr_stage(mb, task, union, BF16: tl.constexpr, STAGE: tl.constexpr):
    """Exr task ``task``: for its slots, the K sums of ex1's ``p1`` partial sums, SiLU(gate) * up, and its MXFP4
    quantization, put in ``h1`` (words, then the scale bytes) of every row that picked the slot's expert."""
    tl.static_assert(not BF16, "the TLX layer covers the MXFP4 experts")
    R: tl.constexpr = schedule.rows(mb.plan)
    RP: tl.constexpr = _next_pow2(R)
    PARTS: tl.constexpr = schedule.stage_tasks(mb.plan, STAGE) // EXR_LANE_TASKS
    lane = task // (NB1 * PARTS)
    blk = task // PARTS % NB1
    first = lane + LANES * (task % PARTS)
    count = union[3]
    ks = ar(KSPLIT, L_PL_K)[None, :, None]
    n = ar(BLOCK_N, L_PL_N)[None, None, :]
    for i in range(first, count, LANES * PARTS):
        expert = _slot_expert(union, i)
        picks = _row_picks(union, expert, R)
        row, pick, _ = _slot_rows(picks, RP, R)
        row = cvt(row, L_PL_R)
        pick = cvt(pick, L_PL_R)
        at = ((pick[:, None, None] * NB1 + blk) * KSPLIT + ks) * BLOCK_N + n
        row_at = mb.row_offset(row[:, None, None])
        got = mb.poll_pinned("p1", row_at + in_layout_of(at, row_at), L_PL)
        parts = pin(got.to(tl.float32, bitcast=True), L_PL)
        acc = pin(tl.zeros([RP, BLOCK_N], tl.float32), L_PL_RN)
        for k in tl.static_range(KSPLIT):
            acc = pin(acc + pin(tl.sum(pin(tl.where(ks == k, parts, 0.0), L_PL), axis=1), L_PL_RN), L_PL_RN)
        gate, up = tl.split(tl.reshape(acc, [RP, BLOCK_N // 2, 2]))
        inter = gate / (1.0 + tl.exp(-gate)) * up
        packed, scales = _quantize_tile(inter)
        words = _words(packed)
        row, pick, routed = _slot_rows(picks, RP, R)
        w = tl.arange(0, BLOCK_N // 16)[None, :]
        mb.put("h1", mb.row_offset(row[:, None]) + pick[:, None] * H1_WORDS + blk * (BLOCK_N // 16) + w, words,
               mask=routed[:, None] & (w >= 0))
        lo, hi = tl.split(cvt(scales.to(tl.int32), L_PAIRS2))
        mb.put("h1", mb.row_offset(row) + pick * H1_WORDS + INTER // 8 + blk, lo | (hi << 8), mask=routed)


# ---------------------------------------------------------------------------------------------------- ex2
@triton.jit
def _ex2_loads(task, active, expert, w2, w2s, stride_we, stride_se, stride_slin, stride_snb):
    TASKS_PER_LANE: tl.constexpr = NB2 // EX2_BLOCKS
    blk0 = (task % TASKS_PER_LANE) * EX2_BLOCKS
    loads = ()
    for i in tl.static_range(EX2_BLOCKS):
        loads += (_load_b(w2, w2s, expert, stride_we, stride_se, stride_slin, stride_snb, (blk0 + i) * BLOCK_N, 0,
                          INTER // 128, POOLED, active), )
    return loads


@triton.jit
def ex2_issue(mb, task, active, expert, w2, w2s, stride_we, stride_se, stride_slin, stride_snb):
    return _ex2_loads(task, active, expert, w2, w2s, stride_we, stride_se, stride_slin, stride_snb)


@triton.jit
def _ex2_gather_lane(mb, union, lane, S: tl.constexpr, KEEP_PICKS: tl.constexpr, K0: tl.constexpr = 0):
    """The A operand of the lane's ``S`` slots: their ``h1`` rows polled and stored to LDS, ``M_DUP`` MFMA rows a
    slot. With ``KEEP_PICKS`` (past one row) it also returns the slots' row picks in LDS, ``int32 [S, 16]``: row ``k``
    slot ``lane + 8 (K0 + k)``, column ``r`` row ``r``'s pick of its expert or -1. ``K0``: the first slot is the
    lane's ``K0``-th (past 8 rows, the second batch's ``S``)."""
    R: tl.constexpr = schedule.rows(mb.plan)
    RP: tl.constexpr = _next_pow2(R)
    ids, owner, slot, count, table = union
    L3: tl.constexpr = _l3(RP)
    PLs: tl.constexpr = _sl(0, _sl(2, L3))
    NP: tl.constexpr = table.shape[0]
    # Explicit broadcasts throughout: with one row every extent but the picks' is 1, and TLXFixup loops on the
    # implicit [1, ...] broadcasts.
    SH: tl.constexpr = [S, NP, RP]
    j = ar(S, _sl(1, _sl(2, L3)))[:, None, None]
    want = pin(tl.broadcast_to(lane + (K0 + j) * LANES, SH), L3)
    want = pin(where_in_layout(want < count, want, lane), L3)
    own = pin(tl.broadcast_to(cvt(owner, PLs)[None, :, None], SH), L3)
    mine = pin(tl.broadcast_to(cvt(slot, PLs)[None, :, None], SH), L3)
    t3 = pin(tl.broadcast_to(cvt(table, _sl(0, L3))[None, :, :], SH), L3)
    hit = pin((own > 0) & (mine == want), L3)
    TP: tl.constexpr = _sl(1, L3)
    picks = pin(tl.max(pin(tl.where(hit, t3, -1), L3), axis=1), TP)  # [S, RP]
    if KEEP_PICKS:
        picks_smem = tlx.local_view(tlx.local_alloc((S, M_DUP), tl.int32, 1), 0)
        ks = pin(tl.broadcast_to(ar(S, _sl(1, TP))[:, None], [S, RP]), TP)
        valid = pin(lane + (K0 + ks) * LANES < count, TP)
        tlx.local_store(tlx.local_slice(picks_smem, [0, 0], [S, RP]), pin(tl.where(valid, picks, -1), TP))
        # MFMA rows past the launch's rows: no pick, in power-of-two blocks [RP, 2 RP), [2 RP, 4 RP), ..
        for k in tl.static_range(4):
            if (RP << k) < M_DUP:
                tlx.local_store(tlx.local_slice(picks_smem, [0, RP << k], [S, RP << k]),
                                pin(tl.full([S, RP << k], -1, tl.int32), L_PICKS_ROW))
    r = pin(tl.broadcast_to(ar(RP, _sl(0, TP))[None, :], [S, RP]), TP)
    routed = pin(picks >= 0, TP)
    first = pin(tl.broadcast_to(tl.min(pin(tl.where(routed, r, RP), TP), axis=1)[:, None], [S, RP]), TP)
    first_pick = pin(tl.broadcast_to(tl.max(pin(tl.where(r == first, picks, -1), TP), axis=1)[:, None], [S, RP]), TP)
    row = pin(tl.where(routed, r, first), TP)
    pick = pin(tl.where(routed, picks, first_pick), TP)
    # Poll only the S x RP rows, [slot, row, word]; then each slot's 16 MFMA rows k 16 + d RP + r (d < 16 / RP) as
    # copies of row r: a broadcast in registers, reshaped to the 2D [S 16, word] LDS tile (TLX stores no rank-3
    # tensor into a 2D buffer). Rows past RP hold copies: MFMA rows are independent and ex2 puts only rows < R.
    MS: tl.constexpr = S * M_DUP
    D: tl.constexpr = M_DUP // RP
    W4: tl.constexpr = _b([1, D, 1, 1], [1, 1, 1, 64], [8, 1, 1, 1], [3, 2, 1, 0])
    S4: tl.constexpr = _b([1, D, 1, 2], [1, 1, 16, 4], [8, 1, 1, 1], [3, 2, 1, 0])
    WL: tl.constexpr = _sl(1, W4)
    SL: tl.constexpr = _sl(1, S4)
    SH_W: tl.constexpr = [S, RP, INTER // 8]
    SH_S: tl.constexpr = [S, RP, NB1]
    v = pin(tl.broadcast_to(ar(INTER // 8, _sl(0, _sl(1, WL)))[None, None, :], SH_W), WL)
    b = pin(tl.broadcast_to(ar(NB1, _sl(0, _sl(1, SL)))[None, None, :], SH_S), SL)
    row_w = pin(tl.broadcast_to(cvt(row, _sl(2, WL))[:, :, None], SH_W), WL)
    pick_w = pin(tl.broadcast_to(cvt(pick, _sl(2, WL))[:, :, None], SH_W), WL)
    routed_w = pin(tl.broadcast_to(cvt(routed.to(tl.int32), _sl(2, WL))[:, :, None], SH_W), WL) > 0
    row_s = pin(tl.broadcast_to(cvt(row, _sl(2, SL))[:, :, None], SH_S), SL)
    pick_s = pin(tl.broadcast_to(cvt(pick, _sl(2, SL))[:, :, None], SH_S), SL)
    routed_s = pin(tl.broadcast_to(cvt(routed.to(tl.int32), _sl(2, SL))[:, :, None], SH_S), SL) > 0
    got = mb.poll_pinned("h1", mb.row_offset(row_w) + pick_w * H1_WORDS + v, WL)
    sc = mb.poll_pinned("h1", mb.row_offset(row_s) + pick_s * H1_WORDS + INTER // 8 + b, SL)
    got = pin(tl.where(routed_w, got, 0), WL)
    sc = pin(tl.where(routed_s, sc, 0), SL)
    got = pin(tl.broadcast_to(tl.expand_dims(got, 1), [S, D, RP, INTER // 8]), W4)
    sc = pin(tl.broadcast_to(tl.expand_dims(sc, 1), [S, D, RP, NB1]), S4)
    lo, hi = tl.split(pin(tl.reshape(sc, [MS, NB1 // 2, 2]), L_PAIRS3))
    p_smem = tlx.local_view(tlx.local_alloc((MS, INTER // 2), tl.uint8, 1), 0)
    s_smem = tlx.local_view(tlx.local_alloc((MS, INTER // 32), tl.uint8, 1), 0)
    tlx.local_store(tlx.local_reinterpret(p_smem, tl.int32, [MS, INTER // 8]), tl.reshape(got, [MS, INTER // 8]))
    tlx.local_store(tlx.local_reinterpret(s_smem, tl.int32, [MS, NB1 // 2]), lo | (hi << 16))
    tl.debug_barrier()
    out = (p_smem, s_smem)
    if KEEP_PICKS:
        out += (picks_smem, )
    return out


@triton.jit
def _ex2_compute_picked(mb, task, loads, a, picks_smem, k: tl.constexpr, RANK: tl.constexpr):
    """:func:`_ex2_compute` past one row, slot ``k``'s row picks from LDS (one load instead of R cross-lane
    reductions); MFMA row ``r`` is row ``r``."""
    blk = task % NB2
    p_smem, s_smem = a
    owner = (blk * BLOCK_N) // OWNED_OUT
    acc = _mma_rows(p_smem, s_smem, loads[0], k * M_DUP)
    lo, hi = tl.split(pin(tl.reshape(acc.to(tl.bfloat16), [M_DUP, BLOCK_N // 2, 2]), L_PAIRS3))
    word = (lo.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF) | (hi.to(tl.int16, bitcast=True).to(tl.int32) << 16)
    # A pair a lane, a row a wave (the split's layout): one put writes a row's 64 pairs, 512 contiguous bytes.
    word = pin(word, L_PICKS_ROW)
    mm = ar(M_DUP, _sl(1, L_PICKS_ROW))[:, None]
    p = ar(BLOCK_N // 2, _sl(0, L_PICKS_ROW))[None, :]
    row16 = local_load(tlx.local_slice(picks_smem, [k, 0], [1, M_DUP]), L_PICKS_ROW)
    pick_of = cvt(tl.reshape(row16, [M_DUP]), _sl(1, L_PICKS_ROW))[:, None]
    col = (blk * BLOCK_N) % OWNED_OUT
    at = ((RANK * TOP_K + pick_of) * OWNED_OUT + col) // 2 + p
    mb.put_peer("rr", owner, mb.row_offset(mm) + at, word, mask=(pick_of >= 0) & (p >= 0))


@triton.jit
def _ex2_compute(mb, task, loads, a, picks, RANK: tl.constexpr, ROW0: tl.constexpr):
    """Slot products of ex2 task ``task`` (MFMA row ``r`` is row ``r``, from ex2_finish's gather), put as BF16 pairs
    into the owning rank's ``rr``, at each row's pick of the slot's expert."""
    R: tl.constexpr = schedule.rows(mb.plan)
    TASKS_PER_LANE: tl.constexpr = NB2 // EX2_BLOCKS
    blk0 = (task % TASKS_PER_LANE) * EX2_BLOCKS
    p_smem, s_smem = a
    owner = (blk0 * BLOCK_N) // OWNED_OUT
    for b in tl.static_range(EX2_BLOCKS):
        acc = _mma_rows(p_smem, s_smem, loads[b], ROW0)
        lo, hi = tl.split(pin(tl.reshape(acc.to(tl.bfloat16), [M_DUP, BLOCK_N // 2, 2]), L_PAIRS3))
        word = (lo.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF) | (hi.to(tl.int16, bitcast=True).to(tl.int32)
                                                                         << 16)
        mm = tl.arange(0, M_DUP)[:, None]
        p = tl.arange(0, BLOCK_N // 2)[None, :]
        row_of = tl.zeros([M_DUP, 1], tl.int32)
        pick_of = tl.full([M_DUP, 1], -1, tl.int32)
        for r in tl.static_range(R):
            mine = (mm == r) & (picks[r] >= 0)
            row_of = tl.where(mine, r, row_of)
            pick_of = tl.where(mine, picks[r], pick_of)
        col = ((blk0 + b) * BLOCK_N) % OWNED_OUT
        at = ((RANK * TOP_K + pick_of) * OWNED_OUT + col) // 2 + p
        mb.put_peer("rr", owner, mb.row_offset(row_of) + at, word, mask=(pick_of >= 0) & (p >= 0))


@triton.jit
def _ex2_tail_batch(mb, task, union, lane, count, w2, w2s, stride_we, stride_se, stride_slin, stride_snb,
                    S: tl.constexpr, A: tl.constexpr, RANK: tl.constexpr):
    """:func:`ex2_finish`'s second batch past 8 rows: the lane's slots ``S .. 2S - 1``, their first ``A`` slots'
    weights before one gather of their intermediates, each later slot's ``A`` slots ahead of its product."""
    tiles = ()
    for k in tl.static_range(A):
        tiles += (_ex2_loads(task, True, _slot_expert(union, lane + (S + k) * LANES), w2, w2s, stride_we, stride_se,
                             stride_slin, stride_snb), )
    p_smem, s_smem, picks_smem = _ex2_gather_lane(mb, union, lane, S, True, S)
    for k in tl.static_range(S):
        i = lane + (S + k) * LANES
        if k + A < S:
            tiles += (_ex2_loads(task, True, _slot_expert(union, i + A * LANES), w2, w2s, stride_we, stride_se,
                                 stride_slin, stride_snb), )
        if i < count:
            _ex2_compute_picked(mb, task, tiles[k], (p_smem, s_smem), picks_smem, k, RANK)


@triton.jit
def ex2_finish(mb, task, loads, expert, union, w2, w2s, stride_we, stride_se, stride_slin, stride_snb,
               RANK: tl.constexpr):
    R: tl.constexpr = schedule.rows(mb.plan)
    RP: tl.constexpr = _next_pow2(R)
    S: tl.constexpr = _cmin(RP, EX2_GATHER)
    tl.static_assert(S == RP or RP == 2 * S, "ex2 gathers the lane's slots in one batch, or two past 8 rows")
    # The first A = max(2, min(S, EX2_AHEAD)) slots' weights before the gather, then each slot's A slots ahead (one
    # past 8 rows). Only the slots that exist (S): the compiler would keep an unused buffer load.
    A: tl.constexpr = (1 if R > 8 else _ex2_ahead(S))
    lane = task // (NB2 // EX2_BLOCKS)
    count = union[3]
    tiles = (loads, )
    for k in tl.static_range(1, A):
        tiles += (_ex2_loads(task, True, _slot_expert(union, lane + k * LANES), w2, w2s, stride_we, stride_se,
                             stride_slin, stride_snb), )
    if R > 1:
        p_smem, s_smem, picks_smem = _ex2_gather_lane(mb, union, lane, S, True)
    else:
        p_smem, s_smem = _ex2_gather_lane(mb, union, lane, S, False)
    for k in tl.static_range(S):
        i = lane + k * LANES
        if k + A < S:
            tiles += (_ex2_loads(task, True, _slot_expert(union, i + A * LANES), w2, w2s, stride_we, stride_se,
                                 stride_slin, stride_snb), )
        if i < count:
            if R > 1:
                _ex2_compute_picked(mb, task, tiles[k], (p_smem, s_smem), picks_smem, k, RANK)
            else:
                picks = _row_picks(union, _slot_expert(union, i), R)
                _ex2_compute(mb, task, tiles[k], (p_smem, s_smem), picks, RANK, k * M_DUP)
    if S < RP:
        # Past 64 distinct experts (more than S slots a lane, so past 8 rows): the lane's slots S .. 2S - 1 in a
        # second batch of the same form (:func:`_ex2_tail_batch`). A lane has at most 2 S slots.
        if count > lane + S * LANES:
            _ex2_tail_batch(mb, task, union, lane, count, w2, w2s, stride_we, stride_se, stride_slin, stride_snb, S,
                            1, RANK)
