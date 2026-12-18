# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Vendored from TRT-LLM qwen4_exp/ops/moe/dep_lamport_pack_gather.py (dashboard image), Apache-2.0.
L47 change: `PACKED` (OWNK only) ships and writes the routing as FlashInfer packed ids, int32 [W R, 10] =
expert << 16 | bf16 weight bits (3 vectors: 10 words + 2 zero words), instead of the route front's 24 int16 slots.

The attention-DP MoE gather of each row's NVFP4 form and router logits: one Lamport launch.

Today an attention-DP MoE block gathers the group's bf16 rows (`dep_lamport_round_trip`, 2560
lanes a row), runs the router over all of them and the route front quantizes all of them to NVFP4.
Here every rank quantizes and routes its OWN rows, and the launch gathers what the routing and the
runner read: a row travels as 16-byte vectors

    [0, H / 32)                  E2M1 codes, 32 elements a vector (two NVFP4 blocks)
    [H / 32, H / 32 + H / 256)   E4M3 linear block scales, 16 blocks a vector
    [.., + E / 8)                the row's bf16 router logits, 8 a vector

(1,232 bf16 lanes a row at H 2560, E 512, instead of 2,560). The codes and scales are the route
front's NVFP4 arithmetic (`moe_decode_front._nvfp4_block`, linear scales at the experts' input
global scale) over the row with its -0.0 lanes as +0.0, as the route front reads the gathered rows
today. A code or logit lane equal to the transport's marker (0x8000) travels as 0x0000: for a logit
that is the gather's own sanitizing; for a code lane it is an E2M1 -0 nibble after three +0
nibbles, which becomes +0, the same zero. Scale bytes are positive E4M3, never 0x8000.

Outputs, rank-major over the group's `W * R` rows: the codes `[W R, H / 2]` uint8 and scales
`[W R, H / 16]` uint8 in the route front's layouts, and the logits `[W R, E]` bf16.

`ownk` (owner top-k): the row's owner routes it instead, and the row carries its routing rather
than its logits. One warp a row loads the owner's logits, sanitized as above, and runs the route
front's own `route_one_token` (the statements every routing warp runs over the gathered logits);
lanes 0..2 then publish 3 vectors of 16-bit slots: the 10 experts, their 10 BF16 weights' bits, 4
zeros (`moe_route_front__decode.IDS_ROW_SLOTS`; experts < 512 and weights >= +0.0, never the
marker). A row is 93 vectors instead of 154, and the routing-only front reads the slots
(`route_front_only(..., ids_in=True)`) instead of routing all `W R` rows on every rank. The third
output is then the routing `[W R, 24]` int16.

Transport: the host-index gather of `dep_lamport_round_trip`'s workspace, statement for statement
on an int32 view of the same buffers (a vector is 4 int32 lanes; the marker is any 16-bit half
equal to 0x8000): the slot is `(state[1] + launch_index) mod 3`, each reader re-arms the vector it
took, the re-arm pass of the launch's slot count stays, every receive issues its first probe of
every peer before it waits on any, and CTA 0 records a count of 0. One CTA a row; each warp holds
one kind of vector (code units, then scale receivers, then logit units). The launch releases its
PDL dependents at its start (the routing front behind it waits for this grid before it reads).

Collective: every rank of the group launches it at the same point with the same row count; every
CTA must be resident at once on every rank (one 192-thread CTA a row).
"""

from __future__ import annotations

import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64, const_expr
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from cutlass.cutlass_dsl import dsl_user_op

from sglang.srt.layers.q38_dp import lamport_round_trip as _rt

from . import pack_mdf as _mdf
from . import pack_mrf as _mrf

_ALIGN = _rt._ALIGN
_PING_PONG = _rt._PING_PONG
#: Two marker lanes in one word.
_NZ_WORD = -2147450880  # 0x80008000
_raw_stream = torch._C._cuda_getCurrentRawStream
#: F4 (DPOVH): launch the pack with programmatic dependent launch; it waits for its predecessor
#: (the router GEMM) right after releasing its own dependents, before it reads anything.
_PDL = os.environ.get("SGLANG_Q38_DP_PACK_PDL", "0") == "1"
#: PX (MOED2): with PDL, only the logit / routing units wait; the code units load the rows, quantize and send them
#: (and the launch re-arms its clear slot) while the router runs. Needs a router that releases its dependents after
#: its own wait (`mid_rows.mid_gemm` under the same key), so the rows' producer has completed when this grid starts.
PX = os.environ.get("SGLANG_Q38_DP_PACK_PX", "0") == "1"
#: FX (MOED5): the routing-only front polls this pack's packed ids instead of waiting for the grid. The FX pack writes them
#: (relaxed gpu-scope stores) into a persistent buffer armed with the marker; the FX front re-arms every word it took.
#: Every poll of an FX pack is bounded: past FX_SPIN_NS it traps (no unbounded spin). The FX packs are built at boot
#: only when FX_BOOT.
FX = os.environ.get("SGLANG_Q38_FRONT_FX", "0") == "1"
FX_BOOT = FX
FX_SPIN_NS = int(float(os.environ.get("SGLANG_Q38_FX_SPIN_S", "120")) * 1e9)
#: data_ptr of every armed FX routing buffer: the routed MoE call runs the FX front on these, else re-arms them
FX_PTRS: set = set()
#: the FX ids of the last FX pack launch until a routed MoE call takes them (the FX front, or stock routing + re-arm);
#: still set at the next FX launch = a stash nobody consumed: that launch re-arms them first
FX_PENDING: list = [None]
_FX_LG: dict = {}
_FX_WARNED: list = []


@dsl_user_op
def _ld_x(addr: Int64, rlx: bool, *, loc=None, ip=None):
    """16 bytes as four words; `rlx` (trace-time bool): a gpu-scope relaxed load (no stale L1 line before the
    grid's wait), else `_mdf._ld_v4`'s weak load."""
    out = _mdf._asm(
        _mdf._struct(4),
        [_mdf._i64(addr, loc, ip)],
        ("ld.relaxed.gpu.global.v4.b32" if rlx else "ld.global.v4.b32") + " {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        loc=loc,
        ip=ip,
    )
    return _mdf._unpack(out, 4, loc, ip)


@dsl_user_op
def _gtimer(*, loc=None, ip=None) -> Int64:
    return Int64(_mdf._asm(_mdf.T.i64(), [], "mov.u64 $0, %globaltimer;", "=l", True, loc=loc, ip=ip))


@dsl_user_op
def _bound(t0: Int64, spin_ns: int, *, loc=None, ip=None) -> None:
    """FX: trap once `spin_ns` (trace-time int) has passed since `t0` (globaltimer)."""
    _mdf._asm(
        None,
        [_mdf._i64(t0, loc, ip)],
        "{\n\t.reg .b64 t;\n\t.reg .pred q;\n\tmov.u64 t, %globaltimer;\n\tsub.u64 t, t, $0;\n\t"
        f"setp.gt.u64 q, t, {int(spin_ns)};\n\t@q trap;\n\t}}",
        "l,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_v2_rlx(addr: Int64, w0: Int32, w1: Int32, *, loc=None, ip=None) -> None:
    _mdf._asm(
        None,
        [_mdf._i64(addr, loc, ip), _mdf._i32(w0, loc, ip), _mdf._i32(w1, loc, ip)],
        "st.relaxed.gpu.global.v2.b32 [$0], {$1, $2};",
        "l,r,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _clean(w, *, loc=None, ip=None):
    """`w` with every 16-bit half equal to 0x8000 (the marker) as 0x0000."""
    return Int32(
        _mdf._asm(
            _mdf.T.i32(),
            [_mdf._i32(w, loc, ip)],
            "{\n\t.reg .b32 l, h;\n\t.reg .pred p;\n\t"
            "and.b32 l, $1, 0x0000FFFF;\n\tsetp.eq.u32 p, l, 0x00008000;\n\tselp.b32 l, 0, l, p;\n\t"
            "and.b32 h, $1, 0xFFFF0000;\n\tsetp.eq.u32 p, h, 0x80000000;\n\tselp.b32 h, 0, h, p;\n\t"
            "or.b32 $0, l, h;\n\t}",
            "=r,r",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _marker(w0, w1, w2, w3, *, loc=None, ip=None):
    """1 when any 16-bit half of the four words is the marker (the vector is not ready), else 0."""
    body = ["{", ".reg .b32 t;", ".reg .pred p, q;", "mov.b32 $0, 0;"]
    for i in range(1, 5):
        body += [
            f"and.b32 t, ${i}, 0x0000FFFF;",
            "setp.eq.u32 p, t, 0x00008000;",
            f"and.b32 t, ${i}, 0xFFFF0000;",
            "setp.eq.u32 q, t, 0x80000000;",
            "or.pred p, p, q;",
            "@p mov.b32 $0, 1;",
        ]
    body.append("}")
    return Int32(
        _mdf._asm(
            _mdf.T.i32(),
            [_mdf._i32(w, loc, ip) for w in (w0, w1, w2, w3)],
            "\n\t".join(body),
            "=r,r,r,r,r",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl(x, src, *, loc=None, ip=None):
    return Int32(
        _mdf._asm(
            _mdf.T.i32(),
            [_mdf._i32(x, loc, ip), _mdf._i32(src, loc, ip)],
            "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=r,r,r",
            True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _rank1(addr: Int64, take: Int32, *, loc=None, ip=None):
    """P': the old count at `addr` after adding 1 (`atom.global.add`, relaxed gpu scope) when `take` != 0, else -1."""
    return Int32(
        _mdf._asm(
            _mdf.T.i32(),
            [_mdf._i64(addr, loc, ip), _mdf._i32(take, loc, ip)],
            "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, $2, 0;\n\t@p atom.global.add.u32 $0, [$1], 1;\n\t"
            "@!p mov.b32 $0, -1;\n\t}",
            "=r,l,r",
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _ranks(w0, w1, w2, w3, kk, cslot, NL: cutlass.Constexpr, ROFF: cutlass.Constexpr):
    """P': the 4 picks `4 kk + j` of a routing vector (packed ids): for a pick of this rank's local experts
    [ROFF, ROFF + NL), its rank inside the expert (one atomic on the launch's count `cslot[e]`) as e << 16 | rank,
    else -1. Slots past the 10 picks are -1."""
    ws_ = (w0, w1, w2, w3)
    out = []
    for j in cutlass.range_constexpr(4):
        w = ws_[j]
        e = (w >> Int32(16)) - Int32(ROFF)
        ok = _mdf._sel_lt(kk * Int32(4) + Int32(j), Int32(10), _mdf._sel_lt(e, Int32(NL), Int32(1), Int32(0)), Int32(0))
        r = _rank1(cslot + Int64(e) * Int64(4), ok)
        out.append(_mdf._sel_lt(r, Int32(65536), (e << Int32(16)) | r, Int32(-1)))
    return out


@cute.jit
def _st_ranks(erk_ptr, tw_ptr, orow, kk, w0, w1, w2, w3, r):
    """P': the picks' e << 16 | rank words into `erk` (int32 [G, 10]) and their bf16 weights into `tw` (bf16
    [G, 10]) at row `orow` (lane kk: picks 4 kk .. 4 kk + 3, 2 for kk 2)."""
    _st_row(erk_ptr + orow * Int64(40) + Int64(kk) * Int64(16), kk, r[0], r[1], r[2], r[3], True)
    a = tw_ptr + orow * Int64(20) + Int64(kk) * Int64(8)
    _mdf._st_b32(a, (w0 & Int32(65535)) | (w1 << Int32(16)))
    if kk < Int32(2):
        _mdf._st_b32(a + Int64(4), (w2 & Int32(65535)) | (w3 << Int32(16)))


@cute.jit
def _routing_words(sel, w, lane, PACKED: cutlass.Constexpr = False):
    """The 4 words of routing vector `lane` (meaningful in lanes 0..2; every lane of the warp calls
    it): 16-bit slot `s` holds the expert of pick `s` (s < 10), the weight bits of pick `s - 10`
    (s < 20), else 0; word `j` = slot `2 j` | slot `2 j + 1` << 16 of the vector's 8."""
    ids16 = sel & Int32(65535)
    w16 = w & Int32(65535)
    words = []
    if const_expr(PACKED):
        for j in cutlass.range_constexpr(4):
            wi = lane * Int32(4) + Int32(j)
            word = (_shfl(ids16, wi) << Int32(16)) | (_shfl(w16, wi) & Int32(65535))
            words.append(_mdf._sel_lt(wi, Int32(10), word, Int32(0)))
        return words[0], words[1], words[2], words[3]
    for j in cutlass.range_constexpr(4):
        half = []
        for h in cutlass.range_constexpr(2):
            slot = lane * Int32(8) + Int32(2 * j + h)
            a = _shfl(ids16, slot)
            b = _shfl(w16, slot - Int32(10))
            half.append(
                _mdf._sel_lt(slot, Int32(10), a, _mdf._sel_lt(slot, Int32(20), b, Int32(0)))
            )
        words.append(half[0] | (half[1] << Int32(16)))
    return words[0], words[1], words[2], words[3]


@cute.jit
def _st_row(addr, kk, w0, w1, w2, w3, IDS40: cutlass.Constexpr, RLX: cutlass.Constexpr = False):
    """One 16-byte vector at `addr`; `IDS40`: vector `kk` of a 40-byte packed-ids row (8-byte stores, the
    third vector's zero words dropped); `RLX` (FX): those stores relaxed at gpu scope (the FX front polls them)."""
    if const_expr(IDS40 and RLX):
        _st_v2_rlx(addr, w0, w1)
        if kk < Int32(2):
            _st_v2_rlx(addr + Int64(8), w2, w3)
    elif const_expr(IDS40):
        _mdf._st_v2(addr, w0, w1)
        if kk < Int32(2):
            _mdf._st_v2(addr + Int64(8), w2, w3)
    else:
        _mdf._st_v4(addr, w0, w1, w2, w3)


@cute.jit
def _poll_from(local, offset, first, SPIN_NS: cutlass.Constexpr = 0):
    """The vector at `offset` (int32 lanes) of this rank's slot once no 16-bit lane holds the
    marker, from the already-issued load `first`. `SPIN_NS` > 0 (FX): trap after that many ns of polling."""
    values = first
    if const_expr(SPIN_NS > 0):
        t0 = _gtimer()
        while _marker(values[0], values[1], values[2], values[3]) != Int32(0):
            values = local.load(offset, 4, alignment=_ALIGN, is_volatile=True)
            _bound(t0, SPIN_NS)
    else:
        while _marker(values[0], values[1], values[2], values[3]) != Int32(0):
            values = local.load(offset, 4, alignment=_ALIGN, is_volatile=True)
    copy = cutlass.Array(cutlass.Int32, 4, alignment=_ALIGN)
    for lane in cutlass.range_constexpr(4):
        copy[lane] = values[lane]
    return copy


@cute.jit
def _receive(
    local,
    nz_vec,
    ping_base,
    ws,
    off,
    out_ptr,
    out_row_bytes: cutlass.Constexpr,
    out_col,
    rows,
    row,
    WORLD_SIZE: cutlass.Constexpr,
    PEER_ORDER: cutlass.Constexpr,
    kk=0,
    IDS40: cutlass.Constexpr = False,
    SPIN_NS: cutlass.Constexpr = 0,
):
    """Vector `off` of every peer's region: every first load issued before any wait, each taken,
    re-armed and stored at byte `out_col` of that peer's row of `out_ptr`. `SPIN_NS` > 0 (FX): bounded polls,
    and a packed-ids row (`IDS40`) is stored with relaxed gpu-scope stores."""
    first = []
    for k in cutlass.range_constexpr(1, WORLD_SIZE):
        first.append(
            local.load(
                ping_base + Int64(PEER_ORDER[k]) * ws + off, 4, alignment=_ALIGN, is_volatile=True
            )
        )
    for k in cutlass.range_constexpr(1, WORLD_SIZE):
        o = ping_base + Int64(PEER_ORDER[k]) * ws + off
        got = _poll_from(local, o, first[k - 1], SPIN_NS)
        local.store(nz_vec[0:4, cutlass.align(_ALIGN)], o, 4, alignment=_ALIGN, is_volatile=True)
        orow = Int64(PEER_ORDER[k]) * Int64(rows) + Int64(row)
        _st_row(out_ptr + orow * Int64(out_row_bytes) + out_col, kk, got[0], got[1], got[2], got[3], IDS40,
                SPIN_NS > 0)


@cute.jit
def _receive_rk(
    local,
    nz_vec,
    ping_base,
    ws,
    off,
    out_ptr,
    out_col,
    rows,
    row,
    kk,
    o0,
    o1,
    o2,
    o3,
    cslot,
    erk_ptr,
    tw_ptr,
    WORLD_SIZE: cutlass.Constexpr,
    PEER_ORDER: cutlass.Constexpr,
    NL: cutlass.Constexpr,
    ROFF: cutlass.Constexpr,
):
    """`_receive` of routing vector `kk` (packed ids, 40-byte rows) with P' ranks: the own row's picks are ranked
    first (its words `o0..o3` are in registers), then each peer's as soon as its vector is taken; the rank words and
    weights are stored after every atomic is issued."""
    first = []
    for k in cutlass.range_constexpr(1, WORLD_SIZE):
        first.append(
            local.load(
                ping_base + Int64(PEER_ORDER[k]) * ws + off, 4, alignment=_ALIGN, is_volatile=True
            )
        )
    r_own = _ranks(o0, o1, o2, o3, kk, cslot, NL, ROFF)
    got_all = []
    r_all = []
    for k in cutlass.range_constexpr(1, WORLD_SIZE):
        o = ping_base + Int64(PEER_ORDER[k]) * ws + off
        got = _poll_from(local, o, first[k - 1])
        local.store(nz_vec[0:4, cutlass.align(_ALIGN)], o, 4, alignment=_ALIGN, is_volatile=True)
        orow = Int64(PEER_ORDER[k]) * Int64(rows) + Int64(row)
        _st_row(out_ptr + orow * Int64(40) + out_col, kk, got[0], got[1], got[2], got[3], True)
        got_all.append(got)
        r_all.append(_ranks(got[0], got[1], got[2], got[3], kk, cslot, NL, ROFF))
    _st_ranks(erk_ptr, tw_ptr, Int64(PEER_ORDER[0]) * Int64(rows) + Int64(row), kk, o0, o1, o2, o3, r_own)
    for k in cutlass.range_constexpr(1, WORLD_SIZE):
        got = got_all[k - 1]
        _st_ranks(erk_ptr, tw_ptr, Int64(PEER_ORDER[k]) * Int64(rows) + Int64(row), kk, got[0], got[1], got[2],
                  got[3], r_all[k - 1])


@cute.kernel
def _pack_kernel(
    x_ptr: Int64,
    a_stride: Int32,
    lg_ptr: Int64,
    gs_ptr: Int64,
    xq_ptr: Int64,
    xsf_ptr: Int64,
    lgo_ptr: Int64,
    erk_ptr: Int64,
    tw_ptr: Int64,
    cnt_ptr: Int64,
    buffers: list[cute.Tensor],
    signal_state: cute.Tensor,
    launch_index: Int32,
    rows: Int32,
    LOCAL_RANK: cutlass.Constexpr[int],
    WORLD_SIZE: cutlass.Constexpr[int],
    PEER_ORDER: cutlass.Constexpr[tuple[int, ...]],
    HIDDEN: cutlass.Constexpr[int],
    EXPERTS: cutlass.Constexpr[int],
    OWNK: cutlass.Constexpr[bool],
    PACKED: cutlass.Constexpr[bool],
    PDL: cutlass.Constexpr[bool] = False,
    PX: cutlass.Constexpr[bool] = False,
    NL: cutlass.Constexpr[int] = 0,
    ROFF: cutlass.Constexpr[int] = 0,
    FXNS: cutlass.Constexpr[int] = 0,
):
    """One CTA a row: warps [0, s0 / 32) code units (thread u < H / 32), then scale receivers,
    then logit units (E / 8 lanes), or with `OWNK` one routing warp (its lanes 0..2 the routing
    units); the other lanes only re-arm."""
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    grid_x, _, _ = cute.arch.grid_dim()
    bdim, _, _ = cute.arch.block_dim()
    # The routing front behind it may be scheduled now; its own wait holds it until this grid has
    # completed. Without PDL this grid is no PDL launch: everything before it has completed.
    cute.arch.griddepcontrol_launch_dependents()
    if const_expr(PDL and not PX):
        # Every CTA of this grid is resident (the release above counts them all); nothing is read
        # before the predecessor has completed.
        cute.arch.griddepcontrol_wait()
    cv: cutlass.Constexpr = HIDDEN // 32
    sv: cutlass.Constexpr = HIDDEN // 256
    lv: cutlass.Constexpr = 3 if OWNK else EXPERTS // 8
    vpr: cutlass.Constexpr = HIDDEN // 32 + HIDDEN // 256 + lv
    s0: cutlass.Constexpr = -(-cv // 32) * 32
    l0: cutlass.Constexpr = s0 + -(-sv // 32) * 32
    buffer_arrays = [cutlass.make_array_view(buffer) for buffer in buffers]
    local = buffer_arrays[LOCAL_RANK]
    ws = Int64(cute.size(buffers[0], mode=[2]))
    state_signal_ptr = (signal_state.iterator + Int64(_rt._SIGNAL_VALUE_INDEX)).llvm_ptr
    signal_i64 = Int64(
        cute.arch.load(state_signal_ptr, Int32, sem="relaxed", scope="gpu") + launch_index
    )
    ping_slot = signal_i64 % _PING_PONG
    clear_slot = (signal_i64 + Int64(_rt._CLEAR_AHEAD)) % _PING_PONG
    ping_base = Int64(ping_slot) * Int64(WORLD_SIZE) * ws
    clear_base = Int64(clear_slot) * Int64(WORLD_SIZE) * ws
    nz_vec = cutlass.Array(cutlass.Int32, 4, alignment=_ALIGN)
    for lane in cutlass.range_constexpr(4):
        nz_vec[lane] = Int32(_NZ_WORD)
    gs = _mdf._ld_f32(gs_ptr)
    row = bidx
    u = tidx
    lane_id = tidx % Int32(32)
    rbase = Int64(row) * Int64(vpr * 4)
    own_row = Int64(LOCAL_RANK) * Int64(rows) + Int64(row)
    mine = ping_base + Int64(LOCAL_RANK) * ws
    # The payload first: its loads and quantization overlap the slot-count load.
    c0 = Int32(0)
    c1 = Int32(0)
    c2 = Int32(0)
    c3 = Int32(0)
    s16 = Int32(0)
    if u < Int32(cv):
        src = x_ptr + (Int64(row) * Int64(a_stride) + Int64(u) * Int64(32)) * Int64(2)
        a0, a1, a2, a3 = _ld_x(src, PX)
        a4, a5, a6, a7 = _ld_x(src + Int64(16), PX)
        e0, e1, e2, e3 = _ld_x(src + Int64(32), PX)
        e4, e5, e6, e7 = _ld_x(src + Int64(48), PX)
        # The route front quantizes the gathered rows, whose -0.0 lanes travel as +0.0.
        lo0, hi0, sf0 = _mdf._nvfp4_block(
            _clean(a0),
            _clean(a1),
            _clean(a2),
            _clean(a3),
            _clean(a4),
            _clean(a5),
            _clean(a6),
            _clean(a7),
            gs,
        )
        lo1, hi1, sf1 = _mdf._nvfp4_block(
            _clean(e0),
            _clean(e1),
            _clean(e2),
            _clean(e3),
            _clean(e4),
            _clean(e5),
            _clean(e6),
            _clean(e7),
            gs,
        )
        c0 = _clean(lo0)
        c1 = _clean(hi0)
        c2 = _clean(lo1)
        c3 = _clean(hi1)
        s16 = sf0 | (sf1 << Int32(8))
    elif (u >= Int32(l0)) & (u < Int32(l0 + (32 if OWNK else lv))):
        if const_expr(PX):
            # PX: the router's logits (the predecessor's output) only after the grid-dependency wait; these
            # threads are the grid's waiters, so it completes only after the router has.
            cute.arch.griddepcontrol_wait()
        if const_expr(OWNK):
            # The whole warp routes the owner's row over its sanitized logits (16 a lane).
            src = lg_ptr + (Int64(row) * Int64(EXPERTS) + Int64(lane_id) * Int64(16)) * Int64(2)
            m0, m1, m2, m3 = _mdf._ld_v4(src)
            m4, m5, m6, m7 = _mdf._ld_v4(src + Int64(16))
            packed = tuple(_clean(m) for m in (m0, m1, m2, m3, m4, m5, m6, m7))
            sel, w = _mrf.route_one_token(packed, lane_id, 10)
            c0, c1, c2, c3 = _routing_words(sel, w, lane_id, PACKED)
        else:
            m0, m1, m2, m3 = _mdf._ld_v4(
                lg_ptr + (Int64(row) * Int64(EXPERTS) + Int64(u - Int32(l0)) * Int64(8)) * Int64(2)
            )
            c0 = _clean(m0)
            c1 = _clean(m1)
            c2 = _clean(m2)
            c3 = _clean(m3)
    # The scale vector of an 8-lane group (every lane takes part; non-code lanes hold 0).
    g = lane_id - lane_id % Int32(8)
    q0 = _shfl(s16, g) | (_shfl(s16, g + Int32(1)) << Int32(16))
    q1 = _shfl(s16, g + Int32(2)) | (_shfl(s16, g + Int32(3)) << Int32(16))
    q2 = _shfl(s16, g + Int32(4)) | (_shfl(s16, g + Int32(5)) << Int32(16))
    q3 = _shfl(s16, g + Int32(6)) | (_shfl(s16, g + Int32(7)) << Int32(16))
    # Re-arm the previous launch's slot (`_rt._CLEAR_AHEAD`), as the host-index gather does: every
    # launch of the workspace must re-arm the same slot.
    clear_count_ptr = (
        signal_state.iterator + Int64(_rt._SIGNAL_SLOT_COUNTS_INDEX) + Int64(clear_slot)
    ).llvm_ptr
    clear_vectors = cute.arch.load(clear_count_ptr, Int32, sem="relaxed", scope="gpu")
    clear_vector_idx = bidx * bdim + tidx
    clear_stride = grid_x * bdim
    while clear_vector_idx < clear_vectors:
        for source_rank in cutlass.range_constexpr(WORLD_SIZE):
            if source_rank != LOCAL_RANK:
                local.store(
                    nz_vec[0:4, cutlass.align(_ALIGN)],
                    clear_base + Int64(source_rank) * ws + Int64(clear_vector_idx) * Int64(4),
                    4,
                    alignment=_ALIGN,
                    is_volatile=True,
                )
        clear_vector_idx = clear_vector_idx + clear_stride
    if const_expr(NL > 0):
        # P': the counts of the slot this launch re-arms (D3 also zeroes the slot it read when it exits).
        ci = bidx * bdim + tidx
        if ci < Int32(NL):
            _mdf._st_b32(cnt_ptr + (Int64(clear_slot) * Int64(NL) + Int64(ci)) * Int64(4), Int32(0))

    if u < Int32(cv):
        code = cutlass.Array(cutlass.Int32, 4, alignment=_ALIGN)
        code[0] = c0
        code[1] = c1
        code[2] = c2
        code[3] = c3
        for k in cutlass.range_constexpr(1, WORLD_SIZE):
            buffer_arrays[PEER_ORDER[k]].store(
                code[0:4, cutlass.align(_ALIGN)],
                mine + rbase + Int64(u) * Int64(4),
                4,
                alignment=_ALIGN,
                is_volatile=True,
            )
        if u % Int32(8) == Int32(0):
            sc = cutlass.Array(cutlass.Int32, 4, alignment=_ALIGN)
            sc[0] = q0
            sc[1] = q1
            sc[2] = q2
            sc[3] = q3
            off_s = rbase + (Int64(cv) + Int64(u // Int32(8))) * Int64(4)
            for k in cutlass.range_constexpr(1, WORLD_SIZE):
                buffer_arrays[PEER_ORDER[k]].store(
                    sc[0:4, cutlass.align(_ALIGN)],
                    mine + off_s,
                    4,
                    alignment=_ALIGN,
                    is_volatile=True,
                )
            _mdf._st_v4(
                xsf_ptr + own_row * Int64(HIDDEN // 16) + Int64(u // Int32(8)) * Int64(16),
                q0,
                q1,
                q2,
                q3,
            )
        _mdf._st_v4(xq_ptr + own_row * Int64(HIDDEN // 2) + Int64(u) * Int64(16), c0, c1, c2, c3)
        _receive(
            local,
            nz_vec,
            ping_base,
            ws,
            rbase + Int64(u) * Int64(4),
            xq_ptr,
            HIDDEN // 2,
            Int64(u) * Int64(16),
            rows,
            row,
            WORLD_SIZE,
            PEER_ORDER,
            0,
            False,
            FXNS,
        )
    elif (u >= Int32(s0)) & (u < Int32(s0 + sv)):
        j = u - Int32(s0)
        _receive(
            local,
            nz_vec,
            ping_base,
            ws,
            rbase + (Int64(cv) + Int64(j)) * Int64(4),
            xsf_ptr,
            HIDDEN // 16,
            Int64(j) * Int64(16),
            rows,
            row,
            WORLD_SIZE,
            PEER_ORDER,
            0,
            False,
            FXNS,
        )
    elif (u >= Int32(l0)) & (u < Int32(l0 + lv)):
        kk = u - Int32(l0)
        lgv = cutlass.Array(cutlass.Int32, 4, alignment=_ALIGN)
        lgv[0] = c0
        lgv[1] = c1
        lgv[2] = c2
        lgv[3] = c3
        off_l = rbase + (Int64(cv + sv) + Int64(kk)) * Int64(4)
        for k in cutlass.range_constexpr(1, WORLD_SIZE):
            buffer_arrays[PEER_ORDER[k]].store(
                lgv[0:4, cutlass.align(_ALIGN)], mine + off_l, 4, alignment=_ALIGN, is_volatile=True
            )
        # 16-bit lanes a row of the third output: the logits, or with OWNK the routing slots
        out_lanes: cutlass.Constexpr = (20 if PACKED else _mrf.IDS_ROW_SLOTS) if OWNK else EXPERTS
        _st_row(
            lgo_ptr + (own_row * Int64(out_lanes) + Int64(kk) * Int64(8)) * Int64(2),
            kk, c0, c1, c2, c3, OWNK and PACKED, FXNS > 0,
        )
        if const_expr(NL > 0):
            _receive_rk(
                local,
                nz_vec,
                ping_base,
                ws,
                off_l,
                lgo_ptr,
                Int64(kk) * Int64(16),
                rows,
                row,
                kk,
                c0,
                c1,
                c2,
                c3,
                cnt_ptr + Int64(ping_slot) * Int64(NL * 4),
                erk_ptr,
                tw_ptr,
                WORLD_SIZE,
                PEER_ORDER,
                NL,
                ROFF,
            )
        else:
            _receive(
                local,
                nz_vec,
                ping_base,
                ws,
                off_l,
                lgo_ptr,
                out_lanes * 2,
                Int64(kk) * Int64(16),
                rows,
                row,
                WORLD_SIZE,
                PEER_ORDER,
                kk,
                OWNK and PACKED,
                FXNS,
            )
    # Every vector was re-armed by its reader: the slot's count is 0 (CTA 0, a plain store).
    if bidx + tidx == 0:
        slot_count_ptr = (
            signal_state.iterator + Int64(_rt._SIGNAL_SLOT_COUNTS_INDEX) + Int64(ping_slot)
        ).llvm_ptr
        cute.arch.store(slot_count_ptr, Int32(0), sem="relaxed", scope="gpu")
        if const_expr(NL > 0):
            _mdf._st_b32(cnt_ptr + Int64(3 * NL * 4), Int32(ping_slot))


def threads(hidden: int, experts: int, ownk: bool = False) -> int:
    """Threads a CTA: whole warps of code units, scale receivers and logit units (`ownk`: one
    routing warp)."""
    tail = 1 if ownk else -(-(experts // 8) // 32)
    return (-(-(hidden // 32) // 32) + -(-(hidden // 256) // 32) + tail) * 32


@cute.jit
def _pack_launch(
    x_ptr: Int64,
    a_stride: Int32,
    lg_ptr: Int64,
    gs_ptr: Int64,
    xq_ptr: Int64,
    xsf_ptr: Int64,
    lgo_ptr: Int64,
    erk_ptr: Int64,
    tw_ptr: Int64,
    cnt_ptr: Int64,
    buffers: list[cute.Tensor],
    signal_state: cute.Tensor,
    launch_index: Int32,
    rows: Int32,
    stream: cuda.CUstream,
    LOCAL_RANK: cutlass.Constexpr[int],
    WORLD_SIZE: cutlass.Constexpr[int],
    PEER_ORDER: cutlass.Constexpr[tuple[int, ...]],
    HIDDEN: cutlass.Constexpr[int],
    EXPERTS: cutlass.Constexpr[int],
    OWNK: cutlass.Constexpr[bool],
    PACKED: cutlass.Constexpr[bool],
    PDL: cutlass.Constexpr[bool] = False,
    PX: cutlass.Constexpr[bool] = False,
    NL: cutlass.Constexpr[int] = 0,
    ROFF: cutlass.Constexpr[int] = 0,
    FXNS: cutlass.Constexpr[int] = 0,
) -> None:
    _pack_kernel(
        x_ptr,
        a_stride,
        lg_ptr,
        gs_ptr,
        xq_ptr,
        xsf_ptr,
        lgo_ptr,
        erk_ptr,
        tw_ptr,
        cnt_ptr,
        buffers,
        signal_state,
        launch_index,
        rows,
        LOCAL_RANK,
        WORLD_SIZE,
        PEER_ORDER,
        HIDDEN,
        EXPERTS,
        OWNK,
        PACKED,
        PDL,
        PX,
        NL,
        ROFF,
        FXNS,
    ).launch(grid=(rows, 1, 1), block=(threads(HIDDEN, EXPERTS, OWNK), 1, 1), stream=stream, use_pdl=PDL)


_COMPILED: dict = {}
#: P': lg data_ptr -> (erk, tw, cnt) of the last ranked launch that wrote that routing (read by the D3 route call)
RANKED: dict = {}


def transported_codes(codes: torch.Tensor) -> torch.Tensor:
    """NVFP4 `codes` (uint8, an even byte count a row) as the gather delivers them: a 16-bit half
    equal to the transport's marker 0x8000 (three E2M1 +0 nibbles, then a -0 nibble) arrives as
    0x0000, the same four zeros. Every other byte is unchanged."""
    halves = codes.contiguous().view(torch.int16)
    clean = torch.where(halves == _rt._NEG_ZERO, torch.zeros_like(halves), halves)
    return clean.view(torch.uint8).view(codes.shape)


def fx_buffer(trip) -> torch.Tensor:
    """FX: the group's persistent packed-ids buffer int32 [W max_rows, 10], every word the marker (one per workspace;
    every FX pack of it writes here, and each layer's FX front re-arms what it took before the next pack runs)."""
    key = (trip.buffer.device.index, trip.world * trip.max_rows)
    buf = _FX_LG.get(key)
    if buf is None:
        buf = torch.full((trip.world * trip.max_rows, 10), _NZ_WORD, dtype=torch.int32, device=trip.buffer.device)
        _FX_LG[key] = buf
        FX_PTRS.add(buf.data_ptr())
    return buf


def vectors_a_row(hidden: int, experts: int, ownk: bool = False) -> int:
    """16-byte vectors a row travels as."""
    return hidden // 32 + hidden // 256 + (3 if ownk else experts // 8)


class PackGather:
    """The packed gather over a host-index `dep_lamport_round_trip.DepRoundTrip` (`trip`), compiled
    for this rank at `hidden` / `experts` (`ownk`: rows carry their owner's routing). Rank-local to
    build; outside graph capture."""

    def __init__(self, trip, hidden: int, experts: int, ownk: bool = False, packed: bool = True,
                 pdl: bool = _PDL, px: bool = False, ranks: tuple | None = None, fx: int = 0) -> None:
        assert trip.steps is not None, "the packed gather serves the host-index workspace"
        assert hidden % 256 == 0 and experts % 8 == 0, (hidden, experts)
        assert not ownk or experts == 512, "the owner's top-k is the route front's (512 experts)"
        self.trip, self.hidden, self.experts, self.ownk = trip, hidden, experts, bool(ownk)
        self.packed = bool(packed) and self.ownk
        self.vpr = vectors_a_row(hidden, experts, ownk)
        dev = trip.buffer.device.index
        self.pdl = bool(pdl)
        self.px = bool(px)
        assert not self.px or self.pdl, "PX is a PDL launch"
        # P' (`ranks` = (local experts, first local expert)): each pick of this rank's experts takes its rank inside
        # the expert from an atomic count; D3's route mode builds its tables from these ranks (no route front).
        self.nl, self.roff = ranks if ranks is not None else (0, 0)
        assert not self.nl or (self.packed and 0 < self.nl <= 256 and self.roff % self.nl == 0), ranks
        # FX (`fx` = the poll bound in ns): packed ids into the armed persistent buffer, read only by the FX front
        self.fx = int(fx)
        assert not self.fx or (self.packed and not self.nl), "FX takes the packed (unranked) owner routing"
        key = (trip.rank, trip.world, dev, hidden, experts, self.ownk, self.packed) + ((True,) if self.pdl else ()) + (
            ("px",) if self.px else ()) + ((("rk", self.nl, self.roff),) if self.nl else ()) + (
            (("fx", self.fx),) if self.fx else ())
        fn = _COMPILED.get(key)
        if fn is None:
            cutlass.cuda.initialize_cuda_context(dev)
            numel = cute.sym_int32(divisibility=4)
            fake_buffers = [
                make_fake_compact_tensor(
                    cutlass.Int32,
                    (_PING_PONG, trip.world, numel),
                    stride_order=(2, 1, 0),
                    assumed_align=_ALIGN,
                )
                for _ in range(trip.world)
            ]
            fake_state = make_fake_compact_tensor(
                cutlass.Int32, (_rt._SIGNAL_STATE_SIZE,), assumed_align=_rt._STATE_ALIGN
            )
            z, zi = Int64(0), Int32(0)
            order = tuple((trip.rank + k) % trip.world for k in range(trip.world))
            fn = cute.compile(
                _pack_launch,
                z,
                zi,
                z,
                z,
                z,
                z,
                z,
                z,
                z,
                z,
                fake_buffers,
                fake_state,
                zi,
                zi,
                make_fake_stream(),
                trip.rank,
                trip.world,
                order,
                hidden,
                experts,
                self.ownk,
                self.packed,
                self.pdl,
                self.px,
                self.nl,
                self.roff,
                self.fx,
                options="--enable-tvm-ffi",
            )
            _COMPILED[key] = fn
        self.fn = fn
        self.buffers = [b.view(torch.int32) for b in trip.peer_buffers]
        # P': [3 slots, nl] int32 counts + the launch's slot word (read by D3), zeroed once here; each launch re-arms
        # the slot it clears ahead, and D3 zeroes the slot it read
        self.cnt = torch.zeros(3 * self.nl + 4, dtype=torch.int32, device=trip.buffer.device) if self.nl else None
        self.lg_fx = fx_buffer(trip) if self.fx else None

    def takes(self, rows: int, x: torch.Tensor) -> bool:
        """Every rank answers the same for the group's rows: in the workspace, bf16 `[R, H]` rows."""
        trip = self.trip
        return (
            1 <= rows <= trip.max_rows
            and rows * self.vpr * 8 <= int(trip.buffer.shape[2])
            and x.dtype is torch.bfloat16
            and tuple(x.shape) == (rows, self.hidden)
            and x.stride(1) == 1
            and x.stride(0) % 8 == 0
            and x.data_ptr() % 16 == 0
        )

    def __call__(self, x: torch.Tensor, logits: torch.Tensor, global_scale: torch.Tensor):
        trip = self.trip
        rows, w, dev = x.shape[0], trip.world, x.device
        xq = torch.empty((w * rows, self.hidden // 2), dtype=torch.uint8, device=dev)
        xsf = torch.empty((w * rows, self.hidden // 16), dtype=torch.uint8, device=dev)
        if self.fx:
            if FX_PENDING[0] is not None:
                FX_PENDING[0].fill_(_NZ_WORD)
                if not _FX_WARNED:
                    _FX_WARNED.append(1)
                    import logging

                    logging.getLogger(__name__).warning("FX ids of an earlier pack were not consumed: re-armed")
            lg = self.lg_fx[: w * rows]
            FX_PENDING[0] = lg
        elif self.packed:
            lg = torch.empty((w * rows, 10), dtype=torch.int32, device=dev)
        elif self.ownk:
            lg = torch.empty((w * rows, _mrf.IDS_ROW_SLOTS), dtype=torch.int16, device=dev)
        else:
            lg = torch.empty((w * rows, self.experts), dtype=torch.bfloat16, device=dev)
        erk = tw = None
        RANKED.clear()  # only this launch's routing may be taken as ranked (an unranked lg can reuse a stale address)
        if self.nl:  # erk: e << 16 | rank of each local pick, else -1 (4 words of padding for D3's 16-byte copies)
            erk = torch.empty(w * rows * 10 + 4, dtype=torch.int32, device=dev)
            tw = torch.empty((w * rows, 10), dtype=torch.bfloat16, device=dev)
            RANKED[lg.data_ptr()] = (erk, tw, self.cnt)
        stream = _raw_stream(dev.index)
        index = trip.steps.next(trip, stream)
        self.fn(
            x.data_ptr(),
            x.stride(0),
            logits.data_ptr(),
            global_scale.data_ptr(),
            xq.data_ptr(),
            xsf.data_ptr(),
            lg.data_ptr(),
            0 if erk is None else erk.data_ptr(),
            0 if tw is None else tw.data_ptr(),
            0 if self.cnt is None else self.cnt.data_ptr(),
            self.buffers,
            trip.state,
            0 if index is None else index,
            rows,
            stream,
        )
        if index is None:
            trip.advance(1, stream)
        return xq, xsf, lg


def reference(xs_in_rank_order, logits_in_rank_order, global_scale, quantize, ownk=False):
    """Every rank's rows / logits in rank order -> what `PackGather` returns: `quantize` (fp4_quantize,
    linear scales) of the sanitized gathered rows with codes as the transport delivers them, and the
    sanitized logits, or with `ownk` the packed top-10 Renormalize routing of them (FlashInfer form)."""
    rows = torch.cat([_rt._sanitized(x) for x in xs_in_rank_order])
    xq, xsf = quantize(rows, global_scale)
    lg = torch.cat([_rt._sanitized(g) for g in logits_in_rank_order])
    if ownk:
        lg = packed_routing(lg)
    return transported_codes(xq.view(torch.uint8)), xsf.reshape(rows.shape[0], -1).view(torch.uint8), lg


def packed_routing(lg, top_k: int = 10):
    """Top-10 by (bf16 value, smaller expert on ties) and the softmax over them, bf16, packed id << 16 | bits.
    Reference only: the kernel's exp is `ex2.approx`, so a weight may differ by one bf16 ulp."""
    v, i = torch.sort(lg.float(), dim=-1, descending=True, stable=True)  # ties: smaller expert first, as the kernel
    v, i = v[:, :top_k], i[:, :top_k]
    w = torch.softmax(v, dim=-1).to(torch.bfloat16).view(torch.int16).int() & 65535
    return (i.int() << 16) | w
