# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sparse MLA for pairs of adjacent query tokens on Rubin."""

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8, Uint32, Uint64

from . import tensormap
from .primitives import asm
from .helpers import (
    D_NOPE,
    H,
    LOG2E,
    ROW,
    SDESC_SW64,
    SDESC_SW128,
    cvt_e4m3x2,
    ex2,
    fence_async_smem,
    gather4,
    cp_async_arrive,
    ld_global_s32_pred,
    ld_global_v4_s32,
    ld_shared_f32,
    ld_shared_u32,
    mbar_arrive,
    mbar_arrive_tx,
    mbar_wait,
    mbar_init,
    named_bar,
    st_shared_f32,
    st_shared_u32,
    st_shared_v4,
    tc_fence_after,
    tc_fence_before,
    tma_tile2d,
    tmem_alloc_exclusive,
    tmem_free_exclusive,
    tmem_ld,
    tmem_st,
    bulk_g2s,
    ld_shared_v4u,
    tmem_st_u32,
    _tree_max,
    bf16x2,
    fadd2,
    ffma2,
    ld_shared_v2f,
    named_bar_arrive,
    st_global_u32,
    sstamp_clock,
    stmatrix_t4,
    tmem_ld16x256,
    bulk_wait_read0,
    tma_store2d,
)

H = 128  # MMA rows a unit (2 tokens x 64 heads)
HT = 64  # heads a token
P_PRE, THR = 4, 4.5  # P = 2^(s - m + P_PRE) <= 2^(P_PRE + THR) = 362 < 448 (E4M3 max)
NS = 4  # 64-key KV stages
# cpa 2: a gather warp signals stage g full once its stage g - CPA_LAG + 1 copies are done
# (one arrive per warp; per-thread cp.async.mbarrier arrives serialize at ~0.9 us per stage)
CPA_LAG = 4
CP_CAP = 4
NP = 3  # P buffers
NLD = 9  # gather warps
GATHER_PARTS = 1  # issuing lanes per quad
STAGE64 = 4 * 64 * 128 + 64 * 64  # 36864: 4 latent SW128 atoms + RoPE SW64
# warps: 0-3 / 4-7 softmax warpgroups (thread = head; warps 3 and 7 hold padding rows
# 96-127 and only take part in barriers, rescales, Q copies and epilogues), 8 PV,
# 9 Q loader, 10 and 12-19 gather, 11 QK
W_SM, W_PV, W_Q, W_QK = 8, 8, 9, 11
THREADS = 32 * 20
REG_LAUNCH = 65536 // THREADS // 8 * 8  # 96
REG_SM, REG_LOW = 144, 56
assert 256 * REG_SM + 384 * REG_LOW <= THREADS * REG_LAUNCH

# shared memory (bytes). SS A tiles have M = 128 rows; only 96 are loaded and rows
# 96-127 read whatever follows (valid shared memory, padding rows of S only).
# PAIRATT2: a unit is a pair of adjacent query tokens of one request: H = 128 MMA rows
# (row = 64 x token-in-pair + head), the union of the two tokens' rows as keys, a 64-bit
# mask a subtile and token. Q latent is an SS A operand (TMEM: S 64 + O^T 512 = 576).
ATOM = H * 128  # one Q latent SW128 atom (128 rows x 128 B)
QN_BYTES = 4 * ATOM  # Q latent of a pair (pair parity: 2 buffers; epilogue staging after its last QK)
QS_BYTES = 128 * 64  # per pair: RoPE [128 x 64 B] SW64 (A of the RoPE QK MMA)
P_BYTES = H * 64
OFF_KV = 0
OFF_QN = OFF_KV + NS * STAGE64
OFF_QS = OFF_QN + 2 * QN_BYTES  # 2 x QS_BYTES (pair parity)
OFF_P = OFF_QS + 2 * QS_BYTES  # 3 x P [128 rows x 64 keys] E4M3, K-major SW64
OFF_AL = OFF_P + NP * P_BYTES  # [2 WG][2 (u // 2 parity)][128] alpha (lazy-max rescale)
OFF_FLAG = OFF_AL + 4 * H * 4
OFF_INV = OFF_FLAG + 16  # [128] out_scale / l of the pair in its epilogue
OFF_TOK0 = OFF_INV + H * 4  # pair parity 0: [2 WG][2 (l, m)][128]
OFF_TOK1 = OFF_TOK0 + 4 * H * 4
OFF_MBOX = OFF_TOK1 + 4 * H * 4  # lazy-max mailbox [2][128] f32
NSL = 2 * NS
NCR = 32
NBAR = 112
OFF_BAR = OFF_MBOX + 2 * H * 4
OFF_TMEM = OFF_BAR + NBAR * 8
OFF_GMASK = OFF_TMEM + 16  # [2 WG][2 (u // 2 parity)][4] u32: rows that grew (ballots)
OFF_NCNT = OFF_GMASK + 64
OFF_SLOT = OFF_NCNT + 4 * NCR
TKB = 2048 * 4
OFF_TKI = OFF_SLOT  # logical mode is not built here
SMEM_BYTES = (OFF_SLOT + 1023) // 1024 * 1024
BTD = 4
assert OFF_QN <= 232448 and OFF_QN % 1024 == 0
assert OFF_QS % 1024 == 0 and QS_BYTES % 1024 == 0 and ATOM % 1024 == 0 and OFF_P % 1024 == 0
assert OFF_KV % 1024 == 0 and SMEM_BYTES <= 334848 - 1024, SMEM_BYTES

# barriers (count 1 = one arrive / commit per phase, 4 = one arrive per warp of a WG)
B_SFULL, B_SFREE = 0, 2  # x2 (subtile parity = owning softmax WG; one S buffer)
B_QTM, B_QLFREE, B_OFULL, B_EPIDONE = 4, 5, 6, 7
B_QFULL, B_QREMPTY = 8, 10  # x2 (token parity)
B_OFREE = 12  # x4 (O^T block)
B_OREADY, B_PEMPTY = 16, 19  # x3 (P buffer u % 3)
B_KVFULL, B_KVEMPTY = 22, 28  # x NS
B_NFULL = B_KVEMPTY + NS  # x NCR (logical mode: count of token qi % NCR written)
B_SLFULL = B_NFULL + NCR  # x NSL (logical mode: physical rows of stage g % NSL written)
B_SLEMPTY = B_SLFULL + NSL  # x NSL (... read by every gather warp)
B_SFULL1, B_SFREE1 = B_SLEMPTY + NSL, B_SLEMPTY + NSL + 2  # x2: S keys 32-63 (qkh knob)
B_TKI = B_SFREE1 + 2  # x2 (token parity): top-k row copy landed
B_QKI = B_TKI + 2  # x8 (u % 8): QK(u) issued (pvd knob: PV(u - pvd) waits for it)
B_TKCONV, B_TKFREE = B_QKI + 8, B_QKI + 10  # x2 (token parity, tconv knob): top-k row
# converted to physical rows (Q warp) / read by every copying gather warp
# x2 (staging half, epw knob): the owner warpgroup wrote / the store warp's TMA stores read
B_EPIFULL, B_EPIFREE = B_TKFREE + 2, B_TKFREE + 4
assert B_EPIFREE + 2 <= NBAR
B_CREQ = B_SLFULL  # x NP (ca knob, tconv only: the slot ring is unused): softmax -> correction
# named barriers: 1-3 / 4-6 m handoff WG0 -> WG1 / WG1 -> WG0 (per sub-partition),
# 7-9 / 12-14 token-end l/m exchange (per sub-partition, token parity), 10 + wg
# warpgroup-wide, 15 S free (nbs knob: owning softmax WG -> QK warp)
NB_SFREE = 15
C_S, C_O = 0, 64  # S; O^T (4 blocks of 128 columns)
C_Q = 0  # unused (Q latent is in shared memory)

# instruction descriptors (dense kind::f8f6f4, E4M3 x E4M3 -> FP32, Rubin K64 bit 29)
IDESC_QK = (1 << 4) | (64 >> 3 << 17) | (128 >> 4 << 24) | (1 << 29)  # M128 N64
IDESC_PV = (1 << 4) | (H >> 3 << 17) | (128 >> 4 << 24) | (1 << 29) | (1 << 15)  # A MN


def _bar(base, i):
    return base + Uint32(OFF_BAR + 8 * i)


@asm()
def clock_read():
    return "{ .reg .b32 c; mov.u32 c, %clock; }", "~{memory}", ()


@asm()
def compiler_fence():
    return "", "~{memory}", ()


@asm()
def ld_global_v2_s32(ptr):
    return "ld.global.nc.v2.b32 {$0,$1}, [$2];", "=r,=r,l", (Int64(ptr),), (Int32,) * 2


@asm()
def st_shared_v2(addr, w0, w1):
    return ("st.shared.v2.b32 [$0], {$1,$2};", "r,r,r,~{memory}",
            (Uint32(addr), Int32(w0), Int32(w1)))


@asm(Int32, pure=False)
def redux_add_s32(v):
    return "redux.sync.add.s32 $0, $1, 0xffffffff;", "=r,r", (Int32(v),)


@asm(Uint32, pure=False)
def bar_red_or(bid, n, pred):
    """bar.red.or over the threads of a named barrier: 1 if any thread passed pred != 0."""
    code = ("{ .reg .pred p, q; setp.ne.u32 p, $3, 0; bar.red.or.pred q, $1, $2, p; "
            "selp.u32 $0, 1, 0, q; }")
    return code, "=r,r,r,r,~{memory}", (Uint32(bid), Uint32(n), Uint32(pred))


_ELECT = "elect.sync _|e, 0xffffffff; "


@asm()
def mma_ts_e(d, a_tmem, b, idesc, acc):
    code = ("{ .reg .pred p, e; " + _ELECT + "setp.ne.b32 p, $4, 0; "
            "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [$0], [$1], $2, $3, p; }")
    return code, "r,r,l,r,r,~{memory}", (Uint32(d), Uint32(a_tmem), Uint64(b),
                                          Uint32(idesc), Uint32(acc))


@asm()
def mma_ss_e(d, a, b, idesc, acc):
    code = ("{ .reg .pred p, e; " + _ELECT + "setp.ne.b32 p, $4, 0; "
            "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [$0], $1, $2, $3, p; }")
    return code, "r,l,l,r,r,~{memory}", (Uint32(d), Uint64(a), Uint64(b), Uint32(idesc),
                                          Uint32(acc))


@asm()
def mma_cb_e(d, a, b, idesc, acc, op: str):
    code = ("{ .reg .pred p, e; " + _ELECT + "setp.ne.b32 p, $4, 0; "
            f"@e tcgen05.mma.cta_group::1.kind::f8f6f4.collector::b::{op} [$0], $1, $2, $3, p; }}")
    return code, "r,l,l,r,r,~{memory}", (Uint32(d), Uint64(a), Uint64(b), Uint32(idesc),
                                          Uint32(acc))


@asm()
def bulk_wait_read2():
    return "cp.async.bulk.wait_group.read 2;", "~{memory}", ()


@asm()
def cp16(dst, src, n):
    """16 bytes global -> shared (cp.async; n = 0 zero-fills)."""
    return ("cp.async.cg.shared.global [$0], [$1], 16, $2;", "r,l,r,~{memory}",
            (Uint32(dst), Int64(src), Uint32(n)))


@asm()
def cp_commit():
    return ("cp.async.commit_group;", "~{memory}", ())


@asm()
def nanosleep(ns):
    return ("nanosleep.u32 $0;", "r,~{memory}", (Uint32(ns),))


@asm()
def cp_wait_lag():
    """Wait until at most CPA_LAG - 1 cp.async groups of this thread are pending."""
    return (f"cp.async.wait_group {CPA_LAG - 1};", "~{memory}", ())


@asm()
def cp_wait_all():
    return ("cp.async.wait_group 0;", "~{memory}", ())


@asm()
def cp_e(t, sdesc):
    """128 rows x 32 bytes from shared memory (descriptor) to tensor memory."""
    code = "{ .reg .pred e; " + _ELECT + "@e tcgen05.cp.cta_group::1.128x256b [$0], $1; }"
    return code, "r,l,~{memory}", (Uint32(t), Uint64(sdesc))


@asm()
def commit_e(bar):
    code = ("{ .reg .pred e; " + _ELECT + "@e tcgen05.commit.cta_group::1.mbarrier::arrive::one"
            ".shared::cluster.b64 [$0]; }")
    return code, "r,~{memory}", (Uint32(bar),)


@asm(Uint32)
def ballot(pred):
    code = "{ .reg .pred p; setp.ne.u32 p, $1, 0; vote.sync.ballot.b32 $0, p, 0xffffffff; }"
    return code, "=r,r", (Uint32(pred),)


@asm(Uint32)
def bfind(v):
    return "bfind.u32 $0, $1;", "=r,r", (Uint32(v),)


@asm()
def tmem_ld_o4(addr):
    """Column h of the four O^T blocks (columns addr + 96 b)."""
    code = ("tcgen05.ld.sync.aligned.32x32b.x1.b32 {$0}, [$4]; "
            "tcgen05.ld.sync.aligned.32x32b.x1.b32 {$1}, [$5]; "
            "tcgen05.ld.sync.aligned.32x32b.x1.b32 {$2}, [$6]; "
            "tcgen05.ld.sync.aligned.32x32b.x1.b32 {$3}, [$7]; "
            "tcgen05.wait::ld.sync.aligned;")
    a = Uint32(addr)
    return (code, "=f,=f,=f,=f,r,r,r,r,~{memory}",
            (a, a + Uint32(128), a + Uint32(256), a + Uint32(384)), (Float32,) * 4)


@asm()
def tmem_ld_o16(c0, c1, c2, c3):
    """Columns c0..c3 of the four O^T blocks (16 loads, one wait); duplicates allowed."""
    lds = []
    for i in range(4):
        for b in range(4):
            lds.append(f"tcgen05.ld.sync.aligned.32x32b.x1.b32 {{${4 * i + b}}}, [${16 + 4 * i + b}]; ")
    code = "".join(lds) + "tcgen05.wait::ld.sync.aligned;"
    addrs = []
    for c in (c0, c1, c2, c3):
        a = Uint32(c)
        addrs += [a, a + Uint32(128), a + Uint32(256), a + Uint32(384)]
    return code, ",".join(["=f"] * 16 + ["r"] * 16 + ["~{memory}"]), tuple(addrs), (Float32,) * 16


@asm()
def tmem_st_o4_nw(addr, v0, v1, v2, v3):
    """Column addr of the four O^T blocks, no wait (tmem_wait_st after the batch)."""
    code = ("tcgen05.st.sync.aligned.32x32b.x1.b32 [$0], {$4}; "
            "tcgen05.st.sync.aligned.32x32b.x1.b32 [$1], {$5}; "
            "tcgen05.st.sync.aligned.32x32b.x1.b32 [$2], {$6}; "
            "tcgen05.st.sync.aligned.32x32b.x1.b32 [$3], {$7}; ")
    a = Uint32(addr)
    return code, "r,r,r,r,f,f,f,f,~{memory}", (a, a + Uint32(128), a + Uint32(256),
                                               a + Uint32(384), Float32(v0), Float32(v1),
                                               Float32(v2), Float32(v3))


@asm()
def tmem_wait_st():
    return "tcgen05.wait::st.sync.aligned;", "~{memory}", ()


@asm()
def tmem_st_o4(addr, v0, v1, v2, v3):
    code = ("tcgen05.st.sync.aligned.32x32b.x1.b32 [$0], {$4}; "
            "tcgen05.st.sync.aligned.32x32b.x1.b32 [$1], {$5}; "
            "tcgen05.st.sync.aligned.32x32b.x1.b32 [$2], {$6}; "
            "tcgen05.st.sync.aligned.32x32b.x1.b32 [$3], {$7}; "
            "tcgen05.wait::st.sync.aligned;")
    a = Uint32(addr)
    return code, "r,r,r,r,f,f,f,f,~{memory}", (a, a + Uint32(128), a + Uint32(256),
                                               a + Uint32(384), Float32(v0), Float32(v1),
                                               Float32(v2), Float32(v3))


@asm()
def tmem_ld16x256x3(a0, a1, a2):
    """Three tcgen05.ld 16x256b.x4 (see sparse_mla_h5.tmem_ld16x256) under one wait."""
    regs = [",".join(f"${16 * k + i}" for i in range(16)) for k in range(3)]
    code = "".join(f"tcgen05.ld.sync.aligned.16x256b.x4.b32 {{{regs[k]}}}, [${48 + k}]; "
                   for k in range(3)) + "tcgen05.wait::ld.sync.aligned;"
    return (code, ",".join(["=f"] * 48 + ["r", "r", "r", "~{memory}"]),
            (Uint32(a0), Uint32(a1), Uint32(a2)), (Float32,) * 48)


@asm()
def tmem_ld16x256x4(a0, a1, a2, a3):
    """Four tcgen05.ld 16x256b.x4 under one wait."""
    regs = [",".join(f"${16 * k + i}" for i in range(16)) for k in range(4)]
    code = "".join(f"tcgen05.ld.sync.aligned.16x256b.x4.b32 {{{regs[k]}}}, [${64 + k}]; "
                   for k in range(4)) + "tcgen05.wait::ld.sync.aligned;"
    return (code, ",".join(["=f"] * 64 + ["r", "r", "r", "r", "~{memory}"]),
            (Uint32(a0), Uint32(a1), Uint32(a2), Uint32(a3)), (Float32,) * 64)


@asm()
def tmem_zero128(addr):
    """Zero 128 consecutive 32-bit TMEM columns of the calling warp's 32 lanes (16 x
    32x32b.x8 stores of one zero register) and wait for them."""
    z = ",".join(["$1"] * 8)
    code = "".join(f"tcgen05.st.sync.aligned.32x32b.x8.b32 [$0 + {8 * c}], {{{z}}}; " for c in range(16))
    code += "tcgen05.wait::st.sync.aligned;"
    return code, "r,r,~{memory}", (Uint32(addr), Uint32(0))


@asm()
def tmem_ld_max64(addr):
    """64 columns of this thread's TMEM lane and their maximum (tcgen05.ld.red)."""
    regs = ",".join(f"${i}" for i in range(64))
    code = (f"tcgen05.ld.red.sync.aligned.32x32b.x64.max.f32 {{{regs}}}, $64, [$65]; "
            "tcgen05.wait::ld.sync.aligned;")
    return (code, ",".join(["=f"] * 65 + ["r", "~{memory}"]), (Uint32(addr),),
            (Float32,) * 65)


@asm()
def tmem_ld_max32(addr):
    regs = ",".join(f"${i}" for i in range(32))
    code = (f"tcgen05.ld.red.sync.aligned.32x32b.x32.max.f32 {{{regs}}}, $32, [$33]; "
            "tcgen05.wait::ld.sync.aligned;")
    return (code, ",".join(["=f"] * 33 + ["r", "~{memory}"]), (Uint32(addr),),
            (Float32,) * 33)


@cute.jit
def _subs(n):
    """64-key subtiles of a row (at least one: empty rows still write zeros)."""
    t = (n + 63) // 64
    if t < 1:
        t = Int32(1)
    return t


class SparseMlaPrefillH8:
    def __init__(self, grid: int, knobs: tuple = (), topk: int = 0, physical_rows: bool = False):
        self.grid = grid
        self.physical_rows = physical_rows
        if physical_rows:
            assert topk > 0, "physical rows use the token-ahead shared top-k producer"
        # topk > 0: logical mode. ``slots`` holds the indexer's request-relative top-k
        # (width topk, < 0 invalid); the gather warps map them through the block table
        # (row = block_table[req][idx >> bs_shift] * unit_rows + idx % block size) and
        # the Q warp counts each token's valid entries (``lengths`` is unused).
        self.logical = topk > 0
        self.topk = topk
        assert topk == 0 or (topk % 64 == 0 and 128 <= topk <= 2048), topk  # lane per chunk
        knobs = tuple(knobs) + (0,) * (39 - len(knobs))
        self.sf = knobs[38]
        self.ngw = knobs[36] or 8
        self.ca = knobs[37]
        if self.ca and self.ngw > 4:
            self.ngw = 4
        self.qss = knobs[35]
        self.norescale = knobs[32]
        self.noepi = knobs[33]
        self.rb = knobs[34]
        self.skipz = knobs[28]
        self.one = knobs[29]
        self.pvs = knobs[30]
        self.nopv = knobs[31]
        (self.no_store, self.no_gather, self.no_math, self.no_mma, self.sstamp,
         self.pad, self.ssmask, self.pin, self.parts, self.gskip, self.cpa,
         self.qkh, self.lglob, self.xphys, self.pvd, self.tconv, self.ssu,
         self.epb, self.epw, self.msk, self.zf, self.pace, self.nbs, self.nex,
         self.sw, self.cpb, self.qz, self.ewslow) = knobs[:28]
        self.msk = self.msk != 9
        self.ssu = self.ssu or 16
        self.epb = self.epb != 9
        self.qz = self.qz != 9
        if self.cpa == 0:
            self.cpa = 3
        elif self.cpa == 9:
            self.cpa = 0
        if self.xphys:
            self.lglob = 1
        if not self.parts:
            self.parts = GATHER_PARTS
        if self.sstamp and not self.ssmask:
            self.ssmask = 15
        assert not (self.logical and self.cpa in (1, 2)), "cpa 1-2: physical-slot diagnostics"
        self.smem = SMEM_BYTES + (1024 if self.sstamp or self.pad else 0)
        self.sm_arrivals = 4  # S-free / O-ready arrivals per subtile (one per softmax warp)
        # cpa 3-6: KV rows by per-lane cp.async (6: with the old slot producer); cpa 3-5 and 7
        # (TMA gather4): logical mode with the shared-memory top-k slot producer
        self.ldgsts = self.cpa in (3, 4, 5, 6)
        self.prod2 = self.cpa in (3, 4, 5, 7)
        # pvd: PV(u) is issued only after QK(u + pvd) was issued (within a token), so the
        # tensor pipe runs QK(u + pvd), PV(u), QK(u + pvd + 1): with pvd 2 the PV of an
        # older subtile covers the single-S round trip (S(u) load -> QK(u + 1) issue)
        # production pvd 2 (knob 0); 9 = off (diagnostic); qkh issues QK in halves: no pvd
        self.pvd = 0 if self.qkh or self.pvd == 9 else (self.pvd or 2)
        assert self.pvd in (0, 1, 2, 3), self.pvd
        # tconv (logical mode, cp.async gather): the Q warp converts each token's top-k
        # copy in shared memory into physical rows one token ahead (all of a batch's
        # block-table loads in flight) and the gather warps read rows from it: no
        # per-stage slot ring (its register-rotated loads cost ~1 L2 round trip/stage)
        # (production: knob 0; 9 = the per-stage slot producer, diagnostic)
        self.tconv = self.tconv != 9 and self.logical and self.cpa in (3, 4) and not self.xphys
        self.epw = (self.epw != 9 and self.cpa in (3, 4) and (self.tconv or not self.logical))
        # KVFULL arrivals per stage: one noinc async arrive per copying lane (3, 4, 6), one
        # per gather warp (5, 2 + the expect-tx arrive), per-lane RoPE copies (1), TMA (0)
        self.kv_full_arrivals = (256 if self.ldgsts and self.cpa != 5 else 8 if self.cpa == 5
                                 else 1 + (8 if self.cpa == 2 else 256 if self.cpa == 1 else 0))
        assert self.ngw == 8 or self.tconv, "ngw / ca: tconv gather only"
        assert 1 <= self.ngw <= 8
        if self.ngw != 8:
            self.kv_full_arrivals = 32 * self.ngw  # one noinc arrive per copying lane
        assert not (self.ca and (self.qkh or self.norescale or self.rb or self.no_math)), "ca"

    @cute.jit
    def __call__(self, q8: Int64, rows: Int32, kv: Int64, unit_rows: Int32, slots: Int64,
                 slot_stride: Int32, lengths: Int64, out: Int64, scale_log2: Float32,
                 out_scale: Float32, kv_count: Int32, stamp: Int64, req_ids: Int64,
                 btab: Int64, bt_stride: Int32, bt_cols: Int32, bs_shift: Int32,
                 stream: cuda.CUstream):
        u8 = cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8
        bf16 = cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16
        l2 = cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B
        sw = cuda.CUtensorMapSwizzle
        # pairs: bt_cols = query tokens T (Q / out are [T * 64, ...] rows); Q of a pair = 128 rows
        # from its first token; out stored per token (64-row boxes)
        qn = tensormap.encode_map(q8, u8, (D_NOPE, bt_cols * HT), (ROW,), (128, H),
                                  sw.CU_TENSOR_MAP_SWIZZLE_128B, l2)
        qr = tensormap.encode_map(q8 + D_NOPE, u8, (64, bt_cols * HT), (ROW,), (64, H),
                                  sw.CU_TENSOR_MAP_SWIZZLE_64B, l2)
        kvm = tensormap.encode_map(kv, u8, (ROW, kv_count), (ROW,), (128, 1),
                                   sw.CU_TENSOR_MAP_SWIZZLE_128B, l2)
        kvr = tensormap.encode_map(kv, u8, (ROW, kv_count), (ROW,), (64, 1),
                                   sw.CU_TENSOR_MAP_SWIZZLE_64B, l2)
        om = tensormap.encode_map(out, bf16, (D_NOPE, bt_cols * HT), (D_NOPE * 2,), (64, HT),
                                  sw.CU_TENSOR_MAP_SWIZZLE_128B, l2)
        self.kernel(qn, qr, kvm, kvr, om, rows, unit_rows, slots, slot_stride, lengths,
                    scale_log2, out_scale, stamp, kv, req_ids, btab, bt_stride, bt_cols,
                    bs_shift).launch(
            grid=(self.grid, 1, 1), block=(THREADS, 1, 1), smem=self.smem,
            stream=stream, min_blocks_per_mp=1)

    @cute.kernel
    def kernel(self, qn: tensormap.GridMap, qr: tensormap.GridMap,
               kvm: tensormap.GridMap, kvr: tensormap.GridMap, om: tensormap.GridMap,
               rows: Int32, unit_rows: Int32, slots: Int64, slot_stride: Int32,
               lengths: Int64, scale_log2: Float32, out_scale: Float32, stamp: Int64,
               kvp: Int64, req_ids: Int64, btab: Int64, bt_stride: Int32, bt_cols: Int32,
               bs_shift: Int32):
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        lane = tid % 32
        smem = cutlass.utils.SmemAllocator()
        raw = smem.allocate_array(Uint8, self.smem, byte_alignment=1024)
        base = Uint32(raw.toint())
        if tid == 0:
            for i, cnt in ((B_QTM, 4), (B_QLFREE, 1), (B_OFULL, 1), (B_EPIDONE, 1)):
                mbar_init(_bar(base, i), Uint32(cnt))
            for j in cutlass.range_constexpr(2):
                mbar_init(_bar(base, B_SFULL + j), Uint32(1))
                mbar_init(_bar(base, B_SFREE + j), Uint32(self.sm_arrivals))
                mbar_init(_bar(base, B_SFULL1 + j), Uint32(1))
                mbar_init(_bar(base, B_SFREE1 + j), Uint32(self.sm_arrivals))
                mbar_init(_bar(base, B_QFULL + j), Uint32(1))
                mbar_init(_bar(base, B_QREMPTY + j), Uint32(1))
                mbar_init(_bar(base, B_TKI + j), Uint32(1))
            for j in cutlass.range_constexpr(8):
                mbar_init(_bar(base, B_QKI + j), Uint32(1))
            for j in cutlass.range_constexpr(2):
                mbar_init(_bar(base, B_TKCONV + j), Uint32(1))
                mbar_init(_bar(base, B_TKFREE + j), Uint32(self.ngw))
                mbar_init(_bar(base, B_EPIFULL + j), Uint32(1))
                mbar_init(_bar(base, B_EPIFREE + j), Uint32(1))
            for j in cutlass.range_constexpr(4):
                mbar_init(_bar(base, B_OFREE + j), Uint32(4))
            for j in cutlass.range_constexpr(NP):
                mbar_init(_bar(base, B_OREADY + j), Uint32(self.sm_arrivals))
                mbar_init(_bar(base, B_PEMPTY + j), Uint32(1))
            for s in cutlass.range_constexpr(NS):
                mbar_init(_bar(base, B_KVFULL + s), Uint32(self.kv_full_arrivals))
                mbar_init(_bar(base, B_KVEMPTY + s), Uint32(1))
            for j in cutlass.range_constexpr(NCR):
                mbar_init(_bar(base, B_NFULL + j), Uint32(1))
            for j in cutlass.range_constexpr(NSL):
                # ca: B_CREQ (x NP) reuses the unused (tconv) slot-ring barriers, count 4
                mbar_init(_bar(base, B_SLFULL + j), Uint32(4 if self.ca and j < NP else 1))
                mbar_init(_bar(base, B_SLEMPTY + j), Uint32(NLD))
            cute.arch.mbarrier_init_fence()
        if warp == 0:
            tmem_alloc_exclusive(base + Uint32(OFF_TMEM))
        tc_fence_before()
        cute.arch.sync_threads()
        tc_fence_after()
        taddr = ld_shared_u32(base + Uint32(OFF_TMEM))
        n_mine = (rows - cta + self.grid - 1) // self.grid
        if warp < W_SM:
            cute.arch.warpgroup_reg_alloc(REG_SM)
            self.softmax(base, tid, warp, lane, taddr, n_mine, lengths, cta, scale_log2,
                         out_scale, tensormap.map_address(om), req_ids, bt_stride)
            cute.arch.warpgroup_reg_dealloc(REG_LAUNCH)
        else:
            cute.arch.warpgroup_reg_dealloc(REG_LOW)
            taddr = Uint32(cute.arch.make_warp_uniform(taddr))
            if warp == W_PV:
                self.pv_loop(base, lane, taddr, n_mine, lengths, cta)
            elif warp == W_QK:
                self.qk_loop(base, lane, taddr, n_mine, lengths, cta)
            else:
                pw = warp - (W_Q + 1)  # gather 10 -> 0, 12-19 -> 1-8; Q warp 9 -> NLD
                if warp == W_Q:
                    pw = Int32(NLD)
                elif warp > W_QK:
                    pw = warp - (W_Q + 2)
                if cutlass.const_expr(self.epw):
                    if warp == THREADS // 32 - 1:
                        self.epi_store(base, lane, cta, n_mine, tensormap.map_address(om), btab)
                self.loader(base, pw, lane, cta, n_mine, tensormap.map_address(qn),
                            tensormap.map_address(qr), tensormap.map_address(kvm),
                            tensormap.map_address(kvr), unit_rows, slots, slot_stride,
                            lengths, kvp, req_ids, btab, bt_stride, bt_cols, bs_shift, stamp)
            cute.arch.warpgroup_reg_alloc(REG_LAUNCH)
        tc_fence_before()
        cute.arch.sync_threads()
        if cutlass.const_expr(self.sstamp):
            if cta == 0 and tid < 256 and stamp != Int64(0):
                st_global_u32(stamp + Int64(4 * tid),
                              ld_shared_u32(base + Uint32(SMEM_BYTES + 4 * tid)))
        if warp == 0:
            tc_fence_after()
            tmem_free_exclusive(taddr)

    @cute.jit
    def ss(self, base, cta, lane, u, slot, role: cutlass.Constexpr = 15):
        """sstamp: CTA 0, subtiles 16-23, [8][32] u32 clock slots (lane 0 of the caller)."""
        if cutlass.const_expr(self.sstamp and (self.ssmask & role)):
            if cta == 0 and lane == 0 and u >= self.ssu and u < self.ssu + 8:
                sstamp_clock(base + Uint32(SMEM_BYTES)
                             + Uint32(((u - self.ssu) * 32 + Int32(slot)) * 4))

    def _tma_ops(self):
        if self.cpa == 2:
            return 0
        return 4 if self.cpa == 1 else 5 - self.gskip

    def _skipped(self):
        return sum((4096 if a == 4 else 8192) for a in range(self._tma_ops(), 5))

    @cute.jit
    def lpin(self, base, cta, lane, g):
        if cutlass.const_expr(self.pin == 1):
            clock_read()
        if cutlass.const_expr(self.pin == 2):
            if cta == 0 and lane == 0 and g >= 16 and g < 24:
                sstamp_clock(base + Uint32(OFF_FLAG + 12))

    # ------------------------------------------------------------------ gather
    @cute.jit
    def loader(self, base, pw, lane, cta, n_mine, tm_qn, tm_qr, tm_kv, tm_kr, unit_rows,
               slots, slot_stride, lengths, kvp, req_ids, btab, bt_stride, bt_cols,
               bs_shift, stamp):
        quads = (16 - pw + NLD - 1) // NLD
        lptr = cute.make_ptr(Int32, lengths, cute.AddressSpace.gmem, assumed_align=4)
        lens = cute.make_tensor(lptr, cute.make_layout(1 << 30))
        if pw == NLD:
            # Q warp: atoms 0-1 staging (single) is free once token qi - 1's Q is in TMEM
            # and token qi - 2's epilogue has stored its staging; SS buffer qi % 2 once
            # token qi - 2's last QK is done
            if cutlass.const_expr(self.tconv):
                self.slot_producer3(base, lane, cta, n_mine, tm_qn, tm_qr, unit_rows, slots,
                                    slot_stride, req_ids, btab, bt_stride, bt_cols, bs_shift)
            elif cutlass.const_expr(self.logical and self.prod2):
                self.slot_producer2(base, lane, cta, n_mine, tm_qn, tm_qr, unit_rows, slots,
                                    slot_stride, req_ids, btab, bt_stride, bt_cols, bs_shift)
            elif cutlass.const_expr(self.logical):
                self.slot_producer(base, lane, cta, n_mine, tm_qn, tm_qr, unit_rows, slots,
                                   slot_stride, req_ids, btab, bt_stride, bt_cols, bs_shift)
            # pair qi's Q into buffer qi % 2 once pair qi - 2's last QK completed and its
            # epilogue stores have read the buffer (it is the epilogue staging)
            for qi in range(0 if self.logical else n_mine):
                row = cta + qi * self.grid
                if lane == 0:
                    if qi >= 2:
                        mbar_wait(_bar(base, B_QREMPTY + qi % 2), Uint32((qi // 2 - 1) & 1))
                        mbar_wait(_bar(base, B_EPIDONE), Uint32((qi - 2) & 1))
                    q0 = ld_global_s32_pred(btab + Int64(row) * Int64(16), Int32(1)) * HT
                    full = _bar(base, B_QFULL + qi % 2)
                    qs = base + Uint32(OFF_QS) + Uint32(qi % 2) * Uint32(QS_BYTES)
                    qn = base + Uint32(OFF_QN) + Uint32(qi % 2) * Uint32(QN_BYTES)
                    mbar_arrive_tx(full, Uint32(4 * H * 128 + H * 64))
                    for j in cutlass.range_constexpr(4):
                        tma_tile2d(qn + Uint32(j * ATOM), tm_qn, full, Int32(128 * j), q0)
                    tma_tile2d(qs, tm_qr, full, Int32(0), q0)
                cute.arch.sync_warp()
        else:
            npart = self.parts
            part = lane % npart
            q = pw + NLD * (lane // npart)
            act = lane < quads * npart
            if not act:
                q = pw  # idle lanes read a valid slot of the stage (unused)
            if cutlass.const_expr(self.xphys):
                slots = stamp
            if cutlass.const_expr(self.tconv):
                if pw < self.ngw:
                    self.gather_cp_tconv(base, pw, lane, cta, n_mine, lens, kvp)
                elif cutlass.const_expr(self.ca):
                    if pw >= 4 and pw < 8:
                        self.corr_loop(base, pw, lane, cta, n_mine, lens)
            elif cutlass.const_expr(self.logical and not self.xphys and self.ldgsts):
                self.gather_cp_logical(base, pw, lane, cta, n_mine, lens, kvp)
            elif cutlass.const_expr(self.logical and not self.xphys):
                self.gather_logical(base, pw, lane, cta, n_mine, q, act, part, tm_kv, tm_kr,
                                    lens)
            elif cutlass.const_expr(self.ldgsts):
                self.gather_cp(base, pw, lane, cta, n_mine, slots, slot_stride, lens, kvp,
                               unit_rows)
            else:
                g = Int32(0)
                for qi in range(n_mine):
                    row = cta + qi * self.grid
                    n = lens[row]
                    subs = _subs(n)
                    srow = slots + Int64(row) * Int64(slot_stride) * Int64(4) + Int64(16 * q)
                    c0 = c1 = c2 = c3 = Int32(-1)
                    if cutlass.const_expr(self.cpa != 2):
                        c0, c1, c2, c3 = ld_global_v4_s32(srow)
                    # cpa: lane id = 32 pw + lane < 256 copies RoPE chunk id % 4 of row id // 4
                    rid = pw * 32 + lane
                    rrow = rid // 4
                    rch = rid % 4
                    rop = rid < (256 if self.cpa in (1, 2) else 0)
                    rsl = slots + Int64(row) * Int64(slot_stride) * Int64(4) + Int64(4 * rrow)
                    cr = ld_global_s32_pred(rsl, Int32(rop))
                    cr2 = cr
                    if cutlass.const_expr(self.cpa == 2):
                        cr2 = ld_global_s32_pred(rsl + Int64(256), Int32(rop and subs > 1))
                    for t in cutlass.range(subs, unroll=1):
                        s = g % NS
                        st = base + Uint32(OFF_KV) + Uint32(s) * Uint32(STAGE64)
                        full = _bar(base, B_KVFULL + s)
                        key = t * 64 + 4 * q
                        r = (c0, c1, c2, c3)
                        rc = cr
                        if t + 1 < subs:
                            if cutlass.const_expr(self.cpa != 2):
                                c0, c1, c2, c3 = ld_global_v4_s32(srow + Int64((t + 1) * 256))
                            if cutlass.const_expr(self.cpa == 2):
                                cr = cr2
                                cr2 = ld_global_s32_pred(rsl + Int64((t + 2) * 256),
                                                         Int32(rop and t + 2 < subs))
                            elif cutlass.const_expr(self.cpa == 1):
                                cr = ld_global_s32_pred(rsl + Int64((t + 1) * 256), Int32(rop))
                        compiler_fence()
                        if lane == 0:
                            mbar_wait(_bar(base, B_KVEMPTY + s), Uint32(((g // NS) & 1) ^ 1))
                            if pw == 0:
                                self.ss(base, cta, lane, g, 22, 8)
                                self.lpin(base, cta, lane, g)
                                if cutlass.const_expr(self.no_gather):
                                    mbar_arrive(full)
                                else:
                                    mbar_arrive_tx(full, Uint32(STAGE64 - self._skipped()))
                        cute.arch.sync_warp()
                        if cutlass.const_expr(self.cpa in (1, 2) and not self.no_gather):
                            if rop:
                                src = kvp
                                nb = Uint32(0)
                                if rc >= 0 and t * 64 + rrow < n:
                                    src = kvp + Int64((rc >> 6) * unit_rows + (rc & 63)) * Int64(
                                        ROW) + Int64(D_NOPE + 16 * rch)
                                    nb = Uint32(16)
                                cp16(st + Uint32(4 * 8192) + Uint32(rrow * 64) + (
                                    (Uint32(rch) ^ ((Uint32(rrow) >> Uint32(1)) & Uint32(3)))
                                    << Uint32(4)), src, nb)
                                if cutlass.const_expr(self.cpa == 2):
                                    # latent chunk c = rch + 4 k (16 B) of row rrow -> SW128 atom
                                    # c // 8, 16 B column (c % 8) ^ (rrow % 8)
                                    lsrc = kvp
                                    if nb > Uint32(0):
                                        lsrc = src - Int64(D_NOPE)
                                    for k in cutlass.range_constexpr(8):
                                        cp16(st + Uint32((k // 2) * 8192) + Uint32(rrow * 128) + (
                                            ((Uint32(rch) + Uint32(4 * (k % 2))) ^ (Uint32(rrow) & Uint32(7)))
                                            << Uint32(4)),
                                            lsrc + Int64(64 * k), nb)
                                    cp_commit()
                                    cp_wait_lag()
                                    cute.arch.sync_warp()
                                    if lane == 0 and g >= CPA_LAG - 1:
                                        mbar_arrive(_bar(base, B_KVFULL + (g - (CPA_LAG - 1)) % NS))
                                else:
                                    cp_async_arrive(full)
                        if cutlass.const_expr(not self.no_gather and self.cpa != 2):
                            if act:
                                r0 = (r[0] >> 6) * unit_rows + (r[0] & 63)
                                r1 = (r[1] >> 6) * unit_rows + (r[1] & 63)
                                r2 = (r[2] >> 6) * unit_rows + (r[2] & 63)
                                r3 = (r[3] >> 6) * unit_rows + (r[3] & 63)
                                if r[0] < 0 or key >= n:
                                    r0 = Int32(-1)
                                if r[1] < 0 or key + 1 >= n:
                                    r1 = Int32(-1)
                                if r[2] < 0 or key + 2 >= n:
                                    r2 = Int32(-1)
                                if r[3] < 0 or key + 3 >= n:
                                    r3 = Int32(-1)
                                for k in cutlass.range_constexpr((5 + npart - 1) // npart):
                                    a = part + npart * k
                                    if a < self._tma_ops():
                                        dst = st + Uint32(a * 8192) + Uint32(q) * Uint32(512)
                                        desc = tm_kv
                                        col = 128 * a
                                        if a == 4:
                                            dst = st + Uint32(4 * 8192) + Uint32(q) * Uint32(256)
                                            desc = tm_kr
                                            col = Int32(D_NOPE)
                                        gather4(dst, desc, full, col, r0, r1, r2, r3)
                        if pw == 0:
                            self.ss(base, cta, lane, g, 23, 8)
                            self.lpin(base, cta, lane, g)
                        g = g + 1
                if cutlass.const_expr(self.cpa == 2 and not self.no_gather):
                    # drain: the last CPA_LAG - 1 stages are signalled here
                    if pw * 32 + lane < 256:
                        cp_wait_all()
                        cute.arch.sync_warp()
                        if lane == 0:
                            for j in cutlass.range_constexpr(CPA_LAG - 1):
                                if g - (CPA_LAG - 1) + j >= 0:
                                    mbar_arrive(_bar(base, B_KVFULL + (g - (CPA_LAG - 1) + j) % NS))

    @cute.jit
    def gather_cp(self, base, pw, lane, cta, n_mine, slots, slot_stride, lens, kvp,
                  unit_rows):
        """Gather each row in 16-byte chunks via cp.async."""
        if pw < 8:
            r = pw * 8 + lane // 4
            ch = lane % 4
            rx = (lane // 4) % 8
            d0 = Uint32(r * 128) + (Uint32(ch ^ rx) << Uint32(4))
            d1 = Uint32(r * 128) + (Uint32((ch + 4) ^ rx) << Uint32(4))
            dr = Uint32(4 * 8192 + r * 64) + (Uint32(ch ^ ((r >> 1) & 3)) << Uint32(4))
            g = Int32(0)
            for qi in range(n_mine):
                row = cta + qi * self.grid
                n = lens[row]
                subs = _subs(n)
                rsl = slots + Int64(row) * Int64(slot_stride) * Int64(4) + Int64(4 * r)
                c1 = ld_global_s32_pred(rsl, Int32(r < n))
                c2 = ld_global_s32_pred(rsl + Int64(256), Int32(subs > 1 and 64 + r < n))
                for t in cutlass.range(subs, unroll=1):
                    s = g % NS
                    st = base + Uint32(OFF_KV) + Uint32(s) * Uint32(STAGE64)
                    rc = c1
                    c1 = c2
                    c2 = ld_global_s32_pred(rsl + Int64((t + 2) * 256),
                                            Int32(t + 2 < subs and (t + 2) * 64 + r < n))
                    compiler_fence()
                    self.stage_wait(base, lane, g, s)
                    src = kvp
                    nb = Uint32(0)
                    if rc >= 0:
                        src = kvp + Int64((rc >> 6) * unit_rows + (rc & 63)) * Int64(
                            ROW) + Int64(16 * ch)
                        nb = Uint32(16)
                    self.cp_row(st, d0, d1, dr, src, nb)
                    self.cp_signal(base, lane, g, s)
                    g = g + 1
            self.cp_drain(lane, base, g)

    @cute.jit
    def stage_wait(self, base, lane, g, s):
        """cp.async gather warp: KV stage g (ring slot s) is free (KVEMPTY) and within the
        in-flight cap (form: knob sw)."""
        if cutlass.const_expr(self.sw in (0, 2)):
            if lane == 0:
                mbar_wait(_bar(base, B_KVEMPTY + s), Uint32(((g // NS) & 1) ^ 1))
                if cutlass.const_expr(self.sw == 0):
                    self.cp_cap(base, g)
            cute.arch.sync_warp()
            if cutlass.const_expr(self.sw == 2):
                self.cp_cap(base, g)
        else:
            mbar_wait(_bar(base, B_KVEMPTY + s), Uint32(((g // NS) & 1) ^ 1))
            if cutlass.const_expr(self.sw == 1):
                self.cp_cap(base, g)
            else:
                if lane == 0:
                    self.cp_cap(base, g)
                cute.arch.sync_warp()

    @cute.jit
    def cp_row(self, st, d0, d1, dr, src, nb):
        """This lane's 9 x 16 B of its row (latent chunks ch + 4 j into SW128 atoms j // 2,
        RoPE chunk ch into the SW64 atom); nb = 0 zero-fills (invalid key)."""
        if cutlass.const_expr(self.zf):
            nb = Uint32(0)
        if cutlass.const_expr(self.skipz):
            if nb != Uint32(0):
                self.cp_row_issue(st, d0, d1, dr, src, nb)
        elif cutlass.const_expr(not self.no_gather):
            self.cp_row_issue(st, d0, d1, dr, src, nb)

    @cute.jit
    def cp_row_issue(self, st, d0, d1, dr, src, nb):
        if cutlass.const_expr(not self.no_gather):
            nc = self.cpb if self.cpb else 9
            for a in cutlass.range_constexpr(4):
                if cutlass.const_expr(2 * a < nc):
                    cp16(st + Uint32(a * 8192) + d0, src + Int64(128 * a), nb)
                    if cutlass.const_expr(self.pace):
                        nanosleep(self.pace)
                if cutlass.const_expr(2 * a + 1 < nc):
                    cp16(st + Uint32(a * 8192) + d1, src + Int64(128 * a + 64), nb)
                    if cutlass.const_expr(self.pace):
                        nanosleep(self.pace)
            if cutlass.const_expr(nc == 9):
                cp16(st + dr, src + Int64(D_NOPE), nb)

    @cute.jit
    def cp_cap(self, base, g):
        """Lane 0, cpa 3/4: stage g is issued only once stage g - CP_CAP has landed (its
        KVFULL phase completed), bounding the cp.async bytes in flight."""
        if cutlass.const_expr(self.cpa in (3, 4, 6) and CP_CAP < NS):
            if g >= CP_CAP:
                mbar_wait(_bar(base, B_KVFULL + (g - CP_CAP) % NS),
                          Uint32(((g - CP_CAP) // NS) & 1))

    @cute.jit
    def cp_signal(self, base, lane, g, s):
        """Stage g (ring slot s) copies issued by this lane. cpa 3/4: noinc async arrive on
        KVFULL (the consumer fences the proxies; cpa 4 skips that fence: timing only).
        cpa 5: wait for this lane's stage g - CPA_LAG + 1 copies, fence them into the async
        proxy here (a consumer-side fence.proxy.async waits for every cp.async in flight
        on the SM), one arrive per warp."""
        if cutlass.const_expr(self.cpa == 5):
            cp_commit()
            cp_wait_lag()
            fence_async_smem()
            cute.arch.sync_warp()
            if lane == 0 and g >= CPA_LAG - 1:
                mbar_arrive(_bar(base, B_KVFULL + (g - (CPA_LAG - 1)) % NS))
        else:
            cp_async_arrive(_bar(base, B_KVFULL + s))

    @cute.jit
    def cp_drain(self, lane, base, g):
        """cpa 5: signal the last CPA_LAG - 1 stages of this warp."""
        if cutlass.const_expr(self.cpa == 5):
            cp_wait_all()
            fence_async_smem()
            cute.arch.sync_warp()
            if lane == 0:
                for j in cutlass.range_constexpr(CPA_LAG - 1):
                    if g - (CPA_LAG - 1) + j >= 0:
                        mbar_arrive(_bar(base, B_KVFULL + (g - (CPA_LAG - 1) + j) % NS))

    @cute.jit
    def gather_cp_logical(self, base, pw, lane, cta, n_mine, lens, kvp):
        """cpa 3, logical mode: as gather_cp, physical rows from the slot producer's ring
        (each warp, pw 8 included, releases the entry once its lanes hold their rows)."""
        r = pw * 8 + lane // 4
        ch = lane % 4
        rx = (lane // 4) % 8
        d0 = Uint32(r * 128) + (Uint32(ch ^ rx) << Uint32(4))
        d1 = Uint32(r * 128) + (Uint32((ch + 4) ^ rx) << Uint32(4))
        dr = Uint32(4 * 8192 + r * 64) + (Uint32(ch ^ ((r >> 1) & 3)) << Uint32(4))
        g = Int32(0)
        for qi in range(n_mine):
            subs = _subs(self.ntok(base, lens, cta + qi * self.grid, qi))
            for t in cutlass.range(subs, unroll=1):
                s = g % NS
                st = base + Uint32(OFF_KV) + Uint32(s) * Uint32(STAGE64)
                sl = g % NSL
                mbar_wait(_bar(base, B_SLFULL + sl), Uint32((g // NSL) & 1))  # every lane
                rc = Int32(-1)
                if pw < 8:
                    rc = Int32(ld_shared_u32(base + Uint32(OFF_SLOT) + Uint32(sl) * Uint32(256)
                                             + Uint32(4 * r)))
                cute.arch.sync_warp()
                if lane == 0:
                    mbar_arrive(_bar(base, B_SLEMPTY + sl))
                self.stage_wait(base, lane, g, s)
                if pw < 8:
                    src = kvp
                    nb = Uint32(0)
                    if rc >= 0:
                        src = kvp + Int64(rc) * Int64(ROW) + Int64(16 * ch)
                        nb = Uint32(16)
                    self.cp_row(st, d0, d1, dr, src, nb)
                    self.cp_signal(base, lane, g, s)
                g = g + 1
        if pw < 8:
            self.cp_drain(lane, base, g)

    @cute.jit
    def q_issue(self, base, row, qi, tm_qn, tm_qr):
        """Lane 0 of the Q warp: token qi's Q into the staging (atoms 0-1 free once token
        qi - 1's Q is in TMEM and token qi - 2's epilogue stored its staging; SS buffer
        qi % 2 once token qi - 2's last QK is done)."""
        if qi >= 1:
            mbar_wait(_bar(base, B_QLFREE), Uint32((qi - 1) & 1))
        if qi >= 2:
            mbar_wait(_bar(base, B_QREMPTY + qi % 2), Uint32((qi // 2 - 1) & 1))
            mbar_wait(_bar(base, B_EPIDONE), Uint32((qi - 2) & 1))
        full = _bar(base, B_QFULL + qi % 2)
        qs = base + Uint32(OFF_QS) + Uint32(qi % 2) * Uint32(QS_BYTES)
        mbar_arrive_tx(full, Uint32(4 * H * 128 + H * 64))
        for j in cutlass.range_constexpr(4):
            tma_tile2d(base + Uint32(OFF_QN + j * ATOM), tm_qn, full, Int32(128 * j), row * H)
        tma_tile2d(qs, tm_qr, full, Int32(0), row * H)

    @cute.jit
    def bt2(self, btr, i0, i1, bt_cols, bs_shift):
        """Block-table entries of 2 request-relative indices (-1: invalid index)."""
        k0 = i0 >> bs_shift
        k1 = i1 >> bs_shift
        ok0 = Int32(0)
        ok1 = Int32(0)
        if i0 >= 0:
            if k0 < bt_cols:
                ok0 = Int32(1)
        if i1 >= 0:
            if k1 < bt_cols:
                ok1 = Int32(1)
        return (ld_global_s32_pred(btr + Int64(k0) * Int64(4), ok0),
                ld_global_s32_pred(btr + Int64(k1) * Int64(4), ok1))

    @cute.jit
    def nvalid2(self, a, b, bt_cols, bs_shift):
        c = Int32(0)
        if a >= 0:
            if (a >> bs_shift) < bt_cols:
                c = c + 1
        if b >= 0:
            if (b >> bs_shift) < bt_cols:
                c = c + 1
        return c

    @cute.jit
    def prefix_count(self, lane, src, bt_cols, bs_shift):
        """Valid entries of one top-k row (valid entries first, the stock contract of
        the valid count: kernels attend the first count entries) from two loads per
        lane: the last entry of every 64-entry chunk, then the first chunk that ends
        invalid."""
        nchunk = self.topk // 64
        ok = Int32(0)
        if lane < nchunk:
            ok = Int32(1)
        e = ld_global_s32_pred(src + Int64(4 * (64 * lane + 63)), ok)
        bad = Int32(0)
        if ok != 0:
            if e < 0 or (e >> bs_shift) >= bt_cols:
                bad = Int32(1)
        m = ballot(Uint32(bad))
        n = Int32(self.topk)
        if m != Uint32(0):
            j = Int32(bfind(m & (Uint32(0) - m)))  # first chunk that ends invalid
            a, b = ld_global_v2_s32(src + Int64(256) * Int64(j) + Int64(8 * lane))
            n = 64 * j + redux_add_s32(self.nvalid2(a, b, bt_cols, bs_shift))
        return n

    @cute.jit
    def tki_count(self, buf, lane, bt_cols, bs_shift):
        """prefix_count on the shared-memory copy of a top-k row."""
        nchunk = self.topk // 64
        bad = Int32(0)
        if lane < nchunk:
            e = Int32(ld_shared_u32(buf + Uint32(4 * (64 * lane + 63))))
            if e < 0 or (e >> bs_shift) >= bt_cols:
                bad = Int32(1)
        m = ballot(Uint32(bad))
        n = Int32(self.topk)
        if m != Uint32(0):
            j = Int32(bfind(m & (Uint32(0) - m)))
            ea = Int32(ld_shared_u32(buf + Uint32(256) * Uint32(j) + Uint32(8 * lane)))
            eb = Int32(ld_shared_u32(buf + Uint32(256) * Uint32(j) + Uint32(8 * lane + 4)))
            n = 64 * j + redux_add_s32(self.nvalid2(ea, eb, bt_cols, bs_shift))
        return n

    @cute.jit
    def tki_issue(self, base, slots, sstride, row, j):
        """Lane 0: bulk-copy token ``row``'s top-k row into TKI buffer j."""
        kb = self.topk * 4
        mbar_arrive_tx(_bar(base, B_TKI + j), Uint32(kb))
        bulk_g2s(base + Uint32(OFF_TKI) + Uint32(j) * Uint32(TKB),
                 slots + Int64(row) * sstride, Uint32(kb), _bar(base, B_TKI + j))

    @cute.jit
    def slot_producer2(self, base, lane, cta, n_mine, tm_qn, tm_qr, unit_rows, slots,
                       slot_stride, req_ids, btab, bt_stride, bt_cols, bs_shift):
        """Q warp, logical mode (cpa >= 3): the index remap with no dependent global load
        on its per-stage path. Each token's top-k row is bulk-copied into shared memory
        (OFF_TKI, token parity) while the previous token is produced, its valid count is
        taken from that copy, and the block-table rows of stage g + BTD are loaded at
        stage g (ring b0..b3; -2: not prefetched, loaded on demand: a stage beyond the
        next token of a short one). The slot_producer chain (indices two stages, block
        table one stage ahead) bounded the logical-mode step at ~1 L2 round trip per
        stage."""
        bmask = (Int32(1) << bs_shift) - Int32(1)
        sstride = Int64(slot_stride) * Int64(4)
        tki = base + Uint32(OFF_TKI)
        lo = Uint32(8 * lane)
        if lane == 0:
            self.tki_issue(base, slots, sstride, cta, 0)
            if n_mine > 1:
                self.tki_issue(base, slots, sstride, cta + self.grid, 1)
        cute.arch.sync_warp()
        mbar_wait(_bar(base, B_TKI), Uint32(0))
        n = self.tki_count(tki, lane, bt_cols, bs_shift)
        self.publish_count(base, lane, 0, n)
        if lane == 0:
            self.q_issue(base, cta, Int32(0), tm_qn, tm_qr)
        cute.arch.sync_warp()
        rq = ld_global_s32_pred(req_ids + Int64(cta) * Int64(4), Int32(1))
        btr = btab + Int64(rq) * Int64(bt_stride) * Int64(4)
        b0a, b0b, b1a, b1b = Int32(-2), Int32(-2), Int32(-2), Int32(-2)
        b2a, b2b, b3a, b3b = Int32(-2), Int32(-2), Int32(-2), Int32(-2)
        subs0 = _subs(n)
        if 0 < subs0:
            b0a, b0b = self.bt2(btr, Int32(ld_shared_u32(tki + lo)),
                                Int32(ld_shared_u32(tki + lo + Uint32(4))), bt_cols, bs_shift)
        if 1 < subs0:
            b1a, b1b = self.bt2(btr, Int32(ld_shared_u32(tki + Uint32(256) + lo)),
                                Int32(ld_shared_u32(tki + Uint32(260) + lo)), bt_cols, bs_shift)
        if 2 < subs0:
            b2a, b2b = self.bt2(btr, Int32(ld_shared_u32(tki + Uint32(512) + lo)),
                                Int32(ld_shared_u32(tki + Uint32(516) + lo)), bt_cols, bs_shift)
        if 3 < subs0:
            b3a, b3b = self.bt2(btr, Int32(ld_shared_u32(tki + Uint32(768) + lo)),
                                Int32(ld_shared_u32(tki + Uint32(772) + lo)), bt_cols, bs_shift)
        g = Int32(0)
        for qi in range(n_mine):
            row = cta + qi * self.grid
            subs = _subs(n)
            buf = tki + Uint32(qi % 2) * Uint32(TKB)
            nbuf = tki + Uint32((qi + 1) % 2) * Uint32(TKB)
            nrow = row
            if qi + 1 < n_mine:
                nrow = row + self.grid
            rqn = ld_global_s32_pred(req_ids + Int64(nrow) * Int64(4), Int32(1))
            btrn = btab + Int64(rqn) * Int64(bt_stride) * Int64(4)
            nn = Int32(-1)  # next token's count, once its copy is needed
            for t in cutlass.range(subs, unroll=1):
                s = g % NSL
                tt = t + BTD
                na, nb = Int32(-2), Int32(-2)
                if tt < subs:
                    pa = buf + Uint32(256) * Uint32(tt) + lo
                    na, nb = self.bt2(btr, Int32(ld_shared_u32(pa)),
                                      Int32(ld_shared_u32(pa + Uint32(4))), bt_cols, bs_shift)
                elif qi + 1 < n_mine:
                    if nn < 0:
                        mbar_wait(_bar(base, B_TKI + (qi + 1) % 2), Uint32(((qi + 1) // 2) & 1))
                        nn = self.tki_count(nbuf, lane, bt_cols, bs_shift)
                    tn = tt - subs
                    if tn < _subs(nn):
                        pa = nbuf + Uint32(256) * Uint32(tn) + lo
                        na, nb = self.bt2(btrn, Int32(ld_shared_u32(pa)),
                                          Int32(ld_shared_u32(pa + Uint32(4))), bt_cols, bs_shift)
                pc = buf + Uint32(256) * Uint32(t) + lo
                ia = Int32(ld_shared_u32(pc))
                ib = Int32(ld_shared_u32(pc + Uint32(4)))
                ca, cb = b0a, b0b
                if ca == Int32(-2):
                    ca, cb = self.bt2(btr, ia, ib, bt_cols, bs_shift)
                b0a, b0b, b1a, b1b, b2a, b2b = b1a, b1b, b2a, b2b, b3a, b3b
                b3a, b3b = na, nb
                key = t * 64 + 2 * lane
                p0 = ca * unit_rows + (ia & bmask)
                p1 = cb * unit_rows + (ib & bmask)
                if ca < 0 or key >= n:
                    p0 = Int32(-1)
                if cb < 0 or key + 1 >= n:
                    p1 = Int32(-1)
                compiler_fence()
                if lane == 0:
                    if cutlass.const_expr(self.xphys):
                        mbar_wait(_bar(base, B_KVEMPTY + g % NS), Uint32(((g // NS) & 1) ^ 1))
                    else:
                        mbar_wait(_bar(base, B_SLEMPTY + s), Uint32(((g // NSL) & 1) ^ 1))
                cute.arch.sync_warp()
                st_shared_v2(base + Uint32(OFF_SLOT) + Uint32(s) * Uint32(256) + Uint32(8 * lane),
                             p0, p1)
                cute.arch.sync_warp()
                if lane == 0:
                    mbar_arrive(_bar(base, B_SLFULL + s))
                g = g + 1
            if qi + 1 < n_mine:
                if nn < 0:
                    mbar_wait(_bar(base, B_TKI + (qi + 1) % 2), Uint32(((qi + 1) // 2) & 1))
                    nn = self.tki_count(nbuf, lane, bt_cols, bs_shift)
                self.publish_count(base, lane, qi + 1, nn)
                fence_async_smem()  # generic reads of buffer qi % 2 before its next bulk copy
                cute.arch.sync_warp()
                if lane == 0:
                    if qi + 2 < n_mine:
                        self.tki_issue(base, slots, sstride, row + 2 * self.grid, qi % 2)
                    self.q_issue(base, nrow, qi + 1, tm_qn, tm_qr)
                cute.arch.sync_warp()
            n = nn
            btr = btrn

    @cute.jit
    def gather_cp_tconv(self, base, pw, lane, cta, n_mine, lens, kvp):
        """tconv: as gather_cp_logical, each stage's physical rows read straight from the
        Q warp's converted top-k row (one barrier per token instead of a slot ring)."""
        r = pw * 8 + lane // 4
        ch = lane % 4
        rx = (lane // 4) % 8
        d0 = Uint32(r * 128) + (Uint32(ch ^ rx) << Uint32(4))
        d1 = Uint32(r * 128) + (Uint32((ch + 4) ^ rx) << Uint32(4))
        dr = Uint32(4 * 8192 + r * 64) + (Uint32(ch ^ ((r >> 1) & 3)) << Uint32(4))
        g = Int32(0)
        for qi in range(n_mine):
            subs = _subs(self.ntok(base, lens, cta + qi * self.grid, qi))
            buf = base + Uint32(OFF_TKI) + Uint32(qi % 2) * Uint32(TKB) + Uint32(4 * r)
            mbar_wait(_bar(base, B_TKCONV + qi % 2), Uint32((qi // 2) & 1))
            for t in cutlass.range(subs, unroll=1):
                s = g % NS
                st = base + Uint32(OFF_KV) + Uint32(s) * Uint32(STAGE64)
                rc = Int32(ld_shared_u32(buf + Uint32(256) * Uint32(t)))
                self.stage_wait(base, lane, g, s)
                src = kvp
                nb = Uint32(0)
                if rc >= 0:
                    src = kvp + Int64(rc) * Int64(ROW) + Int64(16 * ch)
                    nb = Uint32(16)
                self.cp_row(st, d0, d1, dr, src, nb)
                if cutlass.const_expr(self.ngw != 8):
                    # ngw < 8: this warp's further 8-row blocks pw + ngw k of the stage
                    for k in cutlass.range_constexpr(1, (8 + self.ngw - 1) // self.ngw):
                        if pw + self.ngw * k < 8:
                            ro = Uint32(8 * self.ngw * k)  # row offset of block k
                            rk = Int32(ld_shared_u32(buf + Uint32(4) * ro
                                                     + Uint32(256) * Uint32(t)))
                            srck = kvp
                            nbk = Uint32(0)
                            if rk >= 0:
                                srck = kvp + Int64(rk) * Int64(ROW) + Int64(16 * ch)
                                nbk = Uint32(16)
                            # rows r + 8 ngw k: same row % 8 (swizzle), + 128 / 64 B per row
                            self.cp_row(st, d0 + ro * Uint32(128), d1 + ro * Uint32(128),
                                        dr + ro * Uint32(64), srck, nbk)
                self.cp_signal(base, lane, g, s)
                g = g + 1
            cute.arch.sync_warp()
            if lane == 0:
                mbar_arrive(_bar(base, B_TKFREE + qi % 2))
        self.cp_drain(lane, base, g)

    @cute.jit
    def tconv_row(self, buf, lane, row, n, req_ids, btab, bt_stride, bt_cols, bs_shift,
                  unit_rows):
        """Q warp: token ``row``'s top-k copy in ``buf`` -> physical rows in place (-1 for
        invalid entries), 4 stages (8 block-table loads per lane) in flight per batch."""
        # SGLang already supplies physical token rows after its index remap.
        # Keep the token-ahead copy/count/barriers and the g3 gather, but omit
        # the request/block-table lookup and preserve the selected-key order.
        if cutlass.const_expr(not self.physical_rows):
            bmask = (Int32(1) << bs_shift) - Int32(1)
            rq = ld_global_s32_pred(req_ids + Int64(row) * Int64(4), Int32(1))
            btr = btab + Int64(rq) * Int64(bt_stride) * Int64(4)
            lo = Uint32(8 * lane)
            nst = _subs(n)
            fpos = Int32(-1)  # sf: entry holding request position 0 (valid), this lane
            for t0 in cutlass.range(0, nst, 4, unroll=1):
                ii = []
                bb = []
                for k in cutlass.range_constexpr(4):
                    pa = buf + Uint32(256) * Uint32(t0 + k) + lo
                    i0 = Int32(ld_shared_u32(pa))
                    i1 = Int32(ld_shared_u32(pa + Uint32(4)))
                    if t0 + k >= nst:
                        i0 = Int32(-1)
                        i1 = Int32(-1)
                    b0, b1 = self.bt2(btr, i0, i1, bt_cols, bs_shift)
                    ii.append((i0, i1))
                    bb.append((b0, b1))
                for k in cutlass.range_constexpr(4):
                    i0, i1 = ii[k]
                    b0, b1 = bb[k]
                    key = (t0 + k) * 64 + 2 * lane
                    p0 = b0 * unit_rows + (i0 & bmask)
                    p1 = b1 * unit_rows + (i1 & bmask)
                    if b0 < 0 or key >= n:
                        p0 = Int32(-1)
                    if b1 < 0 or key + 1 >= n:
                        p1 = Int32(-1)
                    if t0 + k < nst:
                        st_shared_v2(buf + Uint32(256) * Uint32(t0 + k) + lo, p0, p1)
                    if cutlass.const_expr(self.sf):
                        if i0 == 0 and p0 >= 0:
                            fpos = key
                        if i1 == 0 and p1 >= 0:
                            fpos = key + 1
            if cutlass.const_expr(self.sf):
                # one entry at most holds position 0; move it into subtile 0 (swap with entry 0)
                cute.arch.sync_warp()
                ff = Uint32(0)
                if fpos >= 64:
                    ff = Uint32(1)
                fm = ballot(ff)
                if fm != Uint32(0):
                    src_lane = Int32(bfind(fm))
                    fp = cute.arch.shuffle_sync(fpos, src_lane)
                    if lane == 0:
                        a0 = ld_shared_u32(buf)
                        af = ld_shared_u32(buf + Uint32(4) * Uint32(fp))
                        st_shared_u32(buf, af)
                        st_shared_u32(buf + Uint32(4) * Uint32(fp), a0)
                cute.arch.sync_warp()

    @cute.jit
    def slot_producer3(self, base, lane, cta, n_mine, tm_qn, tm_qr, unit_rows, slots,
                       slot_stride, req_ids, btab, bt_stride, bt_cols, bs_shift):
        """Q warp, tconv: each token's top-k row is bulk-copied into shared memory and
        converted there into physical rows one token ahead; the copy of token qi + 2 reuses
        token qi's buffer once every copying gather warp has read it (B_TKFREE)."""
        sstride = Int64(slot_stride) * Int64(4)
        tki = base + Uint32(OFF_TKI)
        if lane == 0:
            self.tki_issue(base, slots, sstride, cta, 0)
            if n_mine > 1:
                self.tki_issue(base, slots, sstride, cta + self.grid, 1)
        cute.arch.sync_warp()
        mbar_wait(_bar(base, B_TKI), Uint32(0))
        n = self.tki_count(tki, lane, bt_cols, bs_shift)
        self.publish_count(base, lane, 0, n)
        if lane == 0:
            self.q_issue(base, cta, Int32(0), tm_qn, tm_qr)
        cute.arch.sync_warp()
        self.tconv_row(tki, lane, cta, n, req_ids, btab, bt_stride, bt_cols, bs_shift,
                       unit_rows)
        cute.arch.sync_warp()
        if lane == 0:
            mbar_arrive(_bar(base, B_TKCONV))
        for qi in range(n_mine):
            row = cta + qi * self.grid
            if qi + 1 < n_mine:
                nbuf = tki + Uint32((qi + 1) % 2) * Uint32(TKB)
                mbar_wait(_bar(base, B_TKI + (qi + 1) % 2), Uint32(((qi + 1) // 2) & 1))
                nn = self.tki_count(nbuf, lane, bt_cols, bs_shift)
                self.publish_count(base, lane, qi + 1, nn)
                self.tconv_row(nbuf, lane, row + self.grid, nn, req_ids, btab, bt_stride,
                               bt_cols, bs_shift, unit_rows)
                cute.arch.sync_warp()
                if lane == 0:
                    mbar_arrive(_bar(base, B_TKCONV + (qi + 1) % 2))
                    self.q_issue(base, row + self.grid, qi + 1, tm_qn, tm_qr)
                cute.arch.sync_warp()
            if qi + 2 < n_mine:
                mbar_wait(_bar(base, B_TKFREE + qi % 2), Uint32((qi // 2) & 1))
                fence_async_smem()  # gather warps' generic reads before the next bulk copy
                cute.arch.sync_warp()
                if lane == 0:
                    self.tki_issue(base, slots, sstride, row + 2 * self.grid, qi % 2)
                cute.arch.sync_warp()

    @cute.jit
    def publish_count(self, base, lane, qi, c):
        if lane == 0:
            st_shared_u32(base + Uint32(OFF_NCNT) + Uint32(4 * (qi % NCR)), Uint32(c))
            mbar_arrive(_bar(base, B_NFULL + qi % NCR))
        cute.arch.sync_warp()
        return c

    @cute.jit
    def slot_producer(self, base, lane, cta, n_mine, tm_qn, tm_qr, unit_rows, slots,
                      slot_stride, req_ids, btab, bt_stride, bt_cols, bs_shift):
        """Q warp, logical mode: the index remap. Lane l maps keys 2l, 2l + 1 of every
        64-key stage to physical rows (block_table[req][idx >> bs_shift] * unit_rows +
        idx % block size; -1 for invalid indices and keys >= the token's count) into
        OFF_SLOT[g % NSL] once every gather warp has read the entry's previous rows
        (B_SLEMPTY), then B_SLFULL. Over the stage
        sequence of the CTA's tokens, index loads run two stages and block-table loads
        one stage ahead, so the gather warps never wait on global memory; the next
        token's valid count (prefix_count) and Q follow the current token's last stage
        (B_NFULL ring of NCR: the producer is at most NSL + NS stages, so tokens, ahead of
        every reader)."""
        bmask = (Int32(1) << bs_shift) - Int32(1)
        sstride = Int64(slot_stride) * Int64(4)
        lo = Int64(8 * lane)
        # token 0: count, Q, first indices
        n = self.prefix_count(lane, slots + Int64(cta) * sstride, bt_cols, bs_shift)
        self.publish_count(base, lane, 0, n)
        if lane == 0:
            self.q_issue(base, cta, Int32(0), tm_qn, tm_qr)
        cute.arch.sync_warp()
        rq = ld_global_s32_pred(req_ids + Int64(cta) * Int64(4), Int32(1))
        btr = btab + Int64(rq) * Int64(bt_stride) * Int64(4)
        i0a, i0b = ld_global_v2_s32(slots + Int64(cta) * sstride + lo)
        i1a, i1b = ld_global_v2_s32(slots + Int64(cta) * sstride + lo + Int64(256))
        b0a, b0b = self.bt2(btr, i0a, i0b, bt_cols, bs_shift)
        g = Int32(0)
        for qi in range(n_mine):
            row = cta + qi * self.grid
            subs = _subs(n)
            srow = slots + Int64(row) * sstride + lo
            nrow = row
            if qi + 1 < n_mine:
                nrow = row + self.grid
            nsrow = slots + Int64(nrow) * sstride + lo
            rqn = ld_global_s32_pred(req_ids + Int64(nrow) * Int64(4), Int32(1))
            btrn = btab + Int64(rqn) * Int64(bt_stride) * Int64(4)
            if subs == 1:
                # the stage after this token's only one is the next token's first
                i1a, i1b = ld_global_v2_s32(nsrow)
            for t in cutlass.range(subs, unroll=1):
                s = g % NSL
                key = t * 64 + 2 * lane
                p0 = b0a * unit_rows + (i0a & bmask)
                p1 = b0b * unit_rows + (i0b & bmask)
                if b0a < 0 or key >= n:
                    p0 = Int32(-1)
                if b0b < 0 or key + 1 >= n:
                    p1 = Int32(-1)
                # stage t + 1: block-table rows (this token's or, after its last stage,
                # the next token's request); stage t + 2: indices
                if t + 1 < subs:
                    b0a, b0b = self.bt2(btr, i1a, i1b, bt_cols, bs_shift)
                else:
                    b0a, b0b = self.bt2(btrn, i1a, i1b, bt_cols, bs_shift)
                i0a, i0b = i1a, i1b
                if t + 2 < subs:
                    i1a, i1b = ld_global_v2_s32(srow + Int64((t + 2) * 256))
                else:
                    i1a, i1b = ld_global_v2_s32(nsrow + Int64((t + 2 - subs) * 256))
                compiler_fence()
                if lane == 0:
                    if cutlass.const_expr(self.xphys):
                        mbar_wait(_bar(base, B_KVEMPTY + g % NS), Uint32(((g // NS) & 1) ^ 1))
                    else:
                        mbar_wait(_bar(base, B_SLEMPTY + s), Uint32(((g // NSL) & 1) ^ 1))
                cute.arch.sync_warp()
                st_shared_v2(base + Uint32(OFF_SLOT) + Uint32(s) * Uint32(256) + Uint32(8 * lane),
                             p0, p1)
                cute.arch.sync_warp()
                if lane == 0:
                    mbar_arrive(_bar(base, B_SLFULL + s))
                g = g + 1
            if qi + 1 < n_mine:
                n = self.prefix_count(lane, slots + Int64(nrow) * sstride, bt_cols,
                                      bs_shift)
                self.publish_count(base, lane, qi + 1, n)
                if lane == 0:
                    self.q_issue(base, nrow, qi + 1, tm_qn, tm_qr)
                cute.arch.sync_warp()
            btr = btrn

    @cute.jit
    def gather_logical(self, base, pw, lane, cta, n_mine, q, act, part, tm_kv, tm_kr, lens):
        """Gather warps, logical mode: the stage's physical rows come from the slot
        producer's ring (OFF_SLOT, B_SLFULL); each warp releases the entry (B_SLEMPTY)
        once its lanes hold their rows."""
        npart = self.parts
        g = Int32(0)
        for qi in range(n_mine):
            subs = _subs(self.ntok(base, lens, cta + qi * self.grid, qi))
            for t in cutlass.range(subs, unroll=1):
                s = g % NS
                st = base + Uint32(OFF_KV) + Uint32(s) * Uint32(STAGE64)
                full = _bar(base, B_KVFULL + s)
                sl = g % NSL
                mbar_wait(_bar(base, B_SLFULL + sl), Uint32((g // NSL) & 1))  # every lane
                if lane == 0:
                    mbar_wait(_bar(base, B_KVEMPTY + s), Uint32(((g // NS) & 1) ^ 1))
                    if pw == 0:
                        self.ss(base, cta, lane, g, 22, 8)
                        if cutlass.const_expr(self.no_gather):
                            mbar_arrive(full)
                        else:
                            mbar_arrive_tx(full, Uint32(STAGE64 - self._skipped()))
                cute.arch.sync_warp()
                v = ld_shared_v4u(base + Uint32(OFF_SLOT) + Uint32(sl) * Uint32(256)
                                  + Uint32(q) * Uint32(16))
                r0, r1, r2, r3 = Int32(v[0]), Int32(v[1]), Int32(v[2]), Int32(v[3])
                cute.arch.sync_warp()
                if lane == 0:  # the rows are in registers: the producer may refill the entry
                    mbar_arrive(_bar(base, B_SLEMPTY + sl))
                if cutlass.const_expr(not self.no_gather):
                    if act:
                        for k in cutlass.range_constexpr((5 + npart - 1) // npart):
                            a = part + npart * k
                            if a < self._tma_ops():
                                dst = st + Uint32(a * 8192) + Uint32(q) * Uint32(512)
                                desc = tm_kv
                                col = 128 * a
                                if a == 4:
                                    dst = st + Uint32(4 * 8192) + Uint32(q) * Uint32(256)
                                    desc = tm_kr
                                    col = Int32(D_NOPE)
                                gather4(dst, desc, full, col, r0, r1, r2, r3)
                if pw == 0:
                    self.ss(base, cta, lane, g, 23, 8)
                g = g + 1

    @cute.jit
    def ntok(self, base, lens, row, qi):
        """Valid top-k count of token ``row`` (the CTA's token qi): from ``lengths``,
        or in logical mode from the Q warp's count in shared memory."""
        n = Int32(0)
        if cutlass.const_expr(self.logical and not self.lglob):
            mbar_wait(_bar(base, B_NFULL + qi % NCR), Uint32((qi // NCR) & 1))
            n = Int32(ld_shared_u32(base + Uint32(OFF_NCNT) + Uint32(4 * (qi % NCR))))
        else:
            n = lens[row]
        return n

    # ------------------------------------------------------------------ MMA
    @cute.jit
    def qk_loop(self, base, lane, taddr, n_mine, lengths, cta):
        """QK(u) as soon as S(u - 1) has been loaded and stage u has landed."""
        lptr = cute.make_ptr(Int32, lengths, cute.AddressSpace.gmem, assumed_align=4)
        lens = cute.make_tensor(lptr, cute.make_layout(1 << 30))
        u = Int32(0)
        for qi in range(n_mine):
            subs = _subs(self.ntok(base, lens, cta + qi * self.grid, qi))
            # pair qi's Q (latent + RoPE, buffer qi % 2) landed: SS A operands of its QKs
            mbar_wait(_bar(base, B_QFULL + qi % 2), Uint32((qi // 2) & 1))
            for i in range(subs):
                if not self.qkh:
                    if u >= 1:
                        if cutlass.const_expr(self.nbs):
                            named_bar(Uint32(NB_SFREE), Uint32(32 + 128))
                        else:
                            mbar_wait(_bar(base, B_SFREE + (u - 1) % 2),
                                      Uint32(((u - 1) // 2) & 1))
                        tc_fence_after()
                self.ss(base, cta, lane, u, 24, 2)
                self.qk(base, lane, taddr, u, qi, i == subs - 1, cta)
                u = u + 1
        if cutlass.const_expr(self.nbs and not self.qkh):
            if u >= 1:  # the last subtile's S-free generation
                named_bar(Uint32(NB_SFREE), Uint32(32 + 128))

    @cute.jit
    def qk(self, base, lane, taddr, u, qi, last, cta):
        s = u % NS
        st = base + Uint32(OFF_KV) + Uint32(s) * Uint32(STAGE64)
        self.ss(base, cta, lane, u, 16, 2)
        mbar_wait(_bar(base, B_KVFULL + s), Uint32((u // NS) & 1))
        self.ss(base, cta, lane, u, 20, 2)
        if cutlass.const_expr(self.cpa in (1, 2, 3, 6)):
            fence_async_smem()  # RoPE chunks written by cp.async (generic proxy)
        tc_fence_after()
        sc = taddr + Uint32(C_S)
        qs = base + Uint32(OFF_QS) + Uint32(qi % 2) * Uint32(QS_BYTES)
        bd0 = Uint64(SDESC_SW128) | Uint64(st >> Uint32(4))
        if cutlass.const_expr(self.qkh):
            self.qk_halves(base, taddr, u, qi, last, sc, qs, bd0)
        else:
            qn = base + Uint32(OFF_QN) + Uint32(qi % 2) * Uint32(QN_BYTES)
            for j in cutlass.range_constexpr(4):
                bd = bd0 + Uint64(j * 512)
                aq0 = Uint64(SDESC_SW128) | Uint64((qn + Uint32(j * ATOM)) >> Uint32(4))
                for k2 in cutlass.range_constexpr(2):
                    if cutlass.const_expr(not self.no_mma):
                        mma_ss_e(sc, aq0 + Uint64(k2 * 4), bd + Uint64(k2 * 4), Uint32(IDESC_QK),
                                 Uint32(1 if (j + k2) > 0 else 0))
            ad = Uint64(SDESC_SW64) | Uint64(qs >> Uint32(4))
            bd = (bd0 + Uint64(4 * 512)) ^ Uint64(SDESC_SW128 ^ SDESC_SW64)
            if cutlass.const_expr(not self.no_mma):
                mma_ss_e(sc, ad, bd, Uint32(IDESC_QK), Uint32(1))
            self.ss(base, cta, lane, u, 17, 2)
            commit_e(_bar(base, B_SFULL + u % 2))
            if last:
                commit_e(_bar(base, B_QREMPTY + qi % 2))
            if cutlass.const_expr(self.pvd):
                if cutlass.const_expr(self.pvs):
                    commit_e(_bar(base, B_QKI + u % 8))
                elif lane == 0:
                    mbar_arrive(_bar(base, B_QKI + u % 8))

    @cute.jit
    def qk_halves(self, base, taddr, u, qi, last, sc, qs, bd0):
        """QK(u) as two N = 32 halves (keys 0-31 -> S columns 0-31, keys 32-63 -> 32-63),
        half h issued once the softmax has loaded half h of S(u - 1)."""
        idesc = (1 << 4) | (32 >> 3 << 17) | (128 >> 4 << 24) | (1 << 29)
        for hf in cutlass.range_constexpr(2):
            if u >= 1:
                fb = B_SFREE if hf == 0 else B_SFREE1
                mbar_wait(_bar(base, fb + (u - 1) % 2), Uint32(((u - 1) // 2) & 1))
                tc_fence_after()
            sch = sc + Uint32(32 * hf)
            for j in cutlass.range_constexpr(4):
                bd = bd0 + Uint64(j * 512 + 256 * hf)
                for k2 in cutlass.range_constexpr(2):
                    if cutlass.const_expr(not self.no_mma):
                        mma_ts_e(sch, taddr + Uint32(C_Q + 32 * j + 16 * k2),
                                 bd + Uint64(k2 * 4), Uint32(idesc),
                                 Uint32(1 if (j + k2) > 0 else 0))
            ad = Uint64(SDESC_SW64) | Uint64(qs >> Uint32(4))
            bd = (bd0 + Uint64(4 * 512 + 128 * hf)) ^ Uint64(SDESC_SW128 ^ SDESC_SW64)
            if cutlass.const_expr(not self.no_mma):
                mma_ss_e(sch, ad, bd, Uint32(idesc), Uint32(1))
            commit_e(_bar(base, (B_SFULL if hf == 0 else B_SFULL1) + u % 2))
        if last:
            commit_e(_bar(base, B_QREMPTY + qi % 2))

    @cute.jit
    def pv_loop(self, base, lane, taddr, n_mine, lengths, cta):
        """PV(u) once the owning softmax warpgroup released it (P written, O^T
        rescaled if needed); P^T is fetched once into the B collector."""
        lptr = cute.make_ptr(Int32, lengths, cute.AddressSpace.gmem, assumed_align=4)
        lens = cute.make_tensor(lptr, cute.make_layout(1 << 30))
        u = Int32(0)
        for qi in range(n_mine):
            subs = _subs(self.ntok(base, lens, cta + qi * self.grid, qi))
            for i in range(subs):
                s = u % NS
                st = base + Uint32(OFF_KV) + Uint32(s) * Uint32(STAGE64)
                self.ss(base, cta, lane, u, 7, 4)
                if cutlass.const_expr(self.pvd):
                    if i + self.pvd < subs:
                        v = u + self.pvd
                        mbar_wait(_bar(base, B_QKI + v % 8), Uint32((v // 8) & 1))
                self.ss(base, cta, lane, u, 15, 4)
                mbar_wait(_bar(base, B_OREADY + u % NP), Uint32((u // NP) & 1))
                self.ss(base, cta, lane, u, 18, 4)
                if cutlass.const_expr(self.cpa in (2, 3, 6)):
                    fence_async_smem()  # V chunks written by cp.async (generic proxy)
                tc_fence_after()
                pbuf = base + Uint32(OFF_P) + Uint32(u % NP) * Uint32(P_BYTES)
                bd = Uint64(SDESC_SW64) | Uint64(pbuf >> Uint32(4))
                ad0 = Uint64(SDESC_SW128) | Uint64(st >> Uint32(4))
                for b in cutlass.range_constexpr(4):
                    if i == 0:
                        mbar_wait(_bar(base, B_OFREE + b), Uint32((qi & 1) ^ 1))
                        tc_fence_after()
                    acc = Uint32(1)
                    if i == 0:
                        acc = Uint32(0)
                    op = "fill" if b == 0 else ("lastuse" if b == 3 else "use")
                    if cutlass.const_expr(not self.no_mma and not self.nopv):
                        mma_cb_e(taddr + Uint32(C_O + 128 * b), ad0 + Uint64(b * 512), bd,
                                 Uint32(IDESC_PV), acc, op)
                self.ss(base, cta, lane, u, 19, 4)
                commit_e(_bar(base, B_KVEMPTY + s))
                commit_e(_bar(base, B_PEMPTY + u % NP))
                if i == subs - 1:
                    commit_e(_bar(base, B_OFULL))
                u = u + 1

    # ------------------------------------------------------------------ softmax
    @cute.jit
    def softmax(self, base, tid, warp, lane, taddr, n_mine, lengths, cta, scale_log2,
                out_scale, tm_o, maskp, mstride):
        lptr = cute.make_ptr(Int32, lengths, cute.AddressSpace.gmem, assumed_align=4)
        lens = cute.make_tensor(lptr, cute.make_layout(1 << 30))
        wg = warp // 4
        sp = warp % 4
        h = tid % 128  # TMEM lane: row = 64 x token + head (S) / dim (O^T)
        tk = h // HT  # this thread's token in the pair
        lane_addr = taddr + (Uint32(sp * 32) << Uint32(16))
        real_m = h < (0 if self.no_math else H)
        xv = cute.make_rmem_tensor((64,), Float32)
        u = Int32(0)
        for qi in range(n_mine):
            row = cta + qi * self.grid
            n = self.ntok(base, lens, row, qi)
            more_tok = Int32(0)
            if qi + 1 < n_mine:
                more_tok = Int32(1)
            subs = _subs(n)
            mp_last = Float32(-1e30)  # m - P_PRE that this WG's l is relative to (-1e30: none yet)
            lw = Float32(0.0)
            # mask words of (pair, subtile, token): [pairs][mstride][2 tokens][2 x u32]
            mrow = maskp + (Int64(row) * Int64(mstride) * Int64(2) + Int64(tk)) * Int64(8)
            # mask words one own subtile ahead (an L2 round trip each)
            ip = (wg + 2 - u % 2) % 2
            if ip > subs - 1:
                ip = subs - 1
            nw0, nw1 = ld_global_v2_s32(mrow + Int64(ip) * Int64(16))
            for i in range(subs):
                if u % 2 == wg:
                    mo = Int32(1)
                    if i == subs - 1:
                        mo = more_tok
                    w0 = nw0
                    w1 = nw1
                    ip = i + 2
                    if ip > subs - 1:
                        ip = subs - 1
                    nw0, nw1 = ld_global_v2_s32(mrow + Int64(ip) * Int64(16))
                    compiler_fence()
                    mp_last, lw = self.sub(base, warp, lane, wg, sp, h, lane_addr, real_m, xv,
                                           scale_log2, u, i, n, mo, mp_last, lw, cta, w0, w1)
                u = u + 1
            # ---- pair end. The WG owning the last subtile (u - 1) combines
            # l = l0 2^(m0 - m) + l1 2^(m1 - m), m = max(m0, m1) and runs the epilogue (in
            # the pair's Q latent buffer: all its QKs are done); the other WG hands over (l, m).
            owner = (u - 1) % 2 == wg
            tok = base + Uint32(OFF_TOK0)
            if qi % 2 == 1:
                tok = base + Uint32(OFF_TOK1)
            # pair-parity barriers 9 / 14, both warpgroups (256 threads)
            xbar = Uint32(9) + Uint32(5) * Uint32(qi % 2)
            st_shared_f32(tok + Uint32((wg * 2 * H + h) * 4), lw)
            st_shared_f32(tok + Uint32((wg * 2 * H + H + h) * 4), mp_last)
            if owner:
                named_bar(xbar, 256)
                o = 1 - wg
                l1 = ld_shared_f32(tok + Uint32((o * 2 * H + h) * 4))
                m1 = ld_shared_f32(tok + Uint32((o * 2 * H + H + h) * 4))
                mf = cute.arch.fmax(mp_last, m1)
                lt = lw * ex2(mp_last - mf) + l1 * ex2(m1 - mf)
                iv = Float32(0.0)
                if lt > Float32(0.0):
                    iv = out_scale / lt
                st_shared_f32(base + Uint32(OFF_INV + h * 4), iv)
            else:
                named_bar_arrive(xbar, 256)
            if owner:
                if cutlass.const_expr(not self.epw):
                    if qi > 0:
                        mbar_wait(_bar(base, B_EPIDONE), Uint32((qi - 1) & 1))
                self.epilogue(base, wg, sp, lane, lane_addr, qi, cta, tm_o, u - 1)

    @cute.jit
    def sub(self, base, warp, lane, wg, sp, h, lane_addr, real_m, xv, scale_log2, u, i, n,
            more, mp_last, lw, cta, w0, w1):
        """Subtile u (subtile i of its pair) on WG u % 2; w0 / w1: this row's token's 64-bit
        mask of the subtile's union rows. Returns (m, l) of this WG."""
        s_addr = lane_addr + Uint32(C_S)
        mbar_wait(_bar(base, B_SFULL + u % 2), Uint32((u // 2) & 1))
        tc_fence_after()
        sm = tmem_ld_max64(s_addr)
        for k in cutlass.range_constexpr(64):
            xv[k] = sm[k]
        smax = sm[64]
        tc_fence_before()
        cute.arch.sync_warp()
        if lane == 0:
            mbar_arrive(_bar(base, B_SFREE + u % 2))
        mbx = base + Uint32(OFF_MBOX)
        grow = Int32(0)
        alpha = Float32(1.0)
        mp = Float32(-1e30)
        if real_m:
            xm = smax * scale_log2
            # rows of the union this token did not select: -inf (warp-uniform branch: a warp
            # is one token)
            if (w0 & w1) != Int32(-1):
                for k in cutlass.range_constexpr(32):
                    if (w0 >> Int32(k)) & Int32(1) == Int32(0):
                        xv[k] = Float32(-math.inf)
                    if (w1 >> Int32(k)) & Int32(1) == Int32(0):
                        xv[32 + k] = Float32(-math.inf)
                xm = _tree_max([xv[k] for k in range(64)]) * scale_log2
            # lazy-max decision after the previous subtile's (other WG) decision
            if u >= 1:
                named_bar(Uint32(1 + sp + 4 * (1 - wg)), 64)
            mprev = ld_shared_f32(mbx + Uint32(((u + 1) % 2) * H * 4 + h * 4))
            if i == 0:
                mprev = Float32(-1e30)
            mp = mprev
            if mprev <= Float32(-1e30):
                # no selected row of this token yet: O and l are zero, no rescale
                if xm > Float32(-1e30):
                    mp = xm - Float32(P_PRE)
            elif xm - mprev > Float32(P_PRE + THR):
                grow = Int32(1)
                mp = xm - Float32(P_PRE)
                alpha = ex2(mprev - mp)
            st_shared_f32(mbx + Uint32((u % 2) * H * 4 + h * 4), mp)
            if more != 0:  # a subtile follows (this pair's or the next pair's)
                named_bar_arrive(Uint32(1 + sp + 4 * wg), 64)
            if mp != mp_last:
                lw = lw * ex2(mp_last - mp)
                mp_last = mp
        # publish the heads that grew (ballot masks, alphas) and OR them over the WG
        # here, where the warps are already in step; the rescale runs after P
        par = Uint32(wg * 2) + Uint32((u // 2) % 2)
        gm = base + Uint32(OFF_GMASK) + par * Uint32(16)
        alb = base + Uint32(OFF_AL) + par * Uint32(H * 4)
        gw = ballot(Uint32(grow))
        anyg = Uint32(0)
        if cutlass.const_expr(not self.ca):
            if lane == 0 and sp < 4:
                st_shared_u32(gm + Uint32(4 * sp), gw)
            if grow != 0:
                st_shared_f32(alb + Uint32(h * 4), alpha)
            anyg = bar_red_or(Uint32(10 + wg), Uint32(128), Uint32(grow))
        self.ss(base, cta, lane, u, 8 * wg + 3, 1)
        if u >= NP:
            mbar_wait(_bar(base, B_PEMPTY + u % NP), Uint32((u // NP - 1) & 1))
        if cutlass.const_expr(self.ca):
            # ca: publish after PEMPTY(u - NP): the slot (par) of subtile u was last read by
            # the correction warps for u - 4, which arrived OREADY(u - 4) before PV(u - 4)
            # and hence before PEMPTY(u - 3) <= PEMPTY(u - NP) completed
            if lane == 0 and sp < 3:
                st_shared_u32(gm + Uint32(4 * sp), gw)
            if grow != 0:
                st_shared_f32(alb + Uint32(h * 4), alpha)
        self.ss(base, cta, lane, u, 8 * wg + 4, 1)
        if real_m:
            pbuf = base + Uint32(OFF_P) + Uint32(u % NP) * Uint32(P_BYTES)
            a0, a1 = Float32(0.0), Float32(0.0)
            b0, b1 = Float32(0.0), Float32(0.0)
            nmp = Float32(0.0) - mp
            for k in cutlass.range_constexpr(32):
                xv[2 * k], xv[2 * k + 1] = ffma2(xv[2 * k], xv[2 * k + 1], scale_log2,
                                                 scale_log2, nmp, nmp)
            for ch in cutlass.range_constexpr(4):
                w = []
                for q in cutlass.range_constexpr(4):
                    k = 16 * ch + 4 * q
                    if cutlass.const_expr(self.nex):  # timing only: FMUL instead of MUFU
                        h0, z0 = Float32(0.5), Float32(-0.0)
                        p0, p1 = ffma2(xv[k], xv[k + 1], h0, h0, z0, z0)
                        p2, p3 = ffma2(xv[k + 2], xv[k + 3], h0, h0, z0, z0)
                    else:
                        p0 = ex2(xv[k])
                        p1 = ex2(xv[k + 1])
                        p2 = ex2(xv[k + 2])
                        p3 = ex2(xv[k + 3])
                    a0, a1 = fadd2(a0, a1, p0, p1)
                    b0, b1 = fadd2(b0, b1, p2, p3)
                    w.append(cvt_e4m3x2(p0, p1) | (cvt_e4m3x2(p2, p3) << Uint32(16)))
                st_shared_v4(pbuf + Uint32(h * 64) + (
                    (Uint32(ch) ^ ((Uint32(h) >> Uint32(1)) & Uint32(3))) << Uint32(4)),
                    w[0], w[1], w[2], w[3])
            a0, a1 = fadd2(a0, a1, b0, b1)
            lw = lw + (a0 + a1)
        self.ss(base, cta, lane, u, 8 * wg + 5, 1)
        # heads of this subtile that grew: rescale their O^T columns (one per block)
        # after PV(u - 1), before PV(u); every other column has alpha = 1
        if cutlass.const_expr(self.norescale or self.ca):
            anyg = Uint32(0)
        if anyg != Uint32(0):
            mbar_wait(_bar(base, B_PEMPTY + (u - 1) % NP), Uint32(((u - 1) // NP) & 1))
            self.ss(base, cta, lane, u, 26, 32)
            tc_fence_after()
            for w in cutlass.range_constexpr(3 if self.rb == 2 else 0):
                # rb 2: a 32-head group with any grown head is rescaled whole: per block one
                # 32-column load, x alpha (1.0 for heads that did not grow: exact), one store
                m = ld_shared_u32(gm + Uint32(4 * w))
                if m != Uint32(0):
                    al = []
                    for j in cutlass.range_constexpr(32):
                        a = Float32(1.0)
                        if (m >> Uint32(j)) & Uint32(1) != Uint32(0):
                            a = ld_shared_f32(alb + Uint32(4 * (32 * w + j)))
                        al.append(a)
                    for b in cutlass.range_constexpr(4):
                        cadr = lane_addr + Uint32(C_O + 128 * b + 32 * w)
                        ov = tmem_ld(cadr, 32)
                        tmem_st(cadr, [ov[j] * al[j] for j in range(32)])
            for w in cutlass.range_constexpr(3 if self.rb == 1 else 0):
                m = ld_shared_u32(gm + Uint32(4 * w))
                cb = lane_addr + Uint32(C_O + 32 * w)
                ab = alb + Uint32(4 * 32 * w)
                while m != Uint32(0):
                    j0 = bfind(m)
                    m = m ^ (Uint32(1) << j0)
                    j1, j2, j3 = j0, j0, j0
                    n1, n2, n3 = Uint32(0), Uint32(0), Uint32(0)
                    if m != Uint32(0):
                        j1 = bfind(m)
                        m = m ^ (Uint32(1) << j1)
                        n1 = Uint32(1)
                    if m != Uint32(0):
                        j2 = bfind(m)
                        m = m ^ (Uint32(1) << j2)
                        n2 = Uint32(1)
                    if m != Uint32(0):
                        j3 = bfind(m)
                        m = m ^ (Uint32(1) << j3)
                        n3 = Uint32(1)
                    v = tmem_ld_o16(cb + j0, cb + j1, cb + j2, cb + j3)
                    a0 = ld_shared_f32(ab + j0 * Uint32(4))
                    a1 = ld_shared_f32(ab + j1 * Uint32(4))
                    a2 = ld_shared_f32(ab + j2 * Uint32(4))
                    a3 = ld_shared_f32(ab + j3 * Uint32(4))
                    tmem_st_o4_nw(cb + j0, v[0] * a0, v[1] * a0, v[2] * a0, v[3] * a0)
                    if n1 != Uint32(0):
                        tmem_st_o4_nw(cb + j1, v[4] * a1, v[5] * a1, v[6] * a1, v[7] * a1)
                    if n2 != Uint32(0):
                        tmem_st_o4_nw(cb + j2, v[8] * a2, v[9] * a2, v[10] * a2, v[11] * a2)
                    if n3 != Uint32(0):
                        tmem_st_o4_nw(cb + j3, v[12] * a3, v[13] * a3, v[14] * a3, v[15] * a3)
                    tmem_wait_st()
            for w in cutlass.range_constexpr(0 if self.rb else 4):
                m = ld_shared_u32(gm + Uint32(4 * w))
                while m != Uint32(0):
                    j = bfind(m)
                    m = m ^ (Uint32(1) << j)
                    hh = Uint32(32 * w) + j
                    al = ld_shared_f32(alb + hh * Uint32(4))
                    col = lane_addr + Uint32(C_O) + hh
                    o0, o1, o2, o3 = tmem_ld_o4(col)
                    tmem_st_o4(col, o0 * al, o1 * al, o2 * al, o3 * al)
            self.ss(base, cta, lane, u, 27, 32)
            tc_fence_before()
        fence_async_smem()
        cute.arch.sync_warp()
        self.ss(base, cta, lane, u, 8 * wg + 6, 1)
        if lane == 0:
            if cutlass.const_expr(self.ca):
                mbar_arrive(_bar(base, B_CREQ + u % NP))
            else:
                mbar_arrive(_bar(base, B_OREADY + u % NP))
        self.ss(base, cta, lane, u, 26, 16)
        return mp_last, lw

    @cute.jit
    def corr_loop(self, base, pw, lane, cta, n_mine, lens):
        """ca: correction warp for TMEM sub-partition sp = warp % 4 (O^T dims 32 sp ..
        32 sp + 31 of every block). Per subtile u: wait for the softmax warpgroup's
        B_CREQ(u) (masks / alphas published, P written); if any head grew, wait for PV(u - 1)
        and multiply the grown heads' O^T columns by alpha (the same FP32 products as the
        in-warpgroup rescale); then release PV(u) (B_OREADY)."""
        warp = pw + (W_Q + 2)
        sp = warp % 4
        taddr = ld_shared_u32(base + Uint32(OFF_TMEM))
        lane_addr = Uint32(cute.arch.make_warp_uniform(taddr)) + (Uint32(sp * 32) << Uint32(16))
        u = Int32(0)
        for qi in range(n_mine):
            subs = _subs(self.ntok(base, lens, cta + qi * self.grid, qi))
            for i in range(subs):
                mbar_wait(_bar(base, B_CREQ + u % NP), Uint32((u // NP) & 1))
                par = Uint32((u % 2) * 2) + Uint32((u // 2) % 2)
                gm = base + Uint32(OFF_GMASK) + par * Uint32(16)
                alb = base + Uint32(OFF_AL) + par * Uint32(H * 4)
                g0 = ld_shared_u32(gm)
                g1 = ld_shared_u32(gm + Uint32(4))
                g2 = ld_shared_u32(gm + Uint32(8))
                if cutlass.const_expr(self.ca == 2):
                    g0, g1, g2 = Uint32(0), Uint32(0), Uint32(0)
                if (g0 | g1 | g2) != Uint32(0):
                    if cutlass.const_expr(self.ca != 3):
                        mbar_wait(_bar(base, B_PEMPTY + (u - 1) % NP),
                                  Uint32(((u - 1) // NP) & 1))
                    tc_fence_after()
                    for w in cutlass.range_constexpr(3):
                        m = g0
                        if cutlass.const_expr(w == 1):
                            m = g1
                        if cutlass.const_expr(w == 2):
                            m = g2
                        while m != Uint32(0):
                            j = bfind(m)
                            m = m ^ (Uint32(1) << j)
                            hh = Uint32(32 * w) + j
                            al = ld_shared_f32(alb + hh * Uint32(4))
                            col = lane_addr + Uint32(C_O) + hh
                            o0, o1, o2, o3 = tmem_ld_o4(col)
                            tmem_st_o4(col, o0 * al, o1 * al, o2 * al, o3 * al)
                    tc_fence_before()
                cute.arch.sync_warp()
                if lane == 0:
                    mbar_arrive(_bar(base, B_OREADY + u % NP))
                u = u + 1

    @cute.jit
    def epilogue(self, base, wg, sp, lane, lane_addr, qi, cta, tm_o, ul):
        """O^T block b (lanes = dims, columns = heads) -> BF16 [heads x dims]: 16x256b
        TMEM loads give each thread two adjacent heads of one dim (an m8n8 b16
        fragment with dims as rows), scaled by s / l and packed; stmatrix.trans writes
        head rows into two SW128 [96 x 64 dims] staging halves (the Q latent atoms 0-1
        staging), one TMA store each. Block b is released once read."""
        row = cta + qi * self.grid
        mbar_wait(_bar(base, B_OFULL), Uint32(qi & 1))
        self.ss(base, cta, lane, ul, 26, 1)
        tc_fence_after()
        bid = Uint32(10 + wg)
        named_bar(bid, 128)  # 1/l of every head written
        self.ss(base, cta, lane, ul, 27, 1)
        t4 = lane % 4
        j = lane % 8
        mk = lane // 8  # matrix this lane addresses in stmatrix.x4
        inv_base = base + Uint32(OFF_INV)
        # epb: 1/l of this thread's 24 heads loaded once (the same for every block)
        invs = []
        if cutlass.const_expr(self.epb):
            for c in cutlass.range_constexpr(4):
                for g in cutlass.range_constexpr(4):
                    invs.append(ld_shared_v2f(inv_base + Uint32((32 * c + 8 * g + 2 * t4) * 4)))
        for b in cutlass.range_constexpr(4):
            # staging halves alternate between Q atoms 0-1 and 2-3 (block b % 2): block
            # b reuses block b - 2's buffer once its two stores have read it
            if cutlass.const_expr(self.epw):
                # The store warp releases each use of a half (B_EPIFREE, 2 completions per
                # token): block b waits for the previous use's release, completion 2 qi
                # (block b - 2, parity 0) or, for b < 2, 2 qi - 1 (block b + 2 of token
                # qi - 1, parity 1; none for the CTA's first token). Every use waits, so
                # the producer is never two completions ahead on B_EPIFULL / B_EPIFREE and
                # both parity waits are exact. (Waiting only for b >= 2 let a token's b < 2
                # blocks overwrite a half before its stores read it and, two completions
                # ahead, hang epi_store on an aliased parity: the startup stall.)
                if cutlass.const_expr(b >= 2):
                    mbar_wait(_bar(base, B_EPIFREE + b % 2), Uint32(0))
                elif qi > 0:
                    mbar_wait(_bar(base, B_EPIFREE + b % 2), Uint32(1))
            elif cutlass.const_expr(b >= 2):
                if sp == 0 and lane == 0:
                    bulk_wait_read2()
                named_bar(bid, 128)
            if cutlass.const_expr(self.noepi):
                tc_fence_before()
                cute.arch.sync_warp()
                if lane == 0:
                    mbar_arrive(_bar(base, B_OFREE + b))
            else:
                for hh in cutlass.range_constexpr(2):
                    d0 = 32 * sp + 16 * hh  # first dim (lane) of this 16-lane half
                    ha = lane_addr + Uint32(16 * hh << 16) + Uint32(C_O + 128 * b)
                    if cutlass.const_expr(self.epb):
                        vh = tmem_ld16x256x4(ha, ha + Uint32(32), ha + Uint32(64), ha + Uint32(96))
                    for c in cutlass.range_constexpr(4):
                        if cutlass.const_expr(self.epb):
                            v = vh[16 * c:16 * c + 16]
                        else:
                            v = tmem_ld16x256(ha + Uint32(32 * c))
                        if cutlass.const_expr(hh == 1 and c == 3):
                            tc_fence_before()
                            cute.arch.sync_warp()
                            if lane == 0:
                                mbar_arrive(_bar(base, B_OFREE + b))
                        frag = []
                        for g in cutlass.range_constexpr(4):
                            if cutlass.const_expr(self.epb):
                                # packed products (+ -0.0: exactly v * i, signed zeros included)
                                i0, i1 = invs[4 * c + g]
                                p0, p1 = ffma2(v[4 * g], v[4 * g + 1], i0, i1, Float32(-0.0),
                                               Float32(-0.0))
                                p2, p3 = ffma2(v[4 * g + 2], v[4 * g + 3], i0, i1, Float32(-0.0),
                                               Float32(-0.0))
                                frag.append(bf16x2(p0, p1))
                                frag.append(bf16x2(p2, p3))
                            else:
                                i0, i1 = ld_shared_v2f(inv_base + Uint32((32 * c + 8 * g + 2 * t4) * 4))
                                frag.append(bf16x2(v[4 * g] * i0, v[4 * g + 1] * i1))
                                frag.append(bf16x2(v[4 * g + 2] * i0, v[4 * g + 3] * i1))
                        for sx in cutlass.range_constexpr(2):
                            g = 2 * sx + mk // 2
                            dd = d0 + 8 * (mk % 2)  # first dim of the matrix (0-127)
                            hrow = 32 * c + 8 * g + j  # stored row = head
                            half = base + Uint32(OFF_QN) + Uint32(qi % 2) * Uint32(QN_BYTES) + Uint32((b % 2) * 2 * ATOM) + Uint32(
                                dd // 64) * Uint32(H * 128)
                            addr = half + Uint32(hrow * 128) + (
                                ((Uint32((dd % 64) // 8)) ^ (Uint32(hrow) & Uint32(7))) << Uint32(4))
                            stmatrix_t4(addr, frag[4 * sx], frag[4 * sx + 1], frag[4 * sx + 2],
                                        frag[4 * sx + 3])
            fence_async_smem()
            named_bar(bid, 128)
            self.ss(base, cta, lane, ul, 28 + b, 1)
            if sp == 0 and lane == 0:
                if cutlass.const_expr(self.epw):
                    mbar_arrive(_bar(base, B_EPIFULL + b % 2))
                elif cutlass.const_expr(not self.no_store):
                    assert False, "pairs: epw store warp only"
        if cutlass.const_expr(not self.epw):
            if sp == 0 and lane == 0:
                bulk_wait_read0()
                mbar_arrive(_bar(base, B_EPIDONE))

    @cute.jit
    def epi_store(self, base, lane, cta, n_mine, tm_o, metap):
        """epw: per pair, block b's staging half b % 2 (in the pair's Q latent buffer) -> one TMA
        store per 64-dim chunk and token (a request's odd last token stores only its own 64
        rows) once the owner warpgroup wrote it (B_EPIFULL); the half is released
        (B_EPIFREE) and, after block 3, the buffer (B_EPIDONE: the Q warp's Q load of pair
        qi + 2) once the stores have read it."""
        for qi in range(n_mine):
            row = cta + qi * self.grid
            r0 = ld_global_s32_pred(metap + Int64(row) * Int64(16), Int32(1))
            nr = ld_global_s32_pred(metap + Int64(row) * Int64(16) + Int64(4), Int32(1))
            stg = base + Uint32(OFF_QN) + Uint32(qi % 2) * Uint32(QN_BYTES)
            for b in cutlass.range_constexpr(4):
                mbar_wait(_bar(base, B_EPIFULL + b % 2), Uint32(b // 2))
                if lane == 0:
                    if cutlass.const_expr(not self.no_store):
                        for hf in cutlass.range_constexpr(2):
                            for t in cutlass.range_constexpr(2):
                                if t < nr:
                                    tma_store2d(tm_o, stg + Uint32((b % 2) * 2 * ATOM + hf * H * 128
                                                                   + t * HT * 128),
                                                Int32(128 * b + 64 * hf), (r0 + t) * HT)
                    bulk_wait_read0()
                    mbar_arrive(_bar(base, B_EPIFREE + b % 2))
                    if cutlass.const_expr(b == 3):
                        mbar_arrive(_bar(base, B_EPIDONE))
                cute.arch.sync_warp()
