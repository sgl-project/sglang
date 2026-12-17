# SPDX-License-Identifier: Apache-2.0
# MOEC4: engine E4 for the TEP4 fused per-rank MoE core (Qwen3.8-Flash-Next decode, VR200, M <= 8 rows). Prologue =
# MOEC3's IslTep (router over 512 experts, top-10, tables of the rank's 128 local experts, TP4 shared expert, gate),
# unchanged; the FC part (D3 / TcGemm-style claims + ring + flags) is replaced by a static, ring-free engine.
"""Per CTA (one per SM, 256 threads). After the tables (nv local experts, tile v = expert vinfo[v]):

FC1 job j < 20 nv (v = j // 20, 128-row block jb = j % 20 // 2, half h = j % 2) -> CTA j % G: W13 rows
    [128 jb + 64 h, +64) x K 2560 (4 TMA stages of 20 KB, all issued at once) + the 128-row block's scale atoms (20 KB);
    M=128 UMMA with the half at MMA rows 64h.. (A start - 4096 B when h = 1), so the scale atoms and D3's epilogue lane
    mapping hold; B = all M rows of x (N = 8). Warps 2h, 2h+1: SwiGLU + NVFP4 (D3's recipe, bitwise) -> LL lines.
FC2 unit j2 < 20 nv (v = j2 // 20, 128-row W2 block u = j2 % 20) -> CTA j2 % G: weights issued right after the CTA's
    FC1 job; staging warps 5-6 poll the 40 x M LL lines of v (32 B = four [payload, tag] 8-byte words, one relaxed
    8-byte-atomic store each) into the B operand; UMMA K 640; warps 0-3: bf16(alpha2 * acc) rows routed to v -> g2.
LL line of (v, 32-row FC1 block blk, row m): [nvfp4 lo, tag] [nvfp4 hi, tag] [scale byte, tag] [0, tag].
Overflow (more than one job / unit per CTA): the slot is reused after the previous MMA's commit (L2-prefetched).
Outputs are the served finalize-AR inputs (g2 rows at e2p, e2p, weights, shared partial, gate), as IslTep.
Roles: warps 0-3 shared down then epilogues, 4 UMMA, 5 x staging + poll, 6 poll, 7 TMA producer. Spins bounded (trap).
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int16, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from . import q38fce_isl_tep as itp
from . import q38fce_tcg_moe as d3
from .q38fce_isl_tep import C_R, C_S, DCH_T, IS, NLOC, NPT, PMAX_T, _trap
from .q38fce_island import (CPL, NR, SPIN_NS, _RT_BAR, _TAB_BAR, as_f32, bar_arrive, bar_sync, f32_bits, fma_f32,
                            hi_f, ld_global_cg, ld_global_v4, ld_shared_v4, lo_f, popc, sel_eq, st_global_u16)
from .q38fce_tcg_moe import (E, EPI_WARPS, FLT_MAX, H, I, LOG2E, MMA_WARP, PROD_WARP, RCP6, STG_WARP, SW_64B, SW_NONE,
                         THREADS, TMEM_COLS, TOPK, TS_SLOTS, _asm, _fence_after, _fence_before, _gtimer, _i32, _i64,
                         _ldg, _smem, _smid, abs_f32, add_f32, bf16_bits_from_f32, bulk_g2s, cvt_e2m1x2, cvt_e4m3_byte,
                         desc_bits, e4m3_byte_to_f32, fmin_nan, gptr, instr_desc_nvf4, ld_acc, max_f32, mul_f32, sptr,
                         tma_3d)

J1E = 20                      # FC1 64-row jobs per expert (W13 1280 rows)
J2E = H // 128                # FC2 128-row units per expert (20)
NBLK = 2 * I // 32            # 32-row W13 blocks per expert = 16-column H blocks (40)
NJ = 6                        # jobs / units per CTA (accumulators): M <= 6 rows (k5 verify) at 212 CTAs
A1_STAGE = 5 * 64 * 64        # one K stage of a 64-row FC1 job (5 chunks x 64 rows x 64 B)
SFA_STAGE = 10 * 512          # one stage's scale atoms (10 UMMA K steps x 512 B)
A2_BYTES = 5 * 128 * 64       # FC2 unit: 128 rows x K 640
B1_BYTES = (H // 32) * 128    # x operand: 80 K columns of 16 B x 8 rows
B2_BYTES = (I // 32) * 128    # FC2 operand: 20 K columns x 8 rows
B2SLOT = B2_BYTES + 10 * 128 + 384
ACC1, ACC2, SF1, SF2 = 0, 8 * NJ, 16 * NJ, 16 * NJ + 320     # TMEM columns (SF2 + 80 <= 512)
BF1, BF2, BBX, BB2, BAC1, BAC2 = 0, 4, 5, 6, 8, 8 + NJ  # mbarrier indices
NBAR = 8 + 2 * NJ
TS_POLL, TS_FC1DATA, TS_FC2W = 3, 14, 15
LDQ = "relaxed.gpu"


# ------------------------------------------------------------------------------------------------- inline PTX
@dsl_user_op
def st_ll(addr, d0, d1, d2, d3_, tag, *, loc=None, ip=None):
    """Four [payload, tag] 8-byte words at addr (two v2.b64 stores; each 8-byte element is single-copy atomic)."""
    _asm(None, [Int64(addr).ir_value(loc=loc, ip=ip)] + [_i32(v, loc, ip) for v in (d0, d1, d2, d3_, tag)],
         "{ .reg .b64 a, b, c, d; mov.b64 a, {$1, $5}; mov.b64 b, {$2, $5}; mov.b64 c, {$3, $5}; "
         f"mov.b64 d, {{$4, $5}}; st.{LDQ}.global.v2.b64 [$0], {{a, b}}; st.{LDQ}.global.v2.b64 [$0+16], {{c, d}}; }}",
         "l,r,r,r,r,r,~{memory}", loc, ip)


@dsl_user_op
def ld_ll(addr, tag, *, loc=None, ip=None):
    """(payload 0, payload 1, payload 2, all four tags == tag) of the LL line at addr."""
    res = _asm(llvm.StructType.get_literal([T.i32()] * 4), [Int64(addr).ir_value(loc=loc, ip=ip), _i32(tag, loc, ip)],
               "{ .reg .b64 a, b, c, d; .reg .b32 t0, t1, t2, t3, x; .reg .pred p; "
               f"ld.{LDQ}.global.v2.b64 {{a, b}}, [$4]; ld.{LDQ}.global.v2.b64 {{c, d}}, [$4+16]; "
               "mov.b64 {$0, t0}, a; mov.b64 {$1, t1}, b; mov.b64 {$2, t2}, c; mov.b64 {x, t3}, d; "
               "xor.b32 t0, t0, $5; xor.b32 t1, t1, $5; or.b32 t0, t0, t1; xor.b32 t2, t2, $5; or.b32 t0, t0, t2; "
               "xor.b32 t3, t3, $5; or.b32 t0, t0, t3; setp.eq.u32 p, t0, 0; selp.u32 $3, 1, 0, p; }",
               "=r,=r,=r,=r,l,r,~{memory}", loc, ip)
    return [Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def st_shared_v4(addr, a, b, c, d, *, loc=None, ip=None):
    _asm(None, [_i32(v, loc, ip) for v in (addr, a, b, c, d)], "st.shared.v4.u32 [$0], {$1, $2, $3, $4};",
         "r,r,r,r,r,~{memory}", loc, ip)


@dsl_user_op
def st_shared_v2(addr, a, b, *, loc=None, ip=None):
    _asm(None, [_i32(v, loc, ip) for v in (addr, a, b)], "st.shared.v2.u32 [$0], {$1, $2};", "r,r,r,~{memory}", loc, ip)


@dsl_user_op
def st_shared_u32(addr, a, *, loc=None, ip=None):
    _asm(None, [_i32(v, loc, ip) for v in (addr, a)], "st.shared.u32 [$0], $1;", "r,r,~{memory}", loc, ip)


@dsl_user_op
def st_shared_u8(addr, a, *, loc=None, ip=None):
    _asm(None, [_i32(v, loc, ip) for v in (addr, a)], "{ .reg .b16 t; cvt.u16.u32 t, $1; st.shared.u8 [$0], t; }",
         "r,r,~{memory}", loc, ip)


@dsl_user_op
def _ballot(x, *, loc=None, ip=None):
    """Warp ballot of (x != 0) (full mask; the caller is warp-converged)."""
    return Int32(_asm(T.i32(), [_i32(x, loc, ip)],
                      "{ .reg .pred p; setp.ne.b32 p, $1, 0; vote.sync.ballot.b32 $0, p, 0xffffffff; }", "=r,r", loc, ip))


@dsl_user_op
def nanosleep(ns: int, *, loc=None, ip=None):
    _asm(None, [], f"nanosleep.u32 {ns};", "~{memory}", loc, ip)


@dsl_user_op
def tma_prefetch_3d(tmap, x, y, z, *, loc=None, ip=None):
    _asm(None, [_i64(tmap, loc, ip)] + [_i32(v, loc, ip) for v in (x, y, z)],
         "cp.async.bulk.prefetch.tensor.3d.L2.global [$0, {$1, $2, $3}];", "l,r,r,r,~{memory}", loc, ip)


@dsl_user_op
def bulk_prefetch(src, n, *, loc=None, ip=None):
    _asm(None, [_i64(src, loc, ip), _i32(n, loc, ip)], "cp.async.bulk.prefetch.L2.global [$0], $1;", "l,r,~{memory}",
         loc, ip)


@dsl_user_op
def prefetch_tmap(tmap, *, loc=None, ip=None):
    _asm(None, [_i64(tmap, loc, ip)], "prefetch.tensormap [$0];", "l,~{memory}", loc, ip)


@cute.jit
def stage_x_unrolled(xq, xsf, b1, sfb1, M: cutlass.Constexpr):
    """One warp: x rows m < M (NVFP4 [M][H / 2], linear scales [M][H / 16]) -> B operand [80 K columns][8 rows][16 B]
    and its scales [40][8 rows][16 B] (4 B used); all loads first, then the smem stores."""
    lane = cute.arch.lane_idx()
    nx = (80 * M + 31) // 32
    ns = (40 * M + 31) // 32
    vs = []
    for it in cutlass.range_constexpr(nx):
        k = cutlass.min(lane + 32 * it, Int32(80 * M - 1))
        c = k // M
        vs.append(ld_global_v4(xq + Int64(k - c * M) * (H // 2) + c * 16))
    ss = []
    for it in cutlass.range_constexpr(ns):
        k = cutlass.min(lane + 32 * it, Int32(40 * M - 1))
        c = k // M
        ss.append(ld_global_cg(xsf + Int64(k - c * M) * (H // 16) + c * 4))
    for it in cutlass.range_constexpr(nx):
        k = lane + 32 * it
        if k < 80 * M:
            c = k // M
            v = vs[it]
            st_shared_v4(b1 + c * 128 + (k - c * M) * 16, v[0], v[1], v[2], v[3])
    for it in cutlass.range_constexpr(ns):
        k = lane + 32 * it
        if k < 40 * M:
            c = k // M
            st_shared_u32(sfb1 + c * 128 + (k - c * M) * 16, ss[it])


def _fce_stage_ptx(nkk: int, a_pitch: int, sfa: bool = True, sfb: bool = True, mma: bool = True, sbm: str = "",
                   k128: bool = False) -> str:
    """One stage: nkk SFA + SFB scale copies, nkk UMMAs (M 128, N 8, K 64 each, K order), optional commit; one elected
    thread. Operands: A smem base, accumulator, SFA / SFB TMEM, first-UMMA accumulate flag, instruction descriptor,
    SFA smem (nkk x 512 B atoms), B smem ([16 B K column][8 rows][16 B]), SFB smem (nkk x 128 B), commit mbarrier
    (0 = none). A: SW64 K-major, 64 B chunks `a_pitch` apart (8 rows per 512 B). sbm (MOEC14): SFB of K steps c, c+1 in
    one cp from the same smem atoms (LBO 128), UMMA columns unchanged: "4" = .4x256b (B rows 0-3 only, M <= 4), "r" =
    .128x256b with SBO 0 (rows 0-7 replicated into all 128 lanes). k128 (MOEC14): nkk / 2 UMMAs of K 128 (idesc bit 3,
    sm_107f), each over K steps 2j, 2j + 1 (one 64 B A chunk, SF columns 8j..8j+7). mma False: copies only (MOEC14 fix:
    the UMMA loop used to run anyway, because the instruction string reused the name `mma`)."""
    cpb = desc_bits(0, 128, SW_NONE)
    ab = desc_bits(16, 512, SW_64B)
    bb = desc_bits(16 * 8, 128, SW_NONE)
    t = ["{ .reg .pred e, p, q, r; .reg .b32 l, ta, tb" + (", ik" if k128 else "") + "; .reg .b64 dA, dSA, dB, dSB, da, db;",
         "elect.sync l|e, 0xffffffff; setp.ne.b32 p, $4, 0; setp.eq.b32 q, $4, $4; setp.ne.and.b32 r, $9, 0, e;",
         "cvt.u64.u32 dA, $0; shr.u64 dA, dA, 4; cvt.u64.u32 dSA, $6; shr.u64 dSA, dSA, 4;",
         "cvt.u64.u32 dB, $7; shr.u64 dB, dB, 4; cvt.u64.u32 dSB, $8; shr.u64 dSB, dSB, 4;"]
    if k128:
        t.append("or.b32 ik, $5, 8;")
    cp = "tcgen05.cp.cta_group::1.32x128b.warpx4"
    sbd = desc_bits(128, 128 if sbm == "4" else 0, SW_NONE)
    sbs = "tcgen05.cp.cta_group::1." + ("4x256b" if sbm == "4" else "128x256b")
    assert not sbm or nkk % 2 == 0
    for c in range(nkk):
        if sbm:
            if sfa:
                t.append(f"add.s64 da, dSA, {cpb + c * 512 // 16}; add.u32 ta, $2, {4 * c}; @e {cp} [ta], da;")
            if sfb and c % 2 == 0:
                t.append(f"add.s64 db, dSB, {sbd + c * 128 // 16}; add.u32 tb, $3, {4 * c}; @e {sbs} [tb], db;")
        elif sfa and sfb:
            t.append(f"add.s64 da, dSA, {cpb + c * 512 // 16}; add.u32 ta, $2, {4 * c}; @e {cp} [ta], da;"
                     f" add.s64 db, dSB, {cpb + c * 128 // 16}; add.u32 tb, $3, {4 * c}; @e {cp} [tb], db;")
        elif sfa:
            t.append(f"add.s64 da, dSA, {cpb + c * 512 // 16}; add.u32 ta, $2, {4 * c}; @e {cp} [ta], da;")
        elif sfb:
            t.append(f"add.s64 db, dSB, {cpb + c * 128 // 16}; add.u32 tb, $3, {4 * c}; @e {cp} [tb], db;")
    mi = "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16"
    assert not k128 or nkk % 2 == 0
    for j in range((nkk // 2 if k128 else 0) if mma else 0):
        t.append(f"add.s64 da, dA, {ab + (j * a_pitch) // 16}; add.s64 db, dB, {bb + (j * 512) // 16};"
                 f" add.u32 ta, $2, {8 * j}; add.u32 tb, $3, {8 * j};"
                 f" @e {mi} [$1], da, db, ik, [ta], [tb], {'p' if j == 0 else 'q'};")
    for kk in range((0 if k128 else nkk) if mma else 0):
        t.append(f"add.s64 da, dA, {ab + ((kk // 2) * a_pitch + (kk % 2) * 32) // 16};"
                 f" add.s64 db, dB, {bb + (kk * 256) // 16};"
                 f" add.u32 ta, $2, {4 * kk}; add.u32 tb, $3, {4 * kk};"
                 f" @e {mi} [$1], da, db, $5, [ta], [tb], {'p' if kk == 0 else 'q'};")
    commit = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"
    t.append(f"@r {commit} [$9]; }}")
    return " ".join(t)


@dsl_user_op
def _issue(a, acc, sfa_t, sfb_t, acc0, idesc, sfa_s, b_s, sfb_s, cbar, *, text: str, loc=None, ip=None):
    _asm(None, [_i32(v, loc, ip) for v in (a, acc, sfa_t, sfb_t, acc0, idesc, sfa_s, b_s, sfb_s, cbar)], text,
         ",".join(["r"] * 10) + ",~{memory}", loc, ip)


# ------------------------------------------------------------------------------------------------- layout
class _FceLayout:
    """Smem byte offsets. UMMA / tcgen05.cp operands first (their descriptors address < 256 KB), then the epilogue
    transpose buffers and the island prologue's regions (names as q38fce_island._IslLayout)."""

    def __init__(self, M, nb):
        r = d3._round_up
        o = 0
        self.b1 = o
        o += B1_BYTES
        self.sfb1 = o
        o += 40 * 128 + 384               # the last 512 B SFB copy reads 384 B past the 40 atoms
        o = r(o, 1024)
        assert o >= 4096                  # a h = 1 job's UMMA rows 0-63 read the 4 KB below a1 (unused rows)
        self.a1 = o
        o += 4 * A1_STAGE
        self.sfa1 = o                     # a h = 0 job's UMMA rows 64-127 read its first 4 KB (unused rows)
        o += 4 * SFA_STAGE
        self.a2 = o
        o += A2_BYTES
        self.sfa2 = o
        o += SFA_STAGE
        self.b2 = o
        o += 2 * B2SLOT
        assert o <= 256 * 1024 - 4096, o
        self.tbuf = o
        o += EPI_WARPS * 32 * (nb + 1) * 4
        o = r(o, 128)
        self.xs = o
        o += M * H * 2
        self.acts = o
        o += M * IS * 2
        self.mask = o
        o += E * 4
        self.poff = o
        o += E * 4
        self.ids = o
        o += 8 * TOPK * 4
        self.wts = o
        o += 8 * TOPK * 4
        self.e2p = o
        o += 8 * TOPK * 4
        self.p2t = o
        o += 8 * TOPK * nb * 4
        self.iw = o
        o += 16 * 4
        self.vinfo = o
        o += NLOC * 4
        self.misc = o
        o += d3.MISC_WORDS * 4
        o = r(o, 8)
        self.bar = o
        o += NBAR * 8
        self.xbar = o
        o += 8
        self.smem = r(o, 16)


class FceTep(itp.IslTep):
    """One TEP4 rank's MoE block (IslTep prologue + engine E4), M rows (constexpr), one persistent launch.
    opts: nox / nodot / nobar / fw (IslTep's probes), ps = poll with a 64 ns nanosleep between rounds, tmpf = prefetch
    the two tensor maps before the PDL wait, w2mid / w2late = issue the FC2 unit once FC1 stage 1 / 3 has landed,
    spread = FC2 unit j2 on CTA G - 1 - (j2 % G) (fills CTAs without an FC1 job first)."""

    def __init__(self, grid, smem_cap, M, nb=8, ts=False, opts=()):
        super().__init__(grid, 232448, M, nb=nb, ts=ts, opts=[o for o in opts if o in ("nox", "nodot", "nobar", "fw")])
        assert nb == 8 and M <= 8 and M * TOPK * J1E <= NJ * grid and SF2 + 80 <= TMEM_COLS
        self.opts = frozenset(opts)
        self.ps = "ps" in self.opts
        self.tmpf = "tmpf" in self.opts
        self.w2l = 3 if "w2late" in self.opts else (1 if "w2mid" in self.opts else -1)
        self.tk = False   # MOEC10 TKE (q38fce_front opt tk): the PDL trigger moves to warp 6
        self.spread = "spread" in self.opts
        self.D = 0   # MOEC14 shd (q38fce_front): CTAs 0 .. D - 1 run the shared gate_up only, routed jobs on D .. G - 1
        self.xu = "xu" in self.opts
        # MOEC12 rig opts (bitwise by construction): pg = the FC1->FC2 line poll starts once this CTA's own first FC1
        # accumulator is ready (its lines are among the 20 jobs its FC2 needs); sfh = scale-factor copies off the MMA
        # tails (FC1: the 4 stages' SFA bulks first on their own mbarrier, SFB / SFA tcgen05.cp issued once x / SFA
        # land, each stage then issues only its 10 UMMAs; FC2: SFA cps once the W2 unit lands, SFB cps + UMMAs at b2)
        self.pg = "pg" in self.opts
        self.sfh = "sfh" in self.opts
        self.sf4 = "sf4" in self.opts   # sfh variant: the SFA atoms as four 5 KB bulks
        self.sfb = "sfb" in self.opts and not self.sfh   # FC1: only the 4 stages' SFB cps once stage 0 lands
        # sbx: FC1 SFB (x scales: the same for every job of the CTA) copied to TMEM once, right after x staging, before
        # any FC1 stage lands; every stage then issues only its SFA cps + UMMAs (no SFB recopy for overflow jobs)
        self.sbx = "sbx" in self.opts and not self.sfh and not self.sfb
        self.sbxn = self.sbx and "sbxn" in self.opts   # probe: sbx only on CTAs without a shared pair (FceFront p0/npc)
        self.s2a = self.sfh or "s2a" in self.opts          # FC2: SFA cps once the W2 unit lands (sfh's FC2 half)
        # fs: FC2 UMMA kk (K 64 = FC1 blocks 4kk..4kk+3) issued, in K order, once its 4M LL lines are in (one mbarrier
        # per slot and kk, one arrive per line), so the UMMA chain overlaps the hop instead of following it
        self.fs = "fs" in self.opts
        self.fsw = self.fs and "fsw" in self.opts   # probe: fs signalling, but every group waited before any UMMA
        self.fsn = not self.fs and "fsn" in self.opts   # probe: one BB2 wait, then the 10 single-K-group issues
        # MOEC14 sb4 / sbr: SFB of two K steps per tcgen05.cp (5 per FC1 stage / FC2 unit instead of 10); same smem bytes,
        # same UMMA columns. sb4 = .4x256b (rows 0-3, M <= 4); sbr = .128x256b, SBO 0 (rows 0-7 into every lane quarter)
        self.sbm = "4" if "sb4" in self.opts else ("r" if "sbr" in self.opts else "")
        assert not (self.sbm and (self.sfh or self.sfb or self.sbx or self.fs or self.fsn)), self.opts
        assert self.sbm != "4" or M <= 4, M
        self.k128 = "k128" in self.opts   # MOEC14: K 128 UMMAs in the FC1 / FC2 stages (5 per stage instead of 10)
        assert not (self.k128 and (self.fs or self.fsn)), self.opts
        self.L = _FceLayout(M, nb)
        if self.sfh:   # one extra mbarrier: the FC1 job's 4 SFA stages
            self.L.bsf = d3._round_up(self.L.smem, 8)
            self.L.smem = d3._round_up(self.L.bsf + 8, 16)
        if self.fs:    # 2 slots x 10 K groups
            self.L.bbg = d3._round_up(self.L.smem, 8)
            self.L.smem = d3._round_up(self.L.bbg + 20 * 8, 16)
        assert self.L.smem <= smem_cap, (self.L.smem, smem_cap)
        self.t1 = _fce_stage_ptx(10, 4096, sbm=self.sbm, k128=self.k128)
        self.t2 = _fce_stage_ptx(10, 8192, sbm=self.sbm, k128=self.k128)
        self.t1m = _fce_stage_ptx(10, 4096, sfa=False, sfb=False, k128=self.k128)   # sfh: UMMAs only
        self.tcpa = _fce_stage_ptx(10, 4096, sfb=False, mma=False)       # sfh: 10 SFA cps (no commit: cbar 0)
        self.tcpb = _fce_stage_ptx(10, 4096, sfa=False, mma=False)       # sfh: 10 SFB cps
        self.t2b = _fce_stage_ptx(10, 8192, sfa=False, sbm=self.sbm, k128=self.k128)   # sfh: FC2 SFB cps + UMMAs
        self.t1a = _fce_stage_ptx(10, 4096, sfb=False, k128=self.k128)                 # sfb: FC1 SFA cps + UMMAs
        self.t2s = _fce_stage_ptx(1, 8192, sfa=not self.s2a)             # fs / fsn: one FC2 K group (cps + UMMA)
        self.nu = NBLK * M                # LL lines per expert
        self.ku = (self.nu + 63) // 64    # lines per polling lane
        if self.fs:  # per poll warp w and round k: (K group, lane mask of its lines); per group: warps owning lines
            own = {}
            self.fsm = [[[] for _ in range(self.ku)] for _ in range(2)]
            for w in range(2):
                for k in range(self.ku):
                    gm = {}
                    for ln in range(32):
                        u = 32 * w + ln + 64 * k
                        if u < self.nu:
                            g = (u // M) >> 2
                            gm[g] = gm.get(g, 0) | (1 << ln)
                            own.setdefault(g, set()).add(w)
                    self.fsm[w][k] = [(g, m - (1 << 32) if m >= 1 << 31 else m) for g, m in sorted(gm.items())]
            self.fsc = [len(own[g]) for g in range(10)]

    @cute.jit
    def __call__(self, tmap13: Int64, w13_sf: Int64, tmap2: Int64, w2_sf: Int64, a1: Int64, a2: Int64, norm: Int64,
                 gsc: Int64, x: Int64, wr: Int64, wgu: Int64, wd: Int64, wg: Int64, lsrc: Int64, lbuf: Int64,
                 xq: Int64, xsf: Int64, act: Int64, sh: Int64, gout: Int64, eout: Int64, wout: Int64, lines: Int64,
                 g2: Int64, ctrl: Int64, tsb: Int64, eoff: Int32, stream: cuda.CUstream):
        self.kernel(tmap13, w13_sf, tmap2, w2_sf, a1, a2, norm, gsc, x, wr, wgu, wd, wg, lsrc, lbuf, xq, xsf, act,
                    sh, gout, eout, wout, lines, g2, ctrl, tsb, eoff).launch(
            grid=[self.G, 1, 1], block=[THREADS, 1, 1], smem=self.L.smem, stream=stream, use_pdl=True)

    @cute.jit
    def _fb(self, base, i):
        return sptr(base + self.L.bar + i * 8, Int64, 8)

    @cute.jit
    def _pany(self, pend):
        """Poll loop condition: this lane's pending lines; fs: any lane's (the loop stays warp-converged)."""
        r = pend
        if cutlass.const_expr(self.fs):
            r = _ballot(pend)
        return r

    @cute.jit
    def _bg(self, base, slot, kk):
        """fs: the mbarrier of FC2 K group kk in B operand slot `slot`."""
        return sptr(base + self.L.bbg + (slot * 10 + kk) * 8, Int64, 8)

    @cute.jit
    def _bsf(self, base):
        """sfh: the FC1 job's SFA mbarrier (one phase per job of this CTA)."""
        return sptr(base + self.L.bsf, Int64, 8)

    # --------------------------------------------------------------------------------------------- kernel
    @cute.kernel
    def kernel(self, tmap13: Int64, w13_sf: Int64, tmap2: Int64, w2_sf: Int64, a1: Int64, a2: Int64, norm: Int64,
               gsc: Int64, x: Int64, wr: Int64, wgu: Int64, wd: Int64, wg: Int64, lsrc: Int64, lbuf: Int64,
               xq: Int64, xsf: Int64, act: Int64, sh: Int64, gout: Int64, eout: Int64, wout: Int64, lines: Int64,
               g2: Int64, ctrl: Int64, tsb: Int64, eoff: Int32):
        L = self.L
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = cute.arch.lane_idx()
        if cutlass.const_expr(self.ts):
            if tidx == 0:
                self._ts(tsb, 0)
                self._tsv(tsb, TS_SLOTS + 14, _smid())
        alloc = cutlass.utils.SmemAllocator()
        smem = alloc.allocate_array(Int32, L.smem // 4, byte_alignment=1024)
        base = smem.toint()
        misc = self._misc(base)
        xbar = sptr(base + L.xbar, Int64, 8)
        xbar_a = base + L.xbar
        if tidx == 0:
            for i in cutlass.range_constexpr(NBAR):
                cnt = 1
                if i == BB2 or i == BB2 + 1:
                    cnt = 2
                cute.arch.mbarrier_init(self._fb(base, i), cnt)
            cute.arch.mbarrier_init(xbar, 1)
            if cutlass.const_expr(self.sfh):
                cute.arch.mbarrier_init(self._bsf(base), 1)
            if cutlass.const_expr(self.fs):
                for g in cutlass.range_constexpr(20):
                    cute.arch.mbarrier_init(self._bg(base, g // 10, g % 10), self.fsc[g % 10])
            cute.arch.mbarrier_init_fence()
        if warp == MMA_WARP:
            cute.arch.alloc_tmem(TMEM_COLS, misc.iterator + d3._M_TMEM)
            cute.arch.relinquish_tmem_alloc_permit()
        # static weights into registers before the PDL wait (IslTep's)
        wv = cute.make_rmem_tensor((4, 2 * CPL), Int32)
        dv = cute.make_rmem_tensor((4, 4), Int32)
        for zz in cutlass.range_constexpr(4):
            for kk in cutlass.range_constexpr(4):
                dv[zz, kk] = Int32(0)
        item = Int32(-1)
        if warp < EPI_WARPS:
            item = bidx + self.G * warp
            if item < NPT:
                for i in cutlass.range_constexpr(CPL):
                    qg = ld_global_v4(wgu + Int64(item) * (H * 2) + (lane + 32 * i) * 16, nc=True)
                    qu = ld_global_v4(wgu + Int64(NPT + item) * (H * 2) + (lane + 32 * i) * 16, nc=True)
                    for z in cutlass.range_constexpr(4):
                        wv[z, i] = qg[z]
                        wv[z, CPL + i] = qu[z]
            h0 = bidx * H // self.G
            h1 = (bidx + 1) * H // self.G
            for i in cutlass.range_constexpr(4):
                hr = h0 + warp + 4 * i
                if hr < h1:
                    if lane < DCH_T:
                        q = ld_global_v4(wd + Int64(hr) * (IS * 2) + lane * 16, nc=True)
                        for z in cutlass.range_constexpr(4):
                            dv[z, i] = q[z]
        else:
            if warp < 7:
                item = bidx + self.G * (warp - 4)
                if item <= NR:
                    src = wr + Int64(item) * (H * 2)
                    if item == NR:
                        src = wg
                    for i in cutlass.range_constexpr(CPL):
                        qr = ld_global_v4(src + (lane + 32 * i) * 16, nc=True)
                        for z in cutlass.range_constexpr(4):
                            wv[z, i] = qr[z]
        if cutlass.const_expr(self.tmpf):
            if tidx == PROD_WARP * 32:
                prefetch_tmap(tmap13)
                prefetch_tmap(tmap2)
        _fence_before()
        cute.arch.barrier()
        _fence_after()
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.ts):
            if tidx == 0:
                self._ts(tsb, 1)
        if tidx == 0:
            misc[d3._M_TAG] = _ldg(ctrl + d3.C_TAG * 4, sem="relaxed", scope="gpu") + 1
        if cutlass.const_expr(not self.nox):
            if tidx == 4 * 32:
                cute.arch.mbarrier_arrive_and_expect_tx(xbar, self.M * H * 2)
                d3.bulk_g2s(base + L.xs, x, self.M * H * 2, xbar_a)
        cute.arch.barrier()
        tag = misc[d3._M_TAG]
        if cutlass.const_expr(not self.nox):
            self._wait(xbar, 0)
        if warp < EPI_WARPS:
            if cutlass.const_expr(not self.nox):
                if item < NPT:
                    self._pair(wv, item, base, act)
            cute.arch.barrier(barrier_id=d3._EPI_BAR, number_of_threads=EPI_WARPS * 32)
            if tidx == 0:
                cute.arch.atomic_add(gptr(ctrl + C_S * 4), Int32(1), sem="release", scope="gpu")
            self._sdown(dv, act, sh, ctrl, base, tag, tsb)
            bar_sync(_TAB_BAR, THREADS)
            self._e_epi(a1, a2, norm, lines, g2, base, misc[d3._M_NV], tag, tsb)
        else:
            if cutlass.const_expr(not self.nodot):
                if warp < 7:
                    if item <= NR:
                        self._router_row(wv, item, base, lbuf, gout)
            if cutlass.const_expr(not self.nox):
                if warp == 7:
                    self._quant(base, gsc, xq, xsf)
            cute.arch.barrier(barrier_id=_RT_BAR, number_of_threads=128)
            if tidx == 128:
                cute.arch.atomic_add(gptr(ctrl + C_R * 4), Int32(1), sem="release", scope="gpu")
                if cutlass.const_expr(self.ts):
                    self._ts(tsb, 9)
                if cutlass.const_expr(not self.nobar):
                    self._spin(ctrl + C_R * 4, tag * self.G, ctrl)
                if cutlass.const_expr(self.ts):
                    self._ts(tsb, 10)
            cute.arch.barrier(barrier_id=_RT_BAR, number_of_threads=128)
            self._route_t(lsrc, base, eoff, eout, wout)
            if cutlass.const_expr(self.ts):
                if tidx == 128:
                    self._ts(tsb, 2)
            bar_arrive(_TAB_BAR, THREADS)
            nv = misc[d3._M_NV]
            if warp == MMA_WARP:
                self._e_mma(base, nv, tsb)
            if warp == STG_WARP:
                self._e_stage_x(xq, xsf, base, nv)
            if warp == STG_WARP or warp == STG_WARP + 1:
                self._e_poll(lines, base, nv, tag)
            if warp == PROD_WARP:
                self._e_produce(tmap13, w13_sf, tmap2, w2_sf, ctrl, base, nv, tag, tsb)
        _fence_before()
        cute.arch.barrier()
        if cutlass.const_expr(self.ts):
            if tidx == 0:
                self._ts(tsb, 13)
        if warp == MMA_WARP:
            _fence_after()
            cute.arch.dealloc_tmem(cute.arch.retrieve_tmem_ptr(Float32, 16, misc.iterator + d3._M_TMEM), TMEM_COLS)

    # --------------------------------------------------------------------------------------------- shared down
    @cute.jit
    def _sdown(self, dv, act, sh, ctrl, base, tag, tsb):
        """Warps 0-3: once every shared act column is in (S), this CTA's shared-down rows -> sh (IslTep's)."""
        L = self.L
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = tidx // 32
        h0 = bidx * H // self.G
        h1 = (bidx + 1) * H // self.G
        if tidx == 0:
            self._spin(ctrl + C_S * 4, tag * self.G, ctrl)
        cute.arch.barrier(barrier_id=d3._EPI_BAR, number_of_threads=EPI_WARPS * 32)
        acts_t = _smem(base + L.acts, self.M * IS // 2)
        q = tidx
        while q < self.M * DCH_T:
            v = ld_global_v4(act + Int64(q) * 16)
            for z in cutlass.range_constexpr(4):
                acts_t[q * 4 + z] = v[z]
            q += EPI_WARPS * 32
        cute.arch.barrier(barrier_id=d3._EPI_BAR, number_of_threads=EPI_WARPS * 32)
        ch = cutlass.min(lane, Int32(DCH_T - 1))
        for i in cutlass.range_constexpr(4):
            hr = h0 + warp + 4 * i
            if hr < h1:
                acc = [Float32(0.0)] * self.M
                for m in cutlass.range_constexpr(self.M):
                    av = ld_shared_v4(base + L.acts + m * (IS * 2) + ch * 16)
                    for z in cutlass.range_constexpr(4):
                        w = dv[z, i]
                        acc[m] = fma_f32(lo_f(w), lo_f(av[z]), acc[m])
                        acc[m] = fma_f32(hi_f(w), hi_f(av[z]), acc[m])
                sel = Int32(0)
                for m in cutlass.range_constexpr(self.M):
                    sel = sel_eq(lane, Int32(m), f32_bits(self._wsum(acc[m])), sel)
                sel = as_f32(sel)
                if lane < self.M:
                    st_global_u16(sh + (Int64(lane) * H + hr) * 2, bf16_bits_from_f32(sel))
        if cutlass.const_expr(self.ts):
            if tidx == 0:
                self._tsv(tsb, TS_SLOTS + 15, _gtimer())

    # --------------------------------------------------------------------------------------------- engine
    @cute.jit
    def _issue_fc1(self, j, tmap13, w13_sf, base, pre):
        """Producer warp: FC1 job j's 4 stages (or, pre = 1, their L2 prefetch)."""
        v = j // J1E
        r = j - v * J1E
        jb = r >> 1
        e = _smem(base + self.L.vinfo, NLOC)[v] & 511
        blk0 = e * (2 * I) + jb * 128
        row0 = blk0 + (r & 1) * 64
        sfsrc = w13_sf + Int64(blk0) * (H // 16)
        if cute.arch.lane_idx() == 0:
            if cutlass.const_expr(self.sfh):
                if pre == 0:   # the 4 stages' scale atoms (contiguous 20 KB both sides) ahead of the A stages
                    bs = self._bsf(base)
                    cute.arch.mbarrier_arrive_and_expect_tx(bs, 4 * SFA_STAGE)
                    if cutlass.const_expr(self.sf4):   # four 5 KB bulks instead of one 20 KB bulk
                        for q in cutlass.range_constexpr(4):
                            bulk_g2s(base + self.L.sfa1 + q * SFA_STAGE, sfsrc + q * SFA_STAGE, SFA_STAGE, bs.toint(),
                                     True)
                    else:
                        bulk_g2s(base + self.L.sfa1, sfsrc, 4 * SFA_STAGE, bs.toint(), True)
            for q in cutlass.range_constexpr(4):
                if pre != 0:
                    tma_prefetch_3d(tmap13, Int32(0), row0, Int32(5 * q))
                    bulk_prefetch(sfsrc + q * SFA_STAGE, Int32(SFA_STAGE))
                else:
                    bar = self._fb(base, BF1 + q)
                    if cutlass.const_expr(self.sfh):
                        cute.arch.mbarrier_arrive_and_expect_tx(bar, A1_STAGE)
                        tma_3d(base + self.L.a1 + q * A1_STAGE, tmap13, Int32(0), row0, Int32(5 * q), bar.toint(),
                               True)
                    else:
                        cute.arch.mbarrier_arrive_and_expect_tx(bar, A1_STAGE + SFA_STAGE)
                        tma_3d(base + self.L.a1 + q * A1_STAGE, tmap13, Int32(0), row0, Int32(5 * q), bar.toint(),
                               True)
                        bulk_g2s(base + self.L.sfa1 + q * SFA_STAGE, sfsrc + q * SFA_STAGE, SFA_STAGE, bar.toint(),
                                 True)
        cute.arch.sync_warp()

    @cute.jit
    def _issue_fc2(self, j, tmap2, w2_sf, base, pre):
        v = j // J2E
        u = j - v * J2E
        e = _smem(base + self.L.vinfo, NLOC)[v] & 511
        row0 = e * H + u * 128
        sfsrc = w2_sf + Int64(row0) * (I // 16)
        if cute.arch.lane_idx() == 0:
            if pre != 0:
                tma_prefetch_3d(tmap2, Int32(0), row0, Int32(0))
                bulk_prefetch(sfsrc, Int32(SFA_STAGE))
            else:
                bar = self._fb(base, BF2)
                cute.arch.mbarrier_arrive_and_expect_tx(bar, A2_BYTES + SFA_STAGE)
                tma_3d(base + self.L.a2, tmap2, Int32(0), row0, Int32(0), bar.toint(), True)
                bulk_g2s(base + self.L.sfa2, sfsrc, SFA_STAGE, bar.toint(), True)
        cute.arch.sync_warp()

    @cute.jit
    def _e_produce(self, tmap13, w13_sf, tmap2, w2_sf, ctrl, base, nv, tag, tsb):
        """Warp 7: this CTA's first FC1 job and first FC2 unit at once (w2mid / w2late: the FC2 unit after FC1 stage
        1 / 3 lands), L2 prefetch of the rest, trigger + exit count, then the overflow jobs / units as slots free up."""
        bidx = self._rb()   # MOEC14 shd: routed index
        j1n = nv * J1E
        j2n = nv * J2E
        f2 = self._f2(bidx)
        if bidx < j1n:
            self._issue_fc1(bidx, tmap13, w13_sf, base, Int32(0))
            if cutlass.const_expr(self.ts):
                if cute.arch.lane_idx() == 0:
                    self._ts(tsb, 4)
        if cutlass.const_expr(self.w2l < 0):
            if f2 < j2n:
                self._issue_fc2(f2, tmap2, w2_sf, base, Int32(0))
        j = bidx + self.Gr
        while j < j1n:
            self._issue_fc1(j, tmap13, w13_sf, base, Int32(1))
            j += self.Gr
        j = f2 + self.Gr
        while j < j2n:
            self._issue_fc2(j, tmap2, w2_sf, base, Int32(1))
            j += self.Gr
        if cutlass.const_expr(self.ts):
            if cute.arch.lane_idx() == 0:
                self._ts(tsb, 11)
        if cutlass.const_expr(not self.tk):
            cute.arch.griddepcontrol_launch_dependents()
        self._exit(ctrl, tag)
        if cutlass.const_expr(self.w2l >= 0):
            if f2 < j2n:
                if bidx < j1n:
                    self._wait(self._fb(base, BF1 + self.w2l), 0)
                self._issue_fc2(f2, tmap2, w2_sf, base, Int32(0))
        i = Int32(1)
        j = bidx + self.Gr
        while j < j1n:
            self._wait(self._fb(base, BAC1 + i - 1), 0)
            self._issue_fc1(j, tmap13, w13_sf, base, Int32(0))
            i += 1
            j += self.Gr
        i = Int32(1)
        j = f2 + self.Gr
        while j < j2n:
            self._wait(self._fb(base, BAC2 + i - 1), 0)
            self._issue_fc2(j, tmap2, w2_sf, base, Int32(0))
            i += 1
            j += self.Gr

    def _f2(self, bidx):
        """First FC2 unit of this CTA (spread: Gr - 1 - bidx; bidx is the routed index)."""
        return (self.Gr - 1 - bidx) if self.spread else bidx

    @property
    def Gr(self):
        """Routed CTAs (MOEC14 shd: CTAs 0 .. D - 1 hold no routed job; D = 0 otherwise)."""
        return self.G - self.D

    def _rb(self):
        """This CTA's routed index: block index - D, or (CTAs below D) a sentinel past every job."""
        bidx, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.D > 0):
            bidx = bidx - Int32(self.D)
            bidx = bidx + ((bidx >> 31) & Int32(1 << 20))
        return bidx

    @cute.jit
    def _e_stage_x(self, xq, xsf, base, nv):
        """Warp 5: all M rows of x (NVFP4 + scales, written by this launch's quant) -> the FC1 B operand (xu: every
        load issued before the first smem store)."""
        bidx = self._rb()   # MOEC14 shd: routed index
        lane = cute.arch.lane_idx()
        if bidx < nv * J1E:
            if cutlass.const_expr(self.xu):
                stage_x_unrolled(xq, xsf, base + self.L.b1, base + self.L.sfb1, self.M)
            else:
                k = lane
                while k < 80 * self.M:
                    c = k // self.M
                    m = k - c * self.M
                    v = ld_global_v4(xq + Int64(m) * (H // 2) + c * 16)
                    st_shared_v4(base + self.L.b1 + c * 128 + m * 16, v[0], v[1], v[2], v[3])
                    k += 32
                k = lane
                while k < 40 * self.M:
                    c = k // self.M
                    m = k - c * self.M
                    st_shared_u32(base + self.L.sfb1 + c * 128 + m * 16,
                                  ld_global_cg(xsf + Int64(m) * (H // 16) + c * 4))
                    k += 32
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(self._fb(base, BBX))

    @cute.jit
    def _e_poll(self, lines, base, nv, tag):
        """Warps 5-6: per FC2 unit, poll the LL lines of its expert into the B operand slot (i % 2)."""
        bidx = self._rb()   # MOEC14 shd: routed index
        lane = cute.arch.lane_idx()
        pl = (cute.arch.thread_idx()[0] // 32 - STG_WARP) * 32 + lane
        j2n = nv * J2E
        if cutlass.const_expr(self.pg):
            if bidx < nv * J1E:
                self._wait(self._fb(base, BAC1), 0)
        i = Int32(0)
        j = self._f2(bidx)
        while j < j2n:
            v = j // J2E
            slot = i & 1
            if i >= 2:
                self._wait(self._fb(base, BAC2 + i - 2), 0)
            lb = lines + Int64(v * self.nu) * 32
            b2s = base + self.L.b2 + slot * B2SLOT
            sfs = b2s + B2_BYTES
            pend = Int32(0)
            for k in cutlass.range_constexpr(self.ku):
                if pl + 64 * k < self.nu:
                    pend = pend | Int32(1 << k)
            t0 = _gtimer()
            gdone = Int32(0)
            while self._pany(pend) != 0:
                for k in cutlass.range_constexpr(self.ku):
                    if ((pend >> k) & 1) != 0:
                        u = pl + 64 * k
                        d = ld_ll(lb + Int64(u) * 32, tag)
                        if d[3] != 0:
                            blk = u // self.M
                            m = u - blk * self.M
                            st_shared_v2(b2s + (blk >> 1) * 128 + m * 16 + (blk & 1) * 8, d[0], d[1])
                            st_shared_u8(sfs + (blk >> 2) * 128 + m * 16 + (blk & 3), d[2])
                            pend = pend & Int32(~(1 << k))
                if cutlass.const_expr(self.fs):   # K groups whose lines (of this warp) are all in: one fence, arrive
                    newg = Int32(0)
                    for k in cutlass.range_constexpr(self.ku):
                        b = _ballot(((pend >> k) & 1) ^ 1)
                        if pl < 32:
                            for t in cutlass.range_constexpr(len(self.fsm[0][k])):
                                if (b & Int32(self.fsm[0][k][t][1])) == Int32(self.fsm[0][k][t][1]):
                                    newg = newg | Int32(1 << self.fsm[0][k][t][0])
                        else:
                            for t in cutlass.range_constexpr(len(self.fsm[1][k])):
                                if (b & Int32(self.fsm[1][k][t][1])) == Int32(self.fsm[1][k][t][1]):
                                    newg = newg | Int32(1 << self.fsm[1][k][t][0])
                    newg = newg & (gdone ^ Int32(-1))
                    if newg != 0:
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.sync_warp()
                        if lane == 0:
                            for g in cutlass.range_constexpr(10):
                                if ((newg >> g) & 1) != 0:
                                    cute.arch.mbarrier_arrive(self._bg(base, slot, g))
                        gdone = gdone | newg
                if pend != 0:
                    if cutlass.const_expr(self.ps):
                        nanosleep(64)
                    if _gtimer() - t0 > Int32(SPIN_NS):
                        _trap()
            if cutlass.const_expr(not self.fs):
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(self._fb(base, BB2 + slot))
            i += 1
            j += self.Gr

    @cute.jit
    def _e_mma(self, base, nv, tsb):
        """Warp 4: FC1 jobs (4 stages of 10 UMMAs, commit on the last), then FC2 units (10 UMMAs, commit)."""
        bidx = self._rb()   # MOEC14 shd: routed index
        taddr = self._misc(base)[d3._M_TMEM]
        L = self.L
        idesc = Int32(instr_desc_nvf4(8))
        j1n = nv * J1E
        j2n = nv * J2E
        if bidx < j1n:
            self._wait(self._fb(base, BBX), 0)
            npair = Int32(1)
            if cutlass.const_expr(self.sbxn):
                if bidx >= self.p0 and bidx < self.p0 + self.npc:
                    npair = Int32(0)
            if cutlass.const_expr(self.sbx) and npair != 0:
                _fence_after()
                for qq in cutlass.range_constexpr(4):
                    _issue(Int32(0), Int32(0), taddr + SF1 + 80 * qq, taddr + SF1 + 80 * qq + 40, Int32(0), idesc,
                           base + L.sfa1 + qq * SFA_STAGE, Int32(0), base + L.sfb1 + qq * 1280, Int32(0),
                           text=self.tcpb)
        i = Int32(0)
        j = bidx
        while j < j1n:
            r = j - (j // J1E) * J1E
            ab = base + L.a1 - (r & 1) * 4096
            if cutlass.const_expr(self.sfh):   # every scale copy of this job before its first UMMA; after bsf, which
                self._wait(self._bsf(base), i & 1)   # the producer arms only after the previous job's commit (TMEM WAR)
                _fence_after()
                for q in cutlass.range_constexpr(4):
                    _issue(Int32(0), Int32(0), taddr + SF1 + 80 * q, taddr + SF1 + 80 * q + 40, Int32(0), idesc,
                           base + L.sfa1 + q * SFA_STAGE, Int32(0), base + L.sfb1 + q * 1280, Int32(0), text=self.tcpb)
                for q in cutlass.range_constexpr(4):
                    _issue(Int32(0), Int32(0), taddr + SF1 + 80 * q, taddr + SF1 + 80 * q + 40, Int32(0), idesc,
                           base + L.sfa1 + q * SFA_STAGE, Int32(0), base + L.sfb1 + q * 1280, Int32(0), text=self.tcpa)
            for q in cutlass.range_constexpr(4):
                self._wait(self._fb(base, BF1 + q), i & 1)
                if cutlass.const_expr(self.sfb and q == 0):   # stage 0 in => the previous job's UMMAs are done
                    _fence_after()
                    for qq in cutlass.range_constexpr(4):
                        _issue(Int32(0), Int32(0), taddr + SF1 + 80 * qq, taddr + SF1 + 80 * qq + 40, Int32(0), idesc,
                               base + L.sfa1 + qq * SFA_STAGE, Int32(0), base + L.sfb1 + qq * 1280, Int32(0),
                               text=self.tcpb)
                if cutlass.const_expr(self.ts):
                    if i == 0 and cute.arch.lane_idx() == 0:
                        if cutlass.const_expr(q == 0):
                            self._ts(tsb, 5)
                        if cutlass.const_expr(q == 3):
                            self._ts(tsb, TS_FC1DATA)
                _fence_after()
                cb = Int32(0)
                if cutlass.const_expr(q == 3):
                    cb = base + L.bar + (BAC1 + i) * 8
                if cutlass.const_expr(self.sbxn):
                    if bidx >= self.p0 and bidx < self.p0 + self.npc:
                        _issue(ab + q * A1_STAGE, taddr + ACC1 + 8 * i, taddr + SF1 + 80 * q, taddr + SF1 + 80 * q + 40,
                               Int32(1 if q > 0 else 0), idesc, base + L.sfa1 + q * SFA_STAGE, base + L.b1 + q * 2560,
                               base + L.sfb1 + q * 1280, cb, text=self.t1)
                    else:
                        _issue(ab + q * A1_STAGE, taddr + ACC1 + 8 * i, taddr + SF1 + 80 * q, taddr + SF1 + 80 * q + 40,
                               Int32(1 if q > 0 else 0), idesc, base + L.sfa1 + q * SFA_STAGE, base + L.b1 + q * 2560,
                               base + L.sfb1 + q * 1280, cb, text=self.t1a)
                else:
                    _issue(ab + q * A1_STAGE, taddr + ACC1 + 8 * i, taddr + SF1 + 80 * q, taddr + SF1 + 80 * q + 40,
                           Int32(1 if q > 0 else 0), idesc, base + L.sfa1 + q * SFA_STAGE, base + L.b1 + q * 2560,
                           base + L.sfb1 + q * 1280, cb,
                           text=self.t1m if self.sfh else (self.t1a if (self.sfb or self.sbx) else self.t1))
            i += 1
            j += self.Gr
        i = Int32(0)
        j = self._f2(bidx)
        while j < j2n:
            slot = i & 1
            self._wait(self._fb(base, BF2), i & 1)
            if cutlass.const_expr(self.ts):
                if i == 0 and cute.arch.lane_idx() == 0:
                    self._ts(tsb, TS_FC2W)
            if cutlass.const_expr(self.s2a):   # the W2 unit's scale copies before its operand lines are in
                _fence_after()
                _issue(Int32(0), Int32(0), taddr + SF2, taddr + SF2 + 40, Int32(0), idesc, base + L.sfa2, Int32(0),
                       Int32(0), Int32(0), text=self.tcpa)
            b2s = base + L.b2 + slot * B2SLOT
            if cutlass.const_expr(self.fsw):
                for kk in cutlass.range_constexpr(10):
                    self._wait(self._bg(base, slot, kk), (i >> 1) & 1)
            if cutlass.const_expr(self.fsn):
                self._wait(self._fb(base, BB2 + slot), (i >> 1) & 1)
            if cutlass.const_expr(self.fs or self.fsn):
                for kk in cutlass.range_constexpr(10):
                    if cutlass.const_expr(self.fs and not self.fsw):
                        self._wait(self._bg(base, slot, kk), (i >> 1) & 1)
                    if cutlass.const_expr(self.ts and kk == 9):
                        if i == 0 and cute.arch.lane_idx() == 0:
                            self._ts(tsb, TS_POLL)
                    _fence_after()
                    cb = Int32(0)
                    if cutlass.const_expr(kk == 9):
                        cb = base + L.bar + (BAC2 + i) * 8
                    _issue(base + L.a2 + (kk // 2) * 8192 + (kk % 2) * 32, taddr + ACC2 + 8 * i, taddr + SF2 + 4 * kk,
                           taddr + SF2 + 40 + 4 * kk, Int32(1 if kk > 0 else 0), idesc, base + L.sfa2 + kk * 512,
                           b2s + kk * 256, b2s + B2_BYTES + kk * 128, cb, text=self.t2s)
            else:
                self._wait(self._fb(base, BB2 + slot), (i >> 1) & 1)
                if cutlass.const_expr(self.ts):
                    if i == 0 and cute.arch.lane_idx() == 0:
                        self._ts(tsb, TS_POLL)
                _fence_after()
                _issue(base + L.a2, taddr + ACC2 + 8 * i, taddr + SF2, taddr + SF2 + 40, Int32(0), idesc,
                       base + L.sfa2, b2s, b2s + B2_BYTES, base + L.bar + (BAC2 + i) * 8,
                       text=self.t2b if self.s2a else self.t2)
            i += 1
            j += self.Gr

    @cute.jit
    def _e_epi(self, a1, a2, norm, lines, g2, base, nv, tag, tsb):
        """Warps 0-3: every FC1 job of this CTA (warps 2h, 2h+1) -> LL lines; then every FC2 unit -> g2 rows."""
        L = self.L
        tidx, _, _ = cute.arch.thread_idx()
        bidx = self._rb()   # MOEC14 shd: routed index
        warp = tidx // 32
        lane = cute.arch.lane_idx()
        tl = self._misc(base)[d3._M_TMEM] + ((warp * 32) << 16)
        nc = _ldg(norm, Float32)
        tb = base + L.tbuf + warp * (32 * (self.nb + 1) * 4)
        vinfo = _smem(base + L.vinfo, NLOC)
        mask = _smem(base + L.mask, E)
        j1n = nv * J1E
        j2n = nv * J2E
        i = Int32(0)
        j = bidx
        while j < j1n:
            v = j // J1E
            r = j - v * J1E
            if (warp >> 1) == (r & 1):
                e = vinfo[v] & 511
                self._wait(self._fb(base, BAC1 + i), 0)
                _fence_after()
                if cutlass.const_expr(self.ts):
                    if i == 0 and lane == 0 and (warp & 1) == 0:
                        self._ts(tsb, 6)
                blk = (r >> 1) * 4 + warp
                self._fc1_ll(tl + ACC1 + 8 * i, _ldg(a1 + Int64(e) * 4, Float32), nc, tb,
                             lines + Int64((v * NBLK + blk) * self.M) * 32, tag)
                if cutlass.const_expr(self.ts):
                    if lane == 0:
                        self._ts(tsb, 7)
            i += 1
            j += self.Gr
        i = Int32(0)
        j = self._f2(bidx)
        while j < j2n:
            v = j // J2E
            u = j - v * J2E
            e = vinfo[v] & 511
            self._wait(self._fb(base, BAC2 + i), 0)
            _fence_after()
            if cutlass.const_expr(self.ts):
                if i == 0 and tidx == 0:
                    self._ts(tsb, 8)
            self._fc2_g2(tl + ACC2 + 8 * i, u, _ldg(a2 + Int64(e) * 4, Float32), v, mask[e], g2)
            i += 1
            j += self.Gr
        if cutlass.const_expr(self.ts):
            if tidx == 0:
                self._ts(tsb, 12)

    @cute.jit
    def _fc1_ll(self, ta, al, nc, tb, lp, tag):
        """Warp: its 32 W13 rows (trtllm-gen order) x 8 columns through smem; lane m < M: SwiGLU + NVFP4 (D3's
        K45 A1 recipe, every op as in q38fce_tcg_moe._fc1_out with fv = -1) -> LL line lp + 32 m."""
        lane = cute.arch.lane_idx()
        tp = self.nb + 1
        tbw = _smem(tb, 32 * tp, Float32)
        vv = ld_acc(ta, 8)
        for i in cutlass.range_constexpr(8):
            tbw[lane * tp + i] = as_f32(vv[i])
        cute.arch.sync_warp()
        if lane < self.M:
            hv = []
            am = Float32(0.0)
            for m in cutlass.range_constexpr(8):
                for hf in cutlass.range_constexpr(2):
                    u = tbw[(16 * hf + m) * tp + lane]
                    gq = tbw[(16 * hf + 8 + m) * tp + lane]
                    ua = mul_f32(u, al)
                    ga = mul_f32(gq, al)
                    tl_ = mul_f32(ga, Float32(-LOG2E))
                    ed = add_f32(cute.math.exp2(tl_, fastmath=True), Float32(1.0))
                    hv.append(mul_f32(mul_f32(cute.arch.rcp_approx(ed), ga), ua))
            for i in cutlass.range_constexpr(16):
                am = max_f32(am, abs_f32(hv[i]))
            sfv = mul_f32(mul_f32(am, Float32(RCP6)), nc)
            sf8 = cvt_e4m3_byte(sfv)
            sc = fmin_nan(mul_f32(cute.arch.rcp_approx(e4m3_byte_to_f32(sf8)), nc), Float32(FLT_MAX))
            wlo = Int32(0)
            whi = Int32(0)
            for m in cutlass.range_constexpr(4):
                wlo = wlo | (cvt_e2m1x2(mul_f32(hv[2 * m + 1], sc), mul_f32(hv[2 * m], sc)) << (8 * m))
                whi = whi | (cvt_e2m1x2(mul_f32(hv[2 * m + 9], sc), mul_f32(hv[2 * m + 8], sc)) << (8 * m))
            st_ll(lp + Int64(lane) * 32, wlo, whi, sf8, Int32(0), tag)
        cute.arch.sync_warp()

    @cute.jit
    def _fc2_g2(self, ta, u, al, v, mk, g2):
        """Warp: bf16(alpha2 * acc) of its 32 W2 rows (block 4 u + warp; lane l = hidden column 4 (l % 8) + l / 8,
        trtllm-gen order) for the rows routed to tile v -> g2[8 v + rank of the row among them]."""
        lane = cute.arch.lane_idx()
        warp = cute.arch.thread_idx()[0] // 32
        hh = (4 * u + warp) * 32 + 4 * (lane % 8) + lane // 8
        vv = ld_acc(ta, 8)
        for m in cutlass.range_constexpr(self.M):
            if ((mk >> m) & 1) != 0:
                pos = v * self.nb + popc(mk & Int32((1 << m) - 1))
                cute.arch.store(gptr(g2 + (Int64(pos) * H + hh) * 2, Int16, 2),
                                Int16(bf16_bits_from_f32(mul_f32(al, as_f32(vv[m])))))


# ------------------------------------------------------------------------------------------------- host
class FceTepRunner:
    """IslTepRunner's interface with engine E4. Outputs: g2 [P, 2560] bf16 rows at e2p, e2p [M * 10] int32 (-1 = other
    rank), wts [M, 10] bf16, sh [M, 2560] bf16 (shared partial, pre-gate), gate [M] fp32."""

    def __init__(self, dev, M, smid_die, a1, a2, norm, gsc, nb=8, smem_cap=0, ts=False, nts=1, opts=()):
        props = torch.cuda.get_device_properties(dev)
        self.k = FceTep(props.multi_processor_count, smem_cap or props.shared_memory_per_block_optin, M, nb=nb, ts=ts,
                        opts=opts)
        self.M = M
        self.a1, self.a2, self.norm, self.gsc = (t.to(dev, torch.float32).reshape(-1).contiguous()
                                                 for t in (a1, a2, norm, gsc))
        P = PMAX_T * nb
        self.ctrl = torch.zeros(d3.C_WORDS, dtype=torch.int32, device=dev)
        self.lines = torch.zeros(PMAX_T * NBLK * M * 4, dtype=torch.int64, device=dev)
        self.g2 = torch.zeros(P, H, dtype=torch.bfloat16, device=dev)
        self.lbuf = torch.zeros(M, NR, dtype=torch.bfloat16, device=dev)
        self.xq = torch.zeros(M, H // 2, dtype=torch.uint8, device=dev)
        self.xsf = torch.zeros(M, H // 16, dtype=torch.uint8, device=dev)
        self.act = torch.zeros(M, IS, dtype=torch.bfloat16, device=dev)
        self.sh = torch.zeros(M, H, dtype=torch.bfloat16, device=dev)
        self.gate = torch.zeros(M, dtype=torch.float32, device=dev)
        self.eout = torch.zeros(2 * M * TOPK, dtype=torch.int32, device=dev)
        self.e2p = self.eout[: M * TOPK]
        self.ids = self.eout[M * TOPK:]
        self.wts = torch.zeros(M, TOPK, dtype=torch.bfloat16, device=dev)
        self.nts = nts
        self.tsb = torch.zeros(nts, self.k.G * 2 * TS_SLOTS, dtype=torch.int32, device=dev)
        self.tmaps = {}
        self.compiled = None

    def info(self):
        L = self.k.L
        return {"grid": self.k.G, "M": self.M, "nb": self.k.nb, "smem": L.smem, "a1": L.a1, "a2": L.a2, "b2": L.b2,
                "tbuf": L.tbuf, "ts": self.k.ts, "opts": sorted(self.k.opts), "engine": "E4"}

    def __call__(self, w1, s1, w2, s2, x, lsrc, wr, wgu, wd, wg, eoff=0, ts_slot=0, a1=None, a2=None):
        assert x.shape[0] == self.M and x.is_contiguous() and lsrc.is_contiguous()
        assert wgu.shape == (2 * IS, H) and wd.shape == (H, IS) and w1.shape[0] == NLOC
        key = w1.data_ptr()
        if key not in self.tmaps:
            self.tmaps[key] = (d3.tensor_map(w1.view(torch.uint8).reshape(-1, H // 2), 64, 5),
                               d3.tensor_map(w2.view(torch.uint8).reshape(-1, I // 2), 128, 5))
        t13, t2 = self.tmaps[key]
        P = lambda t: Int64(t.data_ptr())  # noqa: E731
        a1 = self.a1 if a1 is None else a1
        a2 = self.a2 if a2 is None else a2
        args = [P(t13), P(s1), P(t2), P(s2), P(a1), P(a2), P(self.norm), P(self.gsc), P(x), P(wr), P(wgu), P(wd),
                P(wg), P(lsrc), P(self.lbuf), P(self.xq), P(self.xsf), P(self.act), P(self.sh), P(self.gate),
                P(self.eout), P(self.wts), P(self.lines), P(self.g2), P(self.ctrl),
                Int64(self.tsb[ts_slot % self.nts].data_ptr()), Int32(eoff)]
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        if self.compiled is None:
            self.compiled = cute.compile(self.k, *args, stream)
        self.compiled(*args, stream)
        return self.g2
