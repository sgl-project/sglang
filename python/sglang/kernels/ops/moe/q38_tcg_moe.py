# SPDX-License-Identifier: Apache-2.0
# Qwen3.8-Flash-Next decode MoE (H 2560, I 640, 512 experts, top-10, NVFP4) on VR200 (SM107): FC1 + FC2 in one
# persistent launch. Port of vLLM PR #72606's TcGemm (vllm/models/qwen4_exp/nvidia/cutedsl_mega_moe/tc_gemm.py,
# Apache-2.0, copyright contributors to the vLLM project); the stage PTX, ring, job claiming, B staging and FC1 -> FC2
# flags are TcGemm's. New here: die-local job queues (smid -> locality domain, steal at the tail), tables from the
# trtllm-gen style routing metadata (tile 32 = one virtual expert), trtllm-gen (K39-placed) weights, the K45 A1
# epilogues (bitwise trtllm-gen FC1 SwiGLU + NVFP4, bf16 FC2 rows for the production finalize), self-resetting
# counters, no atomics on the output.
"""Per CTA (one per SM, 256 threads): warps 0-3 epilogues (TMEM lane quarters), 4 issues the UMMAs, 5 and 6 stage the B
operands of alternate stages, 7 claims jobs and issues the weight copies.

Jobs of a die (virtual experts v of the die's routing tiles, experts 0-255 on die 0, 256-511 on die 1; with
`n_exp` local experts, e.g. 128 on a DEP4 rank, local experts [0, n_exp / 2) on die 0 and the rest on die 1):
  FC1 job (v, jb < 10): w13 rows [128 jb, +128) of expert e over K 2560 in 4 stages of 640 -> SwiGLU -> NVFP4 into
                        H[pos, 64 jb .. +64) and its scales; then flag[v, jb] = tag
  FC2 job (v, p < 10):  waits flag[v, 0..9] == tag; w2 rows [256 p, +256) (two 128-row stages, one B operand) ->
                        bf16(alpha2 * acc) into G2[pos, 256 p .. +256)
Weights stream through a smem ring of 128 x 640 stages (L2 evict-first); swapped operands: weight rows are M, the
virtual expert's tokens (<= 32, rounded up to 8) are N. A CTA claims from its die's counter, then (steal) from the
other die's; the last CTA to leave resets the counters and publishes the launch tag.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int16, Int32, Int64, Uint8
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cutlass_dsl import T, dsl_user_op

H, I, E, TOPK = 2560, 640, 512, 10
HALF = E // 2
TT = 32                       # routing tile tokens (one tile = one virtual expert)
ROWS = 128
KC = 640
CHUNKS = KC // 64
A_BYTES = ROWS * KC // 2
SF_ATOM = 512
SFA_BYTES = CHUNKS * SF_ATOM
B_OFF = A_BYTES + SFA_BYTES
STAGE_TX = A_BYTES + SFA_BYTES
FC1_N = 2 * I
FC1_JOBS = FC1_N // ROWS
FC1_STAGES = H // KC
FP = 2
FC2_JOBS = H // ROWS // FP
FC2_UNITS = H // ROWS          # 128-row W2 blocks of one virtual expert
JOBS = FC1_JOBS + FC2_JOBS
NACC = 4
WARPS = 8
THREADS = WARPS * 32
EPI_WARPS = 4
MMA_WARP = 4
STG_WARP = 5
PROD_WARP = 7
SF_COLS = 2 * 4 * CHUNKS
X_BYTES = H // 2
XS_BYTES = H // 16
I_ROW = I // 2
IS_ROW = I // 16
SLICE = KC // 2
SLICE_SF = KC // 16
NB = 32
NVMAX = 704                   # >= routing tiles at 512 rows (512 + 4608 / 32 = 656)
QUEUE = 32
P2S_TILES = 384               # p2s: int16 row ids of routing tiles [0, 384) in smem (24 KiB; tiles above read p2t)
DONE = 0x7FFFFFFF
DIE_SHIFT = 24
C_TAG, C_CLAIM, C_EXIT = 0, 32, 96     # ctrl words; die d's claim counter at C_CLAIM + 32 d
C_WORDS = 128
_M_TMEM, _M_TAG, _M_NV, _M_NU0, _M_QLEN, _M_DIE, _M_SLOT = range(7)
MISC_WORDS = 8
_EPI_BAR = 2
TMEM_COLS = 512
TB_WARP = 32 * 33 * 4
EVICT_FIRST = 0x12F0000000000000
LOG2E = 1.4426950408889634
RCP6 = 1.0 / 6.0
FLT_MAX = 3.40282346638528859812e38


def _round_up(x, m):
    return (x + m - 1) // m * m


# ------------------------------------------------------------------------------------------------- inline PTX
def _i32(x, loc, ip):
    return Int32(x).ir_value(loc=loc, ip=ip)


def _i64(x, loc, ip):
    return Int64(x).ir_value(loc=loc, ip=ip)


def _f32(x, loc, ip):
    return Float32(x).ir_value(loc=loc, ip=ip)


def _asm(ret, args, text, cons, loc, ip, side=True):
    return llvm.inline_asm(ret, args, text, cons, has_side_effects=side, asm_dialect=0, loc=loc, ip=ip)


def gptr(addr, dtype=Int32, align=4):
    return cute.make_ptr(dtype, addr, cute.AddressSpace.gmem, assumed_align=align)


def sptr(addr, dtype=Int32, align=4):
    return cute.make_ptr(dtype, addr, cute.AddressSpace.smem, assumed_align=align)


def _smem(addr, n, dtype=Int32, align=4):
    return cute.make_tensor(sptr(addr, dtype, align), cute.make_layout(n))


def _gmem(addr, shape, dtype=Int32, align=4):
    return cute.make_tensor(gptr(addr, dtype, align), cute.make_layout(shape))


def _ldg(addr, dtype=Int32, **kw):
    return cute.arch.load(gptr(addr, dtype), dtype, **kw)


def desc_bits(lbo: int, sbo: int, layout: int) -> int:
    """UMMA smem matrix descriptor (sm100 version 1) without the start address, as a signed 64-bit constant."""
    v = ((lbo >> 4) << 16) | ((sbo >> 4) << 32) | (1 << 46) | (layout << 61)
    return v - (1 << 64) if v >= 1 << 63 else v


SW_NONE, SW_64B = 0, 4


def instr_desc_nvf4(n: int) -> int:
    """kind::mxf4nvf4 block16: E2M1 A and B, UE4M3 scales, M = 128."""
    return (1 << 7) | (1 << 10) | ((n >> 3) << 17) | (8 << 24)


@dsl_user_op
def _smid(*, loc=None, ip=None):
    return Int32(_asm(T.i32(), [], "mov.u32 $0, %smid;", "=r", loc, ip))


@dsl_user_op
def _gtimer(*, loc=None, ip=None):
    return Int32(_asm(T.i32(), [], "mov.u32 $0, %globaltimer_lo;", "=r", loc, ip))


@dsl_user_op
def _clock(*, loc=None, ip=None):
    return Int32(_asm(T.i32(), [], "mov.u32 $0, %clock;", "=r", loc, ip))


TS_SLOTS = 16  # per CTA: globaltimer_lo [0, 16), %clock [16, 32) (9, 10, 14, 15: sums / counts; 30: smid)


@dsl_user_op
def _shfl_up(x, d: int, *, loc=None, ip=None):
    return Int32(_asm(T.i32(), [_i32(x, loc, ip)], f"shfl.sync.up.b32 $0, $1, {d}, 0, 0xffffffff;", "=r,r", loc, ip))


@dsl_user_op
def _cp16(dst, src, *, loc=None, ip=None):
    """16 bytes global -> smem (`cp.async.cg`, L2 only)."""
    _asm(None, [_i32(dst, loc, ip), _i64(src, loc, ip)], "cp.async.cg.shared.global [$0], [$1], 16;", "r,l", loc, ip)


@dsl_user_op
def _cp_wait_all(*, loc=None, ip=None):
    _asm(None, [], "cp.async.wait_all;", "~{memory}", loc, ip)


@dsl_user_op
def _fence_proxy_async(*, loc=None, ip=None):
    _asm(None, [], "fence.proxy.async.shared::cta;", "~{memory}", loc, ip)


@dsl_user_op
def _lds4(addr, *, loc=None, ip=None):
    out = _asm(llvm.StructType.get_literal([T.i32()] * 4), [_i32(addr, loc, ip)],
               "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,r,~{memory}", loc, ip)
    return tuple(Int32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _stg4(addr, a, b, c, d, *, loc=None, ip=None):
    _asm(None, [_i64(addr, loc, ip)] + [_i32(v, loc, ip) for v in (a, b, c, d)],
         "st.global.v4.b32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r,~{memory}", loc, ip)


@dsl_user_op
def ld_acc(taddr, n: int, *, loc=None, ip=None):
    """Warp: `n` f32 columns of its 32 TMEM lanes (as i32 bits)."""
    regs = ", ".join(f"${i}" for i in range(n))
    res = _asm(llvm.StructType.get_literal([T.i32()] * n), [_i32(taddr, loc, ip)],
               f"tcgen05.ld.sync.aligned.32x32b.x{n}.b32 {{{regs}}}, [${n}]; tcgen05.wait::ld.sync.aligned;",
               ",".join(["=r"] * n + ["r", "~{memory}"]), loc, ip)
    return [Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(n)]


@dsl_user_op
def tma_3d(dst, tmap, x, y, z, mbar, evict_first: bool, *, loc=None, ip=None):
    args = [_i32(dst, loc, ip), _i64(tmap, loc, ip)] + [_i32(v, loc, ip) for v in (x, y, z, mbar)]
    hint, cons = "", "r,l,r,r,r,r"
    if evict_first:
        args.append(_i64(EVICT_FIRST, loc, ip))
        hint, cons = ".L2::cache_hint", cons + ",l"
    _asm(None, args, "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
         f"{hint} [$0], [$1, {{$2, $3, $4}}], [$5]{', $6' if evict_first else ''};", cons + ",~{memory}", loc, ip)


@dsl_user_op
def bulk_g2s(dst_smem, src, nbytes, mbar, evict_first: bool = False, *, loc=None, ip=None):
    args = [_i32(dst_smem, loc, ip), _i64(src, loc, ip), _i32(nbytes, loc, ip), _i32(mbar, loc, ip)]
    hint, cons = "", "r,l,r,r"
    if evict_first:
        args.append(_i64(EVICT_FIRST, loc, ip))
        hint, cons = ".L2::cache_hint", cons + ",l"
    _asm(None, args, "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
         f"{hint} [$0], [$1], $2, [$3]{', $4' if evict_first else ''};", cons + ",~{memory}", loc, ip)


def _stage_ptx(nb: int, sfb_off: int, sfb_pitch: int) -> str:
    """One stage's tcgen05 issue (TcGemm's): 10 SFA and 10 SFB scale copies, 10 UMMAs, the commits, one elected
    thread. Operands: stage smem address, accumulator, SFA and SFB TMEM addresses, first-UMMA accumulate flag,
    instruction descriptor, slot-free mbarrier, accumulator-full mbarrier (committed if nonzero)."""
    cpb = desc_bits(0, 128, SW_NONE)
    ab = desc_bits(16, 512, SW_64B)
    bb = desc_bits(16 * nb, 128, SW_NONE)
    t = ["{ .reg .pred e, p, q, r; .reg .b32 l, ta, tb; .reg .b64 ds, da, db;",
         "elect.sync l|e, 0xffffffff; setp.ne.b32 p, $4, 0; setp.eq.b32 q, $4, $4;",
         "setp.ne.and.b32 r, $7, 0, e; cvt.u64.u32 ds, $0; shr.u64 ds, ds, 4;"]
    cp = "tcgen05.cp.cta_group::1.32x128b.warpx4"
    for c in range(CHUNKS):
        t.append(f"add.s64 da, ds, {cpb + (A_BYTES + c * SF_ATOM) // 16}; add.u32 ta, $2, {4 * c}; @e {cp} [ta], da;"
                 f" add.s64 db, ds, {cpb + (sfb_off + c * sfb_pitch) // 16}; add.u32 tb, $3, {4 * c};"
                 f" @e {cp} [tb], db;")
    mma = "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16"
    for kk in range(CHUNKS):
        t.append(f"add.s64 da, ds, {ab + ((kk // 2) * 8192 + (kk % 2) * 32) // 16};"
                 f" add.s64 db, ds, {bb + (B_OFF + kk * 32 * nb) // 16};"
                 f" add.u32 ta, $2, {4 * kk}; add.u32 tb, $3, {4 * kk};"
                 f" @e {mma} [$1], da, db, $5, [ta], [tb], {'p' if kk == 0 else 'q'};")
    commit = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"
    t.append(f"@e {commit} [$6]; @r {commit} [$7]; }}")
    return " ".join(t)


@dsl_user_op
def _issue_stage(st, acc, sfa, sfb, acc0, idesc, bar, accbar, *, text: str, loc=None, ip=None):
    _asm(None, [_i32(v, loc, ip) for v in (st, acc, sfa, sfb, acc0, idesc, bar, accbar)], text,
         "r,r,r,r,r,r,r,r,~{memory}", loc, ip)


@dsl_user_op
def _fence_before(*, loc=None, ip=None):
    nvvm.tcgen05_fence(nvvm.Tcgen05FenceKind.BEFORE_THREAD_SYNC, loc=loc, ip=ip)


@dsl_user_op
def _fence_after(*, loc=None, ip=None):
    nvvm.tcgen05_fence(nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC, loc=loc, ip=ip)


# exact f32 ops of the K45 A1 epilogue (bitwise vs trtllm-gen): no contraction across them
def _f(text, *xs, loc, ip):
    return Float32(_asm(T.f32(), [_f32(x, loc, ip) for x in xs], text, "=f" + ",f" * len(xs), loc, ip, side=False))


@dsl_user_op
def mul_f32(a, b, *, loc=None, ip=None):
    return _f("mul.rn.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def add_f32(a, b, *, loc=None, ip=None):
    return _f("add.rn.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def max_f32(a, b, *, loc=None, ip=None):
    return _f("max.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def abs_f32(a, *, loc=None, ip=None):
    return _f("abs.f32 $0, $1;", a, loc=loc, ip=ip)


@dsl_user_op
def fmin_nan(a, b, *, loc=None, ip=None):
    return _f("min.NaN.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def cvt_e4m3_byte(x, *, loc=None, ip=None):
    return Int32(_asm(T.i32(), [_f32(x, loc, ip)], "{ .reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, $1, $1; "
                      "cvt.u32.u16 $0, t; and.b32 $0, $0, 255; }", "=r,f", loc, ip, side=False))


@dsl_user_op
def e4m3_byte_to_f32(b, *, loc=None, ip=None):
    return Float32(_asm(T.f32(), [_i32(b, loc, ip)], "{ .reg .b16 t; .reg .b32 h2; .reg .f16 lo, hi; "
                        "cvt.u16.u32 t, $1; cvt.rn.f16x2.e4m3x2 h2, t; mov.b32 {lo, hi}, h2; cvt.f32.f16 $0, lo; }",
                        "=f,r", loc, ip, side=False))


@dsl_user_op
def cvt_e2m1x2(hi_v, lo_v, *, loc=None, ip=None):
    """(hi, lo) f32 -> one byte, lo in the low nibble (rn, satfinite)."""
    return Int32(_asm(T.i32(), [_f32(hi_v, loc, ip), _f32(lo_v, loc, ip)],
                      "{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, $1, $2; cvt.u32.u8 $0, t; }", "=r,f,f", loc, ip,
                      side=False))


@dsl_user_op
def bf16_bits_from_f32(x, *, loc=None, ip=None):
    return Int32(_asm(T.i32(), [_f32(x, loc, ip)], "{ .reg .b16 t; cvt.rn.bf16.f32 t, $1; cvt.u32.u16 $0, t; }",
                      "=r,f", loc, ip, side=False))


@dsl_user_op
def ex2_approx(a, *, loc=None, ip=None):
    return _f("ex2.approx.ftz.f32 $0, $1;", a, loc=loc, ip=ip)


@dsl_user_op
def rcp_approx(a, *, loc=None, ip=None):
    return _f("rcp.approx.ftz.f32 $0, $1;", a, loc=loc, ip=ip)


@dsl_user_op
def rcp_rn(a, *, loc=None, ip=None):
    return _f("rcp.rn.f32 $0, $1;", a, loc=loc, ip=ip)


@dsl_user_op
def div_rn(a, b, *, loc=None, ip=None):
    return _f("div.rn.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def div_approx(a, b, *, loc=None, ip=None):
    return _f("div.approx.ftz.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def tanh_approx(a, *, loc=None, ip=None):
    return _f("tanh.approx.f32 $0, $1;", a, loc=loc, ip=ip)


@dsl_user_op
def rcp_or0(sv, x, *, loc=None, ip=None):
    """0 if sv == 0 else rcp.approx.ftz(x)."""
    return _f("{ .reg .pred p; setp.eq.f32 p, $1, 0f00000000; rcp.approx.ftz.f32 $0, $2; @p mov.f32 $0, 0f00000000; }",
              sv, x, loc=loc, ip=ip)


def fv_bits(v: int):
    """FC1 epilogue recipe v (bench/fc1_emul.py's encoding): vs, vx, vr, vo, vq, vqs."""
    return v % 3, v // 3 % 2, v // 6 % 5, v // 30 % 3, v // 90 % 4, v // 360 % 2


@dsl_user_op
def as_f32(x, *, loc=None, ip=None):
    return Float32(llvm.bitcast(T.f32(), Int32(x).ir_value(loc=loc, ip=ip), loc=loc, ip=ip))


# ------------------------------------------------------------------------------------------------- kernel
class _Layout:
    """Smem byte offsets: the weight ring (as many 128 x 640 stages as smem and TMEM hold), the FC1 epilogue's
    transpose buffers, the virtual experts, the job queue, mbarriers, misc words."""

    def __init__(self, nb: int, smem_cap: int, p2s: bool = False):
        self.p2s_bytes = P2S_TILES * TT * 2 if p2s else 0
        self.sfb_off = B_OFF + nb * SLICE
        self.sfb_pitch = 16 * nb
        self.stage = _round_up(self.sfb_off + (CHUNKS - 1) * self.sfb_pitch + SF_ATOM, 1024)
        self.acc_col = 0
        self.sfa_col = NACC * nb
        n = 2
        while self.sfa_col + (n + 1) * SF_COLS <= TMEM_COLS and self._place(n + 1) <= smem_cap:
            n += 1
        self.nstages = n
        assert self._place(n) <= smem_cap, (self.smem, smem_cap)

    def _place(self, ns: int) -> int:
        self.tbuf = ns * self.stage
        self.vinfo = self.tbuf + EPI_WARPS * TB_WARP
        self.vgrp = self.vinfo + NVMAX * 4
        self.queue = self.vgrp + NVMAX * 4
        self.bar = _round_up(self.queue + QUEUE * 4, 8)
        self.nbar = 2 * ns + 2 * NACC
        self.misc = self.bar + self.nbar * 8
        self.p2s = self.misc + MISC_WORDS * 4
        self.smem = self.p2s + self.p2s_bytes
        return self.smem


class TcgMoE:
    """FC1 + FC2 of one decode MoE layer in one persistent launch; `epi` 0 = full, 1 = bound (no epilogue math or
    stores; the FC1 -> FC2 flags stay), 2 = full + every FC1 fp32 accumulator to `dbg` ([rows, 1280], raw W13 row
    order). `ts`: per-CTA globaltimer / clock stamps into `tsb` (int32 [grid, 32]):
      0 entry, 1 griddepcontrol.wait done, 2 tables done, 3 first claim back, 4 first weight TMA issued,
      5 first stage's data in smem (MMA warp), 6 first accumulator ready (epilogue), 7 last FC1 flag stored,
      8 first FC2 accumulator ready, 9 / 10 ns the two staging warps waited on FC1 flags (sum), 11 producer out of
      jobs, 12 epilogue done, 13 exit, 14 / 15 FC1 / FC2 jobs this CTA ran."""

    def __init__(self, grid: int, smem_cap: int, epi: int = 0, steal: bool = True, evict_first: bool = True,
                 ts: bool = False, fv: int = -1, grp: bool = False, split: int = 0, prew: bool = False,
                 n_exp: int = E, p2s: bool = False, route: bool = False, unsafe_nowait: bool = False):
        self.G = grid
        # unsafe_nowait (route only; the fuzz's unsafe twin): skip griddepcontrol.wait, so the tables race the pack
        assert not unsafe_nowait or route
        self.nowait = unsafe_nowait
        # route (P', PFRONT1): no route front. The pack ranked each local pick inside its expert (atomic counts) and
        # wrote erk = e << 16 | rank (-1 = not local); every CTA loads the counts and erk in one round, scans the
        # tiles and places each pick at 32 tb[e] + rank in its smem p2s map (CTA 0 also writes e2p). Implies p2s.
        self.route = route
        if route:
            assert n_exp % 32 == 0 and n_exp <= THREADS, n_exp
            p2s = True
        # experts in the weight / alpha arrays (512, or a DEP rank's local experts); die split at n_exp / 2
        assert 2 <= n_exp <= E and n_exp % 2 == 0
        self.ne = n_exp
        self.half = n_exp // 2
        # v2 (K-MOED4) options, all off = the K-MOED3 kernel:
        #   grp   the tiles of one expert take turns job by job (FC1 (v, jb), (v + 1, jb), ...), so a multi-tile expert's
        #         weights are re-read from L2 right after the first read instead of from DRAM ~10 jobs later
        #   split the last `split` W2 blocks of each die run as one-stage FC2 jobs (finer granularity at the tail)
        #   prew  the first job is claimed (and the launch tag read) before griddepcontrol.wait; needs a ctrl / flag
        #         buffer per call site (TcgRunner slot), whose previous launch is long complete
        self.grp = grp
        self.split = split
        self.prew = prew
        assert split % 2 == 0
        self.ts = ts
        self.fv = fv  # FC1 epilogue recipe (fv_bits); -1 = the K5b / CuTe recipe below (a1 holds [gate alpha])
        self.epi = epi
        self.steal = steal
        self.ef = evict_first
        # p2s (MOED3, DRESB p7/p8): the tables load copies the tiles' row ids into smem, and staging reads them there
        # instead of one global p2t round per FC1 job (same ids: bitwise). Must not cost a ring stage.
        self.p2s = p2s
        self.nb = NB
        self.L = _Layout(NB, smem_cap, p2s)
        if p2s:
            assert self.L.nstages == _Layout(NB, smem_cap).nstages, "p2s map would cost a ring stage"
        self.text = _stage_ptx(NB, self.L.sfb_off, self.L.sfb_pitch)

    @cute.jit
    def __call__(self, tmap13: Int64, w13_sf: Int64, tmap2: Int64, w2_sf: Int64, a1: Int64, a2: Int64, norm: Int64,
                 x: Int64, xsf: Int64, p2t: Int64, t_e: Int64, t_lim: Int64, ntiles: Int64, hq: Int64, hs: Int64,
                 g2: Int64, wfl: Int64, ctrl: Int64, sm_die: Int64, dbg: Int64, tsb: Int64, stream: cuda.CUstream):
        self.kernel(tmap13, w13_sf, tmap2, w2_sf, a1, a2, norm, x, xsf, p2t, t_e, t_lim, ntiles, hq, hs, g2, wfl,
                    ctrl, sm_die, dbg, tsb).launch(grid=[self.G, 1, 1], block=[THREADS, 1, 1], smem=self.L.smem, stream=stream,
                                         use_pdl=True)

    def _misc(self, base):
        return _smem(base + self.L.misc, MISC_WORDS)

    @cute.jit
    def _bar(self, base, i):
        return sptr(base + self.L.bar + i * 8, Int64, 8)

    @cute.jit
    def _info(self, base, v):
        """(expert, first permuted row, tokens) of virtual expert `v`."""
        x = _smem(base + self.L.vinfo, NVMAX)[v]
        return x & 511, (x >> 9) & 65535, x >> 25

    @cute.jit
    def _job(self, base, k):
        """This CTA's `k`-th job word (posted by the producer warp)."""
        qlen = self._misc(base).iterator + _M_QLEN
        while cute.arch.load(qlen, Int32, sem="acquire", scope="cta") <= k:
            pass
        return _smem(base + self.L.queue, QUEUE)[k % QUEUE]

    @cute.jit
    def _wait(self, bar, parity):
        while Int32(cute.arch.mbarrier_try_wait(bar, parity)) == 0:
            pass

    @cute.jit
    def _ts(self, tsb, slot):
        """This thread stamps event `slot` of its CTA (globaltimer and clock)."""
        b = cute.arch.block_idx()[0]
        cute.arch.store(gptr(tsb + Int64(b * 2 * TS_SLOTS + slot) * 4), _gtimer())
        cute.arch.store(gptr(tsb + Int64(b * 2 * TS_SLOTS + TS_SLOTS + slot) * 4), _clock())

    @cute.jit
    def _tsv(self, tsb, slot, v):
        b = cute.arch.block_idx()[0]
        cute.arch.store(gptr(tsb + Int64(b * 2 * TS_SLOTS + slot) * 4), Int32(v))

    @cute.kernel
    def kernel(self, tmap13: Int64, w13_sf: Int64, tmap2: Int64, w2_sf: Int64, a1: Int64, a2: Int64, norm: Int64,
               x: Int64, xsf: Int64, p2t: Int64, t_e: Int64, t_lim: Int64, ntiles: Int64, hq: Int64, hs: Int64,
               g2: Int64, wfl: Int64, ctrl: Int64, sm_die: Int64, dbg: Int64, tsb: Int64):
        L = self.L
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx // 32
        if cutlass.const_expr(self.ts):
            if tidx == 0:
                self._ts(tsb, 0)
                self._tsv(tsb, TS_SLOTS + 14, _smid())  # clock slot 14 holds the CTA's SM id
        alloc = cutlass.utils.SmemAllocator()
        smem = alloc.allocate_array(Int32, L.smem // 4, byte_alignment=1024)
        base = smem.toint()
        misc = self._misc(base)
        ns = L.nstages
        if tidx == 0:
            for i in cutlass.range_constexpr(ns):
                cute.arch.mbarrier_init(self._bar(base, i), 2)
                cute.arch.mbarrier_init(self._bar(base, ns + i), 1)
            for a in cutlass.range_constexpr(NACC):
                cute.arch.mbarrier_init(self._bar(base, 2 * ns + a), 1)
                cute.arch.mbarrier_init(self._bar(base, 2 * ns + NACC + a), EPI_WARPS)
            misc[_M_QLEN] = Int32(0)
            misc[_M_NU0] = Int32(0)
            d = _ldg(sm_die + Int64(_smid()) * 4)
            if d < 0:
                d = bidx % 2
            misc[_M_DIE] = d
            cute.arch.mbarrier_init_fence()
        if warp == MMA_WARP:
            cute.arch.alloc_tmem(TMEM_COLS, misc.iterator + _M_TMEM)
            cute.arch.relinquish_tmem_alloc_permit()
        _fence_before()
        cute.arch.barrier()
        _fence_after()
        first = Int32(0)
        if cutlass.const_expr(self.prew):
            if warp == PROD_WARP:
                first = self._claim(ctrl, misc[_M_DIE])
            if tidx == 0:
                misc[_M_TAG] = _ldg(ctrl + C_TAG * 4, sem="relaxed", scope="gpu") + 1
        if cutlass.const_expr(not self.nowait):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.ts):
            if tidx == 0:
                self._ts(tsb, 1)
        if cutlass.const_expr(not self.prew):
            if tidx == 0:
                misc[_M_TAG] = _ldg(ctrl + C_TAG * 4, sem="relaxed", scope="gpu") + 1
        if cutlass.const_expr(self.route):
            self._route_cnt(t_e, t_lim, p2t, ntiles, base)
        else:
            self._tables(t_e, t_lim, ntiles, p2t, base)
        if cutlass.const_expr(self.ts):
            if tidx == 0:
                self._ts(tsb, 2)
        nu = misc[_M_NV]
        nu0 = misc[_M_NU0]
        if warp < EPI_WARPS:
            self._epilogue(a1, a2, norm, hq, hs, g2, wfl, base, nu, nu0, dbg, tsb)
        if warp == MMA_WARP:
            self._mma(base, nu, nu0, tsb)
        if warp == STG_WARP or warp == STG_WARP + 1:
            self._stage(x, xsf, p2t, hq, hs, wfl, base, nu, nu0, tsb)
        if warp == PROD_WARP:
            self._produce(tmap13, w13_sf, tmap2, w2_sf, ctrl, base, nu, nu0, tsb, first, p2t)
        _fence_before()
        cute.arch.barrier()
        if cutlass.const_expr(self.ts):
            if tidx == 0:
                self._ts(tsb, 13)
        if warp == MMA_WARP:
            _fence_after()
            cute.arch.dealloc_tmem(cute.arch.retrieve_tmem_ptr(Float32, 16, misc.iterator + _M_TMEM), TMEM_COLS)

    @cute.jit
    def _route_cnt(self, erk, e2p, cnt, rc, base):
        """All threads (route mode): the tile table and the smem p2s map from the pack's counts and ranks. One L2
        round: erk (int32 [rows, 10]) into the still unused weight ring by cp.async, while warp 0 loads the 3 count
        slots and the pack's slot word (`cnt` = int32 [3, ne] + slot), picks the launch's slot and scans the tiles
        (lane l: experts [l per, (l + 1) per)). Then every pick is placed at 32 tb[e] + rank; CTA 0 writes e2p."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = cute.arch.lane_idx()
        ne = self.ne
        misc = self._misc(base)
        vinfo = _smem(base + self.L.vinfo, NVMAX)
        hb = base + self.L.tbuf
        tb = _smem(hb, ne)
        cn = _smem(hb + ne * 4, ne)
        p2s = _smem(base + self.L.p2s, P2S_TILES * TT, Int16, 2)
        npk = Int32(rc & Int64(0xFFFFFFFF)) * TOPK
        nv = (npk + 3) // 4
        i = tidx
        while i < nv:
            _cp16(base + i * 16, erk + Int64(i) * 16)
            i += THREADS
        if warp == 0:
            per: cutlass.Constexpr = ne // 32
            sl = _ldg(cnt + Int64(3 * ne) * 4)
            cs = []
            for q in cutlass.range_constexpr(per):
                e = lane * per + q
                c0 = _ldg(cnt + Int64(e) * 4)
                c1 = _ldg(cnt + Int64(ne + e) * 4)
                c2 = _ldg(cnt + Int64(2 * ne + e) * 4)
                c = c0
                if sl == 1:
                    c = c1
                if sl == 2:
                    c = c2
                cs.append(c)
            loc = Int32(0)
            for q in cutlass.range_constexpr(per):
                loc += (cs[q] + TT - 1) // TT
            incl = loc
            for d in cutlass.range_constexpr(5):
                y = _shfl_up(incl, 1 << d)
                if lane >= (1 << d):
                    incl += y
            run = incl - loc
            for q in cutlass.range_constexpr(per):
                tb[lane * per + q] = run
                cn[lane * per + q] = cs[q]
                run += (cs[q] + TT - 1) // TT
            if lane == 31:
                misc[_M_NV] = incl
            if lane == 0:
                misc[_M_SLOT] = sl
        _cp_wait_all()
        cute.arch.barrier()
        if tidx < ne:
            c = cn[tidx]
            t = tb[tidx]
            q = Int32(0)
            while q < c:
                vinfo[t] = tidx | ((t * TT) << 9) | (cutlass.min(c - q, TT) << 25)
                t += 1
                q += TT
        if tidx == 0:
            misc[_M_NU0] = tb[self.half]
        i = tidx
        while i < nv:
            vs = _lds4(base + i * 16)
            ps = []
            for j in cutlass.range_constexpr(4):
                pk = i * 4 + j
                v = vs[j]
                pos = Int32(-1)
                if v >= 0:
                    if pk < npk:  # the copy's last 16 bytes may run past the rows (unwritten padding)
                        pos = tb[v >> 16] * TT + (v & 0xFFFF)
                        p2s[pos] = Int16(pk // TOPK)
                ps.append(pos)
            if bidx == 0:
                _stg4(e2p + Int64(i) * 16, ps[0], ps[1], ps[2], ps[3])
            i += THREADS
        _fence_proxy_async()  # the ring's generic reads before its first TMA writes
        cute.arch.barrier()

    @cute.jit
    def _tables(self, t_e, t_lim, ntiles, p2t, base):
        """All threads: virtual expert t = routing tile t (expert, first permuted row, tokens); the die-0 count is
        the index past the last tile of an expert < 256 (tiles are expert-sorted: checked on the host)."""
        tidx, _, _ = cute.arch.thread_idx()
        misc = self._misc(base)
        vinfo = _smem(base + self.L.vinfo, NVMAX)
        nt = _ldg(ntiles)
        t = tidx
        while t < nt:
            if cutlass.const_expr(self.p2s):
                if t < P2S_TILES:  # p2t holds (max tiles + 1) x 32 ids, so the whole tile is in bounds
                    p2s = _smem(base + self.L.p2s, P2S_TILES * TT, Int16, 2)
                    for i in cutlass.range_constexpr(TT):
                        p2s[t * TT + i] = Int16(_ldg(p2t + Int64(t * TT + i) * 4))
            e = _ldg(t_e + Int64(t) * 4)
            c = cutlass.min(_ldg(t_lim + Int64(t) * 4) - t * TT, TT)
            vinfo[t] = e | ((t * TT) << 9) | (c << 25)
            if e < self.half:
                en = Int32(self.ne)
                if t + 1 < nt:
                    en = _ldg(t_e + Int64(t + 1) * 4)
                if en >= self.half:
                    misc[_M_NU0] = t + 1
            t += THREADS
        if tidx == 0:
            misc[_M_NV] = nt
        cute.arch.barrier()
        if cutlass.const_expr(self.grp):
            vgrp = _smem(base + self.L.vgrp, NVMAX)
            t = tidx
            while t < nt:
                e = vinfo[t] & 511
                v0 = t
                go = Int32(1)
                while go != 0:
                    go = Int32(0)
                    if v0 > 0:
                        if (vinfo[v0 - 1] & 511) == e:
                            v0 -= 1
                            go = Int32(1)
                t1 = t + 1
                go = Int32(1)
                while go != 0:
                    go = Int32(0)
                    if t1 < nt:
                        if (vinfo[t1] & 511) == e:
                            t1 += 1
                            go = Int32(1)
                vgrp[t] = v0 | ((t1 - v0) << 16)
                t += THREADS
            cute.arch.barrier()

    @cute.jit
    def _njobs(self, nud):
        """Jobs of a die with `nud` virtual experts: 10 FC1 jobs each, then the FC2 W2 blocks in pairs except the last
        `split`, which run one per job."""
        n = nud * JOBS
        if cutlass.const_expr(self.split > 0):
            n = nud * FC1_JOBS + (nud * FC2_UNITS + cutlass.min(Int32(self.split), nud * FC2_UNITS)) // 2
        return n

    @cute.jit
    def _fc1_dec(self, base, voff, c):
        """FC1 job `c` of the die whose virtual experts start at `voff` -> (virtual expert, 128-row W13 block)."""
        vn = voff + c // FC1_JOBS
        jb = c % FC1_JOBS
        if cutlass.const_expr(self.grp):
            g = _smem(base + self.L.vgrp, NVMAX)[vn]
            v0 = g & 65535
            nt = g >> 16
            i = c - (v0 - voff) * FC1_JOBS
            vn = v0 + i % nt
            jb = i // nt
        return vn, jb

    @cute.jit
    def _fc2_unit(self, base, voff, u):
        """W2 block `u` of the die -> (virtual expert, 128-row W2 block); blocks 2m, 2m + 1 share a virtual expert."""
        vn = voff + u // FC2_UNITS
        blk = u % FC2_UNITS
        if cutlass.const_expr(self.grp):
            g = _smem(base + self.L.vgrp, NVMAX)[vn]
            v0 = g & 65535
            nt = g >> 16
            i = u - (v0 - voff) * FC2_UNITS
            pi = i >> 1
            vn = v0 + pi % nt
            blk = 2 * (pi // nt) + (i & 1)
        return vn, blk

    @cute.jit
    def _fc2_job(self, nud, g):
        """FC2 job `g` of a die -> (first W2 block, blocks in the job: 2, or 1 in the split tail)."""
        u0 = FP * g
        n = Int32(FP)
        if cutlass.const_expr(self.split > 0):
            nun = nud * FC2_UNITS
            j2 = (nun - cutlass.min(Int32(self.split), nun)) // 2
            if g >= j2:
                u0 = 2 * j2 + (g - j2)
                n = Int32(1)
        return u0, n

    @cute.jit
    def _claim(self, ctrl, d):
        """Lane 0: the next job number of die `d`'s queue; other lanes 0."""
        v = Int32(0)
        if cute.arch.lane_idx() == 0:
            v = cute.arch.atomic_add(gptr(ctrl + (C_CLAIM + 32 * d) * 4), Int32(1), sem="relaxed", scope="gpu")
        return v

    @cute.jit
    def _post(self, base, k, word):
        queue = _smem(base + self.L.queue, QUEUE)
        qlen = self._misc(base).iterator + _M_QLEN
        if cute.arch.lane_idx() == 0:
            queue[k % QUEUE] = word
            cute.arch.store(qlen, k + 1, sem="release", scope="cta")

    @cute.jit
    def _exit(self, ctrl, tag, cnt, base):
        """Lane 0: the last CTA to leave resets the claim counters and publishes the launch tag (route mode: the
        warp then zeroes the count slot every CTA read, for the pack's next launch on that slot)."""
        last = Int32(0)
        if cute.arch.lane_idx() == 0:
            old = cute.arch.atomic_add(gptr(ctrl + C_EXIT * 4), Int32(1), sem="acq_rel", scope="gpu")
            if old == Int32(self.G - 1):
                cute.arch.store(gptr(ctrl + C_CLAIM * 4), Int32(0), sem="relaxed", scope="gpu")
                cute.arch.store(gptr(ctrl + (C_CLAIM + 32) * 4), Int32(0), sem="relaxed", scope="gpu")
                cute.arch.store(gptr(ctrl + C_EXIT * 4), Int32(0), sem="relaxed", scope="gpu")
                cute.arch.store(gptr(ctrl + C_TAG * 4), tag, sem="release", scope="gpu")
                last = Int32(1)
        if cutlass.const_expr(self.route):
            last = cute.arch.shuffle_sync(last, 0)
            if last != 0:
                sl = self._misc(base)[_M_SLOT]
                i = cute.arch.lane_idx()
                while i < self.ne:
                    cute.arch.store(gptr(cnt + Int64(sl * self.ne + i) * 4), Int32(0), sem="relaxed", scope="gpu")
                    i += 32
        cute.arch.sync_warp()

    @cute.jit
    def _issue(self, s, tmap, row0, z, sfsrc, base, tsb):
        """Producer warp: weights of stage `s` into ring slot `s % nstages`: 128 rows from `row0`, 64 B K chunks
        `z..` of `tmap`, then the stage's 10 scale atoms from `sfsrc`."""
        ns = self.L.nstages
        slot = s % ns
        if s >= ns:
            self._wait(self._bar(base, ns + slot), ((s // ns) + 1) & 1)
        if cute.arch.lane_idx() == 0:
            full = self._bar(base, slot)
            dst = base + slot * self.L.stage
            cute.arch.mbarrier_arrive_and_expect_tx(full, STAGE_TX)
            fb = full.toint()
            tma_3d(dst, tmap, Int32(0), row0, Int32(z), fb, self.ef)
            bulk_g2s(dst + A_BYTES, sfsrc, SFA_BYTES, fb, self.ef)
            if cutlass.const_expr(self.ts):
                if s == 0:
                    self._ts(tsb, 4)
        cute.arch.sync_warp()

    @cute.jit
    def _produce(self, tmap13, w13_sf, tmap2, w2_sf, ctrl, base, nu, nu0, tsb, first, cnt):
        """Producer warp: claims jobs from its die's queue (then the other die's), posts them and issues their weight
        stages; the next job is claimed once the current one's stages are issued."""
        misc = self._misc(base)
        home = misc[_M_DIE]
        tag = misc[_M_TAG]
        d = home
        ph = Int32(0)
        s = Int32(0)
        k = Int32(0)
        done = Int32(0)
        n1 = Int32(0)
        n2 = Int32(0)
        nxt = first
        if cutlass.const_expr(not self.prew):
            nxt = self._claim(ctrl, d)
        while done == Int32(0):
            c = cute.arch.shuffle_sync(nxt, 0)
            if cutlass.const_expr(self.ts):
                if k == 0 and cute.arch.lane_idx() == 0:
                    self._ts(tsb, 3)
            nud = nu0 + d * (nu - 2 * nu0)
            voff = d * nu0
            if c >= self._njobs(nud):
                sw = Int32(0)
                if cutlass.const_expr(self.steal):
                    sw = Int32(ph == 0)
                if sw != 0:
                    ph = Int32(1)
                    d = 1 - d
                    nxt = self._claim(ctrl, d)
                else:
                    self._post(base, k, Int32(DONE))
                    k += 1
                    done = Int32(1)
                    if cutlass.const_expr(self.ts):
                        if cute.arch.lane_idx() == 0:
                            self._ts(tsb, 11)
                            self._tsv(tsb, 14, n1)
                            self._tsv(tsb, 15, n2)
                    cute.arch.griddepcontrol_launch_dependents()
                    self._exit(ctrl, tag, cnt, base)
            else:
                self._post(base, k, (d << DIE_SHIFT) | c)
                k += 1
                if c < nud * FC1_JOBS:
                    v, jb = self._fc1_dec(base, voff, c)
                    e, _, _ = self._info(base, v)
                    row0 = e * FC1_N + jb * ROWS
                    for q in cutlass.range_constexpr(FC1_STAGES):
                        self._issue(s, tmap13, row0, q * (KC // 128),
                                    w13_sf + Int64(row0) * (H // 16) + q * SFA_BYTES, base, tsb)
                        s += 1
                    n1 += 1
                else:
                    u0, nn = self._fc2_job(nud, c - nud * FC1_JOBS)
                    for h in cutlass.range_constexpr(FP):
                        if h < nn:
                            v, blk = self._fc2_unit(base, voff, u0 + h)
                            e, _, _ = self._info(base, v)
                            row0 = e * H + blk * ROWS
                            self._issue(s, tmap2, row0, 0, w2_sf + Int64(row0) * (I // 16), base, tsb)
                            s += 1
                    n2 += 1
                nxt = self._claim(ctrl, d)

    @cute.jit
    def _mma_stage(self, s, a, acc0, last, idesc, taddr, base, tsb):
        ns = self.L.nstages
        slot = s % ns
        self._wait(self._bar(base, slot), (s // ns) & 1)
        if cutlass.const_expr(self.ts):
            if s == 0 and cute.arch.lane_idx() == 0:
                self._ts(tsb, 5)
        _fence_after()
        sfa = taddr + self.L.sfa_col + slot * SF_COLS
        _issue_stage(base + slot * self.L.stage, taddr + self.L.acc_col + a * self.nb, sfa, sfa + 4 * CHUNKS, acc0,
                     idesc, self._bar(base, ns + slot).toint(), self._bar(base, 2 * ns + a).toint() * last,
                     text=self.text)

    @cute.jit
    def _mma(self, base, nu, nu0, tsb):
        """MMA warp: an FC1 job accumulates its 4 stages into one accumulator, an FC2 job each stage into its own."""
        taddr = self._misc(base)[_M_TMEM]
        ns = self.L.nstages
        idesc0 = Int32(instr_desc_nvf4(8) & ~(63 << 17))
        s = Int32(0)
        k = Int32(0)
        ka = Int32(0)
        done = Int32(0)
        while done == Int32(0):
            xj = self._job(base, k)
            if xj == Int32(DONE):
                done = Int32(1)
            else:
                d = xj >> DIE_SHIFT
                c = xj & ((1 << DIE_SHIFT) - 1)
                nud = nu0 + d * (nu - 2 * nu0)
                voff = d * nu0
                if c < nud * FC1_JOBS:
                    v, _ = self._fc1_dec(base, voff, c)
                    _, _, cnt = self._info(base, v)
                    idesc = idesc0 | (((cnt + 7) >> 3) << 17)
                    a = ka % NACC
                    if ka >= NACC:
                        self._wait(self._bar(base, 2 * ns + NACC + a), ((ka // NACC) + 1) & 1)
                    q = Int32(0)
                    while q < FC1_STAGES:
                        self._mma_stage(s, a, Int32(q > 0), Int32(q == FC1_STAGES - 1), idesc, taddr, base, tsb)
                        s += 1
                        q += 1
                    ka += 1
                else:
                    u0, nn = self._fc2_job(nud, c - nud * FC1_JOBS)
                    v, _ = self._fc2_unit(base, voff, u0)
                    _, _, cnt = self._info(base, v)
                    idesc = idesc0 | (((cnt + 7) >> 3) << 17)
                    for _h in cutlass.range_constexpr(FP):
                        if _h < nn:
                            a = ka % NACC
                            if ka >= NACC:
                                self._wait(self._bar(base, 2 * ns + NACC + a), ((ka // NACC) + 1) & 1)
                            self._mma_stage(s, a, Int32(0), Int32(1), idesc, taddr, base, tsb)
                            s += 1
                            ka += 1
            k += 1

    @cute.jit
    def _publish(self, s, base):
        """Staging warp: stage `s`'s B operand is in place."""
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()
        if cute.arch.lane_idx() == 0:
            cute.arch.mbarrier_arrive(self._bar(base, s % self.L.nstages))

    @cute.jit
    def _load_b(self, src, ssrc):
        """This lane's token's K slice (320 B at `src`) and its scales (40 B at `ssrc`)."""
        d = cute.make_rmem_tensor((4, SLICE // 16), Int32)
        cute.autovec_copy(_gmem(src, (4, SLICE // 16), align=16), d)
        sf = cute.make_rmem_tensor(SLICE_SF // 4, Int32)
        cute.autovec_copy(_gmem(ssrc, SLICE_SF // 4, align=8), sf)
        return d, sf

    @cute.jit
    def _store_b(self, b, c, cnt, st):
        """Column `c` (if below `cnt`) of stage `st`'s B operand and its scale rows: 16 B K columns `nb` columns
        apart, the scale rows `sfb_pitch` apart."""
        d, sf = b
        if c < cnt:
            dst = cute.make_tensor(sptr(st + B_OFF + c * 16, align=16),
                                   cute.make_layout((4, SLICE // 16), stride=(1, 4 * self.nb)))
            cute.autovec_copy(d, dst)
            sfd = cute.make_tensor(sptr(st + self.L.sfb_off + c * 16),
                                   cute.make_layout(SLICE_SF // 4, stride=self.L.sfb_pitch // 4))
            cute.autovec_copy(sf, sfd)

    @cute.jit
    def _stage(self, x, xsf, p2t, hq, hs, wfl, base, nu, nu0, tsb):
        """Staging warp `kw`: FC1 stages `kw, kw + 2` of each FC1 job (the K slices of the tile's token rows), and
        every other FC2 job's intermediates (once its 10 FC1 flags carry this launch's tag)."""
        warp = cute.arch.thread_idx()[0] // 32
        lane = cute.arch.lane_idx()
        kw = warp - STG_WARP
        ns = self.L.nstages
        tag = self._misc(base)[_M_TAG]
        s = Int32(0)
        k = Int32(0)
        wt = Int32(0)
        nw = Int32(0)
        f2 = Int32(0)
        done = Int32(0)
        while done == Int32(0):
            xj = self._job(base, k)
            if xj == Int32(DONE):
                done = Int32(1)
            else:
                d = xj >> DIE_SHIFT
                c = xj & ((1 << DIE_SHIFT) - 1)
                nud = nu0 + d * (nu - 2 * nu0)
                voff = d * nu0
                if c < nud * FC1_JOBS:
                    v, _ = self._fc1_dec(base, voff, c)
                    _, start, cnt = self._info(base, v)
                    ri = start + cutlass.min(lane, cnt - 1)
                    row = Int64(0)
                    if cutlass.const_expr(self.route):  # every tile is in the map (checked on the host)
                        row = Int64(_smem(base + self.L.p2s, P2S_TILES * TT, Int16, 2)[ri])
                    elif cutlass.const_expr(self.p2s):
                        if start < Int32(P2S_TILES * TT):
                            row = Int64(_smem(base + self.L.p2s, P2S_TILES * TT, Int16, 2)[ri])
                        else:
                            row = Int64(_ldg(p2t + Int64(ri) * 4))
                    else:
                        row = Int64(_ldg(p2t + Int64(ri) * 4))
                    q = kw
                    while q < FC1_STAGES:
                        sq = s + q
                        b = self._load_b(x + row * X_BYTES + q * SLICE, xsf + row * XS_BYTES + q * SLICE_SF)
                        if sq >= ns:
                            self._wait(self._bar(base, ns + sq % ns), ((sq // ns) + 1) & 1)
                        self._store_b(b, lane, cnt, base + (sq % ns) * self.L.stage)
                        self._publish(sq, base)
                        q += 2
                    s += FC1_STAGES
                else:
                    u0, nn = self._fc2_job(nud, c - nud * FC1_JOBS)
                    if f2 % 2 == kw:  # the two staging warps take FC2 jobs in turn
                        v, _ = self._fc2_unit(base, voff, u0)
                        w_, n_ = self._stage_fc2(v, s, nn, hq, hs, wfl, tag, base)
                        wt += w_
                        nw += n_
                    s += nn
                    f2 += 1
            k += 1
        if cutlass.const_expr(self.ts):
            if lane == 0:
                self._tsv(tsb, 9 + kw, wt)
                self._tsv(tsb, TS_SLOTS + 9 + kw, nw)

    @cute.jit
    def _stage_fc2(self, v, s, nn, hq, hs, wfl, tag, base):
        """Staging warp: the `nn` stages of an FC2 job share one B operand (tile `v`'s intermediates), staged once
        its 10 FC1 flags carry this launch's tag. Returns (ns spent polling, 1 if a flag was not yet set)."""
        lane = cute.arch.lane_idx()
        ns = self.L.nstages
        _, start, cnt = self._info(base, v)
        fl = gptr(wfl + (v * FC1_JOBS + lane % FC1_JOBS) * 4)
        ok = Int32(0)
        polls = Int32(0)
        t0 = Int32(0)
        if cutlass.const_expr(self.ts):
            t0 = _gtimer()
        while ok == Int32(0):
            got = cute.arch.load(fl, Int32, sem="acquire", scope="gpu")
            ok = Int32(cute.arch.vote_all_sync(got == tag))
            polls += 1
        w = Int32(0)
        if cutlass.const_expr(self.ts):
            w = _gtimer() - t0
        cute.arch.sync_warp()
        pos = Int64(start + cutlass.min(lane, cnt - 1))
        b = self._load_b(hq + pos * I_ROW, hs + pos * IS_ROW)
        for h in cutlass.range_constexpr(FP):
            if h < nn:
                sh = s + h
                if sh >= ns:
                    self._wait(self._bar(base, ns + sh % ns), ((sh // ns) + 1) & 1)
        for h in cutlass.range_constexpr(FP):
            if h < nn:
                self._store_b(b, lane, cnt, base + ((s + h) % ns) * self.L.stage)
        for h in cutlass.range_constexpr(FP):
            if h < nn:
                self._publish(s + h, base)
        return w, Int32(polls > 1)

    @cute.jit
    def _acc_wait(self, base, tl, ka):
        a = ka % NACC
        self._wait(self._bar(base, 2 * self.L.nstages + a), (ka // NACC) & 1)
        _fence_after()
        return tl + a * self.nb

    @cute.jit
    def _acc_free(self, base, ka):
        _fence_before()
        cute.arch.sync_warp()
        if cute.arch.lane_idx() == 0:
            cute.arch.mbarrier_arrive(self._bar(base, 2 * self.L.nstages + NACC + ka % NACC))

    @cute.jit
    def _epilogue(self, a1, a2, norm, hq, hs, g2, wfl, base, nu, nu0, dbg, tsb):
        L = self.L
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // 32
        misc = self._misc(base)
        tag = misc[_M_TAG]
        nc = _ldg(norm, Float32)
        tl = misc[_M_TMEM] + ((warp * 32) << 16) + L.acc_col
        tb = base + L.tbuf + warp * TB_WARP
        k = Int32(0)
        ka = Int32(0)
        f2 = Int32(1)
        done = Int32(0)
        while done == Int32(0):
            xj = self._job(base, k)
            if xj == Int32(DONE):
                done = Int32(1)
            else:
                d = xj >> DIE_SHIFT
                c = xj & ((1 << DIE_SHIFT) - 1)
                nud = nu0 + d * (nu - 2 * nu0)
                voff = d * nu0
                if c < nud * FC1_JOBS:
                    v, jb = self._fc1_dec(base, voff, c)
                    e, start, cnt = self._info(base, v)
                    ta = self._acc_wait(base, tl, ka)
                    if cutlass.const_expr(self.ts):
                        if ka == 0 and tidx == 0:
                            self._ts(tsb, 6)
                    if cutlass.const_expr(self.epi != 1):
                        al = _ldg(a1 + Int64(e) * 4, Float32)
                        cl = al
                        if cutlass.const_expr(self.fv >= 0 and fv_bits(self.fv)[0] >= 1):
                            cl = _ldg(a1 + Int64(self.ne + e) * 4, Float32)  # g1_scale_c (a1 = [gate alpha, scale_c])
                        self._fc1_out(ta, cnt, start, jb * 4 + warp, al, cl, nc, hq, hs, tb, dbg)
                    self._acc_free(base, ka)
                    cute.arch.barrier(barrier_id=_EPI_BAR, number_of_threads=EPI_WARPS * 32)
                    if tidx == 0:
                        cute.arch.store(gptr(wfl + (v * FC1_JOBS + jb) * 4), tag, sem="release", scope="gpu")
                        if cutlass.const_expr(self.ts):
                            self._ts(tsb, 7)
                    ka += 1
                else:
                    u0, nn = self._fc2_job(nud, c - nud * FC1_JOBS)
                    v, _ = self._fc2_unit(base, voff, u0)
                    e, start, cnt = self._info(base, v)
                    al = Float32(0.0)
                    if cutlass.const_expr(self.epi != 1):
                        al = _ldg(a2 + Int64(e) * 4, Float32)
                    for h in cutlass.range_constexpr(FP):
                        if h < nn:
                            _, blk = self._fc2_unit(base, voff, u0 + h)
                            ta = self._acc_wait(base, tl, ka)
                            if cutlass.const_expr(self.ts):
                                if f2 == 1 and tidx == 0:
                                    self._ts(tsb, 8)
                                f2 = Int32(0)
                            if cutlass.const_expr(self.epi != 1):
                                self._fc2_out(ta, cnt, start, blk, al, g2)
                            self._acc_free(base, ka)
                            ka += 1
            k += 1
        if cutlass.const_expr(self.ts):
            if tidx == 0:
                self._ts(tsb, 12)

    @cute.jit
    def _fc1_out(self, ta, cnt, start, blk, al, cl, nc, hq, hs, tb, dbg):
        """Warp: its 32 W13 rows (block `blk` of the expert, trtllm-gen order: rows m / 8 + m of half hf are up /
        gate of output 2m + hf) x the tile's tokens through smem, then lane = token: SwiGLU, NVFP4 (the K45 A1
        recipe) into H[start + lane, 16 blk ..]."""
        lane = cute.arch.lane_idx()
        tbw = _smem(tb, 32 * 33, Float32)
        g = Int32(0)
        while 8 * g < cnt:
            v = ld_acc(ta + 8 * g, 8)
            for i in cutlass.range_constexpr(8):
                tbw[lane * 33 + 8 * g + i] = as_f32(v[i])
            g += 1
        cute.arch.sync_warp()
        if cutlass.const_expr(self.epi == 2):
            if lane < cnt:
                pd = Int64(start + lane) * FC1_N + blk * 32
                for r in cutlass.range_constexpr(32):
                    cute.arch.store(gptr(dbg + (pd + r) * 4, Float32), tbw[r * 33 + lane])
        if lane < cnt:
            hv = []
            am = Float32(0.0)
            if cutlass.const_expr(self.fv < 0):
                for m in cutlass.range_constexpr(8):
                    for hf in cutlass.range_constexpr(2):
                        u = tbw[(16 * hf + m) * 33 + lane]
                        gq = tbw[(16 * hf + 8 + m) * 33 + lane]
                        ua = mul_f32(u, al)
                        ga = mul_f32(gq, al)
                        tl_ = mul_f32(ga, Float32(-LOG2E))
                        ed = add_f32(cute.math.exp2(tl_, fastmath=True), Float32(1.0))
                        hv.append(mul_f32(mul_f32(cute.arch.rcp_approx(ed), ga), ua))
                # hv is ordered (m, hf): output 2m + hf is hv[2m + hf]
                for i in cutlass.range_constexpr(16):
                    am = max_f32(am, abs_f32(hv[i]))
                sfv = mul_f32(mul_f32(am, Float32(RCP6)), nc)
                sf8 = cvt_e4m3_byte(sfv)
                sc = fmin_nan(mul_f32(cute.arch.rcp_approx(e4m3_byte_to_f32(sf8)), nc), Float32(FLT_MAX))
            else:
                hv, sf8, sc = self._fc1_recipe(tbw, lane, al, cl, nc)
            wlo = Int32(0)
            whi = Int32(0)
            for m in cutlass.range_constexpr(4):
                wlo = wlo | (cvt_e2m1x2(mul_f32(hv[2 * m + 1], sc), mul_f32(hv[2 * m], sc)) << (8 * m))
                whi = whi | (cvt_e2m1x2(mul_f32(hv[2 * m + 9], sc), mul_f32(hv[2 * m + 8], sc)) << (8 * m))
            pos = Int64(start + lane)
            q = cute.make_rmem_tensor(2, Int32)
            q[0] = wlo
            q[1] = whi
            cute.autovec_copy(q, _gmem(hq + pos * I_ROW + blk * 8, 2, align=8))
            cute.arch.store(gptr(hs + pos * IS_ROW + blk, Uint8, 1), Uint8(sf8))
        cute.arch.sync_warp()

    def _fc1_recipe(self, tbw, lane, al, cl, nc):
        """SwiGLU + NVFP4 block scale of recipe self.fv (fc1_emul.py), every op explicit PTX. Plain Python traced
        inline (not preprocessed): Python loops / ifs only, all on trace-time constants."""
        vs, vx, vr, vo, vq, vqs = fv_bits(self.fv)
        hv = []
        am = Float32(0.0)
        for m in range(8):
            for hf in range(2):
                u = tbw[(16 * hf + m) * 33 + lane]
                gq = tbw[(16 * hf + 8 + m) * 33 + lane]
                ga = mul_f32(gq, al)
                ua = u if vs == 2 else mul_f32(u, cl if vs == 1 else al)
                ex = Float32(0.0)
                if vx == 0:
                    ex = ex2_approx(mul_f32(ga, Float32(-LOG2E)))
                else:
                    ex = cute.math.exp(Float32(0.0) - ga, fastmath=False)
                d = add_f32(ex, Float32(1.0))
                h = Float32(0.0)
                if vr == 2:
                    h = mul_f32(div_rn(ga, d), ua)
                elif vr == 3:
                    h = mul_f32(div_approx(ga, d), ua)
                else:
                    sg = Float32(0.0)
                    if vr == 0:
                        sg = rcp_approx(d)
                    elif vr == 1:
                        sg = rcp_rn(d)
                    else:
                        sg = add_f32(mul_f32(Float32(0.5), tanh_approx(mul_f32(Float32(0.5), ga))), Float32(0.5))
                    if vo == 0:
                        h = mul_f32(mul_f32(sg, ga), ua)
                    elif vo == 1:
                        h = mul_f32(sg, mul_f32(ga, ua))
                    else:
                        h = mul_f32(ga, mul_f32(sg, ua))
                if vs == 2:
                    h = mul_f32(h, cl)
                hv.append(h)
        for i in range(16):
            am = max_f32(am, abs_f32(hv[i]))
        s = nc if vqs == 0 else Float32(1.0)
        if vq == 0:
            sf8 = cvt_e4m3_byte(mul_f32(mul_f32(am, Float32(RCP6)), s))
            sc = fmin_nan(mul_f32(rcp_approx(e4m3_byte_to_f32(sf8)), s), Float32(FLT_MAX))
        elif vq == 1:
            sf8 = cvt_e4m3_byte(mul_f32(s, mul_f32(am, rcp_approx(Float32(6.0)))))
            sv = e4m3_byte_to_f32(sf8)
            sc = rcp_or0(sv, mul_f32(sv, rcp_approx(s)))
        elif vq == 2:
            sf8 = cvt_e4m3_byte(div_rn(mul_f32(am, s), Float32(6.0)))
            sc = div_rn(s, e4m3_byte_to_f32(sf8))
        else:
            sf8 = cvt_e4m3_byte(mul_f32(mul_f32(am, s), Float32(RCP6)))
            sc = mul_f32(rcp_approx(e4m3_byte_to_f32(sf8)), s)
        return hv, sf8, sc

    @cute.jit
    def _fc2_out(self, ta, cnt, start, jo, al, g2):
        """Warp: bf16(alpha2 * acc) of its 32 W2 rows (block 4 jo + warp; lane l is hidden column 4 (l % 8) + l / 8
        of the block, trtllm-gen order) for the tile's tokens into G2[start + c, ...]."""
        lane = cute.arch.lane_idx()
        warp = cute.arch.thread_idx()[0] // 32
        hh = (4 * jo + warp) * 32 + 4 * (lane % 8) + lane // 8
        g = Int32(0)
        while 8 * g < cnt:
            v = ld_acc(ta + 8 * g, 8)
            for i in cutlass.range_constexpr(8):
                c = 8 * g + i
                if c < cnt:
                    cute.arch.store(gptr(g2 + (Int64(start + c) * H + hh) * 2, Int16, 2),
                                    Int16(bf16_bits_from_f32(mul_f32(al, as_f32(v[i])))))
            g += 1


# ------------------------------------------------------------------------------------------------- host
def tensor_map(w: torch.Tensor, rows_box: int, chunks_box: int) -> torch.Tensor:
    """Device copy of a 3D TMA descriptor of K-major NVFP4 rows (`[rows, K / 2]` bytes): boxes of `chunks_box` 64 B
    K chunks x `rows_box` rows, chunk-major with the 64 B swizzle (UMMA SW64 K-major)."""
    kb = w.shape[-1]
    rows = w.numel() // kb
    err, tmap = cuda.cuTensorMapEncodeTiled(
        cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, w.data_ptr(),
        [cuda.cuuint64_t(64), cuda.cuuint64_t(rows), cuda.cuuint64_t(kb // 64)],
        [cuda.cuuint64_t(kb), cuda.cuuint64_t(64)],
        [cuda.cuuint32_t(64), cuda.cuuint32_t(rows_box), cuda.cuuint32_t(chunks_box)],
        [cuda.cuuint32_t(1)] * 3, cuda.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
        cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_64B,
        cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        cuda.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuTensorMapEncodeTiled failed: {err}")
    words = [int(v) for v in tmap.opaque]
    return torch.tensor([v - (1 << 64) if v >= 1 << 63 else v for v in words], dtype=torch.int64, device=w.device)


def route_tiles(rows: int, n_exp: int) -> int:
    """Upper bound on the tile-32 routing tiles of `rows` gathered rows over `n_exp` local experts."""
    rem = rows * TOPK
    return min(n_exp, rem) + (rem - min(n_exp, rem)) // TT


class TcgRunner:
    """Buffers, descriptors and the compiled kernel for one device; `smid_die`: int32[>= 256] smid -> die (-1 = by
    CTA parity). `a1` / `a2`: per-expert FC1 / FC2 alphas, `norm`: 1 / FC2 input global scale (fp32 [1])."""

    def __init__(self, dev, smid_die, a1, a2, norm, epi=0, steal=True, evict_first=True, grid=0, ts=False, fv=-1,
                 c1=None, grp=False, split=0, prew=False, nslot=1, n_exp=E, p2s=False, route=False,
                 unsafe_nowait=False):
        props = torch.cuda.get_device_properties(dev)
        self.k = TcgMoE(grid or props.multi_processor_count, props.shared_memory_per_block_optin, epi, steal,
                        evict_first, ts, fv, grp=grp, split=split, prew=prew, n_exp=n_exp, p2s=p2s, route=route,
                        unsafe_nowait=unsafe_nowait)
        if route:  # e2p (the finalize's index map) is written by CTA 0, 16 bytes at a time
            self.e2p = torch.full((NVMAX * TT + 4,), -1, dtype=torch.int32, device=dev)
        self.nslot = nslot  # call sites with their own claim counters / FC1 flags (prew needs one per MoE layer)
        if fv >= 0 and fv_bits(fv)[0] >= 1:
            a1 = torch.cat([a1.reshape(-1).float(), c1.reshape(-1).float().to(a1.device)])
        self.tsb = torch.zeros(self.k.G * 2 * TS_SLOTS, dtype=torch.int32, device=dev)
        self.dbg = torch.zeros((NVMAX * TT, FC1_N) if epi == 2 else (1,), dtype=torch.float32, device=dev)
        self.smid_die = smid_die.to(dev, torch.int32).contiguous()
        self.a1, self.a2, self.norm = (t.to(dev, torch.float32).contiguous() for t in (a1, a2, norm))
        self.ctrl = torch.zeros(nslot, C_WORDS, dtype=torch.int32, device=dev)
        self.wfl = torch.zeros(nslot, NVMAX * FC1_JOBS, dtype=torch.int32, device=dev)
        self.hq = torch.zeros(NVMAX * TT, I // 2, dtype=torch.uint8, device=dev)
        self.hs = torch.zeros(NVMAX * TT, I // 16, dtype=torch.uint8, device=dev)
        self.g2 = torch.zeros(NVMAX * TT, H, dtype=torch.bfloat16, device=dev)
        self.tmaps = {}
        self.compiled = None

    def info(self):
        L = self.k.L
        return {"grid": self.k.G, "nstages": L.nstages, "stage_bytes": L.stage, "smem": L.smem, "epi": self.k.epi,
                "steal": self.k.steal, "ts": self.k.ts, "fv": self.k.fv, "grp": self.k.grp, "split": self.k.split,
                "prew": self.k.prew, "nslot": self.nslot, "n_exp": self.k.ne, "p2s": self.k.p2s, "route": self.k.route}

    def __call__(self, w1, s1, w2, s2, x_fp4, x_sf, md, slot=0, a1=None, a2=None, norm=None, erk=None, cnt=None,
                 rows=0):
        """w1 [n_exp, 1280, 1280 B], w2 [n_exp, 2560, 320 B] (trtllm-gen layout), their block scales s1 / s2; x_fp4 /
        x_sf: the layer input rows (NVFP4, linear scales); md: the tile-32 routing metadata; a1 / a2 / norm: this
        layer's fp32 alphas and FC2 input scale (default: the runner's). Writes self.g2 rows at the permuted positions."""
        key = w1.data_ptr()
        if key not in self.tmaps:
            self.tmaps[key] = (tensor_map(w1.view(torch.uint8).reshape(-1, H // 2), ROWS, KC // 128),
                               tensor_map(w2.view(torch.uint8).reshape(-1, I // 2), ROWS, I // 128))
        t13, t2 = self.tmaps[key]
        P = lambda t: Int64(t.data_ptr())  # noqa: E731
        a1, a2, norm = (self.a1 if a1 is None else a1), (self.a2 if a2 is None else a2), (self.norm if norm is None else norm)
        if self.k.route:  # md unused: erk (int32 >= [rows * 10 + 3]) and the pack's counts `cnt` (int32 [3 ne + 1])
            assert erk is not None and erk.dtype == torch.int32 and erk.numel() >= rows * TOPK + 3
            assert cnt is not None and cnt.dtype == torch.int32 and cnt.numel() >= 3 * self.k.ne + 1
            assert route_tiles(rows, self.k.ne) <= P2S_TILES, (rows, self.k.ne)
            tabs = [P(cnt), P(erk), P(self.e2p), Int64(rows)]
        else:
            tabs = [P(md.permuted_idx_to_token_idx), P(md.cta_idx_xy_to_batch_idx), P(md.cta_idx_xy_to_mn_limit),
                    P(md.num_non_exiting_ctas)]
        args = [P(t13), P(s1), P(t2), P(s2), P(a1), P(a2), P(norm), P(x_fp4), P(x_sf), *tabs,
                P(self.hq), P(self.hs), P(self.g2), P(self.wfl[slot]), P(self.ctrl[slot]),
                P(self.smid_die), P(self.dbg), P(self.tsb)]
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        if self.compiled is None:
            self.compiled = cute.compile(self.k, *args, stream)
        self.compiled(*args, stream)
        return self.g2
