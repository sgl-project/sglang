# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""HC5 (SGLANG_Q38_HC_UP_SWAP): `hc_up_gate_mean`'s math with the up GEMM's operands swapped.

`mixed[t, h] = 1/C * sum_s sigmoid((low @ up^T)[t, s*H + h]) * normed[t, s*H + h]` for decode rows (<= 96),
C = 4. One CTA per 32 hidden columns (H / 32 CTAs), one tile each:

* MMA M = 128 = the CTA's 4 streams x 32 columns of the up weight, read from tensor memory (the A operand);
  N = rows rounded up to 16 (`low`, the B operand, TMA'd into SW128 K-major shared memory after
  `griddepcontrol.wait`). The weight slice is static: before the wait, each of the 256 epilogue threads loads half
  of its weight row (rank / 2 bf16) from global memory and stores it with `tcgen05.st.32x32b`.
* TMEM lane 32q + 8s + jj holds stream s, hidden column 8q + jj, so a `tcgen05.ld.16x256b` pair (lanes 32q..+15
  and +16..+31) hands a thread all 4 streams of its (row, column). The epilogue then forms each element with the
  4-stream kernel's statements in its order (sigmoid, product, running sum over s, times 1/C, one rounding), so
  `mixed` is bitwise `hc_up_gate_mean`'s when the swapped MMA's fp32 sums are (the HC5 probe checks that).
* `ss`: the deferred-rstd form (`normed` is the stream before its rstd, `rstd` fp32 [>= rows, C]).

`w_path` (how the weight slice gets to the MMA; HC5 R1b / R1c):
* "reg": registers -> `tcgen05.st` before `griddepcontrol.wait` (lands ~0.5 us after the wait at <= 64 rows).
* "smem": TMA (one 5-D box a K block, row L = 32q + 8s + jj) -> SW128 shared memory at kernel start; A read from
  shared memory (80 KB of it; slower in the chain at 32 / 64 / 96 rows, HC5 hc5-swap4).
* "cp": the same TMA into a `CP_STAGES`-deep 16 KB ring, `tcgen05.cp.128x256b` -> TMEM by a 10th warp; A from TMEM.

`mode` "dump" / "ref" are probes (HC5 bench): "dump" writes the swapped accumulator, "ref" runs the unswapped
M = `ref_m` MMA (A = `low`, B = the same weight rows, staged in shared memory) and writes its accumulator; both
also write the MMA's clock count (operands ready -> accumulator committed).
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import BFloat16, Boolean, Float32, Int32, Int64, Uint64
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm, nvvm, vector
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op

try:
    from sglang.kernels.ops.gemm.mid_rows.hc_up_gate_mean import _PDL, _sigmoid
    from sglang.kernels.ops.gemm.mid_rows.utils import make_ptr
except ImportError:  # HC5 local compile check (no sglang): the same asm
    from cutlass.cute.runtime import make_ptr

    _PDL = True

    @dsl_user_op
    def _sigmoid(x, *, loc=None, ip=None):
        return cutlass.Float32(
            llvm.inline_asm(
                T.f32(),
                [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
                "{ .reg .f32 t; mul.f32 t, $1, 0f3F000000; tanh.approx.f32 t, t; "
                "fma.rn.f32 $0, t, 0f3F000000, 0f3F000000; }",
                "=f,f",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )


MAX_ROWS = 96
_LDALL = __import__("os").environ.get("SGLANG_Q38_HC_UP_SWAP_LDALL", "0") == "1"  # HC5 bench variant
_BH = 32  # hidden columns a CTA
_ENV = __import__("os").environ
WSMEM_ROWS = int(_ENV.get("SGLANG_Q38_HC_UP_SWAP_WSMEM_ROWS", "0"))  # rows <= this: w_path "smem"
WCP_ROWS = int(_ENV.get("SGLANG_Q38_HC_UP_SWAP_WCP_ROWS", "0"))  # else rows <= this: "cp"; else "reg"
CP_STAGES = int(_ENV.get("SGLANG_Q38_HC_UP_SWAP_CP_STAGES", "3"))
# The TMA paths' CTAs padded to >= this many bytes of smem: unpadded, neighbour CTAs that land beside them double K2
# in the chain (HC5 R1c-R1e). The register path is never padded (it must start beside K1).
SMEM_MIN = int(_ENV.get("SGLANG_Q38_HC_UP_SWAP_SMEM_MIN", "0"))


def _tptr(addr, loc, ip):
    return llvm.inttoptr(
        llvm.PointerType.get(cute.AddressSpace.tmem.value), Int32(addr).ir_value(loc=loc, ip=ip), loc=loc, ip=ip
    )


@dsl_user_op
def _mma(d_tmem, a, b_desc, idesc, acc, a_tmem: bool, *, loc=None, ip=None):
    """One tcgen05.mma.cta_group::1.kind::f16; A from TMEM (`a` a TMEM address) or shared memory (a descriptor)."""
    a_val = _tptr(a, loc, ip) if a_tmem else Uint64(a).ir_value(loc=loc, ip=ip)
    nvvm.tcgen05_mma(
        nvvm.Tcgen05MMAKind.F16,
        nvvm.CTAGroupKind.CTA_1,
        _tptr(d_tmem, loc, ip),
        a_val,
        Uint64(b_desc).ir_value(loc=loc, ip=ip),
        Int32(idesc).ir_value(loc=loc, ip=ip),
        Boolean(acc).ir_value(loc=loc, ip=ip),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _commit(mbar, *, loc=None, ip=None):
    nvvm.tcgen05_commit(mbar.to_llvm_ptr(loc=loc, ip=ip), group=nvvm.CTAGroupKind.CTA_1, loc=loc, ip=ip)


@dsl_user_op
def _fence_before(*, loc=None, ip=None):
    nvvm.tcgen05_fence(nvvm.Tcgen05FenceKind.BEFORE_THREAD_SYNC, loc=loc, ip=ip)


@dsl_user_op
def _fence_after(*, loc=None, ip=None):
    nvvm.tcgen05_fence(nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC, loc=loc, ip=ip)


@dsl_user_op
def _wait_st(*, loc=None, ip=None):
    nvvm.tcgen05_wait(nvvm.Tcgen05WaitKind.STORE, loc=loc, ip=ip)


@dsl_user_op
def _wait_ld(*, loc=None, ip=None):
    nvvm.tcgen05_wait(nvvm.Tcgen05WaitKind.LOAD, loc=loc, ip=ip)


@dsl_user_op
def _ld(addr, shape: str, nregs: int, *, loc=None, ip=None):
    """tcgen05.ld.sync.aligned.<shape>.x<n>.b32 -> `nregs` fp32 values (TensorSSA)."""
    sh = {"32x32b": nvvm.Tcgen05LdStShape.SHAPE_32X32B, "16x256b": nvvm.Tcgen05LdStShape.SHAPE_16X256B}[shape]
    vi = ir.VectorType.get([nregs], Int32.mlir_type, loc=loc)
    vf = ir.VectorType.get([nregs], Float32.mlir_type, loc=loc)
    regs = nvvm.tcgen05_ld(vi, sh, _tptr(addr, loc, ip), loc=loc, ip=ip)
    return cute.TensorSSA(llvm.bitcast(vf, regs, loc=loc, ip=ip), (nregs,), Float32)


@dsl_user_op
def _st32(addr, vals, first: int, num: int, *, loc=None, ip=None):
    """tcgen05.st.sync.aligned.32x32b.x<num>.b32 of the Int32 rmem values vals[first : first + num]."""
    vi = ir.VectorType.get([num], Int32.mlir_type, loc=loc)
    vec = vector.from_elements(vi, [vals[first + i].ir_value(loc=loc, ip=ip) for i in range(num)], loc=loc, ip=ip)
    nvvm.tcgen05_st(nvvm.Tcgen05LdStShape.SHAPE_32X32B, _tptr(addr, loc, ip), vec, loc=loc, ip=ip)


@dsl_user_op
def _cp(taddr, desc, *, loc=None, ip=None):
    """tcgen05.cp.cta_group::1.128x256b: 128 rows x 16 bf16 (a K16 slice, SW128 K-major descriptor) -> TMEM."""
    nvvm.tcgen05_cp(nvvm.Tcgen05CpShape.SHAPE_128x256b, _tptr(taddr, loc, ip), Uint64(desc).ir_value(loc=loc, ip=ip),
                    group=nvvm.CTAGroupKind.CTA_1, loc=loc, ip=ip)


@dsl_user_op
def _smid(*, loc=None, ip=None):
    return Int32(llvm.inline_asm(T.i32(), [], "mov.u32 $0, %smid;", "=r", has_side_effects=True,
                                 is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def _dsmem(*, loc=None, ip=None):
    return Int32(llvm.inline_asm(T.i32(), [], "mov.u32 $0, %dynamic_smem_size;", "=r", has_side_effects=True,
                                 is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def _gtime(*, loc=None, ip=None):
    return Int64(llvm.inline_asm(T.i64(), [], "mov.u64 $0, %globaltimer;", "=l", has_side_effects=True,
                                 is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


def _idesc(m: int, n: int) -> int:
    """kind::f16 instruction descriptor: fp32 D, bf16 A and B, both K-major."""
    return (1 << 4) | (1 << 7) | (1 << 10) | ((n >> 3) << 17) | ((m >> 4) << 24)


# SW128 K-major shared-memory matrix descriptor: LBO 16 B (unused), SBO 1024 B (8 rows of 128 B), sm100 version
# bit, 128-byte swizzle. The start address (>> 4) goes in bits 0-13.
_SDESC = (1 << 16) | ((1024 >> 4) << 32) | (1 << 46) | (2 << 61)


class HcUpGateSwapKernel:
    def __init__(self, n: int, hc: int, hidden: int, rank: int, ss: bool = False, release_early: bool = False,
                 mode: str = "full", ref_m: int = 64, stamp: bool = False, w_path: str = "reg",
                 cp_stages: int = 3, smem_min: int = 0):
        assert hc == 4 and hidden % _BH == 0 and rank % 64 == 0 and rank // 2 <= 160
        assert n % 16 == 0 and 16 <= n <= (128 if mode == "ref" else MAX_ROWS)
        assert mode in ("full", "dump", "ref") and ref_m in (64, 128)
        assert mode != "ref" or n == ref_m, "ref: the low tile is the unswapped MMA's M tile"
        self.n, self.hc, self.hidden, self.rank = n, hc, hidden, rank
        self.ss, self.release_early, self.mode, self.ref_m = bool(ss), bool(release_early), mode, ref_m
        # HC5 bench: globaltimer stamps of each CTA's phases into stamp_ptr [H / 32, 16] (full mode; slot 8 = %smid, 9 = dynamic smem bytes)
        self.stamp = bool(stamp) and mode == "full"
        assert w_path in ("reg", "smem", "cp") and 1 <= cp_stages <= rank // 64
        self.w_smem = w_path == "smem" and mode != "ref"
        self.w_cp = w_path == "cp" and mode != "ref"
        self.w_reg = not (self.w_smem or self.w_cp)
        self.cp_stages = cp_stages
        self.w_warp = 9  # "cp": TMA + tcgen05.cp of the weights
        used = n * 128 * (rank // 64) + (0 if self.w_reg else 16384 * (cp_stages if self.w_cp else rank // 64)) + 2048
        self.pad = max(0, smem_min - used) // 1024 * 1024
        self.kb = rank // 64  # 64-wide K blocks (one TMA box / smem stage each)
        self.half = rank // 2  # bf16 of a weight row per epilogue thread (two threads a row)
        self.tm_d = 0  # accumulator columns [0, n) (ref: [0, 128))
        self.tm_a = MAX_ROWS  # weight (A) columns [96, 96 + rank / 2)
        self.tmem_cols = 128 if self.w_smem else 256
        assert self.w_smem or self.tm_a + rank // 2 <= self.tmem_cols
        self.ctl_warp = 8
        self.threads = 32 * (10 if self.w_cp else 9)
        self.nh = n // 16  # 8-column TMEM chunks an epilogue warp reads (the two warps of a lane quarter split n)

    @cute.jit
    def __call__(self, m: Int32, low_ptr: cute.Pointer, up_ptr: cute.Pointer, normed_ptr: cute.Pointer,
                 mixed_ptr: cute.Pointer, rstd_ptr: cute.Pointer, dump_ptr: cute.Pointer, stamp_ptr: cute.Pointer,
                 anchor: cute.Tensor, stream: cuda.CUstream):
        n, hc, hid, rank = self.n, self.hc, self.hidden, self.rank
        k_major = utils.LayoutEnum.ROW_MAJOR.mma_major_mode()
        tiled_mma = utils.sm100.make_trivial_tiled_mma(
            BFloat16, k_major, k_major, Float32, tcgen05.CtaGroup.ONE, (128, n)
        )
        mma_tiler = (128, n, 64)
        b_staged = utils.sm100.make_smem_layout_b(tiled_mma, mma_tiler, BFloat16, self.kb)
        b = cute.make_tensor(low_ptr, cute.make_layout((m, rank, 1), stride=(rank, 1, 0)))
        cl = cute.tiled_divide(cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,))
        b_op = utils.sm100.cluster_shape_to_tma_atom_B((1, 1), tiled_mma.thr_id)
        b_one = cute.slice_(b_staged, (None, None, None, 0))
        tma_atom_b, tma_b = cute.nvgpu.make_tiled_tma_atom_B(b_op, b, b_one, mma_tiler, tiled_mma, cl.shape)
        self.tx_bytes = cute.size_in_bytes(BFloat16, b_one)
        # The weight slice of CTA blk as a 128-row tile: row L = jj + 8s + 32q is up row s*H + 32blk + 8q + jj.
        a_staged = utils.sm100.make_smem_layout_a(tiled_mma, mma_tiler, BFloat16,
                                                  self.cp_stages if self.w_cp else self.kb)
        w = cute.make_tensor(up_ptr, cute.make_layout(((8, 4, 4, hid // _BH), rank, 1),
                                                      stride=((rank, hid * rank, 8 * rank, _BH * rank), 1, 0)))
        a_op = utils.sm100.cluster_shape_to_tma_atom_A((1, 1), tiled_mma.thr_id)
        a_one = cute.slice_(a_staged, (None, None, None, 0))
        tma_atom_a, tma_a = cute.nvgpu.make_tiled_tma_atom_A(a_op, w, a_one, mma_tiler, tiled_mma, cl.shape)
        self.w_tx_bytes = cute.size_in_bytes(BFloat16, a_one)
        nrm = cute.make_tensor(normed_ptr, cute.make_layout((m, hc * hid), stride=(hc * hid, 1)))
        mix = cute.make_tensor(mixed_ptr, cute.make_layout((m, hid), stride=(hid, 1)))
        rst = cute.make_tensor(rstd_ptr, cute.make_layout((m, hc), stride=(hc, 1)))
        dmp = cute.make_tensor(dump_ptr, cute.make_layout((m, hc * hid), stride=(hc * hid, 1)))
        stp = cute.make_tensor(stamp_ptr, cute.make_layout((hid // _BH * 16,), stride=(1,)))
        self.kernel(tiled_mma, tma_atom_b, tma_b, b_staged, tma_atom_a, tma_a, a_staged, up_ptr, nrm, mix, rst, dmp,
                    stp, m).launch(
            grid=[hid // _BH, 1, 1], block=[self.threads, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=_PDL
        )

    @cute.jit
    def _w_part(self, tiled_mma, tma_atom_a, mA_mkl, sA, bid):
        """(smem stages, this CTA's K blocks) of the weight TMA."""
        gA = cute.local_tile(mA_mkl, cute.slice_((128, self.n, 64), (None, 0, None)), (None, None, None))
        tCgA = tiled_mma.get_slice(0).partition_A(gA)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a, 0, cute.make_layout(1), cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3)
        )
        return tAsA, tAgA[(None, bid, None, 0)]

    @cute.kernel
    def kernel(self, tiled_mma: cute.TiledMma, tma_atom_b: cute.CopyAtom, mB_nkl: cute.Tensor,
               b_staged: cute.ComposedLayout, tma_atom_a: cute.CopyAtom, mA_mkl: cute.Tensor,
               a_staged: cute.ComposedLayout, up_ptr: cute.Pointer, mN: cute.Tensor, mX: cute.Tensor,
               mR: cute.Tensor, mD: cute.Tensor, mS: cute.Tensor, m: Int32):
        n, hc, hid, rank, half, nh = self.n, self.hc, self.hidden, self.rank, self.half, self.nh
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        lane = tidx % 32
        bid, _, _ = cute.arch.block_idx()
        h0 = bid * _BH

        @cute.struct
        class Storage:
            mbar_low: cute.struct.MemRange[Int64, self.kb]
            mbar_w: cute.struct.MemRange[Int64, self.kb]
            mbar_c: cute.struct.MemRange[Int64, self.kb]
            mbar_a: Int64
            mbar_acc: Int64
            mbar_done: Int64
            tmem_hold: Int32

        smem = utils.SmemAllocator()
        st = smem.allocate(Storage)
        sB = smem.allocate_tensor(element_type=BFloat16, layout=b_staged.outer, byte_alignment=1024,
                                  swizzle=b_staged.inner)
        if cutlass.const_expr(self.pad > 0):
            sPad = smem.allocate_tensor(element_type=Int32, layout=cute.make_layout((self.pad // 4,)), byte_alignment=16)
        if cutlass.const_expr(not self.w_reg):
            sA = smem.allocate_tensor(element_type=BFloat16, layout=a_staged.outer, byte_alignment=1024,
                                      swizzle=a_staged.inner)
        if cutlass.const_expr(self.mode == "ref"):
            # The weight rows in SW128 K-major shared memory (the unswapped MMA's B operand), 128 rows a K block.
            sW = smem.allocate_tensor(element_type=BFloat16, layout=cute.make_layout((self.kb * 128 * 64,)),
                                      byte_alignment=1024)
        mbar_low = st.mbar_low.data_ptr()
        mbar_w = st.mbar_w.data_ptr()
        mbar_c = st.mbar_c.data_ptr()
        mbar_a = st.mbar_a.ptr
        mbar_acc = st.mbar_acc.ptr
        mbar_done = st.mbar_done.ptr

        # Epilogue thread (warp w < 8): TMEM lane quarter q, K half / column half hk; lane l of the quarter is
        # stream s = l / 8, hidden column j = 8q + l % 8 (the weight row it loads and stores).
        q = warp % 4
        hk = warp // 4
        rW = cute.make_rmem_tensor((half,), BFloat16)
        if cutlass.const_expr(self.stamp):
            if tidx == 32 * self.ctl_warp:
                mS[bid * 16 + 0] = _gtime()
                mS[bid * 16 + 8] = Int64(_smid())
                mS[bid * 16 + 9] = Int64(_dsmem())
        if cutlass.const_expr(self.w_reg):
            if warp < 8:
                wrow = (lane // 8) * hid + h0 + 8 * q + lane % 8
                off = cute.assume(wrow * rank + hk * half, divby=8)
                cute.autovec_copy(cute.make_tensor(up_ptr + off, cute.make_layout((half,))), rW)

        if warp == self.ctl_warp:
            if lane == 0:
                for i in cutlass.range_constexpr(self.kb):
                    cute.arch.mbarrier_init(mbar_low + i, 1)
                    if cutlass.const_expr(not self.w_cp):  # "cp": the weight warp owns mbar_w / mbar_c
                        cute.arch.mbarrier_init(mbar_w + i, 1)
                cute.arch.mbarrier_init(mbar_a, 256)
                cute.arch.mbarrier_init(mbar_acc, 1)
                cute.arch.mbarrier_init(mbar_done, 256)
            cute.arch.mbarrier_init_fence()
            if cutlass.const_expr(self.w_smem):
                # The static weight slice, before the grid dependency: one TMA a K block.
                tAsA, tAg = self._w_part(tiled_mma, tma_atom_a, mA_mkl, sA, bid)
                for i in cutlass.range_constexpr(self.kb):
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(mbar_w + i, self.w_tx_bytes)
                    cute.copy(tma_atom_a, tAg[(None, i)], tAsA[(None, i)], tma_bar_ptr=mbar_w + i)
            cute.arch.alloc_tmem(self.tmem_cols, st.tmem_hold.ptr)
            cute.arch.relinquish_tmem_alloc_permit()
        if cutlass.const_expr(self.w_cp):
            if warp == self.w_warp:
                if lane == 0:
                    for i in cutlass.range_constexpr(self.kb):
                        cute.arch.mbarrier_init(mbar_w + i, 1)
                        cute.arch.mbarrier_init(mbar_c + i, 1)
                cute.arch.mbarrier_init_fence()
                tAsA, tAg = self._w_part(tiled_mma, tma_atom_a, mA_mkl, sA, bid)
                for i in cutlass.range_constexpr(self.cp_stages):
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(mbar_w + i, self.w_tx_bytes)
                    cute.copy(tma_atom_a, tAg[(None, i)], tAsA[(None, i)], tma_bar_ptr=mbar_w + i)
        cute.arch.sync_threads()
        tbase = cute.make_tensor(st.tmem_hold.ptr, cute.make_layout((1,)))[0]
        if cutlass.const_expr(self.w_cp):
            if warp == self.w_warp:
                # K block i: wait its TMA, 4 x tcgen05.cp (K16 slices) into weight columns 96 + 32i + 8k, commit; then
                # refill the stage with block i + stages once those copies have read it.
                tAsA, tAg = self._w_part(tiled_mma, tma_atom_a, mA_mkl, sA, bid)
                sa = sA.iterator.toint()
                for i in cutlass.range_constexpr(self.kb):
                    cute.arch.mbarrier_wait(mbar_w + i, 0)
                    with cute.arch.elect_one():
                        for k in cutlass.range_constexpr(4):
                            _cp(tbase + self.tm_a + i * 32 + k * 8, Uint64(_SDESC) | Uint64(
                                ((sa + (i % self.cp_stages) * 128 * 128 + k * 32) >> 4) & 0x3FFF))
                        _commit(mbar_c + i)
                    if cutlass.const_expr(i + self.cp_stages < self.kb):
                        cute.arch.mbarrier_wait(mbar_c + i, 0)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(mbar_w + i + self.cp_stages, self.w_tx_bytes)
                        cute.copy(tma_atom_a, tAg[(None, i + self.cp_stages)], tAsA[(None, i % self.cp_stages)],
                                  tma_bar_ptr=mbar_w + i + self.cp_stages)
        if cutlass.const_expr(self.stamp):
            if tidx == 32 * self.ctl_warp:
                mS[bid * 16 + 1] = _gtime()

        if cutlass.const_expr(self.w_reg):
            if warp < 8:
                if cutlass.const_expr(self.mode == "ref"):
                    # Thread row L = 32q + l at byte (L / 8) * 1024 + (L % 8) * 128 of each 16 KB K block, its 16-byte
                    # chunk c at (c ^ L % 8) * 16: the canonical SW128 layout. Then generic -> async proxy.
                    L = 32 * q + lane
                    for g in cutlass.range_constexpr(half // 8):
                        kg = hk * (half // 8) + g  # global 8-element chunk of the row
                        blk = kg // 8
                        c = kg % 8
                        eoff = blk * (128 * 64) + (L // 8) * 512 + (L % 8) * 64 + ((c ^ (L % 8)) * 8)
                        cute.autovec_copy(
                            cute.make_tensor(rW.iterator + g * 8, cute.make_layout((8,))),
                            cute.make_tensor(sW.iterator + cute.assume(eoff, divby=8), cute.make_layout((8,))),
                        )
                    cute.arch.fence_proxy("async.shared", space="cta")
                else:
                    wv = cute.recast_tensor(rW, Int32)
                    ta = tbase + ((32 * q) << 16) + self.tm_a + hk * (half // 2)
                    for c0 in cutlass.range_constexpr(0, half // 2, 16):
                        _st32(ta + c0, wv, c0, 16)
                    _wait_st()
                    _fence_before()
                cute.arch.mbarrier_arrive(mbar_a)

        if warp == self.ctl_warp:
            gB = cute.local_tile(mB_nkl, cute.slice_((128, n, 64), (0, None, None)), (None, None, None))
            thr_mma = tiled_mma.get_slice(0)
            tCgB = thr_mma.partition_B(gB)
            tBsB, tBgB = cpasync.tma_partition(
                tma_atom_b, 0, cute.make_layout(1), cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3)
            )
            tBg = tBgB[(None, 0, None, 0)]
            cpasync.prefetch_descriptor(tma_atom_b)
            if cutlass.const_expr(self.release_early):
                cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(self.stamp):
                if lane == 0:
                    mS[bid * 16 + 3] = _gtime()
            for i in cutlass.range_constexpr(self.kb):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(mbar_low + i, self.tx_bytes)
                cute.copy(tma_atom_b, tBg[(None, i)], tBsB[(None, i)], tma_bar_ptr=mbar_low + i)
            if cutlass.const_expr(self.w_smem):
                if cutlass.const_expr(self.stamp):
                    cute.arch.mbarrier_wait(mbar_w + self.kb - 1, 0)
            elif cutlass.const_expr(self.w_cp):
                if cutlass.const_expr(self.stamp):
                    cute.arch.mbarrier_wait(mbar_c + self.kb - 1, 0)
            else:
                cute.arch.mbarrier_wait(mbar_a, 0)
                _fence_after()
            if cutlass.const_expr(self.stamp):
                if lane == 0:
                    mS[bid * 16 + 2] = _gtime()
            t0 = cute.arch.clock64()
            if cutlass.const_expr(self.mode != "full"):
                for i in cutlass.range_constexpr(self.kb):
                    cute.arch.mbarrier_wait(mbar_low + i, 0)
                    if cutlass.const_expr(self.w_smem):
                        cute.arch.mbarrier_wait(mbar_w + i, 0)
                    if cutlass.const_expr(self.w_cp):
                        cute.arch.mbarrier_wait(mbar_c + i, 0)
                        _fence_after()
                t0 = cute.arch.clock64()
            sb = sB.iterator.toint()
            for i in cutlass.range_constexpr(self.kb):
                if cutlass.const_expr(self.mode == "full"):
                    if cutlass.const_expr(self.w_smem):
                        cute.arch.mbarrier_wait(mbar_w + i, 0)
                    if cutlass.const_expr(self.w_cp):
                        cute.arch.mbarrier_wait(mbar_c + i, 0)
                        _fence_after()
                    cute.arch.mbarrier_wait(mbar_low + i, 0)
                with cute.arch.elect_one():
                    for k in cutlass.range_constexpr(4):
                        bdesc = Uint64(_SDESC) | Uint64(((sb + i * n * 128 + k * 32) >> 4) & 0x3FFF)
                        if cutlass.const_expr(self.mode == "ref"):
                            wdesc = Uint64(_SDESC) | Uint64(
                                ((sW.iterator.toint() + i * 128 * 128 + k * 32) >> 4) & 0x3FFF)
                            _mma(tbase + self.tm_d, bdesc, wdesc, _idesc(self.ref_m, 128), i > 0 or k > 0, False)
                        elif cutlass.const_expr(self.w_smem):
                            adesc = Uint64(_SDESC) | Uint64(((sA.iterator.toint() + i * 128 * 128 + k * 32) >> 4) & 0x3FFF)
                            _mma(tbase + self.tm_d, adesc, bdesc, _idesc(128, n), i > 0 or k > 0, False)
                        else:
                            _mma(tbase + self.tm_d, tbase + self.tm_a + i * 32 + k * 8, bdesc, _idesc(128, n),
                                 i > 0 or k > 0, True)
            if cutlass.const_expr(self.stamp):
                if lane == 0:
                    mS[bid * 16 + 4] = _gtime()
            with cute.arch.elect_one():
                _commit(mbar_acc)
            if cutlass.const_expr(self.stamp):
                cute.arch.mbarrier_wait(mbar_acc, 0)
                if lane == 0:
                    mS[bid * 16 + 5] = _gtime()
            if cutlass.const_expr(self.mode != "full"):
                cute.arch.mbarrier_wait(mbar_acc, 0)
                t1 = cute.arch.clock64()
                if lane == 0:
                    mS[bid] = t1 - t0
            cute.arch.mbarrier_wait(mbar_done, 0)
            cute.arch.dealloc_tmem(cute.arch.retrieve_tmem_ptr(Float32, 16, st.tmem_hold.ptr), self.tmem_cols)

        if warp < 8:
            j = 8 * q + lane // 4
            a2 = 2 * (lane % 4)
            col = h0 + j
            if cutlass.const_expr(self.mode == "full"):
                # The rows this thread forms: 8c + a2 + p for its 8-column chunks c (warp half hk) and p in {0, 1}.
                rX = cute.make_rmem_tensor((4, nh, 2), BFloat16)
                rR = cute.make_rmem_tensor((4, nh, 2), Float32)
                rX.fill(0.0)
                rR.fill(0.0)
                if cutlass.const_expr(self.release_early):
                    cute.arch.griddepcontrol_launch_dependents()
                cute.arch.griddepcontrol_wait()
                for c in cutlass.range_constexpr(nh):
                    for p in cutlass.range_constexpr(2):
                        r = (hk * nh + c) * 8 + a2 + p
                        if r < m:
                            for s in cutlass.range_constexpr(4):
                                rX[s, c, p] = mN[r, s * hid + col]
                                if cutlass.const_expr(self.ss):
                                    rR[s, c, p] = mR[r, s]
                cute.arch.mbarrier_wait(mbar_acc, 0)
                _fence_after()
                if cutlass.const_expr(self.stamp):
                    if tidx == 0:
                        mS[bid * 16 + 6] = _gtime()
                inv_hc = Float32(1.0 / hc)
                vl = []
                if cutlass.const_expr(_LDALL):
                    # every chunk's TMEM loads first, one wait
                    for c in cutlass.range_constexpr(nh):
                        tc = tbase + self.tm_d + (hk * nh + c) * 8
                        vl.append((_ld(tc + ((32 * q) << 16), "16x256b", 4), _ld(tc + ((32 * q + 16) << 16), "16x256b", 4)))
                    _wait_ld()
                for c in cutlass.range_constexpr(nh):
                    if cutlass.const_expr(_LDALL):
                        v01, v23 = vl[c]
                    else:
                        tc = tbase + self.tm_d + (hk * nh + c) * 8
                        v01 = _ld(tc + ((32 * q) << 16), "16x256b", 4)  # (s0, p0), (s0, p1), (s1, p0), (s1, p1)
                        v23 = _ld(tc + ((32 * q + 16) << 16), "16x256b", 4)  # streams 2 and 3
                        _wait_ld()
                    for p in cutlass.range_constexpr(2):
                        acc = (v01[p], v01[2 + p], v23[p], v23[2 + p])
                        tot = Float32(0.0)
                        for s in cutlass.range_constexpr(4):
                            gate = _sigmoid(acc[s])
                            xn = rX[s, c, p].to(Float32)
                            if cutlass.const_expr(self.ss):
                                xn = xn * rR[s, c, p]
                            if cutlass.const_expr(s == 0):
                                tot = gate * xn
                            else:
                                tot = tot + gate * xn
                        r = (hk * nh + c) * 8 + a2 + p
                        if r < m:
                            mX[r, col] = (tot * inv_hc).to(BFloat16)
                if cutlass.const_expr(self.stamp):
                    if tidx == 0:
                        mS[bid * 16 + 7] = _gtime()
            else:
                cute.arch.mbarrier_wait(mbar_acc, 0)
                _fence_after()
                if hk == 0:
                    # Thread lane L = 32q + l reads its TMEM lane, 16 columns a load.
                    if cutlass.const_expr(self.mode == "dump"):
                        sj = (lane // 8) * hid + h0 + 8 * q + lane % 8
                        for c0 in cutlass.range_constexpr(0, n, 16):
                            v = _ld(tbase + ((32 * q) << 16) + self.tm_d + c0, "32x32b", 16)
                            _wait_ld()
                            vs = [v[i] for i in range(16)]  # extract outside the row guard's region
                            for i in cutlass.range_constexpr(16):
                                if c0 + i < m:
                                    mD[c0 + i, sj] = vs[i]
                    else:
                        # D is [ref_m rows, 128 weight rows]: weight row L' = 32q' + l' is stream l' / 8, column
                        # 8q' + l' % 8. At M = 64 row r sits in lane 32 (r / 16) + r % 16; at 128, lane r.
                        for c0 in cutlass.range_constexpr(0, 128, 16):
                            v = _ld(tbase + ((32 * q) << 16) + self.tm_d + c0, "32x32b", 16)
                            _wait_ld()
                            vs = [v[i] for i in range(16)]
                            r = 32 * q + lane
                            if cutlass.const_expr(self.ref_m == 64):
                                r = 16 * q + lane + 16 * (lane // 16) * 64  # lanes 16..31: no row (>= m)
                            if r < m:
                                for i in cutlass.range_constexpr(16):
                                    wl = c0 + i
                                    mD[r, ((wl % 32) // 8) * hid + h0 + 8 * (wl // 32) + wl % 8] = vs[i]
            _fence_before()
            cute.arch.mbarrier_arrive(mbar_done)


_COMPILED: dict = {}


def _launcher(n, hc, hidden, rank, ss, release_early, mode="full", ref_m=64, stamp=False, w_path="reg", cp_stages=3,
              smem_min=0):
    key = (n, hc, hidden, rank, bool(ss), bool(release_early), mode, ref_m, bool(stamp), _LDALL, w_path, cp_stages,
           smem_min)
    fn = _COMPILED.get(key)
    if fn is None:
        kern = HcUpGateSwapKernel(n, hc, hidden, rank, ss=ss, release_early=release_early, mode=mode, ref_m=ref_m,
                                  stamp=stamp, w_path=w_path, cp_stages=cp_stages, smem_min=smem_min)
        g = cute.AddressSpace.gmem
        fake = 1 << 20
        ptrs = [make_ptr(BFloat16, fake, g, assumed_align=16) for _ in range(4)]
        ptrs += [make_ptr(Float32, fake, g, assumed_align=16), make_ptr(Float32, fake, g, assumed_align=16),
                 make_ptr(Int64, fake, g, assumed_align=16)]
        # `anchor` (unused, one int64 on the device): the TVM-FFI entry takes the caller's stream from a tensor argument.
        anchor = cute.runtime.make_fake_compact_tensor(Int64, (1,), assumed_align=8)
        fn = cute.compile(kern, n, *ptrs, anchor, stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                          options="--opt-level 2 --enable-tvm-ffi")
        _COMPILED[key] = fn
    return fn


_ANCHOR: dict = {}


def _anchor(device) -> torch.Tensor:
    t = _ANCHOR.get(device)
    if t is None:
        t = _ANCHOR[device] = torch.zeros(1, dtype=torch.int64, device=device)
    return t


def n_for(rows: int) -> int:
    return -(-rows // 16) * 16


def hc_up_gate_swap(low: torch.Tensor, up: torch.Tensor, normed: torch.Tensor, hc_count: int,
                    release_early: bool = False, rstd: torch.Tensor | None = None,
                    stamp: torch.Tensor | None = None, w_path: str | None = None) -> torch.Tensor:
    """`hc_up_gate_mean(low, up.t(), normed, hc_count, 32, ...)`'s result at 1..96 rows; `up` the contiguous
    [C*H, R] up weight. `rstd` (fp32 [>= rows, C], contiguous): the deferred-rstd form."""
    rows, rank = low.shape
    hidden = normed.shape[1] // hc_count
    # As hc_up_gate_mean at tm 64: whole 64-row tiles, the first `rows` returned.
    mixed = torch.empty((-(-rows // 64) * 64, hidden), dtype=normed.dtype, device=normed.device)[:rows]
    if rows > 0:
        rp = mixed.data_ptr() if rstd is None else rstd.data_ptr()
        # `stamp` (HC5 bench): int64 [H / 32 * 16] globaltimer stamps of each CTA's phases
        if w_path is None:
            w_path = "smem" if rows <= WSMEM_ROWS else "cp" if rows <= WCP_ROWS else "reg"
        _launcher(n_for(rows), hc_count, hidden, rank, rstd is not None, release_early, stamp=stamp is not None,
                  w_path=w_path, cp_stages=CP_STAGES, smem_min=0 if w_path == "reg" else SMEM_MIN)(
            rows, low.data_ptr(), up.data_ptr(), normed.data_ptr(), mixed.data_ptr(), rp, rp,
            mixed.data_ptr() if stamp is None else stamp.data_ptr(),
            _anchor(low.device))
    return mixed


def probe(low: torch.Tensor, up: torch.Tensor, hc_count: int, hidden: int, mode: str, ref_m: int = 64,
          w_path: str = "reg"):
    """HC5 probe: (fp32 logits [rows, C*H], MMA clocks [H / 32]) of the swapped ("dump") or unswapped ("ref") MMA."""
    rows, rank = low.shape
    d = torch.zeros((rows, hc_count * hidden), dtype=torch.float32, device=low.device)
    stamps = torch.zeros((hidden // _BH,), dtype=torch.int64, device=low.device)
    n = ref_m if mode == "ref" else n_for(rows)
    _launcher(n, hc_count, hidden, rank, False, False, mode, ref_m, w_path=w_path, cp_stages=CP_STAGES)(
        rows, low.data_ptr(), up.data_ptr(), low.data_ptr(), low.data_ptr(), d.data_ptr(), d.data_ptr(),
        stamps.data_ptr(), _anchor(low.device))
    return d, stamps
