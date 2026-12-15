"""K44 GDN prefill core for one sequence: the K25 P2b state chain (CuTe DSL, tcgen05) fed by a concurrent prep producer.

One CTA per v head walks the sequence's 64-token chunks.  Per chunk it needs K, Q (TMA, B operands, token halves),
V (TMA), the chunk's gate prefix sums (recomputed here with FlashInfer's warp scan) and the state-independent A_inv /
Qk (raw SMEM images exported by gdn_k44_prep.GatedDeltaNetK44Prep, fetched with a bulk copy once the record's flag is
up).  The arithmetic is FlashInfer v0.7.2's non-CP kernel's (same MMA shapes per output element, same bf16 rounding
points): K25 P2b's two conversion warpgroups + sub-chunk pipelining + an output warpgroup.  Inputs are views of the
sequence only, so TMA zero-fills / clips at its end as FlashInfer's per-sequence descriptors do.

Warps: 0-3 / 4-7 chain conversions (d_k half / token half wg), 8-11 output (QS scale, O -> SMEM -> row bulk
stores), 12 MMA issuer, 13 loader (flag wait, K / Q TMA, V rows + A_inv / Qk images by 1D bulk copy, gate scan).
V and O move as 256-byte token rows (1D bulk copies, plain [t][dv] SMEM): the 2D epilogue-layout TMA for them
faulted (illegal instruction) on this stack.  Ring of NS stages; FULL[s] (TMA tx + gate
arrival), EMPTY[s] (MMA commit after QKV + 8 chain warps + 4 output warps).
"""
import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cutlass_dsl import Int32, T, dsl_user_op
from cutlass.utils import TensorMapManager, TensorMapUpdateMode

IO = cutlass.BFloat16
ACC = cutlass.Float32
HV = 48
REC_BYTES = 16384 + 128
FLAG_OFF = 16384
# Flag-wait bound (polls of one record, each an L2 round trip of >= ~0.25 us: >= ~4 s against a prep that finishes in
# well under 1 ms); past it the chain traps, so a prep that never raises a flag fails loudly instead of hanging.
SPIN_LIMIT = 1 << 24

# mbarrier ids
B_KS0, B_KS1, B_NV0, B_NV1, B_KV, B_QS, B_QKV = 0, 1, 2, 3, 4, 5, 6  # MMA commits
B_S0, B_S1, B_SC, B_D0, B_D1, B_F0, B_F1 = 7, 8, 9, 10, 11, 12, 13  # chain arrivals (128)
B_QSS, B_ODR = 14, 15  # output-warp arrivals (128)
B_FULL = 16  # + stage

# TMEM columns (32-bit)
T_STATE, T_SINP, T_KS, T_NV, T_D, T_NVB, T_DVB, T_QS = 0, 128, 192, 256, 320, 352, 384, 416


@dsl_user_op
def _ld_acquire(addr, *, loc=None, ip=None):
    return Int32(llvm.inline_asm(
        T.i32(), [addr.ir_value(loc=loc, ip=ip)],
        "ld.acquire.gpu.global.b32 $0, [$1];", "=r,l,~{memory}", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT))


@dsl_user_op
def _flag_take(addr, *, loc=None, ip=None):
    # consume the record: reset its flag for the next call, then order the async-proxy reads after the acquire
    llvm.inline_asm(None, [addr.ir_value(loc=loc, ip=ip)],
                    "{ .reg .b32 z; mov.b32 z, 0; st.relaxed.gpu.global.b32 [$0], z; fence.proxy.async.global; }", "l,~{memory}",
                    has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _bulk_g2s(dst_smem, src, nbytes, mbar_smem, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(dst_smem).ir_value(loc=loc, ip=ip), src.ir_value(loc=loc, ip=ip), Int32(nbytes).ir_value(loc=loc, ip=ip),
         Int32(mbar_smem).ir_value(loc=loc, ip=ip)],
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
        "r,l,r,r,~{memory}", has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _trap(*, loc=None, ip=None):
    llvm.inline_asm(None, [], "trap;", "", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _globaltimer(*, loc=None, ip=None):
    return cutlass.Int64(llvm.inline_asm(T.i64(), [], "mov.u64 $0, %globaltimer;", "=l", has_side_effects=True,
                                         is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


@dsl_user_op
def _prefetch_l2(addr, *, loc=None, ip=None):
    llvm.inline_asm(None, [addr.ir_value(loc=loc, ip=ip)], "prefetch.global.L2 [$0];", "l",
                    has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _cp_async16(dst_smem, src, src_size, *, loc=None, ip=None):
    llvm.inline_asm(
        None, [Int32(dst_smem).ir_value(loc=loc, ip=ip), src.ir_value(loc=loc, ip=ip),
               Int32(src_size).ir_value(loc=loc, ip=ip)],
        "cp.async.cg.shared.global [$0], [$1], 16, $2;", "r,l,r,~{memory}",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _cp_async_mbar_arrive(mbar_smem, *, loc=None, ip=None):
    llvm.inline_asm(
        None, [Int32(mbar_smem).ir_value(loc=loc, ip=ip)],
        "cp.async.mbarrier.arrive.shared::cta.b64 [$0];", "r,~{memory}",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _bulk_s2g(dst, src_smem, nbytes, *, loc=None, ip=None):
    llvm.inline_asm(
        None, [dst.ir_value(loc=loc, ip=ip), Int32(src_smem).ir_value(loc=loc, ip=ip),
               Int32(nbytes).ir_value(loc=loc, ip=ip)],
        "cp.async.bulk.global.shared::cta.bulk_group [$0], [$1], $2;", "l,r,r,~{memory}",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _bulk_commit(*, loc=None, ip=None):
    llvm.inline_asm(None, [], "cp.async.bulk.commit_group;", "~{memory}", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _bulk_wait_read0(*, loc=None, ip=None):
    llvm.inline_asm(None, [], "cp.async.bulk.wait_group.read 0;", "~{memory}", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _bulk_wait0(*, loc=None, ip=None):
    llvm.inline_asm(None, [], "cp.async.bulk.wait_group 0;", "~{memory}", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


class K44Chain:
    # barrier ids: main ring FULL/EMPTY (K, Q, A_inv, gates), V ring, Qk ring
    def FULL(self, s):
        return B_FULL + s

    def EMPTY(self, s):
        return B_FULL + self.ns + s

    def VFULL(self, v):
        return B_FULL + 2 * self.ns + v

    def VEMPTY(self, v):
        return B_FULL + 2 * self.ns + self.nv + v

    def QKF(self, q):
        return B_FULL + 2 * self.ns + 2 * self.nv + q

    def QKE(self, q):
        return B_FULL + 2 * self.ns + 2 * self.nv + self.nq + q

    def __init__(self, ns: int = 3, o_stages: int = 1, use_pdl: bool = False, dbg_skip: int = 0, nv: int = 3,
                 nq: int = 3, trigger: bool = False):
        # use_pdl: launched as the prep's PDL dependent (no griddepcontrol.wait: it syncs on the prep's flags; its
        # other inputs predate the prep's normal launch).  trigger: launch_dependents at CTA start (short call next).
        self.trigger = trigger
        self.o_tma = not (dbg_skip & 8192)  # O: TMEM 16x256b -> stmatrix.trans -> SMEM -> TMA store (FlashInfer's)
        self.nv = nv  # V ring depth (own warp, released after the D step)
        self.cl = int(__import__("os").environ.get("K44_CL", "2" if dbg_skip & 4096 else "1"))  # chain CTAs per cluster
        self.param_desc = not (dbg_skip & 2048)  # K / Q TMA from the kernel-param descriptors (2048: GMEM copies)
        self.pf = 0  # L2 prefetch distance in chunks for K / Q / V (0: off; measured slower)
        self.nq = nq  # Qk ring depth (released after QKV, one chunk later than the main ring)
        self.dbg_skip = dbg_skip  # debug: 1 no K/Q TMA, 2 no V TMA, 4 no A/Qk bulk copies, 8 no O store
        self.ns = ns
        self.o_stages = o_stages
        self.use_pdl = use_pdl
        self.cg1_warps = (0, 1, 2, 3, 4, 5, 6, 7)
        self.cgo_warps = (8, 9, 10, 11)
        self.mma_warp = 12
        self.load_warp = 13
        self.v_warp = 14
        self.num_warps = 16  # 4 full warpgroups (warp 15 idles) so setmaxnreg can rebalance registers
        # per-thread registers by warpgroup: chain WG0 / WG1, output WG, light WG (MMA, loader, V, idle); the SM107
        # budget is 504 per thread slot across the 4 groups (FlashInfer's note: above 504 the CTA hangs)
        self.regs_cg1 = 152
        self.regs_cgo = 144
        self.regs_light = 56
        self.threads = 32 * self.num_warps
        self.tmem_cols = 512
        self.nbar = B_FULL + 2 * ns + 2 * nv + 2 * nq
        self.alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=self.threads)
        self.dealloc_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=self.threads)
        self.o_barrier = pipeline.NamedBarrier(barrier_id=3, num_threads=128)
        self.tx_main = (0 if dbg_skip & 1 else 4 * 8192) + (0 if dbg_skip & 4 else 8192)  # K, Q halves + A_inv
        self.tx_qk = 0 if dbg_skip & 4 else 8192

    def _op(self, n, b_major):
        return tcgen05.MmaF16BF16Op(IO, ACC, (128, n, 16), tcgen05.CtaGroup.ONE, tcgen05.OperandSource.TMEM,
                                    OperandMajorMode.K, b_major)

    @cute.jit
    def __call__(self, mK: cute.Tensor, mQ: cute.Tensor, mV: cute.Tensor, mAlpha: cute.Tensor, mRec: cute.Tensor,
                 mS0: cute.Tensor, mSout: cute.Tensor, mCk: cute.Tensor, mO: cute.Tensor, mWs: cute.Tensor,
                 n_chunks: cutlass.Int32, seq_len: cutlass.Int32, ck_chunk: cutlass.Int32, scale: cutlass.Float32,
                 stream: cuda.CUstream):
        NS = self.ns
        mma_n32 = cute.make_tiled_mma(self._op(32, OperandMajorMode.K))
        mma_n64 = cute.make_tiled_mma(self._op(64, OperandMajorMode.K))
        mma_kv = cute.make_tiled_mma(self._op(128, OperandMajorMode.MN))
        mma_n64.set(tcgen05.Field.ACCUMULATE, True)  # QKV always accumulates onto the scaled QS
        l_k = sm100_utils.make_smem_layout_b(mma_n32, (128, 32, 128), IO, NS)  # K / Q token half (N=32, K=d_k)
        l_kt = sm100_utils.make_smem_layout_b(mma_kv, (128, 128, 32), IO, NS)  # same bytes, (N=d_k, K=32) MN-major
        l_ai = sm100_utils.make_smem_layout_b(mma_n32, (128, 32, 64), IO, 2 * NS)  # A_inv rows of a half (2s + h)
        l_qk = sm100_utils.make_smem_layout_b(mma_n64, (128, 64, 64), IO, self.nq)  # Qk: FlashInfer's sQk image
        l_o = sm100_utils.make_smem_layout_epi(IO, utils.LayoutEnum.COL_MAJOR, (128, 64), 1)  # FlashInfer's sO
        ov_ = cute.make_tensor(mO.iterator, cute.make_layout((128, mO.shape[0], HV),
                                                             stride=(1, mO.stride[0], mO.stride[1])))
        atom_o, tma_o = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), ov_,
                                                    cute.select(l_o, mode=[0, 1]), (128, 64))

        # global views: K / Q as B operands (tokens, d_k, (3, 16) heads -> qk head = v head // 3)
        kv_ = cute.make_tensor(mK.iterator, cute.make_layout((mK.shape[0], 128, (3, 16)),
                                                             stride=(mK.stride[0], 1, (0, mK.stride[1]))))
        qv_ = cute.make_tensor(mQ.iterator, cute.make_layout((mQ.shape[0], 128, (3, 16)),
                                                             stride=(mQ.stride[0], 1, (0, mQ.stride[1]))))
        cl = cute.tiled_divide(cute.make_layout((1, 1, 1)), (mma_n32.thr_id.shape,))
        tma_load = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        atom_k, tma_k = cute.nvgpu.make_tiled_tma_atom_B(tma_load, kv_, cute.select(l_k, mode=[0, 1, 2]),
                                                          (128, 32, 128), mma_n32, cl.shape)
        atom_q, tma_q = cute.nvgpu.make_tiled_tma_atom_B(tma_load, qv_, cute.select(l_k, mode=[0, 1, 2]),
                                                          (128, 32, 128), mma_n32, cl.shape)

        @cute.struct
        class Storage:
            mbar: cute.struct.MemRange[cutlass.Int64, self.nbar]
            tmem_holding: cutlass.Int32
            sK0: cute.struct.Align[cute.struct.MemRange[IO, cute.cosize(l_k)], 1024]
            sK1: cute.struct.Align[cute.struct.MemRange[IO, cute.cosize(l_k)], 1024]
            sQ0: cute.struct.Align[cute.struct.MemRange[IO, cute.cosize(l_k)], 1024]
            sQ1: cute.struct.Align[cute.struct.MemRange[IO, cute.cosize(l_k)], 1024]
            sA: cute.struct.Align[cute.struct.MemRange[IO, cute.cosize(l_ai)], 1024]
            sQk: cute.struct.Align[cute.struct.MemRange[IO, cute.cosize(l_qk)], 1024]
            sV: cute.struct.Align[cute.struct.MemRange[IO, 64 * 128 * self.nv], 128]  # [v][t][dv]
            sO: cute.struct.Align[cute.struct.MemRange[IO, cute.cosize(l_o)], 1024]
            sGate: cute.struct.MemRange[ACC, 192 * NS]  # per stage: [0:64] cumprod, [64:128] cumsumlog, [128:192] decay

        self.storage = Storage
        self.kernel(mma_n32, mma_n64, mma_kv, l_k, l_kt, l_ai, l_qk, l_o, atom_k, tma_k, atom_q, tma_q, atom_o, tma_o,
                    mV, mO, mAlpha, mRec, mS0, mSout, mCk, mWs, kv_, qv_, n_chunks, seq_len, ck_chunk,
                    scale).launch(grid=(HV, 1, 1), block=(self.threads, 1, 1), smem=Storage.size_in_bytes(),
                                  cluster=(self.cl, 1, 1), stream=stream, min_blocks_per_mp=1, use_pdl=self.use_pdl)

    # ---------------------------------------------------------------- TMEM views (K25)
    @cute.jit
    def _acc(self, mma, tmem_ptr, off, n):
        shape = mma.partition_shape_C((128, n))
        fake = mma.make_fragment_C(cute.append(shape, 1))
        return cute.make_tensor(tmem_ptr + off, fake.layout)

    @cute.jit
    def _opa(self, mma, tmem_ptr, off, k):
        shape = mma.partition_shape_A((128, k))
        fake = mma.make_fragment_A(cute.append(shape, 1))
        return cute.make_tensor(cute.recast_ptr(tmem_ptr + off, dtype=IO), fake.layout)

    @cute.jit
    def _ld32(self, t, tidx, n):
        mn = utils.gemm.sm100.transform_partitioned_tensor_layout(t)
        atom = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), ACC)
        tiled = tcgen05.make_tmem_copy(atom, t[(None, None), 0, 0, 0])
        thr = tiled.get_slice(tidx)
        src = thr.partition_S(mn)[None, None, None, 0]
        crd = thr.partition_D(cute.make_identity_tensor((128, n)))
        return tiled, src, crd

    @cute.jit
    def _st32(self, t, tidx, n):
        mn = utils.gemm.sm100.transform_partitioned_tensor_layout(t)
        atom = cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(32)), ACC)
        tiled = tcgen05.make_tmem_copy(atom, t[(None, None), 0, 0, 0])
        thr = tiled.get_slice(tidx)
        return tiled, thr.partition_D(mn)[None, None, None, 0]

    @cute.jit
    def _st16(self, t, tidx, k):
        mn = utils.gemm.sm100.transform_partitioned_tensor_layout(t)
        atom = cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(16)), IO)
        tiled = tcgen05.make_tmem_copy(atom, mn[None, None, 0])
        thr = tiled.get_slice(tidx)
        dst = thr.partition_D(mn)
        crd = thr.partition_S(cute.make_identity_tensor((128, k)))
        return tiled, dst, crd

    @cute.jit
    def _wait(self, bar, phase):
        cute.arch.mbarrier_wait(bar, phase)

    # ---------------------------------------------------------------- kernel
    @cute.kernel
    def kernel(self, mma_n32: cute.TiledMma, mma_n64: cute.TiledMma, mma_kv: cute.TiledMma,
               l_k: cute.ComposedLayout, l_kt: cute.ComposedLayout, l_ai: cute.ComposedLayout,
               l_qk: cute.ComposedLayout, l_o: cute.ComposedLayout,
               atom_k: cute.CopyAtom, tma_k: cute.Tensor, atom_q: cute.CopyAtom, tma_q: cute.Tensor,
               atom_o: cute.CopyAtom, tma_o: cute.Tensor,
               mV: cute.Tensor, mO: cute.Tensor,
               mAlpha: cute.Tensor, mRec: cute.Tensor, gS0: cute.Tensor, gSout: cute.Tensor, gCk: cute.Tensor,
               mWs: cute.Tensor, gKv: cute.Tensor, gQv: cute.Tensor,
               n_chunks: cutlass.Int32, seq_len: cutlass.Int32, ck_chunk: cutlass.Int32, scale: cutlass.Float32):
        NS = self.ns
        tidx, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if cutlass.const_expr(self.trigger):
            cute.arch.griddepcontrol_launch_dependents()
        head, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        st = smem.allocate(self.storage)
        mbar = st.mbar.data_ptr()
        sK = (st.sK0.get_tensor(l_k.outer, swizzle=l_k.inner), st.sK1.get_tensor(l_k.outer, swizzle=l_k.inner))
        sKt = (st.sK0.get_tensor(l_kt.outer, swizzle=l_kt.inner), st.sK1.get_tensor(l_kt.outer, swizzle=l_kt.inner))
        sQ = (st.sQ0.get_tensor(l_k.outer, swizzle=l_k.inner), st.sQ1.get_tensor(l_k.outer, swizzle=l_k.inner))
        sA = st.sA.get_tensor(l_ai.outer, swizzle=l_ai.inner)
        sQk = st.sQk.get_tensor(l_qk.outer, swizzle=l_qk.inner)
        sV = st.sV.get_tensor(cute.make_layout((64, 128, self.nv), stride=(128, 1, 64 * 128)))
        sO = st.sO.get_tensor(l_o.outer, swizzle=l_o.inner)
        sGate = st.sGate.get_tensor(cute.make_layout((192, NS)))
        tmm = TensorMapManager(TensorMapUpdateMode.GMEM, 128)
        ws = cute.make_tensor(mWs.iterator, cute.make_layout((HV, 4, 128), stride=(512, 128, 1)))
        tm = tuple(tmm.get_tensormap_ptr(ws[(head, i, None)].iterator) for i in range(2))

        if warp == 0:
            with cute.arch.elect_one():
                for b in cutlass.range_constexpr(self.nbar):
                    cnt = 1
                    if cutlass.const_expr(b >= B_S0 and b < B_FULL):
                        cnt = 128
                    if cutlass.const_expr(b == B_SC):
                        cnt = 256
                    if cutlass.const_expr(b >= self.FULL(0) and b < self.EMPTY(0)):
                        cnt = 2
                    if cutlass.const_expr(b >= self.EMPTY(0) and b < self.VFULL(0)):
                        cnt = 13
                    if cutlass.const_expr(b >= self.VEMPTY(0) and b < self.QKF(0)):
                        cnt = 8
                    cute.arch.mbarrier_init(mbar + b, cnt)
        if warp == self.load_warp and not cutlass.const_expr(self.param_desc):
            tmm.init_tensormap_from_atom(atom_k, tm[0], self.load_warp)
            tmm.init_tensormap_from_atom(atom_q, tm[1], self.load_warp)
            tmm.fence_tensormap_initialization()
            tmm.update_tensormap((gKv, gQv), (atom_k, atom_q), (tm[0], tm[1]), self.load_warp, (None, None))
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        tmem = cutlass.utils.TmemAllocator(st.tmem_holding.ptr, barrier_for_retrieve=self.alloc_barrier,
                                           allocator_warp_id=0, num_allocated_columns=self.tmem_cols)
        if warp == 0:
            tmem.allocate(self.tmem_cols)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(ACC)

        if warp < 8:
            cute.arch.setmaxregister_increase(self.regs_cg1)
            if warp < 4:
                self.cg1s(tidx % 128, 0, tmem_ptr, mbar, mma_n32, mma_n64, mma_kv, sV, sGate, gS0, gSout, gCk, head,
                          n_chunks, ck_chunk)
            else:
                self.cg1s(tidx % 128, 1, tmem_ptr, mbar, mma_n32, mma_n64, mma_kv, sV, sGate, gS0, gSout, gCk, head,
                          n_chunks, ck_chunk)
        elif warp < 12:
            cute.arch.setmaxregister_increase(self.regs_cgo)
            self.cgo(tidx % 128, warp, tmem_ptr, mbar, mma_n64, sGate, mO, head, n_chunks, seq_len, scale, sO, l_o,
                     atom_o, tma_o)
        elif warp == self.mma_warp:
            cute.arch.setmaxregister_decrease(self.regs_light)
            self.mma(tidx, tmem_ptr, mbar, mma_n32, mma_n64, mma_kv, sK, sKt, sQ, sA, sQk, n_chunks)
        elif warp == self.load_warp:
            cute.arch.setmaxregister_decrease(self.regs_light)
            self.loader(tidx % 32, mbar, mma_n32, sK, sQ, sA, sQk, sGate, atom_k, tma_k, atom_q, tma_q, mAlpha,
                        mRec, head, n_chunks, seq_len, tmm, tm, gKv, gQv)
        elif warp == self.v_warp:
            cute.arch.setmaxregister_decrease(self.regs_light)
            self.vload(tidx % 32, mbar, sV, mV, head, n_chunks, seq_len)
        else:
            cute.arch.setmaxregister_decrease(self.regs_light)
            self.gates(tidx % 32, mbar, sGate, mAlpha, head, n_chunks, seq_len)

        cute.arch.fence_view_async_tmem_load()
        self.dealloc_barrier.arrive_and_wait()
        if warp == 0:
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)
        if cutlass.const_expr(self.use_pdl):
            # complete only after the prep (PDL primary) has: whatever follows sees normal stream order
            cute.arch.griddepcontrol_wait()

    # ---------------------------------------------------------------- loader (warp 13): flags, K / Q, A_inv, Qk, gates
    @cute.jit
    def loader(self, lane, mbar, mma_n32, sK, sQ, sA, sQk, sGate, atom_k, tma_k, atom_q, tma_q, mAlpha, mRec, head,
               n_chunks, seq_len, tmm, tm, gKv, gQv):
        NS = self.ns
        NQ = self.nq
        cta_layout = cute.make_layout(1)
        thr = mma_n32.get_slice(0)
        if cutlass.const_expr(self.param_desc):
            cpasync.prefetch_descriptor(atom_k)
            cpasync.prefetch_descriptor(atom_q)
        else:
            for i in cutlass.range_constexpr(2):
                tmm.fence_tensormap_update(tm[i])
        base = mRec.iterator.toint()
        f = _ld_acquire(base + cutlass.Int64(head) * REC_BYTES + FLAG_OFF)  # chunk 0's flag, prefetched
        for c in cutlass.range(n_chunks, unroll=1):
            s = c % NS
            qs = c % NQ
            rec = base + cutlass.Int64(c * HV + head) * REC_BYTES
            # every lane polls (a loop inside an elected region makes ptxas issue TMA in collective mode)
            if cutlass.const_expr(not (self.dbg_skip & 512)):  # 512: no flag wait (interference probe)
                spins = cutlass.Int32(0)
                while f == 0:
                    f = _ld_acquire(rec + FLAG_OFF)
                    spins = spins + 1
                    if spins > SPIN_LIMIT:
                        _trap()
            if c >= NS:
                self._wait(mbar + self.EMPTY(s), ((c // NS) - 1) & 1)
            if c >= NQ:
                self._wait(mbar + self.QKE(qs), ((c // NQ) - 1) & 1)
            full = mbar + self.FULL(s)
            qkf = mbar + self.QKF(qs)
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                if cutlass.const_expr(not (self.dbg_skip & 512)):
                    _flag_take(rec + FLAG_OFF)
                cute.arch.mbarrier_arrive_and_expect_tx(full, self.tx_main)
                cute.arch.mbarrier_arrive_and_expect_tx(qkf, self.tx_qk)
                if cutlass.const_expr(not (self.dbg_skip & 4)):
                    _bulk_g2s(sA.iterator.toint() + s * 8192, rec, 8192, full.toint())
                    _bulk_g2s(sQk.iterator.toint() + qs * 8192, rec + 8192, 8192, qkf.toint())
            cute.arch.sync_warp()
            if cutlass.const_expr(not (self.dbg_skip & 1)):
                for h in cutlass.range_constexpr(2):
                    for which in cutlass.range_constexpr(2):
                        atom = atom_k if which == 0 else atom_q
                        tt = tma_k if which == 0 else tma_q
                        dst = sK[h] if which == 0 else sQ[h]
                        mX = cute.domain_offset((c * 64 + 32 * h, cutlass.Int32(0)), tt[None, None, head])
                        gX = cute.flat_divide(mX, (32, 128))
                        tCgX = thr.partition_B(gX)
                        tXs, tXg = cpasync.tma_partition(atom, 0, cta_layout, cute.group_modes(dst, 0, 3),
                                                         cute.group_modes(tCgX, 0, 3))
                        if cutlass.const_expr(self.param_desc):
                            cute.copy(atom, tXg[(None, 0, 0)], tXs[(None, s)], tma_bar_ptr=full)
                        else:
                            cute.copy(atom, tXg[(None, 0, 0)], tXs[(None, s)], tma_bar_ptr=full,
                                      tma_desc_ptr=tmm.get_tensormap_ptr(tm[which], cute.AddressSpace.generic))
            # L2 prefetch of K / Q rows pf chunks ahead (each lane: 4 token rows of 256 B per operand)
            cp_ = c + self.pf
            if cutlass.const_expr(self.pf > 0) and cp_ < n_chunks:
                for m in cutlass.range_constexpr(2):
                    t = cp_ * 64 + lane + 32 * m
                    if t < seq_len:
                        for which in cutlass.range_constexpr(2):
                            src_t = gKv if which == 0 else gQv
                            row = src_t.iterator.toint() + (cutlass.Int64(t) * src_t.stride[0] + (head // 3) * 128) * 2
                            _prefetch_l2(row)
                            _prefetch_l2(row + 128)
            # next chunk's flag: issue the load now, use it next iteration
            f = cutlass.Int32(1)
            if c + 1 < n_chunks:
                f = _ld_acquire(rec + cutlass.Int64(HV) * REC_BYTES + FLAG_OFF)
    # ---------------------------------------------------------------- gates (warp 15)
    @cute.jit
    def gates(self, lane, mbar, sGate, mAlpha, head, n_chunks, seq_len):
        """FlashInfer's load_gate_beta_warp scan (lanes own t and t + 32) per chunk: cumprod, cumsumlog, decay into the
        main ring's gate slot (second FULL arrival); alpha one chunk ahead."""
        NS = self.ns
        a = cute.make_rmem_tensor((2,), ACC)
        g = cute.make_rmem_tensor((2,), ACC)
        for j in cutlass.range_constexpr(2):
            t = lane + 32 * j
            a[j] = cutlass.Float32(1.0)
            if t < seq_len:
                a[j] = mAlpha[t, head]
        for c in cutlass.range(n_chunks, unroll=1):
            s = c % NS
            full = mbar + self.FULL(s)
            for j in cutlass.range_constexpr(2):
                g[j] = a[j]
            for j in cutlass.range_constexpr(2):
                t = (c + 1) * 64 + lane + 32 * j
                a[j] = cutlass.Float32(1.0)
                if t < seq_len:
                    a[j] = mAlpha[t, head]
            for j in cutlass.range_constexpr(2):
                g[j] = cute.math.log2(g[j] + 1e-10, fastmath=True)
            for off in [1, 2, 4, 8, 16]:
                for j in cutlass.range_constexpr(2):
                    n = cute.arch.shuffle_sync_up(g[j], off, mask=0xFFFFFFFF, mask_and_clamp=0)
                    if lane >= off:
                        g[j] = g[j] + n
            last0 = cute.arch.shuffle_sync(g[0], 31, mask=0xFFFFFFFF, mask_and_clamp=31)
            g[1] = g[1] + last0
            last = cute.arch.shuffle_sync(g[1], 31, mask=0xFFFFFFFF, mask_and_clamp=31)
            dd = cute.arch.add_packed_f32x2((last, last), (-g[0], -g[1]), ftz=False, rnd="rn")
            if c >= NS:
                self._wait(mbar + self.EMPTY(s), ((c // NS) - 1) & 1)
            for j in cutlass.range_constexpr(2):
                sGate[lane + 32 * j, s] = cute.math.exp2(g[j], fastmath=True)
                sGate[64 + lane + 32 * j, s] = g[j]
                sGate[128 + lane + 32 * j, s] = cute.math.exp2(dd[j], fastmath=True)
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(full)


    # ---------------------------------------------------------------- V loader (warp 14): own, deeper ring
    @cute.jit
    def vload(self, lane, mbar, sV, mV, head, n_chunks, seq_len):
        NV = self.nv
        vbase = mV.iterator.toint()
        vstride = mV.stride[0]
        sv0 = sV.iterator.toint()
        for c in cutlass.range(n_chunks, unroll=1):
            v = c % NV
            if c >= NV:
                self._wait(mbar + self.VEMPTY(v), ((c // NV) - 1) & 1)
            nvalid = seq_len - c * 64
            cp_ = c + self.pf
            if cutlass.const_expr(self.pf > 0) and cp_ < n_chunks:
                for m in cutlass.range_constexpr(2):
                    t = cp_ * 64 + lane + 32 * m
                    if t < seq_len:
                        row = vbase + (cutlass.Int64(t) * vstride + head * 128) * 2
                        _prefetch_l2(row)
                        _prefetch_l2(row + 128)
            # V [t][dv] by cp.async (16 B; 16 lanes per token row; zero-filled past the sequence end, as TMA does)
            if cutlass.const_expr(not (self.dbg_skip & 2)):
                t0 = lane // 16
                src0 = vbase + (cutlass.Int64(c * 64 + t0) * vstride + head * 128 + (lane % 16) * 8) * 2
                dst0 = sv0 + (v * 64 * 128 + t0 * 128 + (lane % 16) * 8) * 2
                if nvalid >= 64:
                    for m in cutlass.range_constexpr(32):
                        _cp_async16(dst0 + m * 512, src0 + cutlass.Int64(m * 2) * vstride * 2, 16)
                else:
                    for m in cutlass.range_constexpr(32):
                        src = src0 + cutlass.Int64(m * 2) * vstride * 2
                        ssz = 16
                        if 2 * m + t0 >= nvalid:
                            src = src0
                            ssz = 0
                        _cp_async16(dst0 + m * 512, src, ssz)
                _cp_async_mbar_arrive((mbar + self.VFULL(v)).toint())
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(mbar + self.VFULL(v))

    # ---------------------------------------------------------------- MMA issuer (warp 12)
    @cute.jit
    def mma(self, tidx, tmem_ptr, mbar, mma_n32, mma_n64, mma_kv, sK, sKt, sQ, sA, sQk, n_chunks):
        NS = self.ns
        sinp = self._opa(mma_n32, tmem_ptr, T_SINP, 128)
        dlt = self._opa(mma_n32, tmem_ptr, T_D, 64)
        nvb = self._opa(mma_n64, tmem_ptr, T_NVB, 64)
        dvb = self._opa(mma_kv, tmem_ptr, T_DVB, 64)
        acc_ks = (self._acc(mma_n32, tmem_ptr, T_KS, 32), self._acc(mma_n32, tmem_ptr, T_KS + 32, 32))
        acc_nv = (self._acc(mma_n32, tmem_ptr, T_NV, 32), self._acc(mma_n32, tmem_ptr, T_NV + 32, 32))
        acc_qs = (self._acc(mma_n32, tmem_ptr, T_QS, 32), self._acc(mma_n32, tmem_ptr, T_QS + 32, 32))
        acc_o = self._acc(mma_n64, tmem_ptr, T_QS, 64)
        acc_s = self._acc(mma_kv, tmem_ptr, T_STATE, 128)
        bK = (mma_n32.make_fragment_B(sK[0]), mma_n32.make_fragment_B(sK[1]))
        bQ = (mma_n32.make_fragment_B(sQ[0]), mma_n32.make_fragment_B(sQ[1]))
        bA = mma_n32.make_fragment_B(sA)
        bKt = (mma_kv.make_fragment_B(sKt[0]), mma_kv.make_fragment_B(sKt[1]))
        bQk = mma_n64.make_fragment_B(sQk)

        wfull = cutlass.Int64(0)
        t_all = cute.arch.clock64()
        for c in cutlass.range(n_chunks, unroll=1):
            s = c % NS
            p = c & 1
            q = p ^ 1
            if cutlass.const_expr(self.dbg_skip & 1024):
                tw = cute.arch.clock64()
                self._wait(mbar + self.FULL(s), (c // NS) & 1)
                wfull = wfull + (cute.arch.clock64() - tw)
            else:
                self._wait(mbar + self.FULL(s), (c // NS) & 1)
            # KS halves: kphases 0-3 on S d_k half 0, 4-7 on half 1
            self._wait(mbar + B_S0, p)
            for h in cutlass.range_constexpr(2):
                for k in cutlass.range_constexpr(4):
                    mma_n32.set(tcgen05.Field.ACCUMULATE, k != 0)
                    cute.gemm(mma_n32, acc_ks[h][None, 0, 0, 0], sinp[None, 0, k, 0], bK[h][None, 0, k, s],
                              acc_ks[h][None, 0, 0, 0])
            self._wait(mbar + B_S1, p)
            for h in cutlass.range_constexpr(2):
                for k in cutlass.range_constexpr(4, 8):
                    mma_n32.set(tcgen05.Field.ACCUMULATE, True)
                    cute.gemm(mma_n32, acc_ks[h][None, 0, 0, 0], sinp[None, 0, k, 0], bK[h][None, 0, k, s],
                              acc_ks[h][None, 0, 0, 0])
                with cute.arch.elect_one():
                    tcgen05.commit(mbar + (B_KS0 + h))
            # QKV of the previous chunk after this chunk's KS: a late output warpgroup no longer stalls the chain
            if c > 0:  # O_{c-1} += NVb_{c-1} Qk_{c-1}^T once the output warps scaled QS_{c-1}; then free its Qk
                qp = (c - 1) % self.nq
                self._wait(mbar + self.QKF(qp), ((c - 1) // self.nq) & 1)
                self._wait(mbar + B_QSS, q)
                for k in cutlass.range_constexpr(4):
                    cute.gemm(mma_n64, acc_o[None, None, None, 0], nvb[None, None, k, 0], bQk[None, None, k, qp],
                              acc_o[None, None, None, 0])
                with cute.arch.elect_one():
                    tcgen05.commit(mbar + B_QKV)
                    tcgen05.commit(mbar + self.QKE(qp))
            # QS token half 0 fills the D gap
            if c > 0:
                self._wait(mbar + B_ODR, q)
            for k in cutlass.range_constexpr(8):
                mma_n32.set(tcgen05.Field.ACCUMULATE, k != 0)
                cute.gemm(mma_n32, acc_qs[0][None, 0, 0, 0], sinp[None, 0, k, 0], bQ[0][None, 0, k, s],
                          acc_qs[0][None, 0, 0, 0])
            # NV: half 0 needs token half 0 of Delta only (A_inv lower-triangular: kphases 2-3 are zero)
            self._wait(mbar + B_D0, p)
            for k in cutlass.range_constexpr(2):
                mma_n32.set(tcgen05.Field.ACCUMULATE, k != 0)
                cute.gemm(mma_n32, acc_nv[0][None, 0, 0, 0], dlt[None, 0, k, 0], bA[None, 0, k, 2 * s],
                          acc_nv[0][None, 0, 0, 0])
            with cute.arch.elect_one():
                tcgen05.commit(mbar + B_NV0)
            for k in cutlass.range_constexpr(2):
                mma_n32.set(tcgen05.Field.ACCUMULATE, k != 0)
                cute.gemm(mma_n32, acc_nv[1][None, 0, 0, 0], dlt[None, 0, k, 0], bA[None, 0, k, 2 * s + 1],
                          acc_nv[1][None, 0, 0, 0])
            self._wait(mbar + B_D1, p)
            for k in cutlass.range_constexpr(2, 4):
                mma_n32.set(tcgen05.Field.ACCUMULATE, True)
                cute.gemm(mma_n32, acc_nv[1][None, 0, 0, 0], dlt[None, 0, k, 0], bA[None, 0, k, 2 * s + 1],
                          acc_nv[1][None, 0, 0, 0])
            with cute.arch.elect_one():
                tcgen05.commit(mbar + B_NV1)
            # QS token half 1 fills the F gap
            for k in cutlass.range_constexpr(8):
                mma_n32.set(tcgen05.Field.ACCUMULATE, k != 0)
                cute.gemm(mma_n32, acc_qs[1][None, 0, 0, 0], sinp[None, 0, k, 0], bQ[1][None, 0, k, s],
                          acc_qs[1][None, 0, 0, 0])
            with cute.arch.elect_one():
                tcgen05.commit(mbar + B_QS)
            # KV: S += DV^T K, kphases 0-1 after F0, 2-3 after F1 (accumulates on the rescaled state)
            self._wait(mbar + B_SC, p)
            self._wait(mbar + B_F0, p)
            for k in cutlass.range_constexpr(2):
                mma_kv.set(tcgen05.Field.ACCUMULATE, True)
                cute.gemm(mma_kv, acc_s[None, 0, 0, 0], dvb[None, 0, k, 0], bKt[0][None, 0, k, s],
                          acc_s[None, 0, 0, 0])
            self._wait(mbar + B_F1, p)
            for k in cutlass.range_constexpr(2):
                mma_kv.set(tcgen05.Field.ACCUMULATE, True)
                cute.gemm(mma_kv, acc_s[None, 0, 0, 0], dvb[None, 0, k + 2, 0], bKt[1][None, 0, k, s],
                          acc_s[None, 0, 0, 0])
            with cute.arch.elect_one():
                tcgen05.commit(mbar + B_KV)
                tcgen05.commit(mbar + self.EMPTY(s))  # K, Q, A_inv of this chunk are no longer read
            if cutlass.const_expr(self.dbg_skip & 1024):
                hb2, _, _ = cute.arch.block_idx()
                if tidx % 32 == 0:
                    if hb2 == 0:
                        if c % 25 == 0:
                            cute.printf("K44T c %d ns %lld wf %lld", c, _globaltimer(), wfull)
        if cutlass.const_expr(self.dbg_skip & 1024):
            hb, _, _ = cute.arch.block_idx()
            if tidx % 32 == 0:
                if hb % 16 == 0:
                    cute.printf("K44MMA head %d total %lld waitfull %lld", hb, cute.arch.clock64() - t_all, wfull)
        # last chunk's QKV
        sl = (n_chunks - 1) % self.nq
        self._wait(mbar + self.QKF(sl), ((n_chunks - 1) // self.nq) & 1)
        self._wait(mbar + B_QSS, (n_chunks - 1) & 1)
        for k in cutlass.range_constexpr(4):
            cute.gemm(mma_n64, acc_o[None, None, None, 0], nvb[None, None, k, 0], bQk[None, None, k, sl],
                      acc_o[None, None, None, 0])
        with cute.arch.elect_one():
            tcgen05.commit(mbar + B_QKV)

    # ---------------------------------------------------------------- chain conversions (warps 0-7)
    @cute.jit
    def _rescale(self, rS, rS2, st_s, dst_s, gamma_end, wg: cutlass.Constexpr, mbar):
        for j in cutlass.range_constexpr(2):
            n = 2 * wg + j
            for k in cutlass.range_constexpr(32):
                rS[k] = rS2[j, k] * gamma_end
            cute.copy(st_s, rS, dst_s[None, 0, n])
        cute.arch.fence_view_async_tmem_store()
        cute.arch.mbarrier_arrive(mbar + B_SC)

    @cute.jit
    def cg1s(self, tidx, wg: cutlass.Constexpr, tmem_ptr, mbar, mma_n32, mma_n64, mma_kv, sV, sGate, gS0, gSout, gCk,
             head, n_chunks, ck_chunk):
        NS = self.ns
        acc_s = self._acc(mma_kv, tmem_ptr, T_STATE, 128)
        ld_s, src_s, crd_s = self._ld32(acc_s, tidx, 128)
        st_s, dst_s = self._st32(acc_s, tidx, 128)
        rS = cute.make_rmem_tensor_like(crd_s[None, 0, 0], ACC)  # one 32-column rep
        sinp = self._opa(mma_n32, tmem_ptr, T_SINP, 128)
        st_b, dst_b, crd_b = self._st16(sinp, tidx, 128)
        rSb = cute.make_rmem_tensor_like(crd_b[None, 0, 0], IO)
        acc_ks = (self._acc(mma_n32, tmem_ptr, T_KS, 32), self._acc(mma_n32, tmem_ptr, T_KS + 32, 32))
        acc_nv = (self._acc(mma_n32, tmem_ptr, T_NV, 32), self._acc(mma_n32, tmem_ptr, T_NV + 32, 32))
        ld_h, src_ks0, crd_h = self._ld32(acc_ks[0], tidx, 32)
        _, src_ks1, _ = self._ld32(acc_ks[1], tidx, 32)
        _, src_nv0, _ = self._ld32(acc_nv[0], tidx, 32)
        _, src_nv1, _ = self._ld32(acc_nv[1], tidx, 32)
        dlt = self._opa(mma_n32, tmem_ptr, T_D, 64)
        nvb = self._opa(mma_n64, tmem_ptr, T_NVB, 64)
        dvb = self._opa(mma_kv, tmem_ptr, T_DVB, 64)
        st_h, dst_d, crd_d = self._st16(dlt, tidx, 64)
        _, dst_nvb, _ = self._st16(nvb, tidx, 64)
        _, dst_dvb, _ = self._st16(dvb, tidx, 64)
        rH = cute.make_rmem_tensor_like(crd_h[None, 0, 0], ACC)
        rV = cute.make_rmem_tensor((32,), IO)
        rT = cute.make_rmem_tensor((32,), ACC)
        rHb = cute.make_rmem_tensor_like(crd_d[None, 0, 0], IO)
        rC = cute.make_rmem_tensor((32,), cutlass.Float16)
        row = crd_s[0][0]
        src_ks = src_ks1 if wg == 1 else src_ks0
        src_nv = src_nv1 if wg == 1 else src_nv0

        wv = cutlass.Int64(0)
        if cutlass.const_expr(self.dbg_skip & 1024):
            clk0 = cute.arch.clock64()
            gt0 = _globaltimer()
        # initial state (this warpgroup's d_k half): fp16 global -> fp32 TMEM
        for j in cutlass.range_constexpr(2):
            n = 2 * wg + j
            for k in cutlass.range_constexpr(32):
                rS[k] = gS0[head, row, 32 * n + k].to(ACC)
            cute.copy(st_s, rS, dst_s[None, 0, n])
        cute.arch.fence_view_async_tmem_store()

        for c in cutlass.range(n_chunks, unroll=1):
            s = c % NS
            p = c & 1
            q = p ^ 1
            if c > 0:
                self._wait(mbar + B_KV, q)
            self._wait(mbar + self.FULL(s), (c // NS) & 1)
            gamma_end = sGate[63, s]
            # A: publish bf16(S) for d_k half wg (and the checkpoint row: fp16 of the state after c chunks)
            rS2 = cute.make_rmem_tensor((2, 32), ACC)
            for j in cutlass.range_constexpr(2):
                n = 2 * wg + j
                cute.copy(ld_s, src_s[None, 0, n], rS)
                rSb.store(rS.load().to(IO))
                cute.copy(st_b, rSb, dst_b[None, 0, n, 0])
                for k in cutlass.range_constexpr(32):
                    rS2[j, k] = rS[k]
                if c == ck_chunk:
                    rC.store(rS.load().to(cutlass.Float16))
                    for k in cutlass.range_constexpr(32):
                        gCk[head, row, 32 * n + k] = rC[k]
            cute.arch.fence_view_async_tmem_store()
            cute.arch.mbarrier_arrive(mbar + (B_S0 + wg))
            self._rescale(rS, rS2, st_s, dst_s, gamma_end, wg, mbar)
            # D: Delta = V - bf16(KS * cumprod[t]) for token half wg
            vs = c % self.nv
            if cutlass.const_expr(self.dbg_skip & 1024):
                tw = cute.arch.clock64()
                self._wait(mbar + self.VFULL(vs), (c // self.nv) & 1)
                wv = wv + (cute.arch.clock64() - tw)
            else:
                self._wait(mbar + self.VFULL(vs), (c // self.nv) & 1)
            cute.autovec_copy(cute.local_tile(sGate[None, s], (32,), (wg,)), rT)
            for k in cutlass.range_constexpr(32):
                rV[k] = sV[32 * wg + k, row, vs]
            if tidx % 32 == 0:
                cute.arch.mbarrier_arrive(mbar + self.VEMPTY(vs))
            self._wait(mbar + (B_KS0 + wg), p)
            cute.copy(ld_h, src_ks[None, 0, 0], rH)
            for k in cutlass.range_constexpr(32):
                rH[k] = rH[k] * rT[k]
            for k in cutlass.range_constexpr(32):
                rHb[k] = rV[k] - rH[k].to(IO)
            cute.copy(st_h, rHb, dst_d[None, 0, wg, 0])
            cute.arch.fence_view_async_tmem_store()
            cute.arch.mbarrier_arrive(mbar + (B_D0 + wg))
            # F: NVb = bf16(NV), DV = bf16(NV * decay[t]) for token half wg
            cute.autovec_copy(cute.local_tile(sGate[None, s], (32,), (4 + wg,)), rT)
            self._wait(mbar + (B_NV0 + wg), p)
            cute.copy(ld_h, src_nv[None, 0, 0], rH)
            rHb.store(rH.load().to(IO))
            cute.copy(st_h, rHb, dst_nvb[None, 0, wg, 0])
            for k in cutlass.range_constexpr(32):
                rH[k] = rH[k] * rT[k]
            rHb.store(rH.load().to(IO))
            cute.copy(st_h, rHb, dst_dvb[None, 0, wg, 0])
            cute.arch.fence_view_async_tmem_store()
            cute.arch.mbarrier_arrive(mbar + (B_F0 + wg))
            if tidx % 32 == 0:
                cute.arch.mbarrier_arrive(mbar + self.EMPTY(s))
        self._wait(mbar + B_KV, (n_chunks - 1) & 1)
        if cutlass.const_expr(self.dbg_skip & 1024):
            if tidx == 0:
                if head % 16 == 0:
                    if cutlass.const_expr(wg == 0):
                        cute.printf("K44CLK head %d clk %lld ns %lld waitv %lld", head, cute.arch.clock64() - clk0,
                                    _globaltimer() - gt0, wv)
        for j in cutlass.range_constexpr(2):
            n = 2 * wg + j
            cute.copy(ld_s, src_s[None, 0, n], rS)
            for k in cutlass.range_constexpr(32):
                gSout[head, row, 32 * n + k] = rS[k].to(gSout.element_type)

    # ---------------------------------------------------------------- output warps (8-11)
    @cute.jit
    def cgo(self, tidx, warp, tmem_ptr, mbar, mma_n64, sGate, mO, head, n_chunks, seq_len, scale, sO, l_o, atom_o,
            tma_o):
        NS = self.ns
        lead_warp = warp == self.cgo_warps[0]
        if cutlass.const_expr(self.o_tma):
            if lead_warp:
                cpasync.prefetch_descriptor(atom_o)
        # FlashInfer's O drain: 16x256b TMEM load, stmatrix (transposed) into the epilogue SMEM layout, TMA store
        acc_o2 = self._acc(mma_n64, tmem_ptr, T_QS, 64)
        o_mn = utils.gemm.sm100.transform_partitioned_tensor_layout(acc_o2)
        atom_o_t2r = cute.make_copy_atom(tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(8)), ACC)
        tiled_o_t2r = tcgen05.make_tmem_copy(atom_o_t2r, acc_o2[(None, None), 0, 0, 0])
        thr_o_t2r = tiled_o_t2r.get_slice(tidx)
        tTR_tOtO = thr_o_t2r.partition_S(o_mn)
        tTR_tOcO = thr_o_t2r.partition_D(cute.make_identity_tensor((128, 64)))
        atom_o_r2s = cute.make_copy_atom(cute.nvgpu.warp.StMatrix8x8x16bOp(num_matrices=4, transpose=True), IO)
        tiled_o_r2s = cute.make_tiled_copy_D(atom_o_r2s, tiled_o_t2r)
        thr_o_r2s = tiled_o_r2s.get_slice(tidx)
        sO_pisl = cute.make_tensor(cute.recast_ptr(sO.iterator, swizzle_=None),
                                   cute.make_composed_layout(cute.make_swizzle(l_o.inner.num_bits,
                                                                               int(math.log2(IO.width)) - 1,
                                                                               l_o.inner.num_shift), 0, sO.layout))
        tCsO = thr_o_r2s.partition_D(sO_pisl)
        tTR_tOrO = cute.make_rmem_tensor_like(tTR_tOcO, ACC)
        tTR_rO_out = cute.make_rmem_tensor_like(tTR_tOrO, IO)
        tRS_tOrO = tiled_o_r2s.retile(tTR_rO_out)
        cta_layout = cute.make_layout(1)
        acc_o = self._acc(mma_n64, tmem_ptr, T_QS, 64)
        ld_o, src_o, crd_o = self._ld32(acc_o, tidx, 64)
        st_o, dst_o = self._st32(acc_o, tidx, 64)
        rO = cute.make_rmem_tensor_like(crd_o, ACC)
        rCp = cute.make_rmem_tensor((64,), ACC)
        row = crd_o[0][0]
        for c in cutlass.range(n_chunks, unroll=1):
            s = c % NS
            p = c & 1
            self._wait(mbar + self.FULL(s), (c // NS) & 1)
            cute.autovec_copy(cute.local_tile(sGate[None, s], (64,), (0,)), rCp)
            if tidx % 32 == 0:
                cute.arch.mbarrier_arrive(mbar + self.EMPTY(s))
            self._wait(mbar + B_QS, p)
            cute.copy(ld_o, src_o, rO)
            for k in cutlass.range_constexpr(64):  # flat index k = column (token) k
                rO[k] = rO[k] * rCp[k] * scale
            cute.copy(st_o, rO, dst_o)
            cute.arch.fence_view_async_tmem_store()
            cute.arch.mbarrier_arrive(mbar + B_QSS)
            self._wait(mbar + B_QKV, p)
            if cutlass.const_expr(self.o_tma):
                cute.copy(tiled_o_t2r, tTR_tOtO[None, None, None, 0], tTR_tOrO)
                cute.arch.fence_view_async_tmem_load()
                cute.arch.mbarrier_arrive(mbar + B_ODR)
                tTR_rO_out.store(tTR_tOrO.load().to(IO))
                if lead_warp:
                    cute.arch.cp_async_bulk_wait_group(0, read=True)  # previous chunk's store has read sO
                self.o_barrier.arrive_and_wait()
                cute.copy(tiled_o_r2s, tRS_tOrO, tCsO[None, None, None, 0])
                cute.arch.fence_view_async_shared()
                self.o_barrier.arrive_and_wait()
                if lead_warp and not cutlass.const_expr(self.dbg_skip & 8):
                    gO = cute.flat_divide(cute.domain_offset((cutlass.Int32(0), c * 64), tma_o[None, None, head]),
                                          (128, 64))
                    tOs, tOg = cpasync.tma_partition(atom_o, 0, cta_layout, cute.group_modes(sO, 0, 2),
                                                     cute.group_modes(gO, 0, 2))
                    cute.copy(atom_o, tOs[(None, 0)], tOg[(None, 0, 0)])
                    cute.arch.cp_async_bulk_commit_group()
            else:
                cute.copy(ld_o, src_o, rO)
                cute.arch.fence_view_async_tmem_load()
                cute.arch.mbarrier_arrive(mbar + B_ODR)
            # O: direct stores, thread = dv row, one token per instruction (32 rows of a warp = 64 contiguous bytes)
            if cutlass.const_expr(not (self.dbg_skip & 8)) and not cutlass.const_expr(self.o_tma):
                gOc = cute.local_tile(mO[None, head, row], (64,), (c,))
                if c * 64 + 64 <= seq_len:
                    for k in cutlass.range_constexpr(64):
                        gOc[k] = rO[k].to(IO)
                else:
                    for k in cutlass.range_constexpr(64):
                        if c * 64 + k < seq_len:
                            gOc[k] = rO[k].to(IO)
        if cutlass.const_expr(self.o_tma):
            if lead_warp:
                cute.arch.cp_async_bulk_wait_group(0, read=False)
