"""CuTe DSL warp-specialized union attention of the SM90 QSA tile-union prefill.

One CTA per 8-row tile, tiles in decreasing union size, 384 threads, 1 CTA / SM:
  WG0 (producer, setmaxnreg LOAD_REGS): cp.async gathers of the union's K / V token
      rows (both KV heads: 1 KB contiguous per token) into swizzled smem rings of
      K_STAGES / V_STAGES x TN tokens, plus each K stage's membership words; one
      mbarrier pipeline each for Q, K and V.
  WG1 / WG2 (consumers, setmaxnreg MMA_REGS): KV head 0 / 1 of the tile, 64 MMA rows
      (8 rows x 8 q heads). S = Q K^T as wgmma with the low D/2 of Q in registers (RS,
      staged once through the V ring) and the high D/2 in smem (SS); membership mask
      on S, fp32 online softmax with a lazy running max (a row's first key sets the max
      exactly, so 1-key rows are bit-exact), wgmma RS for O += P V, QK(j) overlapped
      with PV(j - 1).
smem: Q high half 32 KB + K 3 x 32 KB + V 3 x 32 KB. Union entries past the list
re-read the last valid block (finite data) with membership 0. Graph-capturable, no
host sync; one compile per mode (packed K / V rows or KV-pool slots).
"""

from __future__ import annotations

import operator
import tempfile

import cutlass
import cutlass.cute as cute
import cutlass.utils.hopper_helpers as sm90_utils_basic
import torch
from cutlass import BFloat16, Float32, Int32, Int64, const_expr, pipeline
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.cute.runtime import from_dlpack
from cutlass.utils import LayoutEnum
from quack import layout_utils, sm90_utils

from sglang.kernels.ops.attention.flash_attn.cute import pipeline as fa_pipeline
from sglang.kernels.ops.attention.flash_attn.cute import utils as fa_utils

HKV = 2
GROUP = 8  # q heads per KV head
D = 256
G = 8  # rows per tile
BLK = 4  # tokens per union block
TN = 32  # union tokens per pipeline stage
K_STAGES = 3
V_STAGES = 3  # V is held a stage longer than K; 2 stages measured 15% slower
THREADS = 384
# Hardware constraint: setmaxnreg moves registers inside the launch allocation, so
# 2 x 128 x MMA_REGS + 128 x LOAD_REGS must equal THREADS x the compiled count (168);
# a larger total makes setmaxnreg.inc wait forever (checked by compile_tile_union_attn).
MMA_REGS = 224
LOAD_REGS = 56
LAUNCH_REGS = (2 * 128 * MMA_REGS + 128 * LOAD_REGS) // THREADS
LAZY_LOG2 = 8.0  # the running max moves only when a row's max grows by > 2^8
BF16_INF_FROM = 3.39617752923046e38  # fp32 0x7F7F8000: rounds to bf16 inf from here on


class TileUnionAttnSm90:
    def __init__(self, slots: bool):
        self.slots = slots
        self.tn, self.k_stages, self.v_stages = TN, K_STAGES, V_STAGES
        self.mma_regs, self.load_regs = MMA_REGS, LOAD_REGS
        self.tm, self.d = G * GROUP, D
        self.bps = TN // BLK  # union blocks per stage
        self.lazy = LAZY_LOG2

    @cute.jit
    def __call__(
        self, mQ, mK, mV, mO, mFlag, mUid, mUmask, mUcnt, mTinfo, mOrder, mCuQ, mCuK, mKvLens, mR2t, mReq,
        r2t_stride: Int64, ucap: Int32, n_tiles: Int32, wide_blocks: Int32, scale_log2: Float32, stream,
    ):  # fmt: skip
        tiled_mma_qk = sm90_utils_basic.make_trivial_tiled_mma(
            BFloat16, BFloat16, warpgroup.OperandMajorMode.K, warpgroup.OperandMajorMode.K, Float32,
            atom_layout_mnk=(1, 1, 1), tiler_mn=(64, self.tn),
        )  # fmt: skip
        tiled_mma_qk_rs = sm90_utils_basic.make_trivial_tiled_mma(
            BFloat16, BFloat16, warpgroup.OperandMajorMode.K, warpgroup.OperandMajorMode.K, Float32,
            atom_layout_mnk=(1, 1, 1), tiler_mn=(64, self.tn), a_source=warpgroup.OperandSource.RMEM,
        )  # fmt: skip
        tiled_mma_pv = sm90_utils_basic.make_trivial_tiled_mma(
            BFloat16, BFloat16, warpgroup.OperandMajorMode.K, warpgroup.OperandMajorMode.MN, Float32,
            atom_layout_mnk=(1, 1, 1), tiler_mn=(64, self.d), a_source=warpgroup.OperandSource.RMEM,
        )  # fmt: skip
        # sQ: (64, D/2, head) per Q half (low half staged in the V ring);
        # sK / sV: (TN, D, stage * 2 + head)
        sQ_layout = sm90_utils.make_smem_layout(
            BFloat16, LayoutEnum.ROW_MAJOR, (self.tm, self.d // 2), HKV
        )
        sK_layout = sm90_utils.make_smem_layout(
            BFloat16, LayoutEnum.ROW_MAJOR, (self.tn, self.d), self.k_stages * HKV
        )
        sV_layout = sm90_utils.make_smem_layout(
            BFloat16, LayoutEnum.ROW_MAJOR, (self.tn, self.d), self.v_stages * HKV
        )

        @cute.struct
        class SharedStorage:
            mbar_q: cute.struct.MemRange[cutlass.Int64, 2]
            mbar_k: cute.struct.MemRange[cutlass.Int64, self.k_stages * 2]
            mbar_v: cute.struct.MemRange[cutlass.Int64, self.v_stages * 2]
            s_mask: cute.struct.Align[
                cute.struct.MemRange[Int32, self.k_stages * self.bps], 16
            ]
            s_q: cute.struct.Align[
                cute.struct.MemRange[BFloat16, cute.cosize(sQ_layout)], 1024
            ]
            s_k: cute.struct.Align[
                cute.struct.MemRange[BFloat16, cute.cosize(sK_layout)], 1024
            ]
            s_v: cute.struct.Align[
                cute.struct.MemRange[BFloat16, cute.cosize(sV_layout)], 1024
            ]

        self.kernel(
            mQ, mK, mV, mO, mFlag, mUid, mUmask, mUcnt, mTinfo, mOrder, mCuQ, mCuK, mKvLens, mR2t, mReq,
            r2t_stride, ucap, n_tiles, wide_blocks, scale_log2, sQ_layout, sK_layout, sV_layout,
            tiled_mma_qk, tiled_mma_qk_rs, tiled_mma_pv, SharedStorage,
        ).launch(
            grid=[n_tiles, 1, 1], block=[THREADS, 1, 1], smem=SharedStorage.size_in_bytes(),
            stream=stream, min_blocks_per_mp=1,
        )  # fmt: skip

    @cute.kernel
    def kernel(
        self, mQ: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mO: cute.Tensor, mFlag: cute.Tensor,
        mUid: cute.Tensor, mUmask: cute.Tensor, mUcnt: cute.Tensor, mTinfo: cute.Tensor, mOrder: cute.Tensor,
        mCuQ: cute.Tensor, mCuK: cute.Tensor, mKvLens: cute.Tensor, mR2t: cute.Tensor,
        mReq: cute.Tensor, r2t_stride: Int64, ucap: Int32, n_tiles: Int32, wide_blocks: Int32,
        scale_log2: Float32, sQ_layout: cute.ComposedLayout, sK_layout: cute.ComposedLayout,
        sV_layout: cute.ComposedLayout, tiled_mma_qk: cute.TiledMma, tiled_mma_qk_rs: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma, SharedStorage: cutlass.Constexpr,
    ):  # fmt: skip
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tile = mOrder[bid]  # widest unions first
        ucnt = mUcnt[tile]
        # A per-row call (sentinel) or a tile without keys (zeroed by the compaction):
        # the whole CTA exits (uniform PTX exit).
        go = Int32(ucnt <= wide_blocks) & Int32(ucnt >= 1)
        llvm.inline_asm(
            None, [go.ir_value()], "{ .reg .pred p; setp.eq.s32 p, $0, 0; @p exit; }", "r",
            has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
        )  # fmt: skip

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        load_grp = pipeline.CooperativeGroup(pipeline.Agent.Thread, 128)
        mma_grp = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, 8
        )  # one elected arrive per consumer warp
        pipe_q = fa_pipeline.PipelineCpAsync.create(
            barrier_storage=storage.mbar_q.data_ptr(), num_stages=1, producer_group=load_grp,
            consumer_group=mma_grp, defer_sync=True, elect_one_release=True, syncwarp_before_release=True,
        )  # fmt: skip
        pipe_k = fa_pipeline.PipelineCpAsync.create(
            barrier_storage=storage.mbar_k.data_ptr(), num_stages=self.k_stages, producer_group=load_grp,
            consumer_group=mma_grp, defer_sync=True, elect_one_release=True, syncwarp_before_release=True,
        )  # fmt: skip
        pipe_v = fa_pipeline.PipelineCpAsync.create(
            barrier_storage=storage.mbar_v.data_ptr(), num_stages=self.v_stages, producer_group=load_grp,
            consumer_group=mma_grp, defer_sync=True, elect_one_release=True, syncwarp_before_release=False,
        )  # fmt: skip
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        sQ = storage.s_q.get_tensor(
            sQ_layout.outer, swizzle=sQ_layout.inner
        )  # high half
        sQlo = storage.s_v.get_tensor(
            sQ_layout.outer, swizzle=sQ_layout.inner
        )  # low half (V ring)
        sK = storage.s_k.get_tensor(sK_layout.outer, swizzle=sK_layout.inner)
        sV = storage.s_v.get_tensor(sV_layout.outer, swizzle=sV_layout.inner)
        sMask = storage.s_mask.get_tensor(cute.make_layout(self.k_stages * self.bps))

        b = mTinfo[2 * tile]
        j0 = mTinfo[2 * tile + 1]
        q0 = Int32(mCuQ[b])
        nrows = cutlass.min(Int32(mCuQ[b + 1]) - q0 - j0, G)
        n_steps = (ucnt + self.bps - 1) // self.bps

        if warp_idx < 4:
            cute.arch.setmaxregister_decrease(self.load_regs)
            self._produce(
                tidx, mQ, mK, mV, mUid, mUmask, mCuK, mKvLens, mR2t, mReq, r2t_stride, ucap, tile, ucnt,
                b, j0, q0, nrows, n_steps, sQ, sQlo, sK, sV, sMask, pipe_q, pipe_k, pipe_v,
            )  # fmt: skip
        else:
            cute.arch.setmaxregister_increase(self.mma_regs)
            self._consume(
                tidx, warp_idx, mO, mFlag, ucnt, j0, q0, nrows, n_steps, scale_log2, sQ, sQlo, sK, sV, sMask,
                pipe_q, pipe_k, pipe_v, tiled_mma_qk, tiled_mma_qk_rs, tiled_mma_pv,
            )  # fmt: skip

    @cute.jit
    def _produce(
        self, tidx, mQ: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mUid: cute.Tensor,
        mUmask: cute.Tensor, mCuK: cute.Tensor, mKvLens: cute.Tensor, mR2t: cute.Tensor,
        mReq: cute.Tensor, r2t_stride: Int64, ucap: Int32, tile: Int32, ucnt: Int32, b: Int32,
        j0: Int32, q0: Int32, nrows: Int32, n_steps: Int32, sQ: cute.Tensor, sQlo: cute.Tensor,
        sK: cute.Tensor, sV: cute.Tensor, sMask: cute.Tensor, pipe_q, pipe_k, pipe_v,
    ):  # fmt: skip
        atom = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
            BFloat16,
            num_bits_per_copy=128,
        )
        tiled_cp = cute.make_tiled_copy_tv(
            atom,
            cute.make_ordered_layout((4, 32), order=(1, 0)),
            cute.make_layout((1, 8)),
        )
        thr_cp = tiled_cp.get_slice(tidx)
        atom_m = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.ALWAYS),
            Int32,
            num_bits_per_copy=32,
        )
        tiled_cpq = cute.make_tiled_copy_tv(
            atom,
            cute.make_ordered_layout((8, 16), order=(1, 0)),
            cute.make_layout((1, 8)),
        )
        thr_cpq = tiled_cpq.get_slice(tidx)
        tQsQ = thr_cpq.partition_D(sQ)
        tQsQlo = thr_cpq.partition_D(sQlo)
        tKsK = thr_cp.partition_D(sK)
        tVsV = thr_cp.partition_D(sV)
        tQcQ = thr_cpq.partition_S(cute.make_identity_tensor((self.tm, self.d // 2)))
        tKcK = thr_cp.partition_S(cute.make_identity_tensor((self.tn, self.d)))
        q_addr = mQ.iterator.toint()
        k_addr = mK.iterator.toint()
        v_addr = mV.iterator.toint()
        kv_last = mKvLens[b] - 1
        kbase = Int64(0)
        r2t_row = Int64(0)
        if const_expr(self.slots):
            r2t_row = Int64(mReq[b]) * r2t_stride
        else:
            kbase = Int64(mCuK[b])
        ub = Int64(tile) * Int64(ucap)

        # Q of both KV heads (rows past the tile's last row re-read its last row; never stored)
        st_q = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
        pipe_q.producer_acquire(st_q)
        for g in cutlass.range_constexpr(HKV):
            for i in cutlass.range_constexpr(cute.size(tQsQ, mode=[1])):
                m = tQcQ[0, i, 0][0]
                col = tQcQ[0, i, 0][1]
                tok = cutlass.min(m // GROUP, nrows - 1)
                row = Int64(q0 + j0 + tok) * (HKV * GROUP) + (g * GROUP + m % GROUP)
                self._cp16(
                    tiled_cpq, q_addr + (row * self.d + col) * 2, tQsQlo[None, i, 0, g]
                )
                self._cp16(
                    tiled_cpq,
                    q_addr + (row * self.d + self.d // 2 + col) * 2,
                    tQsQ[None, i, 0, g],
                )
        pipe_q.producer_commit(st_q)
        st_q.advance()

        st_k = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.k_stages
        )
        st_v = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.v_stages
        )
        rows = cute.make_rmem_tensor((cute.size(tKsK, mode=[1]),), Int64)
        col = tKcK[0, 0, 0][1]
        self._rows(rows, tKcK, mUid, mR2t, Int32(0), ub, ucnt, kv_last, kbase, r2t_row)
        for step in cutlass.range(n_steps, unroll=1):
            blk0 = step * self.bps
            pipe_k.producer_acquire(st_k)
            for i in cutlass.range_constexpr(cute.size(tKsK, mode=[1])):
                for g in cutlass.range_constexpr(HKV):
                    off = (rows[i] * (HKV * self.d) + g * self.d + col) * 2
                    self._cp16(
                        tiled_cp, k_addr + off, tKsK[None, i, 0, st_k.index * HKV + g]
                    )
            if tidx < self.bps:
                mblk = cutlass.min(blk0 + tidx, ucnt - 1)
                src = cute.make_tensor(
                    cute.make_ptr(
                        Int32,
                        mUmask.iterator.toint() + (ub + Int64(mblk)) * 4,
                        cute.AddressSpace.gmem,
                        assumed_align=4,
                    ),
                    cute.make_layout(1),
                )
                dst = cute.make_tensor(
                    sMask.iterator + (st_k.index * self.bps + tidx), cute.make_layout(1)
                )
                cute.copy(atom_m, src, dst)
            pipe_k.producer_commit(st_k)
            st_k.advance()
            if step == 0:
                pipe_q.producer_acquire(
                    st_q
                )  # the V ring holds the low Q half until both WGs have it
            pipe_v.producer_acquire(st_v)
            for i in cutlass.range_constexpr(cute.size(tVsV, mode=[1])):
                for g in cutlass.range_constexpr(HKV):
                    off = (rows[i] * (HKV * self.d) + g * self.d + col) * 2
                    self._cp16(
                        tiled_cp, v_addr + off, tVsV[None, i, 0, st_v.index * HKV + g]
                    )
            pipe_v.producer_commit(st_v)
            st_v.advance()
            # next stage's K / V rows (loads in flight while this producer waits for a slot)
            self._rows(
                rows,
                tKcK,
                mUid,
                mR2t,
                blk0 + self.bps,
                ub,
                ucnt,
                kv_last,
                kbase,
                r2t_row,
            )
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)

    @cute.jit
    def _consume(
        self, tidx, warp_idx, mO: cute.Tensor, mFlag: cute.Tensor, ucnt: Int32, j0: Int32, q0: Int32, nrows: Int32,
        n_steps: Int32, scale_log2: Float32, sQ: cute.Tensor, sQlo: cute.Tensor, sK: cute.Tensor,
        sV: cute.Tensor, sMask: cute.Tensor, pipe_q, pipe_k, pipe_v, tiled_mma_qk: cute.TiledMma,
        tiled_mma_qk_rs: cute.TiledMma, tiled_mma_pv: cute.TiledMma,
    ):  # fmt: skip
        wg = warp_idx // 4 - 1  # KV head of this consumer warpgroup
        ctid = tidx - 128 * (wg + 1)
        thr_qk = tiled_mma_qk.get_slice(ctid)
        thr_pv = tiled_mma_pv.get_slice(ctid)
        tSrQ = thr_qk.make_fragment_A(thr_qk.partition_A(sQ))
        tSrK = thr_qk.make_fragment_B(thr_qk.partition_B(sK))
        tOrVt = thr_pv.make_fragment_B(
            thr_pv.partition_B(layout_utils.transpose_view(sV))
        )
        acc_O = cute.make_rmem_tensor(
            thr_pv.partition_shape_C((self.tm, self.d)), Float32
        )
        tOrP = thr_pv.make_fragment_A(thr_pv.partition_shape_A((self.tm, self.tn)))
        cS = cute.make_identity_tensor((self.tm, self.tn))
        tScS_mn = layout_utils.reshape_acc_to_mn(thr_qk.partition_C(cS))
        t0ScS_mn = layout_utils.reshape_acc_to_mn(
            tiled_mma_qk.get_slice(0).partition_C(cS)
        )
        n_rows = cute.size(tScS_mn, mode=[0])
        row0 = tScS_mn[0, 0][0]
        col0 = tScS_mn[0, 0][1]
        # membership bit of (MMA row m, column c) = (m // 8) * 4 + c % 4 of word c // 4; per
        # thread: word (col0 + t0col) // 4 = 2 * jj + col0 // 4, bit sh + 4 * (t0row // 8) + t0col % 8
        sh = (row0 // GROUP) * BLK + col0 % BLK
        wsel = col0 // BLK
        nw = self.tn // 8
        words = cute.make_rmem_tensor((nw,), Int32)
        row_max = cute.make_rmem_tensor((n_rows,), Float32)
        row_sum = cute.make_rmem_tensor((n_rows,), Float32)
        row_scale = cute.make_rmem_tensor((n_rows,), Float32)
        row_max.fill(-Float32.inf)
        row_sum.fill(0.0)
        tSrQ_g = tSrQ[None, None, None, wg]

        st_q = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
        pipe_q.consumer_wait(st_q)
        thr_rs = tiled_mma_qk_rs.get_slice(ctid)
        tSrQr = thr_rs.make_fragment_A(thr_rs.partition_shape_A((self.tm, self.d // 2)))
        tSsQr = thr_rs.partition_A(sQlo[None, None, wg])
        rQ = cute.make_rmem_tensor_like(tSsQr)
        cute.autovec_copy(tSsQr, rQ)
        tSrQr.store(rQ.load())
        pipe_q.consumer_release(st_q)
        st = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.k_stages
        )
        st_v = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.v_stages
        )

        pipe_k.consumer_wait(st)
        self._load_words(sMask, words, st.index, ucnt, wsel, sh, nw)
        acc_S = cute.make_rmem_tensor(
            thr_qk.partition_shape_C((self.tm, self.tn)), Float32
        )
        self._qk(
            tiled_mma_qk,
            tiled_mma_qk_rs,
            acc_S,
            tSrQr,
            tSrQ_g,
            tSrK[None, None, None, st.index * HKV + wg],
            wg_wait=0,
        )
        pipe_k.consumer_release(st)
        self._softmax(
            acc_S, words, t0ScS_mn, n_rows, row_max, row_sum, row_scale, scale_log2
        )
        fa_utils.cvt_f16(layout_utils.reshape_acc_to_frgA(acc_S), tOrP)
        acc_O.fill(0.0)
        st.advance()
        for step in cutlass.range(1, n_steps, unroll=1):
            pipe_k.consumer_wait(st)
            self._load_words(
                sMask, words, st.index, ucnt - step * self.bps, wsel, sh, nw
            )
            acc_S = cute.make_rmem_tensor(
                thr_qk.partition_shape_C((self.tm, self.tn)), Float32
            )
            self._qk(
                tiled_mma_qk,
                tiled_mma_qk_rs,
                acc_S,
                tSrQr,
                tSrQ_g,
                tSrK[None, None, None, st.index * HKV + wg],
                wg_wait=-1,
            )
            pipe_v.consumer_wait(st_v)
            sm90_utils.gemm(
                tiled_mma_pv,
                acc_O,
                tOrP,
                tOrVt[None, None, None, st_v.index * HKV + wg],
                zero_init=False,
                wg_wait=-1,
            )
            warpgroup.wait_group(1)
            pipe_k.consumer_release(st)
            need = self._softmax(
                acc_S, words, t0ScS_mn, n_rows, row_max, row_sum, row_scale, scale_log2
            )
            warpgroup.wait_group(0)
            pipe_v.consumer_release(st_v)
            fa_utils.cvt_f16(layout_utils.reshape_acc_to_frgA(acc_S), tOrP)
            # lazy rescale: the running max moved in some row of this warp (no wgmma in flight)
            if need:
                acc_O_mn = layout_utils.reshape_acc_to_mn(acc_O)
                for r in cutlass.range_constexpr(n_rows):
                    acc_O_mn[r, None].store(acc_O_mn[r, None].load() * row_scale[r])
            st_v.advance()
            st.advance()
        pipe_v.consumer_wait(st_v)
        sm90_utils.gemm(
            tiled_mma_pv,
            acc_O,
            tOrP,
            tOrVt[None, None, None, st_v.index * HKV + wg],
            zero_init=False,
            wg_wait=0,
        )
        pipe_v.consumer_release(st_v)
        acc_O_mn = layout_utils.reshape_acc_to_mn(acc_O)
        for r in cutlass.range_constexpr(n_rows):
            l = fa_utils.warp_reduce(row_sum[r], operator.add, width=4)
            inv = cute.arch.rcp_approx(cutlass.select_(l > 0.0, l, Float32(1.0)))
            acc_O_mn[r, None].store(acc_O_mn[r, None].load() * inv)
            # flag[row * HKV + wg] of a tile row with a non-finite bf16 output, for the
            # Triton per-row redo; a warp's r-th MMA rows are the 8 heads of one tile row
            bad = Int32(0)
            for c in cutlass.range_constexpr(cute.size(acc_O_mn, mode=[1])):
                x = acc_O_mn[r, c]
                bad = bad | Int32(~((x < BF16_INF_FROM) & (x > -BF16_INF_FROM)))
            row = tScS_mn[r, 0][0] // GROUP
            lead = cute.arch.vote_any_sync(bad != 0) & (cute.arch.lane_idx() == 0)
            if lead & (row < nrows):
                mFlag[(q0 + j0 + row) * HKV + wg] = Int32(1)

        # epilogue: rows of this tile's request only
        rO = cute.make_rmem_tensor_like(acc_O, BFloat16)
        fa_utils.cvt_f16(acc_O, rO)
        o_off = (Int64(q0 + j0) * (HKV * GROUP) + wg * GROUP) * self.d * 2
        gO = cute.make_tensor(
            cute.make_ptr(
                BFloat16,
                mO.iterator.toint() + o_off,
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            cute.make_layout(
                ((GROUP, G), self.d), stride=((self.d, HKV * GROUP * self.d), 1)
            ),
        )
        tOgO = thr_pv.partition_C(gO)
        if nrows == G:
            cute.autovec_copy(rO, tOgO)
        else:
            tOcO = thr_pv.partition_C(cute.make_identity_tensor((self.tm, self.d)))
            for i in cutlass.range_constexpr(cute.size(rO)):
                if tOcO[i][0] < nrows * GROUP:
                    tOgO[i] = rO[i]

    @cute.jit
    def _qk(
        self, mma_ss: cute.TiledMma, mma_rs: cute.TiledMma, acc: cute.Tensor, tQr: cute.Tensor,
        tQs: cute.Tensor, tK: cute.Tensor, wg_wait: cutlass.Constexpr,
    ):  # fmt: skip
        # S = Q K^T: k-blocks of the low D half with Q from registers, the high half from smem
        nlo = cute.size(tQr.shape[2])
        warpgroup.fence()
        a_rs = cute.make_mma_atom(mma_rs.op)
        a_rs.set(warpgroup.Field.ACCUMULATE, False)
        for k in cutlass.range_constexpr(nlo):
            cute.gemm(a_rs, acc, tQr[None, None, k], tK[None, None, k], acc)
            a_rs.set(warpgroup.Field.ACCUMULATE, True)
        a_ss = cute.make_mma_atom(mma_ss.op)
        a_ss.set(warpgroup.Field.ACCUMULATE, True)
        for k in cutlass.range_constexpr(cute.size(tQs.shape[2])):
            cute.gemm(a_ss, acc, tQs[None, None, k], tK[None, None, nlo + k], acc)
        warpgroup.commit_group()
        if const_expr(wg_wait >= 0):
            warpgroup.wait_group(wg_wait)

    @cute.jit
    def _cp16(self, tiled_cp: cute.TiledCopy, addr: Int64, dst: cute.Tensor):
        src = cute.make_tensor(
            cute.make_ptr(BFloat16, addr, cute.AddressSpace.gmem, assumed_align=16),
            dst.layout,
        )
        cute.copy(tiled_cp, src, dst)

    @cute.jit
    def _rows(
        self, rows: cute.Tensor, tKcK: cute.Tensor, mUid: cute.Tensor, mR2t: cute.Tensor, blk0: Int32,
        ub: Int64, ucnt: Int32, kv_last: Int32, kbase: Int64, r2t_row: Int64,
    ):  # fmt: skip
        # K / V row of each token this thread copies in the stage starting at union block
        # blk0 (entries past the union re-read the last block; positions clamp to the request)
        for i in cutlass.range_constexpr(cute.size(rows)):
            r = tKcK[0, i, 0][0]
            blk = cutlass.min(blk0 + r // BLK, ucnt - 1)
            pos = cutlass.min(mUid[ub + Int64(blk)] + r % BLK, kv_last)
            if const_expr(self.slots):
                rows[i] = Int64(mR2t[r2t_row + Int64(pos)])
            else:
                rows[i] = kbase + Int64(pos)

    @cute.jit
    def _load_words(
        self, sMask: cute.Tensor, words: cute.Tensor, stage: Int32, nvalid: Int32, wsel: Int32,
        sh: Int32, nw: cutlass.Constexpr,
    ):  # fmt: skip
        for jj in cutlass.range_constexpr(nw):
            blk = 2 * jj + wsel
            w = sMask[stage * self.bps + blk] >> sh
            words[jj] = cutlass.select_(blk < nvalid, w, Int32(0))

    @cute.jit
    def _softmax(
        self, acc_S: cute.Tensor, words: cute.Tensor, t0ScS_mn: cute.Tensor, n_rows: cutlass.Constexpr,
        row_max: cute.Tensor, row_sum: cute.Tensor, row_scale: cute.Tensor, scale_log2: Float32,
    ):  # fmt: skip
        # Membership mask + online softmax with a lazy running max; returns whether a row
        # of the warp needs its O rescaled. Non-member keys get -inf (p = 0); rows without
        # keys keep max -inf (p = 0, scale 0).
        acc_S_mn = layout_utils.reshape_acc_to_mn(acc_S)
        ncol = cute.size(acc_S_mn, mode=[1])
        need = Int32(0)
        for r in cutlass.range_constexpr(n_rows):
            rb = (t0ScS_mn[r, 0][0] // GROUP) * BLK
            for cc in cutlass.range_constexpr(ncol):
                c0 = t0ScS_mn[0, cc][1]
                bit = (words[c0 // 8] >> (rb + c0 % 8)) & 1
                acc_S_mn[r, cc] = cutlass.select_(
                    bit != 0, acc_S_mn[r, cc], -Float32.inf
                )
            mx = row_max[r]
            for cc in cutlass.range_constexpr(ncol):
                mx = cute.arch.fmax(mx, acc_S_mn[r, cc])
            mx = cute.arch.warp_reduction_max(mx, threads_in_group=4)
            m_old = row_max[r]
            first = (
                m_old == -Float32.inf
            )  # no key yet: O and l are exactly 0, no rescale
            upd = first | ((mx - m_old) * scale_log2 > self.lazy)
            m_new = cutlass.select_(upd, mx, m_old)
            sc = cute.math.exp2((m_old - m_new) * scale_log2, fastmath=True)
            sc = cutlass.select_(upd & ~first, sc, Float32(1.0))
            row_max[r] = m_new
            row_scale[r] = sc
            need = need | Int32(sc != 1.0)
            m_s = (
                cutlass.select_(m_new == -Float32.inf, Float32(0.0), m_new) * scale_log2
            )
            rs = row_sum[r] * sc
            for cc in cutlass.range_constexpr(ncol):
                pv = cute.math.exp2(acc_S_mn[r, cc] * scale_log2 - m_s, fastmath=True)
                acc_S_mn[r, cc] = pv
                rs = rs + pv
            row_sum[r] = rs
        return cute.arch.vote_any_sync(need != 0)


def _num_regs(cubin: bytes) -> list[int]:
    """Registers per thread of every kernel in ``cubin`` (CUDA driver API)."""
    from cuda.bindings import driver as cu

    def ok(res):
        err, *rest = res if isinstance(res, tuple) else (res,)
        if err != cu.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"CUDA driver call failed: {err}")
        return rest[0] if len(rest) == 1 else rest

    module = ok(cu.cuModuleLoadData(cubin))
    try:
        count = ok(cu.cuModuleGetFunctionCount(module))
        funcs = ok(cu.cuModuleEnumerateFunctions(count, module))
        attr = cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS
        return [ok(cu.cuFuncGetAttribute(attr, f)) for f in funcs]
    finally:
        cu.cuModuleUnload(module)


def compile_tile_union_attn(*, slots: bool, device: torch.device):
    """Compiles the kernel for one mode (packed K / V rows, or KV-pool slots).

    Raises when the compiled register count is not LAUNCH_REGS: the setmaxnreg split
    would then wait forever, so the caller must not launch it.
    """

    def ct(t, align):
        return from_dlpack(
            t.detach(), assumed_align=align, enable_tvm_ffi=True
        ).mark_layout_dynamic(leading_dim=t.ndim - 1)

    q = torch.empty((16, HKV * GROUP, D), dtype=torch.bfloat16, device=device)
    kv = torch.empty((64, HKV, D), dtype=torch.bfloat16, device=device)
    i32 = torch.empty((64,), dtype=torch.int32, device=device)
    i64 = torch.empty((8,), dtype=torch.int64, device=device)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    with tempfile.TemporaryDirectory(prefix="qsa_tile_union_") as dump_dir:
        fn = cute.compile(
            TileUnionAttnSm90(slots), ct(q, 16), ct(kv, 16), ct(kv, 16), ct(q, 16), ct(i32, 4), ct(i32, 4),
            ct(i32, 4), ct(i32, 4), ct(i32, 4), ct(i32, 4), ct(i64, 8), ct(i64, 8), ct(i32, 4),
            ct(i32, 4), ct(i64, 8), cutlass.Int64(1), cutlass.Int32(1), cutlass.Int32(1),
            cutlass.Int32(1), cutlass.Float32(1.0), stream,
            options=f"--enable-tvm-ffi --keep-cubin --dump-dir={dump_dir}",
        )  # fmt: skip
    regs = _num_regs(fn.__cubin__)
    if regs != [LAUNCH_REGS]:
        raise RuntimeError(
            f"TileUnionAttnSm90 compiled to {regs} registers per thread, expected "
            f"[{LAUNCH_REGS}] for the setmaxnreg split {MMA_REGS}/{LOAD_REGS}"
        )
    return fn
