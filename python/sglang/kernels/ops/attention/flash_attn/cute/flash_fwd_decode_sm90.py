# SM90 single-token decode for BF16 Q and paged E4M3 KV at head dimension 512.
# With eight query heads per KV head the standard 64-row Q tile is mostly padding.
# Put the eight heads on N instead: S^T = K @ Q^T and O^T = V^T @ P^T use
# m64n8k32 WGMMA. Split Q and scaled P into E4M3 high and E5M2 residual terms
# to retain small differences in Q and low-probability keys. Accumulate PV in
# FP32 across pages.
#
# Warp 0 loads K and warp 1 loads V via TMA. Warpgroup 1 transposes V into
# K-major shared memory for warpgroup 2, which computes both matrix products.
# The LDSM.T / PRMT / STSM transpose permutes channels and keys within each
# 16x16 tile. The P and O stores below apply the corresponding permutations.

import math
from functools import partial
from typing import Callable, Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.hopper_helpers as sm90_utils_basic
from cutlass import Float32, Int32, const_expr, pipeline
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from sglang.kernels.ops.attention.flash_attn.cute.compat import LayoutEnum, SmemAllocator
from quack import copy_utils, layout_utils, sm90_utils
from quack.cute_dsl_utils import ParamsBase

from sglang.kernels.ops.attention.flash_attn.cute import pipeline as pipeline_custom
from sglang.kernels.ops.attention.flash_attn.cute import utils
from sglang.kernels.ops.attention.flash_attn.cute.block_info import BlockInfo
from sglang.kernels.ops.attention.flash_attn.cute.cute_dsl_utils import (
    assume_tensor_aligned,
)
from sglang.kernels.ops.attention.flash_attn.cute.named_barrier import NamedBarrierFwd
from sglang.kernels.ops.attention.flash_attn.cute.pack_gqa import pack_gqa_layout
from sglang.kernels.ops.attention.flash_attn.cute.seqlen_info import SeqlenInfoQK
from sglang.kernels.ops.attention.flash_attn.cute.tile_scheduler import (
    SingleTileScheduler,
    SingleTileVarlenScheduler,
    TileSchedulerArguments,
)
from sglang.kernels.ops.attention.flash_attn.cute.utils import AuxData

FP8 = cutlass.Float8E4M3FN
RES = cutlass.Float8E5M2
LN2 = math.log(2.0)


class FlashAttentionDecodeSm90:
    """FP8-KV head_dim-512 decode with swapped WGMMA operands (see the module comment)."""

    QHEAD_PER_KVHEAD = 8
    HEAD_DIM = 512
    PAGE_SIZE = 64

    def __init__(self, head_dim: int, qhead_per_kvhead: int, is_split_kv: bool = False):
        assert head_dim == self.HEAD_DIM, "the decode kernel is specialized for head_dim 512"
        # The register tiling (two heads per thread column, 8 N columns) is fixed to 8 heads.
        assert qhead_per_kvhead == self.QHEAD_PER_KVHEAD, (
            "the decode kernel needs qhead_per_kvhead == 8"
        )
        self.hdim = head_dim
        self.qh = qhead_per_kvhead
        self.tile_m = 64  # BlockInfo / scheduler row tile: the token's 8 heads fit in one m-block
        self.tile_n = self.PAGE_SIZE  # keys per block = one page
        self.is_split_kv = is_split_kv
        self.num_stages = 2  # K slots, V staging slots and sVt slots each
        self.fp8_p_scale = 256.0  # Largest power of two below E4M3 max (448).
        self.num_threads = 384

    def _get_shared_storage_cls(self):
        def buf(layout, dtype=FP8):
            return cute.struct.Align[cute.struct.MemRange[dtype, cute.cosize(layout)], 1024]

        mbar = cute.struct.MemRange[cutlass.Int64, self.num_stages * 2]

        @cute.struct
        class SharedStorageDecode:
            mbar_K: mbar
            mbar_Vs: mbar
            mbar_Vt: mbar
            sStat: cute.struct.Align[cute.struct.MemRange[Float32, 4 * self.qh], 16]
            sQ: buf(self.sQ_layout)
            sQres: buf(self.sQ_layout, RES)
            sP: buf(self.sP_layout)
            sPres: buf(self.sP_layout, RES)
            sK: buf(self.sK_layout)
            sStage: buf(self.sStage_layout)
            sVt: buf(self.sVt_layout)

        return SharedStorageDecode

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,  # (total_q, h, d) with cu_seqlens_q, or (b, 1, h, d)
        mK: cute.Tensor,  # (num_pages, page_size, h_k, d) fp8
        mV: cute.Tensor,  # (num_pages, page_size, h_k, d) fp8
        mO: cute.Tensor,  # like Q (bf16), or (num_splits, ...) fp32 partials
        mLSE: Optional[cute.Tensor],
        softmax_scale: Float32,
        mCuSeqlensQ: Optional[cute.Tensor] = None,
        mCuSeqlensK: Optional[cute.Tensor] = None,
        mSeqUsedQ: Optional[cute.Tensor] = None,
        mSeqUsedK: Optional[cute.Tensor] = None,
        mPageTable: Optional[cute.Tensor] = None,
        window_size_left: Int32 | int | None = None,
        window_size_right: Int32 | int | None = None,
        learnable_sink: Optional[cute.Tensor] = None,
        descale_tensors=None,
        blocksparse_tensors=None,
        aux_data: AuxData = AuxData(),
        mCuTotalMBlocks: Optional[cute.Tensor] = None,
        mCuTotalSplitsMBlocks: Optional[cute.Tensor] = None,
        tensormap_workspace: Optional[cute.Tensor] = None,
        # Always keep stream as the last parameter (EnvStream: obtained implicitly via TVM FFI).
        stream: cuda.CUstream = None,
    ):
        assert mPageTable is not None, "the decode kernel requires paged KV"
        assert mCuSeqlensK is None, "paged KV has no cu_seqlens_k"
        assert learnable_sink is None and blocksparse_tensors is None
        assert window_size_left is None and window_size_right is None, "no local attention"
        assert mQ.element_type == cutlass.BFloat16
        assert mK.element_type == FP8 and mV.element_type == FP8
        self.q_dtype = mQ.element_type
        self.o_dtype = mO.element_type  # Float32 for split-KV partials
        self.varlen_q = mCuSeqlensQ is not None

        mQ, mK, mV, mO = [assume_tensor_aligned(t) for t in (mQ, mK, mV, mO)]
        Q_layout_transpose = [1, 3, 2, 0] if const_expr(mCuSeqlensQ is None) else [0, 2, 1]
        mQ = layout_utils.select(mQ, Q_layout_transpose)
        num_splits = Int32(1)
        if const_expr(not self.is_split_kv):
            O_layout_transpose = Q_layout_transpose
            LSE_layout_transpose = [2, 1, 0] if const_expr(mCuSeqlensQ is None) else [1, 0]
        else:
            O_layout_transpose = (
                [2, 4, 3, 1, 0] if const_expr(mCuSeqlensQ is None) else [1, 3, 2, 0]
            )
            LSE_layout_transpose = [3, 2, 1, 0] if const_expr(mCuSeqlensQ is None) else [2, 1, 0]
            num_splits = mO.shape[0]
        mO = layout_utils.select(mO, O_layout_transpose)
        # paged K/V: (page, d, h_k, num_pages)
        mK = layout_utils.select(mK, [1, 3, 2, 0])
        mV = layout_utils.select(mV, [1, 3, 2, 0])
        mLSE = (
            layout_utils.select(mLSE, LSE_layout_transpose)
            if const_expr(mLSE is not None)
            else None
        )
        nheads_kv = mK.shape[2]
        mQ = pack_gqa_layout(mQ, self.qh, nheads_kv, head_idx=2)
        mO = pack_gqa_layout(mO, self.qh, nheads_kv, head_idx=2)
        if const_expr(mLSE is not None):
            mLSE = pack_gqa_layout(mLSE, self.qh, nheads_kv, head_idx=1)

        tiled_mma = sm90_utils_basic.make_trivial_tiled_mma(
            FP8,
            FP8,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
            Float32,
            atom_layout_mnk=(1, 1, 1),
            tiler_mn=(64, self.qh),
        )
        S = self.num_stages
        self.sQ_layout = sm90_utils.make_smem_layout(
            FP8, LayoutEnum.ROW_MAJOR, (self.qh, self.hdim), None
        )
        self.sK_layout = sm90_utils.make_smem_layout(
            FP8, LayoutEnum.ROW_MAJOR, (self.tile_n, self.hdim), S
        )
        self.sStage_layout = sm90_utils.make_smem_layout(
            FP8, LayoutEnum.ROW_MAJOR, (self.tile_n, self.hdim), S
        )
        # V^T as (hdim, tile_n), K-major: the PV A operand.
        self.sVt_layout = sm90_utils.make_smem_layout(
            FP8, LayoutEnum.ROW_MAJOR, (self.hdim, self.tile_n), S
        )
        self.sP_layout = sm90_utils.make_smem_layout(
            FP8, LayoutEnum.ROW_MAJOR, (self.qh, self.tile_n), 2
        )
        SharedStorage = self._get_shared_storage_cls()

        gmem_tiled_copy_KV = cpasync.CopyBulkTensorTileG2SOp()
        self.tma_copy_bytes = cute.size_in_bytes(FP8, cute.select(self.sK_layout, mode=[0, 1]))
        tma_atom_K, tma_tensor_K = cpasync.make_tiled_tma_atom(
            gmem_tiled_copy_KV,
            mK,
            cute.select(self.sK_layout, mode=[0, 1]),
            (self.tile_n, self.hdim),
            1,
        )
        tma_atom_V, tma_tensor_V = cpasync.make_tiled_tma_atom(
            gmem_tiled_copy_KV,
            mV,
            cute.select(self.sStage_layout, mode=[0, 1]),
            (self.tile_n, self.hdim),
            1,
        )

        TileScheduler = (
            SingleTileVarlenScheduler if const_expr(self.varlen_q) else SingleTileScheduler
        )
        tile_sched_args = TileSchedulerArguments(
            cute.ceil_div(cute.size(mQ.shape[0]), self.tile_m),
            cute.size(mQ.shape[2]),
            cute.size(mQ.shape[3])
            if const_expr(mCuSeqlensQ is None)
            else cute.size(mCuSeqlensQ.shape[0] - 1),
            num_splits,
            mK.shape[0] * mPageTable.shape[1],
            mQ.shape[1],
            mV.shape[1],
            total_q=cute.size(mQ.shape[0])
            if const_expr(mCuSeqlensQ is not None)
            else cute.size(mQ.shape[0]) * cute.size(mQ.shape[3]),
            tile_shape_mn=(self.tile_m, self.tile_n),
            mCuSeqlensQ=mCuSeqlensQ,
            mSeqUsedQ=mSeqUsedQ,
            qhead_per_kvhead_packgqa=self.qh,
            element_size=1,
            cu_total_m_blocks_ptr=mCuTotalMBlocks,
            cu_total_splits_m_blocks_ptr=mCuTotalSplitsMBlocks,
            is_persistent=False,
            lpt=False,
            is_split_kv=self.is_split_kv,
        )
        tile_sched_params = TileScheduler.to_underlying_arguments(tile_sched_args)
        grid_dim = TileScheduler.get_grid_shape(tile_sched_params)
        softmax_scale_log2, _ = utils.compute_softmax_scale_log2(softmax_scale, None)

        self.kernel(
            mQ,
            tma_tensor_K,
            tma_tensor_V,
            mO,
            mLSE,
            mCuSeqlensQ,
            mSeqUsedQ,
            mSeqUsedK,
            mPageTable,
            tma_atom_K,
            tma_atom_V,
            softmax_scale_log2,
            self.sQ_layout,
            self.sK_layout,
            self.sStage_layout,
            self.sVt_layout,
            self.sP_layout,
            tiled_mma,
            tile_sched_params,
            TileScheduler,
            SharedStorage,
            num_splits,
            descale_tensors,
        ).launch(grid=grid_dim, block=[self.num_threads, 1, 1], stream=stream, min_blocks_per_mp=1)

    @cute.kernel
    def kernel(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mO: cute.Tensor,
        mLSE: Optional[cute.Tensor],
        mCuSeqlensQ: Optional[cute.Tensor],
        mSeqUsedQ: Optional[cute.Tensor],
        mSeqUsedK: Optional[cute.Tensor],
        mPageTable: cute.Tensor,
        tma_atom_K: cute.CopyAtom,
        tma_atom_V: cute.CopyAtom,
        softmax_scale_log2: Float32,
        sQ_layout: cute.ComposedLayout,
        sK_layout: cute.ComposedLayout,
        sStage_layout: cute.ComposedLayout,
        sVt_layout: cute.ComposedLayout,
        sP_layout: cute.ComposedLayout,
        tiled_mma: cute.TiledMma,
        tile_sched_params: ParamsBase,
        TileScheduler: cutlass.Constexpr[Callable],
        SharedStorage: cutlass.Constexpr[Callable],
        num_splits: Int32 = Int32(1),
        descale_tensors=None,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_K)
            cpasync.prefetch_descriptor(tma_atom_V)

        smem = SmemAllocator()
        storage = smem.allocate(SharedStorage)

        ThreadCooperativeGroup = partial(pipeline.CooperativeGroup, pipeline.Agent.Thread)
        tma_warp = ThreadCooperativeGroup(1)
        wg_warps = ThreadCooperativeGroup(4)  # one arrive per warp of a warpgroup
        pipeline_k = pipeline_custom.PipelineTmaAsync.create(
            barrier_storage=storage.mbar_K.data_ptr(),
            num_stages=self.num_stages,
            producer_group=tma_warp,
            consumer_group=wg_warps,
            tx_count=self.tma_copy_bytes,
            defer_sync=True,
        )
        pipeline_vs = pipeline_custom.PipelineTmaAsync.create(
            barrier_storage=storage.mbar_Vs.data_ptr(),
            num_stages=self.num_stages,
            producer_group=tma_warp,
            consumer_group=wg_warps,
            tx_count=self.tma_copy_bytes,
            defer_sync=True,
        )
        pipeline_vt = pipeline_custom.PipelineAsync.create(
            barrier_storage=storage.mbar_Vt.data_ptr(),
            num_stages=self.num_stages,
            producer_group=wg_warps,
            consumer_group=wg_warps,
            elect_one_commit=True,
            elect_one_release=True,
            defer_sync=True,
        )
        pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)

        sQ = storage.sQ.get_tensor(sQ_layout.outer, swizzle=sQ_layout.inner)
        sQres = storage.sQres.get_tensor(sQ_layout.outer, swizzle=sQ_layout.inner)
        sK = storage.sK.get_tensor(sK_layout.outer, swizzle=sK_layout.inner)
        sStage = storage.sStage.get_tensor(sStage_layout.outer, swizzle=sStage_layout.inner)
        sVt = storage.sVt.get_tensor(sVt_layout.outer, swizzle=sVt_layout.inner)
        sP = storage.sP.get_tensor(sP_layout.outer, swizzle=sP_layout.inner)
        sPres = storage.sPres.get_tensor(sP_layout.outer, swizzle=sP_layout.inner)
        sStat = storage.sStat.get_tensor(cute.make_layout((4, self.qh), stride=(self.qh, 1)))

        block_info = BlockInfo(
            self.tile_m,
            self.tile_n,
            True,
            False,
            self.is_split_kv,
            None,
            None,
            qhead_per_kvhead_packgqa=self.qh,
            num_splits=num_splits,
        )
        SeqlenInfoCls = partial(
            SeqlenInfoQK.create,
            seqlen_q_static=mQ.shape[0][1],
            seqlen_k_static=mK.shape[0] * mPageTable.shape[1],
            mCuSeqlensQ=mCuSeqlensQ,
            mCuSeqlensK=None,
            mSeqUsedQ=mSeqUsedQ,
            mSeqUsedK=mSeqUsedK,
        )
        TileSchedulerCls = partial(TileScheduler.create, tile_sched_params)
        pipeline_init_wait(cluster_shape_mn=(1, 1))

        tidx, _, _ = cute.arch.thread_idx()
        if warp_idx < 4:
            self.load(
                mK,
                mV,
                sK,
                sStage,
                tma_atom_K,
                tma_atom_V,
                pipeline_k,
                pipeline_vs,
                mPageTable,
                block_info,
                SeqlenInfoCls,
                TileSchedulerCls,
            )
        elif warp_idx < 8:
            self.transpose_v(
                sStage,
                sVt,
                pipeline_vs,
                pipeline_vt,
                tidx - 128,
                block_info,
                SeqlenInfoCls,
                TileSchedulerCls,
            )
        else:
            self.mma(
                tiled_mma,
                mQ,
                mO,
                mLSE,
                sQ,
                sQres,
                sK,
                sVt,
                sP,
                sPres,
                sStat,
                pipeline_k,
                pipeline_vt,
                tidx - 256,
                softmax_scale_log2,
                block_info,
                SeqlenInfoCls,
                TileSchedulerCls,
                descale_tensors,
            )

    @cute.jit
    def _block_range(self, work_tile, block_info, SeqlenInfoCls):
        """KV block range of a valid work tile (call only under work_tile.is_valid_tile)."""
        m_block, head_idx, batch_idx, split_idx = work_tile.tile_idx
        seqlen = SeqlenInfoCls(batch_idx)
        n_block_min, n_block_max = block_info.get_n_block_min_max(seqlen, m_block, split_idx)
        # A short row can have empty trailing splits. All warp roles need
        # the same nonnegative trip count, including the TMA producers.
        n_block_min = cutlass.min(n_block_min, n_block_max)
        return head_idx, batch_idx, split_idx, seqlen, n_block_min, n_block_max

    @cute.jit
    def load(
        self,
        mK,
        mV,
        sK,
        sStage,
        tma_atom_K,
        tma_atom_V,
        pipeline_k,
        pipeline_vs,
        mPageTable,
        block_info,
        SeqlenInfoCls,
        TileSchedulerCls,
    ):
        """Producer: warp 0 streams K pages, warp 1 streams V pages, from the last block down."""
        warp_idx_in_wg = cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4
        work_tile = TileSchedulerCls().initial_work_tile_info()
        if work_tile.is_valid_tile:
            head_idx, batch_idx, _, _, n_block_min, n_block_max = self._block_range(
                work_tile, block_info, SeqlenInfoCls
            )
            gK = cute.local_tile(
                mK[None, None, head_idx, None], (self.tile_n, self.hdim), (0, 0, None)
            )
            gV = cute.local_tile(
                mV[None, None, head_idx, None], (self.tile_n, self.hdim), (0, 0, None)
            )
            load_K, _, _ = copy_utils.tma_get_copy_fn(tma_atom_K, 0, cute.make_layout(1), gK, sK)
            load_V, _, _ = copy_utils.tma_get_copy_fn(
                tma_atom_V, 0, cute.make_layout(1), gV, sStage
            )
            if warp_idx_in_wg < 2:
                state = pipeline_custom.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.num_stages
                )
                for i in cutlass.range(n_block_max - n_block_min, unroll=1):
                    page = mPageTable[batch_idx, n_block_max - 1 - i]
                    if warp_idx_in_wg == 0:
                        pipeline_k.producer_acquire(state)
                        load_K(
                            src_idx=page,
                            dst_idx=state.index,
                            tma_bar_ptr=pipeline_k.producer_get_barrier(state),
                        )
                    else:
                        pipeline_vs.producer_acquire(state)
                        load_V(
                            src_idx=page,
                            dst_idx=state.index,
                            tma_bar_ptr=pipeline_vs.producer_get_barrier(state),
                        )
                    state.advance()

    def _make_transpose_partitions(self, sStage, sVt, wg_tidx):
        """Trace-time setup (plain Python, called from the jit transpose_v): the copy atoms and the
        [stage][half] source/destination partitions, with static stage and half coordinates."""
        half = self.hdim // 2
        ldsm_copy = cute.make_tiled_copy_tv(
            cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(True, 4), FP8),
            cute.make_layout((32, 4, 1, 1), stride=(4, 1, 0, 0)),
            cute.make_layout((2, 2, 1, 4), stride=(1, 2, 16, 4)),
        )
        stsm_copy = cute.make_tiled_copy_tv(
            cute.make_copy_atom(cute.nvgpu.warp.StMatrix8x8x16bOp(False, 4), FP8),
            cute.make_layout((8, 4, 4, 1), stride=(4, 1, 32, 0)),
            cute.make_layout((1, 4, 2, 2), stride=(0, 1, 4, 8)),
        )
        ldsm_thr = ldsm_copy.get_slice(wg_tidx)
        stsm_thr = stsm_copy.get_slice(wg_tidx)
        tS, tD = [], []
        for s in range(self.num_stages):
            sStageVt = layout_utils.transpose_view(sStage[None, None, s])
            sVt_s = sVt[None, None, s]
            tS_s, tD_s = [], []
            for h in range(2):
                a = ldsm_thr.partition_S(
                    cute.flat_divide(
                        cute.local_tile(sStageVt, (half, self.tile_n), (h, 0)), (64, 8)
                    )
                )
                d = stsm_thr.partition_D(
                    cute.flat_divide(cute.local_tile(sVt_s, (half, self.tile_n), (h, 0)), (8, 16))
                )
                tS_s.append(cute.group_modes(a, 1, cute.rank(a)))
                tD_s.append(cute.group_modes(d, 1, cute.rank(d)))
            tS.append(tS_s)
            tD.append(tD_s)

        return ldsm_copy, stsm_copy, tS, tD

    @cute.jit
    def transpose_v(
        self,
        sStage,
        sVt,
        pipeline_vs,
        pipeline_vt,
        wg_tidx,
        block_info,
        SeqlenInfoCls,
        TileSchedulerCls,
    ):
        """The staging and transposed V buffers advance one slot per page in lockstep."""
        ldsm_copy, stsm_copy, tS, tD = self._make_transpose_partitions(sStage, sVt, wg_tidx)
        work_tile = TileSchedulerCls().initial_work_tile_info()
        if work_tile.is_valid_tile:
            _, _, _, _, n_block_min, n_block_max = self._block_range(
                work_tile, block_info, SeqlenInfoCls
            )
            vs_state = pipeline_custom.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_stages
            )
            vt_state = pipeline_custom.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_stages
            )
            for _ in cutlass.range(n_block_max - n_block_min, unroll=1):
                pipeline_vs.consumer_wait(vs_state)
                pipeline_vt.producer_acquire(vt_state)
                for s in cutlass.range_constexpr(self.num_stages):
                    if vs_state.index == s:
                        for h in cutlass.range_constexpr(2):
                            self._transpose_half(ldsm_copy, stsm_copy, tS[s][h], tD[s][h])
                # STSM writes go to the generic proxy; the WGMMA reads sVt through the async proxy.
                cute.arch.fence_view_async_shared()
                cute.arch.sync_warp()
                pipeline_vs.consumer_release(vs_state)
                pipeline_vt.producer_commit(vt_state)
                vs_state.advance()
                vt_state.advance()

    @cute.jit
    def _transpose_half(self, ldsm_copy, stsm_copy, tStage_V, tsVt):
        for i in cutlass.range_constexpr(cute.size(tStage_V.shape[1])):
            dst = tsVt[None, i]
            # Every lane's STSM address is 16-byte aligned; keep that through slicing.
            dst = cute.make_tensor(dst.iterator.align(16), dst.layout)
            rV = cute.make_rmem_tensor_like(dst)
            cute.copy(ldsm_copy, tStage_V[None, i], rV)
            rV_u32 = cute.recast_tensor(rV, cutlass.Uint32)
            for j in cutlass.range_constexpr(cute.size(rV_u32) // 2):
                upper = rV_u32[2 * j]
                lower = rV_u32[2 * j + 1]
                rV_u32[2 * j] = cute.arch.prmt(upper, lower, cutlass.Uint32(0x6420))
                rV_u32[2 * j + 1] = cute.arch.prmt(upper, lower, cutlass.Uint32(0x7531))
            cute.copy(stsm_copy, rV, dst)

    @cute.jit
    def _load_effective_descales(self, descale_tensors, batch_idx: Int32, kv_head_idx: Int32):
        qk_descale = Float32(1.0)
        v_descale = Float32(1.0)
        if const_expr(descale_tensors is not None):
            if const_expr(descale_tensors.q_descale is not None):
                qk_descale = qk_descale * Float32(descale_tensors.q_descale[batch_idx, kv_head_idx])
            if const_expr(descale_tensors.k_descale is not None):
                qk_descale = qk_descale * Float32(descale_tensors.k_descale[batch_idx, kv_head_idx])
            if const_expr(descale_tensors.v_descale is not None):
                v_descale = Float32(descale_tensors.v_descale[batch_idx, kv_head_idx])
        return qk_descale, v_descale

    @cute.jit
    def _col_reduce_max(self, v: Float32) -> Float32:
        """Max over the 8 lanes that share lane % 4 (the 16 rows a warp holds of one column)."""
        for off in (16, 8, 4):
            v = utils.fmax(v, cute.arch.shuffle_sync_bfly(v, offset=off))
        return v

    @cute.jit
    def _col_reduce_sum(self, v: Float32) -> Float32:
        for off in (16, 8, 4):
            v = v + cute.arch.shuffle_sync_bfly(v, offset=off)
        return v

    @cute.jit
    def _qk(self, mma, mma_res, acc, k, q, q_res):
        # Limit WGMMA truncation to 128 channels at a time. Each m64n8
        # accumulator costs four registers per lane. Fold the four in FP32.
        steps = const_expr(cute.size(q.shape[2]) // 4)
        partials = [cute.make_rmem_tensor_like(acc) for _ in range(4)]
        warpgroup.fence()
        for term in cutlass.range_constexpr(2):
            b = q_res if const_expr(term == 0) else q
            for j in cutlass.range_constexpr(4 * steps):
                atom = cute.make_mma_atom(mma_res.op if const_expr(term == 0) else mma.op)
                atom.set(warpgroup.Field.ACCUMULATE, term != 0 or j % steps != 0)
                dst = partials[j // steps]
                cute.gemm(atom, dst, k[None, None, j], b[None, None, j], dst)
        warpgroup.commit_group()
        warpgroup.wait_group(0)
        acc.store(
            (partials[0].load() + partials[1].load()) + (partials[2].load() + partials[3].load())
        )

    @cute.jit
    def mma(
        self,
        tiled_mma,
        mQ,
        mO,
        mLSE,
        sQ,
        sQres,
        sK,
        sVt,
        sP,
        sPres,
        sStat,
        pipeline_k,
        pipeline_vt,
        tidx,
        softmax_scale_log2,
        block_info,
        SeqlenInfoCls,
        TileSchedulerCls,
        descale_tensors,
    ):
        qh = const_expr(self.qh)
        hdim = const_expr(self.hdim)
        S = const_expr(self.num_stages)
        n_mi = const_expr(hdim // 64)
        warp = cute.arch.make_warp_uniform(tidx // 32)
        lane = cute.arch.lane_idx()
        q4 = lane // 4  # row within the warp's 16-row half: rows q4 and q4 + 8
        c4 = lane % 4  # column pair: cols 2*c4, 2*c4 + 1
        stat_bar = int(NamedBarrierFwd.DecodeStats)
        p_bar = int(NamedBarrierFwd.DecodePReady)

        thr_mma = tiled_mma.get_slice(tidx)
        acc_S, tSrK, tSrQ = sm90_utils.partition_fragment_ABC(
            thr_mma, (self.tile_n, self.qh, hdim), sK, sQ
        )
        acc_PV, tOrV, tOrP = sm90_utils.partition_fragment_ABC(
            thr_mma, (hdim, self.qh, self.tile_n), sVt, sP
        )

        mma_res = sm90_utils_basic.make_trivial_tiled_mma(
            FP8,
            RES,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
            Float32,
            atom_layout_mnk=(1, 1, 1),
            tiler_mn=(64, qh),
        )
        thr_res = mma_res.get_slice(tidx)
        _, _, tSrQres = sm90_utils.partition_fragment_ABC(
            thr_res, (self.tile_n, qh, hdim), sK, sQres
        )
        _, _, tOrPres = sm90_utils.partition_fragment_ABC(
            thr_res, (hdim, qh, self.tile_n), sVt, sPres
        )

        rO = cute.make_rmem_tensor(
            (2, 2, n_mi), Float32
        )  # (col e, row r, m-atom): O^T folded hi + res
        row_max = cute.make_rmem_tensor(2, Float32)
        row_sum = cute.make_rmem_tensor(2, Float32)
        s = cute.make_rmem_tensor((2, 2), Float32)
        p = cute.make_rmem_tensor((2, 2), Float32)
        m_cur = cute.make_rmem_tensor(2, Float32)
        scale = cute.make_rmem_tensor(2, Float32)

        work_tile = TileSchedulerCls().initial_work_tile_info()
        if work_tile.is_valid_tile:
            head_idx, batch_idx, split_idx, seqlen, n_block_min, n_block_max = self._block_range(
                work_tile, block_info, SeqlenInfoCls
            )
            qk_descale, v_descale = self._load_effective_descales(
                descale_tensors, batch_idx, head_idx
            )
            scale_log2 = softmax_scale_log2 * qk_descale
            final_scale = v_descale / Float32(self.fp8_p_scale)
            is_empty = n_block_min >= n_block_max

            mQ_b = seqlen.offset_batch_Q(mQ, batch_idx, dim=3)[
                None, None, head_idx
            ]  # ((qh, s_q), d)
            gQ = cute.make_tensor(
                mQ_b.iterator,
                cute.make_layout((qh, hdim), stride=(mQ_b.stride[0][0], mQ_b.stride[1])),
            )
            thr_g = copy_utils.tiled_copy_2d(
                self.q_dtype, hdim // 8, 128, num_copy_elems=8
            ).get_slice(tidx)
            thr_s = copy_utils.tiled_copy_2d(FP8, hdim // 8, 128, num_copy_elems=8).get_slice(tidx)
            tQg = thr_g.partition_S(gQ)
            tQhi = thr_s.partition_D(sQ)
            tQres = thr_s.partition_D(sQres)
            rQ = cute.make_rmem_tensor_like(tQg)
            cute.autovec_copy(tQg, rQ)
            q32 = rQ.load().to(Float32)
            q_hi = q32.to(FP8)
            rH = cute.make_rmem_tensor_like(tQhi)
            rR = cute.make_rmem_tensor_like(tQres)
            rH.store(q_hi)
            rR.store((q32 - q_hi.to(Float32)).to(RES))
            cute.autovec_copy(rH, tQhi)
            cute.autovec_copy(rR, tQres)
            cute.arch.fence_view_async_shared()
            cute.arch.barrier(barrier_id=int(NamedBarrierFwd.NarrowQ), number_of_threads=128)

            rO.fill(0.0)
            row_max.fill(-Float32.inf)
            row_sum.fill(0.0)
            k_state = pipeline_custom.make_pipeline_state(pipeline.PipelineUserType.Consumer, S)
            vt_state = pipeline_custom.make_pipeline_state(pipeline.PipelineUserType.Consumer, S)

            for i in cutlass.range(n_block_max - n_block_min, unroll=1):
                n_block = n_block_max - 1 - i
                par = i % 2
                pipeline_k.consumer_wait(k_state)
                self._qk(
                    tiled_mma, mma_res, acc_S, tSrK[None, None, None, k_state.index], tSrQ, tSrQres
                )
                pipeline_k.consumer_release(k_state)
                k_state.advance()
                # scores (hi + res) for keys 16 warp + q4 + 8 r, heads 2 c4 + e; mask keys past seqlen_k
                kv_limit = seqlen.seqlen_k - n_block * self.tile_n
                for r in cutlass.range_constexpr(2):
                    key = 16 * warp + q4 + 8 * r
                    for e in cutlass.range_constexpr(2):
                        v = acc_S[2 * r + e, 0, 0] * scale_log2
                        s[e, r] = v if key < kv_limit else -Float32.inf
                for e in cutlass.range_constexpr(2):
                    m_cur[e] = self._col_reduce_max(utils.fmax(s[e, 0], s[e, 1]))
                if lane < 4:
                    for e in cutlass.range_constexpr(2):
                        sStat[warp, 2 * lane + e] = m_cur[e]
                cute.arch.barrier(barrier_id=stat_bar, number_of_threads=128)
                for e in cutlass.range_constexpr(2):
                    m_blk = m_cur[e]
                    for w in cutlass.range_constexpr(4):
                        m_blk = utils.fmax(m_blk, sStat[w, 2 * c4 + e])
                    m_prev = row_max[e]
                    m_new = utils.fmax(m_prev, m_blk)
                    row_max[e] = m_new
                    m_use = 0.0 if m_new == -Float32.inf else m_new
                    sc = cute.math.exp2(m_prev - m_use, fastmath=True)
                    scale[e] = sc
                    for r in cutlass.range_constexpr(2):
                        p[e, r] = cute.math.exp2(s[e, r] - m_use, fastmath=True)
                    row_sum[e] = row_sum[e] * sc + p[e, 0] + p[e, 1]
                for mi in cutlass.range_constexpr(n_mi):
                    for r in cutlass.range_constexpr(2):
                        for e in cutlass.range_constexpr(2):
                            rO[e, r, mi] = rO[e, r, mi] * scale[e]
                # Store both terms of P in the permuted key order of sVt.
                for r in cutlass.range_constexpr(2):
                    col = 16 * warp + 4 * (q4 // 2) + 2 * r + (q4 % 2)
                    for e in cutlass.range_constexpr(2):
                        head = 2 * c4 + e
                        ps = p[e, r] * Float32(self.fp8_p_scale)
                        p_hi = ps.to(FP8)
                        sP[head, col, par] = p_hi
                        sPres[head, col, par] = (ps - p_hi.to(Float32)).to(RES)
                cute.arch.fence_view_async_shared()
                cute.arch.barrier(barrier_id=p_bar, number_of_threads=128)
                # Promote each page before adding to the FP32 output.
                pipeline_vt.consumer_wait(vt_state)
                sm90_utils.gemm(
                    mma_res,
                    acc_PV,
                    tOrV[None, None, None, vt_state.index],
                    tOrPres[None, None, None, par],
                    zero_init=True,
                    wg_wait=-1,
                )
                sm90_utils.gemm(
                    tiled_mma,
                    acc_PV,
                    tOrV[None, None, None, vt_state.index],
                    tOrP[None, None, None, par],
                    zero_init=False,
                    wg_wait=0,
                )
                pipeline_vt.consumer_release(vt_state)
                vt_state.advance()
                for mi in cutlass.range_constexpr(n_mi):
                    for r in cutlass.range_constexpr(2):
                        for e in cutlass.range_constexpr(2):
                            rO[e, r, mi] = rO[e, r, mi] + acc_PV[(2 * r + e, mi, 0)]

            # One warp writes each partial sum before all warps normalize.
            for e in cutlass.range_constexpr(2):
                row_sum[e] = self._col_reduce_sum(row_sum[e])
            cute.arch.barrier(barrier_id=stat_bar, number_of_threads=128)
            if lane < 4:
                for e in cutlass.range_constexpr(2):
                    sStat[warp, 2 * lane + e] = row_sum[e]
            cute.arch.barrier(barrier_id=p_bar, number_of_threads=128)
            inv = cute.make_rmem_tensor(2, Float32)
            lse = cute.make_rmem_tensor(2, Float32)
            for e in cutlass.range_constexpr(2):
                denom = sStat[0, 2 * c4 + e]
                for w in cutlass.range_constexpr(1, 4):
                    denom = denom + sStat[w, 2 * c4 + e]
                l_bad = denom == 0.0 or denom != denom or is_empty
                inv[e] = cute.arch.rcp_approx(denom if not l_bad else 1.0) * final_scale
                inv[e] = inv[e] if not l_bad else 0.0
                lse[e] = (
                    (row_max[e] + cute.math.log2(denom, fastmath=True)) * LN2
                    if not l_bad
                    else -Float32.inf
                )
            if const_expr(self.is_split_kv):
                mO_p = seqlen.offset_batch_Q(mO, batch_idx, dim=3)[None, None, head_idx, split_idx]
            else:
                mO_p = seqlen.offset_batch_Q(mO, batch_idx, dim=3)[None, None, head_idx]
            # ((qh, s_q), dv) -> the token's (qh, dv) view
            mO_cur = cute.make_tensor(
                mO_p.iterator,
                cute.make_layout((qh, hdim), stride=(mO_p.stride[0][0], mO_p.stride[1])),
            )
            # O^T row m = 64 mi + 16 warp + q4 + 8 r is sVt row m, which holds hdim 64 mi + 16 warp + 2 q4 + r.
            for mi in cutlass.range_constexpr(n_mi):
                for r in cutlass.range_constexpr(2):
                    d = 64 * mi + 16 * warp + 2 * q4 + r
                    for e in cutlass.range_constexpr(2):
                        mO_cur[2 * c4 + e, d] = (rO[e, r, mi] * inv[e]).to(self.o_dtype)
            if const_expr(mLSE is not None):
                if const_expr(self.is_split_kv):
                    mLSE_p = seqlen.offset_batch_Q(mLSE, batch_idx, dim=2)[
                        None, head_idx, split_idx
                    ]
                else:
                    mLSE_p = seqlen.offset_batch_Q(mLSE, batch_idx, dim=2)[None, head_idx]
                mLSE_cur = cute.make_tensor(
                    mLSE_p.iterator, cute.make_layout((qh,), stride=(mLSE_p.stride[0][0],))
                )
                if warp == 0 and q4 == 0:
                    for e in cutlass.range_constexpr(2):
                        mLSE_cur[2 * c4 + e] = lse[e]
