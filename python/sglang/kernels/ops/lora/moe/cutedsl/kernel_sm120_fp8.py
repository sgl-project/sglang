# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""SM120 warp-level FP8 grouped GEMM (block-128 and rowwise/per-channel).

Uses ``cute.nvgpu.warp.MmaFP8Op`` (16x8x32) with a 1-warp TMA producer and
8 math/epilogue warps fitting within SM120's 99 KB opt-in SMEM limit (and
<= 48 KB for narrow N=8 decode tiles to allow 2 CTAs/SM).

Two variants share the same mainloop and scheduler contract:
- ``GroupedGemmKernelSm120Fp8``: block-128 weight scales ``[NT, KT, E]`` and
  per-token 128-K activation scales ``[M, KT, E|1]`` promoted in FP32 after
  each 128-element K-tile.
- ``GroupedGemmKernelSm120Fp8Rowwise``: per-channel weight scales ``[N, E]``
  and per-token activation scales ``[M, E|1]`` applied once in the epilogue.
"""

from typing import Optional, Tuple, Type

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.cute.testing as testing
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass.cute.nvgpu import cpasync

from sglang.kernels.ops.lora.moe.cutedsl.scheduler import (
    MoESchedulerParams,
    create_moe_tile_scheduler,
    resolve_scheduler_params_and_grid,
)
from sglang.kernels.ops.lora.moe.cutedsl.sm120_common import (
    SM120_BUFFER_ALIGN_BYTES,
    SM120_NUM_MMA_WARPS,
    SM120_THREADS_PER_CTA,
    SM120_THREADS_PER_WARP,
    compute_sm120_dense_ab_budget,
)


class GroupedGemmKernelSm120Fp8:
    """SM120 block-128 FP8 grouped GEMM with per-K-block FP32 scaling."""

    ROW_SCALED = False

    def __init__(
        self,
        acc_dtype: Type[cutlass.Numeric],
        use_2cta_instrs: bool,
        mma_tiler_mn: Tuple[int, int],
        cluster_shape_mn: Tuple[int, int],
        mma_inst_tile_k: int = 4,
        persistent_clusters: Optional[int] = None,
        swap_ab: bool = False,
        contiguous_segments: bool = False,
    ):
        if not swap_ab:
            raise ValueError("SM120 FP8 grouped GEMM implements swap_ab=True only")
        if use_2cta_instrs:
            raise ValueError("2-CTA MMA is a tcgen05 feature; SM120 has none")
        if cluster_shape_mn != (1, 1):
            raise ValueError("SM120 FP8 grouped GEMM requires (1, 1) cluster")
        if mma_tiler_mn[0] != 128 or mma_tiler_mn[1] not in (8, 64, 128):
            raise ValueError(
                f"invalid mma_tiler_mn {mma_tiler_mn} for SM120 FP8 grouped GEMM; "
                "expected (128, 8|64|128)"
            )
        if mma_inst_tile_k != 4:
            # 4 x k32 FP8 warp MMA atoms = one 128-element scale block per K-tile.
            raise ValueError("SM120 FP8 promotion pins mma_inst_tile_k to 4")

        self.acc_dtype = acc_dtype
        self.use_2cta_instrs = False
        self.mma_tiler_mn = tuple(mma_tiler_mn)
        self.cluster_shape_mn = (1, 1)
        self.cluster_shape_mnk = (1, 1, 1)
        self.mma_inst_tile_k = mma_inst_tile_k
        self.persistent_clusters = persistent_clusters
        self.swap_ab = swap_ab
        self.contiguous_segments = contiguous_segments

        self.occupancy = 2 if self.mma_tiler_mn[1] == 8 else 1
        self.num_mma_warps = SM120_NUM_MMA_WARPS
        self.tma_load_warp_id = self.num_mma_warps
        self.num_threads_per_warp = SM120_THREADS_PER_WARP
        self.threads_per_cta = SM120_THREADS_PER_CTA
        self.buffer_align_bytes = SM120_BUFFER_ALIGN_BYTES

        self.mma_sync_barrier = pipeline.NamedBarrier(
            barrier_id=1,
            num_threads=self.num_mma_warps * self.num_threads_per_warp,
        )
        self.epilog_sync_barrier = pipeline.NamedBarrier(
            barrier_id=2,
            num_threads=self.num_mma_warps * self.num_threads_per_warp,
        )

        self.a_dtype = None
        self.b_dtype = None
        self.c_dtype = None
        self.a_layout = None
        self.b_layout = None
        self.c_layout = None
        self.tile_shape_mnk = None
        self.atom_shape = None
        self.tiled_mma = None
        self.ab_stage = None
        self.epi_tile = None
        self.epi_stage = None
        self.use_tma_store = True
        self.smem_limit_bytes = 0
        self.load_register_requirement = 40
        self.mma_register_requirement = 232
        self.a_smem_layout_staged = None
        self.b_smem_layout_staged = None
        self.epi_smem_layout_staged = None
        self.shared_storage = None

    def _setup_attributes(self):
        cta_m, cta_n = self.mma_tiler_mn
        tile_k = 32 * self.mma_inst_tile_k  # 128
        self.tile_shape_mnk = (cta_m, cta_n, tile_k)

        budget = compute_sm120_dense_ab_budget(
            tile_m=cta_m,
            tile_n=cta_n,
            tile_k=tile_k,
            ab_elem_bits=self.a_dtype.width,
            occupancy=self.occupancy,
            extra_header_bytes=(cta_m * 4) if self.ROW_SCALED else 0,
        )
        self.atom_shape = budget.atom_layout_mnk
        self.ab_stage = budget.ab_stage
        self.epi_tile = budget.epi_tile
        self.epi_stage = budget.epi_stage
        self.use_tma_store = budget.use_tma_store
        self.occupancy = budget.occupancy
        self.smem_limit_bytes = budget.smem_limit_bytes
        self.load_register_requirement = budget.load_regs
        self.mma_register_requirement = budget.mma_regs

        mma_op = cute.nvgpu.warp.MmaFP8Op(self.a_dtype, self.acc_dtype, (16, 8, 32))
        atom_layout = cute.make_layout(self.atom_shape)
        self.tiled_mma = cute.make_tiled_mma(
            mma_op, atom_layout, permutation_mnk=(cta_m, cta_n, 32)
        )
        self.cta_layout_mnk = cute.make_layout(self.cluster_shape_mnk)

        a_smem_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
            sm90_utils.get_smem_layout_atom(self.a_layout, self.a_dtype, tile_k),
            self.a_dtype,
        )
        self.a_smem_layout_staged = cute.tile_to_shape(
            a_smem_atom, (cta_m, tile_k, self.ab_stage), order=(0, 1, 2)
        )
        b_smem_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
            sm90_utils.get_smem_layout_atom(self.b_layout, self.b_dtype, tile_k),
            self.b_dtype,
        )
        self.b_smem_layout_staged = cute.tile_to_shape(
            b_smem_atom, (cta_n, tile_k, self.ab_stage), order=(0, 1, 2)
        )

        if self.use_tma_store:
            c_major_size = (
                self.epi_tile[1] if self.c_layout.is_n_major_c() else self.epi_tile[0]
            )
            c_smem_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
                sm90_utils.get_smem_layout_atom(
                    self.c_layout, self.c_dtype, c_major_size
                ),
                self.c_dtype,
            )
            self.epi_smem_layout_staged = cute.tile_to_shape(
                c_smem_atom,
                (self.epi_tile[0], self.epi_tile[1], self.epi_stage),
                order=(1, 0, 2) if self.c_layout.is_m_major_c() else (0, 1, 2),
            )
        else:
            self.epi_smem_layout_staged = None

    @staticmethod
    def _make_tma_atoms_and_tensors(
        tensor: cute.Tensor,
        smem_layout_staged: cute.ComposedLayout,
        smem_tile: Tuple[int, int],
    ) -> Tuple[cute.CopyAtom, cute.Tensor]:
        smem_layout = cute.slice_(smem_layout_staged, (None, None, 0))
        return cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            tensor,
            smem_layout,
            smem_tile,
            num_multicast=1,
        )

    @staticmethod
    def _make_tma_store_atoms_and_tensors(
        tensor_c: cute.Tensor,
        epi_smem_layout_staged: cute.ComposedLayout,
        epi_tile: Tuple[int, int],
    ) -> Tuple[cute.CopyAtom, cute.Tensor]:
        epi_smem_layout = cute.slice_(epi_smem_layout_staged, (None, None, 0))
        return cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            tensor_c,
            epi_smem_layout,
            epi_tile,
        )

    def _tile_coord_mnl(self, work_tile, group_m: cute.Tensor) -> Tuple:
        if self.contiguous_segments:
            seg_base_tile = group_m[work_tile.expert_idx] // self.tile_shape_mnk[1]
            return (
                work_tile.tile_n_idx,
                seg_base_tile + work_tile.tile_m_idx,
                cutlass.Int32(0),
            )
        return (work_tile.tile_n_idx, work_tile.tile_m_idx, work_tile.expert_idx)

    def _build_shared_storage(self):
        """Build SharedStorage outside @cute.jit so CuTe does not rewrite class-body ifs."""
        use_tma_store = self.use_tma_store
        row_scaled = self.ROW_SCALED
        epi_elems = cute.cosize(self.epi_smem_layout_staged) if use_tma_store else 0

        @cute.struct
        class SharedStorage:
            mainloop_pipeline_array_ptr: cute.struct.MemRange[
                cutlass.Int64, self.ab_stage * 2
            ]
            col_scale: cute.struct.MemRange[cutlass.Float32, self.tile_shape_mnk[1]]
            if row_scaled:
                row_scale: cute.struct.MemRange[cutlass.Float32, self.tile_shape_mnk[0]]
            sA: cute.struct.Align[
                cute.struct.MemRange[
                    self.a_dtype, cute.cosize(self.a_smem_layout_staged)
                ],
                self.buffer_align_bytes,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[
                    self.b_dtype, cute.cosize(self.b_smem_layout_staged)
                ],
                self.buffer_align_bytes,
            ]
            if use_tma_store:
                sC: cute.struct.Align[
                    cute.struct.MemRange[self.c_dtype, epi_elems],
                    self.buffer_align_bytes,
                ]

        assert SharedStorage.size_in_bytes() <= self.smem_limit_bytes, (
            f"SM120 FP8 SharedStorage ({SharedStorage.size_in_bytes()} B) exceeds "
            f"budget ({self.smem_limit_bytes} B)"
        )
        return SharedStorage

    @cute.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        sfa: cute.Tensor,
        sfb: cute.Tensor,
        c: cute.Tensor,
        group_m: cute.Tensor,
        direct_schedule: cute.Tensor,
        schedule_tiles: cute.Tensor,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
        epilogue_op: cutlass.Constexpr = lambda x: x,
    ):
        self.a_dtype = a.element_type
        self.b_dtype = b.element_type
        self.c_dtype = c.element_type
        self.a_layout = utils.LayoutEnum.from_tensor(a)
        self.b_layout = utils.LayoutEnum.from_tensor(b)
        self.c_layout = utils.LayoutEnum.from_tensor(c)

        self._setup_attributes()

        tma_atom_a, tma_tensor_a = self._make_tma_atoms_and_tensors(
            a,
            self.a_smem_layout_staged,
            (self.tile_shape_mnk[0], self.tile_shape_mnk[2]),
        )
        tma_atom_b, tma_tensor_b = self._make_tma_atoms_and_tensors(
            b,
            self.b_smem_layout_staged,
            (self.tile_shape_mnk[1], self.tile_shape_mnk[2]),
        )
        if cutlass.const_expr(self.use_tma_store):
            tma_atom_c, tma_tensor_c = self._make_tma_store_atoms_and_tensors(
                c, self.epi_smem_layout_staged, self.epi_tile
            )
        else:
            tma_atom_c, tma_tensor_c = tma_atom_a, c

        tile_sched_params, grid = resolve_scheduler_params_and_grid(
            a=a,
            cta_tile_k=self.tile_shape_mnk[2],
            cluster_shape_mn=self.cluster_shape_mn,
            swap_ab=self.swap_ab,
            persistent_clusters=self.persistent_clusters,
            max_active_clusters=max_active_clusters,
        )

        self.shared_storage = self._build_shared_storage()

        self.kernel(
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_c,
            tma_tensor_c,
            c,
            sfa,
            sfb,
            group_m,
            direct_schedule,
            schedule_tiles,
            self.tiled_mma,
            self.cta_layout_mnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.epi_smem_layout_staged,
            tile_sched_params,
            epilogue_op,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            min_blocks_per_mp=self.occupancy,
        )
        return

    @cute.kernel
    def kernel(
        self,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_c: cute.CopyAtom,
        mC_mnl: cute.Tensor,
        directC_mnl: cute.Tensor,
        mSFA: cute.Tensor,
        mSFB: cute.Tensor,
        group_m: cute.Tensor,
        direct_schedule: cute.Tensor,
        schedule_tiles: cute.Tensor,
        tiled_mma: cute.TiledMma,
        cta_layout_mnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        epi_smem_layout_staged,
        tile_sched_params: MoESchedulerParams,
        epilogue_op: cutlass.Constexpr,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        if warp_idx == self.tma_load_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            if cutlass.const_expr(self.use_tma_store):
                cpasync.prefetch_descriptor(tma_atom_c)

        tma_copy_bytes = cute.size_in_bytes(
            self.a_dtype, cute.slice_(a_smem_layout_staged, (None, None, 0))
        ) + cute.size_in_bytes(
            self.b_dtype, cute.slice_(b_smem_layout_staged, (None, None, 0))
        )

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        sColScale = cute.make_tensor(
            storage.col_scale.data_ptr(),
            cute.make_layout(self.tile_shape_mnk[1]),
        )
        if cutlass.const_expr(self.ROW_SCALED):
            sRowScale = cute.make_tensor(
                storage.row_scale.data_ptr(),
                cute.make_layout(self.tile_shape_mnk[0]),
            )

        mainloop_pipeline = pipeline.PipelineTmaAsync.create(
            num_stages=self.ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, self.num_mma_warps
            ),
            tx_count=tma_copy_bytes,
            barrier_storage=storage.mainloop_pipeline_array_ptr.data_ptr(),
            cta_layout_vmnk=cute.make_layout((1, *cta_layout_mnk.shape)),
        )

        sA = storage.sA.get_tensor(
            a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner
        )
        sB = storage.sB.get_tensor(
            b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner
        )
        if cutlass.const_expr(self.use_tma_store):
            sC = storage.sC.get_tensor(
                epi_smem_layout_staged.outer, swizzle=epi_smem_layout_staged.inner
            )

        gA_mkl = cute.local_tile(
            mA_mkl,
            cute.slice_(self.tile_shape_mnk, (None, 0, None)),
            (None, None, None),
        )
        gB_nkl = cute.local_tile(
            mB_nkl,
            cute.slice_(self.tile_shape_mnk, (0, None, None)),
            (None, None, None),
        )
        gC_mnl = cute.local_tile(
            mC_mnl,
            cute.slice_(self.tile_shape_mnk, (None, None, 0)),
            (None, None, None),
        )

        unit_cta = cute.make_layout(1)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            0,
            unit_cta,
            cute.group_modes(sA, 0, 2),
            cute.group_modes(gA_mkl, 0, 2),
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            0,
            unit_cta,
            cute.group_modes(sB, 0, 2),
            cute.group_modes(gB_nkl, 0, 2),
        )

        cute.arch.sync_threads()

        tile_sched = create_moe_tile_scheduler(
            tile_sched_params=tile_sched_params,
            direct_schedule=direct_schedule,
            schedule_tiles=schedule_tiles,
            swap_ab=self.swap_ab,
        )
        work_tile = tile_sched.initial_work_tile_info()

        mainloop_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.ab_stage
        )
        mainloop_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.ab_stage
        )

        # TMA producer warp
        if warp_idx == self.tma_load_warp_id:
            # Skip setmaxregister_decrease on 9-warp SM120 CTAs (not warpgroup-aligned).
            while work_tile.is_valid_tile:
                mma_tile_coord_mnl = self._tile_coord_mnl(work_tile, group_m)
                expert = work_tile.expert_idx
                tAgA_slice = tAgA[(None, mma_tile_coord_mnl[0], None, expert)]
                tBgB_slice = tBgB[
                    (None, mma_tile_coord_mnl[1], None, mma_tile_coord_mnl[2])
                ]
                mainloop_producer_state.reset_count()
                for _k_tile in cutlass.range(0, work_tile.k_tile_cnt, 1, unroll=1):
                    mainloop_pipeline.producer_acquire(mainloop_producer_state)
                    cute.arch.fence_view_async_shared()
                    bar_ptr = mainloop_pipeline.producer_get_barrier(
                        mainloop_producer_state
                    )
                    stage_idx = mainloop_producer_state.index
                    k_idx = mainloop_producer_state.count
                    cute.copy(
                        tma_atom_a,
                        tAgA_slice[(None, k_idx)],
                        tAsA[(None, stage_idx)],
                        tma_bar_ptr=bar_ptr,
                    )
                    cute.copy(
                        tma_atom_b,
                        tBgB_slice[(None, k_idx)],
                        tBsB[(None, stage_idx)],
                        tma_bar_ptr=bar_ptr,
                    )
                    mainloop_pipeline.producer_commit(mainloop_producer_state)
                    mainloop_producer_state.advance()

                work_tile = tile_sched.advance_to_next_work()
            mainloop_pipeline.producer_tail(mainloop_producer_state)

        # Math + epilogue warps
        elif warp_idx < self.num_mma_warps:
            # Skip setmaxregister_increase on 9-warp SM120 CTAs (not warpgroup-aligned).

            thr_mma = tiled_mma.get_slice(tidx)
            tCsA = thr_mma.partition_A(sA)
            tCsB = thr_mma.partition_B(sB)
            tCrA = tiled_mma.make_fragment_A(tCsA[None, None, None, 0])
            tCrB = tiled_mma.make_fragment_B(tCsB[None, None, None, 0])

            c_identity = cute.make_identity_tensor(
                (self.tile_shape_mnk[0], self.tile_shape_mnk[1])
            )
            tCcC = thr_mma.partition_C(c_identity)
            accumulators = cute.make_rmem_tensor(tCcC.shape, self.acc_dtype)
            acc_flat = cute.group_modes(accumulators, 0, cute.rank(accumulators))
            coord_flat = cute.group_modes(tCcC, 0, cute.rank(tCcC))
            acc_num_elems = cute.size(accumulators)

            if cutlass.const_expr(not self.ROW_SCALED):
                acc_partial = cute.make_rmem_tensor(tCcC.shape, self.acc_dtype)
                partial_flat = cute.group_modes(acc_partial, 0, cute.rank(acc_partial))

            num_k_blocks = cute.size(tCrA, mode=[2])
            per_warp_n = self.tile_shape_mnk[1] // self.atom_shape[1]
            ldm_num_b = 4 if per_warp_n >= 16 else 2

            atom_ldm_a = cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), self.a_dtype
            )
            atom_ldm_b = cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x8x16bOp(False, ldm_num_b), self.b_dtype
            )
            smem_copy_a = cute.make_tiled_copy_A(atom_ldm_a, tiled_mma)
            smem_copy_b = cute.make_tiled_copy_B(atom_ldm_b, tiled_mma)
            thr_copy_a = smem_copy_a.get_slice(tidx)
            thr_copy_b = smem_copy_b.get_slice(tidx)
            tCsA_view = thr_copy_a.partition_S(sA)
            tCrA_view = thr_copy_a.retile(tCrA)
            tCsB_view = thr_copy_b.partition_S(sB)
            tCrB_view = thr_copy_b.retile(tCrB)

            if cutlass.const_expr(self.use_tma_store):
                tma_store_pipeline = pipeline.PipelineTmaStore.create(
                    num_stages=self.epi_stage,
                    producer_group=pipeline.CooperativeGroup(
                        pipeline.Agent.Thread,
                        self.num_mma_warps * self.num_threads_per_warp,
                    ),
                )
                copy_atom_r2s = cute.make_copy_atom(
                    cute.nvgpu.warp.StMatrix8x8x16bOp(self.c_layout.is_m_major_c(), 2),
                    self.c_dtype,
                )
                tiled_copy_c_atom = cute.make_tiled_copy_C_atom(
                    copy_atom_r2s, tiled_mma
                )
                tiled_copy_r2s = cute.make_tiled_copy_S(
                    copy_atom_r2s, tiled_copy_c_atom
                )
                thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
                tRS_sD = thr_copy_r2s.partition_D(sC)
                tRS_rAcc = tiled_copy_r2s.retile(accumulators)
                rD_shape = cute.shape(thr_copy_r2s.partition_S(sC))
                tRS_rD_layout = cute.make_layout(rD_shape[:3])
                tRS_rD = cute.make_rmem_tensor(tRS_rD_layout.shape, self.acc_dtype)
                tRS_rD_out = cute.make_rmem_tensor(tRS_rD_layout.shape, self.c_dtype)
                stores_issued = cutlass.Int32(0)

            while work_tile.is_valid_tile:
                mma_tile_coord_mnl = self._tile_coord_mnl(work_tile, group_m)
                expert = work_tile.expert_idx
                token_base = mma_tile_coord_mnl[1] * self.tile_shape_mnk[1]
                slab = mma_tile_coord_mnl[2]
                accumulators.fill(0.0)

                for k_tile in cutlass.range(0, work_tile.k_tile_cnt, 1, unroll=1):
                    mainloop_pipeline.consumer_wait(mainloop_consumer_state)
                    stage_idx = mainloop_consumer_state.index
                    tCsA_p = tCsA_view[None, None, None, stage_idx]
                    tCsB_p = tCsB_view[None, None, None, stage_idx]

                    if cutlass.const_expr(self.ROW_SCALED):
                        for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                            cute.copy(
                                smem_copy_a,
                                tCsA_p[None, None, k_block_idx],
                                tCrA_view[None, None, k_block_idx],
                            )
                            cute.copy(
                                smem_copy_b,
                                tCsB_p[None, None, k_block_idx],
                                tCrB_view[None, None, k_block_idx],
                            )
                            cute.gemm(
                                tiled_mma,
                                accumulators,
                                tCrA[None, None, k_block_idx],
                                tCrB[None, None, k_block_idx],
                                accumulators,
                            )
                        mainloop_pipeline.consumer_release(mainloop_consumer_state)
                        mainloop_consumer_state.advance()
                    else:
                        acc_partial.fill(0.0)
                        for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                            cute.copy(
                                smem_copy_a,
                                tCsA_p[None, None, k_block_idx],
                                tCrA_view[None, None, k_block_idx],
                            )
                            cute.copy(
                                smem_copy_b,
                                tCsB_p[None, None, k_block_idx],
                                tCrB_view[None, None, k_block_idx],
                            )
                            cute.gemm(
                                tiled_mma,
                                acc_partial,
                                tCrA[None, None, k_block_idx],
                                tCrB[None, None, k_block_idx],
                                acc_partial,
                            )
                        mainloop_pipeline.consumer_release(mainloop_consumer_state)
                        mainloop_consumer_state.advance()

                        # Stage this 128-K block's token scales and promote partial
                        # sums into FP32 accumulators.
                        w_scale = mSFA[(mma_tile_coord_mnl[0], k_tile, expert)]
                        if tidx < self.tile_shape_mnk[1]:
                            token = token_base + tidx
                            t_scale = cutlass.Float32(0.0)
                            if token < mSFB.shape[0]:
                                t_scale = mSFB[(token, k_tile, slab)]
                            sColScale[tidx] = w_scale * t_scale
                        self.mma_sync_barrier.arrive_and_wait()
                        for elem_i in cutlass.range_constexpr(acc_num_elems):
                            col = coord_flat[elem_i][1]
                            acc_flat[elem_i] = (
                                acc_flat[elem_i] + partial_flat[elem_i] * sColScale[col]
                            )
                        self.mma_sync_barrier.arrive_and_wait()

                if cutlass.const_expr(self.ROW_SCALED):
                    m_base = mma_tile_coord_mnl[0] * self.tile_shape_mnk[0]
                    if tidx < self.tile_shape_mnk[0]:
                        m_row = m_base + tidx
                        r_scale = cutlass.Float32(0.0)
                        if m_row < mSFA.shape[0]:
                            r_scale = mSFA[(m_row, expert)]
                        sRowScale[tidx] = r_scale
                    if tidx < self.tile_shape_mnk[1]:
                        token = token_base + tidx
                        c_scale = cutlass.Float32(0.0)
                        if token < mSFB.shape[0]:
                            c_scale = mSFB[(token, slab)]
                        sColScale[tidx] = c_scale
                    self.mma_sync_barrier.arrive_and_wait()
                    for elem_i in cutlass.range_constexpr(acc_num_elems):
                        coord = coord_flat[elem_i]
                        acc_flat[elem_i] = acc_flat[elem_i] * (
                            sRowScale[coord[0]] * sColScale[coord[1]]
                        )
                    self.mma_sync_barrier.arrive_and_wait()

                # Epilogue store: in masked mode, guard partial tail tiles so
                # padding rows past masked_m[expert] are never overwritten.
                live_cols = cutlass.Int32(self.tile_shape_mnk[1])
                if cutlass.const_expr(not self.contiguous_segments):
                    live_cols = (
                        group_m[expert] - work_tile.tile_m_idx * self.tile_shape_mnk[1]
                    )

                if cutlass.const_expr(self.use_tma_store):
                    if live_cols >= self.tile_shape_mnk[1]:
                        gC_slice = gC_mnl[(None, None, *mma_tile_coord_mnl)]
                        bSG_sD, bSG_gD = cpasync.tma_partition(
                            tma_atom_c,
                            0,
                            unit_cta,
                            cute.group_modes(sC, 0, 2),
                            cute.zipped_divide(gC_slice, self.epi_tile),
                        )
                        epi_rest_m = bSG_gD.shape[1][0]
                        epi_rest_n = bSG_gD.shape[1][1]
                        epi_tile_m = self.epi_tile[0]
                        epi_tile_n = self.epi_tile[1]
                        mma_tile_m = self.tile_shape_mnk[0] // cute.size(
                            tRS_rAcc, mode=[1]
                        )
                        mma_tile_n = self.tile_shape_mnk[1] // cute.size(
                            tRS_rAcc, mode=[2]
                        )
                        mma_m_per_epi = epi_tile_m // mma_tile_m
                        mma_n_per_epi = epi_tile_n // mma_tile_n

                        for epi_n in cutlass.range_constexpr(epi_rest_n):
                            for epi_m in cutlass.range_constexpr(epi_rest_m):
                                for mma_n_in_epi in cutlass.range_constexpr(
                                    mma_n_per_epi
                                ):
                                    for mma_m_in_epi in cutlass.range_constexpr(
                                        mma_m_per_epi
                                    ):
                                        mma_n = epi_n * mma_n_per_epi + mma_n_in_epi
                                        mma_m = epi_m * mma_m_per_epi + mma_m_in_epi
                                        tRS_rD_slice = tRS_rD[
                                            (None, mma_m_in_epi, mma_n_in_epi)
                                        ]
                                        tRS_rAcc_slice = tRS_rAcc[(None, mma_m, mma_n)]
                                        for elem_idx in cutlass.range_constexpr(
                                            cute.size(tRS_rD_slice)
                                        ):
                                            tRS_rD_slice[elem_idx] = tRS_rAcc_slice[
                                                elem_idx
                                            ]

                                tRS_rD_out.store(
                                    epilogue_op(tRS_rD.load()).to(self.c_dtype)
                                )
                                epi_buffer = stores_issued % self.epi_stage
                                cute.copy(
                                    tiled_copy_r2s,
                                    tRS_rD_out,
                                    tRS_sD[(None, None, None, epi_buffer)],
                                )
                                cute.arch.fence_proxy("async.shared", space="cta")
                                self.epilog_sync_barrier.arrive_and_wait()
                                if warp_idx == 0:
                                    cute.copy(
                                        tma_atom_c,
                                        bSG_sD[(None, epi_buffer)],
                                        bSG_gD[(None, (epi_m, epi_n))],
                                    )
                                    tma_store_pipeline.producer_commit()
                                    tma_store_pipeline.producer_acquire()
                                self.epilog_sync_barrier.arrive_and_wait()
                                stores_issued += 1
                    elif live_cols > 0:
                        for elem_i in cutlass.range_constexpr(acc_num_elems):
                            m_coord = (
                                mma_tile_coord_mnl[0] * self.tile_shape_mnk[0]
                                + coord_flat[elem_i][0]
                            )
                            n_local = coord_flat[elem_i][1]
                            n_coord = (
                                mma_tile_coord_mnl[1] * self.tile_shape_mnk[1] + n_local
                            )
                            if (
                                n_local < live_cols
                                and m_coord < directC_mnl.shape[0]
                                and n_coord < directC_mnl.shape[1]
                            ):
                                directC_mnl[(m_coord, n_coord, slab)] = epilogue_op(
                                    acc_flat[elem_i]
                                ).to(self.c_dtype)
                else:
                    if live_cols > 0:
                        for elem_i in cutlass.range_constexpr(acc_num_elems):
                            m_coord = (
                                mma_tile_coord_mnl[0] * self.tile_shape_mnk[0]
                                + coord_flat[elem_i][0]
                            )
                            n_local = coord_flat[elem_i][1]
                            n_coord = (
                                mma_tile_coord_mnl[1] * self.tile_shape_mnk[1] + n_local
                            )
                            if (
                                n_local < live_cols
                                and m_coord < directC_mnl.shape[0]
                                and n_coord < directC_mnl.shape[1]
                            ):
                                directC_mnl[(m_coord, n_coord, slab)] = epilogue_op(
                                    acc_flat[elem_i]
                                ).to(self.c_dtype)

                work_tile = tile_sched.advance_to_next_work()

            if cutlass.const_expr(self.use_tma_store):
                if warp_idx == 0:
                    tma_store_pipeline.producer_tail()

    def can_implement(
        self,
        problem_shape: Tuple[int, int, int, int],
        a_dtype: Type[cutlass.Numeric],
        b_dtype: Type[cutlass.Numeric],
        c_dtype: Type[cutlass.Numeric],
        a_major: str,
        b_major: str,
        c_major: str,
    ) -> bool:
        try:
            self._check_can_implement(
                problem_shape, a_dtype, b_dtype, c_dtype, a_major, b_major, c_major
            )
            return True
        except testing.CantImplementError:
            return False

    def _check_can_implement(
        self,
        problem_shape: Tuple[int, int, int, int],
        a_dtype: Type[cutlass.Numeric],
        b_dtype: Type[cutlass.Numeric],
        c_dtype: Type[cutlass.Numeric],
        a_major: str,
        b_major: str,
        c_major: str,
    ) -> None:
        m, n, k, _l = problem_shape
        if a_dtype != cutlass.Float8E4M3FN or b_dtype != cutlass.Float8E4M3FN:
            raise testing.CantImplementError(
                f"SM120 FP8 kernel requires Float8E4M3FN operands, got {(a_dtype, b_dtype)}"
            )
        if not hasattr(cute.nvgpu.warp, "MmaFP8Op"):
            raise testing.CantImplementError(
                "SM120 FP8 kernel requires cutlass.cute.nvgpu.warp.MmaFP8Op"
            )
        if c_dtype is not cutlass.BFloat16:
            raise testing.CantImplementError(f"C must be BF16; got {c_dtype}")
        if a_major != "k" or b_major != "k" or c_major != "m":
            raise testing.CantImplementError(
                f"unsupported majors ({a_major}, {b_major}, {c_major}); "
                "expected ('k', 'k', 'm')"
            )
        if not self.ROW_SCALED and k % 128 != 0:
            raise testing.CantImplementError(
                f"SM120 block-128 FP8 kernel requires K % 128 == 0, got K = {k}"
            )
        if k % 16 != 0:
            raise testing.CantImplementError(
                f"K = {k} must be 16-byte aligned (16 FP8 elements)"
            )
        if m % 8 != 0:
            raise testing.CantImplementError(
                f"M = {m} must be 16-byte aligned for BF16 output (8 elements)"
            )
        if n <= 0 or m <= 0:
            raise testing.CantImplementError(f"M and N must be positive: {(m, n)}")


class GroupedGemmKernelSm120Fp8Rowwise(GroupedGemmKernelSm120Fp8):
    """SM120 FP8 grouped GEMM with per-channel weight and per-token activation scales."""

    ROW_SCALED = True
