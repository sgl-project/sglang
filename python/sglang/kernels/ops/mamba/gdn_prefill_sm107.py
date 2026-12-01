# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
# Modified for SGLang: the v0.7.3 SM107 subclass rebased on SGLang's v0.7.2 TMEM-dealloc kernel (see the docstring).

"""Rubin (SM107) GDN chunked prefill: FlashInfer PR #6507's RubinGatedDeltaNetChunkedKernel on FlashInfer v0.7.2.

SGLANG_GDN_PREFILL_SM107 (default off): FlashInfer's non-CP Blackwell GDN prefill kernel built as v0.7.3+ builds it on
SM107: the initial-state load keeps L1 lines (EVICT_NORMAL), the W*T*scale epilogues use packed f32x2 multiplies, and
the inverse fragment's up-convert and beta multiply are one packed FMA. Each changed instruction rounds as the
scalar one it replaces (RN), in the same order. Base class: sglang's GatedDeltaNetChunkedKernelTmemDealloc (v0.7.2 +
FlashInfer #8854). Derived from FlashInfer v0.7.2 flashinfer/gdn_kernels/blackwell/gated_delta_net_chunked.py and
v0.7.3 flashinfer/gdn_kernels/blackwell/gated_delta_net_chunked_sm107.py.
"""

import logging as _logging
import os as _os

from flashinfer.gdn_kernels.blackwell import gated_delta_net_chunked as _fi_chunked
from flashinfer.gdn_kernels.blackwell import gdn_prefill as _fi_prefill

from sglang.kernels.ops.mamba import gdn_prefill_tmem_dealloc as _fixed

# The copied methods resolve the source module's globals (cute, cutlass, pipeline, tcgen05, utils, ...).
globals().update(
    {k: v for k, v in vars(_fi_chunked).items() if not (k.startswith("__") and k.endswith("__"))}
)
_logger = _logging.getLogger(__name__)
_CUTE_DSL_MODULE = "sglang_gdn_blackwell_prefill_sm107"
ENABLED = _os.environ.get("SGLANG_GDN_PREFILL_SM107", "0") == "1"


class GatedDeltaNetChunkedKernelSm107(_fixed.GatedDeltaNetChunkedKernelTmemDealloc):
    """GatedDeltaNetChunkedKernelTmemDealloc with FlashInfer PR #6507's SM107 specialization."""

    # arch stays the base's "sm_100" tag: in v0.7.2 it only sizes TMEM (512 columns either way).
    state_load_l1c_evict_priority = cute.nvgpu.CacheEvictionPriority.EVICT_NORMAL

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # SM107 allows 576 TMEM columns; the extra 64 did not help.
        self.tmem_alloc_cols = 512
        if not self.use_initial_state:
            # Rebalanced from 216/256/32 to cut spills in the lightweight warps.
            self.num_regs_compute_group_0 = 208
            self.num_regs_compute_group_1 = 256
            self.num_regs_other = 40
        assert (
            self.num_regs_compute_group_0
            + self.num_regs_compute_group_1
            + self.num_regs_other
            <= 504
        ), "register budget above 504 hangs the CTA on SM107"

    @cute.jit
    def compute_group_0_pair(
        self,
        tidx: cutlass.Int32,
        tmem_ptr: cutlass.Int64,
        scale: cutlass.Float32,
        mma_args: tuple,
        smem_args: tuple,
        pipeline_args: tuple,
        work_args: tuple,
    ) -> tuple[
        pipeline.PipelineConsumer,
        pipeline.PipelineConsumer,
        pipeline.PipelineConsumer,
        pipeline.PipelineProducer,
        pipeline.PipelineProducer,
    ]:
        """Warps 0-3: reuse one T-pairwise calculation across KK and QK.

        The first pair completes both inverses before QK. A steady pair consumes
        the prefetched KK0/KK1 from CG0's private ring, then reuses the same T
        registers for QK0/QK1 before publishing both inverses.
        """
        (tiled_mma_qk,) = mma_args
        sCumsumlog, sBeta, sAinv, sAinvCal, sQk = smem_args
        (
            load_gate_consumer,
            load_beta_consumer,
            cg0_shared_acc_consumer,
            a_inv_ready_producer,
            qk_ready_producer,
        ) = pipeline_args
        _, _ = work_args

        # ------------------------------------------------------------------
        # Preamble: identical to compute_group_0
        # ------------------------------------------------------------------
        num_threads_cg0 = self.threads_per_warp * len(self.compute_group_0_warp_ids)
        cg0_tidx = tidx % num_threads_cg0

        tAcc_shape = tiled_mma_qk.partition_shape_C(
            (self.mma_tiler_qk[0], self.mma_tiler_qk[1])
        )
        tAcc_wo_stages = tiled_mma_qk.make_fragment_C(tAcc_shape)
        tAcc = cute.make_tensor(
            tAcc_wo_stages.iterator,
            cute.flat_product(
                tAcc_wo_stages.layout,
                cute.make_layout((self.tmem_cg0_shared_acc_stages,), stride=(1,)),
            ),
        )
        tStS_staged = cute.make_tensor(
            tmem_ptr + self.tmem_cg0_shared_acc_offset, tAcc.layout
        )
        tStS_staged_mn_view = utils.gemm.sm100.transform_partitioned_tensor_layout(
            tStS_staged
        )
        cS = cute.make_identity_tensor((self.mma_tiler_qk[0], self.mma_tiler_qk[1]))
        tStS_for_t2r = tStS_staged[(None, None), 0, 0, 0]
        atom_shared_t2r = cute.make_copy_atom(
            tcgen05.copy.Ld16x32bx2Op(tcgen05.copy.Repetition(16)), self.acc_dtype
        )
        tiled_shared_t2r = tcgen05.make_tmem_copy(atom_shared_t2r, tStS_for_t2r)
        thr_shared_t2r = tiled_shared_t2r.get_slice(cg0_tidx)

        tTR_tStS = thr_shared_t2r.partition_S(tStS_staged_mn_view)
        tTR_tScS = thr_shared_t2r.partition_D(cS)

        atom_ainv_r2s = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            self.io_dtype,
            num_bits_per_copy=128,
        )
        tiled_ainv_r2s = cute.make_tiled_copy_D(atom_ainv_r2s, tiled_shared_t2r)
        if cutlass.const_expr(self.inverse_dtype == self.io_dtype):
            sAinvCal_mn_view = utils.gemm.sm100.transform_partitioned_tensor_layout(
                sAinvCal
            )
            tiled_ainv_cal_r2s = tiled_ainv_r2s
            tCsAICal = tiled_ainv_cal_r2s.get_slice(cg0_tidx).partition_D(
                sAinvCal_mn_view
            )
        else:
            atom_ainv_cal_r2s = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                self.inverse_dtype,
                num_bits_per_copy=128,
            )
            tiled_ainv_cal_r2s = cute.make_tiled_copy_D(
                atom_ainv_cal_r2s, tiled_shared_t2r
            )
            sAinvCal_mn_view = utils.gemm.sm100.transform_partitioned_tensor_layout(
                sAinvCal
            )
            tCsAICal = tiled_ainv_cal_r2s.get_slice(cg0_tidx).partition_D(
                sAinvCal_mn_view
            )

        atom_qk_r2s = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            self.io_dtype,
            num_bits_per_copy=128,
        )
        tiled_qk_r2s = cute.make_tiled_copy_D(atom_qk_r2s, tiled_shared_t2r)
        sQk_mn_view = utils.gemm.sm100.transform_partitioned_tensor_layout(sQk)
        tCsQK = tiled_qk_r2s.get_slice(cg0_tidx).partition_D(sQk_mn_view)
        # ------------------------------------------------------------------
        # Step 1a: T-pairwise for sub-chunk 0
        # ------------------------------------------------------------------
        gate0_handle = load_gate_consumer.wait_and_advance()
        sCumsumlog0 = sCumsumlog[None, 0, gate0_handle.index]
        row_coord = tTR_tScS[0][0]
        row_cumsumlog0 = sCumsumlog0[row_coord]
        tGrCumsumlog_0 = cute.make_rmem_tensor_like(tTR_tScS, self.acc_dtype)
        gate1_handle = load_gate_consumer.wait_and_advance()
        sCumsumlog1 = sCumsumlog[None, 0, gate1_handle.index]
        row_cumsumlog1 = sCumsumlog1[row_coord]
        tGrCumsumlog_1 = cute.make_rmem_tensor_like(tTR_tScS, self.acc_dtype)

        # The triangular predicate is identical for both chunks in the pair.
        # Compute the two named register fragments together so the predicate
        # and element traversal are emitted once without dynamic RMEM indexing.
        for k in cutlass.range_constexpr(cute.size(tTR_tScS)):
            coord = tTR_tScS[k]
            is_lower = row_coord >= coord[1]
            tGrCumsumlog_0[k] = (
                cute.math.exp2(
                    row_cumsumlog0 - sCumsumlog0[coord[1]],
                    fastmath=True,
                )
                if is_lower
                else 0.0
            )
            tGrCumsumlog_1[k] = (
                cute.math.exp2(
                    row_cumsumlog1 - sCumsumlog1[coord[1]],
                    fastmath=True,
                )
                if is_lower
                else 0.0
            )
        gate0_handle.release()
        gate1_handle.release()

        beta0_handle = load_beta_consumer.wait_and_advance()
        tGrBeta_0 = sBeta[tTR_tScS[0][0], 0, beta0_handle.index]
        beta1_handle = load_beta_consumer.wait_and_advance()
        tGrBeta_1 = sBeta[tTR_tScS[0][0], 0, beta1_handle.index]
        # ------------------------------------------------------------------
        # Step 2: kk_epi0 + kk_epi1
        # Consume both KK accumulators first so their inverse can overlap the
        # following QK0/QK1 MMA issues in the two shared-acc stages.
        # ------------------------------------------------------------------
        ainv0_handle = a_inv_ready_producer.acquire_and_advance()

        tKKrKK = cute.make_rmem_tensor_like(tTR_tScS, self.acc_dtype)
        tKKrKK_out_cal = cute.make_rmem_tensor_like(tKKrKK, self.inverse_dtype)
        tCrAICal = tiled_ainv_cal_r2s.retile(tKKrKK_out_cal)
        kk0_handle = cg0_shared_acc_consumer.wait_and_advance()
        for sub in cutlass.range(tKKrKK.shape[2]):
            cute.copy(
                tiled_shared_t2r,
                tTR_tStS[None, 0, sub, kk0_handle.index],
                tKKrKK[None, 0, sub],
            )
        cute.arch.fence_view_async_tmem_load()
        kk0_handle.release()
        for sub in cutlass.range(tKKrKK.shape[2]):
            self._scale_convert_shared_acc_fragment(
                tKKrKK,
                tGrCumsumlog_0,
                tGrBeta_0,
                tKKrKK_out_cal,
                self.inverse_dtype,
                sub,
            )
            cute.copy(
                tiled_ainv_cal_r2s,
                tCrAICal[None, 0, sub],
                tCsAICal[None, 0, sub, ainv0_handle.index],
            )

        ainv1_handle = a_inv_ready_producer.acquire_and_advance()
        kk1_handle = cg0_shared_acc_consumer.wait_and_advance()
        for sub in cutlass.range(tKKrKK.shape[2]):
            cute.copy(
                tiled_shared_t2r,
                tTR_tStS[None, 0, sub, kk1_handle.index],
                tKKrKK[None, 0, sub],
            )
        cute.arch.fence_view_async_tmem_load()
        kk1_handle.release()
        for sub in cutlass.range(tKKrKK.shape[2]):
            self._scale_convert_shared_acc_fragment(
                tKKrKK,
                tGrCumsumlog_1,
                tGrBeta_1,
                tKKrKK_out_cal,
                self.inverse_dtype,
                sub,
            )
            cute.copy(
                tiled_ainv_cal_r2s,
                tCrAICal[None, 0, sub],
                tCsAICal[None, 0, sub, ainv1_handle.index],
            )

        self._partial_pair_inverse(tidx, sAinvCal, ainv0_handle, ainv1_handle)
        self._finish_pair_inverse(
            tidx,
            (sBeta, sAinv, sAinvCal),
            (tiled_shared_t2r, tTR_tScS),
            (ainv0_handle, ainv1_handle, beta0_handle, beta1_handle),
        )

        qk0_ready_handle = qk_ready_producer.acquire_and_advance()
        qk0_handle = cg0_shared_acc_consumer.wait_and_advance()
        tQKrQK = cute.make_rmem_tensor_like(tTR_tScS, self.acc_dtype)
        tQKrQK_out = cute.make_rmem_tensor_like(tQKrQK, self.io_dtype)
        tCrQK = tiled_qk_r2s.retile(tQKrQK_out)
        for sub in cutlass.range(tQKrQK.shape[2]):
            cute.copy(
                tiled_shared_t2r,
                tTR_tStS[None, 0, sub, qk0_handle.index],
                tQKrQK[None, 0, sub],
            )
            self._scale_convert_shared_acc_fragment(
                tQKrQK, tGrCumsumlog_0, scale, tQKrQK_out, self.io_dtype, sub
            )
            cute.copy(
                tiled_qk_r2s,
                tCrQK[None, 0, sub],
                tCsQK[None, 0, sub, qk0_ready_handle.index],
            )
        cute.arch.fence_view_async_shared()
        cute.arch.fence_view_async_tmem_load()
        qk0_handle.release()
        qk0_ready_handle.commit()

        # ------------------------------------------------------------------
        # Step 3: qk_epi1
        # ------------------------------------------------------------------
        qk1_ready_handle = qk_ready_producer.acquire_and_advance()
        qk1_handle = cg0_shared_acc_consumer.wait_and_advance()

        for sub in cutlass.range(tQKrQK.shape[2]):
            cute.copy(
                tiled_shared_t2r,
                tTR_tStS[None, 0, sub, qk1_handle.index],
                tQKrQK[None, 0, sub],
            )
            self._scale_convert_shared_acc_fragment(
                tQKrQK, tGrCumsumlog_1, scale, tQKrQK_out, self.io_dtype, sub
            )
            cute.copy(
                tiled_qk_r2s,
                tCrQK[None, 0, sub],
                tCsQK[None, 0, sub, qk1_ready_handle.index],
            )
        cute.arch.fence_view_async_shared()
        cute.arch.fence_view_async_tmem_load()
        qk1_handle.release()
        qk1_ready_handle.commit()

        return (
            load_gate_consumer,
            load_beta_consumer,
            cg0_shared_acc_consumer,
            a_inv_ready_producer,
            qk_ready_producer,
        )

    @cute.jit
    def _finish_pair_inverse(
        self,
        tidx: cutlass.Int32,
        smem_args: tuple,
        copy_args: tuple,
        handle_args: tuple,
    ):
        """Invert and publish two prepared A-inverse stages in parallel."""
        sBeta, sAinv, sAinvCal = smem_args
        tiled_shared_t2r, tTR_tScS = copy_args
        ainv0_handle, ainv1_handle, beta0_handle, beta1_handle = handle_args

        num_threads_cg0 = self.threads_per_warp * len(self.compute_group_0_warp_ids)
        cg0_tidx = tidx % num_threads_cg0
        warp_id = cg0_tidx // 32
        lane_id = cg0_tidx % 32

        sAinv_mn_view = utils.gemm.sm100.transform_partitioned_tensor_layout(sAinv)
        sAinvCal_mn_view = utils.gemm.sm100.transform_partitioned_tensor_layout(
            sAinvCal
        )
        inverse_group = warp_id // 2
        inverse_local_warp = warp_id % 2
        inverse_stage = ainv0_handle.index
        if inverse_group == 1:
            inverse_stage = ainv1_handle.index
        sAWork = sAinvCal_mn_view[None, None, inverse_stage]

        # Resume after the partial inverse: 16x16 -> 32x32 -> 64x64.
        sM_32x32 = cute.flat_divide(sAWork, (32, 32))
        self._blockwise_diagonal_16x16_to_32x32(
            sM_32x32[None, None, inverse_local_warp, inverse_local_warp], lane_id
        )
        self.inverse_barrier.arrive_and_wait()
        sM_64x64 = cute.flat_divide(sAWork, (64, 64))
        self._blockwise_diagonal_32x32_to_64x64(
            sM_64x64[None, None, 0, 0], inverse_local_warp, lane_id
        )
        self.inverse_barrier.arrive_and_wait()

        # Apply beta column scaling and publish both stages to the MMA warp.
        atom_ainv_s2r = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), self.io_dtype, num_bits_per_copy=128
        )
        tiled_ainv_s2r = cute.make_tiled_copy_D(atom_ainv_s2r, tiled_shared_t2r)
        thr_ainv_s2r = tiled_ainv_s2r.get_slice(cg0_tidx)
        if cutlass.const_expr(self.inverse_dtype == self.io_dtype):
            tiled_ainv_cal_s2r = tiled_ainv_s2r
            thr_ainv_cal_s2r = thr_ainv_s2r
        else:
            atom_ainv_cal_s2r = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                self.inverse_dtype,
                num_bits_per_copy=128,
            )
            tiled_ainv_cal_s2r = cute.make_tiled_copy_D(
                atom_ainv_cal_s2r, tiled_shared_t2r
            )
            thr_ainv_cal_s2r = tiled_ainv_cal_s2r.get_slice(cg0_tidx)
        tKKrBeta = cute.make_rmem_tensor_like(tTR_tScS, self.acc_dtype)

        tCsAI0 = thr_ainv_s2r.partition_S(sAinv_mn_view)[
            None, None, None, ainv0_handle.index
        ]
        tCsAI0Cal = thr_ainv_cal_s2r.partition_S(sAinvCal_mn_view)[
            None, None, None, ainv0_handle.index
        ]
        tCrAI0 = cute.make_rmem_tensor_like(tCsAI0, self.io_dtype)
        tCrAI0Acc = cute.make_rmem_tensor_like(tCrAI0, self.acc_dtype)
        tCrAI0Cal = cute.make_rmem_tensor_like(tCsAI0Cal, self.inverse_dtype)
        for k in cutlass.range(cute.size(tTR_tScS)):
            coord = tTR_tScS[k]
            tKKrBeta[k] = sBeta[coord[1], 0, beta0_handle.index]
        cute.copy(tiled_ainv_cal_s2r, tCsAI0Cal, tCrAI0Cal)
        self._apply_beta_upconvert_ainv(tCrAI0Cal, tKKrBeta, tCrAI0Acc)
        tCrAI0.store(tCrAI0Acc.load().to(self.io_dtype))
        cute.copy(tiled_ainv_s2r, tCrAI0, tCsAI0)
        cute.arch.fence_view_async_shared()
        ainv0_handle.commit()
        beta0_handle.release()

        tCsAI1 = thr_ainv_s2r.partition_S(sAinv_mn_view)[
            None, None, None, ainv1_handle.index
        ]
        tCsAI1Cal = thr_ainv_cal_s2r.partition_S(sAinvCal_mn_view)[
            None, None, None, ainv1_handle.index
        ]
        tCrAI1 = cute.make_rmem_tensor_like(tCsAI1, self.io_dtype)
        tCrAI1Acc = cute.make_rmem_tensor_like(tCrAI1, self.acc_dtype)
        tCrAI1Cal = cute.make_rmem_tensor_like(tCsAI1Cal, self.inverse_dtype)
        for k in cutlass.range(cute.size(tTR_tScS)):
            coord = tTR_tScS[k]
            tKKrBeta[k] = sBeta[coord[1], 0, beta1_handle.index]
        cute.copy(tiled_ainv_cal_s2r, tCsAI1Cal, tCrAI1Cal)
        self._apply_beta_upconvert_ainv(tCrAI1Cal, tKKrBeta, tCrAI1Acc)
        tCrAI1.store(tCrAI1Acc.load().to(self.io_dtype))
        cute.copy(tiled_ainv_s2r, tCrAI1, tCsAI1)
        cute.arch.fence_view_async_shared()
        ainv1_handle.commit()
        beta1_handle.release()

    @cute.jit
    def _load_initial_state(
        self,
        tidx,
        mS_init,
        mS_indices,
        head_idx,
        batch_idx,
        tmem_ptr,
        tiled_mma_kv,
        kv_acc_producer,
    ) -> pipeline.PipelineProducer:
        """Load S_init from GMEM into state TMEM (fp32).

        Two steps:
          1. GMEM fp32 -> registers
          2. registers -> state TMEM (fp32), signal kv_acc so MMA can start GEMM 7
        """
        num_threads_cg1 = self.threads_per_warp * len(self.compute_group_1_warp_ids)
        cg1_tidx = tidx % num_threads_cg1

        # Build state TMEM store copy (registers -> state TMEM)
        state_acc_shape = tiled_mma_kv.partition_shape_C(
            (self.mma_tiler_kv[0], self.mma_tiler_kv[1])
        )
        tCtState_fake = tiled_mma_kv.make_fragment_C(
            cute.append(state_acc_shape, self.tmem_kv_acc_stages)
        )
        tCtState = cute.make_tensor(
            tmem_ptr + self.tmem_state_offset, tCtState_fake.layout
        )
        tCtState_mn_view = utils.gemm.sm100.transform_partitioned_tensor_layout(
            tCtState
        )
        state_r2t_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(32)), self.acc_dtype
        )
        cState = cute.make_identity_tensor((self.mma_tiler_kv[0], self.mma_tiler_kv[1]))
        tCtState_for_r2t = tCtState[(None, None), 0, 0, 0]
        tiled_state_r2t = tcgen05.make_tmem_copy(state_r2t_atom, tCtState_for_r2t)
        thr_state_r2t = tiled_state_r2t.get_slice(cg1_tidx)
        tRT_tCtState = thr_state_r2t.partition_D(tCtState_mn_view)
        tRT_tCcState = thr_state_r2t.partition_S(cState)
        tRT_tCrState = cute.make_rmem_tensor_like(tRT_tCcState, self.acc_dtype)
        tGR_tCrState = cute.make_rmem_tensor_like(tRT_tCcState, self.state_dtype)

        if cutlass.const_expr(mS_indices is not None):
            state_row = cutlass.Int32(mS_indices[batch_idx])
        else:
            state_row = batch_idx
        gS_init = cute.flat_divide(
            mS_init[None, None, head_idx, state_row],
            (self.mma_tiler_kv[0], self.mma_tiler_kv[1]),
        )[None, None, 0, 0]
        tGR_tCgState = thr_state_r2t.partition_S(gS_init)
        kv_acc_handle = kv_acc_producer.acquire_and_advance()
        for sub in cutlass.range(tGR_tCrState.shape[2]):
            # 1. Load S_init state_dtype GMEM -> state_dtype registers
            cute.autovec_copy(
                tGR_tCgState[None, 0, sub],
                tGR_tCrState[None, 0, sub],
                l1c_evict_priority=self.state_load_l1c_evict_priority,
            )
            if cutlass.const_expr(self.acc_dtype != self.state_dtype):
                tRT_tCrState[None, 0, sub].store(
                    tGR_tCrState[None, 0, sub].load().to(self.acc_dtype)
                )
            else:
                tRT_tCrState = tGR_tCrState

            # 2. fp32 registers -> state TMEM; signal kv_acc (GEMM 7 accumulates dS on top)
            cute.copy(
                tiled_state_r2t,
                tRT_tCrState[None, 0, sub],
                tRT_tCtState[None, 0, sub, kv_acc_handle.index],
            )
        cute.arch.fence_view_async_tmem_store()

        # Manually sync before committing - CG1 is not the MMA warp so uses mbarrier_arrive.
        self.init_state_store_barrier.arrive_and_wait()
        if cg1_tidx == 0:
            cute.arch.mbarrier_arrive(kv_acc_handle.barrier)

        return kv_acc_producer

    @cute.jit
    def _scale_convert_shared_acc_fragment(
        self, frag, tGr, scalar, out_frag, out_dtype, sub
    ):
        """Packed f32x2 variant of the base-class hook."""
        num = cute.size(tGr.shape[0])
        if cutlass.const_expr(num % 2 == 0):
            s = cutlass.Float32(scalar)
            for k in cutlass.range_constexpr(0, num, 2):
                m0, m1 = cute.arch.mul_packed_f32x2(
                    (frag[k, 0, sub], frag[k + 1, 0, sub]),
                    (tGr[k, 0, sub], tGr[k + 1, 0, sub]),
                )
                f0, f1 = cute.arch.mul_packed_f32x2((m0, m1), (s, s))
                frag[k, 0, sub] = f0
                frag[k + 1, 0, sub] = f1
            out_frag[None, 0, sub].store(frag[None, 0, sub].load().to(out_dtype))
        else:
            for k in cutlass.range(
                cute.size(tGr.shape[0]), vectorize=True, unroll_full=True
            ):
                frag[k, 0, sub] = frag[k, 0, sub] * tGr[k, 0, sub] * scalar
            out_frag[None, 0, sub].store(frag[None, 0, sub].load().to(out_dtype))

    @cute.jit
    def _apply_beta_upconvert_ainv(self, tCrAICal, tKKrBeta, tCrAIAcc):
        """Fuse the half->f32 up-convert with the beta multiply in one packed FMA."""
        num = cute.size(tCrAIAcc)
        if cutlass.const_expr(
            self.inverse_dtype in (cutlass.Float16, cutlass.BFloat16) and num % 2 == 0
        ):
            zero = cutlass.Float32(0.0)
            for k in cutlass.range_constexpr(0, num, 2):
                if cutlass.const_expr(self.inverse_dtype == cutlass.Float16):
                    p0, p1 = cute.arch.fma_packed_f32x2_f16x2_f32x2_f32x2(
                        (tCrAICal[k], tCrAICal[k + 1]),
                        (tKKrBeta[k], tKKrBeta[k + 1]),
                        (zero, zero),
                    )
                else:
                    p0, p1 = cute.arch.fma_packed_f32x2_bf16x2_f32x2_f32x2(
                        (tCrAICal[k], tCrAICal[k + 1]),
                        (tKKrBeta[k], tKKrBeta[k + 1]),
                        (zero, zero),
                    )
                tCrAIAcc[k] = p0
                tCrAIAcc[k + 1] = p1
        else:
            tCrAIAcc.store(tCrAICal.load().to(self.acc_dtype))
            for k in cutlass.range(
                cute.size(tCrAIAcc), vectorize=True, unroll_full=True
            ):
                tCrAIAcc[k] = tCrAIAcc[k] * tKKrBeta[k]


_installed = False


def install() -> bool:
    """Make FlashInfer's non-CP GDN prefill launcher build the SM107 class (after the #8854 install)."""
    global _installed
    if _installed:
        return True
    _fixed.install()
    stock_source_files = _fi_prefill._kernel_source_files
    _fi_prefill.GatedDeltaNetChunkedKernel = GatedDeltaNetChunkedKernelSm107
    _fi_prefill._CUTE_DSL_MODULE = _CUTE_DSL_MODULE
    _fi_prefill._kernel_source_files = lambda: (*stock_source_files(), __file__)
    _fi_prefill._get_compiled_cache.cache_clear()
    # SGLANG_ENABLE_GDN_PREFILL_SPARSE_CHECKPOINTS' non-CP kernel: its two store methods on this class.
    from sglang.kernels.ops.mamba import gdn_prefill_ckpt_targets as _ckt

    stock = _ckt.GatedDeltaNetChunkedCheckpointTargetsKernel
    _ckt.GatedDeltaNetChunkedCheckpointTargetsKernel = type(
        "GatedDeltaNetChunkedCheckpointTargetsKernelSm107",
        (GatedDeltaNetChunkedKernelSm107,),
        {name: stock.__dict__[name] for name in ("_store_final_state", "compute_group_1_chunk")},
    )
    stock_ckt_files = _ckt._kernel_source_files
    _ckt._CUTE_DSL_MODULE = "sglang_gdn_prefill_ckpt_targets_sm107"
    _ckt._kernel_source_files = lambda: (*stock_ckt_files(), __file__)
    _ckt._get_compiled_cache.cache_clear()
    _installed = True
    _logger.info("SGLANG_GDN_PREFILL_SM107: FlashInfer non-CP GDN prefill built as GatedDeltaNetChunkedKernelSm107 (%s)", __file__)
    return True
