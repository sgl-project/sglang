# L42: vendored from TensorRT-LLM 1.4.0rc5 (Apache-2.0)
# tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/ops/hc/
#   qwen4_exp_hc_decode_tc_first__decode.py
# Changes: imports (vendored pipeline, stock make_ptr), PDL switch SGLANG_Q38_HC_TC_PDL, optional raw-logit inject
# output (inject_logit) and caller-provided outputs; the OpWrapper class is dropped.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hyper-connection mixer first half at decode row counts (1..256 rows) as one
tcgen05 split-K GEMM: the first projection `normed @ [down; block_inject]^T`
with the SiLU and injection activations in its epilogue, so neither the fp32
logits nor a split-K reduce kernel nor `qwen4_exp_hc_lowrank_act` exists.

The hyper-connection is replicated on every rank, so its shapes are the checkpoint's at
every member (tp4, tep4, dep4); only the rows move.

Tier 6 (CuTe DSL). One CTA computes one
`[128 rows, BN columns]` partial over `K / KS` of the 10240-wide stream (grid z
is the 128-row M tile): a TMA warp streams the normed rows (rows past `T`
zero-filled by TMA, never read)
and the weight rows (only the `n_cols` real ones; the load-time zero padding
to 384 rows is never read), one MMA warp accumulates in tensor memory, four
epilogue warps move the fp32 partial into shared memory. The `KS` CTAs of one
column tile form a thread-block cluster; after a cluster barrier each CTA sums
a slice of the tile's `KS` partials out of its peers' shared memory (DSMEM) in
a fixed order (deterministic) and writes the activations.

Launched with programmatic dependent launch: the weight stages stream before
the grid-dependency wait (the producer, `qwen4_exp_hc_inject_norm`, releases
dependents at its start), and this kernel releases its own consumer
(`qwen4_exp_hc_up_gate_mean(_fp4)`) at once so that it prefetches its weight.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import torch
import torch.nn.functional as F
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

import os

try:  # TRT-LLM's copy (pipeline_init_wait relaxed to a fence); stock CuTe DSL otherwise
    from sglang.kernels.ops.gemm.mid_rows.custom_pipeline import PipelineTmaUmma, PipelineUmmaAsync
except ImportError:
    from cutlass.pipeline import PipelineTmaUmma, PipelineUmmaAsync
if os.environ.get("SGLANG_Q38_HC_TRT_PTR", "1") == "1":
    from sglang.srt.layers.q38_dp.cute_ptr import make_ptr
else:
    from cutlass.cute.runtime import make_ptr

#: Largest row count this entry is certified for: two 128-row MMA tiles. HCDEP
#: (SGLANG_Q38_HC_TC_MAX_ROWS=384): three tiles on the 8-way split, for DP ranks at 65..96 requests.
MAX_ROWS = 384 if os.environ.get("SGLANG_Q38_HC_TC_MAX_ROWS", "256") == "384" else 256

#: Programmatic dependent launch (sm_90+), off with TRTLLM_ENABLE_PDL=0. Without it
#: the grid-dependency wait and the dependents trigger are no-ops.
_PDL = os.environ.get("SGLANG_Q38_HC_TC_PDL", "1") == "1"


def _asm(ret, args, text, constraints, loc, ip, side_effects=False):
    return llvm.inline_asm(
        ret,
        [a.ir_value(loc=loc, ip=ip) for a in args],
        text,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mapa(addr, rank, *, loc=None, ip=None):
    """This CTA's shared-memory address `addr` in cluster CTA `rank`'s window."""
    return cutlass.Int32(
        _asm(
            T.i32(),
            [cutlass.Int32(addr), cutlass.Int32(rank)],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _ld_dsmem_f32(addr, *, loc=None, ip=None):
    """`ld.shared::cluster.f32`; volatile so it stays behind the cluster barrier."""
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Int32(addr)],
            "ld.shared::cluster.f32 $0, [$1];",
            "=f,r",
            loc,
            ip,
            side_effects=True,
        )
    )


class HcDecodeTcFirstKernel:
    """`low[t, n] = silu(L[t, n] / C)` for `n < R` and, with `with_inject`,
    `inject[t, j] = 2 * sigmoid(L[t, R + j] / C)`, where `L = A @ B^T`,
    `A = normed [T, K]`, `B = weight rows [0, n_cols)` of `[>= n_cols, K]`.

    Compile-time: `bn` (MMA N, a multiple of 16), `ks` (K split = cluster
    size), `hc`, `rank`, `n_cols`, `k`, `with_inject`. Runtime: the row count
    (one grid-z M tile per 128 rows) and the pointers.
    """

    def __init__(self, bn, ks, hc, rank, n_cols, k, with_inject, epi_cols=16, inject_logit=False):
        self.inject_logit = inject_logit
        assert bn % epi_cols == 0 and bn % 16 == 0 and 16 <= bn <= 256
        assert k % (64 * ks) == 0, "K must split into 64-wide tiles per CTA"
        self.bn, self.ks, self.hc, self.rank, self.n_cols, self.k = bn, ks, hc, rank, n_cols, k
        self.with_inject = with_inject
        self.n_tiles = (n_cols + bn - 1) // bn
        self.acc_dtype = cutlass.Float32
        self.io_dtype = cutlass.BFloat16
        self.mma_tiler = (128, bn, 1)
        self.epi_cols = epi_cols
        self.cta_group = tcgen05.CtaGroup.ONE
        # The MMA itself is single-CTA: no multicast; the launch cluster is along K only.
        self.cluster_shape_mn = (1, 1)
        self.epilogue_warp_id = (0, 1, 2, 3)
        self.mma_warp_id = 4
        self.tma_warp_id = 5
        self.threads_per_cta = 32 * 6
        self.epilog_sync_bar_id = 1
        self.tmem_alloc_sync_bar_id = 2
        self.num_acc_stage = 1
        # Flat elements of one column tile each CTA reduces, at most, per epilogue thread.
        per_cta = (128 * bn + ks - 1) // ks
        self.red_iters = (per_cta + self.threads_per_cta - 1) // self.threads_per_cta

    def _setup(self, a_major, b_major):
        tiled_mma = utils.sm100.make_trivial_tiled_mma(
            self.io_dtype, a_major, b_major, self.acc_dtype, self.cta_group, self.mma_tiler[:2]
        )
        inst_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        self.mma_tiler = (self.mma_tiler[0], self.mma_tiler[1], inst_k * 4)
        self.cta_tile_shape_mnk = self.mma_tiler
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma.thr_id.shape,)
        )
        self.epi_tile = (self.mma_tiler[0], self.epi_cols)
        a_one = utils.sm100.make_smem_layout_a(tiled_mma, self.mma_tiler, self.io_dtype, 1)
        b_one = utils.sm100.make_smem_layout_b(tiled_mma, self.mma_tiler, self.io_dtype, 1)
        ab_bytes = cute.size_in_bytes(self.io_dtype, a_one) + cute.size_in_bytes(
            self.io_dtype, b_one
        )
        smem_capacity = utils.get_smem_capacity_in_bytes()
        self.k_tiles = self.k // self.mma_tiler[2] // self.ks
        # The fp32 partial, one padded row per accumulator row (conflict-free row stores).
        self.p_stride = self.bn + 1
        p_bytes = 128 * self.p_stride * 4
        self.num_ab_stage = max(2, min(self.k_tiles, (smem_capacity - 2048 - p_bytes) // ab_bytes))
        self.n_pre = min(self.num_ab_stage, self.k_tiles)
        self.a_smem_layout_staged = utils.sm100.make_smem_layout_a(
            tiled_mma, self.mma_tiler, self.io_dtype, self.num_ab_stage
        )
        self.b_smem_layout_staged = utils.sm100.make_smem_layout_b(
            tiled_mma, self.mma_tiler, self.io_dtype, self.num_ab_stage
        )
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        acc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))
        self.num_tmem_alloc_cols = utils.get_num_tmem_alloc_cols(acc_fake, arch="sm_100")
        return tiled_mma

    @cute.jit
    def __call__(
        self,
        m: cutlass.Int32,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        low_t: cute.Tensor,
        inj_ptr: cute.Pointer,
        stream: cuda.CUstream,
    ):
        k, ks = self.k, self.ks
        a = cute.make_tensor(a_ptr, cute.make_layout((m, k, 1), stride=(k, 1, 0)))
        b = cute.make_tensor(b_ptr, cute.make_layout((self.n_cols, k, 1), stride=(k, 1, 0)))
        # `low` arrives as a tensor (the TVM-FFI entry takes its stream from a GPU tensor).
        low = cute.make_tensor(
            low_t.iterator, cute.make_layout((m, self.rank), stride=(self.rank, 1))
        )
        inj = cute.make_tensor(inj_ptr, cute.make_layout((m, self.hc), stride=(self.hc, 1)))
        k_major = utils.LayoutEnum.ROW_MAJOR.mma_major_mode()
        tiled_mma = self._setup(k_major, k_major)

        a_op = utils.sm100.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
        a_smem = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, a, a_smem, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )
        b_op = utils.sm100.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, tiled_mma.thr_id)
        b_smem = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, b, b_smem, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )
        self.num_tma_load_bytes = cute.size_in_bytes(self.io_dtype, a_smem) + cute.size_in_bytes(
            self.io_dtype, b_smem
        )
        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_a,
            tma_atom_b,
            tma_b,
            low,
            inj,
            m,
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.epi_tile,
        ).launch(
            grid=[ks, self.n_tiles, (m + 127) // 128],
            block=[self.threads_per_cta, 1, 1],
            cluster=[ks, 1, 1],
            stream=stream,
            use_pdl=_PDL,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        mLow: cute.Tensor,
        mInj: cute.Tensor,
        m: cutlass.Int32,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        epi_tile: cute.Tile,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        # The consumer (the up projection, launched with programmatic dependent launch)
        # may start at once: it streams its own static weight, then waits for this grid.
        cute.arch.griddepcontrol_launch_dependents()
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, bidz = cute.arch.block_idx()
        kr = bidx  # K slice == rank in the (KS, 1, 1) cluster
        nt = bidy  # column tile
        mt = bidz  # 128-row M tile

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage * 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        ab_producer, ab_consumer = PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
        ).make_participants()
        acc_pipeline = PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, len(self.epilogue_warp_id)
            ),
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=self.tmem_alloc_sync_bar_id,
            num_threads=32 * len((self.mma_warp_id, *self.epilogue_warp_id)),
        )
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.epilogue_warp_id[0],
            is_two_cta=False,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )
        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)

        sA = smem.allocate_tensor(
            element_type=self.io_dtype,
            layout=a_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=a_smem_layout_staged.inner,
        )
        sB = smem.allocate_tensor(
            element_type=self.io_dtype,
            layout=b_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=b_smem_layout_staged.inner,
        )
        sP = smem.allocate_tensor(
            element_type=self.acc_dtype,
            layout=cute.make_layout((128, self.bn), stride=(self.p_stride, 1)),
            byte_alignment=16,
        )

        gA_mkl = cute.local_tile(
            mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        gB_nkl = cute.local_tile(
            mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
        )
        k0 = kr * self.k_tiles

        thr_mma = tiled_mma.get_slice(0)
        tCgA = thr_mma.partition_A(gA_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            0,
            cute.make_layout(1),
            cute.group_modes(sA, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            0,
            cute.make_layout(1),
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)

        if warp_idx == self.tma_warp_id:
            tAgA_slice = tAgA[(None, mt, None, 0)]
            tBgB_slice = tBgB[(None, nt, None, 0)]
            ab_producer.reset()
            # The weight does not depend on the previous kernel: the first stages' weight
            # tiles stream before the grid-dependency wait (programmatic dependent
            # launch), the normed rows -- the previous kernel's output -- after it.
            pre = []
            for kk in cutlass.range_constexpr(self.n_pre):
                handle = ab_producer.acquire_and_advance()
                cute.copy(
                    tma_atom_b,
                    tBgB_slice[(None, k0 + kk)],
                    tBsB[(None, handle.index)],
                    tma_bar_ptr=handle.barrier,
                )
                pre.append(handle)
            cute.arch.griddepcontrol_wait()
            for kk in cutlass.range_constexpr(self.n_pre):
                handle = pre[kk]
                cute.copy(
                    tma_atom_a,
                    tAgA_slice[(None, k0 + kk)],
                    tAsA[(None, handle.index)],
                    tma_bar_ptr=handle.barrier,
                )
            for k_tile in cutlass.range(self.n_pre, self.k_tiles, 1, unroll=1):
                handle = ab_producer.acquire_and_advance()
                cute.copy(
                    tma_atom_a,
                    tAgA_slice[(None, k0 + k_tile)],
                    tAsA[(None, handle.index)],
                    tma_bar_ptr=handle.barrier,
                )
                cute.copy(
                    tma_atom_b,
                    tBgB_slice[(None, k0 + k_tile)],
                    tBsB[(None, handle.index)],
                    tma_bar_ptr=handle.barrier,
                )
            ab_producer.tail()

        if warp_idx == self.mma_warp_id:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            acc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage
            )
            tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]
            ab_consumer.reset()
            peek = ab_consumer.try_wait()
            acc_pipeline.producer_acquire(acc_producer_state)
            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for k_tile in cutlass.range(0, self.k_tiles, 1, unroll=1):
                handle = ab_consumer.wait_and_advance(peek)
                num_kblocks = cute.size(tCrA, mode=[2])
                for kb in cutlass.range(num_kblocks, unroll_full=True):
                    kcrd = (None, None, kb, handle.index)
                    cute.gemm(tiled_mma, tCtAcc, tCrA[kcrd], tCrB[kcrd], tCtAcc)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                handle.release()
                peek = cutlass.Boolean(1)
                if handle.count + 1 < self.k_tiles:
                    peek = ab_consumer.try_wait()
            acc_pipeline.producer_commit(acc_producer_state)
            acc_producer_state.advance()
            acc_pipeline.producer_tail(acc_producer_state)

        if warp_idx < self.mma_warp_id:
            tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )
            copy_atom_t2r = utils.sm100.get_tmem_load_op(
                self.cta_tile_shape_mnk,
                utils.LayoutEnum.ROW_MAJOR,
                self.acc_dtype,
                self.acc_dtype,
                epi_tile,
                False,
            )
            tAcc_epi = cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], epi_tile)
            tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)])
            thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
            tTR_tAcc_base = thr_copy_t2r.partition_S(tAcc_epi)
            tTR_sP = thr_copy_t2r.partition_D(cute.flat_divide(sP, epi_tile))
            frag_shape = tTR_sP[(None, None, None, 0, 0)].shape
            tTR_rAcc = cute.make_rmem_tensor(frag_shape, self.acc_dtype)
            tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_consumer_state.index)]
            tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
            acc_pipeline.consumer_wait(acc_consumer_state)
            for sub in cutlass.range_constexpr(self.bn // self.epi_cols):
                cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, sub)], tTR_rAcc)
                cute.autovec_copy(tTR_rAcc, tTR_sP[(None, None, None, 0, sub)])
            with cute.arch.elect_one():
                acc_pipeline.consumer_release(acc_consumer_state)
            acc_consumer_state.advance()

            cute.arch.barrier(
                barrier_id=self.epilog_sync_bar_id,
                number_of_threads=32 * len(self.epilogue_warp_id),
            )
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)

        # Release / acquire at cluster scope, every thread of every CTA: after it, each
        # CTA reads all `KS` partials of its column tile out of its peers' shared memory.
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()

        # This CTA's share of the tile's `rows * BN` outputs (`rows` of this M tile),
        # all 6 warps. Every load is issued before any sum (indices clamped in bounds,
        # so no branch separates them); the `KS` partials are summed in slice order
        # (deterministic).
        row0 = mt * 128
        total = cutlass.min(m - row0, 128) * self.bn
        per = (total + self.ks - 1) // self.ks
        base = kr * per
        nthr = self.threads_per_cta
        vals = cute.make_rmem_tensor((self.red_iters * self.ks,), self.acc_dtype)
        p_base = cutlass.Int32(sP.iterator.toint())
        peers = [_mapa(p_base, j) for j in range(self.ks)]
        for it in cutlass.range_constexpr(self.red_iters):
            fs = cutlass.min(base + tidx + it * nthr, total - 1)
            row = fs // self.bn
            col = fs - row * self.bn
            off = (row * self.p_stride + col) * 4
            for j in cutlass.range_constexpr(self.ks):
                vals[it * self.ks + j] = _ld_dsmem_f32(peers[j] + off)
        inv_hc = cutlass.Float32(1.0 / self.hc)
        for it in cutlass.range_constexpr(self.red_iters):
            local = tidx + it * nthr
            f = base + local
            if local < per and f < total:
                row = f // self.bn
                col = f - row * self.bn
                n = nt * self.bn + col
                acc = vals[it * self.ks]
                for j in cutlass.range_constexpr(1, self.ks):
                    acc = acc + vals[it * self.ks + j]
                z = acc * inv_hc
                sg = cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.math.exp(-z))
                if n < self.rank:
                    mLow[(row0 + row, n)] = (z * sg).to(self.io_dtype)
                if cutlass.const_expr(self.with_inject):
                    if n >= self.rank and n < self.rank + self.hc:
                        if cutlass.const_expr(self.inject_logit):
                            mInj[(row0 + row, n - self.rank)] = z.to(self.io_dtype)
                        else:
                            mInj[(row0 + row, n - self.rank)] = (cutlass.Float32(2.0) * sg).to(
                                self.io_dtype
                            )

        # No CTA may exit (releasing its shared memory) while a peer still reads it.
        cute.arch.cluster_arrive_relaxed()
        cute.arch.cluster_wait()


_COMPILED: dict = {}


def _launcher(bn, ks, hc, rank, n_cols, k, with_inject, ptrs, inject_logit=False):
    """Compile once per static configuration; the row count is a runtime argument
    and the TVM-FFI entry launches on the caller's current stream (graph-capturable).
    `ptrs` is `(normed, weight, low tensor, inject)`."""
    key = (bn, ks, hc, rank, n_cols, k, with_inject, inject_logit)
    fn = _COMPILED.get(key)
    if fn is None:
        kern = HcDecodeTcFirstKernel(bn, ks, hc, rank, n_cols, k, with_inject, inject_logit=inject_logit)
        gmem = cute.AddressSpace.gmem
        cptrs = [
            make_ptr(cutlass.BFloat16, ptrs[0], gmem, assumed_align=16),
            make_ptr(cutlass.BFloat16, ptrs[1], gmem, assumed_align=16),
            from_dlpack(ptrs[2], assumed_align=16).mark_layout_dynamic(leading_dim=1),
            make_ptr(cutlass.BFloat16, ptrs[3], gmem, assumed_align=2),
        ]
        fn = cute.compile(
            kern,
            MAX_ROWS,
            *cptrs,
            stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--opt-level 2 --enable-tvm-ffi",
        )
        _COMPILED[key] = fn
    return fn


def hc_decode_tc_first(normed, first, rank, hc_count, with_inject, bn, ks, inject_logit=False, low=None, inject=None):
    """Launch with an explicit tile (`bn` columns, `ks`-way K split). `first` is
    the `[K, >= n_cols]` transposed view of the row-major weight, as
    `cublas_mm(normed, first)` takes it. Returns `(low, inject)`."""
    rows, k = normed.shape
    n_cols = rank + (hc_count if with_inject else 0)
    dev, dt = normed.device, normed.dtype
    if low is None:
        low = torch.empty((rows, rank), dtype=dt, device=dev)
    if inject is None and with_inject:
        inject = torch.empty((rows, hc_count), dtype=dt, device=dev)
    if rows > 0:
        ptrs = (
            normed.data_ptr(),
            first.data_ptr(),
            low,
            (inject if with_inject else low).data_ptr(),
        )
        _launcher(bn, ks, hc_count, rank, n_cols, k, with_inject, ptrs, inject_logit)(rows, *ptrs)
    return low, inject


#: Tile `(BN, KS)` by row count: `BN` weight rows per CTA (48: 7 tiles cover the
#: 324 real rows of 336) and a `KS`-way K split, one cluster per column tile. One
#: M tile (<= 128 rows) runs 16-way (7 x 16 = 112 CTAs); two M tiles run 8-way, so
#: the grid (7 x 8 x 2 = 112 CTAs) stays one wave of one CTA an SM. Up to 4 rows the
#: split is 10-way (7 x 10 = 70 CTAs).
_TILES = ((4, (48, 10)), (128, (48, 16)), (MAX_ROWS, (48, 8)))
#: Every K split `_TILES` uses (16, 10, 8) divides K into 64-wide tiles per CTA when K
#: does by this.
_K_ALIGN = 64 * 80


def _tile(rows: int) -> tuple[int, int]:
    return next(t for hi, t in _TILES if rows <= hi)


def precompile(k: int, rank: int, hc_count: int, device) -> None:
    """Compile every `(tile, with_inject)` variant `Qwen4ExpHcDecodeTcFirst` can launch
    for a `[*, k]` stream, without launching: a variant first met by a serving step would
    stall it for the compile. Placeholder operands (the compile reads only their
    addresses and the `low` layout)."""
    normed = torch.empty((MAX_ROWS, k), dtype=torch.bfloat16, device=device)
    first = torch.empty((rank + hc_count, k), dtype=torch.bfloat16, device=device)
    low = torch.empty((MAX_ROWS, rank), dtype=torch.bfloat16, device=device)
    ptrs = (normed.data_ptr(), first.data_ptr(), low, low.data_ptr())
    for _, (bn, ks) in _TILES:
        for with_inject in (True, False):
            n_cols = rank + (hc_count if with_inject else 0)
            _launcher(bn, ks, hc_count, rank, n_cols, k, with_inject, ptrs)




_tc3_logged: set = set()


def tc_first(normed, w_cat, rank, hc_count, inject_logit=True, tile=None):
    """normed [T, K] bf16, w_cat [rank + hc, K] row-major. Returns (low [T, rank], inject [T, hc])."""
    bn, ks = tile if tile is not None else _tile(normed.shape[0])
    if normed.shape[0] > 256 and normed.shape[0] not in _tc3_logged:
        _tc3_logged.add(normed.shape[0])
        print(f"HCDEP_TC3_ENGAGED rows={normed.shape[0]} tile={bn}x{ks}", flush=True)
    return hc_decode_tc_first(normed, w_cat.t(), rank, hc_count, True, bn, ks, inject_logit=inject_logit)
