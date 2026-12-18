# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""R1C (STEPJ R1 fix c): probes and opt-in variants of the HC site's two kernels at 65..128 verify rows
(q38fn-rubin-solis r1c/README.md has the measurements; every path is opt-in through `hc_tm64`).

- TC first (`HcDecodeTcFirstR1cKernel`, push form): each K rank's slice holds ceil(tile rows / KS) rows instead of
  tm / KS fixed rows (the receiver retires the missing bytes with one `mbarrier.complete_tx`), and the reduce issues
  every peer load before the sums. Same partials in the same K-rank order, so each plan is bitwise its stock kernel:
  `K1_PLANS["x2"]` (TM64X2, 48x8, the served plan) and `K1_PLANS["t128"]` (48x16 tm128; Q2 vs x2). `rowsn` runs the
  stock rows-on-N kernel. `SGLANG_Q38_HC_R1C_K1_STAGES` caps the ring (probe).
- Up / gated mean, `HcUpGateMeanR1cKernel`: the 128-row `wide` kernel with the epilogue spread over all eight warps
  through a shared-memory copy of the accumulator (bitwise; slower as written). `HcUpGateMeanCapKernel`: the `wide`
  kernel with its ring cut to the K tiles it has (bitwise; 320 -> ~224 KB shared memory).
"""

from __future__ import annotations

import os

import cuda.bindings.driver as cuda  # noqa: F401
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import torch
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from sglang.kernels.ops.gemm.mid_rows import hc_decode_tc_first as _tc
from sglang.kernels.ops.gemm.mid_rows import hc_up_gate_mean as _ug
from sglang.kernels.ops.gemm.mid_rows.utils import make_ptr

_asm = _tc._asm


@dsl_user_op
def _mbar_complete_tx(addr, tx, *, loc=None, ip=None):
    """Retire `tx` expected bytes of this CTA's mbarrier phase (bytes that no copy will deliver)."""
    _asm(
        T.i32(),
        [cutlass.Int32(addr), cutlass.Int32(tx)],
        "{ mbarrier.complete_tx.shared::cta.b64 [$1], $2; mov.u32 $0, 0; }",
        "=r,r,r",
        loc,
        ip,
        side_effects=True,
    )


class HcDecodeTcFirstR1cKernel(_tc.HcDecodeTcFirstKernel):
    """`HcDecodeTcFirstKernel` (plain form, push) whose K-rank slices hold ceil(tile rows / KS) rows."""

    stage_cap = 0  # R1C probe: cap the ring depth (smaller smem footprint; same K order, bitwise)

    def _setup(self, a_major, b_major):
        tiled_mma = super()._setup(a_major, b_major)
        if self.stage_cap and self.num_ab_stage > self.stage_cap:
            self.num_ab_stage = self.stage_cap
            self.n_pre = min(self.num_ab_stage, self.k_tiles)
            self.a_smem_layout_staged = utils.sm100.make_smem_layout_a(
                tiled_mma, self.mma_tiler, self.io_dtype, self.num_ab_stage)
            self.b_smem_layout_staged = utils.sm100.make_smem_layout_b(
                tiled_mma, self.mma_tiler, self.io_dtype, self.num_ab_stage)
        return tiled_mma

    @cute.jit
    def _push_reduce(self, tidx, kr, nt, mt, m, mLow, mInj, rmb, rcv, pb, st, r_base):
        R: cutlass.Constexpr = self.tm // self.ks
        row_b: cutlass.Constexpr = self.p_stride * 4
        chunk: cutlass.Constexpr = R * self.p_stride * 4
        row0 = mt * self.tm
        t_rows = cutlass.min(m - row0, self.tm)
        rn = (t_rows + (self.ks - 1)) // self.ks
        ck = rn * row_b
        cute.arch.cluster_wait()
        if cutlass.const_expr(self.stamp):
            if tidx == 0:
                _tc._stamp(st + 9 * 16)
        if tidx == 0:
            if ck < chunk:
                _mbar_complete_tx(rmb, (chunk - ck) * self.ks)
            for j in cutlass.range_constexpr(self.ks):
                _tc._bulk_s2c(_tc._mapa(rcv + kr * ck, j), pb + j * ck, ck, _tc._mapa(rmb, j))
        _tc._mbar_wait0(rmb)
        cute.arch.cluster_arrive_relaxed()
        if cutlass.const_expr(self.stamp):
            if tidx == 0:
                _tc._stamp(st + 10 * 16)
        inv_hc = cutlass.Float32(1.0 / self.hc)
        per = rn * self.bn
        # All loads of every step first, then the steps' sums (independent chains, interleaved by the scheduler):
        # offsets stay inside the receive buffer for every f < R * bn, so dead steps load harmless values.
        n_it: cutlass.Constexpr = (R * self.bn + self.threads_per_cta - 1) // self.threads_per_cta
        accs = []
        for it in cutlass.range_constexpr(n_it):
            f = tidx + it * self.threads_per_cta
            rr = f // self.bn
            col = f - rr * self.bn
            off = rcv + rr * row_b + col * 4
            vals = [_tc._lds_f32(off + j * ck) for j in range(self.ks)]
            acc = vals[0]
            for j in cutlass.range_constexpr(1, self.ks):
                acc = acc + vals[j]
            accs.append(acc)
        for it in cutlass.range_constexpr(n_it):
            f = tidx + it * self.threads_per_cta
            rr = f // self.bn
            col = f - rr * self.bn
            row = kr * rn + rr
            z = accs[it] * inv_hc
            sg = cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.math.exp(-z))
            if f < per and row0 + row < m:
                n = nt * self.bn + col
                if n < self.rank:
                    mLow[(row0 + row, n)] = (z * sg).to(self.io_dtype)
                if cutlass.const_expr(self.with_inject):
                    if n >= self.rank and n < self.rank + self.hc:
                        if cutlass.const_expr(self.inject_logit):
                            mInj[(row0 + row, n - self.rank)] = z.to(self.io_dtype)
                        else:
                            mInj[(row0 + row, n - self.rank)] = (cutlass.Float32(2.0) * sg).to(self.io_dtype)
        if cutlass.const_expr(self.stamp):
            if tidx == 0:
                _tc._stamp(st + 11 * 16)
        cute.arch.cluster_wait()
        if cutlass.const_expr(self.stamp):
            if tidx == 0:
                _tc._stamp(st + 12 * 16)


#: R1C TC-first plans at 65..128 rows, `name: (bn, ks, tm, kmul)`. `t128`: the 128-row default plan (TM64's 16-way
#: split; bitwise the default 48x16 plan, Q2 against TM64X2). `x2`: TM64X2's plan as K3 runs it (8-way, two 64-row
#: tiles, 128-wide k-tiles; bitwise K3), with the row-sized slices and the interleaved reduce.
STAGE_CAP = int(os.environ.get("SGLANG_Q38_HC_R1C_K1_STAGES", "0"))  # R1C probe, 0 = the kernel's own depth
K1_PLANS = {"t128": (48, 16, 128, 4), "x2": (48, 8, 64, 8)}
_K1: dict = {}


def tc_first(normed, w_cat, rank, hc_count, inject_logit=True, stamp=None, plan="t128"):
    """`hc_tm64.tc_first`'s contract at 65..128 rows on `HcDecodeTcFirstR1cKernel` (plan `K1_PLANS[plan]`, push)."""
    rows, k = normed.shape
    low = torch.empty((rows, rank), dtype=normed.dtype, device=normed.device)
    inject = torch.empty((rows, hc_count), dtype=normed.dtype, device=normed.device)
    ptrs = (normed.data_ptr(), w_cat.data_ptr(), low, inject.data_ptr())
    sp = ptrs[1] if stamp is None else stamp.data_ptr()
    n_cols = rank + hc_count
    if plan == "rowsn":  # rows on the MMA N (swap-AB, mid_rows' kernel as shipped: 6 x 64 weight rows, 16-way, pull)
        bn = -(-rows // 16) * 16
        key = ("rowsn", bn, hc_count, rank, n_cols, k, inject_logit)
        fn = _K1.get(key)
        if fn is None:
            ks, tm = _tc.ROWSN_PLAN
            kern = _tc.HcDecodeTcFirstRowsNKernel(bn, ks, hc_count, rank, n_cols, k, True, tm=tm,
                                                   inject_logit=inject_logit)
            gmem = cute.AddressSpace.gmem
            cptrs = [
                make_ptr(cutlass.BFloat16, ptrs[0], gmem, assumed_align=16),
                make_ptr(cutlass.BFloat16, ptrs[1], gmem, assumed_align=16),
                from_dlpack(ptrs[2], assumed_align=16).mark_layout_dynamic(leading_dim=1),
                make_ptr(cutlass.BFloat16, ptrs[3], gmem, assumed_align=2),
                make_ptr(cutlass.Float32, ptrs[1], gmem, assumed_align=16),
                make_ptr(cutlass.Float32, ptrs[1], gmem, assumed_align=16),
            ]
            fn = cute.compile(kern, bn, *cptrs, stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                              options="--opt-level 2 --enable-tvm-ffi")
            _K1[key] = fn
        fn(rows, *ptrs, ptrs[1], ptrs[1])
        return low, inject
    bn, ks, tm, kmul = K1_PLANS[plan]
    key = (bn, ks, tm, kmul, hc_count, rank, n_cols, k, inject_logit, stamp is not None, STAGE_CAP)
    fn = _K1.get(key)
    if fn is None:
        kern = HcDecodeTcFirstR1cKernel(bn, ks, hc_count, rank, n_cols, k, True, tm=tm, inject_logit=inject_logit,
                                        stamp=stamp is not None, push=True, kmul=kmul)
        kern.stage_cap = STAGE_CAP
        gmem = cute.AddressSpace.gmem
        cptrs = [
            make_ptr(cutlass.BFloat16, ptrs[0], gmem, assumed_align=16),
            make_ptr(cutlass.BFloat16, ptrs[1], gmem, assumed_align=16),
            from_dlpack(ptrs[2], assumed_align=16).mark_layout_dynamic(leading_dim=1),
            make_ptr(cutlass.BFloat16, ptrs[3], gmem, assumed_align=2),
            make_ptr(cutlass.Float32, sp, gmem, assumed_align=16),
            make_ptr(cutlass.Float32, ptrs[1], gmem, assumed_align=16),
        ]
        fn = cute.compile(kern, _tc.MAX_ROWS, *cptrs,
                          stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                          options="--opt-level 2 --enable-tvm-ffi")
        _K1[key] = fn
    fn(rows, *ptrs, sp, ptrs[1])
    return low, inject


class HcUpGateMeanR1cKernel(_ug.HcUpGateMeanKernel):
    """`HcUpGateMeanKernel(32, ..., wide=True, tm=128)` (bf16, no `ss`) with the epilogue redistributed over all
    eight epilogue warps through a shared-memory copy of the accumulator (module docstring)."""

    def __init__(self, hc, hidden, rank, release_early=False):
        super().__init__(32, hc, hidden, rank, wide=True, release_early=release_early, tm=128)
        self.redist_bar_id = 3

    def _setup(self, a_major, b_major):
        tiled_mma = super()._setup(a_major, b_major)
        # The fp32 accumulator copy: one padded row per tile row.
        self.acc_stride = self.mma_tiler[1] + 4
        acc_bytes = self.tm * self.acc_stride * 4
        a_one = utils.sm100.make_smem_layout_a(tiled_mma, self.mma_tiler, self.io_dtype, 1)
        b_one = utils.sm100.make_smem_layout_b(tiled_mma, self.mma_tiler, self.io_dtype, 1)
        ab_bytes = cute.size_in_bytes(self.io_dtype, a_one) + cute.size_in_bytes(self.io_dtype, b_one)
        cap = utils.get_smem_capacity_in_bytes()
        ns = min(self.num_ab_stage, (cap - 4096 - self.num_n_stage * self.num_n_bytes - acc_bytes) // ab_bytes)
        assert ns >= 2, ("smem", cap, ns)
        if ns != self.num_ab_stage:
            self.num_ab_stage = ns
            self.n_pre = min(self.num_ab_stage, self.rank // self.mma_tiler[2])
            self.a_smem_layout_staged = utils.sm100.make_smem_layout_a(
                tiled_mma, self.mma_tiler, self.io_dtype, self.num_ab_stage
            )
            self.b_smem_layout_staged = utils.sm100.make_smem_layout_b(
                tiled_mma, self.mma_tiler, self.io_dtype, self.num_ab_stage
            )
        return tiled_mma

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_n: cute.CopyAtom,
        mN_mn: cute.Tensor,
        mX_mnl: cute.Tensor,
        mQ: cute.Tensor,
        mSF: cute.Tensor,
        mGS: cute.Tensor,
        mR_mnl: cute.Tensor,
        m: cutlass.Int32,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        n_smem_layout_staged: cute.ComposedLayout,
        epi_tile: cute.Tile,
        sched_params: utils.PersistentTileSchedulerParams,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
        if warp_idx == self.nrm_warp_id:
            cpasync.prefetch_descriptor(tma_atom_n)
        tidx, _, _ = cute.arch.thread_idx()

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage * 2]
            n_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_n_stage * 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        ab_producer, ab_consumer = _ug.PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
        ).make_participants()
        acc_pipeline = _ug.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, len(self.epilogue_warp_id)),
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        n_producer, n_consumer = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.n_full_mbar_ptr.data_ptr(),
            num_stages=self.num_n_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, len(self.epilogue_warp_id)),
            tx_count=self.num_n_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
        ).make_participants()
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
        sN = smem.allocate_tensor(
            element_type=self.io_dtype,
            layout=n_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=n_smem_layout_staged.inner,
        )
        sAcc = smem.allocate_tensor(
            element_type=self.acc_dtype,
            layout=cute.make_layout((self.tm, self.mma_tiler[1]), stride=(self.acc_stride, 1)),
            byte_alignment=128,
        )

        gA_mkl = cute.local_tile(mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gB_nkl = cute.local_tile(mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None))
        gN_box = cute.local_tile(mN_mn, self.n_box, (None, None))
        k_tile_cnt = cute.size(gA_mkl, mode=[3])

        thr_mma = tiled_mma.get_slice(0)
        tCgA = thr_mma.partition_A(gA_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a, 0, cute.make_layout(1), cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3)
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b, 0, cute.make_layout(1), cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3)
        )
        tNsN, tNgN = cpasync.tma_partition(
            tma_atom_n, 0, cute.make_layout(1), cute.group_modes(sN, 0, 2), cute.group_modes(gN_box, 0, 2)
        )
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)
        tile_sched = utils.StaticPersistentTileScheduler.create(
            sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
        )
        work_tile = tile_sched.initial_work_tile_info()

        if warp_idx == self.tma_warp_id:
            crd = work_tile.tile_idx
            tAgA_slice = tAgA[(None, crd[0], None, crd[2])]
            tBgB_slice = tBgB[(None, crd[1], None, crd[2])]
            ab_producer.reset()
            pre = []
            for kk in cutlass.range_constexpr(self.n_pre):
                handle = ab_producer.acquire_and_advance()
                cute.copy(tma_atom_b, tBgB_slice[(None, kk)], tBsB[(None, handle.index)], tma_bar_ptr=handle.barrier)
                pre.append(handle)
            if cutlass.const_expr(self.release_early):
                cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()
            for kk in cutlass.range_constexpr(self.n_pre):
                handle = pre[kk]
                cute.copy(tma_atom_a, tAgA_slice[(None, kk)], tAsA[(None, handle.index)], tma_bar_ptr=handle.barrier)
            for k_tile in cutlass.range(self.n_pre, k_tile_cnt, 1, unroll=1):
                handle = ab_producer.acquire_and_advance()
                cute.copy(tma_atom_a, tAgA_slice[(None, k_tile)], tAsA[(None, handle.index)],
                          tma_bar_ptr=handle.barrier)
                cute.copy(tma_atom_b, tBgB_slice[(None, k_tile)], tBsB[(None, handle.index)],
                          tma_bar_ptr=handle.barrier)
            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()
            while work_tile.is_valid_tile:
                crd = work_tile.tile_idx
                tAgA_slice = tAgA[(None, crd[0], None, crd[2])]
                tBgB_slice = tBgB[(None, crd[1], None, crd[2])]
                ab_producer.reset()
                peek = ab_producer.try_acquire()
                for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    handle = ab_producer.acquire_and_advance(peek)
                    cute.copy(tma_atom_a, tAgA_slice[(None, handle.count)], tAsA[(None, handle.index)],
                              tma_bar_ptr=handle.barrier)
                    cute.copy(tma_atom_b, tBgB_slice[(None, handle.count)], tBsB[(None, handle.index)],
                              tma_bar_ptr=handle.barrier)
                    peek = cutlass.Boolean(1)
                    if handle.count + 1 < k_tile_cnt:
                        peek = ab_producer.try_acquire()
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            ab_producer.tail()

        if warp_idx == self.nrm_warp_id:
            if cutlass.const_expr(self.release_early):
                cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()
            halves = self.bh // self.epi_cols
            col_blocks = self.hidden // self.epi_cols
            while work_tile.is_valid_tile:
                crd = work_tile.tile_idx
                handle = n_producer.acquire_and_advance()
                for half in cutlass.range_constexpr(halves):
                    for s in cutlass.range_constexpr(self.hc):
                        cute.copy(
                            tma_atom_n,
                            tNgN[(None, crd[0], s * col_blocks + crd[1] * halves + half)],
                            tNsN[(None, handle.index * self.n_slots + half * self.hc + s)],
                            tma_bar_ptr=handle.barrier,
                        )
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            n_producer.tail()

        if warp_idx == self.mma_warp_id:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            acc_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_acc_stage)
            while work_tile.is_valid_tile:
                tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]
                ab_consumer.reset()
                peek = ab_consumer.try_wait()
                acc_pipeline.producer_acquire(acc_producer_state)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    handle = ab_consumer.wait_and_advance(peek)
                    num_kblocks = cute.size(tCrA, mode=[2])
                    for kb in cutlass.range(num_kblocks, unroll_full=True):
                        kcrd = (None, None, kb, handle.index)
                        cute.gemm(tiled_mma, tCtAcc, tCrA[kcrd], tCrB[kcrd], tCtAcc)
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    handle.release()
                    peek = cutlass.Boolean(1)
                    if handle.count + 1 < k_tile_cnt:
                        peek = ab_consumer.try_wait()
                acc_pipeline.producer_commit(acc_producer_state)
                acc_producer_state.advance()
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            acc_pipeline.producer_tail(acc_producer_state)

        if warp_idx < self.mma_warp_id:
            tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            acc_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_acc_stage)
            copy_atom_t2r = utils.sm100.get_tmem_load_op(
                self.cta_tile_shape_mnk, utils.LayoutEnum.ROW_MAJOR, self.io_dtype, self.acc_dtype, epi_tile, False
            )
            tAcc_epi = cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], epi_tile)
            tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)])
            # Warps w and w + 4 read TMEM lane quarter w % 4; warp w // 4 takes the second 16-column half.
            thr_copy_t2r = tiled_copy_t2r.get_slice(tidx % 128)
            tTR_tAcc_base = thr_copy_t2r.partition_S(tAcc_epi)
            tTR_sAcc = thr_copy_t2r.partition_D(cute.flat_divide(sAcc, epi_tile))
            frag_shape = tTR_sAcc[(None, None, None, 0, 0)].shape
            tTR_rAcc = cute.make_rmem_tensor(frag_shape, self.acc_dtype)
            halves = self.bh // self.epi_cols
            inv_hc = cutlass.Float32(1.0 / self.hc)
            mixf = cute.make_tensor(mX_mnl.iterator, cute.make_layout((m, self.hidden), stride=(self.hidden, 1)))
            q = warp_idx % 4
            g = warp_idx // 4
            n_epi: cutlass.Constexpr = 32 * len(self.epilogue_warp_id)

            while work_tile.is_valid_tile:
                crd = work_tile.tile_idx
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

                tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_consumer_state.index)]
                tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
                row0 = crd[0] * self.tm
                t_rows = cutlass.min(m - row0, self.tm)
                h0 = crd[1] * self.bh

                # Phase A: the lane quarters that hold real rows copy their accumulator columns to shared memory.
                acc_pipeline.consumer_wait(acc_consumer_state)
                if q * 32 < t_rows:
                    for s in cutlass.range_constexpr(self.hc):
                        cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, s * halves + g)], tTR_rAcc)
                        cute.autovec_copy(tTR_rAcc, tTR_sAcc[(None, None, None, 0, s * halves + g)])
                with cute.arch.elect_one():
                    acc_pipeline.consumer_release(acc_consumer_state)
                acc_consumer_state.advance()
                cute.arch.barrier(barrier_id=self.redist_bar_id, number_of_threads=n_epi)

                # Phase B: output (t, b) for every real row t and tile column b, spread over all epilogue threads,
                # each formed by the `wide` kernel's statements (streams in order, fp32).
                n_handle = n_consumer.wait_and_advance()
                n_pairs = t_rows * self.bh
                for it in cutlass.range(0, (n_pairs + (n_epi - 1)) // n_epi, 1, unroll=1):
                    f = tidx + it * n_epi
                    if f < n_pairs:
                        t = f // self.bh
                        b = f - t * self.bh
                        hf = b // self.epi_cols
                        c = b - hf * self.epi_cols
                        acc_s = cutlass.Float32(0.0)
                        for s in cutlass.range_constexpr(self.hc):
                            gate = _ug._sigmoid(sAcc[(t, b + s * self.bh)])
                            xn = sN[(t, c, n_handle.index * self.n_slots + hf * self.hc + s)].to(self.acc_dtype)
                            if cutlass.const_expr(s == 0):
                                acc_s = gate * xn
                            else:
                                acc_s = acc_s + gate * xn
                        mixf[(row0 + t, h0 + b)] = (acc_s * inv_hc).to(self.io_dtype)
                cute.arch.sync_warp()
                n_handle.release()
                # Every thread's shared-memory reads of this tile are done before the next tile's phase A.
                cute.arch.barrier(barrier_id=self.redist_bar_id, number_of_threads=n_epi)

            cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=n_epi)
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)


_K2: dict = {}


def up_gate_mean(low, w_up, normed, hc_count, release_early=False):
    """`hc_tm64.up_gate_mean`'s contract at 65..128 rows on `HcUpGateMeanR1cKernel` (`w_up` the `[C*H, R]` weight)."""
    rows, rank = low.shape
    hidden = normed.shape[1] // hc_count
    mixed = torch.empty((rows, hidden), dtype=normed.dtype, device=normed.device)
    up = w_up.t()
    ptrs = (low.data_ptr(), up.data_ptr(), normed.data_ptr())
    unused = (mixed.data_ptr(),) * 3
    rp = mixed.data_ptr()
    key = (hc_count, hidden, rank, bool(release_early))
    fn = _K2.get(key)
    if fn is None:
        kern = HcUpGateMeanR1cKernel(hc_count, hidden, rank, release_early=release_early)
        cptrs = [make_ptr(cutlass.BFloat16, p, cute.AddressSpace.gmem, assumed_align=16) for p in ptrs]
        out = from_dlpack(mixed, assumed_align=16).mark_layout_dynamic(leading_dim=1)
        qptrs = [
            make_ptr(cutlass.Int32, unused[0], cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Uint8, unused[1], cute.AddressSpace.gmem, assumed_align=2),
            make_ptr(cutlass.Float32, unused[2], cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(cutlass.Float32, rp, cute.AddressSpace.gmem, assumed_align=16),
        ]
        fn = cute.compile(kern, 128, *cptrs, out, *qptrs,
                          max_active_clusters=utils.HardwareInfo().get_max_active_clusters(1),
                          stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                          options="--opt-level 2 --enable-tvm-ffi")
        _K2[key] = fn
    fn(rows, *ptrs, mixed, *unused, rp)
    return mixed


class HcUpGateMeanCapKernel(_ug.HcUpGateMeanKernel):
    """`HcUpGateMeanKernel` with the A/B ring cut to the K tiles it has (rank / tile K = 5): the stages past them are
    never filled, and at tm 128 they take the footprint from ~224 KB to 320 KB (R1C §5). Same K order: bitwise."""

    def _setup(self, a_major, b_major):
        tiled_mma = super()._setup(a_major, b_major)
        k_tiles = self.rank // self.mma_tiler[2]
        if self.num_ab_stage > k_tiles:
            self.num_ab_stage = max(2, k_tiles)
            self.n_pre = min(self.num_ab_stage, k_tiles)
            self.a_smem_layout_staged = utils.sm100.make_smem_layout_a(
                tiled_mma, self.mma_tiler, self.io_dtype, self.num_ab_stage)
            self.b_smem_layout_staged = utils.sm100.make_smem_layout_b(
                tiled_mma, self.mma_tiler, self.io_dtype, self.num_ab_stage)
        return tiled_mma


_K2CAP: dict = {}


def up_gate_mean_cap(low, w_up, normed, hc_count, release_early=False, tm=128):
    """`hc_up_gate_mean(low, w_up.t(), normed, hc_count, 32, wide=True, tm=tm)` on `HcUpGateMeanCapKernel`."""
    rows, rank = low.shape
    hidden = normed.shape[1] // hc_count
    if tm == 64:
        mixed = torch.empty((-(-rows // 64) * 64, hidden), dtype=normed.dtype, device=normed.device)[:rows]
    else:
        mixed = torch.empty((rows, hidden), dtype=normed.dtype, device=normed.device)
    up = w_up.t()
    ptrs = (low.data_ptr(), up.data_ptr(), normed.data_ptr())
    unused = (mixed.data_ptr(),) * 3
    key = (hc_count, hidden, rank, bool(release_early), tm)
    fn = _K2CAP.get(key)
    if fn is None:
        kern = HcUpGateMeanCapKernel(32, hc_count, hidden, rank, wide=True, release_early=release_early, tm=tm)
        gmem = cute.AddressSpace.gmem
        cptrs = [make_ptr(cutlass.BFloat16, p, gmem, assumed_align=16) for p in ptrs]
        out = from_dlpack(mixed, assumed_align=16).mark_layout_dynamic(leading_dim=1)
        qptrs = [make_ptr(cutlass.Int32, unused[0], gmem, assumed_align=16),
                 make_ptr(cutlass.Uint8, unused[1], gmem, assumed_align=2),
                 make_ptr(cutlass.Float32, unused[2], gmem, assumed_align=4),
                 make_ptr(cutlass.Float32, mixed.data_ptr(), gmem, assumed_align=16)]
        fn = cute.compile(kern, 128, *cptrs, out, *qptrs,
                          max_active_clusters=utils.HardwareInfo().get_max_active_clusters(1),
                          stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                          options="--opt-level 2 --enable-tvm-ffi")
        _K2CAP[key] = fn
    fn(rows, *ptrs, mixed, *unused, mixed.data_ptr())
    return mixed
