# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""AR1 PUB1: the split-K dense GEMM (dense_bf16_gemm_sm100_splitk) whose owner CTAs also publish the bf16 output tile
to the three peers' TEP TP-sum slot (trtllm_cute/tep_allreduce Lamport layout, row pitch HIDDEN), so the TP sum that
follows runs reduce-only and the NVLink hop overlaps the kernel boundary.

The kernel body and epilogue are the base file's (copied, not changed: the base class keeps the served code path),
plus three peer tensors laid out as the output and, after the owner's output store, three more stores of the same
bf16 values with -0.0 written as +0.0. Output bits are unchanged.

AR1 F (`fuse`): the owner CTAs also finish the TP sum. After the publish, one epilogue thread per 16-byte vector of the
tile (cta_n rows x cta_m / 8 vectors) reads its vector of the output back, polls the three peers' vectors in this
rank's own slot, sums the four in fp32 in rank order (tep_allreduce._reduce_store_clean's arithmetic: bitwise the
served TP sum), stores the sum over the output in place and writes the marker back. The TP-sum launch is gone.
`fused_reduce` is the per-vector stage a fold epilogue (LLHC2) overrides, as `_TpSumFold` does on the TP sum.
"""

from __future__ import annotations

import functools
import os

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Float32, Int32, Int64
from cutlass.cute import experimental as cute_ext
from cutlass.cutlass_dsl import dsl_user_op

from sglang.kernels.ops.trtllm_cute import tep_allreduce as _tar

from sglang.kernels.ops.gemm import dense_bf16_gemm_sm100_splitk as _base
from sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk import (
    _AB_BUFFER_ALIGN_BYTES,
    _MAILBOX_ALIGN_BYTES,
    _MBARRIER_BYTES,
    _TMEM_POINTER_BYTES,
    OWNER_RANK,
    SplitKDenseGemmKernel,
    SplitKTactic,
    _mbarrier_wait_acquire_cluster,
    _store_shared_remote_v4,
    _tcgen05_fence,
)


@dsl_user_op
def _bar_epilog(*, loc=None, ip=None) -> None:
    """Named barrier 15 over the 128 epilogue threads (warps 4-7): orders their output stores before the F reads."""
    _tar._asm(None, [], "bar.sync 15, 128;", "", loc, ip)


class SplitKDenseGemmPubKernel(SplitKDenseGemmKernel):
    """SplitKDenseGemmKernel plus the PUB1 publish of the owner's output tile to three peer tensors; with `fuse` (AR1
    F) the owner CTAs also reduce the peers' tiles from this rank's slot (`rank` = this rank in the TP group)."""

    def __init__(self, *, fuse: bool = False, rank: int = 0, **kw) -> None:
        super().__init__(**kw)
        self.fuse = bool(fuse)
        self.rank = int(rank)
        if self.fuse:
            assert self.cta_m % 8 == 0 and self.cta_n * (self.cta_m // 8) <= self.epilog_threads

    def fused_reduce(self, row, col, out_base, own):
        """AR1 F, one thread's 8 columns of one row: own vector (read back from the output) + the three peers' from
        this rank's slot (`own`: their row-0 addresses, rank order), fp32 rank-order sum, stored in place, marker back."""
        off = (Int64(row) * Int64(_tar.HIDDEN) + Int64(col)) * Int64(2)
        mine = [_tar._sanitize(w) for w in _tar._ld_v4(out_base + off)]
        addrs = [own[i] + off for i in range(3)]
        got = _tar._poll3_lanes(addrs[0], addrs[1], addrs[2])
        words = {self.rank: mine}
        for i, p in enumerate([p for p in range(_tar.WORLD) if p != self.rank]):
            words[p] = [got[4 * i + j] for j in range(4)]
        red = [Float32(0.0)] * 8
        for r in range(_tar.WORLD):  # rank order 0..3, the served TP sum's fp32 order
            for j in range(4):
                v_lo, v_hi = _tar._unpack_bf16x2(words[r][j])
                red[2 * j] = _tar._add(red[2 * j], v_lo)
                red[2 * j + 1] = _tar._add(red[2 * j + 1], v_hi)
        o = [_tar._pack_bf16x2(red[2 * j], red[2 * j + 1]) for j in range(4)]
        _tar._st_v4(out_base + off, o[0], o[1], o[2], o[3])
        m = Int32(_tar._SENTINEL_WORD)
        for a in addrs:
            _tar._st_v4_volatile(a, m, m, m, m)

    @cute.experimental.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        bias: cute.Tensor,
        p0: cute.Tensor,
        p1: cute.Tensor,
        p2: cute.Tensor,
        l0: cute.Tensor,
        l1: cute.Tensor,
        l2: cute.Tensor,
        stream: _cuda.CUstream,
    ):
        self.kernel(a, b, c, bias, p0, p1, p2, l0, l1, l2).launch(
            grid=(
                cute.ceil_div(c.layout.shape[0], self.cta_m),
                cute.ceil_div(c.layout.shape[1], self.cta_n) * self.split_k,
                c.layout.shape[2],
            ),
            block=(self.threads_per_cta, 1, 1),
            cluster=self.cluster_shape,
            smem=cute.Int64(utils.get_smem_capacity_in_bytes("sm_100")),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.experimental.kernel
    def kernel(
        self,
        mA: cute.Tensor,  # (Gemm_M, Gemm_K, Gemm_L), K-major
        mB: cute.Tensor,  # (Gemm_N, Gemm_K, Gemm_L), K-major
        mC: cute.Tensor,  # (Gemm_M, Gemm_N, Gemm_L), M-major
        mBias: cute.Tensor,  # Broadcast bias; dead when has_bias=False
        mP0: cute.Tensor,  # AR1 PUB1: the three peers' TP-sum slot rows of this rank, laid out as mC
        mP1: cute.Tensor,
        mP2: cute.Tensor,
        mL0: cute.Tensor,  # AR1 F: the three peers' rows in this rank's own slot (rank order), laid out as mC
        mL1: cute.Tensor,
        mL2: cute.Tensor,
    ):
        """Allocate storage and dispatch the specialized warps."""
        stages = self.num_ab_stage

        ab_dtype = mA.element_type
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            ab_dtype,
            ab_dtype,
            utils.LayoutEnum.from_tensor(mA).mma_major_mode(),
            utils.LayoutEnum.from_tensor(mB).mma_major_mode(),
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_mn,
        )

        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        block_idx = cute.arch.block_idx()
        bidx = block_idx[0]
        split_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        n_idx = block_idx[1] // self.split_k
        l_idx = block_idx[2]
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        sA = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_a(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=_AB_BUFFER_ALIGN_BYTES,
        )
        sB = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_b(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=_AB_BUFFER_ALIGN_BYTES,
        )

        acc_layout = cute_ext.make_tmem_layout_acc(
            tiled_mma, self.mma_tiler_mn, acc_stage=1
        )
        c_tiler_mn = (self.cta_m, self.cta_n)

        bar_full = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(stages),
            alignment=_MBARRIER_BYTES,
        ).iterator
        bar_empty = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(stages),
            alignment=_MBARRIER_BYTES,
        ).iterator
        bar_tma_epilog = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(1),
            alignment=_MBARRIER_BYTES,
        ).iterator
        bar_mma_epilog = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(1),
            alignment=_MBARRIER_BYTES,
        ).iterator
        bar_tmem_alloc = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(1),
            alignment=_MBARRIER_BYTES,
        ).iterator
        tmem_base_ptr = cute_ext.allocate(
            cutlass.Int32,
            cute.AddressSpace.smem,
            cute.make_layout(1),
            alignment=_TMEM_POINTER_BYTES,
        ).iterator

        if cutlass.const_expr(self.split_k > 1):
            mailbox = cute_ext.allocate(
                cutlass.Float32,
                cute.AddressSpace.smem,
                cute.make_layout(self.mailbox_elements),
                alignment=_MAILBOX_ALIGN_BYTES,
            )
            bar_reduce = cute_ext.allocate(
                cutlass.Int64,
                cute.AddressSpace.smem,
                cute.make_layout(1),
                alignment=_MBARRIER_BYTES,
            ).iterator
        else:
            # Dummy operands for the compile-time-elided reduction.
            mailbox = sA
            bar_reduce = bar_mma_epilog

        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    cute.arch.mbarrier_init(bar_full + i, 2)
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                cute.arch.mbarrier_init(bar_tma_epilog, 32)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem_alloc, 160)

                if cutlass.const_expr(self.split_k > 1):
                    # Owner arrival plus peer transaction-byte credits.
                    cute.arch.mbarrier_init(bar_reduce, 1)

        cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.split_k > 1):
            # Publish peer barriers before cross-CTA stores.
            cute.arch.cluster_arrive_relaxed()
        else:
            cute.arch.barrier()

        # Host validation guarantees an equal, tail-free K partition.
        k_tile_count = cute.size(mA, mode=[1]) // self.cta_k // self.split_k
        k_tile_start = split_rank * k_tile_count

        if cutlass.const_expr(self.split_k > 1):
            cute.arch.cluster_wait()

        # Warp 3 is idle; warps 4-7 run the epilogue.
        if warp_idx == 0:
            self.dma_warp(
                bar_full,
                bar_empty,
                bar_tma_epilog,
                cute.local_tile(mA, (self.cta_m, self.cta_k), (bidx, None, l_idx)),
                sA,
                cute_ext.get_cta_v_map_ab(mA, mnk_tiler, tiled_mma, "A"),
                k_tile_start,
                k_tile_count,
                True,
            )
        elif warp_idx == 1:
            self.dma_warp(
                bar_full,
                bar_empty,
                bar_tma_epilog,
                cute.local_tile(mB, (self.cta_n, self.cta_k), (n_idx, None, l_idx)),
                sB,
                cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B"),
                k_tile_start,
                k_tile_count,
                False,
            )
        elif warp_idx == 2:
            self.mma_warp(
                bar_full,
                bar_empty,
                bar_mma_epilog,
                bar_tmem_alloc,
                tiled_mma,
                sA,
                sB,
                tmem_base_ptr,
                acc_layout,
                self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2]),
                k_tile_count,
            )
        elif warp_idx >= 4:
            self.epilog_warp_pub(
                bar_tma_epilog,
                bar_mma_epilog,
                bar_tmem_alloc,
                tmem_base_ptr,
                acc_layout,
                cute.local_tile(mC, c_tiler_mn, (bidx, n_idx, l_idx)),
                cute.local_tile(mBias, c_tiler_mn, (bidx, n_idx, l_idx)),
                cute.arch.thread_idx()[0] - 128,
                mC.element_type,
                utils.LayoutEnum.from_tensor(mC),
                mailbox,
                bar_reduce,
                split_rank,
                cute.local_tile(mP0, c_tiler_mn, (bidx, n_idx, l_idx)),
                cute.local_tile(mP1, c_tiler_mn, (bidx, n_idx, l_idx)),
                cute.local_tile(mP2, c_tiler_mn, (bidx, n_idx, l_idx)),
                bidx,
                n_idx,
                mC.iterator.toint(),
                cute.size(mC, mode=[1]),
                mL0.iterator.toint(),
                mL1.iterator.toint(),
                mL2.iterator.toint(),
            )

    @cute.experimental.jit
    def epilog_warp_pub(
        self,
        bar_tma_epilog,
        bar_mma_epilog,
        bar_tmem_alloc,
        tmem_base_ptr,
        acc_layout: cutlass.Constexpr,
        gD_tile: cute.Tensor,
        gBias_tile: cute.Tensor,
        epi_tid: cutlass.Int32,
        c_dtype: cutlass.Constexpr,
        d_layout: cutlass.Constexpr,
        mailbox,
        bar_reduce,
        split_rank: cutlass.Int32,
        gP0: cute.Tensor,
        gP1: cute.Tensor,
        gP2: cute.Tensor,
        bidx: cutlass.Int32,
        n_idx: cutlass.Int32,
        out_base: cutlass.Int64,
        rows: cutlass.Int32,
        own0: cutlass.Int64,
        own1: cutlass.Int64,
        own2: cutlass.Int64,
    ):
        # Wait until MMA publishes the TMEM base pointer.
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        _tcgen05_fence(before=False)

        acc_view = cute.make_tensor(
            cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr),
            acc_layout,
        )[((None, None), 0, 0, 0)]

        epi_tile = (self.cta_m, self.cta_n)
        tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(
            sm100_utils.get_tmem_load_op(
                (self.cta_m, self.cta_n, self.cta_k),
                d_layout,
                c_dtype,
                self.acc_dtype,
                epi_tile,
                False,
            ),
            acc_view,
        )
        gD_epi = cute.flat_divide(gD_tile, epi_tile)

        # Match each epilogue thread's TMEM partition in RMEM.
        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi, epi_tid)
        rAcc = cute_ext.allocate(
            self.acc_dtype,
            cute.AddressSpace.rmem,
            rmem_layout,
            alignment=32,
        )
        rD = cute_ext.allocate(
            c_dtype,
            cute.AddressSpace.rmem,
            rmem_layout,
            alignment=32,
        )
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)

        if cutlass.const_expr(self.has_bias):
            bias_dtype = gBias_tile.element_type
            rBias = cute_ext.allocate(
                bias_dtype,
                cute.AddressSpace.rmem,
                rmem_layout,
                alignment=32,
            )
            rBiasAcc = cute_ext.allocate(
                self.acc_dtype,
                cute.AddressSpace.rmem,
                rmem_layout,
                alignment=32,
            )
            if split_rank == OWNER_RANK:
                cute.arch.mbarrier_wait(bar_tma_epilog, 0)
                cute_ext.partition_and_copy(
                    cute.make_tiled_copy_D(
                        cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), bias_dtype),
                        tiled_copy_t2r,
                    ).get_slice(epi_tid),
                    cute.flat_divide(gBias_tile, epi_tile)[None, None, 0, 0],
                    rBias,
                )
                rBiasAcc.store(rBias.load().to(self.acc_dtype))

        cute.arch.mbarrier_wait(bar_mma_epilog, 0)
        _tcgen05_fence(before=False)
        cute_ext.partition_and_copy(thr_t2r, acc_view, rAcc)
        # Make tcgen05.ld visible before TMEM release and RMEM use.
        cute.arch.fence_view_async_tmem_load()
        _tcgen05_fence(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)

        # Peers publish FP32 partials; only rank 0 reduces and stores.
        if cutlass.const_expr(self.split_k > 1):
            assert cute.size(rmem_layout) == self.mailbox_elements // (
                (self.split_k - 1) * self.epilog_threads
            )
            values_per_thread = cutlass.const_expr(cute.size(rmem_layout))
            values_per_peer = cutlass.const_expr(
                self.epilog_threads * values_per_thread
            )
            if split_rank != OWNER_RANK:
                for value_idx in cutlass.range_constexpr(0, values_per_thread, 4):
                    _store_shared_remote_v4(
                        rAcc[value_idx],
                        rAcc[value_idx + 1],
                        rAcc[value_idx + 2],
                        rAcc[value_idx + 3],
                        mailbox.iterator
                        + (split_rank - Int32(1)) * values_per_peer
                        + epi_tid * values_per_thread
                        + value_idx,
                        bar_reduce,
                        Int32(OWNER_RANK),
                    )
            else:
                if epi_tid == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        bar_reduce, self.expected_transaction_bytes
                    )
                _mbarrier_wait_acquire_cluster(bar_reduce, Int32(0))
                for peer in cutlass.range_constexpr(self.split_k - 1):
                    for value_idx in cutlass.range_constexpr(values_per_thread):
                        rAcc[value_idx] = (
                            rAcc[value_idx]
                            + mailbox[
                                peer * values_per_peer
                                + epi_tid * values_per_thread
                                + value_idx
                            ]
                        )

        if split_rank == OWNER_RANK:
            if cutlass.const_expr(self.has_bias):
                rAcc.store(rAcc.load() + rBiasAcc.load())

            rD.store(rAcc.load().to(c_dtype))
            # Preserve TMEM coordinates; the copy predicates output tails.
            cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, 0])
            # AR1 PUB1: the same bf16 values to the three peers' TP-sum slot, -0.0 as +0.0 (the not-ready
            # marker); f32(bf16) is exact and x + 0.0 changes only -0.0.
            rP = cute_ext.allocate(
                c_dtype,
                cute.AddressSpace.rmem,
                rmem_layout,
                alignment=32,
            )
            rP.store((rD.load().to(self.acc_dtype) + cutlass.Float32(0.0)).to(c_dtype))
            cute_ext.partition_and_copy(thr_t2r, rP, cute.flat_divide(gP0, epi_tile)[None, None, 0, 0])
            cute_ext.partition_and_copy(thr_t2r, rP, cute.flat_divide(gP1, epi_tile)[None, None, 0, 0])
            cute_ext.partition_and_copy(thr_t2r, rP, cute.flat_divide(gP2, epi_tile)[None, None, 0, 0])
            if cutlass.const_expr(self.fuse):
                # AR1 F: every epilogue thread's output stores land before any thread reads its vector back.
                _bar_epilog()
                vecs_row = cutlass.const_expr(self.cta_m // 8)
                if epi_tid < cutlass.const_expr(self.cta_n * (self.cta_m // 8)):
                    row = n_idx * Int32(self.cta_n) + epi_tid // Int32(vecs_row)
                    col = bidx * Int32(self.cta_m) + (epi_tid % Int32(vecs_row)) * Int32(8)
                    if row < rows:
                        self.fused_reduce(row, col, out_base, (own0, own1, own2))

        # The reduction mbarrier covers remote stores; no cluster barrier needed.


@cute.experimental.jit
def _bmm_no_bias_pub(
    gemm_op: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    p0: cute.Tensor,
    p1: cute.Tensor,
    p2: cute.Tensor,
    l0: cute.Tensor,
    l1: cute.Tensor,
    l2: cute.Tensor,
    stream: _cuda.CUstream,
):
    c = cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0]))
    p0 = cute.make_tensor(p0.iterator, cute.select(p0.layout, mode=[1, 2, 0]))
    p1 = cute.make_tensor(p1.iterator, cute.select(p1.layout, mode=[1, 2, 0]))
    p2 = cute.make_tensor(p2.iterator, cute.select(p2.layout, mode=[1, 2, 0]))
    l0 = cute.make_tensor(l0.iterator, cute.select(l0.layout, mode=[1, 2, 0]))
    l1 = cute.make_tensor(l1.iterator, cute.select(l1.layout, mode=[1, 2, 0]))
    l2 = cute.make_tensor(l2.iterator, cute.select(l2.layout, mode=[1, 2, 0]))
    gemm_op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
        c,
        cute.make_tensor(c.iterator, cute.select(c.layout, mode=[0, 1, 2])),
        p0,
        p1,
        p2,
        l0,
        l1,
        l2,
        stream,
    )


@functools.cache
def _get_compiled_pub(
    device_index: int,
    dtype,
    tactic: SplitKTactic,
    use_pdl: bool,
    leading_dims: tuple[int, int, int],
    early_trigger: int = False,
    fuse: bool = False,
    rank: int = 0,
):
    import torch

    with torch.cuda.device(device_index):
        a, b, c, _ = _base._make_compile_repr_tensors(dtype, False, *leading_dims)
        ps = [_base._make_compile_repr_tensors(dtype, False, *leading_dims)[2] for _ in range(6)]
        return cute_ext.compile(
            _bmm_no_bias_pub,
            SplitKDenseGemmPubKernel(
                tactic=tactic, use_pdl=use_pdl, has_bias=False, early_trigger=early_trigger, fuse=fuse, rank=rank
            ),
            a,
            b,
            c,
            *ps,
            _cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )


def _swap_c(t):
    return t.unsqueeze(0).transpose(-2, -1)


def _trigger_mode():
    """PDLR1 SGLANG_PDLR1_TAW=1 (read per call, q38_ab key): trigger-after-wait (mode 2), else SKEW1's bool."""
    return 2 if os.environ.get("SGLANG_PDLR1_TAW", "0") == "1" else _base.splitk_early_trigger()


def compile_pub(a, b, out, pdl: bool, tactic: SplitKTactic, fuse: bool = False, rank: int = 0):
    """Compile (outside graph capture) the publish (or, with `fuse`, the AR1 F) variant for run_splitk_dense_pub."""
    tensors = _base._to_cute_swap(a, b, out, None)
    return _get_compiled_pub(
        a.get_device(), a.dtype, tactic, pdl, tensors[4], _trigger_mode(), bool(fuse), int(rank)
    )


def run_splitk_dense_pub(a, b, out, pdl: bool, tactic: SplitKTactic, peers, own=None, rank: int = 0):
    """run_splitk_dense (no bias) whose owner CTAs also store the output to `peers` (3 tensors shaped as `out`).
    With `own` (AR1 F: the peers' rows in this rank's slot, rank order) `out` receives the TP sum instead."""
    import torch

    _base.validate_tactic(tactic, *_base._validate_runtime_tensors(a, b, None, out))
    views = list(peers) + list(own if own is not None else ())
    assert len(peers) == 3 and (own is None or len(own) == 3) and all(
        p.shape == out.shape and p.stride() == out.stride() and p.dtype == out.dtype and p.data_ptr() % 32 == 0
        for p in views
    ), "PUB1: peer slot views must match the output layout"
    if own is not None:
        assert out.is_contiguous() and out.shape[1] == 2560 and out.data_ptr() % 16 == 0
    with torch.cuda.device(a.device):
        tensors = _base._to_cute_swap(a, b, out, None)
        compiled = _get_compiled_pub(
            a.get_device(), a.dtype, tactic, pdl, tensors[4], _trigger_mode(), own is not None,
            int(rank) if own is not None else 0,
        )
        pts = [_base._from_dlpack_dynamic(_swap_c(p), tensors[4][2]) for p in (views if own is not None else
                                                                                 views + views)]
        compiled(
            *tensors[:3],
            *pts,
            _cuda.CUstream(torch.cuda.current_stream(a.device).cuda_stream),
        )
    return out
