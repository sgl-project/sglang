# SPDX-License-Identifier: Apache-2.0
import cuda.bindings.driver as cuda_driver
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import dsl_user_op

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import is_arch_support_pdl

_K_GROUP_SIZE = 1024
_SM100_PARTIALS_MIN_TOKENS = 64
_SM100_DIRECT_MIN_TOKENS = 2560
_SM100_LINEAR_DIRECT_MIN_TOKENS = 512
_PDL = is_arch_support_pdl()


def _is_sm100_arch() -> bool:
    arch = current_arch()
    return arch.is_sm(10, 0) or arch.is_sm(10, 3)


def _common_sm100_ok(x: torch.Tensor, weight: torch.Tensor, n_align: int) -> bool:
    if not x.is_cuda or not _is_sm100_arch():
        return False
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return False
    if x.ndim != 2 or weight.ndim != 2:
        return False
    if not (x.is_contiguous() and weight.is_contiguous()):
        return False
    if (x.data_ptr() & 15) != 0 or (weight.data_ptr() & 15) != 0:
        return False
    m, k = x.shape
    n, wk = weight.shape
    return (
        m > 0
        and k == wk
        and k >= _K_GROUP_SIZE
        and (k % 64) == 0
        and n >= n_align
        and (n % n_align) == 0
    )


def can_use_sm100_k_group_partials(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return x.shape[0] >= _SM100_PARTIALS_MIN_TOKENS and _common_sm100_ok(x, weight, 64)


def can_use_sm100_direct_k_groups(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    min_tokens: int = _SM100_DIRECT_MIN_TOKENS,
) -> bool:
    return x.shape[0] >= min_tokens and _common_sm100_ok(x, weight, 128)


@dsl_user_op
def _tcgen05_fence(*, before: bool, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        f"tcgen05.fence::{'before' if before else 'after'}_thread_sync;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _next_tmem_cols(cols: int) -> int:
    c = 32
    while c < cols:
        c *= 2
    return c


class _SwappedKGroupPartialsGemm:
    """SM100 split-K-group GEMM computing partials[g, m, n] = X[:, g*1024:(g+1)*1024] @ W.T."""

    def __init__(
        self,
        cta_m: int,
        cta_n: int,
        cta_k: int,
        ab_stages: int,
        epi_n: int = 32,
        use_pdl: bool = True,
    ):
        self.acc_dtype = cutlass.Float32
        self.cta_m = cta_m
        self.cta_n = cta_n
        self.cta_k = cta_k
        self.epi_n = min(epi_n, cta_n)
        self.num_epi_chunks = cta_n // self.epi_n
        self.num_ab_stage = ab_stages
        self.use_pdl = use_pdl
        self.threads_per_cta = 256
        self.epilog_threads = 128
        self.mma_tiler_mn = (cta_m, cta_n)
        self.cta_group = tcgen05.CtaGroup.ONE
        self.tma_op = cute_ext.OperationTypeEnum.SM90_TMA_LOAD
        self.k_tiles_per_group = _K_GROUP_SIZE // cta_k
        self.num_tmem_cols = _next_tmem_cols(cta_n)

    @cute.experimental.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        p: cute.Tensor,
        stream: cuda_driver.CUstream,
    ):
        self.kernel(a, b, p).launch(
            grid=(
                cute.ceil_div(p.layout.shape[0], self.cta_m),
                cute.ceil_div(p.layout.shape[1], self.cta_n),
                p.layout.shape[2],
            ),
            block=(self.threads_per_cta, 1, 1),
            cluster=(1, 1, 1),
            smem=cute.Int64(utils.get_smem_capacity_in_bytes("sm_100")),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.experimental.kernel
    def kernel(self, mA: cute.Tensor, mB: cute.Tensor, mP: cute.Tensor):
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
        mnk_tiler = (self.cta_m, self.cta_n, self.cta_k)
        bidx, n_idx, g_idx = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        sA = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_a(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=1024,
        )
        sB = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_b(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=1024,
        )
        acc_layout = cute_ext.make_tmem_layout_acc(
            tiled_mma, self.mma_tiler_mn, acc_stage=1
        )

        bar_full = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(stages), alignment=8
        ).iterator
        bar_empty = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(stages), alignment=8
        ).iterator
        bar_acc_full = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=8
        ).iterator
        bar_tmem_alloc = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=8
        ).iterator
        tmem_base_ptr = cute_ext.allocate(
            cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(1), alignment=4
        ).iterator

        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    cute.arch.mbarrier_init(bar_full + i, 2)
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                cute.arch.mbarrier_init(bar_acc_full, 1)
                cute.arch.mbarrier_init(bar_tmem_alloc, 160)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        k_dim = cute.size(mA, mode=[1])
        total_k_tiles = cute.ceil_div(k_dim, self.cta_k)
        k_start = g_idx * self.k_tiles_per_group
        k_end = k_start + self.k_tiles_per_group
        if k_end > total_k_tiles:
            k_end = total_k_tiles
        k_count = k_end - k_start

        if warp_idx == 0:
            cute.arch.setmaxregister_decrease(24)
            self.dma_warp(
                bar_full,
                bar_empty,
                cute.local_tile(mA, (self.cta_m, self.cta_k), (bidx, None, 0)),
                sA,
                cute_ext.get_cta_v_map_ab(mA, mnk_tiler, tiled_mma, "A"),
                k_start,
                k_count,
                True,
            )
        elif warp_idx == 1:
            cute.arch.setmaxregister_decrease(24)
            self.dma_warp(
                bar_full,
                bar_empty,
                cute.local_tile(mB, (self.cta_n, self.cta_k), (n_idx, None, 0)),
                sB,
                cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B"),
                k_start,
                k_count,
                False,
            )
        elif warp_idx == 2:
            cute.arch.setmaxregister_decrease(24)
            self.mma_warp(
                bar_full,
                bar_empty,
                bar_acc_full,
                bar_tmem_alloc,
                tiled_mma,
                sA,
                sB,
                tmem_base_ptr,
                acc_layout,
                self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2]),
                k_count,
            )
        elif warp_idx == 3:
            cute.arch.setmaxregister_decrease(24)
        elif warp_idx >= 4:
            cute.arch.setmaxregister_increase(128)
            self.epilog_warp(
                bar_acc_full,
                bar_tmem_alloc,
                tmem_base_ptr,
                acc_layout,
                cute.local_tile(mP, (self.cta_m, self.cta_n), (bidx, n_idx, g_idx)),
                cute.arch.thread_idx()[0] - 128,
                mP.element_type,
                utils.LayoutEnum.from_tensor(mP),
            )

    @cute.experimental.jit
    def dma_warp(
        self,
        bar_full,
        bar_empty,
        g_tile,
        s_tile,
        cta_v_map,
        k_start,
        k_count,
        is_a: cutlass.Constexpr,
    ):
        stages = self.num_ab_stage
        if cutlass.const_expr(self.use_pdl and not is_a):
            cute.arch.griddepcontrol_wait()
        empty_phase = cutlass.Int32(1)
        for idx in cutlass.range(k_count, unroll=1):
            stage = idx % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bar_full + stage,
                    cute.size_in_bytes(
                        s_tile.element_type,
                        cute.slice_(s_tile.layout, (None, None, None, 0)),
                    ),
                )
            cute_ext.tma_load(
                g_tile[None, None, k_start + idx],
                s_tile[None, None, None, stage],
                (bar_full + stage).value,
                cta_v_map=cta_v_map,
                tma_operation_type=self.tma_op,
                update_expect_tx=False,
            )
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1

    @cute.experimental.jit
    def mma_warp(
        self,
        bar_full,
        bar_empty,
        bar_acc_full,
        bar_tmem_alloc,
        tiled_mma,
        sA,
        sB,
        tmem_base_ptr,
        acc_layout,
        mma_inst_tile_k: cutlass.Constexpr,
        k_count,
    ):
        cute.arch.alloc_tmem(self.num_tmem_cols, tmem_base_ptr, is_two_cta=False)
        _tcgen05_fence(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
        accumulator = cute.make_tensor(tmem_ptr, acc_layout)[None, None, None, 0]
        mma_atom = cute.make_mma_atom(tiled_mma.op)

        full_phase = cutlass.Int32(0)
        for idx in cutlass.range(k_count, unroll=1):
            stage = idx % self.num_ab_stage
            cute.arch.mbarrier_wait(bar_full + stage, full_phase)
            _tcgen05_fence(before=False)
            for k_block in range(mma_inst_tile_k):
                mma_atom.set(
                    tcgen05.Field.ACCUMULATE, (idx > 0) if k_block == 0 else True
                )
                cute_ext.dot(
                    mma_atom,
                    cute.append_ones(sA[None, None, k_block, stage], up_to_rank=3),
                    cute.append_ones(sB[None, None, k_block, stage], up_to_rank=3),
                    accumulator,
                )
            with cute.arch.elect_one():
                tcgen05.commit(bar_empty + stage, None, self.cta_group)
            if stage == self.num_ab_stage - 1:
                full_phase = full_phase ^ 1
        with cute.arch.elect_one():
            tcgen05.commit(bar_acc_full, None, self.cta_group)

        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 1)
        _tcgen05_fence(before=False)
        cute.arch.dealloc_tmem(tmem_ptr, self.num_tmem_cols, is_two_cta=False)

    @cute.experimental.jit
    def epilog_warp(
        self,
        bar_acc_full,
        bar_tmem_alloc,
        tmem_base_ptr,
        acc_layout,
        gD_tile,
        epi_tid,
        c_dtype: cutlass.Constexpr,
        d_layout: cutlass.Constexpr,
    ):
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        _tcgen05_fence(before=False)

        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
        acc = cute.make_tensor(tmem_ptr, acc_layout)[((None, None), 0, 0, 0)]
        epi_tile = (self.cta_m, self.epi_n)
        tAcc_epi = cute.flat_divide(acc, epi_tile)
        tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(
            sm100_utils.get_tmem_load_op(
                (self.cta_m, self.cta_n, self.cta_k),
                d_layout,
                c_dtype,
                self.acc_dtype,
                epi_tile,
                False,
            ),
            tAcc_epi[None, None, 0, 0],
        )
        gD_epi = cute.flat_divide(gD_tile, epi_tile)
        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi, epi_tid)
        rAcc = cute_ext.allocate(
            self.acc_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32
        )
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)

        cute.arch.mbarrier_wait(bar_acc_full, 0)
        _tcgen05_fence(before=False)
        for c in cutlass.range_constexpr(self.num_epi_chunks):
            cute_ext.partition_and_copy(thr_t2r, tAcc_epi[None, None, 0, c], rAcc)
            cute.arch.fence_view_async_tmem_load()
            cute_ext.partition_and_copy(thr_t2r, rAcc, gD_epi[None, None, 0, c])
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()
        cute.arch.mbarrier_arrive(bar_tmem_alloc)


class _SwappedKGroupDirectGemm:
    """SM100 K-group GEMM reducing 1024-wide K-group partials sequentially in registers."""

    def __init__(
        self,
        cta_m: int,
        cta_n: int,
        cta_k: int,
        ab_stages: int,
        epi_n: int = 32,
        acc_stages: int = 2,
        use_pdl: bool = True,
    ):
        self.acc_dtype = cutlass.Float32
        self.cta_m = cta_m
        self.cta_n = cta_n
        self.cta_k = cta_k
        self.epi_n = epi_n
        self.num_epi_chunks = cta_n // epi_n
        self.num_ab_stage = ab_stages
        self.acc_stages = acc_stages
        self.use_pdl = use_pdl
        self.threads_per_cta = 256
        self.epilog_threads = 128
        self.mma_tiler_mn = (cta_m, cta_n)
        self.cta_group = tcgen05.CtaGroup.ONE
        self.tma_op = cute_ext.OperationTypeEnum.SM90_TMA_LOAD
        self.k_tiles_per_group = _K_GROUP_SIZE // cta_k
        self.num_tmem_cols = _next_tmem_cols(acc_stages * cta_n)

    @cute.experimental.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        stream: cuda_driver.CUstream,
    ):
        self.kernel(a, b, c).launch(
            grid=(
                cute.ceil_div(c.layout.shape[0], self.cta_m),
                cute.ceil_div(c.layout.shape[1], self.cta_n),
                c.layout.shape[2],
            ),
            block=(self.threads_per_cta, 1, 1),
            cluster=(1, 1, 1),
            smem=cute.Int64(utils.get_smem_capacity_in_bytes("sm_100")),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.experimental.kernel
    def kernel(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor):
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
        mnk_tiler = (self.cta_m, self.cta_n, self.cta_k)
        bidx, n_idx, l_idx = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        sA = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_a(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=1024,
        )
        sB = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_b(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=1024,
        )
        acc_layout = cute_ext.make_tmem_layout_acc(
            tiled_mma, self.mma_tiler_mn, acc_stage=self.acc_stages
        )

        bar_full = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(stages), alignment=8
        ).iterator
        bar_empty = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(stages), alignment=8
        ).iterator
        bar_acc_full = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(self.acc_stages),
            alignment=8,
        ).iterator
        bar_acc_empty = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(self.acc_stages),
            alignment=8,
        ).iterator
        bar_tmem_alloc = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=8
        ).iterator
        tmem_base_ptr = cute_ext.allocate(
            cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(1), alignment=4
        ).iterator

        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    cute.arch.mbarrier_init(bar_full + i, 2)
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                for i in range(self.acc_stages):
                    cute.arch.mbarrier_init(bar_acc_full + i, 1)
                    cute.arch.mbarrier_init(bar_acc_empty + i, self.epilog_threads)
                cute.arch.mbarrier_init(bar_tmem_alloc, 160)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        k_dim = cute.size(mA, mode=[1])
        k_tile_count = cute.ceil_div(k_dim, self.cta_k)
        num_groups = cute.ceil_div(k_tile_count, self.k_tiles_per_group)

        if warp_idx == 0:
            cute.arch.setmaxregister_decrease(24)
            self.dma_warp(
                bar_full,
                bar_empty,
                cute.local_tile(mA, (self.cta_m, self.cta_k), (bidx, None, l_idx)),
                sA,
                cute_ext.get_cta_v_map_ab(mA, mnk_tiler, tiled_mma, "A"),
                k_tile_count,
                True,
            )
        elif warp_idx == 1:
            cute.arch.setmaxregister_decrease(24)
            self.dma_warp(
                bar_full,
                bar_empty,
                cute.local_tile(mB, (self.cta_n, self.cta_k), (n_idx, None, l_idx)),
                sB,
                cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B"),
                k_tile_count,
                False,
            )
        elif warp_idx == 2:
            cute.arch.setmaxregister_decrease(24)
            self.mma_warp(
                bar_full,
                bar_empty,
                bar_acc_full,
                bar_acc_empty,
                bar_tmem_alloc,
                tiled_mma,
                sA,
                sB,
                tmem_base_ptr,
                acc_layout,
                self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2]),
                k_tile_count,
                num_groups,
            )
        elif warp_idx == 3:
            cute.arch.setmaxregister_decrease(24)
        elif warp_idx >= 4:
            cute.arch.setmaxregister_increase(232)
            self.epilog_warp(
                bar_acc_full,
                bar_acc_empty,
                bar_tmem_alloc,
                tmem_base_ptr,
                acc_layout,
                cute.local_tile(mC, (self.cta_m, self.cta_n), (bidx, n_idx, l_idx)),
                cute.arch.thread_idx()[0] - 128,
                mC.element_type,
                utils.LayoutEnum.from_tensor(mC),
                num_groups,
            )

    @cute.experimental.jit
    def dma_warp(
        self,
        bar_full,
        bar_empty,
        g_tile,
        s_tile,
        cta_v_map,
        k_tile_count,
        is_a: cutlass.Constexpr,
    ):
        stages = self.num_ab_stage
        if cutlass.const_expr(self.use_pdl and not is_a):
            cute.arch.griddepcontrol_wait()
        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bar_full + stage,
                    cute.size_in_bytes(
                        s_tile.element_type,
                        cute.slice_(s_tile.layout, (None, None, None, 0)),
                    ),
                )
            cute_ext.tma_load(
                g_tile[None, None, k_tile],
                s_tile[None, None, None, stage],
                (bar_full + stage).value,
                cta_v_map=cta_v_map,
                tma_operation_type=self.tma_op,
                update_expect_tx=False,
            )
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1
        if cutlass.const_expr(is_a and self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()
        for tail in cutlass.range(stages, unroll=1):
            stage = (tail + k_tile_count) % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1

    @cute.experimental.jit
    def mma_warp(
        self,
        bar_full,
        bar_empty,
        bar_acc_full,
        bar_acc_empty,
        bar_tmem_alloc,
        tiled_mma,
        sA,
        sB,
        tmem_base_ptr,
        acc_layout,
        mma_inst_tile_k: cutlass.Constexpr,
        k_tile_count,
        num_groups,
    ):
        cute.arch.alloc_tmem(self.num_tmem_cols, tmem_base_ptr, is_two_cta=False)
        _tcgen05_fence(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
        acc_all = cute.make_tensor(tmem_ptr, acc_layout)
        mma_atom = cute.make_mma_atom(tiled_mma.op)

        full_phase = cutlass.Int32(0)
        acc_empty_phase = cutlass.Int32(1)
        k_tile = cutlass.Int32(0)

        for g in cutlass.range(num_groups, unroll=1):
            acc_stage = g % self.acc_stages
            cute.arch.mbarrier_wait(bar_acc_empty + acc_stage, acc_empty_phase)
            accumulator = acc_all[None, None, None, acc_stage]
            g_end = k_tile + self.k_tiles_per_group
            if g_end > k_tile_count:
                g_end = k_tile_count
            first_in_group = cutlass.Int32(1)
            while k_tile < g_end:
                stage = k_tile % self.num_ab_stage
                cute.arch.mbarrier_wait(bar_full + stage, full_phase)
                _tcgen05_fence(before=False)
                for k_block in range(mma_inst_tile_k):
                    mma_atom.set(
                        tcgen05.Field.ACCUMULATE,
                        (first_in_group == 0) if k_block == 0 else True,
                    )
                    cute_ext.dot(
                        mma_atom,
                        cute.append_ones(sA[None, None, k_block, stage], up_to_rank=3),
                        cute.append_ones(sB[None, None, k_block, stage], up_to_rank=3),
                        accumulator,
                    )
                first_in_group = cutlass.Int32(0)
                with cute.arch.elect_one():
                    tcgen05.commit(bar_empty + stage, None, self.cta_group)
                if stage == self.num_ab_stage - 1:
                    full_phase = full_phase ^ 1
                k_tile = k_tile + 1
            with cute.arch.elect_one():
                tcgen05.commit(bar_acc_full + acc_stage, None, self.cta_group)
            if acc_stage == self.acc_stages - 1:
                acc_empty_phase = acc_empty_phase ^ 1

        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 1)
        _tcgen05_fence(before=False)
        cute.arch.dealloc_tmem(tmem_ptr, self.num_tmem_cols, is_two_cta=False)

    @cute.experimental.jit
    def epilog_warp(
        self,
        bar_acc_full,
        bar_acc_empty,
        bar_tmem_alloc,
        tmem_base_ptr,
        acc_layout,
        gD_tile,
        epi_tid,
        c_dtype: cutlass.Constexpr,
        d_layout: cutlass.Constexpr,
        num_groups,
    ):
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        _tcgen05_fence(before=False)

        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
        acc_all = cute.make_tensor(tmem_ptr, acc_layout)
        epi_tile = (self.cta_m, self.epi_n)
        tAcc0_epi = cute.flat_divide(acc_all[((None, None), 0, 0, 0)], epi_tile)
        tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(
            sm100_utils.get_tmem_load_op(
                (self.cta_m, self.cta_n, self.cta_k),
                d_layout,
                c_dtype,
                self.acc_dtype,
                epi_tile,
                False,
            ),
            tAcc0_epi[None, None, 0, 0],
        )
        gD_epi = cute.flat_divide(gD_tile, epi_tile)
        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi, epi_tid)
        rAcc = cute_ext.allocate(
            self.acc_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32
        )
        rTotal_chunks = [
            cute_ext.allocate(
                self.acc_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32
            )
            for _ in range(self.num_epi_chunks)
        ]
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)

        acc_full_phase = cutlass.Int32(0)
        for g in cutlass.range(num_groups, unroll=1):
            acc_stage = g % self.acc_stages
            cute.arch.mbarrier_wait(bar_acc_full + acc_stage, acc_full_phase)
            _tcgen05_fence(before=False)
            tAcc_epi = cute.flat_divide(
                acc_all[((None, None), 0, 0, acc_stage)], epi_tile
            )
            for c in cutlass.range_constexpr(self.num_epi_chunks):
                cute_ext.partition_and_copy(thr_t2r, tAcc_epi[None, None, 0, c], rAcc)
                cute.arch.fence_view_async_tmem_load()
                if g == 0:
                    rTotal_chunks[c].store(rAcc.load())
                else:
                    rTotal_chunks[c].store(rTotal_chunks[c].load() + rAcc.load())
            _tcgen05_fence(before=True)
            cute.arch.mbarrier_arrive(bar_acc_empty + acc_stage)
            if acc_stage == self.acc_stages - 1:
                acc_full_phase = acc_full_phase ^ 1

        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        for c in cutlass.range_constexpr(self.num_epi_chunks):
            cute_ext.partition_and_copy(
                thr_t2r, rTotal_chunks[c], gD_epi[None, None, 0, c]
            )


@cute.experimental.jit
def _run_gemm(
    op: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    stream: cuda_driver.CUstream,
):
    op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[1, 2, 0])),
        cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0])),
        stream,
    )


def _to_dyn(t: torch.Tensor, leading_dim: int) -> cute.Tensor:
    return from_dlpack(t, assumed_align=16).mark_layout_dynamic(leading_dim=leading_dim)


_COMPILE_CACHE: dict = {}


def _compile_gemm(kind: str, cta_m: int, cta_n: int, cta_k: int, stages: int, device):
    key = (kind, cta_m, cta_n, cta_k, stages, _PDL)
    compiled = _COMPILE_CACHE.get(key)
    if compiled is not None:
        return compiled
    if kind == "partials":
        op = _SwappedKGroupPartialsGemm(
            cta_m, cta_n, cta_k, stages, epi_n=32, use_pdl=_PDL
        )
        out_batch = 2
    else:
        op = _SwappedKGroupDirectGemm(
            cta_m, cta_n, cta_k, stages, epi_n=32, acc_stages=2, use_pdl=_PDL
        )
        out_batch = 1
    a_r = torch.empty((1, 128, 128), dtype=torch.bfloat16, device=device)
    b_r = torch.empty((1, 128, 128), dtype=torch.bfloat16, device=device)
    c_r = torch.empty(
        (out_batch, 128, 128), dtype=torch.float32, device=device
    ).transpose(-2, -1)
    stream = cuda_driver.CUstream(torch.cuda.current_stream(device).cuda_stream)
    compiled = cute_ext.compile(
        _run_gemm, op, _to_dyn(a_r, 2), _to_dyn(b_r, 2), _to_dyn(c_r, 1), stream
    )
    _COMPILE_CACHE[key] = compiled
    return compiled


def linear_k_group_partials_sm100(
    flat: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    m, k = flat.shape
    n = weight.shape[0]
    groups = (k + _K_GROUP_SIZE - 1) // _K_GROUP_SIZE
    partials = torch.empty((groups, m, n), device=flat.device, dtype=torch.float32)
    k128 = (k % 128) == 0
    if m <= 256 or (n % 128) != 0:
        cfg = (64, 64, 128, 4) if k128 else (64, 64, 64, 6)
    elif m <= 512:
        cfg = (128, 64, 128, 4) if k128 else (128, 64, 64, 6)
    elif m <= 1280:
        cfg = (128, 128, 64, 6)
    else:
        cfg = (128, 256, 64, 4)
    compiled = _compile_gemm("partials", *cfg, flat.device)
    stream = cuda_driver.CUstream(torch.cuda.current_stream(flat.device).cuda_stream)
    compiled(
        _to_dyn(weight.unsqueeze(0), 2),
        _to_dyn(flat.unsqueeze(0), 2),
        _to_dyn(partials.transpose(-2, -1), 1),
        stream,
    )
    return partials


def linear_k_groups_sm100(
    flat: torch.Tensor, weight: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    m, k = flat.shape
    n = weight.shape[0]
    if out is None:
        out = torch.empty((m, n), device=flat.device, dtype=torch.float32)
    k128 = (k % 128) == 0
    if m <= 2560:
        cfg = (128, 64, 128, 4) if k128 else (128, 64, 64, 6)
    elif m <= 6144:
        cfg = (128, 128, 64, 6)
    else:
        cfg = (128, 192, 64, 5)
    compiled = _compile_gemm("direct", *cfg, flat.device)
    stream = cuda_driver.CUstream(torch.cuda.current_stream(flat.device).cuda_stream)
    compiled(
        _to_dyn(weight.unsqueeze(0), 2),
        _to_dyn(flat.unsqueeze(0), 2),
        _to_dyn(out.unsqueeze(0).transpose(-2, -1), 1),
        stream,
    )
    return out
