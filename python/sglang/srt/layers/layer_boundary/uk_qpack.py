"""Fused 16-Head W_UK BMM + q_pe RoPE + Unscaled FP8 Query Pack for SM100/SM103 MLA decode.

Replaces both `q_absorb` (`torch.bmm(q_nope.transpose(0, 1), w_kc)`) and `RopeQuantizeKernel`
(Q-part: `q_nope_out -> FP8`, `RoPE(q_pe) -> FP8`) with a single tcgen05 Swap-AB batched GEMM
(`UkQpackKernel`):
  - Epilogue rounds FP32 accumulators -> BF16 -> unscaled FP8 (E4M3FN) directly into `q_fp8[t, h, 0:512]`.
  - Computes `RoPE(q_pe) -> FP8` directly into `q_fp8[t, h, 512:576]` (supporting both interleaved
    `is_neox=False` and NeoX `is_neox=True` rotary embeddings).
  - Supports `M <= 64` (`mma_n=64`, 128 CTAs) and `65 <= M <= 128` (`mma_n=128`, 128 CTAs).
"""
from __future__ import annotations

import functools
import torch
import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32, Uint8, Uint16, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op

from flashinfer.gemm.kernels import dense_bf16_gemm_sm100_splitk as fisk

_ROPE_DIM = 64
_NOPE_DIM = 512
X1W_MMA_N = 128


@dsl_user_op
def _fma_rn(a: Float32, b: Float32, c: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip), c.ir_value(loc=loc, ip=ip)],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
        )
    )


@dsl_user_op
def _mul_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
        )
    )


@dsl_user_op
def _neg(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [a.ir_value(loc=loc, ip=ip)],
            "neg.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
        )
    )


@dsl_user_op
def _fp32x2_to_fp8x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint16:
    # PTX cvt.rn.satfinite.e4m3x2.f32 d, b, a -> low byte = e4m3(a), high byte = e4m3(b)
    return Uint16(
        llvm.inline_asm(
            T.i16(),
            [lo.ir_value(loc=loc, ip=ip), hi.ir_value(loc=loc, ip=ip)],
            "cvt.rn.satfinite.e4m3x2.f32 $0, $2, $1;",
            "=h,f,f",
            has_side_effects=False,
            is_align_stack=False,
        )
    )


def _asm_void(args, text, cons):
    llvm.inline_asm(
        None, args, text, cons,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _bar_sync(bar_id: int, count: int, *, loc=None, ip=None):
    _asm_void([], f"bar.sync {bar_id}, {count};", "")


@dsl_user_op
def _copy_pack(saddr, gaddr, *, loc=None, ip=None):
    _asm_void(
        [saddr.ir_value(loc=loc, ip=ip), gaddr.ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 a, b, c, d; ld.shared.v4.b32 {a, b, c, d}, [$0];"
        " st.global.v4.b32 [$1], {a, b, c, d}; }",
        "r,l",
    )


class UkQpackKernel:
    """Swap-AB batched tcgen05 GEMM for W_UK (16 heads) + fused q_pe RoPE + unscaled FP8 pack."""

    def __init__(
        self,
        *,
        cta_m: int = 64,
        cta_n: int = 64,
        cta_k: int = 64,
        num_ab_stage: int = 3,
        num_heads: int = 16,
        is_neox: bool = False,
        arch: str = "sm_100",
        trigger: str = "early",
        qpe_mode: str = "",
        epi_mode: str = "",
    ) -> None:
        self.cta_m = cta_m
        self.cta_n = cta_n
        self.cta_k = cta_k
        self.num_ab_stage = num_ab_stage
        self.num_heads = num_heads
        self.is_neox = is_neox
        self.arch = arch
        self.trigger = trigger
        self.qpe_mode = qpe_mode or ("split" if cta_n == X1W_MMA_N else "w3")
        self.epi_mode = epi_mode or "staged"
        self.acc_dtype = Float32
        self.cta_group = tcgen05.CtaGroup.ONE
        self.mma_tiler_mn = (cta_m, cta_n)
        self.tma_op = cute_ext.OperationTypeEnum.SM90_TMA_LOAD
        self.threads_per_cta = 256
        self.num_tmem_cols = 256
        self.max_heads_per_warp = num_heads

    @cute.experimental.jit
    def __call__(
        self,
        a: cute.Tensor,          # (L_nope=512, P=192, H=16) bf16
        b: cute.Tensor,          # (M, P=192, H=16) bf16
        c: cute.Tensor,          # (L_nope=512, M, H=16) uint8 view of mqa[..., :512]
        positions: cute.Tensor,  # (M,) int64
        q_pe: cute.Tensor,       # (M, H=16, 64) bf16
        rope: cute.Tensor,       # (max_pos, 64) bf16/f32
        mqa: cute.Tensor,        # (M, H=16, 576) uint8 view of fp8 output
        stream: _cuda.CUstream,
    ):
        grid = (
            cute.ceil_div(c.layout.shape[0], self.cta_m),
            cute.ceil_div(c.layout.shape[1], self.cta_n),
            c.layout.shape[2],
        )
        smem_cap = utils.get_smem_capacity_in_bytes(self.arch)
        self.kernel(a, b, c, positions, q_pe, rope, mqa).launch(
            grid=grid,
            block=(self.threads_per_cta, 1, 1),
            smem=cute.Int64(smem_cap),
            stream=stream,
            use_pdl=True,
        )

    @cute.experimental.kernel
    def kernel(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        positions: cute.Tensor,
        q_pe: cute.Tensor,
        rope: cute.Tensor,
        mqa: cute.Tensor,
    ):
        stages = self.num_ab_stage
        ab_dtype = mA.element_type
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            ab_dtype, ab_dtype,
            utils.LayoutEnum.from_tensor(mA).mma_major_mode(),
            utils.LayoutEnum.from_tensor(mB).mma_major_mode(),
            self.acc_dtype, self.cta_group, self.mma_tiler_mn,
        )
        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        c_tiler_mn = (self.cta_m, self.cta_n)
        bidx, n_idx, l_idx = cute.arch.block_idx()
        gx, gy, gz = cute.arch.grid_dim()
        cta_linear = bidx + gx * (n_idx + gy * l_idx)
        num_ctas = gx * gy * gz
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        sA = cute_ext.allocate(
            ab_dtype, cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_a(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=1024,
        )
        sB = cute_ext.allocate(
            ab_dtype, cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_b(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=1024,
        )
        acc_layout = cute_ext.make_tmem_layout_acc(tiled_mma, self.mma_tiler_mn, acc_stage=1)

        def _bar(n):
            return cute_ext.allocate(
                cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(n), alignment=8
            ).iterator

        bar_full = _bar(stages)
        bar_empty = _bar(stages)
        bar_mma_epilog = _bar(1)
        bar_tmem_alloc = _bar(1)
        tmem_base_ptr = cute_ext.allocate(
            cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(1), alignment=4
        ).iterator
        staging = None
        if const_expr(self.epi_mode == "staged"):
            staging = cute_ext.allocate(
                Uint8, cute.AddressSpace.smem,
                cute.make_layout((self.cta_m, self.cta_n), stride=(1, self.cta_m)),
                alignment=128,
            )

        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    cute.arch.mbarrier_init(bar_full + i, 2)
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem_alloc, 160)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        k_tile_count = cute.size(mA, mode=[1]) // self.cta_k

        if warp_idx == 0:
            self.dma_warp(
                bar_full, bar_empty,
                cute.local_tile(mA, (self.cta_m, self.cta_k), (bidx, None, l_idx)), sA,
                cute_ext.get_cta_v_map_ab(mA, mnk_tiler, tiled_mma, "A"), k_tile_count, True,
            )
        elif warp_idx == 1:
            if const_expr(self.qpe_mode == "split"):
                self.dma_b_qpe_warp(
                    bar_full, bar_empty,
                    cute.local_tile(mB, (self.cta_n, self.cta_k), (n_idx, None, l_idx)), sB,
                    cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B"), k_tile_count,
                    positions, q_pe, rope, mqa, 2 * cta_linear + 1, 2 * num_ctas,
                )
            else:
                self.dma_warp(
                    bar_full, bar_empty,
                    cute.local_tile(mB, (self.cta_n, self.cta_k), (n_idx, None, l_idx)), sB,
                    cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B"), k_tile_count, False,
                )
        elif warp_idx == 2:
            self.mma_warp(
                bar_full, bar_empty, bar_mma_epilog, bar_tmem_alloc, tiled_mma, sA, sB,
                tmem_base_ptr, acc_layout,
                self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2]), k_tile_count,
            )
        elif warp_idx == 3:
            if const_expr(self.qpe_mode == "split"):
                self.qpe_warp(positions, q_pe, rope, mqa, 2 * cta_linear, 2 * num_ctas)
            elif const_expr(self.qpe_mode == "w3"):
                self.qpe_warp(positions, q_pe, rope, mqa, cta_linear, num_ctas)
        elif warp_idx >= 4:
            if const_expr(self.epi_mode == "staged"):
                self.epilog_warp_staged(
                    bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr, acc_layout,
                    cute.local_tile(mC, c_tiler_mn, (bidx, n_idx, l_idx)),
                    cute.arch.thread_idx()[0] - 128, utils.LayoutEnum.from_tensor(mC),
                    staging, mqa, bidx, n_idx, l_idx,
                )
            else:
                self.epilog_warp(
                    bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr, acc_layout,
                    cute.local_tile(mC, c_tiler_mn, (bidx, n_idx, l_idx)),
                    cute.arch.thread_idx()[0] - 128, utils.LayoutEnum.from_tensor(mC),
                )

    @cute.experimental.jit
    def dma_warp(
        self, bar_full, bar_empty, g_tile: cute.Tensor, s_tile: cute.Tensor,
        cta_v_map: cute.Layout, k_tile_count: cutlass.Int32, is_a: cutlass.Constexpr,
    ):
        stages = self.num_ab_stage
        if cutlass.const_expr(not is_a):
            cute.arch.griddepcontrol_wait()
        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bar_full + stage,
                    cute.size_in_bytes(s_tile.element_type, cute.slice_(s_tile.layout, (None, None, None, 0))),
                )
            cute_ext.tma_load(
                g_tile[None, None, k_tile], s_tile[None, None, None, stage],
                (bar_full + stage).value, cta_v_map=cta_v_map,
                tma_operation_type=self.tma_op, update_expect_tx=False,
            )
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1
        if cutlass.const_expr(is_a and self.trigger == "early"):
            cute.arch.griddepcontrol_launch_dependents()
        for tail in cutlass.range(stages, unroll=1):
            stage = (tail + k_tile_count) % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1

    @cute.experimental.jit
    def dma_b_qpe_warp(
        self, bar_full, bar_empty, g_tile: cute.Tensor, s_tile: cute.Tensor,
        cta_v_map: cute.Layout, k_tile_count: cutlass.Int32,
        positions: cute.Tensor, q_pe: cute.Tensor, rope: cute.Tensor, mqa: cute.Tensor,
        vwarp: Int32, num_vwarps: Int32,
    ):
        stages = self.num_ab_stage
        cute.arch.griddepcontrol_wait()
        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bar_full + stage,
                    cute.size_in_bytes(s_tile.element_type, cute.slice_(s_tile.layout, (None, None, None, 0))),
                )
            cute_ext.tma_load(
                g_tile[None, None, k_tile], s_tile[None, None, None, stage],
                (bar_full + stage).value, cta_v_map=cta_v_map,
                tma_operation_type=self.tma_op, update_expect_tx=False,
            )
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1
        self.qpe_warp(positions, q_pe, rope, mqa, vwarp, num_vwarps)
        for tail in cutlass.range(stages, unroll=1):
            stage = (tail + k_tile_count) % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1

    @cute.experimental.jit
    def mma_warp(
        self, bar_full, bar_empty, bar_mma_epilog, bar_tmem_alloc,
        tiled_mma: cute.TiledMma, sA: cute.Tensor, sB: cute.Tensor, tmem_base_ptr,
        acc_layout: cutlass.Constexpr, mma_inst_tile_k: cutlass.Constexpr,
        k_tile_count: cutlass.Int32,
    ):
        num_tmem_cols = self.num_tmem_cols
        cute.arch.alloc_tmem(num_tmem_cols, tmem_base_ptr, is_two_cta=False)
        fisk._tcgen05_fence(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
        accumulator = cute.make_tensor(tmem_ptr, acc_layout)[None, None, None, 0]
        mma_atom = cute.make_mma_atom(tiled_mma.op)
        full_phase = cutlass.Int32(0)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % self.num_ab_stage
            cute.arch.mbarrier_wait(bar_full + stage, full_phase)
            fisk._tcgen05_fence(before=False)
            for k_block in range(mma_inst_tile_k):
                mma_atom.set(tcgen05.Field.ACCUMULATE, (k_tile != 0) or (k_block != 0))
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
            tcgen05.commit(bar_mma_epilog, None, self.cta_group)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 1)
        fisk._tcgen05_fence(before=False)
        cute.arch.dealloc_tmem(tmem_ptr, num_tmem_cols, is_two_cta=False)

    @cute.experimental.jit
    def epilog_warp(
        self, bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr, acc_layout: cutlass.Constexpr,
        gD_tile: cute.Tensor, epi_tid: cutlass.Int32, d_layout: cutlass.Constexpr,
    ):
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        fisk._tcgen05_fence(before=False)
        acc_view = cute.make_tensor(
            cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr), acc_layout
        )[((None, None), 0, 0, 0)]
        epi_tile = (self.cta_m, self.cta_n)
        tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(
            sm100_utils.get_tmem_load_op(
                (self.cta_m, self.cta_n, self.cta_k), d_layout, BFloat16,
                self.acc_dtype, epi_tile, False,
            ),
            acc_view,
        )
        gD_epi = cute.flat_divide(gD_tile, epi_tile)
        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi, epi_tid)
        rAcc = cute_ext.allocate(self.acc_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32)
        rD = cute_ext.allocate(Float8E4M3FN, cute.AddressSpace.rmem, rmem_layout, alignment=32)
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)
        cute.arch.mbarrier_wait(bar_mma_epilog, 0)
        fisk._tcgen05_fence(before=False)
        cute_ext.partition_and_copy(thr_t2r, acc_view, rAcc)
        cute.arch.fence_view_async_tmem_load()
        fisk._tcgen05_fence(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        # Match cuBLAS BF16 round -> unscaled FP8 (q_scale = 1.0)
        rD.store(rAcc.load().to(BFloat16).to(Float32).to(Float8E4M3FN))
        cute_ext.partition_and_copy(thr_t2r, cute.recast_tensor(rD, Uint8), gD_epi[None, None, 0, 0])
        if cutlass.const_expr(self.trigger == "late"):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.experimental.jit
    def epilog_warp_staged(
        self, bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr, acc_layout: cutlass.Constexpr,
        gD_tile: cute.Tensor, epi_tid: cutlass.Int32, d_layout: cutlass.Constexpr,
        staging: cute.Tensor, mqa: cute.Tensor, bidx: Int32, n_idx: Int32, l_idx: Int32,
    ):
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        fisk._tcgen05_fence(before=False)
        acc_view = cute.make_tensor(
            cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr), acc_layout
        )[((None, None), 0, 0, 0)]
        epi_tile = (self.cta_m, self.cta_n)
        tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(
            sm100_utils.get_tmem_load_op(
                (self.cta_m, self.cta_n, self.cta_k), d_layout, BFloat16,
                self.acc_dtype, epi_tile, False,
            ),
            acc_view,
        )
        gD_epi = cute.flat_divide(gD_tile, epi_tile)
        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi, epi_tid)
        rAcc = cute_ext.allocate(self.acc_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32)
        rD = cute_ext.allocate(Float8E4M3FN, cute.AddressSpace.rmem, rmem_layout, alignment=32)
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)
        cute.arch.mbarrier_wait(bar_mma_epilog, 0)
        fisk._tcgen05_fence(before=False)
        cute_ext.partition_and_copy(thr_t2r, acc_view, rAcc)
        cute.arch.fence_view_async_tmem_load()
        fisk._tcgen05_fence(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        rD.store(rAcc.load().to(BFloat16).to(Float32).to(Float8E4M3FN))
        cute_ext.partition_and_copy(thr_t2r, cute.recast_tensor(rD, Uint8), staging)
        _bar_sync(1, 128)
        num_tokens = mqa.shape[0]
        tok0 = n_idx * self.cta_n
        row_packs = self.cta_m // 16
        tok_stride = self.num_heads * (_NOPE_DIM + _ROPE_DIM)
        sbase = staging.iterator.toint()
        gbase = (
            mqa.iterator.toint()
            + cutlass.Int64(l_idx) * cutlass.Int64(_NOPE_DIM + _ROPE_DIM)
            + cutlass.Int64(bidx) * cutlass.Int64(self.cta_m)
        )
        for it in cutlass.range_constexpr((self.cta_n * row_packs + 127) // 128):
            pack = it * 128 + epi_tid
            tok = pack // row_packs
            c = pack - tok * row_packs
            if tok < self.cta_n and tok0 + tok < num_tokens:
                _copy_pack(
                    sbase + tok * self.cta_m + c * 16,
                    gbase + cutlass.Int64(tok0 + tok) * cutlass.Int64(tok_stride) + cutlass.Int64(c * 16),
                )
        if cutlass.const_expr(self.trigger == "late"):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def qpe_warp(
        self, positions: cute.Tensor, q_pe: cute.Tensor, q_pe_rope_cache: cute.Tensor,
        mqa_output: cute.Tensor, cta_linear: Int32, num_ctas: Int32,
    ):
        lane_id = cute.arch.lane_idx()
        cute.arch.griddepcontrol_wait()
        num_tokens = positions.shape[0]
        wpt = num_ctas // num_tokens
        for token_id in cutlass.range(cta_linear // wpt, num_tokens, num_ctas // wpt, unroll=1):
            raw_pos = positions[token_id]
            pos = cutlass.Int64(0) if raw_pos < 0 else raw_pos
            h0 = cta_linear % wpt
            q0s = cute.make_rmem_tensor(self.max_heads_per_warp, Float32)
            q1s = cute.make_rmem_tensor(self.max_heads_per_warp, Float32)
            for k in cutlass.range_constexpr(self.max_heads_per_warp):
                head_id = h0 + k * wpt
                if head_id < self.num_heads:
                    if cutlass.const_expr(self.is_neox):
                        q0s[k] = q_pe[token_id, head_id, lane_id].to(Float32)
                        q1s[k] = q_pe[token_id, head_id, 32 + lane_id].to(Float32)
                    else:
                        q0s[k] = q_pe[token_id, head_id, 2 * lane_id].to(Float32)
                        q1s[k] = q_pe[token_id, head_id, 2 * lane_id + 1].to(Float32)
            rCos = q_pe_rope_cache[pos, lane_id].to(Float32)
            rSin = q_pe_rope_cache[pos, 32 + lane_id].to(Float32)
            for k in cutlass.range_constexpr(self.max_heads_per_warp):
                head_id = h0 + k * wpt
                if head_id < self.num_heads:
                    q0 = q0s[k]
                    q1 = q1s[k]
                    r0 = _fma_rn(q0, rCos, _neg(_mul_rn(q1, rSin)))
                    r1 = _fma_rn(q1, rCos, _mul_rn(q0, rSin))
                    pair = _fp32x2_to_fp8x2(r0, r1)
                    if cutlass.const_expr(self.is_neox):
                        mqa_output[token_id, head_id, 512 + lane_id] = Uint8(pair & Uint16(0xFF))
                        mqa_output[token_id, head_id, 544 + lane_id] = Uint8(pair >> Uint16(8))
                    else:
                        mqa_output[token_id, head_id, 512 + 2 * lane_id] = Uint8(pair & Uint16(0xFF))
                        mqa_output[token_id, head_id, 513 + 2 * lane_id] = Uint8(pair >> Uint16(8))


@cute.experimental.jit
def _uk_call(
    gemm_op: cutlass.Constexpr,
    a: cute.Tensor, b: cute.Tensor, c: cute.Tensor,
    positions: cute.Tensor, q_pe: cute.Tensor, rope: cute.Tensor, mqa: cute.Tensor,
    stream: _cuda.CUstream,
):
    sel = lambda t, m: cute.make_tensor(t.iterator, cute.select(t.layout, mode=m))  # noqa: E731
    gemm_op(
        sel(a, [1, 2, 0]), sel(b, [2, 1, 0]), sel(c, [1, 2, 0]),
        positions, q_pe, rope, mqa, stream,
    )


def _detect_leading_dim_any(t: torch.Tensor) -> int:
    for dim in range(t.dim() - 1, -1, -1):
        if t.stride(dim) == 1:
            return dim
    raise ValueError("tensor has no stride-1 dimension")


def _dyn(t: torch.Tensor, align: int = 16):
    return from_dlpack(t.detach(), assumed_align=align).mark_layout_dynamic(
        leading_dim=_detect_leading_dim_any(t)
    )


_COMPILED_UK: dict = {}


def run_uk_qpack(
    w_kc: torch.Tensor,          # [H=16, P=192, L=512] bf16
    q_nope: torch.Tensor,        # [M, H=16, P=192] bf16 (stride(-1)==1)
    q_pe: torch.Tensor,          # [M, H=16, 64] bf16 (stride(-1)==1)
    positions: torch.Tensor,     # [M] int64
    cos_sin_cache: torch.Tensor, # [max_pos, 64] bf16 or fp32
    is_neox: bool,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute fused q_nope @ w_kc -> FP8[0:512] + RoPE(q_pe) -> FP8[512:576] in one kernel."""
    m, h, p = q_nope.shape
    assert h == 16 and p == 192 and w_kc.shape == (16, 192, 512)
    assert 1 <= m <= 128
    if out is None:
        out = torch.empty((m, h, _NOPE_DIM + _ROPE_DIM), dtype=torch.float8_e4m3fn, device=q_nope.device)

    mma_n = X1W_MMA_N if m > 64 else next(n for n in (8, 16, 32, 48, 64) if n >= m)
    w_t = w_kc.transpose(1, 2)               # [16, 512, 192] -> A
    q_t = q_nope.transpose(0, 1).transpose(1, 2)  # [16, 192, M] -> B
    c_u8 = out.view(torch.uint8)[..., :_NOPE_DIM].transpose(0, 1).transpose(1, 2)  # [16, 512, M]
    mqa_u8 = out.view(torch.uint8)           # [M, 16, 576]
    pos_i64 = positions if positions.dtype == torch.int64 else positions.to(torch.int64)

    a_c = _dyn(w_t, 16)
    b_c = _dyn(q_t, 16)
    c_c = _dyn(c_u8, 16)
    pos_c = _dyn(pos_i64, 8)
    qpe_c = _dyn(q_pe, 2)
    rope_c = _dyn(cos_sin_cache, 2)
    mqa_c = _dyn(mqa_u8, 16)

    dev = q_nope.device.index
    key = (
        dev, mma_n, bool(is_neox), cos_sin_cache.dtype,
        _detect_leading_dim_any(w_t), _detect_leading_dim_any(q_t), _detect_leading_dim_any(c_u8),
    )
    fn = _COMPILED_UK.get(key)
    if fn is None:
        gemm = UkQpackKernel(
            cta_m=64, cta_n=mma_n, cta_k=64, num_ab_stage=3,
            num_heads=16, is_neox=bool(is_neox), arch="sm_100",
        )
        with torch.cuda.device(dev):
            fn = cute_ext.compile(
                _uk_call, gemm, a_c, b_c, c_c, pos_c, qpe_c, rope_c, mqa_c,
                _cuda.CUstream(torch.cuda.current_stream().cuda_stream),
            )
        _COMPILED_UK[key] = fn

    fn(
        a_c, b_c, c_c, pos_c, qpe_c, rope_c, mqa_c,
        _cuda.CUstream(torch.cuda.current_stream(q_nope.device).cuda_stream),
    )
    return out
