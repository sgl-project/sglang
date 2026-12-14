# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""The Ergo attention QKV projection with the per-head q/k RMSNorm, the interleaved
RoPE and the K/V cache store in the GEMM's epilogue (SGLANG_OPT_ERGO_QKV_GEMM_EPILOGUE).

The main loop is ``dense_bf16_gemm_warp_splitk``'s, unchanged. The grid is
launched in clusters of ``head_dim / output_tile`` CTAs, one cluster per head
and token tile. Each CTA still writes its bf16 [token_tile, output_tile] tile of
``qkv``, and also sends each token's bf16 values (as fp32) to the CTA of the
cluster that finishes that token (DSMEM); after a cluster barrier every CTA runs
``_fused_qk_rmsnorm_rope_kv_kernel`` on its ``token_tile / cluster_size`` rows of
the head, op for op:

  * sum of squares: element ``j * 32 + lane`` of the head in lane ``lane`` of
    Triton warp ``j``; per warp the butterfly 16, 8, 4, 2, 1 (the first level a
    fused multiply-add, equal to an add since a bf16 square is exact in fp32),
    then ``(w0 + w2) + (w1 + w3)`` across the four warps, as Triton 3.8 reduces
    a 128-wide block with num_warps 4 (read from its PTX);
  * ``rms = sqrt.approx.ftz(div.full(sum, 128) + eps)``, ``div.full(x, rms) * w``
    rounded to bf16;
  * RoPE: ``fma(x, cos, -(y * sin))`` / ``fma(y, cos, x * sin)`` (products
    rounded), rounded to bf16;
  * Q is stored as those bf16 values (the attention kernels take a BF16 Q);
  * FP8 K/V: ``cvt.rn.satfinite`` of ``x * div.rn(1, scale)``. With a BF16 cache
    (``store_fp8_kv=False``: SGLANG_OPT_SWA_KV_CACHE_DTYPE's BF16 window sub-pool)
    K and V are stored as those bf16 values, unscaled, as the Triton kernel does
    for that cache.

so Q and the cache bytes equal the GEMM followed by the Triton kernel, bit for
bit, whenever the GEMM bits match (same k_tile as the autotuned warp split-K).
The separate launch (64 per target step) goes away. cache_loc, positions, the
RoPE table rows and the norm weights are loaded before the main loop. By default
the grid never triggers its dependents early (they launch at its exit); with
``early_trigger`` (SGLANG_OPT_ERGO_QKV_GEMM_EARLY_TRIGGER) the compute warps trigger
them when the main loop ends, so whatever PDL-launched kernel follows (the Prims-TS
attention planned with use_pdl, or the trtllm-gen decode fallback, which FlashInfer
launches with PDL by default) sets up during the epilogue. Either way the attention
reads what the epilogue writes only after its griddepcontrol.wait, which waits for
this grid to complete.
"""

from __future__ import annotations

import functools

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import torch as _torch
from cutlass import const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import warp
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.experimental import primitives as prims

from sglang.kernels.ops.gemm.dense_bf16_gemm_warp_splitk import (
    _A_LOADER_WARPS,
    _COMPUTE_WARPS,
    _MAILBOX_GROUP_VALUES,
    _MAILBOX_PADDED_GROUP_VALUES,
    _MAX_M,
    _MMA_SHAPE,
    CpAsyncWarpSplitKKernel,
    WarpSplitKTactic,
    _a_fragment_offset,
    _b_pair_offset,
    _issue_weight_tile,
    _l2_policy_evict_first,
    _ldmatrix_x4,
    _make_smem_layout,
    _partial_offset,
    _smem_bytes,
    validate_inputs,
    validate_tactic,
)

HEAD_DIM = 128


def _asm(ret_type, operands, text, constraints, side_effects=False):
    return llvm.inline_asm(
        ret_type,
        operands,
        text,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _f32_op2(a, b, op: str, *, loc=None, ip=None):
    """``op.f32 d, a, b`` exactly as written (``.rn`` forms are never contracted)."""
    return cutlass.Float32(
        _asm(
            cutlass.Float32.mlir_type,
            [
                cutlass.Float32(a).ir_value(loc=loc, ip=ip),
                cutlass.Float32(b).ir_value(loc=loc, ip=ip),
            ],
            f"{op}.f32 $0, $1, $2;",
            "=f,f,f",
        )
    )


@dsl_user_op
def _fma_rn(a, b, c, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            cutlass.Float32.mlir_type,
            [
                cutlass.Float32(a).ir_value(loc=loc, ip=ip),
                cutlass.Float32(b).ir_value(loc=loc, ip=ip),
                cutlass.Float32(c).ir_value(loc=loc, ip=ip),
            ],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
        )
    )


@dsl_user_op
def _sqrt_approx_ftz(a, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            cutlass.Float32.mlir_type,
            [cutlass.Float32(a).ir_value(loc=loc, ip=ip)],
            "sqrt.approx.ftz.f32 $0, $1;",
            "=f,f",
        )
    )


@dsl_user_op
def _neg(a, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            cutlass.Float32.mlir_type,
            [cutlass.Float32(a).ir_value(loc=loc, ip=ip)],
            "neg.f32 $0, $1;",
            "=f,f",
        )
    )


@dsl_user_op
def _shfl_bfly(a, offset: int, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            cutlass.Float32.mlir_type,
            [cutlass.Float32(a).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 t; mov.b32 t, $1; "
            f"shfl.sync.bfly.b32 t, t, {offset}, 31, -1; mov.b32 $0, t; }}",
            "=f,f",
            side_effects=True,
        )
    )


@dsl_user_op
def _cluster_arrive_relaxed(*, loc=None, ip=None):
    _asm(None, [], "barrier.cluster.arrive.relaxed.aligned;", "", side_effects=True)


@dsl_user_op
def _cluster_arrive_release(*, loc=None, ip=None):
    _asm(None, [], "barrier.cluster.arrive.release.aligned;", "", side_effects=True)


@dsl_user_op
def _cluster_wait_acquire(*, loc=None, ip=None):
    _asm(None, [], "barrier.cluster.wait.acquire.aligned;", "", side_effects=True)


@dsl_user_op
def _store_cluster_f32(smem_ptr, rank, value, *, loc=None, ip=None):
    """Store ``value`` at ``smem_ptr``'s offset in CTA ``rank`` of the cluster."""
    _asm(
        None,
        [
            smem_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            cutlass.Int32(rank).ir_value(loc=loc, ip=ip),
            cutlass.Float32(value).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b32 r; mapa.shared::cluster.u32 r, $0, $1; "
        "st.shared::cluster.f32 [r], $2; }",
        "r,r,f",
        side_effects=True,
    )


@dsl_user_op
def _store_fp8_satfinite(ptr, value, valid, *, loc=None, ip=None):
    """``if (valid) *ptr = __nv_fp8_e4m3(value)`` (cvt.rn.satfinite), one byte."""
    _asm(
        None,
        [
            ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            cutlass.Float32(value).ir_value(loc=loc, ip=ip),
            cutlass.Int32(valid).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b16 t; .reg .pred p; setp.ne.s32 p, $2, 0; "
        "cvt.rn.satfinite.e4m3x2.f32 t, $1, $1; @p st.global.b8 [$0], t; }",
        "l,f,r",
        side_effects=True,
    )


@dsl_user_op
def _store_bf16_pred(ptr, value, valid, *, loc=None, ip=None):
    """``if (valid) *ptr = __float2bfloat16_rn(value)``, two bytes: the BF16 twin of
    ``_store_fp8_satfinite`` (a predicated store, no branch). Every caller passes a
    value already rounded to bf16, so the conversion is exact."""
    _asm(
        None,
        [
            ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            cutlass.Float32(value).ir_value(loc=loc, ip=ip),
            cutlass.Int32(valid).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b16 t; .reg .pred p; setp.ne.s32 p, $2, 0; "
        "cvt.rn.bf16.f32 t, $1; @p st.global.b16 [$0], t; }",
        "l,f,r",
        side_effects=True,
    )


def _bf16_round(x):
    return x.to(cutlass.BFloat16).to(cutlass.Float32)


class CpAsyncWarpSplitKQkvKernel(CpAsyncWarpSplitKKernel):
    """``CpAsyncWarpSplitKKernel`` (PDL, no bias, bf16 out) plus the q/k-norm,
    RoPE and K/V-store epilogue of the Ergo attention (BF16 Q)."""

    def __init__(
        self,
        tactic: WarpSplitKTactic,
        *,
        num_q_heads: int,
        num_kv_heads: int,
        eps: float,
        apply_rope: bool,
        early_trigger: bool = False,
        store_fp8_kv: bool = True,
    ) -> None:
        super().__init__(tactic, True, False)
        assert HEAD_DIM % self.output_tile == 0
        # One cluster per head and token tile; each CTA finishes token_tile /
        # cluster_size of the head's rows.
        self.cluster_size = HEAD_DIM // self.output_tile
        assert self.token_tile % self.cluster_size == 0
        self.epi_tokens = self.token_tile // self.cluster_size
        self.smem_bytes = _smem_bytes(tactic) + 16 + self.epi_tokens * HEAD_DIM * 4
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.eps = eps
        self.apply_rope = apply_rope
        # Trigger the PDL dependents when the main loop ends (after this grid's
        # own wait), not at exit; see the module docstring.
        self.qkv_early_trigger = early_trigger
        # FP8 E4M3 K/V cache (scaled, satfinite), or BF16 (stored as is).
        self.store_fp8_kv = store_fp8_kv

    @cute.experimental.jit
    def __call__(
        self,
        weight,
        activation,
        bias,
        output,
        q_out,
        k_cache,
        v_cache,
        cache_loc,
        positions,
        cos_sin,
        q_weight,
        k_weight,
        k_scale,
        v_scale,
        stream: _cuda.CUstream,
    ):
        sA_layout = _make_smem_layout(
            weight.element_type, self.output_tile, self.k_tile, self.stages
        )
        sB_layout = _make_smem_layout(
            activation.element_type, self.token_tile, self.k_tile, self.stages
        )
        tiled_mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(weight.element_type, cutlass.Float32, _MMA_SHAPE),
            cute.make_layout((1, 1, _COMPUTE_WARPS)),
            permutation_mnk=(self.output_tile, self.token_tile, self.k_tile),
        )
        self.kernel(
            weight,
            activation,
            bias,
            output,
            q_out,
            k_cache,
            v_cache,
            cache_loc,
            positions,
            cos_sin,
            q_weight,
            k_weight,
            k_scale,
            v_scale,
            sA_layout,
            sB_layout,
            tiled_mma,
        ).launch(
            grid=(
                cute.ceil_div(weight.shape[0], self.output_tile),
                cute.ceil_div(activation.shape[0], self.token_tile),
                1,
            ),
            block=(self.threads, 1, 1),
            cluster=(self.cluster_size, 1, 1),
            smem=cute.Int64(self.smem_bytes),
            stream=stream,
            use_pdl=True,
        )

    @cute.experimental.kernel
    def kernel(
        self,
        weight: cute.Tensor,
        activation: cute.Tensor,
        bias: cute.Tensor,  # unread (no bias)
        output: cute.Tensor,
        q_out: cute.Tensor,
        k_cache: cute.Tensor,
        v_cache: cute.Tensor,
        cache_loc: cute.Tensor,
        positions: cute.Tensor,
        cos_sin: cute.Tensor,
        q_weight: cute.Tensor,
        k_weight: cute.Tensor,
        k_scale: cute.Tensor,
        v_scale: cute.Tensor,
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.ComposedLayout,
        tiled_mma: cute.TiledMma,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        output_tile_idx, token_tile_idx, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_idx = tidx % cute.arch.WARP_SIZE
        reuse_stages = cute.size(weight, mode=[1]) > self.stages * self.k_tile

        sA = cute_ext.allocate(
            weight.element_type,
            cute.AddressSpace.smem,
            sA_layout,
            alignment=1024,
        )
        sB = cute_ext.allocate(
            activation.element_type,
            cute.AddressSpace.smem,
            sB_layout,
            alignment=1024,
        )
        values_per_lane = self.output_tile * self.token_tile // cute.arch.WARP_SIZE
        partial_stride = (
            self.output_tile * self.token_tile // _MAILBOX_GROUP_VALUES
        ) * _MAILBOX_PADDED_GROUP_VALUES
        partials = cute_ext.allocate(
            cutlass.Float32,
            cute.AddressSpace.smem,
            cute.make_layout(_COMPUTE_WARPS * partial_stride),
            alignment=16,
        )
        # This CTA's tokens of its head, gathered from the cluster's CTAs (DSMEM).
        head_rows = cute_ext.allocate(
            cutlass.Float32,
            cute.AddressSpace.smem,
            cute.make_layout(self.epi_tokens * HEAD_DIM),
            alignment=16,
        )
        bar_full_arr = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(self.stages),
            alignment=8,
        )
        bar_empty_arr = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(self.stages),
            alignment=8,
        )
        bar_full = bar_full_arr.iterator
        bar_empty = bar_empty_arr.iterator

        k_tile_count = cute.size(weight, mode=[1]) // self.k_tile

        if warp_idx < _A_LOADER_WARPS:
            # Tile 0 has no mbarrier dependency: issue it before the init handshake
            # so its DRAM latency overlaps init and the CTA barrier.
            _issue_weight_tile(
                sA,
                weight,
                tidx,
                output_tile_idx,
                0,
                0,
                cutlass.Int64(0),
                self.output_tile,
                self.k_tile,
                False,
            )
        if warp_idx == self.compute_warp_base:
            # The first compute warp is idle here; it initializes the mbarriers so
            # the loader warps are never held behind the init.
            if lane_idx < self.stages:
                cute.arch.mbarrier_init(bar_full + lane_idx, self.load_threads)
                if const_expr(reuse_stages):
                    cute.arch.mbarrier_init(bar_empty + lane_idx, _COMPUTE_WARPS)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        # Phase 1 of the cluster barrier: every CTA of the head has started
        # before any DSMEM store into it (waited on before phase 2).
        _cluster_arrive_relaxed()

        if warp_idx < _A_LOADER_WARPS:
            # Weights stream through L2 evict_first so the activation rows every
            # CTA re-reads stay resident. Only tile 0's arrive may follow the init.
            weight_policy = _l2_policy_evict_first()
            empty_phase = cutlass.Int32(1)
            prims.cp_async_mbarrier_arrive(bar_full.llvm_ptr, noinc=True)
            for k_tile in cutlass.range(1, k_tile_count, unroll=1):
                stage = k_tile % self.stages
                if const_expr(reuse_stages):
                    cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
                _issue_weight_tile(
                    sA,
                    weight,
                    tidx,
                    output_tile_idx,
                    k_tile,
                    stage,
                    weight_policy,
                    self.output_tile,
                    self.k_tile,
                    True,
                )
                prims.cp_async_mbarrier_arrive((bar_full + stage).llvm_ptr, noinc=True)
                if stage == self.stages - 1:
                    empty_phase = empty_phase ^ 1
            _cluster_wait_acquire()
            _cluster_arrive_release()
        elif warp_idx < self.compute_warp_base:
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            b_loader_threads = self.b_loader_warps * 32
            local_tid = tidx - _A_LOADER_WARPS * 32
            copy_count = self.token_tile * self.k_tile // (8 * b_loader_threads)
            empty_phase = cutlass.Int32(1)
            for k_tile in cutlass.range(k_tile_count, unroll=1):
                stage = k_tile % self.stages
                if const_expr(reuse_stages):
                    cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
                for copy_idx in cutlass.range_constexpr(copy_count):
                    linear = local_tid * 8 + copy_idx * b_loader_threads * 8
                    row = linear // self.k_tile
                    col = linear % self.k_tile
                    global_row = token_tile_idx * self.token_tile + row
                    # Out-of-range token rows are discarded by the output predicate.
                    if global_row < cute.size(activation, mode=[0]):
                        dst = (
                            sB.iterator.raw_ptr()
                            + stage * self.token_tile * self.k_tile
                            + row * self.k_tile
                            + (col ^ ((row % 8) * 8))
                        )
                        src = activation.iterator.raw_ptr() + activation.layout(
                            (
                                global_row,
                                k_tile * self.k_tile + col,
                            )
                        )
                        prims.cp_async_shared_global(dst, src, 16, "cg")
                prims.cp_async_mbarrier_arrive((bar_full + stage).llvm_ptr, noinc=True)
                if stage == self.stages - 1:
                    empty_phase = empty_phase ^ 1
            # No launch_dependents here: the attention that follows reads the Q
            # and K/V this grid's epilogue writes, so dependents launch at exit
            # (or, with early_trigger, when the compute warps' main loop ends).
            _cluster_wait_acquire()
            _cluster_arrive_release()
        else:
            # Prefetch what the head epilogue needs for this CTA's tokens (rows
            # clamped to the last one; stores are predicated). cache_loc and
            # positions come from earlier kernels; the main loop cannot start
            # before the B loaders' wait anyway.
            cute.arch.griddepcontrol_wait()
            cluster_rank = output_tile_idx % self.cluster_size
            epi_first = (
                token_tile_idx * self.token_tile + cluster_rank * self.epi_tokens
            )
            epi_last_row = cute.size(output, mode=[0]) - 1
            epi_loc = cute.make_rmem_tensor(
                cute.make_layout(self.epi_tokens), cutlass.Int64
            )
            epi_cos = cute.make_rmem_tensor(
                cute.make_layout(self.epi_tokens * 4), cutlass.Float32
            )
            epi_sin = cute.make_rmem_tensor(
                cute.make_layout(self.epi_tokens * 4), cutlass.Float32
            )
            epi_qw = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Float32)
            epi_kw = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Float32)
            for i in cutlass.range_constexpr(self.epi_tokens):
                row = epi_first + i
                if row > epi_last_row:
                    row = epi_last_row
                epi_loc[i] = cache_loc[row].to(cutlass.Int64)
                if const_expr(self.apply_rope):
                    pos = positions[row].to(cutlass.Int64)
                    for j in cutlass.range_constexpr(4):
                        pair = (j * 32 + lane_idx) // 2
                        epi_cos[i * 4 + j] = cos_sin[pos, pair]
                        epi_sin[i * 4 + j] = cos_sin[pos, HEAD_DIM // 2 + pair]
            for j in cutlass.range_constexpr(4):
                epi_qw[j] = q_weight[j * 32 + lane_idx].to(cutlass.Float32)
                epi_kw[j] = k_weight[j * 32 + lane_idx].to(cutlass.Float32)
            if const_expr(self.store_fp8_kv):
                epi_inv_k = _f32_op2(cutlass.Float32(1.0), k_scale[0], "div.rn")
                epi_inv_v = _f32_op2(cutlass.Float32(1.0), v_scale[0], "div.rn")
            mma_tid = tidx - self.compute_warp_base * cute.arch.WARP_SIZE
            compute_warp = warp_idx - self.compute_warp_base
            thr_mma = tiled_mma.get_slice(mma_tid)
            acc = cute.make_rmem_tensor(
                thr_mma.partition_shape_C((self.output_tile, self.token_tile)),
                cutlass.Float32,
            )
            acc.fill(0.0)
            k_phases = self.k_tile // (_COMPUTE_WARPS * _MMA_SHAPE[2])
            m_iters = self.output_tile // _MMA_SHAPE[0]
            n_iters = self.token_tile // _MMA_SHAPE[1]
            # Fragment addresses are loop-invariant per lane apart from the stage
            # base; hoist them so the K loop issues ldmatrix from one add each.
            a_offsets = tuple(
                tuple(
                    _a_fragment_offset(
                        lane_idx, compute_warp, m_iter, phase, self.k_tile
                    )
                    for phase in range(k_phases)
                )
                for m_iter in range(m_iters)
            )
            b_offsets = tuple(
                tuple(
                    _b_pair_offset(
                        lane_idx,
                        compute_warp,
                        n_iter,
                        pair,
                        self.token_tile,
                        self.k_tile,
                    )
                    for pair in range(k_phases // 2)
                )
                for n_iter in range(n_iters)
            )
            a_stage_elems = self.output_tile * self.k_tile
            b_stage_elems = self.token_tile * self.k_tile
            full_phase = cutlass.Int32(0)
            # The K-tile count is static: unrolling fully folds `stage`, barrier
            # addresses and phases to constants, so every ldmatrix is
            # `[R_lane + imm]` (a rolled loop costs 3-16% on K=7168).
            for k_tile in cutlass.range(k_tile_count, unroll_full=True):
                stage = k_tile % self.stages
                cute.arch.mbarrier_wait(bar_full + stage, full_phase)
                a_base = stage * a_stage_elems
                b_base = stage * b_stage_elems
                a_registers = tuple(
                    tuple(
                        _ldmatrix_x4(sA, a_base + a_offsets[m_iter][phase])
                        for phase in range(k_phases)
                    )
                    for m_iter in range(m_iters)
                )
                b_registers = tuple(
                    tuple(
                        _ldmatrix_x4(sB, b_base + b_offsets[n_iter][pair])
                        for pair in range(k_phases // 2)
                    )
                    for n_iter in range(n_iters)
                )
                for phase in cutlass.range_constexpr(k_phases):
                    for n_iter in cutlass.range_constexpr(n_iters):
                        packed_b = b_registers[n_iter][phase // 2]
                        b_offset = (phase % 2) * 2
                        for m_iter in cutlass.range_constexpr(m_iters):
                            acc_base = (m_iter * n_iters + n_iter) * 4
                            result = prims.mma_sync(
                                llvm.StructType.get_literal(
                                    [cutlass.Float32.mlir_type] * 4
                                ),
                                shape=_MMA_SHAPE,
                                layout_a=prims.MMALayout.ROW,
                                layout_b=prims.MMALayout.COL,
                                operand_a=[
                                    a_registers[m_iter][phase][i].ir_value()
                                    for i in range(4)
                                ],
                                operand_b=[
                                    packed_b[b_offset + i].ir_value() for i in range(2)
                                ],
                                operand_c=[
                                    acc[acc_base + i].ir_value() for i in range(4)
                                ],
                                multiplicand_a_ptx_type=prims.MMAType.BF16,
                                multiplicand_b_ptx_type=prims.MMAType.BF16,
                            )
                            for i in cutlass.range_constexpr(4):
                                acc[acc_base + i] = cutlass.Float32(
                                    llvm.extractvalue(
                                        cutlass.Float32.mlir_type,
                                        result,
                                        [i],
                                    )
                                )
                if const_expr(reuse_stages):
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(bar_empty + stage)
                if stage == self.stages - 1:
                    full_phase = full_phase ^ 1
            if const_expr(self.qkv_early_trigger):
                # Main loop done (these warps passed griddepcontrol.wait above):
                # let the attention CTAs launch and set up during the epilogue.
                cute.arch.griddepcontrol_launch_dependents()
            for value in cutlass.range_constexpr(values_per_lane):
                atom = value % 4
                fragment = value // 4
                m_iter = fragment // n_iters
                n_iter = fragment % n_iters
                feature = lane_idx // 4 + 8 * (atom // 2) + m_iter * _MMA_SHAPE[0]
                token = 8 * n_iter + 2 * (lane_idx % 4) + atom % 2
                partials[
                    compute_warp * partial_stride
                    + _partial_offset(feature, token, self.token_tile)
                ] = acc[value]
            prims.barrier_cta_sync(1, thread_count=_COMPUTE_WARPS * 32)

            # The bf16 tile goes to qkv (as the plain kernel writes it) and, as
            # fp32, to the CTA of the cluster that owns each token (DSMEM).
            output_base = output_tile_idx * self.output_tile
            token_base = token_tile_idx * self.token_tile
            num_tokens = cute.size(output, mode=[0])
            head = output_tile_idx // self.cluster_size
            _cluster_wait_acquire()
            if warp_idx == self.compute_warp_base:
                final_acc = cute.make_rmem_tensor(
                    cute.make_layout(values_per_lane), cutlass.Float32
                )
                for value in cutlass.range_constexpr(values_per_lane):
                    linear = value * cute.arch.WARP_SIZE + lane_idx
                    feature = linear % self.output_tile
                    token = linear // self.output_tile
                    total = cutlass.Float32(0)
                    for peer in cutlass.range_constexpr(_COMPUTE_WARPS):
                        total = (
                            total
                            + partials[
                                peer * partial_stride
                                + _partial_offset(feature, token, self.token_tile)
                            ]
                        )
                    final_acc[value] = total
                for value in cutlass.range_constexpr(values_per_lane):
                    linear = value * cute.arch.WARP_SIZE + lane_idx
                    feature = linear % self.output_tile
                    token = linear // self.output_tile
                    rounded = final_acc[value].to(output.element_type)
                    if token_base + token < num_tokens:
                        output[token_base + token, output_base + feature] = rounded
                    _store_cluster_f32(
                        head_rows.iterator
                        + (
                            (token % self.epi_tokens) * HEAD_DIM
                            + cluster_rank * self.output_tile
                            + feature
                        ),
                        token // self.epi_tokens,
                        rounded.to(cutlass.Float32),
                    )
            _cluster_arrive_release()
            if warp_idx == self.compute_warp_base:
                _cluster_wait_acquire()
                # `_fused_qk_rmsnorm_rope_kv_kernel` on this CTA's rows of the
                # head; lane l holds elements j * 32 + l (Triton's warp j, lane l).
                num_qk_heads = self.num_q_heads + self.num_kv_heads
                a = cute.make_rmem_tensor(
                    cute.make_layout(self.epi_tokens * 4), cutlass.Float32
                )
                for i in cutlass.range_constexpr(self.epi_tokens):
                    for j in cutlass.range_constexpr(4):
                        a[i * 4 + j] = head_rows[i * HEAD_DIM + j * 32 + lane_idx]
                if head >= num_qk_heads:
                    # V: quantized and stored, nothing else.
                    v_head = head - num_qk_heads
                    for i in cutlass.range_constexpr(self.epi_tokens):
                        valid = cutlass.Int32(1)
                        if epi_first + i > epi_last_row:
                            valid = cutlass.Int32(0)
                        for j in cutlass.range_constexpr(4):
                            col = v_head * HEAD_DIM + j * 32 + lane_idx
                            if const_expr(self.store_fp8_kv):
                                _store_fp8_satfinite(
                                    v_cache.iterator
                                    + v_cache.layout((epi_loc[i], col)),
                                    _f32_op2(a[i * 4 + j], epi_inv_v, "mul.rn"),
                                    valid,
                                )
                            else:
                                # a holds the bf16 GEMM output: exact in bf16.
                                _store_bf16_pred(
                                    v_cache.iterator
                                    + v_cache.layout((epi_loc[i], col)),
                                    a[i * 4 + j],
                                    valid,
                                )
                else:
                    is_k = head >= self.num_q_heads
                    r = cute.make_rmem_tensor(
                        cute.make_layout(self.epi_tokens * 4), cutlass.Float32
                    )
                    for i in cutlass.range_constexpr(self.epi_tokens):
                        # Per Triton warp j: butterfly 16..1; then (w0+w2)+(w1+w3).
                        s = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Float32)
                        for j in cutlass.range_constexpr(4):
                            sq = _f32_op2(a[i * 4 + j], a[i * 4 + j], "mul.rn")
                            part = _f32_op2(sq, _shfl_bfly(sq, 16), "add.rn")
                            for level in cutlass.range_constexpr(4):
                                part = _f32_op2(
                                    part, _shfl_bfly(part, 8 >> level), "add.rn"
                                )
                            s[j] = part
                        total = _f32_op2(
                            _f32_op2(s[0], s[2], "add.rn"),
                            _f32_op2(s[1], s[3], "add.rn"),
                            "add.rn",
                        )
                        mean = _f32_op2(
                            total, cutlass.Float32(float(HEAD_DIM)), "div.full"
                        )
                        rms = _sqrt_approx_ftz(
                            _f32_op2(mean, cutlass.Float32(self.eps), "add.rn")
                        )
                        for j in cutlass.range_constexpr(4):
                            w = epi_qw[j]
                            if is_k:
                                w = epi_kw[j]
                            r[i * 4 + j] = _bf16_round(
                                _f32_op2(
                                    _f32_op2(a[i * 4 + j], rms, "div.full"), w, "mul.rn"
                                )
                            )
                    if const_expr(self.apply_rope):
                        for idx in cutlass.range_constexpr(self.epi_tokens * 4):
                            partner = _shfl_bfly(r[idx], 1)
                            product = _f32_op2(partner, epi_sin[idx], "mul.rn")
                            if lane_idx % 2 == 0:
                                # x * cos - y * sin
                                product = _neg(product)
                            # odd lanes: y * cos + x * sin
                            r[idx] = _bf16_round(_fma_rn(r[idx], epi_cos[idx], product))
                    if is_k:
                        k_head = head - self.num_q_heads
                        for i in cutlass.range_constexpr(self.epi_tokens):
                            valid = cutlass.Int32(1)
                            if epi_first + i > epi_last_row:
                                valid = cutlass.Int32(0)
                            for j in cutlass.range_constexpr(4):
                                col = k_head * HEAD_DIM + j * 32 + lane_idx
                                if const_expr(self.store_fp8_kv):
                                    _store_fp8_satfinite(
                                        k_cache.iterator
                                        + k_cache.layout((epi_loc[i], col)),
                                        _f32_op2(r[i * 4 + j], epi_inv_k, "mul.rn"),
                                        valid,
                                    )
                                else:
                                    # r is rounded to bf16 already.
                                    _store_bf16_pred(
                                        k_cache.iterator
                                        + k_cache.layout((epi_loc[i], col)),
                                        r[i * 4 + j],
                                        valid,
                                    )
                    else:
                        for i in cutlass.range_constexpr(self.epi_tokens):
                            row = epi_first + i
                            valid = cutlass.Int32(1)
                            if row > epi_last_row:
                                row = epi_last_row
                                valid = cutlass.Int32(0)
                            for j in cutlass.range_constexpr(4):
                                col = head * HEAD_DIM + j * 32 + lane_idx
                                _store_bf16_pred(
                                    q_out.iterator + q_out.layout((row, col)),
                                    r[i * 4 + j],
                                    valid,
                                )


def _dynamic_rows(tensor: _torch.Tensor, align: int = 16):
    """Rows dynamic, the rest static (row-major, unit column stride)."""
    return from_dlpack(tensor.detach(), assumed_align=align).mark_compact_shape_dynamic(
        mode=0, stride_order=(0, 1), divisibility=1
    )


def _dynamic_vector(tensor: _torch.Tensor):
    return from_dlpack(tensor.detach(), assumed_align=4).mark_compact_shape_dynamic(
        mode=0, divisibility=1
    )


def _dynamic_matrix(tensor: _torch.Tensor):
    """Shape and row stride dynamic, unit column stride."""
    return from_dlpack(tensor.detach(), assumed_align=16).mark_layout_dynamic(
        leading_dim=1
    )


@functools.cache
def _dummy_cos_sin(device_index: int) -> _torch.Tensor:
    return _torch.zeros(
        (2, HEAD_DIM), dtype=_torch.float32, device=f"cuda:{device_index}"
    )


@functools.cache
def _compile_qkv(
    device_index: int,
    n: int,
    k: int,
    tactic: WarpSplitKTactic,
    num_q_heads: int,
    num_kv_heads: int,
    eps: float,
    apply_rope: bool,
    norm_weight_dtype: _torch.dtype,
    loc_dtype: _torch.dtype,
    pos_dtype: _torch.dtype,
    early_trigger: bool = False,
    store_fp8_kv: bool = True,
):
    """One compile per (shape, tactic, layer kind), every M up to ``_MAX_M``."""
    with _torch.cuda.device(device_index):
        dev = f"cuda:{device_index}"
        empty = lambda shape, dtype=_torch.bfloat16: _torch.empty(
            shape, device=dev, dtype=dtype
        )
        q_size = num_q_heads * HEAD_DIM
        kv_size = num_kv_heads * HEAD_DIM
        kv_dtype = _torch.uint8 if store_fp8_kv else _torch.bfloat16
        kernel = CpAsyncWarpSplitKQkvKernel(
            tactic,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            eps=eps,
            apply_rope=apply_rope,
            early_trigger=early_trigger,
            store_fp8_kv=store_fp8_kv,
        )
        return cute_ext.compile(
            kernel,
            from_dlpack(empty((n, k)), assumed_align=32),
            _dynamic_rows(empty((_MAX_M, k)), 32),
            from_dlpack(empty((n,)), assumed_align=32),
            _dynamic_rows(empty((_MAX_M, n)), 32),
            _dynamic_rows(empty((_MAX_M, q_size))),
            _dynamic_matrix(empty((64, kv_size), kv_dtype)),
            _dynamic_matrix(empty((64, kv_size), kv_dtype)),
            _dynamic_vector(empty((_MAX_M,), loc_dtype)),
            _dynamic_vector(empty((_MAX_M,), pos_dtype)),
            _dynamic_matrix(empty((2, HEAD_DIM), _torch.float32)),
            from_dlpack(empty((HEAD_DIM,), norm_weight_dtype), assumed_align=16),
            from_dlpack(empty((HEAD_DIM,), norm_weight_dtype), assumed_align=16),
            from_dlpack(empty((1,), _torch.float32), assumed_align=4),
            from_dlpack(empty((1,), _torch.float32), assumed_align=4),
            _cuda.CUstream(_torch.cuda.current_stream().cuda_stream),
        )


def qkv_epilogue_compile_key(
    device_index: int,
    n: int,
    k: int,
    tactic: WarpSplitKTactic,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    eps: float,
    apply_rope: bool,
    norm_weight_dtype: _torch.dtype,
    loc_dtype: _torch.dtype,
    pos_dtype: _torch.dtype,
    early_trigger: bool = False,
    store_fp8_kv: bool = True,
) -> tuple:
    return (
        device_index,
        n,
        k,
        tactic,
        num_q_heads,
        num_kv_heads,
        float(eps),
        bool(apply_rope),
        norm_weight_dtype,
        loc_dtype,
        pos_dtype,
        bool(early_trigger),
        bool(store_fp8_kv),
    )


def qkv_epilogue_compiled(key: tuple) -> bool:
    """Whether ``key`` is compiled already (no compile under graph capture)."""
    return key in _COMPILED_KEYS


_COMPILED_KEYS: set = set()


def precompile_qkv_epilogue(key: tuple) -> None:
    _compile_qkv(*key)
    _COMPILED_KEYS.add(key)


def run_qkv_norm_rope_kv(
    a: _torch.Tensor,
    b: _torch.Tensor,
    qkv: _torch.Tensor,
    tactic: WarpSplitKTactic,
    *,
    q_weight: _torch.Tensor,
    k_weight: _torch.Tensor,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
    k_cache: _torch.Tensor,
    v_cache: _torch.Tensor,
    cache_loc: _torch.Tensor,
    k_scale: _torch.Tensor,
    v_scale: _torch.Tensor,
    positions: _torch.Tensor | None = None,
    cos_sin_cache: _torch.Tensor | None = None,
    early_trigger: bool = False,
) -> _torch.Tensor:
    """``qkv = bf16(a @ b)`` (``b`` = weight.T, [K, N] column-major), then
    ``fused_qk_rmsnorm_rope_kv_from_qkv(qkv, ...)`` in the same kernel; returns the
    bf16 Q ([M, q_size]). ``qkv`` is scratch (its bf16 contents are written too).
    ``k_cache`` / ``v_cache`` are [slots, kv_size] with unit column stride: FP8 E4M3
    (scaled), or BF16 (the bf16 K/V of the unfused path, unscaled; a BF16 SWA window
    sub-pool); ``cos_sin_cache`` given means RoPE (fp32 [max_pos, HEAD_DIM]).

    ``early_trigger``: dependents launch when the main loop ends (same bits)."""
    m, n, k = validate_inputs(a, b, qkv)
    validate_tactic(tactic, m, n, k)
    if qkv.dtype != _torch.bfloat16:
        raise ValueError("qkv must be bf16")
    if n != (num_q_heads + 2 * num_kv_heads) * HEAD_DIM:
        raise ValueError(f"N={n} is not q + k + v of {HEAD_DIM}-wide heads")
    if HEAD_DIM % tactic.output_tile or tactic.token_tile % (
        HEAD_DIM // tactic.output_tile
    ):
        raise ValueError(f"tactic {tactic} does not tile whole heads")
    apply_rope = cos_sin_cache is not None
    if apply_rope:
        assert positions is not None and positions.shape == (m,)
        assert cos_sin_cache.dtype == _torch.float32
        assert cos_sin_cache.dim() == 2 and cos_sin_cache.shape[1] == HEAD_DIM
        assert cos_sin_cache.stride(1) == 1
    else:
        positions = cache_loc
        cos_sin_cache = _dummy_cos_sin(a.device.index)
    assert cache_loc.shape == (m,) and cache_loc.stride(0) == 1
    assert positions.stride(0) == 1
    assert k_cache.dtype == v_cache.dtype
    store_fp8_kv = k_cache.dtype == _torch.float8_e4m3fn
    if not store_fp8_kv and k_cache.dtype != _torch.bfloat16:
        raise ValueError(f"K/V cache {k_cache.dtype}: expected FP8 E4M3 or BF16")
    if k_scale is None or v_scale is None:
        # A BF16 cache never reads its scales.
        if store_fp8_kv:
            raise ValueError("an FP8 K/V cache needs k_scale and v_scale")
        k_scale = v_scale = _dummy_cos_sin(a.device.index)[0, :1]
    assert k_cache.stride(1) == v_cache.stride(1) == 1
    key = qkv_epilogue_compile_key(
        a.device.index,
        n,
        k,
        tactic,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        eps=eps,
        apply_rope=apply_rope,
        norm_weight_dtype=q_weight.dtype,
        loc_dtype=cache_loc.dtype,
        pos_dtype=positions.dtype,
        early_trigger=early_trigger,
        store_fp8_kv=store_fp8_kv,
    )
    q_out = _torch.empty(
        (m, num_q_heads * HEAD_DIM), dtype=_torch.bfloat16, device=a.device
    )
    with _torch.cuda.device(a.device):
        compiled = _compile_qkv(*key)
        _COMPILED_KEYS.add(key)
        compiled(
            from_dlpack(b.T.detach(), assumed_align=32),
            _dynamic_rows(a, 32),
            from_dlpack(qkv[0].detach(), assumed_align=32),
            _dynamic_rows(qkv, 32),
            _dynamic_rows(q_out),
            _dynamic_matrix(k_cache.view(_torch.uint8) if store_fp8_kv else k_cache),
            _dynamic_matrix(v_cache.view(_torch.uint8) if store_fp8_kv else v_cache),
            _dynamic_vector(cache_loc),
            _dynamic_vector(positions),
            _dynamic_matrix(cos_sin_cache),
            from_dlpack(q_weight.detach(), assumed_align=16),
            from_dlpack(k_weight.detach(), assumed_align=16),
            from_dlpack(k_scale.detach(), assumed_align=4),
            from_dlpack(v_scale.detach(), assumed_align=4),
            _cuda.CUstream(_torch.cuda.current_stream(a.device).cuda_stream),
        )
    return q_out


__all__ = [
    "HEAD_DIM",
    "precompile_qkv_epilogue",
    "qkv_epilogue_compile_key",
    "qkv_epilogue_compiled",
    "run_qkv_norm_rope_kv",
]
