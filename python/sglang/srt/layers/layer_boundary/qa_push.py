"""Fused Add3+RMSNorm + QaPush (1/4-row qkv_a GEMM with NVSwitch Multicast AG Push) +
POLL-mode mla_qkv_a_rmsnorm_kvstore (q_a_norm + kv_a_norm + k_pe RoPE + unscaled FP8 KV cache
scatter + optional indexer wk/weights_proj extraction).

Strictly lossless BF16/FP32 activations and pure-BF16 draft preservation:
  1. Fuses `routed + shared + residual -> norm_out[M_q, 6144]` in one PDL kernel (`pdl_add3_rms_norm`),
     avoiding the 6144-column AllGather across intra-tray TP4 peers.
  2. Runs `fused_qkv_a_proj (2624, 6144)` (or fused `qkv_a + wk + weights_proj (2784, 6144)` on
     indexer MoE layers) on local `M_q = M/4` rows and multicast-stores the `[M_q, 2624/2784]` BF16
     output directly into all 4 intra-tray peers' Lamport AG stage via NVSwitch hardware multicast.
  3. `_mla_qkv_a_rmsnorm_kvstore_kernel` runs with PDL alongside `QaPush`, polls the Lamport AG stage,
     computes `q_a_norm`, `kv_a_norm`, `k_pe` RoPE (interleaved or NeoX), casts `[kv_c_norm, k_pe_rope]`
     to unscaled FP8 and scatters directly into `kv_buffer[loc, 0:576]`.
"""
from __future__ import annotations

import functools
import logging
from typing import Dict, Optional, Tuple

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
import triton
import triton.language as tl
from cutlass import Int32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.experimental import primitives as prims

from flashinfer.gemm.kernels import dense_bf16_gemm_sm100_splitk as fisk
from flashinfer.gemm.kernels import dense_bf16_gemm_warp_splitk as fiw

logger = logging.getLogger(__name__)

MAX_M_Q = 64
MAX_AG_N = 2816  # covers 2624 (qkv_a) and 2784 (qkv_a + wk 128 + weights_proj 32)
_PACK_ELEMS = 8


# ---------------------------------------------------------------------------
# Inline PTX helpers for CuTeDSL
# ---------------------------------------------------------------------------
def _asm(ret, args, text, cons):
    return llvm.inline_asm(
        ret, args, text, cons,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _ld_volatile_u32(addr, *, loc=None, ip=None):
    return cutlass.Int32(
        _asm(cutlass.Int32.mlir_type, [addr.ir_value(loc=loc, ip=ip)],
             "ld.volatile.global.u32 $0, [$1];", "=r,l")
    )


@dsl_user_op
def _ld_stage(addr, *, loc=None, ip=None):
    return cutlass.Int32(
        _asm(
            cutlass.Int32.mlir_type,
            [addr.ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 e; ld.volatile.global.u32 e, [$1]; rem.u32 $0, e, 3; }",
            "=r,l",
        )
    )


@dsl_user_op
def _st_sentinel16(addr, *, loc=None, ip=None):
    _asm(
        None,
        [addr.ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 s; mov.b32 s, 0x80000000; st.global.v4.b32 [$0], {s, s, s, s}; }",
        "l",
    )


@dsl_user_op
def _st_shared_bf16(saddr, value, *, loc=None, ip=None):
    _asm(
        None,
        [saddr.ir_value(loc=loc, ip=ip), value.ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; st.shared.b16 [$0], h; }",
        "r,f",
    )


@dsl_user_op
def _push_pack_mc(saddr, maddr, *, loc=None, ip=None):
    _asm(
        None,
        [saddr.ir_value(loc=loc, ip=ip), maddr.ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 a, b, c, d; .reg .pred p;"
        " ld.shared.v4.b32 {a, b, c, d}, [$0];"
        " setp.eq.b32 p, a, 0x80000000; selp.b32 a, 0, a, p;"
        " setp.eq.b32 p, b, 0x80000000; selp.b32 b, 0, b, p;"
        " setp.eq.b32 p, c, 0x80000000; selp.b32 c, 0, c, p;"
        " setp.eq.b32 p, d, 0x80000000; selp.b32 d, 0, d, p;"
        " multimem.st.relaxed.sys.global.v4.f32 [$1], {a, b, c, d}; }",
        "r,l",
    )


@dsl_user_op
def _bar_arrive(bar_id: int, count: int, *, loc=None, ip=None):
    _asm(None, [], f"bar.arrive {bar_id}, {count};", "")


@dsl_user_op
def _bar_sync(bar_id: int, count: int, *, loc=None, ip=None):
    _asm(None, [], f"bar.sync {bar_id}, {count};", "")


@dsl_user_op
def _sync_warp(*, loc=None, ip=None):
    _asm(None, [], "bar.warp.sync 0xffffffff;", "")


# ---------------------------------------------------------------------------
# 1. PDL-chained 3-way (routed + shared + residual) + RMSNorm (and 2-way variant)
# ---------------------------------------------------------------------------
@triton.jit
def _pdl_add3_rms_norm_kernel(
    a_ptr, b_ptr, r_ptr, w_ptr, out_ptr,
    a_stride, b_stride, r_stride, out_stride,
    n, eps,
    HAS_B: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    # Early PDL prologue: launch dependents & prefetch norm weights before gdc_wait
    tl.extra.cuda.gdc_launch_dependents()
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.extra.cuda.gdc_wait()

    a = tl.load(a_ptr + row * a_stride + offs, mask=mask, other=0.0)
    r = tl.load(r_ptr + row * r_stride + offs, mask=mask, other=0.0)
    if HAS_B:
        b = tl.load(b_ptr + row * b_stride + offs, mask=mask, other=0.0)
        t = (a.to(tl.float32) + b.to(tl.float32)).to(r_ptr.dtype.element_ty)
    else:
        t = a
    z = (t.to(tl.float32) + r.to(tl.float32)).to(r_ptr.dtype.element_ty)
    tl.store(r_ptr + row * r_stride + offs, z, mask=mask)
    zf = z.to(tl.float32)
    var = tl.sum(zf * zf, axis=0) / n
    s = tl.math.rsqrt(var + eps)
    tl.store(out_ptr + row * out_stride + offs, (zf * s * w).to(out_ptr.dtype.element_ty), mask=mask)


def pdl_add3_rms_norm(
    routed: torch.Tensor,
    shared: Optional[torch.Tensor],
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    m, n = routed.shape
    if out is None:
        out = torch.empty((m, n), dtype=routed.dtype, device=routed.device)
    if m == 0:
        return out, residual
    block = triton.next_power_of_2(n)
    b_ptr = shared if shared is not None else routed
    b_stride = shared.stride(0) if shared is not None else routed.stride(0)
    _pdl_add3_rms_norm_kernel[(m,)](
        routed, b_ptr, residual, weight, out,
        routed.stride(0), b_stride, residual.stride(0), out.stride(0),
        n, float(eps),
        HAS_B=(shared is not None),
        BLOCK=block,
        num_warps=8,
        launch_pdl=True,
    )
    return out, residual


# ---------------------------------------------------------------------------
# 2A. QaPushWarpSplitKKernel (M_q <= 16: e.g. bs=8 M_q=14 -> 6.09-6.38 us!)
# ---------------------------------------------------------------------------
_COMPUTE_WARPS = fiw._COMPUTE_WARPS
_A_LOADER_WARPS = fiw._A_LOADER_WARPS
_MAX_M = fiw._MAX_M


class QaPushWarpSplitKKernel(fiw.CpAsyncWarpSplitKKernel):
    def __init__(self, tactic: fiw.WarpSplitKTactic, use_pdl: bool) -> None:
        super().__init__(tactic, use_pdl, False)
        self.smem_bytes = self.smem_bytes + 64

    @cute.experimental.jit
    def __call__(
        self, weight, activation, output,
        mc_base: cutlass.Int64, local_base: cutlass.Int64, epochs_addr: cutlass.Int64,
        rank: cutlass.Int32, stage_packs: cutlass.Int32, rows_total: cutlass.Int32,
        stream: _cuda.CUstream,
    ):
        sA_layout = fiw._make_smem_layout(weight.element_type, self.output_tile, self.k_tile, self.stages)
        sB_layout = fiw._make_smem_layout(activation.element_type, self.token_tile, self.k_tile, self.stages)
        tiled_mma = cute.make_tiled_mma(
            fiw.warp.MmaF16BF16Op(weight.element_type, cutlass.Float32, fiw._MMA_SHAPE),
            cute.make_layout((1, 1, _COMPUTE_WARPS)),
            permutation_mnk=(self.output_tile, self.token_tile, self.k_tile),
        )
        self.kernel(
            weight, activation, output, mc_base, local_base, epochs_addr, rank, stage_packs,
            rows_total, sA_layout, sB_layout, tiled_mma,
        ).launch(
            grid=(
                cute.ceil_div(weight.shape[0], self.output_tile),
                cute.ceil_div(activation.shape[0], self.token_tile),
                1,
            ),
            block=(self.threads, 1, 1),
            smem=cute.Int64(self.smem_bytes),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.experimental.kernel
    def kernel(
        self,
        weight: cute.Tensor,
        activation: cute.Tensor,
        output: cute.Tensor,
        mc_base: cutlass.Int64,
        local_base: cutlass.Int64,
        epochs_addr: cutlass.Int64,
        rank: cutlass.Int32,
        stage_packs: cutlass.Int32,
        rows_total: cutlass.Int32,
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.ComposedLayout,
        tiled_mma: cute.TiledMma,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        output_tile_idx, token_tile_idx, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_idx = tidx % cute.arch.WARP_SIZE
        reuse_stages = cute.size(weight, mode=[1]) > self.stages * self.k_tile

        sA = cute_ext.allocate(weight.element_type, cute.AddressSpace.smem, sA_layout, alignment=1024)
        sB = cute_ext.allocate(activation.element_type, cute.AddressSpace.smem, sB_layout, alignment=1024)
        values_per_lane = self.output_tile * self.token_tile // cute.arch.WARP_SIZE
        partial_stride = (
            self.output_tile * self.token_tile // fiw._MAILBOX_GROUP_VALUES
        ) * fiw._MAILBOX_PADDED_GROUP_VALUES
        partials = cute_ext.allocate(
            cutlass.Float32, cute.AddressSpace.smem,
            cute.make_layout(_COMPUTE_WARPS * partial_stride), alignment=16,
        )
        bar_full_arr = cute_ext.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(self.stages), alignment=8)
        bar_empty_arr = cute_ext.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(self.stages), alignment=8)
        bar_full = bar_full_arr.iterator
        bar_empty = bar_empty_arr.iterator
        stage_slot = cute_ext.allocate(cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(4), alignment=16)
        stage_bar_count = self.b_loader_warps * 32 + 32

        k_tile_count = cute.size(weight, mode=[1]) // self.k_tile

        if warp_idx < _A_LOADER_WARPS:
            fiw._issue_weight_tile(
                sA, weight, tidx, output_tile_idx, 0, 0, cutlass.Int64(0),
                self.output_tile, self.k_tile, False,
            )
        if warp_idx == self.compute_warp_base:
            if lane_idx < self.stages:
                cute.arch.mbarrier_init(bar_full + lane_idx, self.load_threads)
                if const_expr(reuse_stages):
                    cute.arch.mbarrier_init(bar_empty + lane_idx, _COMPUTE_WARPS)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        if warp_idx < _A_LOADER_WARPS:
            weight_policy = fiw._l2_policy_evict_first()
            empty_phase = cutlass.Int32(1)
            prims.cp_async_mbarrier_arrive(bar_full.llvm_ptr, noinc=True)
            for k_tile in cutlass.range(1, k_tile_count, unroll=1):
                stage = k_tile % self.stages
                if const_expr(reuse_stages):
                    cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
                fiw._issue_weight_tile(
                    sA, weight, tidx, output_tile_idx, k_tile, stage, weight_policy,
                    self.output_tile, self.k_tile, True,
                )
                prims.cp_async_mbarrier_arrive((bar_full + stage).llvm_ptr, noinc=True)
                if stage == self.stages - 1:
                    empty_phase = empty_phase ^ 1
        elif warp_idx < self.compute_warp_base:
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            b_loader_threads = self.b_loader_warps * 32
            local_tid = tidx - _A_LOADER_WARPS * 32
            cur = _ld_stage(epochs_addr)
            dirty = (cur + 2) % 3
            dirty_size = _ld_volatile_u32(epochs_addr + cutlass.Int64(4) * cutlass.Int64(2 + dirty))
            if local_tid == 0:
                stage_slot[0] = cur
            _bar_arrive(2, stage_bar_count)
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
                    if global_row < cute.size(activation, mode=[0]):
                        dst = (
                            sB.iterator.raw_ptr()
                            + stage * self.token_tile * self.k_tile
                            + row * self.k_tile
                            + (col ^ ((row % 8) * 8))
                        )
                        src = activation.iterator.raw_ptr() + activation.layout(
                            (global_row, k_tile * self.k_tile + col)
                        )
                        prims.cp_async_shared_global(dst, src, 16, "cg")
                prims.cp_async_mbarrier_arrive((bar_full + stage).llvm_ptr, noinc=True)
                if stage == self.stages - 1:
                    empty_phase = empty_phase ^ 1
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            # Clean dirty stage across all CTAs' B-loader warps
            grid_x, grid_y, _ = cute.arch.grid_dim()
            cta = output_tile_idx + token_tile_idx * grid_x
            step = grid_x * grid_y * b_loader_threads
            dirty_base = local_base + cutlass.Int64(dirty) * cutlass.Int64(stage_packs) * cutlass.Int64(16)
            for idx in cutlass.range(cta * b_loader_threads + local_tid, dirty_size, step, unroll=1):
                _st_sentinel16(dirty_base + cutlass.Int64(idx) * cutlass.Int64(16))
        else:
            mma_tid = tidx - self.compute_warp_base * cute.arch.WARP_SIZE
            compute_warp = warp_idx - self.compute_warp_base
            thr_mma = tiled_mma.get_slice(mma_tid)
            acc = cute.make_rmem_tensor(
                thr_mma.partition_shape_C((self.output_tile, self.token_tile)), cutlass.Float32
            )
            acc.fill(0.0)
            k_phases = self.k_tile // (_COMPUTE_WARPS * fiw._MMA_SHAPE[2])
            m_iters = self.output_tile // fiw._MMA_SHAPE[0]
            n_iters = self.token_tile // fiw._MMA_SHAPE[1]
            a_offsets = tuple(
                tuple(
                    fiw._a_fragment_offset(lane_idx, compute_warp, m_iter, phase, self.k_tile)
                    for phase in range(k_phases)
                )
                for m_iter in range(m_iters)
            )
            b_offsets = tuple(
                tuple(
                    fiw._b_pair_offset(lane_idx, compute_warp, n_iter, pair, self.token_tile, self.k_tile)
                    for pair in range(k_phases // 2)
                )
                for n_iter in range(n_iters)
            )
            a_stage_elems = self.output_tile * self.k_tile
            b_stage_elems = self.token_tile * self.k_tile
            full_phase = cutlass.Int32(0)
            for k_tile in cutlass.range(k_tile_count, unroll_full=True):
                stage = k_tile % self.stages
                cute.arch.mbarrier_wait(bar_full + stage, full_phase)
                a_base = stage * a_stage_elems
                b_base = stage * b_stage_elems
                a_registers = tuple(
                    tuple(fiw._ldmatrix_x4(sA, a_base + a_offsets[m_iter][phase]) for phase in range(k_phases))
                    for m_iter in range(m_iters)
                )
                b_registers = tuple(
                    tuple(fiw._ldmatrix_x4(sB, b_base + b_offsets[n_iter][pair]) for pair in range(k_phases // 2))
                    for n_iter in range(n_iters)
                )
                for phase in cutlass.range_constexpr(k_phases):
                    for n_iter in cutlass.range_constexpr(n_iters):
                        packed_b = b_registers[n_iter][phase // 2]
                        b_offset = (phase % 2) * 2
                        for m_iter in cutlass.range_constexpr(m_iters):
                            acc_base = (m_iter * n_iters + n_iter) * 4
                            result = prims.mma_sync(
                                llvm.StructType.get_literal([cutlass.Float32.mlir_type] * 4),
                                shape=fiw._MMA_SHAPE,
                                layout_a=prims.MMALayout.ROW,
                                layout_b=prims.MMALayout.COL,
                                operand_a=[a_registers[m_iter][phase][i].ir_value() for i in range(4)],
                                operand_b=[packed_b[b_offset + i].ir_value() for i in range(2)],
                                operand_c=[acc[acc_base + i].ir_value() for i in range(4)],
                                multiplicand_a_ptx_type=prims.MMAType.BF16,
                                multiplicand_b_ptx_type=prims.MMAType.BF16,
                            )
                            for i in cutlass.range_constexpr(4):
                                acc[acc_base + i] = cutlass.Float32(
                                    llvm.extractvalue(cutlass.Float32.mlir_type, result, [i])
                                )
                if const_expr(reuse_stages):
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(bar_empty + stage)
                if stage == self.stages - 1:
                    full_phase = full_phase ^ 1
            for value in cutlass.range_constexpr(values_per_lane):
                atom = value % 4
                fragment = value // 4
                m_iter = fragment // n_iters
                n_iter = fragment % n_iters
                feature = lane_idx // 4 + 8 * (atom // 2) + m_iter * fiw._MMA_SHAPE[0]
                token = 8 * n_iter + 2 * (lane_idx % 4) + atom % 2
                partials[
                    compute_warp * partial_stride + fiw._partial_offset(feature, token, self.token_tile)
                ] = acc[value]
            prims.barrier_cta_sync(1, thread_count=_COMPUTE_WARPS * 32)

        if warp_idx == self.compute_warp_base:
            final_acc = cute.make_rmem_tensor(cute.make_layout(values_per_lane), cutlass.Float32)
            for value in cutlass.range_constexpr(values_per_lane):
                linear = value * cute.arch.WARP_SIZE + lane_idx
                feature = linear % self.output_tile
                token = linear // self.output_tile
                total = cutlass.Float32(0)
                for peer in cutlass.range_constexpr(_COMPUTE_WARPS):
                    total = total + partials[
                        peer * partial_stride + fiw._partial_offset(feature, token, self.token_tile)
                    ]
                final_acc[value] = total

            token_base = token_tile_idx * self.token_tile
            m_rows = cute.size(activation, mode=[0])
            row_packs = cute.size(weight, mode=[0]) // 8
            tile_packs = self.output_tile // 8
            n_packs = self.token_tile * tile_packs
            _bar_sync(2, stage_bar_count)
            stage_cur = stage_slot[0]
            staging = partials.iterator.toint()
            _sync_warp()
            for value in cutlass.range_constexpr(values_per_lane):
                linear = value * cute.arch.WARP_SIZE + lane_idx
                feature = linear % self.output_tile
                token = linear // self.output_tile
                _st_shared_bf16(staging + (token * self.output_tile + feature) * 2, final_acc[value])
            _sync_warp()
            rank_base = (
                cutlass.Int64(stage_cur) * cutlass.Int64(stage_packs)
                + cutlass.Int64(rank) * cutlass.Int64(m_rows) * cutlass.Int64(row_packs)
            )
            for it in cutlass.range_constexpr((n_packs + cute.arch.WARP_SIZE - 1) // cute.arch.WARP_SIZE):
                pack = it * cute.arch.WARP_SIZE + lane_idx
                tok = pack // tile_packs
                fp = pack % tile_packs
                if pack < n_packs:
                    if token_base + tok < m_rows:
                        if rank * m_rows + token_base + tok < rows_total:
                            dst = (
                                rank_base
                                + cutlass.Int64(token_base + tok) * cutlass.Int64(row_packs)
                                + cutlass.Int64(output_tile_idx * tile_packs + fp)
                            )
                            _push_pack_mc(
                                staging + (tok * self.output_tile + fp * 8) * 2,
                                mc_base + dst * cutlass.Int64(16),
                            )


def _from_dlpack_warp(tensor: torch.Tensor, *, dynamic_m: bool = False):
    t = from_dlpack(tensor.detach(), assumed_align=32)
    if dynamic_m:
        t = t.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1), divisibility=1)
    return t


@functools.cache
def _compile_qa_warp(device_index: int, n: int, k: int, tactic: fiw.WarpSplitKTactic, use_pdl: bool):
    with torch.cuda.device(device_index):
        return cute_ext.compile(
            QaPushWarpSplitKKernel(tactic, use_pdl),
            _from_dlpack_warp(torch.empty((n, k), device="cuda", dtype=torch.bfloat16)),
            _from_dlpack_warp(torch.empty((_MAX_M, k), device="cuda", dtype=torch.bfloat16), dynamic_m=True),
            _from_dlpack_warp(torch.empty((_MAX_M, n), device="cuda", dtype=torch.bfloat16), dynamic_m=True),
            cutlass.Int64(0), cutlass.Int64(0), cutlass.Int64(0),
            cutlass.Int32(0), cutlass.Int32(0), cutlass.Int32(0),
            _cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )


# ---------------------------------------------------------------------------
# 2B. QaPushSplitKKernel (17 <= M_q <= 32: e.g. bs=12 M_q=21 -> cluster split-K!)
# ---------------------------------------------------------------------------
class QaPushSplitKKernel(fisk.SplitKDenseGemmKernel):
    def __init__(self, *, tactic: fisk.SplitKTactic, use_pdl: bool, arch: str) -> None:
        super().__init__(tactic=tactic, use_pdl=use_pdl, has_bias=False, arch=arch)
        assert self.split_k > 1
        self.stage_bar_count = 32 + self.epilog_threads

    @cute.experimental.jit
    def __call__(
        self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor,
        mc_base: cutlass.Int64, local_base: cutlass.Int64, epochs_addr: cutlass.Int64,
        rank: cutlass.Int32, stage_packs: cutlass.Int32, rows_total: cutlass.Int32,
        stream: _cuda.CUstream,
    ):
        self.kernel(
            a, b, c, c, mc_base, local_base, epochs_addr, rank, stage_packs, rows_total
        ).launch(
            grid=(
                cute.ceil_div(c.layout.shape[0], self.cta_m),
                cute.ceil_div(c.layout.shape[1], self.cta_n) * self.split_k,
                c.layout.shape[2],
            ),
            block=(self.threads_per_cta, 1, 1),
            cluster=self.cluster_shape,
            smem=cute.Int64(cutlass.utils.get_smem_capacity_in_bytes("sm_100")),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.experimental.kernel
    def kernel(
        self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, mBias: cute.Tensor,
        mc_base: cutlass.Int64, local_base: cutlass.Int64, epochs_addr: cutlass.Int64,
        rank: cutlass.Int32, stage_packs: cutlass.Int32, rows_total: cutlass.Int32,
    ):
        stages = self.num_ab_stage
        ab_dtype = mA.element_type
        tiled_mma = fisk.sm100_utils.make_trivial_tiled_mma(
            ab_dtype, ab_dtype,
            fisk.utils.LayoutEnum.from_tensor(mA).mma_major_mode(),
            fisk.utils.LayoutEnum.from_tensor(mB).mma_major_mode(),
            self.acc_dtype, self.cta_group, self.mma_tiler_mn,
        )
        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        block_idx = cute.arch.block_idx()
        bidx = block_idx[0]
        split_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        n_idx = block_idx[1] // self.split_k
        l_idx = block_idx[2]
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        sA = cute_ext.allocate(
            ab_dtype, cute.AddressSpace.smem,
            fisk.sm100_utils.make_smem_layout_a(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=fisk._AB_BUFFER_ALIGN_BYTES,
        )
        sB = cute_ext.allocate(
            ab_dtype, cute.AddressSpace.smem,
            fisk.sm100_utils.make_smem_layout_b(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=fisk._AB_BUFFER_ALIGN_BYTES,
        )
        acc_layout = cute_ext.make_tmem_layout_acc(tiled_mma, self.mma_tiler_mn, acc_stage=1)
        c_tiler_mn = (self.cta_m, self.cta_n)

        def _bar(n):
            return cute_ext.allocate(
                cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(n),
                alignment=fisk._MBARRIER_BYTES,
            ).iterator

        bar_full = _bar(stages)
        bar_empty = _bar(stages)
        bar_mma_epilog = _bar(1)
        bar_tmem_alloc = _bar(1)
        tmem_base_ptr = cute_ext.allocate(
            cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(1),
            alignment=fisk._TMEM_POINTER_BYTES,
        ).iterator
        mailbox = cute_ext.allocate(
            cutlass.Float32, cute.AddressSpace.smem,
            cute.make_layout(self.mailbox_elements),
            alignment=fisk._MAILBOX_ALIGN_BYTES,
        )
        bar_reduce = _bar(1)
        stage_slot = cute_ext.allocate(
            cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(4), alignment=16
        )
        staging = cute_ext.allocate(
            mC.element_type, cute.AddressSpace.smem,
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
                cute.arch.mbarrier_init(bar_reduce, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.cluster_arrive_relaxed()
        k_tile_count = cute.size(mA, mode=[1]) // self.cta_k // self.split_k
        k_tile_start = split_rank * k_tile_count
        cute.arch.cluster_wait()

        if warp_idx == 0:
            self.push_dma_warp(
                bar_full, bar_empty,
                cute.local_tile(mA, (self.cta_m, self.cta_k), (bidx, None, l_idx)), sA,
                cute_ext.get_cta_v_map_ab(mA, mnk_tiler, tiled_mma, "A"),
                k_tile_start, k_tile_count, True, local_base, epochs_addr, stage_packs, stage_slot,
            )
        elif warp_idx == 1:
            self.push_dma_warp(
                bar_full, bar_empty,
                cute.local_tile(mB, (self.cta_n, self.cta_k), (n_idx, None, l_idx)), sB,
                cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B"),
                k_tile_start, k_tile_count, False, local_base, epochs_addr, stage_packs, stage_slot,
            )
        elif warp_idx == 2:
            self.mma_warp(
                bar_full, bar_empty, bar_mma_epilog, bar_tmem_alloc, tiled_mma, sA, sB,
                tmem_base_ptr, acc_layout, self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2]),
                k_tile_count,
            )
        elif warp_idx >= 4:
            self.push_epilog_warp(
                bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr, acc_layout,
                cute.local_tile(mC, c_tiler_mn, (bidx, n_idx, l_idx)),
                cute.arch.thread_idx()[0] - 128, mC.element_type,
                fisk.utils.LayoutEnum.from_tensor(mC), mailbox, bar_reduce, split_rank,
                staging, stage_slot, mc_base, rank, stage_packs, rows_total,
                cute.size(mC, mode=[0]), cute.size(mC, mode=[1]), bidx, n_idx,
            )

        cute.arch.cluster_arrive_relaxed()
        cute.arch.cluster_wait()

    @cute.experimental.jit
    def push_dma_warp(
        self, bar_full, bar_empty, g_tile: cute.Tensor, s_tile: cute.Tensor,
        cta_v_map: cute.Layout, k_tile_start: cutlass.Int32, k_tile_count: cutlass.Int32,
        is_a: cutlass.Constexpr, local_base: cutlass.Int64, epochs_addr: cutlass.Int64,
        stage_packs: cutlass.Int32, stage_slot,
    ):
        stages = self.num_ab_stage
        lane = cute.arch.lane_idx()
        dirty = cutlass.Int32(0)
        dirty_size = cutlass.Int32(0)
        if cutlass.const_expr(not is_a):
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            cur = _ld_stage(epochs_addr)
            dirty = (cur + 2) % 3
            dirty_size = _ld_volatile_u32(epochs_addr + cutlass.Int64(4) * cutlass.Int64(2 + dirty))
            if lane == 0:
                stage_slot[0] = cur
            _bar_arrive(2, self.stage_bar_count)
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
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
                g_tile[None, None, k_tile_start + k_tile], s_tile[None, None, None, stage],
                (bar_full + stage).value, cta_v_map=cta_v_map,
                tma_operation_type=self.tma_op, update_expect_tx=False,
            )
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1
        if cutlass.const_expr(not is_a):
            grid_x, grid_y, _ = cute.arch.grid_dim()
            bx, by, _ = cute.arch.block_idx()
            cta = bx + by * grid_x
            step = grid_x * grid_y * 32
            dirty_base = local_base + cutlass.Int64(dirty) * cutlass.Int64(stage_packs) * cutlass.Int64(16)
            for idx in cutlass.range(cta * 32 + lane, dirty_size, step, unroll=1):
                _st_sentinel16(dirty_base + cutlass.Int64(idx) * cutlass.Int64(16))
        self._drain_producer(bar_empty, empty_phase, k_tile_count)

    @cute.experimental.jit
    def push_epilog_warp(
        self, bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr, acc_layout: cutlass.Constexpr,
        gD_tile: cute.Tensor, epi_tid: cutlass.Int32, c_dtype: cutlass.Constexpr,
        d_layout: cutlass.Constexpr, mailbox, bar_reduce, split_rank: cutlass.Int32,
        staging, stage_slot, mc_base: cutlass.Int64, rank: cutlass.Int32,
        stage_packs: cutlass.Int32, rows_total: cutlass.Int32, n_feat: cutlass.Int32,
        m_tok: cutlass.Int32, bidx: cutlass.Int32, n_idx: cutlass.Int32,
    ):
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        fisk._tcgen05_fence(before=False)
        acc_view = cute.make_tensor(
            cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr), acc_layout
        )[((None, None), 0, 0, 0)]
        epi_tile = (self.cta_m, self.cta_n)
        tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(
            fisk.sm100_utils.get_tmem_load_op(
                (self.cta_m, self.cta_n, self.cta_k), d_layout, c_dtype,
                self.acc_dtype, epi_tile, False,
            ),
            acc_view,
        )
        gD_epi = cute.flat_divide(gD_tile, epi_tile)
        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi, epi_tid)
        rAcc = cute_ext.allocate(self.acc_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32)
        rD = cute_ext.allocate(c_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32)
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)
        cute.arch.mbarrier_wait(bar_mma_epilog, 0)
        fisk._tcgen05_fence(before=False)
        cute_ext.partition_and_copy(thr_t2r, acc_view, rAcc)
        cute.arch.fence_view_async_tmem_load()
        fisk._tcgen05_fence(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        values_per_thread = cutlass.const_expr(cute.size(rmem_layout))
        values_per_peer = cutlass.const_expr(self.epilog_threads * values_per_thread)
        if split_rank != fisk.OWNER_RANK:
            for value_idx in cutlass.range_constexpr(0, values_per_thread, 4):
                fisk._store_shared_remote_v4(
                    rAcc[value_idx], rAcc[value_idx + 1], rAcc[value_idx + 2], rAcc[value_idx + 3],
                    mailbox.iterator
                    + (split_rank - Int32(1)) * values_per_peer
                    + epi_tid * values_per_thread
                    + value_idx,
                    bar_reduce, Int32(fisk.OWNER_RANK),
                )
            _bar_sync(2, self.stage_bar_count)
        else:
            if epi_tid == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(bar_reduce, self.expected_transaction_bytes)
            fisk._mbarrier_wait_acquire_cluster(bar_reduce, Int32(0))
            for peer in cutlass.range_constexpr(self.split_k - 1):
                for value_idx in cutlass.range_constexpr(values_per_thread):
                    rAcc[value_idx] = rAcc[value_idx] + mailbox[
                        peer * values_per_peer + epi_tid * values_per_thread + value_idx
                    ]
            rD.store(rAcc.load().to(c_dtype))
            cute_ext.partition_and_copy(thr_t2r, rD, staging)
            _bar_sync(3, self.epilog_threads)
            _bar_sync(2, self.stage_bar_count)
            stage_cur = stage_slot[0]
            row_packs = n_feat // 8
            tile_packs = self.cta_m // 8
            n_packs = self.cta_n * tile_packs
            sbase = staging.iterator.toint()
            rank_base = (
                cutlass.Int64(stage_cur) * cutlass.Int64(stage_packs)
                + cutlass.Int64(rank) * cutlass.Int64(m_tok) * cutlass.Int64(row_packs)
            )
            for it in cutlass.range_constexpr((n_packs + self.epilog_threads - 1) // self.epilog_threads):
                pack = it * self.epilog_threads + epi_tid
                tok = pack // tile_packs
                fp = pack % tile_packs
                gtok = n_idx * self.cta_n + tok
                col_pack = bidx * tile_packs + fp
                if pack < n_packs:
                    if gtok < m_tok:
                        if col_pack < row_packs:
                            if rank * m_tok + gtok < rows_total:
                                dst = (
                                    rank_base
                                    + cutlass.Int64(gtok) * cutlass.Int64(row_packs)
                                    + cutlass.Int64(col_pack)
                                )
                                _push_pack_mc(
                                    sbase + (tok * self.cta_m + fp * 8) * 2,
                                    mc_base + dst * cutlass.Int64(16),
                                )


@cute.experimental.jit
def _splitk_push_call(
    gemm_op: cutlass.Constexpr, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor,
    mc_base: cutlass.Int64, local_base: cutlass.Int64, epochs_addr: cutlass.Int64,
    rank: cutlass.Int32, stage_packs: cutlass.Int32, rows_total: cutlass.Int32,
    stream: _cuda.CUstream,
):
    gemm_op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
        cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0])),
        mc_base, local_base, epochs_addr, rank, stage_packs, rows_total, stream,
    )


@functools.cache
def _compile_qa_splitk(device_index: int, tactic: fisk.SplitKTactic, use_pdl: bool, leading_dims: tuple):
    with torch.cuda.device(device_index):
        rep = fisk._make_compile_repr_tensors(torch.bfloat16, False, *leading_dims)
        return cute_ext.compile(
            _splitk_push_call,
            QaPushSplitKKernel(tactic=tactic, use_pdl=use_pdl, arch="sm_100"),
            rep[0], rep[1], rep[2],
            cutlass.Int64(0), cutlass.Int64(0), cutlass.Int64(0),
            cutlass.Int32(0), cutlass.Int32(0), cutlass.Int32(0),
            _cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )


# ---------------------------------------------------------------------------
# 3. Fused mla_qkv_a_rmsnorm + k_pe RoPE + FP8 KV Cache Store (+ POLL mode)
# ---------------------------------------------------------------------------
@triton.jit
def _lam_dirty(x, N: tl.constexpr):
    b = x.to(tl.uint16, bitcast=True)
    lo, hi = tl.split(tl.reshape(b, (N // 2, 2)))
    return tl.max(((lo == 0) & (hi == 0x8000)).to(tl.int32), axis=0)


@triton.jit
def _lam_poll(ptrs, mask, N: tl.constexpr):
    x = tl.load(ptrs, mask=mask, other=0.0, volatile=True)
    if N >= 2:
        while _lam_dirty(x, N) != 0:
            x = tl.load(ptrs, mask=mask, other=0.0, volatile=True)
    return x


@triton.jit
def _lam_wait(base, NWB: tl.constexpr, NW: tl.constexpr):
    if NW > 0:
        wptr = base.to(tl.pointer_type(tl.int32))
        offs = tl.arange(0, NWB)
        m = offs < NW
        w = tl.load(wptr + offs, mask=m, other=0, volatile=True)
        while tl.max((w == -2147483648).to(tl.int32), axis=0) != 0:
            w = tl.load(wptr + offs, mask=m, other=0, volatile=True)


@triton.jit
def _mla_qkv_a_rmsnorm_kvstore_kernel(
    # Input source (either local tensor when POLL=False, or Lamport AG stage base when POLL=True)
    src_ptr,
    src_row_stride,
    # Outputs
    q_out_ptr,          # [M, 2048] bf16
    kv_out_ptr,         # [M, 512] bf16 (only written when WRITE_KV_OUT=True)
    kpe_out_ptr,        # [M, 64] bf16 (only written when WRITE_KV_OUT=True)
    # Weights & eps
    q_w_ptr,
    kv_w_ptr,
    q_eps,
    kv_eps,
    # Direct FP8 KV cache scatter (when FUSE_KV_STORE=True)
    pos_ptr,            # [M] int64/int32
    cos_sin_ptr,        # [max_pos, 64] (first 32 cos, next 32 sin)
    cos_sin_stride,
    max_pos,
    loc_ptr,            # [M] int64/int32 (token_to_kv_pool slot)
    kv_buf_ptr,         # [num_slots, 576] fp8_e4m3fn
    kv_buf_stride,
    num_kv_slots,
    reserved_skip_index,
    # Lamport AG POLL state (when POLL=True)
    lam_epochs_ptr,
    lam_stage_elems,
    lam_total_packs,
    # Optional indexer wk+weights_proj extraction from Lamport AG stage (when EXTRACT_IDX=True)
    idx_out_ptr,        # [M, 160] bf16
    idx_out_stride,
    # Constexprs
    Q_DIM: tl.constexpr,          # 2048
    KV_DIM: tl.constexpr,         # 512
    KPE_DIM: tl.constexpr,        # 64
    IDX_DIM: tl.constexpr,        # 160 (or 0)
    IS_NEOX: tl.constexpr,
    POLL: tl.constexpr,
    FUSE_KV_STORE: tl.constexpr,
    WRITE_KV_OUT: tl.constexpr,
    EXTRACT_IDX: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    pid = tl.program_id(1)

    if POLL:
        lam_stage = (tl.load(lam_epochs_ptr, volatile=True).to(tl.uint32, bitcast=True) % 3).to(tl.int32)
        n_prog = tl.num_programs(0) * tl.num_programs(1)
        row_base = src_ptr + lam_stage.to(tl.int64) * lam_stage_elems + row * src_row_stride
    else:
        lam_stage = 0
        n_prog = 0
        row_base = src_ptr + row * src_row_stride

    if pid == 0:
        # Q RMSNorm (2048 cols)
        q_offs = tl.arange(0, Q_DIM)
        q_w = tl.load(q_w_ptr + q_offs).to(tl.float32)
        if POLL:
            q_val = _lam_poll(row_base + q_offs, q_offs < Q_DIM, Q_DIM)
        else:
            if USE_PDL:
                tl.extra.cuda.gdc_wait()
            q_val = tl.load(row_base + q_offs)
        qf = q_val.to(tl.float32)
        rstd = tl.math.rsqrt(tl.sum(qf * qf, axis=0) / Q_DIM + q_eps)
        tl.store(q_out_ptr + row * Q_DIM + q_offs, (qf * q_w * rstd).to(tl.bfloat16))
    elif pid == 1:
        # KV RMSNorm (512 cols) + optional k_pe RoPE (64 cols) + direct FP8 KV cache scatter
        kv_offs = tl.arange(0, KV_DIM)
        kv_w = tl.load(kv_w_ptr + kv_offs).to(tl.float32)
        if FUSE_KV_STORE:
            pos = tl.load(pos_ptr + row).to(tl.int64)
            safe_pos = tl.where((pos >= 0) & (pos < max_pos), pos, 0)
            loc = tl.load(loc_ptr + row).to(tl.int64)
            half_offs = tl.arange(0, KPE_DIM // 2)
            cos = tl.load(cos_sin_ptr + safe_pos * cos_sin_stride + half_offs).to(tl.float32)
            sin = tl.load(cos_sin_ptr + safe_pos * cos_sin_stride + (KPE_DIM // 2) + half_offs).to(tl.float32)

        if POLL:
            kv_val = _lam_poll(row_base + Q_DIM + kv_offs, kv_offs < KV_DIM, KV_DIM)
        else:
            if USE_PDL:
                tl.extra.cuda.gdc_wait()
            kv_val = tl.load(row_base + Q_DIM + kv_offs)

        kvf = kv_val.to(tl.float32)
        rstd = tl.math.rsqrt(tl.sum(kvf * kvf, axis=0) / KV_DIM + kv_eps)
        kv_norm_bf16 = (kvf * kv_w * rstd).to(tl.bfloat16)

        if WRITE_KV_OUT:
            tl.store(kv_out_ptr + row * KV_DIM + kv_offs, kv_norm_bf16)

        kpe_base = row_base + Q_DIM + KV_DIM
        if FUSE_KV_STORE:
            if POLL:
                _lam_wait(kpe_base, KPE_DIM // 2, KPE_DIM // 2)
            if IS_NEOX:
                x1 = tl.load(kpe_base + half_offs, volatile=POLL).to(tl.float32)
                x2 = tl.load(kpe_base + (KPE_DIM // 2) + half_offs, volatile=POLL).to(tl.float32)
            else:
                # Interleaved (GLM-5.3 rope_interleave=True)
                x1 = tl.load(kpe_base + half_offs * 2, volatile=POLL).to(tl.float32)
                x2 = tl.load(kpe_base + half_offs * 2 + 1, volatile=POLL).to(tl.float32)
            r1 = x1 * cos - x2 * sin
            r2 = x2 * cos + x1 * sin

            is_valid = (loc != reserved_skip_index) & (loc >= 0) & (loc < num_kv_slots)
            safe_loc = tl.where(is_valid, loc, 0)
            dst_row = kv_buf_ptr + safe_loc * kv_buf_stride
            # Store unscaled FP8 kv_c_norm [0:512]
            tl.store(dst_row + kv_offs, kv_norm_bf16.to(tl.float8e4nv), mask=is_valid)
            # Store unscaled FP8 k_pe_rope [512:576]
            if IS_NEOX:
                tl.store(dst_row + KV_DIM + half_offs, r1.to(tl.float8e4nv), mask=is_valid)
                tl.store(dst_row + KV_DIM + (KPE_DIM // 2) + half_offs, r2.to(tl.float8e4nv), mask=is_valid)
            else:
                tl.store(dst_row + KV_DIM + half_offs * 2, r1.to(tl.float8e4nv), mask=is_valid)
                tl.store(dst_row + KV_DIM + half_offs * 2 + 1, r2.to(tl.float8e4nv), mask=is_valid)
        else:
            # Non-fused KV store in POLL mode: still must observe k_pe before returning!
            if POLL:
                _lam_wait(kpe_base, KPE_DIM // 2, KPE_DIM // 2)
            if WRITE_KV_OUT:
                kpe_offs = tl.arange(0, KPE_DIM)
                kpe_v = tl.load(kpe_base + kpe_offs, volatile=POLL)
                tl.store(kpe_out_ptr + row * KPE_DIM + kpe_offs, kpe_v)
    else:
        if EXTRACT_IDX:
            # Extract fused [wk (128) | weights_proj (32)] from Lamport AG stage [2624:2784]
            idx_base = row_base + (Q_DIM + KV_DIM + KPE_DIM)
            _lam_wait(idx_base, 128, IDX_DIM // 2)
            ioffs = tl.arange(0, 256)
            imask = ioffs < IDX_DIM
            iv = tl.load(idx_base + ioffs, mask=imask, other=0.0, volatile=True)
            tl.store(idx_out_ptr + row * idx_out_stride + ioffs, iv, mask=imask)
        # Chain-anchor CTA in POLL mode: ensures QaPush dirty-stage cleanup completes
        # before any downstream consumer can advance the AG stage epoch!
        if POLL and USE_PDL:
            tl.extra.cuda.gdc_wait()

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()

    if POLL:
        # Advance stage epoch ONLY after ALL CTAs have loaded lam_stage AND finished reading it!
        tl.debug_barrier()
        arrived = tl.atomic_add(lam_epochs_ptr + 1, 1, sem="acq_rel", scope="gpu")
        if arrived == n_prog - 1:
            tl.store(lam_epochs_ptr + 2 + lam_stage, lam_total_packs)
            tl.store(lam_epochs_ptr + 1, 0)
            tl.store(lam_epochs_ptr, (lam_stage + 1) % 3)


# ---------------------------------------------------------------------------
# 4. Per-TP4-group Symmetric Memory State for QaPush (Hardware NVSwitch Multicast!)
# ---------------------------------------------------------------------------
class LamportAGState:
    """Manages 3-stage 4-rank symmetric-memory AG ring buffer with NVSwitch multicast_ptr."""

    def __init__(self, group: dist.ProcessGroup, rank: int, device: torch.device) -> None:
        self.group = group
        self.rank = rank
        self.world_size = 4
        self.device = device
        self.device_index = device.index
        # 3 stages * 4 ranks * MAX_M_Q rows * MAX_AG_N cols BF16 (~4.3 MB)
        self.stage_elems = 4 * MAX_M_Q * MAX_AG_N
        self.stage_packs = self.stage_elems // _PACK_ELEMS
        total_elems = 3 * self.stage_elems
        self.buf = symm_mem.empty((total_elems,), dtype=torch.bfloat16, device=device)
        self.buf.view(torch.int32).fill_(-2147483648)
        self.hdl = symm_mem.rendezvous(self.buf, group=group)
        self.mc_ptr = int(getattr(self.hdl, "multicast_ptr", 0))
        if not self.mc_ptr:
            raise RuntimeError("LamportAGState requires symm_mem multicast_ptr (NVSwitch NVLS)")
        self.local_ptr = self.buf.data_ptr()
        # epochs: [0]=stage, [1]=arrived, [2..4]=dirty_size (packs)
        self.epochs = torch.zeros((5,), dtype=torch.int32, device=device)
        self.epochs_ptr = self.epochs.data_ptr()
        # Pre-allocated dummy layout buffers (never written; zero allocation inside CUDA graph capture!)
        self._dummy_warp: Dict[int, torch.Tensor] = {
            2624: torch.empty((1, 2624), dtype=torch.bfloat16, device=device),
            2784: torch.empty((1, 2784), dtype=torch.bfloat16, device=device),
        }
        self._dummy_sk_by_n: Dict[int, torch.Tensor] = {
            2624: torch.empty((MAX_M_Q, 2624), dtype=torch.bfloat16, device=device),
            2784: torch.empty((MAX_M_Q, 2784), dtype=torch.bfloat16, device=device),
        }
        dist.barrier(group=group)

    def run_qa_push(
        self,
        x_local: torch.Tensor,  # [M_q, 6144] bf16
        w: torch.Tensor,        # [N, 6144] bf16 (N = 2624 or 2784)
        rows_total: int,
        pdl: bool = True,
    ) -> int:
        """Compute x_local @ w.T on M_q local rows and multicast-push into Lamport AG stage."""
        m_q, k = x_local.shape
        n = w.shape[0]
        assert m_q <= 32 and k == 6144 and n <= MAX_AG_N and (n % 8 == 0)
        assert x_local.dtype == w.dtype == torch.bfloat16 and x_local.is_contiguous() and w.is_contiguous()
        if m_q <= 16:
            tactic = fiw.WarpSplitKTactic(32, 16 if m_q > 8 else 8, 256, 9 if m_q > 8 else 10, 2)
            compiled = _compile_qa_warp(self.device_index, n, k, tactic, pdl)
            dummy = self._dummy_warp.get(n)
            if dummy is None:
                dummy = torch.empty((1, n), dtype=torch.bfloat16, device=self.device)
                self._dummy_warp[n] = dummy
            compiled(
                _from_dlpack_warp(w),
                _from_dlpack_warp(x_local, dynamic_m=True),
                _from_dlpack_warp(dummy, dynamic_m=True),
                cutlass.Int64(self.mc_ptr),
                cutlass.Int64(self.local_ptr),
                cutlass.Int64(self.epochs_ptr),
                cutlass.Int32(self.rank),
                cutlass.Int32(self.stage_packs),
                cutlass.Int32(rows_total),
                _cuda.CUstream(torch.cuda.current_stream(self.device).cuda_stream),
            )
        else:
            # 17 <= M_q <= 32 (e.g. bs=12 M_q=21): cluster split-K tcgen05 (64, 32, 3, 8)
            tactic = fisk.SplitKTactic(64, 32, 3, 8)
            sk_base = self._dummy_sk_by_n.get(n)
            if sk_base is None:
                sk_base = torch.empty((MAX_M_Q, n), dtype=torch.bfloat16, device=self.device)
                self._dummy_sk_by_n[n] = sk_base
            dummy = sk_base[:m_q]
            a_, b_, c_, _, leading = fisk._to_cute_swap(x_local, w.T, dummy, None)
            compiled = _compile_qa_splitk(self.device_index, tactic, pdl, leading)
            compiled(
                a_, b_, c_,
                cutlass.Int64(self.mc_ptr),
                cutlass.Int64(self.local_ptr),
                cutlass.Int64(self.epochs_ptr),
                cutlass.Int32(self.rank),
                cutlass.Int32(self.stage_packs),
                cutlass.Int32(rows_total),
                _cuda.CUstream(torch.cuda.current_stream(self.device).cuda_stream),
            )
        return n

    def run_poll_norm_kvstore(
        self,
        num_tokens: int,
        n_cols: int,
        q_weight: torch.Tensor,
        q_eps: float,
        kv_weight: torch.Tensor,
        kv_eps: float,
        *,
        positions: Optional[torch.Tensor] = None,
        cos_sin_cache: Optional[torch.Tensor] = None,
        is_neox: bool = False,
        kv_buffer: Optional[torch.Tensor] = None,
        loc: Optional[torch.Tensor] = None,
        reserved_skip_index: int = 0,
        fuse_kv_store: bool = True,
        write_kv_out: bool = False,
        extract_idx_dim: int = 0,
        use_pdl: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Poll Lamport AG stage, compute q_a_norm + kv_a_norm + optional FP8 KV store & idx extract."""
        q_out = torch.empty((num_tokens, 2048), dtype=torch.bfloat16, device=self.device)
        kv_out = torch.empty((num_tokens, 512), dtype=torch.bfloat16, device=self.device) if write_kv_out else q_out
        kpe_out = torch.empty((num_tokens, 64), dtype=torch.bfloat16, device=self.device) if write_kv_out else q_out
        idx_out = (
            torch.empty((num_tokens, extract_idx_dim), dtype=torch.bfloat16, device=self.device)
            if extract_idx_dim > 0
            else q_out
        )
        total_packs = num_tokens * (n_cols // _PACK_ELEMS)
        # Grid (num_tokens, 3): pid=0 -> q_norm, pid=1 -> kv_norm+rope+kv_store, pid=2 -> idx extract OR PDL chain anchor
        _mla_qkv_a_rmsnorm_kvstore_kernel[(num_tokens, 3)](
            self.buf, n_cols,
            q_out, kv_out, kpe_out,
            q_weight, kv_weight, float(q_eps), float(kv_eps),
            positions if positions is not None else q_out,
            cos_sin_cache if cos_sin_cache is not None else q_out,
            cos_sin_cache.stride(0) if cos_sin_cache is not None else 0,
            cos_sin_cache.shape[0] if cos_sin_cache is not None else 1,
            loc if loc is not None else q_out,
            kv_buffer if kv_buffer is not None else q_out,
            kv_buffer.stride(0) if kv_buffer is not None else 0,
            kv_buffer.shape[0] if kv_buffer is not None else 1,
            int(reserved_skip_index),
            self.epochs, self.stage_elems, total_packs,
            idx_out, extract_idx_dim if extract_idx_dim > 0 else 0,
            Q_DIM=2048, KV_DIM=512, KPE_DIM=64, IDX_DIM=extract_idx_dim,
            IS_NEOX=is_neox,
            POLL=True,
            FUSE_KV_STORE=fuse_kv_store,
            WRITE_KV_OUT=write_kv_out,
            EXTRACT_IDX=(extract_idx_dim > 0),
            USE_PDL=use_pdl,
            num_warps=8,
            **({"launch_pdl": True} if use_pdl else {}),
        )
        return (
            q_out,
            kv_out if write_kv_out else None,
            kpe_out if write_kv_out else None,
            idx_out if extract_idx_dim > 0 else None,
        )


def run_standalone_norm_kvstore(
    src: torch.Tensor,
    q_weight: torch.Tensor,
    q_eps: float,
    kv_weight: torch.Tensor,
    kv_eps: float,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    is_neox: bool,
    kv_buffer: torch.Tensor,
    loc: torch.Tensor,
    reserved_skip_index: int = 0,
    use_pdl: bool = True,
) -> torch.Tensor:
    """Standalone (non-POLL) fused q_a_norm + kv_a_norm + k_pe RoPE + direct FP8 KV cache scatter."""
    num_tokens = src.shape[0]
    q_out = torch.empty((num_tokens, 2048), dtype=torch.bfloat16, device=src.device)
    _mla_qkv_a_rmsnorm_kvstore_kernel[(num_tokens, 2)](
        src, src.stride(0),
        q_out, q_out, q_out,
        q_weight, kv_weight, float(q_eps), float(kv_eps),
        positions, cos_sin_cache, cos_sin_cache.stride(0), cos_sin_cache.shape[0],
        loc, kv_buffer, kv_buffer.stride(0), kv_buffer.shape[0], int(reserved_skip_index),
        q_out, 0, 0,
        q_out, 0,
        Q_DIM=2048, KV_DIM=512, KPE_DIM=64, IDX_DIM=0,
        IS_NEOX=is_neox,
        POLL=False,
        FUSE_KV_STORE=True,
        WRITE_KV_OUT=False,
        EXTRACT_IDX=False,
        USE_PDL=use_pdl,
        num_warps=8,
        **({"launch_pdl": True} if use_pdl else {}),
    )
    return q_out


_AG_STATES: Dict[str, Optional[LamportAGState]] = {}


def get_lamport_ag_state(device: torch.device) -> Optional[LamportAGState]:
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    if parallel.attn_tp_size != 4:
        return None
    gc = parallel.attn_tp_group
    if gc.world_size != 4:
        return None
    key = gc.unique_name
    if key in _AG_STATES:
        return _AG_STATES[key]
    if torch.cuda.is_current_stream_capturing():
        return None
    try:
        st = LamportAGState(gc.device_group, gc.rank_in_group, device)
        _AG_STATES[key] = st
        return st
    except Exception as exc:
        logger.warning("LamportAGState init failed: %s", exc)
        _AG_STATES[key] = None
        return None
