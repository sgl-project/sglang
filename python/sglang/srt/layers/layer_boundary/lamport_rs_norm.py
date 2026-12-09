"""Fused o_proj -> 4-Rank Lamport RS Push + NVRTC 3-CTA-Cluster PDL RS+Res+RMSNorm.

Architecture (strictly lossless BF16/FP32):
  1. LamportRSState:
     Allocates a 3-stage symmetric-memory ring buffer `[3, 4, MAX_M_Q, 6144]` BF16
     over the intra-tray 4-rank `attn_tp_group` via `torch.distributed._symmetric_memory`,
     initialized to sentinel 32-bit word `0x80000000` (BF16 pair (+0.0, -0.0)), plus GPU
     epoch state `epochs_rs = [stage, arrived, dirty0, dirty1, dirty2]` (uint32[5]).
  2. OprojPushTgvKernel (subclasses SGLang's TgvGemmCuteExtKernel):
     Fuses the 4-rank intra-tray RS push directly into `o_proj (6144, 4096)`'s epilogue:
       - Uses matching 2-CTA tiles, FP32 accumulation, and single BF16 rounding as `sgl_tgv`.
       - Releases PDL dependent launch right after reading `stage`, so `lamport_rs_add_norm`
         launches concurrently with `o_proj`'s K-loop.
       - Epilogue stages BF16 tile in SMEM and stores sanitized 16-byte packs (`0x80000000 -> 0`)
         directly to owner rank `d = row // M_q`'s symmetric RS buffer at slot `rank`
         (avoiding a local `[M, 6144]` HBM write/read round-trip).
  3. NVRTC CUDA `lamport_rs_add_norm` (`CLUSTER=3` CTAs per row, `THREADS=256`, `ROW_PACKS=768`):
     - 3 CTAs per row (= 768 threads/row = 1 thread per 16-byte pack of H=6144).
     - `pushed=True`: skips PDL wait and push phase; polls all 4 slots with volatile 16B loads,
       accumulates in fixed rank order 0..3 in FP32, rounds to BF16, adds residual, stores new
       residual, computes exact 3-CTA cluster sum-of-squares via DSMEM `mapa.shared::cluster`,
       writes `norm_out`, cleans dirty stage `(cur+2)%3`, and advances `epochs_rs`.
     - `pushed=False`: standalone fast 3-CTA-cluster PDL RS+Res+RMSNorm for non-pushed callers.
"""
from __future__ import annotations

import ctypes
import functools
import logging
import os
from typing import Dict, Optional, Tuple

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import dsl_user_op

from sglang.kernels.ops.gemm import cutedsl_bf16_gemm as sgl_tgv

logger = logging.getLogger(__name__)

_THREADS = 256
_ROW = 6144
_PACK_ELEMS = 8  # BF16 per 16-byte pack
_ROW_PACKS = _ROW // _PACK_ELEMS  # 768 = 3 * 256
MAX_M_Q = 64  # up to M=256 tokens per DP group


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
def _bar_arrive(bar_id: int, count: int, *, loc=None, ip=None):
    _asm(None, [], f"bar.arrive {bar_id}, {count};", "")


@dsl_user_op
def _bar_sync(bar_id: int, count: int, *, loc=None, ip=None):
    _asm(None, [], f"bar.sync {bar_id}, {count};", "")


@dsl_user_op
def _push_pack_unicast(saddr, gaddr, pad, *, loc=None, ip=None):
    _asm(
        None,
        [saddr.ir_value(loc=loc, ip=ip), gaddr.ir_value(loc=loc, ip=ip), pad.ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 a, b, c, d; .reg .pred p, z;"
        " setp.ge.s32 z, $2, 0;"
        " ld.shared.v4.b32 {a, b, c, d}, [$0];"
        " setp.eq.b32 p, a, 0x80000000; selp.b32 a, 0, a, p;"
        " setp.eq.b32 p, b, 0x80000000; selp.b32 b, 0, b, p;"
        " setp.eq.b32 p, c, 0x80000000; selp.b32 c, 0, c, p;"
        " setp.eq.b32 p, d, 0x80000000; selp.b32 d, 0, d, p;"
        " @z mov.b32 a, 0; @z mov.b32 b, 0; @z mov.b32 c, 0; @z mov.b32 d, 0;"
        " st.global.v4.b32 [$1], {a, b, c, d}; }",
        "r,l,r",
    )


# ---------------------------------------------------------------------------
# OprojPushTgvKernel (subclasses SGLang's Xid-13-safe TgvGemmCuteExtKernel)
# ---------------------------------------------------------------------------
class OprojPushTgvKernel(sgl_tgv.TgvGemmCuteExtKernel):
    def __init__(
        self,
        *,
        cta_m: int,
        cta_n: int,
        num_ab_stage: int,
        use_2cta: bool,
        use_pdl: bool,
    ) -> None:
        super().__init__(
            acc_dtype=cutlass.Float32,
            cta_m=cta_m,
            cta_n=cta_n,
            cta_k=sgl_tgv._TGV_CUTE_EXT_CTA_K,
            num_ab_stage=num_ab_stage,
            use_2cta=use_2cta,
            use_pdl=use_pdl,
            has_bias=False,
            out_dtype=cutlass.BFloat16,
        )
        self.stage_bar_count = 32 + 128

    @cute.experimental.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        peers: cute.Tensor,
        epochs_addr: cutlass.Int64,
        rank: cutlass.Int32,
        stage_packs: cutlass.Int32,
        rows_per_rank: cutlass.Int32,
        in_rows: cutlass.Int32,
        stream: _cuda.CUstream,
    ):
        grid = cute.round_up(
            (
                cute.ceil_div(c.layout.shape[0], self.cta_m),
                cute.ceil_div(c.layout.shape[1], self.cta_n),
                c.layout.shape[2],
            ),
            self.cluster_shape,
        )
        self.kernel(
            a, b, c, peers, epochs_addr, rank, stage_packs, rows_per_rank, in_rows
        ).launch(
            grid=grid,
            block=(self.threads_per_cta, 1, 1),
            cluster=self.cluster_shape,
            smem=cute.Int64(sgl_tgv.utils.get_smem_capacity_in_bytes("sm_100")),
            stream=stream,
            use_pdl=self.pdl_launch,
        )

    @cute.experimental.kernel
    def kernel(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        peers: cute.Tensor,
        epochs_addr: cutlass.Int64,
        rank: cutlass.Int32,
        stage_packs: cutlass.Int32,
        rows_per_rank: cutlass.Int32,
        in_rows: cutlass.Int32,
    ):
        DMA_Stage = self.num_ab_stage
        sm100_utils = sgl_tgv.sm100_utils
        utils = sgl_tgv.utils
        a_major = utils.LayoutEnum.from_tensor(mA).mma_major_mode()
        b_major = utils.LayoutEnum.from_tensor(mB).mma_major_mode()
        ab_dtype = mA.element_type
        c_dtype = mC.element_type
        d_layout = utils.LayoutEnum.from_tensor(mC)

        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            ab_dtype, ab_dtype, a_major, b_major, self.acc_dtype,
            self.cta_group, self.mma_tiler_mn,
        )
        num_mma_ctas = cute.size(tiled_mma.thr_id.shape)
        mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        mma_inst_tile_k = self.cta_k // mma_inst_shape_k
        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        a_tiler_mk = (self.cta_m, self.cta_k)
        b_tiler_nk = (self.cta_n // num_mma_ctas, self.cta_k)
        c_tiler_mn = (self.cta_m, self.cta_n)

        bidx, bidy, bidz = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        leader_rank = cutlass.Int32(0)
        if cutlass.const_expr(self.use_2cta):
            cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            is_leader = cta_rank_in_cluster == 0
        else:
            cta_rank_in_cluster = leader_rank
            is_leader = cutlass.Boolean(True)

        sA = cute_ext.allocate(
            ab_dtype, cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_a(tiled_mma, mnk_tiler, ab_dtype, DMA_Stage),
            alignment=1024,
        )
        sB = cute_ext.allocate(
            ab_dtype, cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_b(tiled_mma, mnk_tiler, ab_dtype, DMA_Stage),
            alignment=1024,
        )
        acc_layout = cute_ext.make_tmem_layout_acc(tiled_mma, self.mma_tiler_mn, acc_stage=1)

        def _bar(n):
            return cute_ext.allocate(
                cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(n), alignment=8
            ).iterator

        bar_full = _bar(DMA_Stage)
        bar_empty = _bar(DMA_Stage)
        bar_mma_epilog = _bar(1)
        bar_tmem_alloc = _bar(1)
        bar_tmem_dealloc = None
        if cutlass.const_expr(self.use_2cta):
            bar_tmem_dealloc = _bar(1)
        tmem_base_ptr = cute_ext.allocate(
            cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(1), alignment=4
        ).iterator

        # RS stage slot + BF16 staging tile [token][feature]
        stage_slot = cute_ext.allocate(
            cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(4), alignment=16
        )
        staging = cute_ext.allocate(
            c_dtype, cute.AddressSpace.smem,
            cute.make_layout((self.cta_m, self.cta_n), stride=(1, self.cta_m)),
            alignment=128,
        )

        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(DMA_Stage):
                    cute.arch.mbarrier_init(bar_full + i, 2 * num_mma_ctas)
                for i in range(DMA_Stage):
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem_alloc, 32 + 128)
                if cutlass.const_expr(self.use_2cta):
                    cute.arch.mbarrier_init(bar_tmem_dealloc, 32)
        cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.use_2cta):
            cute.arch.cluster_arrive_relaxed()
        else:
            cute.arch.barrier()

        k_tile_count = cute.ceil_div(cute.size(mA, mode=[1]), self.cta_k)
        a_cta_v_map = cute_ext.get_cta_v_map_ab(mA, mnk_tiler, tiled_mma, "A")
        b_cta_v_map = cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B")
        gA_tile = cute.local_tile(mA, a_tiler_mk, (bidx, None, bidz))
        if cutlass.const_expr(self.use_2cta):
            gB_n_idx = bidy * num_mma_ctas + cta_rank_in_cluster
        else:
            gB_n_idx = bidy
        gB_tile = cute.local_tile(mB, b_tiler_nk, (gB_n_idx, None, bidz))
        gD_tile = cute.local_tile(mC, c_tiler_mn, (bidx, bidy, bidz))

        if cutlass.const_expr(self.use_2cta):
            cute.arch.cluster_wait()

        if warp_idx == 0:
            self.push_dma_a_warp(
                bar_full, bar_empty, leader_rank, gA_tile, sA, a_cta_v_map, k_tile_count
            )
        elif warp_idx == 1:
            self.push_dma_b_warp(
                bar_full, bar_empty, leader_rank, gB_tile, sB, b_cta_v_map, k_tile_count,
                epochs_addr, stage_slot,
            )
        elif warp_idx == 2:
            self.mma_warp(
                is_leader, bar_full, bar_empty, bar_mma_epilog, bar_tmem_alloc,
                bar_tmem_dealloc, cta_rank_in_cluster, tiled_mma, sA, sB,
                tmem_base_ptr, acc_layout, mma_inst_tile_k, k_tile_count,
            )
        elif warp_idx >= 4:
            self.push_epilog_warp(
                bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr, acc_layout, gD_tile,
                tidx - 128, c_dtype, d_layout, staging, stage_slot, peers, rank,
                stage_packs, rows_per_rank, in_rows, bidx, bidy,
            )

        if cutlass.const_expr(self.use_2cta):
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()

    @cute.experimental.jit
    def push_dma_a_warp(
        self, bar_full, bar_empty, leader_rank: cutlass.Int32, gA_tile: cute.Tensor,
        sA: cute.Tensor, a_cta_v_map: cute.Layout, k_tile_count: cutlass.Int32,
    ):
        DMA_Stage = self.num_ab_stage
        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % DMA_Stage
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bar_full + stage,
                    cute.size_in_bytes(sA.element_type, cute.slice_(sA.layout, (None, None, None, 0))),
                    peer_cta_rank_in_cluster=leader_rank if self.use_2cta else None,
                )
            cute_ext.tma_load(
                gA_tile[None, None, k_tile], sA[None, None, None, stage],
                (bar_full + stage).value, cta_v_map=a_cta_v_map,
                tma_operation_type=self.tma_op, update_expect_tx=False,
            )
            if stage == (DMA_Stage - 1):
                empty_phase = empty_phase ^ 1
        for k_tile in cutlass.range(DMA_Stage, unroll=1):
            stage = (k_tile + k_tile_count) % DMA_Stage
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            if stage == (DMA_Stage - 1):
                empty_phase = empty_phase ^ 1

    @cute.experimental.jit
    def push_dma_b_warp(
        self, bar_full, bar_empty, leader_rank: cutlass.Int32, gB_tile: cute.Tensor,
        sB: cute.Tensor, b_cta_v_map: cute.Layout, k_tile_count: cutlass.Int32,
        epochs_addr: cutlass.Int64, stage_slot,
    ):
        DMA_Stage = self.num_ab_stage
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        cur = _ld_stage(epochs_addr)
        if cute.arch.lane_idx() == 0:
            stage_slot[0] = cur
        _bar_arrive(2, self.stage_bar_count)
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()
        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % DMA_Stage
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bar_full + stage,
                    cute.size_in_bytes(sB.element_type, cute.slice_(sB.layout, (None, None, None, 0))),
                    peer_cta_rank_in_cluster=leader_rank if self.use_2cta else None,
                )
            cute_ext.tma_load(
                gB_tile[None, None, k_tile], sB[None, None, None, stage],
                (bar_full + stage).value, cta_v_map=b_cta_v_map,
                tma_operation_type=self.tma_op, update_expect_tx=False,
            )
            if stage == (DMA_Stage - 1):
                empty_phase = empty_phase ^ 1
        for k_tile in cutlass.range(DMA_Stage, unroll=1):
            stage = (k_tile + k_tile_count) % DMA_Stage
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            if stage == (DMA_Stage - 1):
                empty_phase = empty_phase ^ 1

    @cute.experimental.jit
    def push_epilog_warp(
        self, bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr, acc_layout: cutlass.Constexpr,
        gD_tile: cute.Tensor, epi_tid: cutlass.Int32, c_dtype: cutlass.Constexpr,
        d_layout: cutlass.Constexpr, staging, stage_slot, peers: cute.Tensor,
        rank: cutlass.Int32, stage_packs: cutlass.Int32, rows_per_rank: cutlass.Int32,
        in_rows: cutlass.Int32, bidx: cutlass.Int32, bidy: cutlass.Int32,
    ):
        sm100_utils = sgl_tgv.sm100_utils
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
        acc_view = cute.make_tensor(tmem_ptr, acc_layout)[((None, None), 0, 0, 0)]
        epi_tile = (self.cta_m, self.cta_n)
        copy_atom_t2r = sm100_utils.get_tmem_load_op(
            (self.cta_m, self.cta_n, self.cta_k), d_layout, c_dtype,
            self.acc_dtype, epi_tile, self.use_2cta,
        )
        tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(copy_atom_t2r, acc_view)
        gD_epi = cute.flat_divide(gD_tile, epi_tile)
        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi, epi_tid)
        rAcc = cute_ext.allocate(self.acc_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32)
        rD = cute_ext.allocate(c_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32)
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)
        cute.arch.mbarrier_wait(bar_mma_epilog, 0)
        cute_ext.partition_and_copy(thr_t2r, acc_view, rAcc)
        cute.arch.fence_view_async_tmem_load()
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        rD.store(rAcc.load().to(c_dtype))
        # Stage BF16 tile in SMEM [token][feature], then push 16-byte packs to owner peers
        cute_ext.partition_and_copy(thr_t2r, rD, staging)
        _bar_sync(3, 128)
        _bar_sync(2, self.stage_bar_count)
        stage_cur = stage_slot[0]
        tile_packs = self.cta_m // 8
        n_packs = self.cta_n * tile_packs
        sbase = staging.iterator.toint()
        size_per_rank = rows_per_rank * _ROW_PACKS
        total_rows = rows_per_rank * 4
        for it in cutlass.range_constexpr((n_packs + 127) // 128):
            pack = it * 128 + epi_tid
            tok = pack // tile_packs
            fp = pack % tile_packs
            row = bidy * self.cta_n + tok
            col_pack = bidx * tile_packs + fp
            if pack < n_packs:
                if row < total_rows:
                    if col_pack < _ROW_PACKS:
                        d = row // rows_per_rank
                        pbase = peers[d]
                        dst = (
                            cutlass.Int64(stage_cur) * cutlass.Int64(stage_packs)
                            + cutlass.Int64(rank) * cutlass.Int64(size_per_rank)
                            + cutlass.Int64(row - d * rows_per_rank) * cutlass.Int64(_ROW_PACKS)
                            + cutlass.Int64(col_pack)
                        )
                        _push_pack_unicast(
                            sbase + (tok * self.cta_m + fp * 8) * 2,
                            pbase + dst * cutlass.Int64(16),
                            row - in_rows,
                        )


@cute.experimental.jit
def _oproj_push_call(
    gemm_op: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    peers: cute.Tensor,
    epochs_addr: cutlass.Int64,
    rank: cutlass.Int32,
    stage_packs: cutlass.Int32,
    rows_per_rank: cutlass.Int32,
    in_rows: cutlass.Int32,
    stream: _cuda.CUstream,
):
    gemm_op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
        cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0])),
        peers, epochs_addr, rank, stage_packs, rows_per_rank, in_rows, stream,
    )


@functools.cache
def _compile_oproj_push(device_index: int, tactic: int, use_pdl: bool, leading: tuple):
    cta_m, cta_n, stages, use_2cta = sgl_tgv._TGV_CUTE_EXT_TACTIC_CONFIGS[tactic]
    cta_k = sgl_tgv._TGV_CUTE_EXT_CTA_K
    smem_cap = sgl_tgv.utils.get_smem_capacity_in_bytes("sm_100")
    stage_bytes = (cta_m + (cta_n // 2 if use_2cta else cta_n)) * cta_k * 2
    staging_bytes = cta_m * cta_n * 2 + 1024
    max_stages = max(2, (smem_cap - staging_bytes) // stage_bytes)
    stages = min(stages, max_stages)
    with torch.cuda.device(device_index):
        gemm = OprojPushTgvKernel(
            cta_m=cta_m, cta_n=cta_n, num_ab_stage=stages,
            use_2cta=use_2cta, use_pdl=use_pdl,
        )
        a_, b_, c_, _ = sgl_tgv._make_compile_repr_tensors(
            torch.bfloat16, torch.bfloat16, False, *leading
        )
        peers = from_dlpack(torch.zeros(4, dtype=torch.int64, device="cuda"), assumed_align=16)
        return cute_ext.compile(
            _oproj_push_call, gemm, a_, b_, c_, peers,
            cutlass.Int64(0), cutlass.Int32(0), cutlass.Int32(0),
            cutlass.Int32(0), cutlass.Int32(0), sgl_tgv.make_fake_stream(),
        )


def pick_oproj_push_tactic(m: int) -> int:
    """Pick optimal SM103 2-CTA TGV tactic for o_proj (6144, 4096)."""
    if m <= 16:
        return 18  # (64, 16, 12, True)
    if m <= 32:
        return 21  # (64, 32, 11, True)
    if m <= 64:
        return 23  # (64, 64, 9, True)  — 10.08 us cold-L2
    return 24      # (64, 128, 7, True) — 11.11 us cold-L2


# ---------------------------------------------------------------------------
# NVRTC CUDA 3-CTA-Cluster PDL Lamport RS + Residual + RMSNorm
# ---------------------------------------------------------------------------
_RS_NORM_SOURCE = r"""
#include <cuda_bf16.h>

typedef unsigned int u32;
typedef unsigned long long u64;

#define NGPUS 4
#define THREADS 256
#define ROW_PACKS 768
#define CLUSTER (ROW_PACKS / THREADS)  // 3 CTAs per row

struct __align__(16) Pack { u32 w[4]; };

__device__ __forceinline__ Pack ld_volatile_pack(const Pack* p) {
  Pack v;
  asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.w[0]), "=r"(v.w[1]), "=r"(v.w[2]), "=r"(v.w[3])
               : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ bool is_dirty(const Pack& v) {
#pragma unroll
  for (int i = 0; i < 4; ++i) if (v.w[i] == 0x80000000U) return true;
  return false;
}
__device__ __forceinline__ Pack sanitize(Pack v) {
#pragma unroll
  for (int i = 0; i < 4; ++i) if (v.w[i] == 0x80000000U) v.w[i] = 0;
  return v;
}
__device__ __forceinline__ Pack sentinel() {
  Pack v;
#pragma unroll
  for (int i = 0; i < 4; ++i) v.w[i] = 0x80000000U;
  return v;
}
__device__ __forceinline__ void unpack8(const Pack& p, float (&f)[8]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&p.w[i]);
    f[2 * i] = __bfloat162float(b.x);
    f[2 * i + 1] = __bfloat162float(b.y);
  }
}
__device__ __forceinline__ Pack pack8(const float (&f)[8]) {
  Pack p;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    __nv_bfloat162 b;
    b.x = __float2bfloat16(f[2 * i]);
    b.y = __float2bfloat16(f[2 * i + 1]);
    p.w[i] = *reinterpret_cast<u32*>(&b);
  }
  return p;
}
__device__ __forceinline__ void cta_arrive(u32* counter) {
  if (threadIdx.x < 32) {
    asm volatile("barrier.cta.sync 1, %0;" : : "r"(blockDim.x) : "memory");
    if (threadIdx.x == 0) {
      asm volatile("red.async.release.global.gpu.add.u32 [%0], 1;" : : "l"(counter) : "memory");
    }
  } else {
    asm volatile("barrier.cta.arrive 1, %0;" : : "r"(blockDim.x) : "memory");
  }
}

extern "C" __global__ void __launch_bounds__(THREADS, 1)
lamport_rs_add_norm(const u64* __restrict__ peers,
                       const Pack* __restrict__ input,     // [in_rows, 6144] bf16 (unused when pushed=1)
                       Pack* __restrict__ out,             // [rows, 6144] bf16
                       Pack* __restrict__ residual,        // [rows, 6144] bf16 (in-place updated)
                       const Pack* __restrict__ gamma,     // [6144] bf16
                       u32* __restrict__ epochs,           // [5]: stage, arrived, dirty0..2
                       int rank, int rows, int in_rows, int stage_size, float eps,
                       int pushed) {
  if (!pushed) asm volatile("griddepcontrol.wait;" ::: "memory");
  const int size_per_rank = rows * ROW_PACKS;
  const int tid = blockIdx.x * THREADS + threadIdx.x;
  const int stride = gridDim.x * THREADS;
  const u32 epoch = epochs[0];
  const int cur = epoch % 3;
  const int dirty = (cur + 2) % 3;
  const int dirty_size = epochs[2 + dirty];
  Pack* local = reinterpret_cast<Pack*>(peers[rank]);
  Pack* cur_local = local + (size_t)cur * stage_size;
  Pack* dirty_local = local + (size_t)dirty * stage_size;

  // 1. Push (skipped when pushed=1: OprojPushTgvKernel already wrote all 4 slots)
  const int in_packs = in_rows * ROW_PACKS;
  for (int p = pushed ? (NGPUS - 1) * size_per_rank : tid; p < (NGPUS - 1) * size_per_rank; p += stride) {
    int k = p / size_per_rank;
    int idx = p - k * size_per_rank;
    int d = (rank + 1 + k) & 3;  // cyclic permutation: zero 3-to-1 NVLink incast
    Pack* dst = reinterpret_cast<Pack*>(peers[d]) + (size_t)cur * stage_size +
                (size_t)rank * size_per_rank;
    int src = d * size_per_rank + idx;
    dst[idx] = src < in_packs ? sanitize(input[src]) : Pack{{0u, 0u, 0u, 0u}};
  }

  // 2. Clean quiescent stage (cur+2)%3 while NVLink packets are in flight
  for (int idx = tid; idx < dirty_size; idx += stride) dirty_local[idx] = sentinel();

  // 3. 3-CTA cluster per row: poll 4 slots, sum in rank order, residual add, DSMEM RMSNorm
  __shared__ float warp_sums[THREADS / 32];
  __shared__ float cta_sum;
  u32 crank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(crank));
  const int n_clusters = gridDim.x / CLUSTER;
  const int cluster_id = blockIdx.x / CLUSTER;

  for (int row = cluster_id; row < rows; row += n_clusters) {
    const int col = crank * THREADS + threadIdx.x;
    const int idx = row * ROW_PACKS + col;
    Pack v[NGPUS];
#pragma unroll
    for (int s = 0; s < NGPUS; ++s) {
      if (s == rank && !pushed) {
        int src = rank * size_per_rank + idx;
        v[s] = src < in_packs ? input[src] : Pack{{0u, 0u, 0u, 0u}};
      } else {
        v[s] = ld_volatile_pack(cur_local + (size_t)s * size_per_rank + idx);
      }
    }
    Pack rp = residual[(size_t)row * ROW_PACKS + col];
    Pack gp = gamma[col];
    bool pending = true;
    while (pending) {
      pending = false;
#pragma unroll
      for (int s = 0; s < NGPUS; ++s) {
        if ((s != rank || pushed) && is_dirty(v[s])) {
          v[s] = ld_volatile_pack(cur_local + (size_t)s * size_per_rank + idx);
          pending = true;
        }
      }
    }
    float acc[8], t[8];
    unpack8(v[0], acc);
#pragma unroll
    for (int s = 1; s < NGPUS; ++s) {
      unpack8(v[s], t);
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[e] += t[e];
    }
    Pack rs = pack8(acc);
    float x[8], r[8], zz[8], z[8];
    unpack8(rs, x);
    unpack8(rp, r);
#pragma unroll
    for (int e = 0; e < 8; ++e) zz[e] = x[e] + r[e];
    Pack zp = pack8(zz);
    residual[(size_t)row * ROW_PACKS + col] = zp;
    unpack8(zp, z);

    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += z[e] * z[e];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
      float c = 0.f;
#pragma unroll
      for (int w = 0; w < THREADS / 32; ++w) c += warp_sums[w];
      cta_sum = c;
    }
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    float tot = 0.f;
    {
      u32 local_addr = static_cast<u32>(__cvta_generic_to_shared(&cta_sum));
#pragma unroll
      for (u32 k = 0; k < CLUSTER; ++k) {
        u32 remote;
        float val;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(local_addr), "r"(k));
        asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(val) : "r"(remote) : "memory");
        tot += val;
      }
    }
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    const float scale = rsqrtf(tot / (float)(ROW_PACKS * 8) + eps);
    float g[8], o8[8];
    unpack8(gp, g);
#pragma unroll
    for (int e = 0; e < 8; ++e) o8[e] = z[e] * scale * g[e];
    out[(size_t)row * ROW_PACKS + col] = pack8(o8);
  }

  // 4. Signal completion only AFTER dirty-stage clean AND all out/residual stores finish,
  //    then advance epoch on CTA 0. Launch dependents AFTER outputs are written!
  cta_arrive(&epochs[1]);
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (tid == 0) {
    while (*reinterpret_cast<volatile u32*>(&epochs[1]) < gridDim.x) {}
    epochs[2 + cur] = size_per_rank * NGPUS;
    epochs[0] = (cur + 1) % 3;
    epochs[1] = 0;
  }
}
"""


def _include_dirs() -> list[str]:
    dirs = []
    for root in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"), "/usr/local/cuda"):
        if root and os.path.isfile(os.path.join(root, "include", "cuda_bf16.h")):
            dirs.append(os.path.join(root, "include"))
    return dirs


@functools.cache
def _rs_norm_kernel(device_index: int):
    for lib in ("/usr/local/cuda/lib64/libnvrtc.so.13", "/usr/local/cuda/lib64/libnvrtc.so"):
        if os.path.exists(lib):
            try:
                ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
                break
            except OSError:
                pass
    from cuda.bindings import driver as cu
    from cuda.bindings import nvrtc

    major, minor = torch.cuda.get_device_capability(device_index)
    arch = f"sm_{major}{minor}a"
    opts = [f"--gpu-architecture={arch}".encode(), b"-std=c++17", b"-default-device"]
    opts += [f"-I{d}".encode() for d in _include_dirs()]
    err, prog = nvrtc.nvrtcCreateProgram(_RS_NORM_SOURCE.encode(), b"lamport_rs_norm.cu", 0, [], [])
    assert err == nvrtc.nvrtcResult.NVRTC_SUCCESS, f"nvrtcCreateProgram: {err}"
    try:
        (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            _, sz = nvrtc.nvrtcGetProgramLogSize(prog)
            log = b" " * sz
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(f"NVRTC lamport_rs_norm compile failed:\n{log.decode(errors='replace')}")
        _, sz = nvrtc.nvrtcGetCUBINSize(prog)
        cubin = b" " * sz
        (err,) = nvrtc.nvrtcGetCUBIN(prog, cubin)
        assert err == nvrtc.nvrtcResult.NVRTC_SUCCESS
    finally:
        nvrtc.nvrtcDestroyProgram(prog)

    with torch.cuda.device(device_index):
        torch.cuda.current_stream().synchronize()
        err, module = cu.cuModuleLoadData(cubin)
        assert err == cu.CUresult.CUDA_SUCCESS, f"cuModuleLoadData: {err}"
        err, fn = cu.cuModuleGetFunction(module, b"lamport_rs_add_norm")
        assert err == cu.CUresult.CUDA_SUCCESS, f"cuModuleGetFunction: {err}"
    return cu, module, fn


# ---------------------------------------------------------------------------
# Per-TP4-group Symmetric Memory State & Public Entrypoints
# ---------------------------------------------------------------------------
class LamportRSState:
    """Manages 3-stage 4-rank symmetric-memory RS ring buffer + epochs for oproj_push & LamportRsNorm."""

    def __init__(self, group: dist.ProcessGroup, rank: int, device: torch.device) -> None:
        self.group = group
        self.rank = rank
        self.world_size = 4
        self.device = device
        self.device_index = device.index
        # 3 stages * 4 sender slots * MAX_M_Q rows * 6144 BF16 = 3 * 4 * 64 * 6144 * 2 B = 9.4 MB
        self.stage_elems = 4 * MAX_M_Q * _ROW
        self.stage_packs = self.stage_elems // _PACK_ELEMS
        total_elems = 3 * self.stage_elems
        self.buf = symm_mem.empty((total_elems,), dtype=torch.bfloat16, device=device)
        # Initialize all 3 stages to sentinel 32-bit word 0x80000000
        self.buf.view(torch.int32).fill_(-2147483648)
        self.hdl = symm_mem.rendezvous(self.buf, group=group)
        self.peer_tensors = [
            self.hdl.get_buffer(r, self.buf.shape, self.buf.dtype) for r in range(4)
        ]
        self.peers = torch.tensor(
            [t.data_ptr() for t in self.peer_tensors], dtype=torch.int64, device=device
        )
        # epochs: [0]=stage (0), [1]=arrived (0), [2..4]=dirty_size per stage (0)
        self.epochs = torch.zeros((5,), dtype=torch.int32, device=device)
        self.epochs_ptr = self.epochs.data_ptr()
        # Pre-allocated dummy layout buffer for OprojPushTgvKernel (never written, zero alloc in capture!)
        self._dummy_out_buf = torch.empty((MAX_M_Q * 4, _ROW), dtype=torch.bfloat16, device=device)
        # Compile NVRTC kernel eagerly outside capture
        _rs_norm_kernel(self.device_index)
        dist.barrier(group=group)

    def _dummy_out(self, m: int) -> torch.Tensor:
        return self._dummy_out_buf[:m]

    def run_oproj_push(
        self,
        x: torch.Tensor,
        w_t: torch.Tensor,
        tactic: Optional[int] = None,
        pdl: bool = True,
    ) -> torch.Tensor:
        """Compute x[M, K] @ w_t[K, 6144] and push directly into owner peers' Lamport RS stage.
        Returns a tiny 1-element sentinel handle (or dummy view with shape (M, 6144)) signaling pushed=True."""
        m, k = x.shape
        n = w_t.shape[1]
        assert n == _ROW and x.dtype == w_t.dtype == torch.bfloat16 and x.is_contiguous()
        rows_per_rank = (m + 3) // 4
        assert rows_per_rank <= MAX_M_Q
        tid = pick_oproj_push_tactic(m) if tactic is None else int(tactic)
        dummy_out = self._dummy_out(m)
        a_, b_, c_, _, leading = sgl_tgv._to_cute_swap(x, w_t, dummy_out, None)
        compiled = _compile_oproj_push(self.device_index, tid, bool(pdl), leading)
        compiled(
            a_, b_, c_,
            from_dlpack(self.peers, assumed_align=16),
            cutlass.Int64(self.epochs_ptr),
            cutlass.Int32(self.rank),
            cutlass.Int32(self.stage_packs),
            cutlass.Int32(rows_per_rank),
            cutlass.Int32(m),
            _cuda.CUstream(torch.cuda.current_stream(self.device).cuda_stream),
        )
        return dummy_out

    def run_rs_add_norm(
        self,
        inp: torch.Tensor,
        residual: torch.Tensor,
        gamma: torch.Tensor,
        eps: float,
        *,
        pushed: bool = False,
        out: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        in_rows = inp.shape[0]
        rows = (in_rows + 3) // 4
        if out is None:
            out = torch.empty((rows, _ROW), dtype=torch.bfloat16, device=self.device)
        cu, _, fn = _rs_norm_kernel(self.device_index)
        n_clusters = max(rows, (rows * _ROW_PACKS * 4 + 3 * _THREADS - 1) // (3 * _THREADS))
        grid = 3 * n_clusters
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = _THREADS, 1, 1
        cfg.sharedMemBytes = 0
        cfg.hStream = cu.CUstream(torch.cuda.current_stream(self.device).cuda_stream)
        attr = cu.CUlaunchAttribute()
        attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        attr.value.programmaticStreamSerializationAllowed = 1
        cl = cu.CUlaunchAttribute()
        cl.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        cl.value.clusterDim.x, cl.value.clusterDim.y, cl.value.clusterDim.z = 3, 1, 1
        cfg.attrs = [attr, cl]
        cfg.numAttrs = 2
        args = (
            (
                self.peers.data_ptr(),
                inp.data_ptr(),
                out.data_ptr(),
                residual.data_ptr(),
                gamma.data_ptr(),
                self.epochs_ptr,
                self.rank,
                rows,
                in_rows,
                self.stage_packs,
                float(eps),
                int(pushed),
            ),
            (
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_float,
                ctypes.c_int,
            ),
        )
        (err,) = cu.cuLaunchKernelEx(cfg, fn, args, 0)
        if err != cu.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuLaunchKernelEx(lamport_rs_add_norm): {err}")
        return out, residual


# Module-level state registry & pushed-tensor marker for SGLang integration
_RS_STATES: Dict[str, Optional[LamportRSState]] = {}
_PUSHED_MARKER_PTR: Optional[int] = None


def get_lamport_rs_state(device: torch.device) -> Optional[LamportRSState]:
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    if parallel.attn_tp_size != 4:
        return None
    gc = parallel.attn_tp_group
    if gc.world_size != 4:
        return None
    key = gc.unique_name
    if key in _RS_STATES:
        return _RS_STATES[key]
    if torch.cuda.is_current_stream_capturing():
        return None
    try:
        st = LamportRSState(gc.device_group, gc.rank_in_group, device)
        _RS_STATES[key] = st
        return st
    except Exception as exc:
        logger.warning("LamportRSState init failed: %s", exc)
        _RS_STATES[key] = None
        return None


def warm_lamport_rs_state(device: torch.device) -> bool:
    st = get_lamport_rs_state(device)
    if st is None:
        return False
    # Precompile t18 (M<=16), t21 (M<=32), t23 (M<=64), and t24 (65<=M<=128) outside CUDA graph capture
    for tid in (18, 21, 23, 24):
        _compile_oproj_push(st.device_index, tid, True, (2, 1, 1))
    return True
