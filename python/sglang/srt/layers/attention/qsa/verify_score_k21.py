"""Target-verify / draft-extend QSA indexer scorer for the fp8 index cache (CuTe DSL, tcgen05).

Opt-in (``SGLANG_QSA_K21_VSCORE=1``, with ``--qsa-indexer-dtype fp8_e4m3`` and ``SGLANG_QSA_K10_FP8_FAST=1``):
replaces mqa.py's TileLang grouped4 pipe kernel on the fp8 cache. Same inputs and output: e4m3 q
[rows, 8, 128] (heads 4-7 are padding), the paged e4m3 key cache [pages, 16, 1, 128], each request's
4 verify rows consecutive with one page-table row (the group's last row's) and non-decreasing
lengths, and fp32 logits [rows, max_model_len] written at every position below a row's length for
rows longer than min_scored_len (other cells untouched, as with min_scored_len > 0 there).

Per request group and 128-key tile: TMA brings the tile's eight 16-key pages (2 KiB each) into a
128-byte-swizzled ring, one tcgen05 kind::f8f6f4 MMA (M = 128 keys, N = 16 = 4 rows x 4 heads,
K = 128) accumulates the head dots in fp32 in TMEM, and four epilogue warps apply the TileLang
kernel's epilogue (ReLU per head, the head sum, the scale) and store each row's 128 logits.
Grid (requests, ctas): CTA c of a request takes a contiguous range of its tiles.

Numerics: the e4m3 products are exact in fp32, the epilogue is the TileLang kernel's op for op;
the tensor core's fp32 accumulation order over the 128 products differs from mma.sync's (Q2).
"""

from __future__ import annotations

import logging
import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import cute, pipeline, utils
from cutlass._mlir.dialects import llvm as _llvm
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cutlass_dsl import dsl_user_op

ENABLED = os.environ.get("SGLANG_QSA_K21_VSCORE", "0").strip() == "1"
# CTAs per request (0: by batch, see _ctas_for); K stages of the 16 KiB key ring.
CTAS = int(os.environ.get("SGLANG_QSA_K21_VSCORE_CTAS", "0") or 0)
K_STAGES = int(os.environ.get("SGLANG_QSA_K21_VSCORE_STAGES", "4") or 4)
# Epilogue: 0 = ((0 + h0) + h1) + ((0 + h2) + h3) then div.rn by scale; 1 = the same sum then
# div.full (approximate); 2 = the same sum then mul.rn by 1/scale; 3 = (((0 + h0) + h1) + h2) + h3, div.rn.
# 1 and 2 match the TileLang kernel bit for bit on VR200 (K21 vs1); 1 is TileLang's fast-math division.
EPI = int(os.environ.get("SGLANG_QSA_K21_VSCORE_EPI", "1") or 1)
# Tiles per CTA (> 0: fixed quota, CTAs per request = ceil(max tiles / quota), idle CTAs exit at once).
QUOTA = int(os.environ.get("SGLANG_QSA_K21_VSCORE_QUOTA", "0") or 0)
# > 0: the persistent kernel (VerifyScoreK21P) with this many CTAs per SM.
PERSIST = int(os.environ.get("SGLANG_QSA_K21_VSCORE_PERSIST", "0") or 0)
# L57 (SGLANG_Q38_QSA_K21_PDL=1): the persistent kernel launches with PDL; its context_lens prefix scan, barrier init and
# TMEM alloc overlap the prologue, and its trigger lets the top-k launch early. q, keys and logits only after the wait.
K21_PDL = os.environ.get("SGLANG_Q38_QSA_K21_PDL", "0") == "1"
logging.getLogger(__name__).info("L57_K21_PDL switch=%d (SGLANG_Q38_QSA_K21_PDL)", int(K21_PDL))

_M = 128  # keys per tile (MMA M)
_ROWS = 4  # verify rows per request
_HEADS = 4
_N = _ROWS * _HEADS  # MMA N
_D = 128  # head dim (bytes in e4m3)
_PAGE = 16  # keys per cache page
_PAGES_PER_TILE = _M // _PAGE
_TMA_WARP = 4
_MMA_WARP = 5
_THREADS = 6 * 32
_ACC_STAGES = 4
_STAGE_BYTES = _M * _D


@dsl_user_op
def _relu(value: cutlass.Float32, *, loc=None, ip=None):
    return cutlass.Float32(
        _llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [value.ir_value(loc=loc, ip=ip)],
            "max.f32 $0, $1, 0f00000000;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _head_sum(h0, h1, h2, h3, scale, inv_scale, mode: int, *, loc=None, ip=None):
    if mode == 3:
        body = ("add.f32 p, 0f00000000, $1; add.f32 p, p, $2; add.f32 p, p, $3; add.f32 x, p, $4; "
                "div.rn.f32 $0, x, $5;")
    else:
        tail = {0: "div.rn.f32 $0, x, $5;", 1: "div.full.f32 $0, x, $5;", 2: "mul.rn.f32 $0, x, $6;"}[mode]
        body = ("add.f32 p, 0f00000000, $1; add.f32 p, p, $2; add.f32 r, 0f00000000, $3; add.f32 r, r, $4; "
                "add.f32 x, p, r; " + tail)
    return cutlass.Float32(
        _llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [v.ir_value(loc=loc, ip=ip) for v in (h0, h1, h2, h3, scale, inv_scale)],
            "{ .reg .f32 p, r, x; " + body + " }",
            "=f,f,f,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _cp_async_16(destination, source, *, loc=None, ip=None):
    _llvm.inline_asm(
        None,
        [destination.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip), source.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
        "{ .reg .u32 a; cvt.u32.u64 a, $0; cp.async.cg.shared.global [a], [$1], 16; }",
        "l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class VerifyScoreK21:
    def __init__(self, k_stages: int, epi: int):
        assert k_stages >= 2
        self.k_stages = k_stages
        self.epi = epi

    @cute.jit
    def __call__(
        self,
        query: cute.Tensor,  # uint8 [rows, 8 * 128]
        keys: cute.Tensor,  # uint8 [pages * 16, 128]
        page_table: cute.Tensor,  # int32 [rows, max_pages]
        context_lens: cute.Tensor,  # int32 [rows]
        logits: cute.Tensor,  # fp32 [rows, max_model_len]
        scale: cutlass.Float32,
        inv_scale: cutlass.Float32,
        min_scored: cutlass.Int32,
        ctas: cutlass.Int32,
        quota: cutlass.Int32,
        requests: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        e4 = cutlass.Float8E4M3FN
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            e4, e4, OperandMajorMode.K, OperandMajorMode.K, cutlass.Float32, tcgen05.CtaGroup.ONE, (_M, _N),
            tcgen05.OperandSource.SMEM,
        )
        smem_layout_k = sm100_utils.make_smem_layout_a(tiled_mma, (_M, _N, _D), e4, self.k_stages)
        smem_layout_q = sm100_utils.make_smem_layout_b(tiled_mma, (_M, _N, _D), e4, 1)
        k_source = cute.make_tensor(
            cute.recast_ptr(keys.iterator, dtype=e4), cute.make_layout((keys.shape[0], _D), stride=(_D, 1))
        )
        page_layout = cute.tile_to_shape(
            tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, e4), (_PAGE, _D), order=(1, 0)
        )
        k_tma_atom, k_tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), k_source, page_layout, (_PAGE, _D)
        )
        self._kernel(
            tiled_mma, smem_layout_k, smem_layout_q, k_tma_atom, k_tma_tensor, page_layout, query, page_table,
            context_lens, logits, scale, inv_scale, min_scored, ctas, quota,
        ).launch(grid=(requests, ctas, 1), block=(_THREADS, 1, 1), stream=stream, min_blocks_per_mp=1)

    @cute.kernel
    def _kernel(
        self,
        tiled_mma: cute.TiledMma,
        smem_layout_k: cute.ComposedLayout,
        smem_layout_q: cute.ComposedLayout,
        k_tma_atom: cute.CopyAtom,
        k_tma_tensor: cute.Tensor,
        page_layout: cute.ComposedLayout,
        query: cute.Tensor,
        page_table: cute.Tensor,
        context_lens: cute.Tensor,
        logits: cute.Tensor,
        scale: cutlass.Float32,
        inv_scale: cutlass.Float32,
        min_scored: cutlass.Int32,
        ctas: cutlass.Int32,
        quota: cutlass.Int32,
    ):
        e4 = cutlass.Float8E4M3FN
        request, cta, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(tidx // 32)

        smem = utils.SmemAllocator()
        tmem_ptr_smem = smem.allocate_array(cutlass.Int32)
        k_pipeline_ptr = smem.allocate_array(cutlass.Int64, self.k_stages * 2)
        acc_pipeline_ptr = smem.allocate_array(cutlass.Int64, _ACC_STAGES * 2)
        sK = smem.allocate_tensor(e4, smem_layout_k.outer, 1024, smem_layout_k.inner)
        sQ = smem.allocate_tensor(e4, smem_layout_q.outer, 1024, smem_layout_q.inner)

        rows = context_lens.shape[0]
        row_base = request * _ROWS
        table_row = cutlass.min(row_base + _ROWS - 1, rows - 1)
        group_len = context_lens[table_row]
        n_tiles = (group_len + _M - 1) // _M
        per = (n_tiles + ctas - 1) // ctas
        if quota > 0:
            per = quota
        t0 = cta * per
        t1 = cutlass.min(t0 + per, n_tiles)
        n_mine = t1 - t0
        if group_len <= min_scored:
            n_mine = cutlass.Int32(0)
        if n_mine > 0:
            k_producer, k_consumer = pipeline.PipelineTmaUmma.create(
                num_stages=self.k_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                tx_count=_STAGE_BYTES,
                barrier_storage=k_pipeline_ptr,
                defer_sync=True,
            ).make_participants()
            acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
                num_stages=_ACC_STAGES,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
                barrier_storage=acc_pipeline_ptr,
                defer_sync=True,
            ).make_participants()
            cute.arch.mbarrier_init_fence()
            if warp_idx == _MMA_WARP:
                cute.arch.alloc_tmem(_N * _ACC_STAGES * 2, tmem_ptr_smem)
            if warp_idx == _TMA_WARP:
                # Q: 16 rows (row, head) of 128 e4m3 bytes, K-major with the 128-byte swizzle.
                lane = cute.arch.lane_idx()
                q_base = cute.recast_ptr(sQ.iterator, dtype=e4).toint()
                for it in cutlass.range_constexpr(_N * _D // 16 // 32):
                    vec = lane + it * 32
                    qh = vec // (_D // 16)
                    col = (vec - qh * (_D // 16)) * 16
                    qr = qh // _HEADS
                    head = qh - qr * _HEADS
                    source = query.iterator + cutlass.Int64(row_base + qr) * query.layout.stride[0] + head * _D + col
                    logical = q_base + qh * _D + col
                    dest = cute.make_ptr(e4, logical ^ ((logical >> 3) & 0x70), cute.AddressSpace.smem, assumed_align=16)
                    _cp_async_16(dest, source)
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(0)
                cute.arch.fence_view_async_shared()
            cute.arch.sync_threads()

            thr_mma = tiled_mma.get_slice(0)
            k_fragment = thr_mma.make_fragment_A(sK)
            q_desc = thr_mma.make_fragment_B(sQ)
            acc_shape = tiled_mma.partition_shape_C((_M, _N, _ACC_STAGES))
            acc_fragment = thr_mma.make_fragment_C(acc_shape)
            tmem_ptr = cute.arch.retrieve_tmem_ptr(cutlass.Int32, 16, tmem_ptr_smem)
            tAcc = cute.make_tensor(cute.recast_ptr(tmem_ptr, dtype=cutlass.Float32), acc_fragment.layout)

            if warp_idx == _TMA_WARP:
                # Page ids lane-parallel, one group of four tiles (32 pages) ahead of the TMA issue.
                lane = cute.arch.lane_idx()
                k_base = cute.recast_ptr(sK.iterator, dtype=e4).toint()
                last_page = (cutlass.max(group_len, 1) - 1) // _PAGE
                first_page = t0 * _PAGES_PER_TILE
                pg_cur = page_table[table_row, cutlass.min(first_page + lane, last_page)]
                n_groups = (n_mine + 3) // 4
                for g in cutlass.range(n_groups):
                    pg_next = page_table[table_row, cutlass.min(first_page + (g + 1) * 32 + lane, last_page)]
                    for j in cutlass.range_constexpr(4):
                        if g * 4 + j < n_mine:
                            handle = k_producer.acquire_and_advance()
                            for p in cutlass.range_constexpr(_PAGES_PER_TILE):
                                page = cute.arch.shuffle_sync(pg_cur, j * _PAGES_PER_TILE + p)
                                dest = cute.make_tensor(
                                    cute.make_ptr(e4, k_base + handle.index * _STAGE_BYTES + p * (_PAGE * _D),
                                                  cute.AddressSpace.smem, assumed_align=128),
                                    page_layout,
                                )
                                src = cute.local_tile(k_tma_tensor, (_PAGE, _D), (page, 0))
                                tS, tG = cpasync.tma_partition(
                                    k_tma_atom, 0, cute.make_layout(1), cute.group_modes(dest, 0, 2),
                                    cute.group_modes(src, 0, 2)
                                )
                                cute.copy(k_tma_atom, tG, tS, tma_bar_ptr=handle.barrier)
                    pg_cur = pg_next
            elif warp_idx == _MMA_WARP:
                for i in cutlass.range(n_mine):
                    k_handle = k_consumer.wait_and_advance()
                    acc_handle = acc_producer.acquire_and_advance()
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for kk in cutlass.range_constexpr(cute.size(k_fragment, mode=[2])):
                        cute.gemm(
                            tiled_mma,
                            tAcc[None, None, None, acc_handle.index],
                            k_fragment[None, None, kk, k_handle.index],
                            q_desc[None, None, kk, 0],
                            tAcc[None, None, None, acc_handle.index],
                        )
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    acc_handle.commit()
                    k_handle.release()
                acc_producer.tail()
            elif warp_idx < 4:
                tmem_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(_N)), cutlass.Float32)
                tmem_copy = tcgen05.make_tmem_copy(tmem_atom, tAcc[None, None, None, 0])
                thread_copy = tmem_copy.get_slice(tidx)
                tSrc = thread_copy.partition_S(tAcc)
                identity = cute.make_identity_tensor((_M, _N))
                tCoord = thread_copy.partition_D(thr_mma.partition_C(identity))
                regs = cute.make_rmem_tensor(tCoord.shape, cutlass.Float32)
                key_row = tCoord[0][0]
                lens = cute.make_rmem_tensor((_ROWS,), cutlass.Int32)
                for qr in cutlass.range_constexpr(_ROWS):
                    ln = context_lens[row_base + qr]
                    if ln <= min_scored:
                        ln = cutlass.Int32(0)
                    lens[qr] = ln
                for i in cutlass.range(n_mine):
                    acc_handle = acc_consumer.wait_and_advance()
                    cute.copy(tmem_copy, tSrc[None, None, None, None, acc_handle.index], regs)
                    cute.arch.fence_view_async_tmem_load()
                    pos = (t0 + i) * _M + key_row
                    for qr in cutlass.range_constexpr(_ROWS):
                        b = cutlass.const_expr(qr * _HEADS)
                        value = _head_sum(
                            _relu(regs[b]), _relu(regs[b + 1]), _relu(regs[b + 2]), _relu(regs[b + 3]),
                            scale, inv_scale, self.epi,
                        )
                        if pos < lens[qr]:
                            logits[row_base + qr, pos] = value
                    acc_handle.release()
            cute.arch.sync_threads()
            if warp_idx == _MMA_WARP:
                cute.arch.relinquish_tmem_alloc_permit()
                cute.arch.dealloc_tmem(tmem_ptr, _N * _ACC_STAGES * 2)


_NQ = 32  # persistent kernel: a request's q rows with all 8 (4 padded) heads, one contiguous 4 KiB TMA box
_MAX_REQ = 512


class VerifyScoreK21P:
    """Persistent variant: a 1-D grid of CTAs splits the flat (request, 128-key tile) space into equal
    contiguous ranges; each ring stage carries its tile's keys and its request's q (TMA, L2-resident),
    so a range may cross requests without draining the pipeline. MMA N = 32 (the zero heads 4-7 too)."""

    def __init__(self, k_stages: int, epi: int, pdl: bool = False):
        assert k_stages >= 2
        self.k_stages = k_stages
        self.epi = epi
        self.pdl = bool(pdl)

    @cute.jit
    def __call__(
        self,
        query: cute.Tensor,  # uint8 [rows * 8, 128]
        keys: cute.Tensor,  # uint8 [pages * 16, 128]
        page_table: cute.Tensor,
        context_lens: cute.Tensor,
        logits: cute.Tensor,
        scale: cutlass.Float32,
        inv_scale: cutlass.Float32,
        min_scored: cutlass.Int32,
        grid: cutlass.Int32,
        requests: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        e4 = cutlass.Float8E4M3FN
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            e4, e4, OperandMajorMode.K, OperandMajorMode.K, cutlass.Float32, tcgen05.CtaGroup.ONE, (_M, _NQ),
            tcgen05.OperandSource.SMEM,
        )
        smem_layout_k = sm100_utils.make_smem_layout_a(tiled_mma, (_M, _NQ, _D), e4, self.k_stages)
        smem_layout_q = sm100_utils.make_smem_layout_b(tiled_mma, (_M, _NQ, _D), e4, self.k_stages)
        k_source = cute.make_tensor(
            cute.recast_ptr(keys.iterator, dtype=e4), cute.make_layout((keys.shape[0], _D), stride=(_D, 1))
        )
        q_source = cute.make_tensor(
            cute.recast_ptr(query.iterator, dtype=e4), cute.make_layout((query.shape[0], _D), stride=(_D, 1))
        )
        atom = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, e4)
        page_layout = cute.tile_to_shape(atom, (_PAGE, _D), order=(1, 0))
        qbox_layout = cute.tile_to_shape(atom, (_NQ, _D), order=(1, 0))
        k_tma_atom, k_tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), k_source, page_layout, (_PAGE, _D)
        )
        q_tma_atom, q_tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), q_source, qbox_layout, (_NQ, _D)
        )
        self._kernel(
            tiled_mma, smem_layout_k, smem_layout_q, k_tma_atom, k_tma_tensor, page_layout, q_tma_atom, q_tma_tensor,
            qbox_layout, page_table, context_lens, logits, scale, inv_scale, min_scored, requests,
        ).launch(grid=(grid, 1, 1), block=(_THREADS, 1, 1), stream=stream, min_blocks_per_mp=1,
                 **({"use_pdl": True} if self.pdl else {}))

    @cute.jit
    def _find(self, prefix: cute.Tensor, x: cutlass.Int32, requests: cutlass.Int32):
        lo = cutlass.Int32(0)
        hi = requests
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if prefix[mid] <= x:
                lo = mid
            else:
                hi = mid
        return lo

    @cute.kernel
    def _kernel(
        self,
        tiled_mma: cute.TiledMma,
        smem_layout_k: cute.ComposedLayout,
        smem_layout_q: cute.ComposedLayout,
        k_tma_atom: cute.CopyAtom,
        k_tma_tensor: cute.Tensor,
        page_layout: cute.ComposedLayout,
        q_tma_atom: cute.CopyAtom,
        q_tma_tensor: cute.Tensor,
        qbox_layout: cute.ComposedLayout,
        page_table: cute.Tensor,
        context_lens: cute.Tensor,
        logits: cute.Tensor,
        scale: cutlass.Float32,
        inv_scale: cutlass.Float32,
        min_scored: cutlass.Int32,
        requests: cutlass.Int32,
    ):
        e4 = cutlass.Float8E4M3FN
        cta, _, _ = cute.arch.block_idx()
        ncta = cute.arch.grid_dim()[0]
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(tidx // 32)
        lane = cute.arch.lane_idx()

        smem = utils.SmemAllocator()
        tmem_ptr_smem = smem.allocate_array(cutlass.Int32)
        k_pipeline_ptr = smem.allocate_array(cutlass.Int64, self.k_stages * 2)
        acc_pipeline_ptr = smem.allocate_array(cutlass.Int64, _ACC_STAGES * 2)
        prefix = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_REQ + 1,)), 16)
        lastp = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_REQ,)), 16)
        sK = smem.allocate_tensor(e4, smem_layout_k.outer, 1024, smem_layout_k.inner)
        sQ = smem.allocate_tensor(e4, smem_layout_q.outer, 1024, smem_layout_q.inner)

        rows = context_lens.shape[0]
        # Tiles per request (0 when its group is not scored) into prefix[r + 1], the last page into lastp.
        r = tidx
        while r < requests:
            ln = context_lens[cutlass.min(r * _ROWS + _ROWS - 1, rows - 1)]
            nt = (ln + _M - 1) // _M
            if ln <= min_scored:
                nt = cutlass.Int32(0)
            prefix[r + 1] = nt
            lastp[r] = (cutlass.max(ln, 1) - 1) // _PAGE
            r += _THREADS
        cute.arch.sync_threads()
        if warp_idx == 0:
            per_lane = (requests + 31) // 32
            base = lane * per_lane
            run = cutlass.Int32(0)
            for j in cutlass.range(per_lane):
                if base + j < requests:
                    run += prefix[base + j + 1]
            incl = run
            for off in cutlass.range_constexpr(5):
                other = cute.arch.shuffle_sync_up(incl, 1 << off, mask=0xFFFFFFFF, mask_and_clamp=0)
                if lane >= (1 << off):
                    incl += other
            acc = incl - run
            if lane == 0:
                prefix[0] = cutlass.Int32(0)
            for j in cutlass.range(per_lane):
                if base + j < requests:
                    acc += prefix[base + j + 1]
                    prefix[base + j + 1] = acc
        cute.arch.sync_threads()
        total = prefix[requests]
        per = (total + ncta - 1) // ncta
        i0 = cta * per
        i1 = cutlass.min(i0 + per, total)
        n_mine = cutlass.max(i1 - i0, 0)

        if n_mine > 0:
            k_producer, k_consumer = pipeline.PipelineTmaUmma.create(
                num_stages=self.k_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                tx_count=_STAGE_BYTES + _NQ * _D,
                barrier_storage=k_pipeline_ptr,
                defer_sync=True,
            ).make_participants()
            acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
                num_stages=_ACC_STAGES,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
                barrier_storage=acc_pipeline_ptr,
                defer_sync=True,
            ).make_participants()
            cute.arch.mbarrier_init_fence()
            if warp_idx == _MMA_WARP:
                cute.arch.alloc_tmem(_NQ * _ACC_STAGES, tmem_ptr_smem)
            cute.arch.sync_threads()
            if cutlass.const_expr(self.pdl):
                # Above: context_lens only (per-step metadata). q, the index keys (prologue) and logits: below.
                cute.arch.griddepcontrol_wait()
                cute.arch.griddepcontrol_launch_dependents()

            thr_mma = tiled_mma.get_slice(0)
            k_fragment = thr_mma.make_fragment_A(sK)
            q_fragment = thr_mma.make_fragment_B(sQ)
            acc_shape = tiled_mma.partition_shape_C((_M, _NQ, _ACC_STAGES))
            acc_fragment = thr_mma.make_fragment_C(acc_shape)
            tmem_ptr = cute.arch.retrieve_tmem_ptr(cutlass.Int32, 16, tmem_ptr_smem)
            tAcc = cute.make_tensor(cute.recast_ptr(tmem_ptr, dtype=cutlass.Float32), acc_fragment.layout)

            if warp_idx == _TMA_WARP:
                k_base = cute.recast_ptr(sK.iterator, dtype=e4).toint()
                q_base = cute.recast_ptr(sQ.iterator, dtype=e4).toint()
                # lane l: page l % 8 of tile i0 + 4 g + l // 8, one group of four tiles ahead
                x = cutlass.min(i0 + lane // _PAGES_PER_TILE, total - 1)
                rq = self._find(prefix, x, requests)
                tr = cutlass.min(rq * _ROWS + _ROWS - 1, rows - 1)
                pg_cur = page_table[tr, cutlass.min((x - prefix[rq]) * _PAGES_PER_TILE + lane % _PAGES_PER_TILE, lastp[rq])]
                rq_cur = rq
                n_groups = (n_mine + 3) // 4
                for g in cutlass.range(n_groups):
                    xn = cutlass.min(i0 + (g + 1) * 4 + lane // _PAGES_PER_TILE, total - 1)
                    rqn = self._find(prefix, xn, requests)
                    trn = cutlass.min(rqn * _ROWS + _ROWS - 1, rows - 1)
                    pg_next = page_table[trn, cutlass.min((xn - prefix[rqn]) * _PAGES_PER_TILE + lane % _PAGES_PER_TILE, lastp[rqn])]
                    for j in cutlass.range_constexpr(4):
                        if g * 4 + j < n_mine:
                            handle = k_producer.acquire_and_advance()
                            req = cute.arch.shuffle_sync(rq_cur, j * _PAGES_PER_TILE)
                            qdest = cute.make_tensor(
                                cute.make_ptr(e4, q_base + handle.index * (_NQ * _D), cute.AddressSpace.smem,
                                              assumed_align=1024),
                                qbox_layout,
                            )
                            qsrc = cute.local_tile(q_tma_tensor, (_NQ, _D), (req, 0))
                            tqS, tqG = cpasync.tma_partition(
                                q_tma_atom, 0, cute.make_layout(1), cute.group_modes(qdest, 0, 2),
                                cute.group_modes(qsrc, 0, 2)
                            )
                            cute.copy(q_tma_atom, tqG, tqS, tma_bar_ptr=handle.barrier)
                            for p in cutlass.range_constexpr(_PAGES_PER_TILE):
                                page = cute.arch.shuffle_sync(pg_cur, j * _PAGES_PER_TILE + p)
                                dest = cute.make_tensor(
                                    cute.make_ptr(e4, k_base + handle.index * _STAGE_BYTES + p * (_PAGE * _D),
                                                  cute.AddressSpace.smem, assumed_align=128),
                                    page_layout,
                                )
                                src = cute.local_tile(k_tma_tensor, (_PAGE, _D), (page, 0))
                                tS, tG = cpasync.tma_partition(
                                    k_tma_atom, 0, cute.make_layout(1), cute.group_modes(dest, 0, 2),
                                    cute.group_modes(src, 0, 2)
                                )
                                cute.copy(k_tma_atom, tG, tS, tma_bar_ptr=handle.barrier)
                    pg_cur = pg_next
                    rq_cur = rqn
            elif warp_idx == _MMA_WARP:
                for i in cutlass.range(n_mine):
                    k_handle = k_consumer.wait_and_advance()
                    acc_handle = acc_producer.acquire_and_advance()
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for kk in cutlass.range_constexpr(cute.size(k_fragment, mode=[2])):
                        cute.gemm(
                            tiled_mma,
                            tAcc[None, None, None, acc_handle.index],
                            k_fragment[None, None, kk, k_handle.index],
                            q_fragment[None, None, kk, k_handle.index],
                            tAcc[None, None, None, acc_handle.index],
                        )
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    acc_handle.commit()
                    k_handle.release()
                acc_producer.tail()
            elif warp_idx < 4:
                tmem_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(_NQ)), cutlass.Float32)
                tmem_copy = tcgen05.make_tmem_copy(tmem_atom, tAcc[None, None, None, 0])
                thread_copy = tmem_copy.get_slice(tidx)
                tSrc = thread_copy.partition_S(tAcc)
                identity = cute.make_identity_tensor((_M, _NQ))
                tCoord = thread_copy.partition_D(thr_mma.partition_C(identity))
                regs = cute.make_rmem_tensor(tCoord.shape, cutlass.Float32)
                key_row = tCoord[0][0]
                lens = cute.make_rmem_tensor((_ROWS,), cutlass.Int32)
                cur = self._find(prefix, i0, requests)
                nxt = prefix[cur + 1]
                for qr in cutlass.range_constexpr(_ROWS):
                    ln = context_lens[cur * _ROWS + qr]
                    if ln <= min_scored:
                        ln = cutlass.Int32(0)
                    lens[qr] = ln
                for i in cutlass.range(n_mine):
                    x = i0 + i
                    if x >= nxt:
                        cur = self._find(prefix, x, requests)
                        nxt = prefix[cur + 1]
                        for qr in cutlass.range_constexpr(_ROWS):
                            ln = context_lens[cur * _ROWS + qr]
                            if ln <= min_scored:
                                ln = cutlass.Int32(0)
                            lens[qr] = ln
                    acc_handle = acc_consumer.wait_and_advance()
                    cute.copy(tmem_copy, tSrc[None, None, None, None, acc_handle.index], regs)
                    cute.arch.fence_view_async_tmem_load()
                    pos = (x - prefix[cur]) * _M + key_row
                    for qr in cutlass.range_constexpr(_ROWS):
                        b = cutlass.const_expr(qr * 8)
                        value = _head_sum(
                            _relu(regs[b]), _relu(regs[b + 1]), _relu(regs[b + 2]), _relu(regs[b + 3]),
                            scale, inv_scale, self.epi,
                        )
                        if pos < lens[qr]:
                            logits[cur * _ROWS + qr, pos] = value
                    acc_handle.release()
            cute.arch.sync_threads()
            if warp_idx == _MMA_WARP:
                cute.arch.relinquish_tmem_alloc_permit()
                cute.arch.dealloc_tmem(tmem_ptr, _NQ * _ACC_STAGES)


_COMPILED: dict = {}
_PDL_LOGGED: set = set()


def _log_pdl_once(rows: int) -> None:
    mode = "capture" if torch.cuda.is_current_stream_capturing() else "eager"
    if (mode, rows) in _PDL_LOGGED:
        return
    _PDL_LOGGED.add((mode, rows))
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    logging.getLogger(__name__).info("L57_K21_PDL engaged mode=%s rows=%d rank=%d", mode, rows, rank)


def _meta(tensor: torch.Tensor, leading_dim: int):
    from cutlass.cute.runtime import from_dlpack

    return from_dlpack(tensor, assumed_align=16).mark_layout_dynamic(leading_dim=leading_dim)


def _ctas_for(requests: int, tiles_hint: int = 200) -> int:
    if CTAS > 0:
        return CTAS
    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    want = max(1, (4 * sms) // max(requests, 1))
    c = 1
    while c * 2 <= want and c < 64:
        c *= 2
    return c


def applies(q: torch.Tensor, k_cache: torch.Tensor, rows_per_group: int, page_size: int) -> bool:
    return (
        ENABLED
        and q.dtype == torch.float8_e4m3fn
        and k_cache.dtype == torch.float8_e4m3fn
        and rows_per_group == _ROWS
        and page_size == _PAGE
        and q.dim() == 3
        and tuple(q.shape[1:]) == (8, _D)
        and q.shape[0] % _ROWS == 0
        and k_cache.is_contiguous()
        and torch.cuda.get_device_capability(q.device)[0] == 10
    )


def score(q, k_cache, page_table, context_lens, logits, scale, min_scored_len, ctas=None, k_stages=None, epi=None,
          quota=None, persist=None):
    """Writes logits[row, :length] for rows longer than min_scored_len (fp32 / scale, see module doc)."""
    rows = q.shape[0]
    if rows == 0:
        return logits
    requests = rows // _ROWS
    q8 = q.contiguous().view(torch.uint8).view(rows, -1)
    keys = k_cache.view(torch.uint8).view(-1, _D)
    pt = page_table.to(torch.int32).contiguous()
    cl = context_lens.to(torch.int32).contiguous()
    k_stages = K_STAGES if k_stages is None else k_stages
    epi = EPI if epi is None else epi
    persist = PERSIST if persist is None else persist
    if persist > 0 and requests <= _MAX_REQ:
        qrows = q.contiguous().view(torch.uint8).view(rows * 8, _D)
        grid = persist * torch.cuda.get_device_properties(q.device).multi_processor_count
        # PDL only when no conversion kernel runs between the prologue and this launch (its pre-wait reads).
        pdl = (K21_PDL and q.is_contiguous() and page_table.dtype == torch.int32 and page_table.is_contiguous()
               and context_lens.dtype == torch.int32 and context_lens.is_contiguous())
        key = ("p", q.device.index, k_stages, epi) + (("pdl",) if pdl else ())
        if pdl:
            _log_pdl_once(rows)
        compiled = _COMPILED.get(key)
        if compiled is None:
            compiled = cute.compile(
                VerifyScoreK21P(k_stages, epi, pdl), _meta(qrows, 1), _meta(keys, 1), _meta(pt, 1), _meta(cl, 0),
                _meta(logits, 1), 1.0, 1.0, 0, 1, 1,
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi --opt-level 3",
            )
            _COMPILED[key] = compiled
        compiled(qrows, keys, pt, cl, logits, float(scale), float(1.0 / scale), int(min_scored_len), int(grid),
                 int(requests))
        return logits
    quota = QUOTA if quota is None else quota
    if quota > 0:  # fixed tiles per CTA: enough CTAs per request for the longest possible row
        ctas = -(-(-(-logits.shape[1] // _M)) // quota)
    else:
        ctas = _ctas_for(requests) if ctas is None else ctas
    key = (q.device.index, k_stages, epi)
    compiled = _COMPILED.get(key)
    if compiled is None:
        op = VerifyScoreK21(k_stages, epi)
        compiled = cute.compile(
            op, _meta(q8, 1), _meta(keys, 1), _meta(pt, 1), _meta(cl, 0), _meta(logits, 1),
            1.0, 1.0, 0, 1, 0, 1,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi --opt-level 3",
        )
        _COMPILED[key] = compiled
    compiled(q8, keys, pt, cl, logits, float(scale), float(1.0 / scale), int(min_scored_len), int(ctas), int(quota),
             int(requests))
    return logits
