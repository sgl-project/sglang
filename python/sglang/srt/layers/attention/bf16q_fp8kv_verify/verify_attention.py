# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Modifications copyright NVIDIA CORPORATION (bqv / code vs), 2026
#
# Derived from vLLM (https://github.com/vllm-project/vllm), main @ 5d8fb5b037,
# vllm/models/ergo/nvidia/specialized_decode/global_attention.py (PRs #72980 and #73069),
# licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
# Modified by bqv (code vs, 12-12): separate K and V caches with 64-token pages (two TMA boxes per
# 128-key tile, 4-D tensor maps over [pages, slot, kv head, dim] with any strides), GQA groups of 8
# q heads per KV head with up to 2 KV heads per rank (each (request, KV head) is a work item), FP32
# split partials (was FP16), sm_107 enablement; V2 flat token-balanced split with an in-kernel
# schedule; V5 k_only variant (P E4M3 x V E4M3, kind::f8f6f4, FP32 accumulation), per-row merge
# kernel, zeroed padding Q lanes. Q stays BF16 end to end; no FP8/FP16 copy of Q.
# SGLang release copy: the k_only variant only (the BF16 P x BF16 V variant is dropped).
# xk (code vx, 12-13): EXTEND mode, 16-token query chunks as work items (extend_attention.py).
"""Ergo BF16-Q FP8-KV global verify attention for SGLang (code vs), SM100/103/107 tcgen05.

Requests each verifying q_tokens <= 10 tokens, 8 query heads sharing one KV head
of 128, paged FP8 E4M3 K|V. Query rows (token * 8 + head, <= 80) sit on MMA M / TMEM
lanes, so each softmax thread owns one row: row max and sum stay thread-local.

16 warps, setmaxnreg 224 / 120 / 120 / 48 per warpgroup:
  - warps 0..3:   softmax. Q, S and P live in TMEM (P overwrites its S tile).
  - warps 4..7:   K dequant, FP8 SW128 ring -> BF16 SW128 K-major SMEM.
  - warp 8:       V gate (zeroes keys >= seq_len of a tail tile before PV); 9..11 idle.
  - warps 12..15: 13 TMA K, 14 TMA V, 15 MMA, 12 idle.
SMEM: 4 x 32 KB FP8 ring (K | V) + 2 x 32 KB BF16 K (192 KB).

One CTA per SM. bqv V2 (flat, token-balanced split): the work items' 128-key
tiles are laid end to end and CTA c takes the contiguous range
[c * base + min(c, rem), ...) of that sequence (base = tiles // CTAs, the first
rem = tiles % CTAs CTAs take one more), so every CTA gets the same work at any
batch skew. A range may cross work items: each (CTA, item) piece is a segment,
run back to back through the same pipeline (Q double-buffered in TMEM, O
restarted per segment). The schedule is computed in the kernel prologue from
seq_lens (a 512-thread scan, before the PDL wait), so the request count is
dynamic: one compiled kernel serves B = 2..256 (one more without the scan for a
single work item). Each segment's normalized partial (FP32) and LSE (FP32) go
to workspace slot CTA + item; a PDL-chained merge kernel, one CTA per
(token, head) row and work item, merges the item's segments (from 16 work
items on: one warp per row and item, MERGE_U partials per round).

bqv V5 (k_only semantics): QK is kind::f16 (BF16 Q x BF16-widened K); softmax
stores P as E4M3 in TMEM (the row max maps to 2^P_SHIFT, rescaled lazily past
2^RESCALE_P), and PV is tcgen05.mma kind::f8f6f4 with V read straight from the
TMA ring's FP8 stage (MN-major SW128): no V dequant, so one V gate warp zeroes
keys >= seq_len of a tail tile before PV, and the ring takes 4 stages.
The split weight per work item is its tiles + SEG_OVH; the block table is read
16 tiles per lane-parallel load, one chunk ahead. Rows >= q_rows of the M = 128
MMAs are zero (idle softmax warps zero those Q lanes): less switching power.
K slots >= seq_len are zeroed in dequant and V slots by the V gate, so FP8 NaN
never reaches 0 * NaN. The dequant warps read the TMA-filled FP8 ring with
generic loads, so each stage release is preceded by fence.proxy.async (the next TMA write into
the stage is an async-proxy access).
"""

from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import (
    BFloat16,
    Boolean,
    Float8E4M3FN,
    Float32,
    Int32,
    Int64,
    Uint8,
    Uint32,
    Uint64,
    const_expr,
)
from cutlass._mlir import ir
from cutlass._mlir.dialects import nvvm
from cutlass.cute.nvgpu import CacheEvictionPriority, CopyG2ROp, CopyUniversalOp
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from cutlass.experimental.cuda import (
    TensorMap,
    TensorMapFloatOOBFill,
    TensorMapSwizzle,
    create_tensor_map_tiled,
)

from . import _tcgen05 as tcgen05


def assert_not_capturing(
    what: str,
) -> None:  # vendored from vllm ...cutedsl/common/host.py
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(f"{what} must be compiled before CUDA graph capture")


from .primitives import (
    _ordered,
    dsl_user_op,
    e4m3x4_to_bf16x4,
)


@dsl_user_op
def tma_load_4d(
    dst: Int32,
    tensor_map: Int64,
    c0: Int32,
    c1: Int32,
    c2: Int32,
    c3: Int32,
    bar: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    """The box of a 4-D `tensor_map` at (c0, c1, c2, c3) (inner coordinate first) into shared `dst`."""
    _ordered(
        "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx"
        "::bytes [$0], [$1, {$2, $3, $4, $5}], [$6];",
        "r,l,r,r,r,r,r",
        (
            Int32(dst),
            Int64(tensor_map),
            Int32(c0),
            Int32(c1),
            Int32(c2),
            Int32(c3),
            Int32(bar),
        ),
        loc,
        ip,
    )


@dsl_user_op
def prefetch_l2(addr: Int64, *, loc=None, ip=None) -> None:
    """prefetch.global.L2 of the 128 B line holding global address `addr` (bqv V5)."""
    _ordered("prefetch.global.L2 [$0];", "l", (Int64(addr),), loc, ip)


def make_f8_idesc(MMA_M: int, MMA_N: int, *, transpose_B: bool = False):
    """tcgen05 instruction descriptor, kind::f8f6f4: E4M3 A and B, FP32 D (bqv V5)."""
    return Uint32(
        (1 << 4)
        | (int(transpose_B) << 16)
        | ((MMA_N >> 3) << 17)
        | ((MMA_M >> 4) << 24)
    )


@dsl_user_op
def mma_ts_f8f6f4(
    d_tmem, a_tmem, b_desc, idesc, enable_input_d, *, loc=None, ip=None
) -> None:
    """tcgen05.mma kind::f8f6f4, A from TMEM, B from SMEM (bqv V5: FP8 P x FP8 V)."""
    with cute.arch.elect_one():
        nvvm.tcgen05_mma(
            nvvm.Tcgen05MMAKind.F8F6F4,
            nvvm.CTAGroupKind.CTA_1,
            tcgen05._make_tmem_llvm_ptr(d_tmem, loc=loc, ip=ip),
            tcgen05._make_tmem_llvm_ptr(a_tmem, loc=loc, ip=ip),
            Uint64(b_desc).ir_value(loc=loc, ip=ip),
            Int32(idesc).ir_value(loc=loc, ip=ip),
            Boolean(enable_input_d).ir_value(loc=loc, ip=ip),
            loc=loc,
            ip=ip,
        )


# --- Constants ----------------------------------------------------------------

HEADS = 8
HEAD_DIM = 128
MAX_QT = 10
# xk (code vx): EXTEND mode runs 16-token query chunks (128 rows = one full M = 128 MMA tile).
MAX_QT_EXTEND = 16
# bqv V2: work items (request, KV head) <= one per thread of the in-kernel schedule scan.
MAX_ITEMS = 512
MAX_REQS = 256
TILE = 128
PAGE = 64  # SGLang KV page (tokens); a 128-key tile is two pages = two TMA boxes
PAGES_PER_TILE = TILE // PAGE
# bqv V5: no BF16 V stages (PV reads the FP8 ring), so the ring takes 4 stages (32 KB each, K | V).
FP8_STAGES = 4
K_STAGES = 2  # 32 KB BF16 each
SOFTMAX_WARPS = 4
DEQUANT_WARPS = 4
IDLE_WARP = 12
TMA_K_WARP = 13
TMA_V_WARP = 14
MMA_WARP = 15
WARPS = 16
THREADS = 32 * WARPS
# setmaxnreg registers per thread for each warpgroup (softmax, K dequant, V
# gate, TMA / MMA): 4 x 32 x (224 + 120 + 120 + 48) = 65,536.
REG_SOFTMAX = 224
REG_DEQUANT = 120
REG_TMA_MMA = 48

# bqv V5 (k_only): P is stored as E4M3 for PV kind::f8f6f4. The running max maps to 2^P_SHIFT
# and is moved once a score exceeds it by more than 2^(RESCALE_P - P_SHIFT), so P <= 2^8.5 =
# 362 < 448 (E4M3 max); P >= 2^-12 of the max keeps E4M3's 3 mantissa bits, subnormals reach 2^-15.
P_SHIFT = 6.0
RESCALE_P = 8.5
BAR_TMEM = 1
BAR_QZ = 2  # idle softmax warps zeroed the padding Q lanes
NEG_BIG = -1e30
NEG_INF = float("-inf")
LOG2E = 1.4426950408889634
SW128_ROW = 128
HALF_BYTES = TILE * SW128_ROW  # 64 BF16 dims of a tile
# One partial row: HEAD_DIM FP32 dims, then the FP32 LSE (padded to 16 B).
# bqv: FP32 partials by user decision 12-12 ("Go, FP32 partials"); vLLM stores FP16.
SLOT_BYTES = 4 * HEAD_DIM + 16
SLOT_F = SLOT_BYTES // 4
LSE_F = HEAD_DIM  # LSE offset in FP32 words
MERGE_WARPS = 16
SEG_OVH = 6  # tiles of split weight per work item (a segment's fixed cost, bqv V5)
TILES_PER_PG = 16  # tiles per lane-parallel page-number load (32 lanes / 2 pages)
MERGE_ROW_WARPS = 8  # merge_rows: one warp per row, 8 rows per CTA
MERGE_U = 8  # merge_rows: partials loaded per round
MERGE_ROWS_MIN_ITEMS = (
    16  # merge_rows from this many work items (below: the per-row CTA merge)
)
# TMEM: Q as BF16 pairs [0, 64), S/P double buffer [64, 320), O [320, 448), and
# (bqv V2) the next segment's Q in [448, 512): Q is double-buffered per segment.
TMEM_Q = 0
TMEM_S = HEAD_DIM // 2
TMEM_O = TMEM_S + 2 * TILE
TMEM_Q1 = TMEM_O + HEAD_DIM
# bqv: SGLang pages hold 64 tokens: tile t is block-table entries 2t and 2t + 1,
# loaded as two 64-row TMA boxes into consecutive ring rows on the stage's
# mbarrier; a box past seq_len is clamped to the request's last valid page (its
# keys are zeroed in dequant). K and V are separate caches with their own 4-D
# tensor maps [dim, slot, kv head, page] (any strides: NHD or HND pools).


# --- Kernel -------------------------------------------------------------------


class ErgoGlobalAttnKernel:
    def __init__(
        self,
        num_ctas: int,
        q_tokens: int,
        ld_red: bool,
        kv_heads: int = 1,
        multi: bool = True,
        merge_rows: bool = False,
        extend: bool = False,
    ):
        # xk (code vx): extend=True serves an EXTEND as 16-token query chunks (rows <= 128); the
        # main kernel then launches without PDL, because its K/V include keys the previous
        # kernels of the same forward wrote.
        self.extend = extend
        self.max_qt = MAX_QT_EXTEND if extend else MAX_QT
        assert num_ctas >= 1 and 1 <= q_tokens <= self.max_qt and kv_heads in (1, 2)
        self.num_ctas = num_ctas
        self.q_tokens = q_tokens
        self.ld_red = ld_red
        self.kvh = kv_heads  # work item = (request, KV head); 8 q heads per KV head
        self.nq = HEADS * kv_heads
        self.q_rows = q_tokens * HEADS
        self.softmax_warps = (self.q_rows + 31) // 32
        # False: exactly one work item (B = 1, one KV head), compiled without the schedule scan.
        self.multi = multi
        self.max_slots = num_ctas + MAX_ITEMS  # slot = CTA + item is unique per segment
        # bqv V5: the idle softmax warps zero Q's padding lanes (rows >= q_rows of MMA M = 128), so S,
        # P and O there are exact zeros instead of stale TMEM: less tensor-core switching power
        # (VR, power-capped back to back: B107 442 -> 392 us).
        self.qzero = self.softmax_warps < SOFTMAX_WARPS
        # V5: merge with one warp per (row, item) when there are many items (few partials each).
        self.merge_rows = merge_rows
        self.fp8_stages = FP8_STAGES

    @cute.jit
    def __call__(
        self,
        q,
        k_cache,
        v_cache,
        block_table,
        seq_lens,
        out,
        workspace,
        num_pages: Int32,
        s_slot16: Int32,
        s_head16: Int32,
        s_page16: Int32,
        scale_log2: Float32,
        v_scale: Float32,
        stream: cuda.CUstream,
    ):
        """k_cache / v_cache: byte views of the FP8 caches; element (page, slot, head, dim) sits at
        page * 16 s_page16 + slot * 16 s_slot16 + head * 16 s_head16 + dim bytes."""
        assert q.shape[1] == self.nq * HEAD_DIM

        def tmap(t):
            return create_tensor_map_tiled(
                t.iterator.toint(),
                Uint8,
                [HEAD_DIM, PAGE, self.kvh, num_pages],
                [s_slot16, s_head16, s_page16],
                [HEAD_DIM, PAGE, 1, 1],
                swizzle=TensorMapSwizzle.s128b,
                oob_fill=TensorMapFloatOOBFill.none,
            )

        k_tmap = tmap(k_cache)
        v_tmap = tmap(v_cache)
        self.main_kernel(
            k_tmap,
            v_tmap,
            q,
            block_table,
            seq_lens,
            workspace,
            scale_log2,
            s_page16,
            s_head16,
        ).launch(
            grid=(self.num_ctas, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            use_pdl=not self.extend,
            min_blocks_per_mp=1,
        )
        if const_expr(self.multi and self.merge_rows):
            self.merge_rows_kernel(seq_lens, out, workspace, v_scale).launch(
                grid=(
                    (self.q_rows + MERGE_ROW_WARPS - 1) // MERGE_ROW_WARPS,
                    seq_lens.shape[0] * self.kvh,
                    1,
                ),
                block=(32 * MERGE_ROW_WARPS, 1, 1),
                stream=stream,
                use_pdl=True,
            )
        else:
            self.merge_kernel(seq_lens, out, workspace, v_scale).launch(
                grid=(
                    self.q_rows,
                    (seq_lens.shape[0] * self.kvh) if self.multi else 1,
                    1,
                ),
                block=(32 * MERGE_WARPS, 1, 1),
                stream=stream,
                use_pdl=True,
            )

    @cute.kernel
    def main_kernel(
        self,
        k_tmap: cutlass.GridConstant[TensorMap],
        v_tmap: cutlass.GridConstant[TensorMap],
        q,
        block_table,
        seq_lens,
        workspace,
        scale_log2: Float32,
        s_page16: Int32,
        s_head16: Int32,
    ):
        thread_idx, _, _ = cute.arch.thread_idx()
        cta_idx, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        alloc = cutlass.memory.SmemAllocator()
        # bqv V2 schedule: per work item its first flat tile and tile count, then this CTA's
        # segments (work items in order) and the warp totals of the scans.
        # (None for a single work item: no schedule.)
        sc_pre = sc_tiles = sc_seg = sc_warp = sc_g0 = None
        if const_expr(self.multi):
            sc_pre = alloc.allocate_tensor(
                Int32, cute.make_layout(MAX_ITEMS), byte_alignment=16
            )
            sc_tiles = alloc.allocate_tensor(
                Int32, cute.make_layout(MAX_ITEMS), byte_alignment=16
            )
            sc_seg = alloc.allocate_tensor(
                Int32, cute.make_layout(MAX_ITEMS), byte_alignment=16
            )
            sc_warp = alloc.allocate_tensor(
                Int32, cute.make_layout(WARPS), byte_alignment=16
            )
            sc_g0 = alloc.allocate_tensor(
                Int32, cute.make_layout(MAX_ITEMS), byte_alignment=16
            )
        total = Int32(0)
        nseg = Int32(1)
        if const_expr(self.multi):
            # Before the PDL wait: seq_lens is stable at launch (see vs_verify_attn).
            items = seq_lens.shape[0] * self.kvh
            sl = Int32(0)
            if thread_idx < items:
                sl = seq_lens[thread_idx // self.kvh]
            tiles = (sl + TILE - 1) // TILE
            # bqv V5: each item also weighs SEG_OVH tiles ahead of its first one (a segment's
            # fixed cost), so a CTA holding many short items gets fewer tiles.
            vt = tiles + cutlass.select_(tiles > Int32(0), Int32(SEG_OVH), Int32(0))
            inc, total = self._block_scan(vt, sc_warp, warp, lane)
            sc_pre[thread_idx] = inc - tiles
            sc_tiles[thread_idx] = tiles
        else:
            total = (seq_lens[0] + TILE - 1) // TILE
        # CTA c takes flat tiles [lo, hi): the first rem CTAs one more than base.
        base_t = total // Int32(self.num_ctas)
        rem_t = total % Int32(self.num_ctas)
        lo = cta_idx * base_t + cutlass.min(cta_idx, rem_t)
        hi = lo + base_t + cutlass.select_(cta_idx < rem_t, Int32(1), Int32(0))
        # A CTA without tiles exits (an exiting CTA counts as a PDL trigger); uniform per CTA.
        if lo >= hi:
            nvvm.exit()
        ctiles = hi - lo
        if const_expr(self.multi):
            pre = inc - tiles
            mine = (tiles > Int32(0)) & (pre < hi) & (pre + tiles > lo)
            # Segment rank (low 16 bits) and the CTA's tiles before it (high bits) in one scan.
            here = cutlass.min(hi, pre + tiles) - cutlass.max(lo, pre)
            sel = cutlass.select_(mine, Int32(1) | (here << Int32(16)), Int32(0))
            rank, packed = self._block_scan(sel, sc_warp, warp, lane)
            nseg = packed & Int32(0xFFFF)
            ctiles = packed >> Int32(16)
            if mine:
                sc_seg[(rank & Int32(0xFFFF)) - 1] = thread_idx
                sc_g0[(rank & Int32(0xFFFF)) - 1] = (rank >> Int32(16)) - here
            # Only item overhead in range (uniform per CTA).
            if nseg == Int32(0):
                nvvm.exit()
        sched = (sc_pre, sc_tiles, sc_seg, lo, hi, total, sc_g0, ctiles)

        # FP8 ring [tile, K | V, stage] and BF16 K [tile, stage], all SW128.
        tile_elems = TILE * HEAD_DIM
        ring = alloc.allocate_tensor(
            Float8E4M3FN,
            cute.make_layout((tile_elems, 2, self.fp8_stages)),
            byte_alignment=1024,
        )
        k_smem = alloc.allocate_tensor(
            BFloat16, cute.make_layout((tile_elems, K_STAGES)), byte_alignment=1024
        )
        s_tmem_base = alloc.allocate_tensor(
            Int32, cute.make_layout(1), byte_alignment=8
        )
        S8 = self.fp8_stages
        fp8_k_full_mbar = alloc.allocate_array(Int64, S8, byte_alignment=8)
        fp8_k_empty_mbar = alloc.allocate_array(Int64, S8, byte_alignment=8)
        fp8_v_full_mbar = alloc.allocate_array(Int64, S8, byte_alignment=8)
        fp8_v_empty_mbar = alloc.allocate_array(Int64, S8, byte_alignment=8)
        # V5: the V gate warp's "this stage is ready for PV" (tail keys zeroed).
        v_ready_mbar = alloc.allocate_array(Int64, S8, byte_alignment=8)
        k_full_mbar = alloc.allocate_array(Int64, K_STAGES, byte_alignment=8)
        k_empty_mbar = alloc.allocate_array(Int64, K_STAGES, byte_alignment=8)
        s_full_mbar = alloc.allocate_array(Int64, 2, byte_alignment=8)
        p_lo_full_mbar = alloc.allocate_array(Int64, 2, byte_alignment=8)
        p_hi_full_mbar = alloc.allocate_array(Int64, 2, byte_alignment=8)
        o_done_mbar = alloc.allocate_array(Int64, 2, byte_alignment=8)
        q_full_mbar = alloc.allocate_array(Int64, 2, byte_alignment=8)
        o_read_mbar = alloc.allocate_array(Int64, 1, byte_alignment=8)

        softmax_threads = self.softmax_warps * 32
        if warp == Int32(IDLE_WARP):
            with cute.arch.elect_one():
                nvvm.prefetch(k_tmap.get_ptr().ir_value(), tensormap=True)
                nvvm.prefetch(v_tmap.get_ptr().ir_value(), tensormap=True)
        if warp == Int32(TMA_V_WARP):
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(S8):
                    cute.arch.mbarrier_init(fp8_k_full_mbar + s, 1)
                    cute.arch.mbarrier_init(fp8_k_empty_mbar + s, DEQUANT_WARPS * 32)
                    cute.arch.mbarrier_init(fp8_v_full_mbar + s, 1)
                    # V5: PV's tcgen05.commit frees a V stage.
                    cute.arch.mbarrier_init(fp8_v_empty_mbar + s, 1)
                    cute.arch.mbarrier_init(v_ready_mbar + s, 32)
                for s in cutlass.range_constexpr(K_STAGES):
                    cute.arch.mbarrier_init(k_full_mbar + s, DEQUANT_WARPS * 32)
                    cute.arch.mbarrier_init(k_empty_mbar + s, 1)
                for b in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(s_full_mbar + b, 1)
                    cute.arch.mbarrier_init(p_lo_full_mbar + b, softmax_threads)
                    cute.arch.mbarrier_init(p_hi_full_mbar + b, softmax_threads)
                    cute.arch.mbarrier_init(o_done_mbar + b, 1)
                    cute.arch.mbarrier_init(q_full_mbar + b, softmax_threads)
                cute.arch.mbarrier_init(o_read_mbar, softmax_threads)
                cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        tmem_bar_threads = 32 * (
            (SOFTMAX_WARPS if const_expr(self.qzero) else self.softmax_warps) + 1
        )
        # K: FP8 ring full / empty, then BF16 stage full / empty; V: FP8 ring full / empty.
        k_mbars = (fp8_k_full_mbar, fp8_k_empty_mbar, k_full_mbar, k_empty_mbar)
        v_mbars = (fp8_v_full_mbar, fp8_v_empty_mbar)
        tma_args = (ring, block_table, seq_lens, sched, nseg, s_page16, s_head16)
        dequant_args = (ring, lane, seq_lens, sched, nseg)
        if warp == Int32(TMA_K_WARP):
            cute.arch.setmaxregister_decrease(REG_TMA_MMA)
            self._tma_loop(k_tmap, *tma_args, k_mbars, 0)
        elif warp == Int32(TMA_V_WARP):
            cute.arch.setmaxregister_decrease(REG_TMA_MMA)
            self._tma_loop(v_tmap, *tma_args, v_mbars, 1)
        elif warp == Int32(MMA_WARP):
            cute.arch.setmaxregister_decrease(REG_TMA_MMA)
            cute.arch.griddepcontrol_wait()
            tcgen05.alloc(s_tmem_base.iterator)
            cute.arch.relinquish_tmem_alloc_permit()
            tcgen05.fence_before_thread_sync()
            cute.arch.barrier_arrive(
                barrier_id=BAR_TMEM, number_of_threads=tmem_bar_threads
            )
            tbase = s_tmem_base[0]
            # S is double-buffered: QK of tile g + 1 runs ahead of PV of tile g, also
            # across segments (QK of a segment's first tile uses the other Q buffer).
            # PV of a segment's first tile restarts O, after softmax read the last O.
            qk_mbars = (k_full_mbar, k_empty_mbar, s_full_mbar)
            # V5: PV straight from the FP8 ring's V stage.
            pv_mbars = (v_ready_mbar, fp8_v_empty_mbar, p_lo_full_mbar, p_hi_full_mbar)
            pv_mbars += (o_done_mbar, o_read_mbar)
            # Tile gi of the CTA; no loop-carried counters (derived from the segment).
            for sg in range(nseg):
                w, a, e, _, g0 = self._seg(sched, sg, seq_lens)
                qb = sg % 2
                cute.arch.mbarrier_wait(q_full_mbar + qb, (sg // 2) & 1)
                tcgen05.fence_after_thread_sync()
                q_col = tbase + cutlass.select_(
                    qb == Int32(0), Int32(TMEM_Q), Int32(TMEM_Q1)
                )
                for t in range(a, e):
                    gi = g0 + (t - a)
                    self._issue_qk(k_smem, tbase, q_col, gi, *qk_mbars)
                    if gi > Int32(0):
                        # PV of the previous tile: this segment's, or the last of the previous one.
                        pf = t - 1 == a
                        ps = sg
                        if t == a:
                            _, pa, pe, _, _ = self._seg(sched, sg - 1, seq_lens)
                            pf = pe - pa == Int32(1)
                            ps = sg - 1
                        self._issue_pv_f8(ring, tbase, gi - 1, pf, ps, *pv_mbars)
            _, la, le, _, _ = self._seg(sched, nseg - 1, seq_lens)
            hi_lo = sched[7]  # the CTA's tiles
            self._issue_pv_f8(
                ring, tbase, hi_lo - 1, le - la == Int32(1), nseg - 1, *pv_mbars
            )
            # The warp that allocated TMEM frees it, once softmax has loaded the last O.
            cute.arch.mbarrier_wait(o_read_mbar, (nseg - 1) & 1)
            tcgen05.fence_after_thread_sync()
            tcgen05.dealloc()
        elif warp == Int32(IDLE_WARP):
            cute.arch.setmaxregister_decrease(REG_TMA_MMA)
        elif warp >= Int32(SOFTMAX_WARPS + DEQUANT_WARPS):
            cute.arch.setmaxregister_decrease(REG_DEQUANT)
            dw = warp - Int32(SOFTMAX_WARPS + DEQUANT_WARPS)
            if dw == Int32(0):
                self._v_gate_loop(
                    ring, lane, seq_lens, sched, nseg, fp8_v_full_mbar, v_ready_mbar
                )
        elif warp >= Int32(SOFTMAX_WARPS):
            cute.arch.setmaxregister_decrease(REG_DEQUANT)
            dw = warp - Int32(SOFTMAX_WARPS)
            self._dequant_loop(*dequant_args, k_smem, dw, k_mbars)
        elif warp >= Int32(self.softmax_warps):  # idle: q_rows fill fewer warps
            cute.arch.setmaxregister_increase(REG_SOFTMAX)
            if const_expr(self.qzero):
                cute.arch.barrier(
                    barrier_id=BAR_TMEM, number_of_threads=tmem_bar_threads
                )
                tcgen05.fence_after_thread_sync()
                self._zero_q_lanes(s_tmem_base[0], warp)
                cute.arch.barrier_arrive(
                    barrier_id=BAR_QZ, number_of_threads=32 * SOFTMAX_WARPS
                )
        else:
            cute.arch.setmaxregister_increase(REG_SOFTMAX)
            cute.arch.griddepcontrol_wait()
            # The merge's table entries, after the wait: the previous launch's
            # merge may still be reading the table. The CTA holding an item's first
            # tile writes (its CTA, the item's CTA count).
            if const_expr(self.multi):  # noqa: SIM102
                if thread_idx == Int32(0):
                    meta = self._meta(workspace)
                    for sg in range(nseg):
                        w, a, e, _, _ = self._seg(sched, sg, seq_lens)
                        if a == Int32(0):
                            last = self._cta_of(
                                sc_pre[w] + sc_tiles[w] - 1, base_t, rem_t
                            )
                            meta[0, w] = cta_idx
                            meta[1, w] = last - cta_idx + 1
            cute.arch.barrier(barrier_id=BAR_TMEM, number_of_threads=tmem_bar_threads)
            tcgen05.fence_after_thread_sync()
            if const_expr(
                self.qzero
            ):  # the zeroed lanes precede this warp's first q_full arrive
                cute.arch.barrier(
                    barrier_id=BAR_QZ, number_of_threads=32 * SOFTMAX_WARPS
                )
            softmax_mbars = (q_full_mbar, s_full_mbar, p_lo_full_mbar, p_hi_full_mbar)
            softmax_mbars += (o_done_mbar, o_read_mbar)
            self._softmax(
                workspace,
                ring,
                s_tmem_base[0],
                q,
                seq_lens,
                sched,
                nseg,
                cta_idx,
                warp,
                lane,
                scale_log2,
                softmax_mbars,
            )
        # The merge kernel waits for this whole grid anyway, but triggering at the
        # kernel start measured 0.4 us slower at 8K.
        cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def _block_scan(self, x, warp_tot, warp, lane):
        """Inclusive prefix sum of x over the CTA's THREADS threads (thread order) and the total."""
        inc = x
        for k in cutlass.range_constexpr(5):
            v = cute.arch.shuffle_sync_up(inc, 1 << k)
            inc += cutlass.select_(lane >= Int32(1 << k), v, Int32(0))
        if lane == Int32(31):
            warp_tot[warp] = inc
        cute.arch.barrier()
        off = Int32(0)
        tot = Int32(0)
        for j in cutlass.range_constexpr(WARPS):
            v = warp_tot[j]
            off += cutlass.select_(Int32(j) < warp, v, Int32(0))
            tot += v
        cute.arch.barrier()  # warp_tot is reused by the next scan
        return inc + off, tot

    @cute.jit
    def _cta_of(self, x, base_t, rem_t):
        """The CTA holding flat tile x."""
        big = rem_t * (base_t + Int32(1))
        c = Int32(0)
        if x < big:
            c = x // (base_t + Int32(1))
        else:
            c = rem_t + (x - big) // cutlass.max(base_t, Int32(1))
        return c

    @cute.jit
    def _seg(self, sched, sg, seq_lens):
        """Segment sg of this CTA: (work item, its first and end tile here, seq_len, CTA-local index of
        its first tile)."""
        sc_pre, sc_tiles, sc_seg, lo, hi, total, sc_g0, _ = sched
        w = Int32(0)
        p = Int32(0)
        n = total
        if const_expr(self.multi):
            w = sc_seg[sg]
            p = sc_pre[w]
            n = sc_tiles[w]
        a = cutlass.max(lo, p) - p
        e = cutlass.min(hi, p + n) - p
        # The CTA-local index of the segment's first tile.
        g0 = a - lo
        if const_expr(self.multi):
            g0 = sc_g0[sg]
        return w, a, e, seq_lens[w // self.kvh], g0

    @cute.jit
    def _meta(self, workspace):
        """(first CTA, CTAs) per work item, after the partials."""
        return cute.make_tensor(
            cute.recast_ptr(workspace.iterator, dtype=Int32)
            + self.max_slots * self.max_qt * HEADS * SLOT_F,
            cute.make_layout((2, MAX_ITEMS), stride=(MAX_ITEMS, 1)),
        )

    # --- Merge kernel: one CTA per (token, head) row ----------------------------------

    @cute.kernel
    def merge_rows_kernel(self, seq_lens, out, workspace, v_scale: Float32):
        """bqv V5, many work items: warp w of CTA (x, item) merges row 8 x + w of the item alone,
        MERGE_U partials per round (all loads in flight, then an online rescale): no SMEM, no
        CTA barrier, one wave at B*kvh*q_rows/8 CTAs of 8 warps."""
        thread_idx, _, _ = cute.arch.thread_idx()
        rb, req, _ = cute.arch.block_idx()
        warp = thread_idx >> 5
        lane = thread_idx & 31
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        row = rb * MERGE_ROW_WARPS + warp
        if row < self.q_rows:
            meta = self._meta(workspace)
            first_slot = meta[0, req] + req
            n = cutlass.select_(
                seq_lens[req // self.kvh] > Int32(0), meta[1, req], Int32(0)
            )
            parts = cute.make_tensor(
                cute.recast_ptr(workspace.iterator, dtype=Float32),
                cute.make_layout((SLOT_F, self.q_rows, self.max_slots)),
            )
            rows = parts[None, row, None]
            last = first_slot + n - 1
            vbuf = cute.make_rmem_tensor(cute.make_layout((4, MERGE_U)), Float32)
            lses = cute.make_rmem_tensor(cute.make_layout(MERGE_U), Float32)
            acc = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            acc.fill(0.0)
            m_run = Float32(NEG_BIG)
            wsum = Float32(0.0)
            for k0 in range(0, n, MERGE_U):
                # Unconditional loads (past n: the last partial again, weight 0) keep them all
                # in flight; a load under a branch is waited on before the next one.
                for u in cutlass.range_constexpr(MERGE_U):
                    col = rows[None, cutlass.min(first_slot + k0 + u, last)].iterator
                    lu = Float32(cute.arch.load(col + LSE_F, Float32, cop="cg"))
                    lses[u] = cutlass.select_(k0 + u < n, lu, Float32(NEG_BIG))
                    v = cute.arch.load(
                        col + 4 * lane,
                        ir.VectorType.get([4], Float32.mlir_type),
                        cop="cg",
                    )
                    vbuf[None, u].store(cute.TensorSSA(v, (4,), Float32))
                mx = cute.arch.fmax(
                    m_run, lses.load().reduce(cute.ReductionOp.MAX, Float32(NEG_BIG), 0)
                )
                f = cute.math.exp2(m_run - mx, fastmath=True)
                acc.store(acc.load() * f)
                wsum = wsum * f
                for u in cutlass.range_constexpr(MERGE_U):
                    w = cutlass.select_(
                        k0 + u < n,
                        cute.math.exp2(lses[u] - mx, fastmath=True),
                        Float32(0.0),
                    )
                    wsum = wsum + w
                    acc.store(acc.load() + vbuf[None, u].load() * w)
                m_run = mx
            inv = cutlass.select_(
                wsum > Float32(0.0), cute.arch.rcp_approx(wsum) * v_scale, Float32(0.0)
            )
            token = row // HEADS + (req // self.kvh) * Int32(self.q_tokens)
            head = row % HEADS + (req % self.kvh) * Int32(HEADS)
            dst = cute.local_tile(
                out[token, None], (4,), (head * (HEAD_DIM // 4) + lane,)
            )
            dst.store((acc.load() * inv).to(BFloat16))

    @cute.kernel
    def merge_kernel(self, seq_lens, out, workspace, v_scale: Float32):
        """Merge the row's partials of all active CTAs: warp w takes CTAs w,
        w + 16, ... (4 dims per lane, every load issued before the reduction,
        through L2 since other SMs wrote them), then warp 0 merges the 16 warp
        results through SMEM."""
        thread_idx, _, _ = cute.arch.thread_idx()
        row, req, _ = cute.arch.block_idx()
        # Not warp_idx(): its make_warp_uniform cost 3 registers and ~0.3 us here.
        warp = thread_idx >> 5
        lane = thread_idx & 31
        # Trigger first: the next kernel's prologue overlaps the whole merge
        # (its griddepcontrol_wait still waits for this grid to finish). Measured
        # 0.4-0.9 us faster per layer than triggering after the wait or at the end.
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        # bqv V2: item req's segments are CTAs first_cta .. first_cta + n - 1, in slots CTA + req.
        if const_expr(self.multi):
            meta = self._meta(workspace)
            first_slot = meta[0, req] + req
            # An empty request has no CTA to write its entry.
            n = cutlass.select_(
                seq_lens[req // self.kvh] > Int32(0), meta[1, req], Int32(0)
            )
        else:
            first_slot = Int32(0)
            n = cutlass.min(Int32(self.num_ctas), (seq_lens[0] + TILE - 1) // TILE)
        parts = cute.make_tensor(
            cute.recast_ptr(workspace.iterator, dtype=Float32),
            cute.make_layout((SLOT_F, self.q_rows, self.max_slots)),
        )
        rows = parts[None, row, None]  # [dim | lse, slot]
        per_warp = (self.num_ctas + MERGE_WARPS - 1) // MERGE_WARPS
        vbuf = cute.make_rmem_tensor(cute.make_layout((4, per_warp)), Float32)
        vbuf.fill(0.0)
        lses = cute.make_rmem_tensor(cute.make_layout(per_warp), Float32)
        lses.fill(NEG_BIG)
        # Unconditional loads (past n: a valid partial, weight 0) keep them all in flight.
        first_slot = cutlass.select_(n > Int32(0), first_slot, Int32(0))
        last = first_slot + cutlass.max(n - 1, Int32(0))
        for k in cutlass.range_constexpr(per_warp):
            c = warp + Int32(MERGE_WARPS * k)
            col = rows[None, cutlass.min(first_slot + c, last)].iterator
            lk = Float32(cute.arch.load(col + LSE_F, Float32, cop="cg"))
            lses[k] = cutlass.select_(c < n, lk, Float32(NEG_BIG))
            v = cute.arch.load(
                col + 4 * lane, ir.VectorType.get([4], Float32.mlir_type), cop="cg"
            )
            vbuf[None, k].store(cute.TensorSSA(v, (4,), Float32))
        mx = lses.load().reduce(cute.ReductionOp.MAX, Float32(NEG_BIG), 0)
        acc = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        acc.fill(0.0)
        weight_sum = Float32(0.0)
        for k in cutlass.range_constexpr(per_warp):
            w = cute.math.exp2(lses[k] - mx, fastmath=True)
            w = cutlass.select_(warp + Int32(MERGE_WARPS * k) < n, w, Float32(0.0))
            weight_sum = weight_sum + w
            acc.store(acc.load() + vbuf[None, k].load() * w)
        # Warp results [dim | max, sum, warp] through SMEM (columns padded to
        # 16 B); warps with no CTA (n < 16) carry max NEG_BIG and weight 0.
        alloc = cutlass.memory.SmemAllocator()
        red = alloc.allocate_tensor(
            Float32, cute.make_layout((HEAD_DIM + 4, MERGE_WARPS)), byte_alignment=16
        )
        cute.local_tile(red[None, warp], (4,), (lane,)).store(acc.load())
        if lane == Int32(0):
            red[HEAD_DIM, warp] = mx
            red[HEAD_DIM + 1, warp] = weight_sum
        cute.arch.barrier()
        if warp == Int32(0):
            m = red[HEAD_DIM, lane % MERGE_WARPS]
            s = red[HEAD_DIM + 1, lane % MERGE_WARPS]
            m_all = cute.arch.warp_reduction_max(m)
            f = cutlass.select_(
                lane < MERGE_WARPS, cute.math.exp2(m - m_all, fastmath=True), Float32(0)
            )
            tot = cute.arch.warp_reduction_sum(f * s)
            res = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            res.fill(0.0)
            for wi in cutlass.range_constexpr(MERGE_WARPS):
                part = cute.local_tile(red[None, wi], (4,), (lane,)).load()
                res.store(res.load() + part * cute.arch.shuffle_sync(f, wi))
            inv = cutlass.select_(
                tot > Float32(0.0), cute.arch.rcp_approx(tot) * v_scale, Float32(0.0)
            )
            token = row // HEADS
            head = row % HEADS
            if const_expr(self.multi):
                token += (req // self.kvh) * Int32(self.q_tokens)
                head += (req % self.kvh) * Int32(HEADS)
            dst = cute.local_tile(
                out[token, None], (4,), (head * (HEAD_DIM // 4) + lane,)
            )
            dst.store((res.load() * inv).to(BFloat16))

    # --- TMA warps (one for K, one for V) -------------------------------------

    @cute.jit
    def _pages(self, block_table, seq_lens, sched, sg, k, lane):
        """Lane l's page number in chunk k of segment sg: entry 2 a + 32 k + l of its request's
        row (clamped to the last page), i.e. tiles a + 16 k .. a + 16 k + 15, two per tile."""
        w, a, _, seq_len, _ = self._seg(sched, sg, seq_lens)
        last_page = (seq_len - 1) // PAGE
        return block_table[
            w // self.kvh, cutlass.min(PAGES_PER_TILE * a + 32 * k + lane, last_page)
        ]

    @cute.jit
    def _tma_loop(
        self,
        tmap,
        ring,
        block_table,
        seq_lens,
        sched,
        nseg,
        s_page16,
        s_head16,
        mbars,
        kv,
    ) -> None:
        full_mbar, empty_mbar = mbars[0], mbars[1]  # the FP8 ring's
        tmap_addr = tmap.get_ptr().toint()
        lane = cute.arch.lane_idx()
        waited = Int32(0)
        # bqv V5: page numbers 16 tiles per load (one per lane), the next chunk and the next
        # segment's first chunk loaded ahead: a block-table miss (an HBM round trip on a cold
        # table) no longer sits in front of a TMA issue. Entries read before the PDL gate are
        # read again once it opens (the last keys' pages are the previous kernel's).
        pre = self._pages(block_table, seq_lens, sched, Int32(0), Int32(0), lane)
        for sg in range(nseg):
            w, a, e, seq_len, g0 = self._seg(sched, sg, seq_lens)
            head = w % self.kvh
            new_from = seq_len - self.q_tokens
            cur = pre
            nxt = self._pages(block_table, seq_lens, sched, sg, Int32(1), lane)
            if sg + 1 < nseg:
                pre = self._pages(block_table, seq_lens, sched, sg + 1, Int32(0), lane)
            for tile in range(a, e):
                g = g0 + (tile - a)  # the ring position
                s = g % self.fp8_stages
                jj = (tile - a) % TILES_PER_PG
                kc = (tile - a) // TILES_PER_PG
                if jj == Int32(0) and tile > a:
                    cur = nxt
                    nxt = self._pages(block_table, seq_lens, sched, sg, kc + 1, lane)
                # The last q_tokens keys (and their pages) are written by the previous
                # kernel: PDL gate.
                if waited == Int32(0) and (tile + 1) * TILE > new_from:
                    cute.arch.griddepcontrol_wait()
                    waited = Int32(1)
                    cur = self._pages(block_table, seq_lens, sched, sg, kc, lane)
                    nxt = self._pages(block_table, seq_lens, sched, sg, kc + 1, lane)
                    if sg + 1 < nseg:
                        pre = self._pages(
                            block_table, seq_lens, sched, sg + 1, Int32(0), lane
                        )
                p0 = cute.arch.shuffle_sync(cur, PAGES_PER_TILE * jj)
                p1 = cute.arch.shuffle_sync(cur, PAGES_PER_TILE * jj + 1)
                mbar = full_mbar + s
                if g >= self.fp8_stages:
                    cute.arch.mbarrier_wait(
                        empty_mbar + s, ((g // self.fp8_stages) - 1) & 1
                    )
                dst = ring[None, kv, s].iterator.toint()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(mbar, TILE * HEAD_DIM)
                    tma_load_4d(
                        dst, tmap_addr, Int32(0), Int32(0), head, p0, mbar.toint()
                    )
                    tma_load_4d(
                        dst + PAGE * HEAD_DIM,
                        tmap_addr,
                        Int32(0),
                        Int32(0),
                        head,
                        p1,
                        mbar.toint(),
                    )

    # --- K dequant warps: FP8 SW128 ring -> BF16 SW128 SMEM -------------------

    @cute.jit
    def _dequant_loop(
        self, ring, lane, seq_lens, sched, nseg, dst_smem, dw, mbars
    ) -> None:
        """K dequant: warp dw converts keys 32 dw + 4 j + lane // 8 (j < 8). The 8 lanes of
        a key take one 16 B FP8 chunk each (16 dims) and write it to the two
        BF16 chunks of its 64-dim half; with the SW128 XOR (chunk ^ key % 8)
        every 8-lane phase hits 8 distinct bank groups on load and store."""
        fp8_full_mbar, fp8_empty_mbar, full_mbar, empty_mbar = mbars
        stages = K_STAGES

        # Both as 16 B chunks of SW128 rows: the ring's K half
        # [word, chunk, key, stage] and BF16 [word, chunk, key, half, stage].
        def chunks(ptr, n):
            return cute.make_tensor(
                cute.recast_ptr(ptr, dtype=Uint32),
                cute.make_layout(
                    (4, 8, TILE, 2, n), stride=(1, 4, 32, 32 * TILE, 64 * TILE)
                ),
            )

        src = chunks(ring.iterator, self.fp8_stages)[None, None, None, 0, None]
        dst = chunks(dst_smem.iterator, stages)
        cp16 = cute.make_copy_atom(CopyUniversalOp(), Uint32, num_bits_per_copy=128)

        c8 = lane & 7  # FP8 chunk = dims [16 c8, 16 c8 + 16)
        half = c8 >> 2
        rk = (lane >> 3) ^ half  # spreads the two halves over the key % 8 XOR
        c2 = (c8 & 3) << 1  # first BF16 chunk in the half
        key0 = 32 * dw + rk
        fp8 = cute.make_rmem_tensor(cute.make_layout((4, 8)), Uint32)
        bf16 = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)

        for sg in range(nseg):
            _, a, e, seq_len, g0 = self._seg(sched, sg, seq_lens)
            for tile in range(a, e):
                g = g0 + (tile - a)  # the stage position
                fs = g % self.fp8_stages
                s = g % stages
                cute.arch.mbarrier_wait(fp8_full_mbar + fs, (g // self.fp8_stages) & 1)
                # Load the whole share first and release the FP8 stage before
                # waiting for a free BF16 stage: TMA refills it meanwhile.
                for j in cutlass.range_constexpr(8):
                    key = key0 + 4 * j  # key % 8 == rk ^ (4 if j odd)
                    ch = c8 ^ rk ^ (4 * (j & 1))
                    cute.copy(cp16, src[None, ch, key, fs], fp8[None, j])
                # Generic-proxy reads of a TMA (async-proxy) stage: proxy fence before the
                # release, or the next TMA write into the stage can land before these reads
                # (bqv V2: seen with the page numbers loaded ahead of the empty wait).
                cute.arch.fence_view_async_shared()
                cute.arch.mbarrier_arrive(fp8_empty_mbar + fs)

                if g >= stages:
                    cute.arch.mbarrier_wait(empty_mbar + s, ((g // stages) - 1) & 1)
                store = (cp16, fp8, bf16, dst[None, None, None, half, s], key0, rk, c2)
                if (tile + 1) * TILE <= seq_len:
                    self._store_bf16(store, tile, seq_len, False)
                else:
                    self._store_bf16(store, tile, seq_len, True)
                cute.arch.fence_view_async_shared()
                cute.arch.mbarrier_arrive(full_mbar + s)

    def _store_bf16(self, store, tile, seq_len, zero_tail: bool) -> None:
        """Widen the loaded FP8 chunks to BF16 and store them, zeroing keys
        >= seq_len on the tail tile."""
        cp16, fp8, bf16, dst, key0, rk, c2 = store
        for j in range(8):
            key = key0 + 4 * j
            rx = rk ^ (4 * (j & 1))
            valid = tile * TILE + key < seq_len
            for h in range(2):
                for k in range(2):
                    w = fp8[2 * h + k, j]
                    if zero_tail:
                        w = Uint32(cutlass.select_(valid, w, Uint32(0)))
                    bf16[2 * k], bf16[2 * k + 1] = e4m3x4_to_bf16x4(w)
                cute.copy(cp16, bf16, dst[None, (c2 + h) ^ rx, key])

    @cute.jit
    def _v_gate_loop(
        self, ring, lane, seq_lens, sched, nseg, fp8_full_mbar, ready_mbar
    ) -> None:
        """bqv V5: one warp passes every V stage to PV in order once its TMA landed, and first
        zeroes the keys >= seq_len of an item's tail tile (PV reads raw FP8 V: 0 * NaN must not
        happen). Being on the path of every tile keeps its parity waits exact."""
        rows = cute.make_tensor(
            cute.recast_ptr(ring.iterator, dtype=Uint32),
            cute.make_layout(
                (4, 8, TILE, 2, self.fp8_stages),
                stride=(1, 4, 32, 32 * TILE, 64 * TILE),
            ),
        )
        cp16 = cute.make_copy_atom(CopyUniversalOp(), Uint32, num_bits_per_copy=128)
        zero = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
        zero.fill(0)
        for sg in range(nseg):
            _, a, e, seq_len, g0 = self._seg(sched, sg, seq_lens)
            for tile in range(a, e):
                g = g0 + (tile - a)
                fs = g % self.fp8_stages
                cute.arch.mbarrier_wait(fp8_full_mbar + fs, (g // self.fp8_stages) & 1)
                k0 = seq_len - tile * TILE
                if k0 < Int32(TILE):
                    # Whole 128 B rows (one key each; SW128 only permutes chunks inside a row).
                    for idx in range(k0 * 8 + lane, TILE * 8, 32):
                        cute.copy(cp16, zero, rows[None, idx % 8, idx // 8, 1, fs])
                    cute.arch.fence_view_async_shared()
                cute.arch.mbarrier_arrive(ready_mbar + fs)

    # --- MMA warp -------------------------------------------------------------

    @cute.jit
    def _issue_qk(
        self, k_smem, tbase, q_col, i, k_full_mbar, k_empty_mbar, s_full_mbar
    ) -> None:
        ks = i % K_STAGES
        b = i % 2
        cute.arch.mbarrier_wait(k_full_mbar + ks, (i // K_STAGES) & 1)
        tcgen05.fence_after_thread_sync()
        # K: [key, 64-dim half] SW128 rows, read K-major.
        idesc = tcgen05.make_bf16_idesc(
            TILE, TILE, transpose_A=False, transpose_B=False
        )
        k_stage = Int32(k_smem[None, ks].iterator.toint())
        s_tmem = tbase + TMEM_S + b * TILE
        for h in cutlass.range_constexpr(2):
            k_desc = tcgen05.make_sdesc_128B_swizzle(0) | Uint64(
                ((k_stage + h * HALF_BYTES) >> 4) & 0x3FFF
            )
            for k in cutlass.range_constexpr(4):
                acc = Int32(1) if const_expr(h > 0 or k > 0) else Int32(0)
                tcgen05.mma_ts_f16(
                    s_tmem, q_col + 32 * h + 8 * k, k_desc + 2 * k, idesc, acc
                )
        tcgen05.commit(k_empty_mbar + ks)
        tcgen05.commit(s_full_mbar + b)

    @cute.jit
    def _issue_pv_f8(
        self,
        ring,
        tbase,
        i,
        first,
        seg,
        v_ready_mbar,
        v_empty_mbar,
        p_lo_full_mbar,
        p_hi_full_mbar,
        o_done_mbar,
        o_read_mbar,
    ) -> None:
        """bqv V5: O += P (E4M3, TMEM) x V (E4M3, the TMA-filled ring stage, MN-major SW128),
        kind::f8f6f4 with K = 32 keys per MMA; the commit frees the ring's V stage. The first tile
        of a segment overwrites O, once softmax has read the previous segment's O (bqv V2)."""
        vs = i % self.fp8_stages
        b = i % 2
        phase_p = (i // 2) & 1
        cute.arch.mbarrier_wait(p_lo_full_mbar + b, phase_p)
        cute.arch.mbarrier_wait(v_ready_mbar + vs, (i // self.fp8_stages) & 1)
        if first and seg > Int32(0):
            cute.arch.mbarrier_wait(o_read_mbar, (seg - 1) & 1)
        tcgen05.fence_after_thread_sync()
        idesc = make_f8_idesc(TILE, TILE, transpose_B=True)
        v_stage = Int32(ring[None, 1, vs].iterator.toint())
        # MN-major SW128, 8-bit: a key row is 128 dims = one 128 B swizzle row (one atom
        # along N); 8 keys per 1 KB atom along K (SBO); 32 keys = 4 KB per MMA.
        v_desc = tcgen05.make_sdesc_128B_swizzle(0) | Uint64((v_stage >> 4) & 0x3FFF)
        p_tmem = tbase + TMEM_S + b * TILE
        for k in cutlass.range_constexpr(2):
            acc = (
                Int32(1)
                if const_expr(k > 0)
                else cutlass.select_(first, Int32(0), Int32(1))
            )
            mma_ts_f8f6f4(tbase + TMEM_O, p_tmem + 8 * k, v_desc + 256 * k, idesc, acc)
        cute.arch.mbarrier_wait(p_hi_full_mbar + b, phase_p)
        tcgen05.fence_after_thread_sync()
        for k in cutlass.range_constexpr(2, 4):
            mma_ts_f8f6f4(
                tbase + TMEM_O, p_tmem + 8 * k, v_desc + 256 * k, idesc, Int32(1)
            )
        tcgen05.commit(v_empty_mbar + vs)
        tcgen05.commit(o_done_mbar + b)

    # --- Softmax warps --------------------------------------------------------

    @cute.jit
    def _update_max(
        self,
        tmax,
        tmem_lane0,
        tbase,
        first,
        i,
        valid_row,
        neg_max,
        row_sum,
        o_done_mbar,
    ):
        """Lazy online softmax: move the running max only when some row of the
        warp grows by more than 2^(RESCALE_P - P_SHIFT) (always on a segment's first
        tile, tile i of the CTA). Returns (shift to add to this tile's scores, neg_max, row_sum)."""
        delta = Float32(0.0)
        # V5 (k_only): the max maps to 2^P_SHIFT and P stays below the E4M3 range.
        shift = P_SHIFT
        need = (tmax > Float32(RESCALE_P)) | first
        if not valid_row:
            need = Boolean(False)
        if cute.arch.vote_any_sync(need):
            if first:
                m_new = cute.arch.fmax(tmax, Float32(NEG_BIG))
                delta = Float32(shift) - m_new
                neg_max = delta
            else:
                m_cur = -neg_max
                m_new = cute.arch.fmax(m_cur + tmax - Float32(shift), m_cur)
                delta = m_cur - m_new
                c_scale = cute.math.exp2(delta, fastmath=True)
                neg_max = -m_new
                row_sum = row_sum * c_scale
                # O holds tile i - 1's PV once its commit lands. Waiting only when
                # rescaling is safe: the next commit to this barrier is PV of tile
                # i + 1, which needs this tile's P, so its parity cannot alias.
                cute.arch.mbarrier_wait(o_done_mbar + ((i - 1) % 2), ((i - 1) // 2) & 1)
                tcgen05.fence_after_thread_sync()
                for c in cutlass.range_constexpr(4):
                    o_col = tbase + TMEM_O + 32 * c
                    o_vals = tcgen05.ld(tmem_lane0, o_col, "32x32b", 32)
                    tcgen05.wait_ld()
                    tcgen05.st(tmem_lane0, o_col, "32x32b", 32, o_vals * c_scale)
                tcgen05.wait_st()
        return delta, neg_max, row_sum

    def _exp_store_p(self, scores, tmem_lane0, s_col, row_sum, p_lo_full_mbar):
        """P = exp2(scores) as E4M3 (4 keys per TMEM column, PV's kind::f8f6f4 A operand)
        over S's first 32 columns; PV of keys [0, 64) starts once the first half is stored.
        `scores(k)` gives keys k, k + 1. Each branch inlines its own copy: the unmasked one
        stays a fused FMA -> exp2 stream with no score array."""
        p = cute.make_rmem_tensor(cute.make_layout((8,)), Float32)
        # V5 (k_only): E4M3, 4 keys per TMEM column (PV's kind::f8f6f4 A operand).
        p_lp = cute.make_rmem_tensor(cute.make_layout((32,)), Float8E4M3FN)
        cols = 8
        sum0 = Float32(0.0)
        sum1 = Float32(0.0)
        for c in range(4):
            for g in range(4):  # 8 keys at a time keeps few FP32 values live
                for e in range(0, 8, 2):
                    x0, x1 = scores(32 * c + 8 * g + e)
                    p[e] = cute.math.exp2(x0, fastmath=True)
                    p[e + 1] = cute.math.exp2(x1, fastmath=True)
                    sum0, sum1 = cute.arch.add_packed_f32x2(
                        (sum0, sum1), (p[e], p[e + 1])
                    )
                cute.local_tile(p_lp, (8,), (g,)).store(p.load().to(p_lp.element_type))
            tcgen05.st(tmem_lane0, s_col + cols * c, "32x32b", cols, p_lp)
            if c == 1:
                tcgen05.wait_st()
                tcgen05.fence_before_thread_sync()
                cute.arch.mbarrier_arrive(p_lo_full_mbar)
        return row_sum + (sum0 + sum1)

    @cute.jit
    def _zero_q_lanes(self, tbase, warp) -> None:
        """Zeros into both Q buffers of this warp's 32 TMEM lanes (all past q_rows)."""
        z = cute.make_rmem_tensor(cute.make_layout((16,)), Float32)
        for k in cutlass.range_constexpr(16):
            z[k] = Float32(0.0)
        for c in cutlass.range_constexpr(4):
            tcgen05.st(32 * warp, tbase + TMEM_Q + 16 * c, "32x32b", 16, z)
            tcgen05.st(32 * warp, tbase + TMEM_Q1 + 16 * c, "32x32b", 16, z)
        tcgen05.wait_st()
        tcgen05.fence_before_thread_sync()

    def _q_row(self, q, w, r):
        """Q row r (clamped to q_rows) of work item w: rows r = token * 8 + j of item (request b,
        KV head h) are q heads h * 8 + j of tokens b * q_tokens + token."""
        q_base = (
            (w // self.kvh) * Int32(self.q_tokens * self.nq)
            + (w % self.kvh) * Int32(HEADS)
        ) * HEAD_DIM
        q_by_row = cute.make_tensor(
            q.iterator + cute.assume(q_base, divby=HEAD_DIM),
            cute.make_layout(
                ((HEADS, self.q_tokens), HEAD_DIM),
                stride=((HEAD_DIM, self.nq * HEAD_DIM), 1),
            ),
        )
        return q_by_row[cutlass.min(r, Int32(self.q_rows - 1)), None]

    @cute.jit
    def _load_q(self, q, w, r, valid_row, tmem_lane0, q_col, q_full_mbar) -> None:
        """This thread's Q row of work item w as BF16 pairs into TMEM columns
        [q_col, q_col + 64) of its lane: QK's A operand. Rows r = token * 8 + j of
        item (request b, KV head h) are q heads h * 8 + j of tokens b * q_tokens + token:
        [(8, q_tokens), dim]. A bit-exact copy: Q is never converted."""
        # Every Q byte is read once: skip L1.
        g2r = cute.make_copy_atom(
            CopyG2ROp(),
            BFloat16,
            num_bits_per_copy=256,
            l1c_evict_priority=CacheEvictionPriority.NO_ALLOCATE,
        )
        frag = cute.make_rmem_tensor(cute.make_layout((HEAD_DIM,)), BFloat16)
        src = self._q_row(q, w, r)
        cute.copy(g2r, cute.flat_divide(src, (16,)), cute.flat_divide(frag, (16,)))
        words = cute.recast_tensor(frag, Float32)
        buf = cute.make_rmem_tensor(cute.make_layout((16,)), Float32)
        for c in cutlass.range_constexpr(4):
            for k in cutlass.range_constexpr(16):
                buf[k] = cutlass.select_(valid_row, words[16 * c + k], Float32(0.0))
            tcgen05.st(tmem_lane0, q_col + 16 * c, "32x32b", 16, buf)
        tcgen05.wait_st()
        tcgen05.fence_before_thread_sync()
        cute.arch.mbarrier_arrive(q_full_mbar)

    @cute.jit
    def _softmax(
        self,
        workspace,
        ring,
        tbase,
        q,
        seq_lens,
        sched,
        nseg,
        cta_idx,
        warp,
        lane,
        scale_log2,
        mbars,
    ) -> None:
        (
            q_full_mbar,
            s_full_mbar,
            p_lo_full_mbar,
            p_hi_full_mbar,
            o_done_mbar,
            o_read_mbar,
        ) = mbars
        r = 32 * warp + lane
        tmem_lane0 = 32 * warp
        valid_row = r < Int32(self.q_rows)
        token = r // HEADS
        orow = cute.make_rmem_tensor(cute.make_layout((HEAD_DIM,)), Float32)
        cp16 = cute.make_copy_atom(CopyUniversalOp(), Float32, num_bits_per_copy=128)

        # bqv V5: the later segments' Q rows into L2 now (their loads sit in front of a
        # segment's first softmax).
        for sg in range(1, nseg):
            wq, _, _, _, _ = self._seg(sched, sg, seq_lens)
            qa = self._q_row(q, wq, r).iterator.toint()
            prefetch_l2(qa)
            prefetch_l2(qa + Int64(HEAD_DIM))
        w0, _, _, _, _ = self._seg(sched, Int32(0), seq_lens)
        self._load_q(q, w0, r, valid_row, tmem_lane0, tbase + TMEM_Q, q_full_mbar)

        s = cute.make_rmem_tensor(cute.make_layout((TILE,)), Float32)
        for sg in range(nseg):
            w, a, e, seq_len, g0 = self._seg(sched, sg, seq_lens)
            # The next segment's Q into the other buffer: the QKs of the segment
            # before this one, its last user, are done (their S was consumed).
            if sg + 1 < nseg:
                wn, _, _, _, _ = self._seg(sched, sg + 1, seq_lens)
                nb = (sg + 1) % 2
                q_col = tbase + cutlass.select_(
                    nb == Int32(0), Int32(TMEM_Q), Int32(TMEM_Q1)
                )
                self._load_q(q, wn, r, valid_row, tmem_lane0, q_col, q_full_mbar + nb)
            neg_max = Float32(0.0)  # -(running max), log2 domain
            row_sum = Float32(0.0)
            new_from = seq_len - self.q_tokens
            row_lim = new_from + token  # causal: last key this row sees

            for tile in range(a, e):
                first = tile == a
                g = g0 + (tile - a)  # this CTA's tile index
                b = g % 2
                s_col = tbase + TMEM_S + b * TILE
                cute.arch.mbarrier_wait(s_full_mbar + b, (g // 2) & 1)
                tcgen05.fence_after_thread_sync()
                tile_start = tile * TILE

                # S row and its max behind one wait_ld: SM103 reduces in the
                # load, SM100 takes the max after the wait.
                # S row as 2 x 64 columns (a 128-column load exceeds the ptxas
                # 128-register cap) and its raw max.
                if const_expr(self.ld_red):  # SM103: the load also reduces
                    v0, m0 = tcgen05.ld_red_max(tmem_lane0, s_col, 64)
                    v1, m1 = tcgen05.ld_red_max(tmem_lane0, s_col + 64, 64)
                    tcgen05.wait_ld()
                    raw_max = cute.arch.fmax(m0, m1)
                else:
                    v0 = tcgen05.ld(tmem_lane0, s_col, "32x32b", 64)
                    v1 = tcgen05.ld(tmem_lane0, s_col + 64, "32x32b", 64)
                    tcgen05.wait_ld()
                    raw_max = Float32(NEG_INF)
                    for v in (v0, v1):
                        for k in cutlass.range_constexpr(64):
                            raw_max = cute.arch.fmax(raw_max, v[k])
                vs = [v0, v1]

                if tile_start + TILE > new_from:
                    # Tiles holding the new keys: causal mask, then rescale.
                    tmax = Float32(NEG_INF)
                    for c in cutlass.range_constexpr(4):
                        for ee in cutlass.range_constexpr(0, 32, 2):
                            k = 32 * c + ee
                            x0, x1 = cute.arch.fma_packed_f32x2(
                                (vs[k // 64][k % 64], vs[k // 64][k % 64 + 1]),
                                (scale_log2, scale_log2),
                                (neg_max, neg_max),
                            )
                            x0 = cutlass.select_(
                                tile_start + k <= row_lim, x0, Float32(NEG_INF)
                            )
                            x1 = cutlass.select_(
                                tile_start + k + 1 <= row_lim, x1, Float32(NEG_INF)
                            )
                            s[k] = x0
                            s[k + 1] = x1
                            tmax = cute.arch.fmax(tmax, cute.arch.fmax(x0, x1))
                    delta, neg_max, row_sum = self._update_max(
                        tmax,
                        tmem_lane0,
                        tbase,
                        first,
                        g,
                        valid_row,
                        neg_max,
                        row_sum,
                        o_done_mbar,
                    )
                    for k in cutlass.range_constexpr(0, TILE, 2):
                        s[k], s[k + 1] = cute.arch.add_packed_f32x2(
                            (s[k], s[k + 1]), (delta, delta)
                        )
                    row_sum = self._exp_store_p(
                        lambda k: (s[k], s[k + 1]),
                        tmem_lane0,
                        s_col,
                        row_sum,
                        p_lo_full_mbar + b,
                    )
                else:
                    # Unmasked: rescale from the raw max first, then one pass.
                    _, neg_max, row_sum = self._update_max(
                        raw_max * scale_log2 + neg_max,
                        tmem_lane0,
                        tbase,
                        first,
                        g,
                        valid_row,
                        neg_max,
                        row_sum,
                        o_done_mbar,
                    )

                    def scaled(k, vs=vs, neg_max=neg_max):
                        v = vs[k // 64]
                        return cute.arch.fma_packed_f32x2(
                            (v[k % 64], v[k % 64 + 1]),
                            (scale_log2, scale_log2),
                            (neg_max, neg_max),
                        )

                    row_sum = self._exp_store_p(
                        scaled, tmem_lane0, s_col, row_sum, p_lo_full_mbar + b
                    )
                tcgen05.wait_st()
                tcgen05.fence_before_thread_sync()
                cute.arch.mbarrier_arrive(p_hi_full_mbar + b)

            # Segment epilogue: the normalized O row (FP32) and its log2-sum-exp
            # straight to workspace slot CTA + item; rows past q_rows are not stored.
            last = g0 + (e - a) - 1
            cute.arch.mbarrier_wait(o_done_mbar + last % 2, (last // 2) & 1)
            tcgen05.fence_after_thread_sync()
            inv_sum = cutlass.select_(
                row_sum > Float32(0.0), cute.arch.rcp_approx(row_sum), Float32(0.0)
            )
            # Both halves in flight before one wait.
            ovs = [
                tcgen05.ld(tmem_lane0, tbase + TMEM_O + 64 * c, "32x32b", 64)
                for c in range(2)
            ]
            tcgen05.wait_ld()
            # O is in registers: the next segment's first PV may overwrite it.
            tcgen05.fence_before_thread_sync()
            cute.arch.mbarrier_arrive(o_read_mbar)
            lse = cutlass.select_(
                row_sum > Float32(0.0),
                cute.math.log2(row_sum, fastmath=True) - neg_max,
                Float32(NEG_BIG),
            )
            # Normalize into a register row here: the branches below must not index
            # the TMEM load results (their layouts are materialized lazily).
            for c in cutlass.range_constexpr(2):
                o_vals = ovs[c]
                for k in cutlass.range_constexpr(0, 64, 2):
                    orow[64 * c + k], orow[64 * c + k + 1] = cute.arch.mul_packed_f32x2(
                        (o_vals[k], o_vals[k + 1]), (inv_sum, inv_sum)
                    )
            words = SLOT_F * self.q_rows
            ws_slot = cute.recast_ptr(workspace.iterator, dtype=Float32) + cute.assume(
                (cta_idx + w) * Int32(words), divby=4
            )
            rr = cutlass.min(r, Int32(self.q_rows - 1))
            if sg + 1 < nseg:
                # More segments follow (the ring is busy): this row straight to the slot.
                self._store_row(
                    cute.make_tensor(
                        ws_slot + cute.assume(rr * Int32(SLOT_F), divby=4),
                        cute.make_layout(SLOT_F),
                    ),
                    orow,
                    lse,
                    valid_row,
                    cp16,
                )
            else:
                self._store_staged(
                    ring, ws_slot, rr, orow, lse, valid_row, cp16, warp, lane
                )

    @cute.jit
    def _store_staged(
        self, ring, ws_slot, rr, orow, lse, valid_row, cp16, warp, lane
    ) -> None:
        """The CTA's last segment: TMA and dequant are done with the FP8 ring, so
        stage the rows there and store the slot block coalesced."""
        words = SLOT_F * self.q_rows
        softmax_threads = self.softmax_warps * 32
        stage = cute.make_tensor(
            cute.recast_ptr(ring.iterator, dtype=Float32),
            cute.make_layout((SLOT_F, self.q_rows)),
        )
        self._store_row(stage[None, rr], orow, lse, valid_row, cp16)
        cute.arch.barrier(barrier_id=BAR_TMEM, number_of_threads=softmax_threads)
        src = cute.make_tensor(
            cute.recast_ptr(ring.iterator, dtype=Float32), cute.make_layout(words)
        )
        dst = cute.make_tensor(ws_slot, cute.make_layout(words))
        tid = 32 * warp + lane
        for i in cutlass.range_constexpr(
            (words // 4 + softmax_threads - 1) // softmax_threads
        ):
            idx = tid + i * softmax_threads
            if idx < words // 4:
                tmp = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                cute.copy(cp16, cute.local_tile(src, (4,), (idx,)), tmp)
                cute.copy(cp16, tmp, cute.local_tile(dst, (4,), (idx,)))

    @cute.jit
    def _store_row(self, dst, orow, lse, valid_row, cp16) -> None:
        """One normalized O row (FP32, registers) and its LSE into dst [dim | lse]."""
        if valid_row:
            for e in cutlass.range_constexpr(HEAD_DIM // 4):
                cute.copy(
                    cp16,
                    cute.local_tile(orow, (4,), (e,)),
                    cute.local_tile(dst, (4,), (e,)),
                )
            dst[LSE_F] = lse


# --- Public API ---------------------------------------------------------------


@cache
def _sm_count(device: int) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


@cache
def _workspace(device: int, num_ctas: int) -> torch.Tensor:
    """FP32 partials and FP32 LSEs [slot, row, dim | lse] (slot = CTA + work item), sized for
    MAX_QT tokens, plus the per-work-item (first CTA, CTAs) table. Shared by all launches on the
    device, which therefore must not run concurrently (the decode graph runs its global layers
    one after another on one stream)."""
    nbytes = (num_ctas + MAX_ITEMS) * MAX_QT * HEADS * SLOT_BYTES + 2 * MAX_ITEMS * 4
    return torch.zeros(nbytes, dtype=torch.uint8, device=device)


@cache
def _workspace_extend(device: int, num_ctas: int) -> torch.Tensor:
    """xk (code vx): the EXTEND kernels' partials + table, sized for MAX_QT_EXTEND tokens; separate
    from the verify workspace (EXTEND and verify launches never run concurrently either)."""
    nbytes = (
        num_ctas + MAX_ITEMS
    ) * MAX_QT_EXTEND * HEADS * SLOT_BYTES + 2 * MAX_ITEMS * 4
    return torch.zeros(nbytes, dtype=torch.uint8, device=device)


def paged_view(cache_: torch.Tensor, kv_heads: int) -> torch.Tensor:
    """[pages, PAGE, kv_heads, HEAD_DIM] view of an SGLang FP8 KV pool layer: per-slot rows
    [slots, kv_heads, HEAD_DIM] (NHD) or [pages, kv_heads, PAGE, HEAD_DIM] (HND)."""
    if cache_.dim() == 3:
        return cache_.view(-1, PAGE, kv_heads, HEAD_DIM)
    if cache_.dim() == 4 and cache_.shape[1] == kv_heads and cache_.shape[2] == PAGE:
        return cache_.permute(0, 2, 1, 3)
    if cache_.dim() == 4 and cache_.shape[1] == PAGE and cache_.shape[2] == kv_heads:
        return cache_
    raise ValueError(f"unsupported KV cache shape {tuple(cache_.shape)}")


def unsupported(
    k4: torch.Tensor, v4: torch.Tensor, q_tokens: int, q_heads: int, reqs: int
) -> str | None:
    """None if the kernel takes this call; k4 / v4 from paged_view()."""
    if not 1 <= q_tokens <= MAX_QT:
        return f"q_tokens={q_tokens} outside 1..{MAX_QT}"
    for t in (k4, v4):
        if t.dtype not in (torch.float8_e4m3fn, torch.uint8) or t.dim() != 4:
            return f"kv {t.dtype} {tuple(t.shape)}"
        pages, page, kvh, hd = t.shape
        st = t.stride()
        if page != PAGE or hd != HEAD_DIM or kvh not in (1, 2) or st[3] != 1:
            return f"kv layout {tuple(t.shape)} {st}"
        if any((x * t.element_size()) % 16 for x in st[:3]) or t.data_ptr() % 32:
            return f"kv strides {st} not 16 B aligned"
    if q_heads != HEADS * k4.shape[2]:
        return f"{q_heads} q heads for {k4.shape[2]} KV heads, kernel needs {HEADS} per KV head"
    if not 1 <= reqs <= MAX_REQS or reqs * k4.shape[2] > MAX_ITEMS:
        return f"{reqs} requests x {k4.shape[2]} KV heads outside 1..{MAX_REQS} / {MAX_ITEMS} work items"
    return None


@cache
def _compile(
    q_tokens: int,
    kv_heads: int,
    multi: bool,
    num_ctas: int,
    device: int,
    merge_rows: bool,
    extend: bool = False,
):
    """One variant per (q_tokens, KV heads, more than one work item): the request count is a
    runtime value (bqv V2 in-kernel schedule); one work item compiles without the schedule scan.
    extend: the xk EXTEND mode (16-token chunks, no PDL on the main kernel)."""
    assert_not_capturing("bqv vs verify attention")
    width = HEADS * kv_heads * HEAD_DIM
    rows = make_fake_tensor(
        BFloat16, (cute.sym_int32(), width), (width, 1), assumed_align=32
    )
    reqs = cute.sym_int32()
    cache_bytes = make_fake_tensor(Uint8, (cute.sym_int64(),), (1,), assumed_align=32)
    (_workspace_extend if extend else _workspace)(device, num_ctas)
    # SM103+ loads the S row and its max in one tcgen05.ld.red.
    ld_red = torch.cuda.get_device_capability(device) >= (10, 3)
    return cute.compile(
        ErgoGlobalAttnKernel(
            num_ctas, q_tokens, ld_red, kv_heads, multi, merge_rows, extend
        ),
        rows,
        cache_bytes,
        cache_bytes,
        make_fake_tensor(Int32, (reqs, cute.sym_int32()), (cute.sym_int64(), 1)),
        make_fake_tensor(Int32, (reqs,), (cute.sym_int64(),)),
        rows,
        make_fake_tensor(Uint8, (cute.sym_int32(),), (1,), assumed_align=16),
        Int32(1),
        Int32(1),
        Int32(1),
        Int32(1),
        Float32(1.0),
        Float32(1.0),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --ptxas-options=-O2",
    )


def _merge_rows(items: int) -> bool:
    """Merge one row per warp from this many work items on (few partials per item)."""
    return items > 1 and items >= MERGE_ROWS_MIN_ITEMS


def compile_verify(
    q_tokens: int, reqs: int, kv_heads: int, num_ctas: int | None = None
):
    """Compile ahead of CUDA graph capture (request counts share the multi-item variants)."""
    device = torch.cuda.current_device()
    items = reqs * kv_heads
    return _compile(
        q_tokens,
        kv_heads,
        items > 1,
        num_ctas or _sm_count(device),
        device,
        _merge_rows(items),
    )


def _bytes(t4: torch.Tensor) -> torch.Tensor:
    """1-D byte view over the span a (possibly permuted) 4-D cache view addresses."""
    u8 = t4.view(torch.uint8) if t4.dtype != torch.uint8 else t4
    span = 1 + sum((n - 1) * st for n, st in zip(u8.shape, u8.stride()))
    return torch.as_strided(u8, (span,), (1,))


def vs_verify_attn(
    q: torch.Tensor,
    k4: torch.Tensor,
    v4: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    scale: float,
    k_scale: float,
    v_scale: float,
    num_ctas: int | None = None,
) -> torch.Tensor:
    """k_only semantics (P E4M3 x V E4M3). reqs = seq_lens.shape[0] requests of q_tokens =
    q.shape[0] / reqs verify tokens each.
    q, out: [reqs * q_tokens, q_heads * 128] BF16 contiguous (q 32 B aligned), q_heads = 8 x KV heads.
    k4, v4: paged_view() of the FP8 K / V caches [pages, 64, kv_heads, 128]. block_table: [reqs,
    pages] int32 (64-token pages). seq_lens: [reqs] int32, including the q_tokens verify keys (causal
    within them). Under PDL, seq_lens, block_table and K/V before seq_len - q_tokens must be stable
    at launch; Q and the last q_tokens keys are gated by griddepcontrol_wait."""
    num_ctas = num_ctas or _sm_count(q.device.index)
    reqs = seq_lens.shape[0]
    kvh = k4.shape[2]
    assert k4.stride() == v4.stride() and k4.shape == v4.shape
    assert 1 <= reqs <= MAX_REQS and reqs * kvh <= MAX_ITEMS and q.shape[0] % reqs == 0
    kernel = _compile(
        q.shape[0] // reqs,
        kvh,
        reqs * kvh > 1,
        num_ctas,
        q.device.index,
        _merge_rows(reqs * kvh),
    )
    es = k4.element_size()
    st = [x * es // 16 for x in k4.stride()]  # page, slot, head (16 B units)
    kernel(
        q,
        _bytes(k4),
        _bytes(v4),
        block_table,
        seq_lens,
        out,
        _workspace(q.device.index, num_ctas),
        k4.shape[0],
        st[1],
        st[2],
        st[0],
        scale * k_scale * LOG2E,
        v_scale,
    )
    return out
