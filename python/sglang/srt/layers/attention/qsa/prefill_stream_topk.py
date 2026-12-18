# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# Vendored from lightseekorg/tokenspeed @ 5138a763494d63cc5cf891d9567e558246f26843,
# tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cute_dsl/: _qsa_stream_topk/
# prefill_overlap.py (the kernel), the helpers it inherits from _qsa_stream_topk/
# {prefill.py, common.py}, _qsa_stream_topk/score.py and the overlap dispatch of
# qsa_stream_topk.py, flattened into one file. SGLang changes (2026-11-30):
#   1. Scoring arithmetic is prefill_scorer_tc's: ReLU max.ftz, ((0 + h0) + h1) +
#      ((0 + h2) + h3) with add.ftz, then mul.rn by fp32(1/sqrt(128)).
#   2. Equal scores at the top-512 boundary keep the smallest block ids (fast_topk's
#      rule); upstream leaves their order unspecified.
#   3. Keys are read from the packed per-request compressed-key buffer at each
#      request's first slot (request_indices carries that slot) instead of 64-slot pages.
#   4. Only the overlap (capacity > 4096) algorithm is kept; the dispatch uses ragged groups.
#   5. An e4m3 variant for --qsa-indexer-dtype fp8_e4m3 under
#      SGLANG_QSA_K10_FP8_FAST=1: e4m3 q and keys, tcgen05 kind::f8f6f4 MMA (fp32
#      accumulation), one 128-byte swizzle band per row instead of two; the score
#      epilogue and selection are unchanged.

"""Exact prefill top-512 block selection streamed over compressed keys (opt-in).

``SGLANG_QSA_PREFILL_STREAM_TOPK=1`` makes ``prefill_select.select_prefill_fast``
select each row's blocks with this kernel instead of writing request-relative fp32
logits and running a top-k over them. Per (row, key) the score is
``prefill_scorer_tc``'s bit for bit; the selected set is the 512 largest scores
with smallest-index ties, i.e. ``fast_topk``'s set. The output order differs
(rows are sets for every consumer: the union prefill builds bitmaps).

Double-buffered scoring with integer coarse/fine bins and bounded carry (upstream):
keep at most 528 full-width candidates when the complete coarse boundary bucket
fits. The initial coarse window uses six mantissa bits; subsequent windows use
eight, tightening surplus retention after a valid lower bound is known. Fine
keys follow the next eight ordered FP32 bits without FP16 rounding;
clipped/dense boundaries retain exact FP32 radix fallback. The actual retained
minimum remains a conservative producer cutoff. Exact FP32
refinement runs on overflow or finalization, including an empty final stage.
The 16 carry entries beyond top-512 reuse dead coarse-histogram storage, which
is cleared only after both selector warps have loaded the retained candidates.
"""

from __future__ import annotations

import functools
import logging
import os
from typing import NamedTuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import cute, pipeline, utils
from cutlass._mlir.dialects import llvm as _llvm
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.typing import Pointer
from cutlass.cutlass_dsl import dsl_user_op

_QUERY_GROUP = 8
_HEADS = 4
_HEAD_DIM = 128
_MMA_M = 128
_ACC_STAGES = 2
_TOPK = 512
_RUNNING_CAPACITY = 528
_SCORE_STAGES = 2
_SELECTOR_WARPS_PER_ROW = 2
_SELECTOR_THREADS = _SELECTOR_WARPS_PER_ROW * 32
_EXACT_ITEMS = 256 // _SELECTOR_THREADS
_K_COPY_FIRST_WARP = 8
_K_COPY_WARPS = 2
_K_COPY_THREADS = _K_COPY_WARPS * 32
_TOPK_FIRST_WARP = 10
_MMA_WARP = 9
_MAX_CAPACITY = 131072
_NO_ID_LIMIT = 0x7FFFFFFF
_FP8_FAST = os.environ.get("SGLANG_QSA_K10_FP8_FAST", "0").strip() == "1"
# Floor selection (sample -> floor -> append -> exact select) for e4m3 (default off).
_K19_FLOOR = os.environ.get("SGLANG_QSA_K19_FLOOR_SELECT", "0").strip() == "1"
_K19_CFG = tuple(int(x) for x in os.environ.get("SGLANG_QSA_K19_CFG", "16,4,4").split(","))
_K19_SAMPLE_CFG = tuple(int(x) for x in os.environ.get("SGLANG_QSA_K19_SAMPLE_CFG", "16,2,2").split(","))
_K19_FUSED = os.environ.get("SGLANG_QSA_K19_FUSED", "1").strip() == "1"
_K19_PAIR = os.environ.get("SGLANG_QSA_K19_PAIR", "0").strip() == "1"
_K19_FUSE_SELECT = os.environ.get("SGLANG_QSA_K19_FUSE_SELECT", "1").strip() == "1"
_K19_PDL = os.environ.get("SGLANG_QSA_K19_PDL", "1").strip() == "1"
# SGLANG_QSA_K19_APPEND (bit mask, 0 = production): 1 = the append epilogue stages each 128-key tile once per warp
# (one ballot for all the thread's rows) in a shared-memory ring and compacts it into the same per-row segments in
# batches (same candidates in the same order); 4 = the fused select issues each warp's eight candidate loads together
# (same reads, same order). Both leave every output bit unchanged. 16 / 32 / 64 are timing probes with a wrong
# output (see FloorPrefillTopK.__init__).
_K19_APPEND = int(os.environ.get("SGLANG_QSA_K19_APPEND", "0"))
_K19_RING = 128
# SGLANG_QSA_K19_FBSKIP=1 (fused select only): the fused kernel counts the rows it sends to N2 on the device; the
# compaction pack and N2 read that count and do nothing when it is 0 (no host sync; output unchanged).
_K19_FBSKIP = os.environ.get("SGLANG_QSA_K19_FBSKIP", "0").strip() == "1"
# SGLANG_QSA_K19_WIDE_MIN_ROWS=N (0 = off): calls with at least N query rows use cfg 32,4,4 (half the K traffic per
# row; faster on 32K-row calls, slower on 16K-row ones). Same output at either cfg.
_K19_WIDE_MIN_ROWS = int(os.environ.get("SGLANG_QSA_K19_WIDE_MIN_ROWS", "0"))
_K19_WIDE_CFG = (32, 4, 4)
# SGLANG_QSA_K19_WIDE_SAMPLING="S,N[;S,N...]" (default off): a call uses the first pair with S below its default stride
# and S * N covering its capacity, sampling every S-th key with up to N samples per row. A denser sample gives a tighter
# floor, so fewer rows overflow the candidate segments and go to N2. The selected set is exact either way (N2 reselects
# every row the floor select cannot prove).
_K19_WIDE_SAMPLING = os.environ.get("SGLANG_QSA_K19_WIDE_SAMPLING", "")


def _k19_wide_sampling():
    v = _K19_WIDE_SAMPLING
    return tuple(tuple(int(x) for x in p.split(",")) for p in v.split(";") if p.strip()) or None


def _k19_now():
    return _K19_APPEND, _K19_CFG, _K19_FBSKIP, _K19_WIDE_MIN_ROWS


_K19_FALLBACK_CTAS = 32
# SGLANG_QSA_K38_FB=1 launches the N2 skip-empty fallback with one CTA per SM (at most one per eight-row
# window) instead of 32; SGLANG_QSA_K38_FB_CTAS=<n> overrides the count. The selection is unchanged.
_K38_FB = os.environ.get("SGLANG_QSA_K38_FB", "0").strip() == "1"
_K38_FB_CTAS = int(os.environ.get("SGLANG_QSA_K38_FB_CTAS", "0"))
# SGLANG_QSA_K38_FB_COMPACT=1 (with K38_FB): the flagged rows are packed into consecutive rows (order kept, so each
# request's rows stay contiguous) before the fallback, which reads q and writes selected through the row map.
_K38_COMPACT = _K38_FB and os.environ.get("SGLANG_QSA_K38_FB_COMPACT", "0").strip() == "1"
# Bench only: per-call fallback statistics (jsonl in this directory) and sampled select-input dumps.
_K38_STATS = os.environ.get("SGLANG_QSA_K38_STATS", "")
_K38_DUMP = os.environ.get("SGLANG_QSA_K38_DUMP", "")
_K38_DUMP_MAX = int(os.environ.get("SGLANG_QSA_K38_DUMP_MAX", "48"))
_K38_DUMP_EVERY = int(os.environ.get("SGLANG_QSA_K38_DUMP_EVERY", "14"))
_K19_LOGGED = [False]
logger = logging.getLogger(__name__)


@dsl_user_op
def _positive_f32(value: cutlass.Float32, *, loc=None, ip=None):
    # Numeric max preserves the original suppression of NaN and negative zero.
    result = _llvm.inline_asm(
        cutlass.Float32.mlir_type,
        [value.ir_value(loc=loc, ip=ip)],
        "max.ftz.f32 $0, $1, 0f00000000;",
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(result)


@dsl_user_op
def _add_head_pairs(
    a0: cutlass.Float32,
    a1: cutlass.Float32,
    a2: cutlass.Float32,
    a3: cutlass.Float32,
    b0: cutlass.Float32,
    b1: cutlass.Float32,
    b2: cutlass.Float32,
    b3: cutlass.Float32,
    *,
    loc=None,
    ip=None,
):
    # prefill_scorer_tc's per-query sum: ((0 + h0) + h1) + ((0 + h2) + h3) with add.ftz,
    # then mul.rn by fp32(1/sqrt(128)), so every score is the production logit bit for bit.
    result = _llvm.inline_asm(
        cutlass.Uint64.mlir_type,
        [v.ir_value(loc=loc, ip=ip) for v in (a0, a1, a2, a3, b0, b1, b2, b3)],
        "{ .reg .f32 p, r, x, y; "
        "add.ftz.f32 p, 0f00000000, $1; add.ftz.f32 p, p, $2; "
        "add.ftz.f32 r, 0f00000000, $3; add.ftz.f32 r, r, $4; "
        "add.ftz.f32 x, p, r; mul.rn.f32 x, x, 0f3DB504F3; "
        "add.ftz.f32 p, 0f00000000, $5; add.ftz.f32 p, p, $6; "
        "add.ftz.f32 r, 0f00000000, $7; add.ftz.f32 r, r, $8; "
        "add.ftz.f32 y, p, r; mul.rn.f32 y, y, 0f3DB504F3; "
        "mov.b64 $0, {x, y}; }",
        "=l,f,f,f,f,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint64(result)


@cute.jit
def _paired_head_sum(
    a0: cutlass.Float32,
    a1: cutlass.Float32,
    a2: cutlass.Float32,
    a3: cutlass.Float32,
    b0: cutlass.Float32,
    b1: cutlass.Float32,
    b2: cutlass.Float32,
    b3: cutlass.Float32,
):
    """Scores of two queries from their four ReLU'd head dots each."""
    return _add_head_pairs(
        _positive_f32(a0),
        _positive_f32(a1),
        _positive_f32(a2),
        _positive_f32(a3),
        _positive_f32(b0),
        _positive_f32(b1),
        _positive_f32(b2),
        _positive_f32(b3),
    )


@dsl_user_op
def _copy_u128(destination: Pointer, source: Pointer, *, loc=None, ip=None):
    _llvm.inline_asm(
        None,
        [
            destination.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            source.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .u32 address; cvt.u32.u64 address, $0; cp.async.cg.shared.global [address], [$1], 16; }",
        "l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _copy_u128_masked(
    destination: Pointer, source: Pointer, valid: cutlass.Boolean, *, loc=None, ip=None
):
    # src-size=0 zero-fills without reading source, including past the Q tail.
    size = cutlass.Int32(valid) * 16
    _llvm.inline_asm(
        None,
        [
            destination.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            source.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            size.ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .u32 address; cvt.u32.u64 address, $0; cp.async.cg.shared.global [address], [$1], 16, $2; }",
        "l,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _producer_count(
    value: cutlass.Int32, barrier_id: cutlass.Int32, *, loc=None, ip=None
):
    """Count votes across the four producer warps and publish their writes."""
    result = _llvm.inline_asm(
        cutlass.Int32.mlir_type,
        [value.ir_value(loc=loc, ip=ip), barrier_id.ir_value(loc=loc, ip=ip)],
        "{ .reg .pred input_pred; setp.ne.u32 input_pred, $1, 0; "
        "barrier.red.popc.u32 $0, $2, 128, input_pred; }",
        "=r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(result)


@dsl_user_op
def _load_shared_cutoff(pointer: cute.Pointer, *, loc=None, ip=None):
    # This scalar is concurrently published by CTA-scoped atomic_max.
    result = _llvm.inline_asm(
        cutlass.Int32.mlir_type,
        [pointer.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
        "{ .reg .u32 address; cvt.u32.u64 address, $1; "
        "ld.relaxed.cta.shared.u32 $0, [address]; }",
        "=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(result)


class _SharedStorage(NamedTuple):
    """One shared allocation reused after all readers finish each group."""

    tmem_ptr_smem: cute.Pointer
    k_pipeline_ptr: cute.Pointer
    acc_pipeline_ptr: cute.Pointer
    score_pipeline_ptr: cute.Pointer
    keys: cute.Tensor
    queries: cute.Tensor
    score_buffers: cute.Tensor
    score_offsets: cute.Tensor
    score_counts: cute.Tensor
    score_last: cute.Tensor
    coarse_histograms: cute.Tensor
    running_scratch: cute.Tensor
    scalars: cute.Tensor
    row_completes: cute.Tensor
    window_flags: cute.Tensor


class StreamPrefillTopK:
    """Upstream ``OverlapPrefillTopK`` with the helpers it inherited from
    ``PrefillTopK`` / ``QueryGroups`` (changes listed at the top of the file).
    ``debug_scores`` also writes every score below each row's frontier into a
    [rows, capacity] fp32 tensor (tests only)."""

    def __init__(
        self,
        enable_pdl: bool,
        group_layout: str,
        query_group: int,
        k_stages: int,
        stream_tile: int,
        debug_scores: bool = False,
        fp8: bool = False,
        skip_empty: bool = False,
        fallback_ctas: int = _K19_FALLBACK_CTAS,
        compact: bool = False,
        count_slot: bool = False,
    ):
        self.debug_scores = debug_scores
        self.fallback_ctas = fallback_ctas
        # Compacted fallback rows; row_map[i] is compacted row i's original row (q read, selected written)
        self.compact = compact and skip_empty
        # complete_blocks[rows] holds the flagged-row count (written by the previous kernel): 0 skips every window,
        # and compacted rows bound the windows to the flagged ones
        self.count_slot = count_slot and skip_empty
        # Fallback: only rows with complete > 0 are selected and written; a small
        # persistent grid walks the eight-row windows and skips windows without such rows.
        self.skip_empty = skip_empty
        # Operand element: e4m3 rows are one 128-byte swizzle band, bf16 rows two.
        self.fp8 = fp8
        self.elem_dtype = cutlass.Float8E4M3FN if fp8 else cutlass.BFloat16
        self.elem_bytes = 1 if fp8 else 2
        self.band_cols = 128 // self.elem_bytes
        self.dim_bands = _HEAD_DIM // self.band_cols
        self.stage_bytes = _MMA_M * _HEAD_DIM * self.elem_bytes
        self.enable_pdl = enable_pdl
        self.group_layout = group_layout
        assert query_group in (4, 8)
        # Refinement may use one score row as scratch for all 512 winners.
        # Paired producer counters keep each row's count in 16 bits.
        assert _TOPK <= stream_tile < 2**16
        assert k_stages >= 2
        self.query_group = query_group
        self.k_stages = k_stages
        self.query_band_bytes = query_group * _HEADS * 128
        self.selector_end_warp = (
            _TOPK_FIRST_WARP + query_group * _SELECTOR_WARPS_PER_ROW
        )
        self.stream_tile = stream_tile
        # One warp's 32 votes cover every possible count in a score stage.
        self.producer_count_unit = 1 << ((stream_tile - 1) // 32).bit_length()
        self.selector_warps_per_row = _SELECTOR_WARPS_PER_ROW
        self.selector_threads_per_row = self.selector_warps_per_row * 32
        self.histogram_items_per_thread = 512 // self.selector_threads_per_row
        self.exact_items_per_thread = 256 // self.selector_threads_per_row
        self.mma_n = self.query_group * _HEADS
        self.vectors_per_head = _HEAD_DIM * self.elem_bytes // 16
        query_vectors = self.query_group * _HEADS * self.vectors_per_head
        self.query_copy_iterations = query_vectors // _K_COPY_THREADS
        self.mma_warp = _MMA_WARP
        self.topk_first_warp = _TOPK_FIRST_WARP
        self.threads = self.selector_end_warp * 32

    # ---- helpers upstream inherits from PrefillTopK / QueryGroups ----
    @cute.jit
    def _warp_scan(self, value: cutlass.Int32, lane_idx: cutlass.Int32):
        for offset in cutlass.range_constexpr(1, 32):
            # Only power-of-two offsets participate in the inclusive scan.
            if cutlass.const_expr(offset in (1, 2, 4, 8, 16)):
                other = cute.arch.shuffle_sync_up(
                    value, offset, mask=0xFFFFFFFF, mask_and_clamp=0
                )
                if lane_idx >= offset:
                    value += other
        return value

    @cute.jit
    def _float_bits(self, value: cutlass.Float32):
        return cutlass.Uint32(_llvm.bitcast(cutlass.Uint32.mlir_type, value.ir_value()))

    @cute.jit
    def _ordered(self, bits: cutlass.Uint32):
        # Scores are non-negative after ReLU. Smaller ordered keys represent
        # larger scores, matching an ascending radix prefix scan.
        return (bits ^ cutlass.Uint32(0xFFFFFFFF)) & cutlass.Uint32(0x7FFFFFFF)

    @cute.jit
    def _query_group(
        self,
        requests: cute.Tensor,
        rows: cutlass.Int32,
        width: cutlass.Int32,
        group: cutlass.Int32,
    ):
        if cutlass.const_expr(self.group_layout == "aligned"):
            start = group * self.query_group
            valid = cutlass.Int32(self.query_group)
        elif cutlass.const_expr(self.group_layout == "uniform"):
            groups_per_request = cute.ceil_div(width, self.query_group)
            offset = (group % groups_per_request) * self.query_group
            start = (group // groups_per_request) * width + offset
            valid = cutlass.min(cutlass.Int32(self.query_group), width - offset)
        elif cutlass.const_expr(self.group_layout == "ragged"):
            start = group
            valid = cutlass.Int32(0)
            active = start % self.query_group == 0
            if not active:
                active = requests[start - 1] != requests[start]
            if active:
                valid = cutlass.Int32(1)
                end = cutlass.min(
                    rows, (start // self.query_group + 1) * self.query_group
                )
                owner = requests[start]
                for offset in cutlass.range_constexpr(1, self.query_group):
                    if valid == offset and start + offset < end:
                        if requests[start + offset] == owner:
                            valid += 1
        return start, valid

    @cute.jit
    def _row_complete(
        self,
        complete: cute.Tensor,
        start: cutlass.Int32,
        offset: cutlass.Int32,
        valid: cutlass.Int32,
    ):
        count = cutlass.Int32(0)
        if cutlass.const_expr(self.group_layout == "aligned"):
            count = complete[start + offset]
        elif offset < valid:
            count = complete[start + offset]
        return count

    @cute.jit
    def _copy_query(
        self,
        destination: cute.Pointer,
        source: cute.Pointer,
        offset: cutlass.Int32,
        valid: cutlass.Int32,
    ):
        if cutlass.const_expr(self.group_layout == "aligned"):
            _copy_u128(destination, source)
        else:
            _copy_u128_masked(destination, source, offset < valid)

    # ---- upstream OverlapPrefillTopK ----
    @cute.jit
    def _reserve_score_pair(
        self,
        counter: cute.Pointer,
        first_count: cutlass.Int32,
        second_count: cutlass.Int32,
        lane: cutlass.Int32,
    ):
        # Each row holds fewer than 65536 scores, so 16-bit fields cannot carry.
        increment = cutlass.Uint32(first_count) | (
            cutlass.Uint32(
                second_count,
            )
            << 16
        )
        previous = cutlass.Uint32(0)
        if lane == 0:
            previous = cute.arch.atomic_add(
                counter, increment, sem="relaxed", scope="cta"
            )
        previous = cute.arch.shuffle_sync(previous, 0)
        return previous

    @cute.jit
    def _score_above_cutoff(
        self,
        score: cutlass.Float32,
        encoded_cutoff: cutlass.Int32,
    ):
        # Scores are nonnegative, including +inf. Comparing their bits directly
        # is equivalent to bits+1>encoded_cutoff and also accepts an unset zero.
        return cutlass.Int32(self._float_bits(score)) >= encoded_cutoff

    @cute.jit
    def _group_count(self, rows: cutlass.Int32, width: cutlass.Int32):
        if cutlass.const_expr(self.group_layout == "aligned"):
            count = rows // self.query_group
        elif cutlass.const_expr(self.group_layout == "uniform"):
            count = (rows // width) * cute.ceil_div(width, self.query_group)
        else:
            count = cute.ceil_div(rows, self.query_group)
        return count

    @cute.jit
    def __call__(
        self,
        query: cute.Tensor,
        keys: cute.Tensor,
        request_indices: cute.Tensor,
        complete_blocks: cute.Tensor,
        selected: cute.Tensor,
        debug_out: cute.Tensor,
        row_map: cute.Tensor,
        capacity: cutlass.Int32,
        q_stride_row: cutlass.Int32,
        q_stride_head: cutlass.Int32,
        queries_per_request: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        mma_dtype = self.elem_dtype
        acc_dtype = cutlass.Float32
        mma_tile_mnk = (_MMA_M, self.mma_n, _HEAD_DIM)
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            mma_dtype,
            mma_dtype,
            OperandMajorMode.K,
            OperandMajorMode.K,
            acc_dtype,
            tcgen05.CtaGroup.ONE,
            mma_tile_mnk[:2],
            tcgen05.OperandSource.SMEM,
        )
        smem_layout_k = sm100_utils.make_smem_layout_a(
            tiled_mma, mma_tile_mnk, mma_dtype, self.k_stages
        )
        smem_layout_q = sm100_utils.make_smem_layout_b(
            tiled_mma,
            mma_tile_mnk,
            mma_dtype,
            1,
        )
        # fp8 keys arrive as bytes (DLPack has no e4m3); the TMA reads them as e4m3.
        k_source = cute.make_tensor(
            cute.recast_ptr(keys.iterator, dtype=mma_dtype),
            cute.make_layout((keys.shape[0], _HEAD_DIM), stride=(_HEAD_DIM, 1)),
        )
        k_page_layout = cute.tile_to_shape(
            tcgen05.make_smem_layout_atom(
                tcgen05.SmemLayoutAtomKind.K_SW128, mma_dtype
            ),
            (64, self.band_cols),
            order=(1, 0),
        )
        k_tma_atom, k_tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            k_source,
            k_page_layout,
            (64, self.band_cols),
        )
        load_mma = sm100_utils.make_trivial_tiled_mma(
            mma_dtype,
            mma_dtype,
            OperandMajorMode.K,
            OperandMajorMode.K,
            acc_dtype,
            tcgen05.CtaGroup.ONE,
            (_MMA_M, self.mma_n // 2),
            tcgen05.OperandSource.SMEM,
        )
        self._kernel(
            tiled_mma,
            load_mma,
            smem_layout_k,
            smem_layout_q,
            k_tma_atom,
            k_tma_tensor,
            k_page_layout,
            query,
            keys,
            request_indices,
            complete_blocks,
            selected,
            debug_out,
            row_map,
            capacity,
            q_stride_row,
            q_stride_head,
            queries_per_request,
        ).launch(
            grid=(
                cutlass.min(self._group_count(query.shape[0], queries_per_request), self.fallback_ctas)
                if cutlass.const_expr(self.skip_empty)
                else self._group_count(query.shape[0], queries_per_request),
                1,
                1,
            ),
            block=(self.threads, 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=self.enable_pdl,
        )

    @cute.jit
    def _candidate_bits_id(
        self,
        candidate: cutlass.Int32,
        running_count: cutlass.Int32,
        score_stage: cutlass.Int32,
        tile_base: cutlass.Int32,
        running_values: cute.Tensor,
        score_buffers: cute.Tensor,
        score_offsets: cute.Tensor,
        row_in_group: cutlass.Int32,
    ):
        bits = cutlass.Uint32(0)
        block_id = cutlass.Int32(-1)
        if candidate < running_count:
            packed = cutlass.Int64(0)
            for item in cutlass.range_constexpr(
                cute.ceil_div(_RUNNING_CAPACITY, self.selector_threads_per_row)
            ):
                if candidate // self.selector_threads_per_row == item:
                    packed = running_values[item]
            bits = cutlass.Uint32((packed >> 32) - 1)
            block_id = cutlass.Int32(packed & cutlass.Int64(0xFFFFFFFF))
        else:
            offset = candidate - running_count
            bits = self._float_bits(
                score_buffers[score_stage, row_in_group, offset],
            )
            block_id = tile_base + cutlass.Int32(
                score_offsets[score_stage, row_in_group, offset]
            )
        return bits, block_id

    # A fixed group lets the compact scan read its running set directly
    # instead of searching the per-thread registers as the radix path does.
    @cute.jit
    def _union_candidate_active(
        self,
        group: cutlass.Constexpr[int],
        candidate: cutlass.Int32,
        candidate_count: cutlass.Int32,
    ):
        # Every selection union contains at least 512 real candidates. Keep
        # runtime masks beyond that guaranteed prefix,including partial tails.
        if cutlass.const_expr(group < _TOPK // self.selector_threads_per_row):
            return cutlass.Boolean(True)
        else:
            return candidate < candidate_count

    @cute.jit
    def _candidate_const_bits_id(
        self,
        group: cutlass.Constexpr[int],
        candidate: cutlass.Int32,
        running_count: cutlass.Int32,
        score_stage: cutlass.Int32,
        tile_base: cutlass.Int32,
        running_values: cute.Tensor,
        score_buffers: cute.Tensor,
        score_offsets: cute.Tensor,
        row_in_group: cutlass.Int32,
    ):
        bits = cutlass.Uint32(0)
        block_id = cutlass.Int32(-1)
        if cutlass.const_expr(
            group
            < cute.ceil_div(
                _RUNNING_CAPACITY,
                self.selector_threads_per_row,
            )
        ):
            if candidate < running_count:
                packed = running_values[group]
                bits = cutlass.Uint32((packed >> 32) - 1)
                block_id = cutlass.Int32(packed & cutlass.Int64(0xFFFFFFFF))
            else:
                offset = candidate - running_count
                bits = self._float_bits(
                    score_buffers[score_stage, row_in_group, offset]
                )
                block_id = tile_base + cutlass.Int32(
                    score_offsets[score_stage, row_in_group, offset]
                )
        else:
            offset = candidate - running_count
            bits = self._float_bits(
                score_buffers[score_stage, row_in_group, offset],
            )
            block_id = tile_base + cutlass.Int32(
                score_offsets[score_stage, row_in_group, offset]
            )
        return bits, block_id

    @cute.jit
    def _window_coarse(
        self,
        bits: cutlass.Uint32,
        origin: cutlass.Int32,
        coarse_shift: cutlass.Int32,
    ):
        result = (
            cutlass.Int32(
                self._ordered(bits) >> cutlass.Uint32(coarse_shift),
            )
            - origin
        )
        if result < 0:
            result = cutlass.Int32(0)
        if result > 255:
            result = cutlass.Int32(255)
        return result

    @cute.jit
    def _integer_suffix(
        self,
        bits: cutlass.Uint32,
        coarse_shift: cutlass.Int32,
    ):
        return cutlass.Int32(
            (self._ordered(bits) >> cutlass.Uint32(coarse_shift - 6))
            & cutlass.Uint32(0x3F)
        )

    @cute.jit
    def _select_tile_full(
        self,
        row_in_group: cutlass.Int32,
        score_stage: cutlass.Int32,
        tile_base: cutlass.Int32,
        tile_valid: cutlass.Int32,
        running_count: cutlass.Int32,
        running_values: cute.Tensor,
        score_buffers: cute.Tensor,
        score_offsets: cute.Tensor,
        histograms: cute.Tensor,
        scalars: cute.Tensor,
        compacted_row: cute.Tensor,
        lane_idx: cutlass.Int32,
        warp_in_row: cutlass.Int32,
        thread_in_row: cutlass.Int32,
        topk_barrier: pipeline.NamedBarrier,
    ):
        candidate_count = running_count + tile_valid
        prefix = cutlass.Uint32(0)
        # Rows<=512 bypass selection. The first score stage has>=513 valid
        # scores;every later union contains a complete running top-k.
        remaining = cutlass.Int32(_TOPK)

        for radix_round in cutlass.range_constexpr(4):
            shift = cutlass.const_expr(24 - radix_round * 8)
            prefix_bits = cutlass.const_expr(radix_round * 8)
            if cutlass.const_expr(prefix_bits == 0):
                prefix_mask = cutlass.Uint32(0)
            else:
                prefix_mask = cutlass.Uint32(
                    ((1 << prefix_bits) - 1) << (32 - prefix_bits)
                )

            for item in cutlass.range_constexpr(self.exact_items_per_thread):
                histograms[
                    row_in_group,
                    thread_in_row * self.exact_items_per_thread + item,
                ] = cutlass.Int32(0)
            topk_barrier.arrive_and_wait()

            candidate = thread_in_row
            while candidate < candidate_count:
                bits, _ = self._candidate_bits_id(
                    candidate,
                    running_count,
                    score_stage,
                    tile_base,
                    running_values,
                    score_buffers,
                    score_offsets,
                    row_in_group,
                )
                ordered = self._ordered(bits)
                if (ordered & prefix_mask) == prefix:
                    bucket = cutlass.Int32(
                        (
                            ordered
                            >> cutlass.Uint32(
                                shift,
                            )
                        )
                        & cutlass.Uint32(0xFF)
                    )
                    cute.arch.atomic_add(
                        histograms.iterator + row_in_group * 512 + bucket,
                        cutlass.Int32(1),
                        sem="relaxed",
                        scope="cta",
                    )
                candidate += self.selector_threads_per_row
            topk_barrier.arrive_and_wait()

            if warp_in_row == 0:
                local_total = cutlass.Int32(0)
                counts = cute.make_rmem_tensor((8,), cutlass.Int32)
                for item in cutlass.range_constexpr(8):
                    count = histograms[row_in_group, lane_idx * 8 + item]
                    counts[item] = count
                    local_total += count
                inclusive = self._warp_scan(local_total, lane_idx)
                lane_base = inclusive - local_total
                local_prefix = cutlass.Int32(0)
                for item in cutlass.range_constexpr(8):
                    count = counts[item]
                    before = lane_base + local_prefix
                    after = before + count
                    if before < remaining and after >= remaining:
                        scalars[row_in_group, 0] = lane_idx * 8 + item
                        scalars[row_in_group, 1] = remaining - before
                        if cutlass.const_expr(radix_round == 3):
                            # Candidates whose score equals the boundary value.
                            scalars[row_in_group, 2] = count
                    local_prefix += count
            topk_barrier.arrive_and_wait()
            bucket = scalars[row_in_group, 0]
            remaining = scalars[row_in_group, 1]
            prefix |= cutlass.Uint32(bucket) << cutlass.Uint32(shift)

        # fast_topk keeps the smallest block ids among scores equal to the
        # boundary value: with more of them than remaining slots, keep ids up
        # to the remaining-th smallest.
        id_limit = cutlass.Int32(_NO_ID_LIMIT)
        if scalars[row_in_group, 2] > remaining:
            id_limit = self._boundary_id_limit(
                False,
                histograms,
                512,
                row_in_group,
                prefix,
                remaining,
                candidate_count,
                running_count,
                score_stage,
                tile_base,
                running_values,
                score_buffers,
                score_offsets,
                compacted_row,
                scalars,
                lane_idx,
                warp_in_row,
                thread_in_row,
                topk_barrier,
            )

        # Count and compact independently inside each warp. A ballot gives
        # deterministic lane ranks; the row-local 64-thread barrier supplies
        # the second warp's base without a contended shared atomic counter.
        warp_high_count = cutlass.Int32(0)
        warp_equal_count = cutlass.Int32(0)
        candidate_base = warp_in_row * 32
        while candidate_base < candidate_count:
            candidate = candidate_base + lane_idx
            active = candidate < candidate_count
            bits = cutlass.Uint32(0)
            block_id = cutlass.Int32(-1)
            if active:
                bits, block_id = self._candidate_bits_id(
                    candidate,
                    running_count,
                    score_stage,
                    tile_base,
                    running_values,
                    score_buffers,
                    score_offsets,
                    row_in_group,
                )
            ordered = self._ordered(bits)
            high = active and ordered < prefix
            equal = active and ordered == prefix and block_id <= id_limit
            high_mask = cute.arch.vote_ballot_sync(high)
            equal_mask = cute.arch.vote_ballot_sync(equal)
            warp_high_count += cutlass.Int32(
                cute.arch.popc(cutlass.Int32(high_mask)),
            )
            warp_equal_count += cutlass.Int32(
                cute.arch.popc(cutlass.Int32(equal_mask)),
            )
            candidate_base += self.selector_threads_per_row
        if lane_idx == 0:
            histograms[row_in_group, warp_in_row] = warp_high_count
            histograms[
                row_in_group,
                self.selector_warps_per_row + warp_in_row,
            ] = warp_equal_count
        topk_barrier.arrive_and_wait()

        high_base = cutlass.Int32(0)
        equal_base = cutlass.Int32(0)
        for selector_warp in cutlass.range_constexpr(
            self.selector_warps_per_row,
        ):
            equal_base += histograms[row_in_group, selector_warp]
            if selector_warp < warp_in_row:
                high_base += histograms[row_in_group, selector_warp]
                equal_base += histograms[
                    row_in_group,
                    self.selector_warps_per_row + selector_warp,
                ]
        high_offset = cutlass.Int32(0)
        equal_offset = cutlass.Int32(0)
        lower_lane_mask = cutlass.Uint32(0)
        if lane_idx > 0:
            lower_lane_mask = (
                cutlass.Uint32(1) << cutlass.Uint32(lane_idx)
            ) - cutlass.Uint32(1)
        candidate_base = warp_in_row * 32
        while candidate_base < candidate_count:
            candidate = candidate_base + lane_idx
            active = candidate < candidate_count
            bits = cutlass.Uint32(0)
            block_id = cutlass.Int32(-1)
            if active:
                bits, block_id = self._candidate_bits_id(
                    candidate,
                    running_count,
                    score_stage,
                    tile_base,
                    running_values,
                    score_buffers,
                    score_offsets,
                    row_in_group,
                )
            ordered = self._ordered(bits)
            high = active and ordered < prefix
            equal = active and ordered == prefix and block_id <= id_limit
            high_mask = cute.arch.vote_ballot_sync(high)
            equal_mask = cute.arch.vote_ballot_sync(equal)
            high_rank = cutlass.Int32(
                cute.arch.popc(cutlass.Int32(high_mask & lower_lane_mask))
            )
            equal_rank = cutlass.Int32(
                cute.arch.popc(cutlass.Int32(equal_mask & lower_lane_mask))
            )
            if high:
                position = high_base + high_offset + high_rank
                if position < _TOPK:
                    compacted_row[position] = (
                        (cutlass.Int64(bits) + 1) << 32
                    ) | cutlass.Int64(block_id)
            if equal:
                position = equal_base + equal_offset + equal_rank
                if position < _TOPK:
                    compacted_row[position] = (
                        (cutlass.Int64(bits) + 1) << 32
                    ) | cutlass.Int64(block_id)
            high_offset += cutlass.Int32(
                cute.arch.popc(cutlass.Int32(high_mask)),
            )
            equal_offset += cutlass.Int32(
                cute.arch.popc(cutlass.Int32(equal_mask)),
            )
            candidate_base += self.selector_threads_per_row
        topk_barrier.arrive_and_wait()
        return prefix

    @cute.jit
    def _count_boundary_ties(
        self,
        row_in_group: cutlass.Int32,
        prefix: cutlass.Uint32,
        id_limit: cutlass.Int32,
        tie_count: cutlass.Int32,
        tie_candidates: cute.Tensor,
        exact_histograms: cute.Tensor,
        lane_idx: cutlass.Int32,
        warp_in_row: cutlass.Int32,
        topk_barrier: pipeline.NamedBarrier,
    ):
        """Per-warp counts of boundary-bucket candidates above / equal to the
        exact boundary (equal ones with ids <= id_limit) into cells 0..3."""
        warp_high_count = cutlass.Int32(0)
        warp_equal_count = cutlass.Int32(0)
        candidate_base = warp_in_row * 32
        while candidate_base < tie_count:
            tie_index = candidate_base + lane_idx
            active = tie_index < tie_count
            ordered = cutlass.Uint32(0)
            block_id = cutlass.Int32(-1)
            if active:
                packed = tie_candidates[row_in_group, tie_index]
                bits = cutlass.Uint32((packed >> 32) - 1)
                ordered = self._ordered(bits)
                block_id = cutlass.Int32(packed & cutlass.Int64(0xFFFFFFFF))
            high = active and ordered < prefix
            equal = active and ordered == prefix and block_id <= id_limit
            high_mask = cute.arch.vote_ballot_sync(high)
            equal_mask = cute.arch.vote_ballot_sync(equal)
            warp_high_count += cutlass.Int32(
                cute.arch.popc(cutlass.Int32(high_mask))
            )
            warp_equal_count += cutlass.Int32(
                cute.arch.popc(cutlass.Int32(equal_mask))
            )
            candidate_base += self.selector_threads_per_row
        if lane_idx == 0:
            exact_histograms[row_in_group, warp_in_row] = warp_high_count
            exact_histograms[
                row_in_group,
                self.selector_warps_per_row + warp_in_row,
            ] = warp_equal_count
        topk_barrier.arrive_and_wait()

    @cute.jit
    def _boundary_id_limit(
        self,
        from_ties: cutlass.Constexpr[bool],
        histograms: cute.Tensor,
        histogram_stride: cutlass.Constexpr[int],
        row_in_group: cutlass.Int32,
        prefix: cutlass.Uint32,
        need: cutlass.Int32,
        candidate_count: cutlass.Int32,
        running_count: cutlass.Int32,
        score_stage: cutlass.Int32,
        tile_base: cutlass.Int32,
        running_values: cute.Tensor,
        score_buffers: cute.Tensor,
        score_offsets: cute.Tensor,
        tie_candidates: cute.Tensor,
        scalars: cute.Tensor,
        lane_idx: cutlass.Int32,
        warp_in_row: cutlass.Int32,
        thread_in_row: cutlass.Int32,
        topk_barrier: pipeline.NamedBarrier,
    ):
        """The need-th smallest block id among candidates whose ordered score
        equals prefix: three 8-bit radix rounds over ids (< 2**24, unique per
        row). Candidates are the boundary bucket (from_ties) or the running set
        plus the stage's scores. Uses 256 histogram cells and scalars 0..1."""
        id_prefix = cutlass.Uint32(0)
        for radix_round in cutlass.range_constexpr(3):
            shift = cutlass.const_expr(16 - radix_round * 8)
            if cutlass.const_expr(radix_round == 0):
                id_mask = cutlass.Uint32(0)
            else:
                id_mask = cutlass.Uint32(
                    ((1 << (radix_round * 8)) - 1) << (24 - radix_round * 8)
                )
            for item in cutlass.range_constexpr(self.exact_items_per_thread):
                histograms[
                    row_in_group,
                    thread_in_row * self.exact_items_per_thread + item,
                ] = cutlass.Int32(0)
            topk_barrier.arrive_and_wait()
            candidate = thread_in_row
            while candidate < candidate_count:
                bits = cutlass.Uint32(0)
                block_id = cutlass.Int32(0)
                if cutlass.const_expr(from_ties):
                    packed = tie_candidates[row_in_group, candidate]
                    bits = cutlass.Uint32((packed >> 32) - 1)
                    block_id = cutlass.Int32(packed & cutlass.Int64(0xFFFFFFFF))
                else:
                    bits, block_id = self._candidate_bits_id(
                        candidate,
                        running_count,
                        score_stage,
                        tile_base,
                        running_values,
                        score_buffers,
                        score_offsets,
                        row_in_group,
                    )
                block = cutlass.Uint32(block_id)
                if self._ordered(bits) == prefix and (block & id_mask) == id_prefix:
                    cute.arch.atomic_add(
                        histograms.iterator
                        + row_in_group * histogram_stride
                        + cutlass.Int32((block >> cutlass.Uint32(shift)) & 0xFF),
                        cutlass.Int32(1),
                        sem="relaxed",
                        scope="cta",
                    )
                candidate += self.selector_threads_per_row
            topk_barrier.arrive_and_wait()
            if warp_in_row == 0:
                local_total = cutlass.Int32(0)
                counts = cute.make_rmem_tensor((8,), cutlass.Int32)
                for item in cutlass.range_constexpr(8):
                    count = histograms[row_in_group, lane_idx * 8 + item]
                    counts[item] = count
                    local_total += count
                inclusive = self._warp_scan(local_total, lane_idx)
                lane_base = inclusive - local_total
                local_prefix = cutlass.Int32(0)
                for item in cutlass.range_constexpr(8):
                    count = counts[item]
                    before = lane_base + local_prefix
                    after = before + count
                    if before < need and after >= need:
                        scalars[row_in_group, 0] = lane_idx * 8 + item
                        scalars[row_in_group, 1] = need - before
                    local_prefix += count
            topk_barrier.arrive_and_wait()
            id_prefix |= cutlass.Uint32(scalars[row_in_group, 0]) << cutlass.Uint32(
                shift
            )
            need = scalars[row_in_group, 1]
        return cutlass.Int32(id_prefix)

    @cute.jit
    def _sort_boundary_bits(
        self,
        bits: cutlass.Uint32,
        lane: cutlass.Int32,
        stages: cutlass.Constexpr[int],
    ):
        for stage in cutlass.range_constexpr(stages):
            width = cutlass.const_expr(1 << (stage + 1))
            for inner in cutlass.range_constexpr(stage + 1):
                distance = cutlass.const_expr(1 << (stage - inner))
                peer = cute.arch.shuffle_sync(bits, lane ^ distance)
                take_max = ((lane & width) == 0) == ((lane & distance) == 0)
                if take_max:
                    if peer > bits:
                        bits = peer
                else:
                    if peer < bits:
                        bits = peer
        return bits

    @cute.jit
    def _coarse_cdf(
        self,
        row_in_group: cutlass.Int32,
        coarse_histograms: cute.Tensor,
        scalars: cute.Tensor,
        remaining: cutlass.Int32,
        lane_idx: cutlass.Int32,
        warp_in_row: cutlass.Int32,
        thread_in_row: cutlass.Int32,
        topk_barrier: pipeline.NamedBarrier,
    ):
        items_per_thread = cutlass.const_expr(
            256 // self.selector_threads_per_row,
        )
        coarse_counts = cute.make_rmem_tensor(
            (items_per_thread,),
            cutlass.Int32,
        )
        first_counts = cute.make_rmem_tensor((items_per_thread,), cutlass.Int32)
        histogram_base = thread_in_row * items_per_thread
        local_total = cutlass.Int32(0)
        first_local_total = cutlass.Int32(0)
        for item in cutlass.range_constexpr(items_per_thread):
            first = coarse_histograms[row_in_group, histogram_base + item]
            second = coarse_histograms[
                row_in_group,
                256 + histogram_base + item,
            ]
            first_counts[item] = first
            coarse_counts[item] = first + second
            local_total += first + second
            first_local_total += first
        inclusive = self._warp_scan(local_total, lane_idx)
        first_inclusive = self._warp_scan(first_local_total, lane_idx)
        if warp_in_row == 0:
            # Warp0 has cached the lower128 bins. Finish its reads before
            # reusing two dead histogram cells for the cross-warp prefixes.
            cute.arch.sync_warp()
            if lane_idx == 31:
                coarse_histograms[row_in_group, 0] = inclusive
                coarse_histograms[row_in_group, 1] = first_inclusive
        topk_barrier.arrive_and_wait()
        lane_base = inclusive - local_total
        first_lane_base = first_inclusive - first_local_total
        if warp_in_row == 1:
            lane_base += coarse_histograms[row_in_group, 0]
            first_lane_base += coarse_histograms[row_in_group, 1]
        local_prefix = cutlass.Int32(0)
        first_local_prefix = cutlass.Int32(0)
        for item in cutlass.range_constexpr(items_per_thread):
            count = coarse_counts[item]
            first_count = first_counts[item]
            before = lane_base + local_prefix
            after = before + count
            if before < remaining and after >= remaining:
                scalars[row_in_group, 0] = histogram_base + item
                scalars[row_in_group, 1] = remaining - before
                scalars[row_in_group, 2] = before
                scalars[row_in_group, 3] = count
                scalars[row_in_group, 4] = first_lane_base + first_local_prefix
                scalars[row_in_group, 5] = first_count
            local_prefix += count
            first_local_prefix += first_count
        # Every prefix reader finishes before tie compaction reuses this row.
        topk_barrier.arrive_and_wait()

    @cute.jit
    def _select_tile(
        self,
        row_in_group: cutlass.Int32,
        score_stage: cutlass.Int32,
        tile_base: cutlass.Int32,
        tile_valid: cutlass.Int32,
        running_count: cutlass.Int32,
        running_values: cute.Tensor,
        score_buffers: cute.Tensor,
        score_offsets: cute.Tensor,
        coarse_histograms: cute.Tensor,
        exact_histograms: cute.Tensor,
        fallback_histograms: cute.Tensor,
        scalars: cute.Tensor,
        tie_candidates: cute.Tensor,
        compacted_row: cute.Tensor,
        lane_idx: cutlass.Int32,
        warp_in_row: cutlass.Int32,
        thread_in_row: cutlass.Int32,
        topk_barrier: pipeline.NamedBarrier,
        is_last: cutlass.Boolean,
    ):
        candidate_count = running_count + tile_valid
        coarse_origin = cutlass.Int32(0)
        coarse_shift = cutlass.Int32(17)
        cutoff_bits = cutlass.Uint32(0)
        encoded_cutoff = scalars[row_in_group, 6]
        if encoded_cutoff > 0:
            coarse_shift = cutlass.Int32(15)
            cutoff_bits = cutlass.Uint32(encoded_cutoff) - cutlass.Uint32(1)
            # Retained/new scores are at least this conservative minimum, so
            # the last bin contains only its one integer coarse key.
            coarse_origin = (
                cutlass.Int32(
                    self._ordered(cutoff_bits) >> cutlass.Uint32(coarse_shift)
                )
                - 255
            )
        else:
            # The first merge has no useful lower bound. Anchor its window at
            # the actual maximum; a clipped low-score boundary uses exact radix.
            local_max = cutlass.Uint32(0)
            for item in cutlass.range_constexpr(
                cute.ceil_div(_RUNNING_CAPACITY, self.selector_threads_per_row)
            ):
                candidate = thread_in_row + item * self.selector_threads_per_row
                if candidate < running_count:
                    bits = cutlass.Uint32((running_values[item] >> 32) - 1)
                    if bits > local_max:
                        local_max = bits
            offset = thread_in_row
            while offset < tile_valid:
                bits = self._float_bits(
                    score_buffers[score_stage, row_in_group, offset]
                )
                if bits > local_max:
                    local_max = bits
                offset += self.selector_threads_per_row
            warp_max = cute.arch.warp_redux_sync(local_max, "umax", 0xFFFFFFFF)
            if lane_idx == 0:
                scalars[row_in_group, warp_in_row] = cutlass.Int32(warp_max)
            topk_barrier.arrive_and_wait()
            maximum = cutlass.max(
                cutlass.Uint32(scalars[row_in_group, 0]),
                cutlass.Uint32(scalars[row_in_group, 1]),
            )
            coarse_origin = cutlass.Int32(
                self._ordered(maximum) >> cutlass.Uint32(coarse_shift)
            )
        # Rows<=512 bypass selection. The first score stage has>=513 valid
        # scores;every later union contains a complete running top-k.
        remaining = cutlass.Int32(_TOPK)

        # A selector-owned histogram stays independent of both score stages.
        # Its full scan runs while producers score the following tile.
        # Match the combined candidate scan's warp ownership even when the
        # retained prefix is not a multiple of 64. Each warp keeps one shard.
        scan_mask = self.selector_threads_per_row - 1
        offset = (thread_in_row - running_count) & scan_mask
        while offset < tile_valid:
            bits = self._float_bits(
                score_buffers[score_stage, row_in_group, offset],
            )
            if bits >= cutoff_bits:
                bucket = self._window_coarse(bits, coarse_origin, coarse_shift)
                cute.arch.atomic_add(
                    coarse_histograms.iterator
                    + row_in_group * 512
                    + warp_in_row * 256
                    + bucket,
                    cutlass.Int32(1),
                    sem="relaxed",
                    scope="cta",
                )
            offset += self.selector_threads_per_row
        topk_barrier.arrive_and_wait()

        # Merge the preceding exact running set into the tile histogram.
        if running_count > 0:
            for item in cutlass.range_constexpr(
                cute.ceil_div(_RUNNING_CAPACITY, self.selector_threads_per_row)
            ):
                running_step = item * self.selector_threads_per_row
                running_candidate = thread_in_row + running_step
                if running_candidate < running_count:
                    packed = running_values[item]
                    bits = cutlass.Uint32((packed >> 32) - 1)
                    bucket = self._window_coarse(
                        bits,
                        coarse_origin,
                        coarse_shift,
                    )
                    cute.arch.atomic_add(
                        coarse_histograms.iterator
                        + row_in_group * 512
                        + ((running_candidate // 32) % 2) * 256
                        + bucket,
                        cutlass.Int32(1),
                        sem="relaxed",
                        scope="cta",
                    )
            topk_barrier.arrive_and_wait()

        self._coarse_cdf(
            row_in_group,
            coarse_histograms,
            scalars,
            remaining,
            lane_idx,
            warp_in_row,
            thread_in_row,
            topk_barrier,
        )
        coarse_bucket = scalars[row_in_group, 0]
        tie_remaining = scalars[row_in_group, 1]
        better_count = scalars[row_in_group, 2]

        tie_count = scalars[row_in_group, 3]
        next_count = cutlass.Int32(_TOPK)
        kept_count = better_count + tie_count
        deferred = not is_last and kept_count <= _RUNNING_CAPACITY
        if deferred:
            # Preserve every candidate in the boundary bucket. Since at least
            # 512 candidates survive, no lower bucket can affect the final
            # top-k.
            # The histogram is dead after its prefix metadata was published;
            # its packed tie slots hold the retained candidates beyond top-512.
            output_base = cutlass.Int32(0)
            if warp_in_row == 1:
                output_base = (
                    scalars[
                        row_in_group,
                        4,
                    ]
                    + scalars[row_in_group, 5]
                )
            written = cutlass.Int32(0)
            local_min = cutlass.Uint32(0xFFFFFFFF)
            lower_mask = cutlass.Uint32(0xFFFFFFFF) >> cutlass.Uint32(
                31 - lane_idx,
            )
            lower_mask >>= cutlass.Uint32(1)
            for group in cutlass.range_constexpr(
                cute.ceil_div(
                    _RUNNING_CAPACITY + self.stream_tile,
                    self.selector_threads_per_row,
                )
            ):
                candidate_base = (
                    warp_in_row * 32 + group * self.selector_threads_per_row
                )
                if self._union_candidate_active(
                    group,
                    candidate_base,
                    candidate_count,
                ):
                    candidate = candidate_base + lane_idx
                    active = self._union_candidate_active(
                        group, candidate, candidate_count
                    )
                    bits = cutlass.Uint32(0)
                    block_id = cutlass.Int32(-1)
                    if active:
                        bits, block_id = self._candidate_const_bits_id(
                            group,
                            candidate,
                            running_count,
                            score_stage,
                            tile_base,
                            running_values,
                            score_buffers,
                            score_offsets,
                            row_in_group,
                        )
                    keep = active and bits >= cutoff_bits
                    if keep:
                        keep = (
                            self._window_coarse(
                                bits,
                                coarse_origin,
                                coarse_shift,
                            )
                            <= coarse_bucket
                        )
                    mask = cute.arch.vote_ballot_sync(keep)
                    rank = cutlass.Int32(
                        cute.arch.popc(cutlass.Int32(mask & lower_mask))
                    )
                    if keep:
                        packed = (
                            (
                                cutlass.Int64(
                                    bits,
                                )
                                + 1
                            )
                            << 32
                        ) | cutlass.Int64(block_id)
                        position = output_base + written + rank
                        if position < _TOPK:
                            compacted_row[position] = packed
                        else:
                            tie_candidates[
                                row_in_group,
                                position - _TOPK,
                            ] = packed
                        if bits < local_min:
                            local_min = bits
                    written += cutlass.Int32(
                        cute.arch.popc(cutlass.Int32(mask)),
                    )
            # All scores are consumed before their aliased exact scratch
            # changes.
            topk_barrier.arrive_and_wait()
            warp_min = cute.arch.warp_redux_sync(local_min, "umin", 0xFFFFFFFF)
            if lane_idx == 0:
                exact_histograms[row_in_group, warp_in_row] = cutlass.Int32(
                    warp_min,
                )
            topk_barrier.arrive_and_wait()
            next_count = kept_count
            if thread_in_row == 0 and next_count >= _TOPK:
                minimum = cutlass.min(
                    cutlass.Uint32(exact_histograms[row_in_group, 0]),
                    cutlass.Uint32(exact_histograms[row_in_group, 1]),
                )
                cute.arch.atomic_max(
                    scalars.iterator + row_in_group * 7 + 6,
                    cutlass.Int32(minimum) + 1,
                    sem="relaxed",
                    scope="cta",
                )
        else:
            # A clipped boundary may span several coarse keys. With a
            # published lower bound, bin 255 is known to hold one key.
            use_compact = (
                tie_count <= 256
                and coarse_bucket > 0
                and (encoded_cutoff > 0 or coarse_bucket < 255)
            )
            prefix = cutlass.Uint32(0)
            if use_compact:
                # Collect definite winners and the coarse threshold bucket in
                # one
                # second full pass. The sharded coarse histogram supplies each
                # warp's
                # exact output base, avoiding a contended atomic allocation
                # counter.
                lower_lane_mask = cutlass.Uint32(0)
                if lane_idx > 0:
                    lower_lane_mask = (
                        cutlass.Uint32(1) << cutlass.Uint32(lane_idx)
                    ) - cutlass.Uint32(1)
                better_base = cutlass.Int32(0)
                tie_base = cutlass.Int32(0)
                if warp_in_row == 1:
                    better_base = scalars[row_in_group, 4]
                    tie_base = scalars[row_in_group, 5]
                better_offset = cutlass.Int32(0)
                tie_offset = cutlass.Int32(0)
                # Unroll the bounded scan to keep running-set register indices
                # static.
                for candidate_group in cutlass.range_constexpr(
                    cute.ceil_div(
                        _RUNNING_CAPACITY + self.stream_tile,
                        self.selector_threads_per_row,
                    )
                ):
                    candidate_base = (
                        warp_in_row * 32
                        + candidate_group * self.selector_threads_per_row
                    )
                    if self._union_candidate_active(
                        candidate_group, candidate_base, candidate_count
                    ):
                        candidate = candidate_base + lane_idx
                        active = self._union_candidate_active(
                            candidate_group, candidate, candidate_count
                        )
                        bits = cutlass.Uint32(0)
                        block_id = cutlass.Int32(-1)
                        if active:
                            bits, block_id = self._candidate_const_bits_id(
                                candidate_group,
                                candidate,
                                running_count,
                                score_stage,
                                tile_base,
                                running_values,
                                score_buffers,
                                score_offsets,
                                row_in_group,
                            )
                        active = active and bits >= cutoff_bits
                        ordered = self._ordered(bits)
                        bucket = cutlass.Int32(0)
                        if active:
                            bucket = self._window_coarse(
                                bits, coarse_origin, coarse_shift
                            )
                        better = active and bucket < coarse_bucket
                        tied = active and bucket == coarse_bucket
                        better_mask = cute.arch.vote_ballot_sync(better)
                        tie_mask = cute.arch.vote_ballot_sync(tied)
                        better_batch = cutlass.Int32(
                            cute.arch.popc(cutlass.Int32(better_mask))
                        )
                        tie_batch = cutlass.Int32(
                            cute.arch.popc(cutlass.Int32(tie_mask))
                        )
                        packed = (
                            (
                                cutlass.Int64(
                                    bits,
                                )
                                + 1
                            )
                            << 32
                        ) | cutlass.Int64(block_id)
                        if better:
                            position = (
                                better_base
                                + better_offset
                                + cutlass.Int32(
                                    cute.arch.popc(
                                        cutlass.Int32(
                                            better_mask & lower_lane_mask,
                                        )
                                    )
                                )
                            )
                            if position < _TOPK:
                                compacted_row[position] = packed
                        if tied:
                            position = (
                                tie_base
                                + tie_offset
                                + cutlass.Int32(
                                    cute.arch.popc(
                                        cutlass.Int32(
                                            tie_mask & lower_lane_mask,
                                        )
                                    )
                                )
                            )
                            if position < 256:
                                tie_candidates[row_in_group, position] = packed
                        better_offset += better_batch
                        tie_offset += tie_batch
                topk_barrier.arrive_and_wait()

                original_remaining = tie_remaining
                if tie_count <= 32:
                    # Use the existing exact warp network when the complete
                    # coarse boundary fits in one warp, before fine binning.
                    if warp_in_row == 0:
                        sorted_bits = cutlass.Uint32(0)
                        if lane_idx < tie_count:
                            sorted_bits = cutlass.Uint32(
                                (
                                    tie_candidates[
                                        row_in_group,
                                        lane_idx,
                                    ]
                                    >> 32
                                )
                                - 1
                            )
                        if tie_count <= 4:
                            sorted_bits = self._sort_boundary_bits(
                                sorted_bits, lane_idx, 2
                            )
                        elif tie_count <= 8:
                            sorted_bits = self._sort_boundary_bits(
                                sorted_bits, lane_idx, 3
                            )
                        elif tie_count <= 16:
                            sorted_bits = self._sort_boundary_bits(
                                sorted_bits, lane_idx, 4
                            )
                        else:
                            sorted_bits = self._sort_boundary_bits(
                                sorted_bits, lane_idx, 5
                            )
                        cutoff = cute.arch.shuffle_sync(
                            sorted_bits, original_remaining - 1
                        )
                        if lane_idx == 0:
                            scalars[row_in_group, 0] = cutlass.Int32(cutoff)
                    topk_barrier.arrive_and_wait()
                    prefix = self._ordered(
                        cutlass.Uint32(scalars[row_in_group, 0]),
                    )
                else:
                    # Refine the next six exact FP32 bits within this one coarse
                    # key; the remaining low bits are resolved from actual
                    # scores.
                    for item in cutlass.range_constexpr(
                        64 // self.selector_threads_per_row
                    ):
                        exact_histograms[
                            row_in_group,
                            thread_in_row + item * _SELECTOR_THREADS,
                        ] = cutlass.Int32(0)
                    topk_barrier.arrive_and_wait()
                    fine_index = thread_in_row
                    while fine_index < tie_count:
                        packed = tie_candidates[row_in_group, fine_index]
                        bits = cutlass.Uint32((packed >> 32) - 1)
                        suffix = self._integer_suffix(bits, coarse_shift)
                        cute.arch.atomic_add(
                            exact_histograms.iterator
                            + row_in_group * self.stream_tile
                            + suffix,
                            cutlass.Int32(1),
                            sem="relaxed",
                            scope="cta",
                        )
                        fine_index += self.selector_threads_per_row
                    topk_barrier.arrive_and_wait()
                    if warp_in_row == 0:
                        fine_counts = cute.make_rmem_tensor((2,), cutlass.Int32)
                        fine_total = cutlass.Int32(0)
                        for item in cutlass.range_constexpr(2):
                            fine_counts[item] = exact_histograms[
                                row_in_group, lane_idx * 2 + item
                            ]
                            fine_total += fine_counts[item]
                        fine_inclusive = self._warp_scan(fine_total, lane_idx)
                        fine_before = fine_inclusive - fine_total
                        for item in cutlass.range_constexpr(2):
                            fine_after = fine_before + fine_counts[item]
                            if (
                                fine_before < original_remaining
                                and fine_after >= original_remaining
                            ):
                                scalars[row_in_group, 0] = lane_idx * 2 + item
                                scalars[row_in_group, 1] = (
                                    original_remaining - fine_before
                                )
                                scalars[row_in_group, 2] = fine_counts[item]
                            fine_before = fine_after
                    topk_barrier.arrive_and_wait()
                    refined_bucket = scalars[row_in_group, 0]
                    refine_rank = scalars[row_in_group, 1]
                    refined_count = scalars[row_in_group, 2]
                    if refined_count == 1:
                        # Snapshot the bucket in every lane before its slot
                        # stores
                        # the unique candidate's FP32 score bits.
                        topk_barrier.arrive_and_wait()
                        # Exactly one matching FP32 score owns this shared
                        # result.
                        fine_index = thread_in_row
                        while fine_index < tie_count:
                            bits = cutlass.Uint32(
                                (
                                    tie_candidates[
                                        row_in_group,
                                        fine_index,
                                    ]
                                    >> 32
                                )
                                - 1
                            )
                            if (
                                self._integer_suffix(bits, coarse_shift)
                                == refined_bucket
                            ):
                                scalars[row_in_group, 0] = cutlass.Int32(bits)
                            fine_index += self.selector_threads_per_row
                        topk_barrier.arrive_and_wait()
                        prefix = self._ordered(
                            cutlass.Uint32(scalars[row_in_group, 0]),
                        )
                    elif refine_rank == 1 or refine_rank == refined_count:
                        local_min = cutlass.Uint32(0xFFFFFFFF)
                        local_max = cutlass.Uint32(0)
                        fine_index = thread_in_row
                        while fine_index < tie_count:
                            bits = cutlass.Uint32(
                                (
                                    tie_candidates[
                                        row_in_group,
                                        fine_index,
                                    ]
                                    >> 32
                                )
                                - 1
                            )
                            if (
                                self._integer_suffix(bits, coarse_shift)
                                == refined_bucket
                            ):
                                if bits < local_min:
                                    local_min = bits
                                if bits > local_max:
                                    local_max = bits
                            fine_index += self.selector_threads_per_row
                        warp_min = cute.arch.warp_redux_sync(
                            local_min, "umin", 0xFFFFFFFF
                        )
                        warp_max = cute.arch.warp_redux_sync(
                            local_max, "umax", 0xFFFFFFFF
                        )
                        result = warp_min
                        if refine_rank == 1:
                            result = warp_max
                        if lane_idx == 0:
                            exact_histograms[
                                row_in_group,
                                warp_in_row,
                            ] = cutlass.Int32(result)
                        topk_barrier.arrive_and_wait()
                        if thread_in_row == 0:
                            first = cutlass.Uint32(
                                exact_histograms[row_in_group, 0],
                            )
                            second = cutlass.Uint32(
                                exact_histograms[row_in_group, 1],
                            )
                            if refine_rank == 1:
                                if second > first:
                                    first = second
                            else:
                                if second < first:
                                    first = second
                            scalars[row_in_group, 0] = cutlass.Int32(first)
                        topk_barrier.arrive_and_wait()
                        prefix = self._ordered(
                            cutlass.Uint32(scalars[row_in_group, 0]),
                        )
                    elif refined_count <= 32:
                        if thread_in_row == 0:
                            scalars[row_in_group, 4] = cutlass.Int32(0)
                        topk_barrier.arrive_and_wait()
                        fine_index = thread_in_row
                        while fine_index < tie_count:
                            packed = tie_candidates[row_in_group, fine_index]
                            bits = cutlass.Uint32((packed >> 32) - 1)
                            if (
                                self._integer_suffix(bits, coarse_shift)
                                == refined_bucket
                            ):
                                position = cute.arch.atomic_add(
                                    scalars.iterator + row_in_group * 7 + 4,
                                    cutlass.Int32(1),
                                    sem="relaxed",
                                    scope="cta",
                                )
                                exact_histograms[row_in_group, position] = (
                                    cutlass.Int32(bits)
                                )
                            fine_index += self.selector_threads_per_row
                        topk_barrier.arrive_and_wait()
                        if warp_in_row == 0:
                            sorted_bits = cutlass.Uint32(0)
                            if lane_idx < refined_count:
                                sorted_bits = cutlass.Uint32(
                                    exact_histograms[row_in_group, lane_idx]
                                )
                            # Nonnegative FP32 bits have their numerical order.
                            # Padding
                            # with zero cannot change a rank inside
                            # refined_count.
                            if refined_count <= 8:
                                sorted_bits = self._sort_boundary_bits(
                                    sorted_bits, lane_idx, 3
                                )
                            elif refined_count <= 16:
                                sorted_bits = self._sort_boundary_bits(
                                    sorted_bits, lane_idx, 4
                                )
                            else:
                                sorted_bits = self._sort_boundary_bits(
                                    sorted_bits, lane_idx, 5
                                )
                            cutoff_bits = cute.arch.shuffle_sync(
                                sorted_bits, refine_rank - 1
                            )
                            if lane_idx == 0:
                                scalars[row_in_group, 0] = cutlass.Int32(
                                    cutoff_bits,
                                )
                        topk_barrier.arrive_and_wait()
                        prefix = self._ordered(
                            cutlass.Uint32(scalars[row_in_group, 0]),
                        )
                    else:
                        # Dense integer buckets use four exact FP32 radix
                        # rounds without the former FP16 prefix shortcut.
                        tie_remaining = original_remaining
                        prefix = cutlass.Uint32(0)
                        for radix_round in cutlass.range_constexpr(4):
                            shift = cutlass.const_expr(24 - radix_round * 8)
                            if cutlass.const_expr(radix_round == 0):
                                prefix_mask = cutlass.Uint32(0)
                            elif cutlass.const_expr(radix_round == 1):
                                prefix_mask = cutlass.Uint32(0xFF000000)
                            elif cutlass.const_expr(radix_round == 2):
                                prefix_mask = cutlass.Uint32(0xFFFF0000)
                            else:
                                prefix_mask = cutlass.Uint32(0xFFFFFF00)
                            for item in cutlass.range_constexpr(
                                self.exact_items_per_thread
                            ):
                                hist_base = thread_in_row * _EXACT_ITEMS
                                histogram_index = hist_base + item
                                exact_histograms[row_in_group, histogram_index] = (
                                    cutlass.Int32(0)
                                )
                            topk_barrier.arrive_and_wait()

                            tie_index = thread_in_row
                            while tie_index < tie_count:
                                packed = tie_candidates[row_in_group, tie_index]
                                bits = cutlass.Uint32((packed >> 32) - 1)
                                ordered = self._ordered(bits)
                                if (ordered & prefix_mask) == prefix:
                                    bucket = cutlass.Int32(
                                        (ordered >> cutlass.Uint32(shift))
                                        & cutlass.Uint32(0xFF)
                                    )
                                    cute.arch.atomic_add(
                                        exact_histograms.iterator
                                        + row_in_group * self.stream_tile
                                        + bucket,
                                        cutlass.Int32(1),
                                        sem="relaxed",
                                        scope="cta",
                                    )
                                tie_index += self.selector_threads_per_row
                            topk_barrier.arrive_and_wait()

                            if warp_in_row == 0:
                                local_total = cutlass.Int32(0)
                                counts = cute.make_rmem_tensor((8,), cutlass.Int32)
                                for item in cutlass.range_constexpr(8):
                                    count = exact_histograms[
                                        row_in_group, lane_idx * 8 + item
                                    ]
                                    counts[item] = count
                                    local_total += count
                                inclusive = self._warp_scan(local_total, lane_idx)
                                lane_base = inclusive - local_total
                                local_prefix = cutlass.Int32(0)
                                for item in cutlass.range_constexpr(8):
                                    count = counts[item]
                                    before = lane_base + local_prefix
                                    after = before + count
                                    if (
                                        before < tie_remaining
                                        and after >= tie_remaining
                                    ):
                                        scalars[row_in_group, 0] = lane_idx * 8 + item
                                        scalars[row_in_group, 1] = (
                                            tie_remaining - before
                                        )
                                    local_prefix += count
                            topk_barrier.arrive_and_wait()
                            bucket = scalars[row_in_group, 0]
                            tie_remaining = scalars[row_in_group, 1]
                            prefix |= cutlass.Uint32(bucket) << cutlass.Uint32(shift)

                # fast_topk keeps the smallest block ids among scores equal to
                # the boundary value: with more of them than remaining slots,
                # keep ids up to the remaining-th smallest.
                id_limit = cutlass.Int32(_NO_ID_LIMIT)
                self._count_boundary_ties(
                    row_in_group,
                    prefix,
                    id_limit,
                    tie_count,
                    tie_candidates,
                    exact_histograms,
                    lane_idx,
                    warp_in_row,
                    topk_barrier,
                )
                high_total = cutlass.Int32(0)
                equal_total = cutlass.Int32(0)
                for selector_warp in cutlass.range_constexpr(
                    self.selector_warps_per_row
                ):
                    high_total += exact_histograms[row_in_group, selector_warp]
                    equal_total += exact_histograms[
                        row_in_group,
                        self.selector_warps_per_row + selector_warp,
                    ]
                need = _TOPK - better_count - high_total
                if equal_total > need:
                    # Every lane has read the counts before the id search
                    # reuses their cells.
                    topk_barrier.arrive_and_wait()
                    id_limit = self._boundary_id_limit(
                        True,
                        exact_histograms,
                        self.stream_tile,
                        row_in_group,
                        prefix,
                        need,
                        tie_count,
                        running_count,
                        score_stage,
                        tile_base,
                        running_values,
                        score_buffers,
                        score_offsets,
                        tie_candidates,
                        scalars,
                        lane_idx,
                        warp_in_row,
                        thread_in_row,
                        topk_barrier,
                    )
                    self._count_boundary_ties(
                        row_in_group,
                        prefix,
                        id_limit,
                        tie_count,
                        tie_candidates,
                        exact_histograms,
                        lane_idx,
                        warp_in_row,
                        topk_barrier,
                    )

                high_base = better_count
                equal_base = better_count
                for selector_warp in cutlass.range_constexpr(
                    self.selector_warps_per_row
                ):
                    equal_base += exact_histograms[row_in_group, selector_warp]
                    if selector_warp < warp_in_row:
                        high_base += exact_histograms[
                            row_in_group,
                            selector_warp,
                        ]
                        equal_base += exact_histograms[
                            row_in_group,
                            self.selector_warps_per_row + selector_warp,
                        ]
                high_offset = cutlass.Int32(0)
                equal_offset = cutlass.Int32(0)
                lower_lane_mask = cutlass.Uint32(0)
                if lane_idx > 0:
                    lower_lane_mask = (
                        cutlass.Uint32(1) << cutlass.Uint32(lane_idx)
                    ) - cutlass.Uint32(1)
                candidate_base = warp_in_row * 32
                while candidate_base < tie_count:
                    tie_index = candidate_base + lane_idx
                    active = tie_index < tie_count
                    packed = cutlass.Int64(0)
                    ordered = cutlass.Uint32(0)
                    block_id = cutlass.Int32(-1)
                    if active:
                        packed = tie_candidates[row_in_group, tie_index]
                        bits = cutlass.Uint32((packed >> 32) - 1)
                        ordered = self._ordered(bits)
                        block_id = cutlass.Int32(packed & cutlass.Int64(0xFFFFFFFF))
                    high = active and ordered < prefix
                    equal = active and ordered == prefix and block_id <= id_limit
                    high_mask = cute.arch.vote_ballot_sync(high)
                    equal_mask = cute.arch.vote_ballot_sync(equal)
                    high_rank = cutlass.Int32(
                        cute.arch.popc(
                            cutlass.Int32(high_mask & lower_lane_mask),
                        )
                    )
                    equal_rank = cutlass.Int32(
                        cute.arch.popc(
                            cutlass.Int32(equal_mask & lower_lane_mask),
                        )
                    )
                    if high:
                        position = high_base + high_offset + high_rank
                        if position < _TOPK:
                            compacted_row[position] = packed
                    if equal:
                        position = equal_base + equal_offset + equal_rank
                        if position < _TOPK:
                            compacted_row[position] = packed
                    high_offset += cutlass.Int32(
                        cute.arch.popc(cutlass.Int32(high_mask))
                    )
                    equal_offset += cutlass.Int32(
                        cute.arch.popc(cutlass.Int32(equal_mask))
                    )
                    candidate_base += self.selector_threads_per_row
                topk_barrier.arrive_and_wait()
            else:
                prefix = self._select_tile_full(
                    row_in_group,
                    score_stage,
                    tile_base,
                    tile_valid,
                    running_count,
                    running_values,
                    score_buffers,
                    score_offsets,
                    fallback_histograms,
                    scalars,
                    compacted_row,
                    lane_idx,
                    warp_in_row,
                    thread_in_row,
                    topk_barrier,
                )

            # Encode score bits + 1; zero means no complete running set exists.
            # Once 512 entries meet a cutoff, equal future scores are
            # dispensable:
            # the contract accepts any 512 indices at the exact score boundary.
            # A stale cutoff remains conservative and only keeps extra
            # candidates.
            if thread_in_row == 0 and candidate_count >= _TOPK:
                cute.arch.atomic_max(
                    scalars.iterator + row_in_group * 7 + 6,
                    cutlass.Int32(self._ordered(prefix)) + 1,
                    sem="relaxed",
                    scope="cta",
                )

        for item in cutlass.range_constexpr(
            cute.ceil_div(_RUNNING_CAPACITY, self.selector_threads_per_row)
        ):
            index = thread_in_row + item * self.selector_threads_per_row
            value = cutlass.Int64(0)
            if index < next_count:
                if cutlass.const_expr(
                    item < _TOPK // self.selector_threads_per_row,
                ):
                    value = compacted_row[index]
                else:
                    value = tie_candidates[row_in_group, index - _TOPK]
            running_values[item] = value
        if deferred:
            # Finish every overflow read before clearing the reused histogram.
            topk_barrier.arrive_and_wait()
        # Clear in coalesced four-word vectors rather than stride-eight
        # vectors, preserving complete coverage without shared bank conflicts.
        if not is_last:
            for item in cutlass.range_constexpr(
                self.histogram_items_per_thread,
            ):
                coarse_histograms[
                    row_in_group,
                    thread_in_row * _EXACT_ITEMS
                    + (item // 4) * (self.selector_threads_per_row * 4)
                    + item % 4,
                ] = cutlass.Int32(0)
            topk_barrier.arrive_and_wait()

        return next_count

    @cute.jit
    def _allocate_storage(
        self,
        smem_layout_k: cute.ComposedLayout,
        smem_layout_q: cute.ComposedLayout,
    ):
        """Allocate buffers once, outside request-group branches."""
        smem = utils.SmemAllocator()
        tmem_ptr_smem = smem.allocate_array(cutlass.Int32)
        k_pipeline_ptr = smem.allocate_array(cutlass.Int64, self.k_stages * 2)
        acc_pipeline_ptr = smem.allocate_array(cutlass.Int64, _ACC_STAGES * 2)
        score_pipeline_ptr = smem.allocate_array(
            cutlass.Int64,
            _SCORE_STAGES * 4,
        )
        sK = smem.allocate_tensor(
            self.elem_dtype, smem_layout_k.outer, 1024, smem_layout_k.inner
        )
        sQ = smem.allocate_tensor(
            self.elem_dtype, smem_layout_q.outer, 128, smem_layout_q.inner
        )
        score_buffers = smem.allocate_tensor(
            cutlass.Float32,
            cute.make_layout(
                (_SCORE_STAGES, self.query_group, self.stream_tile),
                stride=(
                    self.query_group * self.stream_tile,
                    self.stream_tile,
                    1,
                ),
            ),
            128,
        )
        score_offsets = smem.allocate_tensor(
            cutlass.Uint16,
            cute.make_layout(
                (_SCORE_STAGES, self.query_group, self.stream_tile),
                stride=(
                    self.query_group * self.stream_tile,
                    self.stream_tile,
                    1,
                ),
            ),
            128,
        )
        # Two row counts share a native 32-bit counter; both fit in 16 bits.
        score_counts = smem.allocate_tensor(
            cutlass.Uint32,
            cute.make_layout(
                (_SCORE_STAGES, self.query_group // 2),
                stride=(self.query_group // 2, 1),
            ),
            16,
        )
        score_last = smem.allocate_tensor(
            cutlass.Int32,
            cute.make_layout((2, _SCORE_STAGES), stride=(_SCORE_STAGES, 1)),
            16,
        )
        coarse_histograms = smem.allocate_tensor(
            cutlass.Int32,
            cute.make_layout((self.query_group, 512), stride=(512, 1)),
            128,
        )
        # Dedicated compaction scratch is disjoint from the live K stage.
        running_scratch = smem.allocate_tensor(
            cutlass.Int64,
            cute.make_layout((self.query_group, _TOPK), stride=(_TOPK, 1)),
            128,
        )
        scalars = smem.allocate_tensor(
            cutlass.Int32,
            cute.make_layout((self.query_group, 7), stride=(7, 1)),
            16,
        )
        row_completes = smem.allocate_tensor(
            cutlass.Int32,
            cute.make_layout((self.query_group,), stride=(1,)),
            16,
        )
        window_flags = smem.allocate_tensor(cutlass.Int32, cute.make_layout((16,)), 16)
        return _SharedStorage(
            tmem_ptr_smem,
            k_pipeline_ptr,
            acc_pipeline_ptr,
            score_pipeline_ptr,
            sK,
            sQ,
            score_buffers,
            score_offsets,
            score_counts,
            score_last,
            coarse_histograms,
            running_scratch,
            scalars,
            row_completes,
            window_flags,
        )

    @cute.kernel
    def _kernel(
        self,
        tiled_mma: cute.TiledMma,
        load_mma: cute.TiledMma,
        smem_layout_k: cute.ComposedLayout,
        smem_layout_q: cute.ComposedLayout,
        k_tma_atom: cute.CopyAtom,
        k_tma_tensor: cute.Tensor,
        k_page_layout: cute.ComposedLayout,
        query: cute.Tensor,
        keys: cute.Tensor,
        request_indices: cute.Tensor,
        complete_blocks: cute.Tensor,
        selected: cute.Tensor,
        debug_out: cute.Tensor,
        row_map: cute.Tensor,
        capacity: cutlass.Int32,
        q_stride_row: cutlass.Int32,
        q_stride_head: cutlass.Int32,
        queries_per_request: cutlass.Int32,
    ):
        block_idx, _, _ = cute.arch.block_idx()
        # All request segments share this CTA's shared storage and TMEM.
        storage = self._allocate_storage(smem_layout_k, smem_layout_q)
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(tidx // 32)
        if warp_idx == self.mma_warp:
            cute.arch.alloc_tmem(self.mma_n * _ACC_STAGES, storage.tmem_ptr_smem)
        if cutlass.const_expr(
            self.enable_pdl and self.group_layout == "ragged",
        ):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.skip_empty):
            # This CTA's windows are block_idx + i * grid; 64 at a time, 16 warps ballot one row each
            # per lane (four windows per warp) into window_flags, then only flagged windows run.
            grid_x, _, _ = cute.arch.grid_dim()
            lane = cute.arch.lane_idx()
            num_windows = cutlass.Int32(cute.ceil_div(query.shape[0], self.query_group))
            if cutlass.const_expr(self.count_slot):
                flagged_rows = cute.make_tensor(complete_blocks.iterator + query.shape[0], cute.make_layout((1,)))[0]
                if cutlass.const_expr(self.compact):
                    flagged_rows = cutlass.min(flagged_rows, query.shape[0])
                    num_windows = (flagged_rows + self.query_group - 1) // self.query_group
                else:
                    if flagged_rows == 0:
                        num_windows = cutlass.Int32(0)
            n_mine = cutlass.Int32(0)
            if block_idx < num_windows:
                n_mine = (num_windows - block_idx + grid_x - 1) // grid_x
            chunk = cutlass.Int32(0)
            while chunk < n_mine:
                if warp_idx < 16:
                    i = chunk + warp_idx * 4 + lane // self.query_group
                    flag = cutlass.Boolean(False)
                    if i < n_mine:
                        r = (block_idx + i * grid_x) * self.query_group + lane % self.query_group
                        if r < query.shape[0]:
                            if complete_blocks[r] > 0:
                                flag = cutlass.Boolean(True)
                    ballot = cute.arch.vote_ballot_sync(flag)
                    if lane == 0:
                        storage.window_flags[warp_idx] = cutlass.Int32(ballot)
                cute.arch.sync_threads()
                for k in cutlass.range(64):
                    i = chunk + k
                    flagged = cutlass.Int32(0)
                    if i < n_mine:
                        word = cutlass.Uint32(storage.window_flags[k // 4])
                        flagged = cutlass.Int32((word >> cutlass.Uint32((k % 4) * self.query_group)) & cutlass.Uint32(0xFF))
                    window = block_idx + i * grid_x
                    row_base = window * self.query_group
                    end = cutlass.min(query.shape[0], row_base + self.query_group)
                    if flagged != 0:
                        while row_base < end:
                            start, valid_rows = self._query_group(
                                request_indices, query.shape[0], queries_per_request, row_base
                            )
                            self._run_group(
                                tiled_mma,
                                load_mma,
                                smem_layout_k,
                                smem_layout_q,
                                k_tma_atom,
                                k_tma_tensor,
                                k_page_layout,
                                query,
                                keys,
                                request_indices,
                                complete_blocks,
                                selected,
                                debug_out,
                                row_map,
                                capacity,
                                q_stride_row,
                                q_stride_head,
                                row_base,
                                valid_rows,
                                storage,
                            )
                            row_base += valid_rows
                            cute.arch.sync_threads()
                cute.arch.sync_threads()
                chunk += 64
        elif cutlass.const_expr(self.group_layout == "ragged"):
            row_base = block_idx * self.query_group
            end = cutlass.min(query.shape[0], row_base + self.query_group)
            _, first_valid = self._query_group(
                request_indices, query.shape[0], queries_per_request, row_base
            )
            # Most dense eight-row windows belong to one request. Keep their
            # common
            # invocation outside the ownership loop so the compiler sees its
            # fixed row base and complete query validity.
            if first_valid == self.query_group:
                self._run_group(
                    tiled_mma,
                    load_mma,
                    smem_layout_k,
                    smem_layout_q,
                    k_tma_atom,
                    k_tma_tensor,
                    k_page_layout,
                    query,
                    keys,
                    request_indices,
                    complete_blocks,
                    selected,
                    debug_out,
                    row_map,
                    capacity,
                    q_stride_row,
                    q_stride_head,
                    row_base,
                    cutlass.Int32(self.query_group),
                    storage,
                )
            else:
                while row_base < end:
                    start, valid_rows = self._query_group(
                        request_indices,
                        query.shape[0],
                        queries_per_request,
                        row_base,
                    )
                    self._run_group(
                        tiled_mma,
                        load_mma,
                        smem_layout_k,
                        smem_layout_q,
                        k_tma_atom,
                        k_tma_tensor,
                        k_page_layout,
                        query,
                        keys,
                        request_indices,
                        complete_blocks,
                        selected,
                        debug_out,
                        row_map,
                        capacity,
                        q_stride_row,
                        q_stride_head,
                        row_base,
                        valid_rows,
                        storage,
                    )
                    row_base += valid_rows
                    if row_base < end:
                        # Every reader must finish before another request reuses
                        # this CTA's shared buffers and pipeline barriers.
                        cute.arch.sync_threads()
        else:
            row_base, valid_rows = self._query_group(
                request_indices, query.shape[0], queries_per_request, block_idx
            )
            if valid_rows > 0:
                self._run_group(
                    tiled_mma,
                    load_mma,
                    smem_layout_k,
                    smem_layout_q,
                    k_tma_atom,
                    k_tma_tensor,
                    k_page_layout,
                    query,
                    keys,
                    request_indices,
                    complete_blocks,
                    selected,
                    debug_out,
                    row_map,
                    capacity,
                    q_stride_row,
                    q_stride_head,
                    row_base,
                    valid_rows,
                    storage,
                )

        # Relinquishing the permit forbids any later allocation by this CTA.
        # Each group's MMA tail has already waited for its final TMEM readers.
        if warp_idx == self.mma_warp:
            tmem_ptr = cute.arch.retrieve_tmem_ptr(
                cutlass.Int32, 16, storage.tmem_ptr_smem
            )
            cute.arch.relinquish_tmem_alloc_permit()
            cute.arch.dealloc_tmem(tmem_ptr, self.mma_n * _ACC_STAGES)

    @cute.jit
    def _run_group(
        self,
        tiled_mma: cute.TiledMma,
        load_mma: cute.TiledMma,
        smem_layout_k: cute.ComposedLayout,
        smem_layout_q: cute.ComposedLayout,
        k_tma_atom: cute.CopyAtom,
        k_tma_tensor: cute.Tensor,
        k_page_layout: cute.ComposedLayout,
        query: cute.Tensor,
        keys: cute.Tensor,
        request_indices: cute.Tensor,
        complete_blocks: cute.Tensor,
        selected: cute.Tensor,
        debug_out: cute.Tensor,
        row_map: cute.Tensor,
        capacity: cutlass.Int32,
        q_stride_row: cutlass.Int32,
        q_stride_head: cutlass.Int32,
        row_base: cutlass.Int32,
        valid_rows: cutlass.Int32,
        storage: _SharedStorage,
    ):
        tmem_ptr_smem = storage.tmem_ptr_smem
        k_pipeline_ptr = storage.k_pipeline_ptr
        acc_pipeline_ptr = storage.acc_pipeline_ptr
        score_pipeline_ptr = storage.score_pipeline_ptr
        sK = storage.keys
        sQ = storage.queries
        score_buffers = storage.score_buffers
        score_offsets = storage.score_offsets
        score_counts = storage.score_counts
        score_last = storage.score_last
        coarse_histograms = storage.coarse_histograms
        running_scratch = storage.running_scratch
        scalars = storage.scalars
        row_completes = storage.row_completes
        # The sharded coarse histogram is dead before tie compaction. Reuse its
        # 16 KiB storage for 256 packed int64 ties per row. Exact and fallback
        # radix scratch remain row-private so rows can choose compact versus
        # full refinement independently.
        tie_candidates = cute.make_tensor(
            cute.recast_ptr(coarse_histograms.iterator, dtype=cutlass.Int64),
            cute.make_layout((self.query_group, 256), stride=(256, 1)),
        )
        fallback_histograms = cute.make_tensor(
            coarse_histograms.iterator,
            cute.make_layout((self.query_group, 256), stride=(512, 1)),
        )
        tidx, _, _ = cute.arch.thread_idx()
        block_idx, _, _ = cute.arch.block_idx()
        lane_idx = cute.arch.lane_idx()
        warp_idx = cute.arch.make_warp_uniform(tidx // 32)
        warpgroup_idx = cute.arch.make_warp_uniform(tidx // 128)
        warpgroup_tidx = tidx % 128
        # Preserve the aligned row arithmetic through the grouped helper.
        if cutlass.const_expr(self.group_layout == "aligned"):
            row_base = block_idx * self.query_group
        num_blocks = capacity

        k_producer, k_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.k_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            tx_count=self.stage_bytes,
            barrier_storage=k_pipeline_ptr,
            defer_sync=True,
        ).make_participants()
        acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=_ACC_STAGES,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                256,
            ),
            barrier_storage=acc_pipeline_ptr,
            defer_sync=True,
        ).make_participants()
        # Each producer warpgroup and its query rows share one queue.
        # Copy and MMA warps do not participate in either score queue.
        score_half = cutlass.Int32(0)
        if warp_idx < _K_COPY_FIRST_WARP:
            score_half = warpgroup_idx
        elif warp_idx >= self.topk_first_warp:
            score_half = (warp_idx - self.topk_first_warp) // (
                (self.query_group // 2) * self.selector_warps_per_row
            )
        score_barriers = score_pipeline_ptr + score_half * (_SCORE_STAGES * 2)
        score_producer, score_consumer = pipeline.PipelineAsync.create(
            num_stages=_SCORE_STAGES,
            producer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                128,
            ),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                (self.query_group // 2) * self.selector_threads_per_row,
            ),
            barrier_storage=score_barriers,
            defer_sync=True,
        ).make_participants()

        # PipelineAsync initializes only the half selected by warp 0.
        # Initialize the other half before the common fence and CTA sync.
        if warp_idx == 0:
            with cute.arch.elect_one():
                for stage in cutlass.range_constexpr(_SCORE_STAGES):
                    cute.arch.mbarrier_init(
                        score_pipeline_ptr + _SCORE_STAGES * 2 + stage, 128
                    )
                    cute.arch.mbarrier_init(
                        score_pipeline_ptr + _SCORE_STAGES * 3 + stage,
                        (self.query_group // 2) * self.selector_threads_per_row,
                    )

        cute.arch.mbarrier_init_fence()

        # Producers may release us before publishing Q or the row frontiers.
        # Wait before either read, including the asynchronous Q copy.
        if cutlass.const_expr(
            self.enable_pdl and self.group_layout != "ragged",
        ):
            cute.arch.griddepcontrol_wait()

        if (
            warp_idx >= _K_COPY_FIRST_WARP
            and warp_idx < _K_COPY_FIRST_WARP + _K_COPY_WARPS
        ):
            q_base_addr = cute.recast_ptr(
                sQ.iterator,
                dtype=self.elem_dtype,
            ).toint()
            for iteration in cutlass.range_constexpr(
                self.query_copy_iterations,
            ):
                copy_thread = tidx - _K_COPY_FIRST_WARP * 32
                vector = copy_thread + iteration * _K_COPY_THREADS
                q_head = vector // self.vectors_per_head
                col = (vector - q_head * self.vectors_per_head) * (16 // self.elem_bytes)
                q_row = q_head // _HEADS
                head = q_head - q_row * _HEADS
                source_row = row_base + q_row
                if cutlass.const_expr(self.compact):
                    source_row = row_map[cutlass.min(source_row, query.shape[0] - 1)]
                # Runtime strides scale in int64; the in-row column stays int32.
                source = (
                    query.iterator
                    + cutlass.Int64(source_row) * q_stride_row
                    + cutlass.Int64(head) * q_stride_head
                    + col
                )
                head_offset = q_head * 128 + (col % self.band_cols) * self.elem_bytes
                logical_byte = head_offset + (col // self.band_cols) * self.query_band_bytes
                logical_address = q_base_addr + logical_byte
                swizzle_bits = (logical_address >> 3) & 0x70
                swizzled_address = logical_address ^ swizzle_bits
                destination = cute.make_ptr(
                    self.elem_dtype,
                    swizzled_address,
                    cute.AddressSpace.smem,
                    assumed_align=16,
                )
                self._copy_query(destination, source, q_row, valid_rows)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.fence_view_async_shared()

        # Initialize the first tile's coarse histograms before the epilogue can
        # publish scores into them. The existing CTA synchronization also
        # protects the query copy, so this adds no new barrier.
        if warp_idx >= self.topk_first_warp and warp_idx < self.selector_end_warp:
            consumer_warp = warp_idx - self.topk_first_warp
            row_in_group = consumer_warp // self.selector_warps_per_row
            warp_in_row = consumer_warp % self.selector_warps_per_row
            thread_in_row = warp_in_row * 32 + lane_idx
            if row_in_group < self.query_group:
                for item in cutlass.range_constexpr(
                    self.histogram_items_per_thread,
                ):
                    coarse_histograms[
                        row_in_group,
                        thread_in_row * _EXACT_ITEMS
                        + (item // 4) * (self.selector_threads_per_row * 4)
                        + item % 4,
                    ] = cutlass.Int32(0)
                if thread_in_row == 0:
                    for item in cutlass.range_constexpr(7):
                        scalars[row_in_group, item] = cutlass.Int32(0)
                    row_complete = self._row_complete(
                        complete_blocks, row_base, row_in_group, valid_rows
                    )
                    if row_complete > num_blocks:
                        row_complete = cutlass.Int32(num_blocks)
                    row_completes[row_in_group] = row_complete
        cute.arch.sync_threads()

        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_launch_dependents()

        request = request_indices[row_base]
        group_complete = cutlass.Int32(0)
        for query_row in cutlass.range_constexpr(self.query_group):
            # Selectors published these clamped frontiers before the CTA
            # barrier.
            count = row_completes[query_row]
            # Every valid key is already selected when the row fits top-k.
            # Its scores cannot affect output, including in a mixed group.
            if count > _TOPK and count > group_complete:
                group_complete = count
        if group_complete > num_blocks:
            group_complete = cutlass.Int32(num_blocks)
        num_subtiles = cute.ceil_div(group_complete, _MMA_M)

        thr_mma = tiled_mma.get_slice(0)
        k_fragment = thr_mma.make_fragment_A(sK)
        q_desc = thr_mma.make_fragment_B(sQ)
        acc_shape = tiled_mma.partition_shape_C(
            (_MMA_M, self.mma_n, _ACC_STAGES),
        )
        acc_fragment = thr_mma.make_fragment_C(acc_shape)
        tmem_ptr = cute.arch.retrieve_tmem_ptr(cutlass.Int32, 16, tmem_ptr_smem)
        tAcc = cute.make_tensor(
            cute.recast_ptr(tmem_ptr, dtype=cutlass.Float32),
            acc_fragment.layout,
        )
        k_base_addr = cute.recast_ptr(
            sK.iterator,
            dtype=self.elem_dtype,
        ).toint()

        if warp_idx == _K_COPY_FIRST_WARP:
            # request_indices carries the request's first slot in the packed
            # key buffer: logical block b is key row request + b. TMA zero-fills
            # rows past the buffer; rows past a frontier are never kept.
            k_rows = cute.domain_offset((request, 0), k_tma_tensor)
            for tile_idx in cutlass.range(num_subtiles):
                k_handle = k_producer.acquire_and_advance()
                # Two 64-key halves, each split into the two 64-feature bands
                # of the existing MMA swizzle. All four transactions complete
                # the stage barrier; the next slot can be issued independently.
                # (fp8: one 128-byte band per row, so two transactions.)
                for row_half in cutlass.range_constexpr(2):
                    for dim_half in cutlass.range_constexpr(self.dim_bands):
                        address = (
                            k_base_addr
                            + k_handle.index * self.stage_bytes
                            + row_half * 8192
                            + dim_half * 16384
                        )
                        pointer = cute.make_ptr(
                            self.elem_dtype,
                            address,
                            cute.AddressSpace.smem,
                            assumed_align=128,
                        )
                        destination = cute.make_tensor(pointer, k_page_layout)
                        source = cute.local_tile(
                            k_rows,
                            (64, self.band_cols),
                            (tile_idx * 2 + row_half, dim_half),
                        )
                        tS, tG = cpasync.tma_partition(
                            k_tma_atom,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(destination, 0, 2),
                            cute.group_modes(source, 0, 2),
                        )
                        cute.copy(
                            k_tma_atom,
                            tG,
                            tS,
                            tma_bar_ptr=k_handle.barrier,
                        )

        elif warp_idx == self.mma_warp:
            for tile_idx in cutlass.range(num_subtiles):
                k_handle = k_consumer.wait_and_advance()
                # TMA writes and UMMA reads K through the same async proxy.
                # The full barrier completes TMA; the pipeline release below
                # waits for the final MMA reader before reusing the K slot.
                # Q's initialization proxy fence remains before this loop.
                acc_handle = acc_producer.acquire_and_advance()
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for mma_k in cutlass.range_constexpr(
                    cute.size(k_fragment, mode=[2]),
                ):
                    cute.gemm(
                        tiled_mma,
                        tAcc[None, None, None, acc_handle.index],
                        k_fragment[None, None, mma_k, k_handle.index],
                        q_desc[None, None, mma_k, 0],
                        tAcc[None, None, None, acc_handle.index],
                    )
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                acc_handle.commit()
                k_handle.release()
            acc_producer.tail()

        elif warpgroup_idx < 2:
            query_half = warpgroup_idx
            load_slice = load_mma.get_slice(0)
            load_fragment = load_slice.make_fragment_C(
                load_mma.partition_shape_C(
                    (_MMA_M, self.mma_n // 2, _ACC_STAGES),
                )
            )
            half_layout = cute.make_layout(
                load_fragment.layout.shape,
                stride=(
                    load_fragment.layout.stride[0],
                    load_fragment.layout.stride[1],
                    load_fragment.layout.stride[2],
                    self.mma_n,
                ),
            )
            half_acc = cute.make_tensor(
                tAcc.iterator + query_half * (self.mma_n // 2), half_layout
            )
            tmem_atom = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(tcgen05.Repetition(self.mma_n // 2)),
                cutlass.Float32,
            )
            tmem_copy = tcgen05.make_tmem_copy(
                tmem_atom,
                half_acc[None, None, None, 0],
            )
            thread_copy = tmem_copy.get_slice(warpgroup_tidx)
            tSrc = thread_copy.partition_S(half_acc)
            identity = cute.make_identity_tensor((_MMA_M, self.mma_n // 2))
            tCoord = thread_copy.partition_D(load_slice.partition_C(identity))
            register_scores = cute.make_rmem_tensor(
                tCoord.shape,
                cutlass.Float32,
            )
            # Frontiers are fixed for this invocation after the common CTA
            # initialization; histogram/count atomics do not change them.
            producer_frontiers = cute.make_rmem_tensor(
                (self.query_group // 2,), cutlass.Int32
            )
            for query_row in cutlass.range_constexpr(self.query_group // 2):
                frontier = row_completes[
                    query_half * (self.query_group // 2) + query_row
                ]
                if frontier <= _TOPK:
                    frontier = cutlass.Int32(0)
                producer_frontiers[query_row] = frontier
            subtile = cutlass.Int32(0)
            while subtile < num_subtiles:
                score_handle = score_producer.acquire_and_advance()
                # Compact offsets are local to a 64K window. A score stage
                # cannot span windows, even when cutoff filtering keeps few.
                stage_base = (subtile * _MMA_M) & cutlass.Int32(-65536)
                cutoff_bits = cute.make_rmem_tensor(
                    (self.query_group // 2,),
                    cutlass.Int32,
                )
                for query_row in cutlass.range_constexpr(self.query_group // 2):
                    # Cutoffs only increase and always bound a complete top-k.
                    # Each lane may safely use either concurrent version;the
                    # cutoff does not publish payloads through this load.
                    cutoff_bits[query_row] = _load_shared_cutoff(
                        scalars.iterator
                        + (query_half * (self.query_group // 2) + query_row) * 7
                        + 6
                    )
                if warpgroup_tidx == 0:
                    for pair in cutlass.range_constexpr(self.query_group // 4):
                        score_counts[
                            score_handle.index,
                            query_half * (self.query_group // 4) + pair,
                        ] = cutlass.Uint32(0)
                pipeline.NamedBarrier(
                    barrier_id=11 + query_half, num_threads=128
                ).arrive_and_wait()
                unchecked_subtiles = cutlass.Int32(0)
                warp_row_counts = cute.make_rmem_tensor(
                    (self.query_group // 2,), cutlass.Int32
                )
                warp_row_counts.fill(cutlass.Int32(0))
                flush = cutlass.Boolean(False)
                # Initial subtiles fit below the flush threshold without
                # a cross-warp capacity check. The release/acquire score queue
                # publishes all writes, including a short or window-ending
                # stage. Subsequent checks establish another safe interval.
                for scan_part in cutlass.range_constexpr(2):
                    part_end = num_subtiles
                    if cutlass.const_expr(scan_part == 0):
                        part_end = cutlass.min(
                            num_subtiles,
                            subtile + (self.stream_tile - _MMA_M) // _MMA_M,
                        )
                    while subtile < part_end and not flush:
                        acc_handle = acc_consumer.wait_and_advance()
                        cute.copy(
                            tmem_copy,
                            tSrc[None, None, None, None, acc_handle.index],
                            register_scores,
                        )
                        cute.arch.fence_view_async_tmem_load()
                        row_scores = cute.make_rmem_tensor(
                            (self.query_group // 2,), cutlass.Float32
                        )
                        # TMEM provides all four heads in order for each query.
                        # Pair independent queries without changing either chain
                        # of FP32 additions or the treatment of nonpositive
                        # heads.
                        for pair in cutlass.range_constexpr(self.query_group // 4):
                            base = cutlass.const_expr(pair * 2 * _HEADS)
                            packed = _paired_head_sum(
                                register_scores[base],
                                register_scores[base + 1],
                                register_scores[base + 2],
                                register_scores[base + 3],
                                register_scores[base + 4],
                                register_scores[base + 5],
                                register_scores[base + 6],
                                register_scores[base + 7],
                            )
                            first_bits = cutlass.Uint32(packed)
                            second_bits = cutlass.Uint32(
                                packed >> cutlass.Uint64(32),
                            )
                            row_scores[pair * 2] = cutlass.Float32(
                                _llvm.bitcast(
                                    cutlass.Float32.mlir_type,
                                    first_bits.ir_value(),
                                )
                            )
                            row_scores[pair * 2 + 1] = cutlass.Float32(
                                _llvm.bitcast(
                                    cutlass.Float32.mlir_type,
                                    second_bits.ir_value(),
                                )
                            )
                        key_row = tCoord[0][0]
                        logical_block = subtile * _MMA_M + key_row
                        if cutlass.const_expr(self.debug_scores):
                            for query_row in cutlass.range_constexpr(
                                self.query_group // 2
                            ):
                                if logical_block < producer_frontiers[query_row]:
                                    debug_out[
                                        row_base
                                        + query_half * (self.query_group // 2)
                                        + query_row,
                                        logical_block,
                                    ] = row_scores[query_row]
                        lower_mask = (
                            cutlass.Uint32(1)
                            << cutlass.Uint32(
                                lane_idx,
                            )
                        ) - 1
                        for pair in cutlass.range_constexpr(self.query_group // 4):
                            first_row = cutlass.const_expr(pair * 2)
                            second_row = cutlass.const_expr(pair * 2 + 1)
                            first_keep = logical_block < producer_frontiers[
                                first_row
                            ] and self._score_above_cutoff(
                                row_scores[first_row], cutoff_bits[first_row]
                            )
                            second_keep = logical_block < producer_frontiers[
                                second_row
                            ] and self._score_above_cutoff(
                                row_scores[second_row], cutoff_bits[second_row]
                            )
                            first_mask = cute.arch.vote_ballot_sync(first_keep)
                            second_mask = cute.arch.vote_ballot_sync(
                                second_keep,
                            )
                            first_count = cutlass.Int32(
                                cute.arch.popc(first_mask),
                            )
                            second_count = cutlass.Int32(
                                cute.arch.popc(second_mask),
                            )
                            previous = self._reserve_score_pair(
                                score_counts.iterator
                                + score_handle.index * (self.query_group // 2)
                                + query_half * (self.query_group // 4)
                                + pair,
                                first_count,
                                second_count,
                                lane_idx,
                            )
                            warp_row_counts[pair * 2] += first_count
                            warp_row_counts[pair * 2 + 1] += second_count
                            for member in cutlass.range_constexpr(2):
                                query_row = cutlass.const_expr(
                                    pair * 2 + member,
                                )
                                if cutlass.const_expr(member == 0):
                                    keep = first_keep
                                    mask = first_mask
                                    count = first_count
                                else:
                                    keep = second_keep
                                    mask = second_mask
                                    count = second_count
                                rank = cutlass.Int32(
                                    cute.arch.popc(mask & lower_mask),
                                )
                                if keep:
                                    compact_base = cutlass.Int32(
                                        (
                                            previous
                                            >> cutlass.Uint32(
                                                member * 16,
                                            )
                                        )
                                        & cutlass.Uint32(0xFFFF)
                                    )
                                    position = compact_base + rank
                                    score_buffers[
                                        score_handle.index,
                                        query_half * (self.query_group // 2)
                                        + query_row,
                                        position,
                                    ] = row_scores[query_row]
                                    score_offsets[
                                        score_handle.index,
                                        query_half * (self.query_group // 2)
                                        + query_row,
                                        position,
                                    ] = cutlass.Uint16(logical_block)
                        acc_handle.release()
                        subtile += 1
                        group_flush = cutlass.Boolean(False)
                        if cutlass.const_expr(scan_part == 1):
                            if unchecked_subtiles == 0:
                                local_max = cutlass.Int32(0)
                                for query_row in cutlass.range_constexpr(
                                    self.query_group // 2
                                ):
                                    local_max = cutlass.max(
                                        local_max, warp_row_counts[query_row]
                                    )
                                # A row's count is at most the sum of the
                                # per-warp row maxima. Round each maximum up;
                                # the vote sum gives every warp the same bound.
                                units = (
                                    local_max + self.producer_count_unit - 1
                                ) // self.producer_count_unit
                                upper_bound = (
                                    _producer_count(
                                        cutlass.Int32(lane_idx < units),
                                        cutlass.Int32(13) + query_half,
                                    )
                                    * self.producer_count_unit
                                )
                                group_flush = upper_bound > self.stream_tile - _MMA_M
                                if not group_flush:
                                    # Each further subtile adds at most 128
                                    # entries to a row, regardless of filtering.
                                    unchecked_subtiles = (
                                        self.stream_tile - _MMA_M - upper_bound
                                    ) // _MMA_M
                            else:
                                unchecked_subtiles -= 1
                        # Both parts must end at the same 64K logical-ID
                        # boundary.
                        window_ends = subtile % (65536 // _MMA_M) == 0
                        flush = group_flush or window_ends
                if warpgroup_tidx == 0:
                    # Low bit marks the last stage; remaining bits hold its
                    # base.
                    score_last[score_half, score_handle.index] = (
                        stage_base | cutlass.Int32(subtile >= num_subtiles)
                    )
                score_handle.commit()
            score_producer.tail()

        elif warp_idx >= self.topk_first_warp and warp_idx < self.selector_end_warp:
            consumer_warp = warp_idx - self.topk_first_warp
            row_in_group = consumer_warp // self.selector_warps_per_row
            warp_in_row = consumer_warp % self.selector_warps_per_row
            thread_in_row = warp_in_row * 32 + lane_idx
            if row_in_group < self.query_group:
                topk_barrier = pipeline.NamedBarrier(
                    barrier_id=row_in_group + 2,
                    num_threads=self.selector_threads_per_row,
                )
                row = row_base + row_in_group
                complete = row_completes[row_in_group]
                out_row = row
                if cutlass.const_expr(self.compact):
                    out_row = row_map[cutlass.min(row, selected.shape[0] - 1)]
                selected_row = selected[out_row, None]
                running_values = cute.make_rmem_tensor(
                    (
                        cute.ceil_div(
                            _RUNNING_CAPACITY,
                            self.selector_threads_per_row,
                        ),
                    ),
                    cutlass.Int64,
                )
                # Nine full-width slots per thread cover the 528-entry carry;
                # the last 48 physical slots remain inactive.
                for item in cutlass.range_constexpr(
                    cute.ceil_div(
                        _RUNNING_CAPACITY,
                        self.selector_threads_per_row,
                    )
                ):
                    running_values[item] = cutlass.Int64(0)
                running_count = cutlass.Int32(0)
                has_more = group_complete > 0
                while has_more:
                    score_handle = score_consumer.wait_and_advance()
                    exact_histograms = cute.make_tensor(
                        cute.recast_ptr(
                            score_buffers[
                                score_handle.index,
                                None,
                                None,
                            ].iterator,
                            dtype=cutlass.Int32,
                        ),
                        cute.make_layout(
                            (self.query_group, 256),
                            stride=(self.stream_tile, 1),
                        ),
                    )
                    stage_info = score_last[score_half, score_handle.index]
                    tile_base = stage_info & cutlass.Int32(-2)
                    is_last = (stage_info & cutlass.Int32(1)) != 0
                    packed_count = score_counts[
                        score_handle.index,
                        row_in_group // 2,
                    ]
                    tile_valid = cutlass.Int32(
                        (
                            packed_count
                            >> cutlass.Uint32(
                                (row_in_group % 2) * 16,
                            )
                        )
                        & cutlass.Uint32(0xFFFF)
                    )

                    do_select = complete > _TOPK and (
                        tile_valid > 0 or (is_last and running_count > _TOPK)
                    )
                    if do_select:
                        compacted_row = running_scratch[row_in_group, None]
                        running_count = self._select_tile(
                            row_in_group,
                            score_handle.index,
                            tile_base,
                            tile_valid,
                            running_count,
                            running_values,
                            score_buffers,
                            score_offsets,
                            coarse_histograms,
                            exact_histograms,
                            fallback_histograms,
                            scalars,
                            tie_candidates,
                            compacted_row,
                            lane_idx,
                            warp_in_row,
                            thread_in_row,
                            topk_barrier,
                            is_last,
                        )
                    has_more = not is_last
                    score_handle.release()

                for item in cutlass.range_constexpr(
                    _TOPK // self.selector_threads_per_row
                ):
                    index = thread_in_row + item * self.selector_threads_per_row
                    value = cutlass.Int32(-1)
                    if index < complete:
                        if complete <= _TOPK:
                            value = index
                        else:
                            value = cutlass.Int32(
                                running_values[item] & cutlass.Int64(0xFFFFFFFF)
                            )
                    if cutlass.const_expr(self.group_layout == "aligned"):
                        selected_row[index] = value
                    elif cutlass.const_expr(self.skip_empty):
                        if row_in_group < valid_rows and complete > 0:
                            selected_row[index] = value
                    elif row_in_group < valid_rows:
                        selected_row[index] = value


# ---- dispatch (upstream qsa_stream_topk.py, overlap algorithm only) ----

_COMPILED = {}


def _overlap_pipeline(capacity: int) -> tuple[int, int]:
    """K stages and score entries per row for eight-query tiles (upstream)."""
    return (3, 784) if capacity >= 32768 else (2, 1120)


def _meta(tensor: torch.Tensor, leading_dim: int):
    from cutlass.cute.runtime import from_dlpack

    return from_dlpack(tensor, assumed_align=16).mark_layout_dynamic(
        leading_dim=leading_dim
    )


def _operands(query: torch.Tensor, keys: torch.Tensor):
    """The kernel's q / keys arguments: e4m3 as their bytes (recast inside)."""
    if query.dtype is torch.float8_e4m3fn:
        return query.view(torch.uint8), keys.view(torch.uint8)
    return query, keys


def _get_compiled(query, keys, request_starts, complete, selected, debug_out,
                  pipeline_config, enable_pdl: bool, debug: bool, skip_empty: bool = False,
                  fallback_ctas: int = _K19_FALLBACK_CTAS, compact: bool = False, count_slot: bool = False):
    fp8 = query.dtype is torch.uint8
    key = (query.device.index, pipeline_config, enable_pdl, debug, fp8, skip_empty, fallback_ctas, compact) + (
        ("count_slot",) if count_slot else ())
    compiled = _COMPILED.get(key)
    if compiled is None:
        k_stages, stream_tile = pipeline_config
        op = StreamPrefillTopK(
            enable_pdl, "ragged", _QUERY_GROUP, k_stages, stream_tile, debug_scores=debug,
            fp8=fp8, skip_empty=skip_empty, fallback_ctas=fallback_ctas, compact=compact, count_slot=count_slot,
        )
        compiled = cute.compile(
            op,
            _meta(query, 2),
            _meta(keys, 2),
            _meta(request_starts, 0),
            _meta(complete, 0),
            _meta(selected, 1),
            _meta(debug_out, 1),
            _meta(request_starts, 0),
            _MAX_CAPACITY,
            int(query.stride(0)),
            int(query.stride(1)),
            0,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi --opt-level 3",
        )
        _COMPILED[key] = compiled
    return compiled


def supported(query: torch.Tensor, keys: torch.Tensor, capacity: int) -> bool:
    fp8 = _FP8_FAST and query.dtype is keys.dtype is torch.float8_e4m3fn
    align = 16 if fp8 else 8  # elements per 16 bytes
    return (
        query.is_cuda
        and torch.cuda.get_device_capability(query.device)[0] == 10
        and (fp8 or (query.dtype is torch.bfloat16 and keys.dtype is torch.bfloat16))
        and query.ndim == 3
        and tuple(query.shape[1:]) == (_HEADS, _HEAD_DIM)
        and query.stride(2) == 1
        and query.stride(0) % align == 0
        and query.stride(1) % align == 0
        and query.data_ptr() % 16 == 0
        and keys.ndim == 3
        and tuple(keys.shape[1:]) == (1, _HEAD_DIM)
        and keys.is_contiguous()
        and keys.data_ptr() % 16 == 0
        and 0 < keys.shape[0] < 2**31
        and _TOPK < capacity <= _MAX_CAPACITY
    )


def select_blocks(
    query: torch.Tensor,
    keys: torch.Tensor,
    request_starts: torch.Tensor,
    complete: torch.Tensor,
    capacity: int,
    *,
    enable_pdl: bool = False,
    debug_out: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    skip_empty: bool = False,
    fallback_ctas: int = _K19_FALLBACK_CTAS,
    row_map: torch.Tensor | None = None,
    count_slot: bool = False,
) -> torch.Tensor:
    """Top-512 block ids per row, [rows, 512] int32 (-1 padded; any order).

    query [rows, 4, 128] bf16 (or e4m3 with keys e4m3); keys [slots, 1, 128], the packed per-request
    compressed keys; request_starts [rows] int32, each row's request's first slot
    in ``keys`` (rows of one request are consecutive and share it); complete
    [rows] int32, the row's visible blocks (<= capacity). Ties at the boundary
    keep the smallest block ids. ``debug_out`` [rows, capacity] fp32 also
    receives every score of rows with more than 512 blocks (tests). With
    ``skip_empty`` only rows with complete > 0 are selected and written (into ``out``); with ``count_slot``
    also complete[rows] (one int32 past the rows) holds the number of such rows, and 0 skips every window.
    SGLANG_QSA_K19_FLOOR_SELECT=1 routes e4m3 calls to the floor selection."""
    rows = query.shape[0]
    if (
        _K19_FLOOR
        and rows > 0
        and debug_out is None
        and not skip_empty
        and query.dtype is torch.float8_e4m3fn
        and capacity <= _K19_CAP_GATE
    ):
        return k19_select_blocks(query, keys, request_starts, complete, capacity)
    selected = (
        out if out is not None
        else torch.empty((rows, _TOPK), dtype=torch.int32, device=query.device)
    )
    if rows == 0:
        return selected
    debug = debug_out is not None
    if not debug:
        debug_out = _dummy_debug(query.device.index or 0)
    query, keys = _operands(query, keys)
    compiled = _get_compiled(
        query,
        keys,
        request_starts,
        complete,
        selected,
        debug_out,
        _overlap_pipeline(capacity),
        enable_pdl,
        debug,
        skip_empty,
        fallback_ctas,
        row_map is not None,
        count_slot,
    )
    compiled(
        query,
        keys,
        request_starts,
        complete,
        selected,
        debug_out,
        row_map if row_map is not None else request_starts,
        int(capacity),
        int(query.stride(0)),
        int(query.stride(1)),
        0,
    )
    return selected


@functools.lru_cache(maxsize=None)
def _dummy_debug(device_index: int) -> torch.Tensor:
    return torch.zeros((1, 4), dtype=torch.float32, device=f"cuda:{device_index}")


def warmup(device: torch.device, enable_pdl: bool = False,
           dtype: torch.dtype = torch.bfloat16) -> None:
    """Compile both pipeline configurations without launching them."""
    q = torch.zeros((8, _HEADS, _HEAD_DIM), dtype=dtype, device=device)
    k = torch.zeros((64, 1, _HEAD_DIM), dtype=dtype, device=device)
    q, k = _operands(q, k)
    starts = torch.zeros(8, dtype=torch.int32, device=device)
    selected = torch.empty((8, _TOPK), dtype=torch.int32, device=device)
    for capacity in (8192, 32768):
        _get_compiled(
            q, k, starts, starts, selected, _dummy_debug(device.index or 0),
            _overlap_pipeline(capacity), enable_pdl, False,
        )
    if _K19_FLOOR and dtype is torch.float8_e4m3fn:
        k19_warmup(device)





# ---- N1 selection (sample -> floor -> append -> exact select) on N2's producer ----
# Same TMA key ring, tcgen05 kind::f8f6f4 scorer and TMEM epilogue as StreamPrefillTopK with 16/32-row query
# groups and no streaming selector. Per (row, key) u = (relu(h0) + relu(h1)) + (relu(h2) + relu(h3)) and the
# production score is mul.rn(u, 1/sqrt(128)) (prefill_scorer_tc's bits: 0 + relu(h) == relu(h) since max.ftz
# yields +0 or a normal value).
#   mode 4 (sample): score every S-th key (TMA over a strided key view), keep the top 16 bits of each score in
#     shared memory; per row the m-th largest truncated sample F (N1's rank rule) is a floor below the row's
#     512th score with high probability. Stored as u_min, the least u with mul.rn(u, s) >= F (exact, monotone).
#   mode 2 (append): u >= u_min goes to the row's candidates (u bits, block), one segment per TMEM lane quadrant.
#   CandidateSelect: exact top 512 of the candidates by (score desc, block asc). Rows with fewer than 512
#     candidates or an overflowing segment are reselected exactly by StreamPrefillTopK (skip_empty mode).
#   mode 1 (bench): count u >= u_min only.

import struct as _struct

_K19_ACC_STAGES = 2
_K19_SEGS = 4
_K19_SAMPLES = 1536
_K19_SEL_WARPS = 8
_K19_SEL_MAX = 2048
_K19_CAND = 2048
_K19_BINS = 1024
_K19_TIES = 64
_K19_MAX_CAPACITY = 64 * _K19_SAMPLES
# Per-shape dispatch; batches whose longest row sees more blocks than this take N2 (default = the N1 selection's own limit)
_K19_CAP_GATE = int(os.environ.get("SGLANG_QSA_K19_MAX_CAPACITY", str(_K19_MAX_CAPACITY)))
_K19_PACKED = os.environ.get("SGLANG_QSA_K19_PACKED", "1").strip() == "1"


def _f32_hex(value: float) -> str:
    return "0f" + _struct.pack(">f", value).hex().upper()


_K19_SCALE_HEX = "0f3DB504F3"  # fp32(1 / sqrt(128)), prefill_scorer_tc's scale
_K19_RSCALE_HEX = _f32_hex(128 ** 0.5)


@dsl_user_op
def _k19_relu_sums(a0, a1, a2, a3, b0, b1, b2, b3, *, loc=None, ip=None):
    """(u_a, u_b) of two queries as one Uint64 (u_a low), add.ftz order ((h0 + h1) + (h2 + h3))."""
    if _K19_PACKED:
        body = (
            "mov.b64 p, {a0, b0}; mov.b64 q, {a1, b1}; add.rn.ftz.f32x2 p, p, q; "
            "mov.b64 r, {a2, b2}; mov.b64 t, {a3, b3}; add.rn.ftz.f32x2 r, r, t; "
            "add.rn.ftz.f32x2 $0, p, r; }"
        )
    else:
        body = (
            "add.ftz.f32 a0, a0, a1; add.ftz.f32 a2, a2, a3; add.ftz.f32 a0, a0, a2; "
            "add.ftz.f32 b0, b0, b1; add.ftz.f32 b2, b2, b3; add.ftz.f32 b0, b0, b2; "
            "mov.b64 $0, {a0, b0}; }"
        )
    result = _llvm.inline_asm(
        cutlass.Uint64.mlir_type,
        [v.ir_value(loc=loc, ip=ip) for v in (a0, a1, a2, a3, b0, b1, b2, b3)],
        "{ .reg .f32 a0, a1, a2, a3, b0, b1, b2, b3; .reg .b64 p, q, r, t; "
        "max.ftz.f32 a0, $1, 0f00000000; max.ftz.f32 a1, $2, 0f00000000; "
        "max.ftz.f32 a2, $3, 0f00000000; max.ftz.f32 a3, $4, 0f00000000; "
        "max.ftz.f32 b0, $5, 0f00000000; max.ftz.f32 b1, $6, 0f00000000; "
        "max.ftz.f32 b2, $7, 0f00000000; max.ftz.f32 b3, $8, 0f00000000; " + body,
        "=l,f,f,f,f,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint64(result)


@dsl_user_op
def _k19_mul_bits(bits: cutlass.Int32, factor_hex: str, *, loc=None, ip=None):
    """bits of mul.rn.f32(float(bits), factor)."""
    result = _llvm.inline_asm(
        cutlass.Int32.mlir_type,
        [bits.ir_value(loc=loc, ip=ip)],
        "{ .reg .f32 f; mov.b32 f, $1; mul.rn.f32 f, f, " + factor_hex + "; mov.b32 $0, f; }",
        "=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(result)


@dsl_user_op
def _k19_ld_u64(pointer: cute.Pointer, *, loc=None, ip=None):
    # Side effects keep a batch of these ahead of the branches and stores that use them (no sinking, no
    # store-load alias stall), so a warp has all its candidate loads in flight at once.
    result = _llvm.inline_asm(
        cutlass.Int64.mlir_type,
        [pointer.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
        "ld.global.b64 $0, [$1];",
        "=l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int64(result)


@dsl_user_op
def _k19_ld_hi(pointer: cute.Pointer, *, loc=None, ip=None):
    """High word (the score bits) of a candidate, see _k19_ld_u64."""
    result = _llvm.inline_asm(
        cutlass.Int32.mlir_type,
        [pointer.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
        "ld.global.b32 $0, [$1+4];",
        "=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(result)


@dsl_user_op
def _k19_rank_target(nvalid: cutlass.Int32, blocks: cutlass.Int32, z_hex: str, *, loc=None, ip=None):
    """ceil(mu + z * sqrt(mu)) + 1 with mu = 512 * nvalid / blocks (fp32, approximate sqrt / div)."""
    result = _llvm.inline_asm(
        cutlass.Int32.mlir_type,
        [nvalid.ir_value(loc=loc, ip=ip), blocks.ir_value(loc=loc, ip=ip)],
        "{ .reg .f32 a, b, mu, r, t; .reg .s32 m; "
        "cvt.rn.f32.s32 a, $1; cvt.rn.f32.s32 b, $2; mul.rn.f32 a, a, 0f44000000; "
        "div.approx.f32 mu, a, b; sqrt.approx.f32 r, mu; "
        "fma.rn.f32 t, r, " + z_hex + ", mu; cvt.rpi.s32.f32 m, t; add.s32 $0, m, 1; }",
        "=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(result)


@cute.jit
def _k19_umin(floor_bits: cutlass.Int32):
    """Least u >= 0 (as bits) with mul.rn(u, s) >= F; mul.rn by a positive constant is monotone."""
    u = _k19_mul_bits(floor_bits, _K19_RSCALE_HEX)
    go = cutlass.Boolean(True)
    while go:
        go = cutlass.Boolean(False)
        if _k19_mul_bits(u, _K19_SCALE_HEX) < floor_bits:
            u += 1
            go = cutlass.Boolean(True)
    go = cutlass.Boolean(True)
    while go:
        go = cutlass.Boolean(False)
        if u > 0:
            if _k19_mul_bits(u - 1, _K19_SCALE_HEX) >= floor_bits:
                u -= 1
                go = cutlass.Boolean(True)
    return u


@cute.jit
def _k19_pad(bin_index):
    # one pad word per 32 bins keeps per-lane contiguous bin runs on distinct banks
    return bin_index + (bin_index >> 5)


@cute.jit
def _k19_find_top(hist: cute.Tensor, base, bins_per_lane: cutlass.Constexpr, nbins: cutlass.Constexpr,
                  need, lane):
    """Scan bins from the top (lane l owns bins nbins - 1 - l * bpl - j). Returns, broadcast to the warp, the bin
    where the running count reaches need, the count strictly above it and its own count."""
    total = cutlass.Int32(0)
    for j in cutlass.range_constexpr(bins_per_lane):
        total += hist[base + _k19_pad(nbins - 1 - (lane * bins_per_lane + j))]
    incl = total
    for step in cutlass.range_constexpr(1, 32):
        if cutlass.const_expr(step in (1, 2, 4, 8, 16)):
            other = cute.arch.shuffle_sync_up(incl, step, mask=0xFFFFFFFF, mask_and_clamp=0)
            if lane >= step:
                incl += other
    excl = incl - total
    dsel = cutlass.Int32(-1)
    above = cutlass.Int32(0)
    count = cutlass.Int32(0)
    if excl < need and incl >= need:
        run = excl
        for j in cutlass.range_constexpr(bins_per_lane):
            b = nbins - 1 - (lane * bins_per_lane + j)
            h = hist[base + _k19_pad(b)]
            if dsel < 0 and run + h >= need:
                dsel = b
                above = run
                count = h
            run += h
    owner = cutlass.Uint32(cute.arch.vote_ballot_sync(dsel >= 0))
    src = cutlass.Int32(cute.arch.bfind(owner & (cutlass.Uint32(0) - owner)))
    dsel = cute.arch.shuffle_sync(dsel, src)
    above = cute.arch.shuffle_sync(above, src)
    count = cute.arch.shuffle_sync(count, src)
    return dsel, above, count


class FloorPrefillTopK:
    def __init__(self, query_group: int, epi_wgs: int, k_stages: int, mode: int, cap: int = _K19_CAND,
                 sample_stride: int = 16, sample_off: int = 3, z: float = 4.5, pair: bool = False,
                 fuse_select: bool = False, append: int = 0, samples: int = _K19_SAMPLES):
        assert query_group in (8, 16, 32)
        self.samples = samples
        # append & 1 (mode 5 only): ring staging of any-row-kept keys, see _stage_rows / _flush_ring
        self.append = append & 1 if mode == 5 and not pair else 0
        # append & 4: batched candidate loads in the fused select
        self.sel_batch = bool(append & 4)
        # timing-only probes (wrong output; ncu phase costs): 16 = main loop without the append work,
        # 32 = no fused select (fallback rows cleared)
        self.null_epi = bool(append & 16)
        self.skip_sel = bool(append & 32)
        # 64 = no UMMA on the stream subtiles (the accumulator stages still cycle)
        self.skip_mma = bool(append & 64)
        # 256 (fused select only): each row sent to N2 adds 1 to fallback[rows] (zeroed by the caller), which the
        # pack and N2 read to skip their work when no row falls back (SGLANG_QSA_K19_FBSKIP)
        self.fb_count = bool(append & 256) and fuse_select and mode == 5
        # pair: the epilogue takes two subtiles per step (four accumulator stages) for more ILP
        self.pair = pair
        self.acc_stages = 4 if pair else _K19_ACC_STAGES
        # mode 5 + fuse_select: the CTA selects its rows' top 512 after the stream (no CandidateSelect launch)
        self.fuse_select = fuse_select and mode == 5
        self.query_group = query_group
        self.mma_n = query_group * _HEADS
        self.epi_wgs = epi_wgs
        self.cols_per_wg = self.mma_n // epi_wgs
        assert self.cols_per_wg in (16, 32, 64, 128)
        self.rows_per_wg = self.cols_per_wg // _HEADS
        self.k_stages = k_stages
        self.mode = mode
        self.cap = cap
        self.seg = cap // _K19_SEGS
        self.sample_stride = sample_stride
        self.sample_off = sample_off
        self.z_hex = _f32_hex(z)
        self.elem_dtype = cutlass.Float8E4M3FN
        self.stage_bytes = _MMA_M * _HEAD_DIM
        self.epi_threads = epi_wgs * 128
        self.epi_warps = epi_wgs * 4
        self.tma_warp = epi_wgs * 4
        self.mma_warp = epi_wgs * 4 + 1
        self.threads = (epi_wgs * 4 + 2) * 32
        self.q_vectors = query_group * _HEADS * (_HEAD_DIM // 16)
        self.q_iters = (self.q_vectors + self.epi_threads - 1) // self.epi_threads
        self.tmem_cols = self.mma_n * self.acc_stages
        assert self.tmem_cols <= 512
        self.hist_words = 256 + 8  # padded 256-bin floor histogram per warp
        self.ring = _K19_RING
        self.ring_pairs = self.rows_per_wg // 2
        if self.append:
            # the ring lives in the sample buffer, dead between the floor and the select
            assert self.epi_warps * self.ring * (self.ring_pairs * 8 + 4) <= query_group * samples * 2

    @cute.jit
    def __call__(
        self,
        query: cute.Tensor,
        keys: cute.Tensor,
        request_indices: cute.Tensor,
        complete_blocks: cute.Tensor,
        floors: cute.Tensor,
        counts: cute.Tensor,
        cand: cute.Tensor,
        selected: cute.Tensor,
        fallback: cute.Tensor,
        q_stride_row: cutlass.Int32,
        q_stride_head: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        mma_dtype = self.elem_dtype
        mma_tile_mnk = (_MMA_M, self.mma_n, _HEAD_DIM)
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            mma_dtype, mma_dtype, OperandMajorMode.K, OperandMajorMode.K, cutlass.Float32,
            tcgen05.CtaGroup.ONE, mma_tile_mnk[:2], tcgen05.OperandSource.SMEM,
        )
        smem_layout_k = sm100_utils.make_smem_layout_a(tiled_mma, mma_tile_mnk, mma_dtype, self.k_stages)
        smem_layout_q = sm100_utils.make_smem_layout_b(tiled_mma, mma_tile_mnk, mma_dtype, 1)
        k_page_layout = cute.tile_to_shape(
            tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, mma_dtype),
            (64, _HEAD_DIM), order=(1, 0),
        )
        # Sample view: row r is key sample_off + r * sample_stride of the packed buffer.
        sample_rows = (keys.shape[0] - self.sample_off + self.sample_stride - 1) // self.sample_stride
        s_source = cute.make_tensor(
            cute.recast_ptr(keys.iterator + self.sample_off * _HEAD_DIM, dtype=mma_dtype),
            cute.make_layout((sample_rows, _HEAD_DIM), stride=(self.sample_stride * _HEAD_DIM, 1)),
        )
        s_tma_atom, s_tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), s_source, k_page_layout, (64, _HEAD_DIM),
        )
        k_source = cute.make_tensor(
            cute.recast_ptr(keys.iterator, dtype=mma_dtype),
            cute.make_layout((keys.shape[0], _HEAD_DIM), stride=(_HEAD_DIM, 1)),
        )
        k_tma_atom, k_tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), k_source, k_page_layout, (64, _HEAD_DIM),
        )
        load_mma = sm100_utils.make_trivial_tiled_mma(
            mma_dtype, mma_dtype, OperandMajorMode.K, OperandMajorMode.K, cutlass.Float32,
            tcgen05.CtaGroup.ONE, (_MMA_M, self.cols_per_wg), tcgen05.OperandSource.SMEM,
        )
        self._kernel(
            tiled_mma, load_mma, smem_layout_k, smem_layout_q, k_tma_atom, k_tma_tensor, s_tma_atom,
            s_tma_tensor, k_page_layout,
            query, request_indices, complete_blocks, floors, counts, cand, selected, fallback,
            q_stride_row, q_stride_head,
        ).launch(
            grid=(cute.ceil_div(query.shape[0], self.query_group), 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def _run_length(self, requests: cute.Tensor, start, end):
        """Rows from start (inside one query-group window) that belong to start's request."""
        owner = requests[start]
        valid = cutlass.Int32(1)
        for offset in cutlass.range_constexpr(1, self.query_group):
            if valid == offset and start + offset < end:
                if requests[start + offset] == owner:
                    valid += 1
        return valid

    @cute.kernel
    def _kernel(
        self,
        tiled_mma: cute.TiledMma,
        load_mma: cute.TiledMma,
        smem_layout_k: cute.ComposedLayout,
        smem_layout_q: cute.ComposedLayout,
        k_tma_atom: cute.CopyAtom,
        k_tma_tensor: cute.Tensor,
        s_tma_atom: cute.CopyAtom,
        s_tma_tensor: cute.Tensor,
        k_page_layout: cute.ComposedLayout,
        query: cute.Tensor,
        request_indices: cute.Tensor,
        complete_blocks: cute.Tensor,
        floors: cute.Tensor,
        counts: cute.Tensor,
        cand: cute.Tensor,
        selected: cute.Tensor,
        fallback: cute.Tensor,
        q_stride_row: cutlass.Int32,
        q_stride_head: cutlass.Int32,
    ):
        block_idx, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(tidx // 32)
        rows = query.shape[0]
        smem = utils.SmemAllocator()
        tmem_ptr_smem = smem.allocate_array(cutlass.Int32)
        k_pipeline_ptr = smem.allocate_array(cutlass.Int64, self.k_stages * 2)
        acc_pipeline_ptr = smem.allocate_array(cutlass.Int64, self.acc_stages * 2)
        sK = smem.allocate_tensor(self.elem_dtype, smem_layout_k.outer, 1024, smem_layout_k.inner)
        sQ = smem.allocate_tensor(self.elem_dtype, smem_layout_q.outer, 1024, smem_layout_q.inner)
        row_completes = smem.allocate_tensor(cutlass.Int32, cute.make_layout((self.query_group,)), 16)
        samples = row_completes
        hist = row_completes
        row_umins = smem.allocate_tensor(cutlass.Int32, cute.make_layout((self.query_group,)), 16)
        if cutlass.const_expr(self.mode in (4, 5)):
            samples = smem.allocate_tensor(
                cutlass.Uint16,
                cute.make_layout((self.query_group, self.samples), stride=(self.samples, 1)),
                16,
            )
            hist = smem.allocate_tensor(
                cutlass.Int32, cute.make_layout((self.epi_warps * self.hist_words,)), 16
            )
        if warp_idx == self.mma_warp:
            cute.arch.alloc_tmem(self.tmem_cols, tmem_ptr_smem)
        # the N2 fallback (PDL) waits for this grid's completion before reading; letting it launch early
        # places its CTAs on SMs this grid's partial last wave leaves idle
        cute.arch.griddepcontrol_launch_dependents()

        window = block_idx * self.query_group
        end = cutlass.min(rows, window + self.query_group)
        first_valid = self._run_length(request_indices, window, end)
        if first_valid == self.query_group:
            self._run_group(
                tiled_mma, load_mma, smem_layout_k, smem_layout_q, k_tma_atom, k_tma_tensor, s_tma_atom,
                s_tma_tensor, k_page_layout,
                query, request_indices, complete_blocks, floors, counts, cand, selected, fallback,
                q_stride_row, q_stride_head,
                window, cutlass.Int32(self.query_group),
                tmem_ptr_smem, k_pipeline_ptr, acc_pipeline_ptr, sK, sQ, row_completes, samples, hist, row_umins,
            )
        else:
            row_base = window
            while row_base < end:
                valid_rows = self._run_length(request_indices, row_base, end)
                self._run_group(
                    tiled_mma, load_mma, smem_layout_k, smem_layout_q, k_tma_atom, k_tma_tensor, s_tma_atom,
                    s_tma_tensor, k_page_layout,
                    query, request_indices, complete_blocks, floors, counts, cand, selected, fallback,
                q_stride_row, q_stride_head,
                    row_base, valid_rows,
                    tmem_ptr_smem, k_pipeline_ptr, acc_pipeline_ptr, sK, sQ, row_completes, samples, hist,
                    row_umins,
                )
                row_base += valid_rows
                if row_base < end:
                    # every reader finishes before the next request reuses buffers and barriers
                    cute.arch.sync_threads()

        if warp_idx == self.mma_warp:
            tmem_ptr = cute.arch.retrieve_tmem_ptr(cutlass.Int32, 16, tmem_ptr_smem)
            cute.arch.relinquish_tmem_alloc_permit()
            cute.arch.dealloc_tmem(tmem_ptr, self.tmem_cols)

    @cute.jit
    def _append_rows(self, register_scores, umins, frontiers, row_counts, block, lower, segments,
                     check_frontier: cutlass.Constexpr):
        for pair in cutlass.range_constexpr(self.rows_per_wg // 2):
            base = cutlass.const_expr(pair * 2 * _HEADS)
            packed = _k19_relu_sums(
                register_scores[base], register_scores[base + 1],
                register_scores[base + 2], register_scores[base + 3],
                register_scores[base + 4], register_scores[base + 5],
                register_scores[base + 6], register_scores[base + 7],
            )
            for member in cutlass.range_constexpr(2):
                r = cutlass.const_expr(pair * 2 + member)
                if cutlass.const_expr(member == 0):
                    ubits = cutlass.Int32(cutlass.Uint32(packed))
                else:
                    ubits = cutlass.Int32(cutlass.Uint32(packed >> cutlass.Uint64(32)))
                keep = ubits >= umins[r]
                if cutlass.const_expr(check_frontier):
                    keep = keep and block < frontiers[r]
                if cutlass.const_expr(self.mode == 1):
                    row_counts[r] += cutlass.Int32(keep)
                else:
                    mask = cutlass.Uint32(cute.arch.vote_ballot_sync(keep))
                    # an overflowing segment only rewrites its last slot; the select flags the row
                    position = cutlass.min(
                        row_counts[r] + cutlass.Int32(cute.arch.popc(mask & lower)), cutlass.Int32(self.seg - 1)
                    )
                    row_segment = segments[r]
                    if keep:
                        row_segment[position] = (cutlass.Int64(ubits) << cutlass.Int64(32)) | cutlass.Int64(block)
                    row_counts[r] += cutlass.Int32(cute.arch.popc(mask))

    @cute.jit
    def _stage_rows(self, register_scores, umins, frontiers, block, lower, ring_u, ring_w, slot0, n,
                    check_frontier: cutlass.Constexpr):
        """append 1: a key kept by any of the thread's rows is written once (its packed relu-sums and block) to
        the warp's ring at its ballot rank; returns the warp's new ring fill."""
        packs = cute.make_rmem_tensor((self.ring_pairs,), cutlass.Uint64)
        keep = cutlass.Boolean(False)
        for pair in cutlass.range_constexpr(self.ring_pairs):
            base = cutlass.const_expr(pair * 2 * _HEADS)
            packed = _k19_relu_sums(
                register_scores[base], register_scores[base + 1],
                register_scores[base + 2], register_scores[base + 3],
                register_scores[base + 4], register_scores[base + 5],
                register_scores[base + 6], register_scores[base + 7],
            )
            packs[pair] = packed
            for member in cutlass.range_constexpr(2):
                r = cutlass.const_expr(pair * 2 + member)
                if cutlass.const_expr(member == 0):
                    ubits = cutlass.Int32(cutlass.Uint32(packed))
                else:
                    ubits = cutlass.Int32(cutlass.Uint32(packed >> cutlass.Uint64(32)))
                k = ubits >= umins[r]
                if cutlass.const_expr(check_frontier):
                    k = k and block < frontiers[r]
                keep = keep or k
        mask = cutlass.Uint32(cute.arch.vote_ballot_sync(keep))
        slot = slot0 + n + cutlass.Int32(cute.arch.popc(mask & lower))
        if keep:
            for pair in cutlass.range_constexpr(self.ring_pairs):
                ring_u[pair * (self.epi_warps * self.ring) + slot] = packs[pair]
            ring_w[slot] = block
        return n + cutlass.Int32(cute.arch.popc(mask))

    @cute.jit
    def _flush_ring(self, ring_u, ring_w, slot0, n, umins, frontiers, row_counts, segments, lower, lane):
        """append 1: the ring's keys (tile, then lane order) go to each row's segment exactly as append 0 writes
        them: per row a ballot over 32 ring entries, rank = position, overflow keeps rewriting the last slot."""
        cute.arch.sync_warp()
        for i0 in cutlass.range(0, n, 32):
            i = i0 + lane
            valid = i < n
            slot = slot0 + cutlass.min(i, n - 1)
            blk = ring_w[slot]
            for pair in cutlass.range_constexpr(self.ring_pairs):
                packed = ring_u[pair * (self.epi_warps * self.ring) + slot]
                for member in cutlass.range_constexpr(2):
                    r = cutlass.const_expr(pair * 2 + member)
                    if cutlass.const_expr(member == 0):
                        ubits = cutlass.Int32(cutlass.Uint32(packed))
                    else:
                        ubits = cutlass.Int32(cutlass.Uint32(packed >> cutlass.Uint64(32)))
                    keep = valid and ubits >= umins[r] and blk < frontiers[r]
                    mask = cutlass.Uint32(cute.arch.vote_ballot_sync(keep))
                    position = cutlass.min(
                        row_counts[r] + cutlass.Int32(cute.arch.popc(mask & lower)), cutlass.Int32(self.seg - 1)
                    )
                    row_segment = segments[r]
                    if keep:
                        row_segment[position] = (cutlass.Int64(ubits) << cutlass.Int64(32)) | cutlass.Int64(blk)
                    row_counts[r] += cutlass.Int32(cute.arch.popc(mask))
        cute.arch.sync_warp()

    @cute.jit
    def _sample_rows(self, register_scores, frontiers, block, index, samples, row0):
        for pair in cutlass.range_constexpr(self.rows_per_wg // 2):
            base = cutlass.const_expr(pair * 2 * _HEADS)
            packed = _k19_relu_sums(
                register_scores[base], register_scores[base + 1],
                register_scores[base + 2], register_scores[base + 3],
                register_scores[base + 4], register_scores[base + 5],
                register_scores[base + 6], register_scores[base + 7],
            )
            for member in cutlass.range_constexpr(2):
                r = cutlass.const_expr(pair * 2 + member)
                if cutlass.const_expr(member == 0):
                    ubits = cutlass.Int32(cutlass.Uint32(packed))
                else:
                    ubits = cutlass.Int32(cutlass.Uint32(packed >> cutlass.Uint64(32)))
                if index < self.samples:
                    value = cutlass.Uint16(0)
                    if block < frontiers[r]:
                        score_bits = _k19_mul_bits(ubits, _K19_SCALE_HEX)
                        value = cutlass.Uint16(cutlass.Uint32(score_bits) >> cutlass.Uint32(16))
                    samples[row0 + r, index] = value

    @cute.jit
    def _floor_row(self, samples, hist, r, blocks, sample_base, lane, warp_idx):
        """u_min of the m-th largest truncated sample of row r (one warp)."""
        nvalid = (blocks - sample_base + self.sample_stride - 1) // self.sample_stride
        nvalid = cutlass.min(nvalid, cutlass.Int32(self.samples))
        target = cutlass.min(_k19_rank_target(nvalid, blocks, self.z_hex), nvalid)
        vmin = cutlass.Int32(0xFFFF)
        vmax = cutlass.Int32(0)
        for i in cutlass.range(lane, nvalid, 32):
            v = cutlass.Int32(samples[r, i])
            vmin = cutlass.min(vmin, v)
            vmax = cutlass.max(vmax, v)
        vmin = cute.arch.warp_redux_sync(vmin, "min")
        vmax = cute.arch.warp_redux_sync(vmax, "max")
        span = vmax - vmin
        shift = cutlass.Int32(0)
        if span >= 256:
            shift = cutlass.Int32(32 - 8) - cutlass.Int32(cute.arch.clz(span))
        hbase = warp_idx * self.hist_words
        for j in cutlass.range_constexpr(8):
            hist[hbase + _k19_pad(lane * 8 + j)] = cutlass.Int32(0)
        cute.arch.sync_warp()
        for i in cutlass.range(lane, nvalid, 32):
            v = cutlass.Int32(samples[r, i])
            cute.arch.atomic_add(
                hist.iterator + hbase + _k19_pad((v - vmin) >> shift), cutlass.Int32(1),
                sem="relaxed", scope="cta",
            )
        cute.arch.sync_warp()
        b1, above, count = _k19_find_top(hist, hbase, 8, 256, target, lane)
        floor16 = vmin + (b1 << shift)
        if shift > 0:
            need = target - above
            cute.arch.sync_warp()
            for j in cutlass.range_constexpr(8):
                hist[hbase + _k19_pad(lane * 8 + j)] = cutlass.Int32(0)
            cute.arch.sync_warp()
            for i in cutlass.range(lane, nvalid, 32):
                d = cutlass.Int32(samples[r, i]) - floor16
                if d >= 0 and d < (cutlass.Int32(1) << shift):
                    cute.arch.atomic_add(
                        hist.iterator + hbase + _k19_pad(d), cutlass.Int32(1), sem="relaxed", scope="cta"
                    )
            cute.arch.sync_warp()
            b2, above2, count2 = _k19_find_top(hist, hbase, 8, 256, need, lane)
            floor16 = floor16 + b2
        cute.arch.sync_warp()
        return _k19_umin(floor16 << 16)

    @cute.jit
    def _select_row(self, cand, counts, row, blocks, umin, selected, fallback, hist, hbase, ties, tbase, lane, rows):
        """CandidateSelect's exact top-512 for one row (one warp), on this CTA's just-written (L2-resident)
        candidates; 512 score bins of 2^-9 relative width over one octave above F (top bin open)."""
        lower = cute.arch.lanemask_lt()
        step = 8 * 32
        nbins = 512
        seg_counts = cute.make_rmem_tensor((_K19_SEGS,), cutlass.Int32)
        n = cutlass.Int32(0)
        overflow = cutlass.Boolean(False)
        for s in cutlass.range_constexpr(_K19_SEGS):
            c = counts[row, s]
            if c > self.seg:
                overflow = cutlass.Boolean(True)
            seg_counts[s] = c
            n += c
        segs = [
            cute.make_tensor(cand.iterator + cutlass.Int64(row) * self.cap + s * self.seg,
                             cute.make_layout((self.seg,)))
            for s in range(_K19_SEGS)
        ]
        redo = cutlass.Int32(0)
        if blocks <= _TOPK:
            for item in cutlass.range_constexpr(_TOPK // 32):
                index = lane + item * 32
                value = cutlass.Int32(-1)
                if index < blocks:
                    value = index
                selected[row, index] = value
        elif overflow or n < _TOPK or n > _K19_SEL_MAX:
            redo = blocks
        else:
            base = _k19_mul_bits(umin, _K19_SCALE_HEX)
            for j in cutlass.range_constexpr(nbins // 32):
                hist[hbase + _k19_pad(lane * (nbins // 32) + j)] = cutlass.Int32(0)
            cute.arch.sync_warp()
            batch_hi = cute.make_rmem_tensor((8,), cutlass.Int32)
            batch_v = cute.make_rmem_tensor((8,), cutlass.Int64)
            for s in cutlass.range_constexpr(_K19_SEGS):
                c = seg_counts[s]
                view = segs[s]
                for i0 in cutlass.range(0, c, step):
                    if cutlass.const_expr(self.sel_batch):
                        for u in cutlass.range_constexpr(8):
                            batch_hi[u] = _k19_ld_hi(view.iterator + cutlass.min(i0 + u * 32 + lane, c - 1))
                    for u in cutlass.range_constexpr(8):
                        i = i0 + u * 32 + lane
                        if cutlass.const_expr(self.sel_batch):
                            score_bits = _k19_mul_bits(batch_hi[u], _K19_SCALE_HEX)
                        else:
                            v = view[cutlass.min(i, c - 1)]
                            score_bits = _k19_mul_bits(cutlass.Int32(v >> cutlass.Int64(32)), _K19_SCALE_HEX)
                        if i < c:
                            b = cutlass.min((score_bits - base) >> 14, cutlass.Int32(nbins - 1))
                            cute.arch.atomic_add(
                                hist.iterator + hbase + _k19_pad(b), cutlass.Int32(1), sem="relaxed", scope="cta"
                            )
            cute.arch.sync_warp()
            bsel, above, count = _k19_find_top(hist, hbase, nbins // 32, nbins, _TOPK, lane)
            need = _TOPK - above
            whole = count == need
            if count <= _K19_TIES or whole:
                outpos = cutlass.Int32(0)
                tpos = cutlass.Int32(0)
                for s in cutlass.range_constexpr(_K19_SEGS):
                    c = seg_counts[s]
                    view = segs[s]
                    for i0 in cutlass.range(0, c, step):
                        if cutlass.const_expr(self.sel_batch):
                            for u in cutlass.range_constexpr(8):
                                batch_v[u] = _k19_ld_u64(view.iterator + cutlass.min(i0 + u * 32 + lane, c - 1))
                        for u in cutlass.range_constexpr(8):
                            i = i0 + u * 32 + lane
                            if cutlass.const_expr(self.sel_batch):
                                v = batch_v[u]
                            else:
                                v = view[cutlass.min(i, c - 1)]
                            score_bits = _k19_mul_bits(cutlass.Int32(v >> cutlass.Int64(32)), _K19_SCALE_HEX)
                            blk = cutlass.Int32(v & cutlass.Int64(0xFFFFFFFF))
                            b = cutlass.min((score_bits - base) >> 14, cutlass.Int32(nbins - 1))
                            take = i < c and (b > bsel or (whole and b == bsel))
                            tie = i < c and not whole and b == bsel
                            m = cutlass.Uint32(cute.arch.vote_ballot_sync(take))
                            if take:
                                selected[row, outpos + cutlass.Int32(cute.arch.popc(m & lower))] = blk
                            outpos += cutlass.Int32(cute.arch.popc(m))
                            mt = cutlass.Uint32(cute.arch.vote_ballot_sync(tie))
                            if tie:
                                ties[tbase + tpos + cutlass.Int32(cute.arch.popc(mt & lower))] = (
                                    cutlass.Int64(score_bits) << cutlass.Int64(32)
                                ) | cutlass.Int64(cutlass.Uint32(0xFFFFFFFF) - cutlass.Uint32(blk))
                            tpos += cutlass.Int32(cute.arch.popc(mt))
                if not whole:
                    cute.arch.sync_warp()
                    for t in cutlass.range_constexpr(_K19_TIES // 32):
                        j = lane + t * 32
                        xj = cutlass.Int64(0)
                        take = cutlass.Boolean(False)
                        if j < count:
                            xj = ties[tbase + j]
                            rank = cutlass.Int32(0)
                            for k in cutlass.range(count):
                                if ties[tbase + k] > xj:
                                    rank += 1
                            take = rank < need
                        m = cutlass.Uint32(cute.arch.vote_ballot_sync(take))
                        if take:
                            selected[row, outpos + cutlass.Int32(cute.arch.popc(m & lower))] = cutlass.Int32(
                                cutlass.Uint32(0xFFFFFFFF) - cutlass.Uint32(xj & cutlass.Int64(0xFFFFFFFF))
                            )
                        outpos += cutlass.Int32(cute.arch.popc(m))
            else:
                # crowded boundary bin (> 64 members): exact reselection by N2
                redo = blocks
        if lane == 0:
            fallback[row] = redo
            if cutlass.const_expr(self.fb_count):
                if redo > 0:
                    cute.arch.atomic_add(fallback.iterator + rows, cutlass.Int32(1), sem="relaxed", scope="gpu")

    @cute.jit
    def _run_group(
        self,
        tiled_mma: cute.TiledMma,
        load_mma: cute.TiledMma,
        smem_layout_k: cute.ComposedLayout,
        smem_layout_q: cute.ComposedLayout,
        k_tma_atom: cute.CopyAtom,
        k_tma_tensor: cute.Tensor,
        s_tma_atom: cute.CopyAtom,
        s_tma_tensor: cute.Tensor,
        k_page_layout: cute.ComposedLayout,
        query: cute.Tensor,
        request_indices: cute.Tensor,
        complete_blocks: cute.Tensor,
        floors: cute.Tensor,
        counts: cute.Tensor,
        cand: cute.Tensor,
        selected: cute.Tensor,
        fallback: cute.Tensor,
        q_stride_row: cutlass.Int32,
        q_stride_head: cutlass.Int32,
        row_base: cutlass.Int32,
        valid_rows: cutlass.Int32,
        tmem_ptr_smem: cute.Pointer,
        k_pipeline_ptr: cute.Pointer,
        acc_pipeline_ptr: cute.Pointer,
        sK: cute.Tensor,
        sQ: cute.Tensor,
        row_completes: cute.Tensor,
        samples: cute.Tensor,
        hist: cute.Tensor,
        row_umins: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        lane = cute.arch.lane_idx()
        warp_idx = cute.arch.make_warp_uniform(tidx // 32)
        warpgroup_idx = cute.arch.make_warp_uniform(tidx // 128)
        warpgroup_tidx = tidx % 128

        k_producer, k_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.k_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            tx_count=self.stage_bytes,
            barrier_storage=k_pipeline_ptr,
            defer_sync=True,
        ).make_participants()
        acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=self.acc_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.epi_threads),
            barrier_storage=acc_pipeline_ptr,
            defer_sync=True,
        ).make_participants()
        cute.arch.mbarrier_init_fence()

        if warp_idx < self.tma_warp:
            q_base_addr = cute.recast_ptr(sQ.iterator, dtype=self.elem_dtype).toint()
            for iteration in cutlass.range_constexpr(self.q_iters):
                vector = tidx + iteration * self.epi_threads
                if vector < self.q_vectors:
                    q_head = vector // 8
                    col = (vector - q_head * 8) * 16
                    q_row = q_head // _HEADS
                    head = q_head - q_row * _HEADS
                    source = (
                        query.iterator
                        + cutlass.Int64(row_base + q_row) * q_stride_row
                        + cutlass.Int64(head) * q_stride_head
                        + col
                    )
                    logical_address = q_base_addr + q_head * 128 + col
                    swizzled_address = logical_address ^ ((logical_address >> 3) & 0x70)
                    destination = cute.make_ptr(
                        self.elem_dtype, swizzled_address, cute.AddressSpace.smem, assumed_align=16
                    )
                    _copy_u128_masked(destination, source, q_row < valid_rows)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.fence_view_async_shared()
            if tidx < self.query_group:
                c = cutlass.Int32(0)
                if tidx < valid_rows:
                    c = complete_blocks[row_base + tidx]
                row_completes[tidx] = c
        cute.arch.sync_threads()

        group_complete = cutlass.Int32(0)
        for r in cutlass.range_constexpr(self.query_group):
            c = row_completes[r]
            if c > _TOPK and c > group_complete:
                group_complete = c
        request = request_indices[row_base]
        # samples of this request: view rows from ceil((request - off) / S); sample i is block
        # sample_base + S * i with 0 <= sample_base < S
        sample_origin = (request - self.sample_off + self.sample_stride - 1) // self.sample_stride
        sample_base = self.sample_off + sample_origin * self.sample_stride - request
        sample_subtiles = cutlass.Int32(0)
        if cutlass.const_expr(self.mode in (4, 5)):
            n_samples = cutlass.Int32(0)
            if group_complete > sample_base:
                n_samples = (group_complete - sample_base + self.sample_stride - 1) // self.sample_stride
            n_samples = cutlass.min(n_samples, cutlass.Int32(self.samples))
            sample_subtiles = cute.ceil_div(n_samples, _MMA_M)
        full_subtiles = cutlass.Int32(0)
        if cutlass.const_expr(self.mode != 4):
            full_subtiles = cute.ceil_div(group_complete, _MMA_M)
        num_subtiles = sample_subtiles + full_subtiles

        thr_mma = tiled_mma.get_slice(0)
        k_fragment = thr_mma.make_fragment_A(sK)
        q_desc = thr_mma.make_fragment_B(sQ)
        acc_shape = tiled_mma.partition_shape_C((_MMA_M, self.mma_n, self.acc_stages))
        acc_fragment = thr_mma.make_fragment_C(acc_shape)
        tmem_ptr = cute.arch.retrieve_tmem_ptr(cutlass.Int32, 16, tmem_ptr_smem)
        tAcc = cute.make_tensor(cute.recast_ptr(tmem_ptr, dtype=cutlass.Float32), acc_fragment.layout)
        k_base_addr = cute.recast_ptr(sK.iterator, dtype=self.elem_dtype).toint()

        if warp_idx == self.tma_warp:
            s_rows = cute.domain_offset((sample_origin, 0), s_tma_tensor)
            for tile_idx in cutlass.range(sample_subtiles):
                k_handle = k_producer.acquire_and_advance()
                for row_half in cutlass.range_constexpr(2):
                    address = k_base_addr + k_handle.index * self.stage_bytes + row_half * 8192
                    pointer = cute.make_ptr(self.elem_dtype, address, cute.AddressSpace.smem, assumed_align=128)
                    destination = cute.make_tensor(pointer, k_page_layout)
                    source = cute.local_tile(s_rows, (64, _HEAD_DIM), (tile_idx * 2 + row_half, 0))
                    tS, tG = cpasync.tma_partition(
                        s_tma_atom, 0, cute.make_layout(1),
                        cute.group_modes(destination, 0, 2), cute.group_modes(source, 0, 2),
                    )
                    cute.copy(s_tma_atom, tG, tS, tma_bar_ptr=k_handle.barrier)
            k_rows = cute.domain_offset((request, 0), k_tma_tensor)
            for tile_idx in cutlass.range(full_subtiles):
                k_handle = k_producer.acquire_and_advance()
                for row_half in cutlass.range_constexpr(2):
                    address = k_base_addr + k_handle.index * self.stage_bytes + row_half * 8192
                    pointer = cute.make_ptr(self.elem_dtype, address, cute.AddressSpace.smem, assumed_align=128)
                    destination = cute.make_tensor(pointer, k_page_layout)
                    source = cute.local_tile(k_rows, (64, _HEAD_DIM), (tile_idx * 2 + row_half, 0))
                    tS, tG = cpasync.tma_partition(
                        k_tma_atom, 0, cute.make_layout(1),
                        cute.group_modes(destination, 0, 2), cute.group_modes(source, 0, 2),
                    )
                    cute.copy(k_tma_atom, tG, tS, tma_bar_ptr=k_handle.barrier)
            # every stage released (all UMMA reads done) before a later group re-initializes the barriers
            k_producer.tail()

        elif warp_idx == self.mma_warp:
            for tile_idx in cutlass.range(num_subtiles):
                k_handle = k_consumer.wait_and_advance()
                acc_handle = acc_producer.acquire_and_advance()
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for mma_k in cutlass.range_constexpr(cute.size(k_fragment, mode=[2])):
                    if cutlass.const_expr(self.skip_mma):
                        if tile_idx < sample_subtiles:
                            cute.gemm(
                                tiled_mma,
                                tAcc[None, None, None, acc_handle.index],
                                k_fragment[None, None, mma_k, k_handle.index],
                                q_desc[None, None, mma_k, 0],
                                tAcc[None, None, None, acc_handle.index],
                            )
                    else:
                        cute.gemm(
                            tiled_mma,
                            tAcc[None, None, None, acc_handle.index],
                            k_fragment[None, None, mma_k, k_handle.index],
                            q_desc[None, None, mma_k, 0],
                            tAcc[None, None, None, acc_handle.index],
                        )
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                acc_handle.commit()
                k_handle.release()
            acc_producer.tail()

        elif warp_idx < self.tma_warp:
            part = warpgroup_idx
            segment = warp_idx % _K19_SEGS
            load_slice = load_mma.get_slice(0)
            load_fragment = load_slice.make_fragment_C(
                load_mma.partition_shape_C((_MMA_M, self.cols_per_wg, self.acc_stages))
            )
            part_layout = cute.make_layout(
                load_fragment.layout.shape,
                stride=(
                    load_fragment.layout.stride[0],
                    load_fragment.layout.stride[1],
                    load_fragment.layout.stride[2],
                    self.mma_n,
                ),
            )
            part_acc = cute.make_tensor(tAcc.iterator + part * self.cols_per_wg, part_layout)
            tmem_atom = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(tcgen05.Repetition(self.cols_per_wg)), cutlass.Float32
            )
            tmem_copy = tcgen05.make_tmem_copy(tmem_atom, part_acc[None, None, None, 0])
            thread_copy = tmem_copy.get_slice(warpgroup_tidx)
            tSrc = thread_copy.partition_S(part_acc)
            identity = cute.make_identity_tensor((_MMA_M, self.cols_per_wg))
            tCoord = thread_copy.partition_D(load_slice.partition_C(identity))
            register_scores = cute.make_rmem_tensor(tCoord.shape, cutlass.Float32)
            key_row = tCoord[0][0]
            row0 = part * self.rows_per_wg
            lower = cute.arch.lanemask_lt()
            frontiers = cute.make_rmem_tensor((self.rows_per_wg,), cutlass.Int32)
            umins = cute.make_rmem_tensor((self.rows_per_wg,), cutlass.Int32)
            row_counts = cute.make_rmem_tensor((self.rows_per_wg,), cutlass.Int32)
            # keys below every live row's frontier need no frontier test
            tail_start = cutlass.Int32(0x7FFFFFFF)
            for r in cutlass.range_constexpr(self.rows_per_wg):
                f = row_completes[row0 + r]
                um = cutlass.Int32(0x7FFFFFFF)
                if f <= _TOPK:
                    f = cutlass.Int32(0)
                else:
                    tail_start = cutlass.min(tail_start, f)
                    if cutlass.const_expr(self.mode in (1, 2)):
                        um = floors[row_base + row0 + r]
                frontiers[r] = f
                umins[r] = um
                row_counts[r] = cutlass.Int32(0)
            # this warp's candidate segment of each of its rows (cand is [rows, cap] contiguous)
            segments = [
                cute.make_tensor(
                    cand.iterator
                    + cutlass.Int64(row_base + row0 + r) * self.cap
                    + segment * self.seg,
                    cute.make_layout((self.seg,)),
                )
                for r in range(self.rows_per_wg)
            ]
            if cutlass.const_expr(self.mode in (4, 5)):
                for subtile in cutlass.range(sample_subtiles):
                    acc_handle = acc_consumer.wait_and_advance()
                    cute.copy(tmem_copy, tSrc[None, None, None, None, acc_handle.index], register_scores)
                    cute.arch.fence_view_async_tmem_load()
                    acc_handle.release()
                    index = subtile * _MMA_M + key_row
                    block = sample_base + index * self.sample_stride
                    self._sample_rows(register_scores, frontiers, block, index, samples, row0)
                pipeline.NamedBarrier(barrier_id=1, num_threads=self.epi_threads).arrive_and_wait()
                for item in cutlass.range_constexpr((self.query_group + self.epi_warps - 1) // self.epi_warps):
                    r = warp_idx + item * self.epi_warps
                    if r < self.query_group and r < valid_rows:
                        blocks = row_completes[r]
                        result = cutlass.Int32(0x7FFFFFFF)
                        if blocks > _TOPK:
                            result = self._floor_row(samples, hist, r, blocks, sample_base, lane, warp_idx)
                        if lane == 0:
                            floors[row_base + r] = result
                            row_umins[r] = result
                if cutlass.const_expr(self.mode == 5):
                    pipeline.NamedBarrier(barrier_id=1, num_threads=self.epi_threads).arrive_and_wait()
                    for r in cutlass.range_constexpr(self.rows_per_wg):
                        if frontiers[r] > 0:
                            umins[r] = row_umins[row0 + r]
            subtile = cutlass.Int32(0)
            if cutlass.const_expr(self.pair and self.mode != 4):
                second_scores = cute.make_rmem_tensor(tCoord.shape, cutlass.Float32)
                while subtile + 1 < full_subtiles:
                    first = acc_consumer.wait_and_advance()
                    second = acc_consumer.wait_and_advance()
                    cute.copy(tmem_copy, tSrc[None, None, None, None, first.index], register_scores)
                    cute.copy(tmem_copy, tSrc[None, None, None, None, second.index], second_scores)
                    cute.arch.fence_view_async_tmem_load()
                    first.release()
                    second.release()
                    index = subtile * _MMA_M + key_row
                    if (subtile + 2) * _MMA_M <= tail_start:
                        self._append_rows(register_scores, umins, frontiers, row_counts, index, lower,
                                          segments, False)
                        self._append_rows(second_scores, umins, frontiers, row_counts, index + _MMA_M, lower,
                                          segments, False)
                    else:
                        self._append_rows(register_scores, umins, frontiers, row_counts, index, lower,
                                          segments, True)
                        self._append_rows(second_scores, umins, frontiers, row_counts, index + _MMA_M, lower,
                                          segments, True)
                    subtile += 2
            if cutlass.const_expr(self.append > 0):
                ring_entries = cutlass.const_expr(self.epi_warps * self.ring)
                ring_u = cute.make_tensor(
                    cute.recast_ptr(samples.iterator, dtype=cutlass.Uint64),
                    cute.make_layout((self.ring_pairs * ring_entries,)),
                )
                ring_w = cute.make_tensor(
                    cute.recast_ptr(samples.iterator + self.ring_pairs * ring_entries * 4, dtype=cutlass.Int32),
                    cute.make_layout((ring_entries,)),
                )
                slot0 = warp_idx * self.ring
                fill = cutlass.Int32(0)
                while subtile < full_subtiles:
                    acc_handle = acc_consumer.wait_and_advance()
                    cute.copy(tmem_copy, tSrc[None, None, None, None, acc_handle.index], register_scores)
                    cute.arch.fence_view_async_tmem_load()
                    acc_handle.release()
                    index = subtile * _MMA_M + key_row
                    if (subtile + 1) * _MMA_M <= tail_start:
                        fill = self._stage_rows(register_scores, umins, frontiers, index, lower, ring_u, ring_w,
                                                slot0, fill, False)
                    else:
                        fill = self._stage_rows(register_scores, umins, frontiers, index, lower, ring_u, ring_w,
                                                slot0, fill, True)
                    if fill > self.ring - 32:
                        self._flush_ring(ring_u, ring_w, slot0, fill, umins, frontiers, row_counts, segments,
                                         lower, lane)
                        fill = cutlass.Int32(0)
                    subtile += 1
                if fill > 0:
                    self._flush_ring(ring_u, ring_w, slot0, fill, umins, frontiers, row_counts, segments, lower, lane)
            else:
                while subtile < full_subtiles:
                    acc_handle = acc_consumer.wait_and_advance()
                    cute.copy(tmem_copy, tSrc[None, None, None, None, acc_handle.index], register_scores)
                    cute.arch.fence_view_async_tmem_load()
                    acc_handle.release()
                    index = subtile * _MMA_M + key_row
                    if cutlass.const_expr(self.mode != 4 and not self.null_epi):
                        if (subtile + 1) * _MMA_M <= tail_start:
                            self._append_rows(register_scores, umins, frontiers, row_counts, index, lower,
                                              segments, False)
                        else:
                            self._append_rows(register_scores, umins, frontiers, row_counts, index, lower,
                                              segments, True)
                    subtile += 1
            if cutlass.const_expr(self.mode == 1):
                for r in cutlass.range_constexpr(self.rows_per_wg):
                    if row_counts[r] > 0:
                        cute.arch.atomic_add(
                            counts.iterator + (row_base + row0 + r) * _K19_SEGS, row_counts[r],
                            sem="relaxed", scope="gpu",
                        )
            if cutlass.const_expr(self.mode in (2, 5)):
                if lane == 0:
                    for r in cutlass.range_constexpr(self.rows_per_wg):
                        if row0 + r < valid_rows:
                            counts[row_base + row0 + r, segment] = row_counts[r]
            if cutlass.const_expr(self.fuse_select):
                # every segment and count of the group is written (bar.sync orders the global writes CTA-wide);
                # the sample buffer becomes the per-warp histograms and the floor histograms the tie lists
                pipeline.NamedBarrier(barrier_id=1, num_threads=self.epi_threads).arrive_and_wait()
                sel_hist = cute.make_tensor(
                    cute.recast_ptr(samples.iterator, dtype=cutlass.Int32), cute.make_layout((self.epi_warps * 528,))
                )
                sel_ties = cute.make_tensor(
                    cute.recast_ptr(hist.iterator, dtype=cutlass.Int64), cute.make_layout((self.epi_warps * _K19_TIES,))
                )
                for item in cutlass.range_constexpr((self.query_group + self.epi_warps - 1) // self.epi_warps):
                    r = warp_idx + item * self.epi_warps
                    if r < self.query_group and r < valid_rows:
                        if cutlass.const_expr(self.skip_sel):
                            if lane == 0:
                                fallback[row_base + r] = cutlass.Int32(0)
                        else:
                            self._select_row(cand, counts, row_base + r, row_completes[r], row_umins[r],
                                             selected, fallback, sel_hist, warp_idx * 528, sel_ties,
                                             warp_idx * _K19_TIES, lane, query.shape[0])


class CandidateSelect:
    """Exact top-512 per row of FloorPrefillTopK's candidates (one warp per row, eight rows per CTA).

    Candidate (u bits << 32) | block; the score is mul.rn(u, s) (production bits) and the order key
    x = (score bits << 32) | (2^32 - 1 - block): larger x = larger score, then smaller block (fast_topk's tie
    rule); every x is distinct. Every candidate scores >= F = mul.rn(u_min, s), so bin = (score bits - F bits)
    >> 13 (1,024 bins of 2^-10 relative width over one octave, the top bin open) orders them. Pass 1: histogram
    -> boundary bin. Pass 2: candidates above it are written, its members gathered and ranked pairwise (a 64-bit
    radix select handles a crowded boundary bin). Loads run sixteen per lane in flight. Rows that fit 512 keep
    0..blocks-1. fallback[row] = blocks for rows needing an exact reselection (fewer than 512 candidates or an
    overflowing segment), else 0."""

    def __init__(self, seg: int):
        self.seg = seg
        self.hist_words = _K19_BINS + _K19_BINS // 32
        self.unroll = 16

    @cute.jit
    def __call__(self, cand: cute.Tensor, counts: cute.Tensor, complete: cute.Tensor, floors: cute.Tensor,
                 selected: cute.Tensor, fallback: cute.Tensor, stream: cuda.CUstream):
        self._kernel(cand, counts, complete, floors, selected, fallback).launch(
            grid=(cute.ceil_div(selected.shape[0], _K19_SEL_WARPS), 1, 1),
            block=(_K19_SEL_WARPS * 32, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _key(self, v):
        """(order key x, score bits) of candidate v."""
        score_bits = _k19_mul_bits(cutlass.Int32(v >> cutlass.Int64(32)), _K19_SCALE_HEX)
        blk = cutlass.Uint32(v & cutlass.Int64(0xFFFFFFFF))
        x = (cutlass.Int64(score_bits) << cutlass.Int64(32)) | cutlass.Int64(cutlass.Uint32(0xFFFFFFFF) - blk)
        return x, score_bits

    @cute.jit
    def _bin(self, score_bits, base):
        return cutlass.min((score_bits - base) >> 13, cutlass.Int32(_K19_BINS - 1))

    @cute.jit
    def _block(self, x):
        return cutlass.Int32(cutlass.Uint32(0xFFFFFFFF) - cutlass.Uint32(x & cutlass.Int64(0xFFFFFFFF)))

    @cute.kernel
    def _kernel(self, cand: cute.Tensor, counts: cute.Tensor, complete: cute.Tensor, floors: cute.Tensor,
                selected: cute.Tensor, fallback: cute.Tensor):
        block_idx, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(tidx // 32)
        smem = utils.SmemAllocator()
        hist = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_K19_SEL_WARPS * self.hist_words,)), 16)
        ties = smem.allocate_tensor(
            cutlass.Int64, cute.make_layout((_K19_SEL_WARPS, _K19_TIES), stride=(_K19_TIES, 1)), 16
        )
        row = block_idx * _K19_SEL_WARPS + warp
        lower = cute.arch.lanemask_lt()
        step = self.unroll * 32
        if row < selected.shape[0]:
            blocks = complete[row]
            seg_counts = cute.make_rmem_tensor((_K19_SEGS,), cutlass.Int32)
            n = cutlass.Int32(0)
            overflow = cutlass.Boolean(False)
            for s in cutlass.range_constexpr(_K19_SEGS):
                c = counts[row, s]
                if c > self.seg:
                    overflow = cutlass.Boolean(True)
                seg_counts[s] = c
                n += c
            segs = [
                cute.make_tensor(cand.iterator + cutlass.Int64(row) * cand.shape[1] + s * self.seg,
                                 cute.make_layout((self.seg,)))
                for s in range(_K19_SEGS)
            ]
            redo = cutlass.Int32(0)
            if blocks <= _TOPK:
                for item in cutlass.range_constexpr(_TOPK // 32):
                    index = lane + item * 32
                    value = cutlass.Int32(-1)
                    if index < blocks:
                        value = index
                    selected[row, index] = value
            elif overflow or n < _TOPK or n > _K19_SEL_MAX:
                redo = blocks
            else:
                base = _k19_mul_bits(floors[row], _K19_SCALE_HEX)
                hbase = warp * self.hist_words
                for j in cutlass.range_constexpr(_K19_BINS // 32):
                    hist[hbase + _k19_pad(lane * (_K19_BINS // 32) + j)] = cutlass.Int32(0)
                cute.arch.sync_warp()
                # pass 1: histogram of score bins
                for s in cutlass.range_constexpr(_K19_SEGS):
                    c = seg_counts[s]
                    view = segs[s]
                    for i0 in cutlass.range(0, c, step):
                        for u in cutlass.range_constexpr(self.unroll):
                            i = i0 + u * 32 + lane
                            x, score_bits = self._key(view[cutlass.min(i, c - 1)])
                            if i < c:
                                cute.arch.atomic_add(
                                    hist.iterator + hbase + _k19_pad(self._bin(score_bits, base)),
                                    cutlass.Int32(1), sem="relaxed", scope="cta",
                                )
                cute.arch.sync_warp()
                bsel, above, count = _k19_find_top(hist, hbase, _K19_BINS // 32, _K19_BINS, _TOPK, lane)
                need = _TOPK - above
                whole = count == need
                if count <= _K19_TIES or whole:
                    # pass 2: write the bins above the boundary (and a boundary bin taken whole), gather its members
                    outpos = cutlass.Int32(0)
                    tpos = cutlass.Int32(0)
                    for s in cutlass.range_constexpr(_K19_SEGS):
                        c = seg_counts[s]
                        view = segs[s]
                        for i0 in cutlass.range(0, c, step):
                            for u in cutlass.range_constexpr(self.unroll):
                                i = i0 + u * 32 + lane
                                x, score_bits = self._key(view[cutlass.min(i, c - 1)])
                                b = self._bin(score_bits, base)
                                take = i < c and (b > bsel or (whole and b == bsel))
                                tie = i < c and not whole and b == bsel
                                m = cutlass.Uint32(cute.arch.vote_ballot_sync(take))
                                if take:
                                    selected[row, outpos + cutlass.Int32(cute.arch.popc(m & lower))] = self._block(x)
                                outpos += cutlass.Int32(cute.arch.popc(m))
                                mt = cutlass.Uint32(cute.arch.vote_ballot_sync(tie))
                                if tie:
                                    ties[warp, tpos + cutlass.Int32(cute.arch.popc(mt & lower))] = x
                                tpos += cutlass.Int32(cute.arch.popc(mt))
                    if not whole:
                        cute.arch.sync_warp()
                        for t in cutlass.range_constexpr(_K19_TIES // 32):
                            j = lane + t * 32
                            xj = cutlass.Int64(0)
                            take = cutlass.Boolean(False)
                            if j < count:
                                xj = ties[warp, j]
                                rank = cutlass.Int32(0)
                                for k in cutlass.range(count):
                                    if ties[warp, k] > xj:
                                        rank += 1
                                take = rank < need
                            m = cutlass.Uint32(cute.arch.vote_ballot_sync(take))
                            if take:
                                selected[row, outpos + cutlass.Int32(cute.arch.popc(m & lower))] = self._block(xj)
                            outpos += cutlass.Int32(cute.arch.popc(m))
                else:
                    # crowded boundary bin: 8-bit radix select over x from the first differing score bit
                    hi = cutlass.Int32(0)
                    for s in cutlass.range_constexpr(_K19_SEGS):
                        c = seg_counts[s]
                        view = segs[s]
                        for i in cutlass.range(lane, c, 32):
                            x, score_bits = self._key(view[i])
                            hi = cutlass.max(hi, score_bits)
                    hi = cute.arch.warp_redux_sync(hi, "max")
                    diff = cutlass.Uint32(hi ^ base)
                    rshift = cutlass.Int32(24)
                    if diff != cutlass.Uint32(0):
                        rshift = ((cutlass.Int32(32 + 31) - cutlass.Int32(cute.arch.clz(diff))) // 8) * 8
                    prefix = cutlass.Int64(0)
                    pmask = cutlass.Int64(0)
                    if rshift < 56:
                        pmask = cutlass.Int64(-1) << cutlass.Int64(rshift + 8)
                        prefix = (cutlass.Int64(hi) << cutlass.Int64(32)) & pmask
                    rneed = cutlass.Int32(_TOPK)
                    done = cutlass.Boolean(False)
                    while not done:
                        cute.arch.sync_warp()
                        for j in cutlass.range_constexpr(8):
                            hist[hbase + _k19_pad(lane * 8 + j)] = cutlass.Int32(0)
                        cute.arch.sync_warp()
                        for s in cutlass.range_constexpr(_K19_SEGS):
                            c = seg_counts[s]
                            view = segs[s]
                            for i in cutlass.range(lane, c, 32):
                                x, score_bits = self._key(view[i])
                                if (x & pmask) == prefix:
                                    digit = cutlass.Int32((x >> cutlass.Int64(rshift)) & cutlass.Int64(0xFF))
                                    cute.arch.atomic_add(
                                        hist.iterator + hbase + _k19_pad(digit), cutlass.Int32(1),
                                        sem="relaxed", scope="cta",
                                    )
                        cute.arch.sync_warp()
                        dsel, dabove, dcount = _k19_find_top(hist, hbase, 8, 256, rneed, lane)
                        rneed -= dabove
                        prefix = prefix | (cutlass.Int64(dsel) << cutlass.Int64(rshift))
                        pmask = pmask | (cutlass.Int64(0xFF) << cutlass.Int64(rshift))
                        if dcount == rneed or rshift == 0:
                            done = cutlass.Boolean(True)
                        else:
                            rshift -= 8
                    # x >= prefix (zero below rshift) holds for exactly 512 candidates
                    outpos = cutlass.Int32(0)
                    for s in cutlass.range_constexpr(_K19_SEGS):
                        c = seg_counts[s]
                        view = segs[s]
                        for i0 in cutlass.range(0, c, 32):
                            i = i0 + lane
                            x, score_bits = self._key(view[cutlass.min(i, c - 1)])
                            take = i < c and x >= prefix
                            m = cutlass.Uint32(cute.arch.vote_ballot_sync(take))
                            if take:
                                selected[row, outpos + cutlass.Int32(cute.arch.popc(m & lower))] = self._block(x)
                            outpos += cutlass.Int32(cute.arch.popc(m))
            if lane == 0:
                fallback[row] = redo


_K19_COMPILED = {}


def k19_compiled(query, keys, request_starts, complete, floors, counts, cand, selected, fallback,
                 query_group: int, epi_wgs: int, k_stages: int, mode: int,
                 sample_stride: int = 16, sample_off: int = 3, z: float = 4.5, pair: bool = None,
                 fuse_select: bool = False, append: int = None, samples: int = _K19_SAMPLES):
    """query / keys: uint8 views of e4m3 (see _operands); floors [rows] int32 (u_min bits);
    counts [rows, 4] int32; cand [rows, cap] int64 (4 segments of cap / 4)."""
    cap = int(cand.shape[1])
    pair = _K19_PAIR if pair is None else pair
    append = _K19_APPEND if append is None else append
    key = (query.device.index, query_group, epi_wgs, k_stages, mode, cap, sample_stride, sample_off, z, pair,
           fuse_select, append, samples)
    compiled = _K19_COMPILED.get(key)
    if compiled is None:
        op = FloorPrefillTopK(query_group, epi_wgs, k_stages, mode, cap, sample_stride, sample_off, z, pair,
                              fuse_select, append, samples)
        compiled = cute.compile(
            op,
            _meta(query, 2),
            _meta(keys, 2),
            _meta(request_starts, 0),
            _meta(complete, 0),
            _meta(floors, 0),
            _meta(counts, 1),
            _meta(cand, 1),
            _meta(selected, 1),
            _meta(fallback, 0),
            int(query.stride(0)),
            int(query.stride(1)),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi --opt-level 3",
        )
        _K19_COMPILED[key] = compiled
    return compiled


def k19_select_compiled(cand, counts, complete, floors, selected, fallback):
    seg = int(cand.shape[1]) // _K19_SEGS
    key = (cand.device.index, "select", seg)
    compiled = _K19_COMPILED.get(key)
    if compiled is None:
        compiled = cute.compile(
            CandidateSelect(seg),
            _meta(cand, 1), _meta(counts, 1), _meta(complete, 0), _meta(floors, 0), _meta(selected, 1),
            _meta(fallback, 0),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi --opt-level 3",
        )
        _K19_COMPILED[key] = compiled
    return compiled


def k19_sample_stride(capacity: int) -> int:
    stride = 16
    while stride * _K19_SAMPLES < capacity:
        stride *= 2
    return stride


def k19_sampling(capacity: int, wide=None) -> tuple:
    """(stride, samples per row) for a call; wide = ((S, N), ...) of SGLANG_QSA_K19_WIDE_SAMPLING or None."""
    stride = k19_sample_stride(capacity)
    for s, n in wide or ():
        if s < stride and s * n >= capacity:
            return s, n
    return stride, _K19_SAMPLES


def k19_select_blocks(query, keys, request_starts, complete, capacity, cfg=None, buffers=None,
                      sample_cfg=None, fuse_select=None, compact=None, append=None, fbskip=None, wide=False):
    """select_blocks' result via the floor selection: sample + floor, append, exact select, then N2 (skip_empty) on the
    rows that need an exact reselection. query / keys e4m3. buffers (tests): dict to receive the work tensors."""
    append_now, cfg_now, fbskip_now, wide_min_rows = _k19_now()
    if cfg is None and 0 < wide_min_rows <= query.shape[0]:
        cfg = _K19_WIDE_CFG
    cfg = tuple(cfg or cfg_now)
    append = append_now if append is None else append
    fbskip = fbskip_now if fbskip is None else fbskip
    if not _K19_LOGGED[0]:
        _K19_LOGGED[0] = True
        logger.info(
            "QSA prefill K19 floor select: on (cfg=%s fused=%d fuse_select=%d pdl=%d append=%d fbskip=%d), first call "
            "rows=%d capacity=%d (SGLANG_QSA_K19_FLOOR_SELECT)",
            cfg, _K19_FUSED, _K19_FUSE_SELECT, _K19_PDL, append, fbskip, query.shape[0], capacity,
        )
    query_group, epi_wgs, k_stages = cfg[:3]
    pair = bool(cfg[3]) if len(cfg) > 3 else None
    rows = query.shape[0]
    device = query.device
    stride, samples = k19_sampling(capacity, _k19_wide_sampling() if wide is False else wide)
    q, k = _operands(query, keys)
    floors = torch.empty(rows, dtype=torch.int32, device=device)
    counts = torch.empty((rows, _K19_SEGS), dtype=torch.int32, device=device)
    cand = torch.empty((rows, _K19_CAND), dtype=torch.int64, device=device)
    selected = torch.empty((rows, _TOPK), dtype=torch.int32, device=device)
    fuse_select = _K19_FUSE_SELECT if fuse_select is None else fuse_select
    fbskip = fbskip and _K19_FUSED and sample_cfg is None and fuse_select
    if fbskip:
        # fallback[rows] counts the rows sent to N2 (append bit 256 in the fused kernel)
        fallback = torch.empty(rows + 1, dtype=torch.int32, device=device)
        fallback[rows:].zero_()
        append |= 256
    else:
        fallback = torch.empty(rows, dtype=torch.int32, device=device)
    s0, s1 = int(q.stride(0)), int(q.stride(1))
    args = (q, k, request_starts, complete, floors, counts, cand, selected, fallback)
    stats = (_K38_STATS or _K38_DUMP) and not torch.cuda.is_current_stream_capturing()
    if stats:
        events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        events[0].record()
    if _K19_FUSED and sample_cfg is None:
        # one kernel: sample + floor, then append (and, with fuse_select, the exact select) per query group
        k19_compiled(*args, query_group, epi_wgs, k_stages, 5, stride, pair=pair, fuse_select=fuse_select,
                     append=append, samples=samples)(*args, s0, s1)
    else:
        fuse_select = False
        sample_group, sample_wgs, sample_stages = sample_cfg or _K19_SAMPLE_CFG
        k19_compiled(*args, sample_group, sample_wgs, sample_stages, 4, stride, samples=samples)(*args, s0, s1)
        k19_compiled(*args, query_group, epi_wgs, k_stages, 2, pair=pair)(*args, s0, s1)
    if not fuse_select:
        k19_select_compiled(cand, counts, complete, floors, selected, fallback)(
            cand, counts, complete, floors, selected, fallback)
    if stats:
        events[1].record()
    if fbskip:
        fallback = fallback[:rows]
    if compact if compact is not None else _K38_COMPACT:
        fb_starts, fb_complete, row_map = k38_compact_rows(request_starts, fallback, counted=fbskip)
        select_blocks(query, keys, fb_starts, fb_complete, capacity, out=selected, skip_empty=True,
                      enable_pdl=_K19_PDL, fallback_ctas=k38_fallback_ctas(device), row_map=row_map,
                      count_slot=fbskip)
    else:
        select_blocks(query, keys, request_starts, fallback, capacity, out=selected, skip_empty=True,
                      enable_pdl=_K19_PDL, fallback_ctas=k38_fallback_ctas(device), count_slot=fbskip)
    if stats:
        events[2].record()
        _k38_record(query, keys, request_starts, complete, capacity, stride, counts, fallback, selected, events)
    if buffers is not None:
        buffers.update(floors=floors, counts=counts, cand=cand, fallback=fallback)
    return selected


def k19_warmup(device: torch.device) -> None:
    """Compile the floor selection's kernels and N2's skip-empty fallback without launching them."""
    q = torch.zeros((8, _HEADS, _HEAD_DIM), dtype=torch.uint8, device=device)
    k = torch.zeros((64, 1, _HEAD_DIM), dtype=torch.uint8, device=device)
    i32 = torch.zeros(8, dtype=torch.int32, device=device)
    counts = torch.zeros((8, _K19_SEGS), dtype=torch.int32, device=device)
    cand = torch.empty((8, _K19_CAND), dtype=torch.int64, device=device)
    selected = torch.empty((8, _TOPK), dtype=torch.int32, device=device)
    query_group, epi_wgs, k_stages = _K19_CFG[:3]
    sample_group, sample_wgs, sample_stages = _K19_SAMPLE_CFG
    args = (q, k, i32, i32, i32, counts, cand, selected, i32)
    fbskip = _K19_FBSKIP and _K19_FUSED and _K19_FUSE_SELECT
    wide = _k19_wide_sampling()
    for stride, samples in ((16, _K19_SAMPLES), (32, _K19_SAMPLES), (64, _K19_SAMPLES)) + (wide or ()):
        if _K19_FUSED:
            for cfg in ((_K19_CFG[:3],) + ((_K19_WIDE_CFG,) if _K19_WIDE_MIN_ROWS > 0 else ())):
                k19_compiled(*args, *cfg, 5, stride, fuse_select=_K19_FUSE_SELECT,
                             append=_K19_APPEND | (256 if fbskip else 0), samples=samples)
        else:
            k19_compiled(*args, sample_group, sample_wgs, sample_stages, 4, stride, samples=samples)
    if not _K19_FUSED:
        k19_compiled(*args, query_group, epi_wgs, k_stages, 2)
    if not (_K19_FUSED and _K19_FUSE_SELECT):
        k19_select_compiled(cand, counts, i32, i32, selected, i32)
    for capacity in (8192, 32768):
        _get_compiled(q, k, i32, i32, selected, _dummy_debug(device.index or 0),
                      _overlap_pipeline(capacity), _K19_PDL, False, True, k38_fallback_ctas(device), _K38_COMPACT,
                      fbskip)
    if _K38_COMPACT:
        k38_compact_rows(i32, i32)
        if fbskip:
            k38_compact_rows(i32[:7], i32[:7], counted=True)


def k38_compact_rows(request_starts: torch.Tensor, fallback: torch.Tensor, counted: bool = False):
    """Flagged rows (fallback > 0) packed to the front in row order, without a host sync: (starts, complete, row_map)
    of the packed rows; the tail has complete 0 (skipped), row_map 0 and row 0's start. One Triton program.
    counted: fallback[rows] (one past the view) holds the flagged-row count; at 0 nothing is packed, and the count of
    packed rows goes to complete[rows] for N2's count_slot either way."""
    rows = fallback.shape[0]
    # Row pitch padded to 32 so each output starts 128-B aligned: the select kernel is compiled with 16-B aligned
    # int32 operands (TVM-FFI rejects out[1] / out[2] at offsets 4 * rows / 8 * rows when rows % 4 != 0).
    pitch = -(-(rows + counted) // 32) * 32
    out = torch.empty((3, pitch), dtype=torch.int32, device=fallback.device)
    if counted:
        _k38_pack_counted()[(1,)](fallback, request_starts, out[0], out[1], out[2], rows, BLOCK=4096, num_warps=8)
    else:
        _k38_pack()[(1,)](fallback, request_starts, out[0], out[1], out[2], rows, BLOCK=4096, num_warps=8)
    return out[0, :rows], out[1, :rows], out[2, :rows]


@functools.lru_cache(maxsize=None)
def _k38_pack_counted():
    import triton
    import triton.language as tl

    @triton.jit
    def pack_counted(fallback_ptr, starts_ptr, out_starts_ptr, out_complete_ptr, row_map_ptr, rows,
                     BLOCK: tl.constexpr):
        # _k38_pack's body, run only when the fused kernel counted a flagged row
        flagged = tl.load(fallback_ptr + rows)
        if flagged > 0:
            offs = tl.arange(0, BLOCK)
            carry = 0
            for base in range(0, rows, BLOCK):
                idx = base + offs
                live = idx < rows
                fb = tl.load(fallback_ptr + idx, mask=live, other=0)
                flag = (fb > 0).to(tl.int32)
                pos = carry + tl.cumsum(flag, 0) - flag
                keep = live & (flag > 0)
                tl.store(row_map_ptr + pos, idx, mask=keep)
                tl.store(out_complete_ptr + pos, fb, mask=keep)
                tl.store(out_starts_ptr + pos, tl.load(starts_ptr + idx, mask=keep, other=0), mask=keep)
                carry += tl.sum(flag, 0)
            first = tl.load(starts_ptr)
            for base in range(0, rows, BLOCK):
                idx = base + offs
                tail = (idx < rows) & (idx >= carry)
                tl.store(row_map_ptr + idx, tl.zeros_like(idx), mask=tail)
                tl.store(out_complete_ptr + idx, tl.zeros_like(idx), mask=tail)
                tl.store(out_starts_ptr + idx, tl.zeros_like(idx) + first, mask=tail)
            tl.store(out_complete_ptr + rows, carry)
        else:
            tl.store(out_complete_ptr + rows, flagged)

    return pack_counted


@functools.lru_cache(maxsize=None)
def _k38_pack():
    import triton
    import triton.language as tl

    @triton.jit
    def pack(fallback_ptr, starts_ptr, out_starts_ptr, out_complete_ptr, row_map_ptr, rows, BLOCK: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        carry = 0
        for base in range(0, rows, BLOCK):
            idx = base + offs
            live = idx < rows
            fb = tl.load(fallback_ptr + idx, mask=live, other=0)
            flag = (fb > 0).to(tl.int32)
            pos = carry + tl.cumsum(flag, 0) - flag
            keep = live & (flag > 0)
            tl.store(row_map_ptr + pos, idx, mask=keep)
            tl.store(out_complete_ptr + pos, fb, mask=keep)
            tl.store(out_starts_ptr + pos, tl.load(starts_ptr + idx, mask=keep, other=0), mask=keep)
            carry += tl.sum(flag, 0)
        first = tl.load(starts_ptr)
        for base in range(0, rows, BLOCK):
            idx = base + offs
            tail = (idx < rows) & (idx >= carry)
            tl.store(row_map_ptr + idx, tl.zeros_like(idx), mask=tail)
            tl.store(out_complete_ptr + idx, tl.zeros_like(idx), mask=tail)
            tl.store(out_starts_ptr + idx, tl.zeros_like(idx) + first, mask=tail)

    return pack


def k38_fallback_ctas(device: torch.device) -> int:
    if _K38_FB_CTAS > 0:
        return _K38_FB_CTAS
    if _K38_FB:
        return _sm_count(device.index if device.index is not None else torch.cuda.current_device())
    return _K19_FALLBACK_CTAS


@functools.lru_cache(maxsize=None)
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


# ---- Bench instrumentation (SGLANG_QSA_K38_STATS / SGLANG_QSA_K38_DUMP; off in production) ----
_K38_STATE = {"n": 0, "pending": [], "file": None, "dumps": 0}
# complete-block bins for the per-bin fallback histogram: <= 2K, (2K, 8K], (8K, 24,576] (98K tokens), (24,576, 49,152], > 49,152
_K38_BINS = (2048, 8192, 24576, 49152)
_K38_FIELDS = ("rows", "big_rows", "fb_rows", "fb_over", "fb_lt", "fb_gt", "fb_crowd", "fb_win8", "fb_win16",
               "fb_complete_sum", "cand_sum_big") + tuple(f"bin{i}_rows" for i in range(5)) + tuple(
               f"bin{i}_fb" for i in range(5))


def _k38_stats_tensor(complete, counts, fallback):
    rows = complete.shape[0]
    big = complete > _TOPK
    fb = fallback > 0
    n = counts.sum(1)
    over = (counts > (_K19_CAND // _K19_SEGS)).any(1) & fb
    lt = fb & ~over & (n < _TOPK)
    gt = fb & ~over & ~lt & (n > _K19_SEL_MAX)
    crowd = fb & ~over & ~lt & ~gt
    fbi = fb.to(torch.int32)
    w8 = torch.nn.functional.pad(fbi, (0, (-rows) % 8)).view(-1, 8).amax(1).sum()
    w16 = torch.nn.functional.pad(fbi, (0, (-rows) % 16)).view(-1, 16).amax(1).sum()
    bins = torch.bucketize(complete, torch.tensor(_K38_BINS, dtype=complete.dtype, device=complete.device))
    onehot = torch.nn.functional.one_hot(bins.long(), 5) * big.unsqueeze(1)
    vals = [torch.tensor(rows, device=complete.device), big.sum(), fb.sum(), over.sum(), lt.sum(), gt.sum(), crowd.sum(),
            w8, w16, (complete.long() * fb).sum(), (n.long() * big).sum()]
    vals = torch.stack([v.long() for v in vals])
    return torch.cat([vals, onehot.sum(0).long(), (onehot * fb.unsqueeze(1)).sum(0).long()])


def _k38_record(query, keys, request_starts, complete, capacity, stride, counts, fallback, selected, events):
    import json
    import time

    st = _K38_STATE
    n = st["n"]
    st["n"] += 1
    vals = _k38_stats_tensor(complete, counts, fallback)
    host = torch.empty(vals.shape, dtype=vals.dtype, pin_memory=True)
    host.copy_(vals, non_blocking=True)
    done = torch.cuda.Event()
    done.record()
    rec = {"n": n, "t": time.time(), "capacity": int(capacity), "stride": stride,
           "fb_ctas": k38_fallback_ctas(query.device)}
    st["pending"].append((rec, host, events, done))
    if _K38_DUMP and st["dumps"] < _K38_DUMP_MAX and n % _K38_DUMP_EVERY == 0 and query.shape[0] >= 4096:
        st["dumps"] += 1
        os.makedirs(_K38_DUMP, exist_ok=True)
        torch.save({"q": query.view(torch.uint8).cpu(), "keys": keys.view(torch.uint8).cpu(),
                    "starts": request_starts.cpu(), "complete": complete.cpu(), "capacity": int(capacity),
                    "fallback": fallback.cpu(), "counts": counts.cpu(), "selected": selected.cpu(), "n": n},
                   os.path.join(_K38_DUMP, f"sel-{os.getpid()}-{n:06d}.pt"))
    if st["file"] is None and _K38_STATS:
        os.makedirs(_K38_STATS, exist_ok=True)
        st["file"] = open(os.path.join(_K38_STATS, f"k38stats-{os.getpid()}.jsonl"), "a", buffering=1)
    keep = []
    for r, h, ev, d in st["pending"]:
        if not d.query():
            keep.append((r, h, ev, d))
            continue
        r.update(zip(_K38_FIELDS, h.tolist()))
        r["fused_ms"] = round(ev[0].elapsed_time(ev[1]), 4)
        r["fb_ms"] = round(ev[1].elapsed_time(ev[2]), 4)
        if st["file"] is not None:
            st["file"].write(json.dumps(r) + "\n")
    st["pending"] = keep
