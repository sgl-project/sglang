# SPDX-License-Identifier: Apache-2.0
"""Optional TP4 gfx950 decode indexer on replicated NVFP4 index pages.

The four ranks exchange E4M3 queries and push uniquely owned block scores
into the query owner's buffer. The physical page numbers remain unsharded.
Use a second selection window for graph bounds above 1M, including the
linear verification lookahead. No host reads of sequence lengths.
"""
from __future__ import annotations

import functools
import os
import logging

import torch
import triton
import triton.language as tl

from sglang.srt.layers.attention.minimax_sparse_ops.amd_verify import (
    _index_pages,
    _page_table,
)

PAGE = 128
SLOTS = 8192
WINDOW = PAGE * SLOTS
REQUESTS = 256
logger = logging.getLogger(__name__)


def windows(bound):
    if not 0 < bound <= 2 * WINDOW:
        raise ValueError(f"AKR CP requires 1..{2 * WINDOW} tokens, got {bound}")
    blocks = (bound + PAGE - 1) // PAGE
    first = min(SLOTS, 64 << (((blocks + 63) // 64 - 1).bit_length()))
    remain = max(0, blocks - SLOTS)
    second = 64 << (((remain + 63) // 64 - 1).bit_length()) if remain else 0
    return first, second, remain


@triton.jit
def _merge_top16(
    score, first, second, lengths, stride, EXTRA: tl.constexpr
):
    """Merge a split at logical block 8192 with the full 14-bit block ID.

    The first set already contains 16 live blocks for every row entering
    this branch. The ranks of the 16 largest valid composite keys are unique.
    """
    row = tl.program_id(0)
    nblk = (tl.load(lengths + row) + 127) // 128
    if nblk > 8192:
        lane = tl.arange(0, 32)
        head = tl.load(first + row * 16 + lane, mask=lane < 16, other=-1)
        if EXTRA <= 16:
            tail = lane - 16
        else:
            tail = tl.load(second + row * 16 + (lane % 16))
        block = tl.where(lane < 16, head, tl.where(tail >= 0, tail + 8192, -1))
        valid = (block >= 0) & (block < nblk)
        # Each 64-block strip stores ranks 0,1,2,3 with 16 scores each.
        slot = (block // 64) * 64 + (block % 4) * 16 + (block % 64) // 4
        v = tl.load(score + row * stride + slot, mask=valid, other=-float("inf"))
        bits = v.to(tl.int32, bitcast=True)
        # NaNs tie with -inf. Keep the library's -0 < +0 ordering.
        bits = tl.where((bits & 0x7FFFFFFF) > 0x7F800000, -8388608, bits)
        ordered = bits ^ ((bits >> 31) & 0x7FFFFFFF)
        key = (ordered.to(tl.int64) << 16) | block.to(tl.int64)
        key = tl.where(valid, key, -(1 << 55))
        rank = tl.sum((key[:, None] < key[None, :]).to(tl.int32), axis=1)
        tl.store(first + row * 16 + rank, block, mask=valid & (rank < 16))


@functools.cache
def _report_fp8_dispatch():
    logging.getLogger(__name__).info("M3.1 consuming FP8 TP4 verify index queries and NVFP4 pages")



@triton.jit
def _plain_merge_top16(
    score, first, second, lengths, stride, EXTRA: tl.constexpr
):
    row = tl.program_id(0)
    nblk = (tl.load(lengths + row) + 127) // 128
    if nblk > 8192:
        lane = tl.arange(0, 32)
        head = tl.load(first + row * 16 + lane, mask=lane < 16, other=-1)
        if EXTRA <= 16:
            tail = lane - 16
        else:
            tail = tl.load(second + row * 16 + (lane % 16))
        block = tl.where(lane < 16, head, tl.where(tail >= 0, tail + 8192, -1))
        valid = (block >= 0) & (block < nblk)
        slot = block
        v = tl.load(score + row * stride + slot, mask=valid, other=-float("inf"))
        bits = v.to(tl.int32, bitcast=True)
        bits = tl.where((bits & 0x7FFFFFFF) > 0x7F800000, -8388608, bits)
        ordered = bits ^ ((bits >> 31) & 0x7FFFFFFF)
        key = (ordered.to(tl.int64) << 16) | block.to(tl.int64)
        key = tl.where(valid, key, -(1 << 55))
        rank = tl.sum((key[:, None] < key[None, :]).to(tl.int32), axis=1)
        tl.store(first + row * 16 + rank, block, mask=valid & (rank < 16))


@functools.cache
def _report_local_small(bs: int, rank: int):
    logger.info("M31_V5_SMALL_SCORES active bs=%d rank=%d (rank-local QL8)", bs, rank)



@functools.cache
def _adapt_top16_exe():
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    m31_wide_top16 = _require_amd_op("indexer.minimax_m31.nvfp4.d128_p128_top16.wide_top16")
    return m31_wide_top16.compile_top16_v3("adapt_c1_c4_c8")


@functools.cache
def _report_adapt_top16(rows: int, width: int):
    logger.info("M31_V6_ADAPT_TOP16 active rows=%d width=%d (1-launch adapt_c1_c4_c8)", rows, width)


class IndexPool:
    """One collective at backend startup. All calls for this pool are serialized."""

    def __init__(self, group, bound, draft_rows):
        from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
        IndexSplit4RankOwned = _require_amd_op("indexer.minimax_m31.nvfp4.d128_p128_top16.split4_host").IndexSplit4RankOwned

        if group.world_size != 4 or draft_rows not in (4, 8):
            raise ValueError("AKR decode CP requires TP4 with 4 or 8 linear verify rows")
        import ctypes
        import os

        from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
        hip_ipc = _require_amd_op("indexer.minimax_m31.nvfp4.d128_p128_top16.hip_ipc")

        # ROCm 10 images can have multiple HIP libraries mapped. Allocation on
        # device zero for every rank can silently route all IPC through one GPU.
        lib = hip_ipc._hip()
        torch_lib = ctypes.CDLL(torch._C.__file__, mode=os.RTLD_NOLOAD)
        ordinal = ctypes.c_int(-1)
        if (
            ctypes.cast(lib.hipGetDevice, ctypes.c_void_p).value
            != ctypes.cast(torch_lib.hipGetDevice, ctypes.c_void_p).value
            or lib.hipGetDevice(ctypes.byref(ordinal))
            or ordinal.value != torch.cuda.current_device()
        ):
            raise RuntimeError("AKR index IPC must bind the active PyTorch HIP runtime")
        logger.info("M3.1 AKR index IPC verified HIP device %d", ordinal.value)
        if WINDOW < bound <= WINDOW + 256:
            bound = WINDOW
        self.bound = bound
        self.draft_rows = draft_rows
        a, b, _ = windows(bound)
        self.cp = IndexSplit4RankOwned(
            group.rank_in_group, group.cpu_group, group.device,
            REQUESTS * draft_rows, a + b, draft_rows,
        )
        self._m31_local = (
            torch.empty(16 * (a + b), device=group.device, dtype=torch.float32)
            if draft_rows == 8 else None
        )
        logger.info(
            "M3.1 AKR decode CP on replicated NVFP4 index pages, %d rows/req, "
            "full bound %d tokens (%d + %d score slots)",
            draft_rows, bound, a, b,
        )

    def warmup(self):
        """Compile the small/large request, standalone and extended selectors."""
        dev = self.cp.device
        pages = torch.zeros((1, 128, 72), device=dev, dtype=torch.uint8)
        # Use the score-only variant even below 128 rows so it has the same
        # contract at all graph bounds and no marker buffer protocol.
        for n in (1, 2, 3, 17, 33, 64, 512 // self.draft_rows + 1):
            rows = n * self.draft_rows
            query = torch.zeros((rows, 128), dtype=torch.float8_e4m3fn, device=dev)
            lens = torch.arange(1, self.draft_rows + 1, device=dev, dtype=torch.int32)
            lengths = lens.repeat(n)
            req_ids = torch.zeros((n,), device=dev, dtype=torch.int32)
            table = torch.zeros((1, self.bound), device=dev, dtype=torch.int32)
            step = IndexStep(self, table, req_ids, lengths, self.bound)
            step.select(query, pages, 0, 1)
        if os.getenv("M31_V19_PROLOGUE_SELECT16", "1") != "0" and self.draft_rows == 8:
            from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
            fused = _require_amd_op("attention.minimax_m31.nvfp4.sparse_decode_fused")
            _raw = torch.zeros((2, 18432), dtype=torch.uint8, device=dev)
            class _WarmCache:
                page_size = 128
                num_heads = 1
                def __init__(self, off):
                    self.payload = _raw[:, off : off + 8192].as_strided((2, 1, 128, 64), (18432, 8192, 64, 1))
                    self.scales = _raw[:, off + 8192 : off + 9216].as_strided((2, 1, 128, 8), (18432, 1024, 8, 1))
                def payload_strides(self):
                    return (self.payload.stride(0), self.payload.stride(1), self.payload.stride(2))
                def scale_strides(self):
                    return (self.scales.stride(0), self.scales.stride(1), self.scales.stride(2))
            _kc, _vc = _WarmCache(0), _WarmCache(9216)
            _q = torch.zeros((8, 16, 128), dtype=torch.bfloat16, device=dev)
            _r2t = torch.zeros((1, 128), dtype=torch.int32, device=dev)
            _sl = torch.ones((8,), dtype=torch.int32, device=dev)
            _fl = torch.ones((1,), dtype=torch.int32, device=dev)
            _sid = torch.zeros((8,), dtype=torch.int32, device=dev)
            _tk = torch.zeros((1, 8, 16), dtype=torch.int32, device=dev)
            _sc = torch.zeros((1, 8, 64), dtype=torch.float32, device=dev)
            for _sp in (4, 8):
                for _oq in ("", "mxfp8_o"):
                    fused.flash_decode_nvfp4_fused(
                        _q, _kc, _vc, _r2t, _sl, _sid, 128, _tk, 128.0 ** -0.5, 1.0, _oq,
                        splits=_sp, index_score=_sc, final_seq_lens=_fl, index_max_seq_len=128,
                    )
        torch.cuda.synchronize(dev)


class IndexStep:
    """Per-step metadata shared by the verify layers, inside eager or graph mode."""

    def __init__(self, pool, req_to_token, req_ids, lengths, bound):
        n, d = req_ids.numel(), pool.draft_rows
        if WINDOW < bound <= WINDOW + 256 and pool.bound == WINDOW:
            bound = WINDOW
        if (
            not 1 <= n <= REQUESTS
            or lengths.numel() != n * d
            or lengths.ndim != 1
            or req_ids.ndim != 1
            or not 0 < bound <= pool.bound
            or bound > req_to_token.shape[1]
        ):
            raise ValueError("Invalid AKR TP4 indexer row geometry or page-table bound")
        self.cp = pool.cp
        self._m31_bound = bound
        self._m31_local = pool._m31_local
        self.rows = n * d
        self.first, self.second, self.extra = windows(bound)
        self.width = self.first + self.second
        self.table = _page_table(req_to_token, req_ids, bound)
        self.lengths = lengths.to(torch.int32).contiguous()
        self.final = self.lengths[d - 1 :: d].contiguous()
        # Clip each individual row for its selector, never the scoring call.
        # A request can straddle the 1M boundary between two draft rows.
        self.head_lens = self.lengths.clamp_max(WINDOW) if self.extra else self.lengths
        self.tail_lens = (
            (self.lengths - WINDOW).clamp_min(0) if self.extra > 16 else None
        )

    def select(self, iq, pages, init_blocks, local_blocks, *, defer_top16: bool = False):
        from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
        index_topk_decode_indices = _require_amd_op("indexer.minimax_m31.nvfp4.d128_p128_top16.topk").index_topk_decode_indices

        if (
            os.getenv("M31_SMALL_SCORES", "1") != "0"
            and self.cp.query_len == 8
            and self.rows in (8, 16)
            and self._m31_local is not None
            and init_blocks == 0
            and local_blocks == 1
            and self.extra <= 16
        ):
            from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
            _op_mod = _require_amd_op("indexer.minimax_m31.nvfp4.d128_p128_top16.score_decode")
            nvfp4_index_score_rows = _op_mod.nvfp4_index_score_rows
            nvfp4_index_top16_from_scores = _op_mod.nvfp4_index_top16_from_scores
            scores = self._m31_local[: self.rows * self.width].view(1, self.rows, self.width)
            nvfp4_index_score_rows(
                iq[:, None, :], pages, scores, self.table, self.final, 0, 1,
                query_len=8, max_seq_len=self._m31_bound,
            )
            top = torch.empty((1, self.rows, 16), dtype=torch.int32, device=iq.device)
            if defer_top16 and self.extra == 0 and os.getenv("M31_V19_PROLOGUE_SELECT16", "1") != "0":
                top._m31_prologue = (scores, self.final, self._m31_bound)
                _report_local_small(self.rows // 8, self.cp.rank)
                return top
            nvfp4_index_top16_from_scores(
                scores, self.final, top, rows=self.rows, query_len=8,
                max_seq_len=min(self._m31_bound, WINDOW),
            )
            if self.extra:
                _plain_merge_top16[(self.rows,)](
                    scores, top, top, self.lengths, scores.stride(1),
                    EXTRA=1, num_warps=1,
                )
            _report_local_small(self.rows // 8, self.cp.rank)
            return top
        _fused_v17 = os.getenv("M31_V18_FUSED_V17_TOPK", "1") != "0"
        _tk_max = 1024 if _fused_v17 else int(os.getenv("M31_V16_TK_MAX_ROWS", "0"))
        if (
            os.getenv("M31_SEVEN_TOPK", "1") != "0"
            and (
                (self.cp.query_len == 8 and 8 <= self.rows <= _tk_max)
                or (self.cp.query_len == 4 and 4 <= self.rows <= _tk_max)
            )
            and 0 < self.width <= self.cp.max_width
            and self.width <= 16384
            and self.width % 64 == 0
        ):
            from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
            host = _require_amd_op("indexer.minimax_m31.nvfp4.d128_p128_top16.split4_host")

            top = torch.empty((1, self.rows, 16), dtype=torch.int32, device=iq.device)
            _d_ptrs = self.cp.ping_ptrs if _fused_v17 else self.cp.mark_ptrs
            _d_bytes = self.cp.ping_slot_bytes if _fused_v17 else self.rows * self.width * 4
            host.nvfp4_index_score_decode_rank_owned_push(
                iq, pages, _d_ptrs, self.width, _d_bytes,
                self.table, self.final, init_blocks, local_blocks, self.cp.rank,
                self.cp.counts, self.cp.flag_ptrs, self.cp.iq_ptrs, self.cp.max_rows,
                query_len=self.cp.query_len, sharded=False,
                topk_idx=top, max_seq_len=self.width * PAGE,
            )
            return top
        scores = self.cp.score_push(
            iq, pages, self.table, self.final, init_blocks, local_blocks,
            self.width, sharded=False,
        )
        top = torch.empty((1, self.rows, 16), dtype=torch.int32, device=iq.device)
        if (
            os.getenv("M31_V6_ADAPT_TOP16", "1") != "0"
            and 0 < self.width <= 16384
            and self.width % 64 == 0
        ):
            from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
            m31_wide_top16 = _require_amd_op("indexer.minimax_m31.nvfp4.d128_p128_top16.wide_top16")
            m31_wide_top16.run_wide_top16(
                _adapt_top16_exe(), scores, top, self.lengths, self.width, query_len=1
            )
            _report_adapt_top16(self.rows, self.width)
            return top
        index_topk_decode_indices(
            scores, top, self.head_lens, max_seq_len=self.first * PAGE,
            query_len=1, rank_owned_order=True,
        )
        if self.extra:
            tail = top
            if self.extra > 16:
                tail = torch.empty_like(top)
                index_topk_decode_indices(
                    scores[..., SLOTS:], tail, self.tail_lens,
                    max_seq_len=self.second * PAGE, query_len=1, rank_owned_order=True,
                )
            _merge_top16[(self.rows,)](
                scores, top, tail, self.lengths, scores.stride(1),
                EXTRA=1 if self.extra <= 16 else 17, num_warps=1,
            )
        return top

    supports_prologue_select = True

    def __call__(self, q, cache, seq_lens, init_blocks, local_blocks, *, defer_top16: bool = False):
        if q.shape != (self.rows, 1, 128) or seq_lens.numel() != self.rows:
            raise ValueError("AKR CP requires one query head per TP4 rank")
        _report_fp8_dispatch()
        pages = _index_pages(cache)
        iq = q.reshape(self.rows, 128).to(torch.float8_e4m3fn).contiguous()
        return self.select(iq, pages, init_blocks, local_blocks, defer_top16=defer_top16)
