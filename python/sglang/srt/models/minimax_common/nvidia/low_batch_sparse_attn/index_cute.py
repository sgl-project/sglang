# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM's
# vllm/models/minimax_m3/nvidia/specialized_decode/attention/indexer_cute.py.
"""The step's page list and the index scores of the low-batch sparse
attention, in CuTe DSL.

A request whose last query has more than 15 history pages gets every query
row's score of every one of those pages: the maximum over the page's 128
tokens of the dot product of the E4M3 index query with the NVFP4 index keys
(E4M3-rounded, see ``ptx``), accumulated in FP32. A request with at most 15
history pages attends all of them and is not scored.

``PageList`` runs once a decode step. It lists the pages to score, flattened
in request order, as (request * 8192 + page, physical page) after their
count, and writes each query row's record for the attention.

``IndexScores`` runs once a layer on a persistent grid of ``ctas`` CTAs of
eight warps. CTA ``c`` takes list entries ``c``, ``c + ctas``, ..., a page a
step; each warp scores 16 of the page's tokens against the request's (up to
eight) query rows with eight m16n8k16 MMAs. The TMA unit copies each page and
its request's query rows into one of ``STAGES`` shared memory stages ahead of
the warps, and after every 32 pages the CTA writes their scores, each with
its physical page, for the ranking.

Both read the lengths and the page table from device memory only, so one CUDA
graph serves every context length: the grids depend on the device and the
request count.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32

from .ptx import (
    bulk_copy,
    e4m3x4_f16,
    ld_s32,
    ld_s32x2,
    ld_shared_u32,
    ld_shared_u32x4,
    mma_f16,
    nvfp4_f16x8,
    scales_x4,
    st_f32_s32,
    st_s32,
    st_s32x2,
)
from .shapes import (
    CODE_BYTES,
    HEAD_DIM,
    HISTORY,
    MAX_QUERY_LEN,
    PAGE,
    RECORD_BYTES,
    SCORE_STRIDE,
    SLOT_BYTES,
    TOPK,
)

WARPS = 8
THREADS = WARPS * 32
STAGES = 4
STAGE_BYTES = SLOT_BYTES + MAX_QUERY_LEN * HEAD_DIM  # a page, its query rows
LIST_SPLIT = 8  # PageList CTAs a request
LIST_SPAN = SCORE_STRIDE // LIST_SPLIT  # list entries one of them writes


@cute.jit
def scored_pages(length: Int32) -> Int32:
    """History pages a request of ``length`` tokens scores: those of its last
    query when there are more than 15, else none."""
    pages = Int32(0)
    if length > 0:
        history = (length - 1) // PAGE
        if history > HISTORY:
            pages = history
    return pages


class PageList:
    """The step's page list (module docstring) and each query row's record.

    Record words 0-15 are the physical pages of the row's 16 slots, -1 when
    unused: slots 0-14 hold the history pages of a row with at most 15 (the
    attention ranks the others) and slot 15 the local page. Word 16 is the
    row's history page count when it ranks them (else 0), word 17 its position
    in its local page.

    A grid of (requests, ``LIST_SPLIT``) CTAs: CTA (b, y) lists request b's
    pages ``LIST_SPAN y`` onwards and CTA (b, 0) writes b's records.
    """

    @cute.jit
    def __call__(
        self,
        page_table: Int64,
        table_stride: Int32,
        seq_lens: Int64,
        work: Int64,
        records: Int64,
        num_reqs: Int32,
        query_len: Int32,
        stream: cuda.CUstream,
    ):
        """Addresses: ``page_table`` int32 rows ``table_stride`` entries
        apart; ``seq_lens`` int32 [requests], each including its queries."""
        self.kernel(
            page_table, table_stride, seq_lens, work, records, num_reqs, query_len
        ).launch(
            grid=(num_reqs, LIST_SPLIT, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        page_table: Int64,
        table_stride: Int32,
        seq_lens: Int64,
        work: Int64,
        records: Int64,
        num_reqs: Int32,
        query_len: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        b, y, _ = cute.arch.block_idx()
        lane = tid % 32
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        # Lane r holds request r's length; a warp scan gives every request's
        # first list entry and the total.
        length = Int32(0)
        if lane < num_reqs:
            length = ld_s32(seq_lens + Int64(lane) * 4)
        pages = scored_pages(length)
        through = pages
        for d in cutlass.range_constexpr(5):
            below = cute.arch.shuffle_sync_up(through, 1 << d)
            if lane >= (1 << d):
                through = through + below
        total = cute.arch.shuffle_sync(through, 31)
        first = cute.arch.shuffle_sync(through - pages, b)
        count = cute.arch.shuffle_sync(pages, b)
        length = cute.arch.shuffle_sync(length, b)
        if (b == 0) & (y == 0) & (tid == 0):
            st_s32x2(work, total, total)
        row = page_table + Int64(b) * Int64(table_stride) * 4
        if y * LIST_SPAN < count:
            self.list_pages(row, work, b, y * LIST_SPAN + tid, first, count)
        if y == 0:
            self.write_records(row, records, b, length, query_len, tid)

    @cute.jit
    def list_pages(
        self, row: Int64, work: Int64, b: Int32, j0: Int32, first: Int32, count: Int32
    ):
        """Entries ``j0 + 256 u`` below ``count``, their table loads in
        flight together."""
        phys = cute.make_rmem_tensor((LIST_SPAN // THREADS,), Int32)
        for u in cutlass.range_constexpr(LIST_SPAN // THREADS):
            phys[u] = ld_s32(row + Int64(cute.min(j0 + THREADS * u, count - 1)) * 4)
        for u in cutlass.range_constexpr(LIST_SPAN // THREADS):
            j = j0 + THREADS * u
            if j < count:
                entry = work + Int64(first + j + 1) * 8
                st_s32x2(entry, b * SCORE_STRIDE + j, phys[u])

    @cute.jit
    def write_records(
        self,
        row: Int64,
        records: Int64,
        b: Int32,
        length: Int32,
        query_len: Int32,
        tid: Int32,
    ):
        """Thread ``tid`` writes word ``tid % 16`` of request ``b``'s query
        ``tid // 16`` and, from slot 0's thread, words 16 and 17."""
        i = tid // TOPK
        k = tid % TOPK
        if i < query_len:
            pos = length - query_len + i
            local = pos // PAGE
            live = (length > 0) & (pos >= 0)
            phys = Int32(-1)
            if live:
                if k == HISTORY:
                    phys = ld_s32(row + Int64(local) * 4)
                elif (local <= HISTORY) & (k < local):
                    phys = ld_s32(row + Int64(k) * 4)
            at = records + Int64(b * query_len + i) * RECORD_BYTES
            st_s32(at + 4 * k, phys)
            if k == 0:
                ranked = Int32(0)
                if live & (local > HISTORY):
                    ranked = local
                st_s32x2(at + 4 * TOPK, ranked, pos % PAGE)


class IndexScores:
    """``scores[row, page]`` of the listed pages (module docstring)."""

    def __init__(self, ctas: int) -> None:
        self.ctas = ctas

    @cute.jit
    def __call__(
        self,
        index_q: Int64,
        cache: Int64,
        page_stride: Int64,
        work: Int64,
        scores: Int64,
        query_len: Int32,
        stream: cuda.CUstream,
    ):
        """Addresses: ``index_q`` E4M3 [rows, 128]; ``cache`` NVFP4 index
        pages ``page_stride`` bytes apart; ``work`` the step's page list;
        ``scores`` (FP32 score, int32 physical page) [rows, 8192]."""
        self.kernel(index_q, cache, page_stride, work, scores, query_len).launch(
            grid=(self.ctas, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        index_q: Int64,
        cache: Int64,
        page_stride: Int64,
        work: Int64,
        scores: Int64,
        query_len: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        lane = tid % 32
        g = lane // 4
        t = lane % 4
        smem = cutlass.utils.SmemAllocator()
        stages = smem.allocate_array(
            cutlass.Uint8, STAGES * STAGE_BYTES, byte_alignment=128
        )
        full = smem.allocate_array(cutlass.Int64, STAGES, byte_alignment=8)
        best_of = smem.allocate_tensor(Float32, cute.make_layout((32, WARPS, 8)), 16)
        batch = smem.allocate_tensor(Int32, cute.make_layout((2, 32)), 16)
        # Query columns past the request's rows are zero.
        keep = Uint32(0xFFFFFFFF)
        if g >= query_len:
            keep = Uint32(0)
        if tid == 0:
            for s in cutlass.range_constexpr(STAGES):
                cute.arch.mbarrier_init(full + s, 1)
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        # This lane's pieces of a stage: the keys of tokens 16 warp + g and
        # + 8 (bytes 16t ..: dims 32t .. 32t + 31), their scale words, and
        # query row g.
        token = warp * 16 + g
        key_at = token * 64 + 16 * t
        scale_at = CODE_BYTES + token * 8 + 4 * (t // 2)
        query_at = SLOT_BYTES + cute.min(g, query_len - 1) * HEAD_DIM + 32 * t
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()

        total = ld_s32(work)
        steps = Int32(0)
        if cta < total:
            steps = (total - cta + self.ctas - 1) // self.ctas
        # The query's B fragments, converted again only when the request
        # changes from one page to the next.
        query = cute.make_rmem_tensor((8, 2), Uint32)
        query_of = Int32(-1)
        for first in cutlass.range(0, steps, 32, unroll=1):
            key, phys = ld_s32x2(
                work + (Int64(cta) + Int64(first + lane) * self.ctas + 1) * 8
            )
            count = cute.min(steps - first, 32)
            if warp == 0:
                batch[0, lane] = key
                batch[1, lane] = phys
            cute.arch.sync_warp()
            if tid == 0:
                for s in cutlass.range_constexpr(STAGES):
                    if s < count:
                        self.issue(
                            stages.toint(),
                            full,
                            s,
                            batch,
                            index_q,
                            cache,
                            page_stride,
                            query_len,
                        )
            for k in cutlass.range(count, unroll=1):
                at = stages.toint() + (k % STAGES) * STAGE_BYTES
                cute.arch.mbarrier_wait(full + k % STAGES, (first + k) // STAGES % 2)
                a0 = ld_shared_u32x4(at + key_at)
                a1 = ld_shared_u32x4(at + key_at + 8 * 64)
                s0 = ld_shared_u32(at + scale_at) >> (16 * (t % 2))
                s1 = ld_shared_u32(at + scale_at + 8 * 8) >> (16 * (t % 2))
                request = batch[0, k] // SCORE_STRIDE
                if request != query_of:
                    self.convert_query(at + query_at, keep, query)
                    query_of = request
                # Every warp has read the stage: refill it.
                cute.arch.sync_threads()
                if (tid == 0) & (k + STAGES < count):
                    self.issue(
                        stages.toint(),
                        full,
                        k + STAGES,
                        batch,
                        index_q,
                        cache,
                        page_stride,
                        query_len,
                    )
                # Dims 32t + 4j .. + 3 are MMA step j's columns 2t, 2t + 1,
                # 8 + 2t, 9 + 2t (the same order for keys and query).
                pairs = (scales_x4(s0, 2), scales_x4(s1, 2))
                keys = [
                    [nvfp4_f16x8(words[i], pairs[tok][i // 2]) for i in range(4)]
                    for tok, words in enumerate((a0, a1))
                ]
                acc = [Float32(0.0)] * 4
                for j in cutlass.range_constexpr(8):
                    lo = keys[0][j // 2]
                    hi = keys[1][j // 2]
                    m = 2 * (j % 2)
                    acc = mma_f16(
                        (lo[m], hi[m], lo[m + 1], hi[m + 1]),
                        (query[j, 0], query[j, 1]),
                        acc,
                    )
                # Rows 2t and 2t + 1: the maximum over the warp's 16 tokens.
                m0 = cute.arch.fmax(acc[0], acc[2])
                m1 = cute.arch.fmax(acc[1], acc[3])
                for d in cutlass.range_constexpr(3):
                    m0 = cute.arch.fmax(m0, cute.arch.shuffle_sync_bfly(m0, 4 << d))
                    m1 = cute.arch.fmax(m1, cute.arch.shuffle_sync_bfly(m1, 4 << d))
                if g == 0:
                    best_of[k, warp, 2 * t] = m0
                    best_of[k, warp, 2 * t + 1] = m1
            cute.arch.sync_threads()
            # Thread (k, row) reduces page k's row over the warps and stores it.
            k = tid // 8
            row = tid % 8
            if (k < count) & (row < query_len):
                best = best_of[k, 0, row]
                for w in cutlass.range_constexpr(1, WARPS):
                    best = cute.arch.fmax(best, best_of[k, w, row])
                key_k = batch[0, k]
                index = (key_k // SCORE_STRIDE * query_len + row) * SCORE_STRIDE
                st_f32_s32(
                    scores + Int64(index + key_k % SCORE_STRIDE) * 8, best, batch[1, k]
                )
            cute.arch.sync_threads()

    @cute.jit
    def convert_query(self, at: Int32, keep: Uint32, query: cute.Tensor):
        """This lane's query words (dims 32t .. 32t + 31 of its row, zero past
        the request's rows) at shared address ``at`` as F16 pairs."""
        words = (*ld_shared_u32x4(at), *ld_shared_u32x4(at + 16))
        for j in cutlass.range_constexpr(8):
            pair = e4m3x4_f16(words[j] & keep)
            query[j, 0] = pair[0]
            query[j, 1] = pair[1]

    @cute.jit
    def issue(
        self,
        stages: Int32,
        full: cute.Pointer,
        k: Int32,
        batch: cute.Tensor,
        index_q: Int64,
        cache: Int64,
        page_stride: Int64,
        query_len: Int32,
    ):
        """Bulk-copy step ``k``'s page and its request's query rows into stage
        ``k % STAGES`` (one thread)."""
        at = stages + (k % STAGES) * STAGE_BYTES
        mbar = full + k % STAGES
        rows = query_len * HEAD_DIM
        cute.arch.mbarrier_arrive_and_expect_tx(mbar, SLOT_BYTES + rows)
        page = cache + Int64(batch[1, k]) * page_stride
        bulk_copy(at, page, Int32(SLOT_BYTES), mbar.toint())
        first_row = index_q + Int64(batch[0, k] // SCORE_STRIDE) * Int64(rows)
        bulk_copy(at + SLOT_BYTES, first_row, rows, mbar.toint())
