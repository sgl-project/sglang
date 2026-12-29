# SPDX-License-Identifier: Apache-2.0
"""Token-major MXFP4 index scoring for V4.1 prefill on Ascend 950."""

from typing import NamedTuple

import torch
from sgl_kernel_npu.operators.indexer import (
    candidate_block_max,
    gather_mqa_pages,
    indexer_topk,
    prefill_mqa_logits,
    prefill_sparse_mqa_logits,
    prefill_sparse_mqa_logits_metadata,
    prepare_mqa_candidate_blocks,
    restore_mqa_indices,
)

from sglang.srt.utils.device import async_h2d, async_h2d_tensor

# Limit each BF16 logits allocation independently of the server's prefill chunk.
_LOGITS_BYTES = 1 << 30


class _Plan(NamedTuple):
    pages: torch.Tensor
    starts: torch.Tensor
    ends: torch.Tensor
    lengths: torch.Tensor
    width: int
    chunk: int

    @classmethod
    def build(cls, pages, starts, ends, lengths, max_keys):
        # DeepSelect requires a 1024-byte row pitch. C1 sparse scores never
        # exceed the dense width as the candidate count is capped below.
        width = (max_keys + 511) // 512 * 512
        chunk = min(8192, _LOGITS_BYTES // (2 * width) // 8 * 8) if width else 0
        return cls(pages, starts, ends, lengths, width, chunk)

    @classmethod
    def for_graph(cls, state, ratio, page_size):
        # One request per graph. Only the capacity is known during capture.
        table = state.index_page_tables[ratio][0]
        capacity = table.numel() * page_size
        offsets = torch.arange(
            0, capacity, page_size, dtype=torch.int32, device=table.device
        )
        pages = table.masked_fill(offsets >= state.actual_kv // ratio, 0)
        visible = (state.positions_token.int() + 1).masked_fill_(~state.live_mask, 0)
        lengths = visible // ratio
        return cls.build(pages, torch.zeros_like(lengths), lengths, lengths, capacity)


class _Candidates(NamedTuple):
    blocks: torch.Tensor
    lengths: torch.Tensor
    size: int
    schedule: object


class PrefillMQA:
    """Per-forward state. CP shards queries but replicates the full Index-K."""

    def __init__(self, prefix_lens: list[int], cu_q: list[int]):
        self.seq_lens = [
            prefix + end - start
            for prefix, start, end in zip(prefix_lens, cu_q, cu_q[1:])
        ]
        self.cu_q = cu_q
        self.cp_owners = None
        self.reset()

    def reset(self):
        self.plans: dict[int, _Plan] = {}
        self.candidates: dict[int, _Candidates] = {}
        self.cache = None
        self.kv = None

    def for_tail(self, lengths: list[int], cu_q: list[int]):
        # Dropped queries still belong to the prefix read by the tail.
        prefix = [n - t for n, t in zip(self.seq_lens, lengths)]
        return PrefillMQA(prefix, cu_q)

    def _plan(self, metadata, pos, ratio, page_size):
        table = getattr(metadata, f"c{ratio}_index_page_table")
        # Page-align each request in the gathered buffer. Never flatten the
        # strided K/scale views of the entire serving pool.
        offsets = []
        parts = []
        total = 0
        for i, length in enumerate(self.seq_lens):
            count = (length // ratio + page_size - 1) // page_size
            offsets.append(total)
            parts.append(table[i, :count])
            total += count * page_size
        pages = parts[0].contiguous() if len(parts) == 1 else torch.cat(parts)

        if self.cp_owners is not None:
            visible = metadata.dsv41_cp_kv_lens.masked_fill(
                ~metadata.dsv41_cp_live_mask, 0
            )
        else:
            visible = pos.reshape(-1).to(torch.int32) + 1
            if visible.numel() > self.cu_q[-1]:
                visible[self.cu_q[-1] :] = 0
        lengths = visible if ratio == 1 else visible // ratio
        if len(offsets) == 1:
            starts = torch.zeros_like(lengths)
            ends = lengths
        else:
            if self.cp_owners is not None:
                bases = async_h2d(offsets, dtype=torch.int32, device=pos.device)
                starts = bases.index_select(0, self.cp_owners)
            else:
                host = torch.zeros(lengths.numel(), device="cpu", dtype=torch.int32)
                for i, base in enumerate(offsets):
                    host[self.cu_q[i] : self.cu_q[i + 1]] = base
                starts = async_h2d_tensor(host, pos.device)
            ends = starts + lengths

        return _Plan.build(pages, starts, ends, lengths, max(self.seq_lens) // ratio)

    def _select_blocks(self, indexer, plan, span, logits):
        size = indexer.candidate_block_size
        limit = min(indexer.candidate_topk_blocks, plan.width // size)
        lengths = plan.lengths[span]
        scores, counts = candidate_block_max(logits, lengths, size)
        selected = indexer_topk(scores, counts, limit)
        blocks, compact_lens = prepare_mqa_candidate_blocks(
            selected, counts.clamp_max_(limit), lengths, size
        )
        # DeepGEMM addresses the concatenated K. Attention and restore_mqa_indices
        # both use request-relative IDs. Shift only the schedule's input.
        absolute = blocks
        if len(self.seq_lens) > 1:
            absolute = selected.clamp_min_(0) + (plan.starts[span] // size)[:, None]
        schedule = prefill_sparse_mqa_logits_metadata(
            plan.starts[span], plan.ends[span], self.kv[0].size(0), absolute, size
        )
        return _Candidates(blocks, compact_lens, size, schedule)

    def topk(
        self,
        metadata,
        layer,
        pos,
        q,
        scales,
        weights,
        cache,
        page_size,
        k,
        *,
        graph_state=None,
    ):
        rows = q.size(0)
        ratio = layer.compress_ratio
        indexer = layer.indexer
        if not rows:
            return q.new_empty((0, k), dtype=torch.int32)
        if ratio not in self.plans:
            self.plans[ratio] = (
                _Plan.for_graph(graph_state, ratio, page_size)
                if graph_state is not None
                else self._plan(metadata, pos, ratio, page_size)
            )
        plan = self.plans[ratio]
        if not plan.width:
            # No completed pair in this C2 batch.
            return q.new_full((rows, k), -1, dtype=torch.int32)

        if self.cache is not cache:
            self.kv = None
            self.kv = gather_mqa_pages(cache, plan.pages)
            self.cache = cache
        if indexer.is_candidate_source:
            self.candidates.clear()

        chunks = []
        for start in range(0, rows, plan.chunk):
            span = slice(start, start + plan.chunk)
            if indexer.uses_candidates:
                candidate = self.candidates[start]
                logits = prefill_sparse_mqa_logits(
                    q[span], scales[span], weights[span], self.kv, candidate.schedule
                )
                indices = indexer_topk(logits, candidate.lengths, k)
                indices = restore_mqa_indices(indices, candidate.blocks, candidate.size)
            else:
                logits = prefill_mqa_logits(
                    q[span],
                    scales[span],
                    weights[span],
                    self.kv,
                    plan.starts[span],
                    plan.ends[span],
                    plan.width,
                )
                indices = indexer_topk(logits, plan.lengths[span], k)
                if indexer.is_candidate_source:
                    self.candidates[start] = self._select_blocks(
                        indexer, plan, span, logits
                    )
            del logits
            chunks.append(indices)
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks)
