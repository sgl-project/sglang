# SPDX-License-Identifier: Apache-2.0
"""The DCP sparse verify's top-k as one push and one merge (sm103/dsa/topk_exchange.cuh).

Each rank's local top-``CAND_K`` of its logits is multicast into every rank's symmetric
slot by the push kernel's epilogue; one CTA per row, launched early by PDL, merges the
candidates with SGLang's certificate and writes this rank's selected keys as local KV
rows and their count. This replaces SGLang's candidate top-k (top-k mode 2), the
``DcpTopKMerge`` kernel and ``dcp_localize_compact`` (three launches per DSA layer), and
the per-row block-table copy before them.

Numerics: the selected set and count of every row are the stock selection's (the global
top-2048 under the order score descending, -0 equal to +0, then global position
ascending; the same certificate and the same exact fallback). The order of a row's keys
is the push's candidate order, not ``DcpTopKMerge``'s thread order, so the sparse core
accumulates the same keys in another order.
"""

import logging

import torch

# Names read from SGLang. A contract test checks these before GPU use.
SGLANG_READS = {
    "srt/distributed/device_communicators/custom_all_reduce_utils.py": (
        "is_one_nvlink_clique",
    ),
    "srt/distributed/parallel_state.py": ("in_the_same_node_as",),
}

logger = logging.getLogger(__name__)

# Candidates per rank: SGLang's _DCP_MERGE_CAND_K (the certificate's sample; a rank
# that holds more of a row's top-k than it sent takes the exact fallback).
CAND_K = 384


def exchange_reasons(world, topk, page_size, context_length, max_rows):
    """Every reason the exchange kernels cannot serve this setup (empty when they can)."""
    from ..sm103.dsa.topk_exchange import MAX_POSITIONS, RANKS, TOPK

    reasons = []
    if world not in RANKS:
        reasons.append(
            f"DCP size {world} (the merge has one warp group per rank for {RANKS})"
        )
    if topk != TOPK:
        reasons.append(f"top-k {topk} (the kernels select {TOPK})")
    if page_size < 1:
        reasons.append(f"page size {page_size}")
    if context_length > MAX_POSITIONS:
        reasons.append(
            f"context length {context_length} (entries carry 24-bit positions, <= {MAX_POSITIONS})"
        )
    if max_rows < 1:
        reasons.append(f"{max_rows} rows")
    return reasons


class DcpTopKExchange:
    """One symmetric buffer over the DCP group, shared by every DSA layer and width (the
    calls go on the index stream, one at a time, with the same rows in the same order on
    every rank). Build with ``create``."""

    def __init__(self, group, max_rows, topk, page_size, deadline_ns, buffer, handle):
        self.world = group.world_size
        self.rank = group.rank_in_group
        self.max_rows = max_rows
        self.page_size = page_size
        self.deadline_ns = int(deadline_ns)
        self.buffer = buffer
        self.multicast_ptr = handle.multicast_ptr
        self.peer_ptrs = torch.tensor(
            handle.buffer_ptrs, dtype=torch.int64, device=group.device
        )
        self.counters = torch.zeros(max_rows, dtype=torch.int64, device=group.device)
        # 1 where a row's certificate failed and the exact fallback ran (for tests)
        self.fallback = torch.zeros(max_rows, dtype=torch.int32, device=group.device)
        self.union_scratch = torch.empty(
            (max_rows, self.world * topk), dtype=torch.int64, device=group.device
        )

    @classmethod
    def create(cls, group, *, max_rows, topk, page_size, context_length, deadline_ns):
        """A collective over ``group`` (every rank, before graph capture). None, with every
        reason logged once, unless every rank can run the kernels: the limits above, one
        NVLink clique, and multicast on every rank."""
        import torch.distributed._symmetric_memory as symm_mem
        from sglang.srt.distributed.device_communicators.custom_all_reduce_utils import (
            is_one_nvlink_clique,
        )
        from sglang.srt.distributed.parallel_state import in_the_same_node_as

        from ..sm103.dsa.topk_exchange import buffer_numel, compile_exchange

        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "the DCP top-k exchange must be built before graph capture"
            )
        world = group.world_size
        reasons = exchange_reasons(world, topk, page_size, context_length, max_rows)
        clique = all(in_the_same_node_as(group.cpu_group)) or is_one_nvlink_clique(
            group.cpu_group, group.device
        )
        if not clique:
            reasons.append("the DCP group is not one NVLink clique")
        buffer = handle = None
        if not reasons:
            buffer = symm_mem.empty(
                buffer_numel(world, max_rows, topk, CAND_K),
                dtype=torch.int64,
                device=group.device,
            )
            # Zero before the rendezvous: a peer pushes as soon as its own returns.
            buffer.zero_()
            torch.cuda.synchronize(group.device)
            handle = symm_mem.rendezvous(buffer, group.device_group.group_name)
            if handle.multicast_ptr == 0:
                reasons.append("no NVLink multicast")
        # The ranks agree, or their selections would take different collectives.
        ok = torch.tensor([int(not reasons)])
        torch.distributed.all_reduce(
            ok, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
        )
        if not ok.item():
            if not reasons:
                reasons.append("another DCP rank cannot run it")
            if group.rank_in_group == 0:
                logger.info(
                    "NVIDIA megakernel: DCP top-k exchange off (%s); the sparse verify "
                    "selects with SGLang's candidate top-k and DcpTopKMerge",
                    "; ".join(reasons),
                )
            return None
        compile_exchange(world, topk, CAND_K)
        if group.rank_in_group == 0:
            logger.info(
                "NVIDIA megakernel: DCP top-k exchange on (DCP%d, rows <= %d, local "
                "top-%d multicast, one merge CTA per row)",
                world,
                max_rows,
                CAND_K,
            )
        return cls(group, max_rows, topk, page_size, deadline_ns, buffer, handle)

    def usable(self, rows):
        return 0 < rows <= self.max_rows

    def __call__(self, scores, local_lens, global_lens, table, rows_per_table_row, out):
        """This rank's keys of each row's global top-k: ``out`` = (slots, local rows,
        counts) buffers of ``rows`` rows; returns (local rows, counts)."""
        from ..sm103.dsa.topk_exchange import dcp_topk_exchange

        slots, local, counts = out
        rows = local.shape[0]
        dcp_topk_exchange(
            scores,
            local_lens,
            global_lens,
            table,
            buffer=self.buffer,
            multicast_ptr=self.multicast_ptr,
            peer_ptrs=self.peer_ptrs,
            counters=self.counters,
            union_scratch=self.union_scratch,
            out_slots=slots,
            out_local=local,
            out_lens=counts,
            out_fallback=self.fallback[:rows],
            rank=self.rank,
            page_size=self.page_size,
            max_rows=self.max_rows,
            cand_k=CAND_K,
            deadline_ns=self.deadline_ns,
            rows_per_table_row=rows_per_table_row,
        )
        return local, counts
