"""In-place handover of a linker's own prefill-tier pages to a load.

A linker whose store keeps evicted KV in this rank's own free FULL pages (a
prefill-side HBM tier) can hand those pages to the request that loads them,
instead of copying them into freshly allocated ones. The linker opts in at
startup with ``UnifiedCacheLinker.local_tier_claimer``; the wrapper then selects
:meth:`UnifiedCacheLinkerWrapper._load_back_handover` in place of ``load_back``.

At a hit's load-back, before FULL allocates, the claimer hands over the pages
of its accepted rows. FULL allocates only the other rows, and one FULL transfer
in logical order carries both into the ordinary PREPARE, private-tail and radix
ownership. A load without accepted rows runs the original ``load_back``.

The claimer (duck-typed, scheduler thread only)::

    claim_local(rid, logical_a, logical_b) -> receipt | None

for logical pages ``[logical_a, logical_b)`` of ``rid``'s prefix. A receipt has
``accepted``: ordered, disjoint ``(logical_start, sid_start, count)`` page runs
inside those bounds, and ``pages``: their int64 FULL page ids in the same order,
owned by the request from then on (nothing else frees them). A receipt with
``failed`` set hands over nothing: the load takes the original path at the full
shape, and the claimer's linker reports it through ``load_failed``.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Optional

import numpy as np
import torch

from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.unified_cache.components import (
    ComponentType,
    LinkerTransferPhase,
)
from sglang.srt.utils import get_device_module

if TYPE_CHECKING:
    from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
        UnifiedCacheLinkerWrapper,
    )

#: What a pack or an out-of-tree linker checks before setting
#: ``local_tier_claimer``: handover of whole FULL pages of the directly indexed
#: paged allocator, in layer-wise load mode.
LOCAL_HANDOVER_CAPABILITY = "unified_cache_linker.local_handover.paged_full.v1"


def local_handover_refusal(
    allocator, page_size: int, component_types, load_mode: str, tp_world_size: int
) -> Optional[str]:
    """Why this engine cannot hand tier pages to loads, or None when it can.

    A handed-over page id must index every KV buffer as the allocator's own
    ``page * page_size + offset`` tokens do; only that allocator is accepted.
    Each rank claims alone, so ranks that reduce load verdicts are refused.
    """
    if type(allocator) is not PagedTokenToKVPoolAllocator:
        return f"allocator {type(allocator).__name__} is not PagedTokenToKVPoolAllocator"
    if allocator.storage is not None or allocator.hands_out_virtual_ids:
        return "allocator ids are not physical pages"
    if allocator.page_size != page_size:
        return f"allocator page {allocator.page_size} != cache page {page_size}"
    if set(component_types) != {ComponentType.FULL}:
        return "tree components other than FULL"
    if load_mode != "layer_wise":
        return f"load mode {load_mode}"
    if tp_world_size != 1:
        return f"TP world of {tp_world_size} ranks"
    return None


class LocalHandover:
    """The selected owner of a load-back's handed-over FULL pages.

    It keeps no per-request state: a page it holds is either in the FULL
    transfer it returns, which the ordinary ABORT and request release own, or
    freed by it before it returns.
    """

    capability = LOCAL_HANDOVER_CAPABILITY

    def __init__(self, wrapper: UnifiedCacheLinkerWrapper, claimer):
        cache = wrapper.cache
        allocator = cache.token_to_kv_pool_allocator
        refusal = local_handover_refusal(
            allocator,
            cache.page_size,
            [component.component_type for component in wrapper._components],
            wrapper.load_mode,
            cache.tp_world_size,
        )
        if refusal is not None:
            raise ValueError(f"External linker local tier handover refused: {refusal}")
        # The claimer's own method: a load without accepted rows pays one call.
        self.claim_local = claimer.claim_local
        self._full = wrapper._components[0]
        self._allocator = allocator
        self._page_size = cache.page_size
        self._device = allocator.device
        self._offsets = torch.arange(
            self._page_size, dtype=torch.int64, device=self._device
        )
        # Pinned ring for the page-id uploads; a region is rewritten only after
        # the latest upload from it completed (else that one upload pins its own).
        self._ring = None
        if torch.device(self._device).type == "cuda":
            self._ring = torch.empty(
                (2 * allocator.num_pages + 8,), dtype=torch.int64, pin_memory=True
            )
            self._ring_np = self._ring.numpy()
            self._ring_off = 0
            self._ring_ready = get_device_module().Event()
        self.stats = dict.fromkeys(
            (
                "handover_loads",
                "handover_ns",
                "handover_alloc_failed",
                "handover_released_pages",
                "handover_slow_uploads",
            ),
            0,
        )

    def full_transfer(
        self, receipt, tail_hashes: list[str], first: int
    ) -> Optional[PoolTransfer]:
        """FULL's LOAD transfer of the tail at logical pages ``first...``: the
        receipt's pages at their rows, pages FULL allocates at the others.

        None when FULL cannot allocate those; the handed-over pages are then
        freed here, as no ABORT will see them.
        """
        t0 = time.perf_counter_ns()
        ids = fresh = None
        try:
            ids = self._upload(receipt.pages)
            adopted = torch.add(
                self._offsets, ids[:, None], alpha=self._page_size
            ).reshape(-1)
            # (adopted?, pages) runs in logical order; keys of the rows FULL takes.
            runs, keys, pos = [], [], 0
            for start, _, count in receipt.accepted:
                lo = start - first
                if lo > pos:
                    runs.append((False, lo - pos))
                    keys.extend(tail_hashes[pos:lo])
                runs.append((True, count))
                pos = lo + count
            if pos < len(tail_hashes):
                runs.append((False, len(tail_hashes) - pos))
                keys.extend(tail_hashes[pos:])
            if not keys:
                indices = adopted
            else:
                fresh = self._full.build_external_linker_transfer(
                    LinkerTransferPhase.LOAD, None, keys
                )
                indices = None if fresh is None else self._interleave(runs, adopted, fresh)
        except BaseException:
            self._release(receipt.pages, ids, fresh)
            raise
        if indices is None:
            self._release(receipt.pages, ids, None)
            self.stats["handover_alloc_failed"] += 1
            return None
        self.stats["handover_loads"] += 1
        self.stats["handover_ns"] += time.perf_counter_ns() - t0
        return PoolTransfer(
            name=PoolName.KV, device_indices=indices, keys=list(tail_hashes)
        )

    def _interleave(self, runs, adopted: torch.Tensor, fresh: PoolTransfer):
        page = self._page_size
        parts, a, f = [], 0, 0
        for is_adopted, count in runs:
            if is_adopted:
                parts.append(adopted[a * page : (a + count) * page])
                a += count
            else:
                parts.append(fresh.device_indices[f * page : (f + count) * page])
                f += count
        return torch.cat(parts)

    def _upload(self, pages) -> torch.Tensor:
        if self._ring is None:
            return torch.from_numpy(np.array(pages, dtype=np.int64))
        n, off = len(pages), self._ring_off
        if off + n > len(self._ring_np):
            if n > len(self._ring_np) or not self._ring_ready.query():
                self.stats["handover_slow_uploads"] += 1
                host = torch.from_numpy(np.array(pages, dtype=np.int64)).pin_memory()
                return host.to(self._device, non_blocking=True)
            off = 0
        self._ring_np[off : off + n] = pages
        ids = self._ring[off : off + n].to(self._device, non_blocking=True)
        self._ring_ready.record()
        self._ring_off = off + n
        return ids

    def _release(self, pages, ids, fresh: Optional[PoolTransfer]) -> None:
        """Free what the transaction holds when no FULL transfer will carry it:
        the handed-over pages by id (no dedup), FULL's own pages as its ABORT."""
        if ids is None:  # the upload itself failed: a blocking copy, on this path only
            ids = torch.as_tensor(np.array(pages, dtype=np.int64), device=self._device)
        self._allocator.free_page_ids(ids)
        self.stats["handover_released_pages"] += len(ids)
        if fresh is not None:
            storage, sub_pool = self._full.storage_and_sub_pool()
            storage.release_taken(sub_pool, fresh.device_indices)
