# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Allocator for logical-page KV sharding (see mem_cache/page_interleave.py).

Rotated owner-classed page allocation over a single direct-mapped slot table:
logical page ``l = loc // ps`` is owned by rank ``r = l % N`` at that rank's
local physical page ``p = l // N``, so ``l = p * N + r`` is directly the flat
index of ``slot_table[p, r]`` (shape ``(pages_per_rank + 1, N)``). Free slots
hold their own logical page id ``l``; allocated slots (and reserved row 0) hold
``_FREE_SENTINEL = INT64_MAX``.

- ``free_segment`` scatters ``l`` back to ``slot_table.view(-1)[l]`` in one
  fixed-shape device op — no ``torch.unique``, no per-class bucketing or
  ``.tolist()`` D2H sync, and every column stays intrinsically sorted in
  ascending physical-page order without a separate staging list or sort pass.
- ``alloc_extend`` selects the smallest ``max_k`` free pages per column via
  ``torch.topk(..., largest=False)`` and marks popped slots with
  ``_FREE_SENTINEL``.
- Host admission tracks a mirrored conservative per-class floor (crediting
  ``M // N`` pages per class on each ``M``-page segment) and reconciles exact
  column counts through a ``(N,)`` pinned buffer only when a draw runs short on
  the floor while unattributed ``M % N`` remainders can cover the gap.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

import numpy as np
import torch

from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator

if TYPE_CHECKING:
    from sglang.srt.mem_cache.memory_pool import KVCache

_FREE_SENTINEL = torch.iinfo(torch.int64).max


class PageInterleavePoolAllocator(PagedTokenToKVPoolAllocator):
    """Classed paged allocator over the shard-widened logical index space.

    The inherited ``page_size`` is the PHYSICAL page — the working quantum of
    every seam that reads it (radix-tree match, chunk flooring, admission
    reserve arithmetic, free alignment, wire sampling). The widening is pure
    index space: ``size`` logical slots = ``shard_size`` x one rank's
    physical slots; per-rank HBM is unchanged.
    """

    supports_reuse_guard = False

    def __init__(
        self,
        size: int,
        physical_page_size: int,
        shard_size: int,
        dtype: torch.dtype,
        device: str,
        kvcache: KVCache,
        need_sort: bool,
        shard_spec=None,
    ):
        assert shard_size > 1, "PageInterleavePoolAllocator requires shard_size > 1"
        # Set before super().__init__: the base constructor calls clear().
        self.physical_page_size = physical_page_size
        self.shard_size = shard_size
        # PageShardSpec (None only in unit tests): carries the assembly
        # scratch capacities the PrefillAdder gates batch admission on.
        self.shard_spec = shard_spec
        super().__init__(
            size * shard_size,
            page_size=physical_page_size,
            dtype=dtype,
            device=device,
            kvcache=kvcache,
            need_sort=need_sort,
        )

    def clear(self):
        # Logical pages l ∈ [0, shard_size) are reserved — physical page 0 of
        # every rank (loc ∈ [0, shard_size * ps) is the padded/trash range).
        # Column r of slot_table holds rank r's physical pages 1..pages_per_rank
        # at row p = l // shard_size, with flat index p * shard_size + r == l.
        shard_size = self.shard_size
        pages_per_rank = self.num_pages // shard_size
        self._is_cuda = torch.device(self.device).type == "cuda"

        self.slot_table = torch.arange(
            (pages_per_rank + 1) * shard_size,
            dtype=torch.int64,
            device=self.device,
        ).view(pages_per_rank + 1, shard_size)
        self.slot_table[0, :] = _FREE_SENTINEL

        # Mirrored host accounting (SPMD-identical across shard ranks).
        self._floor_avail: List[int] = [pages_per_rank] * shard_size
        self._unattributed_rem: int = 0
        self._rem_segments: int = 0

        # None: free right away. A list: hold frees until free_group_end().
        self.free_group = None
        self.free_page_ids_group: List[torch.Tensor] = []

        # Neutralize the base single-list attributes: every consumer of this
        # allocator must go through the classed API (or fail loud on None),
        # never a stale flat free list.
        self.free_pages = None
        self.release_pages = None
        self.staged_pages = None
        self.num_staged_pages = 0

        # Pinned (shard_size,) host buffer for on-shortfall remainder
        # reconciliation, and reusable pinned buffer for the alloc_extend plan.
        self._reconcile_host: Optional[torch.Tensor] = (
            torch.empty((shard_size,), dtype=torch.int64, pin_memory=True)
            if self._is_cuda
            else None
        )
        self._plan_host: Optional[torch.Tensor] = None
        self._plan_copied = None

    @property
    def class_free_pages(self) -> List[torch.Tensor]:
        """Sorted free logical page ids per owner class (inspection / tests)."""
        return [
            self.slot_table[:, r][self.slot_table[:, r] < _FREE_SENTINEL]
            for r in range(self.shard_size)
        ]

    # ---- classed accounting ---------------------------------------------------

    def _reconcile_counts(self) -> None:
        """Read exact per-column free counts into the ``(shard_size,)`` pinned
        host buffer when unattributed ``M % N`` remainders are needed."""
        counts_gpu = (self.slot_table < _FREE_SENTINEL).sum(dim=0)
        if self._is_cuda:
            self._reconcile_host.copy_(counts_gpu, non_blocking=False)
            self._floor_avail = self._reconcile_host.tolist()
        else:
            self._floor_avail = counts_gpu.tolist()
        self._unattributed_rem = 0
        self._rem_segments = 0

    def class_free_page_counts(self) -> List[int]:
        """Exact free pages per class — exported at the scheduler
        invariant-checker seam and unit tests."""
        if self._unattributed_rem > 0:
            self._reconcile_counts()
        return list(self._floor_avail)

    def available_size(self) -> int:
        # Min-class capacity floor: a K-page request needs up to
        # ceil(K / N) pages of EACH class (cyclic draws), so admission must
        # gate on the tightest class, not the aggregate.
        return self.shard_size * self.page_size * min(self._floor_avail)

    def aggregate_free_size(self) -> int:
        """Total free logical slots across all classes — the accounting
        identity's `available` term (the invariant checker); NOT an admission
        gate (see available_size). Exact without a device sync."""
        return self.page_size * (sum(self._floor_avail) + self._unattributed_rem)

    def least_full_class(self) -> int:
        """Rotation base for a new chain: the class with the most free pages,
        ties broken by the lowest class id (SPMD-safe)."""
        counts = self._floor_avail
        return max(range(self.shard_size), key=lambda r: (counts[r], -r))

    def evict_to_free_tokens(self, tree_cache, num_tokens: int) -> bool | None:
        from sglang.srt.mem_cache.common import _evict_until_allocatable
        from sglang.srt.mem_cache.kv.alloc.demand import KVDemand

        if tree_cache is None or not tree_cache.supports_prefix_sharing():
            return
        if self.available_size() >= num_tokens:
            return
        tree_cache.evict_for_alloc(KVDemand(full_tokens=num_tokens))
        _evict_until_allocatable(tree_cache, self, num_tokens)
        if self.available_size() < num_tokens and self._rem_segments > 0:
            upper_avail = (
                self.shard_size
                * self.page_size
                * (min(self._floor_avail) + self._rem_segments)
            )
            if upper_avail >= num_tokens:
                self._reconcile_counts()
                if self.available_size() < num_tokens:
                    _evict_until_allocatable(tree_cache, self, num_tokens)

    def merge_and_sort_free(self):
        # slot_table keeps each column's free pages ordered by physical page id
        # at all times, so no separate staging or sort pass is required.
        return

    # ---- alloc / free -----------------------------------------------------------

    def alloc(self, need_size: int):
        raise NotImplementedError(
            "PageInterleavePoolAllocator allocates through alloc_extend only "
            "(class draws follow the chain's rotation; a bare alloc has no "
            "rotation base)"
        )

    @staticmethod
    def _class_counts(start_class: int, new_pages: int, shard_size: int) -> List[int]:
        """Pages drawn from each class by a cyclic run of ``new_pages`` pages
        starting at ``start_class`` — closed-form, host-only."""
        return [
            new_pages // shard_size
            + (1 if (c - start_class) % shard_size < new_pages % shard_size else 0)
            for c in range(shard_size)
        ]

    def alloc_extend(
        self,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
        extend_num_tokens: int,
        num_new_pages: int = None,
        rotation_bases: Optional[List[Optional[int]]] = None,
    ):
        """Pop one page per new position-page, class ``(b_i + P) % N`` per
        request.

        ``rotation_bases`` carries one entry per request: the chain's
        rotation base, or None for a new chain. None entries are resolved IN
        PLACE from the least-full class at that request's turn — a draw sees
        the pops of earlier requests in the same batch, keeping the balance
        policy exact at bs > 1 — and the caller reads the resolved values
        back to stamp the requests for the radix insert.
        """
        ps, shard_size = self.page_size, self.shard_size
        prefix_list = _host_int_list(prefix_lens_cpu)
        seq_list = _host_int_list(seq_lens_cpu)
        bs = len(prefix_list)
        assert rotation_bases is not None and len(rotation_bases) == bs, (
            "sharded alloc_extend needs one rotation base slot per request "
            "(alloc_paged_token_slots_extend derives them from req.last_node)"
        )
        assert extend_num_tokens == sum(seq_list) - sum(prefix_list)

        # Pass 1 (host, mirrored): simulate against the conservative floor;
        # reconcile unattributed M % N remainders only if the floor runs short
        # and the remainders can cover the shortfall.
        for _ in range(2):
            sim_counts = list(self._floor_avail)
            resolved_bases = list(rotation_bases)
            start_classes: List[int] = []
            new_pages_list: List[int] = []
            for i in range(bs):
                prefix_len = prefix_list[i]
                seq_len = seq_list[i]
                assert prefix_len % ps == 0, (
                    f"sharded extends start page-aligned (the radix-tree match "
                    f"quantum and the chunk flooring guarantee it), got "
                    f"prefix_len={prefix_len}, page_size={ps}"
                )
                new_pages = -(-seq_len // ps) - prefix_len // ps
                assert new_pages > 0
                if resolved_bases[i] is None:
                    resolved_bases[i] = max(
                        range(shard_size), key=lambda r: (sim_counts[r], -r)
                    )
                start_class = (resolved_bases[i] + prefix_len // ps) % shard_size
                start_classes.append(start_class)
                new_pages_list.append(new_pages)
                for c, need in enumerate(
                    self._class_counts(start_class, new_pages, shard_size)
                ):
                    sim_counts[c] -= need
                if self.debug_mode and prefix_len > 0:
                    actual = int(last_loc[i].item()) // ps % shard_size
                    expected = (start_class - 1) % shard_size
                    assert actual == expected, (
                        f"rotation base out of sync with the prefix locs (req "
                        f"{i}): owner of the last prefix page is {actual}, host "
                        f"phase says {expected}"
                    )
            if (
                min(sim_counts) < 0
                and self._rem_segments > 0
                and min(sim_counts) + self._rem_segments >= 0
            ):
                self._reconcile_counts()
                continue
            break

        if min(sim_counts) < 0:
            return None
        rotation_bases[:] = resolved_bases

        # Pass 2: select the smallest free pages per column via topk and mark
        # popped slots with _FREE_SENTINEL in one H2D plan upload.
        per_req_counts = [
            self._class_counts(start_classes[i], new_pages_list[i], shard_size)
            for i in range(bs)
        ]
        totals = [sum(cnt[c] for cnt in per_req_counts) for c in range(shard_size)]
        max_k = max(totals)
        total_new_pages = sum(totals)
        class_base = np.zeros(shard_size, dtype=np.int64)
        np.cumsum(totals[:-1], out=class_base[1:])
        totals_arr = np.asarray(totals, dtype=np.int64)
        pop_cls = np.repeat(np.arange(shard_size, dtype=np.int64), totals_arr)
        pop_rank = np.arange(total_new_pages, dtype=np.int64) - np.repeat(
            class_base, totals_arr
        )

        p1 = total_new_pages
        p2 = p1 + extend_num_tokens
        buf = self._plan_buffer(p2 + extend_num_tokens)
        arr = buf.numpy()
        arr[:p1] = pop_rank * shard_size + pop_cls
        slot = arr[p1:p2]
        offset = arr[p2:]

        consumed = np.zeros(shard_size, dtype=np.int64)
        row = 0
        for i in range(bs):
            extend_len = seq_list[i] - prefix_list[i]
            j = np.arange(new_pages_list[i])
            cls = (start_classes[i] + j) % shard_size
            page_slot = class_base[cls] + consumed[cls] + j // shard_size
            consumed += per_req_counts[i]
            t = np.arange(extend_len)
            slot[row : row + extend_len] = page_slot[t // ps]
            offset[row : row + extend_len] = t % ps
            row += extend_len

        if buf.is_pinned():
            gpu_buf = buf.to(self.device, non_blocking=True)
            self._plan_copied.record()
        else:
            gpu_buf = buf.to(self.device)

        pick_idx_gpu = gpu_buf[:p1]
        slot_gpu = gpu_buf[p1:p2]
        offset_gpu = gpu_buf[p2:]

        picked = torch.topk(
            self.slot_table, k=max_k, dim=0, largest=False, sorted=True
        ).values.reshape(-1)
        pool = picked[pick_idx_gpu]
        self.slot_table.view(-1).index_fill_(0, pool, _FREE_SENTINEL)

        for c in range(shard_size):
            self._floor_avail[c] -= totals[c]

        out_indices = pool[slot_gpu] * ps + offset_gpu
        if self.debug_mode:
            assert bool((pool < _FREE_SENTINEL).all())
            assert len(torch.unique(out_indices)) == len(out_indices)
            self.debug_check_classes()
        return out_indices

    def _plan_buffer(self, num_int64: int) -> torch.Tensor:
        """A contiguous 1D ``int64`` host buffer of length ``num_int64``.

        On CUDA it slices a reused pinned buffer instead of pinning a fresh copy
        per call. The buffer is reused only once its previous copy completed;
        otherwise this call allocates a new one rather than wait on a stream
        that may be queued behind a forward.
        """
        if not self._is_cuda:
            return torch.empty((num_int64,), dtype=torch.int64)
        host = self._plan_host
        if host is None or host.numel() < num_int64 or not self._plan_copied.query():
            capacity = max(num_int64, 0 if host is None else host.numel())
            host = torch.empty((capacity,), dtype=torch.int64, pin_memory=True)
            self._plan_host = host
            self._plan_copied = torch.cuda.Event()
        return host[:num_int64]

    def alloc_cyclic(self, start_class: int, need_size: int) -> Optional[torch.Tensor]:
        """One chain's whole pages at a fixed rotation: owners cycle from
        ``start_class`` (taken mod N). HiCache copies keep their pages' owners."""
        assert need_size > 0 and need_size % self.page_size == 0, (
            f"alloc_cyclic allocates whole pages (page_size={self.page_size}), "
            f"got need_size={need_size}"
        )
        lens = torch.tensor([0, need_size], dtype=torch.int64)
        return self.alloc_extend(
            prefix_lens=lens[:1],
            prefix_lens_cpu=lens[:1],
            seq_lens=lens[1:],
            seq_lens_cpu=lens[1:],
            last_loc=lens[:1],
            extend_num_tokens=need_size,
            rotation_bases=[start_class],
        )

    def alloc_decode(
        self,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
    ):
        raise NotImplementedError(
            "PageInterleavePoolAllocator does not support decode allocation "
            "(logical-page KV sharding runs on prefill nodes only)"
        )

    def _return_segments(self, parts: List[torch.Tensor]) -> None:
        pages = torch.cat(parts) if len(parts) > 1 else parts[0]
        if self.debug_mode:
            assert len(torch.unique(pages)) == len(pages), "double free in segments"
            assert bool((self.slot_table.view(-1)[pages] == _FREE_SENTINEL).all()), (
                "double free: page already free"
            )
        self.slot_table.view(-1).scatter_(0, pages, pages)
        if not self._is_cuda:
            self._reconcile_counts()
        else:
            shard_size = self.shard_size
            for p in parts:
                q, rem = divmod(p.numel(), shard_size)
                if q:
                    for r in range(shard_size):
                        self._floor_avail[r] += q
                if rem:
                    self._unattributed_rem += rem
                    self._rem_segments += 1
        if self.debug_mode:
            self.debug_check_classes()

    def free(self, free_index: torch.Tensor):
        if free_index.numel() == 0:
            return

        if self.free_group is not None:
            self.free_group.append(self._copy_for_free_group(free_index))
            return

        pages = free_index.long() // self.page_size
        if self.debug_mode:
            pages = torch.unique(pages)
            assert bool((self.slot_table.view(-1)[pages] == _FREE_SENTINEL).all()), (
                "double free: page already free"
            )
        self.slot_table.view(-1).scatter_(0, pages, pages)
        self._reconcile_counts()
        if self.debug_mode:
            self.debug_check_classes()

    def free_segment(self, free_index: torch.Tensor, *, start_pos: int):
        """Sync-free fixed-shape free of ``kv_row[start_pos : start_pos + n]``.

        ``free_index[::ps] // ps`` extracts distinct page ids without
        ``torch.unique`` and scatters each page ``l`` back to its direct-mapped
        coordinate ``slot_table.view(-1)[l]`` without reading owner counts back
        to the host.
        """
        if free_index.numel() == 0:
            return
        ps = self.page_size
        assert start_pos % ps == 0, f"segment start {start_pos} is not page-aligned"
        # Integer division copies, so a group holds no req_to_token view.
        page_ids = free_index[::ps].long() // ps
        if self.debug_mode:
            assert torch.equal(
                torch.sort(page_ids.cpu())[0],
                torch.unique(free_index.cpu().long() // ps),
            )
        if self.free_group is not None:
            self.free_page_ids_group.append(page_ids)
            return
        self._return_segments([page_ids])

    def free_group_end(self):
        pending, self.free_group = self.free_group, None
        page_ids, self.free_page_ids_group = self.free_page_ids_group, []
        if pending:
            merged = torch.cat(pending) if len(pending) > 1 else pending[0]
            raw_pages = merged.long() // self.page_size
            if self.debug_mode:
                raw_pages = torch.unique(raw_pages)
                all_p = torch.cat((*page_ids, raw_pages)) if page_ids else raw_pages
                assert len(torch.unique(all_p)) == len(all_p), "double free in group"
                assert bool(
                    (self.slot_table.view(-1)[all_p] == _FREE_SENTINEL).all()
                ), "double free: page already free"
            else:
                all_p = torch.cat((*page_ids, raw_pages)) if page_ids else raw_pages
            self.slot_table.view(-1).scatter_(0, all_p, all_p)
            self._reconcile_counts()
            if self.debug_mode:
                self.debug_check_classes()
            return
        if page_ids:
            self._return_segments(page_ids)

    def _release_page_ids(self, *page_ids: torch.Tensor):
        raise NotImplementedError(
            "PageInterleavePoolAllocator keeps free pages in slot_table; "
            "a caller reaching the stock free_pages list would leak them"
        )

    def _debug_check_no_duplicate_pages(self):
        self.debug_check_classes()

    # ---- state / debug ----------------------------------------------------------

    def resize(self, config) -> None:
        raise NotImplementedError(
            "post-capture KV resizing is not supported under logical-page KV sharding"
        )

    def get_all_free_pages(self) -> torch.Tensor:
        """All free logical page ids across classes — for the scheduler
        invariant checker's use-after-free / double-free sweep."""
        return self.slot_table[self.slot_table < _FREE_SENTINEL]

    def debug_check_classes(self):
        assert bool((self.slot_table[0] == _FREE_SENTINEL).all()), (
            "reserved row 0 modified"
        )
        actual = (self.slot_table < _FREE_SENTINEL).sum(dim=0).cpu().tolist()
        for r in range(self.shard_size):
            col = self.slot_table[:, r]
            valid = col[col < _FREE_SENTINEL]
            assert bool((valid % self.shard_size == r).all()), (
                f"page of another owner leaked into class {r}"
            )
            assert len(torch.unique(valid)) == len(valid), (
                f"double free: duplicate pages in class {r}"
            )
            assert self._floor_avail[r] <= actual[r], (
                f"class {r} conservative floor {self._floor_avail[r]} > "
                f"actual free {actual[r]}"
            )
        assert sum(actual) == sum(self._floor_avail) + self._unattributed_rem, (
            f"aggregate free pages {sum(actual)} != "
            f"floor sum {sum(self._floor_avail)} + rem {self._unattributed_rem}"
        )


def _host_int_list(values) -> List[int]:
    return values.tolist() if isinstance(values, torch.Tensor) else list(values)


def page_interleave_shard_size(allocator: BaseTokenToKVPoolAllocator) -> int:
    """Shard-group size of a widened allocator, or 1 for stock allocators.

    The scheduler-side seam predicate: the sites that must treat the
    index space as shard-widened (capacity reporting, admission reserve,
    rotation-base plumbing, invariant slack) branch on this, exactly
    parallel to their existing DCP conditions.
    """
    if isinstance(allocator, PageInterleavePoolAllocator):
        return allocator.shard_size
    return 1
