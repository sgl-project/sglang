# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Legacy exact-drop rescue source watches, independent of host allocation and ownership.

A permanent drop frees its slots through the ordinary path. The allocator observes its own result before returning
it to a writer: any rescue reading the same physical bytes becomes irrevocably invisible. Allocator choices and
state stay exactly the ordinary allocator's; an outstanding pull never reserves or waits for source slots. A chain
copy owns its source slots until the directory gives them back, so chain installs no allocator observer.
"""
from functools import partial

import numpy as np

from atrium.service import protocol as P
from atrium.service.membership import Membership
from atrium.service.orders import Orders


class TierSources:
    """Bound only when the special tier is enabled."""

    def _tier_allocators(self):
        """Observe every arena view, including direct staging allocations and views rebuilt on rehello."""
        if self.tier_chain_on:
            return  # (a chain copy's source slots return only through the directory's Drops)
        for ar in self.arenas:
            for lg, allocator in ar.alloc.items():
                if not hasattr(allocator, "_tier_alloc"):
                    allocator._tier_alloc = allocator.alloc
                    allocator.alloc = partial(self._tier_allocate, ar, lg, allocator._tier_alloc)

    def _on_hello(self, name, msg, now, out):
        Membership._on_hello(self, name, msg, now, out)
        self._tier_allocators()

    def _tier_watch(self, mv):
        """Register before the batch's first ordinary Drop, so even a reentrant allocation sees its source."""
        if mv.id in self.tier_sources or mv.done:
            return
        slots = self._src_slots(mv)
        if slots is None:
            return
        arena, local = P.split_global_slot(np.asarray(slots, np.int64))
        refs = []
        for idx in np.unique(arena).tolist():
            ar = self.arenas[idx]
            source = local[arena == idx]
            for lg in (ar.alloc if ar.chunks is not None else (self.fa_lg,)):
                key, covered = (ar.idx, lg), set()
                if ar.chunks is None:
                    covered.update(map(int, source))
                else:
                    # Prepare every lifecycle's overlapping slot flags here, never inside a writer allocation.
                    per, width = ar.chunks.per[self.fa_lg], self.page_bytes[self.fa_lg]
                    target_per, target_width = ar.chunks.per[lg], self.page_bytes[lg]
                    for slot in source:
                        chunk, offset = divmod(int(slot), per)
                        begin, end = offset * width, (offset + 1) * width
                        covered.update(range(chunk * target_per + begin // target_width,
                                             chunk * target_per + (end + target_width - 1) // target_width))
                table = self._tier_source_ranges.setdefault(key, {})
                for slot in covered:
                    mids = table.setdefault(slot, set())
                    mids.intersection_update(self.tier_sources)
                    mids.add(mv.id)
                self._tier_source_counts[key] = self._tier_source_counts.get(key, 0) + 1
                refs.append((key, table, covered))
        self.tier_sources[mv.id] = (mv, refs)

    def _tier_unwatch(self, mid, defer=False):
        ent = self.tier_sources.pop(mid, None)
        if ent is None:
            ent = self._tier_dead_sources.pop(mid, None)
            if ent is None:
                return
        else:
            for key, _, _ in ent[1]:
                count = self._tier_source_counts[key] - 1
                if count:
                    self._tier_source_counts[key] = count
                else:
                    del self._tier_source_counts[key], self._tier_source_ranges[key]
        if defer:
            self._tier_dead_sources[mid] = ent
            return
        for _, table, covered in ent[1]:
            for slot in covered:
                mids = table.get(slot)
                if mids is not None:
                    mids.discard(mid)
                    if not mids:
                        del table[slot]

    def _tier_sweep(self):
        """Reap invalidated slot flags on the background tick, never on the allocating writer's path."""
        for mid in list(self._tier_dead_sources):
            self._tier_unwatch(mid)

    def _tier_allocated(self, ar, lg, slots):
        """Invalidate a whole rescue synchronously before the allocating call returns any reused bytes."""
        table = self._tier_source_ranges.get((ar.idx, lg))
        if table is None:
            return
        for slot in slots:
            for mid in table.pop(int(slot), ()):
                ent = self.tier_sources.get(mid)
                if ent is None:
                    continue
                mv = ent[0]
                if not mv.done:
                    self.core.tier_cancel(mid, self._now)
                if mid in self.moves:
                    self.void_moves.add(mid)
                self._tier_unwatch(mid, defer=True)

    def _tier_allocate(self, ar, lg, allocate, n):
        slots = allocate(n)
        if slots is not None and len(slots) and (ar.idx, lg) in self._tier_source_ranges:
            self._tier_allocated(ar, lg, slots)
        return slots

    def _route_items(self, items, per):
        if not self.core._tier_pending:
            return Orders._route_items(self, items, per)
        items = list(items)
        for item in items:
            if type(item).__name__ == "Move" and item.id in self.core._tier_pending:
                self._tier_watch(item)
        return Orders._route_items(self, items, per)
