# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic CPU model of SGLang page / request-slot ownership transitions.

The simulator is the *ground truth* for SCALA membership tests and benchmarks:
it recomputes everything from complete request state after every operation
(no incremental bookkeeping), so a SCALA ledger can be checked against it after
each transition.  Synthetic page ids are acceptable here only; every real
allocator-driven test goes through SGLang itself.

Modelled semantics (mirroring SGLang's paged allocator, radix cache and the
hybrid request-slot pool):

* pages are allocated in whole units of ``page_size`` tokens; a request's
  pages are the physical ids of its prefix in order, the last one possibly
  partial;
* a request admitted with a radix prefix match references the matched pages
  (shared) and allocates private pages for its suffix;
* dedup/COW after a radix insert replaces a request's private prefix pages by
  the tree's pages and frees the private ones;
* finished requests either donate their pages (and recurrent slot) to the
  tree, where they stay allocated until evicted, or free them immediately;
* freed pages enter a quarantine and become reusable after
  ``quarantine_epochs`` further steps (the allocator's two-epoch quarantine);
  freed request slots become reusable one step later (outstanding consumers);
* recurrent request slots: one per active request, fresh (must be zeroed) unless
  copied from a matched prefix's donated slot; checkpoint slots are extra slots
  holding intermediate state and follow their owner's lifetime.
"""

from __future__ import annotations

import random
from collections import Counter
from typing import Callable, Optional

import msgspec


class RequestState(msgspec.Struct):
    rid: str
    prompt_len: int
    pages: list[int]
    seq_len: int  # tokens whose state exists (prompt prefix + generated)
    prefix_len: int  # tokens covered by shared/matched pages at admission
    slot: Optional[int] = None  # active recurrent slot (A)
    fresh_slot: bool = False  # slot state must be zeroed before first use
    cow_source_slot: Optional[int] = None  # donated slot whose state seeds this slot
    track_slots: list[int] = []  # ping-pong checkpoint slots (T)
    next_track_idx: int = 0
    checkpointed: bool = False  # at least one checkpoint written
    active: bool = True


class GroundTruth(msgspec.Struct):
    """Everything a membership implementation must agree with after an op."""

    active_pages: tuple[int, ...]  # sorted union of active requests' pages
    page_refcounts: dict[int, int]  # active request references + tree references
    ranges: tuple[tuple[int, int], ...]  # coalesced (first_page, page_count) runs
    request_pages: dict[str, tuple[int, ...]]
    request_last_rows: dict[str, Optional[int]]  # token slot of the last written token
    quarantined_pages: tuple[int, ...]
    reusable_pages: tuple[int, ...]
    active_slots: tuple[int, ...]  # A slots of active requests
    owned_slots: tuple[int, ...]  # A and T slots of active requests
    fresh_slots: tuple[int, ...]
    cow_pairs: tuple[
        tuple[int, int], ...
    ]  # (A, donated source) pending for the next unit
    quarantined_slots: tuple[int, ...]
    reusable_slots: tuple[int, ...]


def coalesce(pages: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
    runs: list[tuple[int, int]] = []
    for page in pages:
        if runs and runs[-1][0] + runs[-1][1] == page:
            runs[-1] = (runs[-1][0], runs[-1][1] + 1)
        else:
            runs.append((page, 1))
    return tuple(runs)


class PageAllocatorHooks:
    """Delegate physical page ids to a real allocator (the world still keeps the truth)."""

    def alloc(self, count: int) -> list[int]:  # pragma: no cover - interface
        raise NotImplementedError

    def free(self, pages: list[int]) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def advance_epoch(self) -> None:  # pragma: no cover - interface
        raise NotImplementedError


class MembershipWorld:
    def __init__(
        self,
        *,
        page_size: int,
        slot_count: int,
        quarantine_epochs: int = 2,
        seed: int = 0,
        page_hooks: Optional[PageAllocatorHooks] = None,
        track_slots_per_request: int = 2,
    ) -> None:
        self.page_size = page_size
        self.quarantine_epochs = quarantine_epochs
        self.page_hooks = page_hooks
        self.track_slots_per_request = track_slots_per_request
        self.rng = random.Random(seed)
        self.step = 0
        self._next_page = 1  # page 0 is never handed out (SGLang reserves slot 0)
        self.requests: dict[str, RequestState] = {}
        self.order: list[str] = []  # active batch order
        self.tree_pages: Counter[int] = Counter()  # radix-held references
        self.tree_slots: Counter[int] = Counter()  # donated recurrent slots
        self.tree_paths: dict[str, list[int]] = {}  # donated page paths (leaf last)
        self.tree_path_slots: dict[str, Optional[int]] = {}
        self.page_quarantine: dict[int, int] = {}  # page -> step freed
        self.reusable_pages: list[int] = []
        self.slot_quarantine: dict[int, int] = {}
        self.free_slots: list[int] = list(range(slot_count))
        self.events: Counter[str] = Counter()
        self._serial = 0

    # -- allocation -----------------------------------------------------------

    def _alloc_pages(self, count: int) -> list[int]:
        if count == 0:
            return []
        if self.page_hooks is not None:
            pages = self.page_hooks.alloc(count)
            if len(pages) != count:
                raise RuntimeError("page allocator hook returned the wrong count")
            for page in pages:
                # A real allocator must never hand out an active or quarantined page.
                if page in self.page_quarantine or self._page_refs(page) > 0:
                    raise AssertionError(f"allocator reused unsafe page {page}")
                if page in self.reusable_pages:
                    self.reusable_pages.remove(page)
                    self.events["page_reuse"] += 1
            return list(pages)
        pages: list[int] = []
        while len(pages) < count and self.reusable_pages:
            pages.append(self.reusable_pages.pop(0))
            self.events["page_reuse"] += 1
        while len(pages) < count:
            pages.append(self._next_page)
            self._next_page += 1
        return pages

    def _alloc_slot(self) -> int:
        if not self.free_slots:
            raise RuntimeError("simulated slot pool exhausted")
        slot = self.free_slots.pop(0)
        return slot

    def _free_pages(self, pages: list[int]) -> None:
        freed = [
            p
            for p in pages
            if self._page_refs(p) == 0 and p not in self.page_quarantine
        ]
        for page in freed:
            self.page_quarantine[page] = self.step
            self.events["page_free"] += 1
        if freed and self.page_hooks is not None:
            self.page_hooks.free(freed)

    def _free_slot(self, slot: int) -> None:
        if self.tree_slots[slot] == 0 and not any(
            slot == r.slot or slot in r.track_slots
            for r in self.requests.values()
            if r.active
        ):
            self.slot_quarantine[slot] = self.step
            self.events["slot_free"] += 1

    def _page_refs(self, page: int) -> int:
        refs = self.tree_pages[page]
        for request in self.requests.values():
            if request.active and page in request.pages:
                refs += 1
        return refs

    # -- operations -----------------------------------------------------------

    def admit(
        self,
        prompt_len: int,
        *,
        match_from: Optional[str] = None,
        match_pages: int = 0,
    ) -> str:
        """Admit a request; optionally share ``match_pages`` whole pages with ``match_from``."""
        self._serial += 1
        rid = f"r{self._serial}"
        shared: list[int] = []
        prefix_len = 0
        cow_source = None
        if match_from is not None and match_pages > 0:
            source = self.requests[match_from]
            # Only pages still held by the tree or an active request are matchable.
            shareable = 0
            for page in source.pages[:match_pages]:
                if self._page_refs(page) == 0:
                    break
                shareable += 1
            shared = source.pages[:shareable]
            prefix_len = min(shareable * self.page_size, prompt_len)
            # SGLang only shares whole pages of a cached prefix.
            prefix_len -= prefix_len % self.page_size
            shared = shared[: prefix_len // self.page_size]
            if shared and self.tree_path_slots.get(match_from) is not None:
                cow_source = self.tree_path_slots[match_from]  # donated checkpoint slot
            if shared:
                self.events["prefix_match"] += 1
        private_count = (prompt_len + self.page_size - 1) // self.page_size - len(
            shared
        )
        private = self._alloc_pages(private_count)
        slot = self._alloc_slot()
        track = [self._alloc_slot() for _ in range(self.track_slots_per_request)]
        request = RequestState(
            rid=rid,
            prompt_len=prompt_len,
            pages=shared + private,
            seq_len=prompt_len,
            prefix_len=prefix_len,
            slot=slot,
            fresh_slot=cow_source is None,
            cow_source_slot=cow_source,
            track_slots=track,
        )
        self.requests[rid] = request
        self.order.append(rid)
        self.events["admit"] += 1
        return rid

    def decode_step(self) -> None:
        """Every active request appends one token; boundary crossings allocate a page."""
        for rid in self.order:
            request = self.requests[rid]
            if request.seq_len % self.page_size == 0:
                request.pages = request.pages + self._alloc_pages(1)
            request.seq_len += 1
            request.fresh_slot = False
            request.cow_source_slot = None
        self.advance_epoch()

    def consume_admission(self, rid: str) -> None:
        """SGLang consumes the clear/COW flags once the first unit is prepared."""
        request = self.requests[rid]
        request.fresh_slot = False
        request.cow_source_slot = None

    def record_checkpoint(self, rid: str) -> None:
        """The kernels wrote this unit's checkpoint into the current ping-pong slot."""
        request = self.requests[rid]
        request.checkpointed = True
        if self.track_slots_per_request > 1:
            request.next_track_idx = 1 - request.next_track_idx
        self.events["checkpoint"] += 1

    def current_track_slot(self, rid: str) -> int:
        request = self.requests[rid]
        return request.track_slots[request.next_track_idx]

    def advance_epoch(self) -> None:
        self.step += 1
        expired = [
            p
            for p, when in self.page_quarantine.items()
            if self.step - when >= self.quarantine_epochs
        ]
        for page in expired:
            del self.page_quarantine[page]
            self.reusable_pages.append(page)
        expired_slots = [
            s for s, when in self.slot_quarantine.items() if self.step - when >= 1
        ]
        for slot in expired_slots:
            del self.slot_quarantine[slot]
            self.free_slots.append(slot)
        self.reusable_pages.sort()
        self.free_slots.sort()
        if self.page_hooks is not None:
            self.page_hooks.advance_epoch()

    def dedup(self, rid: str, *, path: str, count: int) -> bool:
        """Radix insert found the request's prefix already cached: adopt the tree path's pages."""
        request = self.requests[rid]
        tree_pages = self.tree_paths[path][:count]
        replaced = request.pages[:count]
        if len(tree_pages) < count or replaced == tree_pages:
            return False
        if not set(tree_pages).isdisjoint(request.pages[count:]):
            return False
        request.pages = tree_pages + request.pages[count:]
        for page in tree_pages:
            self.tree_pages[page] += 1
        self._free_pages([p for p in replaced if p not in tree_pages])
        self.events["cow_replace"] += 1
        return True

    def finish(self, rid: str, *, donate: bool) -> None:
        """Finished request: donate pages (and its last checkpoint slot) or free everything.

        Mirrors the extra_buffer strategy: the active slot is always freed; the
        ping-pong slot holding the last checkpoint is donated by index (no copy)
        when the tree keeps the request, the other one is freed.
        """
        request = self.requests[rid]
        request.active = False
        self.order.remove(rid)
        kept: Optional[int] = None
        if donate:
            for page in request.pages:
                self.tree_pages[page] += 1
            if request.checkpointed and request.track_slots:
                kept_idx = (
                    1 - request.next_track_idx
                    if self.track_slots_per_request > 1
                    else 0
                )
                kept = request.track_slots[kept_idx]
                self.tree_slots[kept] += 1
            self.tree_paths[rid] = list(request.pages)
            self.tree_path_slots[rid] = kept
            self.events["donate"] += 1
        else:
            self._free_pages(request.pages)
        if request.slot is not None:
            self._free_slot(request.slot)
        for slot in request.track_slots:
            if slot != kept:
                self._free_slot(slot)
        self.events["finish"] += 1

    def abort(self, rid: str) -> None:
        self.finish(rid, donate=False)
        self.events["abort"] += 1

    def retract(self, rid: str) -> int:
        """Retract a running request; it is re-admitted later with its prompt."""
        request = self.requests[rid]
        prompt_len = request.prompt_len
        self.finish(rid, donate=False)
        self.events["retract"] += 1
        return prompt_len

    def evict(self, count: int) -> None:
        """Evict up to ``count`` leaf pages from donated paths; empty paths release their slot."""
        for _ in range(count):
            paths = [rid for rid, pages in self.tree_paths.items() if pages]
            if not paths:
                break
            rid = self.rng.choice(paths)
            page = self.tree_paths[rid].pop()
            self.tree_pages[page] -= 1
            if self.tree_pages[page] == 0:
                del self.tree_pages[page]
            self._free_pages([page])
            self.events["evict"] += 1
            if not self.tree_paths[rid]:
                del self.tree_paths[rid]
                slot = self.tree_path_slots.pop(rid)
                if slot is not None:
                    self.tree_slots[slot] -= 1
                    if self.tree_slots[slot] == 0:
                        del self.tree_slots[slot]
                        self._free_slot(slot)

    def reorder(self) -> None:
        self.rng.shuffle(self.order)
        self.events["reorder"] += 1

    # -- ground truth -------------------------------------------------------------

    def truth(self) -> GroundTruth:
        active = [self.requests[rid] for rid in self.order]
        union = sorted({p for r in active for p in r.pages})
        refs: Counter[int] = Counter(self.tree_pages)
        for request in active:
            for page in request.pages:
                refs[page] += 1
        last_rows = {}
        for request in active:
            if request.seq_len == 0:
                last_rows[request.rid] = None
            else:
                last_rows[request.rid] = (
                    request.pages[-1] * self.page_size
                    + (request.seq_len - 1) % self.page_size
                )
        active_slots = sorted({r.slot for r in active if r.slot is not None})
        owned = sorted(set(active_slots) | {s for r in active for s in r.track_slots})
        return GroundTruth(
            active_pages=tuple(union),
            page_refcounts={p: c for p, c in refs.items() if c},
            ranges=coalesce(tuple(union)),
            request_pages={r.rid: tuple(r.pages) for r in active},
            request_last_rows=last_rows,
            quarantined_pages=tuple(sorted(self.page_quarantine)),
            reusable_pages=tuple(self.reusable_pages),
            active_slots=tuple(active_slots),
            owned_slots=tuple(owned),
            fresh_slots=tuple(
                sorted(r.slot for r in active if r.fresh_slot and r.slot is not None)
            ),
            cow_pairs=tuple(
                sorted(
                    (r.slot, r.cow_source_slot)
                    for r in active
                    if r.cow_source_slot is not None
                )
            ),
            quarantined_slots=tuple(sorted(self.slot_quarantine)),
            reusable_slots=tuple(self.free_slots),
        )


def random_transition(
    world: MembershipWorld,
    *,
    max_active: int,
    page_size: int,
    decode: Optional[Callable[[], None]] = None,
) -> str:
    """Apply one realistic random transition; returns its name.

    ``decode`` replaces ``world.decode_step`` so a harness can run the ledger's
    decode unit around the simulated step.
    """
    rng = world.rng
    active = list(world.order)
    roll = rng.random()
    if len(active) < max_active and roll < 0.3:
        prompt = rng.choice(
            (
                1,
                page_size - 1,
                page_size,
                page_size + 1,
                3 * page_size + 7,
                9 * page_size,
            )
        )
        donors = sorted(world.tree_paths) + [
            rid for rid in active if world.requests[rid].pages
        ]
        if donors and rng.random() < 0.6:
            donor = rng.choice(donors)
            shareable = len(world.requests[donor].pages)
            world.admit(prompt, match_from=donor, match_pages=rng.randint(1, shareable))
            return "admit_shared"
        world.admit(prompt)
        return "admit"
    if active and roll < 0.45:
        rid = rng.choice(active)
        world.finish(rid, donate=rng.random() < 0.7)
        return "finish"
    if active and roll < 0.5:
        world.abort(rng.choice(active))
        return "abort"
    if active and roll < 0.55:
        prompt = world.retract(rng.choice(active))
        world.admit(prompt)
        return "retract"
    if active and roll < 0.6 and world.tree_paths:
        rid = rng.choice(active)
        request = world.requests[rid]
        path = rng.choice(sorted(world.tree_paths))
        limit = min(len(world.tree_paths[path]), len(request.pages) - 1)
        if limit > 0 and world.dedup(rid, path=path, count=rng.randint(1, limit)):
            return "dedup"
    if roll < 0.7 and world.tree_pages:
        world.evict(rng.randint(1, 4))
        return "evict"
    if roll < 0.75 and len(active) > 1:
        world.reorder()
        return "reorder"
    (decode or world.decode_step)()
    return "decode"
