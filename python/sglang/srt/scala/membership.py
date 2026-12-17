# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-side membership ledger and per-unit immutable snapshots.

SGLang decides which allocator pages and request slots every request owns; the
ledger only mirrors those decisions on the host, incrementally, at the events
where they happen (page allocation, radix prefix match, COW/dedup replacement,
retraction, exit).  Per unit it publishes one immutable ``MembershipSnapshot``
whose ``pages_version`` / ``slots_version`` only change when the batch's page
or request-slot union changes, so descriptor programs are rebuilt only then.

Never a second source of truth: page ids come from the paged allocator's
host shadow (same allocation order as the device free list), prefix pages from
radix tree nodes, request slots from the request pool's CPU mirror.

The decode batch's page union is maintained incrementally: per-page reference
counts over the running requests plus a sorted numpy array edited with
insert/delete when a page's count crosses zero.  Only requests whose page
version changed (or that joined/left the running batch) are touched, and the
union version moves only when the union set changes, so descriptor blocks are
rebuilt exactly when the transferred pages differ.  Prefill units carry only
the requests being prefilled (SGLang schedules them apart from the running
batch), so their union is taken directly from those few requests without
disturbing the running-batch counts.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Optional

import msgspec
import numpy as np
import torch

from sglang.srt.scala import state as scala_state
from sglang.srt.scala.paged_layout import PagedStateLayout

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req, ReqKvInfo
    from sglang.srt.managers.schedule_batch import ScheduleBatch

_EMPTY = np.zeros(0, dtype=np.int64)


def attach_membership_ledger(
    allocator,
    *,
    track_request_slots: bool,
    dcp_size: int,
    dcp_rank: int,
    mamba_cache_chunk_size: int,
    mamba_track_interval: int,
    request_table=None,
) -> None:
    """Attach SCALA's host ledger to the configured SCALA paged allocator."""
    from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool
    from sglang.srt.scala.allocator import ScalaPagedTokenToKVPoolAllocator

    if not isinstance(allocator, ScalaPagedTokenToKVPoolAllocator):
        raise ValueError("SCALA requires the paged allocator over an arena pool")
    token_pool = allocator.get_kvcache()
    physical_pool = (
        token_pool.full_kv_pool
        if isinstance(token_pool, HybridLinearKVPool)
        else token_pool
    )
    layout = PagedStateLayout(
        allocator_page_size=allocator.page_size,
        physical_page_size=physical_pool.page_size,
        dcp_size=dcp_size,
        dcp_rank=dcp_rank,
    )
    physical_pool.set_scala_paged_state_layout(layout)
    allocator.scala_ledger = MembershipLedger(
        page_size=layout.allocator_page_size,
        track_request_slots=track_request_slots,
        paged_state_layout=layout,
        mamba_cache_chunk_size=mamba_cache_chunk_size,
        mamba_track_interval=mamba_track_interval,
        request_table=request_table,
    )


class MembershipSnapshot(msgspec.Struct, frozen=True, eq=False):
    mode: str  # "prefill" | "decode"
    pages_version: int
    pages: np.ndarray  # sorted unique rank-local physical page ids (> 0)
    rows: (
        np.ndarray
    )  # exact rows written this unit (decode: one per request, batch order)
    slots_version: int
    request_slots: (
        np.ndarray
    )  # sorted unique physical request slots (recurrent families)
    fresh_request_slots: tuple[int, ...] = ()  # canonical state must be zero before use
    # (slot, source slot): the radix prefix's donated state seeds this slot (Mamba COW)
    cow_request_slots: tuple[tuple[int, int], ...] = ()
    # checkpoint slots the kernels write this unit (D2H only, never read)
    tracked_request_slots: tuple[int, ...] = ()


def set_request_pages(req: Req, *, pages: list[int], last_slot: Optional[int]) -> None:
    """Record SGLang's allocator-page ownership for ``req``.

    Under DCP, ``last_slot`` is a virtual allocator row. The ledger keeps that
    canonical geometry internally and localizes rows only in the published
    snapshot consumed by SCALA's rank-local MLA pool.
    """
    kv = req.kv
    kv.scala_kv_pages = pages
    kv.scala_last_kv_slot = last_slot
    kv.scala_pages_version += 1
    kv.scala_membership_registered = True


def reset_request_pages(req: Req) -> None:
    set_request_pages(req, pages=[], last_slot=None)
    req.kv.scala_membership_registered = False


def last_slot_of_prefix(
    pages: list[int], prefix_len: int, page_size: int
) -> Optional[int]:
    if not pages or prefix_len == 0:
        return None
    return pages[-1] * page_size + (prefix_len - 1) % page_size


def request_pages_for_range(
    kv: ReqKvInfo, start: int, stop: int, page_size: int
) -> tuple[int, ...]:
    """Host pages that own row positions ``[start, stop)`` of a request's row."""
    if start % page_size:
        raise RuntimeError(
            f"SCALA release is misaligned: start={start} page_size={page_size}"
        )
    first_page = start // page_size
    last_page = -(-stop // page_size)
    pages = tuple(kv.scala_kv_pages[first_page:last_page])
    if len(pages) != last_page - first_page:
        raise RuntimeError(
            "SCALA request page metadata is incomplete: "
            f"rows=[{start}, {stop}) pages={len(kv.scala_kv_pages)}"
        )
    return pages


def free_row_ranges(
    allocator, kv: ReqKvInfo, row: torch.Tensor, ranges: list[tuple[int, int]]
) -> None:
    """Free row positions of one request by the host pages that own them.

    ``ranges`` are coalesced, ascending and half-open. Every range is checked
    before the allocator is touched, and all of them go out in one free.
    """
    page_size = allocator.page_size
    parts: list[torch.Tensor] = []
    pages: list[int] = []
    for start, stop in ranges:
        if stop <= start:
            continue
        pages.extend(request_pages_for_range(kv, start, stop, page_size))
        parts.append(row[start:stop])
    if parts:
        allocator.free(torch.cat(parts), host_page_ids=tuple(pages))


class MembershipLedger:
    def __init__(
        self,
        *,
        page_size: int,
        track_request_slots: bool,
        paged_state_layout: Optional[PagedStateLayout] = None,
        mamba_cache_chunk_size: int = 0,  # > 0: radix checkpoints (ping-pong slots)
        mamba_track_interval: int = 0,
        request_table: Optional[Any] = None,
    ) -> None:
        if page_size <= 0:
            raise ValueError("SCALA membership needs a positive page size")
        if (mamba_cache_chunk_size > 0) != (mamba_track_interval > 0):
            raise ValueError(
                "SCALA checkpoint tracking needs both chunk size and interval"
            )
        self.page_size = page_size
        self.paged_state_layout = paged_state_layout or PagedStateLayout.identity(
            page_size
        )
        if self.paged_state_layout.allocator_page_size != page_size:
            raise ValueError(
                "SCALA membership page size must match the allocator page size"
            )
        self.track_request_slots = track_request_slots
        self.mamba_cache_chunk_size = mamba_cache_chunk_size
        self.mamba_track_interval = mamba_track_interval
        # The worker's request table; only the PD decode import reads it
        # (snapshots get the table from their batch).
        self.request_table = request_table
        self._serial = 0
        self._refcounts: dict[int, int] = {}  # page -> batch requests owning it
        self._members: dict[
            int, tuple[Req, int, list[int]]
        ] = {}  # serial -> (req, version, pages)
        self._pages_version = 0
        self._pages = _EMPTY
        self._slots_key: Optional[tuple] = None
        self._slots_version = 0
        self._slots = _EMPTY
        self.snapshots = 0
        self.page_rebuilds = 0

    # -- request registration ------------------------------------------------

    def _serial_of(self, req: Req) -> int:
        kv = req.kv
        if kv.scala_serial is None:
            self._serial += 1
            kv.scala_serial = self._serial
        return kv.scala_serial

    def _register_prefix(self, req: Req, prefix_len: int, batch: ScheduleBatch) -> bool:
        """Make sure ``req`` owns exactly the pages of its device prefix.

        Returns whether this call registered the request.
        """
        page_size = self.page_size
        kv = req.kv
        if not kv.scala_membership_registered:
            pages: list[int] = []
            if prefix_len:
                if prefix_len % page_size:
                    raise self._prefix_drift(req, prefix_len, pages=0)
                # Adopted from the admission-locked tree path, the node SGLang
                # itself reads the prefix indices from at allocation.
                path = batch.tree_cache.path_scala_pages(req.last_node)
                pages = list(path[: prefix_len // page_size])
                if len(pages) != prefix_len // page_size:
                    raise self._prefix_drift(req, prefix_len, pages=len(pages))
            set_request_pages(
                req,
                pages=pages,
                last_slot=last_slot_of_prefix(pages, prefix_len, page_size),
            )
            return True
        if prefix_len == 0:
            return False
        expected_pages = (prefix_len + page_size - 1) // page_size
        if (
            len(kv.scala_kv_pages) == expected_pages
            and kv.scala_last_kv_slot is not None
            and kv.scala_last_kv_slot % page_size == (prefix_len - 1) % page_size
        ):
            return False
        raise self._prefix_drift(req, prefix_len, pages=len(kv.scala_kv_pages))

    @staticmethod
    def _prefix_drift(req: Req, prefix_len: int, *, pages: int) -> RuntimeError:
        # Never repaired from the device page table: the ledger mirrors SGLang's
        # decisions at their events, so drift here is a bug, not a fallback.
        return RuntimeError(
            f"SCALA prefix membership drifted: rid={req.rid!r} prefix_len={prefix_len} "
            f"pages={pages} last_slot={req.kv.scala_last_kv_slot}"
        )

    # -- per-unit snapshots ---------------------------------------------------

    def _take_allocated_pages(self, batch: ScheduleBatch) -> tuple[int, ...]:
        return batch.token_to_kv_pool_allocator.take_scala_allocated_pages()

    def import_pd_decode_preallocation(self, req, allocator, *, fill_len: int) -> None:
        """Record pages whose canonical state will arrive through PD.

        Decode preallocates native page and recurrent-slot identities before
        publishing their addresses to prefill.  Consume the allocator's host
        record at that event so the first decode snapshot sees the transferred
        canonical history without reading the device page table back.
        """
        kv = req.kv
        if kv.scala_membership_registered:
            raise RuntimeError("SCALA PD decode request was already imported")
        if fill_len < 0:
            raise ValueError("SCALA PD decode fill length must be nonnegative")
        if self.track_request_slots and kv.mamba_cow_src_index is not None:
            raise RuntimeError("SCALA PD decode does not support radix state COW")
        if self.track_request_slots:
            # The recurrent slot may have been freed while a step that still
            # writes it back is in flight; the caller publishes it to the peer next.
            scala_state.drain_canonical_writeback()
        pages = allocator.take_scala_allocated_pages()
        expected = (fill_len + self.page_size - 1) // self.page_size
        if len(pages) != expected:
            raise RuntimeError(
                "SCALA PD decode preallocation record is incomplete: "
                f"got {len(pages)} pages, expected {expected}"
            )
        last_slot = last_slot_of_prefix(list(pages), fill_len, self.page_size)
        set_request_pages(req, pages=list(pages), last_slot=last_slot)
        if self.track_request_slots:
            if self.request_table is None:
                raise RuntimeError("SCALA PD decode import needs the request table")
            self.request_table.record_scala_request_slots([req])
            # NIXL will populate this request's canonical recurrent row.  The
            # request cannot enter a decode batch before native transfer
            # completion, so the first H2D must read it instead of fresh zeros.
            kv.mamba_needs_clear = False

    def _own(self, pages, added: list[int]) -> None:
        refcounts = self._refcounts
        for page in pages:
            count = refcounts.get(page, 0)
            refcounts[page] = count + 1
            if count == 0:
                added.append(page)

    def _disown(self, pages, removed: list[int]) -> None:
        refcounts = self._refcounts
        for page in pages:
            count = refcounts[page] - 1
            if count:
                refcounts[page] = count
            else:
                del refcounts[page]
                removed.append(page)

    def _pages_of_prefill_batch(self, batch: ScheduleBatch) -> tuple[int, np.ndarray]:
        """Union of the prefilling requests' pages (their cached prefixes)."""
        union: set[int] = set()
        for req in batch.reqs:
            union.update(req.kv.scala_kv_pages)
        pages = np.fromiter(sorted(union), dtype=np.int64, count=len(union))
        self._pages_version += 1
        self.page_rebuilds += 1
        return self._pages_version, pages

    def _pages_of_batch(self, batch: ScheduleBatch) -> tuple[int, np.ndarray]:
        """Running-batch union, edited only for requests whose pages changed."""
        live: set[int] = set()
        added: list[int] = []
        removed: list[int] = []
        members = self._members
        for req in batch.reqs:
            serial = self._serial_of(req)
            live.add(serial)
            version = req.kv.scala_pages_version
            previous = members.get(serial)
            if previous is not None and previous[1] == version:
                continue
            pages = req.kv.scala_kv_pages  # replaced, never mutated in place
            if previous is None:
                self._own(pages, added)
            else:
                old = previous[2]
                n = len(old)
                if len(pages) >= n and pages[:n] == old:
                    self._own(pages[n:], added)  # append-only growth
                else:  # radix replacement / COW / retraction
                    old_set, new_set = set(old), set(pages)
                    self._own(new_set - old_set, added)
                    self._disown(old_set - new_set, removed)
            members[serial] = (req, version, pages)
        for serial in members.keys() - live:
            self._disown(members.pop(serial)[2], removed)
        if added or removed:
            union = self._pages
            if removed:
                gone = np.fromiter(removed, dtype=np.int64, count=len(removed))
                gone.sort()
                union = np.delete(union, np.searchsorted(union, gone))
            if added:
                new = np.fromiter(added, dtype=np.int64, count=len(added))
                new.sort()
                union = np.insert(union, np.searchsorted(union, new), new)
            self._pages = union
            self._pages_version += 1
            self.page_rebuilds += 1
        return self._pages_version, self._pages

    @property
    def shared_page_references(self) -> int:
        """Extra references beyond one per page (validation metric, not hot path)."""
        return sum(count - 1 for count in self._refcounts.values() if count > 1)

    def _slots_of_batch(self, batch: ScheduleBatch) -> tuple[int, np.ndarray]:
        if not self.track_request_slots:
            return 0, _EMPTY
        pool = batch.req_to_token_pool
        slots = tuple(
            sorted(
                {pool.get_scala_mamba_slot(req.kv.req_pool_idx) for req in batch.reqs}
            )
        )
        if slots != self._slots_key:
            self._slots = np.fromiter(slots, dtype=np.int64, count=len(slots))
            self._slots_key = slots
            self._slots_version += 1
        return self._slots_version, self._slots

    def _fresh_slots(self, batch: ScheduleBatch) -> tuple[int, ...]:
        """Request slots whose recurrent state SGLang zeroes for this unit.

        Read on the CPU from the requests' clear flags before SGLang consumes
        them; the engine streams zeros into these slots instead of canonical
        rows, so no host memset or device sync is needed.
        """
        if not self.track_request_slots:
            return ()
        pool = batch.req_to_token_pool
        return tuple(
            sorted(
                pool.get_scala_mamba_slot(req.kv.req_pool_idx)
                for req in batch.reqs
                if req.kv.mamba_needs_clear
            )
        )

    def _cow_slots(self, batch: ScheduleBatch) -> tuple[tuple[int, int], ...]:
        """(slot, source) pairs for requests SGLang seeded from a radix prefix's state.

        SGLang records the donated source slot on the request at admission and
        would copy it on the device before the forward; SCALA instead streams
        the source's canonical rows as this slot's H2D source (the device copy
        is a no-op on the arena pool).  One device read per admission.
        """
        if not self.track_request_slots:
            return ()
        pool = batch.req_to_token_pool
        pairs = []
        for req in batch.reqs:
            if req.kv.mamba_cow_src_index is not None:
                pairs.append(
                    (
                        pool.get_scala_mamba_slot(req.kv.req_pool_idx),
                        int(req.kv.mamba_cow_src_index.item()),
                    )
                )
        return tuple(sorted(pairs))

    def _tracked_slots(
        self,
        batch: ScheduleBatch,
        *,
        decode: bool,
        track_mask: Optional[Sequence[bool]] = None,
        track_positions: Optional[Sequence[int]] = None,
    ) -> tuple[int, ...]:
        """Ping-pong checkpoint slots the KDA kernels write during this unit.

        Prefill: the requests SGLang's own track mask selects, at the ping-pong
        position each entry captured.  Decode: a step landing on the track
        interval (lengths after this token), SGLang's ``mamba_track_mask`` rule.
        """
        if not self.track_request_slots or self.mamba_cache_chunk_size == 0:
            return ()
        pool = batch.req_to_token_pool
        slots: set[int] = set()
        if decode:
            for req, seq_len in zip(batch.reqs, batch.seq_lens_cpu.tolist()):
                if (int(seq_len) + 1) % self.mamba_track_interval == 0:
                    slots.add(
                        pool.get_scala_mamba_track_slot(
                            req.kv.req_pool_idx, req.kv.mamba_next_track_idx
                        )
                    )
        else:
            for req, tracked, position in zip(
                batch.reqs, track_mask, track_positions, strict=True
            ):
                if tracked:
                    slots.add(
                        pool.get_scala_mamba_track_slot(req.kv.req_pool_idx, position)
                    )
        return tuple(sorted(slots))

    def extend_snapshot(
        self,
        batch: ScheduleBatch,
        *,
        track_mask: Optional[Sequence[bool]] = None,
        track_positions: Optional[Sequence[int]] = None,
    ) -> MembershipSnapshot:
        """One prefill chunk: register prefixes, claim new pages, derive exact rows.

        ``track_mask`` and ``track_positions`` are SGLang's per-request prefill
        checkpoint entries; required when the ledger tracks checkpoints.
        """
        if self.mamba_cache_chunk_size > 0 and (
            track_mask is None or track_positions is None
        ):
            raise RuntimeError(
                "SCALA checkpoint tracking needs the prefill track mask and positions"
            )
        page_size = self.page_size
        allocated = self._take_allocated_pages(batch)
        cursor = 0
        rows: list[int] = []
        seq_lens = batch.seq_lens_cpu.tolist()
        fresh: list[Req] = []
        for req, prefix_len in zip(batch.reqs, batch.prefix_lens):
            if self._register_prefix(req, int(prefix_len), batch):
                fresh.append(req)
        if fresh and self.track_request_slots:
            # One stacked device read fills the slot mirror the getters read.
            batch.req_to_token_pool.record_scala_request_slots(fresh)
        # H2D streams the pages owned *before* this unit: freshly allocated pages
        # hold no canonical rows yet and are filled by compute after READY.
        resident = self._pages_of_prefill_batch(batch)
        for req, prefix_len, seq_len in zip(batch.reqs, batch.prefix_lens, seq_lens):
            prefix_len, seq_len = int(prefix_len), int(seq_len)
            new_page_count = (seq_len + page_size - 1) // page_size - (
                prefix_len + page_size - 1
            ) // page_size
            new_pages = allocated[cursor : cursor + new_page_count]
            cursor += new_page_count
            if len(new_pages) != new_page_count:
                raise RuntimeError("SCALA allocator host-page record is incomplete")
            remaining = seq_len - prefix_len
            last_slot = req.kv.scala_last_kv_slot
            if remaining and prefix_len % page_size:
                if last_slot is None:
                    raise RuntimeError("SCALA partial prefix has no physical tail slot")
                used = min(remaining, page_size - prefix_len % page_size)
                rows.extend(range(last_slot + 1, last_slot + 1 + used))
                last_slot += used
                remaining -= used
            for page_id in new_pages:
                used = min(remaining, page_size)
                if used <= 0:
                    raise RuntimeError("SCALA allocator returned an unused page")
                first = int(page_id) * page_size
                rows.extend(range(first, first + used))
                last_slot = first + used - 1
                remaining -= used
            if remaining:
                raise RuntimeError(
                    "SCALA host membership did not cover the prefill chunk"
                )
            if new_pages or last_slot != req.kv.scala_last_kv_slot:
                set_request_pages(
                    req,
                    pages=req.kv.scala_kv_pages + [int(p) for p in new_pages],
                    last_slot=last_slot,
                )
        if cursor != len(allocated):
            raise RuntimeError("SCALA allocator returned unclaimed pages")
        return self._snapshot(
            batch,
            mode="prefill",
            rows=np.fromiter(sorted(rows), dtype=np.int64, count=len(rows)),
            resident=resident,
            track_mask=track_mask,
            track_positions=track_positions,
        )

    def decode_snapshot(self, batch: ScheduleBatch) -> MembershipSnapshot:
        """One decode token per request: claim boundary pages, one exact row each."""
        page_size = self.page_size
        allocated = self._take_allocated_pages(batch)
        resident = self._pages_of_batch(batch)
        cursor = 0
        rows = np.empty(len(batch.reqs), dtype=np.int64)
        for index, (req, old_seq_len) in enumerate(
            zip(batch.reqs, batch.seq_lens_cpu.tolist())
        ):
            kv = req.kv
            if kv.scala_last_kv_slot is None:
                raise RuntimeError("SCALA decode requires host membership from prefill")
            if int(old_seq_len) % page_size == 0:
                if cursor >= len(allocated):
                    raise RuntimeError(
                        "SCALA decode page allocation record is incomplete"
                    )
                page_id = int(allocated[cursor])
                cursor += 1
                row = page_id * page_size
                set_request_pages(
                    req, pages=kv.scala_kv_pages + [page_id], last_slot=row
                )
            else:
                row = kv.scala_last_kv_slot + 1
                kv.scala_last_kv_slot = row  # same pages: no version bump
            rows[index] = row
        if cursor != len(allocated):
            raise RuntimeError("SCALA allocator returned unclaimed decode pages")
        return self._snapshot(batch, mode="decode", rows=rows, resident=resident)

    def _snapshot(
        self,
        batch: ScheduleBatch,
        *,
        mode: str,
        rows: np.ndarray,
        resident: tuple[int, np.ndarray],
        track_mask: Optional[Sequence[bool]] = None,
        track_positions: Optional[Sequence[int]] = None,
    ) -> MembershipSnapshot:
        pages_version, pages = resident
        slots_version, slots = self._slots_of_batch(batch)
        self.snapshots += 1
        return MembershipSnapshot(
            mode=mode,
            pages_version=pages_version,
            pages=self.paged_state_layout.local_pages(pages),
            rows=self.paged_state_layout.local_rows(rows),
            slots_version=slots_version,
            request_slots=slots,
            fresh_request_slots=self._fresh_slots(batch),
            cow_request_slots=self._cow_slots(batch),
            tracked_request_slots=self._tracked_slots(
                batch,
                decode=mode == "decode",
                track_mask=track_mask,
                track_positions=track_positions,
            ),
        )


def replace_request_pages_after_radix_insert(
    req: Req,
    *,
    matched_pages: tuple[int, ...],
    new_prefix_len: int,
    previous_pages: tuple[int, ...],
    previous_last_slot: Optional[int],
    page_size: int,
) -> None:
    """Adopt the radix tree's (possibly shared) pages for the cached prefix.

    With overlap scheduling (depth one) the next decode may already have
    appended a page before this prefill result is processed; only the
    completed radix prefix is replaced and every later page (including that
    in-flight decode page) is retained.
    """
    pages = list(matched_pages)
    tail_start_page = new_prefix_len // page_size
    pages.extend(previous_pages[tail_start_page:])
    if len(previous_pages) > tail_start_page:
        if previous_last_slot is None:
            raise RuntimeError("SCALA overlap tail is missing its last slot")
        last_slot = pages[-1] * page_size + previous_last_slot % page_size
    else:
        last_slot = last_slot_of_prefix(pages, new_prefix_len, page_size)
    set_request_pages(req, pages=pages, last_slot=last_slot)
