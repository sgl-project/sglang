# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decode keeper's view of one SGLang decode rank's KV allocator (scheduler thread only).

A page id is ``token slot // page_size``; it indexes every KV buffer of the rank the same way (Atrium's slot id).
Page ids a request owns live in its ``req_to_token`` row on the GPU; reading them on the scheduler thread would sync
with the forward in flight, so ``snap`` copies the row's page heads to pinned host memory behind an event and the
keeper reads them a step later (``Snap.ready``).

No pinned memory is allocated on the scheduler thread: the snapshots and the ids of freed pages go through two
pinned buffers made once (a pinned allocation costs more than the whole per-step budget of the keeper: 150 us per
free, measured). A buffer is reused from its start only when what was queued from it has been read (the
snapshots) or copied (the frees); otherwise that one call falls back to a pinned tensor of its own (counted).

With a window pool beside the full-attention one (SGLang's SWA allocator) the pages are full-attention pages: they are
counted and freed on that side (``full_band``), and a finished request's window rows under the held pages go back at
its release (``free_window``), so a held page never keeps a window peer."""

import numpy as np

__all__ = ["PagePool", "Snap", "band_pages", "full_band"]


def full_band(allocator):
    """The allocator of the full-attention pages: SGLang's SWA allocator keeps them on its full side."""
    return allocator.full_attn_allocator if getattr(allocator, "has_window_pool", False) else allocator


def band_pages(band, page_size: int) -> int:
    """The pages of the full-attention band ``band`` (``full_band``)."""
    return int(getattr(band, "num_pages", 0) or band.size // int(page_size))


class Snap:
    """Page ids of a row's first ``n`` pages, copied device -> host without a sync."""

    __slots__ = ("_host", "_event", "_ps", "_pages", "_pool")

    def __init__(self, host, event, page_size: int, pool=None):
        self._host, self._event, self._ps, self._pages = host, event, page_size, None
        self._pool = pool  # the PagePool whose snapshot buffer ``host`` is a part of

    def ready(self) -> bool:
        return self._event is None or self._event.query()

    def pages(self) -> np.ndarray:
        if self._pages is None:
            h = self._host
            a = h.numpy() if hasattr(h, "numpy") else np.asarray(h)
            self._pages = (a.astype(np.int64, copy=False) // self._ps).copy()
            self._host = None
            if self._pool is not None:
                self._pool._snaps_live -= 1
        return self._pages


class PagePool:
    #: read_at_pick page words (exportepoch.PageWords, set by decode.attach): every page Atrium gives back has its word
    #: 0 before the allocator holds it (the keeper's frees, d_yield's reclaim: all through ``free``; a class default,
    #: so the tier's pool, whose ``__init__`` is its own, has none)
    page_words = None

    def __init__(self, allocator, req_to_token, page_size: int, torch_mod=None):
        self.allocator = allocator
        self.band = full_band(allocator)
        self.window = allocator.target_window_pool() if self.band is not allocator else None
        self.req_to_token = req_to_token
        self.page_size = int(page_size)
        self.num_pages = band_pages(self.band, self.page_size)
        self._torch = torch_mod
        self._cuda = torch_mod is not None and getattr(req_to_token, "is_cuda", False)
        self.device = getattr(req_to_token, "device", None)
        self.slow_frees = self.slow_snaps = 0  # calls that had to allocate pinned memory of their own
        if self._cuda:
            t = torch_mod
            # ids of freed pages on their way to the device; the event marks the latest copy queued from it
            self._stage = t.empty((2 * self.num_pages + 8,), dtype=t.int64, pin_memory=True)
            self._stage_np = self._stage.numpy()
            self._stage_off = 0
            self._stage_ev = t.cuda.Event()
            # row snapshots not read yet (the keeper reads them in order, within a step or two)
            self._ring = t.empty((max(1 << 16, 4 * self.num_pages),), dtype=req_to_token.dtype, pin_memory=True)
            self._ring_off = 0
            self._snaps_live = 0

    @classmethod
    def from_scheduler(cls, scheduler) -> "PagePool":
        import torch

        alloc = scheduler.token_to_kv_pool_allocator
        return cls(alloc, scheduler.req_to_token_pool.req_to_token, alloc.page_size, torch)

    def free_pages(self) -> int:
        return self.band.available_size() // self.page_size

    def take(self, n: int):
        """``n`` free pages as page ids: the pages the band's ``alloc(n * page_size)`` hands out (the head of its sorted
        free list, merged first when short; None when it has fewer), as a view of that list. ``alloc`` would expand them
        into token slots on the device (three launches, three device tensors); a take launches nothing."""
        b = self.band
        if n > len(b.free_pages):
            b.merge_and_sort_free()
        if n > len(b.free_pages):
            return None
        pages, b.free_pages = b.free_pages[:n], b.free_pages[n:]
        return pages if self._torch is not None else np.asarray(pages, np.int64)

    def window_free_pages(self) -> int:
        """The window band's free pages (its own page space; the outer allocator reports the smaller band)."""
        return self.allocator.swa_attn_allocator.available_size() // self.page_size

    def free_window(self, kv, full: int) -> None:
        """Before [0, full) of a finished row is held: free its window rows there, split as SGLang's release splits
        them (``free_kv_row_segments``: [dead_lo, cursor) left the window already, the rest is mapped)."""
        if self.window is None:
            return
        lo = kv.window_dead_lo(self.page_size)
        start = min(max(kv.get_evicted_seqlen(self.window), lo), full)
        row = self.req_to_token[kv.req_pool_idx]
        if lo:
            self.allocator.free_swa_segment(row[:min(lo, full)], start_pos=0)
        self.allocator.free_swa_segment(row[start:full], start_pos=start)

    def snap(self, req_pool_idx: int, n_pages: int) -> Snap:
        """Page ids of the row's pages [0, n_pages) (their first token slots // page_size), asynchronously."""
        ps = self.page_size
        heads = self.req_to_token[req_pool_idx, 0 : n_pages * ps : ps]
        if not self._cuda:
            return Snap(np.array(heads, dtype=np.int64), None, ps)
        t = self._torch
        off = self._ring_off
        if off + n_pages > len(self._ring):
            if self._snaps_live or n_pages > len(self._ring):  # unread snapshots at the start: not over them
                self.slow_snaps += 1
                host = t.empty((n_pages,), dtype=heads.dtype, pin_memory=True)
                host.copy_(heads, non_blocking=True)
                ev = t.cuda.Event()
                ev.record()
                return Snap(host, ev, ps)
            off = 0
        host = self._ring[off:off + n_pages]
        host.copy_(heads, non_blocking=True)
        ev = t.cuda.Event()
        ev.record()
        self._ring_off = off + n_pages
        self._snaps_live += 1
        return Snap(host, ev, ps, self)

    def free(self, pages: np.ndarray) -> int:
        """Return exactly these pages to the allocator (no dedup, no device sync); with page words, each page's word 0
        first."""
        n = int(len(pages))
        if n == 0:
            return 0
        if self.page_words is not None:
            self.page_words.store(pages, 0)
        if self._torch is None:
            self.band.free_page_ids(np.asarray(pages, dtype=np.int64))
            return n
        t = self._torch
        if not self._cuda:
            self.band.free_page_ids(t.from_numpy(np.ascontiguousarray(pages, dtype=np.int64)))
            return n
        self.band.free_page_ids(self._to_device(pages))
        return n

    def _to_device(self, pages: np.ndarray):
        """Page ids on the device, copied from the stage on the caller's stream (no sync)."""
        t, n = self._torch, int(len(pages))
        off = self._stage_off
        if off + n > len(self._stage_np):
            if n > len(self._stage_np) or not self._stage_ev.query():  # copies from its start still queued
                self.slow_frees += 1
                ids = t.from_numpy(np.ascontiguousarray(pages, dtype=np.int64)).pin_memory()
                return ids.to(self.device, non_blocking=True)
            off = 0
        self._stage_np[off:off + n] = pages
        ids = self._stage[off:off + n].to(self.device, non_blocking=True)
        self._stage_ev.record()
        self._stage_off = off + n
        return ids

    def write_row(self, row: int, pieces) -> None:
        """Map the row's pages [a, a + len(pages)) to ``pages``, for each (a, pages) of ``pieces`` (a landing that took
        held pages over), on the caller's stream: SGLang's forward stream waits for it before the next forward."""
        ps = self.page_size
        for a, pages in pieces:
            lo, hi = a * ps, (a + len(pages)) * ps
            if not self._cuda:
                slots = (np.asarray(pages, np.int64)[:, None] * ps + np.arange(ps)).ravel()
                self.req_to_token[row, lo:hi] = slots if self._torch is None else self._torch.from_numpy(slots)
                continue
            ids = self._to_device(pages)
            ar = self._torch.arange(ps, device=ids.device, dtype=ids.dtype)
            self.req_to_token[row, lo:hi] = (ids[:, None] * ps + ar).view(-1)
