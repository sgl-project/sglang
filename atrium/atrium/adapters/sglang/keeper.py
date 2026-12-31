# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decode keeper: pages atrium holds on one SGLang decode rank (scheduler thread only).

Row mode (the decode server runs with ``disable-radix-cache``): a finished request's full pages are protected
from its own release (``protect_prefix``) and stay allocated; SGLang's tree never sees them, so its eviction cannot
take them. They go back to the allocator through ``apply`` of a directory ``DropOrder`` (a wildcard order uses
``release_all``). The partial last page is freed by SGLang as usual.

A drop frees exactly the pages it names. The directory decides which pages of a request's prompt stay: when a
conversation branches and its next request lands on another rank, it moves the shared prefix there (a drop of those
pages here) and keeps the rest of the old prompt here, and later plans read both. (Freeing a hold from its first
dropped page on, as this did before, left the directory planning reads of pages already free.)

Invariants (``check``): a page is held by at most one hold; held pages are never in the allocator's free list (the
allocator never handed them out twice); a page with a pending adopt is protected but not yet held.

The page ids of a finished request are read from its row a step later (``PagePool.snap``); ``exec_adopt`` is called
then, and a False answer frees them at once."""
import time
from collections import deque
from dataclasses import dataclass, field
from functools import partial
from typing import Deque, Dict, List, Optional

import numpy as np

from atrium.service import protocol as P

from .pagepool import PagePool, Snap

__all__ = ["Hold", "Keeper", "KeeperStats"]


@dataclass
class Hold:
    hid: int
    rid: str
    pages: np.ndarray  # page ids in token order; those whose owner is still this hold are held
    n: int  # how many are
    slot: Optional[tuple] = None  # its claim's hold slot (slot, generation): export epochs
    claim = None  # its request's claim (rankstate.GenRequest): a drop order sent before the service read it is not of it
    # d_yield (yieldcache, which sets them on every hold it sees): class defaults, not fields, so a hold made without it
    # stores nothing more
    top = 0  # pages [top, len) are no longer held; a reclaim takes from below it
    yent = None  # its entry in the reclaim order


@dataclass
class _Pending:
    kind: str  # "received" | "adopt"
    rid: str
    tokens: object
    prompt_len: int
    snap: Snap
    t0: float
    row: Optional[int] = None  # the native request's row (req_pool_idx): which landing of its rid it is


@dataclass
class KeeperStats:
    holds: int = 0
    held_pages: int = 0
    adopted: int = 0
    declined: int = 0
    received: int = 0
    orders: int = 0
    dropped_pages: int = 0
    unknown_drop_pages: int = 0
    released_all: int = 0
    deficits: int = 0
    apply_us_max: float = 0.0  # order handling of one step (bookkeeping; the pages go back in the step's one free)
    apply_us_sum: float = 0.0
    apply_calls: int = 0
    free_us_max: float = 0.0  # the step's one PagePool.free (ids to the device, the allocator's free_page_ids)
    free_us_sum: float = 0.0
    free_calls: int = 0
    deferred_orders: int = 0
    snap_lag_max_ms: float = 0.0  # snapshot taken -> read at a safe point (a scheduler iteration or more)
    snap_lag_sum_ms: float = 0.0
    snaps: int = 0
    # deficit episodes (decode._deficit: a report after a paced check that reported none): how many, and at each start
    # the held pages and the full-attention pages the rank's demotions still copy out (sum, max)
    deficit_starts: int = 0
    deficit_held_pages_sum: int = 0
    deficit_held_pages_max: int = 0
    deficit_moving_pages_sum: int = 0
    deficit_moving_pages_max: int = 0
    extra: Dict[str, int] = field(default_factory=dict)

    def deficit_start(self, moving_pages: int) -> None:
        self.deficit_starts += 1
        self.deficit_held_pages_sum += self.held_pages
        self.deficit_held_pages_max = max(self.deficit_held_pages_max, self.held_pages)
        self.deficit_moving_pages_sum += moving_pages
        self.deficit_moving_pages_max = max(self.deficit_moving_pages_max, moving_pages)

    def as_dict(self) -> dict:
        d = dict(self.__dict__)
        d.pop("extra")
        d.update(self.extra)
        return d


def _free_less_reserve(pool: PagePool, reserved_tokens) -> int:
    """The allocator's free pages less SGLang's output reserve (``DecodeOutputReserve.total``, O(1)), in whole pages."""
    return max(0, pool.free_pages() - -(-reserved_tokens() // pool.page_size))


def _tokens_array(tokens) -> np.ndarray:
    if isinstance(tokens, np.ndarray):
        return tokens
    if isinstance(tokens, tuple):
        return np.concatenate([_tokens_array(t) for t in tokens]) if tokens else np.zeros(0, np.int64)
    try:
        return np.frombuffer(tokens, dtype=np.int64)  # array("q")
    except (TypeError, ValueError):
        return np.asarray(tokens, dtype=np.int64)


class Keeper:
    zeros = None  # ATRIUM_D_WORD_ZERO_STATS: exportepoch.WordZeros, noted at every free (decode.attach)
    trace = None  # ATRIUM_CLASH_TRACE: clashtrace.ClashTrace, noted at every page event (decode.attach)

    def __init__(self, pool: PagePool, rank, budget_us: float = 200.0, max_orders: int = 64,
                 clock=time.perf_counter, invalidate=None, write_sources=None, write_version=None, gens=None,
                 output_reserve=None, move_all: bool = False):
        self.pool = pool
        self.rank = rank
        self.budget_us = budget_us
        self.max_orders = max_orders
        self.clock = clock
        self.invalidate, self.write_sources = invalidate, write_sources
        self.gens = gens  # (export epochs: the per-hold generation slots, exportepoch.HoldGens)
        #: read_at_pick: a prefill reads at its pick without the service's grant, so every release moves the hold's
        #: slot before its pages go back, as a drop marked invalidate_export does (one store per hold released)
        self.move_all = move_all
        self.moved = []  # (move_all: [slot, old, new] of holds moved that keep pages, for the rank's next FREE)
        self.write_version, self._write_seen = write_version, None
        self._protected = False
        self._write_kept = []
        self._write_kept_pages = 0
        self.holds: Dict[int, Hold] = {}
        self.by_rid: Dict[str, List[int]] = {}
        # page -> hid (-1: not held); sized to the allocator, one int64 per page
        self.owner = np.full(pool.num_pages + 2, -1, dtype=np.int64)
        self._mark = np.zeros(pool.num_pages + 2, dtype=bool)  # scratch of _drain_pending, all False between uses
        self._batch: Optional[List[np.ndarray]] = None  # inside round(): pages to free, in one call at its end
        self._next = 1
        self._pending: Deque[_Pending] = deque()
        self._pending_pages = 0  # protected at a release, not yet adopted or freed
        #: (rid, row) -> its "received" entries still in _pending; (rid, row) -> how many of them a retraction cancelled
        #: (released natively before they drained: their pages are SGLang's again, never claimed). Keyed by the landing:
        #: two native requests of one rid land on different rows
        self._unclaimed: Dict[tuple, int] = {}
        self._cancelled: Dict[tuple, int] = {}
        self._orders: Deque = deque()
        self.stats = KeeperStats()
        self._note_free = rank.note_free if hasattr(rank, "note_free") else None
        # (SGLANG_DISAGG_DECODE_OUTPUT_RESERVE: free pages admitted requests will grow into are not free for the pool;
        # bound once, so a rank without it reports the allocator's count as before)
        self._free_now = pool.free_pages if output_reserve is None else partial(_free_less_reserve, pool,
                                                                                 output_reserve.total)
        grouped = hasattr(pool, "window") and pool.window is not None and hasattr(rank, "note_window_free")
        self._note_window = rank.note_window_free if grouped else None
        self.yld = None  # d_yield: the cache the allocator reclaims from (yieldcache.YieldCache)
        self.lr = None  # local room: the offered pages this rank drops on its own (localroom.LocalRoom)
        #: ATRIUM_D_LAND_ADOPT: (rid, row) -> [positions, row pages [0, k), claimed] of a landing that took held pages
        #: over, until the request's release: this keeper's hold of its pages (protect_finished) or ``lent_release``
        #: (ATRIUM_D_LAND_LEND: its lend id last)
        self.lent: Dict[tuple, list] = {}
        self.lends = None  # ATRIUM_D_LAND_LEND: the pages several landings' rows map (landlend.Lends; decode.attach)

    # ---- hooks (scheduler thread, O(1) except the row snapshot)
    def note_received(self, rid: str, tokens, req_pool_idx: int, prompt_len: int) -> None:
        n = P.claim_blocks(prompt_len, self.pool.page_size)
        if n <= 0:  # (nothing to claim: the service ends it at its CTX_FREE)
            return
        self._pending.append(_Pending("received", rid, tokens, prompt_len, self.pool.snap(req_pool_idx, n),
                                      self.clock(), req_pool_idx))
        key = (rid, req_pool_idx)
        self._unclaimed[key] = self._unclaimed.get(key, 0) + 1

    def note_retracted(self, rid: str, row: Optional[int] = None) -> bool:
        """A request whose KV landed was released natively (retracted, or aborted unprotected). True when its
        "received" has not drained yet: it is cancelled, so the rank never claims pages SGLang already freed (and
        nothing was claimed, so nothing is reported). False: it was claimed; the caller reports the copy lost."""
        n = self._unclaimed.get((rid, row), 0)
        if self.trace is not None:
            self.trace.note("retract", rid=rid, uid=row, k=n)
        if n <= 0:
            return False
        self._cancelled[(rid, row)] = n
        return True

    def protect_finished(self, req, rid: Optional[str] = None) -> int:
        """Before SGLang releases a finished request: protect its full pages, snapshot their ids. Returns the protected
        token count (0: nothing protected, release natively). ``rid``: the id the rank knows it by."""
        kv = req.kv
        if kv.cache_protected_len != 0:  # tree-owned prefix (radix on): not this keeper's mode
            return 0
        owned = req.owned_kv_len()
        n = owned // self.pool.page_size
        if n <= 0:
            return 0
        full = n * self.pool.page_size
        snap = self.pool.snap(kv.req_pool_idx, n)
        self.pool.free_window(kv, full)  # (SGLang frees [full, owned) of both sides itself)
        kv.protect_prefix(full)
        tokens = (req.origin_input_ids, req.output_ids)
        self._pending.append(_Pending("adopt", rid or req.rid, tokens, full, snap, self.clock(), kv.req_pool_idx))
        self._pending_pages += n
        if self.trace is not None:
            self.trace.note("protect", rid=rid or req.rid, uid=kv.req_pool_idx, k=n)
        return full

    # ---- safe point (scheduler thread, once per step)
    def round(self) -> None:
        batch = self._batch = []
        version = self.write_version() if self._write_kept and self.write_version is not None else None
        if self._write_kept and (self.write_version is None or version != self._write_seen):
            self._write_seen = version  # Read before checking pages: a concurrent settle is noticed next round.
            kept, self._write_kept = self._write_kept, []
            self._write_kept_pages = 0
            for pages, invalidates in kept:
                self._free(pages, exported=invalidates, path="write_kept")
            self.stats.extra["retained_write_pages"] = self._write_kept_pages
            if self.yld is not None and self.yld.draining and not self._write_kept_pages:
                self.yld.drained()
        self._drain_pending()
        if self.rank is not None:
            orders = self.rank.exec_round()
            if orders:
                self._orders.extend(orders)
        if self._orders:
            self.apply()
        self._batch = None
        if batch:  # every page this step gives back, in one transfer to the device
            t0 = self.clock()
            self.pool.free(batch[0] if len(batch) == 1 else np.concatenate(batch))
            dt = (self.clock() - t0) * 1e6
            s = self.stats
            s.free_calls += 1
            s.free_us_sum += dt
            s.free_us_max = max(s.free_us_max, dt)
        if self._note_free is not None:  # the allocator's free pages (less the output reserve): what the rank reports
            self._note_free(self._free_now())
        if self._note_window is not None:
            self._note_window(self.pool.window_free_pages())

    def _free(self, pages: np.ndarray, exported: bool = True, *, check_writes: bool = True, path: str = "drop") -> None:
        if self.lends is not None and self.lends.live:  # (a page other rows still map goes back at its last return)
            pages = self.lends.defer(pages)
            if not len(pages):
                return
        if self.lends is not None and self.lends.nnamed:
            lost = self.lends.unname(pages)
            if len(lost):
                self._lent_lost(lost)
        if check_writes and self.write_sources is not None:
            busy = self.write_sources(pages)
            if busy.any():
                held = pages[busy]
                self._write_kept.append((held, exported and not self._protected))
                self._write_kept_pages += len(held)
                self.stats.extra["retained_write_pages"] = self._write_kept_pages
                pages = pages[~busy]
                if self.trace is not None:  # (a demotion's read keeps them: freed at a later round, "write_kept")
                    self.trace.note("xhold", held, x=path)
                if not len(pages):
                    return
        if self.zeros is not None:
            self.zeros.note(pages, path)
        if self.trace is not None:
            self.trace.note("free", pages, x=path)
        if self._batch is None:
            self.pool.free(pages)
        else:
            self._batch.append(pages)

    def _drain_pending(self) -> None:
        q = self._pending
        while q and q[0].snap.ready():
            p = q.popleft()
            pages = p.snap.pages()
            lag = (self.clock() - p.t0) * 1e3
            self.stats.snaps += 1
            self.stats.snap_lag_sum_ms += lag
            if lag > self.stats.snap_lag_max_ms:
                self.stats.snap_lag_max_ms = lag
            toks = _tokens_array(p.tokens)[: p.prompt_len]
            if p.kind == "received":
                self.stats.received += 1
                key = (p.rid, p.row)
                left = self._unclaimed.pop(key, 1) - 1
                if left > 0:
                    self._unclaimed[key] = left
                cut = self._cancelled.pop(key, 0)
                if cut > 0:  # released natively before this drained: its pages are not this request's any more
                    if cut > 1:
                        self._cancelled[key] = cut - 1
                    self.stats.extra["received_retracted"] = self.stats.extra.get("received_retracted", 0) + 1
                    continue
                if self.trace is not None:  # (the pages SGLang gave the request: none may be held)
                    own = self.owner[pages]
                    self.trace.note("land", pages, own, p.rid, p.row)
                    if (own >= 0).any():
                        self.trace.clash("land", pages[own >= 0], own[own >= 0], self.holds, rid=p.rid, uid=p.row)
                if self.rank is not None:
                    lent = self.lent.get(key) if self.lent else None
                    if lent is not None and self.lends is not None:  # (it registers the lent pages no other claim has)
                        lent[2] = True
                        adopted, others = self.lends.claim(lent)
                        self.rank.exec_received(p.rid, toks, pages, p.prompt_len, p.row, adopted=adopted, lent=others)
                    elif lent is None or lent[2]:
                        self.rank.exec_received(p.rid, toks, pages, p.prompt_len, p.row)
                    else:  # (its claim registers the pages its landing took over: the service relabels them)
                        lent[2] = True
                        self.rank.exec_received(p.rid, toks, pages, p.prompt_len, p.row, adopted=lent[0])
                continue
            self._pending_pages -= len(pages)
            # (pages a landing took over may be a demotion's source: they go back only once its read ended)
            lent = self.lent.pop((p.rid, p.row), None) if self.lent else None
            moving = lent is not None
            last = taken = None
            if moving and lent[2]:  # (the pages its claim registered: those it does not keep are said lost)
                taken = lent[1][lent[0]]
                if self.lends is not None:
                    taken = taken[self.lends.own[taken] == lent[3]]
            if moving and self.lends is not None:  # (lending: the lent pages it did not register stay out of its hold)
                pages, last = self.lends.ret(lent, pages)
            elif moving and not lent[2]:
                self._lent_lost(lent[1][lent[0]])
            kept = self.rank.exec_adopt(p.rid, toks, pages, p.row) if self.rank is not None else None
            if last is not None and len(last):  # (after its GEN_DONE, which this report must not come before)
                self.lends.give_back(last)
            slot = self.rank.adopt_hold(p.rid, p.row) if self.gens is not None else None
            if self.trace is not None:
                self.trace.note("adopt", pages, rid=p.rid, uid=p.row, gen=slot, k=-1 if kept is None else len(kept))
            if kept is None or len(kept) == 0:
                self._end_slot(slot, self.move_all)  # (no hold took it: no read was granted on it)
                self.stats.declined += 1
                if taken is not None:
                    self._taken_lost(taken)
                self._free(pages, exported=False, check_writes=moving, path="declined")
                continue
            kept = np.asarray(kept, dtype=np.int64)
            if len(kept) != len(pages):
                # (a lookup table: np.isin sorts both sides, twice 0.25 ms for a prompt's scattered pages, in this step)
                self._mark[kept] = True
                mine = self._mark[pages]
                self._mark[kept] = False
                back = pages[~mine]
                self.stats.extra["adopt_returned_pages"] = self.stats.extra.get("adopt_returned_pages", 0) + len(back)
                if taken is not None:
                    self._taken_lost(back[np.isin(back, taken)])
                self._free(back, exported=False, check_writes=moving, path="adopt_returned")
                kept = pages[mine]  # token order
            h = self._hold(p.rid, kept, slot)
            h.claim = self.rank.adopted_claim
            if last is not None:
                self.lends.held(h.pages)

    def _end_slot(self, slot, invalidate: bool) -> None:
        """A hold's slot goes back; ``invalidate`` (a drop marked invalidate_export: an open grant reads its pages):
        it moves first, before any of its pages is freed (exportepoch.HoldGens), never the word."""
        if slot is None or self.gens is None:
            return
        if invalidate:
            self.gens.invalidate(slot[0], "drop")
            self.stats.extra["hold_invalidated_drop"] = self.stats.extra.get("hold_invalidated_drop", 0) + 1
        self.gens.put(slot[0])

    def _invalidate(self, h: Hold, n: int, kept: int = 0) -> None:
        """Before a drop marked invalidate_export (any, with move_all) frees ``n`` pages of ``h``: its slot moves, its
        next generation stays. Until a report names the move the slot also keeps the generation the service labelled
        its blocks with (``h.slot[-1]``). With move_all a hold that keeps pages is reported here, so its blocks are
        relabelled; without it a d_yield reclaim reports its own with its lost pages (yieldcache). ``kept``: the
        leading pages the cut leaves (a d_yield reclaim's)."""
        if h.slot is not None and self.gens is not None and not self._protected:
            h.slot = (h.slot[0], self.gens.invalidate(h.slot[0], "drop", kept), h.slot[-1])
            self.stats.extra["hold_invalidated_drop"] = self.stats.extra.get("hold_invalidated_drop", 0) + 1
            if self.move_all and h.n > n:
                self.moved.append([h.slot[0], h.slot[2], h.slot[1]])
                h.slot = h.slot[:2]

    def _hold(self, rid: str, pages: np.ndarray, slot=None) -> Hold:
        hid = self._next
        self._next += 1
        clash = self.owner[pages] >= 0
        if clash.any():  # cannot happen with a correct allocator; keep the first owner, never double-free
            self.stats.extra["hold_clash_pages"] = self.stats.extra.get("hold_clash_pages", 0) + int(clash.sum())
            if self.trace is not None:
                self.trace.clash("hold", pages[clash], self.owner[pages[clash]], self.holds, hid, rid, gen=slot)
            pages = pages[~clash]
        h = Hold(hid, rid, pages, len(pages), slot)
        self.holds[hid] = h
        self.by_rid.setdefault(rid, []).append(hid)
        self.owner[pages] = hid
        if self.trace is not None:
            self.trace.note("hold", pages, hid, rid, gen=slot)
        if self.yld is not None:
            self.yld.on_hold(h)
        self.stats.adopted += 1
        self.stats.holds = len(self.holds)
        self.stats.held_pages += len(pages)
        return h

    def apply(self) -> int:
        """Execute queued drop orders within the step budget; the rest wait for the next step."""
        t0 = self.clock()
        done = freed = 0
        deadline = t0 + self.budget_us * 1e-6
        yld = self.yld
        while self._orders and done < self.max_orders:
            o = self._orders.popleft()
            if yld is not None and o.kind == "yield":  # (d_yield: an offer, a barrier answer, a demotion start or end)
                yld.apply(o)
                done += 1
                if self.clock() >= deadline:
                    break
                continue
            if o.kind == "local":  # (local room: an offer, a barrier answer, a READY)
                self.lr.apply(o)
                done += 1
                continue
            self._protected = not (o.invalidate_export or self.move_all)
            if self.trace is not None:
                self.trace.note("order", rid=o.rid, uid=o.token, k=-1 if o.pages is None else len(o.pages),
                                x=f"{o.kind}/{o.why}/{int(bool(o.invalidate_export))}")
            try:
                if o.kind == "snap":
                    f = self.drop_window(o.pages)
                elif o.pages is not None:
                    f = self.drop(o.pages, o.why, o.token, o.taken)
                elif o.rid == "*":
                    f = self.release_all(o.token)
                else:
                    f = self.drop_rid(o.rid)
            finally:
                self._protected = False
            freed += f
            done += 1
            if self.rank is not None:
                self.rank.drop_done(o.token, f)
            if self.clock() >= deadline:
                break
        dt = (self.clock() - t0) * 1e6
        s = self.stats
        s.orders += done
        s.apply_calls += 1
        s.apply_us_sum += dt
        s.apply_us_max = max(s.apply_us_max, dt)
        s.deferred_orders = len(self._orders)
        if self.moved and self.rank is not None:
            self.rank.holds_moved(self.moved)
            self.moved = []
        return freed

    def _crossed(self, hid: int, n: int, token: Optional[int]) -> bool:
        """Whether drop order ``token``, of ``n`` pages of hold ``hid``, was sent before the service read the claim that
        registered them: it came before the claim's answer (one channel, in order). It drops an earlier listing: the
        one a landing took them over from (ATRIUM_D_LAND_ADOPT), or one this rank reported lost since, its pages free
        and given out again. The claim lists them anew, those its answer does not track aside."""
        g = self.holds[hid].claim
        if token is None or g is None or 0 < g.answered < token:
            return False
        self.stats.extra["drop_crossed_claim_pages"] = self.stats.extra.get("drop_crossed_claim_pages", 0) + n
        return True

    def drop(self, pages, path: str = "drop", token: Optional[int] = None, taken: Optional[np.ndarray] = None) -> int:
        """Free the held pages named, and only those. Pages not held are ignored, and so are those of a hold whose
        claim the order (``token``) crossed. Returns the number of pages returned to the allocator. ``path``: the
        order's, for ATRIUM_D_WORD_ZERO_STATS. ``taken``: ``_taken_lost``'s, of these pages."""
        pages = np.asarray(pages, dtype=np.int64)
        if len(pages) == 0:
            return 0
        own = self.owner[pages]
        held = own >= 0
        if self.yld is not None:  # (a page taken back, perhaps held again: an order sent before its report was read)
            held &= self.yld.tomb[pages] == 0
        if self.lr is not None:  # (local room: the same)
            held &= self.lr.tomb[pages] == 0
        nheld = int(held.sum())
        if self.trace is not None:  # (its owners as they were; k: the pages it frees)
            self.trace.note("drop", pages, own, k=nheld, x=path)
        self.stats.unknown_drop_pages += len(pages) - nheld
        if not nheld:
            return 0
        if nheld == len(pages) and (own == own[0]).all():  # (the usual order: pages of one hold)
            if self._crossed(int(own[0]), nheld, token):
                return 0
            freed = pages
            self._invalidate(self.holds[int(own[0])], nheld)
            self._shrink(self.holds[int(own[0])], nheld)
        else:
            freed, own = pages[held], own[held]
            hids, counts = np.unique(own, return_counts=True)
            crossed = [self._crossed(h, n, token) for h, n in zip(hids.tolist(), counts.tolist())]
            if any(crossed):
                left = ~np.isin(own, hids[crossed])
                freed, own, hids, counts = freed[left], own[left], hids[~np.array(crossed)], counts[~np.array(crossed)]
                if not len(freed):
                    return 0
            for hid, n in zip(hids, counts):
                self._invalidate(self.holds[int(hid)], int(n))
                self._shrink(self.holds[int(hid)], int(n))
        self.owner[freed] = -1
        if self.yld is not None:
            self.yld.on_free(freed, own)
        if taken is not None and len(taken):
            self._taken_lost(freed[np.isin(freed, taken)])
        self._free(freed, path=path)
        self.stats.dropped_pages += len(freed)
        self.stats.held_pages -= len(freed)
        self.stats.holds = len(self.holds)
        return len(freed)

    def lendable(self, pages: np.ndarray, hids: np.ndarray, words: Optional[np.ndarray] = None) -> bool:
        """Whether ``pages`` are still held by ``hids`` (as a landing's plan found them), once each, none tombstoned.
        With ATRIUM_D_LAND_LEND a page other rows map passes too while it is lent under the hold the plan named.
        ``words``: their page words at the plan (read_at_pick): then a page passes while it is held or lent and its
        word is still that one, whichever hold keeps it now (a word moves only where its page's bytes can: a free, a
        landing's claim), so a re-hold that moved no byte (the last return of a lend) fails nothing."""
        own = self.owner[pages]
        if words is None:
            ok = (own == hids) & (hids >= 0)
            if self.lends is not None:
                ok |= self.lends.lent_as(pages, hids, own)
        else:
            ok = own >= 0
            if self.lends is not None:
                ok |= self.lends.lent_as(pages, None, own)
            ok &= (self.pool.page_words.memory[pages] == words) & (words != 0)
        ok = bool(ok.all())
        if ok and self.lr is not None:
            ok = not self.lr.tomb[pages].any()
        if ok and len(pages) > 1:
            self._mark[pages] = True
            ok = int(self._mark[pages].sum()) == len(pages)
            self._mark[pages] = False
        return ok

    def lend(self, pages: np.ndarray, key: tuple, positions: np.ndarray, row_pages: np.ndarray) -> int:
        """A landing of request ``key`` (rid, row) takes held ``pages`` over into its row at ``positions``: they leave
        their holds as a drop's do, but nothing is freed and no slot moves (their bytes stay as they are, under the
        labels that name them; the request's claim keeps their page words). ``row_pages``: the row's pages [0, k)
        after the swap. With ATRIUM_D_LAND_LEND the pages other rows map already stay where they are, lent once more;
        returns how many."""
        own = self.owner[pages]
        if self.trace is not None:
            self.trace.note("lend", pages, own, key[0], key[1])
        entry, n0 = [positions, row_pages, False], len(pages)
        if self.lends is not None:
            lid, fresh = self.lends.take(pages, own)
            entry.append(lid)
            pages, own = pages[fresh], own[fresh]
        for hid, n in zip(*np.unique(own, return_counts=True)):
            self._shrink(self.holds[int(hid)], int(n))
        self.owner[pages] = -1
        self.lent[key] = entry
        s = self.stats
        s.held_pages -= len(pages)
        s.holds = len(self.holds)
        s.extra["lent_pages"] = s.extra.get("lent_pages", 0) + len(pages)
        return n0 - len(pages)

    def lent_release(self, kv, key: tuple) -> None:
        """Before SGLang frees a request whose landing took held pages over, unless this keeper holds them now
        (protect_finished): [0, k) of its row is this keeper's to free (SGLang frees past it), so a demotion that
        started reading one keeps it until its read ended (``_free``). Never claimed: the pages taken over are also
        tombstoned and reported lost, as the directory still lists them under the holds they left."""
        lent = self.lent.pop(key)
        kv.protect_prefix(len(lent[1]) * self.pool.page_size)
        if self.lends is not None:  # (lending: the lent pages it did not register stay; those it mapped last go back)
            pages, last = self.lends.ret(lent, lent[1])
            self._free(pages, path="lent")
            if len(last):
                self.lends.give_back(last)
            return
        if not lent[2]:
            self._lent_lost(lent[1][lent[0]])
        self._free(lent[1], path="lent")

    def _taken_lost(self, pages: np.ndarray) -> None:
        """Before the free of ``pages``, that a landing took over and its claim's answer does not track (the service
        ended the request before it read the claim): no claim lists them anew, so the directory still lists them under
        the holds they left, as an unclaimed take-over's. Those other rows still map are reported at their last return
        (``Lends.give_back``)."""
        if self.lends is not None:
            pages = pages[self.lends.refs[pages] == 0]
            self.lends.unname(pages)
        if len(pages):
            self._lent_lost(pages)

    def _lent_lost(self, lost: np.ndarray) -> None:
        """Before the free of pages a landing took over that no claim registered: tombstoned, as a local take's (a
        later drop or demotion of them is skipped or fails), and reported lost by the pool thread. The report names no
        request: other rows may have shared the pages, and it is no landing's end."""
        if self.lr is not None:
            self.lr.tomb[lost] += 1
        if self.rank is not None:
            self.rank._inq.append(("lent_lost", lost))
        self.stats.extra["lent_lost_pages"] = self.stats.extra.get("lent_lost_pages", 0) + len(lost)

    def drop_window(self, pages) -> int:
        """A drop of window page ids. This keeper holds full-attention pages only (a finished request's window rows go
        back at its release), so none is held here; the ids never reach the full-attention owner table."""
        self.stats.extra["window_drop_pages"] = self.stats.extra.get("window_drop_pages", 0) + len(pages)
        return 0

    def _shrink(self, h: Hold, n: int) -> None:
        if self.trace is not None:
            self.trace.note("shrink", hid=h.hid, rid=h.rid, gen=h.slot, k=n)
        h.n -= n
        if h.n == 0:
            self._forget(h)

    def _forget(self, h: Hold) -> None:
        if self.trace is not None:
            self.trace.note("forget", hid=h.hid, rid=h.rid, gen=h.slot)
        self._end_slot(h.slot, False)  # (moved already when its drop needed it: _invalidate)
        del self.holds[h.hid]
        hids = self.by_rid.get(h.rid)
        if hids is not None:
            hids.remove(h.hid)
            if not hids:
                del self.by_rid[h.rid]

    def drop_rid(self, rid: str) -> int:
        """Free every page still held for request ``rid``."""
        hids = self.by_rid.pop(rid, None)
        if not hids:
            return 0
        out = []
        for hid in hids:
            h = self.holds.pop(hid)
            self._end_slot(h.slot, not self._protected)
            out.append(h.pages if h.n == len(h.pages) else h.pages[self.owner[h.pages] == hid])
        freed = out[0] if len(out) == 1 else np.concatenate(out)
        if self.trace is not None:
            self.trace.note("drop_rid", freed, self.owner[freed], rid)
        self.owner[freed] = -1
        if self.yld is not None:
            self.yld.on_free(freed, None, hids)
        self._free(freed, path="drop_rid")
        self.stats.dropped_pages += len(freed)
        self.stats.held_pages -= len(freed)
        self.stats.holds = len(self.holds)
        return len(freed)

    def release_all(self, token: Optional[int] = None) -> int:
        """Return every held page to the allocator. A wildcard drop order (``token``) ends one session with the
        service: it frees what was held when it was sent, so a hold whose claim is a later one stays. The next session
        may have started, and its requests ended, before this thread gets to the order."""
        later = [h for h in self.holds.values() if token is not None and h.claim is not None and h.claim.since >= token]
        if self.yld is not None:
            self.yld.reset(later)
        if self.lr is not None:
            self.lr.units.clear()
        if len(later) == len(self.holds):
            return 0
        stay = {h.hid for h in later}
        freed = np.flatnonzero((self.owner >= 0) & ~np.isin(self.owner, list(stay)))
        if self.trace is not None:
            self.trace.note("release_all", freed, self.owner[freed])
        for hid in [hid for hid in self.holds if hid not in stay]:
            self._end_slot(self.holds.pop(hid).slot, not self._protected)
        self.by_rid.clear()
        for h in later:
            self.by_rid.setdefault(h.rid, []).append(h.hid)
        self.owner[freed] = -1
        self._free(freed, path="release_all")
        self.stats.released_all += len(freed)
        self.stats.held_pages -= len(freed)
        self.stats.holds = len(self.holds)
        return len(freed)

    # ---- views
    def held_pages(self) -> int:
        return self.stats.held_pages

    def pending(self) -> int:
        return len(self._pending)

    def outside_tokens(self) -> int:
        """Token slots allocated but owned by no request and no tree: the holds and the pages between a release and
        their adopt. SGLang's pool conservation check counts them through ``session_held_tokens`` (decode hook)."""
        n = self.stats.held_pages + self._pending_pages + self._write_kept_pages
        if self.lends is not None:  # (a lent page is counted by each row that maps it: once here)
            n -= self.lends.dup
        return n * self.pool.page_size

    def free_pages(self) -> int:
        return self.pool.free_pages()

    def check(self, free_ids: Optional[np.ndarray] = None) -> None:
        n = 0
        for hid, h in self.holds.items():
            assert int((self.owner[h.pages] == hid).sum()) == h.n > 0, f"hold {hid}: owner map disagrees"
            n += h.n
        assert n == int((self.owner >= 0).sum()) == self.stats.held_pages, "held page count mismatch"
        if self.yld is not None:
            self.yld.check()
        if free_ids is not None and len(free_ids):
            assert not (self.owner[np.asarray(free_ids, dtype=np.int64)] >= 0).any(), "a held page is in the free list"
        if self.lends is not None:
            self.lends.check(free_ids)
