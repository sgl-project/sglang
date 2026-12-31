# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Local room (``ATRIUM_D_LOCAL_ROOM``, with the service's ``gen_flip_ready``): a decode rank drops the secondary
copies the directory offers it on its own, the moment the requests it is about to admit lack pages, and SGLang's
preallocation takes the pages in the same scheduler step. No message waits: the service learns of the drop after it.

The service offers the rank's secondary copies (ORDERS "offer", as changes): each has its main copy elsewhere (with
copies at "gen", a demotion leaves the rank's copy as a secondary one), so a drop loses no hit. The pool thread queues
each offer into the keeper's orders, so it is installed at the keeper's safe point in order with the drop orders. A
unit keeps, per page, the hold that held the page when it was installed; a drop takes a page only while that hold
still holds it and no tombstone marks it, so a stale unit frees nothing it should not (a page an order dropped and a
later request's hold took again has another hold).

``take`` runs on the scheduler thread in SGLang's fit check of a request it is about to admit (decode.around_fits),
and at the paced deficit check. It takes the offer's units in order, each from its last page down (a unit's process
may drop only the last pages of a unit: the directory cuts it there), up to the pages asked, and the pages go back in
one allocator call. Each page leaves its hold once, by the owner map, not by the offer's names: a unit's pages leave the
map before the next unit is read, and a page a unit names twice is one page. The directory lists a slot in one copy, so
no two units name one page; a take that met such names anyway (a slot given to two requests) frees the page once and
counts it once against its hold. No hold's slot moves: an offered copy is a secondary one that no read picks and no
lease holds, so a read under a touched hold's label reads only pages the hold keeps and passes its check; a hold left
with no page gives its slot back, and the next claim moves it on before reuse (exportepoch.HoldGens.take). The pages
stay tombstoned until the service read the report: the pool thread sends GEN_DONE without "req" ("lost": the pages) and
a CLOCK ping, and the answer untombs them. A drop order the service sent before it read the report skips tombstoned
pages, and a demotion of the rank's pages that started with a source page tombstoned reports failed (``torn``: its
source pages are registered before the check, so a later drop keeps them until its read ends).

Threads: ``units``, ``tomb`` writes and the counters belong to the scheduler thread; ``bar`` (the reports waiting for
their answer) and ``void`` (demotions that report failed) to the pool thread, which only reads ``tomb``."""
import collections
from typing import Dict, Tuple

import numpy as np

__all__ = ["LocalItem", "LocalRoom"]


class LocalItem:
    """An item of the keeper's order queue for the local room: "offer" (drop, ids, lens, slots), "tomb" (pages the
    service has read the report of) or "reset" (a READY: the rank holds no offer)."""
    kind = "local"
    pages = None

    def __init__(self, op: str, arg):
        self.op, self.arg = op, arg


class LocalRoom:
    def __init__(self, rank):
        self.rank = rank
        self.k = None
        self.tomb = np.zeros(0, np.int32)  # (per keeper page, from `bind`, before the hello: no demotion before it)
        self.units: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}  # uid -> (pages in block order, their holds)
        self.bar: collections.deque = collections.deque()  # (pool thread) (barrier ping's c0, pages)
        self.void: set = set()  # (pool thread) tokens of demotions that started with a source page tombstoned
        self.c = collections.Counter()

    def bind(self, keeper) -> None:
        self.k = keeper
        self.tomb = np.zeros(len(keeper.owner), np.int32)
        keeper.lr = self

    # ---- keeper's safe point (scheduler thread)
    def apply(self, it: LocalItem) -> None:
        tr = self.k.trace
        if it.op == "offer":
            drop, ids, lens, slots = it.arg
            for uid in drop:
                if self.units.pop(int(uid), None) is not None and tr is not None:
                    tr.note("unoffer", uid=int(uid))
            owner, at = self.k.owner, 0
            for uid, n in zip(ids, lens.tolist()):
                pages = slots[at:at + n]
                at += n
                self.units[int(uid)] = (pages, owner[pages].copy())
                if tr is not None:
                    tr.note("offer", pages, self.units[int(uid)][1], uid=int(uid))
            self.c["local_offers"] += 1
        elif it.op == "tomb":
            self.tomb[it.arg] -= 1
            self.c["local_tomb_cleared"] += len(it.arg)
            if tr is not None:
                tr.note("untomb", it.arg)
        else:  # "reset"
            if tr is not None:
                tr.note("reset", k=len(self.units))
            self.units.clear()

    # ---- inside SGLang's fit check of a request it is about to admit (scheduler thread)
    def take(self, n: int) -> int:
        """Free up to ``n`` offered pages now; returns how many went back to the allocator."""
        k, owner, got, out = self.k, self.k.owner, 0, []
        for uid in list(self.units):
            if got >= n:
                break
            pages, hids = self.units[uid]
            ok = (owner[pages] == hids) & (hids >= 0) & (self.tomb[pages] == 0)
            if k.lends is not None and k.lends.heldlent:  # (ATRIUM_D_LAND_LEND: a held page rows still map stays)
                ok &= k.lends.refs[pages] == 0
            idx = np.flatnonzero(ok)[::-1][:n - got]  # (its last pages first)
            if len(idx) == np.count_nonzero(ok):
                del self.units[uid]
            if not len(idx):
                continue
            pg = np.unique(pages[idx])  # (a page the unit names twice is one page)
            own = owner[pg]
            if k.trace is not None:
                k.trace.note("take", pg, own, uid=uid, k=len(idx))
            owner[pg] = -1  # (taken: a later unit that names a page of these finds it gone)
            out.append(pg)
            got += len(pg)
            for hid, cnt in zip(*np.unique(own, return_counts=True)):
                k._shrink(k.holds[int(hid)], int(cnt))
        if not out:
            self.c["local_short"] += 1
            return 0
        pg = out[0] if len(out) == 1 else np.concatenate(out)
        self.tomb[pg] += 1  # (before the free: a demotion that registers its sources later sees it, `torn`)
        if k.trace is not None:
            k.trace.note("tomb", pg)
        kept = k._write_kept_pages
        k._free(pg, path="local")  # (a page an own demotion still reads goes back once that read ends)
        kept = k._write_kept_pages - kept
        k.stats.dropped_pages += len(pg)
        k.stats.held_pages -= len(pg)
        k.stats.holds = len(k.holds)
        self.c["local_takes"] += 1
        self.c["local_pages"] += len(pg)
        self.rank._inq.append(("local_lost", pg))
        return len(pg) - kept

    # ---- pool thread
    def torn(self, src) -> bool:
        return bool((self.tomb[np.asarray(src, np.int64)] != 0).any())

    def view(self) -> dict:
        return dict(self.c, local_units=len(self.units))
