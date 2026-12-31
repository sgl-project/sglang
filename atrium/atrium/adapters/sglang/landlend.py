# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ATRIUM_D_LAND_LEND: pages of a decode rank's own pool that several landings map at once (the keeper's, scheduler
thread only).

With ATRIUM_D_LAND_ADOPT a landing whose plan names pages the keeper holds takes them over into its row; a second
landing of the same pages copied them (``land_copy_adopting``). With this switch it maps them too: one physical copy,
and per page the number of rows that map it (``refs``). A hit prefix is whole pages below its request's prompt end and
decode writes only past it, so no row writes a lent page; of a plan's piece only what follows its last page held or
lent is copied (genland ``land_tail_copies``).

Per page, each updated by one array operation over the pages an event names (one thread: no lock, no wait):

- ``src``: the hold it left at its first take-over, which a later plan names it by while no hold holds it;
- ``own``: the lend whose claim registered it (its CLAIM's ``adopted``: the service gives the copy that names it the
  claim's label), 0 once that claim's request ended. The first claim among its borrowers registers it unless a hold
  holds it; every other claim leaves it out (GenRequest.lent): its page word, live map, drops and lost report stay the
  registering claim's, then its hold's;
- ``inhold``: a hold holds it while rows map it (its registering request finished first and its hold kept it);
- ``deferred``: a free of it came while rows map it (a drop of its hold, its registering request's retract or unkept
  pages): it goes back at its last return;
- ``named``: a CLAIM that left it out named it all the same (it carries its row's every page). When the drop of the
  registering claim's listing crossed that CLAIM, the directory lists the page again under it, so the free of a named
  page is reported lost (``Keeper._free``), after the CLAIM in the same channel.

At its last return a page is where a single take-over would leave it: in the hold that keeps it, freed by its
registering request's own end, or (``deferred``, or never registered) tombstoned, reported lost and freed, as an
unclaimed take-over's (the directory may still list it: a claim that raced its drop). Neither the keeper's frees nor
its local room give a lent page back (``Keeper._free``, ``LocalRoom.take``)."""
from typing import Optional

import numpy as np

__all__ = ["Lends"]


class Lends:
    def __init__(self, keeper):
        n = len(keeper.owner)
        self.k = keeper
        self.refs = np.zeros(n, np.int32)
        self.src = np.full(n, -1, np.int64)
        self.own = np.zeros(n, np.int64)
        self.inhold = np.zeros(n, bool)
        self.deferred = np.zeros(n, bool)
        self.named = np.zeros(n, bool)
        self.nnamed = 0  # pages named
        self.ids = 0  # lends made (a lend: one landing's row mapping lent pages, until its release)
        self.rows = 0  # lends live
        self.mapped = 0  # the sum of refs
        self.live = 0  # pages with refs > 0
        self.heldlent = 0  # of those, held
        keeper.lends = self

    @property
    def dup(self) -> int:
        """Pages counted twice among the rows, the holds and the pending adopts: each row past the first that maps a
        lent page, and a lent page a hold holds too (``Keeper.outside_tokens``)."""
        return self.mapped + self.heldlent - self.live

    def hids(self, sl: np.ndarray, hids: np.ndarray) -> np.ndarray:
        """(pool thread, at a plan: read racily, checked again at the take-over) ``hids`` (the keeper's owners of
        ``sl``) with each page no hold holds but rows map named by the hold it left."""
        out = (hids < 0) & (self.refs[sl] > 0)
        if out.any():
            hids[out] = self.src[sl[out]]
        return hids

    def lent_as(self, pages: np.ndarray, hids: Optional[np.ndarray], own: np.ndarray) -> np.ndarray:
        """Per page: no hold holds it (``own``, the keeper's owners), rows map it, and it left hold ``hids`` (None:
        any; a free asked since fails it)."""
        out = (own < 0) & (self.refs[pages] > 0) & ~self.deferred[pages]
        return out if hids is None else out & (self.src[pages] == hids)

    def take(self, pages: np.ndarray, own: np.ndarray) -> tuple:
        """A landing's row maps ``pages`` (checked: held by ``own``, or lent). Returns its lend id and the mask of the
        pages no row mapped (they leave their holds, as a single take-over's)."""
        r = self.refs[pages]
        fresh = r == 0
        self.src[pages[fresh]] = own[fresh]
        self.refs[pages] = r + 1
        self.ids += 1
        self.rows += 1
        self.mapped += len(pages)
        self.live += int(fresh.sum())
        self._stats(int(r.max()) + 1 if len(r) else 0)
        return self.ids, fresh

    def claim(self, lent: list) -> tuple:
        """A borrower's claim (``lent``: its keeper.lent entry) registers its lent pages no claim and no hold has.
        Returns their positions and the positions it leaves out, each None when there is none."""
        pos = lent[0]
        pg = lent[1][pos]
        mine = (self.own[pg] == 0) & ~self.inhold[pg]
        self.own[pg[mine]] = lent[3]
        self.deferred[pg[mine]] = False  # (freed while lent, so no longer listed: this claim lists it again)
        if mine.all():
            return pos, None
        theirs = pg[~mine]
        self.nnamed += len(theirs) - np.count_nonzero(self.named[theirs])
        self.named[theirs] = True
        return (pos[mine] if mine.any() else None), pos[~mine]

    def ret(self, lent: list, pages: np.ndarray) -> tuple:
        """A lend ends (its request's finish, at the adopt, or its release; ``lent`` popped): its refcounts drop.
        Returns ``pages`` (its row's) less the lent pages it did not register, which neither its hold nor its frees
        take, and those of them it was the last to map that no hold keeps (``give_back``, after its own end's
        messages). The pages it registered go as a single take-over's: its hold keeps them, or its frees defer them
        while other rows map them."""
        pg = lent[1][lent[0]]
        r = self.refs[pg] - 1
        self.refs[pg] = r
        self.rows -= 1
        self.mapped -= len(pg)
        last = r == 0
        self.live -= int(last.sum())
        mine = self.own[pg] == lent[3]
        self.own[pg[mine]] = 0
        other = pg[~mine]
        done = other[last[~mine]]
        held = self.inhold[done]
        if held.any():  # (a hold keeps them: no longer lent)
            self.inhold[done[held]] = False
            self.heldlent -= int(held.sum())
        back = done[~held]
        self.deferred[back] = False
        if len(other):
            m = self.k._mark
            m[other] = True
            pages = pages[~m[pages]]
            m[other] = False
        self._stats(0)
        return pages, back

    def held(self, pages: np.ndarray) -> None:
        """A lend's request finished and its hold holds ``pages``: those other rows still map are held while lent."""
        r = self.refs[pages] > 0
        n = int(r.sum())
        if n:
            self.inhold[pages[r]] = True
            self.heldlent += n

    def defer(self, pages: np.ndarray) -> np.ndarray:
        """(``Keeper._free``) Of ``pages``, those rows still map wait for their last return. Returns the others."""
        r = self.refs[pages] > 0
        if not r.any():
            return pages
        d = pages[r]
        held = self.inhold[d]
        self.heldlent -= int(held.sum())
        self.inhold[d] = False
        self.deferred[d] = True
        x = self.k.stats.extra
        x["lend_deferred_pages"] = x.get("lend_deferred_pages", 0) + len(d)
        return pages[~r]

    def unname(self, pages: np.ndarray) -> np.ndarray:
        """Of ``pages``, which are freed, those ``named``."""
        lost = pages[self.named[pages]]
        self.named[lost] = False
        self.nnamed -= len(lost)
        return lost

    def give_back(self, pages: np.ndarray) -> None:
        """Lent pages no row maps and no hold keeps, that the directory may still list: as an unclaimed take-over's
        (Keeper._lent_lost), tombstoned and reported lost, then freed."""
        self.unname(pages)
        self.k._lent_lost(pages)
        self.k._free(pages, path="lent")

    def _stats(self, top: int) -> None:
        x = self.k.stats.extra
        x["lend_pages_live"], x["lent_ranges_live"] = self.live, self.rows
        if top > x.get("lend_refcount_max", 0):
            x["lend_refcount_max"] = top

    def check(self, free_ids=None) -> None:
        k, r = self.k, self.refs
        assert (r >= 0).all() and int(r.sum()) == self.mapped and int((r > 0).sum()) == self.live, "lend refcounts"
        assert sum(len(x[0]) for x in k.lent.values()) == self.mapped and len(k.lent) == self.rows, "lends"
        held = k.owner >= 0
        assert (self.inhold == (held & (r > 0))).all() and int(self.inhold.sum()) == self.heldlent, "held while lent"
        assert not (self.deferred & ((r == 0) | held)).any(), "a deferred page that is held or no longer lent"
        if free_ids is not None and len(free_ids):
            assert not (r[np.asarray(free_ids, dtype=np.int64)] > 0).any(), "a lent page is in the free list"
