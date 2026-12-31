"""Value inside evict_hint's ordinary class (PolicyConfig.evict_value, with evict_hint): the chains LRU would order by
last use alone go by the return density the directory measures for their length band at their idle age, lowest first.

Every request's end opens an idle episode on the run it ended on (its band: log2 of the chain's end in blocks); the
session's next lookup that finds that chain's last key in its prompt closes it at its idle age, and so does its next
publication when the chain's tail was dropped (the first dropped key is kept, as evict_hint's ghosts). An episode
still open RESOLVE_S after it opened counts as no return. Per band and age bin: the returns, and the seconds episodes
spent idle there, counted as they accrue: a closed episode's up to its close, and at each rebuild an open one's up to
now (an episode that has not come back yet is idle time, not missing: counting it only once it resolves would read
every recent return against none of the recent idle time, and the oldest traffic's no returns against all of it).
From each age bin the best density ahead, max over later bins of returns / idle seconds (the hit a byte kept from that
age can still earn, per second it is kept). A band with fewer than MIN_RESOLVED episodes (closed and open) reads the
table of all bands; with fewer than MIN_RESOLVED in all, nothing is read and the order is LRU's.

The table is rebuilt in the tick, every REFRESH resolutions (counts halved every HALF_LIFE), never in a lookup. A
unit's key reads one table cell (its band's row, its age's bin): the density's level (LEVELS per factor of two), so
that a rebuild moves few cells and the tier's rank index re-ranks only their entries (tierrank.RankIndex.retable).
Candidates: besides the oldest of each list, with a table the oldest few runs of each band in the order their
requests ended (a short chain is young when it is worth least, and no scan of the oldest reaches it)."""
from __future__ import annotations

import bisect
import collections
import itertools

import numpy as np

#: idle age (s) after which an open episode counts as no return; returns later than this count as none
RESOLVE_S = 1000.0
#: resolved episodes a band's own row needs (else the row of all bands; with fewer than this in all: no table)
MIN_RESOLVED = 200
#: resolutions between two rebuilds of the table (in the tick)
REFRESH = 256
#: resolutions after which every count is halved (the table follows a workload that changes)
HALF_LIFE = 16384
#: age bin edges (s): 0, then 10 per decade from 1 s to RESOLVE_S
EDGES = (0.0,) + tuple(10 ** (k / 10) for k in range(0, 31))
#: runs of each band read per scan for candidates (stale entries among them leave the band's list), and taken
BAND_SCAN, BAND_TAKE = 16, 4
#: first dropped keys remembered with their open episode (as evict_hint's GHOSTS)
GHOSTS = 1 << 16
#: a density is read as its level, LEVELS per factor of two (a rebuild moves few cells' levels: the tier's rank
#: index re-ranks only the entries in cells that moved); no return ahead reads ZERO
LEVELS, ZERO = 2, -1e3


def band(end):
    """A chain's length band: log2 of its end in blocks."""
    return max(int(end), 1).bit_length() - 1


class Episode:
    __slots__ = ("band", "t", "end", "last", "open")

    def __init__(self, b, t, end, last):
        self.band, self.t, self.end, self.last, self.open = b, t, end, last, True


class BandDensity:
    """The per-band returns and idle seconds by idle age and the table of best density ahead built from them."""

    def __init__(self):
        self.nbins = len(EDGES) - 1
        self.ret = {}  # band -> returns by age bin
        self.idle = {}  # band -> idle seconds by age bin of the episodes resolved
        self.none = collections.defaultdict(float)  # band -> episodes resolved without a return
        self.opened = collections.OrderedDict()  # open episodes in the order they opened (their idle time: rebuild)
        self.rows = {}  # band -> level of the best density ahead by age bin; None: the row of all bands
        self.all = None
        self.prev = ({}, None)  # (rows, all) before the last rebuild (changed)
        self.ready = False  # (a row to read: rebuild)
        self.unreturned = 0  # episodes resolved as no return
        self._since_refresh = self._since_half = 0
        self.lo, self.hi = np.asarray(EDGES[:-1]), np.asarray(EDGES[1:])

    def open(self, b, t, end, last):
        ep = Episode(b, t, end, last)
        self.opened[ep] = None
        return ep

    def close(self, ep, age):
        """`ep` came back at idle age `age`."""
        if not ep.open:
            return False
        ep.open = False
        self.opened.pop(ep, None)
        self._resolved(ep.band, age, age < RESOLVE_S)
        return True

    def forget(self, ep):
        """`ep` is replaced before it resolved: counted neither way."""
        ep.open = False
        self.opened.pop(ep, None)

    def resolve(self, now):
        """Episodes open RESOLVE_S or longer: no return. Returns how many resolved."""
        n, opened = 0, self.opened
        while opened:
            ep = next(iter(opened))
            if now - ep.t < RESOLVE_S:
                break
            del opened[ep]
            ep.open = False
            self._resolved(ep.band, now - ep.t, False)
            n += 1
        return n

    def _resolved(self, b, age, returned):
        x = self.idle.get(b)
        if x is None:
            x = self.idle[b] = np.zeros(self.nbins)
            self.ret[b] = np.zeros(self.nbins)
        x += self._idle_row(min(age, RESOLVE_S))
        if returned:
            self.ret[b][self.bin(age)] += 1.0
        else:
            self.none[b] += 1.0
            self.unreturned += 1
        self._since_refresh += 1
        self._since_half += 1

    def _idle_row(self, age):
        return np.clip(np.minimum(self.hi, age) - self.lo, 0.0, None)

    def due(self):
        return self._since_refresh >= REFRESH

    def rebuild(self, now=None):
        """The table from what resolved and, at `now`, the idle time of the episodes still open."""
        self._since_refresh = 0
        self.prev = (self.rows, self.all)
        if self._since_half >= HALF_LIFE:
            self._since_half = 0
            for d in (self.ret, self.idle):
                for v in d.values():
                    v *= 0.5
            for b in self.none:
                self.none[b] *= 0.5
        ret = {b: v.copy() for b, v in self.ret.items()}
        idle = {b: v.copy() for b, v in self.idle.items()}
        n = {b: float(ret[b].sum()) + self.none.get(b, 0.0) for b in ret}
        if now is not None:
            k = len(self.opened)
            if k:
                bs = np.fromiter((ep.band for ep in self.opened), np.int64, k)
                age = np.minimum(now - np.fromiter((ep.t for ep in self.opened), np.float64, k), RESOLVE_S)
                rows = np.clip(np.minimum(self.hi[None, :], age[:, None]) - self.lo[None, :], 0.0, None)
                for b in np.unique(bs).tolist():
                    m = bs == b
                    if b not in idle:
                        idle[b], ret[b], n[b] = np.zeros(self.nbins), np.zeros(self.nbins), 0.0
                    idle[b] += rows[m].sum(axis=0)
                    n[b] += float(m.sum())
        tot_r, tot_x, tot_n = np.zeros(self.nbins), np.zeros(self.nbins), 0.0
        rows = {}
        for b in idle:
            tot_r += ret[b]
            tot_x += idle[b]
            tot_n += n[b]
            rows[b] = self._ahead(ret[b], idle[b]) if n[b] >= MIN_RESOLVED else None
        self.all = self._ahead(tot_r, tot_x) if tot_n >= MIN_RESOLVED else None
        self.rows = rows
        self.ready = self.all is not None or any(r is not None for r in rows.values())

    def _ahead(self, r, x):
        """Best density ahead by age bin: max over j >= k of returns in bins k..j over idle seconds in them."""
        cr, cx = np.concatenate(([0.0], np.cumsum(r))), np.concatenate(([0.0], np.cumsum(x)))
        k = np.arange(self.nbins)
        num = cr[1:][None, :] - cr[:-1][:, None]  # [k, j]: returns in bins k..j
        den = cx[1:][None, :] - cx[:-1][:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            d = np.where((k[None, :] >= k[:, None]) & (den > 0), num / den, -np.inf)
            d = d.max(axis=1)
            return np.where(d > 0, np.floor(np.log2(np.where(d > 0, d, 1.0)) * LEVELS), ZERO)

    def bin(self, age):
        return min(max(bisect.bisect_right(EDGES, age) - 1, 0), self.nbins - 1)

    def density(self, b, age):
        """The level of band b's best density ahead at idle age `age` (None: no table yet)."""
        return self._cell(self.rows, self.all, b, self.bin(age))

    def changed(self, b, k):
        """Whether the last rebuild moved band b's level at age bin k."""
        return self._cell(self.rows, self.all, b, k) != self._cell(*self.prev, b, k)

    @staticmethod
    def _cell(rows, all_, b, k):
        row = rows.get(b)
        row = all_ if row is None else row
        return None if row is None else float(row[k])


class EvictValue:
    """A mixin of ``Directory``, the base of EvictHint: evict_value (needs evict_hint; EvictHint's hooks call it). Off:
    ``_ev`` is None and nothing of it runs."""

    def _init_value(self):
        self._ev = None
        if not self.pc.evict_value or not self._hint:  # (it orders evict_hint's ordinary class: idle without it)
            return
        self._ev = BandDensity()
        self._ev_bands = collections.defaultdict(collections.OrderedDict)  # band -> run -> its episode, as they opened
        self._ev_ghosts = collections.OrderedDict()  # first dropped key -> the open episode of its run

    def _ev_opened(self, run, end):
        """A request ended on `run` at block `end`: an idle episode opens there (the one it replaces, which no lookup
        saw come back, is counted neither way)."""
        old = run.ev
        if old is not None:
            self._ev.forget(old)
            self._ev_bands[old.band].pop(run, None)
        b = band(end)
        run.ev = self._ev.open(b, self.now, end, run.keys[end - 1 - run.pos0])
        self._ev_bands[b][run] = run.ev

    def _ev_seen(self, run, keys):
        """An observed lookup matched into `run`: the episode open there comes back if the prompt holds the chain's
        last key where it was (the session's next turn, also when the chain's tail was dropped since)."""
        ep = run.ev
        if ep is not None and ep.open and ep.end <= len(keys) and keys[ep.end - 1] == ep.last:
            self._ev_close(ep, self.now - ep.t)

    def _ev_back(self, key):
        """A publication whose first key a drop took: the session came back to a chain dropped whole."""
        ep = self._ev_ghosts.pop(key, None)
        if ep is not None:
            self._ev_close(ep, self.now - ep.t)

    def _ev_close(self, ep, age):
        if self._ev.close(ep, age):
            self.counters["value_returns"] += 1

    def _ev_dropped(self, run, gone):
        """`gone` dropped from the end of `run`: a run dropped whole leaves its open episode to its first key."""
        ep = run.ev
        if not gone or run.keys or ep is None:
            return
        self._ev_bands[ep.band].pop(run, None)
        run.ev = None
        if ep.open:
            self._ev_ghosts[gone[0]] = ep
            if len(self._ev_ghosts) > GHOSTS:
                self._ev_ghosts.popitem(last=False)

    def _learn_tick(self, now):
        """The tick's learning: the reuse predictor's census when due; evict_value's episodes open RESOLVE_S resolve,
        and its table is rebuilt every REFRESH resolutions."""
        if self.pr is not None and now >= self.pr.next_census:
            self.pr.census(now, list(self.lru_runs))
        if self._es is not None:
            self._es_tick(now)
        ev = self._ev
        if ev is not None:
            self.counters["value_unreturned"] += ev.resolve(now)
            if ev.due():
                ev.rebuild(now)
                self.counters["value_rebuilds"] += 1
                self._ev_rebuilt()

    def _ev_rebuilt(self):
        """The table was rebuilt (TierChain: the rank index re-ranks the entries in cells whose level moved)."""

    def _ev_density(self, u):
        """evict_value's key inside evict_hint's ordinary class: the level of the unit's best density ahead (0 without
        a table)."""
        run = u.run if u.run is not None else u.snap.run
        d = self._ev.density(band(run.end), u.age)
        return 0.0 if d is None else d

    def _ev_cands(self, tail, now, relevant, pr, src):
        """The oldest BAND_TAKE eligible runs of each band at rest, in the order their requests ended (with a table
        only). Entries a later use made stale leave their band's list here (not in a dry run)."""
        if not self._ev.ready:
            return []
        out, lru, dry = [], self.lru_runs, self._view.dry
        for lst in self._ev_bands.values():
            live, stale = [], []
            for run, ep in itertools.islice(lst.items(), BAND_SCAN):
                (live if run in lru and run.last_use == ep.t else stale).append(run)
            if not dry:
                for run in stale:
                    del lst[run]
            out += self._cands(iter(live), tail, now, relevant, BAND_TAKE, pr, src, None, ("ev", relevant))
        return out
