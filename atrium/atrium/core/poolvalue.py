"""The host pool's main units in the directory's own drop order (PolicyConfig.host_pool_order "value"; hostpool.py,
poolorder.py), exactly, over every host a drop reaches.

Under kind lru a run's tail unit goes in Directory._order_key's order: evict_hint's class (a one-request chain past X,
or anything dead, first; a held-back chain last), evict_value's density level inside the ordinary class, then its last
use. That key reads the run and the time only. The pool's heaps of main units (poolorder.py: per pool host and FA arena
pool, a run at its live host) are keyed by the run's rank, (that key, its position in the runs' LRU list), instead of
the position alone, and a drop takes the first run in rank order whose tail at the drop's hosts frees bytes where room
is needed: the lowest-ranked unit wherever it lives, not the best of the first few of each list. The classes before
main units are flip_first's (a backup's main copy lives elsewhere: dropping it loses no hit). Snapshot units keep their
lists' first K as candidates (PoolOrder._pool_main), and a host over its own capacity (hostpool.py rule 2) its scan.

A rank changes only
1. with an event that marks the run: a touch or a new run (the runs' LRU list hook), a change of its main copies, its
   end or its branches (PoolOrder._pool_run), a lookup's capped gap (EvictHint._hint_seen: long_idle). A request's end
   and a match change a run's one-request state in the same call as their touch of it;
2. with time: the first instant one of evict_hint's comparisons of its age turns (tierrank.class_change), or its age
   reaches the next bin of evict_value's table where its band's level differs; each run's next such time is in a lazy
   heap (``_pv_due``);
3. with a rebuild of evict_value's table: a run is filed under its (band, age bin) cell, and a rebuild marks the runs
   of each cell whose level moved anywhere from that bin to the bin their next time was set for.
Before every main pick ``_pv_sync`` marks the runs whose time came (all of them when the time went back), re-ranks the
marked ones and pushes an entry at their live hosts where the rank changed or a change of the run's copies marked it;
an entry whose key is not its run's rank is dropped or pushed again at the top (``_pool_top``). A pick so costs the
pool hosts' heap tops plus O(log E) per run it reads (busy ones and the one taken), and a sync O(log E) per mark: one
per event, and per idle episode at most one per class edge (three) and per level change of the run's band (at most 30).
"""
from __future__ import annotations

import heapq

from .evictvalue import EDGES, band
from .poolorder import PoolOrder, _Listed
from .tierrank import _turn, class_change


class PoolValue:
    """A mixin of ``Directory``, installed by enable_pool over PoolOrder's methods when host_pool_order is "value"."""

    def _order_init(self):
        """PoolOrder._order_init, and the ranks (all marked again by _order_fill: a copy's lists are hooked anew)."""
        if self.pc.kind != "lru":
            raise ValueError("host_pool_order 'value' needs kind 'lru': its order key is then the run's and the time's")
        PoolOrder._order_init(self)
        from .directory import Unit
        self._pv_unit = Unit
        self._pv_rank = {}  # run -> its rank as last synced: the key of its entries in the main heaps
        self._pv_marked = {}  # run -> marked by a change of its copies (its live host may have moved): push it
        self._pv_due, self._pv_due_at, self._pv_n = [], {}, 0  # heap of (time, n, run); run -> n of its live item
        self._pv_cell, self._pv_cells = {}, {}  # (evict_value) run -> its (band, bin) when ranked; cell -> its runs
        self._pv_tab = {}  # (evict_value) band -> (level per bin, next bin whose level differs) under the table
        self._pv_synced = None
        self._pv_hint = (self._hint[0], self._hint[1], self._dead_age()) if self._hint else None

    # ---------------------------------------------------------------- marks
    def _pool_run_moved(self, run):
        """A touch or a new run (the runs' LRU list hook): its rank's inputs changed."""
        live = self._pool_live_at.get(run)
        for e in self._pool_live(run) if live is None else live:
            e.pool.epoch += 1  # (as PoolOrder._pool_put: a dry pass may find it)
        self._pv_marked.setdefault(run, False)

    def _pool_run(self, run):
        """Run's main copies, end or branches changed: re-ranked and pushed at its live host at the next sync."""
        if self.lru_runs.__class__ is not _Listed:  # (a copy not hooked yet: _order_hooked marks every run)
            return
        for e in self._pool_live(run):
            e.pool.epoch += 1
        self._pv_marked[run] = True

    def _es_run(self, run):
        self._pool_run_moved(run)  # (evict_session: one of its sessions moved or changed its level)

    def _hint_seen(self, run, keys, age):
        self._pool_base["_hint_seen"](run, keys, age)
        self._pv_marked.setdefault(run, False)  # (a capped gap: long_idle, evict_hint's held-back class)

    def _ev_rebuilt(self):
        """evict_value's table was rebuilt: mark the runs whose level moved anywhere from their bin up to the bin their
        next time was set for (the levels before the rebuild give that bin)."""
        self._pool_base["_ev_rebuilt"]()
        self._pv_tab, seen = {}, {}
        for (b, k), runs in self._pv_cells.items():
            if b not in seen:
                (lv0, nxt0), (lv1, _) = self._pv_levels(b, self._ev.prev), self._pv_levels(b)
                acc = [0]
                for x, y in zip(lv0, lv1):
                    acc.append(acc[-1] + (x != y))
                seen[b] = acc, nxt0
            acc, nxt0 = seen[b]
            if acc[len(acc) - 1 if nxt0[k] is None else nxt0[k]] > acc[k]:
                for run in runs:
                    self._pv_marked.setdefault(run, False)

    def _pv_levels(self, b, table=None):
        """evict_value: band b's level per age bin under `table` ((rows, all); default the current one, cached) and,
        per bin, the next bin whose level differs (None: none)."""
        ev = self._ev
        if table is None:
            got = self._pv_tab.get(b)
            if got is not None:
                return got
        rows, all_ = (ev.rows, ev.all) if table is None else table
        row = rows.get(b)
        row = all_ if row is None else row
        lv = (None,) * ev.nbins if row is None else tuple(float(x) for x in row)
        nxt, j = [None] * len(lv), None
        for k in range(len(lv) - 1, -1, -1):
            nxt[k] = j
            if k and lv[k - 1] != lv[k]:
                j = k
        out = lv, nxt
        if table is None:
            self._pv_tab[b] = out
        return out

    # ---------------------------------------------------------------- ranks
    def _pv_sync(self):
        """Mark the runs whose time came, then re-rank the marked ones at the directory's time and push the changed."""
        self._order_hooked()
        if self._es is not None:
            self._es_sync(self.now)
        now, marked = self.now, self._pv_marked
        if self._pv_synced is not None and now < self._pv_synced:  # (a turn before the last sync is not filed)
            for run in self._pv_rank:
                marked.setdefault(run, False)
        self._pv_synced = now
        due, at = self._pv_due, self._pv_due_at
        while due and due[0][0] <= now:
            _, n, run = heapq.heappop(due)
            if at.get(run) == n:
                del at[run]
                marked.setdefault(run, False)
        if not marked:
            return
        self._pv_marked = {}
        key, pos, live_at, unit = self._order_key(), self.lru_runs.pos, self._pool_live_at, self._pv_unit
        for run, moved in marked.items():
            p = pos.get(run)
            live = None if p is None else self._pool_live(run) if moved or run not in live_at else live_at[run]
            if not live:
                self._pv_forget(run)
                continue
            rank = key(unit("tail", run.last_use, now - run.last_use, 0, run=run)), p
            old = self._pv_rank.get(run)
            self._pv_rank[run] = rank
            self._pv_schedule(run, now)
            if moved or rank != old:
                for e in live:
                    self._pool_put(e, "main", run, rank)
        if len(self._pv_rank) > 2 * len(pos) + 64:  # (runs gone from the directory: amortized O(1) a rank)
            for run in [r for r in self._pv_rank if r not in pos]:
                self._pv_forget(run)

    def _pv_forget(self, run):
        self._pv_rank.pop(run, None)
        self._pv_due_at.pop(run, None)
        if run in self._pv_cell:
            self._pv_file(run, None)

    def _pv_schedule(self, run, now):
        """File the first time after now at which run's rank may change with no event (none: no comparison turns)."""
        t = None if self._pv_hint is None else class_change(run, now, *self._pv_hint, single=run in self.single_runs)
        if self._ev is not None:
            b, k = band(run.end), self._ev.bin(now - run.last_use)
            self._pv_file(run, (b, k))
            j = self._pv_levels(b)[1][k]
            if j is not None:
                edge = _turn(run.last_use, EDGES[j], False)
                t = edge if t is None else min(t, edge)
        if t is None:
            self._pv_due_at.pop(run, None)
            return
        self._pv_n += 1
        self._pv_due_at[run] = self._pv_n
        heapq.heappush(self._pv_due, (t, self._pv_n, run))
        if len(self._pv_due) > 2 * len(self._pv_due_at) + 64:  # (stale items: dropped once they outnumber the live)
            self._pv_due = [x for x in self._pv_due if self._pv_due_at.get(x[2]) == x[1]]
            heapq.heapify(self._pv_due)

    def _pv_file(self, run, cell):
        was = self._pv_cell.get(run)
        if was == cell:
            return
        if was is not None:
            members = self._pv_cells[was]
            members.pop(run)
            if not members:
                del self._pv_cells[was]
        if cell is None:
            del self._pv_cell[run]
        else:
            self._pv_cell[run] = cell
            self._pv_cells.setdefault(cell, {})[run] = None

    # ---------------------------------------------------------------- the heaps
    def _pool_key(self, h, hk, x):
        """PoolOrder._pool_key; a main run's key is its rank as last synced."""
        if hk[0] != "main":
            return PoolOrder._pool_key(self, h, hk, x)
        return self._pv_rank.get(x) if h in self._pool_live(x) else None

    def _pool_top(self, h, hk, heap):
        """PoolOrder._pool_top; an entry above its run's rank (the rank fell: an entry at it was pushed) goes."""
        while heap:
            k, tie, _, x = heap[0]
            cur = self._pool_key(h, hk, x)
            if cur is None or (cur < k and hk[0] == "main"):
                heapq.heappop(heap)
            elif cur > k:
                heapq.heapreplace(heap, (cur, tie, next(self._pool_seq), x))
            else:
                return heap[0]
        return None

    def _pool_main(self, hs, pools):
        """The pool's next main unit at hosts hs: the first run in rank order whose tail there frees bytes in `pools`,
        and the snapshot lists' first K (PoolOrder._pool_main), in Directory._order."""
        self._pv_sync()
        now, K = self.now, self.pc.victim_batch
        hosts = sorted(hs, key=lambda h: h.loc.id)
        frees = lambda u: u is not None and sum(self._pool_bytes(u, h, pools) for h in hosts) > 0
        stream = self._pool_stream
        runs = stream([(e, ("main", p)) for e in hosts for p in dict.fromkeys(p for p, _ in e.fa_pools) if p in pools])
        cands = self._pool_first(runs, lambda r: self._tail_unit(r, now, hs), frees, 1)
        snap = lambda x: self._snap_unit(x, now, hs)
        for cls in ("msnap", "sup"):
            cands += self._pool_first(stream([(h, (cls, p)) for h in hosts for p in h.cap if p in pools]), snap,
                                      frees, K)
        if not cands:
            return None
        u = self._order(cands, n=1)[0]
        return self._pool_use(u), lambda out: self._pool_drop_main(u, out), u
