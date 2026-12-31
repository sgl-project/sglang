# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The prefill-HBM tier's landings (``ATRIUM_SGL_P_TIER_GRANT``, ``ptier.py``):
the service's ctx_tier_grant plans a pull only into pages this server granted before.

While the service asks for landing room (ORDERS "tier_ask" [n, ahead]), stage 0 takes pages at its pass as empty
landings (relayed: every stage takes its own), at most ``ahead`` of them and only above the floor, and grants an ASK
from the empty landings every stage has fenced: their page ids reached the host through a pinned ring made once, after
the forwards launched before the take (the fence thread; stages 1..n-1 say how far with TIER_FENCED, which the service
relays to stage 0). Only for the ASK's own pages may parked ones make room (from the LRU head, reported lost). An empty
landing is evictable and goes first in SGLang's evictions; a granted one is held. The service sends each pull into a
landing to every stage at once ("sids"): its pull thread copies it right away, but only into pages it took and fenced
(else not ok: tier_write_before_take). A landing becomes parked when its pull landed, empty again when the pull failed
or the service planned nothing into it ("tier_return"), and every empty one goes back to SGLang on "tier_ask" [0, 0]."""

import collections
import logging
import queue

import numpy as np

from .arenamem import device_thread
from .tierruns import segments

log = logging.getLogger("atrium.sglang.p")

#: (stats) edges in ms of the landings' lifetimes (tier_landing_<empty|held>_ms_le_<edge> landings and _pages_le_<edge>
#: pages, then _le_inf; and stage 0's tier_landing_idle_ms_le_<edge>, tier_ask_wait_ms_le_<edge>): empty is taken (or
#: given back) -> granted or freed, held is granted -> parked or empty again, idle is granted -> its pull order here,
#: grant wait is the ASK at stage 0's pass -> its grant (nothing held meanwhile)
LAND_MS = (10, 25, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 30000)
_NONE2 = np.zeros((0, 2), np.int64)


def le(edges, v) -> str:
    """The histogram bucket of ``v``: the first edge it does not exceed, else "inf"."""
    return next((str(e) for e in edges if v <= e), "inf")


class Ids:
    """A take's page ids: ``dev`` as SGLang's allocator gave them (a free before the fence gives those back) and
    ``host`` once the fence thread saw them on the host after the forwards launched before the take. ``dev`` is a view
    of SGLang's free list then, so the fence replaces it with ``host`` (the same ids): it would keep that list alive."""

    __slots__ = ("dev", "buf", "events", "end", "host")

    def __init__(self, dev, buf, events, end):
        self.dev, self.buf, self.events, self.end, self.host = dev, buf, events, end, None

    def wait(self) -> None:
        for ev in self.events:
            ev.synchronize()
        if self.host is None:
            self.host = np.asarray(self.buf, np.int64).copy() if self.events else np.asarray(self.buf, np.int64)
        self.dev = self.host  # (after host: a reader that found no host still reads ids from dev)


class IdRing:
    """Pinned host memory made once (at the first device take) that a take's page ids reach the host through, without
    a sync. It is reused from its start only once the last take queued from it was fenced; otherwise that take gets
    pinned memory of its own (counted: tier_ring_slow)."""

    def __init__(self, num_pages):
        self.size, self.buf, self.off, self.last = 2 * num_pages + 8, None, 0, None

    def ids(self, dev, fence, end, stats) -> Ids:
        """``dev``: a take's page ids (``PagePool.take``); their one copy to the host is queued, nothing else."""
        if isinstance(dev, np.ndarray):  # (tests: host ids)
            return Ids(dev, dev, (), end)
        import torch

        if self.buf is None:
            self.buf = torch.empty((self.size,), dtype=torch.int64, pin_memory=True)
        n, off = dev.numel(), self.off
        if off + n > self.size:
            off = 0 if n <= self.size and (self.last is None or self.last.host is not None) else None
        if off is None:
            stats["tier_ring_slow"] += 1
            buf = torch.empty((n,), dtype=torch.int64, pin_memory=True)
        else:
            buf, self.off = self.buf[off:off + n], off + n
        buf.copy_(dev, non_blocking=True)
        evs = [torch.cuda.Event(blocking=True)]
        evs[0].record()
        if fence is not None:
            evs.append(torch.cuda.Event(blocking=True))
            evs[1].record(fence)
        ids = Ids(dev, buf, evs, end)
        if off is not None:
            self.last = ids
        return ids


class Seg:
    """Landing ids [s0, s0 + n), pages ``ids`` from ``off``: granted (held) or empty (evictable), so since ``t``."""

    __slots__ = ("s0", "n", "ids", "off", "granted", "t")

    def __init__(self, s0, n, ids, off, granted, t):
        self.s0, self.n, self.ids, self.off, self.granted, self.t = s0, n, ids, off, granted, t

    def sub(self, a, b, granted=None, t=None) -> "Seg":
        return Seg(a, b - a, self.ids, self.off + a - self.s0, self.granted if granted is None else granted,
                   self.t if t is None else t)

    def host(self):
        h = self.ids.host
        return None if h is None else h[self.off:self.off + self.n]

    def pages(self):
        """The host ids once fenced, else SGLang's own (to free)."""
        h = self.host()
        return self.ids.dev[self.off:self.off + self.n] if h is None else h


class Landings:
    """One stage's landings in id order. The scheduler thread replaces ``segs`` whole at each change; the pull thread
    reads it (``taken``)."""

    def __init__(self):
        self.segs, self.nempty, self.ngranted = (), 0, 0

    def _set(self, segs) -> None:
        segs = tuple(sorted(segs, key=lambda s: s.s0))
        self.nempty = sum(s.n for s in segs if not s.granted)
        self.ngranted = sum(s.n for s in segs) - self.nempty
        self.segs = segs

    def add(self, seg) -> None:
        self._set(self.segs + (seg,))

    def carve(self, ranges, granted) -> list:
        """Takes out the parts of ``ranges`` in landings granted (or empty), in id order; the rest stays. One sweep
        of the landings and the sorted ranges together."""
        keep, got, rs = [], [], sorted(np.asarray(ranges, np.int64).reshape(-1, 2).tolist())
        j = 0
        for s in self.segs:
            pos, e = s.s0, s.s0 + s.n
            while j < len(rs) and rs[j][0] + rs[j][1] <= pos:
                j += 1
            k = j
            while s.granted == granted and k < len(rs) and rs[k][0] < e:
                lo, hi = max(rs[k][0], pos), min(rs[k][0] + rs[k][1], e)
                if lo < hi:
                    if lo > pos:
                        keep.append(s.sub(pos, lo))
                    got.append(s.sub(lo, hi))
                    pos = hi
                k += 1
            if pos < e:
                keep.append(s if pos == s.s0 else s.sub(pos, e))
        if got:
            self._set(keep)
        return got

    def put(self, pieces, granted, t) -> None:
        self._set(self.segs + tuple(p.sub(p.s0, p.s0 + p.n, granted, t) for p in pieces))

    def pick(self, k, end=None, newest=False) -> np.ndarray:
        """Ranges of up to k empty ids: oldest first below ``end`` (fenced on every stage), or newest first, each
        from its end (an eviction)."""
        out = []
        for s in reversed(self.segs) if newest else self.segs:
            m = 0 if s.granted else min(s.n, k, s.n if end is None else end - s.s0)
            if m > 0:
                out.append((s.s0 + s.n - m, m) if newest else (s.s0, m))
                k -= m
                if not k:
                    break
        return np.array(out, np.int64).reshape(-1, 2)

    def taken(self, ranges, end):
        """Pull thread: the host page ids of ``ranges``, every id in a landing of this stage fenced below ``end``;
        else None."""
        segs, out = self.segs, []
        for a, n in ranges.tolist():
            if a + n > end:
                return None
            pos = a
            for s in segs:
                if s.s0 <= pos < min(a + n, s.s0 + s.n):
                    h = s.host()
                    if h is None:
                        return None
                    hi = min(a + n, s.s0 + s.n)
                    out.append(h[pos - s.s0:hi - s.s0])
                    pos = hi
            if pos < a + n:
                return None
        return np.concatenate(out) if out else None


class Landing:
    """A mixin of ``PTier``: its landings (scheduler thread, but ``order``'s pool thread and the fence thread)."""

    def _land_init(self, grant) -> None:
        self.grant, self.lands, self.ring = grant, Landings(), IdRing(self.pool.num_pages)
        # stage 0: the ASK not granted yet (pages), the empty pages to keep taken, one ASK's pages, when it came
        self.want = self.ahead = self.unit = 0
        self.t_ask = 0.0
        self.fenced_end, self.mfenced = 0, {}  # this stage's takes are fenced below; stage 0: each other stage's
        self.fence_failed = False  # (a fence raised: this stage's fenced end stays below it)
        self.gmids, self.inflight = {}, {}  # stage 0: pull -> its landing's ranges; pulls into landings not ended
        self.fence_q, self.ethread, self.ostats = queue.Queue(), None, collections.Counter()

    def _land_start_thread(self) -> None:
        self.ethread = device_thread(self._fence_run, self.device, f"atrium-pfence-{self.relay.stage}")
        self.ethread.start()

    # ---- stage 0's pass ----
    def _land_in(self, kind, val) -> None:
        """What the service said since the last pass: an ASK, the other stages' fences, pulls into landings sent
        here, the part of a landing it planned nothing into."""
        if kind == "ask":
            n, ahead = int(val[0]), int(val[1])
            if n <= 0:  # (nothing more asked for: the empty landings go back)
                self.want = self.ahead = 0
                rg = self.lands.pick(self.lands.nempty)
                if len(rg):
                    self._do(("give", rg))
                return
            self.want, self.ahead, self.unit, self.t_ask = n, max(n, ahead), n, self.clock()
        elif kind == "fenced":
            for m, e in val:
                self.mfenced[int(m)] = max(self.mfenced.get(int(m), 0), int(e))
        elif kind == "order":
            self.gmids.update(val)
        else:  # "return"
            self._do(("ret", np.asarray(val, np.int64).reshape(-1, 2)))

    def _land_pass(self) -> None:
        """Stage 0 after the service's orders: the ASK granted from empty landings fenced on every stage (up to half
        of ``ahead``), else pages taken for it (refused when even the LRU head does not make room); then empty
        landings kept up to ``ahead`` from free pages above the floor, one ASK's worth at least at a time."""
        lands = self.lands
        if self.want:
            ends = [self.fenced_end, *self.mfenced.values()]
            rg = lands.pick(max(self.want, self.ahead // 2), min(ends) if len(ends) == self.relay.nstages else 0)
            if int(rg[:, 1].sum()) >= self.want:
                self._do(("grant", rg))
                self.rank.exec_tier_landing(rg)
                self._land_count(self.stats, "tier_ask_wait_ms", self.clock() - self.t_ask)
                self.want = 0
            elif lands.nempty < self.want and (why := self._land_take(self.want - lands.nempty, True)):
                self.rank.exec_tier_landing(_NONE2)
                self.stats["tier_landings_refused"] += 1
                self.stats["tier_landings_refused_" + why] += 1
                self.want = 0
        m = min(self.ahead - lands.nempty, self.pool.free_pages() - self.floor)
        if m >= self.unit > 0:
            self._land_take(m, False)

    def _land_take(self, n, lru):
        """Stage 0: n pages as an empty landing if ``floor`` stays free (``lru``: parked pages from the LRU head make
        room, reported lost). None: taken; else why not ("room": parked pages cannot make room, "alloc": SGLang's
        allocator has no such pages)."""
        k = self.floor + n - self.pool.free_pages()
        if n <= 0 or k > 0 and (not lru or k > self.parked.n - self.parked.nread):
            return "room"
        if k > 0:
            rg = self.parked.lru(k)
            self._aged(self._do(("free", rg, True)))
            self._lose(rg)
            self.stats["tier_evict_landing_pages"] += int(rg[:, 1].sum())
        pages = self.pool.take(n)
        if pages is None:
            return "alloc"
        s0, self.next = self.next, self.next + n
        self.relay.put("", "T", ("take", s0, n))
        self._land_start(s0, pages)
        return None

    def _land_start(self, s0, pages) -> None:
        n, now = len(pages), self.clock()
        ids = self.ring.ids(pages, self.fence, s0 + n, self.stats)
        self.lands.add(Seg(s0, n, ids, 0, False, now))
        self.fence_q.put(ids)
        self.stats["tier_takes"] += 1
        self.stats["tier_take_pages"] += n

    def _land_apply(self, op):
        """Every stage, in stage 0's order: take, grant, ret (granted -> empty), park (granted -> parked: its pull
        landed), give (empty -> SGLang)."""
        kind, now = op[0], self.clock()
        if kind == "take":
            pages = self.pool.take(op[2])
            if pages is None:
                self.stats["pp_tier_alloc_failed"] += 1
                log.error("ATRIUM_SGL P stage %d: no pages for stage 0's landing %d: the stages diverged",
                          self.relay.stage, op[1])
                return
            self._land_start(op[1], pages)
            return
        got = self.lands.carve(op[1], kind not in ("grant", "give"))
        self._land_life(got, "empty" if kind in ("grant", "give") else "held", now)
        if kind in ("grant", "ret"):
            self.lands.put(got, kind == "grant", now)
        elif kind == "park":  # (from its last block: the LRU takes a chain's tail first)
            for s in reversed(got):
                self.parked.land(s.s0, s.host(), now)
        else:
            self._give(got)

    def _give(self, pieces) -> int:
        """Landing pages back to SGLang: by their host ids once fenced, else by SGLang's own (no sync)."""
        for s in pieces:
            pg = s.pages()
            if isinstance(pg, np.ndarray):
                self.pool.free(pg)
            else:
                self.pool.band.free_page_ids(pg)
        return sum(s.n for s in pieces)

    def _land_evict(self, k):
        """Stage 0: up to k empty landing pages to evict, newest first."""
        return self.lands.pick(min(k, self.lands.nempty), newest=True)

    def _land_evicted(self, rg) -> int:
        got = self.lands.carve(rg, False)
        self._land_life(got, "empty", self.clock())
        n = self._give(got)
        self.stats["tier_empty_evicted_pages"] += n
        return n

    def _land_drops(self, sl) -> bool:
        """Stage 0: the directory's drops; those of a granted landing are a failed pull's: empty again."""
        rg = segments(sl)
        for mid in [m for m, r in self.gmids.items() if np.isin(r[:, 0], sl).any()]:
            del self.gmids[mid]
        if not any(s.granted and any(a < s.s0 + s.n and s.s0 < a + n for a, n in rg.tolist())
                   for s in self.lands.segs):
            return False
        self._do(("ret", rg))
        return True

    def _land_life(self, pieces, what, now) -> None:
        c = self.stats
        for s in pieces:
            ms = int((now - s.t) * 1e3)
            b = le(LAND_MS, ms)
            c[f"tier_landing_{what}_ms_le_{b}"] += 1
            c[f"tier_landing_{what}_pages_le_{b}"] += s.n
            c[f"tier_landing_{what}_page_ms"] += s.n * ms

    @staticmethod
    def _land_count(c, name, dt) -> None:
        ms = int(dt * 1e3)
        c[name] += ms
        c[f"{name}_le_{le(LAND_MS, ms)}"] += 1

    # ---- the fence thread ----
    def _fence_run(self) -> None:
        while (ids := self.fence_q.get()) is not None:
            self._fenced(ids)

    def _fenced(self, ids) -> None:
        """A take's ids on the host and the forwards before it ended: this stage's landings below its end may be
        written (stages 1..n-1 say so to stage 0 through the service, the last of a run of takes only)."""
        if self.fence_failed:
            return
        try:
            ids.wait()
        except Exception:  # noqa: BLE001 - neither it nor any later landing is written here
            log.exception("ATRIUM_SGL P stage %d: fence of landing below %d", self.relay.stage, ids.end)
            self.fence_failed = True
            return
        self.fenced_end = ids.end
        if not self.lead and self.fence_q.empty():
            self.rank.exec_tier_fenced(ids.end)

    def _land_freeze(self) -> tuple:
        """reset: no landing is left for ``taken`` (a pull it lists afterwards is abandoned); returns them."""
        segs = self.lands.segs
        self.lands._set(())
        return segs

    def _land_reset(self, segs, kept) -> None:
        """Landings ``segs`` back to SGLang but those of pulls whose reads may still land (``kept``: their ranges)."""
        keep = [s for s in segs if s.granted and any(
            a < s.s0 + s.n and s.s0 < a + n for r in kept for a, n in r.tolist())]
        self._give([s for s in segs if s not in keep])
        self.lands._set(keep)
        self.want = self.ahead = 0
        self.gmids.clear()
