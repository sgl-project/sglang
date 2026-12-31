# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The service's detailed stats (``--stats-detail``, off by default): its load per log period and what the pool holds
that it cannot drop. Off, none of this exists: no per-message sample is kept and no report walks the directory.

- per log period (``window``): messages per second in and out by type, and the wall time of one ``handle()`` call
  (p50, p99, max), from at most ``SAMPLES`` samples (the latest ones), and the longest call per message type of at
  least 20 ms;
- per log period, the gauge of what holds the loop (``handler_ms``, ``wait_ms``, ``longest``): per message type (an
  ADMIT split into ``admit_pick`` and ``admit_probe``) and per loop step that holds every message as a handler does
  (``tick``, ``stats``: each unit of a stats line's snapshot and pool report walk), the count, p50, p99 and max of
  its time; with ``--pick-lane-first``, the inbox wait (the frame read off the socket -> its handler starts) of every
  message (``all``) and of an at-pick ADMIT; and the window's single longest item, with its sender's role and name. From
  fixed log2 buckets of microseconds: one bucket increment per message, no sample kept, nothing sorted; a percentile
  is the upper edge of its bucket (at most twice the true value), never above the max. The loop reads one clock per
  message for the wait (main.py), none for the handler time (``handle`` measures it already);
- per stats line (``stats``): the messages sent by type, the latest window, the open leases (how many, the oldest's
  age), the directory's pool report (``Directory.pool_report``: per location the bytes that cannot be dropped now,
  the bytes held twice by cause, those of requests still in their engine's queue apart; O(runs + requests), once per
  stats line, walked by main.py in units between messages), its split of those bytes per location by reason
  (``pinned_by``: req, moving, hold, grant, plan, below_busy, below_child) and the same split of a location at its
  first room call since the last line that found nothing after a scan stopped at its skip limit
  (``skipstop_split``), how many requests wait in their engine's queue (admitted "staged", no ACTIVE yet), the
  working copies of uncounted locations, the bytes moving (in all, and out of each location: ``outgoing_at``), the FA
  bytes readers lease where they read (in all, and per location: ``leased_at``), and the secondary bytes;
- the bytes each move reason took to each destination (counters ``move_<reason>_bytes_to_<location>``: reasons x
  locations, both fixed sets);
- with chain eviction, per stats line since start (``tier_evict_ms``): each victim's host lifetime by outcome, its
  queue wait and its copy's time (core ``TierEvict.tier_timing``), in log2 buckets of microseconds up to 36 min, with
  the bucket counts (``b``) so that two lines subtract;
- with its own flag (``--control-probe-s``, ``Control``): per stats line, the times of one fixed micro-op the loop runs
  while no message waits, a reference for the host's speed.

Observability only: nothing here is read by a decision."""

import array
import collections

import numpy as np

from atrium.service import protocol as P

__all__ = ["Control", "Detail"]

#: log2 buckets of a time in microseconds: bucket b holds [2**(b-1), 2**b) us (0: under 1 us); the last one also holds
#: everything longer
NB = 25
#: the buckets of a chain-eviction victim's times (up to 2**31 us, 36 min: a host copy may stay that long)
NB_TIER = 32
#: an empty pool report: the core's detail gauges of it name every location under "pinned" (Detail.snap)
_NO_REPORT = {"pinned": {}}


def _row(rows: dict, k, nb=NB) -> list:
    row = rows[k] = [0] * nb + [0.0]  # (counts per bucket, then the longest in seconds)
    return row


def _summary(rows) -> dict:
    """{"n", "p50", "p99", "max"} (ms) of bucket rows summed (rows of one length)."""
    rows = list(rows)
    nb = len(rows[0]) - 1
    cnt, mx = [0] * nb, 0.0
    for row in rows:
        for b in range(nb):
            cnt[b] += row[b]
        mx = max(mx, row[nb])
    n = sum(cnt)
    s = {"n": n}
    for name, pct in (("p50", 50), ("p99", 99)):
        rank, acc = max(1, -(-n * pct // 100)), 0  # (the ceil(n * pct / 100)-th smallest)
        for b in range(nb):
            acc += cnt[b]
            if acc >= rank:
                break
        s[name] = round(min(2 ** b / 1e3, mx * 1e3) if b < nb - 1 else mx * 1e3, 3)
    s["max"] = round(mx * 1e3, 3)
    return s


class Detail:
    """The detailed stats of one service process."""

    #: handle() samples kept per window at most (the latest ones; a power of two)
    SAMPLES = 1 << 16

    def __init__(self, parts=None):
        self.nout = collections.Counter()  # message type -> messages sent
        # handle() wall seconds of the window: a preallocated ring of SAMPLES doubles; hn: samples since it began
        self.hw, self.hn, self._mask = array.array("d", bytes(8 * self.SAMPLES)), 0, self.SAMPLES - 1
        self.slow = {}  # message type -> its longest handle() of the window (s), when >= 20 ms
        self.win = {}
        self._t = None
        self._n = {}
        self.parts = {} if parts is None else parts  # (the service's participants: the longest's sender role)
        self.hb, self.wb = {}, {}  # type -> bucket row (_row) of the window: handler time, inbox wait
        self.tb = {}  # kind -> bucket row (NB_TIER) of the chain eviction's victim times since start (tier_time)
        self.top, self.top_s = None, 0.0  # the window's longest: (type, s, cpu s, wait s, sender), its seconds
        self.carved = 0.0  # the seconds of the tick step under way that were gauged as parts of their own (carve)
        #: the perf_counter stamp of the frame about to be handled, read off the socket (main.py, --pick-lane-first)
        self.t_in = None

    def note(self, t, dw, out, msg, name, w0, dc) -> None:
        """One handle() call of message type ``t`` from ``name``: its wall time ``dw`` (s) from ``w0`` (perf_counter),
        its CPU time ``dc`` and the messages it sent."""
        i = self.hn
        self.hw[i & self._mask] = dw
        self.hn = i + 1
        if dw >= 0.02 and dw > self.slow.get(t, 0.0):
            self.slow[t] = dw
        self.sent(out)
        if t == P.ADMIT:
            t = "admit_pick" if "at_pick" in msg else "admit_probe" if msg.get("probe") else t
        row = self.hb.get(t) or _row(self.hb, t)
        b = int(dw * 1e6).bit_length()
        row[b if b < NB else NB - 1] += 1
        if dw > row[NB]:
            row[NB] = dw
        wait = self.t_in
        if wait is not None:
            self.t_in = None
            wait = w0 - wait
            row = self.wb.get(t) or _row(self.wb, t)
            b = int(wait * 1e6).bit_length()
            row[b if b < NB else NB - 1] += 1
            if wait > row[NB]:
                row[NB] = wait
        if dw > self.top_s:
            self.top, self.top_s = (t, dw, dc, wait, name), dw

    def ran(self, k, dw) -> None:
        """A loop step ``k`` that holds every message as a handler does (the tick, the stats line): its time (s)."""
        row = self.hb.get(k) or _row(self.hb, k)
        b = int(dw * 1e6).bit_length()
        row[b if b < NB else NB - 1] += 1
        if dw > row[NB]:
            row[NB] = dw
        if dw > self.top_s:
            self.top, self.top_s = (k, dw, None, None, None), dw

    def carve(self, k, dw) -> None:
        """A part ``k`` of the tick step being timed that is gauged on its own: ``ran_tick`` leaves its ``dw`` out."""
        self.ran(k, dw)
        self.carved += dw

    def ran_tick(self, k, dw) -> None:
        """The tick step ``k`` (``dw`` s), without the parts carved out of it."""
        self.ran(k, dw - self.carved)
        self.carved = 0.0

    def tier_time(self, k, dt) -> None:
        """One chain-eviction victim time (core TierEvict.tier_timing): kind ``k``, ``dt`` seconds."""
        row = self.tb.get(k) or _row(self.tb, k, NB_TIER)
        b = int(dt * 1e6).bit_length()
        row[b if b < NB_TIER else NB_TIER - 1] += 1
        if dt > row[NB_TIER]:
            row[NB_TIER] = dt

    def sent(self, out) -> None:
        for _, m in out:
            self.nout[m["t"]] += 1

    def window(self, nmsg, now) -> dict:
        """The load since the previous call (the log period): messages per second by type, received (``in_admit``,
        ...) and sent (``out_plan``, ...), and the wall time of one handle() call (ms). One process serves every rank:
        this is its headroom. ``make(take(...))``."""
        return self.make(self.take(nmsg, now))

    def take(self, nmsg, now) -> tuple:
        """The loop thread's part of ``window``: the window's counts and samples, copied (O(message types), the latest
        samples one array copy), and a new window begun. ``make`` turns them into the window, on any thread."""
        cur = {**{f"in_{k}": v for k, v in nmsg.items()}, **{f"out_{k}": v for k, v in self.nout.items()}}
        n, self.hn = min(self.hn, self.SAMPLES), 0
        raw = None
        if self._t is not None and now > self._t:
            top = self.top
            role = None
            if top is not None:
                p = self.parts.get(top[4])
                role = None if p is None else p.role
            raw = (now - self._t, n, np.frombuffer(self.hw, float, n).copy(), cur, self._n, self.slow, self.hb,
                   self.wb, top, role)
        self.slow, self.hb, self.wb, self.top, self.top_s = {}, {}, {}, None, 0.0
        self._t, self._n = now, cur
        return raw

    def make(self, raw) -> dict:
        """The window of what ``take`` copied (the last one again when it began the first window)."""
        if raw is None:
            return self.win
        dt, n, hw, cur, prev, slow, hb, wb, top, role = raw
        q = np.percentile(hw, [50, 99]) if n else None
        win = {"s": round(dt, 3), "handled": n,
               "rate": {k: round((v - prev.get(k, 0)) / dt, 2) for k, v in cur.items() if v != prev.get(k, 0)},
               "handle_ms": {} if not n else {
                   "p50": round(float(q[0]) * 1e3, 3),
                   "p99": round(float(q[1]) * 1e3, 3),
                   "max": round(float(hw.max()) * 1e3, 3)}}
        if slow:
            win["slow_ms"] = {k: round(v * 1e3, 1) for k, v in slow.items()}
        # (str keys: a frame with no "t" is gauged under None, and None does not sort with str)
        win["handler_ms"] = {str(k): _summary((row,)) for k, row in sorted(hb.items(), key=lambda kv: str(kv[0]))}
        if wb:
            win["wait_ms"] = {"all": _summary(wb.values())}
            if "admit_pick" in wb:
                win["wait_ms"]["admit_pick"] = _summary((wb["admit_pick"],))
        if top is not None:
            k, s, c, wait, name = top
            win["longest"] = {"t": k, "ms": round(s * 1e3, 3), "cpu_ms": None if c is None else round(c * 1e3, 3),
                              "wait_ms": None if wait is None else round(wait * 1e3, 3), "role": role, "name": name}
        self.win = win
        return win

    def line(self) -> str:
        """The window as one log line (empty before the second window)."""
        if not self.win:
            return ""
        r, h = self.win["rate"], self.win["handle_ms"]
        return (f"rate/s admit {r.get('in_admit', 0)} plan {r.get('out_plan', 0)} claim {r.get('in_claim', 0)} "
                f"gen_done {r.get('in_gen_done', 0)} orders {r.get('out_orders', 0)} handle_ms p50 {h.get('p50', 0)} "
                f"p99 {h.get('p99', 0)} max {h.get('max', 0)} ({self.win['handled']} messages in {self.win['s']} s)")

    def stats(self, svc) -> dict:
        """The detailed part of a stats line: ``build(snap(svc))``."""
        return self.build(self.snap(svc))

    def snap(self, svc, report: bool = True) -> dict:
        """The loop thread's part of ``stats``: copies, and the gauges of the directory's state at this moment.
        ``report`` False: no pool report; the caller makes it (``snap["report"]``) of the refs ``snap["waiting_refs"]``
        (main.py: in units between messages, ``Directory.pool_report_steps``)."""
        s = {"msgs_out": dict(self.nout)}
        core = svc.core
        if core is None:
            return s
        ls = core.open_leases()
        s["leases"] = (len(ls), max((svc._now - x.t for x in ls), default=0.0))
        waiting = {r.core_ref for r in svc.reqs.values() if r.waiting}
        if report:
            s["report"] = core.pool_report(waiting)
        else:
            s["waiting_refs"] = waiting
        s["waiting"] = len(waiting)
        s["gauges"] = core.detail_gauges(_NO_REPORT)  # (its "pinned" names every location; build fills it in)
        if self.tb:
            s["tb"] = {k: list(row) for k, row in self.tb.items()}
        return s

    def build(self, snap, win=None) -> dict:
        """The detailed part of a stats line from ``snap``'s copies, with the window ``win`` (default: the last one)."""
        s = {"msgs_out": snap["msgs_out"], "window": self.win if win is None else win}
        if "leases" not in snap:
            return s
        n, oldest = snap["leases"]
        s["leases"] = {"open": n, "oldest_s": round(oldest, 1)}
        rep, g = snap["report"], snap["gauges"]
        s["pinned"] = {name: int(rep["pinned"].get(name, 0)) for name in g["pinned"]}
        s["dup"] = {k: int(v) for k, v in rep["dup"].items()}
        for k in ("pinned_by", "skipstop_split"):  # (per location, by reason: Directory.pool_report)
            s[k] = {name: {why: int(v) for why, v in row.items()} for name, row in rep[k].items()}
        s["waiting"] = snap["waiting"]  # (ctx requests admitted "staged" with no ACTIVE yet: in their engine's queue)
        for k in ("working", "moving_bytes", "leased_bytes", "secondary_bytes", "leased_at", "outgoing_at"):
            s[k] = g[k]
        tb = snap.get("tb")
        if tb:  # (since start: summary in ms, and the bucket counts up to the last one used, to add or subtract)
            s["tier_evict_ms"] = {k: {**_summary((row,)), "b": row[:max(b for b in range(NB_TIER) if row[b]) + 1]}
                                  for k, row in sorted(tb.items())}
        return s


class Control:
    """``--control-probe-s``: one fixed micro-op the loop runs while no message waits, at most once per period: the
    key list of a fixed 2,000-key blob (``protocol.key_list``), then a dict probe of keys built once at start. Each
    step runs the op twice back to back. The first run pays for the caches the idle wait cooled, and is reported
    apart (cold_us). The second is the reference: key_list_us and probe_us. The probe allocates one list iterator
    per run and nothing else, so it follows the host alone. key_list allocates its keys each run, so it also follows
    the process's heap. A rise in both is the host; a rise in key_list_us alone is the heap. ``clock``: the loop's
    timer, injected (main.py)."""

    MIN_S = 0.1  # the shortest period the flag takes (main.py checks it at parse time)

    def __init__(self, every_s: float, clock, n_keys: int = 2000):
        words = np.arange(2 * n_keys, dtype="<u8") * np.uint64(0x9E3779B97F4A7C15) | np.uint64(1)
        self.blob, self.every_s, self.clock, self.due = words.tobytes(), every_s, clock, 0.0
        self.keys = P.key_list(self.blob)  # (the probe's lookup keys, built once: no heap in its time)
        self.table = dict.fromkeys(self.keys)
        self.times = {"cold_us": [], "key_list_us": [], "probe_us": []}  # seconds since the last stats line
        self.skipped_busy, self.busy_counted_until = 0, 0.0

    def maybe(self, now: float, pending) -> bool:
        """Step when due and no message waits. ``pending()`` (does one wait?) is asked only when due. A due period
        whose check finds one waiting is counted once (skipped_busy), however many loop passes find it busy; the op
        waits for the next idle pass."""
        if now < self.due:
            return False
        if pending():
            if now >= self.busy_counted_until:
                self.skipped_busy, self.busy_counted_until = self.skipped_busy + 1, now + self.every_s
            return False
        self.step(now)
        return True

    def step(self, now: float) -> None:
        self.due = now + self.every_s
        clock, get = self.clock, self.table.get
        t0 = clock()
        P.key_list(self.blob)
        for k in self.keys:
            get(k)
        t1 = clock()
        P.key_list(self.blob)
        t2 = clock()
        for k in self.keys:
            get(k)
        t3 = clock()
        for ts, t in zip(self.times.values(), (t1 - t0, t2 - t1, t3 - t2)):
            ts.append(t)

    def summary(self) -> dict:
        """{"n", "skipped_busy", "cold_us", "key_list_us", "probe_us"} since the previous call, each time as {"min",
        "p50", "max"}."""
        out = {"n": len(self.times["probe_us"]), "skipped_busy": self.skipped_busy}
        for name, ts in self.times.items():
            if ts:
                s = sorted(ts)
                out[name] = {"min": round(s[0] * 1e6, 1), "p50": round(s[len(s) // 2] * 1e6, 1),
                             "max": round(s[-1] * 1e6, 1)}
            ts.clear()
        self.skipped_busy = 0
        return out
