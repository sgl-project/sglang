"""The two-class eviction hint (PolicyConfig.evict_hint, under LRU), and with it the bytes dropped for capacity by their
idle time. Both read the workload's idle cap (max_idle_s, idle_margin_s: config.PRIORS); without the switch neither
runs, so a deployment's counters are as they were."""
from __future__ import annotations

import bisect
from collections import OrderedDict

from .evictsession import EvictSession
from .evictvalue import EvictValue

#: first keys of dropped chain tails remembered (evict_hint): how a session that comes back after its chain was
#: dropped is known
GHOSTS = 1 << 16
#: held-back chains a scan passes over at most (evict_hint). A scan that meets more of them before it has its
#: candidates stops there; with none found, the held-back chains are candidates as under plain LRU (counter
#: hint_pass_cap). A victim search's cost then does not grow with the number of chains on the service's thread
HELD_PASS = 1024


class EvictHint(EvictValue, EvictSession):
    """A mixin of ``Directory`` (on EvictValue, evictvalue.py: evict_value orders its ordinary class; on EvictSession,
    evictsession.py: with evict_session neither evict_hint nor evict_value is read). evict_hint =
    (X, start) in seconds, LRU only:
    - a chain that only the request that created it used goes first once that request ended X s ago, and so does
      anything idle beyond max_idle_s + idle_margin_s (probably dead);
    - a chain whose session showed a capped gap (Run.long_idle: a lookup idle >= cap_seen_frac x max_idle_s) is held
      back while it is idle in [start, max_idle_s + idle_margin_s): the scans pass over it (up to HELD_PASS such
      chains per scan), and it goes only when nothing else is left;
    - the rest by last use, as plain LRU.
    One-request chains are young, so they have a list of their own (``single_runs``) in the order their requests
    ended. The first key of each dropped tail is remembered (``ghosts``) with its last use: a session that comes back
    to a dropped chain is neither a new one-request chain nor without its long gap."""

    def _init_hint(self):
        pc = self.pc
        self.single_runs = OrderedDict()  # runs no request but their creator matched into, as their requests ended
        self.ghosts = OrderedDict()  # first key of a dropped tail -> (its last use, long_idle, single)
        self._init_sessions()
        self._hint = tuple(float(x) for x in pc.evict_hint) if pc.evict_hint and self._es is None else None
        if self._hint is not None and (len(self._hint) != 2 or pc.kind != "lru"):
            raise ValueError(f"evict_hint {pc.evict_hint!r}: (X, start) in seconds, with kind 'lru' (it orders LRU's "
                             f"candidates)")
        # with the switch, the idle time (now - its run's last use) of what is dropped for capacity, by edges at 1/2,
        # 2/3, 5/6, 0.9 and 1 of the idle cap and at the cap + its margin (300 s, 30 s: drop_capacity_bytes_idle_lt150s
        # ... _ge330s): how the classes retain is read off the stats. (Not with the idle cap alone: every deployment
        # with the age ladder sets it, and a probe is a switch of its own)
        self._age_edges = self._age_names = None
        if self._hint is not None:
            cap = pc.max_idle_s
            self._age_edges = tuple(round(cap * x, 3) for x in (1 / 2, 2 / 3, 5 / 6, 0.9, 1.0)) + (
                round(cap + pc.idle_margin_s, 3),)
            self._age_names = tuple(f"drop_capacity_bytes_idle_lt{x:g}s" for x in self._age_edges) + (
                f"drop_capacity_bytes_idle_ge{self._age_edges[-1]:g}s",)
        self._init_value()

    def _hint_seen(self, run, keys, age):
        """An observed lookup matched into `run` at idle age `age` (with the age ladder or evict_hint): a capped gap;
        with evict_value, the return of the episode open there."""
        if age >= self.pc.cap_seen_frac * self.pc.max_idle_s:
            run.long_idle += 1
        if self._ev is not None:
            self._ev_seen(run, keys)

    def _hint_ghost(self, key):
        """A publication whose first new key is `key`: the ghost of the dropped tail it brings back (or None); with
        evict_value, the return of the episode its run left there."""
        if self._ev is not None:
            self._ev_back(key)
        return self.ghosts.pop(key, None)

    def _hint_matched(self, run):
        """A request matched into `run`: it and its ancestors are no one-request chains any more."""
        while run is not None and run.single:
            run.single = False
            self.single_runs.pop(run, None)
            run = run.parent

    def _hint_finished(self, run, end):
        """A request ended on `run` at block `end`: if it created `run`, a one-request chain from now on, in that
        order; with evict_value, an idle episode opens there."""
        if run.single:
            self.single_runs[run] = None
            self.single_runs.move_to_end(run)
        if self._ev is not None:
            self._ev_opened(run, end)

    def _hint_back(self, run, ghost):
        """A session came back to a chain whose tail was dropped (`ghost`: its last use, long_idle, single)."""
        t, long_idle, single = ghost
        run.long_idle = max(run.long_idle, long_idle) + (self.now - t >= self.pc.cap_seen_frac * self.pc.max_idle_s)
        self.counters["hint_back_single" if single else "hint_back"] += 1

    def _hint_dropped(self, run, gone):
        """`gone`: the keys just dropped from the end of `run` (its keys are what is left)."""
        if gone:
            self.ghosts[gone[0]] = (run.last_use, run.long_idle, run.single)
            if len(self.ghosts) > GHOSTS:
                self.ghosts.popitem(last=False)
        if not run.keys:
            self.single_runs.pop(run, None)
        if self._ev is not None:
            self._ev_dropped(run, gone)

    def _count_capacity_drop(self, u):
        """Unit u is dropped for capacity (evict_hint): its bytes by idle time, and a tail's by class."""
        self.counters[self._age_names[bisect.bisect_right(self._age_edges, u.age)]] += u.nbytes
        if u.kind == "tail":
            if u.run in self.single_runs and u.age > self._hint[0]:
                self.counters["hint_single_drops"] += 1
                self.counters["hint_single_drop_bytes"] += u.nbytes
            elif self._kept(u.run, self.now):
                self.counters["hint_kept_drop_bytes"] += u.nbytes

    def _kept(self, run, now):
        """evict_hint: a chain of a session that showed a capped gap, idle long enough that the cap is near."""
        return run.long_idle and self._hint[1] <= now - run.last_use < self._dead_age()

    def _hint_key(self, k0):
        """LRU's sort key with evict_hint's classes in front: 0 dead or a one-request chain ended X s ago, 2 held
        back, 1 the rest (snapshots: 1)."""
        X, dead, single, now = self._hint[0], self._dead_age(), self.single_runs, self.now
        cls = lambda u: (1 if u.kind != "tail" else
                         0 if u.age > dead or (u.age > X and u.run in single) else
                         2 if self._kept(u.run, now) else 1)
        if self._ev is not None:  # (evict_value: the ordinary class by its return density first, evictvalue.py)
            dens = self._ev_density
            return lambda u: (c := cls(u), dens(u) if c == 1 else 0.0, k0(u))
        return lambda u: (cls(u), k0(u))

    def _not_held(self, runs, now):
        """The runs of an oldest-first list that evict_hint does not hold back, passing over at most HELD_PASS that it
        does (where runs it holds back lead a list, a scan stops there rather than walk them all)."""
        n = 0
        for r in runs:
            if not self._kept(r, now):
                yield r
                continue
            n += 1
            if n >= HELD_PASS:
                self.counters["hint_pass_cap"] += 1
                return

    def _hint_cands(self, tail, now, relevant, K, pr, src):
        """Candidates no scan of the oldest finds: one-request chains (_hint_singles), and with evict_value the oldest
        few of each length band (EvictValue._ev_cands)."""
        c = self._cands(self._hint_singles(now), tail, now, relevant, K, pr, src, None, ("hint", relevant))
        return c if self._ev is None else c + self._ev_cands(tail, now, relevant, pr, src)

    def _hint_singles(self, now):
        """One-request chains whose request ended over X s ago, oldest first: the scans of the oldest chains do not
        reach them. (The scan's own pre-check skips those without bytes where room is needed, and counts them toward
        its cutoff.)"""
        t = now - self._hint[0]
        for r in self.single_runs:
            if r.last_use >= t:
                return
            yield r
