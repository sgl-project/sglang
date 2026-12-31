"""The drop order by session (PolicyConfig.evict_session, kind lru): a unit goes by the return density the directory
measures for the sessions whose last prompt still needs it, and what no session's last prompt needs goes first.

Sessions come from the prompts alone, no client id: a prompt that holds the whole last prompt of a session is its next
turn, and so is one that keeps at least KEEP of the last prompt of a session at rest (an agent rewrites the end of its
prompt), whatever is still resident of it: were a return counted only where the chain was kept, a class that loses its
chains would read as one that does not come back, and lose more. Any other prompt starts a session, a child when it
shares blocks with a chain resident here. A prompt that only keeps KEEP may as well be another conversation from the
same context: what it leaves of the last prompt rests on as a session of its own (``_es_left``), in classes of their
own, so that the returns measured there tell the two apart.

A session is anchored where its last prompt ends (``run``, ``at``: the run and the last block resident of it), moves
there with each prompt, and moves up as tails are dropped. A run's tail so splits at the anchors: what lies past the
last one was left behind (the session's prompt left the chain before it, or its next prompt went on elsewhere) and has
no use known, whatever the use of the chain before it; the rest is worth its best session at its end.

Each request's end opens an idle episode of its session's class: child or not (or LEFT), children (none yet, none
running, some running: this one follows the episode as they start and end), turns (log2), the last gap (log4 s),
how long the answer took from the hand-off to the decode GPU (log4 s), the prompt's length (log2 blocks). A new
session's parent is the one whose prompt last used the run it leaves. Per class and age bin the table counts the
returns and the seconds sessions spent idle there (the sessions in that bin times the time, so an episode still
open counts as far as it came); a class with few episodes leans on the class without its last feature, PRIOR
episodes' worth, up to all sessions. A session's level is the best density ahead, max over later bins of returns /
idle seconds: the hits a byte kept from that age still earns per second; with evict_session_cost times what
computing a block of its last prompt again costs (Session.cost). Without a table every level is 0 and the order is
the sessions' LRU. No constant is a workload's.

A prompt that leaves its queue unadmitted (``probe_left``) puts its session back to rest with the prompt it had; one
that is admitted is the session its probe found.

A session's level changes only at a prompt's arrival or end (its own, or a child's), at its age's next bin edge
(``_es_due``, a heap) and with a rebuild of the table (in the tick, every REFRESH episodes), each O(log n), and marks
the units ranked by it."""
from __future__ import annotations

import heapq
import math

import numpy as np

from .evictvalue import EDGES, LEVELS, ZERO, band

#: idle age (s) at which a session counts as not coming back and is forgotten
RESOLVE_S = 1000.0
#: episodes in all before the table is read; episodes between two rebuilds; episodes after which counts are halved
MIN_RESOLVED, REFRESH, HALF_LIFE = 200, 256, 16384
#: episodes' worth of the wider class a class's own counts are added to
PRIOR = 50.0
#: share of a session's last prompt that its next one keeps when it leaves it before its end
KEEP = 0.9
#: level of a session with a prompt on its way or running
HOT = 1e3
#: the class (in place of child or not) of what an edit, or a second conversation, left of a session's last prompt
LEFT = 2
NBINS = len(EDGES) - 1


class Session:
    __slots__ = ("child", "parent", "had", "busy", "up", "turns", "gap", "began", "end", "last", "t", "cls", "k",
                 "level", "cost", "run", "at", "gone", "snaps", "req", "wait", "due")

    def __init__(self, child, parent=None):
        self.child, self.turns, self.gap = child, 0, None
        self.parent, self.had, self.busy = parent, False, 0  # whether it ever had a child, its children running now
        self.up = False  # counted in its parent's `busy`
        self.began = None  # when its running request was handed to a decode GPU
        self.end = self.last = None  # its last prompt: its blocks, their _ends
        self.t = 0.0  # when its last request ended
        self.cls = self.k = None  # its episode's class and age bin (k None: a prompt is on its way, or forgotten)
        self.level, self.cost = HOT, 0  # (cost: its blocks' recompute cost in LEVELS per factor of two, _es_cost)
        self.run, self.at = None, 0  # where its last prompt ends here: the run, the end of what is resident
        self.gone = None  # nothing resident: its chain's first key (EvictSession._es_gone)
        self.snaps = {}  # the P tier's units its last prompt needs (their policy snapshots)
        self.req = None  # the request that runs its prompt
        self.wait = None  # its prompt is queued: (its probe's name, its last key; the end, last, turns, gap it had)
        self.due = 0


class ReturnTable:
    """Return density by class and idle age: per class (a row) and age bin its returns, its idle seconds and its
    sessions at rest there. The classes and their prefixes are the nodes of a tree; a level is read per node."""

    def __init__(self):
        self.rows, self.cells = {}, []  # class -> its row; row -> its sessions at rest by age bin
        self.read = []  # row -> its level by age bin, as last read
        self.ret, self.idle, self.n, self.since = (np.zeros((64, NBINS)) for _ in range(4))
        self.done = np.zeros(64)  # episodes ended
        self.node, self.up, self.deep = {(): 0}, [0], [[0]]  # class or prefix -> node -> its wider class; by length
        self.at = []  # row -> its node
        self.levels = np.zeros((0, NBINS))  # node -> its level by age bin
        self.ready = False
        self.refresh = self.half = 0  # episodes since the last rebuild, the last halving

    def _row(self, cls):
        """A new class's row: until the next rebuild it is read as the widest class known around it."""
        got = np.zeros(NBINS)
        for i in range(len(cls) + 1):
            k = self.node.get(cls[:i])
            if k is None:
                k = self.node[cls[:i]] = len(self.up)
                self.up.append(self.node[cls[:i - 1]])
                if i == len(self.deep):
                    self.deep.append([])
                self.deep[i].append(k)
            elif k < len(self.levels):
                got = self.levels[k]
        i = self.rows[cls] = len(self.cells)
        self.cells.append([{} for _ in range(NBINS)])
        self.read.append(got.tolist())
        self.at.append(k)
        if i == len(self.done):
            self.ret, self.idle, self.n, self.since, self.done = (
                np.concatenate([x, np.zeros_like(x)]) for x in (self.ret, self.idle, self.n, self.since, self.done))
        return i

    def _book(self, i, k, now, d):
        self.idle[i, k] += self.n[i, k] * max(now - self.since[i, k], 0.0)
        self.since[i, k] = now
        self.n[i, k] += d

    def enter(self, s, k, now):
        i = self.rows.get(s.cls)
        if i is None:
            i = self._row(s.cls)
        self._book(i, k, now, 1.0)
        self.cells[i][k][s] = None
        s.k, s.level = k, _worth(self.read[i][k], s)

    def leave(self, s, now, resolved=None):
        """`s` leaves its bin; `resolved`: its episode ended, by a return (True) or without one (False)."""
        i, k = self.rows[s.cls], s.k
        self._book(i, k, now, -1.0)
        del self.cells[i][k][s]
        s.k = None
        if resolved is not None:
            self.done[i] += 1.0
            self.ret[i, k] += resolved
            self.refresh += 1
            self.half += 1

    def rebuild(self, now):
        """The levels anew from the counts so far. Returns the sessions whose level moved."""
        m, self.refresh = len(self.cells), 0
        self.idle[:m] += self.n[:m] * np.maximum(now - self.since[:m], 0.0)
        self.since[:m] = now
        if self.half >= HALF_LIFE:
            self.half = 0
            for x in (self.ret, self.idle, self.done):
                x *= 0.5
        if self.done.sum() < MIN_RESOLVED:
            return []
        r, x, n = np.zeros((len(self.up), NBINS)), np.zeros((len(self.up), NBINS)), np.zeros(len(self.up))
        r[self.at], x[self.at], n[self.at] = self.ret[:m], self.idle[:m], self.done[:m]
        up = np.array(self.up)
        for ids in self.deep[:0:-1]:
            for v in (r, x, n):
                np.add.at(v, up[ids], v[ids])
        for ids in self.deep[1:]:  # (the wider class first: it leans on its own wider one already)
            w = up[ids]
            f = PRIOR / n[w]
            r[ids] += f[:, None] * r[w]
            x[ids] += f[:, None] * x[w]
            n[ids] += PRIOR
        self.levels, self.ready = _ahead(r, x), True
        was, read = np.array(self.read), self.levels[self.at]
        self.read = read.tolist()
        moved = []
        for i, k in np.argwhere((was != read) & (self.n[:m] > 0)).tolist():
            cell, level = self.cells[i][k], self.read[i][k]
            for s in cell:
                s.level = _worth(level, s)
            moved += cell
        return moved


def _kept(n):
    """The blocks of a prompt of `n` that its session's next one keeps at least."""
    return math.ceil(KEEP * n)


def _ends(keys):
    """The keys (each names its whole prefix) that tell a prompt which holds all of prompt `keys`, or KEEP of it."""
    return keys[-1], keys[_kept(len(keys)) - 1]


def _worth(level, s):
    return level + s.cost if level > ZERO else level


def _ahead(r, x):
    """Per row, by age bin k: the level of the max over j >= k of returns over idle seconds in bins k..j."""
    cr, cx, best = np.cumsum(r, 1), np.cumsum(x, 1), np.zeros_like(r)
    for k in range(r.shape[1]):
        num, den = cr[:, k:], cx[:, k:]
        if k:
            num, den = num - cr[:, k - 1:k], den - cx[:, k - 1:k]
        best[:, k] = np.divide(num, den, out=np.zeros_like(num), where=den > 0).max(1)
    return np.where(best > 0, np.floor(np.log2(np.where(best > 0, best, 1.0)) * LEVELS), ZERO)


class EvictSession:
    """A mixin of ``Directory``. Off: ``_es`` is None and nothing of it runs."""

    def _init_sessions(self):
        self._es = None
        if not self.pc.evict_session:
            return
        if self.pc.kind != "lru":
            raise ValueError("evict_session needs kind 'lru' (it replaces LRU's order)")
        if self.pc.host_pool and self.pc.host_pool_order != "value":
            raise ValueError("evict_session needs host_pool_order 'value': the other orders take the best of each "
                             "list's oldest units, which are not this order's lowest")
        self._es, self._es_cost = ReturnTable(), self.pc.evict_session_cost
        self._es_due, self._es_n = [], 0  # heap of (time, n, session): a bin edge, or the end of its memory
        self._es_gone = {}  # a chain's first key -> the sessions of it with nothing resident
        self._es_wait = {}  # a queued prompt's probe -> its session
        self._es_queued = {}  # a queued prompt's last key -> its session

    # ------------------------------------------------------------------ prompts
    def _es_find(self, keys, m):
        """The session whose next prompt `keys` is (`m`: the blocks of it in the index), and whether that prompt leaves
        its last one before the end."""
        def held(sessions):
            return max((s for s in sessions if s.end <= n and keys[s.end - 1] == s.last[0]), key=lambda s: s.end,
                       default=None)

        n, r0, near = len(keys), self.index[keys[m - 1]] if m else None, []
        r = r0
        while r is not None:
            if r.ses:
                if (s := held(r.ses)) is not None:
                    return s, False
                near += r.ses
            r = r.parent
        gone = self._es_gone.get(keys[0], ())
        if (s := held(gone)) is not None:
            return s, False
        near += gone
        for c in r0.children if m else ():
            if c.pos0 == m and c.ses:
                near += c.ses
        return max((s for s in near if s.k is not None and s.cls[0] != LEFT and (k := _kept(s.end)) <= n
                    and keys[k - 1] == s.last[1]), key=lambda s: s.t, default=None), True

    def _es_left(self, s, first):
        """The prompt that takes over session `s`, at rest, leaves its last prompt before the end: that prompt rests on
        as a session of its own (an agent's edit does not come back for it, a second conversation's first one does)."""
        x, k = Session(s.child, s.parent), s.k
        x.had, x.turns, x.gap, x.t, x.end, x.last, x.cost = s.had, s.turns, s.gap, s.t, s.end, s.last, s.cost
        x.cls = LEFT, *s.cls[1:]
        self._es.enter(x, k, self.now)
        self._es_file(x, x.t + EDGES[k + 1])
        self._es_anchor(x, s.run, s.at, first)
        for snap in s.snaps:
            x.snaps[snap] = snap.ses[x] = None
        self.counters["session_left"] += 1

    def _es_arrive(self, plan, keys, rq=None, probe=None):
        """Prompt `keys` arrived (its probe's credit, `probe`: its name) or was admitted as request `rq`, with `plan`
        its lookup: its session's episode ends, and what the prompt found here is kept until its request ended."""
        if not keys:
            return
        now, n, last = self.now, len(keys), _ends(keys)
        self._es_sync(now)
        m = self._match(keys, n)  # (not the plan's: a pick looks up only what its engine still reads, often nothing)
        s, left = self._es_queued.get(keys[-1]) if rq is not None else None, False  # (its probe's, whatever ran since)
        if s is None:
            s, left = self._es_find(keys, m)
        if s is not None and left:
            self._es_left(s, keys[0])
        had = (None,) * 4 if s is None or left else (s.end, s.last, s.turns, s.gap)
        if s is None:
            s = Session(m > 0, self.index[keys[m - 1]].by if m else None)
            self.counters["session_new_child" if s.child else "session_new"] += 1
        elif s.k is not None:
            s.gap = now - s.t
            self._es.leave(s, now, True)
            self.counters["session_returns"] += 1
        if s.wait is not None and (rq is not None or probe is not None):
            had = s.wait[2:]  # (the prompt queued before was admitted, or this one took its place)
            self._es_unwait(s)
        old, s.snaps = s.snaps, {}
        if s.end != n or s.last != last:
            s.turns += 1
            s.end, s.last = n, last
        else:  # (the prompt its probe announced: what the probe found stays)
            s.snaps.update(old)
        if rq is not None:
            rq.ses, s.req, s.began = s, rq, None
        elif probe is not None:
            s.wait = probe, keys[-1], *had
            self._es_wait[probe] = self._es_queued[keys[-1]] = s
        s.level = HOT
        self._es_child(s, True)
        self._es_file(s, now + RESOLVE_S)
        run = r = self.index[keys[m - 1]] if m else None
        while r is not None:
            r.by, r = s, r.parent
        self._es_anchor(s, run, m, keys[0])
        tier = self._tier_entries if self._tier else ()
        s.snaps.update((r.policy[0], None) for r, _, _, _ in plan._segs if r in tier)
        for snap in old:
            if snap not in s.snaps and snap.ses.pop(s, 0) is None:
                self._es_snap(snap)
        for snap in s.snaps:
            snap.ses[s] = None
        self._es_ranked(s)

    def _es_landed(self, rq):
        if rq.ses is not None:
            rq.ses.began = self.now

    def _es_finished(self, rq, run, m):
        """Request `rq` ended on `run` at block `m` (None, 0: nothing of its prompt is resident): an idle episode."""
        s, keys, now = rq.ses, rq.keys, self.now
        if s is None or s.req is not rq:  # (a later prompt of the session came since)
            return
        self._es_sync(now)
        n, (turns, last) = len(keys), (s.turns, s.gap) if s.wait is None else s.wait[4:]
        gap = 0 if last is None else 1 + min(max(int(last), 1).bit_length() - 1 >> 1, 4)
        took = 0 if s.began is None else min(int(now - s.began).bit_length() + 1 >> 1, 3)
        s.cls = s.child, s.had + (s.busy > 0), min(turns.bit_length(), 4), gap, took, band(n)
        if self._es_cost:  # (dropped tail first and back as a whole: the mean over the prompt)
            s.cost = round(LEVELS * math.log2(self.cfg.cost_ms(0, n) / n))
        s.req = None
        if s.wait is not None:  # (its next prompt is queued already: an episode of no length)
            s.gap, s.wait = 0.0, (*s.wait[:2], n, _ends(keys), turns, last)
            return
        s.end, s.last, s.t = n, _ends(keys), now
        self._es_rest(s, now)
        self._es_anchor(s, run, m, keys[0])
        while run is not None and run.by is None:  # (runs its own prompt made)
            run.by, run = s, run.parent
        self._es_ranked(s)

    def _es_rest(self, s, now):
        self._es.enter(s, 0, now)
        self._es_child(s, False)
        self._es_file(s, now + EDGES[1])

    def _es_ended(self, rq):
        """Request `rq` ended without its finish (its location was lost)."""
        if self._es is not None and rq.keys:
            m = self._match(rq.keys, len(rq.keys))
            self._es_finished(rq, self.index[rq.keys[m - 1]] if m else None, m)

    def probe_left(self, probe):
        """The prompt credited under the name `probe` left its queue unadmitted: its session goes on with the prompt it
        had, at rest from now unless that one still runs; one that had none is forgotten. O(log n)."""
        s = self._es_wait.get(probe) if self._es is not None else None
        if s is None:
            return
        _, _, end, last, s.turns, s.gap = s.wait
        self._es_unwait(s)
        if end is None:
            s.due = 0
            return self._es_forget(s)
        s.end, s.last = end, last
        if s.req is None:
            s.t = self.now
            s.cls = s.child, s.had + (s.busy > 0), *s.cls[2:]
            self._es_rest(s, self.now)
            self._es_ranked(s)

    def _es_unwait(self, s):
        """`s`'s queued prompt is no longer queued."""
        del self._es_wait[s.wait[0]]
        if self._es_queued.get(s.wait[1]) is s:
            del self._es_queued[s.wait[1]]
        s.wait = None

    def _es_child(self, s, up):
        """Session `s` runs from now on, or no more: its parent's class follows."""
        p = s.parent
        if s.up == up or p is None:
            return
        s.up, p.had = up, True
        p.busy += 1 if up else -1
        cls = p.cls
        if p.k is not None and cls[1] != 1 + (p.busy > 0):
            k, was = p.k, p.level
            self._es.leave(p, self.now)
            p.cls = cls[0], 1 + (p.busy > 0), *cls[2:]
            self._es.enter(p, k, self.now)
            if p.level != was:
                self._es_ranked(p)

    # ------------------------------------------------------------------ anchors
    def _es_anchor(self, s, run, at, first):
        old = s.run
        if old is run and s.at == at and run is not None:
            return
        self._es_unanchor(s)
        s.run, s.at = run, at
        if run is None:
            s.gone = first
            self._es_gone.setdefault(first, {})[s] = None
            return
        if run.ses is None:
            run.ses = {}
        run.ses[s] = None
        self._es_mark(run)

    def _es_unanchor(self, s):
        run, s.run = s.run, None
        if run is not None:
            del run.ses[s]
            self._es_mark(run)
        elif s.gone is not None:
            left = self._es_gone[s.gone]
            del left[s]
            if not left:
                del self._es_gone[s.gone]
            s.gone = None

    def _es_dropped(self, run, u0, gone):
        """`gone`: the keys just dropped from the end of `run`, from block `u0`: its sessions keep what is left."""
        if not run.ses:
            return
        if run.keys:
            for s in run.ses:
                s.at = min(s.at, u0)
            return
        ses, run.ses, p = run.ses, None, run.parent
        for s in ses:
            s.run, s.at = p, run.pos0
            if p is None:
                s.gone = gone[0]
        if p is None:
            self._es_gone.setdefault(gone[0], {}).update(ses)
        else:
            p.ses = {**(p.ses or {}), **ses}

    def _es_cut(self, run, cut, end):
        """The start of `run`'s tail [cut, end) under its sessions: past the last anchor before its end."""
        return max((s.at for s in run.ses if cut < s.at < end), default=cut)

    # ------------------------------------------------------------------ time
    def _es_file(self, s, t):
        self._es_n = s.due = self._es_n + 1
        heapq.heappush(self._es_due, (t, s.due, s))

    def _es_sync(self, now):
        """The bin edges sessions passed by `now`; one past the last edge, or with a prompt on its way RESOLVE_S long,
        is forgotten."""
        due, tab = self._es_due, self._es
        while due and due[0][0] <= now:
            t, n, s = heapq.heappop(due)
            if s.due != n:
                continue
            k, was = s.k, s.level
            if k is None or k + 1 == NBINS:
                if k is not None:
                    tab.leave(s, t, False)
                    self.counters["session_unreturned"] += 1
                self._es_forget(s)
                continue
            tab.leave(s, t)
            tab.enter(s, k + 1, t)
            self._es_file(s, s.t + EDGES[k + 2])
            if s.level != was:
                self._es_ranked(s)

    def _es_forget(self, s):
        self._es_child(s, False)
        s.parent = None  # (a chain of forgotten parents is not kept)
        self._es_unanchor(s)
        if s.wait is not None:
            self._es_unwait(s)
        for snap in s.snaps:
            if snap.ses.pop(s, 0) is None:
                self._es_snap(snap)
        s.snaps = {}

    def _es_tick(self, now):
        self._es_sync(now)
        if self._es.refresh >= REFRESH:
            for s in self._es.rebuild(now):
                self._es_ranked(s)
            self.counters["session_rebuilds"] += 1

    # ------------------------------------------------------------------ the order
    def _es_rank(self, ses, use):
        """(0, 0, last use) when no session needs it; else (1, the best session's level, when it last ended)."""
        best = max(((s.level, s.t) for s in ses), default=None)
        return (0, 0.0, use) if best is None else (1, *best)

    def _es_key(self, k0):
        """LRU's sort key by session: superseded snapshots, tails left behind, then the rest by level and age."""
        end = self._view.end

        def key(u):
            run, use = u.run if u.run is not None else u.snap.run, u.v
            if u.kind == "tail":
                e = end(run)
                return self._es_rank([s for s in run.ses or () if s.at >= e], use)
            return (1, ZERO, use) if k0(u)[0] else (-1, 0.0, use)
        return key

    def _es_mark(self, run):
        self._cmark.add(run)  # (its tail's start moved: eligible.py)
        self._es_run(run)

    def _es_ranked(self, s):
        if s.run is not None and s.at >= s.run.end:
            self._es_run(s.run)
        for snap in s.snaps:
            self._es_snap(snap)

    def _es_run(self, run):
        """`run`'s rank may have changed (PoolValue: its heaps)."""

    def _es_snap(self, snap):
        """The rank of the P tier's entries of policy snapshot `snap` may have changed (TierChain: its rank index)."""

    def _es_count_drop(self, u):
        """Tail u is dropped for capacity: its bytes by what the order knew of it."""
        c, level, _ = self._es_rank([s for s in u.run.ses or () if s.at >= u.run.end], 0.0)
        what = "left_behind" if not c else "no_return" if level == ZERO else "hot" if level == HOT else "ranked"
        self.counters[f"session_drop_bytes_{what}"] += u.nbytes
