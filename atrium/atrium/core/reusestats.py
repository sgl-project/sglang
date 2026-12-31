"""Policy pieces that do not touch directory state: the online reuse-age statistics (ReuseStats), the fork-point
hazard (ForkStats) and the reuse predictor (ReusePredictor). The value function is the directory's (Directory._p
and the unit valuations)."""
import bisect
import collections
import math

import numpy as np


class ReuseStats:
    """Online histogram of observed reuse ages (ages of the prefix at lookups that hit).

    p_reuse(age) = S(age) = share of observed reuse ages > age, for age <= H (H = configured quantile of the observed
    ages); units older than H get the floor (still kept, valued floor x cost / bytes like the others).
    Before `reuse_min_samples` observations every unit gets 1 (no information: the value policy is then
    density-weighted, the order between ages is LRU's)."""

    def __init__(self, pcfg):
        self.edges = np.asarray(pcfg.age_bins, float)
        self.cnt = np.zeros(len(self.edges) + 1)
        self.q = pcfg.reuse_quantile
        self.floor = pcfg.floor if pcfg.floor is not None else 1.0 - pcfg.reuse_quantile
        self.min_n = pcfg.reuse_min_samples
        self.n = 0
        self._dirty = 0
        self._surv = None
        self.H = float("inf")
        # snapshot hits: on superseded snapshots vs all
        self.snap_hits = 0
        self.snap_hits_sup = 0
        self.fixed_sup = pcfg.superseded_weight

    def observe(self, age):
        self.cnt[bisect.bisect_right(self.edges, age)] += 1
        self.n += 1
        self._dirty += 1
        if self._surv is None or self._dirty >= max(64, self.n // 50):
            self._refresh()

    def _refresh(self):
        self._dirty = 0
        if self.n < self.min_n:
            self._surv = None
            self.H = float("inf")
            return
        c = np.cumsum(self.cnt)
        tot = c[-1]
        # S at the upper edge of bin k: share of ages beyond that edge
        self._surv = np.maximum(1.0 - c / tot, 0.0)
        k = int(np.searchsorted(c, self.q * tot))
        self.H = float(self.edges[min(k, len(self.edges) - 1)])

    def p_reuse(self, age):
        if self._surv is None:
            return 1.0
        if age > self.H:
            return self.floor
        k = bisect.bisect_right(self.edges, age)
        # interpolate inside the bin: survival at the lower edge (k-1) and upper edge (k)
        s_hi = self._surv[k]
        s_lo = self._surv[k - 1] if k > 0 else 1.0
        if 0 < k < len(self.edges):
            lo, hi = self.edges[k - 1], self.edges[k]
            w = (age - lo) / (hi - lo) if hi > lo else 1.0
            s = s_lo + (s_hi - s_lo) * w
        else:
            s = s_hi
        return max(s, self.floor)

    def observe_snapshot(self, superseded):
        self.snap_hits += 1
        self.snap_hits_sup += bool(superseded)

    def superseded_weight(self, n_sup, n_all):
        """Hit rate of a superseded snapshot relative to a leaf snapshot: (hits_sup / n_sup) / (hits_leaf / n_leaf),
        with the current populations standing in for the time-averaged ones. Smoothed, clipped to [floor, 1]."""
        if self.fixed_sup is not None:
            return self.fixed_sup
        n_leaf = max(n_all - n_sup, 1)
        hs, hl = self.snap_hits_sup + 0.5, self.snap_hits - self.snap_hits_sup + 0.5
        w = (hs / max(n_sup, 1)) / (hl / n_leaf)
        return min(1.0, max(self.floor, w))


class ForkStats:
    """Learned hazard of fork points: P(next use | k uses) from the uses fork snapshots reach, and the survival
    of the gap between consecutive uses; both start from the workload's priors (PolicyConfig fork_*: pseudo-counts),
    which are unset while fork snapshots are off.

    value(k, idle) = P(another use | k uses, no use for `idle` s) = p s / (1 - p + p s), p = P(next | k),
    s = S_gap(idle)."""

    def __init__(self, pcfg):
        self.prior = tuple(pcfg.fork_prior)
        self.w = pcfg.fork_prior_weight
        self.reached = [0.0] * (len(self.prior) + 2)  # reached[k]: fork points that got k uses (k >= 1; last = >= 4)
        self.cont = [0.0] * (len(self.prior) + 2)  # cont[k]: of those, how many got a (k+1)-th use
        # gap survival: prior 1 / (1 + (t / m)^a) with S(p90) = 0.1; empirical histogram blended in
        m, p90 = pcfg.fork_gap_median_s, pcfg.fork_gap_p90_s
        self.m = m
        self.a = math.log(9.0) / math.log(max(p90 / m, 1.0001)) if m and p90 else None  # (None: priors unset)
        self.edges = np.asarray(pcfg.age_bins, float)
        self.gcnt = np.zeros(len(self.edges) + 1)
        self.gn = 0
        self._gs = None
        self._dirty = 0
        self.created = 0
        self.uses = 0

    def _k(self, k):
        return min(max(k, 1), len(self.prior))

    def p_next(self, k):
        i = self._k(k)
        return (self.cont[i] + self.w * self.prior[i - 1]) / (self.reached[i] + self.w)

    def on_create(self):
        self.created += 1
        self.reached[1] += 1

    def on_use(self, k, gap):
        """A fork point with k uses so far got another one after `gap` s."""
        self.uses += 1
        i = self._k(k)
        self.cont[i] += 1
        self.reached[self._k(k + 1)] += 1  # (the last class is ">= 4": one more trial of the same class)
        self.gcnt[bisect.bisect_right(self.edges, gap)] += 1
        self.gn += 1
        self._dirty += 1
        if self._gs is None or self._dirty >= max(32, self.gn // 50):
            self._dirty = 0
            c = np.cumsum(self.gcnt)
            self._gs = np.maximum(1.0 - c / c[-1], 0.0)

    def s_gap(self, t):
        prior = 1.0 / (1.0 + (max(t, 0.0) / self.m) ** self.a)
        if self._gs is None:
            return prior
        k = bisect.bisect_right(self.edges, t)
        emp = self._gs[k - 1] if k > 0 else 1.0
        n = self.gn
        return (self.w * prior + n * emp) / (self.w + n)

    def value(self, k, idle):
        p = self.p_next(k)
        s = self.s_gap(idle)
        return p * s / max(1.0 - p + p * s, 1e-9)


class ReusePredictor:
    """Online P(a run is resumed through again) from engine-visible signals (`reuse_model="predict"`).

    Features of a run at decision time (all visible to an engine; no client internals):
      - session idle: seconds since the last activity anywhere in the run's lineage (the subtree under its topmost
        ancestor that starts after the shared head), bucketed against the 300 s idle-cap structure;
      - whether the session moved on without this run (the run itself idle > `stale_s` longer than its session:
        superseded tail / a branch left behind);
      - session turn index (requests that resumed through the lineage root);
      - chain length (prompt tokens up to the run's end, and whether it is near `max_context_tokens`);
      - response length (max_tokens of the request that last ended on the run);
      - system-prompt class of the chain (the caller's `meta["cls"]`, default the chain's first key);
      - cold one-shot (created by a cold request, never resumed since); has forks.
    Model: two online logistic regressions on one-hot buckets (P(used again within `label_s`), P(used within 60 s)),
    trained by SGD when an observation's label resolves. Observations: every `census_s`, `census_k` random runs are
    recorded with their features; a later acquire whose matched path passes through the run (or a lookup whose first
    missing block is the run's first block, after it was dropped) is a positive; no such use within `label_s` is a
    negative. Until `min_resolved` labels have resolved, `ready` is False (the caller keeps its survival model)."""

    IDLE = (5.0, 30.0, 60.0, 120.0, 240.0, 300.0, 330.0, 600.0)
    TURNS = (1, 3, 10)
    LEN = (50000, 150000)
    MT = (200, 1000)

    def __init__(self, pcfg, tokens_per_block):
        import random

        self.tpb = int(tokens_per_block)
        self.stale_s = 30.0  # a census observation older than this is not a fresh one (s)
        self.label_s = float(pcfg.predict_label_s)
        self.census_s = float(pcfg.predict_census_s)
        self.census_k = int(pcfg.predict_census_k)
        self.min_resolved = int(pcfg.predict_min_resolved)
        self.lr = 0.05  # SGD step of the logistic weights
        self.l2 = 1e-4  # their L2 penalty
        self.max_ctx = float(pcfg.max_context_tokens)
        self.inter = bool(pcfg.predict_interactions)
        self.rng = random.Random(1)
        self.w = {}  # feature -> weight (P used again)
        self.w60 = {}  # feature -> weight (P used within 60 s)
        self.b = 0.0
        self.b60 = -1.0
        self.pending = {}  # first key of a sampled run -> [(t, features)]
        self.queue = collections.deque()  # (t, key, features) in time order, for negatives
        self.next_census = -math.inf
        self.resolved = 0
        self.pos = 0
        self.ready = False
        self.cls_ids = {}  # class value -> small id (bounded)

    # ------------------------------------------------------------------ features
    @staticmethod
    def lineage_root(run):
        r = run
        while r.parent is not None and r.parent.pos0 > 0:
            r = r.parent
        return r

    def features(self, run, now):
        L = self.lineage_root(run)
        s_idle = now - L.last_use
        own = now - run.last_use
        f = ["i%d" % bisect.bisect_right(self.IDLE, s_idle)]
        stale = own - s_idle > self.stale_s
        if stale:
            f.append("stale")
            f.append("stale_i%d" % bisect.bisect_right(self.IDLE, own))
        f.append("t%d" % bisect.bisect_right(self.TURNS, L.turns))
        tok = run.end * self.tpb
        f.append("near_max" if tok > 0.8 * self.max_ctx else "l%d" % bisect.bisect_right(self.LEN, tok))
        f.append("mt%d" % (bisect.bisect_right(self.MT, run.mt) if run.mt else 9))
        c = self.cls_ids.get(run.cls)
        if c is None:
            c = self.cls_ids[run.cls] = len(self.cls_ids) if len(self.cls_ids) < 64 else 63
        f.append("c%d" % c)
        if run.cold:
            f.append("cold")
        if run.children:
            f.append("fork")
        # interactions with the session idle bucket (the dominant signal)
        f.append(f.__getitem__(0) + ("_s" if stale else "") + ("_c" if run.cold else ""))
        if self.inter:  # idle x system-prompt class, idle x turns, idle x chain length
            i0 = f[0]
            f.append(i0 + "_c%d" % c)
            f.append(i0 + "_t%d" % bisect.bisect_right(self.TURNS, L.turns))
            f.append(i0 + "_l%d" % bisect.bisect_right(self.LEN, tok))
        return f

    @staticmethod
    def _sig(x):
        if x >= 0:
            return 1.0 / (1.0 + math.exp(-x))
        e = math.exp(x)
        return e / (1.0 + e)

    def p(self, run, now, feats=None):
        f = feats or self.features(run, now)
        return self._sig(self.b + sum(self.w.get(k, 0.0) for k in f))

    def p60(self, run, now, feats=None):
        f = feats or self.features(run, now)
        return self._sig(self.b60 + sum(self.w60.get(k, 0.0) for k in f))

    # ------------------------------------------------------------------ learning
    def census(self, now, runs_list):
        """Every census_s: record census_k random runs (features now); resolve observations older than label_s."""
        if now < self.next_census:
            return
        self.next_census = now + self.census_s
        if runs_list:
            for r in self.rng.sample(runs_list, min(self.census_k, len(runs_list))):
                if not r.keys:
                    continue
                f = self.features(r, now)
                k = r.keys[0]
                self.pending.setdefault(k, []).append((now, f))
                self.queue.append((now, k, f))
        q = self.queue
        while q and now - q[0][0] > self.label_s:
            t, k, f = q.popleft()
            lst = self.pending.get(k)
            if lst is None:
                continue  # resolved positive already
            for i, (t2, f2) in enumerate(lst):
                if t2 == t and f2 is f:
                    del lst[i]
                    self._train(f, 0.0, 0.0)
                    break
            if not lst:
                del self.pending[k]

    def used(self, key, now):
        """A request resumed through the block with this first key (or wanted it after it was dropped)."""
        lst = self.pending.pop(key, None)
        if not lst:
            return
        for t, f in lst:
            self._train(f, 1.0, 1.0 if now - t <= 60.0 else 0.0)

    def _train(self, f, y, y60):
        self.resolved += 1
        self.pos += y
        lr, l2 = self.lr, self.l2
        for w, b_attr, yy in ((self.w, "b", y), (self.w60, "b60", y60)):
            b = getattr(self, b_attr)
            pr = self._sig(b + sum(w.get(k, 0.0) for k in f))
            g = pr - yy
            setattr(self, b_attr, b - lr * g)
            for k in f:
                w[k] = w.get(k, 0.0) * (1.0 - lr * l2) - lr * g
        if not self.ready and self.resolved >= self.min_resolved:
            self.ready = True
