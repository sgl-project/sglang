"""The prefill HBM as the last tier (PolicyConfig.ctx_victim_tier, with ctx_pool).

Only exact permanent host victims may use a landing already granted by a prefill process. Their host slots are
released with the ordinary drop; source reuse cancels a pending rescue before the writer receives those slots.
Landed copies live in a detached index and are offered to the process's own LRU. Idle, pace and in-flight settings
only decide whether a victim can be rescued now: no caller waits and no grant selects another victim.
"""
from __future__ import annotations

from itertools import repeat

from .config import CTX, GPU, HOST


def _by_id(st):
    return st.loc.id


class CtxTier:
    """A mixin of ``Directory``: the tier's locations, the runs' homes, a host unit's target and room there, and the
    copies parked there by slot."""

    def _init_tier(self):
        if self.pc.ctx_tier_evict and not (self.pc.ctx_pool and self.pc.ctx_victim_tier and self.pc.ctx_tier_chain):
            raise ValueError("ctx_tier_evict needs ctx_pool, ctx_victim_tier and ctx_tier_chain")
        if self.pc.ctx_tier_chain and not self.pc.ctx_tier_evict:
            raise ValueError("ctx_tier_chain needs ctx_tier_evict")
        if self.pc.ctx_tier_spread and not self.pc.ctx_tier_chain:
            raise ValueError("ctx_tier_spread needs ctx_tier_chain")
        pc = self.pc
        for name, on in (("gen_land_tier", pc.gen_land_tier), ("tier_kept_held", pc.tier_kept_held),
                         ("tier_kept_lru", pc.tier_kept_lru), ("tier_advice_touch", pc.tier_advice_touch),
                         ("tier_second_first", pc.tier_second_first)):
            if on and not pc.ctx_tier_evict:
                raise ValueError(f"{name} needs ctx_tier_evict")
        self._tier = bool(self.pc.ctx_pool and self.pc.ctx_victim_tier)
        if self._tier:
            self._tier_entries = {}
            self._tier_index = {}
            self._tier_pending = {}
            # detached entry -> {request or lease naming it: None}, and back (TierRescue._tier_hold)
            self._tier_holders, self._tier_holds = {}, {}
            self._tier_ids = iter(range(1 << 62, 1 << 63))
        self._tier_left = None  # why _tier_instead last left a tail to its drop (None: no host bytes, or no tier)
        self._tier_sids = {}  # tier location -> {slot of an offered copy there: its run} (drop_local's runs)
        self._drain = tuple(self.pc.ctx_tier_drain) if self._tier and self.pc.ctx_tier_drain else (0.0, 0.0)
        self._grant = self._tier and bool(self.pc.ctx_tier_grant)
        self._no_wait = self._tier and bool(self.pc.ctx_tier_no_wait)
        self._own = None  # (ctx_tier_no_wait) the host whose own watermark the room being made is for (_own_room)
        for st in self.states:
            if self._tier and st.loc.kind == GPU and st.loc.role == CTX:
                st.tier, st.pool_cap, st.accept_reserve = True, 0.0, 0.0
                st.tier_pace = float(self.pc.ctx_tier_pace)
                self._tier_sids[st] = {}
        if self._tier:
            self._targets = {st: [t for t in ts if not t.tier] for st, ts in self._targets.items()}
            self.reads_cached = False

    @staticmethod
    def _tier_home(r, st):
        """A request at tier location st resumed through run r: st is the home of r and of its ancestors."""
        while r is not None:
            r.home = st
            r = r.parent

    def _tier_targets(self, st, u, ts):
        """The special tier is never an ordinary demotion target."""
        return [t for t in ts if not t.tier]

    def _tier_pick(self, r, nbytes, held=(), hosts=(), started=None):
        """(tier location, None) that nbytes of run r's host copies move into, or (None, why not): its home while it
        has room (_tier_why). With ctx_tier_peers any tier location with room: one in `held` (holding part of r's chain
        already) first, then the home (ctx_tier_home), then the one with the most free bytes above its low watermark.
        (ctx_tier_grant) Without a landing the first location that would take it is asked for one by `hosts`."""
        h = r.home if r.home is not None and not r.home.lost else None
        if not self.pc.ctx_tier_peers:
            why = "no_home" if h is None else self._tier_why(h, nbytes, r.last_use, started)
            if why == "ask":
                self._tier_ask(h, nbytes, hosts)
            return (None, why) if why else (h, None)
        first = list(held) + ([h] if h is not None and self.pc.ctx_tier_home and h not in held else [])
        why, best, room, ask = "no_home" if h is None else "home_full", None, 0.0, None
        for t in first:
            w = self._tier_why(t, nbytes, r.last_use, started)
            if w is None:
                return t, None
            why, ask = w, ask or (t if w == "ask" else None)
        for t in self._tier_sids:
            if t.lost or t in first:
                continue
            w = self._tier_why(t, nbytes, r.last_use, started)
            if w is not None:
                why, ask = w, ask or (t if w == "ask" else None)
                continue
            f, c = t.free()
            if best is None or f - t.low_free(c) > room:
                best, room = t, f - t.low_free(c)
        if best is None and ask is not None:
            self._tier_ask(ask, nbytes, hosts)
        return (best, None) if best is not None else (None, why)

    def _tier_why(self, t, nbytes, lu, started=None):
        """Ready credit, configured idle/pace and in-flight limits must permit this victim now.

        All extents of one selected victim share its start state, so a multi-extent unit may go together. A refused
        victim stays an ordinary drop; it never waits for a prior pull, a pace deadline or a new landing.
        """
        inflight, next_at = (t.tier_inflight, t.tier_next) if started is None else started[t]
        if self.pc.ctx_tier_idle and inflight:
            self.counters["tier_idle_inflight"] += 1
            return "inflight"
        if t.tier_pace and self.now < next_at:
            self.counters["tier_idle_paced"] += 1
            return "paced"
        if inflight and t.tier_inflight + nbytes > self.pc.ctx_tier_inflight:
            return "inflight"
        return None if t.tier_grant >= self._tier_blocks(t, nbytes) else "ask"

    def _tier_landed(self, mv, t):
        """Move mv into tier location t completed: the idle main copies it made there are offered (its process may drop
        them on its own: drop_local), listed by slot. A generation of their own: an answer to a question asked before
        they landed leaves them offered (`secured`)."""
        r, ix = mv.run, self._tier_sids[t]
        for c in r.ext:
            if c.loc is t and c.main and not c.offered and not c.pins and c.a >= mv.a and c.b <= mv.b:
                c.offered = True
                self.offer_gen += 1
                t.offer_runs[r] = self.offer_gen
                if c.slots is not None:
                    ix.update(zip(map(int, c.slots), repeat(r)))
                self.counters["tier_parked_blocks"] += c.b - c.a

    def _tier_forget(self, r, c):
        """Offered copy c of run r at a tier location is gone (out of r.ext already): its slots, and r's offer there
        once nothing of r is offered there."""
        t = c.loc
        ix = self._tier_sids[t]
        for v in c.slots if c.slots is not None else ():
            ix.pop(int(v), None)
        if not any(x.offered and x.loc is t for x in r.ext):
            t.offer_runs.pop(r, None)

    def _tier_runs(self, location, lost):
        """drop_local: the runs of the reported slots at a tier location (None elsewhere: every offered run)."""
        ix = self._tier_sids.get(self.ls[location])
        if ix is None:
            return None
        self.counters["tier_local_drop_blocks"] += len(lost)
        return list(dict.fromkeys(ix[v] for v in lost if v in ix))

    @staticmethod
    def _tier_blocks(t, nbytes):
        return round(nbytes / t.fa_bytes(1))

    def _tier_ask(self, t, nbytes, hosts):
        """(ctx_tier_grant) A unit of nbytes at `hosts` asks tier location t for a landing (tier_wants)."""
        t.tier_want = max(t.tier_want, self._tier_blocks(t, nbytes))
        t.tier_askers.update(hosts)

    def _apart(self, t):
        """(ctx_tier_no_wait) A move into t counts in its source's tier_out, not its outgoing (LocState.out)."""
        return self._no_wait and t.tier

    def _own_room(self, st, need, p, hard):
        """Make ordinary watermark room; every selected victim releases its source slots immediately."""
        return self._make_room(st, need, pools={p}, hard=hard)

    def tier_wants(self):
        """(ctx_tier_grant) [(tier location state, blocks)]: the locations a unit asked for a landing since their
        last ASK (tier_asked), with the largest unit's blocks."""
        return [(st, st.tier_want) for st in self._tier_sids if st.tier_want and not st.lost]

    @staticmethod
    def tier_asked(st):
        """(ctx_tier_grant) The service sent tier location st its ASK: what asked is forgotten, the askers kept."""
        st.tier_want = 0

    def tier_granted(self, location, nblocks, now):
        """Publish ready landing credit. Only a later permanent capacity drop can consume it."""
        self.now = now
        t = self.ls[location]
        t.tier_grant += int(nblocks)
        t.tier_askers.clear()
        self.counters["tier_grant_blocks"] += nblocks
        return []

    def tier_inflight(self):
        """{tier location name: bytes of the moves into it not ended} (the service's stats)."""
        return {st.loc.name: st.tier_inflight for st in self._tier_sids}


def enable_tier(directory):
    """Install the tier paths once at construction; tier-off calls keep Directory's original methods. With metrics on,
    the calls they time (core_hooks.time_calls) are timed again around the methods installed here."""
    from .tierpolicy import TierPolicy
    from .tierrequests import TierRequests
    from .tierrescue import TierRescue
    from .tiercheck import TierCheck

    mx = directory._mx
    if mx is not None:  # (put back the methods time_calls wrapped: it wraps the methods installed here below)
        for name in mx._TIMED:
            if name in vars(directory):
                setattr(directory, name, vars(directory)[name].__wrapped__)
    for cls in (CtxTier, TierPolicy, TierRequests, TierRescue, TierCheck):
        for name, method in vars(cls).items():
            if isinstance(method, staticmethod):
                setattr(directory, name, method.__func__)
            elif callable(method):
                setattr(directory, name, method.__get__(directory, type(directory)))
    if directory.pc.ctx_tier_chain:
        from .tierchain import TierChain, TierSpread
        from .tierevict import TierEvict
        from .tierevictcheck import TierEvictCheck
        from .tierevictstats import TierEvictStats
        from .tierland import TierLand
        from .tierlent import TierKeptHeld, TierLent
        from .tierrequeue import TierRequeue

        pc = directory.pc
        lent = pc.gen_land_tier or pc.tier_kept_held
        for cls in ((TierChain, TierEvict, TierEvictStats, TierEvictCheck) + ((TierLent,) if lent else ())
                    + ((TierLand,) if pc.gen_land_tier else ()) + ((TierKeptHeld,) if pc.tier_kept_held else ())
                    + ((TierSpread,) if pc.ctx_tier_spread else ())
                    + ((TierRequeue,) if pc.ctx_tier_evict and pc.ctx_tier_requeue_refused else ())):
            for name, method in vars(cls).items():
                if isinstance(method, staticmethod):
                    setattr(directory, name, method.__func__)
                elif callable(method):
                    setattr(directory, name, method.__get__(directory, type(directory)))
        directory._init_chain()
        directory._init_evict()
        if lent:
            directory._init_lent()
        if pc.gen_land_tier:
            directory._init_land()
        if pc.ctx_tier_evict and pc.ctx_tier_requeue_refused:
            directory._init_requeue()
    if mx is not None:
        mx.time_calls()
