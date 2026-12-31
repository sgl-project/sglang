"""d_yield (CAP_D_YIELD): a gen rank whose engine takes any resting page back on its own is hinted every block it holds,
in the order its engine should take them, as changes (core yield_changes: an index of the location that follows the
runs the directory changed); what it took comes back as a local drop (core drop_yielded). The hints order what the
rank takes, never whether it may. A block a request is about to read goes last: from the ADVICE that answers its
arrival's probe (core yield_read) until its pick (whose lease reads it until its LANDED, void or end), its leaving the
queue unadmitted, a new ADVICE, or its ctx's loss (``_unadvise``). A block a read is moving (an open lease, or a
gen-landing grant from its GEN_PLAN until it settles) is in flight too: the rank's admission of a request waits for
such a block rather than take it; its decode growth may take it, last of all.

A reclaim protects a read only by moving the generation of the hold it takes pages from, before it frees any of them;
so the fact is taken only where every read of the rank's pages is granted under those holds and checked by its reader
after its data: under validated reads (``--validate-export-epoch``), or at a counted location (epochs.py "Counted
reads": a gen alone at its location that retracts, exports an epoch and hold slots and declares no read pins; there
every load, a plan's or a gen landing's, a finished request's copy too, carries its holds). Elsewhere the service
refuses the fact at the hello (said once, counted ``d_yield_refused``): the rank is an ordinary decode rank, and its
READY carries no "d_yield", so its cache stays off.

A rank that also declares CAP_D_YIELD_READ_END (``ATRIUM_D_YIELD_READ_END``) learns a read's end as soon as the service
does: once a run's last read in flight ended (a lease's release: its reader's LANDED, void, end or time-out; a
gen-landing grant's settle), the rank is offered its changes at once (``_yield_ends``, after the message or tick that
ended it: one ORDERS per rank per message, none when nothing it was told changed) rather than at its next FREE. Its own
landing's read of its own pool it counts itself, from its post to its end (adapters/sglang/genland.py), so its grant
puts only what it reads elsewhere in flight (core yield_grant_read ``own``)."""
from __future__ import annotations

import numpy as np

from . import protocol as P
from .records import Participant


class YieldOffers:
    _yread_ends = False  # (a READY took d_yield for a rank that declares CAP_D_YIELD_READ_END: _yield_ends runs)

    def _on_hello(self, name, msg, now, out):
        caps = msg.get("capabilities") or {}
        if caps.get(P.CAP_D_YIELD) and not self.validate_epoch and not self._counted_hello(name, msg):
            msg = dict(msg, capabilities={k: v for k, v in caps.items() if k != P.CAP_D_YIELD})
            self.counters["d_yield_refused"] += 1
            if self.counters["d_yield_refused"] == 1:
                print(f"[atrium-svc] d_yield refused for {name} (and any later such rank): this service runs without "
                      f"--validate-export-epoch and does not count this rank's reads (it declares read pins, lacks "
                      f"hold slots or an export epoch, or shares its location), so no read checks the holds a reclaim "
                      f"moves: an ordinary decode rank", flush=True)
        return super()._on_hello(name, msg, now, out)

    def _counted_hello(self, name, msg) -> bool:
        """Whether the gen saying hello ``msg`` is read under the post-read counter: before the build, whether the build
        will read it so (_counted_gen); after it, whether its location is read so (a restarted rank keeps its own)."""
        old = self.parts.get(name) if self.core is not None else None
        if old is not None:
            return old.loc in self._counted_locs
        p = Participant(msg)
        return self._counted_gen(p, int(p.instance["members"]) if p.instance else 1)

    def _gen_rest(self, p) -> dict:
        self.__dict__.setdefault("yield_sent", {}).pop(p.name, None)  # (a rank that is (again) ready holds no offer)
        if p.d_yield and not self._yread_ends and p.declares(P.CAP_D_YIELD_READ_END):
            self._yread_ends = True
            self.core.yield_read_ends()  # (the core keeps the locations whose read in flight ended from now on)
        rest = super()._gen_rest(p)
        return dict(rest, d_yield=True) if p.d_yield else rest

    def _yield_offer(self, p, now, out) -> None:
        """ORDERS "yield_offer" = {"drop": ids of the units gone, "ids" / "cls" / "lens" of the units new or whose
        slots changed, "slots": theirs, in block order; "kid" / "kcl" / "kat": (id, class, key) of the units whose
        class or key is new or changed; "v": the rank's offer count since its READY, from 1; "reset": the first since
        then, which replaces whatever hints it holds}. A unit: a run's copies there with pages (id 2 x the run's id for
        its main copies, + 1 for its other copies: secondary, pinned, read or moving); class 4 x in flight + 2 x reader
        + lone (lone 0: its blocks have another copy; reader 1: a queued ADVICE or an open lease reads it; in flight 1:
        an open lease or a gen-landing grant reads it, never an ADVICE alone); key: the run's last use. Sent when it
        changed: O(the runs changed, used or read since the last one)."""
        sent = self.__dict__.setdefault("yield_sent", {})
        v = sent.get(p.name, 0)
        full, units, places, gone = self.core.yield_changes(p.loc, p.name, now, full=not v)
        if not (full or units or places or gone):
            return
        v = sent[p.name] = v + 1
        msg = {"drop": gone, "ids": [u for u, _, _ in units], "cls": [c for _, c, _ in units],
               "lens": P.pack([len(sl) for _, _, sl in units]), "slots": P.pack([s for _, _, sl in units for s in sl]),
               "kid": P.pack([u for u, _, _ in places]), "kcl": P.pack([c for _, c, _ in places]),
               "kat": P.pack([t for _, _, t in places], np.float64), "v": v}
        if full:
            msg["reset"] = 1
        self.counters["yield_offers_sent"] += 1
        self.counters["yield_units_added"] += len(units)
        self.counters["yield_units_dropped"] += len(gone)
        self.counters["yield_units_placed"] += len(places)
        out.append((p.name, {"t": P.ORDERS, "yield_offer": msg}))

    def _yield_ends(self, now, out) -> None:
        """READ_END: each rank that declares it at a location where a run's last read in flight ended is offered its
        changes now (``yield_read_end_offers``)."""
        for loc in self.core.yield_read_ends():
            p = self.by_loc.get(loc.id)
            if p is not None and p.d_yield and not p.lost and p.declares(P.CAP_D_YIELD_READ_END):
                n = len(out)
                self._yield_offer(p, now, out)
                if len(out) > n:
                    self.counters["yield_read_end_offers"] += 1

    def _unadvise(self, key) -> None:
        """Queued request ``key``'s ADVICE no longer stands (it left the queue unadmitted, or its ctx was lost): its
        probe goes, and with it its read of what it was advised (a pick ends it in LateLeases._probed)."""
        self.probes.pop(key, None)
        if self.core is not None:
            self.core.probe_left(key)  # (evict_session)
            if self.core.yields_watched:
                self.core.yield_unread(key)
