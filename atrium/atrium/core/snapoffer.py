"""Superseded window snapshots a ctx GPU's process may drop on its own: the reclaimable room of its landing admission.

A superseded snapshot (a newer one further along its chain serves every resume it serves but the branches it holds;
not a fork point) is the cheapest unit to reclaim: the reclaim order takes it first. A location whose process declared
it (``snap_offers``) is offered its superseded snapshots nothing reads (``snap_offer``): not leased, not moving, not a
secondary candidate, with their slots known. The process counts an offered snapshot's pages as free when it admits a
landing and drops it, the moment a landing it admits on them needs its pages, without asking; it reports the drop
afterwards (``drop_local_snaps``, the lost-page semantics of the local reclaim). Until gone, an offered snapshot:
- is never moved (``Directory._targets_for`` gives it no target): a drop may take it, a demotion may not, so no move
  ever reads pages its process may let go;
- is read only once its process confirmed it: a plan that reads it names it in its lease (``secure_snap``), and the
  read waits until the process answered that it still holds the snapshot and took it out of its offer (``secured``:
  the snapshot is an ordinary one again, unless an offer listed it again since the question: then it stays offered).
  A process that dropped it first answers no, and the plan fails (the request computes, as a read of an offered copy
  that went);
- is left out of the offer while a lease or a move holds it (the answer to its securing is under way).
None of it runs at a location whose process did not declare it: its snapshots are never marked offered."""
from __future__ import annotations


class SnapOffers:
    """A mixin of ``Directory``: the offer of superseded snapshots (see the module)."""

    def snap_offers(self, location, on: bool) -> None:
        """Whether the process at ``location`` takes the offer of its superseded snapshots (its hello declared it)."""
        locs = self.__dict__.setdefault("_snap_offer_locs", set())
        if on:
            locs.add(location)
        else:
            locs.discard(location)

    def snap_offer(self, location, now=None):
        """The snapshots offered at ``location``, oldest use first: those offered before and still idle, and every
        superseded one nothing reads (marked offered here). [] where the process did not declare it."""
        if location not in self.__dict__.get("_snap_offer_locs", ()):
            return []
        if now is not None:
            self.now = now
        self.calls["snap_offer"] += 1
        st = self.ls[location]
        if st.lost:
            return []
        out = []
        for sn in st.snaps:
            if sn.busy() or sn.slots is None:
                continue  # (a read or a move holds it: its securing is under way, or it is not offered)
            if not sn.offered:
                if not sn.succ or self._fork_valued(sn):
                    continue
                self.counters["snap_offered"] += 1
            self.offer_gen += 1  # (each listing its own generation: the process offers it again once this arrives)
            sn.offered = self.offer_gen
            out.append(sn)
        return out

    def _snap_secure(self, lease) -> None:
        """``acquire``: a plan that reads an offered snapshot names it in its lease; the read waits for its process."""
        sn = lease.snap
        if sn is not None and sn.offered:
            lease.secure_snap, lease.secure_snap_gen = sn, sn.offered

    def _snap_secured(self, lease, location, ok: bool) -> None:
        """``secured``: the process at ``location`` answered for the lease's offered snapshot there: ok = it still holds
        it and took it out of its offer (an ordinary snapshot again; offered anew only by a later offer), unless an
        offer listed it since the question (its generation changed): the process answered before that offer reached
        it, so it holds it offered again, and so does the directory."""
        sn = lease.secure_snap
        if sn is None or sn.loc.loc is not location:
            return
        lease.secure_snap = None
        if not ok:
            self.counters["snap_secure_failed"] += 1
        elif sn.offered == lease.secure_snap_gen:
            sn.offered = 0
        elif sn.offered:
            self.counters["snap_secured_offer_renewed"] += 1

    def drop_local_snaps(self, location, slots, now=None):
        """The process at ``location`` released these window slots on its own: the snapshots there that name one go
        (reason "local"), so no lookup finds them, and so does a failed move's snapshot held for a lease that names one
        (drop_failed_snap). A process that takes the offer releases only offered ones (a landing took their pages): a
        slot of any other snapshot there holds that one anew (its page was taken again before the report), which stays.
        Returns the orders, none for ``location`` (its process let the pages go)."""
        if now is not None:
            self.now = now
        self.calls["drop_local_snaps"] += 1
        lost = {int(x) for x in slots}
        st = self.ls[location]
        held = location not in self.__dict__.get("_snap_offer_locs", ())
        drops = []
        for sn in [sn for sn in st.snaps if (held or sn.offered) and sn.slots is not None and
                   any(int(v) in lost for v in sn.slots)]:
            self._drop_snap(sn, "local", drops)
            self.counters["snap_local_drops"] += 1
        for sn in [sn for sn in self._dead_snaps if held and sn.loc is st and any(int(v) in lost for v in sn.slots)]:
            st.add_bytes(sn.nbytes, -1)  # (its pages went: no drop, whenever its last lease ends)
            del self._dead_snaps[sn]
        if drops:
            self.version += 1
        return [d for d in drops if d.loc is not location]
