# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Selected native pick handoff: one prepared mapping and one immutable receipt per attempt.

Source preparation runs on the pool thread. A batch retains its exact receipt through QUIET independently of the
native descriptor arrays. Nothing here selects a startup implementation or changes the ordinary pick classes.
"""

from .chainlanding import Landing
from .chainadopt import outside
from .chainplan import prepare
from .chainprepared import Picks as EarlyPicks, Prepared
from .nativepost import AtPicks
from .peerhandles import keep_sources
from .rankpick import bound_age


class Plan(Prepared):
    """Main's prepared tuple ABI, plus compact recovery metadata made in the same source pass."""
    __slots__ = ()

    def __new__(cls, poster, plan, own_location):
        mapping = prepare(plan, own_location)
        bundle = Prepared(poster, plan, owned=mapping.owned, sources=mapping.sources)
        return tuple.__new__(cls, (*bundle[:4], (*bundle[4], mapping), *bundle[5:]))

    mapping = property(lambda self: self[4][6])


def _receipt(picks, rid, prepared):
    """Before native publication: detach small recovery/receipt facts from the last descriptor consumer."""
    k = picks.indices[rid]
    plan = prepared.plan
    if plan is not None:
        picks.b.chain_landing.bind(k, plan.receipt._replace(ref=picks.b.refs[k][1]))
        _, dev, n, *_ = picks.jobs[rid]
        picks.b.chain_ordinary[k] = (dev, n, prepared.mapping.ordinary_ranges)
    return k


def _fixed(picks, rid, prepared):
    """A PLAN cannot add an own row after this pick's engine allocation; no local copy is posted later."""
    if prepared.plan is None or not prepared.mapping.owned[0]:
        return prepared
    marker, dev, n, *_ = picks.jobs[rid]
    missing = []
    for source in prepared.plan.sources:
        if source.loc != picks.core.rank.loc:
            continue
        bad = outside(marker, source.tier_ranges, dev, dev + n)
        if bad is None:
            bad = tuple(source.tier_ranges)  # actual submission without the required engine claim
        missing.extend(bad)
    if not missing:
        return prepared
    counts = picks.core.rank.counters
    counts["tier_local_after_submit"] += 1
    counts["tier_local_after_submit_blocks"] += sum(n for _, _, n in missing)
    # A protocol violation is not a late local copy. The existing short-grant path fails this request alone.
    return picks.core.poster.short


def _late(picks, rid, prepared):
    core, b = picks.core, picks.b
    poster = core.poster
    if prepared is None:
        prepared = poster.short
    elif (drains := poster.mover._draining_peers) and not drains.isdisjoint(prepared[5]):
        prepared = poster.short  # (pool thread, the drains' owner: names resolved at the PLAN, nicdrain.py)
    k = _receipt(picks, rid, prepared)
    prepared = _fixed(picks, rid, prepared)
    _, dev, n, ids, *_ = picks.jobs[rid]
    bundle = prepared.bundle
    grants = b.grants
    grants.append(bundle)
    keep_sources(b.group, (r[1] for r in bundle[6]))
    try:
        taken = poster.lib.ap_grant_prepared_chain(b.mailbox.ctypes.data, k, prepared.ptr,
                                                  ids.ptr, dev, n) == 0
    except BaseException:
        grants.pop()
        b.chain_landing.accepted(k, False)
        raise
    # The call may have released the GIL through completion. Claim receipt ownership before diagnostics can raise.
    b.chain_landing.accepted(k, taken)
    if not taken:
        grants.pop()
    ok = prepared.resume_pages >= dev + n and prepared.slot[1] >= 0
    core.gstats["pick_granted" if ok and taken else "pick_short_late" if taken else "pick_too_late"] += 1
    if ok and taken and core.check is not None:
        core.check.planned(core._reads({rid: (prepared.plan, dev, n, ids)}, lambda x: x))
    return taken, ok


def _init(picks, core, b, jobs):
    picks.indices = {rid: k for k, rid in enumerate(jobs)}
    b.chain_landing = Landing(core.rank, b.refs)
    b.chain_ordinary = [(dev, n, ()) for _, dev, n, *_ in jobs.values()]


class LatePicks(AtPicks):
    """The non-EARLY c2 form, using pool-prepared sources and the same existing late-PLAN deadline."""
    def __init__(self, core, b, jobs):
        super().__init__(core, b, jobs)
        _init(self, core, b, jobs)

    late = _late


class Picks(EarlyPicks):
    """The EARLY binder retains its per-batch call; only selected receipt/recovery metadata outlives its job."""
    def __init__(self, core, b, jobs):
        super().__init__(core, b, jobs)
        _init(self, core, b, jobs)

    def pend(self):
        box = super().pend()
        if box is None:
            return None
        # The binder consumes early replies in jobs order and returns only their bundles. Missing replies stay
        # pending and obtain their receipt in _late. No latest-ref PLAN lookup is used at completion.
        early = iter(enumerate(self.b.grants))
        for k, rid in enumerate(self.jobs):
            if box[k + 1, 0] == 7:
                index, prepared = next(early)
                _receipt(self, rid, prepared)
                fixed = _fixed(self, rid, prepared)
                if fixed is not prepared:
                    box[k + 1, 1] = fixed.ptr
                    self.b.grants[index] = fixed
        return box

    late = _late


class AdvisedPicks(Picks):
    """read_at_pick: each pick binds the prepared plan of its ADVICE (or READVICE), keyed by its request, with no PLAN
    owed and none waited for; a pick with none here fails alone at once (the short plan), so no row stays late."""

    def at_start(self, rid, ref, n):
        return super().at_start(rid, ref[0] if type(ref) is tuple else ref, n)

    def prepared(self, rank):
        """(the plans this batch binds, keyed by request: each its ADMIT's at stage 0, else this stage's last ADVICE's;
        none owed). Counted pick_advised / pick_unadvised and each bound plan's age (rankpick.bound_age)."""
        advised, bound, c, plans = rank._advised, rank._advised_bound, rank.counters, {}
        for _, ref in self.pending:
            plan, b = advised.pop(ref, None), bound.pop(ref, None) if bound else None
            plans[ref] = plan = plan if b is None else b
            c["pick_advised" if plan is not None else "pick_unadvised"] += 1
            if plan is not None:
                bound_age(c, plan)
        return plans, set()


def early_picks(core, b, jobs):
    """NativeTierCore's EARLY batch picks: its ADVICE's plans with read_at_pick (READY's word), else its PLANs'."""
    return (AdvisedPicks if core.rank.read_at_pick else Picks)(core, b, jobs)


def submitted(picks, taken):
    """After the initial native submit returns; early replies are read only if that submit took the batch."""
    if isinstance(picks, Picks):
        for k in tuple(picks.b.chain_landing.pending):
            picks.b.chain_landing.accepted(k, taken)


def ordinary_prefix(ranges, dev, n):
    """Failure path only: contiguous ordinary bytes within this pick, with no source/page remapping."""
    top, pos = dev + n, dev
    for a, b in ranges:
        if b <= pos:
            continue
        if a > pos:
            break
        pos = min(top, b)
        if pos == top:
            break
    return pos
