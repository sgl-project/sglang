# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A P-tier hit stays in the pool (gen_land_tier with the chain tier and release_at_prefill).

A P's pick adopts its own tier's pages for a request (the core's tier_adopt takes their main copies out); at its
prefill end every member parks those pages again under their SIDs (adapters/sglang/tierrepark.py) and says so in a
TIER_REPARKED, before its prefill report. The leader's gives the core's entries their main copies back (core
tier_repark; the SIDs of blocks it cannot restore are dropped at the P: nothing names them). Once every member's is
in, their pages and hold labels are one member table, as a landed pull's (CtxTier._tier_members), and a gen lands that
prefix from them as from any P-tier copy: the P sends none of it, the gen writes none of it to its host.

Until that table is in, no reader is granted those SIDs (their former labels were their pull's), and a GEN_ADMIT of
the request waits for it: one that comes before the ctx's prefill report of a request that adopted pages waits for
that report (its TIER_REPARKED may still come), then for the table if one is coming. Nothing else waits.

A waiting GEN_ADMIT's delay is timed on the service's clock: one observation per GEN_ADMIT, once it waits no more,
from the ``now`` of its first wait to that of its final release, in ms (``gen_admit_repark_waits`` counts the waits: a
GEN_ADMIT that comes before the report waits twice, so the observations are at most as many):
``gen_admit_repark_wait_ms_count`` / ``_sum`` / ``_max``, log2 buckets ``gen_admit_repark_wait_ms_le_{1, 2, 4, ...,
1024}`` and ``_gt_1024``, and per decode location ``gen_admit_repark_wait_ms_at_<location name>_count`` / ``_sum`` /
``_max``; one over 50 ms is logged.
"""
import numpy as np

from atrium.core.types import gc_untrack
from atrium.service import protocol as P

from .tiermembers import index_members

_WAIT_LE = tuple(1 << i for i in range(11))  # (gen_admit_repark_wait_ms_le_{1 .. 1024})


def _sids(rows) -> np.ndarray:
    return np.concatenate([np.arange(s, s + n, dtype=np.int64) for _, s, n in rows])


class TierRepark:
    """Installed by CtxTier._tier_paths with the chain tier, gen_land_tier and release_at_prefill."""

    @staticmethod
    def install(svc):
        for fn in (TierRepark._on_tier_reparked, TierRepark._tier_repark_lead, TierRepark._ps_repark_wait,
                   TierRepark._on_prefill, TierRepark._repark_release, TierRepark._repark_waited):
            setattr(svc, fn.__name__, fn.__get__(svc))
        svc.tier_reparks = {}  # (location id, key) -> [{member name: TIER_REPARKED}, waiting GEN_ADMITs, request]
        svc.tier_repark_of = {}  # request -> its open group's (location id, key)
        svc.tier_repark_early = {}  # request -> GEN_ADMITs that came before its ctx's prefill report
        svc._repark_since = None  # (_repark_release: the released GEN_ADMIT's first wait, if it waits again)

    def _on_tier_reparked(self, name, msg, now, out):
        p = self.parts[name]
        if p.loc is None or not p.declares(P.CAP_TIER_CHAIN) or not self.core.states[p.loc.id].tier:
            self.counters["tier_reparked_foreign"] += 1
            return
        key = (p.loc.id, int(msg["key"]))
        g = self.tier_reparks.get(key)
        if g is None:
            if len(self.tier_reparks) > 4096:  # (groups a lost member left: nothing else ends them)
                self.tier_reparks = dict(list(self.tier_reparks.items())[-2048:])
            g = self.tier_reparks[key] = [{}, [], None]
            index = self.tier_page_index.get(p.loc.id, {})
            for s in _sids(msg["rows"]).tolist():  # (labelled by their pull: nobody reads them until their own table)
                index.pop(s, None)
        g[0][name] = msg
        if not p.instance or int(p.instance["member"]) == 0:
            self._tier_repark_lead(p, msg, key, g, now, out)
        group = self._group_of(p) or [p]
        if g[2] is None or any(m.name not in g[0] for m in group):
            return
        del self.tier_reparks[key]
        self.tier_repark_of.pop(g[2], None)
        dones = [g[0][m.name] for m in group]
        if all(d.get("hold") is not None and d.get("read_epoch") for d in dones):
            loc_id, first = key
            sids = _sids(dones[0]["rows"])
            tab = self.tier_pages.setdefault(loc_id, {})
            if len(tab) >= self._tier_prune_at:
                self._tier_prune(loc_id)
            tab[first] = np.stack([P.unpack(d["pages"]) for d in dones])
            slots = tuple(sids.tolist())
            gc_untrack(slots)
            self.tier_page_slots.setdefault(loc_id, {})[first] = slots
            index_members(self.tier_page_index.setdefault(loc_id, {}), sids, first)
            self.tier_labels.setdefault(loc_id, {})[first] = [
                (m.name, d["read_epoch"]["source_process"], int(d["read_epoch"]["export_epoch"]), *d["hold"])
                for m, d in zip(group, dones)]
            self.counters["tier_repark_groups"] += 1
            self.counters["tier_repark_group_blocks"] += len(sids)
        else:
            self.counters["tier_repark_groups_unlabelled"] += 1  # (a member without a hold slot: never read there)
        for gen, admit, t0 in g[1]:
            self._repark_release(gen, admit, t0, now, out)

    def _tier_repark_lead(self, p, msg, key, g, now, out):
        """The leader's TIER_REPARKED, before its prefill report: the core's entries get their P copies back."""
        rows = [tuple(map(int, x)) for x in msg["rows"]]
        r = self._ctx_req(p.name, msg["req"])
        if r is None:
            lost, g[2] = _sids(rows).tolist(), ""
        else:
            lost, g[2] = self.core.tier_repark(r.core_ref, p.loc, rows, now), r.ref
            self.tier_repark_of[r.ref] = key
        self.counters["tier_reparked_reqs"] += 1
        if lost:
            self.counters["tier_repark_dropped_blocks"] += len(lost)
            out.append((p.name, {"t": P.ORDERS, "moves": [], "drops": [{"kind": "fa", "slots": P.pack(lost)}]}))

    def _ps_repark_wait(self, r, name, msg) -> bool:
        """(_on_gen_admit) True: this GEN_ADMIT of request ``r`` waits for its reparked pages' table, or for its ctx's
        prefill report when its pick adopted pages and no TIER_REPARKED came yet."""
        g = self.tier_reparks.get(self.tier_repark_of.get(r.ref))
        if g is None and (r.prefilled or not self.core._adopted_at.get(r.core_ref)):
            return False
        # (a GEN_ADMIT released to wait again keeps its first wait's start: its release then records nothing yet)
        t0, self._repark_since = self._now if self._repark_since is None else self._repark_since, None
        if g is not None:
            g[1].append((name, msg, t0))
        else:
            if len(self.tier_repark_early) > 4096:  # (a ctx lost before its report: nothing else ends them)
                self.tier_repark_early = dict(list(self.tier_repark_early.items())[-2048:])
            self.tier_repark_early.setdefault(r.ref, []).append((name, msg, t0))
        self.counters["gen_admit_repark_waits"] += 1
        return True

    def _on_prefill(self, name, msg, now, out):
        type(self)._on_prefill(self, name, msg, now, out)
        for gen, admit, t0 in self.tier_repark_early.pop(msg["req"], ()):
            self._repark_release(gen, admit, t0, now, out)

    def _repark_release(self, gen, admit, t0, now, out):
        """``gen``'s GEN_ADMIT ``admit``, waiting since ``t0``, goes on: a wait of it again keeps ``t0``
        (_ps_repark_wait takes it); else its whole wait is one observation."""
        self._repark_since = t0
        try:
            self._on_gen_admit(gen, admit, now, out)
            done = self._repark_since is not None
        finally:
            self._repark_since = None
        if done:
            self._repark_waited(gen, admit, t0, now)

    def _repark_waited(self, gen, admit, t0, now):
        """``gen``'s GEN_ADMIT ``admit``, waiting since ``t0``, waits no more at ``now``: its counters (above)."""
        ms, c, p = (now - t0) * 1e3, self.counters, self.parts.get(gen)
        at = p.loc.name if p is not None and p.loc is not None else gen
        for k in ("gen_admit_repark_wait_ms", f"gen_admit_repark_wait_ms_at_{at}"):
            c[f"{k}_count"] += 1
            c[f"{k}_sum"] += ms
            c[f"{k}_max"] = max(c[f"{k}_max"], ms)
        le = next((b for b in _WAIT_LE if ms <= b), None)
        c["gen_admit_repark_wait_ms_gt_1024" if le is None else f"gen_admit_repark_wait_ms_le_{le}"] += 1
        if ms > 50:
            print(f"[atrium-svc] GEN_ADMIT {admit['req']} at {at} waited {ms:.1f} ms for its re-park", flush=True)
