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
"""Local reclaim, the service's part: what a rank holds offered. A rank takes the units an unoffer names out of its
offer (facts._secure sends it, facts._secure_done settles its answer); the service sends an offer only when it differs
from the last one sent (membership._offer, _snap_offer, _offer_changes). After an ok answer the memo of the last offers
sent to that rank is forgotten, so its next offer goes out even if unchanged. The time that units the rank took out
stay offered in the core, with no offer of their kind sent to it since, is counted (stale_offer_unit_s). A mixin of
``AtriumService`` (service.py keeps the state: offer_sent, offer_units, offer_taken)."""

__all__ = ["RankOffers"]


class RankOffers:
    """The memo of what each rank holds offered, kept true across its unoffers' answers (for ``AtriumService``)."""

    def _unoffer_sent(self, g, runs, win) -> None:
        """facts._secure asked rank g (ORDERS unoffer): it takes the units named out of its offer; whether an offer of
        their kind goes to it before its answer is told by offer_taken (_offer_went, _secured)."""
        self.counters["secures_sent"] += 1
        if runs:
            self.offer_taken.setdefault((g.name, "fa"), None)
        if win:
            self.offer_taken.setdefault((g.name, "snap"), None)

    def _secured(self, lease, g, ok) -> None:
        """facts._secure_done: the core settles g's answer. Ok: g took the units named out of its offer, so the last
        offers sent to it are forgotten (ctx_hold: those runs' units) and the next listing goes out even if unchanged.
        Named units the core still offers there after the answer (listed again since the question, or a lease released
        meanwhile: Directory.secured) are stale until an offer of their kind goes to g, if none went since the
        question."""
        got, sn = lease.secure.get(g.loc), lease.secure_snap
        sv = self.core.snap_view(sn)
        win = sv is not None and sv.loc is g.loc
        self.core.secured(lease, g.loc, ok)
        if not ok:
            return
        units = self.offer_units.get(g.name) if got and self._ctx_hold(g) else None
        for r in got[1] if units else ():
            units.pop(2 * int(self.core.run_id(r)), None)
        if got and g.name in self.offer_sent:
            self.offer_sent[g.name] = None
        sent = self.__dict__.get("snap_offer_sent") if win else None
        if sent and g.name in sent:
            sent[g.name] = None
        fa, snap = self.core.offer_listed(g.loc, got[1]) if got else 0, int(win and self.core.snap_offered(sn))
        for kind, n in (("fa", fa), ("snap", snap)):
            if n and (g.name, kind) in self.offer_taken:
                was = self.offer_taken[(g.name, kind)]
                if was is not None:
                    self.counters["stale_offer_unit_s"] += (self._now - was[0]) * was[1]
                self.offer_taken[(g.name, kind)] = (self._now, n + (was[1] if was else 0))

    def _offer_went(self, name, kind, now, changes=False) -> None:
        """membership: an offer of `kind` ("fa" / "snap") went to rank `name`: it holds offered what the core lists, so
        the stale time of units it had taken out ends. A list of changes (ctx_hold) carries a unit an unoffer took out
        only once _secured forgot it: before that it leaves offer_taken as it is."""
        self.counters["offers_sent" if kind == "fa" else "snap_offers_sent"] += 1
        was = self.offer_taken.get((name, kind)) if self.offer_taken else None
        if was is None and changes:
            return
        self.offer_taken.pop((name, kind), None)
        if was is not None:
            self.counters["stale_offer_unit_s"] += (now - was[0]) * was[1]
