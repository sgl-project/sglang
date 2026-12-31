# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compact local SID descriptors, resolved exactly once when native picks a request."""
import dataclasses

from .linker import READY, LinkerCore
from .tierstate import TierSource
from .tierruns import segments


def sid_ranges(pages, a=0):
    """Pool-thread PLAN decode: immutable logical/SID extents, still valid when a source is sliced later."""
    out = []
    for sid, n in segments(pages).tolist():
        out.append((a, sid, n))
        a += n
    return tuple(out)



@dataclasses.dataclass
class LocalSource(TierSource):
    source_generation: object = None


class PickCore:
    """Availability-only queued lookups; materialization and ownership begin at load/pick."""

    def lookup(self, rid: str, tail_pages: int, window_pages: int = 0) -> int:
        """Restorable pages of the tail after the device prefix (identical on every stage). With ``groups``: q alone,
        when FA, the same-q window snapshot of the last min(``window_pages``, n) pages (what SGLang loads) and the
        device prefix's own window (the rest) cover it."""
        dev = self.dev_pages.pop(rid, 0)
        n, plan = 0, None
        if self.lead:
            if rid in self.used:
                self.stats["lookup_reused"] += 1  # a re-queued request recomputes: its sources are no longer leased
            elif self.rank.exec_plan_state(rid) == READY:
                plan = self.rank.exec_plan(rid)
                if plan is not None and self.reads:
                    n = max(0, min(int(plan.resume_pages) - dev, tail_pages))
                    m = self.tier.cut(plan, dev, n)
                    if m < n:  # the pages past the first one no source covers are computed, not read
                        self.stats["plan_gap_cut"] += 1
                        self.stats["plan_gap_pages"] += n - m
                        n = m
                    if self.groups is not None and n and (dev + n != int(plan.resume_pages)
                                                          or plan.window(dev + n, min(window_pages, n)) is None):
                        n = 0  # (no snapshot ends short of q; never a partial window)
                        self.stats["window_cut"] += 1
            # the plan goes to every stage even with nothing of it to read (the server's own tree covers it): a stage
            # reports a plan it holds at its release, and the lease ends with the last stage's report
            self.relay.put(rid, "l", (n, dev, plan))
        else:
            found, val = self.relay.take(rid, "l")
            if not found:
                self._complain("pp_missing_lookup", "no stage-0 lookup verdict for %s; no hit", rid)
            else:
                n, dev0, plan = val
                if dev0 != dev or n > tail_pages:
                    # stage 0 saw another device prefix / tail: the stages have diverged
                    self._complain("pp_lookup_mismatch", "%s stage-0 lookup dev=%d n=%d, here dev=%d tail=%d",
                                   rid, dev0, n, dev, tail_pages)
                if plan is not None:
                    self.rank.exec_attach_plan(rid, plan)
        self.stats["lookups"] += 1
        if n:
            self.planned[rid] = (plan, dev, n) if self.groups is None else (plan, dev, n, min(window_pages, n))
            self.stats["lookup_hits"] += 1
            self.stats["lookup_hit_pages"] += n
        else:
            self.planned.pop(rid, None)
            if plan is not None:
                self.stats["lookup_covered"] += 1  # a plan with nothing to read past the device prefix
        return n

    def load(self, rid: str, slots, window_slots=None) -> bool:
        if not LinkerCore.load(self, rid, slots, window_slots):
            return False
        plan, dev, n = self.queued[rid][:3]
        got = self.tier.resolve(rid, plan, dev, n)
        if got is None:  # source was reclaimed between availability lookup and actual pick
            del self.queued[rid]
            self.stats["loads"] -= 1
            self.stats["load_pages"] -= n
            self.tier.stats["tier_read_replanned"] += 1
            self.rank.exec_landed(rid, False)
            return False
        return True
