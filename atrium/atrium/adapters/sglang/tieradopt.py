# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scheduler-owned handover of completed tier pages to an engine allocation transaction.

This helper is not a startup selector. The engine must call it before allocating destinations, retain the receipt,
and own every returned page through its ordinary abort/release path. No physical page is freed here.
"""
from dataclasses import dataclass

import numpy as np


_EMPTY = np.empty(0, np.int64)
_EMPTY.flags.writeable = False


@dataclass(frozen=True)
class AdoptionReceipt:
    attempt: object
    member: object
    owner: object
    source_process: object
    logical_a: int
    logical_b: int
    accepted: tuple
    pages: np.ndarray
    failed: bool
    read_into = False  # (adopted pages hold their bytes: no read goes into them)


class TierAdopter:
    """One stage's fixed identity; queued advice never calls this helper or owns pages."""
    def __init__(self, tier, member, owner, source_process):
        self.tier, self.member, self.owner, self.source_process = tier, member, owner, source_process
        for key in ("adopted_pages", "adopt_claim_failed", "follower_adopt_failed"):
            tier.stats.setdefault(key, 0)

    def _receipt(self, attempt, a, b, accepted=(), pages=_EMPTY, failed=False):
        return AdoptionReceipt(attempt, self.member, self.owner, self.source_process, a, b,
                               tuple(accepted), pages, failed)

    def _failed(self, required):
        self.tier.stats["adopt_claim_failed"] += 1
        if required:
            self.tier.stats["follower_adopt_failed"] += 1

    def present_end(self, hint, logical_a, logical_b):
        """The first position in [a, b) whose hinted pair this stage no longer holds (b: none missing); reads only.
        Stage 0's match ends its hit there: its claim finds every pair unless a reclaim comes between the two."""
        if (hint.member, hint.owner, hint.source_process) != (self.member, self.owner, self.source_process):
            return next((max(a, logical_a) for a, _, n in hint.ranges if a < logical_b and a + n > logical_a),
                        logical_b)
        return self.tier.parked.prefix(hint.ranges, logical_a, logical_b)

    def claim(self, attempt, hint, logical_a, logical_b, required=False):
        """Claim present hinted pairs; a required claim missing any pair also fails the request.

        Hints contain ordered, disjoint logical/SID ranges supplied by the decoder. A required follower mismatch
        still hands over valid pages: the engine allocates only the missing rows and retains the chosen shape.
        Successful retirement invalidates old reader labels but sends no physical drop to another stage.
        """
        if (hint["member"], hint["owner"], hint["source_process"]) != (
                self.member, self.owner, self.source_process):
            self._failed(required)
            return self._receipt(attempt, logical_a, logical_b, failed=required)
        parked, accepted, wanted, found = self.tier.parked, [], 0, 0
        for a, sid, n in hint["ranges"]:
            lo, hi = max(a, logical_a), min(a + n, logical_b)
            if hi <= lo:
                continue
            sid, n = sid + lo - a, hi - lo
            wanted += n
            for run in parked.native.span(parked.index, sid, n):
                first, end = max(sid, run.s0), min(sid + n, run.s0 + run.n)
                pos, count = lo + first - sid, end - first
                found += count
                if accepted and accepted[-1][0] + accepted[-1][2] == pos and accepted[-1][1] + accepted[-1][2] == first:
                    a0, s0, n0 = accepted[-1]
                    accepted[-1] = (a0, s0, n0 + count)
                else:
                    accepted.append((pos, first, count))
        if found != wanted:
            self._failed(required)
        failed = required and found != wanted
        if not accepted:
            return self._receipt(attempt, logical_a, logical_b, failed=failed)
        ranges = [(sid, n) for _, sid, n in accepted]
        pages = self.tier._retire(np.asarray(ranges, np.int64))
        self.tier.stats["adopted_pages"] += found
        pages.flags.writeable = False
        return self._receipt(attempt, logical_a, logical_b, accepted, pages, failed=failed)
