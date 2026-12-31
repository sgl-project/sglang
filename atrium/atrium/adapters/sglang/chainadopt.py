# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pick-time handover of exactly the own-tier set chosen by the first pipeline stage.

Queued markers contain only decoded hints. The engine calls the bridge before allocating its LOAD destinations;
the core replaces that attempt's planned marker with the returned marker and retains it in the resulting job.
No receipt is found by a latest request-id lookup after that handoff.
"""
from typing import NamedTuple

from .ppfwd import AtPick


class Claim(NamedTuple):
    receipt: object
    accepted_hint: object
    fixed: tuple


EMPTY = Claim(None, None, ())


class Pick(AtPick):
    """An immutable AtPick extension; None means an own-hinted attempt has not reached its engine claim yet.
    ``attempt``: stage 0's token for this pick, sent in its ADMIT and echoed in its PLAN, so every stage keys this
    attempt's PLAN handoff apart from an earlier attempt of the same request (``key``)."""
    __slots__ = ()

    def __new__(cls, ref, hints=(), claim=None, attempt=None):
        if (claim is None and (not hints or not hints[0].ranges)
                or claim is not None and claim.receipt is None):
            claim = EMPTY
        return tuple.__new__(cls, (ref, hints, claim, attempt))

    hints = property(lambda self: self[1])
    claim = property(lambda self: self[2])
    attempt = property(lambda self: self[3])
    key = property(lambda self: self[0] if self[3] is None else (self[0], self[3]))  # (as a PLAN without one)

    def __reduce__(self):
        return type(self), tuple(self)

    def __repr__(self):
        return f"Pick(ref={self.ref!r}, hints={self.hints!r}, claim={self.claim!r}, attempt={self.attempt!r})"


class Bridge:
    """One scheduler-owned stage. PPRelay already orders its upstream verdict before the follower's pick."""
    def __init__(self, adopter, relay):
        self.adopter, self.relay = adopter, relay

    def claim(self, rid, marker, a, b):
        """Return the attempt's claimed marker; its receipt is the engine's claim_local result.

        Leader absence is optional; a follower missing any selected pair hands over the present pairs and fails.
        Its engine allocates only the missing FULL destinations, while fixed still names the selected logical shape
        for the native tier-bank failure. This does not mislabel a stale follower claim as a late own-tier PLAN.
        """
        if marker.claim is EMPTY:
            return marker
        stage = self.relay.stage
        hint = marker.hints[stage]
        if stage == 0:
            receipt = self.adopter.claim(marker, hint._asdict(), a, b)
            fixed = receipt.accepted
            self.relay.put(rid, "t", fixed)
        else:
            found, fixed = self.relay.take(rid, "t")
            if not found:
                raise RuntimeError("own-tier pick has no upstream claim verdict")
            if not fixed:
                return Pick(marker.ref, marker.hints, EMPTY, marker.attempt)
            hint = hint._replace(ranges=fixed)
            receipt = self.adopter.claim(marker, hint._asdict(), a, b, required=True)
        accepted_hint = hint._replace(ranges=fixed)
        return Pick(marker.ref, marker.hints, Claim(receipt, accepted_hint, fixed), marker.attempt)


def outside(marker, ranges, a, b):
    """Clipped (logical, SID, count) pieces outside this pick's fixed set; None before its own-hinted claim.

    Call at submit or a later PLAN handoff, not while preparing an EARLY PLAN. A valid EARLY own row is not a
    failure merely because the scheduler has not claimed it yet. Inputs are the decoder's ordered disjoint runs.
    """
    if marker.claim is None:
        return None
    fixed, i, missing = marker.claim.fixed, 0, []
    for pos, sid, n in ranges:
        lo, hi = max(a, pos), min(b, pos + n)
        sid += lo - pos
        while lo < hi:
            while i < len(fixed) and fixed[i][0] + fixed[i][2] <= lo:
                i += 1
            if i == len(fixed) or fixed[i][0] >= hi:
                missing.append((lo, sid, hi - lo))
                break
            x, s, k = fixed[i]
            end = min(hi, x if lo < x else x + k)
            if lo < x or sid != s + lo - x:
                missing.append((lo, sid, end - lo))
            sid += end - lo
            lo = end
    return tuple(missing)
