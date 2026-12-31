# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Records and notification verdicts used only by the enabled prefill tier."""
import dataclasses

from .notify import DEADLINE, DONE, NotifyGroup
from .rankstate import Source


@dataclasses.dataclass
class TierSource(Source):
    tier_members: list | None = None
    tier_ranges: object = None

    def __getstate__(self):
        state = super().__getstate__()
        for name in ("tier_members", "tier_ranges"):
            if getattr(self, name) is None:
                state.pop(name, None)
        return state


class TierNotifyGroup(NotifyGroup):
    __slots__ = ("_rpost", "chain_jobs", "chain_prefix")

    def __init__(self, *args, **kwargs):
        self._rpost = None
        super().__init__(*args, **kwargs)

    def req_failed(self, k):
        if self.raw_status() & 0xFF not in (0, DONE, DEADLINE):
            return True
        r, f = self.rfail[k], self._rfinal
        return bool((self._rpost is not None and self._rpost[k]) or (r if f is None else f[k]))

    ordinary_failed = NotifyGroup.req_failed

    def fail_request(self, k):
        """The landing verdict outlives notify words that reap returned to the hub."""
        if self._rpost is None:
            self._rpost = bytearray(self.nreq)
        self._rpost[k] = 1


def tier_stats(self):
    """The stats line's tier counters, built when it is read (every 30 s), never sampled by the pull worker."""
    from .prefill import PrefillAgent

    result = PrefillAgent.stats(self)
    result.update(self.tier.counters())
    return result
