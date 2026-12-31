# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Service methods selected only when the negotiated prefill tier is enabled."""
from typing import List


class TierDispatch:
    @staticmethod
    def tick_units() -> tuple:
        """The service's periodic work units (``AtriumService.tick``), with the tier's asks after the core's."""
        from .service import AtriumService as S

        return S._tick_parts, S._tick_reqs, S._tick_core, TierDispatch._tick_tier, S._tick_after

    def _tick_tier(self, now: float, out: List[tuple]) -> None:
        if self.tier_grant_on:
            self._tier_asks(out, tick=True)

    def stats_snap(self, report=True):
        from .service import AtriumService

        snap = AtriumService.stats_snap(self, report)
        if self.core is not None:
            snap["tier_inflight"] = self.core.tier_inflight()
            if self.tier_chain_on:
                snap["core"].update(self.core.tier_gauges())
        return snap

    def stats_build(self, snap, win=None):
        from .service import AtriumService

        result = AtriumService.stats_build(self, snap, win)
        if "tier_inflight" in snap:
            result["tier_inflight"] = snap["tier_inflight"]
        return result
