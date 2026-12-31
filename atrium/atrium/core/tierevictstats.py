# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The chain eviction's gauges and victim times for the stats (PolicyConfig.ctx_tier_evict): installed with TierEvict."""
from __future__ import annotations

from .config import HOST


class TierEvictStats:
    """TierEvict's gauges and its victims' timer."""

    def tier_gauges(self):
        """The chain eviction's gauges for a stats snapshot (its counters are among the core's)."""
        bpb = self.cfg.fa_block_bytes
        return {"tier_evict_queued_blocks": self._evict_queued, "tier_evict_queued_bytes": self._evict_queued * bpb,
                "tier_evict_inflight_blocks": self._evict_inflight,
                "tier_evict_inflight_bytes": self._evict_inflight * bpb,
                "tier_evict_held_bytes": sum(st.tier_held for st in self.states),
                "tier_evict_other_secondary_blocks": self._evict_plain,
                "tier_evict_other_secondary_bytes": self._evict_plain * bpb,
                "tier_evict_flip_source_blocks": self._evict_flip,
                "tier_evict_flip_source_bytes": self._evict_flip * bpb,
                **(self._host_gauges() if self._evict_note is not None else {})}

    def _host_gauges(self):
        """(--stats-detail) Per host: tier-held and not-yet-landed victim bytes, and truly empty bytes (free less
        secondary copies and tier-held slots, which the directory counts free)."""
        g = {}
        for st in self.states:
            if st.loc.kind == HOST and not st.lost:
                free = st.total_cap() - st.total_used() - sum(st.external.values())
                g["tier_held_bytes_" + st.loc.name] = st.tier_held
                g["tier_wait_bytes_" + st.loc.name] = st.tier_wait
                g["host_empty_bytes_" + st.loc.name] = free - st.secondary_total() - st.tier_held
        return g

    def tier_timing(self, note):
        """(--stats-detail) Time each victim from now on through ``note(kind, seconds)``: its host lifetime (chosen ->
        its host slots go back) by outcome, ``life_`` + landed, overwritten_queued, overwritten_inflight, lower_value or
        failed, once per release (a victim refused when chosen: 0); its queue wait (``queue_wait``: chosen -> its copy
        starts); each copy's time (``move_landed`` / ``move_aborted``: start -> landing or abort). Off: none of it."""
        self._evict_note, self._evict_born = note, {}
