# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The prefill-HBM tier's calls on a rank (a mixin of ``rank.SglRank``): each queues its event for the pool thread
(``rankflow.EngineEvents._tier_event``), from the scheduler, load and pull threads."""


class TierCalls:
    def exec_tier_done(self, mid: int, ok: bool, members: int, sids=None, kept: bool = False, pages=None,
                       hold=None, refused=None) -> None:
        """A pull's DONE from this stage (any thread): ``members`` stages answer it, stage 0 with its slots; with export
        epochs, the pull's pages here and their hold slot (a peer server reads them under it); ``refused``: why stage
        0 refused it ("value": its pages are all worth more than the victim)."""
        peer = None if hold is None else (pages, hold, self.tier_export.report())
        self._inq.append(("tier_done", mid, ok, members, sids, kept, peer, refused))

    def exec_tier_reparked(self, rid: str, key: int, rows, pages, hold, members: int) -> None:
        """(tierrepark.py, scheduler thread) This stage parked request ``rid``'s adopted pages again at prefill end, as
        landing ``key`` under ``hold`` (None: no hold slot); sent before its prefill report."""
        self._inq.append(("tier_reparked", self._alias.get(rid, rid), key, rows, pages, hold, members,
                          None if hold is None else self.tier_export.report()))

    def exec_tier_lost(self, sids) -> None:
        self._inq.append(("tier_lost", sids))

    def exec_tier_lost_ranges(self, ranges, taken) -> None:
        """A chain leader's pass: the parked ranges it gave up, and the last pull it took (FREE "tier_taken" from here,
        sent after those losses)."""
        self._inq.append(("tier_lost_ranges", ranges, taken))

    def exec_tier_labels(self, rows) -> None:
        """Updated generations of partially reclaimed chain-tier pulls, sent by the pool thread."""
        self._inq.append(("tier_labels", rows, self.tier_export.report()))

    def exec_tier_landing(self, ranges) -> None:
        """Stage 0 granted the landing the service asked for: these sid ranges (none: refused)."""
        self._inq.append(("tier_landing", ranges))

    def exec_tier_fenced(self, end) -> None:
        """This stage's landing takes below sid ``end`` are fenced."""
        self._inq.append(("tier_fenced", int(end)))
