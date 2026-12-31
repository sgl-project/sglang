# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Refresh a waiting request's external SPF score when the directory answers its probe."""

from collections import deque
from dataclasses import dataclass

from .rankstate import MISS, PENDING, READY
from .settings import ExecutorSettings


def enabled():
    return ExecutorSettings.read("rank_ready_rematch")


@dataclass(slots=True)
class Probe:
    """One admission under the service's request ID, which can be reused by a later request."""
    ref: str
    req: object = None
    device_tokens: int = 0
    native_host_tokens: int = 0
    tail_pages: int = 0
    matched_q: int = 0


class ReadyRematch:
    def __init__(self, agent):
        self.core, self.rank = agent.core, agent.rank
        self.probes = {}
        self.ready = deque()
        self.stats = self.core.stats
        self.stats.update(dict.fromkeys(("rank_first_match_plan_pending", "rank_first_match_plan_ready",
                                       "rank_ready_rematch", "rank_ready_rematch_gone", "rank_ready_revoke"), 0))

    def admit(self, ref):
        self.probes[ref] = Probe(ref)

    def forget(self, ref):
        self.probes.pop(ref, None)

    def publish(self, ref, *, revoked=False):
        # Pool thread. Keep this admission's identity until drain even if the engine retires or reuses the ID.
        if revoked:
            self.stats["rank_ready_revoke"] += 1
        self.ready.append(self.probes.get(ref))

    def match(self, req, device_tokens, native_host_tokens, tail_pages, windows):
        rid = req.rid
        probe = self.probes.get(self.rank.exec_ref(rid))
        if probe is None:
            # A degraded admission or a service without the at-pick protocol takes its ordinary ranking path.
            return (self.core.lookup(rid, tail_pages) if windows is None else
                    self.core.lookup(rid, tail_pages, max(p for _, p in windows)))
        dev = self.core.dev_pages.pop(rid, 0)
        if rid in self.core.used:
            self.stats["lookup_reused"] += 1
            return 0
        state = self.rank.exec_plan_state(rid)
        advice = self.rank.exec_advice(rid) if state == READY else None
        q = advice[0] if advice else 0
        if probe.req is None:
            if state == PENDING:
                self.stats["rank_first_match_plan_pending"] += 1
            elif state == READY:
                self.stats["rank_first_match_plan_ready"] += 1
        probe.req = req
        probe.device_tokens, probe.native_host_tokens = device_tokens, native_host_tokens
        probe.tail_pages, probe.matched_q = tail_pages, q
        return self.core.advised_pages(q, dev, tail_pages)

    def drain(self, waiting, rematch):
        for _ in range(len(self.ready)):
            probe = self.ready.popleft()
            if probe is None or self.probes.get(probe.ref) is not probe:
                self.stats["rank_ready_rematch_gone"] += 1
                continue
            req = probe.req
            if req is None:  # the ordinary first ranking match will see the answer
                continue
            if req.owner_list is not waiting:
                self.stats["rank_ready_rematch_gone"] += 1
                continue
            if req.rid in self.core.used:
                continue
            state = self.rank.exec_plan_state(req.rid)
            if state not in (READY, MISS):
                continue
            advice = self.rank.exec_advice(req.rid) if state == READY else None
            q = advice[0] if advice else 0
            if q == probe.matched_q:
                continue  # an earlier event or a native budgeted match already saw the latest boundary
            pages = self.core.advised_pages(q, probe.device_tokens // self.core.stage.page_size, probe.tail_pages)
            host_tokens = pages * self.core.stage.page_size if pages else probe.native_host_tokens
            rematch(req, probe.device_tokens + host_tokens)
            probe.matched_q = q
            self.stats["rank_ready_rematch"] += 1

    def close(self):
        self.rank.rank_ready = self.core.rank_ready = None
        self.probes.clear()
        self.ready.clear()


def engages(agent):
    """Only a stage-local fast match can recompute the external score from its original native bounds. A tier core's
    lookup has no ranking probe and its own-page cap, which match() does not apply: no tier."""
    return agent.core.at_pick and agent.fast_match and agent.alone and agent.tier is None


def install(agent):
    tracker = ReadyRematch(agent)
    agent.rank.rank_ready = agent.core.rank_ready = tracker
    return tracker
