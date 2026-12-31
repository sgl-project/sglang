# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Atrium decisions on the executor's existing schedule-replay message.

The executor sends requests after launch, too late for that pass's admission. Its replay message already reaches
each follower before scheduling: it owns the gate, lookup and take verdicts for that pass. Input-boundary lookups
still ride the request stream. The existing send takes ownership of both payload containers; there is no extra
message, wait or page copy.

Post-launch ranking refresh still walks the native tree on every stage. Only stage 0 probes the external cache
for ranking; followers do not rank. Its refreshed scores travel in the next decision and are applied before any
scheduler policy reads them (including continuing-chunk reservations). Admission rematches and consumes that
pass's lookup, never the ranking probe's plan. Native tree nodes remain local to their stages.
"""

from . import caps, prefill, rankready
from .settings import RANK_READY_REMATCH_ENV

INIT = "sglang.srt.managers.pp_schedule_replay.PPScheduleReplay.__init__"
SIGNATURE = ("self", "sched", "replay", "timing")
_KINDS = ("g", "l", "t", "L")


def after_init(result, instance, sched, *args, **kwargs):
    """The executor constructs its replay after the scheduler and its Atrium agent have started."""
    a = prefill.agent()
    if a is not None and a.sched is sched and rankready.enabled() and caps.executor_replay(instance):
        if not rankready.engages(a):  # (every stage reads the same configuration: none installs the bridge)
            prefill.log.info("ATRIUM_SGL prefill stage %d: %s idle here (needs %s)", a.info.stage,
                             RANK_READY_REMATCH_ENV, caps.RANK_READY_NEEDS)
            return
        a.relay.executor = ReadyExecutorRelay(a, instance) if a.lead else ExecutorRelay(a.relay, instance)


class ExecutorRelay:
    def __init__(self, relay, replay):
        self.relay, self.replay = relay, replay
        self.scheduling = self.ranking = False
        self.verdicts, self.scores = [], {}
        self.ranked = {}  # refreshed rid -> this stage's request; never a copy of the queue or tree
        self.seq, self.index = None, 0
        self.original = {name: getattr(replay, name) for name in
                         ("before_schedule", "after_schedule", "end_of_iteration", "_send", "_recv")}
        for name in self.original:
            setattr(replay, name, getattr(self, name))

    def close(self):
        for name, method in self.original.items():
            setattr(self.replay, name, method)
        self.relay.executor = None
        self.ranked.clear()
        self.scores.clear()

    def forget(self, rid):
        self.ranked.pop(rid, None)
        self.scores.pop(rid, None)

    def before_schedule(self, sched):
        self.scheduling = True
        return self.original["before_schedule"](sched)

    def after_schedule(self, sched, batch):
        try:
            return self.original["after_schedule"](sched, batch)
        finally:
            self.scheduling = False

    def end_of_iteration(self, sched):
        self.ranking = True
        try:
            result = self.original["end_of_iteration"](sched)
            if self.relay.stage == 0:
                # Paused iterations may refresh repeatedly before the next schedule: retain the latest score.
                self.scores.update((rid, req.num_matched_prefix_tokens) for rid, req in self.ranked.items())
                self.ranked.clear()
            return result
        finally:
            self.ranking = False

    def rank_match(self, req):
        """Record a native refresh's request; followers receive its external ranking score before scheduling."""
        self.ranked[req.rid] = req
        return self.relay.stage != 0

    def put(self, rid, kind, value):
        if self.scheduling and kind in _KINDS:
            self.verdicts.append((rid, kind, value))
            return True
        return False

    def take(self, rid, kind):
        if not self.scheduling:
            raise RuntimeError(f"Atrium executor: {kind} for {rid} outside a scheduling pass")
        try:
            got_rid, got_kind, value = self.verdicts[self.index]
        except IndexError:
            raise RuntimeError(f"Atrium executor decision seq={self.seq}: missing {kind} verdict for {rid}") from None
        if (got_rid, got_kind) != (rid, kind):
            raise RuntimeError(f"Atrium executor decision seq={self.seq}: expected {got_kind} for {got_rid}, "
                               f"requested {kind} for {rid}")
        self.index += 1
        return True, value

    def _send(self, sched, decision):
        if self.relay.stage == 0:
            decision["atrium"] = (self.scores, self.verdicts)
            self.relay.sent += len(self.verdicts)
            self.scores, self.verdicts = {}, []
        return self.original["_send"](sched, decision)

    def _recv(self, sched):
        if self.index != len(self.verdicts):
            raise RuntimeError(f"Atrium executor decision seq={self.seq}: {len(self.verdicts) - self.index} "
                               "verdict(s) not taken")
        decision = self.original["_recv"](sched)
        # Required even on an empty pass: a missing payload is a protocol bug, never an admission default.
        scores, self.verdicts = decision["atrium"]
        self.seq, self.index = decision["seq"], 0
        for rid, score in scores.items():
            self.ranked[rid].num_matched_prefix_tokens = score
        self.relay.received += len(self.verdicts)
        return decision


class ReadyExecutorRelay(ExecutorRelay):
    """Stage zero revisits the external part of a waiting request's last ranking match."""

    def __init__(self, agent, replay):
        from .connector import engine_flag

        self.force_miss = engine_flag("SGLANG_RADIX_FORCE_MISS")
        self.ready = rankready.install(agent)
        super().__init__(agent.relay, replay)

    def before_schedule(self, sched):
        self.ready.drain(sched.waiting_queue, self.rematch)
        return super().before_schedule(sched)

    def rematch(self, req, matched_tokens):
        # The native prefix and clipped tail already came from the mirrored radix walk.
        # Only the external hit changed. Admission will do its own match on every stage.
        limit = req._compute_max_prefix_len(len(req.origin_input_ids) + len(req.output_ids))
        req.num_matched_prefix_tokens = 0 if self.force_miss else min(matched_tokens, limit)
        self.scores[req.rid] = req.num_matched_prefix_tokens

    def close(self):
        self.ready.close()
        super().close()
