# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Startup-selected grant tracing for the native chain; no proxy is installed with tracing off."""
import ctypes

from .chaincounter import Counter
from .chainpick import AdvisedPicks, LatePicks, Picks
from .granttrace import TraceCounter


class CounterTrace(TraceCounter, Counter):
    """Main's trace events over the selected receipt-bearing batch type."""


class _PicksTrace:
    def __init__(self, core, batch, jobs):
        super().__init__(core, batch, jobs)
        self.rec = core.rank.grant_trace
        batch.grant_trace = [None] * len(jobs)
        core.counter.trace_batches[batch.index] = batch.grant_trace

    def at_start(self, rid, ref, n):
        name = ref if isinstance(ref, str) else ref[0]  # (``ref``: the pick's key, its request and attempt)
        self.b.grant_trace[self.indices[rid]] = self.rec.bind(name, self.b.group, self.b.index, self.b.group.seq, True)
        return super().at_start(rid, ref, n)

    def late(self, rid, plan):
        row = self.b.grant_trace[self.indices[rid]]
        self.rec.enter(row)
        taken, ok = super().late(rid, plan)
        self.rec.returned(row, taken, ok)
        return taken, ok


class EarlyTrace(_PicksTrace, Picks):
    def at_start(self, rid, ref, n):
        result = super().at_start(rid, ref, n)
        self.rec.hand(ref if isinstance(ref, str) else ref[0])
        return result

    def pend(self):
        box = super().pend()
        if box is not None:
            for k, row in enumerate(box[1:-1]):
                if row[0] == 7:
                    slot = (ctypes.c_int64 * 9).from_address(int(row[1]))
                    valid = slot[1] >= 0 and slot[6] >= row[3] + row[4]
                    self.rec.returned(self.b.grant_trace[k], True, bool(valid))
        return box


class LateTrace(_PicksTrace, LatePicks):
    pass


class AdvisedTrace(EarlyTrace, AdvisedPicks):
    pass


def early_trace(core, b, jobs):
    return (AdvisedTrace if core.rank.read_at_pick else EarlyTrace)(core, b, jobs)


class SubmitTrace:
    def __init__(self, lib):
        self.lib, self.rows = lib, None

    def __getattr__(self, name):
        return getattr(self.lib, name)

    def ap_submit_chain_checks(self, *args):
        return self.lib.ap_submit_chain_checks(*args[:-1], self.rows)


def install(core, early):
    """All selection runs before worker startup. Descriptor and trace rows retain the existing group lifetime."""
    rec, poster = core.rank.grant_trace, core.poster
    core.counter.__class__ = CounterTrace
    core.counter.grant_trace = rec
    core.counter.trace_batches, core.counter.trace_rows = {}, None
    core.picks = early_trace if early else LateTrace
    poster.lib = SubmitTrace(poster.lib)
    start, decode = poster.start, core.rank._plan_of

    def traced_start(batch, *args, **kwargs):
        rows = batch.grant_trace
        # Native stamps every row of the group, two verdict banks per request (nreq = 2 * logical): bank 1 NULL.
        table = (ctypes.c_void_p * batch.group.nreq)(*rows)
        batch.group.grant_trace = table
        poster.lib.rows = ctypes.addressof(table)
        try:
            return start(batch, *args, **kwargs)
        except BaseException:
            for row in rows:
                rec.abort(row)
            raise
        finally:
            poster.lib.rows = None

    def traced_plan(message, ref, n):
        if message.get("plan_id") is not None and not message.get("void") and message.get("replace") is None:
            rec.prepare(ref)
        return decode(message, ref, n)

    poster.start, core.rank._plan_of = traced_start, traced_plan
