# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Startup-selected grant tracing. The ordinary rank, AtPicks and Poster methods remain the parent's methods.

Recording uses the native fixed registry. A PLAN is stamped at socket receive, before decode in the channel and before the
rank dispatches any of that poll's messages. The rank's channel and its message dispatch share the pool thread;
this is userspace receive time, not kernel/NIC arrival. A handoff is stamped before its existing queue append.
"""

import ctypes
import os
import threading

from atrium.metrics.granttrace import FORWARD, NEED, Reporter, recorder
from atrium.service import protocol as P
from atrium.service.client import ZmqChannel, _take_token

from . import nativepost
from .layercounter import LayerCounter
from .settings import NicSettings


class TraceChannel:
    """The traced copy of ZmqChannel.poll: a cached buffer view strips the timestamp envelope before decode."""

    def __init__(self, channel, rec):
        self.channel, self.rec = channel, rec

    def poll(self, timeout_s):
        c = self.channel
        self.rec.task("channel_poll")
        c._thread = threading.get_ident()
        if c._switch:
            c._switch = False
            c._open()
        ev = dict(c.poller.poll(timeout=max(0, int(timeout_s * 1000))))
        if c._wake_r in ev:
            try:
                while os.read(c._wake_r, 4096):
                    pass
            except BlockingIOError:
                pass
        c._woken = False
        out = []
        while True:
            try:
                raw = c.sock.recv(c._zmq.NOBLOCK)
            except c._zmq.Again:
                break
            msg = P.decode(self.rec.unwrap(raw))
            self.rec.received(msg)
            out.append(msg)
        while c._mon.getsockopt(c._zmq.EVENTS) & c._zmq.POLLIN:
            c._mon.recv_multipart()
            c.breaks += 1
            c.broken = True
        if c.broken:
            return []
        _take_token(c, out)
        return out


class RankTrace:
    def __init__(self, rank, rec):
        self.rank, self.rec = rank, rec
        self.make_channel = rank._make_channel
        self.do, self.on_msg = rank._do, rank._on_msg
        self.hand_pick, self.pick_drop = rank.hand_pick, rank._pick_drop
        self.pick_plan = getattr(rank, "_pick_plan", None)
        if self.pick_plan is not None:
            rank._pick_plan = self.plan
        for name, handler in (("stats_line", self.stats), ("_send_free", self.free), ("_degrade", self.degrade)):
            original = getattr(rank, name, None)
            if original is not None:
                setattr(self, "plain" + name, original)
                setattr(rank, name, handler)
        self.admit_message = {"t": P.ADMIT, "req": None, "keys": None, "at_pick": 0, "grant_trace": None}
        rank._make_channel = self.channel
        rank._admit_at_pick, rank.hand_pick = self.admit, self.hand
        rank._do, rank._on_msg, rank._pick_drop = self.event, self.message, self.drop
        if rank.mover is not None:
            self.mover_poll = rank.mover.poll
            rank.mover.poll = self.poll_mover

    def channel(self):
        channel = self.make_channel()
        if isinstance(channel, ZmqChannel):
            channel.poll = TraceChannel(channel, self.rec).poll
        else:  # loopback/fake channels already decoded their messages in their poll
            original = channel.poll

            def poll(timeout_s):
                messages = original(timeout_s)
                for message in messages:
                    self.rec.received(message)
                return messages

            channel.poll = poll
        return channel

    def admit(self, rid, n):
        r = self.rank
        keys = r._probed.pop(rid, None)
        if keys is None:
            r.counters["pick_unprobed"] += 1
            return
        msg = self.admit_message
        msg["req"], msg["keys"], msg["at_pick"] = rid, keys, int(n)
        if n:
            self.rec.admit(msg)
        else:
            msg["grant_trace"] = None
        r.ch.send(msg)
        r.counters["pick_admits" if n else "pick_admits_none"] += 1
        if n:
            r._sent[rid] = (r._clock(), 0)

    def hand(self, ref, hand):
        self.rec.hand(ref if isinstance(ref, str) else ref[0])  # (a chain pick's key: its request and attempt)
        self.hand_pick(ref, hand)

    def event(self, event):
        self.rec.task(event[0])
        self.do(event)

    def message(self, message):
        self.rec.task(message["t"])
        self.on_msg(message)

    def plan(self, message):
        ref, a = message["req"], message.get("attempt")
        gone = self.rank.degraded or (ref if a is None else (ref, a)) in self.rank._pick_gone
        self.pick_plan(message)
        if gone:
            self.rec.drop(message["req"])

    def stats(self):
        self.rec.task("stats")
        return self.plainstats_line()

    def free(self):
        self.rec.task("free")
        return self.plain_send_free()

    def degrade(self, reason):
        self.rec.task("degrade")
        self.plain_degrade(reason)
        self.rec.retire()

    def poll_mover(self):
        self.rec.task("mover_poll")
        return self.mover_poll()

    def drop(self, ref):
        self.pick_drop(ref)
        self.rec.drop(ref if isinstance(ref, str) else ref[0])


class TraceCounter(LayerCounter):
    """Host forward entry and earliest layer-flag wait; neither is a GPU execution timestamp."""

    def set_consumer(self, index):
        if self.trace_rows is not None:
            self.grant_trace.cancel_need(self.trace_rows)
        self.trace_rows = self.trace_batches.pop(index, None)
        if self.trace_rows is not None:
            self.grant_trace.batch(self.trace_rows, FORWARD)
        LayerCounter.set_consumer(self, index)

    def wait_until(self, threshold):
        if self.trace_rows is not None and threshold >= 0:
            self.grant_trace.batch(self.trace_rows, NEED)
            self.trace_rows = None
        LayerCounter.wait_until(self, threshold)

    def reset(self):
        for rows in self.trace_batches.values():
            self.grant_trace.cancel_need(rows)
        self.trace_batches.clear()
        if self.trace_rows is not None:
            self.grant_trace.cancel_need(self.trace_rows)
            self.trace_rows = None
        return LayerCounter.reset(self)


class TracePicks(nativepost.AtPicks):
    def __init__(self, core, b, jobs):
        nativepost.AtPicks.__init__(self, core, b, jobs)
        self.rec = core.rank.grant_trace
        if not isinstance(core.counter, TraceCounter):
            core.counter.__class__ = TraceCounter
            core.counter.grant_trace = self.rec
            core.counter.trace_batches, core.counter.trace_rows = {}, None
        b.grant_trace = [None] * len(jobs)
        core.counter.trace_batches[b.index] = b.grant_trace
        self.plain_late = nativepost.AtPicks.late.__get__(self)

    def at_start(self, rid, ref, n):
        self.b.grant_trace[self.k[rid]] = self.rec.bind(ref, self.b.group, self.b.index, self.b.group.seq, True)
        return nativepost.AtPicks.at_start(self, rid, ref, n)

    def late(self, rid, plan):
        self.rec.enter(self.b.grant_trace[self.k[rid]])
        self.plain_late(rid, plan)


class SubmitTrace:
    """Startup proxy: only submits change ABI; all per-request native grant calls remain direct bindings."""

    def __init__(self, lib):
        self.lib, self.rows = lib, None
        self.ap_grant, self.ap_grant_checks = lib.ap_grant, lib.ap_grant_checks
        self.ap_wait, self.ap_stats = lib.ap_wait, lib.ap_stats
        lib.ap_submit_trace.argtypes = lib.ap_submit.argtypes + [ctypes.c_void_p, ctypes.c_void_p]
        lib.ap_submit_trace.restype = ctypes.c_void_p

    def ap_submit(self, *args):
        return self.lib.ap_submit_trace(*args, None, self.rows)

    def ap_submit_checks(self, *args):
        return self.lib.ap_submit_trace(*args, self.rows)


class TracePoster(nativepost.Poster):
    def enable_trace(self, rec):
        self.rec = rec
        self.lib = SubmitTrace(self.lib)
        self.plain_grant = nativepost.Poster.grant.__get__(self)

    def start(self, b, reads, req_of, copies, fence, pend=None):
        rows = b.grant_trace
        table = (ctypes.c_void_p * len(rows))(*rows) if rows is not None else None
        b.group.grant_trace = table
        self.lib.rows = ctypes.addressof(table) if table is not None else None
        try:
            nativepost.Poster.start(self, b, reads, req_of, copies, fence, pend)
        except BaseException:
            for row in rows or ():
                self.rec.abort(row)
            raise
        finally:
            self.lib.rows = None

    def grant(self, b, k, reads, read_error=False):
        taken = self.plain_grant(b, k, reads, read_error)
        self.rec.returned(b.grant_trace[k], taken, reads is not None and not read_error)
        return taken


def install_rank(rank):
    rank.grant_trace = recorder(rank.stage, NicSettings.read("native_dir"))
    rank._grant_trace_hooks = RankTrace(rank, rank.grant_trace)
    rank._grant_trace_reporter = Reporter(rank.grant_trace, rank.cfg.stats_every_s, emit=rank.say)
    rank._grant_trace_reporter.start()
    original_stop = rank.stop

    def stop(timeout_s=5.0):
        original_stop(timeout_s)
        rank._grant_trace_reporter.stopped = True

    rank.stop = stop


def configure_poster(poster, rec):
    poster.__class__ = TracePoster
    poster.enable_trace(rec)
    poster.pick_class = TracePicks
