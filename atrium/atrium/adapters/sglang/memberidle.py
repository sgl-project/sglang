# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Wake the engine's existing input poll for member work; pace only otherwise idle input passes."""
import math

import zmq

from atrium import metrics

from .settings import PrefillSettings

IDLE = "sglang.srt.managers.scheduler.Scheduler.is_fully_idle"
SIGNATURES = {IDLE: ("self", "for_health_check")}


class MemberIdle:
    def __init__(self, scheduler, control):
        self.scheduler, self.control = scheduler, control
        self.bound = PrefillSettings.read("lockstep_idle_s")
        self.last_pass = float("-inf")
        receiver = scheduler.request_receiver
        if receiver.rust_server_mode:
            raise ValueError("context members require pollable input; the embedded request ring has no joint wake API")
        self.poller = zmq.Poller()
        if control.member == 0:
            self.poller.register(receiver.recv_from_tokenizer, zmq.POLLIN)

    def bind(self):
        if self.control.member != 0:
            return
        wake = self.control.loop.mailbox.reader.fileno()
        self.poller.register(wake, zmq.POLLIN)
        sleeper = self.scheduler.idle_sleeper
        if sleeper is not None:
            sleeper.poller.register(wake, zmq.POLLIN)

    def _progress_pending(self):
        blocker = self.scheduler.input_blocker
        return (blocker is not None and blocker.has_pending()
                or self.scheduler.deferred_responses.has_pending())

    def before_requests(self, received, local):
        c = self.control
        # The unmodified is_fully_idle result includes bootstrap, transfer and input queues (after_idle).
        if c.member != 0:
            return
        if received or local or self.scheduler.request_receiver.get_last_batch() is not None:
            c.engine_idle = False
            return
        if not c.engine_idle or self._progress_pending():
            return
        loop = c.loop
        ready = (not loop.failed and (loop.future is None and loop.mailbox.pending.is_set() or loop.mailbox.error
                 or loop.next_packet is not None or loop.future is not None and loop.future.done()))
        if not ready:
            delay = self.bound - (c.rank._clock() - self.last_pass)
            if delay > 0:
                self.poller.poll(math.ceil(delay * 1000))
                loop.mailbox.drain()
        self.last_pass = c.rank._clock()

    def sleep(self, original, scheduler, *args, **kwargs):
        c = self.control
        if c.member == 0 and not c.loop.failed and (
                             c.loop.future is None and c.loop.mailbox.pending.is_set() or c.loop.mailbox.error
                             or c.loop.next_packet is not None
                             or c.loop.future is not None and c.loop.future.done()):
            return
        # The original sleeper retains its timeout, input wake and cache-maintenance behaviour. A member
        # mailbox shares that poller; followers continue to rendezvous in the next engine input broadcast.
        return original(scheduler, *args, **kwargs)

    def point(self, packet):
        if self.control.engine_idle:
            self._count("lockstep_idle_points")
        if packet.phase == "failed":
            self._count("error_lockstep_idle")

    def _count(self, name):
        self.control.stats[name] += 1
        recorder = metrics.get()
        if recorder is not None:
            recorder.count(recorder.counter_id("sglang_" + name))


def after_idle(result, scheduler, for_health_check=False, *args, **kwargs):
    """Record the engine's own verdict for the leader's idle pacing; the result is the engine's, unchanged."""
    control = getattr(scheduler, "_atrium_tpctx", None)
    if control is not None and not for_health_check:
        control.engine_idle = bool(result)
    return result
