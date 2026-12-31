# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Control ballots run off-thread; their common verdict rides the engine's request broadcast.

Only a leader packet starts a round or commits its result. A slow member delays control progress, never the model
thread. Idle passes send no packet and start no control ballot. The worker uses a separate CPU group: ordering a second
thread's collectives on the engine's group would race its request broadcasts.
"""
import dataclasses
import queue
import socket
import threading
from concurrent.futures import Future

RECEIVE = ("sglang.srt.managers.scheduler_components.request_receiver."
           "SchedulerRequestReceiver._broadcast_reqs_across_ranks")
SLEEP = "sglang.srt.managers.scheduler.Scheduler.maybe_sleep_on_idle"
SIGNATURES = {SLEEP: ("self",), RECEIVE: ("self", "recv_reqs", "local_reqs")}
_CONTROLLERS = {}


@dataclasses.dataclass
class ControlPacket:
    phase: str
    value: object = None


class Ballots:
    """One daemon worker; an unresponsive peer cannot block the scheduler or an interpreter shutdown."""
    def __init__(self):
        self.queue = queue.Queue()
        self.thread = threading.Thread(target=self._run, name="atrium-context-ballots", daemon=True)
        self.thread.start()

    def _run(self):
        while True:
            item = self.queue.get()
            if item is None:
                return
            result, fn, args = item
            try:
                result.set_result(fn(*args))
            except Exception as exc:  # noqa: BLE001 - the leader broadcasts the failed ballot, not a local verdict
                result.set_exception(exc)

    def submit(self, fn, *args):
        result = Future()
        self.queue.put_nowait((result, fn, args))
        return result

    def close(self):
        self.queue.put_nowait(None)


class Mailbox:
    """Coalesced wakeups with point-to-point heartbeats, never an idle collective.

    Gloo cannot recover a timed-out receive. Heartbeats keep that receive live without waking a control ballot;
    a connection failure still fails the mailbox and is broadcast at the next engine boundary.
    """
    def __init__(self, send=None, receive=None, *, heartbeat_s=10.0):
        self.pending = threading.Event()
        self.reader, self.writer = socket.socketpair()
        self.reader.setblocking(False)
        self.writer.setblocking(False)
        self.lock = threading.Lock()
        self.error = None
        self.closed = False
        self.send, self.receive = send, receive
        self.heartbeat_s = heartbeat_s
        if send is not None or receive is not None:
            threading.Thread(target=self._run, name="atrium-context-wakeup", daemon=True).start()

    def _run(self):
        try:
            while not self.closed:
                if self.send is not None:
                    self.pending.wait(self.heartbeat_s)
                    requested = self.take()
                    if self.closed:
                        return
                    self.send(requested)
                elif self.receive():
                    self.notify()
        except Exception as exc:  # noqa: BLE001 - a lost control channel decides nothing further
            self.error = repr(exc)
            self.notify()

    def take(self):
        with self.lock:
            requested = self.pending.is_set()
            self.pending.clear()
            return requested

    def wake(self):
        """Wake a joint engine/input poll without requesting another ballot."""
        try:
            self.writer.send(b"\0")
        except (BlockingIOError, OSError):
            pass  # Coalesced while full; closed only during shutdown.

    def drain(self):
        try:
            while self.reader.recv(4096):
                pass
        except BlockingIOError:
            pass

    def notify(self):
        with self.lock:
            self.pending.set()
            self.wake()

    def close(self):
        self.closed = True
        self.pending.set()
        self.wake()
        self.reader.close()
        self.writer.close()


class MemberLoop:
    def __init__(self, control, exchange, mailbox=None):
        self.mailbox = mailbox or Mailbox()
        self.local_stamp = self.free_stamp = None
        self.free_at = float("-inf")
        self.control, self.exchange = control, exchange
        self.worker = Ballots()
        self.future = self.next_packet = self.incoming = None
        self.phase = None
        self.last_state = None
        self.failed = None
        self.actions = self.prepared = self.row = None
        self.results = {}
        self.plans = []
        control.loop = self

    def state(self):
        r = self.control.rank
        inst = r.instance_ready
        return (r.boot, r.ready, r.degraded, r.refused, r.loc, r.go_boot, r.go_count,
                tuple(sorted(inst.items())) if inst is not None else None)

    def observe(self):
        c = self.control
        stamp = (self.state(), c.changed)
        if stamp != self.local_stamp:
            self.local_stamp = stamp
            self.mailbox.notify()
        now = c.rank._clock()
        if now - self.free_at >= c.rank.cfg.free_every_s:
            free = tuple(c._free().items())
            self.free_at = now
            if free != self.free_stamp:
                self.free_stamp = free
                self.mailbox.notify()

    def packet(self):
        """Leader only, immediately before the engine's existing broadcast. Never wait for a ballot."""
        if self.failed:
            return None
        if self.mailbox.error:
            return ControlPacket("failed", self.mailbox.error)
        if self.next_packet is not None:
            out, self.next_packet = self.next_packet, None
            return out
        if self.future is not None:
            if not self.future.done():
                return None
            try:
                self.future.result()
                return ControlPacket(self.phase)
            except Exception as exc:  # noqa: BLE001 - all members leave at the same input boundary
                return ControlPacket("failed", repr(exc))
        c = self.control
        if self.mailbox.take() or self.last_state != self.state() or c.commands:
            return ControlPacket("begin")
        return None

    def _submit(self, fn, *args):
        future = self.worker.submit(fn, *args)
        future.add_done_callback(lambda _: self.mailbox.wake())
        return future

    def _collect(self, phase, value):
        self.results[phase] = list(self.exchange(value))
        # A phase token must not overtake another worker's deserialization. Publish locally before acknowledging.
        self.exchange(None)

    def _decline_plans(self):
        for plan in self.plans:
            self.control.decline("plan", plan)
        self.plans.clear()

    def _finish(self):
        self.plans.clear()
        self.control.stats["rounds"] += 1

    def _vote(self, outcomes):
        # Only the ballot runs here; no engine API, page release or GPU synchronization belongs to this worker.
        outcomes["valid"] = self.last_state == self.state() and self.mailbox.error is None
        self._collect("apply", outcomes)

    def point(self):
        c = self.control
        packet, self.incoming = self.incoming, None
        if self.failed:
            while c.commands:
                c.decline(*c.commands.popleft()[1:])
            return
        if packet is None:
            return
        if packet.phase == "failed":
            self.failed = packet.value
            self.future = self.next_packet = None
            c._leave()
            self._decline_plans()
            if self.row is not None:
                for _, kind, value in self.row["commands"]:
                    c.decline(kind, value)
                self.row = None
            while c.commands:
                c.decline(*c.commands.popleft()[1:])
            c.rank.say(f"context control ballot failed: {self.failed}; future parts are declined")
            return
        if packet.phase == "begin":
            self.last_state = self.state()
            self.row = c._row()
            self.actions = None
            self.future = self._submit(self._collect, "rows", self.row)
            self.phase = "rows"
        elif packet.phase == "rows":
            self.future = None
            rows = self.results.pop("rows")
            self.row = None
            events = c._accept_rows(rows)
            if events is False:
                self._finish()
            else:
                self.plans = [value for member, kind, value in events if member == 0 and kind == "plan"]
                if c.member == 0:
                    self.next_packet = ControlPacket("prepare", c._decide(rows, events))
        elif packet.phase == "prepare":
            self.actions = packet.value
            self.prepared, outcomes = c._prepare_actions(self.actions)
            if outcomes:
                self.future = self._submit(self._vote, outcomes)
                self.phase = "apply"
            else:
                c._commit(self.actions, self.prepared, [])
                self._finish()
                self.future = None
        elif packet.phase == "apply":
            self.future = None
            votes = self.results.pop("apply")
            if all(row["valid"] for row in votes):
                c._commit(self.actions, self.prepared, votes)
            else:
                c._leave()
                self._decline_plans()
            self._finish()


def attach(receiver, control, exchange, *, send_wake=None, recv_wake=None):
    loop = MemberLoop(control, exchange, Mailbox(send_wake, recv_wake))
    _CONTROLLERS[id(receiver)] = control
    return loop


def around_requests(original, receiver, recv_reqs, local_reqs=None):
    c = _CONTROLLERS.get(id(receiver))
    if c is None:
        return original(receiver, recv_reqs, local_reqs)
    c.loop.mailbox.drain()
    c.loop.observe()
    idle = getattr(c, "idle", None)
    if idle is not None:
        idle.before_requests(recv_reqs, local_reqs)
    if c.member == 0:
        packet = c.loop.packet()
        if packet is not None:
            recv_reqs = [*(recv_reqs or ()), packet]
    received = original(receiver, recv_reqs, local_reqs)
    ordinary = []
    for item in received:
        if isinstance(item, ControlPacket):
            c.loop.incoming = item
            if idle is not None:
                idle.point(item)
        else:
            c.engine_idle = False
            ordinary.append(item)
    return ordinary


def around_idle_sleep(original, scheduler, *args, **kwargs):
    """Preserve the engine's socket sleep, with the member mailbox registered in the same poller."""
    c = getattr(scheduler, "_atrium_tpctx", None)
    if c is not None and getattr(c, "idle", None) is not None:
        return c.idle.sleep(original, scheduler, *args, **kwargs)
    return original(scheduler, *args, **kwargs)
