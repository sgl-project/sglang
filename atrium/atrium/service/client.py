# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The engine's only view of the atrium directory: a message channel to the directory service.

The engine never imports the atrium core. Everything it asks for is a message of ``protocol``; the directory's API as
the core spec names it maps onto them as follows (the service does the core calls):

    lookup + acquire       ADMIT    (keys once; answer PLAN with resume point, sources and their slots)
    release(lease)         LANDED
    publish_fa/_snapshot   PREFILL  (answer ACK: which of the reported pages the directory tracks)
    transfer_main          CLAIM    (by request id, no keys)
    finish                 CTX_FREE / GEN_DONE
    complete / abort       DONE
    report_free            FREE
    drop_local             GEN_DONE without a request (local reclaim)
    offer / secured        ORDERS "offer" / "unoffer", answered by DONE with its negative id (local reclaim)
    tick                   (the service ticks itself; it pushes ORDERS: moves to execute, drops to apply)

Two channels: ``ZmqChannel`` (a DEALER socket to the service's ROUTER) and ``LoopbackChannel`` (in process, for tests).
Both are used from one thread only (the rank's pool thread).

A broken connection (#64): ZMQ reconnects on its own, but a frame already written to the old connection is lost while
the frames after it arrive, and frames left unread from the old connection may be read after new ones. So the
service's view of a worker holds only while its connection is continuous. The channel watches its socket's
disconnects; a poll that sees one drops what it read and says ``broken`` until the worker has acted on it (``mend``):
the disconnect event is queued before the new connection exists, so it is seen no later than the poll that reads the
new connection's first frame. ``mend`` opens a new socket whose routing id names a new incarnation
(protocol.route_id): the service drops every frame of an older one, however late the ROUTER reads it
(AtriumService.receive). Cost: nothing in ``send``; one socket option read per poll.
"""

import collections
import os
import threading
import time
from typing import Callable, List, Optional, Tuple

from . import protocol as P

__all__ = ["LoopbackChannel", "LoopbackHub", "TOKEN_ENV", "ZmqChannel", "env_token", "resolve_service"]

#: the deployment token (the launcher's, the same for the directory and all its workers): a worker says hello with it
#: and the directory refuses a hello whose token is not its own. Unset (or "auto" on a worker): the token the address
#: file names, if any. Unset everywhere: no token (no check). The directory's "auto": a random one (atrium.service)
TOKEN_ENV = "ATRIUM_DEPLOY_TOKEN"


def env_token() -> Optional[str]:
    """This worker's deployment token from its launcher (TOKEN_ENV), None when unset or "auto"."""
    t = os.environ.get(TOKEN_ENV, "").strip()
    return t if t and t != "auto" else None


def resolve_service(spec: str, timeout_s: float = 600.0, token: Optional[str] = None) -> Tuple[str, Optional[str]]:
    """(address, deployment token to say hello with). ``spec``: ``tcp://host:port`` as is, or the file the service
    writes (waits for it): its address first, then ``token=<value>`` when the directory has a deployment token.
    ``token``: this worker's own (its launcher's; env_token()). A file whose token is not that one is another
    deployment's (a shared or stale address file): ValueError naming both, at once."""
    spec = spec.strip()
    if spec.startswith("tcp://"):
        return spec, token
    path = spec[5:] if spec.startswith("file:") else spec
    t0 = time.monotonic()
    while True:
        try:
            with open(path) as f:
                fields = f.read().split()
            if fields and fields[0]:
                addr = fields[0] if fields[0].startswith("tcp://") else f"tcp://{fields[0]}"
                theirs = next((x[6:] for x in fields[1:] if x.startswith("token=")), None) or None
                if token is not None and theirs != token:
                    raise ValueError(
                        f"atrium: the address file {path} names the directory at {addr} with deployment token "
                        f"{theirs!r}, but this worker's token ({TOKEN_ENV}) is {token!r}: that directory is another "
                        f"deployment's (a shared or stale address file); this worker does not join it")
                return addr, token if token is not None else theirs
        except OSError:
            pass
        if time.monotonic() - t0 > timeout_s:
            raise TimeoutError(f"atrium: no service address in {path} after {timeout_s:.0f} s")
        time.sleep(1.0)


def _boot_id() -> str:
    try:
        with open("/proc/sys/kernel/random/boot_id") as f:
            return f.read().strip()
    except OSError:
        return ""  # (no boot id: incarnations of two processes are ordered by the wall clock)


def _take_token(ch, msgs) -> None:
    """The connection token in a WELCOME or READY (#64, service.receive) becomes the one this channel's frames carry."""
    for m in msgs:
        if "ctok" in m and m.get("t") in (P.WELCOME, P.READY):
            ch.key = m["ctok"]


class ZmqChannel:
    def __init__(self, address: str, identity: str):
        import zmq

        self._zmq = zmq
        self.ctx = zmq.Context.instance()
        self.address, self.name = address, identity
        #: this process's incarnation (protocol.route_id); the count goes up with every new socket (``mend``)
        self._inc = [_boot_id(), time.monotonic_ns(), time.time_ns(), 0]
        self.poller = zmq.Poller()
        self.sock = self._mon = None
        self._open()
        #: disconnects seen; ``broken``: one was seen and the worker has not ``mend``ed (polls return nothing till then)
        self.breaks = 0
        self.broken = False
        self.key = None  # (the connection token of this process's last WELCOME or READY: every other frame carries it)
        self._switch = False  # (a mend off the polling thread: the next poll opens the new socket)
        self._thread = None  # (the polling thread)
        self._wake_r, self._wake_w = os.pipe()
        os.set_blocking(self._wake_r, False)
        os.set_blocking(self._wake_w, False)
        self.poller.register(self._wake_r, zmq.POLLIN)
        #: a wake is pending: set by ``wake``, cleared by ``poll`` once it drained the pipe (one write per poll cycle)
        self._woken = False

    def _open(self) -> None:
        """A socket of a new incarnation; the old one, and what its connection still delivers, is void at the service
        (AtriumService.receive)."""
        zmq = self._zmq
        if self.sock is not None:
            self.poller.unregister(self.sock)
            self.poller.unregister(self._mon)
            self.sock.disable_monitor()
            self._mon.close(0)
            self.sock.close(0)
            self._inc[3] += 1
        self.sock = self.ctx.socket(zmq.DEALER)
        self.sock.setsockopt(zmq.IDENTITY, P.route_id(self.name, P.incarnation(*self._inc)).encode())
        self.sock.setsockopt(zmq.LINGER, 1000)
        self.sock.setsockopt(zmq.SNDHWM, 0)
        self.sock.setsockopt(zmq.RCVHWM, 0)
        #: disconnects of the socket (ZMQ events, queued by its I/O thread before it reconnects)
        self._mon = self.sock.get_monitor_socket(zmq.EVENT_DISCONNECTED)
        self.sock.connect(self.address)
        self.poller.register(self.sock, zmq.POLLIN)
        self.poller.register(self._mon, zmq.POLLIN)  # (a disconnect ends a waiting poll)

    def send(self, msg: dict) -> None:
        if self.key is None or msg.get("t") == P.HELLO:
            self.sock.send(P.encode(msg))
            return
        msg["ctok"] = self.key  # (on the wire only: the caller's message is left as it was)
        try:
            self.sock.send(P.encode(msg))
        finally:
            del msg["ctok"]

    def wake(self) -> None:
        """Any thread: end a pending ``poll`` early. Coalesced: one pipe write per poll cycle however many callers ask,
        so a caller whose wake is already pending pays an attribute read, not a syscall (a write releases the
        interpreter lock, and its caller then waits for the woken thread to let it go).

        No wake is lost. A caller queues its work, then wakes. It skips the write only while ``_woken`` is set; the
        flag is set by a wake that writes right after, and cleared only by ``poll``, after its drain, before it returns
        to the caller that then runs every queued item (the pump: its jobs; any other poll of this thread is followed
        by a pump that polls without waiting while jobs are queued). So a skipped wake's work was queued before a clear
        that a poll returns after: that poll's caller runs it. A write that lands after the drain stays in the pipe and
        ends the next poll at once: at most one wake too many, never one too few."""
        if self._woken:
            return
        self._woken = True
        try:
            os.write(self._wake_w, b"x")
        except BlockingIOError:
            pass

    def poll(self, timeout_s: float) -> List[dict]:
        zmq = self._zmq
        self._thread = threading.get_ident()
        if self._switch:
            self._switch = False
            self._open()
        ev = dict(self.poller.poll(timeout=max(0, int(timeout_s * 1000))))
        if self._wake_r in ev:
            try:
                while os.read(self._wake_r, 4096):
                    pass
            except BlockingIOError:
                pass
        self._woken = False  # (after the drain, before the caller runs what is queued: ``wake``)
        out = []
        while True:
            try:
                raw = self.sock.recv(zmq.NOBLOCK)
            except zmq.Again:
                break
            out.append(P.decode(raw))
        while self._mon.getsockopt(zmq.EVENTS) & zmq.POLLIN:  # (after the reads: a frame may be the new connection's)
            self._mon.recv_multipart()
            self.breaks += 1
            self.broken = True
        if self.broken:
            return []
        _take_token(self, out)
        return out

    def mend(self) -> None:
        """The worker acted on the disconnect (degraded, or about to say hello again): a new socket, of a new
        incarnation, so that nothing the old connection still delivers is taken for this one's; polls return messages
        again. Off the polling thread (a lockstep point), the next poll opens it."""
        self.broken = False
        if self._thread in (None, threading.get_ident()):
            self._open()
        else:
            self._switch = True

    def close(self) -> None:
        try:
            self.sock.disable_monitor()
            self._mon.close(0)
            self.sock.close()
        finally:
            os.close(self._wake_r)
            os.close(self._wake_w)


class LoopbackHub:
    """An in-process service and its channels (tests): ``send`` runs the service's handler at once and queues what it
    answers on the addressed channels."""

    def __init__(self, service, clock: Optional[Callable[[], float]] = None):
        self.service = service
        self.clock = clock or time.monotonic
        self.channels = {}
        self.encode = True  # round-trip every message through msgpack, as on the wire

    def channel(self, name: str) -> "LoopbackChannel":
        ch = LoopbackChannel(self, name)
        self.channels[name] = ch
        return ch

    def deliver(self, outs) -> None:
        for name, m in outs:
            ch = self.channels.get(P.route_of(name)[0])  # (a RESET to an unrouted socket is addressed by its id)
            if ch is not None:
                ch.inbox.append(P.decode(P.encode(m)) if self.encode else m)

    def tick(self) -> None:
        self.deliver(self.service.stamp(self.service.tick(self.clock())))


class LoopbackChannel:
    def __init__(self, hub: LoopbackHub, name: str):
        self.hub = hub
        self.name = name
        self.inbox = collections.deque()
        self.breaks = 0
        self.broken = False
        self.key = None
        self.inc = P.incarnation("loopback", time.monotonic_ns(), time.time_ns(), 0)

    def disconnect(self) -> None:
        """Tests: the connection broke (as ``ZmqChannel`` sees it): what is queued is dropped, polls return nothing
        until ``mend``."""
        self.inbox.clear()
        self.breaks += 1
        self.broken = True

    def mend(self) -> None:
        self.broken = False
        self.inc = self.inc[:3] + (self.inc[3] + 1,)

    def send(self, msg: dict) -> None:
        if self.key is not None and msg.get("t") != P.HELLO:
            msg = {**msg, "ctok": self.key}
        if self.hub.encode:
            msg = P.decode(P.encode(msg))
        self.hub.deliver(self.hub.service.receive(P.route_id(self.name, self.inc), msg, self.hub.clock()))

    def wake(self) -> None:
        pass

    def poll(self, timeout_s: float) -> List[dict]:
        out = list(self.inbox)
        self.inbox.clear()
        if self.broken:
            return []
        _take_token(self, out)
        return out

    def close(self) -> None:
        pass
