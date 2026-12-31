# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native scheduler publications; only their background consumers wait or emit log records."""
import collections
import logging
import os
import queue
import select
import sys
import threading
import time
import weakref


class PostQueue:
    """CPython deque publication with a nonblocking pipe wake only when the consumer sleeps.

    The GIL already held by Python callers orders append, the sleeping flag and the consumer's recheck.
    Producers never acquire the consumer's lock; the read end belongs to one background consumer.
    """

    def __init__(self):
        self.items = collections.deque()
        self.read_fd, self.write_fd = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
        self.poller = select.poll()  # (not select.select: a process past FD_SETSIZE fds numbers the pipe past it)
        self.poller.register(self.read_fd, select.POLLIN)
        self.sleeping = False

    def put(self, item):
        self.items.append(item)
        self.wake()

    def wake(self):
        if self.sleeping:
            self.sleeping = False
            try:
                os.write(self.write_fd, b"\1")
            except BlockingIOError:
                pass  # an unread wake already covers the new item

    def get_nowait(self):
        if self.items:  # (one consumer: what it saw stays until it pops)
            return self.items.popleft()
        raise queue.Empty

    def get(self, block=True, timeout=None):
        items = self.items
        if items or not block:
            return self.get_nowait()
        end = None if timeout is None else time.monotonic() + timeout
        while True:
            self.sleeping = True  # (before the recheck: a put after it sees the flag and wakes the pipe)
            flush_logs()
            if items:
                self.sleeping = False
                return items.popleft()
            left = None if end is None else max(0, end - time.monotonic()) * 1e3  # (poll's ms: 0 returns at once)
            readable = self.poller.poll(left)
            self.sleeping = False
            if not readable:
                raise queue.Empty
            try:
                os.read(self.read_fd, 4096)
            except BlockingIOError:
                pass

    def empty(self):
        return not self.items

    def close(self):
        """After the consumer joined; never part of a batch publication."""
        if self.read_fd >= 0:
            os.close(self.read_fd)
            os.close(self.write_fd)
            self.read_fd = self.write_fd = -1


class Signal:
    """Native batch completion: set/is_set publish a field; only background callers may wait."""

    def __init__(self):
        self.ready = False

    def set(self):
        self.ready = True

    def is_set(self):
        return self.ready

    def wait(self, timeout=None):
        end = None if timeout is None else time.monotonic() + timeout
        while not self.ready:
            left = None if end is None else end - time.monotonic()
            if left is not None and left <= 0:
                return False
            time.sleep(0.001 if left is None else min(0.001, left))
        return True


_schedulers = {}
_logs = collections.deque()
_wake, _wake_lock = [], threading.Lock()


def wake_pipe():
    """The process's pipe for finished notify groups (``NotifyHub.quiet_release``): one per process, as ``_notify.c``'s
    done fd is, so a hub made again (one per test) takes it again. Both ends nonblocking: a second reader may take the
    byte first."""
    with _wake_lock:
        if not _wake:
            _wake.extend(os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC))
        return tuple(_wake)


def register_scheduler(owner):
    """Startup: this native poster belongs to the current Python scheduler thread."""
    _schedulers[threading.get_ident()] = weakref.ref(owner)


def unregister_scheduler(owner):
    ident = threading.get_ident()
    ref = _schedulers.get(ident)
    if ref is not None and ref() is owner:
        del _schedulers[ident]


def flush_logs():
    """Load/landing thread: formatting and logging handler locks stay off the scheduler."""
    while _logs:
        try:
            logger, method, args, kwargs = _logs.popleft()
        except IndexError:  # (the other consumer took the last record)
            return
        getattr(logger, method)(*args, **kwargs)


class DeferredLogger:
    """Ordinary logging unless a native poster owns the calling scheduler thread."""

    def __init__(self, name):
        self.logger = logging.getLogger(name)

    def __getattr__(self, method):
        if method not in ("debug", "info", "warning", "error", "critical", "exception", "log"):
            return getattr(self.logger, method)
        ref = _schedulers.get(threading.get_ident())
        owner = None if ref is None else ref()
        if owner is None:
            return getattr(self.logger, method)

        def emit(*args, **kwargs):  # (no level test here: a logger's level cache may take logging's lock)
            if method == "exception":
                kwargs.setdefault("exc_info", True)
            if kwargs.get("exc_info") is True:
                kwargs["exc_info"] = sys.exc_info()
            _logs.append((self.logger, method, args, kwargs))
            wake = getattr(owner, "log_wake", None)
            if wake is not None:
                wake()

        return emit
