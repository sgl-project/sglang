# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The lock of a NIXL agent without STRICT sync, and its fence.

Such an agent is not thread-safe: every call into it (the notify hub's Python poller, and every call of
``nicagent.NixlAgent``, whose binding is reached through ``nicagent.FencedBinding`` only) holds the agent's lock
(``agent_lock``). A connect that does not return in time keeps the lock from its helper thread (``AgentLock.fence``):
until that thread ends, every other call on the agent is refused at once (``AgentFenced``) instead of entering the
agent beside it or waiting for it for good."""

import threading
import weakref
from typing import Optional

from atrium.mover.nic import NotPosted

__all__ = ["NO_LOCK", "AgentFenced", "AgentLock", "agent_lock"]

_LOCKS = {}
_LOCKS_MU = threading.Lock()


class _NoLock:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


NO_LOCK = _NoLock()


class AgentFenced(NotPosted):
    """A call on an agent that a connect past its time-out holds (``AgentLock.fence``): refused, not waited for."""


class AgentLock:
    """The lock of a NIXL agent without STRICT sync (module doc): re-entrant. ``fence(thread)``: ``thread`` (a
    connect's helper, past the caller's time-out) holds the agent; until it ends every call of another thread is
    refused at once (``AgentFenced``), including one already waiting for the lock. ``refused`` counts them."""

    def __init__(self):
        self._mu = threading.Lock()
        self._owner, self._depth = None, 0
        self._fence: Optional[threading.Thread] = None
        self.refused = 0

    def fence(self, thread: threading.Thread) -> None:
        self._fence = thread

    def fenced(self) -> bool:
        """Another thread's connect holds the agent (False once that thread ended)."""
        th = self._fence
        if th is None:
            return False
        if not th.is_alive():
            self._fence = None
            return False
        return th is not threading.current_thread()

    def __enter__(self):
        me = threading.get_ident()
        if self._owner == me:
            self._depth += 1
            return self
        while True:
            if self.fenced():
                self.refused += 1
                raise AgentFenced("the NIC agent is held by a connect that did not return in time")
            if self._mu.acquire(timeout=0.01):  # (returns as soon as it is free; the fence is looked at again)
                self._owner, self._depth = me, 1
                return self

    def __exit__(self, *exc):
        self._depth -= 1
        if not self._depth:
            self._owner = None
            self._mu.release()
        return False


def _remember(agent, lock):
    key = id(agent)
    try:
        ref = weakref.ref(agent, lambda _: _LOCKS.pop(key, None))
    except TypeError:
        def ref():
            return agent  # a binding without weak references must keep its identity alive
    _LOCKS[key] = ref, lock


def agent_lock(nixl_agent, register: bool = False, alias=None):
    """The lock every call on ``nixl_agent`` holds; unregistered STRICT agents get ``NO_LOCK``.

    Entries expire with their agents. ``alias`` is another object for the same binding and lock.
    """
    with _LOCKS_MU:
        entry = _LOCKS.get(id(nixl_agent))
        lk = entry[1] if entry is not None and entry[0]() is nixl_agent else None
        if lk is None and register:
            lk = AgentLock()
            _remember(nixl_agent, lk)
        if lk is not None and alias is not None:
            _remember(alias, lk)
    return lk or NO_LOCK
