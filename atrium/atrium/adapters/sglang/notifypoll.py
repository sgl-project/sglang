# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Python poller of notify groups (``notify``'s fallback when its native thread cannot be used): ``PyPoller`` is a
part of ``notify.NotifyHub`` and works on the hub's words, groups and locks; same states, flags, request bytes and
post-read checks as ``_notify.c``."""
import ctypes
import logging
import time

import numpy as np

from atrium.mover.nic import notfound_quiet, sent_nothing, unquiet_stop

from .agentlock import AgentFenced, agent_lock

log = logging.getLogger(__name__)

DONE, FAILED, DEADLINE, CANCELLED, QUIET, ERRED = 1, 2, 3, 4, 0x100, 0x200
EXPIRED = 5  # (the native watchdog: _notify.c header)
NIXL_ERR_NOT_FOUND = -4  # (nixl_types.h: the one post status that proves nothing went out)


class PyPoller:
    """``NotifyHub``'s Python poller (the hub's ``words``, ``_py``, ``_mu``, ``_py_mu``, ``at_quiet``, ``stats``)."""

    def _py_state(self, agent, h) -> int:
        """0 done, 1 in progress, -1 failed. A binding that raises for a handle (NIXL_ERR_REMOTE_DISCONNECT, say)
        reports its transfer failed: the group fails and every wait on it is released, as for an ERR state."""
        if self._py_status is not None:
            return int(self._py_status(id(agent), h))
        try:
            with agent_lock(agent):
                st = agent.check_xfer_state(h)
        except AgentFenced:  # (a connect holds the agent: not known, so in progress; nothing is released)
            self.stats["status_fenced"] = self.stats.get("status_fenced", 0) + 1
            return 1
        except Exception:  # noqa: BLE001 - the transfer failed (the binding's way of saying so)
            self.stats["status_raised"] = self.stats.get("status_raised", 0) + 1
            return -1
        return 0 if st == "DONE" else (1 if st == "PROC" else -1)

    def _py_store(self, g, layers: np.ndarray) -> None:
        """Flags of ``layers`` (those not stored yet), with their times when the group keeps them."""
        new = layers[self.words.arr[g.w0 + layers] != g.seq]
        if new.size:
            if g.stamps is not None:
                g.stamps[new] = time.monotonic_ns()
            self.words.arr[g.w0 + new] = g.seq

    def _py_post(self, agent, h) -> int:
        """Post a prepared check: 0 / 1 posted, -1 failed once NIXL had it (some words may have gone out), -2 refused
        with nothing sent (a fenced agent, a stale remote: ``nic.sent_nothing``)."""
        if self._py_post_fn is not None:  # (tests: a status as nixlAgent::postXferReq returns it)
            try:
                r = int(self._py_post_fn(id(agent), h))
            except BaseException:  # noqa: BLE001 - raised once the runtime had it: as a failed post
                return -1
            return -2 if r == NIXL_ERR_NOT_FOUND and notfound_quiet() else (-1 if r < 0 else r)
        try:
            with agent_lock(agent):
                return -1 if agent.transfer(h) == "ERR" else 1
        except BaseException as e:  # noqa: BLE001 - not posted, or posted in part: told apart below
            return -2 if sent_nothing(e) else -1

    def _py_checks(self, g, cur: int) -> None:
        """One pass over a group's checks (``_notify.c``'s rules): posted once the group is closed and their request's
        data reads all ended without failure; ended unposted once the group ended or the request failed."""
        busy = {g._handles[k][2] >> 16 for k, t in enumerate(g._term) if not t}
        for c in g._checks[:g._csent]:
            if c[5] == 2:
                continue
            rq, lay = c[2] >> 16, c[2] & 0xFFFF
            if c[5] == 0:
                if not cur and (not g._pclosed or rq in busy):
                    continue
                if cur or g.rfail[rq]:
                    c[5] = 2
                    g._left[lay] -= 1
                    continue
                if (r := self._py_post(c[0], c[1])) < 0:
                    if r == -1:  # (its memory is the caller's: it cannot be kept from here)
                        unquiet_stop("check", len(c[4]), "post-read check", group=g.seq)
                    g.rfail[rq] = g.rfail[rq] or 3
                    c[5] = 2
                    g._left[lay] -= 1
                    continue
                c[5] = 1
            s = self._py_state(c[0], c[1])
            if s == 1:
                continue
            c[5] = 2
            if s != 0:
                g.rfail[rq] = g.rfail[rq] or 3
            elif any(int(v) != w for v, w in zip(np.ctypeslib.as_array(
                    (ctypes.c_uint64 * len(c[4])).from_address(c[3])), c[4])):
                g.rfail[rq] = g.rfail[rq] or 2
            g._left[lay] -= 1

    @staticmethod
    def _py_late(g) -> None:
        """Deadline of a per-request group: the requests whose reads did not all end (all of them while it is open)."""
        if not g._pclosed:
            g.rfail[:] = 1
            return
        for k, t in enumerate(g._term):
            if not t:
                g.rfail[g._handles[k][2] >> 16] = g.rfail[g._handles[k][2] >> 16] or 1
        for c in g._checks[:g._csent]:
            if c[5] != 2:
                g.rfail[c[2] >> 16] = g.rfail[c[2] >> 16] or 1

    def py_poll(self) -> None:
        """One pass over the groups polled in Python (the rank's pool thread calls this while any is live)."""
        with self._mu:
            groups = list(self._py)
        if not groups:
            return
        arr = self.control
        finished = []
        with self._py_mu:
            for g in groups:
                # QUIET is our last word write, and a pass that writes it takes the group out of _py under this lock: a
                # saved snapshot may outlive that pass, reap and reuse, so it skips a group no longer ours
                if g not in self._py or not self.owns_words(g):
                    continue
                self.stats["py_polls"] += 1
                st_i = g.w0
                anyerr = False
                for k in range(len(g._term)):
                    if g._term[k]:
                        continue
                    agent, h, l = g._handles[k]
                    s = self._py_state(agent, h)
                    if s == 1:
                        continue
                    g._term[k] = 1 if s == 0 else 2
                    if s != 0:
                        if g.rfail is None:
                            anyerr = True
                            continue
                        self.stats["load_reads_unquiet"] = self.stats.get("load_reads_unquiet", 0) + 1
                        if not g.rfail[l >> 16]:  # (one line per request: the READ that failed it first)
                            log.error("ATRIUM_SGL P: load seq %s request_index %d layer %d: READ ended in error; "
                                      "its request computes, its pages go back to the engine (load_reads_unquiet)",
                                      g.seq, l >> 16, l & 0xFFFF)
                        g.rfail[l >> 16] = g.rfail[l >> 16] or 1  # (its request: the layer ends as for a landed one)
                    g._left[l & 0xFFFF] -= 1
                if g._checks:
                    self._py_checks(g, int(arr[st_i]) & 0xFF)
                allterm = g._pclosed and all(g._term) and (not g._checks or all(c[5] == 2 for c in g._checks))
                cur = int(arr[st_i]) & 0xFF
                if cur == 0:
                    if anyerr:
                        arr[st_i] = FAILED
                    else:
                        ready = g._pseal & (g._left == 0)  # sealed layers whose transfers all landed: their flags
                        if ready.any():
                            self._py_store(g, np.flatnonzero(ready))
                        if allterm and ready.all():
                            arr[st_i] = DONE
                        elif time.monotonic() - g._t0 >= g.deadline_s:
                            if g.rfail is not None:
                                self._py_late(g)
                            arr[st_i] = DEADLINE
                    cur = int(arr[st_i]) & 0xFF
                if anyerr and cur:  # (error path: a handle ended in error, stored before QUIET)
                    arr[st_i] = int(arr[st_i]) | ERRED
                if cur not in (0, DONE) and (allterm or not self.at_quiet):
                    self._py_store(g, np.arange(g.nlayers))
                if cur != 0 and allterm:
                    arr[st_i] = int(arr[st_i]) | QUIET
                    finished.append(g)
            if finished:
                with self._mu:
                    for g in finished:
                        self._py.remove(g)  # reap may reuse its range only after this pass
        if finished:
            self.wake()
