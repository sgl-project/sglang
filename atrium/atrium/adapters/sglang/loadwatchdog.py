# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ATRIUM_SGL_P_LOAD_WATCHDOG: a load can never stop the forward.

The notify thread's status call takes the NIXL agent's mutex (STRICT), so whatever holds that mutex (a deregistration
whose CUDA call waits for the GPU, a call that never returns) held the forward's layer wait and the group's deadline.
``LoadWatchdog`` starts the native watchdog (``_notify.c`` header): a group still pending a grace past its deadline is
claimed expired with no NIXL call and its flags are stored; a failed group's flags are stored at its failure, not at
its QUIET. So a READ of a failed group may still land after the forward: ``LoadQuarantine`` keeps the pages it targets
out of the engine's allocator until QUIET instead. With or without it no Python thread releases a
STRICT agent's transfer handle (``NotifyHub.release_off_python``): NIXL's binding of releaseXferReq waits for the
agent's mutex holding the interpreter lock, which stopped every Python thread of the process behind the holder. Reaps
and the mover's releases (``nic.release``) hand them to the notify thread (``an_release_later``), which releases them
after its pass. SGLang's linker hook, on the scheduler thread,
asks ``keeps(rid)`` for every request whose load failed after the failure consensus, on every rank, withholds that
token range of the request's row from its free and hands the withheld slots to ``put``; once per step it frees what
``take(n)`` returns, ``n`` being ``ready()`` reduced by MIN over the attention groups (every rank gives back the same
slots). A late write lands only in pages nobody reads; the retry gets fresh ones."""

import ctypes
import collections
from typing import Dict, List, Optional, Tuple

from atrium.mover import nic



class LoadWatchdog:
    """The process's native watchdog over ``hub``'s groups (process-wide, like the notify thread)."""

    def __init__(self, hub, grace_s: float = 1.0):
        L = self.lib = hub.lib
        L.an_watchdog_start.argtypes, L.an_watchdog_start.restype = [ctypes.c_int64], ctypes.c_int
        L.an_watchdog_stats.argtypes, L.an_watchdog_stuck.restype = [ctypes.POINTER(ctypes.c_uint64)], ctypes.c_int
        r = L.an_watchdog_start(int(grace_s * 1e9)) if hub.native else -1  # (the grace: at least 4 poll intervals)
        if r:
            raise RuntimeError(f"load watchdog not started ({r}; {hub.why})")
        L.an_released.restype = ctypes.c_uint64
        hub.release_off_python()  # (the hub's from its ABI probe on; here for a hub that made none)

    def stuck(self) -> bool:  # (the notify thread made no pass for the grace with groups: no load posts)
        return bool(self.lib.an_watchdog_stuck())

    def stats(self) -> dict:
        a = (ctypes.c_uint64 * 5)()
        self.lib.an_watchdog_stats(a)
        return dict(zip(("load_watchdog_expired", "load_watchdog_dropped", "load_watchdog_isolations",
                         "load_watchdog_nomem", "load_watchdog_stuck"), a), load_watchdog_released=self.lib.an_released())

    def stop(self) -> None:  # (tests)
        self.lib.an_watchdog_stop()
        nic.RELEASE = None


class _Never:
    quiet = False  # (slots put without a range asked: kept for the process's life)


class LoadQuarantine:
    def __init__(self, stats):
        self.stats = stats
        #: rid -> (its started batch's group, first token, end token) of its load
        self.ranges: Dict[str, tuple] = {}
        #: rid -> the group whose reads may write its withheld slots (asked by ``keeps``, until ``put``)
        self.kept: Dict[str, object] = {}
        self.fifo: collections.deque = collections.deque()

    def started(self, group, jobs: dict, page_size: int) -> None:
        """A batch's start: each request's (plan, device pages, pages read, ...) job, its group."""
        for rid, job in jobs.items():
            self.ranges[rid] = (group, job[1] * page_size, (job[1] + job[2]) * page_size)

    def forget(self, rid: str) -> None:
        self.ranges.pop(rid, None)

    def keeps(self, rid: str) -> Optional[Tuple[int, int]]:
        """The engine, at a batch's result, for a request whose load failed after the consensus: the token range of
        its row this rank's reads target (None: no load of it here)."""
        e = self.ranges.pop(rid, None)
        if e is None:
            return None
        self.kept[rid] = e[0]
        return e[1], e[2]

    def put(self, rid: str, slots: dict) -> None:
        """The engine's release of ``rid``'s row: the slots it withheld, by pool, kept until the group is quiet."""
        group = self.kept.pop(rid, None)
        if group is None:
            group = _Never()
            self.stats["quarantine_unknown"] += 1
        n = sum(len(s) for s in slots.values())
        self.fifo.append((group, slots, n))
        self.stats["quarantined_slots"] += n
        self.stats["quarantine_held"] += n

    def ready(self) -> int:
        """Entries at the head whose group is quiet (nothing can write their slots any more)."""
        k = 0
        for group, _, _ in self.fifo:
            if not group.quiet:
                break
            k += 1
        return k

    def clear(self) -> None:
        """The engine's allocator was cleared (an idle flush): every withheld slot is free with it."""
        self.stats["quarantine_held"] -= sum(e[2] for e in self.fifo)
        self.fifo.clear()
        self.kept.clear()

    def take(self, n: int) -> List[dict]:
        out = []
        for _ in range(n):
            _, slots, k = self.fifo.popleft()
            self.stats["quarantine_reaped"] += k
            self.stats["quarantine_held"] -= k
            out.append(slots)
        return out
