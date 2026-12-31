# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A prefill stage's stall dump (``ATRIUM_SGL_P_STALL_DUMP_MS``, a probe; 0 = off): when one scheduler pass of the
stage lasts that long, faulthandler's own thread writes every Python stack of the process, even while a thread holds
the interpreter lock (a collection, a C call that keeps it). Armed at each pass's start (``before_process``) while
the stage has work, so the next pass re-arms or cancels it: one watchdog-thread start per pass on the host, nothing on
the GPU. After a dump the next pass appends one line naming the pass's wall-clock start and length (faulthandler's
own header carries neither). File: ``stall-<rank name>.txt`` in ``ATRIUM_LOG_DIR`` (stderr without one)."""

import faulthandler
import os
import sys
import time

from atrium.metrics.gcpause import GcPauses

#: dumps per process at most (one stall is one dump): bounds the file
MAX_DUMPS = 200


class StallDump:
    def __init__(self, ms: float, log_dir: str, name: str):
        self.s = ms / 1e3
        self.path = os.path.join(log_dir, f"stall-{name}.txt") if log_dir else ""
        self.f = open(self.path, "a") if self.path else sys.stderr
        self.t0 = 0.0  # (monotonic start of the armed pass; 0: not armed)
        self.wall0 = 0.0
        self.dumps = 0

    def arm(self, busy: bool) -> None:
        """The pass starts: the previous pass's dump (if it lasted ``s``) gets its line, then the timer restarts for
        this pass, or stays off while the stage has no work (an idle loop's passes are long by design)."""
        now = time.monotonic()
        if self.t0 and now - self.t0 >= self.s:
            faulthandler.cancel_dump_traceback_later()  # (joins the watchdog thread: its dump is complete)
            self.dumps += 1
            stamp = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(self.wall0)) + f".{int(self.wall0 * 1e3) % 1000:03d}"
            self.f.write(f"ATRIUM_SGL stall dump {self.dumps}: the pass from {stamp} lasted "
                         f"{(now - self.t0) * 1e3:.0f} ms (the stacks above)\n")
            self.f.flush()
        if busy and self.dumps < MAX_DUMPS:
            faulthandler.dump_traceback_later(self.s, repeat=False, file=self.f)
            self.t0, self.wall0 = now, time.time()
        elif self.t0:
            faulthandler.cancel_dump_traceback_later()
            self.t0 = 0.0

    def close(self) -> None:
        if self.t0:
            faulthandler.cancel_dump_traceback_later()
            self.t0 = 0.0
        if self.f is not sys.stderr:
            self.f.close()


def make(rank):
    """The stage's ``StallDump``, or None when ``ATRIUM_SGL_P_STALL_DUMP_MS`` is 0 (the default)."""
    from .settings import ConnectorSettings, PrefillSettings

    ms = PrefillSettings.read("stall_dump_ms")
    return StallDump(ms, ConnectorSettings.read("log_dir"), rank.cfg.name) if ms > 0 else None


class StageProbes:
    """A prefill stage's probes: the stall dump (``stall``, None when off) and the gc pauses (``gcp``)."""

    def __init__(self, rank):
        self.stall = make(rank)
        self.gcp = GcPauses.get()  # a collection holds the interpreter lock: every thread of the stage stops

    def start(self, sched) -> float:
        """Each pass's start (``before_process``): the stall dump's timer while the stage has work; the monotonic now."""
        if self.stall is not None:
            self.stall.arm(bool(sched.waiting_queue) or sched.cur_batch_for_debug is not None)
        return time.monotonic()
