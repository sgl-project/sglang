# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixed native timestamp storage and an asynchronous diagnostic consumer.

Nothing here is imported with grant tracing off. Record methods allocate no trace storage after boot; a full
registry counts overflow without replacing a live row. Only the diagnostic consumer formats logs. Clock anchors
are one adjacent MONOTONIC/REALTIME pair per process; cross-node alignment assumes synchronized realtime clocks
and negligible drift over the trace window. Zero means not observed at emission. An expiry can emit at first need
while a pool callback is still pending.
"""

import hashlib
import importlib.util
import logging
import os
from pathlib import Path
import subprocess
import sysconfig
import threading
import time

from atrium import prebuilt

ADMIT, PLAN, HAND, LATE, RETURN, FENCE, EXPIRE = range(7)
SERVICE_RX, SERVICE_TX, SENDER_MONO, SENDER_REAL, SERVICE_MONO, SERVICE_REAL, FORWARD, NEED, DONE = range(7, 16)
FIELDS = ("admit_ns", "plan_ns", "hand_ns", "late_ns", "return_ns", "fence_ns", "expire_ns",
          "service_rx_ns", "service_tx_ns", "sender_mono_ns", "sender_real_ns", "service_mono_ns", "service_real_ns",
          "forward_ns", "need_ns")
_MODULE = None
LOG = logging.getLogger("atrium.grant_trace")


def recorder(stage, directory=None, capacity=65536):
    """Startup only: build/load the recorder, then allocate every row, wire buffer and cached row pointer."""
    global _MODULE
    if _MODULE is None:
        root = Path(__file__).parent
        src = root / "_granttrace.c"
        digest = hashlib.sha256(src.read_bytes() + (root / "_granttrace.h").read_bytes()
                                + sysconfig.get_config_var("SOABI").encode()).hexdigest()[:16]
        output = Path(directory or Path.home() / ".cache/atrium")
        output.mkdir(parents=True, exist_ok=True)
        name = "granttrace_" + digest + sysconfig.get_config_var("EXT_SUFFIX")
        target = Path(prebuilt.find(name) or output / name)
        if not target.exists():
            temporary = target.with_name(target.name + "." + str(os.getpid()))
            try:
                subprocess.run([os.environ.get("CC", "cc"), "-O2", "-shared", "-fPIC",
                                "-I" + sysconfig.get_path("include"), str(src), "-o", str(temporary)],
                               check=True, capture_output=True, text=True)
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
        spec = importlib.util.spec_from_file_location("_granttrace", target)
        _MODULE = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_MODULE)
    return _MODULE.Recorder(capacity, stage)


def bucket(ns):
    """Eight log bins [.25,.5,1,2,4,8,16,32,64] ms; under/overflow saturate at the end bins."""
    return min(7, max(0, (max(1, abs(ns)) // 250000).bit_length() - 1))


class Reporter:
    """A consumer independent of the pool, scheduler and native threads. No producer wakes or waits for it."""

    def __init__(self, rec, interval=30.0, emit=None):
        self.rec, self.interval = rec, interval
        self.emit = emit or LOG.info
        self.mono, self.real, _, _, _, self.stage = rec.info()
        self.hist = [[0] * 8 for _ in range(3)]
        self.missing = [0, 0, 0]
        self.negative = [0] * 8
        self.early = 0
        self.count = self.grants = 0
        self.stopped = False
        self.thread = None
        self.anchor = f"GRANT_TRACE_ANCHOR stage={self.stage} pid={os.getpid()} mono_ns={self.mono} real_ns={self.real}"

    def collect(self):
        if self.anchor is not None:
            self.emit(self.anchor)
            self.anchor = None
        for ref, batch, seq, t, taken, returned, granted, previous, current in self.rec.drain():
            self.count += 1
            # Sender and receiver can be on different nodes. Align by the recorded realtime anchors.
            admit = t[ADMIT] + t[SENDER_REAL] - t[SENDER_MONO] - self.real + self.mono if t[ADMIT] else 0
            values = ((t[PLAN] - admit) if t[PLAN] and admit else None,
                      (t[LATE] - t[PLAN]) if t[LATE] and t[PLAN] else None,
                      (t[PLAN] - t[FENCE]) if t[PLAN] and t[FENCE] else None)
            for i, value in enumerate(values):
                if value is None:
                    self.missing[i] += 1
                else:
                    self.hist[i][bucket(value)] += 1
            if values[2] is not None and values[2] < 0:
                self.early += 1
                self.negative[bucket(values[2])] += 1
            self.grants += bool(granted)
            outcome = "expired" if t[EXPIRE] else "too_late" if returned and not taken else "granted"
            if outcome != "granted" or granted and self.grants % 64 == 0:
                times = " ".join(f"{key}={value}" for key, value in zip(FIELDS, t))
                expiry = t[EXPIRE] - t[FENCE] if t[EXPIRE] and t[FENCE] else -1
                need = t[NEED] - t[FENCE] if t[NEED] and t[FENCE] else -1
                self.emit(f"GRANT_TRACE req={ref} stage={self.stage} batch={batch} seq={seq} outcome={outcome} "
                          f"{times} fence_expire_ns={expiry} fence_need_ns={need} "
                          f"previous={previous} current={current}")

    def interval_line(self):
        _, _, allocations, overflow, active, _ = self.rec.info()
        hist = " ".join(f"{name}=" + ",".join(map(str, values)) for name, values in
                        zip(("admit_plan", "plan_late", "fence_plan"), self.hist))
        self.emit(f"GRANT_TRACE_HIST stage={self.stage} n={self.count} {hist} "
                  f"missing={','.join(map(str, self.missing))} early={self.early} "
                  f"fence_plan_negative={','.join(map(str, self.negative))} active={active} "
                  f"overflow={overflow} storage_allocations={allocations}")
        self.hist = [[0] * 8 for _ in range(3)]
        self.missing = [0, 0, 0]
        self.negative = [0] * 8
        self.count = self.early = 0

    def start(self):
        self.thread = threading.Thread(target=self.run, name="atrium-grant-trace", daemon=True)
        self.thread.start()

    def run(self):
        next_log = time.monotonic() + self.interval
        while not self.stopped:
            self.collect()
            if time.monotonic() >= next_log:
                self.interval_line()
                next_log = time.monotonic() + self.interval
            time.sleep(0.05)
        self.collect()
        self.interval_line()
