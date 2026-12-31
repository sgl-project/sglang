# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The service's own slow steps, one line each (``--tail-trace-ms``, off by default; installed only by the service
entry point, ``main.tail_trace``): a message's ``receive()`` (its ``handle()``) and a garbage collection that took
longer than the threshold, and every full (generation 2) collection. Each line has its start and end in epoch ms from the wall clock (``time.time``, the clock
the engines log epoch ms with), so a prefill stage's ``failed cause=grant_expired`` line can be joined with what the
service was doing just before it.

Off, nothing here exists: no wrapper, no callback, no clock read. On, a message costs two ``perf_counter`` reads, and a
line is formatted only past the threshold. No waits, locks or messages; nothing here is decided on."""

import gc
import time

from atrium.service import protocol as P


class TailTrace:
    def __init__(self, svc, threshold_ms, emit=None):
        self.svc, self.thr = svc, threshold_ms / 1e3
        self.emit = emit or (lambda line: print(line, flush=True))
        self.receive, svc.receive = svc.receive, self.received
        self._gc0 = None
        gc.callbacks.append(self._gc)

    def _line(self, what, dw, extra):
        end = time.time() * 1e3
        self.emit(f"[atrium-svc] TAIL {what} start_ms={end - dw * 1e3:.3f} end_ms={end:.3f} dur_ms={dw * 1e3:.3f} "
                  + extra)

    def received(self, ident, msg, now):
        t, w0 = msg.get("t"), time.perf_counter()
        out = self.receive(ident, msg, now)
        dw = time.perf_counter() - w0
        if dw > self.thr:
            self._line("msg", dw, f"t={t} from={P.route_of(ident)[0]} req={msg.get('req', '-')}")
        return out

    def _gc(self, phase, info):
        if phase == "start":
            self._gc0 = time.perf_counter()
            return
        if self._gc0 is None:
            return
        dw, g = time.perf_counter() - self._gc0, info.get("generation", 0)
        if dw > self.thr or g == 2:
            self._line("gc", dw, f"gen={g} collected={info.get('collected', 0)} "
                       f"uncollectable={info.get('uncollectable', 0)}")
