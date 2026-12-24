"""Diagnostic only: one JSON line per launched micro-batch of a PP prefill stage.

Host times are time.monotonic(), one clock for every stage on the host. GPU times
come from timing events and are converted to that clock with a base event."""

from __future__ import annotations

import json
import os
import queue
import threading
import time
from collections import deque

import torch


# Per sender thread: seconds launching packs, waiting for them, planning and writing, then batches and bytes.
SEND = threading.local()


def send_stats() -> list:
    if not hasattr(SEND, "stats"):
        SEND.stats = [0.0, 0.0, 0.0, 0.0, 0, 0]
    return SEND.stats


class PPStepTrace:
    current = None
    MARKS = ("start", "window", "ingest", "boot", "admit", "proxy", "launch", "sent", "end")

    @classmethod
    def create(cls, pp_rank: int):
        path = os.environ.get("SGLANG_M31_STEP_TRACE_DIR")
        cls.current = cls(path, pp_rank) if path else None
        return cls.current

    def __init__(self, path: str, pp_rank: int):
        os.makedirs(path, exist_ok=True)
        self.file = open(os.path.join(path, f"pp{pp_rank}-{os.getpid()}.jsonl"), "a")
        self.lines: queue.SimpleQueue = queue.SimpleQueue()
        threading.Thread(target=self._write, daemon=True).start()
        self.pending: deque = deque()
        self.iteration = 0
        self.marks: list = []
        self.gpu = None
        self.base = None
        self.base_time = 0.0

    def _write(self) -> None:
        while True:
            self.file.write(self.lines.get() + "\n")
            if self.lines.empty():
                self.file.flush()

    def begin(self) -> None:
        self.iteration += 1
        self.marks = [time.monotonic()]
        self.gpu = None

    def mark(self) -> None:
        self.marks.append(time.monotonic())

    def forward_start(self) -> None:
        event = torch.cuda.Event(enable_timing=True)
        event.record(torch.cuda.current_stream())
        self.gpu = [event, None]

    def forward_end(self) -> None:
        event = torch.cuda.Event(enable_timing=True)
        event.record(torch.cuda.current_stream())
        self.gpu[1] = event

    def note(self, kind: str, **fields) -> None:
        self.lines.put(json.dumps(dict(k=kind, t=round(time.monotonic(), 5), **fields)))

    def end(self, batch, prefixes, blocked) -> None:
        """At the end of an iteration that launched ``batch``."""
        self.mark()
        rows = [
            (
                req.rid[-12:],
                req.extend_end - prefix,
                prefix,
                int(req is batch.chunked_req),
            )
            for req, prefix in zip(batch.reqs, prefixes)
        ]
        self.pending.append(
            (self.iteration, batch.forward_iter, self.marks, self.gpu, blocked, rows)
        )
        self.drain()

    def _rebase(self) -> None:
        event = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(self.stream):
            event.record()
        event.synchronize()
        self.base, self.base_time = event, time.monotonic()

    def drain(self) -> None:
        if self.base is None:
            self.stream = torch.cuda.Stream()
            self._rebase()
        while self.pending and self.pending[0][3][1].query():
            iteration, forward_iter, marks, gpu, blocked, rows = self.pending.popleft()
            t = [self.base_time + self.base.elapsed_time(e) / 1e3 for e in gpu]
            self.lines.put(
                json.dumps(
                    dict(
                        k="step",
                        i=iteration,
                        f=forward_iter,
                        m=[round(x, 5) for x in marks],
                        g=[round(x, 5) for x in t],
                        b=blocked,
                        r=rows,
                    )
                )
            )
        if time.monotonic() - self.base_time > 60:
            if not self.pending:
                self._rebase()
