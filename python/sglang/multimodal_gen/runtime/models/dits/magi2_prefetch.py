# SPDX-License-Identifier: Apache-2.0
"""Bounded prefetch of CPU-backed MAGI-2 experts for SM120."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock

import numpy as np
import torch

logger = logging.getLogger(__name__)

# Keep host weights immutable even for simultaneous or interrupted forwards.
_active = ContextVar("magi2_prefetched_experts", default=None)
_CHUNK = 32 << 20


def acquire_experts(experts):
    state = _active.get()
    if state is None:
        return None, None
    pending, submit = state
    job = pending.pop(experts, None)
    if job is None:
        return None, None
    ready, packed = job.result()
    torch.cuda.current_stream().wait_event(ready)
    return packed, submit


class ExpertPrefetch:
    def __init__(self, experts):
        self.experts = experts
        self._lock = Lock()
        self._staging = None
        self._inflight = [None, None]
        self._slot = 0

    @torch.no_grad()
    def _upload(self, stream, free, src, dst):
        with torch.cuda.device(stream.device), torch.cuda.stream(stream):
            stream.wait_event(free)
            for cpu, gpu in zip(src.host, dst, strict=True):
                buf = cpu.view(torch.uint8).view(-1).numpy()
                target = gpu.view(torch.uint8).view(-1)
                for offset in range(0, buf.size, _CHUNK):
                    i = self._slot
                    self._slot ^= 1
                    if self._inflight[i] is not None:
                        self._inflight[i].synchronize()
                    else:
                        self._inflight[i] = torch.cuda.Event()
                    part = buf[offset : offset + _CHUNK]
                    host = self._staging[i, : part.size]
                    np.copyto(host.numpy(), part, casting="no")
                    target[offset : offset + part.size].copy_(host, non_blocking=True)
                    self._inflight[i].record(stream)
            return stream.record_event(), dst

    @contextmanager
    def run(self, device):
        if not self._lock.acquire(blocking=False):
            token = _active.set(None)
            try:
                yield
            finally:
                _active.reset(token)
            return
        try:
            template = self.experts[0].host
            stream = torch.cuda.Stream(device=device)
            compute = torch.cuda.current_stream(device)
            slots = []
            try:
                if self._staging is None:
                    self._staging = torch.empty(
                        (2, _CHUNK), dtype=torch.uint8, device="cpu", pin_memory=True
                    )
                # The copy worker runs outside the caller’s inference-mode context.
                with torch.inference_mode(False):
                    for _ in range(2):
                        slots.append(
                            tuple(torch.empty_like(t, device=device) for t in template)
                        )
            except torch.OutOfMemoryError:
                slots.clear()
                logger.warning(
                    "MAGI-2 expert prefetch out of memory, streaming by head"
                )
                yield
                return

            pending = {}
            queue = iter(self.experts)

            def submit(slot):
                src = next(queue, None)
                if src is not None:
                    pending[src] = worker.submit(
                        self._upload, stream, compute.record_event(), src, slot
                    )

            token = _active.set((pending, submit))
            try:
                with ThreadPoolExecutor(max_workers=1) as worker:
                    # The upload futures own the slots until their last MoE use.
                    # Holding them through the trailing dense blocks wastes VRAM.
                    while slots:
                        submit(slots.pop())
                    yield
            finally:
                _active.reset(token)
                compute.wait_stream(stream)
                pending.clear()
        finally:
            self._lock.release()
