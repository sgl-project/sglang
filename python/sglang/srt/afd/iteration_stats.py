"""Sample the A worker's full decode iteration on its execution stream."""

import logging
import time

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)


class AFDIterationStats:
    """Include draft, verify, accept and draft-extend work queued by run_batch.

    Stream elapsed time includes existing stream waits and host launch gaps, but
    excludes prior queued work and independent result-copy streams. PP ranks
    describe their local stage, not the latency of the entire pipeline.
    """

    def __init__(self, instance, tp_rank, spec_algorithm, pp_rank, pp_size):
        self._identity = (instance, tp_rank, spec_algorithm, pp_rank, pp_size)
        self._start = torch.cuda.Event(enable_timing=True)
        self._end = torch.cuda.Event(enable_timing=True)
        self._stream = None
        self._pending = False
        self._active = False
        self._steps = 0
        self._samples = 0
        self._elapsed_ms = 0.0
        self._last_log = time.monotonic()
        self._log_interval = envs.SGLANG_AFD_BALANCE_LOG_INTERVAL_S.get()

    def begin(self, forward_mode, stream):
        if self._pending and self._end.query():
            self._elapsed_ms += self._start.elapsed_time(self._end)
            self._samples += 1
            self._pending = False
        now = time.monotonic()
        if now - self._last_log >= self._log_interval:
            if self._samples:
                logger.info(
                    "AFD balance: role=A scope=iteration instance=%d tp_rank=%d "
                    "spec_algorithm=%s pp_rank=%d pp_size=%d mode=DECODE "
                    "samples=%d stream_ms=%.3f",
                    *self._identity,
                    self._samples,
                    self._elapsed_ms / self._samples,
                )
            self._samples = 0
            self._elapsed_ms = 0.0
            self._last_log = now
        if not forward_mode.is_decode():
            return
        self._steps += 1
        if not self._pending and self._steps % 32 == 0:
            self._stream = stream
            self._start.record(stream=stream)
            self._active = True

    def end(self):
        if self._active:
            self._end.record(stream=self._stream)
            self._active = False
            self._pending = True
