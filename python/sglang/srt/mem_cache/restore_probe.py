"""Optional rank-zero HiCache timing. Never wait for a pending transfer."""

import logging
import time
from collections import deque

logger = logging.getLogger(__name__)


class RestoreProbe:
    """Sample the dedicated H2D stream. All event pairs use that stream."""

    def __init__(self, device, limit=32):
        self.device = device
        self.pending = deque()
        self.limit = limit

    def poll(self):
        while self.pending:
            sample, completion, submit_ms = self.pending[0]
            if not completion.finish_event.query():
                break
            self.pending.popleft()
            start, end = completion.start_event, completion.finish_event
            logger.info(
                "M31_RESTORE start=%.6f tokens=%d fence=%s wait_ms=%.3f "
                "prep_gap_ms=%.3f layer0_ms=%.3f copy_ms=%.3f submit_ms=%.3f",
                sample.timestamp,
                sample.tokens,
                sample.fence,
                sample.before.elapsed_time(sample.after),
                sample.after.elapsed_time(start),
                start.elapsed_time(sample.layer0),
                start.elapsed_time(end),
                submit_ms,
            )

    def begin(self, stream, tokens):
        self.poll()
        if len(self.pending) >= self.limit:
            return None
        return _Sample(self.device, stream, tokens)

    def finish(self, sample, completion):
        if completion.timing_enabled and sample.layer0_recorded:
            elapsed = (time.perf_counter() - sample.cpu_start) * 1000
            self.pending.append((sample, completion, elapsed))


class _Sample:
    def __init__(self, device, stream, tokens):
        self.stream = stream
        self.tokens = tokens
        self.layer0_recorded = False
        self.before = device.Event(enable_timing=True)
        self.after = device.Event(enable_timing=True)
        self.layer0 = device.Event(enable_timing=True)
        self.timestamp = time.time()
        self.cpu_start = time.perf_counter()
        self.before.record(stream)

    def mark_wait(self, fence):
        self.fence = fence
        self.after.record(self.stream)

    def wrap(self, complete):
        def on_layer_done(layer):
            if layer == 0:
                # Includes the packed index gather, scatter and other pools
                # submitted for the first layer. This bounds the gather cost.
                self.layer0.record(self.stream)
                self.layer0_recorded = True
            return complete(layer)

        return on_layer_done
