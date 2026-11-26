"""Optional whole-forward AFD wait diagnostics, not GPU utilization."""

import logging
import math
import time
from collections import defaultdict

import torch

from sglang.kernels.ops.communication.timestamp import record_timestamp
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)


class AFDBalanceStats:
    """Measure exposed waits across every MoE layer on one execution stream.

    A waits include result transport/combine; fused F observes CTA 0's input
    readiness. Between-forward gaps may include scheduling or other GPU work.
    Neither these gaps nor one minus the wait fraction measure GPU utilization.
    """

    def __init__(self, role, device, num_lanes, num_layers, *, rank, scope="forward"):
        self._log_interval = envs.SGLANG_AFD_BALANCE_LOG_INTERVAL_S.get()
        if not math.isfinite(self._log_interval) or self._log_interval <= 0:
            raise ValueError(
                "SGLANG_AFD_BALANCE_LOG_INTERVAL_S must be finite and positive"
            )
        self.role = role
        self.rank = rank
        self.scope = scope
        self._num_layers = num_layers
        self._window_offset = num_lanes * num_layers * 2
        self._buffer = torch.zeros(
            self._window_offset + 3, dtype=torch.int64, device=device
        )
        self.timestamps = self._buffer[: self._window_offset].view(
            num_lanes, num_layers, 2
        )
        self._host = torch.empty_like(self._buffer, device="cpu", pin_memory=True)
        self._ready = torch.cuda.Event()
        self._pending = None
        self._steps = 0
        self._sample_forward = False
        self._last_log = time.monotonic()
        self._totals = defaultdict(lambda: [0, 0, 0, 0, 0])

    def mark(self, layer, lane, boundary):
        record_timestamp(
            self.timestamps, (lane * self._num_layers + layer) * 2 + boundary
        )

    def begin_forward(self):
        self.collect()
        self._steps += 1
        self._sample_forward = self._steps % 32 == 0 and self._pending is None
        if self._sample_forward:
            record_timestamp(self._buffer, self._window_offset, start_window=True)

    def end_forward(self, mode, tokens, num_lanes):
        # Measure the adjacent-forward gap, not the entire sampling interval.
        if self._sample_forward or self._steps % 32 == 31:
            record_timestamp(self._buffer, self._window_offset + 1)
        if self._sample_forward:
            self._host.copy_(self._buffer, non_blocking=True)
            self._ready.record()
            self._pending = ((mode, num_lanes), tokens)

    def collect(self):
        # The snapshot precedes the next replay; only completed host data is read.
        if self._pending is not None and self._ready.query():
            key, sampled_tokens = self._pending
            rows = (
                self._host[: key[1] * self._num_layers * 2]
                .view(key[1], self._num_layers, 2)
                .tolist()
            )
            start, end, gap = self._host[self._window_offset :].tolist()
            wait, span = summarize_waits(rows, start, end)
            total = self._totals[key]
            total[0] += 1
            total[1] += wait
            total[2] += span
            total[3] += gap
            total[4] += sampled_tokens
            self._pending = None
        now = time.monotonic()
        if now - self._last_log >= self._log_interval:
            wait_name = "result_wait" if self.role == "A" else "input_wait"
            for (sampled_mode, lanes), (
                count,
                wait,
                span,
                gap,
                tokens_sum,
            ) in self._totals.items():
                logger.info(
                    "AFD balance: role=%s rank=%d scope=%s mode=%s mb=%d "
                    "covered_layers=%d/%d samples=%d token_slots/step=%.1f "
                    "%s=%.3fms (%.1f%%) forward=%.3fms between_forwards=%.3fms",
                    self.role,
                    self.rank,
                    self.scope,
                    sampled_mode,
                    lanes,
                    self._num_layers,
                    self._num_layers,
                    count,
                    tokens_sum / count,
                    wait_name,
                    wait / count / 1e6,
                    100 * wait / span,
                    span / count / 1e6,
                    gap / count / 1e6,
                )
            self._totals.clear()
            self._last_log = now


def summarize_waits(rows, start, end):
    """Sum serial exposed waits; reject missing, stale or overlapping markers."""
    assert 0 < start < end, (start, end)
    intervals = sorted(pair for lane in rows for pair in lane)
    previous_end = start
    wait = 0
    for wait_start, wait_end in intervals:
        assert previous_end <= wait_start <= wait_end <= end, (
            previous_end,
            wait_start,
            wait_end,
            end,
        )
        wait += wait_end - wait_start
        previous_end = wait_end
    return wait, end - start


def begin_attn_balance(forward_batch):
    from sglang.srt.afd.dispatcher import get_afd_dispatcher_or_none

    dispatcher = get_afd_dispatcher_or_none()
    mode = forward_batch.forward_mode
    if (
        dispatcher is None
        or dispatcher.balance_stats is None
        or not (mode.is_decode() or mode.is_target_verify())
        or forward_batch.input_ids.numel() == 0
    ):
        return None
    dispatcher.balance_stats.begin_forward()
    return dispatcher.balance_stats


def end_attn_balance(stats, forward_batch):
    from sglang.srt.afd.dispatcher import get_afd_dispatcher

    stats.end_forward(
        forward_batch.forward_mode.name,
        forward_batch.input_ids.numel(),
        get_afd_dispatcher().current_num_children,
    )
