"""Optional sampled AFD waits, measured within one GPU, not GPU utilization."""

import logging
import math
import time
from collections import defaultdict

import torch

from sglang.kernels.ops.communication.timestamp import record_timestamp
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)


class AFDBalanceStats:
    """Sample a middle MoE layer; F's fused path observes CTA 0's input readiness.

    Ratios describe exposed stream waits in a layer cycle, not SM occupancy.
    Input readiness can include transport work on synchronous backends.
    A single layer is not representative of every hybrid-attention model.
    A reports local input slots; F reports the union's input slots, including padding.
    """

    def __init__(self, role, device, num_lanes, num_layers):
        self._log_interval = envs.SGLANG_AFD_BALANCE_LOG_INTERVAL_S.get()
        if not math.isfinite(self._log_interval) or self._log_interval <= 0:
            raise ValueError(
                "SGLANG_AFD_BALANCE_LOG_INTERVAL_S must be finite and positive"
            )
        self.role = role
        self.layer = num_layers // 2
        self.timestamps = torch.zeros((num_lanes, 3), dtype=torch.int64, device=device)
        self._host = torch.empty_like(self.timestamps, device="cpu", pin_memory=True)
        self._ready = torch.cuda.Event()
        self._pending = None
        self._steps = 0
        self._last_log = time.monotonic()
        self._totals = defaultdict(lambda: [0, 0.0, 0.0, 0])

    def mark(self, layer, lane, boundary):
        if layer == self.layer:
            record_timestamp(self.timestamps, lane * 3 + boundary)

    def collect(self, mode, tokens, num_lanes):
        # A pinned snapshot is ordered before the next replay overwrites timestamps.
        # Poll completion instead of synchronizing the device or another rank.
        if self._pending is not None and self._ready.query():
            key, sampled_tokens = self._pending
            rows = self._host[: key[1]].tolist()
            wait, span = summarize_waits(rows, self.role)
            assert span > 0 and 0 <= wait <= span, (rows, self.role)
            total = self._totals[key]
            total[0] += 1
            total[1] += wait
            total[2] += span
            total[3] += sampled_tokens
            self._pending = None
        now = time.monotonic()
        if now - self._last_log >= self._log_interval:
            wait_name = "result_wait" if self.role == "A" else "input_wait"
            for (sampled_mode, lanes), (
                count,
                wait,
                span,
                tokens_sum,
            ) in self._totals.items():
                logger.info(
                    "AFD balance: role=%s mode=%s mb=%d moe_layer_index=%d samples=%d "
                    "token_slots/step=%.1f %s=%.3fms (%.1f%%) cycle=%.3fms",
                    self.role,
                    sampled_mode,
                    lanes,
                    self.layer,
                    count,
                    tokens_sum / count,
                    wait_name,
                    wait / count / 1e6,
                    100 * wait / span,
                    span / count / 1e6,
                )
            self._totals.clear()
            self._last_log = now
        self._steps += 1
        if self._pending is None and self._steps % 32 == 0:
            self._host.copy_(self.timestamps, non_blocking=True)
            self._ready.record()
            self._pending = ((mode, num_lanes), tokens)


def summarize_waits(rows, role):
    if role == "A":
        # One wavefront cycle: previous layer's last combine to this layer's last.
        return (
            sum(end - start for _, start, end in rows),
            max(row[2] for row in rows) - max(row[0] for row in rows),
        )
    return (
        sum(ready - start for start, ready, _ in rows),
        max(row[2] for row in rows) - min(row[0] for row in rows),
    )


def collect_attn_balance(forward_batch):
    from sglang.srt.afd.dispatcher import get_afd_dispatcher_or_none

    dispatcher = get_afd_dispatcher_or_none()
    mode = forward_batch.forward_mode
    if dispatcher is not None and (mode.is_decode() or mode.is_target_verify()):
        dispatcher.balance_stats.collect(
            mode.name, forward_batch.input_ids.numel(), dispatcher.current_num_children
        )
