from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Optional

import torch

from sglang.kernels.ops.kv_canary.verify import CanaryLaunchTag
from sglang.srt.kv_canary.config import CanaryConfig
from sglang.srt.kv_canary.endpoint import is_sweep_tag
from sglang.srt.kv_canary.runner.future_tensor import DelayedDeviceHostHandler
from sglang.srt.kv_canary.state import CanaryDeviceState

logger = logging.getLogger(__name__)

_HEALTH_CHECK_EVERY_N_STEPS: int = 100
_HEALTH_CHECK_WARMUP_STEPS: int = 100


class KernelRunCounterHealthChecker:
    def __init__(
        self,
        *,
        config: CanaryConfig,
        is_draft_runner: bool,
        device_state: CanaryDeviceState,
        active_tags: tuple[CanaryLaunchTag, ...],
        outer_step_counter_getter: Callable[[], int],
        d2h_stream: torch.Stream,
        first_eligible_step_getter: Callable[[], Optional[int]] = lambda: None,
    ) -> None:
        self._config = config
        self._is_draft_runner = is_draft_runner
        self._device_state = device_state
        self._active_tags = active_tags
        self._outer_step_counter_getter = outer_step_counter_getter
        self._first_eligible_step_getter = first_eligible_step_getter
        self._handler = DelayedDeviceHostHandler(d2h_stream=d2h_stream)
        self._prev_counters_host: torch.Tensor = torch.zeros_like(
            device_state.kernel_run_counters, device="cpu"
        )
        self._prev_due_sweeps = 0

    def step(self) -> None:
        self._handler.step(
            compute_on_device=self._compute_on_device,
            postprocess_on_host=self._postprocess_on_host,
        )

    def drain(self) -> None:
        self._handler.drain(postprocess_on_host=self._postprocess_on_host)

    def _compute_on_device(self) -> Optional[dict]:
        step = self._outer_step_counter_getter()
        if step < _HEALTH_CHECK_WARMUP_STEPS or step % _HEALTH_CHECK_EVERY_N_STEPS:
            return None
        if not self._active_tags:
            return None

        # Snapshot the due count alongside the device counters. Host delivery
        # can happen after another forward or after a late cache attachment.
        interval = self._config.sweep_interval
        due = 0
        if interval > 0 and not self._is_draft_runner:
            first = self._first_eligible_step_getter()
            # The first sweep runs before incrementing the outer step. Missing
            # attachment must still trip the first watchdog sample.
            due = (
                1
                if first is None or first >= step
                else 1 + (step - 1 - first) // interval
            )
        return {
            "counters": self._device_state.kernel_run_counters,
            "sampled_step": step,
            "expected_due_sweeps": due,
        }

    def _postprocess_on_host(self, sample: dict) -> None:
        counters = sample["counters"]
        sampled_step = sample["sampled_step"]
        delta = counters - self._prev_counters_host
        self._prev_counters_host = counters
        due = sample["expected_due_sweeps"]
        sweep_delta = due - self._prev_due_sweeps
        self._prev_due_sweeps = due
        stalled = [
            tag
            for tag in self._active_tags
            if int(delta[tag.value]) < (sweep_delta if is_sweep_tag(tag) else 1)
        ]
        if stalled:
            names = ", ".join(tag.name for tag in stalled)
            raise RuntimeError(
                f"kv-canary: kernel_run_counter did not increase as expected since "
                f"previous check for tags=[{names}] at step={sampled_step}; "
                f"canary path is not executing"
            )
