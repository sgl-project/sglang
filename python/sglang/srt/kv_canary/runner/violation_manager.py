from __future__ import annotations

from collections.abc import Callable

from sglang.srt.kv_canary.config import CanaryConfig
from sglang.srt.kv_canary.runner.violation_reporter import ViolationReporter
from sglang.srt.kv_canary.state import CanaryDeviceState


class ViolationManager:
    def __init__(
        self,
        *,
        config: CanaryConfig,
        device_state: CanaryDeviceState,
        outer_step_counter_getter: Callable[[], int],
    ) -> None:
        self._outer_step_counter_getter = outer_step_counter_getter
        self._violation_reporter = ViolationReporter(
            config=config, device_state=device_state
        )

    def step(self, index: int | None) -> None:
        if index is not None and index > 0 and not self._violation_reporter.is_raised:
            self._violation_reporter.log_or_raise_violation(
                write_index=index, outer_step_counter=self._outer_step_counter_getter()
            )
