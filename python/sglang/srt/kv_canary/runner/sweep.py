from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Optional

from sglang.srt.kv_canary.config import CanaryConfig
from sglang.srt.kv_canary.endpoint import CanaryEndpoint
from sglang.srt.kv_canary.runner.kernel_launcher import launch_endpoints_sweep
from sglang.srt.kv_canary.state import CanaryDeviceState
from sglang.srt.kv_canary.storage.api import CanaryBand
from sglang.srt.kv_canary.sweep_plan_builder import build_verify_plan_radix_sweep

if TYPE_CHECKING:
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache

logger = logging.getLogger(__name__)


class SweepOrchestrator:
    def __init__(
        self,
        *,
        config: CanaryConfig,
        device_state: CanaryDeviceState,
        bands: tuple[CanaryBand, ...],
        endpoints: tuple[CanaryEndpoint, ...],
        outer_step_counter_getter: Callable[[], int],
    ) -> None:
        self._config = config
        self._device_state = device_state
        self._bands = bands
        self._endpoints = endpoints
        self._outer_step_counter_getter = outer_step_counter_getter
        self._radix_cache: Optional[BasePrefixCache] = None
        self._first_eligible_step: Optional[int] = None

        self._last_sweep_step: int = -1
        self._sweep_passes: int = 0

    @property
    def sweep_passes(self) -> int:
        return self._sweep_passes

    @property
    def first_eligible_step(self) -> Optional[int]:
        """Pre-increment outer step when the radix cache was first attached."""
        return self._first_eligible_step

    def attach_radix_cache(self, radix_cache: BasePrefixCache) -> None:
        self._radix_cache = radix_cache
        if self._first_eligible_step is None:
            self._first_eligible_step = int(self._outer_step_counter_getter())

    @property
    def due(self) -> bool:
        """Use the same decision for post-forward checks and the read barrier."""
        interval = self._config.sweep_interval
        return (
            interval > 0
            and self._radix_cache is not None
            and (
                self._last_sweep_step < 0
                or self._outer_step_counter_getter() - self._last_sweep_step >= interval
            )
        )

    def maybe_run_sweep(self) -> None:
        if not self.due:
            return
        outer_step_counter = self._outer_step_counter_getter()
        self._last_sweep_step = outer_step_counter

        violation_log = self._device_state.violation_log
        for group in self._bands:
            verify_plan = build_verify_plan_radix_sweep(
                radix_cache=self._radix_cache,
                band=group,
            )
            launch_endpoints_sweep(
                endpoints=self._endpoints,
                group=group,
                verify_plan=verify_plan,
                violation_log=violation_log,
                real_kv_hash_mode=self._config.real_kv_hash_mode,
            )

        self._sweep_passes += 1
        logger.info(
            "[canary] sweep succeeded %d times (last_step=%d)",
            self._sweep_passes,
            outer_step_counter,
        )
