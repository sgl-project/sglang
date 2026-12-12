from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.kv_canary.label_rows import num_label_rows
from sglang.srt.kv_canary.config import CanaryConfig
from sglang.srt.kv_canary.endpoint import CanaryEndpoint
from sglang.srt.kv_canary.radix_cache_walker import walk_radix_cache_for_canary
from sglang.srt.kv_canary.runner.kernel_launcher import launch_endpoints_sweep
from sglang.srt.kv_canary.state import CanaryDeviceState
from sglang.srt.kv_canary.storage.api import CanaryBand, PoolKind
from sglang.srt.kv_canary.sweep_plan_builder import (
    SweepWorkspace,
    resolve_sweep_chunk,
)

if TYPE_CHECKING:
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache

logger = logging.getLogger(__name__)


class SweepOrchestrator:
    """Checks the rows the radix cache holds, one chunk per sweep step, before
    the step's forward: a chunk is resolved and verified ahead of any read-done
    event the forward's runner publishes. A tree larger than one chunk takes
    several sweep steps per pass."""

    def __init__(
        self,
        *,
        config: CanaryConfig,
        device_state: CanaryDeviceState,
        bands: tuple[CanaryBand, ...],
        endpoints: tuple[CanaryEndpoint, ...],
        chunk_rows: int,
        device: torch.device,
        outer_step_counter_getter: Callable[[], int],
    ) -> None:
        self._config = config
        self._device_state = device_state
        self._bands = bands
        self._endpoints = endpoints
        self._chunk_rows = chunk_rows
        self._device = device
        self._num_label_rows = tuple(num_label_rows(band.labels) for band in bands)
        self._outer_step_counter_getter = outer_step_counter_getter
        self._radix_cache: Optional[BasePrefixCache] = None
        # Allocated with the radix cache: only the target runner's gets one.
        self._workspace: Optional[SweepWorkspace] = None

        self._last_sweep_step: int = -1
        self._sweep_passes: int = 0
        # The walk-order index the next chunk starts at, and the pass so far.
        self._cursor: int = 0
        self._pass_steps: int = 0
        self._pass_rows: int = 0

    @property
    def sweep_passes(self) -> int:
        return self._sweep_passes

    def attach_radix_cache(self, radix_cache: BasePrefixCache) -> None:
        self._radix_cache = radix_cache
        if self._config.sweep_interval > 0 and self._workspace is None:
            self._workspace = SweepWorkspace.allocate(
                num_bands=len(self._bands),
                chunk_rows=self._chunk_rows,
                device=self._device,
            )

    def maybe_run_sweep(self) -> None:
        if self._config.sweep_interval == 0:
            return
        outer_step_counter = self._outer_step_counter_getter()
        if (
            self._last_sweep_step >= 0
            and outer_step_counter - self._last_sweep_step < self._config.sweep_interval
        ):
            return
        self._last_sweep_step = outer_step_counter

        if self._radix_cache is None:
            return

        walk = walk_radix_cache_for_canary(radix_cache=self._radix_cache)
        total = int(walk.slot_indices.shape[0])
        # The tree may have shrunk below the cursor since the last step.
        start = self._cursor if self._cursor < total else 0
        end = min(start + self._chunk_rows, total)
        num_rows = end - start
        workspace = self._workspace
        workspace.ids[:num_rows].copy_(walk.slot_indices[start:end])
        workspace.positions[:num_rows].copy_(walk.positions[start:end])
        workspace.prev_ids[:num_rows].copy_(walk.prev_slot_indices[start:end])

        for band_index, band in enumerate(self._bands):
            plan = workspace.plans[band_index]
            resolve_sweep_chunk(
                plan=plan,
                ids=workspace.ids[:num_rows],
                positions=workspace.positions[:num_rows],
                prev_ids=workspace.prev_ids[:num_rows],
                id_translation=band.id_translation,
                num_label_rows=self._num_label_rows[band_index],
                drop_unbound=band.kind is PoolKind.SWA,
            )
            launch_endpoints_sweep(
                endpoints=self._endpoints,
                group=band,
                verify_plan=plan,
                violation_log=self._device_state.violation_log,
                real_kv_hash_mode=self._config.real_kv_hash_mode,
            )

        self._cursor = end
        self._pass_steps += 1
        self._pass_rows += num_rows
        if end < total:
            return
        self._sweep_passes += 1
        logger.info(
            "[canary] sweep pass %d: %d cached rows in %d steps (last_step=%d)",
            self._sweep_passes,
            self._pass_rows,
            self._pass_steps,
            outer_step_counter,
        )
        self._cursor = self._pass_steps = self._pass_rows = 0
