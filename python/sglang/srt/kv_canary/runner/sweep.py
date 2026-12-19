from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Optional

import torch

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
    from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import (
        RadixCacheWalkResult,
    )

logger = logging.getLogger(__name__)


class SweepOrchestrator:
    """Checks the rows the radix cache holds, one chunk per sweep step, before
    the step's forward: a chunk is resolved and verified ahead of any read-done
    event the forward's runner publishes. A tree larger than one chunk takes
    several sweep steps per pass, each walking only to the end of its chunk.

    A step bounds the rows it emits and the device slots it reads, not its host
    work: each walk starts at the root and enumerates the children of every
    node it visits up to the chunk's end, so a pass over M one-row children of
    the root visits about M * ceil(M / chunk) of them. A resumable cursor (a
    path cursor with lazy child iteration, a visit budget, and a restart when
    the tree changes under it) would bound that too.

    Coverage is best effort: a row that moves behind the cursor during a pass,
    because rows before it left the cache (or the Rust tree core reordered a
    node's children), waits for the next pass."""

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

        walk = self._walk_chunk(start_row=self._cursor)
        if self._cursor > 0 and walk.slot_indices.shape[0] == 0:
            # The tree shrank below the cursor since the last step.
            self._cursor = 0
            walk = self._walk_chunk(start_row=0)
        num_rows = int(walk.slot_indices.shape[0])
        workspace = self._workspace
        workspace.ids[:num_rows].copy_(walk.slot_indices)
        workspace.positions[:num_rows].copy_(walk.positions)
        workspace.prev_ids[:num_rows].copy_(walk.prev_slot_indices)

        for band_index, band in enumerate(self._bands):
            plan = workspace.plans[band_index]
            resolve_sweep_chunk(
                plan=plan,
                ids=workspace.ids[:num_rows],
                positions=workspace.positions[:num_rows],
                prev_ids=workspace.prev_ids[:num_rows],
                band=band,
                drop_unbound=band.kind is PoolKind.SWA,
            )
            launch_endpoints_sweep(
                endpoints=self._endpoints,
                group=band,
                verify_plan=plan,
                violation_log=self._device_state.violation_log,
                real_kv_hash_mode=self._config.real_kv_hash_mode,
            )

        self._cursor += num_rows
        self._pass_steps += 1
        self._pass_rows += num_rows
        if not walk.reached_end:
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

    def _walk_chunk(self, *, start_row: int) -> RadixCacheWalkResult:
        return walk_radix_cache_for_canary(
            radix_cache=self._radix_cache,
            start_row=start_row,
            max_rows=self._chunk_rows,
        )
