"""EPLB scheduling and recorder state specific to asynchronous Ascend migration."""

import logging
import math
import time
from collections.abc import Callable
from typing import NamedTuple

import torch
import torch.distributed as dist
from torch.profiler import record_function

from sglang.srt.distributed.utils import all_gather_single
from sglang.srt.eplb.eplb_manager import EPLBManager
from sglang.srt.eplb.expert_distribution import (
    _CircularBuffer,
    _convert_global_physical_count_to_logical_count,
    _DequeCollection,
    _ExpertDistributionRecorderReal,
    _SelectExpertsSinglePassGatherer,
    _StatAccumulator,
    get_global_expert_distribution_recorder,
)
from sglang.srt.hardware_backend.npu.eplb.coordinator import (
    AsyncEplbCoordinator,
    ControlPoint,
    Phase,
    RebalanceAborted,
    UnsafeRebalanceFailure,
)
from sglang.srt.hardware_backend.npu.eplb.placement import PlanningSpec, RecordedWindow
from sglang.srt.hardware_backend.npu.eplb.startup import create_npu_async_eplb
from sglang.srt.runtime_context import get_exec

logger = logging.getLogger(__name__)

SnapshotVote = Callable[[ControlPoint, bool, bool], tuple[bool, bool]]


class _PreparedSnapshot(NamedTuple):
    ready: bool
    failed: bool
    finish: Callable[[bool, bool], RecordedWindow | None]


class _AsyncStatAccumulator(_StatAccumulator):
    """Keep the routing row used by samples recorded before a layer moves."""

    def __init__(self, metadata, rank):
        super().__init__(metadata, rank)
        self._pending_buffer: _CircularBuffer | None = None
        self.window_samples = 0
        self._previous_layouts: list[tuple[int, int, torch.Tensor]] = []

    def append(self, forward_pass_id, gatherer_key, single_pass_data, outputs):
        super().append(forward_pass_id, gatherer_key, single_pass_data, outputs)
        self.window_samples += 1

    def before_layer_install(self, layer):
        # Bounded staging may publish the same layer several times per epoch.
        if self.window_samples:
            old_row = self._expert_location_metadata.physical_to_logical_map_cpu[layer]
            self._previous_layouts.append((layer, self.window_samples, old_row.clone()))

    def reset(self):
        # A manual reset may run between snapshot preparation and the next
        # forward. Clear the new buffer, never the counts held by the vote.
        if self._pending_buffer is not None:
            self._global_physical_count_of_buffered_step = self._pending_buffer
            self._pending_buffer = None
        super().reset()
        self.window_samples = 0
        self._previous_layouts.clear()

    def _discard_snapshot(self, vote: SnapshotVote) -> None:
        """A rejected window must be cleared on all ranks before resuming."""
        local_cleared = True
        try:
            self.reset()
        except Exception:
            logger.exception("Async EPLB could not reset its recorder window")
            local_cleared = False
        all_cleared, _ = vote(ControlPoint.SNAPSHOT_COMPLETE, local_cleared, False)
        if not all_cleared:
            raise UnsafeRebalanceFailure(
                "Async EPLB could not clear the recorder on all ranks"
            )

    def _vote_on_utilization(
        self, rebalance_needed: Callable[[float], bool], vote: SnapshotVote
    ) -> tuple[bool, bool]:
        # Utilization history lives on rank 0. Share its decision on Gloo.
        needed, failed = True, False
        if self._rank == 0:
            try:
                utilization = self._history.mean().get(self.window_sizes[-1], 0)
                needed = rebalance_needed(utilization)
            except Exception:
                logger.exception("Async EPLB could not check window utilization")
                failed = True
        return vote(ControlPoint.SNAPSHOT_ADMISSION, needed, failed)

    def _prepare_snapshot(
        self,
        counts: torch.Tensor,
        spec: PlanningSpec,
        rank: int,
        group: dist.ProcessGroup,
    ) -> tuple[RecordedWindow, torch.Tensor | None]:
        slot_counts = counts if rank == 0 else None
        source_totals = local_totals = active_sources = None
        if source_groups := spec.source_groups:
            ranks_per_group = dist.get_world_size(group) // source_groups
            source_totals = counts.new_empty(
                (source_groups, *counts.shape[1:]), dtype=torch.int64
            )
            if ranks_per_group == 1:
                # Each source owns a whole row. Gather it without reducing a
                # zero-padded copy of every other source's histogram.
                local_totals = counts.sum(dim=0, dtype=torch.int64)
            else:
                source_totals.zero_()
                source = rank // ranks_per_group
                torch.sum(counts, dim=0, out=source_totals[source])
        if spec.collect_active_sources:
            # Count the ranks with local assignments before counts is reduced.
            active_sources = counts.amax(dim=-1).gt(0).to(torch.int32)
        return RecordedWindow(slot_counts, source_totals, active_sources), local_totals

    def prepare_rebalance_snapshot(
        self,
        spec: PlanningSpec,
        rebalance_needed: Callable[[float], bool],
        vote: SnapshotVote,
        group: dist.ProcessGroup,
        *,
        enough_samples: bool,
    ) -> _PreparedSnapshot | None:
        """Prepare local buffers before agreeing whether to reduce counts."""
        if self._enable and not math.isclose(
            get_exec().moe.eplb_min_rebalancing_utilization_threshold, 1.0
        ):
            # The optional utilization gate can discard a full window. It
            # must not discard a partial one if an idle rank is still short.
            ready, _ = vote(ControlPoint.RECORDER_WINDOW, enough_samples, False)
            if not ready:
                return None
            needed, admission_failed = self._vote_on_utilization(rebalance_needed, vote)
            if admission_failed or not needed:
                self._discard_snapshot(vote)
                return None

        rank = dist.get_rank(group)
        window = None
        prepare_failed = False
        try:
            # A completed migration resets the window before the next epoch.
            assert not self._previous_layouts
            if enough_samples:
                # Allocate the next window before the vote. A short peer must
                # leave the original samples, cursor and history untouched.
                current = self._global_physical_count_of_buffered_step
                counts = current.get_all()
                with torch.inference_mode(False):
                    fresh = _CircularBuffer(
                        counts.shape[1:], len(counts), counts.dtype, counts.device
                    )
                fresh._curr_index = current._curr_index
                if self._enable:
                    history = _DequeCollection(maxlens=self.window_sizes)
                window, local_totals = self._prepare_snapshot(counts, spec, rank, group)
                self._pending_buffer = fresh
        except Exception:
            logger.exception("Async EPLB could not prepare a recorder snapshot")
            prepare_failed = True

        def finish(ready: bool, any_prepare_failed: bool) -> RecordedWindow | None:
            self._pending_buffer = None
            if any_prepare_failed:
                self._discard_snapshot(vote)
                return None

            if not ready:
                return None
            assert window is not None
            # Failures inside device collectives propagate to the serving worker.
            if window.source_totals is not None:
                if local_totals is not None:
                    all_gather_single(window.source_totals, local_totals, group=group)
                else:
                    dist.reduce(window.source_totals, dst=0, group=group)
            if window.active_sources is not None:
                dist.reduce(window.active_sources, dst=0, group=group)
            # Only the planner reads the result, but HCCL AllReduce has higher
            # bandwidth for large windows on Ascend 950 EP8. All ranks use the
            # same recorder shape, independent of the number of local tokens.
            if counts.nbytes > 8 * 1024 * 1024:
                dist.all_reduce(counts, group=group)
            else:
                dist.reduce(counts, dst=0, group=group)

            # The planner owns the old buffer until its host copy finishes.
            # Publication only swaps ready objects. No fallible copy or device
            # reset remains after the collectives, so no completion vote is needed.
            self._global_physical_count_of_buffered_step = fresh
            self.window_samples = 0
            if self._enable:
                self._history = history
                self._reset_server_log_history = True
            return window if rank == 0 else RecordedWindow()

        return _PreparedSnapshot(window is not None, prepare_failed, finish)

    def _logical_counts(self, physical_counts):
        logical = super()._logical_counts(physical_counts)
        if not self._previous_layouts:
            return logical
        # A manual dump can fall between layer installs. Compute where the
        # oldest retained sample lives, even when a reset left the cursor nonzero.
        capacity = physical_counts.size(0)
        retained_samples = min(self.window_samples, capacity)
        if not retained_samples:
            return logical
        next_slot = self._global_physical_count_of_buffered_step._curr_index
        oldest_slot = (next_slot - retained_samples) % capacity
        overwritten_samples = self.window_samples - retained_samples

        # Restore prefixes newest first so older samples get their original map.
        for layer, samples_at_install, old_row in reversed(self._previous_layouts):
            retained_before_install = samples_at_install - overwritten_samples
            if retained_before_install <= 0:
                continue
            end_slot = oldest_slot + retained_before_install
            # The prefix recorded under the old layout spans at most two slices.
            spans = ((oldest_slot, min(end_slot, capacity)), (0, end_slot - capacity))
            layer_slice = slice(layer, layer + 1)
            old_map = old_row.unsqueeze(0).to(physical_counts.device)
            for start, stop in spans:
                if start >= stop:
                    continue
                rows = physical_counts[start:stop, layer_slice]
                logical[start:stop, layer_slice].copy_(
                    _convert_global_physical_count_to_logical_count(
                        rows, 1, logical.size(-1), old_map
                    )
                )
        return logical


class AsyncEplbRecorder(_ExpertDistributionRecorderReal):
    def __init__(self, metadata, rank):
        if metadata is None:
            raise ValueError("Async EPLB requires expert location metadata")
        super().__init__(metadata, rank, accumulator_factory=_AsyncStatAccumulator)
        # Only TopK counts describe the source rank, before dispatch.
        self.records_source_counts = all(
            isinstance(gatherer, _SelectExpertsSinglePassGatherer)
            for gatherer in self._single_pass_gatherers.values()
        )

    def before_layer_install(self, layer):
        self._accumulator.before_layer_install(layer)

    def reset_after_migration(self) -> None:
        # Discard samples recorded while experts were moving. Per-pass
        # gatherers are already reset before the next recorded forward.
        self._accumulator.reset()

    def mark_statistics_group_warmed(self):
        # NPU startup already warmed TP and emptied the allocator cache.
        self._accumulator._first_dump = False

    def prepare_snapshot(self, spec, rebalance_needed, vote, group):
        with record_function("npu_eplb.snapshot.prepare"):
            # Per-pass gatherers reset at the next forward. The accumulator
            # owns the recorder window and clears it after taking a snapshot.
            return self._accumulator.prepare_rebalance_snapshot(
                spec,
                rebalance_needed,
                vote,
                group,
                enough_samples=self._accumulator.window_samples
                >= get_exec().moe.expert_distribution_recorder_buffer_size,
            )


def make_prefill_release_policy(scheduler):
    """Select early result processing for the first unified EPLB epoch."""
    fallback = scheduler.should_process_last_batch_early
    manager = scheduler.tp_worker.model_runner.eplb_manager
    coordinator = manager._async_coordinator if manager is not None else None
    if coordinator is None or not coordinator.runtime.use_prefill_admission:
        return fallback

    def should_process(last_batch):
        if last_batch is not None:
            is_extend = (
                last_batch.is_extend_in_batch
                if scheduler.require_mlp_sync
                else last_batch.forward_mode.is_extend()
            )
            if is_extend and manager.should_release_first_prefill(
                has_pending_prefill=(
                    scheduler.chunked_req is not None or bool(scheduler.waiting_queue)
                ),
            ):
                return True
        return fallback(last_batch)

    return should_process


class NpuAsyncEPLBManager(EPLBManager):
    def __init__(self, **kwargs):
        self._async_coordinator = None
        self._advanced_before_forward = False
        super().__init__(**kwargs)

    @property
    def dp_sync(self) -> AsyncEplbCoordinator | None:
        """The scheduler can reuse its TP gather for the pending async vote."""
        return self._async_coordinator

    def init_after_model_load(self, startup_weight_load):
        model = self._get_model()
        self._async_coordinator = create_npu_async_eplb(
            self._model_config, model, startup_weight_load=startup_weight_load
        )
        if getattr(model, "_derived_weight_cache_error", None) is None:
            model._derived_weight_cache_error = (
                "Online weight updates are unsupported with async EPLB: "
                "the migration worker holds views of the original expert storage."
            )
        if getattr(model, "_weight_export_error", None) is None:
            model._weight_export_error = (
                "Cannot export weights with async EPLB: physical expert slots can "
                "move, and the weight export does not include their routing table."
            )

    def on_forward_pass_start(self, *, is_extend_in_batch: bool) -> None:
        # Decode can consume an agreed vote before graph replay and free the
        # staging buffer one step earlier. On extend, start new transfers
        # after the forward so normal dispatch need not wait for their enqueue.
        coordinator = self._async_coordinator
        if coordinator.phase is Phase.IDLE:
            return
        if coordinator.phase is Phase.SNAPSHOT:
            # Finish the vote before this forward can overwrite a sample,
            # even for extend or a forward that skipped the scheduler gather.
            self._advanced_before_forward = True
            next(self._main_generator)
            return
        self._advanced_before_forward = (
            coordinator.has_dp_vote and not is_extend_in_batch
        )
        if self._advanced_before_forward:
            next(self._main_generator)

        # Normal DeepEP dispatch can block the host while another rank is
        # still issuing HCCL batches. Fence pending submissions, including
        # those carried over from a previous low-latency decode.
        if (
            coordinator.submission_pending
            and get_exec().moe.moe_a2a_backend == "deepep"
        ):
            from sglang.srt.layers.moe.utils import get_deepep_mode

            if get_deepep_mode().resolve(is_extend_in_batch).is_normal():
                coordinator.wait_for_submission()

    def on_forward_pass_end(self) -> None:
        # Idle ticks, snapshots and forwards without a DP gather still advance
        # here, after the current pass has contributed its expert counts.
        if self._advanced_before_forward:
            self._advanced_before_forward = False
        else:
            next(self._main_generator)

    def reset_generator(self):
        self._advanced_before_forward = False
        if self._async_coordinator is not None:
            self._async_coordinator.reset()
            get_global_expert_distribution_recorder()._reset()
        super().reset_generator()

    def close(self) -> None:
        coordinator = self._async_coordinator
        if coordinator is not None:
            phase = coordinator.phase
            coordinator.close()
            logger.info(
                "Async EPLB drained at shutdown: epoch=%d phase=%s",
                coordinator.epoch,
                phase.name,
            )

    def should_release_first_prefill(self, *, has_pending_prefill: bool) -> bool:
        coordinator = self._async_coordinator
        if coordinator is None or coordinator.epoch != 1 or not coordinator.active:
            return False
        # Called at the same extend boundary on every rank. Keep scheduling
        # prefill before processing results while any rank has prompts pending.
        all_finished, _ = coordinator.vote(
            ControlPoint.PREFILL_ADMISSION, not has_pending_prefill
        )
        return all_finished

    def rebalance(self):
        if self._rebalance_disabled_reason is not None:
            yield from super().rebalance()
            return
        coordinator = self._async_coordinator
        if coordinator is None:
            raise RuntimeError(
                "Async EPLB resources were not initialized before KV sizing"
            )
        recorder = get_global_expert_distribution_recorder()
        start = time.perf_counter()
        pending = recorder.prepare_snapshot(
            coordinator.runtime.spec,
            self._check_rebalance_needed,
            coordinator.vote,
            coordinator.runtime.snapshot_group,
        )
        if pending is None:
            return
        # Keep the recorder frozen until the next forward. Time the two
        # callbacks separately so idle scheduler time is not charged to EPLB.
        scheduler_interval = 0.0
        if coordinator.defer_snapshot_vote(pending.ready, pending.failed):
            pause = time.perf_counter()
            yield
            scheduler_interval = time.perf_counter() - pause
        with record_function("npu_eplb.snapshot.commit"):
            snapshot = pending.finish(
                *coordinator.snapshot_vote(pending.ready, pending.failed)
            )
        del pending
        snapshot_seconds = time.perf_counter() - start - scheduler_interval
        if snapshot is None:
            return
        coordinator.start(coordinator.runtime.planner(snapshot))
        del snapshot
        try:
            while True:
                yield
                if coordinator.poll():
                    break
        except RebalanceAborted:
            self._rebalance_disabled_reason = "asynchronous planning failed"
            logger.exception("Async EPLB drained; disabling further rebalances")
        # The snapshot already started a fresh window. It is still valid if the
        # planner chose no migrations or failed before the first install.
        if coordinator.layers_installed:
            recorder.reset_after_migration()
        runtime = coordinator.runtime
        logger.info(
            "Async EPLB epoch=%d layers=%d elapsed=%.3fs control_wait=%.6fs "
            "stage=%.6fs install_enqueue=%.6fs snapshot=%.6fs "
            "interleaved_layers=%d submission_wait=%.6fs",
            coordinator.epoch,
            coordinator.layers_installed,
            time.perf_counter() - start,
            coordinator.control_wait_seconds,
            runtime.stage_seconds,
            runtime.install_enqueue_seconds,
            snapshot_seconds,
            runtime.interleaved_layers,
            coordinator.submission_wait_seconds,
        )
