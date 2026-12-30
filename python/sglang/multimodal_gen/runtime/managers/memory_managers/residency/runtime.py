# SPDX-License-Identifier: Apache-2.0
"""Follow free VRAM at runtime on single-GPU replicas using measurements only."""

from __future__ import annotations

import re
from collections.abc import Sequence

import msgspec

from sglang.multimodal_gen.runtime.managers.memory_managers.residency.planner import (
    vram_reserve_bytes,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.policy import (
    LAYERWISE_OFFLOAD,
    RESIDENT,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.types import (
    AppliedResidencyChange,
    AutoResidencyPlan,
    RankResidencyReport,
    ResidencyTarget,
    WarmupMemoryRecord,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.workload import (
    estimate_default_workload_peak_bytes,
)

# Wait for two consecutive roomy request boundaries and 5% budget headroom
# before restoring, so a co-tenant flickering memory does not cause thrashing.
RESTORE_CONFIRMATIONS = 2
RESTORE_MARGIN_FRACTION = 0.05
# Allocator rounding and library workspace slack above the measured allocated
# peak; warmup's reserved-allocated gap is mostly reusable cache.
MIN_ALLOCATOR_MARGIN_BYTES = 256 * 1024**2
# Demote-and-retry attempts per request; stops immediately when no lower
# placement exists for the current budget.
MAX_OOM_RETRIES = 2
MIN_OOM_CORRECTION_BYTES = 256 * 1024**2
# Idle polling cadence while demoted so memory freed after the last request
# still triggers rollback.
RESTORE_POLL_S = 5.0

WorkloadShape = tuple[int, int, int]

_TRIED_TO_ALLOCATE = re.compile(
    r"tried to allocate\s+([0-9.]+)\s*(b|kib|mib|gib|tib)", re.IGNORECASE
)
_UNIT_BYTES = {"b": 1, "kib": 1024, "mib": 1024**2, "gib": 1024**3, "tib": 1024**4}


def workload_shape_units(shape: WorkloadShape) -> int:
    return max(1, shape[0]) * max(1, shape[1]) * max(1, shape[2])


def format_workload_shape(shape: WorkloadShape) -> str:
    return f"{shape[0]}x{shape[1]}x{shape[2]}f"


def record_workload_shape(record: WarmupMemoryRecord) -> WorkloadShape:
    return (max(1, record.width), max(1, record.height), max(1, record.num_frames))


def _shape_covers(larger: WorkloadShape, smaller: WorkloadShape) -> bool:
    return (
        larger[0] >= smaller[0] and larger[1] >= smaller[1] and larger[2] >= smaller[2]
    )


def failed_allocation_bytes(error: BaseException | str) -> int:
    """Size of the allocation reported by an allocator OOM, or 0 when absent."""
    match = _TRIED_TO_ALLOCATE.search(str(error))
    if match is None:
        return 0
    return int(float(match.group(1)) * _UNIT_BYTES[match.group(2).lower()])


def format_runtime_change(candidate: ResidencyTarget) -> str:
    mode = candidate.target_mode()
    if candidate.target_layerwise_resident_layers is not None and mode != RESIDENT:
        layers = "+".join(str(n) for n in candidate.target_layerwise_resident_layers)
        return f"{candidate.component_name} to {mode} ({layers} layers resident)"
    return f"{candidate.component_name} to {mode}"


class ForwardOOM(msgspec.Struct, frozen=True):
    """Allocator state captured when a retryable forward hits CUDA OOM."""

    failed_bytes: int
    observed_peak_bytes: int
    live_allocated_bytes: int
    traceback: str


class RuntimeRound(msgspec.Struct, frozen=True):
    """One applied runtime demotion and the snapshots that undo it."""

    plan: AutoResidencyPlan
    applied: list[AppliedResidencyChange]


def _candidate_phase_delta(
    change: ResidencyTarget,
    *,
    active: set[str],
    used: set[str],
    prefetched: set[str],
    full_weight_transitions: set[str],
    current_residents: set[str],
) -> int:
    name = change.component_name
    if name in full_weight_transitions and (
        name in active or change.residency_mode in (LAYERWISE_OFFLOAD, RESIDENT)
    ):
        return 0
    if name in used:
        return change.active_device_delta_bytes
    if name in prefetched:
        return (
            change.concurrent_prefetch_delta()
            if used
            else change.active_device_delta_bytes
        )
    if name in active:
        if name in current_residents and not change.permanent_residency:
            return change.inactive_device_delta_bytes
        return change.present_device_delta_bytes
    if change.permanent_residency:
        return max(
            change.target_device_weight_bytes,
            change.target_resident_weight_bytes,
            0,
        )
    return change.inactive_device_delta_bytes


def _unphased_change_delta(change: ResidencyTarget) -> int:
    return max(
        change.active_device_delta_bytes,
        change.present_device_delta_bytes,
        change.inactive_device_delta_bytes,
    )


def _phase_components(
    report: RankResidencyReport, phase: str
) -> tuple[set[str], set[str], set[str], set[str]]:
    return (
        set(report.active_components_by_phase.get(phase, ())),
        set(report.used_components_by_phase.get(phase, ())),
        set(report.prefetched_components_by_phase.get(phase, ())),
        set(report.full_weight_transition_components_by_phase.get(phase, ())),
    )


def _rebase_runtime_report(
    report: RankResidencyReport,
    *,
    calibrated_residents: frozenset[str],
    applied_rounds: Sequence[RuntimeRound],
) -> tuple[int | None, dict[str, int], dict[str, tuple[str, ...]]]:
    """Shift startup phase peaks and resident sets through applied rounds."""
    phase_peaks = dict(report.estimated_peak_bytes_by_phase)
    current_residents = set(calibrated_residents)
    phase_sets = {phase: _phase_components(report, phase) for phase in phase_peaks}
    for active, _, _, _ in phase_sets.values():
        active.update(current_residents)
    estimated_peak = report.estimated_peak_bytes
    untracked_gap = (
        max(0, estimated_peak - max(phase_peaks.values()))
        if phase_peaks and estimated_peak is not None
        else 0
    )

    for runtime_round in applied_rounds:
        for change in runtime_round.plan.changes:
            name = change.component_name
            if phase_peaks:
                for phase, (active, used, prefetched, fwt) in phase_sets.items():
                    delta = _candidate_phase_delta(
                        change,
                        active=active,
                        used=used,
                        prefetched=prefetched,
                        full_weight_transitions=fwt,
                        current_residents=current_residents,
                    )
                    phase_peaks[phase] = max(0, phase_peaks[phase] + delta)
                    if change.permanent_residency:
                        active.add(name)
                    elif name not in used and name not in prefetched:
                        active.discard(name)
            elif estimated_peak is not None:
                estimated_peak = max(0, estimated_peak + _unphased_change_delta(change))
            if change.permanent_residency:
                current_residents.add(name)
            else:
                current_residents.discard(name)

    if phase_peaks and estimated_peak is not None:
        estimated_peak = max(phase_peaks.values()) + untracked_gap
    return (
        estimated_peak,
        phase_peaks,
        {
            phase: tuple(sorted(active))
            for phase, (active, _, _, _) in phase_sets.items()
        },
    )


def prepare_runtime_report(
    report: RankResidencyReport,
    *,
    calibrated_residents: frozenset[str],
    applied_rounds: Sequence[RuntimeRound] = (),
    correction_bytes: int = 0,
    required_savings_bytes: int = 0,
) -> RankResidencyReport:
    """Adapt a warmup-derived report for runtime demotion planning.

    Rebases startup phase peaks through prior runtime rounds, drops startup
    peak caps, enforces the live physical budget, and ensures the binding phase
    requires freeing at least ``required_savings_bytes`` when requested.
    """
    estimated_peak, phase_peaks, active_by_phase = _rebase_runtime_report(
        report,
        calibrated_residents=calibrated_residents,
        applied_rounds=applied_rounds,
    )
    total_correction = report.planning_headroom_correction_bytes + correction_bytes
    if required_savings_bytes > 0:
        max_phase_peak = max(phase_peaks.values()) if phase_peaks else estimated_peak
        if max_phase_peak is not None:
            reserve = vram_reserve_bytes(
                report.budget_bytes,
                target_workload_measured=(
                    not report.warmup_oom and report.target_workload_measured
                ),
            )
            tightest_available = (
                report.budget_bytes - max_phase_peak - reserve - total_correction
            )
            total_correction += max(0, tightest_available + required_savings_bytes)
    return msgspec.structs.replace(
        report,
        estimated_peak_bytes=estimated_peak,
        estimated_peak_bytes_by_phase=phase_peaks,
        active_components_by_phase=active_by_phase,
        enforce_measured_budget=True,
        peak_allocation_limit_bytes=None,
        phase_allocation_limit_bytes={},
        planning_headroom_correction_bytes=total_correction,
    )


def plan_peak_vram_savings_bytes(
    report: RankResidencyReport, plan: AutoResidencyPlan
) -> int:
    """Net peak VRAM reduction across ``report``'s measured phases under ``plan``."""
    phase_peaks = report.estimated_peak_bytes_by_phase
    if not phase_peaks:
        if report.estimated_peak_bytes is None:
            return 0
        resource_name = f"gpu:rank{report.rank}:request"
        delta = plan.resource_delta_bytes.get(
            resource_name,
            sum(_unphased_change_delta(change) for change in plan.changes),
        )
        return report.estimated_peak_bytes - max(0, report.estimated_peak_bytes + delta)

    current_residents = {
        candidate.component_name
        for candidate in report.candidates
        if candidate.current_placement and candidate.permanent_residency
    }
    peak_before = max(phase_peaks.values())
    peak_after = 0
    for phase, phase_peak in phase_peaks.items():
        resource_name = f"gpu:rank{report.rank}:{phase}"
        if resource_name in plan.resource_delta_bytes:
            delta = plan.resource_delta_bytes[resource_name]
        else:
            active, used, prefetched, fwt = _phase_components(report, phase)
            delta = sum(
                _candidate_phase_delta(
                    change,
                    active=active,
                    used=used,
                    prefetched=prefetched,
                    full_weight_transitions=fwt,
                    current_residents=current_residents,
                )
                for change in plan.changes
            )
        peak_after = max(peak_after, max(0, phase_peak + delta))
    return peak_before - peak_after


class RuntimeResidencyGovernor:
    """Per-rank state for runtime placement changes after server warmup.

    Pre-request demotion uses only exact-shape measurements on the current
    placement; restoration checks live startup peaks and startup OOM bounds
    before trusting warmed shapes, with 5% budget headroom.
    """

    def __init__(self) -> None:
        self.records: list[WarmupMemoryRecord] = []
        self.constant_weight_bytes = 0
        self.calibrated_budget_bytes = 0
        self.calibrated_residents: frozenset[str] = frozenset()
        self.rounds: list[RuntimeRound] = []
        self.last_shape: WorkloadShape | None = None
        self._warmed_shapes: tuple[WorkloadShape, ...] = ()
        # Measurements on the current placement (cleared on placement change).
        self._measured_peaks: dict[WorkloadShape, int] = {}
        self._current_oom_needs: dict[WorkloadShape, int] = {}
        # Evidence about the startup placement that survives runtime rounds.
        self._calibrated_peaks: dict[WorkloadShape, int] = {}
        self._startup_oom_needs: dict[WorkloadShape, int] = {}
        self._startup_oom_budgets: dict[WorkloadShape, int] = {}
        self._restore_streak = 0
        # (shape, budget) at which the last demotion found no lower placement.
        self._failed_demotion: tuple[WorkloadShape, int] | None = None

    @property
    def calibrated(self) -> bool:
        return bool(self._warmed_shapes)

    @property
    def demoted(self) -> bool:
        return bool(self.rounds)

    def calibrate(
        self,
        records: list[WarmupMemoryRecord],
        *,
        constant_weight_bytes: int,
        budget_bytes: int,
        residents: frozenset[str] = frozenset(),
    ) -> None:
        self.records = list(records)
        self.constant_weight_bytes = constant_weight_bytes
        self.calibrated_budget_bytes = budget_bytes
        self._warmed_shapes = tuple(
            dict.fromkeys(
                record_workload_shape(record) for record in records if record.succeeded
            )
        )
        self.calibrated_residents = residents
        self.rounds = []
        self.last_shape = None
        self._measured_peaks = {}
        self._current_oom_needs = {}
        self._calibrated_peaks = {}
        self._startup_oom_needs = {}
        self._startup_oom_budgets = {}
        self._restore_streak = 0
        self._failed_demotion = None

    def calibrated_peak_bytes(self, shape: WorkloadShape) -> int | None:
        return estimate_default_workload_peak_bytes(
            records=self.records,
            target_units=workload_shape_units(shape),
            constant_weight_bytes=self.constant_weight_bytes,
        )

    @staticmethod
    def _max_covering(
        values: dict[WorkloadShape, int], shape: WorkloadShape
    ) -> int | None:
        return max(
            (
                value
                for recorded_shape, value in values.items()
                if _shape_covers(shape, recorded_shape)
            ),
            default=None,
        )

    def _warmed_covers(self, shape: WorkloadShape) -> bool:
        return any(_shape_covers(warmed, shape) for warmed in self._warmed_shapes)

    def _shifted(
        self, peaks: dict[WorkloadShape, int], shape: WorkloadShape
    ) -> int | None:
        if not peaks:
            return None
        if shape in peaks:
            return peaks[shape]
        target_units = workload_shape_units(shape)
        reference_shape = min(
            peaks,
            key=lambda measured: abs(workload_shape_units(measured) - target_units),
        )
        calibrated = self.calibrated_peak_bytes(shape)
        reference_calibrated = self.calibrated_peak_bytes(reference_shape)
        if calibrated is None or reference_calibrated is None:
            return None
        return max(0, peaks[reference_shape] + calibrated - reference_calibrated)

    def expected_peak_bytes(self, shape: WorkloadShape) -> int | None:
        """Estimated allocated peak under the current placement.

        Used only to size the planner correction after an OOM; never triggers a
        pre-request downgrade.
        """
        if self._measured_peaks:
            return self._shifted(self._measured_peaks, shape)
        if self.rounds:
            return self._max_covering(self._current_oom_needs, shape)
        estimates = [
            estimate
            for estimate in (
                self.calibrated_peak_bytes(shape),
                self._shifted(self._calibrated_peaks, shape),
                self._max_covering(self._startup_oom_needs, shape),
            )
            if estimate is not None
        ]
        return max(estimates) if estimates else None

    def measured_need_bytes(self, shape: WorkloadShape) -> int | None:
        """Measured need on the current placement for exactly ``shape``."""
        peaks, ooms = (
            (self._measured_peaks, self._current_oom_needs)
            if self.rounds
            else (self._calibrated_peaks, self._startup_oom_needs)
        )
        needs = [
            need for need in (peaks.get(shape), ooms.get(shape)) if need is not None
        ]
        return max(needs) if needs else None

    def shortfall_bytes(
        self, *, shape: WorkloadShape, budget_bytes: int, margin_bytes: int
    ) -> int:
        """Budget deficit for ``shape`` from same-shape measurements; 0 if unmeasured."""
        need = self.measured_need_bytes(shape)
        if need is None:
            return 0
        return max(0, need + margin_bytes - budget_bytes)

    def record_oom(
        self,
        *,
        shape: WorkloadShape,
        observed_peak_bytes: int,
        live_allocated_bytes: int,
        failed_bytes: int,
        budget_bytes: int = 0,
    ) -> int:
        """Record an OOM at ``shape`` and return the planner correction bytes."""
        self.last_shape = shape
        # Earlier phase peaks and the failing allocation may not overlap.
        needed = max(observed_peak_bytes, live_allocated_bytes + failed_bytes)
        expected = self.expected_peak_bytes(shape)
        self._current_oom_needs[shape] = max(
            needed, self._current_oom_needs.get(shape, 0)
        )
        if not self.rounds:
            self._startup_oom_needs[shape] = max(
                needed, self._startup_oom_needs.get(shape, 0)
            )
            if budget_bytes > 0:
                self._startup_oom_budgets[shape] = max(
                    budget_bytes, self._startup_oom_budgets.get(shape, 0)
                )
        if expected is not None:
            error = needed - expected
        elif budget_bytes > 0:
            error = needed - budget_bytes
        else:
            error = failed_bytes
        return max(error, MIN_OOM_CORRECTION_BYTES)

    def calibrated_placement_fits(
        self, *, shape: WorkloadShape, budget_bytes: int, margin_bytes: int
    ) -> bool:
        """Whether startup-placement evidence justifies restoring for ``shape``.

        Checks live startup measurements and startup OOM bounds first so a
        shape that exceeded warmup never restores into another OOM. Keeps
        completed warmup shapes eligible to restore once VRAM recovers above
        any transient startup OOM.
        """
        restore_ceiling = budget_bytes * (1 - RESTORE_MARGIN_FRACTION)
        lower_need = max(
            (
                need
                for source in (self._startup_oom_needs, self._calibrated_peaks)
                if (need := self._max_covering(source, shape)) is not None
            ),
            default=0,
        )
        if lower_need and lower_need + margin_bytes > restore_ceiling:
            return False
        oom_budget = self._max_covering(self._startup_oom_budgets, shape) or 0
        if oom_budget and oom_budget > restore_ceiling:
            return False
        if shape in self._calibrated_peaks:
            return True
        return (
            self._warmed_covers(shape) and budget_bytes >= self.calibrated_budget_bytes
        )

    def should_restore(
        self, *, shape: WorkloadShape, budget_bytes: int, margin_bytes: int
    ) -> bool:
        """Request-boundary restore gate for servers that never go idle."""
        if not self.rounds:
            self._restore_streak = 0
            return False
        fits = self.calibrated_placement_fits(
            shape=shape, budget_bytes=budget_bytes, margin_bytes=margin_bytes
        )
        self._restore_streak = self._restore_streak + 1 if fits else 0
        return self._restore_streak >= RESTORE_CONFIRMATIONS

    def _placement_changed(self) -> None:
        self._measured_peaks = {}
        self._current_oom_needs = {}
        self._restore_streak = 0
        self._failed_demotion = None

    def record_round(
        self, plan: AutoResidencyPlan, applied: list[AppliedResidencyChange]
    ) -> None:
        self.rounds.append(RuntimeRound(plan=plan, applied=applied))
        self._placement_changed()

    def pop_round(self) -> RuntimeRound:
        self._placement_changed()
        return self.rounds.pop()

    def record_failed_demotion(
        self, *, shape: WorkloadShape, budget_bytes: int
    ) -> None:
        self._failed_demotion = (shape, budget_bytes)

    def demotion_known_to_fail(
        self, *, shape: WorkloadShape, budget_bytes: int
    ) -> bool:
        """Avoid replanning until the request shrinks or VRAM grows back."""
        if self._failed_demotion is None:
            return False
        failed_shape, failed_budget = self._failed_demotion
        return _shape_covers(shape, failed_shape) and budget_bytes <= failed_budget * (
            1 + RESTORE_MARGIN_FRACTION
        )

    def record_request_peak(
        self, *, shape: WorkloadShape, peak_allocated_bytes: int
    ) -> None:
        self.last_shape = shape
        self._measured_peaks[shape] = max(
            peak_allocated_bytes, self._measured_peaks.get(shape, 0)
        )
        if not self.rounds:
            self._calibrated_peaks[shape] = self._measured_peaks[shape]
