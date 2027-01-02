# SPDX-License-Identifier: Apache-2.0
"""Follow free VRAM at runtime on single-GPU replicas using measurements only."""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence

import msgspec

from sglang.multimodal_gen.runtime.managers.memory_managers.residency.planner import (
    candidate_phase_device_delta_bytes,
    vram_reserve_bytes,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.policy import (
    RESIDENT,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.types import (
    AppliedResidencyChange,
    AutoResidencyPlan,
    RankResidencyReport,
    ResidencyTarget,
    WarmupMemoryRecord,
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
    budget_bytes: int = 0
    stage_name: str | None = None
    stage_index: int | None = None


class RuntimeRound(msgspec.Struct, frozen=True):
    """One applied runtime demotion and the snapshots that undo it."""

    plan: AutoResidencyPlan
    applied: list[AppliedResidencyChange]


def matching_stage_phases(
    phase_names: Iterable[str],
    *,
    stage_index: int | None = None,
    stage_name: str | None = None,
) -> frozenset[str]:
    """Return warmup phase keys belonging to the stage that ran out of memory."""
    if stage_name is None:
        return frozenset()
    names = list(phase_names)
    if stage_index is not None:
        prefix = f"{stage_index}:{stage_name}:"
        indexed = frozenset(name for name in names if name.startswith(prefix))
        if indexed:
            return indexed
    matched = []
    for name in names:
        if name == stage_name or name.startswith(f"{stage_name}:"):
            matched.append(name)
            continue
        parts = name.split(":", 2)
        if len(parts) >= 3 and parts[0].isdigit() and parts[1] == stage_name:
            matched.append(name)
    return frozenset(matched)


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


def _full_device_weight_bytes_by_component(
    report: RankResidencyReport,
) -> dict[str, int]:
    full_weights = dict(report.current_active_weight_bytes_by_component)
    for candidate in report.candidates:
        name = candidate.component_name
        full_weights[name] = max(
            full_weights.get(name, 0), candidate.target_device_weight_bytes
        )
    return full_weights


def _untracked_gap_bytes(
    estimated_peak: int | None, phase_peaks: Mapping[str, int]
) -> int:
    if phase_peaks and estimated_peak is not None:
        return max(0, estimated_peak - max(phase_peaks.values()))
    return 0


def _phase_change_delta_bytes(
    change: ResidencyTarget,
    *,
    active: Collection[str],
    used: Collection[str],
    prefetched: Collection[str],
    full_weight_transitions: Collection[str],
    current_mode: str,
    full_device_weight_bytes: int,
) -> int:
    return candidate_phase_device_delta_bytes(
        change,
        present_components=active,
        measured_components=active,
        used_components=used,
        prefetched_components=prefetched,
        full_weight_transition_components=full_weight_transitions,
        current_mode=current_mode,
        full_device_weight_bytes=full_device_weight_bytes,
    )


def _rebase_runtime_report(
    report: RankResidencyReport,
    *,
    calibrated_residents: frozenset[str],
    applied_rounds: Sequence[RuntimeRound],
) -> tuple[int | None, dict[str, int], dict[str, tuple[str, ...]]]:
    """Shift startup phase peaks and resident sets through applied rounds."""
    phase_peaks = dict(report.estimated_peak_bytes_by_phase)
    phase_sets = {phase: _phase_components(report, phase) for phase in phase_peaks}
    for active, _, _, _ in phase_sets.values():
        active.update(calibrated_residents)
    full_weights = _full_device_weight_bytes_by_component(report)
    estimated_peak = report.estimated_peak_bytes
    untracked_gap = _untracked_gap_bytes(estimated_peak, phase_peaks)

    for runtime_round in applied_rounds:
        for change in runtime_round.plan.changes:
            name = change.component_name
            if phase_peaks:
                for phase, (active, used, prefetched, fwt) in phase_sets.items():
                    delta = _phase_change_delta_bytes(
                        change,
                        active=active,
                        used=used,
                        prefetched=prefetched,
                        full_weight_transitions=fwt,
                        current_mode=change.residency_mode,
                        full_device_weight_bytes=full_weights.get(name, 0),
                    )
                    phase_peaks[phase] = max(0, phase_peaks[phase] + delta)
                    if change.permanent_residency:
                        active.add(name)
                    elif name not in used and name not in prefetched:
                        active.discard(name)
            elif estimated_peak is not None:
                estimated_peak = max(0, estimated_peak + _unphased_change_delta(change))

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


def _target_phases(
    phase_peaks: Mapping[str, int], constrained_phases: Collection[str] | None
) -> list[str]:
    if not constrained_phases:
        return list(phase_peaks)
    matched = [phase for phase in phase_peaks if phase in constrained_phases]
    return matched or list(phase_peaks)


def prepare_runtime_report(
    report: RankResidencyReport,
    *,
    calibrated_residents: frozenset[str],
    applied_rounds: Sequence[RuntimeRound] = (),
    measured_need_bytes: int = 0,
    required_savings_bytes: int = 0,
    constrained_phases: Collection[str] | None = None,
) -> RankResidencyReport:
    """Adapt a warmup-derived report for runtime demotion planning.

    Rebases startup phase peaks through prior runtime rounds, enforces the live
    physical budget, and raises the constrained phase(s) once to cover
    ``measured_need_bytes`` and ``required_savings_bytes``.
    """
    estimated_peak, phase_peaks, active_by_phase = _rebase_runtime_report(
        report,
        calibrated_residents=calibrated_residents,
        applied_rounds=applied_rounds,
    )
    untracked_gap = _untracked_gap_bytes(estimated_peak, phase_peaks)
    target_phases = _target_phases(phase_peaks, constrained_phases)
    max_target_peak = (
        max(phase_peaks[phase] for phase in target_phases)
        if target_phases
        else estimated_peak
    )
    if max_target_peak is not None:
        shift = max(0, measured_need_bytes - max_target_peak)
        if required_savings_bytes > 0:
            reserve = vram_reserve_bytes(
                report.budget_bytes,
                target_workload_measured=(
                    not report.warmup_oom and report.target_workload_measured
                ),
            )
            tightest_available = (
                report.budget_bytes
                - (max_target_peak + shift)
                - reserve
                - report.planning_headroom_correction_bytes
            )
            shift += max(0, tightest_available + required_savings_bytes)
        if shift > 0:
            if target_phases:
                for phase in target_phases:
                    phase_peaks[phase] += shift
                if estimated_peak is not None:
                    estimated_peak = max(phase_peaks.values()) + untracked_gap
            elif estimated_peak is not None:
                estimated_peak += shift
    return msgspec.structs.replace(
        report,
        estimated_peak_bytes=estimated_peak,
        estimated_peak_bytes_by_phase=phase_peaks,
        active_components_by_phase=active_by_phase,
        enforce_measured_budget=True,
    )


def plan_peak_vram_savings_bytes(
    report: RankResidencyReport,
    plan: AutoResidencyPlan,
    *,
    constrained_phases: Collection[str] | None = None,
) -> int:
    """Net peak VRAM reduction across ``report``'s constrained phases under ``plan``."""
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

    target_phases = _target_phases(phase_peaks, constrained_phases)
    full_weights = _full_device_weight_bytes_by_component(report)
    current_modes = {
        candidate.component_name: candidate.target_mode()
        for candidate in report.candidates
        if candidate.current_placement
    }
    peak_before = max(phase_peaks[phase] for phase in target_phases)
    peak_after = 0
    for phase in target_phases:
        phase_peak = phase_peaks[phase]
        resource_name = f"gpu:rank{report.rank}:{phase}"
        if resource_name in plan.resource_delta_bytes:
            delta = plan.resource_delta_bytes[resource_name]
        else:
            active, used, prefetched, fwt = _phase_components(report, phase)
            delta = sum(
                _phase_change_delta_bytes(
                    change,
                    active=active,
                    used=used,
                    prefetched=prefetched,
                    full_weight_transitions=fwt,
                    current_mode=current_modes.get(
                        change.component_name, change.residency_mode
                    ),
                    full_device_weight_bytes=full_weights.get(change.component_name, 0),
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

    def __init__(
        self,
        *,
        on_oom_demotion: Callable[[], None] | None = None,
    ) -> None:
        self._on_oom_demotion = on_oom_demotion
        self.records: list[WarmupMemoryRecord] = []
        self.calibrated_budget_bytes = 0
        self.calibrated_residents: frozenset[str] = frozenset()
        self.calibrated_component_weights: dict[str, int] = {}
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
        budget_bytes: int,
        component_weights: Mapping[str, int] | None = None,
        residents: frozenset[str] = frozenset(),
    ) -> None:
        self.records = list(records)
        self.calibrated_budget_bytes = budget_bytes
        self.calibrated_component_weights = dict(component_weights or {})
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
        """Record an OOM at ``shape`` and return its measured memory lower bound."""
        self.last_shape = shape
        # Earlier phase peaks and the failing allocation may not overlap.
        needed = max(observed_peak_bytes, live_allocated_bytes + failed_bytes)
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
        return needed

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
        self,
        plan: AutoResidencyPlan,
        applied: list[AppliedResidencyChange],
        *,
        from_oom: bool = False,
    ) -> None:
        self.rounds.append(RuntimeRound(plan=plan, applied=applied))
        self._placement_changed()
        if from_oom and self._on_oom_demotion is not None:
            self._on_oom_demotion()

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
