# SPDX-License-Identifier: Apache-2.0
"""Follow free VRAM at runtime on single-GPU replicas using measurements only."""

from __future__ import annotations

import re

import msgspec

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

_TRIED_TO_ALLOCATE = re.compile(
    r"tried to allocate\s+([0-9.]+)\s*(b|kib|mib|gib|tib)", re.IGNORECASE
)
_UNIT_BYTES = {"b": 1, "kib": 1024, "mib": 1024**2, "gib": 1024**3, "tib": 1024**4}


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


def prepare_runtime_report(
    report: RankResidencyReport,
    *,
    calibrated_residents: frozenset[str],
    correction_bytes: int = 0,
) -> RankResidencyReport:
    """Adapt a warmup-derived report for runtime demotion planning.

    Enforces the live physical budget on measured phases without startup peak
    caps, and marks startup residents as present in every measured phase so
    their weights are not counted twice.
    """
    return msgspec.structs.replace(
        report,
        enforce_measured_budget=True,
        active_components_by_phase={
            phase: tuple(
                sorted(
                    calibrated_residents
                    | set(report.active_components_by_phase.get(phase, ()))
                )
            )
            for phase in report.estimated_peak_bytes_by_phase
        },
        peak_allocation_limit_bytes=None,
        phase_allocation_limit_bytes={},
        planning_headroom_correction_bytes=(
            report.planning_headroom_correction_bytes + correction_bytes
        ),
    )


class RuntimeRound(msgspec.Struct, frozen=True):
    """One applied runtime demotion and the snapshots that undo it."""

    plan: AutoResidencyPlan
    applied: list[AppliedResidencyChange]


class RuntimeResidencyGovernor:
    """Per-rank state for runtime placement changes after server warmup.

    Pre-request demotion uses only same-shape measurements (completed peak or
    startup OOM lower bound); restoration requires startup proof or a completed
    peak on the startup placement with 5% budget headroom.
    """

    def __init__(self) -> None:
        self.records: list[WarmupMemoryRecord] = []
        self.constant_weight_bytes = 0
        self.calibrated_budget_bytes = 0
        self.trusted_units = 0
        self.calibrated_residents: frozenset[str] = frozenset()
        self.rounds: list[RuntimeRound] = []
        self.last_units: int | None = None
        # Peaks of requests completed on the current placement.
        self._measured_peaks: dict[int, int] = {}
        # Evidence about the startup placement that survives runtime rounds.
        self._calibrated_peaks: dict[int, int] = {}
        self._oom_needs: dict[int, int] = {}
        self._restore_streak = 0
        # (units, budget) at which the last demotion found no lower placement.
        self._failed_demotion: tuple[int, int] | None = None

    @property
    def calibrated(self) -> bool:
        return any(record.succeeded for record in self.records)

    @property
    def demoted(self) -> bool:
        return bool(self.rounds)

    def calibrate(
        self,
        records: list[WarmupMemoryRecord],
        *,
        constant_weight_bytes: int,
        budget_bytes: int,
        default_units: int | None = None,
        residents: frozenset[str] = frozenset(),
        placement_calibrated: bool = False,
    ) -> None:
        self.records = list(records)
        self.constant_weight_bytes = constant_weight_bytes
        self.calibrated_budget_bytes = budget_bytes
        measured_units = [
            record.workload_units() for record in records if record.succeeded
        ]
        # Without startup calibration, only shapes that actually succeeded in
        # warmup are proven to fit the static startup placement.
        if placement_calibrated and default_units is not None:
            measured_units.append(default_units)
        self.trusted_units = max(measured_units, default=0)
        self.calibrated_residents = residents
        self.rounds = []
        self._measured_peaks = {}
        self._calibrated_peaks = {}
        self._oom_needs = {}
        self._restore_streak = 0
        self._failed_demotion = None

    def calibrated_peak_bytes(self, units: int) -> int | None:
        return estimate_default_workload_peak_bytes(
            records=self.records,
            target_units=units,
            constant_weight_bytes=self.constant_weight_bytes,
        )

    def _shifted(self, peaks: dict[int, int], units: int) -> int | None:
        if not peaks:
            return None
        reference_units = min(peaks, key=lambda measured: abs(measured - units))
        if reference_units == units:
            return peaks[units]
        calibrated = self.calibrated_peak_bytes(units)
        reference_calibrated = self.calibrated_peak_bytes(reference_units)
        if calibrated is None or reference_calibrated is None:
            return None
        return max(0, peaks[reference_units] + calibrated - reference_calibrated)

    def expected_peak_bytes(self, units: int) -> int | None:
        """Estimated allocated peak under the current placement.

        Used only to size the planner correction after an OOM; never triggers a
        pre-request downgrade.
        """
        if self._measured_peaks:
            return self._shifted(self._measured_peaks, units)
        if self.rounds:
            return None
        estimates = [
            estimate
            for estimate in (
                self.calibrated_peak_bytes(units),
                self._shifted(self._calibrated_peaks, units),
                max(
                    (
                        need
                        for oom_units, need in self._oom_needs.items()
                        if oom_units <= units
                    ),
                    default=None,
                ),
            )
            if estimate is not None
        ]
        return max(estimates) if estimates else None

    def measured_need_bytes(self, units: int) -> int | None:
        """Measured need on the current placement for exactly ``units``."""
        if self.rounds:
            return self._measured_peaks.get(units)
        needs = [
            need
            for need in (self._calibrated_peaks.get(units), self._oom_needs.get(units))
            if need is not None
        ]
        return max(needs) if needs else None

    def _trusted(self, units: int) -> bool:
        return units <= self.trusted_units and not any(
            oom_units <= units for oom_units in self._oom_needs
        )

    def shortfall_bytes(
        self, *, units: int, budget_bytes: int, margin_bytes: int
    ) -> int:
        """Budget deficit for ``units`` from same-shape measurements; 0 if unmeasured."""
        need = self.measured_need_bytes(units)
        if need is None:
            return 0
        return max(0, need + margin_bytes - budget_bytes)

    def record_oom(
        self, *, units: int, observed_peak_bytes: int, failed_bytes: int
    ) -> int:
        """Record an OOM at ``units`` and return the planner correction bytes."""
        needed = observed_peak_bytes + failed_bytes
        expected = self.expected_peak_bytes(units) or self.calibrated_peak_bytes(units)
        self._oom_needs[units] = max(needed, self._oom_needs.get(units, 0))
        error = needed - expected if expected is not None else failed_bytes
        return max(error, failed_bytes, MIN_OOM_CORRECTION_BYTES)

    def calibrated_placement_fits(
        self, *, units: int, budget_bytes: int, margin_bytes: int
    ) -> bool:
        """Whether measurements prove the startup placement fits ``units``.

        An OOM alone is only a lower bound and never restores without a
        completed request of this shape on the startup placement.
        """
        if self._trusted(units) and budget_bytes >= self.calibrated_budget_bytes:
            return True
        peak = self._calibrated_peaks.get(units)
        if peak is None:
            return False
        need = max(peak, self._oom_needs.get(units, 0))
        return need + margin_bytes <= budget_bytes * (1 - RESTORE_MARGIN_FRACTION)

    def should_restore(
        self, *, units: int, budget_bytes: int, margin_bytes: int
    ) -> bool:
        """Request-boundary restore gate for servers that never go idle."""
        if not self.rounds:
            self._restore_streak = 0
            return False
        fits = self.calibrated_placement_fits(
            units=units, budget_bytes=budget_bytes, margin_bytes=margin_bytes
        )
        self._restore_streak = self._restore_streak + 1 if fits else 0
        return self._restore_streak >= RESTORE_CONFIRMATIONS

    def _placement_changed(self) -> None:
        self._measured_peaks = {}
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

    def record_failed_demotion(self, *, units: int, budget_bytes: int) -> None:
        self._failed_demotion = (units, budget_bytes)

    def demotion_known_to_fail(self, *, units: int, budget_bytes: int) -> bool:
        """Avoid replanning until the request shrinks or VRAM grows back."""
        if self._failed_demotion is None:
            return False
        failed_units, failed_budget = self._failed_demotion
        return units >= failed_units and budget_bytes <= failed_budget * (
            1 + RESTORE_MARGIN_FRACTION
        )

    def record_request_peak(self, *, units: int, peak_allocated_bytes: int) -> None:
        self.last_units = units
        self._measured_peaks[units] = max(
            peak_allocated_bytes, self._measured_peaks.get(units, 0)
        )
        if not self.rounds:
            self._calibrated_peaks[units] = self._measured_peaks[units]
