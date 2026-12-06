# SPDX-License-Identifier: Apache-2.0
"""Follow the VRAM that is actually free while the server runs.

Startup calibration places components for the VRAM that was free at startup.
Later another process can take part of it, and a request can be larger than
the calibrated shape. Before each request the worker compares the expected
peak of the current placement with what the device can give now; when it does
not fit, the residency planner picks a lower-memory placement for the current
budget and the worker applies it before the request runs. An out-of-memory
error inside the forward does the same with the observed shortfall, and the
request is retried from its pre-forward state. When the VRAM comes back, the
calibrated placement is restored exactly by rolling the runtime rounds back.

Residency only decides where weights live; the kernels and their inputs are
the same, so a request produces the same bytes under every placement.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from sglang.multimodal_gen.runtime.managers.memory_managers.auto_residency import (
    AppliedResidencyChange,
    AutoResidencyPlan,
    WarmupMemoryRecord,
    estimate_default_workload_peak_bytes,
)

# Restoring moves weights back to the GPU; wait until the freed VRAM has been
# seen at two request boundaries so a co-tenant that frees and re-claims
# memory does not make every request pay a transition. The calibrated
# placement must also fit with this much of the budget to spare, so restore
# and demotion do not trigger on the same budget.
RESTORE_CONFIRMATIONS = 2
RESTORE_MARGIN_FRACTION = 0.05
# Room for allocator rounding and library workspaces above the allocated
# peak. Warmup's reserved/allocated gap is mostly reusable cache; charging it
# demoted placements that fit (32 GiB card left with 2 GiB free), and a
# placement that really needs more ends in an OOM that is retried lower.
MIN_ALLOCATOR_MARGIN_BYTES = 256 * 1024**2
# Demote-and-retry attempts for one request. The second attempt sees the
# first attempt's corrected estimate, so a third is rarely more informative
# than the error it would hide.
MAX_OOM_RETRIES = 2
MIN_OOM_CORRECTION_BYTES = 256 * 1024**2
# While lowered, an idle server re-checks the free VRAM this often, since a
# co-tenant can release it long after the last request.
RESTORE_POLL_S = 5.0

_TRIED_TO_ALLOCATE = re.compile(
    r"tried to allocate\s+([0-9.]+)\s*(b|kib|mib|gib|tib)", re.IGNORECASE
)
_UNIT_BYTES = {"b": 1, "kib": 1024, "mib": 1024**2, "gib": 1024**3, "tib": 1024**4}


def failed_allocation_bytes(error: BaseException | str) -> int:
    """Size of the allocation an allocator OOM reports, or 0 when absent."""
    match = _TRIED_TO_ALLOCATE.search(str(error))
    if match is None:
        return 0
    return int(float(match.group(1)) * _UNIT_BYTES[match.group(2).lower()])


@dataclass
class RuntimeRound:
    """One applied lowering: its plan, to re-apply after a failed restore, and
    the snapshots that restore the placement before it."""

    plan: AutoResidencyPlan
    applied: list[AppliedResidencyChange]


class RuntimeResidencyGovernor:
    """Per-rank state for placement changes after startup calibration.

    ``records`` describe the calibrated placement. Runtime rounds only lower
    device memory, so planning a further round from those records overstates
    the current usage and errs toward moving more weights off the device.

    Like the startup planner, the governor trusts the calibrated placement for
    the default workload at the budget it was calibrated with, even where the
    extrapolated peak exceeds that budget: warmup ran it, and video warmups
    are shorter than the request they stand for. An OOM withdraws that trust
    for requests at least as large.
    """

    def __init__(self) -> None:
        self.records: list[WarmupMemoryRecord] = []
        self.constant_weight_bytes = 0
        self.calibrated_budget_bytes = 0
        self.trusted_units = 0
        self.calibrated_residents: frozenset[str] = frozenset()
        self.rounds: list[RuntimeRound] = []
        self.last_units: int | None = None
        # peaks of requests served on the current placement
        self._measured_peaks: dict[int, int] = {}
        # evidence about the calibrated placement that survives runtime rounds
        self._calibrated_peaks: dict[int, int] = {}
        self._oom_needs: dict[int, int] = {}
        self._restore_streak = 0
        # (units, budget) at which the last demotion found nothing to apply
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
        default_units: int | None,
        residents: frozenset[str] = frozenset(),
    ) -> None:
        self.records = list(records)
        self.constant_weight_bytes = constant_weight_bytes
        self.calibrated_budget_bytes = budget_bytes
        self.trusted_units = max(
            [default_units or 0]
            + [record.workload_units() for record in records if record.succeeded]
        )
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
        """The nearest measured peak, shifted by the calibrated shape difference."""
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
        """Allocated peak of a request of ``units`` under the current placement.

        Completed requests on this placement are the ground truth; the
        calibrated estimate only contributes the activation difference between
        their shape and this one.
        """
        if self._measured_peaks:
            return self._shifted(self._measured_peaks, units)
        if self.rounds:
            # Not measured since the last change; the request that triggered
            # the change runs next and provides the measurement.
            return None
        return self.calibrated_need_bytes(units)

    def calibrated_need_bytes(self, units: int) -> int | None:
        """The calibrated placement's peak for ``units`` on all evidence."""
        needs = [
            need
            for need in (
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
        """How far the current placement exceeds the budget for ``units``.

        The margin is the allocator's own overhead, not the planner's reserve:
        a placement calibrated close to the budget still fits it.
        """
        if (
            not self.rounds
            and self._trusted(units)
            and budget_bytes
            >= self.calibrated_budget_bytes * (1 - RESTORE_MARGIN_FRACTION)
        ):
            return 0
        expected = self.expected_peak_bytes(units)
        if expected is None:
            return 0
        return max(0, expected + margin_bytes - budget_bytes)

    def record_oom(
        self, *, units: int, observed_peak_bytes: int, failed_bytes: int
    ) -> int:
        """Record an OOM at ``units``; return the planning correction.

        The request needed at least what it held plus the allocation that
        failed. That is also a lower bound for the calibrated placement, which
        holds at least as much, so restoring has to clear it too.
        """
        needed = observed_peak_bytes + failed_bytes
        expected = self.expected_peak_bytes(units) or self.calibrated_peak_bytes(units)
        self._oom_needs[units] = max(needed, self._oom_needs.get(units, 0))
        error = needed - expected if expected is not None else failed_bytes
        return max(error, failed_bytes, MIN_OOM_CORRECTION_BYTES)

    def calibrated_placement_fits(
        self, *, units: int, budget_bytes: int, margin_bytes: int
    ) -> bool:
        if self._trusted(units) and budget_bytes >= self.calibrated_budget_bytes:
            return True
        need = self.calibrated_need_bytes(units)
        if need is None:
            return False
        return need + margin_bytes <= budget_bytes * (1 - RESTORE_MARGIN_FRACTION)

    def should_restore(
        self, *, units: int, budget_bytes: int, margin_bytes: int
    ) -> bool:
        """Restore at a request boundary, for servers that are never idle."""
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
        """Drop the newest round once its rollback succeeded."""
        self._placement_changed()
        return self.rounds.pop()

    def record_failed_demotion(self, *, units: int, budget_bytes: int) -> None:
        self._failed_demotion = (units, budget_bytes)

    def demotion_known_to_fail(self, *, units: int, budget_bytes: int) -> bool:
        """Whether planning again would repeat the last failed demotion.

        Nothing changed that could make it succeed until the request grows
        smaller or the budget grows back.
        """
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
