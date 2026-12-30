# SPDX-License-Identifier: Apache-2.0
"""Startup auto-residency apply, validation, commit, and rollback controller."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

from sglang.multimodal_gen.runtime.managers.memory_managers.residency.apply import (
    apply_residency_changes,
    commit_residency_changes,
    rollback_residency_changes,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.planner import (
    current_placement_reserve_shortfall_bytes,
    plan_auto_residency,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.policy import (
    RESIDENT,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.report import (
    format_applied_changes,
    format_plan_summary,
    plan_summary_payload,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.targets import (
    component_runtime_weight_bytes,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.types import (
    GIB_BYTES,
    MIN_POST_ADJUSTMENT_REGRESSION_NS,
    PLACEMENT_STATUS_ADJUSTED,
    PLACEMENT_STATUS_ROLLBACK_FAILED,
    PLACEMENT_STATUS_ROLLED_BACK,
    PLACEMENT_STATUS_SKIPPED,
    PLACEMENT_STATUS_VALIDATED,
    POST_ADJUSTMENT_REGRESSION_FRACTION,
    AppliedResidencyChange,
    AutoResidencyPlan,
    AutoResidencyRollbackError,
    DefaultWorkload,
    H2DBandwidth,
    RankResidencyReport,
    WarmupMemoryRecord,
    describe_error,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.workload import (
    resolve_default_workload,
    resolve_measured_default_workload,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.server_args import ServerArgs

logger = init_logger(__name__)


def probe_weight_floor_bytes(
    modules: Mapping[str, object],
    *,
    residency_mode_of: Callable[[str], str],
) -> int:
    """Weight bytes on the device during a probe, kept out of extrapolation.

    Resident components sit on the device for the whole request and offloaded
    ones stream through it one component at a time, so the floor is the
    resident sum plus the largest streamed component.
    """
    runtime_bytes = component_runtime_weight_bytes(modules)
    resident = 0
    streamed = 0
    for name, weight_bytes in runtime_bytes.items():
        if residency_mode_of(name) == RESIDENT:
            resident += weight_bytes
        else:
            streamed = max(streamed, weight_bytes)
    return resident + streamed


def probe_total_duration_ns(
    records: Sequence[WarmupMemoryRecord],
    target_units: int | None,
) -> int:
    """Wall time of the representative full-shape probe (0 without one).

    When multiple step counts ran at the representative shape, prefer the
    primary (larger) step count and the fastest repeat at that point so a
    warm repeat replaces a cold first forward.
    """
    successful = [
        record
        for record in records
        if record.succeeded and record.total_duration_ms > 0
    ]
    if target_units is not None:
        at_target = [
            record for record in successful if record.workload_units() >= target_units
        ]
        if at_target:
            successful = at_target
    if not successful:
        return 0
    max_units = max(record.workload_units() for record in successful)
    at_largest = [
        record for record in successful if record.workload_units() == max_units
    ]
    max_steps = max(record.num_inference_steps for record in at_largest)
    at_primary_steps = [
        record for record in at_largest if record.num_inference_steps == max_steps
    ]
    duration_ms = min(record.total_duration_ms for record in at_primary_steps)
    return max(0, int(duration_ms * 1_000_000))


def format_calibration_timing(records: Sequence[WarmupMemoryRecord]) -> str:
    """One-line summary of the timing fed to the planner by the last probe."""
    successful = [record for record in records if record.succeeded]
    if not successful:
        return "calibration timing: no successful probe"
    record = max(
        successful,
        key=lambda item: (
            item.workload_units(),
            item.num_inference_steps,
            item.total_duration_ms,
        ),
    )
    stages = ", ".join(
        f"{name}={ms / 1000:.1f}s"
        for name, ms in record.stage_duration_ms.items()
        if ms >= 100
    )
    steps = ", ".join(f"{ms / 1000:.2f}" for ms in record.step_duration_ms)
    iterations = ", ".join(
        f"{name}={measured}->{target}"
        for name, (measured, target) in record.stage_iterations.items()
    )
    return (
        f"calibration timing ({record.width}x{record.height}x{record.num_frames}f, "
        f"{record.num_inference_steps} steps): "
        f"total={record.total_duration_ms / 1000:.1f}s; "
        f"stages: {stages}; steps: [{steps}]; iterations: {iterations}"
    )


class AutoResidencyController:
    """Coordinates replica-wide apply, validation, commit, and rollback rounds."""

    def __init__(
        self,
        *,
        rank: int,
        is_output_rank: bool,
        server_args: ServerArgs,
        get_modules: Callable[[], dict[str, object]],
        build_report: Callable[..., RankResidencyReport],
        all_gather: Callable[[Any], list[Any]],
        invalidate_strategies: Callable[[list[str]], None],
        ensure_h2d_bandwidth: Callable[[], H2DBandwidth] | None = None,
        resolve_workload: Callable[[ServerArgs], DefaultWorkload] = (
            resolve_default_workload
        ),
    ) -> None:
        self.rank = rank
        self.is_output_rank = is_output_rank
        self.server_args = server_args
        self._get_modules = get_modules
        self._build_report = build_report
        self._all_gather = all_gather
        self._invalidate_strategies = invalidate_strategies
        self._ensure_h2d_bandwidth = ensure_h2d_bandwidth
        self._resolve_workload = resolve_workload
        self.applied: list[AppliedResidencyChange] = []
        self.round_sizes: list[int] = []
        self.last_applied_plan: AutoResidencyPlan | None = None

    def apply_round(
        self,
        records: list[WarmupMemoryRecord],
        *,
        validate_only: bool = False,
    ) -> OutputBatch:
        """Apply or validate one warmup-calibrated residency round.

        Every rank in a replica executes this at the same queue position; the
        plan is solved from all-gathered rank reports so every rank reaches the
        same decision. Everything before the first collective is fenced into a
        skip report so an exception on one rank cannot leave peers parked in
        the collective until timeout.
        """
        if validate_only and not self.round_sizes and self.last_applied_plan is None:
            return OutputBatch(output={"status": PLACEMENT_STATUS_SKIPPED})

        workload, local_report = self._gather_safe_report(
            records=records, validate_only=validate_only
        )
        reports = self._all_gather(local_report)
        if validate_only:
            return self._validate_round(
                reports=reports, local_report=local_report, records=records
            )
        return self._plan_and_apply_round(
            reports=reports, workload=workload, records=records
        )

    def rollback_round(self) -> OutputBatch:
        """Undo the latest adjustment round after its calibration failed."""
        return self.rollback_everywhere(
            cause=None, already_failed=False, latest_round_only=True
        )

    def commit_changes(self, changes: list[AppliedResidencyChange]) -> None:
        modules = (
            self._get_modules()
            if any(
                change.previous_layerwise_resident_layers is not None
                for change in changes
            )
            else {}
        )
        commit_error = None
        try:
            commit_residency_changes(
                applied=changes,
                modules=modules,
                server_args=self.server_args,
            )
        except Exception as error:
            commit_error = describe_error(error)
        commit_errors = self._all_gather(commit_error)
        if any(error is not None for error in commit_errors):
            raise RuntimeError(
                "residency commit failed: "
                + next(error for error in commit_errors if error is not None)
            )

    def rollback_everywhere(
        self,
        *,
        cause: str | None,
        already_failed: bool,
        latest_round_only: bool = False,
    ) -> OutputBatch:
        """Roll this rank back and gather the replica-wide outcome.

        Collective-symmetric: every rank gathers exactly once.
        """
        rollback_error = self.rollback_applied_changes(
            latest_round_only=latest_round_only
        )
        gathered = self._all_gather(rollback_error)
        rank_errors = [error for error in gathered if error is not None]
        if already_failed and not rank_errors:
            rank_errors = ["a rank could not undo its own residency changes"]
        if rank_errors:
            prefix = (
                f"auto residency adjustment failed ({cause}) and rollback failed"
                if cause is not None
                else "auto residency rollback failed"
            )
            return OutputBatch(
                error=f"{prefix}: {rank_errors[0]}",
                output={"status": PLACEMENT_STATUS_ROLLBACK_FAILED},
            )
        if cause is not None:
            restored = (
                "previously calibrated placement"
                if self.applied
                else "original strategy"
            )
            return OutputBatch(
                error=(
                    f"auto residency adjustment failed; {restored} restored: {cause}"
                ),
                output={"status": PLACEMENT_STATUS_ROLLED_BACK},
            )
        if self.is_output_rank:
            if self.applied:
                logger.info(
                    "Auto residency: rolled back the latest adjustment round; "
                    "the previously calibrated placement remains active."
                )
            else:
                logger.info(
                    "Auto residency: rolled back; the residency configured at "
                    "startup is in effect again (no equivalent server-arg "
                    "changes remain)."
                )
        return OutputBatch(output={"status": PLACEMENT_STATUS_ROLLED_BACK})

    def rollback_applied_changes(
        self, *, latest_round_only: bool = False
    ) -> str | None:
        if latest_round_only:
            if not self.round_sizes:
                return None
            round_size = self.round_sizes[-1]
            if round_size == 0:
                self.round_sizes.pop()
                return None
            if round_size > len(self.applied):
                return "auto residency round history is inconsistent"
            applied = self.applied[-round_size:]
        else:
            if not self.applied:
                self.round_sizes = []
                return None
            applied = self.applied
        try:
            rollback_residency_changes(
                applied=applied,
                modules=self._get_modules(),
                server_args=self.server_args,
            )
        except Exception as error:
            logger.error(
                "Auto residency rollback failed on rank %d: %s",
                self.rank,
                error,
                exc_info=True,
            )
            return describe_error(error)
        self._invalidate_strategies(
            [adjustment.component_name for adjustment in applied]
        )
        if latest_round_only and self.round_sizes:
            del self.applied[-len(applied) :]
            self.round_sizes.pop()
        else:
            self.applied = []
            self.round_sizes = []
        self.last_applied_plan = None
        return None

    def latest_round(self) -> list[AppliedResidencyChange]:
        if not self.round_sizes:
            return []
        round_size = self.round_sizes[-1]
        if round_size <= 0 or round_size > len(self.applied):
            return []
        return self.applied[-round_size:]

    def latest_round_is_resident_only(self) -> bool:
        """Whether validation follows only execution-monotonic promotions.

        Moving an offloaded component to resident removes transfers and hooks
        from its compute path. Validation still checks VRAM safety, but a noisy
        timing sample must not undo a pure promotion.
        """
        changes = self.latest_round()
        return bool(changes) and all(
            adjustment.residency_mode != RESIDENT
            and self.server_args.residency_mode(adjustment.component_name) == RESIDENT
            for adjustment in changes
        )

    def latest_round_supports_short_validation(self) -> bool:
        """Whether one full-shape step covers every changed execution path."""
        return self.latest_round_is_resident_only()

    def _gather_safe_report(
        self,
        *,
        records: list[WarmupMemoryRecord],
        validate_only: bool,
    ) -> tuple[DefaultWorkload, RankResidencyReport]:
        try:
            if not validate_only and self._ensure_h2d_bandwidth is not None:
                self._ensure_h2d_bandwidth()
            workload = self._resolve_workload(self.server_args)
            workload = resolve_measured_default_workload(workload, records)
            local_report = self._build_report(
                workload=workload,
                records=records,
                include_candidates=not validate_only,
            )
            return workload, local_report
        except Exception as error:
            logger.warning(
                "Auto residency: rank %d could not build its report: %s",
                self.rank,
                error,
                exc_info=True,
            )
            return (
                DefaultWorkload(
                    width=None, height=None, num_frames=1, num_inference_steps=1
                ),
                RankResidencyReport(
                    rank=self.rank,
                    budget_bytes=0,
                    estimated_peak_bytes=None,
                    candidates=[],
                    skip_reason=describe_error(error),
                ),
            )

    @staticmethod
    def _find_duration_regression(
        reports: Sequence[RankResidencyReport],
    ) -> tuple[int, int, str] | None:
        regressions: list[tuple[int, int, int, str]] = []
        for report in reports:
            if report.reference_probe_duration_ns > 0 and report.probe_duration_ns > 0:
                reference_ns = report.reference_probe_duration_ns
                measured_ns = report.probe_duration_ns
                subject = "the probe's duration"
            else:
                reference_ns = report.estimated_request_duration_ns
                measured_ns = report.measured_request_duration_ns
                subject = "request duration"
            tolerance_ns = max(
                MIN_POST_ADJUSTMENT_REGRESSION_NS,
                int(reference_ns * POST_ADJUSTMENT_REGRESSION_FRACTION),
            )
            if reference_ns > 0 and measured_ns > reference_ns + tolerance_ns:
                regressions.append(
                    (measured_ns - reference_ns, reference_ns, measured_ns, subject)
                )
        if not regressions:
            return None
        _, reference_ns, measured_ns, subject = max(
            regressions, key=lambda item: item[0]
        )
        return reference_ns, measured_ns, subject

    def _validate_round(
        self,
        *,
        reports: Sequence[RankResidencyReport],
        local_report: RankResidencyReport,
        records: Sequence[WarmupMemoryRecord],
    ) -> OutputBatch:
        recovering_from_oom = any(report.warmup_oom for report in reports)
        invalid_report = next(
            (
                report
                for report in reports
                if report.skip_reason is not None or report.estimated_peak_bytes is None
            ),
            None,
        )
        if invalid_report is not None:
            reason = invalid_report.skip_reason or "no usable warmup measurement"
            return self.rollback_everywhere(
                cause=(
                    "post-adjustment calibration could not validate rank "
                    f"{invalid_report.rank}: {reason}"
                ),
                already_failed=False,
                latest_round_only=True,
            )

        if (
            self.round_sizes
            and not recovering_from_oom
            and not self.latest_round_is_resident_only()
        ):
            regression = self._find_duration_regression(reports)
            if regression is not None:
                reference_ns, measured_ns, subject = regression
                cause = (
                    f"post-adjustment calibration regressed {subject} "
                    f"from {reference_ns / 1e9:.2f}s to {measured_ns / 1e9:.2f}s"
                )
                if self.is_output_rank:
                    logger.warning("Auto residency: %s; rolling back", cause)
                    if records:
                        logger.warning(
                            "Auto residency: %s", format_calibration_timing(records)
                        )
                return self.rollback_everywhere(
                    cause=cause,
                    already_failed=False,
                    latest_round_only=True,
                )

        shortfall_bytes = current_placement_reserve_shortfall_bytes(reports)
        if shortfall_bytes > 0:
            shortfall_gib = shortfall_bytes / GIB_BYTES
            if self.is_output_rank:
                logger.warning(
                    "Auto residency calibration exceeded the VRAM budget by "
                    "%.1f GiB; rolling back the latest adjustment round.",
                    shortfall_gib,
                )
            return self.rollback_everywhere(
                cause=f"VRAM budget exceeded by {shortfall_gib:.1f} GiB",
                already_failed=False,
                latest_round_only=True,
            )

        plan = self.last_applied_plan
        if plan is None:
            return self.rollback_everywhere(
                cause="post-adjustment validation lost the selected plan",
                already_failed=False,
                latest_round_only=True,
            )

        latest_round = self.latest_round()
        short_validation = self.latest_round_supports_short_validation()
        self.commit_changes(latest_round)
        self.applied = []
        self.round_sizes = []
        self.last_applied_plan = None
        if self.is_output_rank:
            self._log_validation_passed(
                local_report=local_report, short_validation=short_validation
            )
        return OutputBatch(
            output=plan_summary_payload(plan=plan, status=PLACEMENT_STATUS_VALIDATED)
        )

    def _log_validation_passed(
        self,
        *,
        local_report: RankResidencyReport,
        short_validation: bool,
    ) -> None:
        if short_validation:
            result = "full-shape minimum-step memory check passed"
        elif (
            local_report.reference_probe_duration_ns > 0
            and local_report.probe_duration_ns > 0
        ):
            reference_ns = local_report.reference_probe_duration_ns
            measured_ns = local_report.probe_duration_ns
            change = (measured_ns - reference_ns) / reference_ns
            result = (
                "probe wall time "
                f"{reference_ns / 1e9:.2f}s -> {measured_ns / 1e9:.2f}s "
                f"({change:+.1%})"
            )
        elif (
            local_report.estimated_request_duration_ns > 0
            and local_report.measured_request_duration_ns > 0
        ):
            reference_ns = local_report.estimated_request_duration_ns
            measured_ns = local_report.measured_request_duration_ns
            change = (measured_ns - reference_ns) / reference_ns
            result = (
                "calibrated request estimate "
                f"{reference_ns / 1e9:.2f}s -> {measured_ns / 1e9:.2f}s "
                f"({change:+.1%})"
            )
        else:
            result = "memory and execution checks passed"
        logger.info(
            "Auto residency: post-adjustment validation passed (%s); "
            "keeping the selected placement.",
            result,
        )

    def _plan_and_apply_round(
        self,
        *,
        reports: list[RankResidencyReport],
        workload: DefaultWorkload,
        records: Sequence[WarmupMemoryRecord],
    ) -> OutputBatch:
        plan = plan_auto_residency(reports=reports)
        summary = format_plan_summary(plan=plan, workload=workload, records=records)
        if self.is_output_rank and records:
            logger.info("Auto residency: %s", format_calibration_timing(records))
        if plan.skip_reason is not None or not plan.changes:
            if self.is_output_rank:
                logger.info("%s", summary)
            return OutputBatch(
                output=plan_summary_payload(plan=plan, status=PLACEMENT_STATUS_SKIPPED)
            )

        apply_error: str | None = None
        local_rollback_failed = False
        # Keep round history aligned across ranks: a zero entry marks a rank
        # whose transactional apply failed before committing so a peer-induced
        # rollback leaves earlier calibrated rounds untouched.
        self.round_sizes.append(0)
        try:
            newly_applied = apply_residency_changes(
                plan=plan,
                modules=self._get_modules(),
                server_args=self.server_args,
                rank=self.rank,
            )
            if not newly_applied:
                raise RuntimeError("placement plan applied no residency changes")
            self.applied.extend(newly_applied)
            self.round_sizes[-1] = len(newly_applied)
        except AutoResidencyRollbackError as error:
            logger.error(
                "Auto residency adjustment failed on rank %d and the rank "
                "could not roll itself back: %s",
                self.rank,
                error,
                exc_info=True,
            )
            apply_error = describe_error(error)
            local_rollback_failed = True
        except Exception as error:  # this rank already rolled itself back
            logger.error(
                "Auto residency adjustment failed on rank %d: %s",
                self.rank,
                error,
                exc_info=True,
            )
            apply_error = describe_error(error)

        gathered = self._all_gather((apply_error, local_rollback_failed))
        rank_errors = [error for error, _ in gathered if error is not None]
        any_rollback_failed = any(failed for _, failed in gathered)
        if rank_errors:
            return self.rollback_everywhere(
                cause=rank_errors[0],
                already_failed=any_rollback_failed,
                latest_round_only=True,
            )

        self._invalidate_strategies(
            [candidate.component_name for candidate in plan.changes]
        )
        self.last_applied_plan = plan
        if self.is_output_rank:
            logger.info("%s", summary)
            logger.info("%s", format_applied_changes(plan=plan))
        return OutputBatch(
            output=plan_summary_payload(
                plan=plan,
                status=PLACEMENT_STATUS_ADJUSTED,
                short_validation=self.latest_round_supports_short_validation(),
            )
        )
