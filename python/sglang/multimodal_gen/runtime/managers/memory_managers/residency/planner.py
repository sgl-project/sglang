# SPDX-License-Identifier: Apache-2.0
"""Select a placement that fits the limits reported by every rank."""

from __future__ import annotations

import time
from collections.abc import Collection, Iterable

from sglang.multimodal_gen.runtime.managers.memory_managers.budget.placement import (
    NoFeasiblePlacementError,
    PlacementOption,
    optimize_placement,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.components import (
    RESIDENCY_POLICY_STRIDED,
    is_dit_component_name,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.policy import (
    LAYERWISE_OFFLOAD,
    RESIDENT,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.types import (
    AUTO_PLACEMENT_LATENCY_TOLERANCE_NS,
    EXTRAPOLATED_VRAM_RESERVE_FRACTION,
    MAX_MEASURED_VRAM_RESERVE_FRACTION,
    MAX_VRAM_RESERVE_FRACTION,
    MEASURED_VRAM_RESERVE_FRACTION,
    MIN_UNCALIBRATED_VRAM_RESERVE_BYTES,
    MIN_VRAM_RESERVE_BYTES,
    AutoResidencyPlan,
    RankResidencyReport,
    ResidencyTarget,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


def rank_candidates_by_h2d_savings(
    candidates: Iterable[ResidencyTarget],
) -> list[ResidencyTarget]:
    """Biggest per-request H2D savings first; name breaks ties deterministically.

    Shared by the placement plan and the post-request residency hint so both
    use the same benefit ordering.
    """
    return sorted(
        candidates,
        key=lambda candidate: (
            -candidate.h2d_bytes_per_request,
            candidate.component_name,
            candidate.option_key(),
        ),
    )


def _skip_plan(
    reason: str,
    *,
    recovering_from_oom: bool = False,
    current_placement_reserve_shortfall_bytes: int = 0,
) -> AutoResidencyPlan:
    return AutoResidencyPlan(
        recovering_from_oom=recovering_from_oom,
        skip_reason=reason,
        current_placement_reserve_shortfall_bytes=(
            current_placement_reserve_shortfall_bytes
        ),
    )


def vram_reserve_bytes(budget_bytes: int, *, target_workload_measured: bool) -> int:
    reserve_fraction = (
        MEASURED_VRAM_RESERVE_FRACTION
        if target_workload_measured
        else EXTRAPOLATED_VRAM_RESERVE_FRACTION
    )
    floor_fraction = (
        MAX_MEASURED_VRAM_RESERVE_FRACTION
        if target_workload_measured
        else MAX_VRAM_RESERVE_FRACTION
    )
    minimum_floor = (
        0 if target_workload_measured else MIN_UNCALIBRATED_VRAM_RESERVE_BYTES
    )
    capped_floor = min(
        MIN_VRAM_RESERVE_BYTES,
        budget_bytes,
        max(
            minimum_floor,
            int(budget_bytes * floor_fraction),
        ),
    )
    return max(int(budget_bytes * reserve_fraction), capped_floor)


def current_placement_reserve_deficit_bytes(
    reports: Iterable[RankResidencyReport],
) -> int:
    """Return the largest explicit VRAM reserve deficit of the measured placement."""
    reports = list(reports)
    if not reports:
        return 0
    target_workload_measured = not any(report.warmup_oom for report in reports) and any(
        report.target_workload_measured for report in reports
    )
    shortfalls = []
    for report in reports:
        if report.estimated_peak_bytes is None:
            continue
        reserve = vram_reserve_bytes(
            report.budget_bytes,
            target_workload_measured=target_workload_measured,
        )
        measured_peak = max(
            [
                report.estimated_peak_bytes,
                *report.estimated_peak_bytes_by_phase.values(),
            ]
        )
        # Candidate deltas are intentionally solved against live allocated
        # bytes, so reclaimable allocator cache is not charged twice. Once a
        # placement has actually run, however, its mapped allocator footprint
        # must still leave the same reserve for the next request.
        realized_footprint = max(measured_peak, report.observed_reserved_bytes)
        shortfalls.append(realized_footprint + reserve - report.budget_bytes)
    return max(0, max(shortfalls, default=0))


def current_placement_allocation_limit_shortfall_bytes(
    reports: Iterable[RankResidencyReport],
) -> int:
    """Return the largest violation of frozen peak or per-phase allocation limits."""
    shortfalls = []
    for report in reports:
        if report.estimated_peak_bytes is None:
            continue
        measured_peak = max(
            [
                report.estimated_peak_bytes,
                *report.estimated_peak_bytes_by_phase.values(),
            ]
        )
        if report.peak_allocation_limit_bytes is not None:
            shortfalls.append(measured_peak - report.peak_allocation_limit_bytes)
        for phase_name, phase_peak in report.estimated_peak_bytes_by_phase.items():
            phase_limit = report.phase_allocation_limit_bytes.get(
                _phase_base_name(phase_name)
            )
            if phase_limit is not None:
                shortfalls.append(phase_peak - phase_limit)
    return max(0, max(shortfalls, default=0))


def current_placement_reserve_shortfall_bytes(
    reports: Iterable[RankResidencyReport],
) -> int:
    """Return the largest allocation or reserve deficit of the measured placement.

    This checks the placement that just executed without regenerating a
    candidate frontier or running the optimizer. It is therefore suitable for
    the single post-adjustment validation pass.
    """
    reports = list(reports)
    return max(
        current_placement_reserve_deficit_bytes(reports),
        current_placement_allocation_limit_shortfall_bytes(reports),
    )


def _phase_base_name(phase_name: str) -> str:
    return phase_name.split(":layout:", 1)[0]


def _phase_allocation_limit(report: RankResidencyReport, phase_name: str) -> int | None:
    return report.phase_allocation_limit_bytes.get(
        _phase_base_name(phase_name), report.peak_allocation_limit_bytes
    )


def _binding_phase_constraints(
    report: RankResidencyReport,
    candidate_component_names: set[str],
    *,
    reserve_bytes: int,
) -> list[
    tuple[
        str,
        int,
        tuple[str, ...],
        tuple[str, ...],
        tuple[str, ...],
        tuple[str, ...],
        tuple[str, ...],
    ]
]:
    """Keep the binding measured and conservative unobserved phases.

    Every candidate has the same device delta in phases with the same active
    component set, so only the phase with the least remaining budget binds;
    removing the others reduces the exact optimizer's resource dimension
    without changing its feasible placements. The remaining budget includes a
    frozen allocation limit, so a smaller peak can still bind. A short
    calibration may not reach a later
    timestep-routed component (for example the second DiT in a two-stage
    denoiser), so give each unobserved candidate a synthetic phase at the
    measured request peak. This prevents permanent residents from being
    placed in memory that the later component may need. Components left on the
    device at request end also carry into the next request, so add their weight
    to cold-start phases that did not observe them yet.
    """
    phase_peaks = report.estimated_peak_bytes_by_phase
    if not phase_peaks:
        if report.estimated_peak_bytes is None:
            return []
        phase_peaks = {"request": report.estimated_peak_bytes}
    request_peak = (
        report.estimated_peak_bytes
        if report.estimated_peak_bytes is not None
        else max(phase_peaks.values())
    )
    current_device_bytes = dict(report.current_device_weight_bytes_by_component)
    current_active_bytes = dict(report.current_active_weight_bytes_by_component)

    def tightness(phase_name: str, peak: int) -> tuple[int, str]:
        limit = report.budget_bytes - reserve_bytes
        allocation_limit = _phase_allocation_limit(report, phase_name)
        if allocation_limit is not None:
            limit = min(limit, allocation_limit)
        return peak - limit, phase_name

    for candidate in report.candidates:
        if (
            candidate.current_placement
            and candidate.component_name not in current_device_bytes
        ):
            current_device_bytes[candidate.component_name] = (
                candidate.target_device_weight_bytes
            )
    steady_state_components = {
        candidate.component_name
        for candidate in report.candidates
        if candidate.current_placement and candidate.permanent_residency
    }
    steady_state_components.update(
        component_name
        for phase_name, components in report.active_components_by_phase.items()
        if phase_name == "idle" or phase_name.startswith("idle:layout:")
        for component_name in components
        if component_name not in candidate_component_names
    )

    binding: dict[
        tuple[
            tuple[str, ...],
            tuple[str, ...],
            tuple[str, ...],
            tuple[str, ...],
            tuple[str, ...],
        ],
        tuple[str, int],
    ] = {}
    attributed_baselines = []
    for phase_name, phase_peak in phase_peaks.items():
        measured_components = set(report.active_components_by_phase.get(phase_name, ()))
        used = tuple(sorted(report.used_components_by_phase.get(phase_name, ())))
        prefetched = tuple(
            sorted(report.prefetched_components_by_phase.get(phase_name, ()))
        )
        full_weight_transitions = tuple(
            sorted(
                set(
                    report.full_weight_transition_components_by_phase.get(
                        phase_name, ()
                    )
                )
                & candidate_component_names
            )
        )
        carried_components = steady_state_components - measured_components
        phase_peak += sum(
            current_device_bytes.get(component_name, 0)
            for component_name in carried_components
        )
        attributed_baselines.append(
            max(
                0,
                phase_peak
                - sum(
                    current_active_bytes.get(component_name, 0)
                    for component_name in (
                        (measured_components - steady_state_components)
                        | set(used)
                        | set(full_weight_transitions)
                    )
                ),
            )
        )
        # An OOM can unwind before the component manager publishes its phase
        # snapshot. The resulting request:untracked peak is useful as a
        # conservative baseline for the synthetic component phases below, but
        # no placement can release an empty-layout constraint directly.
        if (
            report.warmup_oom
            and not used
            and not prefetched
            and not full_weight_transitions
        ):
            continue
        present = tuple(
            sorted(
                (measured_components | steady_state_components)
                & candidate_component_names
            )
        )
        measured = tuple(sorted(measured_components & candidate_component_names))
        layout = (present, measured, used, prefetched, full_weight_transitions)
        current = binding.get(layout)
        if current is None or tightness(phase_name, phase_peak) > tightness(*current):
            binding[layout] = (phase_name, phase_peak)
    observed_components = {
        component_name
        for (_, _, used, prefetched, full_weight_transitions) in binding
        for component_name in (
            set(used) | set(prefetched) | set(full_weight_transitions)
        )
    }
    # Separate the stable/request activation baseline from transient component
    # weights before constructing phases that a short failed probe did not
    # reach. Reusing the largest component-prefetch peak verbatim would charge
    # those weights to every later component and can make every lower-memory
    # target look infeasible. The post-placement warmup remains the authority
    # for previously unobserved activation memory.
    synthetic_base_peak = (
        max(attributed_baselines) if attributed_baselines else request_peak
    )
    synthetic_components = (
        candidate_component_names
        if report.warmup_oom or report.require_feasible_placement
        else candidate_component_names - observed_components
    )
    for component_name in sorted(synthetic_components):
        present = tuple(
            sorted(
                (steady_state_components | {component_name}) & candidate_component_names
            )
        )
        layout = (present, (), (component_name,), (), ())
        synthetic = (
            (
                f"lower-bound:{component_name}"
                if component_name in observed_components
                else f"unobserved:{component_name}"
            ),
            synthetic_base_peak
            + (
                0
                if component_name in steady_state_components
                else current_active_bytes.get(component_name, 0)
            ),
        )
        current = binding.get(layout)
        if current is None or tightness(*synthetic)[0] > tightness(*current)[0]:
            binding[layout] = synthetic
    return [
        (
            f"gpu:rank{report.rank}:{phase_name}",
            phase_peak,
            present,
            measured,
            used,
            prefetched,
            full_weight_transitions,
        )
        for (present, measured, used, prefetched, full_weight_transitions), (
            phase_name,
            phase_peak,
        ) in sorted(binding.items(), key=lambda item: item[1][0])
    ]


def _consensus_candidates(
    reports: list[RankResidencyReport],
) -> list[ResidencyTarget]:
    """Merge per-rank candidates: keep components every rank agrees on.

    Sizes are worst-cased with the per-rank maximum so an adjustment never
    fits on one rank but overflows another.
    """
    per_rank_maps = [
        {candidate.option_key(): candidate for candidate in report.candidates}
        for report in reports
    ]
    common_keys = set(per_rank_maps[0])
    for candidate_map in per_rank_maps[1:]:
        common_keys &= set(candidate_map)

    merged = []
    for option_key in sorted(common_keys):
        rank_candidates = [candidate_map[option_key] for candidate_map in per_rank_maps]
        modes = {candidate.residency_mode for candidate in rank_candidates}
        if len(modes) != 1:
            continue
        component_names = {candidate.component_name for candidate in rank_candidates}
        targets = {
            candidate.target_layerwise_resident_layers for candidate in rank_candidates
        }
        policy_targets = {
            candidate.target_layerwise_residency_policies
            for candidate in rank_candidates
        }
        pinned_targets = {
            candidate.target_layerwise_pinned_layers for candidate in rank_candidates
        }
        permanent = {candidate.permanent_residency for candidate in rank_candidates}
        target_modes = {
            candidate.target_residency_mode for candidate in rank_candidates
        }
        current = {candidate.current_placement for candidate in rank_candidates}
        if (
            len(component_names) != 1
            or len(targets) != 1
            or len(policy_targets) != 1
            or len(pinned_targets) != 1
            or len(permanent) != 1
            or len(target_modes) != 1
            or len(current) != 1
        ):
            continue
        concurrent_prefetch_delta = None
        if any(
            candidate.concurrent_prefetch_device_delta_bytes is not None
            for candidate in rank_candidates
        ):
            concurrent_prefetch_delta = max(
                candidate.concurrent_prefetch_delta() for candidate in rank_candidates
            )
        merged.append(
            ResidencyTarget(
                component_name=component_names.pop(),
                residency_mode=modes.pop(),
                target_resident_weight_bytes=max(
                    candidate.target_resident_weight_bytes
                    for candidate in rank_candidates
                ),
                h2d_bytes_per_request=min(
                    candidate.h2d_bytes_per_request for candidate in rank_candidates
                ),
                target_layerwise_resident_layers=targets.pop(),
                target_layerwise_residency_policies=policy_targets.pop(),
                target_layerwise_pinned_layers=pinned_targets.pop(),
                pinned_host_delta_bytes=max(
                    candidate.pinned_host_delta_bytes for candidate in rank_candidates
                ),
                host_unpin_scratch_bytes=max(
                    candidate.host_unpin_scratch_bytes for candidate in rank_candidates
                ),
                host_pin_scratch_bytes=max(
                    candidate.host_pin_scratch_bytes for candidate in rank_candidates
                ),
                host_materialize_scratch_bytes=max(
                    candidate.host_materialize_scratch_bytes
                    for candidate in rank_candidates
                ),
                device_transition_delta_bytes=max(
                    candidate.device_transition_delta_bytes
                    for candidate in rank_candidates
                ),
                permanent_residency=permanent.pop(),
                active_device_delta_bytes=max(
                    candidate.active_device_delta_bytes for candidate in rank_candidates
                ),
                present_device_delta_bytes=max(
                    candidate.present_device_delta_bytes
                    for candidate in rank_candidates
                ),
                concurrent_prefetch_device_delta_bytes=concurrent_prefetch_delta,
                inactive_device_delta_bytes=max(
                    candidate.inactive_device_delta_bytes
                    for candidate in rank_candidates
                ),
                target_residency_mode=target_modes.pop(),
                current_placement=current.pop(),
                target_device_weight_bytes=max(
                    candidate.target_device_weight_bytes
                    for candidate in rank_candidates
                ),
                target_pinned_host_bytes=max(
                    candidate.target_pinned_host_bytes for candidate in rank_candidates
                ),
                released_cache_bytes=min(
                    candidate.released_cache_bytes for candidate in rank_candidates
                ),
                overlappable_streamed_bytes=min(
                    candidate.overlappable_streamed_bytes
                    for candidate in rank_candidates
                ),
                overlappable_streamed_transfers=min(
                    candidate.overlappable_streamed_transfers
                    for candidate in rank_candidates
                ),
                total_managed_layer_calls=min(
                    candidate.total_managed_layer_calls for candidate in rank_candidates
                ),
                unclamped_h2d_bytes_per_request=(
                    min(
                        candidate.unclamped_h2d_bytes_per_request
                        for candidate in rank_candidates
                    )
                    if all(
                        candidate.unclamped_h2d_bytes_per_request is not None
                        for candidate in rank_candidates
                    )
                    else None
                ),
            )
        )
    return merged


def _layerwise_policy_preference_cost(candidate: ResidencyTarget) -> int:
    """Prefer the validated partial-DiT schedule only after latency ties.

    Same-placement H200 A/Bs on Flux and LTX2.3 showed about 3% lower E2E for
    strided residency without changing output. This soft cost follows the
    strategy-transition cost, so it cannot make layerwise beat a latency-
    equivalent current resident/component-offload strategy.
    """
    policies = candidate.target_layerwise_residency_policies
    if policies is None:
        return 0
    return int(any(policy != RESIDENCY_POLICY_STRIDED for policy in policies))


def candidate_phase_device_delta_bytes(
    candidate: ResidencyTarget,
    *,
    present_components: Collection[str],
    measured_components: Collection[str],
    used_components: Collection[str],
    prefetched_components: Collection[str],
    full_weight_transition_components: Collection[str],
    current_mode: str | None = None,
    full_device_weight_bytes: int = 0,
) -> int:
    """Device-memory delta of ``candidate`` in one measured execution phase."""
    name = candidate.component_name
    # ``present_components`` also includes request-end placement carried into
    # this phase. Only the measured set proves that the phase peak already
    # captured a complete materialization.
    transition_measured_full_weights = name in full_weight_transition_components and (
        name in measured_components or current_mode in (LAYERWISE_OFFLOAD, RESIDENT)
    )
    if transition_measured_full_weights:
        return 0
    if (
        name in full_weight_transition_components
        and candidate.target_mode() == LAYERWISE_OFFLOAD
    ):
        # Coarse offload can update CPU weights without putting the component
        # on the device. Layerwise offload must materialize every layer for the
        # same update, including non-resident ones.
        return full_device_weight_bytes
    if name in used_components:
        return candidate.active_device_delta_bytes
    if name in prefetched_components:
        return (
            candidate.concurrent_prefetch_delta()
            if used_components
            else candidate.active_device_delta_bytes
        )
    if name in present_components:
        return candidate.present_device_delta_bytes
    if candidate.permanent_residency:
        # This phase observed none of the component. A permanent target
        # introduces its complete footprint, less any page cache returned to a
        # shared host/device pool.
        return (
            max(
                candidate.target_device_weight_bytes,
                candidate.target_resident_weight_bytes,
                0,
            )
            - candidate.released_cache_bytes
        )
    return candidate.inactive_device_delta_bytes


def plan_auto_residency(*, reports: list[RankResidencyReport]) -> AutoResidencyPlan:
    """Turn gathered rank reports into one deterministic placement plan."""
    if not reports:
        return _skip_plan("no rank reports")
    recovering_from_oom = any(report.warmup_oom for report in reports)
    for report in reports:
        if report.skip_reason is not None:
            return _skip_plan(
                f"rank {report.rank}: {report.skip_reason}",
                recovering_from_oom=recovering_from_oom,
            )
        if report.estimated_peak_bytes is None:
            return _skip_plan(
                f"rank {report.rank}: no usable warmup measurement",
                recovering_from_oom=recovering_from_oom,
            )

    estimated_peak = max(report.estimated_peak_bytes for report in reports)
    budget = min(report.budget_bytes for report in reports)
    # The warmup request is executed collectively. Some non-output ranks may
    # not retain the effective request shape in their local Req, but one rank's
    # covering measurement proves that the replica executed the target shape.
    target_workload_measured = not recovering_from_oom and any(
        report.target_workload_measured for report in reports
    )
    reserves_by_rank = {
        report.rank: vram_reserve_bytes(
            report.budget_bytes,
            target_workload_measured=target_workload_measured,
        )
        for report in reports
    }
    reserve = max(reserves_by_rank.values())
    current_placement_reserve_shortfall = current_placement_reserve_deficit_bytes(
        reports
    )

    candidates = _consensus_candidates(reports)
    if not candidates:
        return _skip_plan(
            "no eligible residency alternatives",
            recovering_from_oom=recovering_from_oom,
            current_placement_reserve_shortfall_bytes=(
                current_placement_reserve_shortfall
            ),
        )

    candidate_component_names = {candidate.component_name for candidate in candidates}
    phase_constraints = {
        report.rank: _binding_phase_constraints(
            report,
            candidate_component_names,
            reserve_bytes=reserves_by_rank[report.rank],
        )
        for report in reports
    }
    current_placement_reserve_shortfall = max(
        [
            current_placement_reserve_shortfall,
            *(
                max(
                    (
                        phase_peak + reserves_by_rank[report.rank] - report.budget_bytes
                        for _, phase_peak, _, _, _, _, _ in phase_constraints[
                            report.rank
                        ]
                    ),
                    default=0,
                )
                for report in reports
            ),
        ]
    )
    current_placement_reserve_shortfall = max(0, current_placement_reserve_shortfall)
    resource_budgets: dict[str, int] = {}
    for report in reports:
        for resource_name, phase_peak, _, _, _, _, _ in phase_constraints[report.rank]:
            # The measured placement has already completed warmup. A negative
            # reserve headroom therefore means "do not grow this phase", not
            # that the current zero-delta placement is infeasible.
            available = (
                report.budget_bytes
                - phase_peak
                - reserves_by_rank[report.rank]
                - report.planning_headroom_correction_bytes
            )
            allocation_limit = _phase_allocation_limit(
                report, resource_name.removeprefix(f"gpu:rank{report.rank}:")
            )
            if allocation_limit is not None:
                available = min(
                    available,
                    allocation_limit
                    - phase_peak
                    - report.planning_headroom_correction_bytes,
                )
            # A successful measured placement remains a feasible zero-delta
            # baseline even when it consumed the reserve. An OOM placement is
            # different: preserving the negative shortfall forces the complete
            # target-state solve to release enough memory before retrying.
            enforce_rank_feasibility = (
                report.warmup_oom
                or report.require_feasible_placement
                or report.enforce_measured_budget
            )
            resource_budgets[resource_name] = (
                available if enforce_rank_feasibility else max(0, available)
            )
    has_device_transition_options = any(
        candidate.device_transition_delta_bytes != 0 for candidate in candidates
    )
    if has_device_transition_options:
        for report in reports:
            transition_limit = report.budget_bytes - reserves_by_rank[report.rank]
            if report.peak_allocation_limit_bytes is not None:
                transition_limit = min(
                    transition_limit, report.peak_allocation_limit_bytes
                )
            resource_budgets[f"gpu:rank{report.rank}:placement-transition"] = max(
                0, transition_limit - report.device_transition_allocated_bytes
            )
    has_host_resources = any(
        candidate.pinned_host_delta_bytes != 0
        or candidate.host_unpin_scratch_bytes != 0
        or candidate.host_pin_scratch_bytes != 0
        or candidate.host_materialize_scratch_bytes != 0
        for candidate in candidates
    )
    if has_host_resources:
        reports_by_node: dict[int, list[RankResidencyReport]] = {}
        for report in reports:
            reports_by_node.setdefault(report.node_rank, []).append(report)
        for node_rank, node_reports in reports_by_node.items():
            prefix = f"node{node_rank}"
            resource_budgets[f"hostpin:{prefix}"] = max(
                0,
                sum(report.host_pin_capacity_bytes for report in node_reports)
                - sum(report.pinned_host_bytes for report in node_reports),
            )
            transition_headroom = sum(
                report.host_transition_headroom_bytes for report in node_reports
            )
            resource_budgets[f"hostram:{prefix}:unpin"] = transition_headroom
            resource_budgets[f"hostram:{prefix}:pin"] = transition_headroom
            resource_budgets[f"hostram:{prefix}:materialize"] = transition_headroom

    candidate_by_key = {candidate.option_key(): candidate for candidate in candidates}
    report_candidates = [
        {candidate.option_key(): candidate for candidate in report.candidates}
        for report in reports
    ]
    current_report_candidates = [
        {
            candidate.component_name: candidate
            for candidate in report.candidates
            if candidate.current_placement
        }
        for report in reports
    ]
    full_device_weight_bytes_by_component = [
        {
            component_name: max(
                candidate.target_device_weight_bytes
                for candidate in report.candidates
                if candidate.component_name == component_name
            )
            for component_name in {
                candidate.component_name for candidate in report.candidates
            }
        }
        for report in reports
    ]
    # Request timing is produced by the output rank. Other SPMD ranks still
    # contribute their VRAM and HostPin constraints, but their empty metrics
    # must not discard the replica's measured latency utility and fall back to
    # the much more aggressive transfer-byte ordering.
    timed_reports = [
        report
        for report in reports
        if report.estimated_request_duration_ns > 0
        and report.candidate_latency_savings_ns
    ]
    use_latency_utility = bool(timed_reports)
    option_build_started = time.perf_counter()
    options = []
    for candidate in candidates:
        resource_deltas: dict[str, int] = {}
        for (
            report,
            rank_candidates,
            current_rank_candidates,
            rank_full_device_weight_bytes,
        ) in zip(
            reports,
            report_candidates,
            current_report_candidates,
            full_device_weight_bytes_by_component,
        ):
            rank_candidate = rank_candidates[candidate.option_key()]
            current_rank_candidate = current_rank_candidates.get(
                candidate.component_name
            )
            for (
                resource_name,
                _,
                present_components,
                measured_components,
                used_components,
                prefetched_components,
                full_weight_transition_components,
            ) in phase_constraints[report.rank]:
                resource_deltas[resource_name] = candidate_phase_device_delta_bytes(
                    rank_candidate,
                    present_components=present_components,
                    measured_components=measured_components,
                    used_components=used_components,
                    prefetched_components=prefetched_components,
                    full_weight_transition_components=full_weight_transition_components,
                    current_mode=(
                        current_rank_candidate.target_mode()
                        if current_rank_candidate is not None
                        else None
                    ),
                    full_device_weight_bytes=rank_full_device_weight_bytes[
                        candidate.component_name
                    ],
                )
            if has_device_transition_options:
                resource_deltas[f"gpu:rank{report.rank}:placement-transition"] = (
                    rank_candidate.device_transition_delta_bytes
                )
            if has_host_resources:
                prefix = f"node{report.node_rank}"
                host_resource = f"hostpin:{prefix}"
                resource_deltas[host_resource] = (
                    resource_deltas.get(host_resource, 0)
                    + rank_candidate.pinned_host_delta_bytes
                )
                unpin_resource = f"hostram:{prefix}:unpin"
                resource_deltas[unpin_resource] = (
                    resource_deltas.get(unpin_resource, 0)
                    + rank_candidate.host_unpin_scratch_bytes
                )
                pin_resource = f"hostram:{prefix}:pin"
                resource_deltas[pin_resource] = (
                    resource_deltas.get(pin_resource, 0)
                    + rank_candidate.host_pin_scratch_bytes
                )
                materialize_resource = f"hostram:{prefix}:materialize"
                resource_deltas[materialize_resource] = (
                    resource_deltas.get(materialize_resource, 0)
                    + rank_candidate.host_materialize_scratch_bytes
                )
            if (
                report.host_shares_device_pool
                and rank_candidate.pinned_host_delta_bytes
            ):
                # Shared pool: pinned host bytes draw from the same memory as
                # every device phase of this rank.
                rank_prefix = f"gpu:rank{report.rank}:"
                for resource_name in list(resource_deltas):
                    if resource_name.startswith(rank_prefix):
                        resource_deltas[resource_name] += (
                            rank_candidate.pinned_host_delta_bytes
                        )
        estimated_latency_savings = (
            min(
                report.candidate_latency_savings_ns.get(candidate.option_key(), 0)
                for report in timed_reports
            )
            if use_latency_utility
            else candidate.h2d_bytes_per_request
        )
        options.append(
            PlacementOption(
                group_key=candidate.component_name,
                option_key=candidate.option_key(),
                resource_delta_bytes=resource_deltas,
                estimated_latency_savings=estimated_latency_savings,
                preference_cost=(
                    (
                        0
                        if candidate.current_placement
                        or candidate.target_residency_mode == candidate.residency_mode
                        else 1
                    ),
                    _layerwise_policy_preference_cost(candidate),
                    candidate.target_device_weight_bytes
                    or max(0, candidate.target_resident_weight_bytes),
                    -estimated_latency_savings,
                    candidate.target_pinned_host_bytes
                    or max(0, candidate.pinned_host_delta_bytes),
                ),
            )
        )

    candidates_by_component: dict[str, list[ResidencyTarget]] = {}
    for candidate in candidates:
        candidates_by_component.setdefault(candidate.component_name, []).append(
            candidate
        )
    complete_state_frontier = all(
        any(candidate.current_placement for candidate in component_candidates)
        for component_candidates in candidates_by_component.values()
    )
    logger.debug(
        "Auto residency option vectors built in %.3fs: options=%d, resources=%d",
        time.perf_counter() - option_build_started,
        len(options),
        len(resource_budgets),
    )
    if any(report.host_shares_device_pool for report in reports):
        logger.info(
            "Auto residency options (shared pool): budgets_mib=%s",
            {name: round(value / 1024**2) for name, value in resource_budgets.items()},
        )
        for option in options:
            savings = option.estimated_latency_savings
            logger.info(
                "  %s: savings=%s deltas_mib=%s",
                option.option_key,
                (
                    f"{savings / 1e9:.1f}s"
                    if use_latency_utility
                    else f"{savings / 1024**3:.1f}GiB-h2d"
                ),
                {
                    name: round(value / 1024**2)
                    for name, value in option.resource_delta_bytes.items()
                    if value
                },
            )
    solve_started = time.perf_counter()
    try:
        placement = optimize_placement(
            options,
            resource_budget_bytes=resource_budgets,
            estimated_latency_tolerance=AUTO_PLACEMENT_LATENCY_TOLERANCE_NS,
            require_selection_from_every_group=complete_state_frontier,
        )
    except NoFeasiblePlacementError as error:
        diagnostic_options = [
            option
            for option in options
            if candidate_by_key[option.option_key].current_placement
            or (
                is_dit_component_name(
                    candidate_by_key[option.option_key].component_name
                )
                and candidate_by_key[option.option_key].target_layerwise_resident_layers
                == (0,)
            )
        ]
        logger.debug(
            "Auto residency infeasible budgets_mib=%s diagnostic_options=%s",
            {name: round(value / 1024**2) for name, value in resource_budgets.items()},
            {
                option.option_key: {
                    name: round(value / 1024**2)
                    for name, value in option.resource_delta_bytes.items()
                    if value
                }
                for option in diagnostic_options
            },
        )
        return _skip_plan(
            str(error),
            recovering_from_oom=recovering_from_oom,
            current_placement_reserve_shortfall_bytes=(
                current_placement_reserve_shortfall
            ),
        )
    logger.debug(
        "Auto residency joint solve completed in %.3fs",
        time.perf_counter() - solve_started,
    )
    changed_candidates = []
    for selection in placement.selections:
        candidate = candidate_by_key[selection.option_key]
        if not candidate.current_placement:
            changed_candidates.append(candidate)
    changes = rank_candidates_by_h2d_savings(changed_candidates)
    host_pin_targets = {}
    if has_host_resources:
        for report, rank_candidates in zip(reports, report_candidates):
            host_pin_targets[report.rank] = max(
                0,
                report.pinned_host_bytes
                + sum(
                    rank_candidates[selection.option_key].pinned_host_delta_bytes
                    for selection in placement.selections
                ),
            )

    return AutoResidencyPlan(
        estimated_peak_bytes=estimated_peak,
        reserve_bytes=reserve,
        budget_bytes=budget,
        resource_budget_bytes=resource_budgets,
        resource_delta_bytes=placement.resource_delta_bytes,
        host_pin_target_bytes_by_rank=host_pin_targets,
        changes=changes,
        recovering_from_oom=recovering_from_oom,
        current_placement_reserve_shortfall_bytes=(current_placement_reserve_shortfall),
    )
