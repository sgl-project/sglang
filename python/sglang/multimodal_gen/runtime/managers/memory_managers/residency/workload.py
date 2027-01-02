# SPDX-License-Identifier: Apache-2.0
"""Measure transfer bandwidth and extrapolate workload cost from warmup records."""

from __future__ import annotations

import math
import statistics
import time
from typing import TYPE_CHECKING, Iterable, Mapping, Sequence

import torch

from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.components import (
    is_dit_component_name,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.manager import (
    release_unused_pinned_memory,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.policy import (
    LAYERWISE_OFFLOAD,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.types import (
    ACTIVATION_EXTRAPOLATION_MARGIN,
    DEFAULT_H2D_BANDWIDTH,
    OVERLAPPED_LAYER_RESIDUAL_FRACTION,
    DefaultWorkload,
    H2DBandwidth,
    ResidencyTarget,
    WarmupMemoryRecord,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.server_args import ServerArgs

logger = init_logger(__name__)


def measure_h2d_bandwidth(
    device: torch.device | str | int | None = None,
    *,
    num_bytes: int = 256 * 1024**2,
    repeats: int = 3,
) -> H2DBandwidth:
    """Time pinned and pageable host-to-device copies on a CUDA ``device``.

    Each kind gets one untimed copy, then the median of ``repeats`` timed
    copies. Pageable rates move with host memory contention, so the result
    describes the host at the time of the call.
    """
    device = torch.device("cuda" if device is None else device)
    destination = torch.empty(num_bytes, dtype=torch.uint8, device=device)
    rates = []
    try:
        for pin_memory in (True, False):
            source = torch.ones(num_bytes, dtype=torch.uint8, pin_memory=pin_memory)
            destination.copy_(source, non_blocking=pin_memory)
            torch.cuda.synchronize(device)
            samples = []
            for _ in range(repeats):
                start = time.perf_counter()
                destination.copy_(source, non_blocking=pin_memory)
                torch.cuda.synchronize(device)
                samples.append(num_bytes / (time.perf_counter() - start))
            rates.append(statistics.median(samples))
    finally:
        source = None  # drop the pinned buffer before emptying the host cache
        release_unused_pinned_memory()
    return H2DBandwidth(
        pinned_bytes_per_second=rates[0], pageable_bytes_per_second=rates[1]
    )


def resolve_default_workload(server_args: ServerArgs) -> DefaultWorkload:
    """Resolve the default request shape the planner is optimized for."""
    from sglang.multimodal_gen.runtime.warmup.request_builder import (
        get_model_sampling_defaults,
        resolve_default_workload_shape,
    )

    defaults = get_model_sampling_defaults(server_args)
    width, height, num_frames = resolve_default_workload_shape(server_args, defaults)
    return DefaultWorkload(
        width=width,
        height=height,
        num_frames=num_frames,
        num_inference_steps=defaults.num_inference_steps or 1,
    )


def resolve_measured_default_workload(
    workload: DefaultWorkload, records: Iterable[WarmupMemoryRecord]
) -> DefaultWorkload:
    """Fill an implicit default resolution from the executed warmup.

    Image-edit pipelines can derive their output size from the input image, so
    the sampling defaults legitimately omit width and height. The warmup record
    is captured after input validation and therefore contains the effective
    serving shape. Keep the model-default frame count because video warmup may
    intentionally cap frames before measurement.
    """
    if workload.workload_units() is not None:
        return workload
    measured = [
        record
        for record in records
        if record.succeeded and record.width > 0 and record.height > 0
    ]
    if not measured:
        return workload
    representative = max(measured, key=lambda record: record.width * record.height)
    return DefaultWorkload(
        width=representative.width,
        height=representative.height,
        num_frames=workload.num_frames,
        num_inference_steps=workload.num_inference_steps,
    )


def estimate_layerwise_layer_uses(
    *,
    records: Iterable[WarmupMemoryRecord],
    target_units: int | None,
    target_num_inference_steps: int,
) -> dict[str, dict[str, tuple[int, ...]]]:
    """Estimate per-request layer calls from the calibration forwards.

    Calibration runs only a few denoise steps. When the largest measured shape
    ran at two or more step counts, each layer's calls are fitted as
    c(N) = a + b*N and read at the target N. Layers without two such points
    scale each stage by its measured and target iteration counts, or by the
    repeated DiT-layer heuristic for records without stage counts.
    """
    all_successful = [record for record in records if record.succeeded]
    successful = all_successful
    if target_units is not None:
        covering = [
            record
            for record in all_successful
            if record.workload_units() >= target_units
        ]
        if covering:
            successful = covering
    target_steps = max(1, target_num_inference_steps)
    largest_series = _same_shape_as_largest(successful)
    fitted = _fit_layerwise_layer_uses(largest_series, target_steps)
    _fill_shape_invariant_layer_use_fits(
        fitted=fitted,
        largest_series=largest_series,
        all_successful=all_successful,
        target_num_inference_steps=target_steps,
    )
    observed_growing_components = two_point_growing_components(all_successful)

    estimated: dict[str, dict[str, list[int]]] = {}
    for record in successful:
        source_steps = max(1, record.num_inference_steps)
        component_stages = _component_stages(record)
        repeated_stages = _repeated_stages(record, component_stages)
        for component_name, groups in record.layerwise_layer_uses.items():
            component = estimated.setdefault(component_name, {})
            for layer_name, counts in groups.items():
                target = component.setdefault(layer_name, [0] * len(counts))
                if len(target) != len(counts):
                    continue
                stage_counts = [
                    (
                        stage_name,
                        stage_components[component_name][layer_name],
                    )
                    for stage_name, stage_components in (
                        record.layerwise_layer_uses_by_stage.items()
                    )
                    if component_name in stage_components
                    and layer_name in stage_components[component_name]
                    and len(stage_components[component_name][layer_name]) == len(counts)
                ]
                for layer_index, count in enumerate(counts):
                    if stage_counts:
                        measured_by_stage = sum(
                            per_layer_counts[layer_index]
                            for _, per_layer_counts in stage_counts
                        )
                        scaled = max(0, count - measured_by_stage)
                        for stage_name, per_layer_counts in stage_counts:
                            measured_iterations, target_iterations = _stage_iterations(
                                record,
                                stage_name,
                                repeated_stages=repeated_stages,
                                target_num_inference_steps=(target_num_inference_steps),
                            )
                            stage_count = per_layer_counts[layer_index]
                            # One call in a repeated stage that itself ran once
                            # is per-iteration, not one-shot (e.g. a 2-step
                            # probe of a pipeline running steps-1 iterations).
                            per_iteration = stage_count > 1 or (
                                stage_count == 1
                                and measured_iterations <= 1
                                and stage_name in repeated_stages
                            )
                            if not per_iteration:
                                scaled += stage_count
                            else:
                                scaled += (
                                    stage_count * target_iterations
                                    + measured_iterations
                                    - 1
                                ) // measured_iterations
                    else:
                        scaled = count
                        component_is_repeated = (
                            is_dit_component_name(component_name)
                            or component_name in observed_growing_components
                            or any(
                                stage_name in repeated_stages
                                for stage_name in component_stages.get(
                                    component_name, ()
                                )
                            )
                        )
                        measured_iterations, target_iterations = (
                            source_steps,
                            target_num_inference_steps,
                        )
                        for stage_name in component_stages.get(component_name, ()):
                            if stage_name in record.stage_iterations:
                                measured_iterations, target_iterations = (
                                    _stage_iterations(
                                        record,
                                        stage_name,
                                        repeated_stages=repeated_stages,
                                        target_num_inference_steps=(
                                            target_num_inference_steps
                                        ),
                                    )
                                )
                                break
                        if (
                            component_is_repeated
                            and (count > 1 or (count == 1 and measured_iterations <= 1))
                            and target_iterations > measured_iterations
                        ):
                            scaled = (
                                count * target_iterations + measured_iterations - 1
                            ) // measured_iterations
                    target[layer_index] = max(target[layer_index], scaled)
    scaled_layers = sorted(
        f"{component_name}.{layer_name}"
        for component_name, groups in estimated.items()
        for layer_name in groups
        if layer_name not in fitted.get(component_name, {})
    )
    if scaled_layers:
        logger.debug(
            "Layer calls of %s lack two step counts at the largest shape; "
            "scaling them by iteration ratios instead of a fit",
            ", ".join(scaled_layers),
        )
    estimates = {
        component_name: {
            layer_name: tuple(counts) for layer_name, counts in groups.items()
        }
        for component_name, groups in estimated.items()
    }
    for component_name, groups in fitted.items():
        estimates.setdefault(component_name, {}).update(groups)
    return estimates


def _same_shape_as_largest(
    records: Sequence[WarmupMemoryRecord],
) -> list[WarmupMemoryRecord]:
    if not records:
        return []
    largest = max(records, key=WarmupMemoryRecord.workload_units)
    shape = (largest.width, largest.height, largest.num_frames)
    return [
        record
        for record in records
        if (record.width, record.height, record.num_frames) == shape
    ]


def _affine_at(points: Mapping[int, float], target: int) -> float:
    """Least-squares a + b*N through points keyed by step count, read at target."""
    slope, intercept = statistics.linear_regression(list(points), list(points.values()))
    return intercept + slope * target


def _records_by_shape_desc(
    records: Sequence[WarmupMemoryRecord],
) -> list[tuple[tuple[int, int, int], list[WarmupMemoryRecord]]]:
    grouped: dict[tuple[int, int, int], list[WarmupMemoryRecord]] = {}
    for record in records:
        shape = (record.width, record.height, record.num_frames)
        grouped.setdefault(shape, []).append(record)
    return sorted(
        grouped.items(),
        key=lambda item: item[1][0].workload_units(),
        reverse=True,
    )


def _layer_use_points(
    series: Sequence[WarmupMemoryRecord],
) -> dict[tuple[str, str], dict[int, tuple[int, ...]]]:
    points: dict[tuple[str, str], dict[int, tuple[int, ...]]] = {}
    for record in series:
        for component_name, groups in record.layerwise_layer_uses.items():
            for layer_name, counts in groups.items():
                by_steps = points.setdefault((component_name, layer_name), {})
                previous = by_steps.get(record.num_inference_steps, counts)
                if len(previous) == len(counts):
                    by_steps[record.num_inference_steps] = tuple(
                        map(max, previous, counts)
                    )
    return points


def _fit_layer_counts(
    by_steps: Mapping[int, tuple[int, ...]],
    target_num_inference_steps: int,
) -> tuple[int, ...] | None:
    lengths = {len(counts) for counts in by_steps.values()}
    if len(by_steps) < 2 or len(lengths) != 1:
        return None
    return tuple(
        max(
            0,
            math.ceil(
                _affine_at(
                    {steps: counts[index] for steps, counts in by_steps.items()},
                    target_num_inference_steps,
                )
                - 1e-6
            ),
        )
        for index in range(lengths.pop())
    )


def _fit_layerwise_layer_uses(
    series: Sequence[WarmupMemoryRecord], target_num_inference_steps: int
) -> dict[str, dict[str, tuple[int, ...]]]:
    """Fit each layer's calls over the step counts measured at one shape.

    Fitting a layer's total equals summing per-stage fits: every stage's calls
    are part of the total at the same step counts. Records repeated at one
    step count keep the larger count.
    """
    fitted: dict[str, dict[str, tuple[int, ...]]] = {}
    for (component_name, layer_name), by_steps in _layer_use_points(series).items():
        counts = _fit_layer_counts(by_steps, target_num_inference_steps)
        if counts is not None:
            fitted.setdefault(component_name, {})[layer_name] = counts
    return fitted


def _two_point_shape_groups(
    records: Sequence[WarmupMemoryRecord],
) -> list[tuple[tuple[int, int, int], list[WarmupMemoryRecord]]]:
    return [
        (shape, shape_records)
        for shape, shape_records in _records_by_shape_desc(records)
        if len({record.num_inference_steps for record in shape_records}) >= 2
    ]


def _fill_shape_invariant_layer_use_fits(
    *,
    fitted: dict[str, dict[str, tuple[int, ...]]],
    largest_series: Sequence[WarmupMemoryRecord],
    all_successful: Sequence[WarmupMemoryRecord],
    target_num_inference_steps: int,
) -> None:
    """Reuse a smaller shape's two-point fit when counts match at shared steps.

    Video startup runs a bounded warmup at two step counts (N_a, N_b) and one
    full-shape probe at N_a. When a layer's call count is identical at both
    shapes for N_a, the bounded two-point fit c(N) = a + b*N applies directly
    without running a second expensive full-shape probe. Layers whose counts
    diverge by shape (for example frame-chunked causal models) stay unfitted
    so the single-N ratio path preserves the full-shape count.
    """
    if not largest_series:
        return
    largest_shape = (
        largest_series[0].width,
        largest_series[0].height,
        largest_series[0].num_frames,
    )
    largest_points = _layer_use_points(largest_series)
    if not largest_points:
        return
    for shape, shape_records in _two_point_shape_groups(all_successful):
        if shape == largest_shape:
            continue
        for (component_name, layer_name), by_steps in _layer_use_points(
            shape_records
        ).items():
            if layer_name in fitted.get(component_name, {}):
                continue
            ref_by_steps = largest_points.get((component_name, layer_name))
            if not ref_by_steps:
                continue
            shared_steps = ref_by_steps.keys() & by_steps.keys()
            if not shared_steps or any(
                ref_by_steps[steps] != by_steps[steps] for steps in shared_steps
            ):
                continue
            counts = _fit_layer_counts(by_steps, target_num_inference_steps)
            if counts is not None:
                fitted.setdefault(component_name, {})[layer_name] = counts


def two_point_growing_components(
    records: Sequence[WarmupMemoryRecord],
) -> set[str]:
    """Components whose layer calls strictly grow with steps at some shape."""
    growing: set[str] = set()
    for _, shape_records in _two_point_shape_groups(records):
        calls_by_component: dict[str, dict[int, int]] = {}
        for record in shape_records:
            steps = record.num_inference_steps
            for component_name, groups in record.layerwise_layer_uses.items():
                total = sum(count for counts in groups.values() for count in counts)
                by_steps = calls_by_component.setdefault(component_name, {})
                by_steps[steps] = max(total, by_steps.get(steps, 0))
        for component_name, by_steps in calls_by_component.items():
            if len(by_steps) >= 2 and by_steps[max(by_steps)] > by_steps[min(by_steps)]:
                growing.add(component_name)
    return growing


def _stage_total_calls(
    record: WarmupMemoryRecord,
    stage_name: str,
    stage_components: set[str],
) -> int | None:
    by_stage = record.layerwise_layer_uses_by_stage.get(stage_name)
    if by_stage:
        return sum(
            count
            for groups in by_stage.values()
            for counts in groups.values()
            for count in counts
        )
    if not stage_components:
        return None
    observed = [
        record.layerwise_layer_uses[component_name]
        for component_name in stage_components
        if component_name in record.layerwise_layer_uses
    ]
    if not observed:
        return None
    return sum(
        count for groups in observed for counts in groups.values() for count in counts
    )


def _two_point_stage_step_behavior(
    representative: WarmupMemoryRecord,
    all_successful: Sequence[WarmupMemoryRecord],
    component_stages: Mapping[str, set[str]],
) -> tuple[set[str], set[str]]:
    """Infer repeated vs constant-call stages from another shape's two N points."""
    components_by_stage: dict[str, set[str]] = {}
    for component_name, stage_names in component_stages.items():
        for stage_name in stage_names:
            components_by_stage.setdefault(stage_name, set()).add(component_name)

    growing_stages: set[str] = set()
    constant_stages: set[str] = set()
    for _, shape_records in _two_point_shape_groups(all_successful):
        for stage_name in representative.stage_duration_ms:
            if stage_name in growing_stages or stage_name in constant_stages:
                continue
            stage_components = components_by_stage.get(stage_name, set())
            calls_by_steps: dict[int, int] = {}
            for record in shape_records:
                total = _stage_total_calls(record, stage_name, stage_components)
                if total is None:
                    continue
                steps = record.num_inference_steps
                calls_by_steps[steps] = max(total, calls_by_steps.get(steps, 0))
            if len(calls_by_steps) < 2:
                continue
            lo, hi = min(calls_by_steps), max(calls_by_steps)
            if calls_by_steps[hi] > calls_by_steps[lo]:
                growing_stages.add(stage_name)
            elif (
                calls_by_steps[hi] == calls_by_steps[lo] > 0
                and stage_name not in representative.stage_iterations
            ):
                rep_calls = _stage_total_calls(
                    representative, stage_name, stage_components
                )
                shared = calls_by_steps.get(representative.num_inference_steps)
                if rep_calls is not None and shared is not None and rep_calls == shared:
                    constant_stages.add(stage_name)
    return growing_stages, constant_stages


def _component_stages(
    record: WarmupMemoryRecord,
    *,
    timed_stage_names: set[str] | None = None,
) -> dict[str, set[str]]:
    component_stages: dict[str, set[str]] = {}
    phase_components = record.phase_used_components or record.phase_active_components
    for phase_name, components in phase_components.items():
        fields = phase_name.split(":", 2)
        if (
            len(fields) < 3
            or not fields[0].isdigit()
            or not fields[2].startswith("use:")
        ):
            continue
        stage_name = fields[1]
        if timed_stage_names is not None and stage_name not in timed_stage_names:
            continue
        for component_name in components:
            component_stages.setdefault(component_name, set()).add(stage_name)
    return component_stages


def _repeated_stages(
    record: WarmupMemoryRecord,
    component_stages: Mapping[str, set[str]],
) -> set[str]:
    stages = {
        stage_name
        for component_name, stage_names in component_stages.items()
        if is_dit_component_name(component_name)
        for stage_name in stage_names
    }
    stages.update(record.stage_iterations)
    stages.update(
        stage_name
        for stage_name in set(record.stage_duration_ms).union(
            *(stage_names for stage_names in component_stages.values())
        )
        if stage_name.endswith("DenoisingStage")
        and not stage_name.endswith("BeforeDenoisingStage")
    )
    return stages


def _stage_iterations(
    record: WarmupMemoryRecord,
    stage_name: str,
    *,
    repeated_stages: set[str],
    target_num_inference_steps: int,
) -> tuple[int, int]:
    explicit = record.stage_iterations.get(stage_name)
    if explicit is not None:
        return max(1, explicit[0]), max(1, explicit[1])
    measured = max(1, record.num_inference_steps)
    target = (
        max(1, target_num_inference_steps)
        if stage_name in repeated_stages
        else measured
    )
    return measured, target


def estimate_default_workload_timing(
    *,
    records: Iterable[WarmupMemoryRecord],
    target_units: int | None,
    target_num_inference_steps: int,
) -> tuple[int, dict[str, int], dict[str, tuple[str, ...]]]:
    """Estimate full-request and stage durations from the warmup workload.

    The full-shape probe intentionally executes only a few steps, so using its
    raw total would make every one-shot encoder transfer look important
    relative to a long video request. When the largest measured shape was
    timed at two or more step counts, every stage and the untimed remainder
    are fitted as T(N) = a + b*N. Otherwise repeated stages scale by their own
    measured/default iteration counts.
    """
    all_successful = [record for record in records if record.succeeded]
    successful = all_successful
    if not successful:
        return 0, {}, {}
    if target_units is not None:
        at_target = [
            record
            for record in all_successful
            if record.workload_units() >= target_units
        ]
        if at_target:
            successful = at_target
    series = [
        record
        for record in _same_shape_as_largest(successful)
        if record.total_duration_ms > 0 and record.stage_duration_ms
    ]
    if len({record.num_inference_steps for record in series}) > 1:
        return _fit_workload_timing(series, max(1, target_num_inference_steps))
    logger.debug(
        "Warmup timing lacks two step counts at the largest shape; scaling "
        "stages by iteration ratios instead of a fit"
    )
    representative = max(
        successful,
        key=lambda record: (
            record.workload_units(),
            record.total_duration_ms,
        ),
    )
    if representative.total_duration_ms <= 0 or not representative.stage_duration_ms:
        return 0, {}, {}

    component_stages = _component_stages(
        representative,
        timed_stage_names=set(representative.stage_duration_ms),
    )
    growing_stages, constant_stages = _two_point_stage_step_behavior(
        representative, all_successful, component_stages
    )
    repeated_stages = (
        _repeated_stages(representative, component_stages) | growing_stages
    ) - constant_stages

    stage_duration_ns: dict[str, int] = {}
    for stage_name, duration_ms in representative.stage_duration_ms.items():
        measured_iterations, target_iterations = _stage_iterations(
            representative,
            stage_name,
            repeated_stages=repeated_stages,
            target_num_inference_steps=target_num_inference_steps,
        )
        step_durations = representative.step_duration_ms_by_stage.get(stage_name, ())
        if not step_durations and len(repeated_stages) == 1:
            step_durations = representative.step_duration_ms
        if stage_name in repeated_stages and step_durations:
            steady_steps = (
                step_durations[1:] if len(step_durations) > 1 else step_durations
            )
            non_step_ms = max(0.0, duration_ms - sum(step_durations))
            target_duration_ms = non_step_ms + (
                statistics.median(steady_steps) * target_iterations
            )
        else:
            target_duration_ms = duration_ms * target_iterations / measured_iterations
        stage_duration_ns[stage_name] = max(0, int(target_duration_ms * 1_000_000))

    measured_stage_ms = sum(representative.stage_duration_ms.values())
    untracked_ms = max(0.0, representative.total_duration_ms - measured_stage_ms)
    request_duration_ns = sum(stage_duration_ns.values()) + int(
        untracked_ms * 1_000_000
    )

    return (
        request_duration_ns,
        stage_duration_ns,
        {
            component_name: tuple(sorted(stage_names))
            for component_name, stage_names in component_stages.items()
        },
    )


def _fit_workload_timing(
    series: Sequence[WarmupMemoryRecord], target_num_inference_steps: int
) -> tuple[int, dict[str, int], dict[str, tuple[str, ...]]]:
    """Fit stage and untimed request time over step counts at one shape.

    Records repeated at one step count keep the fastest, so a warm repeat
    replaces a cold first request.
    """
    stage_points: dict[str, dict[int, float]] = {}
    untracked_points: dict[int, float] = {}
    component_stages: dict[str, set[str]] = {}
    for record in series:
        steps = record.num_inference_steps
        for stage_name, duration_ms in record.stage_duration_ms.items():
            by_steps = stage_points.setdefault(stage_name, {})
            by_steps[steps] = min(duration_ms, by_steps.get(steps, duration_ms))
        untracked_ms = max(
            0.0, record.total_duration_ms - sum(record.stage_duration_ms.values())
        )
        untracked_points[steps] = min(
            untracked_ms, untracked_points.get(steps, untracked_ms)
        )
        for component_name, stage_names in _component_stages(
            record, timed_stage_names=set(record.stage_duration_ms)
        ).items():
            component_stages.setdefault(component_name, set()).update(stage_names)

    single_point = sorted(
        stage_name for stage_name, by_steps in stage_points.items() if len(by_steps) < 2
    )
    if single_point:
        logger.debug(
            "Stages %s were timed at one step count; keeping their measured duration",
            ", ".join(single_point),
        )
    stage_duration_ns = {
        stage_name: max(
            0,
            int(
                (
                    _affine_at(by_steps, target_num_inference_steps)
                    if len(by_steps) > 1
                    else min(by_steps.values())
                )
                * 1_000_000
            ),
        )
        for stage_name, by_steps in stage_points.items()
    }
    untracked_ns = max(
        0, int(_affine_at(untracked_points, target_num_inference_steps) * 1_000_000)
    )
    return (
        sum(stage_duration_ns.values()) + untracked_ns,
        stage_duration_ns,
        {
            component_name: tuple(sorted(stage_names))
            for component_name, stage_names in component_stages.items()
        },
    )


def _component_layer_compute_ns(
    *,
    candidates_by_component: Mapping[str, Sequence[ResidencyTarget]],
    stage_duration_ns: Mapping[str, int],
    component_stages: Mapping[str, tuple[str, ...]],
    h2d_bandwidth: H2DBandwidth,
) -> dict[str, int]:
    """Per-layer compute duration (ns) for components with measured stages.

    Splits shared stages (such as dual-expert DiTs in DenoisingStage) by
    managed layer calls so neither component claims the other's compute.
    For components measured in layerwise-offload, requires observed per-layer
    time to strictly exceed pinned layer H2D time before treating it as compute.
    """
    if not stage_duration_ns or not component_stages:
        return {}
    calls_by_component = {
        component_name: calls
        for component_name, component_candidates in candidates_by_component.items()
        if (
            calls := max(
                (c.total_managed_layer_calls for c in component_candidates),
                default=0,
            )
        )
        > 0
    }
    if not calls_by_component:
        return {}

    stage_total_calls: dict[str, int] = {}
    for component_name, calls in calls_by_component.items():
        for stage_name in component_stages.get(component_name, ()):
            if stage_duration_ns.get(stage_name, 0) > 0:
                stage_total_calls[stage_name] = (
                    stage_total_calls.get(stage_name, 0) + calls
                )

    result: dict[str, int] = {}
    for component_name, calls in calls_by_component.items():
        stage_share_ns = 0
        for stage_name in component_stages.get(component_name, ()):
            duration_ns = stage_duration_ns.get(stage_name, 0)
            total_calls = stage_total_calls.get(stage_name, 0)
            if duration_ns > 0 and total_calls > 0:
                stage_share_ns += (duration_ns * calls) // total_calls
        per_layer_ns = stage_share_ns // calls
        if per_layer_ns <= 0:
            continue
        component_candidates = candidates_by_component[component_name]
        current = next(
            (c for c in component_candidates if c.current_placement),
            None,
        )
        if current is not None and current.target_mode() == LAYERWISE_OFFLOAD:
            avg_layer_bytes = (
                current.overlappable_streamed_bytes
                // current.overlappable_streamed_transfers
                if current.overlappable_streamed_transfers > 0
                else max(
                    (
                        c.overlappable_streamed_bytes
                        // c.overlappable_streamed_transfers
                        for c in component_candidates
                        if c.overlappable_streamed_transfers > 0
                    ),
                    default=0,
                )
            )
            if avg_layer_bytes > 0 and per_layer_ns <= h2d_bandwidth.transfer_ns(
                avg_layer_bytes
            ):
                continue
        result[component_name] = per_layer_ns
    return result


def _effective_h2d_bytes(
    candidate: ResidencyTarget,
    *,
    layer_compute_ns: int,
    h2d_bandwidth: H2DBandwidth,
    maximum_raw_h2d_bytes: int,
) -> int:
    """Avoided transfer bytes after crediting compute-overlapped pinned streams."""
    if layer_compute_ns <= 0 or candidate.target_mode() != LAYERWISE_OFFLOAD:
        return candidate.h2d_bytes_per_request
    has_overlap = (
        candidate.overlappable_streamed_bytes > 0
        and candidate.overlappable_streamed_transfers > 0
    )
    if not has_overlap and candidate.unclamped_h2d_bytes_per_request is None:
        return candidate.h2d_bytes_per_request
    overlap_credit_bytes = 0
    if has_overlap:
        compute_hidden_bytes = (
            layer_compute_ns / 1_000_000_000 * h2d_bandwidth.pinned_bytes_per_second
        )
        avg_layer_bytes = (
            candidate.overlappable_streamed_bytes
            / candidate.overlappable_streamed_transfers
        )
        hideable_per_transfer = min(
            compute_hidden_bytes,
            (1.0 - OVERLAPPED_LAYER_RESIDUAL_FRACTION) * avg_layer_bytes,
        )
        overlap_credit_bytes = round(
            candidate.overlappable_streamed_transfers * hideable_per_transfer
        )
    base_bytes = (
        candidate.unclamped_h2d_bytes_per_request
        if candidate.unclamped_h2d_bytes_per_request is not None
        else candidate.h2d_bytes_per_request
    )
    effective = base_bytes + overlap_credit_bytes
    # Keep RESIDENT strictly ahead of every layerwise placement.
    if maximum_raw_h2d_bytes > 0:
        return min(maximum_raw_h2d_bytes - 1, effective)
    return effective


def estimate_candidate_latency_savings_ns(
    *,
    candidates: Iterable[ResidencyTarget],
    request_duration_ns: int,
    stage_duration_ns: Mapping[str, int] | None = None,
    component_stages: Mapping[str, tuple[str, ...]] | None = None,
    repeated_components: Iterable[str] = (),
    h2d_bandwidth: H2DBandwidth = DEFAULT_H2D_BANDWIDTH,
) -> dict[str, int]:
    """Estimate each complete placement relative to the measured one.

    Transfer work remains the ordering signal within a component frontier,
    crediting pinned layerwise transfers hidden behind measured per-layer
    compute while charging full blocking transfer time to whole-component
    offload. Removable latency is capped by the measured component stage for
    one-shot components and by request wall time for repeatedly streamed
    components. Added transfer time is not capped: an unmeasured mechanism may
    be slower than the whole request. Callers without a measured current option
    retain the historical absolute frontier estimate.
    """
    candidates = list(candidates)
    stage_duration_ns = stage_duration_ns or {}
    component_stages = component_stages or {}
    repeated_component_names = set(repeated_components)
    candidates_by_component: dict[str, list[ResidencyTarget]] = {}
    maximum_raw_h2d_bytes: dict[str, int] = {}
    for candidate in candidates:
        candidates_by_component.setdefault(candidate.component_name, []).append(
            candidate
        )
        maximum_raw_h2d_bytes[candidate.component_name] = max(
            maximum_raw_h2d_bytes.get(candidate.component_name, 0),
            candidate.h2d_bytes_per_request,
        )

    layer_compute_ns_by_component = _component_layer_compute_ns(
        candidates_by_component=candidates_by_component,
        stage_duration_ns=stage_duration_ns,
        component_stages=component_stages,
        h2d_bandwidth=h2d_bandwidth,
    )
    effective_h2d_by_key: dict[str, int] = {}
    maximum_h2d_bytes: dict[str, int] = {}
    for component_name, component_candidates in candidates_by_component.items():
        layer_compute_ns = layer_compute_ns_by_component.get(component_name, 0)
        raw_max = maximum_raw_h2d_bytes[component_name]
        comp_max = 0
        for candidate in component_candidates:
            eff = _effective_h2d_bytes(
                candidate,
                layer_compute_ns=layer_compute_ns,
                h2d_bandwidth=h2d_bandwidth,
                maximum_raw_h2d_bytes=raw_max,
            )
            effective_h2d_by_key[candidate.option_key()] = eff
            comp_max = max(comp_max, eff)
        maximum_h2d_bytes[component_name] = comp_max

    estimates: dict[str, int] = {}
    for component_name, component_candidates in candidates_by_component.items():
        current = next(
            (
                candidate
                for candidate in component_candidates
                if candidate.current_placement
            ),
            None,
        )
        if current is None:
            continue

        component_stage_duration_ns = sum(
            stage_duration_ns.get(stage_name, 0)
            for stage_name in component_stages.get(component_name, ())
        )
        repeatedly_streamed = (
            is_dit_component_name(component_name)
            or component_name in repeated_component_names
        )
        latency_upper_bound_ns = (
            request_duration_ns
            if repeatedly_streamed
            else component_stage_duration_ns or request_duration_ns
        )
        component_maximum_bytes = maximum_h2d_bytes[component_name]
        current_h2d = effective_h2d_by_key[current.option_key()]
        maximum_gain_bytes = max(0, component_maximum_bytes - current_h2d)
        maximum_gain_ns = h2d_bandwidth.transfer_ns(maximum_gain_bytes)
        scale_saturated_gain = (
            latency_upper_bound_ns > 0
            and maximum_gain_bytes > 0
            and maximum_gain_ns > latency_upper_bound_ns
        )
        for candidate in component_candidates:
            delta_bytes = effective_h2d_by_key[candidate.option_key()] - current_h2d
            if delta_bytes > 0 and scale_saturated_gain:
                # Preserve strict ordering across the frontier when best-case
                # transfer savings exceed the wall-time cap; plain min() tied
                # partial layerwise and resident at the cap.
                relative_savings_ns = max(
                    1, (latency_upper_bound_ns * delta_bytes) // maximum_gain_bytes
                )
            else:
                relative_savings_ns = h2d_bandwidth.transfer_ns(delta_bytes)
                # A measured stage bounds how much latency a placement can remove,
                # but not how much an unmeasured mechanism can add. Clipping both
                # directions made a repeatedly streamed component appear merely neutral
                # once its transfer time exceeded the whole request; another small
                # component gain could then select a several-times-slower layout.
                if relative_savings_ns > 0 and latency_upper_bound_ns > 0:
                    relative_savings_ns = min(
                        relative_savings_ns, latency_upper_bound_ns
                    )
            estimates[candidate.option_key()] = relative_savings_ns

    for candidate in candidates:
        if candidate.option_key() in estimates:
            continue
        candidate_h2d = effective_h2d_by_key[candidate.option_key()]
        component_maximum_bytes = maximum_h2d_bytes[candidate.component_name]
        if component_maximum_bytes <= 0:
            estimates[candidate.option_key()] = h2d_bandwidth.transfer_ns(candidate_h2d)
            continue

        transfer_upper_bound_ns = h2d_bandwidth.transfer_ns(component_maximum_bytes)
        component_stage_duration_ns = sum(
            stage_duration_ns.get(stage_name, 0)
            for stage_name in component_stages.get(candidate.component_name, ())
        )
        # Stage profiling is intentionally asynchronous by default. That is a
        # useful low-overhead measurement for one-shot encoder/decoder work,
        # but it records mostly CPU launch time for a repeatedly streamed
        # component and can understate layerwise H2D stalls by orders of
        # magnitude. The transfer model is already an upper bound, so constrain
        # repeated-component savings by the synchronized request wall time.
        repeatedly_streamed = (
            is_dit_component_name(candidate.component_name)
            or candidate.component_name in repeated_component_names
        )
        latency_upper_bound_ns = (
            request_duration_ns
            if repeatedly_streamed
            else component_stage_duration_ns or request_duration_ns
        )
        if latency_upper_bound_ns > 0:
            transfer_upper_bound_ns = min(
                transfer_upper_bound_ns, latency_upper_bound_ns
            )
        if repeatedly_streamed:
            # Model the remaining layer traffic, not a linearly scaled share
            # of the worst placement. When an all-pageable frontier exceeds
            # the request wall time, linear scaling compresses every marginal
            # resident/pinned-layer gain and can discard hundreds of
            # milliseconds of useful HostPin placement.
            remaining_transfer_bytes = max(0, component_maximum_bytes - candidate_h2d)
            remaining_transfer_ns = h2d_bandwidth.transfer_ns(remaining_transfer_bytes)
            estimates[candidate.option_key()] = max(
                0,
                transfer_upper_bound_ns
                - min(remaining_transfer_ns, transfer_upper_bound_ns),
            )
        else:
            estimates[candidate.option_key()] = int(
                transfer_upper_bound_ns * candidate_h2d / component_maximum_bytes
            )
    return estimates


def estimate_default_workload_peak_bytes(
    *,
    records: Iterable[WarmupMemoryRecord],
    target_units: int | None,
    constant_weight_bytes: int = 0,
) -> int | None:
    """Extrapolate live warmup memory to the default workload.

    Real measurements use allocated bytes. Cached allocator blocks are
    reclaimable and are covered by the explicit VRAM reserve; treating them as
    live memory would charge the same storage again when adding resident
    weights.

    Preference order:
    1. A measurement at or above the target workload bounds the peak directly.
    2. Two distinct measured workload sizes fit ``peak = constant + slope *
       units``; only the fitted linear part is extrapolated (and padded).
       Under offload the pre-forward baseline is nearly empty, so a
       single-point split cannot separate constant costs (streamed weights,
       attention workspace, tiled VAE decode) from workload-linear
       activations -- measured on Wan2.1-14B, single-point scaling
       overestimated a ~30 GiB peak as ~183 GiB.
    3. One usable size: scale everything above the pre-forward allocated
       baseline (conservative; may block adjustment but never over-allocates).

    Returns None when the estimate cannot be trusted: no successful records,
    the target workload is unknown (an unknown target would silently equate the
    area/frame-capped warmup peak with the real serving peak), or a probe at or
    below the target ran out of memory. That last case is not missing data but
    a measurement: the card could not hold the target as it is already
    configured, so making more weights resident can only make it worse. A probe
    that failed strictly above the target says nothing about the target and is
    dropped instead.
    """
    records = list(records)
    if target_units is None:
        return None
    failed_units = [
        record.workload_units() for record in records if not record.succeeded
    ]
    if any(units <= target_units for units in failed_units):
        return None
    records = [record for record in records if record.succeeded]
    if not records:
        return None

    peak_by_units: dict[int, tuple[int, int]] = {}
    for record in records:
        units = record.workload_units()
        candidate = (record.peak_allocated_bytes, record.baseline_allocated_bytes)
        previous = peak_by_units.get(units)
        if previous is None or candidate > previous:
            peak_by_units[units] = candidate

    covering_peaks = [
        peak for units, (peak, _) in peak_by_units.items() if units >= target_units
    ]
    if covering_peaks:
        return max(covering_peaks)

    if len(peak_by_units) >= 2:
        # fit on the two largest sizes: closest to the target, best local slope
        (
            (large_units, (large_peak, large_baseline)),
            (
                small_units,
                (small_peak, small_baseline),
            ),
        ) = sorted(peak_by_units.items(), reverse=True)[:2]
        slope = (large_peak - small_peak) / (large_units - small_units)
        if slope >= 0:
            constant = max(
                large_peak - slope * large_units,
                min(constant_weight_bytes, large_peak),
            )
            return int(
                constant + slope * target_units * ACTIVATION_EXTRAPOLATION_MARGIN
            )
        # Conditioning-cache growth on a trailing smaller repeat probe can lift
        # the smaller size's baseline slightly above the larger probe's peak on
        # a flat or slowly growing phase. Undo only that measured baseline
        # drift; a genuine negative drop with equal baselines still falls
        # through to the conservative single-point estimate.
        baseline_drift = max(0, small_baseline - large_baseline)
        adjusted_small = small_peak - baseline_drift
        if baseline_drift > 0 and large_peak >= adjusted_small:
            adj_slope = (large_peak - adjusted_small) / (large_units - small_units)
            shifted_large = large_peak + baseline_drift
            constant = max(
                shifted_large - adj_slope * large_units,
                min(constant_weight_bytes, shifted_large),
            )
            return int(
                constant + adj_slope * target_units * ACTIVATION_EXTRAPOLATION_MARGIN
            )
        # negative slope is measurement noise; fall through to the
        # conservative single-point estimate

    estimates = []
    for record in records:
        peak = record.peak_allocated_bytes
        baseline = min(
            max(record.baseline_allocated_bytes, constant_weight_bytes), peak
        )
        activation = peak - baseline
        ratio = target_units / record.workload_units()
        estimates.append(
            baseline + int(activation * ratio * ACTIVATION_EXTRAPOLATION_MARGIN)
        )
    return max(estimates)


def estimate_allocator_headroom_bytes(
    *, records: Iterable[WarmupMemoryRecord], target_units: int | None
) -> int:
    """Return observed allocator capacity above live tensor allocations.

    Placement deltas are expressed in live weight bytes, but CUDA must fit the
    allocator pool that served the measured workload too. Prefer covering
    target-shape records; otherwise retain the largest observed gap without
    pretending it scales linearly with pixels or frames.
    """
    records = list(records)
    if target_units is not None:
        covering = [
            record for record in records if record.workload_units() >= target_units
        ]
        if covering:
            records = covering
    return max(
        (
            max(record.peak_reserved_bytes, record.peak_allocated_bytes)
            - record.peak_allocated_bytes
            for record in records
        ),
        default=0,
    )


def estimate_workload_phase_peaks(
    *,
    records: Iterable[WarmupMemoryRecord],
    target_units: int | None,
    component_weight_bytes: Mapping[str, int],
) -> tuple[
    dict[str, int],
    dict[str, tuple[str, ...]],
    dict[str, tuple[str, ...]],
    dict[str, tuple[str, ...]],
    dict[str, tuple[str, ...]],
]:
    """Estimate each measured execution phase at the target workload.

    A component already active in a phase is part of that phase's measured
    peak. Keeping a component resident therefore adds no weight bytes to its
    own component-offload phase, while it adds the full footprint to phases
    where the component was absent. Measurements with different active layouts
    remain separate constraints; combining one layout's peak with another
    layout's component set would describe a state that never occurred.
    """
    successful = [record for record in records if record.succeeded]
    if target_units is not None:
        covering = [
            record for record in successful if record.workload_units() >= target_units
        ]
        if covering:
            successful = covering

    grouped: dict[
        tuple[
            str,
            tuple[str, ...],
            tuple[str, ...],
            tuple[str, ...],
            tuple[str, ...],
        ],
        list[WarmupMemoryRecord],
    ] = {}
    for record in successful:
        used_by_phase = record.phase_used_components or record.phase_active_components
        for phase_name in record.phase_peak_allocated_bytes:
            active = tuple(sorted(record.phase_active_components.get(phase_name, ())))
            used = tuple(sorted(used_by_phase.get(phase_name, ())))
            prefetched = tuple(
                sorted(record.phase_prefetched_components.get(phase_name, ()))
            )
            full_weight_transitions = tuple(
                sorted(
                    record.phase_full_weight_transition_components.get(phase_name, ())
                )
            )
            grouped.setdefault(
                (phase_name, active, used, prefetched, full_weight_transitions), []
            ).append(record)

    layouts_per_phase: dict[str, int] = {}
    for phase_name, _, _, _, _ in grouped:
        layouts_per_phase[phase_name] = layouts_per_phase.get(phase_name, 0) + 1

    estimated_peaks: dict[str, int] = {}
    active_components: dict[str, tuple[str, ...]] = {}
    used_components: dict[str, tuple[str, ...]] = {}
    prefetched_components: dict[str, tuple[str, ...]] = {}
    full_weight_transition_components: dict[str, tuple[str, ...]] = {}
    layout_indices: dict[str, int] = {}
    for (
        phase_name,
        active,
        used,
        prefetched,
        full_weight_transitions,
    ), phase_records in sorted(grouped.items()):
        output_name = phase_name
        if layouts_per_phase[phase_name] > 1:
            index = layout_indices.get(phase_name, 0)
            layout_indices[phase_name] = index + 1
            output_name = f"{phase_name}:layout:{index}"
        weight_floor = sum(component_weight_bytes.get(name, 0) for name in active)
        phase_measurements = [
            WarmupMemoryRecord(
                width=record.width,
                height=record.height,
                num_frames=record.num_frames,
                baseline_allocated_bytes=min(
                    record.baseline_allocated_bytes,
                    record.phase_peak_allocated_bytes[phase_name],
                ),
                peak_allocated_bytes=record.phase_peak_allocated_bytes[phase_name],
                succeeded=True,
            )
            for record in phase_records
        ]
        estimate = estimate_default_workload_peak_bytes(
            records=phase_measurements,
            target_units=target_units,
            constant_weight_bytes=weight_floor,
        )
        if estimate is None:
            continue
        estimated_peaks[output_name] = estimate
        active_components[output_name] = active
        used_components[output_name] = used
        prefetched_components[output_name] = prefetched
        full_weight_transition_components[output_name] = full_weight_transitions
    return (
        estimated_peaks,
        active_components,
        used_components,
        prefetched_components,
        full_weight_transition_components,
    )


def measured_failed_workload_phase_peaks(
    *,
    records: Iterable[WarmupMemoryRecord],
    target_units: int,
) -> tuple[
    int | None,
    dict[str, int],
    dict[str, tuple[str, ...]],
    dict[str, tuple[str, ...]],
    dict[str, tuple[str, ...]],
    dict[str, tuple[str, ...]],
]:
    """Preserve the binding phases reached before a target-workload OOM.

    OOM records cannot support activation extrapolation, but their allocated
    peaks and component ownership still identify which complete target states
    release memory. Repeated phase names with different layouts remain
    separate constraints, matching the successful-measurement path.
    """
    failed = [
        record
        for record in records
        if not record.succeeded and record.workload_units() <= target_units
    ]
    if not failed:
        return None, {}, {}, {}, {}, {}

    grouped: dict[
        tuple[
            str,
            tuple[str, ...],
            tuple[str, ...],
            tuple[str, ...],
            tuple[str, ...],
        ],
        int,
    ] = {}
    for record in failed:
        used_by_phase = record.phase_used_components or record.phase_active_components
        phases = record.phase_peak_allocated_bytes or {
            "request:failed": record.peak_allocated_bytes
        }
        for phase_name, phase_peak in phases.items():
            active = tuple(sorted(record.phase_active_components.get(phase_name, ())))
            used = tuple(sorted(used_by_phase.get(phase_name, ())))
            prefetched = tuple(
                sorted(record.phase_prefetched_components.get(phase_name, ()))
            )
            transitions = tuple(
                sorted(
                    record.phase_full_weight_transition_components.get(phase_name, ())
                )
            )
            key = (phase_name, active, used, prefetched, transitions)
            grouped[key] = max(grouped.get(key, 0), phase_peak)

    layout_counts: dict[str, int] = {}
    for phase_name, _, _, _, _ in grouped:
        layout_counts[phase_name] = layout_counts.get(phase_name, 0) + 1

    peaks: dict[str, int] = {}
    active_components: dict[str, tuple[str, ...]] = {}
    used_components: dict[str, tuple[str, ...]] = {}
    prefetched_components: dict[str, tuple[str, ...]] = {}
    transition_components: dict[str, tuple[str, ...]] = {}
    layout_indices: dict[str, int] = {}
    for (
        phase_name,
        active,
        used,
        prefetched,
        transitions,
    ), phase_peak in sorted(grouped.items()):
        output_name = phase_name
        if layout_counts[phase_name] > 1:
            index = layout_indices.get(phase_name, 0)
            layout_indices[phase_name] = index + 1
            output_name = f"{phase_name}:layout:{index}"
        peaks[output_name] = phase_peak
        active_components[output_name] = active
        used_components[output_name] = used
        prefetched_components[output_name] = prefetched
        transition_components[output_name] = transitions

    return (
        max(record.peak_allocated_bytes for record in failed),
        peaks,
        active_components,
        used_components,
        prefetched_components,
        transition_components,
    )
