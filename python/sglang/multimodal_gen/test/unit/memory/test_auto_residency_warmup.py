# SPDX-License-Identifier: Apache-2.0
"""Invariants for startup auto-residency orchestration and black-box probes.

Guards the apply -> re-warm -> validate -> rollback state machine, multi-rank
round accounting, probe weight-floor calculation, two-point black-box fitting
without per-stage declarations, single-iteration/step-floor contracts, and
IPC wire serialization of AutoResidencyReq.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import AsyncMock, patch

import pytest
import torch.nn as nn

from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.configs.task_type import ModelTaskType
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.disaggregation.transport.request import (
    decode_message,
    encode_message,
    local_types,
)
from sglang.multimodal_gen.runtime.entrypoints.control_requests import (
    AutoResidencyReq,
)
from sglang.multimodal_gen.runtime.managers.gpu_worker import (
    GPUWorker,
    fit_auto_residency_probe,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.budget.host import (
    HostPinBudget,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency import (
    orchestrator as orchestrator_module,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.orchestrator import (
    AutoResidencyController,
    probe_total_duration_ns,
    probe_weight_floor_bytes,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.policy import (
    COMPONENT_OFFLOAD,
    RESIDENT,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.types import (
    DEFAULT_H2D_BANDWIDTH,
    GIB_BYTES,
    PLACEMENT_STATUS_ADJUSTED,
    PLACEMENT_STATUS_ROLLBACK_FAILED,
    PLACEMENT_STATUS_ROLLED_BACK,
    PLACEMENT_STATUS_SKIPPED,
    PLACEMENT_STATUS_VALIDATED,
    AutoResidencyRollbackError,
    DefaultWorkload,
    H2DBandwidth,
    RankResidencyReport,
    ResidencyTarget,
    WarmupMemoryRecord,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.workload import (
    estimate_default_workload_timing,
    estimate_layerwise_layer_uses,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import (
    OutputBatch,
    Req,
)
from sglang.multimodal_gen.runtime.warmup import request_builder
from sglang.multimodal_gen.runtime.warmup import server as server_warmup


class _ResidencyTestServerArgs:
    """Minimal real ServerArgs double implementing the residency mode contract."""

    def __init__(
        self,
        modes: dict[str, str] | None = None,
        *,
        performance_mode: str = "auto",
        warmup_resolutions: list[str] | None = None,
        pipeline_config: PipelineConfig | None = None,
        pipeline_class_name: str | None = None,
    ) -> None:
        self._configured = dict(modes or {})
        self._auto: dict[str, str] = {}
        self._host_pin_budget = HostPinBudget(available_bytes=0, reserve_bytes=0)
        self.performance_mode = performance_mode
        self.warmup_resolutions = warmup_resolutions
        self.pipeline_config = (
            pipeline_config if pipeline_config is not None else PipelineConfig()
        )
        self.pipeline_class_name = pipeline_class_name

    def residency_mode(self, component_name: str) -> str:
        if component_name in self._auto:
            return self._auto[component_name]
        return self._configured.get(component_name, COMPONENT_OFFLOAD)

    def auto_residency_mode(self, component_name: str) -> str | None:
        return self._auto.get(component_name)

    def set_auto_residency_mode(self, component_name: str, mode: str) -> None:
        self._auto[component_name] = mode

    def clear_auto_residency_mode(self, component_name: str) -> None:
        self._auto.pop(component_name, None)

    def host_pin_budget(self) -> HostPinBudget:
        return self._host_pin_budget


def _make_controller(
    *,
    modules: dict[str, object] | None = None,
    modes: dict[str, str] | None = None,
    reports: list[RankResidencyReport] | None = None,
    rank: int = 0,
    is_output_rank: bool | None = None,
    all_gather=None,
    ensure_h2d_bandwidth=None,
    workload: DefaultWorkload | None = None,
    resolve_cache_key=None,
    cache_root=None,
    world_size: int = 1,
    seen_records: list[list[WarmupMemoryRecord]] | None = None,
) -> tuple[AutoResidencyController, _ResidencyTestServerArgs, list[list[str]]]:
    server_args = _ResidencyTestServerArgs(modes=modes)
    resolved_modules = (
        {"vae": nn.Linear(4, 4, bias=False)} if modules is None else modules
    )
    report_iter = iter(reports or [])
    invalidated: list[list[str]] = []
    default_workload = workload or DefaultWorkload(64, 64, 1, 10)

    def build_report(**kwargs):
        if seen_records is not None:
            seen_records.append(list(kwargs["records"]))
        return next(report_iter)

    controller = AutoResidencyController(
        rank=rank,
        is_output_rank=(rank == 0) if is_output_rank is None else is_output_rank,
        server_args=server_args,
        get_modules=lambda: resolved_modules,
        build_report=build_report,
        all_gather=all_gather or (lambda value: [value]),
        invalidate_strategies=lambda names: invalidated.append(list(names)),
        ensure_h2d_bandwidth=ensure_h2d_bandwidth,
        resolve_workload=lambda _args: default_workload,
        resolve_cache_key=resolve_cache_key,
        cache_root=cache_root,
        world_size=world_size,
    )
    return controller, server_args, invalidated


def _warmup_args(
    *,
    task_type: ModelTaskType = ModelTaskType.T2V,
    calibrate_explicit: bool = False,
    scheduler_endpoints: list[str] | None = None,
) -> SimpleNamespace:
    pipeline_config = PipelineConfig(
        task_type=task_type,
        calibrate_auto_residency_with_explicit_warmup_resolutions=calibrate_explicit,
    )
    pipeline_config.adjust_num_frames = lambda value, **_kwargs: value
    return SimpleNamespace(
        performance_mode="auto",
        warmup_mode="server",
        warmup_steps=1,
        warmup_num_frames=None,
        warmup_resolutions=None,
        warmup_sampling_params=None,
        disagg_role=RoleType.MONOLITHIC,
        backend="sglang",
        enable_cfg_parallel=False,
        enable_torch_compile=False,
        enable_breakable_cuda_graph=False,
        batching_max_size=1,
        ltx2_two_stage_device_mode=None,
        pipeline_class_name=None,
        num_gpus=1,
        dp_size=1,
        scheduler_endpoints=scheduler_endpoints or ["replica-0"],
        scheduler_rpc_timeout=None,
        pipeline_config=pipeline_config,
        is_arg_explicitly_set=lambda _name: False,
    )


def _vae_promotion_report(*, include_savings: bool = True) -> RankResidencyReport:
    candidate = ResidencyTarget(
        component_name="vae",
        residency_mode=COMPONENT_OFFLOAD,
        target_resident_weight_bytes=64,
        h2d_bytes_per_request=10 * GIB_BYTES,
        permanent_residency=True,
        target_residency_mode=RESIDENT,
        target_device_weight_bytes=64,
    )
    current = ResidencyTarget(
        component_name="vae",
        residency_mode=COMPONENT_OFFLOAD,
        target_resident_weight_bytes=0,
        h2d_bytes_per_request=0,
        target_residency_mode=COMPONENT_OFFLOAD,
        current_placement=True,
    )
    savings = (
        {
            current.option_key(): 0,
            candidate.option_key(): 1_000_000_000,
        }
        if include_savings
        else {}
    )
    return RankResidencyReport(
        rank=0,
        budget_bytes=30 * GIB_BYTES,
        estimated_peak_bytes=10 * GIB_BYTES,
        target_workload_measured=True,
        estimated_request_duration_ns=10_000_000_000 if include_savings else 0,
        candidate_latency_savings_ns=savings,
        candidates=[current, candidate],
    )


def _record(
    *,
    width: int = 832,
    height: int = 480,
    num_frames: int = 17,
    baseline_bytes: int = 1 * GIB_BYTES,
    peak_bytes: int = 20 * GIB_BYTES,
    succeeded: bool = True,
    num_inference_steps: int = 4,
    total_duration_ms: float = 0.0,
    stage_duration_ms: dict[str, float] | None = None,
    phase_used_components: dict[str, tuple[str, ...]] | None = None,
    layerwise_layer_uses: dict[str, dict[str, tuple[int, ...]]] | None = None,
    layerwise_layer_uses_by_stage: (
        dict[str, dict[str, dict[str, tuple[int, ...]]]] | None
    ) = None,
    stage_iterations: dict[str, tuple[int, int]] | None = None,
) -> WarmupMemoryRecord:
    return WarmupMemoryRecord(
        width=width,
        height=height,
        num_frames=num_frames,
        baseline_allocated_bytes=baseline_bytes,
        peak_allocated_bytes=peak_bytes,
        succeeded=succeeded,
        num_inference_steps=num_inference_steps,
        total_duration_ms=total_duration_ms,
        stage_duration_ms=stage_duration_ms or {},
        phase_used_components=phase_used_components or {},
        layerwise_layer_uses=layerwise_layer_uses or {},
        layerwise_layer_uses_by_stage=layerwise_layer_uses_by_stage or {},
        stage_iterations=stage_iterations or {},
    )


def test_probe_weight_floor_sums_residents_plus_largest_streamed_component():
    """Weight floor keeps resident sums plus the largest streamed component out
    of probe activation extrapolation, preventing spurious probe shrinking."""
    modules = {
        "vae": nn.Linear(16, 16, bias=False),  # 1024 B (resident)
        "audio_vae": nn.Linear(8, 16, bias=False),  # 512 B (resident)
        "text_encoder": nn.Linear(16, 32, bias=False),  # 2048 B (streamed)
        "transformer": nn.Linear(64, 64, bias=False),  # 16384 B (largest streamed)
    }
    modes = {
        "vae": RESIDENT,
        "audio_vae": RESIDENT,
        "text_encoder": COMPONENT_OFFLOAD,
        "transformer": COMPONENT_OFFLOAD,
    }
    floor = probe_weight_floor_bytes(modules, residency_mode_of=modes.__getitem__)
    assert floor == 1024 + 512 + 16384

    # Under component offload, the pre-forward baseline is small while the
    # streamed DiT accounts for most of the bounded peak. Supplying that weight
    # floor keeps the full-shape probe from being shrunk unnecessarily.
    probe_req = Req(
        sampling_params=SamplingParams(width=1280, height=720, num_frames=81)
    )
    bounded = _record(
        width=832,
        height=480,
        num_frames=17,
        baseline_bytes=1 * GIB_BYTES,
        peak_bytes=20 * GIB_BYTES,
    )
    args = _warmup_args(task_type=ModelTaskType.T2V)
    _, est_no_floor, steps_no_floor = fit_auto_residency_probe(
        probe_req,
        records=[bounded],
        free_bytes=45 * GIB_BYTES,
        total_bytes=80 * GIB_BYTES,
        server_args=args,
    )
    fitted_with_floor, est_with_floor, steps_with_floor = fit_auto_residency_probe(
        probe_req,
        records=[bounded],
        free_bytes=45 * GIB_BYTES,
        total_bytes=80 * GIB_BYTES,
        server_args=args,
        constant_weight_bytes=19 * GIB_BYTES,
    )
    assert steps_no_floor > 0
    assert est_no_floor is not None
    assert steps_with_floor == 0
    assert (fitted_with_floor.width, fitted_with_floor.height) == (1280, 720)
    assert fitted_with_floor.num_frames == 81
    assert est_with_floor is not None and est_with_floor < 45 * GIB_BYTES


@pytest.mark.parametrize(
    "task_type,defaults,include_secondary,expected_sequence",
    [
        (
            ModelTaskType.T2V,
            SamplingParams(
                width=1280,
                height=720,
                num_frames=81,
                num_inference_steps=35,
                adjust_frames=False,
                supported_resolutions=[(1280, 720), (832, 480)],
            ),
            True,
            [
                ((832, 480, 17), 4, False),
                ((1280, 720, 81), 4, True),
                ((832, 480, 17), 2, False),
            ],
        ),
        (
            ModelTaskType.T2V,
            SamplingParams(
                width=1280,
                height=720,
                num_frames=81,
                num_inference_steps=35,
                adjust_frames=False,
                supported_resolutions=[(1280, 720), (832, 480)],
            ),
            False,
            [
                ((832, 480, 17), 4, False),
                ((1280, 720, 81), 4, True),
                ((832, 480, 17), 4, False),
            ],
        ),
        (
            ModelTaskType.T2I,
            SamplingParams(width=1024, height=1024, num_inference_steps=28),
            True,
            [((1024, 1024, 1), 4, False), ((1024, 1024, 1), 2, False)],
        ),
        (
            ModelTaskType.T2I,
            SamplingParams(width=1024, height=1024, num_inference_steps=28),
            False,
            [((1024, 1024, 1), 4, False)],
        ),
        (
            ModelTaskType.T2I,
            SamplingParams(width=1024, height=1024, num_inference_steps=1),
            True,
            [((1024, 1024, 1), 1, False)],
        ),
    ],
    ids=[
        "video-initial-two-point",
        "video-rewarm-no-secondary",
        "image-initial-two-point",
        "image-rewarm-no-secondary",
        "distilled-one-step-no-duplicate",
    ],
)
def test_blackbox_probe_sequence_emits_two_step_counts(
    task_type, defaults, include_secondary, expected_sequence
):
    args = _warmup_args(task_type=task_type)
    with (
        patch.object(
            request_builder, "get_model_sampling_defaults", return_value=defaults
        ),
        patch.object(
            request_builder, "auto_residency_args_skip_reason", return_value=None
        ),
    ):
        reqs = request_builder.build_warmup_reqs(
            args,
            warmup_resolutions=None,
            server_based_warmup=True,
            include_secondary_probe=include_secondary,
        )

    actual = [
        (
            (req.width, req.height, req.num_frames),
            req.num_inference_steps,
            bool(req.extra.get("auto_residency_full_shape_probe")),
        )
        for req in reqs
    ]
    assert actual == expected_sequence
    assert all(req.metrics.auto_residency_calibration for req in reqs)


def test_explicit_warmup_resolutions_calibrate_only_when_pipeline_opts_in():
    defaults = SamplingParams(num_frames=81, num_inference_steps=50)
    with (
        patch.object(
            request_builder, "get_model_sampling_defaults", return_value=defaults
        ),
        patch.object(
            request_builder, "auto_residency_args_skip_reason", return_value=None
        ),
    ):
        ordinary = request_builder.build_warmup_reqs(
            _warmup_args(calibrate_explicit=False),
            warmup_resolutions=["832x480"],
            server_based_warmup=True,
        )
        opted_in = request_builder.build_warmup_reqs(
            _warmup_args(calibrate_explicit=True),
            warmup_resolutions=["832x480"],
            server_based_warmup=True,
        )

    assert [req.num_inference_steps for req in ordinary] == [2]
    assert ordinary[0].metrics.suppress_stage_breakdown is True
    assert [req.num_inference_steps for req in opted_in] == [4, 2]
    assert opted_in[0].metrics.suppress_stage_breakdown is False
    assert opted_in[0].metrics.auto_residency_calibration is True


def test_undeclared_video_model_fits_calls_and_timing_from_blackbox_probe():
    """A video model with zero stage declarations or DiT naming fits c(N) and
    scales its repeated stage from [bounded(N_a), full(N_a), bounded(N_b)],
    while keeping a constant-call DMD stage unscaled."""
    phases = {
        "0:Encode:use:encoder": ("encoder",),
        "1:CustomRefine:use:custom_refiner": ("custom_refiner",),
        "2:FixedDenoisingStage:use:transformer": ("transformer",),
    }
    records = [
        _record(
            width=832,
            height=480,
            num_frames=17,
            num_inference_steps=4,
            total_duration_ms=500.0,
            stage_duration_ms={
                "Encode": 50.0,
                "CustomRefine": 300.0,
                "FixedDenoisingStage": 150.0,
            },
            phase_used_components=phases,
            layerwise_layer_uses={
                "encoder": {"layers": (1,)},
                "custom_refiner": {"blocks": (8, 8)},
                "transformer": {"blocks": (3,)},
            },
            layerwise_layer_uses_by_stage={
                "Encode": {"encoder": {"layers": (1,)}},
                "CustomRefine": {"custom_refiner": {"blocks": (8, 8)}},
                "FixedDenoisingStage": {"transformer": {"blocks": (3,)}},
            },
        ),
        _record(
            width=1280,
            height=720,
            num_frames=81,
            num_inference_steps=4,
            total_duration_ms=6_000.0,
            stage_duration_ms={
                "Encode": 200.0,
                "CustomRefine": 4_000.0,
                "FixedDenoisingStage": 1_800.0,
            },
            phase_used_components=phases,
            layerwise_layer_uses={
                "encoder": {"layers": (1,)},
                "custom_refiner": {"blocks": (8, 8)},
                "transformer": {"blocks": (3,)},
            },
            layerwise_layer_uses_by_stage={
                "Encode": {"encoder": {"layers": (1,)}},
                "CustomRefine": {"custom_refiner": {"blocks": (8, 8)}},
                "FixedDenoisingStage": {"transformer": {"blocks": (3,)}},
            },
        ),
        _record(
            width=832,
            height=480,
            num_frames=17,
            num_inference_steps=2,
            total_duration_ms=350.0,
            stage_duration_ms={
                "Encode": 50.0,
                "CustomRefine": 150.0,
                "FixedDenoisingStage": 150.0,
            },
            phase_used_components=phases,
            layerwise_layer_uses={
                "encoder": {"layers": (1,)},
                "custom_refiner": {"blocks": (4, 4)},
                "transformer": {"blocks": (3,)},
            },
            layerwise_layer_uses_by_stage={
                "Encode": {"encoder": {"layers": (1,)}},
                "CustomRefine": {"custom_refiner": {"blocks": (4, 4)}},
                "FixedDenoisingStage": {"transformer": {"blocks": (3,)}},
            },
        ),
    ]
    target_units = 1280 * 720 * 81

    uses = estimate_layerwise_layer_uses(
        records=records,
        target_units=target_units,
        target_num_inference_steps=50,
    )
    request_ns, stage_ns, component_stages = estimate_default_workload_timing(
        records=records,
        target_units=target_units,
        target_num_inference_steps=50,
    )
    repeated = GPUWorker._repeated_residency_components(
        records=records,
        layerwise_layer_uses=uses,
        measured_component_stages=component_stages,
    )

    assert uses["custom_refiner"] == {"blocks": (100, 100)}
    assert uses["transformer"] == {"blocks": (3,)}
    assert uses["encoder"] == {"layers": (1,)}
    assert stage_ns == {
        "Encode": 200_000_000,
        "CustomRefine": 50_000_000_000,
        "FixedDenoisingStage": 1_800_000_000,
    }
    assert request_ns == 52_000_000_000
    assert "custom_refiner" in repeated
    assert probe_total_duration_ns(records, target_units) == 6_000_000_000


def test_single_iteration_probe_counts_repeated_stage_layers_per_iteration():
    """A 2-step probe that runs steps-1=1 iteration sees each layer once; in a
    repeated stage that count scales to the target iterations, not one-shot."""
    stage = "CustomDenoisingStage"
    record = _record(
        width=864,
        height=480,
        num_frames=124,
        num_inference_steps=2,
        phase_used_components={
            f"7:{stage}:use:transformer": ("transformer",),
            "2:TextEncodingStage:use:text_encoder": ("text_encoder",),
        },
        layerwise_layer_uses={
            "transformer": {"blocks": (1, 1, 1)},
            "text_encoder": {"layers": (1, 1)},
        },
        layerwise_layer_uses_by_stage={
            stage: {"transformer": {"blocks": (1, 1, 1)}},
            "TextEncodingStage": {"text_encoder": {"layers": (1, 1)}},
        },
        stage_iterations={stage: (1, 19)},
    )
    uses = estimate_layerwise_layer_uses(
        records=[record],
        target_units=None,
        target_num_inference_steps=20,
    )
    assert uses["transformer"] == {"blocks": (19, 19, 19)}
    assert uses["text_encoder"] == {"layers": (1, 1)}


def test_rewarm_step_limit_honors_sampling_params_minimum_steps():
    class _TwoStepFloorParams(SamplingParams):
        min_num_inference_steps: ClassVar[int] = 2

    req = Req(sampling_params=_TwoStepFloorParams(width=64, height=64))
    req.set_as_warmup(4)
    server_args = _ResidencyTestServerArgs()
    with patch.object(server_warmup, "build_warmup_reqs", return_value=[req]):
        built = server_warmup.build_client_warmup_reqs(
            server_args, rewarm=True, step_limit=1
        )

    assert built == [req]
    assert req.num_inference_steps == 2
    assert req.extra["server_warmup_rewarm"] is True


def test_controller_apply_validate_commit_roundtrip_and_skips_idle_dp_replica():
    vae = nn.Linear(4, 4, bias=False)
    apply_report = _vae_promotion_report()
    validate_report = RankResidencyReport(
        rank=0,
        budget_bytes=30 * GIB_BYTES,
        estimated_peak_bytes=10 * GIB_BYTES,
        target_workload_measured=True,
        probe_duration_ns=20_000_000_000,
        reference_probe_duration_ns=10_000_000_000,
    )
    bandwidth_calls = 0

    def measure_bw() -> H2DBandwidth:
        nonlocal bandwidth_calls
        bandwidth_calls += 1
        return DEFAULT_H2D_BANDWIDTH

    controller, server_args, invalidated = _make_controller(
        modules={"vae": vae},
        modes={"vae": COMPONENT_OFFLOAD},
        reports=[apply_report, validate_report],
        ensure_h2d_bandwidth=measure_bw,
    )

    apply_resp = controller.apply_round([_record()], validate_only=False)
    assert apply_resp.error is None
    assert apply_resp.output["status"] == PLACEMENT_STATUS_ADJUSTED
    assert apply_resp.output["short_validation"] is True
    assert server_args.residency_mode("vae") == RESIDENT
    assert invalidated == [["vae"]]
    assert bandwidth_calls == 1

    # Validation keeps resident-only promotions even on noisy timing, commits
    # the round without re-planning, and does not re-probe H2D bandwidth.
    with patch.object(
        orchestrator_module,
        "plan_auto_residency",
        side_effect=AssertionError("validation must not re-plan"),
    ):
        val_resp = controller.apply_round([_record()], validate_only=True)
    assert val_resp.error is None
    assert val_resp.output["status"] == PLACEMENT_STATUS_VALIDATED
    assert controller.applied == []
    assert controller.last_applied_plan is None
    assert server_args.residency_mode("vae") == RESIDENT
    assert bandwidth_calls == 1

    # A DP replica with no pending adjustment skips validation cleanly.
    idle_resp = controller.apply_round([_record()], validate_only=True)
    assert idle_resp.error is None
    assert idle_resp.output == {"status": PLACEMENT_STATUS_SKIPPED}


@pytest.mark.parametrize(
    "validate_report,expected_fragment",
    [
        (
            RankResidencyReport(
                rank=0,
                budget_bytes=30 * GIB_BYTES,
                estimated_peak_bytes=10 * GIB_BYTES,
                target_workload_measured=True,
                reference_probe_duration_ns=10_000_000_000,
                probe_duration_ns=20_000_000_000,
            ),
            "regressed the probe's duration from 10.00s to 20.00s",
        ),
        (
            RankResidencyReport(
                rank=0,
                budget_bytes=30 * GIB_BYTES,
                estimated_peak_bytes=28 * GIB_BYTES,
                target_workload_measured=True,
                reference_probe_duration_ns=10_000_000_000,
                probe_duration_ns=10_000_000_000,
            ),
            "VRAM budget exceeded by 1.0 GiB",
        ),
    ],
    ids=["probe-wall-time-regression", "vram-reserve-shortfall"],
)
def test_validation_rolls_back_non_resident_round_on_regression_or_shortfall(
    validate_report, expected_fragment
):
    transformer = nn.Linear(4, 4, bias=False)
    current = ResidencyTarget(
        component_name="transformer",
        residency_mode=RESIDENT,
        target_resident_weight_bytes=64,
        h2d_bytes_per_request=0,
        permanent_residency=True,
        target_residency_mode=RESIDENT,
        current_placement=True,
        target_device_weight_bytes=64,
    )
    demote = ResidencyTarget(
        component_name="transformer",
        residency_mode=RESIDENT,
        target_resident_weight_bytes=0,
        h2d_bytes_per_request=0,
        device_transition_delta_bytes=-8 * GIB_BYTES,
        active_device_delta_bytes=-8 * GIB_BYTES,
        present_device_delta_bytes=-8 * GIB_BYTES,
        inactive_device_delta_bytes=-8 * GIB_BYTES,
        target_residency_mode=COMPONENT_OFFLOAD,
    )
    apply_report = RankResidencyReport(
        rank=0,
        budget_bytes=20 * GIB_BYTES,
        estimated_peak_bytes=22 * GIB_BYTES,
        estimated_peak_bytes_by_phase={"denoise": 22 * GIB_BYTES},
        active_components_by_phase={"denoise": ("transformer",)},
        used_components_by_phase={"denoise": ("transformer",)},
        warmup_oom=True,
        candidates=[current, demote],
    )
    controller, server_args, _ = _make_controller(
        modules={"transformer": transformer},
        modes={"transformer": RESIDENT},
        reports=[apply_report, validate_report],
    )

    apply_resp = controller.apply_round([_record(succeeded=False)], validate_only=False)
    assert apply_resp.output["status"] == PLACEMENT_STATUS_ADJUSTED
    assert apply_resp.output["short_validation"] is False
    assert server_args.residency_mode("transformer") == COMPONENT_OFFLOAD

    val_resp = controller.apply_round([_record()], validate_only=True)
    assert val_resp.output["status"] == PLACEMENT_STATUS_ROLLED_BACK
    assert val_resp.error is not None and expected_fragment in val_resp.error
    assert server_args.residency_mode("transformer") == RESIDENT
    assert controller.applied == []


def test_multi_rank_peer_failure_rolls_back_applied_ranks_and_fences_setup():
    """When rank 1 fails apply, rank 0 rolls back its pending changes; a rank
    with no pending changes no-ops cleanly; setup errors enter all_gather as a
    skip report instead of parking peers."""
    vae = nn.Linear(4, 4, bias=False)
    gather_step = 0

    def peer_fails_apply(item):
        nonlocal gather_step
        gather_step += 1
        if gather_step == 1:
            return [item]
        if gather_step == 2:
            # Rank 0 succeeded apply; peer rank 1 failed and rolled itself back.
            return [item, ("peer OOM during apply", False)]
        return [item, None]

    controller, server_args, invalidated = _make_controller(
        modules={"vae": vae},
        modes={"vae": COMPONENT_OFFLOAD},
        reports=[_vae_promotion_report()],
        all_gather=peer_fails_apply,
    )

    resp = controller.apply_round([_record()], validate_only=False)
    assert resp.output["status"] == PLACEMENT_STATUS_ROLLED_BACK
    assert resp.error is not None and "peer OOM during apply" in resp.error
    assert controller.applied == []
    assert controller.last_applied_plan is None
    assert server_args.residency_mode("vae") == COMPONENT_OFFLOAD
    assert invalidated == [["vae"]]

    # A rank with no pending changes no-ops cleanly on rollback_round.
    idle_controller, _, _ = _make_controller()
    idle_rb = idle_controller.rollback_round()
    assert idle_rb.error is None
    assert idle_rb.output["status"] == PLACEMENT_STATUS_ROLLED_BACK

    # A peer that already failed local rollback produces rollback_failed.
    fatal_resp = idle_controller.rollback_everywhere(
        cause="peer failed",
        already_failed=True,
    )
    assert fatal_resp.output["status"] == PLACEMENT_STATUS_ROLLBACK_FAILED
    assert fatal_resp.error is not None and "peer failed" in fatal_resp.error

    # An exception before the collective is fenced into a skip report instead
    # of leaving peer ranks parked in all_gather.
    gathered_inputs = []

    def boom_bw():
        raise RuntimeError("h2d probe error")

    fenced, _, _ = _make_controller(
        ensure_h2d_bandwidth=boom_bw,
        all_gather=lambda item: gathered_inputs.append(item) or [item],
    )
    fenced_resp = fenced.apply_round([_record()], validate_only=False)
    assert fenced_resp.output["status"] == PLACEMENT_STATUS_SKIPPED
    assert len(gathered_inputs) == 1
    assert "h2d probe error" in (gathered_inputs[0].skip_reason or "")


def test_peer_apply_rollback_error_surfaces_rollback_failed():
    """An AutoResidencyRollbackError on any rank marks the replica fatal."""
    controller, _, _ = _make_controller(
        reports=[_vae_promotion_report(include_savings=False)]
    )

    with patch.object(
        orchestrator_module,
        "apply_residency_changes",
        side_effect=AutoResidencyRollbackError("mixed state"),
    ):
        resp = controller.apply_round([_record()], validate_only=False)

    assert resp.output["status"] == PLACEMENT_STATUS_ROLLBACK_FAILED
    assert resp.error is not None and "mixed state" in resp.error


@pytest.mark.parametrize(
    "replies,rewarm_side_effect,expected_actions,expected_rewarms,expected_error",
    [
        (
            [
                OutputBatch(
                    output={
                        "status": PLACEMENT_STATUS_ADJUSTED,
                        "short_validation": True,
                    }
                ),
                OutputBatch(output={"status": PLACEMENT_STATUS_VALIDATED}),
            ],
            [None],
            ["apply", "validate"],
            [{"rewarm": True, "step_limit": 1}],
            None,
        ),
        (
            [
                OutputBatch(
                    output={
                        "status": PLACEMENT_STATUS_ADJUSTED,
                        "short_validation": False,
                    }
                ),
                OutputBatch(
                    error="regressed",
                    output={"status": PLACEMENT_STATUS_ROLLED_BACK},
                ),
            ],
            [None, None],
            ["apply", "validate"],
            [{"rewarm": True}, {"rewarm": True}],
            None,
        ),
        (
            [
                OutputBatch(output={"status": PLACEMENT_STATUS_ADJUSTED}),
                OutputBatch(output={"status": PLACEMENT_STATUS_ROLLED_BACK}),
            ],
            [RuntimeError("oom"), None],
            ["apply", "rollback"],
            [{"rewarm": True}, {"rewarm": True}],
            None,
        ),
        (
            [
                OutputBatch(output={"status": PLACEMENT_STATUS_ADJUSTED}),
                OutputBatch(
                    error="rollback failed",
                    output={"status": PLACEMENT_STATUS_ROLLBACK_FAILED},
                ),
            ],
            [RuntimeError("oom")],
            ["apply", "rollback"],
            [{"rewarm": True}],
            "auto residency rollback failed",
        ),
        (
            [
                OutputBatch(
                    output={
                        "status": PLACEMENT_STATUS_SKIPPED,
                        "recovering_from_oom": True,
                    }
                )
            ],
            [],
            ["apply"],
            [],
            "found no feasible placement",
        ),
        (
            [
                TimeoutError("replica 2 timed out"),
                OutputBatch(output={"status": PLACEMENT_STATUS_ROLLED_BACK}),
            ],
            [None],
            ["apply", "rollback"],
            [{"rewarm": True}],
            None,
        ),
        (
            [
                TimeoutError("replica 2 timed out"),
                OutputBatch(
                    error="replica 2 still wedged",
                    output={"status": PLACEMENT_STATUS_ROLLBACK_FAILED},
                ),
            ],
            [],
            ["apply", "rollback"],
            [],
            "auto residency rollback failed",
        ),
        (
            [
                OutputBatch(
                    error="CUDA illegal memory access",
                    fatal_error="CUDA illegal memory access",
                )
            ],
            [],
            ["apply"],
            [],
            "CUDA illegal memory access",
        ),
    ],
    ids=[
        "short-validate-pass",
        "full-validate-rollback-rewarms",
        "rewarm-oom-rolls-back",
        "failed-rollback-aborts",
        "unrecoverable-oom-aborts",
        "apply-rpc-timeout-rolls-back-and-rewarms",
        "apply-rpc-timeout-rollback-failed-aborts",
        "apply-fatal-error-aborts",
    ],
)
def test_maybe_apply_auto_residency_state_transitions(
    replies, rewarm_side_effect, expected_actions, expected_rewarms, expected_error
):
    actions: list[str] = []
    rewarm_kwargs: list[dict] = []
    reply_iter = iter(replies)
    rewarm_iter = iter(rewarm_side_effect)

    async def forward(req):
        assert isinstance(req, AutoResidencyReq)
        actions.append(req.action)
        outcome = next(reply_iter)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    async def fake_rewarm(_args, _forward, **kwargs):
        rewarm_kwargs.append(kwargs)
        outcome = next(rewarm_iter)
        if isinstance(outcome, BaseException):
            raise outcome

    args = _ResidencyTestServerArgs()
    with (
        patch.object(server_warmup, "auto_residency_skip_reason", return_value=None),
        patch.object(server_warmup, "run_async_client_warmup", side_effect=fake_rewarm),
    ):
        if expected_error is not None:
            with pytest.raises(RuntimeError, match=expected_error):
                asyncio.run(server_warmup.maybe_apply_auto_residency(args, forward))
        else:
            asyncio.run(server_warmup.maybe_apply_auto_residency(args, forward))

    assert actions == expected_actions
    assert rewarm_kwargs == expected_rewarms


def test_probe_oom_raises_without_degrading_and_fatal_error_takes_precedence():
    req = SimpleNamespace()
    args = SimpleNamespace(
        scheduler_endpoints=["replica-0", "replica-1"],
        pipeline_config=SimpleNamespace(task_type=ModelTaskType.T2I),
    )

    # Replica 0 hits probe OOM while replica 1 hits a non-OOM error: fatal wins.
    async def forward_mixed(_req, *, replica):
        if replica == 0:
            return OutputBatch(error="CUDA out of memory")
        return OutputBatch(error="illegal device state")

    with (
        patch.object(server_warmup, "auto_residency_skip_reason", return_value=None),
        patch.object(server_warmup, "build_client_warmup_reqs", return_value=[req]),
        patch.object(
            server_warmup,
            "_degrade_after_oom",
            side_effect=AssertionError("auto residency probe must not degrade"),
        ),
        pytest.raises(RuntimeError, match="illegal device state"),
    ):
        asyncio.run(server_warmup.run_async_client_warmup(args, forward_mixed))

    # Single replica OOM raises AutoResidencyProbeOOM directly.
    single_args = SimpleNamespace(
        scheduler_endpoints=["replica-0"],
        pipeline_config=SimpleNamespace(task_type=ModelTaskType.T2I),
    )
    forward_oom = AsyncMock(return_value=OutputBatch(error="CUDA out of memory"))
    with (
        patch.object(server_warmup, "auto_residency_skip_reason", return_value=None),
        patch.object(server_warmup, "build_client_warmup_reqs", return_value=[req]),
        pytest.raises(server_warmup.AutoResidencyProbeOOM, match="CUDA out of memory"),
    ):
        asyncio.run(server_warmup.run_async_client_warmup(single_args, forward_oom))


@pytest.mark.parametrize("action", ["check_cache", "apply", "validate", "rollback"])
def test_auto_residency_req_roundtrips_over_ipc_wire(action):
    req = AutoResidencyReq(action=action)
    decoded = decode_message(encode_message(req), local_types())
    assert decoded == req


def test_ci_warmup_sampling_params_injection_shapes_and_overrides(tmp_path):
    """CI server harness injects each case's representative workload shape for
    auto-residency pipelines, preserves shared quality defaults without
    clobbering explicit overrides, and skips pipelines that opt out."""
    import json
    import shlex

    from sglang.multimodal_gen.test.server.testcase_configs import (
        DiffusionSamplingParams,
        DiffusionServerArgs,
        DiffusionTestCase,
        case_warmup_sampling_params,
        inject_case_warmup_sampling_params,
    )

    wan_dir = tmp_path / "wan_model"
    (wan_dir / "transformer").mkdir(parents=True)
    (wan_dir / "vae").mkdir(parents=True)
    (wan_dir / "model_index.json").write_text(
        json.dumps({"_class_name": "WanPipeline", "_diffusers_version": "0.35.0"})
    )

    # Video case with omitted num_frames resolves seconds * fps and merges with
    # a shared quality-only --warmup-sampling-params flag.
    video_case = DiffusionTestCase(
        id="wan_t2v",
        server_args=DiffusionServerArgs(
            model_path=str(wan_dir),
            modality="video",
        ),
        sampling_params=DiffusionSamplingParams(
            output_size="832x480",
            seconds=2,
            fps=16,
            extras={"num_inference_steps": 20, "ignored_extra": True},
        ),
    )
    injected = inject_case_warmup_sampling_params(
        '--model-type diffusion --warmup-sampling-params \'{"quality":"lossless"}\'',
        video_case,
    )
    tokens = shlex.split(injected)
    payload = json.loads(tokens[tokens.index("--warmup-sampling-params") + 1])
    assert payload == {
        "width": 832,
        "height": 480,
        "num_frames": 32,
        "fps": 16,
        "num_inference_steps": 20,
        "quality": "lossless",
    }

    # Explicit shape overrides are not clobbered by case defaults.
    explicit = inject_case_warmup_sampling_params(
        '--model-type diffusion --warmup-sampling-params \'{"width":512,"height":512}\'',
        video_case,
    )
    explicit_tokens = shlex.split(explicit)
    assert json.loads(
        explicit_tokens[explicit_tokens.index("--warmup-sampling-params") + 1]
    ) == {"width": 512, "height": 512}

    # Image case sets num_frames=1 and preserves multi-image reference count.
    image_case = DiffusionTestCase(
        id="qwen_edit",
        server_args=DiffusionServerArgs(
            model_path="offline/qwen-image",
            modality="image",
            extras=["--pipeline-class-name", "QwenImagePipeline"],
        ),
        sampling_params=DiffusionSamplingParams(
            output_size="1024x1024",
            image_path=["a.png", "b.png"],
        ),
    )
    image_params = case_warmup_sampling_params(image_case)
    assert image_params["num_frames"] == 1
    assert (
        image_params["image_path"]
        == [server_warmup.MINIMUM_PICTURE_BASE64_FOR_WARMUP] * 2
    )

    # 3D mesh case does not synthesize video num_frames from seconds * fps.
    mesh_case = DiffusionTestCase(
        id="mesh_case",
        server_args=DiffusionServerArgs(
            model_path=str(wan_dir),
            modality="3d",
        ),
        sampling_params=DiffusionSamplingParams(
            extras={"num_inference_steps": 30},
        ),
    )
    mesh_params = case_warmup_sampling_params(mesh_case)
    assert mesh_params["num_inference_steps"] == 30
    assert "num_frames" not in mesh_params

    # Pipelines with supports_auto_residency=False (e.g. JoyEcho) skip
    # injection through both model-path and explicit pipeline-class resolution.
    joy_echo_dir = tmp_path / "joyai-echo"
    (joy_echo_dir / "transformer").mkdir(parents=True)
    (joy_echo_dir / "vae").mkdir(parents=True)
    (joy_echo_dir / "model_index.json").write_text(
        json.dumps({"_class_name": "LTX2Pipeline", "_diffusers_version": "0.35.0"})
    )
    for opted_out_args in (
        DiffusionServerArgs(model_path=str(joy_echo_dir), modality="video"),
        DiffusionServerArgs(
            model_path="offline/joy-echo",
            modality="video",
            extras=["--pipeline-class-name", "JoyEchoPipeline"],
        ),
    ):
        opted_out_case = DiffusionTestCase(
            id="joy_echo_t2v",
            server_args=opted_out_args,
            sampling_params=DiffusionSamplingParams(
                output_size="832x480", num_frames=33
            ),
        )
        assert (
            inject_case_warmup_sampling_params("--model-type diffusion", opted_out_case)
            == "--model-type diffusion"
        )


def test_nonparticipating_explicit_warmup_resolution_degrades_on_oom_and_skips_apply(
    monkeypatch,
):
    """Nonparticipating explicit --warmup-resolutions must skip startup
    auto-residency, retry smaller on warmup OOM, reach readiness without
    aborting startup, and never send an apply RPC; opted-in pipelines still
    calibrate."""
    from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
    from sglang.multimodal_gen.runtime.entrypoints import http_server
    from sglang.multimodal_gen.runtime.entrypoints.scheduler_client import (
        AsyncSchedulerClient,
    )
    from sglang.multimodal_gen.runtime.server_args import auto_tune

    monkeypatch.delenv("SGLANG_DIFFUSION_DISABLE_AUTO_RESIDENCY", raising=False)
    monkeypatch.delenv("SGLANG_CACHE_DIT_ENABLED", raising=False)
    monkeypatch.setattr(
        auto_tune, "current_platform", SimpleNamespace(is_cuda=lambda: True)
    )
    monkeypatch.setattr(
        request_builder,
        "get_model_sampling_defaults",
        lambda _args: SamplingParams(width=1024, height=1024, num_inference_steps=28),
    )

    def _make_args(*, calibrate_explicit: bool) -> SimpleNamespace:
        pipeline_config = PipelineConfig(
            task_type=ModelTaskType.T2I,
            calibrate_auto_residency_with_explicit_warmup_resolutions=(
                calibrate_explicit
            ),
        )
        return SimpleNamespace(
            model_path="offline/test-image-model",
            performance_mode="auto",
            warmup_mode="server",
            warmup_resolutions=["2048x2048"],
            warmup_steps=1,
            warmup_num_frames=None,
            warmup_sampling_params=None,
            bcg_extra_warmup_sampling_params=None,
            disagg_role=RoleType.MONOLITHIC,
            backend="sglang",
            enable_breakable_cuda_graph=False,
            enable_torch_compile=False,
            enable_cfg_parallel=False,
            batching_max_size=1,
            num_gpus=1,
            dp_size=1,
            ltx2_two_stage_device_mode=None,
            pipeline_class_name=None,
            scheduler_endpoints=["replica-0"],
            pipeline_config=pipeline_config,
            is_arg_explicitly_set=lambda _name: False,
        )

    def _run_startup(args, forward_fn):
        client = AsyncSchedulerClient()
        client.forward = forward_fn
        done = asyncio.Event()
        app = SimpleNamespace(
            state=SimpleNamespace(server_args=args, server_warmup_done=done)
        )
        with (
            patch.object(http_server, "async_scheduler_client", client),
            patch.object(http_server, "_backend_failure", return_value=None),
            patch.object(http_server, "_wait_until_http_live", AsyncMock()),
            patch.object(http_server.os, "kill") as kill,
        ):
            asyncio.run(http_server._run_server_warmup_after_http_live(app))
        return client, done, kill

    nonparticipating = _make_args(calibrate_explicit=False)
    assert server_warmup.auto_residency_skip_reason(nonparticipating) is not None

    seen_shapes: list[tuple[int, int]] = []
    seen_actions: list[str] = []

    async def forward_nonparticipating(req, *, replica=None):
        del replica
        if isinstance(req, AutoResidencyReq):
            seen_actions.append(req.action)
            return OutputBatch(output={"status": PLACEMENT_STATUS_SKIPPED})
        seen_shapes.append((req.width, req.height))
        if len(seen_shapes) == 1:
            return OutputBatch(error="CUDA out of memory")
        return OutputBatch()

    client, done, kill = _run_startup(nonparticipating, forward_nonparticipating)

    assert not kill.called
    assert client.failure_reason is None
    assert done.is_set()
    assert len(seen_shapes) == 2
    assert seen_shapes[0] == (2048, 2048)
    assert seen_shapes[1][0] * seen_shapes[1][1] < 2048 * 2048
    assert seen_actions == []

    # Opted-in explicit warmup resolutions still run startup calibration.
    opted_in = _make_args(calibrate_explicit=True)
    assert server_warmup.auto_residency_skip_reason(opted_in) is None
    opted_in_shapes: list[tuple[int, int]] = []
    opted_in_actions: list[str] = []

    async def forward_opted_in(req, *, replica=None):
        del replica
        if isinstance(req, AutoResidencyReq):
            opted_in_actions.append(req.action)
            return OutputBatch(output={"status": PLACEMENT_STATUS_SKIPPED})
        opted_in_shapes.append((req.width, req.height))
        return OutputBatch()

    _, done_opt, kill_opt = _run_startup(opted_in, forward_opted_in)

    assert not kill_opt.called
    assert done_opt.is_set()
    assert opted_in_shapes == [(2048, 2048), (2048, 2048)]
    assert opted_in_actions == ["check_cache", "apply"]
