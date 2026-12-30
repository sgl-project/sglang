# SPDX-License-Identifier: Apache-2.0
"""Invariants for single-GPU runtime residency adaptation and OOM fallback."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.configs.task_type import ModelTaskType
from sglang.multimodal_gen.runtime.managers import gpu_worker as gw
from sglang.multimodal_gen.runtime.managers.gpu_worker import GPUWorker
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.planner import (
    plan_auto_residency,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.policy import (
    COMPONENT_OFFLOAD,
    LAYERWISE_OFFLOAD,
    RESIDENT,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.runtime import (
    MIN_OOM_CORRECTION_BYTES,
    RESTORE_POLL_S,
    ForwardOOM,
    RuntimeResidencyGovernor,
    RuntimeRound,
    WorkloadShape,
    failed_allocation_bytes,
    plan_peak_vram_savings_bytes,
    prepare_runtime_report,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.types import (
    GIB_BYTES,
    AppliedResidencyChange,
    AutoResidencyPlan,
    AutoResidencyRollbackError,
    DefaultWorkload,
    RankResidencyReport,
    ResidencyTarget,
    WarmupMemoryRecord,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch
from sglang.multimodal_gen.runtime.server_args import auto_tune as auto_tune_module
from sglang.multimodal_gen.runtime.server_args.auto_tune import (
    auto_residency_args_skip_reason,
    runtime_residency_args_skip_reason,
)
from sglang.multimodal_gen.runtime.warmup.request_builder import (
    SERVER_WARMUP_VIDEO_STEPS,
    build_warmup_reqs,
)

SHAPE = (1024, 1024, 1)
SMALL_SHAPE = (512, 512, 1)
LARGE_SHAPE = (2048, 2048, 1)


def _gib(value: float) -> int:
    return int(value * GIB_BYTES)


class _Req(SimpleNamespace):
    pass


def _record(
    side: int = 1024,
    peak_gib: float = 20.0,
    *,
    height: int | None = None,
    num_frames: int = 1,
    succeeded: bool = True,
) -> WarmupMemoryRecord:
    return WarmupMemoryRecord(
        width=side,
        height=side if height is None else height,
        num_frames=num_frames,
        baseline_allocated_bytes=_gib(8),
        peak_allocated_bytes=_gib(peak_gib),
        succeeded=succeeded,
    )


def _governor(
    peak_gib: float = 20.0,
    *,
    budget_gib: float = 22.0,
    warmup_side: int = 1024,
    records: list[WarmupMemoryRecord] | None = None,
) -> RuntimeResidencyGovernor:
    gov = RuntimeResidencyGovernor()
    gov.calibrate(
        records if records is not None else [_record(warmup_side, peak_gib)],
        constant_weight_bytes=_gib(8),
        budget_bytes=_gib(budget_gib),
    )
    return gov


def _req(**overrides) -> _Req:
    return _Req(
        **(
            dict(
                request_id="r0",
                is_warmup=False,
                extra={},
                width=1024,
                height=1024,
                num_frames=1,
                num_inference_steps=8,
            )
            | overrides
        )
    )


def _args(**overrides) -> SimpleNamespace:
    return SimpleNamespace(
        **(
            dict(
                performance_mode="auto",
                warmup_mode="server",
                warmup_resolutions=None,
                warmup_steps=1,
                disagg_role="monolithic",
                backend="sglang",
                enable_breakable_cuda_graph=False,
                enable_torch_compile=False,
                enable_cfg_parallel=False,
                batching_max_size=1,
                num_gpus=1,
                dp_size=1,
                ltx2_two_stage_device_mode=None,
                pipeline_class_name=None,
                is_arg_explicitly_set=lambda _name: False,
                pipeline_config=SimpleNamespace(
                    task_type=ModelTaskType.T2V,
                    supports_auto_residency=True,
                    adjust_num_frames=lambda value: value,
                    vae_stride=None,
                    vae_scale_factor=None,
                    vae_config=SimpleNamespace(arch_config=None),
                ),
            )
            | overrides
        )
    )


def _set_cuda_env(monkeypatch, *, is_cuda: bool = True, **env: str) -> None:
    monkeypatch.delenv("SGLANG_DIFFUSION_DISABLE_AUTO_RESIDENCY", raising=False)
    monkeypatch.delenv("SGLANG_CACHE_DIT_ENABLED", raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    # Scope the CUDA patch to auto_tune so lazy imports stay on the real platform.
    monkeypatch.setattr(
        auto_tune_module, "current_platform", SimpleNamespace(is_cuda=lambda: is_cuda)
    )


def _fake_device(
    *, max_allocated_gib: float = 14.0, live_allocated_gib: float = 10.0
) -> SimpleNamespace:
    return SimpleNamespace(
        empty_cache=mock.Mock(),
        synchronize=mock.Mock(),
        max_memory_allocated=lambda: _gib(max_allocated_gib),
        memory_allocated=lambda: _gib(live_allocated_gib),
    )


def _worker(*, governor: RuntimeResidencyGovernor | None = None) -> GPUWorker:
    worker = GPUWorker.__new__(GPUWorker)
    worker.__dict__.update(
        pipeline=SimpleNamespace(modules={}),
        rank=0,
        is_output_rank=True,
        server_args=_args(),
        _auto_residency_warmup_records=[_record(1024, 20.0)],
        _auto_residency_warmup_budget_bytes=_gib(22),
        _runtime_residency=governor or _governor(20.0, budget_gib=22.0),
        _runtime_residency_initialized=True,
        _last_forward_oom=None,
        defer_cache_release=False,
        _cache_release_due=None,
        memory_occupation=None,
    )
    return worker


def _transformer_layerwise_candidate(
    *,
    layers: int,
    residency_mode: str,
    target_weight_gib: float,
    active_delta_gib: float,
    inactive_delta_gib: float,
    present_delta_gib: float | None = None,
    current_placement: bool = False,
    h2d_gib: float = -64.0,
) -> ResidencyTarget:
    present_delta = (
        inactive_delta_gib if present_delta_gib is None else present_delta_gib
    )
    return ResidencyTarget(
        "transformer",
        residency_mode,
        _gib(target_weight_gib),
        _gib(h2d_gib),
        target_layerwise_resident_layers=(layers,),
        active_device_delta_bytes=_gib(active_delta_gib),
        present_device_delta_bytes=_gib(present_delta),
        inactive_device_delta_bytes=_gib(inactive_delta_gib),
        target_residency_mode=LAYERWISE_OFFLOAD,
        current_placement=current_placement,
        target_device_weight_bytes=_gib(target_weight_gib),
    )


def _shrunken_report(**overrides) -> RankResidencyReport:
    candidates = [
        ResidencyTarget(
            "transformer",
            RESIDENT,
            _gib(10),
            0,
            current_placement=True,
            permanent_residency=True,
            target_residency_mode=RESIDENT,
            target_device_weight_bytes=_gib(10),
        ),
        _transformer_layerwise_candidate(
            layers=4,
            residency_mode=RESIDENT,
            target_weight_gib=2,
            active_delta_gib=-8,
            inactive_delta_gib=-8,
        ),
        ResidencyTarget(
            "text_encoder",
            LAYERWISE_OFFLOAD,
            0,
            0,
            target_layerwise_resident_layers=(0,),
            current_placement=True,
            target_residency_mode=LAYERWISE_OFFLOAD,
        ),
    ]
    fields = dict(
        rank=0,
        budget_bytes=_gib(12),
        estimated_peak_bytes=_gib(13),
        target_workload_measured=True,
        estimated_peak_bytes_by_phase={"text": _gib(12), "denoise": _gib(13)},
        active_components_by_phase={"text": ("text_encoder",), "denoise": ()},
        used_components_by_phase={
            "text": ("text_encoder",),
            "denoise": ("transformer",),
        },
        current_device_weight_bytes_by_component={"transformer": _gib(10)},
        current_active_weight_bytes_by_component={
            "transformer": _gib(10),
            "text_encoder": _gib(7),
        },
        peak_allocation_limit_bytes=_gib(13),
        phase_allocation_limit_bytes={"denoise": _gib(13)},
        planning_headroom_correction_bytes=_gib(1),
        candidates=candidates,
    )
    return RankResidencyReport(**(fields | overrides))


def _two_round_demotion_reports() -> tuple[RankResidencyReport, RankResidencyReport]:
    """Startup -> 4 layers (20->14 GiB) -> 0 layers (14->10 GiB) reports."""
    text_current = ResidencyTarget(
        "text_encoder",
        LAYERWISE_OFFLOAD,
        0,
        0,
        target_layerwise_resident_layers=(0,),
        current_placement=True,
        target_residency_mode=LAYERWISE_OFFLOAD,
    )
    common = dict(
        estimated_peak_bytes=_gib(20),
        estimated_peak_bytes_by_phase={"text": _gib(18), "denoise": _gib(20)},
        planning_headroom_correction_bytes=0,
    )
    round1_report = _shrunken_report(
        **common,
        budget_bytes=_gib(16),
        candidates=[
            ResidencyTarget(
                "transformer",
                RESIDENT,
                _gib(10),
                0,
                current_placement=True,
                permanent_residency=True,
                target_residency_mode=RESIDENT,
                target_device_weight_bytes=_gib(10),
            ),
            _transformer_layerwise_candidate(
                layers=4,
                residency_mode=RESIDENT,
                target_weight_gib=4,
                active_delta_gib=-6,
                present_delta_gib=-6,
                inactive_delta_gib=-10,
            ),
            text_current,
        ],
    )
    round2_report = _shrunken_report(
        **common,
        budget_bytes=_gib(12),
        current_device_weight_bytes_by_component={"transformer": _gib(4)},
        candidates=[
            _transformer_layerwise_candidate(
                layers=4,
                residency_mode=LAYERWISE_OFFLOAD,
                target_weight_gib=4,
                active_delta_gib=0,
                inactive_delta_gib=0,
                current_placement=True,
                h2d_gib=0,
            ),
            _transformer_layerwise_candidate(
                layers=0,
                residency_mode=LAYERWISE_OFFLOAD,
                target_weight_gib=0,
                active_delta_gib=-4,
                inactive_delta_gib=0,
                h2d_gib=-32,
            ),
            text_current,
        ],
    )
    return round1_report, round2_report


def _shortfall(
    gov: RuntimeResidencyGovernor,
    shape: WorkloadShape,
    budget_gib: float,
    margin: int = 0,
) -> int:
    return gov.shortfall_bytes(
        shape=shape, budget_bytes=_gib(budget_gib), margin_bytes=margin
    )


def _fits(
    gov: RuntimeResidencyGovernor,
    shape: WorkloadShape,
    budget_gib: float,
    margin: int = 0,
) -> bool:
    return gov.calibrated_placement_fits(
        shape=shape, budget_bytes=_gib(budget_gib), margin_bytes=margin
    )


class TestRuntimeResidencyGovernor:
    def test_failed_allocation_size_is_parsed_from_oom_message(self):
        error = torch.OutOfMemoryError(
            "CUDA out of memory. Tried to allocate 1.50 GiB. GPU 0 has 812.00 MiB free."
        )
        assert failed_allocation_bytes(error) == _gib(1.5)
        assert failed_allocation_bytes("out of memory") == 0

    def test_pre_request_shortfall_uses_only_exact_same_shape_measurement(self):
        gov = _governor(20.0, budget_gib=22.0)
        gov.record_request_peak(shape=SHAPE, peak_allocated_bytes=_gib(18))
        margin = GIB_BYTES // 4

        assert _shortfall(gov, SHAPE, 18.5, margin) == 0
        assert _shortfall(gov, SHAPE, 16.0) == _gib(2)
        # Unseen larger shapes extrapolate past budget yet never demote before OOM.
        assert gov.calibrated_peak_bytes(LARGE_SHAPE) > _gib(22)
        for budget in (22.0, 12.0):
            assert _shortfall(gov, LARGE_SHAPE, budget, margin) == 0

    def test_equal_product_distinct_shapes_do_not_collide(self):
        # 1280*640*9 == 768*384*25 == 7_372_800, but latent sizes differ.
        wide_short = (1280, 640, 9)
        narrow_long = (768, 384, 25)
        gov = _governor(
            records=[_record(768, 16.0, height=384, num_frames=25)], budget_gib=22.0
        )

        gov.record_oom(
            shape=wide_short,
            observed_peak_bytes=_gib(20),
            live_allocated_bytes=_gib(20),
            failed_bytes=_gib(1),
            budget_bytes=_gib(21),
        )
        gov.record_failed_demotion(shape=wide_short, budget_bytes=_gib(18))

        assert _shortfall(gov, wide_short, 18.0) == _gib(3)
        assert _shortfall(gov, narrow_long, 18.0) == 0
        assert _fits(gov, narrow_long, 22.0)
        assert not gov.demotion_known_to_fail(shape=narrow_long, budget_bytes=_gib(18))

    def test_static_placement_trusts_only_measured_warmup_shapes(self):
        # Bounded warmup ran at 512x512; unmeasured 1024x1024 is not trusted.
        static_gov = _governor(12.0, budget_gib=24.0, warmup_side=512)
        assert _fits(static_gov, SMALL_SHAPE, 24.0)
        assert not _fits(static_gov, SHAPE, 24.0)

        static_gov.record_request_peak(shape=SHAPE, peak_allocated_bytes=_gib(18))
        assert _fits(static_gov, SHAPE, 24.0)

    def test_requests_on_lowered_placement_replace_estimate(self):
        gov = _governor(20.0)
        gov.record_round(
            AutoResidencyPlan(), [AppliedResidencyChange("transformer", RESIDENT)]
        )
        assert gov.expected_peak_bytes(SHAPE) is None

        gov.record_request_peak(shape=SHAPE, peak_allocated_bytes=_gib(12))
        assert gov.expected_peak_bytes(SHAPE) == _gib(12)
        assert gov.expected_peak_bytes(SMALL_SHAPE) == _gib(12)

    def test_oom_uses_live_allocation_instead_of_adding_non_overlapping_peak(self):
        gov = _governor(20.0, budget_gib=22.0)
        # Denoise peaked at 18 GiB; later VAE fails allocating 10 GiB with 11 GiB live.
        correction = gov.record_oom(
            shape=SHAPE,
            observed_peak_bytes=_gib(18),
            live_allocated_bytes=_gib(11),
            failed_bytes=_gib(10),
        )
        assert gov.measured_need_bytes(SHAPE) == _gib(21)
        assert correction == _gib(1)

        # Earlier phase peak remains the lower bound when live + failed is smaller.
        gov2 = _governor(20.0, budget_gib=22.0)
        assert (
            gov2.record_oom(
                shape=SHAPE,
                observed_peak_bytes=_gib(18),
                live_allocated_bytes=_gib(5),
                failed_bytes=_gib(2),
            )
            == MIN_OOM_CORRECTION_BYTES
        )
        assert gov2.measured_need_bytes(SHAPE) == _gib(18)

    def test_restore_checks_live_peak_before_warmup_budget_and_recovers_after_oom(self):
        # Live request exceeded warmup budget: must not restore into the 22 GiB budget.
        live_gov = _governor(20.0, budget_gib=22.0)
        live_gov.record_request_peak(shape=SHAPE, peak_allocated_bytes=_gib(24))
        live_gov.record_round(
            AutoResidencyPlan(), [AppliedResidencyChange("transformer", RESIDENT)]
        )
        assert not _fits(live_gov, SHAPE, 22.0)
        assert _fits(live_gov, SHAPE, 26.0)

        # First live request at a warmed shape OOMs under a shrunken 16 GiB budget;
        # retry only populates _measured_peaks, yet recovery still restores at 22 GiB.
        transient_gov = _governor(20.0, budget_gib=22.0)
        transient_gov.record_oom(
            shape=SHAPE,
            observed_peak_bytes=_gib(15),
            live_allocated_bytes=_gib(15),
            failed_bytes=_gib(1),
            budget_bytes=_gib(16),
        )
        transient_gov.record_round(
            AutoResidencyPlan(), [AppliedResidencyChange("transformer", RESIDENT)]
        )
        transient_gov.record_request_peak(shape=SHAPE, peak_allocated_bytes=_gib(12))
        assert not _fits(transient_gov, SHAPE, 16.0)
        assert _fits(transient_gov, SHAPE, 22.0)

        # OOM at the warmup budget itself does not thrash back into 22 GiB,
        # and an unwarmed shape never restores from an OOM lower bound alone.
        tight_gov = _governor(20.0, budget_gib=22.0)
        assert tight_gov.record_oom(
            shape=SHAPE,
            observed_peak_bytes=_gib(21),
            live_allocated_bytes=_gib(21),
            failed_bytes=_gib(1),
            budget_bytes=_gib(22),
        ) == _gib(2)
        assert _shortfall(tight_gov, SHAPE, 21.5) == _gib(0.5)
        assert not _fits(tight_gov, SHAPE, 22.5)
        assert _fits(tight_gov, SHAPE, 24.0)

        tight_gov.record_oom(
            shape=LARGE_SHAPE,
            observed_peak_bytes=_gib(21),
            live_allocated_bytes=_gib(21),
            failed_bytes=_gib(1),
            budget_bytes=_gib(22),
        )
        assert not _fits(tight_gov, LARGE_SHAPE, 200.0)

    def test_demoted_oom_does_not_pollute_startup_restore_evidence(self):
        gov = _governor(20.0, budget_gib=22.0)
        gov.record_request_peak(shape=SHAPE, peak_allocated_bytes=_gib(20))
        gov.record_round(
            AutoResidencyPlan(), [AppliedResidencyChange("transformer", RESIDENT)]
        )

        gov.record_oom(
            shape=SHAPE,
            observed_peak_bytes=_gib(24),
            live_allocated_bytes=_gib(24),
            failed_bytes=_gib(2),
            budget_bytes=_gib(24),
        )
        # Current demoted placement sees the OOM shortfall, while startup evidence stays intact.
        assert _shortfall(gov, SHAPE, 20.0) == _gib(6)
        assert _fits(gov, SHAPE, 22.0)

    def test_restore_hysteresis_requires_two_consecutive_roomy_boundaries(self):
        gov = _governor(20.0, budget_gib=22.0)
        gov.record_round(
            AutoResidencyPlan(), [AppliedResidencyChange("transformer", RESIDENT)]
        )
        tight = dict(shape=SHAPE, budget_bytes=_gib(20.5), margin_bytes=0)
        roomy = dict(shape=SHAPE, budget_bytes=_gib(24), margin_bytes=0)

        assert [
            gov.should_restore(**args) for args in (tight, roomy, tight, roomy, roomy)
        ] == [False, False, False, False, True]
        gov.pop_round()
        assert not gov.demoted and not gov.should_restore(**roomy)


class TestShrunkenBudgetPlanning:
    def test_prepare_runtime_report_enforces_measured_budget_and_solves_demotion(self):
        prepared = prepare_runtime_report(
            _shrunken_report(),
            calibrated_residents=frozenset({"transformer"}),
            correction_bytes=0,
        )
        assert (
            prepared.enforce_measured_budget and not prepared.require_feasible_placement
        )
        assert prepared.peak_allocation_limit_bytes is None
        assert prepared.phase_allocation_limit_bytes == {}
        assert prepared.active_components_by_phase == {
            "text": ("text_encoder", "transformer"),
            "denoise": ("transformer",),
        }

        plan = plan_auto_residency(reports=[prepared])
        assert plan.skip_reason is None
        assert [c.option_key() for c in plan.changes] == [
            "transformer:stage:layers=4:pins="
        ]

    def test_prepare_runtime_report_feeds_measured_deficit_past_low_warmup_peak(self):
        # Warmup peaked at 12 GiB while live serving needed 20 GiB on an 18 GiB budget.
        report = _shrunken_report(
            budget_bytes=_gib(18),
            estimated_peak_bytes=_gib(12),
            estimated_peak_bytes_by_phase={"text": _gib(10), "denoise": _gib(12)},
            planning_headroom_correction_bytes=0,
        )
        prepared = prepare_runtime_report(
            report,
            calibrated_residents=frozenset({"transformer"}),
            required_savings_bytes=_gib(2.25),
        )
        plan = plan_auto_residency(reports=[prepared])
        assert plan.skip_reason is None
        assert [c.option_key() for c in plan.changes] == [
            "transformer:stage:layers=4:pins="
        ]
        assert plan_peak_vram_savings_bytes(prepared, plan) >= _gib(2.25)

    def test_prepare_runtime_report_rebases_phase_peaks_for_second_demotion(self):
        round1_report, round2_report = _two_round_demotion_reports()
        round1_change = round1_report.candidates[1]
        round1 = RuntimeRound(
            plan=AutoResidencyPlan(changes=[round1_change]),
            applied=[AppliedResidencyChange("transformer", RESIDENT)],
        )
        rebased = prepare_runtime_report(
            round2_report,
            calibrated_residents=frozenset({"transformer"}),
            applied_rounds=[round1],
        )
        assert rebased.estimated_peak_bytes_by_phase == {
            "text": _gib(8),
            "denoise": _gib(14),
        }
        assert rebased.estimated_peak_bytes == _gib(14)
        assert rebased.active_components_by_phase == {
            "text": ("text_encoder",),
            "denoise": ("transformer",),
        }

        plan = plan_auto_residency(reports=[rebased])
        assert plan.skip_reason is None
        assert [c.option_key() for c in plan.changes] == [
            "transformer:stage:layers=0:pins="
        ]
        assert plan_peak_vram_savings_bytes(rebased, plan) == _gib(4)


class TestRuntimeResidencyEligibility:
    def test_route_a_gate_enables_single_gpu_replica_without_startup_calibration(
        self, monkeypatch
    ):
        _set_cuda_env(monkeypatch)
        single = _args(num_gpus=1, dp_size=1)
        assert (
            auto_residency_args_skip_reason(single) == "residency planner not available"
        )
        assert runtime_residency_args_skip_reason(single) is None
        assert runtime_residency_args_skip_reason(_args(num_gpus=2, dp_size=2)) is None
        assert (
            runtime_residency_args_skip_reason(_args(num_gpus=2, dp_size=1))
            == "requires a single-GPU replica"
        )

    def test_runtime_gate_reuses_shared_exclusions(self, monkeypatch):
        cases = (
            ({}, {"SGLANG_DIFFUSION_DISABLE_AUTO_RESIDENCY": "1"}, True, "DISABLE"),
            ({"performance_mode": "speed"}, {}, True, "performance_mode=speed"),
            ({"warmup_mode": "request"}, {}, True, "server warmup"),
            ({"disagg_role": "denoiser"}, {}, True, "server warmup"),
            ({"backend": "diffusers"}, {}, True, "diffusers"),
            ({"enable_breakable_cuda_graph": True}, {}, True, "CUDA graph"),
            ({"enable_torch_compile": True}, {}, True, "stripped memory layout"),
            ({"batching_max_size": 4}, {}, True, "batching"),
            ({}, {"SGLANG_CACHE_DIT_ENABLED": "true"}, True, "cache-dit"),
            ({"pipeline_class_name": "LTX2TwoStagePipeline"}, {}, True, "LTX-2"),
            ({}, {}, False, "requires CUDA"),
        )
        for overrides, env, is_cuda, expected in cases:
            _set_cuda_env(monkeypatch, is_cuda=is_cuda, **env)
            reason = runtime_residency_args_skip_reason(_args(**overrides))
            assert reason is not None and expected in reason

    @pytest.mark.parametrize("num_gpus, expect_metrics", [(1, True), (2, False)])
    def test_warmup_collects_runtime_metrics_only_for_single_gpu_auto(
        self, monkeypatch, num_gpus, expect_metrics
    ):
        _set_cuda_env(monkeypatch)
        monkeypatch.setattr(
            "sglang.multimodal_gen.runtime.warmup.request_builder.get_model_sampling_defaults",
            lambda _args: SamplingParams(
                width=1280,
                height=720,
                num_frames=81,
                num_inference_steps=35,
                adjust_frames=False,
                supported_resolutions=[(1280, 720), (832, 480)],
            ),
        )
        (req,) = build_warmup_reqs(
            _args(num_gpus=num_gpus, dp_size=1),
            warmup_resolutions=None,
            server_based_warmup=True,
        )
        assert not req.extra.get("auto_residency_full_shape_probe")
        assert req.num_inference_steps == SERVER_WARMUP_VIDEO_STEPS
        assert req.metrics.auto_residency_calibration is expect_metrics
        assert req.metrics.suppress_stage_breakdown is (not expect_metrics)


class TestRuntimeResidencyWorker:
    @staticmethod
    def _patch_device(
        monkeypatch,
        *,
        max_allocated_gib: float = 14.0,
        live_allocated_gib: float = 10.0,
    ):
        device = _fake_device(
            max_allocated_gib=max_allocated_gib,
            live_allocated_gib=live_allocated_gib,
        )
        monkeypatch.setattr(torch, "get_device_module", lambda: device)
        monkeypatch.setattr(gw.request_gc, "collect_after_warmup", lambda: None)
        return device

    def test_worker_activates_from_warmup_records_only_on_single_gpu_replica(
        self, monkeypatch
    ):
        _set_cuda_env(monkeypatch)
        monkeypatch.setattr(gw, "peek_global_component_residency_manager", lambda: None)
        # Calibration must not resolve the default workload unused on this path.
        resolve_mock = mock.Mock(side_effect=AssertionError("unexpected resolve"))
        monkeypatch.setattr(gw, "resolve_default_workload", resolve_mock)

        for ws, expected in ((2, False), (1, True)):
            w = _worker(governor=RuntimeResidencyGovernor())
            w._runtime_residency_initialized = False
            w.pipeline = SimpleNamespace(modules={"transformer": torch.nn.Linear(2, 2)})
            w.server_args.residency_mode = lambda _n: RESIDENT
            monkeypatch.setattr(
                gw, "get_replica_group", lambda s=ws: SimpleNamespace(world_size=s)
            )
            assert w._runtime_residency_active() is expected
            if expected:
                assert w._runtime_residency.calibrated_budget_bytes == _gib(22)
                assert w._runtime_residency.calibrated_residents == frozenset(
                    {"transformer"}
                )
        resolve_mock.assert_not_called()

    @pytest.mark.parametrize("demote_ok", [True, False])
    def test_forward_oom_retries_clean_req_only_when_demotion_succeeds(
        self, monkeypatch, demote_ok
    ):
        w = _worker()
        w._adapt_runtime_residency = mock.Mock()
        seen = []

        def forward(req, **kwargs):
            seen.append((req, kwargs["retry_on_oom"], dict(req.extra)))
            req.extra["mutated_by_stage"] = True
            req.latents = object()
            if len(seen) == 1:
                w._last_forward_oom = ForwardOOM(_gib(1), _gib(21), _gib(21), "tb")
                return OutputBatch(error="CUDA out of memory")
            w._last_forward_oom = None
            return OutputBatch(output="frames")

        w._execute_single_forward = mock.Mock(side_effect=forward)
        w._demote_after_oom = mock.Mock(return_value=demote_ok)
        self._patch_device(monkeypatch, max_allocated_gib=14.0)

        req = _req(extra={"seed": 3})
        result = w.execute_forward([req])

        if not demote_ok:
            assert result.error == "CUDA out of memory" and len(seen) == 1
            return
        assert result.output == "frames"
        assert [retry for _, retry, _ in seen] == [True, True]
        retried, _, extra_at_retry = seen[1]
        assert (
            retried is req
            and extra_at_retry == {"seed": 3}
            and retried.request_id == "r0"
        )
        assert w._runtime_residency.expected_peak_bytes(SHAPE) == _gib(14)

    @pytest.mark.parametrize(
        "pre_dims, oom_dims, expected_shape",
        [
            # Progressive denoising shrinks req.width/height before OOM.
            ((1024, 1024), (512, 512), (1024, 1024, 1)),
            # Image-edit req without pre-forward dims falls back to resolved dims.
            ((None, None), (1024, 768), (1024, 768, 1)),
        ],
    )
    def test_oom_retry_uses_pre_forward_dimensions_over_progressive_mutation(
        self, monkeypatch, pre_dims, oom_dims, expected_shape
    ):
        self._patch_device(monkeypatch, max_allocated_gib=14.0)
        w = _worker()
        w._adapt_runtime_residency = mock.Mock()
        demote_calls = []

        def forward(req, **kwargs):
            if not demote_calls:
                req.width, req.height = oom_dims
                w._last_forward_oom = ForwardOOM(_gib(1), _gib(18), _gib(18), "tb")
                return OutputBatch(error="CUDA out of memory")
            w._last_forward_oom = None
            return OutputBatch(output="frames")

        w._execute_single_forward = mock.Mock(side_effect=forward)
        w._demote_after_oom = mock.Mock(
            side_effect=lambda **kw: demote_calls.append(kw) or True
        )
        result = w.execute_forward(
            [_req(width=pre_dims[0], height=pre_dims[1], num_frames=1)]
        )
        assert result.output == "frames"
        assert demote_calls[0]["shape"] == expected_shape
        assert (
            demote_calls[0]["workload"].width,
            demote_calls[0]["workload"].height,
        ) == expected_shape[:2]

    def test_adapt_skips_roomy_and_unseen_shapes_and_backs_off_failed_demotion(
        self, monkeypatch
    ):
        w = _worker()
        w._runtime_residency.record_request_peak(
            shape=SHAPE, peak_allocated_bytes=_gib(20)
        )
        demotions = []
        w._demote_runtime_residency = lambda **kw: demotions.append(kw) or False
        default_wl = DefaultWorkload(1024, 1024, 1, 8)
        monkeypatch.setattr(gw, "resolve_default_workload", lambda _a: default_wl)

        # Sufficient VRAM and unseen larger shapes never trigger pre-request demotion.
        w._auto_residency_budget_bytes = lambda: _gib(22)
        w._adapt_runtime_residency(_req())
        w._auto_residency_budget_bytes = lambda: _gib(16)
        w._adapt_runtime_residency(_req(width=2048, height=2048))
        assert demotions == []

        # Measured shape: fails at 16, backs off at 16.5 and 12, retries at 18.
        budgets = iter((16.0, 16.5, 12.0, 18.0))
        w._auto_residency_budget_bytes = lambda: _gib(next(budgets))
        for _ in range(4):
            w._adapt_runtime_residency(_req())
        assert len(demotions) == 2
        assert all(c["correction_bytes"] == 0 for c in demotions)
        assert [c["required_savings_bytes"] for c in demotions] == [
            _gib(4.25),
            _gib(2.25),
        ]

    def test_restore_rolls_back_newest_first_and_reapplies_on_failure(
        self, monkeypatch
    ):
        w = _worker()
        w._auto_residency_modules = lambda: {}
        invalidated = []
        w._invalidate_component_strategies = invalidated.append
        self._patch_device(monkeypatch)

        first = [AppliedResidencyChange("text_encoder", COMPONENT_OFFLOAD)]
        second = [AppliedResidencyChange("transformer", COMPONENT_OFFLOAD)]
        w._runtime_residency.record_round(AutoResidencyPlan(), first)
        w._runtime_residency.record_round(AutoResidencyPlan(), second)

        rolled_back = []
        monkeypatch.setattr(
            gw,
            "rollback_residency_changes",
            lambda *, applied, **_: rolled_back.append(applied),
        )
        w._restore_runtime_residency(_gib(30))
        assert rolled_back == [second, first] and not w._runtime_residency.demoted
        assert invalidated == [["transformer"], ["text_encoder"]]

        plan = AutoResidencyPlan()
        w._runtime_residency.record_round(plan, second)
        reapplied = []
        monkeypatch.setattr(
            gw,
            "rollback_residency_changes",
            mock.Mock(side_effect=torch.OutOfMemoryError("CUDA out of memory")),
        )
        monkeypatch.setattr(
            gw, "apply_residency_changes", lambda *, plan, **_: reapplied.append(plan)
        )
        w._restore_runtime_residency(_gib(30))
        assert reapplied == [plan] and w._runtime_residency.rounds[0].applied == second

    def test_idle_cache_release_polls_while_tight_and_restores_when_free(
        self, monkeypatch
    ):
        w = _worker()
        w._runtime_residency.record_round(
            AutoResidencyPlan(),
            [AppliedResidencyChange("transformer", COMPONENT_OFFLOAD)],
        )
        w._runtime_residency.record_request_peak(
            shape=SHAPE, peak_allocated_bytes=_gib(12)
        )
        budgets = iter((_gib(18), _gib(24)))
        w._auto_residency_budget_bytes = lambda: next(budgets)
        restored = []
        w._restore_runtime_residency = lambda b: (
            w._runtime_residency.pop_round(),
            restored.append(b),
        )
        self._patch_device(monkeypatch)
        monkeypatch.setattr(gw.time, "monotonic", lambda: 100.0)

        w._cache_release_due = 0.0
        w.release_cache_if_idle()
        assert restored == [] and w._cache_release_due == 100.0 + RESTORE_POLL_S

        w._cache_release_due = 0.0
        w.release_cache_if_idle()
        assert restored == [_gib(24)]
        assert not w._runtime_residency.demoted and w._cache_release_due is None

    def test_demote_verifies_vram_savings_records_round_and_exits_on_rollback_error(
        self, monkeypatch
    ):
        w = _worker()
        w.defer_cache_release = True
        w._auto_residency_modules = lambda: {}
        invalidated = []
        w._invalidate_component_strategies = invalidated.append
        w._build_auto_residency_report = lambda **_: _shrunken_report()
        change = _transformer_layerwise_candidate(
            layers=4,
            residency_mode=RESIDENT,
            target_weight_gib=2,
            active_delta_gib=-8,
            inactive_delta_gib=-8,
        )
        insufficient_plan = AutoResidencyPlan(
            changes=[change],
            resource_delta_bytes={
                "gpu:rank0:text": -_gib(1),
                "gpu:rank0:denoise": -_gib(1),
            },
        )
        sufficient_plan = AutoResidencyPlan(
            changes=[change],
            resource_delta_bytes={
                "gpu:rank0:text": -_gib(8),
                "gpu:rank0:denoise": -_gib(8),
            },
        )
        applied = [AppliedResidencyChange("transformer", RESIDENT)]
        device = self._patch_device(monkeypatch)
        seen = []
        monkeypatch.setattr(gw.time, "monotonic", lambda: 200.0)
        apply_mock = mock.Mock(return_value=applied)
        monkeypatch.setattr(gw, "apply_residency_changes", apply_mock)

        wl = DefaultWorkload(1024, 1024, 1, 8)
        # Rejects a plan that frees less than the required VRAM deficit.
        monkeypatch.setattr(
            gw, "plan_auto_residency", lambda *, reports: insufficient_plan
        )
        assert not w._demote_runtime_residency(
            workload=wl,
            correction_bytes=0,
            required_savings_bytes=_gib(2.25),
            reason="t",
        )
        apply_mock.assert_not_called()
        assert not w._runtime_residency.demoted

        # Applies a plan that meets the savings threshold and records the round.
        monkeypatch.setattr(
            gw,
            "plan_auto_residency",
            lambda *, reports: (seen.extend(reports), sufficient_plan)[1],
        )
        assert w._demote_runtime_residency(
            workload=wl,
            correction_bytes=_gib(2),
            required_savings_bytes=_gib(2.25),
            reason="t",
        )
        assert seen[0].enforce_measured_budget
        assert seen[0].peak_allocation_limit_bytes is None
        assert seen[0].planning_headroom_correction_bytes == _gib(3)
        assert invalidated == [["transformer"]]
        assert w._runtime_residency.rounds[0].applied == applied
        assert w._cache_release_due == 200.0 + RESTORE_POLL_S
        assert device.synchronize.call_count == 2 and device.empty_cache.call_count == 1

        monkeypatch.setattr(
            gw,
            "apply_residency_changes",
            mock.Mock(side_effect=AutoResidencyRollbackError("mixed placement")),
        )
        with pytest.raises(gw._FatalDeviceError):
            w._demote_runtime_residency(workload=wl, correction_bytes=0, reason="t")

    def test_worker_second_demotion_rebases_against_recorded_round(self, monkeypatch):
        gov = _governor(20.0, budget_gib=22.0)
        gov.calibrated_residents = frozenset({"transformer"})
        w = _worker(governor=gov)
        w._auto_residency_modules = lambda: {}
        w._invalidate_component_strategies = mock.Mock()
        self._patch_device(monkeypatch)

        reports = iter(_two_round_demotion_reports())
        w._build_auto_residency_report = lambda **_: next(reports)
        monkeypatch.setattr(
            gw,
            "apply_residency_changes",
            lambda *, plan, **_: [
                AppliedResidencyChange(c.component_name, c.residency_mode)
                for c in plan.changes
            ],
        )

        wl = DefaultWorkload(1024, 1024, 1, 8)
        assert w._demote_runtime_residency(
            workload=wl, correction_bytes=0, required_savings_bytes=_gib(4), reason="r1"
        )
        assert w._demote_runtime_residency(
            workload=wl, correction_bytes=0, required_savings_bytes=_gib(2), reason="r2"
        )
        assert [[c.option_key() for c in r.plan.changes] for r in gov.rounds] == [
            ["transformer:stage:layers=4:pins="],
            ["transformer:stage:layers=0:pins="],
        ]
