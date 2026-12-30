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
    RuntimeResidencyGovernor,
    failed_allocation_bytes,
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

UNITS = 1024 * 1024
SMALL_UNITS = 512 * 512


def _gib(value: float) -> int:
    return int(value * GIB_BYTES)


class _Req(SimpleNamespace):
    pass


def _record(
    side: int = 1024, peak_gib: float = 20.0, *, succeeded: bool = True
) -> WarmupMemoryRecord:
    return WarmupMemoryRecord(
        width=side,
        height=side,
        num_frames=1,
        baseline_allocated_bytes=_gib(8),
        peak_allocated_bytes=_gib(peak_gib),
        succeeded=succeeded,
    )


def _governor(
    peak_gib: float = 20.0,
    *,
    budget_gib: float = 22.0,
    warmup_side: int = 1024,
    default_units: int | None = UNITS,
    placement_calibrated: bool = False,
) -> RuntimeResidencyGovernor:
    gov = RuntimeResidencyGovernor()
    gov.calibrate(
        [_record(warmup_side, peak_gib)],
        constant_weight_bytes=_gib(8),
        budget_bytes=_gib(budget_gib),
        default_units=default_units,
        placement_calibrated=placement_calibrated,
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


def _fake_device(*, max_allocated_gib: float = 14.0) -> SimpleNamespace:
    return SimpleNamespace(
        empty_cache=mock.Mock(),
        synchronize=mock.Mock(),
        max_memory_allocated=lambda: _gib(max_allocated_gib),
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
        ResidencyTarget(
            "transformer",
            RESIDENT,
            _gib(2),
            -_gib(64),
            target_layerwise_resident_layers=(4,),
            active_device_delta_bytes=-_gib(8),
            present_device_delta_bytes=-_gib(8),
            inactive_device_delta_bytes=-_gib(8),
            target_residency_mode=LAYERWISE_OFFLOAD,
            target_device_weight_bytes=_gib(2),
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


def _shortfall(
    gov: RuntimeResidencyGovernor, units: int, budget_gib: float, margin: int = 0
) -> int:
    return gov.shortfall_bytes(
        units=units, budget_bytes=_gib(budget_gib), margin_bytes=margin
    )


def _fits(
    gov: RuntimeResidencyGovernor, units: int, budget_gib: float, margin: int = 0
) -> bool:
    return gov.calibrated_placement_fits(
        units=units, budget_bytes=_gib(budget_gib), margin_bytes=margin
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
        gov.record_request_peak(units=UNITS, peak_allocated_bytes=_gib(18))
        margin = GIB_BYTES // 4

        assert _shortfall(gov, UNITS, 18.5, margin) == 0
        assert _shortfall(gov, UNITS, 16.0) == _gib(2)
        # Unseen larger shapes extrapolate past budget yet never demote before OOM.
        assert gov.calibrated_peak_bytes(4 * UNITS) > _gib(22)
        for budget in (22.0, 12.0):
            assert _shortfall(gov, 4 * UNITS, budget, margin) == 0

    def test_static_placement_trusts_only_measured_warmup_shapes(self):
        # Bounded warmup ran at 512x512; unmeasured default 1024x1024 is not trusted.
        static_gov = _governor(
            12.0, budget_gib=24.0, warmup_side=512, default_units=UNITS
        )
        assert _fits(static_gov, SMALL_UNITS, 24.0)
        assert not _fits(static_gov, UNITS, 24.0)

        static_gov.record_request_peak(units=UNITS, peak_allocated_bytes=_gib(18))
        assert _fits(static_gov, UNITS, 24.0)

        cal_gov = _governor(
            12.0,
            budget_gib=24.0,
            warmup_side=512,
            default_units=UNITS,
            placement_calibrated=True,
        )
        assert _fits(cal_gov, UNITS, 24.0)

    def test_requests_on_lowered_placement_replace_estimate(self):
        gov = _governor(20.0)
        gov.record_round(
            AutoResidencyPlan(), [AppliedResidencyChange("transformer", RESIDENT)]
        )
        assert gov.expected_peak_bytes(UNITS) is None

        gov.record_request_peak(units=UNITS, peak_allocated_bytes=_gib(12))
        assert gov.expected_peak_bytes(UNITS) == _gib(12)
        assert gov.expected_peak_bytes(SMALL_UNITS) == _gib(12)

    def test_oom_correction_and_restore_gates(self):
        gov = _governor(20.0, budget_gib=22.0)
        assert gov.record_oom(
            units=UNITS, observed_peak_bytes=_gib(21), failed_bytes=_gib(1)
        ) == _gib(2)
        assert (
            _governor(20.0).record_oom(
                units=UNITS, observed_peak_bytes=0, failed_bytes=0
            )
            == MIN_OOM_CORRECTION_BYTES
        )

        # OOM lower bound triggers same-shape shortfall, never restores on its own.
        assert _shortfall(gov, UNITS, 21.5) == _gib(0.5)
        assert not _fits(gov, UNITS, 30.0)

        # With a completed peak too, restore requires 5% headroom above the OOM bound.
        gov.record_request_peak(units=UNITS, peak_allocated_bytes=_gib(20))
        assert not _fits(gov, UNITS, 22.5)
        assert _fits(gov, UNITS, 24.0)
        assert not _fits(gov, 4 * UNITS, 200.0)

    def test_restore_hysteresis_requires_two_consecutive_roomy_boundaries(self):
        gov = _governor(20.0, budget_gib=22.0)
        gov.record_round(
            AutoResidencyPlan(), [AppliedResidencyChange("transformer", RESIDENT)]
        )
        tight = dict(units=UNITS, budget_bytes=_gib(20.5), margin_bytes=0)
        roomy = dict(units=UNITS, budget_bytes=_gib(24), margin_bytes=0)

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
    def _patch_device(monkeypatch, *, max_allocated_gib: float = 14.0):
        device = _fake_device(max_allocated_gib=max_allocated_gib)
        monkeypatch.setattr(torch, "get_device_module", lambda: device)
        monkeypatch.setattr(gw.request_gc, "collect_after_warmup", lambda: None)
        return device

    def test_worker_activates_from_warmup_records_only_on_single_gpu_replica(
        self, monkeypatch
    ):
        _set_cuda_env(monkeypatch)
        wl = DefaultWorkload(1024, 1024, 1, 8)
        monkeypatch.setattr(gw, "resolve_default_workload", lambda _a: wl)
        monkeypatch.setattr(gw, "peek_global_component_residency_manager", lambda: None)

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
                w._last_forward_oom = (_gib(1), _gib(21), "tb")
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
        assert w._runtime_residency.expected_peak_bytes(UNITS) == _gib(14)

    def test_adapt_skips_roomy_and_unseen_shapes_and_backs_off_failed_demotion(
        self, monkeypatch
    ):
        w = _worker()
        w._runtime_residency.record_request_peak(
            units=UNITS, peak_allocated_bytes=_gib(20)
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
        assert len(demotions) == 2 and all(
            c["correction_bytes"] == 0 for c in demotions
        )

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
            units=UNITS, peak_allocated_bytes=_gib(12)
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

    def test_demote_applies_plan_records_round_and_exits_on_rollback_error(
        self, monkeypatch
    ):
        w = _worker()
        w.defer_cache_release = True
        w._auto_residency_modules = lambda: {}
        invalidated = []
        w._invalidate_component_strategies = invalidated.append
        w._build_auto_residency_report = lambda **_: _shrunken_report()
        change = ResidencyTarget(
            "text_encoder",
            COMPONENT_OFFLOAD,
            0,
            0,
            target_residency_mode=COMPONENT_OFFLOAD,
        )
        plan = AutoResidencyPlan(changes=[change])
        applied = [AppliedResidencyChange("text_encoder", COMPONENT_OFFLOAD)]
        device = self._patch_device(monkeypatch)
        seen = []
        monkeypatch.setattr(gw.time, "monotonic", lambda: 200.0)
        monkeypatch.setattr(
            gw,
            "plan_auto_residency",
            lambda *, reports: (seen.extend(reports), plan)[1],
        )
        monkeypatch.setattr(gw, "apply_residency_changes", lambda **_: applied)

        wl = DefaultWorkload(1024, 1024, 1, 8)
        assert w._demote_runtime_residency(
            workload=wl, correction_bytes=_gib(2), reason="t"
        )
        assert seen[0].enforce_measured_budget
        assert seen[0].peak_allocation_limit_bytes is None
        assert seen[0].planning_headroom_correction_bytes == _gib(3)
        assert invalidated == [["text_encoder"]]
        assert w._runtime_residency.rounds[0].applied == applied
        assert w._cache_release_due == 200.0 + RESTORE_POLL_S
        assert device.synchronize.call_count == 1 and device.empty_cache.call_count == 1

        monkeypatch.setattr(
            gw,
            "apply_residency_changes",
            mock.Mock(side_effect=AutoResidencyRollbackError("mixed placement")),
        )
        with pytest.raises(gw._FatalDeviceError):
            w._demote_runtime_residency(workload=wl, correction_bytes=0, reason="t")
