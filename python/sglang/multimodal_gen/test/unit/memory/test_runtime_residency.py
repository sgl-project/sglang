# SPDX-License-Identifier: Apache-2.0
"""Invariants for single-GPU runtime residency adaptation and OOM fallback."""

from __future__ import annotations

from contextlib import nullcontext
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
    RESTORE_POLL_S,
    ForwardOOM,
    RuntimeResidencyGovernor,
    RuntimeRound,
    WorkloadShape,
    failed_allocation_bytes,
    matching_stage_phases,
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
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.workload import (
    estimate_default_workload_peak_bytes,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch
from sglang.multimodal_gen.runtime.pipelines_core.stages.progressive_resolution.denoising import (
    ProgressiveDenoisingStage,
)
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
    def log(self, **_kwargs) -> None:
        pass


def _record(
    side: int = 1024,
    peak_gib: float = 20.0,
    *,
    height: int | None = None,
    num_frames: int = 1,
    baseline_gib: float = 8.0,
    succeeded: bool = True,
    phase_peaks: dict[str, int] | None = None,
    phase_active: dict[str, tuple[str, ...]] | None = None,
    phase_used: dict[str, tuple[str, ...]] | None = None,
) -> WarmupMemoryRecord:
    return WarmupMemoryRecord(
        width=side,
        height=side if height is None else height,
        num_frames=num_frames,
        baseline_allocated_bytes=_gib(baseline_gib),
        peak_allocated_bytes=_gib(peak_gib),
        succeeded=succeeded,
        phase_peak_allocated_bytes=phase_peaks or {},
        phase_active_components=phase_active or {},
        phase_used_components=phase_used or {},
    )


def _governor(
    peak_gib: float = 20.0,
    *,
    budget_gib: float = 22.0,
    warmup_side: int = 1024,
    records: list[WarmupMemoryRecord] | None = None,
    component_weights: dict[str, int] | None = None,
    residents: frozenset[str] = frozenset(),
) -> RuntimeResidencyGovernor:
    gov = RuntimeResidencyGovernor()
    gov.calibrate(
        records if records is not None else [_record(warmup_side, peak_gib)],
        budget_bytes=_gib(budget_gib),
        component_weights=component_weights,
        residents=residents,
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
                metrics=None,
                trace_ctx=None,
                suppress_logs=True,
                return_raw_frames=False,
                return_file_paths_only=False,
                save_output=False,
                return_image_bytes=False,
                perf_dump_path=None,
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
                node_rank=0,
                node_local_gpu_worker_count=1,
                ltx2_two_stage_device_mode=None,
                pipeline_class_name=None,
                is_arg_explicitly_set=lambda _name: False,
                host_pin_budget=lambda: SimpleNamespace(planning_capacity_bytes=0),
                pipeline_config=SimpleNamespace(
                    task_type=ModelTaskType.T2V,
                    supports_auto_residency=True,
                    adjust_num_frames=lambda value: value,
                    vae_stride=None,
                    vae_scale_factor=8,
                    vae_config=SimpleNamespace(
                        arch_config=SimpleNamespace(vae_scale_factor=8)
                    ),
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
    *,
    max_allocated_gib: float = 14.0,
    live_allocated_gib: float = 10.0,
    free_gib: float = 20.0,
    reserved_gib: float = 2.0,
) -> SimpleNamespace:
    return SimpleNamespace(
        empty_cache=mock.Mock(),
        synchronize=mock.Mock(),
        reset_peak_memory_stats=mock.Mock(),
        max_memory_allocated=lambda: _gib(max_allocated_gib),
        memory_allocated=lambda: _gib(live_allocated_gib),
        memory_reserved=lambda: _gib(reserved_gib),
        mem_get_info=lambda: (_gib(free_gib), _gib(24.0)),
    )


def _worker(*, governor: RuntimeResidencyGovernor | None = None) -> GPUWorker:
    worker = GPUWorker.__new__(GPUWorker)
    worker.__dict__.update(
        pipeline=SimpleNamespace(
            modules={}, stages=[], component_residency_strategies={}
        ),
        rank=0,
        is_output_rank=True,
        server_args=_args(),
        _auto_residency_warmup_records=[_record(1024, 20.0)],
        _auto_residency_last_round_records=[],
        _auto_residency_warmup_budget_bytes=_gib(22),
        _auto_residency_reference_request_duration_ns=None,
        _auto_residency_reference_stage_duration_ns={},
        _auto_residency_reference_component_stages={},
        _auto_residency_repeated_components=set(),
        _runtime_residency=governor or _governor(20.0, budget_gib=22.0),
        _runtime_residency_initialized=True,
        _last_forward_oom=None,
        _deferred_finalize=None,
        _realtime_sessions=SimpleNamespace(attach=lambda _req: None),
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
        estimated_peak_bytes_by_phase={"text": _gib(14), "denoise": _gib(20)},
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
        extrapolated = estimate_default_workload_peak_bytes(
            records=gov.records,
            target_units=LARGE_SHAPE[0] * LARGE_SHAPE[1],
            constant_weight_bytes=_gib(8),
        )
        assert extrapolated is not None and extrapolated > _gib(22)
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

    def test_oom_uses_live_allocation_instead_of_adding_non_overlapping_peak(self):
        gov = _governor(20.0, budget_gib=22.0)
        # Denoise peaked at 18 GiB; later VAE fails allocating 10 GiB with 11 GiB live.
        needed = gov.record_oom(
            shape=SHAPE,
            observed_peak_bytes=_gib(18),
            live_allocated_bytes=_gib(11),
            failed_bytes=_gib(10),
        )
        assert needed == _gib(21) and gov.measured_need_bytes(SHAPE) == _gib(21)

        # Earlier phase peak remains the lower bound when live + failed is smaller.
        gov2 = _governor(20.0, budget_gib=22.0)
        needed2 = gov2.record_oom(
            shape=SHAPE,
            observed_peak_bytes=_gib(18),
            live_allocated_bytes=_gib(5),
            failed_bytes=_gib(2),
        )
        assert needed2 == _gib(18) and gov2.measured_need_bytes(SHAPE) == _gib(18)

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
        ) == _gib(22)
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
            measured_need_bytes=_gib(20),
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

    def test_round_replay_shares_planner_full_weight_transition_accounting(self):
        # Component offload -> layerwise offload must materialize full weights
        # during an unmeasured full-weight transition phase (e.g. LoRA merge).
        change = _transformer_layerwise_candidate(
            layers=0,
            residency_mode=COMPONENT_OFFLOAD,
            target_weight_gib=2,
            active_delta_gib=-8,
            inactive_delta_gib=0,
        )
        report = _shrunken_report(
            budget_bytes=_gib(24),
            estimated_peak_bytes=_gib(10),
            estimated_peak_bytes_by_phase={"lora_merge": _gib(4), "denoise": _gib(10)},
            active_components_by_phase={"lora_merge": (), "denoise": ()},
            used_components_by_phase={
                "lora_merge": (),
                "denoise": ("transformer",),
            },
            full_weight_transition_components_by_phase={"lora_merge": ("transformer",)},
            current_active_weight_bytes_by_component={"transformer": _gib(10)},
            planning_headroom_correction_bytes=0,
        )
        rebased = prepare_runtime_report(
            report,
            calibrated_residents=frozenset(),
            applied_rounds=[
                RuntimeRound(
                    plan=AutoResidencyPlan(changes=[change]),
                    applied=[AppliedResidencyChange("transformer", COMPONENT_OFFLOAD)],
                )
            ],
        )
        assert rebased.estimated_peak_bytes_by_phase["lora_merge"] == _gib(14)

    def test_stage_scoped_oom_offloads_dit_without_requiring_denoise_to_shrink(self):
        # Denoise is the warmup peak (18 GiB), while a long prompt OOMs at 21 GiB
        # in text encoding on a 20 GiB budget; offloading the DiT between uses
        # fixes text encoding without changing denoise.
        text_phase = "1:text_encoding_stage:use:text_encoder"
        denoise_phase = "2:denoising_stage:use:transformer"
        report = _shrunken_report(
            budget_bytes=_gib(20),
            estimated_peak_bytes=_gib(18),
            estimated_peak_bytes_by_phase={
                text_phase: _gib(10),
                denoise_phase: _gib(18),
            },
            active_components_by_phase={
                text_phase: ("text_encoder",),
                denoise_phase: (),
            },
            used_components_by_phase={
                text_phase: ("text_encoder",),
                denoise_phase: ("transformer",),
            },
            planning_headroom_correction_bytes=0,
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
                ResidencyTarget(
                    "transformer",
                    RESIDENT,
                    0,
                    -_gib(10),
                    active_device_delta_bytes=0,
                    present_device_delta_bytes=-_gib(10),
                    inactive_device_delta_bytes=-_gib(10),
                    target_residency_mode=COMPONENT_OFFLOAD,
                    target_device_weight_bytes=0,
                ),
                ResidencyTarget(
                    "text_encoder",
                    COMPONENT_OFFLOAD,
                    0,
                    0,
                    current_placement=True,
                    target_residency_mode=COMPONENT_OFFLOAD,
                ),
            ],
        )
        constrained = matching_stage_phases(
            report.estimated_peak_bytes_by_phase,
            stage_index=1,
            stage_name="text_encoding_stage",
        )
        assert constrained == frozenset({text_phase})
        prepared = prepare_runtime_report(
            report,
            calibrated_residents=frozenset({"transformer"}),
            measured_need_bytes=_gib(21),
            required_savings_bytes=_gib(1.25),
            constrained_phases=constrained,
        )
        assert prepared.estimated_peak_bytes_by_phase == {
            text_phase: _gib(21),
            denoise_phase: _gib(18),
        }
        plan = plan_auto_residency(reports=[prepared])
        assert plan.skip_reason is None
        assert [c.option_key() for c in plan.changes] == [
            "transformer:component-offload"
        ]
        assert plan_peak_vram_savings_bytes(
            prepared, plan, constrained_phases=constrained
        ) == _gib(10)


class TestRuntimeResidencyEligibility:
    def test_gates_enable_startup_and_single_gpu_runtime_residency(self, monkeypatch):
        _set_cuda_env(monkeypatch)
        single = _args(num_gpus=1, dp_size=1)
        multi = _args(num_gpus=2, dp_size=1)
        assert auto_residency_args_skip_reason(single) is None
        assert auto_residency_args_skip_reason(multi) is None
        assert runtime_residency_args_skip_reason(single) is None
        assert runtime_residency_args_skip_reason(_args(num_gpus=2, dp_size=2)) is None
        assert (
            runtime_residency_args_skip_reason(multi) == "requires a single-GPU replica"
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

    @pytest.mark.parametrize("num_gpus", [1, 2])
    def test_warmup_collects_calibration_metrics_for_auto_replicas(
        self, monkeypatch, num_gpus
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
        reqs = build_warmup_reqs(
            _args(num_gpus=num_gpus, dp_size=1),
            warmup_resolutions=None,
            server_based_warmup=True,
        )
        assert [req.num_inference_steps for req in reqs] == [4, 4, 2]
        assert bool(reqs[1].extra.get("auto_residency_full_shape_probe"))
        assert all(req.metrics.auto_residency_calibration for req in reqs)
        assert all(not req.metrics.suppress_stage_breakdown for req in reqs)

        _set_cuda_env(monkeypatch, SGLANG_DIFFUSION_DISABLE_AUTO_RESIDENCY="1")
        (disabled_req,) = build_warmup_reqs(
            _args(num_gpus=num_gpus, dp_size=1),
            warmup_resolutions=None,
            server_based_warmup=True,
        )
        assert not disabled_req.extra.get("auto_residency_full_shape_probe")
        assert disabled_req.num_inference_steps == SERVER_WARMUP_VIDEO_STEPS
        assert disabled_req.metrics.auto_residency_calibration is False
        assert disabled_req.metrics.suppress_stage_breakdown is True


class TestRuntimeResidencyWorker:
    @staticmethod
    def _patch_device(
        monkeypatch,
        *,
        max_allocated_gib: float = 14.0,
        live_allocated_gib: float = 10.0,
        free_gib: float = 20.0,
        reserved_gib: float = 2.0,
    ):
        device = _fake_device(
            max_allocated_gib=max_allocated_gib,
            live_allocated_gib=live_allocated_gib,
            free_gib=free_gib,
            reserved_gib=reserved_gib,
        )
        monkeypatch.setattr(torch, "get_device_module", lambda: device)
        monkeypatch.setattr(gw.request_gc, "collect_after_warmup", lambda: None)
        return device

    def test_worker_activates_from_warmup_records_only_on_single_gpu_replica(
        self, monkeypatch
    ):
        _set_cuda_env(monkeypatch)
        monkeypatch.setattr(gw, "peek_global_component_residency_manager", lambda: None)
        monkeypatch.setattr(gw, "trace_slice", lambda *_a, **_kw: nullcontext())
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
                assert (
                    w._runtime_residency.calibrated_component_weights["transformer"] > 0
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
                w._last_forward_oom = ForwardOOM(
                    _gib(1), _gib(21), _gib(21), "tb", budget_bytes=_gib(20)
                )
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
        assert w._runtime_residency.measured_need_bytes(SHAPE) == _gib(14)

    def test_wan_i2v_resolved_dimensions_are_preserved_for_peaks_and_oom_retry(
        self, monkeypatch
    ):
        self._patch_device(monkeypatch, max_allocated_gib=15.0)
        w = _worker()
        w._adapt_runtime_residency = mock.Mock()
        demote_calls = []

        # Wan I2V can turn the same 832x480 request into distinct output shapes
        # based on the conditioning image; peaks and retries key by resolved dims.
        def forward_portrait(req, **kwargs):
            req.width, req.height = 480, 832
            if not demote_calls:
                w._last_forward_oom = ForwardOOM(_gib(1), _gib(18), _gib(18), "tb")
                return OutputBatch(error="CUDA out of memory")
            w._last_forward_oom = None
            return OutputBatch(output="frames")

        w._execute_single_forward = mock.Mock(side_effect=forward_portrait)
        w._demote_after_oom = mock.Mock(
            side_effect=lambda **kw: demote_calls.append(kw) or True
        )
        res = w.execute_forward([_req(width=832, height=480, num_frames=81)])
        assert res.output == "frames"
        assert demote_calls[0]["shape"] == (480, 832, 81)
        assert (
            demote_calls[0]["workload"].width,
            demote_calls[0]["workload"].height,
        ) == (480, 832)
        assert w._runtime_residency.measured_need_bytes((480, 832, 81)) == _gib(15)
        assert w._runtime_residency.measured_need_bytes((832, 480, 81)) is None

    def test_progressive_denoising_restores_validated_dimensions_on_oom(
        self, monkeypatch
    ):
        monkeypatch.setattr(
            "sglang.multimodal_gen.runtime.pipelines_core.stages."
            "progressive_resolution.denoising.get_sp_world_size",
            lambda: 1,
        )
        stage = ProgressiveDenoisingStage(transformer=None, scheduler=None)
        batch = _req(
            width=1024,
            height=1024,
            num_inference_steps=4,
            progressive_mode="dct",
            progressive_levels=1,
            progressive_delta=0.1,
            seeds=[0],
            latents=torch.zeros(1, 4, 128, 128),
        )
        stage._generate_initial_noise = lambda *a, **kw: torch.zeros(1, 4, 64, 64)
        stage._prepare_denoising_loop = lambda *a, **kw: SimpleNamespace(
            scheduler=SimpleNamespace(sigmas=torch.linspace(1.0, 0.0, 5)),
            timesteps=torch.arange(4),
            target_dtype=torch.float32,
            autocast_enabled=False,
            is_warmup=False,
            latents=torch.zeros(1, 4, 64, 64),
        )
        stage._before_denoising_loop = lambda *a, **kw: None
        stage._run_stage_steps = mock.Mock(
            side_effect=torch.OutOfMemoryError("CUDA out of memory")
        )

        with pytest.raises(torch.OutOfMemoryError):
            stage.forward(batch, _args(disable_autocast=False))
        assert (batch.width, batch.height) == (1024, 1024)

    def test_oom_records_failure_budget_separately_from_recovered_planning_budget(
        self, monkeypatch
    ):
        # Co-tenant drops budget to 16 GiB at OOM time, then exits before reset finishes
        # (fresh budget returns to 22 GiB); startup restore gate must record 16 GiB.
        gov = _governor(20.0, budget_gib=22.0, residents=frozenset({"transformer"}))
        w = _worker(governor=gov)
        self._patch_device(monkeypatch, max_allocated_gib=15.0, live_allocated_gib=15.0)
        monkeypatch.setattr(
            gw, "get_replica_group", lambda: SimpleNamespace(world_size=1)
        )
        monkeypatch.setattr(gw, "peek_global_component_residency_manager", lambda: None)
        monkeypatch.setattr(gw, "trace_slice", lambda *_a, **_kw: nullcontext())
        monkeypatch.setattr(
            gw,
            "current_platform",
            SimpleNamespace(
                is_cpu=lambda: False, is_mps=lambda: False, is_cuda=lambda: True
            ),
        )
        w._release_warmup_pool = lambda _req: None
        w._record_output_peak_memory = lambda *a, **kw: None
        budgets = iter((_gib(16), _gib(22)))
        w._auto_residency_budget_bytes = lambda: next(budgets)
        w.forward_request = mock.Mock(
            side_effect=torch.OutOfMemoryError(
                "CUDA out of memory. Tried to allocate 1.00 GiB."
            )
        )

        req = _req()
        out = w._execute_single_forward(
            req, return_req=False, defer_finalize=False, retry_on_oom=True
        )
        assert out.error is not None
        assert w._last_forward_oom is not None
        assert w._last_forward_oom.budget_bytes == _gib(16)

        w._demote_runtime_residency = mock.Mock(return_value=True)
        assert w._demote_after_oom(
            workload=DefaultWorkload(1024, 1024, 1, 8), shape=SHAPE
        )
        gov.record_round(
            AutoResidencyPlan(), [AppliedResidencyChange("transformer", RESIDENT)]
        )
        assert not _fits(gov, SHAPE, 16.0)
        assert _fits(gov, SHAPE, 22.0)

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
        assert all(c["measured_need_bytes"] == _gib(20) for c in demotions)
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
            measured_need_bytes=_gib(15),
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
            measured_need_bytes=_gib(15),
            required_savings_bytes=_gib(2.25),
            reason="t",
        )
        assert seen[0].enforce_measured_budget
        assert seen[0].peak_allocation_limit_bytes is None
        assert seen[0].estimated_peak_bytes_by_phase["denoise"] == _gib(15)
        assert invalidated == [["transformer"]]
        assert w._runtime_residency.rounds[0].applied == applied
        assert w._cache_release_due == 200.0 + RESTORE_POLL_S
        assert device.synchronize.call_count == 2 and device.empty_cache.call_count == 1

        # Rollback error goes through the same positive savings verification path.
        monkeypatch.setattr(
            gw,
            "apply_residency_changes",
            mock.Mock(side_effect=AutoResidencyRollbackError("mixed placement")),
        )
        with pytest.raises(gw._FatalDeviceError):
            w._demote_runtime_residency(
                workload=wl,
                measured_need_bytes=_gib(15),
                required_savings_bytes=_gib(2.25),
                reason="t",
            )

    def test_worker_second_demotion_via_demote_after_oom_does_not_double_count_deficit(
        self, monkeypatch
    ):
        # Round 1 lowers startup 20 GiB -> 14 GiB; retry OOMs at 14 GiB on a
        # 12 GiB budget, and the 4 GiB demotion (14->10 GiB) must fit with reserve.
        gov = _governor(20.0, budget_gib=22.0, residents=frozenset({"transformer"}))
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
        w._auto_residency_budget_bytes = lambda: _gib(16)
        w._last_forward_oom = ForwardOOM(
            _gib(1), _gib(19), _gib(19), "tb", budget_bytes=_gib(16)
        )
        assert w._demote_after_oom(workload=wl, shape=SHAPE)

        w._auto_residency_budget_bytes = lambda: _gib(12)
        w._last_forward_oom = ForwardOOM(
            _gib(1), _gib(13), _gib(13), "tb", budget_bytes=_gib(12)
        )
        assert w._demote_after_oom(workload=wl, shape=SHAPE)
        assert [[c.option_key() for c in r.plan.changes] for r in gov.rounds] == [
            ["transformer:stage:layers=4:pins="],
            ["transformer:stage:layers=0:pins="],
        ]

    def test_capped_warmup_extrapolation_after_demotion_uses_startup_weight_floors(
        self, monkeypatch
    ):
        # Warmup ran capped at 512x512 (baseline 0, peak 12 GiB, startup 8 GiB
        # layerwise floor). After Round 1 lowers weights to 4 GiB, extrapolating
        # a larger 1024x1024 request must still use the 8 GiB startup floor.
        warmup_record = _record(
            512,
            12.0,
            baseline_gib=0.0,
            phase_peaks={"denoise": _gib(12)},
            phase_active={"denoise": ("transformer",)},
            phase_used={"denoise": ("transformer",)},
        )
        gov = _governor(
            records=[warmup_record],
            budget_gib=32.0,
            component_weights={"transformer": _gib(8)},
        )
        round1_change = _transformer_layerwise_candidate(
            layers=4,
            residency_mode=LAYERWISE_OFFLOAD,
            target_weight_gib=4,
            active_delta_gib=-4,
            inactive_delta_gib=0,
        )
        gov.record_round(
            AutoResidencyPlan(changes=[round1_change]),
            [AppliedResidencyChange("transformer", LAYERWISE_OFFLOAD)],
        )

        w = _worker(governor=gov)
        self._patch_device(monkeypatch, free_gib=26.0, reserved_gib=0.0)
        w._auto_residency_modules = lambda: {"transformer": torch.nn.Linear(2, 2)}
        # Live module footprint already dropped to 4 GiB after Round 1.
        monkeypatch.setattr(
            gw, "component_runtime_weight_bytes", lambda _m: {"transformer": _gib(4)}
        )
        monkeypatch.setattr(
            gw,
            "component_current_device_weight_bytes",
            lambda _m: {"transformer": _gib(4)},
        )
        monkeypatch.setattr(gw, "layerwise_pinned_host_bytes", lambda *a, **kw: 0)
        monkeypatch.setattr(gw, "layerwise_host_pin_capacity_bytes", lambda *a, **kw: 0)
        w._host_transition_headroom_bytes = lambda: 0
        w._collect_auto_residency_targets = lambda *a, **kw: [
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
        ]
        seen_reports = []
        monkeypatch.setattr(
            gw,
            "plan_auto_residency",
            lambda *, reports: (
                seen_reports.extend(reports),
                plan_auto_residency(reports=reports),
            )[1],
        )
        monkeypatch.setattr(
            gw,
            "apply_residency_changes",
            lambda *, plan, **_: [
                AppliedResidencyChange(c.component_name, c.residency_mode)
                for c in plan.changes
            ],
        )
        w._invalidate_component_strategies = mock.Mock()

        # 8 + (12 - 8) * 4 * 1.2 = 27.2 GiB startup -> 23.2 GiB after -4 GiB round 1.
        # Under the buggy 4 GiB live floor this blew up to 4 + 8 * 4 * 1.2 - 4 = 38.4 GiB.
        assert w._demote_runtime_residency(
            workload=DefaultWorkload(1024, 1024, 1, 8),
            measured_need_bytes=0,
            required_savings_bytes=_gib(1),
            reason="larger-shape",
        )
        expected_rebased = _gib(8) + int(_gib(4) * 4 * 1.2) - _gib(4)
        assert (
            seen_reports[0].estimated_peak_bytes_by_phase["denoise"] == expected_rebased
        )

    def test_rollback_after_rewarm_oom_discards_candidate_records_before_governor_calibration(
        self, monkeypatch
    ):
        """An OOM during candidate rewarm before validate rolls back explicitly
        and must discard the rejected candidate's measurements before the
        restored layout rewarms and calibrates the runtime governor."""
        import asyncio

        from sglang.multimodal_gen.runtime.entrypoints.control_requests import (
            AutoResidencyReq,
        )
        from sglang.multimodal_gen.runtime.managers.memory_managers.residency.types import (
            PLACEMENT_STATUS_ADJUSTED,
            PLACEMENT_STATUS_ROLLED_BACK,
        )
        from sglang.multimodal_gen.runtime.warmup import request_builder
        from sglang.multimodal_gen.runtime.warmup import server as server_warmup

        _set_cuda_env(monkeypatch)
        monkeypatch.setattr(gw, "peek_global_component_residency_manager", lambda: None)
        monkeypatch.setattr(
            gw, "get_replica_group", lambda: SimpleNamespace(world_size=1)
        )
        monkeypatch.setattr(
            request_builder,
            "get_model_sampling_defaults",
            lambda _args: SamplingParams(
                width=1280,
                height=720,
                num_frames=81,
                num_inference_steps=20,
                adjust_frames=False,
                supported_resolutions=[(1280, 720), (832, 480)],
            ),
        )

        w = _worker(governor=RuntimeResidencyGovernor())
        w._runtime_residency_initialized = False
        w.pipeline = SimpleNamespace(
            modules={"vae": torch.nn.Linear(4, 4, bias=False)},
            stages=[],
            component_residency_strategies={},
        )
        w.server_args.scheduler_endpoints = ["replica-0"]
        w.server_args.warmup_sampling_params = None
        w.server_args.bcg_extra_warmup_sampling_params = None
        w.server_args.residency_mode = lambda _name: COMPONENT_OFFLOAD
        w._auto_residency_warmup_records = [
            _record(
                832,
                9.0,
                height=480,
                num_frames=17,
                baseline_gib=1.0,
                succeeded=True,
                phase_peaks={"denoise": _gib(9.0)},
            ),
            _record(
                1280,
                20.0,
                height=720,
                num_frames=81,
                baseline_gib=1.0,
                succeeded=True,
                phase_peaks={"denoise": _gib(20.0)},
            ),
        ]
        w._auto_residency = SimpleNamespace(
            last_round_records=[],
            discard_pending_cache_hit=lambda: None,
            apply_round=lambda _records, *, validate_only: OutputBatch(
                output={"status": PLACEMENT_STATUS_ADJUSTED}
            ),
            rollback_round=lambda: OutputBatch(
                output={"status": PLACEMENT_STATUS_ROLLED_BACK}
            ),
        )

        peak_box = {"allocated": _gib(9.0), "reserved": _gib(10.0)}
        device = SimpleNamespace(
            empty_cache=mock.Mock(),
            synchronize=mock.Mock(),
            reset_peak_memory_stats=mock.Mock(),
            max_memory_allocated=lambda: peak_box["allocated"],
            max_memory_reserved=lambda: peak_box["reserved"],
            memory_allocated=lambda: _gib(1.0),
            memory_reserved=lambda: _gib(2.0),
            mem_get_info=lambda: (_gib(22.0), _gib(24.0)),
        )
        monkeypatch.setattr(torch, "get_device_module", lambda: device)

        actions: list[str] = []
        rewarm_round = {"index": 0}
        restored_probe_fit_lengths: list[int] = []

        async def forward(req, *, replica=None):
            del replica
            if isinstance(req, AutoResidencyReq):
                actions.append(req.action)
                if req.action == "apply":
                    rewarm_round["index"] = 1
                    return w.apply_auto_residency(validate_only=False)
                if req.action == "rollback":
                    rewarm_round["index"] = 2
                    return w.rollback_auto_residency()
                return w.apply_auto_residency(validate_only=True)

            is_full = bool(req.extra.get("auto_residency_full_shape_probe"))
            if rewarm_round["index"] == 1:
                # Rejected candidate: bounded succeeds, full probe OOMs before validate.
                peak_box["allocated"] = _gib(23.0 if is_full else 14.0)
                peak_box["reserved"] = _gib(24.0 if is_full else 15.0)
                succeeded = not is_full
            else:
                # Restored original placement rewarm: prior growth history stays usable.
                if is_full:
                    shifted = w._rewarm_probe_fit_records(
                        req, list(w._auto_residency_warmup_records)
                    )
                    restored_probe_fit_lengths.append(len(shifted))
                peak_box["allocated"] = _gib(20.0 if is_full else 9.0)
                peak_box["reserved"] = _gib(21.0 if is_full else 10.0)
                succeeded = True
            w._record_server_warmup_memory(
                req=req,
                workload=(
                    int(req.width),
                    int(req.height),
                    int(req.num_frames),
                    int(req.num_inference_steps),
                ),
                baseline_allocated_bytes=_gib(1.0),
                baseline_reserved_bytes=_gib(2.0),
                succeeded=succeeded,
                budget_bytes=_gib(24.0),
            )
            if not succeeded:
                return OutputBatch(error="CUDA out of memory")
            return OutputBatch()

        asyncio.run(server_warmup.maybe_apply_auto_residency(w.server_args, forward))

        assert actions == ["apply", "rollback"]
        assert restored_probe_fit_lengths == [2]
        assert w._runtime_residency_active() is True
        gov_records = w._runtime_residency.records
        assert len(gov_records) == 3
        assert all(record.succeeded for record in gov_records)
        assert {record.peak_allocated_bytes for record in gov_records} == {
            _gib(9.0),
            _gib(20.0),
        }

        report = w._build_auto_residency_report(
            workload=DefaultWorkload(1280, 720, 81, 4),
            records=list(gov_records),
            include_candidates=False,
        )
        assert report.warmup_oom is False
        assert report.estimated_peak_bytes == _gib(20.0)
