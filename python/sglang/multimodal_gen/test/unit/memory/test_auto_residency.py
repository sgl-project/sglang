# SPDX-License-Identifier: Apache-2.0
"""Unit tests for warmup-calibrated auto residency adjustment."""

import itertools
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from sglang.multimodal_gen.configs.pipeline_configs.longlive2 import LongLive2T2VConfig
from sglang.multimodal_gen.configs.quantization.nunchaku import NunchakuSVDQuantArgs
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.configs.task_type import ModelTaskType
from sglang.multimodal_gen.runtime import platforms as platforms_mod
from sglang.multimodal_gen.runtime.managers import gpu_worker as gpu_worker_mod
from sglang.multimodal_gen.runtime.managers.memory_managers.budget import (
    host as host_memory_budget_mod,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.budget.host import (
    HostPinBudget,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise import (
    manager as layerwise_manager_module,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.components import (
    RESIDENCY_LIFETIME_STAGE,
    RESIDENCY_POLICY_LEADING,
    RESIDENCY_POLICY_STRIDED,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.manager import (
    LayerwiseOffloadManager,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency import (
    apply as apply_module,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency import (
    strategies as strategies_module,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency import (
    targets as targets_module,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency import (
    workload as workload_module,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.apply import (
    apply_residency_changes,
    commit_residency_changes,
    rollback_residency_changes,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.planner import (
    current_placement_reserve_shortfall_bytes,
    plan_auto_residency,
    rank_candidates_by_h2d_savings,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.policy import (
    COMPONENT_OFFLOAD,
    LAYERWISE_OFFLOAD,
    RESIDENT,
    SNAPSHOT_OFFLOAD,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.report import (
    format_applied_changes,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.targets import (
    _layerwise_pin_targets,
    _layerwise_policy_targets,
    _layerwise_resident_targets,
    collect_residency_targets,
    component_resident_size_bytes,
    component_runtime_weight_bytes,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.types import (
    ACTIVATION_EXTRAPOLATION_MARGIN,
    DEFAULT_H2D_BANDWIDTH,
    GIB_BYTES,
    MAX_LAYERWISE_COMPONENT_TARGETS,
    MAX_LAYERWISE_PIN_TARGETS,
    MAX_LAYERWISE_POLICY_TARGETS,
    MAX_LAYERWISE_RESIDENT_TARGETS,
    MIN_VRAM_RESERVE_BYTES,
    PAGEABLE_H2D_COST_MULTIPLIER,
    AppliedResidencyChange,
    AutoResidencyPlan,
    AutoResidencyRollbackError,
    DefaultWorkload,
    H2DBandwidth,
    RankResidencyReport,
    ResidencyTarget,
    WarmupMemoryRecord,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.workload import (
    estimate_allocator_headroom_bytes,
    estimate_candidate_latency_savings_ns,
    estimate_default_workload_peak_bytes,
    estimate_default_workload_timing,
    estimate_layerwise_layer_uses,
    estimate_workload_phase_peaks,
    measure_h2d_bandwidth,
    measured_failed_workload_phase_peaks,
    resolve_measured_default_workload,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.weight_snapshot import (
    pinned_cpu_weight_bytes,
    weight_snapshot,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.server_args import auto_tune as auto_tune_mod
from sglang.multimodal_gen.runtime.server_args import server_args as server_args_mod
from sglang.multimodal_gen.runtime.warmup.request_builder import (
    AUTO_RESIDENCY_TIMING_STEPS,
    SERVER_WARMUP_MAX_VIDEO_FRAMES,
    _resolve_auto_residency_warmup_shape,
    _resolve_warmup_num_frames,
    build_warmup_reqs,
)


@pytest.fixture(autouse=True)
def _discrete_host_for_planner_tests():
    # Pin discrete-GPU assumptions when this suite runs on unified-memory hosts.
    # Patch each unique current_platform instance via patch.object so neither an
    # earlier instance patch on pytest <9.2 nor a replaced module reference can
    # shadow this override, and teardown never pollutes instance __dict__.
    seen: set[int] = set()
    with ExitStack() as stack:
        for module in (
            platforms_mod,
            gpu_worker_mod,
            targets_module,
            host_memory_budget_mod,
            layerwise_manager_module,
            server_args_mod,
            auto_tune_mod,
        ):
            plat = module.current_platform
            if id(plat) in seen:
                continue
            seen.add(id(plat))
            stack.enter_context(
                patch.object(plat, "device_shares_host_memory", return_value=False)
            )
        yield


def _record(
    *,
    width=832,
    height=480,
    num_frames=17,
    baseline_gib=10,
    peak_gib=12,
    peak_reserved_gib=None,
    succeeded=True,
    num_inference_steps=1,
    total_duration_ms=0.0,
    stage_duration_ms=None,
    step_duration_ms=(),
    step_duration_ms_by_stage=None,
    stage_iterations=None,
    phase_active_components=None,
    phase_used_components=None,
    phase_full_weight_transition_components=None,
    layerwise_layer_uses=None,
    layerwise_layer_uses_by_stage=None,
) -> WarmupMemoryRecord:
    return WarmupMemoryRecord(
        width=width,
        height=height,
        num_frames=num_frames,
        baseline_allocated_bytes=baseline_gib * GIB_BYTES,
        peak_allocated_bytes=peak_gib * GIB_BYTES,
        succeeded=succeeded,
        peak_reserved_bytes=int((peak_reserved_gib or peak_gib) * GIB_BYTES),
        num_inference_steps=num_inference_steps,
        total_duration_ms=total_duration_ms,
        stage_duration_ms=stage_duration_ms or {},
        step_duration_ms=step_duration_ms,
        step_duration_ms_by_stage=step_duration_ms_by_stage or {},
        stage_iterations=stage_iterations or {},
        phase_active_components=phase_active_components or {},
        phase_used_components=phase_used_components or {},
        phase_full_weight_transition_components=(
            phase_full_weight_transition_components or {}
        ),
        layerwise_layer_uses=layerwise_layer_uses or {},
        layerwise_layer_uses_by_stage=layerwise_layer_uses_by_stage or {},
    )


def _debug_messages(monkeypatch) -> list[str]:
    messages: list[str] = []
    monkeypatch.setattr(
        workload_module.logger,
        "debug",
        lambda message, *args: messages.append(message % args),
    )
    return messages


class TestEstimateDefaultWorkloadTiming:
    @staticmethod
    def _timing(record, steps):
        return estimate_default_workload_timing(
            records=[record],
            target_units=record.workload_units(),
            target_num_inference_steps=steps,
        )

    @staticmethod
    def _savings(candidates, *, request_ns, stage_ns, component_stages, **kwargs):
        savings = estimate_candidate_latency_savings_ns(
            candidates=candidates,
            request_duration_ns=request_ns,
            stage_duration_ns=stage_ns,
            component_stages=component_stages,
            **kwargs,
        )
        return [savings[candidate.option_key()] for candidate in candidates]

    def test_scales_only_denoising_with_target_steps(self):
        record = _record(
            num_inference_steps=2,
            total_duration_ms=1_200,
            stage_duration_ms={"TextEncodingStage": 100, "DenoisingStage": 1_000},
            phase_active_components={
                "0:TextEncodingStage:use:text_encoder": ("text_encoder",),
                "1:DenoisingStage:use:transformer": ("transformer",),
            },
        )

        request_ns, stage_ns, component_stages = self._timing(record, 40)

        assert stage_ns == {
            "TextEncodingStage": 100_000_000,
            "DenoisingStage": 20_000_000_000,
        }
        assert request_ns == 20_200_000_000
        assert component_stages == {
            "text_encoder": ("TextEncodingStage",),
            "transformer": ("DenoisingStage",),
        }

    def test_fits_stage_time_over_two_step_counts(self, monkeypatch):
        messages = _debug_messages(monkeypatch)

        def record(steps, step_ms=20):
            stages = {"TextEncodingStage": 100, "CustomStage": 10 + step_ms * steps}
            return _record(
                num_inference_steps=steps,
                total_duration_ms=sum(stages.values()) + 5,
                stage_duration_ms=stages,
                phase_active_components={
                    "0:TextEncodingStage:use:text_encoder": ("text_encoder",),
                    "1:CustomStage:use:custom_refiner": ("custom_refiner",),
                },
            )

        # A cold first request at the same step count gives way to its repeat.
        records = [record(2, step_ms=200), record(2), record(4)]
        request_ns, stage_ns, component_stages = estimate_default_workload_timing(
            records=records,
            target_units=records[0].workload_units(),
            target_num_inference_steps=50,
        )

        # No name or suffix marks CustomStage as repeated; the fit finds it.
        assert stage_ns == {
            "TextEncodingStage": 100_000_000,
            "CustomStage": 1_010_000_000,
        }
        assert request_ns == 1_115_000_000
        assert component_stages == {
            "text_encoder": ("TextEncodingStage",),
            "custom_refiner": ("CustomStage",),
        }
        assert not messages

    def test_one_step_count_logs_the_ratio_fallback(self, monkeypatch):
        messages = _debug_messages(monkeypatch)
        record = _record(
            num_inference_steps=2,
            total_duration_ms=1_000,
            stage_duration_ms={"DenoisingStage": 1_000},
        )

        _, stage_ns, _ = self._timing(record, 40)

        assert stage_ns == {"DenoisingStage": 20_000_000_000}
        assert any("two step counts" in message for message in messages)

    def test_uses_steady_step_instead_of_scaling_first_step_setup(self):
        record = _record(
            num_inference_steps=2,
            total_duration_ms=720,
            stage_duration_ms={"TextEncodingStage": 100, "DenoisingStage": 620},
            step_duration_ms=(500, 100),
            phase_active_components={
                "0:TextEncodingStage:use:text_encoder": ("text_encoder",),
                "1:DenoisingStage:use:transformer": ("transformer",),
            },
        )

        request_ns, stage_ns, _ = self._timing(record, 10)

        assert stage_ns["DenoisingStage"] == 1_020_000_000
        assert request_ns == 1_120_000_000

    def test_scales_standard_and_nonstandard_denoising_stages_together(self):
        record = _record(
            num_inference_steps=2,
            total_duration_ms=1_200,
            stage_duration_ms={
                "TextEncodingStage": 100,
                "DenoisingStage": 500,
                "CustomDenoisingStage": 600,
            },
            phase_active_components={
                "0:TextEncodingStage:use:text_encoder": ("text_encoder",),
                "1:DenoisingStage:use:transformer": ("transformer",),
                "2:CustomDenoisingStage:use:custom_refiner": ("custom_refiner",),
            },
        )

        request_ns, stage_ns, _ = self._timing(record, 10)

        assert stage_ns == {
            "TextEncodingStage": 100_000_000,
            "DenoisingStage": 2_500_000_000,
            "CustomDenoisingStage": 3_000_000_000,
        }
        assert request_ns == 5_600_000_000

    def test_uses_each_stage_iteration_target(self):
        record = _record(
            num_inference_steps=4,
            total_duration_ms=1_100,
            stage_duration_ms={"ShapeDenoisingStage": 500, "PaintStage": 600},
            step_duration_ms_by_stage={"ShapeDenoisingStage": (200, 100, 100, 100)},
            stage_iterations={"ShapeDenoisingStage": (4, 50), "PaintStage": (4, 30)},
            phase_active_components={
                "0:ShapeDenoisingStage:use:hy3dshape_model": ("hy3dshape_model",),
                "1:PaintStage:use:paint_transformer": ("paint_transformer",),
            },
        )

        request_ns, stage_ns, _ = self._timing(record, 50)

        assert stage_ns == {
            "ShapeDenoisingStage": 5_000_000_000,
            "PaintStage": 4_500_000_000,
        }
        assert request_ns == 9_500_000_000

    def test_prefetch_phase_does_not_claim_stage_latency(self):
        record = _record(
            num_inference_steps=2,
            total_duration_ms=1_000,
            stage_duration_ms={"encode": 100, "denoise": 900},
            phase_active_components={
                "0:encode:prefetch:transformer": ("transformer",),
                "1:denoise:use:transformer": ("transformer",),
            },
        )

        _, _, component_stages = self._timing(record, 2)

        assert component_stages == {"transformer": ("denoise",)}

    @pytest.mark.parametrize(
        "name, repeated_components",
        [("transformer", ()), ("custom_refiner", {"custom_refiner"})],
        ids=["dit", "explicitly-repeated"],
    )
    def test_repeated_transfers_are_capped_by_request_not_stage_time(
        self, name, repeated_components
    ):
        partial = _target(name, resident_gib=10, h2d_gib=5, layers=(5,))
        resident = _target(name, resident_gib=20, h2d_gib=10, layers=(10,))

        partial_ns, resident_ns = self._savings(
            [partial, resident],
            request_ns=10_000_000_000,
            stage_ns={"denoise": 100_000_000},
            component_stages={name: ("denoise",)},
            repeated_components=repeated_components,
        )

        assert partial_ns > 100_000_000
        assert resident_ns > partial_ns

    def test_dit_request_cap_does_not_compress_marginal_transfer_savings(self):
        partial_ns, resident_ns = self._savings(
            [
                _target(resident_gib=95, h2d_gib=95, layers=(95,)),
                _target(resident_gib=100, h2d_gib=100, layers=(100,)),
            ],
            request_ns=1_000_000_000,
            stage_ns={"denoise": 100_000_000},
            component_stages={"transformer": ("denoise",)},
        )

        assert resident_ns == 1_000_000_000
        assert resident_ns - partial_ns > 200_000_000

    def test_measured_placement_keeps_the_full_cost_of_a_slower_dit_target(self):
        coarse_ns, layerwise_ns, resident_ns = self._savings(
            [
                _target(
                    mode=COMPONENT_OFFLOAD,
                    target=COMPONENT_OFFLOAD,
                    h2d_gib=140,
                    current_placement=True,
                ),
                _target(
                    mode=COMPONENT_OFFLOAD,
                    target=LAYERWISE_OFFLOAD,
                    resident_gib=10,
                    h2d_gib=20,
                    layers=(10,),
                ),
                _target(
                    mode=COMPONENT_OFFLOAD,
                    target=RESIDENT,
                    resident_gib=60,
                    h2d_gib=150,
                    permanent_residency=True,
                ),
            ],
            request_ns=1_000_000_000,
            stage_ns={"denoise": 1_000_000_000},
            component_stages={"transformer": ("denoise",)},
        )

        assert coarse_ns == 0
        assert resident_ns == 416_666_666
        assert layerwise_ns == -5_000_000_000

    def test_complete_state_saturated_gain_preserves_frontier_order_and_uncapped_regression(
        self,
    ):
        """When complete-state best-case savings exceed the wall-time cap, partial
        and resident targets stay strictly ordered while slower targets stay uncapped."""
        slower_ns, current_ns, partial_ns, resident_ns = self._savings(
            [
                _target(
                    mode=LAYERWISE_OFFLOAD,
                    target=LAYERWISE_OFFLOAD,
                    resident_gib=0,
                    h2d_gib=0,
                    layers=(0,),
                ),
                _target(
                    mode=LAYERWISE_OFFLOAD,
                    target=LAYERWISE_OFFLOAD,
                    resident_gib=10,
                    h2d_gib=100,
                    layers=(10,),
                    current_placement=True,
                ),
                _target(
                    mode=LAYERWISE_OFFLOAD,
                    target=LAYERWISE_OFFLOAD,
                    resident_gib=20,
                    h2d_gib=600,
                    layers=(20,),
                ),
                _target(
                    mode=LAYERWISE_OFFLOAD,
                    target=RESIDENT,
                    resident_gib=30,
                    h2d_gib=1_100,
                    permanent_residency=True,
                ),
            ],
            request_ns=1_000_000_000,
            stage_ns={"denoise": 1_000_000_000},
            component_stages={"transformer": ("denoise",)},
        )

        assert current_ns == 0
        assert 0 < partial_ns < resident_ns == 1_000_000_000
        assert partial_ns == 500_000_000
        assert slower_ns < -1_000_000_000

    def test_plan_auto_residency_promotes_saturated_layerwise_dit_to_resident_when_it_fits(
        self,
    ):
        """Saturated transfer savings must not tie partial layerwise with RESIDENT
        and leave a fitting DiT partially offloaded."""
        candidates = [
            _target(
                mode=LAYERWISE_OFFLOAD,
                target=LAYERWISE_OFFLOAD,
                resident_gib=0,
                h2d_gib=0,
                device_gib=2,
                layers=(0,),
                current_placement=True,
            ),
            _target(
                mode=LAYERWISE_OFFLOAD,
                target=LAYERWISE_OFFLOAD,
                resident_gib=20,
                h2d_gib=500,
                device_gib=22,
                layers=(20,),
            ),
            _target(
                mode=LAYERWISE_OFFLOAD,
                target=RESIDENT,
                resident_gib=30,
                h2d_gib=1_000,
                device_gib=30,
                permanent_residency=True,
            ),
        ]
        savings = estimate_candidate_latency_savings_ns(
            candidates=candidates,
            request_duration_ns=1_000_000_000,
            stage_duration_ns={"denoise": 1_000_000_000},
            component_stages={"transformer": ("denoise",)},
        )
        plan = _plan(
            budget_gib=80,
            estimated_gib=15,
            candidates=candidates,
            phase_peaks_gib={"denoise": 15},
            phase_components={"denoise": ("transformer",)},
            component_weight_gib={"transformer": 2},
            component_active_weight_gib={"transformer": 2},
            target_workload_measured=True,
            estimated_request_duration_ns=1_000_000_000,
            measured_request_duration_ns=1_000_000_000,
            candidate_latency_savings_ns=savings,
        )
        assert [c.target_mode() for c in plan.changes] == [RESIDENT]

    def test_stage_cap_preserves_order_inside_one_shot_component_frontier(self):
        partial_ns, resident_ns = self._savings(
            [
                _target("text_encoder", resident_gib=10, h2d_gib=5, layers=(5,)),
                _target("text_encoder", resident_gib=20, h2d_gib=10, layers=(10,)),
            ],
            request_ns=10_000_000_000,
            stage_ns={"encode": 100_000_000},
            component_stages={"text_encoder": ("encode",)},
        )

        assert partial_ns == 50_000_000
        assert resident_ns == 100_000_000

    def test_transfer_savings_uses_component_stage_as_cross_component_cap(self):
        encoder_ns, transformer_ns, cold_ns = self._savings(
            [
                _candidate("text_encoder", weight_gib=10, h2d_gib=10),
                _candidate("transformer", weight_gib=10, h2d_gib=10),
                _candidate("cold_encoder", weight_gib=10, h2d_gib=-1),
            ],
            request_ns=10_000_000_000,
            stage_ns={"encode": 100_000_000, "denoise": 4_000_000_000},
            component_stages={
                "text_encoder": ("encode",),
                "transformer": ("denoise",),
            },
        )

        assert encoder_ns == 100_000_000
        assert transformer_ns > 400_000_000
        assert cold_ns < 0

    @pytest.mark.parametrize(
        "pinned_gib_per_second,expected_ns", [(24, 250_000_000), (12, 500_000_000)]
    )
    def test_savings_convert_bytes_at_the_measured_pinned_rate(
        self, pinned_gib_per_second, expected_ns
    ):
        (savings_ns,) = self._savings(
            [_candidate("text_encoder", weight_gib=6)],
            request_ns=0,
            stage_ns={},
            component_stages={},
            h2d_bandwidth=H2DBandwidth(
                pinned_bytes_per_second=pinned_gib_per_second * GIB_BYTES
            ),
        )
        assert savings_ns == expected_ns


class _FixedClock:
    """Hands out `perf_counter` readings from a list, so timings are fixed."""

    def __init__(self, readings):
        self._readings = iter(readings)

    def perf_counter(self):
        return next(self._readings)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_measure_h2d_bandwidth_reports_rates_it_timed():
    """The probe must report what it timed, not the fallback constants.

    Positive rates alone cannot tell those apart: the fallbacks are 24 and
    8 GiB/s, so a probe that timed nothing and returned `H2DBandwidth()`
    would pass. A median of timed copies never lands on either constant.
    The range spans PCIe 3 to NVLink-C2C, so it catches a unit slip rather
    than a slow machine; how the two rates compare is not asserted here,
    since that is the hardware's business.
    """
    bandwidth = measure_h2d_bandwidth(num_bytes=16 * 1024**2, repeats=2)

    assert bandwidth != DEFAULT_H2D_BANDWIDTH
    for rate in (
        bandwidth.pinned_bytes_per_second,
        bandwidth.pageable_bytes_per_second,
    ):
        assert GIB_BYTES < rate < 2000 * GIB_BYTES


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_measure_h2d_bandwidth_divides_the_bytes_by_the_time_it_measured(monkeypatch):
    """Fixed timings, so this pins the arithmetic and not the hardware.

    Pinned copies are the faster kind, but one of them can lose a scheduling
    race on a shared runner, so the order they come out in is not something
    to assert against a live machine.
    """
    num_bytes = 4 * 1024**2
    monkeypatch.setattr(
        workload_module,
        "time",
        _FixedClock([0.0, 0.001, 0.0, 0.001, 0.0, 0.004, 0.0, 0.004]),
    )

    bandwidth = measure_h2d_bandwidth(num_bytes=num_bytes, repeats=2)

    assert bandwidth.pinned_bytes_per_second == num_bytes / 0.001
    assert bandwidth.pageable_bytes_per_second == num_bytes / 0.004
    assert bandwidth.pageable_cost_multiplier() == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_measure_h2d_bandwidth_copies_from_each_kind_of_host_buffer(monkeypatch):
    """One warmup and two timed copies per kind, host to device each time.

    The rates alone cannot show which buffer a copy read or which way it
    went, so a probe that timed one kind twice, or timed a copy that never
    crossed the bus, would read as an ordinary slow machine.
    """
    copies = []
    copy_ = torch.Tensor.copy_

    def record(self, source, *args, **kwargs):
        copies.append((source.is_pinned(), self.device.type))
        return copy_(self, source, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", record)

    measure_h2d_bandwidth(num_bytes=4 * 1024**2, repeats=2)

    assert copies == [(True, "cuda")] * 3 + [(False, "cuda")] * 3


class TestEstimateLayerwiseLayerUses:
    @staticmethod
    def _uses(record, steps):
        return estimate_layerwise_layer_uses(
            records=[record],
            target_units=record.workload_units(),
            target_num_inference_steps=steps,
        )

    def test_scales_repeated_groups_but_not_one_shot_groups(self):
        record = _record(
            num_inference_steps=2,
            layerwise_layer_uses={
                "transformer": {"token_refiner.blocks": (1, 1), "blocks": (2, 2, 2)},
                "vae": {"encoder.down_blocks": (0, 0), "decoder.up_blocks": (1, 1)},
            },
        )

        uses = self._uses(record, 10)

        assert uses["transformer"] == {
            "token_refiner.blocks": (1, 1),
            "blocks": (10, 10, 10),
        }
        assert uses["vae"] == {
            "encoder.down_blocks": (0, 0),
            "decoder.up_blocks": (1, 1),
        }

    def test_stage_role_scales_nonstandard_denoiser_but_not_encoder_repeats(self):
        record = _record(
            num_inference_steps=2,
            phase_used_components={
                "0:TextEncodingStage:use:custom_encoder": ("custom_encoder",),
                "1:CustomDenoisingStage:use:custom_refiner": ("custom_refiner",),
            },
            layerwise_layer_uses={
                "custom_encoder": {"layers": (2, 2)},
                "custom_refiner": {"blocks": (2, 2)},
            },
        )

        uses = self._uses(record, 10)

        assert uses["custom_encoder"]["layers"] == (2, 2)
        assert uses["custom_refiner"]["blocks"] == (10, 10)

    def test_scales_each_stage_calls_with_its_own_iteration_target(self):
        per_stage = {"transformer": {"blocks": (4, 4), "one_shot": (1, 1)}}
        record = _record(
            num_inference_steps=4,
            phase_used_components={
                "0:ShapeStage:use:transformer": ("transformer",),
                "1:PaintStage:use:transformer": ("transformer",),
            },
            stage_iterations={"ShapeStage": (4, 50), "PaintStage": (4, 30)},
            layerwise_layer_uses={
                "transformer": {"blocks": (9, 9), "one_shot": (2, 2)}
            },
            layerwise_layer_uses_by_stage={
                "ShapeStage": per_stage,
                "PaintStage": per_stage,
            },
        )

        uses = self._uses(record, 50)

        # one untracked one-shot call + 50 shape calls + 30 paint calls
        assert uses["transformer"]["blocks"] == (81, 81)
        assert uses["transformer"]["one_shot"] == (2, 2)

    def test_fits_calls_over_two_step_counts_at_one_shape(self, monkeypatch):
        messages = _debug_messages(monkeypatch)
        records = [
            _record(
                num_inference_steps=steps,
                layerwise_layer_uses={
                    "custom_refiner": {"blocks": (2 * steps + 1,), "head": (1,)}
                },
            )
            for steps in (2, 4)
        ]

        uses = estimate_layerwise_layer_uses(
            records=records,
            target_units=records[0].workload_units(),
            target_num_inference_steps=50,
        )

        # No DiT name or stage counts: the two points alone give c(N) = 2N + 1.
        assert uses["custom_refiner"] == {"blocks": (101,), "head": (1,)}
        assert not messages

    def test_largest_shape_at_one_step_count_logs_the_ratio_fallback(self, monkeypatch):
        messages = _debug_messages(monkeypatch)
        records = [
            _record(
                width=1280,
                num_inference_steps=2,
                layerwise_layer_uses={"transformer": {"blocks": (6,)}},
            ),
            *(
                _record(
                    num_inference_steps=steps,
                    layerwise_layer_uses={"transformer": {"blocks": (2 * steps,)}},
                )
                for steps in (2, 4)
            ),
        ]

        uses = estimate_layerwise_layer_uses(
            records=records, target_units=None, target_num_inference_steps=10
        )

        # The smaller shape's fit (20 calls) does not stand in for the largest.
        assert uses["transformer"]["blocks"] == (30,)
        assert any("transformer.blocks" in message for message in messages)


def _single_step_count_records():
    phases = {
        "0:TextEncodingStage:use:text_encoder": ("text_encoder",),
        "1:DenoisingStage:use:transformer": ("transformer",),
    }
    return [
        # Warm and cold requests at the largest shape, both at 2 steps.
        _record(
            num_inference_steps=2,
            total_duration_ms=1_200,
            stage_duration_ms={"TextEncodingStage": 100, "DenoisingStage": 1_000},
            step_duration_ms=(600, 200),
            phase_active_components=phases,
            layerwise_layer_uses={
                "transformer": {"blocks": (6, 6), "token_refiner": (1, 1)},
                "custom_refiner": {"blocks": (4,)},
            },
        ),
        _record(
            num_inference_steps=2,
            total_duration_ms=3_000,
            stage_duration_ms={"TextEncodingStage": 400, "DenoisingStage": 2_500},
            phase_active_components=phases,
            layerwise_layer_uses={
                "transformer": {"blocks": (7, 6), "token_refiner": (1, 1)}
            },
        ),
        # A smaller shape at 4 steps with declared per-stage iterations.
        _record(
            width=512,
            height=512,
            num_frames=1,
            num_inference_steps=4,
            total_duration_ms=500,
            stage_duration_ms={"PaintStage": 300, "DecodingStage": 100},
            stage_iterations={"PaintStage": (4, 30)},
            phase_used_components={"0:PaintStage:use:paint_dit": ("paint_dit",)},
            layerwise_layer_uses={"paint_dit": {"blocks": (9, 9), "head": (2, 2)}},
            layerwise_layer_uses_by_stage={
                "PaintStage": {"paint_dit": {"blocks": (4, 4), "head": (1, 1)}}
            },
        ),
    ]


_MAIN_TIMING_AT = {
    50: (
        63_000_000_000,
        {"TextEncodingStage": 400_000_000, "DenoisingStage": 62_500_000_000},
    ),
    8: (
        10_500_000_000,
        {"TextEncodingStage": 400_000_000, "DenoisingStage": 10_000_000_000},
    ),
}


@pytest.mark.parametrize(
    "target_units,steps,expected_uses",
    [
        (
            None,
            50,
            {
                "transformer": {"blocks": (175, 150), "token_refiner": (1, 1)},
                "custom_refiner": {"blocks": (4,)},
                "paint_dit": {"blocks": (35, 35), "head": (2, 2)},
            },
        ),
        (
            832 * 480 * 17,
            8,
            {
                "transformer": {"blocks": (28, 24), "token_refiner": (1, 1)},
                "custom_refiner": {"blocks": (4,)},
            },
        ),
    ],
)
def test_one_step_count_per_shape_matches_the_ratio_scaling_on_main(
    target_units, steps, expected_uses
):
    """Expected values are origin/main's output before the step-count fit.

    Runtime re-planning only has ordinary warmups, one step count per shape,
    so this path must stay bit-identical. These estimates therefore still
    pass against main; the debug log that marks the fallback is a separate
    test, so that this one keeps saying only "nothing moved".
    """
    records = _single_step_count_records()
    kwargs = dict(
        records=records, target_units=target_units, target_num_inference_steps=steps
    )

    uses = estimate_layerwise_layer_uses(**kwargs)
    request_ns, stage_ns, component_stages = estimate_default_workload_timing(**kwargs)

    assert uses == expected_uses
    assert (request_ns, stage_ns) == _MAIN_TIMING_AT[steps]
    assert component_stages == {
        "text_encoder": ("TextEncodingStage",),
        "transformer": ("DenoisingStage",),
    }


def test_one_step_count_per_shape_logs_the_fallback_once_per_estimator(monkeypatch):
    """Both estimators say they fell back, which main does not do."""
    messages = _debug_messages(monkeypatch)
    records = _single_step_count_records()
    kwargs = dict(records=records, target_units=None, target_num_inference_steps=50)

    estimate_layerwise_layer_uses(**kwargs)
    estimate_default_workload_timing(**kwargs)

    assert sum("two step counts" in message for message in messages) == 2


class TestEstimateDefaultWorkloadPeak:
    def test_same_shape_uses_measured_peak(self):
        record = _record()
        estimate = estimate_default_workload_peak_bytes(
            records=[record], target_units=record.workload_units()
        )
        assert estimate == record.peak_allocated_bytes

    def test_unknown_target_disables_estimation(self):
        # An unknown target would silently equate the capped warmup peak with
        # the serving peak and promote with no margin at all.
        record = _record()
        estimate = estimate_default_workload_peak_bytes(
            records=[record], target_units=None
        )
        assert estimate is None

    def test_single_capped_record_scales_only_the_activation_part(self):
        # Warmup capped to 832x480x17; Wan-class default is 704x1280x121.
        record = _record()
        target_units = 704 * 1280 * 121
        ratio = target_units / record.workload_units()
        assert ratio > 10  # the cap ratio this formula exists for

        estimate = estimate_default_workload_peak_bytes(
            records=[record], target_units=target_units
        )
        activation = record.peak_allocated_bytes - record.baseline_allocated_bytes
        expected = record.baseline_allocated_bytes + int(
            activation * ratio * ACTIVATION_EXTRAPOLATION_MARGIN
        )
        assert estimate == expected
        # Scaling the whole peak would inflate the estimate by the resident
        # weights times the cap ratio and adjustment would never trigger.
        naive = int(record.peak_allocated_bytes * ratio)
        assert estimate < naive

    def test_two_point_fit_separates_constant_from_linear(self):
        # Two calibration sizes let the estimator measure the slope instead
        # of assuming everything above the baseline scales. Under offload the
        # baseline is nearly empty, so the single-point formula would scale
        # the whole peak (~x13 here); the fit extrapolates only the measured
        # linear part.
        small = _record(num_frames=9, baseline_gib=1, peak_gib=14)
        large = _record(num_frames=17, baseline_gib=1, peak_gib=16)
        target_units = 1280 * 720 * 81

        estimate = estimate_default_workload_peak_bytes(
            records=[small, large], target_units=target_units
        )
        slope = (large.peak_allocated_bytes - small.peak_allocated_bytes) / (
            large.workload_units() - small.workload_units()
        )
        constant = large.peak_allocated_bytes - slope * large.workload_units()
        expected = int(
            constant + slope * target_units * ACTIVATION_EXTRAPOLATION_MARGIN
        )
        assert estimate == expected
        single_point = estimate_default_workload_peak_bytes(
            records=[large], target_units=target_units
        )
        assert estimate < single_point

    def test_negative_slope_falls_back_to_single_point_formula(self):
        small = _record(num_frames=9, peak_gib=16)
        large = _record(num_frames=17, peak_gib=14)
        target_units = 1280 * 720 * 81
        estimate = estimate_default_workload_peak_bytes(
            records=[small, large], target_units=target_units
        )
        fallback = max(
            estimate_default_workload_peak_bytes(
                records=[record], target_units=target_units
            )
            for record in (small, large)
        )
        assert estimate == fallback

    def test_baseline_drift_on_trailing_small_probe_keeps_two_point_fit(self):
        # A trailing smaller repeat probe can start with a slightly higher
        # baseline (e.g. conditioning cache entries stored during warmup).
        # Undoing that measured drift avoids falling through to a ~10x
        # single-point activation blowup on a flat phase.
        large = WarmupMemoryRecord(
            width=1280,
            height=704,
            num_frames=29,
            baseline_allocated_bytes=int(22.586 * GIB_BYTES),
            peak_allocated_bytes=int(25.027 * GIB_BYTES),
            succeeded=True,
        )
        trailing_small = WarmupMemoryRecord(
            width=1280,
            height=704,
            num_frames=17,
            baseline_allocated_bytes=int(22.625 * GIB_BYTES),
            peak_allocated_bytes=int(25.060 * GIB_BYTES),
            succeeded=True,
        )
        target_units = 1280 * 704 * 121
        estimate = estimate_default_workload_peak_bytes(
            records=[large, trailing_small],
            target_units=target_units,
            constant_weight_bytes=int(22.5 * GIB_BYTES),
        )
        assert estimate is not None
        assert estimate < 26 * GIB_BYTES

    def test_zero_device_growth_validation_preserves_baseline_reserve_shortfall(self):
        from sglang.multimodal_gen.runtime.managers.memory_managers.residency.orchestrator import (
            AutoResidencyController,
        )
        from sglang.multimodal_gen.runtime.managers.memory_managers.residency.types import (
            PLACEMENT_STATUS_ADJUSTED,
            PLACEMENT_STATUS_ROLLED_BACK,
            PLACEMENT_STATUS_VALIDATED,
        )

        # 16 GiB tight card where baseline component-offload already dips
        # 0.4 GiB into the 1.5 GiB reserve (observed_reserved=14.0 GiB vs
        # budget=15.1 GiB). Switching to snapshot-offload adds zero VRAM and
        # must validate unless validation worsens the baseline shortfall or
        # violates a frozen per-phase allocation limit (even by less than the
        # tolerated reserve deficit).
        phase_limits_gib = {"encode": 9.0, "denoise": 12.95}
        for val_reserved_gib, val_encode_gib, expected_status in [
            (14.0, 9.0, PLACEMENT_STATUS_VALIDATED),
            (14.3, 9.0, PLACEMENT_STATUS_ROLLED_BACK),
            (14.0, 9.3, PLACEMENT_STATUS_ROLLED_BACK),
        ]:
            mod = torch.nn.Linear(4, 4, bias=False)
            server_args = _StubResidencyArgs(
                host_pin_budget=HostPinBudget(
                    available_bytes=20 * GIB_BYTES, reserve_bytes=0
                )
            )
            current = _target(
                "transformer",
                mode=COMPONENT_OFFLOAD,
                target=COMPONENT_OFFLOAD,
                current_placement=True,
                h2d_gib=0,
            )
            snap = _target(
                "transformer",
                mode=COMPONENT_OFFLOAD,
                target=SNAPSHOT_OFFLOAD,
                h2d_gib=11,
                pinned_host_delta_gib=11,
            )
            apply_report = _report(
                budget_gib=15.1,
                estimated_gib=12.95,
                observed_reserved_gib=14.0,
                target_workload_measured=True,
                host_pin_capacity_gib=20,
                phase_peaks_gib={"encode": 9.0, "denoise": 12.95},
                phase_components={"encode": (), "denoise": ("transformer",)},
                phase_allocation_limits_gib=phase_limits_gib,
                candidates=[current, snap],
                estimated_request_duration_ns=4_000_000_000,
                candidate_latency_savings_ns={
                    current.option_key(): 0,
                    snap.option_key(): 1_000_000_000,
                },
            )
            val_report = _report(
                budget_gib=15.1,
                estimated_gib=12.95,
                observed_reserved_gib=val_reserved_gib,
                target_workload_measured=True,
                phase_peaks_gib={"encode": val_encode_gib, "denoise": 12.95},
                phase_components={"encode": (), "denoise": ("transformer",)},
                phase_allocation_limits_gib=phase_limits_gib,
                candidates=[],
            )
            reports = iter([apply_report, val_report])
            controller = AutoResidencyController(
                rank=0,
                is_output_rank=True,
                server_args=server_args,
                get_modules=lambda: {"transformer": mod},
                build_report=lambda **_: next(reports),
                all_gather=lambda item: [item],
                invalidate_strategies=lambda _names: None,
                resolve_workload=lambda _args: DefaultWorkload(1024, 1024, 1, 9),
            )
            apply_resp = controller.apply_round([_record()], validate_only=False)
            assert apply_resp.output["status"] == PLACEMENT_STATUS_ADJUSTED
            assert server_args.residency_mode("transformer") == SNAPSHOT_OFFLOAD
            val_resp = controller.apply_round([_record()], validate_only=True)
            assert val_resp.output["status"] == expected_status
            expected_mode = (
                SNAPSHOT_OFFLOAD
                if expected_status == PLACEMENT_STATUS_VALIDATED
                else COMPONENT_OFFLOAD
            )
            assert server_args.residency_mode("transformer") == expected_mode

    def test_weight_floor_prevents_scaling_constant_component_memory(self):
        small = WarmupMemoryRecord(
            width=832,
            height=480,
            num_frames=9,
            baseline_allocated_bytes=GIB_BYTES,
            peak_allocated_bytes=int(29.5 * GIB_BYTES),
            succeeded=True,
        )
        large = WarmupMemoryRecord(
            width=832,
            height=480,
            num_frames=17,
            baseline_allocated_bytes=GIB_BYTES,
            peak_allocated_bytes=int(29.4 * GIB_BYTES),
            succeeded=True,
        )
        target_units = 1024 * 1024 * 81

        estimate = estimate_default_workload_peak_bytes(
            records=[small, large],
            target_units=target_units,
            constant_weight_bytes=int(29.4 * GIB_BYTES),
        )
        fallback_without_weights = estimate_default_workload_peak_bytes(
            records=[small, large], target_units=target_units
        )

        assert estimate < 50 * GIB_BYTES
        assert estimate < fallback_without_weights

    def test_covering_measurement_bounds_the_target(self):
        capped = _record(num_frames=17, peak_gib=12)
        full = _record(width=1280, height=720, num_frames=81, peak_gib=30)
        estimate = estimate_default_workload_peak_bytes(
            records=[capped, full], target_units=1280 * 720 * 81
        )
        assert estimate == full.peak_allocated_bytes

    def test_multiple_records_take_the_max(self):
        low = _record(peak_gib=12)
        high = _record(peak_gib=20)
        estimate = estimate_default_workload_peak_bytes(
            records=[low, high], target_units=low.workload_units()
        )
        assert estimate == high.peak_allocated_bytes

    def test_failure_at_the_target_size_disables_estimation(self):
        good = _record(num_frames=9, peak_gib=8)
        failed = _record(num_frames=17, succeeded=False)
        assert (
            estimate_default_workload_peak_bytes(
                records=[good, failed], target_units=failed.workload_units()
            )
            is None
        )

    def test_failure_below_the_target_size_disables_estimation(self):
        good = _record(num_frames=9, peak_gib=8)
        failed = _record(num_frames=17, succeeded=False)
        assert (
            estimate_default_workload_peak_bytes(
                records=[good, failed], target_units=failed.workload_units() * 2
            )
            is None
        )

    def test_failure_above_the_target_size_is_dropped(self):
        good = _record(num_frames=9, peak_gib=8)
        failed = _record(num_frames=81, succeeded=False)
        estimate = estimate_default_workload_peak_bytes(
            records=[good, failed], target_units=good.workload_units()
        )
        assert estimate == good.peak_allocated_bytes

    def test_no_records_disables_estimation(self):
        assert (
            estimate_default_workload_peak_bytes(records=[], target_units=None) is None
        )

    def test_phase_estimation_preserves_active_component_membership(self):
        small = _record(num_frames=9, peak_gib=30)
        large = _record(num_frames=17, peak_gib=32)
        small = WarmupMemoryRecord(
            width=small.width,
            height=small.height,
            num_frames=small.num_frames,
            baseline_allocated_bytes=small.baseline_allocated_bytes,
            peak_allocated_bytes=small.peak_allocated_bytes,
            succeeded=small.succeeded,
            phase_peak_allocated_bytes={"denoise": 30 * GIB_BYTES},
            phase_active_components={"denoise": ("transformer",)},
        )
        large = WarmupMemoryRecord(
            width=large.width,
            height=large.height,
            num_frames=large.num_frames,
            baseline_allocated_bytes=large.baseline_allocated_bytes,
            peak_allocated_bytes=large.peak_allocated_bytes,
            succeeded=large.succeeded,
            phase_peak_allocated_bytes={"denoise": 32 * GIB_BYTES},
            phase_active_components={"denoise": ("transformer",)},
        )

        peaks, active, used, _, _ = estimate_workload_phase_peaks(
            records=[small, large],
            target_units=832 * 480 * 81,
            component_weight_bytes={"transformer": 28 * GIB_BYTES},
        )

        assert peaks["denoise"] >= 32 * GIB_BYTES
        assert active == {"denoise": ("transformer",)}
        assert used == active

    def test_phase_estimation_uses_allocated_peak(self):
        record = WarmupMemoryRecord(
            width=1024,
            height=1024,
            num_frames=1,
            baseline_allocated_bytes=5 * GIB_BYTES,
            peak_allocated_bytes=12 * GIB_BYTES,
            succeeded=True,
            phase_peak_allocated_bytes={"denoise": 11 * GIB_BYTES},
            phase_active_components={"denoise": ("transformer",)},
        )

        peaks, _, _, _, _ = estimate_workload_phase_peaks(
            records=[record],
            target_units=record.workload_units(),
            component_weight_bytes={"transformer": 10 * GIB_BYTES},
        )

        assert peaks["denoise"] == 11 * GIB_BYTES

    def test_phase_estimation_preserves_full_weight_transition_components(self):
        record = WarmupMemoryRecord(
            width=1024,
            height=1024,
            num_frames=1,
            baseline_allocated_bytes=2 * GIB_BYTES,
            peak_allocated_bytes=4 * GIB_BYTES,
            succeeded=True,
            phase_peak_allocated_bytes={"lora_switch": 4 * GIB_BYTES},
            phase_full_weight_transition_components={"lora_switch": ("transformer",)},
        )

        peaks, _, _, _, transitions = estimate_workload_phase_peaks(
            records=[record],
            target_units=record.workload_units(),
            component_weight_bytes={"transformer": 2 * GIB_BYTES},
        )

        assert peaks == {"lora_switch": 4 * GIB_BYTES}
        assert transitions == {"lora_switch": ("transformer",)}

    def test_phase_estimation_prefers_target_layout_over_smaller_warmup(self):
        small = WarmupMemoryRecord(
            width=256,
            height=256,
            num_frames=9,
            baseline_allocated_bytes=2 * GIB_BYTES,
            peak_allocated_bytes=30 * GIB_BYTES,
            succeeded=True,
            phase_peak_allocated_bytes={"denoise": 30 * GIB_BYTES},
            phase_active_components={"denoise": ()},
        )
        target = WarmupMemoryRecord(
            width=768,
            height=512,
            num_frames=25,
            baseline_allocated_bytes=2 * GIB_BYTES,
            peak_allocated_bytes=48 * GIB_BYTES,
            succeeded=True,
            phase_peak_allocated_bytes={"denoise": 48 * GIB_BYTES},
            phase_active_components={"denoise": ("transformer",)},
        )

        peaks, active, used, _, _ = estimate_workload_phase_peaks(
            records=[small, target],
            target_units=target.workload_units(),
            component_weight_bytes={"transformer": 40 * GIB_BYTES},
        )

        assert peaks == {"denoise": 48 * GIB_BYTES}
        assert active == {"denoise": ("transformer",)}
        assert used == active

    def test_phase_estimation_keeps_distinct_active_layouts_separate(self):
        transformer_phase = WarmupMemoryRecord(
            width=768,
            height=512,
            num_frames=25,
            baseline_allocated_bytes=2 * GIB_BYTES,
            peak_allocated_bytes=48 * GIB_BYTES,
            succeeded=True,
            phase_peak_allocated_bytes={"denoise": 48 * GIB_BYTES},
            phase_active_components={"denoise": ("transformer",)},
        )
        encoder_phase = WarmupMemoryRecord(
            width=768,
            height=512,
            num_frames=25,
            baseline_allocated_bytes=2 * GIB_BYTES,
            peak_allocated_bytes=20 * GIB_BYTES,
            succeeded=True,
            phase_peak_allocated_bytes={"denoise": 20 * GIB_BYTES},
            phase_active_components={"denoise": ("text_encoder",)},
        )

        peaks, active, used, _, _ = estimate_workload_phase_peaks(
            records=[transformer_phase, encoder_phase],
            target_units=transformer_phase.workload_units(),
            component_weight_bytes={
                "transformer": 40 * GIB_BYTES,
                "text_encoder": 10 * GIB_BYTES,
            },
        )

        assert peaks == {
            "denoise:layout:0": 20 * GIB_BYTES,
            "denoise:layout:1": 48 * GIB_BYTES,
        }
        assert active == {
            "denoise:layout:0": ("text_encoder",),
            "denoise:layout:1": ("transformer",),
        }
        assert used == active

    def test_failed_probe_preserves_phase_layouts_for_recovery(self):
        records = [
            WarmupMemoryRecord(
                width=512,
                height=512,
                num_frames=1,
                baseline_allocated_bytes=20 * GIB_BYTES,
                peak_allocated_bytes=peak_gib * GIB_BYTES,
                succeeded=False,
                phase_peak_allocated_bytes={"denoise": phase_gib * GIB_BYTES},
                phase_active_components={"denoise": (name,)},
                phase_used_components={"denoise": (name,)},
            )
            for name, peak_gib, phase_gib in (
                ("transformer", 30, 29),
                ("transformer_2", 31, 31),
            )
        ]

        peak, phases, active, used, _, _ = measured_failed_workload_phase_peaks(
            records=records, target_units=records[0].workload_units()
        )

        assert peak == 31 * GIB_BYTES
        assert phases == {
            "denoise:layout:0": 29 * GIB_BYTES,
            "denoise:layout:1": 31 * GIB_BYTES,
        }
        assert set(active.values()) == {("transformer",), ("transformer_2",)}
        assert used == active

    def test_phase_estimation_keeps_distinct_prefetch_layouts_separate(self):
        records = [
            WarmupMemoryRecord(
                width=768,
                height=512,
                num_frames=25,
                baseline_allocated_bytes=2 * GIB_BYTES,
                peak_allocated_bytes=peak_gib * GIB_BYTES,
                succeeded=True,
                phase_peak_allocated_bytes={"encode": peak_gib * GIB_BYTES},
                phase_active_components={"encode": ("text_encoder", *prefetched)},
                phase_used_components={"encode": ("text_encoder",)},
                phase_prefetched_components={"encode": prefetched}
                if prefetched
                else {},
            )
            for peak_gib, prefetched in ((20, ()), (30, ("transformer",)))
        ]

        peaks, active, used, prefetched, _ = estimate_workload_phase_peaks(
            records=records,
            target_units=records[0].workload_units(),
            component_weight_bytes={
                "transformer": 10 * GIB_BYTES,
                "text_encoder": 8 * GIB_BYTES,
            },
        )

        assert peaks == {
            "encode:layout:0": 20 * GIB_BYTES,
            "encode:layout:1": 30 * GIB_BYTES,
        }
        assert set(active.values()) == {
            ("text_encoder",),
            ("text_encoder", "transformer"),
        }
        assert set(used.values()) == {("text_encoder",)}
        assert set(prefetched.values()) == {(), ("transformer",)}


def _candidate(
    name: str,
    *,
    mode: str = COMPONENT_OFFLOAD,
    weight_gib: int = 10,
    h2d_gib: int | None = None,
) -> ResidencyTarget:
    layerwise = mode == LAYERWISE_OFFLOAD
    return ResidencyTarget(
        component_name=name,
        residency_mode=mode,
        target_resident_weight_bytes=weight_gib * GIB_BYTES,
        h2d_bytes_per_request=(h2d_gib if h2d_gib is not None else weight_gib)
        * GIB_BYTES,
        target_layerwise_resident_layers=(1,) if layerwise else None,
        target_layerwise_pinned_layers=((),) if layerwise else None,
        permanent_residency=True,
        active_device_delta_bytes=0,
        inactive_device_delta_bytes=weight_gib * GIB_BYTES,
    )


def _report(
    *,
    rank: int = 0,
    budget_gib: float = 100,
    estimated_gib: float | None = 50,
    planning_headroom_correction_gib: int = 0,
    peak_allocation_limit_gib: float | None = None,
    phase_allocation_limits_gib: dict[str, float] | None = None,
    observed_reserved_gib: float = 0,
    candidates: list[ResidencyTarget] | None = None,
    skip_reason: str | None = None,
    phase_peaks_gib: dict[str, float] | None = None,
    phase_components: dict[str, tuple[str, ...]] | None = None,
    phase_present_components: dict[str, tuple[str, ...]] | None = None,
    phase_prefetched_components: dict[str, tuple[str, ...]] | None = None,
    phase_full_weight_transition_components: dict[str, tuple[str, ...]] | None = None,
    component_weight_gib: dict[str, int] | None = None,
    component_active_weight_gib: dict[str, int] | None = None,
    node_rank: int = 0,
    pinned_host_gib: int = 0,
    host_pin_capacity_gib: int = 0,
    host_transition_headroom_gib: int = 0,
    device_transition_allocated_gib: int = 0,
    target_workload_measured: bool = False,
    estimated_request_duration_ns: int = 0,
    measured_request_duration_ns: int = 0,
    candidate_latency_savings_ns: dict[str, int] | None = None,
    warmup_oom: bool = False,
    require_feasible_placement: bool = False,
) -> RankResidencyReport:
    return RankResidencyReport(
        rank=rank,
        budget_bytes=int(budget_gib * GIB_BYTES),
        estimated_peak_bytes=(
            None if estimated_gib is None else int(estimated_gib * GIB_BYTES)
        ),
        planning_headroom_correction_bytes=(
            planning_headroom_correction_gib * GIB_BYTES
        ),
        peak_allocation_limit_bytes=(
            None
            if peak_allocation_limit_gib is None
            else int(peak_allocation_limit_gib * GIB_BYTES)
        ),
        phase_allocation_limit_bytes={
            name: int(value * GIB_BYTES)
            for name, value in (phase_allocation_limits_gib or {}).items()
        },
        target_workload_measured=target_workload_measured,
        observed_reserved_bytes=observed_reserved_gib * GIB_BYTES,
        estimated_peak_bytes_by_phase={
            name: int(value * GIB_BYTES)
            for name, value in (phase_peaks_gib or {}).items()
        },
        active_components_by_phase=(
            phase_present_components
            if phase_present_components is not None
            else phase_components or {}
        ),
        used_components_by_phase=phase_components or {},
        prefetched_components_by_phase=phase_prefetched_components or {},
        full_weight_transition_components_by_phase=(
            phase_full_weight_transition_components or {}
        ),
        current_device_weight_bytes_by_component={
            name: value * GIB_BYTES
            for name, value in (component_weight_gib or {}).items()
        },
        current_active_weight_bytes_by_component={
            name: value * GIB_BYTES
            for name, value in (component_active_weight_gib or {}).items()
        },
        node_rank=node_rank,
        pinned_host_bytes=pinned_host_gib * GIB_BYTES,
        host_pin_capacity_bytes=host_pin_capacity_gib * GIB_BYTES,
        host_transition_headroom_bytes=(host_transition_headroom_gib * GIB_BYTES),
        device_transition_allocated_bytes=(device_transition_allocated_gib * GIB_BYTES),
        estimated_request_duration_ns=estimated_request_duration_ns,
        measured_request_duration_ns=measured_request_duration_ns,
        candidate_latency_savings_ns=candidate_latency_savings_ns or {},
        candidates=candidates if candidates is not None else [_candidate("vae")],
        warmup_oom=warmup_oom,
        require_feasible_placement=require_feasible_placement,
        skip_reason=skip_reason,
    )


def _target(
    name: str = "transformer",
    *,
    mode: str = LAYERWISE_OFFLOAD,
    target: str | None = None,
    resident_gib: float = 0,
    h2d_gib: float = 0,
    device_gib: float = 0,
    layers: tuple[int, ...] | None = None,
    pinned: tuple[tuple[int, ...], ...] | None = None,
    **fields,
) -> ResidencyTarget:
    """A complete target state; other ``<field>_gib`` keywords set ``<field>_bytes``."""
    for key in [key for key in fields if key.endswith("_gib")]:
        fields[key.removesuffix("_gib") + "_bytes"] = int(fields.pop(key) * GIB_BYTES)
    if layers is not None and pinned is None:
        pinned = ((),) * len(layers)
    return ResidencyTarget(
        component_name=name,
        residency_mode=mode,
        target_residency_mode=target,
        target_resident_weight_bytes=int(resident_gib * GIB_BYTES),
        h2d_bytes_per_request=int(h2d_gib * GIB_BYTES),
        target_device_weight_bytes=int(device_gib * GIB_BYTES),
        target_layerwise_resident_layers=layers,
        target_layerwise_pinned_layers=pinned,
        **fields,
    )


def _transition_targets(mode: str = COMPONENT_OFFLOAD) -> list[ResidencyTarget]:
    current_layers = (0,) if mode == LAYERWISE_OFFLOAD else None
    return [
        _target(
            mode=mode,
            target=mode,
            layers=current_layers,
            current_placement=True,
        ),
        _target(
            mode=mode,
            target=LAYERWISE_OFFLOAD,
            resident_gib=1,
            h2d_gib=100,
            device_gib=1,
            layers=(1,),
            active_device_delta_gib=1,
            inactive_device_delta_gib=1,
        ),
        _target(
            mode=mode,
            target=RESIDENT,
            resident_gib=40,
            device_gib=40,
            permanent_residency=True,
            inactive_device_delta_gib=40,
        ),
    ]


def _targets_of(candidates, mode: str, layers=None) -> list[ResidencyTarget]:
    return [
        candidate
        for candidate in candidates
        if candidate.target_mode() == mode
        and (layers is None or candidate.target_layerwise_resident_layers == layers)
    ]


def _plan(**report) -> AutoResidencyPlan:
    return plan_auto_residency(reports=[_report(**report)])


class TestResolveMeasuredDefaultWorkload:
    def test_uses_effective_warmup_resolution_for_implicit_image_size(self):
        workload = DefaultWorkload(
            width=None,
            height=None,
            num_frames=1,
            num_inference_steps=40,
        )

        resolved = resolve_measured_default_workload(
            workload,
            [
                _record(width=512, height=512),
                _record(width=1024, height=1024),
            ],
        )

        assert resolved == DefaultWorkload(
            width=1024,
            height=1024,
            num_frames=1,
            num_inference_steps=40,
        )

    def test_keeps_default_frames_when_warmup_caps_video(self):
        workload = DefaultWorkload(
            width=None,
            height=None,
            num_frames=81,
            num_inference_steps=30,
        )

        resolved = resolve_measured_default_workload(
            workload, [_record(width=832, height=480, num_frames=17)]
        )

        assert resolved.num_frames == 81

    def test_does_not_replace_explicit_default_shape(self):
        workload = DefaultWorkload(
            width=1280,
            height=720,
            num_frames=81,
            num_inference_steps=30,
        )

        assert (
            resolve_measured_default_workload(
                workload, [_record(width=512, height=512)]
            )
            is workload
        )


class TestPlanAutoResidency:
    def test_smaller_phase_with_tighter_frozen_limit_remains_binding(self):
        plan = plan_auto_residency(
            reports=[
                _report(
                    budget_gib=180,
                    estimated_gib=50,
                    peak_allocation_limit_gib=50,
                    phase_allocation_limits_gib={"encode": 50, "wide": 30, "tight": 20},
                    phase_peaks_gib={"encode": 50, "wide": 29, "tight": 20},
                    phase_components={
                        "encode": ("encoder",),
                        "wide": ("transformer",),
                        "tight": ("transformer",),
                    },
                    candidates=[_candidate("encoder", weight_gib=1)],
                )
            ]
        )
        assert not plan.changes
        assert plan.resource_budget_bytes["gpu:rank0:tight"] == 0

    @pytest.mark.parametrize("suffix", ["", ":layout:0"])
    def test_encoding_headroom_cannot_increase_a_cached_denoising_request(self, suffix):
        plan = plan_auto_residency(
            reports=[
                _report(
                    budget_gib=180,
                    estimated_gib=30,
                    peak_allocation_limit_gib=30,
                    phase_allocation_limits_gib={"denoise": 20, "encode": 30},
                    phase_peaks_gib={f"denoise{suffix}": 20, "encode": 30},
                    phase_components={
                        f"denoise{suffix}": ("transformer",),
                        "encode": ("encoder",),
                    },
                    candidates=[_candidate("encoder", weight_gib=5)],
                )
            ]
        )
        assert not plan.changes

    @pytest.mark.parametrize(
        "report,expected_gib",
        [
            # A phase limit binds below the global allocation limit.
            *(
                (
                    dict(
                        estimated_gib=30,
                        peak_allocation_limit_gib=30,
                        phase_allocation_limits_gib={"denoise": 20},
                        phase_peaks_gib={f"denoise{suffix}": 25},
                    ),
                    5,
                )
                for suffix in ("", ":layout:0")
            ),
            # The allocated limit is checked apart from the reserved pool.
            *(
                (
                    dict(
                        estimated_gib=allocated_gib,
                        peak_allocation_limit_gib=20,
                        observed_reserved_gib=30,
                        target_workload_measured=True,
                    ),
                    expected_gib,
                )
                for allocated_gib, expected_gib in ((20, 0), (21, 1))
            ),
        ],
    )
    def test_validation_enforces_allocation_limits(self, report, expected_gib):
        shortfall = current_placement_reserve_shortfall_bytes(
            [_report(budget_gib=180, **report)]
        )
        assert shortfall == expected_gib * GIB_BYTES

    @pytest.mark.parametrize(
        "peak_gib,limit_gib,expected", [(30, 30, False), (20, 30, True)]
    )
    def test_allocated_peak_budget_limits_resident_promotions(
        self, peak_gib, limit_gib, expected
    ):
        plan = plan_auto_residency(
            reports=[
                _report(
                    budget_gib=180,
                    estimated_gib=limit_gib,
                    peak_allocation_limit_gib=limit_gib,
                    phase_peaks_gib={"denoise": peak_gib, "encode": limit_gib},
                    phase_components={
                        "denoise": ("transformer",),
                        "encode": ("encoder",),
                    },
                    candidates=[_candidate("encoder", weight_gib=5)],
                )
            ]
        )
        assert bool(plan.changes) is expected

    def test_allocated_peak_budget_must_fit_every_rank(self):
        plan = plan_auto_residency(
            reports=[
                _report(
                    rank=rank,
                    budget_gib=180,
                    estimated_gib=peak,
                    peak_allocation_limit_gib=30,
                    candidates=[_candidate("encoder", weight_gib=5)],
                )
                for rank, peak in [(0, 10), (1, 30)]
            ]
        )
        assert not plan.changes

    def test_allocated_peak_budget_also_limits_materialization(self):
        candidate = _target(
            "encoder",
            mode=COMPONENT_OFFLOAD,
            target=RESIDENT,
            resident_gib=5,
            h2d_gib=5,
            device_transition_delta_gib=5,
        )
        plan = plan_auto_residency(
            reports=[
                _report(
                    budget_gib=180,
                    estimated_gib=10,
                    peak_allocation_limit_gib=20,
                    device_transition_allocated_gib=19,
                    candidates=[candidate],
                )
            ]
        )
        assert not plan.changes

    def test_rank_skip_reason_propagates(self):
        plan = plan_auto_residency(
            reports=[_report(), _report(rank=1, skip_reason="no measurements")]
        )
        assert plan.skip_reason == "rank 1: no measurements"

    def test_missing_estimate_skips(self):
        plan = _plan(estimated_gib=None)
        assert plan.skip_reason is not None

    def test_worst_case_aggregation_across_ranks(self):
        plan = plan_auto_residency(
            reports=[
                _report(rank=0, budget_gib=100, estimated_gib=40),
                _report(rank=1, budget_gib=80, estimated_gib=60),
            ]
        )
        assert plan.budget_bytes == 80 * GIB_BYTES
        assert plan.estimated_peak_bytes == 60 * GIB_BYTES

    def test_reserve_has_absolute_floor(self):
        # 10% of a 20 GiB budget is 2 GiB; the floor must lift it to 4 GiB.
        plan = _plan(budget_gib=20, estimated_gib=10)
        assert plan.reserve_bytes == MIN_VRAM_RESERVE_BYTES

    def test_reserve_floor_is_capped_on_a_small_card(self):
        # Keep enough room for unmeasured activations without applying the
        # datacenter-card 4 GiB floor verbatim.
        plan = _plan(budget_gib=10, estimated_gib=4)
        assert plan.reserve_bytes == 3 * GIB_BYTES

    def test_target_workload_measurement_uses_tighter_reserve(self):
        plan = _plan(budget_gib=100, estimated_gib=50, target_workload_measured=True)
        assert plan.reserve_bytes == 5 * GIB_BYTES

    def test_target_workload_measurement_is_replica_wide(self):
        candidate = _candidate("vae", weight_gib=1)
        plan = plan_auto_residency(
            reports=[
                _report(
                    rank=0,
                    budget_gib=100,
                    estimated_gib=50,
                    candidates=[candidate],
                    target_workload_measured=True,
                ),
                _report(
                    rank=1,
                    budget_gib=140,
                    estimated_gib=70,
                    candidates=[candidate],
                ),
            ]
        )

        assert plan.reserve_bytes == 7 * GIB_BYTES
        assert plan.resource_budget_bytes["gpu:rank0:request"] == 45 * GIB_BYTES
        assert plan.resource_budget_bytes["gpu:rank1:request"] == 63 * GIB_BYTES

    def test_optimizes_promotion_by_h2d_savings(self):
        # dit saves 25 GiB x 50 steps per request; text_encoder saves 30 GiB
        # once. dit must be promoted first, after which the text encoder no
        # longer fits (50 + 25 + 30 + 10 > 100).
        candidates = [
            _candidate("text_encoder", weight_gib=30),
            _candidate("dit", mode=LAYERWISE_OFFLOAD, weight_gib=25, h2d_gib=25 * 50),
        ]
        plan = _plan(budget_gib=100, estimated_gib=50, candidates=candidates)
        assert [c.component_name for c in plan.changes] == ["dit"]

    def test_output_rank_timing_applies_to_untimed_peer_ranks(self):
        transformer = _candidate(
            "transformer",
            mode=LAYERWISE_OFFLOAD,
            weight_gib=40,
            h2d_gib=40 * 40,
        )
        text_encoder = _candidate("text_encoder", weight_gib=8, h2d_gib=8)
        candidates = [transformer, text_encoder]
        timing = {
            transformer.option_key(): 10_000_000_000,
            text_encoder.option_key(): 83_000_000,
        }

        plan = plan_auto_residency(
            reports=[
                _report(
                    rank=0,
                    budget_gib=80,
                    estimated_gib=20,
                    candidates=candidates,
                    estimated_request_duration_ns=66_000_000_000,
                    candidate_latency_savings_ns=timing,
                ),
                _report(
                    rank=1,
                    budget_gib=80,
                    estimated_gib=20,
                    candidates=candidates,
                ),
            ]
        )

        assert [candidate.component_name for candidate in plan.changes] == [
            "transformer",
            "text_encoder",
        ]

    def test_smaller_component_still_fits_after_skipping_a_big_one(self):
        candidates = [
            _candidate("text_encoder", weight_gib=45, h2d_gib=100),
            _candidate("vae", weight_gib=5, h2d_gib=5),
        ]
        plan = _plan(budget_gib=100, estimated_gib=50, candidates=candidates)
        assert [c.component_name for c in plan.changes] == ["vae"]

    def test_consensus_requires_component_on_every_rank(self):
        plan = plan_auto_residency(
            reports=[
                _report(
                    rank=0,
                    candidates=[_candidate("vae"), _candidate("text_encoder")],
                ),
                _report(rank=1, candidates=[_candidate("vae", weight_gib=12)]),
            ]
        )
        names = [c.component_name for c in plan.changes]
        assert names == ["vae"]
        # worst-case size across ranks
        assert plan.changes[0].target_resident_weight_bytes == 12 * GIB_BYTES

    def test_no_candidates_skips(self):
        plan = _plan(candidates=[])
        assert plan.skip_reason is not None

    def test_component_active_phase_is_not_double_counted(self):
        # Cosmos3-Super TP2: the 66 GiB denoise peak already includes the
        # roughly 60 GiB/rank DiT. Keeping it resident adds those bytes only
        # to the 4 GiB idle phase, matching the measured 73 GiB resident peak
        # instead of inventing a 126 GiB denoise peak.
        plan = _plan(
            budget_gib=139,
            estimated_gib=66,
            candidates=[_candidate("transformer", weight_gib=60)],
            phase_peaks_gib={"denoise": 66, "idle": 4},
            phase_components={"denoise": ("transformer",), "idle": ()},
        )

        assert [candidate.component_name for candidate in plan.changes] == [
            "transformer"
        ]

    def test_async_prefetch_presence_is_not_charged_twice(self):
        offload = _target(
            mode=COMPONENT_OFFLOAD,
            target=COMPONENT_OFFLOAD,
            current_placement=True,
        )
        resident = _target(
            mode=COMPONENT_OFFLOAD,
            target=RESIDENT,
            resident_gib=42,
            h2d_gib=42,
            device_gib=42,
            inactive_device_delta_gib=42,
            present_device_delta_gib=0,
        )
        plan = _plan(
            budget_gib=95,
            estimated_gib=50,
            target_workload_measured=True,
            phase_peaks_gib={"text_and_prefetch": 50, "denoise": 50},
            phase_components={
                "text_and_prefetch": ("text_encoder",),
                "denoise": ("transformer",),
            },
            phase_present_components={
                "text_and_prefetch": ("text_encoder", "transformer"),
                "denoise": ("transformer",),
            },
            phase_prefetched_components={"text_and_prefetch": ("transformer",)},
            candidates=[offload, resident],
        )

        assert [candidate.option_key() for candidate in plan.changes] == [
            "transformer:resident"
        ]

    def test_request_end_residency_is_carried_into_the_next_request(self):
        text_offload = _target(
            "text_encoder",
            target=LAYERWISE_OFFLOAD,
            layers=(0,),
            current_placement=True,
        )
        text_resident = _target(
            "text_encoder",
            target=RESIDENT,
            resident_gib=20,
            h2d_gib=20,
            device_gib=20,
            layers=(48,),
            active_device_delta_gib=20,
            inactive_device_delta_gib=20,
        )

        plan = _plan(
            budget_gib=80,
            estimated_gib=40,
            target_workload_measured=True,
            phase_peaks_gib={"text_encode": 30, "idle": 40},
            phase_components={"text_encode": ("text_encoder",), "idle": ()},
            phase_present_components={
                "text_encode": ("text_encoder",),
                "idle": ("transformer",),
            },
            component_weight_gib={"transformer": 40},
            candidates=[text_offload, text_resident],
        )

        # The first warmup encoded text before the retained DiT existed. The
        # next request starts with that 40 GiB DiT, so a resident encoder would
        # need 90 GiB before the explicit reserve and is not feasible.
        assert plan.changes == []

    def test_other_phase_can_block_component_residency(self):
        plan = _plan(
            budget_gib=139,
            estimated_gib=90,
            candidates=[_candidate("transformer", weight_gib=60)],
            phase_peaks_gib={"denoise": 66, "decode": 90},
            phase_components={"denoise": ("transformer",), "decode": ()},
        )

        assert not plan.changes

    def test_inactive_phase_charges_full_permanent_target(self):
        layerwise = _target(
            "text_encoder",
            target=LAYERWISE_OFFLOAD,
            layers=(0,),
            current_placement=True,
        )
        resident = _target(
            "text_encoder",
            target=RESIDENT,
            resident_gib=20,
            h2d_gib=20,
            device_gib=25,
            layers=(48,),
            permanent_residency=True,
            inactive_device_delta_gib=20,
        )

        plan = _plan(
            budget_gib=80,
            estimated_gib=55,
            target_workload_measured=True,
            phase_peaks_gib={"denoise": 55},
            candidates=[layerwise, resident],
        )

        # The managed-layer delta would fit in the 21 GiB post-reserve
        # headroom, but the complete permanent 25 GiB footprint does not.
        assert plan.changes == []

    def test_unmaterialized_weight_update_charges_full_layerwise_target(self):
        plan = _plan(
            budget_gib=90,
            estimated_gib=50,
            target_workload_measured=True,
            phase_peaks_gib={"lora_switch": 50},
            phase_present_components={"lora_switch": (), "idle": ("transformer",)},
            phase_full_weight_transition_components={"lora_switch": ("transformer",)},
            candidates=_transition_targets(COMPONENT_OFFLOAD),
        )

        assert plan.changes == []

    def test_measured_component_transition_does_not_double_count_weights(self):
        plan = _plan(
            budget_gib=90,
            estimated_gib=50,
            target_workload_measured=True,
            phase_peaks_gib={"lora_switch": 50},
            phase_present_components={"lora_switch": ("transformer",)},
            phase_full_weight_transition_components={"lora_switch": ("transformer",)},
            candidates=_transition_targets(COMPONENT_OFFLOAD),
        )

        assert [candidate.target_mode() for candidate in plan.changes] == [
            LAYERWISE_OFFLOAD
        ]

    def test_materialized_layerwise_transition_does_not_double_count_weights(self):
        plan = _plan(
            budget_gib=90,
            estimated_gib=50,
            target_workload_measured=True,
            phase_peaks_gib={"lora_switch": 50},
            phase_full_weight_transition_components={"lora_switch": ("transformer",)},
            candidates=_transition_targets(LAYERWISE_OFFLOAD),
        )

        assert [candidate.target_mode() for candidate in plan.changes] == [
            LAYERWISE_OFFLOAD
        ]

    def test_reports_reserve_shortfall_for_a_newly_calibrated_placement(self):
        plan = _plan(
            budget_gib=30,
            estimated_gib=28,
            target_workload_measured=True,
            phase_peaks_gib={"decode": 28},
        )

        assert plan.current_placement_reserve_shortfall_bytes == GIB_BYTES

    def test_validation_checks_measured_placement_without_candidate_frontier(self):
        report = _report(
            budget_gib=30,
            estimated_gib=20,
            target_workload_measured=True,
            phase_peaks_gib={"decode": 28},
        )

        assert current_placement_reserve_shortfall_bytes([report]) == GIB_BYTES

    def test_validation_preserves_reserve_beyond_allocator_mapped_footprint(self):
        report = _report(
            budget_gib=80,
            estimated_gib=60,
            observed_reserved_gib=78,
            target_workload_measured=True,
        )

        assert current_placement_reserve_shortfall_bytes([report]) == 2 * GIB_BYTES

    def test_unobserved_later_component_gets_a_conservative_phase(self):
        first_transformer = _candidate("first_transformer", weight_gib=26, h2d_gib=100)
        second_transformer = _target(
            "second_transformer",
            resident_gib=26,
            h2d_gib=90,
            layers=(40,),
            active_device_delta_gib=26,
            inactive_device_delta_gib=0,
        )
        plan = _plan(
            budget_gib=80,
            estimated_gib=30,
            candidates=[first_transformer, second_transformer],
            phase_peaks_gib={"early_denoise": 30},
            phase_components={"early_denoise": ("first_transformer",)},
        )

        assert [candidate.component_name for candidate in plan.changes] == [
            "first_transformer"
        ]
        assert "gpu:rank0:unobserved:second_transformer" in plan.resource_budget_bytes

    def test_redundant_phase_constraints_collapse_to_the_highest_peak(self):
        plan = _plan(
            budget_gib=100,
            estimated_gib=70,
            candidates=[_candidate("transformer", weight_gib=10)],
            phase_peaks_gib={"denoise:first": 60, "denoise:later": 70, "decode": 50},
            phase_components={
                "denoise:first": ("transformer",),
                "denoise:later": ("transformer",),
                "decode": ("vae",),
            },
        )

        assert "gpu:rank0:denoise:first" not in plan.resource_budget_bytes
        assert plan.resource_budget_bytes["gpu:rank0:denoise:later"] == (20 * GIB_BYTES)
        assert "gpu:rank0:decode" in plan.resource_budget_bytes

    def test_validated_baseline_with_no_reserve_headroom_accepts_zero_delta(self):
        plan = _plan(
            budget_gib=80,
            estimated_gib=76,
            candidates=[_candidate("transformer", weight_gib=10)],
            phase_peaks_gib={"denoise": 76},
            phase_components={"denoise": ("transformer",)},
        )

        assert [candidate.component_name for candidate in plan.changes] == [
            "transformer"
        ]
        assert plan.resource_budget_bytes["gpu:rank0:denoise"] == 0

    def test_each_rank_keeps_a_reserve_scaled_to_its_own_gpu(self):
        candidate = _candidate("vae", weight_gib=1)
        plan = plan_auto_residency(
            reports=[
                _report(
                    rank=0,
                    budget_gib=40,
                    estimated_gib=20,
                    candidates=[candidate],
                    phase_peaks_gib={"decode": 20},
                    phase_components={"decode": ("vae",)},
                ),
                _report(
                    rank=1,
                    budget_gib=140,
                    estimated_gib=100,
                    candidates=[candidate],
                    phase_peaks_gib={"decode": 100},
                    phase_components={"decode": ("vae",)},
                ),
            ]
        )

        assert plan.resource_budget_bytes["gpu:rank0:decode"] == 16 * GIB_BYTES
        assert plan.resource_budget_bytes["gpu:rank1:decode"] == 26 * GIB_BYTES
        assert plan.reserve_bytes == 14 * GIB_BYTES

    def test_partial_layer_residency_is_selected_when_full_dit_does_not_fit(self):
        full = _target(
            resident_gib=30,
            h2d_gib=300,
            layers=(30,),
            permanent_residency=True,
            active_device_delta_gib=30,
            inactive_device_delta_gib=30,
        )
        partial = _target(
            resident_gib=10,
            h2d_gib=90,
            layers=(12,),
            active_device_delta_gib=10,
        )
        plan = _plan(
            budget_gib=100,
            estimated_gib=70,
            candidates=[full, partial],
            phase_peaks_gib={"denoise": 70},
            phase_components={"denoise": ("transformer",)},
        )

        assert len(plan.changes) == 1
        assert plan.changes[0].target_layerwise_resident_layers == (12,)

    def test_layerwise_release_can_unlock_a_more_valuable_component(self):
        release_cold_layers = _target(
            "transformer_2",
            resident_gib=-20,
            h2d_gib=-20,
            layers=(0,),
            active_device_delta_gib=-20,
        )
        keep_hot_encoder = _target(
            "text_encoder",
            mode=COMPONENT_OFFLOAD,
            resident_gib=30,
            h2d_gib=100,
            permanent_residency=True,
            active_device_delta_gib=0,
            inactive_device_delta_gib=30,
        )

        plan = _plan(
            budget_gib=100,
            estimated_gib=80,
            candidates=[release_cold_layers, keep_hot_encoder],
            phase_peaks_gib={"denoise": 80, "encode": 80},
            phase_components={
                "denoise": ("transformer_2",),
                "encode": ("text_encoder",),
            },
        )

        assert {candidate.component_name for candidate in plan.changes} == {
            "transformer_2",
            "text_encoder",
        }

    def test_node_hostpin_is_optimized_with_the_same_selection_vector(self):
        cold_pageable = _target(
            "cold_encoder",
            h2d_gib=-1,
            layers=(0,),
            pinned_host_delta_gib=-10,
        )
        hot_pinned = _target(
            "hot_dit",
            h2d_gib=100,
            layers=(0,),
            pinned=((0,),),
            pinned_host_delta_gib=10,
        )
        plan = _plan(
            pinned_host_gib=10,
            host_pin_capacity_gib=10,
            candidates=[cold_pageable, hot_pinned],
            estimated_request_duration_ns=1000000000,
            candidate_latency_savings_ns={
                cold_pageable.option_key(): 10000000,
                hot_pinned.option_key(): 500000000,
            },
        )

        # The encoder's gain is below the risk floor, but its hostpin release
        # makes the valuable DiT placement feasible. A joint solver must keep
        # this cross-component trade instead of filtering it locally.
        assert [candidate.component_name for candidate in plan.changes] == [
            "hot_dit",
            "cold_encoder",
        ]
        assert plan.resource_budget_bytes["hostpin:node0"] == 0

    def test_hostpin_repack_must_fit_transition_headroom(self):
        pin_more = _target(
            h2d_gib=100,
            layers=(0,),
            pinned=((0,),),
            pinned_host_delta_gib=4,
            host_pin_scratch_gib=6,
        )
        plan = _plan(
            host_pin_capacity_gib=10,
            host_transition_headroom_gib=5,
            candidates=[pin_more],
        )

        assert plan.changes == []
        assert plan.resource_budget_bytes["hostram:node0:pin"] == 5 * GIB_BYTES

    def test_component_demotion_must_fit_host_materialization_headroom(self):
        demote = _target(
            "text_encoder",
            mode=COMPONENT_OFFLOAD,
            target=COMPONENT_OFFLOAD,
            h2d_gib=100,
            host_materialize_scratch_gib=6,
            device_transition_delta_gib=-6,
        )
        plan = _plan(host_transition_headroom_gib=5, candidates=[demote])

        assert plan.changes == []
        assert plan.resource_budget_bytes["hostram:node0:materialize"] == 5 * GIB_BYTES

    def test_layerwise_materialization_must_fit_transition_vram(self):
        resident = _target(
            target=RESIDENT,
            resident_gib=10,
            h2d_gib=100,
            layers=(10,),
            device_transition_delta_gib=10,
        )
        plan = _plan(
            budget_gib=100,
            estimated_gib=50,
            device_transition_allocated_gib=90,
            target_workload_measured=True,
            candidates=[resident],
        )

        assert plan.changes == []
        assert (
            plan.resource_budget_bytes["gpu:rank0:placement-transition"]
            == 5 * GIB_BYTES
        )

    def test_device_release_can_fund_later_layerwise_materialization(self):
        release = _target(
            "cold_transformer",
            target=LAYERWISE_OFFLOAD,
            h2d_gib=-10,
            layers=(0,),
            device_transition_delta_gib=-10,
        )
        materialize = _target(
            "hot_transformer",
            target=RESIDENT,
            resident_gib=10,
            h2d_gib=100,
            layers=(10,),
            device_transition_delta_gib=10,
        )
        plan = _plan(
            budget_gib=100,
            estimated_gib=50,
            device_transition_allocated_gib=95,
            target_workload_measured=True,
            candidates=[release, materialize],
        )

        assert {candidate.component_name for candidate in plan.changes} == {
            "cold_transformer",
            "hot_transformer",
        }

    def test_complete_state_frontier_can_replace_an_earlier_resident(self):
        transformer_offload = _target(
            target=LAYERWISE_OFFLOAD,
            resident_gib=10,
            device_gib=10,
            layers=(0,),
            active_device_delta_gib=-20,
        )
        transformer_resident = _target(
            target=LAYERWISE_OFFLOAD,
            resident_gib=30,
            h2d_gib=40,
            device_gib=30,
            layers=(20,),
            current_placement=True,
        )
        encoder_offload = _target(
            "text_encoder",
            mode=COMPONENT_OFFLOAD,
            target=COMPONENT_OFFLOAD,
            current_placement=True,
        )
        encoder_resident = _target(
            "text_encoder",
            mode=COMPONENT_OFFLOAD,
            target=RESIDENT,
            resident_gib=30,
            h2d_gib=80,
            device_gib=30,
            inactive_device_delta_gib=30,
        )
        candidates = [
            transformer_offload,
            transformer_resident,
            encoder_offload,
            encoder_resident,
        ]
        plan = _plan(
            budget_gib=100,
            estimated_gib=90,
            target_workload_measured=True,
            phase_peaks_gib={"transformer_use": 70, "encoder_use": 90},
            phase_components={
                "transformer_use": ("transformer",),
                "encoder_use": ("text_encoder",),
            },
            candidates=candidates,
        )

        assert {candidate.option_key() for candidate in plan.changes} == {
            "transformer:stage:layers=0:pins=-",
            "text_encoder:resident",
        }

    def test_component_offload_can_release_an_overlapped_layerwise_prefetch(self):
        layerwise = _target(
            target=LAYERWISE_OFFLOAD, h2d_gib=10, layers=(0,), current_placement=True
        )
        offload = _target(
            target=COMPONENT_OFFLOAD,
            layers=(0,),
            concurrent_prefetch_device_delta_gib=-10,
        )

        plan = _plan(
            budget_gib=18,
            estimated_gib=18,
            warmup_oom=True,
            candidates=[layerwise, offload],
            phase_peaks_gib={"encode_prefetch": 18},
            phase_components={"encode_prefetch": ("text_encoder",)},
            phase_present_components={
                "encode_prefetch": ("text_encoder", "transformer")
            },
            phase_prefetched_components={"encode_prefetch": ("transformer",)},
            component_active_weight_gib={"text_encoder": 8, "transformer": 10},
        )

        assert plan.skip_reason is None
        assert [change.target_mode() for change in plan.changes] == [COMPONENT_OFFLOAD]

    @pytest.mark.parametrize(
        "node_ranks, pin_gib, node_budgets_gib, rank_quotas_gib",
        [
            ((0, 0), (10, 10), {"hostpin:node0": 40}, {0: 10, 1: 10}),
            ((0, 0), (30, 5), {"hostpin:node0": 40}, {0: 30, 1: 5}),
            ((0, 1), (30, 30), {"hostpin:node0": 20, "hostpin:node1": 20}, None),
        ],
        ids=["one-node", "asymmetric-ranks", "per-node-capacity"],
    )
    def test_hostpin_uses_one_budget_per_node_and_assigns_rank_quotas(
        self, node_ranks, pin_gib, node_budgets_gib, rank_quotas_gib
    ):
        plan = plan_auto_residency(
            reports=[
                _report(
                    rank=rank,
                    node_rank=node_rank,
                    host_pin_capacity_gib=20,
                    candidates=[
                        _target(
                            h2d_gib=100,
                            layers=(0,),
                            pinned=((0,),),
                            pinned_host_delta_gib=gib,
                        )
                    ],
                )
                for rank, (node_rank, gib) in enumerate(zip(node_ranks, pin_gib))
            ]
        )

        for resource, gib in node_budgets_gib.items():
            assert plan.resource_budget_bytes[resource] == gib * GIB_BYTES
        if rank_quotas_gib is None:
            assert plan.changes == []
        else:
            assert [change.component_name for change in plan.changes] == ["transformer"]
            assert plan.host_pin_target_bytes_by_rank == {
                rank: gib * GIB_BYTES for rank, gib in rank_quotas_gib.items()
            }

    def test_equal_latency_plan_avoids_strategy_repacking(self):
        current = _target(
            "vae", target=LAYERWISE_OFFLOAD, layers=(0,), current_placement=True
        )
        offload = _target("vae", target=COMPONENT_OFFLOAD, h2d_gib=1, layers=(0,))

        plan = _plan(
            candidates=[current, offload],
            estimated_request_duration_ns=1_000_000_000,
            candidate_latency_savings_ns={
                current.option_key(): 0,
                offload.option_key(): 0,
            },
        )

        assert plan.changes == []

    def test_failed_candidate_margin_only_constrains_future_growth(self):
        plan = _plan(
            budget_gib=40,
            estimated_gib=30,
            planning_headroom_correction_gib=3,
            target_workload_measured=True,
            candidates=[_candidate("transformer", weight_gib=5, h2d_gib=5)],
            phase_peaks_gib={"denoise": 30},
        )

        assert plan.current_placement_reserve_shortfall_bytes == 0
        assert plan.resource_budget_bytes["gpu:rank0:denoise"] == 3 * GIB_BYTES
        assert plan.changes == []

    def test_free_host_pin_gain_is_selected(self):
        common = dict(
            target=LAYERWISE_OFFLOAD, resident_gib=5, device_gib=5, layers=(5,)
        )
        pageable = _target(**common, h2d_gib=10, current_placement=True)
        pinned = _target(
            **common,
            h2d_gib=11,
            pinned=((0,),),
            pinned_host_delta_gib=1,
            target_pinned_host_gib=1,
        )

        plan = _plan(
            estimated_gib=30,
            candidates=[pageable, pinned],
            host_pin_capacity_gib=10,
            estimated_request_duration_ns=1_000_000_000,
            candidate_latency_savings_ns={
                pageable.option_key(): 100_000_000,
                pinned.option_key(): 110_000_000,
            },
        )

        assert plan.changes == [pinned]

    def test_latency_equivalent_partial_dit_prefers_strided_schedule(self):
        common = dict(
            target=LAYERWISE_OFFLOAD,
            resident_gib=4,
            h2d_gib=10,
            device_gib=4,
            layers=(8,),
        )
        leading = _target(
            **common,
            target_layerwise_residency_policies=(RESIDENCY_POLICY_LEADING,),
            current_placement=True,
        )
        strided = _target(
            **common, target_layerwise_residency_policies=(RESIDENCY_POLICY_STRIDED,)
        )

        plan = _plan(
            estimated_gib=30,
            candidates=[leading, strided],
            target_workload_measured=True,
        )

        assert [
            change.target_layerwise_residency_policies for change in plan.changes
        ] == [(RESIDENCY_POLICY_STRIDED,)]

    def test_long_request_uses_available_vram_for_encoder_gain(self):
        transformer = _candidate(
            "transformer", mode=LAYERWISE_OFFLOAD, weight_gib=40, h2d_gib=40 * 40
        )
        text_encoder = _candidate("text_encoder", weight_gib=8, h2d_gib=8)

        plan = _plan(
            budget_gib=80,
            estimated_gib=20,
            candidates=[transformer, text_encoder],
            estimated_request_duration_ns=66_000_000_000,
            candidate_latency_savings_ns={
                transformer.option_key(): 10_000_000_000,
                text_encoder.option_key(): 83_000_000,
            },
        )

        assert [change.component_name for change in plan.changes] == [
            "transformer",
            "text_encoder",
        ]

    @pytest.mark.parametrize(
        "resident_ns, offloaded_ns, replaces",
        [(500_000_000, 475_000_000, False), (460_000_000, 500_000_000, True)],
        ids=["lower-utility-keeps-measured", "material-gain-replaces-measured"],
    )
    def test_measured_placement_is_replaced_only_by_a_material_latency_gain(
        self, resident_ns, offloaded_ns, replaces
    ):
        resident = _target(
            mode=RESIDENT,
            target=RESIDENT,
            resident_gib=20,
            h2d_gib=20,
            device_gib=20,
            permanent_residency=True,
            current_placement=True,
        )
        offloaded = _target(
            mode=RESIDENT,
            target=COMPONENT_OFFLOAD,
            h2d_gib=19,
            device_transition_delta_gib=-20,
            inactive_device_delta_gib=-20,
            present_device_delta_gib=-20,
        )

        plan = _plan(
            estimated_gib=30,
            candidates=[resident, offloaded],
            estimated_request_duration_ns=1_000_000_000,
            candidate_latency_savings_ns={
                resident.option_key(): resident_ns,
                offloaded.option_key(): offloaded_ns,
            },
        )

        assert plan.changes == ([offloaded] if replaces else [])

    @pytest.mark.parametrize(
        "estimated_gib, measured, reserve_bytes",
        [(10, True, int(1.2 * GIB_BYTES)), (5, False, 3 * GIB_BYTES)],
        ids=["measured-drops-to-ten-percent", "uncalibrated-keeps-three-gib-floor"],
    )
    def test_small_card_reserve(self, estimated_gib, measured, reserve_bytes):
        plan = _plan(
            budget_gib=12,
            estimated_gib=estimated_gib,
            target_workload_measured=measured,
        )

        assert plan.reserve_bytes == reserve_bytes

    def test_oom_phase_forces_a_lower_memory_complete_target(self):
        resident = _target(
            mode=COMPONENT_OFFLOAD,
            target=RESIDENT,
            resident_gib=20,
            h2d_gib=20,
            device_gib=20,
            permanent_residency=True,
            current_placement=True,
        )
        layerwise = _target(
            mode=COMPONENT_OFFLOAD,
            target=LAYERWISE_OFFLOAD,
            resident_gib=2,
            h2d_gib=10,
            device_gib=2,
            layers=(2,),
            device_transition_delta_gib=-15,
            active_device_delta_gib=-15,
            present_device_delta_gib=-15,
            inactive_device_delta_gib=-20,
        )

        plan = _plan(
            budget_gib=30,
            estimated_gib=29,
            warmup_oom=True,
            phase_peaks_gib={"denoise": 29},
            phase_components={"denoise": ("transformer",)},
            phase_present_components={"denoise": ("transformer",)},
            component_weight_gib={"transformer": 20},
            candidates=[resident, layerwise],
        )

        assert plan.recovering_from_oom
        assert plan.resource_budget_bytes["gpu:rank0:denoise"] == -3 * GIB_BYTES
        assert [change.option_key() for change in plan.changes] == [
            layerwise.option_key()
        ]

    def test_oom_recovery_state_survives_an_infeasible_plan(self):
        plan = _plan(
            budget_gib=30,
            estimated_gib=29,
            warmup_oom=True,
            phase_peaks_gib={"denoise": 29},
            candidates=[_candidate("vae")],
        )

        assert plan.recovering_from_oom
        assert plan.skip_reason == "no placement satisfies all resource budgets"
        assert not plan.changes

    def test_unobserved_phase_excludes_another_components_transient_weights(self):
        candidates = [
            _target(
                mode=COMPONENT_OFFLOAD, target=COMPONENT_OFFLOAD, current_placement=True
            ),
            _target(
                mode=COMPONENT_OFFLOAD,
                target=LAYERWISE_OFFLOAD,
                h2d_gib=10,
                layers=(0,),
                active_device_delta_gib=-10,
                inactive_device_delta_gib=1,
            ),
            _target(
                "vae",
                mode=RESIDENT,
                target=RESIDENT,
                resident_gib=1,
                h2d_gib=1,
                device_gib=1,
                current_placement=True,
                permanent_residency=True,
            ),
        ]

        plan = _plan(
            budget_gib=12,
            estimated_gib=11.75,
            warmup_oom=True,
            candidates=candidates,
            phase_peaks_gib={"setup": 5, "prefetch:transformer": 11.75},
            phase_components={"prefetch:transformer": ()},
            phase_present_components={
                "setup": ("vae",),
                "prefetch:transformer": ("transformer", "vae"),
            },
            phase_prefetched_components={"prefetch:transformer": ("transformer",)},
            component_weight_gib={"vae": 1},
            component_active_weight_gib={"transformer": 11, "vae": 1},
        )

        assert plan.skip_reason is None
        assert [change.target_mode() for change in plan.changes] == [LAYERWISE_OFFLOAD]
        assert plan.resource_budget_bytes["gpu:rank0:unobserved:vae"] == (
            12 * GIB_BYTES - 5 * GIB_BYTES - plan.reserve_bytes
        )

    def test_untracked_oom_peak_constrains_synthetic_component_phase(self):
        candidates = [
            _target(
                mode=COMPONENT_OFFLOAD, target=COMPONENT_OFFLOAD, current_placement=True
            ),
            _target(
                mode=COMPONENT_OFFLOAD,
                target=LAYERWISE_OFFLOAD,
                resident_gib=1,
                h2d_gib=10,
                layers=(0,),
                active_device_delta_gib=-10,
                inactive_device_delta_gib=1,
            ),
        ]

        plan = _plan(
            budget_gib=12,
            estimated_gib=11.75,
            phase_peaks_gib={"request:untracked": 11.75},
            phase_present_components={"request:untracked": ("vae",)},
            candidates=candidates,
            warmup_oom=True,
        )

        assert [change.target_mode() for change in plan.changes] == [LAYERWISE_OFFLOAD]

    def test_validation_keeps_conservative_reserve_after_warmup_oom(self):
        report = _report(
            budget_gib=30,
            estimated_gib=20,
            target_workload_measured=True,
            phase_peaks_gib={"decode": 28},
            warmup_oom=True,
        )

        assert current_placement_reserve_shortfall_bytes([report]) == 2 * GIB_BYTES


class _FakeLayerwiseManager:
    def __init__(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        resident_layers: int = 0,
        prefetch_size: int = 1,
        layers_attr_str: str = "layers",
        event_log: list[str] | None = None,
        event_name: str = "manager",
        pin_budget: HostPinBudget | None = None,
    ):
        self.enabled = True
        self._configured = True
        self._tensors = tensors
        self.pin_budget = pin_budget or HostPinBudget(
            available_bytes=GIB_BYTES, reserve_bytes=0
        )
        self.layers_attr_str = layers_attr_str
        self.num_layers = max(1, len(tensors))
        self.prefetch_size = prefetch_size
        self.resident_layers = resident_layers
        self.residency_policy = "leading"
        self.pin_cpu_memory = True
        self._pinned_layers: tuple[int, ...] = ()
        self._event_log = event_log
        self._event_name = event_name
        self.fail_load = False
        self.load_all_layers_calls = 0
        self.remove_hooks_calls = 0
        self.register_hooks_calls = 0
        self.sync_to_cpu_calls = 0
        self.release_all_calls = 0
        self.release_host_stores_calls = 0

    def iter_cpu_weights(self):
        yield from self._tensors.items()

    def offloaded_weight_bytes(self):
        return sum(
            tensor.numel() * tensor.element_size() for tensor in self._tensors.values()
        )

    def resident_weight_bytes(self, resident_layers=None, residency_policy=None):
        del residency_policy
        count = self.resident_layers if resident_layers is None else resident_layers
        return (
            self.offloaded_weight_bytes()
            * min(count, self.num_layers)
            // self.num_layers
        )

    def peak_managed_device_weight_bytes(
        self, resident_layers=None, residency_policy=None
    ):
        del residency_policy
        count = self.resident_layers if resident_layers is None else resident_layers
        return (
            self.offloaded_weight_bytes()
            * min(count + 1, self.num_layers)
            // self.num_layers
        )

    def layer_weight_bytes(self):
        total = self.offloaded_weight_bytes()
        base, remainder = divmod(total, self.num_layers)
        return {
            layer_idx: base + (1 if layer_idx < remainder else 0)
            for layer_idx in range(self.num_layers)
        }

    def layer_host_store_bytes(self):
        return self.layer_weight_bytes()

    def pinned_host_weight_bytes(self):
        layer_bytes = self.layer_weight_bytes()
        return sum(layer_bytes[layer_idx] for layer_idx in self._pinned_layers)

    def pinnable_layer_indices(self):
        return tuple(range(self.num_layers))

    def pinned_layer_indices(self):
        return self._pinned_layers

    def _validated_pin_target(self, pinned_layers):
        target = {int(idx) for idx in pinned_layers}
        pinnable = set(self.pinnable_layer_indices())
        if not target <= pinnable:
            raise ValueError(
                f"pinned layer selection contains non-pinnable layers: "
                f"{sorted(target - pinnable)}"
            )
        return target

    def _apply_pin_target(self, target):
        previous = self._pinned_layers
        resolved = tuple(sorted(target))
        if resolved != previous and self._event_log is not None:
            action = "pin" if resolved else "unpin"
            self._event_log.append(f"{self._event_name}:{action}")
        self._pinned_layers = resolved
        return previous

    def set_pinned_layers(self, pinned_layers):
        with self.pin_budget.transaction():
            return self._apply_pin_target(self._validated_pin_target(pinned_layers))

    def set_resident_layers(self, resident_layers):
        previous, _ = self.set_residency_layout(resident_layers, self.residency_policy)
        return previous

    def set_residency_layout(self, resident_layers, residency_policy):
        previous = (self.resident_layers, self.residency_policy)
        self.resident_layers = min(max(0, resident_layers), self.num_layers)
        self.residency_policy = residency_policy
        return previous

    def set_use_dtype(self, dtype):
        self.use_dtype = dtype

    def load_all_layers(self):
        self.load_all_layers_calls += 1
        if self._event_log is not None:
            self._event_log.append(f"{self._event_name}:load")
        if self.fail_load:
            raise RuntimeError("CUDA out of memory")

    def remove_forward_hooks(self):
        self.remove_hooks_calls += 1

    def register_forward_hooks(self):
        self.register_hooks_calls += 1

    def sync_all_layers_to_cpu(self):
        self.sync_to_cpu_calls += 1
        if self._event_log is not None:
            self._event_log.append(f"{self._event_name}:sync")

    def release_all(self):
        self.release_all_calls += 1

    def release_host_stores(self):
        if self.enabled:
            raise RuntimeError("offload is still enabled")
        self.release_host_stores_calls += 1
        self._pinned_layers = ()


class _FakeLayerwiseDit(LayerwiseOffloadableModuleMixin, nn.Module):
    def __init__(self, managers: list[_FakeLayerwiseManager]):
        nn.Module.__init__(self)
        self.layerwise_offload_managers = managers


class _FakeLazyLayerwiseDit(LayerwiseOffloadableModuleMixin, nn.Module):
    layer_names = ["layers"]

    def __init__(self, num_layers: int = 4):
        nn.Module.__init__(self)
        self.layers = nn.ModuleList(nn.Linear(4, 4) for _ in range(num_layers))
        self.layerwise_offload_managers = []

    def configure_layerwise_offload(
        self,
        server_args,
        *,
        pin_budget=None,
        component_name=None,
        pin_during_initialization=True,
    ):
        del server_args, pin_budget, component_name, pin_during_initialization
        tensors = {
            f"layers.{index}.weight": layer.weight
            for index, layer in enumerate(self.layers)
        }
        self.layerwise_offload_managers = [_FakeLayerwiseManager(tensors)]


class _UnevenLazyLayerwiseDit(_FakeLazyLayerwiseDit):
    """Lazy layerwise component whose layers differ in size."""

    def __init__(self, num_layers: int):
        nn.Module.__init__(self)
        self.layers = nn.ModuleList(
            nn.Linear(4, 4 + index) for index in range(num_layers)
        )
        self.layerwise_offload_managers = []


def _manager(num_layers: int, prefix: str = "layers", **kwargs):
    return _FakeLayerwiseManager(
        {f"{prefix}.{index}.w": torch.zeros(16) for index in range(num_layers)},
        **kwargs,
    )


def _tuning(prefetch: float):
    """A layerwise_tuning_of hook: prefetch, resident layers, policy, lifetime."""
    return lambda _name, _dit_group: (
        prefetch,
        0.0,
        RESIDENCY_POLICY_LEADING,
        RESIDENCY_LIFETIME_STAGE,
    )


def _expected_frontier_modes(*modes: str) -> set[str]:
    expected = set(modes)
    if current_platform.is_cuda() and not current_platform.device_shares_host_memory():
        expected.add(SNAPSHOT_OFFLOAD)
    return expected


class TestSizeAccounting:
    def test_component_offload_counts_params_and_buffers(self):
        module = nn.Linear(8, 8)
        module.register_buffer("stats", torch.zeros(4))
        expected = sum(t.numel() * t.element_size() for t in module.parameters()) + sum(
            t.numel() * t.element_size() for t in module.buffers()
        )
        assert component_resident_size_bytes(module, COMPONENT_OFFLOAD) == expected

    def test_layerwise_counts_manager_cpu_buffers_not_placeholders(self):
        cpu_weights = {"layers.0.w": torch.zeros(1024), "layers.1.w": torch.zeros(1024)}
        module = _FakeLayerwiseDit([_FakeLayerwiseManager(cpu_weights)])
        expected = sum(t.numel() * t.element_size() for t in cpu_weights.values())
        assert component_resident_size_bytes(module, LAYERWISE_OFFLOAD) == expected

    def test_layerwise_runtime_floor_uses_only_the_streaming_window(self):
        manager = _FakeLayerwiseManager(
            {
                "layers.0.w": torch.zeros(16),
                "layers.1.w": torch.zeros(16),
                "layers.2.w": torch.zeros(16),
            }
        )
        module = _FakeLayerwiseDit([manager])
        module.register_parameter("unmanaged", nn.Parameter(torch.zeros(8)))

        runtime = component_runtime_weight_bytes({"transformer": module})

        assert runtime["transformer"] == (
            module.unmanaged.numel() * module.unmanaged.element_size()
            + manager.peak_managed_device_weight_bytes()
        )


class TestCollectResidencyTargets:
    def _modes(self, mapping):
        return lambda name: mapping.get(name, RESIDENT)

    def _collect(self, name, module, mode, *, baseline=None, **kwargs):
        return collect_residency_targets(
            modules={name: module},
            residency_mode_of=self._modes({name: mode}),
            baseline_residency_mode_of=(
                None if baseline is None else self._modes({name: baseline})
            ),
            explicit_residency_mode_of=lambda _name: None,
            custom_strategy_names=(),
            **{"num_inference_steps": 10, **kwargs},
        )

    @pytest.mark.parametrize("lifetime", ["forward", "permanent"])
    @pytest.mark.parametrize("policy", ["leading", "strided"])
    def test_lazy_frontier_uses_real_server_args_tuning(self, lifetime, policy):
        args = ServerArgs.__new__(ServerArgs)
        args.layerwise_prefetch_size = {"transformer": "1"}
        args.layerwise_resident_layers = None
        args.layerwise_residency_policy = {"transformer": policy}
        args.layerwise_residency_lifetime = {"transformer": lifetime}
        args.dit_offload_prefetch_size = 0.0
        args.dit_layerwise_resident_layers = 0.0
        args.dit_layerwise_residency_policy = "leading"
        args.dit_layerwise_residency_lifetime = "forward"

        candidates = self._collect(
            "transformer",
            _FakeLazyLayerwiseDit(),
            COMPONENT_OFFLOAD,
            num_inference_steps=4,
            layerwise_tuning_of=lambda name, dit_group: args.layerwise_tuning_for(
                name, dit_group=dit_group
            ),
            layerwise_policy_is_explicit=lambda _name, _dit_group: True,
        )

        layerwise = _targets_of(candidates, LAYERWISE_OFFLOAD)
        assert layerwise
        assert all(
            candidate.target_layerwise_residency_policies is None
            for candidate in layerwise
        )
        assert args.layerwise_tuning_for("transformer", dit_group=True) == (
            1.0,
            0.0,
            policy,
            "stage" if lifetime == "forward" else lifetime,
        )

    def test_resident_frontier_includes_absolute_and_ratio_cli_states(self):
        managers = [
            _FakeLayerwiseManager(
                {f"layers.{index}.w": torch.zeros(16) for index in range(4)}
            ),
            _FakeLayerwiseManager(
                {f"layers.{index}.w": torch.zeros(16) for index in range(8)}
            ),
        ]

        targets = _layerwise_resident_targets(managers)

        assert (2, 2) in targets
        assert (1, 2) in targets

    def test_measured_resident_frontier_allocates_repeated_groups_independently(self):
        managers = [
            _FakeLayerwiseManager(
                {f"first.{index}.w": torch.zeros(16) for index in range(3)}
            ),
            _FakeLayerwiseManager(
                {f"second.{index}.w": torch.zeros(16) for index in range(2)}
            ),
        ]

        targets = _layerwise_resident_targets(
            managers,
            layer_uses=((8, 8, 8), (8, 8)),
        )

        assert (0, 2) in targets
        assert (3, 0) in targets

    def test_measured_resident_frontier_streams_one_shot_and_unused_groups(self):
        managers = [
            _FakeLayerwiseManager(
                {f"encoder.{index}.w": torch.zeros(16) for index in range(3)}
            ),
            _FakeLayerwiseManager(
                {f"decoder.{index}.w": torch.zeros(16) for index in range(2)}
            ),
        ]

        targets = _layerwise_resident_targets(
            managers,
            layer_uses=((0, 0, 0), (1, 1)),
        )

        assert targets == [(0, 0)]

    def test_host_pin_frontier_includes_non_prefix_packings(self):
        manager = SimpleNamespace(
            num_layers=3,
            residency_policy="leading",
            pin_cpu_memory=True,
            layer_weight_bytes=lambda: {0: 6, 1: 4, 2: 4},
            layer_host_store_bytes=lambda: {0: 6, 1: 4, 2: 4},
            pinnable_layer_indices=lambda: (0, 1, 2),
        )

        targets = _layerwise_pin_targets(
            managers=[manager],
            resident_layers=(0,),
            current_pinned_layers=((),),
            uses_per_streamed_layer=1,
        )

        assert ((0,),) in targets
        assert ((1, 2),) in targets

    def test_host_pin_frontier_coalesces_equal_transformer_layers(self):
        layer_bytes = {index: 8 for index in range(40)}
        manager = SimpleNamespace(
            num_layers=40,
            residency_policy="leading",
            pin_cpu_memory=True,
            layer_weight_bytes=lambda: layer_bytes,
            layer_host_store_bytes=lambda: layer_bytes,
            pinnable_layer_indices=lambda: tuple(layer_bytes),
        )

        targets = _layerwise_pin_targets(
            managers=[manager],
            resident_layers=(0,),
            current_pinned_layers=((),),
            uses_per_streamed_layer=20,
        )

        assert len(targets) == 41

    def test_nonbinding_host_resources_keep_only_maximum_pin_utility(self):
        manager = SimpleNamespace(
            num_layers=3,
            residency_policy="leading",
            pin_cpu_memory=True,
            layer_weight_bytes=lambda: {0: 6, 1: 4, 2: 4},
            layer_host_store_bytes=lambda: {0: 6, 1: 4, 2: 4},
            pinnable_layer_indices=lambda: (0, 1, 2),
        )

        targets = _layerwise_pin_targets(
            managers=[manager],
            resident_layers=(1,),
            current_pinned_layers=((0, 1, 2),),
            uses_per_streamed_layer=1,
            layer_uses=((0, 3, 1),),
            constrain_host_transitions=False,
            maximum_utility_only=True,
        )

        assert targets == [((1, 2),)]

    def test_collapsed_pin_frontier_retains_the_measured_state(self):
        manager = _FakeLayerwiseManager(
            {f"layers.{index}.w": torch.zeros(16) for index in range(3)}
        )
        manager._pinned_layers = (0,)
        module = _FakeLayerwiseDit([manager])

        candidates = collect_residency_targets(
            modules={"transformer": module},
            residency_mode_of=lambda _name: LAYERWISE_OFFLOAD,
            explicit_residency_mode_of=lambda _name: None,
            custom_strategy_names=(),
            num_inference_steps=3,
            used_components={"transformer"},
            layerwise_layer_uses={"transformer": {"layers": (3, 3, 3)}},
            host_transition_headroom_bytes=GIB_BYTES,
            host_pin_headroom_bytes=GIB_BYTES,
            request_duration_ns=1_000_000_000,
        )

        current = [candidate for candidate in candidates if candidate.current_placement]
        max_candidates = (
            9
            if current_platform.is_cuda()
            and not current_platform.device_shares_host_memory()
            else 8
        )
        assert len(candidates) <= max_candidates
        assert len(current) == 1
        assert current[0].target_layerwise_pinned_layers == ((0,),)

    def test_host_pin_frontier_drops_scratch_only_tradeoffs_when_nonbinding(self):
        manager = SimpleNamespace(
            num_layers=3,
            residency_policy="leading",
            pin_cpu_memory=True,
            layer_weight_bytes=lambda: {0: 6, 1: 4, 2: 4},
            layer_host_store_bytes=lambda: {0: 6, 1: 4, 2: 4},
            pinnable_layer_indices=lambda: (0, 1, 2),
        )

        constrained = _layerwise_pin_targets(
            managers=[manager],
            resident_layers=(0,),
            current_pinned_layers=((0, 1, 2),),
            uses_per_streamed_layer=1,
            layer_uses=((2, 1, 1),),
        )
        unconstrained = _layerwise_pin_targets(
            managers=[manager],
            resident_layers=(0,),
            current_pinned_layers=((0, 1, 2),),
            uses_per_streamed_layer=1,
            layer_uses=((2, 1, 1),),
            constrain_host_transitions=False,
        )

        assert ((1, 2),) in constrained
        assert ((1, 2),) not in unconstrained
        assert ((0,),) in unconstrained

    def test_filters_and_sizes(self):
        te = nn.Linear(8, 8)
        vae = nn.Linear(4, 4)
        dit = _FakeLayerwiseDit(
            [_FakeLayerwiseManager({"layers.0.w": torch.zeros(1024)})]
        )
        modules = {
            "text_encoder": te,
            "vae": vae,
            "transformer": dit,
            "explicit_encoder": nn.Linear(2, 2),
            "custom": nn.Linear(2, 2),
            "scheduler": object(),
        }
        modes = self._modes(
            {
                "text_encoder": COMPONENT_OFFLOAD,
                "transformer": LAYERWISE_OFFLOAD,
                "explicit_encoder": COMPONENT_OFFLOAD,
                "custom": COMPONENT_OFFLOAD,
            }
        )
        candidates = collect_residency_targets(
            modules=modules,
            residency_mode_of=modes,
            explicit_residency_mode_of=lambda name: (
                COMPONENT_OFFLOAD if name == "explicit_encoder" else None
            ),
            custom_strategy_names={"custom"},
            num_inference_steps=50,
        )
        permanent_candidates = {
            candidate.component_name: candidate
            for candidate in candidates
            if candidate.permanent_residency
        }
        # Unset resident components remain tunable. Explicit placement,
        # custom strategy, and non-module objects stay outside the frontier.
        assert set(permanent_candidates) == {"text_encoder", "transformer", "vae"}
        assert permanent_candidates["vae"].current_placement
        expected_te_h2d = (
            round(
                (PAGEABLE_H2D_COST_MULTIPLIER + 1)
                * permanent_candidates["text_encoder"].target_resident_weight_bytes
            )
            if current_platform.is_cuda()
            and not current_platform.device_shares_host_memory()
            else permanent_candidates["text_encoder"].target_resident_weight_bytes
        )
        assert permanent_candidates["text_encoder"].h2d_bytes_per_request == (
            expected_te_h2d
        )
        # The all-pageable layerwise DiT re-streams its layers every step.
        assert permanent_candidates["transformer"].h2d_bytes_per_request == (
            permanent_candidates["transformer"].target_resident_weight_bytes
            * 50
            * PAGEABLE_H2D_COST_MULTIPLIER
        )
        assert any(
            candidate.component_name == "transformer"
            and candidate.target_layerwise_resident_layers == (1,)
            for candidate in candidates
        )

    @pytest.mark.parametrize("pageable_gib_per_second,multiplier", [(8, 3), (4, 6)])
    def test_pageable_transfer_cost_follows_measured_bandwidth(
        self, pageable_gib_per_second, multiplier
    ):
        dit = _FakeLayerwiseDit(
            [_FakeLayerwiseManager({"layers.0.w": torch.zeros(1024)})]
        )
        candidates = self._collect(
            "transformer",
            dit,
            LAYERWISE_OFFLOAD,
            h2d_bandwidth=H2DBandwidth(
                pinned_bytes_per_second=24 * GIB_BYTES,
                pageable_bytes_per_second=pageable_gib_per_second * GIB_BYTES,
            ),
        )
        resident = next(c for c in candidates if c.permanent_residency)
        # All-pageable layers re-stream every step at the measured cost ratio.
        assert resident.h2d_bytes_per_request == (
            resident.target_resident_weight_bytes * 10 * multiplier
        )

    def test_lazy_layerwise_frontier_stays_bounded_for_uneven_layers(self):
        """Layers of unequal size each form their own HostPin group.

        The pin frontier grows by a factor per group. Without the configured
        frontier's per-layout budget one layout here keeps 340 pin states, and
        LTX-2's search outlasted the startup deadline.
        """
        candidates = self._collect(
            "transformer",
            _UnevenLazyLayerwiseDit(num_layers=14),
            COMPONENT_OFFLOAD,
            layerwise_tuning_of=_tuning(0.0),
        )

        layerwise = _targets_of(candidates, LAYERWISE_OFFLOAD)
        assert layerwise
        assert len(candidates) <= MAX_LAYERWISE_COMPONENT_TARGETS
        pin_states: dict[tuple, set] = {}
        for candidate in layerwise:
            layout = (
                candidate.target_layerwise_resident_layers,
                candidate.target_layerwise_residency_policies,
            )
            pin_states.setdefault(layout, set()).add(
                candidate.target_layerwise_pinned_layers
            )
        assert max(map(len, pin_states.values())) <= MAX_LAYERWISE_PIN_TARGETS

    def test_mechanism_mismatch_is_not_a_candidate(self):
        # A module the compile window manages layerwise while its configured
        # mode says component-offload: adjustment would be a silent no-op.
        mismatch = _FakeLayerwiseDit(
            [_FakeLayerwiseManager({"layers.0.w": torch.zeros(16)})]
        )
        candidates = collect_residency_targets(
            modules={"mismatch": mismatch},
            residency_mode_of=self._modes({"mismatch": COMPONENT_OFFLOAD}),
            explicit_residency_mode_of=lambda _name: None,
            custom_strategy_names=(),
            num_inference_steps=10,
        )
        assert candidates == []

    def test_layerwise_dit_can_release_existing_resident_layers(self):
        manager = _FakeLayerwiseManager(
            {
                "layers.0.w": torch.zeros(16),
                "layers.1.w": torch.zeros(16),
                "layers.2.w": torch.zeros(16),
                "layers.3.w": torch.zeros(16),
            },
            resident_layers=3,
        )
        module = _FakeLayerwiseDit([manager])

        candidates = collect_residency_targets(
            modules={"transformer": module},
            residency_mode_of=self._modes({"transformer": LAYERWISE_OFFLOAD}),
            explicit_residency_mode_of=lambda _name: None,
            custom_strategy_names=(),
            num_inference_steps=10,
        )

        target = next(
            candidate
            for candidate in candidates
            if not candidate.permanent_residency
            and candidate.target_layerwise_resident_layers == (1,)
            and candidate.target_layerwise_pinned_layers == ((),)
        )
        assert target.target_resident_weight_bytes > 0
        assert target.active_device_delta_bytes < 0
        assert target.h2d_bytes_per_request > 0

    def test_fully_pinned_component_can_release_hostpin_for_a_hotter_component(self):
        manager = _FakeLayerwiseManager(
            {
                "layers.0.w": torch.zeros(16),
                "layers.1.w": torch.zeros(16),
            }
        )
        manager._pinned_layers = (0, 1)
        module = _FakeLayerwiseDit([manager])

        candidates = collect_residency_targets(
            modules={"text_encoder": module},
            residency_mode_of=self._modes({"text_encoder": LAYERWISE_OFFLOAD}),
            explicit_residency_mode_of=lambda _name: None,
            custom_strategy_names=(),
            num_inference_steps=10,
        )

        assert any(
            candidate.target_layerwise_pinned_layers == ((),)
            and candidate.pinned_host_delta_bytes < 0
            and candidate.host_unpin_scratch_bytes > 0
            for candidate in candidates
        )

    def test_multi_worker_candidate_keeps_existing_hostpin_placement(self):
        manager = _FakeLayerwiseManager(
            {
                "layers.0.w": torch.zeros(16),
                "layers.1.w": torch.zeros(16),
            }
        )
        manager._pinned_layers = (0, 1)
        module = _FakeLayerwiseDit([manager])

        candidates = collect_residency_targets(
            modules={"transformer": module},
            residency_mode_of=self._modes({"transformer": LAYERWISE_OFFLOAD}),
            explicit_residency_mode_of=lambda _name: None,
            custom_strategy_names=(),
            num_inference_steps=10,
            allow_host_pin_reallocation=False,
        )
        permanent = next(
            candidate for candidate in candidates if candidate.permanent_residency
        )

        assert permanent.target_layerwise_pinned_layers == ((0, 1),)
        assert permanent.pinned_host_delta_bytes == 0

    def test_mixed_dtype_layerwise_component_is_not_permanently_promoted(self):
        manager = _FakeLayerwiseManager(
            {
                "layers.0.w": torch.zeros(16),
                "layers.1.w": torch.zeros(16),
            }
        )
        module = _FakeLayerwiseDit([manager])

        candidates = collect_residency_targets(
            modules={"vae": module},
            residency_mode_of=self._modes({"vae": LAYERWISE_OFFLOAD}),
            explicit_residency_mode_of=lambda _name: None,
            custom_strategy_names=(),
            num_inference_steps=10,
            mixed_dtype_components={"vae"},
        )

        assert candidates
        assert {candidate.target_mode() for candidate in candidates} == {
            LAYERWISE_OFFLOAD
        }

    def test_non_dit_layerwise_frontier_includes_partial_residency(self):
        manager = _FakeLayerwiseManager(
            {f"layers.{index}.w": torch.zeros(16) for index in range(4)}
        )
        module = _FakeLayerwiseDit([manager])

        candidates = collect_residency_targets(
            modules={"text_encoder": module},
            residency_mode_of=self._modes({"text_encoder": LAYERWISE_OFFLOAD}),
            explicit_residency_mode_of=lambda _name: None,
            custom_strategy_names=(),
            num_inference_steps=1,
        )

        assert any(
            candidate.target_layerwise_resident_layers == (2,)
            and candidate.target_mode() == LAYERWISE_OFFLOAD
            for candidate in candidates
        )
        component = next(
            candidate
            for candidate in candidates
            if candidate.target_mode() == COMPONENT_OFFLOAD
        )
        assert component.target_layerwise_pinned_layers == ((),)
        assert component.pinned_host_delta_bytes == 0

    def test_measured_vae_frontier_does_not_spend_on_unused_encoder_layers(self):
        encoder = _FakeLayerwiseManager(
            {f"encoder.{index}.w": torch.zeros(16) for index in range(2)},
            layers_attr_str="encoder",
        )
        decoder = _FakeLayerwiseManager(
            {f"decoder.{index}.w": torch.zeros(16) for index in range(3)},
            layers_attr_str="decoder",
        )
        module = _FakeLayerwiseDit([encoder, decoder])

        candidates = collect_residency_targets(
            modules={"vae": module},
            residency_mode_of=self._modes({"vae": LAYERWISE_OFFLOAD}),
            explicit_residency_mode_of=lambda _name: None,
            custom_strategy_names=(),
            num_inference_steps=20,
            used_components={"vae"},
            layerwise_layer_uses={
                "vae": {
                    "encoder": (0, 0),
                    "decoder": (1, 1, 1),
                }
            },
        )
        layerwise = [
            candidate
            for candidate in candidates
            if candidate.target_mode() == LAYERWISE_OFFLOAD
        ]

        assert layerwise
        assert {
            candidate.target_layerwise_resident_layers for candidate in layerwise
        } == {(0, 0)}
        assert all(
            candidate.target_layerwise_pinned_layers[0] == () for candidate in layerwise
        )

    def test_component_offload_frontier_can_expand_layerwise_lazily(self):
        module = _FakeLazyLayerwiseDit(num_layers=4)

        candidates = collect_residency_targets(
            modules={"transformer": module},
            residency_mode_of=self._modes({"transformer": COMPONENT_OFFLOAD}),
            explicit_residency_mode_of=lambda _name: None,
            custom_strategy_names=(),
            num_inference_steps=10,
            layerwise_tuning_of=_tuning(0.0),
        )

        component = next(
            candidate
            for candidate in candidates
            if candidate.target_mode() == COMPONENT_OFFLOAD
        )
        full_stage = next(
            candidate
            for candidate in candidates
            if candidate.target_mode() == LAYERWISE_OFFLOAD
            and candidate.target_layerwise_resident_layers == (4,)
        )
        assert component.current_placement
        assert full_stage.h2d_bytes_per_request == component.h2d_bytes_per_request
        assert all(
            candidate.h2d_bytes_per_request <= component.h2d_bytes_per_request
            for candidate in candidates
            if candidate.target_mode() == LAYERWISE_OFFLOAD
        )
        assert any(
            candidate.target_layerwise_resident_layers == (2,)
            for candidate in candidates
        )
        resident = next(
            candidate for candidate in candidates if candidate.target_mode() == RESIDENT
        )
        assert (
            resident.device_transition_delta_bytes
            == resident.target_device_weight_bytes
        )
        assert (
            resident.concurrent_prefetch_delta() == resident.active_device_delta_bytes
        )

    def test_virtual_layerwise_prefetch_is_runtime_not_transition_memory(self):
        module = _FakeLazyLayerwiseDit(num_layers=3)
        candidates = collect_residency_targets(
            modules={"transformer": module},
            residency_mode_of=self._modes({"transformer": COMPONENT_OFFLOAD}),
            explicit_residency_mode_of=lambda _name: None,
            custom_strategy_names=(),
            num_inference_steps=4,
            layerwise_tuning_of=_tuning(1.0),
        )

        streamed = next(
            candidate
            for candidate in candidates
            if candidate.target_mode() == LAYERWISE_OFFLOAD
            and candidate.target_layerwise_resident_layers == (0,)
        )
        assert streamed.device_transition_delta_bytes == 0
        assert streamed.active_device_delta_bytes < 0
        assert (
            streamed.concurrent_prefetch_delta() == streamed.active_device_delta_bytes
        )

    def test_lazy_layerwise_frontier_keeps_buffers_out_of_managed_weights(self):
        module = _FakeLazyLayerwiseDit(num_layers=2)
        module.layers[0].register_buffer("cache", torch.zeros(4096))

        candidates = collect_residency_targets(
            modules={"transformer": module},
            residency_mode_of=self._modes({"transformer": COMPONENT_OFFLOAD}),
            explicit_residency_mode_of=lambda _name: None,
            custom_strategy_names=(),
            num_inference_steps=10,
            layerwise_tuning_of=_tuning(0.0),
        )

        full_stage = next(
            candidate
            for candidate in candidates
            if candidate.target_mode() == LAYERWISE_OFFLOAD
            and candidate.target_layerwise_resident_layers == (2,)
        )
        # Each Linear packs a 16-element weight and 4-element bias. The buffer
        # remains resident and is not copied into the layerwise store.
        assert full_stage.target_resident_weight_bytes == 2 * 20 * 4
        assert full_stage.target_device_weight_bytes == (
            full_stage.target_resident_weight_bytes
            + module.layers[0].cache.untyped_storage().nbytes()
        )

    def test_component_weight_footprint_deduplicates_tied_storage(self):
        module = nn.Module()
        backing = torch.empty(1024)
        module.register_parameter("left", nn.Parameter(backing[:512]))
        module.register_parameter("right", nn.Parameter(backing[512:]))

        assert component_runtime_weight_bytes({"transformer": module}) == {
            "transformer": backing.untyped_storage().nbytes()
        }

    def test_layerwise_frontier_accounts_for_immediate_materialization(self):
        manager = _manager(2)
        module = _FakeLayerwiseDit([manager])

        candidates = self._collect("transformer", module, LAYERWISE_OFFLOAD)
        resident = next(
            candidate for candidate in candidates if candidate.permanent_residency
        )
        component = _targets_of(candidates, COMPONENT_OFFLOAD)[0]
        assert (
            component.concurrent_prefetch_delta() == component.active_device_delta_bytes
        )
        assert (
            resident.device_transition_delta_bytes
            == resident.target_device_weight_bytes
        )

        module.disable_offload()
        module.register_parameter(
            "materialized",
            nn.Parameter(torch.zeros(manager.offloaded_weight_bytes() // 4)),
        )
        candidates = self._collect(
            "transformer", module, RESIDENT, baseline=LAYERWISE_OFFLOAD
        )
        streamed = _targets_of(candidates, LAYERWISE_OFFLOAD)[0]
        component = _targets_of(candidates, COMPONENT_OFFLOAD)[0]
        assert (
            streamed.device_transition_delta_bytes == -manager.offloaded_weight_bytes()
        )
        assert (
            component.device_transition_delta_bytes
            == -resident.target_device_weight_bytes
        )

    @pytest.mark.parametrize(
        "name, num_groups, layer_uses",
        [
            ("transformer", 1, None),
            ("transformer", 2, None),
            ("custom_refiner", 1, {"custom_refiner": {"layers": (4, 4, 4, 4)}}),
        ],
        ids=["dit", "dit-each-layer-group", "repeated-non-dit"],
    )
    def test_auto_frontier_tunes_each_layer_group_policy(
        self, name, num_groups, layer_uses
    ):
        module = _FakeLayerwiseDit(
            [_manager(4, resident_layers=2) for _ in range(num_groups)]
        )

        candidates = self._collect(
            name,
            module,
            LAYERWISE_OFFLOAD,
            layerwise_policy_is_explicit=lambda _name, _dit_group: False,
            layerwise_layer_uses=layer_uses,
        )

        policies = {
            candidate.target_layerwise_residency_policies
            for candidate in _targets_of(
                candidates, LAYERWISE_OFFLOAD, layers=(2,) * num_groups
            )
            if candidate.target_layerwise_pinned_layers == ((),) * num_groups
        }
        assert policies == set(
            itertools.product(
                (RESIDENCY_POLICY_LEADING, RESIDENCY_POLICY_STRIDED), repeat=num_groups
            )
        )

    def test_explicit_layerwise_policy_is_not_tuned(self):
        candidates = self._collect(
            "transformer",
            _FakeLayerwiseDit([_manager(4, resident_layers=2)]),
            LAYERWISE_OFFLOAD,
            layerwise_policy_is_explicit=lambda _name, _dit_group: True,
        )

        assert all(
            candidate.target_layerwise_residency_policies is None
            for candidate in candidates
        )

    def test_component_latency_cap_keeps_the_full_pin_frontier(self):
        manager = _manager(3)
        layer_bytes = {index: GIB_BYTES for index in range(3)}
        manager.layer_weight_bytes = lambda: layer_bytes
        manager.layer_host_store_bytes = lambda: layer_bytes

        candidates = self._collect(
            "transformer",
            _FakeLayerwiseDit([manager]),
            LAYERWISE_OFFLOAD,
            num_inference_steps=3,
            used_components={"transformer"},
            layerwise_layer_uses={"transformer": {"layers": (3, 3, 3)}},
            host_transition_headroom_bytes=16 * GIB_BYTES,
            host_pin_headroom_bytes=16 * GIB_BYTES,
            request_duration_ns=1_000_000_000,
            latency_upper_bound_ns_by_component={"transformer": 1},
        )

        assert len(candidates) > 8

    def test_default_resident_component_keeps_offload_as_a_target(self):
        candidates = self._collect(
            "text_encoder", nn.Linear(4, 4), RESIDENT, num_inference_steps=1
        )

        by_mode = {candidate.target_mode(): candidate for candidate in candidates}
        assert set(by_mode) == _expected_frontier_modes(COMPONENT_OFFLOAD, RESIDENT)
        assert by_mode[RESIDENT].current_placement
        assert by_mode[COMPONENT_OFFLOAD].inactive_device_delta_bytes < 0
        assert by_mode[COMPONENT_OFFLOAD].device_transition_delta_bytes < 0
        assert by_mode[COMPONENT_OFFLOAD].host_materialize_scratch_bytes > 0

    def test_default_resident_dit_exposes_complete_layerwise_frontier(self):
        candidates = self._collect(
            "transformer_2",
            _FakeLazyLayerwiseDit(num_layers=3),
            RESIDENT,
            num_inference_steps=4,
            layerwise_tuning_of=_tuning(1.0),
        )

        layerwise = _targets_of(candidates, LAYERWISE_OFFLOAD)
        resident = _targets_of(candidates, RESIDENT)[0]
        assert {
            candidate.target_mode() for candidate in candidates
        } == _expected_frontier_modes(COMPONENT_OFFLOAD, LAYERWISE_OFFLOAD, RESIDENT)
        assert {
            candidate.target_layerwise_resident_layers for candidate in layerwise
        } == {(0,), (1,), (2,), (3,)}
        assert all(candidate.residency_mode == RESIDENT for candidate in layerwise)
        assert {
            candidate.host_materialize_scratch_bytes for candidate in layerwise
        } == {resident.target_device_weight_bytes}

    @pytest.mark.parametrize(
        "component_name",
        (
            "text_encoder",
            "text_encoder_2",
            "image_encoder",
            "image_encoder_2",
            "transformer",
            "transformer_2",
            "video_dit",
            "video_dit_2",
            "audio_dit",
            "audio_dit_2",
            "connectors",
            "dual_tower_bridge",
            "vae",
            "vae_2",
            "video_vae",
            "audio_vae",
            "condition_image_encoder",
        ),
    )
    @pytest.mark.parametrize(
        "startup_mode", (COMPONENT_OFFLOAD, LAYERWISE_OFFLOAD, RESIDENT)
    )
    def test_every_serving_component_group_gets_a_complete_frontier(
        self, component_name, startup_mode
    ):
        module = (
            _FakeLayerwiseDit([_manager(4)])
            if startup_mode == LAYERWISE_OFFLOAD
            else _FakeLazyLayerwiseDit(num_layers=4)
        )

        candidates = self._collect(
            component_name,
            module,
            startup_mode,
            num_inference_steps=8,
            layerwise_tuning_of=_tuning(0.0),
        )

        assert {
            candidate.target_mode() for candidate in candidates
        } == _expected_frontier_modes(COMPONENT_OFFLOAD, LAYERWISE_OFFLOAD, RESIDENT)
        assert _targets_of(candidates, LAYERWISE_OFFLOAD, layers=(2,))

    def test_large_host_pin_frontier_is_bounded_and_keeps_extremes(self):
        layer_bytes = {index: 1 << index for index in range(24)}
        manager = SimpleNamespace(
            num_layers=24,
            residency_policy="leading",
            pin_cpu_memory=True,
            layer_weight_bytes=lambda: layer_bytes,
            layer_host_store_bytes=lambda: layer_bytes,
            pinnable_layer_indices=lambda: tuple(layer_bytes),
        )

        targets = _layerwise_pin_targets(
            managers=[manager],
            resident_layers=(0,),
            current_pinned_layers=((),),
            uses_per_streamed_layer=1,
            max_targets=16,
        )

        assert len(targets) <= 16
        assert ((),) in targets
        assert (tuple(layer_bytes),) in targets

    def test_large_measured_resident_frontier_is_bounded_and_keeps_anchors(self):
        targets = _layerwise_resident_targets(
            [_manager(70, prefix="first"), _manager(70, prefix="second")],
            layer_uses=((8,) * 70, (8,) * 70),
            current_resident_layers=(13, 17),
        )

        assert len(targets) <= MAX_LAYERWISE_RESIDENT_TARGETS
        for anchor in ((0, 0), (70, 70), (70, 0), (0, 70), (13, 17)):
            assert anchor in targets

    def test_large_policy_frontier_is_bounded_and_keeps_extremes(self):
        managers = [
            SimpleNamespace(num_layers=4, residency_policy=RESIDENCY_POLICY_LEADING)
            for _ in range(80)
        ]

        targets = _layerwise_policy_targets(
            managers=managers,
            resident_layers=(2,) * len(managers),
            tune_policy=True,
        )

        assert len(targets) == MAX_LAYERWISE_POLICY_TARGETS
        assert (RESIDENCY_POLICY_LEADING,) * len(managers) in targets
        assert (RESIDENCY_POLICY_STRIDED,) * len(managers) in targets

    def test_measured_resident_frontier_keeps_current_one_shot_layout(self):
        targets = _layerwise_resident_targets(
            [_manager(3, prefix="encoder"), _manager(2, prefix="decoder")],
            layer_uses=((0, 0, 0), (1, 1)),
            current_resident_layers=(2, 1),
        )

        assert targets == [(0, 0), (2, 1)]

    def test_mixed_dtype_coarse_component_does_not_add_virtual_layerwise(self):
        candidates = self._collect(
            "vae",
            _FakeLazyLayerwiseDit(),
            COMPONENT_OFFLOAD,
            mixed_dtype_components={"vae"},
            layerwise_tuning_of=_tuning(1.0),
        )

        assert {
            candidate.target_mode() for candidate in candidates
        } == _expected_frontier_modes(COMPONENT_OFFLOAD, RESIDENT)

    def test_required_resident_component_has_no_tunable_frontier(self):
        candidates = self._collect(
            "transformer_2",
            nn.Linear(4, 4),
            RESIDENT,
            num_inference_steps=1,
            required_resident_components={"transformer_2"},
        )

        assert candidates == []

    def test_resident_seed_preserves_unconfigured_layerwise_frontier(self):
        candidates = self._collect(
            "text_encoder",
            _FakeLazyLayerwiseDit(num_layers=3),
            RESIDENT,
            baseline=LAYERWISE_OFFLOAD,
            num_inference_steps=1,
            layerwise_tuning_of=_tuning(1.0),
        )

        assert {
            candidate.target_mode() for candidate in candidates
        } == _expected_frontier_modes(COMPONENT_OFFLOAD, LAYERWISE_OFFLOAD, RESIDENT)
        assert all(candidate.residency_mode == RESIDENT for candidate in candidates)
        assert _targets_of(candidates, RESIDENT)[0].current_placement

    def test_virtual_layerwise_frontier_pins_prefixes_and_reuses_host_weights(self):
        candidates = self._collect(
            "transformer",
            _FakeLazyLayerwiseDit(num_layers=3),
            COMPONENT_OFFLOAD,
            num_inference_steps=4,
            layerwise_tuning_of=_tuning(1.0),
        )

        streamed = _targets_of(candidates, LAYERWISE_OFFLOAD, layers=(0,))
        by_pins = {
            candidate.target_layerwise_pinned_layers: candidate
            for candidate in streamed
        }
        assert set(by_pins) == {((),), ((0,),), ((0, 1),), ((0, 1, 2),)}
        fully_pinned = by_pins[((0, 1, 2),)]
        assert fully_pinned.pinned_host_delta_bytes > 0
        assert (
            fully_pinned.host_pin_scratch_bytes == fully_pinned.pinned_host_delta_bytes
        )
        # Streaming reuses the host weights component offload already holds.
        assert streamed[0].device_transition_delta_bytes == 0
        assert streamed[0].active_device_delta_bytes < 0
        resident = _targets_of(candidates, RESIDENT)[0]
        assert (
            0
            < streamed[0].host_materialize_scratch_bytes
            < resident.target_device_weight_bytes
        )


class TestCandidateRanking:
    def test_post_request_hint_order_matches_promotion_order(self):
        # The recommendation log and the adjustment plan share one ranking, so
        # the hint lists components in the order auto mode would promote them.
        candidates = [
            _candidate("vae", weight_gib=1),
            _candidate(
                "transformer", mode=LAYERWISE_OFFLOAD, weight_gib=10, h2d_gib=500
            ),
            _candidate("text_encoder", weight_gib=7),
        ]
        ranked = rank_candidates_by_h2d_savings(candidates)
        assert [candidate.component_name for candidate in ranked] == [
            "transformer",
            "text_encoder",
            "vae",
        ]
        plan = _plan(budget_gib=1000, estimated_gib=50, candidates=candidates)
        assert [candidate.component_name for candidate in plan.changes] == [
            candidate.component_name for candidate in ranked
        ]


class _StubResidencyArgs:
    """Duck-typed stand-in for the ServerArgs hooks that apply and rollback use."""

    def __init__(self, host_pin_budget=None):
        self.auto_modes: dict[str, str] = {}
        self._host_pin_budget = host_pin_budget

    def auto_residency_mode(self, component_name):
        return self.auto_modes.get(component_name)

    def residency_mode(self, component_name):
        return self.auto_modes.get(component_name, COMPONENT_OFFLOAD)

    def set_auto_residency_mode(self, component_name, mode):
        self.auto_modes[component_name] = mode

    def clear_auto_residency_mode(self, component_name):
        self.auto_modes.pop(component_name, None)

    def host_pin_budget(self):
        return self._host_pin_budget


def _apply(args, modules, *changes, rank=None, **plan_fields):
    plan = AutoResidencyPlan(changes=list(changes), **plan_fields)
    return apply_residency_changes(
        plan=plan, modules=modules, server_args=args, rank=rank
    )


def _rollback(args, modules, applied):
    rollback_residency_changes(applied=applied, modules=modules, server_args=args)


def _handoff_managers(monkeypatch):
    """Two one-layer managers whose pins, loads and pinned-memory flushes share a log."""
    events: list[str] = []
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.managers.memory_managers."
        "residency.apply.release_unused_pinned_memory",
        lambda: events.append("flush"),
    )
    # One worker, one pinned-host ledger: the two components share it.
    budget = HostPinBudget(available_bytes=GIB_BYTES, reserve_bytes=0)
    source, target = (
        _manager(1, event_log=events, event_name=name, pin_budget=budget)
        for name in ("source", "target")
    )
    return events, source, target


class TestApplyAndRollback:
    def test_lazy_layerwise_configuration_rolls_back_to_component_offload(self):
        module = _FakeLazyLayerwiseDit(num_layers=4)
        args = _StubResidencyArgs()
        candidates = collect_residency_targets(
            modules={"transformer": module},
            residency_mode_of=lambda _name: COMPONENT_OFFLOAD,
            explicit_residency_mode_of=lambda _name: None,
            custom_strategy_names=(),
            num_inference_steps=10,
            layerwise_tuning_of=_tuning(0.0),
        )
        target = next(
            candidate
            for candidate in _targets_of(candidates, LAYERWISE_OFFLOAD, (2,))
            if candidate.target_layerwise_pinned_layers == ((0, 1, 2, 3),)
        )

        applied = _apply(args, {"transformer": module}, target)
        (manager,) = module.layerwise_offload_managers
        assert manager.resident_layers == 2
        assert manager.pinned_layer_indices() == (0, 1, 2, 3)
        assert args.auto_modes == {"transformer": LAYERWISE_OFFLOAD}

        _rollback(args, {"transformer": module}, applied)
        assert module.layerwise_offload_managers == []
        assert args.auto_modes == {}
        assert module.layers[0].weight.device.type == "cpu"
        assert manager.load_all_layers_calls == 0

    def test_layerwise_can_become_component_offload_and_rollback(self):
        module = _FakeLazyLayerwiseDit(num_layers=4)
        args = _StubResidencyArgs()
        module.configure_layerwise_offload(args)
        (manager,) = module.layerwise_offload_managers
        manager.set_pinned_layers((0,))
        args.auto_modes["text_encoder"] = LAYERWISE_OFFLOAD
        candidates = collect_residency_targets(
            modules={"text_encoder": module},
            residency_mode_of=lambda _name: LAYERWISE_OFFLOAD,
            explicit_residency_mode_of=lambda _name: None,
            custom_strategy_names=(),
            num_inference_steps=1,
        )
        target = _targets_of(candidates, COMPONENT_OFFLOAD)[0]

        applied = _apply(args, {"text_encoder": module}, target)
        assert module.layerwise_offload_managers == []
        assert args.auto_modes == {"text_encoder": COMPONENT_OFFLOAD}
        assert module.layers[0].weight.device.type == "cpu"
        assert target.target_resident_weight_bytes == 0
        assert manager.load_all_layers_calls == 0

        # a lazy stage-owned component can leave the name index before rollback
        _rollback(args, {}, applied)
        assert args.auto_modes == {"text_encoder": LAYERWISE_OFFLOAD}
        (restored,) = module.layerwise_offload_managers
        assert restored.pinned_layer_indices() == (0,)

    def test_component_offload_promotion_materializes_before_validation(self):
        module, moves = nn.Linear(4, 4), []
        module.to = lambda device, **_: moves.append(device) or module
        args = _StubResidencyArgs()

        applied = _apply(
            args, {"text_encoder": module}, _candidate("text_encoder", weight_gib=1)
        )
        assert args.auto_modes == {"text_encoder": RESIDENT}
        assert moves == [current_platform.get_local_torch_device()]
        assert [change.component_name for change in applied] == ["text_encoder"]

        _rollback(args, {"text_encoder": module}, applied)
        assert args.auto_modes == {}
        assert moves[-1] == "cpu"

    def test_component_resident_can_be_demoted_and_rollback_restores_it(self):
        module, args = nn.Linear(4, 4), _StubResidencyArgs()
        args.auto_modes["text_encoder"] = RESIDENT
        demote = _target(
            "text_encoder",
            mode=COMPONENT_OFFLOAD,
            target=COMPONENT_OFFLOAD,
            inactive_device_delta_gib=-1,
        )

        applied = _apply(args, {"text_encoder": module}, demote)
        assert args.auto_modes == {"text_encoder": COMPONENT_OFFLOAD}

        _rollback(args, {"text_encoder": module}, applied)
        assert args.auto_modes == {"text_encoder": RESIDENT}

    @pytest.mark.parametrize("commit", [False, True])
    def test_layerwise_promotion_keeps_host_stores_until_validation(self, commit):
        manager = _manager(1)
        manager.set_use_dtype(torch.float16)
        manager._pinned_layers = (0,)
        module, args = _FakeLayerwiseDit([manager]), _StubResidencyArgs()
        promote = _candidate("transformer", mode=LAYERWISE_OFFLOAD, weight_gib=1)

        applied = _apply(args, {"transformer": module}, promote)
        # every layer loads in its stored dtype; pins stay until validation decides
        assert manager.use_dtype is None
        assert (manager.load_all_layers_calls, manager.remove_hooks_calls) == (1, 1)
        assert manager.enabled is False
        assert manager.pinned_layer_indices() == (0,)
        assert manager.release_host_stores_calls == 0

        if commit:
            commit_residency_changes(
                applied=applied, modules={"transformer": module}, server_args=args
            )
            assert manager.release_host_stores_calls == 1
            assert module.layerwise_offload_managers == []
        else:
            _rollback(args, {"transformer": module}, applied)
            assert (manager.enabled, manager.register_hooks_calls) == (True, 1)
            assert args.auto_modes == {}

    def test_partial_layerwise_promotion_restores_exact_group_counts(self):
        managers = [_manager(3, resident_layers=1), _manager(2)]
        module, args = _FakeLayerwiseDit(managers), _StubResidencyArgs()

        applied = _apply(
            args,
            {"transformer": module},
            _target(layers=(2, 2), resident_gib=1, h2d_gib=10),
        )
        assert [manager.resident_layers for manager in managers] == [2, 2]
        assert args.auto_modes == {"transformer": LAYERWISE_OFFLOAD}

        _rollback(args, {"transformer": module}, applied)
        assert [manager.resident_layers for manager in managers] == [1, 0]

    def test_permanent_layerwise_can_be_demoted_and_rollback_restores_it(self):
        manager = _manager(2, resident_layers=2)
        module, args = _FakeLayerwiseDit([manager]), _StubResidencyArgs()
        module.disable_offload()
        args.auto_modes["transformer"] = RESIDENT

        applied = _apply(
            args,
            {"transformer": module},
            _target(target=LAYERWISE_OFFLOAD, layers=(1,)),
        )
        assert (manager.enabled, manager.resident_layers) == (True, 1)
        assert args.auto_modes == {"transformer": LAYERWISE_OFFLOAD}

        _rollback(args, {"transformer": module}, applied)
        assert (manager.enabled, manager.resident_layers) == (False, 2)
        assert args.auto_modes == {"transformer": RESIDENT}

    def test_partial_layerwise_policy_change_rolls_back_exact_layout(self):
        manager = _manager(4, resident_layers=2)
        module, args = _FakeLayerwiseDit([manager]), _StubResidencyArgs()
        strided = _target(
            layers=(2,), target_layerwise_residency_policies=(RESIDENCY_POLICY_STRIDED,)
        )

        applied = _apply(args, {"transformer": module}, strided)
        assert manager.residency_policy == RESIDENCY_POLICY_STRIDED

        _rollback(args, {"transformer": module}, applied)
        assert manager.resident_layers == 2
        assert manager.residency_policy == RESIDENCY_POLICY_LEADING

    def test_finalize_checks_every_group_before_releasing_any_host_store(self):
        """A module left half-disabled keeps all of its host stores.

        Those stores are what a rollback restores from, so finalizing has to
        be all-or-nothing: releasing the disabled groups and only then finding
        an enabled one would leave a module that can neither serve nor roll back.
        """
        disabled, enabled = (_manager(2, prefix=name) for name in ("first", "second"))
        disabled.enabled = False
        module = _FakeLayerwiseDit([disabled, enabled])

        with pytest.raises(RuntimeError) as raised:
            module.finalize_resident_layerwise_placement()

        assert disabled.release_host_stores_calls == 0
        assert module.layerwise_offload_managers == [disabled, enabled]
        assert "while offload is enabled" in str(raised.value)

    def test_mid_failure_rolls_back_already_applied_promotions(self):
        manager = _manager(1)
        args = _StubResidencyArgs()
        with pytest.raises(RuntimeError, match="missing_component"):
            _apply(
                args,
                {"transformer": _FakeLayerwiseDit([manager])},
                _candidate("transformer", mode=LAYERWISE_OFFLOAD, weight_gib=1),
                _candidate("missing_component", weight_gib=1),
            )
        assert args.auto_modes == {}
        # every target is checked before any placement is touched
        assert manager.enabled is True
        assert (manager.load_all_layers_calls, manager.register_hooks_calls) == (0, 0)

    def test_hostpin_handoff_releases_all_components_before_acquiring(
        self, monkeypatch
    ):
        events, source, target = _handoff_managers(monkeypatch)
        source._pinned_layers = (0,)
        modules = {
            "source": _FakeLayerwiseDit([source]),
            "target": _FakeLayerwiseDit([target]),
        }

        applied = _apply(
            _StubResidencyArgs(),
            modules,
            _target("target", layers=(0,), pinned=((0,),), pinned_host_delta_bytes=64),
            _target("source", layers=(0,), pinned=((),), pinned_host_delta_bytes=-64),
        )
        assert events == ["source:unpin", "flush", "target:pin"]
        assert all(change.pinned_host_changed for change in applied)

    def test_hostpin_rollback_releases_new_owner_before_restoring_old_owner(
        self, monkeypatch
    ):
        events, source, target = _handoff_managers(monkeypatch)
        target._pinned_layers = (0,)
        modules = {
            "source": _FakeLayerwiseDit([source]),
            "target": _FakeLayerwiseDit([target]),
        }
        applied = [
            AppliedResidencyChange(
                component_name=name,
                residency_mode=LAYERWISE_OFFLOAD,
                previous_layerwise_resident_layers=(0,),
                previous_layerwise_pinned_layers=previous_pins,
                pinned_host_changed=True,
            )
            for name, previous_pins in (("source", ((0,),)), ("target", ((),)))
        ]

        _rollback(_StubResidencyArgs(), modules, applied)
        assert events == ["target:unpin", "flush", "source:pin"]

    def test_rollback_unpins_lazy_owner_before_restoring_device_growth(
        self, monkeypatch
    ):
        events, source, target = _handoff_managers(monkeypatch)
        source._pinned_layers = (0,)
        lazy = _FakeLazyLayerwiseDit(num_layers=1)

        def configure(*args, **kwargs):
            lazy.layerwise_offload_managers = [target]

        monkeypatch.setattr(lazy, "configure_layerwise_offload", configure)
        args = _StubResidencyArgs(source.pin_budget)
        args.set_auto_residency_mode("target", RESIDENT)
        modules = {"source": _FakeLayerwiseDit([source]), "target": lazy}
        applied = _apply(
            args,
            modules,
            _target(
                "source",
                layers=(0,),
                pinned=((),),
                pinned_host_delta_bytes=-64,
                device_transition_delta_bytes=64,
            ),
            _target(
                "target",
                mode=RESIDENT,
                target=LAYERWISE_OFFLOAD,
                layers=(0,),
                pinned=((0,),),
                pinned_host_delta_bytes=64,
            ),
        )
        assert target.pinned_layer_indices() == (0,)
        events.clear()

        _rollback(args, modules, applied)
        assert events[:3] == ["target:unpin", "flush", "source:pin"]
        assert source.pinned_layer_indices() == (0,)
        assert lazy.layerwise_offload_managers == []
        assert args.residency_mode("target") == RESIDENT

    def test_vram_handoff_releases_before_materializing(self, monkeypatch):
        events, source, target = _handoff_managers(monkeypatch)
        modules = {
            "source": _FakeLayerwiseDit([source]),
            "target": _FakeLayerwiseDit([target]),
        }
        modules["source"].disable_offload()
        events.clear()

        _apply(
            _StubResidencyArgs(),
            modules,
            _target(
                "target",
                target=RESIDENT,
                layers=(1,),
                device_transition_delta_bytes=64,
                active_device_delta_bytes=-100,
            ),
            _target(
                "source",
                target=LAYERWISE_OFFLOAD,
                layers=(0,),
                device_transition_delta_bytes=-64,
                active_device_delta_bytes=100,
            ),
        )
        assert events == ["source:sync", "target:load"]

    def test_vram_rollback_releases_before_restoring_resident_layers(self, monkeypatch):
        events, _, transformer = _handoff_managers(monkeypatch)
        text_encoder = nn.Module()
        text_encoder.to = lambda *_, **__: events.append("text_encoder:release")
        applied = [
            AppliedResidencyChange(
                component_name="text_encoder",
                residency_mode=COMPONENT_OFFLOAD,
                applied_device_delta_bytes=10,
            ),
            AppliedResidencyChange(
                component_name="transformer",
                residency_mode=LAYERWISE_OFFLOAD,
                previous_layerwise_resident_layers=(1,),
                previous_layerwise_pinned_layers=((),),
                previous_layerwise_offload_enabled=False,
                applied_device_delta_bytes=-10,
            ),
        ]

        _rollback(
            _StubResidencyArgs(),
            {
                "text_encoder": text_encoder,
                "transformer": _FakeLayerwiseDit([transformer]),
            },
            applied,
        )
        assert events == ["text_encoder:release", "target:load"]

    def test_failed_rollback_raises_rollback_error_with_visible_cause(self):
        class _BrokenArgs(_StubResidencyArgs):
            def clear_auto_residency_mode(self, component_name):
                # str(AssertionError()) is empty; the error must still name it
                raise AssertionError()

        failing = _manager(1)
        failing.fail_load = True
        with pytest.raises(AutoResidencyRollbackError) as error:
            _apply(
                _BrokenArgs(),
                {
                    "text_encoder": nn.Linear(2, 2),
                    "transformer": _FakeLayerwiseDit([failing]),
                },
                _candidate("text_encoder", weight_gib=1),
                _candidate("transformer", mode=LAYERWISE_OFFLOAD, weight_gib=1),
            )
        assert "AssertionError" in str(error.value)
        assert "CUDA out of memory" in str(error.value)

    def test_rollback_keeps_going_past_a_broken_component(self):
        released: list[str] = []

        class _PartialArgs(_StubResidencyArgs):
            def clear_auto_residency_mode(self, component_name):
                if component_name == "vae":
                    raise RuntimeError("boom")
                released.append(component_name)

        applied = [
            AppliedResidencyChange(
                component_name=name, residency_mode=COMPONENT_OFFLOAD
            )
            for name in ("text_encoder", "vae")
        ]
        with pytest.raises(RuntimeError, match="vae"):
            _rollback(_PartialArgs(), {}, applied)
        # the earlier-applied change is still undone
        assert released == ["text_encoder"]

    @pytest.mark.parametrize("fail", [False, True])
    def test_rank_hostpin_quota_is_restored_by_rollback_and_failed_apply(self, fail):
        budget = HostPinBudget(
            available_bytes=40 * GIB_BYTES, reserve_bytes=2 * GIB_BYTES
        )
        args = _StubResidencyArgs(host_pin_budget=budget)
        promote = _target(
            "missing" if fail else "text_encoder",
            mode=COMPONENT_OFFLOAD,
            target=RESIDENT,
            resident_gib=1,
            h2d_gib=1,
        )
        modules = {"text_encoder": nn.Linear(2, 2)}
        quota = {"rank": 0, "host_pin_target_bytes_by_rank": {0: 12 * GIB_BYTES}}

        if fail:
            with pytest.raises(RuntimeError, match="is missing"):
                _apply(args, modules, promote, **quota)
        else:
            applied = _apply(args, modules, promote, **quota)
            assert (budget.available_bytes, budget.reserve_bytes) == (12 * GIB_BYTES, 0)
            _rollback(args, modules, applied)
        assert (budget.available_bytes, budget.reserve_bytes) == (
            40 * GIB_BYTES,
            2 * GIB_BYTES,
        )
        assert budget.planning_capacity_bytes == 38 * GIB_BYTES


class TestAppliedChangesLog:
    def test_reports_runtime_transition_and_kill_switch(self):
        plan = AutoResidencyPlan(
            changes=[
                _candidate("text_encoder", mode=LAYERWISE_OFFLOAD, weight_gib=7),
                _candidate("vae", weight_gib=1),
            ]
        )
        message = format_applied_changes(plan=plan)
        assert "text_encoder: layerwise-offload -> resident" in message
        assert "vae: component-offload -> resident" in message
        assert "Startup flags may use a different load path" in message
        assert "--component-residency" not in message
        assert "SGLANG_DIFFUSION_DISABLE_AUTO_RESIDENCY=1" in message


class TestWarmupFrameAdjustment:
    def _server_args(self, *, bcg: bool = False, num_gpus: int = 1) -> SimpleNamespace:
        return SimpleNamespace(
            pipeline_config=LongLive2T2VConfig(),
            pipeline_class_name=None,
            enable_breakable_cuda_graph=bcg,
            num_gpus=num_gpus,
        )

    def _defaults(self) -> SimpleNamespace:
        return SimpleNamespace(
            num_frames=61,
            adjust_frames=True,
            enable_sequence_shard=None,
            num_frames_round_down=False,
        )

    def test_capped_frames_keep_the_model_frame_contract(self):
        # LongLive2 default 61 frames is capped to 17, whose 5 latent frames
        # break the 8-frame causal block; the builder must re-align to 29.
        assert SERVER_WARMUP_MAX_VIDEO_FRAMES == 17
        num_frames = _resolve_warmup_num_frames(
            self._server_args(), self._defaults(), server_based_warmup=True
        )
        assert num_frames == 29

    def test_bcg_keeps_full_serving_frames(self):
        num_frames = _resolve_warmup_num_frames(
            self._server_args(bcg=True), self._defaults(), server_based_warmup=True
        )
        assert num_frames == 61

    def test_non_server_warmup_keeps_default_frames(self):
        num_frames = _resolve_warmup_num_frames(
            self._server_args(), self._defaults(), server_based_warmup=False
        )
        assert num_frames == 61

    def test_capped_frames_get_the_gpu_alignment_real_requests_get(self):
        # a frame-aligning pipeline (no sequence shard) on multiple GPUs:
        # 17 frames -> 5 latent frames -> ceil to 6 latents on 2 GPUs -> 21
        args = SimpleNamespace(
            pipeline_config=SimpleNamespace(
                task_type=ModelTaskType.T2V,
                adjust_num_frames=lambda n: n,
                vae_config=SimpleNamespace(
                    use_temporal_scaling_frames=True,
                    arch_config=SimpleNamespace(temporal_compression_ratio=4),
                ),
            ),
            pipeline_class_name=None,
            enable_breakable_cuda_graph=False,
            num_gpus=2,
        )
        defaults = SimpleNamespace(
            num_frames=81,
            adjust_frames=True,
            enable_sequence_shard=None,
            num_frames_round_down=False,
        )
        num_frames = _resolve_warmup_num_frames(
            args, defaults, server_based_warmup=True
        )
        assert num_frames == 21


class TestAutoResidencyWarmupShape:
    def _patch_gate(self, monkeypatch, reason: str | None = None) -> None:
        monkeypatch.setattr(
            "sglang.multimodal_gen.runtime.warmup.request_builder.auto_residency_args_skip_reason",
            lambda _args: reason,
        )

    def _wan_like_args(self) -> SimpleNamespace:
        return SimpleNamespace(
            pipeline_config=SimpleNamespace(
                task_type=ModelTaskType.T2V,
                adjust_num_frames=lambda n: n,
            ),
            num_gpus=1,
        )

    def _defaults(
        self,
        num_frames: int,
        *,
        width: int | None = 1280,
        height: int | None = 720,
        supported_resolutions=None,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            width=width,
            height=height,
            num_frames=num_frames,
            supported_resolutions=supported_resolutions,
            adjust_frames=True,
            enable_sequence_shard=None,
            num_frames_round_down=False,
        )

    def test_capped_video_gets_a_full_shape_probe(self, monkeypatch):
        self._patch_gate(monkeypatch)
        probe = _resolve_auto_residency_warmup_shape(
            self._wan_like_args(),
            self._defaults(81),
            warmup_shape=(832, 480, 17),
            server_based_warmup=True,
        )
        assert probe == (1280, 720, 81)

    def test_matching_warmup_needs_no_probe(self, monkeypatch):
        self._patch_gate(monkeypatch)
        probe = _resolve_auto_residency_warmup_shape(
            self._wan_like_args(),
            self._defaults(17, width=832, height=480),
            warmup_shape=(832, 480, 17),
            server_based_warmup=True,
        )
        assert probe is None

    def test_unknown_target_resolution_skips_probe(self, monkeypatch):
        self._patch_gate(monkeypatch)
        probe = _resolve_auto_residency_warmup_shape(
            self._wan_like_args(),
            self._defaults(81, width=None, height=None),
            warmup_shape=(832, 480, 17),
            server_based_warmup=True,
        )
        assert probe is None

    def test_skip_gate_disables_probe(self, monkeypatch):
        # Full-shape calibration must share the adjustment's own gate (kill
        # switch, quantized, manual, ...).
        self._patch_gate(monkeypatch, reason="performance_mode=manual")
        probe = _resolve_auto_residency_warmup_shape(
            self._wan_like_args(),
            self._defaults(81),
            warmup_shape=(832, 480, 17),
            server_based_warmup=True,
        )
        assert probe is None

    def test_supported_resolution_fills_missing_target_size(self, monkeypatch):
        self._patch_gate(monkeypatch)
        probe = _resolve_auto_residency_warmup_shape(
            self._wan_like_args(),
            self._defaults(
                81,
                width=None,
                height=None,
                supported_resolutions=[(832, 480), (1024, 1024)],
            ),
            warmup_shape=(832, 480, 17),
            server_based_warmup=True,
        )
        assert probe == (1024, 1024, 81)


class TestAutoResidencySkipReason:
    def _base_args(self, **overrides) -> SimpleNamespace:
        args = SimpleNamespace(
            performance_mode="auto",
            warmup_mode="server",
            warmup_resolutions=None,
            disagg_role="monolithic",
            backend="sglang",
            enable_breakable_cuda_graph=False,
            enable_torch_compile=False,
            batching_max_size=1,
            dp_size=1,
            ulysses_degree=1,
            use_fsdp_inference=False,
            quantization=None,
            component_quantizations={},
            transformer_weights_path=None,
            nunchaku_config=None,
            direct_gpu_weight_loading=False,
            ltx2_two_stage_device_mode=None,
            pipeline_class_name=None,
            pipeline_config=SimpleNamespace(
                task_type=ModelTaskType.T2V,
                supports_auto_residency=True,
            ),
        )
        for key, value in overrides.items():
            setattr(args, key, value)
        return args

    def _skip_reason(self, args):
        from sglang.multimodal_gen.runtime.warmup.server import (
            auto_residency_skip_reason,
        )

        return auto_residency_skip_reason(args)

    def test_env_kill_switch(self, monkeypatch):
        monkeypatch.setenv("SGLANG_DIFFUSION_DISABLE_AUTO_RESIDENCY", "1")
        reason = self._skip_reason(self._base_args())
        assert (
            reason is not None and "SGLANG_DIFFUSION_DISABLE_AUTO_RESIDENCY" in reason
        )

    def test_manual_performance_mode(self, monkeypatch):
        monkeypatch.delenv("SGLANG_DIFFUSION_DISABLE_AUTO_RESIDENCY", raising=False)
        reason = self._skip_reason(self._base_args(performance_mode="manual"))
        assert reason == "performance_mode=manual"

    @pytest.mark.parametrize(
        "overrides, expected_fragment",
        [
            ({"warmup_mode": "request"}, "server warmup"),
            ({"disagg_role": "denoiser"}, "server warmup"),
            ({"backend": "diffusers"}, "diffusers"),
            (
                {"ltx2_two_stage_device_mode": "original"},
                "LTX-2 original two-stage placement",
            ),
            (
                {"pipeline_class_name": "LTX2TwoStagePipeline"},
                "legacy LTX-2 two-stage placement",
            ),
            ({"enable_breakable_cuda_graph": True}, "CUDA graph"),
            # compile warmup strips the memory layout (layerwise DiT +
            # resident aux components on CPU): its peaks are not serving peaks
            ({"enable_torch_compile": True}, "stripped memory layout"),
            ({"batching_max_size": 4}, "batching"),
            (
                {
                    "pipeline_config": SimpleNamespace(
                        task_type=ModelTaskType.T2V,
                        supports_auto_residency=False,
                    )
                },
                "post-warmup residency changes",
            ),
        ],
    )
    def test_excluded_paths(self, monkeypatch, overrides, expected_fragment):
        monkeypatch.delenv("SGLANG_DIFFUSION_DISABLE_AUTO_RESIDENCY", raising=False)
        monkeypatch.delenv("SGLANG_CACHE_DIT_ENABLED", raising=False)
        reason = self._skip_reason(self._base_args(**overrides))
        assert reason is not None and expected_fragment in reason

    @pytest.mark.parametrize(
        "overrides",
        [
            {"quantization": "fp8"},
            {"component_quantizations": {"image_encoder": "fp8"}},
            {"transformer_weights_path": "/x.safetensors"},
            {"direct_gpu_weight_loading": True},
        ],
    )
    def test_fixed_loading_paths_still_calibrate_other_components(
        self, monkeypatch, overrides
    ):
        monkeypatch.delenv("SGLANG_DIFFUSION_DISABLE_AUTO_RESIDENCY", raising=False)
        monkeypatch.delenv("SGLANG_CACHE_DIT_ENABLED", raising=False)
        monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
        reason = self._skip_reason(self._base_args(**overrides))
        assert reason is None

    @pytest.mark.parametrize(
        "overrides, fixed",
        [
            ({"quantization": "fp8"}, {"transformer", "transformer_2"}),
            ({"component_quantizations": {"image_encoder": "fp8"}}, {"image_encoder"}),
            ({"transformer_weights_path": "/x.safetensors"}, set()),
            ({"direct_gpu_weight_loading": True}, {"transformer", "transformer_2"}),
            ({"nunchaku_config": SimpleNamespace()}, {"transformer", "transformer_2"}),
            ({"nunchaku_config": NunchakuSVDQuantArgs()}, set()),
            (
                {"ltx2_two_stage_device_mode": "original"},
                {"transformer", "transformer_2"},
            ),
            ({"ltx2_two_stage_device_mode": "resident"}, set()),
        ],
    )
    def test_fixed_loading_components_are_excluded_individually(self, overrides, fixed):
        from sglang.multimodal_gen.runtime.server_args.auto_tune import (
            fixed_loading_residency_components,
        )

        names = ("transformer", "transformer_2", "image_encoder", "vae")
        args = self._base_args(**overrides)
        assert fixed_loading_residency_components(args, names) == fixed

    def test_cache_dit_excluded(self, monkeypatch):
        monkeypatch.delenv("SGLANG_DIFFUSION_DISABLE_AUTO_RESIDENCY", raising=False)
        monkeypatch.setenv("SGLANG_CACHE_DIT_ENABLED", "true")
        reason = self._skip_reason(self._base_args())
        assert reason is not None and "cache-dit" in reason

    @pytest.mark.parametrize(
        "overrides",
        [
            {"dp_size": 2},
            {"ulysses_degree": 2},
            {"use_fsdp_inference": True},
        ],
    )
    def test_parallel_paths_reach_planner_gate(self, monkeypatch, overrides):
        monkeypatch.delenv("SGLANG_DIFFUSION_DISABLE_AUTO_RESIDENCY", raising=False)
        monkeypatch.delenv("SGLANG_CACHE_DIT_ENABLED", raising=False)
        monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
        reason = self._skip_reason(self._base_args(**overrides))
        assert reason is None

    def test_eligible_path_reaches_planner_gate(self, monkeypatch):
        monkeypatch.delenv("SGLANG_DIFFUSION_DISABLE_AUTO_RESIDENCY", raising=False)
        monkeypatch.delenv("SGLANG_CACHE_DIT_ENABLED", raising=False)
        monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
        reason = self._skip_reason(self._base_args())
        assert reason is None

    def test_eligible_server_warmup_runs_probe_and_step_floor(self, monkeypatch):
        monkeypatch.delenv("SGLANG_DIFFUSION_DISABLE_AUTO_RESIDENCY", raising=False)
        monkeypatch.delenv("SGLANG_CACHE_DIT_ENABLED", raising=False)
        monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
        args = self._base_args(
            warmup_steps=1,
            enable_cfg_parallel=False,
            num_gpus=1,
            pipeline_config=SimpleNamespace(
                task_type=ModelTaskType.T2V,
                supports_auto_residency=True,
                adjust_num_frames=lambda value: value,
                vae_stride=None,
                vae_scale_factor=None,
                vae_config=SimpleNamespace(arch_config=None),
            ),
            is_arg_explicitly_set=lambda _name: False,
        )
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
            args, warmup_resolutions=None, server_based_warmup=True
        )
        assert [
            (
                (req.width, req.height, req.num_frames),
                req.num_inference_steps,
                bool(req.extra.get("auto_residency_full_shape_probe")),
            )
            for req in reqs
        ] == [
            ((832, 480, 17), AUTO_RESIDENCY_TIMING_STEPS, False),
            ((1280, 720, 81), AUTO_RESIDENCY_TIMING_STEPS, True),
            ((832, 480, 17), 2, False),
        ]
        assert all(req.metrics.auto_residency_calibration for req in reqs)
        assert all(not req.metrics.suppress_stage_breakdown for req in reqs)


class TestEstimateAllocatorHeadroom:
    def test_uses_covering_workload_allocator_gap(self):
        small = _record(num_frames=9, peak_gib=10, peak_reserved_gib=11)
        target = _record(num_frames=17, peak_gib=20, peak_reserved_gib=26)

        assert (
            estimate_allocator_headroom_bytes(
                records=[small, target], target_units=target.workload_units()
            )
            == 6 * GIB_BYTES
        )

    def test_keeps_largest_observed_gap_without_covering_workload(self):
        first = _record(peak_gib=10, peak_reserved_gib=12)
        second = _record(peak_gib=15, peak_reserved_gib=19)

        assert (
            estimate_allocator_headroom_bytes(
                records=[first, second], target_units=second.workload_units() * 2
            )
            == 4 * GIB_BYTES
        )


def _patch_discrete_cuda(monkeypatch, *, is_cuda: bool = True, shared: bool = False):
    monkeypatch.setattr(current_platform, "is_cuda", lambda: is_cuda)
    monkeypatch.setattr(current_platform, "device_shares_host_memory", lambda: shared)
    if is_cuda and not torch.cuda.is_available():
        monkeypatch.setattr(
            "sglang.multimodal_gen.runtime.managers.memory_managers."
            "residency.apply.release_unused_pinned_memory",
            lambda: None,
        )


class _SizedLayerwiseManager(LayerwiseOffloadManager):
    """Production layerwise accounting over synthetic per-layer byte sizes."""

    def __init__(
        self,
        model: nn.Module,
        num_layers: int,
        layer_bytes: int,
        *,
        layers_attr_str: str = "blocks",
        prefetch_size: int = 1,
    ):
        super().__init__(
            model=model,
            layers_attr_str=layers_attr_str,
            num_layers=num_layers,
            enabled=False,
            pin_cpu_memory=True,
            prefetch_size=prefetch_size,
            resident_layers=0,
            initialize=False,
        )
        self.enabled = True
        self.prefetch_size = prefetch_size
        self._weight_metadata = {}
        self._mps_cpu_weights = {}
        self._layer_bytes = {i: layer_bytes for i in range(num_layers)}
        self._layer_hosting = {i: "pinned" for i in range(num_layers)}

    def layer_weight_bytes(self) -> dict[int, int]:
        return self._layer_bytes

    def layer_host_store_bytes(self) -> dict[int, int]:
        return self._layer_bytes


class _SizedLayerwiseModule(LayerwiseOffloadableModuleMixin, nn.Module):
    def __init__(
        self,
        layer_name: str,
        num_layers: int,
        layer_bytes: int,
        unmanaged_bytes: int,
        *,
        configured: bool = False,
        prefetch_size: int = 1,
    ):
        nn.Module.__init__(self)
        self.layer_names = [layer_name]
        self.full_weight_bytes = num_layers * layer_bytes + unmanaged_bytes
        self.layer_bytes = layer_bytes
        setattr(
            self, layer_name, nn.ModuleList(nn.Identity() for _ in range(num_layers))
        )
        self.layerwise_offload_managers = (
            [
                _SizedLayerwiseManager(
                    self,
                    num_layers,
                    layer_bytes,
                    layers_attr_str=layer_name,
                    prefetch_size=prefetch_size,
                )
            ]
            if configured
            else []
        )


class _SizedModule(nn.Module):
    def __init__(self, full_weight_bytes: int):
        super().__init__()
        self.full_weight_bytes = full_weight_bytes


def _plan_sized_scenario(
    monkeypatch,
    *,
    vram_gib: float,
    host_pin_gib: float,
    bandwidth: H2DBandwidth,
    modules: dict[str, nn.Module],
    init_modes: dict[str, str],
    steps: int,
    layer_uses: dict[str, dict[str, tuple[int, ...]]],
    phase_peaks_gib: dict[str, float],
    phase_active: dict[str, tuple[str, ...]],
    stage_ms: dict[str, float],
    component_stages: dict[str, tuple[str, ...]],
    used_components: list[str] | None = None,
) -> tuple[AutoResidencyPlan, list[ResidencyTarget], dict[str, int]]:
    _patch_discrete_cuda(monkeypatch, is_cuda=True, shared=False)
    layer_size_by_list = {
        id(getattr(mod, mod.layer_names[0])): mod.layer_bytes
        for mod in modules.values()
        if isinstance(mod, _SizedLayerwiseModule)
    }
    orig_weight_bytes = targets_module._module_weight_bytes
    orig_param_bytes = targets_module._module_parameter_weight_bytes
    orig_estimate = targets_module.estimate_layer_weight_bytes
    monkeypatch.setattr(
        targets_module,
        "_module_weight_bytes",
        lambda m: (
            m.full_weight_bytes
            if isinstance(m, (_SizedModule, _SizedLayerwiseModule))
            else orig_weight_bytes(m)
        ),
    )
    monkeypatch.setattr(
        targets_module,
        "_module_parameter_weight_bytes",
        lambda m: (
            m.full_weight_bytes
            if isinstance(m, (_SizedModule, _SizedLayerwiseModule))
            else orig_param_bytes(m)
        ),
    )
    monkeypatch.setattr(
        targets_module,
        "estimate_layer_weight_bytes",
        lambda layers: (
            {i: layer_size_by_list[id(layers)] for i in range(len(layers))}
            if id(layers) in layer_size_by_list
            else orig_estimate(layers)
        ),
    )

    stage_ns = {name: int(ms * 1_000_000) for name, ms in stage_ms.items()}
    request_ns = sum(stage_ns.values())
    current_pin = targets_module.layerwise_pinned_host_bytes(modules)
    host_pin_cap = int(round(host_pin_gib * GIB_BYTES))
    candidates = collect_residency_targets(
        modules=modules,
        residency_mode_of=lambda name: init_modes[name],
        explicit_residency_mode_of=lambda _name: None,
        custom_strategy_names=(),
        num_inference_steps=steps,
        layerwise_tuning_of=_tuning(1.0),
        pin_cpu_memory=True,
        used_components=(list(modules) if used_components is None else used_components),
        layerwise_layer_uses=layer_uses,
        host_transition_headroom_bytes=256 * GIB_BYTES,
        host_pin_headroom_bytes=max(0, host_pin_cap - current_pin),
        request_duration_ns=request_ns,
        h2d_bandwidth=bandwidth,
    )
    savings = estimate_candidate_latency_savings_ns(
        candidates=candidates,
        request_duration_ns=request_ns,
        stage_duration_ns=stage_ns,
        component_stages=component_stages,
        h2d_bandwidth=bandwidth,
    )
    phase_peaks = {
        phase: int(round(peak * GIB_BYTES)) for phase, peak in phase_peaks_gib.items()
    }
    report = RankResidencyReport(
        rank=0,
        node_rank=0,
        budget_bytes=int(round(vram_gib * GIB_BYTES)),
        estimated_peak_bytes=max(phase_peaks.values()),
        target_workload_measured=True,
        pinned_host_bytes=current_pin,
        host_pin_capacity_bytes=host_pin_cap,
        host_transition_headroom_bytes=256 * GIB_BYTES,
        estimated_peak_bytes_by_phase=phase_peaks,
        active_components_by_phase=phase_active,
        used_components_by_phase=phase_active,
        estimated_request_duration_ns=request_ns,
        candidates=candidates,
        candidate_latency_savings_ns=savings,
    )
    plan = plan_auto_residency(reports=[report])
    return plan, candidates, savings


class TestSnapshotOffloadFrontierAndApply:
    def test_emits_snapshot_offload_only_on_discrete_cuda_and_non_fsdp(
        self, monkeypatch
    ):
        linear = nn.Linear(8, 8)
        dit = _FakeLayerwiseDit([_manager(4)])
        param_bytes = sum(p.numel() * p.element_size() for p in linear.parameters())

        # Discrete CUDA emits SNAPSHOT_OFFLOAD for both coarse and layerwise frontiers.
        _patch_discrete_cuda(monkeypatch, is_cuda=True, shared=False)
        coarse_cands = collect_residency_targets(
            modules={"vae": linear},
            residency_mode_of=lambda _name: COMPONENT_OFFLOAD,
            explicit_residency_mode_of=lambda _name: None,
            custom_strategy_names=(),
            num_inference_steps=10,
        )
        by_mode = {c.target_mode(): c for c in coarse_cands}
        assert set(by_mode) == {COMPONENT_OFFLOAD, SNAPSHOT_OFFLOAD, RESIDENT}
        snap = by_mode[SNAPSHOT_OFFLOAD]
        assert snap.option_key() == "vae:snapshot-offload"
        assert snap.target_device_weight_bytes == 0
        assert snap.target_pinned_host_bytes == param_bytes
        assert (
            by_mode[COMPONENT_OFFLOAD].h2d_bytes_per_request
            < snap.h2d_bytes_per_request
            < by_mode[RESIDENT].h2d_bytes_per_request
        )

        lw_cands = collect_residency_targets(
            modules={"transformer": dit},
            residency_mode_of=lambda _name: LAYERWISE_OFFLOAD,
            explicit_residency_mode_of=lambda _name: None,
            custom_strategy_names=(),
            num_inference_steps=10,
        )
        assert {c.target_mode() for c in lw_cands} == {
            COMPONENT_OFFLOAD,
            SNAPSHOT_OFFLOAD,
            LAYERWISE_OFFLOAD,
            RESIDENT,
        }

        # CPU, shared-memory GPUs, and FSDP-managed modules must omit SNAPSHOT_OFFLOAD.
        for is_cuda, shared in ((False, False), (True, True)):
            _patch_discrete_cuda(monkeypatch, is_cuda=is_cuda, shared=shared)
            cands = collect_residency_targets(
                modules={"vae": linear},
                residency_mode_of=lambda _name: COMPONENT_OFFLOAD,
                explicit_residency_mode_of=lambda _name: None,
                custom_strategy_names=(),
                num_inference_steps=10,
            )
            assert SNAPSHOT_OFFLOAD not in {c.target_mode() for c in cands}

        _patch_discrete_cuda(monkeypatch, is_cuda=True, shared=False)
        monkeypatch.setattr(
            targets_module,
            "is_fsdp_managed_module",
            lambda mod: mod is linear,
        )
        assert (
            collect_residency_targets(
                modules={"vae": linear},
                residency_mode_of=lambda _name: COMPONENT_OFFLOAD,
                explicit_residency_mode_of=lambda _name: None,
                custom_strategy_names=(),
                num_inference_steps=10,
            )
            == []
        )

    def test_host_pin_budget_gates_snapshot_offload_and_falls_back(self, monkeypatch):
        bw = H2DBandwidth(
            pinned_bytes_per_second=24 * GIB_BYTES,
            pageable_bytes_per_second=8 * GIB_BYTES,
        )

        def run(host_pin_gib: float) -> str:
            modules = {
                "text_encoder": _SizedModule(10 * GIB_BYTES),
                "vae": _SizedModule(1 * GIB_BYTES),
            }
            plan, _, _ = _plan_sized_scenario(
                monkeypatch,
                vram_gib=16.0,
                host_pin_gib=host_pin_gib,
                bandwidth=bw,
                modules=modules,
                init_modes={"text_encoder": COMPONENT_OFFLOAD, "vae": RESIDENT},
                steps=10,
                layer_uses={},
                phase_peaks_gib={"encode": 13.0, "decode": 6.0},
                phase_active={"encode": ("text_encoder", "vae"), "decode": ("vae",)},
                stage_ms={"encode": 500.0, "decode": 500.0},
                component_stages={"text_encoder": ("encode",), "vae": ("decode",)},
            )
            modes = {"text_encoder": COMPONENT_OFFLOAD, "vae": RESIDENT}
            for change in plan.changes:
                modes[change.component_name] = change.target_mode()
            return modes["text_encoder"]

        assert run(host_pin_gib=16.0) == SNAPSHOT_OFFLOAD
        assert run(host_pin_gib=4.0) == COMPONENT_OFFLOAD

    def test_apply_commit_and_rollback_round_trips_for_snapshot_offload(
        self, monkeypatch
    ):
        _patch_discrete_cuda(monkeypatch, is_cuda=True, shared=False)

        # 1. LAYERWISE_OFFLOAD -> SNAPSHOT_OFFLOAD -> rollback restores managers & pins.
        dit = _FakeLazyLayerwiseDit(num_layers=4)
        budget = HostPinBudget(available_bytes=64 * 1024, reserve_bytes=0)
        args = _StubResidencyArgs(host_pin_budget=budget)
        dit.configure_layerwise_offload(args)
        (manager,) = dit.layerwise_offload_managers
        manager.set_resident_layers(2)
        manager.set_pinned_layers((0, 1))
        args.auto_modes["transformer"] = LAYERWISE_OFFLOAD
        cands = collect_residency_targets(
            modules={"transformer": dit},
            residency_mode_of=lambda _name: LAYERWISE_OFFLOAD,
            explicit_residency_mode_of=lambda _name: None,
            custom_strategy_names=(),
            num_inference_steps=10,
        )
        snap_target = next(c for c in cands if c.target_mode() == SNAPSHOT_OFFLOAD)
        applied = _apply(
            args,
            {"transformer": dit},
            snap_target,
            rank=0,
            host_pin_target_bytes_by_rank={0: 32 * 1024},
        )
        assert dit.layerwise_offload_managers == []
        assert args.auto_modes["transformer"] == SNAPSHOT_OFFLOAD
        assert weight_snapshot(dit) is None
        assert budget.available_bytes == 32 * 1024
        _rollback(args, {"transformer": dit}, applied)
        assert len(dit.layerwise_offload_managers) == 1
        assert dit.layerwise_offload_managers[0].resident_layers == 2
        assert dit.layerwise_offload_managers[0].pinned_layer_indices() == (0, 1)
        assert args.auto_modes["transformer"] == LAYERWISE_OFFLOAD
        assert budget.available_bytes == 64 * 1024

        # 2. SNAPSHOT_OFFLOAD -> RESIDENT keeps rollback snapshot until commit/rollback.
        linear = nn.Linear(4, 4, bias=False)
        expected_weight = linear.weight.detach().clone()
        args = _StubResidencyArgs(
            host_pin_budget=HostPinBudget(available_bytes=64 * 1024, reserve_bytes=0)
        )
        args.auto_modes["vae"] = SNAPSHOT_OFFLOAD
        snap_cands = collect_residency_targets(
            modules={"vae": linear},
            residency_mode_of=lambda _name: SNAPSHOT_OFFLOAD,
            explicit_residency_mode_of=lambda _name: None,
            custom_strategy_names=(),
            num_inference_steps=10,
        )
        res_target = next(c for c in snap_cands if c.target_mode() == RESIDENT)
        applied = _apply(args, {"vae": linear}, res_target)
        assert args.auto_modes["vae"] == RESIDENT
        assert weight_snapshot(linear) is not None
        _rollback(args, {"vae": linear}, applied)
        assert args.auto_modes["vae"] == SNAPSHOT_OFFLOAD
        assert weight_snapshot(linear) is None
        torch.testing.assert_close(linear.weight, expected_weight)

        applied = _apply(args, {"vae": linear}, res_target)
        commit_residency_changes(
            applied=applied, modules={"vae": linear}, server_args=args
        )
        assert args.auto_modes["vae"] == RESIDENT
        assert weight_snapshot(linear) is None

        # 3. SNAPSHOT_OFFLOAD -> LAYERWISE_OFFLOAD (virtual) -> rollback restores mode.
        lazy = _FakeLazyLayerwiseDit(num_layers=4)
        args = _StubResidencyArgs()
        args.auto_modes["transformer"] = SNAPSHOT_OFFLOAD
        lazy_cands = collect_residency_targets(
            modules={"transformer": lazy},
            residency_mode_of=lambda _name: SNAPSHOT_OFFLOAD,
            explicit_residency_mode_of=lambda _name: None,
            custom_strategy_names=(),
            num_inference_steps=10,
            layerwise_tuning_of=_tuning(0.0),
        )
        lw_target = _targets_of(lazy_cands, LAYERWISE_OFFLOAD, (1,))[0]
        applied = _apply(args, {"transformer": lazy}, lw_target)
        assert len(lazy.layerwise_offload_managers) == 1
        assert args.auto_modes["transformer"] == LAYERWISE_OFFLOAD
        _rollback(args, {"transformer": lazy}, applied)
        assert lazy.layerwise_offload_managers == []
        assert args.auto_modes["transformer"] == SNAPSHOT_OFFLOAD

        # 4. FSDP-managed module is rejected when applying SNAPSHOT_OFFLOAD.
        fsdp_mod = nn.Linear(4, 4, bias=False)
        args = _StubResidencyArgs()
        monkeypatch.setattr(
            "sglang.multimodal_gen.runtime.managers.memory_managers."
            "residency.apply.is_fsdp_managed_module",
            lambda mod: mod is fsdp_mod,
        )
        with pytest.raises(RuntimeError, match="FSDP"):
            _apply(
                args,
                {"vae": fsdp_mod},
                ResidencyTarget(
                    component_name="vae",
                    residency_mode=COMPONENT_OFFLOAD,
                    target_residency_mode=SNAPSHOT_OFFLOAD,
                    target_resident_weight_bytes=0,
                    h2d_bytes_per_request=64,
                ),
            )
        assert args.auto_modes == {}


def _sized_lw(
    num_layers: int,
    layer_gib: float,
    unmanaged_gib: float,
    *,
    layer_name: str = "blocks",
    configured: bool = False,
    prefetch_size: int = 1,
) -> _SizedLayerwiseModule:
    return _SizedLayerwiseModule(
        layer_name,
        num_layers,
        int(layer_gib * GIB_BYTES),
        int(unmanaged_gib * GIB_BYTES),
        configured=configured,
        prefetch_size=prefetch_size,
    )


def _final_modes(init_modes: dict[str, str], plan: AutoResidencyPlan) -> dict[str, str]:
    final = dict(init_modes)
    for change in plan.changes:
        final[change.component_name] = change.target_mode()
    return final


class TestDualExpertSnapshotOffloadPlacement:
    @pytest.mark.parametrize(
        (
            "vram_gib",
            "host_pin_gib",
            "bw_gbs",
            "modules_fn",
            "init_modes",
            "steps",
            "layer_uses",
            "phase_peaks_gib",
            "phase_active",
            "stage_ms",
            "expected",
        ),
        [
            # 8x RTX 4090 Wan2.2-A14B TP4xCFG2 -> dual experts + TE snapshot-offload.
            (
                23.2,
                24.0,
                24.0,
                lambda: {
                    "transformer": _sized_lw(40, 0.168, 0.28),
                    "transformer_2": _sized_lw(40, 0.168, 0.28),
                    "text_encoder": _sized_lw(24, 0.11, 0.21, configured=True),
                    "vae": _SizedModule(int(0.5 * GIB_BYTES)),
                },
                {
                    "transformer": COMPONENT_OFFLOAD,
                    "transformer_2": COMPONENT_OFFLOAD,
                    "text_encoder": LAYERWISE_OFFLOAD,
                    "vae": RESIDENT,
                },
                40,
                {
                    "transformer": {"blocks": (20,) * 40},
                    "transformer_2": {"blocks": (20,) * 40},
                    "text_encoder": {"blocks": (1,) * 24},
                },
                {"encode": 5.83, "denoise_1": 19.31, "denoise_2": 19.31, "decode": 8.0},
                {
                    "encode": ("text_encoder", "vae"),
                    "denoise_1": ("transformer", "vae"),
                    "denoise_2": ("transformer_2", "vae"),
                    "decode": ("vae",),
                },
                {"encode": 350.0, "denoise": 35000.0, "decode": 2500.0},
                {
                    "transformer": SNAPSHOT_OFFLOAD,
                    "transformer_2": SNAPSHOT_OFFLOAD,
                    "text_encoder": SNAPSHOT_OFFLOAD,
                    "vae": RESIDENT,
                },
            ),
            # 1x H100 80G Wan2.2-A14B -> dual experts snapshot-offload, TE + VAE resident.
            (
                79.0,
                128.0,
                24.0,
                lambda: {
                    "transformer": _sized_lw(40, 0.675, 1.0, configured=True),
                    "transformer_2": _sized_lw(40, 0.675, 1.0, configured=True),
                    "text_encoder": _sized_lw(24, 0.42, 0.52, configured=True),
                    "vae": _SizedModule(int(0.5 * GIB_BYTES)),
                },
                {
                    "transformer": LAYERWISE_OFFLOAD,
                    "transformer_2": LAYERWISE_OFFLOAD,
                    "text_encoder": LAYERWISE_OFFLOAD,
                    "vae": RESIDENT,
                },
                40,
                {
                    "transformer": {"blocks": (20,) * 40},
                    "transformer_2": {"blocks": (20,) * 40},
                    "text_encoder": {"blocks": (1,) * 24},
                },
                {"encode": 5.5, "denoise_1": 24.0, "denoise_2": 24.0, "decode": 10.0},
                {
                    "encode": ("text_encoder", "vae"),
                    "denoise_1": ("transformer", "vae"),
                    "denoise_2": ("transformer_2", "vae"),
                    "decode": ("vae",),
                },
                {"encode": 500.0, "denoise": 35000.0, "decode": 1500.0},
                {
                    "transformer": SNAPSHOT_OFFLOAD,
                    "transformer_2": SNAPSHOT_OFFLOAD,
                    "text_encoder": RESIDENT,
                    "vae": RESIDENT,
                },
            ),
            # 1x RTX 5090 32G Vidu-S3 editing-mini -> dual experts snapshot-offload.
            (
                31.5,
                64.0,
                50.0,
                lambda: {
                    "transformer": _sized_lw(32, 0.36, 0.48),
                    "transformer_2": _sized_lw(32, 0.36, 0.48),
                    "text_encoder": _SizedModule(int(8.0 * GIB_BYTES)),
                    "vae": _SizedModule(int(1.0 * GIB_BYTES)),
                },
                {
                    "transformer": COMPONENT_OFFLOAD,
                    "transformer_2": COMPONENT_OFFLOAD,
                    "text_encoder": RESIDENT,
                    "vae": RESIDENT,
                },
                20,
                {
                    "transformer": {"blocks": (20,) * 32},
                    "transformer_2": {"blocks": (20,) * 32},
                },
                {"encode": 11.0, "denoise_1": 24.5, "denoise_2": 24.5, "decode": 13.0},
                {
                    "encode": ("text_encoder", "vae"),
                    "denoise_1": ("transformer", "text_encoder", "vae"),
                    "denoise_2": ("transformer_2", "text_encoder", "vae"),
                    "decode": ("text_encoder", "vae"),
                },
                {"encode": 300.0, "denoise": 12000.0, "decode": 600.0},
                {
                    "transformer": SNAPSHOT_OFFLOAD,
                    "transformer_2": SNAPSHOT_OFFLOAD,
                    "text_encoder": RESIDENT,
                    "vae": RESIDENT,
                },
            ),
        ],
        ids=["wan22_8x4090_tp4_cfg2", "wan22_1xh100", "vidu_s3_1x5090"],
    )
    def test_dual_expert_tight_vram_selects_snapshot_offload(
        self,
        monkeypatch,
        vram_gib,
        host_pin_gib,
        bw_gbs,
        modules_fn,
        init_modes,
        steps,
        layer_uses,
        phase_peaks_gib,
        phase_active,
        stage_ms,
        expected,
    ):
        bw = H2DBandwidth(
            pinned_bytes_per_second=bw_gbs * GIB_BYTES,
            pageable_bytes_per_second=bw_gbs / 3.0 * GIB_BYTES,
        )
        plan, _, _ = _plan_sized_scenario(
            monkeypatch,
            vram_gib=vram_gib,
            host_pin_gib=host_pin_gib,
            bandwidth=bw,
            modules=modules_fn(),
            init_modes=init_modes,
            steps=steps,
            layer_uses=layer_uses,
            phase_peaks_gib=phase_peaks_gib,
            phase_active=phase_active,
            stage_ms=stage_ms,
            component_stages={
                "text_encoder": ("encode",),
                "transformer": ("denoise",),
                "transformer_2": ("denoise",),
                "vae": ("decode",),
            },
        )
        assert _final_modes(init_modes, plan) == expected


class TestLayerwiseComputeOverlapScoring:
    def test_z_image_turbo_16g_pinned_overlap_beats_blocking_component_offload(
        self, monkeypatch
    ):
        bw = H2DBandwidth(
            pinned_bytes_per_second=50 * GIB_BYTES,
            pageable_bytes_per_second=50 / 3 * GIB_BYTES,
        )
        init_modes = {
            "transformer": COMPONENT_OFFLOAD,
            "text_encoder": COMPONENT_OFFLOAD,
            "vae": RESIDENT,
        }

        def plan_z_image(
            *, vram_gib: float
        ) -> tuple[AutoResidencyPlan, list[ResidencyTarget], dict[str, int]]:
            return _plan_sized_scenario(
                monkeypatch,
                vram_gib=vram_gib,
                host_pin_gib=64.0,
                bandwidth=bw,
                modules={
                    "transformer": _sized_lw(30, 0.40, 0.30, layer_name="layers"),
                    "text_encoder": _SizedModule(int(8.0 * GIB_BYTES)),
                    "vae": _SizedModule(int(0.16 * GIB_BYTES)),
                },
                init_modes=init_modes,
                steps=8,
                layer_uses={"transformer": {"layers": (8,) * 30}},
                phase_peaks_gib={"encode": 9.0, "denoise": 14.0, "decode": 1.66},
                phase_active={
                    "encode": ("text_encoder", "vae"),
                    "denoise": ("transformer", "vae"),
                    "decode": ("vae",),
                },
                stage_ms={"encode": 700.0, "denoise": 1900.0, "decode": 300.0},
                component_stages={
                    "text_encoder": ("encode",),
                    "transformer": ("denoise",),
                    "vae": ("decode",),
                },
            )

        # On discrete CUDA with both layerwise and snapshot enabled at 16 GiB:
        # single-component ordering is unpinned layerwise < blocking component <
        # pinned overlapping layerwise < snapshot < resident, and jointly
        # layerwise DiT frees enough denoise VRAM to keep the 8 GiB text encoder
        # resident, beating dual-snapshot offload.
        plan_16g, cands_16g, savings_16g = plan_z_image(vram_gib=16.0)
        dit_cands = [c for c in cands_16g if c.component_name == "transformer"]
        comp_opt = next(c for c in dit_cands if c.target_mode() == COMPONENT_OFFLOAD)
        snap_opt = next(c for c in dit_cands if c.target_mode() == SNAPSHOT_OFFLOAD)
        res_opt = next(c for c in dit_cands if c.target_mode() == RESIDENT)
        lw_pinned = next(
            c
            for c in dit_cands
            if c.target_mode() == LAYERWISE_OFFLOAD
            and c.target_layerwise_resident_layers == (0,)
            and c.target_layerwise_pinned_layers == (tuple(range(30)),)
        )
        lw_unpinned = next(
            c
            for c in dit_cands
            if c.target_mode() == LAYERWISE_OFFLOAD
            and c.target_layerwise_resident_layers == (0,)
            and c.target_pinned_host_bytes == 0
        )
        assert (
            savings_16g[lw_unpinned.option_key()]
            < savings_16g[comp_opt.option_key()]
            < savings_16g[lw_pinned.option_key()]
            < savings_16g[snap_opt.option_key()]
            < savings_16g[res_opt.option_key()]
        )
        assert _final_modes(init_modes, plan_16g) == {
            "transformer": LAYERWISE_OFFLOAD,
            "text_encoder": RESIDENT,
            "vae": RESIDENT,
        }

        # Without stage timing, overlap credit degrades cleanly to raw transfer bytes.
        savings_no_stage = estimate_candidate_latency_savings_ns(
            candidates=cands_16g,
            request_duration_ns=0,
            stage_duration_ns={},
            component_stages={},
            h2d_bandwidth=bw,
        )
        assert (
            savings_no_stage[lw_pinned.option_key()]
            <= savings_no_stage[comp_opt.option_key()]
        )

        # prefetch_size == 0 disables async overlap credit.
        dit_no_prefetch = _sized_lw(
            30, 0.40, 0.30, layer_name="layers", configured=True, prefetch_size=0
        )
        _, no_prefetch_cands, _ = _plan_sized_scenario(
            monkeypatch,
            vram_gib=16.0,
            host_pin_gib=64.0,
            bandwidth=bw,
            modules={
                "transformer": dit_no_prefetch,
                "vae": _SizedModule(int(0.16 * GIB_BYTES)),
            },
            init_modes={"transformer": LAYERWISE_OFFLOAD, "vae": RESIDENT},
            steps=8,
            layer_uses={"transformer": {"layers": (8,) * 30}},
            phase_peaks_gib={"denoise": 3.5, "decode": 1.66},
            phase_active={"denoise": ("transformer", "vae"), "decode": ("vae",)},
            stage_ms={"denoise": 1900.0, "decode": 300.0},
            component_stages={"transformer": ("denoise",), "vae": ("decode",)},
        )
        assert all(
            c.overlappable_streamed_bytes == 0
            for c in no_prefetch_cands
            if c.component_name == "transformer"
        )

        # Under roomy VRAM (32 GiB), RESIDENT still strictly beats LAYERWISE_OFFLOAD.
        plan_32g, _, _ = plan_z_image(vram_gib=32.0)
        assert _final_modes(init_modes, plan_32g) == {
            "transformer": RESIDENT,
            "text_encoder": RESIDENT,
            "vae": RESIDENT,
        }


class _HostResidentTableEncoder(LayerwiseOffloadableModuleMixin, nn.Module):
    host_resident_table_names = ["shared"]
    layer_names = ["blocks"]

    def __init__(self, *, num_layers: int, block_dim: int, vocab_rows: int, dim: int):
        nn.Module.__init__(self)
        self.shared = nn.Embedding(vocab_rows, dim)
        self.blocks = nn.ModuleList(
            nn.Linear(block_dim, block_dim, bias=False) for _ in range(num_layers)
        )
        layer_bytes = (
            self.blocks[0].weight.numel() * self.blocks[0].weight.element_size()
        )
        self.layerwise_offload_managers = [
            _SizedLayerwiseManager(
                self,
                num_layers,
                layer_bytes,
                layers_attr_str="blocks",
                prefetch_size=1,
            )
        ]


class TestSnapshotOffloadAccountingRegressions:
    def test_layerwise_to_snapshot_charges_host_resident_vocab_table_in_gpu_deltas(
        self, monkeypatch
    ):
        _patch_discrete_cuda(monkeypatch, is_cuda=True, shared=False)
        monkeypatch.setattr(
            layerwise_manager_module, "HOST_RESIDENT_TABLE_MIN_BYTES", 1024
        )
        # 4 managed blocks * 1 MiB = 4 MiB (prefetch=1 leading peak = 2 MiB),
        # plus a 4 MiB CPU-resident `shared` embedding table -> moving off
        # layerwise adds (4 - 2) + 4 = 6 MiB on GPU during encode, not 2 MiB.
        encoder = _HostResidentTableEncoder(
            num_layers=4, block_dim=512, vocab_rows=1024, dim=1024
        )
        layer_bytes = 512 * 512 * 4
        table_bytes = (
            encoder.shared.weight.numel() * encoder.shared.weight.element_size()
        )
        assert table_bytes == 4 * 1024**2
        managed_bytes = 4 * layer_bytes
        current_peak = encoder.layerwise_offload_managers[
            0
        ].peak_managed_device_weight_bytes()
        assert current_peak == 2 * layer_bytes

        # Runtime weight bytes during layerwise use must exclude the CPU table.
        assert (
            component_runtime_weight_bytes({"text_encoder": encoder})["text_encoder"]
            == current_peak
        )

        candidates = collect_residency_targets(
            modules={"text_encoder": encoder},
            residency_mode_of=lambda _name: LAYERWISE_OFFLOAD,
            explicit_residency_mode_of=lambda _name: None,
            custom_strategy_names=(),
            num_inference_steps=10,
            used_components=("text_encoder",),
            layerwise_layer_uses={"text_encoder": {"blocks": (1,) * 4}},
        )
        expected_active_delta = managed_bytes - current_peak + table_bytes
        for mode in (SNAPSHOT_OFFLOAD, COMPONENT_OFFLOAD, RESIDENT):
            opt = next(c for c in candidates if c.target_mode() == mode)
            assert opt.active_device_delta_bytes == expected_active_delta
            if mode == RESIDENT:
                assert opt.present_device_delta_bytes == managed_bytes + table_bytes
                assert opt.inactive_device_delta_bytes == managed_bytes + table_bytes
            else:
                assert opt.present_device_delta_bytes == expected_active_delta

        # A GPU budget whose free headroom above the encode peak fits only the
        # managed blocks delta (2 MiB) but not blocks + host-only table (6 MiB)
        # must reject snapshot offload instead of OOM'ing on the next encode.
        encode_peak = 10 * 1024**2
        tight_budget = (
            encode_peak + 4 * 1024**2
        )  # 10% reserve = 1.4 MiB -> 2.6 MiB headroom
        roomy_budget = (
            encode_peak + 9 * 1024**2
        )  # 10% reserve = 1.9 MiB -> 7.1 MiB headroom

        def plan_with_budget(budget_bytes: int) -> AutoResidencyPlan:
            savings = estimate_candidate_latency_savings_ns(
                candidates=candidates,
                request_duration_ns=1_000_000_000,
                stage_duration_ns={"encode": 500_000_000},
                component_stages={"text_encoder": ("encode",)},
            )
            report = RankResidencyReport(
                rank=0,
                node_rank=0,
                budget_bytes=budget_bytes,
                estimated_peak_bytes=encode_peak,
                target_workload_measured=True,
                pinned_host_bytes=managed_bytes,
                host_pin_capacity_bytes=32 * 1024**2,
                host_transition_headroom_bytes=64 * 1024**2,
                estimated_peak_bytes_by_phase={
                    "encode": encode_peak,
                    "denoise": budget_bytes - int(budget_bytes * 0.15),
                },
                active_components_by_phase={
                    "encode": ("text_encoder",),
                    "denoise": (),
                },
                used_components_by_phase={
                    "encode": ("text_encoder",),
                    "denoise": (),
                },
                estimated_request_duration_ns=1_000_000_000,
                candidates=candidates,
                candidate_latency_savings_ns=savings,
            )
            return plan_auto_residency(reports=[report])

        tight_plan = plan_with_budget(tight_budget)
        assert _final_modes({"text_encoder": LAYERWISE_OFFLOAD}, tight_plan) == {
            "text_encoder": LAYERWISE_OFFLOAD
        }
        roomy_plan = plan_with_budget(roomy_budget)
        assert _final_modes({"text_encoder": LAYERWISE_OFFLOAD}, roomy_plan) == {
            "text_encoder": SNAPSHOT_OFFLOAD
        }

    def test_unchanged_pinned_component_offload_retains_pins_against_competitor(
        self, monkeypatch
    ):
        _patch_discrete_cuda(monkeypatch, is_cuda=True, shared=False)
        comp_a = _SizedModule(4 * GIB_BYTES)
        comp_b = _SizedModule(4 * GIB_BYTES)
        pinned_by_mod = {id(comp_a): 4 * GIB_BYTES, id(comp_b): 0}
        monkeypatch.setattr(
            targets_module,
            "pinned_cpu_weight_bytes",
            lambda m: pinned_by_mod.get(id(m), 0),
        )
        bw = H2DBandwidth(
            pinned_bytes_per_second=24 * GIB_BYTES,
            pageable_bytes_per_second=8 * GIB_BYTES,
        )

        # Component A stays in already-pinned COMPONENT_OFFLOAD (unused in this
        # workload) while Component B competes for the 6 GiB host pin budget
        # (only 2 GiB free after A's 4 GiB live pins). B must not spend A's
        # unreleased pins.
        plan, candidates, _ = _plan_sized_scenario(
            monkeypatch,
            vram_gib=10.0,
            host_pin_gib=6.0,
            bandwidth=bw,
            modules={"text_encoder": comp_a, "vae": comp_b},
            init_modes={
                "text_encoder": COMPONENT_OFFLOAD,
                "vae": COMPONENT_OFFLOAD,
            },
            steps=1,
            layer_uses={},
            phase_peaks_gib={"encode": 8.0, "decode": 8.0},
            phase_active={"encode": ("text_encoder",), "decode": ("vae",)},
            stage_ms={"encode": 100.0, "decode": 500.0},
            component_stages={"text_encoder": ("encode",), "vae": ("decode",)},
            used_components=["vae"],
        )
        a_current = next(
            c
            for c in candidates
            if c.component_name == "text_encoder"
            and c.target_mode() == COMPONENT_OFFLOAD
        )
        assert a_current.current_placement
        assert a_current.pinned_host_delta_bytes == 0
        assert a_current.host_unpin_scratch_bytes == 0
        assert a_current.target_pinned_host_bytes == 4 * GIB_BYTES
        assert _final_modes(
            {"text_encoder": COMPONENT_OFFLOAD, "vae": COMPONENT_OFFLOAD}, plan
        ) == {"text_encoder": COMPONENT_OFFLOAD, "vae": COMPONENT_OFFLOAD}

        # Conversely, when A starts in SNAPSHOT_OFFLOAD, demoting A to
        # COMPONENT_OFFLOAD is an applied transition that actually releases its
        # 4 GiB pins so B can move into SNAPSHOT_OFFLOAD.
        handoff_plan, _, _ = _plan_sized_scenario(
            monkeypatch,
            vram_gib=10.0,
            host_pin_gib=6.0,
            bandwidth=bw,
            modules={"text_encoder": comp_a, "vae": comp_b},
            init_modes={
                "text_encoder": SNAPSHOT_OFFLOAD,
                "vae": COMPONENT_OFFLOAD,
            },
            steps=1,
            layer_uses={},
            phase_peaks_gib={"encode": 8.0, "decode": 8.0},
            phase_active={"encode": ("text_encoder",), "decode": ("vae",)},
            stage_ms={"encode": 100.0, "decode": 500.0},
            component_stages={"text_encoder": ("encode",), "vae": ("decode",)},
            used_components=["vae"],
        )
        assert _final_modes(
            {"text_encoder": SNAPSHOT_OFFLOAD, "vae": COMPONENT_OFFLOAD}, handoff_plan
        ) == {"text_encoder": COMPONENT_OFFLOAD, "vae": SNAPSHOT_OFFLOAD}

    def test_observed_component_offload_pricing_reflects_pinned_and_mmap_storage(
        self, monkeypatch
    ):
        _patch_discrete_cuda(monkeypatch, is_cuda=True, shared=False)
        mod = nn.Linear(16, 16, bias=False)
        weight_bytes = mod.weight.numel() * mod.weight.element_size()

        def mode_h2d_deltas(
            *,
            current_mode: str = COMPONENT_OFFLOAD,
            pinned_bytes: int = 0,
            mmap_snapshot: bool = False,
            use_dtypes: set[torch.dtype | None] | None = None,
        ) -> dict[str, int]:
            monkeypatch.setattr(
                targets_module,
                "pinned_cpu_weight_bytes",
                lambda _m: pinned_bytes,
            )
            monkeypatch.setattr(
                strategies_module,
                "host_copies_would_not_fit",
                lambda _b: mmap_snapshot,
            )
            if mmap_snapshot:
                monkeypatch.setattr(
                    strategies_module,
                    "MappedRegions",
                    lambda: SimpleNamespace(holds=lambda _p: True),
                )
            cands = collect_residency_targets(
                modules={"vae": mod},
                residency_mode_of=lambda _name: current_mode,
                explicit_residency_mode_of=lambda _name: None,
                custom_strategy_names=(),
                num_inference_steps=1,
                component_use_dtypes=(
                    {"vae": use_dtypes} if use_dtypes is not None else None
                ),
            )
            by_mode = {c.target_mode(): c for c in cands}
            return {
                mode: by_mode[mode].h2d_bytes_per_request
                - by_mode[COMPONENT_OFFLOAD].h2d_bytes_per_request
                for mode in (COMPONENT_OFFLOAD, SNAPSHOT_OFFLOAD, RESIDENT)
            }

        # 1. Cold/pageable component-offload: 3x H2D + 1x D2H = 4x.
        cold = mode_h2d_deltas(pinned_bytes=0)
        assert cold[RESIDENT] == 4 * weight_bytes
        assert cold[SNAPSHOT_OFFLOAD] == 3 * weight_bytes

        # 2. Already-pinned component-offload (after discrete CUDA D2H):
        # 1x pinned H2D + 1x D2H = 2x (snapshot saves only the 1x D2H).
        pinned = mode_h2d_deltas(pinned_bytes=weight_bytes)
        assert pinned[RESIDENT] == 2 * weight_bytes
        assert pinned[SNAPSHOT_OFFLOAD] == weight_bytes

        # 3. Partial pin split (50% pinned, 50% pageable): 0.5 + 1.5 + 1.0 = 3x.
        partial = mode_h2d_deltas(pinned_bytes=weight_bytes // 2)
        assert partial[RESIDENT] == 3 * weight_bytes
        assert partial[SNAPSHOT_OFFLOAD] == 2 * weight_bytes

        # 4. Mapped-snapshot path under host pressure avoids D2H writeback (3x
        # H2D) when use dtype matches the mapped parameter dtype, but falls back
        # to full 4x H2D+D2H when a single requested use dtype differs.
        mapped = mode_h2d_deltas(
            pinned_bytes=0, mmap_snapshot=True, use_dtypes={torch.float32}
        )
        assert mapped[RESIDENT] == 3 * weight_bytes
        assert mapped[SNAPSHOT_OFFLOAD] == 2 * weight_bytes
        mapped_dtype_mismatch = mode_h2d_deltas(
            pinned_bytes=0, mmap_snapshot=True, use_dtypes={torch.bfloat16}
        )
        assert mapped_dtype_mismatch[RESIDENT] == 4 * weight_bytes
        assert mapped_dtype_mismatch[SNAPSHOT_OFFLOAD] == 3 * weight_bytes

        # 5. Non-observed COMPONENT_OFFLOAD option (from RESIDENT) keeps cold 4x cost.
        from_resident = mode_h2d_deltas(current_mode=RESIDENT, pinned_bytes=0)
        assert from_resident[RESIDENT] == 4 * weight_bytes

        # Verify a slower layerwise option costing 3x cannot beat an already-pinned
        # 2x component-offload baseline when pricing is applied.
        dit = _FakeLazyLayerwiseDit(num_layers=4)
        dit_bytes = sum(p.numel() * p.element_size() for p in dit.parameters())
        monkeypatch.setattr(
            targets_module, "pinned_cpu_weight_bytes", lambda _m: dit_bytes
        )
        monkeypatch.setattr(
            strategies_module, "host_copies_would_not_fit", lambda _b: False
        )
        dit_cands = collect_residency_targets(
            modules={"transformer": dit},
            residency_mode_of=lambda _name: COMPONENT_OFFLOAD,
            explicit_residency_mode_of=lambda _name: None,
            custom_strategy_names=(),
            num_inference_steps=3,
            layerwise_tuning_of=_tuning(1.0),
        )
        comp_opt = next(c for c in dit_cands if c.target_mode() == COMPONENT_OFFLOAD)
        lw_all_pinned = next(
            c
            for c in dit_cands
            if c.target_mode() == LAYERWISE_OFFLOAD
            and c.target_layerwise_resident_layers == (0,)
            and c.target_layerwise_pinned_layers == (tuple(range(4)),)
        )
        # 3-step pinned layerwise costs 3x (without overlap) vs 2x pinned component.
        assert (
            lw_all_pinned.unclamped_h2d_bytes_per_request
            < comp_opt.h2d_bytes_per_request
        )

    def test_resident_snapshot_rollback_skips_pageable_copy_and_frees_pins_first(
        self, monkeypatch
    ):
        _patch_discrete_cuda(monkeypatch, is_cuda=True, shared=False)

        # 1. Rolling back RESIDENT -> SNAPSHOT_OFFLOAD must NOT call
        # release_pinned_cpu_weights (no extra full pageable host copy), while
        # rolling back COMPONENT_OFFLOAD -> SNAPSHOT_OFFLOAD still unpins.
        resident_mod = nn.Linear(8, 8, bias=False)
        comp_mod = nn.Linear(8, 8, bias=False)
        expected_res = resident_mod.weight.detach().clone()
        expected_comp = comp_mod.weight.detach().clone()
        args = _StubResidencyArgs(
            host_pin_budget=HostPinBudget(available_bytes=64 * 1024, reserve_bytes=0)
        )
        args.auto_modes["transformer"] = RESIDENT
        args.auto_modes["vae"] = COMPONENT_OFFLOAD

        res_cands = collect_residency_targets(
            modules={"transformer": resident_mod},
            residency_mode_of=lambda _name: RESIDENT,
            explicit_residency_mode_of=lambda _name: None,
            custom_strategy_names=(),
            num_inference_steps=1,
        )
        comp_cands = collect_residency_targets(
            modules={"vae": comp_mod},
            residency_mode_of=lambda _name: COMPONENT_OFFLOAD,
            explicit_residency_mode_of=lambda _name: None,
            custom_strategy_names=(),
            num_inference_steps=1,
        )
        res_snap = next(c for c in res_cands if c.target_mode() == SNAPSHOT_OFFLOAD)
        comp_snap = next(c for c in comp_cands if c.target_mode() == SNAPSHOT_OFFLOAD)
        modules = {"transformer": resident_mod, "vae": comp_mod}
        applied = _apply(args, modules, res_snap, comp_snap)
        assert args.auto_modes["transformer"] == SNAPSHOT_OFFLOAD
        assert args.auto_modes["vae"] == SNAPSHOT_OFFLOAD

        unpinned_modules: list[nn.Module] = []
        orig_release_pins = apply_module.release_pinned_cpu_weights

        def tracked_release_pins(mod: nn.Module) -> bool:
            unpinned_modules.append(mod)
            return orig_release_pins(mod)

        monkeypatch.setattr(
            apply_module, "release_pinned_cpu_weights", tracked_release_pins
        )
        _rollback(args, modules, applied)

        assert resident_mod not in unpinned_modules
        assert comp_mod in unpinned_modules
        assert args.auto_modes["transformer"] == RESIDENT
        assert args.auto_modes["vae"] == COMPONENT_OFFLOAD
        assert weight_snapshot(resident_mod) is None
        torch.testing.assert_close(resident_mod.weight.cpu(), expected_res)
        torch.testing.assert_close(comp_mod.weight.cpu(), expected_comp)

        # 2. Joint rollback handoff: B (SNAPSHOT_OFFLOAD -> RESIDENT, device
        # growth > 0) must release device memory first, then A (RESIDENT ->
        # SNAPSHOT_OFFLOAD) restores directly to device and flushes pinned
        # memory BEFORE B re-acquires host pins.
        mod_a = nn.Linear(8, 8, bias=False)
        mod_b = nn.Linear(8, 8, bias=False)
        args = _StubResidencyArgs(
            host_pin_budget=HostPinBudget(available_bytes=64 * 1024, reserve_bytes=0)
        )
        args.auto_modes["transformer"] = SNAPSHOT_OFFLOAD
        args.auto_modes["text_encoder"] = RESIDENT
        events: list[str] = []
        orig_to = nn.Module.to

        def tracked_to(self, *to_args, **to_kwargs):
            if self is mod_a:
                events.append("a:to_device")
            elif self is mod_b:
                events.append("b:to_cpu")
            return orig_to(self, *to_args, **to_kwargs)

        monkeypatch.setattr(nn.Module, "to", tracked_to)
        monkeypatch.setattr(
            apply_module,
            "release_unused_pinned_memory",
            lambda: events.append("flush_pins"),
        )
        monkeypatch.setattr(
            apply_module,
            "_repin_snapshot_if_needed",
            lambda adj, *, module, server_args: events.append(
                f"repin:{adj.component_name}"
            ),
        )
        unpinned_modules.clear()
        joint_applied = [
            AppliedResidencyChange(
                component_name="transformer",
                residency_mode=RESIDENT,
                module_ref=mod_a,
                previous_auto_residency_mode=RESIDENT,
                applied_device_delta_bytes=0,
                target_residency_mode=SNAPSHOT_OFFLOAD,
            ),
            AppliedResidencyChange(
                component_name="text_encoder",
                residency_mode=SNAPSHOT_OFFLOAD,
                module_ref=mod_b,
                previous_auto_residency_mode=SNAPSHOT_OFFLOAD,
                applied_device_delta_bytes=1024,
                previous_snapshot_pinned=True,
                target_residency_mode=RESIDENT,
            ),
        ]
        _rollback(args, {"transformer": mod_a, "text_encoder": mod_b}, joint_applied)
        assert mod_a not in unpinned_modules
        assert events == [
            "b:to_cpu",
            "a:to_device",
            "flush_pins",
            "repin:text_encoder",
        ]
        assert args.auto_modes["transformer"] == RESIDENT
        assert args.auto_modes["text_encoder"] == SNAPSHOT_OFFLOAD

    @pytest.mark.skipif(
        not (
            current_platform.is_cuda()
            and torch.cuda.is_available()
            and not current_platform.device_shares_host_memory()
        ),
        reason="requires discrete CUDA",
    )
    def test_real_pinned_snapshot_apply_use_and_rollback_round_trip(self, monkeypatch):
        from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
            ComponentUse,
            ResidencyState,
        )
        from sglang.multimodal_gen.runtime.managers.memory_managers.residency.strategies import (
            SnapshotOffloadStrategy,
        )

        module = nn.Linear(64, 64).to("cuda")
        expected_weight = module.weight.detach().clone().cpu()
        expected_bias = module.bias.detach().clone().cpu()
        param_bytes = sum(p.numel() * p.element_size() for p in module.parameters())
        x = torch.randn(4, 64, device="cuda")
        with torch.no_grad():
            expected_out = module(x).cpu()

        budget = HostPinBudget(available_bytes=64 * 1024, reserve_bytes=0)
        args = _StubResidencyArgs(host_pin_budget=budget)
        args.auto_modes["text_encoder"] = RESIDENT
        assert budget.committed_bytes == 0

        cands = collect_residency_targets(
            modules={"text_encoder": module},
            residency_mode_of=lambda _name: RESIDENT,
            explicit_residency_mode_of=lambda _name: None,
            custom_strategy_names=(),
            num_inference_steps=1,
        )
        snap_target = next(c for c in cands if c.target_mode() == SNAPSHOT_OFFLOAD)
        applied = _apply(args, {"text_encoder": module}, snap_target)

        assert args.auto_modes["text_encoder"] == SNAPSHOT_OFFLOAD
        assert module.weight.device.type == "cpu"
        assert module.weight.is_pinned()
        assert pinned_cpu_weight_bytes(module) == param_bytes
        assert budget.committed_bytes == param_bytes

        # Real SnapshotOffloadStrategy use cycle preserves outputs and pins.
        strategy = SnapshotOffloadStrategy(pin_budget=budget)
        use = ComponentUse("encode", "text_encoder")
        state = ResidencyState()
        strategy.prepare_for_use(module, use, state)
        strategy.wait_for_use(module, use, state)
        assert weight_snapshot(module) is not None
        assert budget.committed_bytes == param_bytes
        with torch.no_grad():
            actual_out = module(x).cpu()
        torch.testing.assert_close(actual_out, expected_out)
        strategy.finish_use(module, use, state)
        assert module.weight.device.type == "cpu"
        assert module.weight.is_pinned()
        assert budget.committed_bytes == param_bytes

        # Roll back directly to GPU without staging a pageable host copy.
        orig_release = apply_module.release_pinned_cpu_weights
        release_calls: list[nn.Module] = []

        def tracked_release(mod: nn.Module) -> bool:
            release_calls.append(mod)
            return orig_release(mod)

        monkeypatch.setattr(apply_module, "release_pinned_cpu_weights", tracked_release)
        _rollback(args, {"text_encoder": module}, applied)

        assert release_calls == []
        assert args.auto_modes["text_encoder"] == RESIDENT
        assert module.weight.device.type == "cuda"
        assert module.bias.device.type == "cuda"
        assert weight_snapshot(module) is None
        assert pinned_cpu_weight_bytes(module) == 0
        assert budget.committed_bytes == 0
        torch.testing.assert_close(module.weight.cpu(), expected_weight)
        torch.testing.assert_close(module.bias.cpu(), expected_bias)

        # COMPONENT_OFFLOAD -> SNAPSHOT_OFFLOAD -> rollback releases pinned CPU
        # storage back to pageable host memory and zeroes HostPinBudget.
        cpu_mod = nn.Linear(64, 64)
        expected_cpu_w = cpu_mod.weight.detach().clone()
        args.auto_modes["vae"] = COMPONENT_OFFLOAD
        comp_cands = collect_residency_targets(
            modules={"vae": cpu_mod},
            residency_mode_of=lambda _name: COMPONENT_OFFLOAD,
            explicit_residency_mode_of=lambda _name: None,
            custom_strategy_names=(),
            num_inference_steps=1,
        )
        comp_snap = next(c for c in comp_cands if c.target_mode() == SNAPSHOT_OFFLOAD)
        comp_applied = _apply(args, {"vae": cpu_mod}, comp_snap)
        assert cpu_mod.weight.is_pinned()
        assert budget.committed_bytes == param_bytes
        _rollback(args, {"vae": cpu_mod}, comp_applied)
        assert args.auto_modes["vae"] == COMPONENT_OFFLOAD
        assert cpu_mod.weight.device.type == "cpu"
        assert not cpu_mod.weight.is_pinned()
        assert pinned_cpu_weight_bytes(cpu_mod) == 0
        assert budget.committed_bytes == 0
        torch.testing.assert_close(cpu_mod.weight, expected_cpu_w)
