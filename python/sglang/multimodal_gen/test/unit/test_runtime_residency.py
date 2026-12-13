import pickle
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.multimodal_gen.runtime.managers import gpu_worker as gpu_worker_module
from sglang.multimodal_gen.runtime.managers.gpu_worker import GPUWorker
from sglang.multimodal_gen.runtime.managers.memory_managers.auto_residency import (
    GIB_BYTES,
    AppliedResidencyChange,
    AutoResidencyPlan,
    DefaultWorkload,
    RankResidencyReport,
    ResidencyTarget,
    WarmupMemoryRecord,
    plan_auto_residency,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.component_residency import (
    COMPONENT_OFFLOAD,
    LAYERWISE_OFFLOAD,
    RESIDENT,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.runtime_residency import (
    MIN_OOM_CORRECTION_BYTES,
    RuntimeResidencyGovernor,
    failed_allocation_bytes,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch

UNITS = 1024 * 1024


def _record(units_side: int, peak_gib: float, *, succeeded: bool = True):
    return WarmupMemoryRecord(
        width=units_side,
        height=units_side,
        num_frames=1,
        baseline_allocated_bytes=int(8 * GIB_BYTES),
        peak_allocated_bytes=int(peak_gib * GIB_BYTES),
        succeeded=succeeded,
    )


def _governor(
    peak_gib: float = 20.0, *, budget_gib: float = 22.0
) -> RuntimeResidencyGovernor:
    governor = RuntimeResidencyGovernor()
    governor.calibrate(
        [_record(1024, peak_gib)],
        constant_weight_bytes=int(8 * GIB_BYTES),
        budget_bytes=int(budget_gib * GIB_BYTES),
        default_units=UNITS,
    )
    return governor


class TestRuntimeResidencyGovernor(unittest.TestCase):
    def test_failed_allocation_size_is_read_from_the_allocator_message(self):
        error = torch.OutOfMemoryError(
            "CUDA out of memory. Tried to allocate 1.50 GiB. GPU 0 has a total "
            "capacity of 23.53 GiB of which 812.00 MiB is free."
        )
        self.assertEqual(failed_allocation_bytes(error), int(1.5 * GIB_BYTES))
        self.assertEqual(failed_allocation_bytes("out of memory"), 0)

    def test_a_measured_peak_close_to_the_budget_still_fits(self):
        governor = _governor(20.0)
        governor.record_request_peak(
            units=UNITS, peak_allocated_bytes=int(20 * GIB_BYTES)
        )

        # the planner reserve is not charged at runtime, only the margin
        self.assertEqual(
            governor.shortfall_bytes(
                units=UNITS,
                budget_bytes=int(20.5 * GIB_BYTES),
                margin_bytes=GIB_BYTES // 4,
            ),
            0,
        )
        self.assertEqual(
            governor.shortfall_bytes(
                units=UNITS, budget_bytes=int(16 * GIB_BYTES), margin_bytes=0
            ),
            int(4 * GIB_BYTES),
        )

    def test_a_larger_shape_without_a_measurement_keeps_the_placement(self):
        governor = _governor(20.0, budget_gib=22.0)
        governor.record_request_peak(
            units=UNITS, peak_allocated_bytes=int(20 * GIB_BYTES)
        )

        # the warmup records extrapolate 4x the shape far past the budget
        self.assertGreater(governor.calibrated_peak_bytes(4 * UNITS), 22 * GIB_BYTES)
        for budget_gib in (22.0, 12.0):
            self.assertEqual(
                governor.shortfall_bytes(
                    units=4 * UNITS,
                    budget_bytes=int(budget_gib * GIB_BYTES),
                    margin_bytes=GIB_BYTES // 4,
                ),
                0,
            )

    def test_a_co_tenant_taking_vram_keeps_a_placement_that_measurably_fits(self):
        governor = _governor(20.0, budget_gib=22.0)
        governor.record_request_peak(
            units=UNITS, peak_allocated_bytes=int(12 * GIB_BYTES)
        )
        margin = GIB_BYTES // 4

        # 18% of the calibrated budget is gone, and the measured peak still fits
        self.assertEqual(
            governor.shortfall_bytes(
                units=UNITS, budget_bytes=int(18 * GIB_BYTES), margin_bytes=margin
            ),
            0,
        )
        # an unmeasured shape stays too, whatever the estimate says
        self.assertEqual(
            governor.shortfall_bytes(
                units=2 * UNITS, budget_bytes=int(18 * GIB_BYTES), margin_bytes=margin
            ),
            0,
        )
        self.assertEqual(
            governor.shortfall_bytes(
                units=UNITS, budget_bytes=int(12 * GIB_BYTES), margin_bytes=margin
            ),
            margin,
        )

    def test_requests_on_the_current_placement_replace_the_estimate(self):
        governor = _governor(20.0)
        governor.record_round(
            AutoResidencyPlan(), [AppliedResidencyChange("transformer", RESIDENT)]
        )

        # changed and not yet measured: no basis to change it again
        self.assertIsNone(governor.expected_peak_bytes(UNITS))
        governor.record_request_peak(
            units=UNITS, peak_allocated_bytes=int(12 * GIB_BYTES)
        )
        self.assertEqual(governor.expected_peak_bytes(UNITS), int(12 * GIB_BYTES))
        # a smaller shape keeps the measured value plus the calibrated difference
        self.assertEqual(governor.expected_peak_bytes(512 * 512), int(12 * GIB_BYTES))

    def test_restore_needs_two_boundaries_with_room_to_spare(self):
        governor = _governor(20.0)
        governor.record_round(
            AutoResidencyPlan(), [AppliedResidencyChange("transformer", RESIDENT)]
        )
        tight = dict(units=UNITS, budget_bytes=int(20.5 * GIB_BYTES), margin_bytes=0)
        roomy = dict(units=UNITS, budget_bytes=int(24 * GIB_BYTES), margin_bytes=0)

        self.assertFalse(governor.should_restore(**tight))
        self.assertFalse(governor.should_restore(**roomy))
        self.assertFalse(governor.should_restore(**tight))
        self.assertFalse(governor.should_restore(**roomy))
        self.assertTrue(governor.should_restore(**roomy))
        governor.pop_round()
        self.assertFalse(governor.demoted)
        self.assertFalse(governor.should_restore(**roomy))

    def test_oom_correction_charges_the_estimate_error(self):
        governor = _governor(20.0)

        correction = governor.record_oom(
            units=UNITS,
            observed_peak_bytes=int(21 * GIB_BYTES),
            failed_bytes=int(1 * GIB_BYTES),
        )
        self.assertEqual(correction, int(2 * GIB_BYTES))
        self.assertEqual(
            _governor(20.0).record_oom(
                units=UNITS, observed_peak_bytes=0, failed_bytes=0
            ),
            MIN_OOM_CORRECTION_BYTES,
        )

    def test_an_oom_withdraws_trust_in_the_calibrated_budget(self):
        governor = _governor(20.0, budget_gib=22.0)
        governor.record_oom(
            units=UNITS,
            observed_peak_bytes=int(21 * GIB_BYTES),
            failed_bytes=int(1 * GIB_BYTES),
        )

        # the OOM is a measurement of this shape on the calibrated placement
        self.assertEqual(
            governor.shortfall_bytes(
                units=UNITS, budget_bytes=int(21.5 * GIB_BYTES), margin_bytes=0
            ),
            int(0.5 * GIB_BYTES),
        )
        # but only a lower bound: restoring needs a completed request too
        self.assertFalse(
            governor.calibrated_placement_fits(
                units=UNITS, budget_bytes=int(30 * GIB_BYTES), margin_bytes=0
            )
        )

    def test_restore_after_an_oom_needs_a_measured_peak_of_the_shape(self):
        governor = _governor(20.0, budget_gib=22.0)
        governor.record_request_peak(
            units=UNITS, peak_allocated_bytes=int(20 * GIB_BYTES)
        )
        governor.record_oom(
            units=UNITS,
            observed_peak_bytes=int(21 * GIB_BYTES),
            failed_bytes=int(1 * GIB_BYTES),
        )

        # room for what the OOM showed, with the restore margin to spare
        self.assertFalse(
            governor.calibrated_placement_fits(
                units=UNITS, budget_bytes=int(22.5 * GIB_BYTES), margin_bytes=0
            )
        )
        self.assertTrue(
            governor.calibrated_placement_fits(
                units=UNITS, budget_bytes=int(24 * GIB_BYTES), margin_bytes=0
            )
        )
        # an unmeasured larger shape is not restored on the estimate
        self.assertFalse(
            governor.calibrated_placement_fits(
                units=4 * UNITS, budget_bytes=int(200 * GIB_BYTES), margin_bytes=0
            )
        )


def _shrunken_budget_report(**flags) -> RankResidencyReport:
    """A resident DiT and a streamed text encoder after the budget shrank."""
    gib = GIB_BYTES
    resident = ResidencyTarget(
        component_name="transformer",
        residency_mode=RESIDENT,
        target_resident_weight_bytes=10 * gib,
        h2d_bytes_per_request=0,
        current_placement=True,
        permanent_residency=True,
        target_residency_mode=RESIDENT,
        target_device_weight_bytes=10 * gib,
    )
    streamed = ResidencyTarget(
        component_name="transformer",
        residency_mode=RESIDENT,
        target_resident_weight_bytes=2 * gib,
        h2d_bytes_per_request=-64 * gib,
        target_layerwise_resident_layers=(4,),
        active_device_delta_bytes=-8 * gib,
        present_device_delta_bytes=-8 * gib,
        inactive_device_delta_bytes=-8 * gib,
        target_residency_mode=LAYERWISE_OFFLOAD,
        target_device_weight_bytes=2 * gib,
    )
    text_encoder = ResidencyTarget(
        component_name="text_encoder",
        residency_mode=LAYERWISE_OFFLOAD,
        target_resident_weight_bytes=0,
        h2d_bytes_per_request=0,
        target_layerwise_resident_layers=(0,),
        current_placement=True,
        target_residency_mode=LAYERWISE_OFFLOAD,
    )
    return RankResidencyReport(
        rank=0,
        budget_bytes=12 * gib,
        estimated_peak_bytes=13 * gib,
        target_workload_measured=True,
        estimated_peak_bytes_by_phase={"text": 12 * gib, "denoise": 13 * gib},
        active_components_by_phase={
            "text": ("text_encoder", "transformer"),
            "denoise": ("transformer",),
        },
        used_components_by_phase={
            "text": ("text_encoder",),
            "denoise": ("transformer",),
        },
        current_device_weight_bytes_by_component={"transformer": 10 * gib},
        current_active_weight_bytes_by_component={
            "transformer": 10 * gib,
            "text_encoder": 7 * gib,
        },
        candidates=[resident, streamed, text_encoder],
        **flags,
    )


class TestShrunkenBudgetPlanning(unittest.TestCase):
    def test_measured_budget_demotes_without_charging_streamed_weights(self):
        plan = plan_auto_residency(
            reports=[_shrunken_budget_report(enforce_measured_budget=True)]
        )
        self.assertIsNone(plan.skip_reason)
        self.assertEqual(
            [change.option_key() for change in plan.changes],
            ["transformer:stage:layers=4:pins="],
        )


class _Req(SimpleNamespace):
    pass


def _req(**overrides):
    values = dict(
        request_id="r0",
        is_warmup=False,
        extra={},
        width=1024,
        height=1024,
        num_frames=1,
        num_inference_steps=8,
    )
    values.update(overrides)
    return _Req(**values)


def _runtime_worker() -> GPUWorker:
    worker = GPUWorker.__new__(GPUWorker)
    worker.pipeline = SimpleNamespace(modules={})
    worker.rank = 0
    worker.server_args = SimpleNamespace()
    worker._runtime_residency = _governor(20.0)
    worker._runtime_residency_initialized = True
    worker._last_forward_oom = None
    worker.defer_cache_release = False
    worker.memory_occupation = None
    return worker


class TestRuntimeResidencyWorker(unittest.TestCase):
    def test_a_forward_oom_lowers_residency_and_retries_a_clean_request(self):
        worker = _runtime_worker()
        worker._adapt_runtime_residency = mock.Mock()
        seen = []

        def forward(req, **kwargs):
            seen.append((req, kwargs["retry_on_oom"], dict(req.extra)))
            req.extra["mutated_by_stage"] = True
            req.latents = object()
            if len(seen) == 1:
                worker._last_forward_oom = (GIB_BYTES, int(21 * GIB_BYTES), "tb")
                return OutputBatch(error="out of memory")
            worker._last_forward_oom = None
            return OutputBatch(output="frames")

        worker._execute_single_forward = mock.Mock(side_effect=forward)
        worker._demote_after_oom = mock.Mock(return_value=True)
        req = _req()

        with (
            mock.patch.object(gpu_worker_module.request_gc, "collect_after_warmup"),
            mock.patch.object(torch.cuda, "empty_cache"),
            mock.patch.object(
                torch.cuda, "max_memory_allocated", return_value=int(14 * GIB_BYTES)
            ),
        ):
            result = worker.execute_forward([req])

        self.assertEqual(result.output, "frames")
        self.assertEqual([retry for _, retry, _ in seen], [True, True])
        retried, _, extra_at_retry = seen[1]
        # the scheduler's Req is reset in place to its pre-forward state
        self.assertIs(retried, req)
        self.assertEqual(extra_at_retry, {})
        self.assertEqual(retried.request_id, "r0")
        worker._demote_after_oom.assert_called_once()
        self.assertEqual(
            worker._runtime_residency.expected_peak_bytes(UNITS), int(14 * GIB_BYTES)
        )

    def test_a_failed_demotion_returns_the_original_error(self):
        worker = _runtime_worker()
        worker._adapt_runtime_residency = mock.Mock()

        def forward(req, **kwargs):
            worker._last_forward_oom = (GIB_BYTES, int(21 * GIB_BYTES), "tb")
            return OutputBatch(error="out of memory")

        worker._execute_single_forward = mock.Mock(side_effect=forward)
        worker._demote_after_oom = mock.Mock(return_value=False)

        with (
            mock.patch.object(gpu_worker_module.request_gc, "collect_after_warmup"),
            mock.patch.object(torch.cuda, "empty_cache"),
        ):
            result = worker.execute_forward([_req()])

        self.assertEqual(result.error, "out of memory")
        worker._execute_single_forward.assert_called_once()

    def test_shrinking_free_vram_demotes_a_measured_shape_before_the_request(self):
        worker = _runtime_worker()
        worker._runtime_residency.record_request_peak(
            units=UNITS, peak_allocated_bytes=int(20 * GIB_BYTES)
        )
        worker._auto_residency_budget_bytes = mock.Mock(
            return_value=int(16 * GIB_BYTES)
        )
        worker._demote_runtime_residency = mock.Mock(return_value=True)
        worker._restore_runtime_residency = mock.Mock()

        with mock.patch.object(
            gpu_worker_module,
            "resolve_default_workload",
            return_value=DefaultWorkload(
                width=1024, height=1024, num_frames=1, num_inference_steps=8
            ),
        ):
            worker._adapt_runtime_residency(_req())

        worker._demote_runtime_residency.assert_called_once()
        kwargs = worker._demote_runtime_residency.call_args.kwargs
        self.assertEqual(kwargs["correction_bytes"], 0)
        self.assertEqual(kwargs["workload"].workload_units(), UNITS)
        worker._restore_runtime_residency.assert_not_called()

    def test_an_unmeasured_shape_runs_on_the_current_placement(self):
        worker = _runtime_worker()
        worker._runtime_residency.record_request_peak(
            units=UNITS, peak_allocated_bytes=int(20 * GIB_BYTES)
        )
        worker._auto_residency_budget_bytes = mock.Mock(
            return_value=int(16 * GIB_BYTES)
        )
        worker._demote_runtime_residency = mock.Mock(return_value=True)

        # larger than anything measured: an OOM, not the estimate, decides
        worker._adapt_runtime_residency(_req(width=2048, height=2048))

        worker._demote_runtime_residency.assert_not_called()

    def test_a_failed_demotion_is_not_planned_again_at_the_same_budget(self):
        worker = _runtime_worker()
        worker._runtime_residency.record_request_peak(
            units=UNITS, peak_allocated_bytes=int(20 * GIB_BYTES)
        )
        budgets = iter([16, 16.5, 12, 18])
        worker._auto_residency_budget_bytes = mock.Mock(
            side_effect=lambda: int(next(budgets) * GIB_BYTES)
        )
        worker._demote_runtime_residency = mock.Mock(return_value=False)

        with mock.patch.object(
            gpu_worker_module,
            "resolve_default_workload",
            return_value=DefaultWorkload(
                width=1024, height=1024, num_frames=1, num_inference_steps=8
            ),
        ):
            for _ in range(4):
                worker._adapt_runtime_residency(_req())

        # 16 GiB fails; 16.5 and 12 GiB cannot do better; 18 GiB is worth a try
        self.assertEqual(worker._demote_runtime_residency.call_count, 2)

    def test_demotion_plans_against_the_physical_budget_only(self):
        worker = _runtime_worker()
        worker.is_output_rank = True
        report = RankResidencyReport(
            rank=0,
            budget_bytes=int(16 * GIB_BYTES),
            estimated_peak_bytes=int(20 * GIB_BYTES),
            peak_allocation_limit_bytes=int(20 * GIB_BYTES),
            phase_allocation_limit_bytes={"denoise": int(20 * GIB_BYTES)},
            planning_headroom_correction_bytes=GIB_BYTES,
        )
        worker._build_auto_residency_report = mock.Mock(return_value=report)
        worker._auto_residency_modules = mock.Mock(return_value={})
        worker._invalidate_component_strategies = mock.Mock()
        change = ResidencyTarget(
            component_name="text_encoder",
            residency_mode=COMPONENT_OFFLOAD,
            target_resident_weight_bytes=0,
            h2d_bytes_per_request=0,
            target_residency_mode=COMPONENT_OFFLOAD,
        )
        plan = AutoResidencyPlan(changes=[change])
        applied = [AppliedResidencyChange("text_encoder", COMPONENT_OFFLOAD)]

        with (
            mock.patch.object(
                gpu_worker_module, "plan_auto_residency", return_value=plan
            ) as planner,
            mock.patch.object(
                gpu_worker_module, "apply_residency_changes", return_value=applied
            ),
            mock.patch.object(torch.cuda, "empty_cache"),
            mock.patch.object(torch.cuda, "synchronize") as synchronize,
        ):
            demoted = worker._demote_runtime_residency(
                workload=DefaultWorkload(
                    width=1024, height=1024, num_frames=1, num_inference_steps=8
                ),
                correction_bytes=2 * GIB_BYTES,
                reason="test",
            )

        self.assertTrue(demoted)
        (planned,) = planner.call_args.kwargs["reports"]
        self.assertTrue(planned.enforce_measured_budget)
        self.assertFalse(planned.require_feasible_placement)
        self.assertIsNone(planned.peak_allocation_limit_bytes)
        self.assertEqual(planned.phase_allocation_limit_bytes, {})
        self.assertEqual(planned.planning_headroom_correction_bytes, 3 * GIB_BYTES)
        synchronize.assert_called_once()
        (round_,) = worker._runtime_residency.rounds
        self.assertIs(round_.plan, plan)
        self.assertEqual(round_.applied, applied)
        worker._invalidate_component_strategies.assert_called_once_with(
            ["text_encoder"]
        )

    def test_restore_rolls_runtime_rounds_back_newest_first(self):
        worker = _runtime_worker()
        worker._auto_residency_modules = mock.Mock(return_value={})
        worker._invalidate_component_strategies = mock.Mock()
        first = [AppliedResidencyChange("text_encoder", COMPONENT_OFFLOAD)]
        second = [AppliedResidencyChange("transformer", COMPONENT_OFFLOAD)]
        worker._runtime_residency.record_round(AutoResidencyPlan(), first)
        worker._runtime_residency.record_round(AutoResidencyPlan(), second)

        with (
            mock.patch.object(
                gpu_worker_module, "rollback_residency_changes"
            ) as rollback,
            mock.patch.object(torch.cuda, "synchronize"),
        ):
            worker._restore_runtime_residency(int(30 * GIB_BYTES))

        self.assertEqual(
            [call.kwargs["applied"] for call in rollback.call_args_list],
            [second, first],
        )
        self.assertFalse(worker._runtime_residency.demoted)
        self.assertEqual(
            [
                call.args[0]
                for call in worker._invalidate_component_strategies.call_args_list
            ],
            [["transformer"], ["text_encoder"]],
        )

    def test_a_failed_restore_returns_to_the_lowered_placement(self):
        worker = _runtime_worker()
        worker._auto_residency_modules = mock.Mock(return_value={})
        worker._invalidate_component_strategies = mock.Mock()
        plan = AutoResidencyPlan()
        applied = [AppliedResidencyChange("transformer", COMPONENT_OFFLOAD)]
        worker._runtime_residency.record_round(plan, applied)

        with (
            mock.patch.object(
                gpu_worker_module,
                "rollback_residency_changes",
                side_effect=torch.OutOfMemoryError("CUDA out of memory"),
            ),
            mock.patch.object(gpu_worker_module, "apply_residency_changes") as apply,
            mock.patch.object(torch.cuda, "synchronize"),
        ):
            worker._restore_runtime_residency(int(30 * GIB_BYTES))

        self.assertIs(apply.call_args.kwargs["plan"], plan)
        # the original snapshots stay, to restore the placement before it later
        (round_,) = worker._runtime_residency.rounds
        self.assertEqual(round_.applied, applied)

    def test_idle_cache_release_restores_when_the_calibrated_placement_fits(self):
        worker = _runtime_worker()
        worker._cache_release_due = 0.0
        worker._runtime_residency.record_round(
            AutoResidencyPlan(),
            [AppliedResidencyChange("transformer", COMPONENT_OFFLOAD)],
        )
        worker._runtime_residency.record_request_peak(
            units=UNITS, peak_allocated_bytes=int(12 * GIB_BYTES)
        )
        worker._restore_runtime_residency = mock.Mock()
        worker._auto_residency_budget_bytes = mock.Mock(
            side_effect=[int(18 * GIB_BYTES), int(24 * GIB_BYTES)]
        )

        with mock.patch.object(torch.cuda, "empty_cache"):
            worker.release_cache_if_idle()
            worker._restore_runtime_residency.assert_not_called()
            worker._cache_release_due = 0.0
            worker.release_cache_if_idle()

        worker._restore_runtime_residency.assert_called_once_with(int(24 * GIB_BYTES))

    def test_request_snapshot_round_trips(self):
        req = _req(extra={"seed": 3})
        snapshot = GPUWorker._runtime_residency_snapshot(req)
        self.assertEqual(pickle.loads(snapshot).extra, {"seed": 3})


if __name__ == "__main__":
    unittest.main()
