"""Cohort progress uses the runtime rank, without removed ModelRunner attributes."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import torch

from sglang.srt.elastic_ep.elastic_ep import (
    ElasticEPState,
    ElasticEPStateManager,
    ScaleCohort,
)
from sglang.srt.model_executor import model_runner as module
from sglang.srt.model_executor.model_runner import ModelRunner

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestScaleCohortProgress(unittest.TestCase):
    def _advance(self, global_rank):
        runner = ModelRunner.__new__(ModelRunner)
        runner.server_args = SimpleNamespace(
            elastic_ep_scale_timeout=300, watchdog_timeout=300
        )
        runner._elastic_global_rank = Mock(return_value=global_rank)
        runner._elastic_cuda_graph_enabled = Mock(return_value=False)
        runner._validate_elastic_cuda_graph_recapture = Mock()
        runner._pending_elastic_scale_update = None
        state = Mock()
        state.is_scaling.return_value = True
        state.get_effective_ep_size.return_value = 2
        state.get_pending_ep_size.return_value = 4
        state.instance.return_value = SimpleNamespace(
            scale_phase="waiting_for_cohort",
            pending_since=None,
            pending_recover_ranks=[],
            runtime_instance_id="runtime-1",
            operation_id="grow-1",
        )
        state.begin_scale.return_value = True
        cohort = ScaleCohort(
            runtime_instance_id="runtime-1",
            operation_id="grow-1",
            rank_offset=2,
            target_ep_size=4,
            ready_rank_count=2,
            allocation_id="allocation-1",
            cuda_graph_enabled=False,
            attn_tp_size=1,
            attn_cp_size=1,
        )
        with (
            patch.object(module, "ElasticEPStateManager", state),
            patch.object(module, "get_scale_cohort", return_value=cohort),
            patch.object(module, "cohort_vote_via_store", return_value=True),
            patch.object(module, "validate_scale_cohort_topology"),
            patch.object(module, "current_platform"),
            patch.object(module, "try_admit_scale_ranks", return_value=False) as admit,
            patch.object(
                module,
                "get_exec",
                return_value=SimpleNamespace(
                    moe=SimpleNamespace(is_ep_scale_joiner=False)
                ),
            ),
        ):
            runner.maybe_join_ep_ranks()
        state.begin_scale.assert_called_once_with()
        admit.assert_called_once_with([2, 3])
        return runner._pending_elastic_scale_update

    def test_primary_reports_correlated_progress_without_stored_tp_rank(self):
        update = self._advance(global_rank=0)
        self.assertFalse(update.terminal)
        self.assertEqual(update.operation_id, "grow-1")
        self.assertEqual(update.scale_phase, "cohort_ready")
        self.assertEqual(update.effective_ep_size, 2)
        self.assertEqual(update.joining_rank_offset, 2)
        self.assertEqual(update.joining_rank_count, 2)
        self.assertEqual(update.ready_rank_count, 2)
        self.assertEqual(update.joining_allocation_ids, ["allocation-1"])

    def test_non_primary_does_not_publish_duplicate_progress(self):
        self.assertIsNone(self._advance(global_rank=1))


class TestPostScaleWarmupAndFault(unittest.TestCase):
    def _observe(self, *, lost_rank):
        mask = torch.tensor([1, 1, 1, 0 if lost_rank else 1], dtype=torch.int32)
        state = ElasticEPState(
            active_ranks=mask,
            last_active_ranks=mask.clone(),
            active_ranks_cpu=mask.clone(),
            effective_ep_size=4,
            has_scaled=True,
            scale_phase="serving_expanded" if lost_rank else "warming_up",
            operation_succeeded=True if lost_rank else None,
        )
        runner = ModelRunner.__new__(ModelRunner)
        runner._report_elastic_runtime_health = Mock()
        runner._report_elastic_scale_failure = Mock()
        with (
            patch.object(ElasticEPStateManager, "_instance", state),
            patch.object(
                module, "get_parallel", return_value=SimpleNamespace(tp_rank=0)
            ),
            patch.object(
                module,
                "get_exec",
                return_value=SimpleNamespace(
                    moe=SimpleNamespace(is_ep_scale_joiner=False)
                ),
            ),
        ):
            runner.maybe_join_ep_ranks()
        runner._report_elastic_scale_failure.assert_not_called()
        return state, runner._report_elastic_runtime_health

    def test_healthy_post_grow_warmup_does_not_report_recovery_failure(self):
        state, report = self._observe(lost_rank=False)
        self.assertEqual(state.runtime_health, "healthy")
        self.assertEqual(state.scale_phase, "warming_up")
        self.assertIsNone(state.operation_succeeded)
        report.assert_not_called()

    def test_member_loss_reports_health_without_rewriting_completed_operation(self):
        state, report = self._observe(lost_rank=True)
        self.assertEqual(state.runtime_health, "recovery_unsupported")
        self.assertTrue(state.operation_succeeded)
        report.assert_called_once()


if __name__ == "__main__":
    unittest.main()
