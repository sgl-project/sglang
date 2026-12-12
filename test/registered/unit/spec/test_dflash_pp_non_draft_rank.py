"""Unit tests for DFlashWorkerV2 observer/budget hooks on non-draft PP stages."""

import unittest
from types import SimpleNamespace

from sglang.srt.managers.scheduler_components.internal_state import (
    SchedulerInternalStateController,
)
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _make_non_draft_worker() -> DFlashWorkerV2:
    """Build a DFlashWorkerV2 instance matching the PP>1 non-last stage early return."""
    worker = DFlashWorkerV2.__new__(DFlashWorkerV2)
    worker._hosts_draft = False
    worker._draft_worker = None
    worker.draft_model_runner = None
    worker.draft_model = None
    worker._verify_planner = None
    worker._info_dumper = None
    worker._sparse_verify = None
    return worker


class TestDFlashNonDraftPPRank(CustomTestCase):
    def test_observer_and_budget_hooks_return_noop_on_non_draft_stage(self):
        worker = _make_non_draft_worker()

        self.assertIsNone(worker.dump_info_records())
        worker.clear_info_records()
        self.assertIsNone(worker.sparse_verify_ct)
        self.assertIsNone(worker.get_confidence_budget_prepare())
        worker.set_dspark_forced_budget_frac(0.5)

    def test_class_defaults_guard_minimal_non_draft_instance(self):
        worker = DFlashWorkerV2.__new__(DFlashWorkerV2)
        worker._hosts_draft = False

        self.assertIsNone(worker.dump_info_records())
        worker.clear_info_records()
        self.assertIsNone(worker.sparse_verify_ct)
        self.assertIsNone(worker.get_confidence_budget_prepare())
        worker.set_dspark_forced_budget_frac(0.25)

    def test_internal_state_collector_get_server_info_on_non_draft_stage(self):
        worker = _make_non_draft_worker()
        scheduler = SimpleNamespace(
            spec_algorithm=SpeculativeAlgorithm.DFLASH,
            draft_worker=worker,
            spec_num_steps=0,
            spec_accept_length=0,
            spec_num_accepted_tokens=0,
            spec_num_forward_ct=0,
            metrics_collector=None,
        )
        controller = SchedulerInternalStateController.__new__(
            SchedulerInternalStateController
        )
        controller.scheduler = scheduler
        controller._average_accept_length = lambda: None

        state = {}
        controller._add_speculative(state)

        self.assertNotIn("dspark_info_record", state)
        self.assertNotIn("dflash_sparse_verify_ct", state)


if __name__ == "__main__":
    unittest.main()
