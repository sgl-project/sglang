import unittest
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt import runtime_context as rc
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.io_struct import SetInternalStateReq
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.internal_state import (
    SchedulerInternalStateController,
)
from sglang.srt.managers.scheduler_components.metrics_reporter import (
    SchedulerMetricsReporter,
)
from sglang.srt.observability.metrics_collector import QueueCount, SchedulerStats
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_MAX_RUNNING_REQUESTS = 36


class TestRunningRequestCap(CustomTestCase):
    def setUp(self):
        rc.reset_context()
        rc.publish(
            ServerArgs(
                model_path="dummy", pp_max_micro_batch_size=_MAX_RUNNING_REQUESTS
            ),
            role="test",
        )
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.max_running_requests = _MAX_RUNNING_REQUESTS
        scheduler.spec_algorithm = SpeculativeAlgorithm.NONE
        scheduler.running_batch = SimpleNamespace(batch_is_full=False)
        scheduler.req_to_token_pool = SimpleNamespace(available_size=lambda: 100)
        scheduler.beam_coordinator = SimpleNamespace(
            pending_member_rows=lambda batch: 0,
            pending_member_rows_of=lambda reqs: 0,
        )
        scheduler.init_min_free_slots_delayer()
        self.scheduler = scheduler
        self.controller = SchedulerInternalStateController(
            scheduler, record_step_time=False
        )

    def tearDown(self):
        rc.reset_context()

    def _set_cap(self, value) -> bool:
        out = self.controller.set_internal_state(
            SetInternalStateReq(server_args={"max_running_requests_cap": value})
        )
        return out.updated

    def test_cap_lowers_admission_and_none_lifts_it(self):
        self.assertEqual(self.scheduler.get_running_request_cap(), 36)
        self.assertEqual(self.scheduler.get_num_allocatable_reqs(running_bs=5), 31)

        self.assertTrue(self._set_cap(8))
        self.assertEqual(self.scheduler.get_running_request_cap(), 8)
        self.assertEqual(self.scheduler.get_num_allocatable_reqs(running_bs=5), 3)
        # Requests above a lowered cap keep running; none are admitted.
        self.assertLessEqual(self.scheduler.get_num_allocatable_reqs(running_bs=12), 0)

        self.assertTrue(self._set_cap(None))
        self.assertEqual(self.scheduler.get_running_request_cap(), 36)
        self.assertEqual(self.scheduler.get_num_allocatable_reqs(running_bs=5), 31)

    def test_cap_is_global_and_split_across_dp_ranks(self):
        # Like --max-running-requests: each of 4 ranks gets cap // 4, and a
        # rank share above the rank's max_running_requests is rejected.
        with rc.get_parallel().override(
            tp_size=4, attn_tp_size=1, attn_dp_size=4, moe_tp_size=4
        ):
            self.assertTrue(self._set_cap(16))
            self.assertEqual(self.scheduler.get_running_request_cap(), 4)
            self.assertTrue(self._set_cap(2))
            self.assertEqual(self.scheduler.get_running_request_cap(), 1)
            upper = (_MAX_RUNNING_REQUESTS + 1) * 4 - 1
            self.assertTrue(self._set_cap(upper))
            self.assertEqual(self.scheduler.get_running_request_cap(), 36)
            self.assertFalse(self._set_cap(upper + 1))

    def test_utilization_follows_cap(self):
        reporter = SimpleNamespace(
            scheduler=SimpleNamespace(
                get_running_request_cap=self.scheduler.get_running_request_cap,
                disaggregation_mode=DisaggregationMode.NULL,
            ),
            stats=SchedulerStats(num_running_reqs=QueueCount(total=6)),
        )
        self.assertTrue(self._set_cap(8))
        SchedulerMetricsReporter._calculate_utilization(reporter)
        self.assertEqual(reporter.stats.running_request_cap, 8)
        self.assertAlmostEqual(reporter.stats.utilization, 0.75)


if __name__ == "__main__":
    unittest.main()
