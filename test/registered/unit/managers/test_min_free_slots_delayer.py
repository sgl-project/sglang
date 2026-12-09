import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt import runtime_context as rc
from sglang.srt.managers.io_struct import SetInternalStateReq
from sglang.srt.managers.min_free_slots_delayer import (
    MinFreeSlotsDelayer,
    resolve_min_free_slots,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.internal_state import (
    SchedulerInternalStateController,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestResolveMinFreeSlots(CustomTestCase):
    def tearDown(self):
        rc.reset_context()

    def test_admission_cap_lowers_the_dflash_default(self):
        # A threshold at or above the cap is never met while a request runs,
        # so every admission would wait for the running batch to drain.
        for cap in (2, 3, 4, 7):
            self.assertIsNone(
                resolve_min_free_slots(
                    None, 36, is_dflash_family=True, admission_cap=cap
                )
            )
        self.assertEqual(
            resolve_min_free_slots(None, 36, is_dflash_family=True, admission_cap=8), 2
        )

    def test_set_internal_state_reresolves_min_free_slots(self):
        rc.reset_context()
        rc.publish(
            ServerArgs(model_path="dummy", pp_max_micro_batch_size=36),
            role="test",
        )
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.max_running_requests = 36
        scheduler.spec_algorithm = SpeculativeAlgorithm.DSPARK
        scheduler.init_min_free_slots_delayer()
        self.assertEqual(scheduler.min_free_slots_delayer._min_free_slots, 4)

        controller = SchedulerInternalStateController(scheduler, record_step_time=False)
        out = controller.set_internal_state(
            SetInternalStateReq(server_args={"pp_max_micro_batch_size": 2})
        )
        self.assertTrue(out.updated)
        self.assertIsNone(scheduler.min_free_slots_delayer)

        out = controller.set_internal_state(
            SetInternalStateReq(server_args={"pp_max_micro_batch_size": 36})
        )
        self.assertTrue(out.updated)
        self.assertEqual(scheduler.min_free_slots_delayer._min_free_slots, 4)


class TestMinFreeSlotsDelayer(CustomTestCase):
    def test_fitting_requests_escape_after_coalescing_window(self):
        delayer = MinFreeSlotsDelayer(4, bound_fitting_wait=True)

        def should_delay(waiting, free=2):
            return delayer.should_delay(
                running_bs=126, num_allocatable_reqs=free, num_waiting_reqs=waiting
            )

        for _ in range(32):
            self.assertTrue(should_delay(2))
        self.assertFalse(should_delay(2))
        # A failed admission attempt must not restart the delay.
        self.assertFalse(should_delay(2))

        # New arrivals no longer fit. Preserve the regular batching rule,
        # including when no slots are available.
        for _ in range(40):
            self.assertTrue(should_delay(3))
            self.assertTrue(should_delay(1, free=0))
        self.assertTrue(should_delay(2))

        delayer.reset()
        for _ in range(32):
            self.assertTrue(should_delay(2))
        self.assertFalse(should_delay(2))

    def test_other_algorithms_keep_slot_threshold(self):
        delayer = MinFreeSlotsDelayer(4)
        for _ in range(40):
            self.assertTrue(
                delayer.should_delay(
                    running_bs=126, num_allocatable_reqs=2, num_waiting_reqs=1
                )
            )


if __name__ == "__main__":
    unittest.main()
