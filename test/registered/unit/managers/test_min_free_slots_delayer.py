import unittest
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt import runtime_context as rc
from sglang.srt.managers.io_struct import SetInternalStateReq
from sglang.srt.managers.min_free_slots_delayer import resolve_min_free_slots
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

    def test_explicit_value_at_or_above_the_limit_disables(self):
        # Such a threshold is never met while a request runs, so every
        # admission would wait for the running batch to drain.
        self.assertEqual(resolve_min_free_slots(4, 36), 4)
        for user_value, admission_cap in ((36, None), (40, None), (8, 8), (1, None)):
            with self.subTest(user_value=user_value, admission_cap=admission_cap):
                self.assertIsNone(
                    resolve_min_free_slots(user_value, 36, admission_cap=admission_cap)
                )

    def test_set_internal_state_reresolves_min_free_slots(self):
        # Both admission caps size the DFlash default.
        for key, lifted in (
            ("pp_max_micro_batch_size", 36),
            ("max_running_requests_cap", None),
        ):
            with self.subTest(key=key):
                rc.reset_context()
                rc.publish(
                    ServerArgs(model_path="dummy", pp_max_micro_batch_size=36),
                    role="test",
                )
                scheduler = Scheduler.__new__(Scheduler)
                scheduler.max_running_requests = 36
                scheduler.spec_algorithm = SpeculativeAlgorithm.DSPARK
                scheduler.running_batch = SimpleNamespace(batch_is_full=False)
                scheduler.init_min_free_slots_delayer()
                self.assertEqual(scheduler.min_free_slots_delayer._min_free_slots, 4)

                controller = SchedulerInternalStateController(
                    scheduler, record_step_time=False
                )
                out = controller.set_internal_state(
                    SetInternalStateReq(server_args={key: 2})
                )
                self.assertTrue(out.updated)
                self.assertIsNone(scheduler.min_free_slots_delayer)

                out = controller.set_internal_state(
                    SetInternalStateReq(server_args={key: lifted})
                )
                self.assertTrue(out.updated)
                self.assertEqual(scheduler.min_free_slots_delayer._min_free_slots, 4)


if __name__ == "__main__":
    unittest.main()
