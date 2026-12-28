import unittest
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt import runtime_context as rc
from sglang.srt.managers.io_struct import SetInternalStateReq
from sglang.srt.managers.min_free_slots_delayer import (
    MAX_FITTING_HOLD_ROUNDS,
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
register_cpu_ci(est_time=1, stage="nightly", runner_config="cpu-intel-ut")


class TestResolveMinFreeSlots(CustomTestCase):
    def tearDown(self):
        rc.reset_context()

    def test_small_admission_cap_disables_the_dflash_default(self):
        # A threshold at or above the cap is never met while a request runs,
        # so every admission would wait for the running batch to drain.
        for cap in (2, 3, 4, 7):
            self.assertIsNone(resolve_min_free_slots(None, cap, is_dflash_family=True))
        self.assertEqual(resolve_min_free_slots(None, 8, is_dflash_family=True), 2)

    def test_set_internal_state_reresolves_min_free_slots(self):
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
    def _fitting_rounds_held(self, delayer, *, allocatable=1, waiting=1):
        rounds = 0
        while delayer.should_delay(
            running_bs=63, num_allocatable_reqs=allocatable, num_waiting_reqs=waiting
        ):
            rounds += 1
            self.assertLessEqual(rounds, MAX_FITTING_HOLD_ROUNDS)
        return rounds

    def test_holds_fitting_requests_for_bounded_rounds(self):
        delayer = MinFreeSlotsDelayer(min_free_slots=16)
        self.assertEqual(self._fitting_rounds_held(delayer), MAX_FITTING_HOLD_ROUNDS)
        # The next straggler gets a fresh window instead of being admitted at once.
        self.assertEqual(
            self._fitting_rounds_held(delayer, allocatable=5, waiting=5),
            MAX_FITTING_HOLD_ROUNDS,
        )

    def test_holds_burst_until_threshold(self):
        delayer = MinFreeSlotsDelayer(min_free_slots=16)
        for _ in range(4 * MAX_FITTING_HOLD_ROUNDS):
            self.assertTrue(
                delayer.should_delay(
                    running_bs=60, num_allocatable_reqs=4, num_waiting_reqs=40
                )
            )
        self.assertFalse(
            delayer.should_delay(
                running_bs=48, num_allocatable_reqs=16, num_waiting_reqs=40
            )
        )

    def test_burst_restarts_the_fitting_window(self):
        delayer = MinFreeSlotsDelayer(min_free_slots=16)
        for _ in range(MAX_FITTING_HOLD_ROUNDS - 1):
            delayer.should_delay(
                running_bs=63, num_allocatable_reqs=1, num_waiting_reqs=1
            )
        self.assertTrue(
            delayer.should_delay(
                running_bs=63, num_allocatable_reqs=1, num_waiting_reqs=2
            )
        )
        self.assertEqual(
            self._fitting_rounds_held(delayer, allocatable=2, waiting=2),
            MAX_FITTING_HOLD_ROUNDS,
        )

    def test_no_delay_when_idle(self):
        delayer = MinFreeSlotsDelayer(min_free_slots=16)
        self.assertFalse(
            delayer.should_delay(
                running_bs=0, num_allocatable_reqs=1, num_waiting_reqs=40
            )
        )


if __name__ == "__main__":
    unittest.main()
