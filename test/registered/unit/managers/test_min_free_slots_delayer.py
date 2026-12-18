import unittest
from types import SimpleNamespace
from unittest.mock import Mock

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


class _PastDelayGate(Exception):
    pass


def _gate_scheduler(*, running, waiting):
    """A scheduler with just the state its prefill admission gate reads."""
    s = Scheduler.__new__(Scheduler)
    s.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
    s.enable_priority_preemption = False
    s.is_hybrid_swa = False
    s.waiting_queue = [object()] * waiting
    s.chunked_reqs = []
    s.running_batch = SimpleNamespace(
        reqs=[object()] * running, batch_is_full=False, is_empty=lambda: False
    )
    return s


class TestSchedulerDelayGate(CustomTestCase):
    """The scheduler's admission gate passes the waiting-queue length to the
    min-free-slots delayer."""

    def _held(self, *, running, allocatable, waiting, fitting_rounds_held=0):
        s = _gate_scheduler(running=running, waiting=waiting)
        s.min_free_slots_delayer = MinFreeSlotsDelayer(min_free_slots=16)
        s.min_free_slots_delayer._fitting_hold_rounds = fitting_rounds_held
        # The gate reads the free slots once; the next read is past the gate.
        s.get_num_allocatable_reqs = Mock(side_effect=[allocatable, _PastDelayGate])
        try:
            new_batch, _ = s._get_new_batch_prefill_raw(None, s.running_batch)
        except _PastDelayGate:
            return False
        self.assertIsNone(new_batch)
        return True

    def test_admits_fitting_requests_after_the_hold(self):
        self.assertTrue(self._held(running=63, allocatable=1, waiting=1))
        self.assertFalse(
            self._held(
                running=63,
                allocatable=1,
                waiting=1,
                fitting_rounds_held=MAX_FITTING_HOLD_ROUNDS,
            )
        )

    def test_admits_at_threshold(self):
        self.assertFalse(self._held(running=40, allocatable=16, waiting=40))

    def test_holds_waiting_requests_that_do_not_fit(self):
        self.assertTrue(self._held(running=60, allocatable=4, waiting=40))
        self.assertTrue(
            self._held(
                running=63,
                allocatable=1,
                waiting=2,
                fitting_rounds_held=MAX_FITTING_HOLD_ROUNDS,
            )
        )


class TestFittingWindowResets(CustomTestCase):
    def test_admission_rounds_restart_the_window(self):
        # A round that admits because slots reached the threshold, or because
        # the batch drained, ends the current window.
        for running_bs, allocatable in ((40, 16), (0, 1)):
            with self.subTest(running_bs=running_bs, allocatable=allocatable):
                delayer = MinFreeSlotsDelayer(min_free_slots=16)
                for _ in range(MAX_FITTING_HOLD_ROUNDS - 1):
                    self.assertTrue(
                        delayer.should_delay(
                            running_bs=63, num_allocatable_reqs=1, num_waiting_reqs=1
                        )
                    )
                self.assertFalse(
                    delayer.should_delay(
                        running_bs=running_bs,
                        num_allocatable_reqs=allocatable,
                        num_waiting_reqs=1,
                    )
                )
                for _ in range(MAX_FITTING_HOLD_ROUNDS):
                    self.assertTrue(
                        delayer.should_delay(
                            running_bs=63, num_allocatable_reqs=1, num_waiting_reqs=1
                        )
                    )


class TestDSparkStragglerAdmission(CustomTestCase):
    """A DSpark scheduler one slot short of its cap holds a lone waiting
    request for a bounded number of rounds instead of until the running batch
    drains (#56990)."""

    def setUp(self):
        rc.reset_context()
        rc.publish(
            ServerArgs(model_path="dummy", pp_max_micro_batch_size=128),
            role="test",
        )
        s = _gate_scheduler(running=127, waiting=1)
        s.max_running_requests = 128
        s.spec_algorithm = SpeculativeAlgorithm.DSPARK
        s.init_min_free_slots_delayer()
        self.scheduler = s

    def tearDown(self):
        rc.reset_context()

    def _past_gate(self):
        s = self.scheduler
        s.get_num_allocatable_reqs = Mock(side_effect=[1, _PastDelayGate])
        try:
            new_batch, _ = s._get_new_batch_prefill_raw(None, s.running_batch)
        except _PastDelayGate:
            return True
        self.assertIsNone(new_batch)
        return False

    def test_lone_request_admitted_after_the_hold(self):
        self.assertEqual(self.scheduler.min_free_slots_delayer._min_free_slots, 4)
        for _ in range(MAX_FITTING_HOLD_ROUNDS):
            self.assertFalse(self._past_gate())
        self.assertTrue(self._past_gate())

    def test_chunked_prefill_pass_leaves_the_hold_unchanged(self):
        s = self.scheduler
        self.assertFalse(self._past_gate())
        s.chunked_reqs = [SimpleNamespace(pp_linker_verdict_pending=False)]
        # The chunk pass never consults the delayer, so the first read of the
        # free slots is already past the gate.
        s.get_num_allocatable_reqs = Mock(side_effect=_PastDelayGate)
        with self.assertRaises(_PastDelayGate):
            s._get_new_batch_prefill_raw(None, s.running_batch)
        self.assertEqual(s.min_free_slots_delayer._fitting_hold_rounds, 1)


if __name__ == "__main__":
    unittest.main()
