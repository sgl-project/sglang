import unittest

from sglang.srt.managers.min_free_slots_delayer import MinFreeSlotsDelayer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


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
