import unittest
from types import SimpleNamespace

from sglang.benchmark.steady_state import find_steady_state_window
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(2, "base-a-test-cpu")


class TestSteadyStateThreshold(CustomTestCase):
    def test_exact_fraction_keeps_long_plateau(self):
        outputs = [
            SimpleNamespace(
                success=True, start_time=0.0, latency=10.0 if i < 55 else 1.0
            )
            for i in range(100)
        ]
        window = find_steady_state_window(outputs, 0.55)
        self.assertEqual(window.concurrency_threshold, 55)
        self.assertEqual((window.start, window.end), (0.0, 10.0))
        above = find_steady_state_window(outputs, 0.5500000000000002)
        self.assertEqual(above.concurrency_threshold, 56)
        self.assertEqual((above.start, above.end), (0.0, 1.0))


if __name__ == "__main__":
    unittest.main()
