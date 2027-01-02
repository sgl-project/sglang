import runpy
import unittest
from pathlib import Path
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestThinkTime(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[4]
        cls.bench = runpy.run_path(str(root / "benchmark/hicache/bench_multiturn.py"))

    def parse_args(self, *args):
        with patch("sys.argv", ["bench_multiturn.py", *args]):
            return self.bench["parse_args"]()

    def test_default_is_immediate(self):
        args = self.parse_args()
        self.assertEqual(args.think_time, 0)
        queue = self.bench["ReadyQueue"](think_time=args.think_time)
        queue.append("A2", completed_at=10)
        self.assertEqual(queue.pop(), "A2")

    def test_invalid_delays(self):
        for value in ("-1", "inf", "nan"):
            with self.subTest(value=value), patch("sys.stderr"):
                with self.assertRaises(SystemExit):
                    self.parse_args("--think-time", value)

    @patch("time.perf_counter")
    def test_independent_deadlines(self, clock):
        args = self.parse_args("--think-time", "0.5")
        for policy in ("fifo", "random"):
            with self.subTest(policy=policy):
                queue = self.bench["ReadyQueue"](["A", "B"], policy, args.think_time)
                first = queue.pop()
                queue.append(first, completed_at=10)
                clock.return_value = 10.25
                second = queue.pop()
                self.assertEqual({first, second}, {"A", "B"})
                queue.append(second, completed_at=10.25)
                self.assertIsNone(queue.pop())
                clock.return_value = 10.5
                self.assertEqual(queue.pop(), first)
                self.assertIsNone(queue.pop())
                clock.return_value = 10.75
                self.assertEqual(queue.pop(), second)
                self.assertIsNone(queue.pop())


if __name__ == "__main__":
    unittest.main()
