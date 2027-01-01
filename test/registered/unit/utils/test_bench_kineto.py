import os
import unittest
from unittest.mock import Mock, patch

from torch.autograd import DeviceType
from torch.autograd.profiler_util import EventList, FunctionEventAvg

from sglang.srt.utils import bench_utils
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


class TestBenchKinetoEvents(CustomTestCase):
    """Timing must not depend on profiler table rounding, truncation, or columns."""

    @staticmethod
    def event(name, total_us, count=1, *, node_id=-1):
        event = FunctionEventAvg()
        event.key = name
        event.device_time_total = total_us
        event.self_device_time_total = total_us
        event.count = count
        event.node_id = node_id
        event.device_type = DeviceType.CUDA
        event.use_device = "cuda"
        event.is_user_annotation = False
        return event

    def run_bench(self, events, kernel_names, *, multiple=False):
        with (
            patch.dict(os.environ, {"SGLANG_NSYS_PROFILING": "0"}),
            patch.object(bench_utils.torch.profiler, "schedule"),
            patch.object(bench_utils.torch.profiler, "profile") as profile,
            patch.object(bench_utils.torch.cuda, "synchronize"),
        ):
            profile.return_value.key_averages.return_value = EventList(
                events, use_device="cuda"
            )
            return bench_utils.bench_kineto(
                Mock(),
                kernel_names,
                num_tests=1,
                flush_l2=False,
                with_multiple_kernels=multiple,
            )

    def test_durations_preserve_unformatted_precision(self):
        for average_us in (12.345678, 12500.123456, 1500000.123456):
            with self.subTest(average_us=average_us):
                self.assertAlmostEqual(
                    self.run_bench([self.event("kernel", average_us * 4, 4)], "kernel"),
                    average_us / 1e6,
                    delta=1e-15,
                )

    def test_multiple_events_preserve_call_weighting(self):
        result = self.run_bench(
            [self.event("kernel_fast", 1500000, 3), self.event("kernel_slow", 1500000)],
            "kernel_",
            multiple=True,
        )
        self.assertEqual(result, 0.75)

    def test_tuple_results_preserve_requested_order(self):
        result = self.run_bench(
            [self.event("slow_kernel", 2000000), self.event("fast_kernel", 500, 2)],
            ("fast_kernel", "slow_kernel"),
        )
        self.assertEqual(result, (0.00025, 2.0))

    def test_full_kernel_name_is_matched_as_regex(self):
        name = "kernel_" + "x" * 120 + "_tail"
        self.assertEqual(
            self.run_bench([self.event(name, 42)], r"^kernel_.*_tail$"), 42e-6
        )

    def test_events_beyond_table_row_limit_are_matched(self):
        events = [self.event(f"other_{i}", 1000) for i in range(100)]
        events.append(self.event("target", 7))
        self.assertEqual(self.run_bench(events, "^target$"), 7e-6)

    def test_extra_table_columns_do_not_change_timing(self):
        self.assertEqual(
            self.run_bench([self.event("kernel", 42, node_id=0)], "kernel"), 42e-6
        )

    def test_single_match_rejects_missing_or_ambiguous_names(self):
        for name in ("missing", "kernel_"):
            with self.subTest(name=name), self.assertRaises(AssertionError):
                self.run_bench(
                    [self.event("kernel_a", 1), self.event("kernel_b", 2)], name
                )

    def test_empty_events_keep_wall_clock_fallback(self):
        for names, expected in (("kernel", 0.25), (("a", "b"), (0.25, 0.25))):
            with self.subTest(names=names):
                with patch("time.perf_counter", side_effect=[10, 10.25]):
                    self.assertEqual(self.run_bench([], names), expected)

    def test_nsys_mode_returns_sentinel_without_profiler(self):
        with (
            patch.dict(os.environ, {"SGLANG_NSYS_PROFILING": "1"}),
            patch.object(bench_utils.torch.profiler, "profile") as profile,
        ):
            self.assertEqual(
                bench_utils.bench_kineto(Mock(), "kernel", num_tests=1, flush_l2=False),
                1,
            )
        profile.assert_not_called()


if __name__ == "__main__":
    unittest.main()
