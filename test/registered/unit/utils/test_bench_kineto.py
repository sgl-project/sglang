import os
import unittest
from unittest.mock import Mock, patch

from sglang.srt.utils import bench_utils
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


class TestBenchKinetoTimeUnits(CustomTestCase):
    """Seconds-formatted profiler rows must contribute to timing averages."""

    def run_bench(self, rows, kernel_names, *, multiple=False):
        # Only the final two columns (device average and call count) are parsed.
        table = "Name Device time avg # of Calls\n" + "\n".join(rows)
        with (
            patch.dict(os.environ, {"SGLANG_NSYS_PROFILING": "0"}),
            patch.object(bench_utils.torch.profiler, "schedule"),
            patch.object(bench_utils.torch.profiler, "profile") as profile,
            patch.object(bench_utils.torch.cuda, "synchronize"),
        ):
            profile.return_value.key_averages.return_value.table.return_value = table
            return bench_utils.bench_kineto(
                Mock(),
                kernel_names,
                num_tests=1,
                flush_l2=False,
                with_multiple_kernels=multiple,
            )

    def test_supported_time_units(self):
        for time_text, expected in (
            ("12.500us", 0.0000125),
            ("12.500ms", 0.0125),
            ("1.500s", 1.5),
        ):
            with self.subTest(time=time_text):
                self.assertAlmostEqual(
                    self.run_bench([f"kernel {time_text} 4"], "kernel"), expected
                )

    def test_mixed_units_preserve_call_weighting(self):
        result = self.run_bench(
            ["kernel_fast 500.000ms 3", "kernel_slow 1.500s 1"],
            "kernel_",
            multiple=True,
        )
        self.assertAlmostEqual(result, (0.5 * 3 + 1.5) / 4)

    def test_tuple_results_with_seconds(self):
        result = self.run_bench(
            ["fast_kernel 250.000us 2", "slow_kernel 2.000s 1"],
            ("fast_kernel", "slow_kernel"),
        )
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)
        self.assertAlmostEqual(result[0], 0.00025)
        self.assertAlmostEqual(result[1], 2.0)


if __name__ == "__main__":
    unittest.main()
