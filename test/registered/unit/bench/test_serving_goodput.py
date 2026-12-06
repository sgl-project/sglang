"""Regression tests for latency SLO accounting in the serving benchmark."""

import unittest
from types import SimpleNamespace

from sglang.benchmark.goodput import calculate_goodput
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestServingGoodput(CustomTestCase):
    def test_unmeasured_first_token_does_not_meet_token_slos(self):
        outputs = [
            SimpleNamespace(success=True, ttft=0.0, latency=0.020, output_len=3),
            SimpleNamespace(success=True, ttft=0.010, latency=0.020, output_len=1),
            SimpleNamespace(success=False, ttft=0.0, latency=0.020, output_len=0),
        ]

        result = calculate_goodput(
            outputs, {"ttft": 20.0, "tpot": 30.0, "e2el": 50.0}, dur_s=2.0
        )

        self.assertEqual(result.request_goodput, 0.5)
        self.assertAlmostEqual(result.slo_attainment, 1 / 3)
        self.assertEqual(
            result.slo_attainment_by_metric,
            {"ttft": 1 / 3, "tpot": 1 / 3, "e2el": 2 / 3},
        )

    def test_e2el_only_counts_success_without_first_token_timestamp(self):
        outputs = [
            SimpleNamespace(success=True, ttft=0.0, latency=0.020, output_len=0),
        ]

        result = calculate_goodput(outputs, {"e2el": 50.0}, dur_s=2.0)

        self.assertEqual(result.request_goodput, 0.5)
        self.assertEqual(result.slo_attainment_by_metric, {"e2el": 1.0})


if __name__ == "__main__":
    unittest.main()
