import unittest

from sglang.benchmark.goodput import calculate_goodput
from sglang.benchmark.serving import RequestFuncOutput
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestGoodputMissingMeasurements(unittest.TestCase):
    def test_only_observed_metrics_can_meet_token_slos(self):
        outputs = [
            RequestFuncOutput(success=True, latency=0.1, output_len=0),
            RequestFuncOutput(success=True, latency=0.1, output_len=4),
            RequestFuncOutput(success=True, latency=0.5, ttft=0.5, output_len=1),
            RequestFuncOutput(success=True, latency=0.7, ttft=0.5, output_len=3),
            RequestFuncOutput(success=False, latency=0.2, ttft=0.1, output_len=1),
        ]

        metrics = calculate_goodput(
            outputs, {"ttft": 600, "tpot": 50, "e2el": 1000}, dur_s=2
        )

        self.assertEqual(metrics.request_goodput, 0.5)
        self.assertEqual(metrics.slo_attainment, 0.2)
        self.assertEqual(
            metrics.slo_attainment_by_metric, {"ttft": 0.4, "tpot": 0.2, "e2el": 0.8}
        )

    def test_request_without_token_timing_can_meet_end_to_end_slo(self):
        output = RequestFuncOutput(success=True, latency=0.1)

        metrics = calculate_goodput([output], {"e2el": 150}, dur_s=2)

        self.assertEqual(metrics.request_goodput, 0.5)
        self.assertEqual(metrics.slo_attainment, 1.0)


if __name__ == "__main__":
    unittest.main()
