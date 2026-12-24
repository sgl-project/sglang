"""Unit tests for the traffic benchmark metrics when every request fails."""

import unittest
import warnings

from sglang.benchmark.traffic_metrics import calculate_metrics
from sglang.benchmark.traffic_requests import RequestFuncOutput
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

LATENCY_STATS = ("mean", "median", "std", "p90", "p95", "p99")


class _WhitespaceTokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()


def _metrics(outputs):
    return calculate_metrics(
        input_requests=None,
        outputs=outputs,
        dur_s=1.0,
        tokenizer=_WhitespaceTokenizer(),
        backend="sglang-oai",
    )


class TestTrafficMetricsAllFailed(CustomTestCase):
    def test_all_failed_requests_report_zero_metrics_instead_of_raising(self):
        """A wrong port or model name fails every request. The latency lists are
        then empty, and np.percentile of an empty list raises IndexError."""
        outputs = [
            RequestFuncOutput(success=False, error="Connection refused")
            for _ in range(4)
        ]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            metrics, output_lens = _metrics(outputs)

        self.assertTrue(any("All requests failed" in str(w.message) for w in caught))
        self.assertEqual(metrics.completed, 0)
        self.assertEqual(output_lens, [0, 0, 0, 0])
        for kind in ("e2e_latency", "ttft", "tpot", "itl"):
            for stat in LATENCY_STATS:
                with self.subTest(kind=kind, stat=stat):
                    self.assertEqual(getattr(metrics, f"{stat}_{kind}_ms"), 0.0)

    def test_failed_requests_do_not_count_toward_e2e_latency(self):
        outputs = [
            RequestFuncOutput(
                success=True, generated_text="a b", ttft=0.1, latency=0.5, output_len=2
            ),
            RequestFuncOutput(success=False, error="Connection refused"),
        ]
        metrics, output_lens = _metrics(outputs)

        self.assertEqual(metrics.completed, 1)
        self.assertEqual(output_lens, [2, 0])
        for stat in ("mean", "median", "p90", "p95", "p99"):
            with self.subTest(stat=stat):
                self.assertAlmostEqual(
                    getattr(metrics, f"{stat}_e2e_latency_ms"), 500.0
                )
        self.assertAlmostEqual(metrics.std_e2e_latency_ms, 0.0)


if __name__ == "__main__":
    unittest.main()
