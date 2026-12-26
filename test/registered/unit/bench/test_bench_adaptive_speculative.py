import math
import runpy
import unittest
from itertools import count
from pathlib import Path
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

benchmark = runpy.run_path(
    str(Path(__file__).resolve().parents[4] / "benchmark/bench_adaptive_speculative.py")
)


def _response(**meta_info):
    response = Mock()
    response.json.return_value = {"meta_info": meta_info}
    return response


def _phase(*responses):
    # Keep elapsed_s nonzero after rounding, even with instant HTTP responses.
    with (
        patch("requests.post", side_effect=responses),
        patch("time.perf_counter", side_effect=count()),
    ):
        return benchmark["run_phase"](
            "http://localhost", ["prompt"], "test", len(responses), 32, concurrency=1
        )


class TestAdaptiveSpeculativeBenchmark(CustomTestCase):
    def test_accept_length_is_independent_of_phase_boundaries(self):
        """Request-weighted or rounded phase means give the wrong tokens per verify."""
        high = _response(completion_tokens=16, spec_verify_ct=4)
        low = _response(completion_tokens=16, spec_verify_ct=11)
        overall = benchmark["summarize_phases"]([_phase(high), _phase(low)])
        self.assertEqual(overall["avg_accept_length"], 2.133)  # 32 tokens / 15 verifies
        self.assertEqual(
            overall["avg_accept_length"], _phase(high, low)["avg_accept_length"]
        )

    def test_unverified_requests_only_contribute_to_general_metrics(self):
        """A request without verification must not inflate an active phase's ratio."""
        mixed = _phase(
            _response(completion_tokens=12, spec_verify_ct=3),
            _response(completion_tokens=8, spec_verify_ct=0),
            TimeoutError(),
        )
        self.assertEqual(mixed["num_requests"], 2)
        self.assertEqual(mixed["num_errors"], 1)
        self.assertEqual(mixed["total_tokens"], 20)
        self.assertEqual(mixed["avg_accept_length"], 4)

    def test_no_verify_and_failed_phases(self):
        """An undefined phase mean must not mask other phases' verification data."""
        inactive = _phase(_response(completion_tokens=8))
        failed = _phase(TimeoutError())
        summarize = benchmark["summarize_phases"]
        self.assertTrue(math.isnan(inactive["avg_accept_length"]))
        self.assertTrue(math.isnan(summarize([inactive])["avg_accept_length"]))
        self.assertEqual(summarize([failed]), {"error": True})

        active = _phase(_response(completion_tokens=12, spec_verify_ct=3))
        overall = summarize([inactive, failed, active])
        self.assertEqual(overall["total_tokens"], 20)
        self.assertEqual(overall["avg_accept_length"], 4)


if __name__ == "__main__":
    unittest.main()
