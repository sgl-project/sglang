"""Regression tests for offline benchmark accounting of aborted requests."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.benchmark import offline_throughput
from sglang.benchmark.datasets.common import DatasetRow
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestOfflineThroughputAborts(CustomTestCase):
    def test_abort_metadata_does_not_crash_or_count_as_success(self):
        responses = [
            {
                "meta_info": {
                    "finish_reason": {"type": "length"},
                    "completion_tokens": 3,
                }
            },
            {"meta_info": {"finish_reason": {"type": "abort"}}},
            {"meta_info": {"finish_reason": {"type": "abort"}, "completion_tokens": 2}},
        ]
        rows = [DatasetRow(prompt="test prompt", prompt_len=2, output_len=5)] * len(
            responses
        )
        for backend_name in ("engine", "runtime"):
            with self.subTest(backend=backend_name):
                payload = (
                    json.dumps(responses) if backend_name == "runtime" else responses
                )
                backend = SimpleNamespace(
                    generate=lambda **_: payload,
                    get_server_info=lambda: {
                        "internal_states": [{"last_gen_throughput": 1}]
                    },
                )
                with patch.object(
                    offline_throughput,
                    "time",
                    SimpleNamespace(perf_counter=iter([1, 3]).__next__),
                ):
                    result = offline_throughput.throughput_test_once(
                        backend_name,
                        backend,
                        rows,
                        ignore_eos=False,
                        extra_request_body={},
                        profile=False,
                    )
                self.assertEqual(result["successful_requests"], 1)
                self.assertEqual(result["request_throughput"], 0.5)
                self.assertEqual(result["total_output_tokens"], 5)


if __name__ == "__main__":
    unittest.main()
