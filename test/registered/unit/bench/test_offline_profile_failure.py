"""A failed offline run must release the profiler it started."""

import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.benchmark import offline_throughput
from sglang.benchmark.datasets.common import DatasetRow
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestOfflineProfileFailure(CustomTestCase):
    def test_profiling_stops_without_masking_generation_error(self):
        for stop_error in (None, RuntimeError("stop failed")):
            with self.subTest(stop_error=stop_error):
                self.check_failed_run(stop_error)

    def check_failed_run(self, stop_error):
        backend = Mock()
        backend.generate.side_effect = ValueError("generation failed")
        backend.stop_profile.side_effect = stop_error
        with tempfile.TemporaryDirectory() as directory:
            target = SimpleNamespace(is_set=lambda: True, get=lambda: directory)
            with (
                patch.object(
                    offline_throughput,
                    "envs",
                    SimpleNamespace(SGLANG_TORCH_PROFILER_DIR=target),
                ),
                patch.object(offline_throughput, "monitor_trace_file") as monitor,
            ):
                with self.assertRaisesRegex(ValueError, "generation failed"):
                    offline_throughput.throughput_test_once(
                        "engine",
                        backend,
                        [DatasetRow(prompt="prompt", prompt_len=1, output_len=2)],
                        ignore_eos=True,
                        extra_request_body={},
                        profile=True,
                    )
            monitor.assert_not_called()
        backend.start_profile.assert_called_once()
        backend.stop_profile.assert_called_once()


if __name__ == "__main__":
    unittest.main()
