# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Tests for the load retry in triton_load_watch: an out-of-memory error on a
kernel's device load releases the allocator's unused cache and retries the load
once."""

import unittest
from unittest.mock import patch

from sglang.srt.utils import triton_load_watch
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

OOM = "Triton Error [CUDA]: out of memory"


def kernel_class(error=OOM):
    """A stand-in for triton's CompiledKernel whose load fails ``failures`` times."""

    class FakeCompiledKernel:
        name = "fake_kernel"
        failures = 0
        loads = 0

        def _init_handles(self):
            self.loads += 1
            if self.loads <= self.failures:
                raise RuntimeError(error)

    return FakeCompiledKernel


class TestLoadRetry(CustomTestCase):
    def setUp(self):
        patch.object(triton_load_watch, "_load_retry_installed", False).start()
        self.empty_cache = patch.object(
            triton_load_watch.current_platform, "empty_cache"
        ).start()
        self.addCleanup(patch.stopall)

    def install(self, failures, error=OOM):
        cls = kernel_class(error)
        triton_load_watch.install_load_retry(cls)
        kernel = cls()
        kernel.failures = failures
        return kernel

    def test_oom_releases_cache_and_retries_once(self):
        kernel = self.install(failures=1)
        kernel._init_handles()
        self.assertEqual(kernel.loads, 2)
        self.empty_cache.assert_called_once_with()

    def test_second_oom_propagates(self):
        kernel = self.install(failures=2)
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            kernel._init_handles()
        self.assertEqual(kernel.loads, 2)
        self.empty_cache.assert_called_once_with()

    def test_other_error_is_not_retried(self):
        kernel = self.install(failures=1, error="Triton Error [CUDA]: invalid argument")
        with self.assertRaisesRegex(RuntimeError, "invalid argument"):
            kernel._init_handles()
        self.assertEqual(kernel.loads, 1)
        self.empty_cache.assert_not_called()

    def test_no_retry_during_graph_capture(self):
        kernel = self.install(failures=1)
        with patch.object(
            triton_load_watch, "is_device_stream_capturing", return_value=True
        ):
            with self.assertRaisesRegex(RuntimeError, "out of memory"):
                kernel._init_handles()
        self.assertEqual(kernel.loads, 1)
        self.empty_cache.assert_not_called()

    def test_first_success_needs_no_cleanup(self):
        kernel = self.install(failures=0)
        kernel._init_handles()
        self.assertEqual(kernel.loads, 1)
        self.empty_cache.assert_not_called()

    def test_cleanup_failure_raises_the_load_error(self):
        self.empty_cache.side_effect = RuntimeError("sticky CUDA error")
        kernel = self.install(failures=1)
        with self.assertRaisesRegex(RuntimeError, "out of memory") as caught:
            kernel._init_handles()
        self.assertEqual(kernel.loads, 1)
        self.assertIsInstance(caught.exception.__cause__, RuntimeError)
        self.assertIn("sticky CUDA error", str(caught.exception.__cause__))


if __name__ == "__main__":
    unittest.main()
