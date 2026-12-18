"""is_confidential_compute's reading of NVML answers, with NVML mocked."""

import contextlib
import logging
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pynvml

from sglang.srt.environ import envs
from sglang.srt.utils import device
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestIsConfidentialCompute(CustomTestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        # The result is lru_cached, so clear it on both edges.
        device.is_confidential_compute.cache_clear()
        stack.callback(device.is_confidential_compute.cache_clear)
        stack.enter_context(envs.SGLANG_FORCE_CONFIDENTIAL_COMPUTE.override(None))
        stack.enter_context(patch.object(device, "is_cuda", return_value=True))
        stack.enter_context(patch.object(pynvml, "nvmlInit"))
        stack.enter_context(patch.object(pynvml, "nvmlShutdown"))
        # The Hopper-and-newer settings query is not supported, so the function
        # falls back to the simple state query that each test mocks.
        stack.enter_context(
            patch.object(
                pynvml,
                "nvmlSystemGetConfComputeSettings",
                side_effect=pynvml.NVMLError(pynvml.NVML_ERROR_NOT_SUPPORTED),
            )
        )

    def _detect(self, **state_query):
        """Run detection; return its result and the records at WARNING or above."""
        with patch.object(pynvml, "nvmlSystemGetConfComputeState", **state_query):
            with self.assertLogs(device.logger, level=logging.DEBUG) as logs:
                device.logger.debug("detecting")  # assertLogs needs a record
                enabled = device.is_confidential_compute()
        return enabled, [r for r in logs.records if r.levelno >= logging.WARNING]

    def test_not_supported_means_off_without_a_warning(self):
        # NVMLError(code) returns the matching subclass, NVMLError_NotSupported.
        # NVML answers this on GPUs without CC, e.g. consumer GPUs under WSL2.
        enabled, warnings = self._detect(
            side_effect=pynvml.NVMLError(pynvml.NVML_ERROR_NOT_SUPPORTED)
        )
        self.assertFalse(enabled)
        self.assertEqual(warnings, [])

    def test_other_nvml_error_still_warns(self):
        enabled, warnings = self._detect(
            side_effect=pynvml.NVMLError(pynvml.NVML_ERROR_UNKNOWN)
        )
        self.assertFalse(enabled)
        self.assertEqual(len(warnings), 1)
        self.assertIn("Error querying CC state", warnings[0].getMessage())

    def test_simple_query_reports_cc_on(self):
        enabled, warnings = self._detect(
            return_value=SimpleNamespace(
                ccFeature=pynvml.NVML_CC_SYSTEM_FEATURE_ENABLED
            )
        )
        self.assertTrue(enabled)
        self.assertEqual(warnings, [])


if __name__ == "__main__":
    unittest.main()
