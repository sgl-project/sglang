"""DeepSeek-V4's FP8 wo_a GEMM runs on DeepGEMM, which has no XPU build."""

from sglang.test.ci.ci_register import register_xpu_ci

register_xpu_ci(est_time=10, suite="extra-test-1-gpu-xpu")

import unittest
from unittest.mock import patch

import torch

from sglang.srt.arg_groups import serving_hook
from sglang.srt.environ import envs
from sglang.srt.server_args import ServerArgs
from sglang.test.test_utils import CustomTestCase


@unittest.skipUnless(torch.xpu.is_available(), "Intel XPU not available")
class TestXpuFp8WoAGate(CustomTestCase):
    def _resolve(self):
        with patch.object(
            serving_hook, "handle_multimodal_feature_transport", lambda _: None
        ):
            serving_hook.handle_environment_variables(ServerArgs(model_path="dummy"))
        return envs.SGLANG_OPT_FP8_WO_A_GEMM.get()

    def test_default_is_disabled_quietly(self):
        # override() restores the caller's value; clear() makes the flag unset.
        with envs.SGLANG_OPT_FP8_WO_A_GEMM.override(True):
            envs.SGLANG_OPT_FP8_WO_A_GEMM.clear()
            with self.assertNoLogs(serving_hook.logger, level="WARNING"):
                self.assertFalse(self._resolve())

    def test_explicit_opt_in_is_disabled_with_warning(self):
        with envs.SGLANG_OPT_FP8_WO_A_GEMM.override(True):
            with self.assertLogs(serving_hook.logger, level="WARNING") as logs:
                self.assertFalse(self._resolve())
        self.assertIn("DeepGEMM is not available on XPU", "".join(logs.output))


if __name__ == "__main__":
    unittest.main()
