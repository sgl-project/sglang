"""Startup rejections for the new server args on Ascend.

Every case here fails during argument resolution or model loading, so no server
has to become healthy: the process is started and must exit non-zero with the
documented message. Keeping them together gives one cheap CI entry that covers
the validation surface of several args at once.
"""

import os
import unittest

from sglang.test.ascend.npu_new_args_test_utils import (
    QWEN2_5_VL_3B,
    QWEN3_0_6B,
    free_port,
    launch_server_expecting_failure,
)
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=300, suite="nightly-test-1-npu-a3", nightly=True)

DEFERRED_POLICY_REJECTION = (
    "does not yet support transfer backends other than Mooncake and NIXL"
)
GRAPH_DISABLED_REJECTION = "CUDA graph capture is disabled"
ENCODER_DISAGGREGATION_REJECTION = (
    "--enable-token-space-processor does not support encoder disaggregation"
)


class _RejectionCase(unittest.TestCase):
    def assert_rejected(self, args, message, env=None, wait=600):
        returncode, output = launch_server_expecting_failure(args, env=env, wait=wait)
        self.assertIsNotNone(
            returncode,
            f"server kept running instead of failing: {' '.join(args)}",
        )
        self.assertNotEqual(returncode, 0, output)
        self.assertIn(message, output)

    @staticmethod
    def base_args(model):
        return [
            "--model-path",
            model,
            "--device",
            "npu",
            "--attention-backend",
            "ascend",
            "--host",
            "127.0.0.1",
            "--port",
            str(free_port()),
        ]


class TestNpuPdDecodeAllocationPolicyDeferredRejected(_RejectionCase):
    """Ascend only supports `early`; deferred policies must fail fast."""

    def _disagg_args(self, policy):
        bootstrap_port = free_port()
        args = self.base_args(QWEN3_0_6B) + [
            "--disaggregation-mode",
            "decode",
            "--disaggregation-transfer-backend",
            "ascend",
            "--disaggregation-bootstrap-port",
            str(bootstrap_port),
            "--disaggregation-decode-allocation-policy",
            policy,
        ]
        env = dict(
            os.environ,
            ASCEND_MF_STORE_URL=f"tcp://127.0.0.1:{bootstrap_port + 1}",
            ASCEND_MF_TRANSFER_PROTOCOL="sdma",
        )
        return args, env

    def test_deferred_policies_rejected_on_ascend(self):
        for policy in ("prefill_complete", "prefill_start"):
            with self.subTest(policy=policy):
                args, env = self._disagg_args(policy)
                self.assert_rejected(args, DEFERRED_POLICY_REJECTION, env=env)

    def test_early_policy_passes_the_gate(self):
        # Control: the same command with `early` must not hit the backend gate.
        # The server is killed once it is past argument resolution.
        args, env = self._disagg_args("early")
        _, output = launch_server_expecting_failure(args, env=env, wait=120)
        self.assertNotIn(DEFERRED_POLICY_REJECTION, output)


class TestNpuStartupWeightLoadModeValidation(_RejectionCase):
    def test_overlap_requires_graph_capture(self):
        args = self.base_args(QWEN3_0_6B) + [
            "--startup-weight-load-mode",
            "overlap",
            "--disable-decode-cuda-graph",
            "--disable-prefill-cuda-graph",
        ]
        self.assert_rejected(args, GRAPH_DISABLED_REJECTION, wait=900)


class TestNpuTokenSpaceProcessorValidation(_RejectionCase):
    def test_encoder_disaggregation_rejected(self):
        args = self.base_args(QWEN2_5_VL_3B) + [
            "--enable-token-space-processor",
            "--encoder-only",
        ]
        self.assert_rejected(args, ENCODER_DISAGGREGATION_REJECTION)


if __name__ == "__main__":
    unittest.main()
