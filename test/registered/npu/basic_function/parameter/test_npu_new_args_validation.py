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

register_npu_ci(est_time=1200, suite="nightly-test-1-npu-a3", nightly=True)
register_npu_ci(est_time=1200, suite="nightly-acc-test-4-npu-a5", nightly=True)

DEFERRED_POLICY_REJECTION = (
    "does not yet support transfer backends other than Mooncake and NIXL"
)
WEIGHT_LOAD_MARKER = "Load weight begin"
GRAPH_DISABLED_REJECTION = "CUDA graph capture is disabled"
ENCODER_DISAGGREGATION_REJECTION = (
    "--enable-token-space-processor does not support encoder disaggregation"
)
RADIX_PROMPT_ONLY_REJECTION = (
    "--disaggregation-decode-radix-cache-prompt-only requires "
    "--disaggregation-mode decode and --disaggregation-decode-enable-radix-cache"
)
MEDIA_URL_TIMEOUT_REJECTION = "media_url_timeout must be positive"
ALLOWED_LOCAL_MEDIA_PATHS_REJECTION = (
    "allowed_local_media_paths entries must be non-empty paths"
)
HOST_POOL_REJECTION = (
    "--disaggregation-decode-retraction-backup=host_pool is only supported on a "
    "PD decode server."
)
OVERLAP_CPU_OFFLOAD_REJECTION = "CPU offload is not supported"
OVERLAP_DTYPE_REJECTION = "FP16 or BF16 only"
OVERLAP_MULTIMODAL_REJECTION = "multimodal models are not supported"
OVERLAP_GENERATION_ONLY_REJECTION = "generation models only"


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

    def overlap_args(self, model, dtype="bfloat16", mem_fraction="0.5"):
        """Arguments for a launch that would otherwise accept `overlap`.

        Decode graph capture stays enabled because `overlap` requires it, while
        the prefill graph is disabled because tc_piecewise prefill graphs are
        rejected before the rules exercised below.
        """
        return self.base_args(model) + [
            "--sampling-backend",
            "pytorch",
            "--dtype",
            dtype,
            "--mem-fraction-static",
            mem_fraction,
            "--context-length",
            "2048",
            "--max-total-tokens",
            "4096",
            "--cuda-graph-max-bs-decode",
            "1",
            "--disable-prefill-cuda-graph",
            "--startup-weight-load-mode",
            "overlap",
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
        # It must also get past validation into weight loading; an unrelated
        # startup crash would otherwise satisfy the negative check above.
        self.assertIn(WEIGHT_LOAD_MARKER, output)


class TestNpuStartupWeightLoadModeValidation(_RejectionCase):
    def test_overlap_requires_graph_capture(self):
        args = self.base_args(QWEN3_0_6B) + [
            "--startup-weight-load-mode",
            "overlap",
            "--disable-decode-cuda-graph",
            "--disable-prefill-cuda-graph",
        ]
        self.assert_rejected(args, GRAPH_DISABLED_REJECTION, wait=900)

    def test_overlap_rejects_cpu_offload(self):
        args = self.overlap_args(QWEN3_0_6B) + ["--cpu-offload-gb", "1"]
        self.assert_rejected(args, OVERLAP_CPU_OFFLOAD_REJECTION, wait=900)

    def test_overlap_rejects_fp32(self):
        args = self.overlap_args(QWEN3_0_6B, dtype="float32")
        self.assert_rejected(args, OVERLAP_DTYPE_REJECTION, wait=900)

    def test_overlap_rejects_embedding_model(self):
        args = self.overlap_args(QWEN3_0_6B) + ["--is-embedding"]
        self.assert_rejected(args, OVERLAP_GENERATION_ONLY_REJECTION, wait=900)

    def test_overlap_rejects_multimodal_model(self):
        args = self.overlap_args(QWEN2_5_VL_3B, mem_fraction="0.7")
        self.assert_rejected(args, OVERLAP_MULTIMODAL_REJECTION, wait=900)


class TestNpuTokenSpaceProcessorValidation(_RejectionCase):
    def test_encoder_disaggregation_rejected(self):
        args = self.base_args(QWEN2_5_VL_3B) + [
            "--enable-token-space-processor",
            "--encoder-only",
        ]
        self.assert_rejected(args, ENCODER_DISAGGREGATION_REJECTION)


class TestNpuPdDecodeRadixCachePromptOnlyValidation(_RejectionCase):
    def test_requires_decode_mode_and_radix_cache(self):
        args = self.base_args(QWEN3_0_6B) + [
            "--disaggregation-decode-radix-cache-prompt-only",
        ]
        self.assert_rejected(args, RADIX_PROMPT_ONLY_REJECTION)


class TestNpuMediaArgsValidation(_RejectionCase):
    def test_media_url_timeout_must_be_positive(self):
        args = self.base_args(QWEN3_0_6B) + ["--media-url-timeout", "0"]
        self.assert_rejected(args, MEDIA_URL_TIMEOUT_REJECTION)

    def test_allowed_local_media_paths_rejects_empty_entry(self):
        args = self.base_args(QWEN3_0_6B) + ["--allowed-local-media-paths", ""]
        self.assert_rejected(args, ALLOWED_LOCAL_MEDIA_PATHS_REJECTION)


class TestNpuRetractionBackupValidation(_RejectionCase):
    def test_host_pool_requires_pd_decode_server(self):
        args = self.base_args(QWEN3_0_6B) + [
            "--disaggregation-decode-retraction-backup",
            "host_pool",
        ]
        self.assert_rejected(args, HOST_POOL_REJECTION)


if __name__ == "__main__":
    unittest.main()
