"""Nightly performance benchmark for Qwen3.5-397B-A17B FP8.

Tests Qwen3.5-397B-A17B-FP8 (MoE, Hybrid Attention with Gated Delta Networks)
on 8 GPUs with triton attention backend.

Model path can be configured via environment variable:
- QWEN35_FP8_MODEL_PATH: Path to Qwen3.5-FP8 model
  (default: Qwen/Qwen3.5-397B-A17B-FP8)

Example usage:
    python -m pytest test_qwen35_fp8_perf_amd.py -v
"""

import os
import unittest

from sglang.test.amd.server_batch import check_server_batch, setup_server_batch
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST, _parse_int_list_env

register_amd_ci(
    est_time=5400, suite="nightly-perf-test-8-gpu-amd-qwen35-fp8", nightly=True
)


QWEN35_FP8_MODEL_PATH = os.environ.get(
    "QWEN35_FP8_MODEL_PATH", "Qwen/Qwen3.5-397B-A17B-FP8"
)
RESULT_DIR = "performance_results_qwen35_fp8"


class TestNightlyQwen35Fp8Performance(unittest.TestCase):
    """Nightly performance benchmark for Qwen3.5-397B-A17B FP8.

    Tests Qwen3.5 FP8 with triton attention backend on TP=8.
    Runtime: ~90 minutes
    """

    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.batch_sizes = [1, 8, 16, 64]
        cls.input_lens = tuple(_parse_int_list_env("NIGHTLY_INPUT_LENS", "4096"))
        cls.output_lens = tuple(_parse_int_list_env("NIGHTLY_OUTPUT_LENS", "512"))

        cls.model_config = {
            "name": "qwen35-fp8",
            "model_path": QWEN35_FP8_MODEL_PATH,
            "other_args": [
                "--trust-remote-code",
                "--tp",
                "8",
                "--attention-backend",
                "aiter",
                "--mem-fraction-static",
                "0.68",
                "--model-loader-extra-config",
                '{"enable_multithread_load": true}',
                "--watchdog-timeout",
                "1200",
            ],
            "env_vars": {
                "SGLANG_USE_AITER": "1",
            },
        }

        setup_server_batch(cls, RESULT_DIR)

    def test_bench_qwen35_fp8(self):
        """Run benchmark for Qwen3.5-397B-A17B FP8."""
        check_server_batch(
            self,
            f"Benchmark failed for {QWEN35_FP8_MODEL_PATH}",
            timeout=5400,
            default_gpu_config="MI325",
        )


if __name__ == "__main__":
    unittest.main()
