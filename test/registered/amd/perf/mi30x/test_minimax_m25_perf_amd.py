"""Nightly performance benchmark for MiniMax-M2.5 on MI325/MI300X (8-GPU).

This test benchmarks MiniMax-M2.5 with TP=8 + EP=8 configuration.

The model path can be configured via MINIMAX_M25_MODEL_PATH environment variable.

Registry: nightly-perf-test-8-gpu-amd-minimax-m25 suite

Example usage:
    python -m pytest test_minimax_m25_perf_amd.py -v
"""

import os
import unittest

from sglang.test.amd.server_batch import check_server_batch, setup_server_batch
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST, _parse_int_list_env

register_amd_ci(
    est_time=5400,
    suite="nightly-perf-test-8-gpu-amd-minimax-m25",
    nightly=True,
    disabled="Older model generation; AMD nightly keeps the latest two per family",
)


MINIMAX_M25_MODEL_PATH = os.environ.get(
    "MINIMAX_M25_MODEL_PATH", "MiniMaxAI/MiniMax-M2.5"
)
RESULT_DIR = "performance_results_minimax_m25"


class TestNightlyMiniMaxM25Performance(unittest.TestCase):
    """Nightly performance benchmark for MiniMax-M2.5 on MI325/MI300X.

    Tests MiniMax-M2.5 with TP=8 + EP=8 configuration.
    """

    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.batch_sizes = [1, 8, 16, 64]
        cls.input_lens = tuple(_parse_int_list_env("NIGHTLY_INPUT_LENS", "4096"))
        cls.output_lens = tuple(_parse_int_list_env("NIGHTLY_OUTPUT_LENS", "512"))

        cls.model_config = {
            "name": "minimax-m25-tp8-ep8",
            "model_path": MINIMAX_M25_MODEL_PATH,
            "other_args": [
                "--trust-remote-code",
                "--tp",
                "8",
                "--ep-size",
                "8",
                "--attention-backend",
                "aiter",
                "--mem-fraction-static",
                "0.85",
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

    def test_bench_minimax_m25(self):
        """Run benchmark for MiniMax-M2.5."""
        check_server_batch(
            self,
            "Benchmark failed for MiniMax-M2.5",
            timeout=5400,
            default_gpu_config="MI325",
            log_env=True,
        )


if __name__ == "__main__":
    unittest.main()
