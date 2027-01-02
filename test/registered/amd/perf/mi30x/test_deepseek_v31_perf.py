"""Nightly performance benchmark for DeepSeek-V3.1 model.

This test benchmarks the DeepSeek-V3.1 model with basic and MTP configurations on 8 GPUs.

The model path can be configured via DEEPSEEK_V31_MODEL_PATH environment variable.

Example usage:
    DEEPSEEK_V31_MODEL_PATH=deepseek-ai/DeepSeek-V3.1 python -m pytest test_deepseek_v31_perf.py -v
"""

import os
import unittest

from sglang.test.amd.server_batch import check_server_batch_variants, setup_server_batch
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST, _parse_int_list_env

# Register for AMD CI - DeepSeek-V3.1 benchmark (basic + MTP, ~300 min)
register_amd_ci(
    est_time=18000,
    suite="nightly-perf-test-8-gpu-amd-deepseek-v31",
    nightly=True,
    disabled="Older model generation; AMD nightly keeps the latest two per family",
)


# Model path can be overridden via environment variable
DEEPSEEK_V31_MODEL_PATH = os.environ.get(
    "DEEPSEEK_V31_MODEL_PATH", "deepseek-ai/DeepSeek-V3.1"
)
RESULT_DIR = "performance_results_deepseek_v31"


class TestNightlyDeepseekV31Performance(unittest.TestCase):
    """Nightly performance benchmark for DeepSeek-V3.1 model.

    Tests the DeepSeek-V3.1 model with both basic and MTP configurations on TP=8.
    """

    @classmethod
    def setUpClass(cls):
        cls.model = DEEPSEEK_V31_MODEL_PATH
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.batch_sizes = [1, 8, 16, 64]
        cls.input_lens = tuple(_parse_int_list_env("NIGHTLY_INPUT_LENS", "4096"))
        cls.output_lens = tuple(_parse_int_list_env("NIGHTLY_OUTPUT_LENS", "512"))

        # Define variant configurations for DeepSeek-V3.1
        cls.variants = [
            {
                "name": "basic",
                "other_args": [
                    "--trust-remote-code",
                    "--tp",
                    "8",
                    "--mem-fraction-static",
                    "0.72",
                    "--model-loader-extra-config",
                    '{"enable_multithread_load": true}',
                ],
            },
            {
                "name": "mtp",
                "other_args": [
                    "--trust-remote-code",
                    "--tp",
                    "8",
                    "--speculative-algorithm",
                    "EAGLE",
                    "--speculative-num-steps",
                    "3",
                    "--speculative-eagle-topk",
                    "1",
                    "--speculative-num-draft-tokens",
                    "4",
                    "--mem-fraction-static",
                    "0.59",
                    "--model-loader-extra-config",
                    '{"enable_multithread_load": true}',
                ],
            },
        ]

        setup_server_batch(cls, RESULT_DIR)

    def test_server_batch(self):
        """Run benchmark across all configured variants."""
        check_server_batch_variants(self)


if __name__ == "__main__":
    unittest.main()
