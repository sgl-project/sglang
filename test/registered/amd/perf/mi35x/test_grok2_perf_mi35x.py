"""MI35x Nightly performance benchmark for Grok-2.

This test benchmarks Grok-2 with FP8 quantization on 8 GPUs.

Registry: nightly-perf-test-8-gpu-amd-mi35x-grok2 suite
"""

import os
import unittest

from sglang.test.amd.server_batch import check_server_batch, setup_server_batch
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST, _parse_int_list_env

# Register for AMD CI - Grok-2 benchmark on MI35x (~25 min)
register_amd_ci(
    est_time=1500,
    suite="nightly-perf-test-8-gpu-amd-mi35x-grok2",
    nightly=True,
    disabled="MI35x perf runs only in nightly-benchmark-amd.yml (AgentX and fixed-length)",
)


# Model and tokenizer paths can be overridden via environment variables
GROK2_MODEL_PATH = os.environ.get("GROK2_MODEL_PATH", "xai-org/grok-2")
GROK2_TOKENIZER_PATH = os.environ.get(
    "GROK2_TOKENIZER_PATH", "alvarobartt/grok-2-tokenizer"
)
RESULT_DIR = "performance_results_grok2_mi35x"


class TestGrok2PerfMI35x(unittest.TestCase):
    """Test suite for Grok-2 performance benchmarks on MI35x."""

    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.batch_sizes = [1, 8, 16, 64]
        cls.input_lens = tuple(_parse_int_list_env("NIGHTLY_INPUT_LENS", "1024"))
        cls.output_lens = tuple(_parse_int_list_env("NIGHTLY_OUTPUT_LENS", "512"))

        cls.model_config = {
            "name": "grok2-mi35x",
            "model_path": GROK2_MODEL_PATH,
            "other_args": [
                "--trust-remote-code",
                "--tp",
                "8",
                "--quantization",
                "fp8",
                "--mem-fraction-static",
                "0.85",
                "--tokenizer-path",
                GROK2_TOKENIZER_PATH,
                "--attention-backend",
                "aiter",
            ],
            "env_vars": {
                "RCCL_MSCCL_ENABLE": "0",
                "SGLANG_USE_AITER": "1",
                "SGLANG_INT4_WEIGHT": "0",
            },
        }

        setup_server_batch(cls, RESULT_DIR)

    def test_grok2_perf(self):
        """Run Grok-2 performance benchmark on MI35x."""
        check_server_batch(
            self,
            "Benchmark failed for Grok-2 on MI35x",
            default_gpu_config="MI35x",
            log_env=True,
        )


if __name__ == "__main__":
    unittest.main()
