"""Nightly performance benchmark for GLM-5 on MI30x.

Tests GLM-5 with DSA attention backend using server_batch on 8 GPUs.

Model paths can be configured via environment variables:
- GLM5_MODEL_PATH: Path to GLM-5 model (default: zai-org/GLM-5-FP8)

Example usage:
    python -m pytest test_glm5_perf_amd.py -v
"""

import os
import unittest

from sglang.test.amd.server_batch import check_server_batch, setup_server_batch
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST, _parse_int_list_env

register_amd_ci(
    est_time=5400,
    suite="nightly-perf-test-8-gpu-amd-glm5",
    nightly=True,
    disabled="Older model generation; AMD nightly keeps the latest two per family",
)


GLM5_MODEL_PATH = os.environ.get("GLM5_MODEL_PATH", "zai-org/GLM-5-FP8")
RESULT_DIR = "performance_results_glm5"


class TestNightlyGLM5Performance(unittest.TestCase):
    """Nightly performance benchmark for GLM-5.

    Tests GLM-5 with DSA attention backend on TP=8.
    """

    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.batch_sizes = [1, 8, 16, 64]
        cls.input_lens = tuple(_parse_int_list_env("NIGHTLY_INPUT_LENS", "4096"))
        cls.output_lens = tuple(_parse_int_list_env("NIGHTLY_OUTPUT_LENS", "512"))

        cls.model_config = {
            "name": "glm5",
            "model_path": GLM5_MODEL_PATH,
            "other_args": [
                "--trust-remote-code",
                "--reasoning-parser",
                "glm45",
                "--tool-call-parser",
                "glm47",
                "--tp",
                "8",
                "--dsa-prefill-backend",
                "tilelang",
                "--dsa-decode-backend",
                "tilelang",
                "--kv-cache-dtype",
                "fp8_e4m3",
                "--chunked-prefill-size",
                "131072",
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

    def test_bench_glm5(self):
        """Run benchmark for GLM-5."""
        check_server_batch(
            self,
            f"Benchmark failed for {GLM5_MODEL_PATH}",
            timeout=5400,
            default_gpu_config="MI325",
        )


if __name__ == "__main__":
    unittest.main()
