"""MI35x Nightly performance benchmark for GLM-5.1.

Tests GLM-5.1-FP8 with DSA attention backend using server_batch
on 8 GPUs with TP=8, FP8 KV cache.

Registry: nightly-perf-test-8-gpu-amd-mi35x-glm51 suite
"""

import os
import unittest

from sglang.test.amd.server_batch import check_server_batch, setup_server_batch
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST, _parse_int_list_env

register_amd_ci(
    est_time=5400,
    suite="nightly-perf-test-8-gpu-amd-mi35x-glm51",
    nightly=True,
    disabled="Older model generation; AMD nightly keeps the latest two per family",
)


GLM51_MODEL_PATH = os.environ.get("GLM51_MODEL_PATH", "zai-org/GLM-5.1-FP8")
RESULT_DIR = "performance_results_glm51_mi35x"


class TestGLM51PerfMI35x(unittest.TestCase):
    """Nightly performance benchmark for GLM-5.1 on MI35x.

    Tests GLM-5.1-FP8 with DSA attention backend on TP=8.
    """

    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.batch_sizes = [1, 8, 16, 64]
        cls.input_lens = tuple(_parse_int_list_env("NIGHTLY_INPUT_LENS", "4096"))
        cls.output_lens = tuple(_parse_int_list_env("NIGHTLY_OUTPUT_LENS", "512"))

        cls.model_config = {
            "name": "glm51-mi35x",
            "model_path": GLM51_MODEL_PATH,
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
                '{"enable_multithread_load": true, "num_threads": 8}',
                "--watchdog-timeout",
                "1200",
            ],
            "env_vars": {
                "SGLANG_USE_AITER": "1",
                "SGLANG_ROCM_FUSED_DECODE_MLA": "0",
                "ROCM_QUICK_REDUCE_QUANTIZATION": "INT4",
                "SAFETENSORS_FAST_GPU": "1",
            },
        }

        os.environ.setdefault("SGLANG_BENCH_TIMEOUT", "3600")
        setup_server_batch(cls, RESULT_DIR)

    def test_glm51_perf(self):
        check_server_batch(
            self,
            f"Benchmark failed for {GLM51_MODEL_PATH} on MI35x",
            timeout=5400,
            default_gpu_config="MI35x",
        )


if __name__ == "__main__":
    unittest.main()
