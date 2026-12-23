"""MI35x Nightly performance benchmark for DeepSeek-R1-MXFP4 model with AIter AllReduce Fusion.

This test benchmarks the DeepSeek-R1-MXFP4 quantized model on MI35x with 8 GPUs
using --enable-aiter-allreduce-fusion.

Registry: nightly-perf-test-8-gpu-amd-mi35x-deepseek-r1-mxfp4-ar-fusion suite
"""

import unittest

from sglang.test.amd.server_batch import check_server_batch_variants, setup_server_batch
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST, _parse_int_list_env

# Register for AMD CI - DeepSeek-R1-MXFP4 AllReduce Fusion benchmark on MI35x (~300 min)
register_amd_ci(
    est_time=18000,
    suite="nightly-perf-test-8-gpu-amd-mi35x-deepseek-r1-mxfp4-ar-fusion",
    nightly=True,
    disabled="MI35x perf runs only in nightly-benchmark-amd.yml (AgentX and fixed-length)",
)


RESULT_DIR = "performance_results_deepseek_r1_mxfp4_ar_fusion_mi35x"


class TestDeepseekR1MXFP4ArFusionPerfMI35x(unittest.TestCase):
    """MI35x Nightly performance benchmark for DeepSeek-R1-MXFP4 with AllReduce Fusion.

    Tests the DeepSeek-R1-MXFP4 quantized model on TP=8 with --enable-aiter-allreduce-fusion.
    Uses local path if available, otherwise downloads from HuggingFace.
    """

    @classmethod
    def setUpClass(cls):
        cls.model = "amd/DeepSeek-R1-MXFP4-Preview"
        print(f"Using model path: {cls.model}")
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.batch_sizes = [1, 8, 16, 64]
        cls.input_lens = tuple(_parse_int_list_env("NIGHTLY_INPUT_LENS", "4096"))
        cls.output_lens = tuple(_parse_int_list_env("NIGHTLY_OUTPUT_LENS", "512"))

        cls.variants = [
            {
                "name": "ar-fusion",
                "other_args": [
                    "--trust-remote-code",
                    "--tp",
                    "8",
                    "--chunked-prefill-size",
                    "131072",
                    "--disable-radix-cache",
                    "--mem-fraction-static",
                    "0.85",
                    "--enable-aiter-allreduce-fusion",
                ],
            },
        ]

        setup_server_batch(cls, RESULT_DIR)

    def test_server_batch(self):
        """Run benchmark across all configured variants."""
        check_server_batch_variants(self, default_gpu_config="MI35x")


if __name__ == "__main__":
    unittest.main()
