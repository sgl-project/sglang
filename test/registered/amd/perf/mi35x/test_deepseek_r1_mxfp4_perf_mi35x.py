"""MI35x Nightly performance benchmark for DeepSeek-R1-MXFP4 model.

This test benchmarks the DeepSeek-R1-MXFP4 quantized model on MI35x with 8 GPUs.

Registry: nightly-perf-test-8-gpu-amd-mi35x-deepseek-r1-mxfp4 suite
"""

import unittest

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.nightly_bench_utils import generate_simple_markdown_report
from sglang.test.nightly_utils import NightlyBenchmarkRunner
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST, _parse_int_list_env

# Register for AMD CI - DeepSeek-R1-MXFP4 benchmark on MI35x (~300 min)
register_amd_ci(
    est_time=18000,
    suite="nightly-perf-test-8-gpu-amd-mi35x-deepseek-r1-mxfp4",
    nightly=True,
)


RESULT_DIR = "performance_results_deepseek_r1_mxfp4_mi35x"


class TestDeepseekR1MXFP4PerfMI35x(unittest.TestCase):
    """MI35x Nightly performance benchmark for DeepSeek-R1-MXFP4 model.

    Tests the DeepSeek-R1-MXFP4 quantized model on TP=8 with DP=8.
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

        # Define variant configurations for DeepSeek-R1-MXFP4 on MI35x
        # Only run basic variant for perf (DP/TC/MTP covered in accuracy tests)
        cls.variants = [
            {
                "name": "basic",
                "other_args": [
                    "--trust-remote-code",
                    "--tp",
                    "8",
                    "--chunked-prefill-size",
                    "131072",
                    "--disable-radix-cache",
                    "--mem-fraction-static",
                    "0.85",
                ],
            },
        ]

        cls.runner = NightlyBenchmarkRunner(RESULT_DIR, cls.__name__, cls.base_url)
        cls.runner.setup_result_directory()
        # Set the report header for this test
        cls.runner.full_report = f"## {cls.__name__}\n"

    def test_server_batch(self):
        """Run benchmark across all configured variants."""
        failed_variants = []

        try:
            for variant_config in self.variants:
                with self.subTest(variant=variant_config["name"]):
                    result_tuple = self.runner.run_benchmark_for_model(
                        model_path=self.model,
                        batch_sizes=self.batch_sizes,
                        input_lens=self.input_lens,
                        output_lens=self.output_lens,
                        other_args=variant_config["other_args"],
                        variant=variant_config["name"],
                        extra_bench_args=["--trust-remote-code"],
                    )
                    results = result_tuple[0]
                    success = result_tuple[1]

                    if not success:
                        failed_variants.append(variant_config["name"])

                    # Use the simplified report format
                    if results:
                        self.runner.full_report += (
                            generate_simple_markdown_report(
                                results, default_gpu_config="MI35x", guard_itl=False
                            )
                            + "\n"
                        )
        finally:
            self.runner.write_final_report()

        if failed_variants:
            raise AssertionError(
                f"Benchmark failed for {self.model} with the following variants: "
                f"{', '.join(failed_variants)}"
            )


if __name__ == "__main__":
    unittest.main()
