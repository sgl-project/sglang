"""AMD Nightly performance benchmark for DeepSeek-V3.2 model (MTP variant).

This test benchmarks the DeepSeek-V3.2 model with MTP (EAGLE speculative decoding)
configuration on 8 GPUs.

The model path can be configured via DEEPSEEK_V32_MODEL_PATH environment variable.

Registry: nightly-perf-test-8-gpu-amd-deepseek-v32-mtp suite

Example usage:
    DEEPSEEK_V32_MODEL_PATH=deepseek-ai/DeepSeek-V3.2 python -m pytest test_deepseek_v32_mtp_perf_amd.py -v
"""

import os
import unittest

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.nightly_bench_utils import generate_simple_markdown_report
from sglang.test.nightly_utils import NightlyBenchmarkRunner
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST, _parse_int_list_env

# Register for AMD CI - DeepSeek-V3.2 MTP benchmark (~120 min)
register_amd_ci(
    est_time=7200,
    suite="nightly-perf-test-8-gpu-amd-deepseek-v32-mtp",
    nightly=True,
    disabled="Older model generation; AMD nightly keeps the latest two per family",
)


# Model path can be overridden via environment variable
DEEPSEEK_V32_MODEL_PATH = os.environ.get(
    "DEEPSEEK_V32_MODEL_PATH", "deepseek-ai/DeepSeek-V3.2"
)
RESULT_DIR = "performance_results_deepseek_v32_mtp_mi325"


class TestNightlyDeepseekV32MTPPerformance(unittest.TestCase):
    """AMD Nightly performance benchmark for DeepSeek-V3.2 model (MTP variant).

    Tests the DeepSeek-V3.2 model with MTP (EAGLE speculative decoding) on MI325/MI300X.
    """

    @classmethod
    def setUpClass(cls):
        cls.model = DEEPSEEK_V32_MODEL_PATH
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.batch_sizes = [1, 8, 16, 64]
        cls.input_lens = tuple(_parse_int_list_env("NIGHTLY_INPUT_LENS", "4096"))
        cls.output_lens = tuple(_parse_int_list_env("NIGHTLY_OUTPUT_LENS", "512"))

        # MTP variant configuration for DeepSeek-V3.2
        # MI325 uses aiter attention backend + EAGLE speculative decoding
        cls.variant_config = {
            "name": "mtp",
            "other_args": [
                "--trust-remote-code",
                "--tp",
                "8",
                "--attention-backend",
                "aiter",
                "--chunked-prefill-size",
                "131072",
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
                "--watchdog-timeout",
                "1200",
            ],
            "env_vars": {"SGLANG_USE_AITER": "1"},
        }

        cls.runner = NightlyBenchmarkRunner(RESULT_DIR, cls.__name__, cls.base_url)
        cls.runner.setup_result_directory()
        # Set the report header for this test
        cls.runner.full_report = f"## {cls.__name__}\n"

    def test_server_batch(self):
        """Run benchmark for MTP variant."""
        try:
            result_tuple = self.runner.run_benchmark_for_model(
                model_path=self.model,
                batch_sizes=self.batch_sizes,
                input_lens=self.input_lens,
                output_lens=self.output_lens,
                other_args=self.variant_config["other_args"],
                variant=self.variant_config["name"],
                extra_bench_args=["--trust-remote-code"],
            )
            results = result_tuple[0]
            success = result_tuple[1]
            avg_spec_accept_length = result_tuple[2] if len(result_tuple) > 2 else None

            # Log speculative decoding accept length
            if avg_spec_accept_length is not None:
                print(f"  avg_spec_accept_length={avg_spec_accept_length:.2f}")

            # Use the simplified report format
            if results:
                self.runner.full_report += (
                    generate_simple_markdown_report(
                        results, default_gpu_config="MI325", guard_itl=False
                    )
                    + "\n"
                )

            if not success:
                raise AssertionError(f"Benchmark failed for {self.model} (MTP variant)")
        finally:
            self.runner.write_final_report()


if __name__ == "__main__":
    unittest.main()
