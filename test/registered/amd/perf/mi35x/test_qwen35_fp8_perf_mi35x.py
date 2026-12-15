"""MI35x Nightly performance benchmark for Qwen3.5-397B-A17B FP8.

Tests Qwen3.5-397B-A17B-FP8 (MoE, Hybrid Attention with Gated Delta Networks)
on 8 GPUs with triton attention backend.

Registry: nightly-perf-test-8-gpu-amd-mi35x-qwen35-fp8 suite
"""

import os
import unittest

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.nightly_bench_utils import generate_simple_markdown_report
from sglang.test.nightly_utils import NightlyBenchmarkRunner
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST, _parse_int_list_env

register_amd_ci(
    est_time=5400,
    suite="nightly-perf-test-8-gpu-amd-mi35x-qwen35-fp8",
    nightly=True,
    disabled="Covered by the MI35x fixed-length bench in nightly-benchmark-amd.yml",
)


QWEN35_FP8_MODEL_PATH = os.environ.get(
    "QWEN35_FP8_MODEL_PATH", "Qwen/Qwen3.5-397B-A17B-FP8"
)
RESULT_DIR = "performance_results_qwen35_fp8_mi35x"


class TestQwen35Fp8PerfMI35x(unittest.TestCase):
    """Test suite for Qwen3.5-397B-A17B FP8 performance benchmarks on MI35x."""

    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.batch_sizes = [1, 8, 16, 64]
        cls.input_lens = tuple(_parse_int_list_env("NIGHTLY_INPUT_LENS", "4096"))
        cls.output_lens = tuple(_parse_int_list_env("NIGHTLY_OUTPUT_LENS", "512"))

        cls.model_config = {
            "name": "qwen35-fp8-mi35x",
            "model_path": QWEN35_FP8_MODEL_PATH,
            "other_args": [
                "--trust-remote-code",
                "--tp",
                "8",
                "--attention-backend",
                "aiter",
                "--mem-fraction-static",
                "0.8",
                "--model-loader-extra-config",
                '{"enable_multithread_load": true}',
                "--watchdog-timeout",
                "1200",
            ],
            "env_vars": {
                "SGLANG_USE_AITER": "1",
            },
        }

        cls.runner = NightlyBenchmarkRunner(RESULT_DIR, cls.__name__, cls.base_url)
        cls.runner.setup_result_directory()
        cls.runner.full_report = f"## {cls.__name__}\n"

    def test_qwen35_fp8_perf(self):
        """Run Qwen3.5-397B-A17B FP8 performance benchmark on MI35x."""
        old_env = {}
        for key, value in self.model_config.get("env_vars", {}).items():
            old_env[key] = os.environ.get(key)
            os.environ[key] = value

        try:
            result_tuple = self.runner.run_benchmark_for_model(
                model_path=self.model_config["model_path"],
                batch_sizes=self.batch_sizes,
                input_lens=self.input_lens,
                output_lens=self.output_lens,
                other_args=self.model_config["other_args"],
                variant=self.model_config["name"],
                extra_bench_args=["--trust-remote-code"],
                timeout=5400,
            )
            results = result_tuple[0]
            success = result_tuple[1]

            if results:
                self.runner.full_report += (
                    generate_simple_markdown_report(
                        results, default_gpu_config="MI35x", guard_itl=False
                    )
                    + "\n"
                )

            self.assertTrue(
                success,
                f"Benchmark failed for {QWEN35_FP8_MODEL_PATH} on MI35x",
            )
        finally:
            for key, value in old_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
            self.runner.write_final_report()


if __name__ == "__main__":
    unittest.main()
