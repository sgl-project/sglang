"""MI35x nightly performance benchmark for Kimi-K3.1-Pro (8-GPU).

Benchmarks moonshotai/Kimi-K3.1-Pro at TP8 on MI35x with the same server args
as the accuracy test, so the two are directly comparable and a perf regression
cannot be confused with a config difference.

This runs as the step after the eval inside nightly-8-gpu-mi35x-kimi-k31-pro,
as the Kimi-K3 perf test did in the job this one replaced: the 1.5 TB
checkpoint is already in the container cache, the job takes one 8-GPU MI35x
slot instead of two, and a failed eval fails the job before throughput is
measured.

Registry: nightly-perf-test-8-gpu-amd-mi35x-kimi-k31-pro suite
"""

import os
import unittest

from sglang.test.amd.server_batch import check_server_batch, setup_server_batch
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST, _parse_int_list_env

# Register for AMD CI - Kimi K3.1 Pro perf benchmark on MI35x (313 s on rocm10
# with the checkpoint cached by the accuracy step that runs first)
register_amd_ci(
    est_time=600,
    suite="nightly-perf-test-8-gpu-amd-mi35x-kimi-k31-pro",
    nightly=True,
    disabled="MI35x perf runs only in nightly-benchmark-amd.yml (AgentX and fixed-length)",
)

KIMI_K31_MODEL_PATH = os.environ.get("KIMI_K31_MODEL_PATH", "moonshotai/Kimi-K3.1-Pro")
RESULT_DIR = "performance_results_kimi_k31_pro_mi35x"
# Held equal to --max-running-requests and --cuda-graph-max-bs-decode, as in the
# accuracy test, so no graph is captured for a batch the server never admits.
MAX_BATCH_SIZE = 64


class TestNightlyKimiK31ProPerformanceMI35x(unittest.TestCase):
    """Kimi-K3.1-Pro TP8 throughput on AMD MI35x."""

    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST
        # The leading 1 is repeated so the report helper drops it as a warmup
        # run. The perf step launches its own server, so the first request pays
        # for warmup, and batch 1 is the row that distorts most.
        cls.batch_sizes = [1, 1, 8, 16, MAX_BATCH_SIZE]
        cls.input_lens = tuple(_parse_int_list_env("NIGHTLY_INPUT_LENS", "4096"))
        cls.output_lens = tuple(_parse_int_list_env("NIGHTLY_OUTPUT_LENS", "512"))

        cls.model_config = {
            "name": "default",
            "model_path": KIMI_K31_MODEL_PATH,
            # The accuracy test's cookbook args; see its docstring for each
            # deviation from the cookbook cell.
            "other_args": [
                "--trust-remote-code",
                "--tp-size",
                "8",
                "--mem-fraction-static",
                "0.85",
                "--chunked-prefill-size",
                "16384",
                "--max-running-requests",
                str(MAX_BATCH_SIZE),
                "--cuda-graph-max-bs-decode",
                str(MAX_BATCH_SIZE),
                "--schedule-policy",
                "lpm",
                "--prefill-decode-interval",
                "16",
                "--mamba-radix-cache-strategy",
                "extra_buffer_lazy",
                "--cuda-graph-backend-prefill",
                "breakable",
                "--cuda-graph-bs-prefill",
                "256",
                "512",
                "768",
                "1024",
                "1536",
                "2048",
                "3072",
                "4096",
                "--weight-loader-prefetch-checkpoints",
                "--model-loader-extra-config",
                '{"enable_multithread_load": true}',
                "--reasoning-parser",
                "kimi_k3",
                "--tool-call-parser",
                "kimi_k3",
                "--watchdog-timeout",
                "1200",
            ],
            "env_vars": {
                "SGLANG_USE_AITER": "1",
                "SGLANG_AITER_K3_OPT": "1",
                "AITER_FLYDSL_FORCE": "1",
                "AITER_SITUV2_A8W4": "1",
                "PYTORCH_HIP_ALLOC_CONF": "garbage_collection_threshold:0.95",
                "SGLANG_ROCM_RUNTIME_RESERVE_GB": "6",
                "SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK": "1",
                "HSA_USERPTR_FOR_PAGED_MEM": "0",
            },
        }

        setup_server_batch(cls, RESULT_DIR)

    def test_bench_kimi_k31_pro(self):
        """Run the Kimi-K3.1-Pro batch-size sweep."""
        check_server_batch(
            self,
            f"Benchmark failed for {self.model_config['model_path']}",
            timeout=9000,
            default_gpu_config="MI35x",
            guard_itl=True,
        )


if __name__ == "__main__":
    unittest.main()
