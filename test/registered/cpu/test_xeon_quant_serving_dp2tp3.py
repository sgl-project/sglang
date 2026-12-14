"""Nightly small-concurrency serving benchmark for quantized models on Xeon.

The per-model nightly tests gate one-batch performance at batch 16, where
small-M decode regressions in the INT4 / W8A8 / FP8 / MXFP4 GEMM and MoE
kernels are diluted. This test adds the weekly CPU serving shape
(TP=3, DP=2, random 2048/2048, concurrency 4), one rank per NUMA/SNC node.

Report-only: there is no absolute performance threshold. Results are written
to performance_results_serving/ and compared with recent runs on the same
machine by scripts/ci/xeon/nightly_insights.py. The test fails only when a
server cannot start or a benchmark does not complete every request.

Registry: nightly-test-cpu-intel suite
"""

import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cpu_test_utils import CPU_LAUNCH_TIMEOUT
from sglang.test.test_utils import CustomTestCase
from sglang.test.xeon_nightly_serving import (
    XEON_SERVING_BASE_ARGS,
    run_xeon_serving_suite,
)

# Five models x (launch + 4 warmup + 4 measured requests of 2048/2048).
register_cpu_ci(est_time=2400, suite="nightly-test-cpu-intel")

W8A8_ARGS = XEON_SERVING_BASE_ARGS + ["--quantization", "w8a8_int8"]

MODELS = [
    # INT4 GPTQ MoE.
    ("Qwen/Qwen3.5-35B-A3B-GPTQ-Int4", XEON_SERVING_BASE_ARGS),
    # FP8 MoE.
    ("Qwen/Qwen3.5-35B-A3B-FP8", XEON_SERVING_BASE_ARGS),
    # MXFP4 MoE.
    ("openai/gpt-oss-20b", XEON_SERVING_BASE_ARGS),
    # W8A8 INT8 dense.
    ("RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w8a8", W8A8_ARGS),
    ("RedHatAI/Qwen3.5-4B-quantized.w8a8", W8A8_ARGS),
]


class TestXeonQuantServingDP2TP3(CustomTestCase):
    """Quantized models served with TP=3, DP=2 at concurrency 4 on Xeon."""

    def test_quant_serving_dp2tp3(self):
        results = run_xeon_serving_suite(
            MODELS,
            launch_timeout=CPU_LAUNCH_TIMEOUT,
            title="Quantized serving TP3/DP2 2048/2048 c=4 (Xeon)",
        )
        failed = [f"{r.model_path}: {r.error}" for r in results if not r.passed]
        self.assertFalse(failed, "Serving benchmark failed:\n" + "\n".join(failed))


if __name__ == "__main__":
    unittest.main()
