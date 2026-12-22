"""MI35x fixed-length benchmark for MiniMax-M3 MXFP4 (TP4).

The recipe (aiter attention and MoE, auto KV, quick INT4 all-reduce,
Gluon prefill off, context 73728) serves every workload, so the cells only
split the sweep: ``tp4-1k1k``, ``tp4-8k1k``, ``tp4-70k300``. The GSM8K gate
runs with thinking disabled. See ``sglang.test.amd.fixed_length_bench_common``.

Registry: nightly-perf-test-8-gpu-amd-mi35x-fixed-length-bench suite
"""

import unittest

from sglang.test.amd.fixed_length_bench_common import (
    SELECTED_MODEL,
    WORKLOAD_1K1K,
    WORKLOAD_8K1K,
    WORKLOAD_70K300,
    Cell,
    run_cells,
)
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(
    est_time=21600,
    suite="nightly-perf-test-8-gpu-amd-mi35x-fixed-length-bench",
    nightly=True,
)

NAME = "minimax-m3-mxfp4"
MODEL = "amd/MiniMax-M3-MXFP4"
ENV = {
    "SGLANG_USE_AITER": "1",
    "SGLANG_M3_ALLOW_CUSTOM_AR": "1",
    "ROCM_QUICK_REDUCE_QUANTIZATION": "INT4",
    "ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16": "1",
    "SGLANG_MINIMAX_M3_INDEX_TOPK_FREQ": "1",
    "SGLANG_KERNEL_OVERRIDES": "minimax_gluon_prefill=0",
}
SERVER_ARGS = [
    "--trust-remote-code",
    "--tp",
    "4",
    "--attention-backend",
    "aiter",
    "--moe-runner-backend",
    "aiter",
    "--kv-cache-dtype",
    "auto",
    "--chunked-prefill-size",
    "8192",
    "--disable-radix-cache",
    "--mem-fraction-static",
    "0.79",
    "--context-length",
    "73728",
    "--reasoning-parser",
    "auto",
    "--tool-call-parser",
    "auto",
    "--watchdog-timeout",
    "3600",
]
CELLS = {
    f"tp4-{name}": Cell(
        server_args=SERVER_ARGS,
        env=ENV,
        points=[(workload, conc) for conc in concs],
    )
    for name, workload, concs in (
        ("1k1k", WORKLOAD_1K1K, (1, 2, 4, 8, 16, 32, 64, 128, 256)),
        ("8k1k", WORKLOAD_8K1K, (1, 2, 4, 8, 16, 32, 64, 128, 256)),
        ("70k300", WORKLOAD_70K300, (1, 2, 4, 8, 16, 32)),
    )
}


# Not CustomTestCase: its CI retry would rerun a failed model and report the
# second attempt's numbers as a pass.
@unittest.skipUnless(SELECTED_MODEL == NAME, f"FIXED_LENGTH_BENCH_MODEL is not {NAME}")
class TestMiniMaxM3MXFP4FixedLengthBenchMI35x(unittest.TestCase):
    def test_fixed_length_bench(self):
        run_cells(
            self,
            name=NAME,
            title="MiniMax-M3 MXFP4 (TP4)",
            model=MODEL,
            cells=CELLS,
            gsm8k_threshold=0.85,
            gsm8k_chat_template_kwargs={"thinking_mode": "disabled"},
        )


if __name__ == "__main__":
    unittest.main()
