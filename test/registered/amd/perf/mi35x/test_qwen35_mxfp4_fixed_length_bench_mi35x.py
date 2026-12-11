"""MI35x fixed-length benchmark for Qwen3.5-397B-A17B MXFP4 with EAGLE MTP on TP2.

--max-running-requests is the concurrency, so each concurrency is its own
server cell (``tp2-c<conc>``) and runs 1K/1K, 8K/1K and 70K/300 on it. See
``sglang.test.amd.fixed_length_bench_common``.

Registry: nightly-perf-test-8-gpu-amd-mi35x-fixed-length-bench suite
"""

import shlex
import unittest

from sglang.test.amd.fixed_length_bench_common import (
    SELECTED_MODEL,
    WORKLOADS,
    Cell,
    run_cells,
)
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(
    est_time=21600,
    suite="nightly-perf-test-8-gpu-amd-mi35x-fixed-length-bench",
    nightly=True,
)

NAME = "qwen35-mxfp4"
MODEL = "amd/Qwen3.5-397B-A17B-MXFP4-AttnFP8-V2"
CONCURRENCIES = (4, 8, 16, 32, 64, 128)
ENV = {
    "ROCM_QUICK_REDUCE_QUANTIZATION": "INT8",
    "SGLANG_MAMBA_SSM_DTYPE": "bfloat16",
    "AITER_FLYDSL_FORCE": "1",
    "SGLANG_USE_AITER_UNIFIED_ATTN": "1",
    "SGLANG_USE_AITER": "1",
}


def _server_args(conc: int) -> list:
    return shlex.split(
        f"""
        --tp 2 --attention-backend aiter --trust-remote-code
        --model-loader-extra-config '{{"enable_multithread_load": true}}'
        --watchdog-timeout 1200 --mem-fraction-static 0.68
        --max-running-requests {conc}
        --kv-cache-dtype fp8_e4m3 --disable-radix-cache
        --speculative-algorithm EAGLE --speculative-num-steps 3
        --speculative-eagle-topk 1 --speculative-num-draft-tokens 4
        --page-size 16
        """
    )


CELLS = {
    f"tp2-c{conc}": Cell(
        server_args=_server_args(conc),
        env=ENV,
        points=[(workload, conc) for workload in WORKLOADS],
    )
    for conc in CONCURRENCIES
}


# Not CustomTestCase: its CI retry would rerun a failed model and report the
# second attempt's numbers as a pass.
@unittest.skipUnless(SELECTED_MODEL == NAME, f"FIXED_LENGTH_BENCH_MODEL is not {NAME}")
class TestQwen35MXFP4FixedLengthBenchMI35x(unittest.TestCase):
    def test_fixed_length_bench(self):
        run_cells(
            self,
            name=NAME,
            title="Qwen3.5-397B-A17B MXFP4 MTP (TP2)",
            model=MODEL,
            cells=CELLS,
            gsm8k_threshold=0.85,
            gsm8k_chat_template_kwargs={"enable_thinking": False},
        )


if __name__ == "__main__":
    unittest.main()
