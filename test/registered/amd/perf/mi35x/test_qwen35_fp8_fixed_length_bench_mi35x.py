"""MI35x fixed-length benchmark for Qwen3.5-397B-A17B FP8 with EAGLE MTP on TP4.

--max-running-requests is the concurrency, so each concurrency is its own
server cell (``tp4-c<conc>``) and runs 1K/1K, 8K/1K and 70K/300 on it.
Concurrency 1 to 8 adds the AMD monokernel, which serves steps of 1 to 8
running requests. See ``sglang.test.amd.fixed_length_bench_common``.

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

NAME = "qwen35-fp8"
MODEL = "Qwen/Qwen3.5-397B-A17B-FP8"
CONCURRENCIES = (1, 4, 8, 16, 32, 64, 128, 256)
# Concurrency served by the monokernel; wider steps keep SGLang's forward.
MONOKERNEL_MAX_CONC = 8
ENV = {
    "SGLANG_MAMBA_SSM_DTYPE": "bfloat16",
    "AITER_FLYDSL_FORCE": "1",
    "SGLANG_USE_AITER_UNIFIED_ATTN": "1",
    "SGLANG_USE_AITER": "1",
}
MONOKERNEL_ENV = {"SGLANG_KERNEL_OVERRIDES": "rocm_smallm_fp8_bs=0"}


def _server_args(conc: int) -> list:
    monokernel = "--enable-amd-monokernel" if conc <= MONOKERNEL_MAX_CONC else ""
    return shlex.split(
        f"""
        --tp 4 --attention-backend aiter --trust-remote-code
        --model-loader-extra-config '{{"enable_multithread_load": true}}'
        --watchdog-timeout 1200 --mem-fraction-static 0.8
        --max-running-requests {conc} --cuda-graph-max-bs-decode {conc}
        --kv-cache-dtype fp8_e4m3 --disable-radix-cache
        --speculative-algorithm EAGLE --speculative-num-steps 3
        --speculative-eagle-topk 1 --speculative-num-draft-tokens 4
        --page-size 16
        --enable-aiter-allreduce-fusion --chunked-prefill-size 32768
        --scheduler-recv-interval 30 --tokenizer-worker-num 6
        {monokernel}
        """
    )


CELLS = {
    f"tp4-c{conc}": Cell(
        server_args=_server_args(conc),
        env={**ENV, **MONOKERNEL_ENV} if conc <= MONOKERNEL_MAX_CONC else ENV,
        points=[(workload, conc) for workload in WORKLOADS],
    )
    for conc in CONCURRENCIES
}


# Not CustomTestCase: its CI retry would rerun a failed model and report the
# second attempt's numbers as a pass.
@unittest.skipUnless(SELECTED_MODEL == NAME, f"FIXED_LENGTH_BENCH_MODEL is not {NAME}")
class TestQwen35FP8FixedLengthBenchMI35x(unittest.TestCase):
    def test_fixed_length_bench(self):
        run_cells(
            self,
            name=NAME,
            title="Qwen3.5-397B-A17B FP8 MTP (TP4)",
            model=MODEL,
            cells=CELLS,
            gsm8k_threshold=0.80,
            gsm8k_chat_template_kwargs={"enable_thinking": False},
        )


if __name__ == "__main__":
    unittest.main()
