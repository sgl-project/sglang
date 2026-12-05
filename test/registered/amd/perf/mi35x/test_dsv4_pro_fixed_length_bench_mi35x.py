"""MI35x fixed-length benchmark for DeepSeek-V4-Pro (FP4 experts).

The server layout depends on the workload and the concurrency:

* 1K/1K and 8K/1K: conc 2-32 on TP4 (``1k1k-tp4``), 64-128 on TP4 with DP4
  attention (``1k1k-tp4-dp4``), 256-1024 on TP8 with DP8 attention
  (``1k1k-tp8-dp8``); ``8k1k-*`` likewise. --cuda-graph-max-bs-decode and
  --max-running-requests are the cell's highest concurrency.
* 70K/300: conc 2-4 on TP8 (``70k300-tp8``), 8-32 on TP8 with DP8 attention
  (``70k300-tp8-dp8``); both with --cuda-graph-max-bs-decode and
  --max-running-requests 64.

See ``sglang.test.amd.fixed_length_bench_common``.

Registry: nightly-perf-test-8-gpu-amd-mi35x-fixed-length-bench suite
"""

import unittest

from sglang.test.amd.fixed_length_bench_common import (
    SELECTED_MODEL,
    WORKLOAD_1K1K,
    WORKLOAD_8K1K,
    WORKLOAD_70K300,
    Cell,
    Workload,
    run_cells,
)
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(
    est_time=21600,
    suite="nightly-perf-test-8-gpu-amd-mi35x-fixed-length-bench",
    nightly=True,
)

NAME = "dsv4-pro"
MODEL = "deepseek-ai/DeepSeek-V4-Pro"
COMMON_ARGS = [
    "--trust-remote-code",
    "--disable-radix-cache",
    "--attention-backend",
    "dsv4",
    "--page-size",
    "256",
    "--kv-cache-dtype",
    "fp8_e4m3",
    "--disable-shared-experts-fusion",
    "--tool-call-parser",
    "deepseekv4",
    "--reasoning-parser",
    "deepseek-v4",
]
ENV = {
    "SGLANG_DEFAULT_THINKING": "1",
    "SGLANG_DSV4_REASONING_EFFORT": "max",
    "SGLANG_USE_ROCM700A": "0",
    "SGLANG_HACK_FLASHMLA_BACKEND": "unified_kv_triton",
    "AITER_BF16_FP8_MOE_BOUND": "0",
}
LONG_CONTEXT_ENV = {
    **ENV,
    "SGLANG_USE_AITER": "1",
    "SGLANG_OPT_DEEPGEMM_HC_PRENORM": "false",
    "SGLANG_OPT_FP8_WO_A_GEMM": "false",
    "SGLANG_OPT_USE_JIT_INDEXER_METADATA": "false",
    "SGLANG_OPT_USE_TOPK_V2": "false",
    "SGLANG_OPT_USE_TILELANG_INDEXER": "false",
    "SGLANG_OPT_USE_TILELANG_MHC_PRE": "false",
    "SGLANG_OPT_USE_TILELANG_MHC_POST": "false",
    "SGLANG_FP8_PAGED_MQA_LOGITS_TORCH": "1",
    "SGLANG_OPT_USE_MULTI_STREAM_OVERLAP": "false",
    "SGLANG_ROCM_USE_MULTI_STREAM": "false",
    "SGLANG_EAGER_INPUT_NO_COPY": "true",
}
DP_ATTENTION_ENV = {
    "SGLANG_SHARED_EXPERT_TP1": "1",
    "SGLANG_DP_SHARED_EXPERT_LOCAL": "1",
    "SGLANG_DP_USE_GATHERV": "1",
    "SGLANG_DP_USE_REDUCE_SCATTER": "1",
}


def _cell(
    *,
    workload: Workload,
    tp: int,
    attn_dp: int,
    concs: tuple,
    env: dict,
    chunked_prefill_size: int,
    max_running_requests: int,
    args: list,
) -> Cell:
    if attn_dp > 1:
        args = ["--attn-dp-size", str(attn_dp), *args]
        env = {**env, **DP_ATTENTION_ENV}
    return Cell(
        server_args=[
            "--tp",
            str(tp),
            *COMMON_ARGS,
            *args,
            # DP attention divides this by the DP size.
            "--chunked-prefill-size",
            str(chunked_prefill_size),
            "--cuda-graph-max-bs-decode",
            str(max_running_requests),
            "--max-running-requests",
            str(max_running_requests),
        ],
        env=env,
        points=[(workload, conc) for conc in concs],
    )


def _short_context_cell(
    workload: Workload, tp: int, attn_dp: int, concs: tuple
) -> Cell:
    """A 1K/1K or 8K/1K cell."""
    dp_args = ["--enable-prefill-delayer", "--enable-two-batch-overlap"]
    return _cell(
        workload=workload,
        tp=tp,
        attn_dp=attn_dp,
        concs=concs,
        env={**ENV, "GPU_MAX_HW_QUEUES": "5"} if attn_dp > 1 else ENV,
        chunked_prefill_size=workload.isl * attn_dp,
        max_running_requests=max(concs),
        args=[
            *(dp_args if attn_dp > 1 else []),
            "--mem-fraction-static",
            "0.90",
            "--swa-full-tokens-ratio",
            "0.15",
            "--context-length",
            str(workload.isl + workload.osl + 256),
            "--watchdog-timeout",
            "1800",
        ],
    )


def _long_context_cell(attn_dp: int, mem_fraction: str, concs: tuple) -> Cell:
    """A 70K/300 cell on TP8."""
    return _cell(
        workload=WORKLOAD_70K300,
        tp=8,
        attn_dp=attn_dp,
        concs=concs,
        env=LONG_CONTEXT_ENV,
        chunked_prefill_size=32768 if attn_dp == 1 else 16384 * attn_dp,
        max_running_requests=64,
        args=[
            "--mem-fraction-static",
            mem_fraction,
            "--swa-full-tokens-ratio",
            "0.1",
            "--context-length",
            "73728",
        ],
    )


CELLS = {
    f"{name}-{layout}": _short_context_cell(workload, tp, attn_dp, concs)
    for name, workload in (("1k1k", WORKLOAD_1K1K), ("8k1k", WORKLOAD_8K1K))
    for layout, tp, attn_dp, concs in (
        ("tp4", 4, 1, (2, 4, 8, 16, 32)),
        ("tp4-dp4", 4, 4, (64, 128)),
        ("tp8-dp8", 8, 8, (256, 512, 1024)),
    )
} | {
    "70k300-tp8": _long_context_cell(attn_dp=1, mem_fraction="0.92", concs=(2, 4)),
    "70k300-tp8-dp8": _long_context_cell(
        attn_dp=8, mem_fraction="0.80", concs=(8, 16, 32)
    ),
}


# Not CustomTestCase: its CI retry would rerun a failed model and report the
# second attempt's numbers as a pass.
@unittest.skipUnless(SELECTED_MODEL == NAME, f"FIXED_LENGTH_BENCH_MODEL is not {NAME}")
class TestDSV4ProFixedLengthBenchMI35x(unittest.TestCase):
    def test_fixed_length_bench(self):
        run_cells(
            self,
            name=NAME,
            title="DeepSeek-V4-Pro FP4",
            model=MODEL,
            cells=CELLS,
            gsm8k_threshold=0.90,
            gsm8k_chat_template_kwargs={"thinking": False},
        )


if __name__ == "__main__":
    unittest.main()
