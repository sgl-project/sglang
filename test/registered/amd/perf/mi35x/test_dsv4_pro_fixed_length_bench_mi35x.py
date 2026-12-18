"""MI35x fixed-length benchmark for DeepSeek-V4-Pro (FP4 experts).

The server layout depends on the workload and the concurrency. The model runs
as two jobs, so that each fits the harness's time budget:

* ``dsv4-pro-1k1k-8k1k``, 1K/1K and 8K/1K: conc 2-32 on TP4 (``1k1k-tp4``),
  64-128 on TP4 with DP4 attention (``1k1k-tp4-dp4``), 256-1024 on TP8 with
  DP8 attention (``1k1k-tp8-dp8``); ``8k1k-*`` likewise.
  --max-running-requests is the cell's highest concurrency.
  --mem-fraction-static is 0.90,
  except 0.85 for ``8k1k-tp4-dp4`` (see ``SHORT_CONTEXT_CELLS``).
* ``dsv4-pro-70k300``, 70K/300: conc 2-4 on TP8 (``70k300-tp8``), 8-32 on TP8
  with DP8 attention (``70k300-tp8-dp8``); both with --max-running-requests
  64.

--cuda-graph-max-bs-decode is --max-running-requests divided by the attention
DP size: the decode graph is captured per DP rank, and a rank never runs more.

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

NAME = "dsv4-pro-1k1k-8k1k"
NAME_70K = "dsv4-pro-70k300"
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
            # Per DP rank, like the server's own default.
            "--cuda-graph-max-bs-decode",
            str(max(1, max_running_requests // attn_dp)),
            "--max-running-requests",
            str(max_running_requests),
        ],
        env=env,
        points=[(workload, conc) for conc in concs],
    )


def _short_context_cell(
    workload: Workload,
    tp: int,
    attn_dp: int,
    concs: tuple,
    *,
    mem_fraction: str = "0.90",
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
            mem_fraction,
            "--swa-full-tokens-ratio",
            "0.15",
            # The client decodes its random prompt to text and the server
            # tokenizes it again, which can come out well over isl (up to 1905
            # tokens for a 1K prompt and 9584 for an 8K one), so allow 2x isl.
            "--context-length",
            str(2 * workload.isl + workload.osl + 256),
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


SHORT_CONTEXT_CELLS = {
    "1k1k-tp4": _short_context_cell(WORKLOAD_1K1K, 4, 1, (2, 4, 8, 16, 32)),
    "1k1k-tp4-dp4": _short_context_cell(WORKLOAD_1K1K, 4, 4, (64, 128)),
    "1k1k-tp8-dp8": _short_context_cell(WORKLOAD_1K1K, 8, 8, (256, 512, 1024)),
    "8k1k-tp4": _short_context_cell(WORKLOAD_8K1K, 4, 1, (2, 4, 8, 16, 32)),
    # Measured: at 0.90 device memory fills to within 1 GB under this load,
    # so a scratch allocation fails (HSA OUT_OF_RESOURCES); 0.85 leaves 7 GB.
    "8k1k-tp4-dp4": _short_context_cell(
        WORKLOAD_8K1K, 4, 4, (64, 128), mem_fraction="0.85"
    ),
    "8k1k-tp8-dp8": _short_context_cell(WORKLOAD_8K1K, 8, 8, (256, 512, 1024)),
}
LONG_CONTEXT_CELLS = {
    "70k300-tp8": _long_context_cell(attn_dp=1, mem_fraction="0.92", concs=(2, 4)),
    "70k300-tp8-dp8": _long_context_cell(
        attn_dp=8, mem_fraction="0.80", concs=(8, 16, 32)
    ),
}


def _run(test_case: unittest.TestCase, name: str, title: str, cells: dict) -> None:
    run_cells(
        test_case,
        name=name,
        title=title,
        model=MODEL,
        cells=cells,
        gsm8k_threshold=0.90,
        gsm8k_chat_template_kwargs={"thinking": False},
    )


# Not CustomTestCase: its CI retry would rerun a failed model and report the
# second attempt's numbers as a pass.
@unittest.skipUnless(SELECTED_MODEL == NAME, f"FIXED_LENGTH_BENCH_MODEL is not {NAME}")
class TestDSV4ProFixedLengthBenchMI35x(unittest.TestCase):
    def test_fixed_length_bench(self):
        _run(self, NAME, "DeepSeek-V4-Pro FP4, 1K/1K and 8K/1K", SHORT_CONTEXT_CELLS)


@unittest.skipUnless(
    SELECTED_MODEL == NAME_70K, f"FIXED_LENGTH_BENCH_MODEL is not {NAME_70K}"
)
class TestDSV4Pro70KFixedLengthBenchMI35x(unittest.TestCase):
    def test_fixed_length_bench(self):
        _run(self, NAME_70K, "DeepSeek-V4-Pro FP4, 70K/300", LONG_CONTEXT_CELLS)


if __name__ == "__main__":
    unittest.main()
