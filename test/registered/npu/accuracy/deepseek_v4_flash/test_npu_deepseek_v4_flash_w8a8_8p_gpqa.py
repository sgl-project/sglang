import os
import subprocess
import unittest

import requests

from sglang.test.ascend.e2e.test_npu_accuracy_utils import (
    BENCHMARK_TOOL_DEFAULT,
    TestNpuAccuracyTestCaseBase,
)
from sglang.test.ascend.e2e.test_npu_performance_utils import (
    DEEPSEEK_V4_FLASH_0731_W8A8_MODEL_PATH,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST
from sglang.utils import wait_for_server

# GPQA generations have a long tail (~80k output tokens); 7200 gives
# run_suite a 10800 s per-case budget.
register_npu_ci(est_time=7200, suite="extra-c-acc-test-16-npu-a3", nightly=True)

register_npu_ci(
    est_time=7200,
    suite="full-acc-test-16-npu-a3",
    nightly=True,
)

# The PR pipeline (pr-test-npu.yml) runs on both `pull_request` and a daily
# `schedule`, so match the workflow file instead of the event name. Every other
# caller (nightly, full test) still gets the full run.
#
# TEMP (do not merge): force the full gpqa_diamond variant so this PR validates
# the long-tail path; revert this hunk before merging.
_is_pr_pipeline = False
# _is_pr_pipeline = "pr-test-npu.yml" in os.environ.get("GITHUB_WORKFLOW_REF", "")

DEEPSEEK_V4_FLASH_W8A8_DSPARK_8P_ENVS = {
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "STREAMS_PER_DEVICE": "32",
    "INF_NAN_MODE_FORCE_DISABLE": "1",
    "SGLANG_SET_CPU_AFFINITY": "1",
    "HCCL_SOCKET_IFNAME": "lo",
    "GLOO_SOCKET_IFNAME": "lo",
    "HCCL_OP_EXPANSION_MODE": "AIV",
    "SGLANG_NPU_USE_MULTI_STREAM": "1",
    # skip gpu branch
    "SGLANG_OPT_FP8_WO_A_GEMM": "0",
    "SGLANG_OPT_USE_OVERLAP_STORE_CACHE": "False",
    "FORCE_DRAFT_MODEL_NON_QUANT": "1",
    "SGLANG_DSV4_FP4_EXPERTS": "False",
    "SGLANG_OPT_FUSE_WQA_WKV": "0",
    "SGLANG_OPT_BF16_FP32_GEMM_ALGO": "torch",
    "SGLANG_OPT_USE_FUSED_HASH_TOPK": "False",
    "SGLANG_OPT_USE_TILELANG_MHC_PRE": "False",
    "SGLANG_OPT_DEEPGEMM_HC_PRENORM": "False",
    "SGLANG_OPT_USE_TILELANG_MHC_POST": "False",
    # DSPARK
    "SGLANG_RAGGED_VERIFY_MODE": "static",
    # mtp
    "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1",
    # deepep
    "DEEP_NORMAL_MODE_USE_INT8_QUANT": "1",
    "DEEPEP_HCCL_BUFFSIZE": "2500",
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "96",
    "DEEPEP_HYBRID_DEPLOYMENT": "1",
    # war barrier
    "SGLANG_ENABLE_WAR_BARRIER": "1",
    "SGLANG_FORCE_COARSE_WAR_BARRIER": "1",
}

DEEPSEEK_V4_FLASH_W8A8_DSPARK_8P_OTHER_ARGS = [
    "--page-size",
    128,
    "--tp-size",
    16,
    "--trust-remote-code",
    "--device",
    "npu",
    "--attention-backend",
    "dsv4",
    "--watchdog-timeout",
    9000,
    "--mem-fraction-static",
    # The GPQA requests ask for max_tokens=125000, i.e. a KV pool of at least
    # ~125.6k tokens at 13.6 KB/token. The pool is sized from this fraction
    # before graph capture, so the prefill graph does not give memory back:
    # 0.59 left only 82k tokens on a runner that was ~1.2 GB short, and every
    # request was rejected with HTTP 400 (accuracy scored 0.0). 0.62 keeps
    # >= ~215k tokens even in that worst case.
    0.62,
    "--prefill-max-requests",
    192,
    "--max-prefill-tokens",
    80000,
    "--chunked-prefill-size",
    131072,
    "--max-running-requests",
    192,
    "--attn-dp-size",
    16,
    "--moe-a2a-backend",
    "ascend_ops",
    "--moe-ascend-ops-config",
    '{"prefill":"allgather","decode":"low_latency"}',
    "--quantization",
    "modelslim",
    "--enable-dp-lm-head",
    "--kv-cache-dtype",
    "bfloat16",
    "--load-balance-method",
    "round_robin",
    "--cuda-graph-backend-prefill",
    "breakable",
    # Single 128-token bucket: this is the memory profile validated on
    # 26.0.rc3 without OOM during prefill-graph capture.
    "--cuda-graph-bs-prefill",
    128,
    "--speculative-algorithm",
    "DSPARK",
    "--speculative-draft-model-path",
    DEEPSEEK_V4_FLASH_0731_W8A8_MODEL_PATH,
    "--speculative-draft-model-quantization",
    "modelslim",
    "--speculative-draft-attention-backend",
    "ascend",
    "--speculative-num-draft-tokens",
    7,
    "--speculative-dspark-block-size",
    6,
    "--cuda-graph-bs-decode",
    1,
    2,
    4,
    6,
    8,
    10,
    "--disable-radix-cache",
]


DEEPSEEK_V4_FLASH_W8A8_GENERATION_CONFIG_HIGH = {
    "max_tokens": 125000,
    "top_p": 1,
    "temperature": 1,
    "n": 1,
    "extra_body": {
        "chat_template_kwargs": {"thinking": True, "reasoning_effort": "high"}
    },
}


class TestNPUDeepSeekV4FlashW8A88PGPQA(TestNpuAccuracyTestCaseBase):
    """Test NPU accuracy for DeepSeek-V4-Flash W8A8 8p DSPARK GPQA."""

    benchmark_tool = BENCHMARK_TOOL_DEFAULT
    model = DEEPSEEK_V4_FLASH_0731_W8A8_MODEL_PATH
    other_args = DEEPSEEK_V4_FLASH_W8A8_DSPARK_8P_OTHER_ARGS
    envs = DEEPSEEK_V4_FLASH_W8A8_DSPARK_8P_ENVS
    accuracy = 0.93 if _is_pr_pipeline else 0.874
    datasets = ["gsm8k"] if _is_pr_pipeline else ["gpqa_diamond"]
    few_shot_num = 0
    generation_config = DEEPSEEK_V4_FLASH_W8A8_GENERATION_CONFIG_HIGH
    limit = 300 if _is_pr_pipeline else 100000
    eval_batch_size = 128
    stream = True
    timeout = 6000
    seed = 1

    @classmethod
    def setUpClass(cls):
        """Launch server via `python3 -m sglang.launch_server` instead of `sglang serve`."""
        cls._setup_per_case_output()
        cls.base_url = DEFAULT_URL_FOR_TEST
        env = os.environ.copy()
        if cls.envs:
            env.update(cls.envs)

        _, host, port = cls.base_url.split(":")
        command = [
            "python3",
            "-m",
            "sglang.launch_server",
            "--model-path",
            cls.model,
            *[str(x) for x in cls.other_args],
            "--host",
            host[2:],
            "--port",
            port,
        ]
        cls.process = subprocess.Popen(command, env=env)
        wait_for_server(cls.base_url, timeout=cls.server_timeout, process=cls.process)

        # A request is capped at min(context_length, KV pool), so a pool smaller
        # than max_tokens makes the server reject every GPQA request with HTTP
        # 400 and the run silently scores 0. Fail here with the real reason.
        max_tokens = cls.generation_config["max_tokens"]
        server_info = requests.get(f"{cls.base_url}/server_info", timeout=60).json()
        token_capacity = min(
            state["memory_usage"]["token_capacity"]
            for state in server_info["internal_states"]
        )
        assert token_capacity > max_tokens + 1024, (
            f"KV pool holds {token_capacity} tokens, which cannot cover "
            f"max_tokens={max_tokens} plus the prompt; raise "
            "--mem-fraction-static or lower max_tokens."
        )

    def test_npu_deepseek_v4_flash_w8a8_8p_gpqa(self):
        """Run NPU accuracy test for DeepSeek-V4-Flash W8A8 8p DSPARK GPQA."""
        self.run_accuracy()


if __name__ == "__main__":
    unittest.main()
