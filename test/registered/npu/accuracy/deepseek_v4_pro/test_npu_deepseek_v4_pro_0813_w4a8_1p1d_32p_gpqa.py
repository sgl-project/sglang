import unittest

from sglang.test.ascend.e2e.test_npu_accuracy_utils import (
    TestNpuAccuracyMultiNodePdSepTestCaseBase,
)
from sglang.test.ascend.e2e.test_npu_multi_node_utils import NIC_NAME
from sglang.test.ascend.e2e.test_npu_performance_utils import (
    DEEPSEEK_V4_PRO_0813_W4A8_MODEL_PATH,
    assert_metrics,
    run_bench_serving,
)
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(
    est_time=4800,
    suite="",
    nightly=True,
)

# Common environment variables shared by prefill/decode nodes
DEEPSEEK_V4_PRO_W4A8_PD_SEP_COMMON_ENVS = {
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "MF_HYBM_USE_VMM_SEGMENT": "1",
    "STREAMS_PER_DEVICE": "32",
    "SGLANG_SET_CPU_AFFINITY": "1",
    # skip gpu branch
    "SGLANG_OPT_USE_OVERLAP_STORE_CACHE": "False",
    "FORCE_DRAFT_MODEL_NON_QUANT": "1",
    "SGLANG_DSV4_FP4_EXPERTS": "True",
    "SGLANG_OPT_FUSE_WQA_WKV": "0",
    "SGLANG_OPT_BF16_FP32_GEMM_ALGO": "torch",
    "SGLANG_OPT_USE_FUSED_HASH_TOPK": "False",
    "SGLANG_OPT_USE_TILELANG_MHC_PRE": "False",
    "SGLANG_OPT_DEEPGEMM_HC_PRENORM": "False",
    "SGLANG_OPT_USE_TILELANG_MHC_POST": "False",
    "SGLANG_OPT_FP8_WO_A_GEMM": "False",
    # deepep
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "128",
    # multi-node
    "HCCL_HOST_SOCKET_PORT_RANGE": "auto",
    "HCCL_SOCKET_IFNAME": NIC_NAME,
    "GLOO_SOCKET_IFNAME": NIC_NAME,
    # mtp
    "SGLANG_ENABLE_SPEC_V2": "1",
    "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1",
    # dspark
    "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": "1800",
    "SGLANG_DISAGGREGATION_WAITING_TIMEOUT": "1800",
    "SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER": "1",
}

# Prefill node environment variables
DEEPSEEK_V4_PRO_W4A8_PD_SEP_PREFILL_ENVS = {
    **DEEPSEEK_V4_PRO_W4A8_PD_SEP_COMMON_ENVS,
    "DEEPEP_HCCL_BUFFSIZE": "2048",
}

# Decode node environment variables
DEEPSEEK_V4_PRO_W4A8_PD_SEP_DECODE_ENVS = {
    **DEEPSEEK_V4_PRO_W4A8_PD_SEP_COMMON_ENVS,
    "DEEPEP_HCCL_BUFFSIZE": "1600",
}

# DSPARK speculative decoding arguments shared by the prefill and decode nodes:
# the PD prefill worker prunes the draft to context-KV injection.
DEEPSEEK_V4_PRO_W4A8_PD_SEP_SPECULATIVE_ARGS = [
    "--speculative-algorithm",
    "DSPARK",
    "--speculative-draft-model-path",
    DEEPSEEK_V4_PRO_0813_W4A8_MODEL_PATH,
    "--speculative-draft-model-quantization",
    "modelslim",
    "--speculative-draft-attention-backend",
    "ascend",
    "--speculative-num-draft-tokens",
    6,
]

# Prefill node launch arguments
DEEPSEEK_V4_PRO_W4A8_PD_SEP_PREFILL_ARGS = [
    "--nnodes",
    2,
    "--tp-size",
    16,
    "--pp-size",
    2,
    "--attn-dp-size",
    8,
    "--enable-dp-lm-head",
    "--load-balance-method",
    "total_tokens",
    "--disaggregation-mode",
    "prefill",
    "--disaggregation-transfer-backend",
    "ascend",
    "--trust-remote-code",
    "--attention-backend",
    "ascend",
    "--device",
    "npu",
    "--watchdog-timeout",
    9000,
    "--max-running-requests",
    64,
    "--mem-fraction-static",
    # 0.82 collapses the profiled KV pool to ~29k tokens (context 27.6k), so
    # the 125k-token accuracy requests are rejected; keep the 0.84 pool.
    0.84,
    "--quantization",
    "modelslim",
    "--max-prefill-tokens",
    70000,
    # attn-dp divides this by 8 -> 4096 tokens per DP rank. The 8192-token
    # chunk's MoE fp32 upcast needs ~1.9 GiB and OOMs PP1 (only ~1.7 GiB free
    # at 0.84); 4096 halves that buffer while keeping the KV pool unchanged.
    "--chunked-prefill-size",
    32768,
    "--moe-a2a-backend",
    "deepep",
    "--deepep-mode",
    "auto",
    "--disable-decode-cuda-graph",
    "--disable-prefill-cuda-graph",
    "--enable-prefill-cp",
    "--cp-strategy",
    "interleave",
    "--enable-metrics",
    "--enable-cache-report",
    "--enable-hierarchical-cache",
    "--hicache-io-backend",
    "kernel_ascend",
    "--hicache-ratio",
    1.5,
    "--hicache-write-policy",
    "write_through",
    "--max-total-tokens",
    140000,
    *DEEPSEEK_V4_PRO_W4A8_PD_SEP_SPECULATIVE_ARGS,
]

# Decode node launch arguments
DEEPSEEK_V4_PRO_W4A8_PD_SEP_DECODE_ARGS = [
    "--nnodes",
    2,
    "--tp-size",
    32,
    "--attn-dp-size",
    4,
    "--enable-dp-lm-head",
    "--load-balance-method",
    "round_robin",
    "--disaggregation-mode",
    "decode",
    "--disaggregation-transfer-backend",
    "ascend",
    "--trust-remote-code",
    "--attention-backend",
    "ascend",
    "--device",
    "npu",
    "--watchdog-timeout",
    9000,
    "--max-running-requests",
    8,
    "--mem-fraction-static",
    0.78,
    "--quantization",
    "modelslim",
    "--moe-a2a-backend",
    "deepep",
    "--deepep-mode",
    "auto",
    "--cuda-graph-bs-decode",
    1,
    2,
    8,
    "--enable-metrics",
    *DEEPSEEK_V4_PRO_W4A8_PD_SEP_SPECULATIVE_ARGS,
]

# Model config for DSV4-Pro W4A8 32P PD-Sep deployment.
DEEPSEEK_V4_PRO_W4A8_PD_SEP_MODEL_CONFIG = {
    "model_path": DEEPSEEK_V4_PRO_0813_W4A8_MODEL_PATH,
    "prefill_args": DEEPSEEK_V4_PRO_W4A8_PD_SEP_PREFILL_ARGS,
    "decode_args": DEEPSEEK_V4_PRO_W4A8_PD_SEP_DECODE_ARGS,
    "prefill_envs": DEEPSEEK_V4_PRO_W4A8_PD_SEP_PREFILL_ENVS,
    "decode_envs": DEEPSEEK_V4_PRO_W4A8_PD_SEP_DECODE_ENVS,
    "router_args": [],
    "router_envs": {},
}

# Generation config for Think High mode (thinking=true, reasoning_effort=high).
DEEPSEEK_V4_PRO_W4A8_GENERATION_CONFIG_HIGH = {
    "max_tokens": 125000,
    "top_p": 1,
    "temperature": 1,
    "n": 1,
    "extra_body": {
        "chat_template_kwargs": {"thinking": True, "reasoning_effort": "high"}
    },
}


class TestNPUDeepSeekV4ProW4A8PDSEPGPQAHigh(TestNpuAccuracyMultiNodePdSepTestCaseBase):
    """Test NPU accuracy for DeepSeek-V4-Pro-0813 W4A8 32p 1P1D GPQA."""

    model_config = DEEPSEEK_V4_PRO_W4A8_PD_SEP_MODEL_CONFIG
    # (reference: Pro W4A8 GPQA Diamond baseline is 0.85).
    accuracy = 0.85
    datasets = ["gpqa_diamond"]
    # A single attempt: gsm8k's 3-retry budget would exceed the step timeout.
    max_retries = 1
    # Weekday nightly overrides this to gsm8k (baseline is provisional).
    dataset_baselines = {
        "gsm8k": 0.92,
    }
    generation_config = DEEPSEEK_V4_PRO_W4A8_GENERATION_CONFIG_HIGH
    eval_batch_size = 64
    min_hit_rate_pcts = {"host": 0}  # percent: L2 host hit rate must exceed 0%

    def test_npu_deepseek_v4_pro_w4a8_pd_sep_gpqa_high(self):
        """Run NPU accuracy test for DSV4-Pro W4A8 PD-Sep GPQA High mode."""
        self.run_accuracy()

    def test_npu_deepseek_v4_pro_0813_w4a8_1p1d_32p_l2_host_hit_rate(self):
        """Run the 18k GSP bench; assert_metrics checks the host hit rate"""
        # 16 groups share a 16200-token system prompt (18k * 0.9) each, plus a
        # 1800-token question. Every DP rank keeps its own radix cache, so the
        # resident prefix set is ~16 * 16200 = 259k tokens, which exceeds the
        # ~140k-token prefill L1 KV pool (max_total_num_tokens per rank) and
        # makes LRU evict into L2; the evicted prefixes are read back from host.
        # Keep input_len at 18k: 3 groups (48.6k tokens) all stay resident in
        # L1, so the host hit rate stays at 0; longer prompts only add prefill
        # pressure (21k/24k previously OOMed prefill PP1).
        metrics = run_bench_serving(
            host=self.host,
            port=self.port,
            model_path=self.model_config.get("model_path"),
            dataset_name="generated-shared-prefix",
            input_len=18000,
            output_len=1024,
            max_concurrency=32,
            gsp_num_groups=16,
            gsp_prompts_per_group=16,
            seed=100,
            warmup_requests=16,
            cache_report=True,
        )
        assert_metrics(self, metrics)


if __name__ == "__main__":
    unittest.main()
