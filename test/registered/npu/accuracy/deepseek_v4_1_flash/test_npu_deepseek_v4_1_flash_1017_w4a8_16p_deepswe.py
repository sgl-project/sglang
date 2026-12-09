import unittest

from sglang.test.ascend.e2e.test_npu_accuracy_utils import (
    BENCHMARK_TOOL_DEFAULT,
    TestNpuAccuracyMultiNodePdMixTestCaseBase,
)
from sglang.test.ascend.e2e.test_npu_performance_utils import (
    DEEPSEEK_V4_1_FLASH_1017_W4A8_MODEL_PATH,
)
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(
    est_time=3800,
    suite="",
    nightly=True,
)

# Single 16-NPU node serving prefill+decode together: the multi-node harness is
# launched as PD-mix with node_size=1, so this deployment stays one machine while
# still running inside the k8s pipeline that can create the amd64 DinD eval pod
# DeepSWE requires. Launch args / envs mirror dsv41_single_node.sh; host-specific
# pieces from that script (runtime overlay PYTHONPATH, PURE_D_ATTENTION, admin key,
# Ascend/LD_LIBRARY_PATH setup) are provided by the CI pod image or the harness.
DEEPSEEK_V4_1_FLASH_1017_W4A8_SINGLE_NODE_ENVS = {
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "STREAMS_PER_DEVICE": "32",
    "TRANSFORMERS_VERBOSITY": "error",
    "HCCL_SOCKET_IFNAME": "lo",
    "GLOO_SOCKET_IFNAME": "lo",
    "HCCL_OP_EXPANSION_MODE": "AIV",
    "HCCL_CONNECT_TIMEOUT": "300",
    "HCCL_EXEC_TIMEOUT": "1800",
    "HCCL_BUFFSIZE": "400",
    "HCCL_IF_BASE_PORT": "61800",
    "ACL_DEVICE_SYNC_TIMEOUT": "60",
    "TASK_QUEUE_ENABLE": "1",
    "SGLANG_SET_CPU_AFFINITY": "1",
    "INF_NAN_MODE_FORCE_DISABLE": "1",
    "SGLANG_DEFAULT_THINKING": "1",
    "SGLANG_DSV4_REASONING_EFFORT": "max",
    # DSPARK / speculative decoding
    "SGLANG_ENABLE_SPEC_V2": "1",
    "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1",
    "SGLANG_RAGGED_VERIFY_MODE": "static",
    "SGLANG_DSPARK_FAST_KERNEL": "0",
    "SGLANG_DSPARK_USE_GREEDY_DRAFT": "1",
    "SGLANG_DSPARK_NVLINK_VOCAB_GATHER": "0",
    "FORCE_DRAFT_MODEL_NON_QUANT": "1",
    # deepep / ascend_ops
    "DEEPEP_HCCL_BUFFSIZE": "1800",
    "DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ": "1",
    "DEEPEP_NORMAL_LONG_SEQ_ROUND": "16",
    "DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS": "2048",
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "96",
    # kernel switches (skip the GPU-only fused branches)
    "SGLANG_OPT_USE_OVERLAP_STORE_CACHE": "False",
    "SGLANG_DSV4_FP4_EXPERTS": "True",
    "SGLANG_OPT_FUSE_WQA_WKV": "0",
    "SGLANG_OPT_BF16_FP32_GEMM_ALGO": "torch",
    "SGLANG_OPT_USE_FUSED_HASH_TOPK": "False",
    "SGLANG_OPT_USE_TILELANG_MHC_PRE": "False",
    "SGLANG_OPT_DEEPGEMM_HC_PRENORM": "False",
    "SGLANG_OPT_USE_TILELANG_MHC_POST": "False",
    "SGLANG_OPT_FP8_WO_A_GEMM": "False",
    "SGLANG_DSV4_NATIVE_ATTN": "0",
    "SGLANG_SHALLOW_FUSED_ROPE_FQ4": "0",
    "SGLANG_COMPRESSOR_PREFILL_USE_TRITON": "1",
    "SGLANG_COMPRESSOR_DECODE_USE_TRITON": "1",
    "SGLANG_OPT_USE_HC_TRITON": "0",
    "SGLANG_OPT_USE_HC_TILELANG": "0",
    "SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS": "0",
    "SGLANG_DSV4_GRAPH_MAX_SEQ": "139264",
}

# DSPARK speculative decoding: the draft shares the target checkpoint and is
# quantized at load time.
DEEPSEEK_V4_1_FLASH_1017_W4A8_SINGLE_NODE_SPECULATIVE_ARGS = [
    "--speculative-algorithm",
    "DSPARK",
    "--speculative-draft-model-path",
    DEEPSEEK_V4_1_FLASH_1017_W4A8_MODEL_PATH,
    "--speculative-draft-model-quantization",
    "modelslim",
    "--speculative-draft-attention-backend",
    "ascend",
    "--speculative-num-draft-tokens",
    6,
    "--speculative-dspark-block-size",
    5,
]

DEEPSEEK_V4_1_FLASH_1017_W4A8_SINGLE_NODE_ARGS = [
    "--page-size",
    128,
    "--tp-size",
    16,
    "--trust-remote-code",
    "--device",
    "npu",
    "--attention-backend",
    "dsv4",
    "--attn-dp-size",
    16,
    "--enable-dp-lm-head",
    "--watchdog-timeout",
    9000,
    "--max-running-requests",
    256,
    "--mem-fraction-static",
    0.87,
    "--max-total-tokens",
    159744,
    "--swa-full-tokens-ratio",
    0.275,
    "--max-prefill-tokens",
    131072,
    "--chunked-prefill-size",
    4096,
    "--context-length",
    139264,
    "--kv-cache-dtype",
    "auto",
    "--json-model-override-args",
    '{"architectures":["DeepseekV4ForCausalLM"],"quantization_config":null}',
    "--reasoning-parser",
    "deepseek-v4",
    # The DeepSWE agent (mini-swe-agent) drives the model through OpenAI tool
    # calls; without a tool-call parser the engine returns plain text and the
    # agent gives up after three format errors. `auto` lets the tokenizer's DSML
    # special tokens pick the V4 vs V4.1 detector. The perf case does not need it.
    "--tool-call-parser",
    "auto",
    "--language-model-only",
    "--moe-a2a-backend",
    "ascend_ops",
    "--moe-ascend-ops-config",
    '{"prefill":"fused_op","decode":"fused_op"}',
    "--speculative-moe-a2a-backend",
    "ascend_ops",
    "--deepep-mode",
    "auto",
    "--disable-shared-experts-fusion",
    "--enable-metrics",
    "--enable-cache-report",
    "--prefill-decode-interval",
    25,
    "--cuda-graph-bs-decode",
    1,
    4,
    8,
    12,
    16,
    "--tokenizer-worker-num",
    4,
    *DEEPSEEK_V4_1_FLASH_1017_W4A8_SINGLE_NODE_SPECULATIVE_ARGS,
]

DEEPSEEK_V4_1_FLASH_1017_W4A8_SINGLE_NODE_MODEL_CONFIG = {
    "model_path": DEEPSEEK_V4_1_FLASH_1017_W4A8_MODEL_PATH,
    "other_args": DEEPSEEK_V4_1_FLASH_1017_W4A8_SINGLE_NODE_ARGS,
    "node_envs": DEEPSEEK_V4_1_FLASH_1017_W4A8_SINGLE_NODE_ENVS,
}

# DeepSWE is driven by evalscope's `deep_swe` adapter, whose agent harness
# (datacurve-pier) shells out to Docker. The ARM NPU pods that serve the model
# cannot run it, so the multi-node base delegates the evaluation to a
# short-lived amd64 pod (kubernetes.io/arch=amd64) that provides DinD. This
# case therefore only owns the deployment config plus the eval parameters.
DEEPSWE_DATASET_ARGS = {
    "deep_swe": {
        "extra_params": {
            "pier_agent_kwargs": {
                # LiteLLM builds "openai/<model>" and routes it to
                # OPENAI_BASE_URL (the service's /v1).
                "model_class": "litellm",
                "provider": "openai",
            }
        }
    }
}


class TestNPUDeepSeekV41Flash1017W4A816PDeepSWE(
    TestNpuAccuracyMultiNodePdMixTestCaseBase
):
    """DeepSWE accuracy for DeepSeek-V4.1-Flash W4A8 16p single node."""

    benchmark_tool = BENCHMARK_TOOL_DEFAULT
    model_config = DEEPSEEK_V4_1_FLASH_1017_W4A8_SINGLE_NODE_MODEL_CONFIG
    datasets = ["deep_swe"]
    dataset_args = DEEPSWE_DATASET_ARGS
    # One Docker environment per task.
    eval_batch_size = 1
    # Smoke budget: raise to 113 for the full DeepSWE suite once the baseline
    # is calibrated and the workflow timeout is sized for it.
    limit = 1
    # dataset-level timeout forwarded to evalscope (task verifier 1800s + agent
    # 5400s, plus image pulls).
    timeout = 7200
    # A single attempt: retrying the whole agent suite would blow the step
    # budget.
    max_retries = 1
    # Placeholder: no calibrated baseline yet. The measured accuracy is still
    # recorded in metrics.json; once the first real run lands, set this to the
    # measured value to gate on it.
    accuracy = None

    def test_npu_deepseek_v4_1_flash_1017_w4a8_16p_deepswe(self):
        """Run DeepSWE on the amd64 eval pod against this single-node deployment."""
        self.run_accuracy()


if __name__ == "__main__":
    unittest.main()
