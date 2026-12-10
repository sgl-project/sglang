import unittest

from sglang.test.ascend.e2e.test_npu_accuracy_utils import (
    TestNpuAccuracyMultiNodePdSepTestCaseBase,
)
from sglang.test.ascend.e2e.test_npu_multi_node_utils import NIC_NAME
from sglang.test.ascend.e2e.test_npu_performance_utils import (
    GLM_5_3_FLASH_W8A8_MODEL_PATH,
)
from sglang.test.ascend.test_ascend_utils import (
    append_ld_library_path,
    write_memfabric_tent_conf,
)
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(
    est_time=3800,
    suite="",
    nightly=True,
)

# Mooncake + TENT + MemFabric transport for the PD KV transfer, used on both
# the prefill and the decode node (mirrors glm53_flash_1p1d.sh).
MOONCAKE_ENVS = {
    "MC_USE_TENT": "1",
    "MF_PROTOCOL": "device_sdma",
    "MF_TRANSFER_TIMEOUT": "10000",
    "ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE": "true",
}

# Common environment variables for GLM-5.3-Flash PD-Sep deployment, aligned
# with glm53_flash_1p1d.sh (prefill 61.47.19.70, decode 61.47.19.71).
GLM_5_3_FLASH_PD_SEP_COMMON_ENVS = {
    "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1",
    "SGLANG_OPT_USE_TILELANG_MHC_PRE": "False",
    "SGLANG_OPT_USE_TILELANG_MHC_POST": "False",
    "HCCL_SOCKET_IFNAME": NIC_NAME,
    "GLOO_SOCKET_IFNAME": NIC_NAME,
    "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": "1200",
    "SGLANG_DISAGGREGATION_WAITING_TIMEOUT": "1200",
    "TORCH_TRANSFER_TO_NPU": "1",
    "TORCHINDUCTOR_NPU_BACKEND": "ascendc",
}

# Prefill node environment variables, aligned with glm53_flash_1p1d.sh.
GLM_5_3_FLASH_PD_SEP_PREFILL_ENVS = {
    **GLM_5_3_FLASH_PD_SEP_COMMON_ENVS,
    "HCCL_BUFFSIZE": "1200",
    "DEEPEP_HCCL_BUFFSIZE": "1200",
    "DEEPEP_NORMAL_LONG_SEQ_ROUND": "128",
    "DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS": "1024",
    "DEEP_NORMAL_MODE_USE_INT8_QUANT": "1",
    "HCCL_IF_BASE_PORT": "61000",
}

# Decode node environment variables, aligned with glm53_flash_1p1d.sh.
GLM_5_3_FLASH_PD_SEP_DECODE_ENVS = {
    **GLM_5_3_FLASH_PD_SEP_COMMON_ENVS,
    "HCCL_BUFFSIZE": "512",
    "DEEPEP_HCCL_BUFFSIZE": "512",
    # Keep above NEXTN * BS.
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "32",
    "SGLANG_ENABLE_SPEC_V2": "1",
    "SGLANG_SPEC_ENABLE_OVERLAP_REFLOW": "1",
    "SGLANG_NPU_USE_MULTI_STREAM": "1",
    "TASK_QUEUE_ENABLE": "0",
    "HCCL_IF_BASE_PORT": "61010",
}

# NEXTN (MTP) speculative arguments shared by the prefill and decode nodes,
# aligned with glm53_flash_1p1d.sh. The MTP draft layer is W8A8_DYNAMIC in the
# checkpoint; do NOT set --speculative-draft-model-quantization unquant, the
# draft inherits --quantization modelslim by default.
GLM_5_3_FLASH_PD_SEP_SPECULATIVE_ARGS = [
    "--speculative-draft-model-path",
    GLM_5_3_FLASH_W8A8_MODEL_PATH,
    "--speculative-algorithm",
    "NEXTN",
    "--speculative-num-steps",
    5,
    "--speculative-eagle-topk",
    1,
    "--speculative-num-draft-tokens",
    6,
]

# Arguments shared by the prefill and decode nodes. --model-path,
# --disaggregation-bootstrap-port and --dist-init-addr are injected by the
# test harness.
GLM_5_3_FLASH_PD_SEP_COMMON_ARGS = [
    *GLM_5_3_FLASH_PD_SEP_SPECULATIVE_ARGS,
    "--quantization",
    "modelslim",
    "--kv-cache-dtype",
    "int8",
    "--indexer-kv-cache-dtype",
    "int8",
    "--device",
    "npu",
    "--disaggregation-transfer-backend",
    "mooncake",
    "--attention-backend",
    "ascend",
    "--trust-remote-code",
    "--disable-multimodal",
    "--served-model-name",
    "GLM-NEXT",
    "--nnodes",
    1,
    "--moe-a2a-backend",
    "deepep",
    "--load-balance-method",
    "round_robin",
    "--page-size",
    128,
    "--watchdog-timeout",
    9000,
    # Cap the served context at 400K. Requests longer than this are rejected
    # by the engine instead of growing the KV cache (and decode cost) without
    # bound.
    "--context-length",
    409600,
    # NPU DSA KPool widens the logical page to 512, so the mamba track
    # interval must be a multiple of 512 to land on the radix grid.
    "--mamba-track-interval",
    512,
    # The DeepSWE agent (mini-swe-agent) drives the model through OpenAI tool
    # calls; without these parsers the engines return plain text and the agent
    # gives up after three format errors. The perf case does not need them.
    # GLM-5.3 emits `<tool_call>name<arg_key>...` without the newline after the
    # name that the legacy `glm` (GLM-4.5/4.6) detector requires, so use the
    # GLM-4.7/5.x detector -- the same pairing as PythonChatTemplate GLM53_FLASH.
    "--tool-call-parser",
    "glm47",
    "--reasoning-parser",
    "glm45",
]

# Prefill uses tp=4 x pp=4 with attn-dp=2 on 16 cards, deepep normal mode.
GLM_5_3_FLASH_PD_SEP_PREFILL_ARGS = [
    *GLM_5_3_FLASH_PD_SEP_COMMON_ARGS,
    "--disaggregation-mode",
    "prefill",
    "--tp-size",
    4,
    "--pp-size",
    4,
    "--attn-dp-size",
    2,
    "--enable-dp-lm-head",
    "--deepep-mode",
    "normal",
    "--mem-fraction-static",
    0.78,
    "--max-running-requests",
    32,
    "--chunked-prefill-size",
    16384,
    "--max-prefill-tokens",
    16384,
    "--enable-hierarchical-cache",
    "--hicache-io-backend",
    "kernel_ascend",
    "--hicache-mem-layout",
    "page_first",
    "--hicache-write-policy",
    "write_through",
    "--hicache-ratio",
    1.5,
]

# Decode uses tp=16 x attn-dp=16 with deepep low_latency mode.
GLM_5_3_FLASH_PD_SEP_DECODE_ARGS = [
    *GLM_5_3_FLASH_PD_SEP_COMMON_ARGS,
    "--disaggregation-mode",
    "decode",
    "--disaggregation-decode-enable-radix-cache",
    "--tp-size",
    16,
    "--pp-size",
    1,
    "--attn-dp-size",
    16,
    "--deepep-mode",
    "low_latency",
    "--mem-fraction-static",
    0.85,
    "--max-running-requests",
    64,
    "--cuda-graph-max-bs-decode",
    16,
]

# The harness injects --no-tokenizer / --worker-urls /
# --stale-request-timeout-secs into the router command; the stale timeout
# mirrors --request-timeout-secs, as in glm53_flash_1p1d.sh. The script's
# --policy round_robin is a legacy-only policy now, and cache-aware routing
# rejects --no-tokenizer, so keep the default policy; with one prefill and one
# decode worker the choice does not affect routing anyway.
GLM_5_3_FLASH_PD_SEP_MODEL_CONFIG = {
    "model_path": GLM_5_3_FLASH_W8A8_MODEL_PATH,
    "prefill_args": GLM_5_3_FLASH_PD_SEP_PREFILL_ARGS,
    "decode_args": GLM_5_3_FLASH_PD_SEP_DECODE_ARGS,
    "prefill_envs": GLM_5_3_FLASH_PD_SEP_PREFILL_ENVS,
    "decode_envs": GLM_5_3_FLASH_PD_SEP_DECODE_ENVS,
    "router_args": [
        "--request-timeout-secs",
        7200,
        "--retry-max-attempts",
        1,
    ],
    "router_envs": {},
}

# DeepSWE is driven by evalscope's `deep_swe` adapter, whose agent harness
# (datacurve-pier) shells out to Docker. The ARM NPU pods that serve the model
# cannot run it (no Docker daemon, amd64-only task images), so
# TestNpuAccuracyMultiNodePdSepTestCaseBase delegates the evaluation to a
# short-lived amd64 pod (kubernetes.io/arch=amd64) that provides DinD. This
# case therefore only owns the deployment config plus the eval parameters.
DEEPSWE_DATASET_ARGS = {
    "deep_swe": {
        "extra_params": {
            "pier_agent_kwargs": {
                # LiteLLM builds "openai/<model>" and routes it to
                # OPENAI_BASE_URL (the router's /v1).
                "model_class": "litellm",
                "provider": "openai",
                # The agent samples through LiteLLM inside the trial, not
                # through evalscope's model wrapper, so set the sampling
                # parameters here (pier forwards them as
                # -c model.model_kwargs.<key>).
                "model_kwargs": {"temperature": 0.95, "top_p": 1.0},
            }
        }
    }
}


class TestNPUGLM5_3_FLASH_W8A8_1P1D_16P_DeepSWE(
    TestNpuAccuracyMultiNodePdSepTestCaseBase
):
    """DeepSWE accuracy for GLM-5.3-Flash W8A8 16p 1P1D PD-Sep."""

    model_config = None
    datasets = ["deep_swe"]
    dataset_args = DEEPSWE_DATASET_ARGS
    # Serial evaluation: agents share one deployment and the wall-clock budget
    # is fixed (6h), so parallelism would change the throughput each agent
    # sees. Measure accuracy one task at a time.
    eval_batch_size = 1
    # One 6h task per run (deployment + build + verifier lands around 7h),
    # which fits the multi-node "Run test" step (540 min). Four tasks in
    # series would take ~24h, so raise this only together with the step/job
    # timeout (and split across runs if needed).
    limit = 1
    # Per-request generation timeout forwarded to evalscope; 
    timeout = 7200
    max_retries = 1
    accuracy = 63.4

    @classmethod
    def setUpClass(cls):
        mooncake_envs = {
            **MOONCAKE_ENVS,
            "MC_TENT_CONF": write_memfabric_tent_conf(),
            "LD_LIBRARY_PATH": append_ld_library_path(
                ("memfabric_hybrid", "lib"), ("mooncake", None)
            ),
        }
        cls.model_config = {
            **GLM_5_3_FLASH_PD_SEP_MODEL_CONFIG,
            "prefill_args": list(GLM_5_3_FLASH_PD_SEP_PREFILL_ARGS),
            "decode_args": list(GLM_5_3_FLASH_PD_SEP_DECODE_ARGS),
            "prefill_envs": {
                **GLM_5_3_FLASH_PD_SEP_PREFILL_ENVS,
                **mooncake_envs,
            },
            "decode_envs": {
                **GLM_5_3_FLASH_PD_SEP_DECODE_ENVS,
                **mooncake_envs,
            },
        }
        super().setUpClass()

    def test_npu_glm_5_3_flash_w8a8_1p1d_16p_deepswe(self):
        """Run DeepSWE on the amd64 eval pod against this PD-Sep deployment."""
        self.run_accuracy()


if __name__ == "__main__":
    unittest.main()
