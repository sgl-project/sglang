import importlib.util
import json
import unittest

from sglang.test.ascend.e2e.test_npu_multi_node_utils import (
    NIC_NAME,
    get_mooncake_master_server_address,
)
from sglang.test.ascend.e2e.test_npu_performance_utils import (
    AISBENCHMARK,
    AISBENCHMARK_DATASET_GSM8K,
    GLM_5_3_FLASH_W8A8_MODEL_PATH,
    TestNpuPerfMultiNodePdSepTestCaseBase,
)
from sglang.test.ascend.test_ascend_utils import (
    append_ld_library_path,
    resolve_local_ip,
    write_memfabric_tent_conf,
)
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(
    est_time=5400,
    suite="",
    nightly=True,
    disabled="performance testcase",
)

MOONCAKE_INSTALLED = importlib.util.find_spec("mooncake") is not None
DISAGGREGATION_TRANSFER_BACKEND = "mooncake" if MOONCAKE_INSTALLED else "ascend"

# Mooncake + TENT + MemFabric, only used when the Mooncake package is present.
MOONCAKE_ENVS = {
    "MC_USE_TENT": "1",
    "MF_PROTOCOL": "device_sdma",
    "MF_TRANSFER_TIMEOUT": "10000",
    "ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE": "true",
}

# Common environment variables for GLM-5.3-Flash PD-Sep 128k1k deployment,
# aligned with the "performance-optimal" launch script of the Wiki
# "GLM5.3-FLASH-1P1D" page.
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

GLM_5_3_FLASH_PD_SEP_PREFILL_ENVS = {
    **GLM_5_3_FLASH_PD_SEP_COMMON_ENVS,
    "HCCL_BUFFSIZE": "1200",
    "DEEPEP_HCCL_BUFFSIZE": "1200",
    "DEEPEP_NORMAL_LONG_SEQ_ROUND": "128",
    "DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS": "1024",
    "DEEP_NORMAL_MODE_USE_INT8_QUANT": "1",
    "HCCL_IF_BASE_PORT": "61000",
    # Only the prefill node runs the L3 store client: MemFabric TENT over the
    # NPU device path, with its own transfer engine so it stays independent of
    # the PD Mooncake TE.
    "MF_STORE_PROTOCOL": "device_sdma",
    "SGLANG_HICACHE_MOONCAKE_REUSE_TE": "0",
}

GLM_5_3_FLASH_PD_SEP_DECODE_ENVS = {
    **GLM_5_3_FLASH_PD_SEP_COMMON_ENVS,
    "HCCL_BUFFSIZE": "512",
    "DEEPEP_HCCL_BUFFSIZE": "512",
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "32",
    "SGLANG_ENABLE_SPEC_V2": "1",
    "SGLANG_SPEC_ENABLE_OVERLAP_REFLOW": "1",
    "SGLANG_NPU_USE_MULTI_STREAM": "1",
    "TASK_QUEUE_ENABLE": "0",
    "HCCL_IF_BASE_PORT": "61010",
}

# NEXTN (MTP) speculative arguments shared by the prefill and decode nodes,
# aligned with the "performance-optimal" launch script of the Wiki
# "GLM5.3-FLASH-1P1D" page. The MTP draft layer is W8A8_DYNAMIC in the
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
    DISAGGREGATION_TRANSFER_BACKEND,
    "--attention-backend",
    "ascend",
    "--trust-remote-code",
    "--disable-multimodal",
    "--served-model-name",
    "GLM-NEXT",
    "--nnodes",
    1,
    "--moe-a2a-backend",
    "ascend_ops",
    "--moe-ascend-ops-config",
    '{"prefill": "alltoallv", "decode": "low_latency"}',
    "--load-balance-method",
    "round_robin",
    "--page-size",
    128,
    "--watchdog-timeout",
    9000,
    # NPU DSA KPool widens the logical page to 512, so the mamba track
    # interval must be a multiple of 512 to land on the radix grid.
    "--mamba-track-interval",
    512,
]

# Prefill uses tp=4 x pp=4 with attn-dp=2 on 16 cards, and ascend_ops
# alltoallv mode.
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

# Decode uses tp=16 x attn-dp=16 with ascend_ops low_latency mode.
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
    "--mem-fraction-static",
    0.85,
    "--max-running-requests",
    64,
    "--cuda-graph-max-bs-decode",
    16,
]

# The harness injects --no-tokenizer / --worker-urls /
# --stale-request-timeout-secs into the router command; the stale timeout
# mirrors --request-timeout-secs, as in the Wiki router command.
GLM_5_3_FLASH_PD_SEP_MODEL_CONFIG = {
    "model_path": GLM_5_3_FLASH_W8A8_MODEL_PATH,
    "prefill_args": GLM_5_3_FLASH_PD_SEP_PREFILL_ARGS,
    "decode_args": GLM_5_3_FLASH_PD_SEP_DECODE_ARGS,
    "prefill_envs": GLM_5_3_FLASH_PD_SEP_PREFILL_ENVS,
    "decode_envs": GLM_5_3_FLASH_PD_SEP_DECODE_ENVS,
    "router_args": [
        "--policy",
        "round_robin",
        "--request-timeout-secs",
        7200,
        "--retry-max-attempts",
        1,
    ],
    "router_envs": {},
}


class TestNPUGLM5_3_FLASH_W8A8_1P1D_16P_In128k_Out1k_Prefix100_20ms(
    TestNpuPerfMultiNodePdSepTestCaseBase
):
    """Test NPU performance for GLM-5.3-Flash-w8a8 PD separation 1p1d 16p in128k out1k prefix100"""

    model_config = GLM_5_3_FLASH_PD_SEP_MODEL_CONFIG
    benchmark_tool = AISBENCHMARK
    dataset_type = AISBENCHMARK_DATASET_GSM8K
    dataset_path = None
    max_concurrency = 16
    num_prompts = 64
    input_len = 131072
    output_len = 1024
    request_rate = 3
    repeat_rate = 1.0
    prefix_num = 1
    dp = 16
    tpot = 20

    @classmethod
    def setUpClass(cls):
        common_envs = dict(GLM_5_3_FLASH_PD_SEP_COMMON_ENVS)
        l3_prefill_args = []
        if MOONCAKE_INSTALLED:
            common_envs.update(MOONCAKE_ENVS)
            common_envs["MC_TENT_CONF"] = write_memfabric_tent_conf()
            common_envs["LD_LIBRARY_PATH"] = append_ld_library_path(
                ("memfabric_hybrid", "lib"), ("mooncake", None)
            )
            # L3 store client on the prefill node: the endpoint travels in the
            # extra-config JSON, and each TP rank contributes
            # global_segment_size / tp, so the total pool is global_segment_size.
            l3_config = json.dumps(
                {
                    "master_server_address": get_mooncake_master_server_address(),
                    "master_metrics_port": 9003,
                    "metadata_server": "P2PHANDSHAKE",
                    "protocol": "ascend",
                    "global_segment_size": "16gb",
                    "local_hostname": resolve_local_ip(),
                    "extra_backend_tag": "GLM-NEXT-L3",
                }
            )
            l3_prefill_args = [
                "--hicache-storage-backend",
                "mooncake",
                "--hicache-storage-prefetch-policy",
                "wait_complete",
                "--hicache-storage-backend-extra-config",
                l3_config,
            ]
        cls.model_config = {
            **GLM_5_3_FLASH_PD_SEP_MODEL_CONFIG,
            "prefill_args": [
                *GLM_5_3_FLASH_PD_SEP_PREFILL_ARGS,
                *l3_prefill_args,
            ],
            "decode_args": list(GLM_5_3_FLASH_PD_SEP_DECODE_ARGS),
            "prefill_envs": {
                **common_envs,
                **GLM_5_3_FLASH_PD_SEP_PREFILL_ENVS,
            },
            "decode_envs": {
                **common_envs,
                **GLM_5_3_FLASH_PD_SEP_DECODE_ENVS,
            },
        }
        super().setUpClass()

    def test_npu_glm_5_3_flash_w8a8_1p1d_16p_in128k_out1k_prefix100_20ms(self):
        """Run NPU performance test for GLM-5.3-Flash-w8a8 PD separation 1p1d 16p"""
        self.run_throughput()


if __name__ == "__main__":
    unittest.main()
