import json
import unittest

from sglang.test.ascend.e2e.test_npu_multi_node_utils import (
    NIC_NAME,
    get_mooncake_master_server_address,
)
from sglang.test.ascend.e2e.test_npu_performance_utils import (
    GLM_5_3_FLASH_W8A8_MODEL_PATH,
    TestNpuPerfMultiNodePdSepTestCaseBase,
    assert_metrics,
    run_bench_server_traffic,
)
from sglang.test.ascend.test_ascend_utils import (
    append_ld_library_path,
    resolve_local_ip,
    write_memfabric_tent_conf,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.kits.basic_decode_correctness_kit import BasicDecodeCorrectnessMixin

register_npu_ci(
    est_time=4800,
    suite="",
    nightly=True,
    disabled="accuracy testcase",
)

# Multi-node topology, read by run_npu_e2e_test.py with ast.literal_eval (the
# case is never imported on the CPU runner): 1P1D with 16 NPUs per side and one
# router node.
NPU_TEST_RESOURCE_INFO = {
    "prefill_decode_deployment": "separation",
    "prefill_size": 1,
    "decode_size": 1,
    "router_size": 1,
}

# Mooncake + TENT + MemFabric transport for the PD KV transfer, used on both
# the prefill and the decode node.
MOONCAKE_ENVS = {
    "MC_USE_TENT": "1",
    "MF_PROTOCOL": "device_sdma",
    "MF_TRANSFER_TIMEOUT": "10000",
    "ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE": "true",
}

# Common environment variables for GLM-5.3-Flash PD-Sep deployment, aligned
# with the accuracy case (Wiki launch script GLM5.3-FLASH-1P1D).
GLM_5_3_FLASH_PD_SEP_COMMON_ENVS = {
    "SGLANG_SET_CPU_AFFINITY": "1",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "STREAMS_PER_DEVICE": "32",
    "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1",
    "SGLANG_ENABLE_JIT_DEEPGEMM": "False",
    "SGLANG_OPT_DEEPGEMM_HC_PRENORM": "False",
    "SGLANG_OPT_USE_TILELANG_MHC_PRE": "False",
    "SGLANG_OPT_USE_TILELANG_MHC_POST": "False",
    "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": "1200",
    "SGLANG_DISAGGREGATION_WAITING_TIMEOUT": "1200",
    "HCCL_SOCKET_IFNAME": NIC_NAME,
    "GLOO_SOCKET_IFNAME": NIC_NAME,
    # torch_npu 26.2.0: the default triton Inductor backend crashes on the first
    # @torch.compile (get_gpu_type.cache_clear()); ascendc skips that patch.
    "TORCH_TRANSFER_TO_NPU": "1",
    "TORCHINDUCTOR_NPU_BACKEND": "ascendc",
}

# Prefill node environment variables.
GLM_5_3_FLASH_PD_SEP_PREFILL_ENVS = {
    **GLM_5_3_FLASH_PD_SEP_COMMON_ENVS,
    "HCCL_BUFFSIZE": "1200",
    "DEEPEP_HCCL_BUFFSIZE": "1200",
    "DEEPEP_NORMAL_LONG_SEQ_ROUND": "128",
    "DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS": "1024",
    "DEEP_NORMAL_MODE_USE_INT8_QUANT": "1",
    "HCCL_IF_BASE_PORT": "61000",
    # L3 store client: MemFabric TENT transport over the NPU device path. The
    # store endpoint travels in the extra-config JSON and MC_TENT_CONF, both
    # built in setUpClass.
    "MF_STORE_PROTOCOL": "device_sdma",
    # Keep the storage engine independent of the PD Mooncake transfer engine.
    "SGLANG_HICACHE_MOONCAKE_REUSE_TE": "0",
}

# Decode node environment variables.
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

# NEXTN (MTP) speculative arguments shared by the prefill and decode nodes. The
# MTP draft layer is W8A8_DYNAMIC in the checkpoint; do NOT set
# --speculative-draft-model-quantization unquant, the draft inherits
# --quantization modelslim by default.
GLM_5_3_FLASH_PD_SEP_SPECULATIVE_ARGS = [
    "--speculative-draft-model-path",
    GLM_5_3_FLASH_W8A8_MODEL_PATH,
    "--speculative-algorithm",
    "NEXTN",
    "--speculative-num-steps",
    4,
    "--speculative-eagle-topk",
    1,
    "--speculative-num-draft-tokens",
    5,
]

# Prefill node launch arguments, aligned with the accuracy case.
GLM_5_3_FLASH_PD_SEP_PREFILL_ARGS = [
    "--quantization",
    "modelslim",
    "--kv-cache-dtype",
    "int8",
    "--indexer-kv-cache-dtype",
    "int8",
    "--device",
    "npu",
    "--disaggregation-mode",
    "prefill",
    "--disaggregation-transfer-backend",
    "mooncake",
    "--attention-backend",
    "ascend",
    "--trust-remote-code",
    "--enable-multimodal",
    "--served-model-name",
    "GLM-NEXT",
    "--tp-size",
    16,
    "--pp-size",
    1,
    "--nnodes",
    1,
    "--moe-a2a-backend",
    "ascend_ops",
    "--moe-ascend-ops-config",
    '{"prefill": "alltoallv", "decode": "low_latency"}',
    "--load-balance-method",
    "round_robin",
    "--mem-fraction-static",
    0.78,
    "--page-size",
    128,
    "--max-running-requests",
    32,
    "--chunked-prefill-size",
    16384,
    "--max-prefill-tokens",
    16384,
    "--watchdog-timeout",
    9000,
    # NPU DSA KPool widens the logical page to 512, so the mamba track
    # interval must be a multiple of 512 to land on the radix grid.
    "--mamba-track-interval",
    512,
    "--enable-hierarchical-cache",
    "--hicache-io-backend",
    "kernel_ascend",
    "--hicache-ratio",
    1.2,
    "--hicache-write-policy",
    "write_through",
    "--hicache-mem-layout",
    "page_first",
    "--hicache-storage-prefetch-policy",
    "wait_complete",
    "--hicache-storage-backend",
    "mooncake",
    "--enable-cache-report",
    *GLM_5_3_FLASH_PD_SEP_SPECULATIVE_ARGS,
]

# Decode node launch arguments, aligned with the accuracy case.
GLM_5_3_FLASH_PD_SEP_DECODE_ARGS = [
    "--quantization",
    "modelslim",
    "--kv-cache-dtype",
    "int8",
    "--indexer-kv-cache-dtype",
    "int8",
    "--device",
    "npu",
    "--disaggregation-mode",
    "decode",
    "--disaggregation-transfer-backend",
    "mooncake",
    "--disaggregation-decode-enable-radix-cache",
    "--attention-backend",
    "ascend",
    "--trust-remote-code",
    "--enable-multimodal",
    "--served-model-name",
    "GLM-NEXT",
    "--tp-size",
    16,
    "--pp-size",
    1,
    "--attn-dp-size",
    16,
    "--nnodes",
    1,
    "--moe-a2a-backend",
    "ascend_ops",
    "--moe-ascend-ops-config",
    '{"prefill": "alltoallv", "decode": "low_latency"}',
    "--load-balance-method",
    "round_robin",
    "--mem-fraction-static",
    0.80,
    "--page-size",
    128,
    "--max-running-requests",
    64,
    "--cuda-graph-bs-decode",
    1,
    2,
    3,
    4,
    "--watchdog-timeout",
    9000,
    # NPU DSA KPool widens the logical page to 512, so the mamba track
    # interval must be a multiple of 512 to land on the radix grid.
    "--mamba-track-interval",
    512,
    # The decode node owns the OpenAI response, so the per-tier cached-token
    # split has to be enabled here as well for the cache report.
    "--enable-cache-report",
    *GLM_5_3_FLASH_PD_SEP_SPECULATIVE_ARGS,
]


# 1P1D PD separation, prefill tp16 + HiCache L2 host and L3 Mooncake store,
# decode tp16/dp16 with NEXTN speculative decoding, GLM-5.3-Flash-w8a8.
# MoE A2A backend: ascend_ops (prefill=alltoallv, decode=low_latency) on both P and D.
class TestNPUGLM5_3_FLASH_W8A8_1P1D_16P_HICACHE_HIT_RATE(
    BasicDecodeCorrectnessMixin, TestNpuPerfMultiNodePdSepTestCaseBase
):
    """Serve GLM-5.3-Flash-w8a8 with PD separation and L3 Mooncake; check the hit
    rates and run the shared basic-decode sanity probes."""

    # L2 host and L3 storage traffic must both be non-zero in the hit-rate test.
    min_hit_rate_pcts = {"host": 0, "storage": 0}
    # 3 groups x 32 prompts share a 28800-token system prompt plus a 3200-token
    # question; every request must succeed because a dropped one would make the
    # hit-rate accounting meaningless.
    gsp_num_groups = 3
    gsp_prompts_per_group = 32
    expected_successful_requests = gsp_num_groups * gsp_prompts_per_group

    @classmethod
    def setUpClass(cls):
        # Only the prefill node runs the L3 store client; the decode node has no
        # storage backend. The Mooncake store config is one JSON passed through
        # --hicache-storage-backend-extra-config (once it carries
        # master_server_address the client ignores the MOONCAKE_* env vars).
        # The master runs on the first prefill pod, not necessarily this one;
        # every TP rank contributes global_segment_size / tp_size of its own host
        # memory, so the value below budgets the whole pool (2gb per rank).
        l3_config = json.dumps(
            {
                "master_server_address": get_mooncake_master_server_address(),
                "metadata_server": "P2PHANDSHAKE",
                "protocol": "ascend",
                "global_segment_size": "32gb",
                "local_hostname": resolve_local_ip(),
                "extra_backend_tag": "pd-1p1d-glm5.3-flash-w8a8",
            }
        )
        # The Mooncake disaggregation transfer backend runs on both the prefill
        # and the decode node, so both get the TENT config and the
        # memfabric/mooncake library path of this pod.
        mooncake_envs = {
            **MOONCAKE_ENVS,
            "MC_TENT_CONF": write_memfabric_tent_conf(),
            "LD_LIBRARY_PATH": append_ld_library_path(
                ("memfabric_hybrid", "lib"), ("mooncake", None)
            ),
        }
        cls.model_config = {
            "model_path": GLM_5_3_FLASH_W8A8_MODEL_PATH,
            "prefill_args": [
                *GLM_5_3_FLASH_PD_SEP_PREFILL_ARGS,
                # Cap the device KV pool so the 32k-token GSP workload overflows
                # L1 and exercises the L2 host tier. The 1.2x host pool (about
                # 78k tokens) plus the device pool cover ~144k tokens, while the
                # three prefixes and the 32-deep in-flight set keep evicting past
                # L2, so the overflow reaches the L3 store.
                "--max-total-tokens",
                65536,
                "--hicache-storage-backend-extra-config",
                l3_config,
            ],
            "decode_args": list(GLM_5_3_FLASH_PD_SEP_DECODE_ARGS),
            "prefill_envs": {
                **GLM_5_3_FLASH_PD_SEP_PREFILL_ENVS,
                **mooncake_envs,
            },
            "decode_envs": {
                **GLM_5_3_FLASH_PD_SEP_DECODE_ENVS,
                **mooncake_envs,
            },
            "router_args": [
                # The router's default (reorg) routing only accepts round_robin
                # under --chat-routing legacy, and the harness always passes
                # --no-tokenizer, which rules out cache_aware.
                "--policy",
                "power_of_two",
                "--request-timeout-secs",
                7200,
                "--disable-circuit-breaker",
            ],
            "router_envs": {},
        }
        super().setUpClass()

    def test_npu_glm_5_3_flash_w8a8_1p1d_16p_l2_l3_hit_rate(self):
        """Run the 32k GSP bench; assert_metrics checks the host and storage hit rates"""

        metrics = run_bench_server_traffic(
            host=self.host,
            port=self.port,
            model_path=self.model_config.get("model_path"),
            dataset_name="generated-shared-prefix",
            input_len=32000,
            output_len=1024,
            max_concurrency=32,
            gsp_num_groups=self.gsp_num_groups,
            gsp_prompts_per_group=self.gsp_prompts_per_group,
            seed=100,
            warmup_requests=16,
            cache_report=True,
        )
        assert_metrics(self, metrics)


if __name__ == "__main__":
    unittest.main()
