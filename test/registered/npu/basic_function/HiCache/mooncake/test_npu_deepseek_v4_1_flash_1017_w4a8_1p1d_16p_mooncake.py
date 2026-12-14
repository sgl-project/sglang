"""DeepSeek-V4.1-Flash-1017 W4A8 1P1D on Mooncake: L3 HiCache storage hit rate.

Converted from the ``deepseek_v4.1_flash.sh`` standalone deployment script.
Each pool is one 16-NPU node (TP16, attention DP8, DeepEP EP16), the prefill
pool runs the L2 host and L3 Mooncake HiCache store while the decode pool does
not, and both pools use Mooncake for the PD KV transfer. The shared-prefix
(GSP) bench sizes its working set above the device + host capacity so that
evictions are pushed to the store and read back, which is what the L2 host and
L3 storage hit-rate assertions measure.
"""

import json
import unittest

from sglang.test.ascend.e2e.test_npu_multi_node_utils import (
    NIC_NAME,
    get_mooncake_master_server_address,
)
from sglang.test.ascend.e2e.test_npu_performance_utils import (
    DEEPSEEK_V4_1_FLASH_1017_W4A8_MODEL_PATH,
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
    est_time=3600,
    suite="",
    nightly=True,
    disabled="mooncake testcase",
)

# Multi-node topology, read by run_npu_e2e_test.py with ast.literal_eval (the
# case is never imported on the CPU runner): 1P1D with one router node and 16
# NPUs per prefill/decode instance.
NPU_TEST_RESOURCE_INFO = {
    "prefill_decode_deployment": "separation",
    "prefill_size": 1,
    "decode_size": 1,
    "router_size": 1,
}

# DSV4.1-Flash flags shared by both pools, taken from the standalone script.
DEEPSEEK_V4_1_FLASH_W4A8_PD_SEP_COMMON_ENVS = {
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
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
    "SGLANG_DSV4_GRAPH_MAX_SEQ": "131072",
    "SGLANG_DEFAULT_THINKING": "1",
    "SGLANG_DSV4_REASONING_EFFORT": "max",
    "SGLANG_DSV4_NATIVE_ATTN": "0",
    "SGLANG_SHALLOW_FUSED_ROPE_FQ4": "0",
    "SGLANG_COMPRESSOR_PREFILL_USE_TRITON": "1",
    "SGLANG_COMPRESSOR_DECODE_USE_TRITON": "1",
    "SGLANG_RAGGED_VERIFY_MODE": "static",
    "SGLANG_DSPARK_NVLINK_VOCAB_GATHER": "0",
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "16",
    "TRANSFORMERS_VERBOSITY": "error",
    "HCCL_SOCKET_IFNAME": NIC_NAME,
    "GLOO_SOCKET_IFNAME": NIC_NAME,
    "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": "1800",
    "SGLANG_DISAGGREGATION_WAITING_TIMEOUT": "1800",
}

# Prefill envs: DeepEP buffer plus the L3 store client (MemFabric TENT over the
# NPU device path). The store endpoint travels in the extra-config JSON and
# MC_TENT_CONF, both built in setUpClass.
DEEPSEEK_V4_1_FLASH_W4A8_PD_SEP_PREFILL_ENVS = {
    **DEEPSEEK_V4_1_FLASH_W4A8_PD_SEP_COMMON_ENVS,
    "DEEPEP_HCCL_BUFFSIZE": "384",
    "SGLANG_ENABLE_WAR_BARRIER": "1",
    "SGLANG_FORCE_COARSE_WAR_BARRIER": "1",
    "MC_USE_TENT": "1",
    "MF_PROTOCOL": "device_sdma",
    "MF_STORE_PROTOCOL": "device_sdma",
    "MF_TRANSFER_TIMEOUT": "10000",
    "ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE": "true",
    "SGLANG_HICACHE_MOONCAKE_REUSE_TE": "0",
}

# Decode envs: only the Mooncake PD transfer runs here; the L3 store envs stay
# on the prefill pool.
DEEPSEEK_V4_1_FLASH_W4A8_PD_SEP_DECODE_ENVS = {
    **DEEPSEEK_V4_1_FLASH_W4A8_PD_SEP_COMMON_ENVS,
    "DEEPEP_HCCL_BUFFSIZE": "256",
    "MC_USE_TENT": "1",
    "MF_PROTOCOL": "device_sdma",
    "MF_TRANSFER_TIMEOUT": "10000",
    "ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE": "true",
}

DEEPSEEK_V4_1_FLASH_W4A8_DSPARK_ARGS = [
    "--speculative-algorithm",
    "DSPARK",
    "--speculative-draft-model-path",
    DEEPSEEK_V4_1_FLASH_1017_W4A8_MODEL_PATH,
    "--speculative-draft-model-quantization",
    "modelslim",
    "--speculative-dspark-block-size",
    3,
]

DEEPSEEK_V4_1_FLASH_W4A8_MODEL_OVERRIDE = (
    '{"architectures": ["DeepseekV4ForCausalLM"], "quantization_config": null}'
)

DEEPSEEK_V4_1_FLASH_W4A8_PD_SEP_PREFILL_ARGS = [
    "--page-size",
    128,
    "--tp-size",
    16,
    "--attn-dp-size",
    8,
    "--enable-dp-lm-head",
    "--load-balance-method",
    "round_robin",
    "--disaggregation-mode",
    "prefill",
    "--disaggregation-transfer-backend",
    "mooncake",
    "--trust-remote-code",
    "--attention-backend",
    "dsv4",
    "--device",
    "npu",
    "--watchdog-timeout",
    9000,
    "--max-running-requests",
    16,
    "--mem-fraction-static",
    0.90,
    "--kv-cache-dtype",
    "auto",
    "--max-prefill-tokens",
    131072,
    "--chunked-prefill-size",
    8192,
    "--moe-a2a-backend",
    "deepep",
    "--deepep-mode",
    "auto",
    "--disable-prefill-cuda-graph",
    "--enable-metrics",
    "--language-model-only",
    "--json-model-override-args",
    DEEPSEEK_V4_1_FLASH_W4A8_MODEL_OVERRIDE,
    "--tokenizer-worker-num",
    16,
    # L2 (host) HiCache plus the L3 Mooncake store.
    "--enable-hierarchical-cache",
    "--hicache-ratio",
    2,
    "--hicache-io-backend",
    "kernel_ascend",
    "--hicache-mem-layout",
    "page_first",
    "--hicache-write-policy",
    "write_through",
    "--hicache-storage-prefetch-policy",
    "wait_complete",
    "--hicache-storage-backend",
    "mooncake",
    "--enable-cache-report",
    # Test-only pool cap: with the 2x host ratio from the script the device +
    # host pool would otherwise swallow the whole bench working set and the L3
    # store would never see an eviction. 64k device tokens + 128k host tokens
    # (192k together) is small enough that the shared-prefix set overflows into
    # the store.
    "--max-total-tokens",
    65536,
    *DEEPSEEK_V4_1_FLASH_W4A8_DSPARK_ARGS,
]

DEEPSEEK_V4_1_FLASH_W4A8_PD_SEP_DECODE_ARGS = [
    "--tp-size",
    16,
    "--attn-dp-size",
    8,
    "--enable-dp-lm-head",
    "--load-balance-method",
    "round_robin",
    "--disaggregation-mode",
    "decode",
    "--disaggregation-transfer-backend",
    "mooncake",
    "--trust-remote-code",
    "--attention-backend",
    "dsv4",
    "--device",
    "npu",
    "--watchdog-timeout",
    9000,
    "--max-running-requests",
    32,
    "--mem-fraction-static",
    0.85,
    "--moe-a2a-backend",
    "deepep",
    "--deepep-mode",
    "low_latency",
    "--cuda-graph-bs-decode",
    1,
    2,
    4,
    8,
    10,
    12,
    "--enable-metrics",
    "--language-model-only",
    "--json-model-override-args",
    DEEPSEEK_V4_1_FLASH_W4A8_MODEL_OVERRIDE,
    "--tokenizer-worker-num",
    8,
    *DEEPSEEK_V4_1_FLASH_W4A8_DSPARK_ARGS,
]


class TestNPUDeepSeekV4_1Flash1017W4A8PDSepMooncake(
    BasicDecodeCorrectnessMixin, TestNpuPerfMultiNodePdSepTestCaseBase
):
    """Serve DSV4.1-Flash-1017 W4A8 1P1D; check the L2 host and L3 hit rates."""

    # L2 host and L3 storage traffic must both be non-zero: the bench working
    # set overflows the device pool, so evictions land in the host tier first
    # and the overflow beyond device + host is read back from the Mooncake
    # store.
    min_hit_rate_pcts = {"host": 0, "storage": 0}
    # 16 groups x 3 prompts; every request must succeed because a dropped one
    # would make the hit-rate accounting meaningless.
    expected_successful_requests = 48

    @classmethod
    def setUpClass(cls):
        # Only the prefill node runs the L3 store client. The store config is
        # one JSON passed through --hicache-storage-backend-extra-config (once
        # it carries master_server_address the client ignores the MOONCAKE_*
        # env vars). The master runs on the first prefill pod, which
        # get_mooncake_master_server_address resolves from the ConfigMap.
        l3_config = json.dumps(
            {
                "master_server_address": get_mooncake_master_server_address(),
                "metadata_server": "P2PHANDSHAKE",
                "protocol": "ascend",
                "global_segment_size": "8gb",
                "local_hostname": resolve_local_ip(),
                "extra_backend_tag": "pd-1p1d-dsv41-flash-1017-w4a8",
            }
        )
        # The Mooncake disaggregation transfer backend runs on both the prefill
        # and the decode node, so both get the TENT config and the
        # memfabric/mooncake library path of this pod.
        mooncake_envs = {
            "MC_TENT_CONF": write_memfabric_tent_conf(),
            "LD_LIBRARY_PATH": append_ld_library_path(
                ("memfabric_hybrid", "lib"), ("mooncake", None)
            ),
        }
        cls.model_config = {
            "model_path": DEEPSEEK_V4_1_FLASH_1017_W4A8_MODEL_PATH,
            "prefill_args": [
                *DEEPSEEK_V4_1_FLASH_W4A8_PD_SEP_PREFILL_ARGS,
                "--hicache-storage-backend-extra-config",
                l3_config,
            ],
            "decode_args": list(DEEPSEEK_V4_1_FLASH_W4A8_PD_SEP_DECODE_ARGS),
            "prefill_envs": {
                **DEEPSEEK_V4_1_FLASH_W4A8_PD_SEP_PREFILL_ENVS,
                **mooncake_envs,
            },
            "decode_envs": {
                **DEEPSEEK_V4_1_FLASH_W4A8_PD_SEP_DECODE_ENVS,
                **mooncake_envs,
            },
            "router_args": [],
            "router_envs": {},
        }
        super().setUpClass()

    def test_npu_deepseek_v4_1_flash_1017_w4a8_1p1d_l3_storage_hit_rate(self):
        """Run a GSP bench above device + host; assert L2 host and L3 reuse."""
        # 16 groups x ~16k prefix = ~257k unique prefix tokens against the
        # 64k-token device pool and its 2x host pool (192k tokens together),
        # so the last groups evict the first ones to the Mooncake store and
        # their remaining prompts are served back from L3.
        metrics = run_bench_server_traffic(
            host=self.host,
            port=self.port,
            model_path=self.model_config.get("model_path"),
            dataset_name="generated-shared-prefix",
            num_prompts=self.expected_successful_requests,
            input_len=16384,
            output_len=32,
            max_concurrency=4,
            gsp_num_groups=16,
            gsp_prompts_per_group=3,
            repeat_rate=0.98,
            seed=11,
            warmup_requests=2,
            cache_report=True,
        )
        assert_metrics(self, metrics)


if __name__ == "__main__":
    unittest.main()
