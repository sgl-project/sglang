import json
import unittest

from sglang.test.ascend.e2e.test_npu_accuracy_utils import (
    TestNpuAccuracyMultiNodePdSepTestCaseBase,
)
from sglang.test.ascend.e2e.test_npu_multi_node_utils import (
    NIC_NAME,
    get_mooncake_master_server_address,
)
from sglang.test.ascend.e2e.test_npu_performance_utils import (
    GLM_5_3_W8A8_MODEL_PATH,
    assert_metrics,
    run_bench_serving,
)
from sglang.test.ascend.test_ascend_utils import (
    append_ld_library_path,
    resolve_local_ip,
    write_memfabric_tent_conf,
)
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(
    est_time=4800,
    suite="",
    nightly=True,
    disabled="accuracy testcase",
)

# Multi-node topology, read by run_npu_e2e_test.py with ast.literal_eval (the
# case is never imported on the CPU runner): 1P1D with two nodes (16 NPUs) per
# side and one router node.
NPU_TEST_RESOURCE_INFO = {
    "prefill_decode_deployment": "separation",
    "prefill_size": 2,
    "decode_size": 2,
    "router_size": 1,
}

GLM_5_3_PCP_PD_SEP_PREFILL_ENVS = {
    "SGLANG_SET_CPU_AFFINITY": "1",
    "TRANSFORMERS_VERBOSITY": "error",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "STREAMS_PER_DEVICE": "32",
    "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": "1200",
    "SGLANG_DISAGGREGATION_WAITING_TIMEOUT": "1200",
    # "SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER": "1",
    "DEEP_NORMAL_MODE_USE_INT8_QUANT": "1",
    "TASK_QUEUE_ENABLE": "2",
    "ENABLE_PROFILING": "0",
    # "DEEPEP_HCCL_BUFFSIZE": "2500",
    "SGLANG_PP_LAYER_PARTITION": "18,20,24,16",
    # "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "128",
    # "SGLANG_ENABLE_SPEC_V2": "1",
    # "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1",
    "SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK": "0",
    # "SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX": "1",
    "HCCL_SOCKET_IFNAME": NIC_NAME,
    "GLOO_SOCKET_IFNAME": NIC_NAME,
    # The 32 prefill ranks finish Mooncake store setup minutes apart; the
    # HiCache sync groups are built over a world HCCL domain right after, so
    # the default 120s connect timeout would expire on the early ranks.
    "HCCL_CONNECT_TIMEOUT": "1800",
    "HCCL_EXEC_TIMEOUT": "1800",
    # PD KV transfer and L3 store client both use MemFabric TENT over the NPU
    # device path. The store endpoint travels in the extra-config JSON and
    # MC_TENT_CONF, both built in setUpClass.
    "MC_USE_TENT": "1",
    "MF_PROTOCOL": "device_sdma",
    "MF_STORE_PROTOCOL": "device_sdma",
    "MF_TRANSFER_TIMEOUT": "10000",
    "ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE": "true",
    "SGLANG_HICACHE_MOONCAKE_REUSE_TE": "0",
}

GLM_5_3_PCP_PD_SEP_DECODE_ENVS = {
    "SGLANG_SET_CPU_AFFINITY": "1",
    "TRANSFORMERS_VERBOSITY": "error",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "STREAMS_PER_DEVICE": "32",
    "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": "1200",
    "SGLANG_DISAGGREGATION_WAITING_TIMEOUT": "1200",
    # "SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER": "1",
    # "SGLANG_SPEC_ENABLE_OVERLAP_REFLOW": "1",
    "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1",
    "SGLANG_ENABLE_SPEC_V2": "1",
    # "DEEPEP_HCCL_BUFFSIZE": "1600",
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "16",
    "TASK_QUEUE_ENABLE": "0",
    # "SGLANG_NPU_USE_MULTI_STREAM": "1",
    "HCCL_SOCKET_IFNAME": NIC_NAME,
    "GLOO_SOCKET_IFNAME": NIC_NAME,
    # Decode also speaks TENT for the Mooncake PD transfer.
    "MC_USE_TENT": "1",
    "MF_PROTOCOL": "device_sdma",
    "MF_TRANSFER_TIMEOUT": "10000",
    "ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE": "true",
}

GLM_5_3_PCP_PD_SEP_PREFILL_ARGS = [
    "--disaggregation-mode",
    "prefill",
    "--nnodes",
    2,
    "--tp-size",
    8,
    "--attn-cp-size",
    8,
    "--enable-prefill-cp",
    "--cp-strategy",
    "interleave",
    "--mem-fraction-static",
    0.88,
    "--attention-backend",
    "ascend",
    "--device",
    "npu",
    "--quantization",
    "modelslim",
    "--disaggregation-transfer-backend",
    "mooncake",
    "--max-running-requests",
    64,
    "--served-model-name",
    "glm-5.3-w8a8",
    "--reasoning-parser",
    "glm45",
    "--tool-call-parser",
    "glm47",
    "--enable-metrics",
    "--chunked-prefill-size",
    8192,
    "--max-prefill-tokens",
    65536,
    "--context-length",
    220000,
    "--moe-a2a-backend",
    "ascend_ops",
    "--moe-ascend-ops-config",
    '{"prefill": "alltoallv", "decode": "low_latency"}',
    "--disable-shared-experts-fusion",
    "--disable-decode-cuda-graph",
    "--disable-prefill-cuda-graph",
    "--dtype",
    "bfloat16",
    "--enable-dp-lm-head",
    "--moe-dense-tp",
    1,
    "--pp-size",
    4,
    "--speculative-algorithm",
    "NEXTN",
    "--speculative-num-steps",
    3,
    "--speculative-eagle-topk",
    1,
    "--speculative-num-draft-tokens",
    4,
    "--enable-hierarchical-cache",
    "--hicache-io-backend",
    "kernel_ascend",
    # Ratio-based sizing keeps the L2 host pool proportional to the device pool.
    # A fixed --hicache-size 80 allocated ~88 GB per PP2 rank, which exhausted
    # the host huge pages and made the Mooncake store's HalMemCreate fall back
    # to 2MB pages (12+ minutes per rank, or a hard hang).
    "--hicache-ratio",
    1.2,
    # L3 storage tier on top of the L2 host pool. MLA on NPU maps page_first
    # to page_first_kv_split, which the Mooncake backend's get_page_buffer_meta
    # supports (layer_first_kv_split does not).
    "--hicache-mem-layout",
    "page_first",
    "--hicache-write-policy",
    "write_through",
    "--hicache-storage-prefetch-policy",
    "wait_complete",
    "--hicache-storage-backend",
    "mooncake",
    "--enable-cache-report",
    # Store setup blocks a scheduler for minutes; the 300s default would keep
    # dumping thread stacks instead of letting startup finish.
    "--watchdog-timeout",
    9000,
    # EPLB is disabled for now: the community build rejects EPLB when pp-size > 1,
    # and the prefill side runs pp-size=4. Restore this block once that conflict is resolved.
    # "--enable-eplb",
    # "--expert-distribution-recorder-mode",
    # "stat",
    # "--ep-num-redundant-experts",
    # 16,
    # "--eplb-rebalance-num-iterations",
    # 100000,
    # "--expert-distribution-recorder-buffer-size",
    # 50,
]

GLM_5_3_PCP_PD_SEP_DECODE_ARGS = [
    "--disaggregation-mode",
    "decode",
    "--nnodes",
    2,
    "--tp-size",
    32,
    "--attn-dp-size",
    8,
    "--ep-size",
    32,
    "--mem-fraction-static",
    0.88,
    "--max-running-requests",
    48,
    "--attention-backend",
    "ascend",
    "--device",
    "npu",
    "--quantization",
    "modelslim",
    "--served-model-name",
    "glm-5.3-w8a8",
    "--reasoning-parser",
    "glm45",
    "--tool-call-parser",
    "glm47",
    "--enable-metrics",
    "--moe-a2a-backend",
    "ascend_ops",
    "--moe-ascend-ops-config",
    '{"prefill": "alltoallv", "decode": "low_latency"}',
    "--cuda-graph-max-bs-decode",
    8,
    "--disaggregation-transfer-backend",
    "mooncake",
    "--watchdog-timeout",
    9000,
    "--context-length",
    220000,
    "--tokenizer-worker-num",
    16,
    "--disable-shared-experts-fusion",
    "--dtype",
    "bfloat16",
    "--load-balance-method",
    "round_robin",
    "--speculative-algorithm",
    "NEXTN",
    "--speculative-num-steps",
    3,
    "--speculative-eagle-topk",
    1,
    "--speculative-num-draft-tokens",
    4,
    "--enable-cache-report",
    # EPLB is disabled for now, matching the prefill side: the community build
    # rejects EPLB when pp-size > 1. Restore this block once that conflict is resolved.
    # "--enable-eplb",
    # "--expert-distribution-recorder-mode",
    # "stat",
    # "--ep-num-redundant-experts",
    # 32,
    # "--eplb-rebalance-num-iterations",
    # 100000,
    # "--expert-distribution-recorder-buffer-size",
    # 1000,
]


# PCP variant with Mooncake PD transfer and L3 Mooncake store (EPLB currently disabled, see the commented blocks above)
# 4-node PD separation, prefill tp8 + attn-cp8 (interleave) + pp4,
# decode tp32/dp32/ep32, GLM-5.3-w8a8
# MoE A2A backend: ascend_ops (prefill=alltoallv, decode=low_latency) on both P and D
class TestNPUGLM5_3_W8A8_1P1D_PCP_GPQA(TestNpuAccuracyMultiNodePdSepTestCaseBase):
    """Serve GLM-5.3-w8a8 with PD separation, PCP and L3 Mooncake; check accuracy and hit rates"""

    # Run evalscope only once (no retry on accuracy miss)
    max_retries = 1
    accuracy = 0.912
    datasets = ["gpqa_diamond"]
    # Weekday nightly overrides this to gsm8k (baseline is provisional).
    dataset_baselines = {
        "gsm8k": 0.92,
    }
    dataset_args = {
        "gpqa_diamond": {
            "filters": {"remove_until": "</think>"},
            "system_prompt": "Your response should be in the following format:\nExplanation: {your explanation for your final answer}\nExact Answer: {your succinct, final answer}\nConfidence: {your confidence score between 0% and 100% for your answer}.",
        },
        "gsm8k": {"filters": {"remove_until": "</think>"}},
    }
    eval_batch_size = 48
    # Temporary: run only 1 GPQA Diamond question to shorten the step runtime.
    limit = 1
    generation_config = {
        "max_tokens": 131072,
        "temperature": 1.0,
        "top_p": 0.95,
    }
    # L2 host and L3 storage traffic must both be non-zero in the hit-rate test.
    min_hit_rate_pcts = {"host": 0, "storage": 0}

    @classmethod
    def setUpClass(cls):
        # Only the prefill node runs the L3 store client; the decode node has no
        # storage backend. The Mooncake store config is one JSON passed through
        # --hicache-storage-backend-extra-config (once it carries
        # master_server_address the client ignores the MOONCAKE_* env vars).
        # The master runs on the first prefill pod; each scheduler rank
        # contributes global_segment_size to the pool.
        l3_config = json.dumps(
            {
                "master_server_address": get_mooncake_master_server_address(),
                "metadata_server": "P2PHANDSHAKE",
                "protocol": "ascend",
                "global_segment_size": "2gb",
                "local_hostname": resolve_local_ip(),
                "extra_backend_tag": "pd-1p1d-glm5.3-w8a8-pcp",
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
            "model_path": GLM_5_3_W8A8_MODEL_PATH,
            "prefill_args": [
                *GLM_5_3_PCP_PD_SEP_PREFILL_ARGS,
                # Cap the device KV pool so the 32k-token GSP workload overflows
                # L1 and exercises the L2 host tier. The 1.2x host pool (about
                # 78k tokens) plus the device pool cover ~144k tokens, while the
                # hit-rate test's six prefixes need ~192k, so evictions reach the
                # L3 store. Accuracy is unaffected: gpqa prompts are short and
                # only the prefill-side cache is capped.
                "--max-total-tokens",
                65536,
                "--hicache-storage-backend-extra-config",
                l3_config,
            ],
            "decode_args": list(GLM_5_3_PCP_PD_SEP_DECODE_ARGS),
            "prefill_envs": {
                **GLM_5_3_PCP_PD_SEP_PREFILL_ENVS,
                **mooncake_envs,
            },
            "decode_envs": {
                **GLM_5_3_PCP_PD_SEP_DECODE_ENVS,
                **mooncake_envs,
            },
            "router_args": [
                "--policy",
                "round_robin",
                "--request-timeout-secs",
                7200,
                "--disable-circuit-breaker",
            ],
            "router_envs": {},
        }
        super().setUpClass()

    def test_npu_glm_5_3_w8a8_1p1d_pcp_gpqa(self):
        """Run NPU accuracy test for GLM-5.3-w8a8 PD separation 1p1d with PCP on gpqa_diamond"""
        self.run_accuracy()

    def test_npu_glm_5_3_w8a8_1p1d_32p_pcp_l2_l3_hit_rate(self):
        """Run the 32k GSP bench; assert_metrics checks the host and storage hit rates"""
        # 6 groups x 32 prompts share a 28800-token system prompt (32k * 0.9)
        # plus a 3200-token question: ~192k unique tokens against the ~144k
        # tokens held by L1+L2, so the overflow reaches the L3 store. 32 prompts
        # per group give several repeats of the same prefix (reuse).
        metrics = run_bench_serving(
            host=self.host,
            port=self.port,
            model_path=self.model_config.get("model_path"),
            dataset_name="generated-shared-prefix",
            input_len=32000,
            output_len=1024,
            max_concurrency=32,
            gsp_num_groups=6,
            gsp_prompts_per_group=32,
            seed=100,
            warmup_requests=16,
            cache_report=True,
        )
        assert_metrics(self, metrics)


if __name__ == "__main__":
    unittest.main()
