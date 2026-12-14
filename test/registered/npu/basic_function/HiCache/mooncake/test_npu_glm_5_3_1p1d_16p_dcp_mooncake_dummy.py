"""Dummy-weight GLM-5.3 1P1D PD-separation DCP test on two NPU nodes.

The real GLM-5.3-w8a8 case needs four 16-NPU nodes (prefill 2 + decode 2). This
case instead builds a structurally truncated, randomly initialized copy of the
model so the same prefill/decode code paths run on one node per pool. The
checkpoint directory is only used for its model config and tokenizer; it does
NOT exercise the w8a8 quantization path:

* ``--load-format dummy`` skips the checkpoint and random-initializes weights;
* ``--json-model-override-args`` shrinks the model (fewer layers / experts,
  smaller MoE intermediate) and turns quantization off, so the random weights
  are plain bf16.

It does NOT measure accuracy. It covers PD hand-off, decode DCP relayout, PP>1,
the NEXTN draft path, ``ascend_ops`` MoE A2A, and the L2 host / L3 Mooncake
HiCache tiers via the shared-prefix (GSP) hit-rate check.

Topology per pool (16 NPUs per node):

* Prefill: ``tp=8, pp=2, ep=8, attn_dp=8`` (attn_tp=1);
* Decode:  ``tp=16, attn_dp=4, dcp=4, ep=16`` (attn_tp=4, dcp nests inside it).
"""

import json
import os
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
    run_bench_server_traffic,
)
from sglang.test.ascend.test_ascend_utils import (
    append_ld_library_path,
    resolve_local_ip,
    write_memfabric_tent_conf,
)
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(
    est_time=800,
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

# --- Truncation knobs -------------------------------------------------------
# Keep enough layers that the MLA KV pools stay reasonably sized for the L2/L3
# hit-rate bench while still fitting comfortably on one node per pool. 16 layers
# keeps the first dense layers and a mix of full/shared DSA indexer layers; the
# pp=2 split is chosen on a non-shared indexer layer in setUpClass.
DUMMY_NUM_LAYERS = 16
DUMMY_NUM_EXPERTS = 32
DUMMY_EXPERTS_PER_TOKEN = 8
DUMMY_MOE_INTERMEDIATE_SIZE = 512

# --- Launch configuration ---------------------------------------------------
GLM_5_3_DCP_PD_SEP_PREFILL_ENVS = {
    "SGLANG_SET_CPU_AFFINITY": "1",
    "TRANSFORMERS_VERBOSITY": "error",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "STREAMS_PER_DEVICE": "32",
    "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": "1200",
    "SGLANG_DISAGGREGATION_WAITING_TIMEOUT": "1200",
    # Dummy weights are bf16: the normal-mode int8 activation path would
    # mismatch the bf16 weights.
    "DEEP_NORMAL_MODE_USE_INT8_QUANT": "0",
    "TASK_QUEUE_ENABLE": "2",
    "ENABLE_PROFILING": "0",
    # SGLANG_PP_LAYER_PARTITION is set in setUpClass from the truncated layer
    # count and the checkpoint's indexer_types.
    "SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK": "0",
    "HCCL_SOCKET_IFNAME": NIC_NAME,
    "GLOO_SOCKET_IFNAME": NIC_NAME,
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

GLM_5_3_DCP_PD_SEP_DECODE_ENVS = {
    "SGLANG_SET_CPU_AFFINITY": "1",
    "TRANSFORMERS_VERBOSITY": "error",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "STREAMS_PER_DEVICE": "32",
    "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": "1200",
    "SGLANG_DISAGGREGATION_WAITING_TIMEOUT": "1200",
    "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1",
    "SGLANG_ENABLE_SPEC_V2": "1",
    "DEEP_NORMAL_MODE_USE_INT8_QUANT": "0",
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "16",
    "TASK_QUEUE_ENABLE": "0",
    "HCCL_SOCKET_IFNAME": NIC_NAME,
    "GLOO_SOCKET_IFNAME": NIC_NAME,
    # Decode also speaks TENT for the Mooncake PD transfer.
    "MC_USE_TENT": "1",
    "MF_PROTOCOL": "device_sdma",
    "MF_TRANSFER_TIMEOUT": "10000",
    "ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE": "true",
}

GLM_5_3_DCP_PD_SEP_PREFILL_ARGS = [
    "--disaggregation-mode",
    "prefill",
    "--nnodes",
    1,
    "--tp-size",
    8,
    "--ep-size",
    8,
    "--attn-dp-size",
    8,
    "--mem-fraction-static",
    0.88,
    "--attention-backend",
    "ascend",
    "--device",
    "npu",
    "--disaggregation-transfer-backend",
    "mooncake",
    "--max-running-requests",
    64,
    "--served-model-name",
    "glm-5.3-dummy",
    "--reasoning-parser",
    "glm45",
    "--tool-call-parser",
    "glm47",
    "--enable-metrics",
    "--chunked-prefill-size",
    8192,
    "--max-prefill-tokens",
    65536,
    # Cap the device KV pool so the 32k-token GSP workload overflows L1 and
    # exercises the L2 host tier. The host pool is 1.2x of it, which must still
    # hold one full 28800-token prefix for L2 hits to be possible.
    "--max-total-tokens",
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
    2,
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
    "--hicache-ratio",
    1.2,
    "--hicache-mem-layout",
    "layer_first",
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
]

GLM_5_3_DCP_PD_SEP_DECODE_ARGS = [
    "--disaggregation-mode",
    "decode",
    "--nnodes",
    1,
    "--tp-size",
    16,
    "--attn-dp-size",
    4,
    "--dcp-size",
    4,
    "--ep-size",
    16,
    "--mem-fraction-static",
    0.88,
    "--max-running-requests",
    48,
    "--attention-backend",
    "ascend",
    "--device",
    "npu",
    "--served-model-name",
    "glm-5.3-dummy",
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
]


def _read_text_config(model_path):
    """Return the (possibly nested) text sub-config of a checkpoint."""
    with open(os.path.join(model_path, "config.json"), encoding="utf-8") as f:
        raw = json.load(f)
    nested = isinstance(raw.get("text_config"), dict)
    return raw, raw["text_config"] if nested else raw, nested


def _build_pp_partition(indexer_types, num_layers):
    """Pick a pp=2 split that starts on a non-shared DSA indexer layer.

    A shared-index layer reuses the previous layer's top-k indices, so a
    pipeline stage boundary on one would go through the PP proxy-topk path.
    Align the boundary with a ``full`` indexer layer, like the 4-node case.
    """
    half = max(1, num_layers // 2)
    if isinstance(indexer_types, list) and len(indexer_types) >= num_layers:
        for delta in range(num_layers):
            for candidate in (half + delta, half - delta):
                if (
                    1 <= candidate < num_layers
                    and indexer_types[candidate] != "shared"
                ):
                    return f"{candidate},{num_layers - candidate}"
    return f"{half},{num_layers - half}"


def _build_dummy_override():
    """Build the model-override JSON that shrinks GLM-5.3 for a dummy run.

    Returns ``(override_json, num_layers, pp_partition)``. Per-layer type lists
    are sliced to the truncated layer count, matching the dummy launch scripts.
    """
    _, text, nested = _read_text_config(GLM_5_3_W8A8_MODEL_PATH)
    first_dense = int(text.get("first_k_dense_replace") or 0)
    # Keep at least one dense layer plus one MoE layer.
    num_layers = max(DUMMY_NUM_LAYERS, first_dense + 1)

    text_override = {
        "num_hidden_layers": num_layers,
        "n_routed_experts": DUMMY_NUM_EXPERTS,
        "num_experts": DUMMY_NUM_EXPERTS,
        "num_experts_per_tok": min(DUMMY_EXPERTS_PER_TOKEN, DUMMY_NUM_EXPERTS),
        "moe_intermediate_size": DUMMY_MOE_INTERMEDIATE_SIZE,
        # Dummy weights are bf16, so any checkpoint quantization layout must
        # be cleared.
        "quantization_config": None,
    }
    for key in ("mlp_layer_types", "indexer_types", "layer_types"):
        value = text.get(key)
        if isinstance(value, list):
            text_override[key] = value[:num_layers]

    pp_partition = _build_pp_partition(
        text_override.get("indexer_types"), num_layers
    )
    if nested:
        override = {"text_config": text_override, "quantization_config": None}
    else:
        override = text_override
    return json.dumps(override), num_layers, pp_partition


class TestNPUGLM5_3_1P1D_16P_DCP_HICACHE_HIT_RATE_DUMMY(
    TestNpuAccuracyMultiNodePdSepTestCaseBase
):
    """Serve truncated dummy GLM-5.3 with PD separation, DCP and HiCache."""

    # L2 host and L3 storage traffic must both be non-zero.
    min_hit_rate_pcts = {"host": 0, "storage": 0}
    # 3 groups x 32 prompts; every request must succeed because a dropped one
    # would make the hit-rate accounting meaningless.
    gsp_num_groups = 3
    gsp_prompts_per_group = 32
    expected_successful_requests = gsp_num_groups * gsp_prompts_per_group

    @classmethod
    def setUpClass(cls):
        l3_config = json.dumps(
            {
                "master_server_address": get_mooncake_master_server_address(),
                "metadata_server": "P2PHANDSHAKE",
                "protocol": "ascend",
                "global_segment_size": "2gb",
                "local_hostname": resolve_local_ip(),
                "extra_backend_tag": "pd-1p1d-glm5.3-dcp-dummy",
            }
        )
        mooncake_envs = {
            "MC_TENT_CONF": write_memfabric_tent_conf(),
            "LD_LIBRARY_PATH": append_ld_library_path(
                ("memfabric_hybrid", "lib"), ("mooncake", None)
            ),
        }
        dummy_override, _, pp_partition = _build_dummy_override()

        dummy_args = [
            "--trust-remote-code",
            "--disable-multimodal",
            "--load-format",
            "dummy",
            "--json-model-override-args",
            dummy_override,
        ]
        cls.model_config = {
            "model_path": GLM_5_3_W8A8_MODEL_PATH,
            "prefill_args": [
                *GLM_5_3_DCP_PD_SEP_PREFILL_ARGS,
                *dummy_args,
                "--hicache-storage-backend-extra-config",
                l3_config,
            ],
            "decode_args": [*GLM_5_3_DCP_PD_SEP_DECODE_ARGS, *dummy_args],
            "prefill_envs": {
                **GLM_5_3_DCP_PD_SEP_PREFILL_ENVS,
                "SGLANG_PP_LAYER_PARTITION": pp_partition,
                **mooncake_envs,
            },
            "decode_envs": {
                **GLM_5_3_DCP_PD_SEP_DECODE_ENVS,
                **mooncake_envs,
            },
            "router_args": [
                "--request-timeout-secs",
                7200,
                "--disable-circuit-breaker",
            ],
            "router_envs": {},
        }
        super().setUpClass()

    def test_npu_glm_5_3_1p1d_16p_dcp_dummy_l2_l3_hit_rate(self):
        """Run the 32k GSP bench; assert_metrics checks the host and storage hit rates."""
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
