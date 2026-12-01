import json
import unittest

from sglang.test.ascend.e2e.test_npu_multi_node_utils import (
    NIC_NAME,
    check_role,
    get_mooncake_master_server_address,
)
from sglang.test.ascend.e2e.test_npu_performance_utils import (
    QWEN3_5_397B_W4A8_MODEL_PATH,
    TestNpuPerfMultiNodePdSepTestCaseBase,
    assert_metrics,
    run_bench_serving,
)
from sglang.test.ascend.test_ascend_utils import (
    append_ld_library_path,
    resolve_local_ip,
    write_memfabric_tent_conf,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.kits.basic_decode_correctness_kit import BasicDecodeCorrectnessMixin

register_npu_ci(
    est_time=2400,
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

QWEN3_5_397B_A17B_PD_SEP_COMMON_ENVS = {
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "SGLANG_SET_CPU_AFFINITY": "1",
    "STREAMS_PER_DEVICE": "32",
    "ASCEND_USE_FIA": "1",
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "128",
    "DEEPEP_HYBRID_DEPLOYMENT": "1",
    "DEEPEP_HCCL_BUFFSIZE": "2200",
    "DEEPEP_NORMAL_LONG_SEQ_ROUND": "6",
    "DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS": "3584",
    "DEEP_NORMAL_MODE_USE_INT8_QUANT": "1",
    "GDN_ATTN_BACKEND_TRITON": "1",
    "HCCL_OP_EXPANSION_MODE": "AIV",
    "HCCL_SOCKET_IFNAME": NIC_NAME,
    "GLOO_SOCKET_IFNAME": NIC_NAME,
    "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1",
    "SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK": "0",
    "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": "1800",
    "SGLANG_DISAGGREGATION_WAITING_TIMEOUT": "1800",
}

# Prefill node envs. The L3 store client also runs here, using MemFabric TENT
# over the NPU device path: the store endpoint travels in the extra-config JSON
# and MC_TENT_CONF, both built in setUpClass.
QWEN3_5_397B_A17B_PD_SEP_PREFILL_ENVS = {
    **QWEN3_5_397B_A17B_PD_SEP_COMMON_ENVS,
    # Send the cached prefix to decode early for radix-cache hits.
    "SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX": "1",
    "MC_USE_TENT": "1",
    "MF_PROTOCOL": "device_sdma",
    "MF_STORE_PROTOCOL": "device_sdma",
    "MF_TRANSFER_TIMEOUT": "10000",
    "ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE": "true",
    "SGLANG_HICACHE_MOONCAKE_REUSE_TE": "0",
}

# Decode node envs. Decode only speaks TENT for the Mooncake PD transfer; the
# L3 store envs stay on prefill.
QWEN3_5_397B_A17B_PD_SEP_DECODE_ENVS = {
    **QWEN3_5_397B_A17B_PD_SEP_COMMON_ENVS,
    "MC_USE_TENT": "1",
    "MF_PROTOCOL": "device_sdma",
    "MF_TRANSFER_TIMEOUT": "10000",
    "ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE": "true",
}

QWEN3_5_397B_A17B_PD_SEP_PREFILL_ARGS = [
    "--attention-backend",
    "ascend",
    "--device",
    "npu",
    "--tp-size",
    16,
    "--attn-dp-size",
    8,
    "--enable-dp-lm-head",
    "--trust-remote-code",
    "--quantization",
    "modelslim",
    "--enable-multimodal",
    "--moe-a2a-backend",
    "deepep",
    "--deepep-mode",
    "normal",
    "--mm-attention-backend",
    "ascend_attn",
    "--dtype",
    "bfloat16",
    "--mamba-ssm-dtype",
    "bfloat16",
    "--disaggregation-mode",
    "prefill",
    "--disaggregation-transfer-backend",
    "mooncake",
    "--mem-fraction-static",
    0.8,
    "--max-running-requests",
    64,
    "--chunked-prefill-size",
    8192,
    "--max-prefill-tokens",
    32768,
    # Cap the device KV pool so the shared-prefix benches overflow L1, exercise
    # the L2 host tier, and then spill to the L3 store.
    "--max-total-tokens",
    65536,
    # Prefill-only pool: no decode step to capture.
    "--disable-prefill-cuda-graph",
    "--disable-decode-cuda-graph",
    "--speculative-algorithm",
    "NEXTN",
    "--speculative-num-steps",
    3,
    "--speculative-eagle-topk",
    1,
    "--speculative-num-draft-tokens",
    4,
    "--speculative-draft-model-quantization",
    "unquant",
    "--reasoning-parser",
    "qwen3",
    "--tool-call-parser",
    "qwen3_coder",
    # L2 (host) HiCache plus the L3 Mooncake store. The shared-prefix bench
    # forks from the middle of a long system prompt, so checkpoint every
    # prefill chunk to keep a restorable Mamba/GDN state at the fork boundary.
    "--enable-hierarchical-cache",
    "--hybrid-cache-checkpoints-level",
    3,
    "--hicache-ratio",
    1.2,
    "--hicache-io-backend",
    "kernel_ascend",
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

QWEN3_5_397B_A17B_PD_SEP_DECODE_ARGS = [
    "--attention-backend",
    "ascend",
    "--device",
    "npu",
    "--tp-size",
    16,
    "--attn-dp-size",
    8,
    "--enable-dp-lm-head",
    "--trust-remote-code",
    "--quantization",
    "modelslim",
    "--enable-multimodal",
    "--moe-a2a-backend",
    "deepep",
    "--deepep-mode",
    "low_latency",
    "--mm-attention-backend",
    "ascend_attn",
    "--dtype",
    "bfloat16",
    "--mamba-ssm-dtype",
    "bfloat16",
    "--disaggregation-mode",
    "decode",
    "--disaggregation-transfer-backend",
    "mooncake",
    "--mem-fraction-static",
    0.8,
    "--max-running-requests",
    64,
    # Large enough to keep the low-concurrency shared-prefix benches in flight.
    "--max-total-tokens",
    140000,
    "--cuda-graph-bs-decode",
    1,
    2,
    4,
    8,
    "--speculative-algorithm",
    "NEXTN",
    "--speculative-num-steps",
    3,
    "--speculative-eagle-topk",
    1,
    "--speculative-num-draft-tokens",
    4,
    "--speculative-draft-model-quantization",
    "unquant",
    "--reasoning-parser",
    "qwen3",
    "--tool-call-parser",
    "qwen3_coder",
    "--enable-cache-report",
    "--watchdog-timeout",
    9000,
]


class TestNPUQwen3_5_397B_W4A8_1P1D_16P_Mooncake(
    BasicDecodeCorrectnessMixin, TestNpuPerfMultiNodePdSepTestCaseBase
):
    """Serve Qwen3.5-397B-A17B-w4a8 with 1P1D PD separation over Mooncake.

    The PD KV transfer and the L3 HiCache store both use the Mooncake backend.
    The tests cover the L2 host / L3 storage hit-rate tiers and run the shared
    basic-decode sanity probes over the prefill -> decode hand-off.
    """

    @classmethod
    def setUpClass(cls):
        # Only the prefill node runs the L3 store client. The store config is
        # one JSON passed through --hicache-storage-backend-extra-config (once
        # it carries master_server_address the client ignores the MOONCAKE_*
        # env vars). The Mooncake master runs on the first prefill pod, which
        # get_mooncake_master_server_address resolves from the ConfigMap.
        l3_config = json.dumps(
            {
                "master_server_address": get_mooncake_master_server_address(),
                "metadata_server": "P2PHANDSHAKE",
                "protocol": "ascend",
                "global_segment_size": "8gb",
                "local_hostname": resolve_local_ip(),
                "extra_backend_tag": "pd-1p1d-qwen3.5-397b-w4a8",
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
            "model_path": QWEN3_5_397B_W4A8_MODEL_PATH,
            "prefill_args": [
                *QWEN3_5_397B_A17B_PD_SEP_PREFILL_ARGS,
                "--hicache-storage-backend-extra-config",
                l3_config,
            ],
            "decode_args": list(QWEN3_5_397B_A17B_PD_SEP_DECODE_ARGS),
            "prefill_envs": {
                **QWEN3_5_397B_A17B_PD_SEP_PREFILL_ENVS,
                **mooncake_envs,
            },
            "decode_envs": {
                **QWEN3_5_397B_A17B_PD_SEP_DECODE_ENVS,
                **mooncake_envs,
            },
            "router_args": ["--request-timeout-secs", "10800"],
            "router_envs": {},
        }
        super().setUpClass()

    def _run_gsp_tier_bench(self, tiers, *, seed, **bench_kwargs):
        """Run one GSP bench and assert only the requested HiCache tiers.

        L2 and L3 cannot both be hit by one uniform shared-prefix workload with
        a fixed device/host split: keeping a prefix in host until reuse needs
        ``working_set <= device + host``, while forcing traffic to L3 needs
        ``working_set > device + host``. Each tier therefore gets its own bench.
        """
        metrics = run_bench_serving(
            host=self.host,
            port=self.port,
            model_path=self.model_config.get("model_path"),
            dataset_name="generated-shared-prefix",
            seed=seed,
            cache_report=True,
            **bench_kwargs,
        )
        # A failed request drops its cached-token accounting, which would make
        # the hit-rate numbers meaningless.
        expected_requests = bench_kwargs.get("num_prompts")
        if expected_requests:
            successful = int(metrics.get("successful_requests") or 0)
            self.assertEqual(
                successful,
                expected_requests,
                f"only {successful}/{expected_requests} benchmark requests "
                "succeeded; the hit-rate numbers would be meaningless",
            )
        previous = getattr(self, "min_hit_rate_pcts", None)
        self.min_hit_rate_pcts = tiers
        try:
            assert_metrics(self, metrics)
        finally:
            self.min_hit_rate_pcts = previous

    @check_role(allowed_roles=["router"])
    def test_npu_qwen3_5_397b_w4a8_1p1d_cache_hit_rate(self):
        """Check the L2 host and L3 Mooncake storage hit rates."""
        # 3 groups x ~32k prefix = ~96k unique prefix tokens, above the 64k
        # device pool. Two neighbouring prefixes (~64k) fit the 1.2x host pool,
        # so a prefix evicted by the third is reused from host.
        self._run_gsp_tier_bench(
            {"host": 0},
            seed=7,
            num_prompts=24,
            input_len=32768,
            output_len=32,
            max_concurrency=3,
            gsp_num_groups=3,
            gsp_prompts_per_group=8,
            repeat_rate=0.98,
            warmup_requests=2,
        )
        # 12 groups x ~16k prefix = ~192k unique prefix tokens, above the ~144k
        # device+host pool, so evicted prefixes are dropped to the Mooncake
        # store and read back from L3.
        self._run_gsp_tier_bench(
            {"storage": 0},
            seed=11,
            num_prompts=36,
            input_len=16384,
            output_len=32,
            max_concurrency=4,
            gsp_num_groups=12,
            gsp_prompts_per_group=3,
            repeat_rate=0.98,
            warmup_requests=2,
        )

    @check_role(allowed_roles=["router"])
    def test_npu_qwen3_5_397b_w4a8_1p1d_multimodal_throughput(self):
        """Run a 1024x1024 image benchmark through the router.

        ``run_bench_serving``'s built-in ``image`` dataset synthesizes the text
        prompts and base64 images itself, so the ``generate_mm_dataset`` +
        aisbench ``mm-custom-gen`` jsonl path is not involved here.
        """
        num_prompts = 16
        metrics = run_bench_serving(
            host=self.host,
            port=self.port,
            model_path=self.model_config.get("model_path"),
            backend="sglang-oai-chat",
            dataset_name="image",
            num_prompts=num_prompts,
            max_concurrency=4,
            input_len=30,
            output_len=128,
            random_range_ratio=1,
            image_resolution="1024x1024",
            image_count=1,
            seed=1,
            warmup_requests=1,
        )
        # A failed request would mean the image path broke somewhere in the
        # prefill -> decode hand-off.
        successful = int(metrics.get("successful_requests") or 0)
        self.assertEqual(
            successful,
            num_prompts,
            f"only {successful}/{num_prompts} multimodal benchmark requests succeeded",
        )
        self.assertIsNotNone(
            metrics.get("total_tps"), "no output token throughput reported"
        )


if __name__ == "__main__":
    unittest.main()
