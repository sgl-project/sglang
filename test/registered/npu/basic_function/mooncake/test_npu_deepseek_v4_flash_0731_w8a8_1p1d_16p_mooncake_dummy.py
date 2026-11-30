"""Dummy-weight DeepSeek-V4-Flash-0731-w8a8 1P1D PD-separation test.

The real 0731 checkpoint is a 284B model; this case instead builds a
structurally truncated, randomly initialized copy so the same prefill/decode
code paths run on one node per pool:

* ``--load-format dummy`` skips the checkpoint and random-initializes weights;
* ``--json-model-override-args`` shrinks the decoder (fewer layers, fewer
  routed experts, smaller MoE intermediate) and turns quantization off, so the
  random weights are plain bf16 instead of the modelslim w8a8 layout.

It does NOT measure accuracy. It covers PD hand-off, basic serving, and the
L2 host / L3 Mooncake HiCache tiers via the shared-prefix (GSP) hit-rate check.

Resource assumption: ``prefill_size=1``, ``decode_size=1``, ``router_size=1``
(16 cards per A3 node, TP16 per pool). Tune the ``DUMMY_*`` knobs below if the
truncated model still does not fit.
"""

import json
import logging
import os
import unittest

import requests

from sglang.test.ascend.e2e.test_npu_accuracy_utils import (
    TestNpuAccuracyMultiNodePdSepTestCaseBase,
)
from sglang.test.ascend.e2e.test_npu_multi_node_utils import (
    NIC_NAME,
    get_mooncake_master_server_address,
)
from sglang.test.ascend.e2e.test_npu_performance_utils import (
    DEEPSEEK_V4_FLASH_0731_W8A8_MODEL_PATH,
    assert_metrics,
    run_bench_serving,
)
from sglang.test.ascend.test_ascend_utils import (
    append_ld_library_path,
    resolve_local_ip,
    write_memfabric_tent_conf,
)
from sglang.test.ci.ci_register import register_npu_ci

logger = logging.getLogger(__name__)

register_npu_ci(
    est_time=2400,
    suite="",
    nightly=True,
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
# V4 keeps every decoder layer on the MoE path, and the checkpoint's first eight
# compress_ratios are [0, 0, 4, 128, 4, 128, 4, 128], so both the C4 and C128
# attention paths (plus the SWA one) are still built.
DUMMY_NUM_LAYERS = 8
DUMMY_NUM_EXPERTS = 32
DUMMY_MOE_INTERMEDIATE_SIZE = 512

# --- Launch configuration ---------------------------------------------------
COMMON_ENVS = {
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "STREAMS_PER_DEVICE": "32",
    "INF_NAN_MODE_FORCE_DISABLE": "1",
    "SGLANG_SET_CPU_AFFINITY": "1",
    "HCCL_SOCKET_IFNAME": NIC_NAME,
    "GLOO_SOCKET_IFNAME": NIC_NAME,
    "HCCL_OP_EXPANSION_MODE": "AIV",
    # Skip the GPU-only fused branches; the dummy weights are plain bf16.
    "SGLANG_OPT_FP8_WO_A_GEMM": "0",
    "SGLANG_OPT_USE_OVERLAP_STORE_CACHE": "False",
    "SGLANG_DSV4_FP4_EXPERTS": "False",
    "SGLANG_OPT_FUSE_WQA_WKV": "0",
    "SGLANG_OPT_BF16_FP32_GEMM_ALGO": "torch",
    "SGLANG_OPT_USE_FUSED_HASH_TOPK": "False",
    "SGLANG_OPT_USE_TILELANG_MHC_PRE": "False",
    "SGLANG_OPT_DEEPGEMM_HC_PRENORM": "False",
    "SGLANG_OPT_USE_TILELANG_MHC_POST": "False",
    "USE_NPU_MOE_GATING_TOP_K": "1",
    "DEEP_NORMAL_MODE_USE_INT8_QUANT": "1",
    "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": "1800",
    "SGLANG_DISAGGREGATION_WAITING_TIMEOUT": "1800",
}

# Prefill node environment variables.
PREFILL_ENVS = {
    **COMMON_ENVS,
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "128",
    "DEEPEP_HCCL_BUFFSIZE": "2600",
    "DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS": "8192",
    "DEEPEP_NORMAL_LONG_SEQ_ROUND": "8",
    "DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ": "1",
    "SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK": "0",
    "SGLANG_ENABLE_WAR_BARRIER": "0",
    "SGLANG_FORCE_COARSE_WAR_BARRIER": "0",
    "SGLANG_PROFILE_WITH_STACK": "False",
    # Send cached prefix to decode early for radix-cache hits.
    "SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX": "1",
}

# Decode node environment variables.
DECODE_ENVS = {
    **COMMON_ENVS,
    "HCCL_BUFFSIZE": "1200",
    "DEEPEP_NORMAL_LONG_SEQ_ROUND": "8",
    "DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS": "2048",
    "DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ": "1",
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "128",
    "SGLANG_NPU_USE_MULTI_STREAM": "1",
    "SGLANG_NPU_SPLIT_SHARED_EXPERT_OVERLAP": "1",
    "SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX": "1",
}

# Shared launch arguments. TP16 without PP on both pools: the Mooncake transfer
# backend validates the prefill/decode KV entry layout positionally, and a
# PP-sliced prefill list would no longer line up with the decode one.
COMMON_ARGS = [
    "--page-size",
    128,
    "--trust-remote-code",
    "--device",
    "npu",
    "--attention-backend",
    "dsv4",
    "--dtype",
    "bfloat16",
    # Random weights: the real checkpoint is not read.
    "--load-format",
    "dummy",
    "--tp-size",
    16,
    "--disable-prefill-cuda-graph",
    "--disable-decode-cuda-graph",
    "--kv-cache-dtype",
    "bfloat16",
    "--moe-a2a-backend",
    "deepep",
    "--enable-dp-lm-head",
    # Attention DP runs one scheduler per DP rank; keep the dispatch round-robin
    # so the GSP working set spreads evenly and evicts on the prefill ranks.
    "--load-balance-method",
    "round_robin",
    "--max-running-requests",
    16,
    "--watchdog-timeout",
    9000,
]

PREFILL_ARGS = [
    *COMMON_ARGS,
    "--mem-fraction-static",
    0.62,
    "--disaggregation-mode",
    "prefill",
    "--disaggregation-transfer-backend",
    "mooncake",
    "--deepep-mode",
    "normal",
    "--attn-dp-size",
    8,
    "--max-prefill-tokens",
    65536,
    "--chunked-prefill-size",
    32768,
    # Device pool used for the HiCache tier math below: 64k tokens, so the L2
    # bench (3 x 32k prefixes) overflows it and the L3 bench overflows
    # device + 1.2x host.
    "--max-total-tokens",
    65536,
]

DECODE_ARGS = [
    *COMMON_ARGS,
    "--mem-fraction-static",
    0.71,
    "--disaggregation-mode",
    "decode",
    "--disaggregation-transfer-backend",
    "mooncake",
    "--deepep-mode",
    "low_latency",
    "--attn-dp-size",
    16,
    # Large enough to hold every concurrent bench sequence after the PD
    # hand-off; the decodes do not need to force any eviction.
    "--max-total-tokens",
    196608,
]

# HiCache runs only on the prefill pool: that is where shared prefixes are
# matched. The L3 store config is appended in setUpClass once the Mooncake
# master address is known.
HICACHE_ARGS = [
    "--enable-hierarchical-cache",
    "--hicache-io-backend",
    "kernel_ascend",
    "--enable-cache-report",
    # 1.2x the device pool: large enough that the L2 host bench can retain the
    # prefixes the device evicts.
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
]


def _build_dummy_override():
    """Build the model-override JSON that shrinks V4-Flash for a dummy run.

    Per-layer lists (``compress_ratios`` and the source/Engram layer ids) are
    cut to the truncated layer count so every layer the model builds has a
    matching entry. Engram is disabled: the dummy run does not exercise it and
    it would otherwise build host tables for layers that no longer exist.
    """
    with open(
        os.path.join(DEEPSEEK_V4_FLASH_0731_W8A8_MODEL_PATH, "config.json"),
        encoding="utf-8",
    ) as f:
        raw = json.load(f)
    text = raw.get("text_config", raw)

    ratios = list(text.get("compress_ratios") or [])
    num_layers = min(DUMMY_NUM_LAYERS, len(ratios)) if ratios else DUMMY_NUM_LAYERS
    ratios = ratios[:num_layers]

    def _keep(layer_ids):
        return [layer_id for layer_id in (layer_ids or []) if layer_id < num_layers]

    override = {
        "num_hidden_layers": num_layers,
        "compress_ratios": ratios,
        "n_routed_experts": DUMMY_NUM_EXPERTS,
        "moe_intermediate_size": DUMMY_MOE_INTERMEDIATE_SIZE,
        "kv_source_layer_ids": _keep(text.get("kv_source_layer_ids")),
        "index_source_layer_ids": _keep(text.get("index_source_layer_ids")),
        "engram_layer_ids": [],
        "engram_num_embeddings": [],
        # The real w8a8 checkpoint is quantized through --quantization modelslim
        # on the command line; pin the config value off so a variant that also
        # carries quantization_config stays bf16 under --load-format dummy.
        "quantization_config": None,
    }
    candidate = text.get("candidate_source_layer_id", -1)
    if candidate is not None and candidate >= num_layers:
        override["candidate_source_layer_id"] = -1

    if "text_config" in raw:
        return json.dumps({"text_config": override, "quantization_config": None})
    return json.dumps(override)


class TestNPUDeepSeekV4Flash0731W8A8PDSEPDummy(
    TestNpuAccuracyMultiNodePdSepTestCaseBase
):
    """DSV4-Flash-w8a8 1P1D: PD hand-off + L2/L3 HiCache, no accuracy."""

    # The asserted tiers are set per bench by _run_gsp_tier_bench: a uniform
    # shared-prefix workload cannot hit L2 and L3 at the same time, so each
    # tier gets a working set sized for it.

    @classmethod
    def setUpClass(cls):
        l3_config = json.dumps(
            {
                "master_server_address": get_mooncake_master_server_address(),
                "metadata_server": "P2PHANDSHAKE",
                "protocol": "ascend",
                "global_segment_size": "8gb",
                "local_hostname": resolve_local_ip(),
                "extra_backend_tag": "pd-1p1d-dsv4-flash-0731-dummy",
            }
        )
        mooncake_envs = {
            # TENT transport over the NPU device path, shared by the PD
            # transfer and the L3 store client.
            "ASCEND_MF_TRANSFER_PROTOCOL": "sdma",
            "MC_USE_TENT": "1",
            "MF_PROTOCOL": "device_sdma",
            "MF_STORE_PROTOCOL": "device_sdma",
            "MF_TRANSFER_TIMEOUT": "10000",
            "ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE": "true",
            "SGLANG_HICACHE_MOONCAKE_REUSE_TE": "0",
            "MC_TENT_CONF": write_memfabric_tent_conf(),
            "LD_LIBRARY_PATH": append_ld_library_path(
                ("memfabric_hybrid", "lib"), ("mooncake", None)
            ),
        }
        dummy_override = _build_dummy_override()

        cls.model_config = {
            "model_path": DEEPSEEK_V4_FLASH_0731_W8A8_MODEL_PATH,
            "prefill_args": [
                *PREFILL_ARGS,
                *HICACHE_ARGS,
                "--hicache-storage-backend-extra-config",
                l3_config,
                "--json-model-override-args",
                dummy_override,
            ],
            "decode_args": [
                *DECODE_ARGS,
                "--json-model-override-args",
                dummy_override,
            ],
            "prefill_envs": {**PREFILL_ENVS, **mooncake_envs},
            # Both pools register TENT transfer buffers, so the decode node
            # needs the same Mooncake envs as prefill.
            "decode_envs": {**DECODE_ENVS, **mooncake_envs},
            "router_args": ["--request-timeout-secs", "10800"],
            "router_envs": {},
        }
        super().setUpClass()

    def test_npu_deepseek_v4_flash_0731_w8a8_1p1d_basic_completion(self):
        """A streaming chat request must survive the prefill -> decode hand-off."""
        url = f"http://{self.host}:{self.port}/v1/chat/completions"
        payload = {
            "model": os.path.basename(self.model_config["model_path"]),
            "messages": [{"role": "user", "content": "Say hello in one sentence."}],
            "max_tokens": 16,
            "temperature": 0,
            "stream": True,
        }
        with requests.post(url, json=payload, stream=True, timeout=1800) as resp:
            self.assertEqual(resp.status_code, 200, resp.text)
            chunks = [
                line.decode("utf-8", errors="replace")
                for line in resp.iter_lines()
                if line
            ]

        output = []
        finish_reasons = []
        for line in chunks:
            if not line.startswith("data: "):
                continue
            data = line[len("data: ") :]
            if data == "[DONE]":
                continue
            try:
                choice = json.loads(data)["choices"][0]
            except (json.JSONDecodeError, KeyError, IndexError):
                continue
            content = (choice.get("delta") or {}).get("content")
            if content:
                output.append(content)
            if choice.get("finish_reason"):
                finish_reasons.append(choice["finish_reason"])

        result = "".join(output)
        logger.info(
            "basic completion result: status=%s chunks=%d finish_reason=%s "
            "output=%r",
            resp.status_code,
            len(chunks),
            finish_reasons,
            result,
        )
        self.assertGreater(
            len(chunks), 1, "streaming completion returned no incremental chunks"
        )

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
        previous = getattr(self, "min_hit_rate_pcts", None)
        expected_requests = bench_kwargs.get("num_prompts")
        if expected_requests:
            successful = int(metrics.get("successful_requests") or 0)
            self.assertEqual(
                successful,
                expected_requests,
                f"only {successful}/{expected_requests} benchmark requests succeeded; "
                "a failed request would make the hit-rate numbers meaningless",
            )
        self.min_hit_rate_pcts = tiers
        try:
            assert_metrics(self, metrics)
        finally:
            self.min_hit_rate_pcts = previous

    def test_npu_deepseek_v4_flash_0731_w8a8_1p1d_l2_host_hit_rate(self):
        """Hot prefixes overflow L1 but stay in the L2 host pool for reuse."""
        # 3 groups x ~32k prefix = ~96k, above the 64k device pool. Two
        # neighbouring prefixes (~64k) fit the 1.2x host pool, so a prefix
        # evicted by the other two is reused from host.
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

    def test_npu_deepseek_v4_flash_0731_w8a8_1p1d_l3_storage_hit_rate(self):
        """A working set above device+host forces hits from the L3 store."""
        # Attention DP gives the prefill pool one scheduler/cache per DP rank
        # (8 here), and round-robin dispatch hands each rank every 8th prompt.
        # With 4 prompts per group that is ~6 distinct 32k prefixes per rank,
        # ~192k, above one rank's 64k device + 1.2x host pool (~141k), so
        # evicted prefixes are dropped to the Mooncake store and read back.
        self._run_gsp_tier_bench(
            {"storage": 0},
            seed=11,
            num_prompts=48,
            input_len=32768,
            output_len=32,
            max_concurrency=4,
            gsp_num_groups=12,
            gsp_prompts_per_group=4,
            repeat_rate=0.98,
            warmup_requests=2,
        )


if __name__ == "__main__":
    unittest.main()
