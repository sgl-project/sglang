"""Dummy-weight DeepSeek-V4-Flash-0731-w8a8 1P1D PD-separation test.

The real 0731 checkpoint is a 284B model; this case instead builds a
structurally truncated, randomly initialized copy so the same prefill/decode
code paths run on one node per pool:

* ``--load-format dummy`` skips the checkpoint and random-initializes weights;
* ``--json-model-override-args`` shrinks the routed-expert layout (fewer routed
  experts, smaller MoE intermediate) and turns quantization off, so the random
  weights are plain bf16 instead of the modelslim w8a8 layout. The decoder keeps
  all 43 layers: DSPARK captures target hidden states from layers 40-42, so the
  layer layout cannot be truncated under the dummy run.

DSPARK speculative decoding stays enabled. Its draft is the same checkpoint and
inherits ``--load-format dummy`` (no separate draft quantization), so the draft
stages are also randomly initialized while the full 43-layer config is kept.

It does NOT measure accuracy. It covers PD hand-off, basic serving, and the
L2 host / L3 Mooncake HiCache tiers through the production GSP workload
(6 groups x 32 prompts x 32k input at concurrency 32) and the production pool
geometry (``--hicache-ratio 1.5``, 140k device tokens).

The parallel strategy is copied from the production release case instead of
being simplified for the dummy run: prefill is TP8 + PP2 with prefill CP
(``--enable-prefill-cp``) and attention DP8, decode is TP16 with attention DP16.
Only the weights, the expert/MoE sizes and the quantization are dummied out, so
the PP prefill event loop, CP attention and DP/EP HiCache paths stay identical
to the real-weight run.

Resource assumption: ``prefill_size=1``, ``decode_size=1``, ``router_size=1``
(16 cards per A3 node; TP8 x PP2 on prefill, TP16 on decode). Tune the
``DUMMY_*`` knobs below if the dummy model still does not fit.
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
# Only the routed-expert layout is shrunk. The full 43-layer decoder stays in
# place because DSPARK captures target hidden states from layers 40-42 and its
# draft stages cannot be re-indexed through --json-model-override-args.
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
    # DSPARK, mirrored from the production case. The dummy draft carries no
    # quantization scales, so the quant audit is off instead of the production
    # SGLANG_DSPARK_QUANT_AUDIT=1.
    "FORCE_DRAFT_MODEL_NON_QUANT": "1",
    "SGLANG_ENABLE_SPEC_V2": "1",
    "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1",
    "USE_NPU_MOE_GATING_TOP_K": "1",
    "SGLANG_RAGGED_VERIFY_MODE": "static",
    "SGLANG_DSPARK_ENABLE_MULTI_STREAM": "0",
    "SGLANG_DSPARK_QUANT_AUDIT": "0",
    "SGLANG_DSPARK_QUANT_AUDIT_STRICT": "0",
    "DEEP_NORMAL_MODE_USE_INT8_QUANT": "1",
    "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": "1800",
    "SGLANG_DISAGGREGATION_WAITING_TIMEOUT": "1800",
    "SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER": "1",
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
    "SGLANG_ENABLE_WAR_BARRIER": "1",
    "SGLANG_FORCE_COARSE_WAR_BARRIER": "1",
    "SGLANG_PROFILE_WITH_STACK": "False",
    # Send cached prefix to decode early for radix-cache hits.
    "SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX": "1",
    # L3 store client, prefill only: MemFabric TENT transport over the NPU
    # device path, independent of the PD Mooncake transfer engine.
    "MF_STORE_PROTOCOL": "device_sdma",
    "SGLANG_HICACHE_MOONCAKE_REUSE_TE": "0",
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

# Shared launch arguments. TP/PP/DP live on the per-pool lists because they
# must mirror the production deployment exactly.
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
    "--disable-prefill-cuda-graph",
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
    256,
    "--watchdog-timeout",
    9000,
]

# DSPARK speculative decoding, shared by both pools. The draft is the same
# checkpoint and inherits --load-format dummy (no draft quantization), so its
# stages are randomly initialized while the full 43-layer config is kept.
SPECULATIVE_ARGS = [
    "--speculative-algorithm",
    "DSPARK",
    "--speculative-draft-model-path",
    DEEPSEEK_V4_FLASH_0731_W8A8_MODEL_PATH,
    "--speculative-draft-load-format",
    "dummy",
    "--speculative-draft-attention-backend",
    "ascend",
    "--speculative-num-draft-tokens",
    6,
]

PREFILL_ARGS = [
    *COMMON_ARGS,
    # Mirrors the production prefill: TP8 x PP2, attention DP8 and prefill CP.
    # The PP2 path (event_loop_pp_disagg_prefill) and CP attention are what the
    # real-weight release run exercises.
    "--tp-size",
    8,
    "--pp-size",
    2,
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
    "--enable-prefill-cp",
    "--cp-strategy",
    "interleave",
    "--max-prefill-tokens",
    70000,
    "--prefill-max-requests",
    256,
    "--tokenizer-worker-num",
    16,
    "--chunked-prefill-size",
    8192,
    "--disable-decode-cuda-graph",
    # Same HiCache device pool as the production release case; the L3 bench
    # overflows it (and the 1.5x host pool) on every prefill rank.
    "--max-total-tokens",
    140000,
    *SPECULATIVE_ARGS,
]

DECODE_ARGS = [
    *COMMON_ARGS,
    # Mirrors the production decode: TP16 with attention DP16 and decode CUDA
    # graphs (the production case keeps them enabled for the DSPARK verify).
    "--tp-size",
    16,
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
    "--cuda-graph-bs-decode",
    1,
    2,
    3,
    4,
    5,
    6,
    # Large enough to hold every concurrent bench sequence after the PD
    # hand-off; the decodes do not need to force any eviction.
    "--max-total-tokens",
    196608,
    *SPECULATIVE_ARGS,
]

# HiCache runs only on the prefill pool: that is where shared prefixes are
# matched. The L3 store config is appended in setUpClass once the Mooncake
# master address is known.
HICACHE_ARGS = [
    "--enable-hierarchical-cache",
    "--hicache-io-backend",
    "kernel_ascend",
    "--enable-cache-report",
    # Same pool geometry and layout as the production release case.
    "--hicache-ratio",
    1.5,
    "--hicache-write-policy",
    "write_through",
    "--hicache-storage-prefetch-policy",
    "wait_complete",
    "--hicache-storage-backend",
    "mooncake",
]


def _build_dummy_override():
    """Build the model-override JSON that shrinks V4-Flash for a dummy run.

    Only the routed-expert layout is reduced. The decoder keeps its full layer
    list (and therefore its ``compress_ratios``, source and Engram layers)
    because DSPARK captures target hidden states from layers 40-42; truncating
    the layer list would leave those captures without a producer.
    """
    with open(
        os.path.join(DEEPSEEK_V4_FLASH_0731_W8A8_MODEL_PATH, "config.json"),
        encoding="utf-8",
    ) as f:
        raw = json.load(f)

    override = {
        "n_routed_experts": DUMMY_NUM_EXPERTS,
        "moe_intermediate_size": DUMMY_MOE_INTERMEDIATE_SIZE,
        # The real w8a8 checkpoint is quantized through --quantization modelslim
        # on the command line; pin the config value off so a variant that also
        # carries quantization_config stays bf16 under --load-format dummy.
        "quantization_config": None,
    }

    if "text_config" in raw:
        return json.dumps({"text_config": override, "quantization_config": None})
    return json.dumps(override)


class TestNPUDeepSeekV4Flash0731W8A8PDSEPDummy(
    TestNpuAccuracyMultiNodePdSepTestCaseBase
):
    """DSV4-Flash-w8a8 1P1D: PD hand-off + L2/L3 HiCache, no accuracy."""

    # Mirrors the production release HiCache check: the L2 host and L3 storage
    # tiers must both see traffic, and every one of the 6 x 32 requests must
    # succeed (a dropped request skews the hit-rate accounting).
    min_hit_rate_pcts = {"host": 0, "storage": 0}
    expected_successful_requests = 6 * 32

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
            # TENT transport over the NPU device path for the PD KV transfer.
            "MC_USE_TENT": "1",
            "MF_PROTOCOL": "device_sdma",
            "MF_TRANSFER_TIMEOUT": "10000",
            "ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE": "true",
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
            # gets the same PD-transfer envs; the L3 store envs stay on prefill.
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

    def test_npu_deepseek_v4_flash_0731_w8a8_1p1d_16p_l2_l3_hit_rate(self):
        """Run the production 32k GSP bench; assert the L2 and L3 hit rates.

        Same workload as the real-weight release case: 6 groups x 32 prompts
        sharing a 28800-token system prompt plus a 3200-token question,
        concurrency 32, 1k output. The 192 unique prefixes plus their question
        suffixes overflow the 140k-token device pool and the 1.5x host pool on
        every prefill rank, so prefix reuse keeps hitting both the L2 host tier
        and the L3 Mooncake store.
        """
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
