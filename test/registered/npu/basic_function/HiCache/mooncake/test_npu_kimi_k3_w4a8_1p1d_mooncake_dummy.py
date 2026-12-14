"""Dummy-weight Kimi-K3-w4a8 1P1D PD-separation test on two A3 nodes.

The full 2.8T Kimi-K3 needs a 2P4D (six-node) pool for PD separation. This case
instead builds a structurally truncated, randomly initialized copy of the model
so the same prefill/decode code paths run on one node per pool:

* ``--load-format dummy`` skips the checkpoint and random-initializes weights;
* ``--json-model-override-args`` shrinks ``text_config`` (fewer layers, fewer
  routed experts, smaller MoE intermediate) and turns quantization off, so the
  random weights are plain bf16 instead of the w4a8 checkpoint layout.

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
    KIMI_K3_W4A8_MODEL_PATH,
    assert_metrics,
    run_bench_server_traffic,
)
from sglang.test.ascend.test_ascend_utils import (
    append_ld_library_path,
    resolve_local_ip,
    write_memfabric_tent_conf,
)
from sglang.test.ci.ci_register import register_npu_ci

logger = logging.getLogger(__name__)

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
# Keep the target layer count large enough to hold at least one MoE layer and
# one full-attention (MLA) layer; _build_dummy_override() raises it further when
# the checkpoint's layer layout requires it.
DUMMY_NUM_LAYERS = 8
DUMMY_NUM_EXPERTS = 32
DUMMY_EXPERTS_PER_TOKEN = 8
DUMMY_MOE_INTERMEDIATE_SIZE = 512

# --- Launch configuration ---------------------------------------------------
COMMON_ENVS = {
    "SGLANG_SET_CPU_AFFINITY": "1",
    "SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS": "1",
    "SGLANG_NPU_USE_TRITON_PREFIX_KV_CACHE_STORE": "1",
    "TRITON_CACHE_DIR": "/tmp/triton_cache",
    "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "HCCL_SOCKET_IFNAME": NIC_NAME,
    "GLOO_SOCKET_IFNAME": NIC_NAME,
    "STREAMS_PER_DEVICE": "32",
    "DEEP_NORMAL_MODE_USE_INT8_QUANT": "1",
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "128",
    "HCCL_BUFFSIZE": "1200",
    "HCCL_OP_EXPANSION_MODE": "AIV",
    "DEEPEP_NORMAL_LONG_SEQ_ROUND": "64",
    "DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS": "512",
    "HCCL_CONNECT_TIMEOUT": "1800",
    "HCCL_EXEC_TIMEOUT": "1800",
    "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": "1800",
    "SGLANG_DISAGGREGATION_WAITING_TIMEOUT": "1800",
}

COMMON_ARGS = [
    "--trust-remote-code",
    "--disable-multimodal",
    "--tokenizer-path",
    KIMI_K3_W4A8_MODEL_PATH,
    "--attention-backend",
    "ascend",
    "--device",
    "npu",
    "--dtype",
    "bfloat16",
    # Random weights: the real checkpoint is not read.
    "--load-format",
    "dummy",
    "--tp-size",
    16,
    "--attn-dp-size",
    2,
    "--enable-dp-lm-head",
    "--enable-shared-experts-attn-tp",
    "--enable-dense-mlp-attn-tp",
    "--moe-a2a-backend",
    "deepep",
    "--deepep-mode",
    "auto",
    "--disable-custom-all-reduce",
    "--disable-prefill-cuda-graph",
    "--disable-decode-cuda-graph",
    "--mem-fraction-static",
    0.8,
    "--max-running-requests",
    16,
    # Cap the KV pool on both pools. With the graph disabled the NPU MLA
    # decode path concatenates the whole per-layer KV cache every step, so a
    # pool that fills the device (the default sizes from mem-fraction) makes
    # that temporary copy OOM. 65536 tokens is plenty for this test.
    "--max-total-tokens",
    65536,
    "--max-mamba-cache-size",
    64,
    "--watchdog-timeout",
    9000,
]

# HiCache is only enabled on the prefill pool: that is where shared prefixes are
# matched. The L3 store config is appended in setUpClass once the Mooncake
# master address is known.
HICACHE_ARGS = [
    "--enable-hierarchical-cache",
    "--hicache-io-backend",
    "kernel_ascend",
    "--enable-cache-report",
    # 1.2x the device pool, matching the K3 recipe: large enough that the L2
    # host bench can retain the prefixes the device evicts.
    "--hicache-ratio",
    1.2,
    "--hicache-write-policy",
    "write_through",
    "--hicache-mem-layout",
    "layer_first",
    "--hicache-storage-prefetch-policy",
    "wait_complete",
    "--hicache-storage-backend",
    "mooncake",
]


def _read_text_config(model_path):
    """Return the text sub-config of a (possibly composite) checkpoint config."""
    with open(os.path.join(model_path, "config.json"), encoding="utf-8") as f:
        raw = json.load(f)
    return raw.get("text_config", raw)


def _build_dummy_override():
    """Build the model-override JSON that shrinks Kimi-K3 for a dummy run.

    Layer count is raised, when needed, so the truncated model keeps both halves
    of K3's hybrid attention and at least one MoE layer.
    """
    text = _read_text_config(KIMI_K3_W4A8_MODEL_PATH)
    linear = dict(text.get("linear_attn_config") or {})
    kda_layers = list(linear.get("kda_layers") or [])
    full_attn_layers = list(linear.get("full_attn_layers") or [])
    first_dense = int(text.get("first_k_dense_replace") or 0)

    num_layers = max(DUMMY_NUM_LAYERS, first_dense + 1)
    if full_attn_layers and min(full_attn_layers) > num_layers:
        # Keep the first full-attention layer so the MLA half is built too.
        num_layers = min(full_attn_layers)

    if linear:
        linear["kda_layers"] = [l for l in kda_layers if l <= num_layers]
        linear["full_attn_layers"] = [l for l in full_attn_layers if l <= num_layers]

    text_override = {
        "num_hidden_layers": num_layers,
        "n_routed_experts": DUMMY_NUM_EXPERTS,
        "num_experts": DUMMY_NUM_EXPERTS,
        "num_experts_per_token": min(DUMMY_EXPERTS_PER_TOKEN, DUMMY_NUM_EXPERTS),
        "moe_intermediate_size": DUMMY_MOE_INTERMEDIATE_SIZE,
        # Dummy weights are bf16, so the w4a8 quantization layout must be off.
        "quantization_config": None,
    }
    if linear:
        text_override["linear_attn_config"] = linear

    return json.dumps(
        {
            "text_config": text_override,
            # KimiK3Config copies text_config.quantization_config up to the top
            # level, so clear that one too.
            "quantization_config": None,
        }
    )


class TestNPUKimiK3W4A8_1P1D_Dummy(TestNpuAccuracyMultiNodePdSepTestCaseBase):
    """Kimi-K3-w4a8 1P1D: PD hand-off + L2/L3 HiCache, no accuracy."""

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
                "extra_backend_tag": "pd-1p1d-kimi-k3-w4a8-dummy",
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
        # L3 store client, prefill only: MemFabric TENT transport over the NPU
        # device path, independent of the PD Mooncake transfer engine.
        store_envs = {
            "MF_STORE_PROTOCOL": "device_sdma",
            "SGLANG_HICACHE_MOONCAKE_REUSE_TE": "0",
        }
        dummy_override = _build_dummy_override()

        cls.model_config = {
            "model_path": KIMI_K3_W4A8_MODEL_PATH,
            "prefill_args": [
                *COMMON_ARGS,
                *HICACHE_ARGS,
                "--hicache-storage-backend-extra-config",
                l3_config,
                "--chunked-prefill-size",
                4096,
                "--disaggregation-mode",
                "prefill",
                # Mooncake carries both the PD transfer and the L3 store,
                # matching the other multi-node mooncake PD cases.
                "--disaggregation-transfer-backend",
                "mooncake",
                "--json-model-override-args",
                dummy_override,
            ],
            "decode_args": [
                *COMMON_ARGS,
                "--disaggregation-mode",
                "decode",
                "--disaggregation-transfer-backend",
                "mooncake",
                "--json-model-override-args",
                dummy_override,
            ],
            "prefill_envs": {**COMMON_ENVS, **mooncake_envs, **store_envs},
            # Both pools register TENT transfer buffers, so the decode node
            # gets the same PD-transfer envs; the L3 store envs stay on prefill.
            "decode_envs": {**COMMON_ENVS, **mooncake_envs},
            "router_args": ["--request-timeout-secs", "10800"],
            "router_envs": {},
        }
        super().setUpClass()

    def test_npu_kimi_k3_w4a8_1p1d_basic_completion(self):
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
        metrics = run_bench_server_traffic(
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

    def test_npu_kimi_k3_w4a8_1p1d_l2_host_hit_rate(self):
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

    def test_npu_kimi_k3_w4a8_1p1d_l3_storage_hit_rate(self):
        """A working set above device+host forces hits from the L3 store."""
        # 12 groups x ~16k prefix = ~192k, above the ~144k device+host pool, so
        # evicted prefixes are dropped to the Mooncake store and read back.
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


if __name__ == "__main__":
    unittest.main()
