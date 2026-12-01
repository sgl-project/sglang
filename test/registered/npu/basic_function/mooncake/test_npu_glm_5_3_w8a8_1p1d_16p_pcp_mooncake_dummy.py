"""Dummy-weight GLM-5.3-w8a8 PCP 1P1D PD-separation test on two A3 nodes.

The real PCP release case needs four nodes (prefill TP8 x PP4 + attn-CP8 over
two nodes, decode TP32 over two nodes). This case builds a structurally
truncated, randomly initialized copy and keeps the prefill shape identical
(two prefill nodes, TP8 x PP4, attn-CP8), while decode runs TP16 on one node:

* ``--load-format dummy`` skips the checkpoint and random-initializes weights;
* ``--json-model-override-args`` shrinks the routed-expert layout (288 -> 32
  routed experts, 2048 -> 512 MoE intermediate) and turns quantization off, so
  the random weights are plain bf16 instead of the modelslim w8a8 layout. The
  decoder keeps all 45 layers and its full hybrid layout (34 KDA linear
  attention layers + 11 DeepSeek sparse attention layers): the layer lists,
  ``indexer_types`` and ``linear_attn_config.kda_layers`` indices are
  per-layer, so truncating them is not a shape-only change.

NEXTN speculative decoding stays enabled; its MTP layer is part of the target
checkpoint and is randomly initialized by the same dummy load.

It does NOT measure accuracy. It covers PD hand-off, streaming serving, and the
L2 host / L3 Mooncake HiCache tiers through the same GSP workload and pool
geometry as the real-weight case (3 groups x 32 prompts x 32k input at
concurrency 32, ``--hicache-ratio 1.2``, 65536 device tokens).

Release wiring: ``.github/workflows/release-model-data-npu.yml`` collects THIS
dummy case as the GLM-5.3 perf entry; the 32p real-weight case stays out of
that workflow.

Repro configuration: prefill runs the production shape (2 nodes, TP8 x PP4,
attn-CP8 with the interleave strategy) on dummy bf16 weights. That shape is
what may reproduce the prefill-CP trap: an NPU AIV host->device copy at model
init (EE1011 unregistered host pointer -> MTE invalid GM address -> aicore
exception / ACL 507015) that kills the prefill scheduler. If this runs, the
trigger needs the single-node PP2 shape; if it traps, the bug is bf16 +
prefill CP regardless of the node count. Decode keeps TP16 on one node.

Resource assumption: ``prefill_size=2``, ``decode_size=1``, ``router_size=1``
(16 cards per A3 node). Tune the ``DUMMY_*`` knobs below if the dummy model
still does not fit.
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

logger = logging.getLogger(__name__)

register_npu_ci(
    est_time=2400,
    suite="",
    nightly=True,
)

# Multi-node topology, read by run_npu_e2e_test.py with ast.literal_eval (the
# case is never imported on the CPU runner): 1P1D with one router node, two
# prefill nodes (TP8 x PP4) and one decode node (TP16).
NPU_TEST_RESOURCE_INFO = {
    "prefill_decode_deployment": "separation",
    "prefill_size": 2,
    "decode_size": 1,
    "router_size": 1,
}

# --- Truncation knobs -------------------------------------------------------
# Only the routed-expert layout is shrunk. The 45-layer hybrid decoder (and its
# per-layer type / index lists) stays intact, and NEXTN keeps its MTP layer.
DUMMY_NUM_EXPERTS = 32
DUMMY_MOE_INTERMEDIATE_SIZE = 512

GLM_5_3_PCP_PD_SEP_PREFILL_ENVS = {
    "SGLANG_SET_CPU_AFFINITY": "1",
    "TRANSFORMERS_VERBOSITY": "error",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "STREAMS_PER_DEVICE": "32",
    "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": "1200",
    "SGLANG_DISAGGREGATION_WAITING_TIMEOUT": "1200",
    "TASK_QUEUE_ENABLE": "2",
    "ENABLE_PROFILING": "0",
    "SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK": "0",
    "HCCL_SOCKET_IFNAME": NIC_NAME,
    "GLOO_SOCKET_IFNAME": NIC_NAME,
    # The 16 prefill ranks finish Mooncake store setup tens of seconds apart;
    # the HiCache sync groups are built over a world HCCL domain right after,
    # so the default 120s connect timeout would expire on the early ranks.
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
    "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1",
    "SGLANG_ENABLE_SPEC_V2": "1",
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

# Shared launch arguments. TP/PP/CP/DP live on the per-pool lists so they can
# mirror the production deployment on one node per pool.
GLM_5_3_PCP_PD_SEP_COMMON_ARGS = [
    "--trust-remote-code",
    "--device",
    "npu",
    "--attention-backend",
    "ascend",
    "--dtype",
    "bfloat16",
    # Random weights: the real w8a8 checkpoint is not read.
    "--load-format",
    "dummy",
    "--served-model-name",
    "glm-5.3-w8a8",
    "--reasoning-parser",
    "glm45",
    "--tool-call-parser",
    "glm47",
    "--enable-metrics",
    "--enable-cache-report",
    "--context-length",
    220000,
    "--tokenizer-worker-num",
    16,
    "--moe-a2a-backend",
    "ascend_ops",
    "--moe-ascend-ops-config",
    '{"prefill": "alltoallv", "decode": "low_latency"}',
    "--disable-shared-experts-fusion",
    "--load-balance-method",
    "round_robin",
    "--watchdog-timeout",
    9000,
    "--speculative-algorithm",
    "NEXTN",
    "--speculative-num-steps",
    3,
    "--speculative-eagle-topk",
    1,
    "--speculative-num-draft-tokens",
    4,
]

GLM_5_3_PCP_PD_SEP_PREFILL_ARGS = [
    *GLM_5_3_PCP_PD_SEP_COMMON_ARGS,
    "--disaggregation-mode",
    "prefill",
    # Production prefill shape: TP8 x PP4 across two nodes, attn-CP8 with the
    # interleave strategy. Kept identical here so the dummy bf16 weights hit
    # the same prefill-CP path that is suspected of the AIV copy trap.
    "--nnodes",
    2,
    "--tp-size",
    8,
    "--pp-size",
    4,
    "--attn-cp-size",
    8,
    "--enable-prefill-cp",
    "--cp-strategy",
    "interleave",
    "--mem-fraction-static",
    0.88,
    "--max-running-requests",
    64,
    "--chunked-prefill-size",
    8192,
    "--max-prefill-tokens",
    65536,
    "--enable-dp-lm-head",
    "--moe-dense-tp",
    1,
    "--disable-decode-cuda-graph",
    "--disable-prefill-cuda-graph",
    "--disaggregation-transfer-backend",
    "mooncake",
    # Same HiCache device pool as the real-weight case; the GSP bench overflows
    # it (and the 1.2x host pool) so evictions reach the L3 store.
    "--max-total-tokens",
    65536,
    "--enable-hierarchical-cache",
    "--hicache-io-backend",
    "kernel_ascend",
    "--hicache-ratio",
    1.2,
    # The dummy case runs bf16 KV (no modelslim quantization). With
    # kernel_ascend plus the page_first layout the NPU AIV host<->device copy
    # handed a non-registered host pointer to MTE and killed the scheduler
    # (aicore exception, ACL 507015); the DCP dummy passes with layer_first, so
    # use the same layout here. The real-weight case keeps page_first.
    "--hicache-mem-layout",
    "layer_first",
    "--hicache-write-policy",
    "write_through",
    "--hicache-storage-prefetch-policy",
    "wait_complete",
    "--hicache-storage-backend",
    "mooncake",
]

GLM_5_3_PCP_PD_SEP_DECODE_ARGS = [
    *GLM_5_3_PCP_PD_SEP_COMMON_ARGS,
    "--disaggregation-mode",
    "decode",
    # Production decode is TP32 with attention DP8 across two nodes; one node
    # keeps attention DP8 with TP16 (16 cards).
    "--tp-size",
    16,
    "--attn-dp-size",
    8,
    "--ep-size",
    16,
    "--mem-fraction-static",
    0.88,
    "--max-running-requests",
    48,
    "--cuda-graph-max-bs-decode",
    8,
    "--disaggregation-transfer-backend",
    "mooncake",
]


def _build_dummy_override():
    """Build the model-override JSON that shrinks GLM-5.3 for a dummy run.

    Only the routed-expert layout is reduced and the quantization config is
    pinned off. The text decoder keeps its full 45 layers: the attention-type
    lists (``layer_types``, ``indexer_types``, ``mlp_layer_types``) and the
    ``linear_attn_config`` layer indices are per-layer, so truncating the
    layer count is not a shape-only change.
    """
    with open(
        os.path.join(GLM_5_3_W8A8_MODEL_PATH, "config.json"),
        encoding="utf-8",
    ) as f:
        raw = json.load(f)

    text_override = {
        "n_routed_experts": DUMMY_NUM_EXPERTS,
        "moe_intermediate_size": DUMMY_MOE_INTERMEDIATE_SIZE,
        # The real checkpoint is quantized through --quantization modelslim on
        # the command line (which the dummy case drops); pin the config value
        # off so a variant that also carries quantization_config stays bf16
        # under --load-format dummy.
        "quantization_config": None,
    }

    if "text_config" in raw:
        return json.dumps({"text_config": text_override, "quantization_config": None})
    return json.dumps(text_override)


class TestNPUGlm53W8A8PCPPDSEPDummy(TestNpuAccuracyMultiNodePdSepTestCaseBase):
    """GLM-5.3-w8a8 PCP 1P1D: PD hand-off + L2/L3 HiCache, no accuracy."""

    # Mirrors the real-weight HiCache check: the L2 host and L3 storage tiers
    # must both see traffic, and every one of the 3 x 32 requests must succeed
    # (a dropped request skews the hit-rate accounting).
    min_hit_rate_pcts = {"host": 0, "storage": 0}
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
                "global_segment_size": "16gb",
                "local_hostname": resolve_local_ip(),
                "extra_backend_tag": "pd-1p1d-glm5.3-w8a8-pcp-dummy",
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
        dummy_override = _build_dummy_override()

        cls.model_config = {
            "model_path": GLM_5_3_W8A8_MODEL_PATH,
            "prefill_args": [
                *GLM_5_3_PCP_PD_SEP_PREFILL_ARGS,
                "--hicache-storage-backend-extra-config",
                l3_config,
                "--json-model-override-args",
                dummy_override,
            ],
            "decode_args": [
                *GLM_5_3_PCP_PD_SEP_DECODE_ARGS,
                "--json-model-override-args",
                dummy_override,
            ],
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

    def test_npu_glm_5_3_w8a8_1p1d_16p_pcp_basic_completion(self):
        """A streaming chat request must survive the prefill -> decode hand-off.

        The weights are random, so only the streaming path is checked here; the
        cache-report benches below are what validate HiCache behaviour.
        """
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

        logger.info(
            "basic completion result: status=%s chunks=%d finish_reason=%s "
            "output=%r",
            resp.status_code,
            len(chunks),
            finish_reasons,
            "".join(output),
        )
        self.assertGreater(
            len(chunks), 1, "streaming completion returned no incremental chunks"
        )

    def test_npu_glm_5_3_w8a8_1p1d_16p_pcp_l2_l3_hit_rate(self):
        """Run the 32k GSP bench; assert_metrics checks the host and storage hit rates"""

        metrics = run_bench_serving(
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
