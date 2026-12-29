import json
import os
import unittest

import requests

from sglang.test.ascend.e2e.test_npu_accuracy_utils import (
    TestNpuAccuracyMultiNodePdSepTestCaseBase,
)
from sglang.test.ascend.e2e.test_npu_multi_node_utils import (
    NIC_NAME,
    check_role,
    get_mooncake_master_server_address,
)
from sglang.test.ascend.e2e.test_npu_performance_utils import (
    GLM_5_3_W8A8_MODEL_PATH,
)
from sglang.test.ascend.test_ascend_utils import (
    append_ld_library_path,
    prepare_host_hugepages,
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

GLM_5_3_DCP_PD_SEP_PREFILL_ENVS = {
    "SGLANG_SET_CPU_AFFINITY": "1",
    "TRANSFORMERS_VERBOSITY": "error",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "STREAMS_PER_DEVICE": "32",
    "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": "1200",
    "SGLANG_DISAGGREGATION_WAITING_TIMEOUT": "1200",
    # "SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER": "1",
    "TASK_QUEUE_ENABLE": "2",
    "ENABLE_PROFILING": "0",
    # "DEEPEP_HCCL_BUFFSIZE": "2500",
    "SGLANG_PP_LAYER_PARTITION": "18,20,24,16",
    # "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "128",
    # "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1",
    "SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK": "0",
    # "SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX": "1",
    "HCCL_SOCKET_IFNAME": NIC_NAME,
    "GLOO_SOCKET_IFNAME": NIC_NAME,
    # The prefill ranks finish Mooncake store setup minutes apart; the HiCache
    # sync groups are built over a world HCCL domain right after, so the
    # default 120s connect timeout would expire on the early ranks. When a
    # node lacks 1GB hugepages and falls back to 2MB pages, one rank's L3
    # initialization can take >1800s, so keep a wider timeout margin.
    "HCCL_CONNECT_TIMEOUT": "3600",
    "HCCL_EXEC_TIMEOUT": "3600",
    # L3 store client: MemFabric TENT transport over the NPU device path. The
    # store endpoint travels in the extra-config JSON and MC_TENT_CONF, both
    # built in setUpClass.
    "MF_STORE_PROTOCOL": "device_sdma",
    # Keep the storage engine independent of the PD Mooncake transfer engine.
    "SGLANG_HICACHE_MOONCAKE_REUSE_TE": "0",
}

GLM_5_3_DCP_PD_SEP_DECODE_ENVS = {
    "SGLANG_SET_CPU_AFFINITY": "1",
    "TRANSFORMERS_VERBOSITY": "error",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "STREAMS_PER_DEVICE": "32",
    "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": "1200",
    "SGLANG_DISAGGREGATION_WAITING_TIMEOUT": "1200",
    # "SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER": "1",
    "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1",
    # "DEEPEP_HCCL_BUFFSIZE": "1600",
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "16",
    "TASK_QUEUE_ENABLE": "0",
    # "SGLANG_NPU_USE_MULTI_STREAM": "1",
    "HCCL_SOCKET_IFNAME": NIC_NAME,
    "GLOO_SOCKET_IFNAME": NIC_NAME,
}

GLM_5_3_DCP_PD_SEP_PREFILL_ARGS = [
    "--disaggregation-mode",
    "prefill",
    "--nnodes",
    2,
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
    # A fixed --hicache-size 80 allocated ~88 GB of host pool per rank, which
    # exhausted the host huge pages and made the Mooncake store's HalMemCreate
    # fall back to 2MB pages (12+ minutes per rank, or a hard hang).
    "--hicache-ratio",
    1.2,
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

GLM_5_3_DCP_PD_SEP_DECODE_ARGS = [
    "--disaggregation-mode",
    "decode",
    "--nnodes",
    2,
    "--tp-size",
    32,
    "--attn-dp-size",
    8,
    "--dcp-size",
    4,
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

GLM_5_3_DCP_PD_SEP_MODEL_CONFIG = {
    "model_path": GLM_5_3_W8A8_MODEL_PATH,
    "prefill_args": GLM_5_3_DCP_PD_SEP_PREFILL_ARGS,
    "decode_args": GLM_5_3_DCP_PD_SEP_DECODE_ARGS,
    "prefill_envs": GLM_5_3_DCP_PD_SEP_PREFILL_ENVS,
    "decode_envs": GLM_5_3_DCP_PD_SEP_DECODE_ENVS,
    "router_args": [
        "--request-timeout-secs",
        7200,
        "--disable-circuit-breaker",
    ],
    "router_envs": {},
}

PD_WARMUP_TIMEOUT = 120


def assert_pd_service_warmup(host, port, model_name, timeout=PD_WARMUP_TIMEOUT):
    """Fail fast when the PD KV transfer path cannot serve a request.

    With the mooncake transfer backend and DCP, the prefill bootstrap thread can
    die before any KV transfer starts. The first request then blocks until
    SGLANG_DISAGGREGATION_WAITING_TIMEOUT (1200s) and evalscope keeps retrying,
    which can waste hours of machine time. One short request bounds the failure
    to `timeout` seconds.
    """
    try:
        response = requests.post(
            f"http://{host}:{port}/v1/chat/completions",
            json={
                "model": model_name,
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 8,
                "temperature": 0,
                "stream": False,
            },
            timeout=timeout,
        )
    except requests.exceptions.RequestException as e:
        raise AssertionError(
            f"PD warmup request did not finish within {timeout}s: {e!r}. "
            "The KV transfer path is likely broken."
        ) from e

    if response.status_code != 200:
        raise AssertionError(
            f"PD warmup request failed with HTTP {response.status_code}: "
            f"{response.text[:500]}"
        )
    if not response.json().get("choices"):
        raise AssertionError(
            f"PD warmup request returned no choices: {response.text[:500]}"
        )


# DCP variant (EPLB currently disabled, see the commented blocks above)
# 4-node PD separation, prefill dp8 + pp4, decode tp32/dp8/dcp4,
# GLM-5.3-w8a8
# MoE A2A backend: ascend_ops (prefill=alltoallv, decode=low_latency) on both P and D
class TestNPUGLM5_3_W8A8_1P1D_DCP_GPQA(TestNpuAccuracyMultiNodePdSepTestCaseBase):
    """Test NPU accuracy for GLM-5.3-w8a8 PD separation 1p1d with DCP on gpqa_diamond"""

    model_config = GLM_5_3_DCP_PD_SEP_MODEL_CONFIG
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
    generation_config = {
        "max_tokens": 131072,
        "temperature": 1.0,
        "top_p": 0.95,
    }

    @classmethod
    def setUpClass(cls):
        if "prefill" in os.getenv("HOSTNAME", ""):
            # Prefill nodes allocate 1GB hugepages for the L3 MemFabric store
            # (16 ranks x 4 GiB = 64 GiB per node). Print diagnostics and
            # best-effort cleanup/reserve before launching the server; the
            # helper only warns on insufficiency and never fails fast.
            prepare_host_hugepages(target_gb=64)
        # The Mooncake disaggregation transfer backend runs on both the prefill
        # and the decode node, so both get the TENT config and the
        # memfabric/mooncake library path of this pod. Only the prefill node
        # runs the L3 store client: the store config is one JSON passed through
        # --hicache-storage-backend-extra-config (once it carries
        # master_server_address the client ignores the MOONCAKE_* env vars).
        # The master runs on the first prefill pod; each scheduler rank
        # contributes global_segment_size // (tp_size * pp_size), so 16gb over
        # tp8 x pp4 = 32 ranks gives 512 MiB per rank. Those 32 ranks span the
        # 2 prefill nodes, i.e. 16 ranks and ~8 GiB per node, matching the
        # other NPU L3 cases without starving the L2 host pool.
        l3_config = json.dumps(
            {
                "master_server_address": get_mooncake_master_server_address(),
                "metadata_server": "P2PHANDSHAKE",
                "protocol": "ascend",
                "global_segment_size": "16gb",
                "local_hostname": resolve_local_ip(),
                "extra_backend_tag": "pd-1p1d-glm5.3-w8a8-dcp",
            }
        )
        mooncake_envs = {
            # TENT transport over the NPU device path.
            "MC_USE_TENT": "1",
            "MF_PROTOCOL": "device_sdma",
            "MF_TRANSFER_TIMEOUT": "10000",
            "ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE": "true",
            "MC_TENT_CONF": write_memfabric_tent_conf(),
            "LD_LIBRARY_PATH": append_ld_library_path(
                ("memfabric_hybrid", "lib"), ("mooncake", None)
            ),
        }
        cls.model_config = {
            **GLM_5_3_DCP_PD_SEP_MODEL_CONFIG,
            "prefill_args": [
                *GLM_5_3_DCP_PD_SEP_MODEL_CONFIG["prefill_args"],
                "--hicache-storage-backend-extra-config",
                l3_config,
            ],
            "prefill_envs": {
                **GLM_5_3_DCP_PD_SEP_MODEL_CONFIG["prefill_envs"],
                **mooncake_envs,
            },
            "decode_envs": {
                **GLM_5_3_DCP_PD_SEP_MODEL_CONFIG["decode_envs"],
                **mooncake_envs,
            },
        }
        super().setUpClass()

    @check_role(allowed_roles=["router"])
    def run_accuracy(self):
        model_name = os.path.basename(self.model_config.get("model_path"))
        assert_pd_service_warmup(self.host, self.port, model_name)
        super().run_accuracy()

    def test_npu_glm_5_3_w8a8_1p1d_dcp_gpqa(self):
        """Run NPU accuracy test for GLM-5.3-w8a8 PD separation 1p1d with DCP on gpqa_diamond"""
        self.run_accuracy()


if __name__ == "__main__":
    unittest.main()
