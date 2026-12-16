import importlib.util
import unittest

import requests

from sglang.test.ascend.e2e.gen_dataset_fixed_len import generate_gsm8k_dataset
from sglang.test.ascend.e2e.test_npu_multi_node_utils import NIC_NAME, check_role
from sglang.test.ascend.e2e.test_npu_performance_utils import (
    AISBENCHMARK,
    AISBENCHMARK_DATASET_GSM8K,
    GLM_5_3_W8A8_MODEL_PATH,
    GSM8K_DATASET_TEST_FILE,
    TestNpuPerfMultiNodePdSepTestCaseBase,
    logger,
)
from sglang.test.ascend.test_ascend_utils import (
    append_ld_library_path,
    write_memfabric_tent_conf,
)
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(
    est_time=3600,
    suite="",
    nightly=True,
    disabled="performance testcase",
)

MOONCAKE_INSTALLED = importlib.util.find_spec("mooncake") is not None
DISAGGREGATION_TRANSFER_BACKEND = "mooncake" if MOONCAKE_INSTALLED else "ascend"

# Mooncake + TENT + MemFabric, used only when mooncake is installed.
MOONCAKE_ENVS = {
    "MC_USE_TENT": "1",
    "MF_PROTOCOL": "device_sdma",
    "MF_TRANSFER_TIMEOUT": "10000",
    "ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE": "true",
}

# GLM-5.3 PD-Sep 128k1k deployment aligned with Wiki page
# "26.3.0 GLM5.3 full PD separation 128K-1K 90% cache TTFT 10s TPOT 20ms".
# The harness injects --model-path, --dist-init-addr, --node-rank and
# --disaggregation-bootstrap-port, and ASCEND_MF_STORE_URL only for the
# "ascend" backend (mooncake configures MC_TENT_CONF in setUpClass).
GLM_5_3_PD_SEP_PREFILL_ENVS = {
    "SGLANG_SET_CPU_AFFINITY": "1",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "STREAMS_PER_DEVICE": "32",
    "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": "1200",
    "SGLANG_DISAGGREGATION_WAITING_TIMEOUT": "1200",
    "SGLANG_ENABLE_SPEC_V2": "1",
    "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1",
    "DEEPEP_HCCL_BUFFSIZE": "1024",
    "SGLANG_PP_LAYER_PARTITION": "42,36",
    "DEEP_NORMAL_MODE_USE_INT8_QUANT": "1",
    "ASCEND_MF_TRANSFER_PROTOCOL": "sdma",
    "HCCL_SOCKET_IFNAME": NIC_NAME,
    "GLOO_SOCKET_IFNAME": NIC_NAME,
}

GLM_5_3_PD_SEP_DECODE_ENVS = {
    "SGLANG_SET_CPU_AFFINITY": "1",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "STREAMS_PER_DEVICE": "32",
    "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": "1200",
    "SGLANG_DISAGGREGATION_WAITING_TIMEOUT": "1200",
    "SGLANG_NPU_USE_MULTI_STREAM": "1",
    "SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS": "0",
    "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1",
    "SGLANG_ENABLE_SPEC_V2": "1",
    "DEEPEP_HCCL_BUFFSIZE": "1000",
    # MC2 padded batch size for ascend_ops low_latency decode; a rank with more
    # tokens raises ValueError. 80 covers ~200 concurrent requests at
    # --attn-dp-size 16, enough for max_concurrency=64.
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "80",
    "TASK_QUEUE_ENABLE": "0",
    "ASCEND_MF_TRANSFER_PROTOCOL": "sdma",
    "HCCL_SOCKET_IFNAME": NIC_NAME,
    "GLOO_SOCKET_IFNAME": NIC_NAME,
}

# Prefill: tp=16 x pp=2 with attn-cp=16 on 32 cards, ascend_ops MoE with the
# alltoallv prefill path. The Wiki's --disable-cuda-graph maps to
# --disable-decode-cuda-graph --disable-prefill-cuda-graph on this branch.
GLM_5_3_PD_SEP_PREFILL_ARGS = [
    "--disaggregation-mode",
    "prefill",
    "--trust-remote-code",
    "--attention-backend",
    "ascend",
    "--disaggregation-transfer-backend",
    DISAGGREGATION_TRANSFER_BACKEND,
    "--device",
    "npu",
    "--nnodes",
    2,
    "--tp-size",
    16,
    "--pp-size",
    2,
    "--enable-prefill-cp",
    "--cp-strategy",
    "interleave",
    "--attn-cp-size",
    16,
    "--chunked-prefill-size",
    16384,
    "--mem-fraction-static",
    0.86,
    "--context-length",
    200000,
    "--served-model-name",
    "glm-5",
    "--disable-decode-cuda-graph",
    "--disable-prefill-cuda-graph",
    "--max-running-requests",
    640,
    "--quantization",
    "modelslim",
    "--moe-a2a-backend",
    "ascend_ops",
    "--moe-ascend-ops-config",
    '{"prefill": "alltoallv", "decode": "low_latency"}',
    "--kv-cache-dtype",
    "int8",
    "--speculative-algorithm",
    "NEXTN",
    "--speculative-num-steps",
    3,
    "--speculative-eagle-topk",
    1,
    "--speculative-num-draft-tokens",
    4,
    "--disable-shared-experts-fusion",
    "--load-balance-method",
    "round_robin",
    "--reasoning-parser",
    "glm45",
    "--tool-call-parser",
    "glm47",
    "--enable-metrics",
]

# Decode: tp=32 x attn-dp=16 (attn-tp=2 per group) x ep=32 on 32 cards,
# ascend_ops MoE with the low_latency decode path. The Wiki's
# "--dp-size 16 --enable-dp-attention" maps to --attn-dp-size 16.
GLM_5_3_PD_SEP_DECODE_ARGS = [
    "--disaggregation-mode",
    "decode",
    "--trust-remote-code",
    "--attention-backend",
    "ascend",
    "--device",
    "npu",
    "--nnodes",
    2,
    "--tp-size",
    32,
    "--attn-dp-size",
    16,
    "--ep-size",
    32,
    "--mem-fraction-static",
    0.9,
    "--max-running-requests",
    640,
    "--quantization",
    "modelslim",
    "--served-model-name",
    "glm-5",
    "--moe-a2a-backend",
    "ascend_ops",
    "--moe-ascend-ops-config",
    '{"prefill": "alltoallv", "decode": "low_latency"}',
    "--cuda-graph-max-bs-decode",
    20,
    "--disaggregation-transfer-backend",
    DISAGGREGATION_TRANSFER_BACKEND,
    "--watchdog-timeout",
    9000,
    "--context-length",
    220000,
    "--disable-shared-experts-fusion",
    "--dtype",
    "bfloat16",
    "--kv-cache-dtype",
    "int8",
    "--load-balance-method",
    "round_robin",
    "--speculative-algorithm",
    "NEXTN",
    "--speculative-num-steps",
    5,
    "--speculative-eagle-topk",
    1,
    "--speculative-num-draft-tokens",
    6,
    "--reasoning-parser",
    "glm45",
    "--tool-call-parser",
    "glm47",
    "--enable-metrics",
]

GLM_5_3_PD_SEP_MODEL_CONFIG = {
    "model_path": GLM_5_3_W8A8_MODEL_PATH,
    "prefill_args": GLM_5_3_PD_SEP_PREFILL_ARGS,
    "decode_args": GLM_5_3_PD_SEP_DECODE_ARGS,
    "prefill_envs": GLM_5_3_PD_SEP_PREFILL_ENVS,
    "decode_envs": GLM_5_3_PD_SEP_DECODE_ENVS,
    "router_args": [],
    "router_envs": {},
}

# 128k/1k workload with 90% prefix cache hit rate. Concurrency 34 over 152
# prompts keeps the TTFT baseline at 10 s (+2% tolerance).
GLM_5_3_128K_PREFIX90_WORKLOAD = {
    "max_concurrency": 34,
    "num_prompts": 152,
    "ttft": 10000,
}

# 16k/1k workload with 0% prefix cache hit rate. run_aisbench.sh only enables
# prefix mode when repeat_rate > 0, so repeat_rate=0 uses standard perf mode
# with distinct GSM8K prompts. Measured 1570.4 token/s; baseline has ~10%
# headroom above the -2% tolerance.
GLM_5_3_16K_PREFIX0_WORKLOAD = {
    "input_len": 16384,
    "repeat_rate": 0,
    "dataset_path": "/tmp/datasets/gsm8k_in16k/test.jsonl",
    "output_token_throughput": 1400,
}


class TestNPUGLM5_3_W8A8_1P1D_32P_In128k_Out1k_Prefix90_20ms(
    TestNpuPerfMultiNodePdSepTestCaseBase
):
    """Test NPU performance for GLM-5.3-w8a8 PD separation 1p1d in128k out1k prefix90.

    Both workloads share the PD cluster from setUpClass and flush the cache
    before running. The 1M/1k prefix100 workload needs a larger context and
    lives in test_npu_glm_5_3_w8a8_1p1d_32p_in1m_out1k_prefix100.py.
    """

    model_config = GLM_5_3_PD_SEP_MODEL_CONFIG
    benchmark_tool = AISBENCHMARK
    dataset_type = AISBENCHMARK_DATASET_GSM8K
    dataset_path = None
    max_concurrency = 64
    num_prompts = 256
    input_len = 131072
    output_len = 1024
    repeat_rate = 0.9
    dp = 16
    tpot = 20
    # Measured 1323.4 token/s; baseline keeps ~10% headroom above -2% tolerance.
    output_token_throughput = 1200

    @classmethod
    def setUpClass(cls):
        prefill_envs = dict(GLM_5_3_PD_SEP_PREFILL_ENVS)
        decode_envs = dict(GLM_5_3_PD_SEP_DECODE_ENVS)
        if MOONCAKE_INSTALLED:
            mooncake_envs = {
                **MOONCAKE_ENVS,
                "MC_TENT_CONF": write_memfabric_tent_conf(),
                "LD_LIBRARY_PATH": append_ld_library_path(
                    ("memfabric_hybrid", "lib"), ("mooncake", None)
                ),
            }
            prefill_envs.update(mooncake_envs)
            decode_envs.update(mooncake_envs)
        cls.model_config = {
            **GLM_5_3_PD_SEP_MODEL_CONFIG,
            "prefill_args": list(GLM_5_3_PD_SEP_PREFILL_ARGS),
            "decode_args": list(GLM_5_3_PD_SEP_DECODE_ARGS),
            "prefill_envs": prefill_envs,
            "decode_envs": decode_envs,
        }
        super().setUpClass()

    def test_npu_glm_5_3_w8a8_1p1d_32p_in128k_out1k_prefix90_20ms(self):
        """Run NPU performance test for GLM-5.3-w8a8 PD separation"""
        self._run_workload(GLM_5_3_128K_PREFIX90_WORKLOAD)

    def test_npu_glm_5_3_w8a8_1p1d_32p_in16k_out1k_prefix0_20ms(self):
        """Run the 16k/1k prefix cache 0 workload."""
        self._generate_prefix0_dataset()
        self._run_workload(GLM_5_3_16K_PREFIX0_WORKLOAD)

    def _run_workload(self, workload=None):
        """Flush the cache, apply the workload overrides, then run the benchmark."""
        self._flush_cache()
        for name, value in (workload or {}).items():
            setattr(self, name, value)
        self.run_throughput()

    @check_role(allowed_roles=["router"])
    def _generate_prefix0_dataset(self):
        """Generate the 16k/1k GSM8K dataset in a dedicated file.

        run_aisbench only creates /tmp/datasets/test.jsonl when missing, so a
        separate file keeps this workload independent of run order.
        """
        generate_gsm8k_dataset(
            model_path=self.model_config.get("model_path"),
            source_dataset_path=GSM8K_DATASET_TEST_FILE,
            batch_size=self.num_prompts,
            input_len=GLM_5_3_16K_PREFIX0_WORKLOAD["input_len"],
            output_file=GLM_5_3_16K_PREFIX0_WORKLOAD["dataset_path"],
        )

    @check_role(allowed_roles=["router"])
    def _flush_cache(self):
        """Flush the KV cache of every prefill and decode worker."""
        response = requests.post(
            f"{self.base_url}/flush_cache", params={"timeout": 60}, timeout=180
        )
        response.raise_for_status()
        logger.info("Flushed cache: %s", response.text)


if __name__ == "__main__":
    unittest.main()
