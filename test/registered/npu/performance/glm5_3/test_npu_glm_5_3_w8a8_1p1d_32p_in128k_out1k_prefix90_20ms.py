import unittest

import requests

from sglang.test.ascend.e2e.test_npu_multi_node_utils import NIC_NAME, check_role
from sglang.test.ascend.e2e.test_npu_performance_utils import (
    AISBENCHMARK,
    AISBENCHMARK_DATASET_GSM8K,
    GLM_5_3_W8A8_MODEL_PATH,
    GSM8K_DATASET_TEST_FILE,
    TestNpuPerfMultiNodePdSepTestCaseBase,
    generate_gsm8k_dataset,
    logger,
)
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(
    est_time=5400,
    suite="",
    nightly=True,
    disabled="performance testcase",
)

# Environment variables and launch arguments for the GLM-5.3 PD-Sep 128k1k
# deployment, aligned with the launch script of the Wiki page
# "26.3.0 GLM5.3 full PD separation 128K-1K 90% cache TTFT 10s TPOT 20ms".
# ASCEND_MF_STORE_URL is injected by the test harness.
GLM_5_3_PD_SEP_PREFILL_ENVS = {
    "SGLANG_SET_CPU_AFFINITY": "1",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "STREAMS_PER_DEVICE": "32",
    "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": "1200",
    "SGLANG_DISAGGREGATION_WAITING_TIMEOUT": "1200",
    "SGLANG_ENABLE_SPEC_V2": "1",
    "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1",
    "DEEPEP_HCCL_BUFFSIZE": "1024",
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "16384",
    "SGLANG_PP_LAYER_PARTITION": "42,36",
    "DEEPEP_HYBRID_DEPLOYMENT": "1",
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
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "80",
    "TASK_QUEUE_ENABLE": "0",
    "ASCEND_MF_TRANSFER_PROTOCOL": "sdma",
    "HCCL_SOCKET_IFNAME": NIC_NAME,
    "GLOO_SOCKET_IFNAME": NIC_NAME,
}

# Prefill uses tp=16 x pp=2 with attn-cp=16 on 32 cards, and ascend_fuseep
# mode 2 (DEEPEP_HYBRID_DEPLOYMENT=1). --model-path, --dist-init-addr,
# --node-rank and --disaggregation-bootstrap-port are injected by the test
# harness. The Wiki's --disable-cuda-graph is spelled
# --disable-decode-cuda-graph --disable-prefill-cuda-graph on this branch.
GLM_5_3_PD_SEP_PREFILL_ARGS = [
    "--disaggregation-mode",
    "prefill",
    "--trust-remote-code",
    "--attention-backend",
    "ascend",
    "--disaggregation-transfer-backend",
    "ascend",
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
    "ascend_fuseep",
    "--fuseep-mode",
    2,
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

# Decode uses tp=32 x attn-dp=16 (attn-tp=2 per group) x ep=32 on 32 cards,
# and deepep low_latency mode. The Wiki's "--dp-size 16
# --enable-dp-attention" is spelled --attn-dp-size 16 on this branch.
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
    "deepep",
    "--deepep-mode",
    "low_latency",
    "--cuda-graph-max-bs-decode",
    20,
    "--disaggregation-transfer-backend",
    "ascend",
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

# 16k/1k workload with a 0% prefix cache hit rate. run_aisbench.sh only enters
# the aisbench prefix mode when repeat_rate > 0, so repeat_rate=0 runs the
# standard perf mode, where every prompt is a different GSM8K question.
GLM_5_3_16K_PREFIX0_WORKLOAD = {
    "input_len": 16384,
    "repeat_rate": 0,
    "dataset_path": "/tmp/datasets/gsm8k_in16k/test.jsonl",
    # No measured baseline yet for this workload, so only the TPOT baseline is checked.
    "output_token_throughput": None,
}


class TestNPUGLM5_3_W8A8_1P1D_32P_In128k_Out1k_Prefix90_20ms(
    TestNpuPerfMultiNodePdSepTestCaseBase
):
    """Test NPU performance for GLM-5.3-w8a8 PD separation 1p1d in128k out1k prefix90

    The 128k/1k prefix90 and 16k/1k prefix cache 0 workloads share the PD
    cluster started in setUpClass, and each one flushes the cache before it runs.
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
    output_token_throughput = 800

    def test_npu_glm_5_3_w8a8_1p1d_32p_in128k_out1k_prefix90_20ms(self):
        """Run NPU performance test for GLM-5.3-w8a8 PD separation"""
        self._run_workload()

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
        """Write the GSM8K dataset of the 16k/1k prefix cache 0 workload.

        run_aisbench generates /tmp/datasets/test.jsonl only when the file is
        missing, so that file keeps the input_len of the first workload run in
        the job. A dedicated file keeps this workload independent of the order.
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
