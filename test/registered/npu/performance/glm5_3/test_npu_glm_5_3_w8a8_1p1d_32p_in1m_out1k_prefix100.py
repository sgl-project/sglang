import importlib.util
import unittest

import requests

from sglang.test.ascend.e2e.gen_dataset_fixed_len import (
    generate_gsm8k_shared_prefix_dataset,
)
from sglang.test.ascend.e2e.test_npu_multi_node_utils import NIC_NAME, check_role
from sglang.test.ascend.e2e.test_npu_performance_utils import (
    AISBENCHMARK,
    AISBENCHMARK_DATASET_GSM8K,
    GLM_5_3_W8A8_MODEL_PATH,
    GSM8K_DATASET_TRAIN_FILE,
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

# Same envs as test_npu_glm_5_3_w8a8_1p1d_32p_in128k_out1k_prefix90_20ms.py;
# only the launch args below differ.
GLM_5_3_1M_PD_SEP_PREFILL_ENVS = {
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

GLM_5_3_1M_PD_SEP_DECODE_ENVS = {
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
    # tokens raises ValueError. 80 covers 13 req/rank, far above the single
    # concurrent request here.
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "80",
    "TASK_QUEUE_ENABLE": "0",
    "ASCEND_MF_TRANSFER_PROTOCOL": "sdma",
    "HCCL_SOCKET_IFNAME": NIC_NAME,
    "GLOO_SOCKET_IFNAME": NIC_NAME,
}

# Prefill keeps the 128k/1k deployment (tp=16 x pp=2 with attn-cp=16 on 32
# cards) and only raises --context-length: CP shards the sequence and
# get_worker_info() multiplies per-rank rows by attn-cp-size, so the 626,176
# rows/rank of the 128k run admit a 1M input. --max-running-requests drops to
# 16 because ReqToTokenPool rows scale with context_len (640 rows at 1M would
# cost ~2.7 GB per rank).
GLM_5_3_1M_PD_SEP_PREFILL_ARGS = [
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
    1048576,
    "--served-model-name",
    "glm-5",
    "--disable-decode-cuda-graph",
    "--disable-prefill-cuda-graph",
    "--max-running-requests",
    16,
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

# Decode needs --dcp-size 4: the server caps requests at KV capacity, and the
# 128k run had only 317,056 tokens/rank. MLA replicates KV within an attn-tp
# group, so --attn-dp-size cannot enlarge the pool; DCP does, and 317,056 x 4
# gives ~1.27M logical tokens. A DCP group is a TP slice, so --attn-dp-size 8
# (attn-tp=4) keeps it inside one group, matching
# test_npu_glm_5_3_w8a8_1p1d_32p_dcp_gpqa.py. Check the decode startup log:
# max_total_num_tokens must be >= 262,144 (1,048,576 / 4), else use
# --dcp-size 8 with --attn-dp-size 4. --cuda-graph-max-bs-decode stays at 20;
# capture sizes are clamped to the request pool size.
GLM_5_3_1M_PD_SEP_DECODE_ARGS = [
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
    8,
    "--dcp-size",
    4,
    "--ep-size",
    32,
    "--mem-fraction-static",
    0.9,
    "--max-running-requests",
    16,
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
    1048576,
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

GLM_5_3_1M_PD_SEP_MODEL_CONFIG = {
    "model_path": GLM_5_3_W8A8_MODEL_PATH,
    "prefill_args": GLM_5_3_1M_PD_SEP_PREFILL_ARGS,
    "decode_args": GLM_5_3_1M_PD_SEP_DECODE_ARGS,
    "prefill_envs": GLM_5_3_1M_PD_SEP_PREFILL_ENVS,
    "decode_envs": GLM_5_3_1M_PD_SEP_DECODE_ENVS,
    "router_args": [],
    "router_envs": {},
}


class TestNPUGLM5_3_W8A8_1P1D_32P_In1m_Out1k_Prefix100(
    TestNpuPerfMultiNodePdSepTestCaseBase
):
    """Test NPU performance for GLM-5.3-w8a8 PD separation 1p1d 32p in1m out1k prefix100.

    The 1M/1k prefix100 workload owns its own PD cluster instead of sharing the
    one of test_npu_glm_5_3_w8a8_1p1d_32p_in128k_out1k_prefix90_20ms.py: decode
    uses --dcp-size 4 and both sides set --context-length 1048576. Not yet in
    the nightly-test-npu.yml matrix, so run it manually.
    """

    model_config = GLM_5_3_1M_PD_SEP_MODEL_CONFIG
    benchmark_tool = AISBENCHMARK
    dataset_type = AISBENCHMARK_DATASET_GSM8K
    dataset_path = "/tmp/datasets/gsm8k_in1m/test.jsonl"
    max_concurrency = 1
    num_prompts = 16
    input_len = 1048576
    output_len = 1024
    repeat_rate = 1
    dp = 8
    # No measured baseline yet, so no metric is asserted.
    tpot = None
    output_token_throughput = None

    @classmethod
    def setUpClass(cls):
        prefill_envs = dict(GLM_5_3_1M_PD_SEP_PREFILL_ENVS)
        decode_envs = dict(GLM_5_3_1M_PD_SEP_DECODE_ENVS)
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
            **GLM_5_3_1M_PD_SEP_MODEL_CONFIG,
            "prefill_args": list(GLM_5_3_1M_PD_SEP_PREFILL_ARGS),
            "decode_args": list(GLM_5_3_1M_PD_SEP_DECODE_ARGS),
            "prefill_envs": prefill_envs,
            "decode_envs": decode_envs,
        }
        super().setUpClass()

    def test_npu_glm_5_3_w8a8_1p1d_32p_in1m_out1k_prefix100(self):
        """Run the 1M/1k longest sequence workload with a 100% prefix cache hit rate."""
        self._generate_shared_prefix_dataset()
        self._flush_cache()
        self.run_throughput()

    @check_role(allowed_roles=["router"])
    def _generate_shared_prefix_dataset(self):
        """Write the shared-prefix GSM8K dataset of the 1M workload.

        run_aisbench.sh aborts if the file is missing; prefix mode builds
        prompts from --input-len, so rows only need the shared prefix.
        """
        generate_gsm8k_shared_prefix_dataset(
            model_path=self.model_config.get("model_path"),
            source_dataset_path=GSM8K_DATASET_TRAIN_FILE,
            batch_size=self.num_prompts,
            input_len=self.input_len,
            output_file=self.dataset_path,
            output_format="aisbench",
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
