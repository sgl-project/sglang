import importlib.util
import unittest

import requests

from sglang.test.ascend.e2e.gen_dataset_fixed_len import generate_gsm8k_dataset
from sglang.test.ascend.e2e.test_npu_multi_node_utils import NIC_NAME, check_role
from sglang.test.ascend.e2e.test_npu_performance_utils import (
    AISBENCHMARK,
    AISBENCHMARK_DATASET_GSM8K,
    GLM_5_3_FLASH_W8A8_MODEL_PATH,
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

# GLM-5.3-Flash PD-Sep 128k1k envs aligned with the "performance-optimal"
# launch script of the Wiki "GLM5.3-FLASH-1P1D" page.
GLM_5_3_FLASH_PD_SEP_COMMON_ENVS = {
    "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1",
    "SGLANG_OPT_USE_TILELANG_MHC_PRE": "False",
    "SGLANG_OPT_USE_TILELANG_MHC_POST": "False",
    "HCCL_SOCKET_IFNAME": NIC_NAME,
    "GLOO_SOCKET_IFNAME": NIC_NAME,
    "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": "1200",
    "SGLANG_DISAGGREGATION_WAITING_TIMEOUT": "1200",
    "TORCH_TRANSFER_TO_NPU": "1",
    "TORCHINDUCTOR_NPU_BACKEND": "ascendc",
}

GLM_5_3_FLASH_PD_SEP_PREFILL_ENVS = {
    **GLM_5_3_FLASH_PD_SEP_COMMON_ENVS,
    "HCCL_BUFFSIZE": "1200",
    "DEEPEP_HCCL_BUFFSIZE": "1200",
    "DEEPEP_NORMAL_LONG_SEQ_ROUND": "128",
    "DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS": "1024",
    "DEEP_NORMAL_MODE_USE_INT8_QUANT": "1",
    "HCCL_IF_BASE_PORT": "61000",
}

GLM_5_3_FLASH_PD_SEP_DECODE_ENVS = {
    **GLM_5_3_FLASH_PD_SEP_COMMON_ENVS,
    "HCCL_BUFFSIZE": "512",
    "DEEPEP_HCCL_BUFFSIZE": "512",
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "32",
    "SGLANG_ENABLE_SPEC_V2": "1",
    "SGLANG_SPEC_ENABLE_OVERLAP_REFLOW": "1",
    "SGLANG_NPU_USE_MULTI_STREAM": "1",
    "TASK_QUEUE_ENABLE": "0",
    "HCCL_IF_BASE_PORT": "61010",
}

# NEXTN (MTP) speculative args shared by prefill and decode. The MTP draft is
# W8A8_DYNAMIC in the checkpoint; do NOT set
# --speculative-draft-model-quantization unquant, it inherits --quantization
# modelslim by default.
GLM_5_3_FLASH_PD_SEP_SPECULATIVE_ARGS = [
    "--speculative-draft-model-path",
    GLM_5_3_FLASH_W8A8_MODEL_PATH,
    "--speculative-algorithm",
    "NEXTN",
    "--speculative-num-steps",
    5,
    "--speculative-eagle-topk",
    1,
    "--speculative-num-draft-tokens",
    6,
]

# Shared by prefill and decode; the harness injects --model-path,
# --disaggregation-bootstrap-port and --dist-init-addr.
GLM_5_3_FLASH_PD_SEP_COMMON_ARGS = [
    *GLM_5_3_FLASH_PD_SEP_SPECULATIVE_ARGS,
    "--quantization",
    "modelslim",
    "--kv-cache-dtype",
    "int8",
    "--indexer-kv-cache-dtype",
    "int8",
    "--device",
    "npu",
    "--disaggregation-transfer-backend",
    DISAGGREGATION_TRANSFER_BACKEND,
    "--attention-backend",
    "ascend",
    "--trust-remote-code",
    "--disable-multimodal",
    "--served-model-name",
    "GLM-NEXT",
    "--nnodes",
    1,
    "--moe-a2a-backend",
    "ascend_ops",
    "--moe-ascend-ops-config",
    '{"prefill": "alltoallv", "decode": "low_latency"}',
    "--load-balance-method",
    "round_robin",
    "--page-size",
    128,
    "--watchdog-timeout",
    9000,
    # NPU DSA KPool widens the logical page to 512, so the mamba track
    # interval must be a multiple of 512 to land on the radix grid.
    "--mamba-track-interval",
    512,
    "--reasoning-parser",
    "glm45",
    "--tool-call-parser",
    "glm47",
]

# Prefill: tp=4 x pp=4 with attn-dp=2 on 16 cards, ascend_ops alltoallv.
GLM_5_3_FLASH_PD_SEP_PREFILL_ARGS = [
    *GLM_5_3_FLASH_PD_SEP_COMMON_ARGS,
    "--disaggregation-mode",
    "prefill",
    "--tp-size",
    4,
    "--pp-size",
    4,
    "--attn-dp-size",
    2,
    "--enable-dp-lm-head",
    "--mem-fraction-static",
    0.78,
    "--max-running-requests",
    32,
    "--chunked-prefill-size",
    16384,
    "--max-prefill-tokens",
    16384,
    "--enable-hierarchical-cache",
    "--hicache-io-backend",
    "kernel_ascend",
    "--hicache-mem-layout",
    "page_first",
    "--hicache-write-policy",
    "write_through",
    "--hicache-ratio",
    1.5,
]

# Decode: tp=16 x attn-dp=16 with ascend_ops low_latency.
GLM_5_3_FLASH_PD_SEP_DECODE_ARGS = [
    *GLM_5_3_FLASH_PD_SEP_COMMON_ARGS,
    "--disaggregation-mode",
    "decode",
    "--disaggregation-decode-enable-radix-cache",
    "--tp-size",
    16,
    "--pp-size",
    1,
    "--attn-dp-size",
    16,
    "--mem-fraction-static",
    0.85,
    "--max-running-requests",
    64,
    "--cuda-graph-max-bs-decode",
    16,
]

# Harness injects --no-tokenizer / --worker-urls /
# --stale-request-timeout-secs; --request-timeout-secs mirrors the Wiki.
GLM_5_3_FLASH_PD_SEP_MODEL_CONFIG = {
    "model_path": GLM_5_3_FLASH_W8A8_MODEL_PATH,
    "prefill_args": GLM_5_3_FLASH_PD_SEP_PREFILL_ARGS,
    "decode_args": GLM_5_3_FLASH_PD_SEP_DECODE_ARGS,
    "prefill_envs": GLM_5_3_FLASH_PD_SEP_PREFILL_ENVS,
    "decode_envs": GLM_5_3_FLASH_PD_SEP_DECODE_ENVS,
    "router_args": [
        "--request-timeout-secs",
        7200,
        "--retry-max-attempts",
        1,
    ],
    "router_envs": {},
}

# 16k/1k workload with 0% prefix cache hit rate. run_aisbench.sh only enables
# prefix mode when repeat_rate > 0, so repeat_rate=0 uses standard perf mode
# with distinct GSM8K prompts. Measured 812.2 token/s; baseline has ~10%
# headroom above the -2% tolerance.
GLM_5_3_FLASH_16K_PREFIX0_WORKLOAD = {
    "input_len": 16384,
    "repeat_rate": 0,
    "dataset_path": "/tmp/datasets/gsm8k_in16k/test.jsonl",
    "output_token_throughput": 740,
}


class TestNPUGLM5_3_FLASH_W8A8_1P1D_16P_In128k_Out1k_Prefix90_20ms(
    TestNpuPerfMultiNodePdSepTestCaseBase
):
    """Test NPU performance for GLM-5.3-Flash-w8a8 PD separation 1p1d 16p in128k out1k prefix90.

    Both workloads share the PD cluster from setUpClass and flush the cache
    before running. The 1M/1k prefix100 workload lives in
    test_npu_glm_5_3_flash_w8a8_1p1d_16p_in1m_out1k_prefix100.py.
    """

    model_config = GLM_5_3_FLASH_PD_SEP_MODEL_CONFIG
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
    # Measured 826.5 token/s; baseline keeps ~10% headroom above -2% tolerance.
    output_token_throughput = 740

    @classmethod
    def setUpClass(cls):
        common_envs = dict(GLM_5_3_FLASH_PD_SEP_COMMON_ENVS)
        if MOONCAKE_INSTALLED:
            common_envs.update(MOONCAKE_ENVS)
            common_envs["MC_TENT_CONF"] = write_memfabric_tent_conf()
            common_envs["LD_LIBRARY_PATH"] = append_ld_library_path(
                ("memfabric_hybrid", "lib"), ("mooncake", None)
            )
        cls.model_config = {
            **GLM_5_3_FLASH_PD_SEP_MODEL_CONFIG,
            "prefill_args": list(GLM_5_3_FLASH_PD_SEP_PREFILL_ARGS),
            "decode_args": list(GLM_5_3_FLASH_PD_SEP_DECODE_ARGS),
            "prefill_envs": {
                **common_envs,
                **GLM_5_3_FLASH_PD_SEP_PREFILL_ENVS,
            },
            "decode_envs": {
                **common_envs,
                **GLM_5_3_FLASH_PD_SEP_DECODE_ENVS,
            },
        }
        super().setUpClass()

    def test_npu_glm_5_3_flash_w8a8_1p1d_16p_in128k_out1k_prefix90_20ms(self):
        """Run NPU performance test for GLM-5.3-Flash-w8a8 PD separation 1p1d 16p"""
        self._run_workload()

    def test_npu_glm_5_3_flash_w8a8_1p1d_16p_in16k_out1k_prefix0_20ms(self):
        """Run the 16k/1k prefix cache 0 workload."""
        self._generate_prefix0_dataset()
        self._run_workload(GLM_5_3_FLASH_16K_PREFIX0_WORKLOAD)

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
            input_len=GLM_5_3_FLASH_16K_PREFIX0_WORKLOAD["input_len"],
            output_file=GLM_5_3_FLASH_16K_PREFIX0_WORKLOAD["dataset_path"],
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
