import importlib.util
import unittest

import requests

from sglang.test.ascend.e2e.test_npu_multi_node_utils import NIC_NAME, check_role
from sglang.test.ascend.e2e.test_npu_performance_utils import (
    AISBENCHMARK,
    AISBENCHMARK_DATASET_GSM8K,
    GLM_5_3_FLASH_W8A8_MODEL_PATH,
    GSM8K_DATASET_TEST_FILE,
    GSM8K_DATASET_TRAIN_FILE,
    TestNpuPerfMultiNodePdSepTestCaseBase,
    generate_gsm8k_dataset,
    generate_gsm8k_shared_prefix_dataset,
    logger,
)
from sglang.test.ascend.test_ascend_utils import (
    append_ld_library_path,
    write_memfabric_tent_conf,
)
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(
    est_time=5400,
    suite="",
    nightly=True,
    disabled="performance testcase",
)

MOONCAKE_INSTALLED = importlib.util.find_spec("mooncake") is not None
DISAGGREGATION_TRANSFER_BACKEND = "mooncake" if MOONCAKE_INSTALLED else "ascend"

# Mooncake + TENT + MemFabric, only used when the Mooncake package is present.
MOONCAKE_ENVS = {
    "MC_USE_TENT": "1",
    "MF_PROTOCOL": "device_sdma",
    "MF_TRANSFER_TIMEOUT": "10000",
    "ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE": "true",
}

# Common environment variables for GLM-5.3-Flash PD-Sep 128k1k deployment,
# aligned with the "performance-optimal" launch script of the Wiki
# "GLM5.3-FLASH-1P1D" page.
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

# NEXTN (MTP) speculative arguments shared by the prefill and decode nodes,
# aligned with the "performance-optimal" launch script of the Wiki
# "GLM5.3-FLASH-1P1D" page. The MTP draft layer is W8A8_DYNAMIC in the
# checkpoint; do NOT set --speculative-draft-model-quantization unquant, the
# draft inherits --quantization modelslim by default.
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

# Arguments shared by the prefill and decode nodes. --model-path,
# --disaggregation-bootstrap-port and --dist-init-addr are injected by the
# test harness.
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

# Prefill uses tp=4 x pp=4 with attn-dp=2 on 16 cards, and ascend_ops
# alltoallv mode.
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

# Decode uses tp=16 x attn-dp=16 with ascend_ops low_latency mode.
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

# The harness injects --no-tokenizer / --worker-urls /
# --stale-request-timeout-secs into the router command; the stale timeout
# mirrors --request-timeout-secs, as in the Wiki router command.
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

# Same 128k/1k shape as the GLM-5.3 32p prefix90 case
# (test_npu_glm_5_3_w8a8_1p1d_32p_in128k_out1k_prefix90_20ms.py). No measured
# throughput baseline yet for Flash, so only the TPOT baseline is checked.

# 16k/1k workload with a 0% prefix cache hit rate. run_aisbench.sh only enters
# the aisbench prefix mode when repeat_rate > 0, so repeat_rate=0 runs the
# standard perf mode, where every prompt is a different GSM8K question.
GLM_5_3_FLASH_16K_PREFIX0_WORKLOAD = {
    "input_len": 16384,
    "repeat_rate": 0,
    "dataset_path": "/tmp/datasets/gsm8k_in16k/test.jsonl",
}

# 1M/1k workload at the longest sequence length with a 100% prefix cache hit
# rate. run_aisbench.sh enters the aisbench prefix mode when repeat_rate > 0
# and hands the rate to the toolkit, which reads "1" as full overlap. Every
# prompt then shares the same 1M prefix, so the dataset comes from
# generate_gsm8k_shared_prefix_dataset, which pads one prompt once instead of
# one per source question. The server caps a request at
# min(--context-length, KV capacity), so this workload needs a deployment that
# admits input_len + output_len tokens.
GLM_5_3_FLASH_1M_PREFIX100_WORKLOAD = {
    "input_len": 1048576,
    "output_len": 1024,
    "repeat_rate": 1,
    "max_concurrency": 1,
    "num_prompts": 16,
    "dataset_path": "/tmp/datasets/gsm8k_in1m/test.jsonl",
    # No measured baseline yet for this workload, so no metric is asserted.
    "tpot": None,
}


class TestNPUGLM5_3_FLASH_W8A8_1P1D_16P_In128k_Out1k_Prefix90_20ms(
    TestNpuPerfMultiNodePdSepTestCaseBase
):
    """Test NPU performance for GLM-5.3-Flash-w8a8 PD separation 1p1d 16p in128k out1k prefix90

    The 128k/1k prefix90, 16k/1k prefix cache 0 and 1M/1k prefix100 workloads
    share the PD cluster started in setUpClass, and each one flushes the cache
    before it runs.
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

    def test_npu_glm_5_3_flash_w8a8_1p1d_16p_in1m_out1k_prefix100(self):
        """Run the 1M/1k longest sequence workload with a 100% prefix cache hit rate."""
        self._generate_shared_prefix_dataset(GLM_5_3_FLASH_1M_PREFIX100_WORKLOAD)
        self._run_workload(GLM_5_3_FLASH_1M_PREFIX100_WORKLOAD)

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
            input_len=GLM_5_3_FLASH_16K_PREFIX0_WORKLOAD["input_len"],
            output_file=GLM_5_3_FLASH_16K_PREFIX0_WORKLOAD["dataset_path"],
        )

    @check_role(allowed_roles=["router"])
    def _generate_shared_prefix_dataset(self, workload):
        """Write the shared-prefix GSM8K dataset of a workload that owns a file.

        run_aisbench.sh aborts when the dataset file is missing, and the prefix
        mode builds its own prompts from --input-len, so the rows only have to
        carry the shared prefix. A dedicated file keeps this workload
        independent of the order the test methods run in.
        """
        generate_gsm8k_shared_prefix_dataset(
            model_path=self.model_config.get("model_path"),
            source_dataset_path=GSM8K_DATASET_TRAIN_FILE,
            batch_size=workload["num_prompts"],
            input_len=workload["input_len"],
            output_file=workload["dataset_path"],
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
