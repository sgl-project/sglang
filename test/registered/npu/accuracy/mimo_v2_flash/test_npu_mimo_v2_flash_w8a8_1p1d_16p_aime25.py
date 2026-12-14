import unittest

from sglang.test.ascend.e2e.test_npu_accuracy_utils import (
    TestNpuAccuracyMultiNodePdSepTestCaseBase,
)
from sglang.test.ascend.e2e.test_npu_multi_node_utils import NIC_NAME
from sglang.test.ascend.e2e.test_npu_performance_utils import (
    MIMO_V2_FLASH_MODEL_PATH,
)
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(
    est_time=4800,
    suite="",
    nightly=True,
    disabled="accuracy testcase",
)

# Multi-node topology, read by run_npu_e2e_test.py with ast.literal_eval (the
# case is never imported on the CPU runner): 1P1D with one router node.
NPU_TEST_RESOURCE_INFO = {
    "prefill_decode_deployment": "separation",
    "prefill_size": 1,
    "decode_size": 1,
    "router_size": 1,
}

# Aligned with the MiMo-V2-Flash W8A8 PD-Sep accuracy launch scripts
# (mimo_p.sh / mimo_d.sh / mimo_router.sh). ASCEND_MF_STORE_URL and
# --disaggregation-bootstrap-port are injected by the test harness.
MIMO_V2_FLASH_W8A8_PD_SEP_PREFILL_ENVS = {
    "SGLANG_SET_CPU_AFFINITY": "1",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "STREAMS_PER_DEVICE": "32",
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "32",
    "HCCL_BUFFSIZE": "800",
    "HCCL_OP_EXPANSION_MODE": "AIV",
    "HCCL_SOCKET_IFNAME": NIC_NAME,
    "GLOO_SOCKET_IFNAME": NIC_NAME,
    "SGLANG_NPU_PROFILING": "0",
    "SGLANG_NPU_PROFILING_STAGE": "prefill",
    "DEEPEP_NORMAL_LONG_SEQ_ROUND": "32",
    "DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS": "3584",
    "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": "3600",
    "SGLANG_DISAGGREGATION_WAITING_TIMEOUT": "3600",
    "SGLANG_ENABLE_SPEC_V2": "1",
    "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1",
    "DEEP_NORMAL_MODE_USE_INT8_QUANT": "1",
    "SGLANG_DEEPEP_BF16_DISPATCH": "0",
}

MIMO_V2_FLASH_W8A8_PD_SEP_DECODE_ENVS = {
    "SGLANG_SET_CPU_AFFINITY": "1",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "STREAMS_PER_DEVICE": "32",
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "32",
    "HCCL_BUFFSIZE": "800",
    "HCCL_OP_EXPANSION_MODE": "AIV",
    "HCCL_SOCKET_IFNAME": NIC_NAME,
    "GLOO_SOCKET_IFNAME": NIC_NAME,
    "SGLANG_NPU_PROFILING": "0",
    "SGLANG_NPU_PROFILING_STAGE": "prefill",
    "DEEPEP_NORMAL_LONG_SEQ_ROUND": "32",
    "DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS": "3584",
    "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": "3601",
    "SGLANG_DISAGGREGATION_WAITING_TIMEOUT": "3600",
    "SGLANG_ENABLE_SPEC_V2": "1",
    "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1",
    "DEEP_NORMAL_MODE_USE_INT8_QUANT": "1",
    "SGLANG_DEEPEP_BF16_DISPATCH": "0",
}

MIMO_V2_FLASH_W8A8_PD_SEP_PREFILL_ARGS = [
    "--disaggregation-mode",
    "prefill",
    "--attention-backend",
    "ascend",
    "--device",
    "npu",
    "--quantization",
    "modelslim",
    "--tp-size",
    16,
    "--chunked-prefill-size",
    8192,
    "--max-prefill-tokens",
    16384,
    "--trust-remote-code",
    "--max-running-requests",
    32,
    "--mem-fraction-static",
    0.75,
    "--swa-full-tokens-ratio",
    0.3,
    "--disaggregation-transfer-backend",
    "ascend",
    "--disable-radix-cache",
    # MiMo-V2-Flash is a deep-thinking model: the chat template keeps thinking
    # off unless enable_thinking=true, so evalscope (which sends no
    # chat_template_kwargs) would receive answers that cannot be parsed.
    "--reasoning-parser",
    "mimo",
    "--default-chat-template-kwargs",
    '{"enable_thinking": true}',
]

MIMO_V2_FLASH_W8A8_PD_SEP_DECODE_ARGS = [
    "--disaggregation-mode",
    "decode",
    "--attention-backend",
    "ascend",
    "--device",
    "npu",
    "--quantization",
    "modelslim",
    "--tp-size",
    16,
    "--trust-remote-code",
    "--max-running-requests",
    32,
    "--mem-fraction-static",
    0.83,
    "--swa-full-tokens-ratio",
    0.3,
    "--cuda-graph-bs-decode",
    1,
    2,
    4,
    8,
    12,
    16,
    20,
    24,
    28,
    32,
    "--disaggregation-transfer-backend",
    "ascend",
    "--speculative-algorithm",
    "EAGLE",
    "--speculative-num-steps",
    3,
    "--speculative-eagle-topk",
    1,
    "--speculative-num-draft-tokens",
    4,
    "--enable-multi-layer-eagle",
    "--disable-radix-cache",
    # Keep both PD workers in the same deep-thinking mode (see prefill args).
    "--reasoning-parser",
    "mimo",
    "--default-chat-template-kwargs",
    '{"enable_thinking": true}',
]

MIMO_V2_FLASH_W8A8_PD_SEP_MODEL_CONFIG = {
    "model_path": MIMO_V2_FLASH_MODEL_PATH,
    "prefill_args": MIMO_V2_FLASH_W8A8_PD_SEP_PREFILL_ARGS,
    "decode_args": MIMO_V2_FLASH_W8A8_PD_SEP_DECODE_ARGS,
    "prefill_envs": MIMO_V2_FLASH_W8A8_PD_SEP_PREFILL_ENVS,
    "decode_envs": MIMO_V2_FLASH_W8A8_PD_SEP_DECODE_ENVS,
    "router_args": [],
    "router_envs": {},
}


class TestNPUMimoV2FlashW8A81P1D16PAime25(TestNpuAccuracyMultiNodePdSepTestCaseBase):
    """Test NPU accuracy for MiMo-V2-Flash W8A8 PD separation 1p1d 16p on AIME25"""

    model_config = MIMO_V2_FLASH_W8A8_PD_SEP_MODEL_CONFIG
    accuracy = 0.89
    datasets = ["aime25"]
    eval_batch_size = 64
    generation_config = {"max_tokens": 65536, "temperature": 1.0}

    def test_npu_mimo_v2_flash_w8a8_1p1d_16p_aime25(self):
        """Run NPU accuracy test for MiMo-V2-Flash W8A8 PD separation on AIME25"""
        self.run_accuracy()


if __name__ == "__main__":
    unittest.main()
