import unittest

from sglang.test.ascend.gsm8k_ascend_mixin import GSM8KAscendMixin
from sglang.test.ascend.test_ascend_utils import LING_3_1_FLASH_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

# Verified end-to-end on 8x Ascend 950DT (A5) FP8 (54 shards, 534.38 GiB) with
# `--tp-size 2 --pp-size 4` and `ASCEND_USE_FIA=1`: GSM8K 5-shot 200q = 194/200
# (97.00%, errors=0). Keep disabled on the 16-die A3 suite until 16-die A3 FP8
# (`--tp-size 2 --pp-size 8`) is verified in CI.
register_npu_ci(
    est_time=3600,
    suite="full-test-16-npu-a3",
    nightly=True,
    disabled=(
        "Validated on 8x Ascend 950DT (A5) with tp=2,pp=4 and ASCEND_USE_FIA=1 "
        "(GSM8K 194/200=97.00%); 16-die A3 FP8 (tp=2,pp=8) is not yet verified in CI."
    ),
)


class TestLing31Flash(GSM8KAscendMixin, CustomTestCase):
    """Testcase: Verify that the inference accuracy of the inclusionAI/Ling-3.1-flash model on the GSM8K dataset is no less than 0.80.

    On 8x Ascend 950DT (A5), run with `--tp-size 2 --pp-size 4` and `ASCEND_USE_FIA=1`.
    On 16x Ascend A3 (64 GiB/die), use `--tp-size 2 --pp-size 8` so that the 534.38 GiB
    FP8 checkpoint fits in HBM while keeping `moe_intermediate_size=1280` divisible by
    block size 128 (`tp in {1, 2, 5, 10}`).

    [Test Category] Model
    [Test Target] inclusionAI/Ling-3.1-flash
    """

    model = LING_3_1_FLASH_WEIGHTS_PATH
    accuracy = 0.80
    timeout_for_server_launch = 3600
    env = {
        **GSM8KAscendMixin.env,
        "SGLANG_NPU_USE_MLAPO": "0",
        "SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8": "0",
        "SGLANG_DISABLE_NPU_FUSED_SPLIT_QK_NORM": "1",
    }
    other_args = [
        "--trust-remote-code",
        "--mem-fraction-static",
        "0.85",
        "--attention-backend",
        "ascend",
        "--disable-decode-cuda-graph",
        "--disable-prefill-cuda-graph",
        # moe_intermediate_size=1280 requires tp in {1, 2, 5, 10} to avoid
        # serialized FP8 TP requant (unsupported on NPU). Use pp=8 on 16x A3.
        "--tp-size",
        "2",
        "--pp-size",
        "8",
        "--disable-radix-cache",
    ]


if __name__ == "__main__":
    unittest.main()
