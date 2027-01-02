import unittest

from sglang.test.ascend.gsm8k_ascend_mixin import GSM8KAscendMixin
from sglang.test.ascend.test_ascend_utils import JAIS_3_MOVA_36B_A4B_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=400, suite="full-test-2-npu-a3", nightly=True)


class TestJais3MoVA36BA4B(GSM8KAscendMixin, CustomTestCase):
    """Testcase: Verify that the inference accuracy of the inception42/Jais-3-MoVA-36B-A4B model on the GSM8K dataset is no less than 0.80.

    [Test Category] Model
    [Test Target] inception42/Jais-3-MoVA-36B-A4B
    """

    model = JAIS_3_MOVA_36B_A4B_WEIGHTS_PATH
    accuracy = 0.80
    timeout_for_server_launch = 1800
    other_args = [
        "--trust-remote-code",
        "--mem-fraction-static",
        "0.8",
        "--attention-backend",
        "ascend",
        "--disable-decode-cuda-graph",
        "--disable-prefill-cuda-graph",
        "--dtype",
        "bfloat16",
        "--tp-size",
        "2",
        "--json-model-override-args",
        '{"xllm_source_router_gemm_partitions": 2}',
    ]


if __name__ == "__main__":
    unittest.main()
