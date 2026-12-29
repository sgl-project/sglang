"""Online MXFP4 (``--quantization mxfp4``) GSM8K accuracy on Intel XPU.

The bf16 checkpoint's MoE experts are quantized to MXFP4 at load and run on the
XPU MXFP4 MoE path; dense layers stay in bf16.
"""

import unittest

import torch

from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import (
    DEFAULT_SMALL_MOE_MODEL_NAME_FOR_TEST_CHAT,
    CustomTestCase,
)
from sglang.test.xpu.simple_eval_gsm8k_xpu_mixin import SimpleEvalGSM8KXPUMixin

register_xpu_ci(est_time=600, suite="nightly-kernel-main-test-1-gpu-xpu", nightly=True)


@unittest.skipUnless(torch.xpu.is_available(), "requires XPU")
class TestXPUOnlineMxfp4GSM8K(SimpleEvalGSM8KXPUMixin, CustomTestCase):
    model = DEFAULT_SMALL_MOE_MODEL_NAME_FOR_TEST_CHAT
    # 200 questions on Arc Pro B65: online MXFP4 0.345 in 2 of 2 runs, the bf16
    # checkpoint 0.22. The bar sits below bf16.
    accuracy = 0.20
    num_examples = 200
    other_args = [
        "--device",
        "xpu",
        "--attention-backend",
        "intel_xpu",
        "--dtype",
        "bfloat16",
        "--quantization",
        "mxfp4",
        "--mem-fraction-static",
        "0.6",
    ]


if __name__ == "__main__":
    unittest.main()
