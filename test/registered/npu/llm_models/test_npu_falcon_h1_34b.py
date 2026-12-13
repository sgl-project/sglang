import unittest

from sglang.test.ascend.gsm8k_ascend_mixin import GSM8KAscendMixin
from sglang.test.ascend.test_ascend_utils import FALCON_H1_34B_INSTRUCT_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(
    est_time=900,
    suite="full-test-4-npu-a3",
    nightly=True,
)


class TestFalconH134BInstruct(GSM8KAscendMixin, CustomTestCase):
    """Testcase: Verify Falcon-H1-34B-Instruct accuracy on GSM8K on Atlas A3 NPUs.

    [Test Category] Model
    [Test Target] tiiuae/Falcon-H1-34B-Instruct
    """

    model = FALCON_H1_34B_INSTRUCT_WEIGHTS_PATH
    accuracy = 0.85
    other_args = [
        "--trust-remote-code",
        "--mem-fraction-static",
        "0.8",
        "--attention-backend",
        "ascend",
        "--tp-size",
        "4",
    ]
    # In raw few-shot completion the model ends its answer with its chat markers
    # rendered as plain-text BPE pieces (e.g. "<|im_end|>" -> 5 tokens instead of
    # the special id 228, "<|im_sep|>" / "<|begin_of_thought|>" are not special
    # tokens at all), so neither EOS nor skip_special_tokens ends the request.
    # Without stopping on them, generation runs to max_tokens and the trailing
    # "thinking" text corrupts the last-number answer extraction.
    gsm8k_stop = [
        "Question",
        "Assistant:",
        "<|separator|>",
        "<|im_end|>",
        "<|im_sep|>",
        "<|im_start|>",
    ]


if __name__ == "__main__":
    unittest.main()
