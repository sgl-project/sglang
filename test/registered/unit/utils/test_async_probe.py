import unittest

import torch

from sglang.srt.environ import envs
from sglang.srt.utils.async_probe import maybe_detect_inf
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestMaybeDetectInf(CustomTestCase):
    def test_masked_logits_pass(self):
        # A padded vocab tail masked to -inf, as Inkling-2's logits are.
        logits = torch.zeros(2, 8)
        logits[:, 6:] = float("-inf")
        with envs.SGLANG_ENABLE_ASYNC_ASSERT.override(True):
            maybe_detect_inf(logits, "verify: model logits")

    def test_positive_inf_raises(self):
        logits = torch.zeros(2, 8)
        logits[1, 3] = float("inf")
        with envs.SGLANG_ENABLE_ASYNC_ASSERT.override(True):
            with self.assertRaisesRegex(RuntimeError, r"\+Inf detected! verify"):
                maybe_detect_inf(logits, "verify: model logits")


if __name__ == "__main__":
    unittest.main()
