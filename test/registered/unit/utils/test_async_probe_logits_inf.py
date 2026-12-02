import unittest

import torch

from sglang.srt.environ import envs
from sglang.srt.utils.async_probe import maybe_detect_logits_inf
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def padded_logits(vocab=6, padded=8):
    logits = torch.randn(3, padded)
    logits[:, vocab:] = float("-inf")
    return logits


class TestMaybeDetectLogitsInf(CustomTestCase):
    def test_masked_vocab_padding_passes(self):
        with envs.SGLANG_ENABLE_ASYNC_ASSERT.override(True):
            maybe_detect_logits_inf(padded_logits(), "verify: model logits")

    def test_positive_inf_is_reported(self):
        logits = padded_logits()
        logits[1, 2] = float("inf")
        with envs.SGLANG_ENABLE_ASYNC_ASSERT.override(True):
            with self.assertRaisesRegex(RuntimeError, "Inf detected! verify"):
                maybe_detect_logits_inf(logits, "verify: model logits")

    def test_disabled_skips_the_check(self):
        logits = padded_logits()
        logits[0, 0] = float("inf")
        with envs.SGLANG_ENABLE_ASYNC_ASSERT.override(False):
            maybe_detect_logits_inf(logits, "verify: model logits")

    def test_none_is_ignored(self):
        with envs.SGLANG_ENABLE_ASYNC_ASSERT.override(True):
            maybe_detect_logits_inf(None, "verify: model logits")


if __name__ == "__main__":
    unittest.main()
