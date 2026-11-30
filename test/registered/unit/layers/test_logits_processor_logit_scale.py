"""The logit scale: a scale of None or 1.0 launches no kernel; any other scale
multiplies the logits in place."""

import unittest
from unittest import mock

import torch

from sglang.srt.layers.logits_processor import apply_logit_scale
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestApplyLogitScale(CustomTestCase):
    def test_none_and_one_launch_nothing(self):
        for scale in (None, 1.0, 1):
            with self.subTest(scale=scale):
                logits = mock.Mock()
                self.assertIs(apply_logit_scale(logits, scale), logits)
                logits.mul_.assert_not_called()

    def test_other_scales_multiply_in_place(self):
        for scale in (0.5, 2.0, 30.0):
            with self.subTest(scale=scale):
                logits = torch.arange(6, dtype=torch.float32).view(2, 3)
                expected = logits * scale
                out = apply_logit_scale(logits, scale)
                self.assertIs(out, logits)
                torch.testing.assert_close(logits, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
