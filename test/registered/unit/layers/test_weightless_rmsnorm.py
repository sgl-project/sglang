"""Weightless RMSNorm state must survive memory-saver release/resume."""

import unittest

import torch

from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.managers.scheduler_components.weight_updater import (
    _export_static_state,
    _import_static_state,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestWeightlessRMSNormState(CustomTestCase):
    def test_weight_is_a_non_persistent_buffer(self):
        """The weightless norm's constant weight is registered state, not a
        plain attribute, so the existing buffer restore path preserves it."""
        norm = RMSNorm(8, has_weight=False)
        self.assertIn("weight", dict(norm.named_buffers()))
        self.assertNotIn("weight", dict(norm.named_parameters()))

        state = _export_static_state(norm)
        with torch.no_grad():
            norm.weight.zero_()
        _import_static_state(norm, state)
        self.assertTrue(torch.equal(norm.weight, torch.ones(8)))


if __name__ == "__main__":
    unittest.main()
