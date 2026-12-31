import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.moe.smallm_router_gfx950 import glm_moe_topk_output
from sglang.srt.models.qwen2_moe import _smallm_router_topk_output
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=2, suite="base-b-test-1-gpu-small-amd-mi35x")


class TestSmallMRouterBatchInvariant(CustomTestCase):
    def test_batch_invariant_mode_keeps_the_regular_router(self):
        """In batch-invariant mode GLM's small-M router never runs: it serves only up to
        16 tokens, so a token routed alone and in a batch of 41 got different weights
        (GLM-5.3-Flash TP4 differed in 1,202 of 1,275 requests)."""
        hidden = torch.zeros(4, 4096, dtype=torch.bfloat16)
        layer = SimpleNamespace()  # no topk: the router must not look at the layer
        with patch(
            "sglang.srt.batch_invariant_ops.is_batch_invariant_mode_enabled",
            return_value=True,
        ):
            self.assertIsNone(glm_moe_topk_output(layer, hidden))
        with patch(
            "sglang.srt.batch_invariant_ops.is_batch_invariant_mode_enabled",
            return_value=False,
        ):
            with self.assertRaises(AttributeError):
                glm_moe_topk_output(layer, hidden)

    def test_batch_invariant_mode_keeps_the_regular_router_qwen(self):
        """Qwen3.5's small-M router serves only up to 8 tokens."""
        hidden = torch.zeros(4, 4096, dtype=torch.bfloat16)
        block = SimpleNamespace()  # no gate: the router must not look at the block
        with patch(
            "sglang.srt.batch_invariant_ops.is_batch_invariant_mode_enabled",
            return_value=True,
        ):
            self.assertIsNone(_smallm_router_topk_output(block, hidden))
        with patch(
            "sglang.srt.batch_invariant_ops.is_batch_invariant_mode_enabled",
            return_value=False,
        ):
            with self.assertRaises(AttributeError):
                _smallm_router_topk_output(block, hidden)


if __name__ == "__main__":
    unittest.main()
