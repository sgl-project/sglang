import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.gemm.sm120_router_gemv import can_use_sm120_router_gemv
from sglang.kernels.ops.moe.smallm_router_gfx950 import glm_moe_topk_output
from sglang.srt.environ import envs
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

    def test_sm120_router_gemv_respects_batch_invariant_mode(self):
        hidden = torch.zeros(4, 2048, dtype=torch.bfloat16)
        weight = torch.zeros(256, 2048, dtype=torch.bfloat16)
        layer = SimpleNamespace(is_moe_router=True)
        with envs.SGLANG_SM120_ROUTER_NOSPLITK.override(True):
            with patch(
                "sglang.kernels.ops.gemm.sm120_router_gemv.is_batch_invariant_mode_enabled",
                return_value=True,
            ):
                self.assertFalse(can_use_sm120_router_gemv(hidden, weight, None, layer))


if __name__ == "__main__":
    unittest.main()
