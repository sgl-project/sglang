# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0.

import unittest

import torch

from sglang.kernels.ops.speculative.dflash import selector_walk_triton
from sglang.kernels.ops.speculative.dflash_select import reference_walk
from sglang.srt.utils import is_xpu
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.dspine_test_utils import (
    check_fused_bridge_against_eager,
    check_refinement_with_nearly_cancelled_residual,
)

register_xpu_ci(est_time=30, suite="extra-test-1-gpu-xpu")


@unittest.skipUnless(is_xpu(), "Intel XPU not available")
class TestDSpineFusedBridgeXPU(unittest.TestCase):
    def test_cancellation_repair_and_graph_replay(self):
        check_refinement_with_nearly_cancelled_residual(self, "xpu")

    def test_fused_eager_and_graph_replay(self):
        check_fused_bridge_against_eager(self, "xpu")

    def test_selector_walk_matches_torch_reference(self):
        """The Triton candidate walk must draw the torch walk's chain and q on XPU."""
        gen = torch.Generator(device="xpu").manual_seed(0)
        bs, steps, top_k = 6, 15, 16
        kwargs = dict(
            candidate_ids=torch.randint(
                0, 1000, (bs, steps, top_k), device="xpu", generator=gen
            ),
            scores=torch.randn(bs, steps, top_k, top_k, device="xpu", generator=gen)
            * 3,
            uniforms=torch.rand(bs, steps, device="xpu", generator=gen),
            temperatures=torch.rand(bs, device="xpu", generator=gen) + 0.3,
            greedy_mask=torch.arange(bs, device="xpu") % 2 == 0,
        )
        tokens, q_rows = selector_walk_triton(**kwargs)
        ref_tokens, ref_q_rows, _ = reference_walk(**kwargs)
        torch.testing.assert_close(tokens, ref_tokens, rtol=0, atol=0)
        torch.testing.assert_close(q_rows, ref_q_rows, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
