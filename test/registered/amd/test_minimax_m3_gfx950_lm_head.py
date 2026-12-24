# SPDX-License-Identifier: Apache-2.0
"""Shared target / DSpark BF16 projection for MiniMax M3.1 on gfx950."""

import unittest

import torch

from sglang.srt.utils import is_gfx95_supported
from sglang.test.amd.minimax_m31 import has_minimax_tp4_ops
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=25, suite="base-b-test-1-gpu-small-amd-mi35x")


@unittest.skipUnless(
    is_gfx95_supported() and has_minimax_tp4_ops(),
    "requires gfx950 and the MiniMax TP4 operators in sgl-amd-mono",
)
class TestMiniMaxM3Gfx950Head(CustomTestCase):
    def test_decode_and_reload(self):
        from sglang.srt.layers.logits_processor import minimax_gfx950_lm_head
        from sglang.srt.models.minimax_common.amd.minimax_m3_hip import prepare_lm_head
        from sglang.srt.plugins import load_plugins

        load_plugins()
        kw = dict(device="cuda", dtype=torch.bfloat16)
        gen = torch.Generator(device="cuda").manual_seed(77)
        head = torch.nn.Module()
        head.weight = torch.nn.Parameter(
            torch.randn((50016, 6144), generator=gen, **kw) * 0.02,
            requires_grad=False,
        )
        x = torch.randn((17, 6144), generator=gen, **kw)
        self.assertIsNone(minimax_gfx950_lm_head(x[:8], head))
        prepare_lm_head(head)
        self.assertEqual(list(head.state_dict()), ["weight"])
        self.assertIsNone(minimax_gfx950_lm_head(x.new_empty((2049, 6144)), head))
        self.assertIsNone(minimax_gfx950_lm_head(x[:0], head))
        self.assertIsNone(minimax_gfx950_lm_head(x[::2], head))
        self.assertIsNone(minimax_gfx950_lm_head(x[:1].float(), head))
        for rows in (1, 7, 8, 16, 17):
            with self.subTest(rows=rows):
                out = torch.empty((rows, 50016), **kw)
                y = minimax_gfx950_lm_head(x[:rows], head, out)
                self.assertEqual(y.data_ptr(), out.data_ptr())
                ref = torch.nn.functional.linear(x[:rows], head.weight)
                err = torch.linalg.vector_norm(y.float() - ref.float())
                self.assertLess(
                    (err / torch.linalg.vector_norm(ref.float())).item(), 1e-3
                )

        # MiniMax native uses a specialized quant_method even for BF16.
        from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method
        from sglang.srt.layers.quantization.minimax_m3_nvfp4_hip import (
            AiterTunedLmHeadMethod,
        )

        method = AiterTunedLmHeadMethod()
        self.assertTrue(should_apply_lm_head_quant_method(head, method))
        actual = method.apply(head, x[:8])
        torch.testing.assert_close(
            actual, minimax_gfx950_lm_head(x[:8], head), rtol=0, atol=0
        )

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y = minimax_gfx950_lm_head(x[:8], head)
        g.replay()
        torch.cuda.synchronize()
        before = y.clone()
        head.weight.neg_()
        prepare_lm_head(head)
        g.replay()
        torch.testing.assert_close(y, -before, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
