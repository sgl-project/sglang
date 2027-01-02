import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.quantization.dsv41_mxfp4 import (
    build_side_weight,
    dequantize_rows,
    target_projections,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestDenseMXFP4(CustomTestCase):
    def test_group_scales_do_not_cross_rows(self):
        weight = torch.ones((2, 64), dtype=torch.float8_e4m3fn)
        scales = torch.tensor([[126, 128], [127, 129]], dtype=torch.uint8)
        out = dequantize_rows(weight, scales)
        expected = torch.tensor([[0.5, 2], [1, 4]], dtype=torch.bfloat16)
        torch.testing.assert_close(out, expected.repeat_interleave(32, dim=1))
        with self.assertRaises(ValueError):
            dequantize_rows(weight, scales.float())

    def test_projection_boundaries(self):
        fused = SimpleNamespace(weight=torch.empty(1792, 5120, device="meta"))
        attn = SimpleNamespace(
            is_dsv41=True,
            hidden_size=5120,
            attn_tp_size=1,
            wq_b="q",
            wo_b="o",
            fuse_wqa_wkv=True,
            wqkv_a=fused,
            indexer=SimpleNamespace(wq_b="index"),
        )
        layer = SimpleNamespace(
            self_attn=attn,
            mlp=SimpleNamespace(
                shared_experts=SimpleNamespace(gate_up_proj="gu", down_proj="dn"),
                experts="routed",
            ),
        )
        self.assertEqual(list(target_projections(layer)), ["q", "o", fused, "gu", "dn"])
        fused.weight = torch.empty(1280, 5120, device="meta")
        layer.mlp.shared_experts = None
        self.assertEqual(list(target_projections(layer)), ["q", "o"])
        attn.attn_tp_size = 2
        self.assertEqual(list(target_projections(layer)), [])
        attn.attn_tp_size = 1
        attn.is_dsv41 = False
        self.assertEqual(list(target_projections(layer)), [])

    def test_ineligible_paths_skip_weight_access(self):
        for sm, deterministic in ((100, False), (107, True)):
            self.assertIsNone(
                build_side_weight(object(), sm=sm, batch_invariant=deterministic)
            )


if __name__ == "__main__":
    unittest.main()
