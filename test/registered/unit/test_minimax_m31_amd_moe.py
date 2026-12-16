# SPDX-License-Identifier: Apache-2.0
"""Exercise M3.1 MoE layout ownership without compiling the optional kernels."""

import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def parameter():
    return torch.nn.Parameter(
        torch.arange(16, dtype=torch.uint8).view(4, 4), requires_grad=False
    )


class TestM31AMDExperts(unittest.TestCase):
    def setUp(self):
        from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4_moe import (
            QuarkW4A4MXFp4MoE,
        )
        from sglang.srt.models.minimax_common.amd import minimax_m3_hip_moe as hip

        self.cls = hip.MiniMaxM3MoEGfx950
        self.scheme = QuarkW4A4MXFp4MoE
        self.enterContext(
            patch.object(
                hip,
                "get_parallel",
                return_value=SimpleNamespace(moe_ep_size=1, attn_tp_size=4),
            )
        )
        self.forward = self.enterContext(
            patch.object(
                hip,
                "get_forward",
                return_value=SimpleNamespace(defer_moe_finalize=False),
            )
        )
        self.kernels = Mock()
        self.kernels.unsupported_reason.return_value = None
        self.packed = SimpleNamespace(
            w13=parameter().flatten(),
            w13_scale=parameter().flatten(),
            w2=parameter().flatten(),
            w2_scale=parameter().flatten(),
        )
        self.kernels.MoeWeights.from_row_major.return_value = self.packed
        package = ModuleType("amd_kernels.moe")
        package.mxfp4_h6144_i768_e128_top4 = self.kernels
        self.enterContext(
            patch.dict(
                sys.modules,
                {"amd_kernels": ModuleType("amd_kernels"), "amd_kernels.moe": package},
            )
        )
        self.routed = SimpleNamespace(
            scheme=Mock(spec=QuarkW4A4MXFp4MoE),
            w13_weight=parameter(),
            w13_weight_scale=parameter(),
            w2_weight=parameter(),
            w2_weight_scale=parameter(),
        )
        self.layer = SimpleNamespace(
            config=SimpleNamespace(
                num_experts_per_tok=4,
                scoring_func="sigmoid",
                hidden_act="swigluoai",
                swiglu_alpha=1.702,
                swiglu_limit=7.0,
            ),
            experts=self.routed,
            layer_id=3,
            tp_size=4,
            moe_a2a_backend=SimpleNamespace(is_none=lambda: True),
            supports_deferred_finalize=False,
            num_fused_shared_experts=0,
            shared_experts=SimpleNamespace(
                gate_up_proj=SimpleNamespace(
                    weight=parameter(), weight_scale_inv=parameter()
                ),
                down_proj=SimpleNamespace(weight=parameter(), weight_scale=parameter()),
            ),
            gate=SimpleNamespace(weight=parameter().bfloat16()),
            routed_scaling_factor=2.0,
            e_score_correction_bias=torch.zeros(4),
        )

    def test_single_layout(self):
        original = self.routed.w13_weight
        self.cls.prepare_mxfp4_moe(self.layer)
        # The normal loader pass should leave the layout alone.
        self.scheme.process_weights_after_loading(self.routed.scheme, self.routed)
        self.assertIs(original, self.routed.w13_weight)
        for param, data in (
            (original, self.packed.w13),
            (self.routed.w13_weight_scale, self.packed.w13_scale),
            (self.routed.w2_weight, self.packed.w2),
            (self.routed.w2_weight_scale, self.packed.w2_scale),
        ):
            self.assertEqual(param.data_ptr(), data.data_ptr())
            self.assertEqual(param.shape, (4, 4))
        self.assertEqual(
            self.kernels.MoeWeights.from_row_major.call_args.args[0].dtype,
            torch.float32,
        )
        hidden = torch.rand((8, 4), dtype=torch.bfloat16)
        self.kernels.mxfp4_moe.return_value = hidden
        result = self.cls.forward_normal(self.layer, (None, None, hidden))
        self.assertIs(result, hidden)
        self.kernels.mxfp4_moe.assert_called_once_with(hidden, self.packed)
        self.assertEqual(self.cls.forward_normal(self.layer, hidden[:0]).shape, (0, 4))
        self.kernels.mxfp4_moe.assert_called_once()

    def test_reject_before_packing(self):
        self.layer.tp_size = 2
        with self.assertRaisesRegex(ValueError, "TP4"):
            self.cls.prepare_mxfp4_moe(self.layer)
        self.layer.tp_size = 4
        self.kernels.unsupported_reason.return_value = "wrong scale shape"
        with self.assertRaisesRegex(ValueError, "wrong scale shape"):
            self.cls.prepare_mxfp4_moe(self.layer)
        self.kernels.MoeWeights.from_row_major.assert_not_called()
        self.assertFalse(hasattr(self.routed, "_amd_kernels_mxfp4"))


if __name__ == "__main__":
    unittest.main()
