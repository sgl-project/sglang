# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for gfx115x MXFP4 W4A16 gating, activation, and dispatch logic."""

from __future__ import annotations

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

maybe_stub_sgl_kernel()

import unittest  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from unittest import mock  # noqa: E402

import torch  # noqa: E402

from sglang.kernels.ops.moe import mxfp4_w4a16_gfx1151 as mxfp4_gfx1151  # noqa: E402
from sglang.kernels.ops.moe.mxfp4_w4a16_gfx1151 import (  # noqa: E402
    _resolve_activation_spec,
    _select_regime,
    _select_wmma_config,
    covered_layer,
)
from sglang.srt.layers.moe import MoeRunnerConfig  # noqa: E402
from sglang.srt.layers.quantization import mxfp4 as mxfp4_mod  # noqa: E402


def _make_dummy_mxfp4_layer(
    num_experts: int = 8,
    hidden_dim: int = 256,
    inter_dim: int = 128,
    *,
    weight_dtype: torch.dtype = torch.uint8,
    scale_dtype: torch.dtype = torch.uint8,
) -> torch.nn.Module:
    layer = torch.nn.Module()
    layer.register_parameter(
        "w13_weight",
        torch.nn.Parameter(
            torch.empty(
                num_experts, 2 * inter_dim, hidden_dim // 2, dtype=weight_dtype
            ),
            requires_grad=False,
        ),
    )
    layer.register_parameter(
        "w2_weight",
        torch.nn.Parameter(
            torch.empty(num_experts, hidden_dim, inter_dim // 2, dtype=weight_dtype),
            requires_grad=False,
        ),
    )
    layer.register_parameter(
        "w13_weight_scale",
        torch.nn.Parameter(
            torch.empty(
                num_experts, 2 * inter_dim, hidden_dim // 32, dtype=scale_dtype
            ),
            requires_grad=False,
        ),
    )
    layer.register_parameter(
        "w2_weight_scale",
        torch.nn.Parameter(
            torch.empty(num_experts, hidden_dim, inter_dim // 32, dtype=scale_dtype),
            requires_grad=False,
        ),
    )
    return layer


class TestMxfp4Gfx1151Dispatch(CustomTestCase):
    def test_resolve_activation_spec_variants(self):
        # Plain SiLU (e.g. Qwen3.5-35B-A3B-MXFP4)
        silu = _resolve_activation_spec(activation="silu", gate_up_interleaved=False)
        self.assertIsNotNone(silu)
        self.assertEqual(silu.act_type, 1)
        self.assertFalse(silu.is_interleaved)

        # Interleaved SwiGLU-OAI (e.g. gpt-oss-20b/120b)
        oai = _resolve_activation_spec(
            activation="silu",
            gate_up_interleaved=True,
            gemm1_alpha=1.702,
            gemm1_clamp_limit=7.0,
        )
        self.assertIsNotNone(oai)
        self.assertEqual(oai.act_type, 0)
        self.assertTrue(oai.is_interleaved)
        self.assertAlmostEqual(oai.alpha, 1.702)
        self.assertAlmostEqual(oai.beta, 1.0)
        self.assertAlmostEqual(oai.limit, 7.0)

        # Separated SwiGLU-OAI (e.g. Quark MiniMax-M3.1)
        quark_oai = _resolve_activation_spec(
            activation="silu",
            gate_up_interleaved=False,
            gemm1_alpha=1.702,
            gemm1_clamp_limit=7.0,
        )
        self.assertIsNotNone(quark_oai)
        self.assertEqual(quark_oai.act_type, 0)
        self.assertFalse(quark_oai.is_interleaved)
        self.assertAlmostEqual(quark_oai.beta, 1.0)

        # Unsupported activation returns None cleanly
        self.assertIsNone(
            _resolve_activation_spec(activation="gelu", gate_up_interleaved=False)
        )

    def test_select_regime_qwen35_and_gptoss(self):
        # Qwen3.5-35B-A3B (even-128 dims): M=1 -> R1, M>=2 -> R3
        self.assertEqual(_select_regime(1, 256, 8, 2048, 512), 1)
        self.assertEqual(_select_regime(2, 256, 8, 2048, 512), 3)
        self.assertEqual(_select_regime(8, 256, 8, 2048, 512), 3)
        self.assertEqual(_select_regime(64, 256, 8, 2048, 512), 3)

        # gpt-oss-20b (H=I=2880, non-128-multiple): M=1 -> R1, 2..12 -> R2, >=16 -> R3
        self.assertEqual(_select_regime(1, 32, 4, 2880, 2880), 1)
        self.assertEqual(_select_regime(2, 32, 4, 2880, 2880), 2)
        self.assertEqual(_select_regime(4, 32, 4, 2880, 2880), 2)
        self.assertEqual(_select_regime(12, 32, 4, 2880, 2880), 2)
        self.assertEqual(_select_regime(16, 32, 4, 2880, 2880), 3)
        self.assertEqual(_select_regime(64, 32, 4, 2880, 2880), 3)

    def test_select_wmma_config(self):
        self.assertEqual(_select_wmma_config(4.0, 2048, 512), (16, 64, 128, 0, 2))
        self.assertEqual(_select_wmma_config(32.0, 2048, 512), (32, 64, 256, 0, 1))
        self.assertEqual(_select_wmma_config(64.0, 2048, 512), (32, 64, 256, 0, 1))
        self.assertEqual(_select_wmma_config(16.0, 2880, 2880), (32, 64, 128, 0, 1))
        self.assertEqual(_select_wmma_config(64.0, 2880, 2880), (64, 128, 128, 4, 2))

    def test_covered_layer_gating_and_kill_switch(self):
        layer = _make_dummy_mxfp4_layer()
        cfg = MoeRunnerConfig(activation="silu")

        with mock.patch.object(mxfp4_gfx1151, "use_gfx115_kernels", return_value=True):
            self.assertTrue(covered_layer(layer, cfg))
            self.assertFalse(
                covered_layer(layer, MoeRunnerConfig(activation="gelu"))
            )
            self.assertFalse(
                covered_layer(layer, MoeRunnerConfig(activation="silu", is_gated=False))
            )
            bad_dtype_layer = _make_dummy_mxfp4_layer(weight_dtype=torch.bfloat16)
            self.assertFalse(covered_layer(bad_dtype_layer, cfg))

        with mock.patch.object(
            mxfp4_gfx1151, "use_gfx115_kernels", return_value=False
        ):
            self.assertFalse(covered_layer(layer, cfg))

    def test_mxfp4_config_hip_gfx115_gating(self):
        serialized_cfg = {"quant_method": "mxfp4"}
        unserialized_cfg = {"quant_method": "fp8"}
        fake_props = SimpleNamespace(gcnArchName="gfx1151")

        with (
            mock.patch.object(mxfp4_mod, "_is_hip", True),
            mock.patch.object(mxfp4_mod, "is_gfx95_supported", return_value=False),
            mock.patch.object(mxfp4_mod, "use_gfx115_kernels", return_value=True),
            mock.patch("torch.cuda.get_device_properties", return_value=fake_props),
        ):
            cfg = mxfp4_mod.Mxfp4Config.from_config(serialized_cfg)
            self.assertTrue(cfg.is_checkpoint_mxfp4_serialized)
            with self.assertRaises(ValueError):
                mxfp4_mod.Mxfp4Config.from_config(unserialized_cfg)

        with (
            mock.patch.object(mxfp4_mod, "_is_hip", True),
            mock.patch.object(mxfp4_mod, "is_gfx95_supported", return_value=False),
            mock.patch.object(mxfp4_mod, "use_gfx115_kernels", return_value=False),
            mock.patch("torch.cuda.get_device_properties", return_value=fake_props),
        ):
            with self.assertRaises(ValueError):
                mxfp4_mod.Mxfp4Config.from_config(serialized_cfg)

    def test_mxfp4_moe_method_gfx115_runner_bypass(self):
        method = mxfp4_mod.Mxfp4MoEMethod.__new__(mxfp4_mod.Mxfp4MoEMethod)
        method.use_gfx115_w4a16 = True
        layer = _make_dummy_mxfp4_layer()
        cfg = MoeRunnerConfig(activation="silu")
        method.create_moe_runner(layer, cfg)
        self.assertIsNone(method.runner)
        self.assertIs(method.moe_runner_config, cfg)


if __name__ == "__main__":
    unittest.main()
