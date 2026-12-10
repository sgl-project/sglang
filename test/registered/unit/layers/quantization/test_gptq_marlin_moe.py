"""Regression tests for GPTQ MoE scale allocation and TP loading."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.quantization.gptq.gptq import GPTQMarlinConfig
from sglang.srt.layers.quantization.gptq.schemes.gptq_moe import GPTQMarlinMoEScheme
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestGPTQMarlinMoE(CustomTestCase):
    def test_marlin_moe_scales_follow_params_dtype(self):
        quant_config = GPTQMarlinConfig(
            weight_bits=4,
            group_size=128,
            desc_act=False,
            is_sym=True,
            lm_head_quantized=False,
            dynamic={},
            full_config={},
        )
        for params_dtype in (torch.float16, torch.bfloat16):
            with self.subTest(params_dtype=params_dtype):
                layer = torch.nn.Module()
                layer.moe_tp_size = 1
                GPTQMarlinMoEScheme(quant_config).create_weights(
                    layer=layer,
                    num_experts=2,
                    hidden_size=256,
                    intermediate_size_per_partition=128,
                    params_dtype=params_dtype,
                )
                self.assertEqual(layer.w13_scales.dtype, params_dtype)
                self.assertEqual(layer.w2_scales.dtype, params_dtype)

    def test_marlin_moe_w2_scale_shape_for_tp_and_act_order(self):
        for desc_act, expected_groups in ((False, 1), (True, 2)):
            with self.subTest(desc_act=desc_act):
                quant_config = GPTQMarlinConfig(
                    weight_bits=4,
                    group_size=128,
                    desc_act=desc_act,
                    is_sym=True,
                    lm_head_quantized=False,
                    dynamic={},
                    full_config={},
                )
                layer = torch.nn.Module()
                layer.moe_tp_size = 2
                GPTQMarlinMoEScheme(quant_config).create_weights(
                    layer=layer,
                    num_experts=2,
                    hidden_size=256,
                    intermediate_size_per_partition=128,
                    params_dtype=torch.bfloat16,
                )
                self.assertEqual(layer.w2_scales.shape, (2, expected_groups, 256))
                self.assertEqual(layer.w2_scales.load_full_w2, desc_act)

    def test_fused_moe_w2_loader_honors_load_full(self):
        loader = SimpleNamespace(
            quant_config=None,
            use_padded_loading=False,
            use_presharded_weights=False,
            moe_tp_size=2,
            moe_tp_rank=1,
        )
        loaded_weight = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        sharded = torch.empty(2, 4)
        FusedMoE._load_w2(
            loader,
            expert_data=sharded,
            shard_dim=0,
            shard_id="w2",
            loaded_weight=loaded_weight,
        )
        self.assertTrue(torch.equal(sharded, loaded_weight[2:]))
        for use_padded_loading in (False, True):
            with self.subTest(use_padded_loading=use_padded_loading):
                loader.use_padded_loading = use_padded_loading
                full = torch.empty_like(loaded_weight)
                FusedMoE._load_w2(
                    loader,
                    expert_data=full,
                    shard_dim=0,
                    shard_id="w2",
                    loaded_weight=loaded_weight,
                    load_full=True,
                )
                self.assertTrue(torch.equal(full, loaded_weight))

    def test_marlin_moe_tile_padding_support_check_and_autoround(self):
        from sglang.srt.layers.quantization.auto_round import AutoRoundConfig
        from sglang.srt.layers.quantization.gptq.gptq import GPTQMarlinMoEMethod
        from sglang.srt.layers.quantization.marlin_utils import (
            check_moe_marlin_supports_layer,
        )

        def _fake_layer(hidden_size: int, intermediate_size: int):
            return SimpleNamespace(
                hidden_size=hidden_size,
                intermediate_size_per_partition=intermediate_size,
                moe_runner_config=SimpleNamespace(
                    apply_router_weight_on_input=False,
                    is_gated=True,
                    activation="silu",
                ),
            )

        self.assertFalse(
            check_moe_marlin_supports_layer(
                _fake_layer(2560, 160), group_size=32, allow_tile_padding=False
            )
        )
        self.assertTrue(
            check_moe_marlin_supports_layer(
                _fake_layer(2560, 160), group_size=32, allow_tile_padding=True
            )
        )
        self.assertTrue(
            check_moe_marlin_supports_layer(
                _fake_layer(2560, 320), group_size=64, allow_tile_padding=True
            )
        )
        self.assertFalse(
            check_moe_marlin_supports_layer(
                _fake_layer(2560, 160), group_size=128, allow_tile_padding=True
            )
        )
        self.assertFalse(
            check_moe_marlin_supports_layer(
                _fake_layer(1856, 256), group_size=128, allow_tile_padding=True
            )
        )

        # AutoRoundConfig should select GPTQMarlinMoEMethod for tile-paddable shapes
        # when backend=auto (mocking Marlin platform support for CPU CI).
        cfg = AutoRoundConfig(weight_bits=4, group_size=32, sym=True)
        from unittest.mock import patch

        class _DummyFusedMoE(FusedMoE):
            def __init__(self, hidden_size: int, intermediate_size: int):
                torch.nn.Module.__init__(self)
                self.hidden_size = hidden_size
                self.intermediate_size_per_partition = intermediate_size
                self.moe_runner_config = SimpleNamespace(
                    apply_router_weight_on_input=False,
                    is_gated=True,
                    activation="silu",
                )

        with (
            patch(
                "sglang.srt.layers.quantization.auto_round._is_cpu",
                False,
            ),
            patch(
                "sglang.srt.layers.quantization.auto_round._is_npu",
                False,
            ),
            patch(
                "sglang.srt.layers.quantization.marlin_utils.check_marlin_supported",
                return_value=True,
            ),
            patch(
                "sglang.srt.layers.quantization.marlin_utils._moe_backend_is_auto",
                return_value=True,
            ),
            patch(
                "sglang.srt.layers.quantization.moe_wna16.get_device_capability",
                return_value=(8, 9),
            ),
        ):
            method = cfg.get_quant_method(
                _DummyFusedMoE(2560, 160), "model.layers.0.mlp.experts"
            )
            self.assertIsInstance(method, GPTQMarlinMoEMethod)

            # AutoRound AWQ must stay unpadded (MoeWNA16Method) until
            # AWQMoEKernel supports intermediate tile padding.
            from sglang.srt.layers.quantization.moe_wna16 import MoeWNA16Method

            awq_cfg = AutoRoundConfig(
                weight_bits=4,
                group_size=32,
                sym=False,
                packing_format="auto_round:auto_awq",
            )
            awq_method = awq_cfg.get_quant_method(
                _DummyFusedMoE(2560, 160), "model.layers.0.mlp.experts"
            )
            self.assertIsInstance(awq_method, MoeWNA16Method)


if __name__ == "__main__":
    unittest.main()
