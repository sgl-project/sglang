"""Unit tests for AutoRound mixed-precision CPU loading."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.cpu.quantization.gptq_kernels import (
    GPTQIntelAMXLinearKernel,
    _gptq_w8_to_channelwise_w8a8,
    _unpack_gptq_uint8,
)
from sglang.srt.layers.quantization.auto_round import AutoRoundConfig
from sglang.srt.layers.quantization.gptq.schemes.gptq_cpu import (
    _check_cpu_amx_support,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


def _pack_gptq_uint8(values: torch.Tensor, pack_dim: int) -> torch.Tensor:
    """Pack uint8 ``values`` four-per-int32 along ``pack_dim``."""

    values = values.to(torch.int32)
    if pack_dim == 0:
        values = values.reshape(values.shape[0] // 4, 4, values.shape[1])
        packed = torch.zeros(values.shape[0], values.shape[2], dtype=torch.int32)
        chunks = [values[:, byte_index, :] for byte_index in range(4)]
    else:
        values = values.reshape(values.shape[0], values.shape[1] // 4, 4)
        packed = torch.zeros(values.shape[0], values.shape[1], dtype=torch.int32)
        chunks = [values[:, :, byte_index] for byte_index in range(4)]
    for byte_index, chunk in enumerate(chunks):
        packed |= chunk.to(torch.int32) << (8 * byte_index)
    return packed


def _make_mixed_config(**overrides):
    config = {
        "bits": 4,
        "group_size": 128,
        "sym": True,
        "packing_format": "auto_round:auto_gptq",
        "block_name_to_quantize": "model.layers",
        "packed_modules_mapping": {
            "qkv_proj": ["q_proj", "k_proj", "v_proj"],
            "gate_up_proj": ["gate_proj", "up_proj"],
        },
        "extra_config": {
            "model.layers.0.self_attn.qkv_proj.base_layer": {"bits": 8},
            "model.layers.0.self_attn.o_proj.base_layer": {"bits": 8},
            "model.layers.0.mlp.gate_up_proj.base_layer": {"bits": 8},
            "model.layers.1.mlp.gate_up_proj.base_layer": {"bits": 8},
            "model.layers.16.mlp.gate_up_proj.base_layer": {"bits": 4},
            "model.layers.0.mlp.down_proj.base_layer": {"bits": 4},
            "model.layers.0.self_attn.qkv_proj.lora_A.vision": {"bits": 16},
        },
    }
    config.update(overrides)
    return AutoRoundConfig.from_config(config)


class TestAutoRoundMixedConfig(CustomTestCase):
    def test_mixed_checkpoint_resolves_per_layer_bits(self):
        quant_config = _make_mixed_config()
        layer = torch.nn.Module()

        expected = {
            "model.layers.0.self_attn.qkv_proj": 8,
            "model.layers.0.self_attn.o_proj": 8,
            "model.layers.0.self_attn.qkv_proj.lora_A.vision": 16,
            "model.layers.0.mlp.gate_up_proj": 8,
            "model.layers.0.mlp.down_proj": 4,
            "model.layers.16.mlp.gate_up_proj": 4,
        }
        for name, bits in expected.items():
            with self.subTest(name=name):
                self.assertEqual(quant_config.get_layer_config(layer, name)[0], bits)

    def test_checkpoint_and_runtime_prefixes_resolve_equally(self):
        quant_config = _make_mixed_config()
        layer = torch.nn.Module()
        names = (
            "model.layers.0.self_attn.qkv_proj",
            "model.layers.0.self_attn.qkv_proj.base_layer",
            "language_model.model.layers.0.self_attn.qkv_proj",
            "model.language_model.layers.0.self_attn.qkv_proj",
            "layers.0.self_attn.qkv_proj",
        )
        self.assertEqual(
            {quant_config.get_layer_config(layer, name)[0] for name in names}, {8}
        )

    def test_base_layer_regex_matches_runtime_name(self):
        for pattern in (
            r".*layers\.(2)\.mlp\.gate_up_proj\.base_layer$",
            r".*layers\.(2)\.mlp\.gate_up_proj.base_layer$",
        ):
            with self.subTest(pattern=pattern):
                quant_config = _make_mixed_config(extra_config={pattern: {"bits": 8}})
                layer = torch.nn.Module()
                self.assertEqual(
                    quant_config.get_layer_config(
                        layer, "language_model.model.layers.2.mlp.gate_up_proj"
                    )[0],
                    8,
                )
                self.assertEqual(
                    quant_config.get_layer_config(
                        layer, "language_model.model.layers.3.mlp.gate_up_proj"
                    )[0],
                    4,
                )

    def test_non_decoder_layers_stay_unquantized(self):
        quant_config = _make_mixed_config()
        layer = torch.nn.Module()
        for name in (
            "model.embed_tokens",
            "model.vision_embed_tokens",
            "model.embed_tokens_extend.audio_embed",
        ):
            with self.subTest(name=name):
                self.assertEqual(quant_config.get_layer_config(layer, name)[0], 16)

    def test_fused_shards_expand_through_packed_modules_mapping(self):
        quant_config = _make_mixed_config(
            extra_config={
                "model.layers.0.self_attn.q_proj.base_layer": {"bits": 8},
                "model.layers.0.self_attn.k_proj.base_layer": {"bits": 8},
                "model.layers.0.self_attn.v_proj.base_layer": {"bits": 8},
            }
        )
        layer = torch.nn.Module()
        self.assertEqual(
            quant_config.get_layer_config(layer, "model.layers.0.self_attn.qkv_proj")[
                0
            ],
            8,
        )

    def test_inconsistent_fused_shards_are_rejected(self):
        quant_config = _make_mixed_config(
            extra_config={
                "model.layers.0.self_attn.q_proj.base_layer": {"bits": 8},
                "model.layers.0.self_attn.k_proj.base_layer": {"bits": 8},
                "model.layers.0.self_attn.v_proj.base_layer": {"bits": 4},
            }
        )
        layer = torch.nn.Module()
        with self.assertRaisesRegex(ValueError, "consistent quant config"):
            quant_config.get_layer_config(layer, "model.layers.0.self_attn.qkv_proj")

    def test_direct_fused_rule_wins_over_shard_expansion(self):
        for extra_config in (
            {
                "model.layers.0.self_attn.qkv_proj.base_layer": {"bits": 8},
                "model.layers.0.self_attn.q_proj.base_layer": {"bits": 4},
                "model.layers.0.self_attn.k_proj.base_layer": {"bits": 4},
                "model.layers.0.self_attn.v_proj.base_layer": {"bits": 4},
            },
            {
                r".*self_attn\.qkv_proj\.base_layer$": {"bits": 8},
                "model.layers.0.self_attn.q_proj.base_layer": {"bits": 4},
                "model.layers.0.self_attn.k_proj.base_layer": {"bits": 4},
                "model.layers.0.self_attn.v_proj.base_layer": {"bits": 4},
            },
        ):
            with self.subTest(extra_config=extra_config):
                quant_config = _make_mixed_config(extra_config=extra_config)
                layer = torch.nn.Module()
                self.assertEqual(
                    quant_config.get_layer_config(
                        layer, "model.layers.0.self_attn.qkv_proj"
                    )[0],
                    8,
                )

    def test_conflicting_normalized_exact_entries_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Conflicting AutoRound extra_config"):
            _make_mixed_config(
                extra_config={
                    "model.layers.0.mlp.down_proj.base_layer": {"bits": 4},
                    "language_model.model.layers.0.mlp.down_proj": {"bits": 8},
                }
            )

    def test_shared_expert_fusion_ignores_unrelated_rules(self):
        """An attention override alone must leave shared expert fusion enabled."""
        cfg = _make_mixed_config(
            block_name_to_quantize=None, extra_config={".*self_attn.*": {"bits": 8}}
        )
        self.assertTrue(cfg.can_fuse_shared_expert())
        self.assertTrue(_make_mixed_config().can_fuse_shared_expert())

    def test_shared_expert_fusion_checks_only_the_active_model(self):
        """The target and NextN decoder can have different expert precision."""
        from sglang.srt.configs.model_config import ModelConfig

        for model_type, arch, sparse in (
            ("glm4_moe_lite", "Glm4MoeLiteForCausalLM", ("layers.1", "layers.2")),
            ("deepseek_v3", "DeepseekV3ForCausalLM", ("layers.2",)),
        ):
            with TemporaryDirectory() as checkpoint:
                config = dict(
                    model_type=model_type,
                    architectures=[arch],
                    num_hidden_layers=3,
                    num_nextn_predict_layers=1,
                    first_k_dense_replace=1,
                    moe_layer_freq=2,
                )
                Path(checkpoint, "config.json").write_text(json.dumps(config))
                for draft in (False, True):
                    model = ModelConfig(
                        checkpoint, is_draft_model=draft, speculative_algorithm="EAGLE"
                    )
                    active = ("decoder",) if draft else sparse
                    for layer in ("decoder", "layers.0", "layers.1", "layers.2"):
                        with self.subTest(arch=arch, draft=draft, layer=layer):
                            name = f"model.{layer}.mlp.shared_experts.down_proj"
                            cfg = _make_mixed_config(
                                hf_config=model.hf_config,
                                block_name_to_quantize=None,
                                extra_config={name: {"bits": 16}},
                            )
                            self.assertEqual(
                                cfg.can_fuse_shared_expert(), layer not in active
                            )

    def test_shared_expert_fusion_uses_active_runtime_prefix(self):
        mtp = "mtp.layers.0.mlp.shared_expert.down_proj"
        target = "model.layers.2.mlp.shared_expert.down_proj"
        vl = r"^model\.language_model\.layers\.1\.mlp\.shared_expert\.down_proj$"
        minimax = r"^language_model\.model\.layers\.1\.mlp\.shared_experts\.down_proj$"
        first = "model.layers.0.mlp.shared_expert.down_proj"
        for arch, active, inactive in (
            ("Qwen3_5ForCausalLMMTP", mtp, target),
            ("Qwen4ExpForCausalLMMTP", mtp, target),
            ("Qwen3NextForCausalLMMTP", first, target),
            ("Qwen3NextForCausalLM", first, mtp),
            ("Qwen3_5MoeForConditionalGeneration", vl, mtp),
            ("Qwen4ExpForConditionalGeneration", vl, mtp),
            (
                "MiniMaxM3SparseForConditionalGeneration",
                minimax,
                minimax.replace("1", "0"),
            ),
        ):
            # The registry skips unknown entries. Only the selected model's
            # own fields determine sparse layers and shared projection names.
            text = SimpleNamespace(
                num_hidden_layers=4,
                shared_expert_intermediate_size=512,
                first_k_dense_replace=1,
                moe_layer_freq=[0, 1, 1, 1] if arch.startswith("MiniMax") else 2,
            )
            hf = SimpleNamespace(architectures=["CustomModel", arch], text_config=text)
            for key in (active, inactive):
                with self.subTest(arch=arch, key=key):
                    cfg = _make_mixed_config(
                        hf_config=hf,
                        block_name_to_quantize=None,
                        extra_config={key: {"bits": 16}},
                    )
                    self.assertEqual(cfg.can_fuse_shared_expert(), key == inactive)

    def test_shared_expert_fusion_per_layer(self):
        """Precision can vary across layers when each expert bank agrees."""
        hf_config = SimpleNamespace(num_hidden_layers=302, first_k_dense_replace=2)
        extra = {
            "model.layers.0.mlp.shared_experts.down_proj": {"bits": 16},
            "model.layers.2.mlp.experts.0.gate_proj": {"bits": 8},
            r".*layers\.2\.mlp\.shared_experts\..*": {"bits": 8},
            r".*layers\.30[1-9]\.mlp\.shared_experts\.down_proj": {"bits": 16},
        }
        self.assertFalse(
            _make_mixed_config(
                hf_config=hf_config, extra_config=extra
            ).can_fuse_shared_expert()
        )
        hf_config.num_hidden_layers = 301
        self.assertTrue(
            _make_mixed_config(
                hf_config=hf_config, extra_config=extra
            ).can_fuse_shared_expert()
        )

    def test_shared_expert_fusion_rejects_incompatible_projections(self):
        """All shared projections must fit the runtime FusedMoE buffers."""
        for name, override in (
            ("experts", {"bits": 8}),
            ("shared_experts.gate_proj", {"bits": 16}),
            ("shared_experts.up_proj", {"group_size": 64}),
            ("shared_experts.gate_up_proj", {"sym": False}),
            ("shared_experts.down_proj", {"bits": 16}),
        ):
            with self.subTest(name=name):
                cfg = _make_mixed_config(
                    extra_config={f"model.layers.3.mlp.{name}": override}
                )
                self.assertFalse(cfg.can_fuse_shared_expert())

    def test_shared_expert_fusion_uses_runtime_names(self):
        """A routed sublayer regex does not configure the FusedMoE root."""
        extra = {r".*\.experts\.\d+\..*": {"bits": 16}}
        self.assertTrue(_make_mixed_config(extra_config=extra).can_fuse_shared_expert())
        extra[r".*\.shared_experts\..*"] = {"bits": 16}
        self.assertFalse(
            _make_mixed_config(extra_config=extra).can_fuse_shared_expert()
        )

    def test_shared_expert_fusion_requires_matching_packed_shards(self):
        """Split overrides only configure the merged linear through its mapping."""
        extra = {
            f"model.layers.1.mlp.{name}": {"bits": 16}
            for name in (
                "experts",
                "shared_experts.gate_proj",
                "shared_experts.up_proj",
                "shared_experts.down_proj",
            )
        }
        cfg = _make_mixed_config(extra_config=extra)
        self.assertTrue(cfg.can_fuse_shared_expert())
        cfg.update_packed_modules_mapping({})
        self.assertFalse(cfg.can_fuse_shared_expert())

    def test_shared_expert_fusion_respects_block_selection(self):
        """A quantized shared MLP cannot fuse into an unquantized expert bank."""
        cfg = _make_mixed_config(
            hf_config=SimpleNamespace(
                num_hidden_layers=2, shared_expert_intermediate_size=128
            ),
            block_name_to_quantize="model.layers.1.mlp.shared_expert",
            extra_config=None,
        )
        self.assertFalse(cfg.can_fuse_shared_expert())

    def test_amx_activation_hint_is_logged_once(self):
        quant_config = _make_mixed_config(act_bits=16, act_dynamic=False)
        logger_name = "sglang.srt.layers.quantization.auto_round"
        with patch(
            "sglang.srt.layers.quantization.auto_round._is_cpu_amx_available", True
        ):
            with self.assertLogs(logger_name, level="INFO") as captured:
                quant_config.check_cpu_support(4)
                quant_config.check_cpu_support(8)

        hint_records = [
            record
            for record in captured.records
            if "dynamic per-token INT8 activations" in record.getMessage()
        ]
        self.assertEqual(len(hint_records), 1)
        message = hint_records[0].getMessage()
        self.assertIn("act_bits=16", message)
        self.assertIn("act_dynamic=False", message)
        self.assertIn("act_bits=8, act_dynamic=True", message)

    def test_unsupported_cpu_precisions_are_rejected(self):
        quant_config = _make_mixed_config()
        with patch(
            "sglang.srt.layers.quantization.auto_round._is_cpu_amx_available", True
        ):
            with self.assertRaisesRegex(ValueError, "4-bit experts only"):
                quant_config.check_cpu_support(8, is_moe=True)
            with self.assertRaisesRegex(ValueError, "GPTQ packing format"):
                _make_mixed_config(
                    packing_format="auto_round:auto_awq",
                ).check_cpu_support(8)


class TestAutoRoundW8Conversion(CustomTestCase):
    def test_w8_desc_act_is_rejected_by_scheme(self):
        quant_config = SimpleNamespace(
            desc_act=True,
            true_sequential=True,
            static_groups=True,
            weight_bits=8,
            checkpoint_format="",
        )
        with self.assertRaisesRegex(ValueError, "does not apply GPTQ g_idx"):
            _check_cpu_amx_support(quant_config)

    def test_w8_desc_act_is_rejected_by_kernel(self):
        kernel = GPTQIntelAMXLinearKernel(SimpleNamespace(weight_bits=8, desc_act=True))
        with self.assertRaisesRegex(ValueError, "requires desc_act=False"):
            kernel.process_weights_after_loading(torch.nn.Module())

    def test_unpack_preserves_checkpoint_order(self):
        qweight = torch.tensor(
            [[1 | (2 << 8) | (3 << 16) | (4 << 24)]], dtype=torch.int32
        )
        unpacked = _unpack_gptq_uint8(qweight, output_channels=1, input_channels=4)
        self.assertEqual(unpacked.flatten().tolist(), [1, 2, 3, 4])

    def test_symmetric_conversion_requantizes_per_channel(self):
        torch.manual_seed(0)
        output_channels, input_channels, group_size = 64, 256, 128
        groups = input_channels // group_size
        qvalue = torch.randint(
            0, 256, (input_channels, output_channels), dtype=torch.int16
        )
        scales = torch.rand(groups, output_channels, dtype=torch.float16) * 0.01 + 0.001
        scales[1::2].neg_()
        qweight = _pack_gptq_uint8(qvalue.to(torch.uint8), pack_dim=0)
        qzeros = torch.full((groups, output_channels // 4), 127, dtype=torch.int32)

        weight, weight_scale = _gptq_w8_to_channelwise_w8a8(
            qweight, qzeros, scales, is_symmetric=True
        )

        self.assertEqual(tuple(weight.shape), (output_channels, input_channels))
        self.assertEqual(weight.dtype, torch.int8)
        self.assertEqual(tuple(weight_scale.shape), (output_channels, 1))
        self.assertEqual(weight_scale.dtype, torch.float32)

        dequantized = (
            (
                (qvalue.reshape(groups, group_size, output_channels) - 128).float()
                * scales.float()[..., None, :]
            )
            .permute(2, 0, 1)
            .reshape(output_channels, input_channels)
        )
        requantized = weight.float() * weight_scale
        relative_error = (requantized - dequantized).norm() / dequantized.norm()
        self.assertLess(relative_error.item(), 0.02)

        expected_scale = dequantized.abs().amax(dim=1, keepdim=True) / 127.0
        torch.testing.assert_close(weight_scale, expected_scale, rtol=1e-5, atol=1e-8)

    def test_asymmetric_conversion_applies_stored_zero_plus_one(self):
        torch.manual_seed(1)
        output_channels, input_channels, group_size = 32, 128, 128
        groups = input_channels // group_size
        actual_zero = torch.randint(
            64, 192, (groups, output_channels), dtype=torch.int32
        )
        qvalue = torch.randint(
            0, 256, (input_channels, output_channels), dtype=torch.int32
        )
        scales = torch.rand(groups, output_channels, dtype=torch.float16) * 0.01
        qweight = _pack_gptq_uint8(qvalue.to(torch.uint8), pack_dim=0)
        qzeros = _pack_gptq_uint8((actual_zero - 1).to(torch.uint8), pack_dim=1)

        weight, weight_scale = _gptq_w8_to_channelwise_w8a8(
            qweight, qzeros, scales, is_symmetric=False
        )

        dequantized = (
            (
                (
                    qvalue.reshape(groups, group_size, output_channels)
                    - actual_zero[:, None, :]
                ).float()
                * scales.float()[..., None, :]
            )
            .permute(2, 0, 1)
            .reshape(output_channels, input_channels)
        )
        requantized = weight.float() * weight_scale
        relative_error = (requantized - dequantized).norm() / dequantized.norm()
        self.assertLess(relative_error.item(), 0.02)

    def test_invalid_shapes_are_rejected(self):
        qweight = torch.zeros((8, 32), dtype=torch.int32)
        scales = torch.ones((2, 32), dtype=torch.float16)
        qzeros = torch.full((2, 8), 127, dtype=torch.int32)

        with self.assertRaisesRegex(ValueError, "scale shape"):
            _gptq_w8_to_channelwise_w8a8(
                qweight,
                qzeros,
                torch.ones((2, 31), dtype=torch.float16),
                is_symmetric=True,
            )
        with self.assertRaisesRegex(ValueError, "qzeros shape"):
            _gptq_w8_to_channelwise_w8a8(
                qweight,
                torch.full((2, 7), 127, dtype=torch.int32),
                scales,
                is_symmetric=True,
            )
        with self.assertRaisesRegex(ValueError, "output channels"):
            _gptq_w8_to_channelwise_w8a8(
                torch.zeros((8, 30), dtype=torch.int32),
                torch.full((2, 7), 127, dtype=torch.int32),
                torch.ones((2, 30), dtype=torch.float16),
                is_symmetric=True,
            )
        with self.assertRaisesRegex(ValueError, "multiple of 4"):
            _gptq_w8_to_channelwise_w8a8(
                torch.zeros((1, 32), dtype=torch.int32),
                torch.full((2, 8), 127, dtype=torch.int32),
                torch.ones((2, 32), dtype=torch.float16),
                is_symmetric=True,
            )


if __name__ == "__main__":
    unittest.main()
