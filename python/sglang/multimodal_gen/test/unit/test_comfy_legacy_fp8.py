"""ComfyUI FP8 files written before comfy_quant metadata (fp8_scaled, fp8_e4m3fn)."""

import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from sglang.multimodal_gen.configs.models.dits.wanvideo import WanVideoArchConfig
from sglang.multimodal_gen.runtime.layers.linear import ReplicatedLinear
from sglang.multimodal_gen.runtime.layers.quantization.comfy_fp8 import (
    ComfyLegacyFp8LinearMethod,
    build_comfy_legacy_fp8_config,
    comfy_legacy_fp8_weights,
)

_WAN_MAPPING = WanVideoArchConfig().param_names_mapping


class TestComfyLegacyFp8Detection(unittest.TestCase):
    def test_original_wan_layers_are_keyed_by_runtime_prefix(self):
        config = build_comfy_legacy_fp8_config(
            {
                "blocks.0.self_attn.q.weight": "F8_E4M3",
                "blocks.0.self_attn.q.scale_weight": "F32",
                "head.head.weight": "F8_E4M3",
                "head.head.scale_weight": "F32",
                "blocks.0.norm3.weight": "F16",
            },
            _WAN_MAPPING,
        )
        self.assertEqual(set(config.layer_markers), {"blocks.0.to_q", "proj_out"})
        self.assertTrue(config.layer_markers["proj_out"]["_legacy_scale"])
        self.assertEqual(
            config.legacy_runtime_prefixes["blocks.0.self_attn.q"], "blocks.0.to_q"
        )

    def test_plain_fp8_has_unit_scale(self):
        config = build_comfy_legacy_fp8_config({"proj_out.weight": "F8_E4M3"}, {})
        self.assertFalse(config.layer_markers["proj_out"]["_legacy_scale"])

    def test_no_fp8_weight_is_not_this_format(self):
        self.assertIsNone(
            build_comfy_legacy_fp8_config({"proj_out.weight": "BF16"}, {})
        )

    def test_file_with_other_scale_tensors_is_not_this_format(self):
        for suffix in ("weight_scale", "input_scale", "comfy_quant"):
            self.assertIsNone(
                build_comfy_legacy_fp8_config(
                    {"a.weight": "F8_E4M3", f"a.{suffix}": "F32"}, {}
                )
            )

    def test_e5m2_is_rejected_with_the_alternative(self):
        with self.assertRaisesRegex(ValueError, "e4m3fn release"):
            build_comfy_legacy_fp8_config({"a.weight": "F8_E5M2"}, {})

    def test_partially_scaled_file_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "no scale_weight"):
            build_comfy_legacy_fp8_config(
                {
                    "a.weight": "F8_E4M3",
                    "a.scale_weight": "F32",
                    "b.weight": "F8_E4M3",
                },
                {},
            )


class TestComfyLegacyFp8Loading(unittest.TestCase):
    def _layer(self, has_scale):
        config = build_comfy_legacy_fp8_config(
            {
                "proj.weight": "F8_E4M3",
                **({"proj.scale_weight": "F32"} if has_scale else {}),
            },
            {},
        )
        layer = ReplicatedLinear(
            32,
            16,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=config,
            prefix="proj",
        )
        return layer

    def test_scale_is_registered_under_the_checkpoint_name(self):
        layer = self._layer(has_scale=True)
        self.assertIsInstance(layer.quant_method, ComfyLegacyFp8LinearMethod)
        params = dict(layer.named_parameters())
        self.assertIn("scale_weight", params)
        self.assertNotIn("weight_scale", params)

    def test_unscaled_layer_defaults_its_scale_to_one(self):
        layer = self._layer(has_scale=False)
        self.assertEqual(layer.weight_scale.missing_param_init, "ones")


class TestComfyLegacyFp8Weights(unittest.TestCase):
    def test_unquantized_layers_get_decoded_weights(self):
        """Embedders and the final projection load as weight * scale_weight."""
        q = torch.randn(8, 8).to(torch.float8_e4m3fn)
        head = torch.randn(4, 8).to(torch.float8_e4m3fn)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "wan_fp8_scaled.safetensors")
            save_file(
                {
                    "blocks.0.self_attn.q.weight": q,
                    "blocks.0.self_attn.q.scale_weight": torch.tensor(0.5),
                    "head.head.weight": head,
                    "head.head.scale_weight": torch.tensor(0.25),
                    "head.head.bias": torch.zeros(4, dtype=torch.float16),
                    "blocks.0.self_attn.q.scale_input": torch.tensor(1.0),
                    "scaled_fp8": torch.empty(0, dtype=torch.float8_e4m3fn),
                },
                path,
            )
            config = build_comfy_legacy_fp8_config(
                {
                    "blocks.0.self_attn.q.weight": "F8_E4M3",
                    "blocks.0.self_attn.q.scale_weight": "F32",
                    "head.head.weight": "F8_E4M3",
                    "head.head.scale_weight": "F32",
                },
                _WAN_MAPPING,
            )
            config.selected = ["blocks.0.to_q"]  # proj_out is built unquantized
            loaded = dict(comfy_legacy_fp8_weights([path], config))

        self.assertEqual(
            set(loaded),
            {
                "blocks.0.self_attn.q.weight",
                "blocks.0.self_attn.q.scale_weight",
                "head.head.weight",
                "head.head.bias",
            },
        )
        self.assertEqual(
            loaded["blocks.0.self_attn.q.weight"].dtype, torch.float8_e4m3fn
        )
        torch.testing.assert_close(loaded["head.head.weight"], head.float() * 0.25)

    def test_whole_model_prefix_is_stripped(self):
        """Comfy-Org whole-model files keep the DiT under model.diffusion_model."""
        weight = torch.randn(4, 8).to(torch.float8_e4m3fn)
        bias = torch.randn(4).to(torch.float8_e4m3fn)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "qwen_fp8_e4m3fn.safetensors")
            save_file(
                {
                    "model.diffusion_model.proj_out.weight": weight,
                    "model.diffusion_model.proj_out.bias": bias,
                },
                path,
            )
            config = build_comfy_legacy_fp8_config(
                {
                    "model.diffusion_model.proj_out.weight": "F8_E4M3",
                    "model.diffusion_model.proj_out.bias": "F8_E4M3",
                },
                {},
            )
            loaded = dict(comfy_legacy_fp8_weights([path], config))

        self.assertEqual(set(config.layer_markers), {"proj_out"})
        self.assertEqual(set(loaded), {"proj_out.weight", "proj_out.bias"})
        torch.testing.assert_close(loaded["proj_out.weight"], weight.float())


if __name__ == "__main__":
    unittest.main()
