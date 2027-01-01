"""Muse Glimmer QKV fusion follows QuantizationConfig.can_fuse_qkv."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.linear import QKVParallelLinear
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.gguf import GGUFConfig
from sglang.srt.layers.quantization.modelopt_quant import ModelOptMixedPrecisionConfig
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.models import muse_glimmer as muse_glimmer_mod
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _StubQuantConfig(QuantizationConfig):
    def __init__(self, fuse_qkv: bool):
        super().__init__()
        self._fuse_qkv = fuse_qkv

    def get_name(self) -> str:
        return "stub_quant"

    def get_supported_act_dtypes(self):
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 70

    @staticmethod
    def get_config_filenames():
        return []

    @classmethod
    def from_config(cls, config):
        return cls(fuse_qkv=True)

    def get_scaled_act_names(self):
        return []

    def get_quant_method(self, layer, prefix):
        if isinstance(layer, torch.nn.Linear) or hasattr(layer, "input_size"):
            return UnquantizedLinearMethod()
        return None

    def can_fuse_qkv(self, prefix: str) -> bool:
        return self._fuse_qkv


def _make_config(num_kv_heads: int = 2) -> SimpleNamespace:
    return SimpleNamespace(
        hidden_size=256,
        head_dim=64,
        num_attention_heads=16,
        num_key_value_heads=num_kv_heads,
        qk_scale_factor=1.0,
        no_rope_layers=[0],
        layer_types=["full_attention"],
        use_qk_norm=True,
        use_attn_output_gate=True,
        rms_norm_eps=1e-5,
        max_position_embeddings=1024,
        rope_theta=10000.0,
        rope_is_neox_style=False,
        sliding_window=128,
    )


class TestMuseGlimmerQKVFusion(CustomTestCase):
    def _build_attention(self, quant_config, *, tp_size: int = 4, num_kv_heads: int = 2):
        parallel = SimpleNamespace(tp_size=tp_size)
        with (
            patch.object(muse_glimmer_mod, "get_parallel", return_value=parallel),
            patch(
                "sglang.srt.layers.linear.get_group_rank_size",
                return_value=(0, tp_size),
            ),
            patch(
                "sglang.srt.layers.linear._resolve_linear_group",
                return_value=object(),
            ),
            patch.object(
                muse_glimmer_mod, "RadixAttention", return_value=torch.nn.Identity()
            ),
        ):
            return muse_glimmer_mod.MuseGlimmerAttention(
                _make_config(num_kv_heads=num_kv_heads),
                layer_id=0,
                quant_config=quant_config,
                prefix="model.layers.0.self_attn",
            )

    def test_quant_config_defaults_and_overrides(self):
        class _DefaultQuantConfig(QuantizationConfig):
            def get_name(self) -> str:
                return "default_stub"

            def get_supported_act_dtypes(self):
                return [torch.bfloat16]

            @classmethod
            def get_min_capability(cls) -> int:
                return 70

            @staticmethod
            def get_config_filenames():
                return []

            @classmethod
            def from_config(cls, config):
                return cls()

            def get_scaled_act_names(self):
                return []

            def get_quant_method(self, layer, prefix):
                return None

        self.assertTrue(
            _DefaultQuantConfig().can_fuse_qkv("model.layers.0.self_attn")
        )

        mixed = ModelOptMixedPrecisionConfig.from_config(
            {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "model.layers.0.self_attn.q_proj": {"quant_algo": "FP8"},
                    "model.layers.0.self_attn.k_proj": {"quant_algo": "FP8"},
                    "model.layers.0.self_attn.v_proj": {"quant_algo": "FP8"},
                },
            }
        )
        self.assertFalse(mixed.can_fuse_qkv("model.layers.0.self_attn"))
        self.assertFalse(GGUFConfig().can_fuse_qkv("model.layers.0.self_attn"))

    def test_fusable_quant_allows_tp_gt_kv_heads(self):
        attn = self._build_attention(_StubQuantConfig(fuse_qkv=True), tp_size=4, num_kv_heads=2)
        self.assertFalse(attn.unfused_qkv)
        self.assertIsInstance(attn.qkv_proj, QKVParallelLinear)
        self.assertEqual(attn.qkv_proj.num_kv_heads, 1)
        self.assertEqual(attn.qkv_proj.num_kv_head_replicas, 2)
        self.assertEqual(attn.num_kv_heads, 1)

    def test_non_fusable_quant_keeps_unfused_guard(self):
        with self.assertRaisesRegex(
            ValueError,
            "unfused q/k/v needs num_key_value_heads >= tp_size",
        ):
            self._build_attention(_StubQuantConfig(fuse_qkv=False), tp_size=4, num_kv_heads=2)


if __name__ == "__main__":
    unittest.main()
