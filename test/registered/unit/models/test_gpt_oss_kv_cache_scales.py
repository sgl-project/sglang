"""GPT-OSS loads calibrated KV scales without quantizing its BF16 projections."""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from sglang.srt.layers.quantization.kv_cache import BaseKVCacheMethod
from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config
from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.models import gpt_oss
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def quant_configs():
    return {
        "compressed-tensors": CompressedTensorsConfig(
            target_scheme_map={},
            ignore=[],
            quant_format="dense",
            sparsity_scheme_map={},
            sparsity_ignore_list=[],
            kv_cache_scheme={
                "num_bits": 8,
                "type": "float",
                "strategy": "tensor",
                "dynamic": False,
                "symmetric": True,
            },
        ),
        "modelopt": ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            kv_cache_quant_algo="FP8",
            group_size=16,
            use_per_token_activation=False,
        ),
        "mxfp4": Mxfp4Config(is_checkpoint_mxfp4_serialized=True),
    }


def projection(*args, quant_config=None, params_dtype=torch.bfloat16, **kwargs):
    # Isolate projection kernels/TP setup. An attention-only change must not
    # accidentally apply the MoE quantizer to these formerly BF16 weights.
    if quant_config is not None:
        raise AssertionError("GPT-OSS attention projections must stay unquantized")
    return nn.Linear(2, 2, dtype=params_dtype)


def build_model(quant_config, *, kv_cache_dtype: str = "fp8_e4m3"):
    config = SimpleNamespace(
        hidden_size=128,
        intermediate_size=128,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        num_hidden_layers=2,
        num_local_experts=4,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=32,
        rope_parameters={"rope_theta": 10000},
        rms_norm_eps=1e-5,
        attention_bias=True,
        dtype=torch.bfloat16,
    )
    model = gpt_oss.GptOssForCausalLM.__new__(gpt_oss.GptOssForCausalLM)
    nn.Module.__init__(model)
    model.config = config
    model.quant_config = quant_config
    model.model = nn.Module()
    # Keep the real decoder/attention constructors, RadixAttention parameters,
    # quantization methods and public checkpoint loader. No forward is needed.
    with ExitStack() as stack:
        stack.enter_context(
            patch.object(
                gpt_oss,
                "get_parallel",
                return_value=SimpleNamespace(attn_tp_size=1, tp_size=1),
            )
        )
        stack.enter_context(
            patch.object(
                gpt_oss,
                "get_model",
                return_value=SimpleNamespace(kv_cache_dtype=kv_cache_dtype),
            )
        )
        stack.enter_context(
            patch.object(
                gpt_oss,
                "get_exec",
                return_value=SimpleNamespace(
                    kernel=SimpleNamespace(attention_backend="triton")
                ),
            )
        )
        stack.enter_context(
            patch.object(gpt_oss, "QKVParallelLinear", side_effect=projection)
        )
        stack.enter_context(
            patch.object(gpt_oss, "RowParallelLinear", side_effect=projection)
        )
        stack.enter_context(
            patch.object(gpt_oss, "get_rope", return_value=nn.Identity())
        )
        stack.enter_context(
            patch.object(
                gpt_oss, "GptOssSparseMoeBlock", side_effect=lambda **kw: nn.Identity()
            )
        )
        stack.enter_context(
            patch.object(gpt_oss, "RMSNorm", side_effect=lambda *a, **kw: nn.Identity())
        )
        stack.enter_context(
            patch.object(
                gpt_oss, "append_stages", return_value=(nn.Identity(), nn.Identity())
            )
        )
        model.model.layers = nn.ModuleList(
            gpt_oss.GptOssDecoderLayer(
                config=config,
                layer_id=i,
                quant_config=quant_config,
                prefix=f"model.layers.{i}",
            )
            for i in range(2)
        )
    return model


class TestGptOssKVCacheScales(CustomTestCase):
    def test_loader_maps_scales_into_existing_attention_parameters(self):
        for naming in ("compressed-tensors", "modelopt", "native"):
            with self.subTest(naming=naming):
                model = build_model(None)
                model.quant_config = quant_configs()["mxfp4"]
                for layer in model.model.layers:
                    attn = layer.self_attn.attn
                    attn.quant_method = BaseKVCacheMethod(model.quant_config)
                    attn.quant_method.create_weights(attn)
                prefix = "model.layers.0.self_attn"
                components = {
                    "compressed-tensors": ("", ""),
                    "modelopt": ("k_proj.", "v_proj."),
                    "native": ("attn.", "attn."),
                }
                k_prefix, v_prefix = components[naming]
                model.load_weights(
                    iter(
                        [
                            (f"{prefix}.{k_prefix}k_scale", torch.tensor(0.5)),
                            (f"{prefix}.{v_prefix}v_scale", torch.tensor(0.125)),
                        ]
                    )
                )
                attn = model.model.layers[0].self_attn.attn
                self.assertEqual(attn.k_scale.item(), 0.5)
                self.assertEqual(attn.v_scale.item(), 0.125)

    def test_mxfp4_can_create_attention_scale_parameters(self):
        for serialized in (False, True):
            with self.subTest(serialized=serialized):
                attn = RadixAttention(
                    num_heads=2,
                    head_dim=64,
                    scaling=0.125,
                    num_kv_heads=1,
                    layer_id=0,
                    quant_config=Mxfp4Config(is_checkpoint_mxfp4_serialized=serialized),
                )
                self.assertIsInstance(attn.k_scale, nn.Parameter)
                self.assertIsInstance(attn.v_scale, nn.Parameter)

    def test_checkpoint_scales_reach_each_attention_layer(self):
        for quant_name, quant_config in quant_configs().items():
            for naming in ("compressed-tensors", "modelopt", "native"):
                with self.subTest(quant=quant_name, naming=naming):
                    model = build_model(quant_config)
                    weights = []
                    expected = [(0.5, 0.125), (0.25, 0.0625)]
                    for i, scales in enumerate(expected):
                        prefix = f"model.layers.{i}.self_attn"
                        for kind, scale in zip(("k", "v"), scales):
                            component = (
                                f"{kind}_proj."
                                if naming == "modelopt"
                                else "attn."
                                if naming == "native"
                                else ""
                            )
                            weights.append(
                                (
                                    f"{prefix}.{component}{kind}_scale",
                                    torch.tensor(scale),
                                )
                            )
                    model.load_weights(iter(weights))
                    for layer, (k_scale, v_scale) in zip(model.model.layers, expected):
                        attn = layer.self_attn.attn
                        self.assertIsNotNone(attn.quant_method)
                        attn.quant_method.process_weights_after_loading(attn)
                        self.assertEqual(attn.k_scale.item(), k_scale)
                        self.assertEqual(attn.v_scale.item(), v_scale)
                        self.assertEqual(attn.k_scale_float, k_scale)
                        self.assertEqual(attn.v_scale_float, v_scale)
                        self.assertEqual(
                            layer.self_attn.qkv_proj.weight.dtype, torch.bfloat16
                        )
                        self.assertEqual(
                            layer.self_attn.o_proj.weight.dtype, torch.bfloat16
                        )

    def test_missing_scales_keep_unit_defaults(self):
        for name, config in quant_configs().items():
            with self.subTest(quant=name):
                model = build_model(config)
                model.load_weights(iter([]))
                for layer in model.model.layers:
                    attn = layer.self_attn.attn
                    self.assertIsNotNone(attn.quant_method)
                    attn.quant_method.process_weights_after_loading(attn)
                    self.assertEqual(
                        (attn.k_scale_float, attn.v_scale_float), (1.0, 1.0)
                    )

    def test_legacy_shared_scale_and_pipeline_filter(self):
        model = build_model(quant_configs()["mxfp4"])
        model.model.start_layer, model.model.end_layer = 1, 2
        model.load_weights(
            iter(
                [
                    ("model.layers.0.self_attn.kv_scale", torch.tensor(0.5)),
                    ("model.layers.1.self_attn.kv_scale", torch.tensor(0.25)),
                    ("model.layers.7.self_attn.kv_scale", torch.tensor(0.125)),
                ]
            )
        )
        for i, expected in enumerate((1.0, 0.25)):
            attn = model.model.layers[i].self_attn.attn
            self.assertIsNotNone(attn.quant_method)
            attn.quant_method.process_weights_after_loading(attn)
            self.assertEqual(
                (attn.k_scale_float, attn.v_scale_float), (expected, expected)
            )

    def test_auto_kv_cache_dtype_enables_scales_only_for_fp8_declared_checkpoints(self):
        for quant_name, quant_config in quant_configs().items():
            with self.subTest(quant=quant_name):
                model = build_model(quant_config, kv_cache_dtype="auto")
                model.load_weights(
                    iter(
                        [
                            ("model.layers.0.self_attn.k_scale", torch.tensor(0.5)),
                            ("model.layers.0.self_attn.v_scale", torch.tensor(0.125)),
                        ]
                    )
                )
                attn = model.model.layers[0].self_attn.attn
                if quant_name in ("compressed-tensors", "modelopt"):
                    self.assertIsNotNone(attn.quant_method)
                    attn.quant_method.process_weights_after_loading(attn)
                    self.assertEqual(
                        (attn.k_scale_float, attn.v_scale_float), (0.5, 0.125)
                    )
                else:
                    # MXFP4 does not declare FP8 KV under auto, so storage is BF16.
                    self.assertIsNone(attn.quant_method)
                    self.assertIsNone(attn.k_scale)
                    self.assertIsNone(attn.v_scale)

    def test_bf16_kv_cache_dtype_keeps_scales_unset(self):
        for kv_cache_dtype in ("bf16", "bfloat16"):
            for quant_name, quant_config in quant_configs().items():
                with self.subTest(kv_cache_dtype=kv_cache_dtype, quant=quant_name):
                    model = build_model(quant_config, kv_cache_dtype=kv_cache_dtype)
                    model.load_weights(
                        iter(
                            [
                                ("model.layers.0.self_attn.k_scale", torch.tensor(0.5)),
                                (
                                    "model.layers.0.self_attn.v_scale",
                                    torch.tensor(0.125),
                                ),
                                (
                                    "model.layers.1.self_attn.k_proj.k_scale",
                                    torch.tensor(0.25),
                                ),
                                (
                                    "model.layers.1.self_attn.v_proj.v_scale",
                                    torch.tensor(0.0625),
                                ),
                            ]
                        )
                    )
                    for layer in model.model.layers:
                        attn = layer.self_attn.attn
                        self.assertIsNone(attn.quant_method)
                        self.assertIsNone(attn.k_scale)
                        self.assertIsNone(attn.v_scale)
                        self.assertIsNone(attn.k_scale_float)
                        self.assertIsNone(attn.v_scale_float)

    def test_unquantized_attention_is_unchanged(self):
        model = build_model(None)
        for layer in model.model.layers:
            attn = layer.self_attn.attn
            self.assertIsNone(attn.quant_method)
            self.assertIsNone(attn.k_scale)
            self.assertIsNone(attn.v_scale)


if __name__ == "__main__":
    unittest.main()
