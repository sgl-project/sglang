"""
This unittest is introduced in #22360, preventing duplicate transformer safetensors variants being loaded together
"""

import json
import sys
import tempfile
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from sglang.multimodal_gen.configs.models.dits.minimax_h3 import MiniMaxH3DiTArchConfig

partial_json_parser = types.ModuleType("partial_json_parser")
partial_json_parser_core = types.ModuleType("partial_json_parser.core")
partial_json_parser_exceptions = types.ModuleType("partial_json_parser.core.exceptions")
partial_json_parser_options = types.ModuleType("partial_json_parser.core.options")


class _MalformedJSON(Exception):
    pass


class _Allow:
    STR = 1
    OBJ = 2
    ARR = 4
    ALL = STR | OBJ | ARR


def _loads(input_str, _flags=None):
    return json.loads(input_str)


partial_json_parser_exceptions.MalformedJSON = _MalformedJSON
partial_json_parser_options.Allow = _Allow
partial_json_parser.loads = _loads
sys.modules.setdefault("partial_json_parser", partial_json_parser)
sys.modules.setdefault("partial_json_parser.core", partial_json_parser_core)
sys.modules.setdefault(
    "partial_json_parser.core.exceptions", partial_json_parser_exceptions
)
sys.modules.setdefault("partial_json_parser.core.options", partial_json_parser_options)

from sglang.multimodal_gen.runtime.layers.linear import (
    LinearBase,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization.auto_round import (
    AutoRoundConfig,
)
from sglang.multimodal_gen.runtime.layers.quantization.comfy.fp8 import (
    ComfyFp8Config,
    ComfyFullPrecisionFp8LinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization.configs.convrot_int8_config import (
    ConvRotInt8Config,
)
from sglang.multimodal_gen.runtime.layers.quantization.configs.kitchen_w4a4_config import (
    KitchenW4A4Config,
)
from sglang.multimodal_gen.runtime.layers.quantization.configs.kitchen_w4a8_config import (
    KitchenW4A8Config,
)
from sglang.multimodal_gen.runtime.layers.quantization.configs.nunchaku_config import (
    NunchakuConfig,
)
from sglang.multimodal_gen.runtime.layers.quantization.convrot.kitchen import (
    ConvRotInt8ComfyKitchenLinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization.fp8 import (
    Fp8Config,
    Fp8LinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization.mixed_precision import (
    MixedPrecisionConfig,
    PrecisionRule,
)
from sglang.multimodal_gen.runtime.layers.quantization.modelopt.config import (
    ModelOptFp4Config,
    ModelOptFp4LinearMethod,
    ModelOptFp8Config,
    ModelOptFp8LinearMethod,
    _prepare_nvfp4_weight_bytes,
)
from sglang.multimodal_gen.runtime.layers.quantization.modelopt.fp8 import (
    ModelOptFp8Config as FlatModelOptFp8Config,
)
from sglang.multimodal_gen.runtime.layers.quantization.modelopt.fp8 import (
    ModelOptFp8LinearMethod as FlatModelOptFp8LinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization.mxfp8 import (
    ComfyMXFP8LinearMethod,
    MXFP8Config,
)
from sglang.multimodal_gen.runtime.loader.checkpoints.minimax_h3 import (
    inspect_minimax_h3_safetensors,
    resolve_minimax_h3_checkpoint_quantization,
    validate_minimax_h3_checkpoint_variant,
)
from sglang.multimodal_gen.runtime.loader.component_loaders import transformer_loader
from sglang.multimodal_gen.runtime.loader.component_loaders.transformer_loader import (
    TransformerLoader,
    _default_quantized_attention_backend,
    _resolve_checkpoint_load_device,
    _validate_fsdp_quantization,
    _warn_if_expected_param_dtype_missing,
)
from sglang.multimodal_gen.runtime.loader.quantization import (
    _resolve_quant_method_name,
    build_nvfp4_config_from_safetensors_list,
    get_quant_config,
)
from sglang.multimodal_gen.runtime.loader.transformer_load_utils import (
    TransformerQuantLoadSpec,
    _Flux2Nvfp4FallbackAdapter,
    _needs_device_weight_postprocess,
    _resolve_quant_config,
    _resolve_weight_override_quantization,
    resolve_transformer_checkpoint_files,
    resolve_transformer_quant_load_spec,
)
from sglang.multimodal_gen.runtime.loader.utils import (
    get_param_names_mapping,
    hf_to_custom_state_dict,
)
from sglang.multimodal_gen.runtime.loader.weight_load_plan import WeightLoadPlan
from sglang.multimodal_gen.runtime.loader.weights.source import (
    filter_duplicate_precision_variant_safetensors,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits.flux import FluxSingleTransformerBlock
from sglang.multimodal_gen.runtime.models.dits.flux_2 import (
    Flux2Attention,
    Flux2Transformer2DModel,
)
from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import MiniMaxH3DiTModel
from sglang.multimodal_gen.runtime.models.dits.qwen_image import (
    QwenImageTransformer2DModel,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.platforms.interface import DeviceCapability
from sglang.multimodal_gen.tools.build_modelopt_nvfp4_transformer import (
    _updated_quant_config,
)
from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
    NPUMXFP8LinearMethod,
)
from sglang.srt.layers.quantization.bitsandbytes import (
    BitsAndBytesConfig as SRTBitsAndBytesConfig,
)
from sglang.srt.layers.quantization.fp8 import Fp8Config as SRTFp8Config
from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod as SRTFp8LinearMethod
from sglang.srt.runtime_context import override_platform

# convrot_int8 picks its kernel backend from the GPU; pin comfy_kitchen so these
# cases do not depend on the runner.
_CONVROT_JIT_AVAILABLE = (
    "sglang.multimodal_gen.runtime.layers.quantization.configs.convrot_int8_config."
    "_jit_available"
)


class _FakeFluxTransformer:
    pass


class _FakeQuantConfig:
    @classmethod
    def get_name(cls):
        return "modelopt_fp4"


def _make_quant_config(name: str, **attrs):
    cls = type(
        f"_Fake{name.title().replace('_', '')}QuantConfig",
        (),
        {"get_name": classmethod(lambda cls: name)},
    )
    quant_config = cls()
    for attr_name, attr_value in attrs.items():
        setattr(quant_config, attr_name, attr_value)
    return quant_config


class TestTransformerQuantHelpers(unittest.TestCase):
    def test_modelopt_fp8_packed_cutlass_preserves_checkpoint_shard_scales(self):
        for fnuz in (False, True):
            with (
                self.subTest(fnuz=fnuz),
                patch(
                    "sglang.multimodal_gen.runtime.layers.quantization."
                    "modelopt.config.is_fp8_fnuz",
                    return_value=fnuz,
                ),
            ):
                method = ModelOptFp8LinearMethod(
                    ModelOptFp8Config(is_checkpoint_fp8_serialized=True)
                )
                method.cutlass_fp8_supported = True
                layer = torch.nn.Module()
                layer.logical_widths = [2, 2, 2]
                values = torch.arange(24, dtype=torch.float32).reshape(6, 4)
                values[0, 0] = -0.0
                weight = values.to(torch.float8_e4m3fn)
                scales = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32)
                layer.register_parameter(
                    "weight", torch.nn.Parameter(weight.clone(), requires_grad=False)
                )
                layer.register_parameter(
                    "weight_scale",
                    torch.nn.Parameter(scales.clone(), requires_grad=False),
                )
                layer.register_parameter(
                    "input_scale",
                    torch.nn.Parameter(torch.ones(3), requires_grad=False),
                )

                method.process_weights_after_loading(layer)

                factor = 2 if fnuz else 1
                expected_dtype = torch.float8_e4m3fnuz if fnuz else torch.float8_e4m3fn
                self.assertEqual(layer.weight.dtype, expected_dtype)
                expected_scales = scales.repeat_interleave(2).view(-1, 1)
                torch.testing.assert_close(layer.weight_scale, expected_scales * factor)
                torch.testing.assert_close(
                    layer.input_scale, torch.tensor(float(factor))
                )
                torch.testing.assert_close(
                    layer.weight.t().float() * layer.weight_scale,
                    weight.float() * expected_scales,
                    atol=0,
                    rtol=0,
                )

    def test_modelopt_fp8_packed_cutlass_requantizes_incomplete_shard_scales(self):
        method = ModelOptFp8LinearMethod(
            ModelOptFp8Config(is_checkpoint_fp8_serialized=True)
        )
        method.cutlass_fp8_supported = True
        layer = torch.nn.Module()
        layer.logical_widths = [2, 2, 2]
        weight = (
            torch.arange(24, dtype=torch.float32).reshape(6, 4).to(torch.float8_e4m3fn)
        )
        layer.register_parameter(
            "weight", torch.nn.Parameter(weight.clone(), requires_grad=False)
        )
        layer.register_parameter(
            "weight_scale",
            torch.nn.Parameter(
                torch.tensor(
                    [0.1, torch.finfo(torch.float32).min, 0.3],
                    dtype=torch.float32,
                ),
                requires_grad=False,
            ),
        )
        layer.register_parameter(
            "input_scale",
            torch.nn.Parameter(torch.ones(3, dtype=torch.float32), requires_grad=False),
        )

        with patch(
            "sglang.multimodal_gen.runtime.layers.quantization.modelopt.config."
            "requantize_with_max_scale",
            return_value=(torch.tensor(0.3), weight.clone()),
        ) as requantize:
            method.process_weights_after_loading(layer)

        requantize.assert_called_once()
        torch.testing.assert_close(layer.weight, weight.t(), rtol=0, atol=0)
        torch.testing.assert_close(
            layer.weight_scale, torch.full((6, 1), 0.3), rtol=0, atol=0
        )

    def test_flat_modelopt_fp8_preserves_distinct_shard_scales(self):
        """Fused flat ModelOpt FP8 keeps per-shard scales and rejects invalid ones."""
        widths = [4, 1, 1]
        weight = (
            torch.arange(24, dtype=torch.float32).reshape(6, 4).to(torch.float8_e4m3fn)
        )
        scales = torch.tensor([0.125, 0.25, 0.5])
        row_scales = scales.repeat_interleave(torch.tensor(widths)).view(-1, 1)
        method = FlatModelOptFp8LinearMethod(FlatModelOptFp8Config())

        for cutlass in (True, False):
            with self.subTest(cutlass=cutlass):
                method.cutlass_fp8_supported = cutlass
                layer = torch.nn.Module()
                method.create_weights(layer, 4, widths, 4, 6, torch.bfloat16)
                layer.weight.data.copy_(weight)
                layer.weight_scale.data.copy_(scales)
                layer.input_scale.data.fill_(1.0)
                method.process_weights_after_loading(layer)

                torch.testing.assert_close(
                    layer.weight.t().float() * layer.weight_scale,
                    weight.float() * row_scales,
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    layer.weight_scale,
                    row_scales if cutlass else torch.tensor(0.5),
                    rtol=0,
                    atol=0,
                )
                if cutlass:
                    self.assertTrue(
                        torch.equal(
                            layer.weight.t().view(torch.uint8), weight.view(torch.uint8)
                        )
                    )

        sentinel = torch.finfo(torch.float32).min
        for bad_scales, pattern in (
            ([0.125, sentinel, 0.5], "Missing FP8 weight_scale"),
            ([0.125, 0.0, 0.5], "finite and positive"),
            ([0.125, float("inf"), 0.5], "finite and positive"),
            ([0.125, 0.5], "Expected 1 or 3"),
        ):
            with self.subTest(bad_scales=bad_scales):
                layer.weight_scale = torch.nn.Parameter(
                    torch.tensor(bad_scales, dtype=torch.float32), requires_grad=False
                )
                with self.assertRaisesRegex(ValueError, pattern):
                    method.process_weights_after_loading(layer)

    @staticmethod
    def _make_fp8_layer(method, widths, k, w_s=None, in_s=None, dtype=torch.bfloat16):
        method.cutlass_fp8_supported = True
        if isinstance(method, Fp8LinearMethod):
            method.use_marlin = False
        layer = torch.nn.Module()
        layer.output_sizes, layer.tp_size, layer.params_dtype = widths, 1, dtype
        method.create_weights(layer, k, widths, k, sum(widths), dtype)
        layer.weight.data.fill_(1.0)
        if w_s is not None:
            layer.weight_scale.data.copy_(torch.tensor(w_s, dtype=torch.float32))
        if in_s is not None and layer.input_scale is not None:
            layer.input_scale.data.copy_(torch.tensor(in_s, dtype=torch.float32))
        return layer

    def test_pertensor_fp8_bmm_routing_guards_shard_scales_and_alignment(self):
        """BMM enables only on SM120 for aligned finite shared scales and valid
        static activation scales across all three FP8 loaders, keeping [N, 1] scales."""
        quant_pkg = "sglang.multimodal_gen.runtime.layers.quantization"
        hf_cfg = ModelOptFp8Config(is_checkpoint_fp8_serialized=True)
        static_cfg = Fp8Config(
            is_checkpoint_fp8_serialized=True, activation_scheme="static"
        )
        with (
            override_platform(is_sm120=True),
            patch(f"{quant_pkg}.modelopt.config.is_fp8_fnuz", return_value=False),
            patch(f"{quant_pkg}.fp8._is_fp8_fnuz", False),
            patch(
                f"{quant_pkg}.modelopt.fp8.flashinfer_per_tensor_fp8_supported",
                return_value=True,
            ),
        ):
            for label, widths, k, w_s, in_s, expect_bmm in (
                ("distinct_in", [16, 16], 32, [0.25, 0.25], [0.5, 0.75], True),
                ("distinct_w", [16, 32], 32, [0.25, 0.5], [0.5, 0.5], False),
                ("zero_in", [16, 16], 32, [0.25, 0.25], [0.5, 0.0], False),
                ("unaligned_n", [150], 80, [0.25], [0.5], False),
                ("unaligned_k", [32], 24, [0.25], [0.5], False),
            ):
                with self.subTest(case=label):
                    method = ModelOptFp8LinearMethod(hf_cfg)
                    layer = self._make_fp8_layer(method, widths, k, w_s, in_s)
                    method.process_weights_after_loading(layer)
                    self.assertIs(layer.use_flashinfer_bmm, expect_bmm)
                    self.assertEqual(tuple(layer.weight_scale.shape), (sum(widths), 1))
                    if label == "distinct_in":
                        torch.testing.assert_close(
                            layer.input_scale, torch.tensor(0.75), rtol=0, atol=0
                        )

            for platform_kw in (
                {"is_sm90": True, "is_sm120": False},
                {"is_sm100": True, "is_sm120": False},
            ):
                with (
                    self.subTest(platform=platform_kw),
                    override_platform(**platform_kw),
                ):
                    method = ModelOptFp8LinearMethod(hf_cfg)
                    non_sm120 = self._make_fp8_layer(
                        method, [32], 32, w_s=[0.25], in_s=[0.5]
                    )
                    method.process_weights_after_loading(non_sm120)
                    self.assertFalse(non_sm120.use_flashinfer_bmm)

            for cls, cfg in (
                (ModelOptFp8LinearMethod, hf_cfg),
                (FlatModelOptFp8LinearMethod, FlatModelOptFp8Config()),
                (Fp8LinearMethod, static_cfg),
            ):
                for shard_id, expect_bmm in ((None, True), (0, False)):
                    with self.subTest(cls=cls.__module__, shard_id=shard_id):
                        method = cls(cfg)
                        layer = self._make_fp8_layer(
                            method, [16, 32], 32, in_s=[0.5, 0.5]
                        )
                        MergedColumnParallelLinear.weight_loader_v2(
                            layer,
                            layer.weight_scale,
                            torch.tensor([0.25]),
                            loaded_shard_id=shard_id,
                        )
                        if shard_id == 0 and cls is FlatModelOptFp8LinearMethod:
                            with self.assertRaisesRegex(
                                ValueError, "Missing FP8 weight_scale"
                            ):
                                method.process_weights_after_loading(layer)
                        else:
                            method.process_weights_after_loading(layer)
                            self.assertIs(layer.use_flashinfer_bmm, expect_bmm)

            dyn = Fp8LinearMethod(
                Fp8Config(
                    is_checkpoint_fp8_serialized=True, activation_scheme="dynamic"
                )
            )
            dyn_layer = self._make_fp8_layer(dyn, [16, 32], 32, w_s=[0.25, 0.5])
            dyn.process_weights_after_loading(dyn_layer)
            self.assertFalse(dyn_layer.use_flashinfer_bmm)
            torch.testing.assert_close(
                dyn_layer.weight_scale,
                torch.cat([torch.full((16, 1), 0.25), torch.full((32, 1), 0.5)]),
                rtol=0,
                atol=0,
            )

    def test_pertensor_fp8_apply_quality_tier_and_unwrap_contract(self):
        """Only lossless requests dispatch to BMM with unwrapped plain tensors and
        0-D weight_scale across ModelOpt and static FP8 loaders; exact keeps apply_fp8_linear."""
        quant_pkg = "sglang.multimodal_gen.runtime.layers.quantization"
        x = torch.zeros((2, 16), dtype=torch.float8_e4m3fn)

        def _bmm_stub(
            *, weight, weight_scale, input_scale, pre_quant_output_dtype, **_
        ):
            self.assertEqual(weight_scale.ndim, 0)
            self.assertIs(pre_quant_output_dtype, torch.float16)
            for t in (weight, weight_scale, input_scale):
                self.assertIs(type(t), torch.Tensor)
            return torch.ones(2, 32, dtype=torch.float16)

        def _ref_stub(*, weight_scale, pre_quant_output_dtype, **_):
            self.assertEqual(tuple(weight_scale.shape), (32, 1))
            self.assertIs(pre_quant_output_dtype, torch.float16)
            return torch.zeros(2, 32, dtype=torch.float16)

        with (
            override_platform(is_sm120=True),
            patch(f"{quant_pkg}.modelopt.config.is_fp8_fnuz", return_value=False),
            patch(f"{quant_pkg}.fp8._is_fp8_fnuz", False),
            patch(
                f"{quant_pkg}.modelopt.fp8.flashinfer_per_tensor_fp8_supported",
                return_value=True,
            ),
            patch(
                f"{quant_pkg}.modelopt.fp8.apply_fp8_linear_bmm_flashinfer",
                side_effect=_bmm_stub,
            ),
        ):
            for cls, cfg, ref_mod in (
                (
                    ModelOptFp8LinearMethod,
                    ModelOptFp8Config(is_checkpoint_fp8_serialized=True),
                    "modelopt.fp8",
                ),
                (
                    Fp8LinearMethod,
                    Fp8Config(
                        is_checkpoint_fp8_serialized=True, activation_scheme="static"
                    ),
                    "fp8",
                ),
            ):
                method = cls(cfg)
                layer = self._make_fp8_layer(
                    method, [32], 16, w_s=[0.25], in_s=[0.5], dtype=torch.float16
                )
                method.process_weights_after_loading(layer)
                with (
                    self.subTest(mod=ref_mod),
                    torch.no_grad(),
                    patch(
                        f"{quant_pkg}.{ref_mod}.apply_fp8_linear", side_effect=_ref_stub
                    ),
                ):
                    self.assertEqual(method.apply(layer, x).sum().item(), 0)
                    batch = SimpleNamespace(
                        sampling_params=SimpleNamespace(quality="lossless")
                    )
                    with set_forward_context(0, None, forward_batch=batch):
                        self.assertEqual(method.apply(layer, x).sum().item(), 64)
                    batch.sampling_params.quality = "exact"
                    with set_forward_context(0, None, forward_batch=batch):
                        self.assertEqual(method.apply(layer, x).sum().item(), 0)

    def test_modelopt_packed_layer_requires_consistent_shard_precision(self):
        prefix = "blocks.0.attn.to_qkv"
        mapping = {"to_qkv": ["to_q", "to_k", "to_v"]}
        layer = LinearBase(input_size=16, output_size=48)

        quantized = ModelOptFp8Config(
            is_checkpoint_fp8_serialized=True,
            packed_modules_mapping=mapping,
        )
        self.assertIsInstance(
            quantized.get_quant_method(layer, prefix), ModelOptFp8LinearMethod
        )

        excluded = ModelOptFp8Config(
            is_checkpoint_fp8_serialized=True,
            exclude_modules=[
                "blocks.0.attn.to_q",
                "blocks.0.attn.to_k",
                "blocks.0.attn.to_v",
            ],
            packed_modules_mapping=mapping,
        )
        self.assertIsInstance(
            excluded.get_quant_method(layer, prefix), UnquantizedLinearMethod
        )

        partial = ModelOptFp8Config(
            is_checkpoint_fp8_serialized=True,
            exclude_modules=["blocks.0.attn.to_q"],
            packed_modules_mapping=mapping,
        )
        with self.assertRaisesRegex(ValueError, "some but not all shards"):
            partial.get_quant_method(layer, prefix)

    def test_qwen_modelopt_fp8_qkv_checkpoint_tensors_are_merged(self):
        mapping = get_param_names_mapping(
            QwenImageTransformer2DModel.get_param_names_mapping_for_quant_config(
                ModelOptFp8Config(is_checkpoint_fp8_serialized=True)
            )
        )
        prefix = "transformer_blocks.0.attn"
        source = {}
        for shard_id, shard_name in enumerate(("q", "k", "v")):
            source[f"{prefix}.to_{shard_name}.weight"] = torch.full(
                (2, 3), shard_id + 1, dtype=torch.float8_e4m3fn
            )
            source[f"{prefix}.to_{shard_name}.bias"] = torch.full(
                (2,), shard_id + 1, dtype=torch.bfloat16
            )
            source[f"{prefix}.to_{shard_name}.weight_scale"] = torch.tensor(
                [0.1 * (shard_id + 1)], dtype=torch.float32
            )
            source[f"{prefix}.to_{shard_name}.input_scale"] = torch.tensor(
                [0.2 * (shard_id + 1)], dtype=torch.float32
            )

        merged, _ = hf_to_custom_state_dict(source, mapping)

        self.assertEqual(merged[f"{prefix}.to_qkv.weight"].shape, (6, 3))
        self.assertEqual(merged[f"{prefix}.to_qkv.bias"].shape, (6,))
        torch.testing.assert_close(
            merged[f"{prefix}.to_qkv.weight_scale"],
            torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32),
        )
        torch.testing.assert_close(
            merged[f"{prefix}.to_qkv.input_scale"],
            torch.tensor([0.2, 0.4, 0.6], dtype=torch.float32),
        )
        self.assertEqual(
            QwenImageTransformer2DModel.packed_modules_mapping["to_qkv"],
            ["to_q", "to_k", "to_v"],
        )

    def test_qwen_fp4_merges_weights_and_scales_in_qkv_order(self):
        mapping = get_param_names_mapping(
            QwenImageTransformer2DModel.get_param_names_mapping_for_quant_config(
                ModelOptFp4Config()
            )
        )
        prefix = "transformer_blocks.2.attn"
        projections = {
            "to_qkv": ("to_q", "to_k", "to_v"),
            "to_added_qkv": ("add_q_proj", "add_k_proj", "add_v_proj"),
        }
        source = {}
        for group, names in enumerate(projections.values()):
            for value, proj in enumerate(names, 1 + 3 * group):
                name = f"{prefix}.{proj}"
                source[f"{name}.weight"] = torch.full((2, 4), value, dtype=torch.uint8)
                source[f"{name}.bias"] = torch.full((2,), value, dtype=torch.bfloat16)
                source[f"{name}.weight_scale"] = torch.full(
                    (2, 1), value, dtype=torch.float8_e4m3fn
                )
                source[f"{name}.weight_scale_2"] = torch.tensor(0.1 * value)
                source[f"{name}.input_scale"] = torch.tensor(0.2 * value)

        merged, _ = hf_to_custom_state_dict(source, mapping)
        for target, names in projections.items():
            for key in (
                "weight",
                "bias",
                "weight_scale",
                "weight_scale_2",
                "input_scale",
            ):
                with self.subTest(target=target, key=key):
                    parts = [source[f"{prefix}.{name}.{key}"] for name in names]
                    expected = (
                        torch.stack(parts) if parts[0].ndim == 0 else torch.cat(parts)
                    )
                    actual = merged[f"{prefix}.{target}.{key}"]
                    self.assertEqual(actual.dtype, expected.dtype)
                    self.assertTrue(torch.equal(actual.float(), expected.float()))

    def test_qwen_unquantized_qkv_checkpoint_tensors_are_not_merged(self):
        prefix = "transformer_blocks.0.attn"
        source_name = f"{prefix}.to_q.weight"
        mapping = get_param_names_mapping(
            QwenImageTransformer2DModel.get_param_names_mapping_for_quant_config(None)
        )
        target_name, merge_index, total_shards = mapping(source_name)
        self.assertEqual(target_name, source_name)
        self.assertIsNone(merge_index)
        self.assertIsNone(total_shards)

    def test_flux2_modelopt_fp8_qkv_checkpoint_tensors_are_merged(self):
        mapping = get_param_names_mapping(Flux2Transformer2DModel.param_names_mapping)
        prefix = "transformer_blocks.0.attn"
        source = {}
        for projection_prefix in ("to_", "add_"):
            source_names = (
                ("q", "k", "v")
                if projection_prefix == "to_"
                else ("q_proj", "k_proj", "v_proj")
            )
            for shard_id, shard_name in enumerate(source_names):
                name = f"{prefix}.{projection_prefix}{shard_name}"
                source[f"{name}.weight"] = torch.full(
                    (2, 3), shard_id + 1, dtype=torch.float8_e4m3fn
                )
                source[f"{name}.weight_scale"] = torch.tensor(
                    [0.1 * (shard_id + 1)], dtype=torch.float32
                )
                source[f"{name}.input_scale"] = torch.tensor([0.2], dtype=torch.float32)

        merged, _ = hf_to_custom_state_dict(source, mapping)

        for target in ("to_qkv", "to_added_qkv"):
            self.assertEqual(merged[f"{prefix}.{target}.weight"].shape, (6, 3))
            torch.testing.assert_close(
                merged[f"{prefix}.{target}.weight_scale"],
                torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32),
            )
            torch.testing.assert_close(
                merged[f"{prefix}.{target}.input_scale"],
                torch.tensor([0.2, 0.2, 0.2], dtype=torch.float32),
            )
        self.assertEqual(
            Flux2Transformer2DModel.packed_modules_mapping["to_qkv"],
            ["to_q", "to_k", "to_v"],
        )

        # On an unfused model (BF16, Hopper FP8, or TP>1), the source
        # projection names are valid model parameters and the loader must keep
        # them separate rather than producing a nonexistent packed target.
        unmerged, _ = hf_to_custom_state_dict(
            source,
            mapping,
            valid_target_names=set(source),
        )
        self.assertEqual(set(unmerged), set(source))
        for name, tensor in source.items():
            torch.testing.assert_close(unmerged[name], tensor)

    @patch(
        "sglang.multimodal_gen.runtime.loader.transformer_load_utils.build_nvfp4_config_from_safetensors_list",
        return_value=None,
    )
    def test_weight_override_uses_adjacent_quantization_config(self, _build_nvfp4):
        with tempfile.TemporaryDirectory() as directory:
            weights = f"{directory}/model.safetensors"
            save_file({"block.weight": torch.ones((2, 2))}, weights)
            with open(f"{directory}/config.json", "w", encoding="utf-8") as stream:
                json.dump(
                    {
                        "quantization_config": {
                            "quant_method": "fp8",
                            "activation_scheme": "dynamic",
                        }
                    },
                    stream,
                )
            server_args = self._make_server_args(transformer_weights_path=weights)

            quant_config = _resolve_quant_config(
                hf_config={
                    "quantization_config": {
                        "quant_method": "fp8",
                        "activation_scheme": "static",
                    }
                },
                server_args=server_args,
                safetensors_list=[weights],
                component_model_path="/base",
            )

        self.assertIsInstance(quant_config, Fp8Config)
        self.assertEqual(quant_config.activation_scheme, "dynamic")
        self.assertTrue(quant_config.is_checkpoint_fp8_serialized)

    @patch(
        "sglang.multimodal_gen.runtime.loader.transformer_load_utils.build_nvfp4_config_from_safetensors_list",
        return_value=None,
    )
    def test_unquantized_weight_override_does_not_inherit_base_config(
        self, _build_nvfp4
    ):
        with tempfile.TemporaryDirectory() as directory:
            weights = f"{directory}/model.safetensors"
            save_file({"block.weight": torch.ones((2, 2))}, weights)
            server_args = self._make_server_args(transformer_weights_path=weights)

            quant_config = _resolve_quant_config(
                hf_config={"quantization_config": {"quant_method": "fp8"}},
                server_args=server_args,
                safetensors_list=[weights],
                component_model_path="/base",
            )

        self.assertIsNone(quant_config)

    def test_weight_override_defers_header_without_quant_method_to_layout(self):
        with tempfile.TemporaryDirectory() as directory:
            weights = f"{directory}/model.safetensors"
            save_file(
                {"block.weight": torch.ones((2, 2))},
                weights,
                metadata={"quantization_config": json.dumps({"quant_algo": "NVFP4"})},
            )

            quant_config, declared = _resolve_weight_override_quantization(
                [weights], {}, {}
            )

        self.assertIsNone(quant_config)
        self.assertTrue(declared)

    @patch(
        "sglang.multimodal_gen.runtime.loader.transformer_load_utils.build_nvfp4_config_from_safetensors_list",
        return_value=None,
    )
    def test_declared_weight_override_rejects_online_quantization(self, _build_nvfp4):
        with tempfile.TemporaryDirectory() as directory:
            weights = f"{directory}/model.safetensors"
            save_file(
                {"block.weight": torch.ones((2, 2))},
                weights,
                metadata={
                    "quantization_config": json.dumps(
                        {"quant_method": "fp8", "activation_scheme": "dynamic"}
                    )
                },
            )
            server_args = self._make_server_args(
                transformer_weights_path=weights,
                quantization="fp8",
            )

            with self.assertRaisesRegex(ValueError, "online --quantization"):
                _resolve_quant_config(
                    hf_config={},
                    server_args=server_args,
                    safetensors_list=[weights],
                    component_model_path="/base",
                )

    @patch(
        "sglang.multimodal_gen.runtime.loader.transformer_load_utils.build_nvfp4_config_from_safetensors_list",
        return_value=None,
    )
    def test_undeclared_quantized_weight_override_fails_closed(self, _build_nvfp4):
        with tempfile.TemporaryDirectory() as directory:
            weights = f"{directory}/model.safetensors"
            save_file(
                {
                    "block.weight": torch.ones((2, 2)),
                    "block.weight_scale": torch.ones(2),
                },
                weights,
            )
            server_args = self._make_server_args(transformer_weights_path=weights)

            with self.assertRaisesRegex(ValueError, "no supported native"):
                _resolve_quant_config(
                    hf_config={},
                    server_args=server_args,
                    safetensors_list=[weights],
                    component_model_path="/base",
                )

    def test_autoround_config_is_inferred_and_remapped_to_native_prefixes(self):
        layer_config = {
            "bits": 4,
            "group_size": 128,
            "sym": True,
            "data_type": "int",
            "act_bits": 16,
        }
        metadata = {
            "quant_method": "auto-round",
            "packing_format": "auto_round:auto_gptq",
            **layer_config,
            "block_name_to_quantize": "transformer_blocks",
            "extra_config": {
                "context_embedder": {**layer_config, "bits": 16},
                **{
                    f"transformer_blocks.0.attn.to_{shard}": layer_config
                    for shard in ("q", "k", "v")
                },
            },
        }

        config = get_quant_config(
            {"quantization_config": metadata}, "/unused/component/path"
        )
        self.assertIsInstance(config, AutoRoundConfig)
        config.remap_checkpoint_prefixes(MiniMaxH3DiTModel.param_names_mapping)
        self.assertEqual(
            config.srt_config.get_layer_config(object(), "condition_proj")[0], 16
        )
        self.assertEqual(
            config.srt_config.get_layer_config(object(), "blocks.0.attn.qkv_proj")[0],
            4,
        )

    def test_mps_layerwise_load_uses_residency_api(self):
        server_args = SimpleNamespace(
            should_configure_layerwise_offload_for_lazy_component=lambda name: (
                name == "transformer"
            )
        )

        with patch.object(
            transformer_loader.current_platform, "is_mps", return_value=True
        ):
            self.assertEqual(
                TransformerLoader().customized_load_kwargs_for_component(
                    server_args, "transformer"
                ),
                {"cpu_offload_flag": True},
            )
            self.assertEqual(
                TransformerLoader().customized_load_kwargs_for_component(
                    server_args, "audio_dit"
                ),
                {},
            )

    def _make_server_args(self, **overrides):
        defaults = dict(
            transformer_weights_path=None,
            pipeline_config=SimpleNamespace(
                dit_precision="bf16",
                dit_config=SimpleNamespace(
                    arch_config=SimpleNamespace(
                        param_names_mapping={},
                        reverse_param_names_mapping={},
                        quant_ignore_remap={},
                    )
                ),
            ),
            nunchaku_config=None,
            quantization=None,
            quantization_ignored_layers=None,
            quantization_overrides=None,
            revision="test-revision",
            tp_size=1,
            dit_cpu_offload=False,
            direct_gpu_weight_loading=False,
            text_encoder_cpu_offload=False,
        )
        defaults.update(overrides)
        return SimpleNamespace(**defaults)

    def test_modelopt_fp4_uses_fa_by_default_on_blackwell(self):
        quant_spec = TransformerQuantLoadSpec([], _FakeQuantConfig(), None, None)
        server_args = SimpleNamespace(attention_backend=None)

        with (
            patch.object(
                transformer_loader.current_platform, "is_blackwell", return_value=True
            ),
            patch.object(
                transformer_loader,
                "get_global_forced_attn_backend",
                return_value=None,
            ),
            patch.object(
                transformer_loader,
                "get_component_forced_attn_backend",
                return_value=None,
            ),
        ):
            backend = _default_quantized_attention_backend(quant_spec, server_args)

        self.assertEqual(backend, AttentionBackendEnum.FA)

    def test_modelopt_fp4_preserves_explicit_attention_backend(self):
        quant_spec = TransformerQuantLoadSpec([], _FakeQuantConfig(), None, None)
        server_args = SimpleNamespace(attention_backend="dynamic_cudnn_sdpa")

        with patch.object(
            transformer_loader.current_platform, "is_blackwell", return_value=True
        ):
            backend = _default_quantized_attention_backend(quant_spec, server_args)

        self.assertIsNone(backend)

    def test_resolve_transformer_checkpoint_files_uses_single_override_file(self):
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as f:
            server_args = self._make_server_args(transformer_weights_path=f.name)
            with (
                patch(
                    "sglang.multimodal_gen.runtime.loader.weights.source.HfApi.model_info"
                ) as model_info,
                patch(
                    "sglang.multimodal_gen.runtime.loader.weights.source.hf_hub_download"
                ) as download,
            ):
                resolved = resolve_transformer_checkpoint_files(
                    server_args, "/unused/component/path"
                )

        self.assertEqual(resolved.safetensors, (f.name,))
        self.assertIsNone(resolved.config_path)
        model_info.assert_not_called()
        download.assert_not_called()

    def test_resolve_transformer_checkpoint_files_uses_one_hf_revision(self):
        filename = "weights/model.safetensors"
        references = (
            (
                f"https://huggingface.co/owner/repo/resolve/main/{filename}",
                "main",
            ),
            (f"owner/repo/{filename}", "test-revision"),
        )

        for reference, revision in references:
            with self.subTest(reference=reference):
                server_args = self._make_server_args(
                    transformer_weights_path=reference,
                    revision=revision,
                )
                model_info = SimpleNamespace(
                    sha="immutable-sha",
                    siblings=[
                        SimpleNamespace(rfilename=filename),
                        SimpleNamespace(rfilename="weights/config.json"),
                    ],
                )

                def download(*, filename, **_kwargs):
                    return f"/cache/{filename.rsplit('/', 1)[-1]}"

                with (
                    patch(
                        "sglang.multimodal_gen.runtime.loader.weights.source.HfApi.model_info",
                        return_value=model_info,
                    ) as model_info_call,
                    patch(
                        "sglang.multimodal_gen.runtime.loader.weights.source.hf_hub_download",
                        side_effect=download,
                    ) as download,
                ):
                    resolved = resolve_transformer_checkpoint_files(
                        server_args, "/unused/component/path"
                    )
                self.assertEqual(resolved.safetensors, ("/cache/model.safetensors",))
                self.assertEqual(resolved.config_path, "/cache/config.json")
                model_info_call.assert_called_once_with("owner/repo", revision=revision)
                self.assertEqual(
                    {call.kwargs["filename"] for call in download.call_args_list},
                    {filename, "weights/config.json"},
                )
                self.assertTrue(
                    all(
                        call.kwargs["revision"] == "immutable-sha"
                        for call in download.call_args_list
                    )
                )

    def test_minimax_h3_hybrid_checkpoint_accepts_selected_partition(self):
        checkpoint = "/cache/minimax_h3_hybrid_fl2va_ref2va_b25-49.safetensors"

        validate_minimax_h3_checkpoint_variant([checkpoint], "fl2va")
        validate_minimax_h3_checkpoint_variant([checkpoint], "ref2va")

    def test_minimax_h3_single_partition_checkpoint_rejects_mismatch(self):
        with self.assertRaisesRegex(ValueError, "does not match"):
            validate_minimax_h3_checkpoint_variant(
                ["/cache/minimax_h3_fl2va.safetensors"], "ref2va"
            )

    @patch(
        "sglang.multimodal_gen.runtime.layers.quantization.configs.convrot_int8_config."
        "_comfy_kitchen_available",
        return_value=True,
    )
    @patch(
        "sglang.multimodal_gen.runtime.layers.quantization.convrot.kitchen."
        "_load_comfy_kitchen"
    )
    def test_inspect_minimax_h3_safetensors_detects_curve_and_comfy_format(
        self, _load, _available
    ):
        marker = json.dumps(
            {
                "format": "int8_tensorwise",
                "convrot": True,
                "convrot_groupsize": 256,
            }
        ).encode()
        mapping = get_param_names_mapping(MiniMaxH3DiTArchConfig().param_names_mapping)
        for prefix in ("", "model.diffusion_model."):
            with (
                self.subTest(prefix=prefix),
                tempfile.NamedTemporaryFile(suffix=".safetensors") as f,
            ):
                weights = {
                    prefix + "adaln_t_table": torch.zeros((1025, 8)),
                    prefix + "blocks.0.mlp.fc1.weight": torch.ones(
                        (2, 256), dtype=torch.int8
                    ),
                    prefix + "blocks.0.mlp.fc1.weight_scale": torch.ones((2, 1)),
                    prefix + "blocks.0.mlp.fc1.comfy_quant": torch.tensor(
                        list(marker), dtype=torch.uint8
                    ),
                }
                save_file(weights, f.name)
                curve_shape, comfy_quant = inspect_minimax_h3_safetensors([f.name])
                config = resolve_minimax_h3_checkpoint_quantization(comfy_quant)
                layer = ReplicatedLinear(
                    256,
                    2,
                    bias=False,
                    params_dtype=torch.bfloat16,
                    quant_config=config,
                    prefix="blocks.0.mlp.fc1",
                )
                target_names = {
                    "blocks.0.mlp.fc1." + name for name in layer.state_dict()
                } | {"adaln_t_table"}
                native_mapping = get_param_names_mapping(
                    MiniMaxH3DiTArchConfig().param_names_mapping,
                    valid_target_names=target_names,
                )
                mapped, _ = hf_to_custom_state_dict(
                    weights, native_mapping, valid_target_names=target_names
                )

                self.assertEqual(curve_shape, (1025, 8))
                self.assertIn("adaln_t_table", mapped)
                self.assertEqual(set(config.layer_markers), {"blocks.0.mlp.fc1"})
                self.assertEqual(mapped["blocks.0.mlp.fc1.weight"].dtype, torch.int8)
                self.assertIn("blocks.0.mlp.fc1.weight_scale", mapped)
                layer.load_state_dict(
                    {
                        name.removeprefix("blocks.0.mlp.fc1."): tensor
                        for name, tensor in mapped.items()
                        if name in target_names and name != "adaln_t_table"
                    },
                    strict=True,
                )
                fp8_mapped, _ = hf_to_custom_state_dict(weights, mapping)
                self.assertIn("blocks.0.mlp.fc1.weight_scale_inv", fp8_mapped)
                both_scales = target_names | {"blocks.0.mlp.fc1.weight_scale_inv"}
                final_mapping = get_param_names_mapping(
                    MiniMaxH3DiTArchConfig().param_names_mapping, both_scales
                )
                self.assertEqual(
                    final_mapping(prefix + "blocks.0.mlp.fc1.weight_scale")[0],
                    "blocks.0.mlp.fc1.weight_scale_inv",
                )

    def test_mapping_fallback_preserves_merge_and_explicit_drop(self):
        mapping = get_param_names_mapping(
            {
                r"^wrapper\.(.*)$": r"\1",
                r"^q\.(.*)$": (r"qkv.\1", 0, 3),
                r"^qkv\.weight_scale$": "qkv.weight_scale_inv",
                r"^ignored$": "",
            },
            {"qkv.weight_scale", "ignored"},
        )
        self.assertEqual(mapping("wrapper.q.weight_scale"), ("qkv.weight_scale", 0, 3))
        self.assertEqual(mapping("wrapper.ignored"), ("", None, None))

    def test_inspect_minimax_h3_fp8_detects_static_activation_scale(self):
        marker = torch.tensor(list(b'{"format":"float8_e4m3fn"}'), dtype=torch.uint8)
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as f:
            save_file(
                {
                    "blocks.0.mlp.fc1.weight": torch.ones(
                        (2, 2), dtype=torch.float8_e4m3fn
                    ),
                    "blocks.0.mlp.fc1.weight_scale": torch.tensor(0.5),
                    "blocks.0.mlp.fc1.input_scale": torch.tensor(0.25),
                    "blocks.0.mlp.fc1.comfy_quant": marker,
                },
                f.name,
            )

            _, layer_markers = inspect_minimax_h3_safetensors([f.name])

        self.assertEqual(
            layer_markers["blocks.0.mlp.fc1"],
            {"format": "float8_e4m3fn", "_activation_scheme": "static"},
        )

    def test_inspect_minimax_h3_fp8_without_input_scale_uses_dynamic_activation(self):
        marker = torch.tensor(list(b'{"format":"float8_e4m3fn"}'), dtype=torch.uint8)
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as f:
            save_file(
                {
                    "blocks.0.mlp.fc1.weight": torch.ones(
                        (2, 2), dtype=torch.float8_e4m3fn
                    ),
                    "blocks.0.mlp.fc1.weight_scale": torch.tensor(0.5),
                    "blocks.0.mlp.fc1.comfy_quant": marker,
                },
                f.name,
            )

            _, layer_markers = inspect_minimax_h3_safetensors([f.name])

        self.assertEqual(
            layer_markers["blocks.0.mlp.fc1"],
            {"format": "float8_e4m3fn", "_activation_scheme": "dynamic"},
        )

    def test_minimax_h3_comfy_int8_resolves_serialized_kitchen(self):
        config = resolve_minimax_h3_checkpoint_quantization(
            {
                "blocks.0.mlp.fc1": {
                    "format": "int8_tensorwise",
                    "convrot": True,
                    "convrot_groupsize": 256,
                }
            }
        )

        self.assertIsInstance(config, ConvRotInt8Config)
        self.assertTrue(config.is_checkpoint_int8_serialized)
        self.assertTrue(config.checkpoint_uses_native_qkv_layout)
        self.assertFalse(ConvRotInt8Config().checkpoint_uses_native_qkv_layout)
        self.assertFalse(_needs_device_weight_postprocess(config))
        self.assertTrue(config.supports_input_partition("blocks.0.mlp.fc1", 6400))
        self.assertFalse(config.supports_input_partition("blocks.0.mlp.fc1", 3200))

    @patch(_CONVROT_JIT_AVAILABLE, return_value=False)
    def test_online_convrot_int8_loads_on_the_host_under_offload(self, _jit):
        """Online convrot_int8 quantizes each layer through its own CUDA round
        trip, so the loader must not require the whole BF16 DiT on the GPU
        (an offloaded 62 GB H3 DiT has to stay on the host during load)."""
        config = ConvRotInt8Config()

        self.assertFalse(config.is_checkpoint_int8_serialized)
        self.assertFalse(_needs_device_weight_postprocess(config))
        spec = TransformerQuantLoadSpec([], config, None, None)
        self.assertTrue(spec.is_convrot_int8)
        self.assertFalse(spec.is_serialized_convrot_int8)

    def test_minimax_h3_w4a8_metadata_resolves_serialized_kitchen(self):
        metadata = {
            "_quantization_metadata": json.dumps(
                {
                    "layers": {
                        "blocks.0.mlp.fc1": {
                            "format": "asym_w4a8_int8",
                            "convrot": True,
                            "group_size": 16,
                            "convrot_groupsize": 256,
                        }
                    }
                }
            )
        }
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as checkpoint:
            save_file(
                {
                    "blocks.0.mlp.fc1.weight": torch.ones((2, 128), dtype=torch.int8),
                    "blocks.0.mlp.fc1.weight_s_rel": torch.ones(
                        (2, 16), dtype=torch.float8_e4m3fn
                    ),
                    "blocks.0.mlp.fc1.weight_s_channel": torch.ones(2),
                    "blocks.0.mlp.fc1.weight_codebook": torch.ones(16),
                },
                checkpoint.name,
                metadata=metadata,
            )

            _, markers = inspect_minimax_h3_safetensors([checkpoint.name])

        config = resolve_minimax_h3_checkpoint_quantization(markers)
        self.assertIsInstance(config, KitchenW4A8Config)
        self.assertTrue(markers["blocks.0.mlp.fc1"]["_has_codebook"])
        self.assertTrue(config.supports_input_partition("blocks.0.mlp.fc1", 256))
        self.assertFalse(config.supports_input_partition("blocks.0.mlp.fc1", 128))

    def test_metadata_layer_names_relative_to_the_diffusion_model(self):
        """Community INT8 converters name _quantization_metadata layers without the
        tensors' model.diffusion_model. prefix; ComfyUI strips it before matching."""
        from sglang.multimodal_gen.runtime.loader.quantization import (
            inspect_comfy_quant_markers,
        )

        layer = "blocks.0.attn.qkv_proj"
        metadata = {
            "_quantization_metadata": json.dumps(
                {"layers": {layer: {"format": "int8_tensorwise"}}}
            )
        }
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as checkpoint:
            save_file(
                {
                    f"model.diffusion_model.{layer}.weight": torch.ones(
                        (2, 4), dtype=torch.int8
                    ),
                    f"model.diffusion_model.{layer}.weight_scale": torch.ones(2, 1),
                },
                checkpoint.name,
                metadata=metadata,
            )
            markers = inspect_comfy_quant_markers([checkpoint.name])

        self.assertEqual(
            markers[f"model.diffusion_model.{layer}"]["format"], "int8_tensorwise"
        )

    @patch(
        "sglang.multimodal_gen.runtime.layers.quantization.comfy.kitchen_w4a8."
        "w4a8_int8_linear",
        new=object(),
    )
    def test_serialized_w4a8_constructs_packed_weights_and_scales(self):
        config = KitchenW4A8Config(
            {
                "proj": {
                    "format": "asym_w4a8_int8",
                    "convrot": True,
                    "group_size": 16,
                    "convrot_groupsize": 256,
                    "_has_codebook": True,
                    "_has_correction": False,
                }
            }
        )
        layer = ReplicatedLinear(
            256,
            3,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=config,
            prefix="proj",
        )

        self.assertEqual(layer.weight.shape, (3, 128))
        self.assertEqual(layer.weight.dtype, torch.int8)
        self.assertEqual(layer.weight_s_rel.shape, (3, 16))
        self.assertEqual(layer.weight_s_rel.dtype, torch.float8_e4m3fn)
        self.assertEqual(layer.weight_s_channel.shape, (3,))
        self.assertEqual(layer.weight_codebook.shape, (16,))
        self.assertIsNone(layer.weight_correction)

    def test_minimax_h3_w4a4_marker_resolves_packed_kitchen(self):
        marker = json.dumps(
            {
                "format": "convrot_w4a4",
                "convrot_groupsize": 256,
                "linear_dtype": "int8",
            }
        ).encode()
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as checkpoint:
            save_file(
                {
                    "blocks.0.mlp.fc1.weight": torch.ones((2, 128), dtype=torch.int8),
                    "blocks.0.mlp.fc1.weight_scale": torch.ones(2),
                    "blocks.0.mlp.fc1.comfy_quant": torch.tensor(
                        list(marker), dtype=torch.uint8
                    ),
                },
                checkpoint.name,
            )

            _, markers = inspect_minimax_h3_safetensors([checkpoint.name])

        config = resolve_minimax_h3_checkpoint_quantization(markers)
        self.assertIsInstance(config, KitchenW4A4Config)
        self.assertTrue(config.supports_input_partition("blocks.0.mlp.fc1", 256))
        self.assertFalse(config.supports_input_partition("blocks.0.mlp.fc1", 128))
        self.assertFalse(_needs_device_weight_postprocess(config))

    @patch(
        "sglang.multimodal_gen.runtime.layers.quantization.comfy.kitchen_w4a4."
        "convrot_w4a4_linear",
        new=object(),
    )
    def test_serialized_w4a4_constructs_packed_weight_and_row_scale(self):
        config = KitchenW4A4Config(
            {
                "proj": {
                    "format": "convrot_w4a4",
                    "convrot_groupsize": 256,
                }
            }
        )
        layer = ReplicatedLinear(
            256,
            3,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=config,
            prefix="proj",
        )

        self.assertEqual(layer.weight.shape, (3, 128))
        self.assertEqual(layer.weight.dtype, torch.int8)
        self.assertEqual(layer.weight_scale.shape, (3,))
        self.assertEqual(layer.weight_scale.dtype, torch.float32)

    def test_mixed_w4a4_int8_dispatches_each_serialized_layer(self):
        markers = {
            "w4a4": {
                "format": "convrot_w4a4",
                "convrot_groupsize": 256,
                "linear_dtype": "int8",
            },
            "int8": {
                "format": "int8_tensorwise",
                "convrot": True,
                "convrot_groupsize": 256,
            },
        }
        with (
            patch(
                "sglang.multimodal_gen.runtime.layers.quantization.comfy.kitchen_w4a4."
                "convrot_w4a4_linear",
                new=object(),
            ),
            patch(
                "sglang.multimodal_gen.runtime.layers.quantization.convrot.kitchen."
                "_load_comfy_kitchen"
            ),
            patch(_CONVROT_JIT_AVAILABLE, return_value=False),
        ):
            config = resolve_minimax_h3_checkpoint_quantization(markers)
            w4a4 = ReplicatedLinear(
                256,
                3,
                bias=False,
                params_dtype=torch.bfloat16,
                quant_config=config,
                prefix="w4a4",
            )
            int8 = ReplicatedLinear(
                256,
                3,
                bias=False,
                params_dtype=torch.bfloat16,
                quant_config=config,
                prefix="int8",
            )

        self.assertIsInstance(config, KitchenW4A4Config)
        self.assertEqual(w4a4.weight.shape, (3, 128))
        self.assertEqual(int8.weight.shape, (3, 256))
        self.assertEqual(set(config.selected), {"w4a4", "int8"})

    @patch(_CONVROT_JIT_AVAILABLE, return_value=False)
    @patch(
        "sglang.multimodal_gen.runtime.layers.quantization.convrot.kitchen."
        "_load_comfy_kitchen"
    )
    def test_serialized_kitchen_constructs_int8_weight_and_row_scale(self, _load, _jit):
        config = ConvRotInt8Config(
            layer_markers={
                "proj": {
                    "format": "int8_tensorwise",
                    "convrot": True,
                    "convrot_groupsize": 256,
                }
            }
        )

        layer = ReplicatedLinear(
            256,
            3,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=config,
            prefix="proj",
        )

        self.assertEqual(layer.weight.dtype, torch.int8)
        self.assertEqual(layer.weight.shape, (3, 256))
        self.assertEqual(layer.weight_scale.dtype, torch.float32)
        self.assertEqual(layer.weight_scale.shape, (3, 1))

    def test_serialized_kitchen_rejects_non_convrot_marker(self):
        with self.assertRaisesRegex(ValueError, "convrot=true"):
            resolve_minimax_h3_checkpoint_quantization(
                {
                    "blocks.0.mlp.fc1": {
                        "format": "int8_tensorwise",
                        "convrot": False,
                        "convrot_groupsize": 256,
                    }
                }
            )

    def test_minimax_h3_comfy_fp8_resolves_per_layer_dispatch(self):
        config = resolve_minimax_h3_checkpoint_quantization(
            {
                "blocks.0.attn.qkv_proj": {
                    "format": "float8_e4m3fn",
                    "_activation_scheme": "dynamic",
                },
                "blocks.0.mlp.fc2": {
                    "format": "float8_e4m3fn",
                    "full_precision_matrix_mult": True,
                },
            }
        )

        self.assertIsInstance(config, ComfyFp8Config)
        self.assertTrue(config.checkpoint_uses_native_qkv_layout)
        layer = LinearBase(input_size=1, output_size=1)
        self.assertIsInstance(
            config.get_quant_method(layer, "blocks.0.mlp.fc2"),
            ComfyFullPrecisionFp8LinearMethod,
        )
        fp8_method = config.get_quant_method(layer, "blocks.0.attn.qkv_proj")
        self.assertIsInstance(fp8_method, Fp8LinearMethod)
        self.assertEqual(fp8_method.quant_config.activation_scheme, "dynamic")
        self.assertIsInstance(
            config.get_quant_method(layer, "unmarked"),
            UnquantizedLinearMethod,
        )

    def test_minimax_h3_global_mxfp8_metadata_selects_srt_per_layer(self):
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as checkpoint:
            save_file(
                {
                    "blocks.0.attn.out_proj.weight": torch.ones(
                        (32, 64), dtype=torch.float8_e4m3fn
                    ),
                    "blocks.0.attn.out_proj.weight_scale": torch.ones(
                        (32, 2), dtype=torch.uint8
                    ),
                    "token_refiner.blocks.0.attn.out_proj.weight": torch.ones(
                        (32, 64), dtype=torch.bfloat16
                    ),
                },
                checkpoint.name,
                metadata={"quant_format": "mxfp8"},
            )
            _, layer_markers = inspect_minimax_h3_safetensors([checkpoint.name])
            config = resolve_minimax_h3_checkpoint_quantization(layer_markers)

        self.assertIsInstance(config, MXFP8Config)
        self.assertIsInstance(config, SRTFp8Config)
        layer = LinearBase(input_size=64, output_size=32)
        self.assertIsInstance(
            config.get_quant_method(layer, "blocks.0.attn.out_proj"),
            SRTFp8LinearMethod,
        )
        self.assertIsInstance(
            config.get_quant_method(layer, "token_refiner.blocks.0.attn.out_proj"),
            UnquantizedLinearMethod,
        )

    def test_mxfp8_npu_selects_srt_linear_method(self):
        with (
            patch(
                "sglang.multimodal_gen.runtime.layers.quantization.mxfp8.current_platform.is_mps",
                return_value=False,
            ),
            patch(
                "sglang.multimodal_gen.runtime.layers.quantization.mxfp8.current_platform.is_npu",
                return_value=True,
            ),
        ):
            config = MXFP8Config()
            method = config.get_quant_method(
                LinearBase(input_size=64, output_size=32),
                "blocks.0.attn.out_proj",
            )

        self.assertIsInstance(method, NPUMXFP8LinearMethod)

    def test_comfy_mxfp8_scales_are_not_interleaved_twice(self):
        config = MXFP8Config(
            is_checkpoint_fp8_serialized=True,
            layer_markers={"blocks.0.attn.out_proj": {"format": "mxfp8"}},
        )
        method = config.get_quant_method(
            LinearBase(input_size=64, output_size=32), "blocks.0.attn.out_proj"
        )
        self.assertIsInstance(method, ComfyMXFP8LinearMethod)
        self.assertIsInstance(method, SRTFp8LinearMethod)
        # Renaming the SRT hook would silently restore the double interleave.
        self.assertTrue(
            hasattr(SRTFp8LinearMethod, "_process_mxfp8_linear_weight_scale")
        )

        checkpoint_scale = torch.arange(64, dtype=torch.uint8).reshape(32, 2)
        layer = torch.nn.Module()
        layer.weight_scale_inv = torch.nn.Parameter(
            checkpoint_scale.clone(), requires_grad=False
        )
        method.mxfp8_dense_backend = SimpleNamespace(
            is_flashinfer_cutlass=lambda: True,
            is_flashinfer_cutedsl=lambda: False,
        )

        method._process_mxfp8_linear_weight_scale(layer)

        self.assertEqual(layer.weight_scale_inv_swizzled.shape, torch.Size([64]))
        torch.testing.assert_close(
            layer.weight_scale_inv_swizzled.data, checkpoint_scale.flatten()
        )

        # scales converted from block-FP8 are row-major, so SRT still interleaves them
        converted = torch.zeros(32, 2, dtype=torch.uint8)
        with patch.object(
            SRTFp8LinearMethod, "_process_mxfp8_linear_weight_scale"
        ) as srt_hook:
            method._process_mxfp8_linear_weight_scale(layer, scale_u8=converted)
        srt_hook.assert_called_once_with(layer, scale_u8=converted)

    def test_config_driven_mxfp8_keeps_srt_scale_processing(self):
        config = MXFP8Config(is_checkpoint_fp8_serialized=True)
        method = config.get_quant_method(
            LinearBase(input_size=64, output_size=32), "blocks.0.attn.out_proj"
        )
        self.assertIsNone(config.layer_markers)
        self.assertIsInstance(method, ComfyMXFP8LinearMethod)

        layer = torch.nn.Module()
        layer.weight_scale_inv = torch.nn.Parameter(
            torch.arange(64, dtype=torch.uint8).reshape(32, 2), requires_grad=False
        )
        method.mxfp8_dense_backend = SimpleNamespace(
            is_flashinfer_cutlass=lambda: True,
            is_flashinfer_cutedsl=lambda: False,
        )
        with patch.object(
            SRTFp8LinearMethod, "_process_mxfp8_linear_weight_scale"
        ) as srt_hook:
            method._process_mxfp8_linear_weight_scale(layer)
        srt_hook.assert_called_once_with(layer, scale_u8=None)

    def test_comfy_full_precision_fp8_dequantizes_before_linear(self):
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(
            torch.tensor([[2.0, -4.0]], dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )
        layer.weight_scale = torch.nn.Parameter(
            torch.tensor([0.5]), requires_grad=False
        )

        output = ComfyFullPrecisionFp8LinearMethod().apply(
            layer, torch.tensor([[3.0, 1.0]])
        )

        torch.testing.assert_close(output, torch.tensor([[1.0]]))

    def test_checkpoint_quantization_metadata_drives_load_spec(self):
        config = ComfyFp8Config({})
        server_args = self._make_server_args()

        spec = resolve_transformer_quant_load_spec(
            hf_config={},
            server_args=server_args,
            safetensors_list=["model.safetensors"],
            component_model_path="/unused/component/path",
            model_cls=_FakeFluxTransformer,
            cls_name=_FakeFluxTransformer.__name__,
            checkpoint_quant_config=config,
        )

        self.assertIs(spec.quant_config, config)
        self.assertTrue(spec.is_comfy_fp8)
        self.assertTrue(spec.needs_device_weight_postprocess)

    def test_checkpoint_quantization_rejects_explicit_quantization(self):
        server_args = self._make_server_args(quantization="fp8")

        with self.assertRaisesRegex(ValueError, "per-layer metadata"):
            resolve_transformer_quant_load_spec(
                hf_config={},
                server_args=server_args,
                safetensors_list=["model.safetensors"],
                component_model_path="/unused/component/path",
                model_cls=_FakeFluxTransformer,
                cls_name=_FakeFluxTransformer.__name__,
                checkpoint_quant_config=ComfyFp8Config({}),
            )

    def test_resolve_transformer_override_prefers_single_mixed_export(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mixed = f"{tmpdir}/flux2-dev-nvfp4-mixed.safetensors"
            full = f"{tmpdir}/flux2-dev-nvfp4.safetensors"
            open(mixed, "a").close()
            open(full, "a").close()

            server_args = self._make_server_args(transformer_weights_path=tmpdir)
            resolved = resolve_transformer_checkpoint_files(
                server_args, "/unused/component/path"
            )

        self.assertEqual(resolved.safetensors, (mixed,))

    def test_filter_transformer_precision_variants_prefers_canonical_file(self):
        files = [
            "/tmp/transformer/diffusion_pytorch_model.fp16.safetensors",
            "/tmp/transformer/diffusion_pytorch_model.safetensors",
            "/tmp/transformer/other.safetensors",
        ]

        resolved = filter_duplicate_precision_variant_safetensors(files)

        self.assertEqual(
            resolved,
            [
                "/tmp/transformer/diffusion_pytorch_model.safetensors",
                "/tmp/transformer/other.safetensors",
            ],
        )

    def test_filter_transformer_precision_variants_keeps_precision_only_family(self):
        files = [
            "/tmp/transformer/diffusion_pytorch_model.bf16.safetensors",
            "/tmp/transformer/diffusion_pytorch_model.fp16.safetensors",
        ]

        resolved = filter_duplicate_precision_variant_safetensors(files)

        self.assertEqual(resolved, files)

    def test_weight_load_plan_defers_cpu_offload_for_device_postprocess(self):
        device = torch.device("cuda:0")

        plan = WeightLoadPlan.for_component(
            checkpoint_load_device=device,
            needs_device_weight_postprocess=True,
            component_starts_on_cpu=True,
        )

        self.assertEqual(plan.checkpoint_load_device, device)
        self.assertEqual(plan.weight_postprocess_device, device)
        self.assertTrue(plan.defer_cpu_placement)
        self.assertFalse(plan.load_full_state_dict_on_device)

    def test_weight_load_plan_can_keep_full_state_dict_on_device(self):
        plan = WeightLoadPlan.for_component(
            checkpoint_load_device=torch.device("cuda:0"),
            needs_device_weight_postprocess=False,
            component_starts_on_cpu=False,
            load_full_state_dict_on_device=True,
        )

        self.assertTrue(plan.load_full_state_dict_on_device)

    def test_unquantized_cpu_offload_loads_checkpoint_on_cpu(self):
        device = _resolve_checkpoint_load_device(
            torch.device("cuda:0"),
            component_starts_on_cpu=True,
            runtime_quant_config=None,
        )

        self.assertEqual(device, torch.device("cpu"))

    def test_quantized_cpu_offload_keeps_checkpoint_on_runtime_device(self):
        runtime_device = torch.device("cuda:0")
        device = _resolve_checkpoint_load_device(
            runtime_device,
            component_starts_on_cpu=True,
            runtime_quant_config=object(),
        )

        self.assertEqual(device, runtime_device)

    def test_gguf_cpu_offload_loads_packed_checkpoint_on_cpu(self):
        device = _resolve_checkpoint_load_device(
            torch.device("cuda:0"),
            component_starts_on_cpu=True,
            runtime_quant_config=object(),
            quantized_cpu_load_supported=True,
        )

        self.assertEqual(device, torch.device("cpu"))

    def test_resident_transformer_loads_checkpoint_on_runtime_device(self):
        runtime_device = torch.device("cuda:0")
        device = _resolve_checkpoint_load_device(
            runtime_device,
            component_starts_on_cpu=False,
            runtime_quant_config=None,
        )

        self.assertEqual(device, runtime_device)

    def test_mixed_model_with_expected_dtype_does_not_warn(self):
        model = torch.nn.Module()
        model.fp32 = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))
        model.bf16 = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))

        with patch.object(transformer_loader.logger, "warning") as warning:
            _warn_if_expected_param_dtype_missing(model, torch.bfloat16)

        warning.assert_not_called()

    def test_model_without_expected_dtype_warns(self):
        model = torch.nn.Linear(1, 1, dtype=torch.float32)

        with patch.object(transformer_loader.logger, "warning") as warning:
            _warn_if_expected_param_dtype_missing(model, torch.bfloat16)

        warning.assert_called_once()

    def test_modelopt_fp8_always_needs_device_weight_postprocess(self):
        # Serialized checkpoints still transpose weights and may requantize
        # packed shards through scaled_fp8_quant() on the runtime device.
        self.assertTrue(
            _needs_device_weight_postprocess(
                ModelOptFp8Config(is_checkpoint_fp8_serialized=True)
            )
        )
        self.assertTrue(
            _needs_device_weight_postprocess(
                ModelOptFp8Config(is_checkpoint_fp8_serialized=False)
            )
        )

    def test_online_fp8_needs_device_weight_postprocess(self):
        self.assertTrue(_needs_device_weight_postprocess(Fp8Config()))
        self.assertFalse(
            _needs_device_weight_postprocess(
                Fp8Config(is_checkpoint_fp8_serialized=True)
            )
        )
        self.assertTrue(_needs_device_weight_postprocess(_make_quant_config("mxfp8")))
        self.assertTrue(
            _needs_device_weight_postprocess(
                _make_quant_config("mxfp8", is_checkpoint_fp8_serialized=True)
            )
        )
        self.assertTrue(
            _needs_device_weight_postprocess(_make_quant_config("mxfp4_npu"))
        )
        self.assertFalse(
            _needs_device_weight_postprocess(
                _make_quant_config("mxfp4_npu", is_checkpoint_mxfp4_npu_serialized=True)
            )
        )

    def test_comfy_fp8_needs_device_weight_postprocess(self):
        self.assertTrue(
            _needs_device_weight_postprocess(_make_quant_config("comfy_fp8"))
        )

    def test_online_fp8_receives_cli_ignored_layer_patterns(self):
        ignored_layers = ["blocks.0.attn.out_proj", "condition_proj"]
        server_args = self._make_server_args(
            quantization="fp8",
            quantization_ignored_layers=ignored_layers,
        )

        quant_config = _resolve_quant_config(
            hf_config={},
            server_args=server_args,
            safetensors_list=[],
            component_model_path="/unused/component/path",
        )

        self.assertIsInstance(quant_config, Fp8Config)
        self.assertEqual(quant_config.ignored_layers, ignored_layers)

    def _resolve_online_quant_config(self, method, ignored_layers):
        return _resolve_quant_config(
            hf_config={},
            server_args=self._make_server_args(
                quantization=method,
                quantization_ignored_layers=ignored_layers,
            ),
            safetensors_list=[],
            component_model_path="/unused/component/path",
        )

    def test_online_quant_configs_accepting_ignored_layers_receive_them(self):
        # The online methods that honour `ignored_layers` in their
        # `get_quant_method` must be handed the CLI patterns.
        ignored_layers = ["blocks.0.attn.out_proj", "condition_proj"]
        for method in ("fp8", "mxfp4", "mxfp6", "a6w4", "convrot_int8"):
            with self.subTest(method=method):
                quant_config = self._resolve_online_quant_config(method, ignored_layers)
                self.assertEqual(quant_config.ignored_layers, ignored_layers)

    def test_online_quant_config_without_ignored_layers_param_does_not_raise(self):
        # Methods outside the online-quant set must be built without the
        # kwarg rather than raising TypeError when the CLI flag is set.
        quant_config = self._resolve_online_quant_config(
            "mxfp4_npu", ["blocks.0.attn.out_proj"]
        )
        self.assertIsNotNone(quant_config)
        self.assertFalse(hasattr(quant_config, "ignored_layers"))

    def test_unset_ignored_layers_leaves_config_default(self):
        # Omitting the kwarg when the flag is unset must match the previous
        # behaviour of passing ignored_layers=None explicitly.
        for ignored_layers in (None, []):
            with self.subTest(ignored_layers=ignored_layers):
                quant_config = self._resolve_online_quant_config("fp8", ignored_layers)
                self.assertEqual(quant_config.ignored_layers, [])

    @patch(
        "sglang.multimodal_gen.runtime.loader.transformer_load_utils.build_nvfp4_config_from_safetensors_list",
        return_value=None,
    )
    @patch(
        "sglang.multimodal_gen.runtime.loader.transformer_load_utils.get_quant_config_from_safetensors_metadata",
        return_value=None,
    )
    @patch(
        "sglang.multimodal_gen.runtime.loader.transformer_load_utils.get_metadata_from_safetensors_file"
    )
    def test_resolve_transformer_quant_load_spec_keeps_nunchaku_hook(
        self,
        mock_metadata,
        _mock_quant_metadata,
        _mock_nvfp4,
    ):
        mock_metadata.return_value = {
            "config": json.dumps({"_class_name": _FakeFluxTransformer.__name__})
        }
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as f:
            save_file({"block.weight": torch.ones((2, 2))}, f.name)
            nunchaku_config = NunchakuConfig(transformer_weights_path=f.name)
            server_args = self._make_server_args(
                transformer_weights_path=nunchaku_config.transformer_weights_path,
                nunchaku_config=nunchaku_config,
            )

            spec = resolve_transformer_quant_load_spec(
                hf_config={},
                server_args=server_args,
                safetensors_list=[nunchaku_config.transformer_weights_path],
                component_model_path="/unused/component/path",
                model_cls=_FakeFluxTransformer,
                cls_name=_FakeFluxTransformer.__name__,
            )

        self.assertIsNone(spec.quant_config)
        self.assertIs(spec.nunchaku_config, nunchaku_config)
        self.assertIsNone(spec.param_dtype)
        self.assertEqual(len(spec.post_load_hooks), 1)
        self.assertIs(nunchaku_config.model_cls, _FakeFluxTransformer)

    def test_resolve_transformer_quant_load_spec_accepts_svdquant_checkpoint(self):
        # Real Nunchaku checkpoints carry int8 SVDQuant weights and a
        # quantization_config without quant_method; Nunchaku loads them itself.
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as f:
            save_file(
                {
                    "block.qkv_proj.qweight": torch.zeros((4, 2), dtype=torch.int8),
                    "block.qkv_proj.wscales": torch.ones((1, 4)),
                },
                f.name,
                metadata={
                    "config": json.dumps(
                        {"_class_name": _FakeFluxTransformer.__name__}
                    ),
                    "quantization_config": json.dumps(
                        {"method": "svdquant", "weight": {"dtype": "int4"}}
                    ),
                },
            )
            nunchaku_config = NunchakuConfig(transformer_weights_path=f.name)
            server_args = self._make_server_args(
                transformer_weights_path=nunchaku_config.transformer_weights_path,
                nunchaku_config=nunchaku_config,
            )

            spec = resolve_transformer_quant_load_spec(
                hf_config={},
                server_args=server_args,
                safetensors_list=[nunchaku_config.transformer_weights_path],
                component_model_path="/unused/component/path",
                model_cls=_FakeFluxTransformer,
                cls_name=_FakeFluxTransformer.__name__,
            )

        self.assertIsNone(spec.quant_config)
        self.assertIs(spec.nunchaku_config, nunchaku_config)

    def test_flux2_mixed_nvfp4_fallback_disables_conflicting_offloads(self):
        server_args = self._make_server_args(
            transformer_weights_path="/tmp/flux2-dev-nvfp4-mixed.safetensors",
            tp_size=2,
            dit_cpu_offload=True,
            text_encoder_cpu_offload=True,
        )

        _Flux2Nvfp4FallbackAdapter._maybe_adjust_flux2_nvfp4_fallback_defaults(
            cls_name="Flux2Transformer2DModel",
            server_args=server_args,
            quant_config=_FakeQuantConfig(),
        )

        self.assertFalse(server_args.dit_cpu_offload)
        self.assertFalse(server_args.text_encoder_cpu_offload)

    def test_prepare_nvfp4_weight_bytes_swaps_nibbles(self):
        weight = torch.tensor([[0xAB, 0x10]], dtype=torch.uint8)

        prepared = _prepare_nvfp4_weight_bytes(weight, swap_weight_nibbles=True)

        self.assertEqual(prepared.tolist(), [[0xBA, 0x01]])

    def test_prepare_nvfp4_weight_bytes_can_skip_nibble_swap(self):
        weight = torch.tensor([[0xAB, 0x10]], dtype=torch.uint8)

        prepared = _prepare_nvfp4_weight_bytes(weight, swap_weight_nibbles=False)

        self.assertEqual(prepared.tolist(), [[0xAB, 0x10]])

    def test_modelopt_fp4_config_reads_swap_weight_nibbles_from_flat_config(self):
        config = ModelOptFp4Config.from_config(
            {
                "quant_algo": "NVFP4",
                "group_size": 16,
                "ignore": [],
                "swap_weight_nibbles": False,
            }
        )

        self.assertFalse(config.swap_weight_nibbles)

    def test_modelopt_fp4_config_reads_swap_weight_nibbles_from_nested_config(self):
        config = ModelOptFp4Config.from_config(
            {
                "quantization": {
                    "quant_algo": "NVFP4",
                    "exclude_modules": [],
                    "swap_weight_nibbles": False,
                },
                "config_groups": {"default": {"weights": {"group_size": 16}}},
            }
        )

        self.assertFalse(config.swap_weight_nibbles)

    def test_bitsandbytes_quant_config_resolves_from_hf_config(self):
        config = get_quant_config(
            {
                "quantization_config": {
                    "quant_method": "bitsandbytes",
                    "load_in_4bit": True,
                    "bnb_4bit_quant_type": "nf4",
                    "bnb_4bit_quant_storage": "uint8",
                }
            },
            "/unused/component/path",
        )

        self.assertEqual(config.get_name(), "bitsandbytes")
        self.assertIsInstance(config, SRTBitsAndBytesConfig)
        self.assertTrue(config.load_in_4bit)
        self.assertEqual(config.bnb_4bit_quant_type, "nf4")

    def test_fp8_quant_config_resolves_from_text_config(self):
        config = get_quant_config(
            {
                "text_config": {
                    "quantization_config": {
                        "quant_method": "fp8",
                        "activation_scheme": "dynamic",
                    }
                }
            },
            "/unused/component/path",
        )

        self.assertIsInstance(config, Fp8Config)
        self.assertIsInstance(config, SRTFp8Config)
        self.assertTrue(config.is_checkpoint_fp8_serialized)

    def test_bitsandbytes_quant_config_resolves_from_compression_config(self):
        config = get_quant_config(
            {
                "compression_config": {
                    "quant_method": "bitsandbytes",
                    "load_in_4bit": True,
                    "bnb_4bit_quant_storage": "uint8",
                }
            },
            "/unused/component/path",
        )

        self.assertEqual(config.get_name(), "bitsandbytes")
        self.assertTrue(config.load_in_4bit)

    def test_nvfp4_safetensors_inference_ignores_fp8_fallback_scales(self):
        metadata = {
            "_quantization_metadata": json.dumps(
                {
                    "format_version": "1.0",
                    "layers": {
                        "layers.0.attention.qkv": {"format": "nvfp4"},
                    },
                }
            )
        }
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as f:
            save_file(
                {
                    "fallback.weight": torch.empty(
                        (4, 4),
                        dtype=torch.float8_e4m3fn,
                    ),
                    "fallback.weight_scale": torch.tensor(1.0, dtype=torch.float32),
                    "layers.0.attention.qkv.weight": torch.zeros(
                        (32, 8),
                        dtype=torch.uint8,
                    ),
                    "layers.0.attention.qkv.weight_scale": torch.empty(
                        (32, 1),
                        dtype=torch.float8_e4m3fn,
                    ),
                    "layers.0.attention.qkv.weight_scale_2": torch.tensor(
                        1.0,
                        dtype=torch.float32,
                    ),
                },
                f.name,
                metadata=metadata,
            )

            config = build_nvfp4_config_from_safetensors_list([f.name])

        self.assertIsInstance(config, ModelOptFp4Config)
        self.assertEqual(config.group_size, 16)
        self.assertIn("fallback", config.exclude_modules)
        self.assertNotIn("layers.0.attention.qkv", config.exclude_modules)
        self.assertEqual(config.checkpoint_weight_scale_layout, "linear")
        self.assertFalse(config.swap_weight_nibbles)
        self.assertFalse(config.checkpoint_uses_comfy_quantization)

    def test_nvfp4_safetensors_inference_uses_comfy_checkpoint_layout(self):
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as f:
            save_file(
                {
                    "fallback.weight": torch.empty(
                        (4, 4),
                        dtype=torch.float8_e4m3fn,
                    ),
                    "fallback.weight_scale": torch.tensor(1.0, dtype=torch.float32),
                    "fallback.comfy_quant": torch.tensor(
                        list(b'{"format":"float8_e4m3fn"}'),
                        dtype=torch.uint8,
                    ),
                    "layers.0.attention.qkv.weight": torch.zeros(
                        (32, 8),
                        dtype=torch.uint8,
                    ),
                    "layers.0.attention.qkv.weight_scale": torch.empty(
                        (32, 1),
                        dtype=torch.float8_e4m3fn,
                    ),
                    "layers.0.attention.qkv.weight_scale_2": torch.tensor(
                        1.0,
                        dtype=torch.float32,
                    ),
                    "layers.0.attention.qkv.comfy_quant": torch.tensor(
                        list(b'{"format":"nvfp4"}'),
                        dtype=torch.uint8,
                    ),
                },
                f.name,
            )

            config = build_nvfp4_config_from_safetensors_list([f.name])

        self.assertIsInstance(config, ModelOptFp4Config)
        self.assertEqual(config.group_size, 16)
        self.assertIn("fallback", config.exclude_modules)
        self.assertNotIn("layers.0.attention.qkv", config.exclude_modules)
        self.assertEqual(config.checkpoint_weight_scale_layout, "swizzled")
        self.assertTrue(config.swap_weight_nibbles)
        self.assertTrue(config.checkpoint_uses_comfy_quantization)
        self.assertFalse(config.checkpoint_uses_native_qkv_layout)
        spec = TransformerQuantLoadSpec(
            safetensors_list=[f.name],
            quant_config=config,
            nunchaku_config=None,
            param_dtype=None,
        )
        self.assertTrue(spec.uses_comfy_layer_markers)

    @patch("sglang.multimodal_gen.runtime.layers.linear.get_group_rank", return_value=0)
    @patch("sglang.multimodal_gen.runtime.layers.linear.get_group_size", return_value=1)
    @patch(
        "sglang.multimodal_gen.runtime.layers.linear.get_tp_group", return_value=None
    )
    @patch(
        "sglang.multimodal_gen.runtime.layers.attention.layer.get_ring_parallel_world_size",
        return_value=1,
    )
    @patch(
        "sglang.multimodal_gen.runtime.layers.attention.selector.get_global_server_args",
        return_value=SimpleNamespace(attention_backend=None),
    )
    @patch(
        "sglang.multimodal_gen.runtime.models.dits.flux_2.get_tp_world_size",
        return_value=1,
    )
    @patch(
        "sglang.multimodal_gen.runtime.layers.quantization.modelopt.config.current_platform.get_device_capability",
        return_value=DeviceCapability(10, 0),
    )
    def test_flux2_packed_nvfp4_text_qkv_precision_follows_checkpoint(self, *_mocks):
        """A packed FLUX.2 NVFP4 checkpoint that quantizes txt_attn.qkv (Klein)
        must load it as NVFP4, and one that keeps it BF16 (dev) as BF16."""

        def nvfp4_linear(name, out_features, in_features):
            return {
                f"{name}.weight": torch.zeros(
                    (out_features, in_features // 2), dtype=torch.uint8
                ),
                f"{name}.weight_scale": torch.zeros(
                    (out_features, in_features // 16), dtype=torch.float8_e4m3fn
                ),
                f"{name}.weight_scale_2": torch.tensor(1.0),
                f"{name}.input_scale": torch.tensor(1.0),
            }

        def bf16_linear(name, out_features, in_features):
            return {
                f"{name}.weight": torch.zeros(
                    (out_features, in_features), dtype=torch.bfloat16
                )
            }

        # Tensor names and dtypes of block 0 in flux2-dev-nvfp4-mixed.safetensors
        # (attention BF16) and flux-2-klein-4b-nvfp4.safetensors (attention NVFP4).
        cases = {
            "dev": (bf16_linear, UnquantizedLinearMethod),
            "klein": (nvfp4_linear, ModelOptFp4LinearMethod),
        }
        for name, (attention_linear, expected_method) in cases.items():
            with self.subTest(checkpoint=name):
                tensors = {
                    **attention_linear("double_blocks.0.img_attn.qkv", 192, 64),
                    **attention_linear("double_blocks.0.txt_attn.qkv", 192, 64),
                    **nvfp4_linear("double_blocks.0.img_mlp.0", 384, 64),
                    **nvfp4_linear("single_blocks.0.linear1", 576, 64),
                }
                with tempfile.NamedTemporaryFile(suffix=".safetensors") as f:
                    save_file(tensors, f.name)
                    config = build_nvfp4_config_from_safetensors_list(
                        [f.name],
                        param_names_mapping_dict=Flux2Transformer2DModel.param_names_mapping,
                    )
                self.assertTrue(config.checkpoint_uses_packed_qkv)

                attn = Flux2Attention(
                    query_dim=64,
                    num_heads=4,
                    dim_head=16,
                    added_kv_proj_dim=64,
                    quant_config=config,
                    prefix="transformer_blocks.0.attn",
                )
                self.assertIsInstance(attn.to_qkv.quant_method, expected_method)
                self.assertIsInstance(attn.to_added_qkv.quant_method, expected_method)

    def test_minimax_h3_comfy_nvfp4_resolves_modelopt_backend(self):
        metadata = {
            "_quantization_metadata": json.dumps(
                {
                    "format_version": "1.0",
                    "layers": {
                        "blocks.0.attn.qkv_proj": {"format": "nvfp4"},
                    },
                }
            )
        }
        with (
            tempfile.NamedTemporaryFile(suffix=".safetensors") as quantized,
            tempfile.NamedTemporaryFile(suffix=".safetensors") as fallback,
        ):
            save_file(
                {
                    "blocks.0.attn.qkv_proj.weight": torch.zeros(
                        (32, 8), dtype=torch.uint8
                    ),
                    "blocks.0.attn.qkv_proj.weight_scale": torch.ones(
                        (32, 1), dtype=torch.float8_e4m3fn
                    ),
                    "blocks.0.attn.qkv_proj.weight_scale_2": torch.tensor(1.0),
                },
                quantized.name,
                metadata=metadata,
            )
            save_file(
                {"blocks.0.mlp.fc1.weight": torch.ones((2, 2))},
                fallback.name,
            )
            checkpoint_files = [quantized.name, fallback.name]
            _, markers = inspect_minimax_h3_safetensors(checkpoint_files)
            config = resolve_minimax_h3_checkpoint_quantization(
                markers,
                checkpoint_files,
            )

        self.assertIsInstance(config, ModelOptFp4Config)
        self.assertEqual(config.group_size, 16)
        self.assertIn("blocks.0.mlp.fc1", config.exclude_modules)
        self.assertTrue(config.checkpoint_uses_comfy_quantization)
        self.assertTrue(config.checkpoint_uses_native_qkv_layout)
        self.assertEqual(config.checkpoint_weight_scale_layout, "swizzled")
        self.assertTrue(config.swap_weight_nibbles)

    def test_minimax_h3_mixed_nvfp4_companions_dispatch_each_layer(self):
        metadata = {
            "_quantization_metadata": json.dumps(
                {
                    "format_version": "1.0",
                    "layers": {
                        "blocks.0.attn.qkv_proj": {"format": "nvfp4"},
                        "blocks.0.attn.out_proj": {
                            "format": "int8_tensorwise",
                            "convrot": True,
                            "convrot_groupsize": 256,
                        },
                        "blocks.0.mlp.fc1": {"format": "float8_e4m3fn"},
                    },
                }
            )
        }
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as checkpoint:
            save_file(
                {
                    "blocks.0.attn.qkv_proj.weight": torch.zeros(
                        (32, 8), dtype=torch.uint8
                    ),
                    "blocks.0.attn.qkv_proj.weight_scale": torch.ones(
                        (32, 1), dtype=torch.float8_e4m3fn
                    ),
                    "blocks.0.attn.qkv_proj.weight_scale_2": torch.tensor(1.0),
                    "blocks.0.attn.out_proj.weight": torch.zeros(
                        (32, 256), dtype=torch.int8
                    ),
                    "blocks.0.attn.out_proj.weight_scale": torch.ones((32, 1)),
                    "blocks.0.mlp.fc1.weight": torch.ones(
                        (32, 64), dtype=torch.float8_e4m3fn
                    ),
                    "blocks.0.mlp.fc1.weight_scale": torch.tensor(1.0),
                },
                checkpoint.name,
                metadata=metadata,
            )
            _, markers = inspect_minimax_h3_safetensors([checkpoint.name])
            config = resolve_minimax_h3_checkpoint_quantization(
                markers,
                [checkpoint.name],
            )

        self.assertIsInstance(config, ModelOptFp4Config)
        with patch(
            "sglang.multimodal_gen.runtime.layers.quantization."
            "modelopt.config.current_platform.get_device_capability",
            return_value=DeviceCapability(10, 0),
        ):
            self.assertIsInstance(
                config.get_quant_method(
                    LinearBase(input_size=16, output_size=32),
                    "blocks.0.attn.qkv_proj",
                ),
                ModelOptFp4LinearMethod,
            )
        with (
            patch(
                "sglang.multimodal_gen.runtime.layers.quantization."
                "convrot.kitchen._load_comfy_kitchen"
            ),
            patch(_CONVROT_JIT_AVAILABLE, return_value=False),
        ):
            self.assertIsInstance(
                config.get_quant_method(
                    LinearBase(input_size=256, output_size=32),
                    "blocks.0.attn.out_proj",
                ),
                ConvRotInt8ComfyKitchenLinearMethod,
            )
        self.assertIsInstance(
            config.get_quant_method(
                LinearBase(input_size=64, output_size=32),
                "blocks.0.mlp.fc1",
            ),
            Fp8LinearMethod,
        )

    def test_builder_adds_diffusers_quant_type_for_nvfp4(self):
        updated = _updated_quant_config(
            {
                "quantization_config": {
                    "quant_method": "modelopt",
                    "quant_algo": "NVFP4",
                    "ignore": [],
                }
            },
            fallback_patterns=["single_transformer_blocks.*.proj_mlp*"],
            swap_weight_nibbles=False,
        )

        self.assertEqual(updated["quantization_config"]["quant_type"], "NVFP4")
        self.assertEqual(
            updated["quantization_config"]["ignore"],
            ["single_transformer_blocks.*.proj_mlp*"],
        )

    def test_modelopt_fp8_hf_config_uses_general_modelopt_fp8(self):
        config = get_quant_config(
            {
                "quantization_config": {
                    "quant_method": "modelopt",
                    "quant_algo": "FP8",
                    "ignore": ["vae2llm", "llm2vae"],
                }
            },
            "/unused/component/path",
            quant_ignore_remap={"vae2llm": "proj_in", "llm2vae": "proj_out"},
        )

        self.assertIsInstance(config, ModelOptFp8Config)
        self.assertEqual(config.exclude_modules, ["proj_in", "proj_out"])

    def test_modelopt_fp8_explicit_config_uses_general_modelopt_fp8(self):
        config = get_quant_config(
            {
                "quantization_config": {
                    "quant_method": "modelopt_fp8",
                    "quant_algo": "FP8",
                    "ignore": ["proj_out"],
                }
            },
            "/unused/component/path",
        )

        self.assertIsInstance(config, ModelOptFp8Config)
        self.assertEqual(config.exclude_modules, ["proj_out"])

    def test_modelopt_checkpoint_algorithm_admission(self):
        cases = [
            ("modelopt", "FP8", {"ignore": []}, ModelOptFp8Config, None),
            ("modelopt_fp8", "FP8", {"ignore": []}, ModelOptFp8Config, None),
            (
                "modelopt",
                "NVFP4",
                {"group_size": 16, "ignore": []},
                ModelOptFp4Config,
                None,
            ),
            (
                "modelopt_fp4",
                "NVFP4",
                {"group_size": 16, "ignore": []},
                ModelOptFp4Config,
                None,
            ),
            ("modelopt", "MXFP8", {}, None, "maps to 'mxfp8'"),
            ("modelopt", "FP4", {}, None, "maps to 'modelopt_fp4'"),
            ("modelopt", "NVFP4_AWQ", {}, None, "maps to 'modelopt_fp4'"),
            ("modelopt", "W4A16_NVFP4", {}, None, "maps to 'modelopt_fp4'"),
            (
                "modelopt",
                "MIXED_PRECISION",
                {},
                None,
                "mixed precision is not supported",
            ),
            (
                "modelopt",
                "FP8_FAKE",
                {},
                None,
                "Unsupported ModelOpt quant_algo for diffusion: FP8_FAKE",
            ),
            (
                "modelopt_fp8",
                "MXFP8",
                {},
                None,
                "declares quant_method='modelopt_fp8'.*maps to 'mxfp8'",
            ),
            (
                "modelopt_fp4",
                "FP8",
                {},
                None,
                "declares quant_method='modelopt_fp4'.*maps to 'modelopt_fp8'",
            ),
        ]
        for (
            quant_method,
            quant_algo,
            extra_metadata,
            expected_type,
            expected_error,
        ) in cases:
            with self.subTest(quant_algo=quant_algo):
                metadata = {
                    "quant_method": quant_method,
                    "quant_algo": quant_algo,
                    **extra_metadata,
                }
                if expected_error is not None:
                    with self.assertRaisesRegex(ValueError, expected_error):
                        get_quant_config(
                            {"quantization_config": metadata},
                            "/unused/component/path",
                        )
                else:
                    config = get_quant_config(
                        {"quantization_config": metadata},
                        "/unused/component/path",
                    )
                    self.assertIsInstance(config, expected_type)

    def test_explicit_modelopt_method_without_algorithm_is_preserved(self):
        for quant_method in ("modelopt_fp8", "modelopt_fp4"):
            with self.subTest(quant_method=quant_method):
                self.assertEqual(
                    _resolve_quant_method_name({"quant_method": quant_method}),
                    quant_method,
                )

    @patch("sglang.multimodal_gen.runtime.layers.linear.get_group_rank", return_value=0)
    @patch("sglang.multimodal_gen.runtime.layers.linear.get_group_size", return_value=1)
    @patch(
        "sglang.multimodal_gen.runtime.layers.linear.get_tp_group", return_value=None
    )
    @patch(
        "sglang.multimodal_gen.runtime.layers.attention.layer.get_ring_parallel_world_size",
        return_value=1,
    )
    @patch(
        "sglang.multimodal_gen.runtime.layers.attention.selector.get_global_server_args",
        return_value=SimpleNamespace(attention_backend=None),
    )
    @patch(
        "sglang.multimodal_gen.runtime.models.dits.flux.get_tp_world_size",
        return_value=1,
    )
    def test_flux_single_transformer_block_modelopt_excludes_use_full_prefix(
        self,
        _mock_tp_world_size,
        _mock_server_args,
        _mock_ring_world_size,
        _mock_tp_group,
        _mock_group_size,
        _mock_group_rank,
    ):
        quant_config = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            group_size=16,
            exclude_modules=[
                "single_transformer_blocks.*.proj_mlp*",
                "single_transformer_blocks.*.proj_out*",
                "single_transformer_blocks.*.attn.to_q",
            ],
        )

        with patch(
            "sglang.multimodal_gen.runtime.layers.quantization.modelopt.config.current_platform.get_device_capability",
            return_value=DeviceCapability(10, 0),
        ):
            block = FluxSingleTransformerBlock(
                dim=64,
                num_attention_heads=4,
                attention_head_dim=16,
                mlp_ratio=2.0,
                quant_config=quant_config,
                prefix="single_transformer_blocks.0",
            )

        self.assertEqual(block.proj_mlp.prefix, "single_transformer_blocks.0.proj_mlp")
        self.assertEqual(block.proj_out.prefix, "single_transformer_blocks.0.proj_out")
        self.assertEqual(
            block.attn.to_q.prefix, "single_transformer_blocks.0.attn.to_q"
        )
        self.assertIsInstance(block.proj_mlp.quant_method, UnquantizedLinearMethod)
        self.assertIsInstance(block.proj_out.quant_method, UnquantizedLinearMethod)
        self.assertIsInstance(block.attn.to_q.quant_method, UnquantizedLinearMethod)


class _FakeFusedQkvTransformer:
    packed_modules_mapping = {"to_qkv": ["to_q", "to_k", "to_v"]}


class TestMixedPrecisionLoading(unittest.TestCase):
    """The loader treats a mixed config as the union of its routed formats."""

    def _server_args(self, **overrides):
        defaults = dict(
            transformer_weights_path=None,
            pipeline_config=SimpleNamespace(
                dit_precision="bf16",
                dit_config=SimpleNamespace(
                    arch_config=SimpleNamespace(
                        param_names_mapping={},
                        reverse_param_names_mapping={},
                        quant_ignore_remap={},
                    )
                ),
            ),
            nunchaku_config=None,
            quantization="mxfp4",
            quantization_ignored_layers=None,
            quantization_overrides=None,
            revision="test-revision",
            tp_size=1,
            dit_cpu_offload=False,
            direct_gpu_weight_loading=False,
            text_encoder_cpu_offload=False,
        )
        defaults.update(overrides)
        return SimpleNamespace(**defaults)

    def _load_spec(self, server_args):
        return resolve_transformer_quant_load_spec(
            hf_config={},
            server_args=server_args,
            safetensors_list=[],
            component_model_path="/unused/component/path",
            model_cls=_FakeFusedQkvTransformer,
            cls_name=_FakeFusedQkvTransformer.__name__,
        )

    def test_ignored_shards_keep_a_fused_layer_unquantized_in_every_format(self):
        """The model's fused-layer mapping reaches each routed config, so
        ignoring every shard of ``to_qkv`` keeps it unquantized whichever
        format the layer is routed to."""
        ignored = [
            f"blocks.{block}.attn.{shard}"
            for block in (0, 1)
            for shard in ("to_q", "to_k", "to_v")
        ]
        spec = self._load_spec(
            self._server_args(
                quantization_overrides=["blocks.0=fp8"],
                quantization_ignored_layers=ignored,
            )
        )
        config = spec.quant_config
        layer = LinearBase(input_size=16, output_size=48)

        self.assertIsInstance(config, MixedPrecisionConfig)
        for sub_config in config.sub_configs:
            self.assertEqual(
                _FakeFusedQkvTransformer.packed_modules_mapping,
                sub_config.packed_modules_mapping,
            )
        for prefix, format_name in (
            ("blocks.0.attn.to_qkv", "fp8"),
            ("blocks.1.attn.to_qkv", "mxfp4"),
        ):
            with self.subTest(prefix=prefix):
                self.assertEqual(format_name, config.format_for(prefix))
                self.assertIsInstance(
                    config.get_quant_method(layer, prefix), UnquantizedLinearMethod
                )

    def test_device_postprocess_follows_the_routed_formats(self):
        """A mix that holds FP8 or MXFP4 quantizes on the device after load,
        like each of those formats alone."""
        for base_format, rule_format in (
            ("mxfp4", "fp8"),
            ("convrot_int8", "fp8"),
            ("convrot_int8", "mxfp4"),
        ):
            with self.subTest(base=base_format, rule=rule_format):
                config = MixedPrecisionConfig(
                    base_format=base_format,
                    rules=(PrecisionRule(pattern="blocks.0", format=rule_format),),
                )
                spec = TransformerQuantLoadSpec([], config, None, None)

                self.assertTrue(_needs_device_weight_postprocess(config))
                self.assertFalse(spec.is_convrot_int8)

    def test_fsdp_pins_comfy_kitchen_for_a_routed_convrot_config(self):
        config = MixedPrecisionConfig(
            base_format="mxfp4",
            rules=(PrecisionRule(pattern="blocks.0", format="convrot_int8"),),
        )
        (convrot,) = [
            sub_config
            for sub_config in config.sub_configs
            if isinstance(sub_config, ConvRotInt8Config)
        ]
        spec = TransformerQuantLoadSpec([], config, None, None)

        convrot.backend = "auto"
        _validate_fsdp_quantization(spec)
        self.assertEqual("comfy_kitchen", convrot.backend)

        convrot.backend = "jit"
        with self.assertRaisesRegex(ValueError, "diffusion FSDP"):
            _validate_fsdp_quantization(spec)


if __name__ == "__main__":
    unittest.main()
