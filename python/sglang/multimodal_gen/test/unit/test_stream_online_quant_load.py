# SPDX-License-Identifier: Apache-2.0
"""CPU/Mock lifecycle and equivalence tests for streaming online quantization."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    maybe_init_distributed_environment_and_model_parallel,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.layers.linear import (
    LinearMethodBase,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization import mxfp4, mxfp4_npu
from sglang.multimodal_gen.runtime.layers.quantization.configs.convrot_int8_config import (
    ConvRotInt8Config,
)
from sglang.multimodal_gen.runtime.layers.quantization.fp8 import Fp8Config
from sglang.multimodal_gen.runtime.layers.quantization.mixed_precision import (
    MixedPrecisionConfig,
)
from sglang.multimodal_gen.runtime.layers.quantization.modelslim import ModelSlimConfig
from sglang.multimodal_gen.runtime.layers.quantization.mxfp8 import MXFP8Config
from sglang.multimodal_gen.runtime.layers.quantization.nvfp4_online import (
    NVFP4OnlineConfig,
)
from sglang.multimodal_gen.runtime.layers.quantization.precision_rules import (
    PrecisionRule,
)
from sglang.multimodal_gen.runtime.loader import fsdp_load, quantization
from sglang.multimodal_gen.runtime.loader.transformer_load_utils import (
    checkpoint_has_fp8_weights,
)
from sglang.multimodal_gen.runtime.loader.transformer_load_utils import (
    is_streamable_online_quant_config as streamable,
)
from sglang.multimodal_gen.runtime.loader.utils import (
    get_param_names_mapping,
    iter_hf_to_custom_state_dict,
)
from sglang.multimodal_gen.runtime.loader.weight_load_plan import WeightLoadPlan
from sglang.multimodal_gen.test.single_test_file.component_accuracy.utils import (
    ensure_distributed_env_defaults,
)

CPU = torch.device("cpu")
BF16 = torch.bfloat16


class _Int8(LinearMethodBase):
    """Use the standard linear weight loader and quantize rows on CPU."""

    create_weights = UnquantizedLinearMethod.create_weights

    def __init__(self, config):
        self.config = config

    def process_weights_after_loading(self, layer):
        self.config.observe(layer)
        w = layer.weight.float()
        scale = (w.abs().amax(dim=1) / 127).clamp_min(1e-8)
        layer.weight = nn.Parameter((w / scale[:, None]).round().to(torch.int8), False)
        layer.weight_scale = nn.Parameter(scale, False)
        if layer.bias is not None:
            layer.bias = nn.Parameter(layer.bias.float(), False)

    def apply(self, layer, x, bias=None):
        weight = layer.weight.float() * layer.weight_scale[:, None]
        return nn.functional.linear(x, weight.to(x.dtype), bias)


class _Online(Fp8Config):
    def __init__(self):
        super().__init__()
        self.observe = Mock()

    def get_quant_method(self, layer, prefix):
        return _Int8(self)


class _Model(nn.Module):
    param_names_mapping = {
        rf"^(blocks\.\d+)\.to_{part}\.(weight|bias)$": (r"\1.to_qkv.\2", i, 3)
        for i, part in enumerate("qkv")
    }
    _fsdp_forward_methods = ()

    def __init__(self, quant_config=None, shared=False):
        super().__init__()
        self.norm = nn.LayerNorm(16)
        if shared:
            self.proj = ReplicatedLinear(
                16, 16, quant_config=quant_config, prefix="proj"
            )
            self.alias = self.proj
            self.norm_alias = self.norm
            return
        self.blocks = nn.ModuleList()
        if quant_config is not None:
            quant_config.blocks = self.blocks
        for i in range(3):
            block = nn.Module()
            prefix = f"blocks.{i}."
            block.to_qkv = MergedColumnParallelLinear(
                16, [16] * 3, quant_config=quant_config, prefix=prefix + "to_qkv"
            )
            block.proj = ReplicatedLinear(
                16, 16, quant_config=quant_config, prefix=prefix + "proj"
            )
            block.unquant = ReplicatedLinear(16, 16, bias=False)
            self.blocks.append(block)
        self.register_buffer("positions", torch.empty(4, dtype=torch.long))
        self.register_buffer("rope_cache", torch.empty(4), persistent=False)

    def post_load_weights(self):
        if hasattr(self, "blocks"):
            self.rope_cache = torch.ones(4, device=self.norm.weight.device)


def _checkpoint():
    gen = torch.Generator().manual_seed(11)
    items = {}
    for i in range(3):
        for suffix, shape in (("weight", (16, 16)), ("bias", (16,))):
            for name in ("to_q", "to_k", "to_v", "proj", "unquant"):
                if name == "unquant" and suffix == "bias":
                    continue
                items[f"blocks.{i}.{name}.{suffix}"] = torch.randn(
                    shape, dtype=BF16, generator=gen
                )
    items.update({"norm.weight": torch.ones(16), "norm.bias": torch.zeros(16)})
    # Let the last block finish before the first projection's bias arrives.
    late = "blocks.0.proj.bias"
    bias = items.pop(late)
    return [*items.items(), ("positions", torch.arange(4)), (late, bias)]


class TestStreamOnlineQuantLoad(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not model_parallel_is_initialized():
            ensure_distributed_env_defaults()
            maybe_init_distributed_environment_and_model_parallel(tp_size=1, sp_size=1)

    def test_mxfp4_restores_nz_once_per_device_transfer(self):
        method = mxfp4_npu.NPUMXFP4DiffusionLinearMethod(mxfp4_npu.NPUMXFP4Config())
        layer = nn.Module()
        layer.weight = nn.Parameter(torch.ones(4, 2, dtype=torch.int8), False)
        layer.weight_scale = torch.ones(4, 1)
        layer.weight_dual_scale = torch.ones(1, 4)
        weight = layer.weight
        x = torch.ones(2, 4, dtype=BF16)
        nz_storage = {weight.data_ptr()}

        def cast(tensor, fmt, *, customize_dtype):
            self.assertEqual(fmt, 29)
            self.assertEqual(customize_dtype, torch.int8)
            self.assertEqual(tensor.storage_offset(), 0)
            torch.testing.assert_close(tensor, weight)
            if weight.storage_offset() == 0:
                self.assertEqual(tensor.data_ptr(), weight.data_ptr())
            packed = tensor.clone()
            nz_storage.add(packed.data_ptr())
            return packed

        def matmul(qx, qw, a0, w0, a1, w1, **kwargs):
            self.assertIs(qw, weight)
            self.assertIn(qw.data_ptr(), nz_storage)
            self.assertIs(w0, layer.weight_dual_scale)
            self.assertIs(w1, layer.weight_scale)
            return x

        with (
            patch.object(mxfp4_npu, "torch_npu", create=True) as npu,
            patch.object(mxfp4_npu, "npu_data_move_ops", create=True) as move,
            patch.object(mxfp4_npu, "npu_quant_ops", create=True) as quant,
            patch.object(mxfp4_npu, "npu_matmul_ops", create=True) as ops,
        ):
            npu.get_npu_format.side_effect = lambda t: (
                29 if t.data_ptr() in nz_storage else 2
            )
            move.format_cast.side_effect = cast
            quant.dynamic_dual_level_mx_quant.return_value = (x, None, None)
            ops.dual_level_quant_matmul.side_effect = matmul
            method.apply(layer, x)
            move.format_cast.assert_not_called()
            # Layerwise prefetch binds contiguous views of a shared flat buffer.
            slab = torch.arange(2 * weight.numel(), dtype=torch.int8)
            for transfers, chunk in enumerate(slab.chunk(2), start=1):
                weight.data = chunk.view_as(weight)
                self.assertTrue(weight.is_contiguous())
                self.assertEqual(
                    weight.storage_offset(), (transfers - 1) * weight.numel()
                )
                nz_storage.clear()
                method.apply(layer, x)
                method.apply(layer, x)
                self.assertEqual(move.format_cast.call_count, transfers)

    def test_internal_format_configured_once_on_supported_npus(self):
        configure = quantization.configure_quantization_device
        self.addCleanup(configure.cache_clear)
        for ascend_950 in (True, False):
            configure.cache_clear()
            with (
                patch.object(quantization, "is_npu", return_value=True),
                patch(
                    "sglang.srt.hardware_backend.npu.utils.is_ascend_950",
                    return_value=ascend_950,
                ) as detect,
                patch.object(torch, "npu", create=True) as npu,
            ):
                npu.config.allow_internal_format = False
                plain = ReplicatedLinear(16, 16, bias=False, params_dtype=BF16)
                quantization.process_model_weights_after_loading(plain)
                self._load(_Model(None), _checkpoint())
                detect.assert_not_called()
                self.assertFalse(npu.config.allow_internal_format)

                model = _Model(_Online())
                self._load(model, _checkpoint())
                detect.assert_called_once()
                self.assertEqual(npu.config.allow_internal_format, not ascend_950)

    def test_qkv_fusion_and_reverse_mapping(self):
        items = _checkpoint()
        shards = dict(items)
        mapping = get_param_names_mapping(_Model.param_names_mapping)
        for order in (items, items[::-1]):
            streamed = {
                name: (tensor, rev)
                for name, tensor, rev in iter_hf_to_custom_state_dict(
                    iter(order), mapping
                )
            }
            for idx in range(3):
                for suffix in ("weight", "bias"):
                    keys = [f"blocks.{idx}.to_{part}.{suffix}" for part in "qkv"]
                    tensor, rev = streamed[f"blocks.{idx}.to_qkv.{suffix}"]
                    expected = torch.cat([shards[key] for key in keys])
                    torch.testing.assert_close(tensor, expected, rtol=0, atol=0)
                    last = 2 if order is items else 0
                    self.assertEqual(rev, (keys[last], last, 3))
            self.assertEqual(len(streamed), len(items) - 12)

    def _load(self, model, items, device=CPU, **kwargs):
        fsdp_load.load_model_from_full_model_state_dict(
            model, iter(items), CPU, BF16, stream_online_quant_device=device, **kwargs
        )

    def test_streaming_offload_retained_cpu_checkpoint_storage(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "model.safetensors")
            data = {
                "norm.weight": torch.arange(16.0),
                "proj.weight": torch.arange(256.0).view(16, 16),
            }
            save_file(data, path)
            checkpoint = load_file(path)
            cases = (("npu", False, False), ("npu", True, True), ("cuda", False, True))
            for device, keep, shared in cases:
                with self.subTest(device=device, keep=keep):
                    model = nn.Module()
                    model.param_names_mapping = {}
                    model.norm = nn.LayerNorm(16, bias=False)
                    model.proj = ReplicatedLinear(
                        16, 16, bias=False, params_dtype=torch.float32
                    )
                    self._load(
                        model,
                        checkpoint.items(),
                        device=Mock(type=device),
                        cpu_offload=True,
                        keep_checkpoint_mapping=keep,
                    )
                    for name, weight in model.named_parameters():
                        source = checkpoint[name]
                        torch.testing.assert_close(weight, source)
                        self.assertEqual(weight.data_ptr() == source.data_ptr(), shared)

    def test_fp8_checkpoint_requires_scale_aware_loader(self):
        weight = torch.ones(2, 2).to(torch.float8_e4m3fn)
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "model.safetensors")
            save_file({"proj.weight": weight.bfloat16()}, path)
            self.assertFalse(checkpoint_has_fp8_weights([path]))
            save_file(
                {"proj.weight": weight, "proj.weight_scale": torch.tensor([3.0])}, path
            )
            self.assertTrue(checkpoint_has_fp8_weights([path]))
        model = nn.Module()
        model.param_names_mapping = {}
        model.proj = nn.Linear(2, 2, bias=False, dtype=BF16)
        items = [("proj.weight", weight), ("proj.weight_scale", torch.tensor([3.0]))]
        with self.assertRaisesRegex(ValueError, "scale-aware"):
            self._load(model, items)
        self._load(
            model, items, device=None, param_names_mapping=get_param_names_mapping({})
        )
        self.assertTrue(torch.all(model.proj.weight == 3))

    def test_rejects_wrong_conv_shape(self):
        model = nn.Module()
        model.param_names_mapping = {}
        model.patch_embedding = nn.Conv3d(16, 8, 1, bias=False)
        with self.assertRaisesRegex(
            ValueError, "Shape mismatch for patch_embedding.weight"
        ):
            self._load(model, [("patch_embedding.weight", torch.zeros(8, 36, 1, 1, 1))])

    def test_extra_lora_slice_respects_strict_mode(self):
        model = _Model(_Online())
        target = "layers.0.attention.to_qkv.lora_A"
        mapping = get_param_names_mapping(
            {
                **model.param_names_mapping,
                r"^layers\.0\.attention\.to_q\.lora_A$": (target, 0, 3),
            }
        )
        items = _checkpoint() + [("layers.0.attention.to_q.lora_A", torch.ones(4, 16))]
        with self.assertRaisesRegex(ValueError, "Incomplete checkpoint slices.*lora_A"):
            self._load(model, items, strict=True, param_names_mapping=mapping)
        model = _Model(_Online())
        self._load(model, items, strict=False, param_names_mapping=mapping)
        self.assertNotIn(target, model.reverse_param_names_mapping)
        self.assertEqual(model.blocks[0].to_qkv.weight.dtype, torch.int8)

    def test_non_strict_rejects_incomplete_model_qkv(self):
        items = [(k, v) for k, v in _checkpoint() if k != "blocks.0.to_v.weight"]
        with self.assertRaisesRegex(ValueError, "Incomplete checkpoint slices.*to_qkv"):
            self._load(_Model(_Online()), items, strict=False)

    def test_non_strict_rejects_duplicate_qkv_slice(self):
        items = _checkpoint()
        with self.assertRaisesRegex(ValueError, "Duplicate checkpoint slice"):
            self._load(_Model(_Online()), [items[0]] + items, strict=False)

    def test_rejects_packed_and_split_qkv(self):
        items = _checkpoint()
        packed = ("blocks.0.to_qkv.weight", torch.zeros(48, 16, dtype=BF16))
        for order in (items + [packed], [packed] + items):
            with self.assertRaisesRegex(ValueError, "Duplicate checkpoint mapping"):
                self._load(_Model(_Online()), order)

    def test_spill_only_retained_fused_weights(self):
        model = _Model(_Online())
        model.blocks[0].to_qkv.quant_method = UnquantizedLinearMethod()
        spill = Mock()
        spill.tensor.side_effect = lambda name, shape, dtype: (
            torch.empty(shape, dtype=dtype),
            False,
        )
        self._load(model, _checkpoint(), host_spill=spill)
        names = {call.args[0] for call in spill.tensor.call_args_list}
        self.assertIn("blocks.0.to_qkv.weight", names)
        self.assertNotIn("blocks.1.to_qkv.weight", names)
        self.assertTrue(
            names.issubset({call.args[0] for call in spill.seal.call_args_list})
        )

    def test_mxfp4_generated_scale_is_not_a_checkpoint_input(self):
        with patch.object(mxfp4, "is_gfx95_supported", return_value=True):
            method = mxfp4.Mxfp4LinearMethod(mxfp4.Mxfp4Config())
        model = nn.Module()
        model.param_names_mapping = {}
        model.proj = ReplicatedLinear(32, 32, bias=False, quant_config=_Online())
        model.proj.quant_method = method
        method.create_weights(model.proj, 32, [32], 32, 32, BF16)
        self.assertNotIn("proj.weight_scale", model.state_dict())

        def quantize(layer):
            layer.weight_scale = nn.Parameter(torch.tensor([7.0]), requires_grad=False)

        def checkpoint():
            yield "proj.weight", torch.ones(32, 32, dtype=BF16)
            self.assertEqual(model.proj.weight_scale.item(), 7)

        with patch.object(
            method, "process_weights_after_loading", side_effect=quantize
        ) as hook:
            self._load(model, checkpoint())
        hook.assert_called_once()
        self.assertEqual(model.proj.weight_scale.item(), 7)

    def _build(self, items, *, shared=False, device=CPU, observe=None):
        config = _Online()
        config.observe.side_effect = observe
        offload = device is not None and device != CPU
        plan = WeightLoadPlan.for_component(
            checkpoint_load_device=CPU,
            needs_device_weight_postprocess=offload,
            component_starts_on_cpu=offload,
            stream_online_quant_device=device,
        )
        self.assertIsNone(plan.weight_postprocess_device)
        self.assertFalse(plan.defer_cpu_placement)
        with patch.object(fsdp_load.current_platform, "is_mps", return_value=False):
            model = fsdp_load.maybe_load_fsdp_model(
                model_cls=_Model,
                init_params=dict(quant_config=config, shared=shared),
                weight_dir_list=[],
                device=device or CPU,
                hsdp_replicate_dim=1,
                hsdp_shard_dim=1,
                param_dtype=BF16,
                reduce_dtype=torch.float32,
                component_starts_on_cpu=offload,
                weight_load_plan=plan,
                weights_iterator=iter(items),
            )
        names = [call.args[0].prefix for call in config.observe.call_args_list]
        self.assertEqual(len(names), 1 if shared else 6)
        self.assertEqual(len(names), len(set(names)))
        return model

    def _compare(self, items, **kwargs):
        model = self._build(items, **kwargs)
        ref = self._build(items, device=None, shared=kwargs.get("shared", False))
        torch.testing.assert_close(model.state_dict(), ref.state_dict(), atol=0, rtol=0)
        return model

    def test_streaming_quantizes_on_completion_and_preserves_later_meta(self):
        snapshots = {}

        def observe(layer):
            self.assertEqual(layer.weight.dtype, BF16)
            self.assertFalse(layer.bias.is_meta)
            snapshots[layer.prefix] = [
                (b.proj.weight.is_meta, b.proj.weight.dtype)
                for b in layer.quant_config.blocks
            ]

        model = self._compare(_checkpoint(), observe=observe)
        self.assertEqual(
            [m for m, _ in snapshots["blocks.0.to_qkv"]], [False, True, True]
        )
        self.assertEqual(list(snapshots)[-1], "blocks.0.proj")
        self.assertEqual(
            snapshots["blocks.0.proj"],
            [(False, BF16), (False, torch.int8), (False, torch.int8)],
        )
        self.assertFalse(model.rope_cache.is_meta)
        self.assertIn("positions", dict(model.named_buffers()))

    def test_streaming_handles_missing_optional_bias_via_post_load(self):
        model = self._build(_checkpoint()[:-1])
        self.assertEqual(model.blocks[0].proj.weight.dtype, torch.int8)
        torch.testing.assert_close(model.blocks[0].proj.bias, torch.zeros(16))

    def test_is_streamable_online_quant_config_matrix(self):
        mixed = MixedPrecisionConfig(
            base_format="fp8",
            rules=(PrecisionRule(pattern="blocks.0", format="mxfp4"),),
        )
        markers = {
            "blocks.0.proj": dict(
                format="int8_tensorwise", convrot=True, convrot_groupsize=256
            )
        }
        with (
            patch.object(fsdp_load.current_platform, "is_mps", return_value=False),
            patch(
                "sglang.multimodal_gen.runtime.layers.quantization.configs.convrot_int8_config._jit_available",
                return_value=False,
            ),
        ):
            for cfg in (
                _Online(),
                Fp8Config(),
                NVFP4OnlineConfig(),
                mxfp4.Mxfp4Config(),
                mxfp4_npu.NPUMXFP4Config(),
                mixed,
                MXFP8Config(),
                ConvRotInt8Config(backend="auto"),
            ):
                self.assertTrue(streamable(cfg))
                self.assertTrue(streamable(cfg, cpu_offload=True))
            for cfg in (
                None,
                Fp8Config(is_checkpoint_fp8_serialized=True),
                mxfp4.Mxfp4Config(is_checkpoint_mxfp4_serialized=True),
                ModelSlimConfig({}, "mxfp8"),
                MXFP8Config(is_checkpoint_fp8_serialized=True),
                ConvRotInt8Config(layer_markers=markers),
            ):
                self.assertFalse(streamable(cfg))

    def test_streaming_cpu_offload_stages_each_completed_module(self):
        device = torch.device("mps")
        with patch.object(quantization, "stage_module_for_post_load") as stage:
            model = self._build(_checkpoint(), device=device)
        self.assertEqual(stage.call_count, 6)
        self.assertEqual(len({c.args[0].prefix for c in stage.call_args_list}), 6)
        self.assertTrue(all(c.args[1] == device for c in stage.call_args_list))
        for tensor in (*model.parameters(), *model.buffers()):
            self.assertEqual(tensor.device.type, "cpu")

    def test_streaming_handles_shared_module_aliases_both_paths(self):
        items = [
            (key, torch.full_like(t, 2 if "alias" in key else 1, dtype=BF16))
            for key, t in _Model(shared=True).state_dict().items()
        ]
        for order in (items, items[::-1]):
            with self.subTest(first=order[0][0]):
                model = self._compare(order, shared=True)
                self.assertIs(model.proj, model.alias)
                self.assertEqual(model.proj.weight.dtype, torch.int8)
                self.assertEqual(model.proj.bias.dtype, torch.float32)
                self.assertTrue(torch.all(model.norm.weight == 2))

    def test_streaming_handles_shared_module_single_alias_checkpoint(self):
        items = {
            "alias.weight": torch.randn(16, 16, dtype=BF16),
            "norm_alias.weight": torch.randn(16, dtype=BF16),
            "norm_alias.bias": torch.randn(16, dtype=BF16),
        }
        model = self._build(items.items(), shared=True)
        self.assertFalse(model.proj.weight.is_meta)
        self.assertEqual(model.proj.weight.dtype, torch.int8)
        torch.testing.assert_close(model.proj.bias, torch.zeros(16))
        for key, expected in items.items():
            if key.startswith("norm_alias."):
                self.assertTrue(torch.equal(model.get_parameter(key), expected))


if __name__ == "__main__":
    unittest.main()
