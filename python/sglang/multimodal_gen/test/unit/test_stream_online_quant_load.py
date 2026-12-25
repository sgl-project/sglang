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
    LinearBase,
    LinearMethodBase,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization import mxfp4_npu
from sglang.multimodal_gen.runtime.layers.quantization.configs.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.multimodal_gen.runtime.layers.quantization.configs.convrot_int8_config import (
    ConvRotInt8Config,
)
from sglang.multimodal_gen.runtime.layers.quantization.fp8 import Fp8Config
from sglang.multimodal_gen.runtime.layers.quantization.mixed_precision import (
    MixedPrecisionConfig,
    PrecisionRule,
)
from sglang.multimodal_gen.runtime.layers.quantization.modelslim import ModelSlimConfig
from sglang.multimodal_gen.runtime.layers.quantization.mxfp4 import (
    Mxfp4Config,
    Mxfp4LinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization.mxfp4_npu import NPUMXFP4Config
from sglang.multimodal_gen.runtime.layers.quantization.mxfp8 import MXFP8Config
from sglang.multimodal_gen.runtime.layers.quantization.nvfp4_online import (
    NVFP4OnlineConfig,
)
from sglang.multimodal_gen.runtime.loader import fsdp_load, quantization
from sglang.multimodal_gen.runtime.loader.transformer_load_utils import (
    checkpoint_has_fp8_weights,
    is_streamable_online_quant_config,
)
from sglang.multimodal_gen.runtime.loader.utils import (
    get_param_names_mapping,
    iter_hf_to_custom_state_dict,
)
from sglang.multimodal_gen.runtime.loader.weight_load_plan import WeightLoadPlan
from sglang.multimodal_gen.runtime.utils.weight_attrs import set_weight_attrs
from sglang.multimodal_gen.test.single_test_file.component_accuracy.utils import (
    ensure_distributed_env_defaults,
)


class _DummyOnlineMethod(LinearMethodBase):
    """Pure-PyTorch per-row INT8 online quantizer to verify streaming lifecycle."""

    def __init__(self, events: list[tuple[str, dict]] | None = None) -> None:
        self.events = events

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        weight = nn.Parameter(
            torch.empty(
                sum(output_partition_sizes),
                input_size_per_partition,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0})
        set_weight_attrs(weight, extra_weight_attrs)
        layer.register_parameter("weight", weight)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self.events is not None:
            self.events.append(
                (
                    layer.prefix,
                    {
                        "weight_dtype": layer.weight.dtype,
                        "bias_is_meta": (
                            layer.bias.is_meta if layer.bias is not None else None
                        ),
                    },
                )
            )
        weight_f32 = layer.weight.data.float()
        scales = (weight_f32.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(1e-8)
        qweight = torch.clamp(torch.round(weight_f32 / scales), -127, 127).to(
            torch.int8
        )
        layer.weight = nn.Parameter(qweight, requires_grad=False)
        layer.register_parameter(
            "weight_scale",
            nn.Parameter(scales.squeeze(1), requires_grad=False),
        )
        if layer.bias is not None and not layer.bias.is_meta:
            layer.bias = nn.Parameter(layer.bias.data.float(), requires_grad=False)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        weight = (layer.weight.float() * layer.weight_scale.unsqueeze(1)).to(x.dtype)
        return torch.nn.functional.linear(x, weight, bias)


class _DummyOnlineQuantConfig(QuantizationConfig):
    quantize_weights_on_load = True

    def __init__(self, events: list[tuple[str, dict]] | None = None) -> None:
        super().__init__()
        self.events = events

    @classmethod
    def get_name(cls) -> str:
        return "dummy_online"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict) -> _DummyOnlineQuantConfig:
        return cls()

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if not isinstance(layer, LinearBase):
            return None
        if prefix.endswith("unquant"):
            return UnquantizedLinearMethod()
        return _DummyOnlineMethod(self.events)


class _StreamingBlock(nn.Module):
    def __init__(self, quant_config: QuantizationConfig, prefix: str) -> None:
        super().__init__()
        self.to_qkv = MergedColumnParallelLinear(
            16,
            [16, 16, 16],
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.to_qkv",
        )
        self.proj = ReplicatedLinear(
            16,
            16,
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.proj",
        )
        self.unquant = ReplicatedLinear(
            16,
            16,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.unquant",
        )


class _StreamingModel(nn.Module):
    param_names_mapping = {
        r"^(blocks\.\d+)\.to_q\.(weight|bias)$": (r"\1.to_qkv.\2", 0, 3),
        r"^(blocks\.\d+)\.to_k\.(weight|bias)$": (r"\1.to_qkv.\2", 1, 3),
        r"^(blocks\.\d+)\.to_v\.(weight|bias)$": (r"\1.to_qkv.\2", 2, 3),
    }
    _fsdp_forward_methods: tuple[str, ...] = ()

    def __init__(self, quant_config: QuantizationConfig) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [_StreamingBlock(quant_config, f"blocks.{i}") for i in range(3)]
        )
        self.norm = nn.LayerNorm(16)
        self.register_buffer("rope_cache", torch.empty(4), persistent=False)

    def post_load_weights(self) -> None:
        self.rope_cache = torch.ones(
            4, device=self.blocks[0].proj.weight.device, dtype=torch.float32
        )


def _make_checkpoint(seed: int = 11) -> list[tuple[str, torch.Tensor]]:
    gen = torch.Generator().manual_seed(seed)
    items: list[tuple[str, torch.Tensor]] = []
    # Put all weights first and biases at the end (out-of-order bias) for block 0
    # to verify a layer with bias waits until both weight and bias arrive.
    for idx in range(3):
        for shard in ("to_q", "to_k", "to_v"):
            items.append(
                (
                    f"blocks.{idx}.{shard}.weight",
                    torch.randn(16, 16, dtype=torch.bfloat16, generator=gen),
                )
            )
        items.append(
            (
                f"blocks.{idx}.proj.weight",
                torch.randn(16, 16, dtype=torch.bfloat16, generator=gen),
            )
        )
        if idx > 0:
            items.append(
                (
                    f"blocks.{idx}.proj.bias",
                    torch.randn(16, dtype=torch.bfloat16, generator=gen),
                )
            )
        for shard in ("to_q", "to_k", "to_v"):
            items.append(
                (
                    f"blocks.{idx}.{shard}.bias",
                    torch.randn(16, dtype=torch.bfloat16, generator=gen),
                )
            )
        items.append(
            (
                f"blocks.{idx}.unquant.weight",
                torch.randn(16, 16, dtype=torch.bfloat16, generator=gen),
            )
        )
    # Deliver blocks.0.proj.bias after blocks.1 and blocks.2 finish.
    items.append(
        (
            "blocks.0.proj.bias",
            torch.randn(16, dtype=torch.bfloat16, generator=gen),
        )
    )
    items.append(("norm.weight", torch.ones(16, dtype=torch.bfloat16)))
    items.append(("norm.bias", torch.zeros(16, dtype=torch.bfloat16)))
    return items


class TestStreamOnlineQuantLoad(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not model_parallel_is_initialized():
            ensure_distributed_env_defaults()
            maybe_init_distributed_environment_and_model_parallel(tp_size=1, sp_size=1)

    def test_mxfp4_restores_nz_once_per_device_transfer(self):
        method = mxfp4_npu.NPUMXFP4DiffusionLinearMethod(NPUMXFP4Config())
        layer = nn.Module()
        layer.prefix = "proj"
        layer.weight = nn.Parameter(
            torch.ones(4, 2, dtype=torch.int8), requires_grad=False
        )
        layer.weight_scale = torch.ones(4, 1)
        layer.weight_dual_scale = torch.ones(1, 4)
        weight = layer.weight
        x = torch.ones(2, 4, dtype=torch.bfloat16)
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
                plain = ReplicatedLinear(
                    16, 16, bias=False, params_dtype=torch.bfloat16
                )
                quantization.process_model_weights_after_loading(plain)
                self._load(_StreamingModel(None), _make_checkpoint())
                detect.assert_not_called()
                self.assertFalse(npu.config.allow_internal_format)

                model = _StreamingModel(_DummyOnlineQuantConfig())
                self._load(model, _make_checkpoint())
                detect.assert_called_once()
                self.assertEqual(npu.config.allow_internal_format, not ascend_950)

    def test_qkv_fusion_and_reverse_mapping(self):
        items = _make_checkpoint()
        shards = dict(items)
        mapping = get_param_names_mapping(_StreamingModel.param_names_mapping)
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

    def _load(self, model, items, **kwargs):
        fsdp_load.load_model_from_full_model_state_dict(
            model,
            iter(items),
            torch.device("cpu"),
            torch.bfloat16,
            stream_online_quant_device=torch.device("cpu"),
            **kwargs,
        )

    def test_streaming_offload_retained_cpu_checkpoint_storage(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "model.safetensors")
            save_file(
                {
                    "norm.weight": torch.arange(16, dtype=torch.float32),
                    "proj.weight": torch.arange(256, dtype=torch.float32).view(16, 16),
                },
                path,
            )
            checkpoint = load_file(path)
            for device, keep, shared in (
                ("npu", False, False),
                ("npu", True, True),
                ("cuda", False, True),
            ):
                with self.subTest(device=device, keep=keep):
                    model = nn.Module()
                    model.param_names_mapping = {}
                    model.norm = nn.LayerNorm(16, bias=False)
                    model.proj = ReplicatedLinear(
                        16, 16, bias=False, params_dtype=torch.float32
                    )
                    fsdp_load.load_model_from_full_model_state_dict(
                        model,
                        iter(checkpoint.items()),
                        torch.device("cpu"),
                        torch.float32,
                        cpu_offload=True,
                        keep_checkpoint_mapping=keep,
                        stream_online_quant_device=Mock(type=device),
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
        model.proj = nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
        items = [("proj.weight", weight), ("proj.weight_scale", torch.tensor([3.0]))]
        with self.assertRaisesRegex(ValueError, "scale-aware"):
            self._load(model, items)
        fsdp_load.load_model_from_full_model_state_dict(
            model,
            iter(items),
            torch.device("cpu"),
            torch.bfloat16,
            param_names_mapping=get_param_names_mapping({}),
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
        model = _StreamingModel(_DummyOnlineQuantConfig())
        mapping = get_param_names_mapping(
            {
                **model.param_names_mapping,
                r"^layers\.0\.attention\.to_q\.lora_A$": (
                    "layers.0.attention.to_qkv.lora_A",
                    0,
                    3,
                ),
            }
        )
        items = _make_checkpoint() + [
            ("layers.0.attention.to_q.lora_A", torch.ones(4, 16))
        ]
        with self.assertRaisesRegex(ValueError, "Incomplete checkpoint slices.*lora_A"):
            self._load(model, items, strict=True, param_names_mapping=mapping)
        model = _StreamingModel(_DummyOnlineQuantConfig())
        self._load(model, items, strict=False, param_names_mapping=mapping)
        self.assertNotIn(
            "layers.0.attention.to_qkv.lora_A", model.reverse_param_names_mapping
        )
        self.assertEqual(model.blocks[0].to_qkv.weight.dtype, torch.int8)

    def test_non_strict_rejects_incomplete_model_qkv(self):
        items = [(k, v) for k, v in _make_checkpoint() if k != "blocks.0.to_v.weight"]
        with self.assertRaisesRegex(ValueError, "Incomplete checkpoint slices.*to_qkv"):
            self._load(_StreamingModel(_DummyOnlineQuantConfig()), items, strict=False)

    def test_non_strict_rejects_duplicate_qkv_slice(self):
        items = _make_checkpoint()
        with self.assertRaisesRegex(ValueError, "Duplicate checkpoint slice"):
            self._load(
                _StreamingModel(_DummyOnlineQuantConfig()),
                [items[0]] + items,
                strict=False,
            )

    def test_rejects_packed_and_split_qkv(self):
        items = _make_checkpoint()
        packed = ("blocks.0.to_qkv.weight", torch.zeros(48, 16, dtype=torch.bfloat16))
        for order in (items + [packed], [packed] + items):
            with self.assertRaisesRegex(ValueError, "Duplicate checkpoint mapping"):
                self._load(_StreamingModel(_DummyOnlineQuantConfig()), order)

    def test_spill_only_retained_fused_weights(self):
        model = _StreamingModel(_DummyOnlineQuantConfig())
        model.blocks[0].to_qkv.quant_method = UnquantizedLinearMethod()
        spill = Mock()
        spill.tensor.side_effect = lambda name, shape, dtype: (
            torch.empty(shape, dtype=dtype),
            False,
        )
        self._load(model, _make_checkpoint(), host_spill=spill)
        names = {call.args[0] for call in spill.tensor.call_args_list}
        self.assertIn("blocks.0.to_qkv.weight", names)
        self.assertNotIn("blocks.1.to_qkv.weight", names)
        self.assertTrue(
            names.issubset({call.args[0] for call in spill.seal.call_args_list})
        )

    def test_mxfp4_generated_scale_is_not_a_checkpoint_input(self):
        with patch(
            "sglang.multimodal_gen.runtime.layers.quantization.mxfp4.is_gfx95_supported",
            return_value=True,
        ):
            method = Mxfp4LinearMethod(Mxfp4Config())
        model = nn.Module()
        model.param_names_mapping = {}
        model.proj = ReplicatedLinear(
            32, 32, bias=False, quant_config=_DummyOnlineQuantConfig()
        )
        model.proj.quant_method = method
        method.create_weights(model.proj, 32, [32], 32, 32, torch.bfloat16)
        self.assertNotIn("proj.weight_scale", model.state_dict())

        def quantize(layer):
            layer.weight_scale = nn.Parameter(torch.tensor([7.0]), requires_grad=False)

        def checkpoint():
            yield "proj.weight", torch.ones(32, 32, dtype=torch.bfloat16)
            self.assertEqual(model.proj.weight_scale.item(), 7)

        with patch.object(
            method, "process_weights_after_loading", side_effect=quantize
        ) as hook:
            self._load(model, checkpoint())
        hook.assert_called_once()
        self.assertEqual(model.proj.weight_scale.item(), 7)

    def test_streaming_quantizes_on_completion_and_preserves_later_meta(self):
        checkpoint = _make_checkpoint()
        events: list[tuple[str, dict]] = []
        observed_snapshots: list[tuple[str, list[bool], list[torch.dtype]]] = []

        original_process = _DummyOnlineMethod.process_weights_after_loading

        def spy_process(method_self, layer: nn.Module) -> None:
            model_ref = model_holder[0]
            meta_flags = [b.proj.weight.is_meta for b in model_ref.blocks]
            dtypes = [b.proj.weight.dtype for b in model_ref.blocks]
            observed_snapshots.append((layer.prefix, meta_flags, dtypes))
            original_process(method_self, layer)

        model_holder: list[_StreamingModel] = []
        original_init = _StreamingModel.__init__

        def capture_init(self_model, quant_config):
            original_init(self_model, quant_config)
            model_holder.append(self_model)

        plan = WeightLoadPlan.for_component(
            checkpoint_load_device=torch.device("cpu"),
            needs_device_weight_postprocess=False,
            component_starts_on_cpu=False,
            stream_online_quant_device=torch.device("cpu"),
        )
        self.assertIsNone(plan.weight_postprocess_device)
        self.assertFalse(plan.defer_cpu_placement)

        with (
            patch.object(fsdp_load.current_platform, "is_mps", return_value=False),
            patch.object(_StreamingModel, "__init__", capture_init),
            patch.object(
                _DummyOnlineMethod, "process_weights_after_loading", spy_process
            ),
        ):
            model = fsdp_load.maybe_load_fsdp_model(
                model_cls=_StreamingModel,
                init_params={"quant_config": _DummyOnlineQuantConfig(events)},
                weight_dir_list=[],
                device=torch.device("cpu"),
                hsdp_replicate_dim=1,
                hsdp_shard_dim=1,
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                weight_load_plan=plan,
                weights_iterator=iter(checkpoint),
            )

        # Every quantized module ran process_weights_after_loading exactly once.
        seen_prefixes = [prefix for prefix, _ in events]
        self.assertEqual(len(seen_prefixes), 6)
        self.assertEqual(len(set(seen_prefixes)), 6)

        # blocks.0.proj waited until its out-of-order bias arrived at the end.
        self.assertEqual(seen_prefixes[-1], "blocks.0.proj")
        for _, info in events:
            self.assertEqual(info["weight_dtype"], torch.bfloat16)
            self.assertFalse(info["bias_is_meta"])

        # When blocks.0.to_qkv quantized, blocks.1 and blocks.2 were still meta!
        qkv0_snapshot = next(
            (meta_flags, dtypes)
            for prefix, meta_flags, dtypes in observed_snapshots
            if prefix == "blocks.0.to_qkv"
        )
        self.assertEqual(qkv0_snapshot[0], [False, True, True])
        # When blocks.0.proj finally got its bias, blocks.1 and blocks.2 were already int8.
        proj0_snapshot = next(
            (meta_flags, dtypes)
            for prefix, meta_flags, dtypes in observed_snapshots
            if prefix == "blocks.0.proj"
        )
        self.assertEqual(proj0_snapshot[0], [False, False, False])
        self.assertEqual(proj0_snapshot[1][1], torch.int8)
        self.assertEqual(proj0_snapshot[1][2], torch.int8)
        self.assertFalse(model.rope_cache.is_meta)

        # Compare state_dict bit-for-bit against non-streaming reference load.
        ref_plan = WeightLoadPlan(checkpoint_load_device=torch.device("cpu"))
        with patch.object(fsdp_load.current_platform, "is_mps", return_value=False):
            reference = fsdp_load.maybe_load_fsdp_model(
                model_cls=_StreamingModel,
                init_params={"quant_config": _DummyOnlineQuantConfig()},
                weight_dir_list=[],
                device=torch.device("cpu"),
                hsdp_replicate_dim=1,
                hsdp_shard_dim=1,
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                weight_load_plan=ref_plan,
                weights_iterator=iter(checkpoint),
            )
        ref_sd = reference.state_dict()
        got_sd = model.state_dict()
        self.assertEqual(set(got_sd.keys()), set(ref_sd.keys()))
        for name, expected in ref_sd.items():
            self.assertEqual(got_sd[name].dtype, expected.dtype)
            torch.testing.assert_close(got_sd[name], expected, rtol=0, atol=0)

    def test_streaming_handles_missing_optional_bias_via_post_load(self):
        # Omit blocks.0.proj.bias so unused_keys synthesizes it after the stream.
        checkpoint = [
            item for item in _make_checkpoint() if item[0] != "blocks.0.proj.bias"
        ]
        events: list[tuple[str, dict]] = []
        plan = WeightLoadPlan.for_component(
            checkpoint_load_device=torch.device("cpu"),
            needs_device_weight_postprocess=False,
            component_starts_on_cpu=False,
            stream_online_quant_device=torch.device("cpu"),
        )
        with patch.object(fsdp_load.current_platform, "is_mps", return_value=False):
            model = fsdp_load.maybe_load_fsdp_model(
                model_cls=_StreamingModel,
                init_params={"quant_config": _DummyOnlineQuantConfig(events)},
                weight_dir_list=[],
                device=torch.device("cpu"),
                hsdp_replicate_dim=1,
                hsdp_shard_dim=1,
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                weight_load_plan=plan,
                weights_iterator=iter(checkpoint),
            )
        self.assertEqual(len(events), 6)
        self.assertEqual(model.blocks[0].proj.weight.dtype, torch.int8)
        self.assertEqual(model.blocks[0].proj.bias.dtype, torch.float32)

    def test_is_streamable_online_quant_config_matrix(self):
        self.assertFalse(is_streamable_online_quant_config(None))
        self.assertTrue(is_streamable_online_quant_config(_DummyOnlineQuantConfig()))
        self.assertTrue(is_streamable_online_quant_config(Fp8Config()))
        self.assertFalse(
            is_streamable_online_quant_config(
                Fp8Config(is_checkpoint_fp8_serialized=True)
            )
        )
        self.assertTrue(is_streamable_online_quant_config(NVFP4OnlineConfig()))
        self.assertTrue(is_streamable_online_quant_config(Mxfp4Config()))
        self.assertFalse(
            is_streamable_online_quant_config(
                Mxfp4Config(is_checkpoint_mxfp4_serialized=True)
            )
        )
        self.assertTrue(is_streamable_online_quant_config(NPUMXFP4Config()))
        self.assertTrue(
            is_streamable_online_quant_config(NPUMXFP4Config(), cpu_offload=True)
        )
        self.assertTrue(
            is_streamable_online_quant_config(Fp8Config(), cpu_offload=True)
        )
        self.assertTrue(
            is_streamable_online_quant_config(
                MixedPrecisionConfig(
                    base_format="fp8",
                    rules=(PrecisionRule(pattern="blocks.0", format="mxfp4"),),
                )
            )
        )
        self.assertFalse(
            is_streamable_online_quant_config(ModelSlimConfig({}, "mxfp8"))
        )

        with patch(
            "sglang.multimodal_gen.runtime.layers.quantization.mxfp8.current_platform.is_mps",
            return_value=False,
        ):
            self.assertTrue(is_streamable_online_quant_config(MXFP8Config()))
            self.assertFalse(
                is_streamable_online_quant_config(
                    MXFP8Config(is_checkpoint_fp8_serialized=True)
                )
            )

        with patch(
            "sglang.multimodal_gen.runtime.layers.quantization.configs.convrot_int8_config._jit_available",
            return_value=False,
        ):
            self.assertTrue(
                is_streamable_online_quant_config(ConvRotInt8Config(backend="auto"))
            )
            self.assertFalse(
                is_streamable_online_quant_config(
                    ConvRotInt8Config(
                        layer_markers={
                            "blocks.0.proj": {
                                "format": "int8_tensorwise",
                                "convrot": True,
                                "convrot_groupsize": 256,
                            }
                        }
                    )
                )
            )

    def test_streaming_cpu_offload_stages_each_completed_module(self):
        checkpoint = _make_checkpoint()
        staged_prefixes: list[str] = []
        plan = WeightLoadPlan.for_component(
            checkpoint_load_device=torch.device("cpu"),
            needs_device_weight_postprocess=True,
            component_starts_on_cpu=True,
            stream_online_quant_device=torch.device("mps"),
        )
        self.assertIsNone(plan.weight_postprocess_device)
        self.assertFalse(plan.defer_cpu_placement)

        from contextlib import contextmanager

        @contextmanager
        def fake_stage(module, process_device):
            self.assertEqual(process_device, torch.device("mps"))
            staged_prefixes.append(module.prefix)
            yield module

        with (
            patch.object(fsdp_load.current_platform, "is_mps", return_value=False),
            patch(
                "sglang.multimodal_gen.runtime.loader.quantization.stage_module_for_post_load",
                fake_stage,
            ),
        ):
            model = fsdp_load.maybe_load_fsdp_model(
                model_cls=_StreamingModel,
                init_params={"quant_config": _DummyOnlineQuantConfig()},
                weight_dir_list=[],
                device=torch.device("mps"),
                hsdp_replicate_dim=1,
                hsdp_shard_dim=1,
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                component_starts_on_cpu=True,
                weight_load_plan=plan,
                weights_iterator=iter(checkpoint),
            )
        self.assertEqual(len(staged_prefixes), 6)
        self.assertEqual(len(set(staged_prefixes)), 6)
        for tensor in (*model.parameters(), *model.buffers()):
            self.assertEqual(tensor.device.type, "cpu")

    def test_streaming_handles_shared_module_aliases_both_paths(self):
        class _SharedAliasModel(nn.Module):
            param_names_mapping: dict[str, tuple[str, int, int]] = {}
            _fsdp_forward_methods: tuple[str, ...] = ()

            def __init__(self, quant_config: QuantizationConfig) -> None:
                super().__init__()
                self.shared_proj = ReplicatedLinear(
                    16,
                    16,
                    bias=True,
                    quant_config=quant_config,
                    prefix="shared_proj",
                )
                self.shared_proj_alias = self.shared_proj
                self.norm = nn.LayerNorm(16)
                self.norm_alias = self.norm

            def post_load_weights(self) -> None:
                pass

        gen = torch.Generator().manual_seed(23)
        proj_w = torch.randn(16, 16, dtype=torch.bfloat16, generator=gen)
        proj_b = torch.randn(16, dtype=torch.bfloat16, generator=gen)
        norm_w = torch.randn(16, dtype=torch.bfloat16, generator=gen)
        norm_b = torch.randn(16, dtype=torch.bfloat16, generator=gen)
        # Deliver alias keys before canonical keys so premature quantization
        # after the first path would be overwritten by the second path.
        checkpoint = [
            ("shared_proj_alias.weight", proj_w + 2),
            ("shared_proj_alias.bias", proj_b + 2),
            ("norm_alias.weight", norm_w + 2),
            ("norm_alias.bias", norm_b + 2),
            ("shared_proj.weight", proj_w.clone()),
            ("shared_proj.bias", proj_b.clone()),
            ("norm.weight", norm_w.clone()),
            ("norm.bias", norm_b.clone()),
        ]
        for order in (checkpoint, checkpoint[::-1]):
            with self.subTest(first=order[0][0]):
                self._check_alias_order(_SharedAliasModel, order)

    def _check_alias_order(self, model_cls, checkpoint):
        events: list[tuple[str, dict]] = []
        plan = WeightLoadPlan.for_component(
            checkpoint_load_device=torch.device("cpu"),
            needs_device_weight_postprocess=False,
            component_starts_on_cpu=False,
            stream_online_quant_device=torch.device("cpu"),
        )
        with patch.object(fsdp_load.current_platform, "is_mps", return_value=False):
            model = fsdp_load.maybe_load_fsdp_model(
                model_cls=model_cls,
                init_params={"quant_config": _DummyOnlineQuantConfig(events)},
                weight_dir_list=[],
                device=torch.device("cpu"),
                hsdp_replicate_dim=1,
                hsdp_shard_dim=1,
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                weight_load_plan=plan,
                weights_iterator=iter(checkpoint),
            )
            reference = fsdp_load.maybe_load_fsdp_model(
                model_cls=model_cls,
                init_params={"quant_config": _DummyOnlineQuantConfig()},
                weight_dir_list=[],
                device=torch.device("cpu"),
                hsdp_replicate_dim=1,
                hsdp_shard_dim=1,
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                weight_load_plan=WeightLoadPlan(
                    checkpoint_load_device=torch.device("cpu")
                ),
                weights_iterator=iter(checkpoint),
            )

        self.assertEqual([prefix for prefix, _ in events], ["shared_proj"])
        self.assertIs(model.shared_proj, model.shared_proj_alias)
        self.assertEqual(model.shared_proj.weight.dtype, torch.int8)
        self.assertEqual(model.shared_proj.bias.dtype, torch.float32)
        ref_sd = reference.state_dict()
        got_sd = model.state_dict()
        self.assertEqual(set(got_sd.keys()), set(ref_sd.keys()))
        for name, expected in ref_sd.items():
            self.assertEqual(got_sd[name].dtype, expected.dtype)
            torch.testing.assert_close(got_sd[name], expected, rtol=0, atol=0)

    def test_streaming_handles_shared_module_single_alias_checkpoint(self):
        class _SharedAliasModel(nn.Module):
            param_names_mapping: dict[str, tuple[str, int, int]] = {}
            _fsdp_forward_methods: tuple[str, ...] = ()

            def __init__(self, quant_config: QuantizationConfig) -> None:
                super().__init__()
                self.shared_proj = ReplicatedLinear(
                    16,
                    16,
                    bias=True,
                    quant_config=quant_config,
                    prefix="shared_proj",
                )
                self.shared_proj_alias = self.shared_proj
                self.norm = nn.LayerNorm(16)
                self.norm_alias = self.norm

            def post_load_weights(self) -> None:
                pass

        gen = torch.Generator().manual_seed(29)
        proj_w = torch.randn(16, 16, dtype=torch.bfloat16, generator=gen)
        norm_w = torch.randn(16, dtype=torch.bfloat16, generator=gen)
        norm_b = torch.randn(16, dtype=torch.bfloat16, generator=gen)
        # Provide only the alias paths (and omit optional bias on both paths).
        checkpoint = [
            ("shared_proj_alias.weight", proj_w.clone()),
            ("norm_alias.weight", norm_w.clone()),
            ("norm_alias.bias", norm_b.clone()),
        ]
        events: list[tuple[str, dict]] = []
        plan = WeightLoadPlan.for_component(
            checkpoint_load_device=torch.device("cpu"),
            needs_device_weight_postprocess=False,
            component_starts_on_cpu=False,
            stream_online_quant_device=torch.device("cpu"),
        )
        with patch.object(fsdp_load.current_platform, "is_mps", return_value=False):
            model = fsdp_load.maybe_load_fsdp_model(
                model_cls=_SharedAliasModel,
                init_params={"quant_config": _DummyOnlineQuantConfig(events)},
                weight_dir_list=[],
                device=torch.device("cpu"),
                hsdp_replicate_dim=1,
                hsdp_shard_dim=1,
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                weight_load_plan=plan,
                weights_iterator=iter(checkpoint),
            )

        self.assertEqual([prefix for prefix, _ in events], ["shared_proj"])
        self.assertFalse(model.shared_proj.weight.is_meta)
        self.assertEqual(model.shared_proj.weight.dtype, torch.int8)
        self.assertEqual(model.shared_proj.bias.dtype, torch.float32)
        torch.testing.assert_close(
            model.shared_proj.bias, torch.zeros(16, dtype=torch.float32), rtol=0, atol=0
        )
        torch.testing.assert_close(model.norm.weight, norm_w, rtol=0, atol=0)
        torch.testing.assert_close(model.norm.bias, norm_b, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
