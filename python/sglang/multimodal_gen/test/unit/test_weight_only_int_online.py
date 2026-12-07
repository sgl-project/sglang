# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for online weight-only int8_wo / int4_wo quantization."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import nn

from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    maybe_init_distributed_environment_and_model_parallel,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.layers.linear import (
    ReplicatedLinear,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization import (
    MIXED_PRECISION_FORMATS,
    ONLINE_QUANTIZATIONS,
    QUANTIZATION_METHODS,
    get_quantization_config,
)
from sglang.multimodal_gen.runtime.layers.quantization.mixed_precision import (
    MixedPrecisionConfig,
    PrecisionRule,
)
from sglang.multimodal_gen.runtime.layers.quantization.weight_only_int import (
    SUPPORTED_WEIGHT_ONLY_GROUP_SIZES,
    Int4WeightOnlyConfig,
    Int8WeightOnlyConfig,
    WeightOnlyIntLinearMethod,
    dequantize_weight_int4_groupwise,
    dequantize_weight_int8_groupwise,
    quantize_weight_int4_groupwise,
    quantize_weight_int8_groupwise,
)
from sglang.multimodal_gen.runtime.loader import fsdp_load
from sglang.multimodal_gen.runtime.loader.component_loaders.text_encoder_loader import (
    _ONLINE_ENCODER_QUANTIZATIONS,
    TextEncoderLoader,
    _configure_encoder_quantization,
)
from sglang.multimodal_gen.runtime.loader.transformer_load_utils import (
    _resolve_quant_config,
    is_streamable_online_quant_config,
)
from sglang.multimodal_gen.runtime.loader.weight_load_plan import WeightLoadPlan
from sglang.multimodal_gen.runtime.models.encoders.base import TextEncoder
from sglang.multimodal_gen.runtime.server_args.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.argparse import FlexibleArgumentParser
from sglang.multimodal_gen.test.single_test_file.component_accuracy.utils import (
    ensure_distributed_env_defaults,
)
from sglang.srt.layers.linear import ReplicatedLinear as SrtReplicatedLinear
from sglang.srt.layers.quantization.unquant import (
    UnquantizedLinearMethod as SrtUnquantizedLinearMethod,
)


def _cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    a_flat = a.float().reshape(-1)
    b_flat = b.float().reshape(-1)
    return float(F.cosine_similarity(a_flat, b_flat, dim=0).item())


class _TinyDummyBlock(nn.Module):
    def __init__(
        self,
        hidden: int,
        quant_config=None,
        prefix: str = "",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.proj = ReplicatedLinear(
            hidden,
            hidden,
            bias=True,
            params_dtype=dtype,
            quant_config=quant_config,
            prefix=f"{prefix}.proj",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.proj(x)
        return out


class _TinyDummyDiT(nn.Module):
    _fsdp_forward_methods = ["forward"]
    param_names_mapping = {}

    def __init__(
        self,
        config=None,
        hf_config=None,
        quant_config=None,
        *,
        edge_in: int = 64,
        hidden: int = 256,
        num_blocks: int = 2,
    ) -> None:
        del config, hf_config
        super().__init__()
        self.img_in = ReplicatedLinear(
            edge_in,
            hidden,
            bias=True,
            params_dtype=torch.bfloat16,
            quant_config=quant_config,
            prefix="img_in",
        )
        self.blocks = nn.ModuleList(
            [
                _TinyDummyBlock(hidden, quant_config=quant_config, prefix=f"blocks.{i}")
                for i in range(num_blocks)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.img_in(x)
        for block in self.blocks:
            h = block(h)
        return h

    def post_load_weights(self) -> None:
        return


class _AllUnalignedDiT(nn.Module):
    _fsdp_forward_methods = ["forward"]
    param_names_mapping = {}

    def __init__(self, config=None, hf_config=None, quant_config=None) -> None:
        del config, hf_config
        super().__init__()
        self.edge = ReplicatedLinear(
            64,
            64,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=quant_config,
            prefix="edge",
        )


def _init_dist() -> None:
    if model_parallel_is_initialized():
        return
    ensure_distributed_env_defaults()
    maybe_init_distributed_environment_and_model_parallel(
        tp_size=1,
        sp_size=1,
        distributed_init_method=None,
    )


class TestWeightOnlyIntQuantDequant(unittest.TestCase):
    def test_quantization_registry_includes_weight_only_methods(self) -> None:
        for method, cls in (
            ("int8_wo", Int8WeightOnlyConfig),
            ("int4_wo", Int4WeightOnlyConfig),
        ):
            self.assertIn(method, QUANTIZATION_METHODS)
            self.assertIn(method, ONLINE_QUANTIZATIONS)
            self.assertIn(method, MIXED_PRECISION_FORMATS)
            self.assertIn(method, _ONLINE_ENCODER_QUANTIZATIONS)
            self.assertIs(get_quantization_config(method), cls)

    def test_quant_dequant_roundtrip_all_group_sizes_and_dtypes(self) -> None:
        gen = torch.Generator().manual_seed(17)
        for dtype in (torch.bfloat16, torch.float16):
            weight = torch.randn(32, 512, generator=gen, dtype=dtype) * 0.25
            for group_size in SUPPORTED_WEIGHT_ONLY_GROUP_SIZES:
                with self.subTest(dtype=dtype, group_size=group_size):
                    q8, s8 = quantize_weight_int8_groupwise(weight, group_size)
                    self.assertEqual(q8.dtype, torch.int8)
                    self.assertEqual(s8.dtype, torch.float32)
                    self.assertEqual(tuple(q8.shape), (32, 512))
                    self.assertEqual(tuple(s8.shape), (32, 512 // group_size))
                    w8 = dequantize_weight_int8_groupwise(q8, s8, group_size, dtype)
                    self.assertEqual(w8.dtype, dtype)
                    self.assertGreater(_cosine_similarity(weight, w8), 0.999)

                    q4, s4 = quantize_weight_int4_groupwise(weight, group_size)
                    self.assertEqual(q4.dtype, torch.uint8)
                    self.assertEqual(s4.dtype, torch.float32)
                    self.assertEqual(tuple(q4.shape), (32, 256))
                    self.assertEqual(tuple(s4.shape), (32, 512 // group_size))
                    w4 = dequantize_weight_int4_groupwise(q4, s4, group_size, dtype)
                    self.assertEqual(w4.dtype, dtype)
                    self.assertGreater(_cosine_similarity(weight, w4), 0.985)

    def test_all_zero_rows_produce_finite_outputs(self) -> None:
        w = torch.zeros((8, 256), dtype=torch.bfloat16)
        w[1] = torch.linspace(-1.0, 1.0, 256, dtype=torch.bfloat16)
        for qfn, dqfn in (
            (quantize_weight_int8_groupwise, dequantize_weight_int8_groupwise),
            (quantize_weight_int4_groupwise, dequantize_weight_int4_groupwise),
        ):
            qw, scale = qfn(w, 128)
            dq = dqfn(qw, scale, 128, torch.bfloat16)
            self.assertTrue(torch.isfinite(scale).all())
            self.assertTrue(torch.isfinite(dq).all())
            torch.testing.assert_close(dq[0], torch.zeros_like(dq[0]))

    def test_linear_method_apply_fp32_bias_idempotent_and_scale_cast_resilience(
        self,
    ) -> None:
        gen = torch.Generator().manual_seed(23)
        for config_cls, expected_dtype in (
            (Int8WeightOnlyConfig, torch.int8),
            (Int4WeightOnlyConfig, torch.uint8),
        ):
            with self.subTest(config_cls=config_cls.__name__):
                cfg = config_cls(group_size=128)
                layer = ReplicatedLinear(
                    256,
                    64,
                    bias=True,
                    params_dtype=torch.bfloat16,
                    quant_config=cfg,
                    prefix="blocks.0.fc",
                )
                self.assertIsInstance(layer.quant_method, WeightOnlyIntLinearMethod)
                with torch.no_grad():
                    w_ref = torch.randn(64, 256, generator=gen, dtype=torch.bfloat16)
                    b_fp32 = torch.randn(64, generator=gen, dtype=torch.float32)
                    layer.weight.data.copy_(w_ref)
                    layer.bias = nn.Parameter(b_fp32, requires_grad=False)

                layer.quant_method.process_weights_after_loading(layer)
                self.assertEqual(layer.weight.dtype, expected_dtype)
                first_weight = layer.weight.detach().clone()
                first_scale = layer.weight_scale.detach().clone()
                # Idempotent: calling again must not double-quantize.
                layer.quant_method.process_weights_after_loading(layer)
                torch.testing.assert_close(layer.weight, first_weight)
                torch.testing.assert_close(layer.weight_scale, first_scale)

                x = torch.randn(3, 256, generator=gen, dtype=torch.bfloat16)
                out = layer.quant_method.apply(layer, x, layer.bias)
                ref_w = (
                    dequantize_weight_int8_groupwise(
                        layer.weight, layer.weight_scale, 128, torch.bfloat16
                    )
                    if expected_dtype == torch.int8
                    else dequantize_weight_int4_groupwise(
                        layer.weight, layer.weight_scale, 128, torch.bfloat16
                    )
                )
                ref_out = F.linear(x, ref_w, layer.bias.to(torch.bfloat16))
                torch.testing.assert_close(out, ref_out, rtol=1e-2, atol=1e-2)

                # Residency transitions can cast parameters to bfloat16; apply must survive.
                layer.to(dtype=torch.bfloat16)
                self.assertEqual(layer.weight_scale.dtype, torch.bfloat16)
                out_cast = layer.quant_method.apply(layer, x, layer.bias)
                self.assertEqual(out_cast.dtype, torch.bfloat16)
                self.assertTrue(torch.isfinite(out_cast).all())

    def test_create_weights_rejects_tp_shard_misalignment_and_fp32(self) -> None:
        cfg = Int4WeightOnlyConfig(group_size=128)
        method = WeightOnlyIntLinearMethod(cfg)
        dummy = SimpleNamespace(prefix="blocks.0.attn.to_out")
        with self.assertRaisesRegex(ValueError, "not divisible by group_size=128"):
            method.create_weights(
                dummy,
                input_size_per_partition=64,
                output_partition_sizes=[128],
                input_size=256,
                output_size=128,
                params_dtype=torch.bfloat16,
            )
        with self.assertRaisesRegex(ValueError, "bfloat16 or float16"):
            method.create_weights(
                dummy,
                input_size_per_partition=128,
                output_partition_sizes=[128],
                input_size=128,
                output_size=128,
                params_dtype=torch.float32,
            )


class TestAlignmentAndStreamingLifecycle(unittest.TestCase):
    def setUp(self) -> None:
        _init_dist()

    def test_edge_layer_fallback_and_zero_quantized_fail_fast(self) -> None:
        cfg = Int4WeightOnlyConfig(group_size=128)
        model = _TinyDummyDiT(quant_config=cfg, edge_in=64, hidden=256, num_blocks=2)
        self.assertIsInstance(model.img_in.quant_method, UnquantizedLinearMethod)
        self.assertIsInstance(
            model.blocks[0].proj.quant_method, WeightOnlyIntLinearMethod
        )
        cfg.validate_has_quantized_layers("TinyDummyDiT")
        self.assertEqual(cfg._skipped_unaligned, [("img_in", 64)])

        cfg_empty = Int4WeightOnlyConfig(group_size=128)
        _AllUnalignedDiT(quant_config=cfg_empty)
        with self.assertRaisesRegex(ValueError, "matched 0 quantizable linear layers"):
            cfg_empty.validate_has_quantized_layers("AllUnalignedDiT")

        # Full loader integration rejects zero-quantized model before shard reads.
        with self.assertRaisesRegex(ValueError, "matched 0 quantizable linear layers"):
            fsdp_load.maybe_load_fsdp_model(
                model_cls=_AllUnalignedDiT,
                init_params={"quant_config": Int4WeightOnlyConfig(group_size=128)},
                weight_dir_list=[],
                device=torch.device("cpu"),
                hsdp_replicate_dim=1,
                hsdp_shard_dim=1,
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                weight_load_plan=WeightLoadPlan(
                    checkpoint_load_device=torch.device("cpu"),
                    stream_online_quant_device=torch.device("cpu"),
                ),
            )

    def test_streaming_maybe_load_fsdp_model_and_offload_and_mixed_precision(
        self,
    ) -> None:
        torch.manual_seed(7)
        ref_state = {
            "img_in.weight": torch.randn(256, 64, dtype=torch.bfloat16) * 0.2,
            "img_in.bias": torch.randn(256, dtype=torch.bfloat16) * 0.1,
            "blocks.0.proj.weight": torch.randn(256, 256, dtype=torch.bfloat16) * 0.2,
            "blocks.0.proj.bias": torch.randn(256, dtype=torch.bfloat16) * 0.1,
            "blocks.1.proj.weight": torch.randn(256, 256, dtype=torch.bfloat16) * 0.2,
            "blocks.1.proj.bias": torch.randn(256, dtype=torch.bfloat16) * 0.1,
        }
        for use_offload in (False, True):
            with self.subTest(use_offload=use_offload):
                qcfg = MixedPrecisionConfig(
                    base_format="int4_wo",
                    rules=(PrecisionRule(pattern="blocks.1", format="int8_wo"),),
                    group_size=128,
                )
                self.assertTrue(is_streamable_online_quant_config(qcfg))
                self.assertTrue(qcfg.supports_quantized_cpu_load)
                with patch.object(
                    fsdp_load.current_platform, "is_mps", return_value=False
                ):
                    model = fsdp_load.maybe_load_fsdp_model(
                        model_cls=_TinyDummyDiT,
                        init_params={"quant_config": qcfg},
                        weight_dir_list=[],
                        device=torch.device("cpu"),
                        hsdp_replicate_dim=1,
                        hsdp_shard_dim=1,
                        param_dtype=torch.bfloat16,
                        reduce_dtype=torch.float32,
                        component_starts_on_cpu=use_offload,
                        weight_load_plan=WeightLoadPlan.for_component(
                            checkpoint_load_device=torch.device("cpu"),
                            needs_device_weight_postprocess=False,
                            component_starts_on_cpu=use_offload,
                            stream_online_quant_device=torch.device("cpu"),
                        ),
                        weights_iterator=iter(
                            [(k, v.clone()) for k, v in ref_state.items()]
                        ),
                    )
                self.assertEqual(model.img_in.weight.dtype, torch.bfloat16)
                self.assertEqual(model.blocks[0].proj.weight.dtype, torch.uint8)
                self.assertEqual(tuple(model.blocks[0].proj.weight.shape), (256, 128))
                self.assertEqual(model.blocks[1].proj.weight.dtype, torch.int8)
                self.assertEqual(tuple(model.blocks[1].proj.weight.shape), (256, 256))

                x = torch.randn(2, 64, dtype=torch.bfloat16)
                out = model(x)
                self.assertEqual(out.dtype, torch.bfloat16)
                self.assertTrue(torch.isfinite(out).all())


class TestNativeEncoderAndServerArgsContract(unittest.TestCase):
    def _server_args(self, **fields):
        with patch.object(ServerArgs, "__post_init__", lambda self: None):
            args = ServerArgs(model_path="test")
        args.pipeline_config = PipelineConfig()
        args.component_precisions = {}
        args.component_quantizations = {}
        args.component_quantization_ignored_layers = {}
        args.component_direct_gpu_weight_loading = {}
        for key, value in fields.items():
            setattr(args, key, value)
        return args

    def test_native_encoder_srt_and_diffusion_linear_and_mps_acceptance(self) -> None:
        cfg = Int4WeightOnlyConfig(group_size=128, ignored_layers=["lm_head"])
        srt_lin = SrtReplicatedLinear(
            256,
            128,
            bias=True,
            params_dtype=torch.bfloat16,
            quant_config=cfg,
            prefix="model.layers.0.mlp.up_proj",
        )
        ignored_srt = SrtReplicatedLinear(
            256,
            128,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=cfg,
            prefix="lm_head",
        )
        self.assertIsInstance(srt_lin.quant_method, WeightOnlyIntLinearMethod)
        self.assertIsInstance(ignored_srt.quant_method, SrtUnquantizedLinearMethod)

        with torch.no_grad():
            srt_lin.weight.data.copy_(torch.randn(128, 256, dtype=torch.bfloat16) * 0.2)
            srt_lin.bias.data.copy_(torch.randn(128, dtype=torch.bfloat16) * 0.1)
        srt_lin.quant_method.process_weights_after_loading(srt_lin)
        self.assertEqual(srt_lin.weight.dtype, torch.uint8)
        out, _ = srt_lin(torch.randn(2, 256, dtype=torch.bfloat16))
        self.assertTrue(torch.isfinite(out).all())

        # _configure_encoder_quantization passes group_size
        model_cfg = SimpleNamespace(quant_config=None)
        with patch(
            "sglang.multimodal_gen.runtime.loader.component_loaders."
            "text_encoder_loader.get_quant_config",
            return_value=None,
        ):
            _configure_encoder_quantization(
                model_cfg,
                TextEncoder,
                {},
                "/model/text_encoder",
                "/model/text_encoder",
                "text_encoder",
                explicit_quantization="int8_wo",
                ignored_layers=["embed_tokens"],
                group_size=64,
            )
        self.assertIsInstance(model_cfg.quant_config, Int8WeightOnlyConfig)
        self.assertEqual(model_cfg.quant_config.group_size, 64)
        self.assertEqual(model_cfg.quant_config.ignored_layers, ["embed_tokens"])

        # TextEncoderLoader.load_model permits Int4WeightOnlyConfig on MPS and rejects fp32
        loader = TextEncoderLoader()
        enc_cfg = SimpleNamespace(
            quant_config=Int4WeightOnlyConfig(group_size=128),
            arch_config=SimpleNamespace(architectures=[]),
            parallel_folding_mode=None,
        )
        fake_server_args = SimpleNamespace(
            should_start_component_on_cpu=lambda _name: False,
            pipeline_config=SimpleNamespace(),
        )
        with (
            patch(
                "sglang.multimodal_gen.runtime.loader.component_loaders."
                "text_encoder_loader.current_platform.is_mps",
                return_value=True,
            ),
            patch(
                "sglang.multimodal_gen.runtime.loader.component_loaders."
                "text_encoder_loader.get_local_torch_device",
                return_value=torch.device("cpu"),
            ),
        ):
            with self.assertRaisesRegex(ValueError, "activation dtype"):
                loader.load_model(
                    "/model/text_encoder",
                    enc_cfg,
                    fake_server_args,
                    dtype="fp32",
                )
            with patch(
                "sglang.multimodal_gen.runtime.loader.component_loaders."
                "text_encoder_loader.ModelRegistry.resolve_model_cls",
                side_effect=RuntimeError("reached_model_resolution"),
            ):
                with self.assertRaisesRegex(RuntimeError, "reached_model_resolution"):
                    loader.load_model(
                        "/model/text_encoder",
                        enc_cfg,
                        fake_server_args,
                        dtype="bf16",
                    )

    def test_transformer_load_utils_passes_group_size_and_rejects_prequantized(
        self,
    ) -> None:
        server_args = self._server_args(
            quantization="int4_wo",
            quantization_group_size=64,
            quantization_ignored_layers=["img_in"],
            transformer_weights_path=None,
        )
        qcfg = _resolve_quant_config(
            hf_config={},
            server_args=server_args,
            safetensors_list=[],
            component_model_path="/nonexistent",
            arch_config=PipelineConfig().dit_config.arch_config,
        )
        self.assertIsInstance(qcfg, Int4WeightOnlyConfig)
        self.assertEqual(qcfg.group_size, 64)
        self.assertEqual(qcfg.ignored_layers, ["img_in"])

        with patch(
            "sglang.multimodal_gen.runtime.loader.transformer_load_utils.get_quant_config",
            return_value=SimpleNamespace(get_name=lambda: "modelslim"),
        ):
            with self.assertRaisesRegex(ValueError, "already quantized"):
                _resolve_quant_config(
                    hf_config={},
                    server_args=server_args,
                    safetensors_list=[],
                    component_model_path="/nonexistent",
                    arch_config=PipelineConfig().dit_config.arch_config,
                )

    def test_cli_flag_and_startup_capability_contract(self) -> None:
        parser = FlexibleArgumentParser()
        ServerArgs.add_cli_args(parser)
        parsed = parser.parse_args(
            [
                "--model-path",
                "dummy",
                "--quantization",
                "int4_wo",
                "--quantization-group-size",
                "64",
            ]
        )
        self.assertEqual(parsed.quantization, "int4_wo")
        self.assertEqual(parsed.quantization_group_size, 64)

        for gs in SUPPORTED_WEIGHT_ONLY_GROUP_SIZES:
            args = self._server_args(
                quantization="int8_wo",
                quantization_group_size=gs,
            )
            args._validate_quantization()

        for bad_gs in (0, 16, 100, -128):
            args = self._server_args(
                quantization="int8_wo",
                quantization_group_size=bad_gs,
            )
            with self.assertRaises(ValueError):
                args._validate_quantization()

        with self.assertRaisesRegex(ValueError, "--quantization-group-size"):
            self._server_args(
                quantization="fp8", quantization_group_size=128
            )._validate_quantization()

        with self.assertRaisesRegex(ValueError, "--quantization-group-size"):
            self._server_args(
                quantization=None, quantization_group_size=128
            )._validate_quantization()

        # Reject fp32 on DiT and TextEncoder
        bad_dit_precision = self._server_args(
            quantization="int4_wo",
            component_precisions={"dit": "fp32"},
        )
        with self.assertRaisesRegex(ValueError, "does not support dit precision"):
            bad_dit_precision._validate_quantization()

        bad_enc_precision = self._server_args(
            component_quantizations={"text_encoder": "int4_wo"},
        )
        with self.assertRaisesRegex(ValueError, "does not support fp32 precision"):
            bad_enc_precision._validate_quantization()

        # Valid TextEncoder when bf16 is configured
        ok_enc = self._server_args(
            component_quantizations={"text_encoder": "int4_wo"},
            component_precisions={"text_encoder": "bf16"},
        )
        ok_enc._validate_quantization()

        # Reject FSDP and direct GPU weight loading
        fsdp_args = self._server_args(
            quantization="int8_wo",
            use_fsdp_inference=True,
        )
        with self.assertRaisesRegex(ValueError, "FSDP"):
            fsdp_args._validate_quantization()

        direct_args = self._server_args(
            quantization="int4_wo",
            direct_gpu_weight_loading=True,
        )
        with self.assertRaisesRegex(ValueError, "--direct-gpu-weight-loading"):
            direct_args._validate_quantization()

        # Reject unsupported platform
        with patch(
            "sglang.multimodal_gen.runtime.layers.quantization."
            "weight_only_int.current_platform"
        ) as mock_platform:
            mock_platform.is_mps.return_value = False
            mock_platform.is_cuda.return_value = False
            mock_platform.is_cpu.return_value = False
            with self.assertRaisesRegex(ValueError, "MPS, CUDA, and CPU"):
                self._server_args(quantization="int8_wo")._validate_quantization()


if __name__ == "__main__":
    unittest.main()
