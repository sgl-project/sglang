"""
Unit tests for ModelOptModelLoader class.

This test module verifies the functionality of ModelOptModelLoader, which
applies NVIDIA Model Optimizer quantization to models during loading.
"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.configs.model_config import ModelConfig, ModelImpl
from sglang.srt.layers.linear import (
    LinearBase,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
)
from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.quantization.fp8 import (
    Fp8Config,
    Fp8LinearMethod,
    Fp8MoEMethod,
)
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptFp4Config,
    ModelOptFp4LinearMethod,
    ModelOptFp8Config,
    ModelOptFp8LinearMethod,
    ModelOptMixedPrecisionConfig,
    ModelOptNvFp4A16LinearMethod,
)
from sglang.srt.layers.quantization.nvfp4_online import (
    ModelOptNvFp4OnlineFusedMoEMethod,
)
from sglang.srt.model_loader.auto_loader import WeightsMapper
from sglang.srt.model_loader.loader import (
    DefaultModelLoader,
    ModelOptModelLoader,
    built_quant_config,
    get_model_loader,
)
from sglang.srt.model_loader.weight_utils import (
    _modelopt_quant_section,
    get_quant_config,
)
from sglang.srt.models.llama import LlamaForCausalLM
from sglang.srt.models.minimax_m3 import MiniMaxM3SparseForCausalLM
from sglang.srt.models.mistral import Mistral3ForConditionalGeneration
from sglang.srt.models.muse_glimmer import MuseGlimmerForConditionalGeneration
from sglang.srt.models.nano_nemotron_vl import NemotronH_Omni_Reasoning_V3
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

# Note: PYTHONPATH=python should be set when running tests

register_cuda_ci(est_time=13, stage="base-b", runner_config="1-gpu-small")


class TestModelOptModelLoader(CustomTestCase):
    """Test cases for ModelOptModelLoader functionality."""

    def setUp(self):
        """Set up test fixtures."""
        # Mock distributed functionality to avoid initialization errors
        self.mock_tp_rank = patch(
            "sglang.srt.distributed.parallel_state.get_tensor_model_parallel_rank",
            return_value=0,
        )
        self.mock_tp_rank.start()

        self.mock_rank0_log = patch("sglang.srt.model_loader.loader.rank0_log")
        self.mock_rank0_log.start()

        # Mock logger to avoid issues
        self.mock_logger = patch("sglang.srt.model_loader.loader.logger")
        self.mock_logger.start()

        # Mock all distributed functions that might be called
        self.mock_get_tp_group = patch("sglang.srt.distributed.parallel_state._TP")
        self.mock_get_tp_group.start()

        # Mock model parallel initialization check
        self.mock_mp_is_initialized = patch(
            "sglang.srt.distributed.parallel_state.model_parallel_is_initialized",
            return_value=True,
        )
        self.mock_mp_is_initialized.start()

        self.model_path = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

    def tearDown(self):
        """Clean up test fixtures."""
        # Stop mocks
        self.mock_tp_rank.stop()
        self.mock_rank0_log.stop()
        self.mock_logger.stop()
        self.mock_get_tp_group.stop()
        self.mock_mp_is_initialized.stop()

    def test_unified_quantization_flag_support(self):
        """Test that ModelOptModelLoader supports unified quantization flags."""
        # Test modelopt_fp8
        config_fp8 = ModelConfig(
            model_path=self.model_path, quantization="modelopt_fp8"
        )
        self.assertEqual(config_fp8._get_modelopt_quant_type(), "fp8")

        # Test modelopt_fp4
        config_fp4 = ModelConfig(
            model_path=self.model_path, quantization="modelopt_fp4"
        )
        self.assertEqual(config_fp4._get_modelopt_quant_type(), "nvfp4")

        # Test auto-detection
        config_auto = ModelConfig(model_path=self.model_path, quantization="modelopt")
        # Should default to fp8 when no config is detected
        self.assertEqual(config_auto._get_modelopt_quant_type(), "fp8")

    def test_quantize_and_serve_config_validation(self):
        """Test that quantize_and_serve is properly disabled."""
        # Test that quantize-and-serve mode raises NotImplementedError
        with self.assertRaises(NotImplementedError) as context:
            ModelConfig(
                model_path="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                quantization="modelopt_fp8",
                quantize_and_serve=True,
            )

        # Verify the error message contains helpful instructions
        error_msg = str(context.exception)
        self.assertIn("disabled due to compatibility issues", error_msg)
        self.assertIn("separate quantize-then-deploy workflow", error_msg)

        # Test invalid configuration - no quantization
        with self.assertRaises(ValueError) as context:
            ModelConfig(
                model_path="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                quantize_and_serve=True,
            )
        self.assertIn("requires ModelOpt quantization", str(context.exception))


class TestParseQuantHfConfig(CustomTestCase):
    """Tests for _parse_quant_hf_config and _parse_modelopt_quant_config.

    Regression tests for the fix where quant_method='modelopt' ignoring quant_algo.
    """

    # (quant_config_input, expected_quant_method)
    _MODELOPT_CASES = [
        ({"quant_method": "modelopt", "quant_algo": "FP8"}, "modelopt_fp8"),
        ({"quant_method": "modelopt", "quant_algo": "FP4"}, "modelopt_fp4"),
        ({"quant_method": "modelopt", "quant_algo": "NVFP4"}, "modelopt_fp4"),
        ({"quant_algo": "NVFP4_AWQ"}, "modelopt_fp4"),
        ({"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"}, "w4afp8"),
        ({"quant_algo": "FP8"}, "modelopt_fp8"),
        ({"quant_algo": "MXFP8"}, "mxfp8"),
        ({"quant_algo": "FP4"}, "modelopt_fp4"),
        ({"quant_algo": "MIXED_PRECISION"}, "w4afp8"),
        ({"quant_method": "modelopt"}, "modelopt"),
    ]

    def setUp(self):
        """Set up a real ModelConfig using TinyLlama (already used elsewhere)."""
        self.mock_tp_rank = patch(
            "sglang.srt.distributed.parallel_state.get_tensor_model_parallel_rank",
            return_value=0,
        )
        self.mock_tp_rank.start()

        self.mock_mp_is_initialized = patch(
            "sglang.srt.distributed.parallel_state.model_parallel_is_initialized",
            return_value=True,
        )
        self.mock_mp_is_initialized.start()

        self.model_config = ModelConfig(
            model_path="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        )

    def tearDown(self):
        self.mock_tp_rank.stop()
        self.mock_mp_is_initialized.stop()

    def test_modelopt_quant_parsing(self):
        """Modelopt quant configs must resolve to the correct quant_method."""
        for quant_cfg_input, expected in self._MODELOPT_CASES:
            with self.subTest(quant_cfg=quant_cfg_input):
                self.model_config.hf_config.quantization_config = dict(quant_cfg_input)
                result = self.model_config._parse_quant_hf_config()
                self.assertEqual(result["quant_method"], expected)

    def test_awq_flat_config_defaults_group_size(self):
        """NVFP4_AWQ flat config.json omits group_size; from_config must default it to 16."""
        cfg = ModelOptFp4Config.from_config(
            {
                "quant_algo": "NVFP4_AWQ",
                "ignore": ["lm_head"],
                "quant_method": "modelopt",
            }
        )
        self.assertEqual(cfg.group_size, 16)
        self.assertTrue(cfg.is_awq)

    def test_modelopt_mxfp8_config(self):
        """ModelOpt MXFP8 metadata must select block scales and retain FP8 KV policy."""
        model_config = ModelConfig.__new__(ModelConfig)
        for kv_cache_config in (
            {"kv_cache_quant_algo": "FP8"},
            {"kv_cache_scheme": {"type": "float", "num_bits": 8}},
        ):
            with self.subTest(kv_cache_config=kv_cache_config):
                result = model_config._parse_modelopt_quant_config(
                    {
                        "quantization": {
                            "quant_algo": "MXFP8",
                            "group_size": 32,
                            "exclude_modules": ["lm_head"],
                            **kv_cache_config,
                        }
                    }
                )
                self.assertEqual(result["quant_method"], "mxfp8")
                self.assertEqual(result["scale_fmt"], "ue8m0")

                quant_config = Fp8Config.from_config(result)
                self.assertEqual(quant_config.get_name(), "mxfp8")
                self.assertEqual(quant_config.activation_scheme, "dynamic")
                self.assertEqual(quant_config.weight_block_size, [1, 32])
                self.assertIn("lm_head", quant_config.ignored_layers)
                self.assertEqual(quant_config.kv_cache_quant_algo, "FP8")

        nested_result = model_config._parse_modelopt_quant_config(
            {
                "quantization": {
                    "quantization": {
                        "quant_algo": "MXFP8",
                        "group_size": 32,
                        "exclude_modules": ["lm_head"],
                    }
                }
            }
        )
        self.assertEqual(nested_result["quant_method"], "mxfp8")
        self.assertEqual(nested_result["scale_fmt"], "ue8m0")
        self.assertIn("lm_head", nested_result["modules_to_not_convert"])

    def test_modelopt_mxfp8_override(self):
        """Generic ModelOpt selection must not route MXFP8 to scalar FP8."""
        self.assertEqual(
            ModelOptFp8Config.override_quantization_method(
                {"quant_algo": "MXFP8"}, "modelopt"
            ),
            "mxfp8",
        )

    def test_modelopt_mxfp8_weight_loading(self):
        """ModelOpt MXFP8 block scales must reach native scale parameters."""
        weight = torch.empty(1)
        weights = [
            ("model.q_proj.weight_scale", weight),
            ("model.q_proj.input_weight_scale", weight),
            ("model.q_proj.weight_scale_inv", weight),
        ]

        def load_names(quant_config):
            model = nn.Module()
            model.quant_config = quant_config
            loaded_names = []
            model.load_weights = lambda weights: loaded_names.extend(
                name for name, _ in weights
            )
            with patch(
                "sglang.srt.model_loader.loader.is_cuda_alike", return_value=False
            ):
                DefaultModelLoader.load_weights_and_postprocess(
                    model, iter(weights), torch.device("cpu")
                )
            return loaded_names

        mxfp8_config = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[1, 32],
            use_mxfp8=True,
        )
        self.assertEqual(
            load_names(mxfp8_config),
            [
                "model.q_proj.weight_scale_inv",
                "model.q_proj.input_weight_scale",
                "model.q_proj.weight_scale_inv",
            ],
        )
        self.assertEqual(
            load_names(Fp8Config(is_checkpoint_fp8_serialized=True)),
            [
                "model.q_proj.weight_scale",
                "model.q_proj.input_weight_scale",
                "model.q_proj.weight_scale_inv",
            ],
        )

    def test_non_modelopt_quant_method_unchanged(self):
        """Non-modelopt quant_method (e.g. 'gptq') must NOT enter the modelopt path."""
        self.model_config.hf_config.quantization_config = {
            "quant_method": "gptq",
            "bits": 4,
        }
        result = self.model_config._parse_quant_hf_config()
        self.assertEqual(result["quant_method"], "gptq")
        self.assertNotIn("quant_algo", result)

    def test_inherited_draft_modelopt_fp4_accepts_fp8_checkpoint(self):
        # ServerArgs has already copied the target's modelopt_fp4 request to the
        # draft. Compatible FP8 metadata must not replace it with plain fp8.
        self.model_config.quantization = "modelopt_fp4"
        self.model_config.is_draft_model = True
        self.model_config.is_draft_quantization_explicit = False
        with (
            patch.object(
                self.model_config,
                "_parse_quant_hf_config",
                return_value={"quant_method": "fp8"},
            ),
            patch.object(
                self.model_config,
                "_find_quant_modelslim_config",
                return_value=None,
            ),
        ):
            self.model_config._verify_quantization()

        # Keeping modelopt_fp4 selects online FP8-to-NVFP4 conversion for
        # eligible MoE experts; this test stops at quantization-method routing.
        self.assertEqual(self.model_config.quantization, "modelopt_fp4")


class TestModelOptFp4LoaderSelection(CustomTestCase):
    def test_draft_modelopt_fp4_uses_checkpoint_exclusions(self):
        cases = (
            # Excluded MTP experts are unpacked, so an explicit draft request
            # replaces the serialized config with online weight quantization.
            ("explicit embedded draft", True, ["mtp.layers.0*"], False),
            # MTP experts present in the serialized checkpoint stay serialized.
            ("explicit serialized draft", True, [], True),
            # Inherited target quantization does not override draft exclusions.
            ("inherited embedded draft", False, ["mtp.layers.0*"], True),
        )
        for name, is_explicit, ignored_layers, is_serialized in cases:
            with self.subTest(name=name):
                model_config = SimpleNamespace(
                    model_path="target-model",
                    quantization="modelopt_fp4",
                    is_draft_model=True,
                    is_draft_quantization_explicit=is_explicit,
                    hf_config=PretrainedConfig(
                        quantization_config={
                            "quant_algo": "NVFP4",
                            "group_size": 16,
                            "ignore": ignored_layers,
                        }
                    ),
                )

                config = get_quant_config(model_config, LoadConfig(), {})

                self.assertEqual(config.get_name(), "modelopt_fp4")
                self.assertEqual(config.is_checkpoint_nvfp4_serialized, is_serialized)

    def test_unquantized_modelopt_fp4_preserves_modelopt_workflows(self):
        model_config = SimpleNamespace(
            quantization="modelopt_fp4",
            hf_config=PretrainedConfig(),
            _is_already_quantized=lambda: False,
        )

        # Online conversion runs through the regular per-layer weight loaders.
        online_loader = get_model_loader(LoadConfig(), model_config)
        self.assertIsInstance(online_loader, DefaultModelLoader)
        self.assertNotIsInstance(online_loader, ModelOptModelLoader)

        # Explicit ModelOpt checkpoint/export workflows still need its loader.
        for option in (
            "modelopt_checkpoint_restore_path",
            "modelopt_checkpoint_save_path",
            "modelopt_export_path",
        ):
            with self.subTest(option=option):
                loader = get_model_loader(
                    LoadConfig(**{option: "/tmp/modelopt"}), model_config
                )
                self.assertIsInstance(loader, ModelOptModelLoader)


class TestModelOptMixedPrecisionConfig(CustomTestCase):
    def test_decision_fused_projections_keep_checkpoint_quantization(self):
        """Split checkpoint layers must not create BF16 fused runtime weights."""
        layers = {}
        for index, (qkv, mlp) in enumerate((("FP8", "NVFP4"), ("NVFP4", "FP8"))):
            for area, projections, algorithm in (
                ("self_attn", ("q_proj", "k_proj", "v_proj"), qkv),
                ("mlp", ("gate_proj", "up_proj"), mlp),
            ):
                for projection in projections:
                    layers[f"encoder.layers.{index}.{area}.{projection}"] = {
                        "quant_algo": algorithm,
                        "group_size": 16,
                    }
        config = SimpleNamespace(
            hf_config=PretrainedConfig(
                architectures=["NemotronForDecision"],
                quantization_config={
                    "quant_method": "modelopt_mixed",
                    "quant_algo": "MIXED_PRECISION",
                    "kv_cache_quant_algo": None,
                    "quantized_layers": layers,
                    "ignore": ["diffusion_head", "encoder.embed_tokens"],
                },
            ),
            quantization="modelopt_mixed",
            model_impl=ModelImpl.SGLANG,
            dtype=torch.bfloat16,
            is_draft_model=False,
        )
        quant_config = built_quant_config(config, LoadConfig())
        for index, (qkv_dtype, mlp_dtype) in enumerate(
            ((torch.float8_e4m3fn, torch.uint8), (torch.uint8, torch.float8_e4m3fn))
        ):
            with self.subTest(layer=index):
                qkv = QKVParallelLinear(
                    hidden_size=16,
                    head_size=8,
                    total_num_heads=2,
                    total_num_kv_heads=2,
                    bias=False,
                    parallel_group="replicated",
                    quant_config=quant_config,
                    params_dtype=torch.bfloat16,
                    prefix=f"model.layers.{index}.self_attn.qkv_proj",
                )
                mlp = MergedColumnParallelLinear(
                    input_size=16,
                    output_sizes=[16, 16],
                    bias=False,
                    parallel_group="replicated",
                    quant_config=quant_config,
                    params_dtype=torch.bfloat16,
                    prefix=f"model.layers.{index}.mlp.gate_up_proj",
                )
                self.assertEqual(qkv.weight.dtype, qkv_dtype)
                self.assertEqual(mlp.weight.dtype, mlp_dtype)
                self.assertEqual(
                    qkv.weight.shape, (48, 8 if qkv_dtype == torch.uint8 else 16)
                )
                self.assertEqual(
                    mlp.weight.shape, (32, 8 if mlp_dtype == torch.uint8 else 16)
                )

    def test_nemotron_h_omni_resolves_fused_qkv_from_split_layers(self):
        quant_config = ModelOptMixedPrecisionConfig.from_config(
            {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    f"language_model.model.layers.7.mixer.{projection}": {
                        "quant_algo": "FP8"
                    }
                    for projection in ("q_proj", "k_proj", "v_proj")
                },
                "packed_modules_mapping": (
                    NemotronH_Omni_Reasoning_V3.packed_modules_mapping
                ),
            }
        )

        self.assertEqual(
            quant_config._resolve_quant_algo(
                "language_model.model.layers.7.mixer.qkv_proj"
            ),
            "FP8",
        )

    def test_llama_family_mixed_precision_resolves_fused_projections(self):
        # nvidia/Mistral-Medium-3.5-128B-NVFP4 lists q/k/v and gate/up per layer
        # (FP8 attention; FP8 MLPs in layers 0-3, NVFP4 from layer 4) while
        # SGLang builds qkv_proj and gate_up_proj.
        def layers(base):
            out = {}
            for i, mlp_algo in ((0, "FP8"), (4, "NVFP4")):
                for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    out[f"{base}.layers.{i}.self_attn.{proj}"] = {"quant_algo": "FP8"}
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    out[f"{base}.layers.{i}.mlp.{proj}"] = {"quant_algo": mlp_algo}
            return out

        linear = ReplicatedLinear(16, 16)
        for model_cls, base, runtime in (
            (
                Mistral3ForConditionalGeneration,
                "model.language_model",
                "language_model.model",
            ),
            (LlamaForCausalLM, "model", "model"),
        ):
            quant_config = ModelOptMixedPrecisionConfig.from_config(
                {
                    "quant_algo": "MIXED_PRECISION",
                    "quantized_layers": layers(base),
                    # as _get_quantization_config reads it
                    "packed_modules_mapping": getattr(
                        model_cls, "packed_modules_mapping", {}
                    ),
                }
            )
            for prefix, method in (
                (f"{runtime}.layers.0.self_attn.qkv_proj", ModelOptFp8LinearMethod),
                (f"{runtime}.layers.0.mlp.gate_up_proj", ModelOptFp8LinearMethod),
                (f"{runtime}.layers.4.self_attn.qkv_proj", ModelOptFp8LinearMethod),
                (f"{runtime}.layers.4.mlp.gate_up_proj", ModelOptFp4LinearMethod),
                (f"{runtime}.layers.4.mlp.down_proj", ModelOptFp4LinearMethod),
            ):
                with self.subTest(model=model_cls.__name__, prefix=prefix):
                    self.assertIsInstance(
                        quant_config.get_quant_method(linear, prefix), method
                    )

    def test_fp8_pb_wo_dispatches_to_native_block_fp8(self):
        quant_config = ModelOptMixedPrecisionConfig.from_config(
            {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "model.layers.0.self_attn.q_proj": {"quant_algo": "FP8_PB_WO"},
                },
                "packed_modules_mapping": {},
            }
        )

        # Type dispatch only needs a LinearBase instance; skip GPU weight setup.
        linear = ReplicatedLinear.__new__(ReplicatedLinear)
        method = quant_config.get_quant_method(
            linear, "model.layers.0.self_attn.q_proj"
        )

        self.assertIsInstance(method, Fp8LinearMethod)
        self.assertEqual(method.quant_config.weight_block_size, [128, 128])
        self.assertTrue(method.quant_config.is_checkpoint_fp8_serialized)
        self.assertEqual(method.quant_config.activation_scheme, "dynamic")

    def test_mxfp8_layers_convert_to_block_fp8_off_blackwell(self):
        config = {
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "model.layers.0.mlp.down_proj": {"quant_algo": "MXFP8"}
            },
            "packed_modules_mapping": {},
        }
        mq = "sglang.srt.layers.quantization.modelopt_quant"
        for blackwell, sm100 in ((False, False), (True, False), (True, True)):
            with (
                self.subTest(blackwell=blackwell, sm100=sm100),
                patch(f"{mq}.is_cuda", return_value=True),
                patch(
                    f"{mq}.get_platform",
                    return_value=SimpleNamespace(
                        is_blackwell=blackwell, is_sm100=sm100
                    ),
                ),
            ):
                quant_config = ModelOptMixedPrecisionConfig.from_config(config)
                linear = ReplicatedLinear.__new__(ReplicatedLinear)
                method = quant_config.get_quant_method(
                    linear, "model.layers.0.mlp.down_proj"
                )
                self.assertIsInstance(method, Fp8LinearMethod)
                self.assertEqual(method.convert_mxfp8_to_block, not blackwell)
                moe_config = quant_config.mxfp8_config
                self.assertEqual(bool(moe_config.convert_mxfp8_to_block_fp8), not sm100)

    def _block_fp8_moe_method(self, algo, group_size=128):
        quant_config = ModelOptMixedPrecisionConfig.from_config(
            {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "mtp.layers.0.mlp.experts": {
                        "quant_algo": algo,
                        "group_size": group_size,
                    },
                },
                "packed_modules_mapping": {},
            }
        )
        # Type dispatch only needs a FusedMoE instance; skip GPU weight setup.
        layer = FusedMoE.__new__(FusedMoE)
        return quant_config.get_quant_method(layer, "mtp.layers.0.mlp.experts")

    def test_block_fp8_moe_dispatches_under_both_algo_names(self):
        for algo in ("FP8_PB_WO", "FP8_BLOCK_SCALES"):
            with self.subTest(algo=algo):
                method = self._block_fp8_moe_method(algo)
                self.assertIsInstance(method, Fp8MoEMethod)
                self.assertEqual(method.quant_config.weight_block_size, [128, 128])
                self.assertEqual(method.quant_config.activation_scheme, "dynamic")
                self.assertTrue(method.quant_config.is_checkpoint_fp8_serialized)

    def test_block_fp8_block_size_follows_checkpoint_group_size(self):
        method = self._block_fp8_moe_method("FP8_BLOCK_SCALES", group_size=64)
        self.assertEqual(method.quant_config.weight_block_size, [64, 64])

    def test_block_fp8_conflicting_group_sizes_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "one group_size"):
            ModelOptMixedPrecisionConfig.from_config(
                {
                    "quant_algo": "MIXED_PRECISION",
                    "quantized_layers": {
                        "mtp.layers.0.mlp.experts": {
                            "quant_algo": "FP8_BLOCK_SCALES",
                            "group_size": 128,
                        },
                        "model.layers.0.self_attn.q_proj": {
                            "quant_algo": "FP8_PB_WO",
                            "group_size": 64,
                        },
                    },
                    "packed_modules_mapping": {},
                }
            )

    def _draft_mixed_quant_config(self, *, is_explicit, draft_quantization):
        model_config = SimpleNamespace(
            quantization="modelopt_mixed",
            hf_config=PretrainedConfig(
                quantization_config={
                    "quant_method": "modelopt_mixed",
                    "quant_algo": "MIXED_PRECISION",
                    "kv_cache_quant_algo": None,
                    "exclude_modules": [],
                    "quantized_layers": {
                        "model.language_model.layers.0.mlp.experts": {
                            "quant_algo": "NVFP4",
                            "group_size": 16,
                        },
                        "mtp.layers.0.mlp.experts": {
                            "quant_algo": "FP8_BLOCK_SCALES",
                            "group_size": 128,
                        },
                    },
                }
            ),
            model_path="target-model",
            revision=None,
            is_draft_model=True,
            is_draft_quantization_explicit=is_explicit,
        )
        spec = SimpleNamespace(speculative_draft_model_quantization=draft_quantization)
        with patch("sglang.srt.model_loader.weight_utils.get_spec", return_value=spec):
            return get_quant_config(model_config, LoadConfig(), {})

    def test_explicit_modelopt_fp4_draft_converts_block_fp8_experts(self):
        quant_config = self._draft_mixed_quant_config(
            is_explicit=True, draft_quantization="modelopt_fp4"
        )
        online_config = quant_config.block_fp8_moe_online_config
        self.assertEqual(online_config.get_name(), "modelopt_fp4")
        self.assertTrue(online_config.is_checkpoint_fp8_serialized)
        self.assertEqual(online_config.weight_block_size, [128, 128])
        self.assertFalse(online_config.use_per_token_activation)

        # Type dispatch only; the NVFP4 MoE method needs a Blackwell runtime.
        layer = FusedMoE.__new__(FusedMoE)
        with patch.object(
            ModelOptNvFp4OnlineFusedMoEMethod, "__init__", return_value=None
        ):
            method = quant_config.get_quant_method(layer, "mtp.layers.0.mlp.experts")
        self.assertIsInstance(method, ModelOptNvFp4OnlineFusedMoEMethod)

    def test_other_draft_requests_keep_native_block_fp8_experts(self):
        cases = (
            ("inherited target quantization", False, "modelopt_fp4"),
            ("explicit other quantization", True, "fp8"),
        )
        for name, is_explicit, draft_quantization in cases:
            with self.subTest(name=name):
                quant_config = self._draft_mixed_quant_config(
                    is_explicit=is_explicit, draft_quantization=draft_quantization
                )
                self.assertIsNone(quant_config.block_fp8_moe_online_config)
                layer = FusedMoE.__new__(FusedMoE)
                method = quant_config.get_quant_method(
                    layer, "mtp.layers.0.mlp.experts"
                )
                self.assertIsInstance(method, Fp8MoEMethod)

    def test_inline_mixed_config_without_kv_quantization_or_sidecar(self):
        """Load mixed weights when the export leaves the KV cache unquantized."""
        layer_map = {
            "encoder.layers.0.self_attn.q_proj": {"quant_algo": "FP8"},
            "encoder.layers.0.mlp.gate_proj": {"quant_algo": "NVFP4", "group_size": 16},
        }
        packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
        with tempfile.TemporaryDirectory() as model_path:
            model_config = SimpleNamespace(
                quantization="modelopt_mixed",
                hf_config=PretrainedConfig(
                    quantization_config={
                        "quant_method": "modelopt",
                        "quant_algo": "MIXED_PRECISION",
                        "quantized_layers": layer_map,
                    },
                ),
                model_path=model_path,
                revision=None,
                is_draft_model=False,
                is_draft_quantization_explicit=False,
            )

            config = get_quant_config(
                model_config, LoadConfig(), packed_modules_mapping
            )

        self.assertEqual(config.quantized_layers, layer_map)
        self.assertIsNone(config.kv_cache_quant_algo)
        self.assertEqual(config.packed_modules_mapping, packed_modules_mapping)

    def test_incomplete_inline_config_falls_back_to_hf_quant_config_file(self):
        packed_modules_mapping = {
            "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        }
        file_quantized_layers = {
            "model.layers.0.self_attn.q_proj": {"quant_algo": "FP8"}
        }
        file_config = {
            "producer": {"name": "modelopt"},
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "kv_cache_quant_algo": "FP8",
                "exclude_modules": [],
                "quantized_layers": file_quantized_layers,
            },
        }
        inline_configs = (
            {
                "quant_method": "modelopt_mixed",
                "quant_algo": "MIXED_PRECISION",
                "kv_cache_quant_algo": "NVFP4",
            },
            {
                "quant_method": "modelopt_mixed",
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "inline.layer": {"quant_algo": "NVFP4", "group_size": 16}
                },
            },
        )

        for prefix in ("model-", "model-[4bit]-"):
            with tempfile.TemporaryDirectory(prefix=prefix) as model_path:
                Path(model_path, "hf_quant_config.json").write_text(
                    json.dumps(file_config), encoding="utf-8"
                )
                for inline_config in inline_configs:
                    with self.subTest(prefix=prefix, inline_config=inline_config):
                        model_config = SimpleNamespace(
                            quantization="modelopt_mixed",
                            hf_config=PretrainedConfig(
                                quantization_config=inline_config,
                            ),
                            model_path=model_path,
                            revision=None,
                            is_draft_model=False,
                            is_draft_quantization_explicit=False,
                        )

                        config = get_quant_config(
                            model_config, LoadConfig(), packed_modules_mapping
                        )

                        self.assertIsInstance(config, ModelOptMixedPrecisionConfig)
                        self.assertEqual(config.quantized_layers, file_quantized_layers)
                        self.assertEqual(config.kv_cache_quant_algo, "FP8")
                        self.assertEqual(
                            config.packed_modules_mapping, packed_modules_mapping
                        )

    @patch("sglang.srt.model_loader.weight_utils.snapshot_download")
    def test_complete_inline_config_does_not_download_metadata(self, mock_download):
        packed_modules_mapping = {
            "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        }
        inline_quantized_layers = {
            "model.layers.0.self_attn.q_proj": {"quant_algo": "FP8"}
        }
        model_config = SimpleNamespace(
            quantization="modelopt_mixed",
            hf_config=PretrainedConfig(
                quantization_config={
                    "quant_method": "modelopt_mixed",
                    "quant_algo": "MIXED_PRECISION",
                    "kv_cache_scheme": {"type": "float", "num_bits": 8},
                    "exclude_modules": [],
                    "quantized_layers": inline_quantized_layers,
                }
            ),
            model_path="remote/model",
            revision=None,
            is_draft_model=False,
            is_draft_quantization_explicit=False,
        )

        config = get_quant_config(model_config, LoadConfig(), packed_modules_mapping)

        self.assertIsInstance(config, ModelOptMixedPrecisionConfig)
        self.assertEqual(config.quantized_layers, inline_quantized_layers)
        self.assertEqual(config.kv_cache_quant_algo, "FP8")
        self.assertEqual(config.packed_modules_mapping, packed_modules_mapping)
        mock_download.assert_not_called()

    def test_minimax_mixed_precision_resolves_runtime_names_and_mxfp8(self):
        quant_config = ModelOptMixedPrecisionConfig.from_config(
            {
                "quant_algo": "MIXED_PRECISION",
                "weight_block_size": [1, 32],
                "exclude_modules": ["language_model.lm_head"],
                "quantized_layers": {
                    "language_model.model.layers.3.self_attn.q_proj": {
                        "quant_algo": "MXFP8"
                    },
                    "language_model.model.layers.3.self_attn.k_proj": {
                        "quant_algo": "MXFP8"
                    },
                    "language_model.model.layers.3.self_attn.v_proj": {
                        "quant_algo": "MXFP8"
                    },
                    "language_model.model.layers.3.block_sparse_moe.experts.0.w1": {
                        "quant_algo": "NVFP4",
                        "group_size": 16,
                    },
                    "language_model.model.layers.3.block_sparse_moe.shared_experts.gate_proj": {
                        "quant_algo": "MXFP8"
                    },
                },
                "packed_modules_mapping": {
                    "qkv_proj": ["q_proj", "k_proj", "v_proj"],
                    "gate_up_proj": ["gate_proj", "up_proj"],
                },
            }
        )
        quant_config.apply_weight_name_mapper(
            MiniMaxM3SparseForCausalLM.hf_to_sglang_mapper
        )

        self.assertEqual(
            quant_config._resolve_quant_algo(
                "language_model.model.layers.3.mlp.experts"
            ),
            "NVFP4",
        )
        self.assertEqual(
            quant_config._resolve_quant_algo(
                "language_model.model.layers.3.mlp.shared_experts.gate_up_proj"
            ),
            "MXFP8",
        )

        # Type dispatch only needs a LinearBase instance; skip GPU weight setup.
        linear = ReplicatedLinear.__new__(ReplicatedLinear)
        method = quant_config.get_quant_method(
            linear, "language_model.model.layers.3.self_attn.qkv_proj"
        )
        self.assertIsInstance(method, Fp8LinearMethod)
        self.assertTrue(method.use_mxfp8)
        self.assertEqual(quant_config.mxfp8_config.weight_block_size, [1, 32])
        self.assertEqual(
            quant_config.exclude_modules,
            ["language_model.lm_head", "lm_head"],
        )

    def test_muse_glimmer_mixed_precision_resolves_runtime_names(self):
        """The vendor keys quant metadata under ``model.language_model.*``;
        it must resolve for the ``model.*`` modules the runtime builds.
        """
        quant_config = ModelOptMixedPrecisionConfig.from_config(
            {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "model.language_model.layers.0.mlp.gate_proj": {
                        "quant_algo": "W4A16_NVFP4",
                        "group_size": 16,
                    },
                    "model.language_model.layers.0.mlp.up_proj": {
                        "quant_algo": "W4A16_NVFP4",
                        "group_size": 16,
                    },
                    "model.language_model.layers.0.self_attn.q_proj": {
                        "quant_algo": "FP8"
                    },
                    "model.language_model.layers.0.self_attn.k_proj": {
                        "quant_algo": "FP8"
                    },
                    "model.language_model.layers.0.self_attn.v_proj": {
                        "quant_algo": "FP8"
                    },
                    "model.language_model.layers.0.self_attn.gate_proj": {
                        "quant_algo": "FP8"
                    },
                    "lm_head": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
                    "model.vision_tower.layers.0.attn.q_proj": {"quant_algo": "FP8"},
                },
                "packed_modules_mapping": (
                    MuseGlimmerForConditionalGeneration.packed_modules_mapping
                ),
            }
        )
        quant_config.apply_weight_name_mapper(
            MuseGlimmerForConditionalGeneration.hf_to_sglang_mapper
        )

        self.assertEqual(
            quant_config._resolve_quant_algo("model.layers.0.mlp.gate_up_proj"),
            "W4A16_NVFP4",
        )
        # Attention stays unfused whenever a quant_config is present, so q/k/v
        # resolve per shard; only the MLP goes through packed_modules_mapping.
        self.assertEqual(
            quant_config._resolve_quant_algo("model.layers.0.self_attn.q_proj"),
            "FP8",
        )
        self.assertEqual(
            quant_config._resolve_quant_algo(
                "model.layers.0.self_attn.output_gate_proj"
            ),
            "FP8",
        )
        self.assertEqual(quant_config._resolve_quant_algo("lm_head"), "W4A16_NVFP4")
        # The vision tower hangs off the entry class, not off ``model``.
        self.assertEqual(
            quant_config._resolve_quant_algo("vision_tower.layers.0.attn.q_proj"),
            "FP8",
        )

    def test_nemotron_mixed_precision_with_nvfp4_layers_uses_modelopt_mixed(self):
        model_config = ModelConfig.__new__(ModelConfig)
        model_config.hf_config = MagicMock()
        model_config.hf_config.model_type = "nemotron_h"
        model_config.hf_config.architectures = ["NemotronHForCausalLM"]

        result = model_config._parse_modelopt_quant_config(
            {
                "quantization": {
                    "quant_algo": "MIXED_PRECISION",
                    "quantized_layers": {
                        "backbone.layers.0.mixer.in_proj": {"quant_algo": "FP8"},
                        "backbone.layers.0.mixer.out_proj": {"quant_algo": "FP8"},
                        "backbone.layers.1.mixer.experts.0.up_proj": {
                            "quant_algo": "NVFP4",
                            "group_size": 16,
                        },
                        "backbone.layers.1.mixer.experts.0.down_proj": {
                            "quant_algo": "NVFP4",
                            "group_size": 16,
                        },
                    },
                }
            }
        )

        self.assertEqual(result["quant_method"], "modelopt_mixed")

    def test_qwen_mixed_precision_with_nvfp4a16_layers_uses_modelopt_mixed(self):
        model_config = ModelConfig.__new__(ModelConfig)
        model_config.hf_config = MagicMock()
        model_config.hf_config.model_type = "qwen3_5_moe"
        model_config.hf_config.architectures = ["Qwen3_5MoeForConditionalGeneration"]

        result = model_config._parse_modelopt_quant_config(
            {
                "quantization": {
                    "quant_algo": "MIXED_PRECISION",
                    "quantized_layers": {
                        "lm_head": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
                        "model.language_model.layers.0.mlp.shared_expert.up_proj": {
                            "quant_algo": "W4A16_NVFP4",
                            "group_size": 16,
                        },
                        "model.language_model.layers.0.linear_attn.in_proj_qkv": {
                            "quant_algo": "FP8"
                        },
                    },
                }
            }
        )

        self.assertEqual(result["quant_method"], "modelopt_mixed")

    def test_flat_hf_quant_config_without_quantization_key(self):
        """Diffusion/unified ModelOpt exports use a flat hf_quant_config.json.

        Regression for Cosmos3-style checkpoints that put quant_algo at the top
        level (no nested ``quantization`` key).
        """
        model_config = ModelConfig.__new__(ModelConfig)

        result = model_config._parse_modelopt_quant_config(
            {
                "quant_method": "modelopt",
                "quant_algo": "FP8",
                "quant_type": "FP8_FP8",
                "ignore": ["lm_head", "visual*"],
            }
        )

        self.assertEqual(result["quant_method"], "modelopt_fp8")
        self.assertEqual(result["quant_algo"], "FP8")

    def test_hf_quant_config_missing_quant_algo_returns_none(self):
        model_config = ModelConfig.__new__(ModelConfig)
        self.assertIsNone(
            model_config._parse_modelopt_quant_config(
                {"quant_method": "modelopt", "producer": {"name": "modelopt"}}
            )
        )

    def test_modelopt_quant_section_supports_nested_and_flat(self):
        nested = {"quantization": {"quant_algo": "FP8", "exclude_modules": ["lm_head"]}}
        self.assertEqual(
            _modelopt_quant_section(nested)["quant_algo"],
            "FP8",
        )

        flat = {
            "quant_method": "modelopt",
            "quant_algo": "FP8",
            "ignore": ["lm_head"],
            "producer": {"name": "modelopt"},
        }
        self.assertIs(_modelopt_quant_section(flat), flat)
        self.assertEqual(_modelopt_quant_section(flat)["quant_algo"], "FP8")

    def test_mixed_precision_override_does_not_hijack_w4afp8(self):
        self.assertIsNone(
            ModelOptMixedPrecisionConfig.override_quantization_method(
                {"quant_method": "w4afp8", "quant_algo": "MIXED_PRECISION"},
                "w4afp8",
            )
        )

    @patch(
        "sglang.srt.layers.quantization.modelopt_quant.envs.SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION.get",
        return_value=True,
    )
    def test_explicit_nvfp4_per_token_activation_false_overrides_env(self, _):
        config = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            group_size=16,
            use_per_token_activation=False,
        )

        self.assertFalse(config.use_per_token_activation)

    def test_lm_head_guard_accepts_modelopt_fp4_marlin_runtime_state(self):
        lm_head = nn.Module()
        lm_head.weight = nn.Parameter(
            torch.empty(128, 496640, dtype=torch.int32), requires_grad=False
        )
        lm_head.weight_scale = nn.Parameter(torch.empty(1))
        lm_head.weight_global_scale = nn.Parameter(torch.empty(1))
        lm_head.workspace = torch.empty(1)
        lm_head.input_size_per_partition = 2048
        lm_head.output_size_per_partition = 128000

        self.assertTrue(
            should_apply_lm_head_quant_method(
                lm_head, ModelOptNvFp4A16LinearMethod(ModelOptFp4Config())
            )
        )

    def test_lm_head_guard_accepts_modelopt_fp4_cutedsl_w4a16_runtime_state(self):
        lm_head = nn.Module()
        lm_head.weight = nn.Parameter(
            torch.empty(128, 1024, dtype=torch.uint8), requires_grad=False
        )
        lm_head.weight_scale_interleaved = nn.Parameter(torch.empty(1))
        lm_head.alpha = nn.Parameter(torch.empty(1))
        lm_head.input_size_per_partition = 2048
        lm_head.output_size_per_partition = 128
        quant_method = ModelOptFp4LinearMethod(ModelOptFp4Config())
        quant_method.quant_mode = "w4a16"

        self.assertTrue(should_apply_lm_head_quant_method(lm_head, quant_method))

    def test_lm_head_guard_rejects_stale_modelopt_fp4_method_on_dense_head(self):
        lm_head = nn.Module()
        lm_head.weight = nn.Parameter(torch.empty(128000, 2048))

        self.assertFalse(
            should_apply_lm_head_quant_method(
                lm_head, ModelOptFp4LinearMethod(ModelOptFp4Config())
            )
        )

    def test_lm_head_guard_rejects_stale_modelopt_fp4_attrs_on_dense_head(self):
        lm_head = nn.Module()
        lm_head.weight = nn.Parameter(torch.empty(128000, 2048))
        lm_head.weight_scale = nn.Parameter(torch.empty(1))
        lm_head.weight_global_scale = nn.Parameter(torch.empty(1))
        lm_head.workspace = torch.empty(1)
        lm_head.input_size_per_partition = 2048
        lm_head.output_size_per_partition = 128000

        self.assertFalse(
            should_apply_lm_head_quant_method(
                lm_head, ModelOptNvFp4A16LinearMethod(ModelOptFp4Config())
            )
        )

    def test_mixed_precision_quant_layer_resolution_after_mapping(self):
        quant_config = ModelOptMixedPrecisionConfig.from_config(
            {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "backbone.layers.0.mixer.in_proj": {"quant_algo": "FP8"},
                    "backbone.layers.1.mixer.experts.0.up_proj": {
                        "quant_algo": "NVFP4",
                        "group_size": 16,
                    },
                    "backbone.layers.2.mixer.q_proj": {"quant_algo": "FP8"},
                    "backbone.layers.2.mixer.k_proj": {"quant_algo": "FP8"},
                    "backbone.layers.2.mixer.v_proj": {"quant_algo": "FP8"},
                },
                "packed_modules_mapping": {
                    "qkv_proj": ["q_proj", "k_proj", "v_proj"],
                },
            }
        )
        quant_config.apply_weight_name_mapper(
            WeightsMapper(orig_to_new_prefix={"backbone.": "model."})
        )

        self.assertEqual(
            quant_config._resolve_quant_algo("model.layers.0.mixer.in_proj"),
            "FP8",
        )
        self.assertEqual(
            quant_config._resolve_quant_algo("model.layers.1.mixer.experts"),
            "NVFP4",
        )
        self.assertEqual(
            quant_config._resolve_quant_algo("model.layers.2.mixer.qkv_proj"),
            "FP8",
        )

    def test_mixed_precision_resolves_vl_language_model_keys(self):
        # nvidia/Qwen3.8-Flash-Next-NVFP4 keys the text stack as
        # `model.language_model.*` while Qwen4-Exp modules are `model.*`.
        quant_config = ModelOptMixedPrecisionConfig.from_config(
            {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "model.language_model.layers.3.mlp.experts": {
                        "quant_algo": "NVFP4",
                        "group_size": 16,
                    },
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding": {
                        "quant_algo": "FP8"
                    },
                    "mtp.layers.0.mlp.experts": {
                        "quant_algo": "FP8_BLOCK_SCALES",
                        "group_size": 128,
                    },
                },
            }
        )

        self.assertEqual(quant_config.exclude_modules, [])
        moe = FusedMoE.__new__(FusedMoE)
        self.assertIsInstance(
            quant_config.get_quant_method(moe, "mtp.layers.0.mlp.experts"),
            Fp8MoEMethod,
        )
        self.assertEqual(
            quant_config.get_quant_method(
                moe, "mtp.layers.0.mlp.experts"
            ).quant_config.weight_block_size,
            [128, 128],
        )
        self.assertEqual(
            quant_config.resolve_quant_algo("model.layers.3.mlp.experts"), "NVFP4"
        )
        self.assertEqual(
            quant_config.resolve_quant_algo(
                "model.layers.1.ple.ple_embedding.ngram_embedding"
            ),
            "FP8",
        )
        self.assertIsNone(
            quant_config.resolve_quant_algo("model.layers.1.ple.key_proj")
        )
        self.assertIsNone(
            quant_config.resolve_quant_algo("model.layers.3.mlp.shared_expert")
        )


class TestModelOptQuantConfigPackedModulesMapping(CustomTestCase):
    """`packed_modules_mapping` must stay a mapping after `__init__`."""

    def test_missing_or_none_packed_modules_mapping_does_not_break_dispatch(self):
        """Missing or explicit `None` must default to `{}` and allow dispatch.

        `ModelOptQuantConfig.__init__` assigns the argument verbatim, so a
        missing or `None` `packed_modules_mapping` reaches `is_layer_skipped`
        as `None` and raises `TypeError: argument of type 'NoneType' is not
        iterable` on the first layer. SGLang's loader injects the key before
        `from_config`, so this guards direct callers and unit tests.
        """
        base_config = {
            "quant_method": "modelopt",
            "quant_algo": "NVFP4",
            "group_size": 16,
            "exclude_modules": [],
        }
        cases = [
            ("missing_key", base_config),
            ("explicit_none", {**base_config, "packed_modules_mapping": None}),
        ]
        linear = LinearBase(16, 16)

        for label, config in cases:
            with self.subTest(case=label):
                quant_config = ModelOptFp4Config.from_config(config)
                self.assertEqual(quant_config.packed_modules_mapping, {})
                self.assertIsInstance(
                    quant_config.get_quant_method(
                        linear, "model.layers.0.self_attn.q_proj"
                    ),
                    ModelOptFp4LinearMethod,
                )

    def test_provided_packed_modules_mapping_is_preserved(self):
        mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
        quant_config = ModelOptFp4Config.from_config(
            {
                "quant_method": "modelopt",
                "quant_algo": "NVFP4",
                "group_size": 16,
                "exclude_modules": [],
                "packed_modules_mapping": mapping,
            }
        )

        self.assertEqual(quant_config.packed_modules_mapping, mapping)

    def test_empty_mapping_keeps_the_callers_reference(self):
        """A model that passes `{}` and fills it later must keep that dict.

        Dots3 declares `packed_modules_mapping = {}` on the class and adds
        `fused_qkv_a_g_proj_with_mqa` inside `__init__`. `or {}` would swap the
        reference for a fresh dict, so the config would never see the addition
        and a mixed-precision checkpoint would leave the fused linear
        unquantized.
        """
        caller_mapping: dict[str, list[str]] = {}
        quant_config = ModelOptFp4Config.from_config(
            {
                "quant_method": "modelopt",
                "quant_algo": "NVFP4",
                "group_size": 16,
                "exclude_modules": [],
                "packed_modules_mapping": caller_mapping,
            }
        )

        self.assertIs(quant_config.packed_modules_mapping, caller_mapping)
        caller_mapping["fused_qkv_a_g_proj_with_mqa"] = ["q_a_proj", "g_proj"]
        self.assertEqual(
            quant_config.packed_modules_mapping["fused_qkv_a_g_proj_with_mqa"],
            ["q_a_proj", "g_proj"],
        )


if __name__ == "__main__":
    unittest.main()
