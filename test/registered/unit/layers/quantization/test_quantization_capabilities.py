"""CPU contracts for quantization capabilities, online construction and dispatch."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from transformers import PretrainedConfig

from sglang.srt import utils
from sglang.srt.configs import model_config
from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.layers import quantization as quant
from sglang.srt.layers.quantization.awq import AWQConfig
from sglang.srt.layers.quantization.base_config import QuantizationModeCapabilities
from sglang.srt.layers.quantization.bitsandbytes import BitsAndBytesConfig
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.layers.quantization.minimax_m3_nvfp4 import MiniMaxM3Nvfp4Config
from sglang.srt.layers.quantization.mlx import MlxQuantizationConfig
from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config
from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config
from sglang.srt.layers.quantization.npu_mxfp4 import Mxfp4W4A8Config
from sglang.srt.layers.quantization.npu_mxfp4_w4a4 import Mxfp4W4A4Config
from sglang.srt.layers.quantization.nvfp4_online import NvFp4OnlineConfig
from sglang.srt.layers.quantization.quark.quark import QuarkConfig
from sglang.srt.layers.quantization.quark.utils import Nvfp4SourceConfig
from sglang.srt.model_loader.weight_utils import get_quant_config
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

NVFP4 = ("nvfp4", "nvfp4_online")
MAPPING = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
BLOCK_FP8 = {"quant_method": "fp8", "weight_block_size": [128, 128]}
QUARK_SOURCES = (
    "fp8",
    "mxfp8",
    "modelopt",
    "modelopt_fp4",
    "modelopt_mixed",
    "nvfp4",
    "quark",
)
QUARK_DRAFT = {
    "quant_method": "quark",
    "exclude": ["mtp.layers.0.mlp.experts.0.gate_proj"],
}
MTP = "Qwen3_5ForCausalLMMTP"
# Register platform-specific methods even when running on a different host.
PORTABLE = {
    "mxfp4": Mxfp4Config,
    "mlx_q4": MlxQuantizationConfig,
    "mlx_q8": MlxQuantizationConfig,
}


class _PluginConfig(Fp8Config):
    @classmethod
    def get_mode_capabilities(cls, method=None):
        return QuantizationModeCapabilities(
            supports_offline=False,
            supports_online=True,
            requantization_sources=frozenset({"fp8"}),
        )

    @classmethod
    def from_online_config(cls, method, *, packed_modules_mapping=None, **kwargs):
        config = cls(packed_modules_mapping=packed_modules_mapping)
        config.method = method
        return config


class TestQuantizationCapabilities(CustomTestCase):
    def check_modes(self, methods, *, offline, online, sources=()):
        for method in methods:
            with self.subTest(method=method):
                caps = quant.get_quantization_capabilities(method)
                self.assertEqual(caps.supports_offline, offline)
                self.assertEqual(caps.supports_online, online)
                self.assertEqual(caps.requantization_sources, frozenset(sources))
                self.assertEqual(quant.is_online_quantization_supported(method), online)
                self.assertEqual(
                    quant.is_requantization_supported(method), bool(sources)
                )
                for source in sources:
                    self.assertTrue(quant.is_requantization_supported(method, source))
                self.assertFalse(quant.is_requantization_supported(method, "awq"))

    def test_pure_offline_method_capabilities(self):
        methods = (
            "awq",
            "gptq_marlin",
            "modelslim",
            "gguf",
            "quark",
            "minimax_m3_nvfp4",
            "modelopt_fp8",
            "modelopt_mixed",
            "compressed-tensors",
        )
        self.check_modes(methods, offline=True, online=False)

    def test_dual_mode_method_capabilities(self):
        with patch.dict(quant.QUANTIZATION_METHODS, PORTABLE):
            self.check_modes(
                ("fp8", "mxfp8", "bitsandbytes", *PORTABLE), offline=True, online=True
            )
        self.check_modes(("modelopt_fp4",), offline=True, online=True, sources=("fp8",))

    def test_pure_online_and_requantization_capabilities(self):
        with patch.dict(quant.QUANTIZATION_METHODS, mxfp4=Mxfp4W4A4Config):
            self.check_modes(("mxfp_w4a8", "mxfp4"), offline=False, online=True)
        self.check_modes(
            NVFP4, offline=False, online=True, sources=("fp8", "modelopt_fp8")
        )
        self.check_modes(
            ("quark_mxfp4",),
            offline=False,
            online=True,
            sources=QUARK_SOURCES,
        )

    def test_unknown_method_behavior(self):
        with self.assertRaises(ValueError):
            quant.get_quantization_capabilities("unknown")
        self.assertFalse(quant.is_online_quantization_supported("unknown"))
        self.assertFalse(quant.is_requantization_supported("unknown"))
        self.assertFalse(quant.is_requantization_supported("unknown", "fp8"))

    def test_cpu_amx_guard_does_not_block_capability_queries(self):
        with (
            patch.object(utils, "is_cpu", return_value=True),
            patch.object(quant, "cpu_has_amx_support", return_value=True),
        ):
            with self.assertRaises(ValueError):
                quant.get_quantization_config("nvfp4")
            for method in ("nvfp4", "quark_mxfp4"):
                self.assertTrue(quant.is_online_quantization_supported(method))


def _model(method, directory, source=None, *, arch="LlamaForCausalLM", draft=False):
    hf = PretrainedConfig(architectures=[arch], model_type="qwen3_5_moe")
    if source is not None:
        hf.quantization_config = source
    return SimpleNamespace(
        quantization=method,
        model_path=directory,
        revision=None,
        is_draft_model=draft,
        is_draft_quantization_explicit=draft,
        hf_config=hf,
        hf_text_config=hf,
    )


class TestFromOnlineConfig(CustomTestCase):
    def build(self, cls, method, source=None, **kwargs):
        cfg = cls.from_online_config(
            method, packed_modules_mapping=MAPPING, source_quant_config=source, **kwargs
        )
        self.assertIsInstance(cfg, cls)
        self.assertEqual(cfg.packed_modules_mapping, MAPPING)
        return cfg

    def test_fp8_and_mxfp8_from_online_config(self):
        for method in ("fp8", "mxfp8"):
            cfg = self.build(Fp8Config, method)
            self.assertEqual(cfg.use_mxfp8, method == "mxfp8")
            self.assertFalse(cfg.is_checkpoint_fp8_serialized)
            self.assertEqual(cfg.weight_block_size, [1, 32] if cfg.use_mxfp8 else None)
        with self.assertRaises(ValueError):
            Fp8Config.from_online_config("awq")

    def test_mxfp4_cross_platform_and_npu_from_online_config(self):
        cfg = self.build(Mxfp4Config, "mxfp4")
        self.assertFalse(cfg.is_checkpoint_mxfp4_serialized)
        for cls in (Mxfp4W4A4Config, Mxfp4W4A8Config):
            self.assertEqual(self.build(cls, cls.get_name()).ignored_layers, [])
            with self.assertRaises(ValueError):
                cls.from_online_config("fp8")

    def test_nvfp4_online_from_online_config(self):
        for method in NVFP4:
            with self.subTest(method=method):
                self.assertIs(quant.get_quantization_config(method), NvFp4OnlineConfig)
                cfg = self.build(NvFp4OnlineConfig, method)
                self.assertEqual(cfg.get_name(), "nvfp4_online")
                self.assertFalse(cfg.is_checkpoint_fp8_serialized)
                block = self.build(NvFp4OnlineConfig, method, BLOCK_FP8)
                self.assertTrue(block.is_checkpoint_fp8_serialized)
                self.assertEqual(block.weight_block_size, [128, 128])
                flat = {"quant_method": "modelopt", "quant_algo": "FP8"}
                modelopt = self.build(NvFp4OnlineConfig, method, flat)
                self.assertTrue(modelopt.is_checkpoint_fp8_serialized)

    def test_modelopt_fp4_from_online_config(self):
        for source in (None, BLOCK_FP8):
            cfg = ModelOptFp4Config.from_online_config(
                "modelopt_fp4",
                packed_modules_mapping=MAPPING,
                source_quant_config=source,
            )
            self.assertEqual(cfg.get_name(), "modelopt_fp4")
            self.assertFalse(cfg.is_checkpoint_nvfp4_serialized)
            self.assertFalse(cfg.use_per_token_activation)
            self.assertEqual(cfg.packed_modules_mapping, MAPPING)
            self.assertEqual(cfg.is_checkpoint_fp8_serialized, source is not None)
            self.assertEqual(cfg.weight_block_size, [128, 128] if source else None)
        for method in ("awq", "modelopt_fp8"):
            with self.assertRaises(NotImplementedError):
                ModelOptFp4Config.from_online_config(
                    "modelopt_fp4", source_quant_config={"quant_method": method}
                )

    def test_quark_from_online_config(self):
        method = "quark_mxfp4"
        model = _model(method, "dummy")
        self.assertEqual(
            self.build(QuarkConfig, method, model_config=model).online_scheme, method
        )
        for source, expected in (
            ({"quant_method": "fp8", "activation_scheme": "dynamic"}, Fp8Config),
            ({"quant_method": "modelopt", "quant_algo": "NVFP4"}, Nvfp4SourceConfig),
        ):
            cfg = self.build(QuarkConfig, method, source, model_config=model)
            self.assertIsInstance(cfg.dequantization_config, expected)
        with self.assertRaises(ValueError):
            QuarkConfig.from_online_config(method)

    def test_bitsandbytes_and_mlx(self):
        bnb = self.build(BitsAndBytesConfig, "bitsandbytes")
        self.assertTrue(bnb.load_in_4bit)
        self.assertFalse(bnb.load_in_8bit)
        for preset in ("mlx_q4", "mlx_q8"):
            cfg = self.build(MlxQuantizationConfig, preset)
            self.assertEqual(cfg.preset, preset)
            with self.assertRaises(NotImplementedError):
                cfg.get_quant_method(object(), "layer")
        with self.assertRaises(NotImplementedError):
            MlxQuantizationConfig.from_config({})

    def test_pure_offline_configs_reject_from_online_config(self):
        for cls, method in (
            (AWQConfig, "awq"),
            (MiniMaxM3Nvfp4Config, "minimax_m3_nvfp4"),
            (QuarkConfig, "quark"),
        ):
            with self.assertRaises(NotImplementedError):
                cls.from_online_config(method)


class TestLoaderAndModelConfigContracts(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.directory = self.enterContext(tempfile.TemporaryDirectory())

    def load(self, method, source=None, **kwargs):
        model = _model(method, self.directory, source, **kwargs)
        return get_quant_config(model, LoadConfig(), MAPPING)

    def test_get_quant_config_online_methods_from_full_precision(self):
        cases = {
            **PORTABLE,
            "fp8": Fp8Config,
            "mxfp8": Fp8Config,
            "nvfp4": NvFp4OnlineConfig,
            "nvfp4_online": NvFp4OnlineConfig,
            "mxfp_w4a8": Mxfp4W4A8Config,
            "quark_mxfp4": QuarkConfig,
            "bitsandbytes": BitsAndBytesConfig,
        }
        with patch.dict(quant.QUANTIZATION_METHODS, PORTABLE):
            for method, expected in cases.items():
                with self.subTest(method=method):
                    self.assertIsInstance(self.load(method), expected)
        with patch.dict(quant.QUANTIZATION_METHODS, mxfp4=Mxfp4W4A4Config):
            self.assertIsInstance(self.load("mxfp4"), Mxfp4W4A4Config)
        cfg = self.load("modelopt_fp4")
        self.assertEqual(cfg.get_name(), "modelopt_fp4")
        self.assertFalse(cfg.is_checkpoint_nvfp4_serialized)
        self.assertFalse(cfg.use_per_token_activation)

    def test_get_quant_config_nvfp4_sets_dense_linear_policy(self):
        self.assertTrue(self.load("nvfp4").quantize_dense_linears)
        moe = self.load("nvfp4", arch="MixtralForCausalLM")
        self.assertFalse(moe.quantize_dense_linears)

    def test_inline_requantization(self):
        fp8 = {"quant_method": "fp8", "activation_scheme": "dynamic"}
        cfg = self.load("quark_mxfp4", fp8)
        self.assertIsInstance(cfg.dequantization_config, Fp8Config)
        for method in (*NVFP4, "modelopt_fp4"):
            cfg = self.load(method, BLOCK_FP8)
            self.assertIsInstance(cfg, NvFp4OnlineConfig)
            self.assertTrue(cfg.is_checkpoint_fp8_serialized)
            self.assertEqual(cfg.weight_block_size, [128, 128])
            self.assertEqual(cfg.use_per_token_activation, method in NVFP4)

    def test_modelopt_sidecars(self):
        path = Path(self.directory, "hf_quant_config.json")
        path.write_text(
            json.dumps({"quantization": {"quant_algo": "NVFP4", "group_size": 16}})
        )
        cfg = self.load("quark_mxfp4")
        self.assertIsInstance(cfg.dequantization_config, Nvfp4SourceConfig)
        path.write_text(json.dumps({"quantization": {"quant_algo": "FP8"}}))
        for method in NVFP4:
            cfg = self.load(method)
            self.assertIsInstance(cfg, NvFp4OnlineConfig)
            self.assertTrue(cfg.is_checkpoint_fp8_serialized)

    def test_quark_draft_excluded_experts(self):
        with patch(
            "sglang.srt.layers.quantization.quark.quark.is_hip", return_value=True
        ):
            cfg = self.load("quark_mxfp4", QUARK_DRAFT, arch=MTP, draft=True)
            self.assertIsInstance(cfg, QuarkConfig)
            self.assertEqual(cfg.online_scheme, "quark_mxfp4")

    def test_out_of_tree_platform_override_and_fallback(self):
        platform = quant.current_platform
        with (
            patch.object(platform, "is_out_of_tree", return_value=True),
            patch.object(
                platform, "get_quantization_config", return_value=_PluginConfig
            ) as lookup,
        ):
            self.assertIs(quant.get_quantization_config("nvfp4"), _PluginConfig)
            caps = quant.get_quantization_capabilities("nvfp4")
            self.assertEqual(caps, _PluginConfig.get_mode_capabilities("nvfp4"))
            cfg = self.load("nvfp4")
            self.assertIsInstance(cfg, _PluginConfig)
            self.assertEqual(cfg.method, "nvfp4")
            self.assertEqual(cfg.packed_modules_mapping, MAPPING)

            lookup.return_value = None
            self.assertIs(quant.get_quantization_config("nvfp4"), NvFp4OnlineConfig)
            self.assertTrue(quant.is_requantization_supported("nvfp4", "modelopt_fp8"))

    def verify(self, method, source, *, draft=False, explicit=False):
        arch = MTP if explicit else "LlamaForCausalLM"
        hf = PretrainedConfig(
            architectures=[arch],
            model_type="qwen3_5_moe",
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=2,
            num_key_value_heads=2,
            num_hidden_layers=2,
            vocab_size=128,
            max_position_embeddings=128,
        )
        if source:
            hf.quantization_config = {"quant_method": source}
        hip = method == "quark_mxfp4"
        with (
            patch.object(model_config, "get_config", return_value=hf),
            patch.object(model_config, "get_generation_config", return_value=None),
            patch.object(model_config, "is_hip", return_value=hip),
            patch.object(model_config, "is_gfx95_supported", return_value=hip),
        ):
            return model_config.ModelConfig(
                model_path=self.directory,
                quantization=method,
                is_draft_model=draft,
                is_draft_quantization_explicit=explicit,
            ).quantization

    def test_verify_quantization_uses_capabilities(self):
        cases = {
            "nvfp4": (None, "fp8", "modelopt_fp8"),
            "nvfp4_online": (None, "fp8", "modelopt_fp8"),
            "quark_mxfp4": (None, *QUARK_SOURCES),
            "modelopt_fp4": ("modelopt", "fp8"),
        }
        for method, sources in cases.items():
            for source in sources:
                with self.subTest(method=method, source=source):
                    self.assertEqual(self.verify(method, source), method)
            with self.assertRaises(ValueError):
                self.verify(method, "awq")

    def test_inherited_and_explicit_draft_quantization(self):
        self.assertEqual(self.verify("modelopt_fp4", "fp8", draft=True), "modelopt_fp4")
        self.assertEqual(self.verify("quark_mxfp4", "quark", draft=True), "quark")
        self.assertEqual(
            self.verify("quark_mxfp4", "quark", draft=True, explicit=True),
            "quark_mxfp4",
        )


if __name__ == "__main__":
    unittest.main()
