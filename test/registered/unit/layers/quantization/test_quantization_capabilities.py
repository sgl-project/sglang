"""CPU-only unit tests for quantization mode capabilities and online config contracts."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from transformers import PretrainedConfig

from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.layers.quantization import (
    QUANTIZATION_METHODS,
    QuantizationModeCapabilities,
    get_quantization_capabilities,
    get_quantization_config,
    is_online_quantization_supported,
    is_requantization_supported,
)
from sglang.srt.layers.quantization.awq import AWQConfig
from sglang.srt.layers.quantization.base_config import QuantizationConfig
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
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _OutOfTreeCustomQuantConfig(QuantizationConfig):
    @classmethod
    def get_mode_capabilities(cls, method=None):
        return QuantizationModeCapabilities(
            supports_offline=False,
            supports_online=True,
            requantization_sources=frozenset({"fp8"}),
        )

    @classmethod
    def get_name(cls) -> str:
        return "custom_oot"

    @classmethod
    def get_supported_act_dtypes(cls):
        return []

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @staticmethod
    def get_config_filenames():
        return []

    @classmethod
    def from_config(cls, config):
        return cls()

    def get_quant_method(self, layer, prefix):
        return None

    def get_scaled_act_names(self):
        return []


class TestQuantizationCapabilities(CustomTestCase):
    def test_nvfp4_canonical_and_alias_resolve_to_nvfp4_online_config(self):
        self.assertIs(get_quantization_config("nvfp4"), NvFp4OnlineConfig)
        self.assertIs(get_quantization_config("nvfp4_online"), NvFp4OnlineConfig)

    def test_pure_offline_method_capabilities(self):
        pure_offline_methods = (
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
        for method in pure_offline_methods:
            with self.subTest(method=method):
                caps = get_quantization_capabilities(method)
                self.assertTrue(caps.supports_offline)
                self.assertFalse(caps.supports_online)
                self.assertEqual(caps.requantization_sources, frozenset())
                self.assertFalse(is_online_quantization_supported(method))
                self.assertFalse(is_requantization_supported(method))

    def test_dual_mode_method_capabilities(self):
        with patch.dict(
            QUANTIZATION_METHODS,
            {
                "mxfp4": Mxfp4Config,
                "mlx_q4": MlxQuantizationConfig,
                "mlx_q8": MlxQuantizationConfig,
            },
        ):
            for method in ("fp8", "mxfp8", "mxfp4", "bitsandbytes", "mlx_q4", "mlx_q8"):
                with self.subTest(method=method):
                    caps = get_quantization_capabilities(method)
                    self.assertTrue(caps.supports_offline)
                    self.assertTrue(caps.supports_online)
                    self.assertEqual(caps.requantization_sources, frozenset())
                    self.assertTrue(is_online_quantization_supported(method))
                    self.assertFalse(is_requantization_supported(method))

    def test_pure_online_and_requantization_capabilities(self):
        with patch.dict(QUANTIZATION_METHODS, {"mxfp4": Mxfp4W4A4Config}):
            for method in ("mxfp_w4a8", "mxfp4"):
                with self.subTest(method=method):
                    caps = get_quantization_capabilities(method)
                    self.assertFalse(caps.supports_offline)
                    self.assertTrue(caps.supports_online)
                    self.assertEqual(caps.requantization_sources, frozenset())
                    self.assertTrue(is_online_quantization_supported(method))
                    self.assertFalse(is_requantization_supported(method))

        for method in ("nvfp4", "nvfp4_online"):
            with self.subTest(method=method):
                caps = get_quantization_capabilities(method)
                self.assertFalse(caps.supports_offline)
                self.assertTrue(caps.supports_online)
                self.assertEqual(
                    caps.requantization_sources, frozenset({"fp8", "modelopt_fp8"})
                )
                self.assertTrue(is_online_quantization_supported(method))
                self.assertTrue(is_requantization_supported(method))
                self.assertTrue(is_requantization_supported(method, "fp8"))
                self.assertTrue(is_requantization_supported(method, "modelopt_fp8"))
                self.assertFalse(is_requantization_supported(method, "awq"))

        quark_caps = get_quantization_capabilities("quark_mxfp4")
        self.assertFalse(quark_caps.supports_offline)
        self.assertTrue(quark_caps.supports_online)
        self.assertEqual(
            quark_caps.requantization_sources,
            frozenset(
                {
                    "fp8",
                    "mxfp8",
                    "modelopt",
                    "modelopt_fp4",
                    "modelopt_mixed",
                    "nvfp4",
                    "quark",
                }
            ),
        )
        self.assertTrue(is_requantization_supported("quark_mxfp4", "modelopt_fp4"))
        self.assertFalse(is_requantization_supported("quark_mxfp4", "awq"))

        modelopt_fp4_caps = get_quantization_capabilities("modelopt_fp4")
        self.assertTrue(modelopt_fp4_caps.supports_offline)
        self.assertTrue(modelopt_fp4_caps.supports_online)
        self.assertEqual(modelopt_fp4_caps.requantization_sources, frozenset({"fp8"}))
        self.assertTrue(is_requantization_supported("modelopt_fp4", "fp8"))
        self.assertFalse(is_requantization_supported("modelopt_fp4", "awq"))

    def test_unknown_method_behavior(self):
        with self.assertRaises(ValueError):
            get_quantization_capabilities("nonexistent_quant_method")
        self.assertFalse(is_online_quantization_supported("nonexistent_quant_method"))
        self.assertFalse(is_requantization_supported("nonexistent_quant_method"))
        self.assertFalse(is_requantization_supported("nonexistent_quant_method", "fp8"))

    def test_out_of_tree_platform_override_and_fallback(self):
        from sglang.srt.layers import quantization as quant_mod

        with (
            patch.object(
                quant_mod.current_platform, "is_out_of_tree", return_value=True
            ),
            patch.object(
                quant_mod.current_platform,
                "get_quantization_config",
                return_value=_OutOfTreeCustomQuantConfig,
            ) as mock_get_cfg,
        ):
            self.assertIs(get_quantization_config("nvfp4"), _OutOfTreeCustomQuantConfig)
            caps = get_quantization_capabilities("nvfp4")
            self.assertFalse(caps.supports_offline)
            self.assertTrue(caps.supports_online)
            self.assertEqual(caps.requantization_sources, frozenset({"fp8"}))
            self.assertGreaterEqual(mock_get_cfg.call_count, 2)

        with (
            patch.object(
                quant_mod.current_platform, "is_out_of_tree", return_value=True
            ),
            patch.object(
                quant_mod.current_platform,
                "get_quantization_config",
                return_value=None,
            ),
        ):
            self.assertIs(get_quantization_config("nvfp4"), NvFp4OnlineConfig)
            self.assertEqual(
                get_quantization_capabilities("nvfp4").requantization_sources,
                frozenset({"fp8", "modelopt_fp8"}),
            )

    def test_cpu_amx_guard_does_not_block_capability_queries(self):
        from sglang.srt import utils as srt_utils

        with (
            patch.object(srt_utils, "is_cpu", return_value=True),
            patch(
                "sglang.srt.layers.quantization.cpu_has_amx_support",
                return_value=True,
            ),
        ):
            with self.assertRaises(ValueError):
                get_quantization_config("nvfp4")
            self.assertTrue(get_quantization_capabilities("nvfp4").supports_online)
            self.assertTrue(
                get_quantization_capabilities("quark_mxfp4").supports_online
            )


class TestFromOnlineConfig(CustomTestCase):
    def test_fp8_and_mxfp8_from_online_config(self):
        mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}

        fp8_cfg = Fp8Config.from_online_config("fp8", packed_modules_mapping=mapping)
        self.assertIsInstance(fp8_cfg, Fp8Config)
        self.assertFalse(fp8_cfg.use_mxfp8)
        self.assertFalse(fp8_cfg.is_checkpoint_fp8_serialized)
        self.assertEqual(fp8_cfg.packed_modules_mapping, mapping)

        mxfp8_cfg = Fp8Config.from_online_config(
            "mxfp8", packed_modules_mapping=mapping
        )
        self.assertIsInstance(mxfp8_cfg, Fp8Config)
        self.assertTrue(mxfp8_cfg.use_mxfp8)
        self.assertFalse(mxfp8_cfg.is_checkpoint_fp8_serialized)
        self.assertEqual(mxfp8_cfg.weight_block_size, [1, 32])
        self.assertEqual(mxfp8_cfg.packed_modules_mapping, mapping)

        with self.assertRaises(ValueError):
            Fp8Config.from_online_config("awq")

    def test_mxfp4_cross_platform_and_npu_from_online_config(self):
        mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}

        mxfp4_cfg = Mxfp4Config.from_online_config(
            "mxfp4", packed_modules_mapping=mapping
        )
        self.assertIsInstance(mxfp4_cfg, Mxfp4Config)
        self.assertFalse(mxfp4_cfg.is_checkpoint_mxfp4_serialized)
        self.assertEqual(mxfp4_cfg.packed_modules_mapping, mapping)

        npu_w4a4 = Mxfp4W4A4Config.from_online_config(
            "mxfp4", packed_modules_mapping=mapping
        )
        self.assertIsInstance(npu_w4a4, Mxfp4W4A4Config)
        self.assertEqual(npu_w4a4.ignored_layers, [])
        self.assertEqual(npu_w4a4.packed_modules_mapping, mapping)

        npu_w4a8 = Mxfp4W4A8Config.from_online_config(
            "mxfp_w4a8", packed_modules_mapping=mapping
        )
        self.assertIsInstance(npu_w4a8, Mxfp4W4A8Config)
        self.assertEqual(npu_w4a8.ignored_layers, [])
        self.assertEqual(npu_w4a8.packed_modules_mapping, mapping)

    def test_nvfp4_online_from_online_config(self):
        mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
        for method in ("nvfp4", "nvfp4_online"):
            with self.subTest(method=method):
                cfg = NvFp4OnlineConfig.from_online_config(
                    method, packed_modules_mapping=mapping
                )
                self.assertIsInstance(cfg, NvFp4OnlineConfig)
                self.assertEqual(cfg.get_name(), "nvfp4_online")
                self.assertFalse(cfg.is_checkpoint_fp8_serialized)
                self.assertEqual(cfg.packed_modules_mapping, mapping)

                fp8_src_cfg = NvFp4OnlineConfig.from_online_config(
                    method,
                    packed_modules_mapping=mapping,
                    source_quant_config={
                        "quant_method": "fp8",
                        "weight_block_size": [128, 128],
                    },
                )
                self.assertIsInstance(fp8_src_cfg, NvFp4OnlineConfig)
                self.assertTrue(fp8_src_cfg.is_checkpoint_fp8_serialized)
                self.assertEqual(fp8_src_cfg.weight_block_size, [128, 128])
                self.assertEqual(fp8_src_cfg.packed_modules_mapping, mapping)

                flat_mo_fp8_cfg = NvFp4OnlineConfig.from_online_config(
                    method,
                    packed_modules_mapping=mapping,
                    source_quant_config={
                        "quant_method": "modelopt",
                        "quant_algo": "FP8",
                    },
                )
                self.assertIsInstance(flat_mo_fp8_cfg, NvFp4OnlineConfig)
                self.assertTrue(flat_mo_fp8_cfg.is_checkpoint_fp8_serialized)

    def test_quark_from_online_config(self):
        from sglang.srt.layers.quantization.quark.utils import Nvfp4SourceConfig

        model_config = SimpleNamespace(
            hf_config=PretrainedConfig(model_type="qwen3_5_moe"),
            is_draft_model=False,
            is_draft_quantization_explicit=False,
        )

        online_cfg = QuarkConfig.from_online_config(
            "quark_mxfp4", model_config=model_config
        )
        self.assertIsInstance(online_cfg, QuarkConfig)
        self.assertEqual(online_cfg.online_scheme, "quark_mxfp4")

        fp8_req_cfg = QuarkConfig.from_online_config(
            "quark_mxfp4",
            model_config=model_config,
            source_quant_config={
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
            },
        )
        self.assertIsInstance(fp8_req_cfg.dequantization_config, Fp8Config)

        nvfp4_req_cfg = QuarkConfig.from_online_config(
            "quark_mxfp4",
            model_config=model_config,
            source_quant_config={"quant_method": "modelopt", "quant_algo": "NVFP4"},
        )
        self.assertIsInstance(nvfp4_req_cfg.dequantization_config, Nvfp4SourceConfig)

        draft_model_config = SimpleNamespace(
            hf_config=PretrainedConfig(
                architectures=["Qwen3_5ForCausalLMMTP"],
                model_type="qwen3_5_moe",
            ),
            is_draft_model=True,
            is_draft_quantization_explicit=True,
        )
        with patch(
            "sglang.srt.layers.quantization.quark.quark.is_hip", return_value=True
        ):
            draft_cfg = QuarkConfig.from_online_config(
                "quark_mxfp4",
                model_config=draft_model_config,
                source_quant_config={
                    "quant_method": "quark",
                    "exclude": ["mtp.layers.0.mlp.experts.0.gate_proj"],
                },
            )
            self.assertEqual(draft_cfg.online_scheme, "quark_mxfp4")

        with self.assertRaises(NotImplementedError):
            QuarkConfig.from_online_config("quark", model_config=model_config)
        with self.assertRaises(ValueError):
            QuarkConfig.from_online_config("quark_mxfp4", model_config=None)

    def test_bitsandbytes_mlx_and_modelopt_fp4_from_online_config(self):
        bnb_cfg = BitsAndBytesConfig.from_online_config("bitsandbytes")
        self.assertIsInstance(bnb_cfg, BitsAndBytesConfig)
        self.assertTrue(bnb_cfg.load_in_4bit)
        self.assertFalse(bnb_cfg.load_in_8bit)

        for preset in ("mlx_q4", "mlx_q8"):
            with self.subTest(preset=preset):
                mlx_cfg = MlxQuantizationConfig.from_online_config(preset)
                self.assertIsInstance(mlx_cfg, MlxQuantizationConfig)
                self.assertEqual(mlx_cfg.preset, preset)
                with self.assertRaises(NotImplementedError):
                    mlx_cfg.get_quant_method(object(), "layer")
                with self.assertRaises(NotImplementedError):
                    MlxQuantizationConfig.from_config({})

        mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
        mo_online = ModelOptFp4Config.from_online_config(
            "modelopt_fp4", packed_modules_mapping=mapping
        )
        self.assertEqual(mo_online.get_name(), "modelopt_fp4")
        self.assertFalse(mo_online.is_checkpoint_nvfp4_serialized)
        self.assertFalse(mo_online.use_per_token_activation)
        self.assertEqual(mo_online.packed_modules_mapping, mapping)

        mo_fp8 = ModelOptFp4Config.from_online_config(
            "modelopt_fp4",
            packed_modules_mapping=mapping,
            source_quant_config={
                "quant_method": "fp8",
                "weight_block_size": [128, 128],
            },
        )
        self.assertTrue(mo_fp8.is_checkpoint_fp8_serialized)
        self.assertFalse(mo_fp8.use_per_token_activation)
        self.assertEqual(mo_fp8.weight_block_size, [128, 128])

        with self.assertRaises(NotImplementedError):
            ModelOptFp4Config.from_online_config(
                "modelopt_fp4", source_quant_config={"quant_method": "awq"}
            )

    def test_pure_offline_configs_reject_from_online_config(self):
        for cfg_cls, method in (
            (AWQConfig, "awq"),
            (MiniMaxM3Nvfp4Config, "minimax_m3_nvfp4"),
        ):
            with self.subTest(method=method):
                with self.assertRaises(NotImplementedError):
                    cfg_cls.from_online_config(method)


class _PluginOnlineConfig(QuantizationConfig):
    def __init__(self, method: str):
        super().__init__()
        self.method = method

    @classmethod
    def get_mode_capabilities(cls, method=None):
        return QuantizationModeCapabilities(
            supports_offline=False,
            supports_online=True,
        )

    @classmethod
    def from_online_config(
        cls,
        method,
        *,
        model_config=None,
        packed_modules_mapping=None,
        source_quant_config=None,
    ):
        cfg = cls(method)
        if packed_modules_mapping:
            cfg.update_packed_modules_mapping(packed_modules_mapping)
        return cfg

    @classmethod
    def get_name(cls) -> str:
        return "plugin_online"

    @classmethod
    def get_supported_act_dtypes(cls):
        return []

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @staticmethod
    def get_config_filenames():
        return []

    @classmethod
    def from_config(cls, config):
        return cls("offline")

    def get_quant_method(self, layer, prefix):
        return None

    def get_scaled_act_names(self):
        return []


class TestLoaderAndModelConfigContracts(CustomTestCase):
    @staticmethod
    def _make_model_config(
        *,
        quantization: str,
        model_path: str,
        hf_quant_config: dict | None = None,
        architectures: list[str] | None = None,
        model_type: str = "qwen3_5_moe",
        is_draft_model: bool = False,
        is_draft_quantization_explicit: bool = False,
    ) -> SimpleNamespace:
        hf_kwargs = {
            "architectures": architectures or ["LlamaForCausalLM"],
            "model_type": model_type,
        }
        if hf_quant_config is not None:
            hf_kwargs["quantization_config"] = hf_quant_config
        hf_config = PretrainedConfig(**hf_kwargs)
        return SimpleNamespace(
            quantization=quantization,
            model_path=model_path,
            revision=None,
            is_draft_model=is_draft_model,
            is_draft_quantization_explicit=is_draft_quantization_explicit,
            hf_config=hf_config,
            hf_text_config=hf_config,
        )

    def test_get_quant_config_online_methods_from_full_precision(self):
        from sglang.srt.model_loader.weight_utils import get_quant_config

        mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
        with tempfile.TemporaryDirectory() as model_dir:
            with patch.dict(
                QUANTIZATION_METHODS,
                {
                    "mxfp4": Mxfp4Config,
                    "mlx_q4": MlxQuantizationConfig,
                    "mlx_q8": MlxQuantizationConfig,
                },
            ):
                cases = (
                    ("fp8", Fp8Config),
                    ("mxfp8", Fp8Config),
                    ("mxfp4", Mxfp4Config),
                    ("nvfp4", NvFp4OnlineConfig),
                    ("nvfp4_online", NvFp4OnlineConfig),
                    ("mxfp_w4a8", Mxfp4W4A8Config),
                    ("quark_mxfp4", QuarkConfig),
                    ("bitsandbytes", BitsAndBytesConfig),
                    ("mlx_q4", MlxQuantizationConfig),
                    ("mlx_q8", MlxQuantizationConfig),
                )
                for method, expected_cls in cases:
                    with self.subTest(method=method):
                        mc = self._make_model_config(
                            quantization=method, model_path=model_dir
                        )
                        qcfg = get_quant_config(mc, LoadConfig(), mapping)
                        self.assertIsInstance(qcfg, expected_cls)

                mc_mo = self._make_model_config(
                    quantization="modelopt_fp4", model_path=model_dir
                )
                qcfg_mo = get_quant_config(mc_mo, LoadConfig(), mapping)
                self.assertEqual(qcfg_mo.get_name(), "modelopt_fp4")
                self.assertFalse(qcfg_mo.is_checkpoint_nvfp4_serialized)
                self.assertFalse(qcfg_mo.use_per_token_activation)

            with patch.dict(QUANTIZATION_METHODS, {"mxfp4": Mxfp4W4A4Config}):
                mc_npu = self._make_model_config(
                    quantization="mxfp4", model_path=model_dir
                )
                self.assertIsInstance(
                    get_quant_config(mc_npu, LoadConfig(), mapping), Mxfp4W4A4Config
                )

    def test_get_quant_config_nvfp4_sets_dense_linear_policy(self):
        from sglang.srt.model_loader.weight_utils import get_quant_config

        with tempfile.TemporaryDirectory() as model_dir:
            dense_mc = self._make_model_config(
                quantization="nvfp4",
                model_path=model_dir,
                architectures=["LlamaForCausalLM"],
            )
            dense_cfg = get_quant_config(dense_mc, LoadConfig(), {})
            self.assertTrue(dense_cfg.quantize_dense_linears)

            moe_mc = self._make_model_config(
                quantization="nvfp4",
                model_path=model_dir,
                architectures=["MixtralForCausalLM"],
            )
            moe_cfg = get_quant_config(moe_mc, LoadConfig(), {})
            self.assertFalse(moe_cfg.quantize_dense_linears)

    def test_get_quant_config_requantization_and_sidecar_paths(self):
        from sglang.srt.layers.quantization.quark.utils import Nvfp4SourceConfig
        from sglang.srt.model_loader.weight_utils import get_quant_config

        with tempfile.TemporaryDirectory() as model_dir:
            # Inline FP8 -> quark_mxfp4
            mc_quark_fp8 = self._make_model_config(
                quantization="quark_mxfp4",
                model_path=model_dir,
                hf_quant_config={
                    "quant_method": "fp8",
                    "activation_scheme": "dynamic",
                },
            )
            qcfg_quark_fp8 = get_quant_config(mc_quark_fp8, LoadConfig(), {})
            self.assertIsInstance(qcfg_quark_fp8, QuarkConfig)
            self.assertIsInstance(qcfg_quark_fp8.dequantization_config, Fp8Config)

            # Inline FP8 -> nvfp4 & nvfp4_online
            for method in ("nvfp4", "nvfp4_online"):
                with self.subTest(method=method):
                    mc_nv = self._make_model_config(
                        quantization=method,
                        model_path=model_dir,
                        hf_quant_config={
                            "quant_method": "fp8",
                            "weight_block_size": [128, 128],
                        },
                    )
                    qcfg_nv = get_quant_config(mc_nv, LoadConfig(), {})
                    self.assertIsInstance(qcfg_nv, NvFp4OnlineConfig)
                    self.assertTrue(qcfg_nv.is_checkpoint_fp8_serialized)
                    self.assertEqual(qcfg_nv.weight_block_size, [128, 128])

            # Inline FP8 -> modelopt_fp4
            mc_mo_fp8 = self._make_model_config(
                quantization="modelopt_fp4",
                model_path=model_dir,
                hf_quant_config={
                    "quant_method": "fp8",
                    "weight_block_size": [128, 128],
                },
            )
            qcfg_mo_fp8 = get_quant_config(mc_mo_fp8, LoadConfig(), {})
            self.assertTrue(qcfg_mo_fp8.is_checkpoint_fp8_serialized)
            self.assertFalse(qcfg_mo_fp8.use_per_token_activation)

            # Sidecar hf_quant_config.json (ModelOpt NVFP4 -> quark_mxfp4)
            sidecar_path = Path(model_dir, "hf_quant_config.json")
            sidecar_path.write_text(
                json.dumps(
                    {
                        "producer": {"name": "modelopt", "version": "0.29.0"},
                        "quantization": {"quant_algo": "NVFP4", "group_size": 16},
                    }
                ),
                encoding="utf-8",
            )
            mc_sidecar_quark = self._make_model_config(
                quantization="quark_mxfp4", model_path=model_dir
            )
            qcfg_sidecar_quark = get_quant_config(mc_sidecar_quark, LoadConfig(), {})
            self.assertIsInstance(qcfg_sidecar_quark, QuarkConfig)
            self.assertIsInstance(
                qcfg_sidecar_quark.dequantization_config, Nvfp4SourceConfig
            )

            # Sidecar hf_quant_config.json (ModelOpt FP8 -> nvfp4 / nvfp4_online)
            sidecar_path.write_text(
                json.dumps(
                    {
                        "producer": {"name": "modelopt", "version": "0.29.0"},
                        "quantization": {"quant_algo": "FP8"},
                    }
                ),
                encoding="utf-8",
            )
            for method in ("nvfp4", "nvfp4_online"):
                with self.subTest(sidecar_method=method):
                    mc_sidecar_nv = self._make_model_config(
                        quantization=method, model_path=model_dir
                    )
                    qcfg_sidecar_nv = get_quant_config(mc_sidecar_nv, LoadConfig(), {})
                    self.assertIsInstance(qcfg_sidecar_nv, NvFp4OnlineConfig)
                    self.assertTrue(qcfg_sidecar_nv.is_checkpoint_fp8_serialized)

            # ROCm Qwen3.5 MTP draft on Quark checkpoint with excluded draft experts
            mc_draft = self._make_model_config(
                quantization="quark_mxfp4",
                model_path=model_dir,
                architectures=["Qwen3_5ForCausalLMMTP"],
                is_draft_model=True,
                is_draft_quantization_explicit=True,
                hf_quant_config={
                    "quant_method": "quark",
                    "exclude": ["mtp.layers.0.mlp.experts.0.gate_proj"],
                },
            )
            with patch(
                "sglang.srt.layers.quantization.quark.quark.is_hip", return_value=True
            ):
                qcfg_draft = get_quant_config(mc_draft, LoadConfig(), {})
            self.assertIsInstance(qcfg_draft, QuarkConfig)
            self.assertEqual(qcfg_draft.online_scheme, "quark_mxfp4")

    def test_get_quant_config_out_of_tree_platform_override(self):
        from sglang.srt.layers import quantization as quant_mod
        from sglang.srt.model_loader.weight_utils import get_quant_config

        with (
            tempfile.TemporaryDirectory() as model_dir,
            patch.object(
                quant_mod.current_platform, "is_out_of_tree", return_value=True
            ),
            patch.object(
                quant_mod.current_platform,
                "get_quantization_config",
                return_value=_PluginOnlineConfig,
            ),
        ):
            mc = self._make_model_config(quantization="nvfp4", model_path=model_dir)
            qcfg = get_quant_config(mc, LoadConfig(), {"qkv": ["q"]})
            self.assertIsInstance(qcfg, _PluginOnlineConfig)
            self.assertEqual(qcfg.method, "nvfp4")
            self.assertEqual(qcfg.packed_modules_mapping, {"qkv": ["q"]})

    def test_verify_quantization_uses_capabilities(self):
        def verify(
            quantization: str,
            quant_cfg: dict | None,
            *,
            is_draft: bool = False,
            is_explicit: bool = False,
            architectures: list[str] | None = None,
            hip: bool = False,
        ) -> ModelConfig:
            hf_config = PretrainedConfig(
                architectures=architectures or ["LlamaForCausalLM"],
                model_type="qwen3_5_moe",
                hidden_size=32,
                intermediate_size=64,
                num_attention_heads=2,
                num_key_value_heads=2,
                num_hidden_layers=2,
                vocab_size=128,
                max_position_embeddings=128,
            )
            with (
                patch(
                    "sglang.srt.configs.model_config.get_config",
                    return_value=hf_config,
                ),
                patch(
                    "sglang.srt.configs.model_config.get_generation_config",
                    return_value=None,
                ),
                patch.object(
                    ModelConfig, "_parse_quant_hf_config", return_value=quant_cfg
                ),
                patch.object(
                    ModelConfig, "_find_quant_modelslim_config", return_value=None
                ),
                patch("sglang.srt.configs.model_config.is_hip", return_value=hip),
                patch(
                    "sglang.srt.configs.model_config.is_gfx95_supported",
                    return_value=hip,
                ),
            ):
                return ModelConfig(
                    model_path="dummy",
                    quantization=quantization,
                    is_draft_model=is_draft,
                    is_draft_quantization_explicit=is_explicit,
                )

        for method in ("nvfp4", "nvfp4_online"):
            for source_cfg in (
                None,
                {"quant_method": "fp8"},
                {"quant_method": "modelopt_fp8"},
            ):
                with self.subTest(method=method, source=source_cfg):
                    mc = verify(method, source_cfg)
                    self.assertEqual(mc.quantization, method)
            with self.subTest(method=method, invalid_source="awq"):
                with self.assertRaises(ValueError):
                    verify(method, {"quant_method": "awq"})

        for source_cfg in (
            None,
            {"quant_method": "fp8"},
            {"quant_method": "modelopt_fp4"},
            {"quant_method": "modelopt_mixed"},
            {"quant_method": "quark"},
            {"quant_method": "mxfp8"},
        ):
            with self.subTest(method="quark_mxfp4", source=source_cfg):
                mc = verify("quark_mxfp4", source_cfg, hip=True)
                self.assertEqual(mc.quantization, "quark_mxfp4")

        with self.assertRaises(ValueError):
            verify("quark_mxfp4", {"quant_method": "awq"}, hip=True)

        for source_cfg in ({"quant_method": "modelopt"}, {"quant_method": "fp8"}):
            with self.subTest(method="modelopt_fp4", source=source_cfg):
                mc = verify("modelopt_fp4", source_cfg)
                self.assertEqual(mc.quantization, "modelopt_fp4")
        with self.assertRaises(ValueError):
            verify("modelopt_fp4", {"quant_method": "awq"})

        # Draft model behavior preserved
        mc_inherited_mo = verify(
            "modelopt_fp4", {"quant_method": "fp8"}, is_draft=True, is_explicit=False
        )
        self.assertEqual(mc_inherited_mo.quantization, "modelopt_fp4")

        mc_inherited_quark = verify(
            "quark_mxfp4",
            {"quant_method": "quark"},
            is_draft=True,
            is_explicit=False,
            hip=True,
        )
        self.assertEqual(mc_inherited_quark.quantization, "quark")

        mc_explicit_quark_mtp = verify(
            "quark_mxfp4",
            {"quant_method": "quark"},
            is_draft=True,
            is_explicit=True,
            architectures=["Qwen3_5ForCausalLMMTP"],
            hip=True,
        )
        self.assertEqual(mc_explicit_quark_mtp.quantization, "quark_mxfp4")


if __name__ == "__main__":
    unittest.main()
