"""CPU-only unit tests for --online-quantization CLI, provenance, and conflict contracts."""

from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sglang.srt.arg_groups.choices import (
    DEPRECATED_QUANTIZATION_TO_ONLINE,
    ONLINE_QUANTIZATION_CHOICES,
    QUANTIZATION_CHOICES,
)
from sglang.srt.arg_groups.moe_hook import handle_moe_kernel_config
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.serving_hook import handle_missing_default_values
from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.layers.quantization import QUANTIZATION_METHODS
from sglang.srt.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizationModeCapabilities,
)
from sglang.srt.layers.quantization.bitsandbytes import BitsAndBytesConfig
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.layers.quantization.mlx import MlxQuantizationConfig
from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config
from sglang.srt.layers.quantization.npu_mxfp4 import Mxfp4W4A8Config
from sglang.srt.layers.quantization.nvfp4_online import NvFp4OnlineConfig
from sglang.srt.layers.quantization.quark.quark import QuarkConfig
from sglang.srt.layers.quantization.quark.utils import Nvfp4SourceConfig
from sglang.srt.model_loader.weight_utils import get_quant_config
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import (
    ServerArgs,
    add_online_quantization_method_choices,
    prepare_server_args,
)
from sglang.srt.utils.log_utils import print_warning_once
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _CustomPluginOnlineQuantConfig(QuantizationConfig):
    @classmethod
    def get_mode_capabilities(cls, method=None):
        return QuantizationModeCapabilities(
            supports_offline=False,
            supports_online=True,
            requantization_sources=frozenset({"fp8"}),
        )

    @classmethod
    def get_name(cls) -> str:
        return "custom_plugin_online"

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

    @classmethod
    def from_online_config(
        cls,
        quant_method: str,
        *,
        model_config=None,
        packed_modules_mapping=None,
        source_quant_config=None,
    ):
        cfg = cls()
        cfg.method = quant_method
        cfg.source_quant_config = source_quant_config
        cfg.update_packed_modules_mapping(packed_modules_mapping or {})
        return cfg

    def get_quant_method(self, layer, prefix):
        return None

    def get_scaled_act_names(self):
        return []


class TestOnlineQuantizationCliChoices(CustomTestCase):
    def _parse(self, *extra_args: str) -> ServerArgs:
        return prepare_server_args(["--model-path", "dummy", *extra_args])

    def test_dual_mode_and_runtime_only_choices_accepted(self):
        dual_mode = ("fp8", "mxfp8", "mxfp4", "bitsandbytes", "mlx_q4", "mlx_q8")
        runtime_only = ("nvfp4", "mxfp_w4a8", "quark_mxfp4")

        for method in dual_mode:
            with self.subTest(axis="quantization", method=method):
                sa = self._parse("--quantization", method)
                self.assertEqual(sa.quantization, method)
                self.assertIsNone(sa.online_quantization)

            with self.subTest(axis="online_quantization", method=method):
                sa = self._parse("--online-quantization", method)
                self.assertIsNone(sa.quantization)
                self.assertEqual(sa.online_quantization, method)

        for method in runtime_only:
            with self.subTest(axis="online_quantization", method=method):
                sa = self._parse("--online-quantization", method)
                self.assertEqual(sa.online_quantization, method)

    def test_pure_offline_choices_rejected_on_online_quantization(self):
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        for method in (
            "awq",
            "gptq",
            "modelslim",
            "gguf",
            "compressed-tensors",
            "modelopt_fp4",
            "unquant",
        ):
            with self.subTest(method=method):
                with self.assertRaises(SystemExit):
                    parser.parse_args(
                        ["--model-path", "dummy", "--online-quantization", method]
                    )
        self.assertNotIn("modelopt_fp4", ONLINE_QUANTIZATION_CHOICES)

    def test_out_of_tree_plugin_extension_point_registers_online_choice(self):
        from sglang.srt.layers import quantization as quant_mod

        original_choices = list(ONLINE_QUANTIZATION_CHOICES)
        self.addCleanup(
            ONLINE_QUANTIZATION_CHOICES.__setitem__, slice(None), original_choices
        )
        add_online_quantization_method_choices(["custom_plugin_online"])

        sa = self._parse("--online-quantization", "custom_plugin_online")
        self.assertEqual(sa.online_quantization, "custom_plugin_online")

        with (
            patch.object(
                quant_mod.current_platform, "is_out_of_tree", return_value=True
            ),
            patch.object(
                quant_mod.current_platform,
                "get_quantization_config",
                side_effect=lambda name: (
                    _CustomPluginOnlineQuantConfig
                    if name == "custom_plugin_online"
                    else None
                ),
            ),
        ):
            self.assertIs(
                quant_mod.get_quantization_config("custom_plugin_online"),
                _CustomPluginOnlineQuantConfig,
            )
            self.assertTrue(
                quant_mod.is_online_quantization_supported("custom_plugin_online")
            )
            self.assertTrue(
                quant_mod.is_requantization_supported("custom_plugin_online", "fp8")
            )


class TestOnlineQuantizationServerArgsResolution(CustomTestCase):
    def setUp(self):
        super().setUp()
        print_warning_once.cache_clear()
        self.addCleanup(print_warning_once.cache_clear)

    def test_nvfp4_online_alias_normalizes_and_warns_once(self):
        sa = ServerArgs(model_path="dummy", online_quantization="nvfp4_online")
        with (
            patch("sglang.srt.arg_groups.serving_hook.get_device", return_value="cuda"),
            self.assertLogs("sglang.srt.utils.log_utils", level="WARNING") as logs,
        ):
            handle_missing_default_values(sa)

        self.assertEqual(sa.online_quantization, "nvfp4_online")
        self.assertEqual(resolution_result(sa, "online_quantization"), "nvfp4")
        self.assertEqual(len(logs.output), 1)
        self.assertIn("--online-quantization nvfp4", logs.output[0])

        sa2 = ServerArgs(model_path="dummy", online_quantization="nvfp4_online")
        with (
            patch("sglang.srt.arg_groups.serving_hook.get_device", return_value="cuda"),
            self.assertNoLogs("sglang.srt.utils.log_utils", level="WARNING"),
        ):
            handle_missing_default_values(sa2)
        self.assertEqual(resolution_result(sa2, "online_quantization"), "nvfp4")

    def test_unquant_alone_and_conflict_with_online_quantization(self):
        sa_unquant = ServerArgs(model_path="dummy", quantization="unquant")
        with patch(
            "sglang.srt.arg_groups.serving_hook.get_device", return_value="cuda"
        ):
            handle_missing_default_values(sa_unquant)
        self.assertIsNone(resolution_result(sa_unquant, "quantization"))
        self.assertTrue(sa_unquant._quantization_explicitly_unset)

        sa_conflict = ServerArgs(
            model_path="dummy", quantization="unquant", online_quantization="fp8"
        )
        with (
            patch("sglang.srt.arg_groups.serving_hook.get_device", return_value="cuda"),
            self.assertRaisesRegex(ValueError, "unquant"),
        ):
            handle_missing_default_values(sa_conflict)

    def test_dual_flag_conflict_and_whitelist_in_server_args_resolution(self):
        for quant, online_quant in (("awq", "fp8"), ("fp8", "fp8"), ("gptq", "nvfp4")):
            with self.subTest(quant=quant, online_quant=online_quant):
                sa = ServerArgs(
                    model_path="dummy",
                    quantization=quant,
                    online_quantization=online_quant,
                )
                with (
                    patch(
                        "sglang.srt.arg_groups.serving_hook.get_device",
                        return_value="cuda",
                    ),
                    self.assertRaises(ValueError),
                ):
                    handle_missing_default_values(sa)

        for quant, online_quant in (
            ("fp8", "nvfp4"),
            ("modelopt_fp4", "quark_mxfp4"),
        ):
            with self.subTest(quant=quant, online_quant=online_quant):
                sa = ServerArgs(
                    model_path="dummy",
                    quantization=quant,
                    online_quantization=online_quant,
                )
                with patch(
                    "sglang.srt.arg_groups.serving_hook.get_device",
                    return_value="cuda",
                ):
                    handle_missing_default_values(sa)
                self.assertEqual(resolution_result(sa, "quantization"), quant)
                self.assertEqual(
                    resolution_result(sa, "online_quantization"), online_quant
                )

    def test_moe_runner_backend_constraints_accept_online_quantization(self):
        sa_nvfp4 = ServerArgs(model_path="dummy", online_quantization="nvfp4")
        with (
            patch("sglang.srt.arg_groups.serving_hook.get_device", return_value="cuda"),
            override_platform(is_cuda=True, is_sm100=True),
        ):
            handle_missing_default_values(sa_nvfp4)
            handle_moe_kernel_config(sa_nvfp4)
        self.assertEqual(
            resolution_result(sa_nvfp4, "moe_runner_backend"), "flashinfer_trtllm"
        )

        sa_mxfp8 = ServerArgs(model_path="dummy", online_quantization="mxfp8")
        with (
            patch("sglang.srt.arg_groups.serving_hook.get_device", return_value="cuda"),
            override_platform(is_cuda=True, is_sm100=True),
        ):
            handle_missing_default_values(sa_mxfp8)
            handle_moe_kernel_config(sa_mxfp8)
        self.assertEqual(
            resolution_result(sa_mxfp8, "moe_runner_backend"), "flashinfer_trtllm"
        )

    def test_legacy_pure_runtime_quantization_routes_and_warns_once(self):
        cases = (
            ("nvfp4_online", "nvfp4"),
            ("mxfp_w4a8", "mxfp_w4a8"),
            ("quark_mxfp4", "quark_mxfp4"),
        )
        for legacy_method, canonical in cases:
            with self.subTest(legacy_method=legacy_method):
                print_warning_once.cache_clear()
                sa = ServerArgs(model_path="dummy", quantization=legacy_method)
                with (
                    patch(
                        "sglang.srt.arg_groups.serving_hook.get_device",
                        return_value="cuda",
                    ),
                    self.assertLogs(
                        "sglang.srt.utils.log_utils", level="WARNING"
                    ) as logs,
                ):
                    handle_missing_default_values(sa)

                self.assertEqual(sa.quantization, legacy_method)
                self.assertIsNone(resolution_result(sa, "quantization"))
                self.assertEqual(
                    resolution_result(sa, "online_quantization"), canonical
                )
                self.assertEqual(len(logs.output), 1)
                self.assertIn(f"--online-quantization {canonical}", logs.output[0])

                sa2 = ServerArgs(model_path="dummy", quantization=legacy_method)
                with (
                    patch(
                        "sglang.srt.arg_groups.serving_hook.get_device",
                        return_value="cuda",
                    ),
                    self.assertNoLogs("sglang.srt.utils.log_utils", level="WARNING"),
                ):
                    handle_missing_default_values(sa2)
                self.assertIsNone(resolution_result(sa2, "quantization"))
                self.assertEqual(
                    resolution_result(sa2, "online_quantization"), canonical
                )

    def test_legacy_pure_runtime_prepare_server_args_and_moe_backend(self):
        with tempfile.TemporaryDirectory() as model_dir:
            _write_hf_checkpoint(model_dir)
            with (
                patch(
                    "sglang.srt.arg_groups.serving_hook.get_device",
                    return_value="cuda",
                ),
                override_platform(is_cuda=True, is_sm100=True),
                self.assertLogs("sglang.srt.utils.log_utils", level="WARNING") as logs,
            ):
                sa = prepare_server_args(
                    [
                        "--model-path",
                        model_dir,
                        "--device",
                        "cuda",
                        "--quantization",
                        "nvfp4_online",
                    ]
                )
                sa.resolve_once()
            self.assertEqual(sa.quantization, "nvfp4_online")
            self.assertIsNone(resolution_result(sa, "quantization"))
            self.assertEqual(resolution_result(sa, "online_quantization"), "nvfp4")
            self.assertEqual(
                resolution_result(sa, "moe_runner_backend"), "flashinfer_trtllm"
            )
            self.assertEqual(len(logs.output), 1)
            self.assertIn("--online-quantization nvfp4", logs.output[0])

    def test_legacy_pure_runtime_not_routed_when_online_quantization_set(self):
        for quant, online_quant in (
            ("nvfp4_online", "fp8"),
            ("nvfp4_online", "nvfp4"),
            ("mxfp_w4a8", "fp8"),
            ("quark_mxfp4", "nvfp4"),
        ):
            with self.subTest(quant=quant, online_quant=online_quant):
                sa = ServerArgs(
                    model_path="dummy",
                    quantization=quant,
                    online_quantization=online_quant,
                )
                with (
                    patch(
                        "sglang.srt.arg_groups.serving_hook.get_device",
                        return_value="cuda",
                    ),
                    self.assertRaises(ValueError),
                ):
                    handle_missing_default_values(sa)

    def test_closed_legacy_whitelist_rejects_new_runtime_only_methods(self):
        from sglang.srt.layers import quantization as quant_mod

        self.assertEqual(
            set(DEPRECATED_QUANTIZATION_TO_ONLINE),
            {"nvfp4_online", "mxfp_w4a8", "quark_mxfp4"},
        )
        with patch.dict(
            QUANTIZATION_METHODS,
            {
                "mxfp4": Mxfp4Config,
                "mlx_q4": MlxQuantizationConfig,
                "mlx_q8": MlxQuantizationConfig,
            },
        ):
            for choice in QUANTIZATION_CHOICES:
                if (
                    choice == "unquant"
                    or not quant_mod.is_quantization_method_supported(choice)
                ):
                    continue
                caps = quant_mod.get_quantization_capabilities(choice)
                if not caps.supports_offline and caps.supports_online:
                    self.assertIn(choice, DEPRECATED_QUANTIZATION_TO_ONLINE)

        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        with self.assertRaises(SystemExit):
            parser.parse_args(["--model-path", "dummy", "--quantization", "nvfp4"])

        sa_nvfp4 = ServerArgs(model_path="dummy", quantization="nvfp4")
        with (
            patch(
                "sglang.srt.arg_groups.serving_hook.get_device",
                return_value="cuda",
            ),
            self.assertRaisesRegex(ValueError, "--online-quantization nvfp4"),
        ):
            handle_missing_default_values(sa_nvfp4)

        sa_plugin = ServerArgs(model_path="dummy", quantization="custom_plugin_online")
        with (
            patch(
                "sglang.srt.arg_groups.serving_hook.get_device",
                return_value="cuda",
            ),
            patch.object(
                quant_mod.current_platform, "is_out_of_tree", return_value=True
            ),
            patch.object(
                quant_mod.current_platform,
                "get_quantization_config",
                side_effect=lambda name: (
                    _CustomPluginOnlineQuantConfig
                    if name == "custom_plugin_online"
                    else None
                ),
            ),
            self.assertRaisesRegex(
                ValueError, "--online-quantization custom_plugin_online"
            ),
        ):
            handle_missing_default_values(sa_plugin)


def _write_hf_checkpoint(
    directory: str | Path,
    *,
    quantization_config: dict | None = None,
    sidecar_quant_config: dict | None = None,
    modelslim_desc: dict | None = None,
    architectures: list[str] | None = None,
) -> str:
    path = Path(directory)
    config = {
        "architectures": architectures or ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "num_hidden_layers": 2,
        "vocab_size": 128,
        "torch_dtype": "bfloat16",
    }
    if quantization_config is not None:
        config["quantization_config"] = quantization_config
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    if sidecar_quant_config is not None:
        (path / "hf_quant_config.json").write_text(
            json.dumps(sidecar_quant_config), encoding="utf-8"
        )
    if modelslim_desc is not None:
        (path / "quant_model_description.json").write_text(
            json.dumps(modelslim_desc), encoding="utf-8"
        )
    return str(path)


class TestModelConfigOnlineProvenanceAndContract(CustomTestCase):
    def setUp(self):
        super().setUp()
        print_warning_once.cache_clear()
        self.addCleanup(print_warning_once.cache_clear)

    def test_full_precision_online_quantization_all_methods(self):
        mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
        cases = (
            ("fp8", "fp8", Fp8Config),
            ("mxfp8", "mxfp8", Fp8Config),
            ("mxfp4", "mxfp4", Mxfp4Config),
            ("nvfp4", "nvfp4", NvFp4OnlineConfig),
            ("nvfp4_online", "nvfp4", NvFp4OnlineConfig),
            ("mxfp_w4a8", "mxfp_w4a8", Mxfp4W4A8Config),
            ("quark_mxfp4", "quark_mxfp4", QuarkConfig),
            ("bitsandbytes", "bitsandbytes", BitsAndBytesConfig),
            ("mlx_q4", "mlx_q4", MlxQuantizationConfig),
            ("mlx_q8", "mlx_q8", MlxQuantizationConfig),
        )
        with (
            tempfile.TemporaryDirectory() as model_dir,
            patch.dict(
                QUANTIZATION_METHODS,
                {
                    "mxfp4": Mxfp4Config,
                    "mlx_q4": MlxQuantizationConfig,
                    "mlx_q8": MlxQuantizationConfig,
                },
            ),
        ):
            _write_hf_checkpoint(model_dir)
            for method, canonical, expected_cls in cases:
                with self.subTest(method=method):
                    sa = ServerArgs(
                        model_path=model_dir,
                        device="cuda",
                        online_quantization=method,
                    )
                    with patch(
                        "sglang.srt.arg_groups.serving_hook.get_device",
                        return_value="cuda",
                    ):
                        handle_missing_default_values(sa)
                    mc = ModelConfig.from_server_args(sa)
                    self.assertIsNone(mc.checkpoint_quantization)
                    self.assertEqual(mc.online_quantization, canonical)
                    self.assertEqual(mc.quantization, canonical)
                    self.assertEqual(
                        mc.quantization,
                        mc.online_quantization or mc.checkpoint_quantization,
                    )
                    self.assertEqual(
                        mc.get_quantization_config_log_str(),
                        f"quant={canonical} (online)",
                    )
                    qcfg = get_quant_config(mc, LoadConfig(), mapping)
                    self.assertIsInstance(qcfg, expected_cls)

    def test_offline_checkpoint_auto_and_explicit_provenance_no_warning(self):
        with tempfile.TemporaryDirectory() as model_dir:
            _write_hf_checkpoint(
                model_dir,
                quantization_config={
                    "quant_method": "fp8",
                    "activation_scheme": "dynamic",
                    "fmt": "e4m3",
                },
            )
            with self.assertNoLogs("sglang.srt.utils.log_utils", level="WARNING"):
                mc_auto = ModelConfig(model_path=model_dir)
                mc_explicit = ModelConfig(model_path=model_dir, quantization="fp8")

            for mc in (mc_auto, mc_explicit):
                self.assertEqual(mc.checkpoint_quantization, "fp8")
                self.assertIsNone(mc.online_quantization)
                self.assertEqual(mc.quantization, "fp8")
                self.assertEqual(
                    mc.get_quantization_config_log_str(), "quant=fp8, fmt=e4m3"
                )

        with tempfile.TemporaryDirectory() as ms_dir:
            _write_hf_checkpoint(
                ms_dir,
                modelslim_desc={"model_quant_type": "W8A8"},
            )
            mc_ms = ModelConfig(model_path=ms_dir)
            self.assertEqual(mc_ms.checkpoint_quantization, "modelslim")
            self.assertIsNone(mc_ms.online_quantization)
            self.assertEqual(mc_ms.quantization, "modelslim")
            self.assertEqual(mc_ms.get_quantization_config_log_str(), "quant=modelslim")

    def test_offline_checkpoint_plus_online_quantization_fail_fast(self):
        bad_cases = (
            ("awq", {"quant_method": "awq", "bits": 4}, None, "fp8"),
            ("fp8", {"quant_method": "fp8"}, None, "fp8"),
            ("gptq", {"quant_method": "gptq", "bits": 4}, None, "nvfp4"),
            ("awq_dual", {"quant_method": "awq", "bits": 4}, "awq", "nvfp4"),
        )
        for name, qcfg, cli_quant, online_quant in bad_cases:
            with (
                self.subTest(case=name),
                tempfile.TemporaryDirectory() as model_dir,
            ):
                _write_hf_checkpoint(model_dir, quantization_config=qcfg)
                with self.assertRaisesRegex(
                    ValueError, f"(?s){qcfg['quant_method']}.*{online_quant}"
                ):
                    ModelConfig(
                        model_path=model_dir,
                        quantization=cli_quant,
                        online_quantization=online_quant,
                    )

        with tempfile.TemporaryDirectory() as ms_dir:
            _write_hf_checkpoint(
                ms_dir,
                modelslim_desc={"model_quant_type": "W8A8"},
            )
            with self.assertRaisesRegex(ValueError, "(?s)modelslim.*mxfp_w4a8"):
                ModelConfig(model_path=ms_dir, online_quantization="mxfp_w4a8")

    def test_whitelisted_online_requantization_preserves_provenance_and_builds_config(
        self,
    ):
        # 1. Inline FP8 -> nvfp4 (and nvfp4_online alias)
        with tempfile.TemporaryDirectory() as model_dir:
            _write_hf_checkpoint(
                model_dir,
                quantization_config={
                    "quant_method": "fp8",
                    "activation_scheme": "dynamic",
                    "weight_block_size": [128, 128],
                },
            )
            for online_arg in ("nvfp4", "nvfp4_online"):
                with self.subTest(fp8_to=online_arg):
                    mc = ModelConfig(
                        model_path=model_dir, online_quantization=online_arg
                    )
                    self.assertEqual(mc.checkpoint_quantization, "fp8")
                    self.assertEqual(mc.online_quantization, "nvfp4")
                    self.assertEqual(mc.quantization, "nvfp4")
                    self.assertEqual(
                        mc.get_quantization_config_log_str(),
                        "quant=nvfp4 (online requant from fp8)",
                    )
                    qcfg = get_quant_config(mc, LoadConfig(), {})
                    self.assertIsInstance(qcfg, NvFp4OnlineConfig)
                    self.assertTrue(qcfg.is_checkpoint_fp8_serialized)
                    self.assertEqual(qcfg.weight_block_size, [128, 128])

            # Dual-flag whitelisted combination
            mc_dual = ModelConfig(
                model_path=model_dir, quantization="fp8", online_quantization="nvfp4"
            )
            self.assertEqual(mc_dual.checkpoint_quantization, "fp8")
            self.assertEqual(mc_dual.online_quantization, "nvfp4")
            self.assertEqual(mc_dual.quantization, "nvfp4")

            # Inline FP8 -> quark_mxfp4
            mc_quark = ModelConfig(
                model_path=model_dir, online_quantization="quark_mxfp4"
            )
            self.assertEqual(mc_quark.checkpoint_quantization, "fp8")
            self.assertEqual(mc_quark.online_quantization, "quark_mxfp4")
            self.assertEqual(mc_quark.quantization, "quark_mxfp4")
            qcfg_quark = get_quant_config(mc_quark, LoadConfig(), {})
            self.assertIsInstance(qcfg_quark, QuarkConfig)
            self.assertIsInstance(qcfg_quark.dequantization_config, Fp8Config)

        # 2. Sidecar hf_quant_config.json ModelOpt FP8 -> nvfp4
        with tempfile.TemporaryDirectory() as mo_fp8_dir:
            _write_hf_checkpoint(
                mo_fp8_dir,
                sidecar_quant_config={
                    "producer": {"name": "modelopt", "version": "0.29.0"},
                    "quantization": {"quant_algo": "FP8"},
                },
            )
            mc_mo_fp8 = ModelConfig(model_path=mo_fp8_dir, online_quantization="nvfp4")
            self.assertEqual(mc_mo_fp8.checkpoint_quantization, "modelopt_fp8")
            self.assertEqual(mc_mo_fp8.online_quantization, "nvfp4")
            self.assertEqual(mc_mo_fp8.quantization, "nvfp4")
            qcfg_mo_fp8 = get_quant_config(mc_mo_fp8, LoadConfig(), {})
            self.assertIsInstance(qcfg_mo_fp8, NvFp4OnlineConfig)
            self.assertTrue(qcfg_mo_fp8.is_checkpoint_fp8_serialized)

        # 3. Sidecar hf_quant_config.json ModelOpt NVFP4 -> quark_mxfp4
        with tempfile.TemporaryDirectory() as mo_nvfp4_dir:
            _write_hf_checkpoint(
                mo_nvfp4_dir,
                sidecar_quant_config={
                    "producer": {"name": "modelopt", "version": "0.29.0"},
                    "quantization": {"quant_algo": "NVFP4", "group_size": 16},
                },
            )
            mc_mo_nvfp4 = ModelConfig(
                model_path=mo_nvfp4_dir, online_quantization="quark_mxfp4"
            )
            self.assertEqual(mc_mo_nvfp4.checkpoint_quantization, "modelopt_fp4")
            self.assertEqual(mc_mo_nvfp4.online_quantization, "quark_mxfp4")
            self.assertEqual(mc_mo_nvfp4.quantization, "quark_mxfp4")
            qcfg_mo_nvfp4 = get_quant_config(mc_mo_nvfp4, LoadConfig(), {})
            self.assertIsInstance(qcfg_mo_nvfp4, QuarkConfig)
            self.assertIsInstance(
                qcfg_mo_nvfp4.dequantization_config, Nvfp4SourceConfig
            )

    def test_out_of_tree_plugin_end_to_end_cli_to_quant_config(self):
        from sglang.srt.layers import quantization as quant_mod

        original_choices = list(ONLINE_QUANTIZATION_CHOICES)
        self.addCleanup(
            lambda: ONLINE_QUANTIZATION_CHOICES.__setitem__(
                slice(None), original_choices
            )
        )
        add_online_quantization_method_choices(["custom_plugin_online"])

        with (
            tempfile.TemporaryDirectory() as model_dir,
            patch.object(
                quant_mod.current_platform, "is_out_of_tree", return_value=True
            ),
            patch.object(
                quant_mod.current_platform,
                "get_quantization_config",
                side_effect=lambda name: (
                    _CustomPluginOnlineQuantConfig
                    if name == "custom_plugin_online"
                    else None
                ),
            ),
            patch(
                "sglang.srt.arg_groups.serving_hook.get_device",
                return_value="cuda",
            ),
        ):
            _write_hf_checkpoint(model_dir)
            sa = prepare_server_args(
                [
                    "--model-path",
                    model_dir,
                    "--device",
                    "cuda",
                    "--online-quantization",
                    "custom_plugin_online",
                ]
            )
            handle_missing_default_values(sa)
            mc = ModelConfig.from_server_args(sa)
            self.assertIsNone(mc.checkpoint_quantization)
            self.assertEqual(mc.online_quantization, "custom_plugin_online")
            self.assertEqual(mc.quantization, "custom_plugin_online")
            qcfg = get_quant_config(mc, LoadConfig(), {"qkv": ["q"]})
            self.assertIsInstance(qcfg, _CustomPluginOnlineQuantConfig)
            self.assertEqual(qcfg.packed_modules_mapping, {"qkv": ["q"]})

    def test_flash_rl_sets_online_quantization_provenance(self):
        with tempfile.TemporaryDirectory() as model_dir:
            _write_hf_checkpoint(model_dir)
            mc = ModelConfig(model_path=model_dir, load_format="flash_rl")
            self.assertIsNone(mc.checkpoint_quantization)
            self.assertEqual(mc.online_quantization, "fp8")
            self.assertEqual(mc.quantization, "fp8")

    def test_python_api_rejects_pure_offline_or_unquant_with_online_quantization(self):
        with tempfile.TemporaryDirectory() as model_dir:
            _write_hf_checkpoint(model_dir)
            with self.assertRaisesRegex(ValueError, "does not support online"):
                ModelConfig(model_path=model_dir, online_quantization="awq")
            with self.assertRaisesRegex(ValueError, "unquant"):
                ModelConfig(
                    model_path=model_dir,
                    quantization="unquant",
                    online_quantization="fp8",
                )

    def test_legacy_pure_runtime_quantization_matches_online_quantization_config(self):
        mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
        cases = (
            ("nvfp4_online", "nvfp4", NvFp4OnlineConfig),
            ("mxfp_w4a8", "mxfp_w4a8", Mxfp4W4A8Config),
            ("quark_mxfp4", "quark_mxfp4", QuarkConfig),
        )
        with tempfile.TemporaryDirectory() as model_dir:
            _write_hf_checkpoint(model_dir)
            for legacy_method, canonical, expected_cls in cases:
                with self.subTest(legacy_method=legacy_method):
                    print_warning_once.cache_clear()
                    sa_legacy = ServerArgs(
                        model_path=model_dir,
                        device="cuda",
                        quantization=legacy_method,
                    )
                    with (
                        patch(
                            "sglang.srt.arg_groups.serving_hook.get_device",
                            return_value="cuda",
                        ),
                        self.assertLogs(
                            "sglang.srt.utils.log_utils", level="WARNING"
                        ) as logs,
                    ):
                        handle_missing_default_values(sa_legacy)
                    self.assertEqual(len(logs.output), 1)
                    self.assertIn(f"--online-quantization {canonical}", logs.output[0])

                    with self.assertNoLogs(
                        "sglang.srt.utils.log_utils", level="WARNING"
                    ):
                        mc_legacy = ModelConfig.from_server_args(sa_legacy)

                    sa_new = ServerArgs(
                        model_path=model_dir,
                        device="cuda",
                        online_quantization=canonical,
                    )
                    with patch(
                        "sglang.srt.arg_groups.serving_hook.get_device",
                        return_value="cuda",
                    ):
                        handle_missing_default_values(sa_new)
                    mc_new = ModelConfig.from_server_args(sa_new)

                    self.assertIsNone(mc_legacy.checkpoint_quantization)
                    self.assertEqual(mc_legacy.online_quantization, canonical)
                    self.assertEqual(mc_legacy.quantization, canonical)
                    self.assertEqual(
                        (
                            mc_legacy.checkpoint_quantization,
                            mc_legacy.online_quantization,
                            mc_legacy.quantization,
                        ),
                        (
                            mc_new.checkpoint_quantization,
                            mc_new.online_quantization,
                            mc_new.quantization,
                        ),
                    )
                    qcfg_legacy = get_quant_config(mc_legacy, LoadConfig(), mapping)
                    qcfg_new = get_quant_config(mc_new, LoadConfig(), mapping)
                    self.assertIsInstance(qcfg_legacy, expected_cls)
                    self.assertIs(type(qcfg_legacy), type(qcfg_new))
                    self.assertEqual(
                        qcfg_legacy.packed_modules_mapping,
                        qcfg_new.packed_modules_mapping,
                    )
                    self.assertEqual(qcfg_legacy.get_name(), qcfg_new.get_name())

        # Requantization sources routed from legacy --quantization
        with tempfile.TemporaryDirectory() as fp8_dir:
            _write_hf_checkpoint(
                fp8_dir,
                quantization_config={
                    "quant_method": "fp8",
                    "activation_scheme": "dynamic",
                    "weight_block_size": [128, 128],
                },
            )
            for legacy_method, canonical, expected_cls in (
                ("nvfp4_online", "nvfp4", NvFp4OnlineConfig),
                ("quark_mxfp4", "quark_mxfp4", QuarkConfig),
            ):
                with self.subTest(fp8_requant=legacy_method):
                    print_warning_once.cache_clear()
                    sa = ServerArgs(
                        model_path=fp8_dir,
                        device="cuda",
                        quantization=legacy_method,
                    )
                    with (
                        patch(
                            "sglang.srt.arg_groups.serving_hook.get_device",
                            return_value="cuda",
                        ),
                        self.assertLogs("sglang.srt.utils.log_utils", level="WARNING"),
                    ):
                        handle_missing_default_values(sa)
                    mc = ModelConfig.from_server_args(sa)
                    self.assertEqual(mc.checkpoint_quantization, "fp8")
                    self.assertEqual(mc.online_quantization, canonical)
                    self.assertEqual(mc.quantization, canonical)
                    self.assertIsInstance(
                        get_quant_config(mc, LoadConfig(), {}), expected_cls
                    )

        with tempfile.TemporaryDirectory() as mo_fp8_dir:
            _write_hf_checkpoint(
                mo_fp8_dir,
                sidecar_quant_config={
                    "producer": {"name": "modelopt", "version": "0.29.0"},
                    "quantization": {"quant_algo": "FP8"},
                },
            )
            print_warning_once.cache_clear()
            sa_mo_fp8 = ServerArgs(
                model_path=mo_fp8_dir,
                device="cuda",
                quantization="nvfp4_online",
            )
            with (
                patch(
                    "sglang.srt.arg_groups.serving_hook.get_device",
                    return_value="cuda",
                ),
                self.assertLogs("sglang.srt.utils.log_utils", level="WARNING"),
            ):
                handle_missing_default_values(sa_mo_fp8)
            mc_mo_fp8 = ModelConfig.from_server_args(sa_mo_fp8)
            self.assertEqual(mc_mo_fp8.checkpoint_quantization, "modelopt_fp8")
            self.assertEqual(mc_mo_fp8.online_quantization, "nvfp4")
            self.assertEqual(mc_mo_fp8.quantization, "nvfp4")
            qcfg_mo_fp8 = get_quant_config(mc_mo_fp8, LoadConfig(), {})
            self.assertIsInstance(qcfg_mo_fp8, NvFp4OnlineConfig)
            self.assertTrue(qcfg_mo_fp8.is_checkpoint_fp8_serialized)

        with tempfile.TemporaryDirectory() as mo_nvfp4_dir:
            _write_hf_checkpoint(
                mo_nvfp4_dir,
                sidecar_quant_config={
                    "producer": {"name": "modelopt", "version": "0.29.0"},
                    "quantization": {"quant_algo": "NVFP4", "group_size": 16},
                },
            )
            print_warning_once.cache_clear()
            sa_mo_nvfp4 = ServerArgs(
                model_path=mo_nvfp4_dir,
                device="cuda",
                quantization="quark_mxfp4",
            )
            with (
                patch(
                    "sglang.srt.arg_groups.serving_hook.get_device",
                    return_value="cuda",
                ),
                self.assertLogs("sglang.srt.utils.log_utils", level="WARNING"),
            ):
                handle_missing_default_values(sa_mo_nvfp4)
            mc_mo_nvfp4 = ModelConfig.from_server_args(sa_mo_nvfp4)
            self.assertEqual(mc_mo_nvfp4.checkpoint_quantization, "modelopt_fp4")
            self.assertEqual(mc_mo_nvfp4.online_quantization, "quark_mxfp4")
            self.assertEqual(mc_mo_nvfp4.quantization, "quark_mxfp4")
            qcfg_mo_nvfp4 = get_quant_config(mc_mo_nvfp4, LoadConfig(), {})
            self.assertIsInstance(qcfg_mo_nvfp4, QuarkConfig)
            self.assertIsInstance(
                qcfg_mo_nvfp4.dequantization_config, Nvfp4SourceConfig
            )

    def test_legacy_dual_mode_quantization_routes_on_bf16_and_skips_offline(self):
        mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
        dual_mode_cases = (
            ("fp8", Fp8Config),
            ("mxfp8", Fp8Config),
            ("mxfp4", Mxfp4Config),
            ("bitsandbytes", BitsAndBytesConfig),
            ("mlx_q4", MlxQuantizationConfig),
            ("mlx_q8", MlxQuantizationConfig),
        )
        with (
            tempfile.TemporaryDirectory() as model_dir,
            patch.dict(
                QUANTIZATION_METHODS,
                {
                    "mxfp4": Mxfp4Config,
                    "mlx_q4": MlxQuantizationConfig,
                    "mlx_q8": MlxQuantizationConfig,
                },
            ),
        ):
            _write_hf_checkpoint(model_dir)
            for method, expected_cls in dual_mode_cases:
                with self.subTest(mode="bf16", method=method):
                    print_warning_once.cache_clear()
                    sa = ServerArgs(
                        model_path=model_dir,
                        device="cuda",
                        quantization=method,
                    )
                    with (
                        patch(
                            "sglang.srt.arg_groups.serving_hook.get_device",
                            return_value="cuda",
                        ),
                        self.assertNoLogs(
                            "sglang.srt.utils.log_utils", level="WARNING"
                        ),
                    ):
                        handle_missing_default_values(sa)
                    self.assertEqual(resolution_result(sa, "quantization"), method)
                    self.assertIsNone(resolution_result(sa, "online_quantization"))

                    with self.assertLogs(
                        "sglang.srt.utils.log_utils", level="WARNING"
                    ) as logs:
                        mc_legacy = ModelConfig.from_server_args(sa)
                    self.assertEqual(len(logs.output), 1)
                    self.assertIn(f"--online-quantization {method}", logs.output[0])

                    with self.assertNoLogs(
                        "sglang.srt.utils.log_utils", level="WARNING"
                    ):
                        ModelConfig.from_server_args(sa)

                    mc_new = ModelConfig(
                        model_path=model_dir, online_quantization=method
                    )
                    self.assertIsNone(mc_legacy.checkpoint_quantization)
                    self.assertEqual(mc_legacy.online_quantization, method)
                    self.assertEqual(mc_legacy.quantization, method)
                    self.assertEqual(
                        (
                            mc_legacy.checkpoint_quantization,
                            mc_legacy.online_quantization,
                            mc_legacy.quantization,
                        ),
                        (
                            mc_new.checkpoint_quantization,
                            mc_new.online_quantization,
                            mc_new.quantization,
                        ),
                    )
                    qcfg_legacy = get_quant_config(mc_legacy, LoadConfig(), mapping)
                    qcfg_new = get_quant_config(mc_new, LoadConfig(), mapping)
                    self.assertIsInstance(qcfg_legacy, expected_cls)
                    self.assertIs(type(qcfg_legacy), type(qcfg_new))
                    self.assertEqual(
                        qcfg_legacy.packed_modules_mapping,
                        qcfg_new.packed_modules_mapping,
                    )
                    self.assertEqual(qcfg_legacy.get_name(), qcfg_new.get_name())

            offline_cases = (
                (
                    "fp8_inline",
                    "fp8",
                    {
                        "quant_method": "fp8",
                        "activation_scheme": "dynamic",
                        "fmt": "e4m3",
                    },
                    None,
                ),
                (
                    "mxfp8_inline",
                    "mxfp8",
                    {"quant_method": "mxfp8", "activation_scheme": "dynamic"},
                    None,
                ),
                (
                    "mxfp8_sidecar",
                    "mxfp8",
                    None,
                    {
                        "producer": {"name": "modelopt", "version": "0.29.0"},
                        "quantization": {"quant_algo": "MXFP8"},
                    },
                ),
                ("mxfp4_inline", "mxfp4", {"quant_method": "mxfp4"}, None),
                (
                    "bnb_inline",
                    "bitsandbytes",
                    {"quant_method": "bitsandbytes", "load_in_4bit": True},
                    None,
                ),
                ("mlx_q4_inline", "mlx_q4", {"group_size": 64, "bits": 4}, None),
                ("mlx_q8_inline", "mlx_q8", {"group_size": 64, "bits": 8}, None),
            )
            for case_name, method, inline_cfg, sidecar_cfg in offline_cases:
                with (
                    self.subTest(mode="offline", case=case_name),
                    tempfile.TemporaryDirectory() as offline_dir,
                ):
                    print_warning_once.cache_clear()
                    _write_hf_checkpoint(
                        offline_dir,
                        quantization_config=inline_cfg,
                        sidecar_quant_config=sidecar_cfg,
                    )
                    sa = ServerArgs(
                        model_path=offline_dir,
                        device="cuda",
                        quantization=method,
                    )
                    with (
                        patch(
                            "sglang.srt.arg_groups.serving_hook.get_device",
                            return_value="cuda",
                        ),
                        self.assertNoLogs(
                            "sglang.srt.utils.log_utils", level="WARNING"
                        ),
                    ):
                        handle_missing_default_values(sa)
                        mc_offline = ModelConfig.from_server_args(sa)
                    self.assertEqual(mc_offline.checkpoint_quantization, method)
                    self.assertIsNone(mc_offline.online_quantization)
                    self.assertEqual(mc_offline.quantization, method)

    def test_legacy_modelopt_fp4_online_warning_and_offline_silence(self):
        from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config
        from sglang.srt.layers.quantization.nvfp4_online import (
            _ModelOptFp4OnlineConfig,
        )

        # 1. BF16 checkpoint -> legacy online MoE path + warning pointing to nvfp4
        with tempfile.TemporaryDirectory() as bf16_dir:
            _write_hf_checkpoint(bf16_dir)
            print_warning_once.cache_clear()
            sa_bf16 = ServerArgs(
                model_path=bf16_dir,
                device="cuda",
                quantization="modelopt_fp4",
            )
            with (
                patch(
                    "sglang.srt.arg_groups.serving_hook.get_device",
                    return_value="cuda",
                ),
                self.assertNoLogs("sglang.srt.utils.log_utils", level="WARNING"),
            ):
                handle_missing_default_values(sa_bf16)

            with self.assertLogs("sglang.srt.utils.log_utils", level="WARNING") as logs:
                mc_bf16 = ModelConfig.from_server_args(sa_bf16)
            self.assertEqual(len(logs.output), 1)
            self.assertIn("--online-quantization nvfp4", logs.output[0])
            self.assertIsNone(mc_bf16.checkpoint_quantization)
            self.assertEqual(mc_bf16.online_quantization, "modelopt_fp4")
            self.assertEqual(mc_bf16.quantization, "modelopt_fp4")
            qcfg_bf16 = get_quant_config(mc_bf16, LoadConfig(), {})
            self.assertIsInstance(qcfg_bf16, _ModelOptFp4OnlineConfig)
            self.assertEqual(qcfg_bf16.get_name(), "modelopt_fp4")
            self.assertFalse(qcfg_bf16.is_checkpoint_nvfp4_serialized)
            self.assertFalse(qcfg_bf16.use_per_token_activation)

        # 2. FP8 checkpoint -> legacy online MoE requant + warning pointing to nvfp4
        with tempfile.TemporaryDirectory() as fp8_dir:
            _write_hf_checkpoint(
                fp8_dir,
                quantization_config={
                    "quant_method": "fp8",
                    "activation_scheme": "dynamic",
                    "weight_block_size": [128, 128],
                },
            )
            print_warning_once.cache_clear()
            sa_fp8 = ServerArgs(
                model_path=fp8_dir,
                device="cuda",
                quantization="modelopt_fp4",
            )
            with patch(
                "sglang.srt.arg_groups.serving_hook.get_device",
                return_value="cuda",
            ):
                handle_missing_default_values(sa_fp8)

            with self.assertLogs("sglang.srt.utils.log_utils", level="WARNING") as logs:
                mc_fp8 = ModelConfig.from_server_args(sa_fp8)
            self.assertEqual(len(logs.output), 1)
            self.assertIn("--online-quantization nvfp4", logs.output[0])
            self.assertEqual(mc_fp8.checkpoint_quantization, "fp8")
            self.assertEqual(mc_fp8.online_quantization, "modelopt_fp4")
            self.assertEqual(mc_fp8.quantization, "modelopt_fp4")
            qcfg_fp8 = get_quant_config(mc_fp8, LoadConfig(), {})
            self.assertIsInstance(qcfg_fp8, _ModelOptFp4OnlineConfig)
            self.assertTrue(qcfg_fp8.is_checkpoint_fp8_serialized)
            self.assertFalse(qcfg_fp8.use_per_token_activation)

        # 3. Offline ModelOpt FP4 checkpoints -> silent offline path
        offline_variants = (
            (
                "sidecar_nvfp4",
                None,
                {
                    "producer": {"name": "modelopt", "version": "0.29.0"},
                    "quantization": {"quant_algo": "NVFP4", "group_size": 16},
                },
            ),
            (
                "inline_nvfp4",
                {"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": 16},
                None,
            ),
            ("inline_generic_modelopt", {"quant_method": "modelopt"}, None),
        )
        for name, inline_cfg, sidecar_cfg in offline_variants:
            with (
                self.subTest(offline_variant=name),
                tempfile.TemporaryDirectory() as mo_dir,
            ):
                print_warning_once.cache_clear()
                _write_hf_checkpoint(
                    mo_dir,
                    quantization_config=inline_cfg,
                    sidecar_quant_config=sidecar_cfg,
                )
                sa_offline = ServerArgs(
                    model_path=mo_dir,
                    device="cuda",
                    quantization="modelopt_fp4",
                )
                with (
                    patch(
                        "sglang.srt.arg_groups.serving_hook.get_device",
                        return_value="cuda",
                    ),
                    self.assertNoLogs("sglang.srt.utils.log_utils", level="WARNING"),
                ):
                    handle_missing_default_values(sa_offline)
                    mc_offline = ModelConfig.from_server_args(sa_offline)
                self.assertEqual(mc_offline.checkpoint_quantization, "modelopt_fp4")
                self.assertIsNone(mc_offline.online_quantization)
                self.assertEqual(mc_offline.quantization, "modelopt_fp4")
                if sidecar_cfg is not None or (
                    inline_cfg is not None and "quant_algo" in inline_cfg
                ):
                    qcfg_offline = get_quant_config(mc_offline, LoadConfig(), {})
                    self.assertIsInstance(qcfg_offline, ModelOptFp4Config)


if __name__ == "__main__":
    unittest.main()
