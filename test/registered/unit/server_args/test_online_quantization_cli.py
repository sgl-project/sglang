"""CPU-only unit tests for --online-quantization CLI, provenance, and conflict contracts."""

from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import msgspec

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
from sglang.srt.layers.quantization.npu_mxfp4_w4a4 import Mxfp4W4A4Config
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

    def test_draft_online_quantization_choices_and_unquant_isolation(self):
        dual_mode = ("fp8", "mxfp8", "mxfp4", "bitsandbytes", "mlx_q4", "mlx_q8")
        runtime_only = ("nvfp4", "nvfp4_online", "mxfp_w4a8", "quark_mxfp4")

        for method in (*dual_mode, *runtime_only, "unquant"):
            with self.subTest(axis="draft_online_quantization", method=method):
                sa = self._parse(
                    "--speculative-draft-model-online-quantization", method
                )
                self.assertEqual(sa.speculative_draft_model_online_quantization, method)

        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        for method in (
            "awq",
            "gptq",
            "modelslim",
            "gguf",
            "compressed-tensors",
            "modelopt_fp4",
        ):
            with self.subTest(rejected_method=method):
                with self.assertRaises(SystemExit):
                    parser.parse_args(
                        [
                            "--model-path",
                            "dummy",
                            "--speculative-draft-model-online-quantization",
                            method,
                        ]
                    )

        # `unquant` is valid on the draft flag, never on --online-quantization.
        with self.assertRaises(SystemExit):
            parser.parse_args(
                ["--model-path", "dummy", "--online-quantization", "unquant"]
            )

    def test_out_of_tree_plugin_extension_point_registers_online_choice(self):
        from sglang.srt.layers import quantization as quant_mod

        original_choices = list(ONLINE_QUANTIZATION_CHOICES)
        self.addCleanup(
            ONLINE_QUANTIZATION_CHOICES.__setitem__, slice(None), original_choices
        )
        add_online_quantization_method_choices(["custom_plugin_online"])

        sa = self._parse(
            "--online-quantization",
            "custom_plugin_online",
            "--speculative-draft-model-online-quantization",
            "custom_plugin_online",
        )
        self.assertEqual(sa.online_quantization, "custom_plugin_online")
        self.assertEqual(
            sa.speculative_draft_model_online_quantization, "custom_plugin_online"
        )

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
            override_platform(
                is_cuda=True,
                is_sm100=True,
                is_npu=False,
                is_xpu=False,
                is_hip=False,
            ),
        ):
            handle_missing_default_values(sa_nvfp4)
            handle_moe_kernel_config(sa_nvfp4)
        self.assertEqual(
            resolution_result(sa_nvfp4, "moe_runner_backend"), "flashinfer_trtllm"
        )

        sa_mxfp8 = ServerArgs(model_path="dummy", online_quantization="mxfp8")
        with (
            patch("sglang.srt.arg_groups.serving_hook.get_device", return_value="cuda"),
            override_platform(
                is_cuda=True,
                is_sm100=True,
                is_npu=False,
                is_xpu=False,
                is_hip=False,
            ),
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
                override_platform(
                    is_cuda=True,
                    is_sm100=True,
                    is_npu=False,
                    is_xpu=False,
                    is_hip=False,
                ),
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

    def test_draft_online_quantization_inheritance_and_opt_out(self):
        # 1. Default inheritance from target --online-quantization
        sa_inherit = ServerArgs(model_path="dummy", online_quantization="fp8")
        with patch(
            "sglang.srt.arg_groups.serving_hook.get_device", return_value="cuda"
        ):
            handle_missing_default_values(sa_inherit)
        self.assertEqual(
            resolution_result(
                sa_inherit, "speculative_draft_model_online_quantization"
            ),
            "fp8",
        )
        self.assertIs(
            resolution_result(
                sa_inherit, "_speculative_draft_online_quantization_explicitly_set"
            ),
            False,
        )

        # 2. Target alias inheritance warns once for target and inherits canonical name
        print_warning_once.cache_clear()
        sa_alias = ServerArgs(model_path="dummy", online_quantization="nvfp4_online")
        with (
            patch("sglang.srt.arg_groups.serving_hook.get_device", return_value="cuda"),
            self.assertLogs("sglang.srt.utils.log_utils", level="WARNING") as logs,
        ):
            handle_missing_default_values(sa_alias)
        self.assertEqual(len(logs.output), 1)
        self.assertIn("--online-quantization nvfp4", logs.output[0])
        self.assertEqual(resolution_result(sa_alias, "online_quantization"), "nvfp4")
        self.assertEqual(
            resolution_result(sa_alias, "speculative_draft_model_online_quantization"),
            "nvfp4",
        )
        self.assertIs(
            resolution_result(
                sa_alias, "_speculative_draft_online_quantization_explicitly_set"
            ),
            False,
        )

        # 3. Target legacy pure-runtime routing propagates to draft online field
        print_warning_once.cache_clear()
        sa_legacy_target = ServerArgs(model_path="dummy", quantization="nvfp4_online")
        with (
            patch("sglang.srt.arg_groups.serving_hook.get_device", return_value="cuda"),
            self.assertLogs("sglang.srt.utils.log_utils", level="WARNING") as logs,
        ):
            handle_missing_default_values(sa_legacy_target)
        self.assertEqual(len(logs.output), 1)
        self.assertIn("--online-quantization nvfp4", logs.output[0])
        self.assertIsNone(resolution_result(sa_legacy_target, "quantization"))
        self.assertEqual(
            resolution_result(sa_legacy_target, "online_quantization"), "nvfp4"
        )
        self.assertIsNone(
            resolution_result(sa_legacy_target, "speculative_draft_model_quantization")
        )
        self.assertEqual(
            resolution_result(
                sa_legacy_target, "speculative_draft_model_online_quantization"
            ),
            "nvfp4",
        )
        self.assertIs(
            resolution_result(
                sa_legacy_target,
                "_speculative_draft_online_quantization_explicitly_set",
            ),
            False,
        )

        # 4. Explicit unquant disables inheritance
        sa_unquant = ServerArgs(
            model_path="dummy",
            online_quantization="fp8",
            speculative_draft_model_online_quantization="unquant",
        )
        with patch(
            "sglang.srt.arg_groups.serving_hook.get_device", return_value="cuda"
        ):
            handle_missing_default_values(sa_unquant)
        self.assertEqual(resolution_result(sa_unquant, "online_quantization"), "fp8")
        self.assertIsNone(
            resolution_result(sa_unquant, "speculative_draft_model_online_quantization")
        )
        self.assertIs(
            resolution_result(
                sa_unquant, "_speculative_draft_online_quantization_explicitly_set"
            ),
            True,
        )

        # 5. Explicit draft override
        sa_override = ServerArgs(
            model_path="dummy",
            online_quantization="fp8",
            speculative_draft_model_online_quantization="mxfp8",
        )
        with patch(
            "sglang.srt.arg_groups.serving_hook.get_device", return_value="cuda"
        ):
            handle_missing_default_values(sa_override)
        self.assertEqual(
            resolution_result(
                sa_override, "speculative_draft_model_online_quantization"
            ),
            "mxfp8",
        )
        self.assertIs(
            resolution_result(
                sa_override, "_speculative_draft_online_quantization_explicitly_set"
            ),
            True,
        )

        # 6. Draft nvfp4_online alias normalization warns once with draft flag
        print_warning_once.cache_clear()
        sa_draft_alias = ServerArgs(
            model_path="dummy",
            speculative_draft_model_online_quantization="nvfp4_online",
        )
        with (
            patch("sglang.srt.arg_groups.serving_hook.get_device", return_value="cuda"),
            self.assertLogs("sglang.srt.utils.log_utils", level="WARNING") as logs,
        ):
            handle_missing_default_values(sa_draft_alias)
        self.assertEqual(len(logs.output), 1)
        self.assertIn(
            "--speculative-draft-model-online-quantization nvfp4", logs.output[0]
        )
        self.assertEqual(
            resolution_result(
                sa_draft_alias, "speculative_draft_model_online_quantization"
            ),
            "nvfp4",
        )
        self.assertIs(
            resolution_result(
                sa_draft_alias, "_speculative_draft_online_quantization_explicitly_set"
            ),
            True,
        )

    def test_draft_online_quantization_explicitness_survives_round_trips(self):
        cases = (
            (
                "inherited",
                dict(online_quantization="fp8"),
                "fp8",
                False,
            ),
            (
                "explicit_override",
                dict(
                    online_quantization="fp8",
                    speculative_draft_model_online_quantization="mxfp8",
                ),
                "mxfp8",
                True,
            ),
            (
                "explicit_unquant",
                dict(
                    online_quantization="fp8",
                    speculative_draft_model_online_quantization="unquant",
                ),
                None,
                True,
            ),
        )
        for name, kwargs, expected_draft, expected_explicit in cases:
            with self.subTest(case=name):
                sa = ServerArgs(model_path="dummy", **kwargs)
                with patch(
                    "sglang.srt.arg_groups.serving_hook.get_device",
                    return_value="cuda",
                ):
                    handle_missing_default_values(sa)

                self.assertEqual(
                    resolution_result(
                        sa, "speculative_draft_model_online_quantization"
                    ),
                    expected_draft,
                )
                self.assertIs(
                    resolution_result(
                        sa, "_speculative_draft_online_quantization_explicitly_set"
                    ),
                    expected_explicit,
                )

                # Raw field dict round-trip
                rebuilt_raw = ServerArgs(**msgspec.structs.asdict(sa))
                with patch(
                    "sglang.srt.arg_groups.serving_hook.get_device",
                    return_value="cuda",
                ):
                    handle_missing_default_values(rebuilt_raw)
                self.assertEqual(
                    resolution_result(
                        rebuilt_raw, "speculative_draft_model_online_quantization"
                    ),
                    expected_draft,
                )
                self.assertIs(
                    resolution_result(
                        rebuilt_raw,
                        "_speculative_draft_online_quantization_explicitly_set",
                    ),
                    expected_explicit,
                )

                # Resolved field dict round-trip (must not re-inherit on explicit unquant)
                resolved_fields = {
                    f.name: resolution_result(sa, f.name)
                    for f in msgspec.structs.fields(ServerArgs)
                }
                rebuilt_resolved = ServerArgs(**resolved_fields)
                with patch(
                    "sglang.srt.arg_groups.serving_hook.get_device",
                    return_value="cuda",
                ):
                    handle_missing_default_values(rebuilt_resolved)
                self.assertEqual(
                    resolution_result(
                        rebuilt_resolved, "speculative_draft_model_online_quantization"
                    ),
                    expected_draft,
                )
                self.assertIs(
                    resolution_result(
                        rebuilt_resolved,
                        "_speculative_draft_online_quantization_explicitly_set",
                    ),
                    expected_explicit,
                )

    def test_draft_cross_axis_isolation_and_dual_flag_validation(self):
        # Offline target + explicit draft online does not inherit target offline format
        # or conflict across axes.
        sa_off_target = ServerArgs(
            model_path="dummy",
            quantization="modelopt_fp4",
            speculative_draft_model_online_quantization="nvfp4",
        )
        with patch(
            "sglang.srt.arg_groups.serving_hook.get_device", return_value="cuda"
        ):
            handle_missing_default_values(sa_off_target)
        self.assertIsNone(
            resolution_result(sa_off_target, "speculative_draft_model_quantization")
        )
        self.assertEqual(
            resolution_result(
                sa_off_target, "speculative_draft_model_online_quantization"
            ),
            "nvfp4",
        )
        self.assertIs(
            resolution_result(
                sa_off_target, "_speculative_draft_quantization_explicitly_set"
            ),
            False,
        )
        self.assertIs(
            resolution_result(
                sa_off_target, "_speculative_draft_online_quantization_explicitly_set"
            ),
            True,
        )

        # Online target + explicit draft offline/unquant does not inherit target online_quantization.
        for draft_quant in ("unquant", "awq"):
            with self.subTest(draft_quant=draft_quant):
                sa_draft_off = ServerArgs(
                    model_path="dummy",
                    online_quantization="fp8",
                    speculative_draft_model_quantization=draft_quant,
                )
                with patch(
                    "sglang.srt.arg_groups.serving_hook.get_device",
                    return_value="cuda",
                ):
                    handle_missing_default_values(sa_draft_off)
                self.assertIsNone(
                    resolution_result(
                        sa_draft_off, "speculative_draft_model_online_quantization"
                    )
                )
                self.assertIs(
                    resolution_result(
                        sa_draft_off, "_speculative_draft_quantization_explicitly_set"
                    ),
                    True,
                )

        # Conflicting draft dual flags fail fast; whitelisted requant pair succeeds.
        for draft_quant, draft_online in (
            ("unquant", "fp8"),
            ("awq", "fp8"),
            ("nvfp4_online", "unquant"),
            ("nvfp4_online", "fp8"),
        ):
            with self.subTest(draft_quant=draft_quant, draft_online=draft_online):
                sa_conflict = ServerArgs(
                    model_path="dummy",
                    speculative_draft_model_quantization=draft_quant,
                    speculative_draft_model_online_quantization=draft_online,
                )
                with (
                    patch(
                        "sglang.srt.arg_groups.serving_hook.get_device",
                        return_value="cuda",
                    ),
                    self.assertRaises(ValueError),
                ):
                    handle_missing_default_values(sa_conflict)

        sa_requant = ServerArgs(
            model_path="dummy",
            speculative_draft_model_quantization="fp8",
            speculative_draft_model_online_quantization="nvfp4",
        )
        with patch(
            "sglang.srt.arg_groups.serving_hook.get_device", return_value="cuda"
        ):
            handle_missing_default_values(sa_requant)
        self.assertEqual(
            resolution_result(sa_requant, "speculative_draft_model_quantization"),
            "fp8",
        )
        self.assertEqual(
            resolution_result(
                sa_requant, "speculative_draft_model_online_quantization"
            ),
            "nvfp4",
        )

    def test_legacy_draft_pure_runtime_quantization_routes_and_rejects_non_whitelist(
        self,
    ):
        from sglang.srt.layers import quantization as quant_mod

        for legacy_method, canonical in (
            ("nvfp4_online", "nvfp4"),
            ("mxfp_w4a8", "mxfp_w4a8"),
            ("quark_mxfp4", "quark_mxfp4"),
        ):
            with self.subTest(legacy_method=legacy_method):
                print_warning_once.cache_clear()
                sa = ServerArgs(
                    model_path="dummy",
                    speculative_draft_model_quantization=legacy_method,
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
                    handle_missing_default_values(sa)

                self.assertEqual(len(logs.output), 1)
                self.assertIn("--speculative-draft-model-quantization", logs.output[0])
                self.assertIn(
                    f"--speculative-draft-model-online-quantization {canonical}",
                    logs.output[0],
                )
                self.assertIsNone(
                    resolution_result(sa, "speculative_draft_model_quantization")
                )
                self.assertEqual(
                    resolution_result(
                        sa, "speculative_draft_model_online_quantization"
                    ),
                    canonical,
                )
                self.assertIs(
                    resolution_result(
                        sa, "_speculative_draft_quantization_explicitly_set"
                    ),
                    False,
                )
                self.assertIs(
                    resolution_result(
                        sa, "_speculative_draft_online_quantization_explicitly_set"
                    ),
                    True,
                )

                # Second invocation does not re-emit warning
                sa2 = ServerArgs(
                    model_path="dummy",
                    speculative_draft_model_quantization=legacy_method,
                )
                with (
                    patch(
                        "sglang.srt.arg_groups.serving_hook.get_device",
                        return_value="cuda",
                    ),
                    self.assertNoLogs("sglang.srt.utils.log_utils", level="WARNING"),
                ):
                    handle_missing_default_values(sa2)

        sa_nvfp4 = ServerArgs(
            model_path="dummy", speculative_draft_model_quantization="nvfp4"
        )
        with (
            patch("sglang.srt.arg_groups.serving_hook.get_device", return_value="cuda"),
            self.assertRaisesRegex(
                ValueError, "--speculative-draft-model-online-quantization nvfp4"
            ),
        ):
            handle_missing_default_values(sa_nvfp4)

        sa_plugin = ServerArgs(
            model_path="dummy",
            speculative_draft_model_quantization="custom_plugin_online",
        )
        with (
            patch("sglang.srt.arg_groups.serving_hook.get_device", return_value="cuda"),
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
                ValueError,
                "--speculative-draft-model-online-quantization custom_plugin_online",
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
    model_type: str | None = None,
) -> str:
    path = Path(directory)
    config = {
        "architectures": architectures or ["LlamaForCausalLM"],
        "model_type": model_type or "llama",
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

    def test_draft_online_quantization_inheritance_and_unquant_in_model_config(self):
        with tempfile.TemporaryDirectory() as bf16_dir:
            _write_hf_checkpoint(bf16_dir)

            # 1. Inherited from target --online-quantization fp8
            sa_inherit = ServerArgs(
                model_path=bf16_dir,
                device="cuda",
                online_quantization="fp8",
            )
            with patch(
                "sglang.srt.arg_groups.serving_hook.get_device", return_value="cuda"
            ):
                handle_missing_default_values(sa_inherit)
            mc_draft_inherit = ModelConfig.from_server_args(
                sa_inherit, is_draft_model=True
            )
            self.assertIsNone(mc_draft_inherit.checkpoint_quantization)
            self.assertEqual(mc_draft_inherit.online_quantization, "fp8")
            self.assertEqual(mc_draft_inherit.quantization, "fp8")
            self.assertFalse(mc_draft_inherit.is_draft_online_quantization_explicit)
            self.assertIsInstance(
                get_quant_config(mc_draft_inherit, LoadConfig(), {}), Fp8Config
            )

            # 2. Opted out via --speculative-draft-model-online-quantization unquant
            sa_unquant = ServerArgs(
                model_path=bf16_dir,
                device="cuda",
                online_quantization="fp8",
                speculative_draft_model_online_quantization="unquant",
            )
            with patch(
                "sglang.srt.arg_groups.serving_hook.get_device", return_value="cuda"
            ):
                handle_missing_default_values(sa_unquant)
            mc_draft_unquant = ModelConfig.from_server_args(
                sa_unquant, is_draft_model=True
            )
            self.assertIsNone(mc_draft_unquant.checkpoint_quantization)
            self.assertIsNone(mc_draft_unquant.online_quantization)
            self.assertIsNone(mc_draft_unquant.quantization)
            self.assertTrue(mc_draft_unquant.is_draft_online_quantization_explicit)

    def test_embedded_unquantized_mtp_draft_explicit_online_on_offline_modelopt(self):
        checkpoints = (
            (
                "sidecar_modelopt_fp4",
                None,
                {
                    "producer": {"name": "modelopt", "version": "0.29.0"},
                    "quantization": {"quant_algo": "NVFP4", "group_size": 16},
                },
            ),
            (
                "inline_modelopt_mixed",
                {
                    "quant_method": "modelopt",
                    "quant_algo": "MIXED_PRECISION",
                    "quantized_layers": {
                        "model.layers.0.mlp.experts": {
                            "quant_algo": "NVFP4",
                            "group_size": 16,
                        }
                    },
                },
                None,
            ),
        )
        for ckpt_name, inline_cfg, sidecar_cfg in checkpoints:
            with tempfile.TemporaryDirectory() as ckpt_dir:
                _write_hf_checkpoint(
                    ckpt_dir,
                    quantization_config=inline_cfg,
                    sidecar_quant_config=sidecar_cfg,
                )

                for label, extra_kwargs, expected_method, expected_cls in (
                    (
                        "explicit_nvfp4",
                        {"speculative_draft_model_online_quantization": "nvfp4"},
                        "nvfp4",
                        NvFp4OnlineConfig,
                    ),
                    (
                        "explicit_fp8",
                        {"speculative_draft_model_online_quantization": "fp8"},
                        "fp8",
                        Fp8Config,
                    ),
                    (
                        "legacy_nvfp4_online",
                        {"speculative_draft_model_quantization": "nvfp4_online"},
                        "nvfp4",
                        NvFp4OnlineConfig,
                    ),
                ):
                    with self.subTest(checkpoint=ckpt_name, case=label):
                        print_warning_once.cache_clear()
                        sa = ServerArgs(
                            model_path=ckpt_dir,
                            device="cuda",
                            **extra_kwargs,
                        )
                        with patch(
                            "sglang.srt.arg_groups.serving_hook.get_device",
                            return_value="cuda",
                        ):
                            handle_missing_default_values(sa)
                        mc_draft = ModelConfig.from_server_args(sa, is_draft_model=True)
                        self.assertIsNone(mc_draft.checkpoint_quantization)
                        self.assertEqual(mc_draft.online_quantization, expected_method)
                        self.assertEqual(mc_draft.quantization, expected_method)
                        self.assertTrue(mc_draft.is_draft_online_quantization_explicit)
                        qcfg = get_quant_config(mc_draft, LoadConfig(), {})
                        self.assertIsInstance(qcfg, expected_cls)

                # Inherited (non-explicit) online_quantization on offline modelopt_fp4
                # draft checkpoint still fails fast.
                if ckpt_name == "sidecar_modelopt_fp4":
                    sa_inherited_conflict = ServerArgs(
                        model_path=ckpt_dir,
                        device="cuda",
                        online_quantization="fp8",
                    )
                    with patch(
                        "sglang.srt.arg_groups.serving_hook.get_device",
                        return_value="cuda",
                    ):
                        handle_missing_default_values(sa_inherited_conflict)
                    with self.assertRaises(ValueError):
                        ModelConfig.from_server_args(
                            sa_inherited_conflict, is_draft_model=True
                        )

    def test_draft_quark_mtp_explicit_online_on_hip(self):
        with tempfile.TemporaryDirectory() as ckpt_dir:
            _write_hf_checkpoint(
                ckpt_dir,
                architectures=["Qwen3_5ForCausalLMMTP"],
                model_type="qwen3_5_moe",
                quantization_config={
                    "quant_method": "quark",
                    "exclude": ["mtp.layers.0.mlp.experts.0.gate_proj"],
                },
            )
            sa = ServerArgs(
                model_path=ckpt_dir,
                device="cuda",
                speculative_draft_model_online_quantization="quark_mxfp4",
            )
            with (
                patch(
                    "sglang.srt.arg_groups.serving_hook.get_device",
                    return_value="cuda",
                ),
                patch(
                    "sglang.srt.configs.model_config.is_hip",
                    return_value=True,
                ),
                patch(
                    "sglang.srt.configs.model_config.is_gfx95_supported",
                    return_value=True,
                ),
                patch(
                    "sglang.srt.layers.quantization.quark.quark.is_hip",
                    return_value=True,
                ),
            ):
                handle_missing_default_values(sa)
                mc_draft = ModelConfig.from_server_args(sa, is_draft_model=True)
                qcfg = get_quant_config(mc_draft, LoadConfig(), {})
            self.assertEqual(mc_draft.checkpoint_quantization, "quark")
            self.assertEqual(mc_draft.online_quantization, "quark_mxfp4")
            self.assertEqual(mc_draft.quantization, "quark_mxfp4")
            self.assertTrue(mc_draft.is_draft_online_quantization_explicit)
            self.assertIsInstance(qcfg, QuarkConfig)
            self.assertEqual(qcfg.online_scheme, "quark_mxfp4")

    def test_legacy_draft_dual_mode_warns_on_bf16_and_resolves_online(self):
        with tempfile.TemporaryDirectory() as bf16_dir:
            _write_hf_checkpoint(bf16_dir)
            print_warning_once.cache_clear()
            sa = ServerArgs(
                model_path=bf16_dir,
                device="cuda",
                speculative_draft_model_quantization="fp8",
            )
            with (
                patch(
                    "sglang.srt.arg_groups.serving_hook.get_device",
                    return_value="cuda",
                ),
                self.assertNoLogs("sglang.srt.utils.log_utils", level="WARNING"),
            ):
                handle_missing_default_values(sa)

            with self.assertLogs("sglang.srt.utils.log_utils", level="WARNING") as logs:
                mc_draft = ModelConfig.from_server_args(sa, is_draft_model=True)
            self.assertEqual(len(logs.output), 1)
            self.assertIn("--speculative-draft-model-quantization fp8", logs.output[0])
            self.assertIn(
                "--speculative-draft-model-online-quantization fp8", logs.output[0]
            )
            self.assertIsNone(mc_draft.checkpoint_quantization)
            self.assertEqual(mc_draft.online_quantization, "fp8")
            self.assertEqual(mc_draft.quantization, "fp8")

    def test_downstream_draft_online_quantization_readers(self):
        from sglang.srt.arg_groups.model_overrides.ergo import _ergo_overrides
        from sglang.srt.configs.model_execution import (
            ModelRole,
            resolve_model_execution_configs,
        )
        from sglang.srt.models.utils import npu_draft_quant_config
        from sglang.srt.runtime_context import get_context

        with tempfile.TemporaryDirectory() as bf16_dir:
            _write_hf_checkpoint(bf16_dir)
            sa_mlx = ServerArgs(
                model_path=bf16_dir,
                device="cuda",
                online_quantization="mlx_q4",
                speculative_draft_model_online_quantization="mlx_q8",
            )
            with (
                patch(
                    "sglang.srt.arg_groups.serving_hook.get_device",
                    return_value="cuda",
                ),
                patch.dict(
                    QUANTIZATION_METHODS,
                    {
                        "mlx_q4": MlxQuantizationConfig,
                        "mlx_q8": MlxQuantizationConfig,
                    },
                ),
            ):
                handle_missing_default_values(sa_mlx)
                mc_target = ModelConfig.from_server_args(sa_mlx, is_draft_model=False)
                mc_draft = ModelConfig.from_server_args(sa_mlx, is_draft_model=True)

            override = get_context().override_server_args(
                model_path=bf16_dir,
                online_quantization="mlx_q4",
                speculative_draft_model_online_quantization="mlx_q8",
            )
            override.install()
            try:
                with (
                    patch(
                        "sglang.srt.hardware_backend.mlx.runtime.use_mlx",
                        return_value=True,
                    ),
                    patch(
                        "sglang.srt.configs.model_execution.build_moe_backends",
                        return_value=None,
                    ),
                ):
                    exec_cfgs = resolve_model_execution_configs(
                        {
                            ModelRole.TARGET: mc_target,
                            ModelRole.DRAFT: mc_draft,
                        }
                    )
                self.assertEqual(exec_cfgs[ModelRole.TARGET].quantization, "mlx_q4")
                self.assertEqual(exec_cfgs[ModelRole.DRAFT].quantization, "mlx_q8")

                sentinel_qcfg = object()
                with patch("sglang.srt.models.utils.is_npu", return_value=True):
                    self.assertIs(
                        npu_draft_quant_config(mc_draft.hf_config, sentinel_qcfg),
                        sentinel_qcfg,
                    )
            finally:
                override.restore()

            # NPU draft without either draft quantization flag drops quant_config.
            override_unset = get_context().override_server_args(
                model_path=bf16_dir,
                speculative_draft_model_quantization=None,
                speculative_draft_model_online_quantization=None,
            )
            override_unset.install()
            try:
                with patch("sglang.srt.models.utils.is_npu", return_value=True):
                    self.assertIsNone(
                        npu_draft_quant_config(mc_draft.hf_config, object())
                    )
            finally:
                override_unset.restore()

        # Ergo clears inherited online draft quantization, keeps explicit one.
        sa_ergo_inherit = ServerArgs(
            model_path="dummy",
            skip_tokenizer_init=True,
            online_quantization="fp8",
        )
        with patch(
            "sglang.srt.arg_groups.serving_hook.get_device", return_value="cuda"
        ):
            handle_missing_default_values(sa_ergo_inherit)
        ergo_inherit_overrides = _ergo_overrides(sa_ergo_inherit, None)
        self.assertIsNone(
            ergo_inherit_overrides["speculative_draft_model_online_quantization"]
        )

        sa_ergo_explicit = ServerArgs(
            model_path="dummy",
            skip_tokenizer_init=True,
            online_quantization="fp8",
            speculative_draft_model_online_quantization="fp8",
        )
        with patch(
            "sglang.srt.arg_groups.serving_hook.get_device", return_value="cuda"
        ):
            handle_missing_default_values(sa_ergo_explicit)
        ergo_explicit_overrides = _ergo_overrides(sa_ergo_explicit, None)
        self.assertNotIn(
            "speculative_draft_model_online_quantization", ergo_explicit_overrides
        )

    def test_npu_mxfp4_legacy_quantization_routes_and_warns_once(self):
        with (
            tempfile.TemporaryDirectory() as bf16_dir,
            tempfile.TemporaryDirectory() as modelslim_dir,
            patch.dict(QUANTIZATION_METHODS, {"mxfp4": Mxfp4W4A4Config}),
        ):
            _write_hf_checkpoint(bf16_dir)
            _write_hf_checkpoint(
                modelslim_dir,
                modelslim_desc={
                    "model_quant_type": "W8A8",
                    "model.layers.0.self_attn.q_proj.weight": "W8A8",
                },
            )

            # 1. Target --quantization mxfp4 on NPU routes to online_quantization="mxfp4"
            print_warning_once.cache_clear()
            sa_target = ServerArgs(
                model_path=bf16_dir,
                device="npu",
                quantization="mxfp4",
            )
            with (
                patch(
                    "sglang.srt.arg_groups.serving_hook.get_device",
                    return_value="npu",
                ),
                self.assertLogs("sglang.srt.utils.log_utils", level="WARNING") as logs,
            ):
                handle_missing_default_values(sa_target)
            self.assertEqual(len(logs.output), 1)
            self.assertIn("--quantization mxfp4", logs.output[0])
            self.assertIn("--online-quantization mxfp4", logs.output[0])
            self.assertIsNone(resolution_result(sa_target, "quantization"))
            self.assertEqual(
                resolution_result(sa_target, "online_quantization"), "mxfp4"
            )
            self.assertEqual(
                resolution_result(
                    sa_target, "speculative_draft_model_online_quantization"
                ),
                "mxfp4",
            )
            mc_target = ModelConfig.from_server_args(sa_target)
            self.assertIsNone(mc_target.checkpoint_quantization)
            self.assertEqual(mc_target.online_quantization, "mxfp4")
            self.assertEqual(mc_target.quantization, "mxfp4")
            self.assertIsInstance(
                get_quant_config(mc_target, LoadConfig(), {}), Mxfp4W4A4Config
            )

            # 2. Draft --speculative-draft-model-quantization mxfp4 on NPU routes with draft warning
            print_warning_once.cache_clear()
            sa_draft = ServerArgs(
                model_path=bf16_dir,
                device="npu",
                speculative_draft_model_quantization="mxfp4",
            )
            with (
                patch(
                    "sglang.srt.arg_groups.serving_hook.get_device",
                    return_value="npu",
                ),
                self.assertLogs("sglang.srt.utils.log_utils", level="WARNING") as logs,
            ):
                handle_missing_default_values(sa_draft)
            self.assertEqual(len(logs.output), 1)
            self.assertIn(
                "--speculative-draft-model-quantization mxfp4", logs.output[0]
            )
            self.assertIn(
                "--speculative-draft-model-online-quantization mxfp4", logs.output[0]
            )
            self.assertIsNone(
                resolution_result(sa_draft, "speculative_draft_model_quantization")
            )
            self.assertEqual(
                resolution_result(
                    sa_draft, "speculative_draft_model_online_quantization"
                ),
                "mxfp4",
            )
            self.assertIs(
                resolution_result(
                    sa_draft, "_speculative_draft_online_quantization_explicitly_set"
                ),
                True,
            )
            self.assertIs(
                resolution_result(
                    sa_draft, "_speculative_draft_quantization_explicitly_set"
                ),
                False,
            )

            # 3. Draft conflict with --speculative-draft-model-online-quantization unquant fails fast without warning
            print_warning_once.cache_clear()
            sa_conflict = ServerArgs(
                model_path="dummy",
                device="npu",
                speculative_draft_model_quantization="mxfp4",
                speculative_draft_model_online_quantization="unquant",
            )
            with (
                patch(
                    "sglang.srt.arg_groups.serving_hook.get_device",
                    return_value="npu",
                ),
                self.assertNoLogs("sglang.srt.utils.log_utils", level="WARNING"),
                self.assertRaises(ValueError),
            ):
                handle_missing_default_values(sa_conflict)

            # 4. Offline ModelSlim checkpoint + --quantization mxfp4 on NPU fails fast
            print_warning_once.cache_clear()
            sa_modelslim = ServerArgs(
                model_path=modelslim_dir,
                device="npu",
                quantization="mxfp4",
            )
            with patch(
                "sglang.srt.arg_groups.serving_hook.get_device",
                return_value="npu",
            ):
                handle_missing_default_values(sa_modelslim)
            with self.assertRaisesRegex(ValueError, "modelslim"):
                ModelConfig.from_server_args(sa_modelslim)


if __name__ == "__main__":
    unittest.main()
