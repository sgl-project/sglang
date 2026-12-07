"""CPU unit tests for platform-first quantization config resolution.

Verifies that ``get_quantization_config()`` and
``ModelConfig._verify_quantization()`` consult
``current_platform.get_quantization_config()`` before failing on
``QUANTIZATION_METHODS``, allowing out-of-tree platforms to serve schemes
omitted from the built-in map on their device (such as ``mxfp4`` on GPT-OSS)
or custom platform schemes without monkey-patching ``QUANTIZATION_METHODS``,
while leaving CUDA, ROCm, and CPU AMX behavior unchanged.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from transformers import PretrainedConfig

import sglang.srt.configs.model_config as model_config_mod
import sglang.srt.layers.quantization as quantization_mod
import sglang.srt.platforms as platforms_module
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.model_loader.weight_utils import _get_quant_config
from sglang.srt.platforms.cpu import CpuSRTPlatform
from sglang.srt.platforms.cuda import CudaSRTPlatform
from sglang.srt.platforms.device_mixin import PlatformEnum
from sglang.srt.platforms.interface import SRTPlatform
from sglang.test.test_utils import CustomTestCase


class _OotMxfp4QuantConfig(QuantizationConfig):
    """Minimal OOT QuantizationConfig double (e.g. Neuron/MTIA MXFP4)."""

    def __init__(self, raw_cfg: dict | None = None) -> None:
        self.raw_cfg = raw_cfg or {}

    def get_name(self) -> str:
        return "mxfp4"

    def get_supported_act_dtypes(self):
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict) -> "_OotMxfp4QuantConfig":
        return cls(dict(config))

    def get_quant_method(self, layer, prefix: str):
        return None

    def get_scaled_act_names(self) -> list[str]:
        return []


class _OotCustomQuantConfig(_OotMxfp4QuantConfig):
    def get_name(self) -> str:
        return "oot_int4_custom"


class _OotOverridingQuantConfig(_OotMxfp4QuantConfig):
    """Platform config that claims mxfp4 checkpoints when requested via --quantization oot_fast."""

    def get_name(self) -> str:
        return "oot_fast"

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant):
        if hf_quant_cfg.get("quant_method") == "mxfp4" and user_quant == "oot_fast":
            return "oot_fast"
        return None


class _OotFp8OverrideConfig(_OotMxfp4QuantConfig):
    def get_name(self) -> str:
        return "fp8"


class _ReferenceQuantOOTPlatform(SRTPlatform):
    _enum = PlatformEnum.OOT
    device_name = "ref_oot"
    device_type = "ref_oot"

    def __init__(self) -> None:
        self.queries: list[str] = []

    def get_quantization_config(self, quantization: str):
        self.queries.append(quantization)
        if quantization == "mxfp4":
            return _OotMxfp4QuantConfig
        if quantization == "oot_int4_custom":
            return _OotCustomQuantConfig
        if quantization == "oot_fast":
            return _OotOverridingQuantConfig
        if quantization == "fp8":
            return _OotFp8OverrideConfig
        if quantization == "bitsandbytes":
            raise ValueError("bitsandbytes is not supported on ref_oot")
        return None


def _make_bare_model_config(
    *,
    quantization: str | None = None,
    hf_quant_cfg: dict | None = None,
) -> ModelConfig:
    mc = ModelConfig.__new__(ModelConfig)
    mc.quantization = quantization
    mc.is_draft_model = False
    mc.is_draft_quantization_explicit = False
    mc.hf_config = PretrainedConfig(
        architectures=["GptOssForCausalLM"],
        quantization_config=hf_quant_cfg,
    )
    mc._parse_quant_hf_config = MagicMock(return_value=hf_quant_cfg)
    mc._find_quant_modelslim_config = MagicMock(return_value=None)
    return mc


class TestPlatformFirstQuantizationConfig(CustomTestCase):
    """OOT platforms supply quantization configs without patching QUANTIZATION_METHODS."""

    def test_oot_serves_mxfp4_when_absent_from_builtin_registry(self):
        """GPT-OSS mxfp4 resolves through platform hook even when omitted from QUANTIZATION_METHODS."""
        platform = _ReferenceQuantOOTPlatform()
        methods_without_mxfp4 = {
            k: v
            for k, v in quantization_mod.QUANTIZATION_METHODS.items()
            if k != "mxfp4"
        }
        with (
            patch.object(platforms_module, "current_platform", platform),
            patch("sglang.srt.utils.is_cpu", return_value=False),
            patch.dict(
                quantization_mod.QUANTIZATION_METHODS,
                methods_without_mxfp4,
                clear=True,
            ),
        ):
            self.assertNotIn("mxfp4", quantization_mod.QUANTIZATION_METHODS)
            self.assertIs(
                quantization_mod.get_quantization_config("mxfp4"),
                _OotMxfp4QuantConfig,
            )
            # Case-insensitive direct lookup normalizes to lowercase for platform hook.
            self.assertIs(
                quantization_mod.get_quantization_config("MXFP4"),
                _OotMxfp4QuantConfig,
            )

            # Checkpoint auto-detection (quantization=None, hf quant_method="mxfp4").
            mc_auto = _make_bare_model_config(
                quantization=None,
                hf_quant_cfg={"quant_method": "mxfp4"},
            )
            mc_auto._verify_quantization()
            self.assertEqual(mc_auto.quantization, "mxfp4")

            # Platform override_quantization_method() can claim an mxfp4 checkpoint.
            mc_override = _make_bare_model_config(
                quantization="oot_fast",
                hf_quant_cfg={"quant_method": "mxfp4"},
            )
            mc_override._verify_quantization()
            self.assertEqual(mc_override.quantization, "oot_fast")

            # End-to-end loader helper _get_quant_config builds the OOT config.
            load_config = SimpleNamespace(model_loader_extra_config=None)
            built = _get_quant_config(mc_auto, load_config, packed_modules_mapping={})
            self.assertIsInstance(built, _OotMxfp4QuantConfig)
            self.assertEqual(built.raw_cfg["quant_method"], "mxfp4")

    def test_oot_custom_scheme_override_deferral_sentinels_and_rejection(self):
        """Platform-first lookup handles custom schemes, overrides, deferrals, sentinels, and errors."""
        platform = _ReferenceQuantOOTPlatform()
        with (
            patch.object(platforms_module, "current_platform", platform),
            patch("sglang.srt.utils.is_cpu", return_value=False),
            patch.object(model_config_mod, "is_hip", return_value=False),
        ):
            # Custom scheme not in QUANTIZATION_METHODS; suppresses built-in unoptimized warning.
            self.assertNotIn("oot_int4_custom", quantization_mod.QUANTIZATION_METHODS)
            self.assertIs(
                quantization_mod.get_quantization_config("oot_int4_custom"),
                _OotCustomQuantConfig,
            )
            mc_custom = _make_bare_model_config(quantization="oot_int4_custom")
            with patch.object(model_config_mod.logger, "warning") as mock_warn:
                mc_custom._verify_quantization()
            self.assertEqual(mc_custom.quantization, "oot_int4_custom")
            mock_warn.assert_not_called()

            # Deferred unoptimized built-in scheme still emits the built-in warning.
            mc_deferred_unopt = _make_bare_model_config(quantization="awq")
            with patch.object(model_config_mod.logger, "warning") as mock_warn:
                mc_deferred_unopt._verify_quantization()
            mock_warn.assert_called_once()
            self.assertIn("not fully optimized", mock_warn.call_args.args[0])

            # Overrides an existing built-in scheme.
            self.assertIs(
                quantization_mod.get_quantization_config("fp8"),
                _OotFp8OverrideConfig,
            )

            # Returns None -> defers to built-in QUANTIZATION_METHODS.
            self.assertIs(
                quantization_mod.get_quantization_config("awq"),
                quantization_mod.QUANTIZATION_METHODS["awq"],
            )

            # Empty string and "unquant" never invoke the platform hook.
            platform.queries.clear()
            for sentinel in ("", "unquant", "UNQUANT"):
                with self.subTest(sentinel=sentinel):
                    self.assertIsNone(
                        quantization_mod.get_platform_quantization_config(sentinel)
                    )
                    with self.assertRaisesRegex(
                        ValueError, f"Invalid quantization method: {sentinel}"
                    ):
                        quantization_mod.get_quantization_config(sentinel)
            self.assertEqual(platform.queries, [])

            # Explicit platform error propagates in both lookup and ModelConfig verification.
            with self.assertRaisesRegex(ValueError, "not supported on ref_oot"):
                quantization_mod.get_quantization_config("bitsandbytes")
            mc_rejected = _make_bare_model_config(quantization="bitsandbytes")
            with self.assertRaisesRegex(ValueError, "not supported on ref_oot"):
                mc_rejected._verify_quantization()

            # Returning None for an unknown scheme keeps the exact ValueError.
            with self.assertRaisesRegex(
                ValueError, "Invalid quantization method: nonexistent_quant"
            ):
                quantization_mod.get_quantization_config("nonexistent_quant")
            mc_unknown = _make_bare_model_config(quantization="nonexistent_quant")
            with self.assertRaisesRegex(
                ValueError, "Unknown quantization method: nonexistent_quant"
            ):
                mc_unknown._verify_quantization()

    def test_module_attribute_and_method_patch_compatibility(self):
        """quantization.current_platform stays a live SRTPlatform for module and method patches."""
        self.assertIsInstance(quantization_mod.current_platform, SRTPlatform)

        sentinel = _OotCustomQuantConfig

        class _InTreeOverride(CudaSRTPlatform):
            def get_quantization_config(self, quantization: str):
                return sentinel if quantization == "fp8" else None

        with (
            patch.object(quantization_mod, "current_platform", _InTreeOverride()),
            patch("sglang.srt.utils.is_cpu", return_value=False),
        ):
            self.assertIs(quantization_mod.get_quantization_config("fp8"), sentinel)
            self.assertIs(
                quantization_mod.get_quantization_config("awq"),
                quantization_mod.QUANTIZATION_METHODS["awq"],
            )

        # Method-level patching on quantization.current_platform must work too.
        with (
            patch.object(
                quantization_mod.current_platform,
                "get_quantization_config",
                return_value=sentinel,
            ),
            patch("sglang.srt.utils.is_cpu", return_value=False),
        ):
            self.assertIs(quantization_mod.get_quantization_config("fp8"), sentinel)

    def test_cuda_rocm_and_cpu_amx_behavior_unchanged(self):
        """CUDA, ROCm, and CPU AMX paths preserve pre-change resolution and errors."""
        with (
            patch.object(platforms_module, "current_platform", CudaSRTPlatform()),
            patch("sglang.srt.utils.is_cpu", return_value=False),
            patch.object(model_config_mod, "is_hip", return_value=False),
        ):
            self.assertIs(
                quantization_mod.get_quantization_config("fp8"),
                quantization_mod.QUANTIZATION_METHODS["fp8"],
            )
            with self.assertRaisesRegex(
                ValueError, "Invalid quantization method: bogus_cuda_quant"
            ):
                quantization_mod.get_quantization_config("bogus_cuda_quant")
            mc_cuda_bad = _make_bare_model_config(quantization="bogus_cuda_quant")
            with self.assertRaisesRegex(
                ValueError, "Unknown quantization method: bogus_cuda_quant"
            ):
                mc_cuda_bad._verify_quantization()

        # ROCm rejects unsupported schemes on deferral, but honors platform-provided configs.
        with (
            patch.object(platforms_module, "current_platform", CudaSRTPlatform()),
            patch.object(model_config_mod, "is_hip", return_value=True),
        ):
            mc_rocm_bad = _make_bare_model_config(quantization="bitsandbytes")
            with self.assertRaisesRegex(ValueError, "not supported in ROCm"):
                mc_rocm_bad._verify_quantization()
        with (
            patch.object(
                platforms_module, "current_platform", _ReferenceQuantOOTPlatform()
            ),
            patch.object(model_config_mod, "is_hip", return_value=True),
        ):
            mc_rocm_plat = _make_bare_model_config(quantization="oot_int4_custom")
            mc_rocm_plat._verify_quantization()
            self.assertEqual(mc_rocm_plat.quantization, "oot_int4_custom")

        # CPU+AMX: awq maps to AWQCPUConfig (distinct from QUANTIZATION_METHODS["awq"]),
        # guarding that CPU_QUANTIZATION_METHODS dispatch still runs.
        self.assertIsNot(
            quantization_mod.CPU_QUANTIZATION_METHODS["awq"],
            quantization_mod.QUANTIZATION_METHODS["awq"],
        )
        with (
            patch.object(platforms_module, "current_platform", CpuSRTPlatform()),
            patch("sglang.srt.utils.is_cpu", return_value=True),
            patch.object(quantization_mod, "cpu_has_amx_support", return_value=True),
        ):
            self.assertIs(
                quantization_mod.get_quantization_config("awq"),
                quantization_mod.CPU_QUANTIZATION_METHODS["awq"],
            )
            with self.assertRaisesRegex(
                ValueError, "Invalid quantization method on CPU: bitsandbytes"
            ):
                quantization_mod.get_quantization_config("bitsandbytes")


if __name__ == "__main__":
    unittest.main()
