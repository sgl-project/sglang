"""Unit tests for lazy default-model loading in ``_ModelRegistry``.

With ``SGLANG_EXTERNAL_MODEL_PACKAGE`` set, the registry holds only the external
package's models at import time and imports the built-in ``sglang.srt.models``
package on the first lookup that needs it; an out-of-tree architecture must
resolve without paying for that import.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=7, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch.nn as nn

from sglang.srt.models import registry as registry_module
from sglang.srt.models.registry import _ModelRegistry
from sglang.test.test_utils import CustomTestCase


class _DefaultModel(nn.Module):
    pass


class _ExternalModel(nn.Module):
    pass


class _ExternalOverride(nn.Module):
    pass


class _RuntimeModel(nn.Module):
    pass


DEFAULT_PACKAGE = "sglang.srt.models"
FAKE_PACKAGES = {
    DEFAULT_PACKAGE: {"DefaultArch": _DefaultModel, "SharedArch": _DefaultModel},
    "another.models": {"DefaultArch": _ExternalModel},
}
EXTERNAL_MODELS = {"ExternalArch": _ExternalModel, "SharedArch": _ExternalOverride}


class TestEmptyModelRegistry(CustomTestCase):
    def test_empty_registry_reports_discovery_failure(self):
        """Failed imports used to report an unsupported Transformers fallback."""
        registry = _ModelRegistry()
        with self.assertRaisesRegex(ValueError, "Qwen3ForCausalLM.*no models.*import"):
            registry.resolve_model_cls(["Qwen3ForCausalLM"])

    def test_loader_reports_empty_registry_before_transformers_fallback(self):
        """Fallback must not mask failed model discovery or replace the requested name."""
        from sglang.srt.configs.model_config import ModelImpl
        from sglang.srt.model_loader.utils import get_model_architecture

        hf_config = SimpleNamespace(architectures=["MissingArch"])
        for impl in (ModelImpl.AUTO, ModelImpl.TRANSFORMERS):
            config = SimpleNamespace(
                hf_config=hf_config,
                hf_text_config=hf_config,
                model_impl=impl,
                quantization=None,
                is_generation=True,
                is_multimodal=False,
            )
            with (
                self.subTest(impl=impl),
                patch.object(registry_module, "ModelRegistry", _ModelRegistry()),
                self.assertRaisesRegex(ValueError, "MissingArch.*no models.*import"),
            ):
                get_model_architecture(config)


class TestLazyDefaultModels(CustomTestCase):
    def setUp(self):
        self.import_calls = []
        patcher = patch.object(
            registry_module, "import_model_classes", side_effect=self._fake_import
        )
        self.addCleanup(patcher.stop)
        patcher.start()
        # The state ``registry.py`` builds when SGLANG_EXTERNAL_MODEL_PACKAGE is set.
        self.registry = _ModelRegistry(
            models=dict(EXTERNAL_MODELS), _default_models_loaded=False
        )

    def _fake_import(self, package_name, strict=False):
        self.import_calls.append(package_name)
        return dict(FAKE_PACKAGES[package_name])

    def test_register_class(self):
        self.registry.register_class("DefaultArch", _RuntimeModel, overwrite=True)
        self.assertEqual(self.import_calls, [])
        with self.assertRaisesRegex(ValueError, "already registered"):
            self.registry.register_class("ExternalArch", _RuntimeModel)
        self.assertIs(self.registry.models["ExternalArch"], _ExternalModel)
        # The overwrite wins over the built-in model once the defaults load.
        self.assertIn("DefaultArch", self.registry.get_supported_archs())
        self.assertIs(self.registry.models["DefaultArch"], _RuntimeModel)

    def test_external_arch_resolves_without_importing_defaults(self):
        self.assertTrue(self.registry.is_arch_supported("ExternalArch"))
        model_cls, arch = self.registry.resolve_model_cls(["ExternalArch"])
        self.assertIs(model_cls, _ExternalModel)
        self.assertEqual(arch, "ExternalArch")
        self.assertEqual(self.import_calls, [])

    def test_default_arch_imports_defaults_once(self):
        model_cls, arch = self.registry.resolve_model_cls(["DefaultArch"])
        self.assertIs(model_cls, _DefaultModel)
        self.assertEqual(arch, "DefaultArch")
        self.assertFalse(self.registry.is_arch_supported("MissingArch"))
        self.registry.resolve_model_cls("DefaultArch")
        self.assertEqual(self.import_calls, [DEFAULT_PACKAGE])

    def test_external_models_override_defaults(self):
        self.assertEqual(
            set(self.registry.get_supported_archs()),
            {"ExternalArch", "SharedArch", "DefaultArch"},
        )
        self.assertIs(
            self.registry.resolve_model_cls("SharedArch")[0], _ExternalOverride
        )

    def test_register_checks_duplicates_against_defaults(self):
        with self.assertRaises(ValueError):
            self.registry.register("another.models")
        self.assertEqual(self.import_calls, [DEFAULT_PACKAGE, "another.models"])


if __name__ == "__main__":
    unittest.main()
