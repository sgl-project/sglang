import sys
import unittest
from types import ModuleType
from unittest.mock import patch

from sglang.kernels.plugin_kernels.npu import spec
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")

TARGET = "GlmMoeDsaForCausalLM"
NEXTN = "GlmMoeDsaForCausalLMNextN"


class TestNPURegistration(unittest.TestCase):
    def setUp(self):
        registry = patch.object(spec, "_registry", {})
        registry.start()
        self.addCleanup(registry.stop)

    def test_empty_registry_reports_missing_provider(self):
        with self.assertRaisesRegex(RuntimeError, "SGLANG_PLUGINS"):
            spec.find_spec(TARGET)

    def test_load_only_the_matching_architecture(self):
        module = ModuleType("example_npu_provider")
        module.target = spec.MegakernelSpec("target", lambda resources, cfg: None)
        with patch.object(spec, "import_module", wraps=spec.import_module) as load:
            spec.register(architecture=TARGET, path=f"{module.__name__}:target")
            spec.register(architecture=TARGET, path=f"{module.__name__}:target")
            spec.register(architecture=NEXTN, path="absent_nextn_provider:spec")
            self.assertIsNone(spec.find_spec("UnknownArchitecture"))
            load.assert_not_called()
            with patch.dict(sys.modules, {module.__name__: module}):
                self.assertIs(spec.find_spec(TARGET), module.target)
            load.assert_called_once_with(module.__name__)

    def test_conflicting_providers_are_rejected_before_load(self):
        spec.register(architecture=TARGET, path="first_provider:target")
        spec.register(architecture=TARGET, path="second_provider:target")
        with patch.object(spec, "import_module") as load:
            with self.assertRaisesRegex(
                RuntimeError, "Conflicting NPU megakernel providers"
            ):
                spec.find_spec(TARGET)
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
