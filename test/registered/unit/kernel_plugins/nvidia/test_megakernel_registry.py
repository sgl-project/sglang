"""CPU checks of lazy megakernel registration and device target selection."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from msgspec.structs import replace

from sglang.kernels.plugin_kernels.megakernel import spec as registry
from sglang.srt.kernel_plugins.megakernel import binding
from sglang.test.ci.ci_register import register_cpu_ci

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _fakes import FORWARD  # noqa: E402

register_cpu_ci(est_time=1, stage="base-a", runner_config="cpu")

ARCH = "FakeMegaForCausalLM"
OTHER_ARCH = "OtherMegaForCausalLM"
CUDA = "sm_103"
OOT = "fake_accelerator"


def make_spec(name, *targets):
    return registry.MegakernelSpec(
        name=name,
        requires=registry.Requirements(
            device_targets=frozenset(targets), tp_sizes=frozenset()
        ),
        numerics=registry.Numerics(kind=registry.NumericsKind.BITWISE),
        max_rows=1,
        build=lambda model, config, context: None,
        api_version=registry.MEGAKERNEL_API_VERSION,
    )


class TestMegakernelRegistry(unittest.TestCase):
    def setUp(self):
        registry_patch = patch.dict(registry._REGISTRY, clear=True)
        registry_patch.start()
        self.addCleanup(registry_patch.stop)
        registry.register(architecture=ARCH, path="default_provider:SPEC")
        registry.register(architecture=ARCH, target=OOT, path="target_provider:SPEC")

    def test_cuda_checks_extension_fields_at_launch_and_on_each_worker(self):
        spec = make_spec("plain", CUDA)
        config = SimpleNamespace(architectures=[ARCH])
        with (
            patch.object(
                registry.importlib,
                "import_module",
                return_value=SimpleNamespace(SPEC=spec),
            ),
            patch.object(binding, "get_device", return_value=SimpleNamespace(gpu_id=0)),
            patch.object(FORWARD, "get_device_target", return_value=CUDA),
            patch.object(binding, "_gather_tp", side_effect=lambda value: [value]),
        ):
            self.assertEqual(
                registry.find_spec(architectures=[ARCH], isa=CUDA), (spec, "")
            )
            selected, reasons = FORWARD.megakernel_disable_reasons(
                cfg=SimpleNamespace(), hf_config=config, isa=CUDA
            )
            self.assertIsNone(selected)
            self.assertIn("plain lacks forward", reasons[0])
            with self.assertRaisesRegex(ValueError, "rank 0: plain lacks forward"):
                FORWARD.find_spec_on_every_rank(hf_config=config, is_draft=False)

    def test_requirements_expose_device_targets(self):
        targets = frozenset({CUDA})
        tp_sizes = frozenset({4})
        requirements = registry.Requirements(device_targets=targets, tp_sizes=tp_sizes)
        self.assertEqual(requirements.device_targets, targets)
        self.assertEqual(
            replace(requirements, device_targets=frozenset({OOT})).device_targets,
            frozenset({OOT}),
        )

    def test_registration_metadata_is_lazy_and_target_specific(self):
        with patch.object(registry.importlib, "import_module") as import_module:
            self.assertTrue(registry.spec_registered([ARCH]))
            self.assertTrue(registry.spec_registered([ARCH], target=OOT))
            self.assertFalse(registry.spec_registered([ARCH], target=CUDA))
            self.assertEqual(registry.registered_architectures(), [ARCH])
        import_module.assert_not_called()

    def test_duplicate_paths_are_idempotent_and_conflicts_are_target_specific(self):
        registry.register(architecture=ARCH, target=OOT, path="target_provider:SPEC")
        with self.assertRaisesRegex(ValueError, f"{ARCH} on {OOT}.*target_provider"):
            registry.register(architecture=ARCH, target=OOT, path="other_provider:SPEC")
        registry.register(architecture=ARCH, target=CUDA, path="other_provider:SPEC")

    def test_exact_target_wins_and_cuda_keeps_the_architecture_default(self):
        for isa, module in ((OOT, "target_provider"), (CUDA, "default_provider")):
            with self.subTest(isa=isa):
                spec = make_spec(isa, CUDA, OOT)
                with patch.object(
                    registry.importlib,
                    "import_module",
                    return_value=SimpleNamespace(SPEC=spec),
                ) as import_module:
                    self.assertEqual(
                        registry.find_spec(architectures=[ARCH], isa=isa), (spec, "")
                    )
                import_module.assert_called_once_with(module)

    def test_exact_only_lookup_skips_defaults_on_all_architectures(self):
        registry.register(architecture=OTHER_ARCH, path="other_provider:SPEC")
        spec = make_spec(OOT, OOT)
        with patch.object(
            registry.importlib, "import_module", return_value=SimpleNamespace(SPEC=spec)
        ) as import_module:
            self.assertEqual(
                registry.find_spec(
                    architectures=[OTHER_ARCH, ARCH], isa=OOT, allow_default=False
                ),
                (spec, ""),
            )
        import_module.assert_called_once_with("target_provider")

    def test_exact_only_miss_does_not_import_the_architecture_default(self):
        with patch.object(registry.importlib, "import_module") as import_module:
            spec, reason = registry.find_spec(
                architectures=[ARCH], isa=CUDA, allow_default=False
            )
        self.assertIsNone(spec)
        self.assertIn(CUDA, reason)
        import_module.assert_not_called()

    def test_broken_exact_target_refuses_without_trying_defaults(self):
        registry.register(architecture=OTHER_ARCH, path="other_provider:SPEC")
        with patch.object(
            registry.importlib,
            "import_module",
            side_effect=ImportError("provider unavailable"),
        ) as import_module:
            spec, reason = registry.find_spec(architectures=[ARCH, OTHER_ARCH], isa=OOT)
        self.assertIsNone(spec)
        self.assertIn(f"{ARCH} on {OOT}", reason)
        self.assertIn("provider unavailable", reason)
        import_module.assert_called_once_with("target_provider")

    def test_draft_ignores_unrelated_targets_and_refuses_a_broken_match(self):
        registry.register(
            architecture=OTHER_ARCH, target=OOT, path="target_provider:SPEC"
        )
        config = SimpleNamespace(architectures=[OTHER_ARCH])
        with (
            patch.object(binding, "get_device", return_value=SimpleNamespace(gpu_id=3)),
            patch.object(
                FORWARD, "get_device_target", return_value=CUDA
            ) as get_device_target,
            patch.object(binding, "_gather_tp", side_effect=lambda result: [result]),
            patch.object(
                registry.importlib,
                "import_module",
                side_effect=ImportError("provider unavailable"),
            ),
        ):
            self.assertIsNone(
                FORWARD.find_spec_on_every_rank(hf_config=config, is_draft=True)
            )
            get_device_target.assert_called_once_with(3)
            get_device_target.return_value = OOT
            with self.assertRaisesRegex(ValueError, "provider unavailable"):
                FORWARD.find_spec_on_every_rank(hf_config=config, is_draft=True)


if __name__ == "__main__":
    unittest.main()
