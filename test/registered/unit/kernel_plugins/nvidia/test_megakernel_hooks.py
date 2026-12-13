"""CPU checks of the spec's SGLang hooks: they are registered and applied only with
--enable-nvidia-megakernel, in their order, before the model is built."""

import sys
import types
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from msgspec.structs import replace

from sglang.kernels.plugin_kernels.nvidia import spec as registry
from sglang.srt.kernel_plugins.nvidia import binding
from sglang.srt.plugins.hook_registry import HookRegistry, HookType
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _fakes import ARCH, ISA, SPEC  # noqa: E402

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")


class Layer:
    def forward(self, x):
        return [x]


MODULE = f"_megakernel_hooks_test_{uuid.uuid4().hex[:8]}"
TARGET = f"{MODULE}.Layer.forward"


def _register_hooks():
    for tag in ("inner", "outer"):
        HookRegistry.register(
            TARGET,
            lambda original, *a, _tag=tag, **k: original(*a, **k) + [_tag],
            HookType.AROUND,
        )


HOOKED = replace(SPEC, register_hooks=_register_hooks)
UNHOOKED = SPEC


class TestMegakernelHooks(CustomTestCase):
    def setUp(self):
        module = types.ModuleType(MODULE)
        module.Layer = type("Layer", (), {"forward": Layer.forward})
        self.module = module
        for patcher in (
            patch.dict(registry._REGISTRY, clear=True),
            patch.dict(sys.modules, {MODULE: module}),
            patch.object(binding, "device_isa", return_value=ISA),
            patch.object(binding, "msa_serves", return_value=False),
            patch.object(
                binding,
                "model_config_of",
                return_value=SimpleNamespace(
                    hf_config=SimpleNamespace(architectures=[ARCH])
                ),
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        HookRegistry.reset()
        self.addCleanup(HookRegistry.reset)

    def install(self, spec="HOOKED", enabled=True):
        registry.register(architecture=ARCH, path=f"{__name__}:{spec}")
        with patch.object(binding, "megakernel_enabled", return_value=enabled):
            binding.install_megakernel_hooks(server_args=None, gpu_id=0)

    def test_without_the_flag_no_hook_is_registered(self):
        with patch.object(binding, "find_spec") as find:
            self.install(enabled=False)
        find.assert_not_called()
        self.assertEqual(HookRegistry.hook_counts(), {})
        self.assertEqual(self.module.Layer().forward(1), [1])

    def test_with_the_flag_the_hooks_apply_in_their_registration_order(self):
        self.install()
        self.assertEqual(HookRegistry.hook_counts(), {TARGET: 2})
        self.assertTrue(HookRegistry.is_applied(TARGET))
        # the first registered hook is the innermost
        self.assertEqual(self.module.Layer().forward(1), [1, "inner", "outer"])
        sources = {src.plugin_name for _, _, src in HookRegistry._hooks[TARGET]}
        self.assertEqual(sources, {binding.ENTRY_POINT})

    def test_a_spec_without_hooks_registers_nothing(self):
        self.install(spec="UNHOOKED")
        self.assertEqual(HookRegistry.hook_counts(), {})

    def test_a_target_patched_at_plugin_load_is_refused(self):
        HookRegistry.register(TARGET, lambda result, *a, **k: result, HookType.AFTER)
        HookRegistry.apply_hooks()
        with self.assertRaisesRegex(ValueError, "patched at plugin load"):
            self.install()


if __name__ == "__main__":
    unittest.main()
