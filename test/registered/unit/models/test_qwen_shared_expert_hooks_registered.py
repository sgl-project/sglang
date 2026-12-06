"""Every entry class that can build a fusing Qwen-style MoE block resolves its
shared-expert layout with the Qwen hooks.

Qwen3-Next and Qwen3.5 layers build Qwen2MoeSparseMoeBlock, which fuses its
shared expert exactly when the model's resolved layout says so. The loader
resolves that layout from the entry class it instantiates, so a class that
reaches those layers without the hooks silently resolves to no fusion. This
walks the model registry for entry classes whose module depends on the
Qwen3-Next or Qwen3.5 modules.
"""

import sys
import types
import unittest

from sglang.srt.models.registry import ModelRegistry
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_MODELS = "sglang.srt.models."
# Modules whose decoder layers build a fusing Qwen2MoeSparseMoeBlock.
_FUSING_LAYER_MODULES = frozenset(
    {"sglang.srt.models.qwen3_next", "sglang.srt.models.qwen3_5"}
)

# Entry classes that depend on those modules but never build their MoE layers.
_BUILDS_NO_QWEN_MOE_BLOCK = {
    "GigaChat35ForCausalLM": "reuses Qwen3-Next's linear attention only",
    "GigaChat35ForCausalLMNextN": "reuses Qwen3-Next's linear attention only",
    "GigaChat4ForCausalLM": "reuses Qwen3-Next's linear attention only",
    "GigaChat4ForCausalLMNextN": "reuses Qwen3-Next's linear attention only",
    "GigaChat4DFlash2DraftModel": "reuses Qwen3-Next's linear attention only",
    "MiniCPMO": "builds a dense Qwen2 language model",
}


def _model_dependencies(module_name):
    module = sys.modules.get(module_name)
    if module is None:
        return set()
    dependencies = set()
    for value in vars(module).values():
        name = (
            value.__name__
            if isinstance(value, types.ModuleType)
            else getattr(value, "__module__", None)
        )
        if isinstance(name, str) and name.startswith(_MODELS) and name != module_name:
            dependencies.add(name)
    return dependencies


def _reaches_fusing_layers(module_name):
    seen, pending = set(), [module_name]
    while pending:
        name = pending.pop()
        if name in _FUSING_LAYER_MODULES:
            return True
        if name in seen:
            continue
        seen.add(name)
        pending.extend(_model_dependencies(name))
    return False


def _entry_classes():
    archs = {}
    for arch in sorted(ModelRegistry.get_supported_archs()):
        try:
            archs[arch] = ModelRegistry.resolve_model_cls(arch)[0]
        except Exception:
            continue  # an arch this environment cannot import
    return archs


class TestQwenSharedExpertHooksRegistered(CustomTestCase):
    def test_entry_classes_reaching_qwen_moe_layers_register_the_hooks(self):
        archs = _entry_classes()
        reaching = {
            arch: cls
            for arch, cls in archs.items()
            if _reaches_fusing_layers(cls.__module__)
        }
        # The walk must see the families it guards.
        for arch in (
            "Qwen3NextForCausalLM",
            "Qwen3NextForCausalLMMTP",
            "Qwen3_5MoeForConditionalGeneration",
            "Qwen3_5MoeForCausalLM",
            "Qwen3_5ForCausalLMMTP",
        ):
            self.assertIn(arch, reaching)

        offenders = []
        for arch, cls in sorted(reaching.items()):
            if arch in _BUILDS_NO_QWEN_MOE_BLOCK:
                continue
            missing = [
                hook
                for hook in (
                    "shared_experts_fusion_disable_reason",
                    "num_fusable_shared_experts",
                )
                if not callable(getattr(cls, hook, None))
            ]
            if not getattr(cls, "shared_experts_appended_by_layer", False):
                missing.append("shared_experts_appended_by_layer")
            if missing:
                offenders.append(f"{arch} ({cls.__module__}): {', '.join(missing)}")
        self.assertEqual(
            [],
            offenders,
            "these entry classes can build Qwen3-Next or Qwen3.5 MoE layers but "
            "do not resolve the Qwen shared-expert hooks, so their layers would "
            "never fuse; delegate to the family's hooks, or list the class in "
            "_BUILDS_NO_QWEN_MOE_BLOCK with the reason:\n  " + "\n  ".join(offenders),
        )
        supported = ModelRegistry.get_supported_archs()
        self.assertEqual(
            [],
            sorted(
                arch
                for arch in _BUILDS_NO_QWEN_MOE_BLOCK
                if arch not in supported or (arch in archs and arch not in reaching)
            ),
            "_BUILDS_NO_QWEN_MOE_BLOCK names entry classes that are gone or no "
            "longer depend on the Qwen3-Next or Qwen3.5 modules",
        )


if __name__ == "__main__":
    unittest.main()
