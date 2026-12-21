"""Entry-class fusion hooks: draft parity and registry completeness."""

import re
import sys
import types
import unittest

from sglang.srt.models.registry import ModelRegistry
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")
register_cpu_ci(est_time=11, stage="nightly", runner_config="cpu-intel-ut")

# The hooks the loader resolves on the entry class where a draft/target
# disagreement is a defect rather than a difference. Weight-name maps
# (`packed_modules_mapping`, `hf_to_sglang_mapper`) are deliberately absent: a
# draft's checkpoint has its own names, so those differ by design.
PARITY_HOOKS = ("shared_experts_fusion_disable_reason", "num_fusable_shared_experts")

# Gated entry classes that declare no count, on purpose: the HYV4 and Hy4-Flash
# gates always disable fusion.
GATE_WITHOUT_COUNT = frozenset(
    {
        "HYV4ForCausalLM",
        "HYV4ForCausalLMNextN",
        "HYV4FlashForConditionalGeneration",
        "HYV4VLForConditionalGeneration",
    }
)

# `...Eagle`/`...Eagle3` drafts are standalone checkpoints with their own
# architecture; the rest mirror a stage of their target.
DRAFT_SUFFIX = re.compile(r"(NextN|MTP|DSpark|DFlash|Standalone)$")


def _target_of(arch: str, archs: dict):
    """The arch a draft entry class drafts for, if it is named after it."""
    # Bailing shares its NextN entry class across generations. Its loader
    # fusion hooks belong to V3; legacy checkpoints return a fused count of 0
    # (covered by TestBailingMoeV3Gate in test_shared_experts_fusion_gates.py).
    if arch == "BailingMoeForCausalLMNextN":
        return "BailingMoeV3ForCausalLM"
    match = DRAFT_SUFFIX.search(arch)
    if not match:
        return None
    base = arch[: match.start()]
    for candidate in (base, f"{base}ForCausalLM"):
        if candidate in archs and candidate != arch:
            return candidate
    return None


def _entry_classes() -> dict:
    archs = {}
    for arch in sorted(ModelRegistry.get_supported_archs()):
        try:
            archs[arch] = ModelRegistry.resolve_model_cls(arch)[0]
        except Exception:
            continue  # an arch this environment cannot import
    return archs


class TestDraftEntryHookParity(CustomTestCase):
    def test_a_draft_resolves_a_gate_exactly_when_its_target_does(self):
        archs = _entry_classes()

        checked, offenders = 0, []
        for arch, cls in archs.items():
            target = _target_of(arch, archs)
            if target is None:
                continue
            for hook in PARITY_HOOKS:
                checked += 1
                draft_has = hasattr(cls, hook)
                target_has = hasattr(archs[target], hook)
                if draft_has == target_has:
                    continue
                which = "the draft" if target_has else "the target"
                offenders.append(
                    f"{arch} vs {target}: {hook} missing on {which} "
                    f"({cls.__module__} / {archs[target].__module__})"
                )

        self.assertGreater(checked, 10, "the draft/target pairing found nothing")
        self.assertEqual(
            [],
            offenders,
            "a draft entry class and the target it drafts for must resolve the "
            "same loader hooks; otherwise the loader installs one decision for "
            "the target and another for the draft, and the draft's weights are "
            "laid out for the wrong one:\n  " + "\n  ".join(offenders),
        )


class TestFusionHookPairing(CustomTestCase):
    def test_a_fusion_gate_comes_with_a_count(self):
        archs = _entry_classes()
        gated = {
            arch
            for arch, cls in archs.items()
            if hasattr(cls, "shared_experts_fusion_disable_reason")
        }
        missing = sorted(
            arch
            for arch in gated - GATE_WITHOUT_COUNT
            if not hasattr(archs[arch], "num_fusable_shared_experts")
        )
        self.assertEqual(
            [],
            missing,
            "these entry classes expose a fusion gate but no "
            "num_fusable_shared_experts, so the loader runs them unfused; declare "
            "the count (delegating like the gate), or list the class in "
            "GATE_WITHOUT_COUNT with the reason it never fuses routed slots",
        )
        self.assertEqual(
            [],
            sorted(
                arch
                for arch in GATE_WITHOUT_COUNT
                if arch not in gated
                or hasattr(archs[arch], "num_fusable_shared_experts")
            ),
            "GATE_WITHOUT_COUNT names entry classes that are gone, lost their "
            "gate, or now declare a count",
        )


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
