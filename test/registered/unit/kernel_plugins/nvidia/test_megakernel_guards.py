"""CPU checks of --enable-megakernel's startup resolution."""

import os
import pickle
import sys
import types
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from msgspec.structs import replace

from sglang.kernels.plugin_kernels.megakernel import spec as registry
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.megakernel import binding, lifecycle
from sglang.srt.kernel_plugins.megakernel.lifecycle import install_megakernel
from sglang.srt.kernel_plugins.megakernel.validation import (
    megakernel_config_disable_reasons,
)
from sglang.srt.kernel_plugins.nvidia import settings
from sglang.srt.plugins.hook_registry import HookRegistry, HookType
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _fakes import (  # noqa: E402
    ARCH,
    FORWARD,
    ISA,
    REPLICATED,
    REPLICATION,
    SPEC,
    server_args,
    use_cuda_binding,
)

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")


class TestMegakernelGuards(CustomTestCase):
    def setUp(self):
        use_cuda_binding(self)
        registry_patch = patch.dict(registry._REGISTRY, clear=True)
        registry_patch.start()
        self.addCleanup(registry_patch.stop)

    def test_a_disabled_flag_looks_nothing_up_and_keeps_the_forward(self):
        with patch.object(settings, "plugin_reasons") as plugin:
            lifecycle.resolve_megakernel(server_args())
        plugin.assert_not_called()
        model = SimpleNamespace()  # any attribute read would raise
        with patch.object(FORWARD, "plan") as plan:
            install_megakernel(SimpleNamespace(model=model, server_args=server_args()))
        plan.assert_not_called()
        self.assertEqual(vars(model), {})

    def test_cuda_rejects_provider_missing_grid_requirements(self):
        requirements = registry.Requirements(
            device_targets=frozenset({ISA}), tp_sizes=frozenset()
        )
        spec = replace(SPEC, requires=requirements)
        registry.register(architecture=ARCH, path="_fakes:SPEC")
        with patch("_fakes.SPEC", spec):
            selected, reasons = FORWARD.megakernel_disable_reasons(
                cfg=server_args(),
                hf_config=SimpleNamespace(architectures=[ARCH]),
                isa=ISA,
            )
        self.assertIsNone(selected)
        self.assertIn("requires.resident_blocks", reasons[0])

    def test_cuda_requires_provider_owned_launch_checks(self):
        provider = SimpleNamespace()
        with (
            patch.dict(
                sys.modules,
                {"sgl_nvidia_mega.binding": SimpleNamespace(BINDING=provider)},
            ),
            patch.object(settings, "plugin_reasons", return_value=[]),
        ):
            with self.assertRaisesRegex(ValueError, "updated sgl-nvidia-mega"):
                settings.load_binding(server_args())
            provider.validates_launch_options = True
            self.assertIs(settings.load_binding(server_args()), provider)

    def test_launch_checks_use_resolved_settings_and_provider_support(self):
        spec = replace(
            SPEC,
            requires=replace(
                SPEC.requires,
                server_args={
                    "pp_size": frozenset({1}),
                    "enable_lora": frozenset({False}),
                    "speculative_algorithm": frozenset(),
                },
            ),
        )
        registry.register(architecture=ARCH, path="_fakes:SPEC")
        args = server_args(enable_megakernel=True, speculative_algorithm=None)
        declare_resolution(
            args, "test", pp_size=2, enable_lora=True, speculative_algorithm="DSPARK"
        )
        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=[ARCH]), dtype="bfloat16"
        )
        with (
            patch("_fakes.SPEC", spec),
            patch.object(settings, "plugin_reasons", return_value=[]),
            patch.object(FORWARD, "get_device_target", return_value=ISA),
            patch.object(binding, "model_config_of", return_value=model_config),
            self.assertRaises(ValueError) as error,
        ):
            lifecycle.resolve_megakernel(args)
        self.assertIn("pp_size 2 is not one of", str(error.exception))
        self.assertIn("enable_lora True is not one of", str(error.exception))
        self.assertNotIn("speculative_algorithm", str(error.exception))

    def test_lora_paths_implicitly_enable_lora_even_if_the_provider_accepts_paths(self):
        spec = replace(
            SPEC,
            requires=replace(
                SPEC.requires,
                server_args={
                    "lora_paths": frozenset(),
                    "enable_lora": frozenset({False}),
                },
            ),
        )
        args = server_args(lora_paths=["adapter"], speculative_algorithm=None)
        reasons = megakernel_config_disable_reasons(spec=spec, cfg=args, hf_config=None)
        self.assertEqual(reasons, ["enable_lora True is not one of ['False']"])
        self.assertEqual(
            megakernel_config_disable_reasons(
                spec=spec,
                hf_config=None,
                cfg=server_args(
                    enable_lora=False,
                    lora_paths=["adapter"],
                    speculative_algorithm=None,
                ),
            ),
            [],
        )

    def test_provider_enable_lora_constraint_uses_the_implicit_value(self):
        spec = replace(
            SPEC,
            requires=replace(
                SPEC.requires,
                server_args={
                    "enable_lora": frozenset({True}),
                    "lora_paths": frozenset(),
                },
            ),
        )
        registry.register(architecture=ARCH, path="_fakes:SPEC")
        with patch.object(binding, "find_spec", return_value=(spec, "")):
            _, reasons = FORWARD.megakernel_disable_reasons(
                cfg=server_args(lora_paths=["adapter"], speculative_algorithm=None),
                hf_config=SimpleNamespace(architectures=[ARCH]),
                isa=ISA,
            )
        self.assertEqual(reasons, [])

    def test_an_unmet_tp_size_is_refused_and_an_empty_field_accepts_any(self):
        hf_config = SimpleNamespace(architectures=[ARCH], model_type="fake")

        def tp_reasons(path):
            registry._REGISTRY.clear()
            registry.register(architecture=ARCH, path=path)
            _, reasons = FORWARD.megakernel_disable_reasons(
                cfg=server_args(tp_size=8), hf_config=hf_config, isa=ISA
            )
            return [r for r in reasons if "tp_size" in r]

        self.assertTrue(tp_reasons("_fakes:SPEC"))
        self.assertEqual(tp_reasons("_fakes:ANY_TP"), [])


class TestFlagSetsEnv(CustomTestCase):
    """With the flag, a variable of FLAG_SETS_ENV that the served spec requires and
    the user left unset is set to the spec's value; a set value is kept."""

    def setUp(self):
        use_cuda_binding(self)
        for patcher in (
            patch.dict(registry._REGISTRY, clear=True),
            patch.dict(os.environ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        for name in (REPLICATION, "SGLANG_DSA_TOPK_BROADCAST"):
            os.environ.pop(name, None)

    def resolve(self, path="_fakes:REPLICATED", **kw):
        registry.register(architecture=ARCH, path=path)
        hf_config = SimpleNamespace(architectures=[ARCH], model_type="fake")
        model_config = SimpleNamespace(hf_config=hf_config, dtype="bfloat16")
        with (
            patch.object(settings, "plugin_reasons", return_value=[]),
            patch.object(FORWARD, "get_device_target", return_value=ISA),
            patch.object(binding, "model_config_of", return_value=model_config),
        ):
            args = server_args(**{"enable_megakernel": True, **kw})
            lifecycle.resolve_megakernel(args)
            return args

    def test_an_unset_variable_is_set_and_logged(self):
        with self.assertLogs(binding.logger, "INFO") as logs:
            self.resolve()
        self.assertTrue(envs.SGLANG_ENABLE_EMBED_REPLICATION.get())
        self.assertIn(f"set {REPLICATION}=True for fake", "\n".join(logs.output))

    def test_tokenizer_skips_provider_import_without_request_validation(self):
        args = self.resolve("_fakes:SPEC")
        with patch.object(lifecycle, "load_selected_megakernel") as load:
            self.assertIsNone(lifecycle.make_megakernel_request_validator(args))
        load.assert_not_called()

    def test_tokenizer_can_use_a_forward_provider_request_validator(self):
        spec = replace(
            SPEC, request_disable_reasons=lambda request: ["invalid request"]
        )
        with patch("_fakes.SPEC", spec):
            args = self.resolve("_fakes:SPEC")
            validate = lifecycle.make_megakernel_request_validator(args)
            with self.assertRaisesRegex(ValueError, "invalid request"):
                validate(SimpleNamespace())

    def test_child_reloads_architecture_default_and_refuses_a_changed_provider(self):
        args = pickle.loads(pickle.dumps(self.resolve("_fakes:SPEC")))
        self.assertIs(lifecycle.load_selected_megakernel(args), SPEC)
        registry.register(architecture=ARCH, target=ISA, path="_fakes:REPLICATED")
        with self.assertRaisesRegex(ValueError, "the launcher selected"):
            lifecycle.load_selected_megakernel(args)

    def test_validation_probes_the_assigned_gpu_and_records_the_exact_provider(self):
        registry.register(architecture=ARCH, path="_fakes:SPEC")
        registry.register(architecture=ARCH, target=ISA, path="_fakes:REPLICATED")
        hf_config = SimpleNamespace(architectures=["Unregistered", ARCH])
        model_config = SimpleNamespace(hf_config=hf_config, dtype="bfloat16")
        args = server_args(enable_megakernel=True, base_gpu_id=1)

        def device_target(gpu_id=None):
            return ISA if gpu_id == 1 else "sm_100"

        with (
            patch.object(settings, "plugin_reasons", return_value=[]),
            patch.object(
                FORWARD, "get_device_target", side_effect=device_target
            ) as target,
            patch.object(binding, "model_config_of", return_value=model_config),
        ):
            lifecycle.resolve_megakernel(args)

        target.assert_called_once_with(1)
        self.assertTrue(envs.SGLANG_ENABLE_EMBED_REPLICATION.get())
        child_args = pickle.loads(pickle.dumps(args))
        selection = lifecycle.get_megakernel_selection(child_args)
        self.assertEqual(
            selection,
            lifecycle.MegakernelSelection(
                ARCH,
                ISA,
                "_fakes:REPLICATED",
                SPEC.api_version,
                name=SPEC.name,
                allow_default=True,
                has_request_validator=False,
            ),
        )
        self.assertIs(lifecycle.load_selected_megakernel(child_args), REPLICATED)
        with (
            patch.object(binding, "get_device", return_value=SimpleNamespace(gpu_id=0)),
            patch.object(FORWARD, "get_device_target", return_value=ISA),
            patch.object(binding, "_gather_tp", side_effect=lambda value: [value]),
        ):
            selected = FORWARD.find_spec_on_every_rank(
                hf_config=hf_config, is_draft=False, selection=selection
            )
            self.assertEqual(selected.requires.env, {REPLICATION: True})

            # Same name and API, but the worker has fallen back to another path.
            del registry._REGISTRY[ARCH, ISA]
            with self.assertRaisesRegex(ValueError, "rank 0:.*but launch validated"):
                FORWARD.find_spec_on_every_rank(
                    hf_config=hf_config, is_draft=False, selection=selection
                )

    def test_a_set_value_is_kept_and_checked(self):
        os.environ[REPLICATION] = "1"
        self.resolve()
        self.assertEqual(os.environ[REPLICATION], "1")
        os.environ[REPLICATION] = "0"
        with self.assertRaisesRegex(ValueError, f"{REPLICATION} False is not True"):
            self.resolve()
        self.assertEqual(os.environ[REPLICATION], "0")

    def test_without_the_flag_nothing_is_set(self):
        self.resolve(enable_megakernel=False)
        self.assertNotIn(REPLICATION, os.environ)

    def test_a_spec_that_does_not_require_it_leaves_it_unset(self):
        self.resolve(path="_fakes:SPEC")
        self.assertNotIn(REPLICATION, os.environ)

    def test_a_refused_setup_leaves_the_environment_as_it_was(self):
        # SGLANG_DSA_TOPK_BROADCAST is not in FLAG_SETS_ENV: checked, never set
        with self.assertRaisesRegex(
            ValueError, "SGLANG_DSA_TOPK_BROADCAST False is not True"
        ):
            self.resolve(path="_fakes:REPLICATED_AND_BROADCAST")
        self.assertNotIn(REPLICATION, os.environ)
        self.assertNotIn("SGLANG_DSA_TOPK_BROADCAST", os.environ)

    def test_the_flag_sets_only_variables_read_when_a_model_is_built(self):
        self.assertEqual(FORWARD.flag_sets_env, {REPLICATION})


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
MISSING_TARGET = replace(
    SPEC,
    register_hooks=lambda: HookRegistry.register(
        f"{MODULE}.Layer.renamed", lambda result, *a, **k: result
    ),
)


class TestMegakernelHooks(CustomTestCase):
    """A spec's hooks on SGLang's code are registered and applied only with the flag,
    before the model is built, and never silently left unapplied."""

    def setUp(self):
        module = types.ModuleType(MODULE)
        module.Layer = type("Layer", (), {"forward": Layer.forward})
        self.module = module
        for patcher in (
            patch.dict(registry._REGISTRY, clear=True),
            patch.dict(sys.modules, {MODULE: module}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        from sglang.srt import platforms
        from sglang.srt.kernel_plugins.amd import binding as amd
        from sglang.srt.platforms.cuda import CudaSRTPlatform

        self.start(platforms, "_current_platform", new=CudaSRTPlatform())
        self.start(settings, "load_binding", return_value=FORWARD)
        self.device_target = self.start(FORWARD, "target_before_init", return_value=ISA)
        self.msa_serves = self.start(amd, "msa_serves", return_value=False)
        self.model_config_of = self.start(
            binding,
            "model_config_of",
            return_value=SimpleNamespace(
                hf_config=SimpleNamespace(architectures=[ARCH])
            ),
        )
        HookRegistry.reset()
        self.addCleanup(HookRegistry.reset)

    def start(self, target, name, **kwargs):
        patcher = patch.object(target, name, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def install(self, spec="HOOKED", enabled=True):
        registry.register(architecture=ARCH, path=f"{__name__}:{spec}")
        args = server_args(enable_megakernel=enabled)
        args._model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=[ARCH])
        )
        lifecycle.install_megakernel_hooks(args, gpu_id=0)

    def test_without_the_flag_no_hook_is_registered(self):
        with patch.object(binding, "find_spec_with_path") as find:
            self.install(enabled=False)
        find.assert_not_called()
        self.model_config_of.assert_not_called()
        self.device_target.assert_not_called()
        self.assertEqual(HookRegistry.hook_counts(), {})
        self.assertEqual(self.module.Layer().forward(1), [1])

    def test_only_the_served_models_spec_registers_hooks(self):
        registry.register(architecture="OtherForCausalLM", path=f"{__name__}:HOOKED")
        self.install(spec="UNHOOKED")
        self.assertEqual(HookRegistry.hook_counts(), {})
        self.assertNotIn(TARGET, HookRegistry.applied_targets())

    def test_a_model_msa_serves_looks_up_no_nvidia_spec(self):
        self.msa_serves.return_value = True
        with patch.object(binding, "find_spec_with_path") as find:
            self.install()
        find.assert_not_called()
        self.device_target.assert_not_called()
        self.assertEqual(HookRegistry.hook_counts(), {})

    def test_with_the_flag_the_hooks_apply_in_their_registration_order(self):
        self.install()
        self.assertEqual(HookRegistry.hook_counts(), {TARGET: 2})
        self.assertIn(TARGET, HookRegistry.applied_targets())
        # the first registered hook is the innermost
        self.assertEqual(self.module.Layer().forward(1), [1, "inner", "outer"])
        sources = {src.plugin_name for _, _, src in HookRegistry._hooks[TARGET]}
        self.assertEqual(sources, {FORWARD.entry_point})

    def test_a_target_patched_at_plugin_load_is_refused(self):
        HookRegistry.register(TARGET, lambda result, *a, **k: result, HookType.AFTER)
        HookRegistry.apply_hooks()
        with self.assertRaisesRegex(ValueError, "patched at plugin load"):
            self.install()

    def test_a_hook_that_does_not_apply_is_refused(self):
        with self.assertRaisesRegex(ValueError, "Layer.renamed did not apply"):
            self.install(spec="MISSING_TARGET")


if __name__ == "__main__":
    unittest.main()
