"""CPU tests for selecting a megakernel without a vendor SDK."""

import inspect
import pickle
import sys
import unittest
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from msgspec.structs import replace

from sglang.kernels.plugin_kernels.megakernel import spec as registry
from sglang.srt import platforms
from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.amd.binding import selected_monokernel
from sglang.srt.kernel_plugins.megakernel import binding, lifecycle
from sglang.srt.kernel_plugins.nvidia import settings
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.runner import eager_runner
from sglang.srt.platforms.interface import (
    PlatformCapabilities,
    PlatformEnum,
    SRTPlatform,
)
from sglang.srt.plugins import model_forward
from sglang.srt.plugins.hook_registry import HookRegistry, HookType
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")

ARCH = "FakeMegaForCausalLM"
REPLICATION = "SGLANG_ENABLE_EMBED_REPLICATION"
TARGET = "fake_accelerator"
PATH = "fake_megakernel:SPEC"


class _TestModel(torch.nn.Module):
    def forward(
        self, input_ids, positions, forward_batch, *, input_embeds=None, fail=False
    ):
        x = input_ids if input_embeds is None else input_embeds
        return x + positions


class _TestForward:
    def prepare(self, view):
        self.bias = view.token_to_kv_pool

    def plan(self, batch):
        return self.forward if batch == ForwardMode.DECODE else None

    def forward(
        self, input_ids, positions, forward_batch, *, input_embeds=None, fail=False
    ):
        if fail:
            raise RuntimeError("provider failure")
        x = input_ids if input_embeds is None else input_embeds
        return x * positions + self.bias


FORWARD_SPEC = model_forward.ModelForwardSpec(
    name="test-forward",
    api_version=model_forward.MODEL_FORWARD_API_VERSION,
    requires=registry.Requirements(
        device_targets=frozenset({TARGET}), tp_sizes=frozenset({4})
    ),
    build=lambda model, config, ctx: _TestForward(),
)
SELECTIVE_SPEC = replace(FORWARD_SPEC, selective=True)


class FakePlatform(SRTPlatform):
    _enum = PlatformEnum.OOT
    device_name = "fake"
    capabilities = PlatformCapabilities(supports_megakernel=True)
    target = TARGET

    def get_megakernel_target(self):
        return self.target


class TestMegakernelSelection(unittest.TestCase):
    def setUp(self):
        self.platform = FakePlatform()
        self.model = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=[ARCH]), dtype="bfloat16"
        )
        self.provider = SimpleNamespace(
            SPEC=registry.MegakernelSpec(
                name="fake platform",
                requires=registry.Requirements(
                    device_targets=frozenset({TARGET}),
                    tp_sizes=frozenset({4}),
                ),
                numerics=registry.Numerics(kind=registry.NumericsKind.BITWISE),
                build=Mock(return_value=SimpleNamespace(widths=(1, 2))),
                max_rows=2,
                api_version=registry.MEGAKERNEL_API_VERSION,
            )
        )
        stack = self.enterContext(ExitStack())
        stack.enter_context(patch.object(platforms, "_current_platform", self.platform))
        stack.enter_context(
            patch.object(lifecycle, "model_config_of", return_value=self.model)
        )
        stack.enter_context(patch.dict(registry._REGISTRY, clear=True))
        stack.enter_context(patch.dict(sys.modules, {"fake_megakernel": self.provider}))
        for name in (
            "is_available",
            "current_device",
            "get_device_properties",
            "mem_get_info",
        ):
            stack.enter_context(
                patch.object(
                    binding.torch.cuda,
                    name,
                    side_effect=AssertionError(f"unexpected CUDA probe: {name}"),
                )
            )
        stack.enter_context(
            patch.object(
                settings,
                "plugin_reasons",
                side_effect=AssertionError("unexpected NVIDIA entry point check"),
            )
        )

    def register_provider(self, path=PATH):
        registry.register(architecture=ARCH, target=TARGET, path=path)

    def select(self, *, enabled=True, tp_size=4, **options):
        args = ServerArgs(
            model_path="dummy", enable_megakernel=enabled, tp_size=tp_size, **options
        )
        lifecycle.select_megakernel(args)
        return args

    def test_active_platform_supplies_each_lifecycle_phase(self):
        provider = Mock(
            spec=lifecycle.ProviderBinding, wraps=lifecycle.PlatformBinding()
        )
        with patch.object(
            self.platform, "get_megakernel_binding", return_value=provider
        ):
            runner = self.runner()
            args = runner.server_args
            lifecycle.resolve_megakernel(args)
            lifecycle.validate_megakernel(args)
            lifecycle.install_megakernel_hooks(args, gpu_id=3)
            lifecycle.install_megakernel(runner)
        self.assertEqual(lifecycle.built_megakernel(runner.model).widths, (1, 2))
        provider.select.assert_called_once_with(args)
        provider.resolve.assert_called_once_with(args)
        provider.validate.assert_called_once_with(args)
        provider.install_hooks.assert_called_once_with(args, gpu_id=3)
        provider.plan.assert_called_once_with(runner)

    def test_disabled_flag_never_loads_platform_binding(self):
        self.register_provider()
        model = SimpleNamespace()
        with patch.object(self.platform, "get_megakernel_binding") as get_binding:
            args = self.select(enabled=False)
            lifecycle.resolve_megakernel(args)
            lifecycle.validate_megakernel(args)
            lifecycle.install_megakernel_hooks(args, gpu_id=0)
            lifecycle.install_megakernel(SimpleNamespace(server_args=args, model=model))
        self.assertIsNone(lifecycle.get_megakernel_selection(args))
        self.assertIsNone(lifecycle.built_megakernel(model))
        get_binding.assert_not_called()

    def test_explicit_selection_records_a_lazy_picklable_identity(self):
        registry.register(architecture=ARCH, path="unused_cuda_provider:SPEC")
        self.register_provider()
        with patch.object(registry.importlib, "import_module") as import_module:
            args = self.select()
            import_module.assert_not_called()
        self.assertEqual(
            lifecycle.get_megakernel_selection(args),
            lifecycle.MegakernelSelection(
                ARCH, TARGET, PATH, registry.MEGAKERNEL_API_VERSION
            ),
        )
        lifecycle.validate_megakernel(args)
        child_args = pickle.loads(pickle.dumps(args))
        self.assertIs(
            lifecycle.load_selected_megakernel(child_args), self.provider.SPEC
        )

    def test_disabled_flag_skips_selection_even_with_an_exact_registration(self):
        self.register_provider()
        with patch.object(self.platform, "get_megakernel_target") as get_target:
            args = self.select(enabled=False)
        get_target.assert_not_called()
        self.assertIsNone(lifecycle.get_megakernel_selection(args))
        lifecycle.validate_megakernel(args)

    def test_explicit_request_requires_an_exact_registration(self):
        registry.register(architecture=ARCH, path="unused_cuda_provider:SPEC")
        registry.register(
            architecture=ARCH, target="different", path="unused_other:SPEC"
        )
        with self.assertRaisesRegex(
            ValueError, f"no provider is registered.*{ARCH}.*{TARGET}"
        ):
            self.select()

    def test_oot_flag_does_not_enable_nvidia_or_msa_dispatch(self):
        self.register_provider()
        args = self.select()
        cfg = resolving_view(args)
        self.assertTrue(cfg.enable_megakernel)
        lifecycle.resolve_megakernel(args)
        self.assertIsNone(selected_monokernel(cfg))

    def test_platform_without_megakernel_support_rejects_explicit_flag(self):
        self.platform.capabilities = PlatformCapabilities()
        self.register_provider()
        with self.assertRaisesRegex(ValueError, "unsupported on fake"):
            self.select()

    def test_in_tree_selection_leaves_the_flag_for_nvidia_or_msa(self):
        from sglang.srt.platforms.cuda import CudaSRTPlatform

        self.register_provider()
        with (
            patch.object(platforms, "_current_platform", CudaSRTPlatform()),
            patch(
                "sglang.srt.kernel_plugins.amd.binding.msa_serves", return_value=True
            ),
            patch(
                "sglang.srt.arg_groups.model_override_base.model_config_of",
                return_value=self.model,
            ),
        ):
            args = self.select()
        self.assertIsNone(lifecycle.get_megakernel_selection(args))
        self.assertTrue(resolving_view(args).enable_megakernel)

    def test_non_cuda_in_tree_platform_rejects_an_explicit_flag(self):
        for platform in (PlatformEnum.CPU, PlatformEnum.ROCM):
            with self.subTest(platform=platform):
                self.platform._enum = platform
                self.select(enabled=False)
                with self.assertRaisesRegex(ValueError, "unsupported on fake"):
                    self.select()

    def test_invalid_match_refuses_with_the_registry_reason(self):
        self.register_provider("provider_does_not_exist:SPEC")
        with self.assertRaisesRegex(
            ValueError, f"provider_does_not_exist.*{TARGET}.*does not import"
        ):
            lifecycle.validate_megakernel(self.select())

    def test_omitted_launch_options_do_not_inherit_cuda_restrictions(self):
        self.register_provider()
        args = self.select(
            pp_size=2, nnodes=2, enable_torch_compile=True, enable_lora=True
        )
        lifecycle.validate_megakernel(args)

    def test_launch_validation_reports_incompatible_config(self):
        self.register_provider()
        with self.assertRaisesRegex(ValueError, "tp_size 8"):
            lifecycle.validate_megakernel(self.select(tp_size=8))

    def test_invalid_provider_api_refuses_before_worker_startup(self):
        self.register_provider()
        self.provider.SPEC = replace(self.provider.SPEC, api_version=5)
        with self.assertRaisesRegex(
            ValueError, "uses megakernel API version 5.*requires version 6"
        ):
            lifecycle.validate_megakernel(self.select())

    def test_tokenizer_uses_the_selected_normalized_request_validator(self):
        self.register_provider()
        self.provider.SPEC = replace(
            self.provider.SPEC,
            request_disable_reasons=lambda request: (
                ["greedy sampling only", "logprobs are unavailable"]
                if request.return_logprob
                else []
            ),
        )
        args = self.select()
        lifecycle.validate_megakernel(args)
        validate = lifecycle.make_megakernel_request_validator(
            pickle.loads(pickle.dumps(args))
        )
        validate(SimpleNamespace(return_logprob=False))
        with self.assertRaisesRegex(ValueError, "greedy sampling only") as caught:
            validate(SimpleNamespace(return_logprob=True))
        self.assertIn("logprobs are unavailable", str(caught.exception))

        self.provider.SPEC = replace(self.provider.SPEC, request_disable_reasons=None)
        with self.assertRaisesRegex(
            ValueError, "lost its launch-time request validator"
        ):
            lifecycle.make_megakernel_request_validator(args)

    def test_child_refuses_missing_registration_changed_path_and_changed_target(self):
        self.register_provider()
        args = self.select()
        registry._REGISTRY.clear()
        with self.assertRaisesRegex(ValueError, "the launcher selected"):
            lifecycle.load_selected_megakernel(args)
        self.register_provider("different_provider:SPEC")
        with self.assertRaisesRegex(
            ValueError, f"different_provider.*the launcher selected"
        ):
            lifecycle.load_selected_megakernel(args)
        self.platform.target = "different"
        with self.assertRaisesRegex(ValueError, "this process cannot serve"):
            lifecycle.load_selected_megakernel(args)

    def runner(self):
        self.register_provider()
        self.parallel = SimpleNamespace(
            tp_size=4, tp_group=SimpleNamespace(world_size=1)
        )
        self.graph = SimpleNamespace(cuda_graph_config=None)
        self.enterContext(
            patch.object(lifecycle, "get_parallel", return_value=self.parallel)
        )
        self.enterContext(
            patch.object(
                lifecycle, "get_exec", return_value=SimpleNamespace(graph=self.graph)
            )
        )
        self.enterContext(
            patch.object(
                lifecycle,
                "get_device",
                return_value=SimpleNamespace(watchdog_timeout=None),
            )
        )
        self.platform.install_megakernel_dispatch = Mock(return_value=Mock())
        return SimpleNamespace(
            server_args=self.select(),
            model=SimpleNamespace(),
            model_config=self.model,
            is_draft_worker=False,
            decode_num_tokens_per_req=lambda: 1,
            req_to_token_pool=object(),
            token_to_kv_pool=object(),
            attn_backend=object(),
        )

    def _forward_runner(self, *, selective):
        runner = self.runner()
        runner.model = _TestModel()
        runner.gpu_id = 0
        self.enterContext(patch.dict(model_forward._REGISTRY, clear=True))
        attr = "SELECTIVE_SPEC" if selective else "FORWARD_SPEC"
        model_forward.register_model_forward(
            name=FORWARD_SPEC.name,
            architecture=ARCH,
            target=TARGET,
            path=f"{__name__}:{attr}",
        )
        # The existing megakernel registration for the same target must not win.
        args = self.select(enabled=False, model_forward_provider=FORWARD_SPEC.name)
        lifecycle.validate_megakernel(args)
        runner.server_args = pickle.loads(pickle.dumps(args))
        return runner

    def test_forward_selection_rejects_two_owners(self):
        """Plugin load order must never decide which provider owns the model."""
        self._forward_runner(selective=False)
        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            self.select(enabled=True, model_forward_provider=FORWARD_SPEC.name)
        model_forward.register_model_forward(
            name=FORWARD_SPEC.name,
            architecture=ARCH,
            target=TARGET,
            path=f"{__name__}:SELECTIVE_SPEC",
        )
        with self.assertRaisesRegex(ValueError, "Ambiguous forward provider"):
            self.select(enabled=False, model_forward_provider=FORWARD_SPEC.name)

    def test_complete_forward_preserves_kwargs_and_never_falls_back(self):
        """A complete provider owns even batches its optional planner would decline."""
        runner = self._forward_runner(selective=False)
        original = inspect.signature(runner.model.forward)
        lifecycle.install_megakernel(runner)
        self.assertEqual(inspect.signature(runner.model.forward), original)
        self.assertIsNone(lifecycle.built_megakernel(runner.model))
        for bias in (4, 9):
            runner.token_to_kv_pool = torch.tensor(bias)
            lifecycle.prepare_forward_provider(runner)
            output = runner.model(
                torch.tensor(1),
                torch.tensor(2),
                ForwardMode.EXTEND,
                input_embeds=torch.tensor(7),
            )
            self.assertEqual(output.item(), 7 * 2 + bias)

    def test_selective_forward_can_decline_but_never_retry_an_error(self):
        """Only a declined batch may use the original forward with its inputs."""
        runner = self._forward_runner(selective=True)
        lifecycle.install_megakernel(runner)
        runner.token_to_kv_pool = torch.tensor(5)
        lifecycle.prepare_forward_provider(runner)
        args = (torch.tensor(3), torch.tensor(4))
        self.assertEqual(runner.model(*args, ForwardMode.DECODE).item(), 17)
        self.assertEqual(
            runner.model(
                *args, forward_batch=ForwardMode.EXTEND, input_embeds=torch.tensor(6)
            ).item(),
            10,
        )
        with self.assertRaisesRegex(RuntimeError, "provider failure"):
            runner.model(*args, ForwardMode.DECODE, fail=True)

    def test_forward_target_mismatch_leaves_the_original_model_intact(self):
        """A worker cannot dispatch a provider selected for a different device."""
        runner = self._forward_runner(selective=False)
        self.platform.target = "other"
        with self.assertRaisesRegex(ValueError, "worker target"):
            lifecycle.install_megakernel(runner)
        self.assertEqual(
            runner.model(torch.tensor(3), torch.tensor(4), ForwardMode.DECODE).item(), 7
        )

    def test_shared_spec_has_no_nvidia_binding_entries(self):
        for field in (
            "binding",
            "tensor_verify_binding_kind",
            "tensor_verify_build",
            "prefill_graph",
        ):
            self.assertNotIn(field, registry.MegakernelSpec.__struct_fields__)
        self.assertNotIn("resident_blocks", registry.Requirements.__struct_fields__)

    def test_hooks_apply_before_build_and_have_provider_source(self):
        self.register_provider()
        args = self.select()
        HookRegistry.reset()
        self.addCleanup(HookRegistry.reset)
        target = "fake_megakernel.forward"
        self.provider.forward = lambda: "original"

        def register_hooks():
            HookRegistry.register(
                target, lambda original: original() + " hooked", HookType.AROUND
            )

        self.provider.SPEC = replace(self.provider.SPEC, register_hooks=register_hooks)
        lifecycle.install_megakernel_hooks(args, gpu_id=0)
        self.assertEqual(self.provider.forward(), "original hooked")
        self.assertEqual(HookRegistry._hooks[target][0][2].plugin_name, PATH)
        self.provider.SPEC.build.assert_not_called()

    def test_worker_rechecks_live_values_before_build(self):
        runner = self.runner()
        self.model.hf_config.model_type = "expected"
        self.provider.SPEC = replace(
            self.provider.SPEC,
            requires=replace(
                self.provider.SPEC.requires,
                env={REPLICATION: True},
                hf_config={"model_type": "expected"},
            ),
        )
        with getattr(envs, REPLICATION).override(True):
            lifecycle.validate_megakernel(runner.server_args)
        self.model.hf_config.model_type = "changed"
        self.parallel.tp_size = 8
        self.graph.cuda_graph_config = SimpleNamespace(
            decode=SimpleNamespace(backend="other")
        )
        with (
            getattr(envs, REPLICATION).override(False),
            self.assertRaises(ValueError) as caught,
        ):
            lifecycle.install_megakernel(runner)
        for reason in (
            "tp_size 8",
            "decode CUDA graphs",
            "config.model_type",
            REPLICATION,
        ):
            self.assertIn(reason, str(caught.exception))
        self.provider.SPEC.build.assert_not_called()
        self.platform.install_megakernel_dispatch.assert_not_called()

    def test_build_failure_or_disagreement_precedes_dispatch_collectives(self):
        runner = self.runner()
        for reports, reason in (
            ([[None, None], [None, "bad layout"]], "rank 1: bad layout"),
            ([[None, None], [None, None], ["different"]], "ranks disagree"),
        ):
            with (
                self.subTest(reason=reason),
                patch.object(lifecycle, "_gather_tp", side_effect=reports),
                self.assertRaisesRegex(ValueError, reason),
            ):
                lifecycle.install_megakernel(runner)
            self.platform.install_megakernel_dispatch.assert_not_called()
            self.assertIsNone(lifecycle.built_megakernel(runner.model))

    def test_cohort_opt_in_requires_rank_agreement_before_dispatch(self):
        runner = self.runner()
        self.provider.SPEC = replace(self.provider.SPEC, mlp_sync_cohort_metadata=True)

        def disagree(value):
            if isinstance(value, dict):
                return [value, dict(value, cohort=False)]
            return [value, value]

        with (
            patch.object(lifecycle, "_gather_tp", side_effect=disagree),
            self.assertRaisesRegex(ValueError, "ranks disagree.*cohort"),
        ):
            lifecycle.install_megakernel(runner)
        self.platform.install_megakernel_dispatch.assert_not_called()
        self.assertFalse(lifecycle.megakernel_needs_mlp_sync_cohort(runner.model))
        lifecycle.install_megakernel(runner)
        self.assertTrue(lifecycle.megakernel_needs_mlp_sync_cohort(runner.model))

    def test_dispatch_failure_is_not_published(self):
        runner = self.runner()
        self.platform.install_megakernel_dispatch.return_value = None
        with self.assertRaisesRegex(ValueError, "dispatch installation failed"):
            lifecycle.install_megakernel(runner)
        self.assertIsNone(lifecycle.megakernel_dispatch(runner.model))

    def test_install_and_prepare_platform_delegate_once(self):
        runner = self.runner()
        calls = []
        dispatch = self.platform.install_megakernel_dispatch.return_value
        dispatch.prepare = lambda mr: calls.append(mr)
        self.provider.SPEC = replace(
            self.provider.SPEC, prepare=lambda built, view: calls.append((built, view))
        )
        lifecycle.install_megakernel(runner)
        built = self.provider.SPEC.build.return_value
        self.assertIs(lifecycle.installed_megakernel(runner.model).built, built)
        self.assertIs(lifecycle.built_megakernel(runner.model), built)
        self.assertIs(lifecycle.megakernel_dispatch(runner.model), dispatch)
        self.assertEqual(calls, [])
        lifecycle.prepare_megakernel(runner)
        lifecycle.prepare_megakernel(runner)
        self.assertEqual(
            calls,
            [
                (
                    built,
                    registry.PlatformPreparationView(
                        token_to_kv_pool=runner.token_to_kv_pool,
                        req_to_token_pool=runner.req_to_token_pool,
                        attn_backend=runner.attn_backend,
                    ),
                ),
                runner,
            ],
        )

    def test_shared_accessors_do_not_enable_forward_binding_features(self):
        runner = self.runner()
        runner.spec_algorithm = SimpleNamespace(is_speculative=lambda: False)
        self.platform.activate_megakernel_pool_layout = Mock()
        built = self.provider.SPEC.build.return_value
        built.pool_layout = object()
        built.draft_sampler = Mock()
        built.graph_variants = {"target_verify": object()}
        built.speculative_runtime_hooks = Mock()
        model = runner.model
        self.assertIsNone(lifecycle.megakernel_pool_layout(model))
        lifecycle.install_megakernel(runner)
        self.assertIs(lifecycle.built_megakernel(model), built)
        self.assertIs(lifecycle.megakernel_pool_layout(model), built.pool_layout)
        self.assertIsNone(binding.megakernel_draft_sampler(model))
        self.assertIsNone(binding.megakernel_entry(model, "draft_loop"))
        self.assertIsNone(
            binding.megakernel_graph_variants(model, "target_verify", batch_sizes=[1])
        )
        self.assertEqual(
            binding.megakernel_verify_variants(
                model, capture_bs=[1], tokens_per_request=1
            ),
            (None, None),
        )
        defaults = object()
        with patch.object(binding, "megakernel_agree"):
            self.assertIs(
                binding.bind_speculative_runtime_hooks(model, defaults, enabled=True),
                defaults,
            )
        built.speculative_runtime_hooks.assert_not_called()

    def test_eager_delegate_gets_extend_arguments_only_on_extend(self):
        embeds = torch.ones((1, 2))
        runner = SimpleNamespace(
            device_timer=None,
            dtype=torch.float16,
            is_generation=False,
            _pp_kwargs=lambda proxy: {"pp_proxy_tensors": proxy},
        )
        runner._extend_forward_kwargs = ModelRunner._extend_forward_kwargs.__get__(
            runner
        )
        dispatch = Mock()
        eager = SimpleNamespace(
            model_runner=runner,
            model_context=nullcontext,
            _megakernel_dispatch=dispatch,
            load_batch=lambda batch, proxy: batch,
        )
        for mode in (
            ForwardMode.EXTEND,
            ForwardMode.MIXED,
            ForwardMode.DECODE,
            ForwardMode.IDLE,
        ):
            batch = SimpleNamespace(
                forward_mode=mode,
                input_ids=None,
                positions=None,
                input_embeds=embeds,
                replace_embeds=None,
            )
            with (
                self.subTest(mode=mode),
                patch.object(eager_runner, "get_forward_context", return_value=None),
                patch.object(
                    eager_runner, "forward_context", return_value=nullcontext()
                ),
            ):
                eager_runner.EagerRunner.execute(eager, batch, "proxy")
                kwargs = dispatch.call_args.kwargs
                self.assertEqual(kwargs["pp_proxy_tensors"], "proxy")
                if mode in (ForwardMode.EXTEND, ForwardMode.MIXED):
                    self.assertTrue(kwargs["get_embedding"])
                    torch.testing.assert_close(kwargs["input_embeds"], embeds.half())
                else:
                    self.assertEqual(kwargs, {"pp_proxy_tensors": "proxy"})

    def test_local_phase_reports_remote_failure_before_the_next_phase(self):
        with patch.object(
            lifecycle, "_gather_tp", return_value=[None, "ValueError: invalid layout"]
        ):
            with self.assertRaisesRegex(
                ValueError, "rank 1: ValueError: invalid layout"
            ):
                lifecycle._local_phase("build", lambda: None)


if __name__ == "__main__":
    unittest.main()
