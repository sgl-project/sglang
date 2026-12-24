"""Per-role execution entries isolate linear-attention choices and draft-model construction."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.model_execution import (
    ModelExecutionConfig,
    ModelRole,
    resolve_model_execution_configs,
    roles_with_models,
)
from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.layers.attention.linear.selection import (
    LinearAttnFamily,
    LinearAttnModelFacts,
    LinearAttnPlatformFacts,
)
from sglang.srt.layers.attention.linear.utils import (
    LinearAttnBackends,
    LinearAttnKernelBackend,
    bound_linear_attn_backends,
)
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_model,
    install_model_execution_configs,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

_TRITON = LinearAttnKernelBackend.TRITON
_FLASHINFER = LinearAttnKernelBackend.FLASHINFER


def _backends(prefill):
    return LinearAttnBackends(decode=_TRITON, prefill=prefill, verify=_TRITON)


def _runner(*, is_draft_worker: bool):
    runner = ModelRunner.__new__(ModelRunner)
    runner.is_draft_worker = is_draft_worker
    runner.model = SimpleNamespace()
    return runner


class TestModelExecutionConfigs(CustomTestCase):
    def setUp(self):
        override = get_context().override_server_args(
            linear_attn_backend="triton", chunked_prefill_size=8192
        )
        override.install()
        self.addCleanup(override.restore)
        self.target_choice = _backends(_FLASHINFER)
        self.draft_choice = _backends(_TRITON)
        install_model_execution_configs(
            {
                ModelRole.TARGET: ModelExecutionConfig(
                    linear_attn_backends=self.target_choice
                ),
                ModelRole.DRAFT: ModelExecutionConfig(
                    linear_attn_backends=self.draft_choice
                ),
            }
        )

    def test_each_runner_selects_its_role_and_restores(self):
        target = _runner(is_draft_worker=False)
        draft = _runner(is_draft_worker=True)
        self.assertIsNone(get_model().linear_attn_backends)
        with target.model_context():
            self.assertIs(bound_linear_attn_backends(), self.target_choice)
            # Draft code run from inside the target's scope selects its own.
            with draft.model_context():
                self.assertIs(bound_linear_attn_backends(), self.draft_choice)
            self.assertIs(bound_linear_attn_backends(), self.target_choice)
        self.assertIsNone(get_model().linear_attn_backends)

    def test_rebuilt_backend_selects_its_role_after_init_scope_exits(self):
        # Adaptive speculation and UNO rebuild a runner's attention backend
        # after its init_attention_backends() scope has exited.
        def build(model_runner, init_new_workspace):
            return bound_linear_attn_backends()

        with patch(
            "sglang.srt.model_executor.model_runner.get_attention_backend",
            side_effect=build,
        ):
            for runner, choice in (
                (_runner(is_draft_worker=False), self.target_choice),
                (_runner(is_draft_worker=True), self.draft_choice),
            ):
                self.assertIsNone(get_model().linear_attn_backends)
                self.assertIs(
                    runner._get_attention_backend(init_new_workspace=True), choice
                )
                self.assertIsNone(get_model().linear_attn_backends)

    def test_scope_restores_on_exception(self):
        draft = _runner(is_draft_worker=True)
        with self.assertRaisesRegex(RuntimeError, "draft build failed"):
            with draft.model_context():
                raise RuntimeError("draft build failed")
        self.assertIsNone(get_model().linear_attn_backends)

    def test_one_override_selects_one_roles_choice(self):
        """A test changes the draft's kernels alone, through the table."""
        changed = _backends(LinearAttnKernelBackend.CUTEDSL)
        table = dict(get_model().execution_configs)
        table[ModelRole.DRAFT] = ModelExecutionConfig(linear_attn_backends=changed)
        with get_model().override(execution_configs=table):
            with _runner(is_draft_worker=True).model_context():
                self.assertIs(bound_linear_attn_backends(), changed)
            with _runner(is_draft_worker=False).model_context():
                self.assertIs(bound_linear_attn_backends(), self.target_choice)

    def test_resolver_gives_each_model_its_own_choice(self):
        """A GDN target gets the SM100 FlashInfer prefill default from its
        config's state dtype; a draft without linear attention gets none."""
        gdn = LinearAttnModelFacts(
            family=LinearAttnFamily.GDN,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            state_dtype=torch.bfloat16,
        )
        sm100 = LinearAttnPlatformFacts(
            is_cuda=True,
            is_npu=False,
            device_capability=(10, 0),
            cuda_version="13.0",
            flashinfer_gdn_prefill_available=lambda: True,
        )
        with (
            patch(
                "sglang.srt.configs.model_execution.linear_attn_model_facts",
                side_effect=lambda model_config, state_dtype_of: model_config.facts,
            ),
            patch.object(LinearAttnPlatformFacts, "probe", return_value=sm100),
            patch(
                "sglang.srt.configs.model_execution._recurrent_state_config",
                return_value={},
            ),
            # The stand-in configs describe linear attention only.
            patch(
                "sglang.srt.configs.model_execution.resolve_role_shared_experts",
                return_value=SharedExpertsConfig(),
            ),
        ):
            table = resolve_model_execution_configs(
                {
                    ModelRole.TARGET: SimpleNamespace(facts=gdn, quantization=None),
                    ModelRole.DRAFT: SimpleNamespace(facts=None, quantization=None),
                }
            )
        target, draft = table[ModelRole.TARGET], table[ModelRole.DRAFT]
        self.assertEqual(target.linear_attn_backends.prefill, _FLASHINFER)
        self.assertEqual(target.linear_attn_backends.decode, _TRITON)
        self.assertIs(target.linear_attn_facts, gdn)
        self.assertIsNone(draft.linear_attn_backends)
        with self.assertRaises(TypeError):
            table[ModelRole.DRAFT] = target

    def test_reading_outside_a_scope_raises(self):
        with self.assertRaisesRegex(RuntimeError, "No linear-attention kernel"):
            bound_linear_attn_backends()

    def test_the_table_is_installed_once_per_publish(self):
        with self.assertRaisesRegex(RuntimeError, "already installed"):
            install_model_execution_configs({ModelRole.TARGET: ModelExecutionConfig()})

    def test_the_resolved_choice_stays_out_of_the_flags(self):
        """The target's auto-default is its entry's, not the process config's:
        the flag keeps meaning what the operator asked for."""
        self.assertIsNone(get_exec().mamba.linear_attn_prefill_backend)
        self.assertIsNone(
            get_context().resolved_server_args_dict()["linear_attn_prefill_backend"]
        )


class TestRolesWithModels(CustomTestCase):
    def test_drafts_only_for_algorithms_that_build_draft_runners(self):
        for name, has_draft in (
            ("NONE", False),
            ("NGRAM", False),
            ("UNO", False),
            ("DFLY", False),
            ("EAGLE", True),
            ("EAGLE3", True),
            ("STANDALONE", True),
            ("DFLASH", True),
            ("DSPARK", True),
            ("FROZEN_KV_MTP", True),
        ):
            with self.subTest(algorithm=name):
                roles = roles_with_models(SpeculativeAlgorithm[name])
                self.assertEqual(ModelRole.DRAFT in roles, has_draft)
                self.assertIn(ModelRole.TARGET, roles)

    def test_a_plugin_algorithm_owns_a_draft_only_when_it_has_one(self):
        from sglang.srt.speculative.spec_registry import CustomSpecAlgo

        class _MtpPlugin(CustomSpecAlgo):
            def has_draft_model(self) -> bool:
                return True

        class _EagleLikePlugin(CustomSpecAlgo):
            def is_eagle(self) -> bool:
                return True

        class _DFlashLikePlugin(CustomSpecAlgo):
            def is_dflash_family(self) -> bool:
                return True

        class _StandaloneLikePlugin(CustomSpecAlgo):
            def is_standalone(self) -> bool:
                return True

        target_only = CustomSpecAlgo("TARGET_ONLY_TEST", lambda server_args: object)
        mtp = _MtpPlugin("MTP_FROM_TARGET_TEST", lambda server_args: object)
        # Plugins that reuse a built-in worker through a trait override build
        # its draft (a bundled MTP head needs no draft path).
        eagle_like = _EagleLikePlugin("EAGLE_LIKE_TEST", lambda server_args: object)
        dflash_like = _DFlashLikePlugin("DFLASH_LIKE_TEST", lambda server_args: object)
        standalone_like = _StandaloneLikePlugin(
            "STANDALONE_LIKE_TEST", lambda server_args: object
        )
        for draft_path, algorithm, has_draft in (
            (None, target_only, False),
            ("org/draft", target_only, True),
            (None, mtp, True),
            (None, eagle_like, True),
            (None, dflash_like, True),
            (None, standalone_like, True),
        ):
            with (
                self.subTest(draft_path=draft_path, algorithm=algorithm.name),
                get_context().override_server_args(
                    speculative_draft_model_path=draft_path
                ),
            ):
                roles = roles_with_models(algorithm)
                self.assertEqual(ModelRole.DRAFT in roles, has_draft)

    def test_scheduler_builds_no_draft_config_for_a_target_only_plugin(self):
        from sglang.srt.managers import scheduler as scheduler_module
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.speculative.spec_registry import CustomSpecAlgo

        target_config = SimpleNamespace(name="target")
        resolved = {}
        fake = SimpleNamespace(
            spec_algorithm=CustomSpecAlgo(
                "TARGET_ONLY_TEST", lambda server_args: object
            ),
            model_config=target_config,
            server_args=None,
        )
        with (
            get_context().override_server_args(),
            patch.object(
                scheduler_module.ModelConfig,
                "from_server_args",
                side_effect=AssertionError("no draft config may be built"),
            ),
            patch.object(
                scheduler_module,
                "resolve_model_execution_configs",
                side_effect=lambda configs: resolved.update(configs) or {},
            ),
            patch.object(scheduler_module, "install_model_execution_configs"),
        ):
            Scheduler.init_model_execution_configs(fake)
        self.assertEqual(resolved, {ModelRole.TARGET: target_config})


class TestKDABatchInvariantPolicy(CustomTestCase):
    """The batch-invariant kernel keeps a slot's state at its last 16-token
    boundary, so every feature that moves a slot elsewhere keeps the Triton kernels."""

    @staticmethod
    def _config(**overrides):
        config = dict(
            speculative_algorithm=None,
            enable_linear_replayssm=False,
            enable_int8_mamba_checkpoint=False,
            enable_unified_memory=False,
            disaggregation_mode="null",
            enable_hierarchical_cache=False,
            external_prefix_cache=False,
            dcp_enabled=False,
            attn_dp_enabled=False,
            enable_mixed_chunk=False,
            enable_two_batch_overlap=False,
            enable_nvidia_megakernel=False,
            enable_streaming_session=False,
            full_prefill_cuda_graph=False,
            cuda_graph_persistence=False,
            radix_cache_enabled=True,
            enable_mamba_extra_buffer=True,
            enable_mamba_extra_buffer_lazy=False,
            mamba_track_interval=256,
            cache_chunk_size=64,
            state_chunk_size=64,
        )
        config.update(overrides)
        return config

    def test_every_state_moving_feature_is_outside_the_class(self):
        from sglang.srt.layers.attention.linear.kda_batch_invariant import (
            kda_batch_invariant_unserved_feature,
        )

        self.assertIsNone(kda_batch_invariant_unserved_feature(**self._config()))
        self.assertIsNone(
            kda_batch_invariant_unserved_feature(
                **self._config(
                    radix_cache_enabled=False,
                    enable_mamba_extra_buffer=False,
                    mamba_track_interval=100,
                )
            )
        )
        for overrides in (
            dict(speculative_algorithm="EAGLE"),
            dict(enable_linear_replayssm=True),
            dict(enable_int8_mamba_checkpoint=True),
            dict(enable_unified_memory=True),
            dict(disaggregation_mode="decode"),
            dict(enable_hierarchical_cache=True),
            dict(dcp_enabled=True),
            dict(attn_dp_enabled=True),
            dict(enable_mixed_chunk=True),
            dict(enable_two_batch_overlap=True),
            dict(enable_nvidia_megakernel=True),
            dict(enable_streaming_session=True),
            dict(full_prefill_cuda_graph=True),
            dict(cuda_graph_persistence=True),
            dict(external_prefix_cache=True),
            dict(state_chunk_size=24),
            # no_buffer caches the live slot at any token.
            dict(enable_mamba_extra_buffer=False),
            dict(enable_mamba_extra_buffer_lazy=True),
            dict(mamba_track_interval=100),
            dict(cache_chunk_size=24),
        ):
            with self.subTest(**overrides):
                self.assertIsNotNone(
                    kda_batch_invariant_unserved_feature(**self._config(**overrides))
                )

    def test_models_outside_the_kernel_class_are_named(self):
        import torch

        from sglang.srt.layers.attention.linear.kernels.kda_flashinfer_batch_invariant import (
            kda_batch_invariant_unsupported_reason,
        )

        # Ling-3.0-flash at TP 1 and TP 4, Kimi-K3 at TP 1 and TP 8;
        # the head count is FlashInfer's to accept (heads_supported).
        ling = dict(
            head_k_dim=128,
            head_v_dim=128,
            lower_bound=-5.0,
            state_dtype=torch.float32,
            activation_dtype=torch.bfloat16,
        )
        for heads in (32, 8, 96, 12):
            self.assertIsNone(
                kda_batch_invariant_unsupported_reason(
                    num_k_heads=heads, num_v_heads=heads, **ling
                )
            )
        for overrides in (
            dict(num_k_heads=32, num_v_heads=96),
            # Kimi-Linear has the softplus gate.
            dict(lower_bound=None),
            dict(head_k_dim=32, head_v_dim=32),
            dict(state_dtype=torch.bfloat16),
            dict(activation_dtype=torch.float16),
        ):
            with self.subTest(**overrides):
                config = dict(num_k_heads=32, num_v_heads=32, **ling)
                config.update(overrides)
                self.assertIsNotNone(kda_batch_invariant_unsupported_reason(**config))

    def test_extend_plan_keeps_snapshots_on_the_16_token_grid(self):
        from sglang.srt.layers.attention.linear.kernels.kda_flashinfer_batch_invariant import (
            plan_kda_batch_invariant_extend,
        )

        # Row 0 snapshots at token 32 + 128 and finishes behind it; row 1 resumes
        # inside a chunk; row 2 is empty.
        first, second = plan_kda_batch_invariant_extend(
            extend_lens=[150, 9, 0], prefix_lens=[32, 21, 0], cut_lens=[128, 0, 0]
        )
        self.assertEqual(
            [(s.row, s.start, s.length, s.at_boundary) for s in first],
            [(0, 0, 128, True), (1, 150, 9, False)],
        )
        self.assertEqual(
            [(s.row, s.start, s.length, s.at_boundary) for s in second],
            [(0, 128, 22, True)],
        )
        # Token 21 + 64 is inside a chunk: the slot never holds that state.
        with self.assertRaisesRegex(ValueError, "multiple of 16"):
            plan_kda_batch_invariant_extend(
                extend_lens=[100], prefix_lens=[21], cut_lens=[64]
            )

    def test_class_is_asked_for_only_by_a_default_deterministic_kda_launch(self):
        """The class replaces the Triton kernels only where nobody chose a kernel:
        deterministic inference, default linear-attention backends, switch on."""
        from unittest import mock

        from sglang.srt.environ import envs
        from sglang.srt.layers.attention.linear import kda_batch_invariant as policy
        from sglang.srt.layers.attention.linear.selection import (
            LinearAttnFamily,
            LinearAttnLaunch,
            LinearAttnModelFacts,
        )

        def launch(**overrides):
            fields = dict(
                backend="triton",
                decode_backend=None,
                prefill_backend=None,
                verify_backend=None,
                deterministic_inference=True,
                chunked_prefill_size=None,
                dynamic_chunking=False,
                two_batch_overlap=False,
                full_prefill_cuda_graph=False,
            )
            fields.update(overrides)
            return LinearAttnLaunch(**fields)

        def requested(kda_model=True, **overrides):
            with (
                mock.patch.object(
                    LinearAttnLaunch, "from_published", return_value=launch(**overrides)
                ),
                mock.patch.object(
                    policy,
                    "linear_attn_model_facts",
                    return_value=LinearAttnModelFacts(
                        family=(
                            LinearAttnFamily.KDA if kda_model else LinearAttnFamily.GDN
                        )
                    ),
                ),
            ):
                return policy.kda_batch_invariant_requested(object())

        self.assertTrue(requested())
        for overrides in (
            dict(deterministic_inference=False),
            dict(decode_backend="triton"),
            dict(prefill_backend="flashinfer"),
            dict(backend="flashinfer"),
            dict(kda_model=False),
        ):
            with self.subTest(**overrides):
                self.assertFalse(requested(**overrides))
        with envs.SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_KERNELS.override(False):
            self.assertFalse(requested())


if __name__ == "__main__":
    unittest.main()
