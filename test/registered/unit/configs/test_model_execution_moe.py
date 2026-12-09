"""Each model's MoE choices and shared-expert layout are resolved once, with the
values its speculative worker builds it under."""

import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.configs.model_execution import (
    ModelExecutionConfig,
    ModelRole,
    build_moe_backends,
    draft_model_scope,
    model_role_scope,
    resolve_role_shared_experts,
)
from sglang.srt.layers.moe.utils import (
    MoeA2ABackend,
    MoeRunnerBackend,
    current_moe_backends,
    get_moe_a2a_backend,
    get_moe_runner_backend,
    initialize_moe_config,
    resolve_shared_experts_config,
)
from sglang.srt.runtime_context import (
    get_context,
    install_model_execution_configs,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# (algorithm, multi-layer EAGLE) -> whether its draft is built and run with
# (its own MoE runner, its own all-to-all backend), else the target's.
_FAMILIES = {
    ("EAGLE", False): (True, True),
    ("EAGLE3", False): (True, True),
    ("FROZEN_KV_MTP", False): (True, True),
    ("EAGLE", True): (True, False),
    ("STANDALONE", False): (True, True),
    ("DFLASH", False): (False, False),
    ("DSPARK", False): (False, False),
}


class _FusesOnlyWithTargetChoices:
    """A family whose fusion gate reads the MoE runner and all-to-all choices."""

    @staticmethod
    def shared_experts_fusion_disable_reason(hf_config, quant_config):
        if get_moe_a2a_backend().is_deepep() and get_moe_runner_backend().is_triton():
            return None
        return "stand-in: fuses only under the target's choices"

    @staticmethod
    def num_fusable_shared_experts(hf_config):
        return 1


class TestDraftMoeBackends(CustomTestCase):
    def _seed(self, algorithm, multi_layer):
        override = get_context().override_server_args(
            moe_a2a_backend="deepep",
            moe_runner_backend="triton",
            speculative_moe_runner_backend="deep_gemm",
            speculative_moe_a2a_backend="none",
            speculative_algorithm=algorithm,
            enable_multi_layer_eagle=multi_layer,
            disable_shared_experts_fusion=False,
        )
        override.install()
        self.addCleanup(override.restore)
        initialize_moe_config()
        install_model_execution_configs(
            {
                role: ModelExecutionConfig(moe_backends=build_moe_backends(role))
                for role in (ModelRole.TARGET, ModelRole.DRAFT)
            }
        )

    def test_each_family_resolves_the_choices_its_draft_runs_with(self):
        for (algorithm, multi_layer), (own_runner, own_a2a) in _FAMILIES.items():
            with self.subTest(algorithm=algorithm, multi_layer=multi_layer):
                self._seed(algorithm, multi_layer)
                draft = build_moe_backends(ModelRole.DRAFT)
                target = build_moe_backends(ModelRole.TARGET)
                self.assertTrue(draft.is_draft)
                self.assertFalse(target.is_draft)
                self.assertEqual(
                    draft.runner_backend,
                    MoeRunnerBackend.DEEP_GEMM
                    if own_runner
                    else MoeRunnerBackend.TRITON,
                )
                self.assertEqual(
                    draft.a2a_backend,
                    MoeA2ABackend.NONE if own_a2a else MoeA2ABackend.DEEPEP,
                )
                self.assertEqual(draft.disable_fp4_allgather, own_a2a)
                self.assertEqual(draft.speculative_context, own_a2a)

    def test_draft_scope_selects_the_entry_and_restores(self):
        self._seed("EAGLE", False)
        with model_role_scope(ModelRole.TARGET):
            target = current_moe_backends()
            self.assertEqual(target, build_moe_backends(ModelRole.TARGET))
            with draft_model_scope():
                self.assertEqual(
                    current_moe_backends(), build_moe_backends(ModelRole.DRAFT)
                )
            self.assertEqual(current_moe_backends(), target)
            with self.assertRaisesRegex(RuntimeError, "draft build failed"):
                with draft_model_scope():
                    raise RuntimeError("draft build failed")
            self.assertEqual(current_moe_backends(), target)

    def test_layout_is_decided_under_the_choices_the_draft_is_built_with(self):
        decided = {}
        for (algorithm, multi_layer), _ in _FAMILIES.items():
            with self.subTest(algorithm=algorithm, multi_layer=multi_layer):
                self._seed(algorithm, multi_layer)
                with draft_model_scope():
                    at_build = resolve_shared_experts_config(
                        _FusesOnlyWithTargetChoices, SimpleNamespace(), None
                    )

                def resolve(model_config, load_config):
                    return resolve_shared_experts_config(
                        _FusesOnlyWithTargetChoices, model_config.hf_config, None
                    )

                with mock.patch(
                    "sglang.srt.model_loader.loader.resolve_model_shared_experts",
                    resolve,
                ):
                    for role in (ModelRole.TARGET, ModelRole.DRAFT):
                        resolved = resolve_role_shared_experts(
                            role,
                            SimpleNamespace(hf_config=SimpleNamespace()),
                            build_moe_backends(role),
                        )
                        if role is ModelRole.DRAFT:
                            self.assertEqual(resolved, at_build)
                            decided[(algorithm, multi_layer)] = resolved
                        else:
                            self.assertEqual(resolved.num_fused_shared_experts, 1)
        # The families differ, so the comparison above is not vacuous.
        self.assertEqual(decided[("DFLASH", False)].num_fused_shared_experts, 1)
        self.assertEqual(decided[("STANDALONE", False)].num_fused_shared_experts, 0)
        self.assertEqual(decided[("EAGLE", True)].num_fused_shared_experts, 0)


class TestLoaderQuantConfig(CustomTestCase):
    def test_expert_pack_builds_with_its_own_quant_config(self):
        from sglang.srt.configs.load_config import LoadConfig
        from sglang.srt.layers.quantization.expert_pack import ExpertPackConfig
        from sglang.srt.model_loader.loader import model_build_quant_config

        config = model_build_quant_config(
            SimpleNamespace(quantization="fp8"),
            LoadConfig(
                load_format="expert_pack",
                model_loader_extra_config={"pack_path": "/nonexistent/pack"},
            ),
        )
        self.assertIsInstance(config, ExpertPackConfig)
        self.assertIsNone(config.store)


if __name__ == "__main__":
    unittest.main()
