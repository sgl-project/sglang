"""Each model's MoE choices and shared-expert layout are resolved once, with the
values its speculative worker builds it under."""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import mock

from sglang.srt.configs.model_execution import (
    ModelExecutionConfig,
    ModelRole,
    build_moe_backends,
    resolve_role_shared_experts,
)
from sglang.srt.layers.moe.utils import (
    current_moe_backends,
    draft_model_build_scope,
    get_moe_a2a_backend,
    get_moe_runner_backend,
    initialize_moe_config,
    resolve_shared_experts_config,
    speculative_moe_a2a_backend_context,
    speculative_moe_backend_context,
)
from sglang.srt.runtime_context import (
    get_context,
    get_model,
    install_model_execution_configs,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_BOTH = (speculative_moe_backend_context, speculative_moe_a2a_backend_context)

# (algorithm, multi-layer EAGLE) -> the contexts its worker enters around the
# draft's construction, outside draft_model_build_scope.
_FAMILIES = {
    ("EAGLE", False): _BOTH,
    ("EAGLE3", False): _BOTH,
    ("FROZEN_KV_MTP", False): _BOTH,
    ("EAGLE", True): (speculative_moe_backend_context,),
    ("STANDALONE", False): _BOTH,
    ("DFLASH", False): (),
    ("DSPARK", False): (),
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

    def _built_under(self, scopes):
        """What a draft's layers see while its worker builds it."""
        with ExitStack() as stack:
            for scope in scopes:
                stack.enter_context(scope())
            stack.enter_context(draft_model_build_scope())
            return current_moe_backends(), resolve_shared_experts_config(
                _FusesOnlyWithTargetChoices, SimpleNamespace(), None
            )

    def test_resolved_draft_choices_are_what_its_worker_builds_it_with(self):
        for (algorithm, multi_layer), scopes in _FAMILIES.items():
            with self.subTest(algorithm=algorithm, multi_layer=multi_layer):
                self._seed(algorithm, multi_layer)
                seen, _ = self._built_under(scopes)
                self.assertEqual(seen, build_moe_backends(ModelRole.DRAFT))
                self.assertTrue(seen.is_draft)
                self.assertFalse(build_moe_backends(ModelRole.TARGET).is_draft)

    def test_build_scope_selects_the_entry_and_rejects_other_choices(self):
        for (algorithm, multi_layer), scopes in _FAMILIES.items():
            with self.subTest(algorithm=algorithm, multi_layer=multi_layer):
                self._seed(algorithm, multi_layer)
                draft = build_moe_backends(ModelRole.DRAFT)
                install_model_execution_configs(
                    {
                        ModelRole.TARGET: ModelExecutionConfig(
                            moe_backends=build_moe_backends(ModelRole.TARGET)
                        ),
                        ModelRole.DRAFT: ModelExecutionConfig(moe_backends=draft),
                    }
                )
                seen, _ = self._built_under(scopes)
                self.assertIs(seen, draft)
                wrong = () if scopes else _BOTH
                with self.assertRaisesRegex(RuntimeError, "differ from the ones"):
                    self._built_under(wrong)
                # Outside every scope: the served model's choices.
                self.assertEqual(
                    current_moe_backends(), build_moe_backends(ModelRole.TARGET)
                )

    def test_layout_is_decided_under_the_choices_the_draft_is_built_with(self):
        decided = {}
        for (algorithm, multi_layer), scopes in _FAMILIES.items():
            with self.subTest(algorithm=algorithm, multi_layer=multi_layer):
                self._seed(algorithm, multi_layer)
                _, at_build = self._built_under(scopes)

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
                self.assertIsNone(get_model().moe_backends)
        # The families differ, so the comparison above is not vacuous.
        self.assertEqual(decided[("DFLASH", False)].num_fused_shared_experts, 1)
        self.assertEqual(decided[("STANDALONE", False)].num_fused_shared_experts, 0)
        self.assertEqual(decided[("EAGLE", False)].num_fused_shared_experts, 0)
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
