"""Each model's quantization method is resolved once and selected by its scope:
a draft quantized differently from the target answers with its own method."""

import unittest

from sglang.srt.configs.model_execution import (
    ModelExecutionConfig,
    ModelRole,
    build_moe_backends,
    draft_model_scope,
    model_role_scope,
    target_model_quantization,
)
from sglang.srt.layers.moe.utils import (
    initialize_moe_config,
    should_use_flashinfer_cutlass_moe_fp4_allgather,
)
from sglang.srt.runtime_context import (
    get_context,
    get_flags,
    get_model,
    get_parallel,
    install_model_execution_configs,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestQuantizationPerModel(CustomTestCase):
    def _install(self, *, target, draft, launch="modelopt_fp4"):
        # DFLASH builds its draft with the target's MoE runner and all-to-all,
        # so only the quantization method tells the two models apart.
        override = get_context().override_server_args(
            quantization=launch,
            moe_runner_backend="flashinfer_cutlass",
            moe_a2a_backend="none",
            speculative_algorithm="DFLASH",
        )
        override.install()
        self.addCleanup(override.restore)
        initialize_moe_config()
        install_model_execution_configs(
            {
                ModelRole.TARGET: ModelExecutionConfig(
                    moe_backends=build_moe_backends(ModelRole.TARGET),
                    quantization=target,
                ),
                ModelRole.DRAFT: ModelExecutionConfig(
                    moe_backends=build_moe_backends(ModelRole.DRAFT),
                    quantization=draft,
                ),
            }
        )
        # Attention DP over the EP ranks, the layout the FP4 all-gather needs.
        self.enterContext(get_flags().dp.override(enabled=True))
        self.enterContext(
            get_parallel().override(
                tp_size=2,
                tp_rank=0,
                attn_dp_size=2,
                attn_dp_rank=0,
                attn_cp_size=1,
                attn_cp_rank=0,
                attn_tp_size=1,
                attn_tp_rank=0,
                moe_ep_size=2,
                moe_ep_rank=0,
                moe_tp_size=1,
                moe_tp_rank=0,
            )
        )

    def test_each_scope_reads_its_own_method(self):
        self._install(target="modelopt_fp4", draft="fp8")
        with model_role_scope(ModelRole.TARGET):
            self.assertEqual(get_model().quantization, "modelopt_fp4")
            with draft_model_scope():
                self.assertEqual(get_model().quantization, "fp8")
                # Code working on the draft can still ask about the target.
                self.assertEqual(target_model_quantization(), "modelopt_fp4")
            self.assertEqual(get_model().quantization, "modelopt_fp4")

    def test_resolved_method_replaces_the_launch_value(self):
        # A method detected from the checkpoint is what the model is built
        # with, though --quantization named none.
        self._install(target="fp8", draft="fp8", launch=None)
        self.assertIsNone(get_model().quantization)
        with model_role_scope(ModelRole.TARGET):
            self.assertEqual(get_model().quantization, "fp8")
        self.assertIsNone(get_model().quantization)

    def test_target_method_without_a_table_ignores_the_current_scope(self):
        # Tools and tests that install no table: a runner still binds its own
        # method, and a draft's must not answer for the target.
        override = get_context().override_server_args(quantization="modelopt_fp4")
        override.install()
        self.addCleanup(override.restore)
        self.assertEqual(target_model_quantization(), "modelopt_fp4")
        with get_model().override(quantization=None):
            self.assertIsNone(get_model().quantization)
            self.assertEqual(target_model_quantization(), "modelopt_fp4")
        self.assertEqual(target_model_quantization(), "modelopt_fp4")

    def test_unquantized_draft_does_not_take_the_fp4_all_gather(self):
        self._install(target="modelopt_fp4", draft=None)
        with model_role_scope(ModelRole.TARGET):
            self.assertTrue(should_use_flashinfer_cutlass_moe_fp4_allgather())
            with draft_model_scope():
                self.assertFalse(should_use_flashinfer_cutlass_moe_fp4_allgather())

    def test_fp4_draft_of_an_unquantized_target_takes_the_fp4_all_gather(self):
        self._install(target=None, draft="modelopt_fp4", launch=None)
        with model_role_scope(ModelRole.TARGET):
            self.assertFalse(should_use_flashinfer_cutlass_moe_fp4_allgather())
            with draft_model_scope():
                self.assertTrue(should_use_flashinfer_cutlass_moe_fp4_allgather())


if __name__ == "__main__":
    unittest.main()
