"""Each ModelRunner phase that works on the loaded model runs in its scope."""

import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.configs.model_execution import ModelExecutionConfig
from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.model_executor import model_runner as mr
from sglang.srt.model_executor.model_interfaces import ModelForwardPreparation
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.runtime_context import get_context, get_model
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, enter_scope

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Stop(RuntimeError):
    pass


class TestModelScopePhases(CustomTestCase):
    def setUp(self):
        enter_scope(self, get_context().override_server_args())
        self.layout = SharedExpertsConfig(
            fusion_disabled=False, num_fused_shared_experts=1
        )
        self.runner = ModelRunner.__new__(ModelRunner)
        self.runner.model = SimpleNamespace()
        # No table is installed in this process, so the runner's own entry is used.
        self.runner._unresolved_role_config = ModelExecutionConfig(
            shared_experts=self.layout
        )
        self.runner.is_draft_worker = True
        self.runner.spec_aux_config = mock.MagicMock()
        self.runner.model_config = SimpleNamespace(is_layer_types_hybrid_swa=False)
        self.runner.decode_cuda_graph_runner = None
        self.runner.eager_runner = None
        self.seen = []

    def _record_then_fail(self, *args, **kwargs):
        self.seen.append(get_model().shared_experts)
        raise _Stop("phase failed")

    def _assert_phase_scoped(self, call, patched_name):
        outer = get_model().shared_experts
        self.assertIsNot(outer, self.layout)
        with mock.patch.object(mr, patched_name, side_effect=self._record_then_fail):
            with self.assertRaises(_Stop):
                call()
        self.assertEqual(self.seen, [self.layout])
        self.assertIs(get_model().shared_experts, outer)

    def test_post_load_preparation_is_scoped(self):
        self._assert_phase_scoped(self.runner._prepare_loaded_model, "prepare_moe_topk")

    def test_attention_backend_init_is_scoped(self):
        self._assert_phase_scoped(
            self.runner.init_attention_backends, "configure_aux_hidden_state_capture"
        )

    def test_cuda_graph_setup_is_scoped(self):
        self._assert_phase_scoped(self.runner.init_cuda_graphs, "capture_cuda_graphs")

    def test_decode_graph_capture_is_scoped(self):
        self._assert_phase_scoped(
            self.runner.init_decode_cuda_graph, "release_decode_cuda_graph"
        )

    def test_prefill_graph_capture_is_scoped(self):
        self._assert_phase_scoped(
            self.runner.init_prefill_cuda_graph, "capture_prefill_graph"
        )

    def test_attention_backend_rebuild_is_scoped(self):
        self._assert_phase_scoped(
            lambda: self.runner._get_attention_backend(init_new_workspace=True),
            "get_attention_backend",
        )

    def test_prepare_for_forward_is_scoped(self):
        record_then_fail = self._record_then_fail

        class PreparingModel(ModelForwardPreparation):
            def prepare_for_forward(self, forward_batch):
                record_then_fail(forward_batch)

        self.runner.model = PreparingModel()
        outer = get_model().shared_experts
        with self.assertRaises(_Stop):
            self.runner._forward_raw(SimpleNamespace(), None)
        self.assertEqual(self.seen, [self.layout])
        self.assertIs(get_model().shared_experts, outer)


if __name__ == "__main__":
    unittest.main()
