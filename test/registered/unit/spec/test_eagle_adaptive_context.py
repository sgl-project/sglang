"""Adaptive target resources must not inherit draft TP or MoE contexts."""

import contextlib
import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.model_executor import graph_memory_usage
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative import eagle_worker_v2 as eagle
from sglang.srt.speculative import spec_utils
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestEagleAdaptiveContext(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.active = []
        self.observed = []
        self.worker = object.__new__(eagle.EAGLEWorkerV2)
        worker = self.worker
        worker.speculative_num_steps = 5
        worker.speculative_num_draft_tokens = 6
        worker.device = "cpu"
        worker.gpu_id = 0
        worker._override_worker_state = lambda *args, **kwargs: self.scope(
            "worker_state"
        )
        worker.draft_parallel_layout = SimpleNamespace(tp_group=object())
        draft_runner = SimpleNamespace(
            parallel_layout=worker.draft_parallel_layout,
            execution_config=None,
            _execution_scope_depth=0,
            init_cuda_graphs=Mock(),
            canary_manager=None,
        )
        draft_runner.model_context = lambda: self.scope("draft_model")
        draft_runner._execution_scope = MethodType(
            ModelRunner._execution_scope, draft_runner
        )
        draft_runner.build_scope = MethodType(ModelRunner.build_scope, draft_runner)
        worker.draft_runner = draft_runner
        worker._enable_vocab_shard_draft = Mock(return_value=False)
        worker.init_attention_backend = Mock(
            side_effect=lambda: self.record("draft_backend")
        )
        worker._capture_cuda_graphs = Mock(
            side_effect=lambda: self.record("draft_graph")
        )
        worker.draft_attn_backend = object()
        worker.cuda_graph_runner = object()
        worker.draft_extend_attn_backend = object()
        worker.cuda_graph_runner_for_draft_extend = object()
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                init_new_workspace=False,
                attn_backend=object(),
                decode_cuda_graph_runner=object(),
                _get_attention_backend=Mock(
                    side_effect=lambda **kwargs: self.record("target_backend")
                ),
            )
        )
        worker.adaptive_controller = SimpleNamespace(
            register=Mock(),
            init_states=Mock(side_effect=self.build_states),
        )

    @contextlib.contextmanager
    def scope(self, name):
        self.active.append(name)
        try:
            yield
        finally:
            self.assertEqual(self.active.pop(), name)

    def record(self, phase, value=None):
        self.observed.append((phase, tuple(self.active)))
        return SimpleNamespace() if value is None else value

    def build_states(self, **kwargs):
        self.record("controller")
        self.worker.build_adaptive_runtime_state(0, 1, cuda_graph_bs=[16, 32, 48, 64])

    @contextlib.contextmanager
    def mocked_runtime(self):
        platform = SimpleNamespace(
            is_out_of_tree=Mock(return_value=False),
            capabilities=SimpleNamespace(graph_capture=True),
            get_graph_runner_cls=Mock(
                return_value=Mock(
                    side_effect=lambda *args, **kwargs: self.record("oot_target_graph")
                )
            ),
        )
        with (
            get_context().override_server_args(
                cuda_graph_bs_decode=[16, 32, 48, 64], disable_cuda_graph=False
            ),
            patch.object(
                spec_utils,
                "draft_pp_context",
                side_effect=lambda: self.scope("draft_pp"),
            ),
            patch.object(
                spec_utils,
                "draft_tp_context",
                side_effect=self.draft_tp_scope,
            ),
            patch.object(eagle, "get_available_gpu_memory", return_value=10.0),
            patch.object(
                graph_memory_usage, "get_available_gpu_memory", return_value=10.0
            ),
            patch.object(eagle, "check_cuda_graph_backend", return_value=False),
            patch.object(eagle, "_is_npu", False),
            patch.object(eagle, "current_platform", platform),
            patch.object(
                eagle,
                "DecodeCudaGraphRunner",
                side_effect=lambda *args, **kwargs: self.record("target_graph"),
            ),
            patch.object(eagle, "log_info_on_rank0"),
        ):
            yield platform

    def draft_tp_scope(self, layout):
        self.assertIs(layout, self.worker.draft_parallel_layout)
        return (
            self.scope("draft_tp")
            if layout.tp_group is not None
            else contextlib.nullcontext()
        )

    def test_only_draft_resources_use_draft_context(self):
        for separate_tp in (True, False):
            with self.subTest(separate_tp=separate_tp):
                self.observed.clear()
                layout = SimpleNamespace(tp_group=object() if separate_tp else None)
                self.worker.draft_parallel_layout = layout
                self.worker.draft_runner.parallel_layout = layout
                with self.mocked_runtime():
                    self.worker.init_cuda_graphs()
                startup_draft_context = (
                    ("draft_pp",)
                    + (("draft_tp",) if separate_tp else ())
                    + ("draft_model",)
                )
                draft_context = ("worker_state", *startup_draft_context)
                self.assertEqual(
                    self.observed,
                    [
                        ("draft_graph", startup_draft_context),
                        ("controller", ()),
                        ("draft_backend", draft_context),
                        ("draft_graph", draft_context),
                        ("target_backend", ("worker_state",)),
                        ("target_graph", ("worker_state",)),
                    ],
                )
                self.assertEqual(self.active, [])

    def test_failed_draft_capture_restores_context(self):
        self.worker._capture_cuda_graphs.side_effect = RuntimeError("capture failed")
        with (
            self.mocked_runtime(),
            self.assertRaisesRegex(RuntimeError, "capture failed"),
        ):
            self.worker.build_adaptive_runtime_state(0, 1)
        self.assertEqual(self.active, [])
        self.worker._target_worker.model_runner._get_attention_backend.assert_not_called()


if __name__ == "__main__":
    unittest.main()
