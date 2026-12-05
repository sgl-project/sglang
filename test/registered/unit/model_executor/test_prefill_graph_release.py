"""Unit tests for releasing old prefill CUDA graphs before recapture."""

import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.model_executor import model_runner as mr
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.model_runner_components import cuda_graph_setup
from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
    GraphCapture,
    release_prefill_cuda_graph,
)
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, enter_scope

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _make_fake_prefill_runner(events, backend_name=Backend.FULL):
    backend = SimpleNamespace(cleanup=lambda: events.append("cleanup"))
    return SimpleNamespace(prefill_backend_name=backend_name, backend=backend)


class TestReleasePrefillCudaGraph(CustomTestCase):
    def test_cleanup_called_between_two_syncs(self):
        events = []
        eager_runner = SimpleNamespace()
        prefill_runner = _make_fake_prefill_runner(events, Backend.FULL)

        with mock.patch.object(
            cuda_graph_setup.current_platform,
            "synchronize",
            side_effect=lambda: events.append("sync"),
        ):
            release_prefill_cuda_graph(
                prefill_runner=prefill_runner, eager_runner=eager_runner
            )

        self.assertEqual(events, ["sync", "cleanup", "sync"])

    def test_noop_for_none_eager_and_no_backend_runners(self):
        eager_runner = SimpleNamespace()
        no_backend_runner = SimpleNamespace()
        none_backend_runner = SimpleNamespace(backend=None)

        for candidate in (None, eager_runner, no_backend_runner, none_backend_runner):
            with self.subTest(candidate=candidate):
                with mock.patch.object(
                    cuda_graph_setup.current_platform, "synchronize"
                ) as sync_mock:
                    release_prefill_cuda_graph(
                        prefill_runner=candidate, eager_runner=eager_runner
                    )
                sync_mock.assert_not_called()

    def test_init_prefill_cuda_graph_releases_old_runner_before_capture(self):
        enter_scope(self, get_context().override_server_args())
        events = []
        eager_runner = SimpleNamespace()
        old_runner = _make_fake_prefill_runner(events, Backend.BREAKABLE)
        new_runner = _make_fake_prefill_runner(events, Backend.BREAKABLE)

        runner = ModelRunner.__new__(ModelRunner)
        runner.eager_runner = eager_runner
        runner.prefill_cuda_graph_runner = old_runner
        runner.graph_memory_usage = {}
        runner.graph_time_usage = {}
        runner.is_draft_worker = False
        runner._unresolved_role_config = None

        def fake_capture(*, model_runner, eager_runner, force_for_draft_worker=False):
            self.assertIsNone(model_runner.prefill_cuda_graph_runner)
            events.append("capture")
            return GraphCapture(
                runner=new_runner,
                memory_phase="prefill",
                memory_usage_gb=0.0,
                capture_time=0.0,
            )

        with (
            mock.patch.object(
                cuda_graph_setup.current_platform,
                "synchronize",
                side_effect=lambda: events.append("sync"),
            ),
            mock.patch.object(mr, "capture_prefill_graph", side_effect=fake_capture),
        ):
            runner.init_prefill_cuda_graph()

        self.assertEqual(events, ["sync", "cleanup", "sync", "capture"])
        self.assertIs(runner.prefill_cuda_graph_runner, new_runner)


if __name__ == "__main__":
    unittest.main()
