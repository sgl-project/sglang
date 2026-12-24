"""MLU full and breakable graph capture/replay with changing inputs."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.mlu.graph_runner.full_graph_backend import (
    FullMLUGraphBackend,
)
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend import (
    BreakableCudaGraphBackend,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_mlu_ci
from sglang.test.test_utils import CustomTestCase, enter_scope

register_mlu_ci(est_time=10, suite="extra-test-1-mlu")


class TestMLUGraphBackend(CustomTestCase):
    def setUp(self):
        super().setUp()
        enter_scope(self, envs.SGLANG_ENABLE_CUDA_GRAPH_DEDUP.override(False))
        enter_scope(self, envs.SGLANG_ENABLE_GRAPH_POOL_PRECARVE.override(False))
        # No communication is needed for this single-rank tensor workload.
        enter_scope(
            self,
            get_parallel().override(tp_group=SimpleNamespace(barrier=lambda: None)),
        )
        self.runner = SimpleNamespace(
            device_module=torch.mlu,
            model_runner=SimpleNamespace(device="mlu"),
            _profiler=None,
            cuda_graph_output_capacity_rows=lambda output: None,
            cuda_graph_output_rows=lambda output: None,
        )

    def _capture(self, backend_cls, forward):
        backend = backend_cls(self.runner)
        self.addCleanup(backend.cleanup)
        key = ShapeKey(size=4)
        with backend.capture_session(torch.mlu.Stream()):
            backend.capture_one(key, forward)
        return backend, key

    def test_full_graph_capture_replay(self):
        """Replay the actual full-graph backend with fresh input values."""
        inputs = torch.zeros(4, device="mlu")
        backend, key = self._capture(FullMLUGraphBackend, lambda: inputs * 2 + 3)
        for value in (5, 11):
            inputs.fill_(value)
            with backend.replay_session():
                actual = backend.replay(key, None)
            torch.testing.assert_close(actual.cpu(), torch.full((4,), value * 2 + 3.0))

    def test_breakable_graph_capture_replay(self):
        """Both captured segments and the eager callback consume fresh results."""
        inputs = torch.zeros(4, device="mlu")
        calls = []

        @eager_on_graph
        def double(tensor):
            calls.append(None)
            tensor.mul_(2)

        def forward():
            output = inputs + 1
            double(output)
            return output + 3

        backend, key = self._capture(BreakableCudaGraphBackend, forward)
        for value in (5, 11):
            before = len(calls)
            inputs.fill_(value)
            with backend.replay_session():
                actual = backend.replay(key, None)
            torch.testing.assert_close(
                actual.cpu(), torch.full((4,), (value + 1) * 2 + 3.0)
            )
            self.assertEqual(len(calls), before + 1)


if __name__ == "__main__":
    unittest.main()
