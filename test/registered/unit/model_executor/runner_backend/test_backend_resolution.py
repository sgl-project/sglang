"""CPU-only tests for decode graph backend resolution."""

import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.runner_backend import utils as backend_utils
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cpu_ci(est_time=8, stage="nightly", runner_config="cpu-intel-ut")


def _make_graph_runner(*, device="custom"):
    return SimpleNamespace(model_runner=SimpleNamespace(device=device))


def _make_exec_config(*, backend=Backend.FULL):
    return SimpleNamespace(
        graph=SimpleNamespace(
            cuda_graph_config=SimpleNamespace(
                decode=SimpleNamespace(backend=backend),
                prefill=SimpleNamespace(backend=Backend.BREAKABLE),
            ),
            debug_cuda_graph=False,
        ),
        features=SimpleNamespace(
            enable_memory_saver=False,
        ),
    )


def _make_platform(*, is_out_of_tree, breakable_backend_cls=None):
    return SimpleNamespace(
        is_out_of_tree=mock.Mock(return_value=is_out_of_tree),
        get_full_graph_backend_cls=mock.Mock(return_value=None),
        get_breakable_graph_backend_cls=mock.Mock(return_value=breakable_backend_cls),
    )


class TestResolveDecodeBackend(CustomTestCase):
    def test_retired_backend_is_not_replaced_with_full(self):
        runner = _make_graph_runner(device="cuda")
        exec_config = _make_exec_config(backend=Backend.TC_PIECEWISE)
        with (
            mock.patch.object(backend_utils, "get_exec", return_value=exec_config),
            mock.patch.object(backend_utils, "FullCudaGraphBackend") as full_backend,
        ):
            with self.assertRaisesRegex(ValueError, "Unsupported decode graph backend"):
                backend_utils.resolve_decode_backend(runner)
            full_backend.assert_not_called()

    def test_breakable_factory_rejects_non_breakable_class(self):
        runner = _make_graph_runner()
        exec_config = _make_exec_config(backend=Backend.BREAKABLE)
        platform = _make_platform(
            is_out_of_tree=True,
            breakable_backend_cls=object,
        )

        with (
            mock.patch.object(backend_utils, "get_exec", return_value=exec_config),
            mock.patch.object(backend_utils, "current_platform", platform),
        ):
            with self.assertRaisesRegex(TypeError, "BaseBreakableGraphBackend"):
                backend_utils.resolve_decode_backend(runner)


if __name__ == "__main__":
    unittest.main()
