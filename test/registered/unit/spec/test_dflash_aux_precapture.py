import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative import dflash_worker_v2 as dw
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, stage="base-a", runner_config="cpu")

_BLOCK = 4
_WIDTH = 16
_PROJECTED_WIDTH = 8


class TestDFlashAuxPrecapture(CustomTestCase):
    """Startup capture of the DFlash draft-KV append graphs (capture stubbed)."""

    def _precapture(self, *, projected, max_running_requests, decode_max_bs):
        worker = dw.DFlashWorkerV2.__new__(dw.DFlashWorkerV2)
        worker._use_aux_graph = True
        worker._aux_graphs = {}
        worker._aux_graphs_frozen = False
        worker._aux_graph_misses = {}
        worker._aux_graph_max_bs = 0
        worker._aux_graph_eager_beyond_cap = {}
        worker.block_size = _BLOCK
        worker.device = "cpu"
        worker.draft_parallel_layout = None
        worker.draft_model = SimpleNamespace(
            fc=SimpleNamespace(in_features=_WIDTH),
            quantizable=False,
            fc_tp_columns=(0, _PROJECTED_WIDTH) if projected else None,
            # Like serving: runs under inference mode and returns a new tensor.
            project_target_hidden=lambda h: h[:, :_PROJECTED_WIDTH] * 2,
        )
        target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                max_running_requests=max_running_requests, dtype=torch.bfloat16
            )
        )
        captured = []
        worker._capture_aux_graph = lambda static, shape, proj: (
            captured.append((static, shape)) or (static, None)
        )
        with (
            patch.object(
                dw.DFlashWorkerV2,
                "target_worker",
                new=property(lambda self: target_worker),
                create=True,
            ),
            patch.object(
                dw, "draft_tp_context", lambda layout: contextlib.nullcontext()
            ),
            get_context().override_server_args(
                cuda_graph_config=CudaGraphConfig(
                    decode=PhaseConfig(backend=Backend.FULL, max_bs=decode_max_bs)
                ),
            ),
            # init_all_cuda_graphs runs under no_grad.
            torch.no_grad(),
        ):
            worker.precapture_aux_graphs()
        return worker, captured

    def test_static_inputs_accept_in_place_copies(self):
        for projected in (False, True):
            with self.subTest(projected=projected):
                worker, captured = self._precapture(
                    projected=projected, max_running_requests=3, decode_max_bs=8
                )
                self.assertTrue(worker._aux_graphs_frozen)
                self.assertEqual(
                    [shape for _, shape in captured], [(1, 4), (2, 4), (3, 4)]
                )
                width = _PROJECTED_WIDTH if projected else _WIDTH
                with torch.no_grad():
                    for static, (bs, block) in captured:
                        self.assertFalse(any(t.is_inference() for t in static))
                        self.assertEqual(tuple(static[0].shape), (bs * block, width))
                        static[0].copy_(torch.ones_like(static[0]))

    def test_capture_stops_at_the_decode_graph_batch(self):
        worker, captured = self._precapture(
            projected=False, max_running_requests=6, decode_max_bs=2
        )
        self.assertEqual(worker._aux_graph_max_bs, 2)
        self.assertEqual([shape for _, shape in captured], [(1, 4), (2, 4)])


if __name__ == "__main__":
    unittest.main()
