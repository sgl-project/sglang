"""DSpine requires sampler capture to use a draft CUDA graph."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.speculative import dflash_worker_v2
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestDSpineDraftGraphEligibility(unittest.TestCase):
    def test_dspine_graph_requires_captured_sampler(self):
        worker = object.__new__(DFlashWorkerV2)
        worker.draft_parallel_layout = None
        worker.draft_model = SimpleNamespace(requires_draft_sampler_for_graph=True)
        worker._draft_worker = Mock()
        worker.draft_model_runner = SimpleNamespace(capture_tail_hooks=[])
        with (
            patch.object(
                dflash_worker_v2, "draft_pp_context", return_value=nullcontext()
            ),
            patch.object(
                dflash_worker_v2, "draft_tp_context", return_value=nullcontext()
            ),
            patch.object(dflash_worker_v2, "get_parallel") as get_parallel,
            patch.object(dflash_worker_v2, "get_exec") as get_exec,
            patch.object(dflash_worker_v2, "current_platform") as platform,
            patch.object(dflash_worker_v2, "is_cuda", return_value=False),
            patch.object(worker, "_maybe_build_draft_sampler") as build_sampler,
        ):
            get_parallel.return_value.attn_dp_enabled = False
            get_exec.return_value.graph.cuda_graph_config.decode.backend = object()
            platform.is_out_of_tree.return_value = False
            for sampler in (None, Mock()):
                with self.subTest(has_sampler=sampler is not None):
                    build_sampler.return_value = sampler
                    worker.init_cuda_graphs()
                    worker._draft_worker.init_cuda_graphs.assert_called_with(
                        capture_decode_cuda_graph=sampler is not None
                    )
            self.assertEqual(len(worker.draft_model_runner.capture_tail_hooks), 1)


if __name__ == "__main__":
    unittest.main()
