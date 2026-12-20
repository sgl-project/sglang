"""When the DFlash-family workers capture a draft CUDA graph:
DSpine requires sampler capture, and DSpark requires free memory except on gfx942."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.speculative import dflash_worker_v2
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.srt.speculative.dspark_components import dspark_worker_v2
from sglang.srt.speculative.dspark_components.dspark_worker_v2 import DSparkWorkerV2
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestDSpineDraftGraphEligibility(unittest.TestCase):
    def test_dspine_graph_requires_captured_sampler(self):
        worker = SimpleNamespace(
            _hosts_draft=True,
            device="cuda",
            gpu_id=0,
            _tp_sync=Mock(available_memory_gb=Mock(return_value=2.0)),
            draft_parallel_layout=None,
            draft_model=SimpleNamespace(requires_draft_sampler_for_graph=True),
            corrector=None,
            _megakernel_dflash_runtime=None,
            _use_aux_graph=False,
            _draft_worker=Mock(),
            draft_model_runner=SimpleNamespace(capture_tail_hooks=[]),
            _maybe_build_draft_sampler=Mock(),
        )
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
            patch.object(dflash_worker_v2, "is_cuda", return_value=True),
            dflash_worker_v2.envs.SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH.override(True),
        ):
            get_parallel.return_value.attn_dp_enabled = False
            get_exec.return_value.graph.cuda_graph_config.decode.backend = object()
            platform.is_out_of_tree.return_value = False
            for sampler in (None, Mock()):
                with self.subTest(has_sampler=sampler is not None):
                    worker._install_draft_l2_prefetch = Mock()
                    worker._maybe_build_draft_sampler.return_value = sampler
                    DFlashWorkerV2.init_cuda_graphs(worker)
                    worker._draft_worker.init_cuda_graphs.assert_called_with(
                        capture_decode_cuda_graph=sampler is not None
                    )
                    self.assertEqual(
                        worker._install_draft_l2_prefetch.call_count,
                        int(sampler is not None),
                    )
            self.assertEqual(len(worker.draft_model_runner.capture_tail_hooks), 1)


class TestDSparkDraftGraphMemoryGate(CustomTestCase):
    def _captures(self, *, free_gb: float, gfx942: bool) -> bool:
        worker = SimpleNamespace(
            _hosts_draft=True,
            _decode_graph_allowed=True,
            device="cuda",
            gpu_id=0,
            _tp_sync=Mock(available_memory_gb=Mock(return_value=free_gb)),
            _draft_graph_group=None,
            _draft_context=nullcontext,
            _maybe_build_draft_sampler=Mock(return_value=None),
            _draft_sampler=None,
            _proposer=Mock(),
            _draft_worker=Mock(),
            draft_model_runner=SimpleNamespace(capture_tail_hooks=[]),
        )
        with (
            patch.object(
                dspark_worker_v2, "draft_pp_context", return_value=nullcontext()
            ),
            patch.object(dspark_worker_v2, "is_cuda_alike", return_value=True),
            patch.object(dspark_worker_v2, "is_gfx942_supported", return_value=gfx942),
        ):
            DSparkWorkerV2.init_cuda_graphs(worker)
        (call,) = worker._draft_worker.init_cuda_graphs.call_args_list
        return call.kwargs["capture_decode_cuda_graph"]

    def test_gfx942_captures_below_the_free_memory_gate(self):
        self.assertTrue(self._captures(free_gb=0.5, gfx942=True))
        self.assertFalse(self._captures(free_gb=0.5, gfx942=False))
        self.assertTrue(self._captures(free_gb=2.0, gfx942=False))


if __name__ == "__main__":
    unittest.main()
