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
            _draft_lm_head_dtype=None,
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
            dflash_worker_v2.envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_K31_GB_OPTIMIZATION.override(
                True
            ),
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


if __name__ == "__main__":
    unittest.main()
