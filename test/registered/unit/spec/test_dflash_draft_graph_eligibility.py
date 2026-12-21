"""When the DFlash-family workers capture a draft CUDA graph:
DSpine requires sampler capture, and DSpark requires free memory, which gfx942
confirms with an allocation."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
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
    def _init(
        self,
        *,
        free_gb: float,
        gfx942: bool,
        can_allocate: bool = True,
        group_can_allocate: bool | None = None,
        allowed: bool = True,
    ):
        tp_sync = Mock(
            available_memory_gb=Mock(return_value=free_gb),
            group_all=Mock(
                side_effect=lambda site, flag, *, group: (
                    flag if group_can_allocate is None else group_can_allocate
                )
            ),
        )
        worker = SimpleNamespace(
            _hosts_draft=True,
            _decode_graph_allowed=allowed,
            device="cuda",
            gpu_id=0,
            _tp_sync=tp_sync,
            _draft_graph_group="draft-group",
            _draft_context=nullcontext,
            _maybe_build_draft_sampler=Mock(return_value="sampler"),
            _draft_sampler=None,
            _proposer=Mock(),
            _draft_worker=Mock(),
            draft_model_runner=SimpleNamespace(capture_tail_hooks=[]),
        )
        worker._fits_below_memory_gate = lambda available_mem: (
            DSparkWorkerV2._fits_below_memory_gate(worker, available_mem)
        )
        with (
            envs.SGLANG_DSPARK_FOLDED_PROPOSAL.override(True),
            patch.object(
                dspark_worker_v2, "draft_pp_context", return_value=nullcontext()
            ),
            patch.object(dspark_worker_v2, "is_cuda_alike", return_value=True),
            patch.object(dspark_worker_v2, "is_gfx942_supported", return_value=gfx942),
            patch.object(
                dspark_worker_v2, "make_draft_sampler_capture_hook", return_value="hook"
            ),
            patch.object(
                dspark_worker_v2, "_can_allocate", return_value=can_allocate
            ) as probe,
        ):
            DSparkWorkerV2.init_cuda_graphs(worker)
        (call,) = worker._draft_worker.init_cuda_graphs.call_args_list
        return worker, probe, call.kwargs["capture_decode_cuda_graph"]

    def test_other_platforms_keep_the_gate_and_do_not_allocate(self):
        worker, probe, captures = self._init(free_gb=0.5, gfx942=False)
        self.assertFalse(captures)
        probe.assert_not_called()
        worker._tp_sync.group_all.assert_not_called()
        self.assertTrue(self._init(free_gb=2.0, gfx942=False)[2])

    def test_gfx942_captures_below_the_gate_when_the_gate_size_allocates(self):
        worker, probe, captures = self._init(free_gb=0.47, gfx942=True)
        self.assertTrue(captures)
        probe.assert_called_once_with(device="cuda", num_bytes=1 << 30)
        self.assertEqual(worker.draft_model_runner.capture_tail_hooks, ["hook"])

    def test_gfx942_keeps_the_eager_draft_when_memory_is_short(self):
        """A rank that cannot get the gate's memory selects the eager draft,
        with no capture hook; it must not go on to a capture that fails."""
        worker, _, captures = self._init(free_gb=0.0, gfx942=True, can_allocate=False)
        self.assertFalse(captures)
        worker._proposer.attach_draft_sampler.assert_not_called()
        self.assertEqual(worker.draft_model_runner.capture_tail_hooks, [])

    def test_gfx942_decides_for_the_draft_group(self):
        # this rank can allocate, another rank of the group cannot
        worker, _, captures = self._init(
            free_gb=0.47, gfx942=True, can_allocate=True, group_can_allocate=False
        )
        self.assertFalse(captures)
        (free_call,) = worker._tp_sync.available_memory_gb.call_args_list
        (all_call,) = worker._tp_sync.group_all.call_args_list
        for call in (free_call, all_call):
            self.assertIs(call.args[0], dspark_worker_v2.SpecTpSyncSite.DSPARK_MEM)
            self.assertEqual(call.kwargs["group"], "draft-group")
        self.assertIs(all_call.kwargs["flag"], True)

    def test_disabled_graphs_stay_disabled(self):
        for free_gb in (0.47, 5.0):
            with self.subTest(free_gb=free_gb):
                _, probe, captures = self._init(
                    free_gb=free_gb, gfx942=True, allowed=False
                )
                self.assertFalse(captures)
                probe.assert_not_called()

    def test_probe_reports_an_allocation_that_fails(self):
        self.assertTrue(dspark_worker_v2._can_allocate(device="cpu", num_bytes=1024))
        with patch.object(
            dspark_worker_v2.torch, "zeros", side_effect=torch.OutOfMemoryError
        ):
            self.assertFalse(
                dspark_worker_v2._can_allocate(device="cpu", num_bytes=1024)
            )


if __name__ == "__main__":
    unittest.main()
