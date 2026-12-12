"""Check the opt-in EAGLE scope and the execution-time eager fallback."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestPrimTSLateAdmission(unittest.TestCase):
    def test_only_one_step_eagle_without_a_plan_stream(self):
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
            FullCudaGraphBackend,
        )
        from sglang.srt.speculative.eagle_worker_common import (
            defer_primts_eagle_admission,
        )
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        model = SimpleNamespace(spec_algorithm=SpeculativeAlgorithm.EAGLE)
        reader = SimpleNamespace(late_admission=True, phase="all")
        attn = SimpleNamespace(primts=reader, _mtp_shared_sparse_indices=None)
        runner = SimpleNamespace(
            model_runner=model,
            speculative_num_steps=1,
            attn_backend=attn,
            draft_extend_attn_backend=attn,
            backend=object.__new__(FullCudaGraphBackend),
            ragged_verify_mode=False,
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            has_grammar=False,
            seq_lens=torch.tensor([63]),
        )
        for draft in (False, True):

            def selected(stream=None):
                return defer_primts_eagle_admission(
                    runner, batch, stream, 1, 2, draft=draft
                )

            self.assertTrue(selected())
            self.assertFalse(selected(object()))
            for algo in (
                SpeculativeAlgorithm.STANDALONE,
                SpeculativeAlgorithm.EAGLE3,
                SpeculativeAlgorithm.FROZEN_KV_MTP,
            ):
                with patch.object(model, "spec_algorithm", algo):
                    self.assertFalse(selected())
            with patch.object(runner, "speculative_num_steps", 2):
                self.assertFalse(selected())
            with patch.object(reader, "late_admission", False):
                self.assertFalse(selected())
            with patch.object(reader, "phase", "prefill"):
                self.assertFalse(selected())
            with patch.object(runner, "backend", object()):
                self.assertFalse(selected())

    def test_execution_rejection_prepares_eager_metadata_once(self):
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.speculative.eagle_worker_common import check_draft_extend_graph

        fb = Mock(forward_mode=ForwardMode.DRAFT_EXTEND_V2)
        runner = Mock()
        runner.can_run_graph.return_value = False
        model = Mock()
        with patch(
            "sglang.srt.speculative.eagle_worker_common.is_npu", return_value=False
        ):
            self.assertFalse(
                check_draft_extend_graph(fb, runner, model, prepare_eager=True)
            )
        runner.can_run_graph.assert_called_once_with(fb)
        model.attn_backend.init_forward_metadata.assert_called_once_with(fb)
        fb.mark_forward_metadata_ready.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
