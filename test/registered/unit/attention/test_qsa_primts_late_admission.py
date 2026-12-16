"""Check the opt-in EAGLE scope and the execution-time eager fallback."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestPrimTSLateAdmission(CustomTestCase):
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
        with patch(
            "sglang.srt.model_executor.runner_backend.full_cuda_graph_backend.get_parallel",
            return_value=SimpleNamespace(tp_group=None),
        ):
            graph_backend = FullCudaGraphBackend(
                SimpleNamespace(device_module=torch.cuda)
            )
        from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
            DecodeCudaGraphRunner,
        )

        runner = Mock(
            spec=DecodeCudaGraphRunner,
            primts_backend=attn,
            model_runner=model,
            speculative_num_steps=1,
            attn_backend=attn,
            draft_extend_attn_backend=attn,
            backend=graph_backend,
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
            with patch.object(runner, "primts_backend", None):
                self.assertFalse(selected())
            with patch.object(runner, "ragged_verify_mode", True):
                self.assertEqual(selected(), draft)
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

    def test_compact_admission_uses_identity_and_shape_without_host_readback(self):
        from sglang.srt.layers.attention.qsa.primts import PrimTSReader
        from sglang.srt.layers.attention.qsa.primts_compact import CompactGraph
        from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
            QwenSparseAttnBackend,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode

        slots = torch.arange(256, dtype=torch.int32).view(4, 64)
        pool = SimpleNamespace(req_to_token=slots, primts_faults=None)
        backend = QwenSparseAttnBackend()
        backend.primts = PrimTSReader()
        backend._mtp_shared_sparse_indices = None
        backend.req_to_token = slots
        backend.req_to_token_pool = pool
        backend._compact_graph = CompactGraph(slots, pool)
        self.assertIs(backend._compact_graph.faults, CompactGraph(slots, pool).faults)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            req_pool_indices=torch.tensor([1]),
            seq_lens=torch.tensor([32]),
            batch_size=1,
        )
        admitted = backend.primts_graph_pages_representable
        with (
            patch.object(torch.Tensor, "item", side_effect=AssertionError),
            patch.object(torch.Tensor, "cpu", side_effect=AssertionError),
            patch.object(backend, "_primts_pages", side_effect=AssertionError),
        ):
            for mode in (ForwardMode.TARGET_VERIFY, ForwardMode.DRAFT_EXTEND_V2):
                batch.forward_mode = mode
                self.assertTrue(admitted(batch))
                slots[1, 31] = 193
                self.assertTrue(admitted(batch))
                with patch.object(pool, "req_to_token", slots.clone()):
                    self.assertFalse(admitted(batch))
                with patch.object(batch, "seq_lens", torch.tensor([32, 33])):
                    self.assertFalse(admitted(batch))

    def test_large_native_buckets_do_not_require_compact_admission(self):
        from sglang.srt.layers.attention.qsa.primts import PrimTSReader
        from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
            QwenSparseAttnBackend,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode

        backend = QwenSparseAttnBackend()
        backend.primts = PrimTSReader()
        backend._compact_graph = Mock()
        backend._compact_graph.compatible.return_value = False
        for mode in (ForwardMode.TARGET_VERIFY, ForwardMode.DRAFT_EXTEND_V2):
            for n in (8, 9, 12, 16):
                batch = SimpleNamespace(
                    forward_mode=mode, req_pool_indices=torch.arange(n)
                )
                with self.subTest(mode=mode, n=n):
                    self.assertEqual(backend._compact_selected(mode, n), n <= 8)
                    self.assertEqual(
                        backend.primts_graph_pages_representable(batch), n > 8
                    )
        self.assertEqual(backend._compact_graph.compatible.call_count, 2)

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
