"""Unit tests for sglang.srt.hardware_backend.npu.dcp_extend_gather."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.hardware_backend.npu import dcp_extend_gather as g
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=5, suite="extra-a-test-npu")


def _forward_batch(**attrs) -> ForwardBatch:
    """A ForwardBatch built without its dataclass ``__init__``.

    Fields are set by name, so a case only declares the ones it reads.
    """
    fb = object.__new__(ForwardBatch)
    for key, value in attrs.items():
        setattr(fb, key, value)
    return fb


class TestDcpExtendGathersKv(CustomTestCase):
    def test_large_extend_takes_kv(self):
        with patch.object(g, "DCP_EXTEND_QUERY_GATHER_MAX_TOKENS", 5):
            self.assertTrue(
                g.dcp_extend_gathers_kv(
                    [0],
                    [6],
                    num_heads=2,
                    kv_lora_rank=8,
                    qk_rope_head_dim=4,
                    kv_elem_size=2,
                )
            )

    def test_kv_cheaper_with_short_extend(self):
        # row=24, per_query_token=120; prefix 10 * 24 = 240 <= 10 * 120
        self.assertTrue(
            g.dcp_extend_gathers_kv(
                [10],
                [10],
                num_heads=2,
                kv_lora_rank=8,
                qk_rope_head_dim=4,
                kv_elem_size=2,
            )
        )

    def test_query_cheaper_with_long_prefix(self):
        # prefix 100 * 24 = 2400 > 1 * 120
        self.assertFalse(
            g.dcp_extend_gathers_kv(
                [100],
                [1],
                num_heads=2,
                kv_lora_rank=8,
                qk_rope_head_dim=4,
                kv_elem_size=2,
            )
        )


class TestGatherBuffer(CustomTestCase):
    def setUp(self):
        g._dcp_extend_gather_buffers.clear()

    def tearDown(self):
        g._dcp_extend_gather_buffers.clear()

    def test_allocates_and_reuses(self):
        ref = torch.zeros(2, 4)
        buf = g.dcp_extend_gather_buffer("x", ref, 3)
        self.assertEqual(buf.shape, (3, 4))
        again = g.dcp_extend_gather_buffer("x", ref, 2)
        self.assertEqual(again.data_ptr(), buf.data_ptr())
        self.assertEqual(len(g._dcp_extend_gather_buffers), 1)

    def test_grows(self):
        ref = torch.zeros(2, 4)
        buf = g.dcp_extend_gather_buffer("x", ref, 3)
        bigger = g.dcp_extend_gather_buffer("x", ref, 5)
        self.assertEqual(bigger.shape, (5, 4))
        self.assertNotEqual(bigger.data_ptr(), buf.data_ptr())

    def test_aligned_capacity_reuses_across_one_row_growth(self):
        ref = torch.empty(1, 4)
        buf = g.dcp_extend_gather_buffer("aligned", ref, 5, capacity_alignment=8)
        self.assertEqual(buf.shape, (5, 4))
        for rows in (6, 7, 8):
            view = g.dcp_extend_gather_buffer(
                "aligned", ref, rows, capacity_alignment=8
            )
            self.assertEqual(view.shape[0], rows)
            self.assertEqual(view.data_ptr(), buf.data_ptr())
        bigger = g.dcp_extend_gather_buffer("aligned", ref, 9, capacity_alignment=8)
        self.assertNotEqual(bigger.data_ptr(), buf.data_ptr())
        self.assertEqual(next(iter(g._dcp_extend_gather_buffers.values())).shape[0], 16)


class TestPackedSendReuse(TestGatherBuffer):
    def test_reuse_and_padding(self):
        plan = g.plan_dcp_packed_read(13, 3, 4, 2)
        source = torch.arange(60, dtype=torch.float32).view(10, 6)
        for rank, rows in enumerate(plan.local_lens):
            indices = torch.arange(rows - 1, -1, -1, dtype=torch.int64)
            send = g.dcp_packed_send_into(source, indices, plan, rank, "send")
            self.assertTrue(torch.equal(send[:rows, 0], source[indices]))
            self.assertEqual(send[rows:].count_nonzero().item(), 0)
            if rank == 0:
                ptr = send.data_ptr()
            else:
                self.assertEqual(send.data_ptr(), ptr)


class TestPackedPrefetchSchedule(CustomTestCase):
    def test_single_slot_prefetch_after_attention(self):
        from sglang.srt.hardware_backend.npu.modules import (
            deepseek_v2_attention_mla_npu as mla,
        )

        pool = SimpleNamespace(k_buffer=[None, None], layer_num=2, start_layer=0)
        m = SimpleNamespace(layer_id=0)
        metadata = SimpleNamespace(packed_pending=None, packed_started=False)
        plan = object()
        self.enterContext(patch.object(mla.torch, "npu", create=True))
        with (
            patch.object(mla, "is_tbo_enabled", return_value=False),
            patch.dict(os.environ, TORCH_HCCL_BLOCKING_WAIT="0"),
            mla.envs.SGLANG_NPU_DCP_SINGLE_GATHER_BUFFER.override(True),
            mla.envs.SGLANG_NPU_DCP_GATHER_PREFETCH.override(True),
        ):
            prefetcher = mla._DcpGatherPrefetcher()
        prefetcher._supports_direct_send = Mock(return_value=True)
        prefetcher._gather_prefix = Mock(
            side_effect=lambda m, metadata, plan, layer: (layer, Mock(), Mock(), Mock())
        )
        with (
            patch.object(mla, "get_token_to_kv_pool", return_value=pool),
            patch.object(mla.torch.npu, "current_stream", return_value=Mock()),
            patch.object(mla, "_write_packed_extend_tail"),
        ):
            prefetcher.prime(m, metadata, plan)
            prefetcher.take(m, metadata, plan, None, None)
            self.assertEqual(prefetcher._gather_prefix.call_count, 1)
            self.assertIsNone(metadata.packed_pending)
            prefetcher.finish(m, metadata, plan)
            self.assertEqual(prefetcher._gather_prefix.call_count, 2)
            self.assertEqual(metadata.packed_pending[0], 1)
            m.layer_id = 1
            prefetcher.prime(m, metadata, plan)
            prefetcher.take(m, metadata, plan, None, None)
            prefetcher.finish(m, metadata, plan)
            self.assertEqual(prefetcher._gather_prefix.call_count, 2)
            self.assertIsNone(metadata.packed_pending)


class TestPlan(CustomTestCase):
    def test_piece_index(self):
        piece = g._dcp_extend_gather_piece(
            [("prefix", torch.arange(0, 4), 0)],
            dcp_size=2,
            send_start=0,
            send_end=4,
            extend_start=0,
            extend_end=0,
            out_start=0,
            out_end=4,
            interleave_size=1,
        )
        self.assertEqual(piece.scratch_rows, 8)
        self.assertEqual(piece.index.numel(), 4)

    def test_piece_with_extend(self):
        piece = g._dcp_extend_gather_piece(
            [("extend", 0, 3)],
            dcp_size=2,
            send_start=0,
            send_end=0,
            extend_start=0,
            extend_end=3,
            out_start=0,
            out_end=3,
            interleave_size=1,
        )
        self.assertEqual(piece.scratch_rows, 3)
        self.assertEqual(piece.index.tolist(), [0, 1, 2])

    def test_plan_structure(self):
        plan = g.plan_dcp_extend_gather(
            [4], [2], dcp_size=2, dcp_rank=0, max_piece_gather_rows=100
        )
        self.assertEqual(len(plan.local_lens), 1)
        self.assertEqual(plan.send_rows, sum(plan.padded_lens))
        self.assertGreaterEqual(len(plan.pieces), 1)
        self.assertGreaterEqual(plan.scratch_rows, 1)

    def test_plan_splits_into_pieces(self):
        # wide prefix, tiny piece budget so more than one piece is emitted
        plan = g.plan_dcp_extend_gather(
            [16], [4], dcp_size=2, dcp_rank=0, max_piece_gather_rows=4
        )
        self.assertGreater(len(plan.pieces), 1)


class TestBuildPlan(CustomTestCase):
    def test_not_extend_returns_none(self):
        fb = _forward_batch(forward_mode=ForwardMode.DECODE)
        self.assertIsNone(
            g.build_dcp_extend_gather_plan(
                fb, interleave_size=1, device=torch.device("cpu")
            )
        )

    def test_prefill_cp_returns_none(self):
        fb = _forward_batch(forward_mode=ForwardMode.EXTEND)
        with patch.object(g, "dsa_use_prefill_cp", return_value=True):
            self.assertIsNone(
                g.build_dcp_extend_gather_plan(
                    fb, interleave_size=1, device=torch.device("cpu")
                )
            )

    def test_builds_and_moves_index(self):
        fb = _forward_batch(
            forward_mode=ForwardMode.EXTEND,
            extend_prefix_lens_cpu=[4],
            extend_seq_lens_cpu=[2],
        )
        with (
            patch.object(g, "dsa_use_prefill_cp", return_value=False),
            patch.object(
                g, "get_parallel", return_value=SimpleNamespace(dcp_size=2, dcp_rank=0)
            ),
        ):
            out = g.build_dcp_extend_gather_plan(
                fb, interleave_size=1, device=torch.device("cpu")
            )
        self.assertIsNotNone(out)
        self.assertEqual(out.local_lens, [2])
        self.assertGreaterEqual(len(out.pieces), 1)
        self.assertEqual(out.pieces[0].index.device, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
