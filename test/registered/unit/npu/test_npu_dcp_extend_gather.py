"""Unit tests for sglang.srt.hardware_backend.npu.dcp_extend_gather."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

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
