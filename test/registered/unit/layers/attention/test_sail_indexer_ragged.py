"""Regression coverage for the shared eager-prefill call into SailIndexer."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=5, suite="extra-test-1-gpu-ppu")


class TestSailRaggedIndexer(CustomTestCase):
    def setUp(self):
        from sglang.srt.hardware_backend.sail.attention.dsa_indexer import SailIndexer

        self.ragged = SailIndexer._get_topk_ragged
        self.indexer = SimpleNamespace(index_topk=2, linear_gate=None, use_int8=True)
        self.q = torch.zeros(2, 4, 128, dtype=torch.int8)
        self.weights = torch.ones(2, 4, 1)
        self.metadata = Mock()
        self.metadata.get_indexer_kvcache_range.return_value = (torch.empty(0), None)

    def test_eager_keyword_and_legacy_output_buffer(self):
        args = (self.indexer, None, 0, self.q, self.weights, self.metadata)
        out = self.ragged(*args, x=torch.zeros(2, 16))
        torch.testing.assert_close(out, torch.full((2, 2), -1, dtype=torch.int32))
        self.assertIs(self.ragged(*args, out), out)

    def test_flashindexer_receives_hidden_states(self):
        self.metadata.get_indexer_kvcache_range.return_value = (torch.zeros(2), None)
        self.metadata.get_indexer_seq_len_cpu.side_effect = StopIteration
        self.indexer.linear_gate = object()
        self.indexer.use_int8 = False
        q = self.q.bfloat16()
        x = torch.ones(2, 16, dtype=torch.bfloat16)
        select = Mock(return_value=(q, self.weights.squeeze(-1)))
        self.indexer._select_flashindexer_heads = select
        args = (self.indexer, None, 0, q, self.weights, self.metadata)
        with self.assertRaisesRegex(ValueError, "hidden states"):
            self.ragged(*args)
        with self.assertRaises(StopIteration):
            self.ragged(*args, x=x)
        select.assert_called_once()
        self.assertIs(select.call_args.args[0], q)
        self.assertEqual(select.call_args.args[1].shape, (2, 4))
        self.assertIs(select.call_args.args[2], x)

    def test_flashindexer_rejects_unsupported_formats(self):
        self.metadata.get_indexer_kvcache_range.return_value = (torch.zeros(2), None)
        self.indexer.linear_gate = object()
        for q in (self.q, (self.q, self.weights)):
            self.indexer.use_int8 = isinstance(q, torch.Tensor)
            with self.assertRaisesRegex(ValueError, "FP8 or BF16"):
                self.ragged(
                    self.indexer, None, 0, q, self.weights, self.metadata, x=self.q
                )


if __name__ == "__main__":
    unittest.main()
