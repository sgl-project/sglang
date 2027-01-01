import unittest
from types import SimpleNamespace

import torch
from transformers import XLMRobertaConfig

from sglang.srt.layers.sparse_pooler import SparsePooler
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestSparsePooler(unittest.TestCase):
    def test_packed_lexical_weights(self):
        config = XLMRobertaConfig(vocab_size=23, hidden_size=1)
        pooler = SparsePooler(config)
        pooler.load_weights({"weight": torch.ones(1, 1), "bias": torch.zeros(1)})
        ids = torch.tensor([0, 5, 9, 5, 2, 0, 5, 7, 2, 1, 0, 2])
        hidden = torch.tensor([9, 1, -2, 3, 8, 6, 8, 2, 3, 1, 4, 5]).float()
        batch = SimpleNamespace(input_ids=ids, extend_seq_lens=torch.tensor([5, 5, 2]))

        with torch.sparse.check_sparse_tensor_invariants():
            result = pooler(hidden.unsqueeze(-1), batch)
        sparse = result.embeddings
        self.assertEqual(sparse.layout, torch.sparse_coo)
        self.assertTrue(sparse.is_coalesced())
        self.assertEqual(sparse.shape, (3, 23))
        self.assertEqual(sparse.indices().tolist(), [[0, 1, 1], [5, 5, 7]])
        self.assertEqual(sparse.values().tolist(), [3, 8, 2])
        self.assertIsNone(result.pooled_hidden_states)

    def test_all_special_tokens_keep_empty_rows(self):
        config = XLMRobertaConfig(vocab_size=23, hidden_size=1, pad_token_id=None)
        pooler = SparsePooler(config)
        pooler.load_weights({"weight": torch.ones(1, 1), "bias": torch.zeros(1)})
        batch = SimpleNamespace(
            input_ids=torch.tensor([0, 2, 0, 2]),
            extend_seq_lens=torch.tensor([2, 2]),
        )
        sparse = pooler(torch.ones(4, 1), batch).embeddings
        self.assertEqual(sparse.shape, (2, 23))
        self.assertEqual(sparse.indices().shape, (2, 0))
        self.assertEqual(sparse.values().numel(), 0)
