import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa import dsa_token_shard as dsa
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestNpuDsaQueryLensCache(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(envs.SGLANG_NPU_DSA_CACHE_QUERY_LENS.override(True))

    def test_disabled_cache_reads_live_lengths(self):
        batch = SimpleNamespace(
            extend_seq_lens=torch.tensor([1, 3], dtype=torch.int32),
            forward_mode=ForwardMode.EXTEND,
        )
        with envs.SGLANG_NPU_DSA_CACHE_QUERY_LENS.override(False):
            first = dsa.npu_dsa_extend_query_lens(batch)
            batch.extend_seq_lens[0] = 5
            self.assertEqual(first.tolist(), [1, 4])
            self.assertEqual(dsa.npu_dsa_extend_query_lens(batch).tolist(), [5, 8])

    def test_rebinding_the_length_tensor_invalidates_the_cached_ends(self):
        batch = SimpleNamespace(
            extend_seq_lens=torch.tensor([1, 3], dtype=torch.int32),
            forward_mode=ForwardMode.EXTEND,
        )
        first = dsa.npu_dsa_extend_query_lens(batch)
        self.assertIs(dsa.npu_dsa_extend_query_lens(batch), first)
        batch.extend_seq_lens = torch.tensor([2, 3], dtype=torch.int32)
        self.assertEqual(dsa.npu_dsa_extend_query_lens(batch).tolist(), [2, 5])

    def test_prefill_graph_reads_live_lengths(self):
        batch = SimpleNamespace(
            extend_seq_lens=torch.tensor([1, 3], dtype=torch.int32),
            forward_mode=ForwardMode.EXTEND,
        )
        with patch.object(dsa, "is_in_prefill_graph_scope", return_value=True):
            self.assertEqual(dsa.npu_dsa_extend_query_lens(batch).tolist(), [1, 4])
            batch.extend_seq_lens[0] = 5
            self.assertEqual(dsa.npu_dsa_extend_query_lens(batch).tolist(), [5, 8])


if __name__ == "__main__":
    unittest.main()
