"""Loading the vocabulary shard must pad along the parameter's output axis."""

import unittest
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.parameter import ModelWeightParameter, PackedvLLMParameter
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestVocabParallelWeightLoader(CustomTestCase):
    def test_last_column_does_not_broadcast_into_padding(self):
        # Vocab of 9 padded to 16. Rank 1 owns one real column.
        head = ParallelLMHead(
            9,
            2,
            padding_size=8,
            tp_group=SimpleNamespace(world_size=2, rank_in_group=1),
        )
        param = ModelWeightParameter(
            data=torch.full((2, 8), -1.0),
            input_dim=0,
            output_dim=1,
            weight_loader=head.weight_loader,
        )
        weight = torch.arange(18, dtype=torch.float32).view(2, 9)
        head.weight_loader(param, weight)
        torch.testing.assert_close(
            param, torch.nn.functional.pad(weight[:, 8:], (0, 7))
        )

    def test_packed_columns_include_only_local_words(self):
        # 24 logical entries occupy three packed words. The fourth is padding.
        head = ParallelLMHead(
            24,
            2,
            padding_size=16,
            tp_group=SimpleNamespace(world_size=2, rank_in_group=1),
        )
        param = PackedvLLMParameter(
            data=torch.full((2, 2), -1, dtype=torch.int32),
            input_dim=0,
            output_dim=1,
            packed_dim=1,
            packed_factor=8,
            weight_loader=head.weight_loader,
        )
        weight = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int32)
        head.weight_loader(param, weight)
        self.assertEqual(param.tolist(), [[3, 0], [6, 0]])


if __name__ == "__main__":
    unittest.main()
