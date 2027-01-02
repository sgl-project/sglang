"""Regression tests for FP32 Nemotron mean pooling with scheduler padding."""

import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from sglang.srt.layers.pooler import PoolingType
from sglang.srt.models.nemotron3_embedding import _FP32Pooler
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestNemotronMeanPooling(unittest.TestCase):
    def test_equal_length_requests_are_numerically_independent(self):
        # Both requests are constant. Adding the second request to the
        # first one's FP32 running sum would round its contribution to zero.
        hidden = torch.tensor(
            [[8192, 8192]] * 4 + [[2**-16, -(2**-16)]] * 4 + [[float("nan")] * 2],
            dtype=torch.bfloat16,
        )
        batch = SimpleNamespace(
            extend_seq_lens_cpu=[4, 4],
            extend_seq_lens=torch.tensor([4, 4]),
            dimensions=None,
        )
        pool = _FP32Pooler(PoolingType.MEAN, normalize=True)
        actual = pool(hidden, batch).embeddings
        expected = F.normalize(hidden[[0, 4]].float(), dim=-1)
        torch.testing.assert_close(actual, expected)

    def test_lengths_and_dimension_truncation(self):
        hidden = torch.arange(1, 25).reshape(6, 4).to(torch.bfloat16)
        pool = _FP32Pooler(PoolingType.MEAN, normalize=True)
        for lengths, host_lengths, dims in [
            ([5], [5], [2]),
            ([2, 2], [2, 2], [2, 3]),
            ([3, 1], [3, 1], [3, 2]),
            ([2, 2], None, [3, 2]),
        ]:
            with self.subTest(lengths=lengths, host_lengths=host_lengths, dims=dims):
                batch = SimpleNamespace(
                    extend_seq_lens_cpu=host_lengths,
                    extend_seq_lens=torch.tensor(lengths),
                    dimensions=dims,
                )
                actual = pool(hidden, batch).embeddings
                rows = hidden[: sum(lengths)].split(lengths)
                self.assertEqual(len(actual), len(rows))
                for output, row, dim in zip(actual, rows, dims):
                    expected = F.normalize(row.float().mean(0)[:dim], dim=0)
                    torch.testing.assert_close(output, expected)


if __name__ == "__main__":
    unittest.main()
