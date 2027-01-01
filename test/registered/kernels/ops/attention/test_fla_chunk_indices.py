import unittest

import torch

from sglang.kernels.ops.attention.fla.index import prepare_chunk_indices
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestFlaChunkIndices(CustomTestCase):
    def test_empty_sequences_keep_their_ids(self):
        # Lengths 0, 5, 0, 0, 70, 0.
        cu_seqlens = torch.tensor([0, 0, 5, 5, 5, 75, 75], dtype=torch.int32)
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size=64)
        self.assertEqual(chunk_indices.dtype, cu_seqlens.dtype)
        self.assertEqual(chunk_indices.tolist(), [[1, 0], [4, 0], [4, 1]])

    def test_empty_batch_has_no_chunks(self):
        chunk_indices = prepare_chunk_indices(torch.tensor([0]), chunk_size=64)
        self.assertEqual(chunk_indices.shape, (0, 2))


if __name__ == "__main__":
    unittest.main()
