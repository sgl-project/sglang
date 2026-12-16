"""Rotary embedding handles a batch containing no token positions."""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestRotaryEmbeddingEmpty(CustomTestCase):
    def setUp(self):
        with patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True):
            self.rope = RotaryEmbedding(64, 32, 8, 10000, True, torch.float32)

    def test_empty_preserves_query_and_key(self):
        positions = torch.empty(0, dtype=torch.long)
        for layout in ("flattened", "headed"):
            query_shape = (0, 128) if layout == "flattened" else (0, 2, 64)
            key_shape = (0, 64) if layout == "flattened" else (0, 1, 64)
            query, key = torch.empty(query_shape), torch.empty(key_shape)
            for method in (self.rope.forward_native, self.rope.forward_cuda):
                with self.subTest(layout=layout, method=method.__name__):
                    with patch(
                        "sglang.srt.layers.rotary_embedding.base."
                        "apply_rope_with_cos_sin_cache_inplace",
                        create=True,
                    ) as kernel:
                        actual_q, actual_k = method(positions, query, key)
                        kernel.assert_not_called()
                    self.assertIs(actual_q, query)
                    self.assertIs(actual_k, key)

    def test_nonempty_native_rotates_only_prefix(self):
        query = torch.ones(1, 128)
        key = torch.ones(1, 64)
        q, k = self.rope.forward_native(torch.tensor([1]), query, key)
        for result, original in ((q, query), (k, key)):
            result = result.view(1, -1, 64)
            original = original.view(1, -1, 64)
            self.assertFalse(torch.equal(result[..., :32], original[..., :32]))
            torch.testing.assert_close(result[..., 32:], original[..., 32:])

    def test_nonempty_cuda_reaches_kernel(self):
        positions = torch.tensor([1])
        query = torch.ones(1, 128)
        key = torch.ones(1, 64)
        with patch(
            "sglang.srt.layers.rotary_embedding.base."
            "apply_rope_with_cos_sin_cache_inplace",
            create=True,
        ) as kernel:
            self.rope.forward_cuda(positions, query, key)
        kernel.assert_called_once()
        self.assertEqual(kernel.call_args.kwargs["q"].shape, (1, 2, 32))
        self.assertEqual(kernel.call_args.kwargs["k"].shape, (1, 1, 32))


if __name__ == "__main__":
    unittest.main()
