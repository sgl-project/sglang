"""Unit tests for chunked mmap-safe tensor copying in ShardedStateLoader."""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.model_loader import loader
from sglang.srt.model_loader.loader import ShardedStateLoader, _copy_sharded_tensor
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _FakeCudaDestination:
    """Thin CPU-backed tensor wrapper that reports a CUDA device for unit tests."""

    def __init__(self, tensor: torch.Tensor):
        self._tensor = tensor
        self.device = torch.device("cuda", 0)
        self.copied_chunks: list[tuple[int, int]] = []

    def copy_(self, src: torch.Tensor):
        self.copied_chunks.append((src.data_ptr(), src.numel() * src.element_size()))
        self._tensor.copy_(src)
        return self

    def __getitem__(self, item):
        sub = _FakeCudaDestination(self._tensor[item])
        sub.copied_chunks = self.copied_chunks
        return sub


class TestShardedStateLoaderCopy(CustomTestCase):
    def test_discrete_gpu_copies_directly_without_cloning(self):
        src = torch.arange(64, dtype=torch.float32).reshape(8, 8)
        dst = _FakeCudaDestination(torch.empty_like(src))

        with patch.object(loader, "_is_integrated_cuda_device", return_value=False):
            _copy_sharded_tensor(dst, src, chunk_bytes=32)

        self.assertTrue(torch.equal(dst._tensor, src))
        self.assertEqual(len(dst.copied_chunks), 1)
        self.assertEqual(dst.copied_chunks[0][0], src.data_ptr())

    def test_integrated_gpu_chunks_large_tensor_with_bounded_clones(self):
        src = torch.arange(160, dtype=torch.float32).reshape(10, 16)
        dst = _FakeCudaDestination(torch.empty_like(src))
        # Each row is 64 bytes; chunk_bytes=192 holds 3 rows -> 4 chunks (3, 3, 3, 1).
        with patch.object(loader, "_is_integrated_cuda_device", return_value=True):
            _copy_sharded_tensor(dst, src, chunk_bytes=192)

        self.assertTrue(torch.equal(dst._tensor, src))
        self.assertEqual([nbytes for _, nbytes in dst.copied_chunks], [192, 192, 192, 64])
        for ptr, _ in dst.copied_chunks:
            self.assertNotEqual(ptr, src.data_ptr())

    def test_integrated_gpu_handles_edge_shapes(self):
        cases = [
            torch.tensor(3.5, dtype=torch.float32),  # 0-D scalar
            torch.arange(16, dtype=torch.float32).reshape(1, 16),  # single row
            torch.arange(8, dtype=torch.float32).reshape(2, 4),  # fits in one chunk
            torch.arange(40, dtype=torch.float32).reshape(2, 20),  # single row > chunk
            torch.empty((4, 0), dtype=torch.float32),  # zero-byte row
        ]
        with patch.object(loader, "_is_integrated_cuda_device", return_value=True):
            for src in cases:
                dst = _FakeCudaDestination(torch.empty_like(src))
                _copy_sharded_tensor(dst, src, chunk_bytes=64)
                self.assertTrue(torch.equal(dst._tensor, src))
                self.assertEqual(len(dst.copied_chunks), 1)

    def test_copy_padded_shard_uses_sharded_copy_helper(self):
        src = torch.arange(24, dtype=torch.float32).reshape(6, 4)
        dst = torch.full((8, 4), -1.0, dtype=torch.float32)

        with patch.object(loader, "_copy_sharded_tensor", wraps=_copy_sharded_tensor) as spy:
            ShardedStateLoader._copy_padded_shard(
                destination=dst,
                source=src,
                original_shape=src.shape,
                split_dim=0,
                num_parts=2,
            )

        self.assertEqual(spy.call_count, 2)
        self.assertTrue(torch.equal(dst[0:3], src[0:3]))
        self.assertTrue(torch.equal(dst[3:4], torch.zeros((1, 4))))
        self.assertTrue(torch.equal(dst[4:7], src[3:6]))
        self.assertTrue(torch.equal(dst[7:8], torch.zeros((1, 4))))


if __name__ == "__main__":
    unittest.main()
