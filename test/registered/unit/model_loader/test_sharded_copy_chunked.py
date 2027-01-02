"""Sharded-state copies must reproduce mmap'd checkpoint tensors exactly."""

import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import safe_open, save_file

from sglang.srt.model_loader.loader import (
    ShardedStateLoader,
    _copy_loaded_tensor,
    _loaded_tensor_to,
)
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _CudaDestination:
    """CPU tensor presented as a CUDA destination, recording each copied source."""

    def __init__(self, tensor: torch.Tensor, log=None):
        self._tensor = tensor
        self.device = torch.device("cuda", 0)
        self.log = [] if log is None else log

    def copy_(self, source: torch.Tensor):
        self.log.append((source.data_ptr(), source.numel() * source.element_size()))
        self._tensor.copy_(source)
        return self

    def __getitem__(self, index):
        return _CudaDestination(self._tensor[index], self.log)


def _mmap_tensors(directory: str, tensors):
    path = str(Path(directory) / "part.safetensors")
    save_file(tensors, path)
    handle = safe_open(path, framework="pt")
    return handle, {key: handle.get_tensor(key) for key in tensors}


class TestShardedCopyChunked(unittest.TestCase):
    def test_integrated_gpu_copy_matches_mmap_source_across_chunks(self):
        dtypes = [torch.float32, torch.float16, torch.bfloat16, torch.int8, torch.uint8]
        with tempfile.TemporaryDirectory() as directory:
            saved = {}
            for i, dtype in enumerate(dtypes):
                if dtype.is_floating_point:
                    t = torch.randn(10, 16).to(dtype)
                else:
                    t = torch.randint(0, 100, (10, 16), dtype=dtype)
                saved[f"t{i}"] = t
            handle, loaded = _mmap_tensors(directory, saved)
            with override_platform(is_integrated_gpu=True):
                for key, source in loaded.items():
                    destination = _CudaDestination(torch.zeros_like(source))
                    # Chunks of at most 3 rows, so 10 rows cross boundaries.
                    row_bytes = source.shape[1] * source.element_size()
                    chunk_bytes = 3 * row_bytes
                    _copy_loaded_tensor(destination, source, chunk_bytes=chunk_bytes)
                    self.assertTrue(torch.equal(destination._tensor, saved[key]), key)
                    self.assertEqual(
                        [n for _, n in destination.log],
                        [3 * row_bytes] * 3 + [row_bytes],
                        key,
                    )
                    for ptr, _ in destination.log:
                        self.assertNotEqual(ptr, source.data_ptr(), key)
            del handle

    def test_integrated_gpu_copy_handles_edge_shapes(self):
        cases = {
            "scalar": torch.tensor(3.5),
            "single_row": torch.arange(16, dtype=torch.float32).reshape(1, 16),
            "small": torch.arange(8, dtype=torch.float32).reshape(2, 4),
            "wide_row": torch.arange(40, dtype=torch.float32).reshape(2, 20),
            "empty_row": torch.empty((4, 0), dtype=torch.float32),
            "three_d": torch.arange(60, dtype=torch.float32).reshape(5, 3, 4),
        }
        with tempfile.TemporaryDirectory() as directory:
            handle, loaded = _mmap_tensors(directory, cases)
            with override_platform(is_integrated_gpu=True):
                for key, source in loaded.items():
                    destination = _CudaDestination(torch.full_like(source, 0))
                    _copy_loaded_tensor(destination, source, chunk_bytes=64)
                    self.assertTrue(torch.equal(destination._tensor, cases[key]), key)
            del handle

    def test_integrated_gpu_copy_splits_rows_wider_than_chunk(self):
        cases = {
            "single_row": torch.arange(40, dtype=torch.float32).reshape(1, 40),
            "two_rows": torch.arange(80, dtype=torch.float32).reshape(2, 40),
            "three_d": torch.arange(240, dtype=torch.float32).reshape(2, 3, 40),
        }
        expected_sizes = {
            "single_row": [64, 64, 32],
            "two_rows": [64, 64, 32] * 2,
            "three_d": [64, 64, 32] * 6,
        }
        with tempfile.TemporaryDirectory() as directory:
            handle, loaded = _mmap_tensors(directory, cases)
            with override_platform(is_integrated_gpu=True):
                for key, source in loaded.items():
                    destination = _CudaDestination(torch.zeros_like(source))
                    _copy_loaded_tensor(destination, source, chunk_bytes=64)
                    self.assertTrue(torch.equal(destination._tensor, cases[key]), key)
                    sizes = [n for _, n in destination.log]
                    self.assertEqual(sizes, expected_sizes[key], key)
                    for n in sizes:
                        self.assertLessEqual(n, 64, key)
                    for ptr, _ in destination.log:
                        self.assertNotEqual(ptr, source.data_ptr(), key)
            del handle

    def test_discrete_gpu_keeps_direct_copy(self):
        source = torch.arange(160, dtype=torch.float32).reshape(10, 16)
        destination = _CudaDestination(torch.zeros_like(source))
        with override_platform(is_integrated_gpu=False):
            _copy_loaded_tensor(destination, source, chunk_bytes=192)
        self.assertTrue(torch.equal(destination._tensor, source))
        self.assertEqual(len(destination.log), 1)
        self.assertEqual(destination.log[0][0], source.data_ptr())

    def test_cpu_destination_keeps_direct_copy(self):
        source = torch.arange(160, dtype=torch.float32).reshape(10, 16)
        destination = torch.zeros_like(source)
        with override_platform(is_integrated_gpu=True):
            _copy_loaded_tensor(destination, source, chunk_bytes=192)
        self.assertTrue(torch.equal(destination, source))

    def test_padded_shard_restores_split_parts(self):
        source = torch.arange(24, dtype=torch.float32).reshape(6, 4)
        destination = torch.full((8, 4), -1.0)
        ShardedStateLoader._copy_padded_shard(
            destination=destination,
            source=source,
            original_shape=source.shape,
            split_dim=0,
            num_parts=2,
        )
        self.assertTrue(torch.equal(destination[0:3], source[0:3]))
        self.assertTrue(torch.equal(destination[3:4], torch.zeros((1, 4))))
        self.assertTrue(torch.equal(destination[4:7], source[3:6]))
        self.assertTrue(torch.equal(destination[7:8], torch.zeros((1, 4))))

    def test_loaded_tensor_to_cpu_matches_source(self):
        source = torch.arange(24, dtype=torch.bfloat16).reshape(6, 4)
        with override_platform(is_integrated_gpu=True):
            moved = _loaded_tensor_to(source, torch.device("cpu"))
        self.assertTrue(torch.equal(moved, source))
        self.assertEqual(moved.dtype, source.dtype)


if __name__ == "__main__":
    unittest.main()
