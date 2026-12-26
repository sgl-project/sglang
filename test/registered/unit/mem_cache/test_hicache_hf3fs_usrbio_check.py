"""Hf3fsUsrBioClient.check must reject a batch when any entry is invalid."""

import sys
import types
import unittest
from unittest.mock import MagicMock

import torch

# Importing the client module compiles the hf3fs_utils C++ extension at
# module load; check() does not use it, so stub the loader out.
_cpp_loader = types.ModuleType("sglang.srt.utils.cpp_extension_loader")
_cpp_loader.load_extension_with_recovery = lambda **kwargs: MagicMock()
sys.modules["sglang.srt.utils.cpp_extension_loader"] = _cpp_loader

from sglang.srt.mem_cache.storage.hf3fs.hf3fs_usrbio_client import (  # noqa: E402
    Hf3fsUsrBioClient,
)
from sglang.test.ci.ci_register import register_cpu_ci  # noqa: E402
from sglang.test.test_utils import CustomTestCase  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _client():
    client = Hf3fsUsrBioClient.__new__(Hf3fsUsrBioClient)
    client.entries = 2
    client.size = 500
    client.bytes_per_page = 100
    client.close = MagicMock()
    return client


def _tensors(*sizes):
    return [torch.empty(size, dtype=torch.uint8) for size in sizes]


class TestHf3fsUsrBioCheck(CustomTestCase):
    def test_mixed_valid_and_out_of_bounds_offset_rejected(self):
        with self.assertRaises(ValueError):
            _client().check([0, 1000], _tensors(10, 10))

    def test_negative_offset_rejected(self):
        with self.assertRaises(ValueError):
            _client().check([0, -1], _tensors(10, 10))

    def test_mixed_oversized_tensor_rejected(self):
        with self.assertRaises(ValueError):
            _client().check([0, 0], _tensors(250, 10))

    def test_valid_batch_accepted(self):
        _client().check([0, 100], _tensors(10, 100))

    def test_empty_batch_accepted(self):
        _client().check([], [])


if __name__ == "__main__":
    unittest.main()
