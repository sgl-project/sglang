"""_in_checkpoint_mapping handles checkpoint paths with spaces. CPU only."""

import mmap
import os
import tempfile
import unittest

import torch

from sglang.srt.layers.engram import _in_checkpoint_mapping
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _mapped_tensor(path: str, data: bytes) -> tuple[torch.Tensor, mmap.mmap, int]:
    with open(path, "wb") as f:
        f.write(data)
    fd = os.open(path, os.O_RDONLY)
    mm = mmap.mmap(fd, len(data), access=mmap.ACCESS_READ)
    return torch.frombuffer(mm, dtype=torch.uint8), mm, fd


class TestEngramCheckpointMapping(CustomTestCase):
    def _assert_mapping(self, path: str, data: bytes, expected: bool) -> None:
        tensor, mm, fd = _mapped_tensor(path, data)
        try:
            self.assertEqual(_in_checkpoint_mapping(tensor), expected)
        finally:
            del tensor
            mm.close()
            os.close(fd)

    def test_identifies_safetensors_under_path_with_spaces(self):
        header = (16).to_bytes(8, "little") + b'{"t":{}}' + b" " * 16
        with tempfile.TemporaryDirectory() as tmpdir:
            spaced = os.path.join(tmpdir, "model cache")
            os.makedirs(spaced)
            self._assert_mapping(
                os.path.join(spaced, "shard 0.safetensors"), header, True
            )
            self._assert_mapping(os.path.join(spaced, "blob 0"), header, True)
            self._assert_mapping(
                os.path.join(spaced, "plain 0.bin"), b"\x00" * 32, False
            )

    def test_rejects_anonymous_cpu_tensor(self):
        self.assertFalse(_in_checkpoint_mapping(torch.zeros(64, dtype=torch.uint8)))


if __name__ == "__main__":
    unittest.main()
