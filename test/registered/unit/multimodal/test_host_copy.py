"""Unit tests for staged device-to-host copies of multimodal features."""

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")

import unittest
from unittest.mock import patch

import torch

from sglang.srt.multimodal.transport import host_copy
from sglang.srt.multimodal.transport.host_copy import copy_to_host
from sglang.test.test_utils import CustomTestCase


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestCopyToHost(CustomTestCase):
    def test_matches_cpu_across_staging_chunks(self):
        """Every byte must land once, at its offset, for any chunk alignment."""
        cases = {
            "one byte past a chunk": torch.arange(1025, dtype=torch.uint8),
            "partial last chunk": torch.randn(5, 256).to(torch.bfloat16),
            "non-contiguous": torch.randn(64, 16).t(),
        }
        with patch.object(host_copy, "_STAGING_BYTES", 1024):
            host_copy._staging.buffer = None
            for name, value in cases.items():
                with self.subTest(name):
                    gpu = value.cuda()
                    out = copy_to_host(gpu)
                    self.assertEqual(out.device.type, "cpu")
                    self.assertEqual((out.shape, out.dtype), (value.shape, value.dtype))
                    self.assertTrue(
                        torch.equal(
                            out.contiguous().view(torch.uint8),
                            gpu.cpu().contiguous().view(torch.uint8),
                        )
                    )
        host_copy._staging.buffer = None


if __name__ == "__main__":
    unittest.main()
