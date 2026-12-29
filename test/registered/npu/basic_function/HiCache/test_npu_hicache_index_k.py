"""Ascend HiCache regression for replaceable MiniMax index-K host buffers."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.mem_cache.pool_host import npu_host_memory as hm
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=5, suite="extra-b-test-1-npu-a3")


class TestIndexKHostPool(CustomTestCase):
    @patch.object(hm, "_backend", hm.AclHostMemoryBackend())
    def test_rebuilt_index_k_page_receives_device_writes(self):
        """Device copies must reach the current page after K-only host rebuild."""
        from sglang.srt.hardware_backend.npu.memory_pool_npu import (
            NPUMHATokenToKOnlyPool,
        )
        from sglang.srt.mem_cache.pool_host.mha import MHATokenToKOnlyPoolHost

        index = NPUMHATokenToKOnlyPool(
            size=64,
            page_size=16,
            dtype=torch.bfloat16,
            head_num=1,
            head_dim=128,
            layer_num=2,
            device="npu",
            enable_memory_saver=False,
        )
        host = MHATokenToKOnlyPoolHost(
            buffer_info=index.get_device_pool_infos()[0].buffer_info,
            anchor_host=SimpleNamespace(
                page_size=16, size=144, device_capacity_tokens=64
            ),
            layout="layer_first",
        )
        self.addCleanup(host.destroy)
        rows = host.device_k_buffers[0][:16]
        for value in (3, 7):
            host._allocate_host_buffer()
            self.assertEqual(host.k_buffer.dtype, rows.dtype)
            self.assertTrue(host.k_buffer.is_pinned())
            rows.fill_(value)
            host.k_buffer.fill_(-1)
            host.k_buffer[0, :16].copy_(rows)
            self.assertTrue(torch.all(host.k_buffer[0, :16] == value))
            self.assertTrue(torch.all(host.k_buffer[1] == -1))


if __name__ == "__main__":
    unittest.main()
