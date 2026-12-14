import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool
from sglang.srt.mem_cache.mla_host_dedup import (
    MLAHostDedupBroadcaster,
)
from sglang.srt.mem_cache.pool_host.mla import MLAHostAllocation, MLATokenToKVPoolHost
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class _FakeStream:
    pass


class TestMLAHostDedupPrimitives(unittest.TestCase):
    def test_dummy_and_physical_hosts_share_capacity_geometry(self):
        """Dedup peers must allocate identical IDs despite different host payloads."""
        for dcp_size in (1, 2):
            for host_size in (0, 0.000002):
                with self.subTest(dcp_size=dcp_size, host_size=host_size):
                    pool = MLATokenToKVPool(
                        size=8,
                        page_size=2,
                        layer_num=2,
                        dtype=torch.float16,
                        kv_lora_rank=4,
                        qk_rope_head_dim=2,
                        start_layer=7,
                        end_layer=9,
                        device="cpu",
                        enable_memory_saver=False,
                    )
                    pool.host_capacity_tokens = 16
                    kwargs = dict(
                        host_to_device_ratio=2,
                        host_size=host_size,
                        page_size=4,
                        layout="page_first",
                        pin_memory=False,
                        dcp_size=dcp_size,
                    )
                    host = MLATokenToKVPoolHost(
                        pool.get_device_pool_infos()[0].buffer_info,
                        device_capacity_tokens=(
                            pool.size
                            if pool.host_capacity_tokens is None
                            else pool.host_capacity_tokens
                        ),
                        start_layer=pool.start_layer,
                        end_layer=pool.end_layer,
                        target_layer_num=(
                            (pool.layer_num + pool.layer_shard_size - 1)
                            // pool.layer_shard_size
                            if pool.layer_shard_enabled
                            else pool.layer_num
                        ),
                        layer_shard_enabled=pool.layer_shard_enabled,
                        **kwargs,
                    )
                    dummy = MLATokenToKVPoolHost(
                        MLAHostAllocation(
                            dtype=pool.store_dtype,
                            kv_lora_rank=pool.kv_lora_rank,
                            qk_rope_head_dim=pool.qk_rope_head_dim,
                            kv_cache_dim=(pool.kv_lora_rank + pool.qk_rope_head_dim),
                            size_per_token=(pool.kv_lora_rank + pool.qk_rope_head_dim)
                            * pool.store_dtype.itemsize
                            * (pool.layer_num),
                        ),
                        device_capacity_tokens=pool.host_capacity_tokens,
                        start_layer=pool.start_layer,
                        end_layer=pool.end_layer,
                        target_layer_num=pool.layer_num,
                        **kwargs,
                    )
                    self.addCleanup(host.destroy)
                    self.addCleanup(dummy.destroy)
                    self.assertEqual(
                        (host.size, host.page_num, host.page_size, host.size_per_token),
                        (
                            dummy.size,
                            dummy.page_num,
                            dummy.page_size,
                            dummy.size_per_token,
                        ),
                    )
                    self.assertIsNone(dummy.kv_buffer)
                    count = host.logical_size // 4 * 4
                    self.assertEqual(
                        host.alloc(count).tolist(), dummy.alloc(count).tolist()
                    )

    def test_layer_broadcast_reuses_full_staging_capacity(self):
        broadcaster = MLAHostDedupBroadcaster.__new__(MLAHostDedupBroadcaster)
        broadcaster.is_src = True
        broadcaster.src_global_rank = 0
        broadcaster.group = object()

        layer_buffers = [
            torch.arange(24, dtype=torch.float32).reshape(6, 1, 4),
            torch.arange(24, 48, dtype=torch.float32).reshape(6, 1, 4),
        ]
        target = torch.tensor([0, 2, 5], dtype=torch.int64)
        staging = torch.empty(2 * 3 * 4, dtype=torch.float32)

        with mock.patch.object(torch.distributed, "broadcast") as broadcast:
            broadcaster._bcast_layer(layer_buffers, staging, target, 4, layer_id=1)

        broadcast.assert_called_once()
        expected = layer_buffers[1].index_select(0, target)
        torch.testing.assert_close(
            staging[: expected.numel()].view_as(expected), expected
        )

        broadcaster.is_src = False
        received = [torch.zeros_like(layer) for layer in layer_buffers]
        with mock.patch.object(torch.distributed, "broadcast"):
            broadcaster._bcast_layer(received, staging, target, 4, layer_id=1)
        torch.testing.assert_close(received[1].index_select(0, target), expected)

    def test_indexer_pages_preserve_logical_order(self):
        broadcaster = MLAHostDedupBroadcaster.__new__(MLAHostDedupBroadcaster)
        broadcaster.device = torch.device("cpu")
        broadcaster.device_pool = SimpleNamespace(page_size=4)
        broadcaster.idx_bufs = [object()]

        device_indices = torch.tensor([8, 9, 10, 11, 0, 1, 2, 3])
        prepared_indices, page_indices = broadcaster.prepare_broadcast(
            device_indices, _FakeStream()
        )

        self.assertIs(prepared_indices, device_indices)
        torch.testing.assert_close(page_indices, torch.tensor([2, 0]))

    def test_layer_broadcast_skips_zero_row_elided_buffers(self):
        broadcaster = MLAHostDedupBroadcaster.__new__(MLAHostDedupBroadcaster)
        broadcaster.src_global_rank = 0
        broadcaster.group = object()

        kv_buffers = [
            torch.arange(24, dtype=torch.float32).reshape(6, 1, 4),
            torch.zeros((0, 1, 4), dtype=torch.float32),
        ]
        idx_buffers = [
            torch.zeros((0, 16), dtype=torch.uint8),
            torch.arange(32, dtype=torch.uint8).reshape(2, 16),
        ]
        target = torch.tensor([0, 2, 5], dtype=torch.int64)
        page_target = torch.tensor([0, 1], dtype=torch.int64)
        kv_staging = torch.empty(2 * 3 * 4, dtype=torch.float32)
        idx_staging = torch.empty(2 * 2 * 16, dtype=torch.uint8)

        for is_src in (True, False):
            broadcaster.is_src = is_src
            with mock.patch.object(torch.distributed, "broadcast") as broadcast:
                broadcaster._bcast_layer(kv_buffers, kv_staging, target, 4, layer_id=1)
                broadcaster._bcast_layer(
                    idx_buffers, idx_staging, page_target, 16, layer_id=0
                )
            broadcast.assert_not_called()


if __name__ == "__main__":
    unittest.main()
