import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from sglang.srt.mem_cache.allocator.hisparse import (
    DeepSeekV4HiSparseTokenToKVPoolAllocator,
    HiSparseTokenToKVPoolAllocator,
)
from sglang.srt.runtime_context import get_context, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.mooncake_utils import attach_mooncake_transport, engine_writes
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestHiSparseDecodeRemap(CustomTestCase):
    def test_kpool_spec_scratch_is_page_aligned(self):
        """Align scratch pages and 64-bit metadata without dropping KPool tails."""
        from sglang.srt.managers.hisparse_coordinator import HiSparseSpecSwapManager

        coordinator = MagicMock(
            device="cpu", is_dsv4_hisparse=False, top_k=2051, device_buffer_size=4096
        )
        coordinator.mem_pool_device.layer_num = 1
        coordinator.req_to_token_pool.req_to_token = torch.empty(1, 1)
        allocator = object.__new__(HiSparseTokenToKVPoolAllocator)
        for steps, page_size, expected in ((3, 64, 2112), (4, 256, 4352)):
            with self.subTest(steps=steps, page_size=page_size):
                coordinator.page_size = allocator.page_size = page_size
                swap = HiSparseSpecSwapManager(coordinator, num_draft_tokens=steps)
                allocator.configure_spec_scratch(swap.scratch_capacity)
                self.assertEqual(swap.req_to_scratch.shape[-1], expected)
                self.assertEqual(swap.top_k_device_locs.shape[-1], 2051)
                self.assertEqual(swap.states[0].scratch_state.stride(0) % 2, 0)

    def test_page_size_one_reclaims_temporary_device_slot(self):
        """Decode remapping must reclaim its temporary slot without freeing the live slot."""
        from sglang.srt.managers.hisparse_coordinator import HiSparseCoordinator
        from sglang.srt.mem_cache.memory_pool import MiniMaxSparseKVPool

        pool = MiniMaxSparseKVPool(
            size=8,
            page_size=1,
            dtype=torch.float32,
            head_num=1,
            head_dim=8,
            idx_head_dim=16,
            dense_layer_ids=[0],
            sparse_layer_ids=[1],
            disable_value_sparse_layer_ids=[1],
            device="cpu",
            start_layer=0,
            end_layer=2,
            enable_hisparse=True,
        )
        allocator = HiSparseTokenToKVPoolAllocator(
            size=pool.size,
            page_size=1,
            dtype=pool.dtype,
            device="cpu",
            kvcache=pool,
            need_sort=False,
        )
        coordinator = HiSparseCoordinator.__new__(HiSparseCoordinator)
        coordinator.is_dsv4_hisparse = False
        coordinator.mem_pool_device = pool.main_pool
        coordinator.token_to_kv_pool_allocator = allocator
        coordinator.device_buffer_size = 2
        coordinator.req_to_device_buffer = allocator.hisparse_attn_allocator.alloc(
            3
        ).reshape(1, 3)
        coordinator.req_device_buffer_size = torch.tensor([3])
        coordinator.req_device_buffer_token_locs = torch.zeros(
            (1, 1, 3), dtype=torch.int32
        )
        coordinator._skip_first_backup = [True]
        out_loc = allocator.alloc(1)
        with patch("sglang.srt.managers.hisparse_coordinator._is_hip", False):
            for _ in range(2):
                coordinator._skip_first_backup[0] = True
                coordinator.map_last_loc_to_buffer(
                    seq_lens=torch.tensor([3]),
                    out_cache_loc=out_loc,
                    req_pool_indices=torch.tensor([0]),
                    seq_lens_cpu=torch.tensor([3]),
                    req_pool_indices_cpu=torch.tensor([0]),
                )
                self.assertEqual(
                    allocator.hisparse_attn_allocator.available_size(), pool.size - 3
                )
                torch.testing.assert_close(
                    allocator.full_to_hisparse_device_index_mapping[out_loc],
                    coordinator.req_to_device_buffer[:, 2],
                )


class TestDeepSeekV4HiSparseAllocator(CustomTestCase):
    def setUp(self):
        # The code under test reads its config from the bags.
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

    def _make_pool(self, *, full_size=1024, c4_size=256, swa_size=None):
        from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
            DeepSeekV4TokenToKVPool,
        )

        page_size = 256
        override = get_context().override_server_args(page_size=page_size)
        override.install()
        self.addCleanup(override.restore)
        return DeepSeekV4TokenToKVPool(
            max_num_reqs=4,
            swa_size=full_size if swa_size is None else swa_size,
            c4_size=c4_size,
            c128_size=2 * full_size // 128,  # sizes the C4 logical index space
            c4_state_pool_size=16,
            c128_state_pool_size=0,
            page_size=page_size,
            swa_page_size=page_size,
            dtype=torch.float8_e4m3fn,
            c4_state_dtype=torch.float32,
            c128_state_dtype=torch.float32,
            qk_nope_head_dim=448,
            qk_rope_head_dim=64,
            indexer_head_dim=128,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
            compression_ratios=[0, 4],
            full_size=full_size,
            enable_hisparse=True,
        )

    def _one_page_request(self):
        from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator

        pool = self._make_pool()
        page_size = pool.page_size
        logical = PagedTokenToKVPoolAllocator(
            pool.full_size, page_size, pool.dtype, pool.device, pool, need_sort=False
        )
        allocator = DeepSeekV4HiSparseTokenToKVPoolAllocator(logical)
        c4_free = allocator.hisparse_attn_allocator.available_size()

        # What alloc_extend leaves behind for a one-page request.
        locs = logical.alloc(page_size)
        compressed = allocator.hisparse_kvcache.translate_loc_from_full_to_compressed(
            locs
        )
        slots = allocator.hisparse_attn_allocator.alloc(len(compressed))
        allocator.full_to_hisparse_device_index_mapping[compressed] = slots

        return allocator, locs, compressed, c4_free

    def _assert_c4_slots_returned(self, allocator, compressed, c4_free):
        self.assertEqual(allocator.hisparse_attn_allocator.available_size(), c4_free)
        self.assertFalse(
            allocator.full_to_hisparse_device_index_mapping[compressed].any()
        )

    def test_free_returns_c4_slots(self):
        """Freeing a request's logical row must return the C4 HiSparse slots its
        compressed tokens were mapped to."""
        allocator, locs, compressed, c4_free = self._one_page_request()
        allocator.free(locs)
        self._assert_c4_slots_returned(allocator, compressed, c4_free)

    def test_free_full_returns_c4_slots(self):
        allocator, locs, compressed, c4_free = self._one_page_request()
        allocator.free_full(locs)
        self._assert_c4_slots_returned(allocator, compressed, c4_free)

    def test_free_full_segments_returns_c4_slots(self):
        allocator, locs, compressed, c4_free = self._one_page_request()
        allocator.free_full_segments([(locs, 0)])
        self._assert_c4_slots_returned(allocator, compressed, c4_free)

    def test_grouped_free_full_returns_c4_slots(self):
        allocator, locs, compressed, c4_free = self._one_page_request()
        allocator.free_group_begin()
        allocator.free_full(locs)
        allocator.free_group_end()
        self._assert_c4_slots_returned(allocator, compressed, c4_free)

    def test_decode_reuses_reserved_c4_buffer_at_page_boundary(self):
        from sglang.srt.managers.schedule_batch import ScheduleBatch
        from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        padded_buffer_size = 4096 + 64
        pool = self._make_pool(
            full_size=8 * padded_buffer_size,
            c4_size=padded_buffer_size,
            swa_size=512,
        )
        page_size = pool.page_size
        logical = SWATokenToKVPoolAllocator(
            pool.full_size,
            pool.swa_size,
            page_size,
            pool.dtype,
            pool.device,
            pool,
            need_sort=False,
        )
        allocator = DeepSeekV4HiSparseTokenToKVPoolAllocator(logical)
        prefix_lens = torch.tensor([0])
        seq_lens = torch.tensor([page_size])
        prefill = allocator.alloc_logical_only(
            prefix_lens, prefix_lens, seq_lens, seq_lens, torch.tensor([-1]), page_size
        )
        compressed = pool.c4_kv_pool.translate_loc_from_full_to_compressed(prefill)
        device_buffer = allocator.alloc_device_buffer(compressed, padded_buffer_size)
        self.assertEqual(device_buffer.numel(), padded_buffer_size)
        self.assertEqual(allocator.available_size(), 0)
        self.assertEqual(logical.swa_available_size(), page_size)

        req = SimpleNamespace(
            kv=SimpleNamespace(kv_allocated_len=page_size, kv_committed_len=page_size),
            beam_group=None,
        )
        batch = ScheduleBatch(
            reqs=[req],
            token_to_kv_pool_allocator=allocator,
            spec_algorithm=SpeculativeAlgorithm.NONE,
        )
        self.assertEqual(batch.new_tokens_required_next_decode(), page_size)
        self.assertTrue(batch.check_decode_mem())

        remaining_full_slots = logical.full_attn_allocator.alloc(
            logical.full_available_size()
        )
        self.assertEqual(logical.full_available_size(), 0)
        self.assertEqual(logical.swa_available_size(), page_size)
        self.assertFalse(batch.check_decode_mem())
        logical.full_attn_allocator.free(remaining_full_slots)

        next_seq_lens = seq_lens + 1
        decode = allocator.alloc_decode(next_seq_lens, next_seq_lens, prefill[-1:])
        self.assertEqual(decode.numel(), 1)
        self.assertEqual(allocator.hisparse_attn_allocator.available_size(), 0)
        self.assertEqual(logical.swa_available_size(), 0)
        self.assertGreaterEqual(logical.full_available_size(), page_size)
        self.assertFalse(
            allocator.check_decode_capacity(num_tokens=page_size, tree_cache=None)
        )

        req.kv.kv_allocated_len += 1
        req.kv.kv_committed_len += 1
        self.assertEqual(batch.new_tokens_required_next_decode(), 0)
        self.assertTrue(batch.check_decode_mem())

    def test_mooncake_uses_separate_host_and_device_page_indices(self):
        from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager

        manager = object.__new__(MooncakeKVManager)
        manager.is_mla_backend = True
        manager.is_hybrid_mla_backend = False
        manager.enable_custom_mem_pool = False
        manager.max_transfer_batch_indices = 0
        writes = MagicMock(return_value=0)
        attach_mooncake_transport(
            manager,
            engine_writes(writes),
            kv=[1000, 2000, 3000],
            peer_kv=[10000, 20000, 30000],
        )

        with ThreadPoolExecutor(max_workers=1) as executor:
            ret = manager._send_kvcache_generic(
                peer=manager._peers["session"],
                item_lens=[100, 100, 100],
                prefill_data_indices=np.array([1, 2], dtype=np.int32),
                dst_data_indices=np.array([7, 8], dtype=np.int32),
                executor=executor,
                dst_device_data_indices=np.array([21, 22], dtype=np.int32),
                dst_device_entries={1, 2},
                src_keys=manager._local_keys.kv,
                dst_keys=manager._peers["session"].keys.kv,
            )

        self.assertEqual(ret, 0)
        writes.assert_called_once_with(
            "session",
            [
                (1100, 10700, 200),
                (2100, 22100, 200),
                (3100, 32100, 200),
            ],
        )

    def test_mooncake_transfer_metadata_carries_device_page_indices(self):
        from sglang.srt.disaggregation.mooncake.wire.legacy import parse_transfer

        host_pages = np.array([7, 8], dtype=np.int32)
        device_pages = np.array([21, 22], dtype=np.int32)
        info = parse_transfer(
            [
                b"9",
                b"127.0.0.1",
                b"12345",
                b"session",
                host_pages.tobytes(),
                b"0",
                b"",
                b"1",
                b"0",
                device_pages.tobytes(),
            ]
        )

        np.testing.assert_array_equal(info.dst_kv_indices, host_pages)
        np.testing.assert_array_equal(info.dst_device_kv_indices, device_pages)


class TestHiSparseRetraction(CustomTestCase):
    def test_retraction_rebootstraps_instead_of_host_backup(self):
        from sglang.srt.mem_cache.common import retraction_needs_rebootstrap

        allocator = object.__new__(HiSparseTokenToKVPoolAllocator)
        self.assertTrue(retraction_needs_rebootstrap(allocator))


if __name__ == "__main__":
    unittest.main()
