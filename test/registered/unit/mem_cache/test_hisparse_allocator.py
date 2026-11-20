import unittest
from concurrent.futures import ThreadPoolExecutor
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
    def test_spec_scratch_is_charged_only_before_request_slot_allocation(self):
        allocator = object.__new__(HiSparseTokenToKVPoolAllocator)
        allocator.page_size = 64

        allocator.configure_spec_scratch(1024)

        self.assertEqual(allocator.request_slot_reserve(has_req_pool_slot=False), 1024)
        self.assertEqual(allocator.request_slot_reserve(has_req_pool_slot=True), 0)

    def test_buffered_prompt_host_rows_are_charged_under_exclusive_placement(self):
        """A prompt that stays buffered holds host slots besides its device slots."""
        allocator = object.__new__(HiSparseTokenToKVPoolAllocator)
        allocator.page_size = 64
        allocator.configure_spec_scratch(0)

        def reserve(prefill_tokens, has_req_pool_slot=False):
            return allocator.request_slot_reserve(
                has_req_pool_slot=has_req_pool_slot, prefill_tokens=prefill_tokens
            )

        self.assertEqual(reserve(1000), 0)
        allocator._buffered_prompt_tokens = 12288
        self.assertEqual(reserve(1000), 1024)
        self.assertEqual(reserve(20000), 0)
        # It took its host rows with its request slot.
        self.assertEqual(reserve(1000, has_req_pool_slot=True), 0)

    def test_paged_pool_budget_marks_a_refusal_no_wait_can_lift(self):
        """With paged residency a request refused while no request holds logical
        slots is unschedulable; without it the allocator keeps the plain budget."""
        from sglang.srt.mem_cache.prefill_budget import (
            HiSparsePagedPrefillBudget,
            PrefillBudget,
        )

        logical_free = [6400]
        allocator = object.__new__(HiSparseTokenToKVPoolAllocator)
        allocator.page_size = 64
        allocator._size_full = 6400
        allocator._hs_el = None
        allocator.logical_attn_allocator = SimpleNamespace(
            available_size=lambda: logical_free[0], num_pages=100
        )
        allocator.hisparse_attn_allocator = SimpleNamespace(available_size=lambda: 1280)
        tree_cache = SimpleNamespace(
            supports_mamba=lambda: False, evictable_size=lambda: 0
        )
        self.assertIs(type(allocator.create_prefill_budget(tree_cache)), PrefillBudget)

        allocator._reclaimer = SimpleNamespace(
            hs_exclusive=False, reclaimable_slots=lambda: 0
        )
        budget = allocator.create_prefill_budget(tree_cache)
        self.assertIsInstance(budget, HiSparsePagedPrefillBudget)

        def fits(paged_input):
            return budget.can_allocate_prefill(
                paged_input=paged_input,
                extend_input_len=paged_input,
                max_new_tokens=0,
                chunk_limit=None,
            )

        self.assertTrue(fits(1280))
        self.assertFalse(budget.unschedulable)
        # Larger than the device pool, and nothing will give memory back.
        self.assertFalse(fits(1344))
        self.assertTrue(budget.unschedulable)
        # A request holds slots: the refused one waits for it.
        logical_free[0] = 6336
        self.assertFalse(fits(1344))
        self.assertFalse(budget.unschedulable)
        # A request admitted earlier in the same pass will hold memory.
        logical_free[0] = 6400
        budget.total_offset = 64
        self.assertFalse(fits(1344))
        self.assertFalse(budget.unschedulable)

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

    def _one_page_request(self):
        from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
        from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
            DeepSeekV4TokenToKVPool,
        )

        page_size, full_size = 256, 4 * 256
        override = get_context().override_server_args(page_size=page_size)
        override.install()
        self.addCleanup(override.restore)
        pool = DeepSeekV4TokenToKVPool(
            max_num_reqs=4,
            swa_size=full_size,
            c4_size=full_size // 4,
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
        logical = PagedTokenToKVPoolAllocator(
            full_size, page_size, pool.dtype, "cpu", pool, need_sort=False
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
                mooncake_session_id="session",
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
