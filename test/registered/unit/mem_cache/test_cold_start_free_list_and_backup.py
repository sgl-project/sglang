"""Unit tests for L1/L2/L3 cold-start free-list compaction and L3 backup coalescing."""

import threading
import unittest
from queue import Queue
from unittest import mock

import torch

from sglang.srt.managers.cache_controller import (
    HiCacheController,
    StorageOperation,
)
from sglang.srt.mem_cache.allocator.page_interleave import (
    _MAX_STAGED_CHUNKS,
    PageInterleavePoolAllocator,
)
from sglang.srt.mem_cache.hicache_storage import STORAGE_BATCH_SIZE
from sglang.srt.mem_cache.memory_pool_host import LogicalHostPool
from sglang.srt.mem_cache.pool_host.base import (
    _MAX_RELEASE_CHUNKS,
    HostKVCache,
)


def _make_interleave_allocator(
    pages_per_rank: int = 128, page_size: int = 16, shard_size: int = 4, need_sort: bool = False
) -> PageInterleavePoolAllocator:
    return PageInterleavePoolAllocator(
        size=pages_per_rank * page_size,
        physical_page_size=page_size,
        shard_size=shard_size,
        dtype=torch.bfloat16,
        device="cpu",
        kvcache=None,
        need_sort=need_sort,
    )


def _alloc_one(
    alloc: PageInterleavePoolAllocator,
    prefix_len: int,
    seq_len: int,
    rotation_base: int,
    last_loc: int = -1,
) -> torch.Tensor:
    return alloc.alloc_extend(
        prefix_lens=torch.tensor([prefix_len], dtype=torch.int64),
        prefix_lens_cpu=torch.tensor([prefix_len], dtype=torch.int64),
        seq_lens=torch.tensor([seq_len], dtype=torch.int64),
        seq_lens_cpu=torch.tensor([seq_len], dtype=torch.int64),
        last_loc=torch.tensor([last_loc], dtype=torch.int64),
        extend_num_tokens=seq_len - prefix_len,
        rotation_bases=[rotation_base],
    )


class _DummyHostKVCache(HostKVCache):
    """Minimal concrete HostKVCache subclass for testing free-list release."""

    def __init__(self, size: int, page_size: int = 16):
        self.size = size
        self.page_size = page_size
        self.dcp_size = 1
        self.lock = threading.RLock()
        self.clear()

    def get_size_per_token(self):
        return 1

    def get_data_page(self, index, flat=True):
        return torch.empty(0)

    def set_from_flat_data_page(self, index, data_page):
        pass

    def get_page_buffer_meta(self, indices):
        return None

    def get_page_buffer_element_size(self, split_factor: int = 1):
        return 0

    def get_ksize_per_token(self):
        return 0

    def backup_from_device_all_layer(
        self, device_pool, host_indices, device_indices, io_backend
    ):
        pass

    def load_to_device_per_layer(
        self, device_pool, host_indices, device_indices, layer_id, io_backend
    ):
        pass


class TestPageInterleaveColdStartStaging(unittest.TestCase):
    def test_unsorted_lifo_reuse_and_bounded_compaction(self):
        ps = 16
        shard = 4
        pages_per_rank = 640
        alloc = _make_interleave_allocator(
            pages_per_rank=pages_per_rank, page_size=ps, shard_size=shard, need_sort=False
        )
        total = alloc.available_size()

        # Allocate 600 single-page chunks on class 0, then free them one-by-one
        # before class_free_pages runs short (cold-start churn pattern).
        chunks = [_alloc_one(alloc, 0, ps, rotation_base=0) for _ in range(600)]
        expected_lifo_pages = []
        for c in chunks:
            alloc.free(c)
            expected_lifo_pages.append(int(c[0].item()) // ps)
            self.assertLess(len(alloc.class_staged_pages[0]), _MAX_STAGED_CHUNKS)

        self.assertEqual(alloc.available_size(), total)
        self.assertEqual(alloc.class_num_staged_pages[0], 600)
        alloc.debug_check_classes()

        # Popping under need_sort=False must reuse freed pages in exact LIFO
        # order before touching fresh class_free_pages.
        expected_lifo_pages.reverse()
        reused = [_alloc_one(alloc, 0, ps, rotation_base=0) for _ in range(600)]
        got_pages = [int(r[0].item()) // ps for r in reused]
        self.assertEqual(got_pages, expected_lifo_pages)
        self.assertEqual(alloc.class_num_staged_pages[0], 0)
        self.assertEqual(alloc.class_staged_pages[0], [])

        for r in reused:
            alloc.free(r)
        alloc.merge_and_sort_free()
        self.assertEqual(alloc.available_size(), total)
        self.assertEqual(alloc.class_staged_pages[0], [])
        alloc.debug_check_classes()

    def test_need_sort_bounded_compaction_and_sorted_merge(self):
        ps = 16
        shard = 4
        pages_per_rank = 640
        alloc = _make_interleave_allocator(
            pages_per_rank=pages_per_rank, page_size=ps, shard_size=shard, need_sort=True
        )
        total = alloc.available_size()

        chunks = [_alloc_one(alloc, 0, ps, rotation_base=1) for _ in range(600)]
        for c in reversed(chunks):
            alloc.free(c)
            self.assertLess(len(alloc.class_staged_pages[1]), _MAX_STAGED_CHUNKS)

        self.assertEqual(alloc.available_size(), total)
        self.assertEqual(alloc.class_num_staged_pages[1], 600)

        # Force merge_and_sort_free and verify class 1 is strictly sorted again.
        alloc.merge_and_sort_free()
        self.assertEqual(alloc.class_staged_pages[1], [])
        self.assertEqual(alloc.class_num_staged_pages[1], 0)
        expected = torch.arange(1, pages_per_rank + 1, dtype=torch.int64) * shard + 1
        self.assertTrue(torch.equal(alloc.class_free_pages[1], expected))
        alloc.debug_check_classes()


class TestHostPoolReleaseCompaction(unittest.TestCase):
    def _assert_bounded_release_compaction(self, pool, page_size: int):
        num_pages = 600
        allocated = [pool.alloc(page_size) for _ in range(num_pages)]
        for slots in allocated:
            self.assertIsNotNone(slots)

        for slots in allocated:
            pool.free(slots)
            self.assertLess(len(pool.release_slots), _MAX_RELEASE_CHUNKS)

        self.assertEqual(pool.num_release_slots, num_pages * page_size)
        self.assertEqual(pool.available_size(), pool.size)

        # Drain remaining primary free_slots + trigger wraparound merge.
        all_slots = pool.alloc(pool.size)
        self.assertIsNotNone(all_slots)
        self.assertEqual(all_slots.numel(), pool.size)
        self.assertEqual(len(torch.unique(all_slots)), pool.size)
        self.assertEqual(pool.release_slots, [])
        self.assertEqual(pool.num_release_slots, 0)
        self.assertEqual(pool.available_size(), 0)

    def test_logical_host_pool_bounded_release_compaction(self):
        pool = LogicalHostPool(size=640 * 16, page_size=16)
        self._assert_bounded_release_compaction(pool, page_size=16)

    def test_host_kvcache_bounded_release_compaction(self):
        pool = _DummyHostKVCache(size=640 * 16, page_size=16)
        self._assert_bounded_release_compaction(pool, page_size=16)


class TestL3BackupCoalescing(unittest.TestCase):
    def _make_controller(self, page_set_func, page_size: int = 4):
        cc = object.__new__(HiCacheController)
        cc.page_size = page_size
        cc.storage_stop_event = threading.Event()
        cc.backup_queue = Queue()
        cc.ack_backup_queue = Queue()
        cc.page_set_func = page_set_func
        cc.storage_backend = object()
        cc.storage_backend_type = "mooncake"
        return cc

    def _run_until_acked(self, cc, expected_acks: int):
        t = threading.Thread(target=cc.backup_thread_func, daemon=True)
        t.start()
        acks = []
        for _ in range(expected_acks):
            acks.append(cc.ack_backup_queue.get(timeout=5))
        cc.storage_stop_event.set()
        cc.backup_queue.put(None)
        t.join(timeout=5)
        self.assertFalse(t.is_alive())
        return acks

    def test_coalesces_small_queued_ops_and_preserves_fifo(self):
        calls = []

        def fake_set(hashes, host_indices, extra_info):
            calls.append((list(hashes), host_indices.tolist(), extra_info.prefix_keys))
            return True

        cc = self._make_controller(fake_set, page_size=2)
        op1 = StorageOperation(
            torch.tensor([0, 1, 2, 3]), [1, 2, 3, 4], hash_value=["h1", "h2"]
        )
        op2 = StorageOperation(
            torch.tensor([4, 5]), [5, 6], hash_value=["h3"]
        )
        op3 = StorageOperation(
            torch.tensor([6, 7]),
            [7, 8],
            hash_value=["h4"],
            prefix_keys=["p0"],
        )
        op4 = StorageOperation(
            torch.tensor([8, 9]), [9, 10], hash_value=["h5"]
        )
        for op in (op1, op2, op3, op4):
            cc.backup_queue.put(op)

        acks = self._run_until_acked(cc, 4)
        self.assertEqual([op.id for op in acks], [op1.id, op2.id, op3.id, op4.id])
        # op1 + op2 coalesced into 1 RPC; op3 (with prefix_keys) and op4 run separately.
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[0], (["h1", "h2", "h3"], [0, 1, 2, 3, 4, 5], None))
        self.assertEqual(calls[1], (["h4"], [6, 7], ["p0"]))
        self.assertEqual(calls[2], (["h5"], [8, 9], None))
        self.assertEqual(op1.completed_tokens, 4)
        self.assertEqual(op2.completed_tokens, 2)
        self.assertEqual(op3.completed_tokens, 2)
        self.assertEqual(op4.completed_tokens, 2)

    def test_coalesced_failure_falls_back_per_op(self):
        calls = []

        def flaky_set(hashes, host_indices, extra_info):
            calls.append(list(hashes))
            return "bad" not in hashes

        cc = self._make_controller(flaky_set, page_size=2)
        op_ok1 = StorageOperation(torch.tensor([0, 1]), [1, 2], hash_value=["ok1"])
        op_bad = StorageOperation(torch.tensor([2, 3]), [3, 4], hash_value=["bad"])
        op_ok2 = StorageOperation(torch.tensor([4, 5]), [5, 6], hash_value=["ok2"])
        for op in (op_ok1, op_bad, op_ok2):
            cc.backup_queue.put(op)

        acks = self._run_until_acked(cc, 3)
        self.assertEqual([op.id for op in acks], [op_ok1.id, op_bad.id, op_ok2.id])
        # First call is coalesced (fails), followed by 3 individual retries.
        self.assertEqual(calls, [["ok1", "bad", "ok2"], ["ok1"], ["bad"], ["ok2"]])
        self.assertEqual(op_ok1.completed_tokens, 2)
        self.assertEqual(op_bad.completed_tokens, 0)
        self.assertEqual(op_ok2.completed_tokens, 2)

    def test_coalesced_merge_allocation_failure_falls_back_per_op(self):
        calls = []

        def fake_set(hashes, host_indices, extra_info):
            calls.append((list(hashes), host_indices.tolist()))
            return True

        cc = self._make_controller(fake_set, page_size=2)
        op1 = StorageOperation(torch.tensor([0, 1]), [1, 2], hash_value=["k1"])
        op2 = StorageOperation(torch.tensor([2, 3]), [3, 4], hash_value=["k2"])
        for op in (op1, op2):
            cc.backup_queue.put(op)

        with mock.patch("torch.cat", side_effect=RuntimeError("cat allocation failed")):
            acks = self._run_until_acked(cc, 2)

        self.assertEqual([op.id for op in acks], [op1.id, op2.id])
        self.assertEqual(calls, [(["k1"], [0, 1]), (["k2"], [2, 3])])
        self.assertEqual(op1.completed_tokens, 2)
        self.assertEqual(op2.completed_tokens, 2)

    def test_coalescing_respects_storage_batch_size(self):
        calls = []

        def fake_set(hashes, host_indices, extra_info):
            calls.append(len(hashes))
            return True

        cc = self._make_controller(fake_set, page_size=1)
        half = STORAGE_BATCH_SIZE // 2
        ops = [
            StorageOperation(
                torch.arange(half, dtype=torch.int64),
                list(range(half)),
                hash_value=[f"k{i}_{j}" for j in range(half)],
            )
            for i in range(3)
        ]
        for op in ops:
            cc.backup_queue.put(op)

        acks = self._run_until_acked(cc, 3)
        self.assertEqual([op.id for op in acks], [op.id for op in ops])
        self.assertEqual(calls, [2 * half, half])


if __name__ == "__main__":
    unittest.main()
