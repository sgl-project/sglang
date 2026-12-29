"""Unit tests for EmbeddingCacheController paged host pool behavior."""

import asyncio
import threading
import unittest
from queue import Queue
from unittest import mock
from unittest.mock import MagicMock

import torch

from sglang.srt.mem_cache import embedding_cache_controller
from sglang.srt.mem_cache.embedding_cache_controller import (
    _RETAINED_HOST_POOL_BUFFERS,
    EmbeddingCacheController,
    EmbeddingCacheEntry,
    EmbeddingPool,
    EntryState,
    EvictableLRU,
    PageRun,
    RangePageAllocator,
    _build_host_device_transfer_plan,
    _build_storage_transfer_buffers,
)
from sglang.srt.multimodal.modality import Modality
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _make_pool(num_pages=16, dim=4, page_size=2, modality="vision"):
    total_tokens = num_pages * page_size
    tensor = torch.empty((total_tokens, dim), dtype=torch.float32)
    return EmbeddingPool(
        modality=modality,
        dim=dim,
        dtype=torch.float32,
        page_size=page_size,
        tensor=tensor,
        num_pages=num_pages,
        allocator=RangePageAllocator(num_pages),
        page_bytes=page_size * dim * torch.float32.itemsize,
        pool_size_bytes=total_tokens * dim * torch.float32.itemsize,
        pin_memory=False,
    )


def _make_controller(num_pages=16, dim=4, page_size=2, enable_eviction=True):
    ctrl = EmbeddingCacheController.__new__(EmbeddingCacheController)
    ctrl.tp_world_size = 1
    ctrl.tp_group = None
    ctrl.tp_rank = 0
    ctrl.all_rank_get = False
    ctrl.hidden_dims = {
        Modality.IMAGE: dim,
        Modality.VIDEO: dim,
        Modality.AUDIO: dim,
    }
    ctrl.dtype = torch.float32
    ctrl.element_size = torch.float32.itemsize
    ctrl.enable_eviction = enable_eviction
    ctrl.max_eviction_batch = 10
    ctrl.embedding_store = MagicMock()
    ctrl.total_pool_size_bytes = num_pages * page_size * dim * torch.float32.itemsize
    ctrl.vision_pool = _make_pool(num_pages, dim, page_size)
    ctrl.audio_pool = _make_pool(num_pages, dim, page_size, modality="audio")
    ctrl.vision_pool.registered = True
    ctrl.audio_pool.registered = True
    ctrl.pools = {"vision": ctrl.vision_pool, "audio": ctrl.audio_pool}
    ctrl.entries = {}
    ctrl.vision_pool.evictable = EvictableLRU()
    ctrl.audio_pool.evictable = EvictableLRU()
    ctrl.stats = {
        "total_allocated": 0,
        "total_evicted": 0,
        "eviction_count": 0,
        "allocation_failures": 0,
    }
    ctrl.ongoing_prefetch = {}
    ctrl.pinned_pages = 0
    ctrl._waiting_refs = {}
    ctrl._reserved_key_pages = {}
    ctrl._memory_released = False
    ctrl._destroyed = False
    ctrl._io_join_timeout_s = 0.05
    ctrl._active_storage_io = 0
    ctrl._pending_copy_events = set()
    ctrl.prefetch_queue = Queue()
    ctrl.insert_queue = Queue()
    ctrl.lock = threading.Lock()
    ctrl.stop_event = threading.Event()
    ctrl.io_thread = MagicMock()
    ctrl.prefetch_tp_group = None
    ctrl._copy_streams = {}
    return ctrl


class TestRangePageAllocator(unittest.TestCase):
    def test_prefers_single_contiguous_run(self):
        allocator = RangePageAllocator(num_pages=8)

        runs = allocator.allocate(num_tokens=6, page_size=2)

        self.assertEqual(runs, [PageRun(start=0, length=3)])
        self.assertEqual(allocator.free_ranges, [(3, 5)])

    def test_free_merges_adjacent_ranges(self):
        allocator = RangePageAllocator(num_pages=8)
        first = allocator.allocate(num_tokens=4, page_size=2)
        second = allocator.allocate(num_tokens=4, page_size=2)

        allocator.free(first)
        allocator.free(second)

        self.assertEqual(allocator.free_ranges, [(0, 8)])

    def test_scatter_fallback_returns_physical_order(self):
        allocator = RangePageAllocator(num_pages=4)
        a = allocator.allocate(num_tokens=2, page_size=2)
        b = allocator.allocate(num_tokens=2, page_size=2)
        c = allocator.allocate(num_tokens=2, page_size=2)
        d = allocator.allocate(num_tokens=2, page_size=2)
        allocator.free(a)
        allocator.free(c)

        runs = allocator.allocate(num_tokens=4, page_size=2)

        self.assertEqual(runs, [PageRun(start=0, length=1), PageRun(start=2, length=1)])
        self.assertEqual([run.start for run in runs], sorted(run.start for run in runs))
        self.assertEqual(b, [PageRun(start=1, length=1)])
        self.assertEqual(d, [PageRun(start=3, length=1)])

    def test_allocate_fails_when_total_free_pages_are_insufficient(self):
        allocator = RangePageAllocator(num_pages=2)
        allocator.allocate(num_tokens=4, page_size=2)

        self.assertIsNone(allocator.allocate(num_tokens=2, page_size=2))
        self.assertEqual(allocator.free_pages, 0)


class TestEntryStateAndPins(unittest.TestCase):
    def test_ready_entry_with_pin_is_not_evictable(self):
        entry = EmbeddingCacheEntry(
            hash="h",
            modality=Modality.IMAGE,
            num_tokens=2,
            dim=4,
            page_runs=[PageRun(0, 1)],
            state=EntryState.READY,
        )

        entry.pin()
        self.assertFalse(entry.is_evictable())
        entry.unpin()
        self.assertTrue(entry.is_evictable())


class TestEvictableLruInvariant(unittest.TestCase):
    def _insert_entry(
        self,
        ctrl,
        mm_hash,
        modality=Modality.IMAGE,
        state=EntryState.READY,
    ):
        pool = ctrl._get_pool(modality)
        page_runs = pool.allocator.allocate(2, pool.page_size)
        entry = EmbeddingCacheEntry(
            hash=mm_hash,
            modality=modality,
            num_tokens=2,
            dim=pool.dim,
            page_runs=page_runs,
            state=state,
        )
        ctrl.entries[mm_hash] = entry
        return entry

    def test_filling_entry_is_not_in_evictable_lru_until_ready(self):
        ctrl = _make_controller(num_pages=4, dim=4, page_size=2)
        entry = self._insert_entry(
            ctrl,
            "h",
            state=EntryState.FILLING,
        )

        self.assertNotIn("h", ctrl.vision_pool.evictable)

        with ctrl.lock:
            ctrl._mark_ready(entry)

        self.assertEqual(list(ctrl.vision_pool.evictable.keys()), ["h"])

    def test_first_read_pin_removes_candidate_and_last_release_reinserts(self):
        ctrl = _make_controller(num_pages=4, dim=4, page_size=2)
        entry = self._insert_entry(ctrl, "h")
        with ctrl.lock:
            ctrl._lru_touch("h")

        with ctrl.lock:
            ctrl._pin_read(entry)
            ctrl._pin_read(entry)

        self.assertNotIn("h", ctrl.vision_pool.evictable)

        with ctrl.lock:
            ctrl._unpin_read(entry)
        self.assertNotIn("h", ctrl.vision_pool.evictable)

        with ctrl.lock:
            ctrl._unpin_read(entry)
        self.assertEqual(list(ctrl.vision_pool.evictable.keys()), ["h"])

    def test_evict_for_pool_pops_only_that_pool_candidates(self):
        ctrl = _make_controller(num_pages=4, dim=4, page_size=2)
        self._insert_entry(ctrl, "vision_h", modality=Modality.IMAGE)
        self._insert_entry(ctrl, "audio_h", modality=Modality.AUDIO)
        with ctrl.lock:
            ctrl._lru_touch("vision_h")
            ctrl._lru_touch("audio_h")

        required_pages = ctrl.vision_pool.allocator.free_pages + 1
        with ctrl.lock:
            ctrl._evict_for_pool(ctrl.vision_pool, required_pages)

        self.assertNotIn("vision_h", ctrl.entries)
        self.assertIn("audio_h", ctrl.entries)
        self.assertEqual(list(ctrl.audio_pool.evictable.keys()), ["audio_h"])


class TestStoreToPool(unittest.TestCase):
    def test_store_to_pool_async_raises_on_cpu_tensor(self):
        ctrl = _make_controller(num_pages=8, dim=4, page_size=2)
        tensor = torch.empty((2, 4), dtype=torch.float32)

        with self.assertRaisesRegex(ValueError, "CUDA or NPU"):
            ctrl.store_to_pool_async(["h"], [tensor], Modality.IMAGE)

    def test_wait_store_isolates_failed_copy_and_waits_for_the_rest(self):
        ctrl = _make_controller(num_pages=4, dim=4, page_size=2)
        entries = []
        for mm_hash in ("first", "failed", "last"):
            page_runs = ctrl.vision_pool.allocator.allocate(2, 2)
            entry = EmbeddingCacheEntry(
                hash=mm_hash,
                modality=Modality.IMAGE,
                num_tokens=2,
                dim=4,
                page_runs=page_runs,
                state=EntryState.FILLING,
            )
            ctrl.entries[mm_hash] = entry
            entries.append(entry)

        handles = [MagicMock(), MagicMock(), MagicMock()]
        handles[1].wait.side_effect = RuntimeError("D2H copy failed")

        with self.assertRaisesRegex(RuntimeError, "D2H copy failed"):
            ctrl.wait_store_to_pool(list(zip(entries, handles)))

        for handle in handles:
            handle.wait.assert_called_once_with()
        self.assertEqual(ctrl.entries["first"].state, EntryState.READY)
        self.assertNotIn("failed", ctrl.entries)
        self.assertEqual(ctrl.entries["last"].state, EntryState.READY)
        self.assertEqual(ctrl.vision_pool.allocator.free_pages, 2)


class TestDeviceAgnosticCopyPath(unittest.TestCase):
    """H2D load_to_device_async copies stored pool pages and handles missing entries."""

    def test_load_to_device_async_copies_pool_data_on_cpu_equivalent_path(self):
        """Verify the resulting embedding: on a CPU host pool the same H2D
        copy path must reproduce the stored pool pages in the destination.
        The copy-stream cache is pre-seeded and the stream context is
        stubbed (torch.cpu.Stream lacks .device on some torch versions), so
        the data path (transfer plan, page-run copies, event, pin/unpin)
        runs unmocked."""
        ctrl = _make_controller(num_pages=4, dim=4, page_size=2)
        src = torch.arange(8, dtype=torch.float32).reshape(2, 4)
        _insert_ready_entry(ctrl, "h", src)

        class _NullDeviceStreamContext:
            def __init__(self, stream):
                pass

            def __enter__(self):
                pass

            def __exit__(self, *exc):
                return False

        ctrl._copy_streams["cpu"] = torch.cpu.Stream()
        dst = torch.zeros((2, 4), dtype=torch.float32)
        with mock.patch.object(
            embedding_cache_controller,
            "device_stream_context",
            _NullDeviceStreamContext,
        ):
            handle = ctrl.load_to_device_async("h", dst, dst_token_offset=0)
        self.assertIsNotNone(handle)

        ctrl.wait_load_to_device([handle])
        self.assertTrue(torch.equal(dst, src))

    def test_load_to_device_async_missing_entry_returns_none(self):
        ctrl = _make_controller(num_pages=4, dim=4, page_size=2)

        self.assertIsNone(ctrl.load_to_device_async("missing", torch.zeros((2, 4)), 0))


def _insert_ready_entry(ctrl, mm_hash, tensor, modality=Modality.IMAGE):
    """Manually write tensor into pool pages and create a READY entry."""
    pool = ctrl._get_pool(modality)
    if tensor.ndim != 2:
        tensor = tensor.reshape(-1, tensor.shape[-1])
    num_tokens = int(tensor.shape[0])
    page_runs = pool.allocator.allocate(num_tokens, pool.page_size)
    copied = 0
    for run in page_runs:
        valid = min(pool.page_size * run.length, num_tokens - copied)
        start = run.start * pool.page_size
        pool.tensor[start : start + valid].copy_(tensor[copied : copied + valid])
        copied += valid
    entry = EmbeddingCacheEntry(
        hash=mm_hash,
        modality=modality,
        num_tokens=num_tokens,
        dim=int(tensor.shape[1]),
        page_runs=page_runs,
        state=EntryState.READY,
    )
    ctrl.entries[mm_hash] = entry
    pool.evictable.touch(mm_hash)
    return entry


class TestMooncakeLifecycle(unittest.TestCase):
    def test_prefetch_creates_filling_entry_and_get_success_marks_ready(self):
        ctrl = _make_controller(num_pages=4, dim=4, page_size=2)

        ctrl.prefetch("req", ["h"], [2], Modality.IMAGE)
        op = ctrl.ongoing_prefetch["req"]
        ctrl._finish_get(op, [True])

        entry = ctrl.entries["h"]
        self.assertEqual(entry.state, EntryState.READY)

    def test_prefetch_get_failure_frees_entry(self):
        ctrl = _make_controller(num_pages=4, dim=4, page_size=2)

        ctrl.prefetch("req", ["h"], [2], Modality.IMAGE)
        op = ctrl.ongoing_prefetch["req"]
        ctrl._finish_get(op, [False])

        self.assertNotIn("h", ctrl.entries)
        self.assertEqual(ctrl.vision_pool.allocator.free_pages, 4)

    def test_insert_batch_pins_and_releases_on_put(self):
        ctrl = _make_controller(num_pages=4, dim=4, page_size=2)
        tensor = torch.arange(8, dtype=torch.float32).reshape(2, 4)
        _insert_ready_entry(ctrl, "h", tensor)

        ctrl.insert_batch(["h"], Modality.IMAGE)
        op = ctrl.insert_queue.get_nowait()

        entry = ctrl.entries["h"]
        self.assertEqual(entry.ref_count, 1)
        self.assertNotIn("h", ctrl.vision_pool.evictable)

        ctrl._finish_put(op, [True])

        self.assertEqual(entry.ref_count, 0)
        self.assertEqual(entry.state, EntryState.READY)
        self.assertIn("h", ctrl.vision_pool.evictable)


class TestGetPoolViews(unittest.TestCase):
    def test_get_pool_views_returns_slices_and_release_unpins(self):
        ctrl = _make_controller(num_pages=4, dim=4, page_size=2)
        tensor = torch.arange(8, dtype=torch.float32).reshape(2, 4)
        _insert_ready_entry(ctrl, "h", tensor)

        views = ctrl.get_pool_views(["h"])
        self.assertIsNotNone(views[0])
        entry = ctrl.entries["h"]
        self.assertEqual(entry.ref_count, 1)

        flat = torch.cat(views[0], dim=0)
        self.assertTrue(torch.equal(flat, tensor))

        ctrl.release_pool_views(["h"])
        self.assertEqual(entry.ref_count, 0)
        self.assertIn("h", ctrl.vision_pool.evictable)


class TestTransferBuffers(unittest.TestCase):
    def test_build_transfer_buffers_for_multiple_runs(self):
        pool = _make_pool(num_pages=8, dim=4, page_size=2)
        entry = EmbeddingCacheEntry(
            hash="h",
            modality=Modality.IMAGE,
            num_tokens=5,
            dim=4,
            page_runs=[PageRun(0, 1), PageRun(3, 2)],
            state=EntryState.READY,
        )

        ptrs, sizes = _build_storage_transfer_buffers(entry, pool)

        self.assertEqual(ptrs, [pool.tensor[0].data_ptr(), pool.tensor[6].data_ptr()])
        self.assertEqual(
            sizes,
            [
                2 * 4 * torch.float32.itemsize,
                3 * 4 * torch.float32.itemsize,
            ],
        )

    def test_build_h2d_copy_plan_for_fragmented_entry(self):
        pool = _make_pool(num_pages=10, dim=4, page_size=2)
        entry = EmbeddingCacheEntry(
            hash="h",
            modality=Modality.IMAGE,
            num_tokens=5,
            dim=4,
            page_runs=[PageRun(2, 1), PageRun(7, 2)],
            state=EntryState.READY,
        )

        plan = _build_host_device_transfer_plan(
            entry, pool, src_is_pool=True, dst_token_offset=3
        )

        self.assertEqual(plan, ([4, 14], [3, 5], [2, 3]))

    def test_build_d2h_copy_plan_for_fragmented_entry(self):
        pool = _make_pool(num_pages=10, dim=4, page_size=2)
        entry = EmbeddingCacheEntry(
            hash="h",
            modality=Modality.IMAGE,
            num_tokens=5,
            dim=4,
            page_runs=[PageRun(2, 1), PageRun(7, 2)],
            state=EntryState.READY,
        )

        plan = _build_host_device_transfer_plan(entry, pool, src_is_pool=False)

        self.assertEqual(plan, ([0, 2], [4, 14], [2, 3]))


class TestMooncakeEmbeddingStoreWrappers(unittest.TestCase):
    def test_storage_config_isolates_reader_from_mooncake_env_and_tracks_buffers(self):
        import os
        from unittest.mock import patch

        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_embedding_store import (
            MooncakeEmbeddingStore,
        )

        setup_calls = []
        reg_ptrs = []
        unreg_ptrs = []

        class _FakeDistributedStore:
            def setup(self, *args, **kwargs):
                setup_calls.append((args, kwargs))
                return 0

            def register_buffer(self, ptr, size):
                reg_ptrs.append((ptr, size))
                return 0

            def unregister_buffer(self, ptr):
                unreg_ptrs.append(ptr)
                return 0

            def batch_is_exist(self, keys):
                return [0] * len(keys)

            def batch_put_from_multi_buffers(self, keys, ptrs, sizes):
                return [-17 for _ in keys]

            def close(self):
                return 0

        with (
            patch.dict(
                os.environ,
                {
                    "MOONCAKE_MASTER": "10.99.99.99:59999",
                    "MOONCAKE_GLOBAL_SEGMENT_SIZE": str(64 * 1024**3),
                    "MOONCAKE_PROTOCOL": "tcp",
                    "MOONCAKE_ENABLE_SSD_OFFLOAD": "1",
                    "MOONCAKE_STANDALONE_STORAGE": "1",
                    "MOONCAKE_CHECK_SERVER": "1",
                },
                clear=False,
            ),
            patch.object(
                MooncakeEmbeddingStore,
                "_import_mooncake_store",
                return_value=_FakeDistributedStore,
            ),
        ):
            store = MooncakeEmbeddingStore(
                storage_config={
                    "local_hostname": "127.0.0.1",
                    "metadata_server": "http://10.0.0.1:8080/metadata",
                    "global_segment_size": 0,
                    "protocol": "rdma",
                    "device_name": "mlx5_0",
                    "master_server_address": "10.0.0.1:50051",
                }
            )

            exported = store.export_client_config()
            reader_store = MooncakeEmbeddingStore(storage_config=exported)

        self.assertEqual(len(setup_calls), 2)
        self.assertEqual(setup_calls[0][0][2], 0)
        self.assertEqual(setup_calls[0][0][4], "rdma")
        self.assertEqual(setup_calls[0][0][6], "10.0.0.1:50051")
        self.assertEqual(exported["master_server_address"], "10.0.0.1:50051")
        self.assertEqual(exported["metadata_server"], "http://10.0.0.1:8080/metadata")
        self.assertFalse(exported.get("enable_ssd_offload", False))
        self.assertFalse(exported.get("standalone_storage", False))
        self.assertFalse(exported.get("check_server", False))
        self.assertFalse(reader_store.config.enable_ssd_offload)
        self.assertFalse(reader_store.config.standalone_storage)
        self.assertFalse(reader_store.config.check_server)
        self.assertTrue(reader_store.close())

        buf = torch.ones((4, 8), dtype=torch.float32)
        store.register_buffer(buf)
        store.register_buffer(buf)  # idempotent
        self.assertEqual(len(reg_ptrs), 1)
        self.assertIn(buf.data_ptr(), store._registered_buffer_ptrs)

        # Duplicate PUT (-17) reconciles via post-PUT batch_is_exist
        store.store.batch_is_exist = MagicMock(side_effect=[[0], [1]])
        self.assertEqual(
            store.batch_put_from_multi_buffers(["dup_k"], [[11]], [[4]]), [True]
        )

        self.assertTrue(store.unregister_buffer(buf))
        self.assertEqual(unreg_ptrs, [buf.data_ptr()])
        self.assertEqual(store._registered_buffer_ptrs, set())
        self.assertTrue(store.close())


class TestFillingWaitAndThreeStatePullCache(unittest.TestCase):
    def test_unused_symbols_not_present(self):
        self.assertFalse(hasattr(EmbeddingCacheController, "touch_keys"))
        self.assertFalse(hasattr(EmbeddingCacheController, "is_all_ready"))

    def test_concurrent_filling_entry_waits_without_duplicate_get(self):
        ctrl = _make_controller(num_pages=6, dim=4, page_size=2)
        ctrl.embedding_store.batch_is_exist.return_value = [True]

        ctrl.prefetch("req1", ["shared_h"], [2], Modality.IMAGE)
        self.assertEqual(ctrl.entries["shared_h"].state, EntryState.FILLING)
        self.assertEqual(asyncio.run(ctrl.batch_is_exist(["shared_h"])), [True])

        ctrl.prefetch("req2", ["shared_h"], [2], Modality.IMAGE)
        op2 = ctrl.ongoing_prefetch["req2"]
        self.assertEqual(op2.keys, [])
        self.assertEqual(op2.wait_hashes, ("shared_h",))

        # req2 stays pending while req1 is still FILLING
        op2.mark_done(True)
        self.assertFalse(ctrl.check_prefetch_progress("req2"))
        self.assertIn("req2", ctrl.ongoing_prefetch)

        # Once req1 completes GET, req2 sees READY immediately
        op1 = ctrl.ongoing_prefetch["req1"]
        ctrl._finish_get(op1, [True])
        self.assertTrue(ctrl.check_prefetch_progress("req2"))

    def test_three_state_waiting_in_use_slice_h2d_and_memory_release(self):
        ctrl = _make_controller(num_pages=4, dim=4, page_size=2)
        ctrl.embedding_store.unregister_buffer.return_value = True
        ctrl.embedding_store.close.return_value = True
        orig_ptr = ctrl.vision_pool.tensor.data_ptr()
        orig_numel = ctrl.vision_pool.tensor.numel()
        # Allocate and fragment pages [0] and [2] (leaving [1] and [3] occupied) so copy_entry_rows_to_gpu crosses runs
        p0 = ctrl.vision_pool.allocator.allocate(2, 2)
        p1 = ctrl.vision_pool.allocator.allocate(2, 2)
        p2 = ctrl.vision_pool.allocator.allocate(2, 2)
        p3 = ctrl.vision_pool.allocator.allocate(2, 2)
        ctrl.vision_pool.allocator.free(p0)
        ctrl.vision_pool.allocator.free(p2)
        # Keep p1 and p3 occupied via 3-state IN_USE entries
        for key, run in (("keep1", p1), ("keep3", p3)):
            ctrl.entries[key] = EmbeddingCacheEntry(
                hash=key,
                modality=Modality.IMAGE,
                num_tokens=2,
                dim=4,
                page_runs=run,
                state=EntryState.READY,
            )
            ctrl.reserve_waiting_keys([key], [2], Modality.IMAGE)
            ctrl.promote_waiting_to_in_use([key])
        self.assertEqual(ctrl.pinned_pages, 2)

        # EMPTY -> WAITING reserves budget
        self.assertEqual(ctrl.needed_empty_pages(["frag_k"], [4], Modality.IMAGE), 2)
        ctrl.reserve_waiting_keys(["frag_k"], [4], Modality.IMAGE)
        self.assertEqual(ctrl.pinned_pages, 4)

        # Start prefetch -> allocates scattered PageRun(0,1) + PageRun(2,1)
        waiting, last_ts, miss_cnt = ctrl.step_active_prefetch(
            "req_frag",
            ["frag_k"],
            [4],
            now=10.0,
            last_ts=0.0,
            retry_interval_s=0.01,
            max_l2_miss_attempts=2,
            l2_miss_count=0,
            modality=Modality.IMAGE,
        )
        self.assertEqual((waiting, miss_cnt), (True, 0))
        op = ctrl.ongoing_prefetch["req_frag"]
        entry = ctrl.entries["frag_k"]
        self.assertEqual(entry.page_runs, [PageRun(0, 1), PageRun(2, 1)])

        # Write known rows into pages 0 and 2 and complete GET (draining mocked IO queue)
        src = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        ctrl.vision_pool.tensor[0:2].copy_(src[0:2])
        ctrl.vision_pool.tensor[4:6].copy_(src[2:4])
        while not ctrl.prefetch_queue.empty():
            ctrl.prefetch_queue.get_nowait()
            ctrl.prefetch_queue.task_done()
        ctrl._finish_get(op, [True])

        # Next poll observes READY; promote_waiting_to_in_use transitions WAITING -> IN_USE
        waiting, _, miss_cnt = ctrl.step_active_prefetch(
            "req_frag",
            ["frag_k"],
            [4],
            now=10.1,
            last_ts=last_ts,
            retry_interval_s=0.01,
            max_l2_miss_attempts=2,
            l2_miss_count=miss_cnt,
            modality=Modality.IMAGE,
        )
        self.assertEqual((waiting, miss_cnt), (False, 0))
        ctrl.promote_waiting_to_in_use(["frag_k"])
        self.assertEqual(entry.ref_count, 1)
        self.assertEqual(ctrl.pinned_pages, 4)

        # Slice H2D across the run boundary (rows [1:3] span page 0 row 1 and page 2 row 0)
        dst = torch.zeros((2, 4), dtype=torch.float32)
        ctrl.copy_entry_rows_to_gpu("frag_k", 1, 3, dst, 0)
        self.assertTrue(torch.equal(dst, src[1:3]))

        # Sleep refuses while entries are still IN_USE
        self.assertFalse(ctrl.release_memory_occupation())

        # IN_USE -> EMPTY returns pinned_pages to 0 and allows in-place VA-preserving sleep/resume
        ctrl.unpin_read_keys(["frag_k", "keep1", "keep3"])
        self.assertEqual(ctrl.pinned_pages, 0)
        self.assertTrue(ctrl.release_memory_occupation())
        self.assertTrue(ctrl._memory_released)
        self.assertIsNone(ctrl.embedding_store)
        self.assertEqual(ctrl.vision_pool.tensor.data_ptr(), orig_ptr)
        self.assertEqual(ctrl.vision_pool.tensor.numel(), orig_numel)

        ctrl.resume_memory_occupation()
        self.assertFalse(ctrl._memory_released)
        self.assertEqual(ctrl.vision_pool.tensor.data_ptr(), orig_ptr)
        self.assertEqual(ctrl.vision_pool.tensor.numel(), orig_numel)


class TestMmapHostPoolBufferLifecycle(unittest.TestCase):
    def test_mmap_pool_va_preservation_two_phase_discard_and_store_reattach(self):
        ctrl = EmbeddingCacheController(
            tp_rank=0,
            tp_size=1,
            embedding_store=None,
            max_pool_size_gb=0.002,
            hidden_dims={Modality.IMAGE: 16, Modality.AUDIO: 8},
            all_rank_get=False,
            dtype=torch.float32,
        )
        v_pool = ctrl.vision_pool
        a_pool = ctrl.audio_pool
        v_buf = v_pool.mmap_buffer
        a_buf = a_pool.mmap_buffer
        self.assertIsNotNone(v_buf)
        self.assertIsNotNone(a_buf)

        v_ptr0 = v_pool.tensor.data_ptr()
        a_ptr0 = a_pool.tensor.data_ptr()
        v_numel0 = v_pool.tensor.numel()
        a_numel0 = a_pool.tensor.numel()
        self.assertGreater(v_numel0, 0)
        self.assertGreater(a_numel0, 0)

        events: list[tuple] = []

        def _make_store(tag: str):
            class _TrackingStore:
                def register_buffer(self_s, t: torch.Tensor):
                    events.append((tag, "reg", t.data_ptr(), t.numel()))

                def unregister_buffer(self_s, t: torch.Tensor) -> bool:
                    # Store RDMA deregistration must precede mmap release/madvise.
                    self.assertFalse(v_buf._released)
                    self.assertFalse(a_buf._released)
                    events.append((tag, "unreg", t.data_ptr(), t.numel()))
                    return True

                def close(self_s) -> bool:
                    self.assertFalse(v_buf._released)
                    self.assertFalse(a_buf._released)
                    events.append((tag, "close"))
                    return True

            return _TrackingStore()

        # 1) Immediate discard=True release detaches store, preserves data_ptr(), and resumes cleanly.
        s1 = _make_store("s1")
        ctrl.attach_embedding_store(s1)
        self.assertIs(ctrl.embedding_store, s1)
        self.assertEqual(
            events,
            [
                ("s1", "reg", v_ptr0, v_numel0),
                ("s1", "reg", a_ptr0, a_numel0),
            ],
        )
        events.clear()

        v_pool.tensor[0, 0] = 42.0
        self.assertTrue(ctrl.release_memory_occupation(discard=True))
        self.assertIsNone(ctrl.embedding_store)
        self.assertTrue(ctrl._memory_released)
        self.assertTrue(v_buf._released and a_buf._released)
        self.assertFalse(v_buf._discard_pending or a_buf._discard_pending)
        self.assertFalse(ctrl.discard_released_memory())
        self.assertEqual(v_pool.tensor.data_ptr(), v_ptr0)
        self.assertEqual(a_pool.tensor.data_ptr(), a_ptr0)
        self.assertEqual(v_pool.tensor.numel(), v_numel0)
        self.assertEqual(
            events,
            [
                ("s1", "unreg", v_ptr0, v_numel0),
                ("s1", "unreg", a_ptr0, a_numel0),
                ("s1", "close"),
            ],
        )
        events.clear()

        ctrl.resume_memory_occupation()
        self.assertFalse(ctrl._memory_released)
        self.assertFalse(v_buf._released or a_buf._released)
        self.assertEqual(v_pool.tensor.data_ptr(), v_ptr0)
        self.assertEqual(a_pool.tensor.data_ptr(), a_ptr0)

        s2 = _make_store("s2")
        ctrl.attach_embedding_store(s2)
        self.assertIs(ctrl.embedding_store, s2)
        self.assertEqual(
            events,
            [
                ("s2", "reg", v_ptr0, v_numel0),
                ("s2", "reg", a_ptr0, a_numel0),
            ],
        )
        events.clear()

        # 2) Two-phase release_memory_occupation(discard=False) + discard_released_memory() + resume.
        v_pool.tensor[1, 1] = 19.5
        self.assertTrue(ctrl.release_memory_occupation(discard=False))
        self.assertIsNone(ctrl.embedding_store)
        self.assertTrue(ctrl._memory_released)
        self.assertTrue(v_buf._released and a_buf._released)
        self.assertTrue(v_buf._discard_pending and a_buf._discard_pending)
        self.assertEqual(v_pool.tensor.data_ptr(), v_ptr0)
        self.assertEqual(
            events,
            [
                ("s2", "unreg", v_ptr0, v_numel0),
                ("s2", "unreg", a_ptr0, a_numel0),
                ("s2", "close"),
            ],
        )
        events.clear()

        self.assertTrue(ctrl.discard_released_memory())
        self.assertFalse(v_buf._discard_pending or a_buf._discard_pending)
        self.assertFalse(ctrl.discard_released_memory())
        self.assertEqual(v_pool.tensor.data_ptr(), v_ptr0)

        ctrl.resume_memory_occupation()
        self.assertFalse(ctrl._memory_released)
        v_pool.tensor[2, 3] = -3.25
        self.assertEqual(float(v_pool.tensor[2, 3].item()), -3.25)
        self.assertEqual(v_pool.tensor.data_ptr(), v_ptr0)

        s3 = _make_store("s3")
        ctrl.attach_embedding_store(s3)
        self.assertEqual(
            events,
            [
                ("s3", "reg", v_ptr0, v_numel0),
                ("s3", "reg", a_ptr0, a_numel0),
            ],
        )
        events.clear()

        # 3) Final close() unregisters store, closes mmap buffers, and zeroes tensor shapes.
        self.assertTrue(ctrl.close())
        self.assertTrue(ctrl._destroyed)
        self.assertIsNone(ctrl.embedding_store)
        self.assertEqual(v_pool.tensor.numel(), 0)
        self.assertEqual(a_pool.tensor.numel(), 0)
        self.assertTrue(v_buf._closed and a_buf._closed)
        self.assertEqual(
            events,
            [
                ("s3", "unreg", v_ptr0, v_numel0),
                ("s3", "unreg", a_ptr0, a_numel0),
                ("s3", "close"),
            ],
        )
        with self.assertRaises(RuntimeError):
            ctrl.resume_memory_occupation()


class TestEmbeddingCacheControllerAntiUafTeardown(unittest.TestCase):
    def test_blocked_active_io_retains_host_pools_until_io_completes(self):
        io_started = threading.Event()
        unblock_io = threading.Event()
        unreg_calls = []

        class _BlockingStore:
            def register_buffer(self, _t: torch.Tensor) -> None:
                return None

            def unregister_buffer(self, t: torch.Tensor) -> bool:
                unreg_calls.append(t.data_ptr())
                return True

            def batch_get_into_multi_buffers(self, keys, _ptrs, _sizes):
                io_started.set()
                unblock_io.wait(timeout=5.0)
                return [True] * len(keys)

            def close(self) -> bool:
                return True

        ctrl = EmbeddingCacheController(
            tp_rank=0,
            tp_size=1,
            embedding_store=_BlockingStore(),
            max_pool_size_gb=0.002,
            hidden_dims={Modality.IMAGE: 16, Modality.AUDIO: 8},
            all_rank_get=False,
            dtype=torch.float32,
        )
        v_buf = ctrl.vision_pool.mmap_buffer
        a_buf = ctrl.audio_pool.mmap_buffer
        self.assertIsNotNone(v_buf)
        self.assertIsNotNone(a_buf)

        try:
            ctrl.prefetch("blocked_req", ["k_block"], [4], Modality.IMAGE)
            self.assertTrue(io_started.wait(timeout=2.0))

            # close() times out while GET is active -> retains pools & RDMA registrations!
            self.assertFalse(ctrl.close(timeout=0.05))
            self.assertFalse(ctrl._destroyed)
            self.assertTrue(ctrl.vision_pool.registered)
            self.assertTrue(ctrl.audio_pool.registered)
            self.assertGreater(ctrl.vision_pool.tensor.numel(), 0)
            self.assertFalse(v_buf._closed or v_buf._released)
            self.assertFalse(a_buf._closed or a_buf._released)
            self.assertEqual(unreg_calls, [])
            self.assertIn(v_buf, _RETAINED_HOST_POOL_BUFFERS)
        finally:
            unblock_io.set()

        # Once blocked I/O finishes, subsequent close() cleanly unregisters and frees pools.
        self.assertTrue(ctrl.close(timeout=2.0))
        self.assertTrue(ctrl._destroyed)
        self.assertTrue(v_buf._closed and a_buf._closed)
        self.assertEqual(len(unreg_calls), 2)
        for buf in (v_buf, a_buf):
            while buf in _RETAINED_HOST_POOL_BUFFERS:
                _RETAINED_HOST_POOL_BUFFERS.remove(buf)

    def test_failed_unregister_buffer_retains_host_pools_on_release_and_close(self):
        for fail_mode in ("false", "nonzero", "raise"):
            with self.subTest(fail_mode=fail_mode):

                class _FailingUnregStore:
                    def register_buffer(self, _t: torch.Tensor) -> None:
                        return None

                    def unregister_buffer(self, _t: torch.Tensor):
                        if fail_mode == "false":
                            return False
                        if fail_mode == "nonzero":
                            return -16
                        raise RuntimeError("ibv_dereg_mr busy")

                    def close(self) -> bool:
                        return True

                ctrl = EmbeddingCacheController(
                    tp_rank=0,
                    tp_size=1,
                    embedding_store=_FailingUnregStore(),
                    max_pool_size_gb=0.002,
                    hidden_dims={Modality.IMAGE: 16, Modality.AUDIO: 8},
                    all_rank_get=False,
                    dtype=torch.float32,
                )
                v_buf = ctrl.vision_pool.mmap_buffer
                a_buf = ctrl.audio_pool.mmap_buffer
                try:
                    self.assertFalse(ctrl.release_memory_occupation(discard=True))
                    self.assertFalse(ctrl._memory_released)
                    self.assertTrue(ctrl.vision_pool.registered)
                    self.assertTrue(ctrl.audio_pool.registered)
                    self.assertFalse(v_buf._released or v_buf._closed)
                    self.assertFalse(a_buf._released or a_buf._closed)

                    self.assertFalse(ctrl.close(timeout=0.5))
                    self.assertFalse(ctrl._destroyed)
                    self.assertGreater(ctrl.vision_pool.tensor.numel(), 0)
                    self.assertFalse(v_buf._closed or a_buf._closed)
                    self.assertIn(v_buf, _RETAINED_HOST_POOL_BUFFERS)
                    self.assertIn(a_buf, _RETAINED_HOST_POOL_BUFFERS)
                finally:
                    for buf in (v_buf, a_buf):
                        while buf in _RETAINED_HOST_POOL_BUFFERS:
                            _RETAINED_HOST_POOL_BUFFERS.remove(buf)
                    ctrl.stop_event.set()
                    v_buf.close()
                    a_buf.close()

    def test_partial_init_rollback_unregisters_or_retains_on_unreg_failure(self):
        # Case 1: audio_pool register fails, vision_pool rollback unregister succeeds -> freed cleanly.
        unreg_ptrs = []
        reg_count = 0

        class _PartialFailCleanRollbackStore:
            def register_buffer(self, t: torch.Tensor) -> None:
                nonlocal reg_count
                reg_count += 1
                if reg_count == 2:
                    raise RuntimeError("audio MR registration failed")

            def unregister_buffer(self, t: torch.Tensor) -> bool:
                unreg_ptrs.append(t.data_ptr())
                return True

        before_retained = len(_RETAINED_HOST_POOL_BUFFERS)
        with self.assertRaisesRegex(RuntimeError, "audio MR registration failed"):
            EmbeddingCacheController(
                tp_rank=0,
                tp_size=1,
                embedding_store=_PartialFailCleanRollbackStore(),
                max_pool_size_gb=0.002,
                hidden_dims={Modality.IMAGE: 16, Modality.AUDIO: 8},
                all_rank_get=False,
                dtype=torch.float32,
            )
        self.assertEqual(len(unreg_ptrs), 1)
        self.assertEqual(len(_RETAINED_HOST_POOL_BUFFERS), before_retained)

        # Case 2: audio_pool register fails AND rollback unregister on vision_pool fails -> retained!
        reg_count_2 = 0

        class _PartialFailPinnedRollbackStore:
            def register_buffer(self, _t: torch.Tensor) -> None:
                nonlocal reg_count_2
                reg_count_2 += 1
                if reg_count_2 == 2:
                    raise RuntimeError("audio MR registration failed")

            def unregister_buffer(self, _t: torch.Tensor) -> bool:
                return False

        with self.assertRaisesRegex(RuntimeError, "audio MR registration failed"):
            EmbeddingCacheController(
                tp_rank=0,
                tp_size=1,
                embedding_store=_PartialFailPinnedRollbackStore(),
                max_pool_size_gb=0.002,
                hidden_dims={Modality.IMAGE: 16, Modality.AUDIO: 8},
                all_rank_get=False,
                dtype=torch.float32,
            )
        self.assertEqual(len(_RETAINED_HOST_POOL_BUFFERS), before_retained + 1)
        retained_buf = _RETAINED_HOST_POOL_BUFFERS.pop()
        self.assertFalse(retained_buf._closed)
        retained_buf.close()


if __name__ == "__main__":
    unittest.main()
