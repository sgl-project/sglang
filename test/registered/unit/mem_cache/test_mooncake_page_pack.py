"""Unit tests for one Mooncake object per page in the direct linker."""

import contextlib
import ctypes
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
    DevicePoolEntry,
    DevicePoolGroup,
)
from sglang.srt.mem_cache.storage.mooncake_store import (
    mooncake_direct_linker as linker_module,
)
from sglang.srt.mem_cache.storage.mooncake_store import mooncake_store as store_module
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
    MooncakeDirectLinker,
    _check_page_pack_staging,
    _largest_size_bin,
    _page_pack_layout,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore
from sglang.srt.mem_cache.unified_cache.draft_store_tail import DraftStoreTail
from sglang.srt.mem_cache.unified_cache.linker_config import parse_linker_load_options
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    LayerWiseLoadCounter,
    TransferReady,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE = 2
PAGES = 16
# Bytes per page: two KV layers, one indexer layer, one draft layer.
KV_BYTES, INDEXER_BYTES, DRAFT_BYTES = 5, 3, 2
PAGE_BYTES = 2 * KV_BYTES + INDEXER_BYTES + PAGE * DRAFT_BYTES
PACK_SUFFIX = "_cp0_pp0_pack1_k10-indexer3-draft4"
# Two objects per page: the 17 bytes cut at 16, inside the draft buffer.
SPLIT_SUFFIX = "_cp0_pp0_pack1s16_k10-indexer3-draft4"
MISSING = -704


class MemoryStore:
    """Mooncake transport over process memory: keys map to the bytes put."""

    def __init__(self):
        self.objects = {}
        self.exist_calls = []
        self.put_calls = []
        self.put_configs = []
        self.session_starts = []

    def batch_is_exist(self, keys):
        self.exist_calls.append(list(keys))
        return [1 if key in self.objects else 0 for key in keys]

    def batch_put_from_multi_buffers(self, keys, ptrs, sizes, config=None):
        self.put_calls.append(list(keys))
        self.put_configs.append(config)
        for key, key_ptrs, key_sizes in zip(keys, ptrs, sizes):
            self.objects[key] = b"".join(
                ctypes.string_at(ptr, size) for ptr, size in zip(key_ptrs, key_sizes)
            )
        return [0] * len(keys)

    def batch_put_from(self, keys, ptrs, sizes, config=None):
        # An object that is a single buffer, e.g. a draft pool stored apart.
        return self.batch_put_from_multi_buffers(
            keys, [[ptr] for ptr in ptrs], [[size] for size in sizes], config
        )

    def batch_get_into_multi_buffers(self, keys, ptrs, sizes):
        results = []
        for key, key_ptrs, key_sizes in zip(keys, ptrs, sizes):
            data = self.objects.get(key)
            if data is None:
                results.append(MISSING)
                continue
            offset = 0
            for ptr, size in zip(key_ptrs, key_sizes):
                chunk = data[offset : offset + size]
                ctypes.memmove(ptr, chunk, len(chunk))
                offset += len(chunk)
            results.append(offset)
        return results

    def batch_get_into(self, keys, ptrs, sizes):
        return self.batch_get_into_multi_buffers(
            keys, [[ptr] for ptr in ptrs], [[size] for size in sizes]
        )

    def batch_get_into_multi_buffer_ranges(self, keys, ptrs, sizes, offsets):
        results = []
        for key, key_ptrs, key_sizes, key_offsets in zip(keys, ptrs, sizes, offsets):
            data = self.objects.get(key)
            if data is None:
                results.append(MISSING)
                continue
            for ptr, size, offset in zip(key_ptrs, key_sizes, key_offsets):
                ctypes.memmove(ptr, data[offset : offset + size], size)
            results.append(sum(key_sizes))
        return results

    def batch_get_session_start(self, keys):
        self.session_starts.append(list(keys))
        return [0 if key in self.objects else MISSING for key in keys]

    def batch_get_session_end(self, keys):
        return [0] * len(keys)


def make_pools(scale=1):
    """Three packed pools that follow the KV indices; ``scale`` multiplies
    every buffer's bytes (8 keeps all ranges word aligned)."""
    kv = [torch.zeros((PAGES, KV_BYTES * scale), dtype=torch.uint8) for _ in range(2)]
    indexer = [torch.zeros((PAGES, INDEXER_BYTES * scale), dtype=torch.uint8)]
    draft = [torch.zeros((PAGES * PAGE, DRAFT_BYTES * scale), dtype=torch.uint8)]
    common = dict(
        indices_from_pool=PoolName.KV,
        device_pool=None,
        page_size=PAGE,
    )
    return [
        DevicePoolEntry(
            name=PoolName.KV,
            components=[kv],
            layer_mapping={0: 0, 1: 1},
            rows_are_pages=True,
            **common,
        ),
        DevicePoolEntry(
            name=PoolName.INDEXER,
            components=[indexer],
            layer_mapping={1: 0},
            rows_are_pages=True,
            **common,
        ),
        DevicePoolEntry(
            name=PoolName.DRAFT,
            components=[draft],
            layer_mapping={0: 0},
            rows_are_pages=False,
            tp_replicated=True,
            **common,
        ),
    ]


def make_linker(
    test,
    store,
    *,
    packed,
    split=False,
    groups=False,
    seed=0,
    scale=1,
    staging_bytes=0,
    lease=False,
    draft_tail=False,
):
    """A direct linker over CPU pools; only the Mooncake transport is fake.
    ``draft_tail`` keeps the draft pool for the last page of a prompt only."""
    linker = MooncakeDirectLinker.__new__(MooncakeDirectLinker)
    entries = make_pools(scale)
    linker.pools = {entry.name: entry for entry in entries}
    linker.pool_group = DevicePoolGroup(entries, 2, page_size=PAGE)
    linker.page_size = PAGE
    linker.num_layers = 2
    linker.load_mode = "prefetch"
    linker.load_layer_group = 1
    linker.load_threads = 2
    linker.load_io_executor = ThreadPoolExecutor(2)
    linker.layer_done_counter = LayerWiseLoadCounter(2)
    linker.gc_frozen = True
    linker.mla_broadcaster = None
    linker.pending_loads, linker.broadcast_loads = {}, {}
    linker.load_queue, linker.offload_queue, linker.offload_results = (
        Queue() for _ in range(3)
    )
    linker.stats = {"lookup": 0, "load": 0, "offload": 0, "renew": 0}
    linker.draft_tail = DraftStoreTail(PAGE, PAGE) if draft_tail else None
    linker.pp_stage_suffixes, linker.pp_rank = None, 0
    linker.staging = None
    if staging_bytes:
        linker.staging = torch.zeros(staging_bytes, dtype=torch.uint8)
        linker.device = "cpu"
        linker.load_stream = SimpleNamespace(synchronize=lambda: None)
    linker.offload_pools = set(linker.pools)
    linker.record_transfer_ready = lambda: TransferReady(
        SimpleNamespace(synchronize=lambda: None)
    )

    storage = linker.storage = MooncakeStore.__new__(MooncakeStore)
    storage.store = store
    storage.registered_pools = linker.pools
    storage.mem_pool_host = linker.pool_group
    storage.config_prefix = None
    storage.unified_suffixes = None
    storage.mla_suffix = storage.mha_suffix = "cp0_pp0"
    storage.pool_suffixes = {}
    storage.use_probe_key = False
    storage._use_group_semantics = groups
    storage._supports_session_ids = False
    storage._replicate_config_cls = SimpleNamespace
    storage.lease_on_put = lease
    storage.tail_pools = (PoolName.DRAFT,) if draft_tail else ()
    if packed:
        (
            storage.page_pack_pools,
            storage.page_pack_suffix,
            linker.page_pack_offsets,
            linker.page_pack_bytes,
            storage.page_pack_head,
        ) = _page_pack_layout(
            linker.pools, {}, "cp0_pp0", split=split, apart=storage.tail_pools
        )

    generator = torch.Generator().manual_seed(seed)
    for buffer in buffers(linker):
        buffer.copy_(
            torch.randint(1, 255, buffer.shape, generator=generator, dtype=torch.uint8)
        )

    linker.load_thread = threading.Thread(target=linker.load_thread_func)
    linker.offload_thread = threading.Thread(target=linker.offload_thread_func)
    for thread in (linker.load_thread, linker.offload_thread):
        thread.start()

    def stop():
        linker.load_queue.put(None)
        linker.offload_queue.put(None)
        for thread in (linker.load_thread, linker.offload_thread):
            thread.join(5)
            assert not thread.is_alive()
        linker.load_io_executor.shutdown()

    test.addCleanup(stop)
    return linker


def buffers(linker):
    return [buffer for pool in linker.pools.values() for buffer in pool.kv_buffer]


def snapshot(linker):
    return [buffer.clone() for buffer in buffers(linker)]


def page_bytes(linker, pages):
    """Every pool's bytes of the given pages, in pool and page order."""
    return [
        buffer.reshape(PAGES, -1)[list(pages)].clone() for buffer in buffers(linker)
    ]


def page_transfer(keys, pages=None, index_base=0, tail_from=None):
    """The tree's one logical transfer: keys plus token-level device indices."""
    indices = None
    if pages is not None:
        indices = torch.tensor(
            [index_base + p * PAGE + i for p in pages for i in range(PAGE)]
        )
    return [
        PoolTransfer(
            name=PoolName.KV,
            keys=list(keys),
            device_indices=indices,
            tail_from=tail_from,
        )
    ]


def offload(linker, keys, pages, index_base=0):
    assert linker.offload(page_transfer(keys, pages, index_base))
    return linker.offload_results.get(timeout=5)


def prefetch(linker, keys, pages):
    return linker.prefetch(page_transfer(keys, pages)).result(timeout=5)


def load_layer_wise(linker, keys, pages):
    assert linker.load("rid", page_transfer(keys, pages))
    index = linker.start_layer_wise_loading()
    return linker.finish_layer_wise_loading(index)


class TestPagePackedObjects(CustomTestCase):
    KEYS = ["a", "b", "c"]
    SRC = [3, 5, 1]

    def _stored(self, packed, **kwargs):
        store = MemoryStore()
        linker = make_linker(self, store, packed=packed, **kwargs)
        self.assertTrue(offload(linker, self.KEYS, self.SRC))
        return store, linker

    def test_one_object_per_page_holds_the_three_objects_bytes(self):
        split, _ = self._stored(False)
        packed, _ = self._stored(True)
        self.assertEqual(len(split.objects), 9)
        self.assertEqual(
            sorted(packed.objects), [f"{key}{PACK_SUFFIX}" for key in self.KEYS]
        )
        for key in self.KEYS:
            parts = [
                split.objects[f"{key}_cp0_pp0_{n}"] for n in ("k", "indexer", "draft")
            ]
            self.assertEqual([len(p) for p in parts], [10, 3, 4])
            self.assertEqual(packed.objects[f"{key}{PACK_SUFFIX}"], b"".join(parts))
        # One exists probe and one put per page instead of one per pool.
        self.assertEqual([len(c) for c in split.exist_calls], [9])
        self.assertEqual([len(c) for c in packed.exist_calls], [3])
        self.assertEqual([len(c) for c in split.put_calls], [9])
        self.assertEqual([len(c) for c in packed.put_calls], [3])

    def test_restores_are_byte_identical_in_both_load_modes(self):
        for load in (prefetch, load_layer_wise):
            restored = {}
            for packed in (False, True, "split"):
                with self.subTest(load=load.__name__, packed=packed):
                    _, linker = self._stored(bool(packed), split=packed == "split")
                    want = snapshot(linker)
                    for buffer in buffers(linker):
                        buffer.zero_()
                    # Restore somewhere else: only those pages may change.
                    dst = [0, 2, 4]
                    self.assertTrue(load(linker, self.KEYS, dst))
                    got = snapshot(linker)
                    for pool_want, pool_got in zip(want, got):
                        rows = pool_want.shape[0] // PAGES
                        view = lambda t: t.reshape(PAGES, rows, -1)  # noqa: E731
                        self.assertTrue(
                            torch.equal(view(pool_got)[dst], view(pool_want)[self.SRC])
                        )
                        rest = [p for p in range(PAGES) if p not in dst]
                        self.assertFalse(torch.any(view(pool_got)[rest]))
                    restored[packed] = got
            for layout in (True, "split"):
                self.assertTrue(
                    all(
                        torch.equal(a, b)
                        for a, b in zip(restored[False], restored[layout])
                    )
                )

    def test_layer_wise_load_opens_one_session_per_page(self):
        store, linker = self._stored(True)
        self.assertTrue(load_layer_wise(linker, self.KEYS, [0, 2, 4]))
        self.assertEqual(
            store.session_starts, [[f"{key}{PACK_SUFFIX}" for key in self.KEYS]]
        )

    def test_lookup_stops_at_a_missing_page(self):
        store, linker = self._stored(True)
        keys = [*self.KEYS, "d"]
        store.exist_calls.clear()
        self.assertEqual(linker.lookup("rid", page_transfer(keys)), [1, 2, 3])
        self.assertEqual([len(c) for c in store.exist_calls], [4])
        del store.objects[f"b{PACK_SUFFIX}"]
        self.assertEqual(linker.lookup("rid", page_transfer(keys)), [1])

    def test_page_evicted_after_lookup_fails_the_whole_read(self):
        for load in (prefetch, load_layer_wise):
            with self.subTest(load=load.__name__):
                store, linker = self._stored(True)
                self.assertEqual(
                    linker.lookup("rid", page_transfer(self.KEYS)), [1, 2, 3]
                )
                del store.objects[f"b{PACK_SUFFIX}"]
                if load is prefetch:
                    self.assertFalse(load(linker, self.KEYS, [0, 2, 4]))
                else:
                    module = MooncakeDirectLinker.__module__
                    with self.assertLogs(module, level="ERROR"):
                        self.assertFalse(load(linker, self.KEYS, [0, 2, 4]))
                        linker.load_queue.join()
                # The store is usable again once the page is back.
                self.assertTrue(offload(linker, self.KEYS, self.SRC))
                self.assertTrue(prefetch(linker, self.KEYS, [0, 2, 4]))

    def test_short_object_is_not_accepted(self):
        store, linker = self._stored(True)
        store.objects[f"b{PACK_SUFFIX}"] = store.objects[f"b{PACK_SUFFIX}"][:-1]
        self.assertFalse(prefetch(linker, self.KEYS, [0, 2, 4]))

    def test_layouts_share_a_store_without_aliasing(self):
        store = MemoryStore()
        split = make_linker(self, store, packed=False, seed=1)
        packed = make_linker(self, store, packed=True, seed=2)
        self.assertTrue(offload(split, self.KEYS, self.SRC))
        self.assertEqual(packed.lookup("rid", page_transfer(self.KEYS)), [])
        self.assertTrue(offload(packed, self.KEYS[:2], self.SRC[:2]))
        self.assertEqual(len(store.objects), 9 + 2)
        self.assertEqual(packed.lookup("rid", page_transfer(self.KEYS)), [1, 2])
        self.assertEqual(split.lookup("rid", page_transfer(self.KEYS)), [1, 2, 3])
        # Each layout restores what its own writer stored.
        for linker in (split, packed):
            want = snapshot(linker)
            self.assertTrue(prefetch(linker, self.KEYS[:2], self.SRC[:2]))
            self.assertTrue(
                all(torch.equal(a, b) for a, b in zip(want, snapshot(linker)))
            )

    def test_stored_pages_are_not_written_again(self):
        store, linker = self._stored(True)
        self.assertTrue(offload(linker, [*self.KEYS, "d"], [*self.SRC, 7]))
        self.assertEqual(store.put_calls[-1], [f"d{PACK_SUFFIX}"])
        self.assertTrue(offload(linker, self.KEYS, self.SRC))
        self.assertEqual(len(store.put_calls), 2)

    def test_group_ids_follow_page_objects(self):
        store, _ = self._stored(True, groups=True)
        self.assertEqual(
            store.put_configs[0].group_ids,
            [f"sglang-hicache:{key}" for key in self.KEYS],
        )

    def test_large_transfers_are_bounded_per_store_call(self):
        """A transport may cap the slices one call can queue."""
        for split in (False, True):
            with self.subTest(split=split):
                store = MemoryStore()
                linker = make_linker(self, store, packed=True, split=split)
                keys, pages = [f"k{i}" for i in range(7)], [1, 3, 5, 7, 9, 11, 13]
                gets = []
                get = store.batch_get_into_multi_buffers
                store.batch_get_into_multi_buffers = lambda k, p, s: (
                    gets.append(len(k)) or get(k, p, s)
                )
                # Four slices per page (five when split): two pages per call.
                with patch.object(store_module, "PAGE_PACK_SLICES_PER_CALL", 12):
                    self.assertTrue(offload(linker, keys, pages))
                    want = snapshot(linker)
                    self.assertTrue(prefetch(linker, keys, pages))
                per_page = 2 if split else 1
                self.assertEqual(
                    [len(c) for c in store.put_calls], [2 * per_page] * 3 + [per_page]
                )
                self.assertEqual(gets, [2 * per_page] * 3 + [per_page])
                self.assertTrue(
                    all(torch.equal(a, b) for a, b in zip(want, snapshot(linker)))
                )

    def test_member_pools_must_transfer_together(self):
        _, linker = self._stored(True)
        expanded = linker.pool_group.resolve_transfers(
            page_transfer(["x"], [9]), allow_partial=True
        )
        with self.assertRaisesRegex(ValueError, "must transfer together"):
            linker.storage.batch_set_v2(expanded[:2])
        with self.assertRaisesRegex(ValueError, "must transfer together"):
            linker.load_all_layers(expanded[1:])


def word_copy(src_ptrs, dst_ptrs, sizes):
    """The scatter kernel on process memory."""
    for src, dst, size in zip(src_ptrs.tolist(), dst_ptrs.tolist(), sizes.tolist()):
        ctypes.memmove(dst, src, size)


class TestPagePackedStagedLoads(CustomTestCase):
    """Whole page objects read into the staging buffer, then scattered."""

    KEYS = ["a", "b", "c", "d", "e"]
    SRC = [3, 5, 1, 8, 13]
    DST = [0, 2, 4, 6, 9]
    # Word-aligned pools: 136 bytes per page, cut at 128 inside the draft.
    SCALE = 8

    def setUp(self):
        null = lambda *_: contextlib.nullcontext()  # noqa: E731
        device = SimpleNamespace(device=null, stream=null)
        for name, value in (("scatter_ranges", word_copy), ("device_module", device)):
            patcher = patch.object(linker_module, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _restored(self, load, packed, staging_bytes):
        store = MemoryStore()
        linker = make_linker(
            self,
            store,
            packed=bool(packed),
            split=packed == "split",
            scale=self.SCALE,
            staging_bytes=staging_bytes,
        )
        self.assertTrue(offload(linker, self.KEYS, self.SRC))
        want = snapshot(linker)
        for buffer in buffers(linker):
            buffer.zero_()
        reads = []
        get = store.batch_get_into_multi_buffer_ranges
        store.batch_get_into_multi_buffer_ranges = lambda k, p, s, o: (
            reads.append((list(k), [sum(row) for row in s])) or get(k, p, s, o)
        )
        self.assertTrue(load(linker, self.KEYS, self.DST))
        return store, want, snapshot(linker), reads

    def test_staged_restores_match_the_unpacked_layout(self):
        for load in (prefetch, load_layer_wise):
            restored = {}
            for packed in (False, True, "split"):
                with self.subTest(load=load.__name__, packed=packed):
                    # Room for two pages: the five pages take three passes.
                    _, want, got, reads = self._restored(load, packed, 2 * 192)
                    for pool_want, pool_got in zip(want, got):
                        rows = pool_want.shape[0] // PAGES
                        view = lambda t: t.reshape(PAGES, rows, -1)  # noqa: E731
                        self.assertTrue(
                            torch.equal(
                                view(pool_got)[self.DST], view(pool_want)[self.SRC]
                            )
                        )
                        rest = [p for p in range(PAGES) if p not in self.DST]
                        self.assertFalse(torch.any(view(pool_got)[rest]))
                    restored[packed] = got
                    if packed:
                        # Every page object is read whole, exactly once.
                        keys = [key for call, _ in reads for key in call]
                        self.assertEqual(len(keys), len(set(keys)))
                        sizes = [size for _, call in reads for size in call]
                        self.assertEqual(
                            sizes,
                            [128, 8] * 5 if packed == "split" else [136] * 5,
                        )
            for layout in (True, "split"):
                self.assertTrue(
                    all(
                        torch.equal(a, b)
                        for a, b in zip(restored[False], restored[layout])
                    )
                )

    def test_staged_load_opens_one_session_per_object(self):
        store, _, _, _ = self._restored(load_layer_wise, "split", 4096)
        suffix = "_cp0_pp0_pack1s128_k80-indexer24-draft32"
        self.assertEqual(
            store.session_starts,
            [[f"{key}{suffix}_p{part}" for key in self.KEYS for part in range(2)]],
        )


class TestPagePackedSplit(CustomTestCase):
    """The packed page as two objects, cut on a size bin."""

    KEYS = ["a", "b", "c"]
    SRC = [3, 5, 1]

    def _stored(self, **kwargs):
        store = MemoryStore()
        linker = make_linker(self, store, packed=True, split=True, **kwargs)
        self.assertTrue(offload(linker, self.KEYS, self.SRC))
        return store, linker

    def test_two_objects_hold_the_page_cut_inside_a_buffer(self):
        whole = MemoryStore()
        self.assertTrue(
            offload(make_linker(self, whole, packed=True), self.KEYS, self.SRC)
        )
        store, _ = self._stored()
        self.assertEqual(len(store.objects), 6)
        for key in self.KEYS:
            head = store.objects[f"{key}{SPLIT_SUFFIX}_p0"]
            tail = store.objects[f"{key}{SPLIT_SUFFIX}_p1"]
            self.assertEqual((len(head), len(tail)), (16, 1))
            self.assertEqual(head + tail, whole.objects[f"{key}{PACK_SUFFIX}"])
        self.assertEqual([len(c) for c in store.exist_calls], [6])
        self.assertEqual([len(c) for c in store.put_calls], [6])

    def test_page_needs_both_objects(self):
        for part in (0, 1):
            with self.subTest(part=part):
                store, linker = self._stored()
                del store.objects[f"b{SPLIT_SUFFIX}_p{part}"]
                self.assertEqual(linker.lookup("rid", page_transfer(self.KEYS)), [1])
                self.assertFalse(prefetch(linker, self.KEYS, [0, 2, 4]))
                with self.assertLogs(MooncakeDirectLinker.__module__, level="ERROR"):
                    self.assertFalse(load_layer_wise(linker, self.KEYS, [0, 2, 4]))
                    linker.load_queue.join()
                # Only the lost object is written again.
                store.put_calls.clear()
                self.assertTrue(offload(linker, self.KEYS, self.SRC))
                self.assertEqual(store.put_calls, [[f"b{SPLIT_SUFFIX}_p{part}"]])
                want = snapshot(linker)
                self.assertTrue(prefetch(linker, self.KEYS, self.SRC))
                self.assertTrue(
                    all(torch.equal(a, b) for a, b in zip(want, snapshot(linker)))
                )

    def test_sessions_and_groups_cover_both_objects(self):
        store, linker = self._stored(groups=True)
        objects = [f"{k}{SPLIT_SUFFIX}_p{i}" for k in self.KEYS for i in range(2)]
        self.assertEqual(store.exist_calls, [objects])
        self.assertEqual(
            store.put_configs[0].group_ids,
            [f"sglang-hicache:{k}" for k in self.KEYS for _ in range(2)],
        )
        self.assertTrue(load_layer_wise(linker, self.KEYS, [0, 2, 4]))
        self.assertEqual(store.session_starts, [objects])

    def test_split_and_single_object_layouts_do_not_alias(self):
        store, linker = self._stored()
        single = make_linker(self, store, packed=True, seed=3)
        self.assertEqual(single.lookup("rid", page_transfer(self.KEYS)), [])
        self.assertTrue(offload(single, self.KEYS, self.SRC))
        self.assertEqual(len(store.objects), 6 + 3)
        self.assertEqual(linker.lookup("rid", page_transfer(self.KEYS)), [1, 2, 3])


class TestPagePackedDraftTail(CustomTestCase):
    """With a draft tail the draft pool keeps its own object per page, stored
    for the tail pages only; the page object holds the other pools."""

    KEYS = ["a", "b", "c"]
    SRC = [3, 5, 1]
    DST = [2, 6, 9]
    PAGE_SUFFIX = "_cp0_pp0_pack1_k10-indexer3"
    DRAFT_SUFFIX = "_cp0_pp0_draft"

    def _stored(self, tail_from, **kwargs):
        store = MemoryStore()
        linker = make_linker(self, store, packed=True, draft_tail=True, **kwargs)
        assert linker.offload(page_transfer(self.KEYS, self.SRC, tail_from=tail_from))
        self.assertTrue(linker.offload_results.get(timeout=5))
        return store, linker

    def test_draft_pool_is_not_a_member_of_the_page_object(self):
        pools = {entry.name: entry for entry in make_pools()}
        members, suffix, offsets, total, head = _page_pack_layout(
            pools, {}, "cp0_pp0", split=True, apart=(PoolName.DRAFT,)
        )
        self.assertEqual(members, (PoolName.KV, PoolName.INDEXER))
        self.assertEqual(offsets, {PoolName.KV: 0, PoolName.INDEXER: 10})
        # The cut follows the bytes that are left: 13 is a size bin itself.
        self.assertEqual((total, head, suffix), (13, 0, self.PAGE_SUFFIX))
        scaled = {entry.name: entry for entry in make_pools(scale=3)}
        _, suffix, _, total, head = _page_pack_layout(
            scaled, {}, "cp0_pp0", split=True, apart=(PoolName.DRAFT,)
        )
        self.assertEqual((total, head), (39, _largest_size_bin(39)))
        self.assertEqual(suffix, f"_cp0_pp0_pack1s{head}_k30-indexer9")

    def test_tail_pages_only_get_a_draft_object(self):
        store, _ = self._stored(2)
        self.assertEqual(
            sorted(store.objects),
            sorted(
                [f"{key}{self.PAGE_SUFFIX}" for key in self.KEYS]
                + [f"c{self.DRAFT_SUFFIX}"]
            ),
        )
        self.assertEqual(len(store.objects[f"a{self.PAGE_SUFFIX}"]), 13)
        self.assertEqual(len(store.objects[f"c{self.DRAFT_SUFFIX}"]), 4)

    def test_pre_window_pages_restore_without_a_draft_object(self):
        store, source = self._stored(2)
        target = make_linker(self, store, packed=True, draft_tail=True, seed=1)
        before = page_bytes(target, self.DST)
        # A request whose window is the last page: every page is a hit.
        self.assertEqual(
            target.lookup("rid", page_transfer(self.KEYS, tail_from=2)), [1, 2, 3]
        )
        future = target.prefetch(page_transfer(self.KEYS, self.DST, tail_from=2))
        self.assertTrue(future.result(timeout=5))
        want, got = page_bytes(source, self.SRC), page_bytes(target, self.DST)
        # Two KV layers and the indexer: all three pages, byte for byte.
        for index in range(3):
            self.assertTrue(torch.equal(got[index], want[index]))
        # Draft: the tail page is restored, the other rows are left alone.
        self.assertTrue(torch.equal(got[3][2], want[3][2]))
        self.assertTrue(torch.equal(got[3][:2], before[3][:2]))
        self.assertFalse(torch.equal(got[3][:2], want[3][:2]))

    def test_a_window_that_reaches_further_back_gets_no_hit_past_the_gap(self):
        store, _ = self._stored(2)
        target = make_linker(self, store, packed=True, draft_tail=True, seed=1)
        # Needs draft KV from page "b" on, which was never stored.
        self.assertEqual(
            target.lookup("rid", page_transfer(self.KEYS, tail_from=1)), [1]
        )


class TestPagePackLayout(CustomTestCase):
    def test_default_keyed_kv_pools_pack_in_pool_order(self):
        pools = {entry.name: entry for entry in make_pools()}
        members, suffix, offsets, total, head = _page_pack_layout(pools, {}, "cp0_pp0")
        self.assertEqual((total, head), (PAGE_BYTES, 0))
        self.assertEqual(members, (PoolName.KV, PoolName.INDEXER, PoolName.DRAFT))
        self.assertEqual(suffix, PACK_SUFFIX)
        self.assertEqual(
            offsets, {PoolName.KV: 0, PoolName.INDEXER: 10, PoolName.DRAFT: 13}
        )
        self.assertEqual(offsets[PoolName.DRAFT] + PAGE * DRAFT_BYTES, PAGE_BYTES)

    def test_pool_with_its_own_key_or_writer_stays_separate(self):
        pools = {entry.name: entry for entry in make_pools()}
        shared = {PoolName.DRAFT: "tpshared_v1_cp0_pp0"}
        members, suffix, offsets, _, _ = _page_pack_layout(pools, shared, "tp1_cp0_pp0")
        self.assertEqual(members, (PoolName.KV, PoolName.INDEXER))
        self.assertEqual(suffix, "_tp1_cp0_pp0_pack1_k10-indexer3")
        self.assertEqual(offsets, {PoolName.KV: 0, PoolName.INDEXER: 10})

    def test_a_single_eligible_pool_keeps_today_s_keys(self):
        pools = {entry.name: entry for entry in make_pools()}
        shared = dict.fromkeys((PoolName.INDEXER, PoolName.DRAFT), "tpshared_v1")
        self.assertEqual(
            _page_pack_layout(pools, shared, "cp0_pp0"), ((), "", {}, 0, 0)
        )

    def test_split_cuts_the_page_at_the_largest_size_bin(self):
        pools = {entry.name: entry for entry in make_pools()}
        members, suffix, _, _, head = _page_pack_layout(
            pools, {}, "cp0_pp0", split=True
        )
        self.assertEqual((len(members), suffix, head), (3, SPLIT_SUFFIX, 16))
        # A page whose size is a bin already (10 + 3 + 1 bytes) stays one object.
        pools[PoolName.DRAFT].buffer_meta[0][0] = (0, 0, 1)
        _, suffix, _, _, head = _page_pack_layout(pools, {}, "cp0_pp0", split=True)
        self.assertEqual((suffix, head), ("_cp0_pp0_pack1_k10-indexer3-draft1", 0))

    def test_pool_byte_sizes_are_part_of_the_key(self):
        # Same pools, different KV bytes per page (e.g. a writer that packs
        # draft KV into the KV pool and a reader that does not): the indexer
        # starts at another offset, so the objects must not be shared.
        pools = {entry.name: entry for entry in make_pools()}
        shared = {PoolName.DRAFT: "tpshared_v1_cp0_pp0"}
        members, suffix, _, _, _ = _page_pack_layout(pools, shared, "cp0_pp0")
        ptr, stride, size = pools[PoolName.KV].buffer_meta[0][0]
        pools[PoolName.KV].buffer_meta[0][0] = (ptr, stride, size + 2)
        other_members, other, _, _, _ = _page_pack_layout(pools, shared, "cp0_pp0")
        self.assertEqual(members, other_members)
        self.assertEqual(suffix, "_cp0_pp0_pack1_k10-indexer3")
        self.assertEqual(other, "_cp0_pp0_pack1_k12-indexer3")

    def test_startup_refuses_staging_smaller_than_a_page_object(self):
        mib = 1 << 20
        # 3 MiB of KV and 1 MiB of indexer: one 4 MiB object per page.
        with self.assertRaisesRegex(ValueError, "at least 4 "):
            _check_page_pack_staging(3 * mib, 4 * mib, 0)
        _check_page_pack_staging(4 * mib, 4 * mib, 0)
        # Slots round up to 64 bytes.
        with self.assertRaisesRegex(ValueError, "at least 5 "):
            _check_page_pack_staging(4 * mib, 4 * mib + 1, 0)
        # Split pages need room for the larger of the two objects.
        page = 4_976_640
        head = _largest_size_bin(page)
        with self.assertRaisesRegex(ValueError, "at least 5 "):
            _check_page_pack_staging(4 * mib, page, head)
        _check_page_pack_staging(head, page, head)
        _check_page_pack_staging(64, 17, 16)

    def test_size_bins_keep_a_four_bit_mantissa(self):
        for size, want in ((1, 1), (15, 15), (16, 16), (17, 16), (33, 32), (1000, 960)):
            self.assertEqual(_largest_size_bin(size), want)
        # A real page: the first object is a bin, the rest is under 1/16 of it.
        page = 4_976_640
        head = _largest_size_bin(page)
        self.assertEqual((head, page - head), (4_718_592, 258_048))
        self.assertEqual(_largest_size_bin(head), head)

    def test_config_keys_are_booleans_and_reach_the_backend(self):
        config = {"pack_page_objects": True, "pack_page_split": True}
        _, _, _, backend = parse_linker_load_options(config)
        self.assertEqual(backend, config)
        with self.assertRaisesRegex(ValueError, "pack_page_objects"):
            parse_linker_load_options({"pack_page_objects": "yes"})
        with self.assertRaisesRegex(ValueError, "pack_page_split"):
            parse_linker_load_options({"pack_page_objects": True, "pack_page_split": 1})
        with self.assertRaisesRegex(ValueError, "needs pack_page_objects"):
            parse_linker_load_options({"pack_page_split": True})


if __name__ == "__main__":
    unittest.main()
