"""L3 storage, buffer-only host memory and prefetch tests for UnifiedRadixCache."""

import os
import time
import unittest
from array import array
from contextlib import ExitStack
from queue import Queue
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.disaggregation.decode_hicache_mixin import (
    DecodeHiCachePreallocMixin,
    DecodePrefixMatch,
)
from sglang.srt.disaggregation.kv_events import (
    BlockRemoved,
    BlockStored,
    StorageMedium,
)
from sglang.srt.environ import envs
from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    CacheRequestOutcome,
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.buffer_mode.pipeline import BufferModePipeline
from sglang.srt.mem_cache.common import checkpoint_kv_cache, match_kv_cache
from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
    SidecarPoolSpec,
)
from sglang.srt.mem_cache.pool_host import PoolEntry
from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.cache_action import (
    UpdatePendingBackupOnNodeSplit,
)
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.components.base import CacheTransferPhase
from sglang.srt.mem_cache.unified_cache.storage_attachment import StorageAttachment
from sglang.srt.mem_cache.unified_radix_cache import (
    UnifiedRadixCache,
    _OngoingPrefetch,
)
from sglang.srt.multimodal.cache.prefix_identity import (
    MediaCacheSpan,
    MediaPrefixIdentity,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.utils.device import is_pin_memory_available
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kits.unified_radix_cache.config import (
    CacheConfig,
    define_config_test_classes,
    requires,
    requires_full_swa_ps1,
    requires_hicache,
    requires_ps1_window4,
    requires_swa,
    requires_swa_only,
)
from sglang.test.kits.unified_radix_cache.fixtures import (
    build_fixture,
    match_prefix,
    node_device_lock_ref,
    node_host_value,
    node_key_length,
    node_parent,
    node_token_ids,
    write_backup,
)
from sglang.test.kits.unified_radix_cache.mixins import UnifiedRadixCacheFixtures
from sglang.test.kits.unified_radix_cache.storage import (
    AnchorLockOutcomePolicyFixtures,
    ExtraPoolFullComponent,
    UnifiedRadixCacheStorageAttachBackfillFixtures,
    UnifiedRadixCacheStorageFixtures,
    UnifiedRadixPrefetchCorruptionFixtures,
    aux_storage_key_transfers,
)
from sglang.test.mem_cache_utils import finish_req
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import FAMILY_OF, window_evictable, window_protected
from sglang.test.unified_radix_cache_storage_utils import window_hit

register_cuda_ci(est_time=28, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=28, suite="base-b-test-1-gpu-small-amd")


# About 0.15 s on a 2 GHz GPU, far longer than any admission step.
GPU_STALL_CYCLES = 300_000_000


class TestMediaPrefixHiCacheRoundtrip(UnifiedRadixCacheStorageFixtures, CustomTestCase):
    cfg = CacheConfig(
        page_size=4,
        components=(ComponentType.FULL,),
        kv_size=64,
        max_context_len=64,
    )

    def test_media_identity_survives_storage_and_buffer_load_back(self):
        """Changing media invalidates its suffix even after a real L3 roundtrip."""
        tokens = array("q", [7] * 32)
        first = MediaCacheSpan(8, 9, b"a" * 32)
        identity = MediaPrefixIdentity.from_spans([first])
        appended = MediaPrefixIdentity.from_spans(
            [first, MediaCacheSpan(24, 25, b"b" * 32)]
        )
        changed = MediaPrefixIdentity.from_spans(
            [MediaCacheSpan(8, 9, b"a" * 31 + b"b")]
        )
        key = RadixKey(tokens, media_identity=identity)
        for backend in ("python", "rust"):
            with self.subTest(backend=backend):
                storage_dir = self._make_storage_dir()
                producer, allocator, _ = build_fixture(
                    self.cfg, tree_core_backend=backend, enable_media_prefix=True
                )
                self._init_buffer_hicache(producer, storage_dir)
                value = allocator.alloc(len(key))
                self.assertIsNotNone(value)
                producer.insert(InsertParams(key=key, value=value))
                leaf = producer.match_prefix(
                    MatchPrefixParams(key=key)
                ).last_device_node
                indices = producer.path_device_indices(leaf)
                self._fill_full_kv(allocator, indices, marker=7)
                expected = self._snapshot_full_kv(allocator, indices)
                self._buffer_backup_and_wait(producer, leaf)

                consumer, consumer_allocator, _ = build_fixture(
                    self.cfg, tree_core_backend=backend, enable_media_prefix=True
                )
                self._init_buffer_hicache(consumer, storage_dir)
                root = consumer.root_node_handle()
                # unchanged token IDs deliberately collide; only full media
                # history distinguishes these stored prefixes
                for media, expected_hit in (
                    (identity, 32),
                    (appended, 24),
                    (changed, 8),
                ):
                    self.assertEqual(
                        consumer.query_storage_hit_length(
                            root, tokens, media_identity=media
                        ),
                        expected_hit,
                    )
                request = CacheRequestHandle(f"media-storage-{backend}", 0)
                consumer.prefetch_from_storage(
                    request, root, tokens, media_identity=identity
                )
                self._run_prefetch_to_completion(consumer, request)
                for media, expected_hit in (
                    (identity, 32),
                    (appended, 24),
                    (changed, 8),
                ):
                    match = consumer.match_prefix(
                        MatchPrefixParams(key=RadixKey(tokens, media_identity=media))
                    )
                    self.assertEqual(match.device_prefix_len, expected_hit)
                match = consumer.match_prefix(MatchPrefixParams(key=key))
                actual = self._snapshot_full_kv(
                    consumer_allocator,
                    consumer.path_device_indices(match.last_device_node),
                )
                for loaded, original in zip(actual, expected, strict=True):
                    self.assertTrue(torch.equal(loaded, original))
                self.assertEqual(consumer.cache_controller.prefetch_tokens_occupied, 0)


class UnifiedRadixCacheStorageSuite(UnifiedRadixCacheStorageFixtures):
    @requires_hicache
    @requires(
        lambda cfg: not cfg.has_mamba,
        "mamba L3 prefetch is out of scope for this unit fixture",
    )
    def test_hicache_l3_prefetch(self):
        """Write with one tree, prefetch into a fresh tree sharing the storage dir,
        so the path reloads from L3."""

        storage_dir = self._make_storage_dir()
        num_pages = 4
        if self.cfg.has_swa:
            # SWA L3 prefetch is all-or-nothing over one full sliding window;
            # size the request to cover it.
            sw_pages = (
                self.cfg.sliding_window_size + self.cfg.page_size - 1
            ) // self.cfg.page_size
            num_pages = max(num_pages, sw_pages + 1)
        seq = self._make_seq(1, num_pages)

        expected_k, expected_v = self._l3_produce(storage_dir, seq, marker=7)
        cons, cons_alloc, cons_rtp = self._l3_consumer(storage_dir)
        req_id = CacheRequestHandle("l3-prefetch-req", 0)
        cons.prefetch_from_storage(
            req_id, cons.root_node_handle(), array("q", seq), None, None
        )
        self._run_prefetch_to_completion(cons, req_id)

        mc = match_prefix(cons, seq)
        self.assertEqual(mc.host_hit_length, len(seq))
        host_node = mc.last_host_node
        self.assertNotEqual(host_node, cons.root_node_handle())
        self.assertTrue(cons.tree_core.is_full_device_evicted(host_node))

        self._load_back_node(cons, host_node)
        loaded_indices = cons.path_device_indices(
            match_prefix(cons, seq).last_device_node
        )
        self.assertEqual(len(loaded_indices), len(seq))
        loaded_k, loaded_v = self._snapshot_full_kv(cons_alloc, loaded_indices)
        self.assertTrue(torch.equal(loaded_k, expected_k))
        self.assertTrue(torch.equal(loaded_v, expected_v))
        cons.sanity_check()

    @requires_hicache
    @requires(
        lambda cfg: not cfg.has_mamba,
        "mamba L3 prefetch is out of scope for this unit fixture",
    )
    def test_hicache_l3_prefetch_attaches_a_sub_window_suffix_under_a_device_anchor(
        self,
    ):
        """A stored continuation of a prefix that a write-back tree holds only on
        device restores under that unbacked mid-tree anchor, even when it is
        shorter than the sliding window: the window head is the anchor path's
        own SWA."""
        storage_dir = self._make_storage_dir()
        base = self._make_seq(1, 2)
        seq = base + self._make_seq(500, 2)
        self._l3_produce(storage_dir, seq)

        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        self._init_hicache(
            cache,
            write_policy="write_back",
            storage_backend="file",
            storage_dir=storage_dir,
            prefetch_threshold=1,
        )
        self._insert(cache, allocator, req_to_token_pool, base)
        anchor = match_prefix(cache, base).last_device_node
        self.assertFalse(cache.is_backuped(anchor))
        last_hash = cache.get_last_hash_value(anchor)
        self.assertIsNotNone(last_hash)

        req_id = CacheRequestHandle("device-anchor-req", 0)
        cache.prefetch_from_storage(
            req_id,
            anchor,
            array("q", seq[len(base) :]),
            last_hash,
            None,
            matched_prefix_tokens=array("q", base),
        )
        self._run_prefetch_to_completion(cache, req_id)

        m = match_prefix(cache, seq)
        self.assertEqual(m.device_prefix_len, len(base))
        self.assertEqual(m.host_hit_length, len(seq) - len(base))
        cache.sanity_check()

    @requires_hicache
    @requires(
        lambda cfg: cfg.has_swa and not cfg.has_mamba,
        "SWA-only fixture required to exercise extra pool",
    )
    def test_abandon_attempt_l3_prefetch_io_in_progress(self):
        """_abandon_attempt while a prefetch IO is still in progress; the IO
        thread owns the buffers until it finishes."""

        # SWA prefetch is all-or-nothing over one full sliding window: size the
        # request at sw_pages + 1 pages so prepare_prefetch actually materializes
        # an SWA host transfer.
        sw_pages = (
            self.cfg.sliding_window_size + self.cfg.page_size - 1
        ) // self.cfg.page_size
        num_pages = max(4, sw_pages + 1)
        seq = self._make_seq(1, num_pages)

        storage_dir = self._make_storage_dir()

        self._l3_produce(storage_dir, seq)
        cons, _, _ = self._l3_consumer(storage_dir)
        req_id = CacheRequestHandle("abort-req", 0)

        cc = cons.cache_controller
        kv_pool_available_size_before = cc.mem_pool_host.get_pool(
            PoolName.KV
        ).available_size()
        swa_pool_available_size_before = cc.mem_pool_host.get_pool(
            PoolName.SWA
        ).available_size()
        occupied_before = cons.cache_controller.prefetch_tokens_occupied
        cons.prefetch_from_storage(
            req_id, cons.root_node_handle(), array("q", seq), None, None
        )
        self.assertEqual(
            cons.cache_controller.prefetch_tokens_occupied,
            occupied_before + len(seq),
        )
        self.assertIn(req_id, cons.ongoing_prefetch)

        import threading

        from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
            HybridCacheController,
        )

        original_sidecar = HybridCacheController._page_transfer
        entered = threading.Event()
        gate = threading.Event()
        swa_release_q = cc.extra_host_mem_release_queues.get(PoolName.SWA)

        def _page_transfer_hook(_self, op):
            # Block the worker at the sidecar step until the main thread
            # releases the gate.
            entered.set()
            gate.wait(timeout=10.0)
            # The worker runs the terminate-aware release path itself.
            original_sidecar(_self, op)

        with mock.patch.object(
            HybridCacheController, "_page_transfer", _page_transfer_hook
        ):
            deadline = time.time() + 10.0
            while time.time() < deadline:
                cons.drain_storage_control_queues()
                op = cons.ongoing_prefetch[req_id].operation
                if entered.is_set():
                    break
                time.sleep(0.01)
            else:
                self.fail("prefetch did not reach the sidecar barrier in time")

        op = cons.ongoing_prefetch[req_id].operation
        self.assertFalse(op.pool_transfers_done)
        self.assertEqual(cc.host_mem_release_queue.qsize(), 0)
        self.assertEqual(swa_release_q.qsize(), 0)
        cons.finish(req_id, CacheRequestOutcome.ABORT)
        self.assertEqual(cc.host_mem_release_queue.qsize(), 0)
        self.assertEqual(swa_release_q.qsize(), 0)

        gate.set()

        deadline = time.time() + 10.0
        while time.time() < deadline:
            cons._drain_storage_control_queues_impl(
                n_storage_hit=0,
                n_ack_prefetch=min(1, cc.ack_prefetch_queue.qsize()),
                n_backup=0,
                n_release=0,
                extra_release_counts=None,
                log_metrics=True,
            )
            if swa_release_q.qsize() > 0:
                break
            time.sleep(0.01)
        else:
            self.fail("SWA extra pool was not released after the abort")

        self.assertFalse(op.pool_transfers_done)
        self.assertGreater(cc.host_mem_release_queue.qsize(), 0)
        self.assertGreater(swa_release_q.qsize(), 0)
        self.assertNotIn(req_id, cons.ongoing_prefetch)
        self.assertNotIn(req_id, cons.prefetch_loaded_tokens_by_reqid)
        self.assertEqual(cc.prefetch_tokens_occupied, occupied_before)

        cons.drain_storage_control_queues()  # Drain release queue.
        self.assertEqual(
            cc.mem_pool_host.get_pool(PoolName.KV).available_size(),
            kv_pool_available_size_before,
        )
        self.assertEqual(
            cc.mem_pool_host.get_pool(PoolName.SWA).available_size(),
            swa_pool_available_size_before,
        )
        cons.sanity_check()

    @requires_hicache
    @requires(
        lambda cfg: cfg.has_swa and not cfg.has_mamba,
        "SWA-only fixture required to exercise extra pool",
    )
    def test_abandon_attempt_l3_prefetch_io_done(self):
        """_abandon_attempt after the prefetch IO completed releases the
        buffers."""

        # SWA prefetch is all-or-nothing over one full sliding window: size the
        # request at sw_pages + 1 pages so prepare_prefetch actually materializes
        # an SWA host transfer.
        sw_pages = (
            self.cfg.sliding_window_size + self.cfg.page_size - 1
        ) // self.cfg.page_size
        num_pages = max(4, sw_pages + 1)
        seq = self._make_seq(1, num_pages)

        storage_dir = self._make_storage_dir()

        self._l3_produce(storage_dir, seq)
        cons, _, _ = self._l3_consumer(storage_dir)
        req_id = CacheRequestHandle("abort-req", 0)

        cc = cons.cache_controller
        kv_pool_available_size_before = cc.mem_pool_host.get_pool(
            PoolName.KV
        ).available_size()
        swa_pool_available_size_before = cc.mem_pool_host.get_pool(
            PoolName.SWA
        ).available_size()
        occupied_before = cc.prefetch_tokens_occupied
        cons.prefetch_from_storage(
            req_id, cons.root_node_handle(), array("q", seq), None, None
        )
        self.assertEqual(
            cons.cache_controller.prefetch_tokens_occupied,
            occupied_before + len(seq),
        )
        op = cons.ongoing_prefetch[req_id].operation

        swa_release_q = cc.extra_host_mem_release_queues.get(PoolName.SWA)
        self.assertIsNotNone(swa_release_q)

        # Consume one queued event per iteration to stop in the window between the
        # SWA pool ack and the whole-request ack.
        deadline = time.time() + 10.0
        while time.time() < deadline:
            cons._drain_storage_control_queues_impl(
                n_storage_hit=min(1, cc.prefetch_hit_queue.qsize()),
                n_ack_prefetch=min(1, cc.ack_prefetch_queue.qsize()),
                n_backup=0,
                n_release=0,
                extra_release_counts=None,
                log_metrics=True,
            )
            if op.pool_transfers_done:
                break
            time.sleep(0.01)
        else:
            self.fail("prefetch IO did not complete (pool_transfers_done) in time")

        self.assertIsNotNone(op.host_indices)
        self.assertTrue(op.pool_transfers_done)
        self.assertEqual(cc.host_mem_release_queue.qsize(), 0)
        self.assertEqual(swa_release_q.qsize(), 0)

        cons.finish(req_id, CacheRequestOutcome.ABORT)

        self.assertTrue(op.pool_transfers_done)
        self.assertGreater(swa_release_q.qsize(), 0)
        self.assertGreater(cc.host_mem_release_queue.qsize(), 0)
        self.assertNotIn(req_id, cons.ongoing_prefetch)
        self.assertNotIn(req_id, cons.prefetch_loaded_tokens_by_reqid)
        self.assertEqual(cc.prefetch_tokens_occupied, occupied_before)

        cons.drain_storage_control_queues()  # Drain release queue.
        self.assertEqual(
            cc.mem_pool_host.get_pool(PoolName.KV).available_size(),
            kv_pool_available_size_before,
        )
        self.assertEqual(
            cc.mem_pool_host.get_pool(PoolName.SWA).available_size(),
            swa_pool_available_size_before,
        )

        cons.sanity_check()

    @requires_hicache
    @requires_swa
    def test_buffer_only_swa_tail_only_backups(self):
        """Tail-only backups: SWA reaches storage as the window ending at
        each node, a hit falls back to the last node end whose window is
        stored, and a split makes its point restorable once the parent is
        backed up again."""
        page = self.cfg.page_size
        sw_pages = (self.cfg.sliding_window_size + page - 1) // page
        # Nodes longer than two windows (the SWA component may split a leaf
        # at the window boundary), shorter than the window, and one window.
        node_pages = [2 * sw_pages + 3, max(sw_pages - 1, 1), sw_pages]
        total_pages = sum(node_pages)
        # Each growing insert allocates its whole sequence next to the
        # resident prefix before the duplicate is released.
        if 2 * total_pages * page > self.cfg.kv_size:
            self.skipTest("chain does not fit the device pool")
        storage_dir = self._make_storage_dir()

        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        with envs.SGLANG_ENABLE_HICACHE_SWA_TAIL_ONLY_BACKUP.override(True):
            self._init_buffer_hicache(cache, storage_dir)
        seq = self._make_seq(1, total_pages)
        end_pages = 0
        for pages in node_pages:
            end_pages += pages
            self._insert(cache, allocator, req_to_token_pool, seq[: end_pages * page])

        def chain_pages(key):
            leaf = match_prefix(cache, key).last_device_node
            hashes: list[str] = []
            ends: list[int] = []
            for node in self._path_chain(cache, leaf):
                hashes.extend(cache.tree_core.get_hash_values(node))
                ends.append(len(hashes))
            return leaf, hashes, ends

        def window_pages(ends):
            kept = set()
            for end in ends:
                kept.update(range(max(0, end - sw_pages), end))
            return kept

        def restorable(prefix, kept):
            """Longest prefix of ``prefix`` pages whose window is stored."""
            return next(
                (
                    length
                    for length in range(prefix, 0, -1)
                    if all(p in kept for p in range(max(0, length - sw_pages), length))
                ),
                0,
            )

        leaf, page_hashes, node_ends = chain_pages(seq)
        self.assertEqual(len(page_hashes), total_pages)
        controller = cache.cache_controller
        with mock.patch.object(
            controller, "write_storage", wraps=controller.write_storage
        ) as write_storage:
            self._buffer_backup_and_wait(cache, leaf)

        kept = window_pages(node_ends)
        self.assertLess(len(kept), total_pages)
        backend = controller.storage_backend
        swa_page_size = controller.mem_pool_host.entry_map[
            PoolName.SWA
        ].host_pool.page_size

        def stored(pool, key):
            return os.path.exists(
                os.path.join(
                    backend.file_path, backend._get_component_key(key, pool) + ".bin"
                )
            )

        swa_beliefs = cache.storage_existence_cache.pool(PoolName.SWA)
        for i, key in enumerate(page_hashes):
            self.assertTrue(stored(PoolName.KV, key), f"KV page {i}")
            self.assertEqual(stored(PoolName.SWA, key), i in kept, f"SWA page {i}")
            self.assertEqual(swa_beliefs.contains(key), i in kept, f"SWA belief {i}")
        # Each SWA write staged exactly the rows of the keys it stored.
        written: list[str] = []
        for call in write_storage.call_args_list:
            for transfer in call.kwargs.get("extra_pools") or ():
                if transfer.name == PoolName.SWA:
                    self.assertEqual(
                        transfer.host_indices.numel(),
                        len(transfer.keys) * swa_page_size,
                    )
                    written.extend(transfer.keys)
        self.assertEqual(sorted(written), sorted(page_hashes[i] for i in kept))

        # A hit's usable prefix is the last node end whose window is stored.
        swa_query = [
            PoolTransfer(
                name=PoolName.SWA,
                keys=["_"] * sw_pages,
                hit_policy=PoolHitPolicy.TRAILING_PAGES,
            )
        ]
        for prefix in range(1, total_pages + 1):
            self.assertEqual(
                self._storage_exists_count(cache, page_hashes[:prefix], swa_query),
                restorable(prefix, kept),
                f"prefix {prefix}",
            )

        # The whole chain is still served end to end from the sparse store.
        cons, _, _ = self._build_buffer_hicache_fixture(storage_dir)
        handle = CacheRequestHandle("tail-only-req", 0)
        cons.prefetch_from_storage(
            handle, cons.root_node_handle(), array("q", seq), None, None
        )
        self._run_prefetch_to_completion(cons, handle)
        self.assertEqual(
            match_prefix(cons, seq).device_prefix_len,
            len(seq),
        )

        # A partial match inside the first node splits it; the parent's next
        # backup stores the window ending at the split, so a hit there is
        # served exactly from storage.
        split = max(
            (
                p
                for p in range(1, node_ends[0])
                if p not in node_ends and restorable(p, kept) < p
            ),
            default=None,
        )
        if split is None:
            self.skipTest("the first node has no unrestorable interior page")
        branch = seq[: split * page] + self._make_seq(10_000, 1)
        self._insert(cache, allocator, req_to_token_pool, branch)
        branch_leaf, branch_hashes, branch_ends = chain_pages(branch)
        self.assertEqual(branch_hashes[:split], page_hashes[:split])
        self.assertIn(split, branch_ends)
        self._buffer_backup_and_wait(cache, branch_leaf)
        for i in range(max(0, split - sw_pages), split):
            self.assertTrue(stored(PoolName.SWA, page_hashes[i]), f"split page {i}")
        self.assertEqual(
            self._storage_exists_count(cache, page_hashes[:split], swa_query), split
        )
        cache.sanity_check()
        cons.sanity_check()

    def _storage_hit_after_cold_sibling(
        self, storage_dir, shared, tail_pages, unpublished
    ) -> int:
        """A stored prompt, then two cold engines whose prompts leave it at
        ``shared``: the first recomputes and stores its own prompt, and the
        second's storage hit is returned. The first finishes in its prefill
        step, or, ``unpublished``, keeps its chunks private until it completes."""
        self._produce_buffer_l3(
            storage_dir, shared + self._make_seq(20_000, tail_pages)
        )

        cons, cons_alloc, cons_rtp = self._build_buffer_hicache_fixture(storage_dir)
        cons.tree_core.write_through_threshold = 1
        prompt = shared + self._make_seq(30_000, tail_pages)
        req, _ = self._make_inflight_req(
            cons, cons_alloc, cons_rtp, prompt, allocated=True
        )
        handle = CacheRequestHandle(req.rid, 0)
        cons.prefetch_from_storage(
            handle, cons.root_node_handle(), array("q", prompt), None, None
        )
        self._run_prefetch_to_completion(cons, handle)
        # Storage holds the shared Full KV, but no window ends inside it.
        self.assertFalse(cons.buffer_pipeline.has_staged(handle))
        match = cons.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", prompt)), req=req)
        )
        self.assertEqual(match.device_prefix_len, 0)
        req.swa_branching_seqlen = match.swa_branching_seqlen
        # The branch ends a node at ``shared``; the whole prompt is cached either way.
        if unpublished:
            cons.advance_unpublished_req(req)
        finish_req(cons, req, len(prompt))
        self.assertEqual(match_prefix(cons, prompt).device_prefix_len, len(prompt))
        self._drain_buffer_writes(cons)
        cons.sanity_check()

        late, _, _ = self._build_buffer_hicache_fixture(storage_dir)
        late_prompt = shared + self._make_seq(40_000, tail_pages)
        late_handle = CacheRequestHandle("late", 0)
        late.prefetch_from_storage(
            late_handle, late.root_node_handle(), array("q", late_prompt), None, None
        )
        self._run_prefetch_to_completion(late, late_handle)
        late.sanity_check()
        return match_prefix(late, late_prompt).device_prefix_len

    @requires_hicache
    @requires_swa
    def test_buffer_only_storage_swa_gap_stores_missing_window(self):
        """A prompt leaving a stored prompt mid-node finds its Full KV in
        storage with no SWA window at that point. The engine that recomputes
        it stores the window, so the next such prompt restores the shared prefix."""
        page = self.cfg.page_size
        sw_pages = (self.cfg.sliding_window_size + page - 1) // page
        shared_pages = 2 * sw_pages
        # Longer than two windows, so no stored window reaches the shared end.
        tail_pages = 2 * sw_pages + 2
        if 2 * (shared_pages + tail_pages) * page > self.cfg.kv_size:
            self.skipTest("prompts do not fit the device pool")
        shared = self._make_seq(1, shared_pages)

        for unpublished in (False, True):
            with (
                self.subTest(unpublished=unpublished),
                envs.SGLANG_ENABLE_HICACHE_SWA_TAIL_ONLY_BACKUP.override(True),
            ):
                hit = self._storage_hit_after_cold_sibling(
                    self._make_storage_dir(), shared, tail_pages, unpublished
                )
                self.assertEqual(hit, len(shared))

    @requires_hicache
    @requires_swa
    def test_buffer_only_unpublished_windows_wait_for_publication(self):
        page = self.cfg.page_size
        sw_pages = (self.cfg.sliding_window_size + page - 1) // page
        wp = sw_pages * page
        prompt_pages = 7 * sw_pages
        if 2 * prompt_pages * page > self.cfg.kv_size:
            self.skipTest("prompt does not fit the device pool")
        interval = 2 * wp
        storage_dir = self._make_storage_dir()
        cache, allocator, req_to_token_pool = self._build_buffer_hicache_fixture(
            storage_dir
        )
        cache.tree_core.write_through_threshold = 1
        prompt = self._make_seq(1, prompt_pages)
        with (
            envs.SGLANG_ENABLE_HICACHE_SWA_TAIL_ONLY_BACKUP.override(True),
            envs.SGLANG_SWA_L1_CHECKPOINT_INTERVAL.override(interval),
        ):
            req, _ = self._make_inflight_req(
                cache, allocator, req_to_token_pool, prompt, allocated=True
            )
            req.extend_end = 5 * wp
            cache.advance_unpublished_req(req)
            self.assertEqual(req.kv.cache_protected_len, 0)
            self.assertTrue(any(req.kv.retained_windows.values()))
            self.assertEqual(match_prefix(cache, prompt).device_prefix_len, 0)
            self.assertFalse(cache.buffer_pipeline.pending_write_queue)
            self.assertFalse(cache.buffer_pipeline.inflight_backup_pools)
            req.extend_end = len(prompt)
            finish_req(cache, req, len(prompt))
            self._drain_buffer_writes(cache)
            cache.sanity_check()

            cold, _, _ = self._build_buffer_hicache_fixture(storage_dir)
            forked = prompt[: interval + wp // 2] + self._make_seq(90_000, 1)
            handle = CacheRequestHandle("cold", 0)
            cold.prefetch_from_storage(
                handle, cold.root_node_handle(), array("q", forked), None, None
            )
            self._run_prefetch_to_completion(cold, handle)
            cold.sanity_check()
            self.assertGreaterEqual(
                match_prefix(cold, forked).device_prefix_len, interval
            )

    def _l1_only_points_run(
        self,
        *,
        unpublished: bool = False,
        grid: bool = True,
        yield_pages: int = 0,
        l3_interval: int | None = None,
        fork_point: int = 1,
        chunk_steps: int = 0,
        hint: int | None = None,
    ):
        """Publish a prompt with grid interior points through tail-only L3
        backups; return (SWA keys stored, cold full-prompt hit, cold fork hit,
        interval)."""
        page = self.cfg.page_size
        sw_pages = (self.cfg.sliding_window_size + page - 1) // page
        wp = sw_pages * page
        prompt_pages = 7 * sw_pages
        if 2 * prompt_pages * page > self.cfg.kv_size:
            self.skipTest("prompt does not fit the device pool")
        interval = 2 * wp
        storage_dir = self._make_storage_dir()
        prompt = self._make_seq(1, prompt_pages)
        with (
            envs.SGLANG_ENABLE_HICACHE_SWA_TAIL_ONLY_BACKUP.override(True),
            envs.SGLANG_SWA_L3_CHECKPOINT_INTERVAL.override(l3_interval),
            envs.SGLANG_SWA_L1_CHECKPOINT_INTERVAL.override(interval if grid else 0),
        ):
            cache, allocator, req_to_token_pool = self._build_buffer_hicache_fixture(
                storage_dir
            )
            cache.tree_core.write_through_threshold = 1
            req, _ = self._make_inflight_req(
                cache, allocator, req_to_token_pool, prompt, allocated=True
            )
            req.swa_checkpoint_hint = hint
            if unpublished:
                req.extend_end = 5 * wp
                cache.advance_unpublished_req(req)
            if chunk_steps:
                stride = chunk_steps * interval
                for chunk_end in range(stride, len(prompt), stride):
                    req.extend_end = chunk_end
                    checkpoint_kv_cache(req, cache)
            if yield_pages:
                req.extend_end = interval + yield_pages * page
                with cache.keeping_checkpoint_window():
                    checkpoint_kv_cache(req, cache)
            req.extend_end = len(prompt)
            finish_req(cache, req, len(prompt))
            self._drain_buffer_writes(cache)
            cache.sanity_check()
            swa_pools = [
                cache.components[slot].pool_name for slot in cache.window_slots()
            ]
            stored = sum(
                len(cache.storage_existence_cache.pool(pool)._entries)
                for pool in swa_pools
            )

            def cold_hit(seq):
                cold, _, _ = self._build_buffer_hicache_fixture(storage_dir)
                handle = CacheRequestHandle("cold", 0)
                cold.prefetch_from_storage(
                    handle, cold.root_node_handle(), array("q", seq), None, None
                )
                self._run_prefetch_to_completion(cold, handle)
                cold.sanity_check()
                return match_prefix(cold, seq).device_prefix_len

            full = cold_hit(prompt)
            fork_at = hint or fork_point * interval + yield_pages * page
            forked = prompt[: fork_at + wp // 2] + self._make_seq(90_000, 1)
            self.assertGreaterEqual(
                match_prefix(cache, forked).device_prefix_len, fork_at
            )
            fork = cold_hit(forked)
        # The three fixtures are throwaway: run their cleanups now so a long
        # matrix of runs fits a small GPU instead of pinning every fixture
        # until the test method ends.
        self.doCleanups()
        return stored, full, fork, interval, len(prompt)

    @requires_hicache
    def test_buffer_only_l1_only_interior_points_write_no_swa_window(self):
        if not self.cfg.has_swa:
            self.skipTest("needs a sliding window")
        for unpublished in (False, True):
            with self.subTest(unpublished=unpublished):
                base_stored, base_full, base_fork, interval, n = (
                    self._l1_only_points_run(unpublished=unpublished)
                )
                l1_stored, l1_full, l1_fork, _, _ = self._l1_only_points_run(
                    l3_interval=0, unpublished=unpublished
                )
                self.assertLess(l1_stored, base_stored)
                self.assertEqual(l1_full, base_full)
                self.assertGreaterEqual(base_fork, interval)
                self.assertLess(l1_fork, interval)
        page = self.cfg.page_size
        sw_pages = (self.cfg.sliding_window_size + page - 1) // page
        yield_pages = max(1, sw_pages // 2)
        _, kept_full, kept_fork, interval, _ = self._l1_only_points_run(
            yield_pages=yield_pages, l3_interval=4 * sw_pages * page
        )
        self.assertEqual(kept_full, base_full)
        self.assertGreaterEqual(kept_fork, interval + yield_pages * page)

    @requires_hicache
    def test_buffer_only_keeping_checkpoint_window_backs_up_preceding_l1_only_point(
        self,
    ):
        """Yielding less than one sliding window past a device-only interior
        point under keeping_checkpoint_window() must also back up the SWA pages
        before that point so cold restore reaches the yield point."""
        if not self.cfg.has_swa:
            self.skipTest("needs a sliding window")
        page = self.cfg.page_size
        sw_pages = (self.cfg.sliding_window_size + page - 1) // page
        if sw_pages < 2:
            self.skipTest("needs sliding window >= 2 pages for sub-window yield")
        wp = sw_pages * page
        prompt_pages = 7 * sw_pages
        if 2 * prompt_pages * page > self.cfg.kv_size:
            self.skipTest("prompt does not fit the device pool")
        interval = 2 * wp
        yield_end = interval + (sw_pages // 2) * page
        prompt = self._make_seq(1, prompt_pages)
        for prior_backed_up in (False, True):
            with self.subTest(prior_backed_up=prior_backed_up):
                storage_dir = self._make_storage_dir()
                with (
                    envs.SGLANG_ENABLE_HICACHE_SWA_TAIL_ONLY_BACKUP.override(True),
                    envs.SGLANG_SWA_L3_CHECKPOINT_INTERVAL.override(2 * interval),
                    envs.SGLANG_SWA_L1_CHECKPOINT_INTERVAL.override(
                        0 if prior_backed_up else interval
                    ),
                ):
                    cache, allocator, req_to_token_pool = (
                        self._build_buffer_hicache_fixture(storage_dir)
                    )
                    cache.tree_core.write_through_threshold = 1
                    req, _ = self._make_inflight_req(
                        cache, allocator, req_to_token_pool, prompt, allocated=True
                    )
                    if prior_backed_up:
                        # Prior mid-prompt chunk checkpoint backed up P Full-only.
                        req.extend_end = interval
                        checkpoint_kv_cache(req, cache)
                        self._drain_buffer_writes(cache)
                    else:
                        req.extend_end = interval + page
                        cache.advance_unpublished_req(req)
                    # Yield < 1 sliding window past P under keeping_checkpoint_window().
                    req.extend_end = yield_end
                    with cache.keeping_checkpoint_window():
                        checkpoint_kv_cache(req, cache)
                    self._drain_buffer_writes(cache)
                    cache.sanity_check()

                    cold, _, _ = self._build_buffer_hicache_fixture(storage_dir)
                    handle = CacheRequestHandle("cold", 0)
                    cold.prefetch_from_storage(
                        handle,
                        cold.root_node_handle(),
                        array("q", prompt[:yield_end]),
                        None,
                        None,
                    )
                    self._run_prefetch_to_completion(cold, handle)
                    cold.sanity_check()
                    self.assertEqual(
                        match_prefix(cold, prompt[:yield_end]).device_prefix_len,
                        yield_end,
                    )

    @requires_hicache
    def test_buffer_only_keeping_checkpoint_window_sub_page_yield(self):
        """When another request already published the prompt with L1-only
        interior points, a yield less than one page past an interior point
        inserts only in the interior-point loop; keeping_checkpoint_window()
        must still unmark and back up that point's SWA window."""
        if not self.cfg.has_swa:
            self.skipTest("needs a sliding window")
        page = self.cfg.page_size
        if page < 2:
            self.skipTest("needs page_size >= 2 for sub-page yield")
        sw_pages = (self.cfg.sliding_window_size + page - 1) // page
        wp = sw_pages * page
        prompt_pages = 7 * sw_pages
        if 3 * prompt_pages * page > self.cfg.kv_size:
            self.skipTest("prompt does not fit two requests in the device pool")
        interval = 2 * wp
        point = 2 * interval
        yield_end = point + page // 2
        prompt = self._make_seq(1, prompt_pages)
        storage_dir = self._make_storage_dir()
        with (
            envs.SGLANG_ENABLE_HICACHE_SWA_TAIL_ONLY_BACKUP.override(True),
            envs.SGLANG_SWA_L3_CHECKPOINT_INTERVAL.override(0),
            envs.SGLANG_SWA_L1_CHECKPOINT_INTERVAL.override(interval),
        ):
            cache, allocator, req_to_token_pool = self._build_buffer_hicache_fixture(
                storage_dir
            )
            cache.tree_core.write_through_threshold = 1
            # Request A publishes the full prompt, marking interior points L1-only.
            req_a, _ = self._make_inflight_req(
                cache, allocator, req_to_token_pool, prompt, allocated=True
            )
            req_a.extend_end = len(prompt)
            finish_req(cache, req_a, len(prompt))
            self._drain_buffer_writes(cache)
            marked_before = len(cache._l1_only_nodes)
            self.assertGreaterEqual(marked_before, 2)

            # Request B yields < 1 page past `point` under keeping_checkpoint_window().
            req_b, _ = self._make_inflight_req(
                cache, allocator, req_to_token_pool, prompt, allocated=True
            )
            req_b.extend_end = yield_end
            with cache.keeping_checkpoint_window():
                checkpoint_kv_cache(req_b, cache)
            self._drain_buffer_writes(cache)
            cache.sanity_check()
            self.assertEqual(len(cache._l1_only_nodes), marked_before - 1)

            cold, _, _ = self._build_buffer_hicache_fixture(storage_dir)
            handle = CacheRequestHandle("cold", 0)
            fork = prompt[: point + page] + self._make_seq(90_000, 1)
            cold.prefetch_from_storage(
                handle, cold.root_node_handle(), array("q", fork), None, None
            )
            self._run_prefetch_to_completion(cold, handle)
            cold.sanity_check()
            self.assertGreaterEqual(match_prefix(cold, fork).device_prefix_len, point)

    @requires_hicache
    @requires_swa
    def test_buffer_only_swa_l3_checkpoint_interval(self):
        chunks = dict(grid=False, chunk_steps=1)
        base, full, fork, step, _ = self._l1_only_points_run(**chunks)
        self.assertGreaterEqual(fork, step)
        self.assertEqual(
            self._l1_only_points_run(l3_interval=0, **chunks)[:3],
            (base, full, fork),
        )
        for options in (chunks, dict(chunk_steps=2), dict(unpublished=True)):
            with self.subTest(**options):
                stored, restored, hit, _, _ = self._l1_only_points_run(
                    **options, l3_interval=2 * step, fork_point=3
                )
                self.assertLess(stored, base)
                self.assertEqual(restored, full)
                self.assertGreaterEqual(hit, 2 * step)
                self.assertLess(hit, 3 * step)
        for invalid in (-1, step + self.cfg.page_size):
            with self.assertRaisesRegex(
                ValueError, "SGLANG_SWA_L3_CHECKPOINT_INTERVAL"
            ):
                self._l1_only_points_run(l3_interval=invalid)

    @requires_hicache
    @requires_swa
    def test_buffer_only_hinted_window_reaches_l3(self):
        page = self.cfg.page_size
        wp = (self.cfg.sliding_window_size + page - 1) // page * page
        for point in (3 * wp, 4 * wp + page):
            for l3_interval in (None, 0, 64 * wp):
                for options in (
                    dict(grid=False),
                    dict(grid=True),
                    dict(grid=False, unpublished=True),
                    dict(grid=True, unpublished=True),
                ):
                    with self.subTest(point=point, l3=l3_interval, **options):
                        _, full, fork, _, n = self._l1_only_points_run(
                            hint=point, l3_interval=l3_interval, **options
                        )
                        self.assertEqual(full, n)
                        self.assertGreaterEqual(fork, point)
                        if not options["grid"]:
                            self.assertEqual(fork, point)

    @requires_hicache
    @requires_swa
    def test_buffer_only_unpublished_windows_unaligned_prompt_reaches_l3(self):
        page = self.cfg.page_size
        if page == 1:
            self.skipTest("needs a partial last page")
        sw_pages = (self.cfg.sliding_window_size + page - 1) // page
        wp = sw_pages * page
        interval = 2 * wp
        aligned = 2 * interval
        if 2 * (aligned + page) > self.cfg.kv_size:
            self.skipTest("prompt does not fit the device pool")
        storage_dir = self._make_storage_dir()
        cache, allocator, req_to_token_pool = self._build_buffer_hicache_fixture(
            storage_dir
        )
        cache.tree_core.write_through_threshold = 1
        prompt = self._make_seq(1, aligned // page) + [90_001]
        with (
            envs.SGLANG_ENABLE_HICACHE_SWA_TAIL_ONLY_BACKUP.override(True),
            envs.SGLANG_SWA_L1_CHECKPOINT_INTERVAL.override(interval),
        ):
            req, _ = self._make_inflight_req(
                cache, allocator, req_to_token_pool, prompt, allocated=True
            )
            req.extend_end = len(prompt)
            cache.advance_unpublished_req(req)
            finish_req(cache, req, len(prompt))
            self._drain_buffer_writes(cache)
            cache.sanity_check()

            cold, _, _ = self._build_buffer_hicache_fixture(storage_dir)
            handle = CacheRequestHandle("cold", 0)
            cold.prefetch_from_storage(
                handle, cold.root_node_handle(), array("q", prompt), None, None
            )
            self._run_prefetch_to_completion(cold, handle)
            cold.sanity_check()
            self.assertEqual(match_prefix(cold, prompt).device_prefix_len, aligned)

    @requires_hicache
    def test_buffer_only_write_path_roundtrip(self):
        """Write path end to end: admission -> D2H staging -> storage write
        -> free. Staging and locks fully released, pages stored under every
        pool namespace, beliefs registered, re-hits skipped."""
        storage_dir = self._make_storage_dir()

        cache, allocator, req_to_token_pool = self._build_buffer_hicache_fixture(
            storage_dir
        )
        avail0 = self._host_avail_sizes(cache)

        seq_a = self._make_seq(1, 2)
        seq_ab = seq_a + self._make_seq(500, 2)
        self._insert(cache, allocator, req_to_token_pool, seq_a)
        self._insert(cache, allocator, req_to_token_pool, seq_ab)
        leaf = match_prefix(cache, seq_ab).last_device_node
        chain = self._path_chain(cache, leaf)

        pipeline = cache.buffer_pipeline
        controller = cache.cache_controller
        write_backup(cache, leaf)
        intents = list(pipeline.pending_write_queue)
        node_ids = sorted({intent.snapshot.node_id for intent in intents})
        self.assertGreaterEqual(len(node_ids), 2)
        self.assertEqual(
            pipeline.inflight_backup_pools[leaf],
            {intent.pool for intent in intents if intent.snapshot.node_id == leaf},
        )

        device_allocators = [allocator]
        if self.cfg.has_swa:
            device_allocators.extend(
                [allocator.full_attn_allocator, allocator.swa_attn_allocator]
            )
        # A deferred D2H batch must not allocate or free L1 slots before submit.
        with ExitStack() as guards:
            for device_allocator in device_allocators:
                for method in (
                    "alloc",
                    "alloc_extend",
                    "alloc_decode",
                    "free",
                    "free_segment",
                    "free_page_ids",
                ):
                    if hasattr(device_allocator, method):
                        guards.enter_context(
                            mock.patch.object(
                                device_allocator,
                                method,
                                side_effect=AssertionError(
                                    "L1 mutation during backup preparation"
                                ),
                            )
                        )
            pipeline.flush_pending_writes()
        self.assertFalse(pipeline.pending_write_queue)
        self.assertFalse(controller.write_queue)
        self.assertEqual(len(controller.ack_write_queue), 1)
        ack = controller.ack_write_queue[0]
        self.assertEqual(len(ack.node_ids), len(intents))
        self.assertEqual(list(ack.node_ids), list(pipeline.ongoing_write_through))
        self.assertEqual(
            sorted(
                {
                    entry.intent.snapshot.node_id
                    for entry in pipeline.ongoing_write_through.values()
                }
            ),
            node_ids,
        )
        staged_avail = self._host_avail_sizes(cache)
        self.assertNotEqual(staged_avail, avail0)

        # GPU completion alone must not release any entry's device lock.
        ack.finish_event.synchronize()
        for node_id in node_ids:
            self.assertGreater(
                node_device_lock_ref(cache, node_id, ComponentType.FULL), 0
            )
        cache.writing_check(finish_count=1)
        self.assertFalse(pipeline.ongoing_write_through)
        self.assertEqual(len(pipeline.ongoing_backup), len(intents))
        for node_id in node_ids:
            self.assertEqual(
                node_device_lock_ref(cache, node_id, ComponentType.FULL), 0
            )
        # Each storage write still owns its staging until its separate ACK.
        self.assertEqual(self._host_avail_sizes(cache), staged_avail)
        self._pump_hicache_until(
            cache,
            lambda: (
                not pipeline.inflight_backup_node_ids and not pipeline.ongoing_backup
            ),
            "merged buffer backup did not drain every storage write",
        )
        self.assertFalse(cache.tree_core.is_backuped(leaf))
        self.assertEqual(node_device_lock_ref(cache, leaf, ComponentType.FULL), 0)
        self.assertEqual(self._host_avail_sizes(cache), avail0)
        self.assertEqual(cache.buffer_pipeline.write_backlog_tokens_, 0)
        page_hashes = self._all_page_hashes(cache, leaf)
        self.assertEqual(
            self._storage_exists_count(
                cache,
                page_hashes,
                aux_storage_key_transfers(cache, leaf),
            ),
            len(page_hashes),
        )
        for n in chain:
            self.assertTrue(
                cache.storage_existence_cache.pool(PoolName.KV).contains_all(
                    cache.tree_core.get_hash_values(n)
                )
            )
            for transfer in aux_storage_key_transfers(cache, n) or ():
                self.assertTrue(
                    cache.storage_existence_cache.pool(transfer.name).contains_all(
                        transfer.keys
                    )
                )
        write_backup(cache, leaf)
        self.assertNotIn(leaf, cache.buffer_pipeline.inflight_backup_node_ids)

        if self.cfg.has_swa:
            # Only the SWA window dropped: the next insert queues the SWA pool
            # alone. A private SWA arena's write proceeds even with FULL staging
            # at the live cap (shared or anchor-aliased layouts keep the gate).
            swa_transfer = aux_storage_key_transfers(cache, leaf)[0]
            cache.storage_existence_cache.pool(PoolName.SWA).invalidate_beyond(
                swa_transfer.keys, keep_pages=0
            )
            host_group = controller.mem_pool_host
            private_swa = (
                pipeline._shared_host_domain() is None
                and host_group.entry_map[PoolName.SWA].host_pool
                is not host_group.anchor_entry.host_pool
            )
            staged_before = pipeline.write_staged_tokens_
            if private_swa:
                pipeline.write_staged_tokens_ = host_group.size
            with (
                mock.patch.object(controller, "write", wraps=controller.write) as stage,
                mock.patch.object(
                    controller, "write_storage", wraps=controller.write_storage
                ) as write_storage,
                mock.patch.object(
                    controller, "page_set_func", wraps=controller.page_set_func
                ) as write_full,
                mock.patch.object(
                    pipeline, "_write_intents", wraps=pipeline._write_intents
                ) as admissions,
            ):
                # The fixture parks the stock trigger; arm it here.
                cache.write_through_threshold = 1
                self._insert(cache, allocator, req_to_token_pool, seq_ab)
                self.assertEqual(
                    [
                        (i.snapshot.node_id, i.pool)
                        for i in pipeline.pending_write_queue
                    ],
                    [(leaf, PoolName.SWA)],
                )
                self.assertEqual(admissions.call_count, len(node_ids))
                self.assertTrue(cache.buffer_backup_pending(leaf))
                self._pump_hicache_until(
                    cache,
                    lambda: (
                        not pipeline.inflight_backup_node_ids
                        and not pipeline.ongoing_backup
                    ),
                    "selective buffer backup did not drain",
                )
            self.assertFalse(cache.buffer_backup_pending(leaf))
            if private_swa:
                pipeline.write_staged_tokens_ -= host_group.size - staged_before
            self.assertTrue(stage.called)
            self.assertTrue(
                all(call.args[0].numel() == 0 for call in stage.call_args_list)
            )
            # SWA writes carry no KV page; the window's keys ride the transfer.
            self.assertTrue(write_storage.called)
            snapshot = cache.tree_core.snapshot_buffer_backup(
                leaf, cache.hicache_storage_pass_prefix_keys
            )
            for call in write_storage.call_args_list:
                host_indices, _, hash_value, prefix_keys = call.args[:4]
                self.assertEqual(host_indices.numel(), 0)
                self.assertEqual(hash_value, [])
                transfers = call.kwargs["extra_pools"]
                self.assertEqual(
                    [t.name for t in transfers if t.indices_from_pool is None],
                    [PoolName.SWA],
                )
                self.assertEqual(prefix_keys, snapshot.prefix_keys)
            write_full.assert_not_called()
            self.assertTrue(
                cache.storage_existence_cache.pool(PoolName.SWA).contains_all(
                    swa_transfer.keys
                )
            )
            self.assertEqual(self._host_avail_sizes(cache), avail0)
        cache.sanity_check()

    @requires_hicache
    def test_buffer_only_reattach_backs_up_to_the_new_backend(self):
        cache, allocator, req_to_token_pool = self._build_buffer_hicache_fixture(
            self._make_storage_dir()
        )
        seq = self._make_seq(1, 2)
        self._insert(cache, allocator, req_to_token_pool, seq)
        leaf = match_prefix(cache, seq).last_device_node
        self._buffer_backup_and_wait(cache, leaf)

        detached, message = cache.detach_storage_backend()
        self.assertTrue(detached, message)
        with envs.SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR.override(
            self._make_storage_dir()
        ):
            attached, message = cache.attach_storage_backend("file")
        self.assertTrue(attached, message)

        page_hashes = self._all_page_hashes(cache, leaf)
        transfers = aux_storage_key_transfers(cache, leaf)
        self.assertEqual(self._storage_exists_count(cache, page_hashes, transfers), 0)
        self._buffer_backup_and_wait(cache, leaf)
        self.assertEqual(
            self._storage_exists_count(cache, page_hashes, transfers),
            len(page_hashes),
        )
        cache.sanity_check()

    @requires_hicache
    def test_buffer_only_split_intent_writes_every_piece(self):
        storage_dir = self._make_storage_dir()
        cache, allocator, req_to_token_pool = self._build_buffer_hicache_fixture(
            storage_dir
        )
        pipeline = cache.buffer_pipeline
        ps = self.cfg.page_size

        seq = self._buffer_swa_seq(min_pages=4)
        self._insert(cache, allocator, req_to_token_pool, seq)
        leaf = match_prefix(cache, seq).last_device_node
        chain = self._path_chain(cache, leaf)
        span_hashes = [h for n in chain for h in cache.tree_core.get_hash_values(n)]
        aux_keys = aux_storage_key_transfers(cache, leaf)
        write_backup(cache, leaf)
        expected_keys = [
            (i.pool, key) for i in pipeline.pending_write_queue for key in i.keys
        ]
        # SWA may already have split the leaf at its window boundary.
        end = len(seq)
        for node in reversed(chain):
            node_len = node_key_length(cache, node)
            if node_len >= 3 * ps:
                break
            end -= node_len
        else:
            self.fail("no node of three pages to split")
        for offset in (1, 2):
            split_at = end - node_len + offset * ps
            self._insert(
                cache,
                allocator,
                req_to_token_pool,
                seq[:split_at] + self._make_seq(9000, 2),
            )
            self.assertEqual(node_key_length(cache, node), end - split_at)
            write_backup(cache, node_parent(cache, node))

        pipeline._refresh_pending_backup_intents()
        kv_order = [
            intent.snapshot.node_id
            for intent in pipeline.pending_write_queue
            if intent.pool == PoolName.KV
        ]
        self.assertEqual(kv_order, self._path_chain(cache, leaf))
        self.assertCountEqual(
            [(i.pool, key) for i in pipeline.pending_write_queue for key in i.keys],
            expected_keys,
        )
        self.assertEqual(pipeline.write_backlog_tokens_, len(seq))
        self._drain_buffer_writes(cache)
        self.assertEqual(
            self._storage_exists_count(cache, span_hashes, aux_keys), len(span_hashes)
        )
        cache.sanity_check()

    def test_buffer_only_child_of_a_split_in_flight_node_is_written(self):
        storage_dir = self._make_storage_dir()
        cache, allocator, req_to_token_pool = self._build_buffer_hicache_fixture(
            storage_dir
        )
        pipeline = cache.buffer_pipeline
        controller = cache.cache_controller
        ps = self.cfg.page_size

        seq = self._buffer_swa_seq(min_pages=4)
        self._insert(cache, allocator, req_to_token_pool, seq)
        leaf = match_prefix(cache, seq).last_device_node
        chain = self._path_chain(cache, leaf)
        write_backup(cache, leaf)
        pipeline.flush_pending_writes()
        for ack in controller.ack_write_queue:
            ack.finish_event.synchronize()
        # D2H done: the chain's storage writes are submitted, their acks not drained.
        cache.writing_check(finish_count=len(controller.ack_write_queue))
        self.assertTrue(pipeline.ongoing_backup)

        end = len(seq)
        for node in reversed(chain):
            node_len = node_key_length(cache, node)
            if node_len >= 2 * ps:
                break
            end -= node_len
        else:
            self.fail("no node of two pages to split")
        child_seq = seq[: end - node_len + ps] + self._make_seq(9000, 2)
        self._insert(cache, allocator, req_to_token_pool, child_seq)
        child = match_prefix(cache, child_seq).last_device_node
        # The split head is a new node; its pages ride the original node's write.
        self.assertNotIn(node_parent(cache, child), chain)

        write_backup(cache, child)
        self.assertIn(child, pipeline.inflight_backup_node_ids)
        self._drain_buffer_writes(cache)
        child_hashes = self._all_page_hashes(cache, child)
        self.assertEqual(
            self._storage_exists_count(
                cache, child_hashes, aux_storage_key_transfers(cache, child)
            ),
            len(child_hashes),
        )
        cache.sanity_check()

    @requires(
        lambda cfg: cfg.components == (ComponentType.FULL,),
        "only FULL-only caches split the leaf at the prompt",
    )
    def test_buffer_only_finish_writes_prompt_and_output(self):
        storage_dir = self._make_storage_dir()
        cache, allocator, req_to_token_pool = self._build_buffer_hicache_fixture(
            storage_dir
        )
        cache.tree_core.write_through_threshold = 1  # the write_through trigger

        prompt = self._make_seq(1, 6)
        output = self._make_seq(3000, 4)
        req, _ = self._make_inflight_req(
            cache, allocator, req_to_token_pool, prompt, output, allocated=True
        )
        kv_len = req.extend_end
        finish_req(cache, req, kv_len)

        leaf = match_prefix(cache, prompt + output).last_device_node
        chain = self._path_chain(cache, leaf)
        self.assertEqual(
            [node_key_length(cache, n) for n in chain], [len(prompt), len(output)]
        )
        self._drain_buffer_writes(cache)
        hashes = [h for n in chain for h in cache.tree_core.get_hash_values(n)]
        self.assertEqual(self._storage_exists_count(cache, hashes), len(hashes))
        cache.sanity_check()

    @requires_hicache
    def test_buffer_only_writes_component_pools_independently(self):
        """A component's own pool is written, believed and re-written independently
        of the KV pool."""
        storage_dir = self._make_storage_dir()

        # Component buffer-mode hooks are Python-core only.
        cache, allocator, req_to_token_pool = build_fixture(
            self.cfg,
            component_registry_override={
                FAMILY_OF[ComponentType.FULL]: ExtraPoolFullComponent
            },
            tree_core_backend="python",
        )
        self._init_buffer_hicache(cache, storage_dir)
        extra = ExtraPoolFullComponent.EXTRA_POOL
        controller = cache.cache_controller
        self.assertIn(extra, controller.mem_pool_host.entry_map)
        avail0 = self._host_avail_sizes(cache)

        seq = self._buffer_swa_seq()
        self._insert(cache, allocator, req_to_token_pool, seq)
        leaf = match_prefix(cache, seq).last_device_node
        chain = self._path_chain(cache, leaf)
        pipeline = cache.buffer_pipeline
        expected_intents = []
        expected_backlog = 0
        for node_id in chain:
            snapshot = cache.tree_core.snapshot_buffer_backup(
                node_id, cache.hicache_storage_pass_prefix_keys
            )
            expected_backlog += len(snapshot.key)
            expected_intents.extend(
                (node_id, pool) for pool, _ in pipeline._write_intents(snapshot)
            )
        pipeline.write_backlog_cap = expected_backlog
        if self.cfg.has_swa:
            self.assertEqual(
                {pool for node_id, pool in expected_intents if node_id == leaf},
                {PoolName.KV, PoolName.DRAFT, PoolName.SWA},
            )
        self.assertFalse(cache.buffer_backup_pending(leaf))
        with mock.patch.object(
            controller, "write_storage", wraps=controller.write_storage
        ) as write_storage:
            write_backup(cache, leaf)
            self.assertEqual(
                [
                    (intent.snapshot.node_id, intent.pool)
                    for intent in pipeline.pending_write_queue
                ],
                expected_intents,
            )
            self.assertEqual(pipeline.write_backlog_tokens_, expected_backlog)
            self.assertEqual(pipeline._backlog_cap_hits, 0)
            self.assertTrue(cache.buffer_backup_pending(leaf))
            self._pump_hicache_until(
                cache,
                lambda: (
                    not cache.buffer_pipeline.inflight_backup_node_ids
                    and not cache.buffer_pipeline.ongoing_backup
                ),
                "buffer backup pipeline did not drain",
            )
        self.assertFalse(cache.buffer_backup_pending(leaf))
        # Each pool of each node is a write of its own: the KV chain with its
        # pages, the component's pool with no KV rows and its transfers
        # keyed by their own pages.
        expected = {tuple(cache.tree_core.get_hash_values(n)) for n in chain}
        kv_writes, extra_writes = self._writes_by_pool(write_storage, extra)
        self.assertEqual(kv_writes, expected)
        self.assertEqual(extra_writes, expected)

        page_hashes = self._all_page_hashes(cache, leaf)
        self.assertEqual(
            self._storage_exists_count(
                cache, page_hashes, [PoolTransfer(name=extra, keys=page_hashes)]
            ),
            len(page_hashes),
        )
        for n in chain:
            keys = cache.tree_core.get_hash_values(n)
            self.assertTrue(
                cache.storage_existence_cache.pool(PoolName.KV).contains_all(keys)
            )
            self.assertTrue(
                cache.storage_existence_cache.pool(extra).contains_all(keys)
            )
        self.assertEqual(self._host_avail_sizes(cache), avail0)

        # Only the component's pool dropped from the beliefs: its requested
        # backup writes that pool alone, staged through the anchor's host
        # pool with no KV rows.
        for n in chain:
            cache.storage_existence_cache.pool(extra).invalidate_beyond(
                cache.tree_core.get_hash_values(n), keep_pages=0
            )
        with (
            mock.patch.object(controller, "write", wraps=controller.write) as stage,
            mock.patch.object(
                controller, "write_storage", wraps=controller.write_storage
            ) as write_storage,
            mock.patch.object(
                controller, "page_set_func", wraps=controller.page_set_func
            ) as write_full,
        ):
            cache.request_buffer_backup(leaf)
            intents = list(pipeline.pending_write_queue)
            self.assertEqual(
                [(intent.snapshot.node_id, intent.pool) for intent in intents],
                [(n, extra) for n in chain],
            )
            self._pump_hicache_until(
                cache,
                lambda: (
                    not pipeline.inflight_backup_node_ids
                    and not pipeline.ongoing_backup
                ),
                "component-pool backup did not drain",
            )
        self.assertTrue(stage.called)
        self.assertTrue(all(call.args[0].numel() == 0 for call in stage.call_args_list))
        self.assertEqual(len(write_storage.call_args_list), len(chain))
        kv_writes, extra_writes = self._writes_by_pool(write_storage, extra)
        self.assertEqual(kv_writes, set())
        self.assertEqual(extra_writes, expected)
        write_full.assert_not_called()
        for n in chain:
            self.assertTrue(
                cache.storage_existence_cache.pool(extra).contains_all(
                    cache.tree_core.get_hash_values(n)
                )
            )
        self.assertEqual(self._host_avail_sizes(cache), avail0)

        cache.request_buffer_backup(leaf)
        self.assertNotIn(leaf, pipeline.inflight_backup_node_ids)
        cache.sanity_check()

    @requires_swa_only
    @requires_hicache
    def test_swa_lock_window_split_in_buffer_only_mode(self):
        """Buffer-only HiCache has every node split return a pending-backup action
        with no tree ack. The lock walk's window split hands it to the cache on
        either core (the Python component applies it, the Rust core returns it
        with the receipt) and still pins one page-aligned window; a node whose
        buffer-mode write is pending is left whole, since that write reads all
        of it."""
        ps = self.cfg.page_size
        window = self.cfg.sliding_window_size
        tail_size = ((window + ps - 1) // ps) * ps
        tail_pages = tail_size // ps
        storage_dir = self._make_storage_dir()
        cache, allocator, req_to_token_pool = self._build_buffer_hicache_fixture(
            storage_dir
        )

        # A live parent of 4 pages, then the one-window leaf the insert caps;
        # its backups are through before the lock walk reaches it.
        seq = self._make_seq(1, tail_pages + 4)
        self._insert(cache, allocator, req_to_token_pool, seq)
        self._drain_buffer_writes(cache)
        cache.sanity_check()

        key = seq[:-ps] + self._make_seq(100_000, 1)
        matched = len(seq) - ps
        m = match_prefix(cache, key)
        self.assertEqual(m.device_prefix_len, matched)
        self.assertFalse(cache.buffer_backup_pending(m.last_device_node))
        path = self._path_chain(cache, m.last_device_node)
        with mock.patch.object(
            cache, "_apply_cache_action", wraps=cache._apply_cache_action
        ) as apply_action:
            lock = cache.lock(m.last_device_node)
        cache.sanity_check()
        # The walk split one live node of the locked path (the matched node or
        # an ancestor, by window and page size); it kept its id as the
        # in-window tail under a new head.
        (action,) = [
            c.args[0]
            for c in apply_action.call_args_list
            if isinstance(c.args[0], UpdatePendingBackupOnNodeSplit)
        ]
        self.assertIsNone(action.ack_id)
        self.assertIn(action.old_node_id, path)
        self.assertEqual(action.new_child_node_id, action.old_node_id)
        self.assertNotIn(action.new_node_id, path)
        self.assertEqual(node_parent(cache, action.old_node_id), action.new_node_id)
        self.assertEqual(window_protected(cache), tail_size)
        self.assertEqual(cache.full_protected_size(), matched)
        cache.unlock(lock)
        cache.sanity_check()
        self.assertEqual(window_protected(cache), 0)
        self.assertEqual(match_prefix(cache, seq).device_prefix_len, len(seq))

        # A parent longer than the window with its backup queued and not yet
        # written: the walk leaves the pending node whole, so the lock pins all
        # of it (the key ends at the parent, so the match splits nothing).
        seq = self._make_seq(5000, 2 * tail_pages + 4)
        parent_len = (tail_pages + 4) * ps
        self._insert(cache, allocator, req_to_token_pool, seq)
        leaf = match_prefix(cache, seq).last_device_node
        parent = node_parent(cache, leaf)
        self.assertEqual(node_key_length(cache, parent), parent_len)
        write_backup(cache, leaf)
        self.assertTrue(cache.buffer_backup_pending(parent))
        key = seq[:parent_len] + self._make_seq(200_000, 1)
        m = match_prefix(cache, key)
        self.assertEqual(m.device_prefix_len, parent_len)
        self.assertEqual(m.last_device_node, parent)
        lock = cache.lock(parent)
        cache.sanity_check()
        self.assertEqual(window_protected(cache), parent_len)
        self._drain_buffer_writes(cache)
        cache.unlock(lock)
        cache.sanity_check()
        self.assertEqual(window_protected(cache), 0)

    def _drain_recording_kv_writes(self, cache) -> set[tuple[str, ...]]:
        """Drain the buffer pipeline; return the key tuples of its KV writes."""
        controller = cache.cache_controller
        with mock.patch.object(
            controller, "write_storage", wraps=controller.write_storage
        ) as write_storage:
            self._drain_buffer_writes(cache)
        return {tuple(c.args[2]) for c in write_storage.call_args_list if c.args[2]}

    def test_buffer_backup_pin_does_not_split_the_node_it_writes(self):
        """The backup's own D2H pin is a lock walk: the node it writes must
        keep its keys, so the pin must not split it at the window."""
        self._skip_unsupported_hicache_test()
        storage_dir = self._make_storage_dir()
        cache, allocator, req_to_token_pool = self._build_buffer_hicache_fixture(
            storage_dir
        )
        seq = self._buffer_swa_seq()
        self._insert(cache, allocator, req_to_token_pool, seq)
        leaf = match_prefix(cache, seq).last_device_node
        chain = self._path_chain(cache, leaf)
        before = [node_key_length(cache, n) for n in chain]
        write_backup(cache, leaf)
        kv_writes = self._drain_recording_kv_writes(cache)
        cache.sanity_check()
        self.assertEqual([node_key_length(cache, n) for n in chain], before)
        self.assertEqual(
            kv_writes, {tuple(cache.tree_core.get_hash_values(n)) for n in chain}
        )

    @requires_swa_only
    @requires_hicache
    def test_request_lock_keeps_readmitted_split_pieces_whole(self):
        """A queued node split before its write stages is re-admitted as its
        pieces (``_refresh_pending_backup_intents``). Every piece, the split's
        new head included, is then pending until its ack: a request's lock
        leaves it whole, and so it is written."""
        ps = self.cfg.page_size
        tail_pages = (self.cfg.sliding_window_size + ps - 1) // ps
        head_pages = tail_pages + 4
        storage_dir = self._make_storage_dir()
        cache, allocator, req_to_token_pool = self._build_buffer_hicache_fixture(
            storage_dir
        )
        # A live parent of tail_pages + 8 pages, then the one-window leaf the
        # insert caps; the whole chain's backup is queued, not yet staged.
        seq = self._make_seq(1, 2 * tail_pages + 8)
        self._insert(cache, allocator, req_to_token_pool, seq)
        leaf = match_prefix(cache, seq).last_device_node
        parent = node_parent(cache, leaf)
        self.assertEqual(node_key_length(cache, parent), (tail_pages + 8) * ps)
        write_backup(cache, leaf)
        self.assertTrue(cache.buffer_backup_pending(parent))

        # Diverge inside the queued parent: the match splits it. The new head,
        # longer than the window, joins the pending set only when the refresh
        # re-admits the pieces.
        m = match_prefix(cache, seq[: head_pages * ps] + self._make_seq(300_000, 1))
        self.assertEqual(m.device_prefix_len, head_pages * ps)
        head = m.last_device_node
        self.assertEqual(node_parent(cache, parent), head)
        self.assertFalse(cache.buffer_backup_pending(head))
        chain = self._path_chain(cache, leaf)
        before = [node_key_length(cache, n) for n in chain]

        cache.buffer_pipeline._refresh_pending_backup_intents()
        self.assertTrue(cache.buffer_backup_pending(head))
        cache.unlock(cache.lock(head))
        self.assertEqual([node_key_length(cache, n) for n in chain], before)

        kv_writes = self._drain_recording_kv_writes(cache)
        cache.sanity_check()
        self.assertEqual([node_key_length(cache, n) for n in chain], before)
        self.assertEqual(
            kv_writes, {tuple(cache.tree_core.get_hash_values(n)) for n in chain}
        )

    @requires_hicache
    def test_buffer_only_split_pool_sidecar_storage_roundtrip(self):
        """A sidecar of a pool staged in several transfers copies and
        persists every transfer's pages, not only the first one's."""
        storage_dir = self._make_storage_dir()
        # Component buffer-mode hooks are Python-core only.
        cache, allocator, req_pool = build_fixture(
            self.cfg,
            component_registry_override={
                FAMILY_OF[ComponentType.FULL]: ExtraPoolFullComponent
            },
            tree_core_backend="python",
        )
        self._init_buffer_hicache(cache, storage_dir)
        controller = cache.cache_controller
        source = controller.mem_pool_host.entry_map[ExtraPoolFullComponent.EXTRA_POOL]
        sidecar_host = MHATokenToKVPoolHost(
            buffer_info=source.device_pool.get_device_pool_infos()[0].buffer_info,
            host_to_device_ratio=source.host_pool.size / source.device_pool.size,
            host_size=0,
            page_size=self.cfg.page_size,
            layout=source.host_pool.layout,
            device_capacity_tokens=source.device_pool.size,
            start_layer=source.device_pool.start_layer,
            end_layer=source.device_pool.end_layer,
        )
        controller.register_host_pool_entry(
            PoolEntry(
                name=PoolName.DRAFT_SWA,
                host_pool=sidecar_host,
                device_pool=source.device_pool,
                layer_mapper=source.layer_mapper,
            )
        )
        cache.sidecar_pool_specs.append(
            SidecarPoolSpec(PoolName.DRAFT_SWA, ExtraPoolFullComponent.EXTRA_POOL)
        )
        sidecar_host.kv_buffer.fill_(-1000)
        tokens = self._make_seq(1, 8)
        self._insert(cache, allocator, req_pool, tokens)
        leaf = cache.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", tokens)))
        ).last_device_node
        # SWA may split the leaf at the window boundary; check a node whose
        # pool is staged in two transfers.
        node = next(
            n
            for n in self._path_chain(cache, leaf)
            if len(cache.tree_core.get_hash_values(n)) >= 2
        )
        transfers = cache.tree_core.build_hicache_transfers(
            ComponentType.FULL, node, CacheTransferPhase.BACKUP_HOST
        )
        self.assertEqual(len(transfers), 2)
        for segment, transfer in enumerate(transfers):
            for layer in range(source.device_pool.layer_num):
                source.device_pool.k_buffer[layer][transfer.device_indices] = (
                    segment + 7
                )
                source.device_pool.v_buffer[layer][transfer.device_indices] = (
                    segment + 17
                )
        torch.cuda.synchronize()
        self._buffer_backup_and_wait(cache, leaf)

        keys = list(cache.tree_core.get_hash_values(node))
        indices = source.host_pool.alloc(len(keys) * self.cfg.page_size)
        self.assertIsNotNone(indices)
        try:
            source.host_pool.kv_buffer.zero_()
            sidecar_host.kv_buffer.zero_()
            reads = [
                PoolTransfer(name=name, keys=keys, host_indices=indices)
                for name in (ExtraPoolFullComponent.EXTRA_POOL, PoolName.DRAFT_SWA)
            ]
            results = controller.storage_backend.batch_get_v2(reads)
            self.assertTrue(all(results[ExtraPoolFullComponent.EXTRA_POOL]))
            self.assertTrue(all(results[PoolName.DRAFT_SWA]))
            for index in indices[:: self.cfg.page_size].tolist():
                self.assertTrue(
                    torch.equal(
                        source.host_pool.get_data_page(index),
                        sidecar_host.get_data_page(index),
                    ),
                    "Every persisted sidecar page must contain its source's GPU data",
                )
        finally:
            source.host_pool.free(indices)

    @requires_hicache
    @requires_swa
    def test_buffer_only_kv_short_prefetch_heals_swa_window_beliefs(self):
        """A rank whose KV read falls short skips the SWA read; its discard must
        still drop the window beliefs that a peer which read the window drops."""
        storage_dir = self._make_storage_dir()
        seq = self._buffer_swa_seq()
        prod, prod_alloc, prod_rtp = self._build_buffer_hicache_fixture(storage_dir)
        self._insert(prod, prod_alloc, prod_rtp, seq)
        leaf = match_prefix(prod, seq).last_device_node
        self._buffer_backup_and_wait(prod, leaf)
        page_hashes = self._all_page_hashes(prod, leaf)

        cons, _, _ = self._build_buffer_hicache_fixture(storage_dir)
        swa_beliefs = cons.storage_existence_cache.pool(PoolName.SWA)
        swa_beliefs.add(page_hashes)
        req_id = CacheRequestHandle("kv-short", 0)
        with mock.patch.object(cons.cache_controller, "page_get_func", return_value=0):
            cons.prefetch_from_storage(
                req_id, cons.root_node_handle(), array("q", seq), None, None
            )
            self._pump_hicache_until(
                cons,
                lambda: cons.check_prefetch_progress(req_id),
                "short prefetch did not finish",
            )
        self.assertFalse(cons.buffer_pipeline.has_staged(req_id))
        self.assertFalse(swa_beliefs.contains(page_hashes[-1]))
        cons.sanity_check()

    @requires_hicache
    def test_buffer_only_read_path_roundtrip(self):
        """Read path end to end: prefetch -> staged -> load-back that evicts before
        alloc and publishes pre-ack -> ack frees the bounce."""
        storage_dir = self._make_storage_dir()

        seq = self._buffer_swa_seq()
        _, (expected_k, expected_v) = self._produce_buffer_l3(
            storage_dir, seq, marker=7
        )

        cons, cons_alloc, cons_rtp = build_fixture(
            self.cfg, enable_kv_cache_events=True
        )
        self._init_buffer_hicache(cons, storage_dir)
        cons.enable_storage_metrics = True
        cons.storage_metrics_collector = mock.Mock()
        cons.take_events()
        avail0 = self._host_avail_sizes(cons)
        dev_avail0 = cons.token_to_kv_pool_allocator.available_size()
        stats = cons._prefetch_outcome_stats

        req_id = CacheRequestHandle("buffer-read-roundtrip", 0)
        cons.prefetch_from_storage(
            req_id, cons.root_node_handle(), array("q", seq), None, None
        )
        self.assertEqual((stats["attempts"], stats["issued"]), (1, 1))
        self._pump_hicache_until(
            cons,
            lambda: (
                cons.check_prefetch_progress(req_id)
                and cons.buffer_pipeline.has_staged(req_id)
            ),
            "prefetch did not stage",
        )
        # Staged: bounce occupies host staging; nothing device-side; span
        # unmatchable; readiness stable; hit accounting reported once.
        self.assertNotEqual(self._host_avail_sizes(cons), avail0)
        self.assertEqual(cons.token_to_kv_pool_allocator.available_size(), dev_avail0)
        self.assertEqual(
            len(cons.path_device_indices(match_prefix(cons, seq).last_device_node)),
            0,
        )
        self.assertTrue(cons.check_prefetch_progress(req_id))
        self.assertEqual(cons.pop_prefetch_loaded_tokens(req_id), len(seq))
        self.assertEqual(stats["l3_demand_requests"], 1)
        self.assertEqual(stats["l3_miss_tokens"], 0)

        # Saturate the device pool with unrelated evictable spans: load-back must
        # evict, not degrade to recompute.
        def _avail():
            if cons.supports_swa():
                return cons.token_to_kv_pool_allocator.full_available_size()
            return cons.token_to_kv_pool_allocator.available_size()

        filler_base = 90000
        while _avail() >= self.cfg.page_size:
            pages = max(1, min(2048, _avail()) // self.cfg.page_size)
            self._insert(cons, cons_alloc, cons_rtp, self._make_seq(filler_base, pages))
            filler_base += 1000
        self.assertLess(_avail(), len(seq), "pool not saturated")

        # Consume WITHOUT pumping the ack: published (matchable, same slot
        # ids) before any ack lands.
        from sglang.srt.mem_cache.base_prefix_cache import InitLoadBackParams

        held = cons.buffer_pipeline.staged_prefetches[req_id]
        req = self._make_req(cons.req_to_token_pool)
        req.rid = req_id.rid
        req.cache_request_handle = req_id
        req.extra_key = None
        req.cache_salt = None
        req.last_node = cons.root_node_handle()
        req.prefix_len = held.matched_len
        self.assertTrue(cons.buffer_pipeline.prepare_staged_prefetch(req))
        spliced_len, spliced_node = cons.init_load_back(
            InitLoadBackParams(
                best_match_node=None, host_hit_length=held.num_tokens, req=req
            )
        )
        self.assertEqual(spliced_len, len(seq))
        cons.ready_to_load_host_cache()
        m = match_prefix(cons, seq)
        self.assertEqual(
            (m.device_prefix_len, m.last_device_node), (len(seq), spliced_node)
        )

        self._pump_hicache_until(
            cons,
            lambda: (
                not cons.buffer_pipeline.ongoing_buffer_load_back
                and self._host_avail_sizes(cons) == avail0
            ),
            "load-back ack did not free the bounce",
        )
        mc = match_prefix(cons, seq)
        self.assertEqual(mc.host_hit_length, 0)
        self.assertEqual(mc.device_prefix_len, len(seq))
        leaf = mc.last_device_node
        for cur in self._path_chain(cons, leaf):
            for component_type in cons.tree_components:
                self.assertIsNone(node_host_value(cons, cur, component_type))
        self.assertTrue(
            cons.storage_existence_cache.pool(PoolName.KV).contains_all(
                self._all_page_hashes(cons, leaf)
            )
        )
        for transfer in aux_storage_key_transfers(cons, leaf) or ():
            self.assertTrue(
                cons.storage_existence_cache.pool(transfer.name).contains_all(
                    transfer.keys
                )
            )
        loaded_k, loaded_v = self._snapshot_full_kv(
            cons_alloc, cons.path_device_indices(mc.last_device_node)
        )
        self.assertTrue(torch.equal(loaded_k, expected_k))
        self.assertTrue(torch.equal(loaded_v, expected_v))
        self.assertEqual(cons.cache_controller.prefetch_tokens_occupied, 0)
        cpu_events = [
            e
            for e in cons.take_events()
            if isinstance(e, (BlockStored, BlockRemoved))
            and e.medium == StorageMedium.CPU
        ]
        self.assertEqual(cpu_events, [])
        cons.storage_metrics_collector.log_storage_prefetch_hit_tokens.assert_called_once_with(
            len(seq)
        )
        cons.storage_metrics_collector.log_prefetched_tokens.assert_called_once_with(
            len(seq)
        )
        cons.storage_metrics_collector.log_storage_prefetch_unfulfilled_tokens.assert_not_called()

        cons.sanity_check()

    @requires_hicache
    def test_buffer_only_load_back_admission_never_waits_for_the_gpu(self):
        """init_load_back returns while a queued GPU stall still runs: in
        serving that stall is the forward the scheduler stream waits on."""
        if not is_pin_memory_available("cuda"):
            self.skipTest("without pinned memory the flag copy waits for the GPU")
        storage_dir = self._make_storage_dir()
        seq = self._buffer_swa_seq()
        warm_seq = self._make_seq(100001, len(seq) // self.cfg.page_size)
        self._produce_buffer_l3(storage_dir, warm_seq)
        self._produce_buffer_l3(storage_dir, seq)
        cons, _, _ = self._build_buffer_hicache_fixture(storage_dir)

        def stage(name, tokens):
            req_id = CacheRequestHandle(name, 0)
            cons.prefetch_from_storage(
                req_id, cons.root_node_handle(), array("q", tokens), None, None
            )
            self._pump_hicache_until(
                cons,
                lambda: (
                    cons.check_prefetch_progress(req_id)
                    and cons.buffer_pipeline.has_staged(req_id)
                ),
                "prefetch did not stage",
            )
            return req_id

        # A process's first load-back loads its CUDA kernels, which waits for the GPU once.
        self._consume_staged_prefetch(cons, stage("warm-up", warm_seq))
        req_id = stage("load-back-no-sync", seq)
        init_load_back = cons.init_load_back

        def init_load_back_without_sync(params):
            torch.cuda.synchronize()
            torch.cuda._sleep(GPU_STALL_CYCLES)
            torch.cuda.set_sync_debug_mode("error")
            try:
                result = init_load_back(params)
            finally:
                torch.cuda.set_sync_debug_mode("default")
            self.assertFalse(
                torch.cuda.current_stream().query(), "init_load_back waited for the GPU"
            )
            torch.cuda.synchronize()
            return result

        with mock.patch.object(
            cons, "init_load_back", side_effect=init_load_back_without_sync
        ):
            spliced = self._consume_staged_prefetch(cons, req_id)
        self.assertEqual(len(spliced), len(seq))
        self.assertFalse(
            cons.buffer_pipeline._ownership_checks, "an ack left its check pending"
        )
        cons.sanity_check()

    @requires_hicache
    def test_buffer_only_load_back_row_mismatch_raises_at_the_ack(self):
        """Rows that differ from the H2D destinations at the same length pass
        admission and raise when the load-back's ack reads the GPU comparison."""
        storage_dir = self._make_storage_dir()
        seq = self._buffer_swa_seq()
        self._produce_buffer_l3(storage_dir, seq)
        cons, _, _ = self._build_buffer_hicache_fixture(storage_dir)
        req_id = CacheRequestHandle("row-mismatch", 0)
        cons.prefetch_from_storage(
            req_id, cons.root_node_handle(), array("q", seq), None, None
        )
        self._pump_hicache_until(
            cons,
            lambda: (
                cons.check_prefetch_progress(req_id)
                and cons.buffer_pipeline.has_staged(req_id)
            ),
            "prefetch did not stage",
        )
        path_device_indices = cons.path_device_indices

        def path_with_last_rows_swapped(node):
            rows = path_device_indices(node).clone()
            rows[[-2, -1]] = rows[[-1, -2]]
            return rows

        init_load_back = cons.init_load_back
        admitted = []

        def init_load_back_with_swapped_rows(params):
            with mock.patch.object(
                cons, "path_device_indices", side_effect=path_with_last_rows_swapped
            ):
                admitted.append(init_load_back(params))
            return admitted[-1]

        with mock.patch.object(
            cons, "init_load_back", side_effect=init_load_back_with_swapped_rows
        ):
            with self.assertRaisesRegex(RuntimeError, "ownership violation"):
                self._consume_staged_prefetch(cons, req_id)
        self.assertEqual(len(admitted), 1, "admission raised instead of the ack")

    @requires_hicache
    @requires(
        lambda cfg: cfg.components == (ComponentType.FULL,) and cfg.page_size == 4,
        "one FULL page_size=4 fixture covers the decode L3 promise",
    )
    def test_decode_promises_only_the_prefetched_l3_span(self):
        threshold = 16
        storage_dir = self._make_storage_dir()
        short_hit = self._make_seq(1, 2)  # below prefetch_threshold
        long_hit = self._make_seq(1001, 6)
        prod, prod_alloc, prod_rtp = build_fixture(self.cfg)
        self._init_hicache(
            prod,
            storage_backend="file",
            storage_dir=storage_dir,
            prefetch_threshold=threshold,
        )
        for seq in (short_hit, long_hit):
            self._insert(prod, prod_alloc, prod_rtp, seq)
            leaf = prod.match_prefix(
                MatchPrefixParams(key=RadixKey(array("q", seq)))
            ).last_device_node
            self._backup_node(prod, leaf)
            self._write_path_to_l3(prod, leaf)
        self._flush_l3_backups(prod)

        cons, _, cons_rtp = build_fixture(self.cfg)
        self._init_hicache(
            cons,
            storage_backend="file",
            storage_dir=storage_dir,
            prefetch_threshold=threshold,
        )
        decode = SimpleNamespace(
            scheduler=SimpleNamespace(enable_decode_hicache=True), tree_cache=cons
        )
        for stored, promised in ((short_hit, 0), (long_hit, len(long_hit))):
            req = self._make_req(cons_rtp)
            req.origin_input_ids = array("q", stored + list(range(5000, 5016)))
            result = match_kv_cache(req, cons, req.origin_input_ids)
            match = DecodeHiCachePreallocMixin._build_decode_prefix_match(
                decode, req, result
            )
            self.assertEqual(match.l3_storage_hit_length, len(stored))
            DecodeHiCachePreallocMixin._start_hicache_prefetch(decode, req, match)
            self.assertEqual(match.decode_prefix_len, promised)
            if promised:
                self._run_prefetch_to_completion(cons, req.cache_request_handle)
                hit = cons.match_prefix(
                    MatchPrefixParams(key=RadixKey(array("q", stored)))
                )
                self.assertEqual(hit.host_hit_length, promised)

    @requires_hicache
    @requires(
        lambda cfg: cfg.components == (ComponentType.FULL,) and cfg.page_size == 4,
        "one FULL page_size=4 fixture covers namespace routing",
    )
    def test_buffer_only_cache_salt_uses_the_request_namespace(self):
        for entrypoint in ("prefill", "decode"):
            with self.subTest(entrypoint=entrypoint):
                self._check_buffer_prefetch_namespace(entrypoint)

    def _check_buffer_prefetch_namespace(self, entrypoint):
        storage_dir = self._make_storage_dir()

        extra_key = "adapter-a"
        cache_salt = "tenant-a"
        seq = self._make_seq(1, 2)
        self._produce_buffer_l3(
            storage_dir, seq, extra_key=extra_key, cache_salt=cache_salt
        )

        # A root anchor has no namespace; probe and prefetch must use the request's.
        cons, _, cons_rtp = build_fixture(
            self.cfg, enable_kv_cache_events=True, dynamo_kv_event_format=True
        )
        self._init_buffer_hicache(cons, storage_dir)
        cons.take_events()
        self.assertEqual(
            cons.query_storage_hit_length(
                cons.root_node_handle(),
                array("q", seq),
                extra_key=extra_key,
                cache_salt=cache_salt,
            ),
            len(seq),
        )
        req = self._make_req(cons_rtp)
        req.origin_input_ids = array("q", seq + [100001])
        req.extra_key = extra_key
        req.cache_salt = cache_salt
        req._user_cache_salt = "client-a"
        root_req = req.cache_request_handle
        if entrypoint == "prefill":
            scheduler = SimpleNamespace(
                enable_unified_cache_external_linker=False,
                enable_hicache_storage=True,
                tree_cache=cons,
            )
            Scheduler._prefetch_kvcache(scheduler, req, storage_hit_end=len(seq))
        else:
            match = DecodePrefixMatch(
                prefix_indices=torch.empty(0, dtype=torch.int64),
                l2_host_hit_length=0,
                l3_storage_hit_length=len(seq),
                last_device_node=cons.root_node_handle(),
                last_host_node=cons.root_node_handle(),
            )
            DecodeHiCachePreallocMixin._start_hicache_prefetch(
                SimpleNamespace(tree_cache=cons), req, match
            )
        self._pump_hicache_until(
            cons,
            lambda: (
                cons.check_prefetch_progress(root_req)
                and cons.buffer_pipeline.has_staged(root_req)
            ),
            "salted root prefetch did not stage",
        )
        held = cons.buffer_pipeline.staged_prefetches[root_req]
        self.assertEqual((held.extra_key, held.cache_salt), (extra_key, cache_salt))
        self.assertEqual(held.request_cache_salt, "client-a")
        self.assertNotIn(root_req, cons.buffer_pipeline.anchor_locks)
        loaded = self._consume_staged_prefetch(
            cons,
            root_req,
            extra_key=extra_key,
            cache_salt=cache_salt,
        )
        self.assertEqual(len(loaded), len(seq))
        key = RadixKey(array("q", seq), extra_key=extra_key, cache_salt=cache_salt)
        self.assertEqual(
            cons.match_prefix(MatchPrefixParams(key=key)).device_prefix_len, len(seq)
        )
        stored = [e for e in cons.take_events() if isinstance(e, BlockStored)]
        self.assertTrue(stored)
        self.assertTrue(all(e.request_cache_salt == "client-a" for e in stored))
        for miss in (
            RadixKey(array("q", seq)),
            RadixKey(array("q", seq), extra_key=extra_key, cache_salt="tenant-b"),
            RadixKey(array("q", seq), extra_key="adapter-b", cache_salt=cache_salt),
        ):
            self.assertEqual(
                cons.match_prefix(MatchPrefixParams(key=miss)).device_prefix_len, 0
            )
        cons.sanity_check()

        # A mid-tree anchor is pinned while its suffix is in flight and
        # released as soon as the staged span is consumed.
        cons2, cons2_alloc, cons2_rtp = self._build_buffer_hicache_fixture(storage_dir)
        prefix = seq[: self.cfg.page_size]
        suffix = seq[self.cfg.page_size :]
        self._insert(
            cons2,
            cons2_alloc,
            cons2_rtp,
            prefix,
            extra_key=extra_key,
            cache_salt=cache_salt,
        )
        prefix_match = cons2.match_prefix(
            MatchPrefixParams(
                key=RadixKey(
                    array("q", prefix),
                    extra_key=extra_key,
                    cache_salt=cache_salt,
                )
            )
        )
        anchor = prefix_match.last_device_node
        lock_ref = node_device_lock_ref(cons2, anchor, ComponentType.FULL)
        anchored_req = CacheRequestHandle("salted-mid-tree-prefetch", 0)
        cons2.prefetch_from_storage(
            anchored_req,
            anchor,
            array("q", suffix),
            cons2.tree_core.get_last_hash_value(anchor),
            None,
            matched_prefix_tokens=prefix,
            extra_key=extra_key,
            cache_salt=cache_salt,
        )
        self.assertNotIn(anchored_req, cons2.buffer_pipeline.anchor_locks)
        self._pump_hicache_until(
            cons2,
            lambda: (
                cons2.check_prefetch_progress(anchored_req)
                and cons2.buffer_pipeline.has_staged(anchored_req)
            ),
            "salted mid-tree prefetch did not stage",
        )
        self.assertIn(anchored_req, cons2.buffer_pipeline.anchor_locks)
        self.assertEqual(
            node_device_lock_ref(cons2, anchor, ComponentType.FULL), lock_ref + 1
        )
        self._consume_staged_prefetch(
            cons2,
            anchored_req,
            prefix_len=len(prefix),
            extra_key=extra_key,
            cache_salt=cache_salt,
            last_node=anchor,
        )
        self.assertNotIn(anchored_req, cons2.buffer_pipeline.anchor_locks)
        self.assertEqual(cons2.buffer_pipeline.anchor_locked_tokens_, 0)
        self.assertEqual(
            node_device_lock_ref(cons2, anchor, ComponentType.FULL), lock_ref
        )
        self.assertEqual(
            cons2.match_prefix(MatchPrefixParams(key=key)).device_prefix_len, len(seq)
        )
        cons2.sanity_check()

    @requires_hicache
    @requires_ps1_window4
    def test_buffer_only_storage_prefetch_miss_marker_and_retry(self):
        """A too-early storage query misses; the miss must arm the retry
        marker exactly once, a re-issued check must serve once the content
        lands, and abort cleanup must drop unserved markers."""
        # Marker bookkeeping is layout-independent, and each hicache fixture
        # retains ~100MiB of device memory for the whole file run. Pin to one
        # config so the matrix does not exhaust a small CI GPU.
        storage_dir = self._make_storage_dir()

        seq = self._buffer_swa_seq()
        cons, cons_alloc, cons_rtp = self._build_buffer_hicache_fixture(storage_dir)
        stats = cons._prefetch_outcome_stats

        req_id = CacheRequestHandle("early-query-miss", 0)
        cons.prefetch_from_storage(
            req_id, cons.root_node_handle(), array("q", seq), None, None
        )
        self._pump_hicache_until(
            cons,
            lambda: cons.check_prefetch_progress(req_id),
            "miss prefetch did not resolve",
        )
        self.assertFalse(cons.buffer_pipeline.has_staged(req_id))
        self.assertEqual(stats["revoked_full_miss"], 1)
        waiting = [
            SimpleNamespace(rid="head", storage_prefetch_retry_attempts=0),
            SimpleNamespace(rid=req_id.rid, storage_prefetch_retry_attempts=0),
        ]
        self.assertEqual(cons.storage_prefetch_retries.pop_ready(waiting, 1, 8), [])
        self.assertEqual(
            cons.storage_prefetch_retries.pop_ready(waiting, 1, 8),
            [(waiting[1], None)],
        )
        self.assertEqual(cons.storage_prefetch_retries.pop_ready(waiting, 1, 8), [])

        # Producer commits the span; the re-issued check (paced retry) hits
        # and stages what the first, too-early query could not see.
        self._produce_buffer_l3(storage_dir, seq)
        cons.prefetch_from_storage(
            req_id, cons.root_node_handle(), array("q", seq), None, None
        )
        self._pump_hicache_until(
            cons,
            lambda: (
                cons.check_prefetch_progress(req_id)
                and cons.buffer_pipeline.has_staged(req_id)
            ),
            "retried prefetch did not stage",
        )
        self.assertNotIn(req_id.rid, cons.storage_prefetch_retries._pending)
        self.assertEqual(cons.pop_prefetch_loaded_tokens(req_id), len(seq))

        aborted_rid = CacheRequestHandle("aborted-miss", 0)
        cons.prefetch_from_storage(
            aborted_rid,
            cons.root_node_handle(),
            array("q", self._make_seq(700, 4)),
            None,
            None,
        )
        self._pump_hicache_until(
            cons,
            lambda: cons.check_prefetch_progress(aborted_rid),
            "aborted-rid miss did not resolve",
        )
        cons.finish(aborted_rid, CacheRequestOutcome.ABORT)
        self.assertNotIn(aborted_rid.rid, cons.storage_prefetch_retries._pending)

        # A fully-device-matched (empty-suffix) decline issues no lookup and
        # arms no retry; a queue-time eviction of that device match is
        # re-queried at admission with the re-issue budget intact.
        cons.prefetch_from_storage(
            CacheRequestHandle("fully-matched", 0),
            cons.root_node_handle(),
            array("q", []),
            None,
            None,
        )
        self.assertNotIn("fully-matched", cons.storage_prefetch_retries._pending)
        cons.sanity_check()

    @requires_hicache
    @requires_ps1_window4
    def test_buffer_only_anchor_lock_cap_clamped_by_context_headroom(self):
        """The anchor lock cap is clamped to pool - context_length (floor 0), so
        pinned anchors leave room for the largest request."""
        # Layout-independent; pinned to one config to bound GPU memory.
        storage_dir = self._make_storage_dir()
        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

        cache, _alloc, _rtp = build_fixture(self.cfg)
        kvcache = cache.token_to_kv_pool_allocator.get_kvcache()
        full_pool = kvcache.full_kv_pool if isinstance(kvcache, SWAKVPool) else kvcache
        pool = full_pool.size
        self._init_buffer_hicache(
            cache, storage_dir, context_length=pool - self.cfg.page_size
        )
        self.assertEqual(
            cache.buffer_pipeline.anchor_lock_cap_tokens, self.cfg.page_size
        )

        # Zero headroom -> zero cap: no pin can ever deadlock such a pool.
        cache2, _alloc2, _rtp2 = self._build_buffer_hicache_fixture(
            storage_dir, context_length=pool
        )
        self.assertEqual(cache2.buffer_pipeline.anchor_lock_cap_tokens, 0)

    @requires_hicache
    @requires(lambda cfg: cfg.has_swa, "SWA-specific admission accounting")
    def test_buffer_load_back_swa_window_charged_at_admission(self):
        """A request the SWA budget gate accepts must be allocatable at batch time:
        a staged prefetch's SWA window must be charged at admission."""
        from sglang.srt.mem_cache.allocation import (
            alloc_paged_token_slots_extend,
            alloc_token_slots,
        )
        from sglang.srt.mem_cache.base_prefix_cache import InitLoadBackParams

        storage_dir = self._make_storage_dir()
        ps = self.cfg.page_size
        window = self.cfg.sliding_window_size
        seq = self._buffer_swa_seq()  # one full window + 1 page
        self._produce_buffer_l3(storage_dir, seq)

        cons, cons_alloc, _ = self._build_buffer_hicache_fixture(storage_dir)
        req_id = CacheRequestHandle("buffer-swa-admission-oom", 0)
        cons.prefetch_from_storage(
            req_id, cons.root_node_handle(), array("q", seq), None, None
        )
        self._pump_hicache_until(
            cons,
            lambda: (
                cons.check_prefetch_progress(req_id)
                and cons.buffer_pipeline.has_staged(req_id)
            ),
            "prefetch did not stage",
        )

        # Batch-held SWA (chunk allocs, decode windows) is neither free nor
        # evictable: leave one token less than window + extend_need, enough
        # for an un-charged gate to accept.
        extend_need = 2 * ps + 1
        max_new = 8
        hold = cons_alloc.swa_available_size() - (window + extend_need - 1)
        self.assertIsNotNone(cons_alloc.swa_attn_allocator.alloc(hold // ps * ps))

        # The adder's SWA budget gate for this request.
        req = SimpleNamespace(
            rid=req_id.rid,
            cache_request_handle=req_id,
            prefix_len=cons.tree_core.empty_match_result.device_prefix_len,
            bidir_prefix_len=-1,
            kv=ReqKvInfo(cache_protected_len=0),
        )
        self.assertTrue(cons.buffer_pipeline.prepare_staged_prefetch(req))
        surfaced_swa_hit = window_hit(req)
        reserved = (
            max(extend_need - window, 0)
            + min(extend_need + max_new, window)
            + ps
            + (surfaced_swa_hit + ps - 1) // ps * ps
        )
        budget = cons_alloc.swa_available_size() + window_evictable(cons)

        held = cons.buffer_pipeline.staged_prefetches[req_id]
        req = self._make_req(cons.req_to_token_pool)
        req.rid = req_id.rid
        req.cache_request_handle = req_id
        req.extra_key = None
        req.cache_salt = None
        req.last_node = cons.root_node_handle()
        req.prefix_len = held.matched_len
        self.assertTrue(cons.buffer_pipeline.prepare_staged_prefetch(req))
        spliced_len, last_node = cons.init_load_back(
            InitLoadBackParams(
                best_match_node=None, host_hit_length=held.num_tokens, req=req
            )
        )
        self.assertEqual(spliced_len, len(seq), "load-back degraded")
        spliced = cons.path_device_indices(last_node)
        cons.ready_to_load_host_cache()
        cons.inc_lock_ref(last_node)  # the admission lock

        self.assertEqual(window_evictable(cons), 0)  # window is protected
        self.assertGreaterEqual(cons_alloc.full_available_size(), extend_need + ps)

        if reserved <= budget:
            try:
                if ps == 1:
                    alloc_token_slots(cons, extend_need)
                else:  # paged batch path — the production crash site
                    prefix_len = int(spliced.numel())
                    prefix_t = torch.tensor(
                        [prefix_len], dtype=torch.int64, device=spliced.device
                    )
                    seq_t = torch.tensor(
                        [prefix_len + extend_need],
                        dtype=torch.int64,
                        device=spliced.device,
                    )
                    alloc_paged_token_slots_extend(
                        cons,
                        prefix_t,
                        prefix_t.cpu(),
                        seq_t,
                        seq_t.cpu(),
                        spliced[-1:],
                        extend_need,
                    )
            except RuntimeError as e:
                self.fail(
                    f"gate admitted (reserved={reserved} <= budget={budget}) "
                    f"but the batch alloc OOMed: {e}"
                )
        else:
            self.assertGreaterEqual(surfaced_swa_hit, window)

    @requires_hicache
    def test_buffer_only_load_back_drops_on_sibling_published_span(self):
        """A sibling publishes the staged span between
        staging and consumption; the live pre-check must drop the hold before
        any device allocation or H2D exists."""
        storage_dir = self._make_storage_dir()

        seq = self._buffer_swa_seq()
        self._produce_buffer_l3(storage_dir, seq)

        cons, cons_alloc, cons_rtp = self._build_buffer_hicache_fixture(storage_dir)
        cons.enable_storage_metrics = True
        cons.storage_metrics_collector = mock.Mock()
        avail0 = self._host_avail_sizes(cons)

        req_id = CacheRequestHandle("sibling-publish", 0)
        cons.prefetch_from_storage(
            req_id, cons.root_node_handle(), array("q", seq), None, None
        )
        self._pump_hicache_until(
            cons,
            lambda: (
                cons.check_prefetch_progress(req_id)
                and cons.buffer_pipeline.has_staged(req_id)
            ),
            "prefetch did not stage",
        )
        cons.pop_prefetch_loaded_tokens(req_id)

        self._insert(cons, cons_alloc, cons_rtp, seq)
        sib = match_prefix(cons, seq)
        self.assertEqual(sib.device_prefix_len, len(seq))
        self._fill_full_kv(
            cons_alloc, cons.path_device_indices(sib.last_device_node), marker=3
        )
        sib_kv = self._snapshot_full_kv(
            cons_alloc, cons.path_device_indices(sib.last_device_node)
        )
        dev_avail0 = cons.token_to_kv_pool_allocator.available_size()

        # Consume with the batch-stale empty prefix view: the live unified
        # check must drop it.
        spliced = self._consume_staged_prefetch(cons, req_id, prefix_len=0)
        self.assertEqual(int(spliced.numel()), 0)

        self.assertEqual(cons.token_to_kv_pool_allocator.available_size(), dev_avail0)
        self.assertEqual(cons.buffer_pipeline.ongoing_buffer_load_back, {})
        self.assertFalse(cons.buffer_pipeline.has_staged(req_id))
        self.assertEqual(cons.cache_controller.prefetch_tokens_occupied, 0)
        self.assertEqual(self._host_avail_sizes(cons), avail0)
        m = match_prefix(cons, seq)
        self.assertTrue(
            torch.equal(
                cons.path_device_indices(m.last_device_node),
                cons.path_device_indices(sib.last_device_node),
            )
        )
        k, v = self._snapshot_full_kv(
            cons_alloc, cons.path_device_indices(m.last_device_node)
        )
        self.assertTrue(torch.equal(k, sib_kv[0]))
        self.assertTrue(torch.equal(v, sib_kv[1]))
        cons.storage_metrics_collector.log_storage_prefetch_unfulfilled_tokens.assert_called_once_with(
            len(seq), "device_covered"
        )
        cons.sanity_check()

    @requires_hicache
    @requires(lambda cfg: cfg.has_swa, "masked overlap requires an SWA component")
    def test_buffer_only_load_back_uses_full_behind_swa_tombstone(self):
        storage_dir = self._make_storage_dir()
        seq = self._buffer_swa_seq()
        self._produce_buffer_l3(storage_dir, seq)

        with self.subTest(window="all-tombstone"):
            self._assert_masked_full_is_reused(storage_dir, seq, live_tail=0)
        sw_pages = (
            self.cfg.sliding_window_size + self.cfg.page_size - 1
        ) // self.cfg.page_size
        if sw_pages >= 2:
            with self.subTest(window="partly-resident"):
                self._assert_masked_full_is_reused(
                    storage_dir, seq, live_tail=self.cfg.page_size
                )

    @requires_hicache
    @requires(lambda cfg: cfg.has_swa, "a window repair requires an SWA component")
    @requires(
        lambda cfg: -(-cfg.sliding_window_size // cfg.page_size) >= 2,
        "a one-page window never reaches past the node holding the splice base",
    )
    def test_buffer_only_window_repair_keeps_its_resident_rows_locked(self):
        """The admission lock must cover every window row a staged repair keeps,
        even when the FULL match ends inside a longer node: the reclaim the
        admission runs before the load may not strip those rows."""
        from sglang.srt.managers.scheduler_components.prefill_admission import (
            PrefillAdder,
        )
        from sglang.srt.mem_cache.base_prefix_cache import InitLoadBackParams

        page_size = self.cfg.page_size
        sw_pages = -(-self.cfg.sliding_window_size // page_size)
        storage_dir = self._make_storage_dir()
        # The span ends one page past `head`. Its window keeps the head's
        # resident SWA tail and repairs the page behind the head.
        head = self._make_seq(1, sw_pages)
        span = head + self._make_seq(5000, 1)
        full = span + self._make_seq(9000, sw_pages)
        self._produce_buffer_l3(storage_dir, span)

        cons, cons_alloc, cons_rtp = self._build_buffer_hicache_fixture(storage_dir)
        head_value = self._alloc(cons_alloc, len(head))[: len(head)]
        cons.insert(
            InsertParams(
                key=RadixKey(array("q", head)),
                value=head_value,
                component_evicted_seqlens={ComponentType.SWA: page_size},
            )
        )
        cons_alloc.free_swa(head_value[:page_size])
        resident = head_value[page_size:]
        resident_swa = cons_alloc.full_to_swa_index_mapping[resident].clone()
        self.assertTrue(bool((resident_swa > 0).all()), "head tail not resident")

        req_id = CacheRequestHandle("window-repair-lock", 0)
        cons.prefetch_from_storage(
            req_id, cons.root_node_handle(), array("q", span), None, None
        )
        self._pump_hicache_until(
            cons,
            lambda: (
                cons.check_prefetch_progress(req_id)
                and cons.buffer_pipeline.has_staged(req_id)
            ),
            "prefetch did not stage",
        )
        cons.pop_prefetch_loaded_tokens(req_id)
        staged = cons.buffer_pipeline.staged_prefetches[req_id]
        self.assertEqual(
            (staged.matched_len, staged.num_tokens), (len(head), page_size)
        )

        # While the request waits, another one inserts a longer path through the
        # span end, so the span's FULL becomes resident inside one node longer
        # than a window, with no SWA of its own.
        tail_value = self._alloc(cons_alloc, len(full) - len(head))
        tail_value = tail_value[: len(full) - len(head)]
        cons.insert(
            InsertParams(
                key=RadixKey(array("q", full)),
                value=torch.cat([head_value, tail_value]),
                prev_prefix_len=len(head),
                component_evicted_seqlens={ComponentType.SWA: len(full)},
            )
        )
        cons_alloc.free_swa(tail_value)
        # The request's joint match runs over its whole input, which follows the
        # node past the span end, so it splits nothing there.
        self.assertEqual(match_prefix(cons, full).device_prefix_len, 0)
        full_len, _, pinned_len = cons.tree_core.match_full_device_prefix(
            RadixKey(array("q", span))
        )
        self.assertEqual((full_len, pinned_len), (len(span), len(full)))

        req = self._make_req(cons_rtp)
        req.rid = req_id.rid
        req.cache_request_handle = req_id
        req.extra_key = None
        req.cache_salt = None
        req.prefix_len = 0
        req.last_node = cons.root_node_handle()
        self.assertTrue(cons.buffer_pipeline.prepare_staged_prefetch(req))
        plan = req.staged_prefetch_plan
        window = plan.windows[ComponentType.SWA]
        self.assertEqual(plan.full_tokens, 0)
        self.assertEqual(window.missing_ranges, ((len(head), len(span)),))
        anchor_end = len(cons.path_device_indices(req.last_node))

        adder = PrefillAdder.__new__(PrefillAdder)
        adder.tree_cache = cons
        with adder._lock_node(req.last_node):
            # The unified budget's prepare_load_back reclaims SWA first here.
            cons.evict(
                EvictParams(
                    window_num_tokens={
                        cons.window_sub_pool_of_slot(ComponentType.SWA): len(resident)
                    }
                )
            )
            loaded = cons.init_load_back(
                InitLoadBackParams(
                    best_match_node=None,
                    host_hit_length=req.host_hit_length,
                    req=req,
                )
            )
        self.assertEqual(anchor_end, len(span), "anchor does not end at the splice")
        self.assertIsNotNone(loaded)
        self.assertTrue(
            torch.equal(cons_alloc.full_to_swa_index_mapping[resident], resident_swa),
            "a kept window row was reclaimed before the load published",
        )
        cons.ready_to_load_host_cache()
        self._pump_hicache_until(
            cons,
            lambda: not cons.buffer_pipeline.ongoing_buffer_load_back,
            "window repair did not commit",
        )
        self.assertEqual(match_prefix(cons, span).device_prefix_len, len(span))
        cons.sanity_check()

    @requires_hicache
    @requires(lambda cfg: cfg.has_swa, "masked overlap requires an SWA component")
    def test_buffer_only_load_back_reuses_partial_masked_full(self):
        page_size = self.cfg.page_size
        storage_dir = self._make_storage_dir()

        seq = self._buffer_swa_seq()
        _, expected_kv = self._produce_buffer_l3(storage_dir, seq, marker=3)
        split_at = len(seq) - page_size

        cons, cons_alloc, cons_rtp = self._build_buffer_hicache_fixture(storage_dir)

        # Shares seq[:split_at] then diverges, so the FULL run ends mid-node.
        sibling = seq[:split_at] + self._make_seq(9000, 1)
        value = self._alloc(cons_alloc, len(sibling))
        cons.insert(
            InsertParams(
                key=RadixKey(array("q", sibling)),
                value=value[: len(sibling)],
                component_evicted_seqlens={ComponentType.SWA: len(sibling)},
            )
        )
        live = match_prefix(cons, seq)
        self.assertEqual(live.device_prefix_len, 0, "unified match not masked")
        self.assertEqual(live.full_kv_hit_length, split_at, "FULL run not partial")
        head_full = value[:split_at].clone()
        cons_alloc.free_swa(head_full)
        self._fill_full_kv(cons_alloc, head_full, marker=7)
        head_kv = self._snapshot_full_kv(cons_alloc, head_full)

        avail0 = self._host_avail_sizes(cons)
        req_id = CacheRequestHandle("masked-partial", 0)
        cons.prefetch_from_storage(
            req_id, cons.root_node_handle(), array("q", seq), None, None
        )
        self._pump_hicache_until(
            cons,
            lambda: (
                cons.check_prefetch_progress(req_id)
                and cons.buffer_pipeline.has_staged(req_id)
            ),
            "prefetch did not stage",
        )
        cons.pop_prefetch_loaded_tokens(req_id)
        staged = cons.buffer_pipeline.staged_prefetches[req_id]
        self.assertEqual(staged.matched_len, split_at)
        self.assertEqual(staged.num_tokens, page_size)
        full_avail0 = cons_alloc.full_available_size()

        spliced, req = self._consume_staged_prefetch(
            cons, req_id, prefix_len=0, return_req=True
        )
        self.assertEqual(req.prefix_len, split_at)
        self.assertEqual(int(spliced.numel()), page_size)
        self.assertEqual(cons_alloc.full_available_size(), full_avail0 - page_size)
        k, v = self._snapshot_full_kv(cons_alloc, head_full)
        self.assertTrue(torch.equal(k, head_kv[0]))
        self.assertTrue(torch.equal(v, head_kv[1]))
        tail_k, tail_v = self._snapshot_full_kv(cons_alloc, spliced)
        self.assertTrue(torch.equal(tail_k, expected_kv[0][split_at:]))
        self.assertTrue(torch.equal(tail_v, expected_kv[1][split_at:]))

        self.assertEqual(cons.buffer_pipeline.ongoing_buffer_load_back, {})
        self.assertEqual(cons.cache_controller.prefetch_tokens_occupied, 0)
        self.assertEqual(self._host_avail_sizes(cons), avail0)
        full_len, full_node, _ = cons.tree_core.match_full_device_prefix(
            RadixKey(array("q", seq))
        )
        self.assertEqual(full_len, len(seq))
        full_indices = cons.tree_core.collect_full_device_indices(
            full_node, cons.root_node_handle()
        )
        self.assertTrue(torch.equal(full_indices[:split_at], head_full))
        self.assertTrue(torch.equal(full_indices[split_at:], spliced))
        cons.sanity_check()

    @requires_hicache
    @requires(lambda cfg: cfg.has_swa, "masked overlap requires an SWA component")
    def test_buffer_only_masked_head_is_not_evicted_for_tail_load(self):
        page_size = self.cfg.page_size
        storage_dir = self._make_storage_dir()

        seq = self._buffer_swa_seq()
        self._produce_buffer_l3(storage_dir, seq)
        split_at = len(seq) - page_size

        cons, cons_alloc, cons_rtp = self._build_buffer_hicache_fixture(storage_dir)

        # The tree holds the head alone, SWA-tombstoned. It is a leaf, so it is
        # the victim the tail's evict-before-alloc would pick.
        value = self._alloc(cons_alloc, split_at)
        cons.insert(
            InsertParams(
                key=RadixKey(array("q", seq[:split_at])),
                value=value[:split_at],
                component_evicted_seqlens={ComponentType.SWA: split_at},
            )
        )

        req_id = CacheRequestHandle("adopt-under-evict", 0)
        cons.prefetch_from_storage(
            req_id, cons.root_node_handle(), array("q", seq), None, None
        )
        self._pump_hicache_until(
            cons,
            lambda: (
                cons.check_prefetch_progress(req_id)
                and cons.buffer_pipeline.has_staged(req_id)
            ),
            "prefetch did not stage",
        )
        cons.pop_prefetch_loaded_tokens(req_id)

        cons.buffer_pipeline.release_anchor_lock(req_id)
        self.assertEqual(cons.buffer_pipeline.anchor_locks, {})
        ballast = cons_alloc.full_attn_allocator.alloc(cons_alloc.full_available_size())
        self.assertIsNotNone(ballast)
        self.addCleanup(cons_alloc.full_attn_allocator.free, ballast)

        def full_accounted():
            return (
                cons_alloc.full_available_size()
                + cons.full_evictable_size()
                + cons.full_protected_size()
            )

        accounted0 = full_accounted()
        self._consume_staged_prefetch(cons, req_id, prefix_len=0)

        self.assertEqual(accounted0, full_accounted(), "a FULL page is free and owned")
        live = match_prefix(cons, seq)
        self.assertEqual(live.full_kv_hit_length, split_at)
        cons.sanity_check()

    @requires_hicache
    def test_buffer_only_load_back_fail_stops_on_post_check_overlap(self):
        """If the tree mutates between the pre-check and the insert (simulated
        via cc.load), consumption must fail-stop rather than hand out slots a
        queued H2D no longer owns."""
        storage_dir = self._make_storage_dir()

        seq = self._buffer_swa_seq()
        self._produce_buffer_l3(storage_dir, seq)

        cons, cons_alloc, cons_rtp = self._build_buffer_hicache_fixture(storage_dir)

        req_id = CacheRequestHandle("post-check-overlap", 0)
        cons.prefetch_from_storage(
            req_id, cons.root_node_handle(), array("q", seq), None, None
        )
        self._pump_hicache_until(
            cons,
            lambda: (
                cons.check_prefetch_progress(req_id)
                and cons.buffer_pipeline.has_staged(req_id)
            ),
            "prefetch did not stage",
        )
        cons.pop_prefetch_loaded_tokens(req_id)

        from sglang.srt.mem_cache.base_prefix_cache import InitLoadBackParams

        real_load = cons.cache_controller.load

        def adversarial_load(*args, **kwargs):
            # Mutate the tree after the pre-check has already passed.
            self._insert(cons, cons_alloc, cons_rtp, seq)
            return real_load(*args, **kwargs)

        f = cons.buffer_pipeline.staged_prefetches[req_id]
        req = self._make_req(cons.req_to_token_pool)
        req.rid = req_id.rid
        req.cache_request_handle = req_id
        req.extra_key = None
        req.cache_salt = None
        req.prefix_len = 0
        req.last_node = cons.root_node_handle()
        self.assertTrue(cons.buffer_pipeline.prepare_staged_prefetch(req))
        with mock.patch.object(cons.cache_controller, "load", adversarial_load):
            with self.assertRaisesRegex(RuntimeError, "ownership violation"):
                cons.init_load_back(
                    InitLoadBackParams(
                        best_match_node=None, host_hit_length=f.num_tokens, req=req
                    )
                )

    @requires_hicache
    @requires_ps1_window4
    def test_buffer_only_load_back_trims_head_published_by_sibling(self):
        """A sibling publishing the span head after enqueue must not drop the staged
        fetch; consumption splices the tail beyond the live prefix and the ack frees
        the whole bounce, trimmed head included."""
        # Layout-independent; pinned to one config to bound GPU memory.
        storage_dir = self._make_storage_dir()

        with self.subTest(span="over-window"):
            self._assert_sibling_head_is_trimmed(
                storage_dir, self._buffer_swa_seq(), window_sized=False
            )
        with self.subTest(span="exact-window"):
            seq = self._make_seq(
                5000, self.cfg.sliding_window_size // self.cfg.page_size
            )
            self._assert_sibling_head_is_trimmed(storage_dir, seq, window_sized=True)

    @requires_hicache
    @requires_ps1_window4
    def test_buffer_only_plan_frees_covered_hold(self):
        """A hold whose whole span became device-resident can never splice:
        the surface-time plan must report (0, 0) and free it (bounce, anchor
        pin, occupancy) — a kept hold would leak, since admission without a
        host hit never calls init_load_back."""
        # Layout-independent; pinned to one config to bound GPU memory.
        storage_dir = self._make_storage_dir()

        seq = self._buffer_swa_seq()
        self._produce_buffer_l3(storage_dir, seq)

        cons, cons_alloc, cons_rtp = self._build_buffer_hicache_fixture(storage_dir)
        avail0 = self._host_avail_sizes(cons)

        req_id = CacheRequestHandle("covered-hold", 0)
        cons.prefetch_from_storage(
            req_id, cons.root_node_handle(), array("q", seq), None, None
        )
        self._pump_hicache_until(
            cons,
            lambda: (
                cons.check_prefetch_progress(req_id)
                and cons.buffer_pipeline.has_staged(req_id)
            ),
            "prefetch did not stage",
        )
        cons.pop_prefetch_loaded_tokens(req_id)
        self._insert(cons, cons_alloc, cons_rtp, seq)

        live = match_prefix(cons, seq)
        req = self._make_req(cons.req_to_token_pool)
        req.rid = req_id.rid
        req.cache_request_handle = req_id
        req.prefix_len = live.device_prefix_len
        req.last_node = live.last_device_node
        self.assertTrue(cons.buffer_pipeline.prepare_staged_prefetch(req))
        self.assertEqual(
            (
                req.host_hit_length,
                window_hit(req),
            ),
            (0, 0),
        )
        self.assertFalse(cons.buffer_pipeline.has_staged(req_id))
        self.assertEqual(cons.buffer_pipeline.anchor_locks, {})
        self.assertEqual(cons.cache_controller.prefetch_tokens_occupied, 0)
        self.assertEqual(self._host_avail_sizes(cons), avail0)
        self.assertTrue(cons.buffer_pipeline.prepare_staged_prefetch(req))
        self.assertIsNone(req.staged_prefetch_plan)
        cons.sanity_check()

    @requires_hicache
    @requires_ps1_window4
    def test_buffer_only_hit_commit_cancels_device_covered_fetch(self):
        """A sibling that publishes the span while the storage hit query is
        in flight makes the fetch unconsumable; the IO-commit gate must
        cancel it BEFORE the bounce alloc and the storage read (counted as
        declined_device_covered), leaving no staging or occupancy behind."""
        # Layout-independent; pinned to one config to bound GPU memory.
        storage_dir = self._make_storage_dir()

        seq = self._buffer_swa_seq()
        self._produce_buffer_l3(storage_dir, seq)

        cons, cons_alloc, cons_rtp = self._build_buffer_hicache_fixture(storage_dir)
        avail0 = self._host_avail_sizes(cons)
        stats = cons._prefetch_outcome_stats

        req_id = CacheRequestHandle("covered-at-commit", 0)
        cons.prefetch_from_storage(
            req_id, cons.root_node_handle(), array("q", seq), None, None
        )
        # Wait for the hit verdict WITHOUT draining it (the drain is the
        # scheduler-thread IO commit under test).
        deadline = time.time() + 10.0
        while (
            cons.cache_controller.prefetch_hit_queue.qsize() == 0
            and time.time() < deadline
        ):
            time.sleep(0.01)
        self.assertGreater(cons.cache_controller.prefetch_hit_queue.qsize(), 0)

        self._insert(cons, cons_alloc, cons_rtp, seq)
        cons.drain_storage_control_queues()

        self.assertEqual(stats["declined_device_covered"], 1)
        self.assertNotIn(req_id, cons.ongoing_prefetch)
        self.assertFalse(cons.buffer_pipeline.has_staged(req_id))
        self.assertTrue(cons.check_prefetch_progress(req_id))
        self.assertEqual(cons.cache_controller.prefetch_tokens_occupied, 0)
        self.assertNotIn(req_id.rid, cons.storage_prefetch_retries._pending)
        # Aux staging released during the drain lands on queues sized before
        # it; a second drain flushes them.
        cons.drain_storage_control_queues()
        self.assertEqual(self._host_avail_sizes(cons), avail0)
        cons.sanity_check()

    def _stage_buffer_mid_tree_hit(self, storage_dir, suffix_pages):
        """A buffer-mode consumer holding one window on device, with a staged
        L3 hit for the next ``suffix_pages`` pages."""
        sw_pages = self.cfg.sliding_window_size // self.cfg.page_size
        seq_a = self._make_seq(1, sw_pages)
        seq_ab = seq_a + self._make_seq(900, suffix_pages)
        self._produce_buffer_l3(storage_dir, seq_ab)
        cons, alloc, rtp = self._build_buffer_hicache_fixture(storage_dir)
        self._insert(cons, alloc, rtp, seq_a)
        anchor = match_prefix(cons, seq_a).last_device_node
        req_id = CacheRequestHandle(f"mid-tree-{suffix_pages}", 0)
        cons.prefetch_from_storage(
            req_id,
            anchor,
            array("q", seq_ab[len(seq_a) :]),
            cons.get_last_hash_value(anchor),
            None,
            matched_prefix_tokens=list(seq_a),
        )
        self._pump_hicache_until(
            cons,
            lambda: (
                cons.check_prefetch_progress(req_id)
                and cons.buffer_pipeline.has_staged(req_id)
            ),
            "mid-tree prefetch did not stage",
        )
        return cons, req_id, seq_a, seq_ab

    @requires_hicache
    @requires_swa
    def test_buffer_only_hit_restores_a_window_shorter_than_full(self):
        """At the root a hit shorter than a window is the sequence's whole SWA;
        under a device anchor a window shorter than full takes its head from the
        anchor path's own SWA."""
        window = self.cfg.sliding_window_size
        if window <= self.cfg.page_size or window % self.cfg.page_size:
            self.skipTest("needs a window of two or more whole pages")
        sw_pages = window // self.cfg.page_size
        storage_dir = self._make_storage_dir()

        with self.subTest(anchor="root"):
            seq = self._make_seq(5000, sw_pages - 1)
            self._produce_buffer_l3(storage_dir, seq)
            cons, _, _ = self._build_buffer_hicache_fixture(storage_dir)
            req_id = CacheRequestHandle("root", 0)
            cons.prefetch_from_storage(
                req_id, cons.root_node_handle(), array("q", seq), None, None
            )
            self._pump_hicache_until(
                cons,
                lambda: (
                    cons.check_prefetch_progress(req_id)
                    and cons.buffer_pipeline.has_staged(req_id)
                ),
                "root prefetch did not stage",
            )
            spliced = self._consume_staged_prefetch(cons, req_id)
            self.assertEqual(int(spliced.numel()), len(seq))
            self.assertEqual(match_prefix(cons, seq).device_prefix_len, len(seq))
            cons.sanity_check()

        for suffix_pages in (sw_pages - 1, sw_pages):
            with self.subTest(anchor="mid-tree", suffix_pages=suffix_pages):
                cons, req_id, _, seq_ab = self._stage_buffer_mid_tree_hit(
                    storage_dir, suffix_pages
                )
                staged = cons.buffer_pipeline.staged_prefetches[req_id]
                self.assertEqual(
                    sum(
                        len(t.host_indices)
                        for t in staged.aux_xfers
                        if t.name == PoolName.SWA and t.host_indices is not None
                    ),
                    suffix_pages * self.cfg.page_size,
                )
                spliced = self._consume_staged_prefetch(cons, req_id)
                self.assertEqual(
                    int(spliced.numel()), suffix_pages * self.cfg.page_size
                )
                self.assertEqual(
                    match_prefix(cons, seq_ab).device_prefix_len, len(seq_ab)
                )
                cons.sanity_check()

    @requires_hicache
    @requires_swa
    def test_buffer_only_sub_window_hit_refetches_when_its_window_head_is_evicted(
        self,
    ):
        """A staged hold pins FULL only, so the anchor path's SWA can go while a
        sub-window hit waits; admission then refetches instead of splicing a
        window without its head."""
        window = self.cfg.sliding_window_size
        if window <= self.cfg.page_size or window % self.cfg.page_size:
            self.skipTest("needs a window of two or more whole pages")
        sw_pages = window // self.cfg.page_size
        cons, req_id, seq_a, _ = self._stage_buffer_mid_tree_hit(
            self._make_storage_dir(), sw_pages - 1
        )
        cons.evict(
            EvictParams(
                window_num_tokens={
                    cons.window_sub_pool_of_slot(ComponentType.SWA): len(seq_a)
                }
            )
        )
        staged = cons.buffer_pipeline.staged_prefetches[req_id]
        req = self._make_req(cons.req_to_token_pool)
        req.rid = req_id.rid
        req.cache_request_handle = req_id
        req.prefix_len = match_prefix(cons, staged.key_tokens).device_prefix_len
        self.assertLess(req.prefix_len, len(seq_a))

        self.assertFalse(cons.buffer_pipeline.prepare_staged_prefetch(req))
        self.assertFalse(cons.buffer_pipeline.has_staged(req_id))
        self.assertIsNone(req.staged_prefetch_plan)
        cons.sanity_check()

    def test_tp_swa_prefetch_dropped_when_peer_misses(self):
        setup = self._setup_swa_tp_prefetch()
        if setup is None:
            return
        storage_dir, seq = setup

        cons, _, _ = self._l3_consumer(storage_dir)
        cons.tp_world_size = 2
        self._patch_tp_prefetch_sync(cons, drop_swa=True)
        avail_before = cons.swa_kv_pool_host.available_size()
        self._consume_prefetch(cons, seq, CacheRequestHandle("drop", 0))

        m = match_prefix(cons, seq)
        self.assertEqual(m.host_hit_length, 0)
        self.assertFalse(
            self._swa_host_on_path(cons, seq), "SWA must be dropped when a peer misses"
        )
        cons.drain_storage_control_queues()  # Drain the release queue.
        self.assertEqual(cons.swa_kv_pool_host.available_size(), avail_before)
        cons.sanity_check()

    def test_tp_swa_prefetch_adopted_when_peer_present(self):
        setup = self._setup_swa_tp_prefetch()
        if setup is None:
            return
        storage_dir, seq = setup

        cons, _, _ = self._l3_consumer(storage_dir)
        cons.tp_world_size = 2
        self._patch_tp_prefetch_sync(cons, drop_swa=False)  # peer == local
        self._consume_prefetch(cons, seq, CacheRequestHandle("keep", 0))

        m = match_prefix(cons, seq)
        self.assertEqual(m.host_hit_length, len(seq))
        self.assertTrue(
            self._swa_host_on_path(cons, seq),
            "SWA must be adopted when all ranks have it",
        )
        cons.sanity_check()

    @requires_full_swa_ps1
    def test_prepare_prefetch_swa(self):
        cache, _, _ = self._build_hicache_fixture()
        sw = cache.sliding_window_size
        swa = cache.components[ComponentType.SWA]
        avail = cache.swa_kv_pool_host.available_size()
        self.assertEqual(
            swa.prepare_prefetch(
                cache.root_node_handle(), prefetch_tokens=0
            ).staging_tokens,
            0,
        )
        # below a full window at the ROOT anchor -> the whole sequence is its
        # own trailing window (sub-window prompts stay reusable via storage)
        self.assertEqual(
            swa.prepare_prefetch(
                cache.root_node_handle(), prefetch_tokens=sw - 1
            ).staging_tokens,
            sw - 1,
        )
        self.assertEqual(
            swa.prepare_prefetch(
                cache.root_node_handle(), prefetch_tokens=sw
            ).staging_tokens,
            sw,
        )
        self.assertEqual(
            cache.components[ComponentType.FULL]
            .prepare_prefetch(cache.root_node_handle(), prefetch_tokens=sw)
            .staging_tokens,
            0,
        )
        # Sizing holds no host memory: the window is allocated at hit time, so
        # a query in flight (hit or miss) never occupies the SWA host pool.
        self.assertEqual(cache.swa_kv_pool_host.available_size(), avail)
        self.assertEqual(int(swa.alloc_prefetch_staging(sw).numel()), sw)

    @requires_swa_only
    @requires_hicache
    def test_buffer_only_hit_parks_on_swa_staging_shortfall(self):
        """A hit whose SWA window cannot be staged parks whole, holding no host
        memory, and launches once the pool frees."""
        storage_dir = self._make_storage_dir()
        seq = self._buffer_swa_seq()
        self._produce_buffer_l3(storage_dir, seq)
        cons, _, _ = self._build_buffer_hicache_fixture(storage_dir)
        pool = cons.swa_kv_pool_host
        avail = pool.available_size()
        real_alloc = pool.alloc
        # Both attempts of the first hit-time alloc fail (the second follows
        # the host evict); the next drain's attempt succeeds.
        shortfalls = [None, None]

        def alloc(num_tokens):
            if shortfalls:
                return shortfalls.pop()
            return real_alloc(num_tokens)

        with mock.patch.object(pool, "alloc", side_effect=alloc):
            cons.prefetch_from_storage(
                CacheRequestHandle("r", 0),
                cons.root_node_handle(),
                array("q", seq),
                None,
                None,
            )
            self.assertEqual(pool.available_size(), avail)
            self._pump_hicache_until(
                cons,
                lambda: bool(cons.buffer_pipeline.pending_hit_allocs),
                "hit was not parked on the SWA staging shortfall",
            )
            self.assertIn(CacheRequestHandle("r", 0), cons.ongoing_prefetch)
            self.assertEqual(cons._prefetch_outcome_stats["declined_rate_limited"], 1)
            self.assertEqual(pool.available_size(), avail)
        self._run_prefetch_to_completion(cons, CacheRequestHandle("r", 0))
        cons.drain_storage_control_queues()
        m = match_prefix(cons, seq)
        self.assertEqual(m.device_prefix_len, len(seq))
        cons.sanity_check()

    @requires_swa_only
    @requires(
        lambda cfg: cfg.sliding_window_size > cfg.page_size,
        "the window must reach past the leaf's own page",
    )
    def test_swa_backup_reaches_device_ancestor_in_cache_mode_only(self):
        """Cache mode carries a leaf's SWA window into the device-only parent;
        buffer mode writes each node's SWA under its own pages."""
        cache, allocator, req_to_token_pool = self._build_hicache_fixture()
        chain = self._build_chain_pages(cache, allocator, req_to_token_pool, 2)
        if len(chain) < 2:
            self.skipTest("chain too short")
        parent, leaf = chain[-2], chain[-1]
        write_backup(cache, leaf, write_back=True)
        cache.writing_check(write_back=True)
        self.assertIsNotNone(node_host_value(cache, leaf, ComponentType.SWA))
        self.assertIsNotNone(node_host_value(cache, parent, ComponentType.SWA))
        self.assertIsNone(node_host_value(cache, parent, ComponentType.FULL))

        cache, allocator, req_to_token_pool = self._build_buffer_hicache_fixture(
            self._make_storage_dir()
        )
        chain = self._build_chain_pages(cache, allocator, req_to_token_pool, 2)
        parent, leaf = chain[-2], chain[-1]
        write_backup(cache, leaf)
        swa_keys = {
            intent.snapshot.node_id: list(intent.keys)
            for intent in cache.buffer_pipeline.pending_write_queue
            if intent.pool == PoolName.SWA
        }
        self.assertEqual(swa_keys[leaf], cache.tree_core.get_hash_values(leaf))
        self._drain_buffer_writes(cache)
        cache.sanity_check()

    @requires_hicache
    def test_write_back_prefetch_looks_up_storage_below_a_device_anchor(self):
        """A write-back tree holds a prefix on device only, with no host copy;
        the scheduler still looks up L3 for the rest of the prompt, which another
        writer may have stored."""
        storage_dir = self._make_storage_dir()
        base = self._make_seq(1, 2)
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        self._init_hicache(
            cache,
            write_policy="write_back",
            storage_backend="file",
            storage_dir=storage_dir,
            prefetch_threshold=1,
        )
        self._insert(cache, allocator, req_to_token_pool, base)
        self.assertFalse(cache.is_backuped(match_prefix(cache, base).last_device_node))

        req = Req(
            rid="device-anchor-req",
            origin_input_text="",
            origin_input_ids=array("q", base + self._make_seq(500, 2)),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
        )
        Scheduler._prefetch_kvcache(
            SimpleNamespace(
                tree_cache=cache,
                enable_hicache_storage=True,
                enable_lmcache=False,
                enable_unified_cache_external_linker=False,
            ),
            req,
        )

        self.assertEqual(req.storage_prefetch_last_match_len, len(base))
        self.assertIn(req.cache_request_handle, cache.ongoing_prefetch)
        cache.finish(req.cache_request_handle, CacheRequestOutcome.ABORT)


define_config_test_classes(UnifiedRadixCacheStorageSuite, globals())


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestBufferLoadBackOwnershipCheck(CustomTestCase):
    def test_ownership_mismatch_raises_at_the_ack(self):
        """One differing row raises at the ack, after the queued compare ran."""
        if not is_pin_memory_available("cuda"):
            self.skipTest("without pinned memory the flag copy waits for the GPU")
        pipeline = BufferModePipeline.__new__(BufferModePipeline)
        pipeline._ownership_checks = {}
        canonical = torch.arange(64, device="cuda")
        # Equal rows pass; this also loads the compare's kernels before the stall.
        pipeline._check_ownership(-2, canonical, canonical.clone(), "violation")
        pipeline._verify_ownership(-2)
        moved = canonical.clone()
        moved[5] += 1
        torch.cuda.synchronize()
        torch.cuda._sleep(GPU_STALL_CYCLES)
        pipeline._check_ownership(-1, canonical, moved, "violation")
        self.assertFalse(
            torch.cuda.current_stream().query(), "the check waited for the GPU"
        )
        copied = pipeline._ownership_checks[-1].copied
        with self.assertRaisesRegex(RuntimeError, "violation"):
            pipeline._verify_ownership(-1)
        self.assertTrue(copied.query(), "the ack read the flag before the compare ran")
        self.assertFalse(pipeline._ownership_checks)


@unittest.skipUnless(torch.cuda.is_available(), "cache fixtures need CUDA")
class TestUnifiedTreeCoreSWAPrefetchBackends(UnifiedRadixCacheFixtures, CustomTestCase):
    cfg = CacheConfig(
        components=(ComponentType.FULL, ComponentType.SWA), sliding_window_size=4
    )

    def test_mid_tree_sub_window_swa_prefetch_is_attached(self):
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        prefix = [1, 2]
        self._insert(cache, allocator, req_to_token_pool, prefix)
        anchor = match_prefix(cache, prefix).last_device_node

        cache.tree_core.is_write_back = True
        suffix = [3, 4]
        insert_result = cache.tree_core.insert_host(
            anchor,
            RadixKey(array("q", suffix)),
            torch.tensor([100, 101], dtype=torch.int64),
            ["h3", "h4"],
        )
        self.assertIsNotNone(insert_result.inserted_host_node)

        swa_host_indices = torch.tensor([30, 31], dtype=torch.int64)
        actions = []
        cache.tree_core.commit_hicache_transfers(
            anchor,
            CacheTransferPhase.PREFETCH,
            {
                ComponentType.SWA: [
                    PoolTransfer(
                        name=PoolName.SWA,
                        host_indices=swa_host_indices,
                    )
                ]
            },
            cache_actions=actions,
            insert_result=insert_result,
            pool_storage_result=PoolTransferResult(
                kv_hit_pages=len(suffix),
                extra_pool_hit_pages={PoolName.SWA: len(suffix)},
            ),
        )

        self.assertTrue(
            torch.equal(
                node_host_value(
                    cache, insert_result.inserted_host_node, ComponentType.SWA
                ),
                swa_host_indices,
            )
        )
        self.assertEqual(actions, [])


class TestPrefetchCommitOrdering(CustomTestCase):
    """The prefetch commit's action ordering (mock-based)."""

    def test_hybrid_prefetch_rejects_partial_host_allocation(self):
        from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
            HybridCacheController,
        )

        for component, pool in (
            (ComponentType.SWA, PoolName.SWA),
            (ComponentType.MAMBA, PoolName.MAMBA),
        ):
            with self.subTest(component=component):
                cache = mock.MagicMock()
                cache.host_memory_mode = "cache"
                cache.page_size = 4
                cache.prefetch_threshold = 4
                cache._prefetch_rotation_base.return_value = None
                cc = cache.cache_controller
                cc.page_size = cache.page_size
                cc.mem_pool_host.anchor_entry.host_pool = object()
                cc.mem_pool_host.available_size.return_value = 4
                cc.prefetch_hit_queue = Queue()
                cc.prefetch_buffer = Queue()
                cc.allocate_storage_hit = (
                    HybridCacheController.allocate_storage_hit.__get__(cc)
                )

                # A full hit cannot fit, but a page-sized partial allocation can.
                def allocate_host_buffers(operation, num_tokens):
                    return list(range(num_tokens)) if num_tokens <= 4 else None

                cc.alloc_prefetch_host_buffers.side_effect = allocate_host_buffers
                operation = mock.Mock()
                operation.handle = CacheRequestHandle("hybrid-capacity", 0)
                operation.storage_start = 4
                operation.storage_hit_count = 8
                operation.hash_value = ["h1", "h2"]
                operation.host_indices = None
                operation.is_terminated.return_value = False
                cache.ongoing_prefetch = {
                    operation.handle: _OngoingPrefetch(
                        anchor_node_id=0,
                        prefetch_key=RadixKey(array("q", range(8))),
                        host_indices=None,
                        operation=operation,
                        anchor_lock_params=None,
                        comp_xfers={component: [PoolTransfer(name=pool)]},
                    )
                }
                cc.prefetch_hit_queue.put(operation)

                UnifiedRadixCache._drain_storage_control_queues_impl(
                    cache,
                    n_storage_hit=1,
                    n_ack_prefetch=0,
                    n_backup=0,
                    n_release=0,
                    extra_release_counts=None,
                    log_metrics=False,
                )

                self.assertEqual(
                    cc.alloc_prefetch_host_buffers.call_args_list,
                    [mock.call(operation, 8), mock.call(operation, 8)],
                )
                self.assertTrue(cc.prefetch_buffer.empty())
                self.assertIsNone(operation.host_indices)
                self.assertEqual(operation.storage_hit_count, 8)
                self.assertEqual(operation.hash_value, ["h1", "h2"])
                cache._alloc_prefetch_aux_staging.assert_not_called()
                cache._finish_storage_prefetch.assert_called_once_with(
                    operation.handle, fulfilled_tokens=0, reason="host_capacity"
                )
                cache.revoke_pending_prefetch.assert_called_once_with(operation.handle)
                cache.storage_prefetch_retries.poll_miss.assert_called_once_with(
                    operation.handle.rid, 12
                )

    def test_prefetch_commit_applies_host_insert_actions_before_transfers(self):
        """The prefetch commit applies the host-insert walk's actions before
        commit_hicache_transfers, whose emissions ride a fresh list."""
        cache = mock.MagicMock()
        cache.page_size = 1
        cache.enable_storage_metrics = False
        cache.buffer_pipeline = None  # cache-mode commit path
        cache._is_pp_ticketed.return_value = False
        walk_action = object()
        insert_result = mock.MagicMock()
        insert_result.cache_actions = [walk_action]
        insert_result.prefix_len = 4
        insert_result.host_insert_dropped = False
        cache.tree_core.insert_host.return_value = insert_result
        operation = mock.MagicMock()
        operation.handle = CacheRequestHandle("req", 0)
        operation.request_id = "req"
        operation.completed_tokens = 8
        cache.ongoing_prefetch = {
            operation.handle: _OngoingPrefetch(
                7,
                list(range(8)),
                list(range(100, 108)),
                operation,
                None,
                {},
            )
        }
        cache.cache_controller.terminate_prefetch.return_value = (
            8,
            [f"h{i}" for i in range(8)],
        )
        cache._check_hybrid_prefetch_result.return_value = 8
        cache.cache_controller.prefetch_tokens_occupied = 100
        cache.prefetch_loaded_tokens_by_reqid = {}
        cache._can_terminate_prefetch.return_value = True
        cache.pp_rank = 0

        order = mock.MagicMock()
        applied = []

        def record_apply(actions):
            applied.append(list(actions))
            actions.clear()

        order.apply.side_effect = record_apply
        cache._apply_cache_actions = order.apply
        cache.tree_core.commit_hicache_transfers = order.commit

        def _handle_prefetch_result(operation):
            UnifiedRadixCache._handle_prefetch_result(cache, operation)

        cache._handle_prefetch_result = _handle_prefetch_result

        self.assertTrue(
            UnifiedRadixCache.check_prefetch_progress(
                cache, CacheRequestHandle("req", 0)
            )
        )

        self.assertEqual([c[0] for c in order.mock_calls], ["apply", "commit", "apply"])
        self.assertEqual(applied[0], [walk_action])
        self.assertIsNot(
            order.commit.call_args.kwargs["cache_actions"], insert_result.cache_actions
        )
        self.assertEqual(cache.ongoing_prefetch, {})


class TestUnifiedRadixPrefetchCorruption(
    UnifiedRadixPrefetchCorruptionFixtures, CustomTestCase
):
    """Prefetch must not hang a backed-up host child under an un-backed-up parent
    (breaks "child backed up => parent backed up"); the refill is dropped."""

    ps = 16
    cfg = CacheConfig(
        page_size=ps,
        components=(ComponentType.FULL,),
        kv_size=4096,
        max_context_len=4096,
    )

    def test_prefetch_refill_under_unbacked_parent_is_dropped(self):
        cache, allocator, _ = build_fixture(self.cfg)
        self._init_hicache(cache)

        parent_id = self._insert_device(
            cache, allocator, list(range(1, 1 + 3 * self.ps))
        )
        self.assertFalse(cache.tree_core.is_backuped(parent_id))

        child = self._attach_host_child(cache, parent_id, start_token=1000)
        self.assertIsNone(child)
        self.assertEqual(len(cache.tree_core.get_child_node_ids(parent_id)), 0)
        cache.sanity_check()

    def test_dropped_prefetch_releases_all_host_resources(self):
        """The caller owns every completed buffer when host insertion drops."""
        cache, allocator, _ = build_fixture(self.cfg)
        self._init_hicache(cache)
        cache.enable_storage_metrics = True
        cache.storage_metrics_collector = mock.Mock()

        parent_id = self._insert_device(
            cache, allocator, list(range(1, 1 + 3 * self.ps))
        )
        prefetch_key = RadixKey(
            array("q", list(range(1000, 1000 + 2 * self.ps)))
        ).page_aligned(self.ps)
        completed_tokens = len(prefetch_key)
        host_indices = cache.cache_controller.mem_pool_host.alloc(completed_tokens)
        self.assertIsNotNone(host_indices)

        swa_transfer = PoolTransfer(
            name=PoolName.SWA,
            host_indices=torch.arange(self.ps, dtype=torch.int64),
        )
        mamba_transfer = PoolTransfer(
            name=PoolName.MAMBA,
            host_indices=torch.arange(1, dtype=torch.int64),
        )
        comp_xfers = {
            ComponentType.SWA: [swa_transfer],
            ComponentType.MAMBA: [mamba_transfer],
        }

        operation = mock.Mock()
        operation.host_indices = host_indices
        operation.completed_tokens = completed_tokens
        operation.pool_storage_result = PoolTransferResult(
            kv_hit_pages=completed_tokens // self.ps,
            extra_pool_hit_pages={
                PoolName.SWA: 1,
                PoolName.MAMBA: 1,
            },
        )
        anchor_lock_params = cache.inc_host_lock_ref(parent_id).to_dec_params()
        req_id = CacheRequestHandle("drop-all-resources", 0)
        operation.handle = req_id
        operation.request_id = req_id.rid
        cache.ongoing_prefetch[req_id] = _OngoingPrefetch(
            parent_id,
            prefetch_key,
            host_indices,
            operation,
            anchor_lock_params,
            comp_xfers,
        )
        cache._record_storage_prefetch_hit(req_id, completed_tokens)
        cache.cache_controller.prefetch_tokens_occupied = completed_tokens
        hashes = [f"h{i}" for i in range(completed_tokens // self.ps)]
        operation.hash_value = hashes

        with (
            mock.patch.object(cache, "_can_terminate_prefetch", return_value=True),
            # Isolate the drop-release branch under test from the hybrid-sync
            # step: treat the whole fetched prefix as usable so the insert runs.
            mock.patch.object(
                cache,
                "_check_hybrid_prefetch_result",
                return_value=completed_tokens,
            ),
            mock.patch.object(
                cache.cache_controller,
                "terminate_prefetch",
                return_value=(completed_tokens, hashes),
            ),
            # No storage backend in this fixture, so the real release queues
            # don't exist; assert on the release call instead of draining them.
            mock.patch.object(
                cache.cache_controller, "append_host_mem_release"
            ) as release,
            mock.patch.object(operation, "is_terminated", return_value=False),
            mock.patch.object(
                cache.tree_core, "commit_hicache_transfers"
            ) as commit_hicache_transfers,
        ):
            self.assertTrue(cache.check_prefetch_progress(req_id))

        commit_hicache_transfers.assert_not_called()
        self.assertEqual(cache.pop_prefetch_loaded_tokens(req_id), 0)
        self.assertEqual(len(cache.tree_core.get_child_node_ids(parent_id)), 0)

        drop_releases = [
            call
            for call in release.call_args_list
            if call.kwargs.get("extra_pools") is not None
        ]
        self.assertEqual(len(drop_releases), 1)
        self.assertTrue(
            torch.equal(
                drop_releases[0].kwargs["host_indices"],
                host_indices[:completed_tokens],
            )
        )
        self.assertIs(drop_releases[0].kwargs["extra_pools"][0], swa_transfer)
        self.assertIs(drop_releases[0].kwargs["extra_pools"][1], mamba_transfer)
        cache.storage_metrics_collector.log_storage_prefetch_hit_tokens.assert_called_once_with(
            completed_tokens
        )
        cache.storage_metrics_collector.log_storage_prefetch_unfulfilled_tokens.assert_called_once_with(
            completed_tokens, "dropped"
        )

        cache.sanity_check()

    def test_prefetch_over_already_cached_span_reports_already_cached(self):
        """A span another request cached during the read is freed as a duplicate
        and reported; only the new tail is credited as loaded from storage."""
        cache, allocator, _ = build_fixture(self.cfg)
        self._init_hicache(cache)
        cache.enable_storage_metrics = True
        cache.storage_metrics_collector = mock.Mock()

        parent_id = self._insert_device(
            cache, allocator, list(range(1, 1 + 3 * self.ps))
        )
        self.assertGreater(write_backup(cache, parent_id), 0)
        # Another request lands the first two pages of the span on host first.
        cached_id = self._attach_host_child(cache, parent_id, start_token=1000)
        self.assertIsNotNone(cached_id)
        cached_tokens = 2 * self.ps

        prefetch_key = RadixKey(
            array("q", list(range(1000, 1000 + 3 * self.ps)))
        ).page_aligned(self.ps)
        completed_tokens = len(prefetch_key)
        host_indices = cache.cache_controller.mem_pool_host.alloc(completed_tokens)
        self.assertIsNotNone(host_indices)
        host_used = cache.cache_controller.mem_pool_host.size - (
            cache.cache_controller.mem_pool_host.available_size()
        )

        operation = mock.Mock()
        operation.host_indices = host_indices
        operation.completed_tokens = completed_tokens
        operation.storage_start = 0
        operation.pool_storage_result = PoolTransferResult(
            kv_hit_pages=completed_tokens // self.ps, extra_pool_hit_pages={}
        )
        anchor_lock_params = cache.inc_host_lock_ref(parent_id).to_dec_params()
        req_id = CacheRequestHandle("already-cached", 0)
        operation.handle = req_id
        operation.request_id = req_id.rid
        cache.ongoing_prefetch[req_id] = _OngoingPrefetch(
            parent_id,
            prefetch_key,
            host_indices,
            operation,
            anchor_lock_params,
            {},
        )
        cache._record_storage_prefetch_hit(req_id, completed_tokens)
        cache.cache_controller.prefetch_tokens_occupied = completed_tokens
        hashes = [f"h{i}" for i in range(completed_tokens // self.ps)]
        operation.hash_value = hashes

        with (
            mock.patch.object(cache, "_can_terminate_prefetch", return_value=True),
            mock.patch.object(
                cache,
                "_check_hybrid_prefetch_result",
                return_value=completed_tokens,
            ),
            mock.patch.object(
                cache.cache_controller,
                "terminate_prefetch",
                return_value=(completed_tokens, hashes),
            ),
            mock.patch.object(operation, "is_terminated", return_value=False),
        ):
            self.assertTrue(cache.check_prefetch_progress(req_id))

        self.assertEqual(
            cache.pop_prefetch_loaded_tokens(req_id), completed_tokens - cached_tokens
        )
        # The duplicate head goes back to the host pool; the tail stays in the tree.
        self.assertEqual(
            cache.cache_controller.mem_pool_host.size
            - cache.cache_controller.mem_pool_host.available_size(),
            host_used - cached_tokens,
        )
        cache.storage_metrics_collector.log_prefetched_tokens.assert_called_once_with(
            completed_tokens
        )
        cache.storage_metrics_collector.log_storage_prefetch_unfulfilled_tokens.assert_called_once_with(
            cached_tokens, "already_cached"
        )

        cache.sanity_check()

    def test_write_through_eviction_counts_unbacked_tokens(self):
        cache, allocator, _ = build_fixture(self.cfg)
        self._init_hicache(cache)
        cache.metrics_collector = mock.Mock()

        seq = list(range(1, 1 + 2 * self.ps))
        self._insert_device(cache, allocator, seq)
        result = cache.evict(EvictParams(num_tokens=len(seq)))

        self.assertGreaterEqual(result.num_tokens_evicted, len(seq))
        cache.metrics_collector.increment_dropped_tokens.assert_called_once_with(
            num_tokens=len(seq),
            reason="write_through_unbacked_eviction",
            pool=PoolName.KV.value,
        )
        cache.sanity_check()

    def test_prefetch_refill_kept_under_unbacked_parent_in_write_back(self):
        """Write-back keeps the refill (it has no backed-up-parent requirement)."""
        cache, allocator, _ = build_fixture(self.cfg)
        self._init_hicache(cache, write_policy="write_back")

        parent_id = self._insert_device(
            cache, allocator, list(range(1, 1 + 3 * self.ps))
        )
        child = self._attach_host_child(cache, parent_id, start_token=1000)
        self.assertIsNotNone(child)
        cache.sanity_check()


class TestUnifiedRadixCacheStorageAttachBackfill(
    UnifiedRadixCacheStorageAttachBackfillFixtures, CustomTestCase
):
    """Enabling storage must hash nodes that predate it: page hashes chain off the
    parent, so an unhashed parent yields keys that alias unrelated requests."""

    cfg = CacheConfig(
        page_size=4,
        components=(ComponentType.FULL,),
        kv_size=64,
        max_context_len=64,
    )

    prefix_tokens = array("q", [1, 2, 3, 4, 5, 6, 7, 8])
    suffix_tokens = array("q", [9, 10, 11, 12])

    def test_backfill_reproduces_hashing_from_the_start(self):
        expected = self._hashes_by_token_ids(
            self._build_two_level_tree(storage_on_from_the_start=True)
        )
        self.assertEqual(len(expected), 2, "expected a parent and a child node")

        late = self._build_two_level_tree(storage_on_from_the_start=False)
        self.assertTrue(
            all(h is None for h in self._hashes_by_token_ids(late).values()),
            "nodes built while storage was disabled must start unhashed",
        )

        self.assertEqual(late.tree_core.backfill_missing_hash_values(), len(expected))
        self.assertEqual(
            self._hashes_by_token_ids(late),
            expected,
            "a backfilled chain must be identical to one hashed from the start",
        )

    def test_backfill_is_idempotent(self):
        cache = self._build_two_level_tree(storage_on_from_the_start=True)
        before = self._hashes_by_token_ids(cache)
        self.assertEqual(cache.tree_core.backfill_missing_hash_values(), 0)
        self.assertEqual(self._hashes_by_token_ids(cache), before)

    def test_buffer_backup_snapshot_is_detached_and_revalidates_parent(self):
        cache = self._build_two_level_tree(storage_on_from_the_start=True)
        child = cache.match_prefix(
            MatchPrefixParams(key=RadixKey(self.prefix_tokens + self.suffix_tokens))
        ).last_device_node
        parent = cache.tree_core.get_parent_node_id(child)
        snapshot = cache.tree_core.snapshot_buffer_backup(child, pass_prefix_keys=True)

        self.assertEqual(snapshot.key.token_ids, self.suffix_tokens)
        snapshot.key.token_ids[0] = -1
        self.assertEqual(node_token_ids(cache, child), list(self.suffix_tokens))

        parent_hashes = cache.tree_core.get_hash_values(parent)
        replacement_hashes = ["a" * 64] * len(parent_hashes)
        cache.tree_core.set_node_hash_values(parent, replacement_hashes)
        state = cache.tree_core.validate_buffer_backup(child, len(snapshot.key))
        self.assertEqual(state.parent_node_id, parent)
        self.assertEqual(state.parent_last_hash, replacement_hashes[-1])
        cache.tree_core.set_node_hash_values(parent, parent_hashes)

    def test_enabling_storage_backfills_the_tree(self):
        cache = self._build_two_level_tree(storage_on_from_the_start=False)
        StorageAttachment(cache).apply_runtime_config(
            storage_backend="file",
            prefetch_threshold=64,
            prefetch_timeout_base=1.0,
            prefetch_timeout_per_ki_token=0.25,
            hicache_storage_pass_prefix_keys=False,
            enable_storage=True,
            enable_storage_metrics=False,
            extra_metric_labels=None,
        )
        self.assertTrue(cache.enable_storage)
        self.assertTrue(
            all(h for h in self._hashes_by_token_ids(cache).values()),
            "every node must carry a hash chain once storage is enabled",
        )

    def test_prefetch_threshold_applies_page_floor_only_to_sharded_storage(self):
        for sharded, threshold in ((False, 0), (True, 4)):
            cache = SimpleNamespace(
                enable_storage=True,
                page_size=4,
                _uses_sharded_storage=mock.Mock(return_value=sharded),
            )
            StorageAttachment(cache).apply_runtime_config(
                storage_backend="file",
                prefetch_threshold=0,
                prefetch_timeout_base=1.0,
                prefetch_timeout_per_ki_token=0.25,
                hicache_storage_pass_prefix_keys=False,
                enable_storage=True,
                enable_storage_metrics=False,
                extra_metric_labels=None,
            )
            self.assertEqual(cache.prefetch_threshold, threshold)


class TestAnchorLockOutcomePolicy(AnchorLockOutcomePolicyFixtures, CustomTestCase):
    """try_lock_anchor re-matches the live tree: intact -> lock; shrunk ->
    anchor_lost; over cap -> cap_skip; over budget -> cap_busy."""

    cfg = CacheConfig()
    _REQ = CacheRequestHandle("req-1", 0)
    _PREFIX = list(range(100, 100 + 8))

    def test_intact_prefix_locks_live_node(self):
        cache, pipeline = self._make_buffer_cache(resident=self._PREFIX)
        leaf = match_prefix(cache, self._PREFIX).last_device_node
        self.assertEqual(
            pipeline.try_lock_anchor(self._REQ, 0), ("locked", len(self._PREFIX))
        )
        self.assertEqual(pipeline.anchor_locks[self._REQ].node_id, leaf)
        self.assertEqual(pipeline.anchor_locked_tokens_, len(self._PREFIX))
        self.assertEqual(node_device_lock_ref(cache, leaf, ComponentType.FULL), 1)
        pipeline.release_anchor_lock(self._REQ)
        self.assertEqual(node_device_lock_ref(cache, leaf, ComponentType.FULL), 0)

    def test_shrunk_prefix_reports_anchor_lost(self):
        cache, pipeline = self._make_buffer_cache(resident=self._PREFIX[:-2])
        self.assertEqual(pipeline.try_lock_anchor(self._REQ, 0)[0], "anchor_lost")
        self.assertEqual(pipeline.anchor_locks, {})
        self.assertEqual(pipeline.anchor_locked_tokens_, 0)

    def test_storage_cleanup_releases_buffer_prefetch_anchor(self):
        storage_dir = self._make_storage_dir()
        suffix = list(range(200, 208))
        self._produce_buffer_l3(storage_dir, self._PREFIX + suffix)
        cache, pipeline = self._make_buffer_cache(
            resident=self._PREFIX, storage_dir=storage_dir, prefix=None
        )
        anchor = match_prefix(cache, self._PREFIX).last_device_node
        pipeline.pop_prefix_ctx(self._REQ)
        cache.prefetch_from_storage(
            self._REQ,
            anchor,
            array("q", suffix),
            cache.get_last_hash_value(anchor),
            None,
            matched_prefix_tokens=list(self._PREFIX),
        )
        self._pump_hicache_until(
            cache,
            lambda: self._REQ in pipeline.anchor_locks,
            "the storage hit did not pin its anchor",
        )
        self.assertEqual(node_device_lock_ref(cache, anchor, ComponentType.FULL), 1)
        detached, message = StorageAttachment(cache).detach()
        self.assertTrue(detached, message)
        self.assertEqual(cache.ongoing_prefetch, {})
        self.assertEqual(pipeline.anchor_locks, {})
        self.assertEqual(pipeline.anchor_locked_tokens_, 0)
        self.assertNotIn(self._REQ, pipeline._prefetch_prefix_ctx)
        self.assertEqual(node_device_lock_ref(cache, anchor, ComponentType.FULL), 0)
        self.assertEqual(cache.cache_controller.prefetch_tokens_occupied, 0)

    def test_positive_hit_with_lost_anchor_reports_anchor_lost(self):
        """A storage hit whose anchor was evicted before the progress check
        pinned it is declined as anchor_lost, and the request replans the
        widened span right away -- skipping the query, the prior hit having
        proved it stored, and the poll interval."""
        storage_dir = self._make_storage_dir()
        suffix = list(range(200, 208))
        self._produce_buffer_l3(storage_dir, self._PREFIX + suffix)
        cache, pipeline = self._make_buffer_cache(
            resident=self._PREFIX, storage_dir=storage_dir, prefix=None
        )
        anchor = match_prefix(cache, self._PREFIX).last_device_node
        pipeline.pop_prefix_ctx(self._REQ)
        cache.prefetch_from_storage(
            self._REQ,
            anchor,
            array("q", suffix),
            cache.get_last_hash_value(anchor),
            None,
            matched_prefix_tokens=list(self._PREFIX),
        )
        self.assertIn(self._REQ, cache.ongoing_prefetch)
        cache.evict(EvictParams(num_tokens=len(self._PREFIX)))
        self.assertEqual(match_prefix(cache, self._PREFIX).device_prefix_len, 0)
        self._pump_hicache_until(
            cache,
            lambda: self._REQ not in cache.ongoing_prefetch,
            "the anchor loss did not end the prefetch",
        )
        self.assertEqual(pipeline.anchor_locks, {})
        req = self._make_req(cache.req_to_token_pool)
        req.rid = self._REQ.rid
        self.assertEqual(
            cache.storage_prefetch_retries.pop_ready([req], 0, 8),
            [(req, len(self._PREFIX) + len(suffix))],
        )

    def test_over_cap_reports_cap_skip_after_full_rematch(self):
        cache, pipeline = self._make_buffer_cache(
            resident=self._PREFIX, cap_tokens=len(self._PREFIX) - 1
        )
        leaf = match_prefix(cache, self._PREFIX).last_device_node
        self.assertEqual(pipeline.try_lock_anchor(self._REQ, 0)[0], "cap_skip")
        self.assertEqual(pipeline.anchor_locks, {})
        self.assertEqual(node_device_lock_ref(cache, leaf, ComponentType.FULL), 0)

    def test_root_anchor_reports_no_anchor(self):
        cache, pipeline = self._make_buffer_cache(prefix=[])
        cache.ongoing_prefetch[self._REQ] = _OngoingPrefetch(
            anchor_node_id=cache.root_node_handle(),
            prefetch_key=RadixKey(array("q", range(8))),
            host_indices=None,
            operation=None,
            anchor_lock_params=None,
            comp_xfers={},
        )
        self.assertEqual(pipeline.try_lock_anchor(self._REQ, 8), ("no_anchor", 0))
        cache.ongoing_prefetch.pop(self._REQ)

    def test_anchor_lock_requires_release_before_retry(self):
        tokens = self._PREFIX + [900, 901, 902, 903]
        cache, pipeline = self._make_buffer_cache(resident=tokens)
        node = match_prefix(cache, tokens).last_device_node
        self.assertEqual(pipeline.try_lock_anchor(self._REQ, 0), ("locked", 8))
        with self.assertRaisesRegex(AssertionError, "prefetch anchor already locked"):
            pipeline.try_lock_anchor(self._REQ, 0)
        self.assertEqual(pipeline.anchor_locked_tokens_, len(tokens))
        self.assertEqual(node_device_lock_ref(cache, node, ComponentType.FULL), 1)
        pipeline.release_anchor_lock(self._REQ)
        self.assertEqual(pipeline.anchor_locked_tokens_, 0)
        self.assertEqual(node_device_lock_ref(cache, node, ComponentType.FULL), 0)
        # A branch at the prefix boundary splits the node; the retry re-matches
        # the live tree and pins the new prefix node alone.
        self._insert_tokens(cache, self._PREFIX + [800, 801])
        prefix_node = match_prefix(cache, self._PREFIX).last_device_node
        self.assertEqual(pipeline.try_lock_anchor(self._REQ, 0), ("locked", 8))
        self.assertEqual(pipeline.anchor_locks[self._REQ].node_id, prefix_node)
        self.assertEqual(pipeline.anchor_locked_tokens_, len(self._PREFIX))
        pipeline.release_anchor_lock(self._REQ)


if __name__ == "__main__":
    unittest.main()
