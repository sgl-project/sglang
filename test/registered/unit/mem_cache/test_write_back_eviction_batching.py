"""Write-back device eviction: one wait per batch of copies.

Drives a real UnifiedRadixCache (both tree cores) on CPU with a fake
write-back controller whose D->H copies complete immediately: one fenced
submission and one wait per batch, no device page a copy reads freed before
that wait, host room made per victim, and the load-back chain check.
"""

import unittest
from array import array
from types import SimpleNamespace
from unittest import mock

from sglang.srt.disaggregation.kv_events import BlockRemoved, BlockStored, StorageMedium
from sglang.srt.environ import envs
from sglang.srt.mem_cache import unified_radix_cache
from sglang.srt.mem_cache.base_prefix_cache import EvictParams, InsertParams
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.cache_action import BackupKV
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.runtime_context import get_disagg
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.hicache_write_back_fixtures import (
    BATCH_TOKENS,
    PAGE,
    SEQ_TOKENS,
    SEQS_PER_BATCH,
    InstantWriteBackController,
    batch_seqs,
    hybrid_write_back_cache,
    insert_hybrid_seq,
    insert_seq,
    match_seq,
    write_back_cache,
)
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import (
    UnifiedGeometry,
    build_unified_bundle,
    setup_allocator_context,
)

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _FencedController(InstantWriteBackController):
    """Submits D->H copies through the controller's own start_writing, so a
    copy goes behind its write fence, onto streams and events that log what
    happens: ("fence",) when the D->H stream waits on the forward stream,
    ("submit", n) for the n-th submission and ("sync", n) when its finish
    event is waited on. ``submitted[n]`` maps each pool to the device pages
    submission n reads."""

    start_writing = HybridCacheController.start_writing
    _l2_transfers = HybridCacheController._l2_transfers
    _num_tokens_by_pool = HybridCacheController._num_tokens_by_pool

    def __init__(self, controller, pool_names):
        super().__init__(controller.mem_pool_host, controller.mem_pool_device_allocator)
        self.log = []
        self.submitted = []
        self._pool_names = pool_names
        forward = SimpleNamespace(
            wait_event=lambda event: self.log.append(("wait", "forward", event.n))
        )
        self.write_fence_stream = forward

        def wait_stream(stream):
            assert stream is forward
            self.log.append(("fence",))

        self.l2_transfer_engine = SimpleNamespace(
            batch_direct=False,
            device_to_host_stream=SimpleNamespace(wait_stream=wait_stream),
            submit_device_to_host=self._submit,
        )

    def _move_write_operation(self, op):
        return op.host_indices, op.device_indices, op.pool_transfers

    def _transfer_num_bytes(self, op):
        return 0

    def _submit(self, transfers):
        n = len(self.submitted)
        pages = {}
        for transfer in transfers:
            pool = self._pool_names[id(transfer.host_pool)]
            pages.setdefault(pool, set()).update(
                (transfer.device_indices // PAGE).tolist()
            )
        self.submitted.append(pages)
        self.log.append(("submit", n))
        finish = SimpleNamespace(
            n=n, synchronize=lambda: self.log.append(("sync", n)), query=lambda: True
        )
        return SimpleNamespace(
            start_event=None, finish_event=finish, timing_enabled=False
        )

    def queued_pages(self, pool):
        """Device pages the queued, not yet submitted, copies read in ``pool``."""
        pages = set()
        for op in self.write_queue:
            if pool == "kv":
                pages.update((op.device_indices // PAGE).tolist())
            for transfer in op.pool_transfers or ():
                if transfer.name == pool:
                    pages.update((transfer.device_indices // PAGE).tolist())
        return pages

    def record_frees(self, pool, allocator):
        """Log ("free", pool, pages) for each of ``allocator``'s page frees,
        after checking that no queued copy still reads those pages."""
        release_page_ids = allocator._release_page_ids

        def free(*page_ids):
            pages = {page for ids in page_ids for page in ids.tolist()}
            assert not pages & self.queued_pages(pool), (
                f"freed {pool} pages a queued copy reads"
            )
            self.log.append(("free", pool, pages))
            return release_page_ids(*page_ids)

        return mock.patch.object(allocator, "_release_page_ids", side_effect=free)

    def assert_copies_behind_the_fence(self, test):
        """Every submission follows a fence wait, and a page a submission reads
        is freed only after its finish event was waited on."""
        synced = set()
        for i, event in enumerate(self.log):
            if event[0] == "submit":
                test.assertEqual(self.log[i - 1], ("fence",))
            elif event[0] == "sync":
                synced.add(event[1])
            elif event[0] == "free":
                _, pool, pages = event
                for n, read in enumerate(self.submitted):
                    if pages & read.get(pool, set()):
                        test.assertIn(n, synced, f"freed {pool} pages copy {n} reads")


class _WriteBackBatchingSuite:
    tree_core_backend: str

    def _fill_host_with_one_batch(self):
        """Back up one batch to host, filling the host pool exactly."""
        cache, allocator, host_pool = write_back_cache(
            self.tree_core_backend,
            device_tokens=4 * BATCH_TOKENS,
            host_tokens=BATCH_TOKENS,
        )
        for seq in batch_seqs(0):
            insert_seq(cache, allocator, seq)
        cache.evict(EvictParams(num_tokens=BATCH_TOKENS))
        self.assertEqual(host_pool.available_size(), 0)
        for seq in batch_seqs(0):
            self.assertEqual(match_seq(cache, seq).host_hit_length, SEQ_TOKENS)
        return cache, allocator, host_pool

    def _record_host_work(self, cache, host_pool):
        """Record each host eviction's and host allocation's size."""
        evict_host_requests, host_allocs = [], []
        evict_host, alloc = cache.evict_host, host_pool.alloc

        def record_evict(num_tokens, component_type=ComponentType.FULL, **labels):
            evict_host_requests.append(num_tokens)
            return evict_host(num_tokens, component_type, **labels)

        def record_alloc(need_size):
            host_allocs.append(need_size)
            return alloc(need_size)

        patches = (
            mock.patch.object(cache, "evict_host", side_effect=record_evict),
            mock.patch.object(host_pool, "alloc", side_effect=record_alloc),
        )
        return evict_host_requests, host_allocs, patches

    def _count_waits(self, cache):
        """Record how many queued copies each blocking wait drains."""
        waits = []
        writing_check = cache.writing_check

        def count_waits(write_back=False, finish_count=None):
            if write_back and cache.ongoing_write_through:
                waits.append(len(cache.ongoing_write_through))
            return writing_check(write_back=write_back, finish_count=finish_count)

        return waits, mock.patch.object(cache, "writing_check", side_effect=count_waits)

    def test_batch_copies_behind_one_wait(self):
        cache, allocator, host_pool = self._fill_host_with_one_batch()
        for seq in batch_seqs(1):
            insert_seq(cache, allocator, seq)

        waits, patch = self._count_waits(cache)
        with patch:
            result = cache.evict(EvictParams(num_tokens=BATCH_TOKENS))

        # One wait for the batch's eight copies, not one per victim.
        self.assertEqual(waits, [SEQS_PER_BATCH])
        self.assertEqual(result.num_tokens_evicted, BATCH_TOKENS)
        # The new batch replaced the old one on host, nothing more.
        self.assertEqual(host_pool.available_size(), 0)
        for seq in batch_seqs(0):
            self.assertEqual(match_seq(cache, seq).host_hit_length, 0)
        for seq in batch_seqs(1):
            match = match_seq(cache, seq)
            self.assertEqual(match.device_prefix_len, 0)
            self.assertEqual(match.host_hit_length, SEQ_TOKENS)
        cache.sanity_check()

    def test_batch_copies_go_behind_the_write_fence_in_one_submission(self):
        """The batch's copies are submitted together, behind the forward
        stream's write fence, and its victims' device pages are freed only
        after that submission is waited on."""
        cache, allocator, host_pool = self._fill_host_with_one_batch()
        for seq in batch_seqs(1):
            insert_seq(cache, allocator, seq)
        victim_pages = {
            page
            for seq in batch_seqs(1)
            for page in (
                cache.path_device_indices(match_seq(cache, seq).last_device_node)
                // PAGE
            ).tolist()
        }
        cc = _FencedController(cache.cache_controller, {id(host_pool): "kv"})
        cache.cache_controller = cc

        with cc.record_frees("kv", allocator):
            result = cache.evict(EvictParams(num_tokens=BATCH_TOKENS))

        self.assertEqual(result.num_tokens_evicted, BATCH_TOKENS)
        self.assertEqual(cc.submitted, [{"kv": victim_pages}])
        self.assertTrue(any(event[0] == "free" for event in cc.log))
        cc.assert_copies_behind_the_fence(self)
        cache.sanity_check()

    def test_stream_fenced_demotion_orders_the_forward_behind_the_copies(self):
        """With the load stream fenced on the forward stream, the host never
        waits on a copy: the forward stream (and, without overlap, the current
        stream) waits on each copy's finish event before its victims' device
        pages are freed."""
        setup_allocator_context()
        for forward_on_fence_stream in (True, False):
            with self.subTest(forward_on_fence_stream=forward_on_fence_stream):
                cache, allocator, host_pool = self._fill_host_with_one_batch()
                for seq in batch_seqs(1):
                    insert_seq(cache, allocator, seq)
                cc = _FencedController(cache.cache_controller, {id(host_pool): "kv"})
                cc.load_fence_stream = cc.write_fence_stream
                cc.forward_on_fence_stream = forward_on_fence_stream
                cache.cache_controller = cc
                current = SimpleNamespace(
                    wait_event=lambda event: cc.log.append(("wait", "current", event.n))
                )

                with (
                    cc.record_frees("kv", allocator),
                    mock.patch.object(
                        unified_radix_cache.device_module,
                        "current_stream",
                        return_value=current,
                    ),
                ):
                    result = cache.evict(EvictParams(num_tokens=BATCH_TOKENS))

                self.assertEqual(result.num_tokens_evicted, BATCH_TOKENS)
                self.assertEqual(len(cc.submitted), 1)
                self.assertFalse(any(event[0] == "sync" for event in cc.log))
                streams = {"forward"} | (
                    set() if forward_on_fence_stream else {"current"}
                )
                waited = set()
                freed = False
                for event in cc.log:
                    if event[0] == "wait":
                        waited.add((event[1], event[2]))
                    elif event[0] == "free" and event[2] & cc.submitted[0]["kv"]:
                        freed = True
                        self.assertTrue({(s, 0) for s in streams} <= waited)
                self.assertTrue(freed)
                self.assertEqual({e[1] for e in cc.log if e[0] == "wait"}, streams)
                cache.sanity_check()

    def test_eviction_backup_overlap_keeps_copies_behind_the_forward_stream(self):
        """With SGLANG_ENABLE_HICACHE_EVICTION_BACKUP_OVERLAP an eviction copy still
        waits on the forward stream: an unlocked node's KV can still be written by an
        in-flight forward (a chunked request aborted with a chunk in flight). The host
        never waits on the copy; the forward and current streams wait on it before its
        victims' pages are freed."""
        setup_allocator_context()
        with (
            envs.SGLANG_ENABLE_HICACHE_EVICTION_BACKUP_OVERLAP.override(True),
            get_disagg().override(disaggregation_mode="prefill"),
        ):
            cache, allocator, host_pool = self._fill_host_with_one_batch()
            for seq in batch_seqs(1):
                insert_seq(cache, allocator, seq)
            cc = _FencedController(cache.cache_controller, {id(host_pool): "kv"})
            cc.load_fence_stream = cc.write_fence_stream
            cache.cache_controller = cc
            self.assertTrue(cache._eviction_backup_overlap_engaged())
            with mock.patch.object(cache, "buffer_pipeline", object()):
                self.assertFalse(cache._eviction_backup_overlap_engaged())
            current = SimpleNamespace(
                wait_event=lambda event: cc.log.append(("wait", "current", event.n))
            )

            with (
                cc.record_frees("kv", allocator),
                mock.patch.object(
                    unified_radix_cache.device_module,
                    "current_stream",
                    return_value=current,
                ),
            ):
                result = cache.evict(EvictParams(num_tokens=BATCH_TOKENS))

            self.assertEqual(result.num_tokens_evicted, BATCH_TOKENS)
            self.assertEqual(len(cc.submitted), 1)
            submit = cc.log.index(("submit", 0))
            self.assertEqual(cc.log[submit - 1], ("fence",))
            self.assertFalse(any(e[0] == "sync" for e in cc.log))
            waited, freed = set(), False
            for event in cc.log:
                if event[0] == "wait":
                    waited.add((event[1], event[2]))
                elif event[0] == "free" and event[2] & cc.submitted[0]["kv"]:
                    freed = True
                    self.assertTrue({("forward", 0), ("current", 0)} <= waited)
            self.assertTrue(freed)
            cache.sanity_check()

    def test_eviction_backup_overlap_fences_with_storage_only_under_exclusive_l3(self):
        """A storage backend reads host pages on the CPU: with storage on,
        eviction fences on the streams only under exclusive L3 and the engaged
        flag, and a storage write first waits for every fenced copy."""
        setup_allocator_context()
        cache, _, host_pool = self._fill_host_with_one_batch()
        cc = _FencedController(cache.cache_controller, {id(host_pool): "kv"})
        cc.load_fence_stream = cc.write_fence_stream
        cache.cache_controller = cc
        cache.enable_storage = True
        exclusive = object()
        with get_disagg().override(disaggregation_mode="prefill"):
            for flag, l3, fences in (
                (False, exclusive, False),
                (True, None, False),
                (True, exclusive, True),
            ):
                with self.subTest(flag=flag, exclusive_l3=l3 is not None):
                    cache._eviction_backup_overlap = flag
                    with mock.patch.object(cache, "_exclusive_l3", l3):
                        self.assertEqual(
                            cache._can_fence_write_back_on_streams(), fences
                        )

            log = []
            cache._eviction_backup_overlap = True
            cache._fenced_write_acks.append(
                SimpleNamespace(
                    finish_event=SimpleNamespace(synchronize=lambda: log.append("sync"))
                )
            )

            def build(*args, **kwargs):
                log.append("build")
                raise RuntimeError("stop")

            spec = SimpleNamespace(host_value=None, hash_value=None, comp_xfers={})
            with (
                mock.patch.object(cache, "_log_write_ack_metrics"),
                mock.patch.object(cache, "_build_sidecar_transfers", side_effect=build),
                self.assertRaises(RuntimeError),
            ):
                cache._write_storage_spec(0, spec)
            self.assertEqual(log, ["sync", "build"])

            # A reset hands every host page back to the pool, whose next owner can
            # be a storage prefetch: the fenced copies complete first.
            log.clear()
            cache._fenced_write_acks.append(
                SimpleNamespace(
                    finish_event=SimpleNamespace(synchronize=lambda: log.append("sync"))
                )
            )
            with (
                mock.patch.object(cache, "_log_write_ack_metrics"),
                mock.patch.object(
                    cc, "reset", create=True, side_effect=lambda: log.append("reset")
                ),
                mock.patch.object(
                    cc.mem_pool_host, "clear", side_effect=lambda: log.append("clear")
                ),
            ):
                cache._reset_full()
            self.assertEqual(log, ["sync", "reset", "clear"])

    def test_allocation_reclaim_on_a_token_chain_batches_its_copies(self):
        """Regression: on a token-only chain, an allocation reclaim's write-back
        victims share one copy submission and one wait."""
        setup_allocator_context()
        bundle = build_unified_bundle(
            UnifiedGeometry(
                chain="full",
                full_layer_ids=(0,),
                page_size=PAGE,
                full_tokens=2 * BATCH_TOKENS,
                context_len=2 * BATCH_TOKENS,
            )
        )
        cache, allocator, host_pool = write_back_cache(
            self.tree_core_backend,
            device_tokens=2 * BATCH_TOKENS,
            host_tokens=BATCH_TOKENS,
            allocator=bundle.token_to_kv_pool_allocator,
        )
        for seq in batch_seqs(1):
            insert_seq(cache, allocator, seq)
        # Rows outside the tree hold the rest of the device.
        while allocator.alloc(PAGE) is not None:
            pass
        cc = _FencedController(cache.cache_controller, {id(host_pool): "kv"})
        cache.cache_controller = cc

        result = cache.evict_for_alloc(KVDemand(full_tokens=BATCH_TOKENS))

        self.assertEqual(result.num_tokens_evicted, BATCH_TOKENS)
        self.assertIsNotNone(allocator.alloc(BATCH_TOKENS))
        self.assertEqual(len(cc.submitted), 1)
        self.assertEqual(sum(event[0] == "sync" for event in cc.log), 1)
        for seq in batch_seqs(1):
            self.assertEqual(match_seq(cache, seq).host_hit_length, SEQ_TOKENS)
        cache.sanity_check()

    def test_allocation_reclaim_with_state_stops_once_the_demand_fits(self):
        """Regression: on a FULL+Mamba chain, a token reclaim stops at the first
        victim after which the demand fits, counting freed state checkpoints."""
        setup_allocator_context()
        bundle = build_unified_bundle(
            UnifiedGeometry(
                chain="mamba",
                full_layer_ids=(0,),
                state_layer_ids=(1,),
                page_size=1,
                full_tokens=64,
                state_slots=16,
                context_len=64,
            )
        )
        allocator = bundle.token_to_kv_pool_allocator
        cache, _, _ = write_back_cache(
            self.tree_core_backend,
            device_tokens=0,
            host_tokens=256,
            allocator=allocator,
            req_to_token_pool=bundle.req_to_token_pool,
            components=(ComponentType.FULL, ComponentType.MAMBA),
            page_size=1,
        )
        leaves, leaf_tokens = 8, 4
        for i in range(leaves):
            seq = [1000 * i + t for t in range(leaf_tokens)]
            cache.insert(
                InsertParams(
                    key=RadixKey(array("q", seq)),
                    value=allocator.alloc(leaf_tokens),
                    mamba_value=allocator.alloc_state_slots(1).reshape(1),
                )
            )
            node = match_seq(cache, seq).last_device_node
            self.assertTrue(cache.backup_node_for_write_back(node))
        # Rows outside the tree hold the rest of the device.
        while allocator.alloc(1) is not None:
            pass
        self.assertEqual(cache.full_evictable_size(), leaves * leaf_tokens)

        result = cache.evict_for_alloc(KVDemand(full_tokens=16))

        # Two victims' tokens and checkpoints make room for the 16 tokens.
        self.assertEqual(
            (result.num_tokens_evicted, result.mamba_num_evicted),
            (2 * leaf_tokens, 2),
        )
        self.assertEqual(cache.full_evictable_size(), (leaves - 2) * leaf_tokens)
        self.assertIsNotNone(allocator.alloc(16))
        cache.sanity_check()

    def test_a_capped_reclaim_with_state_batches_its_copies(self):
        """Regression: under the FULL live-token cap (pipeline parallelism), a
        reclaim with a state pool batches its victims into one copy and one wait."""
        setup_allocator_context()
        bundle = build_unified_bundle(
            UnifiedGeometry(
                chain="mamba",
                full_layer_ids=(0,),
                state_layer_ids=(1,),
                page_size=1,
                full_tokens=256,
                state_slots=16,
                context_len=64,
            )
        )
        allocator = bundle.token_to_kv_pool_allocator
        cache, _, _ = write_back_cache(
            self.tree_core_backend,
            device_tokens=0,
            host_tokens=256,
            allocator=allocator,
            req_to_token_pool=bundle.req_to_token_pool,
            components=(ComponentType.FULL, ComponentType.MAMBA),
            page_size=1,
        )
        allocator.full_attn_allocator.max_live_tokens = 64
        leaves, leaf_tokens = 8, 4
        seqs = [[1000 * i + t for t in range(leaf_tokens)] for i in range(leaves)]
        for seq in seqs:
            cache.insert(
                InsertParams(
                    key=RadixKey(array("q", seq)),
                    value=allocator.alloc(leaf_tokens),
                    mamba_value=allocator.alloc_state_slots(1).reshape(1),
                )
            )
        # Rows outside the tree hold the rest of the FULL cap.
        while allocator.alloc(1) is not None:
            pass
        self.assertEqual(allocator.full_attn_allocator.allocated_count(), 64)
        submitted = []
        controller = cache.cache_controller
        start_writing = controller.start_writing

        def record_submission():
            tokens = sum(len(op.host_indices) for op in controller.write_queue)
            if tokens:
                submitted.append(tokens)
            return start_writing()

        waits, count_waits = self._count_waits(cache)
        with (
            count_waits,
            mock.patch.object(controller, "start_writing", record_submission),
        ):
            result = cache.evict_for_alloc(KVDemand(full_tokens=16))

        self.assertEqual((result.num_tokens_evicted, result.mamba_num_evicted), (16, 4))
        # One submission of the four victims' 16 tokens, behind one wait.
        self.assertEqual(submitted, [16])
        self.assertEqual(waits, [4])
        self.assertIsNotNone(allocator.alloc(16))
        cache.sanity_check()

    def test_swa_window_copies_go_behind_the_write_fence(self):
        """A chain's SWA window copy also reads its parent's SWA slots: the
        batch, parents included, goes behind the fence in one submission, and
        no Full or SWA page a copy reads is freed before that is waited on."""
        cache, allocator, kv_host, swa_host = hybrid_write_back_cache(
            self.tree_core_backend,
            device_tokens=4 * BATCH_TOKENS,
            swa_device_tokens=4 * BATCH_TOKENS,
            host_tokens=4 * BATCH_TOKENS,
            swa_host_tokens=4 * BATCH_TOKENS,
            sliding_window=3 * PAGE,
        )
        chains = batch_seqs(0)[:2]
        for seq in chains:
            insert_hybrid_seq(cache, allocator, seq[:PAGE])
            insert_hybrid_seq(cache, allocator, seq)
        cc = _FencedController(
            cache.cache_controller, {id(kv_host): "kv", id(swa_host): "swa"}
        )
        cache.cache_controller = cc

        with (
            cc.record_frees("kv", allocator.full_attn_allocator),
            cc.record_frees("swa", allocator.swa_attn_allocator),
        ):
            result = cache.evict(EvictParams(num_tokens=2 * SEQ_TOKENS))

        self.assertEqual(result.num_tokens_evicted, 2 * SEQ_TOKENS)
        self.assertEqual(len(cc.submitted), 1)
        self.assertEqual(len(cc.submitted[0]["kv"]), 2 * SEQ_TOKENS // PAGE)
        self.assertTrue(cc.submitted[0]["swa"])
        self.assertTrue(
            any(event[1] == "swa" for event in cc.log if event[0] == "free")
        )
        cc.assert_copies_behind_the_fence(self)
        for seq in chains:
            self.assertEqual(match_seq(cache, seq).host_hit_length, SEQ_TOKENS)
        cache.sanity_check()

    def test_swa_backup_ack_does_not_republish_reclaimed_full_host_copy(self):
        """A delayed SWA ack must not advertise an ancestor's reclaimed Full KV."""
        cache, allocator, kv_host, _ = hybrid_write_back_cache(
            self.tree_core_backend,
            device_tokens=4 * BATCH_TOKENS,
            swa_device_tokens=4 * BATCH_TOKENS,
            host_tokens=BATCH_TOKENS,
            swa_host_tokens=BATCH_TOKENS,
            sliding_window=3 * PAGE,
            enable_kv_cache_events=True,
        )
        seq = batch_seqs(0)[0]
        insert_hybrid_seq(cache, allocator, seq[:PAGE])
        insert_hybrid_seq(cache, allocator, seq)
        parent = match_seq(cache, seq[:PAGE]).last_device_node
        leaf = match_seq(cache, seq).last_device_node
        # Only Full is on host; the leaf's SWA backup must also cover parent.
        host_indices = kv_host.alloc(PAGE)
        self.assertIsNotNone(host_indices)
        cache.tree_core.commit_backup(parent, host_indices, {})
        cache.tree_core.mark_write_through_pending([parent], parent)
        cache.tree_core.finish_write_through([parent], parent)
        cache.take_events()
        cache.tree_core.evict_device_start(ComponentType.FULL, PAGE)

        self.assertEqual(
            cache._execute_and_commit_kv_backup(
                BackupKV(node_ids=[leaf]), write_back=True
            ),
            PAGE,
        )
        copied = cache.ongoing_write_through[leaf].publish_node_ids
        self.assertIn(parent, copied)
        cache.tree_core.mark_write_back_queued(leaf, copied)
        self.assertEqual(cache.evict_host(PAGE), PAGE)
        self.assertFalse(cache.tree_core.is_backuped(parent))
        removed = [
            event
            for event in cache.take_events()
            if isinstance(event, BlockRemoved) and event.medium == StorageMedium.CPU
        ]
        self.assertEqual(len(removed), 1)

        cache.writing_check(write_back=True)
        stored = [
            event
            for event in cache.take_events()
            if isinstance(event, BlockStored) and event.medium == StorageMedium.CPU
        ]
        # The leaf is still backed up and must retain its positive store event.
        self.assertEqual([event.token_ids for event in stored], [seq[PAGE:]])
        removed_hashes = set(removed[0].block_hashes)
        self.assertTrue(
            all(removed_hashes.isdisjoint(event.block_hashes) for event in stored)
        )
        self.assertFalse(cache.tree_core.is_backuped(parent))
        cache._demote(leaf, {ct: 0 for ct in cache.tree_components})
        cache.tree_core.evict_device_end(ComponentType.FULL)
        cache.sanity_check()

    def _evict_until_reclaimed(self, *, batched):
        """evict_until with an allocator's reclaim predicate, met three
        victims into a quota of a whole batch; returns the tokens evicted and
        which sequences stay on device."""
        cache, allocator, _ = self._fill_host_with_one_batch()
        for seq in batch_seqs(1):
            insert_seq(cache, allocator, seq)
        if not batched:
            cache._write_back_batch_tokens = lambda *args: 0
        target = allocator.available_size() + 3 * SEQ_TOKENS
        result = cache.evict_until(
            EvictParams(num_tokens=BATCH_TOKENS),
            satisfied=lambda: allocator.available_size() >= target,
        )
        cache.sanity_check()
        on_device = [
            match_seq(cache, seq).device_prefix_len == SEQ_TOKENS
            for seq in batch_seqs(1)
        ]
        return result.num_tokens_evicted, on_device

    def test_a_reclaim_predicate_stops_the_walk_at_the_per_victim_victim(self):
        """An allocator's reclaim predicate reads its free space, which only a
        demote changes, so the walk demotes each victim before the next."""
        batched = self._evict_until_reclaimed(batched=True)
        self.assertEqual(batched, self._evict_until_reclaimed(batched=False))
        self.assertEqual(batched[0], 3 * SEQ_TOKENS)

    def test_a_batch_that_ends_early_evicts_host_for_its_victims_only(self):
        """Host room is made per victim, so a batch that meets its request
        early leaves the rest of the host pool alone."""
        cache, allocator, host_pool = self._fill_host_with_one_batch()
        for seq in batch_seqs(1)[:2]:
            insert_seq(cache, allocator, seq)

        result = cache.evict(EvictParams(num_tokens=2 * SEQ_TOKENS))
        self.assertEqual(result.num_tokens_evicted, 2 * SEQ_TOKENS)
        self.assertEqual(host_pool.available_size(), 0)
        on_host = sum(
            match_seq(cache, seq).host_hit_length == SEQ_TOKENS for seq in batch_seqs(0)
        )
        self.assertEqual(on_host, SEQS_PER_BATCH - 2)
        cache.sanity_check()

    def test_need_beyond_the_evictable_device_keeps_the_rest_on_host(self):
        """A batch makes host room only for what the device can still evict."""
        cache, allocator, host_pool = self._fill_host_with_one_batch()
        for seq in batch_seqs(1)[:2]:
            insert_seq(cache, allocator, seq)

        result = cache.evict(EvictParams(num_tokens=BATCH_TOKENS))
        self.assertEqual(result.num_tokens_evicted, 2 * SEQ_TOKENS)
        self.assertEqual(host_pool.available_size(), 0)
        on_host = sum(
            match_seq(cache, seq).host_hit_length == SEQ_TOKENS for seq in batch_seqs(0)
        )
        self.assertEqual(on_host, SEQS_PER_BATCH - 2)
        cache.sanity_check()

    def test_chain_parents_join_their_leaves_batch(self):
        """A parent whose device children are all queued follows them into
        their batch, as it follows them when each victim is demoted before the
        walk advances: one wait covers the chain."""
        cache, allocator, host_pool = self._fill_host_with_one_batch()
        chains = batch_seqs(1)[:2]
        for seq in chains:
            insert_seq(cache, allocator, seq[:PAGE])
            insert_seq(cache, allocator, seq)

        waits, patch = self._count_waits(cache)
        with patch:
            result = cache.evict(EvictParams(num_tokens=2 * SEQ_TOKENS))

        self.assertEqual(result.num_tokens_evicted, 2 * SEQ_TOKENS)
        self.assertEqual(waits, [2 * len(chains)])
        self.assertEqual(host_pool.available_size(), 0)
        for seq in chains:
            self.assertEqual(match_seq(cache, seq).host_hit_length, SEQ_TOKENS)
        cache.sanity_check()

    def test_a_failed_backup_falls_back_to_the_drop_within_a_batch(self):
        """A victim whose write fails falls back to the drop, whose frees make
        host room for the next victim of the same batch."""
        cache, allocator, host_pool = write_back_cache(
            self.tree_core_backend,
            device_tokens=4 * BATCH_TOKENS,
            host_tokens=BATCH_TOKENS,
        )
        # Unbacked parent over a host-only child and grandchild.
        parent = [1, 2, 3, 4]
        grandchild = parent + [5, 6, 7, 8] + [9, 10, 11, 12]
        insert_seq(cache, allocator, parent)
        insert_seq(cache, allocator, grandchild[: 2 * PAGE])
        insert_seq(cache, allocator, grandchild)
        cache.evict(EvictParams(num_tokens=2 * PAGE))
        self.assertEqual(match_seq(cache, grandchild).host_hit_length, 2 * PAGE)
        # A younger unbacked leaf, and no free host slot left.
        younger = [100 + t for t in range(2 * PAGE)]
        insert_seq(cache, allocator, younger)
        self.assertIsNotNone(host_pool.alloc(host_pool.available_size()))

        assert cache.cache_controller is not None
        real_write = cache.cache_controller.write
        writes = []

        def fail_first(*args, **kwargs):
            writes.append(args)
            if len(writes) == 1:
                return None
            return real_write(*args, **kwargs)

        with mock.patch.object(cache.cache_controller, "write", side_effect=fail_first):
            result = cache.evict(EvictParams(num_tokens=3 * PAGE))

        self.assertGreaterEqual(result.num_tokens_evicted, 3 * PAGE)
        self.assertEqual(len(writes), 2)
        self.assertEqual(match_seq(cache, parent).host_hit_length, 0)
        match = match_seq(cache, younger)
        self.assertEqual(match.device_prefix_len, 0)
        self.assertEqual(match.host_hit_length, 2 * PAGE)
        cache.sanity_check()

    def test_steady_churn_keeps_host_and_device_accounting(self):
        cache, allocator, host_pool = self._fill_host_with_one_batch()
        for batch in range(1, 6):
            for seq in batch_seqs(batch):
                insert_seq(cache, allocator, seq)
            cache.evict(EvictParams(num_tokens=BATCH_TOKENS))
            self.assertEqual(host_pool.available_size(), 0)
            for seq in batch_seqs(batch):
                self.assertEqual(match_seq(cache, seq).host_hit_length, SEQ_TOKENS)
            cache.sanity_check()

    def _evict_past_pinned_copies(self, *, walk_order, num_tokens, batched):
        """Evict unbacked leaves and backed-up leaves whose host copies are
        host-locked, so host eviction cannot reclaim them, with a host pool a
        quarter free and otherwise holding host-only leaves. ``walk_order``
        lists (count, pinned) groups, least recently used first. Returns how
        many host-only leaves stay on host and the host slots left free."""
        cache, allocator, host_pool = write_back_cache(
            self.tree_core_backend,
            device_tokens=4 * BATCH_TOKENS,
            host_tokens=2 * BATCH_TOKENS,
        )
        host_only = batch_seqs(0)
        for seq in host_only:
            insert_seq(cache, allocator, seq)
        cache.evict(EvictParams(num_tokens=BATCH_TOKENS))
        unbacked, pinned = iter(batch_seqs(1)), iter(batch_seqs(2))
        pinned_seqs, locks = [], []
        for count, is_pinned in walk_order:
            for _ in range(count):
                seq = next(pinned if is_pinned else unbacked)
                insert_seq(cache, allocator, seq)
                if is_pinned:
                    node = match_seq(cache, seq).last_device_node
                    self.assertTrue(cache.backup_node_for_write_back(node))
                    locks.append((node, cache.inc_host_lock_ref(node).to_dec_params()))
                    pinned_seqs.append(seq)
        self.assertEqual(host_pool.available_size(), BATCH_TOKENS // 2)
        if not batched:
            # The per-victim path: copy and demote each victim on its own.
            cache._write_back_batch_tokens = lambda *args: 0
        result = cache.evict(EvictParams(num_tokens=num_tokens))
        self.assertGreaterEqual(result.num_tokens_evicted, num_tokens)
        for seq in pinned_seqs:
            self.assertEqual(match_seq(cache, seq).host_hit_length, SEQ_TOKENS)
        for node, params in locks:
            cache.dec_host_lock_ref(node, params)
        cache.sanity_check()
        host_only_left = sum(
            match_seq(cache, seq).host_hit_length == SEQ_TOKENS for seq in host_only
        )
        return host_only_left, host_pool.available_size()

    def test_pinned_copies_cost_no_host_only_leaves(self):
        """A pinned victim demotes without a backup, so a batch must not
        evict host-only leaves for it, wherever the walk meets it."""
        half = SEQS_PER_BATCH // 2
        for walk_order, num_tokens, host_only_left in (
            # The unbacked victims' backups need 64 slots and 32 are free.
            (((SEQS_PER_BATCH, False), (half, True)), 3 * half * SEQ_TOKENS, half),
            # The pinned victims cover half the need, the free slots the rest;
            # the batch reserves before the walk reaches them.
            (((half, False), (half, True), (half, False)), BATCH_TOKENS, 2 * half),
        ):
            with self.subTest(walk_order=walk_order):
                per_victim = self._evict_past_pinned_copies(
                    walk_order=walk_order, num_tokens=num_tokens, batched=False
                )
                batched = self._evict_past_pinned_copies(
                    walk_order=walk_order, num_tokens=num_tokens, batched=True
                )
                self.assertEqual(batched, per_victim)
                self.assertEqual(batched, (host_only_left, 0))

    def _backed_history(self):
        """A two-node history chain whose host copies coexist with its device
        copies, as a load-back leaves them; the host pool otherwise holds
        host-only leaves and one sequence's free slots. Returns the cache, its
        host pool, the host-only sequences, and the chain's key."""
        cache, allocator, host_pool = write_back_cache(
            self.tree_core_backend,
            device_tokens=4 * BATCH_TOKENS,
            host_tokens=BATCH_TOKENS,
        )
        host_only = batch_seqs(0)[: SEQS_PER_BATCH - 2]
        for seq in host_only:
            insert_seq(cache, allocator, seq)
        cache.evict(EvictParams(num_tokens=len(host_only) * SEQ_TOKENS))
        history = batch_seqs(1)[0]
        for prefix in (history[:PAGE], history):
            insert_seq(cache, allocator, prefix)
            node = match_seq(cache, prefix).last_device_node
            self.assertTrue(cache.backup_node_for_write_back(node))
        self.assertEqual(host_pool.available_size(), SEQ_TOKENS)
        return cache, host_pool, host_only, history

    def _evict_recording_host_work(self, cache, host_pool, num_tokens):
        """Evict ``num_tokens``; returns the result, each host eviction's and
        host allocation's size, and each D->H write's Full token count."""
        evict_host_requests, host_allocs, patches = self._record_host_work(
            cache, host_pool
        )
        written = []
        assert cache.cache_controller is not None
        real_write = cache.cache_controller.write

        def record_write(device_value, **kwargs):
            written.append(len(device_value))
            return real_write(device_value, **kwargs)

        with (
            patches[0],
            patches[1],
            mock.patch.object(
                cache.cache_controller, "write", side_effect=record_write
            ),
        ):
            result = cache.evict(EvictParams(num_tokens=num_tokens))
        self.assertEqual(result.num_tokens_evicted, num_tokens)
        return evict_host_requests, host_allocs, written

    def _assert_on_host(self, cache, seqs):
        for seq in seqs:
            match = match_seq(cache, seq)
            self.assertEqual(match.device_prefix_len, 0)
            self.assertEqual(match.host_hit_length, len(seq))

    def test_backed_chain_demotes_without_reserving_or_reclaiming(self):
        cache, host_pool, host_only, chain = self._backed_history()
        work = self._evict_recording_host_work(cache, host_pool, len(chain))
        self.assertEqual(work, ([], [], []))
        self.assertEqual(host_pool.available_size(), SEQ_TOKENS)
        self._assert_on_host(cache, host_only + [chain])
        cache.sanity_check()

    def test_demote_fails_while_the_backup_reads_the_device_slots(self):
        cache, allocator, _ = write_back_cache(
            self.tree_core_backend,
            device_tokens=4 * BATCH_TOKENS,
            host_tokens=BATCH_TOKENS,
        )
        (seq,) = batch_seqs(0)[:1]
        insert_seq(cache, allocator, seq)
        node = match_seq(cache, seq).last_device_node
        # Queued, not acknowledged: the host value is already committed.
        written = cache._execute_and_commit_kv_backup(
            BackupKV(node_ids=[node]), write_back=True
        )
        self.assertEqual(written, SEQ_TOKENS)
        self.assertTrue(cache.is_backuped(node))
        with self.assertRaisesRegex(
            (AssertionError, RuntimeError), "still reads its device slots"
        ):
            cache.tree_core.demote(node)

    def test_load_back_commit_rejects_indices_that_miss_the_chain(self):
        for device_tokens in (2 * SEQ_TOKENS, SEQ_TOKENS - PAGE):
            with self.subTest(device_tokens=device_tokens):
                cache, allocator, _ = write_back_cache(
                    self.tree_core_backend,
                    device_tokens=4 * BATCH_TOKENS,
                    host_tokens=BATCH_TOKENS,
                )
                (seq,) = batch_seqs(0)[:1]
                insert_seq(cache, allocator, seq)
                cache.evict(EvictParams(num_tokens=SEQ_TOKENS))
                node = match_seq(cache, seq).last_host_node
                kv_xfer, comp_xfers = cache.tree_core.build_load_back_spec(node)
                assert kv_xfer.host_indices is not None
                self.assertEqual(len(kv_xfer.host_indices), SEQ_TOKENS)
                device_indices = allocator.alloc(device_tokens)
                assert device_indices is not None
                # The Python core asserts; the Rust core's panic surfaces as a
                # RuntimeError at the binding.
                with self.assertRaisesRegex(
                    (AssertionError, RuntimeError),
                    f"load-back filled {device_tokens} device slots for a chain "
                    f"of {SEQ_TOKENS} host tokens",
                ):
                    cache.tree_core.commit_load_back(
                        node, device_indices, kv_xfer, comp_xfers
                    )


class TestWriteBackBatchingRustCore(_WriteBackBatchingSuite, CustomTestCase):
    tree_core_backend = "rust"


class TestWriteBackBatchingPythonCore(_WriteBackBatchingSuite, CustomTestCase):
    tree_core_backend = "python"


if __name__ == "__main__":
    unittest.main()
