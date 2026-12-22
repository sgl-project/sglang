"""Exclusive HiCache L3 under write_back (--enable-hicache-exclusive-l3):
no L3 write at host insert, the oldest host-only pages written ahead of host
eviction, and every page leaving host either written or counted lost.
CPU only: the tree (both cores), the controller, its storage threads and the
file backend are real; the D2H copy engine is faked (no device streams)."""

import contextlib
import ctypes
import dataclasses
import json
import logging
import os
import shutil
import tempfile
import threading
import time
import unittest
from array import array
from datetime import timedelta
from unittest import mock

import torch

import sglang.srt.mem_cache.storage.victim_l3.store as victim_l3_store
import sglang.test.kits.unified_radix_cache.fixtures as _fixtures
from sglang.kernels.ops.attention.fla.chunk_delta_h import CHUNK_SIZE as FLA_CHUNK_SIZE
from sglang.srt.environ import envs
from sglang.srt.managers.req import Req
from sglang.srt.mem_cache import exclusive_l3
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.exclusive_l3 import ExclusiveL3Counters, ExclusiveL3Tracker
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorageFailureInjector,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.l2_transfer import TransferCompletion
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import acquire_rows
from sglang.srt.mem_cache.storage.victim_l3.index import BLOCK_BYTES
from sglang.srt.mem_cache.storage.victim_l3.registry import (
    LenderInfo,
    atomic_write_json,
    lender_path,
)
from sglang.srt.mem_cache.storage.victim_l3.transport import VictimTransport
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_parallel
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import (
    build_fixture,
    drop_hicache_atexit_pin,
    node_host_value,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=150, suite="base-a-test-cpu")

_PAGE = 4
# One node per sequence: two pages, disjoint from every other sequence.
_SEQ = 2 * _PAGE
_DEVICE_SEQS = 8
_CFG = CacheConfig(
    page_size=_PAGE,
    components=(ComponentType.FULL,),
    kv_size=_DEVICE_SEQS * _SEQ,
    max_context_len=256,
)
_CACHE_LOGGER = "sglang.srt.mem_cache.unified_radix_cache"


class _FakeEvent:
    def record(self, *args, **kwargs):
        pass

    def query(self):
        return True

    def synchronize(self):
        pass

    def wait(self, *args, **kwargs):
        pass


class _Flag:
    """An event whose completion is a host predicate."""

    def __init__(self, is_set):
        self._is_set = is_set

    def query(self):
        return self._is_set()

    def synchronize(self):
        assert self._is_set(), "blocked on a load that never finishes"

    def record(self, *args, **kwargs):
        pass

    def wait(self, *args, **kwargs):
        pass


class _LayerEvents:
    """A LayerLoadingEvent on host flags. ``waits`` logs each layer the
    forward's KV read waited on and whether its copy had finished by then."""

    def __init__(self, num_layers):
        self.done = [True] * num_layers
        self.waits = []
        self.start_event = _FakeEvent()
        self.finish_event = _Flag(lambda: all(self.done))

    def complete(self, layer_index):
        self.done[layer_index] = True

    def wait(self, layer_index):
        self.waits.append((layer_index, self.done[layer_index]))


class _StagedL2Engine:
    """D2H copies finish on submit. An H2D copy leaves the loading counter's
    layers pending until ``finish_loads`` runs the per-layer completions the
    controller passed in; the bytes themselves are not modeled."""

    def __init__(self, counter):
        self._counter = counter
        self._loads = []

    def submit_device_to_host(self, transfers):
        return TransferCompletion(_FakeEvent(), _FakeEvent(), False)

    def submit_host_to_device(
        self, transfers, *, transfer_layer_id_max, start_event=None, on_layer_done=None
    ):
        events = self._counter.events[self._counter.producer_index]
        events.done = [False] * len(events.done)
        self._loads.append((transfer_layer_id_max, on_layer_done))
        return TransferCompletion(start_event, events.finish_event, False)

    def finish_loads(self):
        for num_layers, on_layer_done in self._loads:
            for layer in range(num_layers):
                on_layer_done(layer)
        self._loads.clear()


class _KeyedBackend(HiCacheStorageFailureInjector):
    """The real backend; a write batch carrying any of ``keys`` fails, or,
    with ``gate``, waits for it to open before writing."""

    def __init__(self, backend, keys, gate=None):
        super().__init__(backend, 0.0, 0.0)
        self._keys = set(keys)
        self._gate = gate

    def batch_set(self, keys, values=None, target_locations=None, target_sizes=None):
        if any(key in self._keys for key in keys):
            if self._gate is None:
                return False
            self._gate.wait()
        return self._backend.batch_set(keys, values, target_locations, target_sizes)


def _seq(i: int, pages: int = 2) -> list[int]:
    return list(range(1000 * (i + 1), 1000 * (i + 1) + pages * _PAGE))


def _match(cache, tokens):
    return cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", tokens))))


def _insert(cache, allocator, tokens):
    """Insert fresh device KV for ``tokens``, write_back-evicting the device
    LRU first when the device is short."""
    short = len(tokens) - allocator.available_size()
    if short > 0:
        cache.evict(EvictParams(num_tokens=short))
    value = allocator.alloc(len(tokens))
    assert value is not None
    cache.insert(InsertParams(key=RadixKey(array("q", tokens)), value=value))
    return _match(cache, tokens).last_device_node


def _tick_until(cache, predicate, timeout: float = 20.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        cache.check_hicache_events()
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("the HiCache tick did not reach the expected state")


def _build_cache(
    cleanup: contextlib.ExitStack,
    *,
    tree_core_backend: str,
    storage_dir: str,
    exclusive: bool = True,
    write_policy: str = "write_back",
    watermark: float = 0.05,
    max_inflight_tokens: int = 1 << 20,
    storage_backend: str | None = "file",
    storage_extra_config: dict | None = None,
    cfg: CacheConfig = _CFG,
    state_host_ratio: float | None = None,
):
    """A ``cfg`` cache on ``tree_core_backend``
    (FULL-only by default; with Mamba,
    a host state pool of ``state_host_ratio`` times the device one when given),
    with the ``storage_backend`` L3,
    the file backend in ``storage_dir`` by default (none if it is None),
    a staged L2 engine, mocked metrics and spied storage writes.
    ``storage_extra_config`` is merged into the backend's extra config.
    Returns the cache, its device allocator and the write spy."""
    import sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler as assembler

    with mock.patch.object(_fixtures, "get_device", return_value="cpu"):
        cache, allocator, _ = build_fixture(cfg)
    if tree_core_backend == "rust":
        # The production binding: the inspection build needs cargo.
        params = dataclasses.replace(cache.cache_init_params, tree_core_backend="rust")
        cache = UnifiedRadixCache(params=params)
        cache.cache_init_params = params
    assert cache._tree_core_backend == tree_core_backend

    pinned_cls = assembler.get_mha_host_pool_cls

    def unpinned_cls(device_pool):
        host_pool_cls = pinned_cls(device_pool)

        def make(*args, **kwargs):
            kwargs["pin_memory"] = False
            return host_pool_cls(*args, **kwargs)

        return make

    cleanup.enter_context(
        mock.patch.object(assembler, "get_mha_host_pool_cls", side_effect=unpinned_cls)
    )
    if cfg.has_mamba:
        mamba_host_cls = assembler.MambaPoolHost

        def unpinned_mamba_host(buffer_info, ratio, *args, **kwargs):
            if state_host_ratio is not None:
                ratio = state_host_ratio
            kwargs["pin_memory"] = False
            return mamba_host_cls(buffer_info, ratio, *args, **kwargs)

        cleanup.enter_context(
            mock.patch.object(
                assembler, "MambaPoolHost", side_effect=unpinned_mamba_host
            )
        )
    cleanup.enter_context(
        get_parallel().override(tp_rank=0, tp_size=1, pp_rank=0, pp_size=1)
    )
    cleanup.enter_context(
        envs.SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR.override(storage_dir)
    )
    server_args = ServerArgs(
        model_path="dummy",
        page_size=_PAGE,
        hicache_io_backend="direct",
        hicache_mem_layout="page_first_direct",
        hicache_write_policy=write_policy,
        hicache_storage_backend=storage_backend,
        hicache_storage_backend_extra_config=json.dumps(
            {"prefetch_threshold": _PAGE, **(storage_extra_config or {})}
        ),
        hicache_storage_prefetch_policy="wait_complete",
        hicache_host_memory_mode="cache",
        enable_hicache_exclusive_l3=exclusive,
    )
    server_args._mamba_cache_chunk_size = max(FLA_CHUNK_SIZE, _PAGE)
    set_global_server_args_for_scheduler(server_args)
    with mock.patch.multiple(
        exclusive_l3, WATERMARK=watermark, MAX_INFLIGHT_TOKENS=max_inflight_tokens
    ):
        cache.init_hicache(server_args, cache.cache_init_params)
    cleanup.callback(drop_hicache_atexit_pin, cache)
    cleanup.callback(cache.release_host_resources)
    cc = cache.cache_controller
    cleanup.callback(cc._stop_storage_threads)
    cache.load_back_threshold = 0
    counter = cc.layer_done_counter
    counter.events = [
        _LayerEvents(counter.num_layers) for _ in range(counter.num_counters)
    ]
    cc.l2_transfer_engine = _StagedL2Engine(counter)
    if storage_backend is not None:
        cc.prefetch_capacity_limit = max(
            cc.prefetch_capacity_limit, cc.mem_pool_host.size
        )
    cache.metrics_collector = mock.Mock()
    writes = mock.Mock(side_effect=cc.write_storage)
    cc.write_storage = writes
    return cache, allocator, writes


def _two_stage_verdict(rank, rendezvous_dir, tree_core_backend):
    """Two PP stages run one exclusive L3 write of the same node; stage 1's own
    write fails. Both believe PP0's verdict (same write order, same beliefs),
    and stage 1 counts the gap and reports it on its summary line."""
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous_dir}/gloo",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=120),
    )
    cleanup = contextlib.ExitStack()
    try:
        storage_dir = os.path.join(rendezvous_dir, f"stage{rank}")
        os.makedirs(storage_dir)
        cache, allocator, _ = _build_cache(
            cleanup,
            tree_core_backend=tree_core_backend,
            storage_dir=storage_dir,
            max_inflight_tokens=_SEQ,
        )
        cache.pp_rank, cache.pp_size = rank, 2
        cache.pp_group = torch.distributed.group.WORLD
        cache.pp_sync_window = 2
        logger = logging.getLogger(_CACHE_LOGGER)
        logger.setLevel(logging.INFO)
        lines = []
        handler = logging.Handler()
        handler.emit = lambda record: lines.append(record.getMessage())
        logger.addHandler(handler)
        cc = cache.cache_controller
        tracker = cache._exclusive_l3
        nodes = [_insert(cache, allocator, _seq(i)) for i in range(_DEVICE_SEQS + 1)]
        chain0 = cache.tree_core.get_hash_values(nodes[0])
        if rank == 1:
            cc.storage_backend = _KeyedBackend(cc.storage_backend, chain0)
        for _ in range(500):
            cache.check_hicache_events()
            acked = tracker.counters.written_tokens + tracker.counters.failed_tokens
            settled = torch.tensor([int(acked > 0 and not cache.ongoing_backup)])
            torch.distributed.all_reduce(settled, op=torch.distributed.ReduceOp.MIN)
            if settled.item():
                break
            time.sleep(0.01)
        else:
            raise AssertionError("the stages did not settle their writes")
        host_value = cache.tree_core.build_storage_backup_spec(
            nodes[0], False
        ).host_value
        assert tracker.is_stored(host_value)
        cache.check_hicache_events()
        if rank == 0:
            expected = ExclusiveL3Counters(written_tokens=_SEQ)
            assert cc.storage_backend.batch_exists(chain0) == 2
        else:
            expected = ExclusiveL3Counters(
                failed_tokens=_SEQ,
                kv_failures=1,
                verdict_mismatches=1,
                verdict_mismatch_tokens=_SEQ,
            )
            assert cc.storage_backend.batch_exists(chain0) == 0
        assert tracker.counters == expected, tracker.counters
        assert expected.summary(stage=rank) in lines, lines
        # The beliefs agree, so neither stage counts the eviction as a drop.
        cache.evict_host(_SEQ)
        assert tracker.counters.dropped_unstored_tokens == 0
    finally:
        cleanup.close()
        torch.distributed.destroy_process_group()


class _ExclusiveL3Suite:
    tree_core_backend: str

    def _build(
        self,
        *,
        exclusive: bool = True,
        write_policy: str = "write_back",
        watermark: float = 0.05,
        max_inflight_tokens: int = 1 << 20,
        storage_backend: str | None = "file",
    ):
        cleanup = contextlib.ExitStack()
        self.addCleanup(cleanup.close)
        storage_dir = tempfile.mkdtemp(prefix="hicache-exclusive-l3-")
        self.addCleanup(shutil.rmtree, storage_dir, ignore_errors=True)
        cache, self.allocator, self.writes = _build_cache(
            cleanup,
            tree_core_backend=self.tree_core_backend,
            storage_dir=storage_dir,
            exclusive=exclusive,
            write_policy=write_policy,
            watermark=watermark,
            max_inflight_tokens=max_inflight_tokens,
            storage_backend=storage_backend,
        )
        self.cache, self.cc = cache, cache.cache_controller
        self.engine = self.cc.l2_transfer_engine
        self.tracker = cache._exclusive_l3
        return cache

    def _insert_seqs(self, count: int, first: int = 0) -> list[int]:
        return [
            _insert(self.cache, self.allocator, _seq(i)) for i in range(first, count)
        ]

    def _written_nodes(self, nodes) -> list[int]:
        """The nodes of ``nodes`` whose hash chain each storage write carried,
        in write order."""
        by_chain = {
            tuple(self.cache.tree_core.get_hash_values(node)): node for node in nodes
        }
        return [by_chain.get(tuple(c.args[2])) for c in self.writes.call_args_list]

    def _stored_pages(self, chain) -> int:
        return self.cc.storage_backend.batch_exists(chain)

    def _settle_writes(self):
        _tick_until(self.cache, lambda: not self.cache.ongoing_backup)

    def _lost_tokens(self) -> int:
        return sum(
            c.kwargs["num_tokens"]
            for c in self.cache.metrics_collector.increment_dropped_tokens.call_args_list
            if c.kwargs["reason"] == "exclusive_l3_unstored"
        )

    def _prefetch(self, anchor, tokens, *, last_hash=None, matched=None):
        handle = CacheRequestHandle(f"prefetch-{tokens[0]}", 0)
        self.cache.prefetch_from_storage(
            handle,
            anchor,
            array("q", tokens),
            last_hash,
            None,
            matched_prefix_tokens=None if matched is None else array("q", matched),
        )
        _tick_until(self.cache, lambda: self.cache.check_prefetch_progress(handle))

    def _load_back_for_a_batch(self, tokens):
        """Admit ``tokens`` as the scheduler does: load its host hit back to
        device and start the batch's loads; returns the node and the consumer
        index the batch carries to the forward."""
        short = len(tokens) - self.allocator.available_size()
        if short > 0:
            self.cache.evict(EvictParams(num_tokens=short))
        node = _match(self.cache, tokens).last_host_node
        self.assertTrue(self.cache.load_back(node))
        self.assertEqual(_match(self.cache, tokens).device_prefix_len, len(tokens))
        consumer_index = self.cache.ready_to_load_host_cache()
        self.assertGreaterEqual(consumer_index, 0)
        return node, consumer_index

    def _assert_reads_wait_for_the_load(self, node, consumer_index):
        """Every layer's KV read of the batch is ordered after that layer's
        copy, and the load stays pinned until its finish event."""
        counter = self.cc.layer_done_counter
        kv_pool = self.allocator.get_kvcache()
        # What the TP worker does with the batch's consumer index.
        counter.set_consumer(consumer_index)
        for layer in range(counter.num_layers):
            kv_pool.get_key_buffer(layer)
            kv_pool.get_value_buffer(layer)
        waits = counter.events[consumer_index].waits
        self.assertEqual(
            waits,
            [(layer, False) for layer in range(counter.num_layers) for _ in (0, 1)],
        )
        self.assertFalse(self.cache.is_load_back_event_done(consumer_index))
        self.cache.loading_check()
        self.assertIn(node, self.cache.ongoing_load_back)
        self.engine.finish_loads()
        self.assertTrue(self.cache.is_load_back_event_done(consumer_index))
        self.cache.loading_check()
        self.assertNotIn(node, self.cache.ongoing_load_back)
        counter.set_consumer(-1)

    def test_a_page_back_from_l3_is_read_only_after_its_load_back(self):
        """L3 -> host -> device: the host pages enter the tree only once the
        L3 read completed, and the forward reads them only behind the H2D
        copy's per-layer events of the batch that loaded them."""
        self._build()
        self._insert_seqs(_DEVICE_SEQS + 1)
        self._settle_writes()
        self.cache.evict_host(_SEQ)
        self.assertEqual(_match(self.cache, _seq(0)).host_hit_length, 0)
        handle = CacheRequestHandle("again", 0)
        self.cache.prefetch_from_storage(
            handle, self.cache.root_node_handle(), array("q", _seq(0)), None, None
        )
        self.assertEqual(_match(self.cache, _seq(0)).host_hit_length, 0)
        _tick_until(self.cache, lambda: self.cache.check_prefetch_progress(handle))
        self.assertEqual(_match(self.cache, _seq(0)).host_hit_length, _SEQ)
        node, consumer_index = self._load_back_for_a_batch(_seq(0))
        self._assert_reads_wait_for_the_load(node, consumer_index)

    def test_a_pending_write_keeps_the_host_copy_for_a_reload(self):
        """Host eviction cannot take a page whose L3 write is in flight, so the
        same prefix requested again loads back from that host copy, ordered
        like any load-back; the write then lands for a page on device."""
        self._build(max_inflight_tokens=_SEQ)
        gate = threading.Event()
        self.addCleanup(gate.set)
        nodes = self._insert_seqs(_DEVICE_SEQS + 2)
        chain0 = self.cache.tree_core.get_hash_values(nodes[0])
        self.cc.storage_backend = _KeyedBackend(
            self.cc.storage_backend, chain0, gate=gate
        )
        self.cache.check_hicache_events()
        self.assertEqual(self._written_nodes(nodes), nodes[:1])
        self.cache.evict_host(2 * _SEQ)
        self.assertEqual(_match(self.cache, _seq(0)).host_hit_length, _SEQ)
        node, consumer_index = self._load_back_for_a_batch(_seq(0))
        self.assertEqual(node, nodes[0])
        self._assert_reads_wait_for_the_load(node, consumer_index)
        gate.set()
        self._settle_writes()
        self.assertEqual(self._stored_pages(chain0), 2)
        # Only the unpinned host node was dropped.
        self.assertEqual(self._lost_tokens(), _SEQ)

    def _fail_sidecar_after(self, chain, stored_pages):
        """The write of ``chain`` lands its KV pages; a KV-keyed sidecar pool
        stores only its first ``stored_pages``, as the backend reports it."""
        original = self.cc._page_backup

        def page_backup(operation):
            original(operation)
            if list(operation.hash_value) == list(chain):
                operation.pool_transfers = [
                    PoolTransfer(
                        name=PoolName.INDEXER,
                        keys=list(chain),
                        indices_from_pool=PoolName.KV,
                    )
                ]
                operation.pool_storage_result.update_extra_pool_hit_pages(
                    {PoolName.INDEXER: stored_pages}
                )

        self.cc._page_backup = page_backup

    def test_a_sidecar_shortfall_is_counted_and_its_pages_stay_unstored(self):
        self._build(max_inflight_tokens=_SEQ)
        nodes = self._insert_seqs(_DEVICE_SEQS + 1)
        chain0 = self.cache.tree_core.get_hash_values(nodes[0])
        self._fail_sidecar_after(chain0, stored_pages=1)
        with (
            mock.patch.object(exclusive_l3, "_SUMMARY_PERIOD_S", 0.0),
            self.assertLogs(_CACHE_LOGGER, level="INFO") as logs,
        ):
            self._settle_writes()
            self.assertEqual(self._stored_pages(chain0), 2)
            self.cache.evict_host(_SEQ)
            self.cache.check_hicache_events()
        expected = ExclusiveL3Counters(
            written_tokens=_PAGE,
            failed_tokens=_PAGE,
            sidecar_failures=1,
            dropped_unstored_tokens=_PAGE,
        )
        self.assertEqual(self.tracker.counters, expected)
        self.assertEqual(self._lost_tokens(), _PAGE)
        self.assertEqual(
            logs.output[-1], f"INFO:{_CACHE_LOGGER}:{expected.summary(stage=0)}"
        )

    def test_a_stage_whose_own_write_failed_counts_the_adopted_verdict(self):
        with tempfile.TemporaryDirectory(prefix="hicache-exclusive-l3-pp-") as d:
            torch.multiprocessing.spawn(
                _two_stage_verdict,
                args=(d, self.tree_core_backend),
                nprocs=2,
                join=True,
            )

    def test_flag_off_writes_each_page_to_l3_at_host_insert(self):
        self._build(exclusive=False)
        self.assertIsNone(self.tracker)
        nodes = self._insert_seqs(_DEVICE_SEQS + 2)
        self.assertEqual(self._written_nodes(nodes), nodes[:2])

    def test_write_through_policy_leaves_the_flag_inactive(self):
        with self.assertLogs(_CACHE_LOGGER, level="WARNING") as logs:
            self._build(write_policy="write_through")
        self.assertIsNone(self.tracker)
        self.assertTrue(any("set but inactive" in line for line in logs.output))

    def test_clearing_the_backend_keeps_the_mode_with_fresh_beliefs(self):
        tracker = self._build()._exclusive_l3
        nodes = self._insert_seqs(_DEVICE_SEQS + 2)
        self._settle_writes()
        self.assertEqual(self._written_nodes(nodes), nodes[:2])
        self.assertTrue(self.cache.clear_storage_backend())
        self.assertIs(self.cache._exclusive_l3, tracker)
        self.assertEqual(tracker.written_host_only_tokens, 0)
        spec = self.cache.tree_core.build_storage_backup_spec(nodes[0], False)
        self.assertFalse(tracker.is_stored(spec.host_value))
        # The next node to leave device is written ahead of host eviction.
        nodes += self._insert_seqs(_DEVICE_SEQS + 3, first=_DEVICE_SEQS + 2)
        _tick_until(self.cache, lambda: self.writes.call_count == 3)
        self._settle_writes()
        self.assertEqual(self._written_nodes(nodes), nodes[:3])
        spec = self.cache.tree_core.build_storage_backup_spec(nodes[2], False)
        self.assertTrue(tracker.is_stored(spec.host_value))

    def test_a_runtime_attach_engages_the_mode_again(self):
        self._build()
        detached, message = self.cache.detach_storage_backend()
        self.assertTrue(detached, message)
        self.assertIsNone(self.cache._exclusive_l3)
        attached, message = self.cache.attach_storage_backend("file")
        self.assertTrue(attached, message)
        self.assertIsNotNone(self.cache._exclusive_l3)

    def test_a_backend_attached_after_launch_engages_the_flag(self):
        with self.assertLogs(_CACHE_LOGGER, level="WARNING") as logs:
            self._build(storage_backend=None)
        self.assertIsNone(self.tracker)
        self.assertTrue(any("attaching one engages it" in line for line in logs.output))
        attached, message = self.cache.attach_storage_backend("file")
        self.assertTrue(attached, message)
        self.assertIsNotNone(self.cache._exclusive_l3)

    def test_an_attach_that_leaves_write_back_turns_the_mode_off(self):
        self._build()
        with self.assertLogs(_CACHE_LOGGER, level="WARNING") as logs:
            attached, message = self.cache.attach_storage_backend(
                "file", hicache_write_policy="write_through"
            )
        self.assertTrue(attached, message)
        self.assertIsNone(self.cache._exclusive_l3)
        self.assertTrue(any("exclusive L3 off" in line for line in logs.output))

    def test_host_insert_writes_nothing_below_the_watermark(self):
        self._build(watermark=1.0)
        nodes = self._insert_seqs(_DEVICE_SEQS + 2)
        for _ in range(3):
            self.cache.check_hicache_events()
        self.assertTrue(self.cache.tree_core.is_full_device_evicted(nodes[0]))
        self.writes.assert_not_called()

    def test_oldest_host_nodes_are_written_in_flight_bounded_rounds(self):
        self._build(max_inflight_tokens=2 * _SEQ)
        nodes = self._insert_seqs(_DEVICE_SEQS + 5)
        demoted = nodes[:5]
        self.cache.check_hicache_events()
        self.assertEqual(self._written_nodes(nodes), demoted[:2])
        _tick_until(self.cache, lambda: self.writes.call_count == 5)
        self._settle_writes()
        self.assertEqual(self._written_nodes(nodes), demoted)
        for node in demoted:
            chain = self.cache.tree_core.get_hash_values(node)
            self.assertEqual(self._stored_pages(chain), 2)
        # Device-resident nodes are never written.
        for node in nodes[5:]:
            chain = self.cache.tree_core.get_hash_values(node)
            self.assertEqual(self._stored_pages(chain), 0)

    def test_a_write_takes_its_whole_node_past_the_in_flight_threshold(self):
        """The in-flight threshold admits writes, it does not cap them: a write starts
        below it and pins its whole node; the next write waits for that write's ack."""
        self._build(max_inflight_tokens=_SEQ // 2)
        gate = threading.Event()
        self.addCleanup(gate.set)
        nodes = self._insert_seqs(_DEVICE_SEQS + 3)
        chain0 = self.cache.tree_core.get_hash_values(nodes[0])
        self.cc.storage_backend = _KeyedBackend(
            self.cc.storage_backend, chain0, gate=gate
        )
        self.cache.check_hicache_events()
        self.assertEqual(self._written_nodes(nodes), nodes[:1])
        self.assertEqual(self.tracker.inflight_tokens, _SEQ)
        # Only the written node is pinned: eviction takes the next one.
        self.cache.evict_host(_SEQ)
        self.assertEqual(_match(self.cache, _seq(0)).host_hit_length, _SEQ)
        self.assertEqual(_match(self.cache, _seq(1)).host_hit_length, 0)
        for _ in range(3):
            self.cache.check_hicache_events()
        self.assertEqual(self.writes.call_count, 1)
        gate.set()
        _tick_until(self.cache, lambda: self.writes.call_count == 2)
        self._settle_writes()
        # nodes[1] left the tree at the eviction; the writes are the other two.
        live = [nodes[0], nodes[2]]
        self.assertEqual(self._written_nodes(live), live)
        self.assertEqual(self.tracker.inflight_tokens, 0)

    def test_writes_stop_at_the_reserve_of_written_host_tokens(self):
        host_tokens = self._build(watermark=0.9).cache_controller.mem_pool_host.size
        # Fill host past the watermark; its 10% reserve holds two sequences.
        demoted_count = -(-self.tracker.start_used_tokens // _SEQ)
        nodes = self._insert_seqs(_DEVICE_SEQS + demoted_count)
        self.assertLess(demoted_count * _SEQ, host_tokens)
        reserve_seqs = -(-self.tracker.reserve_tokens // _SEQ)
        _tick_until(self.cache, lambda: self.writes.call_count == reserve_seqs)
        self._settle_writes()
        for _ in range(3):
            self.cache.check_hicache_events()
        self.assertEqual(self._written_nodes(nodes), nodes[:reserve_seqs])
        self.assertGreaterEqual(
            self.tracker.written_host_only_tokens, self.tracker.reserve_tokens
        )

    def test_host_eviction_frees_written_pages_and_l3_serves_them(self):
        self._build()
        nodes = self._insert_seqs(_DEVICE_SEQS + 2)
        self._settle_writes()
        self.assertEqual(self._written_nodes(nodes), nodes[:2])
        self.cache.evict_host(2 * _SEQ)
        self.assertEqual(_match(self.cache, _seq(0)).host_hit_length, 0)
        self.assertEqual(self._lost_tokens(), 0)
        self.assertEqual(self.tracker.written_host_only_tokens, 0)
        # The pages left host; the lookup chained from root finds them in L3.
        self._prefetch(self.cache.root_node_handle(), _seq(0))
        match = _match(self.cache, _seq(0))
        self.assertEqual(match.host_hit_length, _SEQ)
        # Read back, they are believed stored but hold none of the reserve.
        spec = self.cache.tree_core.build_storage_backup_spec(
            match.last_host_node, False
        )
        self.assertTrue(self.tracker.is_stored(spec.host_value))
        self.assertEqual(self.tracker.written_host_only_tokens, 0)

    def test_device_anchor_reaches_its_evicted_continuation_in_l3(self):
        self._build()
        head, tail = _seq(0), _seq(1)
        _insert(self.cache, self.allocator, head + tail)
        _insert(self.cache, self.allocator, head + _seq(2))
        anchor = _match(self.cache, head).last_device_node
        # The tail leaf is the device LRU: it goes to host, then to L3.
        self.cache.evict(EvictParams(num_tokens=_SEQ))
        self.assertEqual(_match(self.cache, head + tail).host_hit_length, _SEQ)
        self._settle_writes()
        self.cache.evict_host(_SEQ)
        self.assertEqual(_match(self.cache, head + tail).host_hit_length, 0)
        self.assertFalse(self.cache.is_backuped(anchor))
        self._prefetch(
            anchor,
            tail,
            last_hash=self.cache.get_last_hash_value(anchor),
            matched=head,
        )
        match = _match(self.cache, head + tail)
        self.assertEqual(match.device_prefix_len, len(head))
        self.assertEqual(match.host_hit_length, len(tail))
        self.assertEqual(self._lost_tokens(), 0)

    def test_a_write_in_flight_pins_its_node_on_host(self):
        self._build(max_inflight_tokens=_SEQ)
        gate = threading.Event()
        self.addCleanup(gate.set)
        nodes = self._insert_seqs(_DEVICE_SEQS + 2)
        chain0 = self.cache.tree_core.get_hash_values(nodes[0])
        self.cc.storage_backend = _KeyedBackend(
            self.cc.storage_backend, chain0, gate=gate
        )
        self.cache.check_hicache_events()
        self.assertEqual(self._written_nodes(nodes), nodes[:1])
        # The oldest host node is pinned by its write; eviction takes the next,
        # which has no L3 copy yet.
        self.cache.evict_host(_SEQ)
        self.assertEqual(_match(self.cache, _seq(0)).host_hit_length, _SEQ)
        self.assertEqual(_match(self.cache, _seq(1)).host_hit_length, 0)
        self.assertEqual(self._lost_tokens(), _SEQ)
        gate.set()
        self._settle_writes()
        self.assertEqual(self._stored_pages(chain0), 2)
        self.cache.evict_host(_SEQ)
        self.assertEqual(self._lost_tokens(), _SEQ)

    def test_failed_write_drops_the_page_and_its_lookup_misses(self):
        self._build(max_inflight_tokens=_SEQ)
        nodes = self._insert_seqs(_DEVICE_SEQS + 1)
        chain0 = self.cache.tree_core.get_hash_values(nodes[0])
        self.cc.storage_backend = _KeyedBackend(self.cc.storage_backend, chain0)
        self._settle_writes()
        self.assertEqual(self._written_nodes(nodes), nodes[:1])
        self.cache.evict_host(_SEQ)
        self.assertEqual(self._lost_tokens(), _SEQ)
        self.assertEqual(self._stored_pages(chain0), 0)
        self.assertEqual(
            self.cache.query_storage_hit_length(
                self.cache.root_node_handle(), array("q", _seq(0))
            ),
            0,
        )
        # Not retried.
        for _ in range(3):
            self.cache.check_hicache_events()
        self.assertEqual(self.writes.call_count, 1)

    def test_a_prefix_split_off_a_host_node_is_written_after_it(self):
        self._build()
        tokens = _seq(0, pages=4)
        node = _insert(self.cache, self.allocator, tokens)
        # Hold the device until the long node is the only host node, then split
        # it with a lookup that diverges after two pages.
        for i in range(1, 1 + (_DEVICE_SEQS * _SEQ - len(tokens)) // _SEQ):
            _insert(self.cache, self.allocator, _seq(i))
        self.cache.evict(EvictParams(num_tokens=len(tokens)))
        self.assertTrue(self.cache.tree_core.is_full_device_evicted(node))
        chain = self.cache.tree_core.get_hash_values(node)
        _match(self.cache, tokens[: 2 * _PAGE] + [7] * _PAGE)
        _tick_until(self.cache, lambda: self.writes.call_count == 2)
        self._settle_writes()
        self.assertEqual([len(c.args[2]) for c in self.writes.call_args_list], [2, 2])
        self.assertEqual(self._stored_pages(chain), 4)
        self.cache.evict_host(len(tokens))
        self.assertEqual(self._lost_tokens(), 0)

    def test_reclaiming_a_device_duplicate_counts_no_loss(self):
        self._build(watermark=1.0)
        nodes = self._insert_seqs(_DEVICE_SEQS + 1)
        self.assertTrue(self.cache.tree_core.is_full_device_evicted(nodes[0]))
        # Fresh KV for the host node's tokens makes it a device duplicate.
        _insert(self.cache, self.allocator, _seq(0))
        self.assertFalse(self.cache.tree_core.is_full_device_evicted(nodes[0]))
        self.cache.evict_host(_SEQ)
        self.assertEqual(_match(self.cache, _seq(0)).device_prefix_len, _SEQ)
        self.assertEqual(self._lost_tokens(), 0)
        self.writes.assert_not_called()


class TestExclusiveL3PythonCore(_ExclusiveL3Suite, CustomTestCase):
    tree_core_backend = "python"


class TestExclusiveL3RustCore(_ExclusiveL3Suite, CustomTestCase):
    tree_core_backend = "rust"


_HYBRID_CFG = CacheConfig(
    page_size=_PAGE,
    components=(ComponentType.FULL, ComponentType.MAMBA),
    kv_size=_DEVICE_SEQS * _SEQ,
    max_context_len=256,
    mamba_cache_size=256,
    max_num_reqs=128,
    enable_mamba_extra_buffer=True,
)


class _HybridStatePoolSuite:
    """FULL + Mamba: the host state pool fills first;
    host KV stays below the write watermark.
    Host-evicting a host-only node's state takes the node off host,
    so exclusive L3 has to write the node first,
    and the write's host lock must not leave it newest in the host state LRU."""

    tree_core_backend: str

    def _build_hybrid(self):
        cleanup = contextlib.ExitStack()
        self.addCleanup(cleanup.close)
        storage_dir = tempfile.mkdtemp(prefix="hicache-exclusive-l3-hybrid-")
        self.addCleanup(shutil.rmtree, storage_dir, ignore_errors=True)
        return _build_cache(
            cleanup,
            tree_core_backend=self.tree_core_backend,
            storage_dir=storage_dir,
            watermark=exclusive_l3.WATERMARK,
            cfg=_HYBRID_CFG,
            # About 13 host state slots against about 16 sequences of host KV.
            state_host_ratio=0.05,
        )

    @staticmethod
    def _insert_with_state(cache, allocator, count: int) -> None:
        """Insert ``count`` sequences, each with a Mamba state,
        settling the storage writes after each insert."""
        req_to_token_pool = cache.cache_init_params.req_to_token_pool
        for i in range(count):
            tokens = _seq(i)
            short = len(tokens) - allocator.available_size()
            if short > 0:
                cache.evict(EvictParams(num_tokens=short))
            req = Req(
                rid=f"hybrid-{i}",
                origin_input_text="",
                origin_input_ids=array("q"),
                sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
            )
            acquire_rows(req_to_token_pool, req_to_token_pool.state, [req])
            params = InsertParams(
                key=RadixKey(array("q", tokens)), value=allocator.alloc(len(tokens))
            )
            params.mamba_value = req.kv.mamba_pool_idx.unsqueeze(0)
            cache.insert(params)
            _tick_until(cache, lambda: not cache.ongoing_backup)

    def test_state_pool_pressure_writes_nodes_before_they_leave_host(self):
        cache, allocator, writes = self._build_hybrid()
        tracker = cache._exclusive_l3
        self.assertIsNotNone(tracker)
        host_kv = cache.cache_controller.mem_pool_host
        self._insert_with_state(cache=cache, allocator=allocator, count=40)
        # Host KV stays below the write watermark the whole time.
        self.assertLess(
            host_kv.logical_size - host_kv.available_size(), tracker.start_used_tokens
        )
        self.assertGreater(writes.call_count, 0)
        self.assertEqual(tracker.counters.dropped_unstored_tokens, 0)

    def test_a_failed_or_short_write_leaves_host_after_the_written_nodes(self):
        """A write that stored less than its span keeps its node's place in the
        host LRUs: host eviction must not drop an unstored page while a node
        whose write stored its whole span is still on host."""
        cache, allocator, writes = self._build_hybrid()
        tracker = cache._exclusive_l3
        cc = cache.cache_controller
        backend = _KeyedBackend(cc.storage_backend, keys=())
        cc.storage_backend = backend
        issue_write = writes.side_effect
        full_writes = []

        def fail_every_third_write(host_value, token_ids, hash_value, *args, **kwargs):
            if writes.call_count % 3:
                full_writes.append(host_value)
            else:
                # Alternate a failed write and a short one that stores its first page.
                backend._keys.update(hash_value[writes.call_count % 2 :])
            return issue_write(host_value, token_ids, hash_value, *args, **kwargs)

        writes.side_effect = fail_every_third_write
        lost_beside_written = []
        record_lost = tracker.record_lost

        def record_lost_beside_written(num_tokens):
            if any(tracker.is_stored(host_value) for host_value in full_writes):
                lost_beside_written.append(num_tokens)
            record_lost(num_tokens)

        tracker.record_lost = record_lost_beside_written
        # One page per backend call, so a write can store its first page only.
        with mock.patch(
            "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller.STORAGE_BATCH_SIZE",
            1,
        ):
            # Long enough for the failed nodes to fill the host state pool.
            self._insert_with_state(cache=cache, allocator=allocator, count=60)
        self.assertGreater(tracker.counters.failed_tokens, 0)
        self.assertGreater(tracker.counters.dropped_unstored_tokens, 0)
        self.assertEqual(lost_beside_written, [])


class TestExclusiveL3HybridStatePool(_HybridStatePoolSuite, CustomTestCase):
    tree_core_backend = "python"


class TestExclusiveL3HybridStatePoolRustCore(_HybridStatePoolSuite, CustomTestCase):
    tree_core_backend = "rust"


_LENDER_RESERVED = 4096


class _InProcessLender(VictimTransport):
    """A victim_l3 lender whose memory is a CPU tensor,
    published in ``registry``,
    and reached through this in-process transport in place of the RDMA engine."""

    name = "local"
    device = "local0"

    def __init__(self, registry: str, n_blocks: int):
        self.memory = torch.zeros(
            _LENDER_RESERVED + n_blocks * BLOCK_BYTES, dtype=torch.uint8
        )
        info = LenderInfo(
            host="h",
            ip="127.0.0.1",
            socket=0,
            base=self.memory.data_ptr(),
            size=self.memory.numel(),
            reserved=_LENDER_RESERVED,
            engines={self.device: "s0"},
        )
        atomic_write_json(
            path=lender_path(registry=registry, host="h", socket_id=0), obj=info
        )

    def register(self, ptr, size):
        return None

    def _io(self, local_ptrs, remote_ptrs, sizes, *, write):
        base = self.memory.data_ptr()
        end = base + self.memory.numel()
        for lp, rp, n in zip(local_ptrs, remote_ptrs, sizes):
            if rp < base or rp + n > end:
                return -3
            if write:
                ctypes.memmove(rp, lp, n)
            else:
                ctypes.memmove(lp, rp, n)
        return 0

    def write(self, session, local_ptrs, remote_ptrs, sizes):
        return self._io(
            local_ptrs=local_ptrs, remote_ptrs=remote_ptrs, sizes=sizes, write=True
        )

    def read(self, session, local_ptrs, remote_ptrs, sizes):
        return self._io(
            local_ptrs=local_ptrs, remote_ptrs=remote_ptrs, sizes=sizes, write=False
        )


def _host_page_bytes(host_pool, indices) -> bytes:
    ptrs, sizes = host_pool.get_page_buffer_meta(indices)
    return b"".join(ctypes.string_at(int(p), int(n)) for p, n in zip(ptrs, sizes))


def _fill_host_pages(host_pool, indices, *, seed: int | None):
    """Random bytes, or zeros with ``seed`` None, into the host pages of ``indices``:
    the staged D2H copy models no bytes."""
    ptrs, sizes = host_pool.get_page_buffer_meta(indices)
    gen = None if seed is None else torch.Generator().manual_seed(seed)
    for p, n in zip(ptrs, sizes):
        if gen is None:
            ctypes.memset(int(p), 0, int(n))
            continue
        data = torch.randint(0, 256, (int(n),), dtype=torch.uint8, generator=gen)
        ctypes.memmove(int(p), data.data_ptr(), int(n))


class TestExclusiveL3OnVictimL3(CustomTestCase):
    """The victim_l3 backend under exclusive L3,
    written and read by HiCache's own storage threads,
    with the lender's memory in process."""

    def _build(self, *, n_blocks: int):
        cleanup = contextlib.ExitStack()
        self.addCleanup(cleanup.close)
        registry = tempfile.mkdtemp(prefix="victim-l3-registry-")
        self.addCleanup(shutil.rmtree, registry, ignore_errors=True)
        lender = _InProcessLender(registry=registry, n_blocks=n_blocks)
        cleanup.enter_context(
            mock.patch.object(
                victim_l3_store,
                "MooncakeVictimTransport",
                lambda local_ip, device: lender,
            )
        )
        section = {
            "registry": registry,
            "rank_devices": [lender.device],
            "local_ip": "127.0.0.1",
            "pd_devices": ["pd0"],
            "put_staging_mib": 1,
            "get_staging_mib": 1,
            "copy_threads": 1,
            "put_mbps_cap": 0,
        }
        self.cache, self.allocator, _ = _build_cache(
            cleanup=cleanup,
            tree_core_backend="python",
            storage_dir=registry,
            storage_backend="victim_l3",
            storage_extra_config={"victim_l3": section},
        )
        self.cc = self.cache.cache_controller
        self.backend = self.cc.storage_backend
        self.assertTrue(self.backend.enabled)
        self.host_pool = self.cc.storage_host_pool
        nodes = [
            _insert(cache=self.cache, allocator=self.allocator, tokens=_seq(i))
            for i in range(_DEVICE_SEQS + 2)
        ]
        # The two oldest nodes are on host only; the first tick writes them.
        return nodes[:2]

    def _host_indices(self, node):
        return node_host_value(
            cache=self.cache, node_id=node, component_type=ComponentType.FULL
        )

    def _prefetch_from_root(self, tokens):
        handle = CacheRequestHandle(rid=f"prefetch-{tokens[0]}", attempt_id=0)
        self.cache.prefetch_from_storage(
            request=handle,
            last_host_node_id=self.cache.root_node_handle(),
            new_input_tokens=array("q", tokens),
        )
        _tick_until(
            cache=self.cache,
            predicate=lambda: self.cache.check_prefetch_progress(handle),
        )

    def _write_and_evict_host(self, host_nodes) -> bytes:
        """Fill both host nodes with random bytes, let the exclusive L3 write them,
        evict them from host and zero the freed pages;
        returns sequence 0's bytes as written."""
        for seed, node in enumerate(host_nodes):
            _fill_host_pages(
                host_pool=self.host_pool, indices=self._host_indices(node), seed=seed
            )
        want = _host_page_bytes(
            host_pool=self.host_pool, indices=self._host_indices(host_nodes[0])
        )
        freed = [self._host_indices(node) for node in host_nodes]
        _tick_until(cache=self.cache, predicate=lambda: not self.cache.ongoing_backup)
        self.cache.evict_host(2 * _SEQ)
        self.assertEqual(_match(cache=self.cache, tokens=_seq(0)).host_hit_length, 0)
        for indices in freed:
            _fill_host_pages(host_pool=self.host_pool, indices=indices, seed=None)
        return want

    def test_a_page_written_ahead_of_host_eviction_reads_back_bit_for_bit(self):
        """The oldest host node goes to lender memory through the exclusive L3 write;
        after host eviction, a root lookup loads it back equal to the evicted pages.
        Catches victim_l3 missing from HiCache's zero-copy backends,
        where every write is refused,
        and page offset or staging errors on a real host pool."""
        want = self._write_and_evict_host(self._build(n_blocks=4))
        self._prefetch_from_root(_seq(0))
        node = _match(cache=self.cache, tokens=_seq(0)).last_host_node
        self.assertEqual(
            _host_page_bytes(
                host_pool=self.host_pool, indices=self._host_indices(node)
            ),
            want,
        )


class TestExclusiveL3TrackerPageStates(CustomTestCase):
    """The written-host-only count and the loss attribution follow a page
    through demote, write, load-back and free."""

    def test_page_states_follow_tier_changes(self):
        tracker = ExclusiveL3Tracker(
            host_tokens=64, page_size=4, watermark=0.5, max_inflight_tokens=64
        )
        a = torch.arange(0, 8, dtype=torch.int64)
        b = torch.arange(8, 16, dtype=torch.int64)
        tracker.on_demote(10, a)
        tracker.on_demote(11, b)
        self.assertTrue(tracker.wants_write(used_tokens=32))
        self.assertEqual(tracker.pop_oldest(), 10)
        tracker.on_write_issued(1, 10, a)
        self.assertTrue(tracker.has_write_in_flight(10))
        # A page loaded back during its write is believed stored and on device.
        tracker.on_load_back(a[:4])
        self.assertEqual(tracker.on_write_ack(1, written_tokens=8), 10)
        self.assertEqual(tracker.written_host_only_tokens, 4)
        self.assertTrue(tracker.is_stored(a))
        # Its next demote makes it host-only again without another write; only
        # the page host-only since its write holds the reserve.
        tracker.on_demote(10, a)
        self.assertTrue(tracker.is_stored(a))
        self.assertEqual(tracker.written_host_only_tokens, 4)
        self.assertEqual(tracker.pop_oldest(), 11)
        self.assertFalse(tracker.wants_write(used_tokens=64))
        # Freeing reports only the unstored pages, by owner.
        self.assertEqual(tracker.on_free(torch.cat([a, b])), {11: 8})
        self.assertEqual(tracker.written_host_only_tokens, 0)
        self.assertEqual(tracker.on_free(b), {})

    def test_pages_read_from_l3_do_not_stall_the_writes(self):
        tracker = ExclusiveL3Tracker(
            host_tokens=64, page_size=4, watermark=0.5, max_inflight_tokens=64
        )
        # A reserve's worth of pages read from L3, then loaded back and demoted
        # again by a later turn: in L3 all along, so never written again.
        read = torch.arange(0, tracker.reserve_tokens, dtype=torch.int64)
        tracker.on_prefetch_insert(read)
        tracker.on_load_back(read)
        tracker.on_demote(10, read)
        self.assertTrue(tracker.is_stored(read))
        self.assertEqual(tracker.written_host_only_tokens, 0)
        # The turn's new suffix, demoted after them, is still written.
        suffix = torch.arange(32, 40, dtype=torch.int64)
        tracker.on_demote(11, suffix)
        self.assertTrue(tracker.wants_write(used_tokens=40))
        self.assertEqual(tracker.pop_oldest(), 11)

    def test_summary_counts_by_this_stage_and_reports_changes_once_a_period(self):
        tracker = ExclusiveL3Tracker(
            host_tokens=64, page_size=4, watermark=0.5, max_inflight_tokens=64
        )
        self.assertFalse(tracker.take_summary(now=0.0))
        tracker.record_write_outcome(requested=8, kv_written=8, written=8, agreed=8)
        tracker.record_write_outcome(requested=8, kv_written=4, written=4, agreed=4)
        tracker.record_write_outcome(requested=8, kv_written=8, written=4, agreed=4)
        # A later stage under PP0's verdict of a whole write it failed.
        tracker.record_write_outcome(requested=8, kv_written=0, written=0, agreed=8)
        tracker.record_lost(4)
        self.assertEqual(
            tracker.counters.summary(stage=2),
            "HiCache exclusive L3 stage 2: written 16, write failures 16 "
            "(kv 2, sidecar 1), dropped unstored 4, adopted-PP0-verdict "
            "mismatches 1 (8 tokens)",
        )
        self.assertTrue(tracker.take_summary(now=0.0))
        self.assertFalse(tracker.take_summary(now=100.0))
        tracker.record_lost(4)
        self.assertFalse(tracker.take_summary(now=30.0))
        self.assertTrue(tracker.take_summary(now=60.0))


if __name__ == "__main__":
    unittest.main()
