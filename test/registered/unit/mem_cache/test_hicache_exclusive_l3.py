"""Exclusive HiCache L3 under write_back (--enable-hicache-exclusive-l3):
no L3 write at host insert, the oldest host-only pages written ahead of host
eviction, and every page leaving host either written or counted lost. On the
same fixture: settling PP0's own L3 misses (--enable-hicache-l3-settle-miss-at-pp0)
across two gloo pipeline stages, moving reloaded pages out of L3
(--enable-hicache-exclusive-l3-move-on-reload), and fencing a PD prefill eviction's
copies on the streams. CPU only: the tree (both cores), the controller, its
storage threads and the file backend are real; the D2H copy engine and the
streams are faked."""

import collections
import contextlib
import dataclasses
import json
import logging
import os
import queue
import shutil
import tempfile
import threading
import time
import unittest
from array import array
from datetime import timedelta
from types import SimpleNamespace
from unittest import mock

import torch

import sglang.srt.mem_cache.unified_radix_cache as urc_module
import sglang.test.kits.unified_radix_cache.fixtures as _fixtures
from sglang.kernels.ops.attention.fla.chunk_delta_h import CHUNK_SIZE as FLA_CHUNK_SIZE
from sglang.srt.environ import envs
from sglang.srt.mem_cache import exclusive_l3
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.exclusive_l3 import ExclusiveL3Counters, ExclusiveL3Tracker
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheFile,
    HiCacheStorageFailureInjector,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.l2_transfer import TransferCompletion
from sglang.srt.mem_cache.l3_settle import SETTLE_WINDOW, SettleCounts, SettleWindow
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import remove_misses
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_disagg, get_parallel
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import (
    build_fixture,
    drop_hicache_atexit_pin,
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


class _PendingCopy(_FakeEvent):
    """A D2H copy's finish event: the copy lands only when the host waits on it."""

    def __init__(self, engine):
        self._engine = engine
        self.landed = False

    def query(self):
        return self.landed

    def synchronize(self):
        if not self.landed:
            self.landed = True
            self._engine.pending_copies -= 1


class _PendingCopyL2Engine(_StagedL2Engine):
    """``_StagedL2Engine`` whose D2H copies stay pending until the host waits on
    them; its copy streams take the forward-stream fence."""

    def __init__(self, counter):
        super().__init__(counter)
        self.pending_copies = 0
        self.device_to_host_stream = SimpleNamespace(wait_stream=lambda stream: None)
        self.host_to_device_stream = self.device_to_host_stream

    def submit_device_to_host(self, transfers):
        self.pending_copies += 1
        return TransferCompletion(_FakeEvent(), _PendingCopy(self), False)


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


class _HidingBackend(HiCacheStorageFailureInjector):
    """The real backend, whose existence query of a chain reports at most
    ``caps[first key]`` pages (``caps_once``: on the first query only); with
    ``hold``, every query waits for it to be set."""

    def __init__(self, backend, *, caps=(), caps_once=(), hold=None):
        super().__init__(backend, 0.0, 0.0)
        self._caps = dict(caps)
        self._caps_once = dict(caps_once)
        self._hold = hold

    def batch_exists(self, keys, extra_info=None):
        if self._hold is not None:
            self._hold.wait()
        pages = self._backend.batch_exists(keys, extra_info)
        cap = self._caps_once.pop(keys[0], self._caps.get(keys[0], pages))
        return min(pages, cap)


class _RemoveSpy(HiCacheStorageFailureInjector):
    """The real backend, recording each page removal (which raises with
    ``fail``). With ``hold``, the first page read waits until two lookups have
    queried and every later read waits for ``hold``."""

    def __init__(self, backend, *, fail=False, hold=None):
        super().__init__(backend, 0.0, 0.0)
        self.removed = []
        self.removed_event = threading.Event()
        self._fail = fail
        self._hold = hold
        self._queried = threading.Event()
        self._queries = 0
        self._reads = 0

    def batch_remove_v2(self, keys, pool_transfers=None, extra_info=None):
        self.removed.append(list(keys))
        try:
            if self._fail:
                raise RuntimeError("injected removal failure")
            return self._backend.batch_remove_v2(keys, pool_transfers, extra_info)
        finally:
            self.removed_event.set()

    def _count_query(self):
        self._queries += 1
        if self._queries >= 2:
            self._queried.set()

    def batch_exists(self, keys, extra_info=None):
        pages = self._backend.batch_exists(keys, extra_info)
        self._count_query()
        return pages

    def batch_exists_v2(self, keys, pool_transfers=None, extra_info=None):
        result = self._backend.batch_exists_v2(keys, pool_transfers, extra_info)
        self._count_query()
        return result

    def _wait_turn(self):
        if self._hold is None:
            return
        self._reads += 1
        gate = self._queried if self._reads == 1 else self._hold
        if not gate.wait(timeout=20):
            raise RuntimeError(f"read {self._reads} was never released")

    def batch_get_v1(self, keys, host_indices, extra_info=None):
        self._wait_turn()
        return self._backend.batch_get_v1(keys, host_indices, extra_info)

    def batch_get(self, keys, target_locations=None, target_sizes=None):
        self._wait_turn()
        return self._backend.batch_get(keys, target_locations, target_sizes)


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
    settle: bool = False,
    query_ahead: bool = False,
    move_on_reload: bool = False,
    read_lease_s: float = 0.0,
    prefetch_threshold: int = _PAGE,
    pp_rank: int = 0,
    pp_size: int = 1,
):
    """A FULL-only cache on ``tree_core_backend`` with the file L3 backend in
    ``storage_dir`` (unless ``storage_backend`` is None), a staged L2 engine,
    mocked metrics and spied storage writes. Returns the cache, its device
    allocator and the write spy. ``pp_size`` > 1 makes it stage ``pp_rank`` of
    the gloo world; ``query_ahead`` runs the query-ahead thread without
    pipeline stages."""
    import sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler as assembler

    with mock.patch.object(_fixtures, "get_device", return_value="cpu"):
        cache, allocator, _ = build_fixture(_CFG)
    params = cache.cache_init_params
    if pp_size > 1:
        params = dataclasses.replace(
            params,
            pp_cache_group=torch.distributed.group.WORLD,
            pp_rank=pp_rank,
            pp_size=pp_size,
        )
    if tree_core_backend == "rust" or pp_size > 1:
        # Rebuilt on these params; rust is the production binding (the
        # inspection build needs cargo).
        params = dataclasses.replace(params, tree_core_backend=tree_core_backend)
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
    cleanup.enter_context(
        get_parallel().override(tp_rank=0, tp_size=1, pp_rank=pp_rank, pp_size=pp_size)
    )
    if query_ahead:
        cleanup.enter_context(
            mock.patch.object(
                HybridCacheController, "_resolve_settle_miss_at_pp0", return_value=True
            )
        )
    cleanup.enter_context(
        envs.SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR.override(storage_dir)
    )
    # The file backend holds no read leases, so with no margin a reload's L3
    # copy goes at once; a test that parks the removal reports a lease instead.
    cleanup.enter_context(mock.patch.object(urc_module, "_L3_MOVE_LEASE_MARGIN_S", 0.0))
    cleanup.enter_context(
        mock.patch.object(HiCacheFile, "read_lease_s", return_value=read_lease_s)
    )
    server_args = ServerArgs(
        model_path="dummy",
        page_size=_PAGE,
        hicache_io_backend="direct",
        hicache_mem_layout="page_first_direct",
        hicache_write_policy=write_policy,
        hicache_storage_backend=storage_backend,
        hicache_storage_backend_extra_config=json.dumps(
            {"prefetch_threshold": prefetch_threshold}
        ),
        hicache_storage_prefetch_policy="wait_complete",
        hicache_host_memory_mode="cache",
        enable_hicache_exclusive_l3=exclusive,
        enable_hicache_l3_settle_miss_at_pp0=settle,
        enable_hicache_exclusive_l3_move_on_reload=move_on_reload,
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


def _ready_count_length(cc) -> int:
    """The per-tick ready-count exchange without settle slots: write and load
    acks, four storage queue sizes plus one per extra host pool, the digest
    pair."""
    return 2 + 4 + len(cc.extra_host_mem_release_queues) + 2


class _Stage:
    """One of two pipeline stages in a gloo world. Ticks, lookups and admission
    polls run in the same order on both stages, as the scheduler runs them,
    and every tick loop ends by consensus, so both stages tick equally often.
    Records each settle as (tick, rid), revokes by rid, the ready-count
    exchange lengths and the cache's log lines."""

    def __init__(
        self, cleanup, *, rank, rendezvous_dir, name, tree_core_backend, **build
    ):
        self.rank = rank
        self.ticks = 0
        self.lines = []
        handler = logging.Handler()
        handler.emit = lambda record: self.lines.append(record.getMessage())
        for logger_name in (_CACHE_LOGGER, "sglang.srt.managers.cache_controller"):
            logger = logging.getLogger(logger_name)
            logger.setLevel(logging.INFO)
            logger.addHandler(handler)
            cleanup.callback(logger.removeHandler, handler)
        storage_dir = os.path.join(rendezvous_dir, f"{name}-stage{rank}")
        os.makedirs(storage_dir)
        self.cache, self.allocator, _ = _build_cache(
            cleanup,
            tree_core_backend=tree_core_backend,
            storage_dir=storage_dir,
            pp_rank=rank,
            pp_size=2,
            **{"prefetch_threshold": 2 * _PAGE, **build},
        )
        self.cc = self.cache.cache_controller
        self.settled = []
        self.revokes = collections.Counter()
        self.exchange_lengths = set()
        self._spy()

    def _spy(self):
        cache = self.cache
        settle_miss = cache._settle_prefetch_miss
        revoke = cache.revoke_pending_prefetch
        sync_counts = cache._sync_hicache_ready_counts
        all_reduce = cache._all_reduce
        syncing = []

        def spy_settle_miss(seq):
            handle = cache._settle._handles.get(seq)
            settled = cache._settle.counts.settled
            settle_miss(seq)
            if cache._settle.counts.settled > settled:
                self.settled.append((self.ticks, handle.rid))

        def spy_revoke(handle):
            self.revokes[handle.rid] += 1
            revoke(handle)

        def spy_sync_counts():
            syncing.append(True)
            try:
                return sync_counts()
            finally:
                syncing.pop()

        def spy_all_reduce(data, tp_reduce_op):
            if syncing:
                self.exchange_lengths.add(data.numel())
            all_reduce(data, tp_reduce_op)

        cache._settle_prefetch_miss = spy_settle_miss
        cache.revoke_pending_prefetch = spy_revoke
        cache._sync_hicache_ready_counts = spy_sync_counts
        cache._all_reduce = spy_all_reduce

    def tick_until(self, predicate, limit: int = 3000):
        """Tick until ``predicate`` holds on both stages."""
        for _ in range(limit):
            self.ticks += 1
            self.cache.check_hicache_events()
            done = torch.tensor([int(bool(predicate()))])
            torch.distributed.all_reduce(done, op=torch.distributed.ReduceOp.MIN)
            if done.item():
                return
            time.sleep(0.005)
        raise AssertionError(f"stage {self.rank}: the ticks did not converge")

    def store_in_l3(self, count: int) -> list[str]:
        """Write sequences [0, count) to this stage's L3 and evict them from
        device and host; returns the first key of each one's chain."""
        nodes = [
            _insert(self.cache, self.allocator, _seq(i))
            for i in range(_DEVICE_SEQS + count)
        ]
        chains = [self.cache.tree_core.get_hash_values(n) for n in nodes[:count]]
        self.tick_until(lambda: not self.cache.ongoing_backup)
        self.cache.evict_host(count * _SEQ)
        for chain in chains:
            assert self.cc.storage_backend.batch_exists(chain) == 2, chain
        return [chain[0] for chain in chains]

    def issue(self, tokens) -> CacheRequestHandle:
        handle = CacheRequestHandle(f"lookup-{tokens[0]}", 0)
        self.cache.prefetch_from_storage(
            handle, self.cache.root_node_handle(), array("q", tokens), None, None
        )
        return handle

    def poll(self, handle) -> bool:
        """One scheduler admission poll of ``handle``."""
        return self.cache.check_prefetch_progress(handle)

    def admit(self, handles) -> list[tuple[int, str]]:
        """Poll ``handles`` every tick until both stages admitted them all;
        returns (tick, rid) of each admission."""
        pending, admitted = list(handles), []

        def poll_pending():
            for handle in list(pending):
                if self.poll(handle):
                    pending.remove(handle)
                    admitted.append((self.ticks, handle.rid))
            return not pending

        self.tick_until(poll_pending)
        return admitted

    def drain_all(self):
        """Tick until every lookup was drained (the settled ones included)."""
        settle = self.cache._settle
        self.tick_until(lambda: not settle._handles and not settle._settled)

    def assert_same_on_both_stages(self, value):
        values = [None, None]
        torch.distributed.all_gather_object(values, value)
        assert values[0] == values[1], values


def _pp_flag_off(stage):
    """Flag off: no query-ahead thread, the ready-count exchange keeps its
    layout, no settle log line, and a miss takes the drain's revoke and re-issue
    at its drain."""
    cache, cc = stage.cache, stage.cc
    assert cache._settle is None and not cc.query_ahead
    assert cc.prefetch_query_thread is None
    assert all(t.name != "hicache-prefetch-query" for t in threading.enumerate())
    handle = stage.issue(_seq(50))
    stage.admit([handle])
    assert stage.exchange_lengths == {_ready_count_length(cc)}, stage.exchange_lengths
    assert stage.revokes == {handle.rid: 1}, stage.revokes
    assert handle.rid in cache.storage_prefetch_retries._pending
    settle_lines = [
        line
        for line in stage.lines
        if "HiCache L3 settle" in line or "settle-miss-at-pp0" in line
    ]
    assert not settle_lines, settle_lines


def _pp_mixed_lookups(stage):
    """Six lookups whose own hits differ by stage, under a two-page threshold.
    Every stage settles exactly those PP0's own query misses or finds below
    the threshold, in the same tick, with no re-issue; a PP0 hit that stage 1
    misses or finds short is revoked and re-issued at its drain (the MIN);
    a hit on both loads. Every lookup is still reduced and counted as without
    the flag."""
    cache, cc = stage.cache, stage.cc
    assert cc.query_ahead == (stage.rank == 0)
    assert any(
        "--enable-hicache-l3-settle-miss-at-pp0: engaged" in line
        for line in stage.lines
    ), stage.lines
    first = stage.store_in_l3(5)
    caps = ({first[2]: 0, first[3]: 1}, {first[1]: 0, first[4]: 1})[stage.rank]
    cc.storage_backend = _HidingBackend(cc.storage_backend, caps=caps)
    handles = [
        stage.issue(tokens)
        for tokens in (_seq(0), _seq(50), _seq(1), _seq(2), _seq(3), _seq(4))
    ]
    hit, absent, pp1_miss, pp0_miss, pp0_short, pp1_short = handles
    admitted = stage.admit(handles)
    stage.drain_all()
    stage.assert_same_on_both_stages(admitted)
    stage.assert_same_on_both_stages(stage.settled)
    settled = sorted(rid for _, rid in stage.settled)
    assert settled == sorted(h.rid for h in (absent, pp0_miss, pp0_short)), settled
    assert stage.revokes == {h.rid: 1 for h in handles[1:]}, stage.revokes
    assert sorted(cache.storage_prefetch_retries._pending) == sorted(
        [pp1_miss.rid, pp1_short.rid]
    )
    assert cache.pop_prefetch_loaded_tokens(hit) == _SEQ
    stats = cache.prefetch_outcome_stats_snapshot()
    outcomes = (
        stats["l3_demand_requests"],
        stats["revoked_full_miss"],
        stats["revoked_insufficient"],
    )
    assert outcomes == (6, 3, 2), stats
    assert cache._settle.counts == SettleCounts(settled=3, settled_tokens=3 * _SEQ)
    assert stage.exchange_lengths == {_ready_count_length(cc) + 2 + SETTLE_WINDOW}
    assert any(
        line.startswith(f"HiCache L3 settle stage {stage.rank}: settled ")
        for line in stage.lines
    ), stage.lines


def _pp_window_overflow(stage):
    """A one-lookup window, PP0 three queries ahead at the first tick, and
    stage 1 held in its own first query so that nothing is reduced or drained
    meanwhile: the window carries one lookup per tick, so the misses settle
    on the first and third ticks on both stages, both stages count the two
    overflows, and the hit between them settles nothing and loads once
    stage 1 resumes."""
    cache, cc = stage.cache, stage.cc
    stage.store_in_l3(1)
    hold = threading.Event()
    if stage.rank == 1:
        cc.storage_backend = _HidingBackend(cc.storage_backend, hold=hold)
    cache._settle = SettleWindow(width=1)
    handles = [stage.issue(tokens) for tokens in (_seq(50), _seq(0), _seq(51))]
    if stage.rank == 0:
        deadline = time.time() + 20
        while len(cc.take_local_hits(base=0, width=3)[0]) < 3:
            assert time.time() < deadline, "PP0 did not query ahead"
            time.sleep(0.005)
    torch.distributed.barrier()
    start = stage.ticks
    stage.tick_until(lambda: len(stage.settled) == 2)
    hold.set()
    stage.admit(handles)
    stage.drain_all()
    stage.assert_same_on_both_stages(stage.settled)
    expected = [(start + 1, handles[0].rid), (start + 3, handles[2].rid)]
    assert stage.settled == expected, (start, stage.settled)
    assert cache._settle.counts.window_overflows == 2, cache._settle.counts
    assert cache.pop_prefetch_loaded_tokens(handles[1]) == _SEQ


def _pp_settled_handle_requery(stage):
    """PP0 settles a lookup while stage 1 is still in its query; the same
    handle then re-queries the same tokens (a device-hit-loss re-issue) and
    hits. The settled lookup's drain, after the re-query was issued, is
    skipped: it neither revokes the re-query nor settles twice."""
    cache, cc = stage.cache, stage.cc
    first = stage.store_in_l3(1)[0]
    hold = threading.Event()
    if stage.rank == 0:
        cc.storage_backend = _HidingBackend(cc.storage_backend, caps_once={first: 0})
    else:
        cc.storage_backend = _HidingBackend(cc.storage_backend, hold=hold)
    handle = stage.issue(_seq(0))
    assert not stage.poll(handle)
    stage.tick_until(lambda: handle not in cache.ongoing_prefetch)
    assert stage.poll(handle)
    # Not reduced yet: stage 1 is still in its own query.
    assert cache._settle._settled == {0}, cache._settle._settled
    stage.issue(_seq(0))
    hold.set()
    stage.admit([handle])
    stage.drain_all()
    assert cache.pop_prefetch_loaded_tokens(handle) == _SEQ
    assert stage.revokes == {handle.rid: 1}, stage.revokes
    assert [rid for _, rid in stage.settled] == [handle.rid], stage.settled
    stage.assert_same_on_both_stages(stage.settled)
    stats = cache.prefetch_outcome_stats_snapshot()
    assert (stats["l3_demand_requests"], stats["revoked_full_miss"]) == (2, 1), stats


def _pp_settle_without_exclusive_l3(stage):
    """Exclusive L3 off: a PP0 miss settles the same way."""
    assert stage.cache._exclusive_l3 is None
    handle = stage.issue(_seq(50))
    stage.admit([handle])
    stage.drain_all()
    assert [rid for _, rid in stage.settled] == [handle.rid], stage.settled
    stage.assert_same_on_both_stages(stage.settled)
    assert handle.rid not in stage.cache.storage_prefetch_retries._pending


def _attach_file_backend(stage):
    attached, message = stage.cache.attach_storage_backend(
        "file",
        storage_backend_extra_config_json=json.dumps({"prefetch_threshold": 2 * _PAGE}),
    )
    assert attached, message
    assert stage.cc.query_ahead == (stage.rank == 0)


def _pp_settle_after_reattach(stage):
    """A detach turns settling off and an attach engages it again, the window
    starting at the lookups issued before the detach: a miss after the attach
    settles in the same tick on both stages, with no re-issue."""
    cache, cc = stage.cache, stage.cc
    before = stage.issue(_seq(50))
    stage.admit([before])
    stage.drain_all()
    detached, message = cache.detach_storage_backend()
    assert detached, message
    assert cache._settle is None
    _attach_file_backend(stage)
    assert cache._settle.base == cc.next_prefetch_seq == 1, cache._settle.base
    after = stage.issue(_seq(51))
    stage.admit([after])
    stage.drain_all()
    stage.assert_same_on_both_stages(stage.settled)
    assert [rid for _, rid in stage.settled] == [before.rid, after.rid], stage.settled
    assert after.rid not in cache.storage_prefetch_retries._pending


def _pp_settle_after_late_attach(stage):
    """Launched with the flag and no storage backend: inactive, and an attach
    engages it on every stage; a miss then settles in the same tick on both
    stages, with no re-issue."""
    cache = stage.cache
    assert cache._settle is None
    assert any(
        "set but inactive" in line and "attaching a backend engages it" in line
        for line in stage.lines
    ), stage.lines
    _attach_file_backend(stage)
    assert cache._settle.base == 0, cache._settle.base
    handle = stage.issue(_seq(50))
    stage.admit([handle])
    stage.drain_all()
    stage.assert_same_on_both_stages(stage.settled)
    assert [rid for _, rid in stage.settled] == [handle.rid], stage.settled
    assert handle.rid not in cache.storage_prefetch_retries._pending


def _pp_move_on_reload(stage):
    """Stage 1's own query finds one page of a two-page chain, so both stages
    load and insert that page alone: each queues the removal of exactly that
    page from its own L3 once the page is in its host tree, keeps the second
    page, and the two stages remove the same pages."""
    cache, cc = stage.cache, stage.cc
    assert cache._l3_moves_on_reload
    nodes = [_insert(cache, stage.allocator, _seq(i)) for i in range(_DEVICE_SEQS + 1)]
    chain = cache.tree_core.get_hash_values(nodes[0])
    stage.tick_until(lambda: not cache.ongoing_backup)
    cache.evict_host(_SEQ)
    backend = cc.storage_backend
    assert backend.batch_exists(chain) == 2
    queued = []
    remove_storage_pages = cc.remove_storage_pages

    def spy_remove_storage_pages(keys, **kwargs):
        # The scheduler thread queues the removal; the host tree already holds it.
        queued.append((_match(cache, _seq(0)).host_hit_length, list(keys)))
        remove_storage_pages(keys, **kwargs)

    cc.remove_storage_pages = spy_remove_storage_pages
    if stage.rank == 1:
        cc.storage_backend = _HidingBackend(backend, caps={chain[0]: 1})
    handle = stage.issue(_seq(0))
    stage.admit([handle])
    stage.tick_until(lambda: not backend.exists(chain[0]))
    assert queued == [(_PAGE, chain[:1])], queued
    assert cache.pop_prefetch_loaded_tokens(handle) == _PAGE
    assert backend.exists(chain[1])
    assert cache._exclusive_l3.counters.moved_tokens == _PAGE
    stage.assert_same_on_both_stages(queued)


_PP_SETTLE_SCENARIOS = (
    (_pp_flag_off, {}),
    (_pp_mixed_lookups, {"settle": True}),
    (_pp_window_overflow, {"settle": True}),
    (_pp_settled_handle_requery, {"settle": True}),
    (_pp_settle_without_exclusive_l3, {"settle": True, "exclusive": False}),
    (_pp_settle_after_reattach, {"settle": True}),
    (_pp_settle_after_late_attach, {"settle": True, "storage_backend": None}),
    (_pp_move_on_reload, {"move_on_reload": True, "prefetch_threshold": _PAGE}),
)


def _pp_settle_stages(rank, rendezvous_dir, tree_core_backend):
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous_dir}/gloo",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=120),
    )
    try:
        for scenario, build in _PP_SETTLE_SCENARIOS:
            with contextlib.ExitStack() as cleanup:
                stage = _Stage(
                    cleanup,
                    rank=rank,
                    rendezvous_dir=rendezvous_dir,
                    name=scenario.__name__,
                    tree_core_backend=tree_core_backend,
                    **build,
                )
                scenario(stage)
    finally:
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
        settle: bool = False,
        query_ahead: bool = False,
        move_on_reload: bool = False,
        read_lease_s: float = 0.0,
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
            settle=settle,
            query_ahead=query_ahead,
            move_on_reload=move_on_reload,
            read_lease_s=read_lease_s,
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

    def _host_pages_stored(self, tokens) -> bool:
        """Whether every host page of ``tokens``' last host node is believed
        stored in L3."""
        node = _match(self.cache, tokens).last_host_node
        spec = self.cache.tree_core.build_storage_backup_spec(node, False)
        return self.tracker.is_stored(spec.host_value)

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

    def _issue_lookup(self, tokens, attempt=0):
        handle = CacheRequestHandle(f"lookup-{tokens[0]}", attempt)
        self.cache.prefetch_from_storage(
            handle, self.cache.root_node_handle(), array("q", tokens), None, None
        )
        return handle

    def test_settle_without_pipeline_stages_is_inactive(self):
        """The flag needs PP: a single stage says why it is inactive, starts
        no query-ahead thread, and a miss takes the drain's revoke and re-issue."""
        with self.assertLogs(_CACHE_LOGGER, level="WARNING") as logs:
            self._build(settle=True)
        self.assertIn(
            "--enable-hicache-l3-settle-miss-at-pp0: set but inactive",
            "\n".join(logs.output),
        )
        self.assertIsNone(self.cache._settle)
        self.assertIsNone(self.cc.prefetch_query_thread)
        handle = self._issue_lookup(_seq(50))
        _tick_until(self.cache, lambda: self.cache.check_prefetch_progress(handle))
        self.assertIn(handle.rid, self.cache.storage_prefetch_retries._pending)

    def test_a_failed_query_ahead_answers_an_unsettled_miss(self):
        """PP0's query-ahead thread survives a raising query: the lookup still
        reaches its reduce, with no hits and no own result (so the window does
        not settle it), takes the drain's revoke and re-issue, and the re-issue
        hits."""
        self._build(query_ahead=True)
        self.assertTrue(self.cc.prefetch_query_thread.is_alive())
        self._insert_seqs(_DEVICE_SEQS + 1)
        self._settle_writes()
        self.cache.evict_host(_SEQ)
        self.cc.keeps_local_hits = True
        query = self.cc._storage_hit_query
        calls = []

        def query_failing_once(operation):
            calls.append(operation)
            if len(calls) == 1:
                raise RuntimeError("injected storage query failure")
            return query(operation)

        self.cc._storage_hit_query = query_failing_once
        handle = self._issue_lookup(_seq(0))
        seq = self.cache.ongoing_prefetch[handle].operation.prefetch_seq
        _tick_until(self.cache, lambda: self.cache.check_prefetch_progress(handle))
        self.assertEqual(self.cache.pop_prefetch_loaded_tokens(handle), 0)
        self.assertIn(handle.rid, self.cache.storage_prefetch_retries._pending)
        self.assertEqual(self.cc.query_ahead_failures, 1)
        self.assertEqual(self.cc.take_local_hits(base=seq, width=1), ([None], False))
        retry = self._issue_lookup(_seq(0), attempt=1)
        _tick_until(self.cache, lambda: self.cache.check_prefetch_progress(retry))
        self.assertEqual(self.cache.pop_prefetch_loaded_tokens(retry), _SEQ)

    def test_a_stop_reduces_every_lookup_queued_behind_the_query_ahead(self):
        """At a stop the lookups still queued are answered as misses without a
        backend call, and every one still takes its reduce (which the other
        ranks wait in) before both threads exit."""
        self._build(query_ahead=True)
        entered, release = threading.Event(), threading.Event()
        query = self.cc._storage_hit_query
        calls = []

        def gated_query(operation):
            calls.append(operation)
            entered.set()
            release.wait(timeout=30)
            return query(operation)

        self.cc._storage_hit_query = gated_query
        operations = [
            self.cache.ongoing_prefetch[self._issue_lookup(_seq(50 + i))].operation
            for i in range(3)
        ]
        self.assertTrue(entered.wait(timeout=10))
        threading.Timer(0.2, release.set).start()
        self.cc._stop_storage_threads()
        reduced = []
        while not self.cc.prefetch_hit_queue.empty():
            reduced.append(self.cc.prefetch_hit_queue.get())
        self.assertEqual(reduced, operations)
        self.assertEqual(calls, operations[:1])
        self.assertIsNone(self.cc.prefetch_query_thread)
        self.assertIsNone(self.cc.prefetch_thread)

    def test_a_dead_query_ahead_thread_is_reported_and_stops_without_a_hang(self):
        """An exception escaping the query-ahead loop makes it a dead storage
        worker (the next tick raises), and the stop still ends the reduce
        thread behind it instead of waiting for operations that never come."""
        self._build(query_ahead=True)
        query_thread = self.cc.prefetch_query_thread

        def failing_dequeue(operation):
            raise RuntimeError("injected query-ahead failure")

        self.cc._on_prefetch_dequeue = failing_dequeue
        self._issue_lookup(_seq(50))
        query_thread.join(timeout=20)
        self.assertFalse(query_thread.is_alive())
        self.assertEqual(self.cc.dead_storage_workers(), ["hicache-prefetch-query"])
        started = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "hicache-prefetch-query"):
            self.cc._stop_storage_threads()
        # Far below the join bound: the reduce thread did not wait it out.
        self.assertLess(time.monotonic() - started, 10.0)
        self.assertFalse(self.cc.prefetch_thread.is_alive())
        self.cc._storage_worker_failures.clear()

    def test_pp_stages_settle_pp0_misses_in_the_same_tick(self):
        with tempfile.TemporaryDirectory(prefix="hicache-l3-settle-pp-") as d:
            torch.multiprocessing.spawn(
                _pp_settle_stages,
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

    def _store_seq0_in_l3_only(self, **build) -> list[str]:
        """Sequence 0 written to L3 and evicted from device and host; returns
        its hash chain."""
        self._build(**build)
        nodes = self._insert_seqs(_DEVICE_SEQS + 2)
        chain = self.cache.tree_core.get_hash_values(nodes[0])
        self._settle_writes()
        self.cache.evict_host(2 * _SEQ)
        self.assertEqual(_match(self.cache, _seq(0)).host_hit_length, 0)
        self.assertEqual(self._stored_pages(chain), 2)
        return chain

    def _pause_writes(self, paused: bool = True):
        """Hold exclusive L3 writes (no host use reaches the start), so a
        reloaded page is not written back before the test looks."""
        tracker = self.tracker
        if paused:
            tracker.start_used_tokens = tracker.host_tokens + 1
        else:
            tracker.start_used_tokens = tracker.host_tokens - tracker.reserve_tokens

    def test_move_on_reload_removes_the_l3_copy_and_writes_the_page_again(self):
        chain = self._store_seq0_in_l3_only(move_on_reload=True)
        spy = self.cc.storage_backend = _RemoveSpy(self.cc.storage_backend)
        self._pause_writes()
        self._prefetch(self.cache.root_node_handle(), _seq(0))
        self.assertEqual(_match(self.cache, _seq(0)).host_hit_length, _SEQ)
        _tick_until(self.cache, spy.removed_event.is_set)
        self.assertEqual(spy.removed, [chain])
        self.assertEqual(self._stored_pages(chain), 0)
        self.assertEqual(self.tracker.counters.moved_tokens, _SEQ)
        self.assertFalse(self._host_pages_stored(_seq(0)))
        # Host-only again, the page is written back ahead of host eviction.
        self._pause_writes(False)
        _tick_until(self.cache, lambda: self._stored_pages(chain) == 2)
        self.cache.evict_host(_SEQ)
        self.assertEqual(_match(self.cache, _seq(0)).host_hit_length, 0)
        self.assertEqual(self._lost_tokens(), 0)
        self._prefetch(self.cache.root_node_handle(), _seq(0))
        self.assertEqual(_match(self.cache, _seq(0)).host_hit_length, _SEQ)

    def test_a_reload_without_move_keeps_its_l3_copy(self):
        chain = self._store_seq0_in_l3_only()
        self.assertFalse(self.cache._l3_moves_on_reload)
        spy = self.cc.storage_backend = _RemoveSpy(self.cc.storage_backend)
        self._prefetch(self.cache.root_node_handle(), _seq(0))
        self._settle_writes()
        self.assertEqual(spy.removed, [])
        self.assertEqual(self._stored_pages(chain), 2)
        self.assertTrue(self._host_pages_stored(_seq(0)))
        self.assertEqual(self.tracker.written_host_only_tokens, 0)
        self.assertNotIn("reload moves", self.tracker.counters.summary(stage=0))

    def test_a_lookup_racing_a_removal_reads_a_miss_and_admits_from_host(self):
        """Two lookups of one chain query before the first reload lands; the
        second's read comes after the first's removal, finds nothing, and the
        request is served from the host copy the first inserted."""
        chain = self._store_seq0_in_l3_only(move_on_reload=True)
        hold = threading.Event()
        self.addCleanup(hold.set)
        spy = self.cc.storage_backend = _RemoveSpy(self.cc.storage_backend, hold=hold)
        self._pause_writes()
        first, second = CacheRequestHandle("first", 0), CacheRequestHandle("second", 0)
        for handle in (first, second):
            self.cache.prefetch_from_storage(
                handle, self.cache.root_node_handle(), array("q", _seq(0)), None, None
            )
        _tick_until(self.cache, lambda: self.cache.check_prefetch_progress(first))
        _tick_until(self.cache, spy.removed_event.is_set)
        self.assertEqual(self._stored_pages(chain), 0)
        hold.set()
        _tick_until(self.cache, lambda: self.cache.check_prefetch_progress(second))
        self.assertEqual(self.cache.pop_prefetch_loaded_tokens(first), _SEQ)
        self.assertEqual(self.cache.pop_prefetch_loaded_tokens(second), 0)
        self.assertEqual(_match(self.cache, _seq(0)).host_hit_length, _SEQ)
        self.assertEqual(self.tracker.counters.moved_tokens, _SEQ)
        self.assertEqual(self._lost_tokens(), 0)

    def test_a_failed_removal_is_counted_and_the_page_still_written_again(self):
        chain = self._store_seq0_in_l3_only(move_on_reload=True)
        spy = self.cc.storage_backend = _RemoveSpy(self.cc.storage_backend, fail=True)
        self._pause_writes()
        self._prefetch(self.cache.root_node_handle(), _seq(0))
        _tick_until(self.cache, lambda: self.cc.storage_remove_misses == 2)
        self.assertEqual(spy.removed, [chain])
        self.assertEqual(self._stored_pages(chain), 2)
        self.assertFalse(self._host_pages_stored(_seq(0)))
        # Believed unstored, the page is written again; nothing is lost.
        self._pause_writes(False)
        _tick_until(self.cache, lambda: self.tracker.written_host_only_tokens == _SEQ)
        self.cache.evict_host(_SEQ)
        self.assertEqual(self._lost_tokens(), 0)
        self.cache._report_exclusive_l3_summary()
        self.assertTrue(
            self.tracker.counters.summary(stage=0, moves=True).endswith(
                f", reload moves {_SEQ} (cancelled 0, remove misses 2), cancelled "
                "moves: left tree 0, written again 0"
            )
        )
        self.assertEqual(self.cc.dead_storage_workers(), [])

    def test_only_the_kv_writer_removes_pages(self):
        """A removal is ordered only behind its own rank's writes, so a rank
        that does not write the KV (replicated MLA KV on TP rank > 0) skips it.
        The test drives the controller's backup loop itself."""
        self._build()
        cc = self.cc
        cc._stop_storage_threads()
        for writer in (True, False):
            backend = mock.Mock()
            backend.batch_remove_v2.return_value = 1
            with (
                self.subTest(writer=writer),
                mock.patch.object(cc, "storage_backend", backend),
                mock.patch.object(
                    type(cc),
                    "backup_skip",
                    new_callable=mock.PropertyMock,
                    return_value=not writer,
                ),
            ):
                cc.storage_stop_event = threading.Event()
                cc.backup_queue = _DrainOnceQueue(cc.storage_stop_event)
                cc.storage_remove_misses = 0
                cc.remove_storage_pages(["a", "b"])
                cc.backup_thread_func()
                self.assertEqual(backend.batch_remove_v2.call_count, int(writer))
                self.assertEqual(cc.storage_remove_misses, int(writer))

    def _make_parked_moves_due(self):
        moves = self.cache._l3_pending_moves
        for i, move in enumerate(moves):
            moves[i] = move._replace(due=0.0)
        _tick_until(self.cache, lambda: not self.cache._l3_pending_moves)

    def test_a_reload_that_leaves_the_tree_first_keeps_its_l3_copy(self):
        """Its L3 copy is then the only one, so the parked removal is dropped
        and a later lookup still finds the page in L3."""
        chain = self._store_seq0_in_l3_only(move_on_reload=True, read_lease_s=3600.0)
        spy = self.cc.storage_backend = _RemoveSpy(self.cc.storage_backend)
        self._pause_writes()
        self._prefetch(self.cache.root_node_handle(), _seq(0))
        self.assertEqual(len(self.cache._l3_pending_moves), 1)
        self.cache.evict_host(_SEQ)
        self.assertEqual(_match(self.cache, _seq(0)).host_hit_length, 0)
        self._make_parked_moves_due()
        self.assertEqual(spy.removed, [])
        self.assertEqual(self.tracker.counters.move_cancelled_tokens, _SEQ)
        self.assertEqual(self.tracker.counters.move_cancelled_left_tree_tokens, _SEQ)
        self.assertEqual(self.tracker.counters.move_cancelled_written_tokens, 0)
        self.assertEqual(self.tracker.counters.moved_tokens, 0)
        self.assertEqual(self._stored_pages(chain), 2)
        self._prefetch(self.cache.root_node_handle(), _seq(0))
        self.assertEqual(_match(self.cache, _seq(0)).host_hit_length, _SEQ)

    def test_a_reload_written_again_first_keeps_its_l3_copy(self):
        """A write of the node before the lease expired makes the L3 copy the
        stored one, so the parked removal is dropped."""
        chain = self._store_seq0_in_l3_only(move_on_reload=True, read_lease_s=3600.0)
        spy = self.cc.storage_backend = _RemoveSpy(self.cc.storage_backend)
        self._pause_writes()
        self._prefetch(self.cache.root_node_handle(), _seq(0))
        self._pause_writes(False)
        _tick_until(self.cache, lambda: self.tracker.written_host_only_tokens == _SEQ)
        self._make_parked_moves_due()
        self.assertEqual(spy.removed, [])
        self.assertEqual(self.tracker.counters.move_cancelled_tokens, _SEQ)
        self.assertEqual(self.tracker.counters.move_cancelled_written_tokens, _SEQ)
        self.assertEqual(self._stored_pages(chain), 2)

    def test_a_reload_partly_written_again_first_keeps_its_l3_copy(self):
        """The write stores the first page and fails the second; the first is
        believed stored, so the parked removal, which would delete it, is
        dropped."""
        chain = self._store_seq0_in_l3_only(move_on_reload=True, read_lease_s=3600.0)
        spy = self.cc.storage_backend = _RemoveSpy(
            _KeyedBackend(self.cc.storage_backend, chain[1:])
        )
        self._pause_writes()
        self._prefetch(self.cache.root_node_handle(), _seq(0))
        with mock.patch(
            "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller."
            "STORAGE_BATCH_SIZE",
            1,
        ):
            self._pause_writes(False)
            _tick_until(
                self.cache, lambda: self.tracker.written_host_only_tokens == _PAGE
            )
        self._make_parked_moves_due()
        self.assertEqual(spy.removed, [])
        self.assertEqual(self.tracker.counters.move_cancelled_tokens, _SEQ)
        self.assertEqual(self.tracker.counters.move_cancelled_written_tokens, _SEQ)
        self.assertEqual(self._stored_pages(chain), 2)

    def test_a_split_reload_whose_prefix_is_written_again_keeps_its_l3_copy(self):
        """A lookup splits the reloaded node; the suffix's write fails and the
        split-off prefix is written next. The parked removal, which would delete
        the prefix's pages, is dropped."""
        self._build(move_on_reload=True, read_lease_s=3600.0)
        tokens = _seq(0, pages=4)
        _insert(self.cache, self.allocator, tokens)
        self._insert_seqs(1 + _DEVICE_SEQS, first=1)
        chain = self.cache.tree_core.get_hash_values(
            _match(self.cache, tokens).last_host_node
        )
        self._settle_writes()
        self.cache.evict_host(len(tokens))
        self.assertEqual(_match(self.cache, tokens).host_hit_length, 0)
        self.assertEqual(self._stored_pages(chain), 4)
        self._pause_writes()
        self._prefetch(self.cache.root_node_handle(), tokens)
        self.assertEqual(_match(self.cache, tokens).host_hit_length, len(tokens))
        _match(self.cache, tokens[: 2 * _PAGE] + [7] * _PAGE)
        spy = self.cc.storage_backend = _RemoveSpy(
            _KeyedBackend(self.cc.storage_backend, chain[2:])
        )
        writes = self.writes.call_count
        self._pause_writes(False)
        _tick_until(self.cache, lambda: self.writes.call_count == writes + 2)
        self._settle_writes()
        self.assertEqual(
            [list(c.args[2]) for c in self.writes.call_args_list[writes:]],
            [list(chain[2:]), list(chain[:2])],
        )
        self._make_parked_moves_due()
        self.assertEqual(spy.removed, [])
        self.assertEqual(self.tracker.counters.move_cancelled_tokens, len(tokens))
        self.assertEqual(
            self.tracker.counters.move_cancelled_written_tokens, len(tokens)
        )
        self.assertEqual(self._stored_pages(chain), 4)

    def test_a_reload_moved_to_new_host_slots_keeps_its_l3_copy(self):
        """The reload is loaded back, host eviction reclaims its host copy, and
        a device eviction backs the node up to new host slots, which are written
        again. The parked removal, which would delete that write, is dropped,
        and host eviction then leaves the page in L3."""
        chain = self._store_seq0_in_l3_only(move_on_reload=True, read_lease_s=3600.0)
        spy = self.cc.storage_backend = _RemoveSpy(self.cc.storage_backend)
        self._pause_writes()
        self._prefetch(self.cache.root_node_handle(), _seq(0))
        reloaded = self.cache.tree_core.build_storage_backup_spec(
            _match(self.cache, _seq(0)).last_host_node, False
        ).host_value
        self._load_back_for_a_batch(_seq(0))
        self.engine.finish_loads()
        self.cache.loading_check()
        self.cache.evict_host(_SEQ)
        self.cache.evict(EvictParams(num_tokens=_DEVICE_SEQS * _SEQ))
        # Back on host only, in slots other than the reload's.
        match = _match(self.cache, _seq(0))
        self.assertEqual(match.host_hit_length, _SEQ)
        spec = self.cache.tree_core.build_storage_backup_spec(
            match.last_host_node, False
        )
        self.assertFalse(bool(torch.isin(spec.host_value, reloaded).any()))
        self._pause_writes(False)
        _tick_until(self.cache, lambda: self._host_pages_stored(_seq(0)))
        self._settle_writes()
        self._make_parked_moves_due()
        self.assertEqual(spy.removed, [])
        self.assertEqual(self.tracker.counters.move_cancelled_tokens, _SEQ)
        self.assertEqual(self.tracker.counters.move_cancelled_written_tokens, _SEQ)
        self.assertEqual(self._stored_pages(chain), 2)
        self.cache.evict_host(self.cc.mem_pool_host.size)
        self.assertEqual(_match(self.cache, _seq(0)).host_hit_length, 0)
        self.assertEqual(self._lost_tokens(), 0)
        self._prefetch(self.cache.root_node_handle(), _seq(0))
        self.assertEqual(_match(self.cache, _seq(0)).host_hit_length, _SEQ)

    def test_a_reload_whose_host_copy_was_reclaimed_is_moved(self):
        """The reload is loaded back and host eviction reclaims its host copy (a
        device duplicate). Nothing writes its pages again before the removal
        falls due, so the L3 copy is removed; a device eviction then demotes the
        page to host, it is written again from there, and host eviction leaves
        it in L3."""
        chain = self._store_seq0_in_l3_only(move_on_reload=True, read_lease_s=3600.0)
        spy = self.cc.storage_backend = _RemoveSpy(self.cc.storage_backend)
        self._pause_writes()
        self._prefetch(self.cache.root_node_handle(), _seq(0))
        self._load_back_for_a_batch(_seq(0))
        self.engine.finish_loads()
        self.cache.loading_check()
        self.cache.evict_host(_SEQ)
        self._make_parked_moves_due()
        _tick_until(self.cache, spy.removed_event.is_set)
        self.assertEqual(spy.removed, [chain])
        counters = self.tracker.counters
        self.assertEqual(counters.moved_tokens, _SEQ)
        self.assertEqual(counters.move_cancelled_tokens, 0)
        self.cache.evict(EvictParams(num_tokens=_DEVICE_SEQS * _SEQ))
        self.assertEqual(_match(self.cache, _seq(0)).host_hit_length, _SEQ)
        self._pause_writes(False)
        _tick_until(self.cache, lambda: self._host_pages_stored(_seq(0)))
        self._settle_writes()
        self.assertEqual(self._stored_pages(chain), 2)
        self.cache.evict_host(self.cc.mem_pool_host.size)
        self.assertEqual(_match(self.cache, _seq(0)).host_hit_length, 0)
        self.assertEqual(self._lost_tokens(), 0)
        self._prefetch(self.cache.root_node_handle(), _seq(0))
        self.assertEqual(_match(self.cache, _seq(0)).host_hit_length, _SEQ)

    def test_a_removal_counts_a_page_already_gone_as_removed(self):
        chain = self._store_seq0_in_l3_only(move_on_reload=True)
        backend = self.cc.storage_backend
        self.assertEqual(backend.batch_remove_v2(chain), 0)
        self.assertEqual(self._stored_pages(chain), 0)
        self.assertEqual(backend.batch_remove_v2(chain), 0)

    def test_move_on_reload_needs_exclusive_l3_and_a_backend_that_removes(self):
        for build, patch, reason in (
            (
                {"exclusive": False},
                None,
                "needs --enable-hicache-exclusive-l3 engaged",
            ),
            (
                {},
                (UnifiedRadixCache, "_uses_sharded_storage", True),
                "KV-sharded storage",
            ),
            (
                {},
                (HiCacheFile, "supports_batch_remove", False),
                "HiCacheFile cannot remove pages",
            ),
        ):
            with self.subTest(reason=reason), contextlib.ExitStack() as stack:
                if patch is not None:
                    target, name, value = patch
                    stack.enter_context(
                        mock.patch.object(target, name, return_value=value)
                    )
                with self.assertLogs(_CACHE_LOGGER, level="WARNING") as logs:
                    self._build(move_on_reload=True, **build)
                self.assertFalse(self.cache._l3_moves_on_reload)
                self.assertIn(
                    "--enable-hicache-exclusive-l3-move-on-reload: set but "
                    f"inactive ({reason})",
                    "\n".join(logs.output),
                )

    def test_a_runtime_attach_engages_move_on_reload_again(self):
        self._build(move_on_reload=True)
        detached, message = self.cache.detach_storage_backend()
        self.assertTrue(detached, message)
        self.assertFalse(self.cache._l3_moves_on_reload)
        attached, message = self.cache.attach_storage_backend("file")
        self.assertTrue(attached, message)
        self.assertTrue(self.cache._l3_moves_on_reload)

    def test_clearing_the_backend_drops_the_parked_moves(self):
        """The cleared L3 holds no reload's copy, so nothing is removed later."""
        self._store_seq0_in_l3_only(move_on_reload=True, read_lease_s=3600.0)
        self._pause_writes()
        self._prefetch(self.cache.root_node_handle(), _seq(0))
        self.assertEqual(len(self.cache._l3_pending_moves), 1)
        self.assertTrue(self.cache.clear_storage_backend())
        self.assertTrue(self.cache._l3_moves_on_reload)
        self.assertEqual(len(self.cache._l3_pending_moves), 0)

    def test_a_cache_reset_drops_the_parked_moves(self):
        """The reset frees the reloads' nodes and host slots; a parked removal
        must not run against whatever reuses them."""
        self._store_seq0_in_l3_only(move_on_reload=True, read_lease_s=3600.0)
        self._pause_writes()
        self._prefetch(self.cache.root_node_handle(), _seq(0))
        self.assertEqual(len(self.cache._l3_pending_moves), 1)
        self.cache.reset()
        self.assertTrue(self.cache._l3_moves_on_reload)
        self.assertEqual(len(self.cache._l3_pending_moves), 0)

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

    def _build_fenced_prefill(self) -> list:
        """A PD prefill cache without overlap scheduling whose D2H copies land only
        when the host waits on them. Returns the log of (stream, event) waits."""
        self._build()
        self.enterContext(get_disagg().override(disaggregation_mode="prefill"))
        waits = []
        forward = SimpleNamespace(wait_event=lambda e: waits.append(("forward", e)))
        current = SimpleNamespace(wait_event=lambda e: waits.append(("current", e)))
        self.enterContext(
            mock.patch.object(
                urc_module.device_module, "current_stream", return_value=current
            )
        )
        self.cc.write_fence_stream = self.cc.load_fence_stream = forward
        self.cc.forward_on_fence_stream = False
        self.engine = _PendingCopyL2Engine(self.cc.layer_done_counter)
        self.cc.l2_transfer_engine = self.engine
        return waits

    def test_a_prefill_eviction_fences_its_copies_instead_of_waiting(self):
        """PD prefill without overlap scheduling: an eviction orders the freed
        device pages behind its D2H copies on the forward and current streams
        instead of waiting on the host, and an L3 write reads host pages only
        after every fenced copy landed."""
        waits = self._build_fenced_prefill()
        self.assertTrue(self.cache._can_fence_write_back_on_streams())
        with mock.patch.object(self.cc, "forward_on_fence_stream", True):
            self.assertFalse(self.cache._can_fence_write_back_on_streams())
        with get_disagg().override(disaggregation_mode="null"):
            self.assertFalse(self.cache._can_fence_write_back_on_streams())

        nodes = self._insert_seqs(_DEVICE_SEQS + 2)
        self.assertEqual(self.engine.pending_copies, 2)
        fenced = [ack.finish_event for ack in self.cache._fenced_write_acks]
        self.assertEqual(len(fenced), 2)
        self.assertEqual(
            sorted((stream, id(event)) for stream, event in waits),
            sorted((s, id(e)) for e in fenced for s in ("forward", "current")),
        )
        self.assertEqual(_match(self.cache, _seq(0)).host_hit_length, _SEQ)

        pending_at_write = []
        write_storage = self.writes.side_effect

        def write_after_the_copies(*args, **kwargs):
            pending_at_write.append(self.engine.pending_copies)
            return write_storage(*args, **kwargs)

        self.writes.side_effect = write_after_the_copies
        self._settle_writes()
        self.assertEqual(self._written_nodes(nodes), nodes[:2])
        self.assertEqual(pending_at_write, [0, 0])

    def test_a_prefetch_takes_host_pages_only_after_the_fenced_copies(self):
        """A fenced copy's victim can leave host before the copy lands, so its
        host pages can go to a storage prefetch: the prefetch reaches the storage
        thread only after every fenced copy landed."""
        self._build_fenced_prefill()
        self._insert_seqs(_DEVICE_SEQS + 2)
        self._settle_writes()
        self.cache.evict_host(2 * _SEQ)
        self.assertEqual(_match(self.cache, _seq(0)).host_hit_length, 0)
        _insert(self.cache, self.allocator, _seq(_DEVICE_SEQS + 2))
        self.assertEqual(self.engine.pending_copies, 1)

        pending_at_put = []
        put = self.cc.prefetch_buffer.put

        def put_after_the_copies(*args, **kwargs):
            pending_at_put.append(self.engine.pending_copies)
            return put(*args, **kwargs)

        with (
            mock.patch.object(
                self.cc.prefetch_buffer, "put", side_effect=put_after_the_copies
            ),
            # Leaves the prefetch hand-off as the only host wait.
            mock.patch.object(self.cache, "_write_oldest_host_pages_to_l3"),
        ):
            self._prefetch(self.cache.root_node_handle(), _seq(0))
        self.assertEqual(pending_at_put, [0])
        self.assertEqual(_match(self.cache, _seq(0)).host_hit_length, _SEQ)

    def test_a_reset_waits_for_the_fenced_copies(self):
        self._build_fenced_prefill()
        self._insert_seqs(_DEVICE_SEQS + 1)
        self.assertEqual(self.engine.pending_copies, 1)
        pending_at_clear = []
        host_pool = self.cc.mem_pool_host
        clear = host_pool.clear

        def clear_after_the_copies():
            pending_at_clear.append(self.engine.pending_copies)
            clear()

        with mock.patch.object(host_pool, "clear", side_effect=clear_after_the_copies):
            self.cache.reset()
        self.assertEqual(pending_at_clear, [0])

    def test_turning_exclusive_l3_off_waits_for_the_fenced_copies(self):
        """Once exclusive L3 is off the storage hand-offs no longer wait for
        fenced copies, so turning it off (here by a detach) waits for them."""
        self._build_fenced_prefill()
        self._insert_seqs(_DEVICE_SEQS + 1)
        self.assertEqual(self.engine.pending_copies, 1)
        detached, message = self.cache.detach_storage_backend()
        self.assertTrue(detached, message)
        self.assertIsNone(self.cache._exclusive_l3)
        self.assertEqual(self.engine.pending_copies, 0)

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


class TestL3SettleWindow(CustomTestCase):
    def test_any_pp0_rank_miss_settles_and_progress_waits_for_every_rank(self):
        """The exchange MIN-reduces the slots over PP0's TP ranks: one rank's
        own miss or below-threshold hit settles a lookup (the reduced hit is
        at most that rank's own), a lookup not every rank has queried waits,
        and a hit at the threshold or a failed query settles nothing."""
        window = SettleWindow(width=4)
        rank_a = window.slots([8, 0, 4, None], overflow=False, threshold=4)
        rank_b = window.slots([8, 8, 3], overflow=False, threshold=4)
        self.assertEqual(window.apply([min(p) for p in zip(rank_a, rank_b)]), [1, 2])
        self.assertEqual(window.base, 3)
        rank_a = window.slots([None], overflow=False, threshold=4)
        rank_b = window.slots([4, 0], overflow=False, threshold=4)
        self.assertEqual(window.apply([min(p) for p in zip(rank_a, rank_b)]), [])
        self.assertEqual(window.base, 4)

    def test_summary_reports_cumulative_counts_once_a_period(self):
        window = SettleWindow()
        self.assertFalse(window.take_summary(now=0.0))
        window.counts = SettleCounts(
            settled=2, settled_tokens=16, window_overflows=1, query_ahead_failures=3
        )
        self.assertEqual(
            window.counts.summary(stage=1),
            "HiCache L3 settle stage 1: settled 2 (16 tokens), window overflows "
            "1, query-ahead failures 3",
        )
        self.assertTrue(window.take_summary(now=0.0))
        window.counts.settled += 1
        self.assertFalse(window.take_summary(now=30.0))
        self.assertTrue(window.take_summary(now=60.0))

    def test_reset_forgets_registered_and_settled_lookups(self):
        window = SettleWindow()
        window.register(0, "a")
        window.register(1, "b")
        window.mark_settled(1)
        self.assertEqual(window.pop_handle(0), "a")
        self.assertIsNone(window.pop_handle(0))
        window.register(2, "c")
        window.reset()
        self.assertIsNone(window.pop_handle(1))
        self.assertIsNone(window.pop_handle(2))
        self.assertFalse(window.take_settled(1))
        window.mark_settled(3)
        self.assertTrue(window.take_settled(3))
        self.assertFalse(window.take_settled(3))


class _DrainOnceQueue(queue.Queue):
    """A backup queue that stops its worker once it has been drained."""

    def __init__(self, stop: threading.Event):
        super().__init__()
        self._stop = stop

    def get(self, block=True, timeout=None):
        try:
            return super().get(block=False)
        except queue.Empty:
            self._stop.set()
            raise


class TestMooncakeRemoveMisses(CustomTestCase):
    def test_an_absent_object_is_removed_and_a_leased_one_is_a_miss(self):
        """A trailing-pages pool (Mamba) holds an object only at the last page
        of each write, so the removal finds the other pages' objects absent."""
        removed, not_found, has_lease = 0, -704, -706
        self.assertEqual(
            remove_misses(
                ["p0_k", "p0_mamba", "p1_k", "p1_mamba"],
                [removed, not_found, has_lease, removed],
            ),
            [("p1_k", has_lease)],
        )



class TestStorageWriteLog(CustomTestCase):
    """The key log move on reload checks a parked removal against."""

    def test_a_write_after_the_reload_cancels_and_one_before_does_not(self):
        log = exclusive_l3.StorageWriteLog()
        log.on_issue(1, ["a", "b"])
        log.on_ack(1, oldest_parked=None)
        parked = log.seq
        self.assertFalse(log.written_since(["a", "b"], parked))
        log.on_issue(2, ["b", "c"])
        self.assertTrue(log.written_since(["a", "b"], parked))
        self.assertFalse(log.written_since(["a"], parked))

    def test_a_write_in_flight_at_the_reload_cancels_while_and_after_it_lands(self):
        """Issued before the reload: in flight at the due time, or landed after
        the reload, the removal would delete it."""
        log = exclusive_l3.StorageWriteLog()
        log.on_issue(1, ["a"])
        parked = log.seq
        self.assertTrue(log.written_since(["a"], parked))
        log.on_ack(1, oldest_parked=parked)
        self.assertTrue(log.written_since(["a"], parked))

    def test_keys_no_parked_move_can_be_cancelled_by_are_forgotten(self):
        log = exclusive_l3.StorageWriteLog()
        log.on_issue(1, ["a"])
        log.on_issue(2, ["b"])
        parked = log.seq
        log.on_ack(1, oldest_parked=parked)
        log.on_ack(2, oldest_parked=parked)
        # Both landed after the parked move: kept while it is parked.
        self.assertEqual(len(log), 2)
        log.forget(None)
        self.assertEqual(len(log), 0)
        # A key still in flight survives a forget, and goes at its ack.
        log.on_issue(3, ["c"])
        log.forget(None)
        self.assertEqual(len(log), 1)
        log.on_ack(3, oldest_parked=None)
        self.assertEqual(len(log), 0)

    def test_a_reset_forgets_the_keys_and_ignores_older_acks(self):
        log = exclusive_l3.StorageWriteLog()
        log.on_issue(1, ["a"])
        seq = log.seq
        log.reset()
        self.assertEqual(len(log), 0)
        log.on_ack(1, oldest_parked=None)
        self.assertEqual(len(log), 0)
        self.assertEqual(log.seq, seq)
        self.assertFalse(log.written_since(["a"], seq))

if __name__ == "__main__":
    unittest.main()
