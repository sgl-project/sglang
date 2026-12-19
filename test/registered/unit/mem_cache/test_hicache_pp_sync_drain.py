"""Unit tests for HiCache PP synchronization."""

import threading
import time
import unittest
from collections import deque
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.distributed

from sglang.srt.disaggregation.kv_events import (
    BlockRemoved,
    BlockStored,
    StorageMedium,
)
from sglang.srt.disaggregation.pp_consensus_store import PPConsensusStore
from sglang.srt.mem_cache.events import KVCacheEventRecorder
from sglang.srt.mem_cache.storage_events import StorageEventReducer, page_rows
from sglang.srt.mem_cache.unified_cache.storage_attachment import StorageAttachment
from sglang.srt.mem_cache.unified_radix_cache import (
    UnifiedRadixCache,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, fork_ranks

register_cpu_ci(est_time=32, suite="base-a-test-cpu")

_ATTN_TP, _ATTN_CP = 2, 2


def _page(block_hash, parent=None):
    return BlockStored(
        block_hashes=[block_hash],
        parent_block_hash=parent,
        token_ids=[block_hash, block_hash],
        block_size=2,
        lora_id=None,
        medium=StorageMedium.CPU,
        ownership="kvcr",
    )


class _FakeWork:
    def __init__(self):
        self.waited = False

    def wait(self):
        self.waited = True


class _Holder:
    pass  # carries only the attributes the PP-sync window touches


def _holder(*, window: int) -> _Holder:
    holder = _Holder()
    holder.pp_sync_window = window
    holder.work_rounds = deque([[]])
    return holder


class _PublishingBackend:
    """A storage backend stand-in that reports its own residency."""

    def __init__(self, *, publishes=True, pending=0, shard=0, shard_count=1):
        self.publishes_kv_events = publishes
        self.kv_event_shard = shard
        self.kv_event_shard_count = shard_count
        self.pending = pending
        self.take_kv_events = MagicMock(return_value=[])

    def pending_kv_events(self):
        return self.pending


def _a_peer_is_due(counts, _op):
    counts[6] = 0  # the MIN over ranks of the event column


class TestStorageKvEventSync(CustomTestCase):
    """The residency column exists only for a backend that publishes KV events."""

    def _make_cache(self, backend, *, launched=True):
        cache = object.__new__(UnifiedRadixCache)
        # init_hicache builds the reducer only for a launch-time publisher.
        cache._storage_event_reducer = (
            StorageEventReducer(backend.kv_event_shard_count)
            if launched and getattr(backend, "publishes_kv_events", False)
            else None
        )
        cache.tree_core = SimpleNamespace(
            enable_storage=True,
            write_back_duplicate_reclaim_digest=7,
            kv_events=SimpleNamespace(enabled=False),
        )
        cache.pp_rank = 0
        cache.pp_size = 1
        cache.host_memory_mode = "cache"
        cache.prefetch_stop_policy = "best_effort"
        cache.ongoing_prefetch = {}
        cache._shm_count_exchange = MagicMock(return_value=None)
        cache._all_reduce = MagicMock()
        cache._drain_storage_kv_events = MagicMock()
        cache.queued_backups = {}
        cache.cache_controller = SimpleNamespace(
            ack_write_queue=[],
            ack_load_queue=[],
            finish_load_submissions=lambda: None,
            prefetch_hit_queue=Queue(),
            ack_prefetch_queue=Queue(),
            ack_backup_queue=Queue(),
            host_mem_release_queue=Queue(),
            extra_host_mem_release_queues={},
            storage_backend=backend,
        )
        return cache

    def test_only_a_launch_time_publisher_adds_the_event_column(self):
        # A publisher left attached at runtime (a failed rollback of a rejected
        # attach) has no launch-time reducer and must not widen the row. With
        # the column, a due peer (MIN 0) drains every rank.
        for backend, launched, peer_due, column in (
            (None, True, False, []),
            (_PublishingBackend(publishes=False, pending=3), True, False, []),
            (_PublishingBackend(pending=3), False, False, []),
            (_PublishingBackend(), True, False, [1]),
            (_PublishingBackend(), True, True, [0]),
        ):
            with self.subTest(backend=backend, launched=launched, peer_due=peer_due):
                cache = self._make_cache(backend, launched=launched)
                if peer_due:
                    cache._all_reduce.side_effect = _a_peer_is_due
                self.assertEqual(
                    cache._sync_hicache_ready_counts(), (0, 0, (0, 0, 0, 0), ())
                )
                self.assertEqual(
                    cache._all_reduce.call_args.args[0].tolist(),
                    [0, 0, 0, 0, 0, 0, *column, 7, -7],
                )
                self.assertEqual(cache._drain_storage_kv_events.called, column == [0])

    def _sync_event_column(self, cache):
        self.assertEqual(cache._sync_hicache_ready_counts(), (0, 0, (0, 0, 0, 0), ()))
        return cache._all_reduce.call_args.args[0].tolist()[6]

    def test_drain_waits_for_the_interval_since_the_last_drain(self):
        """A gathering drain runs at most once per interval unless a peer is due."""
        in_interval = time.monotonic() + 3600
        for drained_at, peer_due, drains in (
            (in_interval, False, False),
            (float("-inf"), False, True),
            (in_interval, True, True),
        ):
            with self.subTest(drained_at=drained_at, peer_due=peer_due):
                cache = self._make_cache(_PublishingBackend(pending=2, shard_count=2))
                cache.attn_cp_group, cache.attn_tp_group = None, object()
                cache.tp_world_size = 2
                if drained_at != float("-inf"):
                    cache._storage_events_drained_at = drained_at
                if peer_due:
                    cache._all_reduce.side_effect = _a_peer_is_due
                with patch.object(
                    torch.distributed, "get_world_size", return_value=2
                ) as world_size:
                    column = self._sync_event_column(cache)
                    self._sync_event_column(cache)
                self.assertEqual(column, 0 if drains else 1)
                self.assertEqual(cache._drain_storage_kv_events.called, drains)
                # The gather groups are resolved once, not per step.
                world_size.assert_called_once()

    def test_drain_without_a_gather_publishes_every_step(self):
        # TP1, or one shard holding every page at TP2, gathers nothing, so the
        # interval would only delay its events.
        for world_size, shard_count in ((1, 1), (2, 1)):
            with self.subTest(world_size=world_size):
                cache = self._make_cache(
                    _PublishingBackend(pending=2, shard_count=shard_count)
                )
                cache.attn_cp_group, cache.attn_tp_group = None, object()
                cache.tp_world_size = world_size
                cache._storage_events_drained_at = time.monotonic() + 3600
                with patch.object(
                    torch.distributed, "get_world_size", return_value=world_size
                ):
                    self.assertEqual(self._sync_event_column(cache), 0)
                cache._drain_storage_kv_events.assert_called_once()

    def _gathering_cache(self, backend, recorder, *, tp_size=2):
        cache = object.__new__(UnifiedRadixCache)
        cache.cache_controller = SimpleNamespace(storage_backend=backend)
        cache.tree_core = SimpleNamespace(kv_events=recorder)
        cache.attn_cp_group, cache.attn_tp_group = None, "tp"
        cache.tp_world_size = tp_size
        cache._storage_event_reducer = StorageEventReducer(backend.kv_event_shard_count)
        return cache, {"tp": tp_size}

    def _drain(self, cache, sizes, *, rank, roots, peers):
        """Run one drain as `rank`; peers[group] are the other members' batches."""
        sent = []

        def gather(batch, out, dst, group):
            sent.append((group, dst, batch))
            self.assertEqual(out is not None, rank == dst)
            if out is not None:
                self.assertEqual(len(out), sizes[group])
                out[:] = [batch, *peers[group]]

        with (
            patch.object(
                torch.distributed,
                "get_world_size",
                side_effect=lambda group: sizes[group],
            ),
            patch.object(
                torch.distributed,
                "get_global_rank",
                side_effect=lambda group, index: roots[group],
            ),
            patch.object(torch.distributed, "get_rank", return_value=rank),
            patch.object(torch.distributed, "gather_object", side_effect=gather),
            patch.object(torch.distributed, "all_gather_object") as all_gather,
        ):
            UnifiedRadixCache._drain_storage_kv_events(cache)
        all_gather.assert_not_called()
        return sent

    def test_only_an_in_range_follower_sends_rows(self):
        # The publisher reduces its own shard from its events, and a replica
        # (out-of-range shard) is not joined; a row from either would be wasted
        # digests or fail the reducer's shard check.
        rows = page_rows([_page(5)])
        for shard, publishes, batch in (
            (1, False, {1: rows}),
            (2, False, {}),
            (0, True, {}),
        ):
            with self.subTest(shard=shard, publishes=publishes):
                backend = _PublishingBackend(shard=shard, shard_count=2)
                backend.take_kv_events.return_value = [_page(5)]
                recorder = KVCacheEventRecorder(enabled=publishes, page_size=2)
                cache, sizes = self._gathering_cache(backend, recorder, tp_size=3)
                peers = {"tp": [{1: rows}, {}]}
                sent = self._drain(
                    cache, sizes, rank=shard, roots={"tp": 0}, peers=peers
                )
                self.assertEqual(sent, [("tp", 0, batch)])
                self.assertEqual(recorder.take(), [_page(5)] if publishes else [])

    def test_one_shard_drains_without_a_collective(self):
        for shard, enabled in ((0, True), (1, False)):
            with self.subTest(shard=shard):
                backend = _PublishingBackend(shard=shard, shard_count=1)
                backend.take_kv_events.return_value = []
                recorder = MagicMock(enabled=enabled)
                cache, sizes = self._gathering_cache(backend, recorder)
                self.assertEqual(
                    self._drain(cache, sizes, rank=shard, roots={}, peers={}), []
                )
                backend.take_kv_events.assert_called_once()


def _drain_tp2_cp2(rank: int, init_file: str) -> None:
    world = _ATTN_TP * _ATTN_CP
    torch.distributed.init_process_group(
        backend="gloo",
        init_method=Path(init_file).as_uri(),
        rank=rank,
        world_size=world,
    )
    try:
        # parallel_state's layout: attention TP ranks are contiguous, CP strides by TP.
        cp_groups = [
            torch.distributed.new_group(list(range(tp, world, _ATTN_TP)))
            for tp in range(_ATTN_TP)
        ]
        tp_groups = [
            torch.distributed.new_group(list(range(cp * _ATTN_TP, (cp + 1) * _ATTN_TP)))
            for cp in range(_ATTN_CP)
        ]
        cp_rank, tp_rank = divmod(rank, _ATTN_TP)
        backend = SimpleNamespace(kv_event_shard=rank, kv_event_shard_count=world)
        cache = object.__new__(UnifiedRadixCache)
        cache.cache_controller = SimpleNamespace(storage_backend=backend)
        # Only the publisher (attention TP and CP rank 0) records KV events.
        recorder = KVCacheEventRecorder(enabled=rank == 0, page_size=2)
        cache.tree_core = SimpleNamespace(kv_events=recorder)
        cache.attn_cp_group, cache.attn_tp_group = (
            cp_groups[tp_rank],
            tp_groups[cp_rank],
        )
        cache.tp_group, cache.tp_world_size = torch.distributed.group.WORLD, world
        cache._storage_event_reducer = StorageEventReducer(world)
        # Drain 1: every shard stores page 1, only shards 0-2 store page 2.
        # Drain 2: shard 3 drops page 1, so it is removed; page 2 stays unpublished.
        removed = BlockRemoved(
            block_hashes=[1], medium=StorageMedium.CPU, ownership="kvcr"
        )
        rounds = (
            [_page(1)] + ([_page(2, 1)] if rank < 3 else []),
            [removed] if rank == 3 else [],
        )
        published = []
        started = time.monotonic()
        for events in rounds:
            backend.take_kv_events = lambda events=events: list(events)
            UnifiedRadixCache._drain_storage_kv_events(cache)
            published.append(recorder.take())
        expected = [[_page(1)], [removed]] if rank == 0 else [[], []]
        assert published == expected, (rank, published)
        # Every rank, follower or not, restarts its drain interval.
        assert cache._storage_events_drained_at >= started
        # Followers returned after sending: one more collective still pairs up.
        torch.distributed.barrier()
    finally:
        torch.distributed.destroy_process_group()


class TestRealDrain(CustomTestCase):
    """The drain's gathers on a real gloo TP2 x CP2 layout, not a mock."""

    def test_tp2_cp2_drain_publishes_joined_pages_on_the_root_only(self):
        with TemporaryDirectory() as directory:
            fork_ranks(
                _drain_tp2_cp2,
                args=(str(Path(directory) / "gloo-init"),),
                nprocs=_ATTN_TP * _ATTN_CP,
            )


def _round(holder: _Holder, *, sends: int) -> list[_FakeWork]:
    # one scheduler round: bound the outstanding sends, then issue this round's
    UnifiedRadixCache._bound_async_work(holder)
    works = [_FakeWork() for _ in range(sends)]
    holder.work_rounds[-1].extend(works)
    return works


class TestPPSyncWindow(CustomTestCase):
    """Sends inside the window are never waited on, so a rank is not tied to the next
    rank's progress; sends older than the window are, so the list stays bounded."""

    def test_rounds_within_window_are_not_waited(self):
        holder = _holder(window=3)
        rounds = [_round(holder, sends=2) for _ in range(3)]
        self.assertFalse(any(w.waited for works in rounds for w in works))

        _round(holder, sends=1)
        self.assertTrue(all(w.waited for w in rounds[0]))
        self.assertFalse(any(w.waited for works in rounds[1:] for w in works))
        self.assertEqual(len(holder.work_rounds), 3)

    def test_window_one_is_the_single_round_drain(self):
        holder = _holder(window=1)
        first = _round(holder, sends=2)
        self.assertFalse(any(w.waited for w in first))

        _round(holder, sends=1)
        self.assertTrue(all(w.waited for w in first))
        self.assertEqual(len(holder.work_rounds), 1)


class _StoreGroup:
    """broadcast_object stand-in: PP0's store publishes its address, PP1 reads it."""

    def __init__(self):
        self._obj = None

    def broadcast_object(self, obj, src=0):
        if obj is not None:
            self._obj = obj
        return self._obj


class TestUnifiedPPSyncBatching(CustomTestCase):
    def _make_cache(self, pp_rank, write_ready, load_ready):
        cache = object.__new__(UnifiedRadixCache)
        cache.tree_core = SimpleNamespace(
            enable_storage=False,
            write_back_duplicate_reclaim_digest=0,
        )
        cache.pp_rank = pp_rank
        cache.pp_size = 2
        cache.pp_sync_window = 1
        cache.work_rounds = deque([[]])
        cache.host_memory_mode = "cache"
        # The per-tick deadline vote runs under storage; no live prefetch
        # means it issues no collective, which the asserts below pin.
        cache.prefetch_stop_policy = "timeout"
        cache.ongoing_prefetch = {}
        cache.enable_storage_metrics = False
        cache.storage_metrics_collector = None
        cache.buffer_pipeline = None
        cache.linker = None
        cache.queued_backups = {}
        cache._all_reduce = MagicMock()
        cache.writing_check = MagicMock()
        cache.loading_check = MagicMock()
        cache.cache_controller = SimpleNamespace(
            start_writing=MagicMock(),
            # The tick's rank-local dead-worker check; no workers started here.
            dead_storage_workers=lambda: [],
            ack_write_queue=[
                SimpleNamespace(
                    finish_event=SimpleNamespace(query=MagicMock(return_value=ready))
                )
                for ready in write_ready
            ],
            ack_load_queue=[
                SimpleNamespace(
                    finish_event=SimpleNamespace(query=MagicMock(return_value=ready))
                )
                for ready in load_ready
            ],
            finish_load_submissions=lambda: None,
        )
        return cache

    def _storage_stage(self, pp_rank, group, backups):
        cache = self._make_cache(pp_rank, [], [])
        cache.tree_core.enable_storage = True
        cache.tree_core.page_size = 1
        cache._backup_requested_tokens = {}
        cache._storage_prefetch_hit_remaining_by_reqid = {}
        cache.ongoing_backup = {}
        cache.prefetch_loaded_tokens_by_reqid = {}
        cache.prefetch_loaded_storage_start_by_reqid = {}
        cache.storage_prefetch_retries = {}
        cache._storage_prefetch_wait = {}
        cache._all_reduce_storage_drain = MagicMock()
        cc = cache.cache_controller
        for name in (
            "prefetch_hit_queue",
            "ack_prefetch_queue",
            "ack_backup_queue",
            "host_mem_release_queue",
        ):
            setattr(cc, name, Queue())
        cc.extra_host_mem_release_queues = {}
        cc.backup_skip = False
        for _ in range(backups):
            self._ack_backup(cache)
        cache._pp_store_expected = True
        if group is not None:
            cache._pp_ready_store = PPConsensusStore(2, pp_rank, group)
            self.addCleanup(cache._pp_ready_store.close)
        return cache

    def _ack_backup(self, cache):
        cc = cache.cache_controller
        cc.ack_backup_queue.put(
            SimpleNamespace(id=cc.ack_backup_queue.qsize(), completed_tokens=0)
        )

    def _leader_round(self, leader):
        leader.check_hicache_events()
        counts = leader._all_reduce.call_args.args[0].clone()
        return counts, counts.tolist()[4]  # [write, load, hit, prefetch, backup, ...]

    def _follower_round(self, follower, leader, counts):
        follower._all_reduce.side_effect = lambda data, _: data.copy_(counts)
        done = threading.Event()

        def run():
            follower.check_hicache_events()
            done.set()

        threading.Thread(target=run, daemon=True).start()
        self.assertTrue(
            done.wait(timeout=5), "PP1 blocked draining acks it has not received"
        )
        if follower._pp_ready_store is None:
            return
        # Let PP1's latest totals (one per storage queue) reach PP0.
        keys = [follower._storage_ready_key(index) for index in range(4)]
        self._wait_until(
            lambda: all(
                leader._pp_ready_store.collect(key)[1]
                == follower._pp_ready_store.get(key)
                for key in keys
            )
        )

    def _wait_until(self, condition):
        deadline = time.monotonic() + 5
        while not condition():
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.01)

    def test_cache_mode_pp_drains_only_what_every_stage_received(self):
        """In cache mode PP1 drains the storage-ack count PP0 relays, blocking
        until it has that many. PP0 must relay only what every stage has
        received, even when a stage's last report predates its last drain."""
        group = _StoreGroup()
        leader = self._storage_stage(0, group, backups=2)
        follower = self._storage_stage(1, group, backups=1)
        relayed = []
        for ack_after_round in (False, False, True, False, False):
            counts, n_backup = self._leader_round(leader)
            relayed.append(n_backup)
            self._follower_round(follower, leader, counts)
            if ack_after_round:
                self._ack_backup(follower)

        # Round 3: PP1 last reported 1 ack and has drained it, so PP0 relays 0;
        # its second ack is reported in round 4 and drained in round 5.
        self.assertEqual(relayed, [0, 1, 0, 0, 1])
        for cache in (leader, follower):
            self.assertEqual(cache.cache_controller.ack_backup_queue.qsize(), 0)

    def test_detach_drain_starts_a_new_epoch(self):
        """The detach drain consumes each stage's queues rank-locally, so the
        totals PP1 reported before it are no longer a lower bound. PP0, running
        ahead, must ignore them, relay 0 until PP1 reports again, then resume."""
        group = _StoreGroup()
        leader = self._storage_stage(0, group, backups=1)
        follower = self._storage_stage(1, group, backups=2)
        for _ in range(2):
            counts, _ = self._leader_round(leader)
            self._follower_round(follower, leader, counts)
        old_key = follower._storage_ready_key(2)
        self.assertEqual(leader._pp_ready_store.collect(old_key)[1], 2)

        # PP0 drains and decides its next round before PP1 reaches its drain,
        # while PP1's pre-detach total of 2 is still in PP0's view.
        leader.drain_storage_control_queues_local()
        self._ack_backup(leader)
        counts, n_backup = self._leader_round(leader)
        relayed = [n_backup]
        follower.drain_storage_control_queues_local()
        self._follower_round(follower, leader, counts)
        self._wait_until(lambda: leader._pp_ready_store.collect(old_key)[1] is None)
        self.assertEqual(follower._storage_epoch, leader._storage_epoch)

        self._ack_backup(follower)
        for _ in range(2):
            counts, n_backup = self._leader_round(leader)
            relayed.append(n_backup)
            self._follower_round(follower, leader, counts)
        # PP1's new ack is reported in round 2 and drained in round 3.
        self.assertEqual(relayed, [0, 0, 1])
        for cache in (leader, follower):
            self.assertEqual(cache.cache_controller.ack_backup_queue.qsize(), 0)

    def test_store_opens_in_the_tick_and_outlives_detach(self):
        """The store opens in the first tick with storage on, with PP0's address
        relayed down the PP-sync channel (no collective, which would wait for a
        stage that has not seen the attach). A detach keeps it and starts a new
        epoch; after the next attach draining resumes without a second relay."""
        leader = self._storage_stage(0, None, backups=1)
        follower = self._storage_stage(1, None, backups=1)
        for cache in (leader, follower):  # cleanups run last-in first, PP1 first
            self.addCleanup(
                lambda c=cache: c._pp_ready_store and c._pp_ready_store.close()
            )
        relayed = []
        leader._pp_sync = MagicMock(
            side_effect=lambda data: relayed.append(data.clone())
        )
        follower._pp_sync = MagicMock(
            side_effect=lambda data: data.copy_(relayed.pop(0))
        )
        for cache in (leader, follower):
            cache.tree_core.enable_storage = False
            cache.check_hicache_events()
            self.assertIsNone(cache._pp_ready_store)
            cache.tree_core.enable_storage = True

        def rounds(n):
            out = []
            for _ in range(n):
                counts, n_backup = self._leader_round(leader)
                out.append(n_backup)
                self._follower_round(follower, leader, counts)
            return out

        self.assertEqual(rounds(2), [0, 1])
        self.assertEqual(relayed, [])  # PP1 consumed PP0's one address
        stores = [leader._pp_ready_store, follower._pp_ready_store]
        old_key = follower._storage_ready_key(2)
        for cache in (leader, follower):
            cache.cache_controller.detach_storage_backend = MagicMock()
            self.assertTrue(StorageAttachment(cache).detach()[0])
            cache.tree_core.enable_storage = True  # what the next attach turns on
            self._ack_backup(cache)
        self._wait_until(lambda: leader._pp_ready_store.collect(old_key)[1] is None)

        # The new epoch hears PP1 from its first round, so round 2 drains.
        self.assertEqual(rounds(3), [0, 1, 0])
        self.assertEqual([leader._pp_ready_store, follower._pp_ready_store], stores)
        self.assertEqual(leader._pp_sync.call_count, 1)
        self.assertEqual(follower._storage_epoch, leader._storage_epoch)
        for cache in (leader, follower):
            self.assertEqual(cache.cache_controller.ack_backup_queue.qsize(), 0)

    def test_store_open_failure_retries_next_tick(self):
        """If PP0 cannot open its store, PP1 hears "no store" on the same channel,
        so the PP-sync stream stays aligned; nothing is drained, PP0 warns once,
        escalates once to an error, and a later tick opens the store and drains."""
        leader = self._storage_stage(0, None, backups=1)
        follower = self._storage_stage(1, None, backups=1)
        for cache in (leader, follower):  # cleanups run last-in first, PP1 first
            self.addCleanup(
                lambda c=cache: c._pp_ready_store and c._pp_ready_store.close()
            )
        relayed = []
        leader._pp_sync = MagicMock(
            side_effect=lambda data: relayed.append(data.clone())
        )
        follower._pp_sync = MagicMock(
            side_effect=lambda data: data.copy_(relayed.pop(0))
        )
        failures_left = [2]

        def flaky_store(pp_size, pp_rank, group):
            if pp_rank == 0 and failures_left[0]:
                failures_left[0] -= 1
                raise OSError("no routable address")
            return PPConsensusStore(pp_size, pp_rank, group)

        module = "sglang.srt.mem_cache.unified_radix_cache"
        relayed_counts = []
        with (
            patch(f"{module}.PPConsensusStore", flaky_store),
            patch(f"{module}._PP_STORE_OPEN_ERROR_TICKS", 2),
            self.assertLogs(module, level="WARNING") as logs,
        ):
            for _ in range(4):
                counts, n_backup = self._leader_round(leader)
                relayed_counts.append(n_backup)
                self._follower_round(follower, leader, counts)
                self.assertEqual(relayed, [])  # PP1 heard every address message

        # Ticks 1-2 fail (no store anywhere); tick 3 opens both, tick 4 drains.
        self.assertEqual(relayed_counts, [0, 0, 0, 1])
        self.assertEqual([r.levelname for r in logs.records], ["WARNING", "ERROR"])
        for cache in (leader, follower):
            self.assertIsNotNone(cache._pp_ready_store)
            self.assertEqual(cache.cache_controller.ack_backup_queue.qsize(), 0)

    def test_pp0_warns_once_when_a_stage_never_reports(self):
        """A stage whose epoch is out of step never reports; PP0 relays 0 and
        must say so once instead of stalling silently."""
        leader = self._storage_stage(0, _StoreGroup(), backups=1)
        with (
            patch(
                "sglang.srt.mem_cache.unified_radix_cache._STORAGE_UNREPORTED_WARN_ROUNDS",
                2,
            ),
            self.assertLogs(
                "sglang.srt.mem_cache.unified_radix_cache", level="WARNING"
            ) as logs,
        ):
            relayed = [self._leader_round(leader)[1] for _ in range(3)]
        self.assertEqual(relayed, [0, 0, 0])
        self.assertEqual(len(logs.records), 1)
        self.assertIn("PP ranks [1]", logs.output[0])


if __name__ == "__main__":
    unittest.main()
