"""Which settled HiCache storage backups are announced on the storage tier."""

import threading
import unittest
from queue import Queue
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.disaggregation.kv_events import (
    EventPublisherFactory,
    StorageMedium,
    publishes_storage_backup_events,
)
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheFile,
    HiCacheStorage,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.storage_events import StorageEventReducer
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_PAGE_SIZE = 2
_PAGE_KEYS = ["p0", "p1"]
_TOKENS = _PAGE_SIZE * len(_PAGE_KEYS)
_NODE, _LOCK = "node", "lock-params"
_ANNOUNCED = [
    mock.call.tree_core.record_storage_backup_event(
        _NODE, backed_tokens=_TOKENS, medium=StorageMedium.EXTERNAL
    ),
    mock.call.dec_host_lock_ref(_NODE, _LOCK),
]
_NOT_ANNOUNCED = [mock.call.dec_host_lock_ref(_NODE, _LOCK)]


class _Backend:
    """A storage backend stand-in: KV pages always write, the sidecar pools in
    ``failing_pools`` never do."""

    requires_rank_local_backup = False

    def __init__(
        self, failing_pools=(), publishes_kv_events=False, kv_event_medium="EXTERNAL"
    ):
        self.failing_pools = set(failing_pools)
        self.publishes_kv_events = publishes_kv_events
        self.kv_event_medium = kv_event_medium

    def batch_set_v2(self, transfers, extra_info=None):
        return {
            transfer.name: [transfer.name not in self.failing_pools]
            * len(transfer.keys)
            for transfer in transfers
        }


class _Controller(HybridCacheController):
    """A bare HybridCacheController: the backup writer and its queues, without
    host pools or storage threads."""

    def __init__(self, backend):
        self.storage_backend = backend
        self.storage_config = SimpleNamespace(is_storage_writer=True)
        self.storage_stop_event = threading.Event()
        self.page_size = _PAGE_SIZE
        self.page_set_func = lambda keys, host_indices, extra_info: True
        for name in (
            "backup_queue",
            "prefetch_hit_queue",
            "ack_prefetch_queue",
            "ack_backup_queue",
            "host_mem_release_queue",
        ):
            setattr(self, name, Queue())
        self.extra_host_mem_release_queues = {}


class _Cache(UnifiedRadixCache):
    """A bare cache-mode UnifiedRadixCache on one rank, its tree core and host
    lock release recorded in ``calls``."""

    def __init__(
        self, controller, calls, pp_size, storage_event_reducer, storage_backup_events
    ):
        self.cache_controller = controller
        self.storage_backup_events = storage_backup_events
        self.host_memory_mode = "cache"
        self.buffer_pipeline = None
        self.pp_size = pp_size
        self._storage_event_reducer = storage_event_reducer
        self.ongoing_backup = {}
        self._backup_requested_tokens = {}
        self.tree_core = calls.tree_core
        self.dec_host_lock_ref = calls.dec_host_lock_ref
        self._all_reduce = mock.MagicMock()


def _cache(
    backend=None, *, pp_size=1, launch_time_publisher=False, storage_backup_events=True
):
    """A bare cache-mode UnifiedRadixCache on one rank, opted in to storage
    backup events unless told otherwise. ``calls`` records the announcement
    and the host lock release in order."""
    calls = mock.MagicMock()
    calls.tree_core.page_size = _PAGE_SIZE
    cache = _Cache(
        _Controller(backend or _Backend()),
        calls,
        pp_size,
        # init_hicache builds the reducer only for a launch-time publisher.
        StorageEventReducer(1) if launch_time_publisher else None,
        storage_backup_events,
    )
    return cache, calls


def _track(cache, operation_id, requested_tokens=_TOKENS):
    cache.ongoing_backup[operation_id] = (_NODE, _LOCK)
    if requested_tokens is not None:
        cache._backup_requested_tokens[operation_id] = requested_tokens


def _write_through(cache, sidecars=(PoolName.MAMBA,)):
    """Submit one tracked write of _NODE with its sidecar pools and run the
    controller's backup writer through to the ack, as its backup thread does."""
    controller = cache.cache_controller
    operation_id = controller.write_storage(
        torch.arange(_TOKENS),
        list(range(_TOKENS)),
        list(_PAGE_KEYS),
        None,
        extra_pools=[
            PoolTransfer(
                name=pool,
                host_indices=torch.arange(1),
                keys=_PAGE_KEYS[-1:],
                hit_policy=PoolHitPolicy.TRAILING_PAGES,
            )
            for pool in sidecars
        ]
        or None,
    )
    _track(cache, operation_id)
    operation = controller.backup_queue.get_nowait()
    controller._page_backup_with_stable_layout(operation)
    controller.ack_backup_queue.put(operation)
    return operation


def _agreed_drain(cache):
    """The synchronized drain of the acked backups, at their agreed count."""
    cache._drain_storage_control_queues_impl(
        n_storage_hit=0,
        n_ack_prefetch=0,
        n_backup=cache.cache_controller.ack_backup_queue.qsize(),
        n_release=0,
        extra_release_counts={},
        log_metrics=False,
    )


def _peer_sidecar_failed(votes, _op):
    """The MIN with a peer that wrote its KV pages but not its sidecar pool."""
    votes[1:] = 0


class TestStorageBackupAnnouncement(unittest.TestCase):
    def test_whole_write_is_announced_while_the_node_is_still_locked(self):
        for sidecars in ((), (PoolName.MAMBA,)):
            with self.subTest(sidecars=sidecars):
                cache, calls = _cache()
                operation = _write_through(cache, sidecars)
                self.assertEqual(operation.completed_tokens, _TOKENS)
                _agreed_drain(cache)
                self.assertEqual(calls.mock_calls, _ANNOUNCED)
                self.assertEqual(cache.ongoing_backup, {})

    def test_short_or_untracked_write_is_not_announced(self):
        """Storage may hold only a prefix of a short write, so an indexer must not
        list the node there; an untracked write carries no span to announce."""
        for requested, completed in ((4, 2), (4, 0), (None, 4)):
            with self.subTest(requested_tokens=requested, completed_tokens=completed):
                cache, calls = _cache()
                _track(cache, 7, requested)
                # As a native controller acks: the id and the written tokens.
                cache.cache_controller.ack_backup_queue.put(
                    SimpleNamespace(id=7, completed_tokens=completed)
                )
                _agreed_drain(cache)
                self.assertEqual(calls.mock_calls, _NOT_ANNOUNCED)

    def test_detach_time_local_drain_is_not_announced(self):
        """The detach drain settles from this rank's count alone, with no
        collective, so nothing vouches for the other ranks' writes."""
        cache, calls = _cache()
        operation = _write_through(cache)
        self.assertEqual(operation.completed_tokens, _TOKENS)
        cache.drain_storage_control_queues_local()
        self.assertEqual(calls.mock_calls, _NOT_ANNOUNCED)
        cache._all_reduce.assert_not_called()
        self.assertEqual(cache.ongoing_backup, {})

    def test_failed_sidecar_write_is_not_announced(self):
        """The KV ack is whole, but the node cannot be restored without the
        sidecar pool that failed to write."""
        cache, calls = _cache(_Backend(failing_pools={PoolName.MAMBA}))
        operation = _write_through(cache)
        self.assertEqual(operation.completed_tokens, _TOKENS)
        self.assertEqual(
            operation.pool_storage_result.extra_pool_hit_pages, {PoolName.MAMBA: 0}
        )
        _agreed_drain(cache)
        self.assertEqual(calls.mock_calls, _NOT_ANNOUNCED)
        self.assertEqual(cache.ongoing_backup, {})

    def test_peer_sidecar_failure_is_not_announced(self):
        cache, calls = _cache()
        cache._all_reduce.side_effect = _peer_sidecar_failed
        _write_through(cache)
        _agreed_drain(cache)
        self.assertEqual(calls.mock_calls, _NOT_ANNOUNCED)

    def test_sidecar_verdict_rides_the_drain_reduction(self):
        cache, _ = _cache()
        _write_through(cache)
        _agreed_drain(cache)
        cache._all_reduce.assert_called_once()
        self.assertEqual(cache._all_reduce.call_args.args[0].tolist(), [_TOKENS, 1])

    def test_repeated_pool_name_is_not_announced(self):
        """Backend results are keyed by pool name, so one result cannot vouch
        for two transfers of the same pool."""
        cache, calls = _cache()
        _write_through(cache, sidecars=(PoolName.MAMBA, PoolName.MAMBA))
        _agreed_drain(cache)
        self.assertEqual(calls.mock_calls, _NOT_ANNOUNCED)

    def test_pp_size_above_one_is_not_announced(self):
        """The drain propagates PP0's TP verdict to the later stages, which is
        not a stage-wide verdict; the reduction stays the written counts."""
        cache, calls = _cache(pp_size=2)
        _write_through(cache)
        _agreed_drain(cache)
        self.assertEqual(calls.mock_calls, _NOT_ANNOUNCED)
        self.assertEqual(cache._all_reduce.call_args.args[0].tolist(), [_TOKENS])

    def test_backend_publishing_its_own_events_is_not_announced(self):
        """One event source per page: a backend that publishes its own
        residency announces its pages itself."""
        cache, calls = _cache(
            _Backend(publishes_kv_events=True), launch_time_publisher=True
        )
        _write_through(cache)
        _agreed_drain(cache)
        self.assertEqual(calls.mock_calls, _NOT_ANNOUNCED)
        self.assertEqual(cache._all_reduce.call_args.args[0].tolist(), [_TOKENS])

    def test_nothing_is_announced_without_the_opt_in(self):
        """No BlockRemoved follows these events yet, so they wait for
        KVEventsConfig.storage_backup_events; the reduction carries no votes."""
        cache, calls = _cache(storage_backup_events=False)
        _write_through(cache)
        _agreed_drain(cache)
        self.assertEqual(calls.mock_calls, _NOT_ANNOUNCED)
        self.assertEqual(cache._all_reduce.call_args.args[0].tolist(), [_TOKENS])

    def test_backup_is_announced_on_the_backend_tier(self):
        """The file backends keep their pages on this node, so their backups
        are DISK; other backends keep the shared default, EXTERNAL."""
        self.assertEqual(HiCacheFile.kv_event_medium, StorageMedium.DISK)
        self.assertEqual(HiCacheStorage.kv_event_medium, StorageMedium.EXTERNAL)
        cache, calls = _cache(_Backend(kv_event_medium=HiCacheFile.kv_event_medium))
        _write_through(cache)
        _agreed_drain(cache)
        self.assertEqual(
            calls.mock_calls[0],
            mock.call.tree_core.record_storage_backup_event(
                _NODE, backed_tokens=_TOKENS, medium=StorageMedium.DISK
            ),
        )


class TestStorageBackupEventsConfig(unittest.TestCase):
    def test_opt_in_is_read_from_the_kv_events_config(self):
        self.assertFalse(publishes_storage_backup_events(None))
        self.assertFalse(publishes_storage_backup_events('{"publisher": "zmq"}'))
        self.assertTrue(
            publishes_storage_backup_events(
                '{"publisher": "zmq", "storage_backup_events": true}'
            )
        )

    def test_publisher_is_not_passed_the_opt_in(self):
        received = {}
        with mock.patch.dict(
            EventPublisherFactory._registry,
            {"probe": lambda **kwargs: received.update(kwargs)},
        ):
            EventPublisherFactory.create(
                '{"publisher": "probe", "storage_backup_events": true}'
            )
        self.assertIn("topic", received)
        self.assertNotIn("storage_backup_events", received)


if __name__ == "__main__":
    unittest.main()
