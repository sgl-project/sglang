"""
Unit tests for UnifiedRadixCache fenced write-back ack draining on
release_host_resources() and _reset_full().

Regression test for #58450: release_host_resources() destroyed host pools
without waiting for _fenced_write_acks, causing in-flight D2H copies to
access freed/unregistered memory.

These tests do not require a GPU — they use mock finish events and mock
host pool groups to verify that wait_fenced_writes() is called before
destroy() and before _fenced_write_acks is cleared.
"""

import collections
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, call


class MockFinishEvent:
    """Mock CUDA finish event."""

    def __init__(self, queried=False):
        self._queried = queried
        self.synchronized = False

    def query(self):
        return self._queried

    def synchronize(self):
        self.synchronized = True


class MockHiCacheAck:
    """Mock HiCacheAck with a finish_event."""

    def __init__(self, event):
        self.finish_event = event


class MockHostPoolGroup:
    """Mock host pool group that records destroy calls."""

    def __init__(self):
        self.destroyed = False
        self.destroy_order = 0

    def destroy(self):
        self.destroyed = True


class TestReleaseHostResourcesDrainsFencedWrites(unittest.TestCase):
    """Verify release_host_resources() drains _fenced_write_acks before destroy()."""

    def _make_cache_with_fenced_acks(self, num_acks=2):
        """Create a minimal UnifiedRadixCache with fenced write acks."""
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        events = [MockFinishEvent(queried=False) for _ in range(num_acks)]
        acks = collections.deque(MockHiCacheAck(e) for e in events)

        cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
        cache.cache_controller = None
        cache.linker = None
        cache._pending_restore_backups = []
        cache._backup_copy_events = []
        cache._fenced_write_acks = acks
        cache.ongoing_write_through = {}
        cache.queued_backups = {}
        cache.metrics_collector = None
        cache._log_write_ack_metrics = MagicMock()

        host_pool_group = MockHostPoolGroup()
        cache.host_pool_group = host_pool_group

        # _finish_write_through_ack is used by wait_fenced_writes indirectly
        cache._finish_write_through_ack = lambda *a, **k: None

        return cache, events, host_pool_group

    def test_release_drains_fenced_acks_before_destroy(self):
        """release_host_resources() should synchronize all fenced write acks."""
        cache, events, host_pool_group = self._make_cache_with_fenced_acks(num_acks=3)

        cache.release_host_resources()

        # All events should be synchronized
        for i, e in enumerate(events):
            self.assertTrue(e.synchronized, "Event %d not synchronized before destroy()" % i)

        # Host pool should be destroyed
        self.assertTrue(host_pool_group.destroyed, "host_pool_group.destroy() not called")

    def test_release_destroys_after_fenced_drain(self):
        """host_pool_group.destroy() must happen AFTER wait_fenced_writes()."""
        cache, events, host_pool_group = self._make_cache_with_fenced_acks(num_acks=1)

        # Track order: events should be synchronized before destroy
        order_tracker = []
        original_destroy = host_pool_group.destroy

        def tracking_destroy():
            # Check that all events have been synchronized at this point
            for i, e in enumerate(events):
                if not e.synchronized:
                    order_tracker.append("destroy_before_sync_%d" % i)
            order_tracker.append("destroy")
            original_destroy()

        host_pool_group.destroy = tracking_destroy

        cache.release_host_resources()

        # destroy should be called and no "before_sync" issues should be recorded
        self.assertIn("destroy", order_tracker)
        self.assertEqual(
            len([x for x in order_tracker if x.startswith("destroy_before_sync")]),
            0,
            "destroy() called before fenced writes were synchronized: %s" % order_tracker,
        )

    def test_release_with_no_fenced_acks(self):
        """release_host_resources() should work fine when there are no fenced acks."""
        cache, events, host_pool_group = self._make_cache_with_fenced_acks(num_acks=0)

        cache.release_host_resources()

        self.assertTrue(host_pool_group.destroyed)

    def test_release_with_no_host_pool_group(self):
        """release_host_resources() should handle None host_pool_group."""
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
        cache.cache_controller = None
        cache.linker = None
        cache.host_pool_group = None

        # Should not raise
        cache.release_host_resources()


class TestResetFullDrainsFencedWrites(unittest.TestCase):
    """Verify _reset_full() drains _fenced_write_acks before clearing."""

    def _make_cache_for_reset(self, num_acks=2):
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        events = [MockFinishEvent(queried=False) for _ in range(num_acks)]
        acks = collections.deque(MockHiCacheAck(e) for e in events)

        cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
        cache._pending_restore_backups = []
        cache._backup_copy_events = []
        cache._fenced_write_acks = acks
        cache.ongoing_write_through = {}
        cache.queued_backups = {}
        cache.metrics_collector = None
        cache._log_write_ack_metrics = MagicMock()
        cache._finish_write_through_ack = lambda *a, **k: None

        # Mock tree_core and session_refs
        cache.tree_core = MagicMock()
        cache.session = MagicMock()
        cache.session.slots = MagicMock()
        cache.session.slots.clear = MagicMock()
        cache.session_refs = MagicMock()
        cache.linker = None

        return cache, events

    def test_reset_full_drains_fenced_acks(self):
        """_reset_full() should synchronize all fenced write acks before clearing."""
        cache, events = self._make_cache_for_reset(num_acks=3)

        # Mock the remaining reset operations
        cache.enable_storage = False
        cache.prefetch_loaded_tokens_by_reqid = {}
        cache.prefetch_loaded_storage_start_by_reqid = {}
        cache._storage_swa_gap_end_by_reqid = {}
        cache.ongoing_prefetch = {}
        cache._storage_prefetch_wait = {}
        cache._storage_prefetch_hit_remaining_by_reqid = {}
        cache.storage_prefetch_retries = MagicMock()
        cache.ongoing_backup = {}
        cache._backup_requested_tokens = {}
        cache._restart_storage_totals = MagicMock()

        cache._reset_full()

        # All events should be synchronized
        for i, e in enumerate(events):
            self.assertTrue(e.synchronized, "Event %d not synchronized in _reset_full()" % i)

        # _fenced_write_acks should be empty (cleared after draining)
        self.assertEqual(len(cache._fenced_write_acks), 0,
                         "_fenced_write_acks should be empty after _reset_full()")


class TestWaitFencedWritesBehavior(unittest.TestCase):
    """Verify wait_fenced_writes() correctly drains acks and logs metrics."""

    def test_wait_fenced_writes_synchronizes_all(self):
        """wait_fenced_writes() should synchronize all acks and log metrics."""
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        events = [MockFinishEvent(queried=False) for _ in range(3)]
        acks = collections.deque(MockHiCacheAck(e) for e in events)

        cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
        cache._fenced_write_acks = acks
        cache._log_write_ack_metrics = MagicMock()
        cache._finish_write_through_ack = lambda *a, **k: None

        cache.wait_fenced_writes()

        for i, e in enumerate(events):
            self.assertTrue(e.synchronized, "Event %d not synchronized" % i)

        # _fenced_write_acks should be drained
        self.assertEqual(len(cache._fenced_write_acks), 0)

    def test_wait_fenced_writes_empty(self):
        """wait_fenced_writes() on empty deque should be a no-op."""
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
        cache._fenced_write_acks = collections.deque()
        cache._log_write_ack_metrics = MagicMock()
        cache._finish_write_through_ack = lambda *a, **k: None

        cache.wait_fenced_writes()

        self.assertEqual(len(cache._fenced_write_acks), 0)
        cache._log_write_ack_metrics.assert_not_called()


if __name__ == "__main__":
    unittest.main()
