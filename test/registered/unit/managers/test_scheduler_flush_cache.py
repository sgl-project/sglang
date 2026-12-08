import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.managers.io_struct import FlushCacheReqInput
from sglang.srt.managers.scheduler_components.flush_wrapper import (
    SchedulerFlushWrapper,
)
from sglang.srt.managers.scheduler_components.weight_updater import (
    SchedulerWeightUpdaterManager,
)
from sglang.srt.mem_cache.hicache_storage import HiCacheFile
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")
register_cpu_ci(est_time=8, suite="extra-test-cpu-intel")


class TestSchedulerFlushCache(unittest.TestCase):
    def _new_scheduler(self) -> SimpleNamespace:
        """The wrapper plus the three collaborators it was handed."""
        flush_cache = MagicMock(return_value=True)
        is_fully_idle = MagicMock(return_value=False)
        send_output = MagicMock()
        return SimpleNamespace(
            flush_cache=flush_cache,
            is_fully_idle=is_fully_idle,
            send_output=send_output,
            flush_wrapper=SchedulerFlushWrapper(
                flush_cache=flush_cache,
                is_fully_idle=is_fully_idle,
                send_output=send_output,
            ),
        )

    def test_immediate_flush_no_timeout(self):
        """No timeout → flush immediately regardless of idle state."""
        scheduler = self._new_scheduler()
        scheduler.flush_cache.return_value = False

        output = scheduler.flush_wrapper.handle(FlushCacheReqInput(timeout_s=None))

        self.assertFalse(output.success)
        scheduler.flush_cache.assert_called_once()

    def test_immediate_flush_when_idle(self):
        """Positive timeout but already idle → flush immediately."""
        scheduler = self._new_scheduler()
        scheduler.is_fully_idle.return_value = True

        output = scheduler.flush_wrapper.handle(FlushCacheReqInput(timeout_s=5.0))

        self.assertTrue(output.success)
        scheduler.flush_cache.assert_called_once()

    def test_defers_when_busy(self):
        """Positive timeout + busy → defers, returns None."""
        scheduler = self._new_scheduler()
        req = FlushCacheReqInput(timeout_s=3.0)

        with patch(
            "sglang.srt.managers.scheduler_components.flush_wrapper.time.monotonic",
            return_value=10.0,
        ):
            output = scheduler.flush_wrapper.handle(req)

        self.assertIsNone(output)
        pending_req, deadline = scheduler.flush_wrapper._pending
        self.assertIs(pending_req, req)
        self.assertEqual(deadline, 13.0)

    def test_rejects_when_already_pending(self):
        """Any new request is rejected while another is pending."""
        scheduler = self._new_scheduler()
        scheduler.flush_wrapper._pending = (FlushCacheReqInput(timeout_s=10.0), 999.0)

        for timeout in [None, 5.0]:
            output = scheduler.flush_wrapper.handle(
                FlushCacheReqInput(timeout_s=timeout)
            )
            self.assertFalse(output.success)
            self.assertIn("already in progress", output.message)

        scheduler.flush_cache.assert_not_called()

    def test_pending_flush_completes_on_idle(self):
        scheduler = self._new_scheduler()
        scheduler.is_fully_idle.return_value = True
        req = FlushCacheReqInput(timeout_s=1.0)
        scheduler.flush_wrapper._pending = (req, 111.0)

        scheduler.flush_wrapper.check_pending()

        self.assertIsNone(scheduler.flush_wrapper._pending)
        scheduler.flush_cache.assert_called_once()
        out, answered = scheduler.send_output.call_args.args
        self.assertTrue(out.success)
        self.assertIs(answered, req)

    def test_pending_flush_expires_on_timeout(self):
        scheduler = self._new_scheduler()
        req = FlushCacheReqInput(timeout_s=1.0)
        scheduler.flush_wrapper._pending = (req, 99.0)

        with patch(
            "sglang.srt.managers.scheduler_components.flush_wrapper.time.monotonic",
            return_value=100.0,
        ):
            scheduler.flush_wrapper.check_pending()

        self.assertIsNone(scheduler.flush_wrapper._pending)
        scheduler.flush_cache.assert_not_called()
        out = scheduler.send_output.call_args.args[0]
        self.assertFalse(out.success)

    def test_pending_flush_survives_before_deadline(self):
        scheduler = self._new_scheduler()
        req = FlushCacheReqInput(timeout_s=5.0)
        scheduler.flush_wrapper._pending = (req, 101.0)

        with patch(
            "sglang.srt.managers.scheduler_components.flush_wrapper.time.monotonic",
            return_value=100.0,
        ):
            scheduler.flush_wrapper.check_pending()

        self.assertIsNotNone(scheduler.flush_wrapper._pending)
        scheduler.send_output.assert_not_called()


class _StorageTreeCacheStub:
    """Tree cache with a storage backend whose clear outcome we control."""

    def __init__(self, *, cleared=True, fail=False):
        self.clear_calls = 0
        self._cleared = cleared
        self._fail = fail
        # Attached by default: the weight updater only clears attached storage.
        self.enable_storage = True

    def clear_storage_backend(self) -> bool:
        self.clear_calls += 1
        if self._fail:
            raise RuntimeError("storage backend unreachable")
        return self._cleared


def _weight_updater_manager(
    *,
    flush_ok=True,
    scheduler=True,
    hierarchical=True,
    lmcache=False,
    tree_cache=None,
):
    """A weight updater manager with stubbed collaborators.

    Built with __new__: __init__ needs a live parallel context, which the
    method under test never touches.
    """
    manager = SchedulerWeightUpdaterManager.__new__(SchedulerWeightUpdaterManager)
    object.__setattr__(manager, "flush_cache", lambda **kwargs: flush_ok)
    object.__setattr__(
        manager,
        "scheduler",
        (
            SimpleNamespace(
                enable_hierarchical_cache=hierarchical,
                enable_lmcache=lmcache,
                tree_cache=tree_cache,
            )
            if scheduler
            else None
        ),
    )
    return manager


def _flush_req(*, flush_cache=True):
    return SimpleNamespace(flush_cache=flush_cache, torch_empty_cache=False)


class TestWeightUpdateClearsStorage(unittest.TestCase):
    def test_flush_clears_the_storage_backend(self):
        """flush_cache resets the tree and host tiers; storage must go too,
        or a later prefetch serves KV the old weights computed."""
        tree_cache = _StorageTreeCacheStub()
        manager = _weight_updater_manager(tree_cache=tree_cache)

        success, _ = manager.flush_cache_after_weight_update(_flush_req(), True, "ok")

        self.assertTrue(success)
        self.assertEqual(tree_cache.clear_calls, 1)

    def test_lmcache_storage_is_cleared_too(self):
        tree_cache = _StorageTreeCacheStub()
        tree_cache.enable_storage = False
        tree_cache.lmcache_connector = object()
        manager = _weight_updater_manager(
            hierarchical=False, lmcache=True, tree_cache=tree_cache
        )

        success, _ = manager.flush_cache_after_weight_update(_flush_req(), True, "ok")

        self.assertTrue(success)
        self.assertEqual(tree_cache.clear_calls, 1)

    def test_no_flush_requested_leaves_storage_alone(self):
        """flush_cache=False means the caller owns the stale pages, in every
        tier, so storage is left alone too."""
        tree_cache = _StorageTreeCacheStub()
        manager = _weight_updater_manager(tree_cache=tree_cache)

        manager.flush_cache_after_weight_update(
            _flush_req(flush_cache=False), True, "ok"
        )

        self.assertEqual(tree_cache.clear_calls, 0)

    def test_no_storage_tier_is_a_no_op(self):
        tree_cache = _StorageTreeCacheStub()
        tree_cache.enable_storage = False
        manager = _weight_updater_manager(
            hierarchical=False, lmcache=False, tree_cache=tree_cache
        )

        success, _ = manager.flush_cache_after_weight_update(_flush_req(), True, "ok")

        self.assertTrue(success)
        self.assertEqual(tree_cache.clear_calls, 0)

    def test_detached_storage_is_not_cleared(self):
        """Hierarchical cache on but the backend detached at runtime: nothing
        is serving stale KV, so the update must succeed."""
        tree_cache = _StorageTreeCacheStub()
        tree_cache.enable_storage = False
        manager = _weight_updater_manager(tree_cache=tree_cache)

        success, _ = manager.flush_cache_after_weight_update(_flush_req(), True, "ok")

        self.assertTrue(success)
        self.assertEqual(tree_cache.clear_calls, 0)

    def test_a_failed_clear_fails_the_update_call(self):
        """A backend that cannot be cleared must not leave stale KV behind
        silently: the call fails and names the remediation."""
        tree_cache = _StorageTreeCacheStub(cleared=False)
        manager = _weight_updater_manager(tree_cache=tree_cache)

        success, message = manager.flush_cache_after_weight_update(
            _flush_req(), True, "ok"
        )

        self.assertFalse(success)
        self.assertIn("storage", message)
        self.assertIn("/hicache/storage-backend/clear", message)

    def test_a_failed_clear_keeps_an_earlier_failure_reason(self):
        """A draft runner may already have failed the update; the storage
        failure is noted alongside that reason instead of replacing it."""
        tree_cache = _StorageTreeCacheStub(cleared=False)
        manager = _weight_updater_manager(tree_cache=tree_cache)

        success, message = manager.flush_cache_after_weight_update(
            _flush_req(), False, "draft runner failed"
        )

        self.assertFalse(success)
        self.assertIn("draft runner failed", message)
        self.assertIn("storage", message)

    def test_a_raising_clear_fails_the_update_call_without_raising(self):
        """A wedged backend must fail the update, not take the scheduler
        down with it."""
        tree_cache = _StorageTreeCacheStub(fail=True)
        manager = _weight_updater_manager(tree_cache=tree_cache)

        success, message = manager.flush_cache_after_weight_update(
            _flush_req(), True, "ok"
        )

        self.assertFalse(success)
        self.assertIn("storage", message)

    def test_no_scheduler_is_a_no_op(self):
        manager = _weight_updater_manager(scheduler=False)

        success, _ = manager.flush_cache_after_weight_update(_flush_req(), True, "ok")

        self.assertTrue(success)

    def test_a_failed_device_flush_never_reaches_storage(self):
        """The device/host flush refuses first when requests are running;
        storage is only cleared after that flush succeeds."""
        tree_cache = _StorageTreeCacheStub()
        manager = _weight_updater_manager(flush_ok=False, tree_cache=tree_cache)

        success, _ = manager.flush_cache_after_weight_update(_flush_req(), True, "ok")

        self.assertFalse(success)
        self.assertEqual(tree_cache.clear_calls, 0)

    def test_a_cache_without_a_storage_clear_is_a_no_op(self):
        """A cache implementation with no storage tier (e.g. the legacy radix
        cache) has no clear_storage_backend to call."""
        tree_cache = SimpleNamespace(enable_storage=False)
        manager = _weight_updater_manager(tree_cache=tree_cache)

        success, _ = manager.flush_cache_after_weight_update(_flush_req(), True, "ok")

        self.assertTrue(success)


class TestHiCacheFileClearToleratesConcurrentClear(unittest.TestCase):
    def test_clear_returns_true_when_a_peer_removed_a_file_first(self):
        """Every TP rank clears the shared file directory after the same
        weight update, so the loser's remove races the winner's: the
        FileNotFoundError means the entry is already gone, not a failure."""
        with tempfile.TemporaryDirectory() as directory:
            for name in ("a.bin", "b.bin"):
                with open(os.path.join(directory, name), "wb") as f:
                    f.write(b"x")
            backend = HiCacheFile.__new__(HiCacheFile)
            backend.file_path = directory
            evictor = SimpleNamespace(clear=MagicMock())
            backend._evictor = evictor
            backend.metadata_cache = None

            with patch.object(
                os, "remove", side_effect=[None, FileNotFoundError(2, "gone")]
            ):
                self.assertTrue(backend.clear())

            evictor.clear.assert_called_once()


if __name__ == "__main__":
    unittest.main()
