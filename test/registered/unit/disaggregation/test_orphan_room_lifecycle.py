import unittest

"""Unit tests for orphan room lifecycle and thread-safe purge on abort or clear.

Tests Issue #39428 fix:
- Prevents unbounded memory growth by freeing room state on abort or clear.
- Verifies centralized thread-safe _purge_room_state.
- Verifies bounded terminal status LRU cache to eliminate KeyError during client poll.
- Verifies abort notification handlers across Mooncake, NIXL, and Mori immediately
  free orphan room transfer_infos.
- Verifies CommonKVSender.clear() purges room state while preserving deferred ACKs.
"""

import threading
from collections import OrderedDict
from unittest.mock import Mock

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common.conn import (
    ABORT_TAG,
    CommonKVManager,
    CommonKVSender,
)
from sglang.srt.disaggregation.common.messages import AbortNotification, AckTarget
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager

try:
    from sglang.srt.disaggregation.mori.conn import MoriKVManager
except (ImportError, ModuleNotFoundError):
    MoriKVManager = None
from sglang.srt.disaggregation.nixl.conn import NixlKVManager
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _make_bare_manager():
    """Create a bare CommonKVManager carrying room lifecycle attributes without full __init__."""
    mgr = CommonKVManager.__new__(CommonKVManager)
    mgr.request_status = {}
    mgr.transfer_infos = {}
    mgr.req_to_decode_prefix_len = {}
    mgr._deferred_ack_targets = {}
    mgr._deferred_ack_poisoned_rooms = set()
    mgr._staging_outstanding = {}
    mgr._staging_ctx = None
    mgr.deferred_bootstrap = None
    mgr.failure_lock = threading.Lock()
    mgr.failure_records = {}
    mgr._send_records = None
    mgr._room_lock = threading.RLock()
    mgr._terminal_status_cache = OrderedDict()
    mgr._terminal_status_cache_max_size = 2048
    mgr._status_lock = threading.Lock()
    return mgr


class TestOrphanRoomLifecycle(CustomTestCase):
    def test_purge_room_state_cleans_all_dictionaries(self):
        """_purge_room_state must remove room from transfer_infos, prefix_lens,
        and record terminal status in LRU cache."""
        mgr = _make_bare_manager()
        room = 1001
        mgr.transfer_infos[room] = {"worker_0": "dummy_info"}
        mgr.req_to_decode_prefix_len[room] = 128
        mgr.request_status[room] = KVPoll.Bootstrapping

        mgr._purge_room_state(room, terminal_status=KVPoll.Failed)

        self.assertNotIn(room, mgr.transfer_infos)
        self.assertNotIn(room, mgr.req_to_decode_prefix_len)
        self.assertNotIn(room, mgr.request_status)
        self.assertEqual(mgr.check_status(room), KVPoll.Failed)

    def test_terminal_status_cache_lru_bounding(self):
        """Terminal status cache must not exceed max size (default 2048)."""
        mgr = _make_bare_manager()
        mgr._terminal_status_cache_max_size = 5

        for r in range(10):
            mgr._record_terminal_status(r, KVPoll.Failed)

        self.assertEqual(len(mgr._terminal_status_cache), 5)
        for evicted in range(5):
            self.assertNotIn(evicted, mgr._terminal_status_cache)
        for kept in range(5, 10):
            self.assertIn(kept, mgr._terminal_status_cache)

    def test_late_poll_after_purge_returns_terminal_status_without_keyerror(self):
        """Late polling on an aborted or cleared room must safely return terminal
        status from the cache instead of raising KeyError."""
        mgr = _make_bare_manager()
        room = 2002
        mgr.request_status[room] = KVPoll.Bootstrapping
        mgr.transfer_infos[room] = {"worker": "data"}

        # Purge room upon abort
        mgr._purge_room_state(room, terminal_status=KVPoll.Failed)

        # Polling after purge must not raise KeyError
        status = mgr.check_status(room)
        self.assertEqual(status, KVPoll.Failed)
        # Polling an unknown/evicted room also safely falls back to KVPoll.Failed
        self.assertEqual(mgr.check_status(99999999), KVPoll.Failed)

    def test_mooncake_abort_notification_purges_orphan_room(self):
        """In Mooncake, an orphan room registered via bootstrap must be immediately
        purged from transfer_infos when an abort notification arrives."""
        mgr = MooncakeKVManager.__new__(MooncakeKVManager)
        mgr.request_status = {}
        mgr.transfer_infos = {}
        mgr.req_to_decode_prefix_len = {}
        mgr._deferred_ack_targets = {}
        mgr._deferred_ack_poisoned_rooms = set()
        mgr._staging_outstanding = {}
        mgr.failure_lock = threading.Lock()
        mgr.failure_records = {}
        mgr.enable_deferred_decode_kv_release = False
        mgr._room_lock = threading.RLock()
        mgr._terminal_status_cache = OrderedDict()
        mgr._terminal_status_cache_max_size = 2048
        mgr._status_lock = threading.Lock()

        # Simulate orphan room arrival via bootstrap
        orphan_room = 990001
        mgr.transfer_infos[orphan_room] = {"session_0": Mock()}
        mgr.request_status[orphan_room] = KVPoll.WaitingForInput

        # Decode aborts the orphan request
        msg = [ABORT_TAG, str(orphan_room).encode("ascii"), b"127.0.0.1", b"30100"]
        mgr._send_multipart_locked = Mock()
        handled = mgr._handle_abort_notification(msg)

        self.assertTrue(handled)
        # Room state in transfer_infos must be freed
        self.assertNotIn(orphan_room, mgr.transfer_infos)
        self.assertEqual(mgr.check_status(orphan_room), KVPoll.Failed)

    def test_nixl_abort_notification_purges_orphan_room(self):
        """In NIXL, an orphan room must be purged from transfer_infos on abort."""
        mgr = NixlKVManager.__new__(NixlKVManager)
        mgr.request_status = {}
        mgr.transfer_infos = {}
        mgr.req_to_decode_prefix_len = {}
        mgr._deferred_ack_targets = {}
        mgr._deferred_ack_poisoned_rooms = set()
        mgr._staging_outstanding = {}
        mgr.failure_lock = threading.Lock()
        mgr.failure_records = {}
        mgr.enable_deferred_decode_kv_release = False
        mgr._room_lock = threading.RLock()
        mgr._terminal_status_cache = OrderedDict()
        mgr._terminal_status_cache_max_size = 2048
        mgr._status_lock = threading.Lock()

        orphan_room = 990002
        mgr.transfer_infos[orphan_room] = {"agent_0": Mock()}
        mgr.request_status[orphan_room] = KVPoll.WaitingForInput

        msg = [ABORT_TAG, str(orphan_room).encode("ascii"), b"127.0.0.1", b"30100"]
        mgr._send_multipart_locked = Mock()
        handled = mgr._handle_abort_notification(msg)

        self.assertTrue(handled)
        self.assertNotIn(orphan_room, mgr.transfer_infos)
        self.assertEqual(mgr.check_status(orphan_room), KVPoll.Failed)

    @unittest.skipIf(MoriKVManager is None, "mori is not installed")
    def test_mori_abort_notification_purges_orphan_room(self):
        """In Mori, an orphan room must be purged from transfer_infos on abort."""
        mgr = MoriKVManager.__new__(MoriKVManager)
        mgr.request_status = {}
        mgr.transfer_infos = {}
        mgr.req_to_decode_prefix_len = {}
        mgr._deferred_ack_targets = {}
        mgr._deferred_ack_poisoned_rooms = set()
        mgr._staging_outstanding = {}
        mgr.failure_lock = threading.Lock()
        mgr.failure_records = {}
        mgr.transfer_lock = threading.Lock()
        mgr.enable_deferred_decode_kv_release = False
        mgr._room_lock = threading.RLock()
        mgr._terminal_status_cache = OrderedDict()
        mgr._terminal_status_cache_max_size = 2048
        mgr._status_lock = threading.Lock()

        orphan_room = 990003
        mgr.transfer_infos[orphan_room] = {"engine_0": Mock()}
        mgr.request_status[orphan_room] = KVPoll.WaitingForInput

        notification = AbortNotification(
            room=orphan_room, decode_ip="127.0.0.1", decode_port=30100
        )
        mgr._send_abort_ack = Mock()
        mgr._on_abort_notification(notification)

        self.assertNotIn(orphan_room, mgr.transfer_infos)
        self.assertEqual(mgr.check_status(orphan_room), KVPoll.Failed)


class TestOrphanRoomLifecycleSender(CustomTestCase):
    def test_sender_clear_purges_room_state(self):
        """CommonKVSender.clear() must purge transfer_infos, req_to_decode_prefix_len,
        and request_status while recording conclusion in LRU cache."""
        mgr = _make_bare_manager()
        room = 4001
        mgr.transfer_infos[room] = {"worker": "data"}
        mgr.req_to_decode_prefix_len[room] = 64
        mgr.request_status[room] = KVPoll.Success
        mgr._maybe_ack_drained_abort = Mock()

        sender = CommonKVSender.__new__(CommonKVSender)
        sender.kv_mgr = mgr
        sender.bootstrap_room = room
        sender.conclude_state = KVPoll.Success
        sender._owns_bootstrap_room = True
        sender._retire_sends = Mock()

        sender.clear()

        self.assertNotIn(room, mgr.transfer_infos)
        self.assertNotIn(room, mgr.req_to_decode_prefix_len)
        self.assertNotIn(room, mgr.request_status)
        self.assertEqual(mgr.check_status(room), KVPoll.Success)

    def test_sender_clear_preserves_deferred_ack_target_until_drained(self):
        """CommonKVSender.clear() must not purge _deferred_ack_targets prematurely,
        allowing the deferred ACK to be delivered when the transfer worker drains."""
        mgr = _make_bare_manager()
        room = 4002
        target = AckTarget(ip="127.0.0.1", port=5000, generation=0)
        mgr._deferred_ack_targets[room] = {("127.0.0.1", 5000): target}
        mgr.request_status[room] = KVPoll.Failed
        mgr._maybe_ack_drained_abort = Mock()

        sender = CommonKVSender.__new__(CommonKVSender)
        sender.kv_mgr = mgr
        sender.bootstrap_room = room
        sender.conclude_state = KVPoll.Failed
        sender._owns_bootstrap_room = True
        sender._retire_sends = Mock()

        sender.clear()

        # Deferred ack target preserved so drain worker can send ACK
        self.assertIn(room, mgr._deferred_ack_targets)
        # But room transfer info is freed
        self.assertNotIn(room, mgr.transfer_infos)
