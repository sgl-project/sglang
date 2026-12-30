"""Probe scheduling and opt-in transfer trials for failed Mooncake peers."""

import threading
import unittest
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common.utils import FastQueue, TransferKVChunk
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
from sglang.srt.disaggregation.mooncake.peer_info import TransferInfo
from sglang.srt.disaggregation.mooncake.tp_up_gather import StateSendFailure
from sglang.srt.disaggregation.mooncake.transport import MooncakeTransport
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.mooncake_utils import (
    attach_mooncake_transport,
    mooncake_peer,
    peer_layout,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

CLOCK = "sglang.srt.disaggregation.mooncake.conn.time.monotonic"
SESSION = "10.0.0.2:15000"
ROOM = 7


def _manager(
    probe_rc: int = -1, idle_timeout: float = 600.0, *, engine=None
) -> MooncakeKVManager:
    manager = MooncakeKVManager.__new__(MooncakeKVManager)
    peer = attach_mooncake_transport(
        manager,
        MagicMock(),
        kv=[0x1000],
        peer_kv=[0x2000],
        sessions=(SESSION,),
        layout=peer_layout(kv_layer_ids=[0], kv_item_len=16, kv_item_lens=[16]),
    )[SESSION]
    manager.session_lock = threading.Lock()
    manager.failed_peers = {peer}
    manager.peer_failures = defaultdict(int, {peer: 1})
    manager.failed_peer_probes = {}
    manager.failed_session_probe_interval = 30.0
    manager.failed_session_probe_max_interval = 300.0
    manager.failed_session_idle_timeout = idle_timeout
    manager.enable_failed_session_repair = engine is not None
    if engine is None:
        manager.transport = SimpleNamespace(send_probe=Mock(return_value=probe_rc))
    else:
        manager.transport = MooncakeTransport(engine=engine, repair=True)
        manager.transport.register(manager._local_keys.kv[0], 0x1000, 16, 0)
    manager._staging_outstanding = defaultdict(int)
    manager.request_status = {}
    manager.transfer_infos = {}
    manager.failure_records = {}
    manager.req_to_decode_prefix_len = {}
    return manager


def _run_passes(manager, until: float, step: float = 30.0) -> list:
    """Run the probe loop every `step` seconds; return when probes were sent."""
    sent = []
    manager.transport.send_probe.side_effect = lambda remote: (
        sent.append(now) or manager.transport.send_probe.return_value
    )
    now = 0.0
    while now <= until:
        with patch(CLOCK, return_value=now):
            manager._run_one_probe_pass()
        now += step
    return sent


def _send_chunk(
    manager, room=ROOM, *, last=True, empty=False, elided=False, state=False
):
    peer = manager._peers[SESSION]
    manager.kv_args = SimpleNamespace(
        kv_data_ptrs=[0x1000],
        kv_layer_ids=[0],
        kv_item_lens=[0 if elided else 16],
        state_types=[],
    )
    manager.kv_shard_state_peer_only = manager.exchange_aux_item_lens = False
    manager.aux_writer_tp = (1, 0)
    manager.is_mla_backend = True
    manager.is_hybrid_mla_backend = False
    manager.attn_tp_size = manager.attn_cp_size = manager.pp_size = 1
    manager.attn_tp_rank = manager.attn_cp_rank = manager.pp_rank = 0
    manager.enable_custom_mem_pool = False
    manager.max_transfer_batch_indices = 0
    manager.enable_trace = manager.enable_staging = False
    manager.bootstrap_port = 1234
    manager.failure_lock = threading.Lock()
    manager.fan_in_rejections = {}
    manager.request_status[room] = KVPoll.Transferring
    manager.transfer_infos[room] = {
        peer: TransferInfo(
            room=room,
            endpoint="10.0.0.2",
            dst_port=1234,
            mooncake_session_id=SESSION,
            dst_kv_indices=np.array([0], dtype=np.int32),
            dst_aux_index=0,
            dst_state_indices=None,
            required_dst_info_num=1,
            is_dummy=False,
        )
    }
    manager._send_multipart_locked = Mock()
    queue = FastQueue()
    queue.put(
        TransferKVChunk(
            room=room,
            prefill_kv_indices=np.array([] if empty else [0], dtype=np.int32),
            index_slice=slice(0, 1),
            is_last_chunk=last,
            prefill_aux_index=0 if state else None,
            state_indices=[[0]] if state else None,
        )
    )
    queue.put(None)
    with patch(
        "sglang.srt.disaggregation.mooncake.conn.get_memory",
        return_value=SimpleNamespace(enable_unified_memory=False),
    ):
        manager.transfer_worker(queue, executor=None)
    return manager.request_status[room]


class TestMooncakeFailedSessionProbe(CustomTestCase):
    def setUp(self):
        patcher = patch(
            "sglang.srt.disaggregation.mooncake.conn.get_parallel",
            return_value=SimpleNamespace(
                enable_dsa_cache_layer_split=False,
                enable_cp_tp_group_sharing=False,
            ),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_failing_probe_backs_off_to_the_cap(self):
        manager = _manager(idle_timeout=1e9)
        peer = manager._peers[SESSION]

        sent = _run_passes(manager, until=1200)

        self.assertEqual(sent, [0, 60, 180, 420, 720, 1020])
        self.assertIn(peer, manager.failed_peers)

    def test_recovery_unblacklists_and_resets_the_schedule(self):
        manager = _manager()
        peer = manager._peers[SESSION]
        _run_passes(manager, until=60)
        self.assertEqual(manager.failed_peer_probes[peer].interval, 120)

        manager.transport.send_probe.return_value = 0
        with patch(CLOCK, return_value=180):
            manager._run_one_probe_pass()
        self.assertFalse(manager.failed_peers)
        self.assertFalse(manager.peer_failures)
        self.assertFalse(manager.failed_peer_probes)

        # Blacklisted again later: probed on the next pass, from the base interval.
        manager.failed_peers.add(peer)
        manager.transport.send_probe.return_value = -1
        manager.transport.send_probe.reset_mock()
        with patch(CLOCK, return_value=500):
            manager._run_one_probe_pass()
        manager.transport.send_probe.assert_called_once_with(peer.remote)
        self.assertEqual(manager.failed_peer_probes[peer].interval, 60)

    def test_unrequested_session_is_dropped(self):
        # E.g. the old session id of a restarted decode.
        manager = _manager()

        sent = _run_passes(manager, until=1200)

        self.assertEqual(sent, [0, 60, 180, 420])
        self.assertFalse(manager.failed_peers)
        self.assertFalse(manager.peer_failures)
        self.assertFalse(manager.failed_peer_probes)

    def test_requested_session_stays_blacklisted_and_probed(self):
        manager = _manager()
        peer = manager._peers[SESSION]
        with patch(CLOCK, return_value=0):
            manager._run_one_probe_pass()

        with patch(CLOCK, return_value=590):
            self.assertEqual(_send_chunk(manager, last=False), KVPoll.Failed)
        with patch(CLOCK, return_value=600):
            manager._run_one_probe_pass()
        self.assertIn(peer, manager.failed_peers)
        self.assertEqual(manager.failed_peer_probes[peer].last_requested, 590)

        with patch(CLOCK, return_value=1190):
            manager._run_one_probe_pass()
        self.assertFalse(manager.failed_peers)

    def test_repair_requires_one_room_to_complete_a_real_write(self):
        engine = Mock()
        engine.refresh_session.return_value = engine.send_probe.return_value = 0
        engine.batch_transfer_sync.return_value = 0
        manager = _manager(engine=engine)
        peer = manager._peers[SESSION]
        manager._run_one_probe_pass()
        self.assertIn(peer, manager.failed_peers)
        self.assertEqual(_send_chunk(manager, empty=True), KVPoll.Success)
        self.assertIn(peer, manager.failed_peers)
        self.assertEqual(_send_chunk(manager, elided=True), KVPoll.Success)
        self.assertIn(peer, manager.failed_peers)
        engine.batch_transfer_sync.assert_not_called()
        _send_chunk(manager, room=8, last=False)
        self.assertEqual(_send_chunk(manager, room=9), KVPoll.Failed)
        self.assertEqual(_send_chunk(manager, room=8), KVPoll.Success)
        self.assertNotIn(peer, manager.failed_peers)
        self.assertEqual(_send_chunk(manager, room=10), KVPoll.Success)

    def test_failed_trial_stays_isolated_even_after_idle_timeout(self):
        for stage in ("kv", "state", "aux"):
            with self.subTest(stage=stage):
                engine = Mock()
                engine.refresh_session.return_value = engine.send_probe.return_value = 0
                engine.batch_transfer_sync.return_value = -1 if stage == "kv" else 0
                manager = _manager(engine=engine)
                manager.maybe_send_extra = Mock(
                    return_value=-1 if stage == "state" else 0
                )
                manager.send_aux = Mock(return_value=-1 if stage == "aux" else 0)
                with patch(CLOCK, return_value=0):
                    manager._run_one_probe_pass()
                self.assertEqual(_send_chunk(manager, state=True), KVPoll.Failed)
                with patch(CLOCK, return_value=1200):
                    manager._run_one_probe_pass()
                engine.batch_transfer_sync.return_value = 0
                self.assertEqual(_send_chunk(manager, room=8), KVPoll.Failed)
                self.assertIn(manager._peers[SESSION], manager.failed_peers)

    def test_local_failure_releases_trial_only_after_the_write_drains(self):
        engine = Mock()
        engine.refresh_session.return_value = engine.send_probe.return_value = 0
        engine.batch_transfer_sync.return_value = 0
        manager = _manager(engine=engine)
        manager._run_one_probe_pass()

        def cancel(*args):
            manager.request_status[ROOM] = KVPoll.Failed
            self.assertEqual(_send_chunk(manager, room=8), KVPoll.Failed)
            return StateSendFailure.REQUEST_LOCAL

        manager.maybe_send_extra = cancel
        self.assertEqual(_send_chunk(manager, state=True), KVPoll.Failed)
        # A retry can reuse the same room. An earlier write cannot prove it.
        self.assertEqual(_send_chunk(manager, empty=True), KVPoll.Success)
        self.assertTrue(manager.failed_peers)
        self.assertEqual(_send_chunk(manager, room=9), KVPoll.Success)
        self.assertFalse(manager.failed_peers)

    def test_repair_requires_a_supported_engine_only_when_enabled(self):
        engine = SimpleNamespace(refresh_session=None)
        MooncakeTransport(engine=engine)
        with self.assertRaisesRegex(RuntimeError, "classic Mooncake"):
            MooncakeTransport(engine=engine, repair=True)

    def test_failure_during_probe_invalidates_the_result(self):
        engine = Mock()
        engine.refresh_session.return_value = 0
        manager = _manager(engine=engine)
        peer = manager._peers[SESSION]

        def fail_during_probe(_):
            with manager.session_lock:
                manager._blacklist_peer(peer)
            return 0

        engine.send_probe.side_effect = fail_during_probe
        manager._run_one_probe_pass()
        self.assertEqual(_send_chunk(manager), KVPoll.Failed)
        engine.batch_transfer_sync.assert_not_called()

    def test_refresh_failure_and_stale_probe_cannot_authorize_a_write(self):
        engine = Mock()
        engine.refresh_session.side_effect = [-1, 0]
        engine.send_probe.return_value = 0
        manager = _manager(engine=engine)
        peer = manager._peers[SESSION]
        with patch(CLOCK, return_value=0):
            manager._run_one_probe_pass()
        self.assertEqual(_send_chunk(manager), KVPoll.Failed)
        self.assertEqual(manager.failed_peer_probes[peer].next_probe_at, 60)

        def replace_peer(_):
            new = mooncake_peer(manager.transport, SESSION)
            manager._publish_peer(new)
            return 0

        manager.peer_wire_version = Mock(return_value=SimpleNamespace(header_ver=0))
        manager._peer_sessions = {}
        engine.send_probe.side_effect = replace_peer
        with patch(CLOCK, return_value=60):
            manager._run_one_probe_pass()
        self.assertIsNot(manager._peers[SESSION], peer)
        self.assertIn(peer, manager.failed_peers)
        self.assertNotIn(peer, manager.failed_peer_probes)
        self.assertNotIn(manager._peers[SESSION], manager.failed_peers)


if __name__ == "__main__":
    unittest.main()
