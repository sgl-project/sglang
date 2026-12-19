"""Exercise the allocation policy through production transport and queue methods."""

import threading
import time
import unittest
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from concurrent.futures import wait as wait_futures
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

import numpy as np
import torch

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.common.bootstrap import DeferredBootstrap
from sglang.srt.disaggregation.common.conn import (
    CommonKVReceiver,
    KVTransferError,
    PrefillServerInfo,
)
from sglang.srt.disaggregation.common.header import TransportId, WireCodec
from sglang.srt.disaggregation.common.messages import BootstrapWithGeneration
from sglang.srt.disaggregation.common.negotiation import LEGACY_WIRE, WireVersion
from sglang.srt.disaggregation.common.utils import TransferKVChunk
from sglang.srt.disaggregation.decode import DecodePreallocQueue, DecodeRequest
from sglang.srt.disaggregation.fake.conn import FakeKVSender
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST, DisaggregationMode
from sglang.srt.disaggregation.mooncake.conn import (
    MooncakeKVManager,
    MooncakeKVReceiver,
    MooncakeKVSender,
)
from sglang.srt.disaggregation.pp_consensus_store import PPConsensusStore
from sglang.srt.disaggregation.prefill import (
    PrefillBootstrapQueue,
    SchedulerDisaggregationPrefillMixin,
)
from sglang.srt.disaggregation.utils import (
    TransferBackend,
    poll_and_all_reduce_prefill_pp_sections,
)
from sglang.srt.distributed.communication_tags import P2PTag
from sglang.srt.distributed.pp_sync_window import PPSyncSendWindow
from sglang.srt.managers.req import Req
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_components.request_receiver import (
    SchedulerRequestReceiver,
)
from sglang.srt.managers.scheduler_components.request_retirer import (
    RequestRetirer,
)
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    CacheRequestOutcome,
)
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.runtime_context import (
    get_context,
    get_parallel,
    publish,
    reset_context,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import (
    FakeReq,
    decode_queue,
    leaving_retirer,
    release_only_retirer,
)
from sglang.test.test_utils import CustomTestCase, enter_scope

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

# The decode manager's control endpoint in TestAllocationIntegration.
DECODE = ("decode", 2)
# Decode's complete transfer info for room 1, as the prefill bootstrap thread
# receives it (no destination indices: nothing here runs the transfer worker).
TRANSFER_INFO = [b"1", b"decode", b"2", b"decode:5", b"", b"", b"", b"1"]


class _ChunkedSlot(SimpleNamespace):
    """A partial scheduler whose chunked slot is its CHUNKED list."""

    chunked_req = Scheduler.chunked_req


class _BroadcastGroup:
    """Stands in for the PP group's object broadcast in one process."""

    def __init__(self):
        self.obj = None

    def broadcast_object(self, obj, src=0):
        if obj is not None:
            self.obj = obj
        return self.obj


class TestAllocationIntegration(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        override = get_context().override_server_args(
            disaggregation_decode_allocation_policy="prefill_complete"
        )
        override.install()
        self.addCleanup(override.restore)
        self.wire = deque()
        self.prefill = self.manager("prefill", 1)
        self.decode = self.manager("decode", 2)
        self.endpoints = {("prefill", 1): self.prefill, ("decode", 2): self.decode}

    def manager(self, ip, port):
        mgr = MooncakeKVManager.__new__(MooncakeKVManager)
        mgr.wire_codec = WireCodec(
            transport=TransportId.MOONCAKE,
            versions=mgr._control_versions(
                DisaggregationMode.DECODE, deferred=True, language_only=False
            ),
            bodies=mgr.wire_bodies,
        )
        mgr.enable_deferred_decode_kv_release = True
        mgr._deferred_abort_ack_tracker = {}
        mgr._deferred_abort_generation = 0
        mgr._bootstrap_wakeup_generation = 0
        mgr._bootstrap_wakeup_generations = {}
        mgr.customized_info_enabled = False
        mgr.exchange_aux_item_lens = False
        mgr.local_ip, mgr.rank_port = ip, port
        mgr.kv_args = SimpleNamespace(aux_data_ptrs=[], aux_item_lens=[])
        mgr.request_status = {}
        mgr.failure_lock = threading.Lock()
        mgr.failure_records = {}
        mgr.waiting_timeout = 5
        mgr.bootstrap_timeout = 3
        mgr.req_to_decode_prefix_len = {}
        mgr.transfer_infos = {}
        mgr._deferred_ack_targets = {}
        mgr._deferred_ack_poisoned_rooms = set()
        mgr.required_prefill_response_num_table = {}
        mgr.prefill_response_tracker = defaultdict(set)
        mgr.addr_to_rooms_tracker = defaultdict(set)
        mgr.defer_decode_allocation = True
        mgr.deferred_bootstrap = DeferredBootstrap(8) if ip == "prefill" else None
        mgr.enable_trace = False
        mgr.enable_staging = False
        mgr.enable_room_queue_sharding = False
        mgr.is_dummy_cp_rank = False
        mgr._staging_outstanding = {}
        mgr._staging_lock = threading.Lock()
        mgr._prefill_unique_rank = Mock(return_value=0)
        mgr.get_session_id = Mock(return_value="decode-session")
        mgr._send_multipart_locked = lambda endpoint, msg, **kw: self.wire.append(
            (endpoint, msg)
        )
        self.addCleanup(mgr.close_bootstrap_notify_worker)
        return mgr

    def flush(self, timeout: float = 15.0):
        deadline = time.monotonic() + timeout
        while True:
            futures = list(getattr(self.prefill, "_bootstrap_notify_futures", ()))
            if futures:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self.fail(
                        f"flush() timed out with {len(futures)} pending bootstrap notify futures"
                    )
                _, not_done = wait_futures(futures, timeout=min(5.0, remaining))
                if not_done and time.monotonic() >= deadline:
                    self.fail(
                        f"flush() timed out with {len(not_done)} pending bootstrap notify futures"
                    )
                continue
            if not self.wire:
                break
            endpoint, msg = self.wire.popleft()
            ip, port = endpoint.removeprefix("tcp://").split(":")
            mgr = self.endpoints[(ip, int(port))]
            if mgr.deferred_bootstrap is not None:
                mgr._handle_bootstrap_message(msg)
                continue
            mgr.apply_kv_status(mgr._parse_decode_inbound(msg))

    def pp_stages(self, pp_size):
        """Prefill managers of one PP server; stage statuses replicate to stage 0."""
        group = _BroadcastGroup()
        stages = [self.prefill]
        for pp_rank in range(1, pp_size):
            stages.append(self.manager("prefill", 1 + 2 * pp_rank))
        for pp_rank, mgr in enumerate(stages):
            mgr.request_status = PPConsensusStore(pp_size, pp_rank, group)
            self.addCleanup(mgr.request_status.close)
            mgr._prefill_unique_rank = Mock(return_value=pp_rank)
            self.endpoints[(mgr.local_ip, mgr.rank_port)] = mgr
        return stages

    def wait_until(self, condition):
        deadline = time.monotonic() + 5
        while not condition():
            self.assertLess(time.monotonic(), deadline, "condition not met")
            time.sleep(0.01)

    def sender(self, room=1):
        return MooncakeKVSender(self.prefill, "prefill:8998", room)

    def receiver(
        self,
        room=1,
        policy="prefill_complete",
        stages=None,
        decode=None,
        fan_in=1,
        *,
        prefill_tp=1,
        version=WireVersion(1, 2),
    ):
        stages = stages or [self.prefill]
        prefill_pp = len(stages) // prefill_tp
        decode = decode or self.decode
        receiver = MooncakeKVReceiver(decode, "prefill:8998", room)
        receiver.bootstrap_infos = [
            {"rank_ip": mgr.local_ip, "rank_port": mgr.rank_port, "is_dummy": False}
            for mgr in stages
        ]
        decode.prefill_info_table = {
            receiver.bootstrap_addr: PrefillServerInfo(
                attn_tp_size=prefill_tp,
                attn_cp_size=1,
                dp_size=1,
                pp_size=prefill_pp,
                page_size=1,
                kv_cache_dtype=None,
                follow_bootstrap_room=True,
                decode_allocation_policy=policy,
                header_ver=version.header_ver,
                transport_ver=version.transport_ver,
                target_tp_rank=0,
                target_tp_ranks=list(range(prefill_tp)),
                target_cp_ranks=[0],
                target_pp_ranks=list(range(prefill_pp)),
                required_dst_info_num=fan_in,
                required_prefill_response_num=len(stages),
            )
        }

        def connect(info):
            endpoint = f"tcp://{info['rank_ip']}:{info['rank_port']}"
            sock = SimpleNamespace(
                send_multipart=lambda msg: self.wire.append((endpoint, msg))
            )
            return sock, threading.Lock()

        receiver._connect_to_bootstrap_server = Mock(side_effect=connect)
        with patch.object(receiver, "_setup_bootstrap_infos"):
            receiver.init(0)
        return receiver

    def test_receiver_hides_allocatable_status_until_source_finishes(self):
        for room, version in enumerate(
            (LEGACY_WIRE, WireVersion(1, 1), WireVersion(1, 2)), start=1
        ):
            with self.subTest(version=version):
                sender, receiver = (
                    self.sender(room),
                    self.receiver(room, version=version),
                )
                self.assertEqual(receiver.poll(), KVPoll.Bootstrapping)
                self.flush()
                self.assertEqual(receiver.poll(), KVPoll.Bootstrapping)
                sender.mark_prefill_complete()
                self.flush()
                self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)

    def test_encoder_failure_before_sender_wakes_decode_in_either_order(self):
        enter_scope(self, get_parallel().override(pp_rank=0))
        override = get_context().override_server_args(
            disaggregation_decode_allocation_policy="prefill_complete",
            language_only=True,
            encoder_transfer_backend="zmq_to_scheduler",
        )
        override.install()
        self.addCleanup(override.restore)
        ingress = SimpleNamespace(
            mm_receiver=Mock(),
            request_retirer=Mock(),
            notify_encoder_failure=self.prefill.fail_before_sender,
        )
        for room, subscribe_first in enumerate((False, True), start=1):
            with self.subTest(subscribe_first=subscribe_first):
                receiver = self.receiver(room)
                if subscribe_first:
                    self.flush()
                    self.assertEqual(receiver.poll(), KVPoll.Bootstrapping)
                req = Mock(
                    bootstrap_host="prefill", bootstrap_room=room, return_logprob=False
                )
                ingress.mm_receiver.process_waiting_requests.return_value = (
                    [],
                    [(req, "Encoder timed out", 504)],
                )
                self.assertEqual(
                    SchedulerRequestReceiver._apply_mm_receiver(ingress, []), []
                )
                ingress.request_retirer.retire_unadmitted.assert_called_with(req)
                self.flush()
                self.assertEqual(receiver.poll(), KVPoll.Failed)
                self.assertNotIn(room, self.prefill.request_status)

    def test_encoder_failure_cannot_fail_another_requests_sender(self):
        sender, receiver = self.sender(), self.receiver()
        self.flush()
        self.prefill.fail_before_sender(1)
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.Bootstrapping)
        sender.mark_prefill_complete()
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)

    def test_batch_encoder_failures_do_not_block_under_decode_backpressure(self):
        import threading
        import time

        receivers = [self.receiver(room=100 + i) for i in range(4)]
        while self.wire:
            endpoint, msg = self.wire.popleft()
            ip, port = endpoint.removeprefix("tcp://").split(":")
            self.endpoints[(ip, int(port))]._handle_bootstrap_message(msg)

        release_send = threading.Event()
        delivered = []
        orig_send = self.prefill.send_kv_status_message

        def blocked_send(**kwargs):
            release_send.wait(timeout=5)
            delivered.append(kwargs["bootstrap_room"])
            return orig_send(**kwargs)

        with patch.object(
            self.prefill, "send_kv_status_message", side_effect=blocked_send
        ):
            t0 = time.monotonic()
            for i in range(4):
                self.prefill.fail_before_sender(100 + i)
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 0.2)
            release_send.set()
            self.flush()

        self.assertEqual(sorted(delivered), [100, 101, 102, 103])
        for receiver in receivers:
            self.assertEqual(receiver.poll(), KVPoll.Failed)
        self.prefill.close_bootstrap_notify_worker()

    def test_stalled_bootstrap_peer_does_not_block_healthy_peer(self):
        """A blocked send must not delay another endpoint in the same notification."""
        stalled = threading.Event()
        release = threading.Event()
        healthy = threading.Event()

        def send(**kwargs):
            if kwargs["targets"] == [("stalled", 3)]:
                stalled.set()
                release.wait(5)
            else:
                healthy.set()

        with patch.object(self.prefill, "send_kv_status_message", side_effect=send):
            try:
                self.prefill._enqueue_bootstrap_notification(
                    1, ({("stalled", 3): None}, True)
                )
                self.assertTrue(stalled.wait(1))
                self.prefill._enqueue_bootstrap_notification(
                    2, ({("stalled", 3): None, DECODE: None}, True)
                )
                self.assertTrue(healthy.wait(1))
            finally:
                release.set()
                self.flush()

    def test_bootstrap_backlog_is_bounded_and_shutdown_discards_it(self):
        """Overload stays bounded; shutdown does not drain a stalled peer's backlog."""
        entered = threading.Event()
        release = threading.Event()
        delivered = []

        def send(**kwargs):
            entered.set()
            release.wait(5)
            delivered.append(kwargs["bootstrap_room"])

        self.prefill.BOOTSTRAP_NOTIFY_BACKLOG = 2
        self.prefill.BOOTSTRAP_NOTIFY_MAX_PEERS = 1
        with patch.object(self.prefill, "send_kv_status_message", side_effect=send):
            try:
                self.prefill._enqueue_bootstrap_notification(1, ({DECODE: None}, True))
                self.assertTrue(entered.wait(1))
                for room in range(2, 8):
                    self.prefill._enqueue_bootstrap_notification(
                        room, ({DECODE: None}, True)
                    )
                self.prefill._enqueue_bootstrap_notification(
                    8, ({("other", 3): None}, True)
                )
                queues = self.prefill._bootstrap_notify_queues
                self.assertEqual(len(queues), 1)
                self.assertEqual(len(queues[DECODE]), 2)
                futures = list(self.prefill._bootstrap_notify_futures)
                self.prefill.close_bootstrap_notify_worker(timeout=0)
                self.prefill._enqueue_bootstrap_notification(9, ({DECODE: None}, True))
            finally:
                release.set()
            wait_futures(futures, timeout=1)
            self.assertEqual(delivered, [1])
            self.assertEqual(self.prefill._bootstrap_notify_queues, {})

    def test_bootstrap_notify_evicts_idle_peers_across_rotations(self):
        """Drained peers are removed immediately so peer rotation never hits a cap."""
        delivered = []

        def send(**kwargs):
            delivered.append((kwargs["targets"][0], kwargs["bootstrap_room"]))

        self.prefill.BOOTSTRAP_NOTIFY_MAX_PEERS = 4
        with patch.object(self.prefill, "send_kv_status_message", side_effect=send):
            for idx in range(20):
                peer = ("decode-rotated", 10000 + idx)
                self.prefill._enqueue_bootstrap_notification(idx, ({peer: None}, True))
                self.flush()
        self.assertEqual(len(delivered), 20)
        self.assertEqual(self.prefill._bootstrap_notify_queues, {})

    def test_encoder_failure_preserves_http_status_code_in_either_order(self):
        """A 400 encoder failure propagates status_code=400 through wakeup in both orders."""
        # Order 1: decode subscribes before encoder failure
        r1 = self.receiver(room=190)
        self.flush()
        self.prefill.fail_before_sender(190, status_code=400)
        self.flush()
        self.assertEqual(r1.poll(), KVPoll.Failed)
        with self.assertRaises(KVTransferError) as ctx1:
            r1.failure_exception()
        self.assertEqual(ctx1.exception.status_code, 400)

        # Order 2: encoder failure precedes decode subscription
        self.prefill.fail_before_sender(191, status_code=400)
        r2 = self.receiver(room=191)
        self.flush()
        self.assertEqual(r2.poll(), KVPoll.Failed)
        with self.assertRaises(KVTransferError) as ctx2:
            r2.failure_exception()
        self.assertEqual(ctx2.exception.status_code, 400)

    def test_bootstrap_notify_backlog_overflow_recovers_skipped_failures(self):
        """Subscribed rooms skipped while a peer backlog is full are still woken."""
        receivers = [self.receiver(room=200 + i) for i in range(5)]
        self.flush()

        entered = threading.Event()
        release = threading.Event()
        delivered = []

        orig_send = self.prefill.send_kv_status_message

        def slow_first_send(**kwargs):
            if not entered.is_set():
                entered.set()
                release.wait(5)
            delivered.append(kwargs["bootstrap_room"])
            return orig_send(**kwargs)

        self.prefill.BOOTSTRAP_NOTIFY_BACKLOG = 2
        with patch.object(
            self.prefill, "send_kv_status_message", side_effect=slow_first_send
        ):
            try:
                self.prefill.fail_before_sender(200, status_code=400)
                self.assertTrue(entered.wait(1))
                for room in range(201, 205):
                    self.prefill.fail_before_sender(room, status_code=400)
            finally:
                release.set()
            self.flush()

        self.assertEqual(sorted(delivered), [200, 201, 202, 203, 204])
        for receiver in receivers:
            self.assertEqual(receiver.poll(), KVPoll.Failed)
            with self.assertRaises(KVTransferError) as ctx:
                receiver.failure_exception()
            self.assertEqual(ctx.exception.status_code, 400)

    def test_bootstrap_replay_retries_timeout_without_marking_notified(self):
        import zmq

        for recover in (True, False):
            with self.subTest(recover=recover):
                room = 206 + int(recover)
                receiver = self.receiver(room=room)
                self.flush()
                attempts = []
                original_send = self.prefill._send_multipart_locked

                def send(endpoint, parts, **kwargs):
                    if endpoint != "tcp://decode:2":
                        return
                    state = self.prefill.deferred_bootstrap.rooms[room]
                    attempts.append(DECODE in state.failed_notified)
                    if len(attempts) == 1 or not recover:
                        raise zmq.Again()
                    original_send(endpoint, parts, **kwargs)

                with patch.object(
                    self.prefill, "_send_multipart_locked", side_effect=send
                ):
                    bootstrap = self.prefill.deferred_bootstrap
                    bootstrap.fail(room, status_code=400)
                    self.prefill._bootstrap_notify_peer_overflow = True
                    self.prefill._enqueue_bootstrap_notification(
                        209, ({("trigger", 3): None}, True)
                    )
                    self.flush()

                expected_attempts = (
                    [False, False]
                    if recover
                    else [False] * bootstrap.max_failed_notify_retries
                )
                self.assertEqual(attempts, expected_attempts)
                self.assertEqual(
                    DECODE in bootstrap.rooms[room].failed_notified, recover
                )
                self.assertEqual(
                    receiver.poll(), KVPoll.Failed if recover else KVPoll.Bootstrapping
                )

    def test_late_bootstrap_retries_failed_encoder_wakeup_on_timeout(self):
        import zmq

        room = 208
        self.prefill.fail_before_sender(room, status_code=400)
        attempts = 0
        original_send = self.prefill._send_multipart_locked

        def send(endpoint, parts, **kwargs):
            nonlocal attempts
            if endpoint == "tcp://decode:2":
                attempts += 1
                if attempts == 1:
                    raise zmq.Again()
            original_send(endpoint, parts, **kwargs)

        with patch.object(self.prefill, "_send_multipart_locked", side_effect=send):
            receiver = self.receiver(room=room)
            self.flush()

        self.assertEqual(attempts, 2)
        self.assertIn(
            DECODE, self.prefill.deferred_bootstrap.rooms[room].failed_notified
        )
        self.assertEqual(receiver.poll(), KVPoll.Failed)
        with self.assertRaises(KVTransferError) as ctx:
            receiver.failure_exception()
        self.assertEqual(ctx.exception.status_code, 400)

    def test_bootstrap_registration_conflict_replies_directly_when_peer_limit_full(
        self,
    ):
        self.prefill.BOOTSTRAP_NOTIFY_MAX_PEERS = 1
        self.prefill._bootstrap_notify_queues = {("busy", 9): deque()}
        first = self.receiver(room=209)
        self.flush()
        other_decode = self.manager("decode2", 4)
        self.endpoints[("decode2", 4)] = other_decode
        conflict = self.receiver(room=209, decode=other_decode)
        self.flush()
        self.assertEqual(first.poll(), KVPoll.Bootstrapping)
        self.assertEqual(conflict.poll(), KVPoll.Failed)

    def test_bootstrap_drain_keeps_queue_when_overflow_flagged_before_cleanup(self):
        room = 219
        receiver = self.receiver(room=room)
        self.flush()
        bootstrap = self.prefill.deferred_bootstrap
        bootstrap.fail(room, status_code=400)
        self.prefill._bootstrap_notify_overflow_peers = set()
        self.prefill._bootstrap_notify_executor = ThreadPoolExecutor(max_workers=1)
        self.prefill._bootstrap_notify_futures = set()
        self.addCleanup(self.prefill.close_bootstrap_notify_worker)

        class _FlagOnCleanupGet(dict):
            def __init__(self, initial, overflow_peers):
                super().__init__(initial)
                self.calls = 0
                self.overflow_peers = overflow_peers

            def get(self, key, default=None):
                self.calls += 1
                if self.calls == 3:
                    # Simulate a concurrent rescan flagging this peer after the
                    # worker's first overflow check and before queue removal.
                    self.overflow_peers.add(key)
                return super().get(key, default)

        self.prefill._bootstrap_notify_queues = _FlagOnCleanupGet(
            {DECODE: deque()}, self.prefill._bootstrap_notify_overflow_peers
        )
        self.prefill._drain_bootstrap_peer(DECODE)
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.Failed)

    def test_stale_queued_failure_does_not_fail_reused_room(self):
        """A queued failure for an expired room is dropped if the room ID is reused."""
        blocker = self.receiver(room=220)
        old_receiver = self.receiver(room=42)
        self.flush()

        entered = threading.Event()
        release = threading.Event()
        delivered = []
        orig_send = self.prefill.send_kv_status_message

        def gated_send(**kwargs):
            if kwargs["bootstrap_room"] == 220 and not entered.is_set():
                entered.set()
                release.wait(5)
            delivered.append((kwargs["bootstrap_room"], kwargs["status"]))
            return orig_send(**kwargs)

        with patch.object(
            self.prefill, "send_kv_status_message", side_effect=gated_send
        ):
            try:
                self.prefill.fail_before_sender(220, status_code=400)
                self.assertTrue(entered.wait(1))
                # Enqueue room 42's failure behind the stalled send for room 220.
                self.prefill.fail_before_sender(42, status_code=400)
                bootstrap = self.prefill.deferred_bootstrap
                old_state = bootstrap.room_state_for(42)
                self.assertIsNotNone(old_state)

                # Decode abandons the old request, old room expires, and the same
                # endpoint reuses room 42 for a new healthy request.
                old_receiver.clear()
                self.wire.clear()
                with bootstrap.lock:
                    bootstrap.rooms.pop(42, None)
                new_receiver = self.receiver(room=42)
                while self.wire:
                    ep, msg = self.wire.popleft()
                    ip, port = ep.removeprefix("tcp://").split(":")
                    self.endpoints[(ip, int(port))]._handle_bootstrap_message(msg)
            finally:
                release.set()
            self.flush()

        self.assertEqual(blocker.poll(), KVPoll.Failed)
        self.assertEqual(delivered, [(220, KVPoll.Failed)])
        self.assertEqual(new_receiver.poll(), KVPoll.Bootstrapping)
        # Stale state write-backs must not affect a reused failed room either.
        new_state = bootstrap.room_state_for(42)
        self.assertIsNotNone(new_state)
        self.assertIsNot(new_state, old_state)
        bootstrap.fail(42, status_code=500)
        bootstrap.mark_failed_notified(42, DECODE, expected_state=old_state)
        self.assertNotIn(DECODE, new_state.failed_notified)
        self.assertFalse(
            bootstrap.record_failed_notify_failure(42, DECODE, expected_state=old_state)
        )
        self.assertEqual(new_state.failed_retry_counts, {})
        del old_receiver

    def test_stalled_send_after_room_check_does_not_fail_reused_room(self):
        """A failure stalled in socket send after the room check cannot fail a reused room."""
        old_receiver = self.receiver(room=42)
        self.flush()

        entered = threading.Event()
        release = threading.Event()
        orig_send = self.prefill.send_kv_status_message

        def stalled_send(**kwargs):
            if kwargs["bootstrap_room"] == 42 and not entered.is_set():
                entered.set()
                release.wait(5)
            return orig_send(**kwargs)

        with patch.object(
            self.prefill, "send_kv_status_message", side_effect=stalled_send
        ):
            try:
                self.prefill.fail_before_sender(42, status_code=400)
                # The worker has already passed is_current_failed_room and is
                # now stalled inside send_kv_status_message for old room 42.
                self.assertTrue(entered.wait(1))
                old_receiver.clear()
                self.wire.clear()
                bootstrap = self.prefill.deferred_bootstrap
                with bootstrap.lock:
                    bootstrap.rooms.pop(42, None)
                new_receiver = self.receiver(room=42)
                while self.wire:
                    ep, msg = self.wire.popleft()
                    ip, port = ep.removeprefix("tcp://").split(":")
                    self.endpoints[(ip, int(port))]._handle_bootstrap_message(msg)
            finally:
                release.set()
            self.flush()

        # The stale 400 frame reached decode with the old receiver generation
        # and must be dropped without failing the new request.
        self.assertEqual(new_receiver.poll(), KVPoll.Bootstrapping)

    def test_decode_generation_check_and_failure_commit_are_atomic(self):
        """Generation check and failure commit hold _status_lock so clear/reuse cannot interleave."""
        old_receiver = self.receiver(room=42)
        self.flush()
        old_gen = old_receiver._bootstrap_wakeup_generation

        entered_commit = threading.Event()
        release_commit = threading.Event()
        cleared = threading.Event()
        orig_failure_lock = self.decode.failure_lock

        class _GatedLock:
            def __enter__(self):
                orig_failure_lock.__enter__()
                entered_commit.set()
                release_commit.wait(5)
                return self

            def __exit__(self, *args):
                return orig_failure_lock.__exit__(*args)

        self.decode.failure_lock = _GatedLock()
        try:
            apply_thread = threading.Thread(
                target=self.decode.apply_prefill_status,
                kwargs=dict(
                    bootstrap_room=42,
                    status=KVPoll.Failed,
                    prefill_rank=0,
                    failure_reason="Prefill bootstrap failed (HTTP 400)",
                    generation=old_gen,
                ),
            )
            apply_thread.start()
            self.assertTrue(entered_commit.wait(1))

            clear_thread = threading.Thread(
                target=lambda: (old_receiver.clear(), cleared.set())
            )
            clear_thread.start()
            # clear() must block on _status_lock until the generation-checked
            # failure commit finishes, preventing an interleaved room reuse.
            self.assertFalse(cleared.wait(0.05))
        finally:
            release_commit.set()
            apply_thread.join(timeout=2)
            clear_thread.join(timeout=2)
            self.decode.failure_lock = orig_failure_lock

        self.assertTrue(cleared.is_set())
        self.assertEqual(old_receiver.conclude_state, KVPoll.Failed)
        # Reusing room 42 after clear() and expiration rejects any stale wakeup.
        self.wire.clear()
        with self.prefill.deferred_bootstrap.lock:
            self.prefill.deferred_bootstrap.rooms.pop(42, None)
        self.decode.failure_records.pop(42, None)
        new_receiver = self.receiver(room=42)
        self.flush()
        self.decode.apply_prefill_status(
            bootstrap_room=42,
            status=KVPoll.Failed,
            prefill_rank=0,
            failure_reason="Prefill bootstrap failed (HTTP 400)",
            generation=old_gen,
        )
        self.assertEqual(new_receiver.poll(), KVPoll.Bootstrapping)
        self.assertNotIn(42, self.decode.failure_records)

    def test_room_expiry_before_enqueue_does_not_fail_reused_room(self):
        """A failure notification whose room expires before enqueue keeps its snapshot and is dropped."""
        self.prefill.fail_before_sender(42, status_code=400)
        old_receiver = self.receiver(room=42)
        self.assertEqual(len(self.wire), 1)
        _, bootstrap_msg = self.wire.popleft()

        orig_enqueue = self.prefill._enqueue_bootstrap_notification
        captured_args = []

        def pause_before_enqueue(*args, **kwargs):
            captured_args.append((args, kwargs))

        self.prefill._enqueue_bootstrap_notification = pause_before_enqueue
        try:
            self.prefill._handle_bootstrap_message(bootstrap_msg)
        finally:
            self.prefill._enqueue_bootstrap_notification = orig_enqueue

        self.assertEqual(len(captured_args), 1)

        # Expire and purge the old unowned failed room before the paused enqueue runs.
        bootstrap = self.prefill.deferred_bootstrap
        with bootstrap.lock:
            bootstrap.rooms[42].expires_at = 0.0
            bootstrap._next_cleanup = 0.0
            bootstrap._room(999)
        self.assertNotIn(42, bootstrap.rooms)

        # Decode clears the old receiver and reuses room 42 for a new request.
        old_receiver.clear()
        self.wire.clear()
        self.decode.failure_records.pop(42, None)
        new_receiver = self.receiver(room=42)
        new_registration = self.wire.popleft()

        # Decode has reused the room, but Prefill has not seen its registration.
        args, kwargs = captured_args[0]
        orig_enqueue(*args, **kwargs)
        self.flush()
        self.assertEqual(new_receiver.poll(), KVPoll.Bootstrapping)
        self.assertNotIn(42, self.decode.failure_records)
        self.wire.append(new_registration)
        self.flush()
        self.assertEqual(new_receiver.poll(), KVPoll.Bootstrapping)

    def test_failed_wakeup_recovery_tracks_receiver_generation(self):
        bootstrap = self.prefill.deferred_bootstrap
        room = 42
        bootstrap.register(room, DECODE, generation=1)
        _, state = bootstrap.fail_with_context(room, status_code=400)
        bootstrap.mark_failed_notified(room, DECODE, generation=1, expected_state=state)
        bootstrap.cancel(room)
        bootstrap.register(room, DECODE, generation=2)

        # A late send result from generation 1 must not consume the new wakeup
        # or its retry budget, even though the failed room object is unchanged.
        bootstrap.mark_failed_notified(room, DECODE, generation=1, expected_state=state)
        self.assertFalse(
            bootstrap.record_failed_notify_failure(
                room, DECODE, generation=1, expected_state=state
            )
        )
        self.assertNotIn(DECODE, state.failed_retry_counts)
        self.assertEqual(bootstrap.pending_failure_endpoints(set(), 1), [DECODE])
        self.assertEqual(
            bootstrap.pending_failures_for(DECODE, 1), ([(room, 400, state, 2)], False)
        )
        bootstrap.mark_failed_notified(room, DECODE, generation=2, expected_state=state)
        self.assertEqual(bootstrap.pending_failures_for(DECODE, 1), ([], False))

    def test_overflow_recovers_new_generation_behind_stale_wakeup(self):
        prefill = self.prefill
        prefill.BOOTSTRAP_NOTIFY_BACKLOG = 1
        prefill.BOOTSTRAP_NOTIFY_DRAIN_SLICE = 1
        bootstrap = prefill.deferred_bootstrap
        blocker_room, room = 100, 42
        bootstrap.register(blocker_room, DECODE, generation=1)
        bootstrap.register(room, DECODE, generation=1)
        entered = threading.Event()
        release = threading.Event()
        sent = []

        def send(*, bootstrap_room, generation, failure_reason, **kwargs):
            if bootstrap_room == blocker_room:
                entered.set()
                release.wait(5)
            sent.append((bootstrap_room, generation, failure_reason))
            return False

        with patch.object(prefill, "send_kv_status_message", side_effect=send):
            try:
                prefill.fail_before_sender(blocker_room, status_code=400)
                self.assertTrue(entered.wait(2))
                prefill.fail_before_sender(room, status_code=400)
                self.assertFalse(
                    prefill._handle_bootstrap_message(
                        [b"ABORT", b"42", b"decode", b"2"]
                    )
                )
                self.assertTrue(
                    prefill._handle_bootstrap_message(
                        prefill.wire_codec.encode(
                            BootstrapWithGeneration(42, "decode", 2, 1, 2),
                            version=WireVersion(1, 2),
                        )
                    )
                )
            finally:
                release.set()
            self.flush()

        self.assertEqual(
            [item for item in sent if item[0] == room and item[1] == 2],
            [(room, 2, "HTTP_STATUS:400:Prefill bootstrap failed")],
        )

    def test_rejected_receiver_abort_preserves_registered_failure_wakeup(self):
        room = 42
        bootstrap = self.prefill.deferred_bootstrap
        bootstrap.register(room, DECODE, generation=1)
        bootstrap.fail(room, status_code=400)

        with patch.object(self.prefill, "send_kv_status_message", return_value=False):
            self.prefill._handle_bootstrap_message(
                [b"BOOTSTRAP", b"42", b"decode", b"4", b"1"]
            )
        self.assertTrue(
            self.prefill._handle_bootstrap_message([b"ABORT", b"42", b"decode", b"4"])
        )
        pending, _ = bootstrap.pending_failures_for(DECODE, limit=1)
        self.assertEqual(
            [(room, code, gen) for room, code, _, gen in pending], [(42, 400, 1)]
        )

    def test_malformed_legacy_abort_cannot_cancel_registered_receiver(self):
        table = self.prefill.deferred_bootstrap
        table.register(42, DECODE)
        for msg in ([b"ABORT", b"42"], [b"ABORT", b"42", b"other", b"bad-port"]):
            self.assertTrue(self.prefill._handle_bootstrap_message(msg))
            self.assertFalse(table.rooms[42].failed)

    def test_rejected_receiver_ack_waits_for_drain_without_aborting_owner(self):
        """One rank admits Decode before the rejection from the other arrives."""
        rejecting = self.manager("prefill", 3)
        rejecting._prefill_unique_rank.return_value = 1
        ranks = [self.prefill, rejecting]
        owner = ("other", 4)
        table = rejecting.deferred_bootstrap
        table.register(42, owner, generation=7)
        rejecting.request_status[42] = KVPoll.WaitingForInput
        rejecting._staging_outstanding[42] = 1

        sender = self.sender(42)
        sender.mark_prefill_complete()
        receiver = self.receiver(42, stages=ranks, prefill_tp=2)
        for rank in ranks:
            _, msg = self.wire.popleft()
            self.assertTrue(rank._handle_bootstrap_message(msg))
        _, ready = self.wire.popleft()
        self.decode._on_decode_inbound(self.decode._parse_decode_inbound(ready))
        self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)
        # Publish destinations to both ranks before the rejection reaches Decode.
        receiver.send_metadata(np.array([17], dtype=np.int32), aux_index=5)
        _, failure = self.wire.popleft()
        for rank in ranks:
            rank._peer_sessions = {DECODE: "session"}
            rank.is_mla_backend = False
            _, transfer = self.wire.popleft()
            rank._on_prefill_inbound(rank._parse_prefill_inbound(transfer))
        self.assertIn("session", self.prefill.transfer_infos[42])
        self.assertNotIn(42, rejecting.transfer_infos)
        self.decode._on_decode_inbound(self.decode._parse_decode_inbound(failure))
        self.assertEqual(receiver.poll(), KVPoll.Failed)
        receiver.ensure_abort_notified()
        for rank in ranks:
            _, msg = self.wire.popleft()
            if not rank._handle_bootstrap_message(msg):
                rank._on_prefill_inbound(rank._parse_prefill_inbound(msg))
        self.assertEqual(rejecting.request_status[42], KVPoll.WaitingForInput)
        self.assertFalse(table.rooms[42].failed)
        self.assertEqual(table.rooms[42].endpoints, [owner])
        _, ack = self.wire.popleft()
        self.decode._on_decode_inbound(self.decode._parse_decode_inbound(ack))
        # Neither a duplicate from rank 0 nor an old rank 1 ACK releases the pages.
        self.decode._on_decode_inbound(self.decode._parse_decode_inbound(ack))
        self.decode.note_abort_ack(42, 1, receiver._abort_generation - 1)
        self.assertFalse(self.decode.is_abort_release_safe(42, 2))
        self.assertFalse(self.wire)

        rejecting._staging_outstanding[42] = 0
        rejecting._maybe_ack_drained_abort(42)
        self.assertEqual(len(self.wire), 1)
        _, ack = self.wire.popleft()
        self.decode._on_decode_inbound(self.decode._parse_decode_inbound(ack))
        self.assertTrue(self.decode.is_abort_release_safe(42, 2))

    def test_nixl_rejected_endpoint_cannot_publish_transfer_info(self):
        from sglang.srt.disaggregation.nixl.conn import NixlKVManager

        manager = NixlKVManager.__new__(NixlKVManager)
        manager.transfer_infos = {}
        manager.deferred_bootstrap = self.prefill.deferred_bootstrap
        manager.deferred_bootstrap.register(42, DECODE)
        manager.deferred_bootstrap.register(42, ("other", 4))
        info = SimpleNamespace(
            room=42,
            endpoint="other",
            dst_port=4,
            agent_name="agent",
            required_dst_info_num=1,
        )
        with patch.object(manager, "_on_transfer_info_ready") as ready:
            manager._on_transfer(info)
            self.assertNotIn(42, manager.transfer_infos)
            ready.assert_not_called()
            info.endpoint, info.dst_port = DECODE
            manager._on_transfer(info)
            ready.assert_called_once_with(42)

    def test_sync_failure_snapshots_all_receiver_generations(self):
        room = 42
        bootstrap = self.prefill.deferred_bootstrap
        second = ("decode", 4)
        bootstrap.register(room, DECODE, fan_in=2, generation=1)
        bootstrap.register(room, second, fan_in=2, generation=1)
        notification = bootstrap.fail(room)
        sent = []

        def send(*, targets, generation, **kwargs):
            sent.append((targets[0], generation))
            if targets == [DECODE]:
                with bootstrap.lock:
                    bootstrap.rooms.pop(room)
                bootstrap.register(room, second, generation=2)
            return False

        with patch.object(self.prefill, "send_kv_status_message", side_effect=send):
            self.prefill._notify_bootstrap(room, notification)
        self.assertEqual(sent, [(DECODE, 1), (second, 1)])

    def test_recovery_scans_skip_decode_canceled_rooms(self):
        """Recovery scans only select endpoints owed a wakeup, skipping Decode-canceled rooms."""
        bootstrap = self.prefill.deferred_bootstrap
        canceled_peer = ("canceled-peer", 9)
        for room in (230, 231, 232):
            bootstrap.register(room, DECODE)
        bootstrap.register(233, canceled_peer)

        bootstrap.cancel(230)
        bootstrap.cancel(231)
        bootstrap.cancel(233)
        bootstrap.fail(232, status_code=400)

        items, has_more = bootstrap.pending_failures_for(DECODE, limit=10)
        self.assertFalse(has_more)
        self.assertEqual([room for room, _, _, _ in items], [232])
        self.assertEqual(
            bootstrap.pending_failure_endpoints(active=set(), limit=10), [DECODE]
        )

        # Once Decode cancels a previously failed room, it is no longer owed a wakeup.
        bootstrap.cancel(232)
        items, has_more = bootstrap.pending_failures_for(DECODE, limit=10)
        self.assertFalse(has_more)
        self.assertEqual(items, [])
        self.assertEqual(
            bootstrap.pending_failure_endpoints(active=set(), limit=10), []
        )

    def test_bootstrap_notify_refill_respects_backlog_cap_under_concurrent_enqueue(
        self,
    ):
        """Refill truncates to remaining capacity and keeps overflow set on concurrent enqueue."""
        receivers = [self.receiver(room=210 + i) for i in range(6)]
        self.flush()

        self.prefill.BOOTSTRAP_NOTIFY_BACKLOG = 2
        self.prefill.BOOTSTRAP_NOTIFY_DRAIN_SLICE = 1
        max_len_seen = 0
        delivered = []
        orig_pending = self.prefill.deferred_bootstrap.pending_failures_for
        injected = False
        orig_send = self.prefill.send_kv_status_message

        def tracking_send(**kwargs):
            nonlocal max_len_seen
            dq = self.prefill._bootstrap_notify_queues.get(DECODE)
            if dq is not None:
                max_len_seen = max(max_len_seen, len(dq))
            delivered.append(kwargs["bootstrap_room"])
            return orig_send(**kwargs)

        def pending_with_concurrent_enqueue(endpoint, limit, **kwargs):
            nonlocal injected
            res = orig_pending(endpoint, limit, **kwargs)
            if not injected:
                injected = True
                # Fill the peer queue while _drain_bootstrap_peer is outside the lock.
                self.prefill.fail_before_sender(214, status_code=400)
                self.prefill.fail_before_sender(215, status_code=400)
            return res

        entered = threading.Event()
        release = threading.Event()

        def gated_send(**kwargs):
            if not entered.is_set():
                entered.set()
                release.wait(5)
            return tracking_send(**kwargs)

        with (
            patch.object(
                self.prefill, "send_kv_status_message", side_effect=gated_send
            ),
            patch.object(
                self.prefill.deferred_bootstrap,
                "pending_failures_for",
                side_effect=pending_with_concurrent_enqueue,
            ),
        ):
            try:
                self.prefill.fail_before_sender(210, status_code=400)
                self.assertTrue(entered.wait(1))
                for room in range(211, 214):
                    self.prefill.fail_before_sender(room, status_code=400)
            finally:
                release.set()
            self.flush()

        self.assertLessEqual(max_len_seen, 2)
        self.assertLess(delivered.index(213), delivered.index(214))
        self.assertLess(delivered.index(213), delivered.index(215))
        for receiver in receivers:
            self.assertEqual(receiver.poll(), KVPoll.Failed)

    def test_bootstrap_peer_rescan_keeps_concurrent_overflow(self):
        self.prefill.BOOTSTRAP_NOTIFY_MAX_WORKERS = 1
        self.prefill.BOOTSTRAP_NOTIFY_MAX_PEERS = 1
        receiver = self.receiver(room=218)
        self.flush()
        bootstrap = self.prefill.deferred_bootstrap
        original_scan = bootstrap.pending_failure_endpoints
        original_send = self.prefill.send_kv_status_message
        injected = False

        def scan(active, limit):
            nonlocal injected
            result = original_scan(active, limit)
            if not injected:
                injected = True
                self.prefill._enqueue_bootstrap_notification(
                    217, ({("new", 3): None}, True)
                )
                self.prefill.fail_before_sender(218)
            return result

        def send(**kwargs):
            if kwargs["targets"] == [DECODE]:
                return original_send(**kwargs)
            return False

        with (
            patch.object(bootstrap, "pending_failure_endpoints", side_effect=scan),
            patch.object(self.prefill, "send_kv_status_message", side_effect=send),
        ):
            self.prefill._bootstrap_notify_peer_overflow = True
            self.prefill._enqueue_bootstrap_notification(
                216, ({("old", 3): None}, True)
            )
            self.flush()

        self.assertEqual(receiver.poll(), KVPoll.Failed)

    def test_bootstrap_notify_yields_worker_for_healthy_peer(self):
        """A busy peer yields its worker after a bounded slice so another peer runs."""
        stalled_peer = ("stalled", 1)
        healthy_peer = ("healthy", 2)
        order = []
        entered = threading.Event()
        release = threading.Event()

        def send(**kwargs):
            peer = kwargs["targets"][0]
            room = kwargs["bootstrap_room"]
            if peer == stalled_peer and room == 300:
                entered.set()
                release.wait(5)
            order.append((peer, room))

        self.prefill.BOOTSTRAP_NOTIFY_MAX_WORKERS = 1
        self.prefill.BOOTSTRAP_NOTIFY_DRAIN_SLICE = 2
        with patch.object(self.prefill, "send_kv_status_message", side_effect=send):
            try:
                self.prefill._enqueue_bootstrap_notification(
                    300, ({stalled_peer: None}, True)
                )
                self.assertTrue(entered.wait(1))
                for room in range(301, 306):
                    self.prefill._enqueue_bootstrap_notification(
                        room, ({stalled_peer: None}, True)
                    )
                self.prefill._enqueue_bootstrap_notification(
                    400, ({healthy_peer: None}, True)
                )
            finally:
                release.set()
            self.flush()

        healthy_idx = order.index((healthy_peer, 400))
        stalled_before_healthy = [
            p for p, _ in order[:healthy_idx] if p == stalled_peer
        ]
        self.assertEqual(len(stalled_before_healthy), 2)
        self.assertEqual(len(order), 7)

    def test_tp_handshake_failure_propagates_status_code_across_ranks(self):
        """When rank 1 receives a 400 wakeup first, rank 0 still aborts with 400."""
        from http import HTTPStatus

        class _Rank0Receiver:
            def failure_exception(self):
                raise KVTransferError(
                    500,
                    "Failed due to an unknown reason from another rank",
                    is_from_another_rank=True,
                )

        req = SimpleNamespace(
            rid="r-tp2",
            bootstrap_room=500,
            time_stats=SimpleNamespace(set_bootstrap_done_time=Mock()),
        )
        decode_req = SimpleNamespace(
            req=req, kv_receiver=_Rank0Receiver(), waiting_for_input=False
        )
        queue_obj = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue_obj.queue = SimpleNamespace(items=lambda: [decode_req])
        queue_obj.pp_size = 1
        queue_obj.tp_rank = 0
        queue_obj.gloo_group = object()
        queue_obj.scheduler = SimpleNamespace(
            metrics_reporter=SimpleNamespace(enable_metrics=False)
        )

        aborted = []

        def fake_prepare_abort(r, msg, status_code=HTTPStatus.INTERNAL_SERVER_ERROR):
            aborted.append((r.rid, status_code))

        with (
            patch(
                "sglang.srt.disaggregation.decode.poll_and_all_reduce",
                return_value=[KVPoll.Failed],
            ),
            patch(
                "sglang.srt.disaggregation.decode.all_reduce_flags",
                side_effect=lambda flags, group, op: [min(flags[0], 400)],
            ) as mock_ar,
            patch(
                "sglang.srt.disaggregation.decode.prepare_abort",
                side_effect=fake_prepare_abort,
            ),
        ):
            queue_obj._update_handshake_waiters()
            with patch(
                "sglang.srt.disaggregation.decode.get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_decode_allocation_policy="early"
                ),
            ) as policy:
                queue_obj._update_handshake_waiters()
                policy.reset_mock()
                with patch(
                    "sglang.srt.disaggregation.decode.poll_and_all_reduce",
                    return_value=[KVPoll.WaitingForInput],
                ):
                    queue_obj._update_handshake_waiters()
                policy.assert_not_called()
                self.assertTrue(decode_req.waiting_for_input)

        mock_ar.assert_called_once()
        self.assertEqual(
            aborted,
            [
                ("r-tp2", HTTPStatus.BAD_REQUEST),
                ("r-tp2", HTTPStatus.INTERNAL_SERVER_ERROR),
            ],
        )

    def test_scheduler_release_host_resources_closes_bootstrap_notify_worker(self):
        """Graceful scheduler teardown discards queued bootstrap notifications."""
        from sglang.srt.managers.scheduler import Scheduler

        sched = Scheduler.__new__(Scheduler)
        sched.request_receiver = Mock()
        sched.uocr_runtime = None
        sched.disagg_prefill_bootstrap_queue = SimpleNamespace(kv_manager=self.prefill)
        sched.hisparse_coordinator = None
        sched.tree_cache = Mock()
        sched.decode_offload_manager = None
        sched.hbm_lender = None
        with (
            patch.object(self.prefill, "close_bootstrap_notify_worker") as mock_close,
            patch("sglang.srt.managers.scheduler.destroy_global_experts_capturer"),
            patch("sglang.srt.managers.scheduler.destroy_global_indexer_capturer"),
            patch("sglang.srt.managers.scheduler.rank_consensus_checker.shutdown"),
        ):
            sched.release_host_resources()
        mock_close.assert_called_once_with()

    def test_encoder_abort_without_prompt_ids_supports_time_stats(self):
        """An encoder failure before tokenization still produces terminal statistics."""
        from sglang.srt.disaggregation.encoder.receiver import MMReceiverHTTP
        from sglang.srt.managers.incremental_detokenize import build_detokenize_header
        from sglang.srt.managers.io_struct import TokenizedGenerateReqInput
        from sglang.srt.managers.scheduler_components.output_streamer import (
            SchedulerOutputStreamer,
        )

        receiver = MMReceiverHTTP.__new__(MMReceiverHTTP)
        receiver.scheduler = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_eos_token_id=set(), token_id_vocab_size=100
            ),
            disaggregation_mode=DisaggregationMode.PREFILL,
            metrics_reporter=SimpleNamespace(enable_metrics=False),
            tokenizer=None,
            dllm_config=None,
        )
        recv_req = TokenizedGenerateReqInput(
            rid="encoder-abort",
            input_text=None,
            input_ids=None,
            input_embeds=None,
            mm_inputs=None,
            token_type_ids=None,
            sampling_params=SamplingParams(max_new_tokens=1),
            return_logprob=False,
            logprob_start_len=-1,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
        )
        req = receiver.create_req(recv_req)
        self.assertEqual(list(req.origin_input_ids), [])
        req.log_time_stats()
        self.assertTrue(req.has_log_time_stats)
        build_detokenize_header(req)
        streamer = SimpleNamespace(
            get_cached_tokens_details=lambda _req: None,
            spec_algorithm=SimpleNamespace(is_none=lambda: True),
            is_generation=True,
        )
        self.assertEqual(
            SchedulerOutputStreamer.build_request_stats(streamer, req).prompt_tokens, 0
        )

    def test_room_registration_conflict_rejects_second_receiver_only(self):
        first = self.receiver(room=200)
        second_mgr = self.manager("decode", 4)
        self.endpoints[("decode", 4)] = second_mgr
        conflict = self.receiver(room=200, decode=second_mgr)
        self.flush()
        self.assertEqual(first.poll(), KVPoll.Bootstrapping)
        self.assertEqual(conflict.poll(), KVPoll.Failed)

    def test_mm_receiver_waiting_list_removes_request_by_rid_on_completion_and_failure(
        self,
    ):
        import time

        from sglang.srt.disaggregation.encoder.receiver import (
            MMReceiverHTTP,
            WaitingMMRequestStatus,
        )

        receiver = MMReceiverHTTP.__new__(MMReceiverHTTP)
        receiver.encoder_transfer_backend = "zmq_to_scheduler"
        receiver.embedding_pool = None
        receiver.registration_runner = None
        receiver.recv_timeout = 60.0
        receiver.tp_group = SimpleNamespace(cpu_group=None)
        receiver._drain_scheduler_embeddings = lambda: None
        receiver._sync_fail_info_across_tp = lambda _w: None
        receiver.create_req = lambda req: req

        def _make_waiter(rid, status):
            return SimpleNamespace(
                rid=rid,
                recv_req=SimpleNamespace(rid=rid),
                status=status,
                start_time=time.time(),
                error_msg="encoder failed"
                if status == WaitingMMRequestStatus.FAIL
                else None,
                error_code=400 if status == WaitingMMRequestStatus.FAIL else None,
                _try_recv_mm_data=lambda: None,
                release_resources=lambda: None,
                close_recv_socket=lambda: None,
            )

        w_pending = _make_waiter("rid-pending", WaitingMMRequestStatus.PENDING)
        w_ok = _make_waiter("rid-ok", WaitingMMRequestStatus.SUCCESS)
        w_fail = _make_waiter("rid-fail", WaitingMMRequestStatus.FAIL)
        receiver.waiting_list = [w_pending, w_ok, w_fail]
        receiver.waiting_by_rid = {w.rid: w for w in receiver.waiting_list}

        with patch("torch.distributed.all_reduce", return_value=None):
            new_recv_reqs, abort_reqs = MMReceiverHTTP.process_waiting_requests(
                receiver, []
            )

        self.assertEqual([r.rid for r in new_recv_reqs], ["rid-ok"])
        self.assertEqual([r.rid for r, _, _ in abort_reqs], ["rid-fail"])
        remaining_rids = [w.rid for w in receiver.waiting_list]
        self.assertEqual(remaining_rids, ["rid-pending"])
        self.assertEqual(list(receiver.waiting_by_rid.keys()), ["rid-pending"])

    def test_decode_ranks_pulling_one_prefill_rank_all_admit(self):
        """Decode DCP ranks sharing a prefill rank all hear the room's readiness."""
        second = self.manager("decode", 3)
        self.endpoints[("decode", 3)] = second
        sender = self.sender()
        receivers = [
            self.receiver(decode=mgr, fan_in=2) for mgr in (self.decode, second)
        ]
        self.flush()
        sender.mark_prefill_complete()
        self.flush()
        for receiver in receivers:
            self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)

    def test_shared_receive_wrapper_preserves_native_abort_and_metadata(self):
        sender = self.sender()
        bootstrap = [b"BOOTSTRAP", b"1", b"decode", b"2"]
        abort = [b"ABORT", b"1", b"decode", b"2"]
        metadata = [b"1", b"decode", b"2", b"session", b"indices"]
        sock = Mock(recv_multipart=Mock(side_effect=[bootstrap, abort, metadata]))
        recv = self.prefill._make_worker_recv(sock)
        self.assertIsNone(recv())
        self.assertEqual(recv(), abort)
        self.assertEqual(sender.poll(), KVPoll.Failed)
        self.assertEqual(recv(), metadata)

    def test_repeated_transfers_reuse_room_after_success_cleanup(self):
        retired = []
        for receiver_first in (True, False, True):
            with self.subTest(receiver_first=receiver_first, iteration=len(retired)):
                if receiver_first:
                    receiver = self.receiver()
                    self.flush()
                    sender = self.sender()
                else:
                    sender, receiver = self.sender(), self.receiver()
                    self.flush()
                self.assertEqual(receiver.poll(), KVPoll.Bootstrapping)
                for old_sender, old_receiver in retired:
                    old_sender.clear()
                    old_sender.abort()
                    old_receiver.clear()
                    self.decode._fail_prefill_recompute(old_receiver, "late HTTP error")
                self.assertEqual(sender.poll(), KVPoll.Bootstrapping)
                self.assertNotIn(1, self.decode.failure_records)
                sender.mark_prefill_complete()
                self.flush()
                self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)
                # Duplicate control registration must not enqueue another ready
                # message that could outlive the transfer's completion.
                self.prefill._handle_bootstrap_message(
                    [b"BOOTSTRAP", b"1", b"decode", b"2"]
                )
                self.assertEqual(list(self.wire), [])
                self.prefill.conclude_transfer(
                    bootstrap_room=1, status=KVPoll.Success, targets=[DECODE]
                )
                self.flush()
                # The transfer worker's Success reaches decode before release.
                self.assertEqual(receiver.poll(), KVPoll.Success)
                self.assertEqual(sender.poll(), KVPoll.Success)
                sender.clear()
                receiver.clear()
                self.assertNotIn(1, self.prefill.deferred_bootstrap.rooms)
                self.assertNotIn(1, self.prefill.request_status)
                self.assertEqual(list(self.wire), [])
                retired.append((sender, receiver))

    def test_sender_abort_fails_decoder_before_metadata(self):
        sender, receiver = self.sender(), self.receiver()
        self.flush()
        sender.abort()
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.Failed)
        sender.clear()
        self.assertIsNone(self.prefill.deferred_bootstrap.rooms[1].owner)

    def test_fake_warmup_sender_never_registers_deferred_bootstrap(self):
        sender = FakeKVSender(self.prefill, "fake:0", 0)
        sender.init(0)
        sender.mark_prefill_complete()
        self.assertEqual(sender.poll(), KVPoll.WaitingForInput)
        sender.send([])
        self.assertEqual(sender.poll(), KVPoll.Success)
        self.assertEqual(self.prefill.deferred_bootstrap.rooms, {})
        self.assertEqual(list(self.wire), [])

    def test_mismatched_peer_fails_request_before_destination_registration(self):
        receiver = self.receiver()
        self.decode.prefill_info_table = {
            receiver.bootstrap_addr: PrefillServerInfo(
                attn_tp_size=1,
                attn_cp_size=1,
                dp_size=1,
                pp_size=1,
                page_size=1,
                kv_cache_dtype=None,
                follow_bootstrap_room=True,
                decode_allocation_policy="early",
            )
        }
        with patch.object(receiver, "_setup_bootstrap_infos") as setup:
            CommonKVReceiver.init(receiver, 0)
        self.assertEqual(receiver.conclude_state, KVPoll.Failed)
        self.assertIn("policy mismatch", self.decode.failure_records[1])
        setup.assert_not_called()

    def test_peer_with_dummy_prefill_ranks_fails_request(self):
        """An MLA prefill wider than decode has dummy ranks that never report Success."""
        receiver = self.receiver()
        info = self.decode.prefill_info_table[receiver.bootstrap_addr]
        info.attn_tp_size, info.target_tp_ranks = 2, [0, 1]
        with patch.object(receiver, "_setup_bootstrap_infos") as setup:
            CommonKVReceiver.init(receiver, 0)
        self.assertEqual(receiver.conclude_state, KVPoll.Failed)
        self.assertIn(
            "at least the prefill attention TP", self.decode.failure_records[1]
        )
        setup.assert_not_called()

    def test_scheduler_does_not_reserve_request_rows_for_unready_prefill(self):
        sender, receiver = self.sender(), self.receiver()
        req = FakeReq(
            rid="req",
            bootstrap_room=1,
            finished_reason=None,
            return_logprob=False,
            time_stats=MagicMock(),
        )
        entry = DecodeRequest(req=req, kv_receiver=receiver)
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue.queue = decode_queue(ListKind.PD_PREALLOC, [entry])
        queue.transfer_queue = SimpleNamespace(
            queue=decode_queue(ListKind.PD_RECEIVING)
        )
        queue._num_published_destinations = 0
        queue.pp_size, queue.tp_rank = 1, 0
        queue.gloo_group = object()
        queue._resolve_pending_reqs = Mock()
        queue._uses_swa_tail_prealloc = Mock(return_value=False)
        queue.token_to_kv_pool_allocator = SimpleNamespace(
            pools_share_memory=False, window_pool_names=lambda: ()
        )
        queue._admission_budget = Mock()
        queue._hicache_pending_restore_tokens = Mock(return_value=0)
        queue.scheduler = SimpleNamespace(
            running_batch=SimpleNamespace(reqs=[]),
            enable_priority_scheduling=False,
            enable_hisparse=False,
            enable_lora=False,
            metrics_reporter=SimpleNamespace(enable_metrics=False),
        )
        queue.req_to_metadata_buffer_idx_allocator = SimpleNamespace(
            available_size=Mock(return_value=1)
        )
        queue.req_to_token_pool = SimpleNamespace(available_size=Mock(return_value=0))
        with patch(
            "sglang.srt.disaggregation.decode.poll_and_all_reduce",
            side_effect=lambda receivers, group: [r.poll() for r in receivers],
        ):
            self.assertEqual(
                queue.move_preallocated(queue.transfer_queue.queue), ([], [])
            )
            self.flush()
            self.assertFalse(entry.waiting_for_input)
            queue.req_to_metadata_buffer_idx_allocator.available_size.assert_not_called()
            queue.req_to_token_pool.available_size.assert_not_called()
            sender.mark_prefill_complete()
            self.flush()
            self.assertEqual(
                queue.move_preallocated(queue.transfer_queue.queue), ([], [])
            )
        self.assertTrue(entry.waiting_for_input)
        queue.req_to_metadata_buffer_idx_allocator.available_size.assert_called_once()
        queue.req_to_token_pool.available_size.assert_called_once()
        self.assertEqual(list(queue.queue.items()), [entry])

    def test_exhausted_optimistic_attempt_follows_allocation_policy(self):
        override = get_context().override_server_args(
            optimistic_prefill_attempts=1,
            disaggregation_decode_allocation_policy="prefill_complete",
        )
        override.install()
        self.addCleanup(override.restore)
        req = FakeReq(
            rid="retry",
            cache_request_handle=CacheRequestHandle(rid="retry", attempt_id=0),
            prefill_attempt_count=1,
            output_ids=[42],
            grammar=None,
            return_logprob=False,
            return_sampling_mask=False,
            skip_radix_cache_insert=False,
            kv=SimpleNamespace(cache_protected_len=16),
            full_untruncated_fill_ids=list(range(32)),
            _compute_max_prefix_len=Mock(return_value=31),
            storage_prefetch_retry_attempts=3,
            storage_prefetch_last_match_len=8,
            metadata_buffer_index=0,
            reset_for_retract=Mock(),
            advance_cache_request_handle=Mock(),
            time_stats=MagicMock(),
        )
        scheduler = SimpleNamespace(
            tree_cache=Mock(supports_mamba=Mock(return_value=False)),
            prefill_launched_reqs=KeyedReqList(ListKind.PREFILL_LAUNCHED),
            waiting_queue=IndexedReqList(ListKind.WAITING),
            disagg_prefill_bootstrap_queue=SimpleNamespace(
                queue=IndexedReqList(ListKind.PD_BOOTSTRAP)
            ),
            metrics_reporter=SimpleNamespace(enable_metrics=False),
            processed_tokens_counter=0,
            req_to_metadata_buffer_idx_allocator=Mock(),
        )
        launched = scheduler.prefill_launched_reqs
        with (
            patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache"),
            patch("sglang.srt.disaggregation.prefill.release_kv_cache"),
        ):
            move([req], launched)
            SchedulerDisaggregationPrefillMixin.optimistic_release_and_requeue(
                scheduler, req
            )
            self.assertEqual(list(scheduler.waiting_queue), [req])
            self.assertEqual(list(launched), [])
            self.assertEqual(list(scheduler.disagg_prefill_bootstrap_queue.queue), [])
            self.assertEqual(req.prefill_attempt_count, 2)
            self.assertEqual(list(req.output_ids), [])
            self.assertTrue(req.pending_bootstrap)
            self.assertEqual(req.storage_prefetch_retry_attempts, 0)
            self.assertEqual(req.storage_prefetch_last_match_len, 16)
            scheduler.req_to_metadata_buffer_idx_allocator.free.assert_not_called()

            with get_context().override_server_args(
                disaggregation_decode_allocation_policy="early"
            ):
                move([req], launched)
                SchedulerDisaggregationPrefillMixin.optimistic_release_and_requeue(
                    scheduler, req
                )
            self.assertEqual(list(scheduler.waiting_queue), [])
            self.assertEqual(list(launched), [])
            self.assertEqual(
                list(scheduler.disagg_prefill_bootstrap_queue.queue), [req]
            )
            self.assertEqual(req.metadata_buffer_index, -1)
            scheduler.req_to_metadata_buffer_idx_allocator.free.assert_called_once_with(
                0
            )

    def test_requeued_optimistic_request_keeps_multimodal_inputs(self):
        """A yielded optimistic prefill is retried, so it must keep its media.

        The requeue used to go through the scheduler's abort release, which
        also drops the request's multimodal inputs. The retry then prefilled
        image placeholder ids with no image features to embed and crashed in
        the embedding lookup. The requeue must still finish the cache attempt.
        """
        override = get_context().override_server_args(optimistic_prefill_attempts=3)
        override.install()
        self.addCleanup(override.restore)

        class _Req:
            owner_list = None
            release_mm_inputs_on_abort = Req.release_mm_inputs_on_abort
            kv_sent_on_transfer_info = False

        req = _Req()
        req.rid = "retry-mm"
        req.cache_request_handle = CacheRequestHandle(rid="retry-mm", attempt_id=0)
        req.session = None
        req.multimodal_inputs = Mock()
        req.prefill_attempt_count = 0
        req.output_ids = [42]
        req.grammar = None
        req.return_logprob = False
        req.return_sampling_mask = False
        req.skip_radix_cache_insert = False
        req.kv = SimpleNamespace(cache_protected_len=16)
        req.full_untruncated_fill_ids = list(range(32))
        req._compute_max_prefix_len = Mock(return_value=31)
        req.storage_prefetch_retry_attempts = 0
        req.storage_prefetch_last_match_len = None
        req.reset_for_retract = Mock()
        req.advance_cache_request_handle = Mock()
        req.time_stats = MagicMock()
        scheduler = SimpleNamespace(
            tree_cache=Mock(supports_mamba=Mock(return_value=False)),
            prefill_launched_reqs=KeyedReqList(ListKind.PREFILL_LAUNCHED),
            waiting_queue=IndexedReqList(ListKind.WAITING),
            disagg_prefill_bootstrap_queue=SimpleNamespace(queue=[]),
            metrics_reporter=SimpleNamespace(enable_metrics=False),
            processed_tokens_counter=0,
        )
        move([req], scheduler.prefill_launched_reqs)
        with (
            patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache"),
            patch("sglang.srt.disaggregation.prefill.release_kv_cache"),
        ):
            SchedulerDisaggregationPrefillMixin.optimistic_release_and_requeue(
                scheduler, req
            )

        self.assertEqual(list(scheduler.waiting_queue), [req])
        self.assertIsNotNone(req.multimodal_inputs)
        req.multimodal_inputs.release_features.assert_not_called()
        scheduler.tree_cache.finish.assert_called_once_with(
            req.cache_request_handle, CacheRequestOutcome.ABORT
        )

    def test_chunked_prefill_does_not_yield_for_decode_admission(self):
        for policy in ("early", "prefill_complete"):
            for inflight_steps in (0, 1):
                with self.subTest(policy=policy, inflight_steps=inflight_steps):
                    override = get_context().override_server_args(
                        disaggregation_decode_allocation_policy=policy
                    )
                    override.install()
                    try:
                        req = Mock(
                            owner_list=None,
                            finished_reason=None,
                            to_finish=None,
                            prefix_len=0,
                            extend_end=64,
                            inflight_steps=inflight_steps,
                        )
                        scheduler = _ChunkedSlot(
                            chunked_reqs=IndexedReqList(ListKind.CHUNKED),
                            tree_cache=Mock(),
                            check_bootstrap=Mock(return_value=False),
                            has_bootstrapped_waiting_req=Mock(return_value=True),
                            optimistic_release_and_requeue=Mock(),
                            prefill_launched_reqs=KeyedReqList(
                                ListKind.PREFILL_LAUNCHED
                            ),
                        )
                        move([req], scheduler.chunked_reqs)
                        scheduler.checkpoint_disagg_prefill = MethodType(
                            SchedulerDisaggregationPrefillMixin.checkpoint_disagg_prefill,
                            scheduler,
                        )
                        running = SimpleNamespace(batch_is_full=True)
                        with patch(
                            "sglang.srt.disaggregation.prefill.checkpoint_kv_cache"
                        ):
                            SchedulerDisaggregationPrefillMixin.process_prefill_chunk(
                                scheduler, None, running
                            )
                        if policy == "prefill_complete":
                            self.assertIs(scheduler.chunked_req, req)
                            self.assertFalse(running.batch_is_full)
                            scheduler.optimistic_release_and_requeue.assert_not_called()
                        else:
                            self.assertIsNone(scheduler.chunked_req)
                            # With a step in flight, it is requeued once processed.
                            launched = scheduler.prefill_launched_reqs
                            self.assertEqual(
                                scheduler.optimistic_release_and_requeue.call_args_list,
                                [] if inflight_steps else [call(req)],
                            )
                            self.assertEqual(list(launched), [req])
                    finally:
                        override.restore()

    def inflight_scheduler(self, reqs):
        scheduler = SchedulerDisaggregationPrefillMixin()
        scheduler._pp_pd_local_result_on = False
        scheduler.disaggregation_mode = DisaggregationMode.PREFILL
        scheduler.transfer_backend = TransferBackend.MOONCAKE
        scheduler.tree_cache = Mock()
        scheduler.scheduler_stage_metrics = None
        scheduler.disagg_prefill_transfer_queue = IndexedReqList(ListKind.PD_SENDING)
        move(reqs, scheduler.disagg_prefill_transfer_queue)
        scheduler.attn_cp_cpu_group = scheduler.attn_tp_cpu_group = object()
        scheduler.output_streamer = Mock()
        scheduler.send_kv = Mock()
        enter_scope(
            self,
            # Single rank: the TP/CP reduction is the identity.
            patch(
                "sglang.srt.disaggregation.utils._all_reduce_polls",
                side_effect=lambda polls, group: polls,
            ),
        )
        enter_scope(
            self, patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache")
        )
        return scheduler

    def test_completed_prefill_parks_until_normal_pointer_handshake(self):
        sender, receiver = self.sender(), self.receiver()
        self.flush()
        sender.mark_prefill_complete()
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)
        # Decode may reserve KV now, but prefill still has no destination indices.
        self.assertEqual(sender.poll(), KVPoll.Bootstrapping)
        req = FakeReq(
            rid="parked",
            disagg_kv_sender=sender,
            pending_bootstrap=True,
            prefill_attempt_count=1,
            skip_radix_cache_insert=False,
            kv=SimpleNamespace(),
        )
        scheduler = self.inflight_scheduler([req])
        scheduler.req_to_token_pool = SimpleNamespace(available_size=lambda: 0)
        scheduler.waiting_queue = [Mock()]

        def finalize(r):
            r.pending_bootstrap = False
            return True

        scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(
            finalize_bootstrap=Mock(side_effect=finalize)
        )
        self.assertEqual(scheduler.process_disagg_prefill_transfer_queue(), [])
        self.assertEqual(list(scheduler.disagg_prefill_transfer_queue), [req])
        scheduler.send_kv.assert_not_called()
        # This is the existing metadata-received transition, not readiness.
        self.prefill.update_status(1, KVPoll.WaitingForInput)
        self.assertEqual(scheduler.process_disagg_prefill_transfer_queue(), [])
        scheduler.send_kv.assert_called_once_with(req)
        self.assertFalse(req.pending_bootstrap)

    def receive_on_bootstrap_thread(self, mgr, msg):
        """Run ``mgr``'s bootstrap thread over one message, then stop it."""

        def recv_multipart():
            mgr._stopped = True
            return msg

        mgr.server_socket = SimpleNamespace(recv_multipart=recv_multipart)
        mgr._stopped = False
        mgr._worker_threads = []
        mgr.is_mla_backend = False
        mgr.start_prefill_thread()
        mgr._worker_threads[0].join(5)
        self.assertFalse(mgr._worker_threads[0].is_alive())

    def transfer_queue_puts(self, mgr):
        """Each chunk queued for ``mgr``'s transfer worker, with its thread."""
        puts = []
        mgr.disaggregation_mode = DisaggregationMode.PREFILL
        mgr.enable_all_cp_ranks_for_transfer = False
        mgr.transfer_queues = [
            SimpleNamespace(
                put=lambda chunk: puts.append((chunk, threading.current_thread()))
            )
        ]
        return puts

    def scheduler_with_parked_req(self, sender):
        """A parked request and the scheduler that builds its last send."""
        req = FakeReq(
            rid="parked",
            disagg_kv_sender=sender,
            pending_bootstrap=True,
            return_routed_experts=False,
            finished_reason=None,
            bootstrap_host=FAKE_BOOTSTRAP_HOST,
            finish_outside_step=Mock(),
            return_logprob=False,
            origin_input_ids=[1, 2],
            metadata_buffer_index=0,
            time_stats=Mock(),
        )
        scheduler = self.inflight_scheduler([req])
        bootstrap_queue = PrefillBootstrapQueue.__new__(PrefillBootstrapQueue)
        bootstrap_queue.scheduler = SimpleNamespace(
            token_to_kv_pool_allocator=SimpleNamespace(page_size=1)
        )
        scheduler.disagg_prefill_bootstrap_queue = bootstrap_queue
        scheduler.send_kv = Mock(
            side_effect=lambda r: r.disagg_kv_sender.send(
                np.arange(len(r.origin_input_ids), dtype=np.int32)
            )
        )
        return scheduler, req

    def test_send_on_transfer_info_is_queued_on_the_bootstrap_thread(self):
        sender, receiver = self.sender(), self.receiver()
        self.flush()
        puts = self.transfer_queue_puts(self.prefill)
        scheduler, req = self.scheduler_with_parked_req(sender)
        scheduler.send_kv_on_transfer_info(req)
        sender.mark_prefill_complete()
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)
        self.assertEqual(puts, [])
        self.assertEqual(scheduler.process_disagg_prefill_transfer_queue(), [])
        self.assertTrue(req.pending_bootstrap)

        self.receive_on_bootstrap_thread(self.prefill, TRANSFER_INFO)
        [(chunk, thread)] = puts
        self.assertTrue(chunk.is_last_chunk)
        self.assertIsNot(thread, threading.current_thread())
        self.assertEqual(self.prefill.send_counts(1), (1, 0))

        # The step boundary only finishes the bootstrap; it sends nothing.
        self.assertEqual(scheduler.process_disagg_prefill_transfer_queue(), [])
        self.assertFalse(req.pending_bootstrap)
        req.time_stats.set_bootstrap_done_time.assert_called_once_with()
        scheduler.send_kv.assert_called_once_with(req)
        self.assertEqual(len(puts), 1)

    def test_parked_prefill_reclaims_only_one_slot(self):
        reqs = [Req(str(i), "", [1], SamplingParams()) for i in range(2)]
        for i, req in enumerate(reqs):
            req.pending_bootstrap = True
            req.disagg_kv_sender = self.sender(room=i + 1)
        scheduler = self.inflight_scheduler(reqs)
        scheduler.prefill_admission_no_token = False
        pool = scheduler.req_to_token_pool = ReqToTokenPool(2, 2, "cpu", False)
        pool.alloc(reqs)
        waiting = scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
        scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(queue=[])
        # The requeue frees the request's slot and moves it to the waiting queue.
        scheduler.optimistic_release_and_requeue = Mock(
            side_effect=lambda req: (pool.free(req), move([req], waiting, at=0))
        )
        with get_context().override_server_args(
            disaggregation_decode_allocation_policy="early"
        ):
            scheduler.process_disagg_prefill_transfer_queue()
            self.assertEqual(list(scheduler.disagg_prefill_transfer_queue), reqs)

            move([FakeReq(rid="waiting")], waiting)
            scheduler.process_disagg_prefill_transfer_queue()
            self.assertEqual(list(scheduler.disagg_prefill_transfer_queue), reqs[1:])
            self.assertEqual(pool.available_size(), 1)

            scheduler.process_disagg_prefill_transfer_queue()
            scheduler.optimistic_release_and_requeue.assert_called_once_with(reqs[0])

    def mm_req(self, rid, *, sent, session=None):
        req = Req(rid, "", [1], SamplingParams())
        req.session = session
        req.multimodal_inputs = Mock()
        req.bootstrap_host = FAKE_BOOTSTRAP_HOST
        req.time_stats = Mock()
        req.disagg_kv_sender = FakeKVSender(self.prefill, "fake:0", 0)
        if sent:
            req.disagg_kv_sender.send([])
        return req

    def drain_transfer_queue(self, scheduler):
        scheduler.request_retirer = release_only_retirer(scheduler.tree_cache)
        scheduler.req_to_metadata_buffer_idx_allocator = Mock()
        scheduler._release_mm_inputs = MethodType(
            Scheduler._release_mm_inputs, scheduler
        )
        return scheduler.process_disagg_prefill_transfer_queue()

    def test_concluded_transfers_are_sent_before_their_release(self):
        log = []
        done = self.mm_req("done", sent=True)
        failed = self.mm_req("failed", sent=False)
        failed.disagg_kv_sender = Mock(
            poll=Mock(return_value=KVPoll.Failed),
            failed_by_requested_abort=Mock(return_value=False),
        )
        failed.multimodal_inputs = None
        done.disagg_kv_sender.clear = Mock(side_effect=lambda: log.append("clear"))
        scheduler = self.inflight_scheduler([done, failed])
        scheduler.metrics_reporter = SimpleNamespace(enable_metrics=False)
        scheduler.output_streamer.stream_output.side_effect = lambda reqs, *args: (
            log.append(("send", [req.rid for req in reqs]))
        )
        release = RequestRetirer.release
        enter_scope(
            self,
            patch.object(
                RequestRetirer,
                "release",
                autospec=True,
                side_effect=lambda retirer, req, *, checkpoint: (
                    log.append(("release", req.rid, checkpoint)),
                    release(retirer, req, checkpoint=checkpoint),
                ),
            ),
        )

        with get_parallel().override(tp_rank=0):
            drained = self.drain_transfer_queue(scheduler)

        self.assertEqual(drained, [done, failed])
        self.assertEqual(
            log,
            [
                ("send", ["done", "failed"]),
                ("release", "done", True),
                "clear",
                ("release", "failed", False),
            ],
        )
        self.assertEqual(list(scheduler.disagg_prefill_transfer_queue), [])

    def test_pp_prefill_room_succeeds_only_after_every_stage(self):
        stages = self.pp_stages(2)
        senders = [MooncakeKVSender(mgr, "prefill:8998", 1) for mgr in stages]
        receiver = self.receiver(stages=stages)
        self.flush()
        # Stage 0 finishes the last chunk first; its readiness alone admits the room.
        senders[0].mark_prefill_complete()
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)
        stages[0].conclude_transfer(
            bootstrap_room=1, status=KVPoll.Success, targets=[DECODE]
        )
        senders[0].clear()
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)
        # The last stage's readiness can trail stage 0's Success, never its own.
        senders[1].mark_prefill_complete()
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)
        stages[1].conclude_transfer(
            bootstrap_room=1, status=KVPoll.Success, targets=[DECODE]
        )
        senders[1].clear()
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.Success)

    def mock_pp_sync(self):
        """Every stage's PP poll sync returns PP0's last payload; self.pp_syncs
        records the syncing ranks."""
        polls_from_stage0 = []
        self.pp_syncs = []

        def sync_polls(polls, pp_group, pp_rank, pp_size, send_window, p2p_tag):
            self.pp_syncs.append(pp_rank)
            if pp_rank == 0:
                polls_from_stage0.append(polls)
            return polls_from_stage0[-1]

        enter_scope(
            self,
            patch(
                "sglang.srt.disaggregation.utils.pp_sync_polls", side_effect=sync_polls
            ),
        )
        enter_scope(
            self,
            patch(
                "sglang.srt.disaggregation.utils._all_reduce_polls",
                side_effect=lambda polls, group: polls,
            ),
        )

    def pp_parked_schedulers(self, senders, queued_senders=None, waiting=False):
        """One scheduler per PP stage, each holding the same pending request,
        parked or, if ``waiting``, in the waiting queue, and, if given, the same
        request in the bootstrap queue."""
        self.mock_pp_sync()

        def finalize(req):
            req.pending_bootstrap = False
            return True

        schedulers = []
        for pp_rank, sender in enumerate(senders):
            req = FakeReq(
                rid="pending",
                disagg_kv_sender=sender,
                pending_bootstrap=True,
                to_finish=None,
                finished_reason=None,
                kv=SimpleNamespace(cache_protected_len=0),
            )
            scheduler = self.inflight_scheduler([] if waiting else [req])
            scheduler.pp_group = None
            scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
            if waiting:
                move([req], scheduler.waiting_queue)
            # Like the real handler, whose retirer takes it out of its list.
            scheduler.handle_bootstrap_failure = Mock(
                side_effect=leaving_retirer().release
            )
            queue = PrefillBootstrapQueue.__new__(PrefillBootstrapQueue)
            queue.queue = IndexedReqList(ListKind.PD_BOOTSTRAP)
            if queued_senders is not None:
                move(
                    [
                        FakeReq(
                            rid="queued",
                            disagg_kv_sender=queued_senders[pp_rank],
                            pending_bootstrap=True,
                            to_finish=None,
                            finished_reason=None,
                            prefill_attempt_count=0,
                            is_retracted=False,
                            metadata_buffer_index=0,
                            time_stats=MagicMock(),
                        )
                    ],
                    queue.queue,
                )
            queue.pp_rank, queue.pp_size = pp_rank, len(senders)
            queue.pp_poll_send_window = PPSyncSendWindow(rounds=len(senders))
            queue.room_waiters = IndexedReqList(ListKind.PD_ROOM_WAITERS)
            scheduler.processed_tokens_counter = 0
            queue.scheduler = scheduler
            queue.scheduler_stage_metrics = None
            queue.finalize_bootstrap = Mock(side_effect=finalize)
            scheduler.disagg_prefill_bootstrap_queue = queue
            schedulers.append(scheduler)
        return schedulers

    def pp_step(self, schedulers):
        """One PP loop iteration's bootstrap step, in PP rank order."""
        syncs = []
        for scheduler in schedulers:
            self.pp_syncs.clear()
            SchedulerPPMixin.process_bootstrapped_queue(scheduler)
            syncs.append(len(self.pp_syncs))
        # Later stages consume PP0's syncs in order, so every stage must sync as
        # often as PP0; pp_poll_send_window is sized for at most once.
        self.assertIn(syncs, ([0] * len(schedulers), [1] * len(schedulers)))

    def test_pp_stages_finalize_parked_prefill_on_consensus_only(self):
        """Finalizing re-checkpoints the radix cache, so a stage acting on its own
        poll would schedule against a different cache than the other stages."""
        stages = self.pp_stages(2)
        senders = [MooncakeKVSender(mgr, "prefill:8998", 1) for mgr in stages]
        queued = [MooncakeKVSender(mgr, "prefill:8998", 2) for mgr in stages]
        schedulers = self.pp_parked_schedulers(senders, queued_senders=queued)
        reqs = [scheduler.disagg_prefill_transfer_queue[0] for scheduler in schedulers]
        # Decode destinations reach the last stage first.
        stages[1].update_status(1, KVPoll.WaitingForInput)
        self.wait_until(
            lambda: (
                stages[0].request_status.collect(1)
                == [KVPoll.Bootstrapping, KVPoll.WaitingForInput]
            )
        )
        self.pp_step(schedulers)
        for scheduler, req in zip(schedulers, reqs):
            scheduler.send_kv.assert_not_called()
            self.assertTrue(req.pending_bootstrap)
            # The queued request is admitted on the same shared poll.
            self.assertEqual([r.rid for r in scheduler.waiting_queue], ["queued"])
            self.assertEqual(list(scheduler.disagg_prefill_bootstrap_queue.queue), [])
        stages[0].update_status(1, KVPoll.WaitingForInput)
        self.wait_until(
            lambda: (
                stages[0].request_status.collect(1)
                == [KVPoll.WaitingForInput, KVPoll.WaitingForInput]
            )
        )
        self.pp_step(schedulers)
        for scheduler, req in zip(schedulers, reqs):
            scheduler.send_kv.assert_called_once_with(req)
            self.assertFalse(req.pending_bootstrap)
            self.assertEqual(list(scheduler.disagg_prefill_transfer_queue), [req])

    def test_pp_stage_local_bootstrap_failure_drops_parked_prefill_everywhere(self):
        stages = self.pp_stages(2)
        senders = [MooncakeKVSender(mgr, "prefill:8998", 1) for mgr in stages]
        schedulers = self.pp_parked_schedulers(senders)
        reqs = [scheduler.disagg_prefill_transfer_queue[0] for scheduler in schedulers]
        # Decode's cancellation reached the last stage only.
        senders[1].abort()
        self.wait_until(lambda: stages[0].request_status.collect(1)[1] == KVPoll.Failed)
        self.pp_step(schedulers)
        for scheduler, req in zip(schedulers, reqs):
            scheduler.handle_bootstrap_failure.assert_called_once_with(req)
            self.assertEqual(list(scheduler.disagg_prefill_transfer_queue), [])
            scheduler.send_kv.assert_not_called()

    def test_pp_stage_local_bootstrap_failure_drops_waiting_prefill_everywhere(self):
        """Under PP no stage-local poll may drop a waiting request, so without the
        consensus one whose decode peer gave up is prefilled in full first."""
        stages = self.pp_stages(2)
        senders = [MooncakeKVSender(mgr, "prefill:8998", 1) for mgr in stages]
        schedulers = self.pp_parked_schedulers(senders, waiting=True)
        reqs = [scheduler.waiting_queue[0] for scheduler in schedulers]
        senders[1].abort()
        self.wait_until(lambda: stages[0].request_status.collect(1)[1] == KVPoll.Failed)
        self.pp_step(schedulers)
        for scheduler, req in zip(schedulers, reqs):
            scheduler.handle_bootstrap_failure.assert_called_once_with(req)
            self.assertEqual(list(scheduler.waiting_queue), [])

    def test_pp_release_leaves_parked_prefill_to_consensus(self):
        """The release poll waits until every stage concludes, so with one stage
        failed and another ready it would finalize and send a parked request
        that the consensus poll fails."""
        stages = self.pp_stages(2)
        senders = [MooncakeKVSender(mgr, "prefill:8998", 1) for mgr in stages]
        stages[0].update_status(1, KVPoll.WaitingForInput)
        senders[1].abort()
        self.wait_until(
            lambda: (
                stages[0].request_status.collect(1)
                == [KVPoll.WaitingForInput, KVPoll.Failed]
            )
        )
        self.assertEqual(senders[0].poll_pp_release(), KVPoll.WaitingForInput)
        self.mock_pp_sync()
        req = FakeReq(rid="parked", disagg_kv_sender=senders[0], pending_bootstrap=True)
        scheduler = self.inflight_scheduler([req])
        scheduler.handle_bootstrap_failure = Mock()
        with get_parallel().override(pp_size=2):
            self.assertEqual(scheduler.process_disagg_prefill_transfer_queue(), [])
        self.assertEqual(self.pp_syncs, [])
        scheduler.handle_bootstrap_failure.assert_not_called()
        scheduler.send_kv.assert_not_called()
        self.assertTrue(req.pending_bootstrap)
        self.assertEqual(list(scheduler.disagg_prefill_transfer_queue), [req])

    def test_pp_consensus_fails_when_stages_order_requests_differently(self):
        """Stages holding as many requests as PP0 per queue, or in total, but in
        another order or split would otherwise apply PP0's polls to other
        requests; each stage re-sorts its waiting queue on its own."""
        a, b = (
            SimpleNamespace(
                bootstrap_room=room, poll_pp_consensus=lambda: KVPoll.Bootstrapping
            )
            for room in (1, 2)
        )
        self.mock_pp_sync()
        groups = dict(
            attn_cp_cpu_group=None,
            attn_tp_cpu_group=None,
            pp_group=None,
            pp_size=2,
            pp_poll_send_window=PPSyncSendWindow(rounds=2),
            p2p_tag=P2PTag.DISAGG_BOOTSTRAP_PP_SYNC,
        )
        self.assertEqual(
            poll_and_all_reduce_prefill_pp_sections([[a, b], []], pp_rank=0, **groups),
            [[KVPoll.Bootstrapping] * 2, []],
        )
        for label, sections in (("reordered", [[b, a], []]), ("split", [[a], [b]])):
            with self.subTest(label):
                with self.assertRaisesRegex(AssertionError, "PP stages disagree"):
                    poll_and_all_reduce_prefill_pp_sections(
                        sections, pp_rank=1, **groups
                    )

    def test_pp_chunked_prefill_ignores_stage_local_bootstrap_failure(self):
        """Releasing a chunked request on one stage's poll desynchronizes the PP
        stages, which keep scheduling its next chunk."""
        for pp_size in (1, 2):
            with self.subTest(pp_size=pp_size):
                sender = self.sender(room=pp_size)
                sender.abort()
                req = SimpleNamespace(
                    rid="chunked", disagg_kv_sender=sender, pending_bootstrap=True
                )
                scheduler = self.inflight_scheduler([])
                scheduler.handle_bootstrap_failure = Mock()
                with get_parallel().override(pp_size=pp_size):
                    self.assertFalse(scheduler.check_bootstrap(req))
                self.assertEqual(
                    scheduler.handle_bootstrap_failure.call_count, int(pp_size == 1)
                )

    def _room_waiter_queue(self, peer_released):
        """A bootstrap queue on this test's deferred table and one request for
        room 1; ``peer_released[group]`` is what that group's other ranks
        report for the room."""
        queue = PrefillBootstrapQueue.__new__(PrefillBootstrapQueue)
        queue.kv_manager = SimpleNamespace(
            deferred_bootstrap=self.prefill.deferred_bootstrap
        )
        queue.queue = IndexedReqList(ListKind.PD_BOOTSTRAP)
        queue.room_waiters = IndexedReqList(
            ListKind.PD_ROOM_WAITERS, req_of=lambda waiter: waiter[0]
        )
        queue._check_if_req_exceed_kv_capacity = Mock(return_value=False)
        queue.create_sender = Mock()
        queue.scheduler = SimpleNamespace(
            attn_tp_cpu_group="tp", attn_cp_cpu_group="cp"
        )
        req = SimpleNamespace(
            owner_list=None,
            to_finish=None,
            finished_reason=None,
            bootstrap_host="prefill",
            bootstrap_room=1,
        )

        def reduce(flags, group, op):
            pick = min if op == torch.distributed.ReduceOp.MIN else max
            return [pick(f, p) for f, p in zip(flags, peer_released[group])]

        self.enterContext(
            patch("sglang.srt.disaggregation.utils.all_reduce_flags", reduce)
        )
        return queue, req

    def test_recompute_waits_in_bootstrap_queue_until_room_release(self):
        """A retraction recompute that reaches prefill before it released the
        room's previous request would fail to open the room as a duplicate."""
        table = self.prefill.deferred_bootstrap
        owner = object()
        table.open(1, owner)
        table.register(1, DECODE)
        table.complete(1, owner)
        table.conclude(1)
        queue, req = self._room_waiter_queue({"tp": [1], "cp": [1]})
        queue.add(req, 8)
        queue.admit_room_waiters()
        queue.create_sender.assert_not_called()
        self.assertEqual(list(queue.queue), [])
        table.close(1, owner, success=True)
        queue.admit_room_waiters()
        queue.create_sender.assert_called_once_with(req, 8)
        self.assertEqual((list(queue.queue), list(queue.room_waiters)), ([req], []))

    def test_room_waiter_waits_while_another_rank_holds_the_room(self):
        """Attention TP and CP ranks conclude a room on their own clocks; a
        waiter stays queued until every rank released the room."""
        peer_released = {"tp": [0], "cp": [0]}
        queue, req = self._room_waiter_queue(peer_released)
        queue.add(req, 8)
        self.assertEqual(list(queue.queue), [])
        queue.admit_room_waiters()
        queue.create_sender.assert_not_called()
        peer_released["tp"] = [1]
        queue.admit_room_waiters()
        queue.create_sender.assert_not_called()
        peer_released["cp"] = [1]
        queue.admit_room_waiters()
        queue.create_sender.assert_called_once_with(req, 8)

    def test_success_reaches_decode_before_release_and_resume_waits(self):
        """The transfer worker tells decode at once. A retraction resume that
        registers before prefill released the room is carried over to the room's
        next request rather than attached to the finished one, and no second
        Success can admit it early."""
        sender, receiver = self.sender(), self.receiver()
        self.flush()
        sender.mark_prefill_complete()
        self.flush()
        self.prefill.conclude_transfer(
            bootstrap_room=1, status=KVPoll.Success, targets=[DECODE]
        )
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.Success)
        receiver.clear()
        new_receiver = self.receiver()
        self.flush()
        table = self.prefill.deferred_bootstrap
        self.assertTrue(table.awaits_release(1))
        self.assertEqual(sender.poll(), KVPoll.Success)
        sender.clear()
        sender.clear()
        self.assertFalse(table.awaits_release(1))
        self.assertEqual(list(self.wire), [])
        self.assertEqual(new_receiver.poll(), KVPoll.Bootstrapping)
        new_sender = self.sender()
        new_sender.mark_prefill_complete()
        self.flush()
        self.assertEqual(new_receiver.poll(), KVPoll.WaitingForInput)

    def test_prefill_abort_after_worker_success_leaves_decode_alone(self):
        """Decode already heard Success, so an abort of the request on prefill
        during the worker's cleanup must neither send decode Failed for the room
        nor cancel decode's retraction resume that registered meanwhile."""
        sender, receiver = self.sender(), self.receiver()
        self.flush()
        sender.mark_prefill_complete()
        self.flush()
        self.prefill.conclude_transfer(
            bootstrap_room=1, status=KVPoll.Success, targets=[DECODE]
        )
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.Success)
        receiver.clear()
        new_receiver = self.receiver()
        self.flush()
        # After the worker's cleanup the abort would leave the room Success.
        self.prefill._staging_outstanding[1] = 0
        sender.abort()
        self.prefill._staging_outstanding.pop(1)
        self.assertEqual(sender.poll(), KVPoll.Failed)
        with self.assertRaises(KVTransferError):
            sender.failure_exception()
        self.assertEqual(list(self.wire), [])
        new_sender = self.sender()
        new_sender.mark_prefill_complete()
        self.flush()
        self.assertEqual(new_receiver.poll(), KVPoll.WaitingForInput)

    def _run_last_chunk_through_worker(self, during_cleanup, mgr=None):
        """Run room 1's last chunk through mgr's (default: stage 0's) Mooncake
        transfer worker, calling during_cleanup() after its writes and Success,
        inside its room cleanup."""
        mgr = mgr or self.prefill
        if not isinstance(mgr._staging_outstanding, defaultdict):
            mgr._staging_outstanding = defaultdict(int)
        mgr.session_lock = threading.Lock()
        mgr.failed_sessions = set()
        mgr.state_layout_rejections = {}
        mgr.state_strides_validated = set()
        mgr.enable_deferred_decode_kv_release = True
        mgr.decode_kv_args_table = {
            "session": SimpleNamespace(
                requires_dcp_relayout=False,
                dst_tp_rank=0,
                dst_attn_tp_size=1,
                dst_aux_ptrs=[],
                dst_aux_item_lens=None,
            )
        }
        mgr._get_dsa_cache_transfer_skip_flags = Mock(return_value=(False, False))
        mgr.send_aux = Mock(return_value=0)
        mgr.transfer_infos[1] = {
            "session": SimpleNamespace(
                is_dummy=False,
                mooncake_session_id="session",
                dst_kv_indices=[],
                dst_device_kv_indices=None,
                endpoint="decode",
                dst_port=2,
                room=1,
                required_dst_info_num=1,
            )
        }
        cleanup_observed = []

        def pop(room, default=None):
            # The worker has finished writes and decremented its counter, but
            # is still deleting room-indexed state.
            self.assertEqual(mgr._staging_outstanding[room], 0)
            during_cleanup()
            cleanup_observed.append(room)

        mgr.req_to_decode_prefix_len = SimpleNamespace(pop=pop)
        chunk = TransferKVChunk(
            room=1,
            index_slice=slice(0, 0),
            prefill_kv_indices=[],
            is_last_chunk=True,
            state_indices=None,
            prefill_aux_index=0,
        )
        mgr.transfer_worker(Mock(get=Mock(side_effect=[chunk, None])), None)
        self.assertEqual(cleanup_observed, [1])
        self.assertNotIn(1, mgr._staging_outstanding)
        mgr.req_to_decode_prefix_len = {}

    def test_release_waits_for_worker_cleanup(self):
        """Decode hears Success from the worker before its room cleanup, but
        prefill's sender, whose release lets a recompute open the room, reports
        Success only after it."""
        sender, receiver = self.sender(), self.receiver()
        self.flush()
        sender.mark_prefill_complete()
        self.flush()

        def during_cleanup():
            self.assertEqual(sender.poll(), KVPoll.Transferring)
            self.flush()
            self.assertEqual(receiver.poll(), KVPoll.Success)

        self._run_last_chunk_through_worker(during_cleanup)
        self.assertEqual(sender.poll(), KVPoll.Success)
        sender.clear()
        self.assertEqual(list(self.wire), [])

    def test_abort_after_success_still_waits_for_worker_cleanup(self):
        """An abort after the worker's Success caches Failed, but the room stays
        held until the worker's room-keyed cleanup ends; a recompute reusing it
        would otherwise lose the transfer state the old worker still erases."""
        sender, receiver = self.sender(), self.receiver()
        self.flush()
        sender.mark_prefill_complete()
        self.flush()

        def during_cleanup():
            sender.abort()
            self.assertEqual(sender.poll(), KVPoll.Transferring)

        self._run_last_chunk_through_worker(during_cleanup)
        self.assertEqual(sender.poll(), KVPoll.Failed)
        with self.assertRaises(KVTransferError):
            sender.failure_exception()
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.Success)

    def pp_concluded_room(self, stage0_success=True):
        """Room 1 on two PP stages, both bootstrapped and prefilled; stage 0's
        worker has sent Success and cleaned up if ``stage0_success``."""
        stages = self.pp_stages(2)
        senders = [MooncakeKVSender(mgr, "prefill:8998", 1) for mgr in stages]
        receiver = self.receiver(stages=stages)
        self.flush()
        for sender in senders:
            sender.mark_prefill_complete()
        self.flush()
        if stage0_success:
            stages[0].conclude_transfer(
                bootstrap_room=1, status=KVPoll.Success, targets=[DECODE]
            )
        return stages, senders, receiver

    def abort_on_every_stage(self, stages, senders):
        for sender in senders:
            sender.abort()
        self.wait_until(lambda: stages[0].request_status.collect(1)[1] == KVPoll.Failed)

    def test_pp_abort_after_success_waits_for_every_stage_worker_cleanup(self):
        """An abort after stage 0's Success and cleanup leaves stage 0 Success but
        fails a later stage still in its room cleanup; stage 0 releases the room
        for every stage, so it waits for that cleanup."""
        stages, senders, receiver = self.pp_concluded_room()

        def during_cleanup():
            self.abort_on_every_stage(stages, senders)
            self.assertEqual(stages[0].request_status[1], KVPoll.Success)
            self.assertEqual(senders[0].poll_pp_release(), KVPoll.Transferring)

        self._run_last_chunk_through_worker(during_cleanup, stages[1])
        self.wait_until(lambda: senders[0].poll_pp_release() == KVPoll.Failed)
        for sender in senders:
            with self.assertRaises(KVTransferError):
                sender.failure_exception()
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.Success)

    def test_pp_abort_during_stage0_cleanup_waits_for_a_stage_yet_to_conclude(self):
        """Stage 0's abort during its own room cleanup caches Failed. Once that
        cleanup ends, the release still waits for a later stage whose worker has
        not taken its last chunk: it may commit Success before its own abort."""
        stages, senders, _ = self.pp_concluded_room()
        stages[0]._add_staging_outstanding(1, 0)
        senders[0].abort()
        self.assertEqual(senders[0].conclude_state, KVPoll.Failed)
        stages[0]._pop_staging_outstanding(1)
        self.assertNotIn(
            stages[0].request_status.collect(1)[1], (KVPoll.Success, KVPoll.Failed)
        )
        self.assertEqual(senders[0].poll_pp_release(), KVPoll.Transferring)
        senders[1].abort()
        self.wait_until(lambda: stages[0].request_status.collect(1)[1] == KVPoll.Failed)
        self.assertEqual(senders[0].poll_pp_release(), KVPoll.Failed)

    def test_pp_abort_after_success_skips_a_stage_whose_last_chunk_was_dropped(self):
        """A stage that failed before its worker took the last chunk holds
        nothing, so the abort's release does not wait for it."""
        stages, senders, _ = self.pp_concluded_room()
        stage = stages[1]
        stage.disaggregation_mode = DisaggregationMode.PREFILL
        # A destination and a queue, so only the Failed status drops the chunk.
        stage.transfer_infos[1] = {"decode:1234": Mock()}
        stage.transfer_queues = [Mock()]
        stage.record_failure(1, "decode session failed")
        stage.update_status(1, KVPoll.Failed)
        stage.add_transfer_request(1, [], slice(0, 0), True, aux_index=0)
        stage.transfer_queues[0].put.assert_not_called()
        self.abort_on_every_stage(stages, senders)
        self.assertEqual(senders[0].poll_pp_release(), KVPoll.Failed)

    def test_pp_abort_before_stage0_success_releases_at_once(self):
        """Without stage 0's Success decode cannot recompute into the room, so
        an abort releases it at once, even during a later stage's cleanup."""
        stages, senders, receiver = self.pp_concluded_room(stage0_success=False)

        def during_cleanup():
            self.abort_on_every_stage(stages, senders)
            self.assertEqual(senders[0].poll_pp_release(), KVPoll.Failed)

        self._run_last_chunk_through_worker(during_cleanup, stages[1])
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.Failed)

    def test_failure_racing_worker_success_is_decodes_only_notice(self):
        """An abort landing between the worker's Success decision and its commit
        fails the room; decode must then hear Failed, never Success."""
        sender, receiver = self.sender(), self.receiver()
        self.flush()
        sender.mark_prefill_complete()
        self.flush()
        table = self.prefill.deferred_bootstrap
        commit = table.conclude

        def abort_first(room):
            sender.abort()
            return commit(room)

        table.conclude = abort_first
        send = Mock(wraps=self.prefill.send_kv_status_message)
        self.prefill.send_kv_status_message = send
        # The worker counts its chunk at dequeue, before it concludes.
        self.prefill._staging_outstanding[1] = 1
        self.prefill.conclude_transfer(
            bootstrap_room=1, status=KVPoll.Success, targets=[DECODE]
        )
        self.assertEqual(
            [call.kwargs["status"] for call in send.call_args_list], [KVPoll.Failed]
        )
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.Failed)

    def test_decode_abort_racing_worker_success_fails_the_request(self):
        """Decode's ABORT arriving after the worker cached Success but before
        its commit wins the room. Both ABORT handlers skip a Success room, so
        prefill must still release the request as failed, not as Success."""
        sender = self.sender()
        self.receiver()
        self.flush()
        sender.mark_prefill_complete()
        self.flush()
        self.prefill.enable_deferred_decode_kv_release = True
        table = self.prefill.deferred_bootstrap
        commit = table.conclude
        abort = [b"ABORT", b"1", b"decode", b"2"]

        def decode_abort_first(room):
            self.assertEqual(self.prefill.request_status[room], KVPoll.Success)
            # Prefill's receive path: the room table, then Mooncake's handler.
            if not self.prefill._handle_bootstrap_message(abort):
                self.prefill._handle_abort_notification(abort)
            return commit(room)

        table.conclude = decode_abort_first
        status = self.prefill.conclude_transfer(
            bootstrap_room=1, status=KVPoll.Success, targets=[DECODE]
        )
        self.assertEqual(status, KVPoll.Failed)
        self.assertEqual(list(self.wire), [])
        self.assertEqual(sender.poll(), KVPoll.Failed)
        with self.assertRaises(KVTransferError):
            sender.failure_exception()
        self.assertTrue(table.rooms[1].failed)

    def test_recompute_http_error_after_success_before_retirement_is_ignored(self):
        sender, receiver = self.sender(), self.receiver()
        self.flush()
        sender.mark_prefill_complete()
        self.flush()
        self.prefill.conclude_transfer(
            bootstrap_room=1, status=KVPoll.Success, targets=[DECODE]
        )
        self.assertEqual(sender.poll(), KVPoll.Success)
        sender.clear()
        self.flush()
        # Success is in the status table, but the scheduler has not polled it.
        self.assertIsNone(receiver.conclude_state)
        self.decode._fail_prefill_recompute(receiver, "late HTTP timeout")
        self.assertEqual(receiver.poll(), KVPoll.Success)
        self.assertNotIn(1, self.decode.failure_records)

    def test_recompute_http_error_after_success_is_ignored_in_early_mode(self):
        """A rebootstrap /generate error that lands after the KV transfer
        succeeded used to flip the early-mode room to Failed."""
        self.decode.defer_decode_allocation = False
        with get_context().override_server_args(
            disaggregation_decode_allocation_policy="early"
        ):
            receiver = self.receiver(policy="early")
            self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)
            self.decode.update_status(1, KVPoll.Success)
            self.decode._fail_prefill_recompute(receiver, "late HTTP timeout")
            self.assertEqual(receiver.poll(), KVPoll.Success)
            self.assertNotIn(1, self.decode.failure_records)

    def test_receiver_retirement_waits_for_recompute_error_callback(self):
        receiver = self.receiver()
        error_started = threading.Event()
        finish_error = threading.Event()
        retirement_started = threading.Event()
        record_failure = self.decode.record_failure

        def delayed_failure(room, reason):
            error_started.set()
            if not finish_error.wait(timeout=5):
                raise TimeoutError("test did not release the error callback")
            record_failure(room, reason)

        def retire():
            retirement_started.set()
            receiver.clear()

        self.decode.record_failure = delayed_failure
        with ThreadPoolExecutor(max_workers=2) as executor:
            error = executor.submit(
                self.decode._fail_prefill_recompute, receiver, "HTTP error"
            )
            try:
                self.assertTrue(error_started.wait(timeout=5))
                retirement = executor.submit(retire)
                self.assertTrue(retirement_started.wait(timeout=5))
                with self.assertRaises(TimeoutError):
                    retirement.result(timeout=0.05)
            finally:
                finish_error.set()
            error.result(timeout=5)
            retirement.result(timeout=5)
        self.assertFalse(receiver._owns_bootstrap_room)

    def test_early_mode_retirement_waits_for_recompute_error_callback(self):
        """Early mode had no lifecycle lock, so clear() could pop the room while
        the error callback was still recording its failure."""
        self.decode.defer_decode_allocation = False
        with get_context().override_server_args(
            disaggregation_decode_allocation_policy="early"
        ):
            receiver = self.receiver(policy="early")
            error_started = threading.Event()
            finish_error = threading.Event()
            retirement_started = threading.Event()
            record_failure = self.decode.record_failure

            def delayed_failure(room, reason):
                error_started.set()
                if not finish_error.wait(timeout=5):
                    raise TimeoutError("test did not release the error callback")
                record_failure(room, reason)

            def retire():
                retirement_started.set()
                receiver.clear()

            self.decode.record_failure = delayed_failure
            with ThreadPoolExecutor(max_workers=2) as executor:
                error = executor.submit(
                    self.decode._fail_prefill_recompute, receiver, "HTTP error"
                )
                try:
                    self.assertTrue(error_started.wait(timeout=5))
                    retirement = executor.submit(retire)
                    self.assertTrue(retirement_started.wait(timeout=5))
                    with self.assertRaises(TimeoutError):
                        retirement.result(timeout=0.05)
                finally:
                    finish_error.set()
                error.result(timeout=5)
                retirement.result(timeout=5)
            self.assertEqual(receiver.poll(), KVPoll.Failed)
            self.assertNotIn(1, self.decode.request_status)
        self.assertEqual(self.decode.failure_records[1], "HTTP error")

    def test_rebootstrap_dispatch_precedes_ready_without_allocating(self):
        receiver = self.receiver()
        receiver.init = Mock()
        req = SimpleNamespace(
            bootstrap_host="prefill",
            build_rebootstrap_payload=lambda: {"rid": "resume"},
        )
        entry = DecodeRequest(req=req, kv_receiver=receiver, is_rebootstrap=True)
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        dispatched = []
        queue.kv_manager = SimpleNamespace(
            submit_prefill_recompute=lambda r, payload: dispatched.append((r, payload))
        )
        queue._init_receiver(entry, 0)
        self.assertEqual(dispatched, [(receiver, {"rid": "resume"})])
        self.assertFalse(entry.waiting_for_input)
        self.assertEqual(req.disagg_prefill_dp_rank, 0)

    def early_prefill_manager(self, port=1):
        mgr = self.manager("prefill", port)
        mgr.defer_decode_allocation = False
        mgr.deferred_bootstrap = None
        mgr._staging_outstanding = defaultdict(int)
        return mgr

    def early_sender(self, mgr, room=1):
        with get_context().override_server_args(
            disaggregation_decode_allocation_policy="early"
        ):
            sender = MooncakeKVSender(mgr, "prefill:8998", room)
        mgr.update_status(room, KVPoll.WaitingForInput)
        return sender

    def conclude_success(self, mgr, room=1):
        mgr.conclude_transfer(
            bootstrap_room=room,
            status=KVPoll.Success,
            targets=[("decode", 2)],
        )

    def test_abort_after_drained_success_keeps_success(self):
        """An abort after the transfer drained must not turn Success into Failed."""
        mgr = self.early_prefill_manager()
        sender = self.early_sender(mgr)
        self.conclude_success(mgr)
        sender.abort()
        self.assertEqual(mgr.request_status.get(1), KVPoll.Success)
        self.assertNotIn(1, mgr.failure_records)
        self.assertEqual(sender.poll(), KVPoll.Success)

    def test_abort_with_deferred_chunk_outstanding_fails(self):
        """Success is provisional while an earlier deferred chunk can still fail."""
        mgr = self.early_prefill_manager()
        sender = self.early_sender(mgr)
        mgr._staging_outstanding[1] = 2
        self.conclude_success(mgr)
        mgr._staging_outstanding[1] -= 1
        sender.abort()
        mgr._staging_outstanding[1] -= 1
        self.assertEqual(mgr.request_status.get(1), KVPoll.Failed)
        self.assertEqual(sender.poll(), KVPoll.Failed)

    def test_abort_after_deferred_chunk_drains_keeps_success(self):
        """Success becomes final when a deferred chunk drains after the last chunk."""
        mgr = self.early_prefill_manager()
        sender = self.early_sender(mgr)
        mgr._staging_outstanding[1] = 2
        self.conclude_success(mgr)
        mgr._staging_outstanding[1] -= 2
        sender.abort()
        self.assertEqual(mgr.request_status.get(1), KVPoll.Success)

    def test_abort_while_last_chunk_is_still_counted_keeps_failed(self):
        """The sender cannot tell the concluding chunk's count from a deferred chunk."""
        mgr = self.early_prefill_manager()
        sender = self.early_sender(mgr)
        mgr._staging_outstanding[1] = 1
        self.conclude_success(mgr)
        sender.abort()
        mgr._staging_outstanding[1] -= 1
        self.assertEqual(mgr.request_status.get(1), KVPoll.Failed)
        self.assertEqual(sender.poll(), KVPoll.Failed)

    def test_split_rank_abort_concludes_failed_on_both_ranks(self):
        """Ranks that disagree on an abort must both clear the room after consensus."""
        landed, failed = self.early_prefill_manager(1), self.early_prefill_manager(3)
        landed_sender = self.early_sender(landed)
        failed_sender = self.early_sender(failed)
        self.conclude_success(landed)
        landed_sender.abort()
        failed_sender.abort()
        self.assertEqual(landed_sender.poll(), KVPoll.Success)
        self.assertEqual(failed_sender.poll(), KVPoll.Failed)

        with self.assertRaises(KVTransferError) as landed_error:
            landed_sender.failure_exception()
        with self.assertRaises(KVTransferError) as failed_error:
            failed_sender.failure_exception()
        self.assertTrue(landed_error.exception.is_from_another_rank)
        self.assertFalse(failed_error.exception.is_from_another_rank)
        for mgr in (landed, failed):
            self.assertNotIn(1, mgr.request_status)
            self.assertNotIn(1, mgr.failure_records)

    def test_abort_during_deferred_worker_cleanup_fails_the_room(self):
        """With deferred allocation a zero entry means the worker is still cleaning
        up and poll reports Transferring, so an abort lands; decode keeps the
        Success the worker sent."""
        sender, receiver = self.sender(), self.receiver()
        self.flush()
        sender.mark_prefill_complete()
        self.flush()
        self.prefill.conclude_transfer(
            bootstrap_room=1, status=KVPoll.Success, targets=[DECODE]
        )
        self.prefill._staging_outstanding[1] = 0
        self.assertEqual(sender.poll(), KVPoll.Transferring)
        sender.abort()
        self.prefill._staging_outstanding.pop(1)
        self.assertEqual(sender.poll(), KVPoll.Failed)
        sender.clear()
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.Success)

    def test_worker_survives_a_room_cleared_between_its_cleanup_status_reads(self):
        """An abort that lands during worker cleanup lets the scheduler clear the
        room while the worker is still reading its status."""
        from sglang.srt.disaggregation.common.conn import KVTransferError

        sender, _receiver = self.sender(), self.receiver()
        self.flush()
        sender.mark_prefill_complete()
        self.flush()
        mgr = self.prefill
        mgr._staging_outstanding = defaultdict(int)
        mgr.session_lock = threading.Lock()
        mgr.failed_sessions = set()
        mgr.state_layout_rejections = {}
        mgr.state_strides_validated = set()
        mgr.enable_deferred_decode_kv_release = True
        mgr.decode_kv_args_table = {
            "session": SimpleNamespace(
                requires_dcp_relayout=False,
                dst_tp_rank=0,
                dst_attn_tp_size=1,
                dst_aux_ptrs=[],
                dst_aux_item_lens=None,
            )
        }
        mgr._get_dsa_cache_transfer_skip_flags = Mock(return_value=(False, False))
        mgr.send_aux = Mock(return_value=0)
        mgr.transfer_infos[1] = {
            "session": SimpleNamespace(
                is_dummy=False,
                mooncake_session_id="session",
                dst_kv_indices=[],
                dst_device_kv_indices=None,
                endpoint="decode",
                dst_port=2,
                room=1,
                required_dst_info_num=1,
            )
        }
        steps = []

        def scheduler_clears_once():
            # The scheduler polls Failed and clears the room after the worker's
            # next status read.
            if steps == ["aborted"]:
                steps.append("cleared")
                with self.assertRaises(KVTransferError):
                    sender.failure_exception()

        class Statuses(dict):
            def get(table, room, default=None):
                status = dict.get(table, room, default)
                scheduler_clears_once()
                return status

        mgr.request_status = Statuses(mgr.request_status)
        check_status, note_send_finished = mgr.check_status, mgr.note_send_finished

        def check_then_clear(room):
            status = check_status(room)
            scheduler_clears_once()
            return status

        def abort_after_uncount(room, record=None):
            note_send_finished(room, record)
            self.assertEqual(mgr._staging_outstanding[room], 0)
            sender.abort()
            steps.append("aborted")

        mgr.check_status = check_then_clear
        mgr.note_send_finished = abort_after_uncount
        chunk = TransferKVChunk(
            room=1,
            index_slice=slice(0, 0),
            prefill_kv_indices=[],
            is_last_chunk=True,
            state_indices=None,
            prefill_aux_index=0,
        )
        mgr.transfer_worker(Mock(get=Mock(side_effect=[chunk, None])), None)
        self.assertEqual(steps, ["aborted", "cleared"])
        self.assertNotIn(1, mgr._staging_outstanding)
        self.assertNotIn(1, mgr.request_status)


if __name__ == "__main__":
    unittest.main()
