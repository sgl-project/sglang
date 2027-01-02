"""Exercise the allocation policy through production transport and queue methods."""

import json
import os
import shutil
import tempfile
import threading
import time
import unittest
from array import array
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from copy import copy
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

import numpy as np
import torch

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.pd_disaggregation_hook import (
    _validate_deferred_decode_allocation,
)
from sglang.srt.constrained.base_grammar_backend import BaseGrammarObject
from sglang.srt.constrained.outlines_backend import OutlinesGrammar
from sglang.srt.constrained.reasoner_grammar_backend import ReasonerGrammarObject
from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.common.bootstrap import (
    DecodeHandshake,
    DeferredBootstrap,
)
from sglang.srt.disaggregation.common.conn import (
    CommonKVReceiver,
    KVTransferError,
    PrefillServerInfo,
    check_deferred_allocation_state_types,
)
from sglang.srt.disaggregation.common.utils import TransferKVChunk
from sglang.srt.disaggregation.decode import DecodePreallocQueue, DecodeRequest
from sglang.srt.disaggregation.decode_readiness import DecodeReadinessPacer
from sglang.srt.disaggregation.fake.conn import FakeKVSender
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST, DisaggregationMode
from sglang.srt.disaggregation.mooncake.conn import (
    MooncakeKVManager,
    MooncakeKVReceiver,
    MooncakeKVSender,
)
from sglang.srt.disaggregation.mooncake.peer_info import TransferInfo
from sglang.srt.disaggregation.mooncake.peer_info import (
    TransferInfo as MooncakeTransferInfo,
)
from sglang.srt.disaggregation.nixl.conn import NixlKVManager, NixlKVSender
from sglang.srt.disaggregation.nixl.peer_info import TransferInfo as NixlTransferInfo
from sglang.srt.disaggregation.pp_consensus_store import PPConsensusStore
from sglang.srt.disaggregation.prefill import (
    PrefillBootstrapQueue,
    SchedulerDisaggregationPrefillMixin,
)
from sglang.srt.disaggregation.utils import (
    ReqToMetadataIdxAllocator,
    TransferBackend,
    poll_and_all_reduce_prefill_pp_sections,
)
from sglang.srt.distributed.communication_tags import P2PTag
from sglang.srt.distributed.pp_sync_window import PPSyncSendWindow
from sglang.srt.environ import envs
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.schedule_batch import NextBatchPlan
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_components.request_retirer import (
    RequestRetirer,
)
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestOutcome,
)
from sglang.srt.mem_cache.decode_prealloc import DecodePreallocator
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
from sglang.test.mooncake_utils import attach_mooncake_transport, engine_writes
from sglang.test.nixl_utils import attach_nixl_transport
from sglang.test.scheduler_test_utils import (
    FakeReq,
    decode_queue,
    leaving_retirer,
    release_only_retirer,
)
from sglang.test.test_utils import CustomTestCase, enter_scope, published_topology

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
        mgr.customized_info_enabled = False
        mgr.exchange_aux_item_lens = False
        mgr.local_ip, mgr.rank_port = ip, port
        mgr.kv_args = SimpleNamespace(aux_data_ptrs=[], aux_item_lens=[], page_size=1)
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
        mgr.is_mla_backend = False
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
        return mgr

    def flush(self):
        while self.wire:
            endpoint, msg = self.wire.popleft()
            ip, port = endpoint.removeprefix("tcp://").split(":")
            mgr = self.endpoints[(ip, int(port))]
            if mgr.deferred_bootstrap is not None:
                mgr._handle_bootstrap_message(msg)
                continue
            mgr.apply_kv_status(mgr.parse_legacy_kv_status(msg))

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
        self, room=1, policy="prefill_complete", stages=None, decode=None, fan_in=1
    ):
        stages = stages or [self.prefill]
        decode = decode or self.decode
        receiver = MooncakeKVReceiver(decode, "prefill:8998", room)
        receiver.bootstrap_infos = [
            {"rank_ip": mgr.local_ip, "rank_port": mgr.rank_port} for mgr in stages
        ]
        decode.prefill_info_table = {
            receiver.bootstrap_addr: PrefillServerInfo(
                attn_tp_size=1,
                attn_cp_size=1,
                dp_size=1,
                pp_size=len(stages),
                page_size=1,
                kv_cache_dtype=None,
                follow_bootstrap_room=True,
                decode_allocation_policy=policy,
                target_tp_rank=0,
                target_tp_ranks=[0],
                target_cp_ranks=[0],
                target_pp_ranks=list(range(len(stages))),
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
        sender, receiver = self.sender(), self.receiver()
        self.assertEqual(receiver.poll(), KVPoll.Bootstrapping)
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.Bootstrapping)
        sender.signal_decode_readiness()
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)

    def test_decode_ranks_pulling_one_prefill_rank_all_admit(self):
        """Decode DCP ranks sharing a prefill rank all hear the room's readiness."""
        second = self.manager("decode", 3)
        self.endpoints[("decode", 3)] = second
        sender = self.sender()
        receivers = [
            self.receiver(decode=mgr, fan_in=2) for mgr in (self.decode, second)
        ]
        self.flush()
        sender.signal_decode_readiness()
        self.flush()
        for receiver in receivers:
            self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)

    def test_handshake_runs_from_readiness_message_to_first_destination(self):
        """just_in_time estimates the handshake from these transport timestamps,
        not from when the scheduler next polls the request. Readiness that waits
        for decode to register is sent, and timed, on registration: signaling
        earlier cannot shorten that wait."""
        now = [0.0]
        with patch(
            "sglang.srt.disaggregation.common.bootstrap.time.monotonic",
            side_effect=lambda: now[0],
        ):
            for room, registered_first, handshake in (
                (1, True, 0.75),
                (2, False, 0.25),
            ):
                with self.subTest(registered_first=registered_first):
                    now[0] = 0.0
                    sender = self.sender(room)
                    if registered_first:
                        receiver = self.receiver(room)
                        self.flush()
                    now[0] = 10.0
                    sender.signal_decode_readiness()
                    self.flush()
                    if not registered_first:
                        now[0] = 10.5
                        receiver = self.receiver(room)
                        self.flush()
                    self.assertIsNone(sender.decode_handshake())
                    now[0] = 10.75
                    self.prefill.update_status(room, KVPoll.WaitingForInput)
                    now[0] = 11.5
                    self.prefill.update_status(room, KVPoll.WaitingForInput)
                    # A duplicate BOOTSTRAP does not move the registration time.
                    self.prefill.deferred_bootstrap.register(room, ("decode", 2))
                    self.assertEqual(
                        sender.decode_handshake(),
                        DecodeHandshake(
                            endpoints=(("decode", 2),),
                            seconds=handshake,
                            registered_at=0.0 if registered_first else 10.5,
                        ),
                    )
                    self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)
            with self.subTest("decode ranks sharing the prefill rank"):
                # The handshake runs from the readiness sent on the late rank's
                # registration, the latest registration.
                second = self.manager("decode", 3)
                self.endpoints[("decode", 3)] = second
                now[0] = 0.0
                sender = self.sender(3)
                first = self.receiver(3, fan_in=2)
                self.flush()
                now[0] = 10.0
                sender.signal_decode_readiness()
                self.flush()
                now[0] = 10.5
                late = self.receiver(3, decode=second, fan_in=2)
                self.flush()
                now[0] = 10.75
                self.prefill.update_status(3, KVPoll.WaitingForInput)
                self.assertEqual(
                    sender.decode_handshake(),
                    DecodeHandshake(
                        endpoints=(("decode", 2), ("decode", 3)),
                        seconds=0.25,
                        registered_at=10.5,
                    ),
                )
                for receiver in (first, late):
                    self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)

    def test_handshake_ends_at_a_destination_from_transfer_info(self):
        """Decode's transfer info moves the room to WaitingForInput without
        update_status; that destination must still end the handshake sample."""
        # The decode registered before its transfer arrives.
        attach_mooncake_transport(self.prefill, Mock(), sessions=("decode-session",))
        now = [0.0]
        with patch(
            "sglang.srt.disaggregation.common.bootstrap.time.monotonic",
            side_effect=lambda: now[0],
        ):
            sender = self.sender()
            self.receiver()
            self.flush()
            now[0] = 10.0
            sender.signal_decode_readiness()
            self.flush()
            now[0] = 10.75
            self.prefill._on_transfer(
                TransferInfo(
                    room=1,
                    endpoint="decode",
                    dst_port=2,
                    mooncake_session_id="decode-session",
                    dst_kv_indices=np.array([0], dtype=np.int32),
                    dst_aux_index=0,
                    dst_state_indices=[],
                    required_dst_info_num=1,
                    is_dummy=False,
                )
            )
        self.assertEqual(self.prefill.check_status(1), KVPoll.WaitingForInput)
        self.assertEqual(
            sender.decode_handshake(),
            DecodeHandshake(
                endpoints=(("decode", 2),), seconds=0.75, registered_at=0.0
            ),
        )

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
                sender.signal_decode_readiness()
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

    def test_failure_while_decode_holds_mid_prefill_destination(self):
        """Under just_in_time decode can hold a request's destination while it
        still prefills, at cold start for its whole prefill. A failure on either
        side then must reach the other, or decode keeps the reservation until
        its waiting timeout and prefill computes a request nobody receives."""
        override = get_context().override_server_args(
            disaggregation_decode_allocation_policy="just_in_time"
        )
        override.install()
        self.addCleanup(override.restore)

        def destination_held(room):
            sender = self.sender(room)
            receiver = self.receiver(room, policy="just_in_time")
            self.flush()
            sender.signal_decode_readiness()
            self.flush()
            self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)
            # Decode's destination arrives before any chunk was sent.
            self.prefill.update_status(room, KVPoll.WaitingForInput)
            return sender, receiver

        with self.subTest("prefill aborts"):
            sender, receiver = destination_held(1)
            sender.abort()
            self.flush()
            self.assertEqual(receiver.poll(), KVPoll.Failed)
            sender.clear()
            self.assertIsNone(self.prefill.deferred_bootstrap.rooms[1].owner)
        with self.subTest("decode aborts or times out"):
            sender, _ = destination_held(2)
            self.prefill._handle_bootstrap_message([b"ABORT", b"2", b"decode", b"2"])
            self.assertEqual(sender.poll(), KVPoll.Failed)

    def test_fake_warmup_sender_never_registers_deferred_bootstrap(self):
        sender = FakeKVSender(self.prefill, "fake:0", 0)
        sender.init(0)
        sender.signal_decode_readiness()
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
        queue.preallocator = DecodePreallocator(
            queue.req_to_token_pool,
            queue.token_to_kv_pool_allocator,
            0,
            bind_window_tails=False,
        )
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
            sender.signal_decode_readiness()
            self.flush()
            self.assertEqual(
                queue.move_preallocated(queue.transfer_queue.queue), ([], [])
            )
        self.assertTrue(entry.waiting_for_input)
        queue.req_to_metadata_buffer_idx_allocator.available_size.assert_called_once()
        queue.req_to_token_pool.available_size.assert_called_once()
        self.assertEqual(list(queue.queue.items()), [entry])

    def _retry_scheduler(self):
        return SimpleNamespace(
            request_retirer=leaving_retirer(),
            release_prefill_sender=Mock(),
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

    def _retry(self, *, scheduler, req):
        move([req], scheduler.prefill_launched_reqs)
        with (
            patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache"),
            patch("sglang.srt.disaggregation.prefill.release_kv_cache"),
        ):
            SchedulerDisaggregationPrefillMixin.optimistic_release_and_requeue(
                scheduler, req
            )

    def test_optimistic_retry_rolls_back_grammar_without_independent_copy(self):
        class StatefulGrammar(BaseGrammarObject):
            def __init__(self):
                super().__init__()
                self.accepted = []

            def accept_token(self, token):
                self.current_token = token
                self.accepted.append(token)

            def rollback(self, k):
                if k > len(self.accepted):
                    raise ValueError("cannot roll back reasoning tokens")
                del self.accepted[-k:]

        class ShallowGrammar(StatefulGrammar):
            def copy(self):
                return copy(self)

        class RebindingGrammar(ShallowGrammar):
            def rollback(self, k):
                self.accepted = self.accepted[:-k]

        for backend, wrapped, prefix in (
            (StatefulGrammar, False, ()),
            (ShallowGrammar, False, ()),
            (RebindingGrammar, False, ()),
            (StatefulGrammar, True, ()),
            (ShallowGrammar, True, (7, 99)),
            (RebindingGrammar, True, (7, 99)),
        ):
            with self.subTest(backend=backend.__name__, wrapped=wrapped, prefix=prefix):
                scheduler = self._retry_scheduler()
                req = Req("retry", "", array("q", [1]), SamplingParams())
                req.pending_bootstrap = True
                inner = backend()
                req.grammar = inner
                if wrapped:
                    req.grammar = ReasonerGrammarObject(
                        grammar=inner, think_end_ids=[99]
                    )
                    req.grammar.maybe_init_reasoning(bool(prefix))
                for token in (42, 43):
                    req.init_next_round_input()
                    for sampled in (*prefix, token):
                        req.grammar.accept_token(sampled)
                        req.output_ids.append(sampled)
                    self.assertEqual(inner.accepted, [token])
                    req.grammar.finished = True
                    self._retry(scheduler=scheduler, req=req)
                    self.assertEqual(list(scheduler.waiting_queue), [req])
                    self.assertFalse(req.output_ids)
                    restored = req.grammar.grammar if wrapped else req.grammar
                    self.assertEqual(restored.accepted, [])
                    self.assertIsNone(restored.current_token)
                    self.assertFalse(req.grammar.finished)
                    self.assertIsNone(req.grammar.current_token)

    def test_optimistic_retry_aborts_if_grammar_cannot_roll_back(self):
        req = Req("retry", "", array("q", [1]), SamplingParams())
        req.pending_bootstrap = True
        req.grammar = BaseGrammarObject()
        req.init_next_round_input()
        req.output_ids.append(42)
        scheduler = self._retry_scheduler()
        self._retry(scheduler=scheduler, req=req)
        scheduler.release_prefill_sender.assert_called_once_with(req, abort_sender=True)
        scheduler.request_retirer.abort.assert_called_once()
        self.assertFalse(list(scheduler.prefill_launched_reqs))
        self.assertFalse(list(scheduler.waiting_queue))

    def test_exhausted_optimistic_attempt_follows_allocation_policy(self):
        override = get_context().override_server_args(
            optimistic_prefill_attempts=1,
            disaggregation_decode_allocation_policy="prefill_complete",
        )
        override.install()
        self.addCleanup(override.restore)
        req = Req(
            "retry", "", array("q", range(32)), SamplingParams(), return_logprob=True
        )
        req.prefill_attempt_count = 1
        req.pending_bootstrap = True
        # Outlines can start a fresh matcher but cannot roll back a token.
        req.grammar = OutlinesGrammar(Mock(get_next_state=Mock(return_value=1)))
        req.init_next_round_input()
        req.grammar.accept_token(42)
        req.output_ids.append(42)
        req.logprob.output_token_logprobs_idx.append(42)
        req.kv.cache_protected_len = 16
        req.logprob_start_len = -1
        req.storage_prefetch_retry_attempts = 3
        req.storage_prefetch_last_match_len = 8
        req.metadata_buffer_index = 0
        scheduler = self._retry_scheduler()
        launched = scheduler.prefill_launched_reqs
        self._retry(scheduler=scheduler, req=req)
        self.assertEqual(list(scheduler.waiting_queue), [req])
        self.assertEqual(list(launched), [])
        self.assertEqual(list(scheduler.disagg_prefill_bootstrap_queue.queue), [])
        self.assertEqual(req.prefill_attempt_count, 2)
        self.assertEqual(list(req.output_ids), [])
        self.assertEqual(req.logprob.output_token_logprobs_idx, [])
        self.assertEqual(req.cache_request_handle.attempt_id, 1)
        self.assertEqual(req.grammar.state, 0)
        self.assertTrue(req.pending_bootstrap)
        self.assertEqual(req.storage_prefetch_retry_attempts, 0)
        self.assertEqual(req.storage_prefetch_last_match_len, 16)
        scheduler.req_to_metadata_buffer_idx_allocator.free.assert_not_called()

        with get_context().override_server_args(
            disaggregation_decode_allocation_policy="early"
        ):
            self._retry(scheduler=scheduler, req=req)
        self.assertEqual(list(scheduler.waiting_queue), [])
        self.assertEqual(list(launched), [])
        self.assertEqual(list(scheduler.disagg_prefill_bootstrap_queue.queue), [req])
        self.assertEqual(req.metadata_buffer_index, -1)
        scheduler.req_to_metadata_buffer_idx_allocator.free.assert_called_once_with(0)

    def test_requeued_optimistic_request_keeps_multimodal_inputs(self):
        """A retry needs the image features even after the old cache attempt ends."""
        override = get_context().override_server_args(optimistic_prefill_attempts=3)
        override.install()
        self.addCleanup(override.restore)

        req = Req("retry-mm", "", list(range(32)), SamplingParams())
        req.multimodal_inputs = Mock()
        req.output_ids.append(42)
        req.kv.cache_protected_len = 16
        req.full_untruncated_fill_ids = list(range(32))
        old_handle = req.cache_request_handle
        scheduler = self._retry_scheduler()
        self._retry(scheduler=scheduler, req=req)

        self.assertEqual(list(scheduler.waiting_queue), [req])
        self.assertIsNotNone(req.multimodal_inputs)
        req.multimodal_inputs.release_features.assert_not_called()
        scheduler.tree_cache.finish.assert_called_once_with(
            old_handle, CacheRequestOutcome.ABORT
        )

    def test_chunked_prefill_does_not_yield_for_decode_admission(self):
        for policy in ("early", "prefill_complete", "prefill_start", "just_in_time"):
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
                        if policy != "early":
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
        scheduler.rust_server = None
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
        sender.signal_decode_readiness()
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
            kv=SimpleNamespace(row_rebound=None),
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
                np.arange(r.start_send_idx, len(r.origin_input_ids), dtype=np.int32)
            )
        )
        return scheduler, req

    def test_send_on_transfer_info_is_queued_on_the_bootstrap_thread(self):
        sender, receiver = self.sender(), self.receiver()
        self.flush()
        puts = self.transfer_queue_puts(self.prefill)
        scheduler, req = self.scheduler_with_parked_req(sender)
        scheduler.send_kv_on_transfer_info(req)
        sender.signal_decode_readiness()
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)
        self.assertEqual(puts, [])
        self.assertEqual(scheduler.process_disagg_prefill_transfer_queue(), [])
        self.assertTrue(req.pending_bootstrap)

        # The decode registered before its transfer arrives.
        attach_mooncake_transport(self.prefill, Mock(), sessions=("decode:5",))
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
        senders[0].signal_decode_readiness()
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)
        stages[0].conclude_transfer(
            bootstrap_room=1, status=KVPoll.Success, targets=[DECODE]
        )
        senders[0].clear()
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)
        # The last stage's readiness can trail stage 0's Success, never its own.
        senders[1].signal_decode_readiness()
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

    def test_destination_mid_prefill_starts_transfer_only_without_pp(self):
        """just_in_time lets decode's destination arrive while the request still
        chunks. Without PP the next chunk round finalizes it and sends the
        finished chunks, or under overlap marks them for the next result's
        send; under PP only the parked consensus may finalize."""
        room = 10
        for pp_size in (1, 2):
            for overlap in (False, True):
                with self.subTest(pp_size=pp_size, overlap=overlap):
                    room += 1
                    sender = self.sender(room=room)
                    self.prefill.update_status(room, KVPoll.WaitingForInput)
                    req = Mock(
                        disagg_kv_sender=sender,
                        pending_bootstrap=True,
                        to_finish=None,
                        finished_reason=None,
                        prefix_len=0,
                        extend_end=1024,
                        origin_input_ids=[0] * 4096,
                        end_send_idx=None,
                    )
                    scheduler = self.inflight_scheduler([])
                    scheduler.chunked_req = req

                    def finalize(r):
                        r.pending_bootstrap = False
                        return True

                    scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(
                        finalize_bootstrap=Mock(side_effect=finalize)
                    )
                    running = SimpleNamespace(batch_is_full=True)
                    with (
                        get_parallel().override(pp_size=pp_size),
                        patch(
                            "sglang.srt.disaggregation.prefill.get_schedule",
                            return_value=SimpleNamespace(
                                launches_before_result=overlap
                            ),
                        ),
                    ):
                        SchedulerDisaggregationPrefillMixin.process_prefill_chunk(
                            scheduler, None, running
                        )
                    finalized = pp_size == 1
                    self.assertIs(scheduler.chunked_req, req)
                    self.assertEqual(req.pending_bootstrap, not finalized)
                    self.assertEqual(
                        req.end_send_idx, 1024 if finalized and overlap else None
                    )
                    if finalized and not overlap:
                        scheduler.send_kv.assert_called_once_with(req)
                    else:
                        scheduler.send_kv.assert_not_called()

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
        sender.signal_decode_readiness()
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
        new_sender.signal_decode_readiness()
        self.flush()
        self.assertEqual(new_receiver.poll(), KVPoll.WaitingForInput)

    def test_prefill_abort_after_worker_success_leaves_decode_alone(self):
        """Decode already heard Success, so an abort of the request on prefill
        during the worker's cleanup must neither send decode Failed for the room
        nor cancel decode's retraction resume that registered meanwhile."""
        sender, receiver = self.sender(), self.receiver()
        self.flush()
        sender.signal_decode_readiness()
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
        new_sender.signal_decode_readiness()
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
        mgr.failed_peers = set()
        mgr.fan_in_rejections = {}
        mgr.enable_deferred_decode_kv_release = True
        peers = attach_mooncake_transport(mgr, engine_writes(lambda session, blocks: 0))
        mgr._get_dsa_cache_transfer_skip_flags = Mock(return_value=(False, False))
        mgr.send_aux = Mock(return_value=0)
        mgr.transfer_infos[1] = {
            peers["session"]: SimpleNamespace(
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
        sender.signal_decode_readiness()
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
        sender.signal_decode_readiness()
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
            sender.signal_decode_readiness()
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
        sender.signal_decode_readiness()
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
        sender.signal_decode_readiness()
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
        sender.signal_decode_readiness()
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
        sender.signal_decode_readiness()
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

        sender, receiver = self.sender(), self.receiver()
        self.flush()
        sender.signal_decode_readiness()
        self.flush()
        mgr = self.prefill
        mgr._staging_outstanding = defaultdict(int)
        mgr.session_lock = threading.Lock()
        mgr.failed_peers = set()
        mgr.fan_in_rejections = {}
        mgr.enable_deferred_decode_kv_release = True
        peers = attach_mooncake_transport(mgr, engine_writes(lambda session, blocks: 0))
        mgr._get_dsa_cache_transfer_skip_flags = Mock(return_value=(False, False))
        mgr.send_aux = Mock(return_value=0)
        mgr.transfer_infos[1] = {
            peers["session"]: SimpleNamespace(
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

    def test_prefill_start_admits_on_first_readiness_and_is_idempotent(self):
        """Each scheduled request admits decode and emits one Rust notification."""
        scheduler = SchedulerDisaggregationPrefillMixin()
        emitted = []
        scheduler.rust_server = SimpleNamespace(push_prefill_started=emitted.append)

        with get_context().override_server_args(
            disaggregation_decode_allocation_policy="prefill_start"
        ):
            self.assertEqual(
                self.receiver(room=3, policy="prefill_complete").poll(), KVPoll.Failed
            )
            sender, receiver = self.sender(), self.receiver(policy="prefill_start")
            req = FakeReq(
                rid="prefill-start",
                disagg_kv_sender=sender,
                pending_bootstrap=True,
                finished_reason=None,
            )
            next_sender = self.sender(room=2)
            next_receiver = self.receiver(room=2, policy="prefill_start")
            next_req = FakeReq(
                rid="prefill-next",
                disagg_kv_sender=next_sender,
                pending_bootstrap=True,
                finished_reason=None,
            )
            self.flush()
            self.assertEqual(receiver.poll(), KVPoll.Bootstrapping)

            scheduler.signal_prefill_start_decode_readiness(SimpleNamespace(reqs=[req]))
            self.flush()
            self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)
            self.assertEqual(next_receiver.poll(), KVPoll.Bootstrapping)
            self.assertEqual(emitted, [[req.rid]])

            scheduler.signal_prefill_start_decode_readiness(
                SimpleNamespace(reqs=[req, next_req])
            )
            self.flush()
            self.assertEqual(next_receiver.poll(), KVPoll.WaitingForInput)
            self.assertEqual(emitted, [[req.rid], [next_req.rid]])
            self.assertEqual(len(self.wire), 0)

    def test_speculative_zero_prefix_rebuilds_only_on_nonzero_decode_prefix(self):
        attach_mooncake_transport(self.prefill, Mock(), sessions=("decode:5",))
        puts = self.transfer_queue_puts(self.prefill)
        for room, (transfer_info_first, prefix_len, poll_before_flush) in enumerate(
            ((False, 1, False), (True, 1, False), (True, 0, False), (False, 1, True)),
            start=1,
        ):
            with self.subTest(
                transfer_info_first=transfer_info_first,
                prefix_len=prefix_len,
                poll_before_flush=poll_before_flush,
            ):
                puts.clear()
                sender, _ = self.sender(room=room), self.receiver(room=room)
                self.flush()
                scheduler, req = self.scheduler_with_parked_req(sender)
                ti = [str(room).encode(), *TRANSFER_INFO[1:], str(prefix_len).encode()]
                if transfer_info_first:
                    self.receive_on_bootstrap_thread(self.prefill, ti)
                    scheduler.send_kv_on_transfer_info(req)
                elif poll_before_flush:
                    scheduler.send_kv_on_transfer_info(req)
                    with patch.object(self.prefill, "_queue_held_sends_locked"):
                        self.receive_on_bootstrap_thread(self.prefill, ti)
                else:
                    scheduler.send_kv_on_transfer_info(req)
                    self.receive_on_bootstrap_thread(self.prefill, ti)
                self.assertEqual(len(puts), 1 if prefix_len == 0 else 0)

                self.assertEqual(scheduler.process_disagg_prefill_transfer_queue(), [])
                if poll_before_flush:
                    self.prefill._queue_held_sends(room)
                self.assertFalse(req.pending_bootstrap)
                self.assertEqual(len(puts), 1)
                chunk, _ = puts[0]
                self.assertEqual(
                    chunk.prefill_kv_indices.tolist(),
                    [0, 1] if prefix_len == 0 else [1],
                )
                self.assertEqual(self.prefill.send_counts(room), (1, 0))
                self.assertEqual(
                    scheduler.send_kv.call_count, 1 if prefix_len == 0 else 2
                )

    def test_reset_for_resend_counts_only_the_rebuilt_sends_state_bytes(self):
        """reset_for_resend cleared a never-read attribute instead of
        _transfer_state_bytes, so a dropped speculative send's state bytes
        survived the reset and transfer_total_bytes double-counted them after
        the rebuild."""
        self.prefill.kv_args.state_types = [StateType.MAMBA]
        self.prefill.kv_args.state_item_lens = [[16]]
        self.prefill.kv_item_lens_sum = 8
        self.prefill.kv_shard_size = 1
        self.prefill.get_kv_replica_factor = Mock(return_value=1)
        sender = self.sender()

        sender._record_transfer_indices(np.array([0, 1], dtype=np.int32), [[0, 1]])
        sender.reset_for_resend()
        sender._record_transfer_indices(np.array([1], dtype=np.int32), [[1]])

        # One KV index (8 bytes) and one MAMBA row (16 bytes): the dropped
        # send's 2 KV indices and 2 state rows must not be counted.
        self.assertEqual(sender.get_transfer_metric().transfer_total_bytes, 24)

    def test_deferred_allocation_state_types_and_radix_cache_validation(self):
        check_deferred_allocation_state_types(
            (
                StateType.SWA,
                StateType.SWA_RING,
                StateType.DSV4_REQUEST_STATE,
                StateType.REQUEST_ROW,
                StateType.MAMBA,
            ),
            prefill_pp_size=1,
        )
        with self.assertRaises(ValueError):
            check_deferred_allocation_state_types(
                (StateType.DSV4_C128,), prefill_pp_size=1
            )
        with self.assertRaises(ValueError):
            check_deferred_allocation_state_types(
                (StateType.MINIMAX_DENSE_KV,), prefill_pp_size=2
            )

        base = dict(
            model_path="dummy",
            disaggregation_mode="decode",
            disaggregation_transfer_backend="mooncake",
            disaggregation_decode_allocation_policy="prefill_start",
            disaggregation_decode_enable_radix_cache=True,
        )
        _validate_deferred_decode_allocation(ServerArgs(**base))
        with envs.SGLANG_RUST_SERVER.override(True):
            for policy in ("prefill_start", "prefill_complete"):
                _validate_deferred_decode_allocation(
                    ServerArgs(
                        **{**base, "disaggregation_decode_allocation_policy": policy}
                    )
                )
            just_in_time = dict(
                base, disaggregation_decode_allocation_policy="just_in_time"
            )
            with self.assertRaisesRegex(ValueError, "the Rust bootstrap registry"):
                _validate_deferred_decode_allocation(ServerArgs(**just_in_time))
        with self.assertRaises(ValueError):
            _validate_deferred_decode_allocation(
                ServerArgs(**{**base, "enable_hierarchical_cache": True})
            )

    def test_just_in_time_checks_the_resolved_attention_tp_size(self):
        """Through the whole argument pipeline: DWDP sets attn_dp_size to tp_size
        only after the PD hook, and such a prefill has attention TP 1."""
        # Resolution writes environment variables.
        enter_scope(self, patch.dict(os.environ))
        model = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, model, ignore_errors=True)
        with open(os.path.join(model, "config.json"), "w") as f:
            json.dump(
                {
                    "architectures": ["LlamaForCausalLM"],
                    "model_type": "llama",
                    "hidden_size": 16,
                    "intermediate_size": 32,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 2,
                    "num_hidden_layers": 2,
                    "vocab_size": 128,
                    "max_position_embeddings": 2048,
                },
                f,
            )

        def resolve(policy, **widths):
            args = ServerArgs(
                model_path=model,
                device="cuda",
                disaggregation_mode="prefill",
                disaggregation_transfer_backend="mooncake",
                disaggregation_decode_allocation_policy=policy,
                **widths,
            )
            args.resolve_once()
            return resolution_result(args, "attn_dp_size")

        self.assertEqual(resolve("just_in_time", tp_size=2, dwdp_size=2), 2)
        self.assertEqual(resolve("just_in_time", tp_size=2, attn_dp_size=2), 2)
        self.assertEqual(resolve("prefill_complete", tp_size=2), 1)
        with self.assertRaisesRegex(ValueError, "attention TP size of one"):
            resolve("just_in_time", tp_size=2)


PACED_CHUNK = 100


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def _paced_req(
    rid,
    *,
    input_len,
    handshake=None,
    endpoints=(("decode", 1),),
    pending=True,
    registered_at=0.0,
):
    sender = Mock()
    sender.decode_handshake.return_value = (
        None
        if handshake is None
        else DecodeHandshake(
            endpoints=endpoints, seconds=handshake, registered_at=registered_at
        )
    )
    return SimpleNamespace(
        rid=rid,
        bootstrap_room=hash(rid),
        origin_input_ids=[0] * input_len,
        extend_end=0,
        pending_bootstrap=pending,
        cached_prefix_sent_on_transfer_info=False,
        to_finish=None,
        finished_reason=None,
        disagg_kv_sender=sender,
    )


class TestDecodeReadinessPacer(CustomTestCase):
    """When just_in_time signals decode readiness during prefill."""

    def setUp(self):
        super().setUp()
        self.reset()

    def reset(self, **pacer_kwargs):
        self.clock = _Clock()
        self.pacer = DecodeReadinessPacer(
            chunk_tokens=PACED_CHUNK, clock=self.clock, **pacer_kwargs
        )

    def prime(self, *, handshakes, interval, lead):
        for seconds in handshakes:
            self.pacer.on_bootstrap_done(
                _paced_req("h", input_len=1, handshake=seconds)
            )
        warm = _paced_req("warm", input_len=PACED_CHUNK)
        self.schedule(warm)
        self.clock.now += interval
        self.pacer.on_round([_paced_req("busy", input_len=1, pending=False)])
        self.clock.now += lead - interval
        self.pacer.on_prefill_finished(warm)
        # An idle round, so the next scheduled round starts a new interval.
        self.pacer.on_round([])

    def schedule(self, req, tokens=PACED_CHUNK):
        req.extend_end = min(req.extend_end + tokens, len(req.origin_input_ids))
        self.pacer.on_round([req])

    def rounds_until_signal(self, req, *, interval, tokens=PACED_CHUNK, admit_at=None):
        """Schedule req's chunks one round apart; return the 1-based chunk whose
        round signaled readiness, or None. From chunk admit_at on, decode has
        admitted the request."""
        chunk, signaled = 0, None
        while req.extend_end < len(req.origin_input_ids):
            chunk += 1
            if chunk == admit_at:
                req.pending_bootstrap = False
            self.schedule(req, tokens)
            if signaled is None and req.disagg_kv_sender.signal_decode_readiness.called:
                signaled = chunk
            self.clock.now += interval
        return signaled

    def test_signals_at_last_round_whose_remaining_prefill_covers_handshake(self):
        # After scheduling chunk c of 10 at 1 s rounds with a 2 s lead, 12 - c
        # seconds of prefill remain. Chunk 9 is the last round covering a 2.5 s
        # handshake; a 1 s handshake stays covered, so the final result signals.
        def steady():
            self.prime(handshakes=[2.5, 2.5], interval=1.0, lead=2.0)

        def first_handshake_per_endpoint():
            # Kept as an estimate, the 100 s connection setup would signal at chunk 1.
            self.prime(handshakes=[100.0, 1.0], interval=1.0, lead=2.0)
            # A room that decode ranks share is the first with each new one among them.
            self.pacer.on_bootstrap_done(
                _paced_req(
                    "fan-in",
                    input_len=1,
                    handshake=100.0,
                    endpoints=(("decode", 1), ("decode", 2)),
                )
            )

        def slow_startup():
            # The first requests also pay compilation; with a mean, their round
            # and lead would keep later requests signaling early.
            self.prime(handshakes=[2.5, 2.5], interval=30.0, lead=60.0)
            for _ in range(2):
                self.prime(handshakes=[], interval=1.0, lead=2.0)

        def admitted_mid_prefill():
            # Decode admits these at chunk 3. Their later chunks must still move
            # the lead's start, or the lead would make later requests signal late.
            steady()
            for i in range(2):
                req = _paced_req(f"admitted-{i}", input_len=10 * PACED_CHUNK)
                self.rounds_until_signal(req, interval=1.0, admit_at=3)
                self.clock.now += 2.0 - 1.0
                self.pacer.on_prefill_finished(req)
                self.pacer.on_round([])

        for setup, chunk in (
            (steady, 9),
            (first_handshake_per_endpoint, None),
            (slow_startup, 9),
            (admitted_mid_prefill, 9),
        ):
            with self.subTest(setup.__name__):
                self.reset()
                setup()
                req = _paced_req("long", input_len=10 * PACED_CHUNK)
                self.assertEqual(self.rounds_until_signal(req, interval=1.0), chunk)
                self.assertEqual(
                    req.disagg_kv_sender.signal_decode_readiness.call_count,
                    0 if chunk is None else 1,
                )

    def test_signals_before_first_forward_without_estimates_or_short_prefill(self):
        with self.subTest("no estimates yet"):
            req = _paced_req("cold", input_len=10 * PACED_CHUNK)
            self.assertEqual(self.rounds_until_signal(req, interval=1.0), 1)
        with self.subTest("prefill shorter than the handshake"):
            self.prime(handshakes=[10.0, 10.0], interval=1.0, lead=2.0)
            req = _paced_req("short", input_len=3 * PACED_CHUNK)
            self.assertEqual(self.rounds_until_signal(req, interval=1.0), 1)

    def test_pp_drops_handshakes_decode_registered_after_finish(self):
        """Under PP any stage's readiness admits a room, so when decode registers
        only after PP0's final result another stage's message may admit it and
        PP0 sees a residual. Such samples would pull H toward zero; without PP,
        and with registration before the finish, the sample is the handshake."""
        for pipelined, registered_at, kept in (
            (True, 6.0, False),
            (True, 4.0, True),
            (False, 6.0, True),
        ):
            with self.subTest(pipelined=pipelined, registered_at=registered_at):
                self.reset(pipelined=pipelined)
                self.prime(handshakes=[2.5, 2.5], interval=1.0, lead=2.0)
                self.clock.now = 5.0
                for i in range(10):
                    req = _paced_req(
                        f"late-{i}",
                        input_len=PACED_CHUNK,
                        handshake=0.001,
                        registered_at=registered_at,
                    )
                    self.pacer.on_prefill_finished(req)
                    self.pacer.on_bootstrap_done(req)
                self.pacer.on_round([])
                # 2.5 s handshake: signal at chunk 9 of 10; 1 ms: never by round.
                req = _paced_req("long", input_len=10 * PACED_CHUNK)
                self.assertEqual(
                    self.rounds_until_signal(req, interval=1.0), None if kept else 9
                )

    def test_remaining_chunks_follow_dynamic_chunk_sizes(self):
        # PP dynamic chunking shrinks continuation chunks to 50 tokens; with 1 s
        # rounds, a 2 s lead and a 2.5 s handshake the request must signal once
        # at most one 50-token chunk is left, not one 100-token chunk.
        self.reset(next_chunk_tokens=lambda prefix_len: PACED_CHUNK // 2)
        self.prime(handshakes=[2.5, 2.5], interval=1.0, lead=2.0)
        req = _paced_req("dynamic", input_len=10 * PACED_CHUNK)
        chunk = self.rounds_until_signal(req, interval=1.0, tokens=PACED_CHUNK // 2)
        self.assertEqual(chunk * (PACED_CHUNK // 2), 9.5 * PACED_CHUNK)


class _PacedPrefillScheduler(SchedulerDisaggregationPrefillMixin, SchedulerPPMixin):
    """The prefill loops' batch selection, without a model or the rest of the
    scheduler."""


class TestDecodeReadinessWiring(CustomTestCase):
    """Both prefill loops hand each scheduled batch to the pacer before it
    launches, and finalized bootstraps feed the handshake estimate; without
    either, just_in_time silently degrades to another policy's timing."""

    def scheduler_with_cold_pacer(self, req):
        s = _PacedPrefillScheduler()
        s.enable_hicache_storage = False
        s.disagg_prefill_bootstrap_queue = SimpleNamespace(
            readiness_pacer=DecodeReadinessPacer(chunk_tokens=PACED_CHUNK)
        )
        s.dp_attn_adapter = Mock()
        s.get_new_batch_prefill = Mock(
            return_value=NextBatchPlan(
                batch_to_run=SimpleNamespace(reqs=[req]),
                running_batch=SimpleNamespace(batch_is_full=False),
            )
        )
        return s

    def test_scheduled_batch_reaches_pacer_before_launch(self):
        req = _paced_req("r", input_len=PACED_CHUNK)
        s = self.scheduler_with_cold_pacer(req)
        # prefill_start's readiness hook, on the same path, reads the policy.
        enter_scope(self, published_topology())
        s.scheduler_stage_metrics = None
        s.process_pending_chunked_abort = Mock()
        s._process_hicache_events = Mock()
        s.resolve_waiting_queue_bootstrap = Mock()
        s.process_prefill_chunk = Mock()
        order = []
        req.disagg_kv_sender.signal_decode_readiness = lambda: order.append("ready")
        # The last step before the batch goes back to the loop to launch.
        s.dp_attn_adapter.maybe_prepare_mlp_sync_batch = lambda batch: order.append(
            "launch"
        )
        s.get_next_disagg_prefill_batch_to_run(
            running_batch=SimpleNamespace(batch_is_full=False), last_batch=None
        )
        self.assertEqual(order, ["ready", "launch"])

    def test_pp_scheduled_batch_reaches_pacer_before_launch(self):
        req = _paced_req("r", input_len=PACED_CHUNK)
        s = self.scheduler_with_cold_pacer(req)
        enter_scope(self, published_topology(pp_size=2))
        s.init_pp_loop_state = Mock()
        s.increment_scheduler_iterations = Mock()
        # The loop splits stages by the model's KV source layers; not a DSA model.
        s.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"])
        )
        s.pp_loop_size = 1
        s.pause_state = PauseState()
        s.pp_group = SimpleNamespace(is_last_rank=True, cpu_group=object())
        s.enable_unified_cache_external_linker = False
        s.running_mbs = [SimpleNamespace(batch_is_full=False)]
        s.last_mbs = [None]
        s.mbs = [None]
        s.launch_event = None
        s._pp_ingest_requests = Mock(return_value=[])
        s.process_bootstrapped_queue = Mock()
        s.process_pending_chunked_abort = Mock()
        s._pp_pd_get_prefill_transferred_ids = Mock(return_value=[])
        s._pp_commit_comm_work = Mock()
        s.process_prefill_chunk = Mock()
        s._process_hicache_events = Mock()
        # Stop the infinite loop right after admission, before any launch.
        s.dp_attn_adapter.maybe_prepare_mlp_sync_batch.side_effect = StopIteration
        with (
            envs.SGLANG_ENABLE_PP_PD_PREFILL_EARLY_SEND.override(False),
            envs.SGLANG_ENABLE_PP_PD_LOCAL_RESULT.override(False),
            # Every stage votes the same in the loop's startup early-send vote.
            patch(
                "torch.distributed.all_gather_object",
                side_effect=lambda votes, vote, **kw: votes.__setitem__(
                    slice(None), [vote, vote]
                ),
            ),
            self.assertRaises(StopIteration),
        ):
            s.event_loop_pp_disagg_prefill()
        req.disagg_kv_sender.signal_decode_readiness.assert_called_once()

    def test_finalized_bootstrap_feeds_handshake_estimate(self):
        clock = _Clock()
        # The request already holds a metadata buffer; sizing its sender is not
        # under test.
        queue = SimpleNamespace(
            readiness_pacer=DecodeReadinessPacer(chunk_tokens=PACED_CHUNK, clock=clock),
            ensure_metadata_buffer=lambda req: True,
            init_sender=Mock(),
        )
        for _ in range(2):
            req = _paced_req("r", input_len=PACED_CHUNK, handshake=0.5)
            req.time_stats = Mock()
            self.assertTrue(PrefillBootstrapQueue.finalize_bootstrap(queue, req))
        # The only other estimates: a 1 s round and a 1 s lead.
        pacer = queue.readiness_pacer
        warm = _paced_req("warm", input_len=PACED_CHUNK)
        pacer.on_round([warm])
        clock.now += 1.0
        pacer.on_round([_paced_req("busy", input_len=1, pending=False)])
        pacer.on_prefill_finished(warm)
        pacer.on_round([])
        # 10 s of prefill remain against a 0.5 s handshake; with no handshake
        # estimate the request would signal at once.
        req = _paced_req("long", input_len=10 * PACED_CHUNK)
        req.extend_end = PACED_CHUNK
        pacer.on_round([req])
        req.disagg_kv_sender.signal_decode_readiness.assert_not_called()

    def test_bootstrap_after_held_send_feeds_handshake_estimate(self):
        """A parked request whose last send the KV manager held until decode's
        destination arrived skips finalize_bootstrap; its handshake still
        counts."""
        pacer = Mock()
        scheduler = SchedulerDisaggregationPrefillMixin()
        scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(
            readiness_pacer=pacer
        )
        req = _paced_req("r", input_len=PACED_CHUNK, handshake=0.5)
        req.time_stats = Mock()
        scheduler.finish_bootstrap_after_send(req)
        pacer.on_bootstrap_done.assert_called_once_with(req)
        self.assertFalse(req.pending_bootstrap)


class _StreamEvent:
    def __init__(self):
        self.recorded_on = None
        self.synchronized = 0

    def record(self, stream=None):
        self.recorded_on = stream

    def synchronize(self):
        self.synchronized += 1


class _TestBootstrapQueue(PrefillBootstrapQueue):
    def __init__(self, scheduler, kv_manager, allocator):
        self.scheduler = scheduler
        self.kv_manager = kv_manager
        self.req_to_metadata_buffer_idx_allocator = allocator
        self.queue = IndexedReqList(ListKind.PD_BOOTSTRAP)


class _TestMooncakeKVManager(MooncakeKVManager):
    def __init__(
        self,
        *,
        wire,
        assert_unlocked,
        policy="early",
        page_size=4,
        kv_shard_size=1,
        kv_shard_rank=0,
        attn_cp_size=1,
        attn_cp_rank=0,
        all_cp_ranks=False,
        is_dummy_cp_rank=False,
    ):
        self.server_args = SimpleNamespace(enable_pd_role_switch=False)
        self.customized_info_enabled = False
        self.exchange_aux_item_lens = False
        self.local_ip = "prefill"
        self.rank_port = 1 + attn_cp_rank + kv_shard_rank
        self.kv_args = SimpleNamespace(
            aux_data_ptrs=[],
            aux_item_lens=[],
            page_size=page_size,
            state_types=[StateType.MAMBA],
            state_sub_pools=[None],
            state_item_lens=[[16]],
        )
        self.kv_item_lens_sum = 32
        self.reports_transfer_latency = True
        self._success_times = {}
        self.request_status = {}
        self._status_lock = threading.Lock()
        self._closed_rooms = {}
        self.failure_lock = threading.Lock()
        self.failure_records = {}
        self.waiting_timeout = 5
        self.bootstrap_timeout = 3
        self.req_to_decode_prefix_len = {}
        self.transfer_infos = {}
        self._deferred_ack_targets = {}
        self._deferred_ack_poisoned_rooms = set()
        self.defer_decode_allocation = policy != "early"
        self.deferred_bootstrap = DeferredBootstrap(8) if policy != "early" else None
        self.enable_trace = False
        self.enable_staging = False
        self.enable_room_queue_sharding = False
        self.is_mla_backend = False
        self._kv_replica_factor = 1
        self.kv_shard_size = kv_shard_size
        self.kv_shard_rank = kv_shard_rank
        self.kv_shard_state_peer_only = False
        self.attn_cp_size = attn_cp_size
        self.attn_cp_rank = attn_cp_rank
        self.enable_all_cp_ranks_for_transfer = all_cp_ranks
        self.is_dummy_cp_rank = is_dummy_cp_rank
        self._staging_outstanding = defaultdict(int)
        self._staging_lock = threading.Lock()
        self._prefill_unique_rank = Mock(return_value=0)
        self.get_session_id = Mock(return_value="prefill-session")

        def send_locked(endpoint, msg, **kw):
            assert_unlocked(self._status_lock.locked())
            wire.append((endpoint, msg))

        self._send_multipart_locked = send_locked
        attach_mooncake_transport(self, Mock(), sessions=("decode:5", "decode:6"))


class _TestNixlKVManager(NixlKVManager):
    def __init__(self, *, page_size=4):
        self.server_args = SimpleNamespace(enable_pd_role_switch=False)
        self.request_status = {}
        self.transfer_infos = {}
        self.req_to_decode_prefix_len = {}
        self._status_lock = threading.Lock()
        self._closed_rooms = {}
        self._staging_lock = threading.Lock()
        self._staging_outstanding = defaultdict(int)
        self._deferred_ack_targets = {}
        self._deferred_ack_poisoned_rooms = set()
        self.deferred_bootstrap = None
        self.defer_decode_allocation = False
        self.failure_lock = threading.Lock()
        self.failure_records = {}
        self.is_mla_backend = False
        self.is_dummy_cp_rank = False
        self.enable_staging = False
        self.enable_unified_memory = False
        self.kv_buffer_tensors = None
        self.kv_shard_size = 1
        self.kv_shard_rank = 0
        self.enable_all_cp_ranks_for_transfer = False
        self.sender_trace_module = None
        self.bootstrap_timeout = 5
        self.kv_args = SimpleNamespace(
            page_size=page_size,
            state_types=[],
            state_sub_pools=[],
            state_item_lens=[],
        )
        attach_nixl_transport(
            self,
            SimpleNamespace(add_remote_agent=lambda metadata: metadata.decode("ascii")),
            peers=("peer-0",),
        )


class TestEarlyCachedPrefixOnTransferInfo(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy", page_size=4), role="tokenizer")
        self.wire = deque()

    def _mooncake_manager(self, **kwargs):
        return _TestMooncakeKVManager(
            wire=self.wire,
            assert_unlocked=lambda locked: self.assertFalse(
                locked,
                "send_kv_status_message called while holding _status_lock",
            ),
            **kwargs,
        )

    def _puts(self, mgr):
        puts = []
        mgr.disaggregation_mode = DisaggregationMode.PREFILL
        mgr.transfer_queues = [
            SimpleNamespace(
                put=lambda chunk: puts.append((chunk, threading.current_thread()))
            )
        ]
        return puts

    def _receive_on_bootstrap_thread(self, mgr, msg):
        def recv_multipart():
            mgr._stopped = True
            return msg

        mgr.server_socket = SimpleNamespace(recv_multipart=recv_multipart)
        mgr._stopped = False
        mgr._worker_threads = []
        mgr.start_prefill_thread()
        mgr._worker_threads[0].join(5)
        self.assertFalse(mgr._worker_threads[0].is_alive())

    def _scheduler_and_req(
        self,
        mgr,
        *,
        room=1,
        total_tokens=16,
        prefix_len=8,
        host_hit_length=0,
        protected_len=None,
        page_size=4,
        sender_cls=MooncakeKVSender,
        backend=TransferBackend.MOONCAKE,
    ):
        sender = sender_cls(mgr, "prefill:8998", room)
        req = Req(
            f"req-{room}",
            "",
            list(range(total_tokens)),
            SamplingParams(max_new_tokens=4),
            bootstrap_host="10.0.0.1",
            bootstrap_room=room,
        )
        req.disagg_kv_sender = sender
        req.pending_bootstrap = True
        req.prefill_attempt_count = 1
        req.prefix_len = prefix_len
        req.host_hit_length = host_hit_length
        req.extend_end = total_tokens
        req.metadata_buffer_index = 0
        req.kv.req_pool_idx = 0
        req.kv.kv_allocated_len = total_tokens
        req.kv.protect_prefix(prefix_len if protected_len is None else protected_len)

        scheduler = SchedulerDisaggregationPrefillMixin()
        scheduler._pp_pd_local_result_on = False
        scheduler.rust_server = None
        scheduler.disaggregation_mode = DisaggregationMode.PREFILL
        scheduler.transfer_backend = backend
        scheduler.enable_staging = False
        scheduler.kv_checksum_computer = None
        scheduler.scheduler_stage_metrics = None
        scheduler.forward_stream = "forward_stream"
        scheduler.device_module = SimpleNamespace(
            Event=_StreamEvent,
            current_stream=lambda: "schedule_stream",
        )
        # Token t maps to physical token 40 + t (pages [10, 11, 12, 13, ...]).
        row = torch.arange(40, 40 + total_tokens, dtype=torch.int32).view(1, -1)
        scheduler.req_to_token_pool = SimpleNamespace(
            req_to_token=row,
            state_sub_pool="mamba",
            req_index_to_mamba_index_mapping=torch.tensor([3], dtype=torch.int32),
            available_size=lambda: 1,
        )
        scheduler.token_to_kv_pool_allocator = SimpleNamespace(
            page_size=page_size,
            storage=None,
            translate_kv_indices_for_transfer=lambda x: x,
            state_ids=lambda sub_pool: SimpleNamespace(ids=lambda slots: slots),
        )
        scheduler.tree_cache = SimpleNamespace(
            supports_prefix_sharing=lambda: True,
            supports_mamba=lambda: False,
            finish=Mock(),
        )
        scheduler.disagg_metadata_buffers = SimpleNamespace(set_buf=Mock())
        scheduler.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
        scheduler.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        scheduler.disagg_prefill_transfer_queue = IndexedReqList(ListKind.PD_SENDING)
        scheduler.attn_cp_cpu_group = None
        scheduler.attn_tp_cpu_group = None
        scheduler.output_streamer = Mock()
        scheduler.metrics_reporter = SimpleNamespace(
            enable_metrics=False,
            report_prefill_stats=Mock(),
            kv_transfer_latency_ms=0.0,
            kv_transfer_speed_gb_s=0.0,
        )
        scheduler.maybe_send_health_check_signal = Mock()
        scheduler.spec_algorithm = SimpleNamespace(is_eagle=lambda: False)
        scheduler.batch_result_processor = SimpleNamespace(
            snapshot_auxiliary_output_starts=Mock(return_value=[]),
            move_logprobs_to_cpu=Mock(),
            consume_auxiliary_output=Mock(),
            _maybe_collect_customized_info=Mock(),
        )
        scheduler.req_to_metadata_buffer_idx_allocator = ReqToMetadataIdxAllocator(4)
        scheduler.req_to_metadata_buffer_idx_allocator.free_slots.remove(0)
        scheduler.request_retirer = release_only_retirer(scheduler.tree_cache)
        scheduler._release_mm_inputs = Mock()
        scheduler.chunked_req = None
        scheduler.disagg_prefill_bootstrap_queue = _TestBootstrapQueue(
            scheduler, mgr, scheduler.req_to_metadata_buffer_idx_allocator
        )
        return scheduler, req, sender

    @staticmethod
    def _transfer_msg(room=1, decode_prefix_len=0, dst_pages=(100, 101, 102, 103)):
        dst_bytes = np.asarray(dst_pages, dtype=np.int32).tobytes()
        return [
            str(room).encode("ascii"),
            b"decode",
            b"2",
            b"decode:5",
            dst_bytes,
            b"0",
            b"",
            b"1",
            str(decode_prefix_len).encode("ascii"),
        ]

    @staticmethod
    def _chunk_pages(chunk):
        pages = chunk.prefill_kv_indices
        if isinstance(pages, torch.Tensor):
            return pages.cpu().numpy().tolist()
        return np.asarray(pages).tolist()

    def test_bootstrap_thread_queues_held_prefix_during_inflight_forward(self):
        for policy, with_aux_output in (
            ("early", False),
            ("prefill_start", False),
            ("prefill_start", True),
        ):
            with (
                self.subTest(policy=policy, with_aux_output=with_aux_output),
                get_context().override_server_args(
                    disaggregation_decode_allocation_policy=policy,
                    disable_overlap_schedule=False,
                ),
                envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True),
                patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache"),
                patch(
                    "sglang.srt.disaggregation.utils._all_reduce_polls",
                    side_effect=lambda polls, group: polls,
                ),
            ):
                mgr = self._mooncake_manager(policy=policy)
                puts = self._puts(mgr)
                scheduler, req, sender = self._scheduler_and_req(mgr)
                move([req], scheduler.prefill_launched_reqs)
                batch = SimpleNamespace(
                    reqs=[req],
                    chunked_req=None,
                    spec_info=None,
                    prefill_stats=None,
                    dp_cooperation_info=None,
                    is_prefill_only=False,
                )
                scheduler.signal_prefill_start_decode_readiness(batch)

                # Pre-forward staging holds [0, 8) (pages [10, 11]) in SendRecord.held.
                scheduler.maybe_send_cached_prefix(req, allow_send=True)
                self.assertTrue(req.cached_prefix_sent_on_transfer_info)
                self.assertEqual(req.early_send_prefix_end, 8)
                self.assertEqual(puts, [])
                self.assertEqual(mgr.send_counts(1), (1, 0))

                # Real bootstrap thread receives TRANSFER_INFO while forward is in flight.
                self._receive_on_bootstrap_thread(
                    mgr, self._transfer_msg(room=1, decode_prefix_len=0)
                )
                self.assertEqual(len(puts), 1)
                prefix_chunk, enqueue_thread = puts[0]
                self.assertIsNot(enqueue_thread, threading.current_thread())
                self.assertFalse(prefix_chunk.is_last_chunk)
                self.assertIsNone(prefix_chunk.prefill_aux_index)
                self.assertIsNone(prefix_chunk.state_indices)
                self.assertEqual(self._chunk_pages(prefix_chunk), [10, 11])
                self.assertEqual(prefix_chunk.index_slice, slice(0, 2))
                self.assertEqual(prefix_chunk.num_kv_tokens, 8)
                self.assertIsNotNone(prefix_chunk.wait_event)
                self.assertEqual(prefix_chunk.wait_event.recorded_on, "forward_stream")
                self.assertIsNotNone(prefix_chunk.indices_event)
                self.assertEqual(
                    prefix_chunk.indices_event.recorded_on, "schedule_stream"
                )

                # Under early policy, forward result parks until transfer-queue poll;
                # under prefill_start, send_kv_on_transfer_info queues only the suffix
                # [8, 16) immediately without re-sending [0, 8).
                result = GenerationBatchResult(
                    next_token_ids=torch.tensor([42]),
                    auxiliary_host_output=object() if with_aux_output else None,
                )
                scheduler.process_batch_result_disagg_prefill(batch, result)
                if policy == "early":
                    self.assertEqual(len(puts), 1)
                    self.assertTrue(req.pending_bootstrap)
                    self.assertEqual(
                        scheduler.process_disagg_prefill_transfer_queue(), []
                    )
                else:
                    self.assertEqual(len(puts), 2)
                    self.assertTrue(req.kv_sent_on_transfer_info)
                    self.assertEqual(
                        scheduler.process_disagg_prefill_transfer_queue(), []
                    )
                self.assertFalse(req.pending_bootstrap)
                self.assertEqual(len(puts), 2)
                suffix_chunk, suffix_thread = puts[1]
                self.assertIs(suffix_thread, threading.current_thread())
                self.assertTrue(suffix_chunk.is_last_chunk)
                self.assertEqual(suffix_chunk.prefill_aux_index, 0)
                self.assertEqual(self._chunk_pages(suffix_chunk), [12, 13])
                self.assertEqual(suffix_chunk.index_slice, slice(2, 4))
                self.assertEqual(suffix_chunk.num_kv_tokens, 8)
                self.assertEqual(
                    [np.asarray(s).tolist() for s in suffix_chunk.state_indices], [[3]]
                )

                # Conclude transfer and verify transfer metrics include both prefix and suffix.
                mgr.conclude_transfer(
                    bootstrap_room=1, status=KVPoll.Success, targets=[DECODE]
                )
                with patch(
                    "sglang.srt.managers.scheduler_components.request_retirer.release_kv_cache"
                ):
                    done = scheduler.process_disagg_prefill_transfer_queue()
                self.assertEqual(done, [req])
                metric = sender.get_transfer_metric()
                # 4 KV pages * 32 bytes + 1 Mamba row * 16 bytes = 144 bytes.
                self.assertEqual(metric.transfer_total_bytes, 4 * 32 + 16)
                self.assertIsNotNone(metric.transfer_latency_s)
                self.assertGreaterEqual(metric.transfer_latency_s, 0.0)

    def test_decode_prefix_len_slicing_dropping_and_race_with_ready_room(self):
        # (decode_prefix_len, transfer_info_before_stage, expected_prefix, expected_suffix, total_kv_pages)
        cases = (
            (0, False, ([10, 11], slice(0, 2), 8), ([12, 13], slice(2, 4), 8), 4),
            (4, False, ([11], slice(0, 1), 4), ([12, 13], slice(1, 3), 8), 3),
            (8, False, None, ([12, 13], slice(0, 2), 8), 2),
            (12, False, None, ([13], slice(0, 1), 4), 1),
            (16, False, None, ([], slice(0, 0), 0), 0),
            # Race where TransferInfo arrived between resolve_waiting_queue_bootstrap and run_batch.
            (4, True, ([11], slice(0, 1), 4), ([12, 13], slice(1, 3), 8), 3),
            (8, True, None, ([12, 13], slice(0, 2), 8), 2),
        )
        for room, (
            decode_prefix_len,
            ti_first,
            expected_prefix,
            expected_suffix,
            expected_kv_pages,
        ) in enumerate(cases, start=1):
            with (
                self.subTest(
                    decode_prefix_len=decode_prefix_len, transfer_info_first=ti_first
                ),
                get_context().override_server_args(
                    disaggregation_decode_allocation_policy="early",
                    disable_overlap_schedule=True,
                ),
                envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True),
                patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache"),
                patch(
                    "sglang.srt.disaggregation.utils._all_reduce_polls",
                    side_effect=lambda polls, group: polls,
                ),
            ):
                mgr = self._mooncake_manager(policy="early")
                puts = self._puts(mgr)
                scheduler, req, sender = self._scheduler_and_req(mgr, room=room)
                ti = self._transfer_msg(room=room, decode_prefix_len=decode_prefix_len)
                if ti_first:
                    self._receive_on_bootstrap_thread(mgr, ti)
                    scheduler.maybe_send_cached_prefix(req, allow_send=True)
                else:
                    scheduler.maybe_send_cached_prefix(req, allow_send=True)
                    self._receive_on_bootstrap_thread(mgr, ti)

                if expected_prefix is None:
                    self.assertEqual(puts, [])
                    self.assertEqual(mgr.send_counts(room), (0, 0))
                else:
                    self.assertEqual(len(puts), 1)
                    p_chunk, _ = puts[0]
                    self.assertFalse(p_chunk.is_last_chunk)
                    self.assertEqual(
                        (
                            self._chunk_pages(p_chunk),
                            p_chunk.index_slice,
                            p_chunk.num_kv_tokens,
                        ),
                        expected_prefix,
                    )
                    self.assertEqual(mgr.send_counts(room), (1, 0))

                move([req], scheduler.disagg_prefill_transfer_queue)
                scheduler.process_disagg_prefill_transfer_queue()
                self.assertFalse(req.pending_bootstrap)
                self.assertEqual(len(puts), 1 if expected_prefix is None else 2)
                s_chunk, _ = puts[-1]
                self.assertTrue(s_chunk.is_last_chunk)
                self.assertEqual(
                    (
                        self._chunk_pages(s_chunk),
                        s_chunk.index_slice,
                        s_chunk.num_kv_tokens,
                    ),
                    expected_suffix,
                )
                self.assertEqual(
                    sender.get_transfer_metric().transfer_total_bytes,
                    expected_kv_pages * 32 + 16,
                )

    def test_invalid_decode_prefix_len_fails_room_and_notifies_outside_status_lock(
        self,
    ):
        for label, setup_fn in (
            (
                "unaligned",
                lambda mgr, room: self._receive_on_bootstrap_thread(
                    mgr, self._transfer_msg(room=room, decode_prefix_len=6)
                ),
            ),
            (
                "out_of_range",
                lambda mgr, room: self._receive_on_bootstrap_thread(
                    mgr, self._transfer_msg(room=room, decode_prefix_len=20)
                ),
            ),
            (
                "peer_mismatch",
                lambda mgr, room: (
                    mgr._on_transfer(
                        MooncakeTransferInfo(
                            room=room,
                            endpoint="decode",
                            dst_port=2,
                            mooncake_session_id="decode:5",
                            dst_kv_indices=np.array([1, 2], dtype=np.int32),
                            dst_aux_index=0,
                            dst_state_indices=[],
                            required_dst_info_num=2,
                            is_dummy=False,
                            decode_prefix_len=0,
                        )
                    ),
                    mgr._on_transfer(
                        MooncakeTransferInfo(
                            room=room,
                            endpoint="decode",
                            dst_port=3,
                            mooncake_session_id="decode:6",
                            dst_kv_indices=np.array([1, 2], dtype=np.int32),
                            dst_aux_index=0,
                            dst_state_indices=[],
                            required_dst_info_num=2,
                            is_dummy=False,
                            decode_prefix_len=4,
                        )
                    ),
                ),
            ),
            (
                "peer_none_vs_nonzero",
                lambda mgr, room: (
                    mgr._on_transfer(
                        MooncakeTransferInfo(
                            room=room,
                            endpoint="decode",
                            dst_port=2,
                            mooncake_session_id="decode:5",
                            dst_kv_indices=np.array([1, 2], dtype=np.int32),
                            dst_aux_index=0,
                            dst_state_indices=[],
                            required_dst_info_num=2,
                            is_dummy=False,
                            decode_prefix_len=None,
                        )
                    ),
                    mgr._on_transfer(
                        MooncakeTransferInfo(
                            room=room,
                            endpoint="decode",
                            dst_port=3,
                            mooncake_session_id="decode:6",
                            dst_kv_indices=np.array([1, 2], dtype=np.int32),
                            dst_aux_index=0,
                            dst_state_indices=[],
                            required_dst_info_num=2,
                            is_dummy=False,
                            decode_prefix_len=4,
                        )
                    ),
                ),
            ),
        ):
            with (
                self.subTest(case=label),
                get_context().override_server_args(
                    disaggregation_decode_allocation_policy="early",
                    disable_overlap_schedule=True,
                ),
                get_parallel().override(tp_rank=0),
                envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True),
                patch(
                    "sglang.srt.disaggregation.utils._all_reduce_polls",
                    side_effect=lambda polls, group: polls,
                ),
            ):
                self.wire.clear()
                mgr = self._mooncake_manager(policy="early")
                puts = self._puts(mgr)
                scheduler, req, _ = self._scheduler_and_req(mgr, room=7)
                scheduler.maybe_send_cached_prefix(req, allow_send=True)
                self.assertEqual(mgr.send_counts(7), (1, 0))

                setup_fn(mgr, 7)

                self.assertEqual(puts, [])
                self.assertEqual(mgr.send_counts(7), (0, 0))
                self.assertEqual(mgr.request_status.get(7), KVPoll.Failed)
                self.assertTrue(len(self.wire) >= 1)
                for _, frames in self.wire:
                    status = mgr.parse_legacy_kv_status(frames)
                    self.assertEqual(status.status, int(KVPoll.Failed))

                move([req], scheduler.disagg_prefill_transfer_queue)
                with patch(
                    "sglang.srt.managers.scheduler_components.request_retirer.release_kv_cache"
                ):
                    scheduler.process_disagg_prefill_transfer_queue()
                self.assertIsInstance(req.finished_reason, FINISH_ABORT)
                self.assertEqual(list(scheduler.disagg_prefill_transfer_queue), [])

    def test_cp_all_ranks_dummy_cp_rank_and_kv_sharding(self):
        # 1. CP all-rank filtering (attn_cp_size=2): total=16 (4 pages), cached_end=8 (2 pages).
        for cp_rank, decode_prefix_len, exp_prefix, exp_suffix, exp_kv_pages in (
            # decode_prefix_len=0 -> total_pages=4: rank 0 owns [0,2), rank 1 owns [2,4).
            (0, 0, ([10, 11], slice(0, 2)), ([], slice(2, 2)), 2),
            (1, 0, None, ([12, 13], slice(2, 4)), 2),
            # decode_prefix_len=4 -> total_pages=3: rank 0 owns [0,2), rank 1 owns [2,3).
            (0, 4, ([11], slice(0, 1)), ([12], slice(1, 2)), 2),
            (1, 4, None, ([13], slice(2, 3)), 1),
        ):
            with (
                self.subTest(
                    mode="cp_all_ranks",
                    cp_rank=cp_rank,
                    decode_prefix_len=decode_prefix_len,
                ),
                get_context().override_server_args(
                    disaggregation_decode_allocation_policy="early",
                    disable_overlap_schedule=True,
                ),
                envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True),
                patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache"),
                patch(
                    "sglang.srt.disaggregation.utils._all_reduce_polls",
                    side_effect=lambda polls, group: polls,
                ),
            ):
                mgr = self._mooncake_manager(
                    attn_cp_size=2, attn_cp_rank=cp_rank, all_cp_ranks=True
                )
                puts = self._puts(mgr)
                scheduler, req, sender = self._scheduler_and_req(mgr, room=11)
                scheduler.maybe_send_cached_prefix(req, allow_send=True)
                self._receive_on_bootstrap_thread(
                    mgr,
                    self._transfer_msg(room=11, decode_prefix_len=decode_prefix_len),
                )
                if exp_prefix is None:
                    self.assertEqual(puts, [])
                    self.assertEqual(mgr.send_counts(11), (0, 0))
                else:
                    self.assertEqual(len(puts), 1)
                    self.assertEqual(
                        (self._chunk_pages(puts[0][0]), puts[0][0].index_slice),
                        exp_prefix,
                    )
                move([req], scheduler.disagg_prefill_transfer_queue)
                scheduler.process_disagg_prefill_transfer_queue()
                self.assertEqual(len(puts), 1 if exp_prefix is None else 2)
                last_chunk = puts[-1][0]
                self.assertTrue(last_chunk.is_last_chunk)
                self.assertEqual(
                    (self._chunk_pages(last_chunk), last_chunk.index_slice),
                    exp_suffix,
                )
                self.assertEqual(
                    sender.get_transfer_metric().transfer_total_bytes,
                    exp_kv_pages * 32 + 16,
                )

        # 2. Dummy CP rank: staged prefix updates Req state without holding chunks,
        # and suffix send reaches is_last_chunk=True -> KVPoll.Success.
        with (
            self.subTest(mode="dummy_cp_rank"),
            get_context().override_server_args(
                disaggregation_decode_allocation_policy="early",
                disable_overlap_schedule=True,
            ),
            envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True),
            patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache"),
            patch(
                "sglang.srt.disaggregation.utils._all_reduce_polls",
                side_effect=lambda polls, group: polls,
            ),
        ):
            mgr = self._mooncake_manager(
                attn_cp_size=2, attn_cp_rank=1, is_dummy_cp_rank=True
            )
            puts = self._puts(mgr)
            scheduler, req, sender = self._scheduler_and_req(mgr, room=12)
            scheduler.maybe_send_cached_prefix(req, allow_send=True)
            self.assertTrue(req.cached_prefix_sent_on_transfer_info)
            self.assertEqual(req.early_send_prefix_end, 8)
            self.assertEqual(puts, [])
            self.assertEqual(mgr.send_counts(12), (0, 0))
            move([req], scheduler.disagg_prefill_transfer_queue)
            scheduler.process_disagg_prefill_transfer_queue()
            self.assertFalse(req.pending_bootstrap)
            self.assertEqual(puts, [])
            self.assertEqual(mgr.request_status[12], KVPoll.Success)

        # 3. KV cache sharding (kv_shard_size=2): pages [10, 11, 12, 13] -> local id = p // 2 on rank p % 2.
        # With prefix_len=4 (only page 10), shard rank 0 sends local page 5 at pos 0; shard rank 1 drops empty prefix.
        for shard_rank, prefix_len, exp_prefix, exp_suffix in (
            (0, 8, ([5], [0]), ([6], [2])),
            (1, 8, ([5], [1]), ([6], [3])),
            (0, 4, ([5], [0]), ([6], [2])),
            (1, 4, None, ([5, 6], [1, 3])),
        ):
            with (
                self.subTest(
                    mode="kv_shard", shard_rank=shard_rank, prefix_len=prefix_len
                ),
                get_context().override_server_args(
                    disaggregation_decode_allocation_policy="early",
                    disable_overlap_schedule=True,
                ),
                envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True),
                patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache"),
                patch(
                    "sglang.srt.disaggregation.utils._all_reduce_polls",
                    side_effect=lambda polls, group: polls,
                ),
            ):
                mgr = self._mooncake_manager(kv_shard_size=2, kv_shard_rank=shard_rank)
                puts = self._puts(mgr)
                scheduler, req, _ = self._scheduler_and_req(
                    mgr, room=13, prefix_len=prefix_len
                )
                scheduler.maybe_send_cached_prefix(req, allow_send=True)
                self._receive_on_bootstrap_thread(
                    mgr, self._transfer_msg(room=13, decode_prefix_len=0)
                )
                if exp_prefix is None:
                    self.assertEqual(puts, [])
                    self.assertEqual(mgr.send_counts(13), (0, 0))
                else:
                    self.assertEqual(len(puts), 1)
                    self.assertEqual(
                        (
                            self._chunk_pages(puts[0][0]),
                            np.asarray(puts[0][0].index_slice).tolist(),
                        ),
                        exp_prefix,
                    )
                move([req], scheduler.disagg_prefill_transfer_queue)
                scheduler.process_disagg_prefill_transfer_queue()
                last_chunk = puts[-1][0]
                self.assertTrue(last_chunk.is_last_chunk)
                self.assertEqual(
                    (
                        self._chunk_pages(last_chunk),
                        np.asarray(last_chunk.index_slice).tolist(),
                    ),
                    exp_suffix,
                )

    def test_nixl_transferring_poll_accepted_only_with_early_cached_prefix(self):
        with (
            get_context().override_server_args(
                disaggregation_decode_allocation_policy="early",
                disable_overlap_schedule=True,
            ),
            envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True),
            patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache"),
            patch(
                "sglang.srt.disaggregation.utils._all_reduce_polls",
                side_effect=lambda polls, group: polls,
            ),
        ):
            mgr = _TestNixlKVManager(page_size=4)
            puts = self._puts(mgr)
            scheduler, req, _ = self._scheduler_and_req(
                mgr,
                room=21,
                sender_cls=NixlKVSender,
                backend=TransferBackend.NIXL,
            )
            scheduler.maybe_send_cached_prefix(req, allow_send=True)
            mgr._on_transfer(
                NixlTransferInfo(
                    room=21,
                    endpoint="127.0.0.1",
                    dst_port=9000,
                    agent_name="peer-0",
                    dst_kv_indices=np.array([100, 101, 102, 103], dtype=np.int32),
                    dst_aux_index=0,
                    dst_state_indices=[],
                    required_dst_info_num=1,
                    is_dummy=False,
                    decode_prefix_len=0,
                )
            )
            self.assertEqual(len(puts), 1)
            # NIXL worker transitions the room to Transferring on the prefix chunk.
            mgr.update_status(21, KVPoll.Transferring)

            move([req], scheduler.disagg_prefill_transfer_queue)
            scheduler.process_disagg_prefill_transfer_queue()
            self.assertFalse(req.pending_bootstrap)
            self.assertEqual(len(puts), 2)
            self.assertTrue(puts[1][0].is_last_chunk)
            self.assertEqual(self._chunk_pages(puts[1][0]), [12, 13])

            # Without cached_prefix_sent_on_transfer_info, Transferring while pending still fails.
            stale_scheduler, stale_req, _ = self._scheduler_and_req(
                mgr,
                room=22,
                sender_cls=NixlKVSender,
                backend=TransferBackend.NIXL,
            )
            mgr.update_status(22, KVPoll.Transferring)
            stale_scheduler.handle_bootstrap_failure = Mock()
            self.assertFalse(
                stale_scheduler.handle_pending_bootstrap(stale_req, KVPoll.Transferring)
            )
            stale_scheduler.handle_bootstrap_failure.assert_called_once_with(stale_req)

    def test_optimistic_yield_withdraws_held_prefix_or_declines_on_peer_race(self):
        # 1. All ranks still Bootstrapping: yield withdraws held chunk and resets Req state.
        for site in ("chunked", "parked"):
            with (
                self.subTest(case="all_withdrawn", site=site),
                get_context().override_server_args(
                    disaggregation_decode_allocation_policy="early",
                    optimistic_prefill_attempts=3,
                    disable_overlap_schedule=True,
                ),
                envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True),
                patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache"),
                patch(
                    "sglang.srt.disaggregation.prefill.release_kv_cache",
                    side_effect=lambda r, *a, **kw: setattr(r.kv, "req_pool_idx", None),
                ),
                patch(
                    "sglang.srt.disaggregation.utils._all_reduce_polls",
                    side_effect=lambda polls, group: polls,
                ),
            ):
                mgr = self._mooncake_manager(policy="early")
                puts = self._puts(mgr)
                scheduler, req, _ = self._scheduler_and_req(mgr, room=31)
                scheduler.processed_tokens_counter = 0
                scheduler.maybe_send_cached_prefix(req, allow_send=True)
                self.assertEqual(mgr.send_counts(31), (1, 0))

                bootstrapped_waiter = FakeReq(
                    rid="waiter", pending_bootstrap=False, finished_reason=None
                )
                move([bootstrapped_waiter], scheduler.waiting_queue)
                if site == "chunked":
                    req.extend_end = 12
                    scheduler.chunked_req = req
                    move([req], scheduler.chunked_reqs)
                    scheduler.process_prefill_chunk(
                        None, SimpleNamespace(batch_is_full=True)
                    )
                else:
                    scheduler.req_to_token_pool.available_size = lambda: 0
                    scheduler.prefill_admission_no_token = False
                    move([req], scheduler.disagg_prefill_transfer_queue)
                    scheduler.process_disagg_prefill_transfer_queue()

                self.assertFalse(req.cached_prefix_sent_on_transfer_info)
                self.assertIsNone(req.early_send_prefix_end)
                self.assertEqual(mgr.send_counts(31), (0, 0))
                self.assertEqual(puts, [])
                self.assertIn(req, list(scheduler.waiting_queue))

                # Arrival of TransferInfo after withdrawal queues no stale chunk.
                self._receive_on_bootstrap_thread(
                    mgr, self._transfer_msg(room=31, decode_prefix_len=0)
                )
                self.assertEqual(puts, [])

        # 2. Peer-already-queued race: peer rank received TransferInfo (vote 0), local rank
        # is still Bootstrapping (or receives TransferInfo during the all-reduce).
        for arrival_during_reduce in (False, True):
            with (
                self.subTest(
                    case="peer_queued_declines_yield",
                    arrival_during_reduce=arrival_during_reduce,
                ),
                get_context().override_server_args(
                    disaggregation_decode_allocation_policy="early",
                    optimistic_prefill_attempts=3,
                    disable_overlap_schedule=True,
                ),
                envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True),
                patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache"),
            ):
                mgr = self._mooncake_manager(policy="early")
                puts = self._puts(mgr)
                scheduler, req, _ = self._scheduler_and_req(mgr, room=32)
                scheduler.attn_tp_cpu_group = "tp"
                scheduler.attn_cp_cpu_group = "cp"
                scheduler.maybe_send_cached_prefix(req, allow_send=True)

                def fake_yield_reduce(flags, cp_group, tp_group):
                    self.assertEqual(cp_group, "cp")
                    self.assertEqual(tp_group, "tp")
                    self.assertEqual(flags, [1])
                    if arrival_during_reduce:
                        self._receive_on_bootstrap_thread(
                            mgr, self._transfer_msg(room=32, decode_prefix_len=4)
                        )
                    return [0]

                bootstrapped_waiter = FakeReq(
                    rid="waiter", pending_bootstrap=False, finished_reason=None
                )
                move([bootstrapped_waiter], scheduler.waiting_queue)
                scheduler.req_to_token_pool.available_size = lambda: 0
                scheduler.prefill_admission_no_token = False
                move([req], scheduler.disagg_prefill_transfer_queue)

                with (
                    patch(
                        "sglang.srt.disaggregation.utils._all_reduce_polls",
                        side_effect=lambda polls, group: polls,
                    ),
                    patch(
                        "sglang.srt.disaggregation.common.conn.all_reduce_attn_tp_cp",
                        side_effect=fake_yield_reduce,
                    ),
                ):
                    scheduler.process_disagg_prefill_transfer_queue()

                # Yield was declined: req remains parked with its staged prefix state intact.
                self.assertIn(req, list(scheduler.disagg_prefill_transfer_queue))
                self.assertTrue(req.cached_prefix_sent_on_transfer_info)
                self.assertEqual(req.early_send_prefix_end, 8)
                if not arrival_during_reduce:
                    self.assertEqual(puts, [])
                    self._receive_on_bootstrap_thread(
                        mgr, self._transfer_msg(room=32, decode_prefix_len=4)
                    )
                self.assertEqual(len(puts), 1)
                self.assertEqual(self._chunk_pages(puts[0][0]), [11])

                with patch(
                    "sglang.srt.disaggregation.utils._all_reduce_polls",
                    side_effect=lambda polls, group: polls,
                ):
                    scheduler.process_disagg_prefill_transfer_queue()
                self.assertFalse(req.pending_bootstrap)
                self.assertEqual(len(puts), 2)
                self.assertEqual(self._chunk_pages(puts[1][0]), [12, 13])

    def test_abort_clears_held_prefix_and_waits_for_dequeued_chunk_drain(self):
        with (
            get_context().override_server_args(
                disaggregation_decode_allocation_policy="early",
                disable_overlap_schedule=True,
            ),
            envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True),
        ):
            # 1. Abort before TransferInfo retires SendRecord.held under _status_lock.
            mgr = self._mooncake_manager(policy="early")
            puts = self._puts(mgr)
            scheduler, req, _ = self._scheduler_and_req(mgr, room=41)
            scheduler.disagg_prefill_early_sent_rids = set()
            scheduler.metrics_reporter.enable_metrics = False
            scheduler.feed_watchdog = Mock()
            scheduler.maybe_send_cached_prefix(req, allow_send=True)
            self.assertIn(41, mgr._send_records)
            req.to_finish = FINISH_ABORT("client abort")
            with patch(
                "sglang.srt.managers.scheduler_components.request_retirer.release_kv_cache"
            ):
                self.assertTrue(scheduler._retire_aborted_prefill_result(req))
            self.assertNotIn(41, mgr._send_records or {})
            self.assertFalse(req.cached_prefix_sent_on_transfer_info)
            self._receive_on_bootstrap_thread(
                mgr, self._transfer_msg(room=41, decode_prefix_len=0)
            )
            self.assertEqual(puts, [])

            # 2. Abort after worker dequeued the early prefix chunk waits for drain
            # before request_retirer.release unlocks KV.
            mgr2 = self._mooncake_manager(policy="early")
            puts2 = self._puts(mgr2)
            scheduler2, req2, _ = self._scheduler_and_req(mgr2, room=42)
            scheduler2.disagg_prefill_early_sent_rids = set()
            scheduler2.metrics_reporter.enable_metrics = False
            scheduler2.feed_watchdog = Mock()
            scheduler2.maybe_send_cached_prefix(req2, allow_send=True)
            self._receive_on_bootstrap_thread(
                mgr2, self._transfer_msg(room=42, decode_prefix_len=0)
            )
            self.assertEqual(len(puts2), 1)
            # Simulate transfer_worker having dequeued the prefix chunk.
            mgr2._add_staging_outstanding(42, 1)
            req2.to_finish = FINISH_ABORT("client abort")
            events = []

            def worker_finishes():
                time.sleep(0.03)
                events.append("worker_drained")
                mgr2._add_staging_outstanding(42, -1, if_counted=True)
                mgr2._pop_staging_outstanding(42)

            worker_thread = threading.Thread(target=worker_finishes)
            worker_thread.start()
            try:
                with patch(
                    "sglang.srt.managers.scheduler_components.request_retirer.release_kv_cache",
                    side_effect=lambda *args, **kwargs: events.append("kv_released"),
                ):
                    self.assertTrue(scheduler2._retire_aborted_prefill_result(req2))
            finally:
                worker_thread.join(5)
            self.assertEqual(events, ["worker_drained", "kv_released"])

    def test_prefill_start_late_transfer_info_queues_suffix_and_rebuilds_on_decode_hit(
        self,
    ):
        """When Decode is busy (prefill forward ends before TransferInfo arrives),
        prefill_start stages suffix [8, 16) behind the held prefix [0, 8):
        - decode_prefix_len=0 queues BOTH prefix and suffix on the bootstrap thread;
        - decode_prefix_len=4 queues sliced prefix [4, 8) on the bootstrap thread
          and drops only the speculative zero-prefix suffix for scheduler rebuild."""
        for decode_prefix_len in (0, 4):
            with (
                self.subTest(decode_prefix_len=decode_prefix_len),
                get_context().override_server_args(
                    disaggregation_decode_allocation_policy="prefill_start",
                    disable_overlap_schedule=True,
                ),
                envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True),
                patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache"),
                patch(
                    "sglang.srt.disaggregation.utils._all_reduce_polls",
                    side_effect=lambda polls, group: polls,
                ),
            ):
                mgr = self._mooncake_manager(policy="prefill_start")
                puts = self._puts(mgr)
                scheduler, req, sender = self._scheduler_and_req(mgr, room=41)
                move([req], scheduler.prefill_launched_reqs)
                batch = SimpleNamespace(
                    reqs=[req],
                    chunked_req=None,
                    spec_info=None,
                    prefill_stats=None,
                    dp_cooperation_info=None,
                    is_prefill_only=False,
                )
                scheduler.signal_prefill_start_decode_readiness(batch)
                scheduler.maybe_send_cached_prefix(req, allow_send=True)
                self.assertEqual(mgr.send_counts(41), (1, 0))

                # Forward completes BEFORE TransferInfo arrives: suffix [8, 16) is
                # staged as a second held chunk.
                result = GenerationBatchResult(next_token_ids=torch.tensor([42]))
                scheduler.process_batch_result_disagg_prefill(batch, result)
                self.assertTrue(req.kv_sent_on_transfer_info)
                self.assertEqual(puts, [])
                self.assertEqual(mgr.send_counts(41), (2, 0))

                # Late TransferInfo lands on the bootstrap thread.
                self._receive_on_bootstrap_thread(
                    mgr,
                    self._transfer_msg(room=41, decode_prefix_len=decode_prefix_len),
                )
                if decode_prefix_len == 0:
                    # Both prefix and suffix are queued immediately on bootstrap thread.
                    self.assertEqual(len(puts), 2)
                    self.assertIsNot(puts[0][1], threading.current_thread())
                    self.assertIsNot(puts[1][1], threading.current_thread())
                    self.assertEqual(self._chunk_pages(puts[0][0]), [10, 11])
                    self.assertEqual(self._chunk_pages(puts[1][0]), [12, 13])
                    self.assertTrue(puts[1][0].is_last_chunk)
                    self.assertEqual(
                        scheduler.process_disagg_prefill_transfer_queue(), []
                    )
                    self.assertFalse(req.pending_bootstrap)
                    self.assertEqual(len(puts), 2)
                    expected_pages = 4
                else:
                    # Prefix [4, 8) queued immediately; zero-prefix suffix dropped & rebuilt.
                    self.assertEqual(len(puts), 1)
                    self.assertIsNot(puts[0][1], threading.current_thread())
                    self.assertEqual(self._chunk_pages(puts[0][0]), [11])
                    self.assertEqual(
                        scheduler.process_disagg_prefill_transfer_queue(), []
                    )
                    self.assertFalse(req.pending_bootstrap)
                    self.assertEqual(len(puts), 2)
                    self.assertIs(puts[1][1], threading.current_thread())
                    self.assertEqual(self._chunk_pages(puts[1][0]), [12, 13])
                    self.assertTrue(puts[1][0].is_last_chunk)
                    expected_pages = 3

                mgr.conclude_transfer(
                    bootstrap_room=41, status=KVPoll.Success, targets=[DECODE]
                )
                with patch(
                    "sglang.srt.managers.scheduler_components.request_retirer.release_kv_cache"
                ):
                    done = scheduler.process_disagg_prefill_transfer_queue()
                self.assertEqual(done, [req])
                self.assertEqual(
                    sender.get_transfer_metric().transfer_total_bytes,
                    expected_pages * 32 + 16,
                )

    def test_empty_page_indices_and_prefetch_reuse_guards(self):
        with (
            get_context().override_server_args(
                disaggregation_decode_allocation_policy="early",
                disable_overlap_schedule=False,
            ),
            envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True),
        ):
            # 1. Empty page_indices leaves Req flags untouched and records no event.
            mgr = self._mooncake_manager(policy="early")
            scheduler, req, sender = self._scheduler_and_req(mgr, room=51)
            events = []
            scheduler.device_module = SimpleNamespace(
                Event=lambda: events.append(_StreamEvent()) or events[-1],
                current_stream=lambda: "schedule_stream",
            )
            with patch(
                "sglang.srt.disaggregation.prefill._send_page_indices",
                return_value=(
                    np.empty((0,), dtype=np.int32),
                    np.empty((0,), dtype=np.int32),
                ),
            ):
                scheduler.maybe_send_cached_prefix(req, allow_send=True)
            self.assertFalse(req.cached_prefix_sent_on_transfer_info)
            self.assertIsNone(req.early_send_prefix_end)
            self.assertEqual(events, [])
            self.assertEqual(mgr.send_counts(51), (0, 0))

            # 2. When _prefetch_last_send_indices already copied [0, 16),
            # maybe_send_cached_prefix slices prefetched pages and reuses its event.
            from sglang.srt.disaggregation.prefill import _SendPrefetch

            prefetched_event = _StreamEvent()
            prefetched_pages = torch.tensor([10, 11, 12, 13], dtype=torch.int32)
            req.disagg_send_prefetch = _SendPrefetch(
                start=0,
                end=16,
                decode_prefix_len=0,
                pages=prefetched_pages,
                ledger_pages=prefetched_pages,
                state=([], [], []),
                event=prefetched_event,
            )
            puts = self._puts(mgr)
            with patch(
                "sglang.srt.disaggregation.prefill._send_page_indices",
                side_effect=AssertionError("should reuse prefetched pages"),
            ):
                scheduler.maybe_send_cached_prefix(req, allow_send=True)
            self.assertTrue(req.cached_prefix_sent_on_transfer_info)
            self._receive_on_bootstrap_thread(
                mgr, self._transfer_msg(room=51, decode_prefix_len=0)
            )
            self.assertEqual(len(puts), 1)
            self.assertEqual(self._chunk_pages(puts[0][0]), [10, 11])
            self.assertIs(puts[0][0].indices_event, prefetched_event)


if __name__ == "__main__":
    unittest.main()
