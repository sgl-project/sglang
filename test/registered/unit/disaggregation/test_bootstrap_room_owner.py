"""A PD bootstrap room belongs to the prefill request that claims it; another
request's decode destination, prefill or ABORT on that room must not act on it."""

import threading
import unittest
from array import array
from collections import OrderedDict
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import MagicMock, patch

import numpy as np

from sglang.srt.disaggregation import decode as decode_module
from sglang.srt.disaggregation import prefill as prefill_module
from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common.bootstrap import DeferredBootstrap
from sglang.srt.disaggregation.common.conn import (
    CommonKVReceiver,
    CommonKVSender,
    KVTransferError,
)
from sglang.srt.disaggregation.common.header import MsgType, TransportId, WireCodec
from sglang.srt.disaggregation.common.legacy import parse_abort
from sglang.srt.disaggregation.common.messages import (
    AbortNotification,
    AbortNotificationV2,
    WireTransfer,
    WireTransferV2,
)
from sglang.srt.disaggregation.common.negotiation import LEGACY_WIRE, WireVersion
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
from sglang.srt.disaggregation.mooncake.wire import legacy as mooncake_legacy
from sglang.srt.disaggregation.mooncake.wire import v1 as mooncake_v1
from sglang.srt.disaggregation.nixl import conn as nixl_conn
from sglang.srt.disaggregation.nixl.wire import legacy as nixl_legacy
from sglang.srt.disaggregation.nixl.wire import v1 as nixl_v1
from sglang.srt.disaggregation.utils import TransferBackend, kv_transfer_fingerprint
from sglang.srt.managers.req import Req
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

ROOM = 1000
FP_A = kv_transfer_fingerprint([11, 12, 13])
FP_B = kv_transfer_fingerprint([21, 22, 23])
A_ENDPOINT = ("10.0.0.1", 7001)
B_ENDPOINT = ("10.0.0.2", 7002)
BACKENDS = (MooncakeKVManager, nixl_conn.NixlKVManager)
_TRANSPORTS = {
    MooncakeKVManager: TransportId.MOONCAKE,
    nixl_conn.NixlKVManager: TransportId.NIXL,
}


def _wire_codec(manager_type):
    return WireCodec(
        transport=_TRANSPORTS[manager_type],
        versions=manager_type.supported_versions,
        bodies=manager_type.wire_bodies,
    )


def _fingerprint_version(manager_type) -> WireVersion:
    return WireVersion(1, manager_type.prompt_fingerprint_transport_ver)


def _old_versions(manager_type):
    """The Transport Vers from before the one that carries the fingerprint."""
    return (
        LEGACY_WIRE,
        *(
            WireVersion(1, transport_ver)
            for transport_ver in range(1, manager_type.prompt_fingerprint_transport_ver)
        ),
    )


def _prefill_manager(manager_type, *, deferred_release=False):
    manager = manager_type.__new__(manager_type)
    manager.is_mla_backend = False
    manager.is_dummy_cp_rank = False
    manager.enable_staging = False
    manager.request_status = {}
    manager.transfer_infos = {}
    manager.req_to_decode_prefix_len = {}
    manager._status_lock = threading.Lock()
    manager._closed_rooms = OrderedDict()
    manager._deferred_ack_targets = {}
    manager._deferred_ack_poisoned_rooms = set()
    manager._staging_outstanding = {}
    manager._staging_lock = threading.Lock()
    manager.failure_records = {}
    manager.failure_lock = threading.Lock()
    manager.defer_decode_allocation = False
    manager.deferred_bootstrap = None
    manager.enable_deferred_decode_kv_release = deferred_release
    manager.bootstrap_timeout = 300
    manager.send_kv_status_message = MagicMock()
    manager._send_abort_ack = MagicMock()
    manager._send_multipart_locked = MagicMock()
    manager.server_args = SimpleNamespace(enable_pd_role_switch=False)
    manager._stopped = False
    manager._worker_threads = []
    manager.sender_trace_module = None
    manager.local_ip = "10.0.0.9"
    manager.rank_port = 8998
    manager.attn_tp_rank = 0
    manager.attn_tp_size = 1
    manager.attn_cp_rank = 0
    manager.attn_cp_size = 1
    manager.pp_rank = 0
    manager.pp_size = 1
    manager._peer_wire_versions = None
    manager._peers = {}
    manager._peer_sessions = {}
    manager._peer_agents = {}
    manager.wire_codec = _wire_codec(manager_type)
    return manager


def _decode_shell(manager_type, endpoint):
    decode = manager_type.__new__(manager_type)
    decode.local_ip, decode.rank_port = endpoint
    decode.transport = SimpleNamespace(
        session_id=f"session-{endpoint[1]}",
        agent_name=f"agent-{endpoint[1]}",
    )
    decode.wire_codec = _wire_codec(manager_type)
    return decode


class _MooncakePeer(NamedTuple):
    session_id: str


class _NixlPeer(NamedTuple):
    agent_name: str


def _add_peer(manager, endpoint):
    """Register a decode rank with the prefill, as its REGISTER would."""
    if isinstance(manager, MooncakeKVManager):
        session_id = f"session-{endpoint[1]}"
        manager._peers[session_id] = _MooncakePeer(session_id)
        manager._peer_sessions[endpoint] = session_id
    else:
        agent_name = f"agent-{endpoint[1]}"
        manager._peers[agent_name] = _NixlPeer(agent_name)
        manager._peer_agents[endpoint] = agent_name


def _run_prefill_loop(manager, *messages):
    """Run the prefill control-message loop inline over the messages."""
    inbox = list(messages)

    def recv():
        if not inbox:
            manager._stopped = True
            return None
        msg = inbox.pop(0)
        if manager.deferred_bootstrap is not None:
            return None if manager._handle_bootstrap_message(msg) else msg
        return msg

    manager._stopped = False
    manager._serve_control_messages(
        recv, manager._parse_prefill_inbound, manager._on_prefill_inbound
    )


def _sender(manager, fingerprint):
    with get_context().override_server_args(dp_size=1, enable_trace=False):
        return CommonKVSender(manager, "unused", ROOM, prompt_fingerprint=fingerprint)


def _metadata(manager_type, endpoint, prompt_fingerprint=None, *, version=None):
    """The TRANSFER frames a decode receiver sends to a prefill control loop."""
    decode = _decode_shell(manager_type, endpoint)
    return decode.build_transfer_frames(
        version=version or _fingerprint_version(manager_type),
        bootstrap_room=ROOM,
        required_dst_info_num=1,
        kv_indices=np.array([5, 6], dtype=np.int32),
        aux_index=3,
        state_indices=None,
        decode_prefix_len=None,
        is_dummy=False,
        prompt_fingerprint=prompt_fingerprint,
    )


def _abort_frames(
    manager_type, endpoint, prompt_fingerprint=None, *, version=None, generation=7
):
    """The ABORT frames a decode receiver sends to a prefill control loop."""
    decode = _decode_shell(manager_type, endpoint)
    version = version or _fingerprint_version(manager_type)
    fields = dict(
        room=ROOM,
        decode_ip=endpoint[0],
        decode_port=endpoint[1],
        generation=generation,
    )
    if decode.wire_carries_prompt_fingerprint(version):
        body = AbortNotificationV2(**fields, prompt_fingerprint=prompt_fingerprint)
    else:
        body = AbortNotification(**fields)
    return decode.encode_shared(body, version=version)


def _receiver_abort_frames(manager_type, endpoint, prompt_fingerprint, *, version):
    """The frames a decode receiver's abort sends for the negotiated version."""
    manager = _decode_shell(manager_type, endpoint)
    manager.enable_deferred_decode_kv_release = False
    receiver = CommonKVReceiver.__new__(CommonKVReceiver)
    receiver.kv_mgr = manager
    receiver.prefill_info = (
        None
        if version.header_ver == 0
        else SimpleNamespace(
            header_ver=version.header_ver, transport_ver=version.transport_ver
        )
    )
    receiver.bootstrap_room = ROOM
    receiver.prompt_fingerprint = prompt_fingerprint
    receiver.init_time = None
    receiver._abort_generation = 7
    receiver.bootstrap_infos = [{"rank_ip": "10.0.0.9", "rank_port": 8998}]
    sent = []
    sock = SimpleNamespace(send_multipart=sent.append)
    receiver._connect_to_bootstrap_server = lambda info: (sock, threading.Lock())
    receiver._send_abort_notification()
    (frames,) = sent
    return frames


def _parse_legacy_transfer(manager_type, frames):
    if manager_type is MooncakeKVManager:
        return mooncake_legacy.parse_to_prefill(frames)
    return nixl_legacy.parse_to_prefill(frames, accept_staging=False)


def _parse_transfer(manager_type, inbound):
    if manager_type is MooncakeKVManager:
        return mooncake_v1.parse_transfer(inbound, session_id="session")
    return nixl_v1.parse_transfer(inbound, agent_name="agent")


class TestFingerprintWire(CustomTestCase):
    def test_transfer_carries_the_fingerprint_only_from_the_fingerprint_ver(self):
        for manager_type in BACKENDS:
            decode = _decode_shell(manager_type, A_ENDPOINT)
            fields = dict(
                bootstrap_room=ROOM,
                required_dst_info_num=1,
                kv_indices=np.array([5, 6], dtype=np.int32),
                aux_index=3,
                state_indices=None,
                decode_prefix_len=None,
                is_dummy=False,
            )
            with self.subTest(backend=manager_type.__name__, version="fingerprint"):
                frames = decode.build_transfer_frames(
                    version=_fingerprint_version(manager_type),
                    prompt_fingerprint=FP_A,
                    **fields,
                )
                inbound = decode.wire_codec.decode(frames)
                self.assertEqual(inbound.version, _fingerprint_version(manager_type))
                self.assertIsInstance(inbound.body, WireTransferV2)
                self.assertEqual(inbound.body.prompt_fingerprint, FP_A)

            for version in _old_versions(manager_type):
                with self.subTest(backend=manager_type.__name__, version=version):
                    frames = decode.build_transfer_frames(
                        version=version, prompt_fingerprint=FP_A, **fields
                    )
                    if version.header_ver == 0:
                        info = _parse_legacy_transfer(manager_type, frames)
                    else:
                        inbound = decode.wire_codec.decode(frames)
                        self.assertIsInstance(inbound.body, WireTransfer)
                        self.assertNotIsInstance(inbound.body, WireTransferV2)
                        info = _parse_transfer(manager_type, inbound)
                    self.assertIsNone(info.prompt_fingerprint)

    def test_fingerprint_bodies_are_bound_to_one_transport_ver(self):
        """The fingerprint rides in new TRANSFER/ABORT bodies of one Transport
        Ver; every older version keeps the frozen shared bodies."""
        for manager_type in BACKENDS:
            with self.subTest(backend=manager_type.__name__):
                fingerprint_tv = manager_type.prompt_fingerprint_transport_ver
                self.assertEqual(
                    fingerprint_tv, _fingerprint_version(manager_type).transport_ver
                )
                self.assertEqual(manager_type.supported_versions[1][1], fingerprint_tv)
                self.assertIs(
                    manager_type.wire_bodies[(MsgType.TRANSFER, fingerprint_tv)],
                    WireTransferV2,
                )
                self.assertIs(
                    manager_type.wire_bodies[(MsgType.ABORT, fingerprint_tv)],
                    AbortNotificationV2,
                )
                for version in _old_versions(manager_type):
                    if version.header_ver == 0:
                        continue
                    tv = version.transport_ver
                    self.assertIs(
                        manager_type.wire_bodies[(MsgType.TRANSFER, tv)], WireTransfer
                    )
                    self.assertIs(
                        manager_type.wire_bodies[(MsgType.ABORT, tv)],
                        AbortNotification,
                    )

    def test_receiver_abort_frames_follow_the_negotiated_version(self):
        for manager_type in BACKENDS:
            fingerprint_version = _fingerprint_version(manager_type)
            for version in (*_old_versions(manager_type), fingerprint_version):
                with self.subTest(backend=manager_type.__name__, version=version):
                    frames = _receiver_abort_frames(
                        manager_type, B_ENDPOINT, FP_B, version=version
                    )
                    if version.header_ver == 0:
                        body = parse_abort(frames)
                        self.assertIsInstance(body, AbortNotification)
                        self.assertNotIsInstance(body, AbortNotificationV2)
                        continue
                    inbound = _wire_codec(manager_type).decode(frames)
                    self.assertEqual(inbound.version, version)
                    if version == fingerprint_version:
                        self.assertIsInstance(inbound.body, AbortNotificationV2)
                        self.assertEqual(inbound.body.prompt_fingerprint, FP_B)
                    else:
                        self.assertIsInstance(inbound.body, AbortNotification)
                        self.assertNotIsInstance(inbound.body, AbortNotificationV2)


class TestBootstrapRoomOwner(CustomTestCase):
    def _rejected_targets(self, manager):
        calls = manager.send_kv_status_message.call_args_list
        self.assertTrue(all(c.kwargs["status"] == KVPoll.Failed for c in calls))
        return [tuple(t) for c in calls for t in c.kwargs["targets"]]

    def test_metadata_from_another_request_is_rejected_after_claim(self):
        """A decode sent on another request's room before that request's own
        decode must neither take its KV nor block its decode."""
        for manager_type in BACKENDS:
            with self.subTest(backend=manager_type.__name__):
                manager = _prefill_manager(manager_type)
                _add_peer(manager, A_ENDPOINT)
                _add_peer(manager, B_ENDPOINT)
                _sender(manager, FP_A)
                _run_prefill_loop(manager, _metadata(manager_type, B_ENDPOINT, FP_B))
                self.assertNotIn(ROOM, manager.transfer_infos)
                self.assertEqual(manager.request_status[ROOM], KVPoll.Bootstrapping)
                self.assertEqual(self._rejected_targets(manager), [B_ENDPOINT])
                self.assertIn(
                    "different transfer fingerprint",
                    manager.send_kv_status_message.call_args.kwargs["failure_reason"],
                )

                _run_prefill_loop(manager, _metadata(manager_type, A_ENDPOINT, FP_A))
                (info,) = manager.transfer_infos[ROOM].values()
                self.assertEqual((info.endpoint, info.dst_port), A_ENDPOINT)
                self.assertEqual(manager.request_status[ROOM], KVPoll.WaitingForInput)

    def test_claim_drops_metadata_that_arrived_before_the_owner(self):
        """Metadata from another request that beat the prefill request goes
        back to waiting, and the owner's own metadata still bootstraps it."""
        for manager_type in BACKENDS:
            with self.subTest(backend=manager_type.__name__):
                manager = _prefill_manager(manager_type)
                _add_peer(manager, A_ENDPOINT)
                _add_peer(manager, B_ENDPOINT)
                _run_prefill_loop(manager, _metadata(manager_type, B_ENDPOINT, FP_B))
                self.assertEqual(manager.request_status[ROOM], KVPoll.WaitingForInput)

                _sender(manager, FP_A)
                self.assertNotIn(ROOM, manager.transfer_infos)
                self.assertNotIn(ROOM, manager.req_to_decode_prefix_len)
                self.assertEqual(manager.request_status[ROOM], KVPoll.Bootstrapping)
                self.assertEqual(self._rejected_targets(manager), [B_ENDPOINT])

                _run_prefill_loop(manager, _metadata(manager_type, A_ENDPOINT, FP_A))
                self.assertEqual(manager.request_status[ROOM], KVPoll.WaitingForInput)

    def test_second_prefill_on_a_held_room_fails_alone(self):
        """A second prefill sender on a held room fails, also with the same
        inputs, and leaves the holder's destination and status untouched."""
        for manager_type in BACKENDS:
            for other_fp in (FP_B, FP_A):
                with self.subTest(backend=manager_type.__name__, other=other_fp):
                    manager = _prefill_manager(manager_type)
                    _add_peer(manager, A_ENDPOINT)
                    owner = _sender(manager, FP_A)
                    _run_prefill_loop(
                        manager, _metadata(manager_type, A_ENDPOINT, FP_A)
                    )

                    other = _sender(manager, other_fp)
                    self.assertEqual(other.poll(), KVPoll.Failed)
                    with self.assertRaisesRegex(KVTransferError, "in use by another"):
                        other.failure_exception()
                    other.abort()
                    other.clear()
                    self.assertIn(ROOM, manager.transfer_infos)
                    self.assertEqual(owner.poll(), KVPoll.WaitingForInput)

                    owner.clear()
                    self.assertEqual(manager._room_owners, {})

    def test_aborted_sender_keeps_its_room_until_cleared(self):
        """clear() drops the room's state, so an aborted sender holds the room
        until then and no other request can take it."""
        manager_type = nixl_conn.NixlKVManager
        manager = _prefill_manager(manager_type)
        _add_peer(manager, B_ENDPOINT)
        owner = _sender(manager, FP_A)
        owner.abort()
        self.assertEqual(_sender(manager, FP_B).poll(), KVPoll.Failed)
        _run_prefill_loop(manager, _metadata(manager_type, B_ENDPOINT, FP_B))
        self.assertEqual(self._rejected_targets(manager), [B_ENDPOINT])

        owner.clear()
        self.assertEqual(_sender(manager, FP_B).poll(), KVPoll.Bootstrapping)

    def test_unverifiable_metadata_keeps_the_old_behavior(self):
        """A decode of an older Transport Ver sends no fingerprint, and a room
        no sender has claimed has no owner: both are filed as before."""
        for manager_type in BACKENDS:
            with self.subTest(backend=manager_type.__name__):
                manager = _prefill_manager(manager_type)
                _add_peer(manager, B_ENDPOINT)
                _sender(manager, FP_A)
                for version in _old_versions(manager_type):
                    with self.subTest(version=version):
                        _run_prefill_loop(
                            manager,
                            _metadata(
                                manager_type,
                                B_ENDPOINT,
                                FP_B,
                                version=version,
                            ),
                        )
                        self.assertIn(ROOM, manager.transfer_infos)
                manager.send_kv_status_message.assert_not_called()

                unclaimed = _prefill_manager(manager_type)
                _add_peer(unclaimed, B_ENDPOINT)
                _run_prefill_loop(unclaimed, _metadata(manager_type, B_ENDPOINT, FP_B))
                self.assertIn(ROOM, unclaimed.transfer_infos)
                unclaimed.send_kv_status_message.assert_not_called()

    def test_abort_from_another_request_leaves_the_room_running(self):
        """The decode of a rejected destination sends an ABORT for the room;
        it must not fail the owner, and its ACK must still go out."""
        cases = ((FP_B, False), (FP_A, True), (None, True))
        for manager_type in BACKENDS:
            for deferred_release in (False, True):
                for sender_fp, aborted in cases:
                    with self.subTest(
                        backend=manager_type.__name__,
                        deferred_release=deferred_release,
                        sender=sender_fp,
                    ):
                        manager = _prefill_manager(
                            manager_type, deferred_release=deferred_release
                        )
                        _sender(manager, FP_A)
                        _run_prefill_loop(
                            manager,
                            _abort_frames(manager_type, B_ENDPOINT, sender_fp),
                        )
                        self.assertEqual(
                            manager.request_status[ROOM],
                            KVPoll.Failed if aborted else KVPoll.Bootstrapping,
                        )
                        if deferred_release:
                            manager._send_abort_ack.assert_called_once()
                        elif manager_type is MooncakeKVManager:
                            manager._send_multipart_locked.assert_called_once()

    def test_legacy_abort_still_fails_the_room(self):
        """An older decode sends an untagged ABORT without a fingerprint; it
        fails the room as before."""
        for manager_type in BACKENDS:
            with self.subTest(backend=manager_type.__name__):
                manager = _prefill_manager(manager_type)
                _sender(manager, FP_A)
                _run_prefill_loop(
                    manager,
                    _abort_frames(manager_type, B_ENDPOINT, version=LEGACY_WIRE),
                )
                self.assertEqual(manager.request_status[ROOM], KVPoll.Failed)

    def test_deferred_bootstrap_abort_from_another_request_is_ignored(self):
        """Under prefill_complete the control-message path applies the same
        rule before it cancels the room."""
        for sender_fp, aborted in ((FP_B, False), (FP_A, True)):
            with self.subTest(sender=sender_fp):
                manager = _prefill_manager(MooncakeKVManager)
                manager.deferred_bootstrap = DeferredBootstrap(timeout=10)
                _sender(manager, FP_A)
                _run_prefill_loop(
                    manager,
                    _abort_frames(MooncakeKVManager, B_ENDPOINT, sender_fp),
                )
                self.assertEqual(manager.deferred_bootstrap.rooms[ROOM].failed, aborted)
                self.assertEqual(
                    manager.request_status[ROOM],
                    KVPoll.Failed if aborted else KVPoll.Bootstrapping,
                )

    def test_decode_and_prefill_fingerprint_the_same_ids(self):
        """Decode's receiver and the prefill request for the same transfer
        agree, also for a rebootstrap, whose prefill prompt carries outputs."""
        sampling_params = SimpleNamespace(
            temperature=0.0,
            top_p=1.0,
            top_k=-1,
            min_p=0.0,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            repetition_penalty=1.0,
            ignore_eos=False,
            skip_special_tokens=True,
            spaces_between_special_tokens=True,
            no_stop_trim=False,
        )
        for output_ids in ([], [4, 5, 6]):
            with self.subTest(output_ids=output_ids):
                decode_req = SimpleNamespace(
                    origin_input_ids=array("q", [1, 2, 3]),
                    output_ids=output_ids,
                    sampling_params=sampling_params,
                    rid="rid",
                    bootstrap_host="10.0.0.9",
                    bootstrap_port=8998,
                    bootstrap_room=ROOM,
                    priority=None,
                    extra_key=None,
                    cache_salt=None,
                    routing_key=None,
                    disagg_prefill_dp_rank=None,
                    lora_name=None,
                    input_embeds=None,
                    positional_embed_overrides=None,
                    multimodal_inputs=None,
                )
                prefill_ids = (
                    Req.build_rebootstrap_payload(decode_req)["input_ids"]
                    if output_ids
                    else decode_req.origin_input_ids
                )
                prefill_req = SimpleNamespace(
                    origin_input_ids=prefill_ids,
                    bootstrap_host="10.0.0.9",
                    bootstrap_room=ROOM,
                    disagg_prefill_dp_rank=None,
                    lora_name=None,
                    input_embeds=None,
                    positional_embed_overrides=None,
                    multimodal_inputs=None,
                )
                kv_class = MagicMock()
                decode_queue = decode_module.DecodePreallocQueue.__new__(
                    decode_module.DecodePreallocQueue
                )
                decode_queue.transfer_backend = TransferBackend.NIXL
                decode_queue.kv_manager = decode_queue.queue = None
                prefill_queue = prefill_module.PrefillBootstrapQueue.__new__(
                    prefill_module.PrefillBootstrapQueue
                )
                prefill_queue.transfer_backend = TransferBackend.NIXL
                prefill_queue.kv_manager = None
                prefill_queue.bootstrap_port = 8998
                prefill_queue.scheduler = SimpleNamespace(
                    disaggregation_mode=DisaggregationMode.NULL
                )
                with (
                    patch.object(decode_module, "get_kv_class", return_value=kv_class),
                    patch.object(decode_module, "move"),
                    patch.object(prefill_module, "get_kv_class", return_value=kv_class),
                ):
                    decode_queue._create_receiver_and_enqueue(
                        decode_req, is_rebootstrap=bool(output_ids)
                    )
                    prefill_queue.create_sender(prefill_req, num_kv_heads=1)
                decode_fp, prefill_fp = (
                    c.kwargs["prompt_fingerprint"] for c in kv_class.call_args_list
                )
                self.assertEqual(decode_fp, prefill_fp)


if __name__ == "__main__":
    unittest.main()
