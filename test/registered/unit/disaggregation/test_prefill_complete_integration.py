"""Exercise the allocation policy through production transport and queue methods."""

import ctypes
import threading
import unittest
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

import numpy as np
import torch

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.arg_groups.pd_disaggregation_hook import handle_pd_disaggregation
from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.base.conn import KVArgs, StateType
from sglang.srt.disaggregation.common.bootstrap import DeferredBootstrap
from sglang.srt.disaggregation.common.conn import (
    AbortAck,
    AbortNotification,
    CommonKVReceiver,
    PrefillServerInfo,
)
from sglang.srt.disaggregation.common.utils import TransferKVChunk
from sglang.srt.disaggregation.decode import DecodePreallocQueue, DecodeRequest
from sglang.srt.disaggregation.fake.conn import FakeKVSender
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST
from sglang.srt.disaggregation.mooncake.conn import (
    MooncakeKVManager,
    MooncakeKVReceiver,
    MooncakeKVSender,
)
from sglang.srt.disaggregation.nixl.conn import (
    NixlKVManager,
    NixlKVReceiver,
    NixlKVSender,
)
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    CacheRequestOutcome,
)
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.runtime_context import get_context, publish, reset_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import (
    FakeReq,
    decode_queue,
    release_only_retirer,
)
from sglang.test.test_utils import CustomTestCase, enter_scope

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class _ChunkedSlot(SimpleNamespace):
    """A partial scheduler whose chunked slot is its CHUNKED list."""

    chunked_req = Scheduler.chunked_req


class TestAllocationConfiguration(CustomTestCase):
    def test_mooncake_and_nixl_enable_prefill_complete(self):
        for backend in ("mooncake", "nixl"):
            for mode in ("prefill", "decode"):
                with self.subTest(backend=backend, mode=mode):
                    args = ServerArgs(
                        model_path="dummy",
                        disaggregation_mode=mode,
                        disaggregation_transfer_backend=backend,
                        disaggregation_decode_allocation_policy="prefill_complete",
                    )

                    handle_pd_disaggregation(args)

                    self.assertEqual(
                        resolving_view(args).optimistic_prefill_attempts,
                        1 if mode == "prefill" else 0,
                    )

    def test_unsupported_modes_fail_explicitly(self):
        combinations = [
            {"disaggregation_mode": "null"},
            {"disaggregation_transfer_backend": "mori"},
            {"tp_size": 2},
            {"pp_size": 2},
            {"attn_cp_size": 2},
            {"dcp_size": 2},
            {"enable_hisparse": True},
            {
                "disaggregation_mode": "decode",
                "disaggregation_decode_host_receive_threshold": 0.5,
            },
            {"enable_pd_role_switch": True},
            {"language_only": True},
            {
                "enable_hierarchical_cache": True,
                "hicache_write_policy": "write_through",
            },
            {
                "disaggregation_mode": "decode",
                "disaggregation_decode_enable_radix_cache": True,
            },
        ]
        for changed in combinations:
            with self.subTest(changed=changed):
                values = dict(
                    model_path="dummy",
                    disaggregation_mode="prefill",
                    disaggregation_decode_allocation_policy="prefill_complete",
                )
                values.update(changed)
                with self.assertRaisesRegex(ValueError, "prefill_complete"):
                    handle_pd_disaggregation(ServerArgs(**values))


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
        self.endpoints = {}

    def manager(self, ip, port):
        return self.manager_of(MooncakeKVManager, ip, port)

    def manager_of(self, manager_type, ip, port):
        mgr = manager_type.__new__(manager_type)
        mgr.customized_info_enabled = False
        mgr.exchange_aux_item_lens = False
        mgr.local_ip, mgr.rank_port = ip, port
        mgr.kv_args = KVArgs()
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
        mgr.prefill_ready_tracker = {}
        mgr.addr_to_rooms_tracker = defaultdict(set)
        mgr.defer_decode_allocation = True
        mgr.deferred_bootstrap = DeferredBootstrap(8) if ip == "prefill" else None
        mgr.enable_trace = False
        mgr.enable_staging = False
        mgr.enable_deferred_decode_kv_release = False
        mgr.is_mla_backend = False
        mgr.is_dummy_cp_rank = False
        mgr._staging_outstanding = {}
        mgr.attn_tp_rank = mgr.attn_cp_rank = mgr.pp_rank = 0
        mgr.attn_cp_size = mgr.pp_size = 1
        mgr.get_session_id = Mock(return_value="decode-session")
        mgr._send_multipart_locked = lambda endpoint, msg, **kw: self.wire.append(
            (endpoint, msg)
        )
        return mgr

    def flush(self):
        endpoints = {
            "tcp://prefill:1": self.prefill,
            "tcp://decode:2": self.decode,
            **self.endpoints,
        }
        while self.wire:
            endpoint, msg = self.wire.popleft()
            manager = endpoints[endpoint]
            if isinstance(manager, NixlKVManager) and manager.deferred_bootstrap:
                self.receive_nixl_messages(manager, [msg])
            elif manager.deferred_bootstrap is not None:
                manager._handle_bootstrap_message(msg)
            else:
                room, status, rank, reason = manager.parse_kv_status_message(msg)
                manager.apply_prefill_status(
                    bootstrap_room=room,
                    status=status,
                    prefill_rank=rank,
                    failure_reason=reason,
                )

    def receive_nixl_messages(self, manager, messages):
        manager.server_socket = Mock(
            recv_multipart=Mock(side_effect=[*messages, StopIteration])
        )
        with self.assertRaises(StopIteration):
            manager._run_bootstrap_listener()

    def sender(self, room=1):
        return MooncakeKVSender(self.prefill, "prefill:8998", room)

    def receiver(
        self,
        room=1,
        policy="prefill_complete",
        receiver_type=MooncakeKVReceiver,
    ):
        receiver = receiver_type(self.decode, "prefill:8998", room)
        receiver.bootstrap_infos = [{"rank_ip": "prefill", "rank_port": 1}]
        self.decode.prefill_info_table = {
            receiver.bootstrap_addr: PrefillServerInfo(
                attn_tp_size=1,
                attn_cp_size=1,
                dp_size=1,
                pp_size=1,
                page_size=1,
                kv_cache_dtype=None,
                follow_bootstrap_room=True,
                decode_allocation_policy=policy,
                target_tp_rank=0,
                target_tp_ranks=[0],
                target_cp_ranks=[0],
                target_pp_ranks=[0],
                required_dst_info_num=1,
                required_prefill_response_num=1,
            )
        }
        sock = SimpleNamespace(
            send_multipart=lambda msg: self.wire.append(("tcp://prefill:1", msg))
        )
        receiver._connect_to_bootstrap_server = Mock(
            return_value=(sock, threading.Lock())
        )
        with patch.object(receiver, "_setup_bootstrap_infos"):
            receiver.init(0)
        return receiver

    def test_receiver_hides_allocatable_status_until_source_finishes(self):
        sender, receiver = self.sender(), self.receiver()
        self.assertEqual(receiver.poll(), KVPoll.Bootstrapping)
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.Bootstrapping)
        sender.mark_prefill_complete()
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)

    def test_nixl_bootstrap_listener_accepts_control_then_destination_indices(self):
        """BOOTSTRAP must not terminate the listener before destination exchange."""
        for source_ready_first in (False, True):
            with self.subTest(source_ready_first=source_ready_first):
                self.prefill = self.manager_of(NixlKVManager, "prefill", 1)
                self.decode = self.manager_of(NixlKVManager, "decode", 2)
                self.decode.agent = SimpleNamespace(name="decode-agent")
                sender = NixlKVSender(self.prefill, "prefill:8998", 1)
                if source_ready_first:
                    sender.mark_prefill_complete()
                receiver = self.receiver(receiver_type=NixlKVReceiver)
                self.flush()
                self.assertEqual(
                    self.prefill.deferred_bootstrap.rooms[1].endpoints,
                    {("decode", 2)},
                )
                self.assertEqual(self.prefill.transfer_infos, {})
                self.assertEqual(sender.poll(), KVPoll.Bootstrapping)
                if not source_ready_first:
                    self.assertEqual(receiver.poll(), KVPoll.Bootstrapping)
                    sender.mark_prefill_complete()
                    self.flush()
                self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)

                receiver.bootstrap_infos[0]["is_dummy"] = False
                receiver.send_metadata(
                    np.array([5, 9], dtype=np.int32),
                    aux_index=3,
                    state_indices=[[4], [6, 7]],
                )
                self.flush()
                info = self.prefill.transfer_infos[1]["decode-agent"]
                self.assertEqual(info.dst_kv_indices.tolist(), [5, 9])
                self.assertEqual(info.dst_aux_index, 3)
                self.assertEqual(info.dst_state_indices, [[4], [6, 7]])
                self.assertEqual(sender.poll(), KVPoll.WaitingForInput)

    def test_nixl_listener_remembers_abort_before_sender_exists(self):
        """An early abort must prevent later readiness from admitting decode."""
        self.prefill = self.manager_of(NixlKVManager, "prefill", 1)
        self.decode = self.manager_of(NixlKVManager, "decode", 2)
        receiver = self.receiver(receiver_type=NixlKVReceiver)
        receiver.abort()
        self.flush()
        self.assertTrue(self.prefill.deferred_bootstrap.rooms[1].failed)
        sender = NixlKVSender(self.prefill, "prefill:8998", 1)
        sender.mark_prefill_complete()
        self.flush()
        self.assertEqual(sender.poll(), KVPoll.Failed)
        self.assertEqual(receiver.poll(), KVPoll.Failed)
        self.assertEqual(self.prefill.transfer_infos, {})

    def test_nixl_listener_preserves_abort_ack_until_writes_drain(self):
        """Deferred BOOTSTRAP handling must not swallow the native abort ACK."""
        mgr = self.manager_of(NixlKVManager, "prefill", 1)
        sender = NixlKVSender(mgr, "prefill:8998", 1)
        mgr.enable_deferred_decode_kv_release = True
        mgr._staging_outstanding[1] = 1
        self.receive_nixl_messages(
            mgr, [AbortNotification(1, "decode", 2, 17).to_zmq()]
        )
        self.assertEqual(sender.poll(), KVPoll.Failed)
        self.assertTrue(mgr.deferred_bootstrap.rooms[1].failed)
        self.assertEqual(list(self.wire), [])
        mgr._staging_outstanding[1] = 0
        mgr._maybe_ack_drained_abort(1)
        self.assertEqual(
            list(self.wire), [("tcp://decode:2", AbortAck(1, 0, 17).to_zmq())]
        )
        self.assertNotIn(1, mgr._deferred_ack_targets)

    def test_nixl_listener_cancels_legacy_abort_without_return_address(self):
        for sender_exists in (False, True):
            with self.subTest(sender_exists=sender_exists):
                self.prefill = self.manager_of(NixlKVManager, "prefill", 1)
                self.decode = self.manager_of(NixlKVManager, "decode", 2)
                if sender_exists:
                    sender = NixlKVSender(self.prefill, "prefill:8998", 1)
                receiver = self.receiver(receiver_type=NixlKVReceiver)
                self.flush()
                self.receive_nixl_messages(
                    self.prefill, [AbortNotification(1).to_zmq()]
                )
                self.flush()
                self.assertEqual(receiver.poll(), KVPoll.Failed)
                if sender_exists:
                    self.assertIn("Aborted by decode", self.prefill.failure_records[1])
                else:
                    sender = NixlKVSender(self.prefill, "prefill:8998", 1)
                sender.mark_prefill_complete()
                self.flush()
                self.assertEqual(sender.poll(), KVPoll.Failed)
                self.assertEqual(receiver.poll(), KVPoll.Failed)
                self.assertEqual(self.prefill.transfer_infos, {})

    def test_nixl_prefill_complete_uses_tagged_readiness_and_success_status(self):
        self.prefill = self.manager_of(NixlKVManager, "prefill", 1)
        self.decode = self.manager_of(NixlKVManager, "decode", 2)
        sender = NixlKVSender(self.prefill, "prefill:8998", 1)
        receiver = self.receiver(receiver_type=NixlKVReceiver)

        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.Bootstrapping)

        sender.mark_prefill_complete()
        self.assertEqual(self.wire[0][1][0], b"KV_STATUS")
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)

        self.prefill.conclude_transfer(bootstrap_room=1, status=KVPoll.Success)
        self.assertEqual(sender.poll(), KVPoll.Success)
        sender.clear()
        self.assertEqual(self.wire[0][1][0], b"KV_STATUS")
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.Success)

    def glm_peers(self, *, cp_sharing=True, decode_tp=8):
        """Use real rank mapping and cached registrations; replace only the wire."""
        prefill = [self.manager_of(NixlKVManager, "prefill", 100 + r) for r in range(8)]
        decode = [
            self.manager_of(NixlKVManager, "decode", 200 + r) for r in range(decode_tp)
        ]
        for rank, mgr in enumerate(prefill):
            mgr.attn_tp_rank = rank if cp_sharing else 0
            mgr.attn_cp_rank = 0 if cp_sharing else rank
            mgr.attn_cp_size = 1 if cp_sharing else 8
        for rank, mgr in enumerate(decode):
            mgr.waiting_timeout = 60
            mgr.kv_args.engine_rank = rank
            mgr.attn_tp_size = decode_tp
            mgr.is_mla_backend = False
            mgr.is_hybrid_mla_backend = True
            mgr.enable_all_cp_ranks_for_transfer = True
            mgr.connection_lock = threading.Lock()
            info = PrefillServerInfo(
                attn_tp_size=8 if cp_sharing else 1,
                attn_cp_size=1 if cp_sharing else 8,
                dp_size=1,
                pp_size=1,
                page_size=1,
                kv_cache_dtype="bfloat16",
                follow_bootstrap_room=True,
                enable_dsa_cache_layer_split=True,
                decode_allocation_policy="prefill_complete",
            )
            mgr._resolve_rank_mapping(info)
            self.assertEqual(info.required_prefill_response_num, 8)
            self.assertEqual(info.required_dst_info_num, decode_tp)
            mgr.prefill_info_table = {"prefill:8998": info}
            mgr.connection_pool = {}
            for cp_rank in info.target_cp_ranks:
                ranks = range(8) if cp_sharing else [cp_rank]
                mgr.connection_pool[
                    f"prefill:8998_0_{cp_rank}_{info.target_tp_rank}"
                ] = [
                    {"rank_ip": "prefill", "rank_port": 100 + r, "is_dummy": False}
                    for r in ranks
                ]
        self.endpoints = {
            f"tcp://{m.local_ip}:{m.rank_port}": m for m in prefill + decode
        }
        senders = [NixlKVSender(m, "prefill:8998", 1) for m in prefill]
        receivers = []
        for mgr in decode:
            receiver = NixlKVReceiver(mgr, "prefill:8998", 1)

            def socket(info):
                endpoint = f"tcp://{info['rank_ip']}:{info['rank_port']}"
                return SimpleNamespace(
                    send_multipart=lambda msg: self.wire.append((endpoint, msg))
                ), threading.Lock()

            receiver._connect_to_bootstrap_server = socket
            receiver.init(0)
            self.assertEqual(receiver.poll(), KVPoll.Bootstrapping, mgr.failure_records)
            receivers.append(receiver)
        return senders, receivers

    def test_glm_all_layer_owners_ready_before_decode_allocation(self):
        """A fast CP owner or duplicate frame cannot admit eight-rank GLM KV."""
        with get_context().override_server_args(
            glm_native_mtp_pd=True,
            disaggregation_transfer_backend="nixl",
            disaggregation_decode_allocation_policy="prefill_complete",
        ):
            for cp_sharing, decode_tp in ((True, 8), (False, 8), (True, 1)):
                with self.subTest(cp_sharing=cp_sharing, decode_tp=decode_tp):
                    senders, receivers = self.glm_peers(
                        cp_sharing=cp_sharing, decode_tp=decode_tp
                    )
                    self.flush()
                    senders[0].mark_prefill_complete()
                    self.wire.extend(list(self.wire))
                    self.flush()
                    for sender in senders[1:-1]:
                        sender.mark_prefill_complete()
                    self.flush()
                    for receiver in receivers:
                        self.assertEqual(receiver.poll(), KVPoll.Bootstrapping)
                        self.assertEqual(
                            receiver.kv_mgr.prefill_response_tracker[1], set()
                        )
                    senders[-1].mark_prefill_complete()
                    self.flush()
                    for receiver in receivers:
                        self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)
                    for sender in senders[:-1]:
                        sender.kv_mgr.conclude_transfer(
                            bootstrap_room=1, status=KVPoll.Success
                        )
                        sender.clear()
                    self.wire.extend(list(self.wire))
                    self.flush()
                    for receiver in receivers:
                        self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)
                    senders[-1].kv_mgr.conclude_transfer(
                        bootstrap_room=1, status=KVPoll.Success
                    )
                    senders[-1].clear()
                    self.flush()
                    for receiver in receivers:
                        self.assertEqual(receiver.poll(), KVPoll.Success)
                        receiver.clear()
                        self.assertNotIn(1, receiver.kv_mgr.prefill_ready_tracker)
                        # Late frames cannot resurrect a retired request.
                        receiver.kv_mgr.apply_prefill_status(
                            bootstrap_room=1,
                            status=KVPoll.WaitingForInput,
                            prefill_rank=7,
                        )
                        self.assertNotIn(1, receiver.kv_mgr.request_status)

    def test_glm_abort_before_metadata_fails_all_decode_ranks(self):
        """A receiver abort before pointer exchange must reach its TP siblings."""
        with get_context().override_server_args(
            glm_native_mtp_pd=True,
            disaggregation_transfer_backend="nixl",
            disaggregation_decode_allocation_policy="prefill_complete",
        ):
            for ready in (False, True):
                with self.subTest(ready=ready):
                    senders, receivers = self.glm_peers()
                    self.flush()
                    if ready:
                        for sender in senders:
                            sender.mark_prefill_complete()
                        self.flush()
                    self.receive_nixl_messages(
                        senders[0].kv_mgr, [[b"ABORT", b"1", b"decode", b"200"]]
                    )
                    self.flush()
                    for receiver in receivers:
                        self.assertEqual(receiver.poll(), KVPoll.Failed)
                    self.assertEqual(senders[0].poll(), KVPoll.Failed)
                    for sender in senders:
                        sender.mark_prefill_complete()
                    self.flush()
                    for receiver in receivers:
                        self.assertEqual(receiver.poll(), KVPoll.Failed)

    def test_deferred_auxiliary_state_requires_native_nixl_schema(self):
        args = KVArgs()
        args.state_types = [
            StateType.MAMBA,
            StateType.DSA,
            StateType.DSA_TAIL,
            StateType.DSA,
            StateType.DSA_TAIL,
        ]
        for backend, native, schema in (
            ("nixl", True, {"version": 2}),
            ("mooncake", True, {"version": 2}),
            ("nixl", False, {"version": 2}),
            ("nixl", True, None),
        ):
            with (
                self.subTest(backend=backend, native=native, schema=schema),
                get_context().override_server_args(
                    glm_native_mtp_pd=native, disaggregation_transfer_backend=backend
                ),
            ):
                args.glm_mtp_schema = schema
                if backend == "nixl" and native and schema:
                    self.decode._validate_deferred_state_types(args)
                    args.state_types.append(StateType.SWA)
                    with self.assertRaisesRegex(ValueError, "state pools"):
                        self.decode._validate_deferred_state_types(args)
                    args.state_types.pop()
                else:
                    with self.assertRaisesRegex(ValueError, "state pools"):
                        self.decode._validate_deferred_state_types(args)

    def test_nixl_worker_cleans_room_before_decode_can_reuse_it(self):
        """Success must not let the old worker erase a recomputation's metadata."""
        self.prefill = self.manager_of(NixlKVManager, "prefill", 1)
        self.decode = self.manager_of(NixlKVManager, "decode", 2)
        mgr = self.prefill
        sender = NixlKVSender(mgr, "prefill:8998", 1)
        receiver = self.receiver(receiver_type=NixlKVReceiver)
        self.flush()
        sender.mark_prefill_complete()
        self.flush()
        source, destination = (
            ctypes.create_string_buffer(b"mtp-seed"),
            ctypes.create_string_buffer(9),
        )
        source_kv = np.arange(32, dtype=np.uint8).reshape(4, 8)
        destination_kv = np.zeros_like(source_kv)
        mgr.kv_args.kv_data_ptrs = [source_kv.ctypes.data]
        mgr.kv_args.kv_item_lens = [8]
        mgr.kv_args.aux_data_ptrs = [ctypes.addressof(source)]
        mgr.kv_args.aux_item_lens = [9]
        mgr.is_mla_backend = True
        mgr.enable_kv_packing = False
        mgr.kv_shard_state_peer_only = False
        mgr.attn_tp_size = 1
        mgr.src_mem_kind = "DRAM"
        mgr._num_slots_src = 4
        mgr.prep_handles = {
            "": [(row.ctypes.data, row.nbytes, 0) for row in source_kv],
            "decode": [(row.ctypes.data, row.nbytes, 0) for row in destination_kv],
        }
        mgr.enable_deferred_decode_kv_release = False
        mgr._staging_outstanding = defaultdict(int)
        self.decode.agent = SimpleNamespace(name="decode")
        receiver.bootstrap_infos[0]["is_dummy"] = False
        receiver.send_metadata(np.array([0, 2], dtype=np.int32), aux_index=0)
        self.flush()
        self.assertEqual(sender.poll(), KVPoll.WaitingForInput)
        mgr.decode_kv_args_table = {
            "decode": SimpleNamespace(
                decode_tp_size=1,
                dst_aux_ptrs=[ctypes.addressof(destination)],
                dst_aux_item_lens=[9],
                dst_kv_ptrs=[destination_kv.ctypes.data],
                dst_num_slots=4,
                dst_homogeneous_mem_kind="DRAM",
                kv_xfer_segments=None,
                requires_dcp_relayout=False,
                gpu_id=0,
            )
        }

        def prepare(op, src, src_indices, dst, dst_indices):
            self.assertEqual(op, "WRITE")
            return ([src[i] for i in src_indices], [dst[i] for i in dst_indices])

        def copy(handle):
            src, dst = handle
            for (src_addr, size, _), (dst_addr, dst_size, _) in zip(src, dst):
                self.assertEqual(size, dst_size)
                ctypes.memmove(dst_addr, src_addr, size)
            return "DONE"

        mgr.agent = SimpleNamespace(
            make_prepped_xfer=prepare,
            get_xfer_descs=lambda addresses, kind: addresses,
            initialize_xfer=lambda op, src, dst, peer: (src, dst),
            transfer=copy,
            check_xfer_state=lambda handle: "DONE",
        )
        cleanup_observed = []

        def during_cleanup(room, default=None):
            self.assertEqual(destination.value, b"mtp-seed")
            expected = np.zeros_like(source_kv)
            expected[[0, 2]] = source_kv[[1, 3]]
            np.testing.assert_array_equal(destination_kv, expected)
            self.assertEqual(sender.poll(), KVPoll.Transferring)
            self.flush()
            self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)
            cleanup_observed.append(room)

        mgr.req_to_decode_prefix_len = SimpleNamespace(pop=during_cleanup)
        chunk = TransferKVChunk(
            room=1,
            index_slice=slice(0, 2),
            prefill_kv_indices=np.array([1, 3], dtype=np.int32),
            is_last_chunk=True,
            state_indices=None,
            prefill_aux_index=0,
        )
        with self.assertRaises(SystemExit):
            mgr.transfer_worker(Mock(get=Mock(side_effect=[chunk, SystemExit()])))
        self.assertEqual(cleanup_observed, [1])
        self.assertEqual(sender.poll(), KVPoll.Success)
        self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)
        mgr.req_to_decode_prefix_len = {}
        sender.clear()
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.Success)
        self.assertNotIn(1, mgr.transfer_infos)
        self.assertNotIn(1, mgr.deferred_bootstrap.rooms)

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
                self.prefill.conclude_transfer(bootstrap_room=1, status=KVPoll.Success)
                self.flush()
                self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)
                self.assertEqual(sender.poll(), KVPoll.Success)
                sender.clear()
                self.flush()
                self.assertEqual(receiver.poll(), KVPoll.Success)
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
        queue._allocatable_token_budgets = Mock(return_value=100000)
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

        req = _Req()
        req.rid = "retry-mm"
        req.cache_request_handle = CacheRequestHandle(rid="retry-mm", attempt_id=0)
        req.session = None
        req.multimodal_inputs = Mock()
        req.prefill_attempt_count = 0
        req.output_ids = [42]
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

    def test_parked_chunk_is_neither_checkpointed_nor_sent(self):
        for overlap in (False, True):
            with self.subTest(overlap=overlap):
                # add_chunked_req parked it: extend_end stayed at prefix_len.
                req = Mock(prefix_len=64, extend_end=64, tmp_end_idx=None)
                scheduler = SimpleNamespace(
                    chunked_req=req,
                    enable_overlap=overlap,
                    check_bootstrap=Mock(return_value=True),
                    checkpoint_disagg_prefill=Mock(),
                    send_kv_chunk=Mock(),
                )
                running = SimpleNamespace(batch_is_full=True)
                SchedulerDisaggregationPrefillMixin.process_prefill_chunk(
                    scheduler, None, running
                )
                scheduler.checkpoint_disagg_prefill.assert_not_called()
                scheduler.send_kv_chunk.assert_not_called()
                self.assertIsNone(req.tmp_end_idx)
                self.assertIs(scheduler.chunked_req, req)
                self.assertFalse(running.batch_is_full)

    def test_yielded_request_requeues_after_its_chunk_once_bootstrap_completes(self):
        # The yield is decided before its chunk in flight is processed; a bootstrap
        # completing in between must not leave the request without a next holder.
        req = Req("yielded", "", list(range(12)), SamplingParams())
        req.extend_end = 4
        req.pending_bootstrap = False
        batch = SimpleNamespace(
            reqs=[req],
            chunked_req=req,
            spec_info=None,
            prefill_stats=None,
            dp_cooperation_info=None,
        )
        result = GenerationBatchResult(
            logits_output=None,
            next_token_ids=torch.tensor([7]),
            next_draft_input=None,
            copy_done=None,
        )
        scheduler = SimpleNamespace(
            chunked_req=None,
            batch_result_processor=SimpleNamespace(
                snapshot_auxiliary_output_starts=Mock(return_value=[]),
                move_logprobs_to_cpu=Mock(),
                consume_auxiliary_output=Mock(),
            ),
            spec_algorithm=SimpleNamespace(is_eagle=lambda: False),
            optimistic_release_and_requeue=Mock(),
            prefill_launched_reqs=KeyedReqList(ListKind.PREFILL_LAUNCHED),
            metrics_reporter=SimpleNamespace(report_prefill_stats=Mock()),
            maybe_send_health_check_signal=Mock(),
        )

        SchedulerDisaggregationPrefillMixin.process_batch_result_disagg_prefill(
            scheduler, batch, result
        )

        scheduler.optimistic_release_and_requeue.assert_called_once_with(req)

    def inflight_scheduler(self, reqs):
        scheduler = SchedulerDisaggregationPrefillMixin()
        scheduler.tree_cache = Mock()
        scheduler.scheduler_stage_metrics = None
        scheduler.disagg_prefill_transfer_queue = IndexedReqList(ListKind.PD_SENDING)
        move(reqs, scheduler.disagg_prefill_transfer_queue)
        scheduler.attn_cp_cpu_group = scheduler.attn_tp_cpu_group = object()
        scheduler.output_streamer = Mock()
        scheduler.send_kv_chunk = Mock()
        enter_scope(
            self,
            patch(
                "sglang.srt.disaggregation.prefill.poll_and_all_reduce_attn_cp_tp_group",
                side_effect=lambda senders, *groups: [s.poll() for s in senders],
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
        scheduler.send_kv_chunk.assert_not_called()
        # This is the existing metadata-received transition, not readiness.
        self.prefill.update_status(1, KVPoll.WaitingForInput)
        self.assertEqual(scheduler.process_disagg_prefill_transfer_queue(), [])
        scheduler.send_kv_chunk.assert_called_once_with(req, last_chunk=True)
        self.assertFalse(req.pending_bootstrap)

    def test_parked_prefill_reclaims_only_one_slot(self):
        reqs = [Req(str(i), "", [1], SamplingParams()) for i in range(2)]
        for i, req in enumerate(reqs):
            req.pending_bootstrap = True
            req.disagg_kv_sender = self.sender(room=i + 1)
        scheduler = self.inflight_scheduler(reqs)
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

    def drain_transfer_queue(self, reqs):
        scheduler = self.inflight_scheduler(reqs)
        scheduler.request_retirer = release_only_retirer(scheduler.tree_cache)
        scheduler.req_to_metadata_buffer_idx_allocator = Mock()
        scheduler._release_mm_inputs = MethodType(
            Scheduler._release_mm_inputs, scheduler
        )
        return scheduler.process_disagg_prefill_transfer_queue()

    def test_transferred_request_releases_multimodal_features(self):
        done = self.mm_req("done", sent=True)
        transferring = self.mm_req("transferring", sent=False)
        mm_inputs = done.multimodal_inputs

        self.assertEqual(self.drain_transfer_queue([done, transferring]), [done])

        mm_inputs.release_features.assert_called_once_with()
        self.assertIsNone(done.multimodal_inputs)
        transferring.multimodal_inputs.release_features.assert_not_called()

    def test_transferred_session_request_keeps_multimodal_features(self):
        req = self.mm_req("session", sent=True, session=object())

        self.assertEqual(self.drain_transfer_queue([req]), [req])

        req.multimodal_inputs.release_features.assert_not_called()

    def test_success_is_sent_once_after_all_sender_state_is_cleared(self):
        sender, receiver = self.sender(), self.receiver()
        self.flush()
        sender.mark_prefill_complete()
        self.flush()
        self.prefill.conclude_transfer(bootstrap_room=1, status=KVPoll.Success)
        self.assertEqual(sender.poll(), KVPoll.Success)
        self.prefill.req_to_decode_prefix_len[1] = 0
        self.prefill.transfer_infos[1] = {}
        send = self.prefill.send_kv_status_message
        next_transfer = []

        def success(**kwargs):
            self.assertEqual(kwargs["status"], KVPoll.Success)
            for table in (
                self.prefill.deferred_bootstrap.rooms,
                self.prefill.request_status,
                self.prefill.req_to_decode_prefix_len,
                self.prefill.transfer_infos,
            ):
                self.assertNotIn(1, table)
            send(**kwargs)
            self.flush()
            self.assertEqual(receiver.poll(), KVPoll.Success)
            receiver.clear()
            # Resume immediately, before the old clear() call even returns.
            new_sender, new_receiver = self.sender(), self.receiver()
            self.flush()
            next_transfer.extend((new_sender, new_receiver))

        self.prefill.send_kv_status_message = Mock(side_effect=success)
        sender.clear()
        sender.clear()
        self.prefill.send_kv_status_message.assert_called_once()
        new_sender, new_receiver = next_transfer
        self.assertIs(self.prefill.deferred_bootstrap.rooms[1].owner, new_sender)
        self.assertEqual(new_receiver.poll(), KVPoll.Bootstrapping)
        self.assertEqual(list(self.wire), [])

    def test_worker_cleanup_finishes_before_sender_can_report_success(self):
        sender, receiver = self.sender(), self.receiver()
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
                requires_dcp_relayout=False, dst_aux_ptrs=[], dst_aux_item_lens=None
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

        def during_cleanup(room, default=None):
            # The worker has finished writes and decremented its counter, but
            # is still deleting room-indexed state. Force a scheduler poll here.
            self.assertEqual(mgr._staging_outstanding[room], 0)
            self.assertEqual(sender.poll(), KVPoll.Transferring)
            self.flush()
            self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)
            cleanup_observed.append(room)

        mgr.req_to_decode_prefix_len = SimpleNamespace(pop=during_cleanup)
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
        self.assertEqual(sender.poll(), KVPoll.Success)
        self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)
        mgr.req_to_decode_prefix_len = {}
        sender.clear()
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.Success)

    def test_recompute_http_error_after_success_before_retirement_is_ignored(self):
        sender, receiver = self.sender(), self.receiver()
        self.flush()
        sender.mark_prefill_complete()
        self.flush()
        self.prefill.conclude_transfer(bootstrap_room=1, status=KVPoll.Success)
        self.assertEqual(sender.poll(), KVPoll.Success)
        sender.clear()
        self.flush()
        # Success is in the status table, but the scheduler has not polled it.
        self.assertIsNone(receiver.conclude_state)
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

    def test_rebootstrap_dispatches_once_across_init_and_metadata(self):
        for policy in ("early", "prefill_complete"):
            with self.subTest(policy=policy):
                override = get_context().override_server_args(
                    disaggregation_decode_allocation_policy=policy
                )
                override.install()
                try:
                    receiver = Mock(conclude_state=None)
                    req = SimpleNamespace(
                        bootstrap_host="prefill",
                        build_rebootstrap_payload=lambda: {"rid": "resume"},
                        time_stats=Mock(),
                    )
                    entry = DecodeRequest(
                        req=req, kv_receiver=receiver, is_rebootstrap=True
                    )
                    queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
                    queue.kv_manager = Mock()
                    queue.req_to_metadata_buffer_idx_allocator = Mock()
                    queue._transfer_page_indices = Mock(return_value=[0])
                    queue.token_to_kv_pool_allocator = SimpleNamespace(storage=None)
                    queue.req_to_token_pool = Mock()
                    queue.transfer_queue = SimpleNamespace(
                        enable_staging=False, enable_deferred_kv_release=False
                    )
                    queue._num_published_destinations = 0
                    queue.scheduler = SimpleNamespace(enable_overlap=False)
                    events = Mock()
                    events.attach_mock(receiver.send_metadata, "metadata")
                    events.attach_mock(
                        queue.kv_manager.submit_prefill_recompute, "recompute"
                    )
                    queue._init_receiver(entry, 0)
                    queue._send_kv_metadata(entry, [0], 1)
                    queue.kv_manager.submit_prefill_recompute.assert_called_once_with(
                        receiver, {"rid": "resume"}
                    )
                    self.assertEqual(
                        [event[0] for event in events.mock_calls],
                        (
                            ["metadata", "recompute"]
                            if policy == "early"
                            else ["recompute", "metadata"]
                        ),
                    )
                    self.assertEqual(queue._num_published_destinations, 1)
                finally:
                    override.restore()

    def test_normal_bootstrap_keeps_room_without_dispatching_recompute(self):
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue._check_if_req_exceed_kv_capacity = Mock(return_value=False)
        req = SimpleNamespace(
            bootstrap_room=7,
            bootstrap_host="prefill",
            bootstrap_port=8998,
            disagg_prefill_dp_rank=None,
            to_finish=None,
            finished_reason=None,
        )
        receiver = Mock(conclude_state=None)
        entry = DecodeRequest(req=req, kv_receiver=receiver)
        queue._create_receiver_and_enqueue = Mock(return_value=entry)
        queue.kv_manager = SimpleNamespace(
            prefill_info_table={
                "prefill:8998": SimpleNamespace(dp_size=1),
            },
            submit_prefill_recompute=Mock(),
        )
        queue.add(req)
        self.assertEqual(req.bootstrap_room, 7)
        receiver.init.assert_called_once_with(0)
        queue.kv_manager.submit_prefill_recompute.assert_not_called()
        self.assertFalse(entry.waiting_for_input)

    def test_rebootstrap_keeps_room_and_prefill_rank(self):
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue._check_if_req_exceed_kv_capacity = Mock(return_value=False)
        queue.queue = []
        queue._create_receiver_and_enqueue = Mock()
        queue._init_receiver = Mock()
        req = SimpleNamespace(
            bootstrap_room=1,
            bootstrap_host="prefill",
            bootstrap_port=8998,
            disagg_prefill_dp_rank=3,
        )
        queue.kv_manager = SimpleNamespace(
            prefill_info_table={"prefill:8998": SimpleNamespace(dp_size=4)}
        )
        queue.add(req, is_rebootstrap=True)
        self.assertEqual(req.bootstrap_room, 1)
        queue._init_receiver.assert_called_once_with(
            queue._create_receiver_and_enqueue.return_value, 3
        )
        queue.add(req, is_rebootstrap=True)
        self.assertEqual(req.bootstrap_room, 1)
        self.assertEqual(req.disagg_prefill_dp_rank, 3)


if __name__ == "__main__":
    unittest.main()
