"""Unit tests for srt/disaggregation/common/conn — receiver connection_pool invalidation."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


import ctypes
import struct
import threading
import unittest
from collections import defaultdict
from itertools import product
from types import SimpleNamespace
from unittest.mock import Mock, patch

import msgspec
import numpy as np
import zmq

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common import legacy
from sglang.srt.disaggregation.common.conn import (
    CommonKVManager,
    CommonKVReceiver,
    PrefillServerInfo,
)
from sglang.srt.disaggregation.common.staging_handler import DecodeStagingHandler
from sglang.srt.disaggregation.decode import _AsyncMetadataSender
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.mooncake.conn import (
    MooncakeKVManager,
)
from sglang.srt.disaggregation.mooncake.wire import legacy as mooncake_legacy
from sglang.srt.disaggregation.nixl.conn import (
    NixlKVManager,
)
from sglang.srt.disaggregation.nixl.wire import legacy as nixl_legacy
from sglang.srt.runtime_context import get_context
from sglang.test.mooncake_utils import attach_mooncake_transport
from sglang.test.mori_stub import mori_stub
from sglang.test.nixl_utils import attach_nixl_transport
from sglang.test.test_utils import CustomTestCase


class _ConcreteReceiver(CommonKVReceiver):
    def poll(self) -> KVPoll:
        raise NotImplementedError

    def failure_exception(self):
        raise NotImplementedError


def _manager(manager_class=CommonKVManager):
    """Construct control-plane state without creating an engine or worker threads."""
    manager = manager_class.__new__(manager_class)
    manager.request_status = {}
    manager.prefill_info_table = {}
    manager.prefill_response_tracker = {}
    manager.required_prefill_response_num_table = {}
    manager.addr_to_rooms_tracker = defaultdict(set)
    manager._staging_outstanding = {}
    manager._deferred_ack_targets = {}
    manager._deferred_ack_poisoned_rooms = set()
    manager.enable_staging = False
    manager.customized_info_enabled = False
    manager.exchange_aux_item_lens = False
    manager.decode_enable_radix_cache = False
    return manager


def _receiver(connection_pool, entries):
    receiver = object.__new__(_ConcreteReceiver)
    receiver.kv_mgr = SimpleNamespace(
        connection_pool=connection_pool,
        connection_lock=threading.Lock(),
        note_stale_route=lambda addr, room: None,
    )
    receiver._connection_pool_entries = entries
    receiver.bootstrap_addr = "prefill:8998"
    return receiver


class _FetchingReceiver(_ConcreteReceiver):
    def _get_bootstrap_info_from_server(
        self, prefill_dp_rank, prefill_cp_rank, target_tp_rank, target_pp_rank
    ):
        self.fetch_count += 1
        # the real fetch stamps each row with its reply's generation
        return {
            "rank_ip": "10.0.0.1",
            "rank_port": 2001,
            "pp_rank": target_pp_rank,
            "generation": 0,
        }

    def _register_kv_args(self):
        return True


def _fetching_receiver(connection_pool):
    receiver = object.__new__(_FetchingReceiver)
    receiver.kv_mgr = SimpleNamespace(
        connection_pool=connection_pool,
        connection_lock=threading.Lock(),
        is_mla_backend=False,
    )
    receiver.bootstrap_addr = "prefill:8998"
    receiver.bootstrap_room = 1
    receiver.prefill_dp_rank = 0
    receiver.target_cp_ranks = [0]
    receiver.target_tp_rank = 0
    receiver.target_tp_ranks = [0]
    receiver.target_pp_ranks = [0]
    receiver._connection_pool_entries = {}
    receiver.fetch_count = 0
    # init() sets it first; a real PrefillServerInfo so fields main's code
    # reads but this test does not set keep their dataclass defaults.
    receiver.prefill_info = PrefillServerInfo(
        attn_tp_size=1,
        attn_cp_size=1,
        dp_size=1,
        pp_size=1,
        page_size=None,
        kv_cache_dtype=None,
        follow_bootstrap_room=False,
        generation=0,
    )
    return receiver


class TestReceiverConnectionPool(CustomTestCase):
    def test_next_receiver_refetches_after_invalidation(self):
        stale = [{"rank_ip": "10.0.0.1", "rank_port": 1001}]
        # The key carries the negotiated version; this receiver is on legacy.
        key = "prefill:8998_0_0_0_0.0"
        connection_pool = {key: stale}
        stale_receiver = _receiver(connection_pool, {key: stale})
        stale_receiver.invalidate_cached_bootstrap_infos()

        receiver = _fetching_receiver(connection_pool)
        receiver._setup_bootstrap_infos()

        self.assertEqual(receiver.fetch_count, 1)
        self.assertEqual(receiver.bootstrap_infos[0]["rank_port"], 2001)
        self.assertIs(connection_pool[key], receiver._connection_pool_entries[key])

    def test_a_renegotiated_version_registers_again(self):
        """A cached entry carries the registration made over the version in
        force when it was cached. After a rollback renegotiates a lower one,
        reusing it would skip a REGISTER the new wire never sent, and the next
        transfer fails as unregistered."""
        cached = [{"rank_ip": "10.0.0.1", "rank_port": 1001, "generation": 0}]
        cached_under_tv2 = "prefill:8998_0_0_0_1.2"

        def receiver_at(transport_ver):
            receiver = _fetching_receiver({cached_under_tv2: cached})
            receiver.prefill_info.header_ver = 1
            receiver.prefill_info.transport_ver = transport_ver
            receiver._setup_bootstrap_infos()
            return receiver

        self.assertEqual(receiver_at(2).fetch_count, 0)
        self.assertEqual(receiver_at(1).fetch_count, 1)

    @patch("sglang.srt.disaggregation.common.conn.time.time", return_value=3.0)
    def test_waiting_timeout_invalidates_cached_generation(self, _mock_time):
        stale = [{"rank_ip": "10.0.0.1", "rank_port": 1001}]
        receiver = _receiver({"key": stale}, {"key": stale})
        receiver.bootstrap_room = 1
        receiver.bootstrap_infos = stale
        receiver.init_time = 1.0
        receiver.abort_notified = True
        receiver.kv_mgr.waiting_timeout = 1.0
        receiver.kv_mgr.record_failure = Mock()
        receiver.kv_mgr.update_status = Mock()

        self.assertEqual(receiver._check_waiting_timeout(), KVPoll.Failed)
        self.assertEqual(receiver.kv_mgr.connection_pool, {})

    def test_replacement_rank_lookup_validates_watermark_policy(self):
        prefill_info = object()
        prefill_info_table = {"prefill:8998": prefill_info}
        receiver = _receiver({}, {})
        receiver.bootstrap_addr = "prefill:8998"
        receiver.prefill_info = prefill_info
        receiver.kv_mgr.prefill_info_table = prefill_info_table
        receiver.kv_mgr._note_prefill_generation = Mock()
        receiver.invalidate_cached_bootstrap_infos()
        self.assertIs(prefill_info_table["prefill:8998"], prefill_info)

        for local_policy, remote_policy, expected_ok in (
            (None, None, True),
            ("wm-a", "wm-a", True),
            ("wm-a", "wm-b", False),
            ("wm-a", None, False),
            (None, "wm-a", False),
        ):
            receiver.kv_mgr.kv_args = SimpleNamespace(watermark_policy=local_policy)
            payload = {"rank_ip": "10.0.0.2", "rank_port": 2002}
            if remote_policy is not None:
                payload["watermark_policy"] = remote_policy
            resp = SimpleNamespace(
                status_code=200, headers={}, json=lambda p=payload: dict(p)
            )
            session = SimpleNamespace(get=lambda *args, **kwargs: resp)
            with patch(
                "sglang.srt.disaggregation.common.conn._get_bootstrap_session",
                return_value=session,
            ):
                got = receiver._get_bootstrap_info_from_server(0, 0, 0, 0)
            if expected_ok:
                self.assertEqual(got["rank_port"], 2002)
            else:
                self.assertIsNone(got)


class TestReceiverControlMessages(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        stub = mori_stub()
        if stub is not None:
            stub.start()
            cls.addClassCleanup(stub.stop)
        from sglang.srt.disaggregation.mori.conn import MoriKVManager
        from sglang.srt.disaggregation.mori.wire import legacy as mori_legacy

        cls.mori_legacy = mori_legacy
        cls.backends = {
            "mooncake": MooncakeKVManager,
            "nixl": NixlKVManager,
            "mori": MoriKVManager,
        }

    def _make_receiver(self, backend):
        manager = _manager(self.backends[backend])
        manager.local_ip = "127.0.0.1"
        manager.rank_port = 5000
        manager.attn_tp_size = 2
        manager.dcp_size, manager.dcp_rank = 1, 0
        manager.kv_args = SimpleNamespace(
            kv_data_ptrs=[0x1000],
            kv_data_lens=[256],
            kv_item_lens=[16],
            kv_data_mem_kinds=["VRAM"],
            dsa_kv_format=None,
            kv_layer_ids=[7],
            aux_data_ptrs=[0x2000],
            aux_item_lens=[64],
            state_data_ptrs=[[0x3000]],
            state_data_lens=[[512]],
            state_item_lens=[[32]],
            state_dim_per_tensor=[[4]],
            state_layer_ids=[[7]],
            engine_rank=0,
            gpu_id=0,
            draft_rows_dcp_collapsed=True,
            num_draft_entries=0,
            dsa_index_k_replicated=False,
        )
        # The mori package imports conn.py, so this needs the stub of setUpClass.
        from sglang.srt.disaggregation.mori.buffers import BufferKeys, BufferKind

        manager._local_keys = BufferKeys.for_buffers([0x1000], [0x2000], [[0x3000]])
        mori_descs = {
            BufferKind.KV: b"kv-desc",
            BufferKind.AUX: b"aux-desc",
            BufferKind.STATE: b"state-desc",
        }
        manager.transport = SimpleNamespace(
            session_id="mooncake-peer",
            agent_name="nixl-peer",
            agent_metadata=b"agent-desc",
            engine_key="mori-peer",
            engine_desc_blob=b"engine-desc",
            mem_desc_blobs=lambda keys: [mori_descs[key.kind] for key in keys],
        )
        if backend == "mooncake":
            attach_mooncake_transport(
                manager,
                SimpleNamespace(
                    batch_register=lambda ptrs, lengths: 0,
                    get_session_id=lambda: "mooncake-peer",
                ),
                kv=manager.kv_args.kv_data_ptrs,
                aux=manager.kv_args.aux_data_ptrs,
                state=manager.kv_args.state_data_ptrs,
                sessions=(),
            )
        elif backend == "nixl":
            manager.enable_unified_memory = False
            attach_nixl_transport(
                manager,
                SimpleNamespace(
                    name="nixl-peer",
                    get_agent_metadata=lambda: b"agent-desc",
                    register_memory=lambda descs, kind: descs,
                ),
                gpu_id=manager.kv_args.gpu_id,
                kv=manager.kv_args.kv_data_ptrs,
                aux=manager.kv_args.aux_data_ptrs,
                state=manager.kv_args.state_data_ptrs,
                peers=(),
            )
        receiver = CommonKVReceiver(manager, "prefill:8998", 17)
        receiver.required_dst_info_num = 3
        receiver.bootstrap_infos = [
            {"rank_ip": "::1", "rank_port": port, "is_dummy": port == 6001}
            for port in (6000, 6001, 6002)
        ]
        sent = []

        def connect(info):
            def send(frames):
                sent.append((info["rank_port"], frames))

            return SimpleNamespace(send_multipart=send), threading.Lock()

        receiver._connect_to_bootstrap_server = connect
        return receiver, sent

    def _parse_mori_registration(self, frames):
        fake_engine = SimpleNamespace(unpack=lambda b: SimpleNamespace(key=b.decode()))
        with patch.object(self.mori_legacy, "EngineDesc", fake_engine):
            return self.mori_legacy.parse_register(frames[1:])

    def test_a_refused_registration_tells_every_waiting_prefill(self):
        """A prefill that has bound the room is told while the decode still
        holds the endpoints. The cached route answer carried the refused
        version, and every room of the batch is bound to the address while each
        is refused, so the last of them to clear is the one that drops it."""
        receiver, sent = self._make_receiver("mooncake")
        mgr = receiver.kv_mgr
        mgr.prefill_info_table["prefill:8998"] = object()
        # The second room of the same batch, bound by its own constructor.
        sibling = CommonKVReceiver(mgr, "prefill:8998", 18)
        sibling.required_dst_info_num = 3
        sibling.bootstrap_infos = receiver.bootstrap_infos
        sibling._connect_to_bootstrap_server = receiver._connect_to_bootstrap_server
        mgr.registration_unsupported_reason = lambda version: "nope"
        mgr.record_failure = Mock()
        mgr.update_status = Mock()

        self.assertFalse(receiver._register_kv_args())

        mgr.record_failure.assert_called_once_with(17, "nope")
        mgr.update_status.assert_called_once_with(17, KVPoll.Failed)
        self.assertEqual(receiver.conclude_state, KVPoll.Failed)
        # One abort per endpoint, and no registration.
        self.assertEqual([port for port, _ in sent], [6000, 6001, 6002])
        self.assertTrue(all(len(frames) <= 4 for _, frames in sent))

        # _resolve_pending_reqs() initializes every room of a batch before any
        # of them clears, so both refusals see a sibling still bound.
        self.assertFalse(sibling._register_kv_args())
        self.assertIn("prefill:8998", mgr.prefill_info_table)
        # A request that binds the address after the refusal does not hold the
        # refused answer: under steady traffic it would never be dropped.
        CommonKVReceiver(mgr, "prefill:8998", 19)
        receiver.clear()
        self.assertIn("prefill:8998", mgr.prefill_info_table)

        sibling.clear()

        self.assertNotIn("prefill:8998", mgr.prefill_info_table)
        self.assertEqual(len(sent), 6)

    def test_a_timed_out_room_renegotiates_the_route(self):
        """Bootstrapped, sent, then silence: the peer at this address may no
        longer speak the version the cached answer negotiated, and only a fresh
        /route can say. Dropping the endpoints alone leaves the version."""
        receiver, _ = self._make_receiver("mooncake")
        mgr = receiver.kv_mgr
        mgr.prefill_info_table["prefill:8998"] = object()
        mgr.connection_pool, mgr.connection_lock = {}, threading.Lock()
        mgr.waiting_timeout = 0.0
        mgr.record_failure = Mock()
        mgr.update_status = Mock()
        sibling = CommonKVReceiver(mgr, "prefill:8998", 18)
        for room in (receiver, sibling):
            room.init_time = 0.0
            room.abort_notified = True
            self.assertEqual(room._check_waiting_timeout(), KVPoll.Failed)

        # Both timed out against the same answer, so the first one out leaves
        # it for the other; the last one drops it.
        receiver.clear()
        self.assertIn("prefill:8998", mgr.prefill_info_table)

        sibling.clear()

        self.assertNotIn("prefill:8998", mgr.prefill_info_table)

    def test_a_room_waiting_out_its_prefill_renegotiates_too(self):
        """Under a deferred policy the room waits in Bootstrapping instead, so
        the same reasoning has to reach that timeout: a tv1 prefill drops the
        tv2 BOOTSTRAP and the room never gets as far as the transfer."""
        receiver, _ = self._make_receiver("mooncake")
        mgr = receiver.kv_mgr
        mgr.prefill_info_table["prefill:8998"] = object()
        mgr.connection_pool, mgr.connection_lock = {}, threading.Lock()
        mgr.waiting_timeout = 0.0
        mgr.request_status = {17: KVPoll.Bootstrapping}
        mgr.record_failure = Mock()
        receiver.abort = lambda: None
        receiver._prefill_wait_start = 0.0

        self.assertEqual(receiver.poll(), KVPoll.Failed)

        receiver.clear()
        self.assertNotIn("prefill:8998", mgr.prefill_info_table)

    def test_a_room_waiting_out_its_prefill_drops_the_endpoints_too(self):
        """A prefill that restarted unnoticed left its old endpoints pooled. The
        renegotiated route names the same version, hence the same pool key, so
        every later room would wait on the dead endpoints again."""
        receiver, sent = self._make_receiver("mooncake")
        mgr = receiver.kv_mgr
        stale = receiver.bootstrap_infos
        mgr.prefill_info_table["prefill:8998"] = object()
        mgr.connection_pool, mgr.connection_lock = {"key": stale}, threading.Lock()
        receiver._connection_pool_entries = {"key": stale}
        mgr.waiting_timeout = 0.0
        mgr.request_status = {17: KVPoll.Bootstrapping}
        mgr.record_failure = Mock()
        receiver._prefill_wait_start = 0.0

        self.assertEqual(receiver.poll(), KVPoll.Failed)

        self.assertEqual(mgr.connection_pool, {})
        # The room's own endpoints still get its ABORT.
        self.assertEqual([port for port, _ in sent], [6000, 6001, 6002])

    def test_a_bound_rebootstrap_keeps_its_own_route(self):
        """A timeout or a replacement at the same address rewrites the shared
        /route answer. A request already bound to that address still has to
        reach the prefill it bootstrapped under, so its own copy decides."""
        mgr = _manager()
        # A replacement prefill has already registered at this address.
        mgr.prefill_info_table["prefill:8998"] = SimpleNamespace(
            prefill_http_port=30001
        )
        receiver = SimpleNamespace(
            bootstrap_addr="prefill:8998",
            prefill_info=SimpleNamespace(prefill_http_port=30000),
        )

        self.assertEqual(
            CommonKVManager._resolve_rebootstrap_prefill_url(mgr, receiver),
            "http://prefill:30000",
        )

    def test_a_failed_room_skips_the_rebootstrap_post(self):
        """A heartbeat can fail the room after its metadata went out. The route
        is still bound, so the POST would reach the prefill and have it write
        pages the decode may already have given to another request."""
        mgr = _manager()
        mgr.attn_tp_rank = mgr.attn_cp_rank = mgr.pp_rank = 0
        mgr.request_status = {7: KVPoll.Failed}
        mgr.failure_records, mgr.failure_lock = {}, threading.Lock()
        posted = []
        mgr._ensure_prefill_recompute_executor = lambda: SimpleNamespace(
            submit=lambda *args: posted.append(args)
        )
        aborted = []
        receiver = SimpleNamespace(
            bootstrap_room=7,
            bootstrap_addr="prefill:8998",
            prefill_info=SimpleNamespace(prefill_http_port=30000),
            _lifecycle_lock=threading.Lock(),
            _owns_bootstrap_room=True,
            conclude_state=KVPoll.Failed,
            abort=lambda: aborted.append(7),
        )

        CommonKVManager.submit_prefill_recompute(mgr, receiver, {"rid": "r"})

        self.assertEqual(posted, [])
        self.assertEqual(aborted, [7])
        self.assertIn("failed before its /generate", mgr.failure_records[7])

    def test_mori_validates_aux_layout_once_per_peer(self):
        sender, _ = self._make_receiver("mori")
        prefill = sender.kv_mgr
        prefill.disaggregation_mode = DisaggregationMode.PREFILL
        prefill.decode_kv_args_table = {}
        prefill._peers = {}
        prefill.transport.import_registration = Mock()
        prefill.transfer_lock = threading.Lock()
        prefill.request_status[17] = KVPoll.WaitingForInput
        prefill.send_kvcache = Mock(return_value=[])
        prefill.validate_aux_buffers = Mock(wraps=prefill.validate_aux_buffers)
        indices = np.array([0], dtype=np.int32)

        def register_peer(width):
            receiver, _ = self._make_receiver("mori")
            decode = receiver.kv_mgr
            decode.transport.engine_key = f"mori-peer-{width}"
            decode.transport.engine_desc_blob = f"mori-peer-{width}".encode("ascii")
            decode.kv_args.aux_item_lens = [width]
            info = self._parse_mori_registration(
                decode.build_receiver_registration_message()
            )
            prefill._add_remote_peer(info)
            return SimpleNamespace(
                engine_key=info.engine_key, is_dummy=False, dst_kv_indices=indices
            )

        with get_context().override_server_args(
            disaggregation_enable_kv_checksum=False
        ):
            good = register_peer(64)
            bad = register_peer(32)
            self.assertEqual(prefill.validate_aux_buffers.call_count, 2)
            prefill.transfer_infos = {17: {good.engine_key: good}}
            for _ in range(2):
                prefill._submit_kv_transfer(17, indices, slice(0, 1), False)
            self.assertEqual(prefill.send_kvcache.call_count, 2)

            prefill.transfer_infos[17][bad.engine_key] = bad
            prefill.send_kvcache.reset_mock()
            with self.assertRaisesRegex(ValueError, "metadata buffer layout mismatch"):
                prefill._submit_kv_transfer(17, indices, slice(0, 1), False)
            prefill.send_kvcache.assert_not_called()
            self.assertEqual(prefill.validate_aux_buffers.call_count, 2)

    def test_mori_rdma_uses_registered_decode_stride(self):
        receiver, _ = self._make_receiver("mori")
        decode = receiver.kv_mgr
        decode.kv_args.aux_item_lens = [128]
        info = self._parse_mori_registration(
            decode.build_receiver_registration_message()
        )

        sender, _ = self._make_receiver("mori")
        prefill = sender.kv_mgr
        prefill._peers = {
            info.engine_key: SimpleNamespace(keys=decode._local_keys, remote=object())
        }
        prefill._submission_local = SimpleNamespace(statuses=None)
        prefill.transport.write_all = Mock(return_value=[])
        prefill.send_aux_rdma(info, prefill_aux_index=2, dst_aux_index=3, room=17)
        (copy,) = prefill.transport.write_all.call_args.kwargs["copies"]
        self.assertEqual(copy.ranges.tolist(), [[128, 384, 64]])

        # Legacy decode omitting dst_aux_item_lens falls back to TCP rather than
        # guessing prefill's stride, and sends all AUX_DATA rows (including a
        # trailing checksum) over the same locked socket ahead of Success.
        from sglang.srt.disaggregation.mori.buffers import BufferKeys

        marker = (ctypes.c_uint64 * 1)(17)
        checksum = (ctypes.c_uint64 * 2)(0x1234, 0x5678)
        prefill.kv_args.aux_data_ptrs = [
            ctypes.addressof(marker),
            ctypes.addressof(checksum),
        ]
        prefill.kv_args.aux_item_lens = [8, 16]
        prefill._local_keys = BufferKeys.for_buffers(
            [0x1000], prefill.kv_args.aux_data_ptrs, [[0x3000]]
        )
        prefill.attn_tp_rank = prefill.pp_rank = prefill.attn_cp_rank = 0
        prefill.pp_size = prefill.attn_cp_size = 1
        legacy_info = self._parse_mori_registration(
            decode.build_receiver_registration_message()[:-1]
        )
        legacy_info.dst_aux_mem_descs = [b"aux-0", b"aux-1"]
        sent = []
        prefill._send_multipart_locked = lambda endpoint, parts, is_ipv6=False: (
            sent.append((endpoint, parts))
        )
        prefill.transport.write_all.reset_mock()
        prefill.send_aux_rdma(
            legacy_info, prefill_aux_index=0, dst_aux_index=3, room=17
        )
        prefill.send_kv_status_message(
            targets=[(legacy_info.endpoint, legacy_info.dst_port)],
            bootstrap_room=17,
            status=KVPoll.Success,
        )
        prefill.transport.write_all.assert_not_called()
        self.assertEqual([ep for ep, _ in sent], ["tcp://127.0.0.1:5000"] * 3)
        self.assertEqual(
            self.mori_legacy.parse_aux_data(sent[0][1]),
            self.mori_legacy.AuxData(
                room=17, buffer_index=0, aux_index=3, data=bytes(marker)
            ),
        )
        self.assertEqual(
            self.mori_legacy.parse_aux_data(sent[1][1]),
            self.mori_legacy.AuxData(
                room=17, buffer_index=1, aux_index=3, data=bytes(checksum)
            ),
        )
        status = prefill.parse_legacy_kv_status(sent[2][1])
        self.assertIsNotNone(status)
        self.assertEqual(status.room, 17)
        self.assertEqual(status.status, int(KVPoll.Success))

    def test_registration_wire_is_preserved_for_all_peers(self):
        """Registration refactors must preserve each backend's legacy frame layout."""
        ptr = struct.pack("Q", 0x1000)
        aux = struct.pack("Q", 0x2000)
        state = struct.pack("<IIQ", 1, 8, 0x3000)
        item = struct.pack("<III", 1, 4, 32)
        dim = struct.pack("<III", 1, 4, 4)
        layer = struct.pack("I", 7)
        state_layer = struct.pack("<III", 1, 4, 7)
        expected = {
            "mooncake": [
                b"None",
                b"127.0.0.1",
                b"5000",
                b"mooncake-peer",
                ptr,
                aux,
                state,
                b"0",
                b"2",
                b"16",
                item,
                dim,
                layer,
                state_layer,
                b"",
                b"",
                b"1",
                b"0",
                b"",
                struct.pack("Q", 16),
                b"1",
                b"0",
                b"0",
            ],
            "nixl": [
                b"NixlMsgGuard",
                b"None",
                b"127.0.0.1",
                b"5000",
                b"nixl-peer",
                b"agent-desc",
                ptr,
                aux,
                state,
                b"0",
                b"2",
                b"0",
                b"16",
                item,
                dim,
                b"",
                b"",
                b"16",
                b"VRAM",
                struct.pack("Q", 16),
                state_layer,
                layer,
                b"1",
                b"0",
                struct.pack("<IIQ", 1, 8, 512),
                b"1",
            ],
            "mori": [
                b"MoriMsgGuard",
                b"None",
                b"127.0.0.1",
                b"5000",
                b"engine-desc",
                msgspec.msgpack.encode([b"kv-desc"]),
                msgspec.msgpack.encode([b"aux-desc"]),
                msgspec.msgpack.encode([[b"state-desc"]]),
                b"0",
                b"2",
                b"0",
                b"16",
                item,
                dim,
                b"1",
                b"0",
                state_layer,
                layer,
            ],
        }
        for backend, (enabled, exchange) in product(
            self.backends, ((False, False), (True, True), (False, True))
        ):
            with self.subTest(
                backend=backend, customized_info=enabled, exchange=exchange
            ):
                receiver, sent = self._make_receiver(backend)
                receiver.kv_mgr.customized_info_enabled = enabled
                receiver.kv_mgr.exchange_aux_item_lens = exchange
                expected_frames = list(expected[backend])
                if backend == "mori":
                    expected_frames.append(struct.pack("<Q", 64))
                else:
                    aux_item_lens = struct.pack("Q", 64) if exchange else b""
                    expected_frames.insert(
                        expected_frames.index(aux) + 1, aux_item_lens
                    )
                self.assertTrue(receiver._register_kv_args())
                self.assertEqual(
                    sent, [(port, expected_frames) for port in (6000, 6001, 6002)]
                )
                frames = sent[0][1]
                if backend == "mori":
                    info = self._parse_mori_registration(frames)
                    legacy = self._parse_mori_registration(frames[:-1])
                    self.assertEqual(info.dst_aux_item_lens, [64])
                    self.assertIsNone(legacy.dst_aux_item_lens)
                    self.assertEqual(info.dst_kv_layer_ids, [7])
                    continue
                if backend == "nixl":
                    info = nixl_legacy.parse_register(frames[1:]).layout
                else:
                    info = mooncake_legacy.parse_register(frames).layout
                reported = (
                    info.aux_item_lens,
                    info.kv_item_lens,
                    info.state_item_lens,
                    info.draft_rows_dcp_collapsed,
                )
                self.assertEqual(
                    reported, ([64] if exchange else None, [16], [[32]], True)
                )
                if backend == "mooncake":
                    self.assertEqual(info.num_draft_entries, 0)
                    # A peer that predates the draft-count field parses None.
                    legacy_info = mooncake_legacy.parse_register(frames[:-2]).layout
                    self.assertIsNone(legacy_info.num_draft_entries)
                    self.assertEqual(legacy_info.kv_item_lens, [16])
                    with_draft = mooncake_legacy.parse_register(
                        frames[:-2] + [b"1"]
                    ).layout
                    self.assertEqual(with_draft.num_draft_entries, 1)
                if backend == "nixl":
                    self.assertEqual(info.state_data_lens, [[512]])

    def test_async_metadata_delivery_and_failure(self):
        """The sender delivers real transfer frames and isolates a failed room."""
        ok, sent = self._make_receiver("mooncake")
        cancelled, cancelled_frames = self._make_receiver("mooncake")
        failed, _ = self._make_receiver("mooncake")
        after, after_frames = self._make_receiver("mooncake")
        failed.kv_mgr.failure_lock = threading.Lock()
        failed.kv_mgr.failure_records = {}
        ok.init_time = 1.0
        cancelled._send_cancelled = True

        def fail_send(_frames):
            raise RuntimeError("socket send failed")

        failed._connect_to_bootstrap_server = lambda _: (
            SimpleNamespace(send_multipart=fail_send),
            threading.Lock(),
        )
        args = (np.array([2, 4], dtype=np.int32),)
        kwargs = {"aux_index": 9}
        sender = _AsyncMetadataSender()
        try:
            for receiver in (failed, cancelled, ok):
                sender.submit(receiver, args, kwargs)
        finally:
            sender.close()
        self.assertGreater(ok.init_time, 1.0)
        self.assertIsNone(ok.conclude_state)
        self.assertEqual(cancelled_frames, [])
        self.assertIsNone(cancelled.init_time)
        self.assertEqual(failed.conclude_state, KVPoll.Failed)
        self.assertIn(
            "socket send failed", failed.kv_mgr.failure_records[failed.bootstrap_room]
        )
        sender.submit(after, args, kwargs)
        self.assertIsNotNone(after.init_time)
        for frames_by_port in (sent, after_frames):
            self.assertEqual([port for port, _ in frames_by_port], [6000, 6001, 6002])
            transfer = mooncake_legacy.parse_transfer(frames_by_port[0][1])
            self.assertEqual(transfer.dst_kv_indices.tolist(), [2, 4])
            self.assertEqual(transfer.dst_aux_index, 9)

    def test_metadata_wire_is_preserved_for_all_peers(self):
        for backend in self.backends:
            for states in (None, [], [[3, 5]]):
                with self.subTest(backend=backend, states=states):
                    receiver, sent = self._make_receiver(backend)
                    receiver.send_metadata(
                        np.array([2, 4], dtype=np.int32),
                        aux_index=9,
                        state_indices=states,
                        decode_prefix_len=2,
                    )
                    self.assertEqual([port for port, _ in sent], [6000, 6001, 6002])
                    for port, frames in sent:
                        dummy = port == 6001
                        indices = b"" if dummy else struct.pack("<ii", 2, 4)
                        state = (
                            struct.pack("<IIii", 1, 8, 3, 5)
                            if states and not dummy
                            else b""
                        )
                        common = [b"17", b"127.0.0.1", b"5000"]
                        if backend == "mooncake":
                            expected = common + [
                                b"mooncake-peer",
                                indices,
                                b"" if dummy else b"9",
                                state,
                                b"3",
                                b"2",
                                b"",
                            ]
                        elif backend == "nixl":
                            expected = (
                                [b"NixlMsgGuard"]
                                + common
                                + [
                                    b"nixl-peer",
                                    indices,
                                    b"9",
                                    b"3",
                                    state,
                                    b"2",
                                    b"1" if dummy else b"0",
                                ]
                            )
                        else:
                            expected = (
                                [b"MoriMsgGuard"]
                                + common
                                + [
                                    b"mori-peer",
                                    indices,
                                    b"" if dummy else b"9",
                                    state,
                                    b"3",
                                    b"2",
                                ]
                            )
                        self.assertEqual(frames, expected)

    def test_metadata_publish_restarts_waiting_timeout(self):
        receiver, _ = self._make_receiver("mooncake")
        receiver.kv_mgr.waiting_timeout = 5
        receiver.init_time = 1.0
        with patch("sglang.srt.disaggregation.common.conn.time.time", return_value=5.0):
            receiver.send_metadata(np.array([2], dtype=np.int32), aux_index=9)
        with patch("sglang.srt.disaggregation.common.conn.time.time", return_value=8.0):
            self.assertIsNone(receiver._check_waiting_timeout())

    def test_cancelled_metadata_send_preserves_cached_bootstrap_infos(self):
        receiver, _ = self._make_receiver("mooncake")
        key = "prefill:8998_0_0_0"
        receiver.kv_mgr.connection_lock = threading.Lock()
        receiver.kv_mgr.connection_pool = {key: receiver.bootstrap_infos}
        receiver._connection_pool_entries = dict(receiver.kv_mgr.connection_pool)
        sock = Mock()

        def connect(_):
            receiver.conclude_state = KVPoll.Failed
            return sock, threading.Lock()

        receiver._connect_to_bootstrap_server = connect
        receiver.send_metadata(np.array([2], dtype=np.int32), aux_index=9)

        sock.send_multipart.assert_not_called()
        self.assertIs(receiver.kv_mgr.connection_pool[key], receiver.bootstrap_infos)

    def test_failed_metadata_send_drops_cached_bootstrap_infos(self):
        """A failed metadata send must make the next request refetch prefill
        bootstrap infos instead of reusing the stale cached ones."""
        receiver, _ = self._make_receiver("mooncake")
        receiver.kv_mgr.failure_lock = threading.Lock()
        receiver.kv_mgr.failure_records = {}
        receiver._connect_to_bootstrap_server = Mock(side_effect=zmq.ZMQError())
        receiver.kv_mgr.connection_lock = threading.Lock()
        receiver.kv_mgr.connection_pool = {
            "prefill:8998_0_0_0": receiver.bootstrap_infos
        }
        receiver._connection_pool_entries = dict(receiver.kv_mgr.connection_pool)

        receiver.send_metadata(np.array([2], dtype=np.int32), aux_index=9)

        self.assertEqual(receiver.conclude_state, KVPoll.Failed)
        self.assertEqual(receiver.kv_mgr.connection_pool, {})


class TestCommonReceiverLifecycle(CustomTestCase):
    def _make_receiver(self):
        manager = _manager()
        receiver = CommonKVReceiver(manager, "prefill:8998", 17)
        manager.update_status(17, KVPoll.WaitingForInput)
        return receiver, manager

    def test_success_waits_for_all_distinct_prefill_ranks(self):
        receiver, manager = self._make_receiver()
        manager.required_prefill_response_num_table[17] = 2
        for rank in (3, 3):
            manager.apply_prefill_status(
                bootstrap_room=17, status=KVPoll.Success, prefill_rank=rank
            )
            self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)
        manager.apply_prefill_status(
            bootstrap_room=17, status=KVPoll.Success, prefill_rank=4
        )
        self.assertEqual(receiver.poll(), KVPoll.Success)
        self.assertEqual(manager.prefill_response_tracker[17], {3, 4})

    def test_chunk_ready_round_trip(self):
        _, manager = self._make_receiver()
        manager._prefill_unique_rank = lambda: 3
        manager._send_multipart_locked = Mock()
        manager._staging_handler = Mock()
        manager.send_chunk_ready(
            room=17,
            chunk_idx=2,
            page_start=8,
            num_pages=4,
            writer_id="peer_name_with_underscores",
            targets=[("127.0.0.1", 5000)],
        )
        frames = manager._send_multipart_locked.call_args.args[1]
        self.assertEqual(
            frames,
            [
                b"CHUNK_READY",
                b"17",
                b"2",
                b"8",
                b"4",
                b"peer_name_with_underscores",
                b"3",
            ],
        )
        manager.on_chunk_ready(legacy.parse_chunk_ready(frames))
        manager._staging_handler.handle_chunk_arrived.assert_called_once_with(
            17, 2, 8, 4, "peer_name_with_underscores"
        )

    def test_completion_racing_clear_cannot_recreate_rank_tracker(self):
        """A notification that observed a live room must not reinsert it after clear."""
        receiver, manager = self._make_receiver()
        observed = threading.Event()
        resume = threading.Event()

        class PausedLookup(dict):
            def __contains__(states, room):
                live = super().__contains__(room)
                observed.set()
                if not resume.wait(timeout=5):
                    raise RuntimeError("clear did not release notification lookup")
                return live

        manager.request_status = PausedLookup(manager.request_status)
        result = []
        worker = threading.Thread(
            target=lambda: result.append(
                manager.apply_prefill_status(
                    bootstrap_room=17, status=KVPoll.Success, prefill_rank=0
                )
            )
        )
        worker.start()
        try:
            self.assertTrue(observed.wait(timeout=5))
            receiver.clear()
        finally:
            resume.set()
            worker.join(timeout=5)
        self.assertFalse(worker.is_alive())
        self.assertEqual(result, [None])
        self.assertEqual(manager.prefill_response_tracker, {})

    def test_staging_release_before_send_metadata(self):
        """Overlap decode can fail a request before its held send_metadata runs;
        releasing its staging room must still work."""
        receiver, _ = self._make_receiver()
        handler = object.__new__(DecodeStagingHandler)
        handler.staging_allocator = SimpleNamespace(_scatter_stream=None)
        handler._defer_scatter = False
        decode_req = SimpleNamespace(_chunk_events=[])
        handler.release_room(17, decode_req, receiver)
        self.assertEqual(receiver.chunk_staging_infos, [])


if __name__ == "__main__":
    unittest.main()
