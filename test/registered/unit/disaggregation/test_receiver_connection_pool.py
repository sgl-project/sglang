"""Unit tests for srt/disaggregation/common/conn — receiver connection_pool invalidation."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


import asyncio
import ctypes
import struct
import threading
import unittest
from collections import defaultdict
from itertools import product
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import msgspec
import numpy as np
import zmq

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common import legacy
from sglang.srt.disaggregation.common.conn import (
    CommonKVBootstrapServer,
    CommonKVManager,
    CommonKVReceiver,
)
from sglang.srt.disaggregation.common.staging_handler import DecodeStagingHandler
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
from sglang.test.mori_stub import mori_stub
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
    )
    receiver._connection_pool_entries = entries
    return receiver


class _FetchingReceiver(_ConcreteReceiver):
    def _get_bootstrap_info_from_server(
        self, prefill_dp_rank, prefill_cp_rank, target_tp_rank, target_pp_rank
    ):
        self.fetch_count += 1
        return {"rank_ip": "10.0.0.1", "rank_port": 2001, "pp_rank": target_pp_rank}

    def _register_kv_args(self):
        return True


def _fetching_receiver(connection_pool):
    receiver = object.__new__(_FetchingReceiver)
    receiver.prefill_info = SimpleNamespace(bootstrap_epoch=None)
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
    return receiver


class TestReceiverConnectionPool(CustomTestCase):
    def test_heartbeat_rediscovers_rebuilt_prefill(self):
        addr = "prefill:8998"
        epoch_header = "X-SGLang-Bootstrap-Epoch"
        with patch.object(CommonKVBootstrapServer, "run"):
            server = CommonKVBootstrapServer("127.0.0.1", 8998, role_switch=True)
        row = dict(
            attn_tp_size=2,
            attn_cp_size=1,
            attn_dp_size=1,
            pp_size=1,
            system_dp_size=1,
            attn_tp_rank=0,
            attn_cp_rank=0,
            attn_dp_rank=0,
            pp_rank=0,
            system_dp_rank=0,
            rank_ip="127.0.0.1",
            rank_port=17000,
            page_size=1,
            kv_cache_dtype="auto",
        )

        def register(rank, epoch):
            req = SimpleNamespace(
                json=AsyncMock(return_value=dict(row, attn_tp_rank=rank)),
                headers={epoch_header: epoch},
            )
            return asyncio.run(server._handle_route_put(req)).status

        def get(**query):
            return asyncio.run(server._handle_route_get(SimpleNamespace(query=query)))

        def topology():
            return get(
                prefill_dp_rank="-1",
                prefill_cp_rank="-1",
                target_tp_rank="-1",
                target_pp_rank="-1",
            )

        old = get(epoch="1").headers[epoch_header]
        self.assertEqual(register(0, old), 200)
        self.assertEqual(register(1, old), 200)
        info = SimpleNamespace(bootstrap_epoch=topology().headers[epoch_header])
        self.assertEqual(info.bootstrap_epoch, old)
        key = f"{addr}_0_0_0"
        stale = [{"rank_ip": row["rank_ip"], "rank_port": row["rank_port"]}]
        manager = _manager()
        manager.connection_lock = threading.Lock()
        manager.session_pool_lock = threading.Lock()
        manager.connection_pool = {key: stale, "other:8998_0_0_0": []}
        fixed_addr = "other:8998"
        manager.prefill_info_table = {
            addr: info,
            fixed_addr: SimpleNamespace(bootstrap_epoch=None),
        }
        session = Mock()
        fixed_session = Mock()
        fixed_session.get.return_value.status_code = 200
        manager.session_pool = {addr: session, fixed_addr: fixed_session}
        manager.heartbeat_failures = {}
        manager.max_failures = 3
        manager.heartbeat_interval = 0
        # D misses the entire P->D->P. Neither a delayed retirement nor a
        # stale PUT may erase or repopulate the rebuilt topology.
        retire = SimpleNamespace(
            method="DELETE",
            headers={"Authorization": "Bearer test", epoch_header: old},
        )
        with patch(
            "sglang.srt.disaggregation.common.conn.get_serving",
            return_value=SimpleNamespace(admin_api_key="test"),
        ):
            self.assertEqual(asyncio.run(server._handle_route(retire)).status, 204)
            self.assertEqual(topology().status, 503)
            new = get(epoch="1").headers[epoch_header]
            self.assertNotEqual(old, new)
            self.assertEqual(register(0, old), 409)
            self.assertEqual(register(0, new), 200)
            self.assertEqual(register(0, new), 200)
            self.assertEqual(topology().status, 503)
            self.assertEqual(register(1, new), 200)
            self.assertEqual(asyncio.run(server._handle_route(retire)).status, 204)
        self.assertEqual(topology().status, 200)
        session.get.return_value = SimpleNamespace(
            status_code=200, headers=get(epoch="1").headers
        )
        manager._heartbeat_shutdown = Mock()
        manager._heartbeat_shutdown.is_set.return_value = False
        manager._heartbeat_shutdown.wait.side_effect = [False, True]
        with patch.object(CommonKVReceiver, "disconnect_endpoint") as disconnect:
            manager._start_heartbeat_checker_thread().join(5)
            disconnect.assert_called_once_with("tcp://127.0.0.1:17000")
        self.assertEqual(session.get.call_args.args[0], f"http://{addr}/route?epoch=1")
        self.assertEqual(
            fixed_session.get.call_args.args[0], f"http://{fixed_addr}/health"
        )
        self.assertIn(fixed_addr, manager.prefill_info_table)
        self.assertNotIn(addr, manager.prefill_info_table)
        self.assertEqual(manager.connection_pool, {"other:8998_0_0_0": []})
        receiver = _fetching_receiver(manager.connection_pool)
        receiver.prefill_info = SimpleNamespace(bootstrap_epoch=new)
        receiver.kv_mgr.prefill_info_table = {addr: receiver.prefill_info}
        receiver._register_kv_args = Mock(return_value=True)
        receiver._setup_bootstrap_infos()
        receiver._register_kv_args.assert_called_once()

    def test_next_receiver_refetches_after_invalidation(self):
        stale = [{"rank_ip": "10.0.0.1", "rank_port": 1001}]
        connection_pool = {"prefill:8998_0_0_0": stale}
        stale_receiver = _receiver(
            connection_pool,
            {"prefill:8998_0_0_0": stale},
        )
        stale_receiver.invalidate_cached_bootstrap_infos()

        receiver = _fetching_receiver(connection_pool)
        receiver._setup_bootstrap_infos()

        self.assertEqual(receiver.fetch_count, 1)
        self.assertEqual(receiver.bootstrap_infos[0]["rank_port"], 2001)
        self.assertIs(
            connection_pool["prefill:8998_0_0_0"],
            receiver._connection_pool_entries["prefill:8998_0_0_0"],
        )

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
                    frames = frames[1:]
                    parse_register = nixl_legacy.parse_register
                else:
                    parse_register = mooncake_legacy.parse_register
                info = parse_register(frames)
                self.assertEqual(info.dst_aux_item_lens, [64] if exchange else None)
                self.assertEqual(info.dst_kv_item_lens, [16])
                self.assertEqual(info.dst_state_item_lens, [[32]])
                self.assertTrue(info.dst_draft_rows_dcp_collapsed)
                if backend == "mooncake":
                    self.assertEqual(info.num_draft_entries, 0)
                    # A peer that predates the draft-count field parses None.
                    legacy_info = parse_register(frames[:-2])
                    self.assertIsNone(legacy_info.num_draft_entries)
                    self.assertEqual(legacy_info.dst_kv_item_lens, [16])
                    with_draft = parse_register(frames[:-2] + [b"1"])
                    self.assertEqual(with_draft.num_draft_entries, 1)
                if backend == "nixl":
                    self.assertEqual(info.dst_state_data_lens, [[512]])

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
