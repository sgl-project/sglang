"""Unit tests for Mooncake dual (device + host) KV destinations and host abort drain."""

from __future__ import annotations

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from sglang.srt.disaggregation.base.conn import (
    KVPoll,
    KVTransferDestination,
)
from sglang.srt.disaggregation.common.conn import CommonKVManager
from sglang.srt.disaggregation.common.header import (
    TransportId,
    WireCodec,
    WireVersion,
)
from sglang.srt.disaggregation.common.messages import AbortAck
from sglang.srt.disaggregation.common.peer import PeerLayout
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.mooncake.buffers import (
    BufferKeys,
    BufferKind,
    MooncakeBufferDesc,
)
from sglang.srt.disaggregation.mooncake.conn import (
    MooncakeKVManager,
    MooncakeKVReceiver,
)
from sglang.srt.disaggregation.mooncake.peer_info import KVArgsRegisterInfo
from sglang.srt.disaggregation.mooncake.wire import v2 as mooncake_v2
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.mooncake_utils import attach_mooncake_transport
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


def _make_reg_info(
    *,
    dst_kv_ptrs=None,
    dst_host_kv_ptrs=None,
    dst_host_kv_item_lens=None,
) -> KVArgsRegisterInfo:
    kv_ptrs = [0x1000_0000, 0x2000_0000] if dst_kv_ptrs is None else list(dst_kv_ptrs)
    aux_ptrs = [0x3000_0000]
    host_ptrs = (
        [0x8000_0000, 0x9000_0000]
        if dst_host_kv_ptrs is None
        else list(dst_host_kv_ptrs)
    )
    host_lens = (
        [64, 64]
        if dst_host_kv_item_lens is None and host_ptrs
        else list(dst_host_kv_item_lens or [])
    )
    keys = BufferKeys.for_buffers(kv_ptrs, aux_ptrs, [], host_ptrs)
    desc = MooncakeBufferDesc(
        session_id="decode-0:15000",
        bases=[*kv_ptrs, *aux_ptrs, *host_ptrs],
    )
    layout = PeerLayout(
        tp_rank=0,
        attn_tp_size=1,
        kv_item_len=64,
        kv_item_lens=[64] * len(kv_ptrs),
        state_item_lens=[],
        state_dim_per_tensor=[],
        kv_layer_ids=[],
        state_layer_ids=[],
        host_kv_item_lens=host_lens,
    )
    return KVArgsRegisterInfo(
        endpoint="127.0.0.1",
        dst_port=20001,
        keys=keys,
        desc=desc,
        layout=layout,
    )


class _TestMooncakeManager(MooncakeKVManager):
    def __init__(self):
        pass


class _TestMooncakeReceiver(MooncakeKVReceiver):
    def __init__(self):
        pass


class TestMooncakeHostDestination(CustomTestCase):
    def test_kv_args_registrations_includes_host_kv_buffers(self):
        mgr = _TestMooncakeManager()
        mgr.kv_args = SimpleNamespace(
            kv_data_ptrs=[0x1000, 0x2000],
            kv_data_lens=[4096, 4096],
            aux_data_ptrs=[0x3000],
            aux_data_lens=[512],
            state_data_ptrs=[],
            state_data_lens=[],
            host_kv_data_ptrs=[0x8000, 0x9000],
            host_kv_data_lens=[8192, 8192],
            gpu_id=0,
        )
        mgr._local_keys = BufferKeys.for_buffers(
            mgr.kv_args.kv_data_ptrs,
            mgr.kv_args.aux_data_ptrs,
            mgr.kv_args.state_data_ptrs,
            host_kv_data_ptrs=mgr.kv_args.host_kv_data_ptrs,
        )
        regs = mgr._kv_args_registrations()
        by_kind = {}
        for r in regs:
            by_kind.setdefault(r.key.kind, []).append(r)

        self.assertEqual([r.ptr for r in by_kind[BufferKind.KV]], [0x1000, 0x2000])
        self.assertEqual([r.device for r in by_kind[BufferKind.KV]], [0, 0])
        self.assertEqual([r.ptr for r in by_kind[BufferKind.HOST_KV]], [0x8000, 0x9000])
        self.assertEqual([r.length for r in by_kind[BufferKind.HOST_KV]], [8192, 8192])
        self.assertEqual([r.device for r in by_kind[BufferKind.HOST_KV]], [-1, -1])

    def test_wire_v2_roundtrip_host_registration_and_destination(self):
        info = _make_reg_info()
        codec = WireCodec(
            transport=TransportId.MOONCAKE,
            versions=MooncakeKVManager.supported_versions,
            bodies=MooncakeKVManager.wire_bodies,
        )
        ver = WireVersion(header_ver=1, transport_ver=mooncake_v2.TRANSPORT_VER)

        # tv2 REGISTER roundtrip
        body, blobs = mooncake_v2.encode_register(info)
        frames = codec.encode(body, version=ver, blobs=blobs)
        parsed = mooncake_v2.parse_register(codec.decode(frames))
        self.assertEqual(parsed.desc.bases, info.desc.bases)
        self.assertEqual(parsed.keys.kv, info.keys.kv)
        self.assertEqual(parsed.keys.host_kv, info.keys.host_kv)
        self.assertEqual(parsed.layout.host_kv_item_lens, info.layout.host_kv_item_lens)

        # tv2 TRANSFER roundtrip for both DEVICE and HOST
        for dest in (KVTransferDestination.DEVICE, KVTransferDestination.HOST):
            t_body, t_blobs = mooncake_v2.encode_transfer(
                room=42,
                host="127.0.0.1",
                port=20001,
                kv_indices=np.array([1, 2, 3], dtype=np.int32),
                aux_index=0,
                state_indices=[],
                required_dst_info_num=1,
                decode_prefix_len=0,
                is_dummy=False,
                destination=dest,
            )
            t_frames = codec.encode(t_body, version=ver, blobs=t_blobs)
            t_parsed = mooncake_v2.parse_transfer(
                codec.decode(t_frames), session_id="decode-0:15000"
            )
            self.assertEqual(t_parsed.destination, dest)

    def test_peer_capability_gates_wire_version_tp_match_and_state_buffers(self):
        peers = [{"rank_ip": "127.0.0.1", "rank_port": 30001, "is_dummy": False}]
        mgr, rec = self._make_decode_receiver(bootstrap_infos=peers)
        # tv2 peer with matching attn_tp_size -> supports_host_destination True
        rec.prefill_info = SimpleNamespace(
            header_ver=1, transport_ver=2, attn_tp_size=1
        )
        self.assertTrue(rec.supports_host_destination)
        # older tv1 peer -> supports_host_destination False (safe DEVICE fallback)
        rec.prefill_info = SimpleNamespace(
            header_ver=1, transport_ver=1, attn_tp_size=1
        )
        self.assertFalse(rec.supports_host_destination)
        # heterogeneous attn_tp_size (e.g. prefill TP=2, decode TP=1) -> False
        rec.prefill_info = SimpleNamespace(
            header_ver=1, transport_ver=2, attn_tp_size=2
        )
        self.assertFalse(rec.supports_host_destination)
        # missing prefill_info -> fail closed (False)
        rec.prefill_info = None
        self.assertFalse(rec.supports_host_destination)
        # window/state buffers or page-row layout -> manager gate rejects HOST
        rec.prefill_info = SimpleNamespace(
            header_ver=1, transport_ver=2, attn_tp_size=1
        )
        mgr.kv_args.host_state_data_ptrs = [[0xA000]]
        self.assertFalse(mgr.supports_host_destination)
        self.assertFalse(rec.supports_host_destination)
        mgr.kv_args.host_state_data_ptrs = None
        mgr.kv_args.state_data_ptrs = [[0xB000]]
        self.assertFalse(mgr.supports_host_destination)
        mgr.kv_args.state_data_ptrs = []
        mgr.kv_args.main_kv_page_row = True
        self.assertFalse(mgr.supports_host_destination)
        mgr.kv_args.main_kv_page_row = False
        # deferred decode KV release disabled -> manager rejects HOST
        mgr.enable_deferred_decode_kv_release = False
        self.assertFalse(mgr.supports_host_destination)
        self.assertFalse(rec.supports_host_destination)

    def _make_prefill_manager(self, peer_info: KVArgsRegisterInfo):
        mgr = _TestMooncakeManager()
        mgr.disaggregation_mode = DisaggregationMode.PREFILL
        mgr.is_mla_backend = False
        mgr.is_hybrid_mla_backend = False
        mgr.attn_tp_size = 1
        mgr.attn_tp_rank = 0
        mgr.pp_size = 1
        mgr.pp_rank = 0
        mgr.enable_trace = False
        mgr.enable_custom_mem_pool = False
        mgr.max_transfer_batch_indices = 0
        mgr.state_strides_validated = set()
        mgr.kv_args = SimpleNamespace(
            kv_data_ptrs=[0x5000_0000, 0x6000_0000],
            kv_data_lens=[4096, 4096],
            kv_item_lens=[64, 64],
            kv_layer_ids=[],
            aux_data_ptrs=[0x7000_0000],
            aux_data_lens=[512],
            state_data_ptrs=[],
            state_data_lens=[],
            host_kv_data_ptrs=None,
            host_kv_data_lens=None,
            gpu_id=0,
            page_size=1,
            mla_compression_ratios=None,
            num_draft_entries=0,
            prefill_start_layer=0,
            prefill_end_layer=None,
        )
        mgr.engine = MagicMock()
        mgr.engine.batch_transfer_sync.return_value = 0
        mgr.engine.get_session_id.return_value = "prefill-0:15000"
        mgr.dcp_size = 1
        mgr.dcp_rank = 0
        mgr.requires_dcp_relayout = lambda *_a, **_kw: False
        attach_mooncake_transport(mgr, mgr.engine, kv=mgr.kv_args.kv_data_ptrs)
        peer = mgr._import_peer(peer_info)
        mgr._peers[peer.session_id] = peer
        return mgr, peer

    def test_destination_selects_base_ptr_and_rejects_mismatch(self):
        peer_info = _make_reg_info()
        mgr, peer = self._make_prefill_manager(peer_info)
        src_idx = np.array([2, 3], dtype=np.int32)
        dst_idx = np.array([5, 6], dtype=np.int32)

        with get_context().override_server_args(disaggregation_mode="prefill"):
            # 1. HOST transfer writes exclusively into host base pointers.
            ret = mgr.send_kvcache(
                peer,
                src_idx,
                dst_idx,
                executor=None,
                destination=KVTransferDestination.HOST,
            )
            self.assertEqual(ret, 0)
            self.assertEqual(mgr.engine.batch_transfer_sync.call_count, 1)
            _, _, dst_addrs, lengths, _ = mgr.engine.batch_transfer_sync.call_args.args
            self.assertEqual(
                dst_addrs,
                [0x8000_0000 + 5 * 64, 0x9000_0000 + 5 * 64],
            )
            self.assertEqual(lengths, [128, 128])

            # 2. DEVICE transfer writes exclusively into device base pointers.
            mgr.engine.batch_transfer_sync.reset_mock()
            ret = mgr.send_kvcache(
                peer,
                src_idx,
                dst_idx,
                executor=None,
                destination=KVTransferDestination.DEVICE,
            )
            self.assertEqual(ret, 0)
            self.assertEqual(mgr.engine.batch_transfer_sync.call_count, 1)
            _, _, dst_addrs, lengths, _ = mgr.engine.batch_transfer_sync.call_args.args
            self.assertEqual(
                dst_addrs,
                [0x1000_0000 + 5 * 64, 0x2000_0000 + 5 * 64],
            )
            self.assertEqual(lengths, [128, 128])

            # 3. Peer without host KV registration must reject HOST destination.
            dev_only_info = _make_reg_info(dst_host_kv_ptrs=[])
            mgr_dev, dev_only_peer = self._make_prefill_manager(dev_only_info)
            with self.assertRaisesRegex(ValueError, "host KV"):
                mgr_dev.send_kvcache(
                    dev_only_peer,
                    src_idx,
                    dst_idx,
                    executor=None,
                    destination=KVTransferDestination.HOST,
                )

            # 4. Peer with only host KV registration must reject DEVICE destination.
            host_only_info = _make_reg_info(dst_kv_ptrs=[])
            mgr_host, host_only_peer = self._make_prefill_manager(host_only_info)
            with self.assertRaisesRegex(ValueError, "device KV"):
                mgr_host.send_kvcache(
                    host_only_peer,
                    src_idx,
                    dst_idx,
                    executor=None,
                    destination=KVTransferDestination.DEVICE,
                )

    def _make_decode_receiver(self, *, bootstrap_infos):
        mgr = _TestMooncakeManager()
        mgr.disaggregation_mode = DisaggregationMode.DECODE
        mgr.kv_args = SimpleNamespace(
            host_kv_data_ptrs=[0x8000, 0x9000],
            host_kv_data_lens=[4096, 4096],
            host_kv_item_lens=[64, 64],
            kv_data_ptrs=[0x1000, 0x2000],
            host_state_data_ptrs=None,
            state_data_ptrs=[],
            main_kv_page_row=False,
        )
        mgr.attn_tp_size = 1
        mgr.enable_staging = False
        mgr.dcp_size = 1
        mgr.is_mla_backend = False
        mgr.is_hybrid_mla_backend = False
        mgr.enable_deferred_decode_kv_release = True
        mgr.defer_decode_allocation = False
        mgr.local_ip = "127.0.0.1"
        mgr.rank_port = 20001
        mgr._status_lock = threading.Lock()
        mgr.failure_lock = threading.Lock()
        mgr.request_status = {77: KVPoll.WaitingForInput}
        mgr.failure_records = {}
        mgr._dropped_aux_rooms = set()
        mgr.required_prefill_response_num_table = {77: len(bootstrap_infos)}
        mgr.prefill_response_tracker = {77: set()}
        mgr.addr_to_rooms_tracker = {"127.0.0.1:8998": {77}}
        mgr._deferred_abort_ack_tracker = {}
        mgr._deferred_abort_generation = 0
        mgr.build_transfer_frames = MagicMock(return_value=[b"frame"])
        mgr.update_status = lambda r, s: mgr.request_status.__setitem__(r, s)
        mgr.record_failure = lambda r, reason: mgr.failure_records.__setitem__(
            r, reason
        )
        mgr.register_deferred_abort_room = lambda r: (
            CommonKVManager.register_deferred_abort_room(mgr, r)
        )
        mgr.note_abort_ack = lambda r, rank, gen: CommonKVManager.note_abort_ack(
            mgr, r, rank, gen
        )
        mgr.on_abort_ack = lambda ack: CommonKVManager.on_abort_ack(mgr, ack)
        mgr.is_abort_release_safe = lambda r, req, required_ranks=None: (
            CommonKVManager.is_abort_release_safe(
                mgr, r, req, required_ranks=required_ranks
            )
        )
        mgr.clear_deferred_abort_state = lambda r: (
            CommonKVManager.clear_deferred_abort_state(mgr, r)
        )

        rec = _TestMooncakeReceiver()
        rec.kv_mgr = mgr
        rec.bootstrap_room = 77
        rec.bootstrap_addr = "127.0.0.1:8998"
        rec.bootstrap_infos = bootstrap_infos
        rec.prefill_info = SimpleNamespace(
            header_ver=1, transport_ver=2, attn_tp_size=1
        )
        rec.required_dst_info_num = len(bootstrap_infos)
        rec.init_time = None
        rec.conclude_state = None
        rec.abort_notified = False
        rec._abort_generation = None
        rec._owns_bootstrap_room = True
        rec._send_cancelled = False
        rec._lifecycle_lock = threading.Lock()
        rec._destination = KVTransferDestination.DEVICE
        rec._metadata_publish_attempted = False
        rec._metadata_published_peers = 0
        rec._metadata_published_ranks = None
        rec.invalidate_cached_bootstrap_infos = MagicMock()
        rec.encode_to_prefill = lambda msg: [b"abort"]
        return mgr, rec

    def test_host_abort_partial_publish_arms_and_drains_without_leak(self):
        # PP1 (prefill_rank=1) is published first, PP0 (prefill_rank=0) fails.
        peers = [
            {
                "rank_ip": "127.0.0.1",
                "rank_port": 30001,
                "is_dummy": False,
                "prefill_rank": 1,
            },
            {
                "rank_ip": "127.0.0.1",
                "rank_port": 30002,
                "is_dummy": False,
                "prefill_rank": 0,
            },
        ]
        mgr, rec = self._make_decode_receiver(bootstrap_infos=peers)
        # First peer (rank 1) succeeds, second peer (rank 0) fails -> partial publish.
        rec._send_bootstrap_message = MagicMock(side_effect=[True, False])
        sent_aborts = []

        def fake_connect(info):
            sock = SimpleNamespace(
                send_multipart=lambda frames, ip=info["rank_port"]: sent_aborts.append(
                    (ip, rec._abort_generation)
                )
            )
            return sock, threading.Lock()

        rec._connect_to_bootstrap_server = fake_connect

        rec.send_metadata(
            np.array([0, 1], dtype=np.int32),
            aux_index=0,
            destination=KVTransferDestination.HOST,
        )
        self.assertIsNone(rec.init_time)
        self.assertTrue(rec._metadata_publish_attempted)
        self.assertEqual(rec._metadata_published_peers, 1)
        self.assertEqual(rec._metadata_published_ranks, {1})

        # Calling abort() (as _abort_failed_transfer does) must arm a generation!
        rec.abort()
        self.assertIsNotNone(rec._abort_generation)
        self.assertTrue(rec.abort_notified)
        self.assertFalse(rec.is_abort_release_safe())

        # An ACK from the UNPUBLISHED peer (rank 0) must NOT release host pages
        # while the published peer (rank 1) may still be writing!
        mgr.on_abort_ack(
            AbortAck(room=77, prefill_rank=0, generation=rec._abort_generation)
        )
        self.assertFalse(rec.is_abort_release_safe())

        # Once the actually-published peer (rank 1) sends AbortAck, release is safe.
        mgr.on_abort_ack(
            AbortAck(room=77, prefill_rank=1, generation=rec._abort_generation)
        )
        self.assertTrue(rec.is_abort_release_safe())

        # Releasing after drain clears the deferred abort tracker (no leak).
        mgr.clear_deferred_abort_state(77)
        rec.clear()
        self.assertNotIn(77, mgr._deferred_abort_ack_tracker)

    def test_host_send_metadata_rebind_resets_published_ranks_and_fails_closed_without_deferred_release(
        self,
    ):
        peers = [
            {
                "rank_ip": "127.0.0.1",
                "rank_port": 30001,
                "is_dummy": False,
                "prefill_rank": 1,
            },
            {
                "rank_ip": "127.0.0.1",
                "rank_port": 30002,
                "is_dummy": False,
                "prefill_rank": 0,
            },
        ]
        mgr, rec = self._make_decode_receiver(bootstrap_infos=peers)
        rec._send_bootstrap_message = MagicMock(return_value=True)

        # Simulate _rebind() calling send_metadata twice: published set stays {0, 1}.
        rec.send_metadata(
            np.array([0, 1], dtype=np.int32),
            aux_index=0,
            destination=KVTransferDestination.HOST,
        )
        rec.send_metadata(
            np.array([0, 1], dtype=np.int32),
            aux_index=0,
            destination=KVTransferDestination.HOST,
        )
        self.assertEqual(rec._metadata_published_peers, 2)
        self.assertEqual(rec._metadata_published_ranks, {0, 1})

        # Even if deferred release were turned off, is_abort_release_safe must
        # NOT shortcut to True before the published ranks ACK.
        mgr.enable_deferred_decode_kv_release = False
        self.assertFalse(rec.is_abort_release_safe())

    def test_host_abort_before_publish_releases_immediately(self):
        peers = [{"rank_ip": "127.0.0.1", "rank_port": 30001, "is_dummy": False}]
        mgr, rec = self._make_decode_receiver(bootstrap_infos=peers)
        rec._destination = KVTransferDestination.HOST
        self.assertTrue(rec.is_abort_release_safe())

    def test_prefill_worker_rejects_host_destination_on_heterogeneous_tp_and_state(
        self,
    ):
        """Prefill worker must refuse HOST destination instead of silently
        writing host page ids into device buffers on sliced TP or state paths."""
        import queue as py_queue

        from sglang.srt.disaggregation.common.utils import TransferKVChunk
        from sglang.srt.disaggregation.mooncake.conn import TransferInfo

        # 1. Heterogeneous TP (prefill attn_tp_size=2, decode attn_tp_size=1)
        peer_info = _make_reg_info()
        mgr, peer = self._make_prefill_manager(peer_info)
        mgr.attn_tp_size = 2
        mgr.enable_staging = False
        mgr.kv_args.main_kv_page_row = False
        mgr.kv_args.state_types = []
        mgr.kv_args.aux_item_lens = [512]
        mgr.kv_shard_state_peer_only = False
        mgr.enable_deferred_decode_kv_release = False
        mgr.session_lock = threading.Lock()
        mgr.fan_in_rejections = {}
        mgr.failed_peers = set()
        mgr.failed_peer_probes = {}
        mgr._deferred_ack_targets = {}
        mgr._deferred_ack_poisoned_rooms = set()
        mgr._staging_outstanding = {}
        mgr._staging_outstanding_lock = threading.Lock()
        mgr.request_status = {99: KVPoll.WaitingForInput}
        mgr.failure_records = {}
        mgr.req_to_decode_prefix_len = {}
        mgr.check_status = lambda room: mgr.request_status[room]
        mgr._add_staging_outstanding = MagicMock()
        mgr._pop_staging_outstanding = MagicMock()
        mgr._get_dsa_cache_transfer_skip_flags = lambda _layout: (False, False)
        mgr._poison_unsettled_send = lambda room: mgr._deferred_ack_poisoned_rooms.add(
            room
        )

        def _fail_room(bootstrap_room, failure_reason="", **_kw):
            mgr.request_status[bootstrap_room] = KVPoll.Failed
            mgr.failure_records[bootstrap_room] = failure_reason

        mgr.conclude_failure = _fail_room
        mgr.validate_aux_buffers_by_count = MagicMock()
        sliced_writes = []
        mgr.send_kvcache_slice = lambda *a, **kw: sliced_writes.append(("slice", a, kw))
        mgr.send_kvcache_page_row_slice = lambda *a, **kw: sliced_writes.append(
            ("page_row_slice", a, kw)
        )
        mgr.maybe_send_extra = MagicMock()
        mgr.send_aux = MagicMock(return_value=0)
        mgr._is_aux_writer = MagicMock(return_value=False)

        req = TransferInfo(
            room=99,
            endpoint="127.0.0.1",
            dst_port=20001,
            mooncake_session_id=peer.session_id,
            dst_kv_indices=np.array([5, 6], dtype=np.int32),
            dst_aux_index=0,
            dst_state_indices=[],
            required_dst_info_num=1,
            decode_prefix_len=0,
            is_dummy=False,
            destination=KVTransferDestination.HOST,
        )
        mgr.transfer_infos = {99: {peer: req}}
        chunk = TransferKVChunk(
            room=99,
            prefill_kv_indices=np.array([2, 3], dtype=np.int32),
            index_slice=slice(0, 2),
            is_last_chunk=True,
            prefill_aux_index=None,
            state_indices=[],
        )
        q: py_queue.Queue = py_queue.Queue()
        q.put(chunk)
        q.put(None)
        with get_context().override_server_args(disaggregation_mode="prefill"):
            mgr.transfer_worker(q, executor=None, worker_index=0)

        self.assertEqual(sliced_writes, [])
        self.assertEqual(mgr.engine.batch_transfer_sync.call_count, 0)
        # Pre-RDMA config rejection must NOT poison drain ACKs (avoids HOST leak).
        self.assertNotIn(99, mgr._deferred_ack_poisoned_rooms)
        self.assertEqual(mgr.request_status[99], KVPoll.Failed)
        self.assertIn("heterogeneous TP", mgr.failure_records[99])

        # 2. Matching TP (1 == 1) but state_indices present -> must refuse state send.
        mgr2, peer2 = self._make_prefill_manager(_make_reg_info())
        mgr2.attn_tp_size = 1
        mgr2.enable_staging = False
        mgr2.kv_args.main_kv_page_row = False
        mgr2.kv_args.state_types = []
        mgr2.kv_args.aux_item_lens = [512]
        mgr2.kv_shard_state_peer_only = False
        mgr2.enable_deferred_decode_kv_release = False
        mgr2.session_lock = threading.Lock()
        mgr2.fan_in_rejections = {}
        mgr2.failed_peers = set()
        mgr2.failed_peer_probes = {}
        mgr2._deferred_ack_targets = {}
        mgr2._deferred_ack_poisoned_rooms = set()
        mgr2._staging_outstanding = {}
        mgr2._staging_outstanding_lock = threading.Lock()
        mgr2.request_status = {100: KVPoll.WaitingForInput}
        mgr2.failure_records = {}
        mgr2.req_to_decode_prefix_len = {}
        mgr2.check_status = lambda room: mgr2.request_status[room]
        mgr2._add_staging_outstanding = MagicMock()
        mgr2._pop_staging_outstanding = MagicMock()
        mgr2._get_dsa_cache_transfer_skip_flags = lambda _layout: (False, False)
        mgr2._poison_unsettled_send = lambda room: (
            mgr2._deferred_ack_poisoned_rooms.add(room)
        )

        def _fail_room2(bootstrap_room, failure_reason="", **_kw):
            mgr2.request_status[bootstrap_room] = KVPoll.Failed
            mgr2.failure_records[bootstrap_room] = failure_reason

        mgr2.conclude_failure = _fail_room2
        mgr2.validate_aux_buffers_by_count = MagicMock()
        extra_writes = []
        mgr2.maybe_send_extra = lambda *a, **kw: extra_writes.append((a, kw))
        mgr2.send_aux = MagicMock(return_value=0)
        mgr2._is_aux_writer = MagicMock(return_value=False)

        req2 = TransferInfo(
            room=100,
            endpoint="127.0.0.1",
            dst_port=20001,
            mooncake_session_id=peer2.session_id,
            dst_kv_indices=np.array([5, 6], dtype=np.int32),
            dst_aux_index=0,
            dst_state_indices=[np.array([0], dtype=np.int32)],
            required_dst_info_num=1,
            decode_prefix_len=0,
            is_dummy=False,
            destination=KVTransferDestination.HOST,
        )
        mgr2.transfer_infos = {100: {peer2: req2}}
        chunk2 = TransferKVChunk(
            room=100,
            prefill_kv_indices=np.array([2, 3], dtype=np.int32),
            index_slice=slice(0, 2),
            is_last_chunk=True,
            prefill_aux_index=None,
            state_indices=[np.array([0], dtype=np.int32)],
        )
        q2: py_queue.Queue = py_queue.Queue()
        q2.put(chunk2)
        q2.put(None)
        with get_context().override_server_args(disaggregation_mode="prefill"):
            mgr2.transfer_worker(q2, executor=None, worker_index=0)

        self.assertEqual(extra_writes, [])
        self.assertNotIn(100, mgr2._deferred_ack_poisoned_rooms)
        self.assertEqual(mgr2.request_status[100], KVPoll.Failed)
        self.assertIn("state transfers", mgr2.failure_records[100])

    def test_legacy_subclass_send_kvcache_and_version_cap_preserved(self):
        """Subclasses like AscendKVManager override send_kvcache without a
        ``destination`` parameter and only support legacy wire version {0:(0,0)}.
        Default DEVICE transfers must omit ``destination``, and disabling
        deferred release must not widen a legacy-only supported_versions table."""
        import queue as py_queue

        from sglang.srt.disaggregation.common.utils import TransferKVChunk
        from sglang.srt.disaggregation.mooncake.conn import TransferInfo

        calls = []

        class _AscendLikeManager(MooncakeKVManager):
            supported_versions = {0: (0, 0)}

            def send_kvcache(
                self,
                peer,
                prefill_kv_indices,
                dst_kv_indices,
                executor,
                dst_device_kv_indices=None,
            ):
                calls.append((peer.session_id, list(dst_kv_indices)))
                return 0

        # 1. Default DEVICE transfer via transfer_worker must not pass destination=.
        mgr, peer = self._make_prefill_manager(_make_reg_info())
        mgr.__class__ = _AscendLikeManager
        mgr.attn_tp_size = 1
        mgr.enable_staging = False
        mgr.kv_args.main_kv_page_row = False
        mgr.kv_args.state_types = []
        mgr.kv_args.aux_item_lens = [512]
        mgr.kv_shard_state_peer_only = False
        mgr.enable_deferred_decode_kv_release = False
        mgr.session_lock = threading.Lock()
        mgr.fan_in_rejections = {}
        mgr.failed_peers = set()
        mgr.failed_peer_probes = {}
        mgr._deferred_ack_targets = {}
        mgr._deferred_ack_poisoned_rooms = set()
        mgr._staging_outstanding = {}
        mgr._staging_outstanding_lock = threading.Lock()
        mgr.request_status = {101: KVPoll.WaitingForInput}
        mgr.check_status = lambda room: mgr.request_status[room]
        mgr._add_staging_outstanding = MagicMock()
        mgr._pop_staging_outstanding = MagicMock()
        mgr._get_dsa_cache_transfer_skip_flags = lambda _layout: (False, False)
        mgr._poison_unsettled_send = MagicMock()
        mgr.conclude_failure = MagicMock()
        mgr.conclude_transfer = MagicMock()
        mgr.validate_aux_buffers_by_count = MagicMock()
        mgr.send_aux = MagicMock(return_value=0)
        mgr._is_aux_writer = MagicMock(return_value=False)

        req = TransferInfo(
            room=101,
            endpoint="127.0.0.1",
            dst_port=20001,
            mooncake_session_id=peer.session_id,
            dst_kv_indices=np.array([5, 6], dtype=np.int32),
            dst_aux_index=0,
            dst_state_indices=[],
            required_dst_info_num=1,
            decode_prefix_len=0,
            is_dummy=False,
            destination=KVTransferDestination.DEVICE,
        )
        mgr.transfer_infos = {101: {peer: req}}
        chunk = TransferKVChunk(
            room=101,
            prefill_kv_indices=np.array([2, 3], dtype=np.int32),
            index_slice=slice(0, 2),
            is_last_chunk=True,
            prefill_aux_index=None,
            state_indices=[],
        )
        q: py_queue.Queue = py_queue.Queue()
        q.put(chunk)
        q.put(None)
        with get_context().override_server_args(disaggregation_mode="prefill"):
            mgr.transfer_worker(q, executor=None, worker_index=0)

        self.assertEqual(calls, [(peer.session_id, [5, 6])])
        mgr.conclude_failure.assert_not_called()

        # 2. Narrowing version cap when deferred release is disabled preserves {0:(0,0)}.
        self.assertEqual(
            MooncakeKVManager._cap_versions_without_deferred_release(
                _AscendLikeManager.supported_versions
            ),
            {0: (0, 0)},
        )
        self.assertEqual(
            MooncakeKVManager._cap_versions_without_deferred_release(
                MooncakeKVManager.supported_versions
            ),
            {0: (0, 0), 1: (1, 1)},
        )


if __name__ == "__main__":
    unittest.main()
