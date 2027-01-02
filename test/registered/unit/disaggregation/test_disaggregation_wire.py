import asyncio
import concurrent.futures
import contextlib
import ctypes
import dataclasses
import json
import os
import struct
import threading
import typing
import unittest
import weakref
from collections import defaultdict, deque
from itertools import product
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import msgspec
import numpy as np
import torch

from sglang.srt.disaggregation.base.conn import KVPoll, StateType
from sglang.srt.disaggregation.common import legacy
from sglang.srt.disaggregation.common import v1 as common_v1
from sglang.srt.disaggregation.common.conn import (
    CommonKVBootstrapServer,
    CommonKVManager,
    CommonKVReceiver,
    KVTransferError,
    PrefillServerInfo,
)
from sglang.srt.disaggregation.common.header import (
    MsgType,
    TransportId,
    WireCodec,
    has_wire_header,
)
from sglang.srt.disaggregation.common.messages import (
    AbortNotification,
    KvStatus,
    StagingReq,
    StagingRsp,
    Watermark,
    WireAuxData,
)
from sglang.srt.disaggregation.common.negotiation import LEGACY_WIRE, WireVersion
from sglang.srt.disaggregation.common.staging_buffer import (
    StagingAllocator,
)
from sglang.srt.disaggregation.common.staging_handler import (
    DecodeStagingHandler,
    PrefillStagingContext,
    PrefillStagingStrategy,
    handle_staging_req,
)
from sglang.srt.disaggregation.common.utils import (
    AuxDataCodec,
    FastQueue,
    TransferKVChunk,
    contiguous_runs,
    group_concurrent_contiguous,
)
from sglang.srt.disaggregation.decode import DecodeRequest, DecodeTransferQueue
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.mooncake import tp_up_gather
from sglang.srt.disaggregation.mooncake.buffers import BufferKeys, MooncakeBufferDesc
from sglang.srt.disaggregation.mooncake.conn import (
    FailedSessionProbe,
    MooncakeKVManager,
    MooncakeKVReceiver,
)
from sglang.srt.disaggregation.mooncake.peer_info import (
    KVArgsRegisterInfo,
    TransferInfo,
)
from sglang.srt.disaggregation.mooncake.transport import MooncakeTransport
from sglang.srt.disaggregation.mooncake.wire import legacy as mooncake_legacy
from sglang.srt.disaggregation.mooncake.wire import v1 as mooncake_v1
from sglang.srt.disaggregation.nixl import conn as nixl_conn
from sglang.srt.disaggregation.nixl.conn import NixlKVManager
from sglang.srt.disaggregation.nixl.peer_info import (
    KVArgsRegisterInfo as NixlKVArgsRegisterInfo,
)
from sglang.srt.disaggregation.nixl.peer_info import TransferInfo as NixlTransferInfo
from sglang.srt.disaggregation.nixl.wire import legacy as nixl_legacy
from sglang.srt.disaggregation.nixl.wire import v1 as nixl_v1
from sglang.srt.disaggregation.nixl.wire.v1 import (
    NixlExport,
    NixlUnifiedLayout,
    decode_export,
    encode_export,
    encode_register,
)
from sglang.srt.disaggregation.utils import (
    MetadataBuffers,
    build_transfer_entry_pairs,
    compute_mamba_state_slice_byte_blocks,
    pp_sync_polls,
    should_send_replicated_state,
)
from sglang.srt.distributed.communication_tags import P2PTag
from sglang.srt.distributed.pp_sync_window import PPSyncSendWindow
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.utils import should_use_dsa_fused_topk
from sglang.srt.managers.overlap_utils import FutureMap
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.mem_cache.deepseek_v4_compress_state import (
    request_scoped_state_transfer_indices,
)
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.qsa_kv_pool import (
    QSA_ROPE_STATE_LAYER_ID,
)
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.sampling.sampling_mask import SamplingMaskRows
from sglang.srt.speculative.eagle_disaggregation import (
    build_eagle_disagg_draft_input,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.mooncake_utils import (
    attach_mooncake_transport,
    engine_writes,
    mooncake_peer,
    peer_layout,
)
from sglang.test.mori_stub import mori_stub
from sglang.test.nixl_utils import attach_nixl_transport, nixl_peer_layout
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def _registration(
    session_id="decode", *, kv=(), aux=(), state=(), **layout_fields
) -> KVArgsRegisterInfo:
    """A decode's Mooncake registration exporting `kv`, `aux` and `state`."""
    ptrs = (list(kv), list(aux), [list(s) for s in state])
    keys = BufferKeys.for_buffers(*ptrs)
    return KVArgsRegisterInfo(
        endpoint="127.0.0.1",
        dst_port=1234,
        keys=keys,
        desc=MooncakeBufferDesc(
            session_id=session_id, bases=[ptr for _, ptr in keys.pair(*ptrs)]
        ),
        layout=peer_layout(**layout_fields),
    )


def _mooncake_peer(session_id="decode", *, kv=(), aux=(), state=(), **layout_fields):
    """The not yet layout-checked Peer prefill imports from `_registration`."""
    return mooncake_peer(
        MooncakeTransport(engine=None),
        session_id,
        kv=kv,
        aux=aux,
        state=state,
        layout=peer_layout(**layout_fields),
    )


def _empty_kv_transfer(
    room, session, *, port=1234, aux_index=5, state_indices, required=1
):
    return TransferInfo(
        room=room,
        endpoint="127.0.0.1",
        dst_port=port,
        mooncake_session_id=session,
        dst_kv_indices=np.array([], dtype=np.int32),
        dst_aux_index=aux_index,
        dst_state_indices=state_indices,
        required_dst_info_num=required,
        is_dummy=False,
    )


def _empty_final_chunk(room, *, aux_index=2, state_indices):
    return TransferKVChunk(
        room=room,
        prefill_kv_indices=np.array([], dtype=np.int32),
        index_slice=slice(0, 0),
        is_last_chunk=True,
        prefill_aux_index=aux_index,
        state_indices=state_indices,
    )


class TestRequestWindowRetention(CustomTestCase):
    """DeepSeek-V4.1 encoder replay keeps SWA in per-request window rows over a
    plain paged allocator, which keeps no window pool: the window entry's kept
    tail still comes from the pool's window."""

    def test_request_window_over_a_paged_allocator_keeps_the_window(self):
        page_size, window = 4, 8
        calls = []

        class _Rows:
            def page_indices(self, slot, start, end):
                calls.append((slot, start, end))
                return list(range(start // page_size, -(-end // page_size)))

        pool = object.__new__(DeepSeekV4TokenToKVPool)
        pool.request_window = _Rows()
        pool.sliding_window = window
        pool.page_size = page_size
        allocator = SimpleNamespace(
            storage=None,
            state=None,
            page_size=page_size,
            get_kvcache=lambda: pool,
            window_pool_names=lambda: (),
        )
        storage = StaticKVStorage(None, allocator)
        self.assertEqual(storage.retained_window_lengths(), {"swa": window})
        req = SimpleNamespace(kv=SimpleNamespace(req_pool_idx=3))
        units = storage.resume_units("swa", req, token_start=0, token_boundary=21)
        self.assertEqual(calls, [(3, 12, 21)])
        self.assertEqual(units.token_start, 12)
        self.assertEqual(units.unit_ids.tolist(), [3, 4, 5])


class TestDisaggregationWire(unittest.TestCase):
    def test_mooncake_stride_mismatch_only_fails_affected_request(self):
        for layer_ids in ([], [7]):
            for outcome in ("mismatch", "cleared", "transport_failure"):
                with self.subTest(layer_ids=layer_ids, outcome=outcome):
                    manager = object.__new__(MooncakeKVManager)
                    manager.customized_info_enabled = False
                    manager.exchange_aux_item_lens = False
                    manager.kv_args = SimpleNamespace(
                        kv_data_ptrs=[],
                        state_types=[StateType.SWA, StateType.DSA],
                        state_data_ptrs=[[0x1000], [0x3000]],
                        state_item_lens=[[32], [16]],
                        state_dim_per_tensor=[[], []],
                        state_layer_ids=[layer_ids, layer_ids],
                        aux_data_ptrs=[0x5000],
                        aux_item_lens=[8],
                    )
                    manager.is_mla_backend = True
                    manager.is_hybrid_mla_backend = False
                    manager.attn_tp_size = manager.attn_cp_size = manager.pp_size = 1
                    manager.attn_tp_rank = manager.attn_cp_rank = manager.pp_rank = 0
                    manager.enable_trace = manager.enable_staging = False
                    manager.enable_custom_mem_pool = False
                    manager.max_transfer_batch_indices = 0
                    manager.bootstrap_port = 1234
                    manager.session_lock = threading.Lock()
                    manager.failure_lock = threading.Lock()
                    manager.failed_peers = set()
                    manager.peer_failures = defaultdict(int)
                    manager.failed_peer_probes = {}
                    manager.fan_in_rejections = {}
                    manager.failure_records = {}
                    manager._staging_outstanding = defaultdict(int)
                    manager.request_status = {
                        42: KVPoll.Transferring,
                        43: KVPoll.Transferring,
                    }
                    manager.req_to_decode_prefix_len = {42: 0, 43: 0}
                    manager.transfer_infos = {}
                    peers = {}
                    queue = FastQueue()
                    for room in (42, 43):
                        req = _empty_kv_transfer(
                            room, f"decode:{room}", state_indices=[[5], [5]]
                        )
                        peers[room] = _mooncake_peer(
                            req.mooncake_session_id,
                            aux=[0x6000],
                            state=[[0x2000], [0x4000]],
                            state_item_lens=[
                                [
                                    64
                                    if room == 42 and outcome != "transport_failure"
                                    else 32
                                ],
                                [16],
                            ],
                            state_dim_per_tensor=[[], []],
                            state_layer_ids=[layer_ids, layer_ids],
                        )
                        manager.transfer_infos[room] = {peers[room]: req}
                        queue.put(_empty_final_chunk(room, state_indices=[[2], [2]]))
                    queue.put(None)

                    def send_status(endpoint, parts, **kwargs):
                        if outcome == "cleared" and parts[0] == b"42":
                            manager.request_status.pop(42)

                    manager._send_multipart_locked = Mock(side_effect=send_status)
                    writes = Mock(
                        side_effect=lambda session, blocks: (
                            -1
                            if session == "decode:42" and outcome == "transport_failure"
                            else 0
                        )
                    )
                    attach_mooncake_transport(
                        manager,
                        engine_writes(writes),
                        aux=[0x5000],
                        state=[[0x1000], [0x3000]],
                        sessions=(),
                    )
                    manager._peers = {peer.session_id: peer for peer in peers.values()}
                    with (
                        get_context().override_server_args(enable_unified_memory=False),
                        patch.object(
                            envs.SGLANG_MOONCAKE_SEND_AUX_TCP, "get", return_value=False
                        ),
                    ):
                        manager.transfer_worker(queue, executor=None)

                    self.assertEqual(
                        manager.request_status.get(42),
                        None if outcome == "cleared" else KVPoll.Failed,
                    )
                    self.assertEqual(manager.request_status[43], KVPoll.Success)
                    expected_reason = (
                        "Failed to send state components of 42 to 127.0.0.1:1234"
                        if outcome == "transport_failure"
                        else f"{StateType.SWA} item length mismatch for "
                        + (
                            "paired entries src[0]=32 dst[0]=64"
                            if layer_ids
                            else "positional entry 0: prefill=32 decode=64"
                        )
                    )
                    self.assertEqual(manager.failure_records[42], expected_reason)
                    self.assertEqual(
                        [
                            c.args[1]
                            for c in manager._send_multipart_locked.call_args_list
                        ],
                        [[b"42", b"0", b"0"], [b"43", b"4", b"0"]],
                    )
                    good_writes = [
                        call("decode:43", [(0x1040, 0x20A0, 32)]),
                        call("decode:43", [(0x3020, 0x4050, 16)]),
                        call("decode:43", [(0x5010, 0x6028, 8)]),
                    ]
                    expected_writes = (
                        [
                            call("decode:42", [(0x1040, 0x20A0, 32)]),
                            call("decode:42", [(0x3020, 0x4050, 16)]),
                        ]
                        if outcome == "transport_failure"
                        else []
                    ) + good_writes
                    self.assertEqual(writes.call_args_list, expected_writes)
                    self.assertEqual(
                        manager.failed_peers,
                        {peers[42]} if outcome == "transport_failure" else set(),
                    )
                    self.assertEqual(
                        dict(manager.peer_failures),
                        {peers[42]: 1} if outcome == "transport_failure" else {},
                    )
                    self.assertFalse(manager._staging_outstanding)
                    self.assertFalse(manager.transfer_infos)
                    self.assertFalse(manager.req_to_decode_prefix_len)

    def test_mooncake_short_decode_item_lens_is_a_verdict_not_an_index_error(self):
        """A decode publishing fewer item lengths than entries used to raise
        IndexError out of the stride check and take the transfer thread down;
        it must come back as a rejection reason on both pairing paths."""
        for layer_ids in ([], [3, 4]):
            with self.subTest(layer_ids=layer_ids):
                manager = object.__new__(MooncakeKVManager)
                manager.is_mla_backend = True
                manager.is_hybrid_mla_backend = False
                manager.pp_size = 1
                manager.kv_args = SimpleNamespace(
                    mla_compression_ratios=None, prefill_start_layer=0
                )
                reason = manager._state_stride_mismatch(
                    num_src_entries=2,
                    num_dst_entries=2,
                    item_lens=[32, 32],
                    dst_item_lens=[32],
                    state_type=StateType.SWA,
                    src_layer_ids=layer_ids,
                    dst_layer_ids=layer_ids,
                )
                self.assertIsNotNone(reason)
                self.assertIn("item lengths", reason)

    def test_mooncake_validates_peer_state_layout_at_registration(self):
        """The verdict is reachable at registration, not just at transfer time."""
        for layer_ids in ([], [7]):
            for dst_item_len in (32, 64):
                with self.subTest(layer_ids=layer_ids, dst_item_len=dst_item_len):
                    manager = object.__new__(MooncakeKVManager)
                    manager.kv_args = SimpleNamespace(
                        state_types=[StateType.SWA, StateType.MAMBA],
                        state_data_ptrs=[[0x1000], [0x3000]],
                        state_item_lens=[[32], [16]],
                        state_layer_ids=[layer_ids, layer_ids],
                    )
                    manager.is_mla_backend = True
                    manager.is_hybrid_mla_backend = False
                    manager.pp_size = 1
                    peer = _mooncake_peer(
                        state=[[0x2000], [0x4000]],
                        # Mamba disagrees too, but ships on its own path.
                        state_item_lens=[[dst_item_len], [999]],
                        state_layer_ids=[layer_ids, layer_ids],
                    )
                    with get_context().override_server_args(
                        enable_unified_memory=False
                    ):
                        fully_checked, reason = manager._validate_peer_state_layout(
                            peer
                        )
                    if dst_item_len == 32:
                        self.assertTrue(fully_checked)
                        self.assertIsNone(reason)
                    else:
                        self.assertFalse(fully_checked)
                        self.assertEqual(
                            reason,
                            f"{StateType.SWA} item length mismatch for "
                            + (
                                "paired entries src[0]=32 dst[0]=64"
                                if layer_ids
                                else "positional entry 0: prefill=32 decode=64"
                            ),
                        )

    def test_mooncake_registration_replaces_the_previous_layout_verdict(self):
        """Re-registering replaces the Peer with a freshly checked one."""
        manager = object.__new__(MooncakeKVManager)
        manager.kv_args = SimpleNamespace(
            state_types=[StateType.SWA],
            state_data_ptrs=[[0x1000]],
            state_item_lens=[[32]],
            state_layer_ids=[[]],
            aux_data_ptrs=[],
            kv_item_lens=[],
        )
        manager.is_mla_backend = True
        manager.is_hybrid_mla_backend = False
        manager.pp_size = 1
        manager.dcp_size, manager.dcp_rank = 1, 0
        # A previous registration of this decode, blacklisted by the transport.
        previous = _mooncake_peer(state=[[0x2000]])
        manager.session_lock = threading.Lock()
        manager.failed_peers = {previous}
        manager.peer_failures = defaultdict(int, {previous: 2})
        manager.failed_peer_probes = {
            previous: FailedSessionProbe(
                last_requested=0.0, next_probe_at=0.0, interval=300.0
            )
        }
        manager.fan_in_rejections = {previous: "fan-in mismatch"}
        manager.transport = MooncakeTransport(engine=Mock())
        manager._peers = {"decode": previous}
        manager._peer_sessions = {}

        def register(dst_item_len):
            registration = _registration(
                state=[[0x2000]],
                state_item_lens=[[dst_item_len]],
                state_layer_ids=[[]],
            )
            with get_context().override_server_args(enable_unified_memory=False):
                manager._on_register(registration)
            peer = manager._peers[registration.session_id]
            self.assertIs(peer.layout, registration.layout)
            return peer

        good = register(32)
        self.assertTrue(good.state_strides_validated)
        self.assertIsNone(good.layout_rejection)
        # Rooms still bound to the previous registration keep failing fast:
        # registering again stops only its probe.
        self.assertEqual(manager.failed_peers, {previous})
        self.assertEqual(manager.fan_in_rejections, {previous: "fan-in mismatch"})
        self.assertFalse(manager.failed_peer_probes)

        bad = register(64)
        self.assertIn("item length mismatch", bad.layout_rejection)
        # The new Peer does not inherit the previous one's stride clearance.
        self.assertFalse(bad.state_strides_validated)

    def _validate_dflash_layout(self, manager, peer):
        with get_context().override_server_args(
            enable_unified_memory=False,
            speculative_algorithm="DFLASH",
        ):
            return manager._validate_peer_state_layout(peer)

    def test_mooncake_dflash_tp_mismatch_allows_dcp_collapsed_mla_draft(self):
        for collapsed in (False, True):
            with self.subTest(collapsed=collapsed):
                manager = object.__new__(MooncakeKVManager)
                manager.kv_args = SimpleNamespace(
                    state_types=[],
                    num_draft_entries=0,
                    kv_layer_ids=[],
                    kv_item_lens=[],
                )
                manager.is_mla_backend = True
                manager.is_hybrid_mla_backend = False
                manager.pp_size = 1
                manager.state_tp_size = 2
                manager.attn_tp_size = 1
                peer = _mooncake_peer(
                    attn_tp_size=8,
                    draft_rows_dcp_collapsed=collapsed,
                    kv_layer_ids=[],
                    kv_item_lens=[],
                    dcp_size=1,
                )
                fully_checked, reason = self._validate_dflash_layout(manager, peer)
                if collapsed:
                    self.assertTrue(fully_checked)
                    self.assertIsNone(reason)
                else:
                    self.assertFalse(fully_checked)
                    self.assertIn("same physical TP size", reason)

    def test_mooncake_dflash_tp_mismatch_allows_a_draft_kv_ring(self):
        manager = object.__new__(MooncakeKVManager)
        manager.kv_args = SimpleNamespace(
            state_types=[StateType.DRAFT_RING, StateType.REQUEST_ROW],
            state_data_ptrs=[[1000], [1100]],
            state_item_lens=[[576], [4]],
            state_layer_ids=[[], []],
            num_draft_entries=0,
            kv_layer_ids=[],
            kv_item_lens=[],
            draft_kv_ring_paged=False,
        )
        manager.is_mla_backend = True
        manager.is_hybrid_mla_backend = False
        manager.pp_size = 1
        manager.state_tp_size = 2
        manager.attn_tp_size = 1
        peer = _mooncake_peer(
            state=[[2000], [3000]],
            attn_tp_size=8,
            draft_rows_dcp_collapsed=False,
            kv_layer_ids=[],
            kv_item_lens=[],
            state_item_lens=[[576], [4]],
            state_layer_ids=[[], []],
            dcp_size=1,
        )
        fully_checked, reason = self._validate_dflash_layout(manager, peer)
        self.assertTrue(fully_checked)
        self.assertIsNone(reason)

    def test_mooncake_draft_ring_peer_layout(self):
        # A full replica can cross TP sizes without a gather. A shard still
        # needs a matching rank or the TP-up gather.
        for paged, dst_tp, ring_heads, dst_items, gathers, whole, reason in (
            (True, 1, 1, [256, 256], False, True, None),
            (True, 4, 1, [256, 256], False, True, None),
            (True, 4, 1, [128, 128], False, True, "same attention TP size"),
            (True, 1, 1, [256], False, True, "same attention TP size"),
            (True, 2, 1, [256, 256], True, False, None),
            (True, 1, 1, [256, 256], True, False, "same attention TP size"),
            (True, 4, 1, [256, 256], True, False, None),
            (True, 4, 1, [512, 512], True, False, "do not split"),
            (True, 4, 0, [256, 256], True, False, "does not publish"),
            # Without the GPU gather (no CUDA, PP, CP-TP group sharing).
            (True, 4, 1, [256, 256], False, False, "same attention TP size"),
            # The gather needs paired entries of one width.
            (True, 4, 1, [128, 256], True, False, "same attention TP size"),
            (True, 4, 1, [128], True, False, "same attention TP size"),
            # An unpaged ring holds replicated rows; it is never head-sliced.
            (False, 4, 0, [256, 256], True, False, None),
        ):
            with self.subTest(
                paged=paged,
                dst_tp=dst_tp,
                dst_items=dst_items,
                gathers=gathers,
                whole=whole,
            ):
                manager = object.__new__(MooncakeKVManager)
                manager.kv_args = SimpleNamespace(
                    state_types=[StateType.DRAFT_RING, StateType.REQUEST_ROW],
                    state_data_ptrs=[[1000, 1100], [1200]],
                    state_item_lens=[[256, 256], [4]],
                    state_layer_ids=[[], []],
                    num_draft_entries=0,
                    kv_layer_ids=[],
                    kv_item_lens=[],
                    draft_kv_ring_paged=paged,
                    draft_kv_ring_head_num=ring_heads,
                    draft_kv_ring_whole_heads=whole,
                )
                manager.is_mla_backend = False
                manager.is_hybrid_mla_backend = False
                manager.pp_size = 1
                manager._gathers_tp_up_state = gathers
                manager.state_tp_size = 2
                manager.attn_tp_size = 2
                manager.attn_tp_rank = 0
                manager.attn_cp_size = 1
                manager.attn_cp_rank = 0
                peer = _mooncake_peer(
                    state=[[2000, 2100][: len(dst_items)], [3000]],
                    attn_tp_size=dst_tp,
                    draft_rows_dcp_collapsed=False,
                    kv_layer_ids=[],
                    kv_item_lens=[],
                    state_item_lens=[dst_items, [4]],
                    state_layer_ids=[[], []],
                    dcp_size=1,
                )
                fully_checked, got = self._validate_dflash_layout(manager, peer)
                if reason is not None:
                    self.assertFalse(fully_checked)
                    self.assertIn(reason, got)
                else:
                    self.assertTrue(fully_checked)
                    self.assertIsNone(got)

    def _publish_decode_registration(self, manager, dst_lens, layer_ids, dst_tp):
        manager.dcp_size, manager.dcp_rank = 1, 0
        manager.session_lock = threading.Lock()
        manager.failed_peers = set()
        manager.peer_failures = defaultdict(int)
        manager.failed_peer_probes = {}
        manager.fan_in_rejections = {}
        manager.transport = MooncakeTransport(engine=Mock())
        manager._peers = {}
        manager._peer_sessions = {}
        registration = _registration(
            kv=[0x2000 + i for i in range(len(dst_lens))],
            kv_item_lens=dst_lens,
            kv_layer_ids=layer_ids,
            attn_tp_size=dst_tp,
        )
        with get_context().override_server_args(enable_unified_memory=False):
            manager._on_register(registration)
        return manager._peers[registration.session_id].layout_rejection

    def test_mooncake_rejects_a_decode_kv_page_stride_at_registration(self):
        """A decode KV pool with another page stride is rejected at registration.

        The sender writes decode pages at ``page * prefill_item_len``, so a
        different layout (e.g. DSA FP8 KV: 656 B/token with flashmla_*, 576 with
        trtllm) silently corrupts the decode KV. A PP stage judges only its layers.
        """
        flashmla, trtllm = 656 * 64, 576 * 64
        cases = [
            # (prefill lens, start layer, decode lens, mla, prefill/decode TP,
            #  KV layer ids, rejected)
            ([flashmla] * 4, 0, [trtllm] * 4, True, (1, 1), [], True),
            ([trtllm] * 2, 2, [flashmla] * 2 + [trtllm] * 2, True, (1, 1), [], False),
            ([trtllm] * 2, 2, [trtllm] * 2 + [flashmla] * 2, True, (1, 1), [], True),
            # TP-sliced MHA reslices heads, so its item length differs by design.
            # Pools that publish KV layer ids (K then V) would otherwise be
            # compared entry by entry, so only the TP guard keeps this peer.
            ([4096] * 4, 0, [2048] * 4, False, (2, 4), [0, 1, 0, 1], False),
        ]
        for src_lens, start, dst_lens, mla, tp, layer_ids, rejected in cases:
            src_tp, dst_tp = tp
            with self.subTest(src_lens=src_lens, start=start, dst_lens=dst_lens):
                manager = object.__new__(MooncakeKVManager)
                manager.kv_args = SimpleNamespace(
                    kv_data_ptrs=[0x1000 + i for i in range(len(src_lens))],
                    kv_item_lens=src_lens,
                    kv_layer_ids=layer_ids,
                    page_size=64,
                    num_draft_entries=0,
                    prefill_start_layer=start,
                    state_types=[],
                    aux_data_ptrs=[],
                )
                manager.is_mla_backend = mla
                manager.is_hybrid_mla_backend = False
                manager.attn_tp_size = src_tp
                manager.pp_size = 2 if start else 1
                mismatch = self._publish_decode_registration(
                    manager, dst_lens, layer_ids, dst_tp
                )
                if not rejected:
                    self.assertIsNone(mismatch)
                    continue
                self.assertIn("PD KV layout mismatch", mismatch)
                self.assertIn(f"prefill={src_lens[0]} decode={dst_lens[-1]}", mismatch)
                self.assertEqual(manager._peers["decode"].layout_rejection, mismatch)

    def test_mooncake_rejects_a_plain_mha_kv_page_stride_at_registration(self):
        """A plain MHA pool (no KV layer ids) at the same attn TP is checked too.

        Its entries are K for every layer then V for every layer, paired as
        ``_send_kvcache_generic`` pairs them, so a PP stage judges only its own
        layers and K and V are compared separately. TP-sliced MHA is not checked.
        """
        k_lens, v_lens = [4096] * 4, [2048] * 4
        cases = [
            # (prefill lens, start layer, decode lens, prefill/decode TP, rejected)
            # FP8 prefill (--kv-cache-dtype fp8_e4m3), BF16 decode, both TP1.
            ([4096] * 4, 0, [8192] * 4, (1, 1), "prefill=4096 decode=8192"),
            ([4096] * 4, 0, [4096] * 4, (1, 1), None),
            # The second of two prefill PP stages against a PP1 decode.
            (k_lens[2:] + v_lens[2:], 2, k_lens + v_lens, (1, 1), None),
            (
                k_lens[2:] + v_lens[2:],
                2,
                k_lens + v_lens[:2] + [1024] * 2,
                (1, 1),
                "prefill=2048 decode=1024",
            ),
            # The first stage does not judge the other stage's layers.
            (
                k_lens[:2] + v_lens[:2],
                0,
                k_lens + v_lens[:2] + [1024] * 2,
                (1, 1),
                None,
            ),
            # TP-sliced MHA reslices heads, so its item length differs by design.
            ([4096] * 4, 0, [2048] * 4, (2, 4), None),
        ]
        for src_lens, start, dst_lens, (src_tp, dst_tp), rejected in cases:
            with self.subTest(src_lens=src_lens, start=start, dst_lens=dst_lens):
                manager = object.__new__(MooncakeKVManager)
                manager.kv_args = SimpleNamespace(
                    kv_data_ptrs=[0x1000 + i for i in range(len(src_lens))],
                    kv_item_lens=src_lens,
                    kv_layer_ids=[],
                    page_size=64,
                    num_draft_entries=0,
                    prefill_start_layer=start,
                    hidden_kv_layers=len(k_lens),
                    hidden_full_kv_layers=None,
                    hidden_swa_kv_layers=None,
                    state_types=[],
                    aux_data_ptrs=[],
                )
                manager.is_mla_backend = False
                manager.is_hybrid_mla_backend = False
                manager.attn_tp_size = src_tp
                manager.pp_size = 2 if len(src_lens) != len(dst_lens) else 1
                mismatch = self._publish_decode_registration(
                    manager, dst_lens, [], dst_tp
                )
                if rejected is None:
                    self.assertIsNone(mismatch)
                    continue
                self.assertIn("PD KV layout mismatch", mismatch)
                self.assertIn(rejected, mismatch)
                self.assertEqual(manager._peers["decode"].layout_rejection, mismatch)

    def test_mooncake_unpublished_state_metadata_keeps_the_transfer_check(self):
        """An unpublished component cannot be judged; keep the transfer check."""
        manager = object.__new__(MooncakeKVManager)
        manager.kv_args = SimpleNamespace(
            state_types=[StateType.SWA],
            state_data_ptrs=[[0x1000]],
            state_item_lens=[[32]],
            state_layer_ids=[[]],
        )
        manager.is_mla_backend = True
        manager.is_hybrid_mla_backend = False
        manager.pp_size = 1
        peer = _mooncake_peer(
            state=[[0x2000]],
            state_item_lens=[],
            state_layer_ids=[[]],
        )
        with get_context().override_server_args(enable_unified_memory=False):
            fully_checked, reason = manager._validate_peer_state_layout(peer)
        self.assertFalse(fully_checked)
        self.assertIsNone(reason)

    def test_mooncake_layout_rejected_session_fails_requests_without_writing(self):
        """A rejected peer fails every request and stays off the probe-clearable
        transport blacklist."""
        manager = object.__new__(MooncakeKVManager)
        manager.kv_args = SimpleNamespace(kv_data_ptrs=[], state_types=[StateType.SWA])
        manager.is_mla_backend = True
        manager.is_hybrid_mla_backend = False
        manager.attn_tp_size = manager.attn_cp_size = manager.pp_size = 1
        manager.attn_tp_rank = manager.attn_cp_rank = manager.pp_rank = 0
        manager.enable_custom_mem_pool = False
        manager.max_transfer_batch_indices = 0
        manager.enable_trace = manager.enable_staging = False
        manager.bootstrap_port = 1234
        manager.session_lock = threading.Lock()
        manager.failure_lock = threading.Lock()
        manager.failed_peers = set()
        manager.peer_failures = defaultdict(int)
        manager.failed_peer_probes = {}
        manager.fan_in_rejections = {}
        manager.failure_records = {}
        manager._staging_outstanding = defaultdict(int)
        manager.request_status = {42: KVPoll.Transferring}
        manager.req_to_decode_prefix_len = {42: 0}
        reason = f"{StateType.SWA} item length mismatch for positional entry 0"
        peer = msgspec.structs.replace(
            _mooncake_peer("decode:42"), layout_rejection=reason
        )
        manager._peers = {"decode:42": peer}
        req = _empty_kv_transfer(42, "decode:42", state_indices=[[5]])
        manager.transfer_infos = {42: {peer: req}}
        manager._send_multipart_locked = Mock()
        manager._transfer_copies = Mock(return_value=0)
        queue = FastQueue()
        queue.put(_empty_final_chunk(42, state_indices=[[2]]))
        queue.put(None)
        manager.transfer_worker(queue, executor=None)

        self.assertEqual(manager.request_status[42], KVPoll.Failed)
        self.assertEqual(manager.failure_records[42], reason)
        manager._transfer_copies.assert_not_called()
        # Not a transport fault, so the probe loop must not clear it.
        self.assertFalse(manager.failed_peers)
        self.assertFalse(manager.peer_failures)
        self.assertEqual(peer.layout_rejection, reason)

    def test_aux_buffer_validation_allows_decode_only_speculation(self):
        config = get_context().override_server_args(
            disaggregation_enable_kv_checksum=False
        )
        config.install()
        self.addCleanup(config.restore)
        with envs.SGLANG_DISAGG_CUSTOMIZED_INFO_MAX_BYTES.override(4096):
            prefill = MetadataBuffers(1, 16, torch.float32, 0)
            decode = MetadataBuffers(1, 128, torch.float16, 0)
        src_ptrs, _, src_lens = prefill.get_buf_infos()
        dst_ptrs, _, dst_lens = decode.get_buf_infos()
        manager = object.__new__(CommonKVManager)
        manager.customized_info_enabled = True
        manager.exchange_aux_item_lens = True
        manager.kv_args = SimpleNamespace(
            aux_data_ptrs=src_ptrs, aux_item_lens=src_lens
        )
        self.assertNotEqual(src_lens, dst_lens)
        manager.validate_aux_buffers(dst_ptrs, dst_lens)
        for local_lens, peer_ptrs, peer_lens in (
            (dst_lens, src_ptrs, src_lens),
            (src_lens, dst_ptrs, dst_lens[:4] + [128] + dst_lens[5:]),
            (src_lens, dst_ptrs, dst_lens[:6] + [2048] + dst_lens[7:]),
            (src_lens, dst_ptrs, dst_lens[:6] + [8192] + dst_lens[7:]),
            (src_lens, dst_ptrs, dst_lens[:7] + [32] + dst_lens[8:]),
            (src_lens, dst_ptrs[:-1], dst_lens[:-1]),
            (src_lens, dst_ptrs, dst_lens[:-1]),
            (src_lens, dst_ptrs, []),
            (src_lens[:-1], dst_ptrs, dst_lens),
            (src_lens, dst_ptrs, None),
        ):
            with self.subTest(local_lens=local_lens, peer_lens=peer_lens):
                manager.kv_args.aux_item_lens = local_lens
                with self.assertRaisesRegex(
                    ValueError, "metadata buffer layout mismatch"
                ):
                    manager.validate_aux_buffers(peer_ptrs, peer_lens)

    def test_aux_buffer_validation_preserves_optional_checksum_and_legacy_peers(self):
        for prefill_enabled, decode_enabled in (
            (False, False),
            (True, True),
            (False, True),
            (True, False),
        ):
            for prefill_checksum in (False, True):
                with (
                    self.subTest(
                        prefill=prefill_enabled,
                        decode=decode_enabled,
                        prefill_checksum=prefill_checksum,
                    ),
                    get_context().override_server_args(
                        disaggregation_enable_kv_checksum=prefill_checksum
                    ),
                ):
                    layouts = []
                    for enabled, checksum in (
                        (prefill_enabled, prefill_checksum),
                        (decode_enabled, not prefill_checksum),
                    ):
                        with envs.SGLANG_DISAGG_CUSTOMIZED_INFO_MAX_BYTES.override(
                            4096 if enabled else 0
                        ):
                            layouts.append(
                                MetadataBuffers(
                                    1,
                                    16,
                                    torch.float32,
                                    0,
                                    kv_checksum_enabled=checksum,
                                ).get_buf_infos()
                            )
                    (src_ptrs, _, src_lens), (dst_ptrs, _, dst_lens) = layouts
                    manager = object.__new__(CommonKVManager)
                    manager.customized_info_enabled = prefill_enabled
                    manager.exchange_aux_item_lens = prefill_enabled
                    manager.kv_args = SimpleNamespace(
                        aux_data_ptrs=src_ptrs, aux_item_lens=src_lens
                    )
                    peer_lens = dst_lens if decode_enabled else None
                    if prefill_enabled == decode_enabled:
                        manager.validate_aux_buffers(dst_ptrs, peer_lens)
                    else:
                        with self.assertRaisesRegex(
                            ValueError, "metadata buffer layout mismatch"
                        ):
                            manager.validate_aux_buffers(dst_ptrs, peer_lens)

    def test_aux_buffer_validation_checks_top_logprobs_width(self):
        default = MetadataBuffers.DEFAULT_TOP_LOGPROBS_NUM
        with (
            get_context().override_server_args(disaggregation_enable_kv_checksum=False),
            envs.SGLANG_DISAGG_CUSTOMIZED_INFO_MAX_BYTES.override(0),
        ):
            for prefill_width, decode_width, accepted in (
                (default, default, True),
                (default, 2 * default, False),
                (2 * default, 2 * default, True),
                (2 * default, default, False),
                (4 * default, 2 * default, False),
            ):
                with self.subTest(prefill=prefill_width, decode=decode_width):
                    src_ptrs, _, src_lens = MetadataBuffers(
                        1, 16, torch.float32, 0, prefill_width
                    ).get_buf_infos()
                    dst_ptrs, _, dst_lens = MetadataBuffers(
                        1, 16, torch.float32, 0, decode_width
                    ).get_buf_infos()
                    manager = object.__new__(CommonKVManager)
                    manager.customized_info_enabled = False
                    manager.exchange_aux_item_lens = prefill_width != default
                    manager.kv_args = SimpleNamespace(
                        aux_data_ptrs=src_ptrs, aux_item_lens=src_lens
                    )
                    peer_lens = dst_lens if decode_width != default else None
                    if accepted:
                        manager.validate_aux_buffers(dst_ptrs, peer_lens)
                    else:
                        with self.assertRaisesRegex(
                            ValueError, "metadata buffer layout mismatch"
                        ):
                            manager.validate_aux_buffers(dst_ptrs, peer_lens)

    def test_decode_refuses_incompatible_prefill_aux_layout_at_init(self):
        with patch.object(CommonKVBootstrapServer, "run"):
            server = CommonKVBootstrapServer("127.0.0.1", 0)

        def route_put(aux_item_lens, *, tp_rank, backend="mooncake"):
            payload = {
                "attn_tp_size": 2,
                "attn_tp_rank": tp_rank,
                "attn_cp_size": 1,
                "attn_cp_rank": 0,
                "attn_dp_size": 1,
                "attn_dp_rank": 0,
                "pp_size": 1,
                "pp_rank": 0,
                "system_dp_size": 1,
                "system_dp_rank": 0,
                "rank_ip": "127.0.0.1",
                "rank_port": 1000 + tp_rank,
                "page_size": 4,
                "kv_cache_dtype": "bfloat16",
                "transfer_backend": backend,
                "header_vers": [0],
                "transport_vers": [[0, 0]],
            }
            if aux_item_lens is not None:
                payload["aux_item_lens"] = aux_item_lens

            async def _json():
                return payload

            return asyncio.run(server._handle_route_put(SimpleNamespace(json=_json)))

        prefill_lens = [8, 64, 128, 64]
        self.assertEqual(route_put(prefill_lens, tp_rank=0).status, 200)
        self.assertEqual(route_put([8, 64], tp_rank=1).status, 400)
        self.assertEqual(route_put(prefill_lens, tp_rank=1, backend="nixl").status, 400)
        self.assertEqual(route_put(prefill_lens, tp_rank=1).status, 200)
        resp = asyncio.run(
            server._handle_route_get(
                SimpleNamespace(
                    query={
                        "prefill_dp_rank": "-1",
                        "prefill_cp_rank": "-1",
                        "target_tp_rank": "-1",
                        "target_pp_rank": "-1",
                    }
                )
            )
        )
        self.assertEqual(resp.status, 200)
        info = json.loads(resp.text)
        self.assertEqual(info["aux_item_lens"], prefill_lens)
        self.assertEqual(info["transfer_backend"], "mooncake")
        self.assertEqual(info["header_vers"], [0])
        self.assertEqual(info["transport_vers"], [[0, 0]])

        reg_mgr = _construct_common_kv_manager(
            self,
            mode=DisaggregationMode.PREFILL,
            aux_item_lens=[8, 64, 128, 64, 64],
        )
        for exchange, checksum, expected_aux in (
            (False, False, [8, 64, 128, 64, 64]),
            (True, False, [8, 64, 128, 64, 64]),
            (True, True, [8, 64, 128, 64]),
        ):
            reg_mgr.exchange_aux_item_lens = exchange
            with (
                get_context().override_server_args(
                    disaggregation_enable_kv_checksum=checksum
                ),
                patch(
                    "sglang.srt.disaggregation.common.conn.requests.put",
                    return_value=SimpleNamespace(status_code=200, headers={}),
                ) as put_mock,
            ):
                reg_mgr.register_to_bootstrap()
            sent = put_mock.call_args.kwargs["json"]
            self.assertEqual(sent["aux_item_lens"], expected_aux)

        def init_receiver(
            *,
            prefill_aux,
            decode_aux,
            decode_exchange=True,
            decode_checksum=False,
        ):
            mgr = _construct_common_kv_manager(
                self,
                aux_item_lens=decode_aux,
                exchange_aux_item_lens=decode_exchange,
            )
            mgr.prefill_info_table = {
                "prefill:8998": PrefillServerInfo(
                    attn_tp_size=1,
                    attn_cp_size=1,
                    dp_size=1,
                    pp_size=1,
                    page_size=4,
                    kv_cache_dtype="bfloat16",
                    follow_bootstrap_room=True,
                    aux_item_lens=prefill_aux,
                    target_tp_rank=0,
                    target_tp_ranks=[0],
                    target_cp_ranks=[0],
                    target_pp_ranks=[0],
                    required_dst_info_num=1,
                    required_prefill_response_num=1,
                )
            }
            receiver = CommonKVReceiver(mgr, "prefill:8998", 11)
            with (
                get_context().override_server_args(
                    disaggregation_enable_kv_checksum=decode_checksum,
                    disaggregation_decode_allocation_policy="early",
                ),
                patch.object(receiver, "_setup_bootstrap_infos") as setup,
            ):
                receiver.init(0)
            return receiver, mgr, setup

        hidden_states = MetadataBuffers.hidden_states_buffer_index(False, False)
        for name, kwargs, accepted in (
            (
                "prefill sends no aux_item_lens",
                {"prefill_aux": None, "decode_aux": [8, 64, 128, 64]},
                False,
            ),
            (
                "decode with a longer row",
                {"prefill_aux": [8, 64, 128, 64], "decode_aux": [8, 64, 256, 64]},
                False,
            ),
            (
                "decode with a longer hidden-states row",
                {
                    "prefill_aux": [64] * hidden_states + [64, 64],
                    "decode_aux": [64] * hidden_states + [128, 64],
                },
                True,
            ),
            (
                "prefill extra buffer hidden by decode checksum",
                {
                    "prefill_aux": [8, 64, 128, 64, 64],
                    "decode_aux": [8, 64, 128, 64, 64],
                    "decode_checksum": True,
                },
                False,
            ),
            (
                "decode checksum buffer is not compared",
                {
                    "prefill_aux": [8, 64, 128, 64],
                    "decode_aux": [8, 64, 128, 64, 64],
                    "decode_checksum": True,
                },
                True,
            ),
            (
                "decode-only DSA row precedes the room marker at default settings",
                {
                    "prefill_aux": [64] * hidden_states + [64, 64],
                    "decode_aux": [64] * hidden_states + [64, 128, 64],
                    "decode_exchange": False,
                },
                False,
            ),
            (
                "legacy prefill omits sizes at default settings",
                {
                    "prefill_aux": None,
                    "decode_aux": [8, 64, 128, 64],
                    "decode_exchange": False,
                },
                True,
            ),
        ):
            with self.subTest(name=name):
                receiver, mgr, setup = init_receiver(**kwargs)
                if accepted:
                    self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)
                    setup.assert_called_once()
                else:
                    self.assertEqual(receiver.poll(), KVPoll.Failed)
                    self.assertIn("layout mismatch", mgr.failure_records[11])
                    setup.assert_not_called()

    def test_sampling_mask_alone_requires_matching_aux_rows(self):
        with (
            get_context().override_server_args() as server_args,
            get_context().parallel.override(
                attn_tp_rank=0,
                attn_cp_rank=0,
                attn_dcp_rank=0,
                attn_dp_rank=0,
                pp_rank=0,
            ),
            envs.SGLANG_DISAGG_CUSTOMIZED_INFO_MAX_BYTES.override(0),
            envs.SGLANG_ENABLE_DISAGG_SAMPLING_MASK.override(True),
            patch(
                "sglang.srt.disaggregation.common.conn.get_zmq_socket_on_host",
                return_value=(0, None),
            ),
        ):
            prefill = MetadataBuffers(1, 16, torch.float32, max_sampling_mask_tokens=32)
            decode = MetadataBuffers(1, 16, torch.float32, max_sampling_mask_tokens=64)
            src_ptrs, _, src_lens = prefill.get_buf_infos()
            dst_ptrs, _, dst_lens = decode.get_buf_infos()
            args = SimpleNamespace(
                aux_data_ptrs=src_ptrs,
                aux_item_lens=src_lens,
                kv_cache_dtype_str="auto",
                kv_layout=None,
                kv_item_lens=[],
                state_item_lens=[],
                system_dp_rank=0,
                pp_rank=0,
            )
            manager = CommonKVManager(args, DisaggregationMode.DECODE, server_args)
            self.addCleanup(manager._zmq_ctx.term)
            self.assertTrue(manager.exchange_aux_item_lens)
            manager.validate_aux_buffers(src_ptrs, src_lens)
            with self.assertRaisesRegex(ValueError, "metadata buffer layout mismatch"):
                manager.validate_aux_buffers(dst_ptrs, dst_lens)

    def test_mooncake_aux_transfer_uses_destination_row_stride(self):
        source = np.arange(192, dtype=np.uint8).reshape(3, 64)
        manager = object.__new__(MooncakeKVManager)
        manager.enable_custom_mem_pool = False
        manager.kv_args = SimpleNamespace(
            aux_data_ptrs=[source.ctypes.data], aux_item_lens=[64]
        )

        def copy_aux(_session: str, blocks: list[tuple[int, int, int]]) -> int:
            for src, dst, length in blocks:
                ctypes.memmove(dst, src, length)
            return 0

        req = SimpleNamespace(mooncake_session_id="peer", dst_aux_index=1)
        for peer_lens, stride in ((None, 64), ([128], 128)):
            with self.subTest(peer_lens=peer_lens):
                destination = np.full((3, stride), 255, dtype=np.uint8)
                peer = attach_mooncake_transport(
                    manager,
                    engine_writes(copy_aux),
                    aux=[source.ctypes.data],
                    peer_aux=[destination.ctypes.data],
                    sessions=("peer",),
                    layout=peer_layout(aux_item_lens=peer_lens),
                )["peer"]
                with patch.object(
                    envs.SGLANG_MOONCAKE_SEND_AUX_TCP, "get", return_value=False
                ):
                    self.assertEqual(manager.send_aux(req, peer, 2), 0)

                expected = np.full_like(destination, 255)
                expected[1, :64] = source[2]
                np.testing.assert_array_equal(destination, expected)

    def test_mooncake_aux_mismatch_fails_request_and_worker_continues(self):
        manager = object.__new__(MooncakeKVManager)
        manager.customized_info_enabled = True
        manager.exchange_aux_item_lens = True
        manager.kv_args = SimpleNamespace(
            aux_data_ptrs=[0x1000] * 8,
            aux_item_lens=[64] * 6 + [4096, 64],
            kv_data_ptrs=[0x2000],
        )
        manager.enable_trace = manager.enable_staging = False
        manager.enable_deferred_decode_kv_release = False
        manager.bootstrap_port = 1234
        manager.failure_lock = manager.session_lock = threading.Lock()
        manager.failure_records = {}
        manager.failed_peers = set()
        manager.fan_in_rejections = {}
        manager._deferred_ack_targets = {}
        manager._staging_outstanding = defaultdict(int)
        manager.req_to_decode_prefix_len = {}
        manager.request_status = {room: KVPoll.WaitingForInput for room in (21, 22)}
        manager.transfer_infos = {
            room: {
                _mooncake_peer(
                    str(room),
                    aux=[0x3000] * 8,
                    aux_item_lens=[64] * 6 + [2048 if room == 21 else 4096, 64],
                ): _empty_kv_transfer(
                    room, str(room), port=5555, aux_index=0, state_indices=[]
                )
            }
            for room in (21, 22)
        }
        manager._prefill_unique_rank = Mock(return_value=0)
        manager._get_dsa_cache_transfer_skip_flags = Mock(return_value=(False, False))
        manager.send_kv_status_message = Mock()
        manager.send_aux = Mock(return_value=0)
        chunks = [
            _empty_final_chunk(room, aux_index=0, state_indices=None)
            for room in (21, 22)
        ]

        with get_context().override_server_args(
            disaggregation_enable_kv_checksum=False
        ):
            manager.transfer_worker(
                SimpleNamespace(get=Mock(side_effect=[*chunks, None])), None
            )

        self.assertEqual(manager.request_status[21], KVPoll.Failed)
        self.assertIn("metadata buffer layout mismatch", manager.failure_records[21])
        self.assertEqual(manager.request_status[22], KVPoll.Success)
        manager.send_aux.assert_called_once()
        self.assertEqual(manager.send_aux.call_args.args[0].room, 22)
        self.assertEqual(
            [
                call.kwargs["status"]
                for call in manager.send_kv_status_message.call_args_list
            ],
            [KVPoll.Failed, KVPoll.Success],
        )
        self.assertEqual(dict(manager._staging_outstanding), {})


class _FakePPSendWork:
    def __init__(self):
        self.waited = False

    def wait(self):
        self.waited = True


class _FakePPGroup:
    def __init__(self, recv_data=None):
        self.recv_data = recv_data
        self.recv_calls = []
        self.send_calls = []
        self.sent_works = []

    def recv_object(self, *, src, tag):
        self.recv_calls.append((src, tag))
        return self.recv_data

    def send_object(self, data, *, dst, async_send, tag):
        self.send_calls.append((data, dst, async_send, tag))
        work = _FakePPSendWork()
        self.sent_works.append(work)
        return [work]


class TestPPSyncPolls(CustomTestCase):
    def test_later_ranks_relay_pp0_polls_down_the_pipeline(self):
        """A middle rank adopts the polls received from the previous rank and
        forwards them on the same tag; the last rank only receives."""
        pp0_polls = [KVPoll.Success, KVPoll.Failed]
        tag = P2PTag.DISAGG_TRANSFER_PP_SYNC
        middle = _FakePPGroup(recv_data=pp0_polls)
        self.assertEqual(
            pp_sync_polls([], middle, 1, 3, PPSyncSendWindow(rounds=3), tag),
            pp0_polls,
        )
        self.assertEqual(middle.recv_calls, [(0, tag)])
        self.assertEqual(middle.send_calls, [(pp0_polls, 2, True, tag)])

        last = _FakePPGroup(recv_data=pp0_polls)
        self.assertEqual(
            pp_sync_polls([], last, 2, 3, PPSyncSendWindow(rounds=3), tag), pp0_polls
        )
        self.assertEqual(last.recv_calls, [(1, tag)])
        self.assertEqual(last.send_calls, [])


class TestKvShardedCpTpPrefillPairing(unittest.TestCase):
    """KV sharding on a CP-TP group sharing prefill: every decode rank pulls
    its KV pages from all prefill ranks, its state from the rank-matched one."""

    @staticmethod
    def _resolve(prefill_tp, decode_tp, dst_rank):
        decode = object.__new__(CommonKVManager)
        decode.attn_tp_size = decode_tp
        decode.kv_args = SimpleNamespace(engine_rank=dst_rank)
        decode.is_mla_backend = decode.is_hybrid_mla_backend = False
        decode.attn_cp_size, decode.attn_cp_rank = 1, 0
        decode.pp_size, decode.pp_rank = 1, 0
        # register_to_bootstrap advertises CP rank r as TP rank r of a CP-1
        # prefill.
        info = SimpleNamespace(
            attn_tp_size=prefill_tp,
            attn_cp_size=1,
            pp_size=1,
            enable_kv_cache_sharding=True,
        )
        decode._resolve_rank_mapping(info)
        return info

    def test_decode_pulls_kv_from_every_prefill_rank(self):
        # TP8 / DP2 decode: both attention-DP groups pull from all CP4 owners.
        for dst_rank in range(8):
            with self.subTest(dst_rank=dst_rank):
                info = self._resolve(prefill_tp=4, decode_tp=4, dst_rank=dst_rank)
                self.assertIsNone(info.target_tp_rank)
                self.assertEqual(info.target_tp_ranks, [0, 1, 2, 3])
                self.assertEqual(info.target_cp_ranks, [0])
                self.assertEqual(info.required_dst_info_num, 4)
                self.assertEqual(info.required_prefill_response_num, 4)

    def test_unequal_tp_sizes_are_rejected(self):
        # The GDN head shard pairs prefill rank r with decode rank r.
        with self.assertRaisesRegex(AssertionError, "equal prefill/decode attn TP"):
            self._resolve(prefill_tp=4, decode_tp=2, dst_rank=0)

    @staticmethod
    def _prefill(rank, n):
        """CP-TP prefill rank ``rank`` of ``n``: attention TP 1, and the CP,
        KV-shard and GDN widths all ``n``."""
        prefill = object.__new__(MooncakeKVManager)
        prefill.attn_tp_size, prefill.attn_tp_rank = 1, 0
        prefill.attn_cp_size, prefill.attn_cp_rank = n, rank
        prefill.kv_shard_size, prefill.kv_shard_rank = n, rank
        prefill.state_tp_size = n
        prefill.kv_shard_state_peer_only = True
        prefill.customized_info_enabled = False
        prefill.exchange_aux_item_lens = False
        prefill.is_mla_backend = prefill.is_hybrid_mla_backend = False
        prefill.kv_args = SimpleNamespace(engine_rank=rank)
        return prefill

    def test_each_decode_rank_has_exactly_one_request_peer(self):
        with get_context().override_server_args(enable_cp_tp_group_sharing=True):
            for n in (4, 8):
                prefills = [self._prefill(rank, n) for rank in range(n)]
                for dst_rank in range(2 * n):
                    with self.subTest(n=n, dst_rank=dst_rank):
                        # The GDN head shard index matches on both sides.
                        self.assertEqual(
                            [
                                p.attn_cp_rank
                                for p in prefills
                                if p._is_request_peer(dst_rank)
                            ],
                            [dst_rank % n],
                        )
                        # The CP-replicated skip is off, so no rank drops the
                        # state for another reason.
                        layout = SimpleNamespace(tp_rank=dst_rank, attn_tp_size=n)
                        for prefill in prefills:
                            self.assertEqual(
                                prefill._get_dsa_cache_transfer_skip_flags(layout),
                                (False, False),
                            )

    def test_prefill_rejects_a_decode_of_another_width(self):
        prefill = self._prefill(rank=1, n=4)
        prefill.kv_args.state_types = []
        for dst_attn_tp_size in (2, 4, 8):
            with self.subTest(dst_attn_tp_size=dst_attn_tp_size):
                peer = _mooncake_peer(attn_tp_size=dst_attn_tp_size)
                with get_context().override_server_args(enable_unified_memory=False):
                    fully_checked, mismatch = prefill._validate_peer_state_layout(peer)
                if dst_attn_tp_size == 4:
                    self.assertIsNone(mismatch)
                else:
                    self.assertFalse(fully_checked)
                    self.assertIn(f"prefill=4 decode={dst_attn_tp_size}", mismatch)

    @staticmethod
    def _run_room(
        prefill,
        dst_ranks,
        required_dst_info_num,
        *,
        dst_attn_tp_size=None,
        cp_tp_group_sharing=True,
    ):
        """One last chunk with state through ``transfer_worker`` to the given
        decode attention-TP ranks; returns the engine write mock, which
        sees the aux writes (the state send is mocked)."""
        if dst_attn_tp_size is None:
            dst_attn_tp_size = prefill.state_tp_size
        prefill.kv_args.kv_data_ptrs = []
        prefill.kv_args.aux_data_ptrs = [0x5000]
        prefill.kv_args.aux_item_lens = [8]
        prefill.pp_size, prefill.pp_rank = 1, 0
        prefill.enable_deferred_decode_kv_release = False
        prefill.enable_trace = prefill.enable_staging = False
        prefill.enable_custom_mem_pool = False
        prefill.max_transfer_batch_indices = 0
        prefill.bootstrap_port = 1234
        prefill.session_lock = threading.Lock()
        prefill.failure_lock = threading.Lock()
        prefill.failed_peers = set()
        prefill.peer_failures = defaultdict(int)
        prefill.failed_peer_probes = {}
        prefill.fan_in_rejections = {}
        prefill.failure_records = {}
        prefill._deferred_ack_targets = {}
        prefill._staging_outstanding = defaultdict(int)
        prefill.request_status = {42: KVPoll.Transferring}
        prefill.req_to_decode_prefix_len = {42: 0}
        prefill.transfer_infos = {42: {}}
        for dst_rank in dst_ranks:
            session = f"decode:{dst_rank}"
            peer = _mooncake_peer(
                session,
                aux=[0x6000],
                tp_rank=dst_rank,
                attn_tp_size=dst_attn_tp_size,
            )
            prefill.transfer_infos[42][peer] = _empty_kv_transfer(
                42,
                session,
                port=1000 + dst_rank,
                state_indices=[[5]],
                required=required_dst_info_num,
            )
            # What the bootstrap thread does with each TransferInfo.
            prefill._reject_decode_without_fan_in(peer, required_dst_info_num)
        queue = FastQueue()
        queue.put(_empty_final_chunk(42, state_indices=[[2]]))
        queue.put(None)
        prefill._send_multipart_locked = Mock()
        writes = Mock(return_value=0)
        attach_mooncake_transport(
            prefill,
            engine_writes(writes),
            aux=prefill.kv_args.aux_data_ptrs,
            sessions=(),
        )
        prefill.maybe_send_extra = Mock(return_value=0)
        with (
            get_context().override_server_args(
                enable_cp_tp_group_sharing=cp_tp_group_sharing,
                enable_unified_memory=False,
            ),
            patch.object(envs.SGLANG_MOONCAKE_SEND_AUX_TCP, "get", return_value=False),
        ):
            prefill.transfer_worker(queue, executor=None)
        return writes

    def test_mooncake_sends_state_and_aux_to_the_peer_only(self):
        for dp_rank in range(2):
            with self.subTest(dp_rank=dp_rank):
                prefill = self._prefill(rank=1, n=4)
                transfer_data = self._run_room(
                    prefill,
                    dst_ranks=range(dp_rank * 4, (dp_rank + 1) * 4),
                    required_dst_info_num=4,
                )
                self.assertEqual(prefill.request_status[42], KVPoll.Success)
                # Every rank in this DP group hears Success; only its attention-TP
                # rank 1 gets the state and aux.
                self.assertEqual(prefill._send_multipart_locked.call_count, 4)
                prefill.maybe_send_extra.assert_called_once()
                peer_session = f"decode:{dp_rank * 4 + 1}"
                self.assertEqual(
                    prefill.maybe_send_extra.call_args.args[0].mooncake_session_id,
                    peer_session,
                )
                self.assertEqual(
                    transfer_data.call_args_list,
                    [call(peer_session, [(0x5000 + 2 * 8, 0x6000 + 5 * 8, 8)])],
                )

    def test_mooncake_fails_a_room_whose_decode_does_not_pull_from_every_rank(self):
        # A decode without the CP-TP fan-in pulls only from its matched rank.
        prefill = self._prefill(rank=1, n=4)
        transfer_data = self._run_room(prefill, dst_ranks=[1], required_dst_info_num=1)
        self.assertEqual(prefill.request_status[42], KVPoll.Failed)
        self.assertIn("1 of 4 decode ranks", prefill.failure_records[42])
        prefill.maybe_send_extra.assert_not_called()
        transfer_data.assert_not_called()


class TestAuxRowSingleWriter(unittest.TestCase):
    """A decode rank can pull one request from several prefill ranks. Exactly
    one of them writes the request's aux row into the decode slot."""

    @staticmethod
    def _real_senders(
        *, prefill_tp, prefill_cp, decode_tp, dst_rank, mla, sharded, all_cp
    ):
        """The registered prefill ``(tp_rank, cp_rank)``s that send real data
        to decode global TP rank ``dst_rank``."""
        decode = object.__new__(CommonKVManager)
        decode.attn_tp_size = decode_tp
        decode.kv_args = SimpleNamespace(engine_rank=dst_rank)
        decode.is_mla_backend = mla
        decode.is_hybrid_mla_backend = False
        decode.attn_cp_size, decode.attn_cp_rank = 1, 0
        decode.pp_size, decode.pp_rank = 1, 0
        decode.enable_all_cp_ranks_for_transfer = all_cp
        info = SimpleNamespace(
            attn_tp_size=prefill_tp,
            attn_cp_size=prefill_cp,
            pp_size=1,
            enable_kv_cache_sharding=sharded,
            enable_dsa_cache_layer_split=False,
        )
        decode._resolve_rank_mapping(info)
        # CommonKVReceiver._setup_bootstrap_infos: an MLA decode marks every
        # TP rank but target_tp_rank as a dummy, which sends no data.
        return [
            (tp_rank, cp_rank)
            for cp_rank in info.target_cp_ranks
            for tp_rank in info.target_tp_ranks
            if not mla or info.target_tp_rank in (None, tp_rank)
        ]

    @staticmethod
    def _prefill(tp_rank, cp_rank, *, tp_size, cp_size, group_sharing):
        """The prefill rank that registers as ``(tp_rank, cp_rank)``."""
        prefill = object.__new__(CommonKVManager)
        if group_sharing:
            # register_to_bootstrap advertises CP rank r as TP rank r of a
            # CP-1 prefill.
            prefill.attn_tp_size, prefill.attn_tp_rank = 1, 0
            prefill.attn_cp_size, prefill.attn_cp_rank = tp_size, tp_rank
        else:
            prefill.attn_tp_size, prefill.attn_tp_rank = tp_size, tp_rank
            prefill.attn_cp_size, prefill.attn_cp_rank = cp_size, cp_rank
        prefill.aux_writer_tp = prefill._resolve_aux_writer_tp()
        return prefill

    def test_one_of_the_ranks_a_decode_rank_pulls_from_writes_its_aux_row(self):
        # (registered prefill TP, CP), decode attention TP, topology flags, and
        # the writer for decode global TP ranks 0, 1, ... (two attention-DP
        # groups). Decode attention-TP rank 0 always reads prefill rank (0, 0).
        cases = [
            # Equal TP: one sender per decode rank.
            ((4, 1), 4, {}, [(0, 0), (1, 0), (2, 0), (3, 0)] * 2),
            # Wider decode: one sender, shared by several decode ranks.
            ((2, 1), 4, {}, [(0, 0), (0, 0), (1, 0), (1, 0)] * 2),
            # Narrower non-MLA decode: P // D senders each, the first writes.
            ((2, 1), 1, {}, [(0, 0)] * 2),
            ((4, 1), 2, {}, [(0, 0), (2, 0)] * 2),
            ((4, 1), 1, {}, [(0, 0)] * 2),
            # Narrower MLA decode: the others are dummies.
            ((4, 1), 2, {"mla": True}, [(0, 0), (2, 0)] * 2),
            # CP prefill: CP rank 0 alone, or every CP rank.
            ((1, 4), 1, {}, [(0, 0)] * 2),
            ((1, 4), 1, {"all_cp": True}, [(0, 0)] * 2),
            ((2, 2), 1, {"all_cp": True}, [(0, 0)] * 2),
            ((2, 2), 2, {"all_cp": True}, [(0, 0), (1, 0)] * 2),
            # KV sharding: every TP rank sends pages, the matched one the row.
            ((4, 1), 4, {"sharded": True}, [(0, 0), (1, 0), (2, 0), (3, 0)] * 2),
            (
                (4, 1),
                4,
                {"sharded": True, "mla": True},
                [(0, 0), (1, 0), (2, 0), (3, 0)] * 2,
            ),
            # KV sharding over a CP group: every CP rank sends pages.
            ((2, 2), 2, {"sharded": True}, [(0, 0), (1, 0)] * 2),
            # CP-TP group sharing: the CP ranks register as TP ranks.
            ((4, 1), 4, {"group_sharing": True}, [(0, 0), (1, 0), (2, 0), (3, 0)] * 2),
            ((4, 1), 2, {"group_sharing": True}, [(0, 0), (2, 0)] * 2),
            (
                (4, 1),
                4,
                {"group_sharing": True, "sharded": True},
                [(0, 0), (1, 0), (2, 0), (3, 0)] * 2,
            ),
        ]
        for (prefill_tp, prefill_cp), decode_tp, flags, expected in cases:
            mla = flags.get("mla", False)
            sharded = flags.get("sharded", False)
            group_sharing = flags.get("group_sharing", False)
            self.assertEqual(len(expected), 2 * decode_tp)
            for dst_rank, writer in enumerate(expected):
                with self.subTest(
                    prefill=(prefill_tp, prefill_cp),
                    decode_tp=decode_tp,
                    dst_rank=dst_rank,
                    **flags,
                ):
                    senders = self._real_senders(
                        prefill_tp=prefill_tp,
                        prefill_cp=prefill_cp,
                        decode_tp=decode_tp,
                        dst_rank=dst_rank,
                        mla=mla,
                        sharded=sharded,
                        all_cp=flags.get("all_cp", False),
                    )
                    with get_context().override_server_args(
                        enable_cp_tp_group_sharing=group_sharing
                    ):
                        writers = [
                            rank
                            for rank in senders
                            if self._prefill(
                                *rank,
                                tp_size=prefill_tp,
                                cp_size=prefill_cp,
                                group_sharing=group_sharing,
                            )._is_aux_writer(
                                dst_tp_rank=dst_rank, dst_attn_tp_size=decode_tp
                            )
                        ]
                    self.assertEqual(writers, [writer])

    def test_mooncake_tp2_prefill_writes_a_tp1_decode_aux_row_from_rank_0(self):
        """A non-MLA TP-1 decode pulls KV heads from both ranks of a TP-2
        prefill. Both finish the room; only rank 0 writes the aux row."""
        aux_write = call("decode:0", [(0x5000 + 2 * 8, 0x6000 + 5 * 8, 8)])
        for rank, expected_writes in ((0, [aux_write]), (1, [])):
            with self.subTest(rank=rank):
                prefill = object.__new__(MooncakeKVManager)
                prefill.attn_tp_size, prefill.attn_tp_rank = 2, rank
                prefill.attn_cp_size, prefill.attn_cp_rank = 1, 0
                prefill.kv_shard_size, prefill.kv_shard_rank = 1, 0
                prefill.state_tp_size = 2
                prefill.customized_info_enabled = False
                prefill.exchange_aux_item_lens = False
                prefill.is_mla_backend = prefill.is_hybrid_mla_backend = False
                prefill.kv_args = SimpleNamespace(engine_rank=rank)
                with get_context().override_server_args(
                    enable_cp_tp_group_sharing=False
                ):
                    prefill.aux_writer_tp = prefill._resolve_aux_writer_tp()
                transfer_data = TestKvShardedCpTpPrefillPairing._run_room(
                    prefill,
                    dst_ranks=[0],
                    required_dst_info_num=1,
                    dst_attn_tp_size=1,
                    cp_tp_group_sharing=False,
                )
                self.assertEqual(prefill.request_status[42], KVPoll.Success)
                prefill._send_multipart_locked.assert_called_once()
                # Each rank still sends its own share of the state.
                prefill.maybe_send_extra.assert_called_once()
                self.assertEqual(transfer_data.call_args_list, expected_writes)


class TestQwen4StateWire(unittest.TestCase):
    def test_mori_qsa_ring_transfer_preserves_request_rows(self):
        """Peers size the pending ring from their own speculative width (4 rows
        without drafts, 8 with 4 draft tokens at ratio 4). MORI uses the source
        item length as the destination stride, so a mismatch must fail before
        any write."""
        from sglang.test.mori_stub import mori_stub

        stub = mori_stub()
        if stub is not None:
            stub.start()
            self.addCleanup(stub.stop)
        from sglang.srt.disaggregation.mori.conn import MoriKVManager

        for src_rows, dst_rows in ((4, 4), (8, 8), (12, 12), (4, 8), (8, 4)):
            with self.subTest(src_rows=src_rows, dst_rows=dst_rows):
                src_lens = [src_rows * 2, src_rows * 24]
                dst_lens = [dst_rows * 2, dst_rows * 24]
                sources = [bytearray((i % 251 for i in range(6 * n))) for n in src_lens]
                destinations = [bytearray([255] * (6 * n)) for n in dst_lens]
                expected = [bytearray(x) for x in destinations]
                manager = object.__new__(MoriKVManager)
                manager.pp_size = manager.state_tp_size = 1
                manager._peers = {"decode": SimpleNamespace(remote=None)}

                def write(*, remote, src, dst, plan):
                    for begin, end, count in plan.tolist():
                        memoryview(destinations[dst])[end : end + count] = sources[src][
                            begin : begin + count
                        ]
                    return []

                manager._submit_batch_transfer_plan = write
                kwargs = dict(
                    peer_info=SimpleNamespace(decode_tp_size=1, engine_key="decode"),
                    src_state_indices=np.array([2], dtype=np.int32),
                    dst_state_indices=np.array([3], dtype=np.int32),
                    src_keys=[0, 1],
                    dst_keys=[0, 1],
                    src_state_item_lens=src_lens,
                    dst_state_item_lens=dst_lens,
                    state_type=StateType.QSA_PENDING,
                    src_layer_ids=[24, QSA_ROPE_STATE_LAYER_ID],
                    dst_layer_ids=[24, QSA_ROPE_STATE_LAYER_ID],
                )
                if src_rows != dst_rows:
                    with self.assertRaisesRegex(
                        RuntimeError, "QSA_PENDING layout differs"
                    ):
                        manager._send_swa_dsa_state(**kwargs)
                else:
                    manager._send_swa_dsa_state(**kwargs)
                    for i, n in enumerate(src_lens):
                        expected[i][3 * n : 4 * n] = sources[i][2 * n : 3 * n]
                self.assertEqual(destinations, expected)

    def test_dsa_tail_send_skips_layers_that_were_not_registered(self):
        """A zero-row index-K layer is skipped at registration, so the DSA tail
        send must not name it either; live layers still move their tail slots."""
        src_ptrs, dst_ptrs = [0x1000, 0x2000, 0x3000], [0x5000, 0x6000, 0x7000]
        mgr = MooncakeKVManager.__new__(MooncakeKVManager)
        mgr.kv_args = SimpleNamespace(
            kv_data_ptrs=[],
            kv_data_lens=[],
            aux_data_ptrs=[],
            aux_data_lens=[],
            state_data_ptrs=[src_ptrs],
            state_data_lens=[[512, 0, 512]],
            gpu_id=0,
            prefill_start_layer=0,
            prefill_end_layer=None,
        )
        writes = Mock(return_value=0)
        engine = engine_writes(writes)
        engine.get_session_id = lambda: "prefill"
        mgr.transport = MooncakeTransport(engine=engine)
        mgr._local_keys = BufferKeys.for_buffers([], [], [src_ptrs])
        mgr.register_buffer_to_engine()
        # Export keeps the empty layer in place so peers still pair by index.
        export = mgr.transport.export_buffers(mgr._local_keys.flat())
        self.assertEqual(export.bases, src_ptrs)
        peer = _mooncake_peer(state=[dst_ptrs])

        # Ring of 4 slots, 16 bytes each; one live slot from row 1 to row 2.
        rc = mgr._send_slot_state(
            peer,
            src_item_lens=[64, 0, 64],
            dst_item_lens=[64, 0, 64],
            src_indices=[1, 0, 1, 0, 0, 4],
            dst_indices=[2, 0, 1, 0, 0, 4],
            label="dsa_tail",
            src_keys=mgr._local_keys.state[0],
            dst_keys=peer.keys.state[0],
        )

        self.assertEqual(rc, 0)
        writes.assert_called_once_with(
            "decode", [(0x1000 + 64, 0x5000 + 128, 16), (0x3000 + 64, 0x7000 + 128, 16)]
        )

    def test_stride_check_accepts_one_sided_elided_dsa_entry(self):
        """A prefill that elides a shared-topk layer's index-K must still pair
        with a dense decode (and the reverse): the registration-time stride
        check used to reject the decode with "prefill=0 decode=64", failing
        every request to it. A real stride disagreement is still rejected."""
        for layer_ids in ([], [3, 4]):
            for src_lens, dst_lens, expect_ok in (
                ([0, 132], [64, 132], True),
                ([64, 132], [0, 132], True),
                ([132, 132], [64, 132], False),
            ):
                with self.subTest(
                    layer_ids=layer_ids, src_lens=src_lens, dst_lens=dst_lens
                ):
                    manager = object.__new__(MooncakeKVManager)
                    manager.is_mla_backend = True
                    manager.is_hybrid_mla_backend = False
                    manager.pp_size = 1
                    manager.kv_args = SimpleNamespace(
                        mla_compression_ratios=None, prefill_start_layer=0
                    )
                    reason = manager._state_stride_mismatch(
                        num_src_entries=2,
                        num_dst_entries=2,
                        item_lens=src_lens,
                        dst_item_lens=dst_lens,
                        state_type=StateType.DSA,
                        src_layer_ids=layer_ids,
                        dst_layer_ids=layer_ids,
                    )
                    if expect_ok:
                        self.assertIsNone(reason)
                    else:
                        self.assertIn("item length mismatch", reason)

    def test_send_drops_entry_elided_by_either_peer(self):
        """An entry elided on either side must not be sent. A dense prefill
        against an elided decode used to keep the entry (the filter only looked
        at the prefill length), writing index-K into a decode buffer that has no
        memory and was never registered."""
        for layer_ids in ([], [3, 4, 5]):
            for src_lens, dst_lens in (
                ([132, 132, 132], [0, 132, 132]),
                ([0, 132, 132], [132, 132, 132]),
            ):
                with self.subTest(
                    layer_ids=layer_ids, src_lens=src_lens, dst_lens=dst_lens
                ):
                    manager = object.__new__(MooncakeKVManager)
                    manager.is_mla_backend = True
                    manager.is_hybrid_mla_backend = False
                    manager.pp_size = 1
                    manager.kv_args = SimpleNamespace(
                        mla_compression_ratios=None, prefill_start_layer=0
                    )
                    manager.enable_custom_mem_pool = False
                    manager.max_transfer_batch_indices = 0
                    writes = Mock(return_value=0)
                    peer = attach_mooncake_transport(
                        manager,
                        engine_writes(writes),
                        kv=[0x1000, 0x1100, 0x1200],
                        peer_kv=[0x2000, 0x2100, 0x2200],
                        sessions=("decode",),
                    )["decode"]

                    ret = manager._send_kvcache_generic(
                        peer,
                        src_lens,
                        np.array([0], dtype=np.int32),
                        np.array([0], dtype=np.int32),
                        executor=None,
                        state_type=StateType.DSA,
                        src_layer_ids=layer_ids,
                        dst_layer_ids=layer_ids,
                        dst_item_lens=dst_lens,
                        src_keys=manager._local_keys.kv,
                        dst_keys=peer.keys.kv,
                    )

                    self.assertEqual(ret, 0)
                    writes.assert_called_once_with(
                        "decode", [(0x1100, 0x2100, 132), (0x1200, 0x2200, 132)]
                    )

    def test_mla_shared_kv_elision_accepted_by_stride_check_and_send(self):
        """A shared-KV consumer elided on either peer passes the stride check and
        moves no bytes; a real stride mismatch is still rejected."""
        for src_lens, dst_lens, expect_ok in (
            ([64, 0, 128], [64, 0, 128], True),
            ([64, 0, 128], [64, 64, 128], True),
            ([64, 64, 128], [64, 0, 128], True),
            ([64, 64, 128], [64, 32, 128], False),
        ):
            with self.subTest(src_lens=src_lens, dst_lens=dst_lens):
                manager = _construct_common_kv_manager(
                    self, manager_cls=MooncakeKVManager, mode=DisaggregationMode.PREFILL
                )
                manager.is_mla_backend = True
                manager.kv_args = SimpleNamespace(
                    mla_compression_ratios=None,
                    prefill_start_layer=0,
                    kv_data_ptrs=[0x1000, 0x1100, 0x1200],
                    kv_item_lens=src_lens,
                    kv_layer_ids=[],
                    num_draft_entries=1,
                )
                reason = manager._state_stride_mismatch(
                    num_src_entries=3,
                    num_dst_entries=3,
                    item_lens=src_lens,
                    dst_item_lens=dst_lens,
                    state_type=None,
                )
                if not expect_ok:
                    self.assertIsNotNone(reason)
                    self.assertIn("item length mismatch", reason)
                    continue
                self.assertIsNone(reason)
                manager.enable_custom_mem_pool = False
                manager.max_transfer_batch_indices = 0
                writes = Mock(return_value=0)
                peers = attach_mooncake_transport(
                    manager,
                    engine_writes(writes),
                    kv=[0x1000, 0x1100, 0x1200],
                    peer_kv=[0x2000, 0x2100, 0x2200],
                    sessions=("decode",),
                    layout=peer_layout(kv_item_len=64, kv_item_lens=dst_lens),
                )
                with patch(
                    "sglang.srt.disaggregation.mooncake.conn.get_memory",
                    return_value=SimpleNamespace(enable_unified_memory=False),
                ):
                    ret = manager.send_kvcache(
                        peer=peers["decode"],
                        prefill_kv_indices=np.array([1], dtype=np.int32),
                        dst_kv_indices=np.array([2], dtype=np.int32),
                        executor=None,
                    )
                self.assertEqual(ret, 0)
                writes.assert_called_once_with(
                    "decode",
                    [
                        (0x1000 + 64, 0x2000 + 128, 64),
                        (0x1200 + 128, 0x2200 + 256, 128),
                    ],
                )

    def test_mooncake_dcp_skips_elided_shared_kv_layers(self):
        manager = SimpleNamespace(
            kv_args=SimpleNamespace(
                page_size=64,
                kv_item_lens=[64 * 16, 0, 64 * 16, 64 * 32],
                num_draft_entries=1,
            )
        )
        token_lens = MooncakeKVManager.prepare_dcp_token_item_lens(
            manager, [64 * 16, 64 * 16, 0, 64 * 32 * 2], dst_dcp_size=2
        )
        self.assertEqual(token_lens, [16, 0, 0, 32])
        plan = SimpleNamespace(
            target_src_token_indices=np.array([0, 1], dtype=np.int64),
            target_dst_token_indices=np.array([2, 3], dtype=np.int64),
        )
        copies = MooncakeKVManager._dcp_target_copies(
            manager,
            plan=plan,
            pack_buffer=None,
            src_ptrs=[0x1000, 0x2000, 0x3000],
            token_bytes=token_lens[:3],
            src_keys=["s0", "s1", "s2"],
            dst_keys=["d0", "d1", "d2"],
        )
        self.assertEqual(len(copies), 1)
        self.assertEqual(
            (copies[0].src, copies[0].dst, copies[0].token_bytes), ("s0", "d0", 16)
        )

    def test_dense_shape_keeps_positional_pairing_intact(self):
        """Both peers still publish one entry per layer, so pairing is unchanged.

        This is what keeps the wire compatible with a peer that elides nothing:
        counts match, and build_transfer_entry_pairs stays on its positional
        path with no layer ids on either side.
        """
        self.assertEqual(
            build_transfer_entry_pairs([], [], 6, 6),
            [(i, i) for i in range(6)],
        )

    def test_compact_qsa_entries_map_by_global_layer_id(self):
        self.assertEqual(
            build_transfer_entry_pairs(
                [24, QSA_ROPE_STATE_LAYER_ID],
                [0, 12, 24, QSA_ROPE_STATE_LAYER_ID],
                2,
                4,
            ),
            [(0, 2), (1, 3)],
        )

    def _qsa_compressed_manager(self, *, src_item_len):
        manager = object.__new__(MooncakeKVManager)
        manager.request_status = {42: KVPoll.Transferring}
        manager.attn_tp_size = 4
        manager.pp_size = 1
        manager.is_mla_backend = False
        manager.is_hybrid_mla_backend = False
        manager.kv_args = SimpleNamespace(
            engine_rank=0,
            state_types=[StateType.QSA_COMPRESSED],
            state_data_ptrs=[[1000]],
            state_item_lens=[[src_item_len]],
            state_dim_per_tensor=[[]],
            state_layer_ids=[[24]],
        )
        manager.sent = []
        manager._send_kvcache_generic = lambda **kw: manager.sent.append(kw) or 0
        attach_mooncake_transport(
            manager,
            engine_writes(Mock(return_value=0)),
            state=[[1000]],
            peer_state=[[2000]],
        )
        return manager

    def test_qsa_compressed_layout_mismatch_rejected_before_transfer(self):
        """Equal attention TP with fp8 on one peer only halves that peer's
        compressed item length. The transfer uses the source length as the
        destination stride, so the mismatch must be rejected before any write."""
        req = SimpleNamespace(
            room=42, mooncake_session_id="session", dst_state_indices=[[3]]
        )
        peer = _mooncake_peer(
            "session",
            state=[[2000]],
            attn_tp_size=4,
            state_item_lens=[[16]],
            state_dim_per_tensor=[[]],
            state_layer_ids=[[24]],
        )
        manager = self._qsa_compressed_manager(src_item_len=32)
        with self.assertRaisesRegex(RuntimeError, "QSA_COMPRESSED layout differs"):
            MooncakeKVManager.maybe_send_extra(manager, req, [[3]], None, peer=peer)
        self.assertEqual(manager.sent, [])

        manager = self._qsa_compressed_manager(src_item_len=16)
        rc = MooncakeKVManager.maybe_send_extra(manager, req, [[3]], None, peer=peer)
        self.assertEqual(rc, 0)
        self.assertEqual(len(manager.sent), 1)
        self.assertEqual(manager.sent[0]["item_lens"], [16])

    def test_draft_ring_and_corrector_window_sent_once_under_mixed_tp(self):
        state_types = [
            StateType.CORRECTOR_RING,
            StateType.REQUEST_ROW,
            StateType.DRAFT_RING,
            StateType.REQUEST_ROW,
        ]
        req = SimpleNamespace(
            room=42,
            mooncake_session_id="session",
            dst_state_indices=[[8, 9], [4], [5, 6], [3]],
        )
        decode_layout = peer_layout(
            attn_tp_size=1,
            state_item_lens=[[512], [4], [576], [4]],
            state_dim_per_tensor=[[], [], [], []],
            state_layer_ids=[[], [], [], []],
        )
        for engine_rank, paged in ((0, False), (1, False), (0, True), (1, True)):
            expected = state_types if engine_rank == 0 else []
            manager = self._qsa_compressed_manager(src_item_len=576)
            manager.aux_writer_tp = (manager.attn_tp_size, engine_rank)
            manager.kv_args = SimpleNamespace(
                engine_rank=engine_rank,
                state_types=state_types,
                draft_kv_ring_paged=paged,
                draft_kv_ring_whole_heads=paged,
                state_data_ptrs=[[900], [950], [1000], [1100]],
                state_item_lens=[[512], [4], [576], [4]],
                state_dim_per_tensor=[[], [], [], []],
                state_layer_ids=[[], [], [], []],
            )
            peer = attach_mooncake_transport(
                manager,
                engine_writes(Mock(return_value=0)),
                state=manager.kv_args.state_data_ptrs,
                peer_state=[[1500], [1600], [2000], [3000]],
                layout=decode_layout,
            )["session"]
            rc = MooncakeKVManager.maybe_send_extra(
                manager,
                req,
                [[10, 11], [2], [1, 2], [7]],
                None,
                peer=peer,
            )
            self.assertEqual(rc, 0)
            self.assertEqual([kw["state_type"] for kw in manager.sent], expected)
            self.assertTrue(all(kw["force_flat"] for kw in manager.sent))

    def test_replicated_state_tp_policy(self):
        for src_tp, dst_tp, rank, expected in (
            (4, 1, 0, True),
            (4, 1, 1, False),
            (1, 4, 0, True),
            (4, 4, 3, True),
        ):
            with self.subTest(src_tp=src_tp, dst_tp=dst_tp, rank=rank):
                self.assertEqual(
                    should_send_replicated_state(
                        src_attn_tp_size=src_tp,
                        dst_attn_tp_size=dst_tp,
                        local_tp_rank_in_group=rank,
                    ),
                    expected,
                )

        common = dict(
            src_item_len=96,
            dst_item_len=96,
            src_dim=0,
            dst_dim=0,
            outer_count=1,
            src_attn_tp_size=4,
            dst_attn_tp_size=1,
            dst_tp_rank_in_group=0,
        )
        self.assertEqual(
            compute_mamba_state_slice_byte_blocks(**common, local_tp_rank_in_group=0),
            [(0, 0, 96)],
        )
        self.assertEqual(
            compute_mamba_state_slice_byte_blocks(**common, local_tp_rank_in_group=1),
            [],
        )
        with self.assertRaisesRegex(ValueError, "must divide"):
            should_send_replicated_state(
                src_attn_tp_size=3,
                dst_attn_tp_size=2,
                local_tp_rank_in_group=0,
            )


class TestMooncakeDSAReplicatedStateTransfer(unittest.TestCase):
    """Deduplicate replicated DSA and DSA_TAIL sends across heterogeneous attn_tp."""

    def _send_extra(
        self,
        *,
        engine_rank: int,
        src_attn_tp: int,
        dst_attn_tp: int,
        state_types: list[StateType],
        src_ptrs: list[list[int]],
        dst_ptrs: list[list[int]],
        prefill_indices: list,
        dst_indices: list,
        src_item_lens: list[list[int]] | None = None,
        dst_item_lens: list[list[int]] | None = None,
        src_dims: list[list[int]] | None = None,
        dst_dims: list[list[int]] | None = None,
        is_hybrid_mla: bool = True,
        pp_size: int = 1,
        prefill_start_layer: int = 0,
        prefill_end_layer: int | None = None,
        kv_shard_rank: int = 0,
        kv_shard_size: int = 1,
        enable_kv_cache_sharding: bool = False,
        swa_slice_mock: Mock | None = None,
    ):
        n = len(state_types)
        mgr = _construct_common_kv_manager(
            self, manager_cls=MooncakeKVManager, mode=DisaggregationMode.PREFILL
        )
        mgr.attn_tp_size = mgr.state_tp_size = src_attn_tp
        mgr.pp_size = pp_size
        mgr.kv_shard_rank, mgr.kv_shard_size = kv_shard_rank, kv_shard_size
        mgr.is_mla_backend = False
        mgr.is_hybrid_mla_backend = is_hybrid_mla
        mgr.enable_custom_mem_pool = False
        mgr.max_transfer_batch_indices = 0
        mgr.request_status = {42: KVPoll.Transferring}
        mgr.kv_args = SimpleNamespace(
            engine_rank=engine_rank,
            state_types=state_types,
            state_data_ptrs=src_ptrs,
            state_item_lens=src_item_lens or [[64] * len(p) for p in src_ptrs],
            state_dim_per_tensor=src_dims or [[] for _ in range(n)],
            state_layer_ids=[[] for _ in range(n)],
            prefill_start_layer=prefill_start_layer,
            prefill_end_layer=prefill_end_layer,
        )
        if swa_slice_mock is not None:
            mgr._send_swa_state_slice = swa_slice_mock
        writes = Mock(return_value=0)
        peer = attach_mooncake_transport(
            mgr,
            engine_writes(writes),
            state=src_ptrs,
            peer_state=dst_ptrs,
            sessions=("decode",),
            layout=peer_layout(
                attn_tp_size=dst_attn_tp,
                state_item_lens=dst_item_lens or [[64] * len(p) for p in dst_ptrs],
                state_dim_per_tensor=dst_dims or [[] for _ in range(n)],
                state_layer_ids=[[] for _ in range(n)],
            ),
        )["decode"]
        req = SimpleNamespace(
            room=42, mooncake_session_id="decode", dst_state_indices=dst_indices
        )
        with (
            patch(
                "sglang.srt.disaggregation.mooncake.conn.get_parallel",
                return_value=SimpleNamespace(
                    enable_kv_cache_sharding=enable_kv_cache_sharding
                ),
            ),
            patch(
                "sglang.srt.disaggregation.mooncake.conn.get_memory",
                return_value=SimpleNamespace(enable_unified_memory=False),
            ),
        ):
            rc = MooncakeKVManager.maybe_send_extra(
                mgr, req, prefill_indices, None, peer=peer
            )
        self.assertEqual(rc, 0)
        return writes.call_args_list

    def test_dsa_and_dsa_tail_deduplicated_across_attn_tp_topologies(self):
        cases = (
            (2, 1, range(2), {0}),
            (4, 1, range(4), {0}),
            (8, 2, range(8), {0, 4}),
            (4, 2, range(4, 8), {4, 6}),  # DP-attention second DP group
            (2, 8, range(2), {0, 1}),
            (4, 8, range(4), {0, 1, 2, 3}),
            (4, 4, range(4), {0, 1, 2, 3}),
            (1, 1, range(1), {0}),
        )
        expected = [
            call("decode", [(0x1040, 0x50C0, 128), (0x2040, 0x60C0, 128)]),
            call("decode", [(0x3040, 0x7080, 16), (0x4040, 0x8080, 16)]),
        ]
        for src_tp, dst_tp, ranks, senders in cases:
            for rank in ranks:
                with self.subTest(src_tp=src_tp, dst_tp=dst_tp, rank=rank):
                    calls = self._send_extra(
                        engine_rank=rank,
                        src_attn_tp=src_tp,
                        dst_attn_tp=dst_tp,
                        state_types=[StateType.DSA, StateType.DSA_TAIL],
                        src_ptrs=[[0x1000, 0x2000], [0x3000, 0x4000]],
                        dst_ptrs=[[0x5000, 0x6000], [0x7000, 0x8000]],
                        prefill_indices=[[1, 2], [1, 0, 1, 0, 0, 4]],
                        dst_indices=[[3, 4], [2, 0, 1, 0, 0, 4]],
                    )
                    self.assertEqual(calls, expected if rank in senders else [])

        for rank in (0, 1):
            with self.subTest(case="empty", rank=rank):
                calls = self._send_extra(
                    engine_rank=rank,
                    src_attn_tp=2,
                    dst_attn_tp=1,
                    state_types=[StateType.DSA, StateType.DSA_TAIL],
                    src_ptrs=[[0x1000], [0x3000]],
                    dst_ptrs=[[0x5000], [0x7000]],
                    prefill_indices=[[], []],
                    dst_indices=[[], []],
                )
                self.assertEqual(calls, [])

    def test_mamba_slice_still_sent_by_all_ranks_when_dsa_deduplicated(self):
        for rank in range(4):
            with self.subTest(rank=rank):
                calls = self._send_extra(
                    engine_rank=rank,
                    src_attn_tp=4,
                    dst_attn_tp=1,
                    state_types=[StateType.MAMBA, StateType.DSA, StateType.DSA_TAIL],
                    src_ptrs=[[0x1000], [0x2000], [0x3000]],
                    dst_ptrs=[[0x5000], [0x6000], [0x7000]],
                    src_item_lens=[[32], [64], [64]],
                    dst_item_lens=[[128], [64], [64]],
                    src_dims=[[4], [], []],
                    dst_dims=[[16], [], []],
                    prefill_indices=[[0], [1], [1, 0, 1, 0, 0, 4]],
                    dst_indices=[[0], [3], [2, 0, 1, 0, 0, 4]],
                )
                expected = [call("decode", [(0x1000, 0x5000 + rank * 32, 32)])]
                if rank == 0:
                    expected.extend(
                        [
                            call("decode", [(0x2040, 0x60C0, 64)]),
                            call("decode", [(0x3040, 0x7080, 16)]),
                        ]
                    )
                self.assertEqual(calls, expected)

    def test_page_sharded_dsa_not_skipped_under_heterogeneous_attn_tp(self):
        for rank in range(4):
            with self.subTest(rank=rank):
                calls = self._send_extra(
                    engine_rank=rank,
                    src_attn_tp=4,
                    dst_attn_tp=1,
                    state_types=[StateType.DSA, StateType.DSA_TAIL],
                    src_ptrs=[[0x1000], [0x3000]],
                    dst_ptrs=[[0x5000], [0x7000]],
                    prefill_indices=[[0, 1, 2, 3], []],
                    dst_indices=[[10, 11, 12, 13], []],
                    kv_shard_rank=rank,
                    kv_shard_size=4,
                    enable_kv_cache_sharding=True,
                )
                self.assertEqual(
                    calls, [call("decode", [(0x1000, 0x5000 + (10 + rank) * 64, 64)])]
                )

    def test_pp_stage_and_non_dsa_swa_slice_under_heterogeneous_attn_tp(self):
        expected_pp = [
            call("decode", [(0x1040, 0x60C0, 64)]),
            call("decode", [(0x3040, 0x7180, 16), (0x4040, 0x8180, 16)]),
        ]
        for rank in (0, 1):
            with self.subTest(case="pp2", rank=rank):
                calls = self._send_extra(
                    engine_rank=rank,
                    src_attn_tp=2,
                    dst_attn_tp=1,
                    state_types=[StateType.DSA, StateType.DSA_TAIL],
                    src_ptrs=[[0x1000], [0x3000, 0x4000]],
                    dst_ptrs=[[0x5000, 0x6000], [0x7000, 0x7100, 0x8000, 0x8100]],
                    prefill_indices=[[1], [1, 0, 1, 0, 0, 4]],
                    dst_indices=[[3], [2, 0, 1, 0, 0, 4]],
                    pp_size=2,
                    prefill_start_layer=1,
                    prefill_end_layer=2,
                )
                self.assertEqual(calls, expected_pp if rank == 0 else [])

        for rank in range(4):
            with self.subTest(case="swa", rank=rank):
                swa_slice = Mock(return_value=0)
                self._send_extra(
                    engine_rank=rank,
                    src_attn_tp=4,
                    dst_attn_tp=2,
                    state_types=[StateType.SWA],
                    src_ptrs=[[0x1000, 0x2000]],
                    dst_ptrs=[[0x5000, 0x6000]],
                    src_item_lens=[[32, 32]],
                    dst_item_lens=[[64, 64]],
                    prefill_indices=[[1, 2]],
                    dst_indices=[[5, 6]],
                    is_hybrid_mla=False,
                    swa_slice_mock=swa_slice,
                )
                swa_slice.assert_called_once()


class _MemcpyNixlAgent:
    """NIXL agent stand-in whose WRITE copies bytes within one host array."""

    def __init__(self, memory: np.ndarray):
        self.memory = memory

    def register_memory(self, addrs, mem_type):
        return addrs

    def add_remote_agent(self, metadata):
        return metadata.decode("ascii")

    def get_xfer_descs(self, reqs, mem_type):
        return reqs

    def initialize_xfer(self, op, src_descs, dst_descs, peer_name, notif=b""):
        return src_descs, dst_descs

    def transfer(self, handle):
        for (src, length, _), (dst, dst_length, _) in zip(*handle):
            assert length == dst_length
            src, dst, length = int(src), int(dst), int(length)
            self.memory[dst : dst + length] = self.memory[src : src + length]
        return "DONE"


class _DirectKvPrefill:
    """Carries MooncakeKVManager's real direct TP-up KV write and its routing
    check, over only the prefill state they read."""

    _send_kv_head_slices_direct = MooncakeKVManager._send_kv_head_slices_direct
    _writes_kv_direct_to = MooncakeKVManager._writes_kv_direct_to
    _gathers_state_to = MooncakeKVManager._gathers_state_to
    _send_raw_blocks = MooncakeKVManager._send_raw_blocks
    get_mha_kv_ptrs_with_pp = MooncakeKVManager.get_mha_kv_ptrs_with_pp

    def __init__(
        self, *, src_rank, prefill_tp, total_heads, page_size, src_ptrs, src_item
    ):
        self.attn_tp_size = prefill_tp
        self.pp_size = 1
        self.kv_args = SimpleNamespace(
            engine_rank=src_rank,
            page_size=page_size,
            total_kv_head_num=total_heads,
            prefill_start_layer=0,
            kv_layer_ids=[],
            kv_data_ptrs=src_ptrs,
            kv_item_lens=[src_item] * len(src_ptrs),
        )


class TestHeteroTpSwaStateTransfer(CustomTestCase):
    PAGE_SIZE = 2
    HEAD_BYTES = 4
    NUM_ENTRIES = 4  # K then V of two SWA layers
    NUM_PAGES = 6
    # The window occupies unrelated physical pages on the two sides.
    SRC_PAGES = [4, 1, 5]
    DST_PAGES = [2, 5, 0]
    # (prefill attn TP, decode attn TP, total KV heads); the last three
    # replicate KV heads across the attention TP ranks of one side.
    TOPOLOGIES = [(2, 4, 8), (4, 2, 8), (1, 4, 2), (8, 2, 4), (2, 8, 4)]
    # A TP-up gather from prefill ranks that replicate KV heads.
    MOONCAKE_TOPOLOGIES = TOPOLOGIES + [(4, 8, 2)]
    # (prefill attn TP, decode attn TP, draft KV heads), TP-up only; (1, 4, 2)
    # and (2, 8, 4) replicate draft KV heads across decode ranks.
    RING_TOPOLOGIES = [(1, 2, 2), (2, 4, 8), (1, 4, 2), (2, 8, 4), (4, 8, 8)]
    # Ring row 0 is a position a rank does not own, so only positions 0 and 2 move.
    SRC_RING_ROWS = [4, 0, 1, 5]
    DST_RING_ROWS = [2, 3, 5, 0]

    @staticmethod
    def _rank_heads(rank, tp_size, total_heads):
        # Model-side KV sharding: ranks beyond the head count replicate a head.
        if total_heads >= tp_size:
            per_rank = total_heads // tp_size
            return list(range(rank * per_rank, (rank + 1) * per_rank))
        return [rank // (tp_size // total_heads)]

    @staticmethod
    def _source_ranks(prefill_tp, decode_tp, dst_rank):
        decode = object.__new__(CommonKVManager)
        decode.attn_tp_size = decode_tp
        decode.kv_args = SimpleNamespace(engine_rank=dst_rank)
        decode.is_mla_backend = decode.is_hybrid_mla_backend = False
        decode.attn_cp_size, decode.attn_cp_rank = 1, 0
        decode.pp_size, decode.pp_rank = 1, 0
        info = SimpleNamespace(
            attn_tp_size=prefill_tp,
            attn_cp_size=1,
            pp_size=1,
            enable_kv_cache_sharding=False,
        )
        decode._resolve_rank_mapping(info)
        return info.target_tp_ranks

    def _send_mooncake(
        self,
        memory,
        prefill,
        dst_rank,
        decode_tp,
        dst_ptrs,
        item_len,
        src_items,
        dst_items,
        expect_rc=0,
    ):
        def copy_blocks(session_id, blocks):
            for src, dst, length in blocks:
                memory[dst : dst + length] = memory[src : src + length]
            return 0

        prefill.is_hybrid_mla_backend = False
        prefill.enable_deferred_decode_kv_release = False
        # A TP-up send writes out of its gather scratch with the engine itself.
        prefill.engine = engine_writes(copy_blocks)
        peer = attach_mooncake_transport(
            prefill,
            prefill.engine,
            state=prefill.kv_args.state_data_ptrs,
            peer_state=[dst_ptrs],
            sessions=("decode",),
            layout=peer_layout(
                state_item_lens=[[item_len] * len(dst_ptrs)],
                state_dim_per_tensor=[[]],
                state_layer_ids=[[]],
                attn_tp_size=decode_tp,
                tp_rank=dst_rank,
            ),
        )["decode"]
        req = SimpleNamespace(
            room=7, mooncake_session_id="decode", dst_state_indices=[dst_items]
        )
        with concurrent.futures.ThreadPoolExecutor(1) as executor:
            rc = prefill.maybe_send_extra(
                req, [np.array(src_items, dtype=np.int32)], executor, peer
            )
        self.assertEqual(rc, expect_rc)

    def _send_nixl(
        self,
        memory,
        prefill,
        dst_rank,
        decode_tp,
        dst_ptrs,
        item_len,
        src_items,
        dst_items,
    ):
        attach_nixl_transport(
            prefill,
            _MemcpyNixlAgent(memory),
            state=prefill.kv_args.state_data_ptrs,
            peers=("decode",),
            peer_state=[dst_ptrs],
            peer_layout=nixl_peer_layout(
                attn_tp_size=decode_tp,
                tp_rank=dst_rank,
                state_item_lens=[[item_len] * len(dst_ptrs)],
                state_dim_per_tensor=[[]],
                state_layer_ids=[[]],
            ),
        )
        prefill.enable_kv_packing = False
        prefill._prepared_state_plans = weakref.WeakKeyDictionary()
        prefill.maybe_send_extra(
            prefill._peers["decode"],
            [np.array(src_items, dtype=np.int32)],
            [dst_items],
        )

    def _prefill_manager(
        self,
        *,
        backend,
        src_rank,
        prefill_tp,
        total_heads,
        src_ptrs,
        item_len,
        state_type=StateType.SWA,
    ):
        prefill = object.__new__(backend)
        prefill.attn_tp_size = prefill_tp
        prefill.is_mla_backend = False
        prefill.pp_size = 1
        prefill.kv_args = SimpleNamespace(
            engine_rank=src_rank,
            gpu_id=0,
            page_size=self.PAGE_SIZE,
            total_kv_head_num=total_heads,
            prefill_start_layer=0,
            state_types=[state_type],
            state_data_ptrs=[src_ptrs],
            state_item_lens=[[item_len] * len(src_ptrs)],
            state_dim_per_tensor=[[]],
            state_layer_ids=[[]],
            swa_kv_cache_layout="nhd",
        )
        if state_type == StateType.DRAFT_RING:
            # Differs from the draft's, so slicing the ring by the target's heads fails.
            prefill.kv_args.total_kv_head_num = 2 * total_heads
            prefill.kv_args.draft_kv_ring_paged = True
            prefill.kv_args.draft_kv_ring_head_num = total_heads // prefill_tp
        prefill._gathers_tp_up_state = True
        prefill._tp_up_direct_write = False
        prefill._tp_up_scratch = None
        return prefill

    def _pool_shape(self, tp_size, total_heads, tokens_per_item=PAGE_SIZE):
        # [rank, entry, page or ring row, token, local head, byte]
        heads = len(self._rank_heads(rank=0, tp_size=tp_size, total_heads=total_heads))
        return (
            tp_size,
            self.NUM_ENTRIES,
            self.NUM_PAGES,
            tokens_per_item,
            heads,
            self.HEAD_BYTES,
        )

    def _check_transfer(
        self,
        backend,
        send,
        prefill_tp,
        decode_tp,
        total_heads,
        state_type=StateType.SWA,
    ):
        if state_type == StateType.DRAFT_RING:
            src_items, dst_items, tokens_per_item = (
                self.SRC_RING_ROWS,
                self.DST_RING_ROWS,
                1,
            )
            sent = [i for i, rows in enumerate(zip(src_items, dst_items)) if all(rows)]
        else:
            src_items, dst_items = self.SRC_PAGES, self.DST_PAGES
            tokens_per_item = self.PAGE_SIZE
            sent = list(range(len(src_items)))
        rng = np.random.default_rng(0)
        window_shape = (self.NUM_ENTRIES, len(src_items), tokens_per_item)
        window = rng.integers(
            0, 256, window_shape + (total_heads, self.HEAD_BYTES), dtype=np.uint8
        )
        src_shape = self._pool_shape(
            tp_size=prefill_tp, total_heads=total_heads, tokens_per_item=tokens_per_item
        )
        dst_shape = self._pool_shape(
            tp_size=decode_tp, total_heads=total_heads, tokens_per_item=tokens_per_item
        )
        src_bytes = int(np.prod(src_shape))
        dst_bytes = int(np.prod(dst_shape))
        # Prefill pages outside the window hold bytes a wrong page stride copies,
        # and decode rows a transfer must not write hold bytes it would overwrite.
        memory = np.concatenate(
            [
                rng.integers(0, 256, src_bytes + dst_bytes, dtype=np.uint8),
                np.zeros(self.SCRATCH_BYTES, dtype=np.uint8),
            ]
        )
        src_pools = memory[:src_bytes].reshape(src_shape)
        dst_pools = memory[src_bytes : src_bytes + dst_bytes].reshape(dst_shape)
        scratch = self._MemoryScratch(memory, src_bytes + dst_bytes, self.SCRATCH_BYTES)
        expected = dst_pools.copy()
        for rank in range(prefill_tp):
            heads = self._rank_heads(
                rank=rank, tp_size=prefill_tp, total_heads=total_heads
            )
            src_pools[rank][:, src_items] = window[..., heads, :]
        for rank in range(decode_tp):
            heads = self._rank_heads(
                rank=rank, tp_size=decode_tp, total_heads=total_heads
            )
            expected[rank][:, [dst_items[i] for i in sent]] = window[:, sent][
                ..., heads, :
            ]

        src_item_len = int(np.prod(src_shape[3:]))
        dst_item_len = int(np.prod(dst_shape[3:]))
        for dst_rank in range(decode_tp):
            dst_ptrs = [
                src_bytes
                + (dst_rank * self.NUM_ENTRIES + e) * self.NUM_PAGES * dst_item_len
                for e in range(self.NUM_ENTRIES)
            ]
            for src_rank in self._source_ranks(
                prefill_tp=prefill_tp, decode_tp=decode_tp, dst_rank=dst_rank
            ):
                src_ptrs = [
                    (src_rank * self.NUM_ENTRIES + e) * self.NUM_PAGES * src_item_len
                    for e in range(self.NUM_ENTRIES)
                ]
                prefill = self._prefill_manager(
                    backend=backend,
                    src_rank=src_rank,
                    prefill_tp=prefill_tp,
                    total_heads=total_heads,
                    src_ptrs=src_ptrs,
                    item_len=src_item_len,
                    state_type=state_type,
                )
                prefill._tp_up_scratch = self._scratch_pool(scratch)
                with patch(
                    "sglang.srt.disaggregation.mooncake.tp_up_gather._launch_gather",
                    self._memory_gather(memory),
                ):
                    send(
                        memory=memory,
                        prefill=prefill,
                        dst_rank=dst_rank,
                        decode_tp=decode_tp,
                        dst_ptrs=dst_ptrs,
                        item_len=dst_item_len,
                        src_items=src_items,
                        dst_items=dst_items,
                    )

        np.testing.assert_array_equal(dst_pools, expected)

    SCRATCH_BYTES = 1 << 12

    class _MemoryScratch:
        """A gather scratch at offset `ptr` of the test's flat memory."""

        def __init__(self, memory, ptr, size):
            self.ptr, self.size = ptr, size
            self.buffer = torch.from_numpy(memory[ptr : ptr + size])
            self.device = torch.device("cpu")
            self.device_module = SimpleNamespace(
                device=lambda device: contextlib.nullcontext(),
                stream=lambda stream: contextlib.nullcontext(),
            )
            self.stream = SimpleNamespace(wait_stream=Mock(), synchronize=Mock())

        def get_ptr(self):
            return self.ptr

        def get_size(self):
            return self.size

        def get_gather_stream(self):
            return self.stream

        def producer_stream(self):
            return None

    @staticmethod
    def _memory_gather(memory):
        """The gather kernel on CPU, reading entries at their offsets in `memory`."""

        def gather(
            entry_ptrs,
            page_indices,
            out,
            *,
            num_tokens,
            stride_pool_token,
            head_offset,
            per_entry_elems,
            elems_per_token,
            page_size,
            **kwargs,
        ):
            lane = out.element_size()
            dst = out.view(torch.uint8).numpy()
            pages = page_indices.tolist()
            token_bytes = elems_per_token * lane
            for e, base in enumerate(entry_ptrs.tolist()):
                for t in range(num_tokens):
                    pool_token = pages[t // page_size] * page_size + t % page_size
                    src = base + (pool_token * stride_pool_token + head_offset) * lane
                    at = (e * per_entry_elems + t * elems_per_token) * lane
                    dst[at : at + token_bytes] = memory[src : src + token_bytes]

        return gather

    @staticmethod
    def _scratch_pool(scratch, engine=None):
        """A scratch pool whose calling thread already holds `scratch`."""
        pool = tp_up_gather.GatherScratchPool(engine=engine, gpu_id=0)
        pool._by_thread[threading.get_ident()] = scratch
        return pool

    def _run_two_rooms_through_worker(
        self,
        first_gather_outcome=None,
        *,
        send_raw_blocks=None,
        scratch=None,
        direct_kv_outcomes=None,
    ):
        """Rooms 41 then 42, one last chunk each with SWA state, to the same TP-up
        decode session through ``transfer_worker``. Without ``send_raw_blocks`` the
        gather is replaced: the first has ``first_gather_outcome`` (an exception
        or an rc), the second succeeds. With it the gather runs on CPU into
        ``scratch``, with no kernel, and writes through ``send_raw_blocks``.
        With ``direct_kv_outcomes`` each room also has one KV page, sent by a
        replaced direct write returning those outcomes in turn."""
        prefill_tp, decode_tp, total_heads = 2, 4, 8
        src_shape = self._pool_shape(tp_size=prefill_tp, total_heads=total_heads)
        dst_shape = self._pool_shape(tp_size=decode_tp, total_heads=total_heads)
        src_item_len = int(np.prod(src_shape[3:]))
        dst_item_len = int(np.prod(dst_shape[3:]))
        src_ptrs = [e * 0x1000 for e in range(self.NUM_ENTRIES)]
        dst_ptrs = [0x100000 + e * 0x1000 for e in range(self.NUM_ENTRIES)]
        prefill = self._prefill_manager(
            backend=MooncakeKVManager,
            src_rank=0,
            prefill_tp=prefill_tp,
            total_heads=total_heads,
            src_ptrs=src_ptrs,
            item_len=src_item_len,
        )
        prefill.attn_tp_rank = 0
        prefill.attn_cp_size, prefill.attn_cp_rank = 1, 0
        prefill.pp_rank = 0
        prefill.state_tp_size = prefill_tp
        prefill.is_hybrid_mla_backend = False
        prefill.kv_shard_state_peer_only = False
        prefill.aux_writer_tp = None  # no aux writes: the state send is under test
        prefill.customized_info_enabled = False
        prefill.exchange_aux_item_lens = False
        prefill._deferred_ack_poisoned_rooms = set()
        direct_kv = direct_kv_outcomes is not None
        prefill.kv_args.kv_data_ptrs = [0x8000] if direct_kv else []
        prefill.kv_args.main_kv_page_row = False
        prefill._tp_up_direct_write = direct_kv
        prefill.enable_deferred_decode_kv_release = False
        prefill.enable_trace = prefill.enable_staging = False
        prefill.bootstrap_port = 1234
        prefill.session_lock = threading.Lock()
        prefill.failure_lock = threading.Lock()
        prefill.failed_peers = set()
        prefill.peer_failures = defaultdict(int)
        prefill.failed_peer_probes = {}
        prefill.fan_in_rejections = {}
        prefill.failure_records = {}
        prefill._deferred_ack_targets = {}
        prefill._staging_outstanding = defaultdict(int)
        peer = attach_mooncake_transport(
            prefill,
            engine_writes(Mock(return_value=0)),
            state=prefill.kv_args.state_data_ptrs,
            peer_kv=[0x9000],
            peer_aux=[0x6000],
            peer_state=[dst_ptrs],
            sessions=("decode",),
            layout=peer_layout(
                tp_rank=0,
                attn_tp_size=decode_tp,
                kv_item_len=0x100,
                state_item_lens=[[dst_item_len] * len(dst_ptrs)],
                state_dim_per_tensor=[[]],
                state_layer_ids=[[]],
            ),
        )["decode"]
        rooms = (41, 42)
        prefill.request_status = {room: KVPoll.Transferring for room in rooms}
        prefill.req_to_decode_prefix_len = {room: 0 for room in rooms}
        prefill.transfer_infos = {
            room: {
                peer: TransferInfo(
                    room=room,
                    endpoint="127.0.0.1",
                    dst_port=1000,
                    mooncake_session_id="decode",
                    dst_kv_indices=np.array([7] if direct_kv else [], dtype=np.int32),
                    dst_aux_index=5,
                    dst_state_indices=[self.DST_PAGES],
                    required_dst_info_num=1,
                    is_dummy=False,
                )
            }
            for room in rooms
        }
        queue = FastQueue()
        for room in rooms:
            queue.put(
                TransferKVChunk(
                    room=room,
                    prefill_kv_indices=np.array(
                        [3] if direct_kv else [], dtype=np.int32
                    ),
                    index_slice=slice(0, 1 if direct_kv else 0),
                    is_last_chunk=True,
                    prefill_aux_index=2,
                    state_indices=[np.array(self.SRC_PAGES, dtype=np.int32)],
                )
            )
        queue.put(None)
        prefill._send_multipart_locked = Mock()
        prefill.send_kv_status_message = Mock(wraps=prefill.send_kv_status_message)
        with contextlib.ExitStack() as stack:
            gather = None
            if direct_kv:
                gather = stack.enter_context(
                    patch.object(
                        MooncakeKVManager,
                        "_send_kv_head_slices_direct",
                        side_effect=direct_kv_outcomes,
                    )
                )
                stack.enter_context(
                    patch.object(
                        MooncakeKVManager, "_send_state_head_slices", return_value=0
                    )
                )
            elif send_raw_blocks is None:
                gather = stack.enter_context(
                    patch.object(
                        MooncakeKVManager,
                        "_send_state_head_slices",
                        side_effect=[first_gather_outcome, 0],
                    )
                )
            else:
                prefill._send_raw_blocks = send_raw_blocks
                prefill._tp_up_scratch = self._scratch_pool(scratch)
                stack.enter_context(
                    patch(
                        "sglang.srt.disaggregation.mooncake.tp_up_gather._launch_gather",
                        Mock(),
                    )
                )
            stack.enter_context(
                get_context().override_server_args(
                    enable_cp_tp_group_sharing=False, enable_unified_memory=False
                )
            )
            stack.enter_context(
                patch.object(
                    envs.SGLANG_MOONCAKE_SEND_AUX_TCP, "get", return_value=False
                )
            )
            prefill.transfer_worker(queue, executor=None)
        return prefill, gather

    def _assert_status_messages(self, prefill, expected):
        self.assertEqual(
            [
                (c.kwargs["bootstrap_room"], c.kwargs["status"])
                for c in prefill.send_kv_status_message.call_args_list
            ],
            expected,
        )
        self.assertEqual(prefill._send_multipart_locked.call_count, len(expected))

    def test_a_local_tp_up_gather_error_fails_its_room_not_the_session(self):
        prefill, gather = self._run_two_rooms_through_worker(
            RuntimeError("TP-up gather: non-uniform swa item lens")
        )
        peer = prefill._peers["decode"]
        self.assertEqual(
            [c.kwargs["remote"] for c in gather.call_args_list],
            [peer.remote, peer.remote],
        )
        # Room 41 failed, decode was told, and the worker tore the room down.
        self.assertEqual(prefill.request_status[41], KVPoll.Failed)
        self.assertIn(
            "Failed to send state components of 41", prefill.failure_records[41]
        )
        self.assertNotIn(41, prefill.transfer_infos)
        self.assertNotIn(41, prefill._staging_outstanding)
        # Room 42 on the same session still succeeds: the session is not blacklisted.
        self.assertEqual(prefill.request_status[42], KVPoll.Success)
        self.assertNotIn(42, prefill.failure_records)
        self.assertNotIn(42, prefill.transfer_infos)
        self.assertEqual(prefill.failed_peers, set())
        self.assertNotIn(peer, prefill.peer_failures)
        # One status message per room: Failed for 41, Success for 42.
        self._assert_status_messages(
            prefill, [(41, KVPoll.Failed), (42, KVPoll.Success)]
        )

    def test_a_tp_up_gather_transport_failure_still_blacklists_the_session(self):
        prefill, gather = self._run_two_rooms_through_worker(-1)
        # The transport failure blacklists the session, so room 42 fails without
        # a second gather.
        gather.assert_called_once()
        self.assertEqual(prefill.failed_peers, {prefill._peers["decode"]})
        self.assertEqual(prefill.request_status[41], KVPoll.Failed)
        self.assertEqual(prefill.request_status[42], KVPoll.Failed)
        self.assertIn("not alive", prefill.failure_records[42])

    def test_a_local_direct_kv_write_error_fails_its_room_not_the_session(self):
        for outcome, blacklisted in (
            (tp_up_gather.StateSendFailure.REQUEST_LOCAL, False),
            (-1, True),
        ):
            with self.subTest(outcome=outcome):
                prefill, direct = self._run_two_rooms_through_worker(
                    direct_kv_outcomes=[outcome, 0]
                )
                self.assertEqual(prefill.request_status[41], KVPoll.Failed)
                self.assertIn(
                    "Failed to send kv chunk of 41", prefill.failure_records[41]
                )
                peer = prefill._peers["decode"]
                if blacklisted:
                    direct.assert_called_once()
                    self.assertEqual(prefill.failed_peers, {peer})
                    self.assertEqual(prefill.request_status[42], KVPoll.Failed)
                else:
                    self.assertEqual(direct.call_count, 2)
                    self.assertEqual(prefill.failed_peers, set())
                    self.assertNotIn(peer, prefill.peer_failures)
                    self._assert_status_messages(
                        prefill, [(41, KVPoll.Failed), (42, KVPoll.Success)]
                    )

    def test_an_unsupported_direct_kv_layout_falls_back_to_the_per_token_path(self):
        with patch.object(
            MooncakeKVManager, "send_kvcache_slice", return_value=0
        ) as per_token:
            prefill, direct = self._run_two_rooms_through_worker(
                direct_kv_outcomes=[None, None]
            )
        self.assertEqual(
            [prefill.request_status[room] for room in (41, 42)],
            [KVPoll.Success, KVPoll.Success],
        )
        self.assertEqual(direct.call_count, 2)
        self.assertEqual(per_token.call_count, 2)
        self._assert_status_messages(
            prefill, [(41, KVPoll.Success), (42, KVPoll.Success)]
        )

    def test_a_cuda_fault_in_tp_up_gather_reaches_the_worker_handler(self):
        with self.assertRaisesRegex(RuntimeError, "Transfer thread failed"):
            self._run_two_rooms_through_worker(
                RuntimeError("CUDA error: an illegal memory access was encountered")
            )

    def test_a_recoverable_cuda_launch_error_fails_only_its_room(self):
        prefill, gather = self._run_two_rooms_through_worker(
            RuntimeError("Triton Error [CUDA]: invalid argument")
        )
        self.assertEqual(gather.call_count, 2)
        self.assertEqual(prefill.failed_peers, set())
        self._assert_status_messages(
            prefill, [(41, KVPoll.Failed), (42, KVPoll.Success)]
        )

    def test_only_sticky_cuda_faults_are_fatal(self):
        accel = torch.AcceleratorError
        cases = [
            (
                RuntimeError("CUDA error: an illegal memory access was encountered"),
                True,
            ),
            (RuntimeError("CUDA error: device-side assert triggered"), True),
            (RuntimeError("CUDA error: unspecified launch failure"), True),
            (RuntimeError("CUDA error: misaligned address"), True),
            (RuntimeError("Triton Error [CUDA]: invalid argument"), False),
            (RuntimeError("CUDA error: invalid argument"), False),
            (torch.cuda.OutOfMemoryError("CUDA out of memory"), False),
            (RuntimeError("TP-up gather: non-uniform swa item lens"), False),
            (accel("CUDA error: an illegal instruction was encountered"), True),
            (accel("CUDA error: invalid argument"), False),
            (accel("CUDA error: too many resources requested for launch"), False),
            (accel("CUDA error: unknown error"), True),
        ]
        for exc, fatal in cases:
            with self.subTest(exc=str(exc)):
                self.assertEqual(tp_up_gather.is_cuda_fatal(exc), fatal)

    def test_a_real_tp_up_gather_send_failure_blacklists_and_retires_scratch(self):
        for outcome in (RuntimeError("open peer segment failed"), -1):
            with self.subTest(outcome=outcome):
                scratch = self._MemoryScratch(
                    np.zeros(0x10000, dtype=np.uint8), 0, 0x10000
                )
                retired = []
                with patch.object(tp_up_gather, "_PINNED_SCRATCH", retired):
                    send_raw_blocks = Mock(
                        side_effect=(
                            outcome if isinstance(outcome, Exception) else None
                        ),
                        return_value=outcome,
                    )
                    prefill, _ = self._run_two_rooms_through_worker(
                        send_raw_blocks=send_raw_blocks, scratch=scratch
                    )
                # The real gather sent out of the scratch to the session.
                send_raw_blocks.assert_called_once()
                session, blocks = send_raw_blocks.call_args.args
                self.assertEqual(session, "decode")
                self.assertTrue(blocks)
                self.assertTrue(
                    all(
                        0 <= src - scratch.get_ptr() < scratch.get_size()
                        for src, _, _ in blocks
                    )
                )
                # A send failure, raised or returned, is a transport failure.
                self.assertEqual(prefill.failed_peers, {prefill._peers["decode"]})
                self.assertIn(
                    "Failed to send state components of 41",
                    prefill.failure_records[41],
                )
                self.assertIn("not alive", prefill.failure_records[42])
                self._assert_status_messages(
                    prefill, [(41, KVPoll.Failed), (42, KVPoll.Failed)]
                )
                # The scratch it may still be reading left the cache for good.
                self.assertEqual(prefill._tp_up_scratch._by_thread, {})
                self.assertEqual(retired, [scratch])

    def test_a_real_tp_up_gather_success_keeps_its_scratch(self):
        scratch = self._MemoryScratch(np.zeros(0x10000, dtype=np.uint8), 0, 0x10000)
        retired = []
        with patch.object(tp_up_gather, "_PINNED_SCRATCH", retired):
            prefill, _ = self._run_two_rooms_through_worker(
                send_raw_blocks=Mock(return_value=0), scratch=scratch
            )
        self.assertEqual(prefill._send_raw_blocks.call_count, 2)
        self.assertEqual(prefill.failed_peers, set())
        self._assert_status_messages(
            prefill, [(41, KVPoll.Success), (42, KVPoll.Success)]
        )
        self.assertIs(prefill._tp_up_scratch._by_thread[threading.get_ident()], scratch)
        self.assertEqual(retired, [])

    @staticmethod
    def _allocations(memory, ptrs, size):
        """StagingBuffer stand-ins at `ptrs` of the test's flat memory, in order."""
        scratches = iter(
            TestHeteroTpSwaStateTransfer._MemoryScratch(memory, p, size) for p in ptrs
        )
        return patch(
            "sglang.srt.disaggregation.common.staging_buffer.StagingBuffer",
            side_effect=lambda *a, **k: next(scratches),
        )

    def test_scratch_lifecycle_never_frees_a_registered_range(self):
        # Both allocators: cudaMalloc (RDMA) and a custom NVLink memory pool.
        for mem_pool in (None, object()):
            with self.subTest(custom_mem_pool=mem_pool is not None):
                tid = threading.get_ident()
                memory = np.zeros(0x10000, dtype=np.uint8)
                engine = SimpleNamespace(
                    batch_deregister=Mock(return_value=0),
                    # Two allocations overlap a stale region before one registers.
                    try_register=Mock(side_effect=[True, False, False, True, True]),
                )
                pool = tp_up_gather.GatherScratchPool(engine=engine, gpu_id=0)
                pinned = []
                ptrs = [0x1000, 0x2000, 0x3000, 0x4000, 0x5000]
                with (
                    patch(
                        "sglang.srt.disaggregation.common.staging_handler."
                        "_get_custom_mem_pool",
                        return_value=(mem_pool, None),
                    ),
                    self._allocations(memory, ptrs, 64),
                    patch.object(tp_up_gather, "STATE_SCRATCH_MIN_BYTES", 64),
                    patch.object(tp_up_gather, "_PINNED_SCRATCH", pinned),
                ):
                    first = pool.get(64)
                    # A larger request deregisters the idle scratch before freeing
                    # it, and pins the allocations that overlap a stale region.
                    second = pool.get(64 + 1)
                    engine.batch_deregister.assert_called_once_with([0x1000])
                    self.assertEqual(second.get_ptr(), 0x4000)
                    self.assertEqual([s.get_ptr() for s in pinned], [0x2000, 0x3000])
                    # A failed send pins its scratch: it is never deregistered.
                    self.assertEqual(
                        pool.send("decode", second, [(1, 2, 3)], Mock(return_value=-1)),
                        -1,
                    )
                    self.assertNotIn(tid, pool._by_thread)
                    third = pool.get(64)
                    # Role-switch teardown deregisters only the cached scratch.
                    pool.close()
                deregistered = [
                    ptr
                    for c in engine.batch_deregister.call_args_list
                    for ptr in c.args[0]
                ]
                self.assertEqual(deregistered, [first.get_ptr(), third.get_ptr()])
                self.assertEqual(pool._by_thread, {})
                self.assertEqual(
                    [s.get_ptr() for s in pinned], [0x2000, 0x3000, 0x4000]
                )

    DIRECT_PAGE = 2

    def _direct_kv_prefill(
        self, *, src_rank, prefill_tp, total_heads, src_ptrs, src_item
    ):
        return _DirectKvPrefill(
            src_rank=src_rank,
            prefill_tp=prefill_tp,
            total_heads=total_heads,
            page_size=self.DIRECT_PAGE,
            src_ptrs=src_ptrs,
            src_item=src_item,
        )

    def test_direct_tp_up_kv_write_lands_each_decode_ranks_heads(self):
        page, head_bytes, layers, num_pages = self.DIRECT_PAGE, 8, 2, 6
        src_pages, dst_pages = [4, 1, 5], [2, 3, 0]
        # The last case has fewer KV heads than prefill ranks, and the one before
        # it a decode pool that appends draft K/V entries prefill does not have.
        for prefill_tp, decode_tp, total_heads, dst_draft_layers in (
            (1, 2, 4, 0),
            (2, 4, 8, 0),
            (1, 4, 2, 0),
            (1, 2, 4, 1),
            (4, 8, 2, 0),
        ):
            with self.subTest(
                prefill_tp=prefill_tp,
                decode_tp=decode_tp,
                total_heads=total_heads,
                dst_draft_layers=dst_draft_layers,
            ):
                src_heads = len(self._rank_heads(0, prefill_tp, total_heads))
                dst_heads = len(self._rank_heads(0, decode_tp, total_heads))
                src_item = page * src_heads * head_bytes
                dst_item = page * dst_heads * head_bytes
                entries = 2 * layers
                dst_entries = entries + 2 * dst_draft_layers
                src_bytes = prefill_tp * entries * num_pages * src_item
                dst_bytes = decode_tp * dst_entries * num_pages * dst_item
                rng = np.random.default_rng(1)
                memory = np.concatenate(
                    [
                        rng.integers(0, 256, src_bytes, dtype=np.uint8),
                        np.zeros(dst_bytes + self.SCRATCH_BYTES, dtype=np.uint8),
                    ]
                )
                window = rng.integers(
                    0,
                    256,
                    (entries, len(src_pages), page, total_heads, head_bytes),
                    dtype=np.uint8,
                )
                src_pools = memory[:src_bytes].reshape(
                    prefill_tp, entries, num_pages, page, src_heads, head_bytes
                )
                dst_pools = memory[src_bytes : src_bytes + dst_bytes].reshape(
                    decode_tp, dst_entries, num_pages, page, dst_heads, head_bytes
                )
                for rank in range(prefill_tp):
                    heads = self._rank_heads(rank, prefill_tp, total_heads)
                    src_pools[rank][:, src_pages] = window[..., heads, :]
                # Decode lists [K main, V main, K draft, V draft]; drafts stay empty.
                expected = np.zeros_like(dst_pools)
                for rank in range(decode_tp):
                    heads = self._rank_heads(rank, decode_tp, total_heads)
                    expected[rank][:entries, dst_pages] = window[..., heads, :]
                scratch = self._MemoryScratch(
                    memory, src_bytes + dst_bytes, self.SCRATCH_BYTES
                )

                def copy_blocks(session_id, blocks):
                    for src, dst, length in blocks:
                        memory[dst : dst + length] = memory[src : src + length]
                    return 0

                for dst_rank in range(decode_tp):
                    (src_rank,) = self._source_ranks(prefill_tp, decode_tp, dst_rank)
                    prefill = self._direct_kv_prefill(
                        src_rank=src_rank,
                        prefill_tp=prefill_tp,
                        total_heads=total_heads,
                        src_ptrs=[
                            (src_rank * entries + e) * num_pages * src_item
                            for e in range(entries)
                        ],
                        src_item=src_item,
                    )
                    prefill.engine = engine_writes(copy_blocks)
                    prefill._tp_up_scratch = self._scratch_pool(scratch)
                    peer = _mooncake_peer(
                        kv=[
                            src_bytes
                            + (dst_rank * dst_entries + e) * num_pages * dst_item
                            for e in range(dst_entries)
                        ],
                        kv_item_lens=[dst_item] * dst_entries,
                        kv_item_len=dst_item,
                        attn_tp_size=decode_tp,
                        tp_rank=dst_rank,
                    )
                    with patch(
                        "sglang.srt.disaggregation.mooncake.tp_up_gather._launch_gather",
                        self._memory_gather(memory),
                    ):
                        rc = prefill._send_kv_head_slices_direct(
                            peer, np.array(src_pages), np.array(dst_pages)
                        )
                    self.assertEqual(rc, 0)
                np.testing.assert_array_equal(dst_pools, expected)

    def test_direct_kv_write_skips_a_decode_peer_with_a_staging_buffer(self):
        """Such a decode expects every TP-up room to arrive through staging."""
        prefill = self._direct_kv_prefill(
            src_rank=0, prefill_tp=1, total_heads=4, src_ptrs=[0], src_item=64
        )
        prefill._tp_up_direct_write = True
        prefill._gathers_tp_up_state = True
        prefill.is_mla_backend = prefill.is_hybrid_mla_backend = False
        with get_context().override_server_args(enable_unified_memory=False):
            for size, direct in ((0, True), (1 << 20, False)):
                with self.subTest(staging_total_size=size):
                    peer = _mooncake_peer(attn_tp_size=2, staging_total_size=size)
                    self.assertEqual(prefill._writes_kv_direct_to(peer), direct)

    def test_failed_direct_kv_writes_stop_at_the_pinned_scratch_cap(self):
        """A failed write pins its scratch for the process lifetime;
        once failures pin the cap, later TP-up KV takes the per-token path."""
        prefill = self._direct_kv_prefill(
            src_rank=0, prefill_tp=1, total_heads=4, src_ptrs=[0], src_item=64
        )
        prefill._tp_up_direct_write = True
        prefill._gathers_tp_up_state = True
        prefill.is_mla_backend = prefill.is_hybrid_mla_backend = False
        peer = _mooncake_peer(attn_tp_size=2)
        pool = tp_up_gather.GatherScratchPool(engine=Mock(), gpu_id=0)
        batch = tp_up_gather.DIRECT_KV_BATCH_BYTES
        with (
            get_context().override_server_args(enable_unified_memory=False),
            patch.object(tp_up_gather, "_PINNED_SCRATCH", []),
        ):
            pinned = 0
            while pinned < tp_up_gather.DIRECT_KV_MAX_PINNED_BYTES:
                self.assertTrue(prefill._writes_kv_direct_to(peer))
                scratch = SimpleNamespace(
                    get_ptr=lambda p=pinned: p, get_size=lambda: batch
                )
                self.assertEqual(
                    pool.send("decode", scratch, [(0, 0, 1)], Mock(return_value=-1)),
                    -1,
                )
                pinned += batch
            self.assertFalse(prefill._writes_kv_direct_to(peer))

    def test_direct_tp_up_kv_write_failure_modes(self):
        """An unsupported layout takes the per-token path, a local gather error
        or a page-count mismatch fails only the request, and a sticky CUDA fault
        still propagates."""
        page, entries = self.DIRECT_PAGE, 4
        for name, head_bytes, gather, expected in (
            ("lane-unaligned head", 6, None, None),
            (
                "fewer prefill than decode pages",
                8,
                None,
                tp_up_gather.StateSendFailure.REQUEST_LOCAL,
            ),
            (
                "local error",
                8,
                RuntimeError("TP-up gather: scratch allocation failed"),
                tp_up_gather.StateSendFailure.REQUEST_LOCAL,
            ),
            (
                "sticky CUDA fault",
                8,
                RuntimeError("CUDA error: an illegal memory access was encountered"),
                RuntimeError,
            ),
        ):
            with self.subTest(name):
                prefill = self._direct_kv_prefill(
                    src_rank=0,
                    prefill_tp=1,
                    total_heads=4,
                    src_ptrs=[e * 0x1000 for e in range(entries)],
                    src_item=page * 4 * head_bytes,
                )
                peer = _mooncake_peer(
                    kv=[0x100000 + e * 0x1000 for e in range(entries)],
                    kv_item_lens=[page * 2 * head_bytes] * entries,
                    kv_item_len=page * 2 * head_bytes,
                    attn_tp_size=2,
                    tp_rank=1,
                )
                prefill.engine = engine_writes(Mock(return_value=0))
                prefill._tp_up_scratch = Mock()
                dst_pages = np.array([2, 3] if name.startswith("fewer") else [2])
                with patch.object(
                    tp_up_gather, "send_head_slices", side_effect=gather
                ) as send:
                    if expected is RuntimeError:
                        with self.assertRaisesRegex(RuntimeError, "illegal memory"):
                            prefill._send_kv_head_slices_direct(
                                peer, np.array([1]), dst_pages
                            )
                        continue
                    rc = prefill._send_kv_head_slices_direct(
                        peer, np.array([1]), dst_pages
                    )
                self.assertIs(rc, expected)
                self.assertEqual(send.call_count, 0 if gather is None else 1)

    def test_decode_ranks_receive_their_heads_of_the_window(self):
        for backend, send, topologies in (
            (MooncakeKVManager, self._send_mooncake, self.MOONCAKE_TOPOLOGIES),
            (NixlKVManager, self._send_nixl, self.TOPOLOGIES),
        ):
            for prefill_tp, decode_tp, total_heads in topologies:
                with self.subTest(
                    backend=backend.__name__,
                    prefill_tp=prefill_tp,
                    decode_tp=decode_tp,
                    total_heads=total_heads,
                ):
                    self._check_transfer(
                        backend=backend,
                        send=send,
                        prefill_tp=prefill_tp,
                        decode_tp=decode_tp,
                        total_heads=total_heads,
                    )

    def test_decode_ranks_receive_their_heads_of_the_draft_ring(self):
        for prefill_tp, decode_tp, total_heads in self.RING_TOPOLOGIES:
            with self.subTest(
                prefill_tp=prefill_tp, decode_tp=decode_tp, total_heads=total_heads
            ):
                self._check_transfer(
                    backend=MooncakeKVManager,
                    send=self._send_mooncake,
                    prefill_tp=prefill_tp,
                    decode_tp=decode_tp,
                    total_heads=total_heads,
                    state_type=StateType.DRAFT_RING,
                )

    def test_unsliceable_layouts_are_rejected(self):
        prefill = object.__new__(CommonKVManager)
        prefill.attn_tp_size = 2
        prefill.kv_args = SimpleNamespace(
            engine_rank=0, page_size=2, total_kv_head_num=8, prefill_start_layer=0
        )
        for pp_size, layout, src_item_lens, dst_item_lens, message in (
            # SWA state has no layer ids, so a later PP stage would land on the
            # decode peer's first SWA layers.
            (2, "nhd", [16, 16], [8, 8], "pipeline parallelism"),
            (1, "nhd", [64], [32], "per-layer K/V"),
            # One SWA head per rank on both sides, against 8 total KV heads.
            (1, "nhd", [8, 8], [8, 8], "do not split"),
            # Item lengths that are valid NHD, so only the layout can reject.
            (1, "vectorized_5d", [16, 16], [8, 8], "NHD KV cache layout"),
        ):
            prefill.pp_size = pp_size
            prefill.kv_args.swa_kv_cache_layout = layout
            with self.subTest(message=message):
                with self.assertRaisesRegex(RuntimeError, message):
                    prefill._get_mha_head_slice_blocks(
                        src_ptrs=[0x1000 * i for i in range(len(src_item_lens))],
                        src_item_lens=src_item_lens,
                        dst_ptrs=[0x9000 * i for i in range(len(dst_item_lens))],
                        dst_item_lens=dst_item_lens,
                        src_page_indices=np.array([1]),
                        dst_page_indices=np.array([2]),
                        dst_attn_tp_size=4,
                        dst_tp_rank=0,
                    )


class TestMooncakeTransferInfoIsDummy(unittest.TestCase):
    """Truth table for mooncake's payload-inferred is_dummy, with frames built
    as KVSender sends them: kv and aux are empty iff dummy, state indices are
    gated on dummy, decode_prefix_len and required_dst_info_num are sent
    unconditionally."""

    def _frames(self, kv, aux, state, prefix):
        return [
            b"7",
            b"127.0.0.1",
            b"1234",
            b"session",
            kv,
            aux,
            state,
            b"1",
            prefix,
            b"",
        ]

    def test_dummy_parses_dummy_and_clears_payload_fields(self):
        info = mooncake_legacy.parse_transfer(self._frames(b"", b"", b"", b"0"))

        self.assertTrue(info.is_dummy)
        self.assertEqual(info.dst_kv_indices.size, 0)
        self.assertIsNone(info.dst_aux_index)
        self.assertEqual(info.dst_state_indices, [])


class TestGroupConcurrentContiguous(unittest.TestCase):
    @staticmethod
    def _arr(values):
        return np.array(values, dtype=np.int32)

    def test_mismatched_nonempty_lengths_raise(self):
        with self.assertRaises(ValueError):
            group_concurrent_contiguous(self._arr([1, 2, 3]), self._arr([1, 2]))
        with self.assertRaises(ValueError):
            contiguous_runs(self._arr([1, 2, 3]), self._arr([1, 2]))

    def test_array_runs_are_the_list_groups(self):
        rng = np.random.default_rng(0)
        cases = [
            ([], []),
            ([], [1, 2]),
            ([3, 4], []),
            ([4], [9]),
            ([4, 5, 6], [9, 10, 11]),
            ([4, 5, 6], [9, 3, 4]),
            ([7, 3, 4, 5], [1, 2, 3, 4]),
        ]
        for _ in range(200):
            n = int(rng.integers(1, 64))
            src = np.sort(rng.choice(512, n, replace=False))
            dst = np.arange(n) + int(rng.integers(0, 64))
            if rng.random() < 0.5:
                dst = rng.permutation(512)[:n]
            cases.append((src.tolist(), dst.tolist()))
        for src, dst in cases:
            src_starts, dst_starts, lengths = contiguous_runs(
                self._arr(src), self._arr(dst)
            )
            src_groups, dst_groups = group_concurrent_contiguous(
                self._arr(src), self._arr(dst)
            )
            self.assertEqual(src_starts.tolist(), [g[0] for g in src_groups])
            self.assertEqual(dst_starts.tolist(), [g[0] for g in dst_groups])
            self.assertEqual(lengths.tolist(), [len(g) for g in src_groups])


class TestStagingWatermark(unittest.TestCase):
    @patch("sglang.srt.disaggregation.common.staging_buffer.StagingBuffer")
    def test_empty_ring_restarts_at_zero(self, staging_buffer):
        staging_buffer.return_value.data_ptr = 0
        allocator = StagingAllocator(100, "cpu", 0)
        alloc_id, _, _ = allocator.assign(60)

        allocator.free(alloc_id)

        self.assertEqual(allocator.get_watermark(), (1, 0))
        self.assertEqual(allocator.assign(70)[1:], (0, 1))


class TestStagingScatterLifecycle(CustomTestCase):
    @patch("sglang.srt.disaggregation.common.staging_handler.create_device_event")
    def test_late_staging_req_after_scatter_does_not_reallocate(self, _make_event):
        """A STAGING_REQ that arrives after its chunk scattered must not allocate."""
        room = 7
        receiver = SimpleNamespace(
            chunk_staging_infos=[(5, 4096, 0, 8192, 3)],
            _connect_to_bootstrap_server=Mock(),
        )
        handler = object.__new__(DecodeStagingHandler)
        handler.staging_allocator = SimpleNamespace(_scatter_stream=Mock())
        handler.device = torch.device("cpu")
        handler.tp_rank = 0
        handler._room_to_decode_req = {room: SimpleNamespace(_chunk_events=[])}
        handler._room_to_receiver = {room: receiver}
        handler._staging_lifecycle = threading.Condition()
        handler._room_tokens = {room: object()}
        handler._inflight_submits = {}
        handler._claimed_chunks = set()
        handler._defer_scatter = False
        handler._pending_scatters = deque()
        handler._scatter_region = Mock(return_value=True)
        self.assertTrue(handler.submit_chunk_scatter(room, 0, 0, 3))

        allocator = SimpleNamespace(assign=Mock(return_value=(6, 0, 1)))
        kv_args = SimpleNamespace(
            page_size=64, kv_item_lens=[4096, 4096], total_kv_head_num=4, engine_rank=0
        )
        handle_staging_req(
            StagingReq(room=room, chunk_idx=0, num_pages=3, session_id="peer"),
            allocator,
            kv_args,
            attn_tp_size=2,
            prefill_attn_tp_size=4,
            room_receivers={room: receiver},
            room_bootstrap={room: [{"pp_rank": 0}]},
        )

        allocator.assign.assert_not_called()
        self.assertFalse(any(info[0] >= 0 for info in receiver.chunk_staging_infos))

    @patch("sglang.srt.disaggregation.common.staging_handler.create_device_event")
    def test_unregister_waits_for_submit_to_publish_its_event(self, make_event):
        """Room teardown must not release a slot before its scatter is enqueued."""
        room = 7
        alloc_id = 5
        receiver = SimpleNamespace(chunk_staging_infos=[(alloc_id, 4096, 0, 8192, 3)])
        decode_req = SimpleNamespace(_chunk_events=[])
        context = SimpleNamespace(
            room_receivers={room: receiver}, room_bootstrap={room: object()}
        )
        handler = object.__new__(DecodeStagingHandler)
        handler.kv_manager = SimpleNamespace(_staging_ctx=context)
        handler.staging_allocator = SimpleNamespace(_scatter_stream=Mock())
        handler.device = torch.device("cpu")
        handler.tp_rank = 0
        handler._room_to_decode_req = {room: decode_req}
        handler._room_to_receiver = {room: receiver}
        handler._writer_counts = {room: {}}
        handler._staging_lifecycle = threading.Condition()
        token = object()
        handler._room_tokens = {room: token}
        handler._inflight_submits = {}
        handler._claimed_chunks = set()
        handler._closing_rooms = set()
        handler._defer_scatter = False
        handler._pending_scatters = deque()
        handler._free_and_send_watermark = Mock()

        scatter_started = threading.Event()
        finish_scatter = threading.Event()
        unregister_waiting = threading.Event()
        original_wait = handler._staging_lifecycle.wait

        def observed_wait():
            unregister_waiting.set()
            return original_wait()

        def scatter_region(*_args):
            scatter_started.set()
            finish_scatter.wait()
            return True

        handler._staging_lifecycle.wait = observed_wait
        handler._scatter_region = scatter_region
        event = make_event.return_value

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            submit = pool.submit(handler.submit_chunk_scatter, room, 0, 11, 3)
            try:
                self.assertTrue(scatter_started.wait(timeout=1))
                unregister = pool.submit(handler.unregister_decode_req, room)
                self.assertTrue(unregister_waiting.wait(timeout=1))
                self.assertFalse(unregister.done())
                handler._free_and_send_watermark.assert_not_called()
            finally:
                finish_scatter.set()

            self.assertTrue(submit.result(timeout=1))
            unregister.result(timeout=1)

        event.record.assert_called_once_with(handler.staging_allocator._scatter_stream)
        handler._free_and_send_watermark.assert_called_once_with(alloc_id, decode_req)
        self.assertNotIn(room, context.room_receivers)
        self.assertNotIn(room, context.room_bootstrap)

    def make_deferred_handler(self):
        room = 7
        receiver = SimpleNamespace(chunk_staging_infos=[(5, 4096, 0, 8192, 3)])
        request = SimpleNamespace(_chunk_events=[], _staging_all_success=False)
        handler = object.__new__(DecodeStagingHandler)
        handler.device = torch.device("cpu")
        handler.tp_rank = 0
        handler.staging_allocator = SimpleNamespace(_scatter_stream=Mock())
        handler.kv_manager = SimpleNamespace(
            _staging_ctx=SimpleNamespace(
                room_receivers={room: receiver}, room_bootstrap={room: object()}
            )
        )
        handler._staging_lifecycle = threading.Condition()
        handler._room_to_decode_req = {room: request}
        handler._room_to_receiver = {room: receiver}
        handler._room_tokens = {room: object()}
        handler._writer_counts = {}
        handler._inflight_submits = {}
        handler._claimed_chunks = set()
        handler._closing_rooms = set()
        handler._defer_scatter = True
        handler._pending_scatters = deque()
        handler._scatter_region = Mock(return_value=True)
        handler._free_and_send_watermark = Mock()
        handler.num_writers_for = Mock(return_value=2)
        return handler, request, receiver

    @patch("sglang.srt.disaggregation.common.staging_handler.create_device_event")
    def test_deferred_fanin_uses_forward_stream_and_waits_before_free(self, make_event):
        handler, request, receiver = self.make_deferred_handler()
        self.assertFalse(handler.handle_chunk_arrived(7, 0, 0, 3, "writer-0"))
        self.assertTrue(handler.handle_chunk_arrived(7, 0, 0, 3, "writer-1"))
        handler._scatter_region.assert_not_called()
        stream = Mock()
        handler.flush_pending_scatters(stream)
        handler._scatter_region.assert_called_once_with(
            4096, 0, 3, request, receiver, stream
        )
        event = make_event.return_value
        event.record.assert_called_once_with(stream)
        self.assertEqual(
            receiver.chunk_staging_infos[0][1], StagingAllocator.CHUNK_SCATTERED
        )
        event.query.return_value = False
        handler.advance_scatter(request)
        handler._free_and_send_watermark.assert_not_called()
        order = Mock()
        order.attach_mock(event.synchronize, "wait")
        order.attach_mock(handler._free_and_send_watermark, "free")
        handler.release_room(7, request, receiver)
        self.assertEqual(order.mock_calls, [call.wait(), call.free(5, request)])


class TestMooncakeHiSparseSpecIndices(CustomTestCase):
    def test_draft_buffers_use_logical_device_indices(self):
        """A local target layer count must not turn remote target KV into draft KV."""
        for pp_size, stage_start in ((1, 0), (2, 0), (2, 2)):
            with self.subTest(pp_size=pp_size, stage_start=stage_start):
                manager = object.__new__(MooncakeKVManager)
                manager.kv_args = SimpleNamespace(
                    mla_compression_ratios=None,
                    prefill_start_layer=stage_start,
                    prefill_end_layer=stage_start + 2,
                    kv_data_ptrs=[1000, 2000, 3000],
                    kv_item_lens=[100, 100, 100],
                    kv_layer_ids=[],
                    num_draft_entries=1,
                )
                manager.is_mla_backend = True
                manager.is_hybrid_mla_backend = False
                manager.enable_custom_mem_pool = False
                manager.max_transfer_batch_indices = 0
                manager.pp_size = pp_size
                writes = Mock(return_value=0)
                dst_ptrs = (
                    [10000, 20000, 50000]
                    if pp_size == 1
                    else [10000, 20000, 30000, 40000, 50000]
                )
                peers = attach_mooncake_transport(
                    manager,
                    engine_writes(writes),
                    kv=[1000, 2000, 3000],
                    peer_kv=dst_ptrs,
                )
                with patch(
                    "sglang.srt.disaggregation.mooncake.conn.get_memory",
                    return_value=SimpleNamespace(enable_unified_memory=False),
                ):
                    status = manager.send_kvcache(
                        peer=peers["session"],
                        prefill_kv_indices=np.array([1, 2], dtype=np.int32),
                        dst_kv_indices=np.array([7, 8], dtype=np.int32),
                        dst_device_kv_indices=np.array([21, 22], dtype=np.int32),
                        executor=None,
                    )

                self.assertEqual(status, 0)
                blocks = writes.call_args.args[1]
                self.assertEqual(
                    blocks,
                    [
                        (1100, dst_ptrs[stage_start] + 700, 200),
                        (2100, dst_ptrs[stage_start + 1] + 700, 200),
                        (3100, dst_ptrs[-1] + 2100, 200),
                    ],
                )

    def _non_last_stage_manager(self):
        manager = object.__new__(MooncakeKVManager)
        manager.kv_args = SimpleNamespace(
            mla_compression_ratios=None,
            prefill_start_layer=0,
            prefill_end_layer=2,
            kv_data_ptrs=[1000, 2000],
            kv_item_lens=[100, 100],
            kv_layer_ids=[],
            num_draft_entries=0,
        )
        manager.is_mla_backend = True
        manager.is_hybrid_mla_backend = False
        manager.enable_custom_mem_pool = False
        manager.max_transfer_batch_indices = 0
        manager.pp_size = 2
        return manager

    def test_non_last_pp_stage_takes_boundary_from_destination(self):
        """A PP stage with no draft runner must use the receiver's boundary.

        Only the last prefill PP stage owns a draft runner, so a non-last
        stage registers num_draft_entries=0 while the destination's
        registration still appends draft buffers.
        """
        manager = self._non_last_stage_manager()
        writes = Mock(return_value=0)
        # Decode registered 4 target entries plus 1 draft entry.
        dst_ptrs = [10000, 20000, 30000, 40000, 50000]
        peers = attach_mooncake_transport(
            manager,
            engine_writes(writes),
            kv=[1000, 2000],
            peer_kv=dst_ptrs,
            layout=peer_layout(num_draft_entries=1),
        )
        with patch(
            "sglang.srt.disaggregation.mooncake.conn.get_memory",
            return_value=SimpleNamespace(enable_unified_memory=False),
        ):
            status = manager.send_kvcache(
                peer=peers["session"],
                prefill_kv_indices=np.array([1, 2], dtype=np.int32),
                dst_kv_indices=np.array([7, 8], dtype=np.int32),
                dst_device_kv_indices=np.array([21, 22], dtype=np.int32),
                executor=None,
            )

        self.assertEqual(status, 0)
        blocks = writes.call_args.args[1]
        self.assertEqual(
            blocks,
            [
                (1100, 10000 + 700, 200),
                (2100, 20000 + 700, 200),
            ],
        )

    def test_non_last_pp_stage_without_peer_count_still_rejected(self):
        """A pre-field peer leaves the boundary unknown; keep the loud error."""
        manager = self._non_last_stage_manager()
        with patch(
            "sglang.srt.disaggregation.mooncake.conn.get_memory",
            return_value=SimpleNamespace(enable_unified_memory=False),
        ):
            with self.assertRaisesRegex(ValueError, "device-only"):
                manager.send_kvcache(
                    peer=_mooncake_peer(
                        "session", kv=[10000, 20000, 30000, 40000, 50000]
                    ),
                    prefill_kv_indices=np.array([1, 2], dtype=np.int32),
                    dst_kv_indices=np.array([7, 8], dtype=np.int32),
                    dst_device_kv_indices=np.array([21, 22], dtype=np.int32),
                    executor=None,
                )


class TestMooncakeRegistrationDraftCount(CustomTestCase):
    """The decode's registration carries its draft-entry count so a PP>1
    prefill stage without a draft runner can locate the device-only suffix."""

    def _manager(self, num_draft_entries):
        manager = object.__new__(MooncakeKVManager)
        manager.kv_args = SimpleNamespace(
            kv_data_ptrs=[0x1000, 0x2000],
            aux_data_ptrs=[0x3000],
            aux_item_lens=[],
            state_data_ptrs=[[0x4000]],
            state_item_lens=[[8]],
            state_dim_per_tensor=[[1]],
            state_layer_ids=[[0]],
            kv_layer_ids=[0, 1],
            engine_rank=0,
            kv_item_lens=[64, 64],
            num_draft_entries=num_draft_entries,
            draft_rows_dcp_collapsed=False,
        )
        manager.attn_tp_size = 1
        manager.dcp_size = 1
        manager.dcp_rank = 0
        manager.enable_staging = False
        manager.exchange_aux_item_lens = False
        manager.customized_info_enabled = False
        manager.decode_enable_radix_cache = False
        manager.local_ip = "127.0.0.1"
        manager.rank_port = 1234
        attach_mooncake_transport(
            manager,
            Mock(get_session_id=Mock(return_value="session")),
            kv=manager.kv_args.kv_data_ptrs,
            aux=manager.kv_args.aux_data_ptrs,
            state=manager.kv_args.state_data_ptrs,
            sessions=(),
        )
        return manager

    def test_registration_carries_draft_entry_count(self):
        msg = self._manager(2).build_receiver_registration_message()

        info = mooncake_legacy.parse_register(msg)

        self.assertEqual(info.layout.num_draft_entries, 2)
        kv_ptrs, _, _ = info.keys.unflatten(info.desc.bases)
        self.assertEqual(kv_ptrs, [0x1000, 0x2000])


class TestMooncakePPStaging(unittest.TestCase):
    @staticmethod
    def _send_two_layer_stage(
        *, start, dst_num_layers, src_ids=(), dst_ids=(), num_draft_entries=0
    ):
        """Stage a PP stage of 2 layers from `start` and return the decode writes.

        A layer slot is 128 bytes: 4 tokens x 2 heads x 16 B.
        """
        tensor = SimpleNamespace(shape=(1, 2, 8), element_size=lambda: 2)
        manager = object.__new__(MooncakeKVManager)
        manager.kv_buffer_tensors = {
            "k_buffers": [tensor, tensor],
            "v_buffers": [tensor, tensor],
            "page_size": 2,
            "slot_layer_ids": [],
        }
        manager.attn_tp_size = 1
        manager.pp_size = 2
        manager.kv_args = SimpleNamespace(
            engine_rank=0,
            gpu_id=0,
            total_kv_head_num=2,
            kv_head_num=2,
            kv_layer_ids=list(src_ids),
            prefill_start_layer=start,
        )
        writes = Mock(return_value=0)
        peers = attach_mooncake_transport(
            manager,
            engine_writes(writes),
            staging=[0x9000],
            peer_kv=range(0x1000, 0x1000 + 2 * dst_num_layers + num_draft_entries),
            peer_staging=0x100000,
            sessions=("peer",),
            layout=peer_layout(
                kv_item_len=128,
                kv_layer_ids=list(dst_ids),
                num_draft_entries=num_draft_entries,
            ),
        )
        ret = manager.send_kvcache_staged(
            peers["peer"],
            np.array([1, 2], dtype=np.int32),
            dst_staging_offset=0,
            dst_staging_size=1 << 20,
            staging_buffer=SimpleNamespace(
                fits=lambda size: True, get_ptr=lambda: 0x9000
            ),
        )
        assert ret == 0
        return writes

    def test_pp_stage_with_layer_ids_on_one_peer_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "both PD peers or neither"):
            self._send_two_layer_stage(start=2, dst_num_layers=4, src_ids=[2, 3, 2, 3])

    def test_pp_stage_outside_the_positional_layout_is_rejected(self):
        """Without layer ids, a stage past the decode's layers or a decode with
        draft entries must raise instead of writing into a shifted slot."""
        for start, num_draft_entries in ((3, 0), (2, 2)):
            with self.subTest(start=start, num_draft_entries=num_draft_entries):
                with self.assertRaisesRegex(
                    RuntimeError, "Positional staging pairing does not cover"
                ):
                    self._send_two_layer_stage(
                        start=start,
                        dst_num_layers=4,
                        num_draft_entries=num_draft_entries,
                    )


def _wire_type_name(kind):
    # Built from the type's parts, not str(), which renders
    # Optional[X] as "X | None" from Python 3.14.
    args = typing.get_args(kind)
    if not args:
        return kind.__name__
    if type(None) in args:
        (inner,) = [arg for arg in args if arg is not type(None)]
        return f"Optional[{_wire_type_name(inner)}]"
    assert typing.get_origin(kind) is list, f"no frozen spelling for {kind}"
    return f"List[{', '.join(_wire_type_name(arg) for arg in args)}]"


def _describe_wire_struct(struct):
    """A versioned wire struct's fields as frozen text, for schema tests."""
    config = struct.__struct_config__
    assert config.array_like and config.forbid_unknown_fields
    assert config.omit_defaults
    lines = []
    for field in msgspec.structs.fields(struct):
        line = f"{field.name}: {_wire_type_name(field.type)}"
        if field.default is not msgspec.NODEFAULT:
            line += f" = {field.default!r}"
        elif field.default_factory is not msgspec.NODEFAULT:
            line += f" = {field.default_factory()!r}"
        lines.append(line)
    return lines


class _RegistrationWireTests:
    """REGISTER and TRANSFER behavior shared by the Mooncake and NIXL listeners."""

    HV1_TV1 = WireVersion(header_ver=1, transport_ver=1)

    def _receive(self, prefill, frames):
        parsed = prefill._parse_prefill_inbound(frames)
        if parsed is not None:
            prefill._on_prefill_inbound(parsed)

    def _transfer(self, manager, version, room):
        return manager.build_transfer_frames(
            version=version,
            bootstrap_room=room,
            required_dst_info_num=1,
            kv_indices=np.array([3], dtype=np.int32),
            aux_index=7,
            state_indices=[],
            decode_prefix_len=0,
            is_dummy=False,
        )

    def test_unregistered_transfer_fails_and_listener_keeps_serving(self):
        for version in (LEGACY_WIRE, self.HV1_TV1):
            with self.subTest(version=version):
                manager = self._manager()
                manager.request_status = {}
                manager.transfer_infos = {}
                manager.send_kv_status_message = Mock()
                manager._on_transfer_info_ready_locked = Mock()
                manager._on_abort_notification = Mock()
                inbox = deque(
                    [
                        self._transfer(manager, version, 42),
                        manager.encode_shared(
                            AbortNotification(room=43), version=version
                        ),
                    ]
                )

                def recv():
                    if inbox:
                        return inbox.popleft()
                    manager._stopped = True
                    return None

                manager._stopped = False
                manager._serve_control_messages(
                    recv, manager._parse_prefill_inbound, manager._on_prefill_inbound
                )
                manager.send_kv_status_message.assert_called_once()
                reply = manager.send_kv_status_message.call_args.kwargs
                self.assertEqual(
                    reply["targets"], [(manager.local_ip, manager.rank_port)]
                )
                self.assertEqual(reply["bootstrap_room"], 42)
                self.assertEqual(reply["status"], KVPoll.Failed)
                self.assertFalse(manager.transfer_infos)
                manager._on_transfer_info_ready_locked.assert_not_called()
                manager._on_abort_notification.assert_called_once_with(
                    AbortNotification(room=43)
                )

    def test_room_keeps_its_registration_across_reregistration(self):
        for version in (LEGACY_WIRE, self.HV1_TV1):
            with self.subTest(version=version):
                decode = self._manager(staging=True)
                prefill = self._prefill_manager(staging=True)

                def receive(frames):
                    self._receive(prefill, frames)

                receive(decode.build_registration_frames(version=version))
                receive(self._transfer(decode, version, 1))
                (old,) = prefill.transfer_infos[1]
                key = decode._local_keys.kv[0]
                decode.transport.register(key, 0xA000, 1, self.GPU_ID)
                receive(decode.build_registration_frames(version=version))
                receive(self._transfer(decode, version, 1))
                receive(self._transfer(decode, version, 2))
                (new,) = prefill.transfer_infos[2]
                self.assertIsNot(new, old)
                self.assertEqual(list(prefill.transfer_infos[1]), [old])
                self._assert_kv_destination(prefill, old, key, 0x1000)
                self._assert_kv_destination(prefill, new, key, 0xA000)
                self.assertEqual(
                    prefill._on_transfer_info_ready_locked.call_args_list,
                    [call(1), call(2)],
                )
                receive(
                    decode.encode_shared(
                        StagingRsp(
                            room=1,
                            chunk_idx=0,
                            offset=128,
                            round=1,
                            end=256,
                            session_id=self.SESSION_ID,
                        ),
                        version=version,
                    )
                )
                self.assertEqual(prefill.transfer_infos[1][old].staging.offsets, [128])
                self.assertIsNone(prefill.transfer_infos[2][new].staging)

    def test_staging_watermarks_follow_the_decode_across_reregistration(self):
        for version in (LEGACY_WIRE, self.HV1_TV1):
            with self.subTest(version=version):
                decode = self._manager(staging=True)
                prefill = self._prefill_manager(staging=True)
                allocator = prefill._staging_ctx.allocator
                prefill._staging_ctx = PrefillStagingContext()
                prefill._staging_ctx.allocator = allocator
                prefill.kv_buffer_tensors = {"page_size": 1, "slot_layer_ids": [0, 1]}
                with patch(
                    "sglang.srt.disaggregation.common.staging_handler.get_schedule",
                    return_value=SimpleNamespace(chunked_prefill_size=1),
                ):
                    strategy = PrefillStagingStrategy(
                        prefill, staging_buffer=SimpleNamespace(nixl_poisoned=False)
                    )

                def register_room(room):
                    self._receive(
                        prefill, decode.build_registration_frames(version=version)
                    )
                    self._receive(prefill, self._transfer(decode, version, room))
                    (peer,) = prefill.transfer_infos[room]
                    return peer

                def receive(message):
                    self._receive(
                        prefill, decode.encode_shared(message, version=version)
                    )

                def staging_rsp(room, rnd):
                    receive(
                        StagingRsp(
                            room=room,
                            chunk_idx=0,
                            offset=0,
                            round=rnd,
                            end=256,
                            session_id=self.SESSION_ID,
                        )
                    )

                def send_chunk(room, peer, *, deferred):
                    chunk = TransferKVChunk(
                        room=room,
                        prefill_kv_indices=np.array([0], dtype=np.int32),
                        index_slice=slice(0, 1),
                        is_last_chunk=True,
                        prefill_aux_index=None,
                        state_indices=None,
                    )
                    req = prefill.transfer_infos[room][peer]
                    self._check_staging_transfer(
                        prefill, strategy, chunk, req, peer, deferred
                    )

                old = register_room(1)
                receive(Watermark(round=4, tail=512, session_id=self.SESSION_ID))
                staging_rsp(1, 6)
                send_chunk(1, old, deferred=True)

                # Both registrations use the same ring, even with a new KV buffer.
                decode.transport.register(
                    decode._local_keys.kv[0], 0xA000, 1, self.GPU_ID
                )
                new = register_room(2)
                self.assertIsNot(new, old)
                staging_rsp(2, 5)
                send_chunk(2, new, deferred=False)
                receive(Watermark(round=5, tail=512, session_id=self.SESSION_ID))
                send_chunk(1, old, deferred=False)

    def test_legacy_reregistration_clears_hv1_address_mapping(self):
        decode = self._manager()
        prefill = self._prefill_manager()
        prefill.send_kv_status_message = Mock()
        self._receive(prefill, decode.build_registration_frames(version=self.HV1_TV1))
        self._receive(prefill, self._transfer(decode, self.HV1_TV1, 76))
        self.assertIn(76, prefill.transfer_infos)

        self._receive(prefill, decode.build_registration_frames(version=LEGACY_WIRE))
        self._receive(prefill, self._transfer(decode, self.HV1_TV1, 77))
        prefill.send_kv_status_message.assert_called_once()
        self.assertEqual(
            prefill.send_kv_status_message.call_args.kwargs["status"], KVPoll.Failed
        )
        self.assertNotIn(77, prefill.transfer_infos)


class TestMooncakeWireHv1Tv1(_RegistrationWireTests, CustomTestCase):
    """Mooncake's (hv1, tv1) frames parse to what its frozen legacy frames do."""

    SESSION_ID = "10.0.0.2:16000"
    GPU_ID = 0

    def _manager(self, staging: bool = False):
        manager = object.__new__(MooncakeKVManager)
        manager.kv_args = SimpleNamespace(
            kv_data_ptrs=[0x1000, 0x2000],
            aux_data_ptrs=[0x3000],
            aux_item_lens=[64],
            state_data_ptrs=[[0x4000, 0x5000]],
            state_item_lens=[[8, 16]],
            state_dim_per_tensor=[[1, 2]],
            state_layer_ids=[[0, 1]],
            kv_layer_ids=[0, 1],
            engine_rank=1,
            kv_item_lens=[64, 64],
            num_draft_entries=0,
            draft_rows_dcp_collapsed=False,
        )
        manager.attn_tp_size = 2
        manager.dcp_size = 1
        manager.dcp_rank = 0
        manager.enable_staging = staging
        manager._staging_ctx = SimpleNamespace(
            allocator=SimpleNamespace(
                get_base_ptr=lambda: 0x9000, get_total_size=lambda: 4096
            )
        )
        manager.kv_buffer_tensors = {"slot_layer_ids": [0, 1]}
        manager.exchange_aux_item_lens = True
        manager.decode_enable_radix_cache = True
        manager.local_ip = "10.0.0.2"
        manager.rank_port = 7000
        attach_mooncake_transport(
            manager,
            Mock(get_session_id=Mock(return_value=self.SESSION_ID)),
            kv=manager.kv_args.kv_data_ptrs,
            aux=manager.kv_args.aux_data_ptrs,
            state=manager.kv_args.state_data_ptrs,
            staging=[0x9000] if staging else [],
            sessions=(),
        )
        manager._peer_sessions = {}
        manager.wire_codec = WireCodec(
            transport=TransportId.MOONCAKE,
            versions=MooncakeKVManager.supported_versions,
            bodies=MooncakeKVManager.wire_bodies,
        )
        return manager

    def test_registration_is_the_same_in_both_versions(self):
        for staging in (False, True):
            with self.subTest(staging=staging):
                manager = self._manager(staging=staging)
                infos = []
                for version in (LEGACY_WIRE, self.HV1_TV1):
                    frames = manager.build_registration_frames(version=version)
                    info = manager._parse_prefill_inbound(frames)
                    self.assertIsInstance(info, KVArgsRegisterInfo)
                    self.assertEqual(
                        manager.peer_wire_version("10.0.0.2", 7000), version
                    )
                    infos.append(info)
                self.assertEqual(infos[0], infos[1])
                info = infos[1]
                self.assertEqual(info.session_id, "10.0.0.2:16000")
                self.assertEqual(info.layout.aux_item_lens, [64])
                self.assertEqual(info.has_staging, staging)
                bases = [0x1000, 0x2000, 0x3000, 0x4000, 0x5000]
                if staging:
                    bases.append(0x9000)
                self.assertEqual(info.desc.bases, bases)
                manager.requires_dcp_relayout = Mock(return_value=False)
                peer = manager._import_peer(info)
                self.assertEqual(
                    [peer.remote.bases[k] for k in info.export_keys], bases
                )

    def _prefill_manager(self, *, staging=False):
        manager = self._manager(staging=staging)
        manager.request_status = {}
        manager.transfer_infos = {}
        manager._on_transfer_info_ready_locked = Mock()
        manager.session_lock = threading.Lock()
        manager.failed_peers = set()
        manager.peer_failures = {}
        manager.failed_peer_probes = {}
        manager.fan_in_rejections = {}
        manager.requires_dcp_relayout = Mock(return_value=False)
        manager._kv_layout_mismatch = Mock(return_value=None)
        manager._validate_peer_state_layout = Mock(return_value=(True, None))
        manager.send_kvcache_staged = Mock(return_value=0)
        manager.send_chunk_ready = Mock()
        return manager

    def _assert_kv_destination(self, prefill, peer, key, base):
        self.assertEqual(peer.remote.bases[key], base)

    def _check_staging_transfer(self, prefill, strategy, chunk, req, peer, deferred):
        result = prefill._do_staging_transfer(
            strategy, chunk, req, peer, chunk.prefill_kv_indices, None, FastQueue()
        )
        self.assertEqual(result, (-1, True) if deferred else (0, False))

    def test_encode_register_rejects_mismatched_exported_bases(self):
        keys = BufferKeys.for_buffers([0, 0], [0], [[0]])
        for bases in ([1, 2, 3], [1, 2, 3, 4, 5]):
            with self.assertRaises(ValueError):
                keys.unflatten(bases)

        for bases, staging_size in (
            ([0x1000, 0x2000, 0x3000], 0),
            ([0x1000, 0x2000, 0x3000, 0x4000, 0x9000], 0),
            ([0x1000, 0x2000, 0x3000, 0x4000], 4096),
            ([0x1000, 0x2000, 0x3000, 0x4000, 0x9000], -1),
        ):
            info = KVArgsRegisterInfo(
                endpoint="10.0.0.2",
                dst_port=7000,
                keys=keys,
                desc=MooncakeBufferDesc(session_id="decode", bases=bases),
                layout=peer_layout(staging_total_size=staging_size),
            )
            for encode in (
                mooncake_legacy.encode_register,
                mooncake_v1.encode_register,
            ):
                with self.subTest(
                    bases=len(bases),
                    staging_size=staging_size,
                    encode=encode.__module__,
                ):
                    with self.assertRaises(ValueError):
                        encode(info)

    def test_transfer_is_the_same_in_both_versions(self):
        manager = self._manager()
        # An hv1 TRANSFER names its sender by address, resolved via REGISTER.
        manager._peer_sessions = {("10.0.0.2", 7000): "10.0.0.2:16000"}
        fields = dict(
            bootstrap_room=2**63 - 5,
            required_dst_info_num=2,
            kv_indices=np.array([3, 4, 5], dtype=np.int32),
            aux_index=7,
            state_indices=[[9], [1, 2]],
            decode_prefix_len=128,
            device_kv_indices=np.array([8], dtype=np.int32),
        )
        for is_dummy in (False, True):
            with self.subTest(is_dummy=is_dummy):
                legacy_info, tv1_info = (
                    manager._parse_prefill_inbound(
                        manager.build_transfer_frames(
                            version=version, is_dummy=is_dummy, **fields
                        )
                    )
                    for version in (LEGACY_WIRE, self.HV1_TV1)
                )
                for info in (legacy_info, tv1_info):
                    self.assertIsInstance(info, TransferInfo)
                    self.assertEqual(info.mooncake_session_id, "10.0.0.2:16000")
                    self.assertEqual(info.is_dummy, is_dummy)
                    self.assertEqual(
                        (info.room, info.endpoint, info.dst_port),
                        (2**63 - 5, "10.0.0.2", 7000),
                    )
                    self.assertEqual(info.decode_prefix_len, 128)
                self.assertEqual(
                    legacy_info.dst_kv_indices.tolist(),
                    tv1_info.dst_kv_indices.tolist(),
                )
                self.assertEqual(legacy_info.dst_aux_index, tv1_info.dst_aux_index)
                self.assertEqual(
                    legacy_info.dst_state_indices, tv1_info.dst_state_indices
                )
                if is_dummy:
                    self.assertIsNone(tv1_info.dst_device_kv_indices)
                else:
                    self.assertEqual(tv1_info.dst_state_indices, [[9], [1, 2]])
                    self.assertEqual(
                        legacy_info.dst_device_kv_indices.tolist(),
                        tv1_info.dst_device_kv_indices.tolist(),
                    )

    def test_hv1_bytes_are_pinned(self):
        """The exact frames hv1/tv1 puts on the wire, which a round trip alone
        does not catch a change to when both of its ends move together."""
        manager = self._manager()
        frames = {
            "REGISTER": manager.build_registration_frames(version=self.HV1_TV1),
            "TRANSFER": manager.build_transfer_frames(
                version=self.HV1_TV1,
                bootstrap_room=2**63 - 5,
                required_dst_info_num=2,
                kv_indices=np.array([3, 4, 5], dtype=np.int32),
                aux_index=7,
                state_indices=[[9], [1, 2]],
                decode_prefix_len=128,
                is_dummy=False,
                device_kv_indices=np.array([8], dtype=np.int32),
            ),
            "KV_STATUS": manager.wire_codec.encode(
                KvStatus(room=42, status=0, prefill_rank=3, failure_reason="boom"),
                version=self.HV1_TV1,
            ),
        }
        # Header: marker, Header Ver 1, Mooncake, Msg Type, Transport Ver 1,
        # Reserved; then the msgpack body, then one frame per blob.
        expected = {
            "REGISTER": [
                "ff 01 01 01 0001 0000"
                " dc0016 a831302e302e302e32 cd1b58 00 01 02 40 02 01 9102"
                " 924040 9140 91920810 91920102 920001 91920001 01 00 c2 00 c3"
                " 00 920001",
                "92 ae31302e302e302e323a3136303030"
                " 95 cd1000 cd2000 cd3000 cd4000 cd5000",
            ],
            "TRANSFER": [
                "ff 01 01 02 0001 0000"
                " 9a cf7ffffffffffffffb a831302e302e302e32 cd1b58 02 c2 00 07"
                " 920102 cc80 03",
                "03000000 04000000 05000000",
                "09000000",
                "01000000 02000000",
                "08000000",
            ],
            "KV_STATUS": ["ff 01 01 03 0001 0000 94 2a 00 03 a4626f6f6d"],
        }
        for name, sent in frames.items():
            with self.subTest(name):
                self.assertEqual(
                    [frame.hex() for frame in sent],
                    [bytes.fromhex(frame).hex() for frame in expected[name]],
                )

    def test_malformed_message_is_dropped(self):
        """An hv1 frame that fails to decode is dropped and the control thread
        keeps serving. msgspec before 0.23 raises UnicodeDecodeError, not
        DecodeError, for a str field that is not UTF-8."""
        manager = self._manager()
        # An ABORT whose decode_ip is the lone byte 0xEB, which is not UTF-8.
        bad = [bytes.fromhex("ff 01 01 04 0001 0000 94 01 a1eb cd1b58 c0")]
        good = manager.wire_codec.encode(
            AbortNotification(room=2), version=self.HV1_TV1
        )
        inbox = [bad, good]

        def recv():
            if inbox:
                return inbox.pop(0)
            manager._stopped = True
            return None

        handled = []
        manager._stopped = False
        manager._serve_control_messages(
            recv, manager._parse_prefill_inbound, handled.append
        )
        self.assertEqual(handled, [AbortNotification(room=2)])

    def test_tv1_schema_is_frozen(self):
        """Mooncake's Transport Ver 1 (tv1) is on the wire: a field added, moved,
        retyped or given a new default in a struct it uses changes what
        deployed peers send and parse. Change it with a new Transport Ver."""

        schema = {
            msg_type.name: _describe_wire_struct(body)
            for (msg_type, transport_ver), body in MooncakeKVManager.wire_bodies.items()
            if transport_ver == 1
        }
        schema["export"] = _describe_wire_struct(mooncake_v1.MooncakeExport)
        self.assertEqual(
            schema,
            {
                "REGISTER": [
                    "host: str",
                    "port: int",
                    "export: int",
                    "tp_rank: int",
                    "attn_tp_size: int",
                    "kv_item_len: int",
                    "num_kv_buffers: int",
                    "num_aux_buffers: int",
                    "num_state_buffers: List[int] = []",
                    "kv_item_lens: List[int] = []",
                    "aux_item_lens: Optional[List[int]] = None",
                    "state_item_lens: List[List[int]] = []",
                    "state_dim_per_tensor: List[List[int]] = []",
                    "kv_layer_ids: List[int] = []",
                    "state_layer_ids: List[List[int]] = []",
                    "dcp_size: int = 1",
                    "dcp_rank: int = 0",
                    "draft_rows_dcp_collapsed: bool = False",
                    "num_draft_entries: Optional[int] = None",
                    "needs_full_draft_kv: bool = True",
                    "staging_total_size: int = 0",
                    "staging_slot_layer_ids: List[int] = []",
                ],
                "TRANSFER": [
                    "room: int",
                    "host: str",
                    "port: int",
                    "required_dst_info_num: int",
                    "is_dummy: bool = False",
                    "kv_indices: Optional[int] = None",
                    "aux_index: Optional[int] = None",
                    "state_indices: List[int] = []",
                    "decode_prefix_len: int = 0",
                    "device_kv_indices: Optional[int] = None",
                ],
                "KV_STATUS": [
                    "room: int",
                    "status: int",
                    "prefill_rank: int",
                    "failure_reason: Optional[str] = None",
                ],
                "ABORT": [
                    "room: int",
                    "decode_ip: Optional[str] = None",
                    "decode_port: Optional[int] = None",
                    "generation: Optional[int] = None",
                ],
                "ABORT_ACK": [
                    "room: int",
                    "prefill_rank: int",
                    "generation: Optional[int] = None",
                ],
                "CHUNK_READY": [
                    "room: int",
                    "chunk_idx: int",
                    "page_start: int",
                    "num_pages: int",
                    "prefill_rank: Optional[int] = None",
                ],
                "STAGING_REQ": [
                    "room: int",
                    "chunk_idx: int",
                    "num_pages: int",
                    "pp_rank: Optional[int] = None",
                ],
                "STAGING_RSP": [
                    "room: int",
                    "chunk_idx: int",
                    "offset: int",
                    "round: int",
                    "end: int",
                    "host: str",
                    "port: int",
                ],
                "WATERMARK": [
                    "round: int",
                    "tail: int",
                    "host: str",
                    "port: int",
                ],
                "AUX_DATA": [
                    "room: int",
                    "buffer_index: int",
                    "aux_index: int",
                    "data: int",
                ],
                "BOOTSTRAP": [
                    "room: int",
                    "host: str",
                    "port: int",
                    "required_dst_info_num: int",
                ],
                "export": [
                    "session_id: str",
                    "bases: List[int]",
                ],
            },
        )


class _StopServing(Exception):
    pass


class TestNixlWireHv1Tv1(_RegistrationWireTests, CustomTestCase):
    """NIXL's (hv1, tv1) frames parse to what its frozen legacy frames do."""

    SESSION_ID = "decode-agent"
    GPU_ID = 3

    def _manager(self, *, staging: bool = False, unified: bool = False):
        manager = object.__new__(NixlKVManager)
        manager.kv_args = SimpleNamespace(
            kv_data_ptrs=[0x1000, 0x2000],
            kv_data_lens=[4096, 4096],
            kv_item_lens=[64, 64],
            dsa_kv_format=None,
            kv_data_mem_kinds=["VRAM", "DRAM"],
            kv_layer_ids=[0, 1],
            aux_data_ptrs=[0x3000],
            aux_item_lens=[64],
            state_data_ptrs=[[0x4000, 0x5000]],
            state_data_lens=[[256, 512]],
            state_item_lens=[[8, 16]],
            state_dim_per_tensor=[[1, 2]],
            state_layer_ids=[[0, 1]],
            state_types=[StateType.MAMBA],
            state_wire_keys=[None],
            page_size=16,
            engine_rank=1,
            gpu_id=self.GPU_ID,
            draft_rows_dcp_collapsed=False,
        )
        manager.attn_tp_size = 2
        manager.dcp_size = 1
        manager.dcp_rank = 0
        manager.enable_staging = staging
        manager._staging_ctx = SimpleNamespace(
            allocator=SimpleNamespace(
                get_base_ptr=lambda: 0x9000, get_total_size=lambda: 4096
            )
        )
        manager.enable_unified_memory = unified
        manager.exchange_aux_item_lens = True
        manager.local_ip = "10.0.0.2"
        manager.rank_port = 7000
        agent = Mock(
            get_agent_metadata=Mock(return_value=b"\x00agent-metadata"),
            register_memory=Mock(side_effect=lambda descs, kind: descs),
            get_reg_descs=Mock(side_effect=lambda descs, kind: descs),
            prep_xfer_dlist=Mock(
                side_effect=lambda peer_name, array, kind: (
                    peer_name,
                    array.copy(),
                    kind,
                )
            ),
        )
        agent.name = self.SESSION_ID
        attach_nixl_transport(
            manager,
            agent,
            gpu_id=self.GPU_ID,
            kv=manager.kv_args.kv_data_ptrs,
            aux=manager.kv_args.aux_data_ptrs,
            state=manager.kv_args.state_data_ptrs,
            staging=[0x9000] if staging else [],
        )
        manager.transport.register(manager._local_keys.kv[1], 0x2000, 1, -1)
        manager._peer_agents = {}
        manager.wire_codec = WireCodec(
            transport=TransportId.NIXL,
            versions=NixlKVManager.supported_versions,
            bodies=NixlKVManager.wire_bodies,
        )
        return manager

    def _prefill_manager(self, *, staging: bool = False):
        manager = self._manager(staging=staging)
        manager.disaggregation_mode = DisaggregationMode.PREFILL
        manager.is_mla_backend = False
        manager.is_hybrid_mla_backend = False
        manager.pp_size = 1
        manager._num_slots_src = 64
        manager._prepared_state_components = frozenset()
        manager._prepared_state_plans = weakref.WeakKeyDictionary()
        manager.request_status = {}
        manager.transfer_infos = {}
        manager.requires_dcp_relayout = Mock(return_value=False)
        manager._on_transfer_info_ready_locked = Mock()
        manager.send_kvcache_staged = Mock()
        manager.send_chunk_ready = Mock()
        return manager

    def test_registration_is_the_same_in_both_versions(self):
        for staging, unified in product((False, True), repeat=2):
            with self.subTest(staging=staging, unified=unified):
                manager = self._manager(staging=staging, unified=unified)
                infos = []
                for version in (LEGACY_WIRE, self.HV1_TV1):
                    frames = manager.build_registration_frames(version=version)
                    info = manager._parse_prefill_inbound(frames)
                    self.assertIsInstance(info, NixlKVArgsRegisterInfo)
                    self.assertEqual(
                        manager.peer_wire_version("10.0.0.2", 7000), version
                    )
                    infos.append(info)
                self.assertEqual(infos[0], infos[1])
                info = infos[1]
                self.assertEqual(info.agent_name, "decode-agent")
                self.assertEqual(info.desc.metadata, b"\x00agent-metadata")
                self.assertEqual(info.layout.kv_mem_kinds, ["VRAM", "DRAM"])
                self.assertEqual(info.layout.num_slots, 64)
                self.assertEqual(info.layout.state_data_lens, [[256, 512]])
                self.assertEqual(info.has_staging, staging)
                bases = [0x1000, 0x2000, 0x3000, 0x4000, 0x5000]
                devices = [3, -1, -1, 3, 3]
                if staging:
                    bases.append(0x9000)
                    devices.append(3)
                self.assertEqual(info.desc.bases, bases)
                self.assertEqual(info.desc.devices, devices)
                self.assertEqual(
                    info.layout.unified_layout,
                    manager._unified_wire_layout() if unified else None,
                )
                manager.requires_dcp_relayout = Mock(return_value=False)
                peer = manager._import_peer(info)
                self.assertEqual(
                    [peer.remote.bases[k] for k in info.export_keys], bases
                )
                self.assertEqual(
                    [peer.remote.devices[k] for k in info.export_keys], devices
                )

        manager.kv_args.dsa_kv_format = "raw_fp8:512:64"
        for version in (LEGACY_WIRE, self.HV1_TV1, WireVersion(1, 2)):
            with self.subTest(version=version):
                info = manager._parse_prefill_inbound(
                    manager.build_registration_frames(version=version)
                )
                self.assertEqual(
                    info.layout.dsa_kv_format,
                    None if version == self.HV1_TV1 else manager.kv_args.dsa_kv_format,
                )

    def _assert_kv_destination(self, prefill, peer, key, base):
        self.assertEqual(peer.remote.bases[key], base)
        layout = peer.kv_xfer_segments[0].dst_layout
        dlist = prefill.transport._layouts[peer.remote][layout].dlist
        self.assertEqual(int(dlist[1][0, 0]), base)
        prefill.transport._agent.add_remote_agent.assert_called_once()

    def _check_staging_transfer(self, prefill, strategy, chunk, req, peer, deferred):
        prefill.send_chunk_ready.reset_mock()
        result = prefill._do_staging_transfer(strategy, chunk, req, peer)
        self.assertIs(result, deferred)
        if deferred:
            prefill.send_chunk_ready.assert_not_called()
        else:
            prefill.send_chunk_ready.assert_called_once_with(
                room=chunk.room,
                chunk_idx=0,
                page_start=0,
                num_pages=1,
                writer_id=peer.agent_name,
                targets=[peer.addr],
            )

    def test_encode_register_rejects_mismatched_exported_bases(self):
        info = self._manager()._registration()
        bases = info.desc.bases
        devices = info.desc.devices
        for values in (bases[:-1], bases + [0x9000]):
            with self.assertRaises(ValueError):
                info.keys.unflatten(values)

        for ptrs, devs, size in (
            (bases[:-1], devices[:-1], 0),
            (bases + [0x9000], devices + [3], 0),
            (bases + [0x9000, 0xA000], devices + [3, 3], 0),
            (bases, devices, 4096),
            (bases + [0x9000], devices + [3], -1),
            (bases, devices[:-1], 0),
        ):
            invalid = msgspec.structs.replace(
                info,
                desc=msgspec.structs.replace(info.desc, bases=ptrs, devices=devs),
                layout=msgspec.structs.replace(info.layout, staging_total_size=size),
            )
            for encode in (nixl_legacy.encode_register, nixl_v1.encode_register):
                with self.subTest(
                    bases=len(ptrs),
                    devices=len(devs),
                    size=size,
                    encoder=encode.__module__,
                ):
                    with self.assertRaises(ValueError):
                        encode(invalid)

    def test_identical_registration_reuses_peer_and_syncs_wire_version(self):
        decode = self._manager()
        prefill = self._prefill_manager()
        address = (decode.local_ip, decode.rank_port)
        self._receive(prefill, decode.build_registration_frames(version=self.HV1_TV1))
        first = prefill._peers[self.SESSION_ID]
        agent = prefill.transport._agent
        agent.prep_xfer_dlist.reset_mock()
        with patch.object(prefill.transport, "import_buffers") as import_buffers:
            for version in (self.HV1_TV1, LEGACY_WIRE, self.HV1_TV1):
                self._receive(
                    prefill, decode.build_registration_frames(version=version)
                )
                self.assertIs(prefill._peers[self.SESSION_ID], first)
                self.assertEqual(
                    prefill._peer_agents.get(address),
                    self.SESSION_ID if version.header_ver else None,
                )
            import_buffers.assert_not_called()
            agent.prep_xfer_dlist.assert_not_called()

    def test_changed_registration_replaces_peer(self):
        decode = self._manager()
        prefill = self._prefill_manager()
        info = decode._registration()
        replace = msgspec.structs.replace
        for changed in (
            replace(info, layout=replace(info.layout, num_slots=128)),
            replace(info, dst_port=7001),
            replace(info, desc=replace(info.desc, devices=[4, -1, -1, 4, 4]), gpu_id=4),
        ):
            with self.subTest(registration=changed):
                self._receive(
                    prefill, decode.build_registration_frames(version=self.HV1_TV1)
                )
                first = prefill._peers[self.SESSION_ID]
                body, blobs = nixl_v1.encode_register(changed)
                frames = decode.wire_codec.encode(
                    body, version=self.HV1_TV1, blobs=blobs
                )
                self._receive(prefill, frames)
                peer = prefill._peers[self.SESSION_ID]
                self.assertIsNot(peer, first)
                self.assertEqual(peer.addr, changed.addr)
                self.assertEqual(prefill._peer_agents[peer.addr], self.SESSION_ID)
                self.assertEqual(peer.layout.num_slots, changed.layout.num_slots)
                self.assertEqual(peer.remote.devices[info.keys.kv[0]], changed.gpu_id)

    def test_conflicting_metadata_rejects_registration_until_retry(self):
        prefill = self._prefill_manager()
        info = self._manager()._registration()
        prefill._on_register(info)
        conflict = msgspec.structs.replace(info.desc, metadata=b"other")
        prefill._on_register(msgspec.structs.replace(info, desc=conflict))
        rejected = prefill._peers[info.agent_name]
        self.assertIsNone(rejected.remote)
        self.assertIn("different metadata", rejected.layout_rejection)
        prefill._on_register(info)
        self.assertIsNotNone(prefill._peers[info.agent_name].remote)
        self.assertIsNone(prefill._peers[info.agent_name].layout_rejection)

    def test_transfer_is_the_same_in_both_versions(self):
        manager = self._manager()
        manager._peer_agents = {("10.0.0.2", 7000): "decode-agent"}
        fields = dict(
            bootstrap_room=2**63 - 5,
            required_dst_info_num=2,
            kv_indices=np.array([3, 4, 5], dtype=np.int32),
            aux_index=7,
            # A component with no indices travels as an empty list in both.
            state_indices=[[9], None, [1, 2]],
            decode_prefix_len=128,
            device_kv_indices=np.array([8], dtype=np.int32),
        )
        for is_dummy in (False, True):
            with self.subTest(is_dummy=is_dummy):
                legacy_info, tv1_info = (
                    manager._parse_prefill_inbound(
                        manager.build_transfer_frames(
                            version=version, is_dummy=is_dummy, **fields
                        )
                    )
                    for version in (LEGACY_WIRE, self.HV1_TV1)
                )
                for info in (legacy_info, tv1_info):
                    self.assertIsInstance(info, NixlTransferInfo)
                    self.assertEqual(
                        (info.room, info.endpoint, info.dst_port, info.agent_name),
                        (2**63 - 5, "10.0.0.2", 7000, "decode-agent"),
                    )
                    self.assertEqual(info.is_dummy, is_dummy)
                    self.assertEqual(info.decode_prefix_len, 128)
                    self.assertEqual(info.required_dst_info_num, 2)
                self.assertEqual(
                    legacy_info.dst_kv_indices.tolist(),
                    tv1_info.dst_kv_indices.tolist(),
                )
                self.assertEqual(
                    legacy_info.dst_state_indices, tv1_info.dst_state_indices
                )
                if not is_dummy:
                    self.assertEqual(tv1_info.dst_state_indices, [[9], [], [1, 2]])
                    self.assertEqual(legacy_info.dst_aux_index, tv1_info.dst_aux_index)

    def test_hv1_bytes_are_pinned(self):
        """The exact frames NIXL's hv1/tv1 puts on the wire, which a round trip
        alone does not catch a change to when both of its ends move together."""
        manager = self._manager(staging=True, unified=True)
        frames = {
            "REGISTER": manager.build_registration_frames(version=self.HV1_TV1),
            "TRANSFER": manager.build_transfer_frames(
                version=self.HV1_TV1,
                bootstrap_room=2**63 - 5,
                required_dst_info_num=2,
                kv_indices=np.array([3, 4, 5], dtype=np.int32),
                aux_index=7,
                state_indices=[[9], None, [1, 2]],
                decode_prefix_len=128,
                is_dummy=False,
                device_kv_indices=np.array([8], dtype=np.int32),
            ),
            "KV_STATUS": manager.wire_codec.encode(
                KvStatus(room=42, status=0, prefill_rank=3, failure_reason="boom"),
                version=self.HV1_TV1,
            ),
        }
        # Header: marker, Header Ver 1, NIXL, Msg Type, Transport Ver 1,
        # Reserved; then the msgpack body, then one frame per blob. NIXL drops
        # device KV indices, and a state component with none is an empty blob.
        expected = {
            "REGISTER": [
                "ff 01 02 01 0001 0000"
                " dc0016 a831302e302e302e32 cd1b58 00 01 02 40 02 01 9102"
                " 924040 9140 91920810 91920102 920001 91920001 01 00 c2 c0 c3"
                " cd1000 90",
                "98 ac6465636f64652d6167656e74 c40f006167656e742d6d65746164617461"
                " 03 96 cd1000 cd2000 cd3000 cd4000 cd5000 cd9000"
                " 92 a45652414d a44452414d 40 91 92 cd0100 cd0200"
                " 93 10 91 a56d616d6261 91 c0",
            ],
            "TRANSFER": [
                "ff 01 02 02 0001 0000"
                " 9a cf7ffffffffffffffb a831302e302e302e32 cd1b58 02 c2 00 07"
                " 93010203 cc80 c0",
                "03000000 04000000 05000000",
                "09000000",
                "",
                "01000000 02000000",
            ],
            "KV_STATUS": ["ff 01 02 03 0001 0000 94 2a 00 03 a4626f6f6d"],
        }
        for name, sent in frames.items():
            with self.subTest(name):
                self.assertEqual(
                    [frame.hex() for frame in sent],
                    [bytes.fromhex(frame).hex() for frame in expected[name]],
                )

    def test_malformed_message_is_dropped(self):
        """An hv1 message that does not decode, or a REGISTER whose export does
        not match its counts, is dropped and the control thread keeps serving."""
        manager = self._manager()
        body, (export_blob,) = encode_register(manager._registration())
        export = decode_export(export_blob)

        def register(export=export, **fields):
            return manager.wire_codec.encode(
                msgspec.structs.replace(body, **fields),
                version=self.HV1_TV1,
                blobs=[encode_export(export)],
            )

        def with_export(**fields):
            return register(export=msgspec.structs.replace(export, **fields))

        bad = {
            # decode_ip is the lone byte 0xEB, which is not UTF-8.
            "abort_not_utf8": [
                bytes.fromhex("ff 01 02 04 0001 0000 94 01 a1eb cd1b58 c0")
            ],
            "export_not_utf8": register()[:1]
            + [bytes.fromhex("96 a1eb c400 00 90 90 00")],
            "bases_count": register(num_kv_buffers=3),
            "negative_count": register(num_aux_buffers=-1),
            # Without staging the bases still match, so only the sign rejects it.
            "negative_staging_size": register(staging_total_size=-1),
            "kv_item_lens": register(kv_item_lens=[64]),
            "kv_mem_kinds_len": with_export(kv_mem_kinds=["VRAM"]),
            "kv_mem_kind": with_export(kv_mem_kinds=["VRAM", "FLASH"]),
            "state_data_lens": with_export(state_data_lens=[[256]]),
        }
        good = manager.wire_codec.encode(
            AbortNotification(room=2), version=self.HV1_TV1
        )
        for name, msg in bad.items():
            with self.subTest(name):
                registration = manager._parse_prefill_inbound(register())
                manager.requires_dcp_relayout = Mock(return_value=False)
                peer = manager._import_peer(registration)
                manager._publish_peer(peer)
                inbox = iter([msg, good])

                def recv():
                    msg = next(inbox, None)
                    if msg is None:
                        raise _StopServing
                    return msg

                handled = []
                manager._stopped = False
                with self.assertRaises(_StopServing):
                    manager._serve_control_messages(
                        recv, manager._parse_prefill_inbound, handled.append
                    )
                self.assertEqual(handled, [AbortNotification(room=2)])
                if name == "abort_not_utf8":
                    self.assertIsNone(manager._peers[peer.agent_name].layout_rejection)
                else:
                    self.assertIsNotNone(
                        manager._peers[peer.agent_name].layout_rejection
                    )
                    self.assertEqual(manager._peer_agents, {})

    def test_tv1_export_is_frozen(self):
        """NIXL's Transport Ver 1 (tv1) is on the wire: it speaks exactly the
        shared tv1 bodies, whose schema the Mooncake test pins, plus its own
        export. Change either with a new Transport Ver."""
        self.assertEqual(
            NixlKVManager.wire_bodies,
            {**common_v1.shared_bodies(1), **common_v1.shared_bodies(2)},
        )
        self.assertEqual(
            {
                "export": _describe_wire_struct(NixlExport),
                "unified_layout": _describe_wire_struct(NixlUnifiedLayout),
            },
            {
                "export": [
                    "agent_name: str",
                    "agent_metadata: bytes",
                    "gpu_id: int",
                    "bases: List[int]",
                    "kv_mem_kinds: List[str]",
                    "num_slots: int",
                    "state_data_lens: List[List[int]] = []",
                    "unified_layout: Optional[NixlUnifiedLayout] = None",
                ],
                "unified_layout": [
                    "page_size: int",
                    "state_types: List[str]",
                    "state_wire_keys: List[Optional[str]]",
                ],
            },
        )


class _MoriTestCase(CustomTestCase):
    """Imports Mori's PD modules, under mori_stub on runners without ``mori``."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        stub = mori_stub()
        if stub is not None:
            stub.start()
            cls.addClassCleanup(stub.stop)
        from sglang.srt.disaggregation.mori import conn as mori_conn
        from sglang.srt.disaggregation.mori.wire import legacy as mori_legacy

        cls.mori_conn = mori_conn
        cls.mori_legacy = mori_legacy

    def _serve(self, manager, parse, inbox, handle):
        """Runs Mori's control loop over ``inbox``; returns the errors it logged."""
        inbox = iter(inbox)

        def recv():
            msg = next(inbox, None)
            if msg is None:
                manager._stopped = True
            return msg

        manager._stopped = False
        with self.assertLogs(self.mori_conn.logger, level="ERROR") as logs:
            manager._serve_control_messages(recv, parse, handle)
        return logs.records


class TestMoriLegacyControlMessages(_MoriTestCase):
    def _manager(self):
        manager = object.__new__(self.mori_conn.MoriKVManager)
        manager.enable_deferred_decode_kv_release = False
        return manager

    def test_malformed_frames_are_dropped_and_the_listener_keeps_serving(self):
        """A truncated, misaligned or unknown-tag frame is dropped as a parse
        error, without a traceback, and the next message is still handled."""
        mori_legacy = self.mori_legacy
        transfer = mori_legacy.encode_transfer(
            room=5,
            host="127.0.0.1",
            port=1234,
            engine_key="decode",
            kv_indices=np.arange(4, dtype=np.int32),
            aux_index=0,
            state_indices=[np.array([1, 2], dtype=np.int32)],
            required_dst_info_num=1,
            decode_prefix_len=None,
            is_dummy=False,
        )
        misaligned_transfer = list(transfer)
        misaligned_transfer[7] = b"\x01"
        aux = mori_legacy.encode_aux_data(
            mori_legacy.AuxData(room=5, buffer_index=0, aux_index=1, data=b"row")
        )
        register = [
            mori_legacy.GUARD,
            b"None",
            b"127.0.0.1",
            b"1234",
            b"engine",
            b"",
            b"",
            b"",
            b"0",
            b"1",
            b"0",
            b"64",
        ]
        manager = self._manager()
        cases = {
            "prefill": (
                manager._parse_prefill_inbound,
                [
                    [],
                    [mori_legacy.GUARD, b"None", b"127.0.0.1"],
                    register[:5] + [msgspec.msgpack.encode(42)] + register[6:],
                    register[:5] + [msgspec.msgpack.encode([None])] + register[6:],
                    register[:7] + [msgspec.msgpack.encode([[42]])] + register[8:],
                    transfer[:4],
                    misaligned_transfer,
                    # Mori has no staging, so the tag is unknown to it.
                    [legacy.WATERMARK_TAG, b"1", b"2", b"session"],
                ],
                [legacy.ABORT_TAG, b"7"],
                AbortNotification(room=7),
            ),
            "decode": (
                manager._parse_decode_inbound,
                [
                    [],
                    aux[:3],
                    aux[:4] + [b"\x01"] + aux[5:],
                    aux[:4] + [struct.pack(">I", 9)] + aux[5:],
                    [legacy.CHUNK_READY_TAG, b"5", b"0", b"0", b"1", b"writer"],
                ],
                [mori_legacy.GUARD, b"7", b"1", b"0", b""],
                KvStatus(room=7, status=1, prefill_rank=0),
            ),
        }
        fake_engine = SimpleNamespace(unpack=lambda b: SimpleNamespace(key=b.decode()))
        with patch.object(mori_legacy, "EngineDesc", fake_engine):
            for name, (parse, bad, good, expected) in cases.items():
                with self.subTest(name):
                    handled = []
                    records = self._serve(manager, parse, [*bad, good], handled.append)
                    self.assertEqual(handled, [expected])
                    self.assertEqual(len(records), len(bad))
                    for record in records:
                        self.assertIn(
                            "Dropping a PD control message", record.getMessage()
                        )
                        self.assertIsNone(record.exc_info)

    def test_a_failing_handler_does_not_end_the_listener(self):
        """A handler error, such as a decode the prefill rejects at REGISTER, is
        logged and the listener still serves the next message."""
        manager = self._manager()
        handled = []

        def handle(body):
            if body.room == 1:
                raise RuntimeError("rejected")
            handled.append(body)

        self._serve(
            manager,
            manager._parse_prefill_inbound,
            [[legacy.ABORT_TAG, b"1"], [legacy.ABORT_TAG, b"2"]],
            handle,
        )
        self.assertEqual(handled, [AbortNotification(room=2)])

    def test_import_registration_unpacks_descriptors_and_preserves_none_state(self):
        """MoriTransport.import_registration unpacks engine and buffer blobs
        without calling MemoryDesc.unpack on an elided None state buffer."""
        from sglang.srt.disaggregation.mori import transport as mori_transport

        engine = Mock()
        engine.get_engine_desc.return_value = SimpleNamespace(key="local")
        transport = mori_transport.MoriTransport(engine=engine)
        fake_engine = SimpleNamespace(unpack=lambda b: ("engine", b))
        fake_mem = SimpleNamespace(unpack=lambda b: ("mem", b))
        with (
            patch.object(mori_transport, "EngineDesc", fake_engine),
            patch.object(mori_transport, "MemoryDesc", fake_mem),
        ):
            remote = transport.import_registration(
                engine_desc=b"peer-engine",
                descs={"kv": b"kv0", "elided": None},
            )

        engine.register_remote_engine.assert_called_once_with(
            ("engine", b"peer-engine")
        )
        self.assertEqual(remote.descs, {"kv": ("mem", b"kv0"), "elided": None})

        # Unpack every MemoryDesc before mutating the engine with a remote peer.
        engine.register_remote_engine.reset_mock()
        bad_mem = SimpleNamespace(
            unpack=Mock(side_effect=ValueError("corrupt mem desc"))
        )
        with (
            patch.object(mori_transport, "EngineDesc", fake_engine),
            patch.object(mori_transport, "MemoryDesc", bad_mem),
        ):
            with self.assertRaisesRegex(ValueError, "corrupt mem desc"):
                transport.import_registration(
                    engine_desc=b"peer-engine", descs={"kv": b"bad"}
                )
        engine.register_remote_engine.assert_not_called()


class _FakeMoriDesc(msgspec.Struct, frozen=True):
    """Stands in for mori.io's EngineDesc: unpack keeps the packed bytes as
    the engine key."""

    packed: bytes

    @classmethod
    def unpack(cls, packed: bytes) -> "_FakeMoriDesc":
        return cls(packed)

    @property
    def key(self) -> str:
        return self.packed.decode()


class TestMoriWireHv1Tv1(_MoriTestCase):
    """Mori's (hv1, tv1) frames parse to what its frozen legacy frames do."""

    HV1_TV1 = WireVersion(header_ver=1, transport_ver=1)

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from sglang.srt.disaggregation.mori.buffers import BufferKeys as MoriKeys
        from sglang.srt.disaggregation.mori.wire import v1 as mori_v1

        cls.mori_keys = MoriKeys
        cls.mori_v1 = mori_v1
        for module in (cls.mori_legacy, mori_v1):
            patcher = patch.object(module, "EngineDesc", _FakeMoriDesc)
            patcher.start()
            cls.addClassCleanup(patcher.stop)

    def _manager(self):
        manager = object.__new__(self.mori_conn.MoriKVManager)
        manager.kv_args = SimpleNamespace(
            gpu_id=3,
            engine_rank=1,
            kv_item_lens=[64, 64],
            aux_item_lens=[64],
            state_item_lens=[[8, 16]],
            state_dim_per_tensor=[[1, 2]],
            state_layer_ids=[[0, 1]],
            kv_layer_ids=[0, 1],
        )
        keys = self.mori_keys.for_buffers(
            [0x1000, 0x2000], [0x3000], [[0x4000, 0x5000]]
        )
        manager._local_keys = keys
        # The second state buffer is zero-length, so it has no MemoryDesc.
        descs = {
            keys.kv[0]: b"kv0",
            keys.kv[1]: b"kv1",
            keys.aux[0]: b"aux0",
            keys.state[0][0]: b"state0",
            keys.state[0][1]: None,
        }
        manager.transport = SimpleNamespace(
            engine_key="decode-engine",
            engine_desc_blob=b"decode-engine",
            mem_desc_blobs=lambda buffer_keys: [descs[key] for key in buffer_keys],
        )
        manager.attn_tp_size = 2
        manager.dcp_size = 2
        manager.dcp_rank = 1
        manager.local_ip = "10.0.0.2"
        manager.rank_port = 7000
        manager.enable_deferred_decode_kv_release = False
        manager._peer_engines = {}
        manager.wire_codec = WireCodec(
            transport=TransportId.MORI,
            versions=self.mori_conn.MoriKVManager.supported_versions,
            bodies=self.mori_conn.MoriKVManager.wire_bodies,
        )
        return manager

    def test_registration_is_the_same_in_both_versions(self):
        manager = self._manager()
        manager._add_remote_peer = Mock()
        infos = []
        for version in (LEGACY_WIRE, self.HV1_TV1):
            frames = manager.build_registration_frames(version=version)
            info = manager._parse_prefill_inbound(frames)
            self.assertIsInstance(info, self.mori_conn.KVArgsRegisterInfo)
            self.assertEqual(manager.peer_wire_version("10.0.0.2", 7000), version)
            manager._on_prefill_inbound(info)
            infos.append(info)
        # Mori prefill never reads gpu_id; tv1 omits it from MoriExport.
        self.assertEqual(infos[0].gpu_id, 3)
        self.assertIsNone(infos[1].gpu_id)
        self.assertEqual(dataclasses.replace(infos[0], gpu_id=None), infos[1])
        # An hv1 TRANSFER from this rank resolves to its engine key once
        # _add_remote_peer accepts the registration.
        self.assertEqual(manager._peer_engines, {("10.0.0.2", 7000): "decode-engine"})
        info = infos[1]
        self.assertEqual(info.engine_key, "decode-engine")
        self.assertEqual(info.engine_desc, b"decode-engine")
        self.assertEqual(info.dst_kv_mem_descs, [b"kv0", b"kv1"])
        self.assertEqual(info.dst_aux_mem_descs, [b"aux0"])
        self.assertEqual(info.dst_aux_item_lens, [64])
        self.assertEqual(info.dst_state_mem_descs, [[b"state0", None]])
        self.assertEqual((info.decode_tp_size, info.decode_tp_rank), (2, 1))
        self.assertEqual((info.dst_dcp_size, info.dst_dcp_rank), (2, 1))

    def test_rejected_register_leaves_peer_unregistered(self):
        """A decode whose hv1 REGISTER fails in _add_remote_peer must not enter
        _peer_engines or overwrite an earlier valid mapping, so its hv1
        TRANSFER fails through drop_from_unregistered."""
        manager = self._manager()
        manager._add_remote_peer = Mock(side_effect=RuntimeError("KV geometry differs"))
        manager.drop_from_unregistered = Mock()
        register_frames = manager.build_registration_frames(version=self.HV1_TV1)
        transfer_frames = manager.build_transfer_frames(
            version=self.HV1_TV1,
            bootstrap_room=5,
            required_dst_info_num=1,
            kv_indices=np.array([1], dtype=np.int32),
            aux_index=0,
            state_indices=None,
            decode_prefix_len=None,
            is_dummy=False,
        )
        self._serve(
            manager,
            manager._parse_prefill_inbound,
            [register_frames, transfer_frames],
            manager._on_prefill_inbound,
        )
        self.assertEqual(manager._peer_engines, {})
        (dropped,), _ = manager.drop_from_unregistered.call_args
        self.assertEqual(
            (dropped.room, dropped.host, dropped.port), (5, "10.0.0.2", 7000)
        )

        # A failing re-registration on the same address keeps the prior mapping.
        manager._peer_engines[("10.0.0.2", 7000)] = "existing-engine"
        self._serve(
            manager,
            manager._parse_prefill_inbound,
            [register_frames],
            manager._on_prefill_inbound,
        )
        self.assertEqual(manager._peer_engines, {("10.0.0.2", 7000): "existing-engine"})

    def test_transfer_is_the_same_in_both_versions(self):
        manager = self._manager()
        manager._peer_engines = {("10.0.0.2", 7000): "decode-engine"}
        fields = dict(
            bootstrap_room=2**63 - 5,
            required_dst_info_num=2,
            kv_indices=np.array([3, 4, 5], dtype=np.int32),
            aux_index=7,
            # A component with no indices travels as an empty list in both.
            state_indices=[[9], None, [1, 2]],
            device_kv_indices=np.array([8], dtype=np.int32),
        )

        def parse(version, **more):
            frames = manager.build_transfer_frames(version=version, **fields, **more)
            return frames, manager._parse_prefill_inbound(frames)

        for is_dummy, decode_prefix_len in ((False, 128), (False, None), (True, None)):
            with self.subTest(is_dummy=is_dummy, decode_prefix_len=decode_prefix_len):
                (_, legacy_info), (tv1_frames, tv1_info) = (
                    parse(
                        version, is_dummy=is_dummy, decode_prefix_len=decode_prefix_len
                    )
                    for version in (LEGACY_WIRE, self.HV1_TV1)
                )
                for info in (legacy_info, tv1_info):
                    self.assertIsInstance(info, self.mori_conn.TransferInfo)
                    self.assertEqual(
                        (info.room, info.endpoint, info.dst_port, info.engine_key),
                        (2**63 - 5, "10.0.0.2", 7000, "decode-engine"),
                    )
                    self.assertEqual(info.is_dummy, is_dummy)
                    self.assertEqual(info.decode_prefix_len, decode_prefix_len)
                    self.assertEqual(info.required_dst_info_num, 2)
                self.assertEqual(
                    legacy_info.dst_kv_indices.tolist(),
                    tv1_info.dst_kv_indices.tolist(),
                )
                self.assertEqual(legacy_info.dst_aux_index, tv1_info.dst_aux_index)
                self.assertEqual(
                    [indices.tolist() for indices in legacy_info.dst_state_indices],
                    [indices.tolist() for indices in tv1_info.dst_state_indices],
                )
                if not is_dummy:
                    # State blobs are read as zero-copy views over the ZMQ frames.
                    for indices, blob in zip(
                        tv1_info.dst_state_indices, tv1_frames[2:], strict=True
                    ):
                        self.assertIs(indices.base, blob)
        # A legacy TRANSFER has no dummy flag, so a dummy rank with a decode
        # prefix parses as not dummy there; hv1 carries the flag.
        _, tv1_info = parse(self.HV1_TV1, is_dummy=True, decode_prefix_len=128)
        self.assertTrue(tv1_info.is_dummy)
        self.assertEqual(tv1_info.dst_aux_index, -1)

    def test_aux_data_is_the_same_in_both_versions(self):
        """A prefill sends AUX_DATA in the version its decode peer last spoke."""
        manager = self._manager()
        sent = []
        manager._send_multipart_locked = lambda endpoint, parts, is_ipv6=False: (
            sent.append(parts)
        )
        auxes = []
        for version in (LEGACY_WIRE, self.HV1_TV1):
            manager.note_peer_wire_version("10.0.0.3", 7100, version)
            manager._send_aux_data_to_endpoint(
                remote="10.0.0.3",
                dst_port=7100,
                room=42,
                buffer_index=1,
                aux_index=9,
                data=b"\x00row",
            )
            self.assertEqual(has_wire_header(sent[-1][0]), version.header_ver > 0)
            auxes.append(manager._parse_decode_inbound(sent[-1]))
        self.assertEqual(auxes[0], auxes[1])
        self.assertEqual(
            auxes[1],
            self.mori_legacy.AuxData(
                room=42, buffer_index=1, aux_index=9, data=b"\x00row"
            ),
        )

    def test_hv1_bytes_are_pinned(self):
        """The exact frames Mori's hv1/tv1 puts on the wire, which a round trip
        alone does not catch a change to when both of its ends move together."""
        manager = self._manager()
        sent = []
        manager._send_multipart_locked = lambda endpoint, parts, is_ipv6=False: (
            sent.append(parts)
        )
        manager.note_peer_wire_version("10.0.0.3", 7100, self.HV1_TV1)
        manager._send_aux_data_to_endpoint(
            remote="10.0.0.3",
            dst_port=7100,
            room=42,
            buffer_index=1,
            aux_index=9,
            data=b"\x00row",
        )
        frames = {
            "REGISTER": manager.build_registration_frames(version=self.HV1_TV1),
            "TRANSFER": manager.build_transfer_frames(
                version=self.HV1_TV1,
                bootstrap_room=2**63 - 5,
                required_dst_info_num=2,
                kv_indices=np.array([3, 4, 5], dtype=np.int32),
                aux_index=7,
                state_indices=[[9], None, [1, 2]],
                decode_prefix_len=128,
                is_dummy=False,
                device_kv_indices=np.array([8], dtype=np.int32),
            ),
            "AUX_DATA": sent[0],
        }
        # Header: marker, Header Ver 1, Mori, Msg Type, Transport Ver 1,
        # Reserved; then the msgpack body, then one frame per blob. Mori drops
        # device KV indices, and a zero-length state buffer exports nil.
        expected = {
            "REGISTER": [
                "ff 01 03 01 0001 0000"
                " dc0016 a831302e302e302e32 cd1b58 00 01 02 40 02 01 9102"
                " 90 9140 91920810 91920102 920001 91920001 02 01 c2 c0 c3 00 90",
                "92 c40d6465636f64652d656e67696e65"
                " 95 c4036b7630 c4036b7631 c40461757830 c406737461746530 c0",
            ],
            "TRANSFER": [
                "ff 01 03 02 0001 0000"
                " 9a cf7ffffffffffffffb a831302e302e302e32 cd1b58 02 c2 00 07"
                " 93010203 cc80 c0",
                "03000000 04000000 05000000",
                "09000000",
                "",
                "01000000 02000000",
            ],
            "AUX_DATA": ["ff 01 03 0a 0001 0000 94 2a 01 09 00", "00726f77"],
        }
        for name, sent_frames in frames.items():
            with self.subTest(name):
                self.assertEqual(
                    [frame.hex() for frame in sent_frames],
                    [bytes.fromhex(frame).hex() for frame in expected[name]],
                )

    def test_malformed_message_is_dropped(self):
        """An hv1 message that does not decode, or a REGISTER whose export does
        not match its counts, is dropped and the control thread keeps serving;
        an hv1 TRANSFER from a rank with no hv1 REGISTER fails its room."""
        manager = self._manager()
        mori_v1 = self.mori_v1
        body, (export_blob,) = mori_v1.encode_register(manager._registration())
        export = mori_v1.decode_export(export_blob)

        def register(export=export, **fields):
            return manager.wire_codec.encode(
                msgspec.structs.replace(body, **fields),
                version=self.HV1_TV1,
                blobs=[mori_v1.encode_export(export)],
            )

        def with_descs(*mem_descs):
            return register(export=msgspec.structs.replace(export, mem_descs=mem_descs))

        transfer_body, transfer_blobs = common_v1.encode_transfer(
            room=5,
            host="10.0.0.2",
            port=7000,
            kv_indices=np.array([1], dtype=np.int32),
            aux_index=0,
            state_indices=[[9]],
            required_dst_info_num=1,
            decode_prefix_len=None,
            is_dummy=False,
        )

        def bad_transfer(*, blobs=transfer_blobs, **fields):
            return manager.wire_codec.encode(
                msgspec.structs.replace(transfer_body, **fields),
                version=self.HV1_TV1,
                blobs=blobs,
            )

        bad_registers = {
            # decode_ip is the lone byte 0xEB, which is not UTF-8.
            "abort_not_utf8": [
                bytes.fromhex("ff 01 03 04 0001 0000 94 01 a1eb cd1b58 c0")
            ],
            "export_missing": register()[:1],
            "export_not_msgpack": register()[:1] + [b"\xc1"],
            "descs_count": register(num_kv_buffers=3),
            # The total still matches, so only the sign rejects it.
            "negative_count": register(num_kv_buffers=4, num_aux_buffers=-1),
            "kv_without_desc": with_descs(b"kv0", None, b"aux0", b"state0", None),
            "aux_without_desc": with_descs(b"kv0", b"kv1", None, b"state0", None),
        }
        bad_transfers = {
            "transfer_no_kv": bad_transfer(kv_indices=None),
            "transfer_no_aux": bad_transfer(aux_index=None),
            "transfer_bad_state_ref": bad_transfer(state_indices=[5]),
            "transfer_misaligned_state": bad_transfer(
                blobs=[transfer_blobs[0], b"\x01"]
            ),
        }
        good = manager.wire_codec.encode(
            AbortNotification(room=2), version=self.HV1_TV1
        )
        for name, msg in bad_registers.items():
            with self.subTest(name):
                manager._peer_engines = {}
                handled = []
                records = self._serve(
                    manager, manager._parse_prefill_inbound, [msg, good], handled.append
                )
                self.assertEqual(handled, [AbortNotification(room=2)])
                self.assertEqual(manager._peer_engines, {})
                for record in records:
                    self.assertIn("Dropping a PD control message", record.getMessage())
                    self.assertIsNone(record.exc_info)

        for name, msg in bad_transfers.items():
            with self.subTest(name):
                manager._peer_engines = {("10.0.0.2", 7000): "decode-engine"}
                handled = []
                records = self._serve(
                    manager, manager._parse_prefill_inbound, [msg, good], handled.append
                )
                self.assertEqual(handled, [AbortNotification(room=2)])
                for record in records:
                    self.assertIn("Dropping a PD control message", record.getMessage())
                    self.assertIsNone(record.exc_info)

        manager._peer_engines = {}
        manager.drop_from_unregistered = Mock()
        transfer = manager.build_transfer_frames(
            version=self.HV1_TV1,
            bootstrap_room=5,
            required_dst_info_num=1,
            kv_indices=np.array([1], dtype=np.int32),
            aux_index=0,
            state_indices=None,
            decode_prefix_len=None,
            is_dummy=False,
        )
        self.assertIsNone(manager._parse_prefill_inbound(transfer))
        (dropped,), _ = manager.drop_from_unregistered.call_args
        self.assertEqual(
            (dropped.room, dropped.host, dropped.port), (5, "10.0.0.2", 7000)
        )

    def test_tv1_export_is_frozen(self):
        """Mori's Transport Ver 1 (tv1) is on the wire: it speaks the shared tv1
        bodies and AUX_DATA, whose schema the Mooncake test pins, plus its own
        export. Change either with a new Transport Ver."""
        self.assertEqual(
            self.mori_conn.MoriKVManager.wire_bodies,
            {**common_v1.shared_bodies(1), (MsgType.AUX_DATA, 1): WireAuxData},
        )
        self.assertEqual(
            _describe_wire_struct(self.mori_v1.MoriExport),
            [
                "engine_desc: bytes",
                "mem_descs: List[Optional[bytes]]",
            ],
        )


class TestEagleDsaSeedTransfer(CustomTestCase):
    @staticmethod
    def _make_req(
        seed,
        metadata_buffer_index=0,
        sampling_mask=None,
        sampling_logprobs=None,
        sampling_logprobs_mode="support",
    ):
        sampling_mask_rows = None
        if sampling_mask is not None:
            sampling_mask_rows = SamplingMaskRows()
            sampling_mask_rows.append(
                np.array(sampling_mask, np.int32),
                np.array(sampling_logprobs, np.float32),
            )
        return SimpleNamespace(
            metadata_buffer_index=metadata_buffer_index,
            output_ids=[101],
            customized_info=None,
            cached_tokens=0,
            cached_tokens_device=0,
            cached_tokens_host=0,
            cached_tokens_storage=0,
            get_mm_token_counts=lambda: (0, 0, 0),
            multimodal_inputs=None,
            return_logprob=False,
            return_sampling_mask=sampling_mask is not None,
            sampling_logprobs_mode=sampling_logprobs_mode,
            sampling_mask_rows=sampling_mask_rows,
            hidden_states_tensor=torch.tensor([1.0, 2.0]),
            output_topk_p=torch.tensor([1.0]),
            output_topk_index=torch.tensor([7]),
            output_dsa_topk_indices=seed,
            bootstrap_room=9,
        )

    @staticmethod
    def _make_buffers():
        return MetadataBuffers(
            size=2,
            hidden_size=2,
            hidden_states_dtype=torch.float32,
            max_sampling_mask_tokens=16,
            output_dsa_topk_indices_dim=3,
        )

    def test_metadata_buffer_copies_seed_and_uses_invalid_sentinel(self):
        buffers = self._make_buffers()
        seed = torch.tensor([4, 5, 6], dtype=torch.int32)
        buffers.set_buf(self._make_req(seed))
        buffers.set_buf(self._make_req(None, metadata_buffer_index=1))

        self.assertTrue(
            torch.equal(
                buffers.output_dsa_topk_indices[0],
                seed.to(buffers.output_dsa_topk_indices.device),
            )
        )
        self.assertEqual(buffers.output_dsa_topk_indices[1].tolist(), [-1, -1, -1])
        ptrs, data_lens, item_lens = buffers.get_buf_infos()
        self.assertEqual(ptrs[-2], buffers.output_dsa_topk_indices.data_ptr())
        self.assertEqual(data_lens[-2], buffers.output_dsa_topk_indices.nbytes)
        self.assertEqual(item_lens[-2], buffers.output_dsa_topk_indices[0].nbytes)

        with envs.SGLANG_DISAGG_CUSTOMIZED_INFO_MAX_BYTES.override(4096):
            buffers = self._make_buffers()
        req = self._make_req(None)
        for value in (None, {}):
            with self.subTest(customized_info=value):
                req.customized_info = {"scores": [0.25]}
                buffers.set_buf(req)
                req.customized_info = value
                buffers.set_buf(req)
                self.assertEqual(buffers.get_customized_info(0), value)

    def test_metadata_buffer_takes_an_early_sent_first_token(self):
        # A PP early send writes the sampled token before the result appends it.
        buffers = self._make_buffers()
        req = self._make_req(None)
        req.output_ids = []
        buffers.set_buf(req, first_output_id=7)
        self.assertEqual(int(buffers.output_ids[0][0]), 7)
        req.output_ids = [101]
        buffers.set_buf(req)
        self.assertEqual(int(buffers.output_ids[0][0]), 101)

    def test_customized_info_capacity_override_and_overflow(self):
        with patch.dict(os.environ, SGLANG_DISAGG_CUSTOMIZED_INFO_MAX_BYTES="8192"):
            buffers = self._make_buffers()
        req = self._make_req(None)
        req.customized_info = {"payload": ["x" * 5000]}
        buffers.set_buf(req)
        self.assertEqual(buffers.get_customized_info(0), req.customized_info)
        req.customized_info = {"payload": ["x" * 8192]}
        with self.assertRaisesRegex(ValueError, "exceeds disaggregation"):
            buffers.set_buf(req)

    def test_customized_info_tensor_roundtrip(self):
        with envs.SGLANG_DISAGG_CUSTOMIZED_INFO_MAX_BYTES.override(4096):
            buffers = self._make_buffers()
        req = self._make_req(None)
        tensor = torch.tensor([0.25, 0.5], dtype=torch.bfloat16, requires_grad=True)
        req.customized_info = {"tensor": [tensor]}
        buffers.set_buf(req)
        restored = buffers.get_customized_info(0)["tensor"][0]
        torch.testing.assert_close(restored, tensor.detach())
        self.assertEqual(restored.device.type, "cpu")

    def _sampling_mask_buffers(self, max_sampling_mask_tokens):
        return MetadataBuffers(
            size=1,
            hidden_size=2,
            hidden_states_dtype=torch.float32,
            max_sampling_mask_tokens=max_sampling_mask_tokens,
        )

    def test_sampling_mask_metadata_is_opt_in(self):
        """Disabled masks stay off the wire; enabled masks round-trip at capacity."""
        schemas = []
        for enabled in (False, True):
            with (
                self.subTest(enabled=enabled),
                envs.SGLANG_ENABLE_DISAGG_SAMPLING_MASK.override(enabled),
            ):
                buffers = self._sampling_mask_buffers(max_sampling_mask_tokens=3)
                buffers.set_buf(
                    self._make_req(
                        None,
                        sampling_mask=[7, 8, 9] if enabled else None,
                        sampling_logprobs=[-1.25, -1.5, -2.0] if enabled else None,
                    )
                )
                schemas.append(buffers.get_buf_infos())
                if enabled:
                    self.assertEqual(
                        buffers.output_token_sampling_mask_idx.shape, (1, 3)
                    )
                    length, mask, logprobs = buffers.get_buf(0)[6:9]
                    self.assertEqual(length[0].item(), 3)
                    self.assertEqual(mask.tolist(), [7, 8, 9])
                    self.assertEqual(logprobs.tolist(), [-1.25, -1.5, -2.0])
                else:
                    self.assertIsNone(buffers.output_token_sampling_mask_len)
                    self.assertIsNone(buffers.output_token_sampling_mask_idx)
                    self.assertIsNone(buffers.output_token_sampling_logprobs)
                    self.assertEqual(buffers.get_buf(0)[6:9], (None, None, None))
        disabled_ptrs, _, disabled_sizes = schemas[0]
        enabled_ptrs, _, enabled_sizes = schemas[1]
        self.assertEqual(len(enabled_ptrs) - len(disabled_ptrs), 3)
        self.assertEqual(sum(enabled_sizes) - sum(disabled_sizes), 2 * 3 * 4 + 64)

    def test_sampling_mask_selected_logprob_uses_first_metadata_slot(self):
        with envs.SGLANG_ENABLE_DISAGG_SAMPLING_MASK.override(True):
            buffers = self._sampling_mask_buffers(max_sampling_mask_tokens=3)
            buffers.set_buf(
                self._make_req(
                    None,
                    sampling_mask=[7, 8, 9],
                    sampling_logprobs=[-0.5],
                    sampling_logprobs_mode="selected",
                )
            )
            length, mask, logprobs = buffers.get_buf(0)[6:9]
            self.assertEqual(length[0].item(), 3)
            self.assertEqual(mask.tolist(), [7, 8, 9])
            self.assertEqual(logprobs[0].item(), -0.5)

    def test_sampling_mask_row_reaches_decode_unchanged(self):
        """The prefill worker's first-token row is the row the decode worker streams."""
        for mode, logprobs, expected in (
            ("support", [-1.25, -1.5, -2.0], [[-1.25, -1.5, -2.0]]),
            ("selected", [-0.5], [-0.5]),
        ):
            with (
                self.subTest(sampling_logprobs_mode=mode),
                envs.SGLANG_ENABLE_DISAGG_SAMPLING_MASK.override(True),
            ):
                buffers = self._sampling_mask_buffers(max_sampling_mask_tokens=4)
                buffers.set_buf(
                    self._make_req(
                        None,
                        sampling_mask=[7, 8, 9],
                        sampling_logprobs=logprobs,
                        sampling_logprobs_mode=mode,
                    )
                )
                fields = dict.fromkeys(
                    f.name for f in dataclasses.fields(SchedulerBatchResultProcessor)
                )
                fields["model_config"] = SimpleNamespace(
                    self_opened_think_start_ids=None,
                    think_end_ids=None,
                    think_end_lookahead_id=None,
                    think_start_ids=None,
                    think_implicit_end_ids=None,
                    request_selectable_think_end_id_sequences=None,
                )
                queue = DecodeTransferQueue.__new__(DecodeTransferQueue)
                queue.scheduler = SimpleNamespace(
                    kv_checksum_computer=None,
                    batch_result_processor=SchedulerBatchResultProcessor(**fields),
                )
                queue.spec_algorithm = SimpleNamespace(is_none=lambda: True)
                queue.metadata_buffers = buffers
                req = SimpleNamespace(
                    rid="r0",
                    bootstrap_host="127.0.0.1",
                    bootstrap_room=9,
                    output_ids=[],
                    grammar=None,
                    require_reasoning=False,
                    _is_reasoning_over=True,
                    return_logprob=False,
                    return_sampling_mask=True,
                    sampling_logprobs_mode=mode,
                    sampling_mask_rows=SamplingMaskRows(),
                    time_stats=SimpleNamespace(set_wait_queue_entry_time=lambda: None),
                )

                queue._commit_transfer_to_req(
                    DecodeRequest(
                        req=req,
                        kv_receiver=SimpleNamespace(clear=lambda: None),
                        metadata_buffer_index=0,
                    )
                )

                self.assertEqual(req.output_ids, [101])
                self.assertEqual(
                    req.sampling_mask_rows.take().to_lists(
                        support_logprobs=mode == "support"
                    ),
                    ([[7, 8, 9]], expected),
                )

    def test_rebootstrap_commit_keeps_emitted_output(self):
        """A PD rebootstrap with output keeps its output ids and their sampling-mask
        rows; the prefill worker's fresh token and row are dropped."""
        with (
            envs.SGLANG_ENABLE_DISAGG_SAMPLING_MASK.override(True),
            envs.SGLANG_DISAGG_CUSTOMIZED_INFO_MAX_BYTES.override(4096),
        ):
            buffers = self._sampling_mask_buffers(max_sampling_mask_tokens=4)
            prefill_req = self._make_req(
                None,
                sampling_mask=[7, 8, 9],
                sampling_logprobs=[-1.25, -1.5, -2.0],
            )
            prefill_req.customized_info = {"token_ids": [101]}
            buffers.set_buf(prefill_req)
            queue = DecodeTransferQueue.__new__(DecodeTransferQueue)
            tail = {}
            queue._on_disagg_decode_commit = tail.update
            queue.scheduler = SimpleNamespace(
                kv_checksum_computer=None,
                batch_result_processor=SimpleNamespace(
                    _maybe_update_reasoning_tokens=lambda req, token_id: None
                ),
            )
            queue.spec_algorithm = SimpleNamespace(is_none=lambda: True)
            queue.metadata_buffers = buffers
            sampling_mask_rows = SamplingMaskRows()
            sampling_mask_rows.append(
                np.array([5, 1], np.int32), np.array([-0.5, -2.25], np.float32)
            )
            sampling_mask_rows.append(
                np.array([6, 2], np.int32), np.array([-0.25, -1.75], np.float32)
            )
            req = SimpleNamespace(
                kv=SimpleNamespace(req_pool_idx=2),
                origin_input_ids=range(67),
                rid="r0",
                bootstrap_host="127.0.0.1",
                bootstrap_room=9,
                output_ids=[5, 6],
                customized_info={"token_ids": [5, 6]},
                return_logprob=False,
                return_sampling_mask=True,
                sampling_logprobs_mode="support",
                sampling_mask_rows=sampling_mask_rows,
                time_stats=SimpleNamespace(set_wait_queue_entry_time=lambda: None),
            )

            queue._commit_transfer_to_req(
                DecodeRequest(
                    req=req,
                    kv_receiver=SimpleNamespace(clear=lambda: None),
                    metadata_buffer_index=0,
                    is_rebootstrap=True,
                )
            )

            self.assertEqual(tail, dict(slot=2, seq_len=68, is_fake_transfer=False))
            self.assertEqual(req.output_ids, [5, 6])
            self.assertEqual(req.customized_info, {"token_ids": [5, 6]})
            self.assertEqual(
                req.sampling_mask_rows.take().to_lists(support_logprobs=True),
                ([[5, 1], [6, 2]], [[-0.5, -2.25], [-0.25, -1.75]]),
            )

    @staticmethod
    def _shared_index_config():
        return SimpleNamespace(
            hf_config=SimpleNamespace(
                architectures=["GlmMoeDsaForCausalLM"],
                index_share_for_mtp_iteration=True,
                index_topk=3,
            ),
        )

    @staticmethod
    def _make_future_map(pool_size: int = 8) -> FutureMap:
        return FutureMap(
            device="cpu",
            spec_algo=SpeculativeAlgorithm.EAGLE,
            req_to_token_pool=SimpleNamespace(
                req_to_token=torch.zeros((pool_size, 4), dtype=torch.int32)
            ),
        )

    def test_decode_input_requires_valid_seed_for_every_request(self):
        seeds = (
            torch.tensor([1, 2, 3], dtype=torch.int32),
            torch.tensor([4, 5, 6], dtype=torch.int32),
        )
        req_pool_indices = torch.tensor([0, 1], dtype=torch.int64)
        batch = SimpleNamespace(
            reqs=[self._make_req(seed) for seed in seeds],
            device="cpu",
            model_config=self._shared_index_config(),
            req_pool_indices=req_pool_indices,
            req_pool_indices_cpu=req_pool_indices,
        )
        # The draft-input shape comes from the spec bag.
        override = get_context().override_server_args(
            speculative_eagle_topk=1,
            speculative_num_steps=5,
            enable_multi_layer_eagle=False,
            disable_overlap_schedule=True,
        )
        override.install()
        self.addCleanup(override.restore)
        last_tokens = torch.tensor([11, 12], dtype=torch.int64)
        future_map = self._make_future_map()

        draft_input = build_eagle_disagg_draft_input(batch, last_tokens, future_map)
        self.assertTrue(torch.equal(draft_input.dsa_topk_indices, torch.stack(seeds)))
        self.assertTrue(draft_input.cuda_graph_compatible)

        for invalid_seed in (
            None,
            torch.full((3,), -1, dtype=torch.int32),
        ):
            batch.reqs[1].output_dsa_topk_indices = invalid_seed
            draft_input = build_eagle_disagg_draft_input(batch, last_tokens, future_map)
            self.assertIsNone(draft_input.dsa_topk_indices)
            # A model that shares the DSA index across MTP iterations cannot run
            # the captured graph without a seed, so the draft must fall back to
            # eager on every DP rank -- not just the ranks missing the seed.
            self.assertFalse(draft_input.cuda_graph_compatible)

    def _enable_eagle_decode(self):
        override = get_context().override_server_args(
            speculative_eagle_topk=1,
            speculative_num_steps=5,
            enable_multi_layer_eagle=False,
            disable_overlap_schedule=True,
            disaggregation_mode="decode",
            enable_hisparse=False,
        )
        override.install()
        self.addCleanup(override.restore)

    def test_pd_decode_fused_topk_remaps_wire_positions_to_local_slots(self):
        wire_positions = (
            torch.tensor([2, 0, -1], dtype=torch.int32),
            torch.tensor([1, 3, -1], dtype=torch.int32),
        )
        req_to_token = torch.tensor(
            [
                [0, 0, 0, 0],
                [700, 801, 902, 990],
                [410, 420, 430, 440],
                [101, 205, 309, 450],
            ],
            dtype=torch.int32,
        )
        req_pool_indices = torch.tensor([3, 1], dtype=torch.int64)
        batch = SimpleNamespace(
            reqs=[self._make_req(seed) for seed in wire_positions],
            device="cpu",
            model_config=self._shared_index_config(),
            req_pool_indices=req_pool_indices,
            req_pool_indices_cpu=req_pool_indices,
            req_to_token_pool=SimpleNamespace(
                req_to_token=req_to_token, row_width=req_to_token.shape[1]
            ),
            seq_lens=torch.tensor([4, 4], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([4, 4], dtype=torch.int64),
        )
        self._enable_eagle_decode()
        future_map = self._make_future_map()

        local_slots = [[309, 101, -1], [801, 990, -1]]
        unremapped = [[2, 0, -1], [1, 3, -1]]
        for platform, cuda, hip, fused, expected in (
            ("cuda", True, False, True, local_slots),
            ("hip", False, True, True, local_slots),
            # Everything that is neither CUDA nor ROCm -- NPU in particular --
            # still declines the seed, so fusion stays off and the wire
            # positions are passed through unremapped.
            ("other", False, False, False, unremapped),
        ):
            with (
                self.subTest(platform=platform),
                envs.SGLANG_DSA_FUSE_TOPK.override(True),
                patch(
                    "sglang.srt.layers.attention.dsa.utils.is_cuda", return_value=cuda
                ),
                patch("sglang.srt.layers.attention.dsa.utils.is_hip", return_value=hip),
            ):
                self.assertEqual(
                    should_use_dsa_fused_topk(seed_dsa_topk_from_draft_extend=True),
                    fused,
                )
                draft_input = build_eagle_disagg_draft_input(
                    batch, torch.tensor([11, 12], dtype=torch.int64), future_map
                )

                self.assertEqual(draft_input.dsa_topk_indices.tolist(), expected)

    def test_pd_decode_fused_topk_drops_seed_past_request_length(self):
        # Whether the batch keeps its seed is decided on the host before the
        # device remap runs; it must agree with the rows the remap invalidates.
        req_to_token = torch.tensor(
            [[0, 0, 0, 0], [700, 801, 902, 990]], dtype=torch.int32
        )
        req_pool_indices = torch.tensor([1, 1], dtype=torch.int64)
        batch = SimpleNamespace(
            reqs=[
                self._make_req(torch.tensor([1, 0, -1], dtype=torch.int32)),
                self._make_req(torch.tensor([0, 3, -1], dtype=torch.int32)),
            ],
            device="cpu",
            model_config=self._shared_index_config(),
            req_pool_indices=req_pool_indices,
            req_pool_indices_cpu=req_pool_indices,
            req_to_token_pool=SimpleNamespace(
                req_to_token=req_to_token, row_width=req_to_token.shape[1]
            ),
            seq_lens=torch.tensor([4, 3], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([4, 3], dtype=torch.int64),
        )
        self._enable_eagle_decode()
        future_map = self._make_future_map()

        with (
            envs.SGLANG_DSA_FUSE_TOPK.override(True),
            patch("sglang.srt.layers.attention.dsa.utils.is_cuda", return_value=True),
        ):
            draft_input = build_eagle_disagg_draft_input(
                batch, torch.tensor([11, 12], dtype=torch.int64), future_map
            )
            self.assertIsNone(draft_input.dsa_topk_indices)
            self.assertTrue(draft_input.cuda_graph_compatible)

            with envs.SGLANG_ENABLE_EAGLE_DRAFT_NOSEED_CUDA_GRAPH.override(False):
                draft_input = build_eagle_disagg_draft_input(
                    batch, torch.tensor([11, 12], dtype=torch.int64), future_map
                )
            self.assertIsNone(draft_input.dsa_topk_indices)
            self.assertFalse(draft_input.cuda_graph_compatible)


class TestDSV4C128StateIndices(unittest.TestCase):
    def test_offline_partial_boundary_uses_request_local_page(self):
        np.testing.assert_array_equal(
            request_scoped_state_transfer_indices(
                7, 129, ratio=128, online=False, ring_size=256
            ),
            np.array([15], dtype=np.int32),
        )


class TestStateTypeSendPaths(_MoriTestCase):
    """Each state type reaches a send path on each backend. Mooncake and Ascend
    silently drop unhandled types. NIXL and MORI fail the request. Explicitly
    name unsupported types so a new type requires a decision on every backend."""

    def test_every_state_type_has_a_send_path(self):
        mooncake_own = {
            StateType.MAMBA,
            StateType.DSA_TAIL,
            StateType.MINIMAX_INDEX_K,
            StateType.MINIMAX_DENSE_KV,
        }
        nixl_own = {
            StateType.MAMBA,
            StateType.DSA,
            StateType.DSA_TAIL,
            StateType.DRAFT_RING,
            StateType.CORRECTOR_RING,
            StateType.REQUEST_ROW,
            StateType.MINIMAX_INDEX_K,
            StateType.MINIMAX_DENSE_KV,
        }
        # Ascend-only pages; NIXL refuses them per request.
        nixl_unsupported = {StateType.DSV4_C128}
        mori_unsupported = {
            StateType.DSA_TAIL,
            StateType.DSV4_C128,
            StateType.DRAFT_RING,
            StateType.CORRECTOR_RING,
            StateType.REQUEST_ROW,
            StateType.BLOCK_SCALE,
            StateType.BLOCK_SCALE_SWA,
        }
        for st in StateType:
            with self.subTest(state_type=st.value):
                self.assertTrue(
                    st in mooncake_own
                    or MooncakeKVManager._is_generic_kvcache_state_type(None, st)
                )
                self.assertTrue(
                    st in nixl_own
                    or st in nixl_unsupported
                    or st in nixl_conn._GENERIC_STATE_TYPES
                )
                self.assertTrue(
                    st == StateType.MAMBA
                    or st in mori_unsupported
                    or st.value in self.mori_conn._SWA_DSA_STATE_TYPES
                )


class TestCanaryLabelPairing(CustomTestCase):
    """The KV canary's label entries pair with a decode's pages by the rule of
    the KV they label, on every transport. The full band's labels sit at the KV
    suffix pages, which pair exactly; a window band's follow the window KV
    entry, so a drift the KV tolerates is not refused only because the canary
    is on."""

    ITEM = 64

    def _mooncake(
        self, state_types, sub_pools, src, dst, *, src_tp=1, dst_tp=1, engine_rank=0
    ):
        n = len(state_types)

        class PairingManager(MooncakeKVManager):
            def __init__(self):
                self.attn_tp_size = src_tp
                self.pp_size = 1

        manager = PairingManager()
        manager.request_status = {42: KVPoll.Transferring}
        manager.is_mla_backend = manager.is_hybrid_mla_backend = False
        manager.kv_args = SimpleNamespace(
            engine_rank=engine_rank,
            state_types=state_types,
            state_sub_pools=sub_pools,
            state_data_ptrs=[[1000 + i] for i in range(n)],
            state_item_lens=[[self.ITEM]] * n,
            state_dim_per_tensor=[[]] * n,
            state_layer_ids=[[]] * n,
        )
        sent = []
        manager._send_kvcache_generic = lambda **kw: sent.append(_pages(kw)) or 0
        peer = attach_mooncake_transport(
            manager,
            engine_writes(Mock(return_value=0)),
            state=manager.kv_args.state_data_ptrs,
            peer_state=[[2000 + i] for i in range(n)],
            layout=peer_layout(
                attn_tp_size=dst_tp,
                state_item_lens=[[self.ITEM]] * n,
                state_dim_per_tensor=[[]] * n,
                state_layer_ids=[[]] * n,
            ),
        )["session"]
        req = SimpleNamespace(
            room=42, mooncake_session_id="session", dst_state_indices=dst
        )
        with get_context().override_server_args(enable_unified_memory=False):
            MooncakeKVManager.maybe_send_extra(manager, req, src, None, peer=peer)
        return sent

    def _nixl(
        self,
        state_types,
        sub_pools,
        src,
        dst,
        *,
        prepared=False,
        src_tp=1,
        dst_tp=1,
        engine_rank=0,
    ):
        n = len(state_types)

        class PairingManager(NixlKVManager):
            def __init__(self):
                self.attn_tp_size = src_tp
                self.pp_size = 1

        manager = PairingManager()
        manager.is_mla_backend = False
        manager._prepared_state_plans = {}
        manager.kv_args = SimpleNamespace(
            gpu_id=0,
            engine_rank=engine_rank,
            prefill_start_layer=0,
            state_types=state_types,
            state_sub_pools=sub_pools,
            state_data_ptrs=[[1000 + i] for i in range(n)],
            state_data_lens=[[16 * self.ITEM] for _ in range(n)],
            state_item_lens=[[self.ITEM]] * n,
            state_layer_ids=[[]] * n,
        )
        attach_nixl_transport(
            manager,
            _MemcpyNixlAgent(np.zeros(1, dtype=np.uint8)),
            state=manager.kv_args.state_data_ptrs,
            peers=("decode",),
            peer_state=[[2000 + i] for i in range(n)],
            peer_layout=nixl_peer_layout(
                attn_tp_size=dst_tp,
                state_data_lens=[[16 * self.ITEM] for _ in range(n)],
                state_item_lens=[[self.ITEM]] * n,
                state_dim_per_tensor=[[]] * n,
                state_layer_ids=[[]] * n,
            ),
        )
        peer = manager._peers["decode"]
        sent = []
        if prepared:
            planned_components = {}
            for idx in range(n):
                planned = manager._plan_prepared_state_component(index=idx, peer=peer)
                if not isinstance(planned, str):
                    planned_components[idx] = nixl_conn._PreparedStateComponent(
                        src_offsets=np.array([0], dtype=np.int32),
                        dst_offsets=np.array([0], dtype=np.int32),
                        src_capacity=16,
                        dst_capacity=16,
                    )
            if planned_components:
                manager.transport.is_prepared = Mock(return_value=True)
                manager._prepared_state_plans[peer] = nixl_conn._PreparedStatePlan(
                    src_layout="state", components=planned_components
                )
            manager.transport.write_prepared = (
                lambda *, src_indices, dst_indices, **kw: sent.append(
                    (state_types[0], src_indices.tolist(), dst_indices.tolist())
                )
            )
        manager._send_kvcache_generic = lambda **kw: sent.append(_pages(kw))
        manager.maybe_send_extra(peer, src, dst)
        return sent

    def _mori(
        self, state_types, sub_pools, src, dst, *, src_tp=1, dst_tp=1, engine_rank=0
    ):
        from sglang.test.mori_stub import mori_stub

        stub = mori_stub()
        if stub is not None:
            stub.start()
            self.addCleanup(stub.stop)
        from sglang.srt.disaggregation.mori.conn import MoriKVManager

        n = len(state_types)

        class PairingManager(MoriKVManager):
            def __init__(self):
                self.attn_tp_size = src_tp
                self.pp_size = 1

        manager = PairingManager()
        manager.state_tp_size = src_tp
        manager.is_mla_backend = manager.is_hybrid_mla_backend = False
        manager.kv_args = SimpleNamespace(
            engine_rank=engine_rank,
            state_types=state_types,
            state_sub_pools=sub_pools,
            state_item_lens=[[self.ITEM]] * n,
            state_dim_per_tensor=[[]] * n,
            state_layer_ids=[[]] * n,
        )
        manager._local_keys = SimpleNamespace(
            state=[[("prefill", i)] for i in range(n)]
        )
        manager._peers = {
            "decode": SimpleNamespace(
                remote=None,
                keys=SimpleNamespace(state=[[("decode", i)] for i in range(n)]),
            )
        }
        sent = {}

        def write(*, remote, src, dst, plan):
            # Rows of (prefill offset, decode offset, bytes): one per run of pages.
            for begin, end, count in plan.tolist():
                for page in range(count // self.ITEM):
                    sent.setdefault(src[1], []).append(
                        (begin // self.ITEM + page, end // self.ITEM + page)
                    )
            return []

        manager._submit_batch_transfer_plan = write
        manager.send_state(
            SimpleNamespace(
                engine_key="decode",
                decode_tp_size=dst_tp,
                dst_state_mem_descs=[None] * n,
                dst_state_item_lens=[[self.ITEM]] * n,
                dst_state_dim_per_tensor=[[]] * n,
                dst_state_layer_ids=[[]] * n,
            ),
            [np.array(pages, dtype=np.int32) for pages in src],
            [np.array(pages, dtype=np.int32) for pages in dst],
        )
        return [
            (state_types[i], *map(list, zip(*sorted(sent[i]))))
            for i in range(n)
            if i in sent
        ]

    @staticmethod
    def _send_outcome(send, state_type, src, dst):
        try:
            return [pages for _, *pages in send([state_type], [None], src, dst)]
        except RuntimeError as error:
            if "mismatch" not in str(error):
                raise
            return "refused"

    def test_full_labels_require_matching_pages_even_when_one_list_is_empty(self):
        def nixl_prepared(*args):
            return self._nixl(*args, prepared=True)

        for send in (self._mooncake, self._nixl, nixl_prepared, self._mori):
            for src, dst in (([], [9]), ([2], []), ([], [])):
                with self.subTest(transport=send.__name__, src=src, dst=dst):
                    outcome = self._send_outcome(
                        send, StateType.KV_CANARY, [src], [dst]
                    )
                    self.assertEqual(outcome, "refused" if src or dst else [])

    def test_window_labels_take_the_pages_their_window_kv_takes(self):
        """A static window band's labels go through each transport by the
        window KV entry's own path: lists of equal length pair page for page,
        and for a longer source, whatever the transport does with the window
        KV it does with its labels."""
        for send in (self._mooncake, self._nixl, self._mori):
            for src, dst in (([[4, 1]], [[2, 0]]), ([[4, 1, 5]], [[2, 0]])):
                with self.subTest(transport=send.__name__, src=src, dst=dst):
                    labels = self._send_outcome(send, StateType.KV_CANARY_SWA, src, dst)
                    self.assertEqual(
                        labels, self._send_outcome(send, StateType.SWA, src, dst)
                    )
                    if len(src[0]) == len(dst[0]):
                        self.assertNotEqual(labels, "refused")
                        self.assertEqual(len(labels), 1)

    def test_a_short_source_pairs_each_label_type_by_its_kv(self):
        """One prefill page for two decode pages, per transport: the full
        band's labels are refused everywhere, and a window band's labels as
        the window KV entry is."""
        src, dst = [[5]], [[2, 0]]
        for send in (self._mooncake, self._nixl, self._mori):
            with self.subTest(transport=send.__name__):
                self.assertEqual(
                    self._send_outcome(send, StateType.KV_CANARY_SWA, src, dst),
                    self._send_outcome(send, StateType.SWA, src, dst),
                )
                self.assertEqual(
                    self._send_outcome(send, StateType.KV_CANARY, src, dst), "refused"
                )

    def test_fan_in_elects_one_canary_writer_per_destination_across_transports(self):
        """Across Mooncake, NIXL (prepared and generic) and MORI, non-MLA
        fan-in elects exactly one prefill rank to write each decode label range
        and never falls back for omitted prepared components."""

        def nixl_prepared(*args, **kw):
            return self._nixl(*args, prepared=True, **kw)

        for send in (self._mooncake, self._nixl, nixl_prepared, self._mori):
            for src_tp, dst_tp, expected_writers in (
                (2, 1, [0]),
                (4, 2, [0, 2]),
                (1, 2, [0]),
                (2, 2, [0, 1]),
            ):
                with self.subTest(
                    transport=send.__name__, src_tp=src_tp, dst_tp=dst_tp
                ):
                    writers = [
                        rank
                        for rank in range(src_tp)
                        if send(
                            [StateType.KV_CANARY],
                            [None],
                            [[2, 3]],
                            [[4, 5]],
                            src_tp=src_tp,
                            dst_tp=dst_tp,
                            engine_rank=rank,
                        )
                    ]
                    self.assertEqual(writers, expected_writers)


def _pages(kwargs) -> tuple:
    return (
        kwargs["state_type"],
        kwargs["prefill_data_indices"].tolist(),
        kwargs["dst_data_indices"].tolist(),
    )


def _construct_common_kv_manager(
    test_case,
    *,
    manager_cls=CommonKVManager,
    mode=DisaggregationMode.DECODE,
    aux_item_lens=(),
    aux_data_ptrs=(),
    aux_data_lens=(),
    page_size=4,
    exchange_aux_item_lens=None,
    transfer_backend="mooncake",
):
    kv_args = SimpleNamespace(
        kv_cache_dtype_str="bfloat16",
        kv_layout=None,
        watermark_policy=None,
        kv_item_lens=[],
        state_item_lens=[],
        state_types=[],
        system_dp_rank=0,
        pp_rank=0,
        page_size=page_size,
        aux_data_ptrs=list(aux_data_ptrs),
        aux_data_lens=list(aux_data_lens),
        aux_item_lens=list(aux_item_lens),
    )

    class _TestManager(manager_cls):
        def __init__(self, args, disaggregation_mode, server_args):
            CommonKVManager.__init__(self, args, disaggregation_mode, server_args)

    with (
        get_context().override_server_args(
            host="127.0.0.1",
            disaggregation_bootstrap_port=8998,
            disaggregation_transfer_backend=transfer_backend,
            disaggregation_decode_allocation_policy="early",
            speculative_algorithm=None,
            enable_kv_cache_sharding=False,
        ),
        get_parallel().override(
            attn_tp_size=1,
            attn_tp_rank=0,
            attn_cp_size=1,
            attn_cp_rank=0,
            attn_dcp_size=1,
            attn_dcp_rank=0,
            attn_dp_size=1,
            attn_dp_rank=0,
            dp_size=1,
            pp_size=1,
            pp_group=None,
            dist_init_addr=None,
            enable_kv_cache_sharding=False,
            enable_cp_tp_group_sharing=False,
        ),
        patch(
            "sglang.srt.disaggregation.common.conn.get_local_ip_auto",
            return_value="127.0.0.1",
        ),
        patch(
            "sglang.srt.disaggregation.common.conn.get_zmq_socket_on_host",
            return_value=(1000, Mock()),
        ),
        patch.object(CommonKVManager, "register_to_bootstrap"),
    ):
        mgr = _TestManager(kv_args, mode, SimpleNamespace())
    test_case.addCleanup(mgr._zmq_ctx.destroy, linger=0)
    if exchange_aux_item_lens is not None:
        mgr.exchange_aux_item_lens = exchange_aux_item_lens
    return mgr


class TestTcpDroppedAuxRow(CustomTestCase):
    def test_mori(self):
        stub = mori_stub()
        if stub is not None:
            stub.start()
            self.addCleanup(stub.stop)
        from sglang.srt.disaggregation.mori.conn import MoriKVManager, MoriKVReceiver
        from sglang.srt.disaggregation.mori.wire import legacy as mori_legacy

        def deliver(manager, frames):
            manager._on_decode_inbound(mori_legacy.parse_aux_data(frames))

        self.check_room_lifecycle(MoriKVManager, MoriKVReceiver, deliver, "mori")

    def test_mooncake(self):
        def deliver(manager, frames):
            manager._on_decode_inbound(mooncake_legacy.parse_aux_data(frames))

        self.check_room_lifecycle(
            MooncakeKVManager, MooncakeKVReceiver, deliver, "mooncake"
        )

    def check_room_lifecycle(
        self, manager_type, receiver_type, deliver, transfer_backend
    ):
        rows, markers = (ctypes.c_uint64 * 3)(), (ctypes.c_uint64 * 3)()
        manager = _construct_common_kv_manager(
            self,
            manager_cls=manager_type,
            aux_data_ptrs=[ctypes.addressof(rows), ctypes.addressof(markers)],
            aux_data_lens=[ctypes.sizeof(rows), ctypes.sizeof(markers)],
            aux_item_lens=[8, 8],
            transfer_backend=transfer_backend,
        )
        manager.request_status = {
            0: KVPoll.Success,
            11: KVPoll.Success,
            13: KVPoll.Failed,
            15: KVPoll.Success,
            17: KVPoll.Success,
            19: KVPoll.Success,
        }
        receiver = receiver_type(manager, "prefill:8998", 0)
        other = receiver_type(manager, "prefill:8998", 13)
        marker_receiver = receiver_type(manager, "prefill:8998", 15)
        # Cache Success before the dropped TCP rows arrive.
        self.assertEqual(receiver.poll(), KVPoll.Success)
        self.assertEqual(marker_receiver.poll(), KVPoll.Success)
        self.assertFalse(other._dropped_aux_row())

        def receive(room, buffer_index, aux_index, data):
            deliver(
                manager,
                [
                    mooncake_legacy.AUX_DATA_TAG,
                    str(room).encode("ascii"),
                    str(buffer_index).encode("ascii"),
                    str(aux_index).encode("ascii"),
                    struct.pack(">I", len(data)),
                    data,
                ],
            )

        record_failure = manager.record_failure

        def record_while_owned(room, reason):
            self.assertTrue(manager._status_lock.locked())
            record_failure(room, reason)

        with patch.object(manager, "record_failure", side_effect=record_while_owned):
            receive(0, 0, 0, b"\x01" * 16)
        self.assertEqual(manager.request_status[0], KVPoll.Failed)
        self.assertEqual(receiver.poll(), KVPoll.Failed)
        self.assertIn("AUX_DATA rejected", manager.failure_records[0])
        receive(0, 1, 0, struct.pack("Q", 1))
        receive(11, 1, 1, struct.pack("Q", 11))
        # Room 9 was cleared and slot 1 now belongs to room 11.
        receive(9, 1, 1, struct.pack("Q", 9))
        # Room 13 failed for another reason and still owns slot 2.
        receive(13, 0, 2, struct.pack("Q", 5))
        receive(9, 0, 1, b"\x01" * 16)
        # The marker row itself is the row that does not fit.
        receive(15, 1, 2, b"\x01" * 16)
        self.assertEqual(manager.request_status[15], KVPoll.Failed)
        self.assertEqual(marker_receiver.poll(), KVPoll.Failed)
        self.assertIn("does not fit buffer 1", manager.failure_records[15])
        # Out-of-range buffer_index fails the room instead of crashing the thread.
        receive(17, 2, 0, struct.pack("Q", 17))
        self.assertEqual(manager.request_status[17], KVPoll.Failed)
        self.assertIn("out of range", manager.failure_records[17])
        # Out-of-range aux_index fails the room without writing out of bounds.
        receive(19, 1, 3, struct.pack("Q", 19))
        self.assertEqual(manager.request_status[19], KVPoll.Failed)
        self.assertIn("slot index", manager.failure_records[19])
        self.assertNotIn(9, manager.failure_records)
        self.assertEqual((list(rows), list(markers)), ([0, 0, 5], [0, 11, 0]))
        self.assertTrue(receiver._dropped_aux_row())
        with self.assertRaisesRegex(KVTransferError, "AUX_DATA rejected"):
            receiver.failure_exception()
        replacement = receiver_type(manager, "prefill:8998", 0)
        self.assertFalse(replacement._dropped_aux_row())
        self.assertNotIn(0, manager.failure_records)

    def test_deserialize_data_to_buffer_rejects_out_of_range_aux_index(self):
        buf = (ctypes.c_uint64 * 3)()
        kv_args = SimpleNamespace(
            aux_data_ptrs=[ctypes.addressof(buf)],
            aux_data_lens=[ctypes.sizeof(buf)],
            aux_item_lens=[8],
        )
        payload = struct.pack("Q", 0xDEADBEEF)
        for bad_index in (-1, -100, 3, 1 << 34):
            with self.subTest(aux_index=bad_index):
                with self.assertRaisesRegex(ValueError, "slot index.*out of range"):
                    AuxDataCodec.deserialize_data_to_buffer(
                        kv_args, 0, bad_index, payload
                    )
        zero_stride = SimpleNamespace(
            aux_data_ptrs=[ctypes.addressof(buf)],
            aux_data_lens=[ctypes.sizeof(buf)],
            aux_item_lens=[0],
        )
        with self.assertRaisesRegex(ValueError, "0 slots"):
            AuxDataCodec.deserialize_data_to_buffer(zero_stride, 0, 0, b"")
        AuxDataCodec.deserialize_data_to_buffer(kv_args, 0, 2, payload)
        self.assertEqual(list(buf), [0, 0, 0xDEADBEEF])


if __name__ == "__main__":
    unittest.main()
