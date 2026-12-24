"""Basic CPU unit tests for NIXL disaggregation control paths."""

import contextlib
import itertools
import sys
import threading
import types
import unittest
import weakref
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import msgspec
import numpy as np
import requests

from sglang.srt.disaggregation.base.conn import KVPoll, StateType
from sglang.srt.disaggregation.common.bootstrap import DeferredBootstrap
from sglang.srt.disaggregation.common.conn import CommonKVManager
from sglang.srt.disaggregation.common.legacy import ABORT_TAG, WATERMARK_TAG
from sglang.srt.disaggregation.common.messages import AbortNotification
from sglang.srt.disaggregation.common.staging_handler import PrefillStagingContext
from sglang.srt.disaggregation.common.utils import TransferKVChunk
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.nixl.buffers import (
    BufferKeys,
    BufferKind,
    NixlBufferDesc,
    NixlBufferKey,
)
from sglang.srt.disaggregation.nixl.conn import (
    _KV_LAYOUT,
    _STATE_LAYOUT,
    NixlKVManager,
    _PreparedStatePlan,
    num_kv_slots,
)
from sglang.srt.disaggregation.nixl.peer import KVXferPreparedSegment
from sglang.srt.disaggregation.nixl.peer_info import TransferInfo
from sglang.srt.disaggregation.nixl.transport import (
    NixlHandle,
    NixlTransport,
    Registration,
    StridedRun,
)
from sglang.srt.disaggregation.nixl.wire import legacy as nixl_legacy
from sglang.srt.disaggregation.nixl.wire.legacy import GUARD
from sglang.srt.disaggregation.transport.base import Result, Status
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.nixl_utils import (
    attach_nixl_transport,
    nixl_peer,
    nixl_peer_layout,
    nixl_registration,
)
from sglang.test.test_utils import CustomTestCase

DONE = Result(Status.DONE)

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class StagingFakeAgent:
    def __init__(self, register_result=None):
        self.register_result = (
            register_result if register_result is not None else ["desc"]
        )
        self.register_memory_calls = []
        self.get_xfer_descs_calls = []
        self.initialize_xfer_calls = []
        self.transfer_calls = []

    def register_memory(self, addrs, mem_type):
        self.register_memory_calls.append((addrs, mem_type))
        return self.register_result

    def add_remote_agent(self, metadata):
        return metadata.decode("ascii")

    def check_remote_metadata(self, agent_name):
        return True

    def get_xfer_descs(self, reqs, mem_type):
        self.get_xfer_descs_calls.append((reqs, mem_type))
        return f"{mem_type}_{len(self.get_xfer_descs_calls)}"

    def initialize_xfer(self, *args):
        self.initialize_xfer_calls.append(args)
        return "handle"

    def transfer(self, handle):
        self.transfer_calls.append(handle)
        return "DONE"


class FakeQueue:
    def __init__(self):
        self.items = []

    def put(self, item):
        self.items.append(item)


class FakeStagingAllocator:
    ALLOC_OVERSIZED = -2


class TestNixlEmptyStateTransfer(CustomTestCase):
    def test_prepared_mamba_rejects_stride_mismatch_before_fallback(self):
        """Different SSM dtypes must not write into the wrong decode request slot."""
        for src_stride, dst_stride in ((32, 16), (16, 32)):
            with self.subTest(src_stride=src_stride, dst_stride=dst_stride):
                mgr = object.__new__(NixlKVManager)
                agent = MagicMock()
                mgr.transport = NixlTransport(agent=agent)
                mgr.pp_size = mgr.state_tp_size = 1
                mgr.is_mla_backend = False
                mgr._prepared_state_components = frozenset({0})
                mgr._prepared_state_plans = weakref.WeakKeyDictionary()
                mgr._state_layout_indices = itertools.count()
                mgr._state_layout_rejections = weakref.WeakKeyDictionary()
                mgr.kv_args = SimpleNamespace(
                    state_types=[StateType.MAMBA],
                    state_data_ptrs=[[0x10000, 0x11000]],
                    state_data_lens=[[16 * 16, src_stride * 16]],
                    state_item_lens=[[16, src_stride]],
                    state_layer_ids=[[0, 0]],
                    mla_compression_ratios=None,
                )
                mgr._local_keys = BufferKeys.for_buffers(
                    [], [], mgr.kv_args.state_data_ptrs
                )
                peer = nixl_peer(
                    None,
                    "decode",
                    state=[[0x20000, 0x21000]],
                    layout=nixl_peer_layout(
                        state_data_lens=[[16 * 16, dst_stride * 16]],
                        state_item_lens=[[16, dst_stride]],
                        state_layer_ids=[[0, 0]],
                    ),
                )

                # Registration records the rejection; each transfer to the peer fails.
                mgr._prepare_state_xfer(peer)

                self.assertIn("stride mismatch", mgr._state_layout_rejections[peer])
                self.assertFalse(mgr._prepared_state_plans)
                agent.prep_xfer_dlist.assert_not_called()
                with self.assertRaisesRegex(RuntimeError, "stride mismatch"):
                    list(mgr.maybe_send_extra(peer, [[1]], [[2]]))
                agent.transfer.assert_not_called()

    def test_mamba_skips_unregistered_destination_state_tensor(self):
        """A zero-pointer decode state tensor (state_registered=False) must be
        skipped rather than addressed at offset 0 on both whole and slice paths."""
        for (
            state_tp,
            src_lens,
            dst_lens,
            src_dims,
            dst_dims,
            expected_src,
            expected_dst,
        ) in (
            (
                1,
                [64, 64],
                [64, 64],
                [],
                [],
                [[0x10000 + 3 * 64, 64, 0]],
                [[0x40000 + 5 * 64, 64, 1]],
            ),
            (
                2,
                [32, 32],
                [64, 64],
                [4, 4],
                [8, 8],
                [[0x10000 + 3 * 32, 32, 0]],
                [[0x40000 + 5 * 64, 32, 1]],
            ),
        ):
            with self.subTest(state_tp=state_tp):
                mgr = object.__new__(NixlKVManager)
                agent = StagingFakeAgent()
                mgr.pp_size = 1
                mgr.state_tp_size = state_tp
                mgr.is_mla_backend = False
                mgr._prepared_state_plans = weakref.WeakKeyDictionary()
                mgr._state_layout_indices = itertools.count()
                mgr._state_layout_rejections = weakref.WeakKeyDictionary()
                mgr.kv_args = SimpleNamespace(
                    engine_rank=0,
                    state_types=[StateType.MAMBA],
                    state_sub_pools=[None],
                    state_data_ptrs=[[0x10000, 0x20000]],
                    state_item_lens=[src_lens],
                    state_dim_per_tensor=[src_dims],
                    state_layer_ids=[[]],
                )
                attach_nixl_transport(
                    mgr,
                    agent,
                    state=mgr.kv_args.state_data_ptrs,
                    peers=("decode",),
                    peer_state=[[0x40000, 0]],
                    peer_gpu_id=1,
                    peer_layout=nixl_peer_layout(
                        attn_tp_size=1,
                        tp_rank=0,
                        state_item_lens=[dst_lens],
                        state_dim_per_tensor=[dst_dims],
                    ),
                )
                peer = mgr._peers["decode"]
                self.assertEqual(peer.state_registered, ((True, False),))

                list(mgr.maybe_send_extra(peer, [[3]], [[5]]))

                self.assertEqual(len(agent.get_xfer_descs_calls), 2)
                src_reqs, dst_reqs = agent.get_xfer_descs_calls
                np.testing.assert_array_equal(src_reqs[0], expected_src)
                np.testing.assert_array_equal(dst_reqs[0], expected_dst)

    def test_paired_state_entries_reject_item_length_mismatch(self):
        mgr = object.__new__(NixlKVManager)
        agent = StagingFakeAgent()
        attach_nixl_transport(
            mgr, agent, state=[[10]], peers=("decode",), peer_state=[[20]]
        )
        mgr.is_mla_backend = False
        mgr.pp_size = 1
        mgr.kv_args = SimpleNamespace(prefill_start_layer=0, kv_data_ptrs=[1])

        with self.assertRaisesRegex(RuntimeError, "item length mismatch"):
            mgr._send_kvcache_generic(
                peer=mgr._peers["decode"],
                src_keys=mgr._local_keys.state[0],
                dst_keys=mgr._peers["decode"].keys.state[0],
                item_lens=[32],
                prefill_data_indices=np.array([3], dtype=np.int32),
                dst_data_indices=np.array([5], dtype=np.int32),
                state_type=StateType.QSA_PENDING,
                force_flat=True,
                src_layer_ids=[24],
                dst_layer_ids=[24],
                dst_item_lens=[48],
            )
        self.assertEqual(agent.initialize_xfer_calls, [])


class TestNixlDraftRingTransfer(CustomTestCase):
    def _manager(self, paged=True):
        mgr = object.__new__(NixlKVManager)
        mgr.agent = StagingFakeAgent()
        mgr.is_mla_backend = False
        mgr.enable_unified_memory = False
        mgr.pp_size = 1
        mgr.attn_tp_size = 4
        mgr.attn_tp_rank = 0
        mgr.attn_cp_size = 1
        mgr.attn_cp_rank = 0
        mgr._prepared_state_plans = weakref.WeakKeyDictionary()
        mgr._state_layout_rejections = weakref.WeakKeyDictionary()
        mgr.kv_args = SimpleNamespace(
            gpu_id=0,
            prefill_start_layer=0,
            kv_data_ptrs=[],
            draft_kv_ring_paged=paged,
            state_types=[StateType.DRAFT_RING, StateType.REQUEST_ROW],
            state_sub_pools=[None, None],
            state_data_ptrs=[[0x10000, 0x20000], [0x30000]],
            state_item_lens=[[16, 16], [4]],
            state_layer_ids=[[], []],
        )
        attach_nixl_transport(
            mgr,
            mgr.agent,
            state=mgr.kv_args.state_data_ptrs,
            peers=("decode",),
            peer_state=[[0x40000, 0x50000], [0x60000]],
            peer_gpu_id=1,
        )
        return mgr

    def _send(self, mgr, src_rows, dst_rows, decode_tp_size=4, dst_lens=None):
        peer = msgspec.structs.replace(
            mgr._peers["decode"],
            layout=msgspec.structs.replace(
                mgr._peers["decode"].layout,
                attn_tp_size=decode_tp_size,
                state_item_lens=dst_lens or [[16, 16], [4]],
            ),
        )
        return list(
            mgr.maybe_send_extra(
                peer=peer,
                prefill_state_indices=[src_rows, [1]],
                dst_state_indices=[dst_rows, [2]],
            )
        )

    def test_wrapped_rows_and_floor_use_each_peers_physical_indices(self):
        """Neither wrapped ring rows nor the single-buffer floor may be split as MHA KV."""
        mgr = self._manager()
        self._send(mgr, [5, 6, 1, 2], [9, 10, 11, 12])
        ring_src, ring_dst, floor_src, floor_dst = mgr.agent.get_xfer_descs_calls
        np.testing.assert_array_equal(
            ring_src[0],
            [[0x10050, 32, 0], [0x10010, 32, 0], [0x20050, 32, 0], [0x20010, 32, 0]],
        )
        np.testing.assert_array_equal(
            ring_dst[0],
            [[0x40090, 32, 1], [0x400B0, 32, 1], [0x50090, 32, 1], [0x500B0, 32, 1]],
        )
        np.testing.assert_array_equal(floor_src[0], [[0x30004, 4, 0]])
        np.testing.assert_array_equal(floor_dst[0], [[0x60008, 4, 1]])

    def test_dcp_nonowner_rows_are_not_transferred(self):
        """A zero at either peer marks a position that rank does not own."""
        mgr = self._manager(paged=False)
        self._send(mgr, [0, 17, 0, 19], [20, 0, 22, 23])
        ring_src, ring_dst = mgr.agent.get_xfer_descs_calls[:2]
        np.testing.assert_array_equal(ring_src[0], [[0x10130, 16, 0], [0x20130, 16, 0]])
        np.testing.assert_array_equal(ring_dst[0], [[0x40170, 16, 1], [0x50170, 16, 1]])

    def test_incompatible_mha_layout_does_not_post_a_write(self):
        for overrides, message in (
            ({"decode_tp_size": 2}, "same attention TP size"),
            ({"dst_lens": [[8, 8], [4]]}, "buffer layout mismatch"),
            ({"dst_rows": [9]}, "State index length mismatch"),
        ):
            with self.subTest(overrides=overrides):
                mgr = self._manager()
                send_args = {"src_rows": [5, 6], "dst_rows": [9, 10]}
                send_args.update(overrides)
                # A TP mismatch reads the registered TP from the published config.
                with (
                    get_context().override_server_args(),
                    self.assertRaisesRegex(RuntimeError, message),
                ):
                    self._send(mgr, **send_args)
                self.assertEqual(mgr.agent.get_xfer_descs_calls, [])


def _transfer_info(room, agent, *, port=5555, kv_index=2, required=1):
    return TransferInfo(
        room=room,
        endpoint="127.0.0.1",
        dst_port=port,
        agent_name=agent,
        dst_kv_indices=np.array([kv_index], dtype=np.int32),
        dst_aux_index=0,
        required_dst_info_num=required,
        dst_state_indices=[],
    )


class TestNixlTransferWorker(CustomTestCase):
    def _make_manager(self, room):
        mgr = object.__new__(NixlKVManager)
        mgr.customized_info_enabled = False
        mgr.exchange_aux_item_lens = False
        mgr.request_status = {room: KVPoll.WaitingForInput}
        peer = nixl_peer(
            None,
            "agent",
            addr=("127.0.0.1", 5555),
            kv=[0],
            aux=[0],
            dst_homogeneous_mem_kind="VRAM",
        )
        mgr._peers = {"agent": peer}
        mgr.transfer_infos = {room: {peer: _transfer_info(room, "agent")}}
        mgr.req_to_decode_prefix_len = {room: 4}
        mgr.enable_staging = False
        mgr.enable_kv_packing = False
        mgr._kv_packers = []
        mgr._cp_slice_pack_buffers = []
        mgr.state_tp_size = 1
        mgr.enable_deferred_decode_kv_release = False
        mgr._staging_ctx = None
        mgr._staging_outstanding = defaultdict(int)
        mgr.is_mla_backend = False
        mgr.is_hybrid_mla_backend = False
        mgr.attn_tp_size = 1
        mgr.kv_args = SimpleNamespace(
            engine_rank=0,
            kv_data_ptrs=[0],
            num_draft_entries=0,
            gpu_id=3,
            aux_data_ptrs=[0],
            aux_item_lens=[64],
        )
        mgr.failure_lock = threading.Lock()
        mgr.failure_records = {}
        mgr.send_kv_status_message = MagicMock()

        def status(_handle):
            mgr.update_status(room, KVPoll.Failed)
            return DONE

        mgr.transport = SimpleNamespace(status=status)
        return mgr

    def _make_chunk(self, room, prefill_kv_indices, is_last_chunk):
        return TransferKVChunk(
            room=room,
            prefill_kv_indices=np.array(prefill_kv_indices, dtype=np.int32),
            index_slice=slice(0, len(prefill_kv_indices)),
            is_last_chunk=is_last_chunk,
            prefill_aux_index=0 if is_last_chunk else None,
            state_indices=None,
        )

    def _run_worker_once(self, mgr, chunk):
        queue = SimpleNamespace(get=MagicMock(side_effect=[chunk, SystemExit()]))
        with self.assertRaises(SystemExit):
            mgr.transfer_worker(queue)

    @staticmethod
    def _record_device_bind(order):
        """Patch the worker's device lookup so set_device records into `order`."""
        device_module = MagicMock()
        device_module.set_device.side_effect = lambda gpu_id: order.append(
            f"bind:{gpu_id}"
        )
        return (
            patch(
                "sglang.srt.disaggregation.nixl.conn.get_device",
                return_value=SimpleNamespace(device="cuda"),
            ),
            patch(
                "sglang.srt.disaggregation.nixl.conn.torch.get_device_module",
                return_value=device_module,
            ),
        )

    @staticmethod
    def _replace_peer(mgr, room, new_peer, *, old_name="agent"):
        old_peer = mgr._peers[old_name]
        req = mgr.transfer_infos[room].pop(old_peer)
        mgr._peers[new_peer.agent_name] = new_peer
        mgr.transfer_infos[room][new_peer] = req
        return new_peer, req

    def test_mixed_write_drains_before_failure(self):
        """The first write must finish before the worker reports that the second could not start."""
        mgr = self._make_manager(37)
        self._replace_peer(
            mgr,
            37,
            msgspec.structs.replace(
                mgr._peers["agent"],
                remote=object(),
                kv_xfer_segments=[
                    KVXferPreparedSegment(
                        start=0,
                        end=1,
                        src_layout=k,
                        dst_layout=k,
                        dst_num_slots=4,
                        num_entries=1,
                    )
                    for k in ("VRAM", "DRAM")
                ],
            ),
        )
        mgr.transport.is_loaded = MagicMock(return_value=True)
        mgr._num_slots_src = 4
        posted = NixlHandle(xfer=object())
        mgr.transport.write_prepared = MagicMock(
            side_effect=[[posted], [NixlHandle(error=RuntimeError("create failed"))]]
        )
        events = MagicMock()
        mgr.transport.status = events.poll
        events.poll.side_effect = [Result(Status.PENDING), DONE]
        mgr.conclude_failure = events.fail
        self._run_worker_once(mgr, self._make_chunk(37, [1], is_last_chunk=False))
        self.assertEqual(
            events.mock_calls,
            [
                call.poll(posted),
                call.poll(posted),
                call.fail(bootstrap_room=37, failure_reason="create failed"),
            ],
        )

    def test_cached_layout_rejection_blocks_aux_only_transfer(self):
        mgr = self._make_manager(34)
        self._replace_peer(
            mgr,
            34,
            msgspec.structs.replace(
                mgr._peers["agent"], layout_rejection="layout mismatch"
            ),
        )
        mgr.transport.is_loaded = MagicMock(return_value=False)
        mgr.transport.reload = MagicMock()
        mgr.send_kvcache = MagicMock()
        mgr.maybe_send_extra = MagicMock()
        mgr.send_aux = MagicMock()
        chunk = self._make_chunk(34, [], is_last_chunk=True)

        self._run_worker_once(mgr, chunk)

        self.assertEqual(mgr.check_status(34), KVPoll.Failed)
        mgr.send_kvcache.assert_not_called()
        mgr.maybe_send_extra.assert_not_called()
        mgr.send_aux.assert_not_called()
        self.assertIn("layout mismatch", mgr.failure_records[34])
        mgr.transport.is_loaded.assert_not_called()
        mgr.transport.reload.assert_not_called()

    def test_discarded_chunks_complete_without_transfers(self):
        for status in (KVPoll.Failed, KVPoll.Success):
            with self.subTest(status=status):
                mgr = self._make_manager(35)
                mgr.request_status[35] = status
                if status == KVPoll.Success:
                    mgr.transfer_infos.clear()
                chunk = self._make_chunk(35, [1], is_last_chunk=False)
                chunk.send_record = mgr.send_record(35)
                mgr.note_send_enqueued(35)
                mgr.send_kvcache = MagicMock()
                if status == KVPoll.Failed:
                    wait_event = chunk.wait_event = MagicMock()
                    indices_event = chunk.indices_event = MagicMock()
                self._run_worker_once(mgr, chunk)
                self.assertEqual(mgr.send_counts(35), (1, 1))
                mgr.send_kvcache.assert_not_called()
                if status == KVPoll.Failed:
                    wait_event.synchronize.assert_not_called()
                    indices_event.synchronize.assert_not_called()
                    mgr.disaggregation_mode = DisaggregationMode.PREFILL
                    mgr.transfer_queues = [FakeQueue()]
                    mgr.add_transfer_request(35, np.array([1]), slice(0, 1), False)
                    self.assertEqual(mgr.transfer_queues[0].items, [])
                    self.assertEqual(mgr.send_counts(35), (1, 1))

    def test_abort_during_forward_wait_skips_indices_wait(self):
        mgr = self._make_manager(36)
        chunk = self._make_chunk(36, [1], is_last_chunk=False)
        chunk.send_record = mgr.send_record(36)
        mgr.note_send_enqueued(36)
        chunk.wait_event = MagicMock(
            synchronize=lambda: mgr.update_status(36, KVPoll.Failed)
        )
        event = chunk.indices_event = MagicMock()
        mgr.send_kvcache = MagicMock()
        device, device_module = self._record_device_bind([])
        with device, device_module:
            self._run_worker_once(mgr, chunk)
        event.synchronize.assert_not_called()
        mgr.send_kvcache.assert_not_called()
        self.assertEqual(mgr.send_counts(36), (1, 1))

    def test_incompatible_aux_layout_fails_before_transfer_and_worker_continues(self):
        context = get_context().override_server_args(
            disaggregation_enable_kv_checksum=False
        )
        context.install()
        self.addCleanup(context.restore)
        mgr = self._make_manager(21)
        mgr.customized_info_enabled = True
        mgr.exchange_aux_item_lens = True
        mgr.kv_args.aux_data_ptrs = [0] * 8
        mgr.kv_args.aux_item_lens = [64] * 6 + [4096, 64]
        bad_peer = nixl_peer(
            None,
            "agent",
            addr=("127.0.0.1", 5555),
            kv=[0],
            aux=[0] * 8,
            layout=nixl_peer_layout(aux_item_lens=[64] * 6 + [2048, 64]),
            dst_homogeneous_mem_kind="VRAM",
        )
        healthy_peer = nixl_peer(
            None,
            "healthy",
            addr=("127.0.0.1", 5555),
            kv=[0],
            aux=[0] * 8,
            layout=nixl_peer_layout(aux_item_lens=[64] * 6 + [4096, 64]),
            dst_homogeneous_mem_kind="VRAM",
        )
        mgr._peers = {"agent": bad_peer, "healthy": healthy_peer}
        mgr.transfer_infos[21] = {bad_peer: _transfer_info(21, "agent")}
        mgr.transfer_infos[22] = {healthy_peer: _transfer_info(22, "healthy")}
        mgr.request_status[22] = KVPoll.WaitingForInput
        mgr.req_to_decode_prefix_len[22] = 4
        mgr.transport.status = MagicMock(return_value=DONE)
        mgr.send_kv_status_message = MagicMock()
        mgr.send_kvcache = MagicMock(return_value=["kv_handle"])
        mgr.send_aux = MagicMock(return_value=["aux_handle"])
        chunks = [self._make_chunk(room, [1], True) for room in (21, 22)]
        queue = SimpleNamespace(get=MagicMock(side_effect=[*chunks, SystemExit()]))

        with self.assertRaises(SystemExit):
            mgr.transfer_worker(queue)

        self.assertEqual(mgr.request_status[21], KVPoll.Failed)
        self.assertIn("metadata buffer layout mismatch", mgr.failure_records[21])
        self.assertEqual(mgr.request_status[22], KVPoll.Success)
        self.assertNotIn(22, mgr.failure_records)
        mgr.send_kvcache.assert_called_once()
        self.assertIs(mgr.send_kvcache.call_args.args[0], healthy_peer)
        mgr.send_aux.assert_called_once()
        self.assertIs(mgr.send_aux.call_args.args[0], healthy_peer)
        self.assertEqual(
            [
                (
                    call.kwargs["bootstrap_room"],
                    call.kwargs["status"],
                    call.kwargs["failure_reason"],
                )
                for call in mgr.send_kv_status_message.call_args_list
            ],
            [
                (21, KVPoll.Failed, mgr.failure_records[21]),
                (22, KVPoll.Success, None),
            ],
        )
        self.assertEqual(mgr._staging_outstanding.get(21, 0), 0)

    def test_given_last_chunk_aborts_mid_transfer_when_worker_finishes_then_failed_status_is_preserved(
        self,
    ):
        room = 21
        mgr = self._make_manager(room)
        mgr.send_aux = MagicMock(return_value=["aux_handle"])
        chunk = self._make_chunk(room, [], is_last_chunk=True)

        self._run_worker_once(mgr, chunk)

        self.assertEqual(mgr.request_status[room], KVPoll.Failed)
        self.assertNotIn(room, mgr.transfer_infos)
        self.assertNotIn(room, mgr.req_to_decode_prefix_len)
        mgr.send_aux.assert_called_once()

    def test_given_non_last_chunk_aborts_mid_transfer_when_worker_finishes_then_failed_status_is_preserved(
        self,
    ):
        room = 22
        mgr = self._make_manager(room)
        mgr.send_kvcache = MagicMock(return_value=["kv_handle"])
        chunk = self._make_chunk(room, [1], is_last_chunk=False)

        self._run_worker_once(mgr, chunk)

        self.assertEqual(mgr.request_status[room], KVPoll.Failed)
        self.assertIn(room, mgr.transfer_infos)
        self.assertIn(room, mgr.req_to_decode_prefix_len)
        mgr.send_kvcache.assert_called_once()

    @classmethod
    def _make_cp_tp_prefill(cls, mgr, room, *, peer_only, n=4):
        """Prefill TP rank 1 under CP-TP group sharing: attention TP 1, and
        the CP, KV-shard and GDN widths all ``n``."""
        mgr.kv_shard_state_peer_only = peer_only
        mgr.attn_tp_size = 1
        mgr.attn_cp_size = mgr.kv_shard_size = mgr.state_tp_size = n
        mgr.kv_args.engine_rank = 1
        # register_to_bootstrap advertises CP rank 1 as TP rank 1 of n.
        mgr.aux_writer_tp = (n, 1)
        peer = mgr._peers["agent"]
        updated, req = cls._replace_peer(
            mgr,
            room,
            msgspec.structs.replace(
                peer, layout=msgspec.structs.replace(peer.layout, attn_tp_size=n)
            ),
        )
        req.required_dst_info_num = n
        return updated, req

    def test_kv_sharded_completion_waits_for_handles(self):
        # Without peer_only every rank sends its state, and the rank-matched
        # one alone the aux row.
        for peer_only, decode_tp_rank, sends_state, sends_aux in (
            (True, 1, True, True),
            (True, 2, False, False),
            (True, 5, True, True),
            (True, 6, False, False),
            (False, 1, True, True),
            (False, 2, True, False),
        ):
            with self.subTest(peer_only=peer_only, decode_tp_rank=decode_tp_rank):
                room = 24
                mgr = self._make_manager(room)
                _, req = self._make_cp_tp_prefill(mgr, room, peer_only=peer_only)
                req.dst_state_indices = [[2]]
                self._replace_peer(
                    mgr,
                    room,
                    nixl_peer(
                        None,
                        "agent",
                        addr=("127.0.0.1", 5555),
                        kv=[0],
                        aux=[0],
                        state=[[0]],
                        layout=nixl_peer_layout(
                            attn_tp_size=4,
                            tp_rank=decode_tp_rank,
                            state_item_lens=[[4]],
                            state_dim_per_tensor=[[1]],
                            state_layer_ids=[[0]],
                        ),
                        dst_homogeneous_mem_kind="VRAM",
                    ),
                )
                mgr.maybe_send_extra = MagicMock(return_value=["state_handle"])
                mgr.send_aux = MagicMock(return_value=["aux_handle"])
                mgr.conclude_transfer = MagicMock(wraps=mgr.conclude_transfer)
                mgr.conclude_failure = MagicMock(wraps=mgr.conclude_failure)
                mgr._reload_invalidated_peers = MagicMock()
                polls = defaultdict(int)
                notification_counts_at_poll = []

                def status(handle):
                    notification_counts_at_poll.append(
                        mgr.send_kv_status_message.call_count
                    )
                    mgr.conclude_transfer.assert_not_called()
                    polls[handle] += 1
                    if polls[handle] < (3 if handle == "state_handle" else 2):
                        return Result(Status.PENDING)
                    return DONE

                mgr.transport.status = status
                chunk = self._make_chunk(room, [], is_last_chunk=True)
                chunk.state_indices = [[1]]

                self._run_worker_once(mgr, chunk)

                self.assertEqual(mgr.maybe_send_extra.call_count, int(sends_state))
                self.assertEqual(mgr.send_aux.call_count, int(sends_aux))
                sent = {"state_handle": sends_state, "aux_handle": sends_aux}
                self.assertEqual(
                    set(polls),
                    {handle for handle, was_sent in sent.items() if was_sent},
                )
                self.assertTrue(all(count >= 2 for count in polls.values()))
                self.assertEqual(notification_counts_at_poll, [0] * sum(polls.values()))
                mgr.conclude_transfer.assert_called_once()
                self.assertEqual(
                    mgr.conclude_transfer.call_args.kwargs["status"], KVPoll.Success
                )
                mgr.send_kv_status_message.assert_called_once_with(
                    targets=[("127.0.0.1", 5555)],
                    bootstrap_room=room,
                    status=KVPoll.Success,
                    failure_reason=None,
                )
                self.assertEqual(mgr.request_status[room], KVPoll.Success)
                mgr.conclude_failure.assert_not_called()

    def test_kv_sharded_pairing_mismatch_fails_the_room_on_every_rank(self):
        # Prefill rank 1 is not decode rank 0's peer, so it would send nothing
        # but KV pages; it must still fail the room.
        for decode_tp_size, required_dst_info_num, message in (
            (2, 2, "prefill=4 decode=2"),
            (4, 1, "1 of 4 decode ranks"),
        ):
            with self.subTest(
                decode_tp_size=decode_tp_size,
                required_dst_info_num=required_dst_info_num,
            ):
                room = 25
                mgr = self._make_manager(room)
                peer, info = self._make_cp_tp_prefill(mgr, room, peer_only=True)
                info.required_dst_info_num = required_dst_info_num
                self._replace_peer(
                    mgr,
                    room,
                    msgspec.structs.replace(
                        peer,
                        layout=msgspec.structs.replace(
                            peer.layout,
                            attn_tp_size=decode_tp_size,
                            tp_rank=0,
                        ),
                    ),
                )
                mgr.send_kvcache = MagicMock(return_value="kv_handle")
                mgr.send_aux = MagicMock(return_value="aux_handle")
                mgr.maybe_send_extra = MagicMock(return_value=["state_handle"])
                mgr._reload_invalidated_peers = MagicMock()

                self._run_worker_once(mgr, self._make_chunk(room, [1], True))

                self.assertEqual(mgr.request_status[room], KVPoll.Failed)
                self.assertIn(message, mgr.failure_records[room])
                mgr.send_kv_status_message.assert_called_once()
                self.assertEqual(
                    mgr.send_kv_status_message.call_args.kwargs["status"],
                    KVPoll.Failed,
                )
                mgr.send_kvcache.assert_not_called()
                mgr.send_aux.assert_not_called()
                mgr.maybe_send_extra.assert_not_called()

    def test_dcp_destinations_use_disjoint_pack_regions_before_window_barrier(self):
        room = 23
        mgr = self._make_manager(room)
        agents = ("agent0a", "agent0b", "agent1")
        dcp_ranks = (0, 0, 1)
        peers = [
            nixl_peer(
                None,
                agent,
                addr=("127.0.0.1", 5555 + i),
                kv=[0x3000 + i * 0x100],
                aux=[0],
                layout=nixl_peer_layout(
                    attn_tp_size=len(agents),
                    dcp_size=2,
                    dcp_rank=dcp_rank,
                    draft_rows_dcp_collapsed=False,
                ),
                dcp_token_item_lens=[4],
                dcp_dst_region_indices=[0],
                dst_homogeneous_mem_kind="VRAM",
            )
            for i, (agent, dcp_rank) in enumerate(zip(agents, dcp_ranks))
        ]
        mgr._peers = {p.agent_name: p for p in peers}
        mgr.transfer_infos[room] = {
            p: _transfer_info(
                room, p.agent_name, port=5555 + i, kv_index=2 + i, required=len(agents)
            )
            for i, p in enumerate(peers)
        }
        mgr.kv_args = SimpleNamespace(
            engine_rank=0,
            kv_data_ptrs=[0x1000],
            page_size=4,
            num_draft_entries=0,
            aux_data_ptrs=[0],
            aux_item_lens=[64],
        )
        mgr._dcp_pack_buffers = [SimpleNamespace(get_size=lambda: 16)]
        mgr._dcp_pack_max_tokens = 4

        packs = [
            ([0x9000 + i], np.arange(2, dtype=np.int64))
            for i in (0, 8, 100, 108)  # (window, DCP rank) packs
        ]
        try_pack = MagicMock(side_effect=packs)
        dcp_pack_module = types.ModuleType("sglang.srt.disaggregation.common.dcp.pack")
        dcp_pack_module.try_pack_dcp_src = try_pack
        submitted = []

        def send_kvcache_dcp(*args, **kwargs):
            submitted.append((args[0].agent_name, args[-1]))
            # One handle per transfer part; the worker extends its handle list.
            return [f"handle-{args[0].agent_name}"]

        mgr.send_kvcache_dcp = MagicMock(side_effect=send_kvcache_dcp)
        submitted_counts_at_poll = []

        def status(_handle):
            submitted_counts_at_poll.append(len(submitted))
            return DONE

        mgr.transport = SimpleNamespace(status=status)
        # Two pages, two windows of one page each.
        chunk = self._make_chunk(room, [1, 5], is_last_chunk=False)
        chunk.num_kv_tokens = 8

        with patch.dict(
            sys.modules,
            {"sglang.srt.disaggregation.common.dcp.pack": dcp_pack_module},
        ):
            self._run_worker_once(mgr, chunk)

        self.assertEqual(
            [call.kwargs["pack_offset_bytes"] for call in try_pack.call_args_list],
            [0, 8, 0, 8],
        )
        self.assertEqual(
            submitted,
            [
                ("agent0a", packs[0]),
                ("agent0b", packs[0]),
                ("agent1", packs[1]),
                ("agent0a", packs[2]),
                ("agent0b", packs[2]),
                ("agent1", packs[3]),
            ],
        )
        # Each window settles before the next repacks; the chunk barrier
        # polls every handle again.
        self.assertEqual(submitted_counts_at_poll, [3] * 3 + [6] * 9)

    def test_success_is_sent_after_kv_aux_and_state_handles_complete(self):
        room = 24
        mgr = self._make_manager(room)
        self._replace_peer(
            mgr,
            room,
            nixl_peer(
                None,
                "agent",
                addr=("127.0.0.1", 5555),
                kv=[0],
                aux=[0],
                state=[[0]],
                layout=nixl_peer_layout(
                    tp_rank=0,
                    state_item_lens=[[4]],
                    state_dim_per_tensor=[[1]],
                    state_layer_ids=[[0]],
                ),
                dst_homogeneous_mem_kind="VRAM",
            ),
        )
        events = []
        mgr.send_kvcache = MagicMock(return_value=["kv"])
        mgr.maybe_send_extra = MagicMock(return_value=["state0", "state1"])
        mgr.send_aux = MagicMock(return_value=["aux"])
        mgr.transport.status = lambda handle: events.append(handle) or DONE
        mgr.send_kv_status_message.side_effect = lambda **kwargs: events.append(
            kwargs["status"]
        )
        chunk = self._make_chunk(room, [1], is_last_chunk=True)
        chunk.state_indices = [[0]]

        self._run_worker_once(mgr, chunk)

        self.assertEqual(events, ["kv", "state0", "state1", "aux", KVPoll.Success])
        self.assertEqual(
            mgr.send_kv_status_message.call_args.kwargs["targets"],
            [("127.0.0.1", 5555)],
        )
        self.assertNotIn(room, mgr.transfer_infos)

    def test_packed_kv_from_this_worker_settles_before_success(self):
        """Prefill TP < decode TP with packing on: the worker posts through its own packer, then settles."""
        room = 26
        mgr = self._make_manager(room)
        peer = mgr._peers["agent"]
        self._replace_peer(
            mgr,
            room,
            msgspec.structs.replace(
                peer, layout=msgspec.structs.replace(peer.layout, attn_tp_size=2)
            ),
        )
        mgr.enable_kv_packing = True
        mgr._kv_packers = ["packer0", "packer1"]
        mgr._cp_slice_pack_buffers = [SimpleNamespace(), SimpleNamespace()]
        mgr.state_tp_size = 2
        events = []

        def send_packed(*, packer, peer, src_pages, dst_pages, handles):
            events.append(packer)
            handles.append("packed")

        mgr._send_packed_kvcache = MagicMock(side_effect=send_packed)
        mgr.send_kvcache_slice = MagicMock(side_effect=AssertionError("slice path"))
        mgr.send_aux = MagicMock(return_value=["aux"])
        mgr.transport.status = lambda handle: events.append(handle) or DONE
        mgr.send_kv_status_message.side_effect = lambda **kwargs: events.append(
            kwargs["status"]
        )
        queue = SimpleNamespace(
            get=MagicMock(
                side_effect=[
                    self._make_chunk(room, [1], is_last_chunk=True),
                    SystemExit(),
                ]
            )
        )
        with self.assertRaises(SystemExit):
            mgr.transfer_worker(queue, worker_index=1)

        self.assertEqual(events, ["packer1", "packed", "aux", KVPoll.Success])

    def test_cp_head_slice_packing_and_fallback(self):
        for has_buffer, poisoned, state_tp, expected in [
            (True, False, 2, "packed"),
            (True, True, 2, "slice"),
            (True, False, 4, "slice"),
            (False, False, 2, "slice"),
        ]:
            with self.subTest(
                has_buffer=has_buffer, poisoned=poisoned, state_tp=state_tp
            ):
                room = 27
                mgr = self._make_manager(room)
                peer = mgr._peers["agent"]
                self._replace_peer(
                    mgr,
                    room,
                    msgspec.structs.replace(
                        peer,
                        layout=msgspec.structs.replace(peer.layout, attn_tp_size=2),
                    ),
                )
                mgr.state_tp_size = state_tp
                buffer = SimpleNamespace(nixl_poisoned=poisoned)
                mgr._cp_slice_pack_buffers = [buffer] if has_buffer else []
                events = []

                def send_packed(peer, src, dst, scratch, handles):
                    self.assertIs(scratch, buffer)
                    handles.append("packed")

                mgr.send_kvcache_slice_packed = MagicMock(side_effect=send_packed)
                mgr.send_kvcache_slice = MagicMock(return_value=["slice"])
                mgr.send_aux = MagicMock(return_value=["aux"])
                mgr.transport.status = lambda handle: events.append(handle) or DONE
                mgr.send_kv_status_message.side_effect = lambda **kw: events.append(
                    kw["status"]
                )

                self._run_worker_once(
                    mgr, self._make_chunk(room, [1], is_last_chunk=True)
                )

                self.assertEqual(events, [expected, "aux", KVPoll.Success])
                self.assertEqual(
                    mgr.send_kvcache_slice_packed.call_count, int(expected == "packed")
                )
                self.assertEqual(
                    mgr.send_kvcache_slice.call_count, int(expected == "slice")
                )

    def test_failed_handle_never_concludes_the_room(self):
        """A FAILED write may still land, so decode is told nothing and never acked."""
        room = 25
        mgr = self._make_manager(room)
        mgr._deferred_ack_targets = {}
        mgr._deferred_ack_poisoned_rooms = set()
        mgr.send_kvcache = MagicMock(return_value=["kv"])
        mgr.send_aux = MagicMock(return_value=["aux"])
        err = Result(Status.FAILED, reason="NIXL reported ERR")
        mgr.transport.status = lambda handle: err if handle == "kv" else DONE
        self._run_worker_once(mgr, self._make_chunk(room, [1], is_last_chunk=True))
        self.assertEqual(mgr.request_status[room], KVPoll.Failed)
        mgr.send_kv_status_message.assert_not_called()
        self.assertIn(room, mgr._deferred_ack_poisoned_rooms)

    def _make_staging_manager(self, room):
        mgr = self._make_manager(room)
        peer = nixl_peer(
            None,
            "agent",
            addr=("127.0.0.1", 5555),
            kv=[0],
            aux=[0],
            staging=0x8000,
            layout=nixl_peer_layout(attn_tp_size=2, staging_total_size=1),
            dst_homogeneous_mem_kind="VRAM",
        )
        req = msgspec.structs.replace(
            _transfer_info(room, "agent"),
            dst_kv_indices=np.array([100, 101], dtype=np.int32),
        )
        mgr._peers = {"agent": peer}
        mgr.transfer_infos[room] = {peer: req}
        mgr.enable_staging = True
        mgr._staging_ctx = PrefillStagingContext()
        mgr._try_create_staging_strategy = MagicMock(return_value=object())
        mgr.transport.status = MagicMock(return_value=DONE)
        mgr.send_aux = MagicMock(
            side_effect=lambda peer, *args: [f"aux-{peer.agent_name}"]
        )
        mgr.send_chunk_ready = MagicMock()
        return mgr

    def _run_staging_worker(self, mgr, chunks):
        pending = list(chunks)

        def get():
            if not pending:
                raise SystemExit()
            return pending.pop(0)

        queue = SimpleNamespace(get=get, put=pending.append)
        with self.assertRaises(SystemExit):
            mgr.transfer_worker(queue, staging_buffer=object())

    def test_deferred_staging_chunk_still_transfers_after_last_chunk_success(self):
        room = 27
        mgr = self._make_staging_manager(room)
        first = self._make_chunk(room, [1], is_last_chunk=False)
        last = self._make_chunk(room, [2], is_last_chunk=True)
        last.index_slice = slice(1, 2)
        events = []
        attempts = []

        def stage(_strategy, chunk, _indices, _req, _info, queue):
            page_start = chunk.index_slice.start
            attempts.append(page_start)
            if len(attempts) == 1:
                queue.put(chunk)
                return None, True, 0
            return [f"kv-{page_start}"], False, page_start

        mgr._do_staging_transfer = stage
        mgr.send_chunk_ready.side_effect = lambda **kw: events.append(
            ("chunk", kw["chunk_idx"])
        )
        mgr.send_kv_status_message.side_effect = lambda **kw: events.append(
            ("status", kw["status"])
        )
        self._run_staging_worker(mgr, [first, last])
        self.assertEqual(attempts, [0, 1, 0])
        self.assertEqual(
            events, [("chunk", 1), ("status", KVPoll.Success), ("chunk", 0)]
        )
        self.assertNotIn(room, mgr.transfer_infos)
        self.assertNotIn(room, mgr._staging_outstanding)

    def test_early_send_wait_event_is_synchronized_before_the_staging_gather(self):
        """With staging on, the wait precedes the staging strategy build.

        The staged path gathers the pages into the staging buffer before posting
        the RDMA, so a wait that only covers the post leaves the gather racing the
        prior step's writes. gather_all_layers_to_staging() syncs its own gather
        stream, which does not order those writes against the gather.
        """
        room = 25
        mgr = self._make_manager(room)
        mgr.enable_staging = True
        order = []

        def stop_at_strategy(_staging_buffer):
            order.append("gather")
            raise SystemExit

        def record_read(*args, **kwargs):
            # SystemExit, not AssertionError: the worker's except Exception would
            # swallow the latter and re-dequeue this chunk forever.
            order.append("read")
            raise SystemExit

        mgr._try_create_staging_strategy = stop_at_strategy
        mgr.send_kvcache = MagicMock(side_effect=record_read)
        chunk = self._make_chunk(room, [1], is_last_chunk=False)
        chunk.wait_event = SimpleNamespace(synchronize=lambda: order.append("wait"))
        # Bounded: a body that reaches neither probe must end the worker, not spin.
        queue = SimpleNamespace(get=MagicMock(side_effect=[chunk, SystemExit()]))
        get_device, get_device_module = self._record_device_bind(order)

        with get_device, get_device_module, self.assertRaises(SystemExit):
            mgr.transfer_worker(queue, staging_buffer=object())

        self.assertEqual(order, ["bind:3", "wait", "gather"])


class TestNixlNodeFailure(CustomTestCase):
    def _make_manager(self):
        mgr = object.__new__(NixlKVManager)
        mgr.connection_lock = threading.Lock()
        # Connection keys are "{addr}_{dp_rank}_{cp_rank}_{tp_rank}".
        mgr.connection_pool = {
            "10.0.0.1:8998_0_0_0": [{"rank_ip": "10.0.0.1"}],
            "10.0.0.1:8998_0_0_1": [{"rank_ip": "10.0.0.1"}],
            "10.0.0.2:8998_0_0_0": [{"rank_ip": "10.0.0.2"}],
            "10.0.0.1:89981_0_0_0": [{"rank_ip": "10.0.0.1"}],
        }
        mgr.prefill_info_table = {
            "10.0.0.1:8998": object(),
            "10.0.0.2:8998": object(),
        }
        mgr.addr_to_rooms_tracker = defaultdict(set)
        mgr.addr_to_rooms_tracker["10.0.0.1:8998"] = {3, 4, 5}
        mgr.heartbeat_failures = {"10.0.0.1:8998": 2, "10.0.0.2:8998": 1}
        mgr.request_status = {
            3: KVPoll.WaitingForInput,
            4: KVPoll.Transferring,
            5: KVPoll.Success,
        }
        mgr.failure_records = {}
        mgr.failure_lock = threading.Lock()
        mgr.update_status = CommonKVManager.update_status.__get__(mgr, CommonKVManager)
        mgr.check_status = CommonKVManager.check_status.__get__(mgr, CommonKVManager)
        mgr.record_failure = CommonKVManager.record_failure.__get__(
            mgr, CommonKVManager
        )
        return mgr

    def test_handle_node_failure_removes_connections_and_marks_pending_rooms(self):
        mgr = self._make_manager()

        mgr._handle_node_failure("10.0.0.1:8998")

        self.assertNotIn("10.0.0.1:8998_0_0_0", mgr.connection_pool)
        self.assertNotIn("10.0.0.1:8998_0_0_1", mgr.connection_pool)
        self.assertIn("10.0.0.2:8998_0_0_0", mgr.connection_pool)
        self.assertIn("10.0.0.1:89981_0_0_0", mgr.connection_pool)
        self.assertNotIn("10.0.0.1:8998", mgr.prefill_info_table)
        self.assertNotIn("10.0.0.1:8998", mgr.addr_to_rooms_tracker)
        self.assertEqual(mgr.request_status[3], KVPoll.Failed)
        self.assertEqual(mgr.request_status[4], KVPoll.Failed)
        self.assertEqual(mgr.request_status[5], KVPoll.Success)
        self.assertIn(3, mgr.failure_records)
        self.assertIn(4, mgr.failure_records)
        self.assertNotIn(5, mgr.failure_records)
        self.assertEqual(mgr.heartbeat_failures, {"10.0.0.2:8998": 1})

    def test_a_prefill_reached_again_after_a_loss_needs_its_misses_again(self):
        """A prefill dropped after max_failures missed heartbeats, then reached
        again by a new request, is dropped again only after as many: one
        missed heartbeat of a prefill busy for a few seconds is no loss."""
        mgr = self._make_manager()
        addr = "10.0.0.1:8998"
        mgr.prefill_info_table = {addr: object()}
        mgr.heartbeat_interval = 0
        mgr.max_failures = 2
        mgr.heartbeat_failures = {}
        mgr.session_pool_lock = threading.Lock()
        probes = ["miss", "miss", "miss", 200, "miss", 200]
        ok = SimpleNamespace(status_code=200, headers={})

        def get(*_args, **_kwargs):
            if probes.pop(0) == "miss":
                raise requests.Timeout("prefill busy")
            return ok

        mgr.session_pool = defaultdict(lambda: SimpleNamespace(get=get))
        rounds = iter(range(len(probes)))
        mgr._heartbeat_shutdown = SimpleNamespace(
            is_set=lambda: False, wait=lambda _s: next(rounds, None) is None
        )
        losses = []
        handle = mgr._handle_node_failure

        def lost(failed):
            losses.append(failed)
            handle(failed)
            # The next request to it registers it again.
            mgr.prefill_info_table[failed] = object()

        mgr._handle_node_failure = lost
        mgr._start_heartbeat_checker_thread().join(10)
        self.assertEqual(probes, [])
        self.assertEqual(losses, [addr])


class TestNixlStaging(CustomTestCase):
    def _make_manager(self):
        mgr = object.__new__(NixlKVManager)
        mgr.customized_info_enabled = False
        mgr.exchange_aux_item_lens = False
        mgr.attn_tp_size = 2
        mgr.is_mla_backend = False
        mgr.kv_args = SimpleNamespace(
            gpu_id=1,
            engine_rank=1,
            page_size=2,
            total_kv_head_num=2,
            kv_head_num=1,
        )
        mgr.server_args = SimpleNamespace(chunked_prefill_size=4)
        return mgr

    def test_send_aux_uses_destination_row_stride(self):
        context = get_context().override_server_args(
            disaggregation_enable_kv_checksum=False
        )
        context.install()
        self.addCleanup(context.restore)
        for enabled in (False, True):
            with self.subTest(customized_info=enabled):
                agent = StagingFakeAgent()
                mgr = self._make_manager()
                mgr.customized_info_enabled = enabled
                mgr.exchange_aux_item_lens = enabled
                src_ptrs = [0x1000 + i * 0x10000 for i in range(12)]
                dst_ptrs = [0x2000 + i * 0x10000 for i in range(12)]
                # Only the hidden-states row may be longer on the decode.
                dst_lens = [64] * 10 + [128, 64] if enabled else None
                attach_nixl_transport(
                    mgr,
                    agent,
                    aux=src_ptrs,
                    peers=("peer",),
                    peer_aux=dst_ptrs,
                    peer_layout=nixl_peer_layout(aux_item_lens=dst_lens),
                )
                mgr.kv_args.aux_data_ptrs = src_ptrs
                mgr.kv_args.aux_item_lens = [64] * 12

                mgr.send_aux(mgr._peers["peer"], 2, 1)

                self.assertEqual(
                    [
                        (np.asarray(reqs).tolist(), kind)
                        for reqs, kind in agent.get_xfer_descs_calls
                    ],
                    [
                        ([[ptr + 128, 64, 0] for ptr in src_ptrs], "DRAM"),
                        (
                            [
                                [ptr + (128 if enabled and i == 10 else 64), 64, 0]
                                for i, ptr in enumerate(dst_ptrs)
                            ],
                            "DRAM",
                        ),
                    ],
                )

    def test_send_aux_rejects_metadata_buffer_count_mismatch(self):
        context = get_context().override_server_args(
            disaggregation_enable_kv_checksum=False
        )
        context.install()
        self.addCleanup(context.restore)
        agent = StagingFakeAgent()
        mgr = self._make_manager()
        attach_nixl_transport(
            mgr,
            agent,
            aux=[0x1000] * 8,
            peers=("peer",),
            peer_aux=[0x2000] * 9,
            peer_layout=nixl_peer_layout(aux_item_lens=[64] * 8),
        )
        mgr.customized_info_enabled = True
        mgr.exchange_aux_item_lens = True
        mgr.kv_args.aux_data_ptrs = [0x1000] * 8
        mgr.kv_args.aux_item_lens = [64] * 8

        with self.assertRaisesRegex(ValueError, "metadata buffer layout mismatch"):
            mgr.send_aux(mgr._peers["peer"], 0, 0)

        self.assertEqual(agent.get_xfer_descs_calls, [])


class TestNixlTransportWrites(CustomTestCase):
    def test_failed_registration_is_registered_again_on_retry(self):
        """A registration NIXL rejected must not count as registered: retrying
        it has to call NIXL again rather than return as if it had succeeded."""
        agent = StagingFakeAgent(register_result=[])
        transport = NixlTransport(agent=agent)
        key = NixlBufferKey(BufferKind.STAGING, 0)
        with self.assertRaises(RuntimeError):
            transport.register(key, 0x1000, 64, 0)

        agent.register_result = ["desc"]
        transport.register(key, 0x1000, 64, 0)

        self.assertEqual(len(agent.register_memory_calls), 2)

    def test_export_buffers_preserves_zero_length_positions_without_registering(self):
        """Elided KV and zero-pointer state keys stay in export order without
        being passed to NIXL's register_memory or deregister_memory."""
        agent = MagicMock()
        agent.name = "decode-0"
        agent.get_agent_metadata.return_value = b"meta"
        agent.register_memory.side_effect = lambda descs, kind: descs
        agent.get_reg_descs.side_effect = lambda descs, kind: (kind, list(descs))
        transport = NixlTransport(agent=agent)
        kv0 = NixlBufferKey(BufferKind.KV, 0)
        kv_elided = NixlBufferKey(BufferKind.KV, 1)
        aux0 = NixlBufferKey(BufferKind.AUX, 0)
        state_unreg = NixlBufferKey(BufferKind.STATE, 0, 0)

        transport.register_all(
            [
                Registration(key=kv0, ptr=0x1000, length=64, device=0),
                Registration(key=kv_elided, ptr=0, length=0, device=0),
                Registration(key=aux0, ptr=0x2000, length=32, device=-1),
                Registration(key=state_unreg, ptr=0, length=0, device=0),
            ]
        )
        self.assertEqual(
            agent.register_memory.call_args_list,
            [
                call([(0x1000, 64, 0, "")], "VRAM"),
                call([(0x2000, 32, 0, "")], "DRAM"),
            ],
        )

        desc = transport.export_buffers([kv0, kv_elided, aux0, state_unreg])
        self.assertEqual(desc.bases, [0x1000, 0, 0x2000, 0])
        self.assertEqual(desc.devices, [0, 0, -1, 0])

        transport.deregister([kv_elided, state_unreg])
        agent.deregister_memory.assert_not_called()

        transport.deregister([kv0, aux0])
        self.assertEqual(
            agent.deregister_memory.call_args_list,
            [
                call(("VRAM", [(0x1000, 64, 0, "")])),
                call(("DRAM", [(0x2000, 32, 0, "")])),
            ],
        )

    def test_import_buffers_rejects_length_mismatch_before_adding_remote_agent(self):
        """Mismatched keys/bases/devices must raise before mutating NIXL agent state."""
        keys = [NixlBufferKey(BufferKind.KV, 0), NixlBufferKey(BufferKind.KV, 1)]
        for bases, devices in (
            ([0x1000], [0, 0]),
            ([0x1000, 0x2000], [0]),
            ([0x1000], [0]),
        ):
            with self.subTest(bases=bases, devices=devices):
                agent = MagicMock()
                transport = NixlTransport(agent=agent)
                desc = NixlBufferDesc(
                    agent_name="decode-0",
                    metadata=b"meta",
                    bases=bases,
                    devices=devices,
                )
                with self.assertRaises(ValueError):
                    transport.import_buffers(desc, keys)
                agent.add_remote_agent.assert_not_called()
                self.assertEqual(transport._remotes, {})

    def test_reregister_reuses_loaded_agent_rejects_conflicting_metadata_and_reloads_all(
        self,
    ):
        """Re-importing an already-loaded agent with matching metadata reuses
        its NIXL generation so existing dlists stay valid; differing metadata is
        rejected before touching NIXL; reload() rebuilds every import's dlists;
        discard_registration() unloads only when the last import is removed."""
        agent = ReloadFakeAgent()
        transport = NixlTransport(agent=agent)
        key = NixlBufferKey(BufferKind.KV, 0)
        transport.register(key, 0x5000, 32, 0)
        transport.prepare(
            remote=None,
            layout=_KV_LAYOUT,
            runs=[StridedRun(key=key, offset=0, length=16, stride=16, count=2)],
        )
        desc1 = NixlBufferDesc(
            agent_name="decode-0", metadata=b"decode-0", bases=[0x1000], devices=[0]
        )
        desc2 = NixlBufferDesc(
            agent_name="decode-0", metadata=b"decode-0", bases=[0x2000], devices=[0]
        )
        conflicting = NixlBufferDesc(
            agent_name="decode-0", metadata=b"decode-other", bases=[0x3000], devices=[0]
        )
        remote1 = transport.import_buffers(desc1, [key])
        transport.prepare(
            remote=remote1,
            layout=_KV_LAYOUT,
            runs=[StridedRun(key=key, offset=0, length=16, stride=16, count=2)],
        )
        gen_before = agent.sections["decode-0"]

        with self.assertRaisesRegex(ValueError, "different metadata"):
            transport.import_buffers(conflicting, [key])
        self.assertEqual(agent.sections["decode-0"], gen_before)

        remote2 = transport.import_buffers(desc2, [key])
        self.assertEqual(agent.sections["decode-0"], gen_before)
        transport.prepare(
            remote=remote2,
            layout=_KV_LAYOUT,
            runs=[StridedRun(key=key, offset=0, length=16, stride=16, count=2)],
        )

        # Existing dlist on remote1 still posts on the same generation.
        idx = np.array([0], dtype=np.int64)
        (h1,) = transport.write_prepared(
            src_layout=_KV_LAYOUT,
            src_indices=idx,
            remote=remote1,
            dst_layout=_KV_LAYOUT,
            dst_indices=idx,
        )
        self.assertEqual(transport.status(h1).status, Status.DONE)

        # After a disconnect, reloading remote1 rebuilds both remote1 and remote2.
        del agent.sections["decode-0"]
        transport.reload(remote1)
        for remote in (remote1, remote2):
            (handle,) = transport.write_prepared(
                src_layout=_KV_LAYOUT,
                src_indices=idx,
                remote=remote,
                dst_layout=_KV_LAYOUT,
                dst_indices=idx,
            )
            self.assertEqual(transport.status(handle).status, Status.DONE)

        transport.discard_registration(remote2)
        self.assertTrue(transport.is_loaded(remote1))
        self.assertFalse(transport.is_prepared(remote=remote2, layout=_KV_LAYOUT))
        self.assertNotIn(remote2, transport._layouts)
        self.assertTrue(transport.is_prepared(remote=remote1, layout=_KV_LAYOUT))

        transport.discard_registration(remote1)
        self.assertFalse(transport.is_loaded(remote1))
        self.assertFalse(transport.is_prepared(remote=remote1, layout=_KV_LAYOUT))

    def test_import_buffers_does_not_reload_dropped_agent(self):
        """Re-importing an already-tracked agent whose NIXL metadata was dropped
        must leave reload() to the transfer worker."""
        agent = ReloadFakeAgent()
        transport = NixlTransport(agent=agent)
        key = NixlBufferKey(BufferKind.KV, 0)
        transport.register(key, 0x5000, 32, 0)
        transport.prepare(
            remote=None,
            layout=_KV_LAYOUT,
            runs=[StridedRun(key=key, offset=0, length=16, stride=16, count=2)],
        )
        desc1 = NixlBufferDesc(
            agent_name="decode-0", metadata=b"decode-0", bases=[0x1000], devices=[0]
        )
        desc2 = NixlBufferDesc(
            agent_name="decode-0", metadata=b"decode-0", bases=[0x2000], devices=[0]
        )
        remote1 = transport.import_buffers(desc1, [key])
        transport.prepare(
            remote=remote1,
            layout=_KV_LAYOUT,
            runs=[StridedRun(key=key, offset=0, length=16, stride=16, count=2)],
        )
        gen_before = agent.generations
        del agent.sections["decode-0"]
        self.assertFalse(transport.is_loaded(remote1))

        with patch.object(transport, "reload", wraps=transport.reload) as reload_spy:
            remote2 = transport.import_buffers(desc2, [key])

        reload_spy.assert_not_called()
        self.assertEqual(agent.generations, gen_before)
        self.assertFalse(transport.is_loaded(remote1))
        self.assertFalse(transport.is_loaded(remote2))

        transport.reload(remote1)
        self.assertTrue(transport.is_loaded(remote1))
        self.assertTrue(transport.is_loaded(remote2))
        idx = np.array([0], dtype=np.int64)
        (handle,) = transport.write_prepared(
            src_layout=_KV_LAYOUT,
            src_indices=idx,
            remote=remote1,
            dst_layout=_KV_LAYOUT,
            dst_indices=idx,
        )
        self.assertEqual(transport.status(handle).status, Status.DONE)


class DlistCaptureAgent:
    """Records prep_xfer_dlist descriptor arrays so tests can inspect them."""

    def __init__(self):
        self.calls = []  # (peer_name, np.ndarray, mem_kind)

    def register_memory(self, addrs, mem_type):
        return addrs

    def add_remote_agent(self, metadata):
        return metadata.decode("ascii")

    def check_remote_metadata(self, agent_name):
        return True

    def prep_xfer_dlist(self, peer_name, array, mem_kind):
        self.calls.append((peer_name, np.asarray(array), mem_kind))
        return f"handle_{len(self.calls)}"


class TestNixlHeteroTpReplicatedKV(CustomTestCase):
    """Regression guard for #31295.

    Prefill attention-TP1 -> decode TP4 on a model with only 2 KV heads forces
    GQA replication: decode ranks 0,1 share KV head 0 and ranks 2,3 share KV
    head 1. The shared source dlist must interleave one group per *unique*
    source head-slice (2), and each peer's head_group_idx must map replicated
    decode ranks via integer division (0,0,1,1). The pre-fix code used
    ``num_groups = decode_tp // prefill_tp`` (=4) -- addressing 2x past the
    registered source region, which NIXL rejects with NIXL_ERR_NOT_FOUND -- and
    a modulo head map (0,1,0,1).
    """

    TOTAL_KV_HEADS = 2
    DECODE_TP = 4
    PAGE_SIZE = 1
    BYTES_PER_HEAD = 128  # per token, per head slice
    SRC_KV_ITEM_LEN = TOTAL_KV_HEADS * BYTES_PER_HEAD  # both heads on one prefill rank
    DST_KV_ITEM_LEN = BYTES_PER_HEAD  # one replicated head per decode rank
    NUM_SLOTS = 4
    SRC_PTRS = [0x10000, 0x20000]  # K, V for the single local layer
    DST_PTRS = [0x30000, 0x40000]
    REGION_LEN = NUM_SLOTS * SRC_KV_ITEM_LEN

    def _make_manager(self, peer_name, decode_tp_rank=0):
        mgr = object.__new__(NixlKVManager)
        self.agent = DlistCaptureAgent()
        attach_nixl_transport(
            mgr,
            self.agent,
            kv=self.SRC_PTRS,
            peers=(peer_name,),
            peer_kv=self.DST_PTRS,
            peer_layout=nixl_peer_layout(
                attn_tp_size=self.DECODE_TP,
                tp_rank=decode_tp_rank,
                kv_item_len=self.DST_KV_ITEM_LEN,
                num_slots=self.NUM_SLOTS,
            ),
        )
        mgr.attn_tp_size = 1  # prefill attention TP = 1 (DP attention)
        mgr._slice_src = None
        mgr.kv_args = SimpleNamespace(
            gpu_id=0,
            engine_rank=0,
            page_size=self.PAGE_SIZE,
            prefill_start_layer=0,
            total_kv_head_num=self.TOTAL_KV_HEADS,
            kv_head_num=self.TOTAL_KV_HEADS,
            kv_item_lens=[self.SRC_KV_ITEM_LEN, self.SRC_KV_ITEM_LEN],
            kv_data_ptrs=list(self.SRC_PTRS),
            kv_data_lens=[self.REGION_LEN, self.REGION_LEN],
        )
        return mgr

    def test_src_dlist_stays_within_registered_region_and_num_groups(self):
        # Src dlist is built once (shared across peers) on the first call.
        mgr = self._make_manager("decode_0")
        slice_dst = mgr._init_hetero_tp_prep_handle(mgr._peers["decode_0"])

        # num_groups must be 2 (one per unique KV head), not decode_tp//prefill_tp=4.
        self.assertEqual(mgr._slice_src.num_groups, 2)
        self.assertEqual(slice_dst.head_group_idx, 0)

        # Every source run must lie inside a registered base region
        # [ptr, ptr+REGION_LEN), gaps between its blocks included. Pre-fix,
        # num_groups=4 pushed the top group past the region -> NIXL_ERR_NOT_FOUND.
        src_call = next(c for c in self.agent.calls if c[0] == "")
        src_array = src_call[1]
        regions = [(p, p + self.REGION_LEN) for p in self.SRC_PTRS]
        for addr, length, _dev, stride, count in src_array:
            addr = int(addr)
            end = addr + (int(count) - 1) * int(stride) + int(length)
            self.assertTrue(
                any(lo <= addr and end <= hi for lo, hi in regions),
                f"run [{addr:#x}, {end:#x}) escapes all registered source "
                f"regions {[(hex(lo), hex(hi)) for lo, hi in regions]}",
            )


class ReloadFakeAgent:
    """NIXL remote metadata as on the NIXL 1.3.0 CI floor: each load starts a
    new generation, and an old handle's failure unloads the peer by name."""

    def __init__(self):
        self.sections = {}
        self.generations = 0
        self.fail_prep_for = None

    def register_memory(self, addrs, mem_type):
        return addrs

    def add_remote_agent(self, metadata):
        name = metadata.decode("ascii")
        self.generations += 1
        self.sections[name] = self.generations
        return name

    def remove_remote_agent(self, name):
        del self.sections[name]

    def check_remote_metadata(self, name):
        return name in self.sections

    def prep_xfer_dlist(self, name, descs, mem_kind):
        if name and (name not in self.sections or name == self.fail_prep_for):
            raise RuntimeError("NIXL_ERR_NOT_FOUND")
        return name, self.sections.get(name)

    def make_prepped_xfer(self, op, src, src_indices, dst, dst_indices, notif=b""):
        name, generation = dst
        if generation != self.sections.get(name):
            raise RuntimeError("NIXL_ERR_NOT_FOUND")
        return name, generation

    def get_xfer_descs(self, descs, mem_kind):
        return descs

    def initialize_xfer(self, op, src, dst, name, notif=b""):
        if name not in self.sections:
            raise RuntimeError("NIXL_ERR_NOT_FOUND")
        return name, self.sections[name]

    def transfer(self, handle):
        return "PROC"

    def check_xfer_state(self, handle):
        name, generation = handle
        if name not in self.sections:
            raise RuntimeError("NIXL_ERR_NOT_FOUND")
        if generation != self.sections[name]:
            del self.sections[name]
            raise RuntimeError("NIXL_ERR_REMOTE_DISCONNECT")
        return "DONE"


class TestNixlInvalidatedPeerReload(CustomTestCase):
    def _assert_reloaded_kv_transfer(self, mgr):
        (handle,) = mgr.send_kvcache(
            mgr._peers["dropped"],
            np.array([1], dtype=np.int32),
            np.array([2], dtype=np.int32),
        )
        self.assertEqual(handle.xfer, ("dropped", self.agent.sections["dropped"]))

    def _make_manager(self, peers):
        mgr = object.__new__(NixlKVManager)
        mgr.customized_info_enabled = False
        mgr.exchange_aux_item_lens = False
        self.agent = ReloadFakeAgent()
        attach_nixl_transport(mgr, self.agent, kv=[0x1000, 0x2000])
        mgr.disaggregation_mode = DisaggregationMode.PREFILL
        mgr.is_mla_backend = False
        mgr.is_hybrid_mla_backend = False
        mgr.attn_tp_size = 1
        mgr.pp_size = 1
        mgr.dcp_size = 1
        mgr.dcp_rank = 0
        mgr.src_mem_kind = "VRAM"
        mgr._num_slots_src = 4
        mgr._prepared_state_plans = weakref.WeakKeyDictionary()
        mgr._prepared_state_components = frozenset()
        mgr._state_layout_rejections = weakref.WeakKeyDictionary()
        mgr._peer_reload_lock = threading.Lock()
        mgr._peer_reload_times = weakref.WeakKeyDictionary()
        mgr.kv_args = SimpleNamespace(
            gpu_id=0,
            engine_rank=0,
            num_draft_entries=0,
            kv_layer_ids=[],
            kv_data_ptrs=[0x1000, 0x2000],
            kv_data_lens=[64, 64],
            kv_item_lens=[16, 16],
            aux_data_ptrs=[0],
            aux_item_lens=[16],
        )
        for name in peers:
            reg = nixl_registration(
                name,
                endpoint="127.0.0.1",
                dst_port=5555,
                gpu_id=0,
                kv=[0x3000, 0x4000],
                aux=[0],
                layout=nixl_peer_layout(
                    attn_tp_size=1,
                    tp_rank=0,
                    kv_item_len=16,
                    kv_item_lens=[16, 16],
                    kv_mem_kinds=["VRAM", "VRAM"],
                    num_slots=4,
                ),
            )
            peer = mgr._import_peer(reg)
            mgr._peers[name] = mgr._prepare_payload_xfer(peer)
        return mgr

    def test_failed_room_reloads_the_invalidated_peer_for_later_rooms(self):
        """A peer invalidated mid-room must serve later rooms again, even after
        the failed room's posted handles fail and the room is cleared."""
        peers = ["healthy", "dropped"]
        mgr = self._make_manager(peers)
        healthy_remote = mgr._peers["healthy"].remote
        healthy_layouts = dict(mgr.transport._layouts[healthy_remote])
        mgr.request_status = {}
        mgr.transfer_infos = {}
        mgr.req_to_decode_prefix_len = {}
        for room in (31, 32):
            mgr.request_status[room] = KVPoll.WaitingForInput
            mgr.req_to_decode_prefix_len[room] = 0
            mgr.transfer_infos[room] = {
                mgr._peers[name]: _transfer_info(
                    room, name, port=5555 + i, required=len(peers)
                )
                for i, name in enumerate(peers)
            }
        mgr.enable_staging = False
        mgr.enable_kv_packing = False
        mgr._kv_packers = []
        mgr.enable_deferred_decode_kv_release = False
        mgr._staging_ctx = None
        mgr._staging_outstanding = defaultdict(int)
        mgr._deferred_ack_targets = {}
        mgr._deferred_ack_poisoned_rooms = set()
        mgr.failure_lock = threading.Lock()
        mgr.failure_records = {}
        mgr.send_kv_status_message = MagicMock()
        # A remote disconnect while posting dropped's aux unloads the peer and
        # leaves its KV handle posted.
        disconnect = {"dropped"}

        def send_aux(peer, *args):
            if peer.agent_name in disconnect:
                disconnect.discard(peer.agent_name)
                self.agent.remove_remote_agent(peer.agent_name)
                raise RuntimeError("NIXL_ERR_REMOTE_DISCONNECT")
            return [
                NixlHandle(xfer=(peer.agent_name, self.agent.sections[peer.agent_name]))
            ]

        mgr.send_aux = send_aux
        # The sender clears a room as soon as it sees it failed.
        update_status = mgr.update_status

        def update_status_and_clear(room, status):
            update_status(room, status)
            if status == KVPoll.Failed:
                mgr.transfer_infos.pop(room, None)

        mgr.update_status = update_status_and_clear
        chunks = [
            TransferKVChunk(
                room=room,
                prefill_kv_indices=np.array([1], dtype=np.int32),
                index_slice=slice(0, 1),
                is_last_chunk=True,
                prefill_aux_index=0,
                state_indices=None,
            )
            for room in (31, 32)
        ]
        queue = SimpleNamespace(get=MagicMock(side_effect=[*chunks, SystemExit()]))

        with self.assertRaises(SystemExit):
            mgr.transfer_worker(queue)

        self.assertEqual(mgr.request_status[31], KVPoll.Failed)
        self.assertIn(31, mgr.failure_records)
        self.assertEqual(mgr.request_status[32], KVPoll.Success)
        for name, layout in healthy_layouts.items():
            self.assertIs(mgr.transport._layouts[healthy_remote][name], layout)

    def test_failed_rebuild_leaves_the_peer_to_a_later_reload(self):
        """A reload whose dlists cannot be rebuilt must leave the peer invalid,
        so a later failure past the interval reloads it."""
        mgr = self._make_manager(["dropped"])
        dropped = mgr._peers["dropped"]
        self.agent.remove_remote_agent("dropped")
        for now, prep_fails, reloaded in (
            (100.0, True, False),
            (100.5, False, False),
            (101.5, False, True),
        ):
            self.agent.fail_prep_for = "dropped" if prep_fails else None
            with patch(
                "sglang.srt.disaggregation.nixl.conn.time.monotonic",
                return_value=now,
            ):
                mgr._reload_invalidated_peers({dropped: None})
            self.assertEqual(self.agent.check_remote_metadata("dropped"), reloaded, now)

        self._assert_reloaded_kv_transfer(mgr)

    def test_failed_load_keeps_the_dlists_for_a_later_reload(self):
        """Sends to the peer stay on the prepared path once a later reload succeeds."""
        mgr = self._make_manager(["dropped"])
        self.agent.remove_remote_agent("dropped")
        remote = mgr._peers["dropped"].remote
        with patch.object(
            self.agent,
            "add_remote_agent",
            side_effect=RuntimeError("NIXL_ERR_BACKEND"),
        ):
            with self.assertRaises(RuntimeError):
                mgr.transport.reload(remote)

        mgr.transport.reload(remote)

        self._assert_reloaded_kv_transfer(mgr)

    def test_state_dlist_failing_to_rebuild_leaves_kv_on_the_peer(self):
        """A reload whose state dlist cannot be rebuilt must keep the peer loaded
        with its prepared KV path and send state generically, not drop the peer."""
        mgr = self._make_manager(["dropped"])
        peer = mgr._peers["dropped"]
        mgr.transport.prepare(
            remote=peer.remote,
            layout=_STATE_LAYOUT,
            runs=[
                StridedRun(
                    key=peer.keys.kv[0], offset=0x100, length=16, stride=16, count=1
                )
            ],
            optional=True,
        )
        mgr.transport.prepare(
            remote=None,
            layout="state:0",
            runs=[
                StridedRun(
                    key=mgr._local_keys.kv[0], offset=0, length=16, stride=16, count=1
                )
            ],
        )
        mgr._prepared_state_plans[peer] = _PreparedStatePlan(
            src_layout="state:0", components={}
        )
        self.agent.remove_remote_agent("dropped")
        prep = self.agent.prep_xfer_dlist

        def prep_failing_state(name, descs, mem_kind):
            if 0x3100 in np.asarray(descs)[:, 0]:
                raise RuntimeError("NIXL_ERR_NOT_FOUND")
            return prep(name, descs, mem_kind)

        with patch.object(self.agent, "prep_xfer_dlist", prep_failing_state):
            mgr._reload_invalidated_peers({peer: None})

        self.assertTrue(self.agent.check_remote_metadata("dropped"))
        self.assertFalse(
            mgr.transport.is_prepared(remote=peer.remote, layout=_STATE_LAYOUT)
        )
        self.assertFalse(mgr.transport.is_prepared(remote=None, layout="state:0"))
        self.assertNotIn(peer, mgr._prepared_state_plans)
        self._assert_reloaded_kv_transfer(mgr)

    def test_optional_state_dlist_failure_on_another_import_keeps_agent_loaded(self):
        """A state dlist rebuild failure on an earlier import of the same agent
        must not unload the agent; the other import keeps its KV and state paths
        while the degraded import falls back to generic state transfer."""
        mgr = self._make_manager([])
        attach_nixl_transport(mgr, self.agent, kv=[0x1000, 0x2000], state=[[0x10000]])
        mgr.state_tp_size = 1
        mgr._prepared_state_components = frozenset({0})
        mgr.kv_args = SimpleNamespace(
            gpu_id=0,
            engine_rank=0,
            num_draft_entries=0,
            kv_layer_ids=[],
            kv_data_ptrs=[0x1000, 0x2000],
            kv_data_lens=[64, 64],
            kv_item_lens=[16, 16],
            aux_data_ptrs=[0],
            aux_item_lens=[16],
            state_types=[StateType.MAMBA],
            state_data_ptrs=[[0x10000]],
            state_data_lens=[[64]],
            state_item_lens=[[16]],
            state_layer_ids=[[0]],
            mla_compression_ratios=None,
        )

        def register_import(kv, state_ptr):
            reg = nixl_registration(
                "dropped",
                endpoint="127.0.0.1",
                dst_port=5555,
                gpu_id=0,
                kv=kv,
                aux=[0],
                state=[[state_ptr]],
                layout=nixl_peer_layout(
                    attn_tp_size=1,
                    tp_rank=0,
                    kv_item_len=16,
                    kv_item_lens=[16, 16],
                    kv_mem_kinds=["VRAM", "VRAM"],
                    num_slots=4,
                    state_data_lens=[[64]],
                    state_item_lens=[[16]],
                    state_layer_ids=[[0]],
                ),
            )
            peer = mgr._prepare_payload_xfer(mgr._import_peer(reg))
            mgr._prepare_state_xfer(peer)
            mgr._peers["dropped"] = peer
            return peer

        old_peer = register_import([0x3000, 0x4000], 0x3100)
        new_peer = register_import([0x5000, 0x6000], 0x5200)
        self.assertIn(old_peer, mgr._prepared_state_plans)
        self.assertIn(new_peer, mgr._prepared_state_plans)
        old_src_layout = mgr._prepared_state_plans[old_peer].src_layout
        new_src_layout = mgr._prepared_state_plans[new_peer].src_layout
        self.assertEqual(old_src_layout, f"{_STATE_LAYOUT}:0")
        self.assertEqual(new_src_layout, f"{_STATE_LAYOUT}:1")

        self.agent.remove_remote_agent("dropped")
        prep = self.agent.prep_xfer_dlist

        def prep_failing_old_state(name, descs, mem_kind):
            if 0x3100 in np.asarray(descs)[:, 0]:
                raise RuntimeError("NIXL_ERR_NOT_FOUND")
            return prep(name, descs, mem_kind)

        with patch.object(self.agent, "prep_xfer_dlist", prep_failing_old_state):
            mgr._reload_invalidated_peers({new_peer: None})

        self.assertTrue(self.agent.check_remote_metadata("dropped"))
        self.assertTrue(
            mgr.transport.is_prepared(remote=new_peer.remote, layout=_STATE_LAYOUT)
        )
        self.assertIn(new_peer, mgr._prepared_state_plans)
        self.assertFalse(
            mgr.transport.is_prepared(remote=old_peer.remote, layout=_STATE_LAYOUT)
        )
        self._assert_reloaded_kv_transfer(mgr)
        (old_kv_handle,) = mgr.send_kvcache(
            old_peer,
            np.array([1], dtype=np.int32),
            np.array([2], dtype=np.int32),
        )
        self.assertEqual(
            old_kv_handle.xfer, ("dropped", self.agent.sections["dropped"])
        )

        with patch.object(
            mgr, "_send_prepared_states", wraps=mgr._send_prepared_states
        ) as send_prepared:
            state_handles = list(mgr.maybe_send_extra(old_peer, [[1]], [[2]]))
        send_prepared.assert_not_called()
        self.assertEqual(
            [h.xfer for h in state_handles],
            [("dropped", self.agent.sections["dropped"])],
        )
        self.assertNotIn(old_peer, mgr._prepared_state_plans)
        self.assertFalse(mgr.transport.is_prepared(remote=None, layout=old_src_layout))
        self.assertTrue(mgr.transport.is_prepared(remote=None, layout=new_src_layout))

        with patch.object(
            mgr, "_send_prepared_states", wraps=mgr._send_prepared_states
        ) as send_prepared:
            new_state_handles = list(mgr.maybe_send_extra(new_peer, [[1]], [[2]]))
        send_prepared.assert_called_once()
        self.assertEqual(
            [h.xfer for h in new_state_handles],
            [("dropped", self.agent.sections["dropped"])],
        )


class TestNixlUnifiedMemory(CustomTestCase):
    def _manager(self):
        mgr = object.__new__(NixlKVManager)
        mgr.enable_unified_memory = True
        self.agent = StagingFakeAgent()
        mgr.attn_tp_size = mgr.state_tp_size = mgr.pp_size = mgr.dcp_size = 1
        mgr.dcp_rank = 0
        mgr.is_mla_backend = mgr.is_hybrid_mla_backend = False
        mgr.kv_args = SimpleNamespace(
            gpu_id=0,
            page_size=16,
            prefill_start_layer=0,
            dsa_kv_format=None,
            kv_data_ptrs=[0x10000],
            kv_data_lens=[65536],
            kv_item_lens=[256],
            kv_data_mem_kinds=["VRAM"],
            kv_layer_ids=[],
            state_types=[StateType.SWA, StateType.MAMBA],
            state_wire_keys=["window", "state"],
            state_data_ptrs=[[0x10000], [0x10000]],
            state_data_lens=[[65536], [65536]],
            state_item_lens=[[128], [512]],
            aux_data_ptrs=[0x30000],
            aux_data_lens=[64],
        )
        mgr.transport = NixlTransport(agent=self.agent)
        mgr._local_keys = BufferKeys.for_buffers(
            mgr.kv_args.kv_data_ptrs,
            mgr.kv_args.aux_data_ptrs,
            mgr.kv_args.state_data_ptrs,
        )
        mgr._staging_keys = {}
        mgr._peers = {}
        mgr._peer_agents = {}
        mgr._prepared_state_plans = weakref.WeakKeyDictionary()
        mgr._state_layout_indices = itertools.count()
        mgr._state_layout_rejections = weakref.WeakKeyDictionary()
        return mgr

    def _registration(
        self,
        mgr,
        name="peer",
        *,
        kv=(0x40000,),
        aux=(0x30000,),
        state=((0x40000,), (0x40000,)),
        kv_mem_kinds=None,
        **layout_fields,
    ):
        kinds = list(kv_mem_kinds) if kv_mem_kinds is not None else ["VRAM"] * len(kv)
        layout = nixl_peer_layout(
            **{
                "attn_tp_size": 1,
                "kv_item_lens": [256],
                "kv_mem_kinds": kinds,
                "state_item_lens": [[128], [512]],
                "unified_layout": mgr._unified_wire_layout(),
                "dsa_kv_format": None,
                **layout_fields,
            }
        )
        return nixl_registration(
            name,
            metadata=b"metadata",
            kv=kv,
            aux=aux,
            state=state,
            kv_mem_kinds=kinds,
            layout=layout,
        )

    def test_num_kv_slots_skips_elided_zero_entries(self):
        self.assertEqual(num_kv_slots([128, 0, 512], [32, 0, 128]), 4)
        self.assertEqual(num_kv_slots([0, 0], [0, 0]), 0)

    def _elided_kv_manager(self, src_sizes, peer_sizes):
        mgr = self._manager()
        mgr.enable_unified_memory = False
        mgr.is_mla_backend = True
        mgr._num_slots_src = 4
        mgr.kv_args.kv_data_ptrs = [
            i * 0x1000 if size else 0 for i, size in enumerate(src_sizes, start=1)
        ]
        mgr.kv_args.kv_item_lens = src_sizes
        mgr.kv_args.kv_data_mem_kinds = ["VRAM"] * len(src_sizes)
        mgr.kv_args.kv_data_lens = [size * mgr._num_slots_src for size in src_sizes]
        dst_ptrs = [0x4000, 0x5000, 0x6000]
        agent = MagicMock(spec=ReloadFakeAgent, wraps=ReloadFakeAgent())
        attach_nixl_transport(mgr, agent, kv=mgr.kv_args.kv_data_ptrs)
        for name, sizes in peer_sizes.items():
            mgr._peers[name] = nixl_peer(
                mgr.transport,
                name,
                kv=dst_ptrs,
                aux=[0x30000],
                state=[[0x40000], [0x40000]],
                layout=nixl_peer_layout(
                    kv_item_lens=sizes,
                    kv_mem_kinds=["VRAM"] * 3,
                    num_slots=4,
                    state_item_lens=[[128], [512]],
                ),
            )
        return mgr, agent

    def test_prepared_kv_skips_elided_layers(self):
        mgr, agent = self._elided_kv_manager([32, 0, 128], {"peer": [32, 32, 128]})
        peer = mgr._prepare_payload_xfer(mgr._peers["peer"])
        mgr.send_kvcache(peer, np.array([1], np.int32), np.array([2], np.int32))

        # Skip the middle layer on both sides even though the peer allocated it.
        src, dst = agent.prep_xfer_dlist.call_args_list
        np.testing.assert_array_equal(src.args[1][:, 0], [0x1000, 0x3000])
        np.testing.assert_array_equal(dst.args[1][:, 0], [0x4000, 0x6000])
        agent.make_prepped_xfer.assert_called_once()
        _, _, src_indices, _, dst_indices = agent.make_prepped_xfer.call_args.args
        np.testing.assert_array_equal(src_indices, [1, 5])
        np.testing.assert_array_equal(dst_indices, [2, 6])

    def test_source_layout_tracks_which_layers_each_peer_skips(self):
        mgr, agent = self._elided_kv_manager(
            [32, 32, 128], {"first": [32, 0, 128], "second": [0, 32, 128]}
        )
        for peer in mgr._peers.values():
            mgr._prepare_payload_xfer(peer)

        # Both peers need two layers, but the first source layer differs.
        sources = [
            call.args[1][:, 0].tolist()
            for call in agent.prep_xfer_dlist.call_args_list
            if not call.args[0]
        ]
        self.assertEqual(sources, [[0x1000, 0x3000], [0x2000, 0x3000]])

    def test_plain_layout_rejection_does_not_prevent_next_peer(self):
        """Reject incompatible rows and preserve the stride of padded host pages."""
        mgr = self._manager()
        mgr.enable_unified_memory = False
        mgr.is_hybrid_mla_backend = False
        mgr.disaggregation_mode = DisaggregationMode.PREFILL
        mgr.requires_dcp_relayout = MagicMock(return_value=False)
        mgr.check_peer_aux_buffer_count = MagicMock()
        mgr._prepare_state_xfer = MagicMock()
        agent = DlistCaptureAgent()
        mgr.transport = NixlTransport(agent=agent)
        mgr._num_slots_src = 4
        mgr.transport.register(mgr._local_keys.kv[0], 0x10000, 4 * 256, 0)
        raw, packed = "raw_fp8:240:16", "fp8_ds_mla:240:16"
        for number, (src_format, dst_format, kind, stride, valid) in enumerate(
            (
                (None, None, "VRAM", 0, False),
                (None, None, "VRAM", 128, False),
                (None, None, "VRAM", 512, False),
                (raw, packed, "DRAM", 512, False),
                (packed, raw, "DRAM", 256, False),
                (raw, None, "DRAM", 512, False),
                (None, raw, "DRAM", 512, False),
                (raw, raw, "DRAM", 128, False),
                (None, None, "DRAM", 512, True),
                (raw, raw, "DRAM", 512, True),
                (raw, None, "DRAM", 256, True),
            )
        ):
            with self.subTest(src=src_format, dst=dst_format, kind=kind, stride=stride):
                mgr.kv_args.dsa_kv_format = src_format
                reg = self._registration(
                    mgr,
                    f"peer-{number}",
                    kv_mem_kinds=[kind],
                    num_slots=4,
                    dsa_kv_format=dst_format,
                    kv_item_lens=[stride],
                )
                mgr._on_register(reg)
                stored = mgr._peers[reg.agent_name]
                if not valid:
                    self.assertIn("KV", stored.layout_rejection)
                    self.assertIsNone(stored.remote)
                else:
                    self.assertIsNone(stored.layout_rejection)
                    self.assertIsNotNone(stored.remote)
                    name, runs, mem_kind = agent.calls[-1]
                    self.assertEqual((name, mem_kind), (reg.agent_name, kind))
                    self.assertEqual(runs.tolist(), [[0x40000, 256, 0, stride, 4]])
                    if stride > 256:
                        mgr.transport.discard_prepared(
                            remote=stored.remote, layout=_KV_LAYOUT
                        )
                        with patch.object(
                            mgr, "_transfer_copies", return_value=[]
                        ) as write:
                            mgr.send_kvcache(stored, [0, 1], [2, 3])
                        (copy,) = write.call_args.args[1]
                        self.assertEqual(
                            copy.ranges.tolist(),
                            [[0, 2 * stride, 256], [256, 3 * stride, 256]],
                        )

    def test_registration_roundtrip_and_legacy_marker(self):
        mgr = self._manager()
        mgr.enable_staging = mgr.exchange_aux_item_lens = False
        mgr.local_ip, mgr.rank_port = "127.0.0.1", 5555
        mgr.dcp_size, mgr.dcp_rank = 1, 0
        mgr.kv_args.engine_rank = 0
        mgr.kv_args.state_layer_ids = [[], []]
        mgr.kv_args.draft_rows_dcp_collapsed = False
        mgr.kv_args.state_dim_per_tensor = []
        self.agent.name = "decode"
        self.agent.get_agent_metadata = lambda: b"metadata"
        mgr.register_buffer_to_engine()
        message = mgr.build_receiver_registration_message()[1:]
        peer = nixl_legacy.parse_register(message)
        self.assertEqual(peer.layout.unified_layout, mgr._unified_wire_layout())
        mgr._validate_unified_peer(peer)
        legacy = nixl_legacy.parse_register(message[:-1])
        self.assertIsNone(legacy.layout.unified_layout)
        with self.assertRaisesRegex(ValueError, "layout mismatch"):
            mgr._validate_unified_peer(legacy)
        mgr.enable_unified_memory = False
        self.assertEqual(mgr.build_receiver_registration_message()[1:], message[:-1])
        mgr.kv_args.dsa_kv_format = "raw_fp8:240:16"
        plain = mgr.build_receiver_registration_message()[1:]
        self.assertEqual(
            nixl_legacy.parse_register(plain).layout.dsa_kv_format,
            mgr.kv_args.dsa_kv_format,
        )
        self.assertIsNone(legacy.layout.dsa_kv_format)
        mgr._validate_unified_peer(legacy)
        with self.assertRaisesRegex(ValueError, "layout mismatch"):
            mgr._validate_unified_peer(peer)

        # A rejected REGISTER and a failed import must not block a corrected retry.
        mgr.disaggregation_mode = DisaggregationMode.PREFILL
        mgr.check_peer_aux_buffer_count = MagicMock()
        mgr._prepare_payload_xfer = MagicMock(side_effect=lambda p: p)
        mgr._prepare_state_xfer = MagicMock()
        mgr._on_prefill_inbound(peer)
        self.assertIsNotNone(mgr._peers["decode"].layout_rejection)
        self.assertIsNone(mgr._peers["decode"].remote)
        with patch.object(
            self.agent, "add_remote_agent", side_effect=RuntimeError("offline")
        ):
            mgr._on_prefill_inbound(nixl_legacy.parse_register(plain))
        self.assertIn("offline", mgr._peers["decode"].layout_rejection)
        self.assertIsNone(mgr._peers["decode"].remote)
        mgr._prepare_payload_xfer.assert_not_called()

        self.agent.remove_remote_agent = MagicMock()
        with patch.object(
            mgr, "_prepare_payload_xfer", side_effect=RuntimeError("prep_xfer_dlist")
        ):
            mgr._on_prefill_inbound(nixl_legacy.parse_register(plain))
        self.assertIn("prep_xfer_dlist", mgr._peers["decode"].layout_rejection)
        self.assertIsNone(mgr._peers["decode"].remote)
        self.agent.remove_remote_agent.assert_called_once_with("decode")

        mgr._on_prefill_inbound(nixl_legacy.parse_register(plain))
        registered = mgr._peers["decode"]
        self.assertIsNone(registered.layout_rejection)
        self.assertIsNotNone(registered.remote)
        mgr._invalidate_peer_registration("decode", ValueError("bad REGISTER"))
        invalidated = mgr._peers["decode"]
        self.assertIsNot(invalidated, registered)
        self.assertIsNone(registered.layout_rejection)
        self.assertIsNone(invalidated.remote)
        self.assertIn("bad REGISTER", invalidated.layout_rejection)

        mgr._on_prefill_inbound(nixl_legacy.parse_register(plain))
        reregistered = mgr._peers["decode"]
        self.assertIsNot(reregistered, invalidated)
        self.assertIsNone(reregistered.layout_rejection)
        self.assertIsNotNone(reregistered.remote)
        self.assertEqual(mgr._prepare_payload_xfer.call_count, 2)

    def test_peer_checks_all_entry_geometry_before_preparing(self):
        mgr = self._manager()
        mgr.requires_dcp_relayout = MagicMock(return_value=False)
        self.agent.add_remote_agent = MagicMock()
        mgr.disaggregation_mode = DisaggregationMode.PREFILL
        mgr.check_peer_aux_buffer_count = MagicMock()
        mgr._prepare_payload_xfer = MagicMock(side_effect=lambda p: p)
        mgr._prepare_state_xfer = MagicMock()
        for field, value in (
            (None, None),
            ("unified_layout", None),
            ("unified_layout", {**mgr._unified_wire_layout(), "page_size": 32}),
            (
                "unified_layout",
                {**mgr._unified_wire_layout(), "state_wire_keys": ["other", "state"]},
            ),
            ("attn_tp_size", 2),
            ("kv_item_lens", [512]),
            ("kv", [0x40000, 0x50000]),
            ("state_item_lens", [[128], [1024]]),
            ("state", [[0x40000]]),
        ):
            with self.subTest(field=field, value=value):
                kwargs = {} if field is None else {field: value}
                reg = self._registration(mgr, **kwargs)
                mgr._peers.clear()
                self.agent.add_remote_agent.reset_mock()
                mgr._prepare_payload_xfer.reset_mock()
                mgr._prepare_state_xfer.reset_mock()
                mgr._on_register(reg)
                stored = mgr._peers["peer"]
                if field is None:
                    self.assertIsNone(stored.layout_rejection)
                    self.assertIsNotNone(stored.remote)
                    self.agent.add_remote_agent.assert_called_once_with(b"metadata")
                    mgr._prepare_payload_xfer.assert_called_once_with(stored)
                    mgr._prepare_state_xfer.assert_called_once_with(stored)
                else:
                    self.assertIn("NIXL unified-memory PD", stored.layout_rejection)
                    self.assertIsNone(stored.remote)
                    self.agent.add_remote_agent.assert_not_called()
                    mgr._prepare_payload_xfer.assert_not_called()
                    mgr._prepare_state_xfer.assert_not_called()


class _StopServing(Exception):
    pass


class TestNixlLegacyControlMessages(CustomTestCase):
    def test_malformed_frames_are_dropped_and_the_listener_keeps_serving(self):
        """A truncated or misaligned frame must be dropped, not end the
        listener thread with IndexError or struct.error."""
        transfer = nixl_legacy.encode_transfer(
            room=5,
            host="127.0.0.1",
            port=1234,
            agent_name="healthy",
            kv_indices=np.arange(4, dtype=np.int32),
            aux_index=0,
            state_indices=[[1, 2]],
            required_dst_info_num=1,
            decode_prefix_len=None,
            is_dummy=False,
        )
        misaligned = list(transfer)
        misaligned[8] = b"\x01"
        inbox = iter(
            [
                [],
                [GUARD, b"None", b"127.0.0.1"],
                [GUARD, b"None", b"127.0.0.1", b"1234", b"decode"],
                [GUARD, b"None", b"127.0.0.1", b"1234", b"healthy\xff"],
                transfer[:4],
                misaligned,
                [WATERMARK_TAG],
                [ABORT_TAG, b"7"],
            ]
        )

        def recv():
            msg = next(inbox, None)
            if msg is None:
                raise _StopServing
            return msg

        mgr = object.__new__(NixlKVManager)
        mgr.enable_staging = True
        stale = nixl_peer(None, "decode")
        healthy = nixl_peer(None, "healthy")
        mgr._peers = {
            "decode": stale,
            "healthy": healthy,
        }
        mgr._on_abort_notification = MagicMock()
        with self.assertRaises(_StopServing):
            mgr._serve_control_messages(
                recv, mgr._parse_prefill_inbound, mgr._on_prefill_inbound
            )
        mgr._on_abort_notification.assert_called_once_with(AbortNotification(room=7))
        self.assertIsNone(mgr._peers["healthy"].layout_rejection)
        self.assertIsNotNone(mgr._peers["decode"].layout_rejection)
        with self.assertRaisesRegex(ValueError, "NIXL peer registration failed"):
            mgr._prepare_payload_xfer(mgr._peers["decode"])


class TestNixlPrefillComplete(CustomTestCase):
    def test_send_while_bootstrapping_is_queued_on_the_bootstrap_thread(self):
        mgr = object.__new__(NixlKVManager)
        mgr.disaggregation_mode = DisaggregationMode.PREFILL
        mgr.request_status = {1: KVPoll.Bootstrapping, 2: KVPoll.WaitingForInput}
        peer = nixl_peer(None, "agent", addr=("decode", 2))
        mgr._peers = {"agent": peer}
        mgr.transfer_infos = {2: {peer: SimpleNamespace(dst_port=7)}}
        mgr.req_to_decode_prefix_len = {}
        mgr.is_mla_backend = False
        mgr.enable_staging = False
        puts = []
        mgr.transfer_queues = [
            SimpleNamespace(
                put=lambda chunk: puts.append((chunk, threading.current_thread()))
            )
        ]
        mgr.deferred_bootstrap = DeferredBootstrap(8)
        owner = object()
        mgr.deferred_bootstrap.open(1, owner)
        mgr.deferred_bootstrap.complete(1, owner)
        mgr._prefill_unique_rank = MagicMock(return_value=0)
        mgr._send_multipart_locked = MagicMock()

        # A parked request's last send, built before decode's transfer info.
        mgr.add_transfer_request(1, np.array([3], np.int32), slice(0, 1), True, 0)
        self.assertEqual(puts, [])
        self.assertEqual(mgr.send_counts(1), (1, 0))

        mgr.server_socket = SimpleNamespace(
            recv_multipart=MagicMock(
                side_effect=[
                    [b"BOOTSTRAP", b"1", b"decode", b"2"],
                    [GUARD, b"1", b"decode", b"2", b"agent"]
                    + [np.array([5], np.int32).tobytes(), b"0", b"1"],
                    SystemExit(),
                ]
            )
        )
        threads = []
        real_thread = threading.Thread

        def make_thread(target):
            def run():
                # The fake socket ends the loop with SystemExit.
                with contextlib.suppress(SystemExit):
                    target()

            threads.append(real_thread(target=run))
            return threads[-1]

        with patch.object(threading, "Thread", side_effect=make_thread):
            mgr._start_bootstrap_thread()
        threads[0].join(5)
        self.assertFalse(threads[0].is_alive())

        # BOOTSTRAP registered decode's endpoint, which heard the readiness.
        [(endpoint, parts), _] = mgr._send_multipart_locked.call_args
        self.assertEqual(endpoint, "tcp://decode:2")
        self.assertEqual(parts[0], b"KV_STATUS")
        self.assertEqual(int(parts[2]), KVPoll.WaitingForInput)
        [(chunk, thread)] = puts
        self.assertTrue(chunk.is_last_chunk)
        self.assertIs(thread, threads[0])
        self.assertEqual(mgr.send_counts(1), (1, 0))

        # A send after the transfer info is queued and counted at once.
        mgr.add_transfer_request(2, np.array([4], np.int32), slice(0, 1), True, 0)
        self.assertEqual(len(puts), 2)
        self.assertIs(puts[1][1], threading.current_thread())
        self.assertEqual(mgr.send_counts(2), (1, 0))


if __name__ == "__main__":
    unittest.main()
