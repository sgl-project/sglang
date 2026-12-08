"""Basic CPU unit tests for NIXL disaggregation control paths."""

import contextlib
import sys
import threading
import types
import unittest
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import requests

from sglang.srt.disaggregation.base.conn import (
    KVPoll,
    KVTransferDestination,
    StateType,
)
from sglang.srt.disaggregation.common.bootstrap import DeferredBootstrap
from sglang.srt.disaggregation.common.conn import CommonKVManager
from sglang.srt.disaggregation.common.staging_handler import PrefillStagingContext
from sglang.srt.disaggregation.common.utils import TransferKVChunk
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.nixl.buffers import (
    BufferKeys,
    BufferKind,
    NixlBufferKey,
)
from sglang.srt.disaggregation.nixl.conn import (
    _KV_HOST_LAYOUT,
    _KV_LAYOUT,
    _STATE_LAYOUT,
    GUARD,
    KVArgsRegisterInfo,
    NixlKVManager,
    NixlKVReceiver,
    TransferInfo,
    host_kv_geometry,
    host_receive_supported,
)
from sglang.srt.disaggregation.nixl.transport import (
    NixlHandle,
    NixlTransport,
    StridedRun,
)
from sglang.srt.disaggregation.transport.base import Result, Status
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.nixl_utils import attach_nixl_transport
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
                mgr._prepared_state_plans = {}
                mgr._state_layout_rejections = {}
                mgr.kv_args = SimpleNamespace(
                    state_types=[StateType.MAMBA],
                    state_data_ptrs=[[0x10000, 0x11000]],
                    state_data_lens=[[16 * 16, src_stride * 16]],
                    state_item_lens=[[16, src_stride]],
                    state_layer_ids=[[0, 0]],
                    mla_compression_ratios=None,
                )
                peer = SimpleNamespace(
                    agent_name="decode",
                    decode_tp_size=1,
                    dst_dcp_size=1,
                    requires_dcp_relayout=False,
                    dst_state_data_ptrs=[[0x20000, 0x21000]],
                    dst_state_data_lens=[[16 * 16, dst_stride * 16]],
                    dst_state_item_lens=[[16, dst_stride]],
                    dst_state_layer_ids=[[0, 0]],
                )

                # Registration records the rejection; each transfer to the peer fails.
                mgr._prepare_state_xfer(peer)

                self.assertIn("stride mismatch", mgr._state_layout_rejections["decode"])
                self.assertEqual(mgr._prepared_state_plans, {})
                agent.prep_xfer_dlist.assert_not_called()
                with self.assertRaisesRegex(RuntimeError, "stride mismatch"):
                    list(
                        mgr.maybe_send_extra(
                            "decode",
                            [[1]],
                            peer.dst_state_data_ptrs,
                            [[2]],
                            1,
                        )
                    )
                agent.transfer.assert_not_called()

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
                peer_name="decode",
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
        mgr.prep_handles = {}
        mgr._prepared_state_plans = {}
        mgr._state_layout_rejections = {}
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
        return list(
            mgr.maybe_send_extra(
                peer_name="decode",
                prefill_state_indices=[src_rows, [1]],
                dst_state_data_ptrs=[[0x40000, 0x50000], [0x60000]],
                dst_state_indices=[dst_rows, [2]],
                decode_tp_size=decode_tp_size,
                dst_state_item_lens=dst_lens or [[16, 16], [4]],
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
                with self.assertRaisesRegex(RuntimeError, message):
                    self._send(mgr, **send_args)
                self.assertEqual(mgr.agent.get_xfer_descs_calls, [])


class TestNixlTransferWorker(CustomTestCase):
    def _make_manager(self, room):
        mgr = object.__new__(NixlKVManager)
        mgr.customized_info_enabled = False
        mgr.exchange_aux_item_lens = False
        mgr.request_status = {room: KVPoll.WaitingForInput}
        mgr.transfer_infos = {
            room: {
                "agent": TransferInfo(
                    room=room,
                    endpoint="127.0.0.1",
                    dst_port=5555,
                    agent_name="agent",
                    dst_kv_indices=np.array([2], dtype=np.int32),
                    dst_aux_index=0,
                    required_dst_info_num=1,
                    dst_state_indices=[],
                )
            }
        }
        mgr.decode_kv_args_table = {
            "agent": SimpleNamespace(
                unified_layout_error=None,
                decode_tp_size=1,
                decode_tp_rank=0,
                dst_kv_ptrs=[0],
                dst_aux_ptrs=[0],
                dst_aux_item_lens=None,
                gpu_id=0,
                staging_base_ptr=0,
                staging_total_size=0,
                kv_xfer_segments=None,
                dst_homogeneous_mem_kind="VRAM",
                # Non-DCP peer. Without this the worker raises AttributeError
                # and lands in the same Failed status the assertions expect,
                # so the transfer path would go unexercised.
                requires_dcp_relayout=False,
                dcp_dst_region_indices=None,
                dcp_token_item_lens=None,
            )
        }
        mgr.req_to_decode_prefix_len = {room: 4}
        mgr._peers = {}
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

    def test_cached_layout_rejection_blocks_aux_only_transfer(self):
        mgr = self._make_manager(34)
        mgr.decode_kv_args_table["agent"].unified_layout_error = "layout mismatch"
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
        healthy = self._make_manager(22)
        mgr.kv_args.aux_data_ptrs = [0] * 8
        mgr.kv_args.aux_item_lens = [64] * 6 + [4096, 64]
        for manager, capacity in ((mgr, 2048), (healthy, 4096)):
            peer = manager.decode_kv_args_table["agent"]
            peer.dst_aux_ptrs = [0] * 8
            peer.dst_aux_item_lens = [64] * 6 + [capacity, 64]
        healthy_req = healthy.transfer_infos[22]["agent"]
        healthy_req.agent_name = "healthy"
        mgr.transfer_infos[22] = {"healthy": healthy_req}
        mgr.request_status[22] = KVPoll.WaitingForInput
        mgr.decode_kv_args_table["healthy"] = healthy.decode_kv_args_table["agent"]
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
        self.assertEqual(mgr.send_kvcache.call_args.args[0], "healthy")
        mgr.send_aux.assert_called_once()
        self.assertEqual(mgr.send_aux.call_args.args[0], "healthy")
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

    @staticmethod
    def _make_cp_tp_prefill(mgr, room, *, peer_only, n=4):
        """Prefill TP rank 1 under CP-TP group sharing: attention TP 1, and
        the CP, KV-shard and GDN widths all ``n``."""
        mgr.kv_shard_state_peer_only = peer_only
        mgr.attn_tp_size = 1
        mgr.attn_cp_size = mgr.kv_shard_size = mgr.state_tp_size = n
        mgr.kv_args.engine_rank = 1
        # register_to_bootstrap advertises CP rank 1 as TP rank 1 of n.
        mgr.aux_writer_tp = (n, 1)
        mgr.transfer_infos[room]["agent"].required_dst_info_num = n
        mgr.decode_kv_args_table["agent"].decode_tp_size = n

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
                self._make_cp_tp_prefill(mgr, room, peer_only=peer_only)
                mgr.transfer_infos[room]["agent"].dst_state_indices = [[2]]
                dst_info = mgr.decode_kv_args_table["agent"]
                dst_info.decode_tp_rank = decode_tp_rank
                dst_info.dst_state_data_ptrs = [[0]]
                dst_info.dst_state_item_lens = [[4]]
                dst_info.dst_state_dim_per_tensor = [[1]]
                dst_info.dst_state_layer_ids = [0]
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
                self._make_cp_tp_prefill(mgr, room, peer_only=True)
                info = mgr.transfer_infos[room]["agent"]
                info.required_dst_info_num = required_dst_info_num
                dst_info = mgr.decode_kv_args_table["agent"]
                dst_info.decode_tp_size = decode_tp_size
                dst_info.decode_tp_rank = 0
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
        mgr.transfer_infos[room] = {
            agent: TransferInfo(
                room=room,
                endpoint="127.0.0.1",
                dst_port=5555 + i,
                agent_name=agent,
                dst_kv_indices=np.array([2 + i], dtype=np.int32),
                dst_aux_index=0,
                required_dst_info_num=len(agents),
                dst_state_indices=[],
            )
            for i, agent in enumerate(agents)
        }
        mgr.decode_kv_args_table = {
            agent: SimpleNamespace(
                unified_layout_error=None,
                decode_tp_size=len(agents),
                dst_kv_ptrs=[0x3000 + i * 0x100],
                dst_aux_ptrs=[0],
                dst_aux_item_lens=None,
                gpu_id=0,
                staging_base_ptr=0,
                staging_total_size=0,
                kv_xfer_segments=None,
                dst_homogeneous_mem_kind="VRAM",
                requires_dcp_relayout=True,
                dst_dcp_size=2,
                dst_dcp_rank=dcp_rank,
                dcp_dst_region_indices=[0],
                dcp_token_item_lens=[4],
                dst_draft_rows_dcp_collapsed=False,
            )
            for i, (agent, dcp_rank) in enumerate(zip(agents, dcp_ranks))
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
        dcp_pack_module = types.ModuleType("sglang.srt.disaggregation.common.dcp_pack")
        dcp_pack_module.try_pack_dcp_src = try_pack
        submitted = []

        def send_kvcache_dcp(*args, **kwargs):
            submitted.append((args[0], args[-1]))
            # One handle per transfer part; the worker extends its handle list.
            return [f"handle-{args[0]}"]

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
            {"sglang.srt.disaggregation.common.dcp_pack": dcp_pack_module},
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
        peer = mgr.decode_kv_args_table["agent"]
        peer.dst_state_data_ptrs = [[0]]
        peer.decode_tp_rank = 0
        peer.dst_state_item_lens = [[4]]
        peer.dst_state_dim_per_tensor = [[1]]
        peer.dst_state_layer_ids = [[0]]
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
        mgr.decode_kv_args_table["agent"].decode_tp_size = 2
        mgr.enable_kv_packing = True
        mgr._kv_packers = ["packer0", "packer1"]
        mgr._cp_slice_pack_buffers = [SimpleNamespace(), SimpleNamespace()]
        mgr.state_tp_size = 2
        events = []

        def send_packed(*, packer, peer_name, src_pages, dst_pages, handles):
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
                mgr.decode_kv_args_table["agent"].decode_tp_size = 2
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
        req = TransferInfo(**vars(mgr.transfer_infos[room]["agent"]))
        req.dst_kv_indices = np.array([100, 101], dtype=np.int32)
        mgr.transfer_infos[room] = {"agent": req}
        peer = SimpleNamespace(**vars(mgr.decode_kv_args_table["agent"]))
        peer.decode_tp_size = 2
        peer.staging_base_ptr = 0x8000
        mgr.decode_kv_args_table = {"agent": peer}
        mgr.enable_staging = True
        mgr._staging_ctx = PrefillStagingContext()
        mgr._try_create_staging_strategy = MagicMock(return_value=object())
        mgr.transport.status = MagicMock(return_value=DONE)
        mgr.send_aux = MagicMock(side_effect=lambda peer, *args: [f"aux-{peer}"])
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

    def test_a_host_request_is_refused_on_every_path_without_a_host_dlist(self):
        """Only the prepared equal-TP dlist has a host twin. A HOST request that
        reached any other send path would write the decode's device pool, which
        holds live KV, so each path must fail the room instead of sending."""
        room = 31
        senders = (
            "send_kvcache",
            "send_kvcache_mixed",
            "send_kvcache_slice",
            "send_kvcache_dcp",
            "_send_packed_kvcache",
        )
        paths = (
            ("dcp_relayout", {"requires_dcp_relayout": True}, False),
            ("mixed_memory_kinds", {"kv_xfer_segments": [object()]}, False),
            ("kv_packing", {"decode_tp_size": 2}, True),
            ("tp_slice", {"decode_tp_size": 2}, False),
        )
        for name, peer_attrs, packing in paths:
            with self.subTest(path=name):
                mgr = self._make_manager(room)
                mgr.transfer_infos[room][
                    "agent"
                ].destination = KVTransferDestination.HOST
                vars(mgr.decode_kv_args_table["agent"]).update(peer_attrs)
                mgr.enable_kv_packing = packing
                mgr._kv_packers = [MagicMock()] if packing else []
                mgr._reload_invalidated_peers = MagicMock()
                for sender in senders:
                    setattr(mgr, sender, MagicMock())

                self._run_worker_once(
                    mgr, self._make_chunk(room, [1], is_last_chunk=False)
                )

                self.assertEqual(mgr.request_status[room], KVPoll.Failed)
                self.assertIn("host KV destinations", mgr.failure_records[room])
                for sender in senders:
                    getattr(mgr, sender).assert_not_called()

    def test_a_host_request_is_sent_through_the_host_dlist(self):
        """The worker must hand the request's own destination to the sender. A
        call site that fell back to the device pool would write rows the decode
        never reserved under host receive, corrupting another request's KV."""
        room = 32
        mgr = self._make_manager(room)
        mgr.transfer_infos[room]["agent"].destination = KVTransferDestination.HOST
        vars(mgr.decode_kv_args_table["agent"]).update(
            dst_host_kv_ptrs=[0x9000], dst_host_num_slots=8
        )
        mgr.send_kvcache = MagicMock(return_value=[MagicMock()])

        self._run_worker_once(mgr, self._make_chunk(room, [1], is_last_chunk=False))

        mgr.send_kvcache.assert_called_once()
        call = mgr.send_kvcache.call_args
        self.assertEqual(call.args[0], "agent")
        self.assertEqual(call.kwargs["destination"], KVTransferDestination.HOST)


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
        ok = SimpleNamespace(status_code=200)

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
                attach_nixl_transport(
                    mgr, agent, aux=src_ptrs, peers=("peer",), peer_aux=dst_ptrs
                )
                mgr.kv_args.aux_data_ptrs = src_ptrs
                mgr.kv_args.aux_item_lens = [64] * 12
                # Only the hidden-states row may be longer on the decode.
                dst_lens = [64] * 10 + [128, 64] if enabled else None

                mgr.send_aux("peer", 2, dst_ptrs, dst_lens, 1)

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
            mgr, agent, aux=[0x1000] * 8, peers=("peer",), peer_aux=[0x2000] * 9
        )
        mgr.customized_info_enabled = True
        mgr.exchange_aux_item_lens = True
        mgr.kv_args.aux_data_ptrs = [0x1000] * 8
        mgr.kv_args.aux_item_lens = [64] * 8

        with self.assertRaisesRegex(ValueError, "metadata buffer layout mismatch"):
            mgr.send_aux("peer", 0, [0x2000] * 9, [64] * 8, 0)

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


class DlistCaptureAgent:
    """Records prep_xfer_dlist descriptor arrays so tests can inspect them."""

    def __init__(self):
        self.calls = []  # (peer_name, np.ndarray, mem_kind)

    def register_memory(self, addrs, mem_type):
        return addrs

    def add_remote_agent(self, metadata):
        return metadata.decode("ascii")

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

    def _make_manager(self, peer):
        mgr = object.__new__(NixlKVManager)
        self.agent = DlistCaptureAgent()
        attach_nixl_transport(
            mgr, self.agent, kv=self.SRC_PTRS, peers=(peer,), peer_kv=self.DST_PTRS
        )
        mgr.attn_tp_size = 1  # prefill attention TP = 1 (DP attention)
        mgr._slice_src = None
        mgr._slice_dst = {}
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

    def _decode_args(self, decode_tp_rank):
        return SimpleNamespace(
            agent_name=f"decode_{decode_tp_rank}",
            decode_tp_size=self.DECODE_TP,
            decode_tp_rank=decode_tp_rank,
            dst_kv_item_len=self.DST_KV_ITEM_LEN,
            dst_kv_ptrs=self.DST_PTRS,
            dst_num_slots=self.NUM_SLOTS,
            gpu_id=0,
        )

    def test_src_dlist_stays_within_registered_region_and_num_groups(self):
        # Src dlist is built once (shared across peers) on the first call.
        mgr = self._make_manager("decode_0")
        mgr._init_hetero_tp_prep_handle(
            peer_name="decode_0", decode_kv_args=self._decode_args(0)
        )

        # num_groups must be 2 (one per unique KV head), not decode_tp//prefill_tp=4.
        self.assertEqual(mgr._slice_src.num_groups, 2)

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
        mgr.src_mem_kind = "VRAM"
        mgr._num_slots_src = 4
        mgr._prepared_state_plans = {}
        mgr._prepared_state_components = frozenset()
        mgr._state_layout_rejections = {}
        mgr._peer_reload_lock = threading.Lock()
        mgr._peer_reload_times = {}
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
        mgr.decode_kv_args_table = {}
        for name in peers:
            info = KVArgsRegisterInfo(
                room="None",
                endpoint="127.0.0.1",
                dst_port=5555,
                agent_name=name,
                agent_metadata=name.encode("ascii"),
                dst_kv_ptrs=[0x3000, 0x4000],
                dst_kv_mem_kinds=["VRAM", "VRAM"],
                dst_aux_ptrs=[0],
                dst_aux_item_lens=None,
                dst_state_data_ptrs=[],
                gpu_id=0,
                decode_tp_size=1,
                decode_tp_rank=0,
                dst_kv_item_len=16,
                dst_kv_item_lens=[16, 16],
                dst_num_slots=4,
            )
            mgr.decode_kv_args_table[name] = info
            mgr._peers[name] = mgr._import_peer(info)
            mgr._prepare_payload_xfer(info)
        return mgr

    def test_failed_room_reloads_the_invalidated_peer_for_later_rooms(self):
        """A peer invalidated mid-room must serve later rooms again, even after
        the failed room's posted handles fail and the room is cleared."""
        peers = ["healthy", "dropped"]
        mgr = self._make_manager(peers)
        healthy_layouts = dict(mgr.transport._layouts["healthy"])
        mgr.request_status = {}
        mgr.transfer_infos = {}
        mgr.req_to_decode_prefix_len = {}
        for room in (31, 32):
            mgr.request_status[room] = KVPoll.WaitingForInput
            mgr.req_to_decode_prefix_len[room] = 0
            mgr.transfer_infos[room] = {
                name: TransferInfo(
                    room=room,
                    endpoint="127.0.0.1",
                    dst_port=5555 + i,
                    agent_name=name,
                    dst_kv_indices=np.array([2], dtype=np.int32),
                    dst_aux_index=0,
                    required_dst_info_num=len(peers),
                    dst_state_indices=[],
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
            if peer in disconnect:
                disconnect.discard(peer)
                self.agent.remove_remote_agent(peer)
                raise RuntimeError("NIXL_ERR_REMOTE_DISCONNECT")
            return [NixlHandle(xfer=(peer, self.agent.sections[peer]))]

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
            self.assertIs(mgr.transport._layouts["healthy"][name], layout)

    def test_failed_rebuild_leaves_the_peer_to_a_later_reload(self):
        """A reload whose dlists cannot be rebuilt must leave the peer invalid,
        so a later failure past the interval reloads it."""
        mgr = self._make_manager(["dropped"])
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
                mgr._reload_invalidated_peers(dict.fromkeys(["dropped"]))
            self.assertEqual(self.agent.check_remote_metadata("dropped"), reloaded, now)

        (handle,) = mgr.send_kvcache(
            "dropped",
            np.array([1], dtype=np.int32),
            np.array([2], dtype=np.int32),
        )
        self.assertEqual(handle.xfer, ("dropped", self.agent.sections["dropped"]))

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

        (handle,) = mgr.send_kvcache(
            "dropped",
            np.array([1], dtype=np.int32),
            np.array([2], dtype=np.int32),
        )
        self.assertEqual(handle.xfer, ("dropped", self.agent.sections["dropped"]))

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
        )
        mgr._prepared_state_plans["dropped"] = object()
        self.agent.remove_remote_agent("dropped")
        prep = self.agent.prep_xfer_dlist

        def prep_failing_state(name, descs, mem_kind):
            if 0x3100 in np.asarray(descs)[:, 0]:
                raise RuntimeError("NIXL_ERR_NOT_FOUND")
            return prep(name, descs, mem_kind)

        with patch.object(self.agent, "prep_xfer_dlist", prep_failing_state):
            mgr._reload_invalidated_peers(dict.fromkeys(["dropped"]))

        self.assertTrue(self.agent.check_remote_metadata("dropped"))
        self.assertNotIn("dropped", mgr._prepared_state_plans)
        (handle,) = mgr.send_kvcache(
            "dropped",
            np.array([1], dtype=np.int32),
            np.array([2], dtype=np.int32),
        )
        self.assertEqual(handle.xfer, ("dropped", self.agent.sections["dropped"]))


class TestNixlUnifiedMemory(CustomTestCase):
    def _manager(self):
        mgr = object.__new__(NixlKVManager)
        mgr.enable_unified_memory = True
        self.agent = StagingFakeAgent()
        mgr.attn_tp_size = mgr.state_tp_size = mgr.pp_size = 1
        mgr.is_mla_backend = False
        mgr.kv_args = SimpleNamespace(
            gpu_id=0,
            page_size=16,
            prefill_start_layer=0,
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
        return mgr

    def _peer(self, mgr):
        return SimpleNamespace(
            agent_name="peer",
            dst_dcp_size=1,
            dst_dcp_rank=0,
            unified_layout_error=None,
            dst_unified_layout=mgr._unified_wire_layout(),
            decode_tp_size=1,
            gpu_id=0,
            staging_base_ptr=0,
            dst_kv_ptrs=[0x40000],
            dst_kv_item_lens=[256],
            dst_kv_mem_kinds=["VRAM"],
            dst_state_item_lens=[[128], [512]],
            dst_state_data_ptrs=[[0x40000], [0x40000]],
            dst_host_kv_ptrs=None,
        )

    def test_registration_roundtrip_and_legacy_marker(self):
        mgr = self._manager()
        mgr.enable_staging = mgr.exchange_aux_item_lens = False
        mgr.local_ip, mgr.rank_port = "127.0.0.1", 5555
        mgr.dcp_size, mgr.dcp_rank = 1, 0
        mgr.kv_args.engine_rank = 0
        mgr.kv_args.state_layer_ids = [[], []]
        mgr.kv_args.draft_rows_dcp_collapsed = False
        self.agent.name = "decode"
        self.agent.get_agent_metadata = lambda: b"metadata"
        message = mgr.build_receiver_registration_message()[1:]
        peer = KVArgsRegisterInfo.from_zmq(message)
        self.assertEqual(peer.dst_unified_layout, mgr._unified_wire_layout())
        mgr._validate_unified_peer(peer)
        legacy = KVArgsRegisterInfo.from_zmq(message[:-1])
        self.assertIsNone(legacy.dst_unified_layout)
        with self.assertRaisesRegex(ValueError, "layout mismatch"):
            mgr._validate_unified_peer(legacy)
        mgr.enable_unified_memory = False
        self.assertEqual(mgr.build_receiver_registration_message()[1:], message[:-1])
        mgr._validate_unified_peer(legacy)
        with self.assertRaisesRegex(ValueError, "layout mismatch"):
            mgr._validate_unified_peer(peer)

    def test_peer_checks_all_entry_geometry_before_preparing(self):
        mgr = self._manager()
        mgr.requires_dcp_relayout = MagicMock(return_value=False)
        self.agent.add_remote_agent = MagicMock()
        mgr.disaggregation_mode = DisaggregationMode.PREFILL
        mgr.check_peer_aux_buffer_count = MagicMock()
        mgr._prepare_payload_xfer = MagicMock()
        mgr._prepare_state_xfer = MagicMock()
        for field, value in (
            (None, None),
            ("dst_unified_layout", None),
            ("dst_unified_layout", {**mgr._unified_wire_layout(), "page_size": 32}),
            (
                "dst_unified_layout",
                {**mgr._unified_wire_layout(), "state_wire_keys": ["other", "state"]},
            ),
            ("decode_tp_size", 2),
            ("dst_kv_item_lens", [512]),
            ("dst_kv_ptrs", [0x40000, 0x50000]),
            ("dst_state_item_lens", [[128], [1024]]),
            ("dst_state_data_ptrs", [[0x40000]]),
        ):
            with self.subTest(field=field, value=value):
                peer = self._peer(mgr)
                peer.agent_metadata, peer.dst_aux_ptrs = b"metadata", [0x30000]
                if field is not None:
                    setattr(peer, field, value)
                mgr.decode_kv_args_table = {}
                self.agent.add_remote_agent.reset_mock()
                mgr._prepare_payload_xfer.reset_mock()
                mgr._prepare_state_xfer.reset_mock()
                mgr._add_remote_peer(peer)
                self.assertIs(mgr.decode_kv_args_table["peer"], peer)
                if field is None:
                    self.assertIsNone(peer.unified_layout_error)
                    self.agent.add_remote_agent.assert_called_once_with(b"metadata")
                    mgr._prepare_payload_xfer.assert_called_once_with(peer)
                    mgr._prepare_state_xfer.assert_called_once_with(peer)
                else:
                    self.assertIn("NIXL unified-memory PD", peer.unified_layout_error)
                    self.agent.add_remote_agent.assert_not_called()
                    mgr._prepare_payload_xfer.assert_not_called()
                    mgr._prepare_state_xfer.assert_not_called()


class TestNixlPrefillComplete(CustomTestCase):
    def test_send_while_bootstrapping_is_queued_on_the_bootstrap_thread(self):
        mgr = object.__new__(NixlKVManager)
        mgr.disaggregation_mode = DisaggregationMode.PREFILL
        mgr.request_status = {1: KVPoll.Bootstrapping, 2: KVPoll.WaitingForInput}
        mgr.transfer_infos = {2: {"agent": SimpleNamespace(dst_port=7)}}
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


class HostDestinationFakeAgent:
    """Records registered memory and prepared dlists, so a test can check the
    geometry the host twin is built with and the rows it writes."""

    def __init__(self, name="decode-agent"):
        self.name = name
        self.registered = []
        # (peer_name, np.ndarray, mem_kind) per prepared dlist.
        self.calls = []
        self.prepared = {}
        self.xfers = []
        self._next = 0

    def get_agent_metadata(self):
        return b"decode-meta"

    def register_memory(self, addrs, mem_type):
        self.registered.append((mem_type, list(addrs)))
        return [f"desc-{mem_type}"]

    def add_remote_agent(self, metadata):
        return metadata.decode("ascii")

    def check_remote_metadata(self, name):
        return True

    def prep_xfer_dlist(self, name, descs, mem_kind):
        self._next += 1
        handle = f"dlist-{self._next}"
        descs = np.asarray(descs)
        self.calls.append((name, descs, mem_kind))
        self.prepared[handle] = (name, descs.tolist(), mem_kind)
        return handle

    def make_prepped_xfer(self, op, src, src_indices, dst, dst_indices, notif=b""):
        self.xfers.append((src, dst, list(src_indices), list(dst_indices)))
        return ("xfer", src, dst)

    def transfer(self, handle):
        return "PROC"


# The prefill writes 16 bytes per slot; the decode's host pool strides 32 and
# holds 8 slots, so a dlist built from device geometry is visibly wrong.
_SRC_PTRS = [0x1000, 0x2000]
_DST_PTRS = [0x3000, 0x4000]
_HOST_PTRS = [0x9000, 0xA000]
_HOST_ITEM_LENS = [32, 32]
_HOST_NUM_SLOTS = 8


class TestNixlHostDestination(CustomTestCase):
    """Host KV destinations: the decode advertises a second, host-resident
    destination pool and binds a request to it per transfer."""

    def _make_prefill_manager(self, host_peer=True, decode_only_spec_dec=False):
        mgr = object.__new__(NixlKVManager)
        self.agent = HostDestinationFakeAgent()
        dst_kv_ptrs = list(_DST_PTRS)
        dst_kv_item_lens = [16, 16]
        host_ptrs, host_item_lens = list(_HOST_PTRS), list(_HOST_ITEM_LENS)
        if decode_only_spec_dec:
            # A decode that also runs speculative decoding registers more KV
            # regions than the prefill writes.
            dst_kv_ptrs = dst_kv_ptrs + [0x5000]
            dst_kv_item_lens = dst_kv_item_lens + [16]
            host_ptrs = host_ptrs + [0xB000]
            host_item_lens = host_item_lens + [32]
        attach_nixl_transport(
            mgr,
            self.agent,
            kv=list(_SRC_PTRS),
            peers=("agent",),
            peer_kv=dst_kv_ptrs,
            peer_host_kv=host_ptrs if host_peer else (),
        )
        mgr.customized_info_enabled = False
        mgr.exchange_aux_item_lens = False
        mgr.disaggregation_mode = DisaggregationMode.PREFILL
        mgr.is_mla_backend = False
        mgr.is_hybrid_mla_backend = False
        mgr.attn_tp_size = 1
        mgr.pp_size = 1
        mgr.src_mem_kind = "VRAM"
        mgr._num_slots_src = 4
        mgr._prepared_state_plans = {}
        mgr._prepared_state_components = frozenset()
        mgr._state_layout_rejections = {}
        mgr._host_layout_rejections = {}
        mgr.kv_args = SimpleNamespace(
            gpu_id=0,
            engine_rank=0,
            num_draft_entries=0,
            kv_layer_ids=[],
            kv_data_ptrs=list(_SRC_PTRS),
            kv_data_lens=[64, 64],
            kv_item_lens=[16, 16],
            kv_data_mem_kinds=["VRAM", "VRAM"],
            aux_data_ptrs=[],
            aux_item_lens=[],
            mla_compression_ratios=None,
        )
        info = KVArgsRegisterInfo(
            room="None",
            endpoint="127.0.0.1",
            dst_port=5555,
            agent_name="agent",
            agent_metadata=b"agent",
            dst_kv_ptrs=dst_kv_ptrs,
            dst_kv_mem_kinds=["VRAM"] * len(dst_kv_ptrs),
            dst_aux_ptrs=[0],
            dst_aux_item_lens=None,
            dst_state_data_ptrs=[],
            gpu_id=0,
            decode_tp_size=1,
            decode_tp_rank=0,
            dst_kv_item_len=16,
            dst_kv_item_lens=dst_kv_item_lens,
            dst_num_slots=4,
            dst_host_kv_ptrs=host_ptrs if host_peer else None,
            dst_host_kv_item_lens=host_item_lens if host_peer else None,
            dst_host_num_slots=_HOST_NUM_SLOTS if host_peer else 0,
            dst_num_draft_entries=1 if decode_only_spec_dec else 0,
        )
        mgr.decode_kv_args_table = {"agent": info}
        return mgr, info

    def _make_decode_manager(self, state_ptrs=(), host_state=None):
        mgr = object.__new__(NixlKVManager)
        agent = HostDestinationFakeAgent()
        mgr.transport = NixlTransport(agent=agent)
        mgr.customized_info_enabled = False
        mgr.exchange_aux_item_lens = False
        mgr.disaggregation_mode = DisaggregationMode.DECODE
        mgr.local_ip = "127.0.0.1"
        mgr.rank_port = 6000
        mgr.attn_tp_size = 1
        mgr.dcp_size = 1
        mgr.dcp_rank = 0
        mgr.enable_staging = False
        mgr.enable_deferred_decode_kv_release = True
        mgr.is_mla_backend = False
        mgr.is_hybrid_mla_backend = False
        mgr.kv_args = SimpleNamespace(
            # Non-zero so a host region registered under the GPU id, instead of
            # NIXL's device 0 for host memory, is distinguishable.
            gpu_id=3,
            engine_rank=0,
            page_size=1,
            draft_rows_dcp_collapsed=False,
            num_draft_entries=0,
            kv_layer_ids=[0, 1],
            kv_data_ptrs=list(_DST_PTRS),
            kv_data_lens=[64, 64],
            kv_item_lens=[16, 16],
            kv_data_mem_kinds=["VRAM", "VRAM"],
            host_kv_data_ptrs=list(_HOST_PTRS),
            host_kv_data_lens=[
                item_len * _HOST_NUM_SLOTS for item_len in _HOST_ITEM_LENS
            ],
            host_kv_item_lens=list(_HOST_ITEM_LENS),
            host_state_data_ptrs=host_state,
            aux_data_ptrs=[0x7000],
            aux_data_lens=[64],
            aux_item_lens=[16],
            state_types=[],
            state_wire_keys=[],
            state_data_ptrs=list(state_ptrs),
            state_data_lens=[[64]] * len(state_ptrs),
            state_item_lens=[[16]] * len(state_ptrs),
            state_layer_ids=[[0]] * len(state_ptrs),
            state_dim_per_tensor=[[0]] * len(state_ptrs),
        )
        mgr.host_kv_geometry = host_kv_geometry(mgr.kv_args)
        mgr.supports_host_destination = host_receive_supported(mgr.kv_args)
        mgr._local_keys = BufferKeys.for_buffers(
            mgr.kv_args.kv_data_ptrs,
            mgr.kv_args.aux_data_ptrs,
            mgr.kv_args.state_data_ptrs,
            mgr.kv_args.host_kv_data_ptrs,
        )
        return mgr, agent

    def test_target_only_host_pool_with_draft_entries_uses_device(self):
        from sglang.srt.disaggregation.decode import _host_pool_covers_transfer
        from sglang.srt.disaggregation.utils import TransferBackend

        args = SimpleNamespace(
            kv_data_ptrs=[1, 2, 3, 4],
            kv_data_lens=[128] * 4,
            kv_item_lens=[8] * 4,
            num_draft_entries=2,
            state_types=[],
        )
        target = ([1, 2], [128, 128], [8, 8])
        self.assertFalse(_host_pool_covers_transfer(args, target, TransferBackend.NIXL))
        with self.assertRaisesRegex(ValueError, "must match"):
            _host_pool_covers_transfer(
                args, ([3, 4], *target[1:]), TransferBackend.NIXL
            )

    def test_dense_mha_pp_maps_both_k_and_v_without_layer_ids(self):
        mgr, info = self._make_prefill_manager()
        mgr.pp_size = 2
        mgr.kv_args.kv_item_lens = [16] * 36
        mgr.kv_args.state_data_ptrs = []
        info.dst_kv_item_lens = [16] * 72
        info.dst_num_draft_entries = 0

        for start in (0, 18):
            with self.subTest(start=start):
                mgr.kv_args.prefill_start_layer = start
                mgr.kv_args.prefill_end_layer = start + 18
                actual = mgr._build_transfer_dst_indices(
                    peer_info=info, n_src=36, n_dst=72
                )
                self.assertEqual(
                    actual,
                    list(range(start, start + 18))
                    + list(range(36 + start, 54 + start)),
                )

        # An extra or unknown draft tail makes splitting the decode list in
        # half ambiguous. Keep the ordinary layer-metadata check in that case.
        for draft_entries in (None, 2):
            with self.subTest(draft_entries=draft_entries):
                info.dst_num_draft_entries = draft_entries
                with self.assertRaisesRegex(RuntimeError, "requires layer ids"):
                    mgr._build_transfer_dst_indices(peer_info=info, n_src=36, n_dst=72)

    def test_host_dlist_uses_the_peer_host_stride_and_slot_count(self):
        """The host twin must be prepared from the host pool's own stride and
        slot count, with the prefill's per-slot transfer length. Reusing the
        device geometry would write at the wrong offsets inside the host pool."""
        mgr, info = self._make_prefill_manager()
        mgr._prepare_payload_xfer(info)

        host_calls = [call for call in self.agent.calls if call[2] == "DRAM"]
        self.assertEqual(len(host_calls), 1)
        name, descs, mem_kind = host_calls[0]
        self.assertEqual(name, "agent")
        self.assertEqual(mem_kind, "DRAM")
        # (addr, transfer len, device id, stride, slot count) per KV region.
        self.assertEqual(
            descs.tolist(),
            [
                [_HOST_PTRS[0], 16, 0, _HOST_ITEM_LENS[0], _HOST_NUM_SLOTS],
                [_HOST_PTRS[1], 16, 0, _HOST_ITEM_LENS[1], _HOST_NUM_SLOTS],
            ],
        )
        # The device twin stays addressable as the peer's plain KV dlist.
        device_calls = [
            call
            for call in self.agent.calls
            if call[0] == "agent" and call[2] == "VRAM"
        ]
        self.assertEqual(len(device_calls), 1)
        self.assertEqual(device_calls[0][1].tolist()[0], [_DST_PTRS[0], 16, 0, 16, 4])

    def test_no_host_dlist_without_a_host_peer(self):
        """A decode that never advertised a host pool must not get a host twin,
        so the gate cannot degrade into always preparing one."""
        mgr, info = self._make_prefill_manager(host_peer=False)
        mgr._prepare_payload_xfer(info)
        remote = mgr._peers["agent"].remote
        self.assertFalse(
            mgr.transport.is_prepared(remote=remote, layout=_KV_HOST_LAYOUT)
        )
        self.assertTrue(mgr.transport.is_prepared(remote=remote, layout=_KV_LAYOUT))

    def test_host_peer_with_decode_only_spec_dec_is_rejected_without_failing_prefill(
        self,
    ):
        """A decode-only speculative-decoding peer has draft regions this rank
        does not write. Refuse its host twin, but keep the peer's device
        destination working: raising out of registration would kill the
        bootstrap thread for every request to this rank."""
        mgr, info = self._make_prefill_manager(decode_only_spec_dec=True)
        mgr._prepare_payload_xfer(info)

        remote = mgr._peers["agent"].remote
        self.assertFalse(
            mgr.transport.is_prepared(remote=remote, layout=_KV_HOST_LAYOUT)
        )
        self.assertTrue(mgr.transport.is_prepared(remote=remote, layout=_KV_LAYOUT))
        with self.assertRaisesRegex(RuntimeError, "decode-only speculative"):
            mgr._resolve_kv_destination(
                peer_name="agent", destination=KVTransferDestination.HOST
            )
        # The device destination this peer needs is still addressable.
        device = mgr._resolve_kv_destination(
            peer_name="agent", destination=KVTransferDestination.DEVICE
        )
        self.assertEqual(device.layout, _KV_LAYOUT)

    def _pp_prefill_manager(self, *, is_mla):
        """A prefill stage that owns model layer 1 only, peered with a pp=1
        decode that owns layers 0 and 1."""
        mgr = object.__new__(NixlKVManager)
        self.agent = HostDestinationFakeAgent()
        attach_nixl_transport(
            mgr,
            self.agent,
            kv=[_SRC_PTRS[1]],
            peers=("agent",),
            peer_kv=list(_DST_PTRS),
            peer_host_kv=list(_HOST_PTRS),
        )
        mgr._host_layout_rejections = {}
        mgr.customized_info_enabled = False
        mgr.exchange_aux_item_lens = False
        mgr.disaggregation_mode = DisaggregationMode.PREFILL
        mgr.is_mla_backend = is_mla
        mgr.is_hybrid_mla_backend = False
        mgr.attn_tp_size = 1
        mgr.pp_size = 2
        mgr.src_mem_kind = "VRAM"
        mgr._num_slots_src = 4
        mgr._prepared_state_plans = {}
        mgr._prepared_state_components = frozenset()
        mgr._state_layout_rejections = {}
        mgr.kv_args = SimpleNamespace(
            gpu_id=0,
            engine_rank=0,
            num_draft_entries=0,
            # MLA maps by PP layer span; MHA maps by layer ids.
            kv_layer_ids=[] if is_mla else [1],
            prefill_start_layer=1,
            kv_data_ptrs=[_SRC_PTRS[1]],
            kv_data_lens=[64],
            kv_item_lens=[16],
            kv_data_mem_kinds=["VRAM"],
            aux_data_ptrs=[],
            aux_item_lens=[],
            mla_compression_ratios=None,
        )
        info = KVArgsRegisterInfo(
            room="None",
            endpoint="127.0.0.1",
            dst_port=5555,
            agent_name="agent",
            agent_metadata=b"agent",
            dst_kv_ptrs=list(_DST_PTRS),
            dst_kv_mem_kinds=["VRAM", "VRAM"],
            dst_aux_ptrs=[0],
            dst_aux_item_lens=None,
            dst_state_data_ptrs=[],
            gpu_id=0,
            decode_tp_size=1,
            decode_tp_rank=0,
            dst_kv_item_len=16,
            dst_kv_item_lens=[16, 16],
            dst_kv_layer_ids=[] if is_mla else [0, 1],
            dst_num_slots=4,
            dst_host_kv_ptrs=list(_HOST_PTRS),
            dst_host_kv_item_lens=list(_HOST_ITEM_LENS),
            dst_host_num_slots=_HOST_NUM_SLOTS,
            # The host frames always state the draft count, so PP is not read
            # as an old message with no draft information.
            dst_num_draft_entries=0,
        )
        mgr.decode_kv_args_table = {"agent": info}
        return mgr, info

    def _assert_pp_host_twin_uses_layer_one(self, is_mla):
        mgr, info = self._pp_prefill_manager(is_mla=is_mla)
        mgr._prepare_payload_xfer(info)

        host_calls = [call for call in self.agent.calls if call[2] == "DRAM"]
        self.assertEqual(len(host_calls), 1)
        # Layer 1 maps to the decode's second region, not the first.
        self.assertEqual(
            host_calls[0][1].tolist(),
            [[_HOST_PTRS[1], 16, 0, _HOST_ITEM_LENS[1], _HOST_NUM_SLOTS]],
        )

    def test_a_pp_prefill_stage_prepares_the_host_twin_from_its_layer_mapping(self):
        """A prefill PP stage registers fewer regions than a pp=1 decode. Its
        device dlist maps its layers into the decode's pool; the host twin must
        use those same destination indices, not the first n_src host regions."""
        self._assert_pp_host_twin_uses_layer_one(is_mla=False)

    def test_a_pp_mla_prefill_stage_prepares_the_host_twin_from_its_layer_span(self):
        """MLA maps a PP stage by layer span rather than layer ids; the host
        twin must follow that span into the decode's pool."""
        self._assert_pp_host_twin_uses_layer_one(is_mla=True)

    def test_registration_message_round_trips_the_host_geometry(self):
        """The host frames ride at the end of the registration message, so a
        frame inserted mid-message would silently shift them."""
        mgr, _ = self._make_decode_manager()
        msg = mgr.build_receiver_registration_message()[1:]
        info = KVArgsRegisterInfo.from_zmq(msg)
        self.assertEqual(info.dst_host_kv_ptrs, list(_HOST_PTRS))
        self.assertEqual(info.dst_host_kv_item_lens, list(_HOST_ITEM_LENS))
        self.assertEqual(info.dst_host_num_slots, _HOST_NUM_SLOTS)
        self.assertEqual(info.dst_num_draft_entries, 0)
        # The device geometry must survive unchanged next to it.
        self.assertEqual(info.dst_kv_ptrs, list(_DST_PTRS))
        self.assertEqual(info.dst_kv_item_lens, [16, 16])

    def test_registration_message_without_host_frames_reads_as_device_only(self):
        """A peer running a build that predates host destinations sends no host
        frames; this rank must read that as 'no host pool', not as zeros."""
        mgr, _ = self._make_decode_manager()
        mgr.enable_unified_memory = True
        msg = mgr.build_receiver_registration_message()[1:]
        # Cut after the draft-rows frame and after the unified-memory frame:
        # both are messages a host-unaware peer can send.
        for cut in (26, 27):
            with self.subTest(cut=cut):
                info = KVArgsRegisterInfo.from_zmq(msg[:cut])
                self.assertIsNone(info.dst_host_kv_ptrs)
                self.assertEqual(info.dst_host_num_slots, 0)

    def test_inconsistent_host_geometry_is_rejected_on_both_sides(self):
        """A host pool that does not line up with the device regions would turn
        into RDMA writes at the wrong addresses, so the decode refuses to build
        it and the prefill refuses to read it, rather than prepare a dlist."""
        mgr, _ = self._make_decode_manager()
        msg = mgr.build_receiver_registration_message()[1:]
        with self.subTest(side="prefill reads a registration"):
            truncated = list(msg)
            truncated[27] = truncated[27][:8]
            with self.assertRaises(ValueError):
                KVArgsRegisterInfo.from_zmq(truncated)
        with self.subTest(side="decode builds its geometry"):
            for field in (
                "host_kv_data_ptrs",
                "host_kv_data_lens",
                "host_kv_item_lens",
            ):
                setattr(mgr.kv_args, field, getattr(mgr.kv_args, field)[:1])
            with self.assertRaises(ValueError):
                host_kv_geometry(mgr.kv_args)

    def test_a_state_carrying_pool_does_not_advertise_host_destinations(self):
        """A state component has no host twin yet, so a pool carrying one keeps
        device receive instead of splitting a request across two pools."""
        for kwargs in ({"state_ptrs": [[0xC000]]}, {"host_state": [[0xC000]]}):
            with self.subTest(**kwargs):
                mgr, _ = self._make_decode_manager(**kwargs)
                self.assertFalse(mgr.supports_host_destination)
                msg = mgr.build_receiver_registration_message()[1:]
                self.assertIsNone(KVArgsRegisterInfo.from_zmq(msg).dst_host_kv_ptrs)

    def test_host_buffers_are_registered_as_dram(self):
        """Both pools must reach the NIXL agent: an unregistered host pool makes
        the peer's write fail at transfer time instead of at startup."""
        mgr, agent = self._make_decode_manager()
        mgr.register_buffer_to_engine()
        # DRAM is registered twice (host KV pool, then aux); keying by kind
        # would keep only the last call.
        host_addrs = [
            (ptr, length, dev)
            for kind, addrs in agent.registered
            if kind == "DRAM"
            for ptr, length, dev, _ in addrs
            if ptr in _HOST_PTRS
        ]
        # Host memory is not device-attached; NIXL addresses it as device 0.
        self.assertEqual(
            host_addrs,
            [
                (_HOST_PTRS[0], _HOST_ITEM_LENS[0] * _HOST_NUM_SLOTS, 0),
                (_HOST_PTRS[1], _HOST_ITEM_LENS[1] * _HOST_NUM_SLOTS, 0),
            ],
        )

    def test_transfer_info_round_trips_the_destination(self):
        """The destination rides in a trailing frame; a decode that predates it
        must read as DEVICE rather than as an unset enum."""
        mgr, _ = self._make_decode_manager()
        for destination in KVTransferDestination:
            msg = mgr.build_receiver_metadata_message(
                bootstrap_room=7,
                required_dst_info_num=1,
                kv_indices=np.array([1, 2], dtype=np.int32),
                aux_index=0,
                state_indices=None,
                decode_prefix_len=None,
                is_dummy=False,
                destination=destination,
            )[1:]
            self.assertEqual(TransferInfo.from_zmq(msg).destination, destination)
            legacy = TransferInfo.from_zmq(msg[:10])
            self.assertEqual(legacy.destination, KVTransferDestination.DEVICE)

    def test_resolve_kv_destination_picks_the_requested_pool(self):
        """A HOST request must resolve to the host keys and the host dlist;
        resolving to the device pool would overwrite live decode KV."""
        mgr, info = self._make_prefill_manager()
        mgr._prepare_payload_xfer(info)
        peer_keys = mgr._peers["agent"].keys

        device = mgr._resolve_kv_destination(
            peer_name="agent", destination=KVTransferDestination.DEVICE
        )
        # A device request takes exactly the path it took before host receive.
        self.assertEqual(device.keys, peer_keys.kv)
        self.assertEqual(device.layout, _KV_LAYOUT)
        self.assertEqual(device.num_slots, 4)

        host = mgr._resolve_kv_destination(
            peer_name="agent", destination=KVTransferDestination.HOST
        )
        self.assertEqual(host.keys, peer_keys.host_kv)
        self.assertEqual(host.layout, _KV_HOST_LAYOUT)
        self.assertEqual(host.num_slots, _HOST_NUM_SLOTS)

    def test_resolve_rejects_a_host_request_from_a_device_only_peer(self):
        """The two sides must not disagree silently: a HOST request with no
        prepared host dlist has to fail the transfer, not write the device pool."""
        mgr, info = self._make_prefill_manager(host_peer=False)
        mgr._prepare_payload_xfer(info)
        with self.assertRaises(RuntimeError):
            mgr._resolve_kv_destination(
                peer_name="agent", destination=KVTransferDestination.HOST
            )

    def test_the_host_pool_is_addressed_with_its_own_slot_count(self):
        """A destination row is flat index layer * num_slots + page, so writing
        the host pool with the device's slot count lands every layer after the
        first on the wrong rows: silent KV corruption, not an error."""
        mgr, info = self._make_prefill_manager()
        mgr._prepare_payload_xfer(info)
        prefill_pages = np.array([1, 3], dtype=np.int32)
        decode_pages = np.array([2, 5], dtype=np.int32)

        for destination, mem_kind, slots in (
            (KVTransferDestination.DEVICE, "VRAM", 4),
            (KVTransferDestination.HOST, "DRAM", _HOST_NUM_SLOTS),
        ):
            with self.subTest(destination=destination):
                self.agent.xfers.clear()
                (handle,) = mgr.send_kvcache(
                    "agent",
                    prefill_pages,
                    decode_pages,
                    destination=destination,
                )
                self.assertIsNotNone(handle.xfer)
                src_dlist, dst_dlist, _, dst_rows = self.agent.xfers[-1]
                self.assertEqual(self.agent.prepared[src_dlist][2], "VRAM")
                self.assertEqual(self.agent.prepared[dst_dlist][2], mem_kind)
                self.assertEqual(dst_rows, [2, 5, slots + 2, slots + 5])

    def _make_receiver(self, mgr, peer_attn_tp=1, ranks=None):
        receiver = object.__new__(NixlKVReceiver)
        receiver.kv_mgr = mgr
        receiver.prefill_info = SimpleNamespace(
            attn_tp_size=peer_attn_tp,
            pp_size=1,
        )
        receiver.bootstrap_infos = (
            [
                {
                    "rank_ip": "127.0.0.1",
                    "rank_port": 6000,
                    "decode_host_destination": True,
                    "num_draft_entries": 0,
                }
            ]
            if ranks is None
            else ranks
        )
        return receiver

    def test_receiver_gate_rejects_every_path_without_a_host_twin(self):
        """Only the equal-TP/MLA prepared path gets a host dlist. A gate that
        degraded to always-true would send host addresses the peer cannot use."""
        mgr, _ = self._make_decode_manager()
        self.assertTrue(self._make_receiver(mgr).supports_host_destination)

        # Before init() resolves the peer, the geometry is still unknown.
        unresolved = self._make_receiver(mgr)
        unresolved.prefill_info = None
        self.assertFalse(unresolved.supports_host_destination)

        # A pool whose peer runs a different attention TP is sliced or staged.
        self.assertFalse(
            self._make_receiver(mgr, peer_attn_tp=2).supports_host_destination
        )
        # MLA reaches the same prepared path, but host receive is unvalidated
        # there, so an unequal TP must stay on device destinations.
        mgr.is_mla_backend = True
        self.assertFalse(
            self._make_receiver(mgr, peer_attn_tp=2).supports_host_destination
        )

        # A decode running DCP can make the peer relayout the destination.
        mgr.is_mla_backend = False
        mgr.dcp_size = 2
        self.assertFalse(self._make_receiver(mgr).supports_host_destination)

    def test_receiver_gate_requires_every_prefill_rank_to_report_host(self):
        """The destination is published to every rank, so one rank that cannot
        host (or an older rank whose report omits the flag) keeps the whole
        request on device instead of splitting it across two pools."""
        mgr, _ = self._make_decode_manager()
        capable = {
            "rank_ip": "127.0.0.1",
            "rank_port": 6000,
            "decode_host_destination": True,
            "num_draft_entries": 0,
        }
        older = {"rank_ip": "127.0.0.1", "rank_port": 6001}
        explicit_false = {
            **capable,
            "rank_port": 6002,
            "decode_host_destination": False,
        }

        self.assertTrue(
            self._make_receiver(
                mgr, ranks=[capable, {**capable, "rank_port": 6001}]
            ).supports_host_destination
        )
        for ranks in ([capable, older], [capable, explicit_false]):
            with self.subTest(ranks=ranks):
                self.assertFalse(
                    self._make_receiver(mgr, ranks=ranks).supports_host_destination
                )

    def test_registration_advertises_only_the_negotiated_pool(self):
        mgr, _ = self._make_decode_manager()
        receiver = self._make_receiver(mgr)
        advertised = KVArgsRegisterInfo.from_zmq(receiver._registration_frames()[1:])
        self.assertEqual(advertised.dst_host_kv_ptrs, list(_HOST_PTRS))

        receiver.bootstrap_infos = [{"rank_ip": "127.0.0.1", "rank_port": 6000}]
        legacy = KVArgsRegisterInfo.from_zmq(receiver._registration_frames()[1:])
        self.assertIsNone(legacy.dst_host_kv_ptrs)
        self.assertEqual(legacy.dst_kv_ptrs, advertised.dst_kv_ptrs)

    def test_receiver_gate_requires_local_drain_and_matching_draft(self):
        """A decode without the drain ack could free host rows before a remote
        write stops; a decode with draft entries a rank does not send is
        decode-only speculative decoding, which host receive refuses."""
        mgr, _ = self._make_decode_manager()
        mgr.enable_deferred_decode_kv_release = False
        self.assertFalse(self._make_receiver(mgr).supports_host_destination)
        mgr.enable_deferred_decode_kv_release = True

        mgr.kv_args.num_draft_entries = 1
        self.assertFalse(self._make_receiver(mgr).supports_host_destination)
        ranked = [
            {
                "rank_ip": "127.0.0.1",
                "rank_port": 6000,
                "decode_host_destination": True,
                "num_draft_entries": 1,
            }
        ]
        self.assertTrue(
            self._make_receiver(mgr, ranks=ranked).supports_host_destination
        )

    def test_a_pp_prefill_stage_is_not_mistaken_for_decode_only_spec(self):
        """A prefill stage registers fewer layers than the decode's pool, but
        that PP slicing is mapped by layer ids, not draft KV, so host receive
        stays available (a stateful peer's draft count is already 0 here)."""
        mgr, _ = self._make_decode_manager()
        receiver = self._make_receiver(mgr)
        receiver.prefill_info.pp_size = 2
        self.assertTrue(receiver.supports_host_destination)

    def test_receiver_gate_follows_the_manager_capability(self):
        """A decode with no host pool must never offer host destinations."""
        mgr, _ = self._make_decode_manager(state_ptrs=[[0xC000]])
        self.assertFalse(self._make_receiver(mgr).supports_host_destination)


if __name__ == "__main__":
    unittest.main()
