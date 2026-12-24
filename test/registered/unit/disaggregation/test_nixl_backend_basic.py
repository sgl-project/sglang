"""Basic CPU unit tests for NIXL disaggregation control paths."""

import contextlib
import sys
import threading
import types
import unittest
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
    NixlBufferKey,
)
from sglang.srt.disaggregation.nixl.conn import (
    _KV_LAYOUT,
    _STATE_LAYOUT,
    NixlKVManager,
    num_kv_slots,
)
from sglang.srt.disaggregation.nixl.peer_info import KVArgsRegisterInfo, TransferInfo
from sglang.srt.disaggregation.nixl.transport import (
    NixlHandle,
    NixlTransport,
    StridedRun,
)
from sglang.srt.disaggregation.nixl.wire import legacy as nixl_legacy
from sglang.srt.disaggregation.nixl.wire.legacy import GUARD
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
        mgr.attn_tp_rank = 0
        mgr.attn_cp_size = 1
        mgr.attn_cp_rank = 0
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
                # A TP mismatch reads the registered TP from the published config.
                with (
                    get_context().override_server_args(),
                    self.assertRaisesRegex(RuntimeError, message),
                ):
                    self._send(mgr, **send_args)
                self.assertEqual(mgr.agent.get_xfer_descs_calls, [])

    def _make_tp_manager(
        self,
        *,
        prefill_tp: int,
        src_rank: int,
        src_ptrs: list[int],
        src_item_len: int,
        dst_ptrs: list[int],
        floor_src_ptr: int,
        floor_dst_ptr: int,
        head_num: int,
        whole_heads: bool = False,
        is_mla: bool = False,
    ):
        mgr = self._manager(paged=True)
        mgr.agent = StagingFakeAgent()
        mgr.is_mla_backend = is_mla
        mgr.is_hybrid_mla_backend = not is_mla
        mgr.attn_tp_size = prefill_tp
        mgr.attn_tp_rank = src_rank
        mgr.kv_args = SimpleNamespace(
            engine_rank=src_rank,
            gpu_id=0,
            prefill_start_layer=0,
            kv_data_ptrs=[],
            draft_kv_ring_paged=True,
            draft_kv_ring_head_num=head_num,
            draft_kv_ring_whole_heads=whole_heads,
            state_types=[StateType.DRAFT_RING, StateType.REQUEST_ROW],
            state_sub_pools=[None, None],
            state_data_ptrs=[src_ptrs, [floor_src_ptr]],
            state_item_lens=[[src_item_len] * len(src_ptrs), [4]],
            state_layer_ids=[[], []],
        )
        attach_nixl_transport(
            mgr,
            mgr.agent,
            state=mgr.kv_args.state_data_ptrs,
            peers=("decode",),
            peer_state=[dst_ptrs, [floor_dst_ptr]],
            peer_gpu_id=1,
        )
        return mgr

    @staticmethod
    def _apply_recorded_copies(agent: StagingFakeAgent, memory: np.ndarray) -> int:
        # get_xfer_descs_calls alternates (src_descs, dst_descs) per transfer_copies call.
        n_calls = len(agent.get_xfer_descs_calls) // 2
        for k in range(n_calls):
            src_descs = agent.get_xfer_descs_calls[2 * k][0]
            dst_descs = agent.get_xfer_descs_calls[2 * k + 1][0]
            for (s_addr, s_len, _), (d_addr, d_len, _) in zip(
                src_descs, dst_descs, strict=True
            ):
                assert s_len == d_len
                memory[int(d_addr) : int(d_addr + d_len)] = memory[
                    int(s_addr) : int(s_addr + s_len)
                ]
        return n_calls

    def _run_heterogeneous_ring_merge(
        self,
        *,
        prefill_tp: int,
        decode_tp: int,
        total_heads: int,
        num_layers: int,
        num_rows: int,
        head_bytes: int,
        src_rows: list[int],
        dst_rows: list[int],
        rank_order: list[int] | None = None,
        is_mla: bool = False,
        seed: int = 0,
    ):
        rng = np.random.default_rng(seed)
        num_entries = 2 * num_layers
        src_heads = total_heads // prefill_tp
        dst_heads = total_heads // decode_tp
        src_item_len = src_heads * head_bytes
        dst_item_len = dst_heads * head_bytes

        src_shape = (prefill_tp, num_entries, num_rows, src_heads, head_bytes)
        dst_shape = (decode_tp, num_entries, num_rows, dst_heads, head_bytes)
        floor_slots = 8
        src_bytes = int(np.prod(src_shape))
        dst_bytes = int(np.prod(dst_shape))
        floor_src_bytes = prefill_tp * floor_slots * 4
        floor_dst_bytes = decode_tp * floor_slots * 4

        memory = rng.integers(
            0,
            256,
            src_bytes + dst_bytes + floor_src_bytes + floor_dst_bytes,
            dtype=np.uint8,
        )
        src_pools = memory[:src_bytes].reshape(src_shape)
        dst_pools = memory[src_bytes : src_bytes + dst_bytes].reshape(dst_shape)
        floor_src_base = src_bytes + dst_bytes
        floor_dst_base = floor_src_base + floor_src_bytes
        floor_src = (
            memory[floor_src_base:floor_dst_base]
            .view(np.int32)
            .reshape(prefill_tp, floor_slots)
        )
        floor_dst = (
            memory[floor_dst_base:].view(np.int32).reshape(decode_tp, floor_slots)
        )

        # Ground-truth KV window and window floor for this request.
        window = rng.integers(
            0,
            256,
            (num_entries, len(src_rows), total_heads, head_bytes),
            dtype=np.uint8,
        )
        expected_dst = dst_pools.copy()
        expected_floor = floor_dst.copy()
        req_src_slot, req_dst_slot, floor_val = 2, 5, 12345 + seed

        for r in range(prefill_tp):
            h0, h1 = r * src_heads, (r + 1) * src_heads
            src_pools[r][:, src_rows] = window[:, :, h0:h1, :]
            floor_src[r, req_src_slot] = floor_val
        for dr in range(decode_tp):
            h0, h1 = dr * dst_heads, (dr + 1) * dst_heads
            expected_dst[dr][:, dst_rows] = window[:, :, h0:h1, :]
            expected_floor[dr, req_dst_slot] = floor_val

        floor_writes_per_dst = [0] * decode_tp
        for dr in range(decode_tp):
            dst_ptrs = [
                src_bytes + (dr * num_entries + e) * num_rows * dst_item_len
                for e in range(num_entries)
            ]
            f_dst_ptr = floor_dst_base + dr * floor_slots * 4
            if prefill_tp >= decode_tp:
                group = prefill_tp // decode_tp
                src_ranks = list(range(dr * group, (dr + 1) * group))
            else:
                src_ranks = [dr // (decode_tp // prefill_tp)]
            if rank_order is not None:
                src_ranks = [r for r in rank_order if r in src_ranks]
            for sr in src_ranks:
                src_ptrs = [
                    (sr * num_entries + e) * num_rows * src_item_len
                    for e in range(num_entries)
                ]
                f_src_ptr = floor_src_base + sr * floor_slots * 4
                mgr = self._make_tp_manager(
                    prefill_tp=prefill_tp,
                    src_rank=sr,
                    src_ptrs=src_ptrs,
                    src_item_len=src_item_len,
                    dst_ptrs=dst_ptrs,
                    floor_src_ptr=f_src_ptr,
                    floor_dst_ptr=f_dst_ptr,
                    head_num=src_heads,
                    is_mla=is_mla,
                )
                with get_context().override_server_args():
                    list(
                        mgr.maybe_send_extra(
                            peer_name="decode",
                            prefill_state_indices=[src_rows, [req_src_slot]],
                            dst_state_data_ptrs=[dst_ptrs, [f_dst_ptr]],
                            dst_state_indices=[dst_rows, [req_dst_slot]],
                            decode_tp_size=decode_tp,
                            decode_tp_rank=dr,
                            dst_state_item_lens=[[dst_item_len] * num_entries, [4]],
                        )
                    )
                n_calls = self._apply_recorded_copies(mgr.agent, memory)
                # 1 transfer call for DRAFT_RING, plus 1 for REQUEST_ROW on the sole writer.
                if n_calls == 2:
                    floor_writes_per_dst[dr] += 1
                else:
                    self.assertEqual(n_calls, 1)

        np.testing.assert_array_equal(dst_pools, expected_dst)
        np.testing.assert_array_equal(floor_dst, expected_floor)
        self.assertEqual(floor_writes_per_dst, [1] * decode_tp)

    def test_tp4_to_tp1_merges_wrapped_ring_heads_and_writes_floor_once(self):
        """GLM-5.3-Flash DFlash2: 4x2 source heads merge into 8 target heads across wrapped rows."""
        for order in ([0, 1, 2, 3], [3, 1, 0, 2]):
            with self.subTest(order=order):
                self._run_heterogeneous_ring_merge(
                    prefill_tp=4,
                    decode_tp=1,
                    total_heads=8,
                    num_layers=5,
                    num_rows=16,
                    head_bytes=16,
                    src_rows=[13, 14, 15, 1, 2],
                    dst_rows=[4, 5, 6, 7, 8],
                    rank_order=order,
                    is_mla=True,
                    seed=7,
                )

    def test_tp4_to_tp2_and_tp1_to_tp4_and_slot_reuse(self):
        for prefill_tp, decode_tp in ((4, 2), (2, 1), (1, 4)):
            with self.subTest(prefill_tp=prefill_tp, decode_tp=decode_tp):
                self._run_heterogeneous_ring_merge(
                    prefill_tp=prefill_tp,
                    decode_tp=decode_tp,
                    total_heads=8,
                    num_layers=2,
                    num_rows=12,
                    head_bytes=8,
                    src_rows=[9, 10, 1, 2],
                    dst_rows=[3, 4, 5, 6],
                    seed=prefill_tp * 10 + decode_tp,
                )

        # Slot reuse: second request overwrites same physical ring rows & floor cleanly.
        self._run_heterogeneous_ring_merge(
            prefill_tp=4,
            decode_tp=1,
            total_heads=8,
            num_layers=2,
            num_rows=16,
            head_bytes=8,
            src_rows=[5, 6, 1, 2],
            dst_rows=[9, 10, 11, 12],
            seed=101,
        )
        self._run_heterogeneous_ring_merge(
            prefill_tp=4,
            decode_tp=1,
            total_heads=8,
            num_layers=2,
            num_rows=16,
            head_bytes=8,
            src_rows=[5, 6, 1, 2],
            dst_rows=[9, 10, 11, 12],
            seed=202,
        )

    def test_replicated_whole_heads_across_tp_writes_once(self):
        # Single-KV-head draft replicated on every prefill rank sends whole rows once.
        writes = 0
        for sr in range(4):
            mgr = self._make_tp_manager(
                prefill_tp=4,
                src_rank=sr,
                src_ptrs=[0x10000, 0x20000],
                src_item_len=16,
                dst_ptrs=[0x40000, 0x50000],
                floor_src_ptr=0x30000,
                floor_dst_ptr=0x60000,
                head_num=1,
                whole_heads=True,
            )
            with get_context().override_server_args():
                list(
                    mgr.maybe_send_extra(
                        peer_name="decode",
                        prefill_state_indices=[[5, 6], [1]],
                        dst_state_data_ptrs=[[0x40000, 0x50000], [0x60000]],
                        dst_state_indices=[[9, 10], [2]],
                        decode_tp_size=1,
                        decode_tp_rank=0,
                        dst_state_item_lens=[[16, 16], [4]],
                    )
                )
            if mgr.agent.get_xfer_descs_calls:
                writes += 1
        self.assertEqual(writes, 1)

    def test_heterogeneous_draft_ring_rejects_illegal_layouts_without_posting(self):
        for overrides, pattern in (
            ({"dst_lens": [[16, 16], [4]]}, "buffer layout mismatch"),
            ({"dst_lens": [[64, 48], [4]]}, "buffer layout mismatch"),
            ({"decode_tp": 3, "dst_lens": [[32, 32], [4]]}, "incompatible TP sizes"),
            ({"dst_rows": [9]}, "State index length mismatch"),
        ):
            with self.subTest(overrides=overrides):
                mgr = self._make_tp_manager(
                    prefill_tp=4,
                    src_rank=0,
                    src_ptrs=[0x10000, 0x20000],
                    src_item_len=16,
                    dst_ptrs=[0x40000, 0x50000],
                    floor_src_ptr=0x30000,
                    floor_dst_ptr=0x60000,
                    head_num=2,
                )
                decode_tp = overrides.get("decode_tp", 1)
                dst_rows = overrides.get("dst_rows", [9, 10])
                dst_lens = overrides.get("dst_lens", [[64, 64], [4]])
                with (
                    get_context().override_server_args(),
                    self.assertRaisesRegex(RuntimeError, pattern),
                ):
                    list(
                        mgr.maybe_send_extra(
                            peer_name="decode",
                            prefill_state_indices=[[5, 6], [1]],
                            dst_state_data_ptrs=[[0x40000, 0x50000], [0x60000]],
                            dst_state_indices=[dst_rows, [2]],
                            decode_tp_size=decode_tp,
                            decode_tp_rank=0,
                            dst_state_item_lens=dst_lens,
                        )
                    )
                self.assertEqual(mgr.agent.get_xfer_descs_calls, [])

    def test_mla_with_sharded_draft_ring_waits_for_all_shards_and_handles_cancel(self):
        from sglang.srt.disaggregation.common.conn import (
            CommonKVManager,
            PrefillServerInfo,
        )

        mgr = self._manager(paged=True)
        mgr.is_mla_backend = True
        mgr.is_hybrid_mla_backend = False
        mgr.attn_tp_size = 1
        mgr.attn_tp_rank = 0
        mgr.pp_rank = 0
        mgr.enable_all_cp_ranks_for_transfer = False
        mgr.kv_args = SimpleNamespace(
            engine_rank=0,
            draft_kv_ring_paged=True,
            draft_kv_ring_head_num=8,
            draft_kv_ring_whole_heads=False,
            state_types=[StateType.DRAFT_RING, StateType.REQUEST_ROW],
        )
        info = PrefillServerInfo(
            attn_tp_size=4,
            attn_cp_size=1,
            dp_size=1,
            pp_size=1,
            page_size=64,
            kv_cache_dtype="bfloat16",
            follow_bootstrap_room=False,
        )
        mgr._resolve_rank_mapping(info)
        self.assertEqual(info.required_prefill_response_num, 4)
        self.assertEqual(info.target_tp_ranks, [0, 1, 2, 3])

        # Verify decode does not mark Success until all 4 shards arrive (out-of-order)
        # and ignores late shards after request cancellation.
        mgr.request_status = {42: KVPoll.WaitingForInput, 43: KVPoll.WaitingForInput}
        mgr.prefill_response_tracker = {42: set(), 43: set()}
        mgr.required_prefill_response_num_table = {42: 4, 43: 4}
        mgr.failure_records = {}
        mgr._closed_rooms = None
        mgr.enable_staging = False
        mgr._staging_handler = None

        for rank in (3, 1, 0):
            CommonKVManager.apply_prefill_status(
                mgr, bootstrap_room=42, status=KVPoll.Success, prefill_rank=rank
            )
            self.assertEqual(mgr.request_status[42], KVPoll.WaitingForInput)
        CommonKVManager.apply_prefill_status(
            mgr, bootstrap_room=42, status=KVPoll.Success, prefill_rank=2
        )
        self.assertEqual(mgr.request_status[42], KVPoll.Success)

        # Cancelled room: partial shard arrives, then Failed/cancel, then late shards ignored.
        CommonKVManager.apply_prefill_status(
            mgr, bootstrap_room=43, status=KVPoll.Success, prefill_rank=0
        )
        mgr.request_status[43] = KVPoll.Failed
        mgr.prefill_response_tracker.pop(43, None)
        for rank in (1, 2, 3):
            CommonKVManager.apply_prefill_status(
                mgr, bootstrap_room=43, status=KVPoll.Success, prefill_rank=rank
            )
        self.assertEqual(mgr.request_status[43], KVPoll.Failed)

        # Prepared state planning skips paged DRAFT_RING on heterogeneous TP instead of rejecting.
        mgr.attn_tp_size = 4
        mgr.state_tp_size = 4
        with get_context().override_server_args():
            self.assertFalse(
                mgr._state_component_is_whole_slot(
                    state_type=StateType.DRAFT_RING, decode_tp_size=1
                )
            )
            self.assertFalse(
                mgr._state_component_is_whole_slot(
                    state_type=StateType.REQUEST_ROW, decode_tp_size=1
                )
            )
            self.assertTrue(
                mgr._state_component_is_whole_slot(
                    state_type=StateType.DRAFT_RING, decode_tp_size=4
                )
            )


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
        mgr.transfer_infos = {room: {"agent": _transfer_info(room, "agent")}}
        mgr.decode_kv_args_table = {
            "agent": SimpleNamespace(
                layout_error=None,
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

    def test_mixed_write_drains_before_failure(self):
        """The first write must finish before the worker reports that the second could not start."""
        mgr = self._make_manager(37)
        mgr._peers["agent"] = SimpleNamespace(remote=object())
        mgr.transport.is_loaded = MagicMock(return_value=True)
        mgr._num_slots_src = 4
        mgr.decode_kv_args_table["agent"].kv_xfer_segments = [
            SimpleNamespace(num_entries=1, dst_num_slots=4, src_layout=k, dst_layout=k)
            for k in ("VRAM", "DRAM")
        ]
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
        mgr.decode_kv_args_table["agent"].layout_error = "layout mismatch"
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
            agent: _transfer_info(
                room, agent, port=5555 + i, kv_index=2 + i, required=len(agents)
            )
            for i, agent in enumerate(agents)
        }
        mgr.decode_kv_args_table = {
            agent: SimpleNamespace(
                layout_error=None,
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
        dcp_pack_module = types.ModuleType("sglang.srt.disaggregation.common.dcp.pack")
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
        req = msgspec.structs.replace(
            mgr.transfer_infos[room]["agent"],
            dst_kv_indices=np.array([100, 101], dtype=np.int32),
        )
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
    def _assert_reloaded_kv_transfer(self, mgr):
        (handle,) = mgr.send_kvcache(
            "dropped",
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
                name: _transfer_info(room, name, port=5555 + i, required=len(peers))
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
        self._assert_reloaded_kv_transfer(mgr)


class TestNixlUnifiedMemory(CustomTestCase):
    def _manager(self):
        mgr = object.__new__(NixlKVManager)
        mgr.enable_unified_memory = True
        self.agent = StagingFakeAgent()
        mgr.attn_tp_size = mgr.state_tp_size = mgr.pp_size = 1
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
        return mgr

    def _peer(self, mgr):
        return SimpleNamespace(
            agent_name="peer",
            dst_dcp_size=1,
            dst_dcp_rank=0,
            layout_error=None,
            dst_unified_layout=mgr._unified_wire_layout(),
            dst_dsa_kv_format=None,
            decode_tp_size=1,
            gpu_id=0,
            staging_base_ptr=0,
            dst_kv_ptrs=[0x40000],
            dst_kv_item_lens=[256],
            dst_kv_layer_ids=[],
            dst_kv_mem_kinds=["VRAM"],
            dst_state_item_lens=[[128], [512]],
            dst_state_data_ptrs=[[0x40000], [0x40000]],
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
        mgr.decode_kv_args_table = {}
        dst_ptrs = [0x4000, 0x5000, 0x6000]
        for name, sizes in peer_sizes.items():
            peer = self._peer(mgr)
            peer.agent_name = name
            peer.requires_dcp_relayout = False
            peer.dst_num_slots = 4
            peer.dst_kv_ptrs = dst_ptrs
            peer.dst_kv_item_lens = sizes
            peer.dst_kv_mem_kinds = ["VRAM"] * 3
            mgr.decode_kv_args_table[name] = peer
        agent = MagicMock(spec=ReloadFakeAgent, wraps=ReloadFakeAgent())
        attach_nixl_transport(
            mgr,
            agent,
            kv=mgr.kv_args.kv_data_ptrs,
            peers=peer_sizes,
            peer_kv=dst_ptrs,
        )
        return mgr, agent

    def test_prepared_kv_skips_elided_layers(self):
        mgr, agent = self._elided_kv_manager([32, 0, 128], {"peer": [32, 32, 128]})
        peer = mgr.decode_kv_args_table["peer"]
        mgr._prepare_payload_xfer(peer)
        mgr.send_kvcache(
            peer.agent_name, np.array([1], np.int32), np.array([2], np.int32)
        )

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
        for peer in mgr.decode_kv_args_table.values():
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
        mgr.decode_kv_args_table = {}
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
                peer = self._peer(mgr)
                peer.agent_name = f"peer-{number}"
                peer.agent_metadata = b"metadata"
                peer.dst_aux_ptrs = [0x30000]
                peer.dst_num_slots = 4
                peer.dst_kv_mem_kinds = [kind]
                peer.dst_dsa_kv_format = dst_format
                mgr.kv_args.dsa_kv_format = src_format
                peer.dst_kv_item_lens = [stride]
                mgr._add_remote_peer(peer)
                if not valid:
                    self.assertIn("KV", peer.layout_error)
                    self.assertNotIn(peer.agent_name, mgr._peers)
                else:
                    self.assertIsNone(peer.layout_error)
                    name, runs, mem_kind = agent.calls[-1]
                    self.assertEqual((name, mem_kind), (peer.agent_name, kind))
                    self.assertEqual(runs.tolist(), [[0x40000, 256, 0, stride, 4]])
                    if stride > 256:
                        mgr.transport.discard_prepared(
                            remote=mgr._peers[peer.agent_name].remote, layout=_KV_LAYOUT
                        )
                        with patch.object(
                            mgr, "_transfer_copies", return_value=[]
                        ) as write:
                            mgr.send_kvcache(peer.agent_name, [0, 1], [2, 3])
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
        message = mgr.build_receiver_registration_message()[1:]
        peer = nixl_legacy.parse_register(message)
        self.assertEqual(peer.dst_unified_layout, mgr._unified_wire_layout())
        mgr._validate_unified_peer(peer)
        legacy = nixl_legacy.parse_register(message[:-1])
        self.assertIsNone(legacy.dst_unified_layout)
        with self.assertRaisesRegex(ValueError, "layout mismatch"):
            mgr._validate_unified_peer(legacy)
        mgr.enable_unified_memory = False
        self.assertEqual(mgr.build_receiver_registration_message()[1:], message[:-1])
        mgr.kv_args.dsa_kv_format = "raw_fp8:240:16"
        plain = mgr.build_receiver_registration_message()[1:]
        self.assertEqual(
            nixl_legacy.parse_register(plain).dst_dsa_kv_format,
            mgr.kv_args.dsa_kv_format,
        )
        self.assertIsNone(legacy.dst_dsa_kv_format)
        mgr._validate_unified_peer(legacy)
        with self.assertRaisesRegex(ValueError, "layout mismatch"):
            mgr._validate_unified_peer(peer)

        # A rejected REGISTER and a failed import must not block a corrected retry.
        mgr.decode_kv_args_table = {}
        mgr.disaggregation_mode = DisaggregationMode.PREFILL
        mgr._prepare_payload_xfer = MagicMock()
        mgr._prepare_state_xfer = MagicMock()
        mgr._on_prefill_inbound(peer)
        self.assertIsNotNone(peer.layout_error)
        with patch.object(
            self.agent, "add_remote_agent", side_effect=RuntimeError("offline")
        ):
            mgr._on_prefill_inbound(nixl_legacy.parse_register(plain))
        self.assertIn("offline", mgr.decode_kv_args_table["decode"].layout_error)
        self.assertNotIn("decode", mgr._peers)
        mgr._prepare_payload_xfer.assert_not_called()

        self.agent.remove_remote_agent = MagicMock()
        with patch.object(
            mgr, "_prepare_payload_xfer", side_effect=RuntimeError("prep_xfer_dlist")
        ):
            mgr._on_prefill_inbound(nixl_legacy.parse_register(plain))
        self.assertIn(
            "prep_xfer_dlist", mgr.decode_kv_args_table["decode"].layout_error
        )
        self.assertNotIn("decode", mgr._peers)
        self.agent.remove_remote_agent.assert_called_once_with("decode")

        retry = nixl_legacy.parse_register(plain)
        mgr._on_prefill_inbound(retry)
        self.assertIs(mgr.decode_kv_args_table["decode"], retry)
        self.assertIsNone(retry.layout_error)
        mgr._invalidate_peer_registration("decode", ValueError("bad REGISTER"))
        mgr._on_prefill_inbound(nixl_legacy.parse_register(plain))
        self.assertIs(mgr.decode_kv_args_table["decode"], retry)
        self.assertIsNotNone(retry.layout_error)
        mgr._prepare_payload_xfer.assert_called_once_with(retry)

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
                mgr._peers.clear()
                self.agent.add_remote_agent.reset_mock()
                mgr._prepare_payload_xfer.reset_mock()
                mgr._prepare_state_xfer.reset_mock()
                mgr._add_remote_peer(peer)
                self.assertIs(mgr.decode_kv_args_table["peer"], peer)
                if field is None:
                    self.assertIsNone(peer.layout_error)
                    self.agent.add_remote_agent.assert_called_once_with(b"metadata")
                    mgr._prepare_payload_xfer.assert_called_once_with(peer)
                    mgr._prepare_state_xfer.assert_called_once_with(peer)
                else:
                    self.assertIn("NIXL unified-memory PD", peer.layout_error)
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
        stale = SimpleNamespace(layout_error=None)
        healthy = SimpleNamespace(layout_error=None)
        mgr.decode_kv_args_table = {
            "decode": stale,
            "healthy": healthy,
        }
        mgr._on_abort_notification = MagicMock()
        with self.assertRaises(_StopServing):
            mgr._serve_control_messages(
                recv, mgr._parse_prefill_inbound, mgr._on_prefill_inbound
            )
        mgr._on_abort_notification.assert_called_once_with(AbortNotification(room=7))
        self.assertIsNone(healthy.layout_error)
        self.assertIsNotNone(stale.layout_error)
        with self.assertRaisesRegex(ValueError, "NIXL peer registration failed"):
            mgr._prepare_payload_xfer(stale)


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


if __name__ == "__main__":
    unittest.main()
