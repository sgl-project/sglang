import concurrent.futures
import ctypes
import time
import unittest
from collections import defaultdict
from functools import partial
from queue import SimpleQueue
from threading import Condition, Event, Lock, Thread
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from sglang.srt.disaggregation.base.conn import KVPoll, StateType
from sglang.srt.disaggregation.common.conn import CommonKVSender
from sglang.srt.disaggregation.common.utils import (
    FastQueue,
    TransferKVChunk,
    contiguous_units,
    group_concurrent_contiguous,
)
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.mooncake.buffers import group_units
from sglang.srt.disaggregation.mooncake.conn import (
    MooncakeKVManager,
    MooncakeKVSender,
    _mix_room_id,
    _StalledSendGuard,
)
from sglang.srt.disaggregation.transport.base import Copy, Result, Status
from sglang.srt.distributed.device_communicators.kv_transfer_engine import (
    TransferIntent,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.mooncake_utils import attach_mooncake_transport, engine_writes
from sglang.test.test_utils import CustomTestCase

FOREGROUND = TransferIntent.FOREGROUND

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


class TestMooncakeTransferQueueSharding(CustomTestCase):
    @staticmethod
    def _make_manager(rooms, queue_count=4):
        queued_rooms = [[] for _ in range(queue_count)]
        queues = [
            SimpleNamespace(
                put=lambda chunk, queue_index=queue_index: queued_rooms[
                    queue_index
                ].append(chunk.room)
            )
            for queue_index in range(queue_count)
        ]
        sessions = {
            f"decode-host:{port}": object() for port in (15001, 15002, 15003, 15004)
        }
        manager = SimpleNamespace(
            disaggregation_mode=DisaggregationMode.PREFILL,
            request_status={room: KVPoll.WaitingForInput for room in rooms},
            transfer_infos={room: sessions for room in rooms},
            transfer_queues=queues,
            _send_records={},
            note_send_enqueued=MagicMock(),
            sends_in_flight={},
        )
        manager.check_status = lambda room: manager.request_status[room]
        manager.send_record = partial(MooncakeKVManager.send_record, manager)
        manager._hold_until_transfer_info = partial(
            MooncakeKVManager._hold_until_transfer_info, manager
        )
        manager._queue_transfer_chunk = partial(
            MooncakeKVManager._queue_transfer_chunk, manager
        )
        return manager, queued_rooms

    @staticmethod
    def _enqueue(manager, room):
        MooncakeKVManager.add_transfer_request(
            manager,
            bootstrap_room=room,
            kv_indices=np.array([room], dtype=np.int32),
            index_slice=slice(None),
            is_last_chunk=False,
        )

    def test_congruent_rooms_distribute_across_queues(self):
        room_count = 32
        queue_count = 4
        # These rooms model one DP shard: their low queue bits are identical.
        rooms = range(100, 100 + room_count * queue_count, queue_count)
        manager, queued_rooms = self._make_manager(rooms, queue_count)

        for room in rooms:
            self._enqueue(manager, room)

        used_queues = [items for items in queued_rooms if items]
        self.assertEqual(len(used_queues), min(room_count, queue_count))

    def test_chunks_from_same_room_stay_on_one_queue(self):
        room = 100
        manager, queued_rooms = self._make_manager([room])

        self._enqueue(manager, room)
        self._enqueue(manager, room)

        used_queues = [items for items in queued_rooms if items]
        self.assertEqual(len(used_queues), 1)
        self.assertEqual(used_queues[0], [room, room])

    def test_failed_session_skips_chunk_from_another_queue(self):
        """A session failed by one worker must be skipped by every other worker."""
        rooms = (101, 202)
        manager, first_queue = TestMooncakeEarlySend._worker(None, rooms)
        manager.send_kvcache.side_effect = [17, 0]
        second_queue = SimpleQueue()
        second_queue.put(TransferKVChunk(rooms[1], [0], slice(0, 1), False, None, None))
        second_queue.put(None)

        MooncakeKVManager.transfer_worker(manager, first_queue, MagicMock())
        self.assertIn("peer", manager.failed_sessions)
        MooncakeKVManager.transfer_worker(manager, second_queue, MagicMock())

        manager.send_kvcache.assert_called_once()


class TestMooncakeTransferBatching(unittest.TestCase):
    @staticmethod
    def _make_manager(
        side_effect=None, enable_custom_mem_pool=False, max_batch_indices=0
    ):
        engine = MagicMock()
        if side_effect is None:
            engine.batch_transfer_sync.return_value = 0
        else:
            engine.batch_transfer_sync.side_effect = side_effect
        manager = MooncakeKVManager.__new__(MooncakeKVManager)
        manager.__dict__.update(
            engine=engine,
            is_mla_backend=True,
            is_hybrid_mla_backend=False,
            pp_size=1,
            enable_custom_mem_pool=enable_custom_mem_pool,
            custom_mem_pool_type="NVLINK" if enable_custom_mem_pool else None,
            enable_deferred_decode_kv_release=False,
            max_transfer_batch_indices=max_batch_indices,
            get_mla_kv_ptrs_with_pp=MagicMock(return_value=([0, 1], [0, 1], 2)),
        )
        attach_mooncake_transport(
            manager, engine, kv=[1000, 2000], peer_kv=[5000, 6000]
        )
        return manager

    @staticmethod
    def _send(
        manager,
        dst_device_data_indices=None,
        dst_device_entries=None,
    ):
        with concurrent.futures.ThreadPoolExecutor() as executor:
            return MooncakeKVManager._send_kvcache_generic(
                manager,
                mooncake_session_id="session",
                item_lens=[10, 20],
                prefill_data_indices=np.array([0, 1, 2, 3, 4], dtype=np.int32),
                dst_data_indices=np.array([10, 11, 12, 13, 14], dtype=np.int32),
                executor=executor,
                dst_device_data_indices=dst_device_data_indices,
                dst_device_entries=dst_device_entries,
                src_keys=manager._local_keys.kv,
                dst_keys=manager._peers["session"].keys.kv,
            )

    def test_pending_transport_result_is_not_success(self):
        manager = self._make_manager()
        manager.transport = MagicMock(
            write_all=MagicMock(return_value=[object()]),
            status_all=MagicMock(return_value=Result(Status.PENDING)),
        )
        copy = Copy(
            src=manager._local_keys.kv[0],
            dst=manager._peers["session"].keys.kv[0],
            ranges=np.array([[0, 0, 10]], dtype=np.uint64),
        )

        ret = MooncakeKVManager._transfer_copies(manager, "session", [copy])

        self.assertEqual(ret, -1)


class TestMooncakeScatteredPages(unittest.TestCase):
    SRC = np.array([3, 4, 5, 9, 10, 20, 21, 22, 23, 40], dtype=np.int32)
    DST = np.array([0, 1, 2, 3, 4, 8, 9, 10, 11, 12], dtype=np.int32)
    DEVICE_DST = np.array([30, 31, 32, 50, 51, 52, 53, 54, 70, 71], dtype=np.int32)
    LAYERS = [(1000, 5000, 10), (2000, 6000, 20)]

    def _sent(self, *, custom_pool, max_batch, device_dst):
        manager = TestMooncakeTransferBatching._make_manager(
            enable_custom_mem_pool=custom_pool, max_batch_indices=max_batch
        )
        with concurrent.futures.ThreadPoolExecutor() as executor:
            ret = MooncakeKVManager._send_kvcache_generic(
                manager,
                mooncake_session_id="session",
                item_lens=[10, 20],
                prefill_data_indices=self.SRC,
                dst_data_indices=self.DST,
                executor=executor,
                dst_device_data_indices=self.DEVICE_DST if device_dst else None,
                dst_device_entries={1} if device_dst else None,
                src_keys=manager._local_keys.kv,
                dst_keys=manager._peers["session"].keys.kv,
            )
        self.assertEqual(ret, 0)
        return [c.args[1:4] for c in manager.engine.batch_transfer_sync.call_args_list]

    def _expected(self, *, layers, lo, hi, device_dst):
        srcs, dsts, lens = [], [], []
        for src_ptr, dst_ptr, item_len in layers:
            dst = self.DEVICE_DST if device_dst and dst_ptr == 6000 else self.DST
            src_groups, dst_groups = group_concurrent_contiguous(
                self.SRC[lo:hi], dst[lo:hi]
            )
            for g, h in zip(src_groups, dst_groups):
                srcs.append(src_ptr + g[0] * item_len)
                dsts.append(dst_ptr + h[0] * item_len)
                lens.append(len(g) * item_len)
        return (srcs, dsts, lens)

    def test_batched_branches_send_one_block_per_run(self):
        for max_batch in (0, 4):
            for device_dst in (False, True):
                with self.subTest(max_batch=max_batch, device_dst=device_dst):
                    step = max_batch or self.SRC.size
                    self.assertEqual(
                        self._sent(
                            custom_pool=False,
                            max_batch=max_batch,
                            device_dst=device_dst,
                        ),
                        [
                            self._expected(
                                layers=self.LAYERS,
                                lo=lo,
                                hi=lo + step,
                                device_dst=device_dst,
                            )
                            for lo in range(0, self.SRC.size, step)
                        ],
                    )

    def test_custom_pool_branch_sends_one_block_per_run_per_layer(self):
        for device_dst in (False, True):
            with self.subTest(device_dst=device_dst):
                self.assertCountEqual(
                    self._sent(custom_pool=True, max_batch=4, device_dst=device_dst),
                    [
                        self._expected(
                            layers=[layer],
                            lo=0,
                            hi=self.SRC.size,
                            device_dst=device_dst,
                        )
                        for layer in self.LAYERS
                    ],
                )

    def test_a_negative_page_index_raises(self):
        """A negative page id must raise, not wrap to a huge uint64 offset."""
        negative = self.DST.copy()
        negative[3] = -1
        for dst, device_dst in ((negative, None), (self.DST, negative)):
            with self.subTest(device_dst=device_dst is not None):
                manager = TestMooncakeTransferBatching._make_manager(
                    enable_custom_mem_pool=False, max_batch_indices=0
                )
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    with self.assertRaises(OverflowError):
                        MooncakeKVManager._send_kvcache_generic(
                            manager,
                            mooncake_session_id="session",
                            item_lens=[10, 20],
                            prefill_data_indices=self.SRC,
                            dst_data_indices=dst,
                            executor=executor,
                            dst_device_data_indices=device_dst,
                            dst_device_entries=None if device_dst is None else {1},
                            src_keys=manager._local_keys.kv,
                            dst_keys=manager._peers["session"].keys.kv,
                        )
                manager.engine.batch_transfer_sync.assert_not_called()


class TestMiniMaxStateTransfer(CustomTestCase):
    def test_index_truncates_but_dense_rejects_mismatched_page_lists(self):
        """Legacy index transfers copy the common prefix; incomplete dense KV must fail."""

        def copy_bytes(session, blocks):
            for src, dst, length in blocks:
                ctypes.memmove(dst, src, length)
            return 0

        for state in (StateType.MINIMAX_INDEX_K, StateType.MINIMAX_DENSE_KV):
            for src_pages, dst_pages in (([1], [0]), ([1, 2], [0]), ([1], [0, 2])):
                with self.subTest(state=state, src=src_pages, dst=dst_pages):
                    src = np.arange(3, dtype=np.int32)
                    dst = np.full(3, -1, dtype=np.int32)
                    manager = MooncakeKVManager.__new__(MooncakeKVManager)
                    manager.kv_args = SimpleNamespace(
                        state_types=[state],
                        state_data_ptrs=[[src.ctypes.data]],
                        state_item_lens=[[src.itemsize]],
                        state_dim_per_tensor=[[]],
                        state_layer_ids=[[]],
                    )
                    attach_mooncake_transport(
                        manager,
                        engine_writes(copy_bytes),
                        state=[[src.ctypes.data]],
                        peer_state=[[dst.ctypes.data]],
                        sessions=("cpu",),
                    )
                    manager.pp_size = manager.attn_tp_size = 1
                    manager.is_mla_backend = manager.is_hybrid_mla_backend = False
                    manager.enable_custom_mem_pool = False
                    manager.max_transfer_batch_indices = 0
                    peer = SimpleNamespace(
                        dst_state_data_ptrs=[[dst.ctypes.data]],
                        dst_state_item_lens=[[dst.itemsize]],
                        dst_state_dim_per_tensor=[[]],
                        dst_state_layer_ids=[[]],
                        dst_attn_tp_size=1,
                    )
                    kwargs = dict(
                        req=SimpleNamespace(
                            mooncake_session_id="cpu", dst_state_indices=[dst_pages]
                        ),
                        prefill_state_indices=[src_pages],
                        executor=None,
                        target_rank_registration_info=peer,
                    )
                    if state == StateType.MINIMAX_DENSE_KV and len(src_pages) != len(
                        dst_pages
                    ):
                        with self.assertRaisesRegex(
                            RuntimeError, "state index length mismatch"
                        ):
                            manager.maybe_send_extra(**kwargs)
                        np.testing.assert_array_equal(dst, [-1, -1, -1])
                    else:
                        self.assertEqual(manager.maybe_send_extra(**kwargs), 0)
                        np.testing.assert_array_equal(dst, [1, -1, -1])

    @staticmethod
    def _copy_bytes(session, blocks):
        for src, dst, length in blocks:
            ctypes.memmove(dst, src, length)
        return 0

    def _pp_stage_manager(self, state, src_layers, src_layer_ids, dst_layers):
        src_ptrs = [layer.ctypes.data for layer in src_layers]
        dst_ptrs = [layer.ctypes.data for layer in dst_layers]
        manager = MooncakeKVManager.__new__(MooncakeKVManager)
        manager.kv_args = SimpleNamespace(
            state_types=[state],
            state_data_ptrs=[src_ptrs],
            state_item_lens=[[src_layers[0].itemsize] * len(src_layers)],
            state_dim_per_tensor=[[]],
            state_layer_ids=[src_layer_ids],
        )
        attach_mooncake_transport(
            manager,
            engine_writes(self._copy_bytes),
            state=[src_ptrs],
            peer_state=[dst_ptrs],
            sessions=("cpu",),
        )
        manager.pp_size = 2
        manager.attn_tp_size = 1
        manager.is_mla_backend = manager.is_hybrid_mla_backend = False
        manager.enable_custom_mem_pool = False
        manager.max_transfer_batch_indices = 0
        return manager

    def test_pp_stage_pairs_compact_entries_with_decode_by_layer_id(self):
        """A PP stage's compact entries land in the decode entries of the same layers."""
        # Decode (PP1) registers layers 0..3; this prefill stage owns layers 2..3.
        cases = {
            StateType.MINIMAX_INDEX_K: ([2, 3], [0, 1, 2, 3]),
            # Dense KV registers K entries, then V entries.
            StateType.MINIMAX_DENSE_KV: ([2, 3, 2, 3], [0, 1, 2, 3, 0, 1, 2, 3]),
        }
        for state, (src_ids, dst_ids) in cases.items():
            with self.subTest(state=state):
                src_layers = [
                    np.full(4, 10 * (i + 1), dtype=np.int32)
                    for i in range(len(src_ids))
                ]
                dst_layers = [np.full(4, -1, dtype=np.int32) for _ in dst_ids]
                manager = self._pp_stage_manager(state, src_layers, src_ids, dst_layers)
                peer = SimpleNamespace(
                    dst_state_data_ptrs=[[layer.ctypes.data for layer in dst_layers]],
                    dst_state_item_lens=[[dst_layers[0].itemsize] * len(dst_ids)],
                    dst_state_dim_per_tensor=[[]],
                    dst_state_layer_ids=[dst_ids],
                    dst_attn_tp_size=1,
                )
                ret = manager.maybe_send_extra(
                    req=SimpleNamespace(
                        mooncake_session_id="cpu", dst_state_indices=[[0, 3]]
                    ),
                    prefill_state_indices=[[1, 2]],
                    executor=None,
                    target_rank_registration_info=peer,
                )
                self.assertEqual(ret, 0)
                expected = [np.full(4, -1, dtype=np.int32) for _ in dst_ids]
                pending = list(range(len(dst_ids)))
                for i, layer_id in enumerate(src_ids):
                    j = next(j for j in pending if dst_ids[j] == layer_id)
                    pending.remove(j)
                    expected[j][[0, 3]] = 10 * (i + 1)
                for got, want in zip(dst_layers, expected):
                    np.testing.assert_array_equal(got, want)

    def test_pp_stage_rejects_decode_peer_without_layer_ids(self):
        src_layers = [np.zeros(2, dtype=np.int32) for _ in range(2)]
        dst_layers = [np.full(2, -1, dtype=np.int32) for _ in range(4)]
        manager = self._pp_stage_manager(
            StateType.MINIMAX_INDEX_K, src_layers, [2, 3], dst_layers
        )
        peer = SimpleNamespace(
            dst_state_data_ptrs=[[layer.ctypes.data for layer in dst_layers]],
            dst_state_item_lens=[[4] * 4],
            dst_state_dim_per_tensor=[[]],
            dst_state_layer_ids=[[]],
            dst_attn_tp_size=1,
        )
        with self.assertRaisesRegex(RuntimeError, "Layer metadata"):
            manager.maybe_send_extra(
                req=SimpleNamespace(mooncake_session_id="cpu", dst_state_indices=[[0]]),
                prefill_state_indices=[[1]],
                executor=None,
                target_rank_registration_info=peer,
            )
        for layer in dst_layers:
            np.testing.assert_array_equal(layer, [-1, -1])


class TestDcpDraftHeadTransfer(unittest.TestCase):
    def test_transfers_draft_heads_to_logical_destination_rows(self):
        for src_tp, dst_tp in ((4, 8), (8, 4), (8, 8), (4, 32), (32, 4)):
            for custom_pool in (False, True):
                for batch_size in (0, 37):
                    with self.subTest(
                        src_tp=src_tp,
                        dst_tp=dst_tp,
                        custom_pool=custom_pool,
                        batch_size=batch_size,
                    ):
                        self._check_transfer(src_tp, dst_tp, custom_pool, batch_size)

    def test_rejects_pure_mla_with_unequal_draft_head_widths(self):
        for src_tp, dst_tp in ((4, 8), (8, 4)):
            with self.subTest(src_tp=src_tp, dst_tp=dst_tp):
                with self.assertRaisesRegex(ValueError, "dummy prefill senders"):
                    self._check_transfer(src_tp, dst_tp, False, 37, pure_mla=True)

    def test_sliced_draft_stops_after_failed_batch(self):
        self._check_transfer(4, 8, False, 37, fail_draft=True)

    def _check_transfer(
        self, src_tp, dst_tp, custom_pool, batch_size, fail_draft=False, pure_mla=False
    ):
        page_size, tokens, heads, head_bytes = 64, 249, 16, 4
        src_width, dst_width = (
            max(1, heads // src_tp) * head_bytes,
            max(1, heads // dst_tp) * head_bytes,
        )
        src_pages = np.array([1, 3, 4, 7], dtype=np.int32)
        logical = np.arange(tokens)
        src_rows = src_pages[logical // page_size] * page_size + logical % page_size
        expected = (
            np.arange(tokens * heads * head_bytes, dtype=np.int64)
            .reshape(tokens, heads, head_bytes)
            .astype(np.uint8)
        )
        for dst_rank in range(dst_tp):
            dst_buffers = {
                base: np.zeros(16384 * max(8, dst_width), dtype=np.uint8)
                for base in (1000000, 2000000, 3000000, 4000000)
            }
            source_ranks = (
                range(dst_rank * src_tp // dst_tp, (dst_rank + 1) * src_tp // dst_tp)
                if src_tp >= dst_tp
                else [dst_rank * src_tp // dst_tp]
            )
            for src_rank in source_ranks:
                src_head_start = (src_rank // max(1, src_tp // heads)) * max(
                    1, heads // src_tp
                )
                source = np.zeros(1024 * src_width, dtype=np.uint8)
                source.reshape(-1, src_width)[src_rows] = expected[
                    :, src_head_start : src_head_start + max(1, heads // src_tp)
                ].reshape(tokens, src_width)
                target = np.zeros(1024 * 8, dtype=np.uint8)
                target.reshape(-1, 8)[src_rows] = (
                    np.arange(tokens * 8).reshape(tokens, 8).astype(np.uint8)
                )
                src_buffers = {10000: target, 100000: source, 200000: source}

                failed_batches = []

                def transfer(
                    session, blocks, src_buffers=src_buffers, dst_buffers=dst_buffers
                ):
                    draft_blocks = [block for block in blocks if block[1] >= 3000000]
                    if fail_draft and draft_blocks:
                        failed_batches.append(draft_blocks)
                        return 17
                    if batch_size and src_width != dst_width:
                        self.assertLessEqual(
                            len(draft_blocks), batch_size * (1 if custom_pool else 2)
                        )
                    for src, dst, size in blocks:
                        src_base = max(base for base in src_buffers if base <= src)
                        dst_base = max(base for base in dst_buffers if base <= dst)
                        dst_buffers[dst_base][
                            dst - dst_base : dst - dst_base + size
                        ] = src_buffers[src_base][
                            src - src_base : src - src_base + size
                        ]
                    return 0

                manager = MooncakeKVManager.__new__(MooncakeKVManager)
                manager.__dict__.update(
                    is_mla_backend=pure_mla,
                    kv_args=SimpleNamespace(
                        page_size=page_size,
                        kv_layer_ids=[47, 93, 93],
                        kv_data_ptrs=[10000, 100000, 200000],
                        num_draft_entries=2,
                        engine_rank=src_rank + 2 * src_tp,
                    ),
                    attn_tp_size=src_tp,
                    max_transfer_batch_indices=batch_size,
                    enable_custom_mem_pool=custom_pool,
                    _await_transfer_futures=lambda futures: max(
                        f.result() for f in futures
                    ),
                )
                attach_mooncake_transport(
                    manager,
                    engine_writes(transfer),
                    kv=[10000, 100000, 200000],
                    peer_kv=[1000000, 2000000, 3000000, 4000000],
                )
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    result = MooncakeKVManager.send_kvcache_dcp(
                        manager,
                        "session",
                        src_pages,
                        [1000000, 2000000, 3000000, 4000000],
                        np.array([2], dtype=np.int32),
                        dcp_token_item_lens=[8, src_width, src_width],
                        dst_dcp_size=dst_tp,
                        dst_dcp_rank=dst_rank,
                        src_page_offset=0,
                        decode_prefix_len=0,
                        num_kv_tokens=tokens,
                        executor=executor,
                        dst_layer_ids=[3, 47, 93, 93],
                        dst_kv_item_lens=[
                            page_size * 8,
                            page_size * 8,
                            page_size * dst_tp * dst_width,
                            page_size * dst_tp * dst_width,
                        ],
                        dst_tp_rank=dst_rank,
                        dst_attn_tp_size=dst_tp,
                    )
                if fail_draft:
                    self.assertEqual(result, -1)
                    self.assertEqual(len(failed_batches), 1)
                    return
                self.assertEqual(result, 0)
            dst_head_start = (dst_rank // max(1, dst_tp // heads)) * max(
                1, heads // dst_tp
            )
            for base in (3000000, 4000000):
                actual = dst_buffers[base].reshape(-1, dst_width)[
                    2 * page_size * dst_tp + logical
                ]
                np.testing.assert_array_equal(
                    actual,
                    expected[
                        :,
                        dst_head_start : dst_head_start + max(1, heads // dst_tp),
                    ].reshape(tokens, dst_width),
                )
            owned = np.arange(dst_rank, tokens, dst_tp)
            actual_target = dst_buffers[2000000].reshape(-1, 8)[
                2 * page_size + owned // dst_tp
            ]
            np.testing.assert_array_equal(
                actual_target,
                np.arange(tokens * 8).reshape(tokens, 8).astype(np.uint8)[owned],
            )
            self.assertFalse(dst_buffers[1000000].any())


class TestDcpCollapsedDraftPack(CustomTestCase):
    def test_collapsed_draft_is_packed_with_the_target_rows(self):
        """A DCP-collapsed draft must reach the decode in page runs, not one block per token."""
        page_size, dcp, tokens, width = 4, 2, 8, 8
        src_pages = np.array([1, 3], dtype=np.int32)
        draft = np.arange(16 * width, dtype=np.uint8)
        buffers = {
            10000: np.zeros(16 * width, dtype=np.uint8),
            20000: draft,
            500000: np.zeros(4 * tokens * width, dtype=np.uint8),
            1000000: np.zeros(16 * width, dtype=np.uint8),
            2000000: np.zeros(16 * width, dtype=np.uint8),
        }

        def view(addr, size):
            base = max(b for b in buffers if b <= addr)
            return buffers[base][addr - base : addr - base + size]

        def pack(
            *, kv_data_ptrs, src_token_indices, token_item_lens, pack_offset_bytes, **_
        ):
            ptrs = []
            addr = 500000 + pack_offset_bytes
            for ptr, item_len in zip(kv_data_ptrs, token_item_lens):
                ptrs.append(addr)
                for row in src_token_indices:
                    view(addr, item_len)[:] = view(ptr + int(row) * item_len, item_len)
                    addr += item_len
            return ptrs, np.arange(src_token_indices.size, dtype=np.int64)

        draft_blocks = []

        def transfer(session, blocks):
            draft_blocks.extend(block for block in blocks if block[1] >= 2000000)
            for src, dst, size in blocks:
                view(dst, size)[:] = view(src, size)
            return 0

        manager = MooncakeKVManager.__new__(MooncakeKVManager)
        manager.__dict__.update(
            is_mla_backend=True,
            kv_args=SimpleNamespace(
                page_size=page_size,
                kv_layer_ids=[],
                kv_data_ptrs=[10000, 20000],
                num_draft_entries=1,
                engine_rank=0,
            ),
            attn_tp_size=1,
            max_transfer_batch_indices=0,
            enable_custom_mem_pool=False,
            get_mla_kv_ptrs_with_pp=lambda src, dst, *_: (src, dst, len(src)),
        )
        # The pack buffer is registered as staging at 500000.
        attach_mooncake_transport(
            manager,
            engine_writes(transfer),
            kv=[10000, 20000],
            staging=[500000],
            peer_kv=[1000000, 2000000],
        )
        with (
            patch(
                "sglang.srt.disaggregation.common.dcp_pack.try_pack_dcp_src",
                side_effect=lambda **kwargs: pack(**{"pack_offset_bytes": 0, **kwargs}),
            ),
            concurrent.futures.ThreadPoolExecutor() as executor,
        ):
            result = MooncakeKVManager.send_kvcache_dcp(
                manager,
                "session",
                src_pages,
                [1000000, 2000000],
                np.array([2], dtype=np.int32),
                dcp_token_item_lens=[width, width],
                dst_dcp_size=dcp,
                dst_dcp_rank=1,
                src_page_offset=0,
                decode_prefix_len=0,
                num_kv_tokens=tokens,
                executor=executor,
                dst_layer_ids=[],
                pack_buffer=SimpleNamespace(get_ptr=lambda: 500000),
                draft_rows_collapsed=True,
            )
        self.assertEqual(result, 0)
        owned = np.arange(1, tokens, dcp)
        src_rows = src_pages[owned // page_size] * page_size + owned % page_size
        np.testing.assert_array_equal(
            buffers[2000000].reshape(-1, width)[
                2 * page_size : 2 * page_size + owned.size
            ],
            draft.reshape(-1, width)[src_rows],
        )
        self.assertEqual(len(draft_blocks), 1)


class TestDcpDsaIndexKTransfer(unittest.TestCase):
    def test_moves_keys_and_scales_to_owner_rows(self):
        page_size, value_bytes, scale_bytes, dcp = 64, 8, 4, 8
        page_bytes = page_size * (value_bytes + scale_bytes)
        tokens = 300
        src_pages = np.array([1, 3, 4, 7, 9], dtype=np.int32)
        logical = np.arange(tokens)
        src_rows = src_pages[logical // page_size] * page_size + logical % page_size
        keys = (np.arange(tokens * value_bytes) % 251).astype(np.uint8)
        keys = keys.reshape(tokens, value_bytes)
        scales = (np.arange(tokens * scale_bytes) % 241 + 1).astype(np.uint8)
        scales = scales.reshape(tokens, scale_bytes)

        def write(buf, rows, k, sc):
            pages = buf.reshape(-1, page_bytes)
            for row, key, scale in zip(rows, k, sc):
                page, off = divmod(int(row), page_size)
                pages[page, off * value_bytes : (off + 1) * value_bytes] = key
                start = page_size * value_bytes + off * scale_bytes
                pages[page, start : start + scale_bytes] = scale

        for dst_rank in range(dcp):
            with self.subTest(dst_rank=dst_rank):
                layers = {500000: None, 600000: None}
                src_buffers = {10000: np.zeros(1024 * 8, dtype=np.uint8)}
                for base in layers:
                    src = np.zeros(16 * page_bytes, dtype=np.uint8)
                    write(src, src_rows, keys, scales)
                    src_buffers[base] = src
                dst_buffers = {
                    base: np.zeros(8 * page_bytes, dtype=np.uint8)
                    for base in (1000000, 5000000, 6000000)
                }

                def transfer(session, blocks):
                    for src, dst, size in blocks:
                        src_base = max(b for b in src_buffers if b <= src)
                        dst_base = max(b for b in dst_buffers if b <= dst)
                        dst_buffers[dst_base][
                            dst - dst_base : dst - dst_base + size
                        ] = src_buffers[src_base][
                            src - src_base : src - src_base + size
                        ]
                    return 0

                manager = MooncakeKVManager.__new__(MooncakeKVManager)
                manager.__dict__.update(
                    is_mla_backend=False,
                    kv_args=SimpleNamespace(
                        page_size=page_size,
                        kv_layer_ids=[],
                        kv_data_ptrs=[10000],
                        num_draft_entries=0,
                        engine_rank=0,
                        dsa_index_k_token_bytes=(value_bytes, scale_bytes),
                        state_types=[StateType.DSA],
                        state_data_ptrs=[[500000, 600000]],
                        state_item_lens=[[page_bytes, page_bytes]],
                    ),
                    attn_tp_size=8,
                    max_transfer_batch_indices=0,
                    enable_custom_mem_pool=False,
                    get_mla_kv_ptrs_with_pp=lambda src, dst, *_: (src, dst, len(src)),
                )
                attach_mooncake_transport(
                    manager,
                    engine_writes(transfer),
                    kv=[10000],
                    state=[[500000, 600000]],
                    peer_kv=[1000000],
                    peer_state=[[5000000, 6000000]],
                )
                index_k = manager.dsa_index_k_dcp_entries(
                    SimpleNamespace(
                        mooncake_session_id="session",
                        dst_state_data_ptrs=[[5000000, 6000000]],
                        dst_state_item_lens=[[page_bytes, page_bytes]],
                    )
                )
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    result = MooncakeKVManager.send_kvcache_dcp(
                        manager,
                        "session",
                        src_pages,
                        [1000000],
                        np.array([2], dtype=np.int32),
                        dcp_token_item_lens=[8],
                        dst_dcp_size=dcp,
                        dst_dcp_rank=dst_rank,
                        src_page_offset=0,
                        decode_prefix_len=0,
                        num_kv_tokens=tokens,
                        executor=executor,
                        dst_layer_ids=[],
                        dsa_index_k=index_k,
                    )
                self.assertEqual(result, 0)
                owned = np.arange(dst_rank, tokens, dcp)
                expected = np.zeros(8 * page_bytes, dtype=np.uint8)
                write(
                    expected, 2 * page_size + owned // dcp, keys[owned], scales[owned]
                )
                for base in (5000000, 6000000):
                    np.testing.assert_array_equal(dst_buffers[base], expected)


class TestDcpVectorizedDescriptors(CustomTestCase):
    def test_units_match_python_groups_on_random_layouts(self):
        rng = np.random.default_rng(7)
        for n in (0, 1, 2, 63, 64, 65, 1000):
            for _ in range(5):
                # Runs of random length with random jumps, as page-mapped rows are.
                src = np.cumsum(rng.choice([1, 1, 1, 5, -40], size=n)) + 10**6
                dst = np.cumsum(rng.choice([1, 1, 1, 1, 9], size=n)) + 10**5
                with self.subTest(n=n):
                    expected = group_units(*group_concurrent_contiguous(src, dst))
                    actual = contiguous_units(src, dst)
                    np.testing.assert_array_equal(actual, expected)
                    self.assertEqual(actual.dtype, np.dtype(np.uint64))
                    if n == 0:
                        self.assertEqual(actual.shape, (0, 3))
        with self.assertRaisesRegex(ValueError, "equal-length"):
            contiguous_units(np.arange(3), np.arange(4))


class TestDcpPackLifetime(CustomTestCase):
    def test_failed_transfer_drains_before_pack_buffer_reuse(self):
        """A failed layer must not release the pack buffer while another transfer reads it."""
        manager = TestMooncakeTransferBatching._make_manager(
            enable_custom_mem_pool=True
        )
        manager.kv_args = SimpleNamespace(
            page_size=1, kv_layer_ids=[], kv_data_ptrs=[1000, 2000], num_draft_entries=0
        )
        source = np.array([11], dtype=np.uint8)
        observed = []
        running, release = Event(), Event()

        def transfer(session, blocks):
            if blocks[0][0] == 1000:
                self.assertTrue(running.wait(10))
                return 17
            running.set()
            self.assertTrue(release.wait(10))
            observed.append(int(source[0]))
            return 0

        def send(executor):
            result = MooncakeKVManager.send_kvcache_dcp(
                manager,
                "session",
                np.array([0, 1], dtype=np.int32),
                [5000, 6000],
                np.array([0], dtype=np.int32),
                dcp_token_item_lens=[1, 1],
                dst_dcp_size=2,
                dst_dcp_rank=0,
                src_page_offset=0,
                decode_prefix_len=0,
                num_kv_tokens=2,
                executor=executor,
                dst_layer_ids=[],
                pack_buffer=SimpleNamespace(get_ptr=lambda: 1000),
            )
            source[0] = 22
            return result

        # try_pack_dcp_src is patched to pack at 1000 and 2000, inside the
        # pack buffer registered at 1000.
        attach_mooncake_transport(
            manager,
            engine_writes(transfer),
            kv=[1000, 2000],
            staging=[1000],
            peer_kv=[5000, 6000],
        )
        with (
            patch(
                "sglang.srt.disaggregation.common.dcp_pack.try_pack_dcp_src",
                return_value=([1000, 2000], np.array([0], dtype=np.int64)),
            ),
            concurrent.futures.ThreadPoolExecutor(max_workers=2) as transfers,
            concurrent.futures.ThreadPoolExecutor(max_workers=1) as worker,
        ):
            future = worker.submit(send, transfers)
            try:
                self.assertTrue(running.wait(10))
                with self.assertRaises(concurrent.futures.TimeoutError):
                    future.result(timeout=1)
            finally:
                release.set()
            self.assertEqual(future.result(timeout=10), -1)
        self.assertEqual(observed, [11])


class TestMooncakeEarlySend(CustomTestCase):
    def test_sender_queues_event_once_without_waiting_on_scheduler(self):
        for last in (False, True):
            with self.subTest(last=last):
                ready = MagicMock()
                manager = MagicMock()
                sender = object.__new__(MooncakeKVSender)
                vars(sender).update(
                    kv_mgr=manager,
                    bootstrap_room=1,
                    aux_index=0,
                    trace_ctx=MagicMock(),
                    conclude_state=None,
                    _transfer_start_time=None,
                    _next_send_wait_event=ready,
                    _prepare_send_indices=lambda ids, state: (
                        ids,
                        slice(0, 1),
                        last,
                        False,
                    ),
                    _record_transfer_indices=MagicMock(),
                )
                indices_ready = MagicMock()
                sender.send([0], indices_event=indices_ready)
                kwargs = manager.add_transfer_request.call_args.kwargs
                self.assertIs(kwargs["wait_event"], ready)
                self.assertIs(kwargs["indices_event"], indices_ready)
                ready.synchronize.assert_not_called()
                indices_ready.synchronize.assert_not_called()
                sender.send([1])
                kwargs = manager.add_transfer_request.call_args.kwargs
                self.assertIsNone(kwargs["wait_event"])
                self.assertIsNone(kwargs["indices_event"])

    @staticmethod
    def _worker(event, rooms=(1,)):
        chunk = TransferKVChunk(
            rooms[0], [0], slice(0, 1), False, None, None, wait_event=event
        )
        queue = SimpleQueue()
        queue.put(chunk)
        queue.put(None)
        peer = SimpleNamespace(
            is_dummy=False,
            endpoint="127.0.0.1",
            dst_port=80,
            mooncake_session_id="peer",
            dst_device_kv_indices=None,
            dst_kv_indices=[10],
        )
        registration = SimpleNamespace(
            requires_dcp_relayout=False,
            dst_kv_ptrs=[1000],
            dst_kv_layer_ids=[0],
            dst_kv_item_len=16,
            dst_attn_tp_size=1,
            dst_aux_ptrs=[2000],
            dst_aux_item_lens=[16],
            num_draft_entries=None,
        )
        session_lock = Lock()
        manager = SimpleNamespace(
            enable_trace=False,
            enable_staging=False,
            enable_deferred_decode_kv_release=True,
            _staging_outstanding=defaultdict(int),
            request_status={room: KVPoll.WaitingForInput for room in rooms},
            transfer_infos={room: {"peer": peer} for room in rooms},
            _prefill_unique_rank=lambda: 0,
            session_lock=session_lock,
            sends_in_flight={},
            stalled_send_done=Condition(session_lock),
            failed_sessions=set(),
            # Read under session_lock alongside failed_sessions on every
            # non-dummy req, and invoked by the worker's except path.
            state_layout_rejections={},
            failed_session_probes={},
            session_failures=defaultdict(int),
            conclude_failure=MagicMock(),
            _poison_unsettled_send=MagicMock(),
            poison_deferred_ack_room=MagicMock(),
            decode_kv_args_table={"peer": registration},
            _get_dsa_cache_transfer_skip_flags=lambda reg: (False, False),
            kv_args=SimpleNamespace(kv_data_ptrs=[1]),
            is_mla_backend=True,
            send_kvcache=MagicMock(return_value=0),
            _maybe_ack_drained_abort=MagicMock(),
            validate_aux_buffers=MagicMock(),
            bootstrap_port=8998,
            note_send_finished=MagicMock(),
        )
        manager.check_status = lambda room: manager.request_status[room]
        for name in ("_add_staging_outstanding", "_pop_staging_outstanding"):
            setattr(manager, name, partial(getattr(MooncakeKVManager, name), manager))
        return manager, queue

    def test_worker_waits_before_reading_kv(self):
        ready = MagicMock()
        manager, queue = self._worker(ready)

        def transfer(*args, **kwargs):
            ready.synchronize.assert_called_once_with()
            return 0

        manager.send_kvcache.side_effect = transfer
        MooncakeKVManager.transfer_worker(manager, queue, MagicMock())
        manager.send_kvcache.assert_called_once()

    def test_worker_sends_indices_after_copy_completes(self):
        manager, queue = self._worker(None)
        chunk = queue.get_nowait()
        host_indices = torch.full((1,), -1, dtype=torch.int32)
        chunk.prefill_kv_indices = host_indices
        chunk.indices_event = MagicMock()
        chunk.indices_event.synchronize.side_effect = lambda: host_indices.fill_(7)
        queue.get_nowait()  # Replace the stop sentinel after the updated chunk.
        queue.put(chunk)
        queue.put(None)
        sent_indices = []

        def transfer(session, indices, *args, **kwargs):
            self.assertIsInstance(indices, np.ndarray)
            sent_indices.extend(indices.tolist())
            return 0

        manager.send_kvcache.side_effect = transfer
        MooncakeKVManager.transfer_worker(manager, queue, MagicMock())

        self.assertEqual(sent_indices, [7])

    def test_abort_during_wait_prevents_transfer_and_releases_ack(self):
        ready = MagicMock()
        manager, queue = self._worker(ready)
        ready.synchronize.side_effect = lambda: manager.request_status.update(
            {1: KVPoll.Failed}
        )
        MooncakeKVManager.transfer_worker(manager, queue, MagicMock())
        ready.synchronize.assert_called_once_with()
        manager.send_kvcache.assert_not_called()
        manager._maybe_ack_drained_abort.assert_called_once_with(1)
        self.assertNotIn(1, manager._staging_outstanding)

    def test_failed_room_skips_wait(self):
        ready = MagicMock()
        manager, queue = self._worker(ready)
        manager.request_status[1] = KVPoll.Failed
        MooncakeKVManager.transfer_worker(manager, queue, MagicMock())
        ready.synchronize.assert_not_called()
        manager.send_kvcache.assert_not_called()
        manager._maybe_ack_drained_abort.assert_called_once_with(1)
        self.assertNotIn(1, manager._staging_outstanding)

    def test_worker_waits_before_the_staging_gather(self):
        """The staged path gathers the pages into the staging buffer before the
        RDMA post, so a wait covering only the post ships partially written KV."""
        order = []
        manager, queue = self._worker(
            SimpleNamespace(synchronize=lambda: order.append("wait"))
        )
        manager.enable_staging = True

        def stop_at_strategy(_staging_buffer):
            order.append("gather")
            raise SystemExit

        manager._try_create_staging_strategy = stop_at_strategy
        with self.assertRaises(SystemExit):
            MooncakeKVManager.transfer_worker(
                manager, queue, MagicMock(), staging_buffer=object()
            )
        self.assertEqual(order, ["wait", "gather"])


class _CountingQueue(FastQueue):
    def __init__(self):
        super().__init__()
        self.gets = 0

    def get(self):
        self.gets += 1
        return super().get()


class _Clock:
    """time.perf_counter() under test control; time.monotonic() stays real."""

    def __init__(self):
        self.now = 1000.0
        self.monotonic = time.monotonic

    def perf_counter(self):
        return self.now


class TestMooncakeStalledSession(CustomTestCase):
    """A send stuck on a dead decode holds one worker: the other workers
    re-queue that session's chunks instead of blocking on it as well. Send
    deadlines read a test clock, so a send stalls only when a test moves it."""

    def setUp(self):
        self.clock = _Clock()
        # The deadlines below assume the default 50 ms floor.
        for name, value in (("time", self.clock), ("_STALLED_SEND_MIN_S", 0.05)):
            patcher = patch(f"sglang.srt.disaggregation.mooncake.conn.{name}", value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _harness(self, behaviours):
        """Workers whose send to a session runs behaviours[session](index)."""
        manager, _ = TestMooncakeEarlySend._worker(None)
        manager.request_status.clear()
        manager.transfer_infos.clear()
        self.registration = manager.decode_kv_args_table.pop("peer")
        self.registration.dst_tp_rank = 0
        self.sends = []
        self.active = defaultdict(int)
        self.peak = defaultdict(int)
        lock = Lock()

        def send_kvcache(session, indices, *args, **kwargs):
            with lock:
                self.sends.append((session, indices[0]))
                self.active[session] += 1
                self.peak[session] = max(self.peak[session], self.active[session])
            try:
                return behaviours[session](indices[0])
            finally:
                with lock:
                    self.active[session] -= 1

        def conclude(*, bootstrap_room, status=KVPoll.Failed, **_):
            manager.request_status[bootstrap_room] = status

        vars(manager).update(
            send_kvcache=send_kvcache,
            send_aux=lambda req, *args: self.sends.append(("aux", req.room)) or 0,
            conclude_failure=conclude,
            conclude_transfer=conclude,
            kv_shard_state_peer_only=False,
            _is_aux_writer=lambda **kwargs: True,
            req_to_decode_prefix_len={},
        )
        return manager

    def _room(self, manager, room, sessions, chunks=1, sizes=None):
        """Register a room bound for sessions (one or a tuple); return its
        chunks (one KV index each, or sizes[i] indices), the last with aux."""
        sessions = (sessions,) if isinstance(sessions, str) else sessions
        sizes = sizes or [1] * chunks
        starts = np.cumsum([0, *sizes]).tolist()
        manager.request_status[room] = KVPoll.WaitingForInput
        manager.transfer_infos[room] = {}
        for session in sessions:
            manager.decode_kv_args_table[session] = self.registration
            manager.transfer_infos[room][session] = SimpleNamespace(
                is_dummy=False,
                endpoint="127.0.0.1",
                dst_port=80,
                mooncake_session_id=session,
                dst_device_kv_indices=None,
                dst_kv_indices=list(range(starts[-1])),
                room=room,
                required_dst_info_num=len(sessions),
            )
        last = len(sizes) - 1
        return [
            TransferKVChunk(
                room,
                [room * 100 + i] * size,
                slice(starts[i], starts[i] + size),
                i == last,
                0 if i == last else None,
                None,
            )
            for i, size in enumerate(sizes)
        ]

    def _start(self, manager, index, chunks):
        queue = _CountingQueue()
        for chunk in chunks:
            queue.put(chunk)
        thread = Thread(
            target=MooncakeKVManager.transfer_worker,
            args=(manager, queue, MagicMock(), None, index),
            daemon=True,
        )
        thread.start()

        def stop():
            queue.put(None)
            thread.join(timeout=10)

        self.addCleanup(stop)
        return queue

    @staticmethod
    def _wait(predicate, timeout=10.0):
        deadline = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() > deadline:
                return False
            time.sleep(0.005)
        return True

    def _stall_worker_zero(self, manager, session, release):
        """Run worker 0 into a send to session that the test holds until
        release, and move the clock past its deadline."""
        self._start(manager, 0, self._room(manager, 10, session))
        self.addCleanup(release.set)
        self.assertTrue(self._wait(lambda: self.active[session] == 1))
        self.clock.now += 1

    def _assert_deferred(self, queue, index):
        """The worker re-queues its one chunk (twice) instead of sending it."""
        self.assertTrue(self._wait(lambda: queue.gets >= 3))
        self.assertNotIn(index, [send[1] for send in self.sends])

    def test_dead_session_holds_one_worker(self):
        release = Event()

        def dead(index):
            release.wait(10)
            return -1

        manager = self._harness({"dead": dead, "live": lambda index: 0})
        self._stall_worker_zero(manager, "dead", release)
        held_at = time.monotonic()
        live, queues = [], []
        for i in (1, 2, 3):
            live += [20 + i, 30 + i]
            queues.append(
                self._start(
                    manager,
                    i,
                    self._room(manager, 10 + i, "dead")
                    + self._room(manager, 20 + i, "live")
                    + self._room(manager, 30 + i, "live"),
                )
            )
        status = manager.request_status
        # The live rooms finish while the dead send still holds worker 0.
        self.assertTrue(
            self._wait(lambda: all(status[r] == KVPoll.Success for r in live))
        )
        time.sleep(0.3)
        held = time.monotonic() - held_at
        release.set()
        self.assertTrue(
            self._wait(lambda: all(status[10 + i] == KVPoll.Failed for i in range(4)))
        )
        self.assertEqual(self.peak["dead"], 1)
        self.assertEqual([s for s in self.sends if s[0] == "dead"], [("dead", 1000)])
        self.assertTrue(self._wait(lambda: not manager._staging_outstanding))
        # Waiting out the stall polls the deferred chunk, it does not spin.
        for queue in queues:
            self.assertLess(queue.gets, 2 * held / 0.05 + 10)

    def test_slow_session_sends_deferred_chunks_in_order(self):
        release, waiting, go = Event(), Event(), Event()
        ended = []

        def end_stall(index):
            # Ends the stall while room 11's later chunks are queued ahead
            # of its deferred first chunk.
            release.set()
            ended.append(self._wait(lambda: 0 not in manager.sends_in_flight))
            return 0

        manager = self._harness(
            {
                "slow": lambda index: int(index == 1000 and not release.wait(10)),
                "fast": end_stall,
            }
        )

        class Paused(Condition):
            def wait(self, timeout=None):
                waiting.set()
                go.wait(10)
                return super().wait(0)

        manager.stalled_send_done = Paused(manager.session_lock)
        self._stall_worker_zero(manager, "slow", release)
        first, *rest = self._room(manager, 11, "slow", chunks=3)
        queue = self._start(manager, 1, [first])
        # The worker holds the deferred first chunk while it waits.
        self.assertTrue(waiting.wait(10))
        queue.put(rest[0])
        queue.put(self._room(manager, 12, "fast")[0])
        queue.put(rest[1])
        go.set()
        self.assertTrue(
            self._wait(lambda: manager.request_status[11] == KVPoll.Success)
        )
        self.assertEqual(ended, [True])
        self.assertEqual(manager.request_status[10], KVPoll.Success)
        self.assertEqual(
            [s for s in self.sends if s[1] in (11, 1100, 1101, 1102)],
            [("slow", 1100), ("slow", 1101), ("slow", 1102), ("aux", 11)],
        )
        self.assertTrue(self._wait(lambda: not manager._staging_outstanding))

    def test_abort_while_deferred_drops_the_chunk(self):
        release = Event()
        manager = self._harness(
            {"slow": lambda index: int(index == 1000 and not release.wait(10))}
        )
        self._stall_worker_zero(manager, "slow", release)
        queue = self._start(
            manager,
            1,
            self._room(manager, 11, "slow") + self._room(manager, 13, "slow"),
        )
        self.assertTrue(self._wait(lambda: queue.gets >= 5))
        self.assertEqual(manager._staging_outstanding[11], 1)
        manager.request_status[11] = KVPoll.Failed
        self.assertTrue(self._wait(lambda: 11 not in manager._staging_outstanding))
        manager._maybe_ack_drained_abort.assert_any_call(11)
        # Room 13's chunk, deferred alone now, still waits out each poll.
        gets = queue.gets
        time.sleep(0.3)
        self.assertLess(queue.gets - gets, 0.3 / 0.05 * 2 + 5)
        release.set()
        # The worker goes on serving the session once the stall ends, and
        # room 11 opened again is not held behind its dropped chunk.
        (reopened,) = self._room(manager, 11, "slow")
        reopened.prefill_kv_indices = [1150]
        queue.put(reopened)
        status = manager.request_status
        self.assertTrue(self._wait(lambda: status[11] == status[13] == KVPoll.Success))
        self.assertNotIn(1100, [s[1] for s in self.sends])
        self.assertIn(("slow", 1150), self.sends)

    def _hold_after(self, durations, sizes=None, invalid=0):
        """Worker 0 sends room 10's chunks to session "s": chunk i moves the
        clock by durations[i], and the chunk after them is held, behind
        `invalid` rooms whose decode fails the aux-buffer check. Returns the
        manager and the held send's release once that send starts."""
        release = Event()

        def send(index):
            if index // 100 != 10:
                return 0
            if index - 1000 < len(durations):
                self.clock.now += durations[index - 1000]
                return 0
            return int(not release.wait(10))

        manager = self._harness({"s": send})
        *sent, last = self._room(manager, 10, "s", len(durations) + 1, sizes)
        bad = [self._room(manager, 20 + i, "bad")[0] for i in range(invalid)]
        manager.decode_kv_args_table["bad"] = SimpleNamespace(
            **{**vars(self.registration), "dst_aux_item_lens": None}
        )

        def validate(ptrs, item_lens):
            if item_lens is None:
                raise ValueError("aux buffer layout mismatch")

        manager.validate_aux_buffers = validate
        self._start(manager, 0, sent + bad + [last])
        self.addCleanup(release.set)
        held = 1000 + len(durations)
        self.assertTrue(self._wait(lambda: ("s", held) in self.sends))
        return manager, release

    def _check_deadline(self, manager, release, sends_at, defers_at):
        """Worker 1 sends to "s" sends_at seconds into the held send, and
        worker 2 defers its chunk defers_at seconds into it."""
        start = self.clock.now
        self.clock.now = start + sends_at
        self._start(manager, 1, self._room(manager, 11, "s"))
        self.assertTrue(self._wait(lambda: ("s", 1100) in self.sends))
        self.clock.now = start + defers_at
        queue = self._start(manager, 2, self._room(manager, 12, "s"))
        self._assert_deferred(queue, 1200)
        release.set()
        self.assertTrue(
            self._wait(lambda: manager.request_status[12] == KVPoll.Success)
        )

    def test_deadline_follows_the_workers_send_times(self):
        """Sends as slow as the worker's earlier ones are not taken for
        stalls; sends a few times slower are."""
        # The first 150 ms send is clipped at the 50 ms floor; with the second
        # the held send's deadline is 410 ms.
        manager, release = self._hold_after([0.15, 0.15])
        self._check_deadline(manager, release, sends_at=0.3, defers_at=0.5)

    def test_failed_validation_is_not_sampled(self):
        """Sends that fail the aux-buffer check before any transfer leave
        the deadline of the test above as it was."""
        # Sampled as 0 s sends, these three would cut the 410 ms to 139 ms.
        manager, release = self._hold_after([0.15, 0.15], invalid=3)
        status = manager.request_status
        self.assertTrue(all(status[20 + i] == KVPoll.Failed for i in range(3)))
        self._check_deadline(manager, release, sends_at=0.3, defers_at=0.5)

    def test_deadline_scales_with_the_chunk_size(self):
        """A healthy send of a chunk 8x larger than the worker's earlier ones
        is not taken for a stall."""
        # 60 ms per 4-index chunk gives the 32-index chunk a 1.77 s deadline,
        # where a per-send deadline would be 220 ms.
        manager, release = self._hold_after([0.06, 0.06], sizes=[4, 4, 32])
        self._check_deadline(manager, release, sends_at=0.3, defers_at=2.0)

    def test_deadline_weights_chunks_by_their_size(self):
        """Per-send costs on small chunks do not inflate the deadline of a
        large one: the time per KV index is a ratio of means."""
        sizes = [32] * 9 + [8192, 8192]
        # Sends cost 10 ms + 0.1 ms per index: the held 8192-index send's
        # deadline is 3.5 s, where a mean of per-send ratios gives 12.5 s.
        manager, release = self._hold_after(
            [0.01 + 1e-4 * n for n in sizes[:-1]], sizes=sizes
        )
        self._check_deadline(manager, release, sends_at=2.0, defers_at=6.0)

    def test_a_recovered_stall_moves_the_deadline_little(self):
        """A send that ends long past its deadline is sampled at the deadline."""
        # Clipped at 50 ms, the 10 s send leaves a 124 ms deadline (21 s if
        # it were not clipped).
        manager, release = self._hold_after([0.01, 10.0])
        self._check_deadline(manager, release, sends_at=0.1, defers_at=1.0)

    def test_guard_deadline_follows_its_samples(self):
        """The deadline a worker gives its next send of 4 KV indices, after
        the sends of each row: (KV indices moved, seconds) each."""
        rows = [
            # Floor: no sample yet.
            ("first", [], 0.05),
            # 4 x 10 ms per index x 4 indices.
            ("normal", [(4, 0.04), (4, 0.04)], 0.16),
            # The 10 s send is sampled at its 160 ms deadline, not at 10 s
            # (that would give 21.1 s).
            ("slow", [(4, 0.04), (4, 10.0)], 0.4126),
            # Aux / state only, or failed before any transfer: not a sample.
            ("no KV", [(4, 0.04), (0, 0.04)], 0.16),
        ]
        for case, sends, expected in rows:
            with self.subTest(case):
                lock = Lock()
                manager = SimpleNamespace(
                    session_lock=lock,
                    stalled_send_done=Condition(lock),
                    sends_in_flight={},
                    failed_sessions=set(),
                )
                guard = _StalledSendGuard(manager, 0)
                for n, seconds in sends:
                    with lock:
                        guard.begin("s", self.clock.now, 4)
                    guard.n = n
                    self.clock.now += seconds
                    guard.end(sample=True)
                with lock:
                    guard.begin("s", self.clock.now, 4)
                deadline = manager.sends_in_flight[0][1] - self.clock.now
                self.assertAlmostEqual(deadline, expected, places=4)

    def test_aux_only_chunk_is_not_sampled(self):
        """An empty chunk sends aux / state only: no per-index sample, even
        as the worker's first send."""
        manager = self._harness({"live": lambda index: 0})
        self._start(
            manager,
            0,
            self._room(manager, 10, "live", sizes=[0])
            + self._room(manager, 11, "live"),
        )
        status = manager.request_status
        self.assertTrue(self._wait(lambda: status[10] == status[11] == KVPoll.Success))
        self.assertIn(("aux", 10), self.sends)

    def test_stall_end_wakes_the_waiting_worker(self):
        release, waiting = Event(), Event()
        manager = self._harness(
            {"slow": lambda index: int(index == 1000 and not release.wait(10))}
        )

        class Waiting(Condition):
            def wait(self, timeout=None):
                waiting.set()
                return super().wait(timeout)

        manager.stalled_send_done = Waiting(manager.session_lock)
        patcher = patch(
            "sglang.srt.disaggregation.mooncake.conn._STALLED_SEND_POLL_S", 10
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self._stall_worker_zero(manager, "slow", release)
        self._start(manager, 1, self._room(manager, 11, "slow"))
        self.assertTrue(waiting.wait(10))
        release.set()
        # Well under the 10 s poll: the stalled send's end wakes worker 1.
        self.assertTrue(
            self._wait(lambda: manager.request_status[11] == KVPoll.Success, 2)
        )

    def test_failed_send_does_not_defer_a_recovered_session(self):
        def fail(index):
            self.clock.now += 1
            return -1

        behaviours = {"decode": fail}
        manager = self._harness(behaviours)
        self._start(manager, 0, self._room(manager, 10, "decode"))
        self.assertTrue(self._wait(lambda: manager.request_status[10] == KVPoll.Failed))
        # The failed-session probe reaches the decode again.
        with manager.session_lock:
            manager.failed_sessions.discard("decode")
        behaviours["decode"] = lambda index: 0
        self._start(manager, 1, self._room(manager, 11, "decode"))
        self.assertTrue(
            self._wait(lambda: manager.request_status[11] == KVPoll.Success, 2)
        )

    def test_failed_session_is_not_taken_for_stalled(self):
        """Once one of two stalled sends to a session fails, its chunks fail
        at once instead of waiting on the other send."""
        releases = {1000: Event(), 1200: Event()}

        def dead(index):
            releases[index].wait(10)
            return -1

        manager = self._harness({"dead": dead})
        self._start(manager, 0, self._room(manager, 10, "dead"))
        self._start(manager, 2, self._room(manager, 12, "dead"))
        for release in releases.values():
            self.addCleanup(release.set)
        self.assertTrue(self._wait(lambda: self.active["dead"] == 2))
        self.clock.now += 1
        releases[1000].set()
        status = manager.request_status
        self.assertTrue(self._wait(lambda: status[10] == KVPoll.Failed))
        self._start(manager, 1, self._room(manager, 11, "dead"))
        self.assertTrue(self._wait(lambda: status[11] == KVPoll.Failed, 5))
        self.assertEqual(self.active["dead"], 1)

    def test_chunk_waits_for_any_of_its_sessions(self):
        """A chunk bound for several decode ranks is re-queued when any of
        them is stalled, before it sends to the others."""
        release = Event()
        manager = self._harness(
            {
                "a": lambda index: 0,
                "b": lambda index: int(index == 1000 and not release.wait(10)),
            }
        )
        self._stall_worker_zero(manager, "b", release)
        queue = self._start(manager, 1, self._room(manager, 11, ("a", "b")))
        self._assert_deferred(queue, 1100)
        release.set()
        self.assertTrue(
            self._wait(lambda: manager.request_status[11] == KVPoll.Success)
        )
        self.assertEqual(
            [s for s in self.sends if s[1] == 1100], [("a", 1100), ("b", 1100)]
        )

    def test_chunk_with_a_failed_session_fails_without_waiting(self):
        """A chunk bound for a stalled session and a failed one fails at once
        and sends nothing to the stalled one."""
        release = Event()
        manager = self._harness(
            {
                "a": lambda index: -1,
                "b": lambda index: int(index == 1000 and not release.wait(10)),
            }
        )
        self._stall_worker_zero(manager, "b", release)
        self._start(manager, 2, self._room(manager, 12, "a"))
        status = manager.request_status
        self.assertTrue(self._wait(lambda: status[12] == KVPoll.Failed))
        self._start(manager, 1, self._room(manager, 11, ("b", "a")))
        self.assertTrue(self._wait(lambda: status[11] == KVPoll.Failed, 5))
        self.assertNotIn(("b", 1100), self.sends)

    def _router(self, manager, count=4):
        """Queue chunks as the scheduler does, onto count queues that record
        the rooms put on them (worker i serves queue i). Returns those lists,
        a function queueing one chunk and one building a room's sender."""
        routed = [[] for _ in range(count)]
        vars(manager).update(
            disaggregation_mode=DisaggregationMode.PREFILL,
            pp_rank=0,
            pp_size=1,
            deferred_bootstrap=None,
            failure_lock=Lock(),
            failure_records={},
            _send_records=None,
            _staging_ctx=None,
            _status_lock=Lock(),
            sender_trace_module=None,
            is_dummy_cp_rank=False,
            transfer_queues=[
                SimpleNamespace(put=lambda chunk, i=i: routed[i].append(chunk.room))
                for i in range(count)
            ],
        )
        manager.send_record = partial(MooncakeKVManager.send_record, manager)
        manager.note_send_enqueued = partial(
            MooncakeKVManager.note_send_enqueued, manager
        )
        manager._forget_sends = partial(MooncakeKVManager._forget_sends, manager)
        manager._hold_until_transfer_info = partial(
            MooncakeKVManager._hold_until_transfer_info, manager
        )
        manager._notify_bootstrap = partial(
            MooncakeKVManager._notify_bootstrap, manager
        )
        manager._queue_held_sends = partial(
            MooncakeKVManager._queue_held_sends, manager
        )
        manager._queue_transfer_chunk = partial(
            MooncakeKVManager._queue_transfer_chunk, manager
        )
        manager.update_status = partial(MooncakeKVManager.update_status, manager)

        def queue(chunk):
            MooncakeKVManager.add_transfer_request(
                manager,
                chunk.room,
                chunk.prefill_kv_indices,
                chunk.index_slice,
                chunk.is_last_chunk,
                chunk.prefill_aux_index,
            )

        def sender(room):
            with get_parallel().override(num_dp_ranks=1):
                return CommonKVSender(manager, "prefill:8998", room)

        return routed, queue, sender

    @staticmethod
    def _rooms_on(index, count=4):
        """Rooms (from 100 up) whose hash picks queue index of count."""
        return [room for room in range(100, 200) if _mix_room_id(room) % count == index]

    @staticmethod
    def _queue_of(routed, room):
        (index,) = {i for i, rooms in enumerate(routed) if room in rooms}
        return index

    def _routing_stall(self):
        """A harness whose worker 0 is stuck in a send past its deadline;
        routed rooms are bound for another session."""
        release = Event()
        manager = self._harness({"slow": lambda index: int(not release.wait(10))})
        routed, queue, sender = self._router(manager)
        return manager, release, routed, queue, sender

    def test_new_room_avoids_a_stuck_workers_queue(self):
        """A new room hashed to a stuck worker's queue takes another worker's;
        those rooms spread over the other queues, whose own rooms stay."""
        manager, release, routed, queue, _ = self._routing_stall()
        self._stall_worker_zero(manager, "slow", release)
        moved = self._rooms_on(0)[:6]
        kept = [self._rooms_on(i)[0] for i in (1, 2, 3)]
        for room in moved + kept:
            queue(self._room(manager, room, "live")[0])
        self.assertEqual(routed[0], [])
        for index, room in zip((1, 2, 3), kept):
            self.assertIn(room, routed[index])
            self.assertTrue(set(routed[index]) & set(moved))

    def test_rerouted_room_keeps_its_queue_after_the_stall(self):
        """A rerouted room's later chunks follow its first, after the stall
        ends too; a room started after it takes its hash again."""
        manager, release, routed, queue, _ = self._routing_stall()
        self._stall_worker_zero(manager, "slow", release)
        room, fresh = self._rooms_on(0)[:2]
        first, *rest = self._room(manager, room, "live", chunks=3)
        queue(first)
        taken = self._queue_of(routed, room)
        self.assertNotEqual(taken, 0)
        release.set()
        self.assertTrue(self._wait(lambda: 0 not in manager.sends_in_flight))
        for chunk in rest:
            queue(chunk)
        queue(self._room(manager, fresh, "live")[0])
        self.assertEqual(routed[taken], [room] * 3)
        self.assertEqual(routed[0], [fresh])

    def test_room_started_before_the_stall_keeps_its_queue(self):
        manager, release, routed, queue, _ = self._routing_stall()
        room = self._rooms_on(0)[0]
        first, second = self._room(manager, room, "live", chunks=2)
        queue(first)
        self._stall_worker_zero(manager, "slow", release)
        queue(second)
        self.assertEqual(routed[0], [room, room])

    def test_rooms_keep_their_hash_when_every_worker_is_stuck(self):
        manager, release, routed, queue, _ = self._routing_stall()
        for index in range(4):
            self._start(manager, index, self._room(manager, 10 + index, "slow"))
        self.addCleanup(release.set)
        self.assertTrue(self._wait(lambda: self.active["slow"] == 4))
        self.clock.now += 1
        rooms = [self._rooms_on(index)[0] for index in range(4)]
        for room in rooms:
            queue(self._room(manager, room, "live")[0])
        self.assertEqual(routed, [[room] for room in rooms])

    def test_held_send_avoids_a_stuck_workers_queue(self):
        """A send held while its room bootstraps is the room's first: queued
        once decode's transfer info is complete, it is rerouted as well."""
        manager, release, routed, queue, _ = self._routing_stall()
        self._stall_worker_zero(manager, "slow", release)
        room = self._rooms_on(0)[0]
        (chunk,) = self._room(manager, room, "live")
        manager.request_status[room] = KVPoll.Bootstrapping
        queue(chunk)
        self.assertEqual(routed, [[], [], [], []])
        manager.request_status[room] = KVPoll.WaitingForInput
        manager._queue_held_sends(room)
        self.assertNotEqual(self._queue_of(routed, room), 0)

    def test_room_cleanup_drops_its_queue(self):
        """The queue a room took lives on its send record, which the sender
        drops when the room ends (cleared after its last chunk, or aborted):
        the room's next lifecycle picks its queue afresh."""
        manager, release, routed, queue, sender = self._routing_stall()
        self._stall_worker_zero(manager, "slow", release)
        done, aborted = self._rooms_on(0)[:2]
        for chunk in self._room(manager, done, "live", chunks=2):
            queue(chunk)
        queue(self._room(manager, aborted, "live", chunks=2)[0])
        self.assertNotIn(done, routed[0])
        self.assertNotIn(aborted, routed[0])
        manager.request_status[done] = KVPoll.Success
        sender(done).clear()
        manager.request_status[aborted] = KVPoll.Failed
        # What abort() runs, for the paths that never clear the sender.
        sender(aborted)._retire_sends()
        self.assertEqual(manager._send_records, {})
        release.set()
        self.assertTrue(self._wait(lambda: 0 not in manager.sends_in_flight))
        for room in (done, aborted):
            queue(self._room(manager, room, "live")[0])
        self.assertEqual(routed[0], [done, aborted])


class TestMooncakeDcpPackWindows(CustomTestCase):
    def test_failed_window_fails_the_last_chunk(self):
        manager, queue = TestMooncakeEarlySend._worker(None)
        chunk = queue.get_nowait()
        queue.get_nowait()
        # Request pages 2-4 hold 10 tokens; a window holds 2 pages.
        chunk.prefill_kv_indices = np.array([7, 8, 9])
        chunk.index_slice = slice(2, 5)
        chunk.is_last_chunk = True
        chunk.num_kv_tokens = 10
        chunk.state_indices = [[3]]
        queue.put(chunk)
        queue.put(None)
        vars(manager.transfer_infos[1]["peer"]).update(
            decode_prefix_len=8, endpoint="127.0.0.1", dst_port=1
        )
        vars(manager.decode_kv_args_table["peer"]).update(
            requires_dcp_relayout=True,
            dcp_token_item_lens=[16],
            dst_dcp_size=2,
            dst_dcp_rank=0,
            dst_kv_item_lens=None,
            dst_draft_rows_dcp_collapsed=False,
            dst_tp_rank=0,
        )
        manager.kv_args.page_size = 4

        def conclude_failure(*, bootstrap_room, failure_reason):
            manager.request_status[bootstrap_room] = KVPoll.Failed

        vars(manager).update(
            _dcp_pack_buffers=None,
            _dcp_pack_max_tokens=8,
            dsa_index_k_dcp_entries=lambda info: None,
            send_kvcache_dcp=MagicMock(side_effect=[0, 1]),
            session_failures=defaultdict(int),
            _poison_unsettled_send=MagicMock(),
            conclude_failure=conclude_failure,
            req_to_decode_prefix_len={},
            send_aux=MagicMock(),
            maybe_send_extra=MagicMock(),
        )
        MooncakeKVManager.transfer_worker(manager, queue, MagicMock())

        calls = manager.send_kvcache_dcp.call_args_list
        self.assertEqual([c.args[1].tolist() for c in calls], [[7, 8], [9]])
        self.assertEqual(
            [(c.kwargs["src_page_offset"], c.kwargs["num_kv_tokens"]) for c in calls],
            [(2, 8), (4, 2)],
        )
        self.assertEqual(manager.request_status[1], KVPoll.Failed)
        manager.maybe_send_extra.assert_not_called()
        manager.send_aux.assert_not_called()


if __name__ == "__main__":
    unittest.main()
