import concurrent.futures
import ctypes
import unittest
from collections import defaultdict
from functools import partial
from queue import SimpleQueue
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from sglang.srt.disaggregation.base.conn import KVArgs, KVPoll, StateType
from sglang.srt.disaggregation.common.utils import (
    TransferKVChunk,
    contiguous_runs,
    contiguous_units,
    group_concurrent_contiguous,
)
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.mooncake.buffers import group_units
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager, MooncakeKVSender
from sglang.srt.disaggregation.transport.base import Copy, Result, Status
from sglang.srt.disaggregation.utils import setup_state_kv_args
from sglang.srt.distributed.device_communicators.kv_transfer_engine import (
    TransferIntent,
)
from sglang.srt.distributed.device_communicators.mooncake_transfer_engine import (
    MatchedRailTransferEngine,
    MooncakeTransferEngine,
)
from sglang.srt.environ import envs
from sglang.srt.mem_cache.memory_pool import MiniMaxSparseKVPool
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.mooncake_utils import attach_mooncake_transport, engine_writes
from sglang.test.test_utils import CustomTestCase

FOREGROUND = TransferIntent.FOREGROUND

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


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
            send_record=MagicMock(),
            _send_records={},
            note_send_enqueued=MagicMock(),
        )
        manager.check_status = lambda room: manager.request_status[room]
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
        side_effect=None,
        enable_custom_mem_pool=False,
        max_batch_indices=0,
        numpy_engine=False,
    ):
        # MooncakeTransport discovers the optional NumPy path with hasattr.
        # An unrestricted MagicMock would advertise methods the engine lacks.
        methods = ["batch_register", "batch_transfer_sync"]
        if envs.SGLANG_M31_PD_DESCRIPTORS.get():
            methods.extend(["supports_array_writes", "write_array_batch"])
        if numpy_engine:
            methods.append("batch_transfer_sync_np")
        engine = MagicMock(spec_set=methods)
        transfer = (
            engine.batch_transfer_sync_np if numpy_engine else engine.batch_transfer_sync
        )
        if side_effect is None:
            transfer.return_value = 0
        else:
            transfer.side_effect = side_effect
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


class TestMooncakePDDescriptors(unittest.TestCase):
    """#60098 backport with matched PP4 rails and the native binding mocked."""

    _make_manager = staticmethod(TestMooncakeTransferBatching._make_manager)
    _send = staticmethod(TestMooncakeTransferBatching._send)

    def setUp(self):
        self.enterContext(envs.SGLANG_M31_PD_DESCRIPTORS.override(True))

    def test_tp1_page_rows_match_legacy_on_each_decode_rail(self):
        from sglang.srt.disaggregation.common.head_slice_layout import (
            page_row_head_segments,
            paged_segment_addresses,
        )

        manager = self._make_manager()
        engine = MatchedRailTransferEngine.__new__(MatchedRailTransferEngine)
        engine._rails = tuple(MagicMock(supports_array_writes=True) for _ in range(4))
        engine._peer_ranks = {}
        manager.engine = engine
        src = np.arange(64, dtype=np.int32) * 3
        dst = src[::-1] + 9
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            for rank, rail in enumerate(engine._rails):
                session = f"decode:{rank}"
                engine.bind_peer(session, rank, 4)
                segments, src_bytes, dst_bytes = page_row_head_segments(
                    total_kv_heads=4,
                    head_dim=128,
                    page_size=128,
                    src_attn_tp_size=1,
                    dst_attn_tp_size=4,
                    src_tp_rank=0,
                    dst_tp_rank=rank,
                )
                job = dict(
                    src_base_ptr=1024,
                    dst_base_ptr=2048,
                    src_page_bytes=src_bytes,
                    dst_page_bytes=dst_bytes,
                    segments=segments,
                )
                expected = paged_segment_addresses(
                    src_page_indices=src, dst_page_indices=dst, **job
                )
                manager._plan_head_sliced_entries = MagicMock(
                    return_value=([job], [], [])
                )
                send = partial(
                    manager.send_kvcache_page_row_slice,
                    mooncake_session_id=session,
                    prefill_kv_indices=src,
                    dst_kv_indices=dst,
                    dst_kv_ptrs=[2048],
                    dst_kv_item_lens=[dst_bytes],
                    dst_layer_ids=[0],
                    dst_tp_rank=rank,
                    dst_attn_tp_size=4,
                    executor=executor,
                )
                rail.write_array_batch.return_value = 0
                rail.batch_transfer_sync.return_value = 0
                with self.subTest(rank=rank):
                    self.assertEqual(send(), 0)
                    rail.write_array_batch.assert_called_once()
                    peer, *arrays = rail.write_array_batch.call_args.args
                    self.assertEqual(peer, session)
                    for array, reference in zip(arrays, expected, strict=True):
                        self.assertEqual(array.dtype, np.uint64)
                        self.assertTrue(array.flags.c_contiguous)
                        self.assertEqual(array.tolist(), reference)
                    rail.write_array_batch.return_value = -1
                    self.assertEqual(send(), -1)
                    self.assertEqual(send(dst_kv_indices=dst[:-1]), -1)
                    self.assertEqual(send(dst_kv_indices=-dst), -1)
                    rail.batch_transfer_sync.assert_not_called()
                    with envs.SGLANG_M31_PD_DESCRIPTORS.override(False):
                        self.assertEqual(send(), 0)
                    rail.batch_transfer_sync.assert_called_once_with(
                        session, *expected, FOREGROUND
                    )
                    with patch.object(engine._rails[0], "supports_array_writes", False):
                        self.assertEqual(send(), 0)
                    self.assertEqual(rail.batch_transfer_sync.call_count, 2)
                    self.assertEqual(rail.write_array_batch.call_count, 2)

    def test_shared_ranges_keep_layer_bases_and_batch_offsets(self):
        manager = self._make_manager(max_batch_indices=3)
        high = 1 << 63
        attach_mooncake_transport(
            manager, manager.engine, kv=[high, high + 1000], peer_kv=[5000, 6000]
        )
        with patch.object(
            manager.transport, "write_all", wraps=manager.transport.write_all
        ) as write:
            ret = manager._send_kvcache_generic(
                "session",
                [10, 10],
                np.array([2, 3, 9, 11], dtype=np.int32),
                np.array([7, 8, 10, 12], dtype=np.int32),
                executor=None,
                src_keys=manager._local_keys.kv,
                dst_keys=manager._peers["session"].keys.kv,
            )
        self.assertEqual(ret, 0)
        self.assertEqual(write.call_count, 2)
        for call in write.call_args_list:
            first, second = call.args[1]
            self.assertIs(first.ranges, second.ranges)
        self.assertEqual(
            [
                call.args[1:4]
                for call in manager.engine.batch_transfer_sync.call_args_list
            ],
            [
                (
                    [high + 20, high + 90, high + 1020, high + 1090],
                    [5070, 5100, 6070, 6100],
                    [20, 10, 20, 10],
                ),
                ([high + 110, high + 1110], [5120, 6120], [10, 10]),
            ],
        )

    def test_equal_width_different_page_spaces(self):
        manager = self._make_manager()
        ret = manager._send_kvcache_generic(
            "session",
            [10, 10],
            np.array([2, 3], dtype=np.int32),
            np.array([7, 8], dtype=np.int32),
            executor=None,
            dst_device_data_indices=np.array([0, 3], dtype=np.int32),
            dst_device_entries={1},
            src_keys=manager._local_keys.kv,
            dst_keys=manager._peers["session"].keys.kv,
        )
        self.assertEqual(ret, 0)
        manager.engine.batch_transfer_sync.assert_called_once_with(
            "session", [1020, 2020, 2030], [5070, 6000, 6030], [20, 10, 10], FOREGROUND
        )

    def test_bounded_transfer_validates_before_first_write(self):
        manager = self._make_manager(max_batch_indices=2)
        for indices, error in (([1, 2, -1], OverflowError), ([1, 2, 3, 4], ValueError)):
            with self.assertRaises(error):
                manager._send_kvcache_generic(
                    "session",
                    [10, 10],
                    np.array([1, 2, 3], dtype=np.int32),
                    np.array(indices, dtype=np.int32),
                    executor=None,
                    src_keys=manager._local_keys.kv,
                    dst_keys=manager._peers["session"].keys.kv,
                )
        manager.engine.batch_transfer_sync.assert_not_called()

    def test_bounded_transfer_stops_planning_after_failure(self):
        manager = self._make_manager(side_effect=[-1], max_batch_indices=2)
        with patch(
            "sglang.srt.disaggregation.mooncake.conn.contiguous_runs",
            wraps=contiguous_runs,
        ) as runs:
            self.assertEqual(self._send(manager), -1)
        runs.assert_called_once()
        self.assertEqual(runs.call_args.args[0].size, 2)
        manager.engine.batch_transfer_sync.assert_called_once()

    def test_mixed_width_contiguous_ranges(self):
        manager = self._make_manager()
        self.assertEqual(self._send(manager), 0)
        manager.engine.batch_transfer_sync.assert_called_once_with(
            "session", [1000, 2000], [5100, 6200], [50, 100], FOREGROUND
        )

    def test_array_writes_preserve_order_and_never_retry(self):
        manager = self._make_manager()
        high = 1 << 63
        attach_mooncake_transport(
            manager, manager.engine, kv=[high, high + 4096], peer_kv=[5000, 10000]
        )
        engine = MooncakeTransferEngine.__new__(MooncakeTransferEngine)
        engine.engine = MagicMock()
        engine.supports_array_writes = True
        manager.transport._engine = engine
        submit = engine.engine.batch_transfer_sync_write_arrays
        submit.return_value = 0
        offsets = np.arange(128, dtype=np.uint64) * 24
        ranges = np.column_stack((offsets, offsets + 16, offsets % 5 + 1))
        shared = ranges[:64]
        for groups in ((ranges,), (shared, shared), (ranges[:60], ranges[60:])):
            copies = [
                Copy(
                    src=manager._local_keys.kv[i],
                    dst=manager._peers["session"].keys.kv[i],
                    ranges=rows,
                )
                for i, rows in enumerate(groups)
            ]
            self.assertEqual(manager._transfer_copies("session", copies), 0)
            session, *columns = submit.call_args.args
            self.assertEqual(session, "session")
            expected = [
                (high + i * 4096 + src, (i + 1) * 5000 + dst, length)
                for i, rows in enumerate(groups)
                for src, dst, length in rows.tolist()
            ]
            for column, values in zip(columns, zip(*expected), strict=True):
                self.assertEqual(column.dtype, np.uint64)
                self.assertEqual(column.strides, (8,))
                self.assertEqual(column.tolist(), list(values))

        submit.side_effect = [-1, RuntimeError("post failed")]
        self.assertEqual(manager._transfer_copies("session", copies), -1)
        self.assertEqual(manager._transfer_copies("session", copies), -1)
        self.assertEqual(submit.call_count, 5)
        engine.engine.batch_transfer_sync_write.assert_not_called()

    def test_array_batch_followed_by_list_tail(self):
        manager = self._make_manager(max_batch_indices=32)
        engine = manager.engine
        engine.supports_array_writes = True
        engine.write_array_batch.return_value = 0
        pages = np.arange(33, dtype=np.int32) * 2
        ret = manager._send_kvcache_generic(
            "session",
            [10, 10],
            pages,
            pages + 1,
            executor=None,
            src_keys=manager._local_keys.kv,
            dst_keys=manager._peers["session"].keys.kv,
        )
        self.assertEqual(ret, 0)
        engine.write_array_batch.assert_called_once()
        session, src, dst, lengths = engine.write_array_batch.call_args.args
        self.assertEqual(session, "session")
        offsets = np.arange(32) * 20
        np.testing.assert_array_equal(src, np.r_[1000 + offsets, 2000 + offsets])
        np.testing.assert_array_equal(dst, np.r_[5010 + offsets, 6010 + offsets])
        self.assertEqual(lengths.tolist(), [10] * 64)
        engine.batch_transfer_sync.assert_called_once_with(
            "session", [1640, 2640], [5650, 6650], [10, 10], FOREGROUND
        )

    def test_list_submission_for_small_batches_and_older_engines(self):
        manager = self._make_manager()
        for enabled, count in ((True, 1), (True, 63), (False, 128)):
            manager.engine.supports_array_writes = enabled
            offsets = np.arange(count, dtype=np.uint64) * 20
            ranges = np.column_stack((offsets, offsets + 70, np.full_like(offsets, 10)))
            copy = Copy(
                src=manager._local_keys.kv[0],
                dst=manager._peers["session"].keys.kv[0],
                ranges=ranges,
            )
            self.assertEqual(manager._transfer_copies("session", [copy]), 0)
            manager.engine.batch_transfer_sync.assert_called_with(
                "session",
                (offsets + 1000).tolist(),
                (offsets + 5070).tolist(),
                [10] * count,
                FOREGROUND,
            )
        manager.engine.write_array_batch.assert_not_called()


class TestMooncakeScatteredPages(unittest.TestCase):
    numpy_engine = False
    SRC = np.array([3, 4, 5, 9, 10, 20, 21, 22, 23, 40], dtype=np.int32)
    DST = np.array([0, 1, 2, 3, 4, 8, 9, 10, 11, 12], dtype=np.int32)
    DEVICE_DST = np.array([30, 31, 32, 50, 51, 52, 53, 54, 70, 71], dtype=np.int32)
    LAYERS = [(1000, 5000, 10), (2000, 6000, 20)]

    def _sent(self, *, custom_pool, max_batch, device_dst):
        manager = TestMooncakeTransferBatching._make_manager(
            enable_custom_mem_pool=custom_pool,
            max_batch_indices=max_batch,
            numpy_engine=self.numpy_engine,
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
        transfer = manager.engine.batch_transfer_sync
        if self.numpy_engine:
            transfer.assert_not_called()
            transfer = manager.engine.batch_transfer_sync_np
        batches = []
        for call in transfer.call_args_list:
            session, srcs, dsts, lengths, intent = call.args
            self.assertEqual(session, "session")
            self.assertEqual(intent, FOREGROUND)
            values = (srcs, dsts, lengths)
            if self.numpy_engine:
                for array in values:
                    self.assertIsInstance(array, np.ndarray)
                    self.assertEqual(array.dtype, np.uint64)
                    self.assertTrue(array.flags.c_contiguous)
                values = tuple(array.tolist() for array in values)
            batches.append(values)
        return batches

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
                    enable_custom_mem_pool=False,
                    max_batch_indices=0,
                    numpy_engine=self.numpy_engine,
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
                if self.numpy_engine:
                    manager.engine.batch_transfer_sync_np.assert_not_called()


class TestMooncakeScatteredPagesNumpy(TestMooncakeScatteredPages):
    numpy_engine = True


def _minimax_m3_pool(*, start: int, end: int, kv_heads: int) -> MiniMaxSparseKVPool:
    """MiniMax-M3 shape: dense layers 0-2, K-only sparse layers 3-6, 4 KV heads."""
    return MiniMaxSparseKVPool(
        size=16,
        page_size=4,
        dtype=torch.float32,
        head_num=kv_heads,
        head_dim=8,
        idx_head_dim=16,
        dense_layer_ids=[0, 1, 2],
        sparse_layer_ids=[3, 4, 5, 6],
        disable_value_sparse_layer_ids=[3, 4, 5, 6],
        device="cpu",
        start_layer=start,
        end_layer=end,
    )


def _minimax_state_kv_args(pool) -> KVArgs:
    kv_args = KVArgs()
    allocator = SimpleNamespace(storage=None, state=None, get_kvcache=lambda: pool)
    setup_state_kv_args(kv_args, StaticKVStorage(None, allocator))
    kv_args.page_size = pool.page_size
    kv_args.kv_head_num = pool.head_num
    kv_args.total_kv_head_num = 4
    return kv_args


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

    def _state_manager(self, kv_args, peer_state, *, attn_tp_size=1):
        """A PP stage's sender of kv_args' state entries to a peer's."""
        manager = MooncakeKVManager.__new__(MooncakeKVManager)
        manager.kv_args = kv_args
        attach_mooncake_transport(
            manager,
            engine_writes(self._copy_bytes),
            state=kv_args.state_data_ptrs,
            peer_state=peer_state,
            sessions=("cpu",),
        )
        manager.pp_size = 2
        manager.attn_tp_size = attn_tp_size
        manager.is_mla_backend = manager.is_hybrid_mla_backend = False
        manager.enable_custom_mem_pool = False
        manager.max_transfer_batch_indices = 0
        return manager

    def _pp_stage_manager(self, state, src_layers, src_layer_ids, dst_layers):
        src_ptrs = [layer.ctypes.data for layer in src_layers]
        kv_args = SimpleNamespace(
            state_types=[state],
            state_data_ptrs=[src_ptrs],
            state_item_lens=[[src_layers[0].itemsize] * len(src_layers)],
            state_dim_per_tensor=[[]],
            state_layer_ids=[src_layer_ids],
        )
        return self._state_manager(
            kv_args, [[layer.ctypes.data for layer in dst_layers]]
        )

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

    def test_dense_kv_state_is_head_sliced_across_attention_tp(self):
        """Bug regression: the dense-layer KV state of a MiniMax pool was refused
        for a decode of another attention TP size (a PP4 x TP1 prefill feeding a
        TP4 decode), although it is token-major and head-sharded like the FP8 main
        KV. Each decode rank gets exactly its heads of the stage's dense layers."""
        src_pages, dst_pages = [3, 1], [2, 0]
        src_tok = [p * 4 + t for p in src_pages for t in range(4)]
        dst_tok = [p * 4 + t for p in dst_pages for t in range(4)]

        def send(source, decode, *, src_tp, src_rank, dst_tp, dst_rank):
            kv_args = _minimax_state_kv_args(source)
            kv_args.engine_rank = src_rank
            peer_args = _minimax_state_kv_args(decode)
            manager = self._state_manager(
                kv_args, peer_args.state_data_ptrs, attn_tp_size=src_tp
            )
            peer = SimpleNamespace(
                dst_state_data_ptrs=peer_args.state_data_ptrs,
                dst_state_item_lens=peer_args.state_item_lens,
                dst_state_dim_per_tensor=peer_args.state_dim_per_tensor,
                dst_state_layer_ids=peer_args.state_layer_ids,
                dst_attn_tp_size=dst_tp,
                dst_tp_rank=dst_rank,
            )
            with concurrent.futures.ThreadPoolExecutor(2) as executor:
                ret = manager.maybe_send_extra(
                    req=SimpleNamespace(
                        mooncake_session_id="cpu",
                        room=7,
                        dst_state_indices=[dst_pages, dst_pages],
                    ),
                    prefill_state_indices=[src_pages, src_pages],
                    executor=executor,
                    target_rank_registration_info=peer,
                )
            self.assertEqual(ret, 0)

        # A TP1 stage holding dense layer 2 and sparse layers 3-4 scatters two
        # heads to each rank of a TP2 decode.
        stage = _minimax_m3_pool(start=2, end=5, kv_heads=4)
        for get in ("get_key_buffer", "get_value_buffer"):
            buf = getattr(stage, get)(2)
            buf.copy_(torch.randn(buf.shape))
        for rank in range(2):
            with self.subTest(src_tp=1, dst_rank=rank):
                decode = _minimax_m3_pool(start=0, end=7, kv_heads=2)
                send(stage, decode, src_tp=1, src_rank=0, dst_tp=2, dst_rank=rank)
                for get in ("get_key_buffer", "get_value_buffer"):
                    torch.testing.assert_close(
                        getattr(decode, get)(2)[dst_tok],
                        getattr(stage, get)(2)[src_tok][:, 2 * rank : 2 * rank + 2],
                        rtol=0,
                        atol=0,
                    )
                    self.assertFalse(getattr(decode, get)(0).any())
        # Rank 1 of a TP2 prefill gathers its two heads at head offset 2 of a
        # TP1 decode.
        source = _minimax_m3_pool(start=0, end=7, kv_heads=2)
        source.get_key_buffer(0).copy_(torch.randn(source.get_key_buffer(0).shape))
        decode = _minimax_m3_pool(start=0, end=7, kv_heads=4)
        with self.subTest(src_tp=2, dst_rank=0):
            send(source, decode, src_tp=2, src_rank=1, dst_tp=1, dst_rank=0)
            torch.testing.assert_close(
                decode.get_key_buffer(0)[dst_tok][:, 2:],
                source.get_key_buffer(0)[src_tok],
                rtol=0,
                atol=0,
            )
            self.assertFalse(decode.get_key_buffer(0)[dst_tok][:, :2].any())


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
                        dsa_index_k_replicated_on_decode=False,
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
            dst_kv_item_lens=[16],
            dst_attn_tp_size=1,
            dst_aux_ptrs=[2000],
            dst_aux_item_lens=[16],
            num_draft_entries=None,
        )
        manager = SimpleNamespace(
            enable_trace=False,
            enable_staging=False,
            kv_buffer_tensors=None,
            enable_deferred_decode_kv_release=True,
            _staging_outstanding=defaultdict(int),
            request_status={room: KVPoll.WaitingForInput for room in rooms},
            transfer_infos={room: {"peer": peer} for room in rooms},
            _prefill_unique_rank=lambda: 0,
            session_lock=Lock(),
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
        for name in (
            "_add_staging_outstanding",
            "_pop_staging_outstanding",
            "is_page_row_staging_enabled",
        ):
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
