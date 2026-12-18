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

from sglang.srt.disaggregation.base.conn import KVPoll, StateType
from sglang.srt.disaggregation.common.staging_buffer import (
    sharded_staging_transfer_blocks,
)
from sglang.srt.disaggregation.common.staging_handler import DecodeStagingHandler
from sglang.srt.disaggregation.common.utils import (
    TransferKVChunk,
    contiguous_units,
    group_concurrent_contiguous,
)
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.mooncake.buffers import PEER_STAGING_KEY, group_units
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager, MooncakeKVSender
from sglang.srt.disaggregation.transport.base import Copy, Result, Status
from sglang.srt.distributed.device_communicators.kv_transfer_engine import (
    TransferIntent,
)
from sglang.srt.environ import envs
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
            # Read as __init__ reads it, so these cases still cover the env var.
            enable_room_queue_sharding=(
                envs.SGLANG_MOONCAKE_ENABLE_ROOM_QUEUE_SHARDING.get()
            ),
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

    def test_room_queue_sharding_is_off_by_default(self):
        self.assertIs(envs.SGLANG_MOONCAKE_ENABLE_ROOM_QUEUE_SHARDING.get(), False)

    def test_without_room_queue_sharding_same_sessions_share_one_queue(self):
        # Off by default: the dst sessions' port sum picks the queue.
        rooms = range(100, 132)
        manager, queued_rooms = self._make_manager(rooms)

        for room in rooms:
            self._enqueue(manager, room)

        expected = [[] for _ in queued_rooms]
        expected[(15001 + 15002 + 15003 + 15004) % len(expected)] = list(rooms)
        self.assertEqual(queued_rooms, expected)

    def test_congruent_rooms_distribute_across_queues(self):
        room_count = 32
        queue_count = 4
        # These rooms model one DP shard: their low queue bits are identical.
        rooms = range(100, 100 + room_count * queue_count, queue_count)

        with envs.SGLANG_MOONCAKE_ENABLE_ROOM_QUEUE_SHARDING.override(True):
            manager, queued_rooms = self._make_manager(rooms, queue_count)
            for room in rooms:
                self._enqueue(manager, room)

        used_queues = [items for items in queued_rooms if items]
        self.assertEqual(len(used_queues), min(room_count, queue_count))

    def test_chunks_from_same_room_stay_on_one_queue(self):
        room = 100

        with envs.SGLANG_MOONCAKE_ENABLE_ROOM_QUEUE_SHARDING.override(True):
            manager, queued_rooms = self._make_manager([room])
            self._enqueue(manager, room)
            self._enqueue(manager, room)

        used_queues = [items for items in queued_rooms if items]
        self.assertEqual(len(used_queues), 1)
        self.assertEqual(used_queues[0], [room, room])

    def test_room_torn_down_before_the_queue_pick_does_not_raise(self):
        room = 100
        manager, queued_rooms = self._make_manager([room])
        chunk = TransferKVChunk(
            room=room,
            prefill_kv_indices=np.array([room], dtype=np.int32),
            index_slice=slice(None),
            is_last_chunk=False,
            prefill_aux_index=None,
            state_indices=None,
        )
        manager.transfer_infos.pop(room)

        manager._queue_transfer_chunk(chunk)

        self.assertEqual([items for items in queued_rooms if items], [[room]])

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
                manager = MagicMock(kv_shard_size=1)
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
        manager = SimpleNamespace(
            enable_trace=False,
            enable_staging=False,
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
        for name in ("_add_staging_outstanding", "_pop_staging_outstanding"):
            setattr(manager, name, partial(getattr(MooncakeKVManager, name), manager))
        manager._staging_route = partial(MooncakeKVManager._staging_route, manager)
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


class TestShardedStaging(CustomTestCase):
    """KV sharding over prefill CP with staging: every CP rank writes its own
    pages into one whole-chunk staging region, which decode scatters once."""

    def test_shard_writers_rebuild_the_single_writer_chunk_layout(self):
        page_size, token_bytes, slabs, chunk_pages = 4, 6, 6, 7
        page_bytes = page_size * token_bytes
        slab_bytes = chunk_pages * page_bytes
        rng = np.random.default_rng(0)
        expected = rng.integers(0, 256, slabs * slab_bytes, dtype=np.uint8)
        pages_of = expected.reshape(slabs, chunk_pages, page_bytes)
        # Uneven ownership, with consecutive runs that must merge into one block.
        owned = {0: [0, 1, 4], 1: [2, 3, 5, 6]}
        for slab_pairs in (
            [(s, s) for s in range(slabs)],
            [(s, slabs - 1 - s) for s in range(slabs)],  # PP slot remap
        ):
            with self.subTest(remapped=slab_pairs[0] != (0, 0)):
                dst = np.zeros_like(expected)
                for positions in owned.values():
                    src = np.stack(
                        [pages_of[s_dst][positions] for _, s_dst in slab_pairs]
                    ).reshape(-1)
                    blocks = sharded_staging_transfer_blocks(
                        src_ptr=0,
                        dst_ptr=0,
                        page_positions=np.array(positions),
                        slab_pairs=[(i, d) for i, (_, d) in enumerate(slab_pairs)],
                        src_slab_bytes=len(positions) * page_bytes,
                        dst_slab_bytes=slab_bytes,
                        page_bytes=page_bytes,
                    )
                    runs = 1 + int(np.count_nonzero(np.diff(positions) != 1))
                    self.assertEqual(len(blocks), slabs * runs)
                    for s, d, n in blocks:
                        dst[d : d + n] = src[s : s + n]
                np.testing.assert_array_equal(dst, expected)

    def test_staged_send_places_owned_pages_in_the_chunk_region(self):
        """A shard writer sizes and offsets its blocks by the whole chunk, not by
        the pages it owns; otherwise its pages land in the wrong slots."""
        page_size, head_dim, layers, total_heads = 4, 3, 2, 2
        kv = [torch.empty(16, total_heads, head_dim, dtype=torch.bfloat16)] * layers
        token_bytes = head_dim * 2  # decode TP 2 receives one bf16 head
        page_bytes, chunk_pages = page_size * token_bytes, 7
        positions, owned_pages = np.array([0, 1, 4]), np.array([5, 6, 9])
        chunk_slab = chunk_pages * page_bytes
        needed = 2 * layers * chunk_slab
        # The chunk's region starts partway into the peer's staging ring.
        ring_base, region_offset, src_ptr = 1 << 40, 4096, 1 << 30
        sent = []
        manager = SimpleNamespace(
            kv_buffer_tensors={
                "k_buffers": kv,
                "v_buffers": kv,
                "page_size": page_size,
            },
            kv_args=SimpleNamespace(
                total_kv_head_num=total_heads, engine_rank=0, kv_layer_ids=[]
            ),
            attn_tp_size=1,
            pp_size=1,
            decode_kv_args_table={
                "session": SimpleNamespace(staging_base_ptr=ring_base)
            },
            _staging_keys={src_ptr: "local-staging"},
            _transfer_copies=lambda session, copies: sent.extend(copies) or 0,
        )
        staging = SimpleNamespace(fits=lambda nbytes: True, get_ptr=lambda: src_ptr)
        with patch(
            "sglang.srt.disaggregation.common.staging_buffer.gather_all_layers_to_staging"
        ) as gather:
            for dst_size, expected_ret in ((needed - 1, -1), (needed, 0)):
                sent.clear()
                ret = MooncakeKVManager.send_kvcache_staged(
                    manager,
                    "session",
                    owned_pages,
                    ring_base + region_offset,
                    dst_size,
                    1,
                    2,
                    page_size * token_bytes,
                    [],
                    staging_buffer=staging,
                    page_positions=positions,
                    chunk_num_pages=chunk_pages,
                )
                self.assertEqual(ret, expected_ret)
        gather.assert_called_once()
        self.assertEqual(len(sent), 1)
        (copy,) = sent
        self.assertEqual((copy.src, copy.dst), ("local-staging", PEER_STAGING_KEY))
        own_slab = len(owned_pages) * page_bytes
        self.assertEqual(
            copy.ranges.tolist(),
            [
                [
                    slab * own_slab + packed * page_bytes,
                    region_offset + slab * chunk_slab + position * page_bytes,
                    count * page_bytes,
                ]
                for slab in range(2 * layers)
                for packed, position, count in ((0, 0, 2), (2, 4, 1))
            ],
        )

    def test_decode_expects_one_writer_per_prefill_cp_rank_for_sharded_gqa(self):
        for mla, sharded, cp, prefill_tp, expected in (
            (False, True, 2, 1, 2),
            (False, False, 2, 1, 1),  # unsharded CP: only CP rank 0 sends
            (True, True, 1, 1, 1),  # MLA shards over attention TP, not CP
            (False, True, 2, 4, 4),  # 2 head-slice writers per CP rank
        ):
            with self.subTest(mla=mla, sharded=sharded, prefill_tp=prefill_tp):
                handler = DecodeStagingHandler(
                    kv_manager=SimpleNamespace(
                        pp_size=1, attn_cp_size=1, is_mla_backend=mla
                    ),
                    staging_allocator=None,
                    kv_buffer_info={
                        "k_buffers": [SimpleNamespace(device=torch.device("cpu", 0))]
                    },
                    decode_tp=2,
                    total_kv_heads=4,
                    tp_rank=0,
                    scheduler=None,
                )
                receiver = SimpleNamespace(
                    prefill_info=SimpleNamespace(
                        attn_tp_size=prefill_tp,
                        pp_size=1,
                        attn_cp_size=cp,
                        enable_kv_cache_sharding=sharded,
                    )
                )
                self.assertEqual(handler.num_writers_for(receiver), expected)

    def test_empty_sharded_chunk_routes_to_staging_instead_of_being_skipped(self):
        """A short prompt can leave one CP rank with no page at all; skipping its
        empty chunk left decode waiting for that writer until the 300 s timeout."""
        manager = SimpleNamespace(
            is_mla_backend=False,
            is_hybrid_mla_backend=False,
            attn_tp_size=1,
            enable_staging=True,
        )
        staged = SimpleNamespace(
            dst_attn_tp_size=2, staging_base_ptr=1 << 20, staging_total_size=1 << 24
        )
        same_tp = SimpleNamespace(
            dst_attn_tp_size=1, staging_base_ptr=1 << 20, staging_total_size=1 << 24
        )
        empty = np.empty(0, dtype=np.int32)
        for target, chunk_slice, expected in (
            (staged, slice(0, 1), (True, False)),  # sharded writer must report
            (staged, None, (True, True)),  # unsharded empty chunk: nothing to do
            (same_tp, slice(0, 1), (False, True)),  # no staging for equal TP
        ):
            with self.subTest(staged=target is staged, sharded=chunk_slice is not None):
                chunk = TransferKVChunk(
                    7, empty, empty, True, 0, None, chunk_slice=chunk_slice
                )
                route = MooncakeKVManager._staging_route(
                    manager,
                    kv_chunk=chunk,
                    target_info=target,
                    staging_strategy=object(),
                    is_dcp_transfer=False,
                )
                self.assertEqual(route, expected)

    def test_shard_writer_reports_the_whole_chunk_even_without_pages(self):
        for owned in ([33, 35], []):
            with self.subTest(owned=owned):
                strategy = MagicMock()
                strategy.check_ready.return_value = (True, 1, 4096, 0, 0)
                strategy.transfer.return_value = 0
                manager = SimpleNamespace(send_chunk_ready=MagicMock())
                req = SimpleNamespace(
                    mooncake_session_id="s", room=7, endpoint="e", dst_port=1
                )
                chunk = TransferKVChunk(
                    7,
                    np.arange(len(owned), dtype=np.int32),
                    np.array(owned, dtype=np.int64),
                    False,
                    None,
                    None,
                    chunk_slice=slice(32, 64),
                )
                target = SimpleNamespace(
                    staging_base_ptr=1 << 20, staging_total_size=1 << 24
                )
                ret, deferred = MooncakeKVManager._do_staging_transfer(
                    manager, strategy, chunk, req, target, None, None, None
                )
                self.assertEqual((ret, deferred), (0, False))
                strategy.check_ready.assert_called_once_with(req, 32, 32)
                if owned:
                    kwargs = strategy.transfer.call_args.kwargs
                    np.testing.assert_array_equal(kwargs["page_positions"], [1, 3])
                    self.assertEqual(kwargs["chunk_num_pages"], 32)
                else:
                    strategy.transfer.assert_not_called()
                ready = manager.send_chunk_ready.call_args.kwargs
                self.assertEqual((ready["page_start"], ready["num_pages"]), (32, 32))


if __name__ == "__main__":
    unittest.main()
