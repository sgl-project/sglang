import itertools
import threading
import unittest
from collections import deque
from queue import Queue
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
    _build_dsa_device_pool_group,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
    MAX_RANGES_PER_READ,
    MooncakeDirectLinker,
    _storage_sharing,
)
from sglang.srt.mem_cache.unified_cache.linker_mla_dedup import (
    LinkerMLADedupBroadcaster,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

_REPLICATED = {PoolName.KV, PoolName.INDEXER, PoolName.DRAFT}


def _sharing(dcp_size=1, **kwargs):
    pools = {
        name: SimpleNamespace(
            tp_replicated=name in _REPLICATED,
            dcp_sharded=dcp_size > 1 and name in _REPLICATED,
        )
        for name in (*_REPLICATED, PoolName.MAMBA)
    }
    args = dict(
        rank_replicated=False,
        tp_rank=0,
        tp_size=1,
        attn_cp_rank=0,
        pp_rank=0,
        offload_owner=True,
    )
    args.update(kwargs)
    return _storage_sharing(
        pools, dcp_size=dcp_size, dcp_rank=args["tp_rank"] % dcp_size, **args
    )


class TestBroadcastGroup(CustomTestCase):
    def test_broadcast_stays_within_the_load_plan_group(self):
        """Shard ranks need separate readers even when attention DP is disabled."""
        tp_group = (0, 1, 2, 3)
        pool = SimpleNamespace(
            components=[[torch.empty((4, 2), dtype=torch.uint8)]],
            buffer_meta=[[(0, 2, 2)]],
            page_size=1,
        )
        pool_group = SimpleNamespace(
            rank_replicated=True, entry_map={PoolName.KV: pool}, num_layers=1
        )
        for kv_sharded, dp_enabled in itertools.product((False, True), repeat=2):
            for rank in tp_group:
                for attn_tp_group in (
                    tp_group[rank // 2 * 2 : rank // 2 * 2 + 2],
                    None,
                ):
                    if kv_sharded and attn_tp_group is None:
                        continue
                    with (
                        self.subTest(
                            sharded=kv_sharded,
                            dp=dp_enabled,
                            rank=rank,
                            attn_tp=attn_tp_group,
                        ),
                        patch(
                            "sglang.srt.mem_cache.mla_host_dedup.is_dp_attention_enabled",
                            return_value=dp_enabled,
                        ),
                        patch(
                            "sglang.srt.mem_cache.mla_host_dedup.mla_dedup_rank_and_size",
                            return_value=(rank % 2, 2) if dp_enabled else (rank, 4),
                        ),
                        patch.object(
                            torch.distributed,
                            "get_rank",
                            side_effect=lambda group: group.index(rank),
                        ),
                        patch.object(
                            torch.distributed,
                            "get_process_group_ranks",
                            side_effect=list,
                        ),
                        patch(
                            "sglang.srt.distributed.parallel_state.create_custom_parallel_group",
                            side_effect=lambda *, group_ranks, backend: tuple(
                                group_ranks
                            ),
                        ),
                        patch.object(LinkerMLADedupBroadcaster, "_warmup_group"),
                    ):
                        broadcaster = LinkerMLADedupBroadcaster.build(
                            pool_group, tp_group, attn_tp_group, kv_sharded=kv_sharded
                        )
                    expected = (
                        attn_tp_group
                        if kv_sharded or (dp_enabled and attn_tp_group is not None)
                        else tp_group
                    )
                    self.assertEqual(broadcaster.group, expected)
                    self.assertEqual(broadcaster.src_global_rank, expected[0])
                    self.assertEqual(broadcaster.is_src, rank == expected[0])


class TestPackedMTPBroadcast(CustomTestCase):
    def test_target_and_draft_bytes_reach_rank_local_slots(self):
        """Packed MTP loads must restore draft bytes as well as target bytes."""

        def make_group():
            def pool(layers):
                return SimpleNamespace(
                    page_size=2,
                    layer_num=layers,
                    kv_buffer=[
                        torch.zeros((8, 3), dtype=torch.uint8) for _ in range(layers)
                    ],
                    index_k_with_scale_buffer=[
                        torch.zeros((4, 5), dtype=torch.uint8) for _ in range(layers)
                    ],
                )

            return _build_dsa_device_pool_group(pool(2), 2, (pool(1),))

        for layer_id, names, loaded_layers in (
            (0, (PoolName.KV, PoolName.INDEXER), (0, 2)),
            (1, (PoolName.KV, PoolName.INDEXER), (1,)),
            (9, (PoolName.KV, PoolName.INDEXER), ()),
            (0, (PoolName.KV,), (0, 2)),
        ):
            with self.subTest(layer=layer_id, pools=names):
                broadcasters = []
                for rank in range(2):
                    with (
                        patch(
                            "sglang.srt.mem_cache.mla_host_dedup.mla_dedup_rank_and_size",
                            return_value=(rank, 2),
                        ),
                        patch.object(torch.distributed, "get_rank", return_value=rank),
                    ):
                        broadcasters.append(
                            LinkerMLADedupBroadcaster(make_group(), None, 0)
                        )
                source, receiver = broadcasters
                for pool_id, components in enumerate(source.buffers.values()):
                    for layer, buffer in enumerate(components[0]):
                        buffer.copy_(
                            torch.arange(buffer.numel()).reshape_as(buffer)
                            + 30 * layer
                            + 100 * pool_id
                        )
                # One row per chunk also exercises staging reuse across physical layers.
                for broadcaster in broadcasters:
                    broadcaster.kv_staging.resize_(5)
                chunks = deque()
                with patch.object(
                    torch.distributed,
                    "broadcast",
                    side_effect=lambda tensor, **kwargs: chunks.append(tensor.clone()),
                ):
                    source.broadcast_loaded_layer(
                        layer_id,
                        source.prepare_broadcast(
                            {name: torch.tensor([2, 3]) for name in names}, None
                        ),
                    )
                with patch.object(
                    torch.distributed,
                    "broadcast",
                    side_effect=lambda tensor, **kwargs: tensor.copy_(chunks.popleft()),
                ):
                    receiver.broadcast_loaded_layer(
                        layer_id,
                        receiver.prepare_broadcast(
                            {name: torch.tensor([4, 5]) for name in names}, None
                        ),
                    )
                self.assertFalse(chunks)
                for name, components in receiver.buffers.items():
                    for layer, buffer in enumerate(components[0]):
                        expected = torch.zeros_like(buffer)
                        if name in names and layer in loaded_layers:
                            src_rows = [2, 3] if name == PoolName.KV else [1]
                            dst_rows = [4, 5] if name == PoolName.KV else [2]
                            expected[dst_rows] = source.buffers[name][0][layer][
                                src_rows
                            ]
                        torch.testing.assert_close(buffer, expected)


class TestOffloadAcks(CustomTestCase):
    def _make_linker(self, pools=None):
        linker = MooncakeDirectLinker.__new__(MooncakeDirectLinker)
        linker.offload_queue, linker.offload_results = Queue(), Queue()
        linker.stats = {"offload": 0}
        linker.storage = MagicMock()
        if pools is not None:
            linker.pools = pools
        return linker

    def test_offloads_owning_no_pages_ack_in_queue_order(self):
        linker = self._make_linker()
        linker.storage.batch_set_v2.return_value = {PoolName.KV: [False]}
        ready = SimpleNamespace(synchronize=lambda: None)
        empty = PoolTransfer(PoolName.KV, host_indices=torch.empty(0), keys=[])
        owned = PoolTransfer(PoolName.KV, host_indices=torch.arange(2), keys=["k"])
        for expanded in ([empty], [owned, empty], [empty]):
            linker.offload_queue.put((expanded, 0, ready, None))
        linker.offload_queue.put(None)
        linker.offload_thread_func()
        self.assertEqual(
            [linker.pop_completed_offload() for _ in range(3)], [True, False, True]
        )
        linker.storage.batch_set_v2.assert_called_once_with([owned], None)

    def test_staged_offloads_keep_separate_writes_and_acks(self):
        linker = self._make_linker()
        linker.page_staging = object()
        linker._offload_staged = MagicMock(side_effect=[False, True])
        ready = MagicMock()
        for i in range(2):
            t = PoolTransfer(PoolName.KV, host_indices=torch.tensor([i]), keys=["k"])
            linker.offload_queue.put(([t], 1, ready, "session"))
        linker.offload_queue.put(None)
        linker.offload_thread_func()

        self.assertEqual(ready.synchronize.call_count, 2)
        calls = linker._offload_staged.call_args_list
        self.assertEqual([c.args[0].host_indices.item() for c in calls], [0, 1])
        for call in calls:
            self.assertEqual(call.args[1].extra_info["session_id"], "session")
        linker.storage.batch_set_v2.assert_not_called()
        self.assertFalse(linker.pop_completed_offload())
        self.assertTrue(linker.pop_completed_offload())
        self.assertEqual(linker.offload_queue.unfinished_tasks, 0)

    def test_coalesces_queued_pages_into_one_batch(self):
        linker = self._make_linker()
        calls = []
        sync_order = []

        def fake_set(transfers, extra):
            calls.append((transfers, extra))
            return {t.name: [True] * len(t.keys) for t in transfers}

        linker.storage.batch_set_v2.side_effect = fake_set
        for i in range(4):
            ready = SimpleNamespace(synchronize=lambda idx=i: sync_order.append(idx))
            kv = PoolTransfer(
                PoolName.KV,
                host_indices=torch.tensor([2 * i, 2 * i + 1]),
                keys=[f"kv_{i}"],
            )
            idx_t = PoolTransfer(
                PoolName.INDEXER,
                host_indices=torch.tensor([10 + i]),
                keys=[f"idx_{i}"],
            )
            linker.offload_queue.put(([kv, idx_t], 2, ready, None))
        linker.offload_queue.put(None)
        linker.offload_thread_func()

        self.assertEqual(len(calls), 1)
        transfers, extra = calls[0]
        self.assertIsNone(extra)
        self.assertEqual([t.name for t in transfers], [PoolName.KV, PoolName.INDEXER])
        self.assertEqual(transfers[0].keys, [f"kv_{i}" for i in range(4)])
        self.assertTrue(torch.equal(transfers[0].host_indices, torch.arange(8)))
        self.assertEqual(transfers[1].keys, [f"idx_{i}" for i in range(4)])
        self.assertTrue(torch.equal(transfers[1].host_indices, torch.arange(10, 14)))
        self.assertEqual(sync_order, [3, 0, 1, 2])
        self.assertEqual([linker.pop_completed_offload() for _ in range(4)], [True] * 4)
        self.assertEqual(linker.stats["offload"], 4)

    def test_splits_batches_on_session_boundary_and_drains_join(self):
        linker = self._make_linker()
        calls = []
        ready = SimpleNamespace(synchronize=lambda: None)

        def fake_set(transfers, extra):
            sid = extra.extra_info["session_id"] if extra else None
            calls.append((sid, list(transfers[0].keys)))
            return {t.name: [True] * len(t.keys) for t in transfers}

        linker.storage.batch_set_v2.side_effect = fake_set
        for i, sid in enumerate(["sess_A", "sess_A", None, "sess_B"]):
            t = PoolTransfer(
                PoolName.KV, host_indices=torch.tensor([i]), keys=[f"k_{i}"]
            )
            linker.offload_queue.put(([t], 1, ready, sid))

        worker = threading.Thread(target=linker.offload_thread_func, daemon=True)
        worker.start()
        # join() must wait until lookahead-stashed tasks also finish and publish ACKs.
        linker.offload_queue.join()
        self.assertEqual(linker.num_completed_offloads(), 4)
        self.assertEqual([linker.pop_completed_offload() for _ in range(4)], [True] * 4)
        linker.offload_queue.put(None)
        worker.join(timeout=5)
        self.assertFalse(worker.is_alive())
        self.assertEqual(
            calls,
            [
                ("sess_A", ["k_0", "k_1"]),
                (None, ["k_2"]),
                ("sess_B", ["k_3"]),
            ],
        )

    def test_caps_multi_task_slices_and_allows_oversized_single_task(self):
        buffers_per_page = 124
        linker = self._make_linker(
            pools={PoolName.KV: SimpleNamespace(kv_buffer=[None] * buffers_per_page)}
        )
        batch_sizes = []
        ready = SimpleNamespace(synchronize=lambda: None)

        def fake_set(transfers, extra):
            batch_sizes.append(len(transfers[0].keys))
            return {t.name: [True] * len(t.keys) for t in transfers}

        linker.storage.batch_set_v2.side_effect = fake_set
        for i in range(40):
            t = PoolTransfer(
                PoolName.KV, host_indices=torch.tensor([i]), keys=[f"p_{i}"]
            )
            linker.offload_queue.put(([t], 1, ready, None))
        oversized = PoolTransfer(
            PoolName.KV,
            host_indices=torch.arange(40),
            keys=[f"big_{i}" for i in range(40)],
        )
        linker.offload_queue.put(([oversized], 40, ready, None))
        linker.offload_queue.put(None)
        linker.offload_thread_func()

        # 33 * 124 = 4092 <= 4096; remaining 7 split before oversized 40-page task.
        self.assertEqual(batch_sizes, [33, 7, 40])
        self.assertLessEqual(batch_sizes[0] * buffers_per_page, MAX_RANGES_PER_READ)
        self.assertEqual(linker.stats["offload"], 41)

    def test_deduplicates_duplicate_keys_within_coalesced_batch(self):
        linker = self._make_linker()
        seen = []
        ready = SimpleNamespace(synchronize=lambda: None)

        def fake_set(transfers, extra):
            keys = transfers[0].keys
            self.assertEqual(len(set(keys)), len(keys))
            seen.append((list(keys), transfers[0].host_indices.clone()))
            return {PoolName.KV: [True] * len(keys)}

        linker.storage.batch_set_v2.side_effect = fake_set
        for idx, key in enumerate(["k0", "k1", "k0"]):
            t = PoolTransfer(
                PoolName.KV,
                host_indices=torch.tensor([2 * idx, 2 * idx + 1]),
                keys=[key],
            )
            linker.offload_queue.put(([t], 2, ready, None))
        linker.offload_queue.put(None)
        linker.offload_thread_func()

        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0][0], ["k0", "k1"])
        self.assertTrue(torch.equal(seen[0][1], torch.tensor([0, 1, 2, 3])))
        self.assertEqual([linker.pop_completed_offload() for _ in range(3)], [True] * 3)
        self.assertEqual(linker.stats["offload"], 3)

    def test_isolates_partial_failure_and_preserves_interleaved_empty_order(self):
        linker = self._make_linker()
        ready = SimpleNamespace(synchronize=lambda: None)
        empty = PoolTransfer(PoolName.KV, host_indices=torch.empty(0), keys=[])

        def fake_set(transfers, extra):
            return {PoolName.KV: [k != "k2" for k in transfers[0].keys]}

        linker.storage.batch_set_v2.side_effect = fake_set
        for i in range(5):
            t = PoolTransfer(
                PoolName.KV, host_indices=torch.tensor([i]), keys=[f"k{i}"]
            )
            linker.offload_queue.put(([t], 1, ready, None))
        linker.offload_queue.put(None)
        linker.offload_thread_func()

        self.assertEqual(
            [linker.pop_completed_offload() for _ in range(5)],
            [True, True, False, True, True],
        )
        self.assertEqual(linker.stats["offload"], 4)

        # Interleaved empty shard-rank tasks stay ordered around partial failure.
        linker.offload_queue.put(([empty], 0, ready, None))
        linker.offload_queue.put(
            (
                [
                    PoolTransfer(
                        PoolName.KV, host_indices=torch.tensor([0]), keys=["k2"]
                    )
                ],
                1,
                ready,
                None,
            )
        )
        linker.offload_queue.put(([empty], 0, ready, None))
        linker.offload_queue.put(
            (
                [
                    PoolTransfer(
                        PoolName.KV, host_indices=torch.tensor([1]), keys=["k3"]
                    )
                ],
                1,
                ready,
                None,
            )
        )
        linker.offload_queue.put(None)
        linker.offload_thread_func()
        self.assertEqual(
            [linker.pop_completed_offload() for _ in range(4)],
            [True, False, True, True],
        )

    def test_isolates_failed_readiness_event_and_writes_ready_tasks(self):
        linker = self._make_linker()
        calls = []

        def fake_set(transfers, extra):
            calls.append((list(transfers[0].keys), transfers[0].host_indices.clone()))
            return {t.name: [True] * len(t.keys) for t in transfers}

        linker.storage.batch_set_v2.side_effect = fake_set

        def fail_sync():
            raise RuntimeError("event sync failed")

        # Middle task readiness failure excludes only that task; others still coalesce.
        for i in range(3):
            ready = SimpleNamespace(synchronize=fail_sync if i == 1 else (lambda: None))
            t = PoolTransfer(
                PoolName.KV, host_indices=torch.tensor([i]), keys=[f"k{i}"]
            )
            linker.offload_queue.put(([t], 1, ready, None))
        linker.offload_queue.put(None)
        with self.assertLogs(
            "sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker",
            level="ERROR",
        ):
            linker.offload_thread_func()

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], ["k0", "k2"])
        self.assertTrue(torch.equal(calls[0][1], torch.tensor([0, 2])))
        self.assertEqual(
            [linker.pop_completed_offload() for _ in range(3)], [True, False, True]
        )
        self.assertEqual(linker.stats["offload"], 2)

        # Last task readiness failure still synchronizes and writes earlier ready tasks.
        calls.clear()
        synced = []
        for i in range(3):
            ready = SimpleNamespace(
                synchronize=(
                    fail_sync if i == 2 else (lambda idx=i: synced.append(idx))
                )
            )
            t = PoolTransfer(
                PoolName.KV, host_indices=torch.tensor([10 + i]), keys=[f"m{i}"]
            )
            linker.offload_queue.put(([t], 1, ready, None))
        linker.offload_queue.put(None)
        with self.assertLogs(
            "sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker",
            level="ERROR",
        ):
            linker.offload_thread_func()

        self.assertEqual(synced, [0, 1])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], ["m0", "m1"])
        self.assertTrue(torch.equal(calls[0][1], torch.tensor([10, 11])))
        self.assertEqual(
            [linker.pop_completed_offload() for _ in range(3)], [True, True, False]
        )
        self.assertEqual(linker.stats["offload"], 4)

        # Duplicate key on an unready task must not shadow a ready task's buffer.
        calls.clear()
        for idx, sync_fn in enumerate((fail_sync, lambda: None)):
            t = PoolTransfer(
                PoolName.KV,
                host_indices=torch.tensor([100 * (idx + 1)]),
                keys=["dup"],
            )
            linker.offload_queue.put(
                ([t], 1, SimpleNamespace(synchronize=sync_fn), None)
            )
        linker.offload_queue.put(None)
        with self.assertLogs(
            "sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker",
            level="ERROR",
        ):
            linker.offload_thread_func()

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], ["dup"])
        self.assertTrue(torch.equal(calls[0][1], torch.tensor([200])))
        self.assertEqual(
            [linker.pop_completed_offload() for _ in range(2)], [False, True]
        )
        self.assertEqual(linker.stats["offload"], 5)

    def test_skips_write_when_all_readiness_events_fail(self):
        linker = self._make_linker()

        def fail_sync():
            raise RuntimeError("event sync failed")

        bad_ready = SimpleNamespace(synchronize=fail_sync)
        for i in range(2):
            t = PoolTransfer(
                PoolName.KV, host_indices=torch.tensor([i]), keys=[f"k{i}"]
            )
            linker.offload_queue.put(([t], 1, bad_ready, None))
        linker.offload_queue.put(None)
        with self.assertLogs(
            "sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker",
            level="ERROR",
        ):
            linker.offload_thread_func()

        linker.storage.batch_set_v2.assert_not_called()
        self.assertEqual(
            [linker.pop_completed_offload() for _ in range(2)], [False, False]
        )
        self.assertEqual(linker.stats["offload"], 0)
        self.assertEqual(linker.offload_queue.unfinished_tasks, 0)

        # Single-task fast path also fails cleanly without invoking storage.
        t = PoolTransfer(PoolName.KV, host_indices=torch.tensor([0]), keys=["solo"])
        linker.offload_queue.put(([t], 1, bad_ready, None))
        linker.offload_queue.put(None)
        with self.assertLogs(
            "sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker",
            level="ERROR",
        ):
            linker.offload_thread_func()

        linker.storage.batch_set_v2.assert_not_called()
        self.assertFalse(linker.pop_completed_offload())
        self.assertEqual(linker.stats["offload"], 0)
        self.assertEqual(linker.offload_queue.unfinished_tasks, 0)

        # Ready empty shard-rank task + failed active task skips empty write and keeps order.
        empty = PoolTransfer(PoolName.KV, host_indices=torch.empty(0), keys=[])
        ok_ready = SimpleNamespace(synchronize=lambda: None)
        linker.offload_queue.put(([empty], 0, ok_ready, None))
        linker.offload_queue.put(([t], 1, bad_ready, None))
        linker.offload_queue.put(None)
        with self.assertLogs(
            "sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker",
            level="ERROR",
        ):
            linker.offload_thread_func()

        linker.storage.batch_set_v2.assert_not_called()
        self.assertEqual(
            [linker.pop_completed_offload() for _ in range(2)], [True, False]
        )
        self.assertEqual(linker.stats["offload"], 1)
        self.assertEqual(linker.offload_queue.unfinished_tasks, 0)


class TestStorageSharing(CustomTestCase):
    def test_replicated_pools_share_one_key_and_one_writer(self):
        writers = {}
        for rank in range(8):
            suffixes, offload, tp_shared = _sharing(tp_rank=rank, tp_size=8)
            self.assertEqual(tp_shared, _REPLICATED)
            self.assertEqual(
                suffixes, dict.fromkeys(_REPLICATED, "tpshared_v1_cp0_pp0")
            )
            writers[rank] = offload
        self.assertEqual(writers[0], _REPLICATED | {PoolName.MAMBA})
        for rank in range(1, 8):
            self.assertEqual(writers[rank], {PoolName.MAMBA})

    def test_each_cp_rank_keeps_its_own_shared_object(self):
        for cp in range(2):
            suffixes, _, _ = _sharing(tp_rank=1, tp_size=2, attn_cp_rank=cp)
            self.assertEqual(suffixes[PoolName.KV], f"tpshared_v1_cp{cp}_pp0")

    def test_dcp_keys_each_rank_and_the_first_block_writes(self):
        for rank in range(16):
            suffixes, offload, _ = _sharing(tp_rank=rank, tp_size=16, dcp_size=8)
            self.assertEqual(
                suffixes,
                dict.fromkeys(_REPLICATED, f"tpshared_v1_dcp8r{rank % 8}_cp0_pp0"),
            )
            self.assertEqual(
                offload,
                _REPLICATED | {PoolName.MAMBA} if rank < 8 else {PoolName.MAMBA},
            )

    def test_non_owner_rank_offloads_nothing(self):
        _, offload, _ = _sharing(tp_rank=3, tp_size=8, offload_owner=False)
        self.assertEqual(offload, set())


if __name__ == "__main__":
    unittest.main()
