import itertools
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
from sglang.srt.mem_cache.storage.mooncake_store.minimax_index import configure_index
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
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


class TestMiniMaxIndexSharing(CustomTestCase):
    @staticmethod
    def _entry():
        slab = torch.arange(24, dtype=torch.uint8).reshape(2, 3, 4)
        return SimpleNamespace(
            tp_replicated=False,
            placement=None,
            page_size=128,
            objects_per_page=1,
            dcp_sharded=False,
            _rows=lambda indices: indices[::128].div(128, rounding_mode="floor").tolist(),
            device_pool=SimpleNamespace(
                slab=slab,
                head_num=1,
                head_dim=128,
                layer_num=2,
                row_bytes=4,
                is_minimax_m3_nvfp4_index=True,
            ),
        )

    @staticmethod
    def _configure(entry, rank, mode, *, split=False, plain_tp=True):
        config = SimpleNamespace(
            master_address_for_rank=lambda r: "shared",
            tenant_id="test",
            standalone_storage=False,
        )
        storage = SimpleNamespace(config=config, config_prefix="test")

        def gather(peers, local, group):
            peers[:] = [local] * 4
            if split:
                peers[2] = ("other", *local[1:])

        with patch.object(torch.distributed, "all_gather_object", side_effect=gather):
            return configure_index(
                mode,
                entry,
                storage,
                tp_rank=rank,
                tp_size=4,
                tp_group=None,
                plain_tp=plain_tp,
            )

    def test_one_index_writer_four_private_kv_and_draft_writers(self):
        for rank in range(4):
            index = self._entry()
            self._configure(index, rank, "shared")
            private = {PoolName.KV, PoolName.DRAFT}
            pools = {name: self._entry() for name in private}
            pools[PoolName.INDEXER] = index
            suffixes, writers, shared = _storage_sharing(
                pools,
                rank_replicated=False,
                tp_rank=rank,
                tp_size=4,
                attn_cp_rank=0,
                pp_rank=0,
                offload_owner=True,
                dcp_size=1,
                dcp_rank=0,
            )
            self.assertEqual(shared, {PoolName.INDEXER})
            self.assertEqual(suffixes, {PoolName.INDEXER: "tpshared_v1_cp0_pp0"})
            self.assertEqual(writers, private | shared if rank == 0 else private)

    def test_reject_incompatible_layout_or_disjoint_masters(self):
        entry = self._entry()
        for kwargs in ({"plain_tp": False}, {"split": True}):
            with self.assertRaises(ValueError):
                self._configure(entry, 0, "shared", **kwargs)
        entry.device_pool.head_num = 2
        with self.assertRaises(ValueError):
            self._configure(entry, 0, "shared")
        self.assertFalse(entry.tp_replicated)

    def test_audit_covers_all_layers_and_is_independent_of_page_location(self):
        entry = self._entry()
        slab = entry.device_pool.slab
        slab[:, 2, :] = slab[:, 0, :]

        def digest(page):
            audit = self._configure(entry, 1, "audit", split=True)
            transfer = PoolTransfer(
                PoolName.INDEXER,
                host_indices=torch.arange(128) + 128 * page,
                keys=["a"],
            )
            with self.assertLogs(audit.__class__.__module__, level="INFO") as logs:
                audit.record(transfer)
                audit.record(transfer)
            self.assertEqual(len(logs.output), 1)
            self.assertIn("bytes=8", logs.output[0])
            return logs.output[0].split("digest=")[1]

        self.assertEqual(digest(0), digest(2))
        slab[-1, 2, -1] ^= 1
        self.assertNotEqual(digest(0), digest(2))
        self.assertFalse(entry.tp_replicated)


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
    def test_offloads_owning_no_pages_ack_in_queue_order(self):
        linker = MooncakeDirectLinker.__new__(MooncakeDirectLinker)
        linker.offload_queue, linker.offload_results = Queue(), Queue()
        linker.stats = {"offload": 0}
        linker.storage = MagicMock()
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
