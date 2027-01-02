import itertools
import threading
import unittest
from collections import Counter, deque
from queue import Queue
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
    DevicePoolEntry,
    DevicePoolGroup,
    _build_dsa_device_pool_group,
)
from sglang.srt.mem_cache.storage.mooncake_store import mooncake_direct_linker
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
    MooncakeDirectLinker,
    _storage_sharing,
    _storage_suffix,
)
from sglang.srt.mem_cache.unified_cache.linker_mla_dedup import (
    LinkerMLADedupBroadcaster,
)
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import TransferReady
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

_REPLICATED = {PoolName.KV, PoolName.INDEXER, PoolName.DRAFT}


def _sharing(dcp_size=1, **kwargs):
    pools = {
        name: SimpleNamespace(
            tp_replicated=name in _REPLICATED,
            cp_replicated=False,
            dcp_sharded=dcp_size > 1 and name in _REPLICATED,
        )
        for name in (*_REPLICATED, PoolName.MAMBA)
    }
    args = dict(
        rank_replicated=False,
        tp_rank=0,
        tp_size=1,
        attn_cp_rank=0,
        attn_cp_size=1,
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
            suffixes, offload, tp_shared, _ = _sharing(tp_rank=rank, tp_size=8)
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
            suffixes, _, _, _ = _sharing(tp_rank=1, tp_size=2, attn_cp_rank=cp)
            self.assertEqual(suffixes[PoolName.KV], f"tpshared_v1_cp{cp}_pp0")

    def test_single_tp_rank_or_replicated_group_keeps_group_keys(self):
        for kwargs in ({"tp_size": 1}, {"rank_replicated": True, "tp_size": 8}):
            suffixes, offload, tp_shared, cp_shared = _sharing(**kwargs)
            self.assertEqual((suffixes, tp_shared), ({}, set()))
            self.assertFalse(cp_shared)
            self.assertEqual(offload, _REPLICATED | {PoolName.MAMBA})

    def test_dcp_keys_each_rank_and_the_first_block_writes(self):
        for rank in range(16):
            suffixes, offload, _, _ = _sharing(tp_rank=rank, tp_size=16, dcp_size=8)
            self.assertEqual(
                suffixes,
                dict.fromkeys(_REPLICATED, f"tpshared_v1_dcp8r{rank % 8}_cp0_pp0"),
            )
            self.assertEqual(
                offload,
                _REPLICATED | {PoolName.MAMBA} if rank < 8 else {PoolName.MAMBA},
            )

    def test_non_owner_rank_offloads_nothing(self):
        _, offload, _, _ = _sharing(tp_rank=3, tp_size=8, offload_owner=False)
        self.assertEqual(offload, set())

    def test_dsv41_cp_rank_storage_has_one_writer_for_each_shared_key(self):
        """CP peers restore the same full pages, but rank-local SWA stays distinct.

        A DSV4.1 CP8/attention-TP1 write previously persisted eight identical
        C1/C2 KV and index pools: every CP rank was an attention-TP owner.
        """
        replicated = {
            PoolName.DEEPSEEK_V4_C1,
            PoolName.DEEPSEEK_V4_C1_INDEXER,
            PoolName.DEEPSEEK_V4_C2,
            PoolName.DEEPSEEK_V4_C2_INDEXER,
        }
        pools = {
            name: SimpleNamespace(
                tp_replicated=False,
                dcp_sharded=False,
                cp_replicated=name in replicated,
            )
            for name in (*replicated, PoolName.SWA)
        }

        for cp_size in (1, 4, 8):
            with self.subTest(cp_size=cp_size):
                written = Counter()
                readable = set()
                for cp_rank in range(cp_size):
                    args = dict(
                        rank_replicated=True,
                        tp_rank=0,
                        tp_size=1,
                        attn_cp_rank=cp_rank,
                        attn_cp_size=cp_size,
                        pp_rank=2,
                        offload_owner=True,
                        dcp_size=1,
                        dcp_rank=0,
                    )
                    suffixes, owners, _, _ = _storage_sharing(pools, **args)
                    rank_suffix = _storage_suffix(
                        rank_replicated=True,
                        tp_rank=0,
                        attn_cp_rank=cp_rank,
                        pp_rank=2,
                    )
                    # Every physical object read by any CP rank must have
                    # exactly one writer, with rank-local windows immutably
                    # separate from the new versioned full-page namespace.
                    for name in pools:
                        key = (name, suffixes.get(name, rank_suffix))
                        readable.add(key)
                        if name in owners:
                            written[key] += 1
                        if name == PoolName.SWA or cp_size == 1:
                            self.assertEqual(key[1], rank_suffix)
                        else:
                            self.assertNotEqual(key[1], rank_suffix)
                    # Other attention TP ranks must not become CP writers.
                    _, non_owner, _, _ = _storage_sharing(
                        pools,
                        **(args | {"tp_rank": 1, "tp_size": 2, "offload_owner": False}),
                    )
                    self.assertFalse(non_owner)
                self.assertEqual(set(written), readable)
                self.assertEqual(set(written.values()), {1})
                self.assertEqual(len(written), len(replicated) + cp_size)
                if cp_size > 1:
                    for _, suffix in written:
                        if suffix.startswith("cpshared"):
                            self.assertIn(f"cp{cp_size}_pp2", suffix)

    def test_noop_offload_does_not_overtake_rank_local_write(self):
        """The rank-local write's failure must ACK its own radix node, not the next.

        A non-writer can still have a pending SWA offload when the next node
        contains only shared full pages. Keep even the no-op ACK in FIFO order.
        """

        def entry(name):
            return DevicePoolEntry(
                name=name,
                indices_from_pool=name,
                device_pool=None,
                components=[[torch.zeros((2, 4), dtype=torch.uint8)]],
                layer_mapping={0: 0},
                page_size=2,
                rows_are_pages=True,
                cp_replicated=name == PoolName.KV,
            )

        group = DevicePoolGroup(
            [entry(PoolName.KV), entry(PoolName.SWA)],
            num_layers=1,
            page_size=2,
            rank_replicated=True,
        )
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=None,
            token_to_kv_pool_allocator=SimpleNamespace(get_kvcache=lambda: None),
            page_size=2,
            attn_cp_rank=1,
            attn_cp_size=2,
        )
        entered, release = threading.Event(), threading.Event()

        def failed_write(transfers, extra_info):
            entered.set()
            release.wait(timeout=5)
            return {PoolName.SWA: [False]}

        storage = SimpleNamespace(
            store=SimpleNamespace(register_buffer=lambda ptr, size: 0),
            batch_set_v2=failed_write,
            close=lambda: None,
        )
        with (
            get_parallel().override(attn_dcp_size=1, attn_dcp_rank=0),
            get_context().override_server_args(
                hicache_storage_key_scheme="rank-suffix"
            ),
            patch.object(
                mooncake_direct_linker,
                "resolve_hybrid_device_pool_group",
                return_value=group,
            ),
            patch.object(mooncake_direct_linker, "device_module"),
        ):
            linker = MooncakeDirectLinker(
                SimpleNamespace(enable_linker_mla_dedup=False),
                params,
                components=(),
                storage=storage,
            )
        self.addCleanup(linker.close)
        linker.gc_frozen = True
        linker.record_transfer_ready = lambda: TransferReady(
            SimpleNamespace(synchronize=lambda: None)
        )
        self.assertEqual(linker.offload_pools, {PoolName.SWA})

        def transfer(name, key):
            return PoolTransfer(name=name, keys=[key], device_indices=torch.arange(2))

        try:
            self.assertTrue(
                linker.offload(
                    [transfer(PoolName.KV, "a"), transfer(PoolName.SWA, "a")]
                )
            )
            self.assertTrue(entered.wait(timeout=5))
            self.assertTrue(linker.offload([transfer(PoolName.KV, "b")]))
            self.assertEqual(linker.num_completed_offloads(), 0)
            release.set()
            self.assertFalse(linker.offload_results.get(timeout=5))
            self.assertTrue(linker.offload_results.get(timeout=5))
        finally:
            release.set()


if __name__ == "__main__":
    unittest.main()
