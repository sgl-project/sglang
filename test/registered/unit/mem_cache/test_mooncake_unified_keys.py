"""MooncakeStore under the unified key scheme: one object per grid chunk.

The fake store copies real bytes through the pointers MooncakeStore hands it,
so these tests check what lands in the reader's page blocks, not just keys.
"""

import ctypes
import types
import unittest
from unittest.mock import patch

import torch

from sglang.srt.mem_cache.hicache_key_scheme import plan_unified_kv, plan_unified_mamba
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorageConfig,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.pool_host.base import HostKVCache
from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost
from sglang.srt.mem_cache.pool_host.page_unified import PageUnifiedLayout
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

PAGE_SIZE = 4
LAYERS = 4
TOTAL_KV_HEADS = 4
HEAD_DIM = 8
PAGES = 3


class _FakeCluster:
    """Objects shared by every client, like one mooncake_master."""

    def __init__(self):
        self.objects = {}


def _fake_store_class(cluster):
    class FakeMooncakeDistributedStore:
        def setup(self, *args, **kwargs):
            return 0

        def register_buffer(self, ptr, size):
            return 0

        def put(self, key, value, *args):
            cluster.objects[key] = bytes(value)
            return 0

        def is_exist(self, key):
            return 1 if key in cluster.objects else 0

        def get(self, key):
            return cluster.objects.get(key)

        def batch_is_exist(self, keys):
            return [1 if key in cluster.objects else 0 for key in keys]

        def batch_put_from(self, keys, ptrs, sizes, *config):
            for key, ptr, size in zip(keys, ptrs, sizes):
                cluster.objects.setdefault(key, ctypes.string_at(ptr, size))
            return [0] * len(keys)

        def batch_get_into(self, keys, ptrs, sizes):
            results = []
            for key, ptr, size in zip(keys, ptrs, sizes):
                data = cluster.objects.get(key)
                # Like Mooncake: only a buffer smaller than the object fails; a
                # larger one takes the object and reports the object's size.
                if data is None or len(data) > size:
                    results.append(-1)
                    continue
                ctypes.memmove(ptr, data, len(data))
                results.append(len(data))
            return results

        def batch_put_from_multi_buffers(self, keys, ptrs, sizes, *config):
            for key, parts, lengths in zip(keys, ptrs, sizes):
                data = b"".join(ctypes.string_at(p, n) for p, n in zip(parts, lengths))
                cluster.objects.setdefault(key, data)
            return [0] * len(keys)

        def batch_get_into_multi_buffers(self, keys, ptrs, sizes):
            results = []
            for key, parts, lengths in zip(keys, ptrs, sizes):
                data = cluster.objects.get(key)
                if data is None or len(data) > sum(lengths):
                    results.append(-1)
                    continue
                results.append(len(data))
                for ptr, length in zip(parts, lengths):
                    ctypes.memmove(ptr, data, min(length, len(data)))
                    data = data[length:]
            return results

    return FakeMooncakeDistributedStore


class _ReplicateConfig:
    def __init__(self):
        self.group_ids = None


def _fake_mooncake_modules(cluster):
    mooncake = types.ModuleType("mooncake")
    store = types.ModuleType("mooncake.store")
    store.MooncakeDistributedStore = _fake_store_class(cluster)
    store.ReplicateConfig = _ReplicateConfig
    return {"mooncake": mooncake, "mooncake.store": store}


class _UnifiedHostPool:
    """The page_unified host pool surface MooncakeStore reads, on a CPU buffer."""

    _page_ids = HostKVCache._page_ids
    get_page_buffer_meta = HostKVCache._page_unified_buffer_meta

    def __init__(self, layout):
        self.page_unified_layout = layout
        self.page_size = layout.page_size
        self.layout = "page_unified"
        self.kv_buffer = torch.zeros(layout.page_dims(PAGES), dtype=torch.bfloat16)

    def get_ksize_per_token(self):
        # Like the real pools: MHA reports K alone, MLA its whole latent row.
        layout = self.page_unified_layout
        return layout.bytes_per_page // layout.components // self.page_size


def _chunk_keys(cluster):
    # Every store instance also puts one warmup object at construction.
    return sorted(key for key in cluster.objects if "warmup" not in key)


def _page_indices(pages):
    return torch.tensor(
        [page * PAGE_SIZE + offset for page in pages for offset in range(PAGE_SIZE)]
    )


class _Rank:
    """One attention-TP rank of a PP stage: plan, page_unified pool and store."""

    def __init__(
        self,
        cluster,
        *,
        mla,
        tp_rank,
        tp_size,
        head_partition,
        layer_partition=2,
        start_layer=0,
        end_layer=LAYERS,
        pp_rank=0,
        pp_size=1,
        swa=False,
    ):
        local_heads = 1 if mla else TOTAL_KV_HEADS // tp_size
        groups = 1 if mla else local_heads // head_partition
        self.start_layer = start_layer
        self.end_layer = end_layer
        self.layout = PageUnifiedLayout(
            page_size=PAGE_SIZE,
            layer_num=end_layer - start_layer,
            head_num=local_heads,
            head_group_num=groups,
            head_dim=HEAD_DIM,
            itemsize=2,
            is_mla=mla,
        )
        plan_args = dict(
            model_id="org/model",
            dtype="bfloat16",
            page_size=PAGE_SIZE,
            rank_replicated=mla,
            local_kv_heads=0 if mla else local_heads,
            attn_tp_rank=tp_rank,
            attn_tp_size=tp_size,
            attn_cp_size=1,
            start_layer=start_layer,
            end_layer=end_layer,
            is_final_stage=pp_rank == pp_size - 1,
            head_group=None if mla else head_partition,
            layer_partition=layer_partition,
        )
        self.plan = plan_unified_kv(**plan_args)
        self.first_head = tp_rank * local_heads
        self.pool = _UnifiedHostPool(self.layout)
        if swa:
            self.swa_plan = plan_unified_kv(**plan_args, object_tag="swa")
            self.swa_pool = _UnifiedHostPool(self.layout)
        config = HiCacheStorageConfig(
            tp_rank=tp_rank,
            tp_size=tp_size,
            pp_rank=pp_rank,
            pp_size=pp_size,
            attn_cp_rank=0,
            attn_cp_size=1,
            is_mla_model=mla,
            enable_storage_metrics=False,
            is_page_first_layout=False,
            model_name="org/model",
            extra_config={
                "master_server_address": "127.0.0.1:50051",
                "check_server": False,
                "global_segment_size": 0,
            },
            unified_suffixes=self.plan.suffixes,
            unified_chunk_spans=self.plan.chunk_spans(self.layout),
        )
        with patch.dict("sys.modules", _fake_mooncake_modules(cluster)):
            from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
                MooncakeStore,
            )

            self.store = MooncakeStore(config)
        self.store.register_mem_pool_host(self.pool)
        if swa:
            self.store.register_unified_sidecar(
                "swa", self.swa_plan.suffixes, self.swa_plan.chunk_spans(self.layout)
            )
            self.store.register_mem_host_pool_v2(self.swa_pool, PoolName.SWA)

    def fill_from(self, logical, host_pages, pool=None):
        """Lay logical KV pages out the way this rank's write-back would."""
        pool = pool or self.pool
        for host_page, page in zip(host_pages, logical):
            pool.kv_buffer[host_page] = self.expected_page(page)

    def expected_page(self, page):
        """This rank's slice of one logical page in page_unified byte order."""
        layout = self.layout
        page = page[self.start_layer : self.end_layer]
        if layout.is_mla:
            return page
        # page: (layer, 2, page_size, total_heads, dim) -> this rank's heads,
        # then (group, layer, 2, page_size, heads_in_group, dim).
        heads = page[:, :, :, self.first_head : self.first_head + layout.head_num]
        return heads.reshape(
            layout.layer_num,
            2,
            PAGE_SIZE,
            layout.head_group_num,
            layout.heads_per_group,
            HEAD_DIM,
        ).permute(3, 0, 1, 2, 4, 5)


def _logical_pages(mla, count):
    generator = torch.Generator().manual_seed(20261021)
    shape = (
        (LAYERS, PAGE_SIZE, HEAD_DIM)
        if mla
        else (LAYERS, 2, PAGE_SIZE, TOTAL_KV_HEADS, HEAD_DIM)
    )
    return [
        torch.randn(shape, generator=generator).to(torch.bfloat16) for _ in range(count)
    ]


class TestMooncakeUnifiedKeys(CustomTestCase):
    def test_tp2_writers_fill_a_tp1_readers_page_blocks(self):
        """Cross-TP reuse at the byte level: TP2's chunks tile TP1's pages.

        The reader sees no hit until both writers' head groups exist, then
        reassembles every page block bit-exactly at its own host pages.
        """
        cluster = _FakeCluster()
        writers = [
            _Rank(cluster, mla=False, tp_rank=r, tp_size=2, head_partition=1)
            for r in range(2)
        ]
        reader = _Rank(cluster, mla=False, tp_rank=0, tp_size=1, head_partition=1)
        keys = ["page0", "page1"]
        logical = _logical_pages(mla=False, count=len(keys))

        writers[0].fill_from(logical, host_pages=[0, 1])
        self.assertEqual(
            writers[0].store.batch_set_v1(keys, _page_indices([0, 1])), [True, True]
        )
        # Half the head groups are not a hit for a reader that needs all of them.
        self.assertEqual(reader.store.batch_exists(keys), 0)
        self.assertEqual(writers[0].store.batch_exists(keys), 2)

        writers[1].fill_from(logical, host_pages=[2, 0])
        self.assertEqual(
            writers[1].store.batch_set_v1(keys, _page_indices([2, 0])), [True, True]
        )
        self.assertEqual(reader.store.batch_exists(keys), 2)
        # Per page: 2 writers x 2 layer ranges x 2 one-head groups each.
        self.assertEqual(len(_chunk_keys(cluster)), len(keys) * 2 * 2 * 2)

        self.assertEqual(
            reader.store.batch_get_v1(keys, _page_indices([2, 1])), [True, True]
        )
        for host_page, page in zip([2, 1], logical):
            self.assertTrue(
                torch.equal(
                    reader.pool.kv_buffer[host_page], reader.expected_page(page)
                )
            )

    def test_mla_chunks_are_shared_across_tp_and_pp_splits(self):
        """MLA chunks name absolute layer ranges, not a TP size or PP stage.

        A reader with no PP split needs both stages' chunks for a hit, and
        lands each stage's layers at its own local offsets.
        """
        cluster = _FakeCluster()
        stages = [
            _Rank(
                cluster,
                mla=True,
                tp_rank=0,
                tp_size=2,
                head_partition=None,
                start_layer=start,
                end_layer=end,
                pp_rank=pp_rank,
                pp_size=2,
            )
            for pp_rank, (start, end) in enumerate([(0, 2), (2, LAYERS)])
        ]
        reader = _Rank(cluster, mla=True, tp_rank=1, tp_size=4, head_partition=None)
        logical = _logical_pages(mla=True, count=1)

        stages[0].fill_from(logical, host_pages=[1])
        self.assertEqual(
            stages[0].store.batch_set_v1(["p"], _page_indices([1])), [True]
        )
        self.assertEqual(reader.store.batch_exists(["p"]), 0)

        stages[1].fill_from(logical, host_pages=[2])
        self.assertEqual(
            stages[1].store.batch_set_v1(["p"], _page_indices([2])), [True]
        )
        self.assertEqual(
            _chunk_keys(cluster),
            sorted(f"org-model_p_{suffix}" for suffix in reader.plan.suffixes),
        )
        self.assertEqual(reader.store.batch_exists(["p"]), 1)
        self.assertEqual(reader.store.batch_get_v1(["p"], _page_indices([0])), [True])
        self.assertTrue(torch.equal(reader.pool.kv_buffer[0], logical[0]))

    def test_keys_name_chunks_not_ranks(self):
        cluster = _FakeCluster()
        rank = _Rank(cluster, mla=False, tp_rank=1, tp_size=2, head_partition=1)
        rank.store.batch_set_v1(["p"], _page_indices([0]))
        stored = _chunk_keys(cluster)
        self.assertEqual(
            stored,
            sorted(f"org-model_p_{suffix}" for suffix in rank.plan.suffixes),
        )
        self.assertTrue(all(key.endswith(("_H2", "_H3")) for key in stored))

    def test_a_missing_chunk_fails_its_page_and_ends_the_prefix(self):
        cluster = _FakeCluster()
        rank = _Rank(cluster, mla=False, tp_rank=0, tp_size=1, head_partition=2)
        keys = ["p0", "p1", "p2"]
        rank.store.batch_set_v1(keys, _page_indices([0, 1, 2]))
        del cluster.objects[f"org-model_p1_{rank.plan.suffixes[-1]}"]
        self.assertEqual(rank.store.batch_exists(keys), 1)
        self.assertEqual(
            rank.store.batch_get_v1(keys, _page_indices([0, 1, 2])),
            [True, False, True],
        )

    def test_a_short_chunk_object_fails_its_page(self):
        """Mooncake fills a larger buffer from a shorter object and reports
        success; the page must miss, or the rest of the span keeps stale bytes.
        """
        cluster = _FakeCluster()
        rank = _Rank(cluster, mla=False, tp_rank=0, tp_size=1, head_partition=2)
        keys = ["p0", "p1"]
        rank.store.batch_set_v1(keys, _page_indices([0, 1]))
        short_key = f"org-model_p0_{rank.plan.suffixes[0]}"
        cluster.objects[short_key] = cluster.objects[short_key][:-16]
        self.assertEqual(
            rank.store.batch_get_v1(keys, _page_indices([0, 1])), [False, True]
        )

    def test_conv_checkpoint_cross_tp(self):
        cluster = _FakeCluster()
        logical = torch.arange(2 * 3 * 8, dtype=torch.int32).reshape(2, 3, 8)

        def state_rank(rank, tp):
            client = _Rank(
                cluster, mla=False, tp_rank=rank, tp_size=tp, head_partition=1
            )
            pool = object.__new__(MambaPoolHost)
            pool.layout, pool.page_size, pool.num_mamba_layers = "page_first", 1, 2
            pool.temporal_dtype = pool.conv_dtype = logical.dtype
            pool.temporal_buffer, pool.temporal_state_elem_size = torch.empty(0), 0
            # A sharded KV conv and a replicated output conv, at distinct offsets.
            pool.conv_state_shapes = [(3, 8 // tp), (3, 8)]
            pool.conv_state_elem_sizes = [
                rows * width for rows, width in pool.conv_state_shapes
            ]
            pool.conv_buffer = [
                torch.zeros(2, 2, 1, *s, dtype=logical.dtype)
                for s in pool.conv_state_shapes
            ]
            entry = types.SimpleNamespace(
                host_pool=pool,
                device_pool=types.SimpleNamespace(
                    conv_storage_channels=((8, 2), (8, 2)),
                    mamba_layer_ids=[1, 3],
                ),
            )
            parallel = types.SimpleNamespace(attn_tp_size=tp, attn_tp_rank=rank)
            suffixes, spans = plan_unified_mamba(
                entry,
                model_name="org/model",
                page_size=PAGE_SIZE,
                parallel=parallel,
                attn_cp_size=1,
            )
            client.store.register_unified_sidecar("mamba", suffixes, spans)
            client.store.register_mem_host_pool_v2(pool, PoolName.MAMBA)
            return client.store, pool

        def transfer(slot):
            return PoolTransfer(
                name=PoolName.MAMBA, keys=["p"], host_indices=torch.tensor([slot])
            )

        for rank in range(2):
            store, pool = state_rank(rank, 2)
            pool.conv_buffer[0][1, :, 0] = logical.chunk(2, dim=-1)[rank]
            pool.conv_buffer[1][1, :, 0] = logical + 77
            self.assertEqual(store.batch_set_v2([transfer(1)])[PoolName.MAMBA], [True])
        store, pool = state_rank(0, 1)
        self.assertEqual(store.batch_get_v2([transfer(0)])[PoolName.MAMBA], [True])
        self.assertTrue(torch.equal(pool.conv_buffer[0][0, :, 0], logical))
        self.assertTrue(torch.equal(pool.conv_buffer[1][0, :, 0], logical + 77))
        key = next(key for key in cluster.objects if "_C0_D0" in key)
        cluster.objects[key] = cluster.objects[key][:-4]
        self.assertEqual(store.batch_get_v2([transfer(0)])[PoolName.MAMBA], [False])

    def test_swa_sidecar_chunks_are_shared_across_tp_splits(self):
        cluster = _FakeCluster()
        writers = [
            _Rank(cluster, mla=False, tp_rank=r, tp_size=2, head_partition=1, swa=True)
            for r in range(2)
        ]
        reader = _Rank(
            cluster, mla=False, tp_rank=0, tp_size=1, head_partition=1, swa=True
        )
        keys = ["p0", "p1"]
        logical = _logical_pages(mla=False, count=2 * len(keys))
        kv_pages, swa_pages = logical[: len(keys)], logical[len(keys) :]

        for writer, host_pages in zip(writers, ([0, 1], [2, 0])):
            writer.fill_from(kv_pages, host_pages)
            writer.fill_from(swa_pages, host_pages, pool=writer.swa_pool)
            indices = _page_indices(host_pages)
            self.assertEqual(writer.store.batch_set_v1(keys, indices), [True, True])
            transfer = PoolTransfer(name=PoolName.SWA, keys=keys, host_indices=indices)
            self.assertEqual(
                writer.store.batch_set_v2([transfer])[PoolName.SWA], [True, True]
            )

        swa_keys = [key for key in _chunk_keys(cluster) if "_swa_" in key]
        self.assertEqual(len(swa_keys), len(keys) * 2 * 2 * 2)
        self.assertEqual(
            sorted(swa_keys),
            sorted(
                f"org-model_{key}_{suffix}"
                for key in keys
                for suffix in reader.swa_plan.suffixes
            ),
        )
        indices = _page_indices([2, 1])
        transfer = PoolTransfer(name=PoolName.SWA, keys=keys, host_indices=indices)
        self.assertEqual(
            reader.store.batch_get_v2([transfer])[PoolName.SWA], [True, True]
        )
        for host_page, page in zip([2, 1], swa_pages):
            self.assertTrue(
                torch.equal(
                    reader.swa_pool.kv_buffer[host_page], reader.expected_page(page)
                )
            )

    def test_a_short_swa_chunk_object_fails_its_page(self):
        cluster = _FakeCluster()
        rank = _Rank(
            cluster, mla=False, tp_rank=0, tp_size=1, head_partition=2, swa=True
        )
        keys = ["p0", "p1"]
        indices = _page_indices([0, 1])
        transfer = PoolTransfer(name=PoolName.SWA, keys=keys, host_indices=indices)
        rank.store.batch_set_v2([transfer])
        short_key = f"org-model_p0_{rank.swa_plan.suffixes[0]}"
        cluster.objects[short_key] = cluster.objects[short_key][:-16]
        self.assertEqual(
            rank.store.batch_get_v2([transfer])[PoolName.SWA], [False, True]
        )

    def test_backup_metrics_count_pages_and_bytes(self):
        """Backups report the pages touched and the bytes put, not chunk counts.

        A ragged final layer range makes chunks unequal, so rewriting only the
        evicted short chunks moves far less than their share of a page.
        """
        cluster = _FakeCluster()
        rank = _Rank(
            cluster,
            mla=False,
            tp_rank=0,
            tp_size=1,
            head_partition=2,
            layer_partition=3,
        )
        rank.store.enable_storage_metrics = True
        keys = ["p0", "p1"]
        short_chunks = [suffix for suffix in rank.plan.suffixes if "_L3-4_" in suffix]
        with patch("time.perf_counter", side_effect=[0.0, 1.0, 1.0, 2.0]):
            rank.store.batch_set_v1(keys, _page_indices([0, 1]))
            for suffix in short_chunks:
                del cluster.objects[f"org-model_p1_{suffix}"]
            rank.store.batch_set_v1(keys, _page_indices([0, 1]))
        self.assertEqual(rank.store.backup_pgs, [2, 1])
        self.assertEqual(
            rank.store.backup_bandwidth,
            [
                2 * rank.layout.bytes_per_page / (1 << 30),
                len(short_chunks) * rank.layout.layer_bytes / (1 << 30),
            ],
        )


if __name__ == "__main__":
    unittest.main()
