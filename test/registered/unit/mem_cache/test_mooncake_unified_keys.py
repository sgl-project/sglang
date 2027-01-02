"""MooncakeStore under the unified key scheme: one object per grid chunk.

The fake store copies real bytes through the pointers MooncakeStore hands it,
so these tests check what lands in the reader's page blocks, not just keys.
"""

import ctypes
import types
import unittest
from contextlib import nullcontext
from unittest.mock import patch

import torch

from sglang.srt.managers.cache_controller import storage_model_name
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.hicache_key_scheme import plan_unified_kv
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache import linker_staging
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import DevicePoolEntry
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, MLATokenToKVPool
from sglang.srt.mem_cache.pool_host.base import HostKVCache
from sglang.srt.mem_cache.pool_host.page_unified import PageUnifiedLayout
from sglang.srt.mem_cache.storage.mooncake_store import mooncake_direct_linker
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import TransferReady
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

PAGE_SIZE = 4
LAYERS = 4
TOTAL_KV_HEADS = 4
HEAD_DIM = 8
PAGES = 3
STORE_CONFIG = {
    "master_server_address": "127.0.0.1:50051",
    "check_server": False,
    "global_segment_size": 0,
}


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

        def batch_put_from_multi_buffers(self, keys, ptrs, sizes, *config):
            for key, key_ptrs, key_sizes in zip(keys, ptrs, sizes, strict=True):
                data = b"".join(
                    ctypes.string_at(ptr, size)
                    for ptr, size in zip(key_ptrs, key_sizes, strict=True)
                )
                cluster.objects.setdefault(key, data)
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

        def batch_get_into_multi_buffers(self, keys, ptrs, sizes):
            results = []
            for key, key_ptrs, key_sizes in zip(keys, ptrs, sizes, strict=True):
                data = cluster.objects.get(key)
                if data is None or len(data) > sum(key_sizes):
                    results.append(-1)
                    continue
                offset = 0
                for ptr, size in zip(key_ptrs, key_sizes, strict=True):
                    chunk = data[offset : offset + size]
                    ctypes.memmove(ptr, chunk, len(chunk))
                    offset += size
                results.append(len(data))
            return results

        def batch_get_session_start(self, keys):
            return [0 if key in cluster.objects else -1 for key in keys]

        def batch_get_session_end(self, keys):
            return 0

        def batch_get_into_multi_buffer_ranges(self, keys, ptrs, sizes, offsets):
            results = []
            for key, key_ptrs, key_sizes, key_offsets in zip(
                keys, ptrs, sizes, offsets, strict=True
            ):
                data = cluster.objects.get(key)
                if data is None or any(
                    offset + size > len(data)
                    for size, offset in zip(key_sizes, key_offsets, strict=True)
                ):
                    results.append(-1)
                    continue
                for ptr, size, offset in zip(
                    key_ptrs, key_sizes, key_offsets, strict=True
                ):
                    ctypes.memmove(ptr, data[offset : offset + size], size)
                results.append(sum(key_sizes))
            return results

    return FakeMooncakeDistributedStore


class _ReplicateConfig:
    def __init__(self):
        self.group_ids = None
        self.session_ids = None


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
        model_name="org/model",
        swa=False,
    ):
        local_heads = 1 if mla else TOTAL_KV_HEADS // tp_size
        groups = local_heads // (head_partition or local_heads)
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
            model_id=model_name,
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
        self.plan = plan_unified_kv(**plan_args, attention_type="full" if swa else None)
        self.first_head = tp_rank * local_heads
        self.pool = _UnifiedHostPool(self.layout)
        if swa:
            self.swa_plan = plan_unified_kv(**plan_args, attention_type="swa")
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
            model_name=model_name,
            extra_config=dict(STORE_CONFIG),
            unified_suffixes=self.plan.suffixes,
            unified_chunk_spans=self.plan.chunk_spans(self.layout),
        )
        with patch.dict("sys.modules", _fake_mooncake_modules(cluster)):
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

        self.assertEqual(
            _chunk_keys(cluster),
            sorted(
                f"org-model_{key}_{suffix}"
                for key in keys
                for plan in (reader.plan, reader.swa_plan)
                for suffix in plan.suffixes
            ),
        )
        indices = _page_indices([2, 1])
        transfer = PoolTransfer(name=PoolName.SWA, keys=keys, host_indices=indices)
        self.assertEqual(reader.store.batch_get_v1(keys, indices), [True, True])
        self.assertEqual(
            reader.store.batch_get_v2([transfer])[PoolName.SWA], [True, True]
        )
        for pool, pages in ((reader.pool, kv_pages), (reader.swa_pool, swa_pages)):
            for host_page, page in zip([2, 1], pages):
                self.assertTrue(
                    torch.equal(pool.kv_buffer[host_page], reader.expected_page(page))
                )
        del cluster.objects[f"org-model_p1_{reader.swa_plan.suffixes[-1]}"]
        window = PoolTransfer(
            name=PoolName.SWA, keys=keys[-1:], hit_policy=PoolHitPolicy.TRAILING_PAGES
        )
        self.assertEqual(reader.store.batch_exists(keys), 2)
        self.assertEqual(reader.store.batch_exists_v2(keys, [window]).kv_hit_pages, 1)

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


class _CPUMHAStagingLayout(linker_staging.PageUnifiedMHAStagingLayout):
    """CPU copies for the CUDA kernels. The linker still uses real staging slots."""

    def _validate(self):
        assert self.device.type == "cpu"

    def gather(self, view, pages):
        rows = _page_indices(pages.tolist())
        for layer, pair in enumerate(zip(self.k_buffers, self.v_buffers, strict=True)):
            for kv, buffer in enumerate(pair):
                dst = view[: len(pages), :, layer, kv].transpose(1, 2)
                dst.copy_(buffer[rows].reshape_as(dst))

    def scatter(self, view, rows, layers):
        count = len(rows) // self.page_size
        for index, layer in enumerate(layers):
            for kv, buffer in enumerate((self.k_buffers[layer], self.v_buffers[layer])):
                src = view[:count, :, index, kv].transpose(1, 2)
                buffer[rows] = src.reshape(len(rows), *buffer.shape[1:])


class TestMooncakeUnifiedLinker(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(linker_staging, "device_module"))
        self.enterContext(
            patch.object(
                linker_staging, "PageUnifiedMHAStagingLayout", _CPUMHAStagingLayout
            )
        )

    def _make_linker(self, cluster, *, mla, load_mode, head_partition):
        pool_kwargs = dict(
            size=PAGES * PAGE_SIZE,
            page_size=PAGE_SIZE,
            dtype=torch.bfloat16,
            layer_num=LAYERS,
            device="cpu",
            enable_memory_saver=False,
        )
        if mla:
            pool = MLATokenToKVPool(
                kv_lora_rank=4, qk_rope_head_dim=HEAD_DIM - 4, **pool_kwargs
            )
        else:
            pool = MHATokenToKVPool(
                head_num=TOTAL_KV_HEADS,
                head_dim=HEAD_DIM,
                kv_cache_layout="nhd",
                enable_alt_stream=False,
                **pool_kwargs,
            )
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=None,
            token_to_kv_pool_allocator=types.SimpleNamespace(get_kvcache=lambda: pool),
            page_size=PAGE_SIZE,
        )
        with (
            patch.dict("sys.modules", _fake_mooncake_modules(cluster)),
            get_context().override_server_args(
                served_model_name="org/model",
                hicache_storage_key_scheme="unified",
                hicache_storage_head_partition=head_partition,
            ),
            get_parallel().override(attn_tp_rank=0, attn_dcp_rank=0),
        ):
            linker = mooncake_direct_linker.MooncakeDirectLinker(
                types.SimpleNamespace(enable_linker_mla_dedup=False),
                params,
                components={ComponentType.FULL},
                extra_config={
                    **STORE_CONFIG,
                    "load_mode": load_mode,
                    "linker_load_layer_group": 2,
                    "linker_staging_mb": 1,
                },
            )
        self.addCleanup(linker.close)
        linker.record_transfer_ready = lambda: TransferReady(
            types.SimpleNamespace(synchronize=lambda: None)
        )
        linker.gc_frozen = True
        return linker, pool

    def _load(self, linker, transfer):
        if linker.load_mode == "prefetch":
            return linker.prefetch([transfer]).result(timeout=5)
        self.assertTrue(linker.load("request", [transfer]))
        return linker.finish_layer_wise_loading(linker.start_layer_wise_loading())

    # Two objects per read cap staging at one page of two head groups, so a
    # two-page transfer stages twice in every direction.
    @patch.object(mooncake_direct_linker, "MAX_RANGES_PER_READ", 2)
    def test_linker_and_hicache_exchange_canonical_page_bytes(self):
        for mla, head_partition, tp_size in (
            (False, 2, 2),
            (False, None, 1),
            (True, None, 1),
        ):
            for load_mode in ("prefetch", "layer_wise"):
                with self.subTest(
                    mla=mla, head_partition=head_partition, load_mode=load_mode
                ):
                    self._check_linker_round_trip(
                        mla=mla,
                        head_partition=head_partition,
                        tp_size=tp_size,
                        load_mode=load_mode,
                    )

    def _check_linker_round_trip(self, *, mla, head_partition, tp_size, load_mode):
        cluster = _FakeCluster()
        linker, pool = self._make_linker(
            cluster, mla=mla, load_mode=load_mode, head_partition=head_partition
        )
        hosts = [
            _Rank(
                cluster,
                mla=mla,
                tp_rank=rank,
                tp_size=tp_size,
                head_partition=head_partition,
                layer_partition=None,
                model_name=storage_model_name("org/model", HostKVCache, torch.bfloat16),
            )
            for rank in range(tp_size)
        ]
        keys = ["p0", "p1"]
        logical = _logical_pages(mla, count=len(keys))
        transfer = PoolTransfer(
            name=PoolName.KV, keys=keys, device_indices=_page_indices([2, 0])
        )
        for host in hosts:
            host.fill_from(logical, host_pages=[1, 2])
            self.assertEqual(
                host.store.batch_set_v1(keys, _page_indices([1, 2])), [True, True]
            )
        self.assertEqual(linker.lookup("request", [transfer]), [1, 2])
        self.assertTrue(self._load(linker, transfer))
        for page_no, page in zip([2, 0], logical, strict=True):
            rows = _page_indices([page_no])
            for layer in range(LAYERS):
                if mla:
                    self.assertTrue(
                        torch.equal(pool.kv_buffer[layer][rows, 0], page[layer])
                    )
                else:
                    self.assertTrue(
                        torch.equal(pool.k_buffer[layer][rows], page[layer, 0])
                    )
                    self.assertTrue(
                        torch.equal(pool.v_buffer[layer][rows], page[layer, 1])
                    )

        # Delete the host objects first. A write that only finds existing keys
        # would not prove that the linker emits the same bytes.
        expected = {key: cluster.objects.pop(key) for key in _chunk_keys(cluster)}
        self.assertTrue(linker.offload([transfer]))
        linker.offload_queue.join()
        self.assertTrue(linker.pop_completed_offload())
        self.assertEqual(
            {key: cluster.objects[key] for key in _chunk_keys(cluster)}, expected
        )

        last_key = _chunk_keys(cluster)[-1]
        del cluster.objects[last_key]
        self.assertEqual(linker.lookup("request", [transfer]), [1])
        cluster.objects[last_key] = expected[last_key][:-16]
        self.assertFalse(self._load(linker, transfer))

    def test_staged_linker_moves_one_range_per_object(self):
        """With two head groups per rank, every store call carries one range
        per object: whole objects for offload and prefetch, one layer group of
        each object for layer-wise loads."""
        for load_mode in ("prefetch", "layer_wise"):
            with self.subTest(load_mode=load_mode):
                cluster = _FakeCluster()
                linker, _ = self._make_linker(
                    cluster, mla=False, load_mode=load_mode, head_partition=2
                )
                self.assertIsNotNone(linker.page_staging)
                keys = ["p0", "p1"]
                logical = _logical_pages(False, count=len(keys))
                for rank in range(2):
                    host = _Rank(
                        cluster,
                        mla=False,
                        tp_rank=rank,
                        tp_size=2,
                        head_partition=2,
                        layer_partition=None,
                        model_name=storage_model_name(
                            "org/model", HostKVCache, torch.bfloat16
                        ),
                    )
                    host.fill_from(logical, host_pages=[1, 2])
                    host.store.batch_set_v1(keys, _page_indices([1, 2]))
                calls = []

                def recorder(name, method):
                    def record(*args):
                        calls.append((name, args[2]))
                        return method(*args)

                    return record

                store = linker.storage.store
                for name in (
                    "batch_put_from",
                    "batch_put_from_multi_buffers",
                    "batch_get_into",
                    "batch_get_into_multi_buffers",
                    "batch_get_into_multi_buffer_ranges",
                ):
                    setattr(store, name, recorder(name, getattr(store, name)))
                transfer = PoolTransfer(
                    name=PoolName.KV, keys=keys, device_indices=_page_indices([2, 0])
                )
                self.assertTrue(self._load(linker, transfer))
                expected = {
                    key: cluster.objects.pop(key) for key in _chunk_keys(cluster)
                }
                self.assertTrue(linker.offload([transfer]))
                linker.offload_queue.join()
                self.assertTrue(linker.pop_completed_offload())
                self.assertEqual(
                    {key: cluster.objects[key] for key in _chunk_keys(cluster)},
                    expected,
                )
                layout = linker.page_staging.layout.page_layout
                if load_mode == "prefetch":
                    get = ("batch_get_into", layout.head_group_bytes)
                else:
                    get = (
                        "batch_get_into_multi_buffer_ranges",
                        (2 * layout.layer_bytes,),
                    )
                self.assertEqual(
                    {
                        (name, tuple(size) if isinstance(size, list) else size)
                        for name, sizes in calls
                        for size in sizes
                    },
                    {get, ("batch_put_from", layout.head_group_bytes)},
                )


class _RecordingMultiBufRPC:
    def __init__(self, existing=(), *, exist_response=None, put_results=None):
        self.existing, self.calls = set(existing), []
        self.exist_response, self.put_results = exist_response, put_results

    def batch_is_exist(self, keys):
        self.calls.append(("exist", list(keys)))
        if self.exist_response is not None:
            return list(self.exist_response)
        return [1 if k in self.existing else 0 for k in keys]

    def batch_put_from_multi_buffers(self, keys, ptrs, sizes, config):
        self.calls.append(
            (
                "put",
                list(keys),
                [list(p) for p in ptrs],
                [list(s) for s in sizes],
                config.group_ids,
                config.session_ids,
            )
        )
        if self.put_results is not None:
            return list(self.put_results)
        self.existing.update(keys)
        return [0] * len(keys)

    def batch_get_into_multi_buffers(self, keys, ptrs, sizes):
        self.calls.append(
            ("get", list(keys), [list(p) for p in ptrs], [list(s) for s in sizes])
        )
        return [sum(s) for s in sizes]


class TestMooncakeVectorizedBatchMeta(CustomTestCase):
    @staticmethod
    def _make_pool(name, num_bufs, base_ptrs=None):
        bufs = [torch.zeros((8, 16), dtype=torch.uint8) for _ in range(num_bufs)]
        pool = DevicePoolEntry(
            name=name,
            indices_from_pool=name,
            device_pool=object(),
            components=[bufs],
            layer_mapping={i: i for i in range(num_bufs)},
            page_size=1,
            rows_are_pages=True,
        )
        if base_ptrs is not None:
            pool.buffer_meta = [
                [(b, 4096, 4096 + i * 64) for i, b in enumerate(base_ptrs)]
            ]
        return pool

    @staticmethod
    def _make_store(pools, rpc, *, group_semantics=False):
        extra = {**STORE_CONFIG, "enable_group_semantics": group_semantics}
        cfg = HiCacheStorageConfig(
            0, 1, 0, 2, 0, 1, True, False, False, "m", extra_config=extra
        )
        with patch.dict("sys.modules", _fake_mooncake_modules(_FakeCluster())):
            store = MooncakeStore(cfg)
        store.store, store.registered_pools = rpc, pools
        return store

    def _make_4pool_fixture(self):
        pools = {
            PoolName.KV: self._make_pool(PoolName.KV, 4),
            PoolName.SWA: self._make_pool(PoolName.SWA, 2),
            PoolName.INDEXER: self._make_pool(PoolName.INDEXER, 1),
            PoolName.DRAFT: self._make_pool(
                PoolName.DRAFT, 2, base_ptrs=[0x7F8012345678, 0x8000000012345678]
            ),
        }
        idx = torch.tensor([5, 1, 7], dtype=torch.int64)
        transfers = [
            PoolTransfer(name=n, keys=["k0", "k1", "k2"], host_indices=idx)
            for n in (PoolName.KV, PoolName.SWA, PoolName.INDEXER, PoolName.DRAFT)
        ]
        return pools, transfers

    def test_4pool_rpc_parity_and_all_hit_short_circuit(self):
        extra = HiCacheStorageExtraInfo(extra_info={"session_id": "sess-1"})
        pool_order = [
            (PoolName.KV, "k"),
            (PoolName.SWA, PoolName.SWA),
            (PoolName.INDEXER, PoolName.INDEXER),
            (PoolName.DRAFT, PoolName.DRAFT),
        ]
        rows = [5, 1, 7]
        pools, transfers = self._make_4pool_fixture()
        all_keys, all_groups, exp_ptrs, exp_sizes = [], [], [], []
        for pool_name, obj_name in pool_order:
            flat = [e for comp in pools[pool_name].buffer_meta for e in comp]
            for ki, r in enumerate(rows):
                all_keys.append(f"m_k{ki}_0_{obj_name}")
                all_groups.append(f"sglang-hicache:m_k{ki}")
                exp_ptrs.append([b + r * s for b, s, _ in flat])
                exp_sizes.append([sz for _, _, sz in flat])
        self.assertEqual(
            exp_ptrs[-3:],
            [[0x7F8012345678 + r * 4096, 0x8000000012345678 + r * 4096] for r in rows],
        )

        for group_sem in (False, True):
            for existing in (
                set(),
                {all_keys[0], all_keys[4], all_keys[7], all_keys[10]},
                set(all_keys),
            ):
                rpc = _RecordingMultiBufRPC(existing)
                store = self._make_store(pools, rpc, group_semantics=group_sem)
                missing = [i for i, k in enumerate(all_keys) if k not in existing]
                ctx = (
                    nullcontext()
                    if missing
                    else patch.object(
                        store,
                        "_build_pool_buffer_meta",
                        side_effect=AssertionError("must skip"),
                    )
                )
                with ctx:
                    res = store.batch_set_v2(transfers, extra_info=extra)
                self.assertEqual(res, {t.name: [True] * 3 for t in transfers})
                calls = [("exist", all_keys)]
                if missing:
                    calls.append(
                        (
                            "put",
                            [all_keys[i] for i in missing],
                            [exp_ptrs[i] for i in missing],
                            [exp_sizes[i] for i in missing],
                            [all_groups[i] for i in missing] if group_sem else None,
                            ["sess-1"] * len(missing),
                        )
                    )
                self.assertEqual(rpc.calls, calls)

                rpc.calls.clear()
                self.assertEqual(
                    store.batch_get_v2(transfers),
                    {t.name: [True] * 3 for t in transfers},
                )
                self.assertEqual(rpc.calls, [("get", all_keys, exp_ptrs, exp_sizes)])

    def test_batch_set_v2_exist_length_mismatch_falls_back_to_put_all(self):
        pool = self._make_pool(PoolName.KV, 2, base_ptrs=[0x10000, 0x20000])
        rows, keys = [0, 2, 4, 6], ["k0", "k1", "k2", "k3"]
        transfers = [
            PoolTransfer(
                name=PoolName.KV,
                keys=keys,
                host_indices=torch.tensor(rows, dtype=torch.int64),
            )
        ]
        exp_keys = [f"m_{k}_0_k" for k in keys]
        exp_ptrs = [[0x10000 + r * 4096, 0x20000 + r * 4096] for r in rows]
        exp_sizes = [[4096, 4160] for _ in rows]

        for exist_resp, put_res, want in (
            ([1], [0, -1, 0, -1], [True, False, True, False]),
            ([], [-1, -1, -1, -1], [False, False, False, False]),
        ):
            rpc = _RecordingMultiBufRPC(exist_response=exist_resp, put_results=put_res)
            store = self._make_store({PoolName.KV: pool}, rpc)
            self.assertEqual(store.batch_set_v2(transfers), {PoolName.KV: want})
            self.assertEqual(
                rpc.calls,
                [
                    ("exist", exp_keys),
                    ("put", exp_keys, exp_ptrs, exp_sizes, None, None),
                ],
            )

    def test_fast_path_contracts_and_helpers(self):
        pools, transfers = self._make_4pool_fixture()
        store = self._make_store(pools, _RecordingMultiBufRPC())
        idx, keys = transfers[0].host_indices, ["k0", "k1", "k2"]

        _, kv_sizes = store._build_pool_buffer_meta(
            pools[PoolName.KV], idx, keys, 1, None
        )
        self.assertIs(kv_sizes[0], kv_sizes[1])
        ix_ptrs, ix_sizes = store._build_pool_buffer_meta(
            pools[PoolName.INDEXER], idx, keys, 1, None
        )
        self.assertTrue(all(isinstance(x, int) for x in ix_ptrs + ix_sizes))

        pools[PoolName.KV].get_page_buffer_meta = lambda i: ([10, 20, 30], [4, 4, 4])
        with patch.object(
            MooncakeStore,
            "_device_pool_buffer_meta",
            side_effect=AssertionError("must bypass"),
        ):
            self.assertEqual(
                store._build_pool_buffer_meta(pools[PoolName.KV], idx, keys, 1, None),
                ([10, 20, 30], [4, 4, 4]),
            )

        unit = [1024, 2048]
        self.assertEqual(
            MooncakeStore._transfer_gb([unit, unit, (512, 512), 256]),
            (3072 + 3072 + 1024 + 256) / (1 << 30),
        )
        _, packed_sz = MooncakeStore._pack_multi_buffer_meta(
            ["a", "b"], [1, 2, 3, 4], [16, 32, 16, 32]
        )
        self.assertIs(packed_sz[0], packed_sz[1])
        for vals, is_set, km, want in (
            ([0, -1, 0], True, 1, [True, False, True]),
            ([64, 0, -1], False, 1, [True, False, False]),
            ([0, 0, 0, -1], True, 2, [True, False]),
            ([16, 16, 16, 0], False, 2, [True, False]),
        ):
            self.assertEqual(
                store._batch_postprocess(
                    vals, is_set_operate=is_set, key_multiplier=km
                ),
                want,
            )


if __name__ == "__main__":
    unittest.main()
