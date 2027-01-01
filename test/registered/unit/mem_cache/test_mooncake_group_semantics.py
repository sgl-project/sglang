import types
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch

from sglang.srt.mem_cache.hicache_key_scheme import plan_unified_kv
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


_UNSET = object()


class ReplicateConfigWithGroupIds:
    def __init__(self):
        self.group_ids = None
        self.replica_num = 1
        self.dfs_replica_num = 0


class ReplicateConfigWithoutGroupIds:
    __slots__ = ()


class ReplicateConfigWithSessionIds:
    def __init__(self):
        self.group_ids = None
        self.session_ids = None


class ReplicateConfigWithClassGroupIdsAndRequiredInit:
    group_ids = None

    def __init__(self, required):
        self.group_ids = required


class ReplicateConfigWithoutDfsReplica:
    def __init__(self):
        self.group_ids = None
        self.replica_num = 1


def _fake_mooncake_modules(fake_store_cls, replicate_config_cls):
    mooncake = types.ModuleType("mooncake")
    mooncake_store = types.ModuleType("mooncake.store")
    mooncake_store.MooncakeDistributedStore = fake_store_cls
    mooncake_store.ReplicateConfig = replicate_config_cls
    mooncake_store.MooncakeHostMemAllocator = type("MooncakeHostMemAllocator", (), {})
    return {
        "mooncake": mooncake,
        "mooncake.store": mooncake_store,
    }


def _fake_pool_host_mla_module():
    pool_host_mla = types.ModuleType("sglang.srt.mem_cache.pool_host.mla")

    class MLATokenToKVPoolHost:
        pass

    pool_host_mla.MLATokenToKVPoolHost = MLATokenToKVPoolHost
    return pool_host_mla


def _fake_pool_host_module():
    pool_host = types.ModuleType("sglang.srt.mem_cache.pool_host")

    class HostKVCache:
        pass

    class HostTensorAllocator:
        pass

    pool_host.HostKVCache = HostKVCache
    pool_host.HostTensorAllocator = HostTensorAllocator
    return pool_host


def _fake_host_pool_modules():
    return {
        "sglang.srt.mem_cache.pool_host": _fake_pool_host_module(),
        "sglang.srt.mem_cache.pool_host.mla": _fake_pool_host_mla_module(),
    }


def _fake_store_class():
    class FakeMooncakeDistributedStore:
        instances = []

        def __init__(self):
            self.setup_calls = []
            self.setup_dummy_calls = []
            self.batch_put_calls = []
            self.batch_get_calls = []
            self.batch_exist_calls = []
            self.put_calls = []
            self.has_memory_segment = True
            self.existing_keys = set()
            self.objects = {}
            self.fail_put_keys = set()
            self.fail_get_keys = set()
            type(self).instances.append(self)

        @staticmethod
        def _read_bytes(size):
            # Mooncake reports the bytes read per key; multi-buffer sizes are
            # per-object lists.
            return sum(size) if isinstance(size, list) else size

        def setup(self, *args, **kwargs):
            self.setup_calls.append((args, kwargs))
            self.has_memory_segment = args[2] > 0
            return 0

        def setup_dummy(self, *args, **kwargs):
            self.setup_dummy_calls.append((args, kwargs))
            return 0

        def register_buffer(self, *args, **kwargs):
            return 0

        def put(self, key, value, *args):
            if len(args) > 1 or (args and args[0] is None):
                raise TypeError("put expects an omitted config or a ReplicateConfig")
            self.put_calls.append((key, value, args))
            replica_num = args[0].replica_num if args else 1
            if replica_num > 0 and not self.has_memory_segment:
                return -1
            self.objects[key] = value
            return 0

        def is_exist(self, key):
            return 1 if key in self.objects or key in self.existing_keys else 0

        def get(self, key):
            return self.objects.get(key)

        def batch_is_exist(self, keys):
            self.batch_exist_calls.append(list(keys))
            return [1 if key in self.existing_keys else 0 for key in keys]

        def batch_put_from(self, keys, ptrs, sizes, *args):
            self.batch_put_calls.append(
                {
                    "method": "batch_put_from",
                    "keys": list(keys),
                    "ptrs": list(ptrs),
                    "sizes": list(sizes),
                    "args": args,
                }
            )
            self.existing_keys.update(
                key for key in keys if key not in self.fail_put_keys
            )
            return [-1 if key in self.fail_put_keys else 0 for key in keys]

        def batch_put_from_multi_buffers(self, keys, ptrs, sizes, *args):
            self.batch_put_calls.append(
                {
                    "method": "batch_put_from_multi_buffers",
                    "keys": list(keys),
                    "ptrs": list(ptrs),
                    "sizes": list(sizes),
                    "args": args,
                }
            )
            self.existing_keys.update(
                key for key in keys if key not in self.fail_put_keys
            )
            return [-1 if key in self.fail_put_keys else 0 for key in keys]

        def batch_get_into(self, keys, ptrs, sizes, *args):
            self.batch_get_calls.append(
                {
                    "method": "batch_get_into",
                    "keys": list(keys),
                    "ptrs": list(ptrs),
                    "sizes": list(sizes),
                }
            )
            return [
                -1 if key in self.fail_get_keys else self._read_bytes(size)
                for key, size in zip(keys, sizes)
            ]

        def batch_get_into_multi_buffers(self, keys, ptrs, sizes, *args):
            self.batch_get_calls.append(
                {
                    "method": "batch_get_into_multi_buffers",
                    "keys": list(keys),
                    "ptrs": list(ptrs),
                    "sizes": list(sizes),
                }
            )
            return [
                -1 if key in self.fail_get_keys else self._read_bytes(size)
                for key, size in zip(keys, sizes)
            ]

    return FakeMooncakeDistributedStore


class FakeHostKVCache:
    def __init__(self, objects_per_page, logical_page_size=1):
        self.objects_per_page = objects_per_page
        self.kv_buffer = torch.empty((1024,), dtype=torch.uint8)
        self.layout = "page_first"
        self.page_size = 1
        self.logical_page_size = logical_page_size

    def get_ksize_per_token(self):
        return 1

    def get_page_buffer_meta(self, indices):
        page_count = len(indices) // self.logical_page_size
        ptrs = []
        sizes = []
        for page_idx in range(page_count):
            for object_idx in range(self.objects_per_page):
                ptrs.append(1000 + page_idx * 100 + object_idx)
                sizes.append(8)
        return ptrs, sizes

    def get_split_heads_page_buffer_meta(self, indices, split_factor):
        page_count = len(indices) // self.logical_page_size
        ptrs = []
        sizes = []
        for page_idx in range(page_count):
            for object_idx in range(2 * split_factor):
                ptrs.append(2000 + page_idx * 100 + object_idx)
                sizes.append(8)
        return ptrs, sizes


class FakeIndexerPool:
    page_size = 1

    def __init__(self):
        self.buffer = torch.empty((128,), dtype=torch.uint8)

    def get_hybrid_pool_buffer(self):
        return [self.buffer]

    def get_page_buffer_meta(self, indices):
        return [3000 + i for i in range(len(indices))], [8] * len(indices)


class FakeMultiBufferPool:
    page_size = 1

    def __init__(self):
        self.buffers = [
            torch.empty((128,), dtype=torch.uint8),
            torch.empty((128,), dtype=torch.uint8),
        ]

    def get_hybrid_pool_buffer(self):
        return self.buffers

    def get_page_buffer_meta(self, indices):
        ptrs = []
        sizes = []
        for i in range(len(indices)):
            ptrs.extend([4000 + i * 10, 4001 + i * 10])
            sizes.extend([8, 16])
        return ptrs, sizes


def _make_config(
    *,
    enable_group_semantics=True,
    replica_num=1,
    dfs_replica_num=0,
    tenant_id="default",
    enable_ssd_offload=None,
    ssd_offload_path=None,
    extra_backend_tag=None,
    model_name=None,
    is_mla_model=False,
    should_split_heads=False,
    tp_rank=0,
    tp_size=1,
    tp_lcm_size=None,
    enable_storage_metrics=False,
):
    if enable_ssd_offload is None:
        enable_ssd_offload = dfs_replica_num > 0
    if ssd_offload_path is None and dfs_replica_num > 0:
        ssd_offload_path = "/tmp"

    extra_config = {
        "master_server_address": "127.0.0.1:50051",
        "check_server": False,
        "global_segment_size": 1024 * 1024,
        "enable_group_semantics": enable_group_semantics,
        "replica_num": replica_num,
        "dfs_replica_num": dfs_replica_num,
        "tenant_id": tenant_id,
        "enable_ssd_offload": enable_ssd_offload,
        "ssd_offload_path": ssd_offload_path,
    }
    if extra_backend_tag is not None:
        extra_config["extra_backend_tag"] = extra_backend_tag

    return HiCacheStorageConfig(
        tp_rank=tp_rank,
        tp_size=tp_size,
        pp_rank=0,
        pp_size=1,
        attn_cp_rank=0,
        attn_cp_size=1,
        is_mla_model=is_mla_model,
        enable_storage_metrics=enable_storage_metrics,
        is_page_first_layout=True,
        model_name=model_name,
        tp_lcm_size=tp_lcm_size,
        should_split_heads=should_split_heads,
        extra_config=extra_config,
    )


def _make_store(
    *,
    enable_group_semantics=True,
    replicate_config_cls=ReplicateConfigWithGroupIds,
    replica_num=1,
    dfs_replica_num=0,
    tenant_id="default",
    enable_ssd_offload=None,
    ssd_offload_path=None,
    storage_backend_descriptor="distributed_storage_backend",
    extra_backend_tag=None,
    model_name=None,
    is_mla_model=False,
    should_split_heads=False,
    tp_rank=0,
    tp_size=1,
    tp_lcm_size=None,
    storage_config=None,
    enable_storage_metrics=False,
    global_segment_size=1024 * 1024,
    local_buffer_size=_UNSET,
):
    fake_store_cls = _fake_store_class()
    cfg = storage_config or _make_config(
        enable_group_semantics=enable_group_semantics,
        replica_num=replica_num,
        dfs_replica_num=dfs_replica_num,
        tenant_id=tenant_id,
        enable_ssd_offload=enable_ssd_offload,
        ssd_offload_path=ssd_offload_path,
        extra_backend_tag=extra_backend_tag,
        model_name=model_name,
        is_mla_model=is_mla_model,
        should_split_heads=should_split_heads,
        tp_rank=tp_rank,
        tp_size=tp_size,
        tp_lcm_size=tp_lcm_size,
        enable_storage_metrics=enable_storage_metrics,
    )

    if storage_config is None:
        cfg.extra_config["global_segment_size"] = global_segment_size
    if local_buffer_size is not _UNSET:
        cfg.extra_config["local_buffer_size"] = local_buffer_size

    with patch.dict(
        "os.environ",
        {"MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR": storage_backend_descriptor},
    ):
        with patch.dict(
            "sys.modules",
            {
                **_fake_mooncake_modules(fake_store_cls, replicate_config_cls),
                **_fake_host_pool_modules(),
            },
        ):
            from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
                MooncakeStore,
            )

            store = MooncakeStore(cfg)

    return store, fake_store_cls.instances[-1]


class TestMooncakeGroupSemantics(CustomTestCase):
    def test_c128_query_restores_only_complete_block_boundaries(self):
        for pages, endpoints, expected in (
            (0, (), []),
            (15, (), []),
            (16, (16,), [16]),
            (32, (16, 32), [16, 32]),
            (35, (16, 32), [16, 32]),
            # Regression: the 6016-token reproduction must restore 4096 tokens.
            (47, (16, 32), [16, 32]),
            (48, (16, 32, 48), [16, 32, 48]),
            (48, (16, 48), [16]),
            (48, (32, 48), []),
        ):
            with self.subTest(pages=pages, endpoints=endpoints):
                store, fake = _make_store(extra_backend_tag="tag", is_mla_model=True)
                # DSV4 uses a logical anchor with no physical FULL KV object.
                store.mem_pool_host = types.SimpleNamespace(kv_buffer=None)
                store.register_mem_host_pool_v2(
                    FakeIndexerPool(), PoolName.DEEPSEEK_V4_C128
                )
                fake.existing_keys.update(
                    f"tag_H{i}__deepseek_v4_c128" for i in endpoints
                )
                transfer = PoolTransfer(
                    name=PoolName.DEEPSEEK_V4_C128,
                    keys=["__placeholder__"] * (pages // 16),
                    hit_policy=PoolHitPolicy.BLOCK_GROUPS,
                    block_pages=16,
                    group_pages=1,
                )
                result = store.batch_exists_v2(
                    [f"H{i}" for i in range(1, pages + 1)], [transfer]
                )
                boundary = expected[-1] if expected else 0
                self.assertEqual(result.kv_hit_pages, boundary)
                self.assertEqual(result.restorable_prefix_pages, expected)
                self.assertEqual(
                    result.extra_pool_hit_pages.get(PoolName.DEEPSEEK_V4_C128, 0),
                    boundary,
                )

    def test_c128_query_intersects_other_pool_restore_boundaries(self):
        for trailing_endpoints, expected in (
            ((16, 24, 32), [16]),
            ((24,), []),
        ):
            for reverse in (False, True):
                with self.subTest(endpoints=trailing_endpoints, reverse=reverse):
                    store, fake = _make_store(
                        extra_backend_tag="tag", is_mla_model=True
                    )
                    store.mem_pool_host = types.SimpleNamespace(kv_buffer=None)
                    for name in (
                        PoolName.DEEPSEEK_V4_C128,
                        PoolName.DEEPSEEK_V4_C4,
                        PoolName.SWA,
                    ):
                        store.register_mem_host_pool_v2(FakeIndexerPool(), name)
                    fake.existing_keys.update(
                        f"tag_H{i}__deepseek_v4_c128" for i in (16, 32)
                    )
                    # C4 supports the first 30 pages; SWA has sparse endpoints.
                    fake.existing_keys.update(
                        f"tag_H{i}__deepseek_v4_c4" for i in range(1, 31)
                    )
                    fake.existing_keys.update(
                        f"tag_H{i}__swa" for i in trailing_endpoints
                    )
                    transfers = [
                        PoolTransfer(
                            name=PoolName.DEEPSEEK_V4_C128,
                            keys=["__placeholder__"] * 2,
                            hit_policy=PoolHitPolicy.BLOCK_GROUPS,
                            block_pages=16,
                            group_pages=1,
                        ),
                        PoolTransfer(name=PoolName.DEEPSEEK_V4_C4),
                        PoolTransfer(
                            name=PoolName.SWA,
                            keys=["__placeholder__"],
                            hit_policy=PoolHitPolicy.TRAILING_PAGES,
                        ),
                    ]
                    result = store.batch_exists_v2(
                        [f"H{i}" for i in range(1, 48)],
                        list(reversed(transfers)) if reverse else transfers,
                    )
                    self.assertEqual(result.restorable_prefix_pages, expected)
                    self.assertEqual(
                        result.kv_hit_pages, expected[-1] if expected else 0
                    )

    def test_kv_shard_unified_keys_keep_heads_and_drop_cp_ownership(self):
        keys = {}
        for rank in range(4):
            plan = plan_unified_kv(
                model_id="model",
                dtype="bfloat16",
                page_size=1,
                rank_replicated=False,
                local_kv_heads=1,
                attn_tp_rank=rank % 2,
                attn_tp_size=2,
                attn_cp_size=2,
                start_layer=0,
                end_layer=2,
                is_final_stage=True,
                head_group=1,
                layer_partition=1,
            )
            cfg = replace(
                _make_config(model_name="model", tp_size=4, tp_rank=rank),
                attn_cp_rank=rank // 2,
                attn_cp_size=2,
                is_page_first_layout=False,
                kv_sharded_store=True,
                unified_suffixes=plan.suffixes,
                unified_chunk_spans=[(0, 4), (4, 4)],
            )
            store, fake = _make_store(storage_config=cfg)
            store.register_mem_pool_host(FakeHostKVCache(1))
            self.assertEqual(store.batch_set_v1(["page"], torch.arange(1)), [True])
            keys[rank] = fake.batch_put_calls[-1]["keys"]
            expected_keys = [f"model_page_{suffix}" for suffix in plan.suffixes]
            self.assertEqual(keys[rank], expected_keys)
            self.assertEqual(store.local_rank, rank)
            self.assertEqual(fake.setup_calls[0][0][2], 1024 * 1024 // 4)
        self.assertEqual(keys[0], keys[2])
        self.assertEqual(keys[1], keys[3])
        self.assertTrue(set(keys[0]).isdisjoint(keys[1]))

    def test_dcp_shard_keys_and_replicas(self):
        base = replace(
            _make_config(is_mla_model=True, tp_size=4),
            dcp_size=2,
            logical_page_size=128,
        )
        keys = []
        for rank in range(4):
            cfg = replace(base, tp_rank=rank, dcp_rank=rank % 2)
            store, fake = _make_store(storage_config=cfg)
            store.register_mem_pool_host(FakeHostKVCache(1, 128))
            self.assertEqual(store.batch_set_v1(["page"], torch.arange(128)), [True])
            keys.append(fake.batch_put_calls[-1]["keys"][0])
        self.assertEqual(keys[:2], keys[2:])
        self.assertNotEqual(keys[0], keys[1])
        self.assertTrue(keys[0].endswith("_page_dcp0_cp0_k"))
        variants = (
            base,
            replace(base, tp_size=2),
            replace(base, dcp_size=4),
            replace(base, logical_page_size=256),
            replace(base, pp_size=2),
            replace(base, attn_cp_size=2),
        )
        prefixes = [
            _make_store(storage_config=cfg)[0].config_prefix for cfg in variants
        ]
        self.assertEqual(len(set(prefixes)), len(variants))

    def test_default_local_buffer_size_is_preserved(self):
        _, fake_store = _make_store()
        self.assertEqual(fake_store.setup_calls[0][0][3], 16 * 1024 * 1024)

    def test_local_buffer_size_is_forwarded_without_rank_division(self):
        for value, expected in (
            (64 * 1024 * 1024, 64 * 1024 * 1024),
            (16777216.0, 16 * 1024 * 1024),
            (1.6e7, 16_000_000),
            ("67108864", 64 * 1024 * 1024),
            (" 2GB ", 2 * 1024**3),
        ):
            with self.subTest(value=value):
                _, fake_store = _make_store(local_buffer_size=value, tp_size=2)
                self.assertEqual(fake_store.setup_calls[0][0][3], expected)

    def test_zero_local_buffer_size_skips_warmup_without_dfs(self):
        for value in (0, 0.0, "0gb"):
            with self.subTest(value=value):
                _, fake_store = _make_store(local_buffer_size=value)
                self.assertEqual(fake_store.setup_calls[0][0][3], 0)
                self.assertEqual(fake_store.put_calls, [])

    def test_embedded_dfs_replica_requires_positive_local_buffer_size(self):
        for value in (0, 0.0, "0gb"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "positive local_buffer_size"):
                    _make_store(dfs_replica_num=1, local_buffer_size=value)

    def test_invalid_local_buffer_size_fails_before_setup(self):
        for value in (
            -1,
            -1.0,
            True,
            1.5,
            float("inf"),
            float("nan"),
            None,
            "-1gb",
            "1.5gb",
            "invalid",
        ):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "local_buffer_size"):
                    _make_store(local_buffer_size=value)

    def test_standalone_dummy_forwards_dfs_replica_and_local_buffer_size(self):
        fake_store_cls = _fake_store_class()
        with patch.dict(
            "sys.modules",
            {
                **_fake_mooncake_modules(fake_store_cls, ReplicateConfigWithGroupIds),
                **_fake_host_pool_modules(),
            },
        ):
            from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
                MooncakeHostTensorAllocator,
                MooncakeStore,
            )

            mem_pool = types.SimpleNamespace(
                allocator=MooncakeHostTensorAllocator(),
                kv_buffer=torch.empty((64,), dtype=torch.uint8),
            )
            cfg = _make_config(
                replica_num=0,
                dfs_replica_num=1,
                enable_ssd_offload=False,
                ssd_offload_path=None,
            )
            cfg.extra_config.update(
                {
                    "standalone_storage": True,
                    "client_server_address": "127.0.0.1:50052",
                    "local_buffer_size": "1gb",
                }
            )
            MooncakeStore(cfg, mem_pool=mem_pool)

        fake_store = fake_store_cls.instances[-1]
        self.assertEqual(len(fake_store.setup_dummy_calls), 1)
        dummy_args = fake_store.setup_dummy_calls[0][0]
        self.assertEqual(dummy_args[0], 64)
        self.assertEqual(dummy_args[1], 1024**3)
        self.assertEqual(dummy_args[2], "127.0.0.1:50052")
        warmup_config = fake_store.put_calls[0][2][0]
        self.assertEqual(warmup_config.replica_num, 0)
        self.assertEqual(warmup_config.dfs_replica_num, 1)

    def test_default_warmup_uses_two_arg_put(self):
        _, fake_store = _make_store()

        self.assertEqual(len(fake_store.put_calls), 1)
        self.assertEqual(fake_store.put_calls[0][2], ())

    def test_custom_warmup_uses_request_scoped_replica_config(self):
        store, fake_store = _make_store(replica_num=2, dfs_replica_num=1)
        warmup_config = fake_store.put_calls[0][2][0]
        self.assertEqual(warmup_config.replica_num, 2)
        self.assertEqual(warmup_config.dfs_replica_num, 1)
        self.assertIsNone(warmup_config.group_ids)

        store.register_mem_pool_host(FakeHostKVCache(objects_per_page=2))
        store.batch_set_v1(["page0"], torch.tensor([0]))
        write_config = fake_store.batch_put_calls[0]["args"][0]
        self.assertIsNot(warmup_config, write_config)
        self.assertIsNone(warmup_config.group_ids)

    def test_custom_replica_warmup_failure_reports_replica_config(self):
        with patch("time.sleep"):
            with self.assertRaisesRegex(
                RuntimeError,
                r"replica_num=2, dfs_replica_num=1.*required memory segments, or DFS storage",
            ):
                _make_store(replica_num=2, dfs_replica_num=1, global_segment_size=0)

    def test_dfs_only_initializes_and_writes_without_memory_segments(self):
        store, fake_store = _make_store(
            replica_num=0, dfs_replica_num=1, global_segment_size=0
        )
        self.assertFalse(fake_store.has_memory_segment)
        warmup_config = fake_store.put_calls[0][2][0]
        self.assertEqual(warmup_config.replica_num, 0)
        self.assertEqual(warmup_config.dfs_replica_num, 1)

        store.register_mem_pool_host(FakeHostKVCache(objects_per_page=2))
        self.assertEqual(store.batch_set_v1(["page0"], torch.tensor([0])), [True])
        write_config = fake_store.batch_put_calls[0]["args"][0]
        self.assertEqual(write_config.replica_num, 0)
        self.assertEqual(write_config.dfs_replica_num, 1)

    def test_dfs_replica_config_is_forwarded(self):
        store, fake_store = _make_store(
            enable_group_semantics=False,
            replica_num=1,
            dfs_replica_num=1,
        )
        store.register_mem_pool_host(FakeHostKVCache(objects_per_page=2))

        result = store.batch_set_v1(["page0"], torch.tensor([0]))

        self.assertEqual(result, [True])
        call = fake_store.batch_put_calls[0]
        self.assertEqual(len(call["args"]), 1)
        self.assertEqual(call["args"][0].replica_num, 1)
        self.assertEqual(call["args"][0].dfs_replica_num, 1)

    def test_replica_config_composes_with_group_semantics(self):
        store, fake_store = _make_store(replica_num=2, dfs_replica_num=1)
        store.register_mem_pool_host(FakeHostKVCache(objects_per_page=2))

        result = store.batch_set_v1(["page0"], torch.tensor([0]))

        self.assertEqual(result, [True])
        config = fake_store.batch_put_calls[0]["args"][0]
        self.assertEqual(config.replica_num, 2)
        self.assertEqual(config.dfs_replica_num, 1)
        self.assertEqual(
            config.group_ids,
            ["sglang-hicache:page0", "sglang-hicache:page0"],
        )

    def test_replica_config_is_request_scoped(self):
        store, fake_store = _make_store(dfs_replica_num=1)
        store.register_mem_pool_host(FakeHostKVCache(objects_per_page=2))

        store.batch_set_v1(["page0"], torch.tensor([0]))
        store.batch_set_v1(["page1"], torch.tensor([1]))

        first_config = fake_store.batch_put_calls[0]["args"][0]
        second_config = fake_store.batch_put_calls[1]["args"][0]
        self.assertIsNot(first_config, second_config)
        self.assertEqual(
            first_config.group_ids,
            ["sglang-hicache:page0", "sglang-hicache:page0"],
        )
        self.assertEqual(
            second_config.group_ids,
            ["sglang-hicache:page1", "sglang-hicache:page1"],
        )

    def test_dfs_replica_config_is_forwarded_to_multi_buffer_put(self):
        store, fake_store = _make_store(
            enable_group_semantics=False,
            dfs_replica_num=1,
            is_mla_model=True,
        )
        store.register_mem_host_pool_v2(FakeMultiBufferPool(), PoolName.DEEPSEEK_V4_C4)

        result = store.batch_set_v2(
            [
                PoolTransfer(
                    name=PoolName.DEEPSEEK_V4_C4,
                    keys=["page0"],
                    host_indices=torch.tensor([0]),
                )
            ]
        )

        self.assertEqual(result[PoolName.DEEPSEEK_V4_C4], [True])
        call = fake_store.batch_put_calls[0]
        self.assertEqual(call["method"], "batch_put_from_multi_buffers")
        self.assertEqual(call["args"][0].dfs_replica_num, 1)

    def test_invalid_replica_counts_fail_during_initialization(self):
        with self.assertRaisesRegex(ValueError, "at least one memory or DFS replica"):
            _make_store(replica_num=0)

        with self.assertRaisesRegex(ValueError, "replica_num must be non-negative"):
            _make_store(replica_num=-1, dfs_replica_num=1)

        with self.assertRaisesRegex(ValueError, "dfs_replica_num must be 0 or 1"):
            _make_store(dfs_replica_num=2)

    def test_non_integer_replica_counts_fail_during_initialization(self):
        for field, value in (
            ("replica_num", 1.5),
            ("dfs_replica_num", 0.5),
            ("replica_num", True),
        ):
            with self.subTest(field=field, value=value):
                with self.assertRaisesRegex(ValueError, f"{field} must be an integer"):
                    _make_store(**{field: value})

    def test_dfs_replica_rejects_non_default_tenant(self):
        with self.assertRaisesRegex(
            ValueError, "DFS replicas currently require tenant_id='default'"
        ):
            _make_store(dfs_replica_num=1, tenant_id="tenant-a")

    def test_embedded_dfs_replica_requires_ssd_offload(self):
        with self.assertRaisesRegex(ValueError, "enable_ssd_offload=true"):
            _make_store(dfs_replica_num=1, enable_ssd_offload=False)

    def test_embedded_dfs_replica_requires_distributed_backend(self):
        with self.assertRaisesRegex(
            ValueError, "MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR"
        ):
            _make_store(
                dfs_replica_num=1,
                storage_backend_descriptor="bucket_storage_backend",
            )

    def test_embedded_dfs_replica_requires_absolute_storage_path(self):
        for path in ("", "relative/path", 123):
            with self.subTest(path=path):
                with self.assertRaisesRegex(ValueError, "absolute ssd_offload_path"):
                    _make_store(dfs_replica_num=1, ssd_offload_path=path)

    def test_dfs_replica_requires_new_mooncake(self):
        with self.assertRaisesRegex(RuntimeError, "dfs_replica_num"):
            _make_store(
                replicate_config_cls=ReplicateConfigWithoutDfsReplica,
                dfs_replica_num=1,
            )

    def test_dcp_logical_batches_groups_and_pp_isolation(self):
        base = replace(
            _make_config(is_mla_model=True, tp_size=4),
            dcp_size=2,
            logical_page_size=128,
            pp_size=2,
        )
        groups = []
        for shard in (0, 1):
            for stage in (0, 1):
                cfg = replace(base, tp_rank=shard, dcp_rank=shard, pp_rank=stage)
                store, fake = _make_store(storage_config=cfg)
                store.register_mem_pool_host(FakeHostKVCache(1, 128))
                pages = ["page_0_hash", "page_1_hash"]
                self.assertEqual(
                    store.batch_set_v1(pages, torch.arange(256)), [True, True]
                )
                call = fake.batch_put_calls[-1]
                self.assertEqual(
                    call["keys"],
                    [
                        f"{store.config_prefix}_{page}_dcp{shard}_cp0_{stage}_k"
                        for page in pages
                    ],
                )
                self.assertEqual(len(call["ptrs"]), 2)
                groups.append(call["args"][0].group_ids)
                self.assertEqual(store.batch_exists(pages), 2)
                fake.existing_keys = {
                    key.replace(f"_cp0_{stage}_k", f"_cp0_{1 - stage}_k")
                    for key in call["keys"]
                }
                self.assertEqual(store.batch_exists(pages), 0)
                # Each PP stage queries its own keys; the controller reduces
                # local hit counts across stages to find the usable prefix.
                other_store, other_fake = _make_store(
                    storage_config=replace(cfg, pp_rank=1 - stage)
                )
                other_fake.existing_keys = fake.existing_keys
                self.assertEqual(other_store.batch_exists(pages), 2)
        self.assertTrue(all(group == groups[0] for group in groups))
        self.assertEqual(len(set(groups[0])), 2)

    def test_existing_filter_keeps_group_ids_aligned_with_missing_keys(self):
        store, fake_store = _make_store()
        store.register_mem_pool_host(FakeHostKVCache(objects_per_page=2))
        fake_store.existing_keys.update({"page0_0_k", "page1_0_v"})

        result = store.batch_set_v1(["page0", "page1"], torch.tensor([0, 1]))

        self.assertEqual(result, [True, True])
        call = fake_store.batch_put_calls[0]
        self.assertEqual(call["keys"], ["page0_0_v", "page1_0_k"])
        self.assertEqual(
            call["args"][0].group_ids,
            ["sglang-hicache:page0", "sglang-hicache:page1"],
        )

    def test_v2_put_attributes_keys_to_the_writing_session(self):
        store, fake_store = _make_store(
            enable_group_semantics=False,
            replicate_config_cls=ReplicateConfigWithSessionIds,
            is_mla_model=True,
        )
        store.register_mem_host_pool_v2(FakeMultiBufferPool(), PoolName.DEEPSEEK_V4_C4)

        result = store.batch_set_v2(
            [
                PoolTransfer(
                    name=PoolName.DEEPSEEK_V4_C4,
                    keys=["page0", "page1"],
                    host_indices=torch.tensor([0, 1]),
                )
            ],
            HiCacheStorageExtraInfo(extra_info={"session_id": "session-a"}),
        )

        self.assertEqual(result[PoolName.DEEPSEEK_V4_C4], [True, True])
        config = fake_store.batch_put_calls[0]["args"][0]
        self.assertEqual(config.session_ids, ["session-a", "session-a"])

    def test_v2_put_composes_replica_config_with_session_ids(self):
        class ReplicateConfigWithReplicaAndSessionIds(ReplicateConfigWithGroupIds):
            def __init__(self):
                super().__init__()
                self.session_ids = None

        store, fake_store = _make_store(
            enable_group_semantics=True,
            replicate_config_cls=ReplicateConfigWithReplicaAndSessionIds,
            replica_num=2,
            dfs_replica_num=1,
            is_mla_model=True,
        )
        store.register_mem_host_pool_v2(FakeMultiBufferPool(), PoolName.DEEPSEEK_V4_C4)

        result = store.batch_set_v2(
            [
                PoolTransfer(
                    name=PoolName.DEEPSEEK_V4_C4,
                    keys=["page0"],
                    host_indices=torch.tensor([0]),
                )
            ],
            HiCacheStorageExtraInfo(extra_info={"session_id": "session-a"}),
        )

        self.assertEqual(result[PoolName.DEEPSEEK_V4_C4], [True])
        config = fake_store.batch_put_calls[0]["args"][0]
        self.assertEqual(config.replica_num, 2)
        self.assertEqual(config.dfs_replica_num, 1)
        self.assertEqual(config.group_ids, ["sglang-hicache:page0"])
        self.assertEqual(config.session_ids, ["session-a"])

    def test_v2_mixed_hits_build_metadata_only_for_missing_pages(self):
        """Pages already in the store must not have buffer metadata built for them."""

        class RecordingIndexerPool(FakeIndexerPool):
            def __init__(self):
                super().__init__()
                self.meta_calls = []

            def get_page_buffer_meta(self, indices):
                self.meta_calls.append(indices.tolist())
                return [3000 + int(i) for i in indices], [8] * len(indices)

        class RecordingMultiBufferPool(FakeMultiBufferPool):
            def __init__(self):
                super().__init__()
                self.meta_calls = []

            def get_page_buffer_meta(self, indices):
                self.meta_calls.append(indices.tolist())
                ptrs, sizes = [], []
                for i in indices:
                    ptrs.extend([4000 + int(i) * 10, 4001 + int(i) * 10])
                    sizes.extend([8, 16])
                return ptrs, sizes

        store, fake_store = _make_store(extra_backend_tag="tag", is_mla_model=True)
        indexer_pool = RecordingIndexerPool()
        c4_pool = RecordingMultiBufferPool()
        store.register_mem_host_pool_v2(indexer_pool, PoolName.INDEXER)
        store.register_mem_host_pool_v2(c4_pool, PoolName.DEEPSEEK_V4_C4)
        fake_store.existing_keys.update(
            {"tag_page1__indexer", "tag_page1__deepseek_v4_c4"}
        )
        keys = ["page0", "page1", "page2"]
        host_indices = torch.tensor([5, 6, 7])

        results = store.batch_set_v2(
            [
                PoolTransfer(
                    name=PoolName.INDEXER, keys=keys, host_indices=host_indices
                ),
                PoolTransfer(
                    name=PoolName.DEEPSEEK_V4_C4, keys=keys, host_indices=host_indices
                ),
            ]
        )

        self.assertEqual(results[PoolName.INDEXER], [True, True, True])
        self.assertEqual(results[PoolName.DEEPSEEK_V4_C4], [True, True, True])
        # Only the missing pages' host slots are materialized.
        self.assertEqual(indexer_pool.meta_calls, [[5, 7]])
        self.assertEqual(c4_pool.meta_calls, [[5, 7]])
        self.assertEqual(len(fake_store.batch_put_calls), 1)
        call = fake_store.batch_put_calls[0]
        self.assertEqual(
            call["keys"],
            [
                "tag_page0__indexer",
                "tag_page2__indexer",
                "tag_page0__deepseek_v4_c4",
                "tag_page2__deepseek_v4_c4",
            ],
        )
        self.assertEqual(call["ptrs"], [[3005], [3007], [4050, 4051], [4070, 4071]])
        self.assertEqual(call["sizes"], [[8], [8], [8, 16], [8, 16]])
        self.assertEqual(
            call["args"][0].group_ids,
            [
                "sglang-hicache:tag_page0",
                "sglang-hicache:tag_page2",
                "sglang-hicache:tag_page0",
                "sglang-hicache:tag_page2",
            ],
        )

    def test_v2_partly_stored_multi_object_page_puts_only_missing_objects(self):
        """A page with some objects stored must put the rest with their own pointers."""

        class RecordingKVDraftPool:
            page_size = 1

            def __init__(self):
                self.kv_buffer = torch.empty((128,), dtype=torch.uint8)
                self.meta_calls = []

            def get_page_buffer_meta(self, indices):
                self.meta_calls.append(indices.tolist())
                ptrs, sizes = [], []
                for i in indices:
                    ptrs.extend([5000 + int(i) * 10, 5001 + int(i) * 10])
                    sizes.extend([8, 8])
                return ptrs, sizes

        store, fake_store = _make_store(extra_backend_tag="tag")
        draft_pool = RecordingKVDraftPool()
        store.register_mem_host_pool_v2(draft_pool, PoolName.DRAFT)
        fake_store.existing_keys.update(
            {"tag_page0_0_draft_k", "tag_page1_0_draft_k", "tag_page1_0_draft_v"}
        )

        results = store.batch_set_v2(
            [
                PoolTransfer(
                    name=PoolName.DRAFT,
                    keys=["page0", "page1", "page2"],
                    host_indices=torch.tensor([5, 6, 7]),
                )
            ]
        )

        self.assertEqual(results[PoolName.DRAFT], [True, True, True])
        self.assertEqual(draft_pool.meta_calls, [[5, 7]])
        self.assertEqual(len(fake_store.batch_put_calls), 1)
        call = fake_store.batch_put_calls[0]
        self.assertEqual(
            call["keys"],
            ["tag_page0_0_draft_v", "tag_page2_0_draft_k", "tag_page2_0_draft_v"],
        )
        self.assertEqual(call["ptrs"], [5051, 5070, 5071])
        self.assertEqual(
            call["args"][0].group_ids,
            [
                "sglang-hicache:tag_page0",
                "sglang-hicache:tag_page2",
                "sglang-hicache:tag_page2",
            ],
        )

    def test_model_names_isolate_the_same_logical_key(self):
        store_a, fake_store_a = _make_store(
            enable_group_semantics=False, model_name="org/model-a"
        )
        store_b, fake_store_b = _make_store(
            enable_group_semantics=False, model_name="org/model-b"
        )
        store_a.register_mem_pool_host(FakeHostKVCache(objects_per_page=2))
        store_b.register_mem_pool_host(FakeHostKVCache(objects_per_page=2))

        self.assertEqual(store_a.batch_set_v1(["page0"], torch.tensor([0])), [True])
        self.assertEqual(store_b.batch_set_v1(["page0"], torch.tensor([0])), [True])

        keys_a = fake_store_a.batch_put_calls[0]["keys"]
        keys_b = fake_store_b.batch_put_calls[0]["keys"]
        self.assertEqual(keys_a, ["org-model-a_page0_0_k", "org-model-a_page0_0_v"])
        self.assertEqual(keys_b, ["org-model-b_page0_0_k", "org-model-b_page0_0_v"])
        self.assertTrue(set(keys_a).isdisjoint(keys_b))


class TestMooncakeStorageMetrics(CustomTestCase):
    """v2 L3 I/O must produce storage bandwidth samples for logical-anchor
    models (e.g. DeepSeek V4), whose v1 path is a no-op."""

    def test_v2_set_records_backup_metrics(self):
        store, _ = _make_store(extra_backend_tag="tag", enable_storage_metrics=True)
        store.register_mem_host_pool_v2(FakeIndexerPool(), PoolName.INDEXER)

        store.batch_set_v2(
            [
                PoolTransfer(
                    name=PoolName.INDEXER,
                    keys=["page0", "page1"],
                    host_indices=torch.tensor([0, 1]),
                )
            ]
        )

        self.assertEqual(store.backup_pgs, [2])
        self.assertEqual(len(store.backup_bandwidth), 1)
        self.assertGreater(store.backup_bandwidth[0], 0)
        self.assertEqual(store.prefetch_pgs, [])
        self.assertEqual(store.prefetch_bandwidth, [])
        # get_stats drains the pending samples.
        stats = store.get_stats()
        self.assertEqual(stats.backup_pgs, [2])
        self.assertEqual(len(stats.backup_bandwidth), 1)
        self.assertEqual(store.backup_pgs, [])
        self.assertEqual(store.backup_bandwidth, [])

    def test_v2_set_metrics_count_only_missing_pages(self):
        store, fake_store = _make_store(
            extra_backend_tag="tag", enable_storage_metrics=True
        )
        store.register_mem_host_pool_v2(FakeIndexerPool(), PoolName.INDEXER)
        fake_store.existing_keys.update({"tag_page1__indexer"})

        store.batch_set_v2(
            [
                PoolTransfer(
                    name=PoolName.INDEXER,
                    keys=["page0", "page1", "page2"],
                    host_indices=torch.tensor([0, 1, 2]),
                )
            ]
        )

        self.assertEqual(store.backup_pgs, [2])
        self.assertEqual(len(store.backup_bandwidth), 1)
        self.assertGreater(store.backup_bandwidth[0], 0)

    def test_v2_get_records_prefetch_metrics_for_mixed_pools(self):
        """The same logical page fetched through two pools counts once, like
        the v1 pages metric."""
        store, fake_store = _make_store(
            extra_backend_tag="tag", enable_storage_metrics=True
        )
        store.register_mem_host_pool_v2(FakeIndexerPool(), PoolName.INDEXER)
        store.register_mem_host_pool_v2(FakeMultiBufferPool(), PoolName.DEEPSEEK_V4_C4)

        store.batch_get_v2(
            [
                PoolTransfer(
                    name=PoolName.INDEXER,
                    keys=["page0"],
                    host_indices=torch.tensor([0]),
                ),
                PoolTransfer(
                    name=PoolName.DEEPSEEK_V4_C4,
                    keys=["page0"],
                    host_indices=torch.tensor([0]),
                ),
            ]
        )

        self.assertEqual(store.prefetch_pgs, [1])
        self.assertEqual(len(store.prefetch_bandwidth), 1)
        self.assertGreater(store.prefetch_bandwidth[0], 0)
        self.assertEqual(len(fake_store.batch_get_calls), 1)

    def test_v2_set_metrics_dedupe_logical_pages_across_pools(self):
        """The same logical page backed up into two pools counts once in the
        pages metric, like the v1 pages metric."""
        store, _ = _make_store(extra_backend_tag="tag", enable_storage_metrics=True)
        store.register_mem_host_pool_v2(FakeIndexerPool(), PoolName.INDEXER)
        store.register_mem_host_pool_v2(FakeMultiBufferPool(), PoolName.DEEPSEEK_V4_C4)

        store.batch_set_v2(
            [
                PoolTransfer(
                    name=PoolName.INDEXER,
                    keys=["page0"],
                    host_indices=torch.tensor([0]),
                ),
                PoolTransfer(
                    name=PoolName.DEEPSEEK_V4_C4,
                    keys=["page0"],
                    host_indices=torch.tensor([0]),
                ),
            ]
        )

        self.assertEqual(store.backup_pgs, [1])
        self.assertEqual(len(store.backup_bandwidth), 1)
        self.assertGreater(store.backup_bandwidth[0], 0)

    def test_v2_metrics_disabled_by_config(self):
        store, _ = _make_store(extra_backend_tag="tag")
        store.register_mem_host_pool_v2(FakeIndexerPool(), PoolName.INDEXER)

        store.batch_set_v2(
            [
                PoolTransfer(
                    name=PoolName.INDEXER,
                    keys=["page0"],
                    host_indices=torch.tensor([0]),
                )
            ]
        )
        stats = store.get_stats()

        self.assertEqual(store.backup_pgs, [])
        self.assertEqual(store.backup_bandwidth, [])
        self.assertEqual(stats.backup_pgs, [])
        self.assertEqual(stats.backup_bandwidth, [])

    def test_v2_set_metrics_count_partly_stored_pages(self):
        """A page completed by putting only its missing objects counts as one
        backed-up page."""

        class RecordingKVDraftPool:
            page_size = 1

            def __init__(self):
                self.kv_buffer = torch.empty((128,), dtype=torch.uint8)

            def get_page_buffer_meta(self, indices):
                ptrs, sizes = [], []
                for i in indices:
                    ptrs.extend([5000 + int(i) * 10, 5001 + int(i) * 10])
                    sizes.extend([8, 8])
                return ptrs, sizes

        store, fake_store = _make_store(
            extra_backend_tag="tag", enable_storage_metrics=True
        )
        store.register_mem_host_pool_v2(RecordingKVDraftPool(), PoolName.DRAFT)
        # page0: k stored, v missing; page1: fully stored; page2: fully missing.
        fake_store.existing_keys.update(
            {"tag_page0_0_draft_k", "tag_page1_0_draft_k", "tag_page1_0_draft_v"}
        )

        store.batch_set_v2(
            [
                PoolTransfer(
                    name=PoolName.DRAFT,
                    keys=["page0", "page1", "page2"],
                    host_indices=torch.tensor([5, 6, 7]),
                )
            ]
        )

        # page0 (partly put) and page2 (fully put) both count; page1 does not.
        self.assertEqual(store.backup_pgs, [2])
        self.assertEqual(len(store.backup_bandwidth), 1)
        self.assertGreater(store.backup_bandwidth[0], 0)

    def test_v2_get_skips_failed_objects(self):
        """A failed get moved no data: only pages whose objects were all read
        count, and the bandwidth sample only covers the bytes read."""
        store, fake_store = _make_store(
            extra_backend_tag="tag", enable_storage_metrics=True
        )
        store.register_mem_host_pool_v2(FakeIndexerPool(), PoolName.INDEXER)
        fake_store.fail_get_keys.update({"tag_page1__indexer"})

        with patch(
            "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store.time.perf_counter",
            side_effect=[0.0, 0.5],
        ):
            store.batch_get_v2(
                [
                    PoolTransfer(
                        name=PoolName.INDEXER,
                        keys=["page0", "page1", "page2"],
                        host_indices=torch.tensor([0, 1, 2]),
                    )
                ]
            )

        # page1 read failed; page0 and page2 were read (8 bytes each).
        self.assertEqual(store.prefetch_pgs, [2])
        self.assertEqual(len(store.prefetch_bandwidth), 1)
        self.assertEqual(store.prefetch_bandwidth[0], 16 / 0.5 / (1 << 30))

    def test_v2_get_all_failed_records_nothing(self):
        store, fake_store = _make_store(
            extra_backend_tag="tag", enable_storage_metrics=True
        )
        store.register_mem_host_pool_v2(FakeIndexerPool(), PoolName.INDEXER)
        fake_store.fail_get_keys.update({"tag_page0__indexer"})

        store.batch_get_v2(
            [
                PoolTransfer(
                    name=PoolName.INDEXER,
                    keys=["page0"],
                    host_indices=torch.tensor([0]),
                )
            ]
        )

        self.assertEqual(store.prefetch_pgs, [])
        self.assertEqual(store.prefetch_bandwidth, [])

    def test_v2_set_partial_page_failure_does_not_count_page(self):
        """A page whose objects did not all land is not a backed-up page, and
        the bandwidth sample only covers the bytes actually written."""

        class TwoObjectDraftPool:
            page_size = 1

            def __init__(self):
                self.kv_buffer = torch.empty((128,), dtype=torch.uint8)

            def get_page_buffer_meta(self, indices):
                ptrs, sizes = [], []
                for i in indices:
                    ptrs.extend([5000 + int(i) * 10, 5001 + int(i) * 10])
                    sizes.extend([8, 8])
                return ptrs, sizes

        store, fake_store = _make_store(
            extra_backend_tag="tag", enable_storage_metrics=True
        )
        store.register_mem_host_pool_v2(TwoObjectDraftPool(), PoolName.DRAFT)
        fake_store.fail_put_keys.update({"tag_page1_0_draft_v"})

        with patch(
            "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store.time.perf_counter",
            side_effect=[0.0, 0.5],
        ):
            store.batch_set_v2(
                [
                    PoolTransfer(
                        name=PoolName.DRAFT,
                        keys=["page0", "page1"],
                        host_indices=torch.tensor([5, 6]),
                    )
                ]
            )

        # page1's v failed, so only page0 is fully backed up.
        self.assertEqual(store.backup_pgs, [1])
        self.assertEqual(len(store.backup_bandwidth), 1)
        self.assertEqual(store.backup_bandwidth[0], 24 / 0.5 / (1 << 30))


if __name__ == "__main__":
    unittest.main(verbosity=3)
