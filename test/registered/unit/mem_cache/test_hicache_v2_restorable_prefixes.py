"""Unit tests for v2 restorable prefix intersection across L3 storage backends.

Pure CPU tests: no server, no CUDA, no external storage service required.
Run with:
    python3 -m pytest test/registered/unit/mem_cache/test_hicache_v2_restorable_prefixes.py -v
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

import importlib.util
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest import mock

from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.storage.hf3fs.storage_hf3fs import HiCacheHF3FS
from sglang.srt.mem_cache.storage.npu_memcache.npu_memcache_store import (
    NpuMemcacheStore,
)
from sglang.srt.mem_cache.storage.seaweedfs.seaweedfs_store import SeaweedFSStore
from sglang.srt.mem_cache.storage.sim_storage import SimHiCacheStorage
from sglang.srt.mem_cache.storage.umbp.umbp_store import UMBPStore
from sglang.test.test_utils import CustomTestCase


def _load_hicache_nixl_cls():
    if importlib.util.find_spec("nixl") is not None:
        from sglang.srt.mem_cache.storage.nixl.hicache_nixl import HiCacheNixl

        return HiCacheNixl

    nixl_mod = types.ModuleType("nixl")
    nixl_api = types.ModuleType("nixl._api")
    nixl_api.nixl_agent = object
    nixl_api.nixl_agent_config = object
    nixl_api.nixlBind = object
    with mock.patch.dict(sys.modules, {"nixl": nixl_mod, "nixl._api": nixl_api}):
        from sglang.srt.mem_cache.storage.nixl.hicache_nixl import HiCacheNixl

        return HiCacheNixl


class TestRestorablePrefixHelper(CustomTestCase):
    def setUp(self):
        super().setUp()
        from sglang.srt.mem_cache.hicache_storage import (
            restorable_prefix_pages_for_pool,
        )

        self._helper = restorable_prefix_pages_for_pool

    def test_empty_input(self):
        self.assertEqual(self._helper([], PoolHitPolicy.ALL_PAGES), [])
        self.assertEqual(self._helper([], PoolHitPolicy.TRAILING_PAGES), [])

    def test_all_pages_stops_at_first_miss(self):
        self.assertEqual(
            self._helper([True, True, False, True], PoolHitPolicy.ALL_PAGES),
            [1, 2],
        )
        self.assertEqual(
            self._helper([False, True, True], PoolHitPolicy.ALL_PAGES),
            [],
        )

    def test_trailing_pages_window_sizes(self):
        # Present at 1-based pages {1, 3, 4}
        present = [True, False, True, True]
        self.assertEqual(
            self._helper(present, PoolHitPolicy.TRAILING_PAGES, 1),
            [1, 3, 4],
        )
        # Window=2 requires page 1 for prefix=1, [1,2] for prefix=2, [2,3] for 3, [3,4] for 4
        self.assertEqual(
            self._helper(present, PoolHitPolicy.TRAILING_PAGES, 2),
            [1, 4],
        )
        # Leading miss means neither prefix 1 nor prefix 2 has full trailing window
        self.assertEqual(
            self._helper([False, True, True], PoolHitPolicy.TRAILING_PAGES, 2),
            [3],
        )

    def test_unsupported_policy_raises(self):
        with self.assertRaises(ValueError):
            self._helper([True], "unsupported")  # type: ignore[arg-type]


class TestV2RestorablePrefixIntersection(CustomTestCase):
    KEYS = ["p0", "p1", "p2", "p3"]

    def _trailing_transfer(self, pool_name: PoolName, window: int = 1) -> PoolTransfer:
        return PoolTransfer(
            name=pool_name,
            keys=self.KEYS[:window],
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        )

    def _make_seaweedfs(self, kv_pages: int, present_keys: set[str]) -> SeaweedFSStore:
        store = SeaweedFSStore.__new__(SeaweedFSStore)
        executor = ThreadPoolExecutor(max_workers=2)
        self.addCleanup(executor.shutdown, wait=True)
        store._executor = executor
        store._mamba_rank_tag = ""
        store.batch_exists = lambda keys, extra_info=None: kv_pages
        store.exists = lambda key: key in present_keys
        return store

    def _make_sim(self, present_scoped: set[str]) -> SimHiCacheStorage:
        store = SimHiCacheStorage.__new__(SimHiCacheStorage)
        store.write_gbps = -1.0
        store.read_gbps = -1.0
        store.op_latency_s = 0.0
        store._lock = threading.Lock()
        store._keys = set(present_scoped)
        return store

    def _make_umbp(
        self,
        kv_pages: int,
        present_keys: set[str],
        queried_log: list[list[str]] | None = None,
    ) -> UMBPStore:
        store = UMBPStore.__new__(UMBPStore)
        store._kv_anchor_is_logical = False
        store.kv_rank_suffix = "0"
        store.mha_suffix = "0"
        store.is_mla_backend = False
        store.config_prefix = ""
        store.registered_pools = {
            PoolName.MAMBA: SimpleNamespace(conv_buffer=[], temporal_state_elem_size=1),
            PoolName.SWA: SimpleNamespace(components=("kv",)),
            PoolName.INDEXER: SimpleNamespace(components=("kv",)),
        }
        store.batch_exists = lambda keys, extra_info=None: kv_pages

        def _client_batch_exists(component_keys):
            if queried_log is not None:
                queried_log.append(list(component_keys))
            return [k in present_keys for k in component_keys]

        store.client = SimpleNamespace(batch_exists=_client_batch_exists)
        return store

    def _make_nixl(self, kv_pages: int, present_keys: set[str]):
        HiCacheNixl = _load_hicache_nixl_cls()
        store = HiCacheNixl.__new__(HiCacheNixl)
        store.registered_pools = {
            PoolName.MAMBA: SimpleNamespace(),
            PoolName.SWA: SimpleNamespace(),
            PoolName.INDEXER: SimpleNamespace(),
        }
        store._hybrid_pool_ctx = {
            name: SimpleNamespace(host_pool=object(), is_zero_copy=False)
            for name in store.registered_pools
        }
        store.batch_exists = lambda keys, extra_info=None: kv_pages
        store._get_component_key = lambda k, pool_name=None: (
            k if pool_name is None else f"{k}_{pool_name}"
        )
        store._query_keys_exist = lambda component_keys: [
            k in present_keys for k in component_keys
        ]
        return store

    def _make_npu_memcache(
        self,
        kv_pages: int,
        present_keys: set[str],
        queried_log: list[list[str]] | None = None,
    ) -> NpuMemcacheStore:
        store = NpuMemcacheStore.__new__(NpuMemcacheStore)
        store.extra_backend_tag = None
        store.mha_suffix = "0"
        store.mla_suffix = "0"
        store.registered_pools = {
            PoolName.MAMBA: SimpleNamespace(conv_buffer=[], temporal_state_elem_size=1),
        }
        store.batch_exists = lambda keys, extra_info=None: kv_pages

        def _batch_exist(component_keys):
            if queried_log is not None:
                queried_log.append(list(component_keys))
            return [1 if k in present_keys else 0 for k in component_keys]

        store._batch_exist = _batch_exist
        return store

    def _make_hf3fs(self, kv_pages: int, present_keys: set[str]) -> HiCacheHF3FS:
        store = HiCacheHF3FS.__new__(HiCacheHF3FS)
        store.rank = 0
        store.is_mla_model = False
        store._pool_storage_ctx = {
            PoolName.MAMBA: SimpleNamespace(namespace=PoolName.MAMBA),
            PoolName.SWA: SimpleNamespace(namespace=PoolName.SWA),
            PoolName.INDEXER: SimpleNamespace(namespace=PoolName.INDEXER),
        }
        store.batch_exists = lambda keys, extra_info=None: kv_pages
        store.metadata_client = SimpleNamespace(
            exists=lambda rank, component_keys, namespace: [
                k in present_keys for k in component_keys
            ]
        )
        return store

    def test_intersects_sparse_trailing_pools_across_all_backends(self):
        # Pool 1: {1, 3}, Pool 2: {1, 2} -> intersection is {1}, not min(3, 2) = 2.
        transfers_mamba_swa = [
            self._trailing_transfer(PoolName.MAMBA),
            self._trailing_transfer(PoolName.SWA),
        ]
        transfers_mamba_draft = [
            self._trailing_transfer(PoolName.MAMBA),
            self._trailing_transfer(PoolName.DRAFT),
        ]

        stores_and_transfers = [
            (
                "seaweedfs",
                self._make_seaweedfs(4, {"p0.mamba", "p2.mamba", "p0.swa", "p1.swa"}),
                transfers_mamba_swa,
                PoolName.SWA,
            ),
            (
                "sim",
                self._make_sim(
                    set(self.KEYS)
                    | {
                        SimHiCacheStorage._scoped(PoolName.MAMBA, "p0"),
                        SimHiCacheStorage._scoped(PoolName.MAMBA, "p2"),
                        SimHiCacheStorage._scoped(PoolName.SWA, "p0"),
                        SimHiCacheStorage._scoped(PoolName.SWA, "p1"),
                    }
                ),
                transfers_mamba_swa,
                PoolName.SWA,
            ),
            (
                "umbp",
                self._make_umbp(
                    4,
                    {
                        "p0_0_temporal",
                        "p2_0_temporal",
                        f"p0_0_{PoolName.SWA}",
                        f"p1_0_{PoolName.SWA}",
                    },
                ),
                transfers_mamba_swa,
                PoolName.SWA,
            ),
            (
                "nixl",
                self._make_nixl(
                    4,
                    {
                        f"p0_{PoolName.MAMBA}",
                        f"p2_{PoolName.MAMBA}",
                        f"p0_{PoolName.SWA}",
                        f"p1_{PoolName.SWA}",
                    },
                ),
                transfers_mamba_swa,
                PoolName.SWA,
            ),
            (
                "npu_memcache",
                self._make_npu_memcache(
                    4,
                    {
                        "p0_0_temporal",
                        "p2_0_temporal",
                        "p0_0_k",
                        "p0_0_v",
                        "p1_0_k",
                        "p1_0_v",
                    },
                ),
                transfers_mamba_draft,
                PoolName.DRAFT,
            ),
            (
                "hf3fs",
                self._make_hf3fs(
                    4,
                    {
                        f"p0_{PoolName.MAMBA}",
                        f"p2_{PoolName.MAMBA}",
                        f"p0_{PoolName.SWA}",
                        f"p1_{PoolName.SWA}",
                    },
                ),
                transfers_mamba_swa,
                PoolName.SWA,
            ),
        ]

        for name, store, transfers, second_pool in stores_and_transfers:
            with self.subTest(backend=name):
                res = store.batch_exists_v2(self.KEYS, transfers)
                self.assertEqual(res.kv_hit_pages, 1)
                self.assertEqual(res.restorable_prefix_pages, [1])
                self.assertEqual(
                    res.extra_pool_hit_pages,
                    {PoolName.KV: 4, PoolName.MAMBA: 3, second_pool: 2},
                )

    def test_disjoint_trailing_pools_yield_zero_across_all_backends(self):
        # Pool 1: {2}, Pool 2: {3} -> intersection is empty -> kv_hit_pages == 0.
        transfers_mamba_swa = [
            self._trailing_transfer(PoolName.MAMBA),
            self._trailing_transfer(PoolName.SWA),
        ]
        transfers_mamba_draft = [
            self._trailing_transfer(PoolName.MAMBA),
            self._trailing_transfer(PoolName.DRAFT),
        ]

        stores = [
            (
                "seaweedfs",
                self._make_seaweedfs(4, {"p1.mamba", "p2.swa"}),
                transfers_mamba_swa,
            ),
            (
                "sim",
                self._make_sim(
                    set(self.KEYS)
                    | {
                        SimHiCacheStorage._scoped(PoolName.MAMBA, "p1"),
                        SimHiCacheStorage._scoped(PoolName.SWA, "p2"),
                    }
                ),
                transfers_mamba_swa,
            ),
            (
                "umbp",
                self._make_umbp(4, {"p1_0_temporal", f"p2_0_{PoolName.SWA}"}),
                transfers_mamba_swa,
            ),
            (
                "nixl",
                self._make_nixl(4, {f"p1_{PoolName.MAMBA}", f"p2_{PoolName.SWA}"}),
                transfers_mamba_swa,
            ),
            (
                "npu_memcache",
                self._make_npu_memcache(4, {"p1_0_temporal", "p2_0_k", "p2_0_v"}),
                transfers_mamba_draft,
            ),
            (
                "hf3fs",
                self._make_hf3fs(4, {f"p1_{PoolName.MAMBA}", f"p2_{PoolName.SWA}"}),
                transfers_mamba_swa,
            ),
        ]

        for name, store, transfers in stores:
            with self.subTest(backend=name):
                res = store.batch_exists_v2(self.KEYS, transfers)
                self.assertEqual(res.kv_hit_pages, 0)
                self.assertEqual(res.restorable_prefix_pages, [])

    def test_single_sparse_trailing_pool_populates_restorable_prefix_pages(self):
        # Single pool at {1, 3} must report restorable_prefix_pages=[1, 3] for TP sync.
        transfer = [self._trailing_transfer(PoolName.MAMBA)]
        stores = [
            ("seaweedfs", self._make_seaweedfs(4, {"p0.mamba", "p2.mamba"})),
            (
                "sim",
                self._make_sim(
                    set(self.KEYS)
                    | {
                        SimHiCacheStorage._scoped(PoolName.MAMBA, "p0"),
                        SimHiCacheStorage._scoped(PoolName.MAMBA, "p2"),
                    }
                ),
            ),
            ("umbp", self._make_umbp(4, {"p0_0_temporal", "p2_0_temporal"})),
            (
                "nixl",
                self._make_nixl(4, {f"p0_{PoolName.MAMBA}", f"p2_{PoolName.MAMBA}"}),
            ),
            (
                "npu_memcache",
                self._make_npu_memcache(4, {"p0_0_temporal", "p2_0_temporal"}),
            ),
            (
                "hf3fs",
                self._make_hf3fs(4, {f"p0_{PoolName.MAMBA}", f"p2_{PoolName.MAMBA}"}),
            ),
        ]

        for name, store in stores:
            with self.subTest(backend=name):
                res = store.batch_exists_v2(self.KEYS, transfer)
                self.assertEqual(res.kv_hit_pages, 3)
                self.assertEqual(res.restorable_prefix_pages, [1, 3])
                self.assertEqual(
                    res.extra_pool_hit_pages, {PoolName.KV: 4, PoolName.MAMBA: 3}
                )

    def test_trailing_window_gt1_and_all_pages_mixed(self):
        # KV=4, INDEXER(ALL_PAGES)=[T, T, T, F] -> {1,2,3},
        # MAMBA(TRAILING window=2)=[T, F, T, T] -> {1} within {1,2,3}.
        store = self._make_sim(
            set(self.KEYS)
            | {
                SimHiCacheStorage._scoped(PoolName.INDEXER, "p0"),
                SimHiCacheStorage._scoped(PoolName.INDEXER, "p1"),
                SimHiCacheStorage._scoped(PoolName.INDEXER, "p2"),
                SimHiCacheStorage._scoped(PoolName.MAMBA, "p0"),
                SimHiCacheStorage._scoped(PoolName.MAMBA, "p2"),
                SimHiCacheStorage._scoped(PoolName.MAMBA, "p3"),
            }
        )
        res = store.batch_exists_v2(
            self.KEYS,
            [
                PoolTransfer(
                    name=PoolName.INDEXER,
                    keys=self.KEYS,
                    hit_policy=PoolHitPolicy.ALL_PAGES,
                ),
                self._trailing_transfer(PoolName.MAMBA, window=2),
            ],
        )
        self.assertEqual(res.kv_hit_pages, 1)
        self.assertEqual(res.restorable_prefix_pages, [1])

    def test_empty_kv_prefix_returns_empty_restorable(self):
        transfer = [self._trailing_transfer(PoolName.MAMBA)]
        stores = [
            self._make_seaweedfs(0, set()),
            self._make_sim(set()),
            self._make_umbp(0, set()),
            self._make_nixl(0, set()),
            self._make_npu_memcache(0, set()),
            self._make_hf3fs(0, set()),
        ]
        for store in stores:
            res = store.batch_exists_v2(self.KEYS, transfer)
            self.assertEqual(res.kv_hit_pages, 0)
            self.assertEqual(res.extra_pool_hit_pages, {})
            self.assertEqual(res.restorable_prefix_pages, [])

    def test_fail_closed_and_query_narrowing_preserved(self):
        # UMBP short client response fails closed with restorable=[].
        umbp_short = self._make_umbp(4, set())
        umbp_short.client = SimpleNamespace(batch_exists=lambda _: [True])
        res = umbp_short.batch_exists_v2(
            self.KEYS, [self._trailing_transfer(PoolName.SWA)]
        )
        self.assertEqual((res.kv_hit_pages, res.restorable_prefix_pages), (0, []))

        # UMBP narrows the second pool query to the max restorable page from the first.
        queried: list[list[str]] = []
        umbp_narrow = self._make_umbp(
            4,
            {"p0_0_temporal", "p1_0_temporal", f"p0_0_{PoolName.SWA}"},
            queried_log=queried,
        )
        res = umbp_narrow.batch_exists_v2(
            self.KEYS,
            [
                self._trailing_transfer(PoolName.MAMBA),
                self._trailing_transfer(PoolName.SWA),
            ],
        )
        self.assertEqual((res.kv_hit_pages, res.restorable_prefix_pages), (1, [1]))
        self.assertEqual(
            queried[1],
            [f"p0_0_{PoolName.SWA}", f"p1_0_{PoolName.SWA}"],
        )

        # NpuMemcacheStore queries only qkeys[:max_pages] instead of all keys.
        npu_queried: list[list[str]] = []
        npu_store = self._make_npu_memcache(
            2, {"p0_0_temporal", "p1_0_temporal"}, queried_log=npu_queried
        )
        res = npu_store.batch_exists_v2(
            self.KEYS, [self._trailing_transfer(PoolName.MAMBA)]
        )
        self.assertEqual((res.kv_hit_pages, res.restorable_prefix_pages), (2, [1, 2]))
        self.assertEqual(npu_queried, [["p0_0_temporal", "p1_0_temporal"]])

        # NIXL unregistered pool and HF3FS missing pool ctx fail closed cleanly.
        nixl = self._make_nixl(4, set())
        res = nixl.batch_exists_v2(self.KEYS, [self._trailing_transfer(PoolName.DRAFT)])
        self.assertEqual((res.kv_hit_pages, res.restorable_prefix_pages), (0, []))

        hf3fs = self._make_hf3fs(4, set())
        res = hf3fs.batch_exists_v2(
            self.KEYS, [self._trailing_transfer(PoolName.DRAFT)]
        )
        self.assertEqual((res.kv_hit_pages, res.restorable_prefix_pages), (0, []))
