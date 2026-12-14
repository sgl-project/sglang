"""
Unit tests for the HiCache L3 (mooncake) object-key layout reported to external
KV routers via GET /get_hicache_l3_cache_layout.

python3 -m unittest hicache.test_hicache_l3_object_layout.TestHiCacheL3ObjectLayout
"""

import asyncio
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers import data_parallel_controller as dp_controller
from sglang.srt.managers.io_struct import GetHiCacheL3LayoutReq
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin
from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    SidecarPoolSpec,
    scheduler_info_with_live_layout,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
    MooncakeBaseStore,
    MooncakeStore,
)
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import (
    get_context,
    get_flags,
)

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _sidecar(pool_name: PoolName, hit_policy: PoolHitPolicy) -> SidecarPoolSpec:
    indices_from_pool = (
        PoolName.SWA if hit_policy is PoolHitPolicy.TRAILING_PAGES else PoolName.KV
    )
    return SidecarPoolSpec(
        pool_name=pool_name,
        indices_from_pool=indices_from_pool,
        hit_policy=hit_policy,
    )


class TestHiCacheL3ObjectLayout(CustomTestCase):
    def setUp(self):
        super().setUp()
        override = get_context().override_server_args(tp_size=1, pp_size=1, dp_size=2)
        override.install()
        self.addCleanup(override.restore)

    def _store(self, *, mla_suffix="", pp_rank=0, pp_size=1, registered=()):
        store = MooncakeStore.__new__(MooncakeStore)
        # Only the storage/network boundary is replaced; key generation is real.
        store.registered_pools = {name: self._host_pool() for name in registered}
        store.mem_pool_host = self._host_pool()
        store.mem_pool_host.kv_buffer = None
        store.mla_suffix = mla_suffix
        store.mha_suffix = "0"
        store.is_mla_backend = True
        store.pp_rank = pp_rank
        store.pp_size = pp_size
        store.dcp_size = 1
        store.config_prefix = "tag_my-model"
        store.should_split_heads = False
        store.unified_suffixes = None
        store.unified_chunk_spans = None
        store.enable_storage_metrics = False
        store._use_group_semantics = False
        return store

    @staticmethod
    def _host_pool(objects_per_page=1):
        return SimpleNamespace(
            kv_buffer=object(),
            page_size=64,
            get_page_buffer_meta=lambda indices: (
                [128] * objects_per_page,
                [64] * objects_per_page,
            ),
        )

    @staticmethod
    def _scheduler(store=None, *, hierarchical=True):
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.enable_hierarchical_cache = hierarchical
        scheduler.enable_unified_cache_external_linker = False
        scheduler.page_size = 64
        scheduler.max_total_num_tokens = 8192
        scheduler.max_req_len = 4102
        scheduler.max_req_input_len = 4096
        scheduler.startup_time = None
        cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
        cache.cache_controller = SimpleNamespace(
            storage_backend=store, storage_backend_type="mooncake" if store else None
        )
        cache.sidecar_pool_specs = []
        cache.components = {}
        cache._window_slots = ()
        scheduler.tree_cache = cache
        return scheduler

    def test_physical_primary_and_components_match_actual_write_keys(self):
        store = self._store(registered=(PoolName.SWA, PoolName.MAMBA, PoolName.INDEXER))
        store.mem_pool_host = self._host_pool()
        mamba = store.registered_pools[PoolName.MAMBA]
        mamba.conv_buffer = [object(), object()]
        mamba.temporal_state_elem_size = 1
        mamba.get_page_buffer_meta = self._host_pool(3).get_page_buffer_meta
        scheduler = self._scheduler(store)
        scheduler.tree_cache.components[ComponentType.SWA] = SimpleNamespace(
            full_window_pages=3, pool_name=PoolName.SWA
        )
        scheduler.tree_cache._window_slots = (ComponentType.SWA,)
        scheduler.tree_cache.sidecar_pool_specs = [
            _sidecar(PoolName.INDEXER, PoolHitPolicy.ALL_PAGES)
        ]

        layout = scheduler.get_hicache_l3_cache_layout(GetHiCacheL3LayoutReq()).layout
        pools = layout["hicache_object_layout"]["pools"]
        self.assertEqual([p["pool"] for p in pools], ["kv", "swa", "mamba", "indexer"])
        self.assertEqual(
            [p["hit_policy"] for p in pools],
            ["all_pages", "trailing_pages", "trailing_pages", "all_pages"],
        )
        self.assertEqual(pools[1]["trailing_pages"], 3)
        self.assertEqual(pools[2]["trailing_pages"], 1)
        self.assertNotIn("trailing_pages", pools[3])
        self.assertFalse(layout["enabled"])
        self.assertIn("Auxiliary", layout["reason"])

        written = []

        def put(keys, pointers, sizes, group_ids, session_ids=None):
            written.extend(keys)
            return [0] * len(keys)

        indices = torch.arange(64, dtype=torch.int64)
        with (
            patch.object(
                store, "_batch_exist", side_effect=lambda keys: [0] * len(keys)
            ),
            patch.object(store, "_put_batch_zero_copy_impl", side_effect=put),
        ):
            self.assertEqual(store.batch_set_v1(["page-hash"], indices), [True])
            store.batch_set_v2(
                [
                    PoolTransfer(name=name, keys=["page-hash"], host_indices=indices)
                    for name in store.registered_pools
                ]
            )
        self.assertEqual(
            written,
            [
                f"tag_my-model_page-hash{suffix}"
                for pool in pools
                for suffix in pool["suffixes"]
            ],
        )

    def test_current_dsv4_pools_match_registered_write_objects(self):
        names = tuple(
            name for name in PoolName if name.value.startswith("deepseek_v4_")
        )
        store = self._store()
        with patch.object(MooncakeBaseStore, "register_buffer"):
            for name in names:
                pool = self._host_pool()
                store.register_mem_host_pool_v2(pool, name)
        specs = [
            _sidecar(
                name,
                PoolHitPolicy.TRAILING_PAGES
                if name.value.endswith("_state")
                else PoolHitPolicy.ALL_PAGES,
            )
            for name in names
        ]
        indices = torch.arange(64, dtype=torch.int64)
        for prefix in (None, "tag_dsv4-format-v2"):
            with self.subTest(prefix=prefix):
                store.config_prefix = prefix
                layout = store.describe_l3_object_layout(
                    sidecar_pool_specs=specs,
                    window_trailing_pages={"swa": 3},
                    page_size=64,
                )
                self.assertTrue(layout["enabled"])
                objects = layout["hicache_object_layout"]
                self.assertEqual(objects["key_prefix"], prefix)
                self.assertEqual(
                    [entry["pool"] for entry in objects["pools"]], list(names)
                )
                written = []

                def put(keys, pointers, sizes, group_ids, session_ids=None):
                    written.extend(keys)
                    return [0] * len(keys)

                with (
                    patch.object(
                        store, "_batch_exist", side_effect=lambda keys: [0] * len(keys)
                    ),
                    patch.object(store, "_put_batch_zero_copy_impl", side_effect=put),
                ):
                    result = store.batch_set_v2(
                        [
                            PoolTransfer(name=name, keys=["hash"], host_indices=indices)
                            for name in names
                        ]
                    )
                self.assertEqual(set(result), set(names))
                self.assertEqual(
                    written,
                    [
                        f"{prefix + '_' if prefix is not None else ''}hash{suffix}"
                        for entry in objects["pools"]
                        for suffix in entry["suffixes"]
                    ],
                )
                for entry, spec in zip(objects["pools"], specs):
                    self.assertEqual(entry["hit_policy"], spec.hit_policy.value)
                    if spec.hit_policy == PoolHitPolicy.TRAILING_PAGES:
                        self.assertEqual(entry["trailing_pages"], 3)

    def test_primary_multibuffer_still_describes_one_object(self):
        """A layer-first MLA page packs several buffers into one physical key."""
        store = self._store()
        store.mem_pool_host = self._host_pool(4)
        layout = store.describe_l3_object_layout(
            sidecar_pool_specs=(), window_trailing_pages={}, page_size=64
        )
        self.assertTrue(layout["enabled"])
        self.assertEqual(
            layout["hicache_object_layout"]["pools"],
            [{"pool": "kv", "suffixes": ["__k"], "hit_policy": "all_pages"}],
        )
        keys, pointers, sizes = store._batch_preprocess(["hash"], torch.arange(64))
        self.assertEqual(keys, ["hash__k"])
        self.assertEqual(len(pointers[0]), 4)
        self.assertEqual(len(sizes[0]), 4)

    @staticmethod
    def _controller(controller_type):
        controller = controller_type.__new__(controller_type)
        controller.env_lock = threading.Lock()
        controller._scheduler_init_info_lock = threading.Lock()
        controller._scheduler_init_infos = []
        controller.scheduler_procs = []
        controller.local_kv_hint_sources = []
        controller.attn_replica_size = 1
        controller.prelaunched_schedulers = None
        return controller

    def test_different_or_missing_dp_layouts_disable_registration(self):
        """A mixed replica set must not silently advertise the first reply."""
        reply = self._scheduler(
            self._store(registered=(PoolName.INDEXER,))
        ).get_init_info()
        disabled_reply = self._scheduler(hierarchical=False).get_init_info()
        legacy_reply = {
            key: value for key, value in reply.items() if key != "hicache_object_layout"
        }
        different_reply = self._scheduler(
            self._store(registered=(PoolName.DEEPSEEK_V4_C4,))
        ).get_init_info()
        for other in (disabled_reply, legacy_reply, different_reply):
            with self.subTest(other=other):
                controller = self._controller(dp_controller.DataParallelController)
                controller._record_scheduler_init_infos([reply])
                controller._record_scheduler_init_infos([other])
                layout = controller.get_init_info()["hicache_object_layout"]
                self.assertFalse(layout["enabled"])
                self.assertIn("Inconsistent", layout["reason"])
        controller = self._controller(dp_controller.DataParallelController)
        controller._record_scheduler_init_infos([legacy_reply, legacy_reply])
        self.assertNotIn("hicache_object_layout", controller.get_init_info())

    def _stage_store(self, rank, size=2, *, mla=True):
        store = self._store(
            mla_suffix=str(rank),
            pp_rank=rank,
            pp_size=size,
            registered=(PoolName.INDEXER,),
        )
        store.is_mla_backend = mla
        return store

    def _merged(self, *stores):
        controller = self._controller(dp_controller.DataParallelController)
        for store in stores:
            reply = self._scheduler(store).get_init_info()
            controller._record_scheduler_init_infos([reply])
        return controller.get_init_info()["hicache_object_layout"]

    def test_pp_stage_replies_merge_into_one_complete_layout(self):
        stages = (self._stage_store(0), self._stage_store(1))
        for replicas in (stages, stages * 2):
            with self.subTest(replies=len(replicas)):
                layout = self._merged(*replicas)
                inner = layout["hicache_object_layout"]
                self.assertTrue(layout["enabled"])
                self.assertEqual(inner["pp_size"], 2)
                self.assertIsNone(inner["pp_rank"])
                self.assertEqual(
                    [s for pool in inner["pools"] for s in pool["suffixes"]],
                    ["_0_indexer", "_1_indexer"],
                )

    def test_weight_rotation_invalidates_the_merged_startup_layout(self):
        """A cached PP startup layout would keep advertising old Mooncake page keys."""
        startup = {
            "hicache_object_layout": self._merged(
                self._stage_store(0), self._stage_store(1)
            )
        }
        self.assertTrue(startup["hicache_object_layout"]["enabled"])
        scheduler = self._scheduler(self._stage_store(0))
        with get_flags().storage.override(weight_epoch="update:test"):
            live = scheduler.get_hicache_l3_cache_layout(GetHiCacheL3LayoutReq()).layout
        self.assertFalse(live["enabled"])
        readback = scheduler_info_with_live_layout(
            startup, [{}, {"hicache_object_layout": live}]
        )
        self.assertEqual(readback["hicache_object_layout"], live)

    def test_missing_or_conflicting_pp_stages_are_unavailable(self):
        layout = self._merged(self._stage_store(0))
        self.assertFalse(layout["enabled"])
        self.assertIn("Incomplete", layout["reason"])
        # The rank-local details survive so consumers can fall back.
        self.assertEqual(layout["hicache_object_layout"]["pp_size"], 2)
        self.assertEqual(layout["hicache_object_layout"]["pools"], [])
        layout = self._merged(self._stage_store(1))
        self.assertIn("Incomplete", layout["reason"])
        layout = self._merged(self._stage_store(0), self._stage_store(1, size=3))
        self.assertIn("Inconsistent", layout["reason"])
        disagreeing = self._stage_store(0)
        disagreeing.registered_pools[PoolName.DEEPSEEK_V4_C4] = self._host_pool()
        layout = self._merged(self._stage_store(0), disagreeing)
        self.assertIn("Inconsistent", layout["reason"])

    def test_tokenizer_control_and_endpoint_reject_inconsistent_replies(self):
        """The public endpoint must not discard a disagreeing DP reply."""
        from sglang.srt.entrypoints import http_server

        enabled = self._scheduler(self._store(registered=(PoolName.INDEXER,)))
        disabled = self._scheduler(hierarchical=False)
        schedulers = ()

        async def communicate(req):
            return [
                scheduler.get_hicache_l3_cache_layout(req) for scheduler in schedulers
            ]

        manager = SimpleNamespace(
            auto_create_handle_loop=lambda: None,
            get_hicache_l3_cache_layout_communicator=communicate,
        )

        async def collect():
            return await TokenizerControlMixin.get_hicache_l3_cache_layout(manager)

        manager.get_hicache_l3_cache_layout = collect
        with patch.object(
            http_server, "_global_state", SimpleNamespace(tokenizer_manager=manager)
        ):
            for schedulers, expected_enabled in (
                ((enabled, enabled), True),
                ((disabled, disabled), False),
                ((enabled, disabled), False),
                ((), False),
            ):
                with self.subTest(replies=len(schedulers), enabled=expected_enabled):
                    layout = asyncio.run(http_server.get_hicache_l3_cache_layout())
                    self.assertEqual(layout["enabled"], expected_enabled)
                    if not expected_enabled:
                        self.assertTrue(layout["reason"])


if __name__ == "__main__":
    unittest.main()
