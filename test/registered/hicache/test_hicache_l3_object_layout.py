"""
Unit tests for the HiCache L3 (mooncake) object-key layout reported to external
KV routers via GET /get_hicache_l3_cache_layout.

python3 -m unittest hicache.test_hicache_l3_object_layout.TestHiCacheL3ObjectLayout
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    SidecarPoolSpec,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
    MooncakeBaseStore,
    MooncakeStore,
)
from sglang.srt.runtime_context import (
    get_context,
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

    def test_hybrid_layout_lists_shared_and_sharded_keys(self):
        from sglang.srt.mem_cache.hybrid_cache import linker_pool_assembler

        store = self._store(mla_suffix="tp1_pp0")
        store.is_mla_backend = False
        store.direct_tp_suffixes = ("tp0_pp0", "tp1_pp0")
        store.pool_suffixes = {PoolName.KV: "tpshared_v1_pp0"}
        for name in (PoolName.KV, PoolName.MAMBA):
            store.registered_pools[name] = linker_pool_assembler.DevicePoolEntry(
                name=name,
                indices_from_pool=name,
                device_pool=None,
                components=[[torch.empty(1)]],
                layer_mapping={0: 0},
                page_size=64,
                rows_are_pages=True,
            )
        layout = store.describe_l3_object_layout(
            sidecar_pool_specs=(), window_trailing_pages={}, page_size=64
        )
        kv_tag = store.registered_pools[PoolName.KV].key_tag
        mamba_tag = store.registered_pools[PoolName.MAMBA].key_tag
        self.assertTrue(layout["enabled"])
        kv, state = layout["hicache_object_layout"]["pools"]
        self.assertEqual(kv["suffixes"], [f"_tpshared_v1_pp0_{kv_tag}_k"])
        self.assertEqual(
            state["suffixes"],
            [f"_tp0_pp0_{mamba_tag}_mamba", f"_tp1_pp0_{mamba_tag}_mamba"],
        )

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


if __name__ == "__main__":
    unittest.main()
