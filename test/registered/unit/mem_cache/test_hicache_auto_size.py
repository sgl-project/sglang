import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.arg_groups.hicache_hook import parse_hicache_size_by_headroom
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.mem_cache import hicache_auto_size as sizing
from sglang.srt.mem_cache import host_memory
from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.router import KVLayerRouter, PlainPoolRouter
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.pool_host import base, common, rocm_budget
from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.runtime_context import get_context, get_memory
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _leaf(pool):
    """Route a fake leaf pool as its own one sub-pool."""
    pool.start_layer, pool.layer_num = 0, 1
    pool.layer_router = PlainPoolRouter(pool, IdSpaceKind.FULL)
    return pool


def _windowed(pool, full_layers=None, swa_layers=None):
    """Route a fake pool over its full and sliding-window sub-pool views."""
    pool.layer_router = KVLayerRouter.from_layer_maps(
        pool,
        [
            (IdSpaceKind.FULL, pool.full_kv_pool, full_layers or {}),
            (IdSpaceKind.SLIDING_WINDOW, pool.swa_kv_pool, swa_layers or {}),
        ],
    )
    return pool


class TestHiCacheAutoSize(CustomTestCase):
    def test_hybrid_target_draft_uses_its_sidecar_slot_capacity(self):
        # EAGLE3 can pair a hybrid target with a plain MHA draft. Full drafts
        # follow full target slots; SWA drafts follow the smaller SWA capacity.
        target = _windowed(
            Mock(
                spec=SWAKVPool,
                size=128,
                full_kv_pool=_leaf(
                    Mock(
                        size=128,
                        host_capacity_bytes=None,
                        get_kv_size_bytes=Mock(return_value=4096),
                    )
                ),
                swa_kv_pool=_leaf(
                    Mock(
                        size=32,
                        host_capacity_bytes=None,
                        get_kv_size_bytes=Mock(return_value=1024),
                    )
                ),
            )
        )
        draft_mha = _leaf(
            Mock(
                spec=MHATokenToKVPool,
                size=16,
                host_capacity_bytes=None,
                get_kv_size_bytes=Mock(return_value=(128, 128)),
            )
        )
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=SimpleNamespace(holds_state_slots=False),
            token_to_kv_pool_allocator=Mock(
                get_kvcache=Mock(return_value=target), storage=None
            ),
            page_size=2,
        )
        for draft, expected_sidecar_bytes in (
            (draft_mha, 2048),
            (
                _windowed(
                    Mock(
                        spec=BaseSWAKVPool,
                        full_kv_pool=draft_mha,
                        swa_kv_pool=draft_mha,
                    )
                ),
                512,
            ),
            # A draft with routed full and SWA layers gets both sidecars.
            (
                _windowed(
                    Mock(
                        spec=BaseSWAKVPool,
                        full_kv_pool=draft_mha,
                        swa_kv_pool=draft_mha,
                    ),
                    full_layers={2: 0},
                    swa_layers={0: 0},
                ),
                2048 + 512,
            ),
        ):
            with self.subTest(
                draft_type=type(draft).__name__, bytes=expected_sidecar_bytes
            ):
                plan = Mock(mode="sidecar", device_pools=(draft,))
                self.assertEqual(
                    sizing._estimate_hicache_bytes(params, plan),
                    4096 + 1024 + expected_sidecar_bytes,
                )

    def test_unified_views_are_sized_from_host_capacity(self):
        """Unified sub-pools answer get_kv_size_bytes with zero (UnifiedKVPool
        logs the shared buffer once) and publish host_capacity_bytes instead,
        the weight the explicit host-size split already uses. An estimate taken
        from get_kv_size_bytes is zero device bytes, and the default ratio then
        divides by it."""
        target = _windowed(
            Mock(
                spec=SWAKVPool,
                size=128,
                full_kv_pool=_leaf(
                    Mock(
                        size=128,
                        host_capacity_bytes=4096,
                        get_kv_size_bytes=Mock(return_value=(0, 0)),
                    )
                ),
                swa_kv_pool=_leaf(
                    Mock(
                        size=32,
                        host_capacity_bytes=1024,
                        get_kv_size_bytes=Mock(return_value=(0, 0)),
                    )
                ),
            )
        )
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=SimpleNamespace(holds_state_slots=False),
            token_to_kv_pool_allocator=Mock(
                get_kvcache=Mock(return_value=target), storage=None
            ),
            page_size=2,
        )
        self.assertEqual(sizing._estimate_hicache_bytes(params, None), 4096 + 1024)

    def test_default_ratio_fits_host_budget_and_pools_book_it(self):
        """With only --enable-hierarchical-cache the default ratio shrinks to the
        per-rank budget, pools book one snapshot, and an explicit ratio opts out."""
        pool = MHATokenToKVPool(
            size=128,
            page_size=2,
            dtype=torch.float16,
            head_num=2,
            head_dim=4,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
        )
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=SimpleNamespace(holds_state_slots=False),
            token_to_kv_pool_allocator=Mock(
                get_kvcache=Mock(return_value=pool), storage=None
            ),
            page_size=2,
        )
        rank_budget = 10_000
        # Four ranks per host (e.g. TP8 over two 4-GPU nodes) share what psutil reports.
        host_free = base.HICACHE_HOST_MEMORY_RESERVE_BYTES + 4 * rank_budget
        with (
            get_context().override_server_args(enable_hierarchical_cache=True),
            patch.object(base, "ranks_per_host", return_value=4),
            patch.object(base, "available_host_memory_bytes", return_value=host_free),
            sizing.auto_size_hicache(params, None, enabled=True),
        ):
            ratio = get_memory().hicache_ratio
            self.assertLess(ratio, 2.0)
            host = MHATokenToKVPoolHost(
                pool.get_device_pool_infos()[0].buffer_info,
                ratio,
                0,
                2,
                "layer_first",
                pin_memory=False,
                device="cpu",
                device_capacity_tokens=pool.size
                if pool.host_capacity_tokens is None
                else pool.host_capacity_tokens,
                start_layer=pool.start_layer,
                end_layer=pool.end_layer,
                write_back_staging=pool.hicache_write_back_staging,
            )
            self.assertLessEqual(host.size * host.size_per_token, 0.8 * rank_budget)
            with self.assertRaisesRegex(ValueError, "Not enough host memory"):
                MHATokenToKVPoolHost(
                    pool.get_device_pool_infos()[0].buffer_info,
                    ratio,
                    0,
                    2,
                    "layer_first",
                    pin_memory=False,
                    device="cpu",
                    device_capacity_tokens=pool.size
                    if pool.host_capacity_tokens is None
                    else pool.host_capacity_tokens,
                    start_layer=pool.start_layer,
                    end_layer=pool.end_layer,
                    write_back_staging=pool.hicache_write_back_staging,
                )
        self.assertIsNone(base._host_memory_budget.get())

        explicit = ServerArgs(model_path="dummy", hicache_ratio=2.0)
        explicit.resolve_once()
        self.assertIsNone(
            resolution_result(explicit, "hicache_host_memory_fraction", 0.8)
        )


class TestRocmPinnableShare(CustomTestCase):
    def test_hip_host_malloc_pools_fit_the_free_gtt(self):
        """hipHostMalloc pools draw on GTT shared with every process on the node: a
        share cut from the TTM limit or the GTT total overflows it. Other memory is
        registered, not GTT, and keeps the TTM share."""
        gib = 1024**3
        with tempfile.TemporaryDirectory() as root:
            device = os.path.join(root, "card0", "device")
            os.makedirs(device)
            for name, gtt in (("total", 1376), ("used", 300)):
                with open(os.path.join(device, f"mem_info_gtt_{name}"), "w") as f:
                    f.write(str(gtt * gib))
            gtt_free = rocm_budget._gtt_free_bytes(Path(root))
        self.assertEqual(gtt_free, 1076 * gib)

        def share(limit_gib):
            return (limit_gib * gib - rocm_budget.ROCM_PINNED_RESERVE_BYTES * 8) // 8

        # (gfx950, allocator) -> GiB the 8 ranks' shares are cut from
        cases = (
            (True, common.HostTensorAllocator, 1076),
            (False, common.HostTensorAllocator, 1076),
            (True, None, 1536),
        )
        for gfx950, allocator, limit_gib in cases:
            with (
                self.subTest(gfx950=gfx950, allocator=allocator),
                patch.object(common, "_is_hip", True),
                patch.dict(os.environ, {"HSA_USERPTR_FOR_PAGED_MEM": "0"}),
                patch.object(rocm_budget, "is_gfx95_supported", return_value=gfx950),
                patch.object(rocm_budget.base, "ranks_per_host", return_value=8),
                patch.object(rocm_budget, "_ttm_limit_bytes", return_value=1536 * gib),
                patch.object(rocm_budget, "_gtt_free_bytes", return_value=gtt_free),
            ):
                self.assertEqual(
                    rocm_budget.rocm_pinnable_share_bytes(allocator), share(limit_gib)
                )

    def test_hip_host_malloc_pools_get_no_hugetlb_credit(self):
        """hipHostMalloc ignores the hugepage policy, so free hugepages must not let
        a pool larger than the free GTT pass preflight."""
        with (
            patch.object(common, "_is_hip", True),
            patch.dict(
                os.environ,
                {"HSA_USERPTR_FOR_PAGED_MEM": "0", "SGLANG_HUGEPAGE_SIZE": "2MB"},
            ),
        ):
            self.assertFalse(base._hugetlb_supported(common.HostTensorAllocator, "cpu"))


class TestHiCacheSizeByHeadroom(CustomTestCase):
    def test_spec_picks_the_highest_reached_threshold(self):
        entries = parse_hicache_size_by_headroom("735:180, 760:185,0:170")
        self.assertEqual(entries, ((760.0, 185), (735.0, 180), (0.0, 170)))
        for headroom, size in ((800.0, 185), (760.0, 185), (745.5, 180), (712.0, 170)):
            self.assertEqual(
                sizing._hicache_size_for_headroom(
                    headroom_gib=headroom, entries=entries, default_size=150
                ),
                size,
            )
        self.assertEqual(
            sizing._hicache_size_for_headroom(
                headroom_gib=700.0,
                entries=parse_hicache_size_by_headroom("760:185,735:180"),
                default_size=170,
            ),
            170,
        )

    def test_malformed_spec_fails_naming_the_flag(self):
        for spec in (
            "760",
            "760:x",
            "-1:170",
            "760:0",
            "",
            "760:185,",
            "nan:170",
            "inf:170",
        ):
            with self.subTest(spec=spec):
                with self.assertRaisesRegex(ValueError, "--hicache-size-by-headroom"):
                    parse_hicache_size_by_headroom(spec)

    def _run_explicit_size(self, *, hicache_size, spec, headroom_gib, peer_size=None):
        """Enter auto-sizing for an explicit --hicache-size and return the
        resolved size plus the headroom probe. A peer_size simulates another
        node's pick arriving through the cross-rank collective."""
        params = Mock(
            token_to_kv_pool_allocator=Mock(
                get_kvcache=Mock(return_value=SimpleNamespace(device="cpu"))
            )
        )
        probe = Mock(return_value=int(headroom_gib * 1024**3))
        reduce_ops = []

        def all_reduce(value, op, group):
            reduce_ops.append(op)
            value.fill_(min(int(value.item()), peer_size))

        with (
            get_context().override_server_args(
                enable_hierarchical_cache=True,
                hicache_size=hicache_size,
                hicache_size_by_headroom=spec,
                hicache_host_memory_fraction=None,
            ),
            patch.object(
                torch.distributed, "is_initialized", return_value=peer_size is not None
            ),
            patch.object(torch.distributed, "all_reduce", side_effect=all_reduce),
            patch.object(torch.distributed, "barrier"),
            patch.object(sizing, "get_parallel"),
            patch.object(base, "ranks_per_host", return_value=4),
            patch.object(base, "available_host_memory_bytes", return_value=1 << 40),
            patch.object(sizing, "available_host_memory_bytes", probe),
            sizing.auto_size_hicache(params, None, enabled=True),
        ):
            if peer_size is not None:
                self.assertEqual(reduce_ops, [torch.distributed.ReduceOp.MIN])
            return get_memory().hicache_size, probe

    def test_headroom_class_overrides_the_explicit_size(self):
        size, probe = self._run_explicit_size(
            hicache_size=170, spec="760:185,735:180", headroom_gib=812.5
        )
        self.assertEqual(size, 185)
        probe.assert_called_once()
        size, _ = self._run_explicit_size(
            hicache_size=170, spec="760:185,735:180", headroom_gib=711.5
        )
        self.assertEqual(size, 170)

    def test_every_rank_takes_the_smallest_pick(self):
        """Ranks with different host pool sizes would evict and match different
        prefixes, so a node with less headroom lowers every rank's size."""
        size, _ = self._run_explicit_size(
            hicache_size=170, spec="760:185,735:180", headroom_gib=812.5, peer_size=180
        )
        self.assertEqual(size, 180)

    def test_unset_spec_keeps_the_explicit_size_without_probing(self):
        size, probe = self._run_explicit_size(
            hicache_size=170, spec=None, headroom_gib=812.5
        )
        self.assertEqual(size, 170)
        probe.assert_not_called()

    def test_cgroup_discovery_error_falls_back_to_host_memory(self):
        """A cgroup that cannot be read (e.g. above the namespace root) falls
        back to host available memory, as the explicit-size budget does,
        instead of failing startup."""
        with (
            get_context().override_server_args(
                enable_hierarchical_cache=True,
                hicache_size=170,
                hicache_size_by_headroom="760:185,735:180",
            ),
            patch.object(torch.distributed, "is_initialized", return_value=False),
            patch.object(
                host_memory,
                "_cgroup_memory_headroom",
                side_effect=RuntimeError("cgroup is outside the namespace root"),
            ),
            patch.object(
                host_memory.psutil,
                "virtual_memory",
                return_value=SimpleNamespace(available=int(812.5 * 1024**3)),
            ),
            patch.object(host_memory, "watermark_boost_hidden_bytes", return_value=0),
        ):
            sizing._size_hicache_by_headroom()
            self.assertEqual(get_memory().hicache_size, 185)

    def test_spec_requires_an_explicit_size(self):
        with self.assertRaisesRegex(ValueError, "explicit --hicache-size"):
            ServerArgs(
                model_path="dummy", hicache_size_by_headroom="760:185"
            ).resolve_once()


if __name__ == "__main__":
    unittest.main()
