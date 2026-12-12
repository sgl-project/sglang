import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.mem_cache import hicache_auto_size as sizing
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
from sglang.test.test_utils import CustomTestCase, run_distributed_test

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


def _tp_sync_worker(rank):
    """Two TP ranks with different local pinnable budgets (e.g. TP spanning
    two gfx950 hosts with different free GTT) must still clamp the
    ratio-sized Mamba host pool to the same page_num/size (the TP-group
    minimum), not each rank's own local headroom."""
    pool = Mock(size_per_token=10, page_size=1)
    # Rank 0's host has plenty of free GTT; rank 1's host is nearly exhausted.
    available_bytes = 2000 if rank == 0 else 100
    allocation_bytes = 1000
    fake_parallel = Mock(
        tp_group=Mock(world_size=2, cpu_group=torch.distributed.group.WORLD)
    )

    with (
        patch.object(rocm_budget, "is_gfx95_supported", return_value=True),
        patch("sglang.srt.runtime_context.get_parallel", return_value=fake_parallel),
        patch.object(rocm_budget.base, "host_memory_preflight", return_value=(42, 777)),
    ):
        new_alloc, new_avail = rocm_budget.clamp_mamba_pool(
            pool, 0, allocation_bytes, available_bytes
        )

    assert pool.page_num == 10, (rank, pool.page_num)
    assert pool.size == 10, (rank, pool.size)
    assert (new_alloc, new_avail) == (42, 777), (rank, new_alloc, new_avail)


def _tp_size_one_worker(rank):
    """tp_group.world_size <= 1 must skip the collective entirely (no hang)
    and clamp against only this rank's own local available_bytes."""
    pool = Mock(size_per_token=10, page_size=1)
    available_bytes = 2000 if rank == 0 else 100
    allocation_bytes = 3000
    expected_page_num = available_bytes // 10
    fake_parallel = Mock(
        tp_group=Mock(world_size=1, cpu_group=torch.distributed.group.WORLD)
    )

    def _fail_if_called(*args, **kwargs):
        raise AssertionError("all_reduce must not run when tp_group.world_size <= 1")

    with (
        patch.object(rocm_budget, "is_gfx95_supported", return_value=True),
        patch("sglang.srt.runtime_context.get_parallel", return_value=fake_parallel),
        patch.object(torch.distributed, "all_reduce", side_effect=_fail_if_called),
        patch.object(
            rocm_budget.base,
            "host_memory_preflight",
            return_value=(42, available_bytes),
        ),
    ):
        rocm_budget.clamp_mamba_pool(pool, 0, allocation_bytes, available_bytes)

    assert pool.page_num == expected_page_num, (rank, pool.page_num)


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

    def test_clamp_is_a_no_op_without_torch_distributed(self):
        """Single-process/unit-test usage (torch.distributed uninitialized) must
        not crash and must not sync: the local available_bytes is used as-is."""
        pool = Mock(size_per_token=10, page_size=1)
        with (
            patch.object(rocm_budget, "is_gfx95_supported", return_value=True),
            patch.object(
                rocm_budget.base, "host_memory_preflight", return_value=(10, 100)
            ),
        ):
            allocation_bytes, available_bytes = rocm_budget.clamp_mamba_pool(
                pool, 0, allocation_bytes=1000, available_bytes=100
            )
        self.assertEqual(pool.page_num, 10)
        self.assertEqual(pool.size, 10)
        self.assertEqual((allocation_bytes, available_bytes), (10, 100))

    def test_fixed_host_size_and_other_hardware_are_left_unchanged(self):
        """Not the ratio-sized gfx950 path: no sync, no clamp, preflight as-is."""
        pool = Mock(size_per_token=10, page_size=1)
        with patch.object(rocm_budget, "is_gfx95_supported", return_value=True):
            # host_size > 0 selects the already-synced sync_fixed_hicache_size
            # path in mamba.py, not this one.
            self.assertEqual(
                rocm_budget.clamp_mamba_pool(pool, 5, 1000, 100), (1000, 100)
            )
        with patch.object(rocm_budget, "is_gfx95_supported", return_value=False):
            self.assertEqual(
                rocm_budget.clamp_mamba_pool(pool, 0, 1000, 100), (1000, 100)
            )

    def test_ratio_sized_pool_syncs_to_the_tp_group_minimum(self):
        """Two TP ranks whose local ROCm-pinnable budgets differ (e.g. TP
        spanning two gfx950 hosts with different free GTT) must clamp the
        Mamba host pool to the same page_num/size, or UnifiedRadixCache would
        see different host-cache capacity per rank and evict a shared prefix
        inconsistently."""
        run_distributed_test(_tp_sync_worker, world_size=2, backend="gloo")

    def test_ratio_sized_pool_with_tp_size_one_is_unaffected(self):
        """A single-rank TP group (tp_group.world_size == 1) must not sync and
        must not hang: clamp_mamba_pool uses only the local available_bytes."""
        run_distributed_test(_tp_size_one_worker, world_size=2, backend="gloo")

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


if __name__ == "__main__":
    unittest.main()
