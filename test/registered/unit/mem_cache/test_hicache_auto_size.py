import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.mem_cache import hicache_auto_size as sizing
from sglang.srt.mem_cache import registry
from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.device_pool_info import (
    DevicePoolInfo,
    IndexKeyBufferInfo,
    IndexKeyLayout,
    MambaStateBufferInfo,
)
from sglang.srt.mem_cache.hicache_draft_plan import (
    HiCacheDraftMode,
    HiCacheDraftPlan,
)
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.router import KVLayerRouter, PlainPoolRouter
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool, MHATokenToKVPool
from sglang.srt.mem_cache.pool_host import base, rocm_budget
from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost
from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.runtime_context import get_context, get_memory
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.network import get_free_port_below_ephemeral
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, fork_ranks

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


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


class _FakeMambaPool:
    """The fields clamp_mamba_pool reads: by default 10 bytes a slot in one mapping."""

    page_size = 1
    allocator = None
    _buffer_device = "cpu"

    def __init__(self, page_num=100, slot_bytes=(10,)):
        self.page_num = page_num
        self.size = page_num
        self.slot_bytes = slot_bytes
        self.size_per_token = sum(slot_bytes)

    def get_mapping_lengths(self):
        return [self.size * length for length in self.slot_bytes]


@contextmanager
def _hip_rank(*, gfx950=True):
    """This process as a HIP rank on gfx950, or on another AMD GPU."""
    with (
        patch.object(rocm_budget, "is_hip", return_value=True),
        patch.object(rocm_budget, "is_gfx95_supported", return_value=gfx950),
    ):
        yield


def _clamp_then_book(pool, budget):
    """mamba.py's order: clamp, then one booking preflight in the budget scope."""
    with base.host_memory_budget_scope(budget):
        rocm_budget.clamp_mamba_pool(pool, 0)
        allocation_bytes, available_bytes = base.host_memory_preflight(
            pool.get_mapping_lengths(), pool.allocator, pool._buffer_device
        )
        remaining = base._host_memory_budget.get()
    return allocation_bytes, available_bytes, remaining


def _group(world_size, cpu_group=None):
    return SimpleNamespace(world_size=world_size, cpu_group=cpu_group)


def _clamped_pages(budget, *, gfx950=True, **groups):
    """This rank's page count after the clamp, or None when the clamp raises."""
    pool = _FakeMambaPool()
    parallel = SimpleNamespace(**groups)
    with (
        _hip_rank(gfx950=gfx950),
        patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
    ):
        try:
            allocation_bytes, available_bytes, remaining = _clamp_then_book(
                pool, budget
            )
        except ValueError:
            return None
    assert allocation_bytes <= available_bytes
    assert remaining[0] == budget - pool.size * 10  # booked once
    return pool.page_num


def _build_mamba_host_pool(size):
    """A Mamba host pool of ``size`` 40-byte slots, booked in the current scope."""
    info = MambaStateBufferInfo(
        conv=(torch.empty(1, size, 3, 2),),
        temporal=torch.empty(1, size, 2, 2),
    )
    return MambaPoolHost(
        info,
        host_to_device_ratio=1,
        host_size=0,
        # The host pool adds one page to the ratio-sized capacity.
        device_capacity=size - 1,
        layout="page_first",
        pin_memory=False,
    )


def _mamba_host_pool(size):
    """The same without a clamp, whichever rank this process stands in for."""
    with (
        base.host_memory_budget_scope(1 << 20),
        patch.object(rocm_budget, "is_hip", return_value=False),
    ):
        return _build_mamba_host_pool(size)


def _capacity_worker(rank, port):
    """All the collective cases in one group of 4 ranks; 100 slots requested."""
    torch.distributed.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", world_size=4, rank=rank
    )
    new_group = torch.distributed.new_group
    rows = [new_group([0, 1]), new_group([2, 3])]
    columns = [new_group([0, 2]), new_group([1, 3])]
    row, column = _group(2, rows[rank // 2]), _group(2, columns[rank % 2])
    one, world = _group(1), _group(4, torch.distributed.group.WORLD)

    # Attention DP over {0, 1} and {2, 3}: each pair shares a cache.
    pair = dict(attn_cp_group=None, attn_tp_group=row, tp_group=world)
    pages = _clamped_pages(600 if rank == 1 else 2000, **pair)
    assert pages == (60 if rank < 2 else 100), (rank, pages)

    # Rank 1 has no room for one slot: its cache peer fails with it.
    pages = _clamped_pages(9 if rank == 1 else 2000, **pair)
    assert pages == (None if rank < 2 else 100), (rank, pages)

    # Ranks 1 and 2 are not on gfx950 and do not shrink by themselves. They still
    # join their peer's collective, whether or not its pool fits.
    for budget, expected in ((600, 60), (2000, 100)):
        gfx950 = rank in (0, 3)
        pages = _clamped_pages(budget if gfx950 else 2000, gfx950=gfx950, **pair)
        assert pages == expected, (rank, pages)

    # 2x2 attention-CP by attention-TP: rank 3 reaches rank 0 through both groups.
    grid = dict(attn_cp_group=column, attn_tp_group=row, tp_group=world)
    pages = _clamped_pages(600 if rank == 3 else 2000, **grid)
    assert pages == 60, (rank, pages)

    # One-rank attention groups: full TP, or nothing under pure attention DP.
    for attn_dp in (False, True):
        pages = _clamped_pages(
            450 if rank == 1 else 2000,
            attn_dp_enabled=attn_dp,
            attn_cp_group=one,
            attn_tp_group=one,
            tp_group=world,
        )
        assert pages == (45 if rank == 1 or not attn_dp else 100), (rank, pages)

    # PP over the columns: the second stage first has no pool, then a smaller one.
    first_stage = rank < 2
    with (
        patch.object(rocm_budget, "is_hip", return_value=True),
        patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=SimpleNamespace(pp_group=column),
        ),
    ):
        pool = _mamba_host_pool(100 if first_stage else 60)
        try:
            rocm_budget.sync_mamba_slots_across_pp(pool if first_stage else None)
            assert pool.available_size() == (100 if first_stage else 60), rank
            rocm_budget.sync_mamba_slots_across_pp(pool)
            assert pool.logical_size == pool.available_size() == 60, rank
            assert pool.size == (100 if first_stage else 60), rank
            pool.clear()  # a cache flush keeps the limit
            assert pool.alloc(61) is None and len(pool.alloc(60)) == 60, rank
        finally:
            pool.destroy()
    torch.distributed.destroy_process_group()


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

    def test_index_key_sidecar_bytes_are_added_to_the_hybrid_pool(self):
        """The hybrid pool's index keys (SDSA, QSA) mirror one host slot per KV
        slot, and the KV views do not count them: dropping the term would leave
        the host budget without room for them."""
        keys = tuple(torch.zeros(192, 1, 4, dtype=torch.bfloat16) for _ in range(2))
        info = DevicePoolInfo(
            pool_name=PoolName.INDEXER,
            indices_from_pool=PoolName.KV,
            layer_ids=(0, 1),
            buffer_info=IndexKeyBufferInfo(
                page_size=64,
                compress_ratio=1,
                key_layout=IndexKeyLayout.KEY_ROWS,
                buffers=keys,
            ),
        )
        pool = Mock(
            spec=HybridLinearKVPool,
            get_device_pool_infos=Mock(return_value=(info,)),
        )
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=SimpleNamespace(holds_state_slots=False),
            token_to_kv_pool_allocator=Mock(get_kvcache=Mock(return_value=pool)),
            page_size=64,
        )
        key_bytes = sum(key.nbytes for key in keys)
        with (
            patch.object(sizing, "_sub_pool_views", return_value=[object()]),
            patch.object(sizing, "_pool_bytes", return_value=4096),
        ):
            self.assertEqual(
                sizing._estimate_hicache_bytes(params, None), 4096 + key_bytes
            )
            pool.get_device_pool_infos.return_value = ()
            self.assertEqual(sizing._estimate_hicache_bytes(params, None), 4096)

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

    def test_fixed_mamba_budget_precedes_kv_auto_sizing(self):
        kv = _leaf(
            Mock(spec=MHATokenToKVPool, device="cpu", host_capacity_bytes=2_000_000_000)
        )
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=SimpleNamespace(holds_state_slots=True),
            token_to_kv_pool_allocator=Mock(
                get_kvcache=Mock(return_value=kv),
                state=SimpleNamespace(pool=SimpleNamespace(host_capacity_bytes=10**9)),
            ),
            page_size=2,
        )
        with (
            get_context().override_server_args(
                enable_hierarchical_cache=True, hicache_mamba_size=2
            ),
            patch.object(sizing, "host_memory_budget_plain_hugetlb") as budget,
        ):
            budget.return_value = (5_000_000_000, 0)
            # A PP stage without KV layers keeps the requested ratio.
            kv.host_capacity_bytes = 0
            with sizing.auto_size_hicache(params, None, enabled=True):
                self.assertEqual(get_memory().hicache_ratio, 2.0)
            kv.host_capacity_bytes = 2_000_000_000
            with sizing.auto_size_hicache(params, None, enabled=True):
                # 80% of 5 GB minus 2 GB for state leaves 2 GB before KV slack.
                self.assertAlmostEqual(get_memory().hicache_ratio, 0.95)
            budget.return_value = (2_500_000_000, 0)
            with (
                self.assertRaisesRegex(ValueError, "--hicache-mamba-size"),
                sizing.auto_size_hicache(params, None, enabled=True),
            ):
                pass

    def test_int8_mamba_dtype_scales_auto_size_state_bytes(self):
        """With --hicache-mamba-dtype int8, auto-sizing accounts for the
        smaller int8 Mamba host footprint so freed host budget raises the
        derived ratio instead of sitting idle."""
        info = MambaStateBufferInfo(
            conv=(torch.zeros((4, 8, 3, 128), dtype=torch.bfloat16),),
            temporal=torch.zeros((4, 8, 8, 64, 64), dtype=torch.float32),
        )
        mamba_bytes = (
            info.temporal.numel() * info.temporal.element_size()
            + info.conv[0].numel() * info.conv[0].element_size()
        )
        kv_bytes = mamba_bytes
        kv_pool = _leaf(
            Mock(
                spec=MHATokenToKVPool,
                device=torch.device("cpu"),
                host_capacity_bytes=kv_bytes,
                get_kv_size_bytes=Mock(return_value=kv_bytes),
            )
        )
        state_pool = Mock(
            host_capacity_bytes=mamba_bytes,
            get_kv_size_bytes=Mock(return_value=mamba_bytes),
            get_device_pool_infos=Mock(
                return_value=(
                    DevicePoolInfo(
                        pool_name=PoolName.MAMBA,
                        layer_ids=tuple(range(4)),
                        buffer_info=info,
                        indices_from_pool=PoolName.MAMBA,
                    ),
                )
            ),
        )
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=SimpleNamespace(holds_state_slots=True),
            token_to_kv_pool_allocator=Mock(
                get_kvcache=Mock(return_value=kv_pool),
                state=SimpleNamespace(pool=state_pool),
                storage=None,
            ),
            page_size=2,
        )

        int8_ratio = MambaPoolHost.int8_host_size_ratio(info)
        self.assertEqual(
            sizing._estimate_hicache_bytes(params, None),
            kv_bytes + mamba_bytes,
        )
        self.assertEqual(
            sizing._estimate_hicache_bytes(params, None, mamba_dtype="int8"),
            kv_bytes + round(mamba_bytes * int8_ratio),
        )

        # Budget equal to raw kv + mamba bytes caps the auto ratio below 1.0,
        # while int8 raises the derived ratio proportionally to the savings.
        budget = kv_bytes + mamba_bytes
        host_free = base.HICACHE_HOST_MEMORY_RESERVE_BYTES + int(budget / 0.8)
        with (
            get_context().override_server_args(
                enable_hierarchical_cache=True,
                hicache_mamba_dtype="auto",
            ),
            patch.object(base, "ranks_per_host", return_value=1),
            patch.object(base, "available_host_memory_bytes", return_value=host_free),
            sizing.auto_size_hicache(params, None, enabled=True),
        ):
            ratio_auto = get_memory().hicache_ratio

        with (
            get_context().override_server_args(
                enable_hierarchical_cache=True,
                hicache_mamba_dtype="int8",
            ),
            patch.object(base, "ranks_per_host", return_value=1),
            patch.object(base, "available_host_memory_bytes", return_value=host_free),
            sizing.auto_size_hicache(params, None, enabled=True),
        ):
            ratio_int8 = get_memory().hicache_ratio

        self.assertAlmostEqual(
            ratio_int8 / ratio_auto,
            (kv_bytes + mamba_bytes) / (kv_bytes + round(mamba_bytes * int8_ratio)),
            places=5,
        )
        self.assertGreater(ratio_int8, ratio_auto * 1.4)

        # Non-shrinking Mamba-1 (d_v=1) shapes keep the raw byte estimate.
        dv1_info = MambaStateBufferInfo(
            conv=(torch.zeros((2, 4, 3, 64), dtype=torch.bfloat16),),
            temporal=torch.zeros((2, 4, 64, 1, 16), dtype=torch.float32),
        )
        state_pool.get_device_pool_infos.return_value = (
            DevicePoolInfo(
                pool_name=PoolName.MAMBA,
                layer_ids=(0, 1),
                buffer_info=dv1_info,
                indices_from_pool=PoolName.MAMBA,
            ),
        )
        self.assertEqual(
            sizing._estimate_hicache_bytes(params, None, mamba_dtype="int8"),
            kv_bytes + mamba_bytes,
        )


class TestRocmMambaClamp(CustomTestCase):
    def test_clamp_without_torch_distributed_uses_the_local_budget(self):
        pool = _FakeMambaPool()
        with _hip_rank():
            allocation_bytes, available_bytes, _ = _clamp_then_book(pool, 600)
        self.assertEqual((pool.page_num, pool.size), (60, 60))
        self.assertLessEqual(allocation_bytes, available_bytes)

    def test_fixed_host_size_and_other_hardware_are_left_unchanged(self):
        for host_size, gfx950 in ((5, True), (0, False)):
            pool = _FakeMambaPool()
            with (
                _hip_rank(gfx950=gfx950),
                patch.object(rocm_budget.base, "host_memory_preflight") as preflight,
            ):
                rocm_budget.clamp_mamba_pool(pool, host_size)
            self.assertEqual(pool.page_num, 100)
            preflight.assert_not_called()

    def test_hugepage_rounding_finds_the_largest_fit(self):
        """Each mapping rounds up to 64 bytes, so the fit is not linear in slots."""
        for requested, available, expected in ((100, 600, 57), (7, 64, 6)):

            def rounded_preflight(lengths, allocator, device, book=True):
                return sum(-(-length // 64) * 64 for length in lengths), available

            pool = _FakeMambaPool(requested)
            with (
                _hip_rank(),
                patch.object(
                    rocm_budget.base,
                    "host_memory_preflight",
                    side_effect=rounded_preflight,
                ),
            ):
                rocm_budget.clamp_mamba_pool(pool, 0)
            self.assertEqual(pool.page_num, expected, (requested, available))

    def test_clamp_leaves_hugepages_for_the_draft(self):
        """A draft too large for plain RAM needs hugepages: 40 slots alone fill them."""
        mib = 1 << 20
        budget = (252 * mib, 1006 * mib)
        draft = [256 * mib + mib // 4]
        # 24 BF16 layers of 32x128x128 temporal and 8192x3 conv state.
        slot_bytes = (24 * 2 * 32 * 128 * 128, 24 * 2 * 8192 * 3)
        for reserved, expected, draft_fits in (([], 40, False), (draft, 29, True)):
            pool = _FakeMambaPool(100, slot_bytes)
            with (
                self.subTest(reserved=reserved),
                _hip_rank(),
                patch.object(
                    base,
                    "_hugetlb_page_size_and_mode",
                    return_value=(2 * mib, base.HUGEPAGE_MODE_PREFER),
                ),
                base.host_memory_budget_scope(budget),
                rocm_budget.reserve_draft_sidecars(reserved),
            ):
                rocm_budget.clamp_mamba_pool(pool, 0)
                self.assertEqual(base._host_memory_budget.get(), budget)  # not booked
                self.assertEqual(pool.page_num, expected)
                for lengths, fits in (
                    (pool.get_mapping_lengths(), True),
                    (draft, draft_fits),
                ):
                    allocation, available = base.host_memory_preflight(lengths)
                    self.assertEqual(allocation <= available, fits)

    def test_target_mamba_and_draft_host_pools_fit_one_budget(self):
        """The order of build_tree_cache: target KV, Mamba, then an EAGLE3 draft with
        one slot per target host slot."""

        def device_pool(size, layer_num):
            return MHATokenToKVPool(
                size=size,
                page_size=2,
                dtype=torch.float16,
                head_num=2,
                head_dim=4,
                layer_num=layer_num,
                device="cpu",
                enable_memory_saver=False,
            )

        def host_pool(pool, **kwargs):
            host = MHATokenToKVPoolHost(
                pool.get_device_pool_infos()[0].buffer_info,
                2.0,
                0,
                2,
                "layer_first",
                pin_memory=False,
                device="cpu",
                device_capacity_tokens=pool.size,
                start_layer=pool.start_layer,
                end_layer=pool.end_layer,
                write_back_staging=pool.hicache_write_back_staging,
                **kwargs,
            )
            self.addCleanup(host.destroy)
            return host

        target, draft = device_pool(128, 2), device_pool(64, 1)
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=SimpleNamespace(holds_state_slots=True),
            token_to_kv_pool_allocator=Mock(get_kvcache=Mock(return_value=target)),
            page_size=2,
        )
        # 258 host slots of 64 target and 32 draft bytes, then 30 Mamba slots of 40.
        budget = 258 * (64 + 32) + 30 * 40
        plan = HiCacheDraftPlan(HiCacheDraftMode.SIDECAR, (draft,))
        with (
            get_context().override_server_args(
                enable_hierarchical_cache=True,
                hicache_ratio=2.0,
                hicache_host_memory_fraction=None,
            ),
            patch.object(
                sizing, "host_memory_budget_plain_hugetlb", return_value=(budget, 0)
            ),
            patch.object(sizing, "is_gfx95_supported", return_value=True),
            _hip_rank(),
            sizing.auto_size_hicache(params, plan, enabled=True),
        ):
            target_host = host_pool(target)
            self.assertEqual(target_host.size, 258)
            mamba_host = _build_mamba_host_pool(100)
            self.addCleanup(mamba_host.destroy)
            self.assertGreater(mamba_host.size, 15)
            self.assertLessEqual(mamba_host.size, 30)
            draft_host = host_pool(draft, host_token_capacity=target_host.logical_size)
            self.assertEqual(draft_host.size, 258)

    def test_only_a_sidecar_draft_of_a_stateful_target_is_reserved(self):
        target = _leaf(Mock(size=128))
        draft = _leaf(Mock(size=64, host_capacity_bytes=640))
        for mode, holds_state_slots, expected in (
            # 10 bytes a slot for 2 * 128 slots and two pages of 2; not plain MHA, so
            # it may take three mappings.
            (HiCacheDraftMode.SIDECAR, True, [2600, 1, 1]),
            (HiCacheDraftMode.SIDECAR, False, []),
            (HiCacheDraftMode.PACKED, True, []),
        ):
            params = SimpleNamespace(
                req_to_token_pool=SimpleNamespace(holds_state_slots=holds_state_slots),
                token_to_kv_pool_allocator=Mock(get_kvcache=Mock(return_value=target)),
                page_size=2,
            )
            with (
                self.subTest(mode=mode, holds_state_slots=holds_state_slots),
                patch.object(
                    sizing, "get_memory", return_value=SimpleNamespace(hicache_ratio=2)
                ),
            ):
                self.assertEqual(
                    sizing._draft_sidecar_mapping_lengths(
                        params, HiCacheDraftPlan(mode, (draft,))
                    ),
                    expected,
                )

    def test_ranks_agree_on_the_capacity(self):
        fork_ranks(_capacity_worker, args=(get_free_port_below_ephemeral(),), nprocs=4)

    def test_every_pp_stage_joins_the_slot_agreement(self):
        """A stage without a Mamba host pool joins too, or the others would hang."""
        host_pool = _mamba_host_pool(100)
        self.addCleanup(host_pool.destroy)
        memory = SimpleNamespace(
            radix_cache_backend="fake",
            enable_hierarchical_cache=True,
            hicache_host_memory_mode="cache",
            enable_session_radix_cache=False,
            radix_eviction_policy="lru",
        )
        serving = SimpleNamespace(enable_streaming_session=False)
        context = SimpleNamespace(
            enable_hierarchical_cache=True, is_hybrid_ssm=True, is_hybrid_swa=False
        )

        def reduce_with_peer(slots, *, op, group):
            self.assertEqual(op, torch.distributed.ReduceOp.MIN)
            slots.clamp_max_(60)

        for entries, expected_slots in (
            ({}, 100),
            ({PoolName.MAMBA: SimpleNamespace(host_pool=host_pool)}, 60),
        ):
            cache = Mock(host_pool_group=SimpleNamespace(entry_map=entries))
            with (
                patch.object(registry, "get_memory", return_value=memory),
                patch.object(registry, "get_serving", return_value=serving),
                patch.object(registry, "is_cp_sharded_padded", return_value=False),
                patch.object(
                    registry, "get_radix_cache_factory", return_value=lambda ctx: cache
                ),
                patch.object(rocm_budget, "is_hip", return_value=True),
                patch(
                    "sglang.srt.runtime_context.get_parallel",
                    return_value=SimpleNamespace(pp_group=_group(2)),
                ),
                patch.object(torch.distributed, "is_initialized", return_value=True),
                patch.object(
                    torch.distributed, "all_reduce", side_effect=reduce_with_peer
                ) as reduce,
            ):
                registry.create_tree_cache(context)
            reduce.assert_called_once()
            self.assertEqual(host_pool.available_size(), expected_slots)

    def test_pool_without_room_for_one_slot_fails(self):
        with (
            _hip_rank(),
            self.assertRaisesRegex(ValueError, "one HiCache Mamba state slot"),
        ):
            _clamp_then_book(_FakeMambaPool(), 9)


if __name__ == "__main__":
    unittest.main()
