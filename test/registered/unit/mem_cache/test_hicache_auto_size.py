import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.mem_cache import hicache_auto_size as sizing
from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.device_pool_info import (
    DevicePoolInfo,
    IndexKeyBufferInfo,
    IndexKeyLayout,
    MambaStateBufferInfo,
)
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.hybrid_cache.host_pool_config import _prepare_sidecar
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.router import KVLayerRouter, PlainPoolRouter
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.pool_host import base
from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost
from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool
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

    def test_index_key_sidecar_bytes_are_added_to_the_hybrid_pool(self):
        """Target and packed/sidecar MTP draft hybrid pools own index keys
        (SDSA, QSA) that mirror one host slot per target KV slot; dropping the
        term from _pool_bytes omits draft indexer sidecars from auto-sizing."""
        page_size = 64
        compress_ratio = 4

        def _make_qsa_pool(*, size: int, kv_pair: tuple[int, int], num_layers: int):
            # QSA allocates (size + page_size) // compress_ratio compressed rows
            # (including the reserved padding page) and requires target/draft
            # index buffers to share page_size, compress_ratio, and row width.
            num_rows = (size + page_size) // compress_ratio
            keys = tuple(
                torch.zeros(num_rows, 1, 128, dtype=torch.bfloat16)
                for _ in range(num_layers)
            )
            info = DevicePoolInfo(
                pool_name=PoolName.INDEXER,
                indices_from_pool=PoolName.KV,
                layer_ids=tuple(range(num_layers)),
                buffer_info=IndexKeyBufferInfo(
                    page_size=page_size,
                    compress_ratio=compress_ratio,
                    key_layout=IndexKeyLayout.KEY_ROWS,
                    buffers=keys,
                ),
            )
            full_kv = _leaf(
                Mock(
                    size=size,
                    host_capacity_bytes=None,
                    get_kv_size_bytes=Mock(return_value=kv_pair),
                )
            )
            pool = Mock(
                spec=QSATokenToKVPool,
                size=size,
                full_kv_pool=full_kv,
                get_device_pool_infos=Mock(return_value=(info,)),
            )
            pool.layer_router = KVLayerRouter.from_layer_maps(
                pool,
                [(IdSpaceKind.FULL, full_kv, {i: i for i in range(num_layers)})],
            )
            return pool, info, sum(key.nbytes for key in keys)

        # Cover both divisible (2 pages / 1 page) and non-divisible
        # (4 pages / 3 pages) target.size / draft.size ratios.
        for target_size, target_kv, draft_size, draft_kv in (
            (128, (2048, 2048), 64, (1024, 1024)),
            (256, (4096, 4096), 192, (1536, 1536)),
        ):
            with self.subTest(target_size=target_size, draft_size=draft_size):
                target, target_info, target_key_bytes = _make_qsa_pool(
                    size=target_size, kv_pair=target_kv, num_layers=2
                )
                draft, draft_info, draft_key_bytes = _make_qsa_pool(
                    size=draft_size, kv_pair=draft_kv, num_layers=1
                )
                _prepare_sidecar(
                    target_info,
                    (draft_info,),
                    model_layer_ids=(0, 1),
                    owned_layer_range=(0, 2),
                    layer_mapping={0: 0, 1: 1, 2: 2},
                )
                target_kv_bytes = sum(target_kv)
                draft_kv_bytes = sum(draft_kv)
                base_params = CacheInitParams(
                    disable=False,
                    req_to_token_pool=SimpleNamespace(holds_state_slots=False),
                    token_to_kv_pool_allocator=Mock(
                        get_kvcache=Mock(return_value=target), storage=None
                    ),
                    page_size=page_size,
                )
                self.assertEqual(
                    sizing._estimate_hicache_bytes(base_params, None),
                    target_kv_bytes + target_key_bytes,
                )

                expected_draft = (
                    (draft_kv_bytes + draft_key_bytes) * target_size // draft_size
                )
                self.assertEqual(sizing._sidecar_bytes(target, draft), expected_draft)
                if target_size % draft_size:
                    self.assertNotEqual(
                        expected_draft,
                        (draft_kv_bytes + draft_key_bytes)
                        * (target_size // draft_size),
                    )

                packed_params = CacheInitParams(
                    disable=False,
                    req_to_token_pool=SimpleNamespace(holds_state_slots=False),
                    token_to_kv_pool_allocator=Mock(
                        get_kvcache=Mock(return_value=target), storage=None
                    ),
                    page_size=page_size,
                    mtp_draft_device_pools=(draft,),
                )
                self.assertEqual(
                    sizing._estimate_hicache_bytes(packed_params, None),
                    target_kv_bytes + target_key_bytes + expected_draft,
                )
                sidecar_plan = Mock(mode="sidecar", device_pools=(draft,))
                self.assertEqual(
                    sizing._estimate_hicache_bytes(base_params, sidecar_plan),
                    target_kv_bytes + target_key_bytes + expected_draft,
                )

                target.get_device_pool_infos.return_value = ()
                self.assertEqual(
                    sizing._estimate_hicache_bytes(base_params, None), target_kv_bytes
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


if __name__ == "__main__":
    unittest.main()
