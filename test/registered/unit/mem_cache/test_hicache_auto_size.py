import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.mem_cache import hicache_auto_size as sizing
from sglang.srt.mem_cache import tree_cache_builder
from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.device_pool_info import (
    DevicePoolInfo,
    IndexKeyBufferInfo,
    IndexKeyLayout,
    MambaStateBufferInfo,
)
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.router import KVLayerRouter, PlainPoolRouter
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool, MHATokenToKVPool
from sglang.srt.mem_cache.pool_host import base
from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost
from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.runtime_context import get_context, get_disagg, get_memory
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

    def _make_decode_tp_worker(self):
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
        req_pool = SimpleNamespace(
            max_context_len=64, row_width=65, holds_state_slots=False
        )
        allocator = Mock(
            get_kvcache=Mock(return_value=pool),
            cpu_retraction_draft_pools=(),
            cpu_retraction_draft_owns_state=(),
        )
        model_runner = SimpleNamespace(
            mtp_draft_device_pools=[],
            model_config=SimpleNamespace(hf_config=SimpleNamespace()),
            spec_algorithm=SimpleNamespace(is_dspark=lambda: False),
        )
        return SimpleNamespace(
            is_hybrid_swa=False,
            get_memory_pool=lambda: (req_pool, allocator, None),
            model_runner=model_runner,
        )

    def test_decode_retraction_auto_host_pool_falls_back_when_host_budget_empty(self):
        """Auto-selected decode host_pool falls back to ``none`` (abort on
        retraction) when host memory headroom is empty, below a single page, or
        unreadable, while explicit host_pool / HiCache / explicit sizing keep
        their requested config."""
        tp_worker = self._make_decode_tp_worker()
        small_host = base.HICACHE_HOST_MEMORY_RESERVE_BYTES - 1024
        tiny_host = base.HICACHE_HOST_MEMORY_RESERVE_BYTES + 16
        enough_host = base.HICACHE_HOST_MEMORY_RESERVE_BYTES + 1024**3

        # 1. Empty or sub-page host budget -> falls back to ``none`` with warning.
        for host_bytes in (small_host, tiny_host):
            with (
                self.subTest(host_bytes=host_bytes),
                get_context().override_server_args(disaggregation_mode="decode"),
                patch.object(tree_cache_builder, "is_hip", return_value=False),
                patch.object(tree_cache_builder, "uses_ssm_state", return_value=False),
                patch.object(base, "ranks_per_host", return_value=1),
                patch.object(
                    base, "available_host_memory_bytes", return_value=host_bytes
                ),
                self.assertLogs(tree_cache_builder.logger, level="WARNING") as logs,
            ):
                backend = tree_cache_builder.resolve_decode_retraction_backend(
                    tp_worker=tp_worker
                )
                self.assertEqual(backend, "none")
                self.assertEqual(
                    get_disagg().disaggregation_decode_retraction_backup, "none"
                )
            self.assertTrue(any("none" in m and "reserve" in m for m in logs.output))

        # 2. Sufficient host budget -> stays host_pool.
        with (
            get_context().override_server_args(disaggregation_mode="decode"),
            patch.object(tree_cache_builder, "is_hip", return_value=False),
            patch.object(tree_cache_builder, "uses_ssm_state", return_value=False),
            patch.object(base, "ranks_per_host", return_value=1),
            patch.object(base, "available_host_memory_bytes", return_value=enough_host),
        ):
            backend = tree_cache_builder.resolve_decode_retraction_backend(
                tp_worker=tp_worker
            )
            self.assertEqual(backend, "host_pool")

        # 3. Unreadable cgroup (RuntimeError) -> falls back to ``none`` with cgroup warning.
        with (
            get_context().override_server_args(disaggregation_mode="decode"),
            patch.object(tree_cache_builder, "is_hip", return_value=False),
            patch.object(tree_cache_builder, "uses_ssm_state", return_value=False),
            patch.object(base, "ranks_per_host", return_value=1),
            patch.object(
                base,
                "available_host_memory_bytes",
                side_effect=RuntimeError("cgroup unreadable"),
            ),
            self.assertLogs(tree_cache_builder.logger, level="WARNING") as logs,
        ):
            backend = tree_cache_builder.resolve_decode_retraction_backend(
                tp_worker=tp_worker
            )
            self.assertEqual(backend, "none")
        self.assertTrue(any("cgroup" in m and "none" in m for m in logs.output))

        # 4. Explicit host_pool, explicit HiCache, or explicit hicache sizing do not fall back.
        explicit_size = ServerArgs(
            model_path="dummy", disaggregation_mode="decode", hicache_size=1
        )
        explicit_size.resolve_once()
        self.assertIsNone(
            resolution_result(explicit_size, "hicache_host_memory_fraction", 0.8)
        )
        for overrides in (
            dict(
                disaggregation_mode="decode",
                disaggregation_decode_retraction_backup="host_pool",
            ),
            dict(
                disaggregation_mode="decode",
                enable_hierarchical_cache=True,
            ),
            dict(
                disaggregation_mode="decode",
                hicache_size=1,
                hicache_host_memory_fraction=None,
            ),
        ):
            with (
                self.subTest(overrides=overrides),
                get_context().override_server_args(**overrides),
                patch.object(tree_cache_builder, "is_hip", return_value=False),
                patch.object(tree_cache_builder, "uses_ssm_state", return_value=False),
                patch.object(base, "ranks_per_host", return_value=1),
                patch.object(
                    base, "available_host_memory_bytes", return_value=small_host
                ),
            ):
                backend = tree_cache_builder.resolve_decode_retraction_backend(
                    tp_worker=tp_worker
                )
                self.assertEqual(backend, "host_pool")

    def test_decode_retraction_mixed_pp_stages_enter_collective_together(self):
        """A stage whose local pool does not support host_pool must still enter
        the launch-rank collective so mixed PP stages cannot deadlock or diverge."""
        full_worker = self._make_decode_tp_worker()
        ssm_worker = self._make_decode_tp_worker()
        enough_host = base.HICACHE_HOST_MEMORY_RESERVE_BYTES + 1024**3

        calls = []

        def fake_all_reduce(values, *, op):
            calls.append(list(values))
            # Simulate MIN across a stage with supports_host_pool=False and one with True.
            return [0, values[1], values[2], values[3]]

        for is_ssm, worker in ((True, ssm_worker), (False, full_worker)):
            with (
                get_context().override_server_args(disaggregation_mode="decode"),
                patch.object(tree_cache_builder, "is_hip", return_value=False),
                patch.object(tree_cache_builder, "uses_ssm_state", return_value=is_ssm),
                patch.object(base, "ranks_per_host", return_value=1),
                patch.object(
                    base, "available_host_memory_bytes", return_value=enough_host
                ),
                patch.object(
                    sizing, "all_reduce_launch_ranks", side_effect=fake_all_reduce
                ),
            ):
                backend = tree_cache_builder.resolve_decode_retraction_backend(
                    tp_worker=worker
                )
                self.assertEqual(backend, "cpu_tensor")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0], 0)
        self.assertEqual(calls[1][0], 1)

    def test_decode_retraction_mixed_pp_low_budget_prefers_none_over_cpu_tensor(self):
        """When any launch rank lacks host budget (or cannot read cgroup),
        mixed PP stages must all choose ``none`` rather than unbounded
        ``cpu_tensor``."""
        full_worker = self._make_decode_tp_worker()
        ssm_worker = self._make_decode_tp_worker()
        small_host = base.HICACHE_HOST_MEMORY_RESERVE_BYTES - 1024

        def fake_all_reduce(values, *, op):
            # Both mixed support (0) and insufficient budgets (0).
            return [0, 0, 0, values[3]]

        for is_ssm, worker in ((True, ssm_worker), (False, full_worker)):
            with (
                self.subTest(is_ssm=is_ssm),
                get_context().override_server_args(disaggregation_mode="decode"),
                patch.object(tree_cache_builder, "is_hip", return_value=False),
                patch.object(tree_cache_builder, "uses_ssm_state", return_value=is_ssm),
                patch.object(base, "ranks_per_host", return_value=1),
                patch.object(
                    base, "available_host_memory_bytes", return_value=small_host
                ),
                patch.object(
                    sizing, "all_reduce_launch_ranks", side_effect=fake_all_reduce
                ),
                self.assertLogs(tree_cache_builder.logger, level="WARNING"),
            ):
                backend = tree_cache_builder.resolve_decode_retraction_backend(
                    tp_worker=worker
                )
                self.assertEqual(backend, "none")

    def test_decode_retraction_projected_page_padding_matches_real_host_pool_build(
        self,
    ):
        """Projected sizing accounts for each host pool's page alignment and
        +1 padding page, rejecting budgets that would fail ``MHATokenToKVPoolHost``
        construction and succeeding once the projected check passes."""
        # 1. Plain MHA: size=128, page_size=2, 64 B/tok (128 B/page).
        # raw_budget=350 -> 0.8 fraction = 280 B -> ratio gives 4 tokens ->
        # (4 // 2 + 1) * 2 = 6 tokens = 384 B > 280 B -> must fall back to none.
        mha_worker = self._make_decode_tp_worker()
        mha_pool = mha_worker.get_memory_pool()[1].get_kvcache()
        tight_mha_host = base.HICACHE_HOST_MEMORY_RESERVE_BYTES + 350
        passing_mha_host = base.HICACHE_HOST_MEMORY_RESERVE_BYTES + 500

        # raw_budget=480 -> 0.8 fraction = 384 B (exact 3-page MHA allocation);
        # raw_budget=478 -> 0.8 fraction = 382 B (< 384 B -> must fall back).
        exact_mha_host = base.HICACHE_HOST_MEMORY_RESERVE_BYTES + 480
        one_short_mha_host = base.HICACHE_HOST_MEMORY_RESERVE_BYTES + 478

        for host_bytes in (tight_mha_host, one_short_mha_host):
            with (
                self.subTest(host_bytes=host_bytes),
                get_context().override_server_args(
                    disaggregation_mode="decode", page_size=2
                ),
                patch.object(tree_cache_builder, "is_hip", return_value=False),
                patch.object(tree_cache_builder, "uses_ssm_state", return_value=False),
                patch.object(base, "ranks_per_host", return_value=1),
                patch.object(
                    base, "available_host_memory_bytes", return_value=host_bytes
                ),
                self.assertLogs(tree_cache_builder.logger, level="WARNING"),
            ):
                self.assertEqual(
                    tree_cache_builder.resolve_decode_retraction_backend(
                        tp_worker=mha_worker
                    ),
                    "none",
                )

        mha_params = CacheInitParams(
            disable=False,
            req_to_token_pool=SimpleNamespace(holds_state_slots=False),
            token_to_kv_pool_allocator=Mock(
                get_kvcache=Mock(return_value=mha_pool), storage=None
            ),
            page_size=2,
        )
        for host_bytes in (exact_mha_host, passing_mha_host):
            with (
                self.subTest(passing_host_bytes=host_bytes),
                get_context().override_server_args(
                    disaggregation_mode="decode", page_size=2
                ),
                patch.object(tree_cache_builder, "is_hip", return_value=False),
                patch.object(tree_cache_builder, "uses_ssm_state", return_value=False),
                patch.object(base, "ranks_per_host", return_value=1),
                patch.object(
                    base, "available_host_memory_bytes", return_value=host_bytes
                ),
            ):
                self.assertEqual(
                    tree_cache_builder.resolve_decode_retraction_backend(
                        tp_worker=mha_worker
                    ),
                    "host_pool",
                )
                get_context().override(
                    "tree_cache_builder.decode_retraction",
                    hicache_ratio=tree_cache_builder._compute_retraction_hicache_ratio(
                        mha_worker, "host_pool"
                    ),
                )
                with sizing.auto_size_hicache(
                    mha_params, None, enabled=True, allow_retraction_fallback=True
                ):
                    self.assertEqual(
                        get_disagg().disaggregation_decode_retraction_backup,
                        "host_pool",
                    )
                    host = MHATokenToKVPoolHost(
                        mha_pool.get_device_pool_infos()[0].buffer_info,
                        get_memory().hicache_ratio,
                        0,
                        2,
                        "layer_first",
                        pin_memory=False,
                        device="cpu",
                        device_capacity_tokens=mha_pool.size,
                        start_layer=mha_pool.start_layer,
                        end_layer=mha_pool.end_layer,
                        write_back_staging=mha_pool.hicache_write_back_staging,
                    )
                    self.assertGreaterEqual(host.page_num, 2)

        # 2. Hybrid SWA: separate FULL and SWA sub-pools each allocate a +1
        # padding page against their own capacity.
        full_pool = MHATokenToKVPool(
            size=64,
            page_size=2,
            dtype=torch.float16,
            head_num=2,
            head_dim=4,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
        )
        swa_pool = MHATokenToKVPool(
            size=32,
            page_size=2,
            dtype=torch.float16,
            head_num=2,
            head_dim=4,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
        )
        hybrid_pool = _windowed(
            SimpleNamespace(
                size=64,
                page_size=2,
                device=torch.device("cpu"),
                full_kv_pool=full_pool,
                swa_kv_pool=swa_pool,
            ),
            full_layers={0: 0},
            swa_layers={1: 0},
        )
        hybrid_worker = SimpleNamespace(
            is_hybrid_swa=True,
            get_tokens_per_layer_info=lambda: (64, 32),
            get_memory_pool=lambda: (
                SimpleNamespace(
                    max_context_len=32, row_width=33, holds_state_slots=False
                ),
                Mock(
                    get_kvcache=Mock(return_value=hybrid_pool),
                    cpu_retraction_draft_pools=(),
                    cpu_retraction_draft_owns_state=(),
                ),
                None,
            ),
            model_runner=SimpleNamespace(
                model_config=SimpleNamespace(hf_config=SimpleNamespace())
            ),
        )
        # raw_budget=230 -> 0.8 fraction = 184 B -> FULL alone needs 192 B.
        tight_swa_host = base.HICACHE_HOST_MEMORY_RESERVE_BYTES + 230
        passing_swa_host = base.HICACHE_HOST_MEMORY_RESERVE_BYTES + 1000

        with (
            get_context().override_server_args(
                disaggregation_mode="decode", page_size=2
            ),
            patch.object(tree_cache_builder, "is_hip", return_value=False),
            patch.object(tree_cache_builder, "uses_ssm_state", return_value=False),
            patch.object(
                tree_cache_builder, "has_per_token_kv_scales", return_value=False
            ),
            patch.object(base, "ranks_per_host", return_value=1),
            patch.object(
                base, "available_host_memory_bytes", return_value=tight_swa_host
            ),
            self.assertLogs(tree_cache_builder.logger, level="WARNING"),
        ):
            self.assertEqual(
                tree_cache_builder.resolve_decode_retraction_backend(
                    tp_worker=hybrid_worker
                ),
                "none",
            )

        swa_params = CacheInitParams(
            disable=False,
            req_to_token_pool=SimpleNamespace(holds_state_slots=False),
            token_to_kv_pool_allocator=Mock(
                get_kvcache=Mock(return_value=hybrid_pool), storage=None
            ),
            page_size=2,
        )
        with (
            get_context().override_server_args(
                disaggregation_mode="decode", page_size=2
            ),
            patch.object(tree_cache_builder, "is_hip", return_value=False),
            patch.object(tree_cache_builder, "uses_ssm_state", return_value=False),
            patch.object(
                tree_cache_builder, "has_per_token_kv_scales", return_value=False
            ),
            patch.object(base, "ranks_per_host", return_value=1),
            patch.object(
                base, "available_host_memory_bytes", return_value=passing_swa_host
            ),
        ):
            self.assertEqual(
                tree_cache_builder.resolve_decode_retraction_backend(
                    tp_worker=hybrid_worker
                ),
                "host_pool",
            )
            get_context().override(
                "tree_cache_builder.decode_retraction",
                hicache_ratio=tree_cache_builder._compute_retraction_hicache_ratio(
                    hybrid_worker, "host_pool"
                ),
            )
            with sizing.auto_size_hicache(
                swa_params, None, enabled=True, allow_retraction_fallback=True
            ):
                self.assertEqual(
                    get_disagg().disaggregation_decode_retraction_backup, "host_pool"
                )
                ratio = get_memory().hicache_ratio
                for sub_pool in (full_pool, swa_pool):
                    host = MHATokenToKVPoolHost(
                        sub_pool.get_device_pool_infos()[0].buffer_info,
                        ratio,
                        0,
                        2,
                        "layer_first",
                        pin_memory=False,
                        device="cpu",
                        device_capacity_tokens=sub_pool.size,
                        start_layer=sub_pool.start_layer,
                        end_layer=sub_pool.end_layer,
                        write_back_staging=sub_pool.hicache_write_back_staging,
                    )
                    self.assertGreaterEqual(host.page_num, 2)

    def test_auto_size_hicache_second_sample_drop_or_error_degrades_to_none(self):
        """If host memory drops or cgroup becomes unreadable between initial
        backend resolution and pool build, ``auto_size_hicache`` degrades
        auto-selected decode retraction to ``none`` instead of failing startup,
        while explicit HiCache still raises."""
        tp_worker = self._make_decode_tp_worker()
        pool = tp_worker.get_memory_pool()[1].get_kvcache()
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=SimpleNamespace(holds_state_slots=False),
            token_to_kv_pool_allocator=Mock(
                get_kvcache=Mock(return_value=pool), storage=None
            ),
            page_size=2,
        )
        small_host = base.HICACHE_HOST_MEMORY_RESERVE_BYTES - 1024
        tight_host = base.HICACHE_HOST_MEMORY_RESERVE_BYTES + 350

        # 1. Exhausted or tight second sample degrades to none when fallback allowed.
        for host_bytes in (small_host, tight_host):
            with (
                self.subTest(host_bytes=host_bytes),
                get_context().override_server_args(
                    disaggregation_mode="decode", page_size=2
                ),
                patch.object(base, "ranks_per_host", return_value=1),
                patch.object(
                    base, "available_host_memory_bytes", return_value=host_bytes
                ),
                self.assertLogs(sizing.logger, level="WARNING") as logs,
            ):
                get_context().override(
                    "tree_cache_builder.decode_retraction",
                    disaggregation_decode_retraction_backup="host_pool",
                    hicache_ratio=0.5,
                )
                with sizing.auto_size_hicache(
                    params, None, enabled=True, allow_retraction_fallback=True
                ):
                    self.assertEqual(
                        get_disagg().disaggregation_decode_retraction_backup, "none"
                    )
            self.assertTrue(any("none" in m for m in logs.output))

        # 2. Unreadable cgroup on second sample degrades to none when fallback allowed.
        with (
            get_context().override_server_args(
                disaggregation_mode="decode", page_size=2
            ),
            patch.object(base, "ranks_per_host", return_value=1),
            patch.object(
                base,
                "available_host_memory_bytes",
                side_effect=RuntimeError("cgroup disappeared"),
            ),
            self.assertLogs(sizing.logger, level="WARNING") as logs,
        ):
            get_context().override(
                "tree_cache_builder.decode_retraction",
                disaggregation_decode_retraction_backup="host_pool",
                hicache_ratio=0.5,
            )
            with sizing.auto_size_hicache(
                params, None, enabled=True, allow_retraction_fallback=True
            ):
                self.assertEqual(
                    get_disagg().disaggregation_decode_retraction_backup, "none"
                )
        self.assertTrue(any("cgroup" in m and "none" in m for m in logs.output))

        # 3. Without allow_retraction_fallback (explicit HiCache), errors still raise.
        with (
            get_context().override_server_args(enable_hierarchical_cache=True),
            patch.object(base, "ranks_per_host", return_value=1),
            patch.object(base, "available_host_memory_bytes", return_value=small_host),
            self.assertRaisesRegex(ValueError, "No host memory is left"),
        ):
            with sizing.auto_size_hicache(
                params, None, enabled=True, allow_retraction_fallback=False
            ):
                pass

        with (
            get_context().override_server_args(enable_hierarchical_cache=True),
            patch.object(base, "ranks_per_host", return_value=1),
            patch.object(
                base,
                "available_host_memory_bytes",
                side_effect=RuntimeError("cgroup disappeared"),
            ),
            self.assertRaisesRegex(RuntimeError, "cgroup disappeared"),
        ):
            with sizing.auto_size_hicache(
                params, None, enabled=True, allow_retraction_fallback=False
            ):
                pass

    def test_decode_retraction_unsupported_stage_tiny_positive_budget_picks_none(self):
        """An unsupported mixed-PP stage with only a few positive bytes left
        (too small for even one retracted request in cpu_tensor) must vote
        has_budget=0 so all ranks degrade to ``none`` instead of ``cpu_tensor``."""
        ssm_worker = self._make_decode_tp_worker()
        tiny_host = base.HICACHE_HOST_MEMORY_RESERVE_BYTES + 16
        observed_votes = []

        def record_all_reduce(values, *, op):
            observed_votes.append(list(values))
            return list(values)

        with (
            get_context().override_server_args(disaggregation_mode="decode"),
            patch.object(tree_cache_builder, "is_hip", return_value=False),
            patch.object(tree_cache_builder, "uses_ssm_state", return_value=True),
            patch.object(base, "ranks_per_host", return_value=1),
            patch.object(base, "available_host_memory_bytes", return_value=tiny_host),
            patch.object(
                sizing, "all_reduce_launch_ranks", side_effect=record_all_reduce
            ),
            self.assertLogs(tree_cache_builder.logger, level="WARNING"),
        ):
            backend = tree_cache_builder.resolve_decode_retraction_backend(
                tp_worker=ssm_worker
            )
            self.assertEqual(backend, "none")
        self.assertEqual(observed_votes, [[0, 1, 0, 1]])

    def test_asymmetric_mha_required_hugepages_checks_both_kv_mappings(self):
        """Asymmetric MHA maps K and V separately; under 2 MiB required
        hugepages with 4 MiB raw hugetlb (0.8 fraction -> 2 MiB bookable),
        preflight must reject the 4 MiB two-mapping requirement and degrade
        cleanly to ``none``."""
        asym_pool = MHATokenToKVPool(
            size=128,
            page_size=2,
            dtype=torch.float16,
            head_num=2,
            head_dim=4,
            v_head_dim=8,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
        )
        req_pool = SimpleNamespace(
            max_context_len=64, row_width=65, holds_state_slots=False
        )
        allocator = Mock(
            get_kvcache=Mock(return_value=asym_pool),
            cpu_retraction_draft_pools=(),
            cpu_retraction_draft_owns_state=(),
        )
        worker = SimpleNamespace(
            is_hybrid_swa=False,
            get_memory_pool=lambda: (req_pool, allocator, None),
            model_runner=SimpleNamespace(
                model_config=SimpleNamespace(hf_config=SimpleNamespace())
            ),
        )
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=req_pool,
            token_to_kv_pool_allocator=allocator,
            page_size=2,
        )
        huge_2m = 2 << 20
        page_mode = (huge_2m, base.HUGEPAGE_MODE_REQUIRED)

        with (
            get_context().override_server_args(
                disaggregation_mode="decode", page_size=2
            ),
            patch.object(tree_cache_builder, "is_hip", return_value=False),
            patch.object(tree_cache_builder, "uses_ssm_state", return_value=False),
            patch.object(base, "_hugetlb_page_size_and_mode", return_value=page_mode),
            patch.object(
                sizing,
                "host_memory_budget_plain_hugetlb",
                return_value=(0, 2 * huge_2m),
            ),
            self.assertLogs(tree_cache_builder.logger, level="WARNING"),
        ):
            self.assertEqual(
                tree_cache_builder.resolve_decode_retraction_backend(tp_worker=worker),
                "none",
            )

        with (
            get_context().override_server_args(
                disaggregation_mode="decode", page_size=2
            ),
            patch.object(base, "_hugetlb_page_size_and_mode", return_value=page_mode),
            patch.object(
                sizing,
                "host_memory_budget_plain_hugetlb",
                return_value=(0, 2 * huge_2m),
            ),
            self.assertLogs(sizing.logger, level="WARNING"),
        ):
            get_context().override(
                "tree_cache_builder.decode_retraction",
                disaggregation_decode_retraction_backup="host_pool",
                hicache_ratio=0.5,
            )
            with sizing.auto_size_hicache(
                params, None, enabled=True, allow_retraction_fallback=True
            ):
                self.assertEqual(
                    get_disagg().disaggregation_decode_retraction_backup, "none"
                )

    def test_rebootstrap_pool_skips_cpu_snapshot_sizing_without_get_kv_size_bytes(self):
        """Pools whose retraction path uses rebootstrap (e.g. DeepSeek-V4) do
        not copy KV to cpu_tensor and may not implement get_kv_size_bytes()."""

        class _RebootstrapOnlyPool:
            device = torch.device("cpu")
            layer_router = SimpleNamespace(sub_pool=lambda kind: None)

        pool = _RebootstrapOnlyPool()
        req_pool = SimpleNamespace(
            max_context_len=64, row_width=65, holds_state_slots=False
        )
        allocator = Mock(
            get_kvcache=Mock(return_value=pool),
            cpu_retraction_draft_pools=(),
            cpu_retraction_draft_owns_state=(),
        )
        worker = SimpleNamespace(
            is_hybrid_swa=False,
            get_memory_pool=lambda: (req_pool, allocator, None),
            model_runner=SimpleNamespace(
                model_config=SimpleNamespace(hf_config=SimpleNamespace())
            ),
        )
        small_host = base.HICACHE_HOST_MEMORY_RESERVE_BYTES - 1024
        with (
            get_context().override_server_args(disaggregation_mode="decode"),
            patch.object(tree_cache_builder, "is_hip", return_value=False),
            patch.object(tree_cache_builder, "uses_ssm_state", return_value=False),
            patch.object(
                tree_cache_builder, "has_per_token_kv_scales", return_value=False
            ),
            patch.object(sizing, "retraction_needs_rebootstrap", return_value=True),
            patch.object(base, "ranks_per_host", return_value=1),
            patch.object(base, "available_host_memory_bytes", return_value=small_host),
        ):
            self.assertEqual(
                sizing.min_cpu_retraction_bytes(req_pool, allocator, pool), 0
            )
            self.assertEqual(
                tree_cache_builder.resolve_decode_retraction_backend(tp_worker=worker),
                "cpu_tensor",
            )

    def test_decode_retraction_mixed_pp_reverse_low_budget_picks_none(self):
        """When a host_pool-capable stage fits a small host_pool (384 B) but
        lacks plain RAM for a full cpu_tensor snapshot (4160 B), mixed PP with
        an unsupported stage must degrade to ``none`` instead of ``cpu_tensor``."""
        full_worker = self._make_decode_tp_worker()
        # raw_budget=480 -> 0.8 fraction = 384 B: fits 3-page host_pool, < 4160 B cpu_tensor.
        host_384 = base.HICACHE_HOST_MEMORY_RESERVE_BYTES + 480
        observed_votes = []

        def fake_all_reduce(values, *, op):
            observed_votes.append(list(values))
            # Peer stage: unsupported (0), host_pool ok (1), cpu_tensor ok (1), readable (1).
            peer = [0, 1, 1, 1]
            return [min(a, b) for a, b in zip(values, peer, strict=True)]

        with (
            get_context().override_server_args(
                disaggregation_mode="decode", page_size=2
            ),
            patch.object(tree_cache_builder, "is_hip", return_value=False),
            patch.object(tree_cache_builder, "uses_ssm_state", return_value=False),
            patch.object(base, "ranks_per_host", return_value=1),
            patch.object(base, "available_host_memory_bytes", return_value=host_384),
            patch.object(
                sizing, "all_reduce_launch_ranks", side_effect=fake_all_reduce
            ),
            self.assertLogs(tree_cache_builder.logger, level="WARNING"),
        ):
            backend = tree_cache_builder.resolve_decode_retraction_backend(
                tp_worker=full_worker
            )
            self.assertEqual(backend, "none")
        # Full stage voted supports=1, host_pool_fit=1, cpu_fit=0, readable=1.
        self.assertEqual(observed_votes, [[1, 1, 0, 1]])

    def test_recheck_auto_cpu_retraction_budget_includes_registered_draft_pools(self):
        """When separate draft KV pools registered after initial resolution push
        cpu_tensor snapshot requirements past plain-RAM headroom, rechecking
        degrades uniformly to ``none``."""
        worker = self._make_decode_tp_worker()
        req_pool, allocator, _ = worker.get_memory_pool()
        target_pool = allocator.get_kvcache()
        draft_pool = MHATokenToKVPool(
            size=128,
            page_size=2,
            dtype=torch.float16,
            head_num=2,
            head_dim=4,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
        )
        # Target alone needs 4160 B; budget=4400 B (raw=5500 B) fits target only,
        # while target + draft needs 6240 B > 4400 B.
        host_4400 = base.HICACHE_HOST_MEMORY_RESERVE_BYTES + 5500

        with (
            get_context().override_server_args(
                disaggregation_mode="decode", page_size=2
            ),
            patch.object(tree_cache_builder, "is_hip", return_value=False),
            patch.object(tree_cache_builder, "uses_ssm_state", return_value=True),
            patch.object(base, "ranks_per_host", return_value=1),
            patch.object(base, "available_host_memory_bytes", return_value=host_4400),
        ):
            self.assertEqual(
                tree_cache_builder.resolve_decode_retraction_backend(tp_worker=worker),
                "cpu_tensor",
            )
            allocator.cpu_retraction_draft_pools = (draft_pool,)
            allocator.cpu_retraction_draft_owns_state = (False,)
            with self.assertLogs(sizing.logger, level="WARNING"):
                backend = sizing.recheck_auto_cpu_retraction_budget(
                    req_pool, allocator, target_pool
                )
            self.assertEqual(backend, "none")
            self.assertEqual(
                get_disagg().disaggregation_decode_retraction_backup, "none"
            )
            self.assertEqual(allocator.cpu_retraction_draft_pools, ())


if __name__ == "__main__":
    unittest.main()
