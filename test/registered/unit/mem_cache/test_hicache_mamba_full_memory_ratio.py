"""CPU-only unit tests for --hicache-mamba-full-memory-ratio and host-only Mamba pool sizing."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.device_pool_info import DevicePoolInfo, MambaStateBufferInfo
from sglang.srt.mem_cache.hicache_auto_size import (
    _estimate_hicache_bytes,
    _estimate_hicache_bytes_components,
)
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler as assembler
from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
    _ratio_mode_mamba_host_ratio,
    _reserve_draft_swa_share,
    _split_mamba_hicache_size,
)
from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.pool_host import base as base_host_mod
from sglang.srt.mem_cache.pool_host.base import sync_fixed_hicache_capacity
from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost
from sglang.srt.runtime_context import get_context, get_schedule
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.test_utils import CustomTestCase


def _fake_pool(size_bytes: int, *, size: int = 1024):
    return SimpleNamespace(
        size=size,
        host_capacity_tokens=None,
        host_capacity_bytes=None,
        get_kv_size_bytes=lambda: (size_bytes,),
    )


class TestHicacheMambaFullMemoryRatio(CustomTestCase):
    def test_cli_validation(self):
        for bad in (-0.5, 0.0, float("inf"), float("nan")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ServerArgs(
                    model_path="dummy",
                    hicache_mamba_full_memory_ratio=bad,
                ).resolve_once()

        sa = ServerArgs(
            model_path="dummy",
            hicache_size=120,
            hicache_mamba_full_memory_ratio=0.3,
        )
        sa.resolve_once()
        self.assertEqual(sa.hicache_mamba_full_memory_ratio, 0.3)

    def test_explicit_ratio_decouples_from_device_pool_split(self):
        kv_pool = _fake_pool(40 << 30)
        mamba_pool = _fake_pool(5 << 30)
        with get_context().override_server_args(
            enable_hierarchical_cache=True,
            hicache_size=120,
            hicache_mamba_full_memory_ratio=0.5,  # 0.5 / 1.5 = 1/3 -> 40 GB Mamba, 80 GB KV
        ):
            kv_gb, mamba_gb = _split_mamba_hicache_size(120, (kv_pool,), mamba_pool)
        self.assertAlmostEqual(kv_gb, 80.0)
        self.assertAlmostEqual(mamba_gb, 40.0)

    def test_explicit_ratio_preserves_full_swa_split_with_full_kv_denominator(self):
        full_pool = _fake_pool(30 << 30)
        swa_pool = _fake_pool(10 << 30)
        mamba_pool = _fake_pool(5 << 30)
        with get_context().override_server_args(
            enable_hierarchical_cache=True,
            hicache_size=120,
            # Weights: full=30, swa=10, mamba=0.5*30=15 -> total=55.
            hicache_mamba_full_memory_ratio=0.5,
        ):
            full_gb, swa_gb, mamba_gb = _split_mamba_hicache_size(
                120, (full_pool, swa_pool), mamba_pool
            )
        self.assertAlmostEqual(full_gb + swa_gb + mamba_gb, 120.0)
        self.assertAlmostEqual(mamba_gb / full_gb, 0.5)
        self.assertAlmostEqual(full_gb / swa_gb, 3.0)

    def test_ratio_mode_computes_host_mamba_h2d_ratio(self):
        kv_pool = _fake_pool(50_000_000_000)  # 50 GB device full KV
        mamba_pool = _fake_pool(5_000_000_000)  # 5 GB device Mamba
        with get_context().override_server_args(
            enable_hierarchical_cache=True,
            hicache_size=0,
            hicache_ratio=2.0,  # 100 GB host full KV
            # 30 GB host Mamba -> 6x device Mamba.
            hicache_mamba_full_memory_ratio=0.3,
        ):
            h2d_ratio = _ratio_mode_mamba_host_ratio(kv_pool, mamba_pool)
        self.assertAlmostEqual(h2d_ratio, 6.0)

    def test_packed_mtp_draft_layers_included_in_full_kv_denominator(self):
        kv_pool = _fake_pool(40_000_000_000, size=1000)
        # 20 GB over 500 slots scales to 40 GB at target's 1000-slot capacity.
        draft_pool = _fake_pool(20_000_000_000, size=500)
        mamba_pool = _fake_pool(4_000_000_000, size=100)
        with get_context().override_server_args(
            enable_hierarchical_cache=True,
            hicache_size=0,
            hicache_ratio=2.0,
            hicache_mamba_full_memory_ratio=0.5,
        ):
            # Target (40 GB) + draft (40 GB) = 80 GB -> 160 GB KV -> 80 GB Mamba (20x).
            h2d_ratio = _ratio_mode_mamba_host_ratio(
                kv_pool, mamba_pool, packed_draft_device_pools=(draft_pool,)
            )
        self.assertAlmostEqual(h2d_ratio, 20.0)

    def test_gfx950_ratio_mode_preserves_env_ratio_when_cli_ratio_unset(self):
        kv_pool = _fake_pool(50_000_000_000)
        mamba_pool = _fake_pool(5_000_000_000)
        with (
            envs.SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT.override(True),
            envs.SGLANG_HICACHE_MAMBA_HOST_RATIO.override(1.5),
            patch.object(assembler, "is_gfx95_supported", return_value=True),
            patch(
                "sglang.srt.mem_cache.pool_host.rocm_budget.is_gfx95_supported",
                return_value=True,
            ),
            get_context().override_server_args(
                enable_hierarchical_cache=True,
                hicache_size=0,
                hicache_ratio=2.0,
                hicache_mamba_full_memory_ratio=None,
                mamba_full_memory_ratio=0.86,
            ),
        ):
            h2d_ratio = _ratio_mode_mamba_host_ratio(kv_pool, mamba_pool)
        self.assertAlmostEqual(h2d_ratio, 1.5)

    def test_auto_size_hicache_prices_mamba_ratio_bytes(self):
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
        kv_bytes = sum(pool.get_kv_size_bytes())
        state_pool = _fake_pool(kv_bytes // 10)
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=SimpleNamespace(holds_state_slots=True),
            token_to_kv_pool_allocator=SimpleNamespace(
                get_kvcache=lambda: pool,
                state=SimpleNamespace(pool=state_pool),
            ),
            page_size=2,
        )
        with get_context().override_server_args(
            enable_hierarchical_cache=True,
            hicache_size=0,
            hicache_mamba_full_memory_ratio=0.5,
        ):
            estimated = _estimate_hicache_bytes(params, None)
        self.assertEqual(estimated, kv_bytes + kv_bytes // 2)

    def test_empty_mamba_pp_stage_syncs_without_div_by_zero(self):
        empty_info = MambaStateBufferInfo(
            temporal=torch.zeros((0, 4, 2, 2), dtype=torch.float16),
            conv=(torch.zeros((0, 4, 2), dtype=torch.float16),),
        )
        seen_calls = []

        def fake_sync(size: int, host_size: int) -> int:
            seen_calls.append((size, host_size))
            return 512

        with patch.object(
            base_host_mod, "sync_fixed_hicache_size", side_effect=fake_sync
        ):
            host = MambaPoolHost(
                empty_info,
                host_to_device_ratio=2.0,
                host_size=40.0,
                device_capacity=4,
                pin_memory=False,
                layout="page_first_direct",
            )
        self.assertEqual(len(seen_calls), 1)
        self.assertGreater(seen_calls[0][0], 1 << 60)
        self.assertEqual(host.size, 513)

        # Without PP peers, the sentinel resolves back to 0 base slots (+1 padding).
        with patch.object(
            base_host_mod, "sync_fixed_hicache_size", side_effect=lambda s, _: s
        ):
            solo = MambaPoolHost(
                empty_info,
                host_to_device_ratio=2.0,
                host_size=40.0,
                device_capacity=4,
                pin_memory=False,
                layout="page_first_direct",
            )
        self.assertEqual(solo.size, 1)

    def test_mamba_only_pp_stage_joins_kv_and_mamba_reductions(self):
        """A Mamba-only PP stage still receives a positive KV share so
        HostKVCache joins the KV PP reduction with a sentinel before Mamba."""
        empty_kv = _fake_pool(0)
        mamba_pool = _fake_pool(5 << 30)
        with get_context().override_server_args(
            enable_hierarchical_cache=True,
            hicache_size=120,
            hicache_mamba_full_memory_ratio=0.5,
        ):
            kv_gb, mamba_gb = _split_mamba_hicache_size(120, (empty_kv,), mamba_pool)
        self.assertGreater(kv_gb, 0.0)
        self.assertAlmostEqual(mamba_gb, 120.0)

        seen_calls = []

        def fake_sync(size: int, host_size: int) -> int:
            seen_calls.append((size, host_size))
            return 4096

        with patch.object(
            base_host_mod, "sync_fixed_hicache_size", side_effect=fake_sync
        ):
            synced = sync_fixed_hicache_capacity(kv_gb, 0)
        self.assertEqual(len(seen_calls), 1)
        self.assertGreater(seen_calls[0][0], 1 << 60)
        self.assertEqual(synced, 4096)

        with patch.object(
            base_host_mod, "sync_fixed_hicache_size", side_effect=lambda s, _: s
        ):
            self.assertEqual(sync_fixed_hicache_capacity(kv_gb, 0), 0)

    def test_unified_memory_ratio_mode_applies_hicache_mamba_ratio(self):
        from sglang.srt.mem_cache.kv.layout.mha import MHAHostLayout
        from sglang.srt.mem_cache.kv.layout.state import StateHostLayout
        from sglang.test.unified_allocator_fixtures import (
            UnifiedGeometry,
            build_unified_bundle,
            setup_allocator_context,
        )

        setup_allocator_context()
        bundle = build_unified_bundle(
            UnifiedGeometry(
                chain="mamba",
                full_layer_ids=(0, 1),
                state_layer_ids=(2, 3),
                page_size=16,
                full_tokens=64 * 16,
                swa_tokens=64 * 16,
            )
        )
        allocator = bundle.token_to_kv_pool_allocator
        storage = allocator.storage
        params = SimpleNamespace(
            token_to_kv_pool_allocator=allocator,
            req_to_token_pool=getattr(bundle, "req_to_token_pool", None),
            page_size=16,
            tp_cache_group=None,
            attn_cp_cache_group=None,
            attn_tp_cache_group=None,
            pp_cache_group=None,
            mtp_draft_device_pools=(),
            mtp_draft_mamba_pools=(),
        )
        built_options = {}

        def record_host(layout, options, *, draft_buffer_infos=()):
            built_options[options.pool_label] = options
            return SimpleNamespace(
                page_size=options.page_size,
                host_size=options.size,
                layout=options.layout,
            )

        class _Group:
            def __init__(self, entries):
                self.entry_map = {e.name: e for e in entries}

        with (
            get_context().override_server_args(
                enable_hierarchical_cache=True,
                enable_unified_memory=True,
                hicache_size=0,
                hicache_ratio=2.0,
                hicache_mamba_full_memory_ratio=0.5,
            ),
            patch.object(MHAHostLayout, "build", record_host),
            patch.object(StateHostLayout, "build", record_host),
            patch.object(assembler, "_get_allocator_type", return_value="default"),
            patch.object(assembler, "HostPoolGroup", _Group),
            patch.object(assembler, "HybridCacheController", MagicMock()),
        ):
            assembler.build_unified_host_stack(
                storage=storage,
                params=params,
                cache=None,
                load_cache_event=None,
                storage_backend=None,
            )

        full_bytes = assembler._pool_bytes(storage.view("full"))
        mamba_bytes = assembler._mamba_checkpoint_bytes(storage.view("mamba"))
        self.assertAlmostEqual(built_options["full"].ratio, 2.0)
        self.assertEqual(built_options["full"].size, 0)
        self.assertAlmostEqual(
            built_options["mamba"].ratio,
            full_bytes * 2.0 * 0.5 / mamba_bytes,
        )
        self.assertEqual(built_options["mamba"].size, 0)

    def test_ratio_mode_excludes_speculative_scratch_from_mamba_bytes(self):
        # Usable checkpoint slots: 10 slots * (2 layers * (4*4*2 + 8*2) = 96B) = 960B,
        # while get_kv_size_bytes reports 2x (1920B) due to GPU verify scratch.
        buf = MambaStateBufferInfo(
            temporal=torch.zeros((2, 11, 4, 4), dtype=torch.float16),
            conv=(torch.zeros((2, 11, 8), dtype=torch.float16),),
        )
        mamba_pool = SimpleNamespace(
            size=10,
            host_capacity_tokens=None,
            host_capacity_bytes=None,
            get_kv_size_bytes=lambda: (1920,),
            get_device_pool_infos=lambda: (
                DevicePoolInfo(
                    pool_name=PoolName.MAMBA,
                    indices_from_pool=PoolName.MAMBA,
                    layer_ids=(0, 1),
                    buffer_info=buf,
                ),
            ),
        )
        kv_pool = _fake_pool(9600)
        with get_context().override_server_args(
            enable_hierarchical_cache=True,
            hicache_size=0,
            hicache_ratio=2.0,
            hicache_mamba_full_memory_ratio=0.5,
        ):
            # Host full KV = 19200B -> host Mamba = 9600B = 10x checkpoint bytes (960B).
            h2d_ratio = _ratio_mode_mamba_host_ratio(kv_pool, mamba_pool)
        self.assertAlmostEqual(h2d_ratio, 10.0)

    def test_gfx950_mixed_pp_node_still_enters_sync_collective(self):
        kv_pool = _fake_pool(50_000_000_000)
        mamba_pool = _fake_pool(5_000_000_000)
        sync_calls = []

        def fake_sync(full_b: int, mamba_b: int):
            sync_calls.append((full_b, mamba_b))
            return full_b, mamba_b

        with (
            envs.SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT.override(True),
            envs.SGLANG_HICACHE_MAMBA_HOST_RATIO.override(1.5),
            patch.object(assembler, "is_gfx95_supported", return_value=True),
            patch(
                "sglang.srt.mem_cache.pool_host.rocm_budget.is_gfx95_supported",
                return_value=True,
            ),
            patch.object(assembler, "_sync_pp_byte_totals", side_effect=fake_sync),
            get_context().override_server_args(
                enable_hierarchical_cache=True,
                hicache_size=0,
                hicache_ratio=2.0,
                hicache_mamba_full_memory_ratio=None,
                mamba_full_memory_ratio=0.86,
            ),
        ):
            h2d_ratio = _ratio_mode_mamba_host_ratio(kv_pool, mamba_pool)
        self.assertEqual(len(sync_calls), 1)
        self.assertAlmostEqual(h2d_ratio, 1.5)

    def test_fixed_size_split_preserves_ratio_with_full_id_swa_sidecar(self):
        full_pool = _fake_pool(40 << 30)
        swa_pool = _fake_pool(10 << 30)
        sidecar = _fake_pool(40 << 30)
        mamba_pool = _fake_pool(5 << 30)
        with get_context().override_server_args(
            enable_hierarchical_cache=True,
            hicache_size=110,
            hicache_mamba_full_memory_ratio=0.5,
        ):
            # Weights: full=40, sidecar=40 (combined 80), swa=10, mamba=20 -> total=110.
            kv_bucket_gb, swa_gb, mamba_gb = _split_mamba_hicache_size(
                110,
                (full_pool, swa_pool),
                mamba_pool,
                full_kv_sidecars=(sidecar,),
            )
        full_gb = _reserve_draft_swa_share(kv_bucket_gb, (full_pool,), (sidecar,))
        self.assertAlmostEqual(full_gb, 40.0)
        self.assertAlmostEqual(swa_gb, 10.0)
        self.assertAlmostEqual(mamba_gb, 20.0)
        self.assertAlmostEqual(mamba_gb / full_gb, 0.5)

    def test_auto_size_deducts_fixed_gfx950_mamba_reservation(self):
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
        kv_bytes = sum(pool.get_kv_size_bytes())
        state_pool = _fake_pool(kv_bytes)
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=SimpleNamespace(holds_state_slots=True),
            token_to_kv_pool_allocator=SimpleNamespace(
                get_kvcache=lambda: pool,
                state=SimpleNamespace(pool=state_pool),
            ),
            page_size=2,
        )
        with (
            envs.SGLANG_HICACHE_MAMBA_HOST_RATIO.override(0.25),
            patch(
                "sglang.srt.mem_cache.hicache_auto_size.is_gfx95_supported",
                return_value=True,
            ),
            get_context().override_server_args(
                enable_hierarchical_cache=True,
                hicache_size=0,
                hicache_mamba_full_memory_ratio=None,
            ),
        ):
            scalable, fixed = _estimate_hicache_bytes_components(params, None)
        self.assertEqual(scalable, kv_bytes)
        self.assertEqual(fixed, kv_bytes // 4)

    def test_host_only_mamba_default_preserves_mamba_full_memory_ratio(self):
        """With host-only Mamba checkpoints and --hicache-mamba-full-memory-ratio unset,
        host Mamba stays anchored to --mamba-full-memory-ratio even after device
        Mamba is shrunk tightly for live requests."""
        kv_pool = _fake_pool(50 << 30)
        mamba_pool = _fake_pool(5 << 30)
        with (
            envs.SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT.override(True),
            get_context().override_server_args(
                enable_hierarchical_cache=True,
                hicache_size=186,
                hicache_mamba_full_memory_ratio=None,
                mamba_full_memory_ratio=0.86,
            ),
        ):
            kv_gb, mamba_gb = _split_mamba_hicache_size(186, (kv_pool,), mamba_pool)
        self.assertAlmostEqual(mamba_gb, 86.0)
        self.assertAlmostEqual(kv_gb, 100.0)

    def test_default_non_host_only_uses_proportional_device_split(self):
        kv_pool = _fake_pool(30 << 30)
        mamba_pool = _fake_pool(10 << 30)
        with (
            envs.SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT.override(False),
            get_context().override_server_args(
                enable_hierarchical_cache=True,
                hicache_size=120,
                hicache_mamba_full_memory_ratio=None,
            ),
        ):
            kv_gb, mamba_gb = _split_mamba_hicache_size(120, (kv_pool,), mamba_pool)
        self.assertAlmostEqual(kv_gb, 90.0)
        self.assertAlmostEqual(mamba_gb, 30.0)

    def _make_configurator(self, *, per_req_bytes: int, attn_dp_size: int = 4):
        class _TestConfigurator(KVCacheConfigurator):
            def fused_entry_bytes(self, _kind):
                return None

            def _mamba_extra_slot_bytes(self, _pp_scale):
                return (0, 0)

            def _mamba_spec_pre_alloc_rows(self):
                return 0

            def _linear_lossless_verify_enabled(self):
                return False

        cfg = _TestConfigurator.__new__(_TestConfigurator)
        cfg.pp_size = 1
        cfg.attn_dp_size = attn_dp_size
        cfg.spec_algorithm = SpeculativeAlgorithm.NONE
        cfg.extra_mamba_cache_bytes_per_req = 0
        cfg.extra_mamba_cache_bytes_per_request_row = 0
        cfg.allocate_intermediate_ssm = False
        cfg.hybrid_gdn_config = None
        cfg.hybrid_kda_config = None
        cfg.mambaish_config = SimpleNamespace(
            mamba2_cache_params=SimpleNamespace(
                layers=[0, 1],
                mamba_cache_per_req=per_req_bytes,
            )
        )
        return cfg

    def test_host_only_device_mamba_caps_to_live_slots_and_reclaims_kv_memory(self):
        """Under SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1, device Mamba holds no
        radix checkpoints, so it caps to live running slots * ratio and returns
        unused GPU HBM to the KV cache (while still clamped by the ratio budget)."""
        per_slot = 200 << 20  # 200 MiB/slot
        cfg = self._make_configurator(per_req_bytes=per_slot, attn_dp_size=4)

        with (
            envs.SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT.override(False),
            get_context().override_server_args(
                enable_hierarchical_cache=True,
                hicache_size=120,
                mamba_full_memory_ratio=0.86,
                mamba_radix_cache_strategy="extra_buffer",
                max_running_requests=48,
                disable_overlap_schedule=True,
            ),
        ):
            rest_default = cfg._handle_max_mamba_cache(40.0)
            slots_default = get_schedule().max_mamba_cache_size

        with (
            envs.SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT.override(True),
            get_context().override_server_args(
                enable_hierarchical_cache=True,
                hicache_size=120,
                mamba_full_memory_ratio=0.86,
                mamba_radix_cache_strategy="extra_buffer",
                max_running_requests=48,
                disable_overlap_schedule=True,
            ),
        ):
            rest_host_only = cfg._handle_max_mamba_cache(40.0)
            slots_host_only = get_schedule().max_mamba_cache_size

        # 48 / 4 = 12 reqs/DP rank; extra_buffer without overlap -> 1 + 1 = 2 slots/req = 24.
        self.assertGreater(slots_default, 24)
        self.assertEqual(slots_host_only, 24)
        self.assertGreater(rest_host_only, rest_default)

        # Large max_running_requests must still stay bounded by the ratio budget.
        with (
            envs.SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT.override(True),
            get_context().override_server_args(
                enable_hierarchical_cache=True,
                hicache_size=120,
                mamba_full_memory_ratio=0.86,
                mamba_radix_cache_strategy="extra_buffer",
                max_running_requests=4096,
                disable_overlap_schedule=True,
            ),
        ):
            cfg._handle_max_mamba_cache(40.0)
            self.assertEqual(get_schedule().max_mamba_cache_size, slots_default)

    def test_host_only_extra_buffer_lazy_accounts_for_inflight_boundary_slot(self):
        """With extra_buffer_lazy under overlap scheduling, a decode boundary can
        hold 3 slots until its result is processed, so 2 allowed requests cap at
        6 slots rather than 4."""
        per_slot = 200 << 20
        cfg = self._make_configurator(per_req_bytes=per_slot, attn_dp_size=1)
        with (
            envs.SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT.override(True),
            get_context().override_server_args(
                enable_hierarchical_cache=True,
                hicache_size=120,
                mamba_full_memory_ratio=0.86,
                mamba_radix_cache_strategy="extra_buffer_lazy",
                max_running_requests=2,
                disable_overlap_schedule=False,
            ),
        ):
            cfg._handle_max_mamba_cache(40.0)
            self.assertEqual(get_schedule().max_mamba_cache_size, 6)


if __name__ == "__main__":
    unittest.main()
