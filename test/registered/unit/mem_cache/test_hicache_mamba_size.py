"""CPU-only unit tests for --hicache-mamba-size and host-only Mamba pool sizing."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace

from sglang.srt.environ import envs
from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
    _split_mamba_hicache_size,
)
from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
from sglang.srt.runtime_context import get_context, get_schedule
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.test_utils import CustomTestCase


def _fake_pool(size_bytes: int):
    return SimpleNamespace(
        host_capacity_bytes=None,
        get_kv_size_bytes=lambda: (size_bytes,),
    )


class TestHicacheMambaSize(CustomTestCase):
    def test_cli_validation(self):
        with self.assertRaises(ValueError):
            ServerArgs(
                model_path="dummy", hicache_size=100, hicache_mamba_size=-1
            ).resolve_once()
        with self.assertRaises(ValueError):
            ServerArgs(
                model_path="dummy", hicache_size=0, hicache_mamba_size=20
            ).resolve_once()
        with self.assertRaises(ValueError):
            ServerArgs(
                model_path="dummy", hicache_size=100, hicache_mamba_size=100
            ).resolve_once()
        with self.assertRaises(ValueError):
            ServerArgs(
                model_path="dummy", hicache_size=100, hicache_mamba_size=120
            ).resolve_once()

        sa = ServerArgs(model_path="dummy", hicache_size=120, hicache_mamba_size=28)
        sa.resolve_once()
        self.assertEqual(sa.hicache_mamba_size, 28)

    def test_explicit_hicache_mamba_size_decouples_from_device_ratio(self):
        kv_pool = _fake_pool(40 << 30)
        mamba_pool = _fake_pool(5 << 30)
        with get_context().override_server_args(
            enable_hierarchical_cache=True,
            hicache_size=120,
            hicache_mamba_size=28,
        ):
            kv_gb, mamba_gb = _split_mamba_hicache_size(120, (kv_pool,), mamba_pool)
        self.assertAlmostEqual(kv_gb, 92.0)
        self.assertAlmostEqual(mamba_gb, 28.0)

    def test_explicit_hicache_mamba_size_preserves_full_swa_split(self):
        full_pool = _fake_pool(30 << 30)
        swa_pool = _fake_pool(10 << 30)
        mamba_pool = _fake_pool(5 << 30)
        with get_context().override_server_args(
            enable_hierarchical_cache=True,
            hicache_size=120,
            hicache_mamba_size=40,
        ):
            full_gb, swa_gb, mamba_gb = _split_mamba_hicache_size(
                120, (full_pool, swa_pool), mamba_pool
            )
        self.assertAlmostEqual(full_gb, 60.0)
        self.assertAlmostEqual(swa_gb, 20.0)
        self.assertAlmostEqual(mamba_gb, 40.0)

    def test_host_only_mamba_default_preserves_ratio_share(self):
        """With host-only Mamba checkpoints and --hicache-mamba-size unset,
        host Mamba stays anchored to mamba_full_memory_ratio even after device
        Mamba is shrunk tightly for live requests."""
        kv_pool = _fake_pool(50 << 30)
        mamba_pool = _fake_pool(5 << 30)
        with (
            envs.SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT.override(True),
            get_context().override_server_args(
                enable_hierarchical_cache=True,
                hicache_size=186,
                hicache_mamba_size=0,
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
                hicache_mamba_size=0,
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


if __name__ == "__main__":
    unittest.main()
