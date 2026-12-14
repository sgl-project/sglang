"""CPU-only tests: hybrid SWA pools are priced by the pool class that allocates them."""

import unittest
from unittest.mock import MagicMock, patch

from test_pool_configurator import _make_model_runner, mock_cpu_env

from sglang.srt.runtime_context import get_schedule
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _packed_full_kv_pool_class(full_bytes_per_head):
    """A platform-style pool whose full-attention layers store a packed K/V
    layout of ``full_bytes_per_head`` bytes per KV head; its sliding-window
    layers keep the in-tree price."""
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

    class PackedFullKVPool(MHATokenToKVPool):
        @classmethod
        def kv_bytes_per_token(cls, *, head_num, is_swa, **kwargs):
            if is_swa:
                return super().kv_bytes_per_token(
                    head_num=head_num, is_swa=is_swa, **kwargs
                )
            return head_num * full_bytes_per_head

    return PackedFullKVPool


class TestHybridSWAPoolClassPricing(CustomTestCase):
    """Hybrid SWA (MHA): the pools are priced by the pool class that allocates them."""

    FULL_LAYERS = 4
    SWA_LAYERS = 12

    def _make_runner(self, **kwargs):
        defaults = dict(
            num_kv_heads=4,
            head_dim=64,
            v_head_dim=64,
            is_hybrid_swa=True,
            full_attention_layer_ids=list(range(self.FULL_LAYERS)),
            swa_attention_layer_ids=list(
                range(self.FULL_LAYERS, self.FULL_LAYERS + self.SWA_LAYERS)
            ),
            swa_num_kv_heads=2,
            swa_head_dim=128,
            swa_v_head_dim=128,
            swa_full_tokens_ratio=0.5,
        )
        defaults.update(kwargs)
        return _make_model_runner(self, **defaults)

    def _configure(self, mr, *, pool_class=None, kv_size=2, available=10_000_000):
        platform = MagicMock()
        platform.get_kv_pool_cls.return_value = pool_class
        with (
            mock_cpu_env(kv_size=kv_size),
            patch(
                "sglang.srt.model_executor.pool_configurator.current_platform",
                platform,
            ),
        ):
            from sglang.srt.model_executor.pool_configurator import (
                create_memory_pool_configurator,
            )

            cfg = create_memory_pool_configurator(mr)
            config = cfg.calculate_pool_sizes(available, get_schedule().page_size)
        return cfg, config, platform

    def test_in_tree_price_is_unchanged(self):
        """Without a platform pool the price is heads * (head_dim + v_head_dim) * itemsize."""
        for kv_size in (1, 2, 4):
            mr = self._make_runner()
            cfg, _, platform = self._configure(mr, kv_size=kv_size)
            self.assertEqual(cfg._full_per_token, 4 * (64 + 64) * kv_size)
            self.assertEqual(cfg._swa_per_token, 2 * (128 + 128) * kv_size)
            platform.get_kv_pool_cls.assert_called_once_with(kind="mha")

    def test_platform_pool_prices_full_layers(self):
        """A platform pool's own price sets the full budget; SWA keeps its price."""
        available = 10_000_000
        default_cfg, default_config, _ = self._configure(
            self._make_runner(), available=available
        )
        pool_class = _packed_full_kv_pool_class(full_bytes_per_head=120)
        cfg, config, _ = self._configure(
            self._make_runner(), pool_class=pool_class, available=available
        )

        self.assertEqual(cfg._full_per_token, 4 * 120)
        self.assertEqual(cfg._swa_per_token, default_cfg._swa_per_token)
        self.assertLess(cfg._cell_size, default_cfg._cell_size)
        self.assertGreater(
            config.full_max_total_num_tokens, default_config.full_max_total_num_tokens
        )
        used = (
            config.full_max_total_num_tokens * 4 * 120 * self.FULL_LAYERS
            + config.swa_max_total_num_tokens * cfg._swa_per_token * self.SWA_LAYERS
        )
        self.assertLessEqual(used, available)
        self.assertGreater(used, available * 0.99)

    def test_platform_pool_prices_request_cap_path(self):
        """The SWA request-cap configurator inherits the price: the fixed SWA
        cap is unchanged and the full side gets the bytes the override frees."""
        kwargs = dict(
            disable_radix_cache=True,
            chunked_prefill_size=4,
            sliding_window_size=8,
            page_size=1,
            max_running_requests=2,
        )
        available = 1_000_000
        default_cfg, default_config, _ = self._configure(
            self._make_runner(**kwargs), available=available
        )
        pool_class = _packed_full_kv_pool_class(full_bytes_per_head=120)
        cfg, config, _ = self._configure(
            self._make_runner(**kwargs), pool_class=pool_class, available=available
        )

        self.assertEqual(type(cfg).__name__, "SWARequestCapPoolConfigurator")
        self.assertEqual(cfg._full_per_token, 4 * 120)
        self.assertEqual(
            config.swa_max_total_num_tokens, default_config.swa_max_total_num_tokens
        )
        full_bytes = 4 * 120 * self.FULL_LAYERS
        swa_bytes = (
            config.swa_max_total_num_tokens * cfg._swa_per_token * self.SWA_LAYERS
        )
        self.assertLessEqual(
            config.full_max_total_num_tokens * full_bytes + swa_bytes, available
        )
        self.assertGreater(
            config.full_max_total_num_tokens, default_config.full_max_total_num_tokens
        )

    def test_additive_terms_apply_on_top_of_a_platform_price(self):
        """Bytes the configurator prices itself are still added to an override."""
        pool_class = _packed_full_kv_pool_class(full_bytes_per_head=120)
        with patch(
            "sglang.srt.model_executor.pool_configurator._step5_index_key_bytes_per_token",
            return_value=8,
        ):
            cfg, _, _ = self._configure(self._make_runner(), pool_class=pool_class)
        self.assertEqual(cfg._full_per_token, 4 * 120 + 8)

    def test_mxfp8_keeps_in_tree_pool_and_scales(self):
        """mxfp8 builds MHATokenToKVPoolMXFP8 for both sub-pools, so a platform
        pool is not consulted, and the scale bytes are added as before."""
        mr = self._make_runner()
        mr.kv_cache_dtype_str = "mxfp8"
        pool_class = _packed_full_kv_pool_class(full_bytes_per_head=120)
        cfg, _, platform = self._configure(mr, pool_class=pool_class, kv_size=1)
        platform.get_kv_pool_cls.assert_not_called()
        self.assertEqual(cfg._full_per_token, 4 * (64 + 64) + 4 * (64 + 64) // 32)
        self.assertEqual(cfg._swa_per_token, 2 * (128 + 128) + 2 * (128 + 128) // 32)

    @patch(
        "sglang.srt.mem_cache.kv_cache_configurator.calculate_mla_kv_cache_dim",
        return_value=576,
    )
    def test_mla_is_not_priced_by_the_mha_pool(self, _mock_mla_dim):
        """Hybrid MLA, mxfp8 included, keeps its latent pricing."""
        for kv_cache_dtype_str, kv_size in (("auto", 2), ("mxfp8", 1)):
            mr = self._make_runner(use_mla_backend=True)
            mr.kv_cache_dtype_str = kv_cache_dtype_str
            pool_class = _packed_full_kv_pool_class(full_bytes_per_head=120)
            cfg, _, platform = self._configure(
                mr, pool_class=pool_class, kv_size=kv_size
            )
            platform.get_kv_pool_cls.assert_not_called()
            scales = 0
            if kv_cache_dtype_str == "mxfp8":
                scales = 4 * (64 + 64) // 32
            self.assertEqual(cfg._full_per_token, 576 * kv_size + scales)


if __name__ == "__main__":
    unittest.main()
