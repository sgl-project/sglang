"""CPU-only tests for pool_sizing.py: available_bytes -> MemoryPoolConfig."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.runtime_context import (
    get_parallel,
    get_schedule,
    get_server_args,
    get_spec,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.pool_configurator_fixtures import (
    configure_dsa_model as _configure_dsa_model,
)
from sglang.test.pool_configurator_fixtures import (
    make_draft_runner as _make_draft_runner,
)
from sglang.test.pool_configurator_fixtures import (
    make_model_runner as _make_model_runner,
)
from sglang.test.pool_configurator_fixtures import (
    mock_cpu_env,
)
from sglang.test.pool_configurator_fixtures import publish_config as _publish_config
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


KV_SIZE = 2  # bf16


def _make_configurator(mr):
    # Import while the caller's mock_cpu_env is active.
    from sglang.srt.mem_cache.kv_cache_configurator import (
        create_memory_pool_configurator,
    )

    return create_memory_pool_configurator(mr)


def _full_per_token(mr):
    mc = mr.model_config
    return mc.get_num_kv_heads(1) * (mc.head_dim + mc.v_head_dim) * KV_SIZE


def _swa_per_token(mr):
    mc = mr.model_config
    return mc.get_swa_num_kv_heads(1) * (mc.swa_head_dim + mc.swa_v_head_dim) * KV_SIZE


def _eagle_swa_pool_sizes(mr, available):
    mr.spec_algorithm.is_eagle.return_value = True
    mr.spec_algorithm.is_none.return_value = False
    mr.draft_runners = (_make_draft_runner(mr, num_layers=1, swa_num_layers=1),)

    with mock_cpu_env():
        cfg = _make_configurator(mr)
        config = cfg.calculate_pool_sizes(available, page_size=1)
    return config


def _actual_memory_used(mr, config):
    """Compute actual memory consumed by the pool sizes in config."""
    mc = mr.model_config
    full_pt = _full_per_token(mr)
    swa_pt = _swa_per_token(mr)
    nf = len(mc.full_attention_layer_ids)
    ns = len(mc.swa_attention_layer_ids)

    if mr.is_hybrid_swa:
        full = config.full_max_total_num_tokens or 0
        swa = config.swa_max_total_num_tokens or 0
        return full * full_pt * nf + swa * swa_pt * ns
    else:
        return config.max_total_num_tokens * full_pt * (nf + ns)


class TestDefaultConfigurator(CustomTestCase):
    """Default (MHA): available_bytes -> tokens, memory invariant holds."""

    def _run(self, available_bytes, page_size=1, **kwargs):
        mr = _make_model_runner(self, page_size=page_size, **kwargs)
        with mock_cpu_env():
            cfg = _make_configurator(mr)
            config = cfg.calculate_pool_sizes(available_bytes, page_size)
        return mr, cfg, config

    def test_memory_utilization(self):
        """Memory used should be <= available and within 1% of available."""
        available = 10_000_000
        mr, cfg, config = self._run(available)
        used = _actual_memory_used(mr, config)
        self.assertLessEqual(used, available)
        self.assertGreater(used, available * 0.99)

    def test_constraint_respected(self):
        """calculate_pool_sizes_from_max_tokens respects the limit."""
        mr, cfg, config = self._run(10_000_000)
        with mock_cpu_env():
            constrained = cfg.calculate_pool_sizes_from_max_tokens(100, page_size=1)
        self.assertEqual(constrained.max_total_num_tokens, 100)

    def test_constraint_page_aligned(self):
        mr, cfg, _ = self._run(10_000_000, page_size=128)
        with mock_cpu_env():
            constrained = cfg.calculate_pool_sizes_from_max_tokens(1000, page_size=128)
        self.assertEqual(constrained.max_total_num_tokens, 896)  # 1000 // 128 * 128


class TestHybridSWAConfigurator(CustomTestCase):
    """Hybrid SWA: full/swa split, ratio, memory invariant."""

    def _make_swa_runner(
        self,
        full_layers=16,
        swa_layers=16,
        ratio=0.5,
        page_size=1,
        enable_unified_memory=False,
    ):
        return _make_model_runner(
            self,
            is_hybrid_swa=True,
            full_attention_layer_ids=list(range(full_layers)),
            swa_attention_layer_ids=list(range(full_layers, full_layers + swa_layers)),
            swa_num_kv_heads=4,
            page_size=page_size,
            swa_full_tokens_ratio=ratio,
            enable_unified_memory=enable_unified_memory,
        )

    def _run(self, available_bytes, **kwargs):
        mr = self._make_swa_runner(**kwargs)
        with mock_cpu_env():
            cfg = _make_configurator(mr)
            config = cfg.calculate_pool_sizes(available_bytes, get_schedule().page_size)
        return mr, cfg, config

    def test_memory_utilization(self):
        """Memory used should be <= available and within 1% of available."""
        available = 10_000_000
        mr, _, config = self._run(available)
        used = _actual_memory_used(mr, config)
        self.assertLessEqual(used, available)
        self.assertGreater(used, available * 0.99)

    def test_step5_budget_leaves_room_for_request_slot_rings(self):
        from sglang.srt.configs.step5 import Step5Config
        from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator

        mr = self._make_swa_runner(full_layers=4, swa_layers=12)
        mr.model_config.hf_config = Step5Config(
            sparse_config={
                "proxy_dim": 256,
                "sparse_indexer_num_heads": 16,
                "sparse_indexer_rope_dim": 32,
                "sparse_indexer_num_k_heads": 1,
                "num_provider_groups": 4,
                "region_block_size": 8,
                "topk": 512,
            }
        )
        mr.attn_dp_size = 1
        mr._unified_sized = None
        mr.post_capture_kv_active = False
        mr._post_capture_decode_graph_max_bs = lambda: (
            KVCacheConfigurator._post_capture_decode_graph_max_bs(mr)
        )
        mr.resolve_max_num_reqs = lambda token_capacity: (
            KVCacheConfigurator.resolve_max_num_reqs(mr, token_capacity)
        )
        slot_bytes = (2 * 8 * 256 * 2 + 8 * 8) * 4

        def used_bytes(config, full_tokens):
            index_keys = full_tokens * (256 // 8) * 4
            rings = (mr.resolve_max_num_reqs(full_tokens) + 1) * slot_bytes
            return _actual_memory_used(mr, config) + index_keys + rings

        for available in (10_000_000, 256 * 1024 * 1024):
            with self.subTest(available=available):
                with mock_cpu_env():
                    cfg = _make_configurator(mr)
                    config = cfg.calculate_pool_sizes(available, 1)
                full_tokens = config.full_max_total_num_tokens
                self.assertGreater(full_tokens, 0)
                used = used_bytes(config, full_tokens)
                self.assertLessEqual(used, available)
                self.assertGreater(used, available * 0.99)

    def test_draft_does_not_inherit_target_shared_byte_budget(self):
        """A separate draft pool must not allocate the target's byte envelope again."""
        from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator

        mr, _, config = self._run(1 << 20, enable_unified_memory=True)
        self.assertIsNotNone(config.unified_memory_pool_bytes)
        configurator = object.__new__(KVCacheConfigurator)
        configurator.model_config = mr.model_config
        configurator.is_hybrid_swa = True
        configurator.use_mla_backend = False
        configurator.is_draft_worker = False
        configurator.token_to_kv_pool = None
        target = configurator._derive_pool_sizes(config=config)
        configurator.is_draft_worker = True
        draft = configurator._derive_pool_sizes(config=config)
        self.assertEqual(
            target.unified_memory_pool_bytes, config.unified_memory_pool_bytes
        )
        self.assertIsNone(draft.unified_memory_pool_bytes)
        self.assertEqual(
            draft.full_max_total_num_tokens, config.full_max_total_num_tokens
        )
        self.assertEqual(
            draft.swa_max_total_num_tokens, config.swa_max_total_num_tokens
        )

    def test_unified_capacity_is_maximal_with_draft_pool(self):
        page_size = 8
        full_layers = 2
        swa_layers = 1
        draft_layers = 2
        draft_swa_layers = 1
        ratio = 0.5
        mr = _make_model_runner(
            self,
            is_hybrid_swa=True,
            full_attention_layer_ids=list(range(full_layers)),
            swa_attention_layer_ids=list(range(full_layers, full_layers + swa_layers)),
            swa_num_kv_heads=4,
            swa_full_tokens_ratio=ratio,
            page_size=page_size,
            enable_unified_memory=True,
            speculative_algorithm="EAGLE",
        )
        mr.spec_algorithm.is_eagle.return_value = True
        mr.spec_algorithm.is_none.return_value = False
        mr.draft_runners = (
            _make_draft_runner(
                mr, num_layers=draft_layers, swa_num_layers=draft_swa_layers
            ),
        )

        full_bytes_per_token = _full_per_token(mr)
        swa_bytes_per_token = _swa_per_token(mr)
        target_full_bytes_per_token = full_bytes_per_token * full_layers
        draft_bytes_per_token = (
            full_bytes_per_token * (draft_layers - draft_swa_layers)
            + swa_bytes_per_token * draft_swa_layers
        )

        def allocation_bytes(full_tokens, *, include_reserved_draft_page=True):
            swa_tokens = int(full_tokens * ratio) // page_size * page_size
            target_bytes = (
                full_tokens * target_full_bytes_per_token
                + swa_tokens * swa_bytes_per_token * swa_layers
            )
            virtual_span = max(target_bytes // target_full_bytes_per_token - 1, 0)
            draft_tokens = (virtual_span + page_size - 1) // page_size * page_size
            if include_reserved_draft_page:
                draft_tokens += page_size
            return target_bytes + draft_tokens * draft_bytes_per_token

        expected_full_tokens = 10 * page_size
        available = allocation_bytes(
            expected_full_tokens + page_size,
            include_reserved_draft_page=False,
        )
        with mock_cpu_env():
            cfg = _make_configurator(mr)
            config = cfg.calculate_pool_sizes(available, page_size)

        full_tokens = config.full_max_total_num_tokens
        self.assertEqual(full_tokens % page_size, 0)
        self.assertEqual(full_tokens, expected_full_tokens)
        self.assertLessEqual(allocation_bytes(full_tokens), available)
        self.assertGreater(allocation_bytes(full_tokens + page_size), available)

    @patch(
        "sglang.srt.mem_cache.kv_cache_configurator.sizing_helpers.calculate_mla_kv_cache_dim",
        return_value=576,
    )
    def test_mla_uses_full_and_swa_latent_geometry(
        self,
        mock_calculate_mla_kv_cache_dim,
    ):
        """Hybrid MLA pools must not be sized from MHA head geometry."""
        available = 10_000_000
        full_layers = 2
        swa_layers = 3
        swa_kv_lora_rank = 128
        swa_qk_rope_head_dim = 32
        mr = _make_model_runner(
            self,
            num_kv_heads=32,
            head_dim=256,
            v_head_dim=256,
            use_mla_backend=True,
            is_hybrid_swa=True,
            full_attention_layer_ids=list(range(full_layers)),
            swa_attention_layer_ids=list(range(full_layers, full_layers + swa_layers)),
            swa_num_kv_heads=16,
            swa_head_dim=128,
            swa_v_head_dim=128,
            swa_kv_lora_rank=swa_kv_lora_rank,
            swa_qk_rope_head_dim=swa_qk_rope_head_dim,
            swa_full_tokens_ratio=0.5,
        )

        with mock_cpu_env(kv_size=2):
            cfg = _make_configurator(mr)
            config = cfg.calculate_pool_sizes(available, page_size=1)

        expected_full_per_token = 576 * 2
        expected_swa_per_token = (swa_kv_lora_rank + swa_qk_rope_head_dim) * 2
        self.assertEqual(cfg._full_per_token, expected_full_per_token)
        self.assertEqual(cfg._swa_per_token, expected_swa_per_token)
        mock_calculate_mla_kv_cache_dim.assert_called_once()

        used = (
            config.full_max_total_num_tokens * expected_full_per_token * full_layers
            + config.swa_max_total_num_tokens * expected_swa_per_token * swa_layers
        )
        self.assertLessEqual(used, available)
        self.assertGreater(used, available * 0.99)

    def test_ratio_respected(self):
        """swa_tokens ~= full_tokens * ratio (within page alignment)"""
        available = 10_000_000
        for ratio in [0.25, 0.5, 0.75, 1.0]:
            mr, _, config = self._run(available, ratio=ratio, page_size=1)
            full = config.full_max_total_num_tokens
            swa = config.swa_max_total_num_tokens
            self.assertEqual(swa, int(full * ratio), f"ratio={ratio}")

    def test_ratio_with_page_alignment(self):
        """With page alignment, swa_tokens = align(full_tokens * ratio)"""
        available = 10_000_000
        mr, _, config = self._run(available, ratio=0.5, page_size=128)
        full = config.full_max_total_num_tokens
        swa = config.swa_max_total_num_tokens
        self.assertEqual(full % 128, 0)
        self.assertEqual(swa % 128, 0)
        self.assertEqual(swa, (int(full * 0.5) // 128) * 128)

    def test_constraint_respected(self):
        """full_tokens = constrained value after re-run"""
        mr, cfg, _ = self._run(10_000_000, page_size=1)
        with mock_cpu_env():
            config = cfg.calculate_pool_sizes_from_max_tokens(200, page_size=1)
        self.assertEqual(config.full_max_total_num_tokens, 200)
        self.assertEqual(config.swa_max_total_num_tokens, 100)

    def test_constraint_memory_within_budget(self):
        """After constraint, memory <= original budget (but less than profiled due to constraint)."""
        available = 10_000_000
        mr, cfg, original = self._run(available, page_size=1)
        user_limit = original.full_max_total_num_tokens // 2
        with mock_cpu_env():
            config = cfg.calculate_pool_sizes_from_max_tokens(
                user_limit, get_schedule().page_size
            )
        used = _actual_memory_used(mr, config)
        self.assertLessEqual(used, available)
        # constrained should use roughly half the memory
        original_used = _actual_memory_used(mr, original)
        self.assertAlmostEqual(used / original_used, 0.5, delta=0.01)

    def test_different_layer_counts(self):
        """Asymmetric full/swa layer counts"""
        available = 10_000_000
        mr, _, config = self._run(available, full_layers=24, swa_layers=8, ratio=0.5)
        used = _actual_memory_used(mr, config)
        self.assertLessEqual(used, available)
        self.assertEqual(
            config.swa_max_total_num_tokens,
            int(config.full_max_total_num_tokens * 0.5),
        )

    def _spec_swa_runner(self, *, page_size, disable_overlap_schedule):
        return _make_model_runner(
            self,
            is_hybrid_swa=True,
            full_attention_layer_ids=[0],
            swa_attention_layer_ids=[1],
            swa_num_kv_heads=4,
            swa_full_tokens_ratio=0.5,
            disable_radix_cache=True,
            chunked_prefill_size=4,
            sliding_window_size=8,
            page_size=page_size,
            max_running_requests=2,
            speculative_algorithm="EAGLE",
            speculative_num_steps=3,
            speculative_eagle_topk=2,
            speculative_num_draft_tokens=5,
            disable_overlap_schedule=disable_overlap_schedule,
        )

    def test_swa_request_cap_accounts_for_spec_topk_page_rounding(self):
        available = 1_000_000
        mr = self._spec_swa_runner(page_size=4, disable_overlap_schedule=True)
        with mock_cpu_env():
            cfg = _make_configurator(mr)
            config = cfg.calculate_pool_sizes(available, page_size=4)

        # decode_alloc = reach = 2 * max(2 pages * 4 * topk 2, 5) + 3 = 35;
        # per req = trailing 32 + 35 = 67; cap = 67 * 2 + chunk 4 + page 4 = 142,
        # page-aligned to 144.
        self.assertEqual(config.swa_max_total_num_tokens, 144)
        self.assertLessEqual(_actual_memory_used(mr, config), available)

    def test_swa_request_cap_with_overlap_counts_two_chunks(self):
        # decode_alloc = reach = 2 * max(6, 5) = 12 (page 1); per req = trailing
        # 29 + 12 = 41; cap = 41 * 2 + 2 chunks * 4 + page 1 = 91.
        available = 1_000_000
        mr = self._spec_swa_runner(page_size=1, disable_overlap_schedule=False)
        with mock_cpu_env():
            cfg = _make_configurator(mr)
            config = cfg.calculate_pool_sizes(available, page_size=1)

        self.assertEqual(config.swa_max_total_num_tokens, 91)
        self.assertLessEqual(_actual_memory_used(mr, config), available)

    def test_swa_request_cap_accounts_for_draft_swa_layers(self):
        """Draft SWA tensors consume the same fixed-capacity pool as target SWA."""
        available = 1_000_000
        mr = _make_model_runner(
            self,
            is_hybrid_swa=True,
            full_attention_layer_ids=[0],
            swa_attention_layer_ids=[1],
            swa_num_kv_heads=4,
            disable_radix_cache=True,
            chunked_prefill_size=4,
            sliding_window_size=8,
            page_size=1,
            max_running_requests=2,
        )
        config = _eagle_swa_pool_sizes(mr, available)

        full_tokens = config.full_max_total_num_tokens
        swa_tokens = config.swa_max_total_num_tokens
        used = full_tokens * _full_per_token(mr) + swa_tokens * _swa_per_token(mr) * 2
        self.assertLessEqual(used, available)
        self.assertGreater(used, available * 0.99)

    def test_swa_request_cap_drops_prefill_for_disagg_decode(self):
        available = 1_000_000
        mr = _make_model_runner(
            self,
            is_hybrid_swa=True,
            full_attention_layer_ids=[0],
            swa_attention_layer_ids=[1],
            swa_num_kv_heads=4,
            swa_full_tokens_ratio=0.5,
            disable_radix_cache=True,
            chunked_prefill_size=1000,
            sliding_window_size=4,
            page_size=1,
            max_running_requests=10,
            disaggregation_mode="decode",
        )
        with mock_cpu_env():
            cfg = _make_configurator(mr)
            config = cfg.calculate_pool_sizes(available, page_size=1)

        # disagg decode drops the prefill term: per req = 4 + 1 + 4 + 1 = 10.
        self.assertEqual(config.swa_max_total_num_tokens, 100)
        self.assertLessEqual(_actual_memory_used(mr, config), available)

    def test_swa_request_cap_prefill_holds_window_plus_chunk(self):
        available = 1_000_000
        mr = _make_model_runner(
            self,
            is_hybrid_swa=True,
            full_attention_layer_ids=[0],
            swa_attention_layer_ids=[1],
            swa_num_kv_heads=4,
            swa_full_tokens_ratio=0.5,
            disable_radix_cache=True,
            chunked_prefill_size=16,
            sliding_window_size=8,
            page_size=4,
            max_running_requests=2,
            disaggregation_mode="prefill",
            disable_overlap_schedule=False,  # overlap -> 2 chunks in flight
        )
        with mock_cpu_env():
            cfg = _make_configurator(mr)
            config = cfg.calculate_pool_sizes(available, page_size=4)

        # per req = trailing(window(8) + eviction(4) + page(4)) + decode_alloc(4)
        # = 20. Global prefill = 2*chunk(16) + page(4) = 36.
        # cap = 20 * max_running_requests(2) + 36 = 76.
        self.assertEqual(config.swa_max_total_num_tokens, 76)
        self.assertLessEqual(_actual_memory_used(mr, config), available)

    def test_swa_request_cap_disagg_decode_pre_alloc(self):
        # decode adds disaggregation_decode_extra_slots in-transfer slots to the
        # request count (num_reserved_decode_tokens is a full-pool concern, not SWA).
        available = 2_000_000
        mr = _make_model_runner(
            self,
            is_hybrid_swa=True,
            full_attention_layer_ids=[0],
            swa_attention_layer_ids=[1],
            swa_num_kv_heads=4,
            swa_full_tokens_ratio=0.5,
            disable_radix_cache=True,
            chunked_prefill_size=1000,
            sliding_window_size=4,
            page_size=1,
            max_running_requests=10,
            disaggregation_mode="decode",
            disaggregation_decode_extra_slots=2,
        )
        with mock_cpu_env():
            cfg = _make_configurator(mr)
            config = cfg.calculate_pool_sizes(available, page_size=1)

        # active per req = 4 + 1 + 4 + 1 = 10 for the 10 running requests; the 2
        # in-transfer extra slots hold only window + page = 4 + 1 = 5 each.
        # cap = 10 * 10 + 5 * 2 = 110.
        self.assertEqual(config.swa_max_total_num_tokens, 110)
        self.assertLessEqual(_actual_memory_used(mr, config), available)


class TestKVCacheDtypeSkipLayersSizing(CustomTestCase):
    """--kv-cache-dtype-skip-layers: FP8 full rows beside BF16 sliding-window rows."""

    ROW = 4 * (64 + 64)  # KV elements per token per layer
    FULL_LAYERS = 4
    SWA_LAYERS = 12
    AVAILABLE = 100_000_000

    def _pool_sizes(
        self,
        skip_layers,
        draft_swa_layers=0,
        draft_full_layers=0,
        draft_model_config=None,
        draft_kv_dtype=None,
    ):
        import torch

        mr = _make_model_runner(
            self,
            is_hybrid_swa=True,
            full_attention_layer_ids=list(range(self.FULL_LAYERS)),
            swa_attention_layer_ids=list(
                range(self.FULL_LAYERS, self.FULL_LAYERS + self.SWA_LAYERS)
            ),
            swa_num_kv_heads=4,
            swa_full_tokens_ratio=0.5,
        )
        mr.kv_cache_dtype = torch.float8_e4m3fn
        mr.model_dtype = torch.bfloat16
        if draft_swa_layers or draft_full_layers:
            mr.spec_algorithm.is_eagle.return_value = True
            mr.spec_algorithm.is_none.return_value = False
            mr.draft_runners = (
                _make_draft_runner(
                    mr,
                    num_layers=draft_swa_layers + draft_full_layers,
                    swa_num_layers=draft_swa_layers,
                    model_config=draft_model_config,
                    kv_cache_dtype=draft_kv_dtype,
                ),
            )
        _publish_config(self, kv_cache_dtype_skip_layers=skip_layers)
        with (
            mock_cpu_env(),
            patch(
                "torch._utils._element_size",
                side_effect=lambda dtype: 2 if dtype == torch.bfloat16 else 1,
            ),
        ):
            from sglang.srt.mem_cache.kv_cache_configurator import (
                create_memory_pool_configurator,
            )

            cfg = create_memory_pool_configurator(mr)
            return cfg.calculate_pool_sizes(self.AVAILABLE, page_size=1)

    def _used(self, config, swa_element_size):
        return (
            config.full_max_total_num_tokens * self.ROW * self.FULL_LAYERS
            + config.swa_max_total_num_tokens
            * self.ROW
            * swa_element_size
            * self.SWA_LAYERS
        )

    def test_swa_rows_priced_at_the_model_dtype(self):
        config = self._pool_sizes(["sliding_window"])

        used = self._used(config, swa_element_size=2)
        self.assertLessEqual(used, self.AVAILABLE)
        self.assertGreater(used, self.AVAILABLE * 0.99)

    def test_draft_swa_rows_priced_at_the_cache_dtype(self):
        """The flag covers the target only: draft sliding-window rows stay FP8."""
        draft_layers = 2
        config = self._pool_sizes(["sliding_window"], draft_swa_layers=draft_layers)

        used = (
            self._used(config, swa_element_size=2)
            + config.swa_max_total_num_tokens * self.ROW * draft_layers
        )
        self.assertLessEqual(used, self.AVAILABLE)
        self.assertGreater(used, self.AVAILABLE * 0.99)

    def test_draft_rows_priced_at_the_draft_kv_dtype(self):
        """--speculative-draft-kv-cache-dtype sizes the draft's full and
        sliding-window rows, with the flag set or not."""
        import torch

        for skip_layers, swa_element_size in ((None, 1), (["sliding_window"], 2)):
            with self.subTest(skip_layers=skip_layers):
                config = self._pool_sizes(
                    skip_layers,
                    draft_swa_layers=2,
                    draft_full_layers=1,
                    draft_kv_dtype=torch.bfloat16,
                )

                used = (
                    self._used(config, swa_element_size=swa_element_size)
                    + config.swa_max_total_num_tokens * self.ROW * 2 * 2
                    + config.full_max_total_num_tokens * self.ROW * 2 * 1
                )
                self.assertLessEqual(used, self.AVAILABLE)
                self.assertGreater(used, self.AVAILABLE * 0.99)

    def test_draft_rows_priced_at_the_draft_head_geometry(self):
        """A draft with its own checkpoint and twice the KV heads costs twice
        the bytes per row."""
        draft_model_config = SimpleNamespace(
            attention_arch=AttentionArch.MHA,
            is_hybrid_swa=True,
            is_compressed_kv_arch=False,
            hf_config=SimpleNamespace(
                architectures=["LlamaForCausalLM"],
                get_text_config=lambda: SimpleNamespace(),
            ),
            get_num_kv_heads=lambda tp_size: 8,
            get_swa_num_kv_heads=lambda tp_size: 8,
            head_dim=64,
            v_head_dim=64,
            swa_head_dim=64,
            swa_v_head_dim=64,
        )
        config = self._pool_sizes(
            None,
            draft_swa_layers=2,
            draft_full_layers=1,
            draft_model_config=draft_model_config,
        )

        used = (
            self._used(config, swa_element_size=1)
            + config.swa_max_total_num_tokens * self.ROW * 2 * 2
            + config.full_max_total_num_tokens * self.ROW * 2 * 1
        )
        self.assertLessEqual(used, self.AVAILABLE)
        self.assertGreater(used, self.AVAILABLE * 0.99)

    def test_capacity_sits_between_all_fp8_and_all_bf16(self):
        all_fp8 = self._pool_sizes(None)
        mixed = self._pool_sizes(["sliding_window"])

        self.assertLessEqual(self._used(all_fp8, swa_element_size=1), self.AVAILABLE)
        self.assertLess(
            mixed.full_max_total_num_tokens, all_fp8.full_max_total_num_tokens
        )
        # All-BF16 holds half of all-FP8's tokens.
        self.assertGreater(
            mixed.full_max_total_num_tokens, all_fp8.full_max_total_num_tokens // 2
        )


class TestPerWorkerRequestSplit(CustomTestCase):
    """A --max-running-requests cap below the attention DP size must still leave
    every worker one request slot, not zero."""

    def test_max_num_reqs_keeps_one_slot_below_dp_size(self):
        from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator

        _publish_config(self, max_running_requests=1)
        kvc = SimpleNamespace(
            attn_dp_size=4,
            mambaish_config=None,
            model_config=SimpleNamespace(context_len=8192),
        )
        self.assertEqual(KVCacheConfigurator.resolve_max_num_reqs(kvc, 1 << 20), 1)

    def test_chunk_cache_cap_sizes_one_request_below_dp_size(self):
        mr = _make_model_runner(
            self,
            is_hybrid_swa=True,
            full_attention_layer_ids=[0],
            swa_attention_layer_ids=[1],
            swa_num_kv_heads=4,
            disable_radix_cache=True,
            chunked_prefill_size=1000,
            sliding_window_size=4,
            page_size=1,
            max_running_requests=1,
            disaggregation_mode="decode",
        )
        mr.attn_dp_size = 4
        with mock_cpu_env():
            cfg = _make_configurator(mr)
            config = cfg.calculate_pool_sizes(1_000_000, page_size=1)

        # One request per worker at 4 + 1 + 4 + 1 = 10 SWA tokens, the same
        # per-request cost as test_chunk_cache_cap_drops_prefill_for_disagg_decode.
        self.assertEqual(config.swa_max_total_num_tokens, 10)


class TestAllSWAConfigurator(CustomTestCase):
    """All-SWA (full_layers=0): special case."""

    def _run(self, available_bytes, ratio=0.5, page_size=1, **kwargs):
        mr = _make_model_runner(
            self,
            is_hybrid_swa=True,
            full_attention_layer_ids=[],
            swa_attention_layer_ids=list(range(32)),
            swa_num_kv_heads=4,
            swa_full_tokens_ratio=ratio,
            page_size=page_size,
            **kwargs,
        )
        with mock_cpu_env():
            cfg = _make_configurator(mr)
            config = cfg.calculate_pool_sizes(available_bytes, page_size)
        return mr, cfg, config

    def test_memory_utilization(self):
        """Memory used should be <= available and within 1% of available."""
        available = 10_000_000
        mr, _, config = self._run(available)
        swa_pt = _swa_per_token(mr)
        ns = len(mr.model_config.swa_attention_layer_ids)
        used = config.swa_max_total_num_tokens * swa_pt * ns
        self.assertLessEqual(used, available)
        self.assertGreater(used, available * 0.99)

    def test_constraint_respected(self):
        mr, cfg, _ = self._run(10_000_000, page_size=1)
        with mock_cpu_env():
            config = cfg.calculate_pool_sizes_from_max_tokens(500, page_size=1)
        self.assertEqual(config.max_total_num_tokens, 500)
        self.assertEqual(config.swa_max_total_num_tokens, 500)


class TestEagleConfigurator(CustomTestCase):
    """EAGLE: draft KV cache must be accounted for so total allocation fits in budget."""

    def test_draft_is_charged_at_its_own_kv_dtype_without_index_bytes(self):
        """A BF16 MTP draft next to a narrower target KV cache, or a target with an
        SDSA index cache the dense draft lacks, must be charged its own bytes:
        per-head K/V for MHA, one kv_lora_rank + qk_rope_head_dim latent for MLA."""
        from sglang.srt.mem_cache.kv_cache_configurator import (
            pool_sizing as pool_configurator,
        )

        def draft_bytes(*, use_mla_backend, draft_dtype):
            mr = _make_model_runner(
                self,
                num_kv_heads=4,
                head_dim=64,
                v_head_dim=64,
                num_layers=8,
                use_mla_backend=use_mla_backend,
                speculative_algorithm="EAGLE",
                speculative_num_steps=1,
                speculative_num_draft_tokens=2,
                speculative_eagle_topk=1,
            )
            mr.kv_cache_dtype = torch.float8_e4m3fn
            mr.spec_algorithm.is_eagle.return_value = True
            mr.spec_algorithm.is_none.return_value = False
            with (
                mock_cpu_env(),
                patch("torch._utils._element_size", side_effect=lambda d: d.itemsize),
                patch.object(
                    pool_configurator.DefaultPoolConfigurator,
                    "_compute_sdsa_cell_size",
                    return_value=100,
                ),
            ):
                target = pool_configurator.DefaultPoolConfigurator(mr)._cell_size
                mr.draft_runners = (
                    _make_draft_runner(mr, num_layers=1, kv_cache_dtype=draft_dtype),
                )
                return pool_configurator.DefaultPoolConfigurator(mr)._cell_size - target

        # The fixture's MLA latent is kv_lora_rank 512 + qk_rope_head_dim 64.
        for use_mla_backend, draft_dtype, expected in (
            (False, torch.bfloat16, 4 * 128 * 2),
            (False, torch.float8_e4m3fn, 4 * 128),
            (True, torch.bfloat16, 576 * 2),
        ):
            with self.subTest(use_mla_backend=use_mla_backend, draft_dtype=draft_dtype):
                self.assertEqual(
                    draft_bytes(
                        use_mla_backend=use_mla_backend, draft_dtype=draft_dtype
                    ),
                    expected,
                )

    def test_eagle_does_not_exceed_budget(self):
        """Total memory (target + draft KV cache) must not exceed available."""
        available = 10_000_000
        num_layers = 32
        eagle_draft_num_layers = 4

        mr = _make_model_runner(self, num_layers=num_layers)
        mr.spec_algorithm.is_eagle.return_value = True
        mr.spec_algorithm.is_standalone.return_value = False
        mr.spec_algorithm.is_none.return_value = False
        mr.draft_runners = (_make_draft_runner(mr, num_layers=eagle_draft_num_layers),)

        with mock_cpu_env():
            cfg = _make_configurator(mr)
            config = cfg.calculate_pool_sizes(available, 1)

        full_pt = _full_per_token(mr)
        total_layers = num_layers + eagle_draft_num_layers
        used = config.max_total_num_tokens * full_pt * total_layers
        self.assertLessEqual(used, available)

    @patch(
        "sglang.srt.mem_cache.kv_cache_configurator.sizing_helpers.calculate_mla_kv_cache_dim",
        return_value=576,
    )
    def test_eagle_dcp_replicated_draft_does_not_exceed_budget(
        self,
        _mock_calculate_mla_kv_cache_dim,
    ):
        """The EAGLE draft pool spans every DCP virtual location with its own KV
        heads: GQA heads replicate over DCP on the target only, an MLA latent has none.
        """
        available = 10_000_000
        num_layers = 32
        eagle_draft_num_layers = 1
        tp_size = 8
        total_kv_heads = 8

        def num_kv_heads(tensor_parallel_size, dcp_size=1):
            return total_kv_heads // (tensor_parallel_size // dcp_size)

        for use_mla_backend in (True, False):
            for dcp_size in (1, 4):
                with self.subTest(use_mla_backend=use_mla_backend, dcp_size=dcp_size):
                    mr = _make_model_runner(
                        self, num_layers=num_layers, use_mla_backend=use_mla_backend
                    )
                    mr.model_config.get_num_kv_heads = num_kv_heads
                    mr.spec_algorithm.is_eagle.return_value = True
                    mr.spec_algorithm.is_standalone.return_value = False
                    mr.spec_algorithm.is_none.return_value = False
                    mr.draft_runners = (
                        _make_draft_runner(mr, num_layers=eagle_draft_num_layers),
                    )

                    with (
                        mock_cpu_env(tp_size=tp_size),
                        get_parallel().override(attn_dcp_size=dcp_size),
                    ):
                        cfg = _make_configurator(mr)
                        config = cfg.calculate_pool_sizes(available, 1)

                    if use_mla_backend:
                        target_per_layer = draft_per_layer = 576 * KV_SIZE
                    else:
                        mc = mr.model_config
                        head_bytes = (mc.head_dim + mc.v_head_dim) * KV_SIZE
                        target_per_layer = num_kv_heads(tp_size, dcp_size) * head_bytes
                        draft_per_layer = num_kv_heads(tp_size) * head_bytes
                    per_token = (
                        target_per_layer * num_layers
                        + draft_per_layer * eagle_draft_num_layers * dcp_size
                    )
                    used = config.max_total_num_tokens * per_token
                    self.assertLessEqual(used, available)
                    self.assertGreater(used, available * 0.99)

    @patch(
        "sglang.srt.mem_cache.kv_cache_configurator.sizing_helpers.calculate_mla_kv_cache_dim",
        return_value=576,
    )
    def test_dsa_draft_full_indexer_cost_does_not_exceed_budget(
        self,
        _mock_calculate_mla_kv_cache_dim,
    ):
        """A sharing-enabled target must not discount the draft's full index-K."""
        available = 10_000_000
        num_layers = 78
        draft_num_layers = 1
        active_indexer_layers = 21
        indexer_bytes_per_token = 132

        mr = _make_model_runner(self, num_layers=num_layers, use_mla_backend=True)
        _configure_dsa_model(mr)
        mr.model_config.hf_config.index_topk_freq = 4
        mr.model_config.hf_config.index_skip_topk_offset = 3
        mr.spec_algorithm.is_eagle.return_value = True
        mr.spec_algorithm.is_none.return_value = False
        mr.draft_runners = (_make_draft_runner(mr, num_layers=draft_num_layers),)

        with mock_cpu_env(kv_size=1):
            cfg = _make_configurator(mr)
            config = cfg.calculate_pool_sizes(available, page_size=1)

        actual_bytes_per_token = (
            576 * num_layers
            + indexer_bytes_per_token * active_indexer_layers
            + (576 + indexer_bytes_per_token) * draft_num_layers
        )
        self.assertEqual(cfg._cell_size, actual_bytes_per_token)
        self.assertLessEqual(
            config.max_total_num_tokens * actual_bytes_per_token,
            available,
        )

    @patch(
        "sglang.srt.mem_cache.kv_cache_configurator.sizing_helpers.calculate_mla_kv_cache_dim",
        return_value=576,
    )
    def test_hisparse_draft_expanded_id_space_is_budgeted(
        self,
        _mock_calculate_mla_kv_cache_dim,
    ):
        """The dense draft pool spans HiSparse's host-expanded logical IDs."""
        available = 10_000_000
        num_layers = 78
        draft_num_layers = 1
        indexer_bytes_per_token = 132
        host_to_device_ratio = 4

        mr = _make_model_runner(
            self,
            num_layers=num_layers,
            use_mla_backend=True,
            enable_hisparse=True,
            hisparse_host_to_device_ratio=host_to_device_ratio,
        )
        _configure_dsa_model(mr)
        mr.spec_algorithm.is_eagle.return_value = True
        mr.spec_algorithm.is_none.return_value = False
        mr.draft_runners = (_make_draft_runner(mr, num_layers=draft_num_layers),)

        with mock_cpu_env(kv_size=1):
            cfg = _make_configurator(mr)
            config = cfg.calculate_pool_sizes(available, page_size=1)

        actual_bytes_per_token = (
            576 * num_layers
            + indexer_bytes_per_token * num_layers * host_to_device_ratio
            + (576 + indexer_bytes_per_token) * draft_num_layers * host_to_device_ratio
        )
        self.assertEqual(cfg._cell_size, actual_bytes_per_token)
        self.assertLessEqual(
            config.max_total_num_tokens * actual_bytes_per_token,
            available,
        )

    def test_int8_draft_reserves_the_packed_record(self):
        """An INT8 target and draft reserve packed rows and INT8 indexers."""
        import torch

        from sglang.srt.mem_cache.kv_cache_configurator import (
            pool_sizing as pool_configurator,
        )
        from sglang.srt.mem_cache.kv_cache_configurator import (
            sizing_helpers,
        )

        num_layers = 78
        draft_num_layers = 1
        mr = _make_model_runner(self, num_layers=num_layers, use_mla_backend=True)
        _configure_dsa_model(mr)
        mr.kv_cache_dtype = torch.int8
        mr.model_dtype = torch.bfloat16
        mr.spec_algorithm.is_eagle.return_value = True
        mr.spec_algorithm.is_none.return_value = False
        mr.draft_runners = (
            _make_draft_runner(
                mr,
                num_layers=draft_num_layers,
                kv_cache_dtype=torch.int8,
                kv_cache_dtype_str="int8",
            ),
        )

        with (
            get_parallel().override(attn_tp_size=1, attn_cp_size=1),
            patch.object(sizing_helpers, "_is_npu", True),
        ):
            cfg = pool_configurator.create_memory_pool_configurator(mr)

        int8_index_k = 128 + 2  # INT8 key and FP16 scale
        self.assertEqual(
            cfg._cell_size,
            (656 + int8_index_k) * (num_layers + draft_num_layers),
        )

    def test_hybrid_swa_draft_uses_swa_geometry_and_capacity(self):
        """SWA draft layers use SWA KV geometry and capacity."""
        available = 10_000_000
        ratio = 0.25
        mr = _make_model_runner(
            self,
            num_kv_heads=8,
            head_dim=64,
            v_head_dim=64,
            num_layers=4,
            is_hybrid_swa=True,
            full_attention_layer_ids=[0, 1],
            swa_attention_layer_ids=[2, 3],
            swa_num_kv_heads=2,
            swa_head_dim=32,
            swa_v_head_dim=32,
            swa_full_tokens_ratio=ratio,
        )
        config = _eagle_swa_pool_sizes(mr, available)

        full_tokens = config.full_max_total_num_tokens
        swa_tokens = config.swa_max_total_num_tokens
        full_pt = _full_per_token(mr)
        swa_pt = _swa_per_token(mr)
        used = full_tokens * full_pt * 2 + swa_tokens * swa_pt * 3
        self.assertLessEqual(used, available)
        self.assertGreater(used, available * 0.99)


class TestDflashDraftKvBudget(CustomTestCase):
    """DFLASH draft KV pool as a flat bytes/token term on the target's budget."""

    def _ring_target_configurator(self, *, page_size, mha=False, **publish):
        import torch

        from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
        from sglang.srt.speculative.dflash_draft_ring import (
            draft_kv_ring_overhead_bytes,
        )
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        runner = _make_model_runner(
            self,
            page_size=page_size,
            speculative_num_draft_tokens=8,
            **publish,
        )
        draft = SimpleNamespace(
            dtype=torch.bfloat16,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            attention_arch=AttentionArch.MLA,
            hf_config={
                "architectures": ["DFlashDraftModel"],
                "num_hidden_layers": 5,
                "dflash_config": {"attention_mode": "mla"},
                "layer_types": ["sliding_attention"] * 5,
                "sliding_window": 1024,
            },
        )
        if mha:
            draft = SimpleNamespace(
                dtype=torch.bfloat16,
                head_dim=128,
                v_head_dim=128,
                get_num_kv_heads=lambda tp: 8 // tp,
                attention_arch=AttentionArch.MHA,
                hf_config={
                    "architectures": ["DFlashDraftModel"],
                    "num_hidden_layers": 5,
                    "layer_types": ["sliding_attention"] * 5,
                    "sliding_window": 2048,
                },
            )
        draft_runner = _make_draft_runner(
            runner,
            num_layers=5,
            model_config=draft,
            kv_cache_dtype=torch.bfloat16,
            kv_cache_dtype_str="bfloat16",
            use_mla_backend=not mha,
            spec_algorithm=SpeculativeAlgorithm.DFLASH,
        )
        cfg = KVCacheConfigurator(
            device="cpu",
            gpu_id=0,
            attn_dp_size=1,
            pp_size=1,
            pp_group=runner.pp_group,
            model=None,
            model_config=runner.model_config,
            server_args=get_server_args(),
            kv_cache_dtype=torch.bfloat16,
            model_dtype=torch.bfloat16,
            page_size=page_size,
            sliding_window_size=None,
            spec_algorithm=SpeculativeAlgorithm.DFLASH,
            is_draft_worker=False,
            post_capture_kv_active=False,
            draft_parallel_layout=None,
            is_hybrid_swa=False,
            is_hybrid_swa_compress=False,
            use_mla_backend=False,
            layer_info=runner.layer_info,
            forward_stream=None,
            req_to_token_pool=None,
            sampling_params_pool=None,
            token_to_kv_pool_allocator=None,
            memory_pool_config=None,
        )
        cfg.fixed_kv_overhead_bytes_fn = lambda rows: draft_kv_ring_overhead_bytes(
            draft_runner,
            draft_parallel_layout=cfg.draft_parallel_layout,
            req_to_token_rows=rows,
        )
        return cfg, draft_runner

    def _fp8_pool(self, *, draft):
        from dataclasses import replace

        import torch

        from sglang.srt.environ import envs
        from sglang.srt.mem_cache import memory_pool
        from sglang.srt.mem_cache.kv_cache_configurator import sizing_helpers

        with (
            envs.SGLANG_ENABLE_AMD_MONO_RUNTIME_K31_OPTIMIZATION.override(True),
            patch.object(sizing_helpers, "_is_hip", True),
            patch.object(memory_pool, "is_hip", return_value=True),
        ):
            base_cfg, _ = self._ring_target_configurator(page_size=1, num_layers=1)
            cfg = replace(
                base_cfg,
                is_draft_worker=draft,
                use_mla_backend=True,
                kv_cache_dtype=torch.float8_e4m3fn,
            )
            return cfg._build_mla_kv_pool(
                max_total_num_tokens=8, mla_pool_class=memory_pool.MLATokenToKVPool
            )

    def test_only_the_dflash_draft_pool_casts_fp8_on_write(self):
        """The saturating FP8 store must never change the target's keys."""
        self.assertFalse(self._fp8_pool(draft=False).rocm_fp8_cast_on_write)
        self.assertTrue(self._fp8_pool(draft=True).rocm_fp8_cast_on_write)

    def test_draft_fp8_empty_and_strided_writes(self):
        """Empty writes are no-ops. A strided key or RoPE slice must use its actual columns."""
        import torch

        from sglang.srt.platforms.cpu import CpuSRTPlatform

        pool = self._fp8_pool(draft=True)
        layer = SimpleNamespace(layer_id=0)
        loc = torch.tensor([1, 3])
        rows = torch.randn(2, 1, pool.kv_cache_dim, dtype=torch.bfloat16)
        dst = pool.kv_buffer[0]
        dst.zero_()
        pool.set_kv_buffer(layer, loc[:0], rows[:0], None)
        self.assertEqual(dst.count_nonzero().item(), 0)

        for side in (0, 1):
            parts = list(rows.split([pool.kv_lora_rank, pool.qk_rope_head_dim], dim=-1))
            parts[side] = parts[side].repeat_interleave(2, dim=-1)[..., ::2]
            dst.zero_()
            with (
                patch("sglang.srt.platforms.current_platform", CpuSRTPlatform()),
                get_parallel().override(attn_dcp_rank=0),
            ):
                pool.set_mla_kv_buffer(layer, loc, *parts)
            self.assertTrue(
                torch.equal(dst[loc], rows.to(pool.dtype).view(torch.uint8))
            )

    def test_draft_kv_ring_charge_matches_the_ring_pool(self):
        from sglang.srt.speculative.dflash_draft_ring import (
            draft_kv_ring_pool_rows_from_config,
        )

        for dcp_size, page_size, publish in (
            (8, 1, {}),
            (1, 64, {}),
            (
                8,
                64,
                dict(disaggregation_mode="decode", disaggregation_decode_extra_slots=6),
            ),
        ):
            with (
                self.subTest(dcp=dcp_size, page=page_size, **publish),
                mock_cpu_env(tp_size=8),
                get_parallel().override(attn_dcp_size=dcp_size),
            ):
                config, draft_runner = self._ring_target_configurator(
                    page_size=page_size, max_running_requests=48, **publish
                )
                with get_spec().override(speculative_dflash_draft_kv_ring=True):
                    charged = config._draft_fixed_kv_overhead_bytes()
                req_pool = config._build_req_to_token_pool(
                    max_num_reqs=config._req_pool_rows(48)
                )
                rows = draft_kv_ring_pool_rows_from_config(
                    draft_runner.model_config.hf_config,
                    req_to_token_rows=req_pool.req_to_token.shape[0],
                    page_size=page_size,
                )
                # 5 layers of a (512 + 64)-wide bf16 latent row.
                expected_cell_size = 5 * 576 * 2
                self.assertEqual(charged, (rows + page_size) * expected_cell_size)

    def test_paged_mha_draft_kv_ring_charge_matches_the_ring_pool(self):
        from sglang.srt.speculative.dflash_draft_ring import (
            draft_kv_ring_paged_rows_per_req,
            draft_kv_ring_pool_rows_from_config,
        )

        page_size = 64
        with mock_cpu_env(tp_size=4):
            config, draft_runner = self._ring_target_configurator(
                page_size=page_size, mha=True, max_running_requests=32
            )
            with get_spec().override(speculative_dflash_draft_kv_ring=True):
                charged = config._draft_fixed_kv_overhead_bytes()
            req_rows = config._build_req_to_token_pool(
                max_num_reqs=config._req_pool_rows(32)
            ).req_to_token.shape[0]
            rows = draft_kv_ring_pool_rows_from_config(
                draft_runner.model_config.hf_config,
                req_to_token_rows=req_rows,
                page_size=page_size,
            )
        rows_per_req = draft_kv_ring_paged_rows_per_req(
            window_left=2047, block_size=8, page_size=page_size
        )
        self.assertEqual(rows, page_size + req_rows * rows_per_req)
        expected_cell_size = (8 // 4) * (128 + 128) * 5 * 2
        self.assertEqual(charged, (rows + page_size) * expected_cell_size)

    def test_draft_kv_ring_is_charged_only_on_the_stage_with_the_draft(self):
        """Only the last PP stage builds the draft, so only it pays for the ring."""
        from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

        with mock_cpu_env(tp_size=4):
            config, draft_runner = self._ring_target_configurator(
                page_size=64, mha=True, max_running_requests=32
            )
            worker = SimpleNamespace(
                _hosts_draft=True,
                draft_model_runner=draft_runner,
                draft_parallel_layout=None,
            )
            config.fixed_kv_overhead_bytes_fn = lambda rows: (
                DFlashWorkerV2.fixed_kv_overhead_bytes(worker, rows)
            )
            with get_spec().override(speculative_dflash_draft_kv_ring=True):
                charged = config._draft_fixed_kv_overhead_bytes()
                for hosts_draft, expected in ((True, charged), (False, 0)):
                    worker._hosts_draft = hosts_draft
                    self.assertEqual(config._draft_fixed_kv_overhead_bytes(), expected)
        self.assertGreater(charged, 0)

    def test_hybrid_swa_budget_shrinks_by_draft_pool(self):
        """The HybridSWA budget must charge the DFLASH draft pool."""
        import torch

        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        available = 10_000_000

        def _tokens(with_draft):
            mr = _make_model_runner(
                self,
                is_hybrid_swa=True,
                full_attention_layer_ids=list(range(16)),
                swa_attention_layer_ids=list(range(16, 32)),
                swa_num_kv_heads=4,
            )
            mr.spec_algorithm.is_dflash_family.return_value = True
            if with_draft:
                mr.draft_runners = (
                    _make_draft_runner(
                        mr,
                        num_layers=5,
                        kv_cache_dtype=torch.bfloat16,
                        spec_algorithm=SpeculativeAlgorithm.DFLASH,
                    ),
                )
            with mock_cpu_env():
                cfg = _make_configurator(mr)
                config = cfg.calculate_pool_sizes(available, get_schedule().page_size)
            return config.full_max_total_num_tokens

        self.assertLess(_tokens(True), _tokens(False))


def _inkling2_draft_model_config():
    """The ModelConfig of the DSPARK draft a released Inkling-2 checkpoint yields."""
    import json
    import os
    import tempfile

    from sglang.srt.configs.model_config import ModelConfig

    config = {
        "architectures": ["Inkling2ForConditionalGeneration"],
        "model_type": "inkling2",
        "text_config": {
            "torch_dtype": "bfloat16",
            "hidden_size": 4608,
            "num_hidden_layers": 48,
            "vocab_size": 201024,
            "num_attention_heads": 48,
        },
        "mtp_config": {
            "hidden_size": 4608,
            "num_hidden_layers": 5,
            "num_attention_heads": 48,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "intermediate_size": 18432,
            "max_position_embeddings": 1048576,
            "torch_dtype": "bfloat16",
            "q_bias": False,
            "o_bias": False,
            "rms_norm_eps": 1e-06,
            "rope_theta": 1000000.0,
            "local_layer_ids": [0, 1, 3, 4],
            "sliding_window_size": 1024,
            "block_size": 8,
            "markov_rank": 256,
            "markov_head_type": "rnn_hidden",
            "target_layer_ids": [5, 11, 17, 23, 29, 35, 41, 48],
        },
    }
    with tempfile.TemporaryDirectory() as path:
        with open(os.path.join(path, "config.json"), "w") as f:
            json.dump(config, f)
        return ModelConfig(
            model_path=path, is_draft_model=True, speculative_algorithm="DSPARK"
        )


class TestDsparkHybridDraftKvBudget(CustomTestCase):
    """The target's budget for a DSPARK draft with full and window layers charges
    what the draft pool builder allocates."""

    RATIO = 0.25
    NUM_LAYERS = 5
    BF16 = (torch.bfloat16, 2)
    FP8 = (torch.float8_e4m3fn, 1)

    @staticmethod
    def _stand_in_draft(*, swa=None, compress=False, heads=8, head_dim=128, v=None):
        """Layer 2 full, layers 0, 1, 3, 4 window. `swa` is the window layers' own
        (heads, head_dim, v_head_dim); only a compress layout builds them with it."""
        v = v or head_dim
        swa_heads, swa_head_dim, swa_v = swa or (heads, head_dim, v)
        hf_config = SimpleNamespace(
            architectures=["InklingForConditionalGenerationMTP"], model_type="llama"
        )
        hf_config.get_text_config = lambda: hf_config
        return SimpleNamespace(
            attention_arch=AttentionArch.MHA,
            hf_config=hf_config,
            linear_attn_registry_result=None,
            hf_text_config=SimpleNamespace(swa_num_key_value_heads=swa_heads),
            is_hybrid_swa_compress=compress,
            full_attention_layer_ids=[2],
            swa_attention_layer_ids=[0, 1, 3, 4],
            head_dim=head_dim,
            v_head_dim=v,
            swa_head_dim=swa_head_dim,
            swa_v_head_dim=swa_v,
            get_num_kv_heads=lambda tp, dcp=1: max(1, heads // tp),
            get_swa_num_kv_heads=lambda tp: max(1, swa_heads // tp),
        )

    def _draft_runner(self, target, draft, *, dtype, spec_algorithm=None):
        """The live draft ModelRunner the target's budget reads."""
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        runner = _make_draft_runner(
            target,
            num_layers=self.NUM_LAYERS,
            swa_num_layers=len(draft.swa_attention_layer_ids),
            model_config=draft,
            kv_cache_dtype=dtype,
            spec_algorithm=spec_algorithm or SpeculativeAlgorithm.DSPARK,
        )
        runner.layer_info.full_attention_layer_ids = draft.full_attention_layer_ids
        runner.layer_info.swa_attention_layer_ids = draft.swa_attention_layer_ids
        return runner

    def _target_runner(self, *, draft=None, dtype=None, tp=1, **runner):
        """An Inkling-like target, 8 full and 40 window layers of 8 KV heads, with
        the DSPARK draft when one is given."""
        heads = max(1, 8 // tp)
        mr = _make_model_runner(
            self,
            **{
                **dict(
                    is_hybrid_swa=True,
                    full_attention_layer_ids=list(range(8)),
                    swa_attention_layer_ids=list(range(8, 48)),
                    num_kv_heads=heads,
                    swa_num_kv_heads=heads,
                    head_dim=128,
                    v_head_dim=128,
                    swa_full_tokens_ratio=self.RATIO,
                ),
                **runner,
            },
        )
        if draft is not None:
            mr.spec_algorithm.is_dspark.return_value = True
            mr.spec_algorithm.is_dflash_family.return_value = True
            mr.spec_algorithm.is_none.return_value = False
            mr.draft_attn_tp_size = tp
            mr.draft_runners = (self._draft_runner(mr, draft, dtype=dtype),)
        return mr

    @contextlib.contextmanager
    def _budget_env(self, *, kv_size, tp=1, knob=True):
        from sglang.srt.environ import envs
        from sglang.srt.mem_cache.kv_cache_configurator import pool_sizing as pool
        from sglang.srt.mem_cache.kv_cache_configurator import sizing_helpers

        with (
            mock_cpu_env(kv_size=kv_size, tp_size=tp),
            patch.object(sizing_helpers, "_is_hip", True),
            envs.SGLANG_ROCM_ENABLE_DSPARK_HYBRID_DRAFT_KV_BUDGET.override(knob),
            envs.SGLANG_ROCM_ENABLE_DFLASH_SWA_DRAFT_KV.override(False),
        ):
            yield pool

    def _configurator(self, draft, *, dtype, tp=1, **runner):
        """The target's pool configurator, with the draft's budget when one is given."""
        dtype, kv_size = dtype
        with self._budget_env(kv_size=kv_size, tp=tp) as pool:
            return pool.create_memory_pool_configurator(
                self._target_runner(draft=draft, dtype=dtype, tp=tp, **runner)
            )

    def _budgeted(self, draft, *, dtype, tp=1, unified=False):
        """Bytes per full token the target's budget adds for the draft pool."""
        with_draft = self._configurator(
            draft, dtype=dtype, tp=tp, enable_unified_memory=unified
        )
        if unified:
            self.assertEqual(with_draft._draft_swa_cell_bytes, 0)
            return with_draft._draft_pool_bytes_per_token()
        without = self._configurator(None, dtype=dtype, tp=tp)
        return with_draft._cell_size - without._cell_size

    def _draft_configurator(
        self, draft, *, dtype=BF16, owns_its_depth=False, window_layer_ids=None
    ):
        """The configurator a DSPARK draft worker builds its KV pool with."""
        from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
        from sglang.srt.model_executor.model_runner_components.layer_setup import (
            ModelLayerInfo,
        )
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        window = (
            draft.swa_attention_layer_ids
            if window_layer_ids is None
            else window_layer_ids
        )
        return KVCacheConfigurator(
            device="cpu",
            gpu_id=0,
            attn_dp_size=1,
            pp_size=1,
            pp_group=_make_model_runner(self).pp_group,
            model=None,
            model_config=draft,
            server_args=get_server_args(),
            kv_cache_dtype=dtype[0],
            model_dtype=torch.bfloat16,
            page_size=1,
            sliding_window_size=None,
            spec_algorithm=SpeculativeAlgorithm.DSPARK,
            is_draft_worker=True,
            post_capture_kv_active=False,
            draft_parallel_layout=None,
            is_hybrid_swa=True,
            is_hybrid_swa_compress=draft.is_hybrid_swa_compress,
            use_mla_backend=False,
            layer_info=ModelLayerInfo(
                start_layer=0,
                end_layer=self.NUM_LAYERS,
                num_effective_layers=self.NUM_LAYERS,
                swa_attention_layer_ids=list(window),
                full_attention_layer_ids=[
                    i for i in range(self.NUM_LAYERS) if i not in window
                ],
                draft_owns_its_depth=owns_its_depth,
            ),
            forward_stream=None,
            req_to_token_pool=None,
            sampling_params_pool=None,
            token_to_kv_pool_allocator=None,
            memory_pool_config=None,
        )

    def _pool_bytes(
        self, draft, *, dtype, tp, full_tokens, window_tokens, owns_its_depth=False
    ):
        """Bytes the draft pool builder allocates for these sizes, read off the
        pool's buffers. The extra page of rows each pool holds is left out: the
        budget leaves it to the --mem-fraction-static slack."""
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

        def allocated(full, window):
            with mock_cpu_env(kv_size=dtype[1], tp_size=tp):
                builder = self._draft_configurator(
                    draft, dtype=dtype, owns_its_depth=owns_its_depth
                )
                pool = builder._build_hybrid_swa_kv_pool(
                    full_max_total_num_tokens=full,
                    swa_max_total_num_tokens=window,
                    mha_pool_class=MHATokenToKVPool,
                )
            return sum(
                t.numel() * t.element_size()
                for sub_pool in (pool.full_kv_pool, pool.swa_kv_pool)
                for t in (*sub_pool.k_buffer, *sub_pool.v_buffer)
            )

        return allocated(full_tokens, window_tokens) - allocated(0, 0)

    def _allocated(
        self, draft, *, dtype, tp=1, at_full_capacity=False, owns_its_depth=False
    ):
        """Bytes per full token the draft pool builder allocates."""
        full_tokens = 512
        # Under unified virtual ids the draft sizes both sides to the id space.
        window_tokens = (
            full_tokens if at_full_capacity else int(full_tokens * self.RATIO)
        )
        return (
            self._pool_bytes(
                draft,
                dtype=dtype,
                tp=tp,
                full_tokens=full_tokens,
                window_tokens=window_tokens,
                owns_its_depth=owns_its_depth,
            )
            / full_tokens
        )

    def test_released_inkling2_draft_window_layers_are_priced_at_the_swa_ratio(self):
        """BUG REGRESSION. The budget only matched a draft whose architecture is
        InklingForConditionalGenerationMTP, which the released Inkling-2 draft is
        not, so it charged all five layers at full capacity."""
        draft = _inkling2_draft_model_config()
        self.assertEqual(
            draft.hf_config.architectures, ["Inkling2ForConditionalGenerationMTP"]
        )
        self.assertEqual(draft.full_attention_layer_ids, [2])
        self.assertEqual(draft.swa_attention_layer_ids, [0, 1, 3, 4])
        budgeted = self._budgeted(draft, dtype=self.BF16)
        self.assertEqual(budgeted, self._allocated(draft, dtype=self.BF16))
        # One full layer, and four window layers at the ratio, of 8 heads x (128 + 128).
        self.assertEqual(budgeted, 8 * 256 * 2 * (1 + 4 * self.RATIO))

    def test_window_layers_with_their_own_geometry_are_priced_as_allocated(self):
        """A compress layout builds its window layers with swa_num_key_value_heads,
        swa_head_dim and swa_v_head_dim, which may exceed or fall below the full
        layers'; the budget follows them, in the KV dtype in use."""
        geometries = {
            "larger window side": dict(swa=(16, 128, 128)),
            "smaller window side": dict(swa=(2, 64, 32)),
            "asymmetric K and V": dict(swa=(8, 64, 32), v=64),
            "same as the full layers": dict(swa=None),
        }
        for name, geometry in geometries.items():
            for dtype in (self.BF16, self.FP8):
                with self.subTest(window=name, dtype=dtype[0]):
                    draft = self._stand_in_draft(compress=True, **geometry)
                    self.assertEqual(
                        self._budgeted(draft, dtype=dtype),
                        self._allocated(draft, dtype=dtype),
                    )

    def test_window_geometry_is_not_priced_when_the_pool_is_not_built_with_it(self):
        draft = self._stand_in_draft(compress=False, swa=(16, 64, 32))
        self.assertEqual(
            self._budgeted(draft, dtype=self.BF16),
            self._allocated(draft, dtype=self.BF16),
        )

    def test_full_capacity_conditions_are_priced_as_allocated(self):
        """Unified virtual ids, and a draft that owns its depth, give the window
        pool a row per full-pool id; the budget charges that, geometry included."""
        for swa in (None, (16, 128, 128), (2, 64, 32)):
            draft = self._stand_in_draft(compress=True, swa=swa)
            budgeted = self._budgeted(draft, dtype=self.BF16, unified=True)
            for condition, allocated in (
                ("unified virtual ids", dict(at_full_capacity=True)),
                ("owns its depth", dict(owns_its_depth=True)),
            ):
                with self.subTest(swa=swa, condition=condition):
                    self.assertEqual(
                        budgeted, self._allocated(draft, dtype=self.BF16, **allocated)
                    )

    def test_pool_builder_gives_the_window_pool_full_capacity_under_the_shared_rule(
        self,
    ):
        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

        draft = self._stand_in_draft(compress=True)
        target_mapping = torch.arange(4)
        # (draft owns its depth, window layers on that depth, unified virtual ids,
        # window pool holds a row per full-pool id)
        cases = (
            (False, True, False, False),
            (False, True, True, True),
            (True, True, False, True),
            (True, True, True, True),
            (True, False, False, False),
            (True, False, True, False),
        )
        for owns_depth, has_window_layers, virtual_ids, at_full_capacity in cases:
            with self.subTest(
                owns_depth=owns_depth,
                has_window_layers=has_window_layers,
                virtual_ids=virtual_ids,
            ):
                builder = self._draft_configurator(
                    draft,
                    owns_its_depth=owns_depth,
                    window_layer_ids=None if has_window_layers else [],
                )
                allocator = SimpleNamespace(
                    has_window_pool=True,
                    hands_out_virtual_ids=virtual_ids,
                    full_to_swa_index_mapping=target_mapping,
                )
                pool = SWAKVPool(
                    size=32,
                    size_swa=16,
                    page_size=1,
                    dtype=torch.bfloat16,
                    head_num=2,
                    head_dim=8,
                    swa_attention_layer_ids=[0],
                    full_attention_layer_ids=[1],
                    device="cpu",
                    enable_memory_saver=False,
                )
                with mock_cpu_env():
                    builder._build_token_to_kv_pool_allocator(
                        sizes=SimpleNamespace(full_max_total_num_tokens=32),
                        token_to_kv_pool=pool,
                        is_compressed_kv_model=False,
                        req_to_token_pool=None,
                        token_to_kv_pool_allocator=allocator,
                    )
                self.assertEqual(pool.swa_uses_full_indices, at_full_capacity)
                if at_full_capacity:
                    # Every full-pool id, then the -1 sentinel that maps to -1.
                    self.assertEqual(
                        pool.full_to_swa_index_mapping.tolist(), [*range(33), -1]
                    )
                elif virtual_ids:
                    self.assertIsNone(pool.full_to_swa_index_mapping)
                else:
                    self.assertIs(pool.full_to_swa_index_mapping, target_mapping)

    def test_target_and_draft_pools_fill_the_available_bytes(self):
        """BUG REGRESSION. At the sizes the configurator picks, the target pools
        plus the draft pool the builder allocates must fit the available bytes,
        and use nearly all of them: an over-charge leaves memory idle, an
        under-charge overruns --mem-fraction-static."""
        released = _inkling2_draft_model_config()
        modes = {
            "ratio-sized window pool": dict(available=100_000_000),
            "request-capped window pool": dict(
                available=400_000_000,
                disable_radix_cache=True,
                chunked_prefill_size=4,
                sliding_window_size=1024,
                max_running_requests=8,
            ),
        }
        # At TP8 each rank holds one KV head, or two on the larger window side.
        drafts = {
            "released draft": released,
            "larger window side": self._stand_in_draft(
                compress=True, swa=(16, 128, 128)
            ),
            "smaller window side": self._stand_in_draft(compress=True, swa=(8, 64, 32)),
        }
        for mode, runner in modes.items():
            for name, draft in drafts.items():
                with self.subTest(mode=mode, draft=name):
                    available = runner["available"]
                    runner_kwargs = {
                        k: v for k, v in runner.items() if k != "available"
                    }
                    cfg = self._configurator(
                        draft, dtype=self.BF16, tp=8, **runner_kwargs
                    )
                    with mock_cpu_env(tp_size=8):
                        config = cfg.calculate_pool_sizes(available, 1)
                    mr = self._target_runner(tp=8, **runner_kwargs)
                    used = _actual_memory_used(mr, config) + self._pool_bytes(
                        draft,
                        dtype=self.BF16,
                        tp=8,
                        full_tokens=config.full_max_total_num_tokens,
                        window_tokens=config.swa_max_total_num_tokens,
                    )
                    self.assertLessEqual(used, available)
                    self.assertGreater(used, available * 0.99)

    def test_drafts_that_are_not_split_pools_keep_the_whole_cell(self):
        from sglang.srt.environ import envs
        from sglang.srt.mem_cache.kv_cache_configurator import pool_sizing as pool
        from sglang.srt.mem_cache.kv_cache_configurator import sizing_helpers
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        cell_size = self.NUM_LAYERS * 8 * (128 + 128) * 2
        target = self._target_runner()

        def sizes(*, draft=None, spec=None, dcp_size=1, hip=True, knob=True):
            draft_runner = self._draft_runner(
                target,
                draft or self._stand_in_draft(),
                dtype=torch.bfloat16,
                spec_algorithm=spec,
            )
            with (
                patch.object(sizing_helpers, "_is_hip", hip),
                envs.SGLANG_ROCM_ENABLE_DSPARK_HYBRID_DRAFT_KV_BUDGET.override(knob),
            ):
                return pool._dspark_hybrid_draft_cell_sizes(
                    draft_runner,
                    cell_size,
                    draft_tp=1,
                    dcp_size=dcp_size,
                    unified_virtual_ids=False,
                )

        # One full and four window layers of the same geometry.
        self.assertEqual(sizes(), (cell_size // 5, cell_size // 5 * 4))
        unsplit = (cell_size, 0)
        mla = self._stand_in_draft()
        mla.attention_arch = AttentionArch.MLA
        no_window = self._stand_in_draft()
        no_window.swa_attention_layer_ids = []
        gap = self._stand_in_draft()
        gap.swa_attention_layer_ids = [0, 1, 4]
        overlap = self._stand_in_draft()
        overlap.full_attention_layer_ids = [2, 3]
        for name, got in {
            "flag off": sizes(knob=False),
            "not ROCm": sizes(hip=False),
            "not DSPARK": sizes(spec=SpeculativeAlgorithm.DFLASH),
            "widened ids": sizes(dcp_size=2),
            "MLA draft": sizes(draft=mla),
            "no window layers": sizes(draft=no_window),
            "layer missing from the partition": sizes(draft=gap),
            "layer in both": sizes(draft=overlap),
        }.items():
            with self.subTest(name):
                self.assertEqual(got, unsplit)


class TestSWAPoolFloor(CustomTestCase):
    """An SWA pool below the prefill admission floor must fail here, not livelock
    the scheduler at warmup."""

    def _hybrid_swa_from_max_tokens(self, max_tokens, ratio, page_size, window):
        mr = _make_model_runner(
            self,
            is_hybrid_swa=True,
            full_attention_layer_ids=list(range(16)),
            swa_attention_layer_ids=list(range(16, 32)),
            swa_num_kv_heads=4,
            page_size=page_size,
            swa_full_tokens_ratio=ratio,
            sliding_window_size=window,
        )
        with mock_cpu_env():
            cfg = _make_configurator(mr)
            return cfg.calculate_pool_sizes_from_max_tokens(max_tokens, page_size)

    def test_hybrid_swa_rejects_single_page_pool(self):
        with self.assertRaisesRegex(ValueError, "cannot hold even one request"):
            self._hybrid_swa_from_max_tokens(
                max_tokens=4096, ratio=0.1, page_size=256, window=128
            )

    def _dsv4_sizes(self, max_tokens, page_size, unified=False):
        """Exercise the DSV4 size arithmetic without a full V4 model fixture:
        _compute_dsv4_sizes reads only these attributes."""
        from sglang.srt.mem_cache.kv_cache_configurator import DSV4PoolConfigurator

        cfg = object.__new__(DSV4PoolConfigurator)
        cfg.swa_ratio = 0.1
        cfg.sliding_window_size = 128
        cfg.ring_sizes = {4: 8}
        cfg.c4_shrink_factor = 1
        cfg._unified = unified
        cfg.operator_swa_ratio = None
        cfg.swa_cap_tokens = None
        cfg.swa_prefix_tails = 0
        return cfg._compute_dsv4_sizes(max_tokens, page_size)

    def test_dsv4_rejects_single_page_pool(self):
        # DeepSeek-V4-Flash defaults (page 256, ratio 0.1): int(4096 * 0.1) aligns
        # down to one page, below the 128 + 256 floor.
        with self.assertRaisesRegex(ValueError, "cannot hold even one request"):
            self._dsv4_sizes(max_tokens=4096, page_size=256)

    def test_dsv4_token_cap_never_grows_total_footprint(self):
        """Capping the budget-derived token count must not grow the total footprint."""
        cfg = self._dsv4_configurator_for_budget()
        page_size = 128
        budget = 256 * (1 << 30)
        base = cfg.calculate_pool_sizes(budget, page_size)
        base_bytes = self._dsv4_total_bytes(cfg, base.max_total_num_tokens)
        self.assertLessEqual(base_bytes, budget)
        for numerator in (999, 900, 500, 100, 1):
            capped_tokens = (
                base.max_total_num_tokens * numerator // 1000 // page_size * page_size
            )
            if capped_tokens <= 0:
                continue
            capped = cfg.calculate_pool_sizes_from_max_tokens(capped_tokens, page_size)
            capped_bytes = self._dsv4_total_bytes(cfg, capped.max_total_num_tokens)
            with self.subTest(numerator=numerator):
                self.assertLessEqual(capped_bytes, base_bytes)

    # White-box 671B-class shape: the byte arithmetic runs without a model fixture.
    def _dsv4_configurator_for_budget(self):
        from sglang.srt.mem_cache.kv_cache_configurator import DSV4PoolConfigurator

        cfg = object.__new__(DSV4PoolConfigurator)
        cfg.qk_nope_head_dim, cfg.qk_rope_head_dim = 128, 64
        cfg.attn_head_dim = 192
        cfg.indexer_head_dim = 128
        cfg.num_layers_total = 61
        # Every layer owns both a c4 and a c128 store: an upper bound, not a model.
        cfg.stage_owner_layers = {4: list(range(61)), 128: list(range(61))}
        cfg.ring_sizes = {4: 8, 128: 128}
        cfg._swa_ring_size = 128
        cfg._spec_infl = 1.0
        cfg.context_len = 65536
        cfg.bytes_per_full_token = 576.0
        cfg.requested_max_running_requests_per_worker = None
        cfg.swa_ratio = 0.1
        cfg.sliding_window_size = 4096
        cfg.page_size = 128
        cfg.c4_shrink_factor = 1
        cfg.online_c128_mtp_max_draft_tokens = 0
        cfg.disaggregation_mode = None
        cfg.disaggregation_decode_extra_slots = 0
        cfg._unified = True
        cfg.operator_swa_ratio = None
        cfg.swa_cap_tokens = None
        cfg.swa_prefix_tails = 0
        cfg.request_window_bytes = 0
        cfg.bytes_per_swa_token = 0.0
        cfg._unified_fp8 = False
        cfg._dspark_draft_on_bf16 = False
        # object.__new__ skips __init__; bf16 unified row is 2B * latent
        cfg._unified_row_bytes = cfg.attn_head_dim * 2
        return cfg

    # Token pool plus the request-scoped fixed pools, sized from the
    # concurrency resolve_max_num_reqs derives from this token count.
    def _dsv4_total_bytes(self, cfg, tokens):
        estimated = max(min(int(tokens / cfg.context_len * 512), 4096), 2048)
        max_running_requests = min(estimated, tokens // 2)
        return int(
            tokens * cfg.bytes_per_full_token
            + cfg._fixed_swa_bytes(max_running_requests)
            + cfg._fixed_c4_state_bytes(max_running_requests)
            + cfg._get_c128_state_fixed_bytes(max_running_requests)
            + cfg._get_c2_state_fixed_bytes(max_running_requests)
        )


class TestDSV4LowRatioBudget(CustomTestCase):
    """Price the real CPU tensors built by the FlashMLA pool factories.

    These tests select an already-supported layout at the device boundary; they
    exercise allocation and sizing, not whether a CPU can run the GPU readers.
    """

    @contextlib.contextmanager
    def _planner(
        self,
        layout,
        option,
        page_size,
        index_page_size,
        ratios,
        sources,
    ):
        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
        from sglang.srt.mem_cache.kv_cache_configurator import (
            pool_sizing as pool_configurator,
        )

        mr = _make_model_runner(
            self,
            num_layers=len(ratios),
            page_size=page_size,
            is_hybrid_swa=True,
            sliding_window_size=128,
            max_running_requests=2,
        )
        _publish_config(
            self,
            dsv4_attn_backend="flashmla",
            enable_encoder_swa_bounded_replay=False,
            page_size=page_size,
            max_running_requests=2,
            speculative_algorithm=None,
            speculative_num_draft_tokens=None,
            speculative_dspark_block_size=None,
            disaggregation_mode="null",
            disaggregation_decode_extra_slots=0,
            chunked_prefill_size=None,
            enable_hisparse=False,
        )
        mr.server_args = get_server_args()
        mr.kv_cache_dtype_str = "fp8_e4m3"
        mr.model_config.qk_nope_head_dim = 448
        mr.model_config.qk_rope_head_dim = 64
        mr.model_config.index_head_dim = 128
        mr.model_config.compress_ratios = ratios
        mr.model_config.mla_layer_ids = []
        mr.model_config.window_size = 128
        mr.model_config.hf_config.architectures = ["DeepseekV4ForCausalLM"]
        mr.model_config.hf_config.kv_source_layer_ids = sources
        module = "sglang.srt.mem_cache.deepseek_v4_memory_pool"
        with (
            patch(
                f"{module}.select_dsv4_kv_layout",
                return_value=(KVLayout(layout), option),
            ),
            patch(f"{module}.DSV41_INDEX_PAGE_SIZE", index_page_size),
        ):
            planner = pool_configurator.create_memory_pool_configurator(mr)
            # Isolate global KV and its request-scoped pair state. SWA's existing
            # ratio/cap/replay tests above cover its separate budget contract.
            planner.swa_cap_tokens = 0
            planner.request_window_bytes = 0
            planner.bytes_per_full_token = planner._get_bytes_per_full_token()
            yield planner

    def _allocated_bytes(self, planner, full_tokens, layout, option):
        import torch

        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
        from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
            DeepSeekV4SingleKVPool,
            DeepSeekV4TokenToKVPool,
        )

        # Run the production factories, including their page rounding and
        # dummy pages, without allocating unrelated SWA or model weights.
        pool = object.__new__(DeepSeekV4TokenToKVPool)
        pool._unified_kv = False
        pool.uniform_fp8 = False
        pool.compressed_pool_configs = {}
        pool.sources_by_ratio = planner.stage_owner_layers
        pool.full_size = full_tokens
        pool.qk_nope_head_dim = 448
        pool.qk_rope_head_dim = 64
        pool.indexer_head_dim = 128
        pool.kv_layout = KVLayout(layout)
        pool.compressed_kv_layout_option = option
        pool.device = "cpu"
        pool.num_req_slots = planner.requested_max_running_requests_per_worker + 1
        pool._init_compressed_pools(
            stage_ratios=planner.stage_compress_ratios,
            page_size=planner.page_size,
            dtype=torch.float8_e4m3fn,
            device="cpu",
            enable_memory_saver=False,
            enable_hisparse=False,
            kv_pool_cls=DeepSeekV4SingleKVPool,
        )
        main = sum(b.nbytes for p in pool.kv_pools.values() for b in p.kv_buffer)
        index = sum(
            b.nbytes
            for p in pool.index_pools.values()
            for b in p.contiguous_page_row_buffers()
        )
        state = sum(
            pool._make_pair_state_pool(False).kv_score_buffer.kv_score.nbytes
            for _ in pool.sources_by_ratio.get(2, ())
        )
        return main, index, state

    def test_low_ratio_coefficient_matches_allocated_growth(self):
        for layout, option in (("v4", None), ("v41", "fp8"), ("v41", None)):
            with (
                self.subTest(layout=layout, option=option),
                self._planner(
                    layout, option, 256, 128, [2, 2, 2, 1], [0, 1, 2, 3]
                ) as planner,
            ):
                # V4 page padding, V41 FP8, and default V41 FP4 pricing.
                small = self._allocated_bytes(planner, 0, layout, option)
                large = self._allocated_bytes(planner, 512, layout, option)
                self.assertEqual(
                    planner.bytes_per_full_token * 512, sum(large) - sum(small)
                )
                self.assertEqual(small[2], large[2])

    def test_low_ratio_capacity_matches_allocated_page_boundaries(self):
        # At full page 128 / ratio 2, 256 tokens plus both reserved pages
        # need 320 index slots, rounded up to 384. The one-byte-under check
        # catches omitting that rounding as well as omitting reserved pages.
        for page, tokens in ((256, 512), (128, 256)):
            with (
                self.subTest(page=page, tokens=tokens),
                self._planner(
                    "v41", "fp4", page, 128, [2, 2, 2, 1], [0, 1, 2, 3]
                ) as planner,
            ):
                budget = sum(self._allocated_bytes(planner, tokens, "v41", "fp4"))
                config = planner.calculate_pool_sizes(budget, page)
                self.assertEqual(config.max_total_num_tokens, tokens)
                smaller = planner.calculate_pool_sizes(budget - 1, page)
                self.assertEqual(smaller.max_total_num_tokens, tokens - page)


class TestHybridSWADefaultFloor(CustomTestCase):
    BUDGET_5090 = 5_693_882_368

    def _make_inkling_runner(
        self,
        *,
        explicit_ratio=None,
        disable_radix_cache=False,
        max_running_requests=None,
        max_total_tokens=None,
        context_length=None,
        chunked_prefill_size=4096,
        kv_cache_dtype="auto",
        full_layers=8,
        swa_layers=40,
        sliding_window_size=1023,
        page_size=128,
        default_ratio=0.1,
    ):
        from sglang.srt.arg_groups.overrides import declare_resolution
        from sglang.srt.runtime_context import get_context
        from sglang.srt.server_args import ServerArgs

        mr = _make_model_runner(
            self,
            num_kv_heads=8,
            head_dim=128,
            v_head_dim=128,
            num_layers=full_layers + swa_layers,
            is_hybrid_swa=True,
            full_attention_layer_ids=list(range(full_layers)),
            swa_attention_layer_ids=list(range(full_layers, full_layers + swa_layers)),
            swa_num_kv_heads=8,
            swa_head_dim=128,
            swa_v_head_dim=128,
            sliding_window_size=sliding_window_size,
            page_size=page_size,
        )
        mr.kv_cache_dtype_str = kv_cache_dtype

        sa = ServerArgs(
            model_path="dummy",
            swa_full_tokens_ratio=explicit_ratio,
            page_size=page_size,
            disable_radix_cache=disable_radix_cache,
            chunked_prefill_size=chunked_prefill_size,
            max_running_requests=max_running_requests,
            max_total_tokens=max_total_tokens,
            context_length=context_length,
            kv_cache_dtype=kv_cache_dtype,
        )
        sa.resolve_once()
        if explicit_ratio is None:
            declare_resolution(
                sa, "inkling_overrides", swa_full_tokens_ratio=default_ratio
            )
        get_context().set_server_args(sa)
        mr.server_args = sa
        return mr

    def test_budget_scaling_bf16_mxfp8_and_large_gpu(self):
        import torch

        from sglang.srt.runtime_context import override_platform

        mr = self._make_inkling_runner()
        with mock_cpu_env(kv_size=2, swa_eviction_interval=128):
            config = _make_configurator(mr).calculate_pool_sizes(self.BUDGET_5090, 128)
        used = _actual_memory_used(mr, config)
        self.assertLessEqual(used, self.BUDGET_5090)
        self.assertGreater(used, self.BUDGET_5090 * 0.995)
        self.assertGreaterEqual(config.full_max_total_num_tokens, 8 * 9216)
        self.assertGreaterEqual(config.swa_max_total_num_tokens, 8 * 2304)

        mr_mxfp8 = self._make_inkling_runner(kv_cache_dtype="mxfp8")
        with (
            mock_cpu_env(kv_size=1, swa_eviction_interval=128),
            patch(
                "torch._utils._element_size",
                side_effect=lambda dt: 2 if dt == torch.bfloat16 else 1,
            ),
            override_platform(is_sm120=True, is_sm90=False, is_sm100=False),
        ):
            cfg_mxfp8 = _make_configurator(mr_mxfp8)
            config_mxfp8 = cfg_mxfp8.calculate_pool_sizes(self.BUDGET_5090, 128)
        used_mxfp8 = (
            config_mxfp8.full_max_total_num_tokens * cfg_mxfp8._full_cell_bytes()
            + config_mxfp8.swa_max_total_num_tokens * cfg_mxfp8._swa_cell_bytes()
        )
        self.assertLessEqual(used_mxfp8, self.BUDGET_5090)
        self.assertGreater(config_mxfp8.full_max_total_num_tokens, 131_072)
        self.assertGreaterEqual(config_mxfp8.swa_max_total_num_tokens, 12 * 2304)

        mr_large = self._make_inkling_runner(chunked_prefill_size=8192)
        with mock_cpu_env(kv_size=2, swa_eviction_interval=128):
            large = _make_configurator(mr_large).calculate_pool_sizes(
                100 * (1 << 30), 128
            )
        self.assertEqual(large.full_max_total_num_tokens, 2_184_448)
        self.assertEqual(large.swa_max_total_num_tokens, 218_368)

    def test_floor_skip_guards_and_caps(self):
        from sglang.srt.runtime_context import (
            get_context,
            is_swa_ratio_caller_supplied,
        )

        # Explicit ratio, context/token limits, unchunked prefill, and low concurrency cap preserve base split.
        for kwargs, expected in (
            (dict(explicit_ratio=0.1), (115_840, 11_520)),
            (dict(explicit_ratio=0.3), (69_504, 20_736)),
            (dict(context_length=98_304), (115_840, 11_520)),
            (dict(max_total_tokens=9_216), (115_840, 11_520)),
            (dict(chunked_prefill_size=-1), (115_840, 11_520)),
            (dict(max_running_requests=4), (115_840, 11_520)),
        ):
            with self.subTest(**kwargs):
                mr = self._make_inkling_runner(**kwargs)
                with mock_cpu_env(kv_size=2, swa_eviction_interval=128):
                    cfg = _make_configurator(mr).calculate_pool_sizes(
                        self.BUDGET_5090, 128
                    )
                self.assertEqual(
                    (cfg.full_max_total_num_tokens, cfg.swa_max_total_num_tokens),
                    expected,
                )

        mr_override = self._make_inkling_runner()
        self.assertFalse(is_swa_ratio_caller_supplied())
        get_context().override("test", swa_full_tokens_ratio=0.1)
        self.assertTrue(is_swa_ratio_caller_supplied())
        with mock_cpu_env(kv_size=2, swa_eviction_interval=128):
            perm = _make_configurator(mr_override).calculate_pool_sizes(
                self.BUDGET_5090, 128
            )
        self.assertEqual(
            (perm.full_max_total_num_tokens, perm.swa_max_total_num_tokens),
            (115_840, 11_520),
        )

        # Radix off lowers per-request SWA while still covering retained window + overlap lag.
        mr_radix = self._make_inkling_runner(disable_radix_cache=False)
        with mock_cpu_env(kv_size=2, swa_eviction_interval=128):
            with_radix = _make_configurator(mr_radix).calculate_pool_sizes(
                self.BUDGET_5090, 128
            )
        mr_no_radix = self._make_inkling_runner(disable_radix_cache=True)
        with mock_cpu_env(kv_size=2, swa_eviction_interval=128):
            no_radix = _make_configurator(mr_no_radix).calculate_pool_sizes(
                self.BUDGET_5090, 128
            )
        self.assertLess(
            no_radix.swa_max_total_num_tokens, with_radix.swa_max_total_num_tokens
        )
        self.assertGreater(
            no_radix.full_max_total_num_tokens, with_radix.full_max_total_num_tokens
        )

        mr_small_chunk = self._make_inkling_runner(
            disable_radix_cache=True, chunked_prefill_size=512
        )
        with mock_cpu_env(kv_size=2, swa_eviction_interval=128):
            small_cfg = _make_configurator(mr_small_chunk).calculate_pool_sizes(
                460 * (1 << 20), 128
            )
        self.assertGreaterEqual(small_cfg.swa_max_total_num_tokens, 2_304)

    def test_pp_consistency_and_budget_shrink_monotonicity(self):
        stage0_budget = 640 * (1 << 20)
        stage1_budget = 600 * (1 << 20)
        mr0 = self._make_inkling_runner(
            full_layers=3, swa_layers=8, chunked_prefill_size=8192
        )
        mr1 = self._make_inkling_runner(
            full_layers=5, swa_layers=8, chunked_prefill_size=8192
        )
        with mock_cpu_env(kv_size=2, swa_eviction_interval=128):
            cfg0, cfg1 = _make_configurator(mr0), _make_configurator(mr1)
            s0 = cfg0.calculate_pool_sizes(stage0_budget, 128)
            s1 = cfg1.calculate_pool_sizes(stage1_budget, 128)
            synced_full = min(s0.max_total_num_tokens, s1.max_total_num_tokens)
            s0 = cfg0.calculate_pool_sizes_from_max_tokens(synced_full, 128)
            s1 = cfg1.calculate_pool_sizes_from_max_tokens(synced_full, 128)
        self.assertEqual(s0.swa_max_total_num_tokens, s1.swa_max_total_num_tokens)
        self.assertLessEqual(_actual_memory_used(mr0, s0), stage0_budget)
        self.assertLessEqual(_actual_memory_used(mr1, s1), stage1_budget)

        mr = self._make_inkling_runner()
        prev = None
        for budget in (
            30 * (1 << 30),
            28_130 * (1 << 20),
            self.BUDGET_5090,
            self.BUDGET_5090 - (1 << 20),
        ):
            with mock_cpu_env(kv_size=2, swa_eviction_interval=128):
                cur = _make_configurator(mr).calculate_pool_sizes(budget, 128)
            self.assertLessEqual(_actual_memory_used(mr, cur), budget)
            if prev is not None:
                self.assertLessEqual(
                    cur.full_max_total_num_tokens, prev.full_max_total_num_tokens
                )
                self.assertLessEqual(
                    cur.swa_max_total_num_tokens, prev.swa_max_total_num_tokens
                )
            prev = cur

    def test_idle_prefix_hit_admission(self):
        from array import array
        from unittest.mock import MagicMock

        import torch

        from sglang.srt.managers.req import Req
        from sglang.srt.managers.scheduler_components.decode_token_estimator import (
            DecodeTokenEstimator,
        )
        from sglang.srt.managers.scheduler_components.prefill_admission import (
            AddReqResult,
            PrefillAdder,
        )
        from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
        from sglang.srt.mem_cache.base_prefix_cache import InsertParams
        from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
        from sglang.srt.mem_cache.radix_cache import RadixKey
        from sglang.srt.mem_cache.unified_cache.components import ComponentType
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
        from sglang.srt.sampling.sampling_params import SamplingParams
        from sglang.test.tree_slots import tree_slots_of

        cases = (
            (
                "inkling_uncapped_1152mib",
                dict(),
                1_152 * (1 << 20),
                None,
                128,
                1023,
                4096,
                1024,
                5120,
                128,
            ),
            (
                "gpt_oss_capped_8192",
                dict(
                    full_layers=12,
                    swa_layers=12,
                    sliding_window_size=127,
                    page_size=64,
                    chunked_prefill_size=8_192,
                    default_ratio=0.8,
                ),
                None,
                8_192,
                64,
                127,
                8_192,
                128,
                8_100,
                1,
            ),
        )
        for (
            label,
            runner_kwargs,
            budget,
            cap,
            ps,
            window,
            chunk,
            hit_len,
            prompt_len,
            max_new,
        ) in cases:
            with self.subTest(case=label):
                mr = self._make_inkling_runner(**runner_kwargs)
                with mock_cpu_env(kv_size=2, swa_eviction_interval=ps):
                    cfg = _make_configurator(mr)
                    pool_cfg = (
                        cfg.calculate_pool_sizes(budget, ps)
                        if cap is None
                        else cfg.calculate_pool_sizes_from_max_tokens(cap, ps)
                    )
                    kvcache = MagicMock(
                        spec=BaseSWAKVPool,
                        full_kv_pool=None,
                        swa_kv_pool=None,
                        swa_req_ring_size=None,
                    )
                    alloc = SWATokenToKVPoolAllocator(
                        size=pool_cfg.full_max_total_num_tokens,
                        size_swa=pool_cfg.swa_max_total_num_tokens,
                        page_size=ps,
                        dtype=torch.bfloat16,
                        device="cpu",
                        kvcache=kvcache,
                        need_sort=False,
                    )
                    kvcache.full_to_swa_index_mapping = alloc.full_to_swa_index_mapping
                    kvcache.translate_loc_from_full_to_swa.side_effect = lambda loc: (
                        kvcache.full_to_swa_index_mapping[loc]
                    )
                    req_pool = ReqToTokenPool(
                        size=4,
                        row_width=pool_cfg.full_max_total_num_tokens,
                        device="cpu",
                        enable_memory_saver=False,
                    )
                    cache = UnifiedRadixCache(
                        CacheInitParams(
                            disable=False,
                            tree_core_backend="python",
                            req_to_token_pool=req_pool,
                            token_to_kv_pool_allocator=alloc,
                            page_size=ps,
                            sliding_window_size=window,
                            tree_slots=tree_slots_of(
                                (ComponentType.FULL, ComponentType.SWA), window=window
                            ),
                        )
                    )
                    prompt = array("q", range(10_000, 10_000 + prompt_len))
                    zeros = torch.tensor([0], dtype=torch.int64)
                    lens = torch.tensor([hit_len], dtype=torch.int64)
                    kv_ids = alloc.alloc_extend(
                        prefix_lens=zeros,
                        prefix_lens_cpu=zeros,
                        seq_lens=lens,
                        seq_lens_cpu=lens,
                        last_loc=torch.tensor([-1], dtype=torch.int64),
                        extend_num_tokens=hit_len,
                    )
                    cache.insert(
                        InsertParams(key=RadixKey(prompt[:hit_len]), value=kv_ids)
                    )
                    adder = PrefillAdder(
                        page_size=ps,
                        tree_cache=cache,
                        token_to_kv_pool_allocator=alloc,
                        running_batch=SimpleNamespace(reqs=[]),
                        estimator=DecodeTokenEstimator.fixed(0.7),
                        rem_input_tokens=16_384,
                        rem_chunk_tokens=chunk,
                        max_running_requests=16,
                    )
                    req = Req(
                        rid=f"idle-hit-{label}",
                        origin_input_text="",
                        origin_input_ids=prompt,
                        sampling_params=SamplingParams(max_new_tokens=max_new),
                    )
                    req.init_next_round_input(cache)
                    res = adder.add_one_req(
                        req, has_chunked_req=False, truncation_align_size=None
                    )
                    self.assertNotEqual(res, AddReqResult.NO_TOKEN)
                    self.assertIn(req, adder.can_run_list)
                    self.assertGreater(req.extend_len, 0)


if __name__ == "__main__":
    unittest.main()
