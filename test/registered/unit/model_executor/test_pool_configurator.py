"""CPU-only tests for pool_configurator.py: available_bytes -> MemoryPoolConfig."""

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
    override_platform,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.pool_configurator_fixtures import (
    configure_dsa_model as _configure_dsa_model,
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
    from sglang.srt.model_executor.pool_configurator import (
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
    mr.spec_aux_config.eagle_draft_num_layers = 1
    mr.spec_aux_config.eagle_draft_swa_num_layers = 1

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
        mr.spec_aux_config.eagle_draft_num_layers = draft_layers
        mr.spec_aux_config.eagle_draft_swa_num_layers = draft_swa_layers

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

    def _nvfp4_swa_pool_sizes(
        self,
        *,
        prefill="trtllm_mha",
        recipe="nvfp4",
        swa_dtype="auto",
        hf_text_config=None,
        draft_dtype=None,
        draft_model_config=None,
        draft_swa_layers=0,
        **layout,
    ):
        """Size two full and three sliding-window layers with a 100 MB budget."""
        from sglang.srt.server_args import ServerArgs

        layout = {"num_kv_heads": 4, "head_dim": 64, **layout}
        mr = _make_model_runner(
            self,
            is_hybrid_swa=True,
            full_attention_layer_ids=[0, 1],
            swa_attention_layer_ids=[2, 3, 4],
            page_size=16,
            **layout,
        )
        mr.kv_cache_dtype = torch.float4_e2m1fn_x2
        _publish_config(self, swa_kv_cache_dtype=swa_dtype)
        mr.kv_cache_dtype_str = recipe
        mr.device = "cpu"
        mr.server_args = ServerArgs(
            model_path="dummy",
            attention_backend="trtllm_mha",
            prefill_attention_backend=prefill,
        )

        mr.draft_attn_tp_size = 2
        if hf_text_config is not None:
            mr.model_config.hf_text_config = SimpleNamespace(**hf_text_config)
            mr.model_config.attention_chunk_size = hf_text_config.get(
                "attention_chunk_size"
            )
            mr.model_config.num_attention_heads = hf_text_config.get(
                "num_attention_heads", 48
            )
        if draft_dtype is not None or draft_model_config is not None:
            mr.spec_algorithm.is_eagle.return_value = True
            mr.spec_algorithm.is_none.return_value = False
            mr.spec_aux_config.eagle_draft_num_layers = 1 + draft_swa_layers
            mr.spec_aux_config.eagle_draft_swa_num_layers = draft_swa_layers
            mr.spec_aux_config.draft_model_config = draft_model_config

        with (
            mock_cpu_env(kv_size=1),
            override_platform(is_sm100=True),
            get_spec().override(speculative_draft_kv_cache_dtype=draft_dtype),
            patch(
                "torch._utils._element_size", side_effect=lambda dtype: dtype.itemsize
            ),
            # Exercise the real NVFP4 recipe with CPU scale buffers.
            patch(
                "sglang.srt.model_executor.pool_configurator.is_float4_e2m1fn_x2",
                side_effect=lambda dtype: dtype == torch.float4_e2m1fn_x2,
            ),
        ):
            return _make_configurator(mr).calculate_pool_sizes(
                100_000_000, page_size=16
            )

    def _check_nvfp4_budget(
        self, config, draft_bytes=0, draft_swa_bytes=0, swa_row=288
    ):
        # K and V each store 4 x 64 values at 4 bits plus a byte per 16 values.
        row = 288
        used = config.full_max_total_num_tokens * (
            2 * row + draft_bytes
        ) + config.swa_max_total_num_tokens * (3 * swa_row + draft_swa_bytes)
        self.assertLessEqual(used, 100_000_000)
        self.assertGreater(used, 99_000_000)

    def test_nvfp4_prices_each_sub_pool_with_the_fp4_method(self):
        """Charge packed data and native block scales in both pools."""
        self._check_nvfp4_budget(self._nvfp4_swa_pool_sizes())

    def test_nvfp4_rejects_sliding_window_layout_unlike_full(self):
        """Both FP4 sub-pools are allocated with the full-attention layout, so a
        sliding-window layout that differs (Step3p5's head count, Gemma 4's
        head_dim) is rejected instead of priced at a size it won't get."""
        for layout in (
            {"swa_num_kv_heads": 2},
            {"swa_head_dim": 128, "swa_v_head_dim": 128},
            {"is_hybrid_swa_compress": True},
        ):
            with self.subTest(**layout):
                with self.assertRaisesRegex(NotImplementedError, "head layout"):
                    self._nvfp4_swa_pool_sizes(**layout)

    def test_nvfp4_rejects_unsupported_attention(self):
        """A matching full/SWA layout can still require an unavailable kernel
        or attention semantics the native kernel cannot represent."""
        for layout, message in (
            (dict(head_dim=128, v_head_dim=64), "head dimension"),
            (dict(head_dim=192, v_head_dim=192), "head dimension"),
            (dict(hf_text_config=dict(attention_chunk_size=64)), "chunk-local"),
            (dict(hf_text_config=dict(attn_logit_softcapping=10)), "softcap"),
            (
                dict(hf_text_config=dict(num_attention_heads_per_layer=[64] * 5)),
                "query head counts",
            ),
        ):
            with (
                self.subTest(**layout),
                self.assertRaisesRegex(NotImplementedError, message),
            ):
                self._nvfp4_swa_pool_sizes(**layout)

    def test_nvfp4_rejects_non_native_attention(self):
        """Only native NVFP4 attention reads the hybrid SWA pool: FlashInfer
        dequant-workspace prefill (SM120, or the flashinfer prefill backend)
        and recipes without native FP4 access (fp4_mx_block16) are rejected."""
        for flags in (
            {"prefill": "flashinfer"},
            {"recipe": "fp4_mx_block16"},
        ):
            with self.subTest(**flags):
                with self.assertRaisesRegex(NotImplementedError, "native FP4"):
                    self._nvfp4_swa_pool_sizes(**flags)

    def test_nvfp4_rejects_per_layer_query_heads(self):
        """The native NVFP4 output buffer has one query head count, so a model
        whose layers differ (Laguna: 48 full, 64 sliding-window) is rejected."""
        with self.assertRaisesRegex(NotImplementedError, "query head counts"):
            self._nvfp4_swa_pool_sizes(
                hf_text_config={"num_attention_heads_per_layer": [48, 48, 64, 64, 64]}
            )
        # Uniform per-layer heads are fine.
        self._nvfp4_swa_pool_sizes(
            hf_text_config={"num_attention_heads_per_layer": [48] * 5}
        )

    def test_nvfp4_rejects_step3p5_sliding_window_query_heads(self):
        """Step3p5 reads its sliding-window query heads from
        attention_other_setting. With the same KV layout on both pools but 64
        full and 96 sliding-window query heads, the check must still reject."""
        with self.assertRaisesRegex(NotImplementedError, "query head counts"):
            self._nvfp4_swa_pool_sizes(
                hf_text_config={
                    "num_attention_heads": 64,
                    "attention_other_setting": {"num_attention_heads": 96},
                }
            )
        # Matching query heads are fine.
        self._nvfp4_swa_pool_sizes(
            hf_text_config={
                "num_attention_heads": 64,
                "attention_other_setting": {"num_attention_heads": 64},
            }
        )

    def test_nvfp4_prices_bf16_draft_at_its_own_dtype(self):
        """A BF16 EAGLE draft under an FP4 target allocates 2 bytes per element,
        so the sizer charges its full-layer rows at that rate, not the target's
        FP4 rate."""
        self._check_nvfp4_budget(
            self._nvfp4_swa_pool_sizes(draft_dtype="bf16"), 4 * (64 + 64) * 2
        )

    def test_nvfp4_prices_draft_at_its_own_geometry(self):
        """A 16-head draft sharded over two ranks owns 8 heads per rank,
        even when it inherits the target's NVFP4 recipe."""
        draft = SimpleNamespace(
            attention_arch=AttentionArch.MHA,
            head_dim=128,
            v_head_dim=128,
            swa_head_dim=128,
            swa_v_head_dim=128,
            get_num_kv_heads=lambda tp_size: 16 // tp_size,
            get_swa_num_kv_heads=lambda tp_size: 16 // tp_size,
        )
        # A mixed target has 512-byte FP8 window rows. Only an inherited
        # NVFP4 draft also mixes dtypes. Explicit drafts keep their own dtype.
        for swa_dtype, dtype, full_bytes, swa_bytes in (
            ("auto", "fp8_e4m3", 2048, 2048),
            ("auto", None, 1152, 1152),
            ("fp8_e4m3", None, 1152, 2048),
            ("fp8_e4m3", "bf16", 4096, 4096),
            ("fp8_e4m3", "fp8_e4m3", 2048, 2048),
        ):
            with self.subTest(swa_dtype=swa_dtype, dtype=dtype):
                config = self._nvfp4_swa_pool_sizes(
                    swa_dtype=swa_dtype,
                    draft_dtype=dtype,
                    draft_model_config=draft,
                    draft_swa_layers=1,
                )
                self._check_nvfp4_budget(
                    config,
                    full_bytes,
                    swa_bytes,
                    swa_row=288 if swa_dtype == "auto" else 512,
                )

    def test_mxfp8_target_plain_fp8_draft_excludes_block_scales(self):
        """MXFP8 and FP8 E4M3 share a torch dtype but only MXFP8 allocates scales."""
        mr = self._make_swa_runner(full_layers=1, swa_layers=1)
        mr.kv_cache_dtype_str = "mxfp8"
        mr.kv_cache_dtype = torch.float8_e4m3fn
        mr.spec_algorithm.is_eagle.return_value = True
        mr.spec_algorithm.is_none.return_value = False
        mr.spec_aux_config.eagle_draft_num_layers = 1
        mr.spec_aux_config.eagle_draft_swa_num_layers = 0
        with (
            mock_cpu_env(kv_size=1),
            get_spec().override(speculative_draft_kv_cache_dtype="fp8_e4m3"),
            patch(
                "sglang.srt.model_executor.pool_configurator.mxfp8_kv_via_bf16",
                return_value=False,
            ),
        ):
            cfg = _make_configurator(mr)
            self.assertEqual(cfg._full_cell_bytes(), 528 + 512)

    def test_request_cap_rounds_down_to_whole_pages(self):
        """Both pools must be page aligned when a user limit truncates the window."""
        mr = self._spec_swa_runner(page_size=4, disable_overlap_schedule=True)
        with mock_cpu_env():
            config = _make_configurator(mr).calculate_pool_sizes_from_max_tokens(
                31, page_size=4
            )
        self.assertEqual(config.full_max_total_num_tokens, 28)
        self.assertEqual(config.swa_max_total_num_tokens, 28)

    @patch(
        "sglang.srt.mem_cache.kv_cache_configurator.calculate_mla_kv_cache_dim",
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
        if draft_swa_layers or draft_full_layers:
            mr.spec_algorithm.is_eagle.return_value = True
            mr.spec_algorithm.is_none.return_value = False
            mr.spec_aux_config.eagle_draft_num_layers = (
                draft_swa_layers + draft_full_layers
            )
            mr.spec_aux_config.eagle_draft_swa_num_layers = draft_swa_layers
            mr.spec_aux_config.draft_model_config = draft_model_config
        mr.kv_cache_dtype = torch.float8_e4m3fn
        mr.model_dtype = torch.bfloat16
        _publish_config(self, kv_cache_dtype_skip_layers=skip_layers)
        with (
            mock_cpu_env(),
            patch(
                "torch._utils._element_size",
                side_effect=lambda dtype: 2 if dtype == torch.bfloat16 else 1,
            ),
        ):
            from sglang.srt.model_executor.pool_configurator import (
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
                with patch(
                    "sglang.srt.model_executor.pool_configurator."
                    "_eagle_draft_kv_cache_dtype",
                    return_value=torch.bfloat16,
                ):
                    config = self._pool_sizes(
                        skip_layers, draft_swa_layers=2, draft_full_layers=1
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

    def test_eagle_does_not_exceed_budget(self):
        """Total memory (target + draft KV cache) must not exceed available."""
        available = 10_000_000
        num_layers = 32
        eagle_draft_num_layers = 4

        mr = _make_model_runner(self, num_layers=num_layers)
        mr.spec_algorithm.is_eagle.return_value = True
        mr.spec_algorithm.is_standalone.return_value = False
        mr.spec_algorithm.is_none.return_value = False
        mr.spec_aux_config.eagle_draft_num_layers = eagle_draft_num_layers

        with mock_cpu_env():
            cfg = _make_configurator(mr)
            config = cfg.calculate_pool_sizes(available, 1)

        full_pt = _full_per_token(mr)
        total_layers = num_layers + eagle_draft_num_layers
        used = config.max_total_num_tokens * full_pt * total_layers
        self.assertLessEqual(used, available)

    @patch(
        "sglang.srt.mem_cache.kv_cache_configurator.calculate_mla_kv_cache_dim",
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
                    mr.spec_aux_config.eagle_draft_num_layers = eagle_draft_num_layers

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
        "sglang.srt.mem_cache.kv_cache_configurator.calculate_mla_kv_cache_dim",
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
        mr.spec_aux_config.eagle_draft_num_layers = draft_num_layers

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
        "sglang.srt.mem_cache.kv_cache_configurator.calculate_mla_kv_cache_dim",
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
        mr.spec_aux_config.eagle_draft_num_layers = draft_num_layers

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

        from sglang.srt.model_executor import pool_configurator

        num_layers = 78
        draft_num_layers = 1
        mr = _make_model_runner(self, num_layers=num_layers, use_mla_backend=True)
        _configure_dsa_model(mr)
        mr.kv_cache_dtype = torch.int8
        mr.model_dtype = torch.bfloat16
        mr.spec_algorithm.is_eagle.return_value = True
        mr.spec_algorithm.is_none.return_value = False
        mr.spec_aux_config.eagle_draft_num_layers = draft_num_layers
        mr.spec_aux_config.draft_model_config = None

        with (
            get_parallel().override(attn_tp_size=1, attn_cp_size=1),
            patch.object(pool_configurator, "_is_npu", True),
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
        from sglang.srt.model_executor.model_runner_components.spec_aux_hidden_state import (
            SpecAuxHiddenStateConfig,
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
        return KVCacheConfigurator(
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
            spec_aux_config=SpecAuxHiddenStateConfig(
                draft_model_config=draft, dflash_draft_num_layers=5
            ),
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

    def _fp8_pool(self, *, draft):
        from dataclasses import replace

        import torch

        from sglang.srt.environ import envs
        from sglang.srt.mem_cache import kv_cache_configurator, memory_pool

        with (
            envs.SGLANG_ENABLE_AMD_MONO_RUNTIME_K31_OPTIMIZATION.override(True),
            patch.object(kv_cache_configurator, "_is_hip", True),
            patch.object(memory_pool, "is_hip", return_value=True),
        ):
            cfg = replace(
                self._ring_target_configurator(page_size=1, num_layers=1),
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
                config = self._ring_target_configurator(
                    page_size=page_size, max_running_requests=48, **publish
                )
                with get_spec().override(speculative_dflash_draft_kv_ring=True):
                    charged = config._dflash_draft_kv_ring_bytes()
                req_pool = config._build_req_to_token_pool(
                    max_num_reqs=config._req_pool_rows(48)
                )
                rows = draft_kv_ring_pool_rows_from_config(
                    config.spec_aux_config.draft_model_config.hf_config,
                    req_to_token_rows=req_pool.req_to_token.shape[0],
                    page_size=page_size,
                )
                # 5 layers of a (512 + 64)-wide bf16 latent row.
                self.assertEqual(config.dflash_draft_cell_size_per_token, 5 * 576 * 2)
                self.assertEqual(
                    charged,
                    (rows + page_size) * config.dflash_draft_cell_size_per_token,
                )

    def test_paged_mha_draft_kv_ring_charge_matches_the_ring_pool(self):
        from sglang.srt.speculative.dflash_draft_ring import (
            draft_kv_ring_paged_rows_per_req,
            draft_kv_ring_pool_rows_from_config,
        )

        page_size = 64
        with mock_cpu_env(tp_size=4):
            config = self._ring_target_configurator(
                page_size=page_size, mha=True, max_running_requests=32
            )
            with get_spec().override(speculative_dflash_draft_kv_ring=True):
                charged = config._dflash_draft_kv_ring_bytes()
            req_rows = config._build_req_to_token_pool(
                max_num_reqs=config._req_pool_rows(32)
            ).req_to_token.shape[0]
            rows = draft_kv_ring_pool_rows_from_config(
                config.spec_aux_config.draft_model_config.hf_config,
                req_to_token_rows=req_rows,
                page_size=page_size,
            )
        rows_per_req = draft_kv_ring_paged_rows_per_req(
            window_left=2047, block_size=8, page_size=page_size
        )
        self.assertEqual(rows, page_size + req_rows * rows_per_req)
        self.assertEqual(
            charged, (rows + page_size) * config.dflash_draft_cell_size_per_token
        )

    def test_draft_kv_ring_is_charged_only_on_the_stage_with_the_draft(self):
        """Only the last PP stage builds the draft, so only it pays for the ring."""
        with mock_cpu_env(tp_size=4):
            config = self._ring_target_configurator(
                page_size=64, mha=True, max_running_requests=32
            )
            with get_spec().override(speculative_dflash_draft_kv_ring=True):
                charged = config._dflash_draft_kv_ring_bytes()
                config.pp_size = 2
                for is_last_rank, expected in ((True, charged), (False, 0)):
                    config.pp_group = SimpleNamespace(is_last_rank=is_last_rank)
                    self.assertEqual(config._dflash_draft_kv_ring_bytes(), expected)
        self.assertGreater(charged, 0)

    def test_hybrid_swa_budget_shrinks_by_draft_pool(self):
        """The HybridSWA budget must charge the DFLASH draft pool."""
        available = 10_000_000

        def _tokens(draft_kv_per_token):
            mr = _make_model_runner(
                self,
                is_hybrid_swa=True,
                full_attention_layer_ids=list(range(16)),
                swa_attention_layer_ids=list(range(16, 32)),
                swa_num_kv_heads=4,
            )
            mr.spec_algorithm.is_dflash_family.return_value = True
            mr.dflash_draft_cell_size_per_token = draft_kv_per_token
            mr.spec_aux_config = SimpleNamespace(
                eagle_draft_num_layers=None,
                dflash_draft_num_layers=5,
                draft_model_config=None,
            )
            with mock_cpu_env():
                cfg = _make_configurator(mr)
                config = cfg.calculate_pool_sizes(available, get_schedule().page_size)
            return config.full_max_total_num_tokens

        self.assertLess(_tokens(10240), _tokens(None))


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
        from sglang.srt.model_executor.pool_configurator import DSV4PoolConfigurator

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
        from sglang.srt.model_executor.pool_configurator import DSV4PoolConfigurator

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

    def _dspark_replay_planner(self, *, draft_ring):
        from sglang.srt.model_executor.pool_configurator import DSV4PoolConfigurator

        _publish_config(
            self,
            enable_encoder_swa_bounded_replay=True,
            speculative_algorithm="DSPARK",
            speculative_num_draft_tokens=6,
            speculative_dspark_block_size=5,
            page_size=256,
            max_running_requests=2,
            chunked_prefill_size=256,
        )
        cfg = SimpleNamespace(
            qk_nope_head_dim=448,
            qk_rope_head_dim=64,
            index_head_dim=128,
            context_len=131072,
            compress_ratios=[0, 0] + [2] * 18 + [1] * 20,
            window_size=128,
            hf_config=SimpleNamespace(kv_source_layer_ids=[2, 8, 14, 20]),
        )
        spec = SimpleNamespace(is_dspark=lambda: True, is_none=lambda: False)
        kvc = SimpleNamespace(
            kv_cache_dtype_str="fp8_e4m3",
            model_config=cfg,
            layer_info=SimpleNamespace(start_layer=0, end_layer=40),
            pp_size=1,
            attn_dp_size=1,
            sliding_window_size=128,
            page_size=256,
            spec_algorithm=spec,
            spec_aux_config=SimpleNamespace(
                dflash_draft_num_layers=40, dspark_num_stages=3
            ),
        )
        with patch(
            "sglang.srt.model_executor.pool_configurator.uses_draft_swa_ring",
            return_value=draft_ring,
        ):
            return DSV4PoolConfigurator(kvc)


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
        stage=None,
        *,
        npu=False,
        draft_stages=0,
        encoder_replay=False,
    ):
        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
        from sglang.srt.model_executor import pool_configurator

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
            enable_encoder_swa_bounded_replay=encoder_replay,
            page_size=page_size,
            max_running_requests=2,
            speculative_algorithm="DSPARK" if draft_stages else None,
            speculative_num_draft_tokens=5 if draft_stages else None,
            speculative_dspark_block_size=5 if draft_stages else None,
            disaggregation_mode="null",
            disaggregation_decode_extra_slots=0,
            chunked_prefill_size=256 if encoder_replay else None,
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
        if draft_stages:
            mr.spec_algorithm.is_dspark.return_value = True
            mr.spec_algorithm.is_none.return_value = False
            mr.spec_aux_config.dspark_num_stages = draft_stages
        if stage is not None:
            mr.layer_info.start_layer, mr.layer_info.end_layer = stage
            mr.pp_size = 2
        module = "sglang.srt.mem_cache.deepseek_v4_memory_pool"
        with (
            patch.object(pool_configurator, "_is_npu", npu),
            patch(
                f"{module}.select_dsv4_kv_layout",
                return_value=(KVLayout(layout), option),
            ),
            patch(f"{module}.DSV41_INDEX_PAGE_SIZE", index_page_size),
        ):
            planner = pool_configurator.create_memory_pool_configurator(mr)
            # Isolate global KV and its request-scoped pair state. SWA's existing
            # ratio/cap/replay tests above cover its separate budget contract.
            if not encoder_replay:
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

    def test_a3_dspark_prices_draft_swa_without_inflating_compressed_pools(self):
        with (
            patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
                return_value=False,
            ),
            self._planner(
                "v41", None, 128, 128, [0, 1, 2], [1, 2], npu=True, draft_stages=3
            ) as planner,
        ):
            self.assertEqual(planner.bytes_per_swa_token, 6 * 1024)
            self.assertEqual(planner._spec_infl, 1.0)
            # Three target + three draft SWA pages; C1/C2 exist only on target.
            expected = (6 * 128 + 128 + 64) * 1024 + (256 + 128) * 256
            self.assertEqual(planner._get_low_ratio_kv_padding_bytes(256), expected)

    def test_npu_v4_budget_uses_bf16_kv_rows(self):
        npu_utils = "sglang.srt.hardware_backend.npu.utils"
        with (
            patch(f"{npu_utils}.is_npu_arch35", return_value=False),
            self._planner("v4", None, 128, 128, [4, 128], [], npu=True) as planner,
        ):
            planner.swa_cap_tokens = 1280
            planner.bytes_per_full_token = planner._get_bytes_per_full_token()
            logical_swa = 1280 * 1024 * 2 + 80 * (512 + 128) * 4 * 4
            self.assertEqual(planner._get_swa_fixed_bytes(), logical_swa)
            budget = logical_swa + 3200 * (1024 + 130) + 100 * 1024 + 640 * 512 * 2 * 4
            self.assertEqual(
                planner.calculate_pool_sizes(budget, 128).max_total_num_tokens, 12800
            )
            self.assertEqual(
                planner.calculate_pool_sizes(budget - 1, 128).max_total_num_tokens,
                12672,
            )
            planner.swa_cap_tokens = None
            planner.swa_ratio = 0.1
            self.assertEqual(
                planner._get_low_ratio_kv_padding_bytes(12800),
                128 * 1024 * 2,
            )

    def test_npu_v41_budget_uses_distinct_swa_and_compressed_rows(self):
        npu_utils = "sglang.srt.hardware_backend.npu.utils"
        with (
            patch(f"{npu_utils}.is_npu_arch35", return_value=True),
            self._planner(
                "v41", None, 128, 128, [1, 2, 2], [0, 1], npu=True
            ) as planner,
        ):
            planner.swa_cap_tokens = 384
            planner.bytes_per_full_token = planner._get_bytes_per_full_token()
            # All three layers own SWA; only the two sources own compressed
            # rows. Indexer storage includes the reserved FULL and index pages.
            budget = (
                512 * 544 * 3 + (640 + 320) * 320 + (768 + 384) * 68 + 10 * 512 * 2 * 4
            )
            self.assertEqual(
                planner.calculate_pool_sizes(budget, 128).max_total_num_tokens, 512
            )
            self.assertEqual(
                planner.calculate_pool_sizes(budget - 1, 128).max_total_num_tokens, 384
            )
            # A5 also rounds the three banks plus both guards to full rings.
            planner.ring_sizes[2] = 8
            self.assertEqual(planner._get_c2_state_fixed_bytes(2), 40 * 2 * 512 * 4)

    def test_npu_replay_budget_covers_workspace(self):
        """Captured workspace must fit the A5 request-window budget."""
        from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import NPUDSV4KVLayout
        from sglang.srt.hardware_backend.npu.dsv4.npu_request_window import (
            NPURequestWindowMemory,
        )
        from sglang.srt.mem_cache.dsv41_request_window import RequestWindowSpec

        with (
            patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
                return_value=True,
            ),
            patch(
                "sglang.srt.mem_cache.dsv41_request_window.request_window_workspace_rows",
                return_value=16384,
            ),
            self._planner(
                "v41",
                None,
                128,
                128,
                [1, 2, 2],
                [0, 1],
                npu=True,
                encoder_replay=True,
            ) as planner,
        ):
            layout = NPUDSV4KVLayout.V41_SWA_FP8
            dim, dtype = layout.kv_info(448, 64)
            spec = RequestWindowSpec.create(
                num_slots=3,
                layers=3,
                page_size=128,
                capacity=128,
                workspace_rows=16384,
                kv_layout=layout,
                flat_row_bytes=dim * dtype.itemsize,
            )
            memory = NPURequestWindowMemory(spec, dtype=dtype, device="cpu")
            self.assertGreaterEqual(planner.request_window_bytes, memory.nbytes)

    def test_a3_v41_c2_state_uses_padded_slots_and_ring_alignment(self):
        npu_utils = "sglang.srt.hardware_backend.npu.utils"
        npu_layout = "sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout"
        with (
            patch(f"{npu_utils}.is_npu_arch35", return_value=False),
            patch(f"{npu_layout}.get_a3_c2_state_bank_count", return_value=6),
            self._planner("v41", None, 128, 128, [2], [0], npu=True) as planner,
        ):
            planner.ring_sizes[2] = 8
            # Six banks, one guard ring, and one guard row round to eight rings.
            self.assertEqual(planner._get_c2_state_fixed_bytes(2), 64 * 2 * 512 * 4)


if __name__ == "__main__":
    unittest.main()
