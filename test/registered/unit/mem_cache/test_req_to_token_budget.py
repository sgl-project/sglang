# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""``_resolve_memory_pool_config`` must charge ``req_to_token`` before KV sizing.

``_init_pools`` allocates ``req_to_token`` before the KV pools out of the same
free GPU memory that ``_profile_available_bytes`` measures, yet its size
(``rows * row_width * int32``) is not part of any per-token ``cell_size``. At
1M context the 2048-row floor takes ~8 GiB; leaving it uncharged overcommits
the KV pool by that exact amount.

    python -m pytest test/registered/unit/mem_cache/test_req_to_token_budget.py -v
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.mem_cache import kv_cache_configurator as kcc
from sglang.srt.model_executor.pool_configurator import MemoryPoolConfig
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")


class _StubPoolConfigurator:
    """Pure byte-budget configurator for exercising ``_resolve_memory_pool_config``."""

    def __init__(self, *, cell_size: int, fused_sparse_kv: bool = False):
        self._cell_size = cell_size
        self._fused_sparse_kv = fused_sparse_kv
        self.budgets_seen: list[int] = []

    def calculate_pool_sizes(
        self, available_bytes: int, page_size: int
    ) -> MemoryPoolConfig:
        self.budgets_seen.append(available_bytes)
        tokens = (available_bytes // self._cell_size) // page_size * page_size
        return MemoryPoolConfig(max_total_num_tokens=tokens)

    def calculate_pool_sizes_from_max_tokens(
        self, max_total_num_tokens: int, page_size: int
    ) -> MemoryPoolConfig:
        tokens = (max_total_num_tokens // page_size) * page_size
        return MemoryPoolConfig(max_total_num_tokens=tokens)

    def finalize_with_max_running_requests(
        self, config: MemoryPoolConfig
    ) -> MemoryPoolConfig:
        return config


def _make_kvc(
    *,
    context_len: int,
    req_to_token_pool=None,
    is_draft_worker: bool = False,
    attn_dp_size: int = 1,
    post_capture_kv_active: bool = False,
) -> kcc.KVCacheConfigurator:
    cfg = kcc.KVCacheConfigurator.__new__(kcc.KVCacheConfigurator)
    cfg.is_draft_worker = is_draft_worker
    cfg.req_to_token_pool = req_to_token_pool
    cfg.sparse_kv_budget_plan = None
    cfg.mambaish_config = None
    cfg.attn_dp_size = attn_dp_size
    cfg.model_config = SimpleNamespace(context_len=context_len, hf_config=None)
    cfg._unified_sized = None
    cfg.post_capture_kv_active = post_capture_kv_active
    return cfg


def _run_resolve(
    cfg: kcc.KVCacheConfigurator,
    *,
    available_bytes: int,
    pool_cfg: _StubPoolConfigurator,
    page_size: int = 16,
    max_running_requests: int | None = None,
    max_total_tokens: int | None = None,
    enable_unified_memory: bool = False,
    prefill_only_disable_kv_cache: bool = False,
    disagg_mode: str = "null",
    decode_extra_slots: int = 0,
    decode_ahead: int = 16,
    mem_fraction_static: float = 0.85,
):
    schedule = SimpleNamespace(
        page_size=page_size,
        max_running_requests=max_running_requests,
        max_total_tokens=max_total_tokens,
        mem_fraction_static=mem_fraction_static,
        prefill_only_disable_kv_cache=prefill_only_disable_kv_cache,
    )
    disagg = SimpleNamespace(
        disaggregation_mode=disagg_mode,
        enable_pd_role_switch=False,
        disaggregation_decode_extra_slots=decode_extra_slots,
    )
    foundry = SimpleNamespace(
        replay_saved_memory_pool_config=lambda: None,
        record_memory_pool_config=lambda _cfg: None,
    )
    with (
        patch.object(kcc, "get_foundry_adapter", return_value=foundry),
        patch.object(kcc, "get_schedule", return_value=schedule),
        patch.object(kcc, "get_disagg", return_value=disagg),
        patch.object(
            kcc,
            "get_memory",
            return_value=SimpleNamespace(enable_unified_memory=enable_unified_memory),
        ),
        patch.object(
            kcc,
            "get_parallel",
            return_value=SimpleNamespace(pp_size=1),
        ),
        patch.object(kcc, "is_unlimited_ocr_v2", return_value=False),
        patch.object(
            kcc,
            "get_req_to_token_row_width",
            side_effect=lambda ctx: ctx + decode_ahead,
        ),
        patch.object(
            kcc.KVCacheConfigurator,
            "_profile_available_bytes",
            return_value=available_bytes,
        ),
        patch(
            "sglang.srt.model_executor.pool_configurator.create_memory_pool_configurator",
            return_value=pool_cfg,
        ),
    ):
        return cfg._resolve_memory_pool_config(pre_model_load_memory=0)


class TestReqToTokenBudgetDeduction(CustomTestCase):
    def test_deducts_exact_req_to_token_bytes_at_1m_context(self):
        context_len = 1_048_576
        decode_ahead = 16
        cell_size = 24_576
        available_bytes = 90 * (1 << 30)

        cfg = _make_kvc(context_len=context_len)
        pool_cfg = _StubPoolConfigurator(cell_size=cell_size)

        config, sizing = _run_resolve(
            cfg,
            available_bytes=available_bytes,
            pool_cfg=pool_cfg,
            page_size=16,
            decode_ahead=decode_ahead,
        )
        self.assertIsNone(sizing)

        # Provisional tokens ~3.93M => estimated = int(3.93M / 1M * 512) = 1920 -> clamped to 2048.
        expected_rows = 2048 + 1
        expected_row_width = context_len + decode_ahead
        expected_req_bytes = expected_rows * expected_row_width * 4
        expected_kv_budget = available_bytes - expected_req_bytes
        expected_tokens = (expected_kv_budget // cell_size) // 16 * 16

        self.assertEqual(pool_cfg.budgets_seen[0], available_bytes)
        self.assertEqual(pool_cfg.budgets_seen[-1], expected_kv_budget)
        self.assertEqual(config.max_total_num_tokens, expected_tokens)
        self.assertEqual(config.max_running_requests, 2048)
        self.assertLessEqual(
            config.max_total_num_tokens * cell_size + expected_req_bytes,
            available_bytes,
        )

    def test_includes_pd_decode_pre_alloc_rows_and_explicit_max_running_requests(self):
        context_len = 262_144
        decode_ahead = 32
        cell_size = 16_384
        available_bytes = 40 * (1 << 30)

        cfg = _make_kvc(context_len=context_len, attn_dp_size=2)
        pool_cfg = _StubPoolConfigurator(cell_size=cell_size)

        config, _ = _run_resolve(
            cfg,
            available_bytes=available_bytes,
            pool_cfg=pool_cfg,
            page_size=16,
            max_running_requests=512,
            disagg_mode="decode",
            decode_extra_slots=128,
            decode_ahead=decode_ahead,
        )

        # 512 / attn_dp_size(2) = 256 live rows + 128 pre-alloc rows + 1 padding row.
        expected_rows = 256 + 128 + 1
        expected_req_bytes = expected_rows * (context_len + decode_ahead) * 4
        expected_kv_budget = available_bytes - expected_req_bytes

        self.assertEqual(pool_cfg.budgets_seen[0], available_bytes)
        self.assertEqual(pool_cfg.budgets_seen[-1], expected_kv_budget)
        self.assertEqual(config.max_running_requests, 256)

    def test_coupled_sizing_succeeds_when_provisional_rows_exceed_budget(self):
        # At 5.15 GiB and 1M context, the provisional 2049-row table needs ~7.71 GiB,
        # yet smaller token capacities shrink resolve_max_num_reqs via T // 2 so
        # both capped (--max-total-tokens 2048) and uncapped launches fit.
        context_len = 1_010_000
        decode_ahead = 1
        cell_size = 56 * 1024
        available_bytes = int(5.15 * (1 << 30))
        row_width = context_len + decode_ahead

        cfg_capped = _make_kvc(context_len=context_len)
        config_capped, _ = _run_resolve(
            cfg_capped,
            available_bytes=available_bytes,
            pool_cfg=_StubPoolConfigurator(cell_size=cell_size),
            page_size=1,
            max_total_tokens=2048,
            decode_ahead=decode_ahead,
            mem_fraction_static=0.65,
        )
        self.assertEqual(config_capped.max_total_num_tokens, 2048)
        self.assertEqual(config_capped.max_running_requests, 1024)

        cfg_uncapped = _make_kvc(context_len=context_len)
        config_uncapped, _ = _run_resolve(
            cfg_uncapped,
            available_bytes=available_bytes,
            pool_cfg=_StubPoolConfigurator(cell_size=cell_size),
            page_size=1,
            decode_ahead=decode_ahead,
            mem_fraction_static=0.65,
        )
        self.assertGreaterEqual(
            config_uncapped.max_total_num_tokens,
            config_capped.max_total_num_tokens,
        )
        self.assertEqual(
            config_uncapped.max_running_requests,
            config_uncapped.max_total_num_tokens // 2,
        )
        total_used = (
            config_uncapped.max_total_num_tokens * cell_size
            + (config_uncapped.max_running_requests + 1) * row_width * 4
        )
        self.assertLessEqual(total_used, available_bytes)
        # Adding two more tokens (+1 request row) would exceed available_bytes.
        next_tokens = config_uncapped.max_total_num_tokens + 2
        next_used = next_tokens * cell_size + (next_tokens // 2 + 1) * row_width * 4
        self.assertGreater(next_used, available_bytes)

    def test_coupled_sizing_recovers_budget_when_deduction_lowers_max_reqs(self):
        # At 7.80 GiB, subtracting the provisional 2049-row table (~7.71 GiB)
        # leaves ~0.09 GiB (~1,685 tokens -> 842 reqs -> 3.17 GiB), wasting
        # >4 GiB unless tokens and request rows are sized jointly.
        context_len = 1_010_000
        decode_ahead = 1
        cell_size = 56 * 1024
        available_bytes = int(7.80 * (1 << 30))
        row_width = context_len + decode_ahead

        cfg = _make_kvc(context_len=context_len)
        config, _ = _run_resolve(
            cfg,
            available_bytes=available_bytes,
            pool_cfg=_StubPoolConfigurator(cell_size=cell_size),
            page_size=1,
            decode_ahead=decode_ahead,
        )
        naive_tokens = (available_bytes - 2049 * row_width * 4) // cell_size
        self.assertGreater(config.max_total_num_tokens, naive_tokens * 2)
        total_used = (
            config.max_total_num_tokens * cell_size
            + (config.max_running_requests + 1) * row_width * 4
        )
        self.assertLessEqual(total_used, available_bytes)

    def test_skips_deduction_when_req_to_token_pool_already_exists(self):
        cfg = _make_kvc(context_len=1_048_576, req_to_token_pool=object())
        pool_cfg = _StubPoolConfigurator(cell_size=24_576)
        available_bytes = 32 * (1 << 30)

        _run_resolve(cfg, available_bytes=available_bytes, pool_cfg=pool_cfg)
        self.assertEqual(pool_cfg.budgets_seen, [available_bytes])

    def test_skips_deduction_for_fused_sparse_kv_configurator(self):
        cfg = _make_kvc(context_len=1_048_576)
        pool_cfg = _StubPoolConfigurator(cell_size=24_576, fused_sparse_kv=True)
        available_bytes = 32 * (1 << 30)

        _run_resolve(cfg, available_bytes=available_bytes, pool_cfg=pool_cfg)
        # Fused sparse KV configurator manages its own budget plan and must be
        # invoked only once with the raw budget.
        self.assertEqual(pool_cfg.budgets_seen, [available_bytes])

    def test_skips_deduction_for_unified_memory_target_worker(self):
        cfg = _make_kvc(context_len=1_048_576)
        pool_cfg = _StubPoolConfigurator(cell_size=24_576)
        available_bytes = 32 * (1 << 30)
        unified_config = MemoryPoolConfig(max_total_num_tokens=16384)

        with patch.object(
            kcc.KVCacheConfigurator,
            "_unified_config_from_budget",
            return_value=unified_config,
        ) as unified_fn:
            config, sizing = _run_resolve(
                cfg,
                available_bytes=available_bytes,
                pool_cfg=pool_cfg,
                enable_unified_memory=True,
            )

        self.assertIsNone(sizing)
        self.assertIs(config, unified_config)
        unified_fn.assert_called_once_with(available_bytes, cap_tokens=None)
        self.assertEqual(pool_cfg.budgets_seen, [])

    def test_prefill_only_disable_kv_cache_keeps_logical_admission_limit(self):
        # 7 GiB / 56 KiB = 131,072 (128 Ki) logical tokens; req_to_token at
        # 128 Ki context is ~1 GiB (fits easily in 7 GiB). NoOpMHATokenToKVPool
        # allocates no physical KV buffers, so logical capacity must stay 128 Ki.
        context_len = 131_072
        cell_size = 56 * 1024
        available_bytes = 7 * (1 << 30)

        cfg = _make_kvc(context_len=context_len)
        pool_cfg = _StubPoolConfigurator(cell_size=cell_size)

        config, _ = _run_resolve(
            cfg,
            available_bytes=available_bytes,
            pool_cfg=pool_cfg,
            page_size=16,
            prefill_only_disable_kv_cache=True,
        )
        self.assertEqual(pool_cfg.budgets_seen, [available_bytes])
        self.assertEqual(config.max_total_num_tokens, 131_072)
        self.assertEqual(config.max_running_requests, 2048)

    def test_prefill_only_disable_kv_cache_bounds_physical_table_separately(self):
        context_len = 1_010_000
        decode_ahead = 1
        cell_size = 56 * 1024
        row_width = context_len + decode_ahead
        available_bytes = int(5.15 * (1 << 30))

        # Logical admission limit stays intact while max_running_requests is
        # capped so the physical req_to_token table fits in available_bytes.
        cfg = _make_kvc(context_len=context_len)
        pool_cfg = _StubPoolConfigurator(cell_size=cell_size)
        config, _ = _run_resolve(
            cfg,
            available_bytes=available_bytes,
            pool_cfg=pool_cfg,
            page_size=1,
            decode_ahead=decode_ahead,
            prefill_only_disable_kv_cache=True,
        )
        self.assertEqual(pool_cfg.budgets_seen, [available_bytes])
        self.assertEqual(config.max_total_num_tokens, available_bytes // cell_size)
        placeholder_bytes = cell_size * 1
        expected_max_reqs = (available_bytes - placeholder_bytes) // (row_width * 4) - 1
        self.assertEqual(config.max_running_requests, expected_max_reqs)
        self.assertLessEqual(
            (config.max_running_requests + 1) * row_width * 4 + placeholder_bytes,
            available_bytes,
        )

        # When even a single live row (+ padding) exceeds available_bytes, fail fast.
        with self.assertRaisesRegex(
            ValueError,
            r"req_to_token pool requires at least .* GB .* --mem-fraction-static=0\.65",
        ):
            _run_resolve(
                _make_kvc(context_len=context_len),
                available_bytes=5 * (1 << 20),
                pool_cfg=_StubPoolConfigurator(cell_size=cell_size),
                page_size=1,
                decode_ahead=decode_ahead,
                prefill_only_disable_kv_cache=True,
                mem_fraction_static=0.65,
            )

    def test_raises_actionable_error_when_even_minimum_table_exceeds_budget(self):
        # 5 MiB < ~8 MiB required for even 1 live row + 1 padding row at 1M context.
        with self.assertRaisesRegex(
            ValueError,
            r"req_to_token pool requires at least .* GB .* --mem-fraction-static=0\.85",
        ):
            _run_resolve(
                _make_kvc(context_len=1_048_576),
                available_bytes=5 * (1 << 20),
                pool_cfg=_StubPoolConfigurator(cell_size=24_576),
                page_size=1,
                mem_fraction_static=0.85,
            )

        # PD decode with 128 pre-alloc rows needs at least 130 rows (~520 MiB) > 400 MiB.
        with self.assertRaisesRegex(
            ValueError,
            r"req_to_token pool requires at least .* GB \(130 rows .* --mem-fraction-static=0\.85",
        ):
            _run_resolve(
                _make_kvc(context_len=1_048_576),
                available_bytes=400 * (1 << 20),
                pool_cfg=_StubPoolConfigurator(cell_size=24_576),
                page_size=1,
                disagg_mode="decode",
                decode_extra_slots=128,
                mem_fraction_static=0.85,
            )

    def test_coupled_sizing_treats_hybrid_swa_floor_value_error_as_lower_bound(self):
        # Simulates HybridSWAPoolConfigurator.validate_swa_pool_size raising ValueError
        # when SWA tokens drop below the window admission floor (1024), while a larger
        # feasible budget (3072 full / 1536 SWA tokens + 1537 rows) fits comfortably.
        class _HybridSWAStubConfigurator(_StubPoolConfigurator):
            def __init__(self, *, cell_size: int, swa_floor: int, swa_ratio: float):
                super().__init__(cell_size=cell_size)
                self._swa_floor = swa_floor
                self._swa_ratio = swa_ratio

            def calculate_pool_sizes(
                self, available_bytes: int, page_size: int
            ) -> MemoryPoolConfig:
                self.budgets_seen.append(available_bytes)
                full_tokens = (
                    (available_bytes // self._cell_size) // page_size * page_size
                )
                swa_tokens = (
                    int(full_tokens * self._swa_ratio) // page_size
                ) * page_size
                if swa_tokens < self._swa_floor:
                    raise ValueError(
                        f"SWA pool ({swa_tokens}) is below the admission floor ({self._swa_floor})."
                    )
                return MemoryPoolConfig(
                    max_total_num_tokens=full_tokens,
                    full_max_total_num_tokens=full_tokens,
                    swa_max_total_num_tokens=swa_tokens,
                )

        context_len = 1_010_000
        decode_ahead = 1
        row_width = context_len + decode_ahead
        cell_size = 512 * 1024
        # 2049-row provisional table is ~7.71 GiB; with 7.97 GiB budget the naive
        # first probe leaves ~256 MiB -> 512 full / 256 SWA tokens -> ValueError,
        # whereas 3072 full (1.5 GiB) + 1537 rows (~5.78 GiB) = ~7.28 GiB fits.
        available_bytes = 2049 * row_width * 4 + 512 * cell_size

        cfg = _make_kvc(context_len=context_len)
        pool_cfg = _HybridSWAStubConfigurator(
            cell_size=cell_size, swa_floor=1024, swa_ratio=0.5
        )
        config, _ = _run_resolve(
            cfg,
            available_bytes=available_bytes,
            pool_cfg=pool_cfg,
            page_size=16,
            decode_ahead=decode_ahead,
        )
        self.assertGreaterEqual(config.max_total_num_tokens, 3072)
        self.assertGreaterEqual(config.swa_max_total_num_tokens, 1024)
        total_used = (
            config.max_total_num_tokens * cell_size
            + (config.max_running_requests + 1) * row_width * 4
        )
        self.assertLessEqual(total_used, available_bytes)

    def test_attentionless_pp_stage_carries_table_limit_into_shared_token_cap(self):
        # Stage 1 has no attention layers (_cell_size == 0 -> constant INT64_MAX
        # tokens even at 0-byte probe) and only fits 65 rows (64 live reqs), while
        # Stage 0 can fit 256 tokens (128 live reqs -> 129 rows). Carrying Stage 1's
        # table limit into the shared token cap lets both stages fit with 65 rows.
        class _ZeroKVStubConfigurator(_StubPoolConfigurator):
            def __init__(self):
                super().__init__(cell_size=0)

            def calculate_pool_sizes(
                self, available_bytes: int, page_size: int
            ) -> MemoryPoolConfig:
                self.budgets_seen.append(available_bytes)
                return MemoryPoolConfig(max_total_num_tokens=1 << 60)

        context_len = 1_048_576
        decode_ahead = 0
        row_bytes = context_len * 4  # 4 MiB per row
        stage1_budget = 65 * row_bytes  # fits 64 live reqs + 1 padding row

        # Simulate PP all_reduce(MIN):
        # 1st all_reduce (provisional_tokens): min(1<<60, 256) -> 256
        # 2nd all_reduce (stage_token_cap): min(128, 256) -> 128
        # 3rd all_reduce (final config_from_budget): min(1<<60, 256) -> 256, clamped to cap_tokens=128
        peer_values = iter([256, 256, 256])

        def _fake_all_reduce(tensor, op=None, group=None):
            peer = next(peer_values)
            tensor.fill_(min(int(tensor.item()), peer))

        cfg = _make_kvc(context_len=context_len)
        pool_cfg = _ZeroKVStubConfigurator()
        schedule = SimpleNamespace(
            page_size=16,
            max_running_requests=None,
            max_total_tokens=None,
            mem_fraction_static=0.85,
            prefill_only_disable_kv_cache=False,
        )
        disagg = SimpleNamespace(
            disaggregation_mode="null",
            enable_pd_role_switch=False,
            disaggregation_decode_extra_slots=0,
        )
        foundry = SimpleNamespace(
            replay_saved_memory_pool_config=lambda: None,
            record_memory_pool_config=lambda _cfg: None,
        )
        parallel = SimpleNamespace(
            pp_size=2, world_group=SimpleNamespace(cpu_group=object())
        )
        with (
            patch.object(kcc, "get_foundry_adapter", return_value=foundry),
            patch.object(kcc, "get_schedule", return_value=schedule),
            patch.object(kcc, "get_disagg", return_value=disagg),
            patch.object(
                kcc,
                "get_memory",
                return_value=SimpleNamespace(enable_unified_memory=False),
            ),
            patch.object(kcc, "get_parallel", return_value=parallel),
            patch.object(kcc, "is_unlimited_ocr_v2", return_value=False),
            patch.object(
                kcc,
                "get_req_to_token_row_width",
                side_effect=lambda ctx: ctx + decode_ahead,
            ),
            patch.object(
                kcc.KVCacheConfigurator,
                "_profile_available_bytes",
                return_value=stage1_budget,
            ),
            patch(
                "sglang.srt.model_executor.pool_configurator.create_memory_pool_configurator",
                return_value=pool_cfg,
            ),
            patch.object(
                kcc.torch.distributed, "all_reduce", side_effect=_fake_all_reduce
            ),
        ):
            config, _ = cfg._resolve_memory_pool_config(pre_model_load_memory=0)

        self.assertEqual(config.max_total_num_tokens, 128)
        self.assertEqual(config.max_running_requests, 64)
        self.assertLessEqual(
            (config.max_running_requests + 1) * row_bytes, stage1_budget
        )

    def test_attentionless_pp_stage_uses_req_table_size_scaling_not_two_x_rows(self):
        # At 32 Ki context with room for 3,000 live rows (3,001 total rows) on
        # an attention-less PP stage, the default request estimate uses only
        # 2,048 rows at 65,536 tokens and 3,000 rows up to 192,048 tokens
        # (int(192048 / 32768 * 512) == 3000). Bisecting via _req_table_size
        # must keep the full 192,048-token capacity rather than capping at
        # 2 * 3,000 = 6,000 tokens.
        class _ZeroKVStubConfigurator(_StubPoolConfigurator):
            def __init__(self):
                super().__init__(cell_size=0)

            def calculate_pool_sizes(
                self, available_bytes: int, page_size: int
            ) -> MemoryPoolConfig:
                self.budgets_seen.append(available_bytes)
                return MemoryPoolConfig(max_total_num_tokens=1 << 60)

        context_len = 32_768
        decode_ahead = 0
        row_bytes = context_len * 4  # 128 KiB per row
        stage1_budget = 3001 * row_bytes  # room for 3,000 live reqs + 1 padding row
        peer_provisional = 262_144  # at 262,144 tokens, estimated reqs = 4,096 > 3,000

        peer_values = iter([peer_provisional, peer_provisional, peer_provisional])

        def _fake_all_reduce(tensor, op=None, group=None):
            peer = next(peer_values)
            tensor.fill_(min(int(tensor.item()), peer))

        cfg = _make_kvc(context_len=context_len)
        pool_cfg = _ZeroKVStubConfigurator()
        schedule = SimpleNamespace(
            page_size=16,
            max_running_requests=None,
            max_total_tokens=None,
            mem_fraction_static=0.85,
            prefill_only_disable_kv_cache=False,
        )
        disagg = SimpleNamespace(
            disaggregation_mode="null",
            enable_pd_role_switch=False,
            disaggregation_decode_extra_slots=0,
        )
        foundry = SimpleNamespace(
            replay_saved_memory_pool_config=lambda: None,
            record_memory_pool_config=lambda _cfg: None,
        )
        parallel = SimpleNamespace(
            pp_size=2, world_group=SimpleNamespace(cpu_group=object())
        )
        with (
            patch.object(kcc, "get_foundry_adapter", return_value=foundry),
            patch.object(kcc, "get_schedule", return_value=schedule),
            patch.object(kcc, "get_disagg", return_value=disagg),
            patch.object(
                kcc,
                "get_memory",
                return_value=SimpleNamespace(enable_unified_memory=False),
            ),
            patch.object(kcc, "get_parallel", return_value=parallel),
            patch.object(kcc, "is_unlimited_ocr_v2", return_value=False),
            patch.object(
                kcc,
                "get_req_to_token_row_width",
                side_effect=lambda ctx: ctx + decode_ahead,
            ),
            patch.object(
                kcc.KVCacheConfigurator,
                "_profile_available_bytes",
                return_value=stage1_budget,
            ),
            patch(
                "sglang.srt.model_executor.pool_configurator.create_memory_pool_configurator",
                return_value=pool_cfg,
            ),
            patch.object(
                kcc.torch.distributed, "all_reduce", side_effect=_fake_all_reduce
            ),
        ):
            config, _ = cfg._resolve_memory_pool_config(pre_model_load_memory=0)

        self.assertEqual(config.max_total_num_tokens, 192_048)
        self.assertEqual(config.max_running_requests, 3000)
        self.assertLessEqual(
            (config.max_running_requests + 1) * row_bytes, stage1_budget
        )

    def test_prefill_only_disable_kv_cache_reserves_placeholder_page_bytes(self):
        # 256-token pages x 256 KiB cells -> 64 MiB placeholder page; capping
        # against 512 MiB must leave the full 64 MiB for the placeholder page.
        context_len = 131_072
        page_size = 256
        decode_ahead = 256
        cell_size = 256 * 1024
        row_width = context_len + decode_ahead
        available_bytes = 512 * (1 << 20)
        placeholder_bytes = page_size * cell_size  # 64 MiB

        cfg = _make_kvc(context_len=context_len)
        pool_cfg = _StubPoolConfigurator(cell_size=cell_size)
        config, _ = _run_resolve(
            cfg,
            available_bytes=available_bytes,
            pool_cfg=pool_cfg,
            page_size=page_size,
            decode_ahead=decode_ahead,
            prefill_only_disable_kv_cache=True,
        )
        self.assertEqual(config.max_total_num_tokens, available_bytes // cell_size)
        expected_max_reqs = (available_bytes - placeholder_bytes) // (row_width * 4) - 1
        self.assertEqual(config.max_running_requests, expected_max_reqs)
        self.assertLessEqual(
            (config.max_running_requests + 1) * row_width * 4 + placeholder_bytes,
            available_bytes,
        )

    def test_post_capture_decode_graph_cap_sizes_req_table_without_log_spam(self):
        # Post-capture sizing caps unset max_running_requests to decode CUDA
        # graph max_bs: req_to_token reservation should only price those rows,
        # and the info message should be logged once (not during bisection).
        from sglang.srt.model_executor.cuda_graph_config import (
            Backend,
            CudaGraphConfig,
            PhaseConfig,
        )

        context_len = 1_048_576
        decode_ahead = 16
        row_width = context_len + decode_ahead
        cell_size = 56 * 1024
        available_bytes = 5 * (1 << 30)  # 5 GiB (< 8 GiB 2048-row table)
        decode_max_bs = 256
        expected_req_bytes = (decode_max_bs + 1) * row_width * 4  # ~1.0 GiB

        cfg = _make_kvc(context_len=context_len, post_capture_kv_active=True)
        pool_cfg = _StubPoolConfigurator(cell_size=cell_size)
        exec_cfg = SimpleNamespace(
            graph=SimpleNamespace(
                cuda_graph_config=CudaGraphConfig(
                    decode=PhaseConfig(backend=Backend.FULL, max_bs=decode_max_bs)
                )
            )
        )
        with (
            patch.object(kcc, "get_exec", return_value=exec_cfg),
            self.assertLogs(kcc.logger, "INFO") as logs,
        ):
            config, _ = _run_resolve(
                cfg,
                available_bytes=available_bytes,
                pool_cfg=pool_cfg,
                decode_ahead=decode_ahead,
            )

        self.assertEqual(config.max_running_requests, decode_max_bs)
        self.assertEqual(
            pool_cfg.budgets_seen[-1], available_bytes - expected_req_bytes
        )
        cap_logs = [
            line
            for line in logs.output
            if "Post-capture KV sizing: capping max_running_requests" in line
        ]
        self.assertEqual(len(cap_logs), 1)


if __name__ == "__main__":
    unittest.main()
