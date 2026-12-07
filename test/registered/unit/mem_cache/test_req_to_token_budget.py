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
) -> kcc.KVCacheConfigurator:
    cfg = kcc.KVCacheConfigurator.__new__(kcc.KVCacheConfigurator)
    cfg.is_draft_worker = is_draft_worker
    cfg.req_to_token_pool = req_to_token_pool
    cfg.sparse_kv_budget_plan = None
    cfg.mambaish_config = None
    cfg.attn_dp_size = attn_dp_size
    cfg.model_config = SimpleNamespace(context_len=context_len, hf_config=None)
    cfg._unified_sized = None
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

        self.assertEqual(pool_cfg.budgets_seen, [available_bytes, expected_kv_budget])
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

        self.assertEqual(pool_cfg.budgets_seen, [available_bytes, expected_kv_budget])
        self.assertEqual(config.max_running_requests, 256)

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

    def test_raises_actionable_error_when_req_to_token_exceeds_budget(self):
        cfg = _make_kvc(context_len=1_048_576)
        pool_cfg = _StubPoolConfigurator(cell_size=24_576)
        # 6 GiB < ~8.00 GiB required by 2049 rows at 1M context.
        available_bytes = 6 * (1 << 30)

        with self.assertRaisesRegex(
            ValueError,
            r"req_to_token pool requires .* GB .* --mem-fraction-static=0\.85",
        ):
            _run_resolve(
                cfg,
                available_bytes=available_bytes,
                pool_cfg=pool_cfg,
                mem_fraction_static=0.85,
            )


if __name__ == "__main__":
    unittest.main()
