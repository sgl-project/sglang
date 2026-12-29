"""Unit tests for NPU sparse KV pool sizing."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.runtime_context import get_context, get_parallel, get_schedule
from sglang.test.ci.ci_register import register_npu_ci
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

register_npu_ci(est_time=3, suite="extra-a-test-npu")


class TestNPUSparseKVPoolConfigurator(CustomTestCase):
    def test_npu_bf16_dsa_indexer_sizes_match_target_owners_and_draft_layers(self):
        from sglang.srt.model_executor import pool_configurator

        _publish_config(
            self,
            enable_hisparse=False,
            enable_hierarchical_cache=False,
            enable_unified_memory=False,
        )
        # GLM-5.2's candidate config marks 0, 1, 2, then every fourth layer
        # from 6 as "full" and the intervening layers as "shared".
        owner_ids = {0, 1, 2, *range(6, 78, 4)}
        hf_config = SimpleNamespace(
            architectures=["GlmMoeDsaForCausalLM"],
            index_topk=2048,
            index_head_dim=128,
            indexer_types=[
                "full" if layer_id in owner_ids else "shared" for layer_id in range(78)
            ],
        )

        def make_kvc(*, start_layer, end_layer, is_draft_worker):
            return SimpleNamespace(
                model_config=SimpleNamespace(hf_config=hf_config),
                layer_info=SimpleNamespace(
                    start_layer=start_layer, end_layer=end_layer
                ),
                kv_cache_dtype=torch.bfloat16,
                server_args=SimpleNamespace(
                    enable_hisparse=False, indexer_kv_cache_dtype=None
                ),
                is_draft_worker=is_draft_worker,
                mambaish_config=None,
            )

        configurator = object.__new__(pool_configurator.DefaultPoolConfigurator)
        target = make_kvc(start_layer=0, end_layer=78, is_draft_worker=False)
        draft = make_kvc(start_layer=78, end_layer=79, is_draft_worker=True)
        # The MTP draft uses the target's config but has one local layer at 78.
        # Its existing all-layers policy remains independent of target sharing.
        with (
            mock_cpu_env(kv_size=2),
            patch.object(pool_configurator, "_is_npu", True),
            patch(
                "sglang.srt.mem_cache.kv_cache_configurator._should_elide_dsa_index_k",
                return_value=True,
            ),
            patch(
                "sglang.srt.layers.cp.utils.get_glm_dsa_cp_layer_shard_info",
                return_value=(0, 1),
            ),
        ):
            target_bytes = configurator._compute_dsa_indexer_cell_size(
                kvc=target, num_layers=78
            )
            draft_bytes = configurator._compute_dsa_indexer_cell_size(
                kvc=draft, num_layers=1, allocate_all_layers=True
            )

        self.assertEqual(len(owner_ids), 21)
        self.assertEqual(target_bytes, 21 * 128 * 2)
        self.assertEqual(draft_bytes, 1 * 128 * 2)

    def test_sparse_offload_cell_size_uses_compact_target_indexer_and_draft(self):
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config import (
            get_sparse_kv_budget,
        )
        from sglang.srt.model_executor.pool_configurator import DefaultPoolConfigurator

        mr = _make_model_runner(
            self,
            num_layers=78,
            use_mla_backend=True,
            page_size=128,
            max_running_requests=2,
            speculative_algorithm="EAGLE",
            speculative_num_steps=3,
            speculative_num_draft_tokens=4,
            speculative_eagle_topk=1,
        )
        _configure_dsa_model(mr)
        owner_ids = {0, 1, 2, *range(6, 78, 4)}
        mr.model_config.hf_config.indexer_types = [
            "full" if layer_id in owner_ids else "shared" for layer_id in range(78)
        ]
        mr.model_config.index_head_dim = 128
        mr.kv_cache_dtype = torch.bfloat16
        mr.spec_algorithm.is_eagle.return_value = True
        mr.spec_algorithm.is_standalone.return_value = False
        mr.spec_algorithm.is_none.return_value = False
        mr.spec_aux_config.eagle_draft_num_layers = 1

        with (
            get_context().override_server_args(
                attention_backend="ascend",
                max_running_requests=2,
                page_size=128,
                speculative_algorithm="EAGLE",
                speculative_num_steps=3,
                speculative_num_draft_tokens=4,
                speculative_eagle_topk=1,
            ),
            envs.SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD.override(True),
            envs.SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA.override(True),
            envs.SGLANG_NPU_SPARSE_KV_CACHE_SIZE.override(12288),
            mock_cpu_env(kv_size=2),
            patch(
                "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.is_npu",
                return_value=True,
            ),
            patch("sglang.srt.model_executor.pool_configurator._is_npu", True),
            patch(
                "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.is_fused_sparse_kv_offload_enabled",
                return_value=True,
            ),
            patch(
                "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.get_sparsity_driven_kv_offload_sparse_context_len",
                return_value=2048,
            ),
            patch(
                "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.get_sparse_kv_budget",
                wraps=get_sparse_kv_budget,
            ) as mock_sparse_budget,
            patch(
                "sglang.srt.mem_cache.kv_cache_configurator._should_elide_dsa_index_k",
                return_value=True,
            ),
            patch(
                "sglang.srt.layers.cp.utils.get_glm_dsa_cp_layer_shard_info",
                return_value=(None, 1),
            ),
            patch(
                "sglang.srt.layers.cp.utils.get_glm_dsa_layer_split_effective_num_layers",
                side_effect=lambda kvc, count: count,
            ),
        ):
            cfg = DefaultPoolConfigurator(mr)
            self.assertIsNone(mr.sparse_kv_budget_plan)
            second_cfg = DefaultPoolConfigurator(mr)
            mock_sparse_budget.assert_not_called()
            available = cfg._cell_size * 1_000_000
            sizes = cfg.calculate_pool_sizes(available, 128)
            selected_plan = mr.sparse_kv_budget_plan
            self.assertEqual(second_cfg.calculate_pool_sizes(available, 128), sizes)
            self.assertIs(mr.sparse_kv_budget_plan, selected_plan)

        # The compact target Indexer K and the draft's CKV/KPE and Indexer K
        # stay in HBM. BF16 LIM uses unscaled keys.
        self.assertEqual(len(owner_ids), 21)
        self.assertEqual(cfg._cell_size, (21 + 1) * 128 * 2 + 576 * 2)
        self.assertEqual(
            cfg.get_sparse_kv_hbm_sizing(
                available, sizes.max_total_num_tokens
            ).planned_bytes,
            cfg._fixed_overhead_bytes
            + selected_plan.managed_hbm_bytes
            + sizes.max_total_num_tokens * cfg._cell_size,
        )
        self.assertEqual(mock_sparse_budget.call_count, 1)

    def test_legacy_offload_does_not_reserve_fused_buffers(self):
        from sglang.srt.environ import envs
        from sglang.srt.model_executor.pool_configurator import DefaultPoolConfigurator

        mr = _make_model_runner(self, num_layers=2, use_mla_backend=True)
        _configure_dsa_model(mr)
        mr.model_config.index_head_dim = 128
        mr.kv_cache_dtype = torch.bfloat16
        with (
            envs.SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD.override(True),
            envs.SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA.override(False),
            mock_cpu_env(kv_size=2),
            patch(
                "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.is_sparsity_driven_kv_offload_enabled",
                return_value=True,
            ),
            patch(
                "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.get_sparse_kv_budget",
                side_effect=AssertionError("Legacy must not resolve a fused budget"),
            ),
        ):
            cfg = DefaultPoolConfigurator(mr)
            sizes = cfg.calculate_pool_sizes(1 << 20, 128)

        self.assertEqual(sizes.max_total_num_tokens, 2048)
        self.assertEqual(cfg._cell_size, 2 * 128 * 2)
        self.assertEqual(cfg._fixed_overhead_bytes, 0)
        self.assertIsNone(mr.sparse_kv_budget_plan)

    def test_sparse_mtp_reserves_target_manager_and_full_draft_kv(self):
        """Target admission reserves full draft KV alongside the target offload manager."""
        import torch

        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config import (
            get_sparse_kv_budget,
        )
        from sglang.srt.mem_cache.allocation_sizing import (
            get_req_to_token_row_width,
        )
        from sglang.srt.model_executor.pool_configurator import DefaultPoolConfigurator

        mr = _make_model_runner(
            self,
            num_layers=4,
            use_mla_backend=True,
            page_size=128,
            max_running_requests=2,
            speculative_algorithm="EAGLE",
            speculative_num_steps=2,
            speculative_num_draft_tokens=3,
            speculative_eagle_topk=1,
        )
        _configure_dsa_model(mr)
        mr.kv_cache_dtype = torch.bfloat16
        mr.spec_algorithm.is_eagle.return_value = True
        mr.spec_algorithm.is_none.return_value = False
        mr.spec_aux_config.eagle_draft_num_layers = 1
        with (
            get_context().override_server_args(
                attention_backend="ascend",
                max_running_requests=2,
                page_size=128,
                speculative_algorithm="EAGLE",
                speculative_num_steps=2,
                speculative_num_draft_tokens=3,
                speculative_eagle_topk=1,
            ),
            envs.SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD.override(True),
            envs.SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA.override(True),
            envs.SGLANG_NPU_SPARSE_KV_CACHE_SIZE.override(8192),
            # Isolate the hardware predicate; all config decisions are real.
            patch(
                "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.is_npu",
                return_value=True,
            ),
            patch("sglang.srt.model_executor.pool_configurator._is_npu", True),
            patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
                return_value=False,
            ),
            mock_cpu_env(),
        ):
            cfg = DefaultPoolConfigurator(mr)
            options = dict(
                model_config=mr.model_config,
                available_bytes=1 << 40,
                index_k_and_draft_bytes_per_token=5 * 128 * 2 + 576 * 2,
                context_len=get_req_to_token_row_width(mr.model_config.context_len),
                top_k=2048,
                kv_bytes_per_token=576 * 2,
            )
            unpadded = get_sparse_kv_budget(num_layers=4, **options)
            manager_bytes = unpadded.managed_hbm_bytes
            # Five BF16 index-K layers and the draft's full KV. Only the
            # target owns bounded residency; BF16 index keys have no scales.
            cell_size = 5 * 128 * 2 + 576 * 2
            self.assertEqual(cfg._cell_size, cell_size)
            available = manager_bytes + 2 * unpadded.context_len * cell_size
            sizes = cfg.calculate_pool_sizes(available, 128)
            self.assertEqual(sizes.max_total_num_tokens, 2 * unpadded.context_len)
            self.assertEqual(mr.sparse_kv_budget_plan.managed_hbm_bytes, manager_bytes)
            self.assertEqual(
                cfg.get_sparse_kv_hbm_sizing(
                    available, sizes.max_total_num_tokens
                ).planned_bytes,
                manager_bytes + sizes.max_total_num_tokens * cell_size,
            )

            # With automatic C, charge the plan for query width times TopK.
            with envs.SGLANG_NPU_SPARSE_KV_CACHE_SIZE.override(0):
                mr.sparse_kv_budget_plan = None
                automatic = DefaultPoolConfigurator(mr)
                automatic.calculate_pool_sizes(available, 128)
                plan = mr.sparse_kv_budget_plan
                self.assertEqual(plan.cache_tokens, 3 * 2048)
                self.assertEqual(plan.device_kv_bytes, 3 * 4 * (3 * 2048) * 1152)

            # Eager MLP-sync alignment does not change the allocated budget.
            with get_parallel().override(
                tp_size=16,
                attn_tp_size=8,
                attn_dp_size=2,
                attn_cp_size=1,
                attn_dp_enabled=True,
                moe_ep_size=16,
                moe_dp_size=1,
                moe_tp_size=1,
            ):
                padded = get_sparse_kv_budget(num_layers=4, **options)
                self.assertEqual(padded.device_kv_bytes, 3 * 4 * 8192 * 1152)
                self.assertEqual(padded.resident_rows, unpadded.resident_rows)
                self.assertEqual(padded.copy_sfa_query_heads, 16)
                self.assertEqual(padded.managed_hbm_bytes, unpadded.managed_hbm_bytes)

    def test_sparse_mtp_budget_rows_follow_attention_dp_worker_capacity(self):
        """Budget the target manager per attention-DP worker, including PD slots."""
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config import (
            get_sparse_kv_budget,
        )
        from sglang.srt.model_executor.pool_configurator import DefaultPoolConfigurator

        mr = _make_model_runner(
            self,
            num_layers=4,
            use_mla_backend=True,
            page_size=128,
            speculative_algorithm="EAGLE",
            speculative_num_steps=2,
            speculative_num_draft_tokens=3,
            speculative_eagle_topk=1,
        )
        _configure_dsa_model(mr)
        mr.kv_cache_dtype = torch.bfloat16
        mr.spec_algorithm.is_eagle.return_value = True
        mr.spec_algorithm.is_none.return_value = False
        mr.spec_aux_config.eagle_draft_num_layers = 1

        cases = (
            # requested, attention-DP, outer DP, PD extras, expected rows
            (8, 1, 1, 0, 9),
            (8, 2, 1, 0, 5),
            (8, 4, 1, 0, 3),
            (8, 1, 2, 0, 9),
            (2, 4, 1, 0, 2),
            (10, 4, 1, 3, 6),
        )
        with (
            envs.SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD.override(True),
            envs.SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA.override(True),
            envs.SGLANG_NPU_SPARSE_KV_CACHE_SIZE.override(8192),
            patch(
                "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.is_npu",
                return_value=True,
            ),
            patch("sglang.srt.model_executor.pool_configurator._is_npu", True),
            patch(
                "sglang.srt.mem_cache.kv_cache_configurator._should_elide_dsa_index_k",
                return_value=True,
            ),
            patch(
                "sglang.srt.layers.cp.utils.get_glm_dsa_cp_layer_shard_info",
                return_value=(None, 1),
            ),
            patch(
                "sglang.srt.layers.cp.utils.get_glm_dsa_layer_split_effective_num_layers",
                side_effect=lambda kvc, count: count,
            ),
            patch(
                "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.is_fused_sparse_kv_offload_enabled",
                return_value=True,
            ),
            patch(
                "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.get_sparsity_driven_kv_offload_sparse_context_len",
                return_value=2048,
            ),
            patch(
                "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.get_sparse_kv_budget",
                wraps=get_sparse_kv_budget,
            ) as mock_sparse_budget,
            mock_cpu_env(tp_size=16),
        ):
            for requested, attn_dp, dp, extra, expected_rows in cases:
                with self.subTest(
                    requested=requested,
                    attn_dp=attn_dp,
                    dp=dp,
                    extra=extra,
                ):
                    mock_sparse_budget.reset_mock()
                    with (
                        get_context().override_server_args(
                            attention_backend="ascend",
                            max_running_requests=requested,
                            page_size=128,
                            speculative_algorithm="EAGLE",
                            speculative_num_steps=2,
                            speculative_num_draft_tokens=3,
                            speculative_eagle_topk=1,
                            disaggregation_mode="decode" if extra else "null",
                            disaggregation_decode_extra_slots=extra,
                        ),
                        get_parallel().override(
                            dp_size=dp,
                            tp_size=16,
                            attn_tp_size=16 // attn_dp,
                            attn_dp_size=attn_dp,
                        ),
                    ):
                        mr.dp_size = dp
                        mr.attn_dp_size = attn_dp
                        mr.sparse_kv_budget_plan = None
                        configurator = DefaultPoolConfigurator(mr)
                        self.assertIsNone(mr.sparse_kv_budget_plan)
                        mock_sparse_budget.assert_not_called()
                        configurator.calculate_pool_sizes(1 << 30, 128)
                        plan = mr.sparse_kv_budget_plan
                        self.assertEqual(plan.request_rows, expected_rows)
                        self.assertEqual(plan.resident_rows, expected_rows - extra)
                        self.assertEqual(plan.num_layers, 4)

                    mock_sparse_budget.assert_called_once()

    def test_pd_sparse_requests_share_the_token_pool(self):
        self._check_sparse_running_limit("decode", 3)

    def test_pd_sparse_prompt_limit_reserves_receive_pages(self):
        from sglang.srt.managers.tp_worker import TpModelWorker
        from sglang.srt.managers.utils import get_input_length_error

        runner = _make_model_runner(self, num_layers=4, use_mla_backend=True)
        _configure_dsa_model(runner)
        runner.model_config.context_len = 1 << 20
        runner.logical_max_total_num_tokens = 750080
        runner.effective_logical_max_total_num_tokens = 750080
        runner.token_to_kv_pool.sparse_kv_budget_plan = object()
        worker = SimpleNamespace(
            model_runner=runner,
            model_config=runner.model_config,
            device="npu",
            random_seed=42,
            dllm_algorithm=None,
        )
        with get_context().override_server_args(
            disaggregation_mode="decode", num_reserved_decode_tokens=513, page_size=128
        ):
            limit = TpModelWorker.get_worker_info(worker)[5]
            self.assertEqual(limit, 749440)
            self.assertIsNone(get_input_length_error(limit, limit, is_multimodal=False))
            self.assertIsNotNone(
                get_input_length_error(limit + 1, limit, is_multimodal=False)
            )
            runner.token_to_kv_pool.sparse_kv_budget_plan = None
            self.assertGreater(TpModelWorker.get_worker_info(worker)[5], limit)

    def test_mixed_sparse_best_effort_sets_the_running_limit(self):
        self._check_sparse_running_limit("null", 0)

    def _check_sparse_running_limit(self, mode, extra_rows):
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fused_budget import (
            resolve_sparse_kv_budget,
        )
        from sglang.srt.mem_cache.allocation_sizing import (
            get_req_to_token_row_width,
        )
        from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator

        page_size = 128
        max_running_requests, attn_dp_size = 8, 2
        cache_tokens = 6144
        mr = _make_model_runner(
            self,
            num_layers=4,
            use_mla_backend=True,
            page_size=page_size,
            max_running_requests=max_running_requests,
            disaggregation_mode=mode,
            disaggregation_decode_extra_slots=extra_rows,
            speculative_algorithm="EAGLE",
            speculative_num_steps=2,
            speculative_num_draft_tokens=3,
            speculative_eagle_topk=1,
        )
        mr.attn_dp_size = attn_dp_size
        _configure_dsa_model(mr)
        mr.kv_cache_dtype = torch.bfloat16
        mr.spec_algorithm.is_eagle.return_value = True
        mr.spec_algorithm.is_none.return_value = False
        mr.spec_aux_config.eagle_draft_num_layers = 1
        mr.config_from_budget.side_effect = lambda budget: (
            KVCacheConfigurator.config_from_budget(mr, budget)
        )
        mr._apply_token_constraints.side_effect = lambda tokens: (
            KVCacheConfigurator._apply_token_constraints(mr, tokens)
        )
        mr.resolve_max_num_reqs.side_effect = lambda tokens: (
            KVCacheConfigurator.resolve_max_num_reqs(mr, tokens)
        )
        mr._req_pool_pre_alloc_size.side_effect = lambda: (
            KVCacheConfigurator._req_pool_pre_alloc_size(mr)
        )

        server_args = dict(
            attention_backend="ascend",
            disaggregation_mode=mode,
            disaggregation_transfer_backend="ascend",
            prefill_max_requests=0,
            disaggregation_decode_extra_slots=extra_rows,
            page_size=page_size,
            max_running_requests=max_running_requests,
            num_reserved_decode_tokens=8192,
            speculative_algorithm="EAGLE",
            speculative_num_steps=2,
            speculative_num_draft_tokens=3,
            speculative_eagle_topk=1,
        )
        with (
            get_context().override_server_args(**server_args, max_total_tokens=None),
            envs.SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD.override(True),
            envs.SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA.override(True),
            envs.SGLANG_NPU_SPARSE_KV_CACHE_SIZE.override(cache_tokens),
            patch(
                "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.is_npu",
                return_value=True,
            ),
            patch("sglang.srt.model_executor.pool_configurator._is_npu", True),
            patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
                return_value=False,
            ),
            mock_cpu_env(tp_size=attn_dp_size),
            get_parallel().override(
                dp_size=attn_dp_size, attn_tp_size=1, attn_dp_size=attn_dp_size
            ),
        ):
            # Target and draft Indexer K plus the draft's full MLA KV.
            index_k_and_draft_bytes_per_token = 5 * 128 * 2 + 576 * 2

            context_len = get_req_to_token_row_width(mr.model_config.context_len)
            aligned_context_len = (context_len + page_size - 1) // page_size * page_size
            slot_map_bytes_per_request = aligned_context_len * 4 * torch.int32.itemsize
            fixed_slot_map_bytes = 2 * slot_map_bytes_per_request
            request_bytes = (
                cache_tokens * 4 * 576 * 2
                + aligned_context_len * index_k_and_draft_bytes_per_token
                + slot_map_bytes_per_request
            )

            # The tightest of HBM, complete contexts and the per-rank request limit wins.
            mixed_cases = (
                (2 * request_bytes + fixed_slot_map_bytes - 1, None, 1),
                (2 * request_bytes + fixed_slot_map_bytes, None, 2),
                (5 * request_bytes + fixed_slot_map_bytes, 3 * aligned_context_len, 3),
                (
                    5 * request_bytes + fixed_slot_map_bytes,
                    3 * aligned_context_len - 1,
                    2,
                ),
                (2 * request_bytes + fixed_slot_map_bytes, 5 * aligned_context_len, 2),
                (5 * request_bytes + fixed_slot_map_bytes, None, 4),
            )
            # PD keeps four resident slots even with only one window of tokens.
            pd_available = 6 * request_bytes + fixed_slot_map_bytes
            pd_cases = (
                (pd_available, None, 4),
                (pd_available, aligned_context_len, 4),
                (pd_available, 3 * aligned_context_len - 1, 4),
            )
            for available, cap, bs in pd_cases if mode == "decode" else mixed_cases:
                with self.subTest(available=available, cap=cap):
                    mr.sparse_kv_budget_plan = None
                    mr._profile_available_bytes.return_value = available
                    with (
                        get_schedule().override(max_total_tokens=cap),
                        patch(
                            "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.resolve_sparse_kv_budget",
                            wraps=resolve_sparse_kv_budget,
                        ) as resolve_plan,
                    ):
                        sizes, sizing = KVCacheConfigurator._resolve_memory_pool_config(
                            mr, pre_model_load_memory=0
                        )
                    self.assertEqual(resolve_plan.call_count, 1)
                    self.assertEqual(sizes.max_running_requests, bs)
                    plan = mr.sparse_kv_budget_plan
                    tokens = (
                        available - plan.managed_hbm_bytes
                    ) // index_k_and_draft_bytes_per_token
                    if cap is not None:
                        tokens = min(tokens, cap)
                    tokens = tokens // page_size * page_size
                    self.assertEqual(sizes.max_total_num_tokens, tokens)
                    index_k_and_draft_bytes = tokens * index_k_and_draft_bytes_per_token
                    planned_bytes = plan.managed_hbm_bytes + index_k_and_draft_bytes
                    self.assertEqual(
                        sizing.full_context_bytes_per_request, request_bytes
                    )
                    self.assertEqual(sizing.available_bytes, available)
                    self.assertEqual(sizing.planned_bytes, planned_bytes)
                    self.assertEqual(
                        sizing.index_k_and_draft_bytes, index_k_and_draft_bytes
                    )
                    self.assertEqual(plan.resident_rows, bs + 1)
                    self.assertEqual(plan.request_rows, bs + extra_rows + 1)
                    for name in ("device_k_buffer", "device_v_buffer"):
                        self.assertEqual(plan.resident_buffers[name].shape[0], bs + 1)
                    self.assertEqual(
                        plan.resident_buffers["device_slot_map"].shape[0],
                        bs + 2,
                    )
                    self.assertEqual(
                        plan.slot_map_bytes,
                        (bs + 2) * slot_map_bytes_per_request,
                    )
                    self.assertEqual(
                        plan.resident_buffers["last_prefix"].shape[0], bs + 2
                    )

            mixed_errors = (
                (
                    5 * request_bytes + fixed_slot_map_bytes,
                    aligned_context_len - 1,
                    rf"max_total_tokens={aligned_context_len - 1}",
                ),
                (
                    request_bytes + fixed_slot_map_bytes - 1,
                    None,
                    "one sparse KV resident row",
                ),
                (request_bytes + fixed_slot_map_bytes, None, "Not enough memory"),
            )
            pd_errors = (
                (request_bytes, None, "Not enough HBM"),
                (pd_available, 10 * aligned_context_len, "Not enough HBM"),
            )
            for available, cap, error in (
                pd_errors if mode == "decode" else mixed_errors
            ):
                with self.subTest(available=available, cap=cap):
                    mr.sparse_kv_budget_plan = None
                    mr._profile_available_bytes.return_value = available
                    with get_schedule().override(max_total_tokens=cap):
                        with self.assertRaisesRegex(RuntimeError, error):
                            KVCacheConfigurator._resolve_memory_pool_config(
                                mr, pre_model_load_memory=0
                            )
                    self.assertIsNone(mr.sparse_kv_budget_plan)


if __name__ == "__main__":
    unittest.main()
