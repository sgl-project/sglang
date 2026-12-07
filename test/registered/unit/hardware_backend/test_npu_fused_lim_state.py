"""CPU contracts for native-only sparse offload and actual query geometry."""

import importlib
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.configs.model_config import AttentionArch, ModelConfig
from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fused_budget import (
    resolve_sparse_kv_budget,
)
from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fused_lim import (
    LIMDecodeAdapter,
    sparse_query_width,
)
from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.resident_pool import (
    ResidentKVPool,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, stage="base-a", runner_config="cpu")


class TestLIMState(CustomTestCase):
    def assert_buffers_match(self, owner, specs):
        for name, spec in specs.items():
            value = getattr(owner, name)
            values = value if isinstance(value, list) else [value]
            self.assertEqual(len(values), spec.count)
            for tensor in values:
                self.assertEqual(tuple(tensor.shape), spec.shape)
                self.assertEqual(tensor.dtype, spec.dtype)

    def options(self, **kwargs):
        model_config = object.__new__(ModelConfig)
        model_config.attention_arch = AttentionArch.MLA
        model_config.num_key_value_heads = 64
        model_config.kv_lora_rank = 512
        model_config.qk_rope_head_dim = 64
        model_config.index_head_dim = 128
        model_config.hf_config = SimpleNamespace(
            architectures=["GlmMoeDsaForCausalLM"],
            index_head_dim=128,
            index_n_heads=64,
            index_topk=2048,
        )
        return dict(
            model_config=model_config,
            page_size=128,
            copy_sfa_query_heads=128,
            request_rows=3,
            context_len=32768,
            num_layers=2,
            top_k=2048,
            kv_bytes_per_token=1152,
            **kwargs,
        )

    def test_model_index_heads_do_not_change_lim_scale_free_budget(self):
        options = self.options()
        options["model_config"].hf_config.index_n_heads = 32
        small = resolve_sparse_kv_budget(**options)
        options["model_config"].hf_config.index_n_heads = 64
        large = resolve_sparse_kv_budget(**options)
        self.assertNotIn("query_scale", small.adapter_buffers)
        self.assertNotIn("query_scale", large.adapter_buffers)
        self.assertEqual(large.managed_hbm_bytes, small.managed_hbm_bytes)

    def test_lim_source_addressing_limit(self):
        options = self.options()
        options["context_len"] = 2**21
        self.assertEqual(resolve_sparse_kv_budget(**options).context_len, 2**21)
        options["context_len"] += 1
        with self.assertRaisesRegex(ValueError, "context length"):
            resolve_sparse_kv_budget(**options)

    def test_query_geometry_uses_actual_verify_width(self):
        for width in (1, 2, 3, 4, 5, 8, 14):
            batch = SimpleNamespace(
                forward_mode=ForwardMode.TARGET_VERIFY,
                spec_info=SimpleNamespace(num_tokens_per_req=width),
            )
            self.assertEqual(sparse_query_width(batch), width)
            batch.forward_mode = ForwardMode.DECODE
            self.assertEqual(sparse_query_width(batch), 1)

    def test_budget_defaults_to_configured_union_capacity(self):
        for width in (1, 2, 3, 4, 5, 8, 14):
            budget = resolve_sparse_kv_budget(**self.options(max_query_width=width))
            self.assertEqual(budget.cache_tokens, width * 2048)

    def test_compact_resident_budget_preserves_raw_request_geometry(self):
        options = self.options(resident_rows=3)
        options.update(request_rows=103)
        plan = resolve_sparse_kv_budget(**options)
        self.assertEqual((plan.request_rows, plan.resident_rows), (103, 3))
        self.assertEqual(plan.resident_buffers["device_k_buffer"].shape[0], 3)
        self.assertEqual(plan.resident_buffers["device_v_buffer"].shape[0], 3)
        self.assertEqual(plan.resident_buffers["device_slot_map"].shape[0], 4)
        self.assertEqual(plan.resident_buffers["short_resident_end"].shape, (2, 103))
        self.assertEqual(plan.resident_buffers["request_to_resident"].shape, (103,))
        self.assertEqual(plan.resident_buffers["last_prefix"].shape, (4,))
        self.assertEqual(plan.adapter_buffers["resident_safe_slots"].shape, (3,))
        options["request_rows"] = 3
        identity = resolve_sparse_kv_budget(**options)
        self.assertNotIn("request_to_resident", identity.resident_buffers)
        self.assertEqual(plan.device_kv_bytes, identity.device_kv_bytes)
        self.assertEqual(plan.resident_rows, identity.resident_rows)

    def test_optional_prefill_workspace_budget_and_fallback(self):
        base = resolve_sparse_kv_budget(**self.options())
        plan = resolve_sparse_kv_budget(**self.options(prefill_workspace_tokens=129))
        self.assertEqual(base.prefill_workspace_tokens, 0)
        self.assertEqual(plan.prefill_workspace_tokens, 129)
        self.assertEqual(plan.kv_head_num, 1)
        for name, width in (("device_k_buffer", 512), ("device_v_buffer", 64)):
            self.assertEqual(
                plan.resident_buffers[name].shape,
                (plan.resident_rows, plan.cache_tokens, plan.kv_head_num, width),
            )
        self.assertNotIn("prefill_packed", plan.manager_buffers)
        for name, width in (
            ("prefill_nope", 512),
            ("prefill_rope", 64),
        ):
            spec = plan.manager_buffers[name]
            self.assertEqual(spec.shape, (129, 1, width))
            self.assertEqual(spec.dtype, torch.bfloat16)
        self.assertEqual(plan.managed_hbm_bytes - base.managed_hbm_bytes, 129 * 576 * 2)
        self.assertEqual(plan.prefill_workspace_bytes, 129 * 576 * 2)
        without_workspace = plan.without_prefill_workspace()
        self.assertEqual(plan.prefill_workspace_tokens, 129)
        self.assertIn("prefill_nope", plan.manager_buffers)
        self.assertEqual(without_workspace.managed_hbm_bytes, base.managed_hbm_bytes)
        self.assertNotIn("prefill_nope", without_workspace.manager_buffers)

    def test_budget_rejects_insufficient_union_capacity_and_width(self):
        for width in (2, 3, 5, 14):
            with self.assertRaisesRegex(ValueError, "query"):
                resolve_sparse_kv_budget(
                    **self.options(max_query_width=width, cache_tokens=2048)
                )
        for width in (0, 15):
            with self.assertRaisesRegex(ValueError, "query"):
                resolve_sparse_kv_budget(**self.options(max_query_width=width))

    def test_pool_sizing_reserves_token_capacity_before_workspace(self):
        from sglang.srt.model_executor.pool_configurator import DefaultPoolConfigurator

        for cap, min_pool_tokens, fits in (
            (65536, 32768, True),
            (65536, 32768, False),
            (129, 256, True),
            (129, 256, False),
        ):
            plan = resolve_sparse_kv_budget(
                **self.options(prefill_workspace_tokens=129)
            )
            configurator = DefaultPoolConfigurator.__new__(DefaultPoolConfigurator)
            configurator._fused_sparse_kv = True
            configurator._fixed_overhead_bytes = 256
            configurator._kvc = SimpleNamespace(
                sparse_kv_budget_plan=None,
                model_config=None,
                kv_cache_dtype=None,
                attn_dp_size=1,
            )
            configurator._cell_size = 8
            configurator._num_layers = 1
            required = (
                configurator._fixed_overhead_bytes
                + plan.managed_hbm_bytes
                + min_pool_tokens * configurator._cell_size
            )
            with (
                patch(
                    "sglang.srt.model_executor.pool_configurator.get_schedule",
                    return_value=SimpleNamespace(max_total_tokens=cap),
                ),
                patch(
                    "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.build_sparse_kv_budget_options",
                    return_value={},
                ),
                patch(
                    "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.get_sparse_kv_budget",
                    return_value=plan,
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "Not enough memory"):
                    configurator.calculate_pool_sizes(0, 128)
                self.assertIsNone(configurator._kvc.sparse_kv_budget_plan)
                result = configurator.calculate_pool_sizes(
                    required - int(not fits), 128
                )
            selected = configurator._kvc.sparse_kv_budget_plan
            self.assertEqual(plan.prefill_workspace_tokens, 129)
            self.assertEqual(selected.prefill_workspace_tokens, 129 if fits else 0)
            if fits:
                self.assertEqual(result.max_total_num_tokens, min_pool_tokens)
            else:
                self.assertGreater(result.max_total_num_tokens, min_pool_tokens)
            # A later configurator uses the shared finalized decision.
            later = DefaultPoolConfigurator.__new__(DefaultPoolConfigurator)
            later._kvc = configurator._kvc
            later._fused_sparse_kv = True
            later._fixed_overhead_bytes = configurator._fixed_overhead_bytes
            later._cell_size = 8
            with self.assertRaisesRegex(RuntimeError, "Not enough memory"):
                later.calculate_pool_sizes(0, 128)
            self.assertIs(later._kvc.sparse_kv_budget_plan, selected)

    def test_batch_size_validation(self):
        plan = resolve_sparse_kv_budget(**self.options())
        for mode in ("graph", "eager"):
            plan.validate_batch_size(2, mode)
            plan.validate_batch_size(3, mode)
            with self.assertRaisesRegex(
                ValueError, f"{mode}.*exceeds.*resident_rows=3"
            ):
                plan.validate_batch_size(8, mode)

    def test_adapter_budget_matches_actual_dynamic_query_allocations(self):
        prefix = "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload."
        for width, indexer_heads in (
            (1, 32),
            (4, 32),
            (1, 64),
            (3, 64),
            (4, 64),
            (8, 64),
            (14, 64),
        ):
            options = self.options(max_query_width=width)
            options["model_config"].hf_config.index_n_heads = indexer_heads
            budget = resolve_sparse_kv_budget(**options)
            last_prefix = budget.resident_buffers["last_prefix"].allocate(
                "cpu", fill_value=-1
            )
            pre = ModuleType("pre")
            pre.fused_prepare_lim_metadata = Mock()
            with (
                patch(prefix + "fused_lim.load_fused_lim_operator", return_value=None),
                patch.dict(
                    "sys.modules",
                    {
                        "sgl_kernel_npu.operators.indexer.fused_prepare_lim_metadata": pre,
                    },
                ),
            ):
                adapter = LIMDecodeAdapter(
                    budget,
                    device="cpu",
                    last_prefix=last_prefix,
                    request_to_resident=None,
                )
            self.assertIs(adapter.last_prefix, last_prefix)
            allocated = sum(
                getattr(adapter, name).nbytes for name in budget.adapter_buffers
            )
            self.assertEqual(budget.adapter_bytes, allocated)
            self.assert_buffers_match(adapter, budget.adapter_buffers)
            self.assertEqual(
                adapter.query_ends.tolist(),
                [[i * j for j in range(1, 4)] for i in range(1, width + 1)],
            )
            self.assertFalse(hasattr(adapter, "query_scale"))
            self.assertFalse(hasattr(adapter, "key_scale"))
            for indices in (adapter.source_ids, adapter.device_slots):
                self.assertEqual(indices.shape, (3 * width, 2048))

    def test_plan_alignment_and_limits(self):
        for width in (1, 4):
            for batch in (3, 8):
                with self.subTest(width=width, batch=batch):
                    options = {
                        **self.options(),
                        "context_len": 4097,
                        "request_rows": batch,
                        "max_query_width": width,
                    }
                    plan = resolve_sparse_kv_budget(**options)
                    self.assertEqual(plan.context_len, 4224)
                    self.assertEqual(plan.resident_rows, batch)
        with self.assertRaises(ValueError):
            resolve_sparse_kv_budget(**self.options(kv_dtype=torch.float32))

    def test_manager_and_adapter_use_same_bound_plan(self):
        self._check_manager_and_adapter_plan(compact_pd=False)

    def test_pd_resident_rows_reuse_without_changing_request_ids(self):
        self._check_manager_and_adapter_plan(compact_pd=True)

    def _check_manager_and_adapter_plan(self, *, compact_pd):
        from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool, ReqToTokenPool

        native_package = ModuleType("sgl_kernel_npu")
        native_package.__path__ = []
        native_api = ModuleType("sgl_kernel_npu.sparsity_driven_kv_offload")
        native_api.unidex_copy_inplace = Mock()
        module_name = (
            "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fused_manager"
        )
        with patch.dict(
            sys.modules,
            {
                "sgl_kernel_npu": native_package,
                "sgl_kernel_npu.sparsity_driven_kv_offload": native_api,
            },
        ):
            fused_manager = importlib.import_module(module_name)

        prefix = "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload."
        plan = resolve_sparse_kv_budget(
            model_config=self.options()["model_config"],
            page_size=128,
            copy_sfa_query_heads=128,
            request_rows=6 if compact_pd else 4,
            resident_rows=3 if compact_pd else None,
            context_len=4097,
            num_layers=2,
            top_k=2048,
            kv_bytes_per_token=1152,
            max_query_width=4,
            cache_tokens=8192,
        )
        pool = object.__new__(MLATokenToKVPool)
        pool.size, pool.page_size, pool.layer_num, pool.start_layer = 4096, 128, 2, 0
        pool.store_dtype, pool.kv_lora_rank, pool.qk_rope_head_dim = (
            torch.bfloat16,
            512,
            64,
        )
        pool.get_index_k_buffer = lambda _: torch.empty(
            (33, 128, 1, 128), dtype=torch.bfloat16
        )
        pool.sparse_kv_budget_plan = plan
        pool.indexer_layer_ids = (1,)
        pool.get_index_k_buffer = Mock(return_value=pool.get_index_k_buffer(0))
        plan.bind_index_k_pool(pool)
        if compact_pd:
            from sglang.srt.disaggregation.decode import DecodeReqToTokenPool

            req_pool = DecodeReqToTokenPool(2, 4097, "cpu", False, pre_alloc_size=3)
        else:
            req_pool = ReqToTokenPool(2, 4097, "cpu", False)
        req_pool.req_to_token[-1, 4096] = 73
        pre, post = ModuleType("pre"), ModuleType("post")
        pre.fused_prepare_lim_metadata = Mock()
        post.prepare_copy_sfa_metadata = Mock()

        def host_pool(
            *, tokens, layers, page_size, head_num, widths, dtype, device, group
        ):
            return SimpleNamespace(
                buffers=[
                    [
                        torch.empty(
                            (tokens // page_size, page_size, head_num, width),
                            dtype=dtype,
                        )
                        for _ in range(layers)
                    ]
                    for width in widths
                ]
            )

        with (
            get_context().override_server_args(disaggregation_mode="null"),
            patch.object(
                fused_manager,
                "load_copy_sfa_operator",
                return_value=SimpleNamespace(
                    _schema=SimpleNamespace(
                        arguments=[SimpleNamespace(name="dram_rope_dev_ptr")]
                    )
                ),
            ),
            patch(prefix + "host_pool.HostKVPool", side_effect=host_pool),
            patch.object(
                fused_manager,
                "get_parallel",
                return_value=SimpleNamespace(attn_tp_group=object()),
            ),
            patch.object(
                torch, "npu", SimpleNamespace(current_device=lambda: 0), create=True
            ),
            patch(prefix + "fused_lim.load_fused_lim_operator", return_value=None),
            patch.dict(
                sys.modules,
                {
                    "sgl_kernel_npu.operators.indexer.fused_prepare_lim_metadata": pre,
                    "sgl_kernel_npu.operators.attention.prepare_copy_sfa_metadata": post,
                },
            ),
        ):
            with (
                patch.object(fused_manager, "get_eager_max_batch_size", return_value=8),
                patch.object(fused_manager, "ResidentKVPool") as resident_pool,
                self.assertRaisesRegex(ValueError, "eager.*exceeds.*resident_rows="),
            ):
                fused_manager.FusedSparseKVCacheManager(
                    req_pool, 2048, index_k_pool=pool
                )
            resident_pool.assert_not_called()
            manager = fused_manager.FusedSparseKVCacheManager(
                req_pool, 2048, index_k_pool=pool
            )
        request_ids = [5, 4] if compact_pd else [1, 2]
        resident_pool = manager.resident_pool
        self.assertIs(manager.lim_adapter.last_prefix, resident_pool.last_prefix)
        mapping = resident_pool.request_to_resident
        self.assertIs(manager.lim_adapter.request_to_resident, mapping)
        if compact_pd:
            lifecycle = req_pool.resident_row_lifecycle
            self.assertIs(lifecycle, resident_pool)
            self.assertEqual(mapping.tolist(), [0] * 6)
            self.assertEqual(lifecycle.available(), 2)
            lifecycle.admit(request_ids)
            self.assertEqual(lifecycle.available(), 0)
            self.assertEqual(mapping.tolist(), [0, 0, 0, 0, 2, 1])

        self.assertIs(manager.budget, plan)
        self.assert_buffers_match(manager, plan.manager_buffers)
        self.assert_buffers_match(resident_pool, plan.resident_buffers)
        self.assert_buffers_match(manager.lim_adapter, plan.adapter_buffers)
        self.assertEqual(
            [tuple(component[0].shape) for component in manager.host_pool.buffers],
            [
                (plan.host_token_capacity // pool.page_size, pool.page_size, 1, 512),
                (plan.host_token_capacity // pool.page_size, pool.page_size, 1, 64),
            ],
        )
        self.assertEqual(
            sum(t.nbytes for component in manager.host_pool.buffers for t in component),
            plan.host_kv_bytes,
        )
        self.assertIs(pool.sparse_kv_budget_plan, plan)
        pool.get_index_k_buffer.assert_called_with(1)

        def actual_bytes(owner, names):
            tensors = [getattr(owner, name) for name in names]
            return sum(
                t.numel() * t.element_size()
                for value in tensors
                for t in (value if isinstance(value, list) else [value])
            )

        self.assertEqual(
            actual_bytes(
                resident_pool,
                (
                    "device_k_buffer",
                    "device_v_buffer",
                    "device_slot_map",
                    "last_prefix",
                ),
            )
            + actual_bytes(manager.lim_adapter, plan.adapter_buffers),
            plan.managed_hbm_bytes,
        )
        self.assertFalse(hasattr(manager.lim_adapter, "key_scale"))

        self.assertEqual(
            manager.host_source_indices(
                torch.tensor([req_pool.req_to_token.shape[0] - 1, 99]),
                torch.tensor([4096, 9999]),
            ).tolist(),
            [73, 73],
        )
        # Exercise both native boundaries: selecting column zero would silently
        # truncate the plan, while a framework unsqueeze would break CopySFA's ABI.
        rows = 2 * plan.max_query_width
        source_values = torch.arange(rows * 2048, dtype=torch.int32).view(rows, 2048)
        slot_values = source_values.remainder(plan.cache_tokens)

        def native_lim(*tensors):
            self.assertEqual(len(tensors), 17)
            self.assertEqual(tensors[5].data_ptr(), tensors[6].data_ptr())
            torch.testing.assert_close(
                tensors[9], torch.tensor([1, 2], dtype=torch.int32)
            )
            self.assertEqual(tensors[11].shape, source_values.shape)
            self.assertEqual(tensors[12].shape, slot_values.shape)
            tensors[11].copy_(source_values)
            tensors[12].copy_(slot_values)

        adapter = manager.lim_adapter
        adapter.operator = native_lim
        adapter.request_safe_slots[:2].copy_(torch.tensor(request_ids))
        adapter.resident_safe_slots[:2].copy_(torch.tensor([1, 2]))
        adapter._pre_next_prefix[:2].zero_()
        adapter._pre_valid[:2].fill_(True)
        adapter._pre_cache_sizes[:2].copy_(torch.tensor([8192, 0]))
        adapter.block_table[:2].copy_(torch.arange(66).view(2, 33))
        with patch.dict(
            sys.modules,
            {"sgl_kernel_npu.operators.attention.prepare_copy_sfa_metadata": post},
        ):
            selection = adapter.select(
                query=torch.zeros(rows, 64, 128, dtype=torch.bfloat16),
                weights=torch.ones(rows, 64, dtype=torch.bfloat16),
                key=pool.get_index_k_buffer(1),
                block_table=torch.zeros(2, 33, dtype=torch.int32),
                forward_batch=SimpleNamespace(
                    batch_size=2,
                    forward_mode=ForwardMode.TARGET_VERIFY,
                    spec_info=SimpleNamespace(num_tokens_per_req=plan.max_query_width),
                    seq_lens=torch.zeros(2, dtype=torch.int32),
                    positions=torch.arange(rows, dtype=torch.int32),
                    req_pool_indices=torch.tensor(request_ids),
                ),
                slot_pool=manager.resident_pool.device_slot_map[0],
            )
            manager.prepare_copy_sfa_plan(selection)
        torch.testing.assert_close(selection.source_ids, source_values)
        torch.testing.assert_close(selection.device_slots, slot_values)
        self.assertEqual(selection.source_ids.data_ptr(), adapter.source_ids.data_ptr())
        self.assertEqual(
            selection.device_slots.data_ptr(), adapter.device_slots.data_ptr()
        )
        expected_kv_lens = torch.tensor(
            [plan.cache_tokens + plan.max_query_width - 1, 100],
            dtype=torch.int32,
        )

        def native_copy_sfa(*tensors, **kwargs):
            self.assertEqual(tensors[2].shape[-1], 512)
            self.assertEqual(tensors[3].shape[-1], 64)
            torch.testing.assert_close(
                tensors[4],
                torch.tensor([plan.max_query_width, rows], dtype=torch.int32),
            )
            self.assertEqual(
                tensors[4].data_ptr(),
                adapter.query_ends[plan.max_query_width - 1].data_ptr(),
            )
            self.assertEqual(tensors[6].data_ptr(), adapter._pre_cache_sizes.data_ptr())
            self.assertEqual(
                tensors[5].data_ptr(), adapter.actual_seq_lengths_kv.data_ptr()
            )
            torch.testing.assert_close(tensors[5], expected_kv_lens)
            torch.testing.assert_close(
                tensors[6], torch.tensor([8192, 0], dtype=torch.int32)
            )
            self.assertEqual(tensors[14].data_ptr(), adapter.block_table.data_ptr())
            torch.testing.assert_close(
                tensors[14], torch.arange(66, dtype=torch.int32).view(2, 33)
            )
            torch.testing.assert_close(
                kwargs["request_slots"], torch.tensor(request_ids, dtype=torch.int32)
            )
            self.assertEqual(
                kwargs["resident_end"].numel(), req_pool.req_to_token.shape[0]
            )
            self.assertEqual(tensors[7].ndim, 2)
            self.assertEqual(tensors[8].ndim, 2)
            torch.testing.assert_close(tensors[7], source_values)
            torch.testing.assert_close(tensors[8], slot_values)
            tensors[16].fill_(3)

        manager._copy_sfa_operator = native_copy_sfa

        def prepare_metadata(**kwargs):
            torch.testing.assert_close(
                kwargs["request_slots"], torch.tensor([1, 2], dtype=torch.int32)
            )
            self.assertEqual(
                kwargs["actual_seq_lengths_kv"].data_ptr(),
                adapter.actual_seq_lengths_kv.data_ptr(),
            )
            torch.testing.assert_close(
                kwargs["seq_lens"],
                torch.tensor([9000, 100], dtype=torch.int32),
            )
            kwargs["actual_seq_lengths_kv"].copy_(expected_kv_lens)

        post.prepare_copy_sfa_metadata.side_effect = prepare_metadata
        adapter._pre_lengths[:2].copy_(torch.tensor([9000, 100], dtype=torch.int32))
        with patch.dict(
            sys.modules,
            {"sgl_kernel_npu.operators.attention.prepare_copy_sfa_metadata": post},
        ):
            manager.prepare_copy_sfa_plan(selection)
            for _ in range(2):
                result = manager.copy_sfa_attention(
                    SimpleNamespace(layer_id=0, scaling=0.1),
                    torch.zeros(rows, 8, 512, dtype=torch.bfloat16),
                    torch.zeros(rows, 8, 64, dtype=torch.bfloat16),
                    selection,
                    (
                        torch.empty(rows, 1, 576, dtype=torch.bfloat16),
                        torch.arange(rows, dtype=torch.int32),
                        torch.ones(rows, dtype=torch.bool),
                    ),
                )
                torch.testing.assert_close(
                    adapter._pre_lengths[:2],
                    torch.tensor([9000, 100], dtype=torch.int32),
                )
        torch.testing.assert_close(
            result, torch.full((rows, 8 * 512), 3, dtype=result.dtype)
        )
        if compact_pd:
            slot_map = resident_pool.device_slot_map[0]
            slot_map[1].fill_(7)
            adapter.last_prefix[1].fill_(12)
            resident_pool.short_resident_end[:, 3].fill_(11)
            lifecycle.release(1)  # Transfer aborted before admission.
            self.assertEqual(lifecycle.available(), 0)
            lifecycle.admit([5])
            self.assertIs(resident_pool.device_slot_map[0], slot_map)
            self.assertTrue(slot_map[1].eq(7).all())
            self.assertEqual(adapter.last_prefix[1].item(), 12)
            lifecycle.release(5)
            self.assertEqual(mapping[5].item(), 1)
            self.assertEqual(lifecycle.available(), 1)
            lifecycle.admit([3])
            self.assertEqual(lifecycle.available(), 0)
            self.assertIs(resident_pool.request_to_resident, mapping)
            self.assertEqual(mapping.tolist(), [0, 0, 0, 1, 2, 0])
            self.assertTrue(slot_map[1].eq(-1).all())
            self.assertTrue(adapter.last_prefix[1].eq(-1).all())
            self.assertTrue(resident_pool.short_resident_end[:, 3].eq(-1).all())
        # Use the allocated index pages, including their dummy page, rather
        # than reconstructing the physical capacity from a logical size.
        pool.size = 3968

        self.assertEqual(plan.host_token_capacity, 4096 + 128)
        self.assertEqual(plan.host_kv_spec.shape, (4096 + 128, manager.head_num, 576))
        self.assertEqual(plan.host_kv_bytes, (4096 + 128) * 576 * 2 * 2)

    def test_metadata_reuse_commits_only_after_all_owners(self):
        adapter = LIMDecodeAdapter.__new__(LIMDecodeAdapter)
        adapter.capacity, adapter.rows = 8, 2
        adapter.last_prefix = torch.full((3,), -1, dtype=torch.int32)
        adapter.resident_safe_slots = torch.tensor([1], dtype=torch.int32)
        adapter.request_safe_slots = torch.tensor([1], dtype=torch.int32)
        adapter._pre_lengths = torch.zeros(1, dtype=torch.int32)
        adapter._pre_next_prefix = torch.zeros(1, dtype=torch.int32)
        adapter._pre_states = torch.zeros(1, dtype=torch.int32)
        adapter._pre_cache_sizes = torch.zeros(1, dtype=torch.int32)
        adapter._pre_valid = torch.ones(1, dtype=torch.bool)
        adapter._pre_sparse = torch.ones(1, dtype=torch.bool)
        adapter.block_table = torch.zeros((1, 1), dtype=torch.int32)
        adapter.query_ends = torch.ones((1, 1), dtype=torch.int32)
        for name in (
            "source_ids",
            "device_slots",
            "topk_misses",
            "miss_sources",
            "miss_slots",
        ):
            setattr(adapter, name, torch.zeros((1, 1), dtype=torch.int32))
        adapter.miss_counts = torch.zeros(1, dtype=torch.int32)
        adapter.operator = None
        adapter._prepared_batch = None
        slot_pool = torch.empty((1, 1), dtype=torch.int32)
        batch = SimpleNamespace(
            batch_size=1, forward_mode=ForwardMode.DECODE, seq_lens=torch.tensor([12])
        )
        seen = []

        def prepare(table, current, width):
            old = adapter.last_prefix[1].item()
            length = current.seq_lens[0].item()
            adapter._pre_states[0] = -1 if 0 <= old <= length else -2
            adapter._pre_lengths[0] = length
            adapter._pre_next_prefix[0] = length
            adapter._prepared_batch = current

        adapter._prepare_forward = Mock(side_effect=prepare)

        def native(**kwargs):
            seen.append(
                (kwargs["request_state"][0].item(), kwargs["seq_lens"][0].item())
            )

        args = {
            "query": torch.zeros((1, 1)),
            "weights": torch.zeros((1, 1)),
            "key": None,
            "block_table": None,
            "forward_batch": batch,
        }
        module = "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fused_lim"
        with patch(module + ".fused_lightning_indexer_manage", side_effect=native):
            for old, length in ((-1, 12), (12, 13), (13, 9)):
                batch.seq_lens[0] = length
                adapter.select(**args, slot_pool=slot_pool)
                adapter.select(**args, slot_pool=slot_pool, reuse_metadata=True)
                self.assertEqual(adapter.last_prefix[1].item(), old)
                adapter.commit_forward(1)
                self.assertEqual(adapter.last_prefix[1].item(), length)
        self.assertEqual(
            seen, [(-2, 12), (-2, 12), (-1, 13), (-1, 13), (-2, 9), (-2, 9)]
        )
        self.assertEqual(adapter._prepare_forward.call_count, 3)

    def test_host_bytes_are_unavailable_before_physical_pool_binding(self):
        plan = resolve_sparse_kv_budget(**self.options())
        with self.assertRaisesRegex(RuntimeError, "Bind the Indexer K pool"):
            _ = plan.host_kv_bytes

    def test_tp_suffix_does_not_extend_actual_query_windows(self):
        for width in (2, 3, 5, 8, 14):
            count = 2 * width + 3
            batch = SimpleNamespace(
                forward_mode=ForwardMode.TARGET_VERIFY,
                spec_info=SimpleNamespace(num_tokens_per_req=width),
                req_pool_indices=torch.tensor([1, 0]),
                seq_lens=torch.tensor([100, 0]),
                positions=torch.tensor(
                    list(range(100, 100 + width)) + [0] * (count - width)
                ),
                out_cache_loc=torch.tensor(list(range(width)) + [-1] * (count - width)),
            )
            self.assertEqual(sparse_query_width(batch), width)

    def test_resident_pool_invalidates_identity_and_bound_rows(self):
        identity = object.__new__(ResidentKVPool)
        identity.device = "cpu"
        identity.request_rows = identity.resident_rows = 3
        identity.request_to_resident = None
        identity.short_resident_end = torch.full((2, 3), 7, dtype=torch.int32)
        identity.device_slot_map = [torch.full((3, 4), 8, dtype=torch.int32)]
        identity.last_prefix = torch.full((3,), 9, dtype=torch.int32)
        identity.invalidate_request(-1)
        identity.invalidate_request(0)
        self.assertTrue(identity.device_slot_map[0].eq(8).all())
        identity.invalidate_request(1)
        self.assertTrue(identity.short_resident_end[:, 1].eq(-1).all())
        self.assertTrue(identity.device_slot_map[0][1].eq(-1).all())
        self.assertEqual(identity.last_prefix[1].item(), -1)

        compact = object.__new__(ResidentKVPool)
        compact.device = "cpu"
        compact.request_rows, compact.resident_rows = 4, 3
        compact.request_to_resident = torch.tensor([0, 0, 2, 0], dtype=torch.int32)
        compact._request_to_resident_cpu = [0, 0, 2, 0]
        compact.short_resident_end = torch.full((1, 4), 7, dtype=torch.int32)
        compact.device_slot_map = [torch.full((3, 4), 8, dtype=torch.int32)]
        compact.last_prefix = torch.full((3,), 9, dtype=torch.int32)
        compact.invalidate_request(-1)
        compact.invalidate_request(0)
        compact.invalidate_request(1)
        self.assertTrue(compact.device_slot_map[0].eq(8).all())
        compact.invalidate_request(2)
        self.assertTrue(compact.short_resident_end[:, 2].eq(-1).all())
        self.assertTrue(compact.device_slot_map[0][2].eq(-1).all())
        self.assertEqual(compact.last_prefix[2].item(), -1)


if __name__ == "__main__":
    unittest.main()
