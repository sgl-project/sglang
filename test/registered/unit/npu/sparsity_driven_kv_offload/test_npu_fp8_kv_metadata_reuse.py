"""CPU tests for FP8 KV LIM scales and owner-plan reuse."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.test.ascend.fp8_kv_fixtures import (
    PACKED_ROW_BYTES,
    fp8_kv_manager,
    patch_sys_modules,
)
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=1, suite="extra-a-test-npu")


def test_fp8_lim_reuses_base_metadata_but_consumes_per_layer_scales():
    metadata_calls = []

    def prepare_metadata(**kwargs):
        metadata_calls.append(kwargs)
        kwargs["actual_seq_lengths_kv"].copy_(torch.tensor([11, 0]))

    def prepare_lim(**kwargs):
        kwargs["lengths"].copy_(kwargs["seq_lens"])
        kwargs["cache_sizes"].copy_(torch.tensor([kwargs["capacity"], 0]))
        kwargs["valid_rows"].copy_(torch.tensor([True, False]))
        kwargs["sparse_rows"].copy_(kwargs["valid_rows"])
        kwargs["safe_slots"].copy_(kwargs["request_slots"])
        kwargs["resident_safe_slots"].copy_(kwargs["request_slots"])
        kwargs["request_states"].zero_()

    kernels = {
        "sgl_kernel_npu.operators.attention.prepare_copy_sfa_metadata": SimpleNamespace(
            prepare_copy_sfa_metadata=prepare_metadata
        )
    }
    with fp8_kv_manager(resident_rows=2) as manager, patch_sys_modules(kernels):
        batch, width, capacity = 2, 4, manager.budget.cache_tokens
        rows = batch * width
        adapter = manager.lim_adapter
        adapter._fused_prepare_lim_metadata.side_effect = prepare_lim
        forward_batch = SimpleNamespace(
            batch_size=batch,
            seq_lens=torch.tensor([9000, 100], dtype=torch.int32),
            positions=torch.arange(rows),
            req_pool_indices=torch.tensor([1, 0]),
            forward_mode=SimpleNamespace(is_decode=lambda: False),
            spec_info=SimpleNamespace(num_tokens_per_req=width),
        )
        query_scale = torch.arange(rows, dtype=torch.float16).view(rows, 1)
        key_scale = torch.ones(3, dtype=torch.float16)
        slot_pools = [torch.zeros((4, capacity), dtype=torch.int32) for _ in range(2)]

        def select(slot_pool, *, reuse_metadata=False):
            return adapter.select(
                query=torch.zeros((rows, 1, 128), dtype=torch.int8),
                weights=torch.zeros((rows, 1), dtype=torch.bfloat16),
                key=torch.zeros(1, dtype=torch.int8),
                block_table=torch.zeros((batch, 2), dtype=torch.int32),
                forward_batch=forward_batch,
                slot_pool=slot_pool,
                query_scale=query_scale,
                key_scale=key_scale,
                reuse_metadata=reuse_metadata,
            )

        first = select(slot_pools[0])
        manager.prepare_copy_sfa_plan(first)
        second = select(slot_pools[1], reuse_metadata=True)
        manager.prepare_copy_sfa_plan(second)

        adapter._fused_prepare_lim_metadata.assert_called_once()
        assert adapter.operator.call_count == 2
        assert adapter.operator.call_args.kwargs["slot_pool"] is slot_pools[1]
        assert (
            adapter.operator.call_args.kwargs["query_scale"].data_ptr()
            == query_scale.data_ptr()
        )
        assert adapter.operator.call_args.kwargs["key_scale"] is key_scale
        assert len(metadata_calls) == 2
        assert adapter.actual_seq_lengths_kv.tolist() == [11, 0]


@pytest.mark.parametrize(
    "width,padded_heads", [(1, 1), (4, 2)], ids=["decode", "verify"]
)
def test_fp8_copy_sfa_consumes_the_explicitly_prepared_plan(width, padded_heads):
    with fp8_kv_manager(resident_rows=2, query_heads=padded_heads) as manager:
        batch, capacity = 2, manager.budget.cache_tokens
        rows = batch * width
        manager.lim_adapter.actual_seq_lengths_kv.copy_(torch.tensor([11, 0]))
        manager.lim_adapter._pre_cache_sizes.copy_(torch.tensor([capacity, 0]))
        manager.planner_hbm_block_table.copy_(torch.tensor([[0, 1], [2, 3]]))
        manager._copy_sfa_operator.side_effect = lambda *args, **kwargs: args[17].copy_(
            args[0]
        )
        plan = SimpleNamespace(
            valid_rows=torch.tensor([True, False]),
            query_width=width,
            device_slots=torch.zeros((rows, 3), dtype=torch.int32),
            source_ids=torch.zeros((rows, 3), dtype=torch.int32),
            topk_misses=torch.zeros(rows, dtype=torch.int32),
            miss_sources=torch.zeros((batch, 3), dtype=torch.int32),
            miss_slots=torch.zeros((batch, 3), dtype=torch.int32),
            miss_counts=torch.zeros(batch, dtype=torch.int32),
            request_safe_slots=torch.tensor([1, 0], dtype=torch.int32),
        )
        current = (
            torch.zeros((rows + 1, PACKED_ROW_BYTES), dtype=torch.int8),
            torch.arange(rows + 1),
            torch.ones(rows + 1, dtype=torch.bool),
        )
        query_nope = torch.arange(rows * 1024, dtype=torch.float32).view(rows, 1, 1024)[
            ..., ::2
        ]
        query_rope = query_nope[..., :64]
        output = manager.copy_sfa_attention(
            SimpleNamespace(layer_id=0, scaling=0.1),
            query_nope,
            query_rope,
            plan,
            current,
        )

        torch.testing.assert_close(output, query_nope.flatten(1))
        args, kwargs = manager._copy_sfa_operator.call_args
        for query in args[:2]:
            assert query.is_contiguous()
            assert query.shape[:2] == (rows, padded_heads)
            assert query[:, 1:].count_nonzero() == 0
        torch.testing.assert_close(args[1][:, :1], query_rope)
        assert args[2].shape == (
            batch * capacity // manager.page_size,
            manager.page_size,
            1,
            PACKED_ROW_BYTES,
        )
        assert args[5].max().item() == args[2].shape[0] - 1
        assert args[10].tolist() == [width, rows]
        assert (
            args[11].data_ptr() == manager.lim_adapter.actual_seq_lengths_kv.data_ptr()
        )
        for name, value in zip(("current", "positions", "current_valid"), current):
            torch.testing.assert_close(kwargs[name], value[:rows])
        assert kwargs["native_lim_plan"] is True


def test_fp8_prefill_resets_only_the_current_layer_resident_extent():
    with fp8_kv_manager() as manager:
        manager.resident_pool.short_resident_end.fill_(7)
        manager.resident_pool.last_prefix.fill_(9)
        pack = Mock(return_value=torch.zeros((2, PACKED_ROW_BYTES), dtype=torch.int8))
        modules = {
            "sglang.srt.hardware_backend.npu.kv_capability": SimpleNamespace(
                DSA_KV_QUANT_BLOCK_SIZE=128
            ),
            "sglang.srt.hardware_backend.npu.memory_pool_npu": SimpleNamespace(
                pack_dsa_quant_kv_cache=pack
            ),
        }
        batch = SimpleNamespace(
            batch_size=2,
            req_pool_indices=torch.tensor([1, 2, -1]),
            forward_mode=SimpleNamespace(is_extend_without_speculative=lambda: True),
        )
        rows = (
            torch.arange(2),
            torch.arange(2),
            torch.arange(2),
            torch.ones(2, dtype=torch.bool),
        )
        with patch_sys_modules(modules):
            manager.offload_v2(
                torch.zeros((2, 1, 512)),
                torch.zeros((2, 1, 64)),
                SimpleNamespace(layer_id=1),
                batch,
                offload_rows=rows,
            )

        assert manager.resident_pool.short_resident_end.tolist() == [
            [7, 7, 7, 7],
            [7, -1, -1, 7],
        ]
        assert torch.all(manager.resident_pool.last_prefix == 9)
        manager.host_pool.publish.assert_called_once()
        assert pack.call_args.kwargs["quant_block_size"] == 128
        assert pack.call_args.kwargs["dtype"] == torch.float8_e4m3fn


def test_fp8_kv_manager_scopes_stub_mocks_per_fixture():
    package = "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload"
    stub_module_name = "sgl_kernel_npu.sparsity_driven_kv_offload"
    manager_modules = (
        f"{package}.fp8_kv_manager",
        f"{package}.fused_manager",
    )
    seen = []
    for _ in range(2):
        with fp8_kv_manager():
            stub_mock = sys.modules[stub_module_name].unidex_copy_inplace
            for module_name in manager_modules:
                assert sys.modules[module_name].unidex_copy_inplace is stub_mock
            seen.append(stub_mock)

    assert seen[0] is not seen[1]
    for module_name in manager_modules:
        bound = sys.modules[module_name].unidex_copy_inplace
        assert all(bound is not mock for mock in seen)


def test_patch_sys_modules_restores_blocked_module():
    name = "sglang.test.ascend.fp8_kv_fixtures_blocked_module"
    sys.modules[name] = None
    try:
        with patch_sys_modules({name: object()}):
            assert sys.modules[name] is not None
        assert sys.modules[name] is None
    finally:
        sys.modules.pop(name, None)


def test_fp8_kv_manager_preserves_existing_kernel_binding():
    package = "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload"
    with fp8_kv_manager():
        module = sys.modules[f"{package}.fp8_kv_manager"]

    outer = Mock()
    with patch.object(module, "unidex_copy_inplace", outer):
        with fp8_kv_manager():
            assert module.unidex_copy_inplace is not outer
        assert module.unidex_copy_inplace is outer


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
