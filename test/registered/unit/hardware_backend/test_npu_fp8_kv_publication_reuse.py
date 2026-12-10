"""CPU tests for FP8 KV publication and mixed-prefill metadata reuse."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, stage="base-a", runner_config="cpu")

PACKED_ROW_BYTES = 656


def _load_fused_attention(*, cp_enabled=False):
    module_path = (
        Path(__file__).parents[4]
        / "python/sglang/srt/hardware_backend/npu/sparsity_driven_kv_offload"
        / "fused_attention.py"
    )
    stubs = {
        name: ModuleType(name)
        for name in (
            "torch_npu",
            "sglang",
            "sglang.srt",
            "sglang.srt.layers",
            "sglang.srt.layers.attention",
            "sglang.srt.layers.attention.dsa",
            "sglang.srt.layers.attention.dsa.utils",
            "sglang.srt.model_executor",
            "sglang.srt.model_executor.forward_mode",
        )
    }
    stubs["sglang.srt.layers.attention.dsa.utils"].is_dsa_enable_prefill_cp = lambda: (
        cp_enabled
    )
    stubs["sglang.srt.model_executor.forward_mode"].ForwardMode = object
    spec = importlib.util.spec_from_file_location(
        "fp8_fused_attention_test", module_path
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


def test_publication_rows_are_built_once_per_target_forward():
    module = _load_fused_attention()
    publication_rows = tuple(torch.empty(2) for _ in range(4))
    plan = SimpleNamespace(query_width=1)
    metadata = SimpleNamespace(sparse_kv_lim_plan=plan, sparse_kv_offload_rows=None)
    manager = SimpleNamespace(
        start_layer=0,
        layer_num=2,
        lim_adapter=Mock(),
        prepare_offload_rows=Mock(return_value=publication_rows),
        offload_v2=Mock(
            return_value=(
                torch.empty(2, PACKED_ROW_BYTES, dtype=torch.int8),
                torch.arange(2),
                torch.ones(2, dtype=torch.bool),
            )
        ),
        copy_sfa_attention=Mock(return_value=torch.empty(2, 512)),
    )
    backend = SimpleNamespace(
        sparse_kv_manager=manager,
        forward_metadata=metadata,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
    )
    forward_batch = SimpleNamespace(
        batch_size=2,
        forward_mode=SimpleNamespace(is_extend_without_speculative=lambda: False),
    )
    tensors = {
        "q": torch.empty(2, 1, 512),
        "k": torch.empty(2, 1, 512),
        "v": torch.empty(2, 1, 512),
        "q_rope": torch.empty(2, 1, 64),
        "k_rope": torch.empty(2, 1, 64),
    }

    for layer_id in (0, 1):
        module.forward_fused_sparse_kv_offload(
            backend,
            layer=SimpleNamespace(layer_id=layer_id, tp_k_head_num=1),
            forward_batch=forward_batch,
            **tensors,
        )

    manager.prepare_offload_rows.assert_called_once_with(2, forward_batch)
    manager.lim_adapter.commit_forward.assert_called_once_with(2)
    assert metadata.sparse_kv_offload_rows is None
    assert metadata.sparse_kv_lim_plan is None
    assert manager.offload_v2.call_count == 2
    for call in manager.offload_v2.call_args_list:
        assert call.kwargs["offload_rows"] is publication_rows

    metadata.sparse_kv_lim_plan = plan
    module.forward_fused_sparse_kv_offload(
        backend,
        layer=SimpleNamespace(layer_id=0, tp_k_head_num=1),
        forward_batch=forward_batch,
        **tensors,
    )
    assert manager.prepare_offload_rows.call_count == 2
    manager.lim_adapter.commit_forward.assert_called_once()


def test_fp8_prefill_dispatches_before_the_generic_cp_path():
    module = _load_fused_attention(cp_enabled=True)
    fp8_prefill = Mock(return_value=torch.empty((2, 1, 512)))
    manager = SimpleNamespace(
        uses_fp8_kv=True,
        start_layer=0,
        layer_num=1,
        prepare_offload_rows=Mock(
            return_value=tuple(torch.arange(2) for _ in range(4))
        ),
        offload_v2=Mock(
            return_value=(
                torch.empty((2, PACKED_ROW_BYTES), dtype=torch.int8),
                torch.arange(2),
                torch.ones(2, dtype=torch.bool),
            )
        ),
    )
    metadata = SimpleNamespace(sparse_kv_offload_rows=None)
    backend = SimpleNamespace(
        sparse_kv_manager=manager,
        forward_metadata=metadata,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        do_cp_balance_attn=Mock(),
    )
    batch = SimpleNamespace(
        batch_size=2,
        forward_mode=SimpleNamespace(is_extend_without_speculative=lambda: True),
        attn_cp_metadata=object(),
    )
    fp8_prefill_attention = SimpleNamespace(forward_fp8_prefill_attention=fp8_prefill)
    with patch.dict(
        sys.modules,
        {
            "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fp8_prefill_attention": fp8_prefill_attention
        },
    ):
        result = module.forward_fused_sparse_kv_offload(
            backend,
            q=torch.zeros((2, 1, 512)),
            k=torch.zeros((2, 1, 512)),
            v=torch.zeros((2, 1, 512)),
            q_rope=torch.zeros((2, 1, 64)),
            k_rope=torch.zeros((2, 1, 64)),
            topk_indices=torch.zeros((2, 3), dtype=torch.int32),
            layer=SimpleNamespace(layer_id=0, tp_k_head_num=1),
            forward_batch=batch,
        )

    assert result.shape == (2, 1, 512)
    fp8_prefill.assert_called_once()
    backend.do_cp_balance_attn.assert_not_called()


@pytest.fixture
def fp8_prefill(monkeypatch):
    module_path = (
        Path(__file__).parents[4]
        / "python/sglang/srt/hardware_backend/npu/sparsity_driven_kv_offload"
        / "fp8_prefill_attention.py"
    )

    def copy_fp8_kv_rows_impl(
        source, destination, source_rows, destination_rows, valid
    ):
        source = source.reshape(-1, PACKED_ROW_BYTES)
        destination = destination.reshape(-1, PACKED_ROW_BYTES)
        valid = valid.bool()
        destination[destination_rows[valid]] = source[source_rows[valid]]

    copy_fp8_kv_rows = Mock(side_effect=copy_fp8_kv_rows_impl)
    shard = SimpleNamespace(
        get_dsa_token_shard_plan=Mock(return_value=None),
        dsa_token_shard_cumulative_query_lens=Mock(),
        dsa_token_shard_key_lens=Mock(),
    )
    stubs = {
        "sglang.srt.layers.attention.dsa.dsa_token_shard": shard,
        "sglang.srt.hardware_backend.npu.kv_capability": SimpleNamespace(
            DSA_KV_QUANT_BLOCK_SIZE=128
        ),
        "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fp8_kv_manager": SimpleNamespace(
            copy_fp8_kv_rows=copy_fp8_kv_rows
        ),
    }
    spec = importlib.util.spec_from_file_location(
        "fp8_prefill_attention_test", module_path
    )
    module = importlib.util.module_from_spec(spec)
    with monkeypatch.context() as m:
        for name, stub in stubs.items():
            m.setitem(sys.modules, name, stub)
        spec.loader.exec_module(module)

    host_rows = 3 * 256
    layer_0 = torch.zeros((host_rows, PACKED_ROW_BYTES), dtype=torch.int8)
    layer_1 = torch.zeros((host_rows, PACKED_ROW_BYTES), dtype=torch.int8)
    row_ids = torch.arange(host_rows, dtype=torch.int64)
    layer_0[:, 0] = (row_ids % 100).to(torch.int8)
    layer_1[:, 0] = -(row_ids % 100).to(torch.int8) - 1
    manager = SimpleNamespace(
        page_size=128,
        budget=SimpleNamespace(kv_bytes_per_token=PACKED_ROW_BYTES),
        start_layer=0,
        sparse_topk=3,
        host_kv_buffer=[layer_0, layer_1],
        host_source_indices=Mock(
            side_effect=lambda rows, positions: rows * 256 + positions
        ),
    )
    backend = SimpleNamespace(
        graph_mode=False,
        sparse_kv_manager=manager,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        forward_metadata=SimpleNamespace(
            actual_seq_lengths_q=torch.tensor([1, 2, 999]),
            block_tables=torch.tensor([[7, 8], [9, 10]], dtype=torch.int32),
            sparse_kv_fused_prefill_plan=None,
        ),
        _forward_fp8_sparse=Mock(side_effect=lambda q_nope, *_args, **_kwargs: q_nope),
    )
    return module, backend, copy_fp8_kv_rows, shard


@pytest.mark.parametrize(("heads", "kernel_heads"), [(4, 4), (12, 16), (48, 48)])
def test_mixed_fp8_prefill_builds_one_page_table_for_short_and_long_rows(
    fp8_prefill,
    heads,
    kernel_heads,
):
    module, backend, copy_fp8_kv_rows, _ = fp8_prefill
    batch = SimpleNamespace(
        batch_size=2,
        req_pool_indices=torch.tensor([1, 2, -1]),
        seq_lens=torch.tensor([1, 129, 0]),
        seq_lens_cpu=torch.tensor([1, 129, 0]),
        extend_seq_lens=torch.tensor([1, 1, 0]),
        forward_mode=ForwardMode.EXTEND,
    )
    q = torch.randn((2, heads, 512))
    q_rope = torch.randn((2, heads, 64))
    result = module.forward_fp8_prefill_attention(
        backend,
        q,
        q_rope,
        SimpleNamespace(layer_id=0, tp_q_head_num=heads, scaling=0.1),
        batch,
        torch.zeros((2, 3), dtype=torch.int32),
    )

    copy_fp8_kv_rows.assert_called_once()
    backend._forward_fp8_sparse.assert_called_once()
    args, kwargs = backend._forward_fp8_sparse.call_args
    assert args[0].shape == (2, kernel_heads, 512)
    assert args[1].shape == (2, kernel_heads, 64)
    assert args[2].shape == (3, 128, 1, PACKED_ROW_BYTES)
    torch.testing.assert_close(args[1][:, :heads], q_rope)
    torch.testing.assert_close(result, q)
    assert args[5].tolist() == [1, 2]
    assert args[6].tolist() == [1, 129]
    plan = backend.forward_metadata.sparse_kv_fused_prefill_plan
    assert kwargs["block_table"] is plan.block_table
    assert plan.block_table.tolist() == [[0, 0], [1, 2]]
    assert kwargs["block_table"] is not backend.forward_metadata.block_tables
    assert kwargs["tile_size"] == 128


def test_fp8_prefill_uses_rank_local_lengths_for_token_sharded_queries(
    fp8_prefill,
):
    module, backend, _, shard = fp8_prefill
    # Rank 6 of TP8 owns token 6 of an eight-token prefill and all its heads.
    batch = SimpleNamespace(
        batch_size=1,
        req_pool_indices=torch.tensor([0]),
        seq_lens=torch.tensor([8]),
        seq_lens_cpu=torch.tensor([8]),
        forward_mode=ForwardMode.EXTEND,
    )
    backend.forward_metadata.actual_seq_lengths_q = torch.tensor([8])
    shard.get_dsa_token_shard_plan.return_value = object()
    shard.dsa_token_shard_cumulative_query_lens.return_value = torch.tensor([1])
    shard.dsa_token_shard_key_lens.return_value = torch.tensor([7])
    indices = torch.tensor([[6, 5, 4]], dtype=torch.int32)
    module.forward_fp8_prefill_attention(
        backend,
        torch.zeros((1, 64, 512)),
        torch.zeros((1, 64, 64)),
        SimpleNamespace(layer_id=0, tp_q_head_num=64, scaling=0.1),
        batch,
        indices,
    )
    q_nope, q_pe, _, sparse_indices, _, query_lens, kv_lens = (
        backend._forward_fp8_sparse.call_args.args
    )
    assert q_nope.shape == (1, 64, 512)
    assert q_pe.shape == (1, 64, 64)
    torch.testing.assert_close(sparse_indices, indices[:, None])
    assert query_lens.tolist() == [1]
    assert kv_lens.tolist() == [7]


@pytest.mark.parametrize(
    ("graph_mode", "mode", "reuse"),
    [
        (False, ForwardMode.EXTEND, True),
        (True, ForwardMode.EXTEND, False),
        (False, ForwardMode.MIXED, False),
    ],
)
def test_fp8_prefill_plan_lifetime_across_layers_and_forwards(
    fp8_prefill, graph_mode, mode, reuse
):
    module, backend, copy_fp8_kv_rows, _ = fp8_prefill
    backend.graph_mode = graph_mode
    q = torch.zeros((2, 1, 512))
    q_rope = torch.zeros((2, 1, 64))
    indices = torch.zeros((2, 3), dtype=torch.int32)
    cases = [
        ([1, 2], [1, 129], [[0, 0], [1, 2]]),
        ([2, 1], [129, 1], [[0, 1], [2, 0]]),
    ]

    for forward_index, (requests, lengths, expected_table) in enumerate(cases):
        backend.forward_metadata = SimpleNamespace(
            actual_seq_lengths_q=torch.tensor([1, 2]),
            sparse_kv_fused_prefill_plan=None,
        )
        batch = SimpleNamespace(
            batch_size=2,
            req_pool_indices=torch.tensor(requests),
            seq_lens=torch.tensor(lengths),
            seq_lens_cpu=torch.tensor(lengths),
            extend_seq_lens=torch.tensor([1, 1]),
            forward_mode=mode,
        )
        for layer_id in (0, 1):
            module.forward_fp8_prefill_attention(
                backend,
                q,
                q_rope,
                SimpleNamespace(layer_id=layer_id, tp_q_head_num=1, scaling=0.1),
                batch,
                indices,
            )
        builds_per_forward = 1 if reuse else 2
        assert backend.sparse_kv_manager.host_source_indices.call_count == (
            (forward_index + 1) * builds_per_forward
        )
        copies = copy_fp8_kv_rows.call_args_list[-2:]
        calls = backend._forward_fp8_sparse.call_args_list[-2:]
        assert (copies[0].args[2] is copies[1].args[2]) == reuse
        table = calls[0].kwargs["block_table"]
        assert (table is calls[1].kwargs["block_table"]) == reuse
        assert table.dtype == torch.int32
        assert table.tolist() == expected_table
        for layer_id, call in enumerate(calls):
            expected_segments = []
            source = backend.sparse_kv_manager.host_kv_buffer[layer_id]
            for request, length in zip(requests, lengths):
                padded_length = (length + 127) // 128 * 128
                expected_segments.append(
                    source[request * 256 : request * 256 + length, 0]
                )
                expected_segments.append(
                    torch.zeros(padded_length - length, dtype=torch.int8)
                )
            packed_kv = call.args[2]
            assert packed_kv.dtype == torch.float8_e4m3fn
            actual_rows = packed_kv.view(torch.int8).reshape(-1, PACKED_ROW_BYTES)[:, 0]
            torch.testing.assert_close(actual_rows, torch.cat(expected_segments))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
