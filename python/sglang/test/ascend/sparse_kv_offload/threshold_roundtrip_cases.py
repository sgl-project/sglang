"""C10: dense/sparse threshold round-trip and state transition checks."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fused_attention import (
    forward_fused_sparse_kv_offload,
)
from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fused_manager import (
    FusedSparseKVCacheManager,
)
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.test.ascend.sparse_kv_offload.fixtures import (
    IndexPool,
    bind_budget,
    cleanup_manager,
    make_budget,
    single_rank_parallel_context,
)
from sglang.test.ascend.sparse_kv_offload.reference_attention import (
    reference_attention,
)


K = 2048
HEADS = 32
DIM = 128
CAPACITY = 2048
CONTEXT = 2304
PAGES = CONTEXT // 128


def _setup_manager():
    torch.npu.set_device(0)
    device = "npu"
    key = torch.full(
        (PAGES, 128, 1, DIM), -8.0, dtype=torch.bfloat16, device=device
    )
    table = torch.arange(PAGES, dtype=torch.int32, device=device).view(1, PAGES)
    pool = ReqToTokenPool(2, CONTEXT, device, False)
    pool.req_to_token[1, :CONTEXT] = torch.arange(
        CONTEXT, dtype=torch.int64, device=device
    )
    index_pool = IndexPool(key, num_layers=1)
    budget = make_budget(
        request_rows=pool.req_to_token.shape[0],
        context_len=CONTEXT,
        cache_tokens=CAPACITY,
        num_layers=1,
        top_k=K,
        copy_sfa_query_heads=4,
        max_query_width=1,
    )
    bind_budget(budget, index_pool)
    return {
        "device": device,
        "key": key,
        "table": table,
        "pool": pool,
        "index_pool": index_pool,
    }


def _make_runtime(manager, generator):
    device = "npu"
    inputs = SimpleNamespace(
        batch_size=1,
        forward_mode=ForwardMode.DECODE,
        req_pool_indices=torch.tensor([1], dtype=torch.int32, device=device),
        seq_lens=torch.empty(1, dtype=torch.int32, device=device),
        seq_lens_cpu=torch.empty(1, dtype=torch.int32),
        positions=torch.empty(1, dtype=torch.int64, device=device),
        out_cache_loc=torch.empty(1, dtype=torch.int64, device=device),
        spec_info=None,
    )
    query = torch.zeros((1, HEADS, DIM), dtype=torch.bfloat16, device=device)
    query[:, :, 0] = 1
    weights = torch.full(
        (1, HEADS), 1.0 / HEADS, dtype=torch.bfloat16, device=device
    )
    attn_q = torch.randn(1, 4, 512, generator=generator).to(
        device=device, dtype=torch.bfloat16
    )
    attn_rope = torch.randn(1, 4, 64, generator=generator).to(
        device=device, dtype=torch.bfloat16
    )
    fresh = torch.randn(1, 1, 576, generator=generator).to(
        device=device, dtype=torch.bfloat16
    )
    layer = SimpleNamespace(
        layer_id=0, tp_k_head_num=1, tp_q_head_num=4, scaling=576**-0.5
    )
    backend = SimpleNamespace(
        graph_mode=False,
        device=device,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        sparse_kv_manager=manager,
        forward_metadata=SimpleNamespace(
            sparse_kv_lim_plan=None,
            sparse_kv_offload_rows=None,
        ),
    )
    return SimpleNamespace(
        inputs=inputs,
        query=query,
        weights=weights,
        attn_q=attn_q,
        attn_rope=attn_rope,
        fresh=fresh,
        layer=layer,
        backend=backend,
    )


def _set_inputs(runtime, key, length, high_positions, fresh_value):
    key_rows = key.view(-1, DIM)
    key_rows[:, 0] = -8.0
    high = torch.tensor(high_positions, dtype=torch.long, device=key.device)
    key_rows[high, 0] = 16.0
    if length < CONTEXT:
        # Poison future keys so a broken causal mask is observable.
        key_rows[length:, 0] = 32.0
    inputs = runtime.inputs
    inputs.seq_lens[0] = length
    inputs.seq_lens_cpu[0] = length
    inputs.positions[0] = length - 1
    inputs.out_cache_loc[0] = length - 1
    runtime.fresh.copy_(fresh_value)


def _run_once(manager, runtime, key, table):
    plan = manager.lim_adapter.select(
        query=runtime.query,
        weights=runtime.weights,
        key=key,
        block_table=table,
        forward_batch=runtime.inputs,
        slot_pool=manager.resident_pool.device_slot_map[0],
    )
    manager.prepare_copy_sfa_plan(plan)
    runtime.backend.forward_metadata.sparse_kv_lim_plan = plan
    output = forward_fused_sparse_kv_offload(
        runtime.backend,
        runtime.attn_q,
        runtime.fresh[..., :512].contiguous(),
        None,
        runtime.layer,
        runtime.inputs,
        q_rope=runtime.attn_rope,
        k_rope=runtime.fresh[..., 512:].contiguous(),
        topk_indices=plan.source_ids,
    ).clone()
    return plan, output


def _check_output(manager, runtime, plan, output, length, expected_payload):
    torch.npu.synchronize()
    ids = plan.source_ids[0].cpu().long()
    valid = ids[ids >= 0]
    assert torch.all(valid < length)
    fresh_cpu = runtime.fresh.cpu().view(576)
    expected_payload[length - 1] = fresh_cpu
    host = torch.cat(
        (
            manager.host_k_buffer[0].view(-1, 512),
            manager.host_v_buffer[0].view(-1, 64),
        ),
        dim=-1,
    )
    checks = torch.unique(
        torch.cat((valid, torch.tensor([length - 1], dtype=torch.long)))
    )
    torch.testing.assert_close(
        host[checks],
        expected_payload[checks],
        rtol=0,
        atol=0,
    )
    expected = reference_attention(
        runtime.attn_q[0].cpu(),
        runtime.attn_rope[0].cpu(),
        expected_payload[:length],
        valid,
        runtime.layer.scaling,
    )
    actual = output.cpu().float().view(4, 512)
    torch.testing.assert_close(actual, expected, rtol=0.025, atol=0.025)
    return valid


def run_threshold_roundtrip():
    torch.npu.set_device(0)
    torch.manual_seed(9600)
    device = "npu"
    setup = _setup_manager()
    manager = None
    try:
        with single_rank_parallel_context(), get_context().override_server_args(
            disaggregation_mode="null"
        ):
            manager = FusedSparseKVCacheManager(
                setup["pool"], K, index_k_pool=setup["index_pool"]
            )
            generator = torch.Generator().manual_seed(9601)
            runtime = _make_runtime(manager, generator)
            baseline = torch.randn(
                CONTEXT, 576, generator=generator
            ).to(torch.bfloat16)
            manager.host_k_buffer[0].view(-1, 512).copy_(baseline[:, :512].to(device))
            manager.host_v_buffer[0].view(-1, 64).copy_(baseline[:, 512:].to(device))
            expected_payload = baseline.clone()
            key = setup["key"]
            table = setup["table"]

            def step(length, high_positions, expect_state, expect_miss, expect_cache):
                _set_inputs(
                    runtime,
                    key,
                    length,
                    high_positions,
                    torch.randn(1, 1, 576, generator=generator).to(
                        device=device, dtype=torch.bfloat16
                    ),
                )
                plan, output = _run_once(manager, runtime, key, table)
                valid = _check_output(
                    manager, runtime, plan, output, length, expected_payload
                )
                adapter = manager.lim_adapter
                assert adapter._pre_states[0].cpu().item() == expect_state
                assert adapter._pre_cache_sizes[0].cpu().item() == expect_cache
                assert plan.miss_counts[0].cpu().item() == expect_miss
                return valid

            # 1. Dense path before the capacity boundary.
            valid = step(CAPACITY - 1, list(range(CAPACITY - 1)), -3, 0, 0)
            assert set(valid.tolist()) == set(range(CAPACITY - 1))
            # 2. Enter sparse at exactly capacity: cold full fill.
            valid = step(CAPACITY, list(range(CAPACITY)), -2, CAPACITY, CAPACITY)
            assert set(valid.tolist()) == set(range(CAPACITY))
            # 3. Grow one token: warm plan with one new current miss.
            valid = step(
                CAPACITY + 1, list(range(1, CAPACITY + 1)), -1, 1, CAPACITY
            )
            assert set(valid.tolist()) == set(range(1, CAPACITY + 1))

            # 4. Artificial reset (not MTP rollback): force cold sparse again.
            manager.resident_pool.reset_rows([1])
            torch.npu.synchronize()
            assert manager.resident_pool.last_prefix[1].cpu().item() == -1
            valid = step(
                CAPACITY + 1, list(range(1, CAPACITY + 1)), -2, CAPACITY, CAPACITY
            )
            assert set(valid.tolist()) == set(range(1, CAPACITY + 1))

            # 5. Retreat below capacity: dense state and last_prefix cleared.
            valid = step(CAPACITY - 1, list(range(CAPACITY - 1)), -3, 0, 0)
            assert set(valid.tolist()) == set(range(CAPACITY - 1))
            assert manager.resident_pool.last_prefix[1].cpu().item() == -1

            # 6. Re-enter sparse at capacity: cold fill again.
            valid = step(CAPACITY, list(range(CAPACITY)), -2, CAPACITY, CAPACITY)
            assert set(valid.tolist()) == set(range(CAPACITY))
    finally:
        cleanup_manager(manager)


def run_threshold_graph_replay():
    torch.npu.set_device(0)
    torch.manual_seed(9650)
    device = "npu"
    setup = _setup_manager()
    manager = None
    try:
        with single_rank_parallel_context(), get_context().override_server_args(
            disaggregation_mode="null"
        ):
            manager = FusedSparseKVCacheManager(
                setup["pool"], K, index_k_pool=setup["index_pool"]
            )
            generator = torch.Generator().manual_seed(9651)
            runtime = _make_runtime(manager, generator)
            baseline = torch.randn(
                CONTEXT, 576, generator=generator
            ).to(torch.bfloat16)
            manager.host_k_buffer[0].view(-1, 512).copy_(baseline[:, :512].to(device))
            manager.host_v_buffer[0].view(-1, 64).copy_(baseline[:, 512:].to(device))
            expected_payload = baseline.clone()
            key = setup["key"]
            table = setup["table"]

            _set_inputs(
                runtime,
                key,
                CAPACITY - 1,
                list(range(CAPACITY - 1)),
                torch.randn(1, 1, 576, generator=generator).to(
                    device=device, dtype=torch.bfloat16
                ),
            )
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                plan, output = _run_once(manager, runtime, key, table)
            # Capture is not guaranteed to execute kernels on every torch_npu
            # version; replay explicitly before validating host/output state.
            graph.replay()
            torch.npu.synchronize()
            valid = _check_output(
                manager,
                runtime,
                plan,
                output,
                CAPACITY - 1,
                expected_payload,
            )
            assert set(valid.tolist()) == set(range(CAPACITY - 1))
            assert manager.lim_adapter._pre_states[0].cpu().item() == -3

            # Replay at capacity: dense -> cold sparse without Python reentry.
            _set_inputs(
                runtime,
                key,
                CAPACITY,
                list(range(CAPACITY)),
                torch.randn(1, 1, 576, generator=generator).to(
                    device=device, dtype=torch.bfloat16
                ),
            )
            graph.replay()
            torch.npu.synchronize()
            valid = _check_output(
                manager, runtime, plan, output, CAPACITY, expected_payload
            )
            assert set(valid.tolist()) == set(range(CAPACITY))
            assert plan.miss_counts[0].cpu().item() == CAPACITY
            assert manager.lim_adapter._pre_states[0].cpu().item() == -2
            assert manager.lim_adapter._pre_cache_sizes[0].cpu().item() == CAPACITY

            # Replay warm sparse with a new current token.
            _set_inputs(
                runtime,
                key,
                CAPACITY + 1,
                list(range(1, CAPACITY + 1)),
                torch.randn(1, 1, 576, generator=generator).to(
                    device=device, dtype=torch.bfloat16
                ),
            )
            graph.replay()
            torch.npu.synchronize()
            valid = _check_output(
                manager, runtime, plan, output, CAPACITY + 1, expected_payload
            )
            assert set(valid.tolist()) == set(range(1, CAPACITY + 1))
            assert plan.miss_counts[0].cpu().item() == 1
            assert manager.lim_adapter._pre_states[0].cpu().item() == -1
            assert manager.lim_adapter._pre_cache_sizes[0].cpu().item() == CAPACITY
    finally:
        cleanup_manager(manager)
