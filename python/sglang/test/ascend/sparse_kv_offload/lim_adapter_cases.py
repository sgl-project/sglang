"""LIMDecodeAdapter metadata reuse, commit and padded-row sentinel checks."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

pytest.importorskip("torch_npu")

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


K = 2048


@contextmanager
def _adapter_fixture():
    torch.npu.set_device(0)
    torch.manual_seed(4321)
    device = "npu"
    batch, heads, context, capacity = 3, 4, 6144, 4096
    length = capacity + 129
    pages = context // 128
    keys = torch.zeros(batch, context, 128, dtype=torch.bfloat16, device=device)
    keys[:, :, 0] = -8
    keys[0, :K, 0] = 4
    keys[1, K : 2 * K, 0] = 4
    keys[:, length - 1, 0] = 16
    keys = keys.view(-1, 128, 1, 128)
    table = torch.arange(
        batch * pages, dtype=torch.int32, device=device
    ).view(batch, pages)
    pool = ReqToTokenPool(2, context, device, False)
    pool.req_to_token[1, :context] = torch.arange(context, device=device)
    pool.req_to_token[2, :context] = torch.arange(
        context, 2 * context, device=device
    )
    index_pool = IndexPool(keys, num_layers=1)
    budget = make_budget(
        request_rows=batch,
        context_len=context,
        cache_tokens=capacity,
        num_layers=1,
        copy_sfa_query_heads=heads,
        max_query_width=1,
    )
    bind_budget(budget, index_pool)
    token_rows = batch
    query = torch.zeros(
        token_rows, 32, 128, dtype=torch.bfloat16, device=device
    )
    query[:, :, 0] = 1
    weights = torch.full(
        (token_rows, 32), 1 / 32, dtype=torch.bfloat16, device=device
    )
    inputs = SimpleNamespace(
        batch_size=batch,
        forward_mode=ForwardMode.DECODE,
        req_pool_indices=torch.tensor([1, 2, 0], dtype=torch.int32, device=device),
        seq_lens=torch.tensor([length, length, 0], dtype=torch.int32, device=device),
        positions=torch.tensor(
            [length - 1, length - 1, 0], dtype=torch.int64, device=device
        ),
        spec_info=None,
    )
    manager = None
    try:
        with (
            single_rank_parallel_context(),
            get_context().override_server_args(disaggregation_mode="null"),
        ):
            manager = FusedSparseKVCacheManager(pool, K, index_k_pool=index_pool)
            yield SimpleNamespace(
                manager=manager,
                adapter=manager.lim_adapter,
                inputs=inputs,
                query=query,
                weights=weights,
                keys=keys,
                table=table,
                budget=budget,
                length=length,
                capacity=capacity,
                batch=batch,
                resident_pool=manager.resident_pool,
            )
    finally:
        cleanup_manager(manager)


def _select(ctx, *, reuse_metadata=False, forward_batch=None):
    return ctx.adapter.select(
        query=ctx.query,
        weights=ctx.weights,
        key=ctx.keys,
        block_table=ctx.table,
        forward_batch=ctx.inputs if forward_batch is None else forward_batch,
        slot_pool=ctx.resident_pool.device_slot_map[0],
        reuse_metadata=reuse_metadata,
    )


def test_metadata_reuse_and_commit_only_after_owners():
    with _adapter_fixture() as ctx:
        adapter = ctx.adapter
        manager = ctx.manager
        seen_plans = []
        with patch.object(
            adapter, "_prepare_forward", wraps=adapter._prepare_forward
        ) as prepare_lim:
            first = _select(ctx)
            seen_plans.append(first)
            assert prepare_lim.call_count == 1
            assert adapter._prepared_batch is ctx.inputs

            second = _select(ctx, reuse_metadata=True)
            seen_plans.append(second)
            assert prepare_lim.call_count == 1
            torch.npu.synchronize()
            assert first.source_ids.data_ptr() == second.source_ids.data_ptr()

            old_last = adapter.last_prefix.clone()
            expected = old_last.clone()
            slots = adapter.resident_safe_slots[: ctx.batch].long()
            next_prefix = adapter._pre_next_prefix[: ctx.batch].clone()
            expected.index_copy_(0, slots, next_prefix)
            adapter.commit_forward(ctx.batch)
            torch.npu.synchronize()
            torch.testing.assert_close(adapter.last_prefix, expected)
            assert adapter._prepared_batch is None

            # After commit the next owner rebuilds metadata even for the same
            # ForwardBatch instance.
            third = _select(ctx, reuse_metadata=True)
            seen_plans.append(third)
            assert prepare_lim.call_count == 2
            assert adapter._prepared_batch is ctx.inputs

            # A different ForwardBatch object triggers a rebuild immediately.
            other_inputs = SimpleNamespace(
                batch_size=ctx.batch,
                forward_mode=ForwardMode.DECODE,
                req_pool_indices=ctx.inputs.req_pool_indices.clone(),
                seq_lens=ctx.inputs.seq_lens.clone(),
                positions=ctx.inputs.positions.clone(),
                spec_info=None,
            )
            fourth = _select(ctx, reuse_metadata=True, forward_batch=other_inputs)
            seen_plans.append(fourth)
            assert prepare_lim.call_count == 3
            assert adapter._prepared_batch is other_inputs

            # reset_rows clears last_prefix through the resident index space.
            adapter.commit_forward(ctx.batch)
            torch.npu.synchronize()
            slot_req1 = int(fourth.resident_safe_slots[0].cpu())
            assert slot_req1 > 0
            manager.resident_pool.reset_rows([1], resident_ids=[slot_req1])
            torch.npu.synchronize()
            assert adapter.last_prefix[slot_req1].item() == -1
            assert (
                manager.resident_pool.short_resident_end[:, 1].cpu().tolist()
                == [-1]
            )


def test_padded_rows_use_sentinel_request_and_resident_slots():
    with _adapter_fixture() as ctx:
        plan = _select(ctx)
        torch.npu.synchronize()
        # Request row 2 is the padding row (req_pool_indices == 0, length 0).
        assert not bool(plan.valid_rows[2].cpu())
        assert int(plan.request_safe_slots[2].cpu()) == ctx.adapter.rows
        assert int(plan.resident_safe_slots[2].cpu()) == ctx.adapter.resident_rows
        assert int(plan.request_safe_slots[0].cpu()) == 1
        assert int(plan.request_safe_slots[1].cpu()) == 2


def test_graph_replay_updates_device_metadata_without_python_reexecution():
    with _adapter_fixture() as ctx:
        adapter = ctx.adapter
        inputs = ctx.inputs
        # Warm up native metadata/LIM operations outside capture.
        for _ in range(3):
            _select(ctx)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            plan = _select(ctx)
        torch.npu.synchronize()
        assert int(adapter._pre_cache_sizes[0].cpu()) == ctx.capacity
        assert int(adapter._pre_cache_sizes[1].cpu()) == ctx.capacity

        last_before = adapter.last_prefix.clone()
        # Shrink request 0 below the sparse threshold in-place; the captured
        # graph must observe the new inputs and update its metadata buffers.
        inputs.seq_lens[0] = ctx.capacity - 1
        inputs.positions[0] = ctx.capacity - 2
        graph.replay()
        torch.npu.synchronize()
        assert int(adapter._pre_lengths[0].cpu()) == ctx.capacity - 1
        assert int(adapter._pre_cache_sizes[0].cpu()) == 0
        assert int(adapter._pre_cache_sizes[1].cpu()) == ctx.capacity
        torch.testing.assert_close(adapter.last_prefix, last_before)

        adapter.commit_forward(ctx.batch)
        torch.npu.synchronize()
        slot0 = int(plan.resident_safe_slots[0].cpu())
        assert adapter.last_prefix[slot0].item() == int(
            adapter._pre_next_prefix[0].cpu()
        )


def test_graph_captures_select_and_commit_publish_last_prefix():
    with _adapter_fixture() as ctx:
        adapter = ctx.adapter
        inputs = ctx.inputs
        batch = ctx.batch
        for _ in range(3):
            _select(ctx)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            _select(ctx)
            adapter.commit_forward(batch)
        # Ensure the first replay starts from a cold last_prefix regardless of
        # whether any capture-time ops executed on the capture stream.
        adapter.last_prefix.fill_(-1)
        torch.npu.synchronize()
        slots = adapter.resident_safe_slots[:batch].cpu().tolist()

        graph.replay()
        torch.npu.synchronize()
        assert adapter._pre_states[0].cpu().item() == -2
        assert adapter._pre_states[1].cpu().item() == -2
        assert adapter._pre_states[2].cpu().item() == -3
        assert adapter.last_prefix[slots[0]].item() == ctx.length
        assert adapter.last_prefix[slots[1]].item() == ctx.length

        graph.replay()
        torch.npu.synchronize()
        assert adapter._pre_states[0].cpu().item() == -1
        assert adapter._pre_states[1].cpu().item() == -1
        assert adapter.last_prefix[slots[0]].item() == ctx.length
        assert adapter.last_prefix[slots[1]].item() == ctx.length

        # Sparse in-range rollback: shorten but stay above capacity -> cold sparse.
        rolled = ctx.capacity + 64
        inputs.seq_lens[0] = rolled
        inputs.positions[0] = rolled - 1
        graph.replay()
        torch.npu.synchronize()
        assert adapter._pre_cache_sizes[0].cpu().item() == ctx.capacity
        assert adapter._pre_states[0].cpu().item() == -2
        assert adapter._pre_states[1].cpu().item() == -1
        assert adapter._pre_states[2].cpu().item() == -3
        assert adapter._pre_next_prefix[0].item() == rolled
        assert adapter.last_prefix[slots[0]].item() == rolled
        assert adapter.last_prefix[slots[1]].item() == ctx.length

        # Grow by one token -> warm sparse.
        grown = rolled + 1
        inputs.seq_lens[0] = grown
        inputs.positions[0] = grown - 1
        graph.replay()
        torch.npu.synchronize()
        assert adapter._pre_states[0].cpu().item() == -1
        assert adapter._pre_next_prefix[0].item() == grown
        assert adapter.last_prefix[slots[0]].item() == grown
        assert adapter.last_prefix[slots[1]].item() == ctx.length

        # Exit sparse path.
        inputs.seq_lens[0] = ctx.capacity - 1
        inputs.positions[0] = ctx.capacity - 2
        graph.replay()
        torch.npu.synchronize()
        assert adapter._pre_cache_sizes[0].cpu().item() == 0
        assert adapter._pre_cache_sizes[1].cpu().item() == ctx.capacity
        assert adapter._pre_states[0].cpu().item() == -3
        assert adapter._pre_states[1].cpu().item() == -1
        assert adapter._pre_states[2].cpu().item() == -3
        assert adapter._pre_next_prefix[0].item() == -1
        assert adapter.last_prefix[slots[0]].item() == -1
        assert adapter.last_prefix[slots[1]].item() == ctx.length

        # Re-enter sparse at exactly capacity -> cold sparse again.
        inputs.seq_lens[0] = ctx.capacity
        inputs.positions[0] = ctx.capacity - 1
        graph.replay()
        torch.npu.synchronize()
        assert adapter._pre_cache_sizes[0].cpu().item() == ctx.capacity
        assert adapter._pre_states[0].cpu().item() == -2
        assert adapter._pre_next_prefix[0].item() == ctx.capacity
        assert adapter.last_prefix[slots[0]].item() == ctx.capacity
        assert adapter._pre_states[1].cpu().item() == -1
        assert adapter.last_prefix[slots[1]].item() == ctx.length


