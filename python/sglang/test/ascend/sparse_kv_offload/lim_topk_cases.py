"""LIM TopK checks through the real SGLang manager/adapter path."""

from __future__ import annotations

from types import SimpleNamespace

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
from sglang.test.ascend.sparse_kv_offload.reference_lim import (
    assert_lim_topk_matches_scores,
    paged_index_scores,
)
from sglang.test.ascend.sparse_kv_offload.resident_cases import compact_pd_manager


K = 2048
HEADS = 32
DIM = 128


def _index_query(batch_tokens):
    query = torch.zeros(
        (batch_tokens, HEADS, DIM), dtype=torch.bfloat16, device="npu"
    )
    query[:, :, 0] = 1
    weights = torch.full(
        (batch_tokens, HEADS),
        1.0 / HEADS,
        dtype=torch.bfloat16,
        device="npu",
    )
    return query, weights


def _paged_table(batch, pages):
    table = torch.zeros((batch, pages), dtype=torch.int32)
    shifts = (pages // 2, pages // 3, pages // 5, pages // 7)
    for row in range(batch):
        shift = (
            shifts[row]
            if row < len(shifts)
            else (row * 3 + 1) % max(pages, 1)
        )
        perm = (torch.arange(pages, dtype=torch.int32) + shift) % pages
        table[row] = perm + row * pages
    return table


def _write_logical_key(key, table_cpu, row, positions, value):
    pos = torch.as_tensor(positions, dtype=torch.long)
    if pos.numel() == 0:
        return
    pages = table_cpu[row, pos // 128].long()
    flat = (pages * 128 + pos % 128).to(key.device)
    key.view(-1, 128)[flat, 0] = value


def _make_threshold_manager(length, capacity):
    torch.npu.set_device(0)
    device = "npu"
    batch = 3
    context = ((max(length, capacity) + 129 + 127) // 128) * 128
    pages = context // 128
    key = torch.full(
        (batch * pages, 128, 1, DIM),
        -8.0,
        dtype=torch.bfloat16,
        device=device,
    )
    table_cpu = _paged_table(batch, pages)
    if length > K:
        high_sets = (
            list(range(length - K, length)),
            list(range(0, K)),
        )
    else:
        high_sets = (list(range(length)), list(range(length)))
    future = list(range(length, context))
    for row, high in enumerate(high_sets):
        _write_logical_key(key, table_cpu, row, high, 16.0)
        # Future keys are poisoned; the causal mask must exclude them.
        _write_logical_key(key, table_cpu, row, future, 32.0)
    table = table_cpu.to(device)
    pool = ReqToTokenPool(2, context, device, False)
    mapping = torch.arange(2 * context, dtype=torch.int64).view(2, context)
    pool.req_to_token[1, :context] = mapping[0].to(device)
    pool.req_to_token[2, :context] = mapping[1].to(device)
    index_pool = IndexPool(key, num_layers=1)
    budget = make_budget(
        request_rows=pool.req_to_token.shape[0],
        context_len=context,
        cache_tokens=capacity,
        num_layers=1,
        top_k=K,
        copy_sfa_query_heads=4,
        max_query_width=1,
    )
    bind_budget(budget, index_pool)
    manager = FusedSparseKVCacheManager(pool, K, index_k_pool=index_pool)
    return manager, key, table


def run_adapter_lim_topk_threshold(length: int, capacity: int):
    torch.manual_seed(9100 + length)
    with single_rank_parallel_context(), get_context().override_server_args(
        disaggregation_mode="null"
    ):
        manager = None
        try:
            manager, key, table = _make_threshold_manager(length, capacity)
            inputs = SimpleNamespace(
                batch_size=3,
                forward_mode=ForwardMode.DECODE,
                req_pool_indices=torch.tensor(
                    [1, 2, 0], dtype=torch.int32, device="npu"
                ),
                seq_lens=torch.tensor(
                    [length, length, 0], dtype=torch.int32, device="npu"
                ),
                seq_lens_cpu=torch.tensor([length, length, 0], dtype=torch.int32),
                positions=torch.tensor(
                    [length - 1, length - 1, 0],
                    dtype=torch.int64,
                    device="npu",
                ),
                out_cache_loc=torch.tensor(
                    [length - 1, length - 1, -1],
                    dtype=torch.int32,
                    device="npu",
                ),
                spec_info=None,
            )
            query, weights = _index_query(3)
            plan = manager.lim_adapter.select(
                query=query,
                weights=weights,
                key=key,
                block_table=table,
                forward_batch=inputs,
                slot_pool=manager.resident_pool.device_slot_map[0],
            )
            torch.npu.synchronize()
            scores_by_row = {}
            for row in (0, 1):
                scores = paged_index_scores(
                    query[row][None],
                    weights[row][None],
                    key,
                    table,
                    row=row,
                    length=length,
                )
                scores_by_row[row] = scores
                assert_lim_topk_matches_scores(
                    plan.source_ids[row][None], scores
                )
            if length > K:
                # Negative control: swapping request 1's page mapping must be
                # rejected by the independent oracle.
                with pytest.raises(AssertionError):
                    assert_lim_topk_matches_scores(
                        plan.source_ids[0][None], scores_by_row[1]
                    )
            assert not bool(plan.valid_rows[2].cpu())
            assert not bool(plan.sparse_rows[2].cpu())
            state = -3 if length < capacity else -2
            assert manager.lim_adapter._pre_states[:2].cpu().tolist() == [state] * 2
            if state == -3:
                assert plan.miss_counts[:2].cpu().tolist() == [0, 0]
                assert manager.lim_adapter._pre_cache_sizes[:2].cpu().tolist() == [
                    0,
                    0,
                ]
            else:
                assert plan.miss_counts[:2].cpu().tolist() == [
                    capacity,
                    capacity,
                ]
                assert manager.lim_adapter._pre_cache_sizes[:2].cpu().tolist() == [
                    capacity,
                    capacity,
                ]
        finally:
            cleanup_manager(manager)


def run_adapter_lim_topk_compact_pd():
    torch.manual_seed(9200)
    length = 2049
    context = 4096
    pages = context // 128
    with compact_pd_manager() as (manager, pool):
        torch.npu.set_device(0)
        device = "npu"
        batch = 3
        key = torch.full(
            (batch * pages, 128, 1, DIM),
            -8.0,
            dtype=torch.bfloat16,
            device=device,
        )
        table_cpu = _paged_table(batch, pages)
        high_sets = (
            list(range(1, length)),
            list(range(0, length - 1)),
        )
        future = list(range(length, context))
        for row, high in enumerate(high_sets):
            _write_logical_key(key, table_cpu, row, high, 16.0)
            _write_logical_key(key, table_cpu, row, future, 32.0)
        table = table_cpu.to(device)
        for req_id in (4, 5):
            pool.req_to_token[req_id, :context] = torch.arange(
                context, dtype=torch.int64, device=device
            )
        pool.resident_row_lifecycle.admit([5, 4])
        torch.npu.synchronize()
        assert manager.resident_pool.request_to_resident.cpu().tolist()[:7] == [
            0,
            0,
            0,
            0,
            2,
            1,
            0,
        ]
        inputs = SimpleNamespace(
            batch_size=batch,
            forward_mode=ForwardMode.DECODE,
            req_pool_indices=torch.tensor(
                [5, 4, 0], dtype=torch.int32, device=device
            ),
            seq_lens=torch.tensor(
                [length, length, 0], dtype=torch.int32, device=device
            ),
            seq_lens_cpu=torch.tensor([length, length, 0], dtype=torch.int32),
            positions=torch.tensor(
                [length - 1, length - 1, 0],
                dtype=torch.int64,
                device=device,
            ),
            out_cache_loc=torch.tensor(
                [length - 1, length - 1, -1],
                dtype=torch.int32,
                device=device,
            ),
            spec_info=None,
        )
        query, weights = _index_query(batch)
        plan = manager.lim_adapter.select(
            query=query,
            weights=weights,
            key=key,
            block_table=table,
            forward_batch=inputs,
            slot_pool=manager.resident_pool.device_slot_map[0],
        )
        torch.npu.synchronize()
        assert plan.resident_safe_slots[:2].cpu().tolist() == [1, 2]
        assert plan.request_safe_slots[:2].cpu().tolist() == [5, 4]
        scores_by_row = {}
        for row in (0, 1):
            scores = paged_index_scores(
                query[row][None],
                weights[row][None],
                key,
                table,
                row=row,
                length=length,
            )
            scores_by_row[row] = scores
            assert_lim_topk_matches_scores(plan.source_ids[row][None], scores)
        if length > K:
            with pytest.raises(AssertionError):
                assert_lim_topk_matches_scores(
                    plan.source_ids[0][None], scores_by_row[1]
                )
        assert plan.miss_counts[:2].cpu().tolist() == [2048, 2048]
        assert not bool(plan.valid_rows[2].cpu())
        assert not bool(plan.sparse_rows[2].cpu())


def run_adapter_lim_topk_mtp_partial_reject():
    torch.manual_seed(9300)
    device = "npu"
    batch = 3
    query_width = 4
    capacity = 8192
    base_len = 8189
    visible = base_len + query_width
    context = ((visible + 129 + 127) // 128) * 128
    pages = context // 128
    with single_rank_parallel_context(), get_context().override_server_args(
        disaggregation_mode="null"
    ):
        torch.npu.set_device(0)
        key = torch.full(
            (batch * pages, 128, 1, DIM),
            -8.0,
            dtype=torch.bfloat16,
            device=device,
        )
        table_cpu = _paged_table(batch, pages)
        for row, high in enumerate(
            (list(range(K)), list(range(200, 200 + K)))
        ):
            _write_logical_key(key, table_cpu, row, high, 16.0)
            _write_logical_key(
                key, table_cpu, row, list(range(visible, context)), 32.0
            )
        table = table_cpu.to(device)
        pool = ReqToTokenPool(2, context, device, False)
        mapping = torch.arange(2 * context, dtype=torch.int64).view(2, context)
        pool.req_to_token[1, :context] = mapping[0].to(device)
        pool.req_to_token[2, :context] = mapping[1].to(device)
        index_pool = IndexPool(key, num_layers=1)
        budget = make_budget(
            request_rows=pool.req_to_token.shape[0],
            context_len=context,
            cache_tokens=capacity,
            num_layers=1,
            top_k=K,
            copy_sfa_query_heads=4,
            max_query_width=query_width,
        )
        bind_budget(budget, index_pool)
        manager = None
        try:
            manager = FusedSparseKVCacheManager(
                pool, K, index_k_pool=index_pool
            )
            token_rows = batch * query_width
            query, weights = _index_query(token_rows)
            inputs = SimpleNamespace(
                batch_size=batch,
                forward_mode=ForwardMode.TARGET_VERIFY,
                req_pool_indices=torch.tensor(
                    [1, 2, 0], dtype=torch.int32, device=device
                ),
                seq_lens=torch.tensor(
                    [base_len, base_len, 0], dtype=torch.int32, device=device
                ),
                seq_lens_cpu=torch.tensor(
                    [base_len, base_len, 0], dtype=torch.int32
                ),
                positions=torch.tensor(
                    [
                        p
                        for row in range(3)
                        for p in (
                            range(base_len, base_len + query_width)
                            if row < 2
                            else [0] * query_width
                        )
                    ],
                    dtype=torch.int64,
                    device=device,
                ),
                out_cache_loc=torch.tensor([-1] * token_rows, dtype=torch.int32, device=device),
                spec_info=SimpleNamespace(num_tokens_per_req=query_width),
            )
            plan = manager.lim_adapter.select(
                query=query,
                weights=weights,
                key=key,
                block_table=table,
                forward_batch=inputs,
                slot_pool=manager.resident_pool.device_slot_map[0],
            )
            torch.npu.synchronize()
            for row in (0, 1):
                scores = paged_index_scores(
                    query[row * query_width : (row + 1) * query_width],
                    weights[row * query_width : (row + 1) * query_width],
                    key,
                    table,
                    row=row,
                    length=visible,
                )
                assert_lim_topk_matches_scores(
                    plan.source_ids[
                        row * query_width : (row + 1) * query_width
                    ],
                    scores,
                )
            first_ids = plan.source_ids.cpu()
            assert not bool(plan.valid_rows[2].cpu())
            assert not bool(plan.sparse_rows[2].cpu())

            manager.lim_adapter.commit_forward(batch)
            # Simulate a partial rejection: only two tokens advance.
            new_base = base_len + 2
            new_visible = new_base + query_width
            key.view(-1, DIM)[:, 0] = -8.0
            for row, high in enumerate(
                (list(range(500, 500 + K)), list(range(800, 800 + K)))
            ):
                _write_logical_key(key, table_cpu, row, high, 16.0)
                _write_logical_key(
                    key,
                    table_cpu,
                    row,
                    list(range(new_visible, context)),
                    32.0,
                )
            inputs.seq_lens = torch.tensor(
                [new_base, new_base, 0], dtype=torch.int32, device=device
            )
            inputs.seq_lens_cpu = torch.tensor(
                [new_base, new_base, 0], dtype=torch.int32
            )
            inputs.positions = torch.tensor(
                [
                    p
                    for row in range(3)
                    for p in (
                        range(new_base, new_base + query_width)
                        if row < 2
                        else [0] * query_width
                    )
                ],
                dtype=torch.int64,
                device=device,
            )
            plan = manager.lim_adapter.select(
                query=query,
                weights=weights,
                key=key,
                block_table=table,
                forward_batch=inputs,
                slot_pool=manager.resident_pool.device_slot_map[0],
            )
            torch.npu.synchronize()
            for row in (0, 1):
                scores = paged_index_scores(
                    query[row * query_width : (row + 1) * query_width],
                    weights[row * query_width : (row + 1) * query_width],
                    key,
                    table,
                    row=row,
                    length=new_visible,
                )
                assert_lim_topk_matches_scores(
                    plan.source_ids[
                        row * query_width : (row + 1) * query_width
                    ],
                    scores,
                )
            second_ids = plan.source_ids.cpu()
            assert not torch.equal(first_ids, second_ids)
            for row in range(2):
                assert not torch.equal(
                    first_ids[
                        row * query_width : (row + 1) * query_width
                    ],
                    second_ids[
                        row * query_width : (row + 1) * query_width
                    ],
                )
            assert manager.lim_adapter._pre_states[:2].cpu().tolist() == [-1, -1]
        finally:
            cleanup_manager(manager)
