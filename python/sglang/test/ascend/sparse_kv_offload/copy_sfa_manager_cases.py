"""C12: BF16 CopySFA Manager hit/miss/refresh data consistency checks.

Drives the real FusedSparseKVCacheManager copy-sfa plan (host/resident KV,
current refresh, poisoned host rows) and validates the resulting attention
against an independent resident-plan oracle. Native kernel geometry/stride
matrices belong to sgl-kernel-npu; this case focuses on SGLang assembly and
cross-buffer data provenance.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fused_attention import (
    forward_fused_sparse_kv_offload,
)
from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fused_budget import (
    MISS_CAPACITY,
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
from sglang.test.ascend.sparse_kv_offload.reference_resident_plan import (
    ResidentPlanOracle,
)


def _make_plan(adapter, oracle_plan, *, batch, query_width, top_k):
    rows = batch * query_width
    src = torch.full((rows, top_k), -1, dtype=torch.int32)
    slots = torch.full((rows, top_k), -1, dtype=torch.int32)
    misses = torch.zeros(rows, dtype=torch.int32)
    for row in range(batch):
        for route in range(query_width):
            idx = row * query_width + route
            src[idx] = torch.tensor(oracle_plan.source_ids[route], dtype=torch.int32)
            slots[idx] = torch.tensor(
                oracle_plan.device_slots[route], dtype=torch.int32
            )
            misses[idx] = oracle_plan.topk_misses[route]
    miss_sources = torch.full(
        (batch, MISS_CAPACITY), -1, dtype=torch.int32
    )
    miss_slots = torch.full_like(miss_sources, -1)
    count = len(oracle_plan.miss_sources)
    if count:
        miss_sources[:, :count] = torch.tensor(
            oracle_plan.miss_sources, dtype=torch.int32
        )
        miss_slots[:, :count] = torch.tensor(
            oracle_plan.miss_slots, dtype=torch.int32
        )
    return SimpleNamespace(
        source_ids=src.to("npu"),
        device_slots=slots.to("npu"),
        topk_misses=misses.to("npu"),
        miss_sources=miss_sources.to("npu"),
        miss_slots=miss_slots.to("npu"),
        miss_counts=torch.tensor(
            [oracle_plan.miss_counts] * batch, dtype=torch.int32, device="npu"
        ),
        sparse_rows=torch.ones(batch, dtype=torch.bool, device="npu"),
        valid_rows=torch.ones(batch, dtype=torch.bool, device="npu"),
        request_safe_slots=adapter.request_safe_slots[:batch].clone(),
        resident_safe_slots=adapter.resident_safe_slots[:batch].clone(),
        query_width=query_width,
    )


def _selected_sets(length, query_width, capacity, *, warm):
    routes = []
    for route in range(query_width):
        current = list(range(length - query_width, length - query_width + route + 1))
        low_count = 2048 - len(current)
        low = list(range(low_count))
        if not warm:
            routes.append(low + current)
            continue
        hits = low[2:] + current
        miss_base = capacity + 16
        misses = [miss_base + route, miss_base + 8 + route]
        routes.append(hits + misses)
    return routes


def _write_host_row(manager, physical, values):
    manager.host_k_buffer[0].view(-1, 512)[physical].copy_(values[:512])
    manager.host_v_buffer[0].view(-1, 64)[physical].copy_(values[512:])


def run_copy_sfa_manager_case(*, query_width=1, capacity=8192):
    torch.npu.set_device(0)
    torch.manual_seed(9400 + query_width)
    device = "npu"
    K = 2048
    batch = 2
    length = capacity + 129
    context = (length + 127) // 128 * 128
    pages = context // 128

    key = torch.zeros(
        (batch * pages, 128, 1, 128), dtype=torch.bfloat16, device=device
    )
    table = torch.zeros((batch, pages), dtype=torch.int32, device=device)
    for row in range(batch):
        table[row] = torch.arange(pages, dtype=torch.int32, device=device) + row * pages
    pool = ReqToTokenPool(2, context, device, False)
    mapping = torch.arange(batch * context, dtype=torch.int64).view(batch, context)
    pool.req_to_token[1, :context] = mapping[0].to(device)
    pool.req_to_token[2, :context] = mapping[1].to(device)
    index_pool = IndexPool(key, num_layers=1)
    budget = make_budget(
        request_rows=pool.req_to_token.shape[0],
        resident_rows=pool.req_to_token.shape[0],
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
        with single_rank_parallel_context(), get_context().override_server_args(
            disaggregation_mode="null"
        ):
            manager = FusedSparseKVCacheManager(
                pool,
                K,
                index_k_pool=index_pool,
            )
            generator = torch.Generator().manual_seed(9401 + query_width)
            k_cpu = torch.randn(
                manager.host_k_buffer[0].shape, generator=generator
            ).to(torch.bfloat16)
            v_cpu = torch.randn(
                manager.host_v_buffer[0].shape, generator=generator
            ).to(torch.bfloat16)
            manager.host_k_buffer[0].copy_(k_cpu)
            manager.host_v_buffer[0].copy_(v_cpu)
            baseline = torch.cat(
                (k_cpu.reshape(-1, 512), v_cpu.reshape(-1, 64)), dim=-1
            )

            base_len = length - query_width
            positions = []
            physical = []
            for row in range(batch):
                positions.extend(range(base_len, base_len + query_width))
                physical.extend(
                    mapping[row, base_len : base_len + query_width].tolist()
                )
            inputs = SimpleNamespace(
                batch_size=batch,
                forward_mode=ForwardMode.DECODE
                if query_width == 1
                else ForwardMode.TARGET_VERIFY,
                req_pool_indices=torch.tensor(
                    [1, 2], dtype=torch.int32, device=device
                ),
                seq_lens=torch.tensor(
                    [length if query_width == 1 else base_len] * batch,
                    dtype=torch.int32,
                    device=device,
                ),
                seq_lens_cpu=torch.tensor(
                    [length if query_width == 1 else base_len] * batch,
                    dtype=torch.int32,
                ),
                positions=torch.tensor(positions, dtype=torch.int64, device=device),
                out_cache_loc=torch.tensor(physical, dtype=torch.int64, device=device),
                spec_info=None
                if query_width == 1
                else SimpleNamespace(num_tokens_per_req=query_width),
            )
            token_rows = batch * query_width
            attn_q = torch.randn(
                token_rows, 4, 512, dtype=torch.bfloat16, device=device
            )
            attn_rope = torch.randn(
                token_rows, 4, 64, dtype=torch.bfloat16, device=device
            )
            fresh = torch.randn(
                token_rows, 1, 576, dtype=torch.bfloat16, device=device
            )
            layer = SimpleNamespace(
                layer_id=0,
                tp_k_head_num=1,
                tp_q_head_num=4,
                scaling=576**-0.5,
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
            adapter = manager.lim_adapter
            oracle = ResidentPlanOracle(batch, context, capacity)
            expected_payload = baseline.clone()

            for pass_name in ("cold", "warm"):
                adapter._prepare_forward(table, inputs, query_width)
                selected = _selected_sets(
                    length, query_width, capacity, warm=pass_name == "warm"
                )
                oracle_plan = oracle.apply(
                    0, selected, length=length, cold=pass_name == "cold"
                )
                plan = _make_plan(
                    adapter,
                    oracle_plan,
                    batch=batch,
                    query_width=query_width,
                    top_k=K,
                )
                manager.prepare_copy_sfa_plan(plan)
                backend.forward_metadata.sparse_kv_lim_plan = plan
                assert adapter.actual_seq_lengths_kv[:batch].cpu().tolist() == [
                    capacity + query_width - 1
                ] * batch
                hbm_pages = capacity // 128
                hbm = manager.planner_hbm_block_table[:batch].cpu().long()
                resident_rows = plan.resident_safe_slots.cpu().long().tolist()
                expected_hbm = torch.stack(
                    [
                        torch.arange(hbm_pages, dtype=torch.long)
                        + slot * hbm_pages
                        for slot in resident_rows
                    ]
                )
                torch.testing.assert_close(hbm, expected_hbm, rtol=0, atol=0)

                if pass_name == "warm":
                    # New current-token values make stale resident refreshes
                    # observable.
                    fresh.copy_(
                        torch.randn(
                            fresh.shape, generator=generator
                        ).to(device=device, dtype=torch.bfloat16)
                    )
                    # Non-current hits must come from resident KV, not host.
                    manager.host_k_buffer[0].fill_(-3.0)
                    manager.host_v_buffer[0].fill_(5.0)
                    miss_values = torch.randn(
                        (batch, len(oracle_plan.miss_sources), 576),
                        generator=generator,
                    ).to(torch.bfloat16)
                    for row in range(batch):
                        for idx, source in enumerate(oracle_plan.miss_sources):
                            phys = row * context + source
                            _write_host_row(manager, phys, miss_values[row, idx])
                            expected_payload[phys] = miss_values[row, idx]

                output = forward_fused_sparse_kv_offload(
                    backend,
                    attn_q,
                    fresh[..., :512].contiguous(),
                    None,
                    layer,
                    inputs,
                    q_rope=attn_rope,
                    k_rope=fresh[..., 512:].contiguous(),
                    topk_indices=plan.source_ids,
                ).clone()
                torch.npu.synchronize()

                fresh_cpu = fresh.cpu().view(token_rows, 576)
                loc_cpu = inputs.out_cache_loc.cpu().tolist()
                for idx in range(token_rows):
                    expected_payload[int(loc_cpu[idx])] = fresh_cpu[idx]

                # Verify real manager-provided metadata and resident payload
                # destinations instead of re-reading the constructed plan.
                k_flat = manager.resident_pool.device_k_buffer[0].view(-1, 512)
                v_flat = manager.resident_pool.device_v_buffer[0].view(-1, 64)
                entries = []
                if pass_name == "cold":
                    count = len(oracle_plan.miss_sources)
                    sample = set(range(0, min(64, count)))
                    sample.update(range(max(0, count - 64), count))
                    sample.update(range(0, count, 256))
                    source_index = {
                        source: idx
                        for idx, source in enumerate(oracle_plan.miss_sources)
                    }
                    for pos in range(length - query_width, length):
                        if pos in source_index:
                            sample.add(source_index[pos])
                    for idx in sorted(sample):
                        source = oracle_plan.miss_sources[idx]
                        entries.append(
                            (
                                0,
                                oracle_plan.miss_slots[idx],
                                source,
                            )
                        )
                else:
                    for idx, source in enumerate(oracle_plan.miss_sources):
                        entries.append(
                            (0, oracle_plan.miss_slots[idx], source)
                        )
                    route_samples = []
                    top_k = len(oracle_plan.source_ids[0])
                    for route in range(query_width):
                        miss_prefix = oracle_plan.topk_misses[route]
                        candidates = list(
                            range(miss_prefix, min(top_k, miss_prefix + 8))
                        )
                        candidates.extend(range(miss_prefix, top_k, 256))
                        candidates.extend(
                            range(max(miss_prefix, top_k - 8), top_k)
                        )
                        for idx in sorted(set(candidates)):
                            source = oracle_plan.source_ids[route][idx]
                            if source >= 0:
                                route_samples.append(
                                    (
                                        0,
                                        oracle_plan.device_slots[route][idx],
                                        source,
                                    )
                                )
                    entries.extend(sorted(set(route_samples)))
                for row in range(batch):
                    row_entries = [
                        (resident_rows[row] * capacity + slot, phys_row * context + source)
                        for phys_row in (row,)
                        for _, slot, source in entries
                    ]
                    slot_idx = torch.tensor(
                        [item[0] for item in row_entries],
                        dtype=torch.long,
                        device=k_flat.device,
                    )
                    phys_idx = torch.tensor(
                        [item[1] for item in row_entries], dtype=torch.long
                    )
                    torch.testing.assert_close(
                        k_flat[slot_idx].cpu(),
                        expected_payload[phys_idx, :512],
                        rtol=0,
                        atol=0,
                    )
                    torch.testing.assert_close(
                        v_flat[slot_idx].cpu(),
                        expected_payload[phys_idx, 512:],
                        rtol=0,
                        atol=0,
                    )

                actual = output.cpu().float().view(token_rows, 4, 512)
                ids = plan.source_ids.cpu().long()
                for idx in range(token_rows):
                    row = idx // query_width
                    col = idx % query_width
                    visible = length - query_width + col + 1
                    row_ids = ids[idx]
                    row_ids = row_ids[row_ids >= 0]
                    assert torch.all(row_ids < visible)
                    payload = expected_payload[
                        row * context : row * context + visible
                    ]
                    expected = reference_attention(
                        attn_q[idx].cpu(),
                        attn_rope[idx].cpu(),
                        payload,
                        row_ids,
                        layer.scaling,
                    )
                    torch.testing.assert_close(
                        actual[idx], expected, rtol=0.025, atol=0.025
                    )
                if pass_name == "cold":
                    assert oracle_plan.miss_counts == capacity
                else:
                    assert oracle_plan.miss_counts == 3 * query_width
                assert plan.miss_counts.cpu().tolist() == [
                    oracle_plan.miss_counts
                ] * batch
    finally:
        cleanup_manager(manager)
