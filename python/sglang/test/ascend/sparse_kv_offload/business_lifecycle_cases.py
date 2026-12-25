"""C11: continuous business lifecycle checks (prefill/decode/MTP/release/reuse)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.srt.disaggregation.decode import DecodeReqToTokenPool
from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fused_attention import (
    forward_fused_sparse_kv_offload,
)
from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fused_manager import (
    FusedSparseKVCacheManager,
)
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.test.ascend.sparse_kv_offload.batch_builder import make_extend_batch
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
CAPACITY = 8192
CONTEXT = 8448
PAGES = CONTEXT // 128


def _write_host(manager, layer_id, payload):
    manager.host_k_buffer[layer_id].view(-1, 512).copy_(payload[:, :512])
    manager.host_v_buffer[layer_id].view(-1, 64).copy_(payload[:, 512:])


def _host_payload(manager, layer_id):
    return torch.cat(
        (
            manager.host_k_buffer[layer_id].view(-1, 512),
            manager.host_v_buffer[layer_id].view(-1, 64),
        ),
        dim=-1,
    )


def _index_query(tokens):
    query = torch.zeros((tokens, HEADS, DIM), dtype=torch.bfloat16, device="npu")
    query[:, :, 0] = 1
    weights = torch.full(
        (tokens, HEADS), 1.0 / HEADS, dtype=torch.bfloat16, device="npu"
    )
    return query, weights


def _set_key_high(key, high_positions, length):
    rows = key.view(-1, DIM)
    rows[:, 0] = -8.0
    high = torch.tensor(high_positions, dtype=torch.long, device=key.device)
    rows[high, 0] = 16.0
    if length < CONTEXT:
        rows[length:, 0] = 32.0


def _set_mtp_key(key, base_len, width, length):
    rows = key.view(-1, DIM)
    rows[:, 0] = -8.0
    rows[500:2548, 0] = 4.0
    current = torch.arange(
        base_len, base_len + width, dtype=torch.long, device=key.device
    )
    rows[current, 0] = 16.0
    if length < CONTEXT:
        rows[length:, 0] = 32.0


def _execute_layers(
    manager,
    layers,
    backend,
    inputs,
    key,
    table,
    index_query,
    weights,
    attn_q,
    attn_rope,
    fresh,
):
    plan = None
    outputs = []
    for layer_idx, layer in enumerate(layers):
        if layer_idx % 2 == 0:
            plan = manager.lim_adapter.select(
                query=index_query,
                weights=weights,
                key=key,
                block_table=table,
                forward_batch=inputs,
                slot_pool=manager.resident_pool.device_slot_map[layer_idx],
                reuse_metadata=layer_idx > 0,
            )
            manager.prepare_copy_sfa_plan(plan)
            backend.forward_metadata.sparse_kv_lim_plan = plan
        outputs.append(
            forward_fused_sparse_kv_offload(
                backend,
                attn_q[layer_idx],
                fresh[layer_idx][..., :512].contiguous(),
                None,
                layer,
                inputs,
                q_rope=attn_rope[layer_idx],
                k_rope=fresh[layer_idx][..., 512:].contiguous(),
                topk_indices=plan.source_ids,
            ).clone()
        )
    torch.npu.synchronize()
    return plan, outputs


def _verify_step(
    manager,
    layers,
    plan,
    outputs,
    attn_q,
    attn_rope,
    fresh,
    expected_payloads,
    inputs,
    width,
):
    loc_cpu = inputs.out_cache_loc.cpu().tolist()
    length = int(inputs.positions[-1].cpu().item()) + 1
    ids = plan.source_ids.cpu().long()
    for layer_idx in range(len(layers)):
        fresh_cpu = fresh[layer_idx].cpu().view(width, 576)
        for idx in range(width):
            expected_payloads[layer_idx][int(loc_cpu[idx])] = fresh_cpu[idx]
        host = _host_payload(manager, layer_idx)
        actual = outputs[layer_idx].cpu().float().view(width, 4, 512)
        for idx in range(width):
            visible = length - width + idx + 1
            row_ids = ids[idx]
            row_ids = row_ids[row_ids >= 0]
            assert torch.all(row_ids < visible)
            checks = torch.unique(
                torch.cat(
                    (
                        row_ids,
                        torch.tensor([int(loc_cpu[idx])], dtype=torch.long),
                    )
                )
            )
            torch.testing.assert_close(
                host[checks],
                expected_payloads[layer_idx][checks],
                rtol=0,
                atol=0,
            )
            expected = reference_attention(
                attn_q[layer_idx][idx].cpu(),
                attn_rope[layer_idx][idx].cpu(),
                expected_payloads[layer_idx][:visible],
                row_ids,
                layers[layer_idx].scaling,
            )
            torch.testing.assert_close(
                actual[idx], expected, rtol=0.025, atol=0.025
            )
    return ids


def _new_runtime(manager, layers, generator, width):
    device = "npu"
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
    attn_q = [
        torch.randn(width, 4, 512, generator=generator).to(
            device=device, dtype=torch.bfloat16
        )
        for _ in layers
    ]
    attn_rope = [
        torch.randn(width, 4, 64, generator=generator).to(
            device=device, dtype=torch.bfloat16
        )
        for _ in layers
    ]
    fresh = [
        torch.randn(width, 1, 576, generator=generator).to(
            device=device, dtype=torch.bfloat16
        )
        for _ in layers
    ]
    query, weights = _index_query(width)
    return SimpleNamespace(
        backend=backend,
        attn_q=attn_q,
        attn_rope=attn_rope,
        fresh=fresh,
        index_query=query,
        weights=weights,
    )


def _refresh_fresh(runtime, generator, device):
    for value in runtime.fresh:
        value.copy_(
            torch.randn(value.shape, generator=generator).to(
                device=device, dtype=torch.bfloat16
            )
        )


def _decode_inputs(req_id, length, device):
    return SimpleNamespace(
        batch_size=1,
        forward_mode=ForwardMode.DECODE,
        req_pool_indices=torch.tensor([req_id], dtype=torch.int32, device=device),
        seq_lens=torch.tensor([length], dtype=torch.int32, device=device),
        seq_lens_cpu=torch.tensor([length], dtype=torch.int32),
        positions=torch.tensor(
            [length - 1], dtype=torch.int64, device=device
        ),
        out_cache_loc=torch.tensor(
            [length - 1], dtype=torch.int64, device=device
        ),
        spec_info=None,
    )


def _verify_inputs(req_id, base_len, width, device):
    return SimpleNamespace(
        batch_size=1,
        forward_mode=ForwardMode.TARGET_VERIFY,
        req_pool_indices=torch.tensor([req_id], dtype=torch.int32, device=device),
        seq_lens=torch.tensor([base_len], dtype=torch.int32, device=device),
        seq_lens_cpu=torch.tensor([base_len], dtype=torch.int32),
        positions=torch.tensor(
            list(range(base_len, base_len + width)),
            dtype=torch.int64,
            device=device,
        ),
        out_cache_loc=torch.tensor(
            list(range(base_len, base_len + width)),
            dtype=torch.int64,
            device=device,
        ),
        spec_info=SimpleNamespace(num_tokens_per_req=width),
    )


def _check_state(manager, want_state, want_miss, want_cache):
    adapter = manager.lim_adapter
    assert adapter._pre_states[0].cpu().item() == want_state
    assert adapter._pre_cache_sizes[0].cpu().item() == want_cache
    return adapter


def _prefill_chunk(
    manager,
    layers,
    req_id,
    start,
    size,
    expected_payloads,
    generator,
    device,
):
    end = start + size
    batch = make_extend_batch(
        req_ids=[req_id],
        seq_lens=[end],
        prefixes=[start],
        extends=[size],
        out_cache_loc=list(range(start, end)),
        device=device,
    )
    for layer_idx, layer in enumerate(layers):
        k_cpu = torch.randn((size, 1, 512), generator=generator).to(
            torch.bfloat16
        )
        v_cpu = torch.randn((size, 1, 64), generator=generator).to(
            torch.bfloat16
        )
        k = k_cpu.to(device)
        v = v_cpu.to(device)
        current, positions, valid = manager.offload_v2(k, v, layer, batch)
        torch.npu.synchronize()
        assert torch.all(valid.cpu())
        torch.testing.assert_close(
            positions.cpu(),
            torch.arange(start, end, dtype=torch.long),
            rtol=0,
            atol=0,
        )
        chunk = torch.cat(
            (k_cpu.reshape(-1, 512), v_cpu.reshape(-1, 64)), dim=-1
        )
        expected_payloads[layer_idx][start:end] = chunk
        checks = torch.arange(start, end, dtype=torch.long)
        torch.testing.assert_close(
            _host_payload(manager, layer_idx)[checks],
            expected_payloads[layer_idx][checks],
            rtol=0,
            atol=0,
        )
        assert int(
            manager.resident_pool.short_resident_end[layer_idx, req_id].cpu()
        ) == -1
        assert current is not None


def run_business_lifecycle_normal():
    torch.npu.set_device(0)
    torch.manual_seed(9700)
    device = "npu"
    num_layers = 2
    key = torch.full(
        (PAGES, 128, 1, DIM), -8.0, dtype=torch.bfloat16, device=device
    )
    table = torch.arange(PAGES, dtype=torch.int32, device=device).view(1, PAGES)
    pool = ReqToTokenPool(2, CONTEXT, device, False)
    for req_id in (1, 2):
        pool.req_to_token[req_id, :CONTEXT] = torch.arange(
            CONTEXT, dtype=torch.int64, device=device
        )
    index_pool = IndexPool(key, num_layers=num_layers)
    budget = make_budget(
        request_rows=pool.req_to_token.shape[0],
        context_len=CONTEXT,
        cache_tokens=CAPACITY,
        num_layers=num_layers,
        top_k=K,
        copy_sfa_query_heads=4,
        max_query_width=4,
    )
    bind_budget(budget, index_pool)
    layers = [
        SimpleNamespace(
            layer_id=i, tp_k_head_num=1, tp_q_head_num=4, scaling=576**-0.5
        )
        for i in range(num_layers)
    ]
    manager = None
    try:
        with single_rank_parallel_context(), get_context().override_server_args(
            disaggregation_mode="null"
        ):
            manager = FusedSparseKVCacheManager(
                pool, K, index_k_pool=index_pool
            )
            generator = torch.Generator().manual_seed(9701)
            expected_payloads = []
            for layer_idx in range(num_layers):
                payload = torch.randn(
                    CONTEXT, 576, generator=generator
                ).to(torch.bfloat16)
                _write_host(manager, layer_idx, payload)
                expected_payloads.append(payload.clone())

            # Stage 1: request allocation through the pool reset hook.
            req_id = pool.alloc_rows(1)[0]
            assert req_id == 2
            assert manager.resident_pool.request_to_resident is None
            assert int(manager.resident_pool.last_prefix[req_id].cpu()) == -1

            # Stage 2: two chunked prefills in the same request row.
            _prefill_chunk(
                manager,
                layers,
                req_id,
                0,
                4096,
                expected_payloads,
                generator,
                device,
            )
            _prefill_chunk(
                manager,
                layers,
                req_id,
                4096,
                4094,
                expected_payloads,
                generator,
                device,
            )

            runtime = _new_runtime(manager, layers, generator, width=1)
            # Stage 3: normal decode just below capacity.
            _set_key_high(key, list(range(K)), 8191)
            _refresh_fresh(runtime, generator, device)
            inputs = _decode_inputs(req_id, 8191, device)
            plan, outputs = _execute_layers(
                manager,
                layers,
                runtime.backend,
                inputs,
                key,
                table,
                runtime.index_query,
                runtime.weights,
                runtime.attn_q,
                runtime.attn_rope,
                runtime.fresh,
            )
            ids = _verify_step(
                manager,
                layers,
                plan,
                outputs,
                runtime.attn_q,
                runtime.attn_rope,
                runtime.fresh,
                expected_payloads,
                inputs,
                width=1,
            )
            assert set(ids[0][ids[0] >= 0].tolist()) == set(range(K))
            _check_state(manager, -3, 0, 0)
            assert plan.miss_counts[0].cpu().item() == 0

            # Stage 4: cross capacity into the sparse path (cold fill).
            _set_key_high(key, list(range(K)), 8192)
            _refresh_fresh(runtime, generator, device)
            inputs = _decode_inputs(req_id, 8192, device)
            plan, outputs = _execute_layers(
                manager,
                layers,
                runtime.backend,
                inputs,
                key,
                table,
                runtime.index_query,
                runtime.weights,
                runtime.attn_q,
                runtime.attn_rope,
                runtime.fresh,
            )
            ids = _verify_step(
                manager,
                layers,
                plan,
                outputs,
                runtime.attn_q,
                runtime.attn_rope,
                runtime.fresh,
                expected_payloads,
                inputs,
                width=1,
            )
            assert set(ids[0][ids[0] >= 0].tolist()) == set(range(K))
            _check_state(manager, -2, CAPACITY, CAPACITY)
            assert plan.miss_counts[0].cpu().item() == CAPACITY

            # Stage 5: two MTP verify rounds (partial accept then advance).
            mtp_runtime = _new_runtime(manager, layers, generator, width=4)
            for base_len in (8192, 8194):
                _set_mtp_key(key, base_len, 4, base_len + 4)
                _refresh_fresh(mtp_runtime, generator, device)
                inputs = _verify_inputs(req_id, base_len, 4, device)
                plan, outputs = _execute_layers(
                    manager,
                    layers,
                    mtp_runtime.backend,
                    inputs,
                    key,
                    table,
                    mtp_runtime.index_query,
                    mtp_runtime.weights,
                    mtp_runtime.attn_q,
                    mtp_runtime.attn_rope,
                    mtp_runtime.fresh,
                )
                ids4 = _verify_step(
                    manager,
                    layers,
                    plan,
                    outputs,
                    mtp_runtime.attn_q,
                    mtp_runtime.attn_rope,
                    mtp_runtime.fresh,
                    expected_payloads,
                    inputs,
                    width=4,
                )
                for route in range(4):
                    assert base_len + route in ids4[route][ids4[route] >= 0].tolist()
                _check_state(manager, -1, 4, CAPACITY)
                assert plan.miss_counts[0].cpu().item() == 4

            # Stage 6: release through the pool and re-allocate the same row.
            pool.free_rows([req_id])
            reused_id = pool.alloc_rows(1)[0]
            torch.npu.synchronize()
            assert reused_id == req_id
            resident = manager.resident_pool
            assert int(resident.last_prefix[req_id].cpu()) == -1
            assert resident.short_resident_end[:, req_id].cpu().tolist() == [
                -1
            ] * num_layers
            for layer_idx in range(num_layers):
                assert torch.all(
                    resident.device_slot_map[layer_idx][req_id].cpu() == -1
                )

            # Stage 7: request B prefill and first decode in the reused row.
            for layer_idx in range(num_layers):
                b_payload = torch.randn(
                    CONTEXT, 576, generator=generator
                ).to(torch.bfloat16)
                _write_host(manager, layer_idx, b_payload)
                expected_payloads[layer_idx] = b_payload.clone()
            _prefill_chunk(
                manager,
                layers,
                reused_id,
                0,
                128,
                expected_payloads,
                generator,
                device,
            )
            _set_key_high(key, list(range(K)), 129)
            _refresh_fresh(runtime, generator, device)
            inputs = _decode_inputs(reused_id, 129, device)
            plan, outputs = _execute_layers(
                manager,
                layers,
                runtime.backend,
                inputs,
                key,
                table,
                runtime.index_query,
                runtime.weights,
                runtime.attn_q,
                runtime.attn_rope,
                runtime.fresh,
            )
            ids = _verify_step(
                manager,
                layers,
                plan,
                outputs,
                runtime.attn_q,
                runtime.attn_rope,
                runtime.fresh,
                expected_payloads,
                inputs,
                width=1,
            )
            assert set(ids[0][ids[0] >= 0].tolist()) == set(range(129))
            _check_state(manager, -3, 0, 0)
            assert plan.miss_counts[0].cpu().item() == 0
    finally:
        cleanup_manager(manager)


def run_business_lifecycle_compact_pd():
    torch.npu.set_device(0)
    torch.manual_seed(9750)
    device = "npu"
    num_layers = 2
    key = torch.full(
        (PAGES, 128, 1, DIM), -8.0, dtype=torch.bfloat16, device=device
    )
    table = torch.arange(PAGES, dtype=torch.int32, device=device).view(1, PAGES)
    pool = DecodeReqToTokenPool(2, CONTEXT, device, False, pre_alloc_size=4)
    for req_id in (5, 6):
        pool.req_to_token[req_id, :CONTEXT] = torch.arange(
            CONTEXT, dtype=torch.int64, device=device
        )
    index_pool = IndexPool(key, num_layers=num_layers)
    budget = make_budget(
        request_rows=pool.req_to_token.shape[0],
        resident_rows=3,
        context_len=CONTEXT,
        cache_tokens=CAPACITY,
        num_layers=num_layers,
        top_k=K,
        copy_sfa_query_heads=4,
        max_query_width=4,
    )
    bind_budget(budget, index_pool)
    layers = [
        SimpleNamespace(
            layer_id=i, tp_k_head_num=1, tp_q_head_num=4, scaling=576**-0.5
        )
        for i in range(num_layers)
    ]
    manager = None
    try:
        with single_rank_parallel_context(), get_context().override_server_args(
            disaggregation_mode="null"
        ):
            manager = FusedSparseKVCacheManager(
                pool, K, index_k_pool=index_pool
            )
            generator = torch.Generator().manual_seed(9751)
            expected_payloads = []
            for layer_idx in range(num_layers):
                payload = torch.randn(
                    CONTEXT, 576, generator=generator
                ).to(torch.bfloat16)
                _write_host(manager, layer_idx, payload)
                expected_payloads.append(payload.clone())
            runtime = _new_runtime(manager, layers, generator, width=1)
            mtp_runtime = _new_runtime(manager, layers, generator, width=4)
            resident = manager.resident_pool
            lifecycle = pool.resident_row_lifecycle

            lifecycle.admit([5])
            torch.npu.synchronize()
            assert resident.request_to_resident[5].cpu().item() == 1

            # A: dense decode, sparse entry, and one warm MTP verify round.
            _set_key_high(key, list(range(K)), 8191)
            _refresh_fresh(runtime, generator, device)
            inputs = _decode_inputs(5, 8191, device)
            plan, outputs = _execute_layers(
                manager,
                layers,
                runtime.backend,
                inputs,
                key,
                table,
                runtime.index_query,
                runtime.weights,
                runtime.attn_q,
                runtime.attn_rope,
                runtime.fresh,
            )
            ids = _verify_step(
                manager,
                layers,
                plan,
                outputs,
                runtime.attn_q,
                runtime.attn_rope,
                runtime.fresh,
                expected_payloads,
                inputs,
                width=1,
            )
            assert set(ids[0][ids[0] >= 0].tolist()) == set(range(K))
            _check_state(manager, -3, 0, 0)

            _set_key_high(key, list(range(K)), 8192)
            _refresh_fresh(runtime, generator, device)
            inputs = _decode_inputs(5, 8192, device)
            plan, outputs = _execute_layers(
                manager,
                layers,
                runtime.backend,
                inputs,
                key,
                table,
                runtime.index_query,
                runtime.weights,
                runtime.attn_q,
                runtime.attn_rope,
                runtime.fresh,
            )
            ids = _verify_step(
                manager,
                layers,
                plan,
                outputs,
                runtime.attn_q,
                runtime.attn_rope,
                runtime.fresh,
                expected_payloads,
                inputs,
                width=1,
            )
            assert set(ids[0][ids[0] >= 0].tolist()) == set(range(K))
            _check_state(manager, -2, CAPACITY, CAPACITY)
            assert plan.miss_counts[0].cpu().item() == CAPACITY

            _set_mtp_key(key, 8192, 4, 8196)
            _refresh_fresh(mtp_runtime, generator, device)
            inputs = _verify_inputs(5, 8192, 4, device)
            plan, outputs = _execute_layers(
                manager,
                layers,
                mtp_runtime.backend,
                inputs,
                key,
                table,
                mtp_runtime.index_query,
                mtp_runtime.weights,
                mtp_runtime.attn_q,
                mtp_runtime.attn_rope,
                mtp_runtime.fresh,
            )
            ids4 = _verify_step(
                manager,
                layers,
                plan,
                outputs,
                mtp_runtime.attn_q,
                mtp_runtime.attn_rope,
                mtp_runtime.fresh,
                expected_payloads,
                inputs,
                width=4,
            )
            for route in range(4):
                assert 8192 + route in ids4[route][ids4[route] >= 0].tolist()
            _check_state(manager, -1, 4, CAPACITY)
            assert plan.miss_counts[0].cpu().item() == 4

            # Release A and admit B onto the same resident row.
            lifecycle.release(5)
            lifecycle.admit([6])
            torch.npu.synchronize()
            assert resident.request_to_resident[6].cpu().item() == 1
            assert resident.request_to_resident[5].cpu().item() == 0
            assert resident.last_prefix[1].cpu().item() == -1
            assert torch.all(resident.device_slot_map[0][1].cpu() == -1)
            assert resident.short_resident_end[:, 6].cpu().tolist() == [
                -1
            ] * num_layers

            # Simulate the completed PD transfer for B with fresh host KV.
            for layer_idx in range(num_layers):
                b_payload = torch.randn(
                    CONTEXT, 576, generator=generator
                ).to(torch.bfloat16)
                _write_host(manager, layer_idx, b_payload)
                expected_payloads[layer_idx] = b_payload.clone()

            _set_key_high(key, list(range(K)), 8192)
            _refresh_fresh(runtime, generator, device)
            inputs = _decode_inputs(6, 8192, device)
            plan, outputs = _execute_layers(
                manager,
                layers,
                runtime.backend,
                inputs,
                key,
                table,
                runtime.index_query,
                runtime.weights,
                runtime.attn_q,
                runtime.attn_rope,
                runtime.fresh,
            )
            ids = _verify_step(
                manager,
                layers,
                plan,
                outputs,
                runtime.attn_q,
                runtime.attn_rope,
                runtime.fresh,
                expected_payloads,
                inputs,
                width=1,
            )
            assert set(ids[0][ids[0] >= 0].tolist()) == set(range(K))
            _check_state(manager, -2, CAPACITY, CAPACITY)
            assert plan.miss_counts[0].cpu().item() == CAPACITY
    finally:
        cleanup_manager(manager)
