"""C09: multi-owner LIM plan isolation and commit-timing checks."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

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
from sglang.test.ascend.sparse_kv_offload.reference_lim import (
    assert_lim_topk_matches_scores,
    paged_index_scores,
)


K = 2048
HEADS = 32
DIM = 128


def _setup_manager():
    torch.npu.set_device(0)
    torch.manual_seed(9500)
    device = "npu"
    batch = 2
    num_layers = 4
    capacity = 4096
    length = capacity + 1
    context = ((length + 129 + 127) // 128) * 128
    pages_per_req = context // 128
    key = torch.full(
        (batch * pages_per_req, 128, 1, DIM),
        -8.0,
        dtype=torch.bfloat16,
        device=device,
    )
    key_rows = key.view(-1, DIM)
    for row in range(batch):
        base = row * context
        # Owner A selects the first half; owner B selects the second half.
        key_rows[base : base + K, 0] = 16.0
        key_rows[base + K : base + 2 * K, 1] = 16.0
    table = torch.zeros((batch, pages_per_req), dtype=torch.int32, device=device)
    for row in range(batch):
        table[row] = (
            torch.arange(pages_per_req, dtype=torch.int32, device=device)
            + row * pages_per_req
        )
    pool = ReqToTokenPool(2, context, device, False)
    mapping = torch.arange(batch * context, dtype=torch.int64).view(batch, context)
    pool.req_to_token[1, :context] = mapping[0].to(device)
    pool.req_to_token[2, :context] = mapping[1].to(device)
    index_pool = IndexPool(key, num_layers=num_layers)
    budget = make_budget(
        request_rows=pool.req_to_token.shape[0],
        context_len=context,
        cache_tokens=capacity,
        num_layers=num_layers,
        top_k=K,
        copy_sfa_query_heads=4,
        max_query_width=1,
    )
    bind_budget(budget, index_pool)
    return {
        "device": device,
        "batch": batch,
        "num_layers": num_layers,
        "capacity": capacity,
        "length": length,
        "context": context,
        "key": key,
        "table": table,
        "pool": pool,
        "mapping": mapping,
        "index_pool": index_pool,
    }


def run_multi_owner_topk_isolation():
    torch.npu.set_device(0)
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
            batch = setup["batch"]
            capacity = setup["capacity"]
            length = setup["length"]
            context = setup["context"]
            key = setup["key"]
            table = setup["table"]
            mapping = setup["mapping"]
            num_layers = setup["num_layers"]

            generator = torch.Generator().manual_seed(9501)
            expected_payloads = []
            for layer_id in range(num_layers):
                k_cpu = torch.randn(
                    manager.host_k_buffer[layer_id].shape, generator=generator
                ).to(torch.bfloat16)
                v_cpu = torch.randn(
                    manager.host_v_buffer[layer_id].shape, generator=generator
                ).to(torch.bfloat16)
                manager.host_k_buffer[layer_id].copy_(k_cpu)
                manager.host_v_buffer[layer_id].copy_(v_cpu)
                expected_payloads.append(
                    torch.cat(
                        (k_cpu.reshape(-1, 512), v_cpu.reshape(-1, 64)), dim=-1
                    )
                )

            inputs = SimpleNamespace(
                batch_size=batch,
                forward_mode=ForwardMode.DECODE,
                req_pool_indices=torch.tensor(
                    [1, 2], dtype=torch.int32, device=device
                ),
                seq_lens=torch.tensor(
                    [length] * batch, dtype=torch.int32, device=device
                ),
                seq_lens_cpu=torch.tensor([length] * batch, dtype=torch.int32),
                positions=torch.tensor(
                    [length - 1] * batch, dtype=torch.int64, device=device
                ),
                out_cache_loc=torch.tensor(
                    [int(mapping[row, length - 1]) for row in range(batch)],
                    dtype=torch.int64,
                    device=device,
                ),
                spec_info=None,
            )
            query_a = torch.zeros(
                (batch, HEADS, DIM), dtype=torch.bfloat16, device=device
            )
            query_a[:, :, 0] = 1
            query_b = torch.zeros_like(query_a)
            query_b[:, :, 1] = 1
            weights = torch.full(
                (batch, HEADS),
                1.0 / HEADS,
                dtype=torch.bfloat16,
                device=device,
            )
            layers = [
                SimpleNamespace(
                    layer_id=i,
                    tp_k_head_num=1,
                    tp_q_head_num=4,
                    scaling=576**-0.5,
                )
                for i in range(num_layers)
            ]
            attn_q = [
                torch.randn(batch, 4, 512, generator=generator).to(
                    device=device, dtype=torch.bfloat16
                )
                for _ in range(num_layers)
            ]
            attn_rope = [
                torch.randn(batch, 4, 64, generator=generator).to(
                    device=device, dtype=torch.bfloat16
                )
                for _ in range(num_layers)
            ]
            fresh = [
                torch.randn(batch, 1, 576, generator=generator).to(
                    device=device, dtype=torch.bfloat16
                )
                for _ in range(num_layers)
            ]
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
            outputs = []
            layer_ids = {}
            plan = None
            with (
                patch.object(
                    adapter, "_prepare_forward", wraps=adapter._prepare_forward
                ) as prepare_lim,
                patch.object(
                    manager,
                    "prepare_copy_sfa_plan",
                    wraps=manager.prepare_copy_sfa_plan,
                ) as prepare_copy,
                patch.object(
                    adapter, "commit_forward", wraps=adapter.commit_forward
                ) as commit,
                patch.object(
                    manager,
                    "prepare_offload_rows",
                    wraps=manager.prepare_offload_rows,
                ) as prepare_offload,
            ):
                for layer_idx in range(num_layers):
                    if layer_idx % 2 == 0:
                        query = query_a if layer_idx == 0 else query_b
                        plan = adapter.select(
                            query=query,
                            weights=weights,
                            key=key,
                            block_table=table,
                            forward_batch=inputs,
                            slot_pool=manager.resident_pool.device_slot_map[
                                layer_idx
                            ],
                            reuse_metadata=layer_idx > 0,
                        )
                        # Owners overwrite shared scratch; keep immutable copies.
                        layer_ids[layer_idx] = plan.source_ids.clone()
                        assert plan.sparse_rows.cpu().tolist() == [True] * batch
                        assert plan.miss_counts.cpu().tolist() == [
                            capacity
                        ] * batch
                        manager.prepare_copy_sfa_plan(plan)
                        backend.forward_metadata.sparse_kv_lim_plan = plan
                    assert commit.call_count == 0
                    outputs.append(
                        forward_fused_sparse_kv_offload(
                            backend,
                            attn_q[layer_idx],
                            fresh[layer_idx][..., :512].contiguous(),
                            None,
                            layers[layer_idx],
                            inputs,
                            q_rope=attn_rope[layer_idx],
                            k_rope=fresh[layer_idx][..., 512:].contiguous(),
                            topk_indices=plan.source_ids,
                        ).clone()
                    )
                    if layer_idx < num_layers - 1:
                        assert commit.call_count == 0
                torch.npu.synchronize()

                assert prepare_lim.call_count == 1
                assert prepare_copy.call_count == 2
                assert commit.call_count == 1
                assert adapter._prepared_batch is None
                assert backend.forward_metadata.sparse_kv_lim_plan is None
                assert prepare_offload.call_count == 1

            for layer_idx in (0, 2):
                query = query_a if layer_idx == 0 else query_b
                for row in range(batch):
                    scores = paged_index_scores(
                        query[row][None],
                        weights[row][None],
                        key,
                        table,
                        row=row,
                        length=length,
                    )
                    assert_lim_topk_matches_scores(
                        layer_ids[layer_idx][row][None], scores
                    )
            ids_a = layer_ids[0].cpu().long()
            ids_b = layer_ids[2].cpu().long()
            for row in range(batch):
                valid_a = ids_a[row][ids_a[row] >= 0]
                valid_b = ids_b[row][ids_b[row] >= 0]
                assert set(valid_a.tolist()) == set(range(K))
                assert set(valid_b.tolist()) == set(range(K, 2 * K))

            loc_cpu = inputs.out_cache_loc.cpu().tolist()
            for layer_idx in range(num_layers):
                torch.npu.synchronize()
                fresh_cpu = fresh[layer_idx].cpu().view(batch, 576)
                for row in range(batch):
                    expected_payloads[layer_idx][
                        int(loc_cpu[row])
                    ] = fresh_cpu[row]
                host = torch.cat(
                    (
                        manager.host_k_buffer[layer_idx].view(-1, 512),
                        manager.host_v_buffer[layer_idx].view(-1, 64),
                    ),
                    dim=-1,
                )
                ids = (
                    layer_ids[0] if layer_idx < 2 else layer_ids[2]
                ).cpu().long()
                actual = outputs[layer_idx].cpu().float().view(batch, 4, 512)
                for row in range(batch):
                    selected = ids[row]
                    selected = selected[selected >= 0]
                    physical = mapping[row, selected].long()
                    current_physical = torch.tensor(
                        [int(loc_cpu[row])], dtype=torch.long
                    )
                    checks = torch.unique(
                        torch.cat((physical, current_physical))
                    )
                    torch.testing.assert_close(
                        host[checks],
                        expected_payloads[layer_idx][checks],
                        rtol=0,
                        atol=0,
                    )
                    payload = expected_payloads[layer_idx][
                        row * context : row * context + length
                    ]
                    expected = reference_attention(
                        attn_q[layer_idx][row].cpu(),
                        attn_rope[layer_idx][row].cpu(),
                        payload,
                        selected.cpu(),
                        layers[layer_idx].scaling,
                    )
                    torch.testing.assert_close(
                        actual[row], expected, rtol=0.025, atol=0.025
                    )
    finally:
        cleanup_manager(manager)


def run_multi_owner_warm_slotmap_isolation():
    torch.npu.set_device(0)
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
            batch = setup["batch"]
            capacity = setup["capacity"]
            length = setup["length"]
            context = setup["context"]
            key = setup["key"]
            table = setup["table"]
            mapping = setup["mapping"]
            num_layers = setup["num_layers"]
            generator = torch.Generator().manual_seed(9520)
            expected_payloads = []
            for layer_id in range(num_layers):
                k_cpu = torch.randn(
                    manager.host_k_buffer[layer_id].shape, generator=generator
                ).to(torch.bfloat16)
                v_cpu = torch.randn(
                    manager.host_v_buffer[layer_id].shape, generator=generator
                ).to(torch.bfloat16)
                manager.host_k_buffer[layer_id].copy_(k_cpu)
                manager.host_v_buffer[layer_id].copy_(v_cpu)
                expected_payloads.append(
                    torch.cat(
                        (k_cpu.reshape(-1, 512), v_cpu.reshape(-1, 64)), dim=-1
                    )
                )
            inputs = SimpleNamespace(
                batch_size=batch,
                forward_mode=ForwardMode.DECODE,
                req_pool_indices=torch.tensor(
                    [1, 2], dtype=torch.int32, device=device
                ),
                seq_lens=torch.tensor(
                    [length] * batch, dtype=torch.int32, device=device
                ),
                seq_lens_cpu=torch.tensor([length] * batch, dtype=torch.int32),
                positions=torch.tensor(
                    [length - 1] * batch, dtype=torch.int64, device=device
                ),
                out_cache_loc=torch.tensor(
                    [int(mapping[row, length - 1]) for row in range(batch)],
                    dtype=torch.int64,
                    device=device,
                ),
                spec_info=None,
            )
            query_a = torch.zeros(
                (batch, HEADS, DIM), dtype=torch.bfloat16, device=device
            )
            query_a[:, :, 0] = 1
            query_b = torch.zeros_like(query_a)
            query_b[:, :, 1] = 1
            weights = torch.full(
                (batch, HEADS),
                1.0 / HEADS,
                dtype=torch.bfloat16,
                device=device,
            )
            layers = [
                SimpleNamespace(
                    layer_id=i,
                    tp_k_head_num=1,
                    tp_q_head_num=4,
                    scaling=576**-0.5,
                )
                for i in range(num_layers)
            ]
            attn_q = [
                torch.randn(batch, 4, 512, generator=generator).to(
                    device=device, dtype=torch.bfloat16
                )
                for _ in range(num_layers)
            ]
            attn_rope = [
                torch.randn(batch, 4, 64, generator=generator).to(
                    device=device, dtype=torch.bfloat16
                )
                for _ in range(num_layers)
            ]
            fresh = [
                torch.randn(batch, 1, 576, generator=generator).to(
                    device=device, dtype=torch.bfloat16
                )
                for _ in range(num_layers)
            ]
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
            set_a = set(range(K))
            set_b = set(range(K, 2 * K))
            set_c = set(range(0, K - 1)) | {length - 1}
            assert set_a.isdisjoint(set_b)
            assert not set_c.issubset(set_b)

            def set_owner_b_key(positions):
                rows = key.view(-1, DIM)
                rows[:, 1] = -8.0
                for row in range(batch):
                    base = row * context
                    rows[base + torch.tensor(positions, dtype=torch.long, device=device), 1] = (
                        16.0
                    )

            def run_round(round_idx, expected_misses):
                layer_ids = {}
                plan = None
                outputs = []
                for layer_idx in range(num_layers):
                    if layer_idx % 2 == 0:
                        query = query_a if layer_idx == 0 else query_b
                        plan = adapter.select(
                            query=query,
                            weights=weights,
                            key=key,
                            block_table=table,
                            forward_batch=inputs,
                            slot_pool=manager.resident_pool.device_slot_map[
                                layer_idx
                            ],
                            reuse_metadata=layer_idx == 2,
                        )
                        layer_ids[layer_idx] = plan.source_ids.clone()
                        plan_misses = plan.miss_counts.cpu().tolist()
                        owner = "A" if layer_idx == 0 else "B"
                        assert plan_misses == [expected_misses[owner]] * batch
                        manager.prepare_copy_sfa_plan(plan)
                        backend.forward_metadata.sparse_kv_lim_plan = plan
                    outputs.append(
                        forward_fused_sparse_kv_offload(
                            backend,
                            attn_q[layer_idx],
                            fresh[layer_idx][..., :512].contiguous(),
                            None,
                            layers[layer_idx],
                            inputs,
                            q_rope=attn_rope[layer_idx],
                            k_rope=fresh[layer_idx][..., 512:].contiguous(),
                            topk_indices=plan.source_ids,
                        ).clone()
                    )
                torch.npu.synchronize()
                loc_cpu = inputs.out_cache_loc.cpu().tolist()
                for layer_idx in range(num_layers):
                    fresh_cpu = fresh[layer_idx].cpu().view(batch, 576)
                    for row in range(batch):
                        expected_payloads[layer_idx][
                            int(loc_cpu[row])
                        ] = fresh_cpu[row]
                    host = torch.cat(
                        (
                            manager.host_k_buffer[layer_idx].view(-1, 512),
                            manager.host_v_buffer[layer_idx].view(-1, 64),
                        ),
                        dim=-1,
                    )
                    ids = (
                        layer_ids[0] if layer_idx < 2 else layer_ids[2]
                    ).cpu().long()
                    actual = outputs[layer_idx].cpu().float().view(batch, 4, 512)
                    for row in range(batch):
                        selected = ids[row]
                        valid = selected[selected >= 0]
                        owner_a = layer_idx < 2
                        expected_set = (
                            set_a
                            if owner_a
                            else (set_b if round_idx == 0 else set_c)
                        )
                        assert set(valid.tolist()) == expected_set
                        physical = mapping[row, valid].long()
                        current = torch.tensor(
                            [int(loc_cpu[row])], dtype=torch.long
                        )
                        checks = torch.unique(torch.cat((physical, current)))
                        torch.testing.assert_close(
                            host[checks],
                            expected_payloads[layer_idx][checks],
                            rtol=0,
                            atol=0,
                        )
                        payload = expected_payloads[layer_idx][
                            row * context : row * context + length
                        ]
                        expected = reference_attention(
                            attn_q[layer_idx][row].cpu(),
                            attn_rope[layer_idx][row].cpu(),
                            payload,
                            valid.cpu(),
                            layers[layer_idx].scaling,
                        )
                        torch.testing.assert_close(
                            actual[row], expected, rtol=0.025, atol=0.025
                        )
                # Refill fresh values for the next round.
                for value in fresh:
                    value.copy_(
                        torch.randn(value.shape, generator=generator).to(
                            device=device, dtype=torch.bfloat16
                        )
                    )

            run_round(0, {"A": capacity, "B": capacity})
            # Owner B switches from set B to set C: one new resident miss.
            set_owner_b_key([length - 1] + list(range(0, K - 1)))
            run_round(1, {"A": 0, "B": 1})
            run_round(2, {"A": 0, "B": 1})
    finally:
        cleanup_manager(manager)


def run_owner_metadata_interleaved_batches():
    torch.npu.set_device(0)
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
            batch = setup["batch"]
            length = setup["length"]
            key = setup["key"]
            table = setup["table"]
            query = torch.zeros(
                (batch, HEADS, DIM), dtype=torch.bfloat16, device=device
            )
            query[:, :, 0] = 1
            weights = torch.full(
                (batch, HEADS),
                1.0 / HEADS,
                dtype=torch.bfloat16,
                device=device,
            )
            inputs_long = SimpleNamespace(
                batch_size=batch,
                forward_mode=ForwardMode.DECODE,
                req_pool_indices=torch.tensor(
                    [1, 2], dtype=torch.int32, device=device
                ),
                seq_lens=torch.tensor(
                    [length] * batch, dtype=torch.int32, device=device
                ),
                seq_lens_cpu=torch.tensor([length] * batch, dtype=torch.int32),
                positions=torch.tensor(
                    [length - 1] * batch, dtype=torch.int64, device=device
                ),
                out_cache_loc=torch.tensor(
                    [length - 1] * batch, dtype=torch.int64, device=device
                ),
                spec_info=None,
            )
            short = 300
            inputs_short = SimpleNamespace(
                batch_size=batch,
                forward_mode=ForwardMode.DECODE,
                req_pool_indices=torch.tensor(
                    [2, 1], dtype=torch.int32, device=device
                ),
                seq_lens=torch.tensor(
                    [short] * batch, dtype=torch.int32, device=device
                ),
                seq_lens_cpu=torch.tensor([short] * batch, dtype=torch.int32),
                positions=torch.tensor(
                    [short - 1] * batch, dtype=torch.int64, device=device
                ),
                out_cache_loc=torch.tensor(
                    [short - 1] * batch, dtype=torch.int64, device=device
                ),
                spec_info=None,
            )
            adapter = manager.lim_adapter
            with patch.object(
                adapter, "_prepare_forward", wraps=adapter._prepare_forward
            ) as prepare_lim:
                long_plan = adapter.select(
                    query=query,
                    weights=weights,
                    key=key,
                    block_table=table,
                    forward_batch=inputs_long,
                    slot_pool=manager.resident_pool.device_slot_map[0],
                )
                assert adapter._prepared_batch is inputs_long
                assert adapter._pre_states[:batch].cpu().tolist() == [-2] * batch
                assert long_plan.sparse_rows.cpu().tolist() == [True] * batch
                short_plan = adapter.select(
                    query=query,
                    weights=weights,
                    key=key,
                    block_table=table,
                    forward_batch=inputs_short,
                    slot_pool=manager.resident_pool.device_slot_map[0],
                    reuse_metadata=True,
                )
                torch.npu.synchronize()
                assert prepare_lim.call_count == 2
                assert adapter._prepared_batch is inputs_short
                assert adapter._pre_states[:batch].cpu().tolist() == [-3] * batch
                assert adapter._pre_cache_sizes[:batch].cpu().tolist() == [0] * batch
                assert short_plan.sparse_rows.cpu().tolist() == [False] * batch
                assert short_plan.miss_counts.cpu().tolist() == [0] * batch
                for row in range(batch):
                    scores = paged_index_scores(
                        query[row][None],
                        weights[row][None],
                        key,
                        table,
                        row=row,
                        length=short,
                    )
                    assert_lim_topk_matches_scores(
                        short_plan.source_ids[row][None], scores
                    )
    finally:
        cleanup_manager(manager)
