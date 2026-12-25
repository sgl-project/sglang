"""Multi-step chain-MTP acceptance/rollback progression checks."""

from __future__ import annotations

from contextlib import ExitStack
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
)


def run_mtp_multistep(
    accept_lens=(4, 1, 2, 3, 1),
    *,
    graph=False,
    query_width=4,
    capacity=8192,
    heads=4,
    num_layers=2,
):
    torch.npu.set_device(0)
    torch.manual_seed(9300)
    device = "npu"
    K = 2048
    Q = query_width
    assert all(1 <= n <= Q for n in accept_lens), (
        "MTP acceptance always advances by at least the bonus token "
        "(accept_lens = num_correct_drafts + 1)"
    )
    batch = 2
    context = 16512
    pages = context // 128
    page_count = batch * pages

    keys = torch.full(
        (page_count, 128, 1, 128), -8.0, dtype=torch.bfloat16, device=device
    )
    key_rows = keys.view(-1, 128)
    table = torch.zeros((batch, pages), dtype=torch.int32, device=device)
    for row in range(batch):
        table[row] = torch.arange(pages, dtype=torch.int32, device=device) + row * pages

    pool = ReqToTokenPool(2, context, device, False)
    mapping = torch.arange(batch * context, dtype=torch.int64).view(batch, context)
    pool.req_to_token[1, :context] = mapping[0].to(device)
    pool.req_to_token[2, :context] = mapping[1].to(device)
    index_pool = IndexPool(keys, num_layers=num_layers)
    budget = make_budget(
        request_rows=pool.req_to_token.shape[0],
        resident_rows=pool.req_to_token.shape[0],
        context_len=context,
        cache_tokens=capacity,
        num_layers=num_layers,
        top_k=K,
        copy_sfa_query_heads=heads,
        max_query_width=Q,
    )
    bind_budget(budget, index_pool)

    layers = [
        SimpleNamespace(
            layer_id=i,
            tp_k_head_num=1,
            tp_q_head_num=heads,
            scaling=576**-0.5,
        )
        for i in range(num_layers)
    ]
    token_rows = batch * Q
    iq = torch.zeros(token_rows, 32, 128, dtype=torch.bfloat16, device=device)
    iq[:, :, 0] = 1
    weights = torch.full(
        (token_rows, 32), 1.0 / 32.0, dtype=torch.bfloat16, device=device
    )
    generator = torch.Generator().manual_seed(124)
    query = torch.randn(token_rows, heads, 512, generator=generator).to(
        device=device, dtype=torch.bfloat16
    )
    rope = torch.randn(token_rows, heads, 64, generator=generator).to(
        device=device, dtype=torch.bfloat16
    )
    fresh = [
        torch.randn(token_rows, 1, 576, generator=generator).to(
            device=device, dtype=torch.bfloat16
        )
        for _ in range(num_layers)
    ]
    inputs = SimpleNamespace(
        batch_size=batch,
        forward_mode=ForwardMode.TARGET_VERIFY,
        req_pool_indices=torch.tensor([1, 2], dtype=torch.int32, device=device),
        seq_lens=torch.empty(batch, dtype=torch.int32, device=device),
        seq_lens_cpu=torch.empty(batch, dtype=torch.int32),
        positions=torch.empty(token_rows, dtype=torch.int64, device=device),
        out_cache_loc=torch.empty(token_rows, dtype=torch.int64, device=device),
        spec_info=SimpleNamespace(num_tokens_per_req=Q),
    )
    spec = SimpleNamespace(speculative_eagle_topk=1, speculative_num_draft_tokens=Q)
    manager = None
    try:
        with ExitStack() as stack:
            stack.enter_context(single_rank_parallel_context())
            stack.enter_context(
                get_context().override_server_args(disaggregation_mode="null")
            )
            stack.enter_context(
                patch("sglang.srt.runtime_context.get_spec", return_value=spec)
            )
            manager = FusedSparseKVCacheManager(
                pool,
                K,
                index_k_pool=index_pool,
            )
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
                        (
                            k_cpu.reshape(-1, 512),
                            v_cpu.reshape(-1, 64),
                        ),
                        dim=-1,
                    )
                )
            backend = SimpleNamespace(
                graph_mode=graph,
                device=device,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                sparse_kv_manager=manager,
                forward_metadata=SimpleNamespace(
                    sparse_kv_lim_plan=None,
                    sparse_kv_offload_rows=None,
                ),
            )

            def run():
                outputs = []
                for i in range(num_layers):
                    if i % 2 == 0:
                        plan = manager.lim_adapter.select(
                            query=iq,
                            weights=weights,
                            key=keys,
                            block_table=table,
                            forward_batch=inputs,
                            slot_pool=manager.resident_pool.device_slot_map[i],
                            reuse_metadata=i > 0,
                        )
                        manager.prepare_copy_sfa_plan(plan)
                        backend.forward_metadata.sparse_kv_lim_plan = plan
                    outputs.append(
                        forward_fused_sparse_kv_offload(
                            backend,
                            query,
                            fresh[i][..., :512].contiguous(),
                            None,
                            layers[i],
                            inputs,
                            q_rope=rope,
                            k_rope=fresh[i][..., 512:].contiguous(),
                            topk_indices=plan.source_ids,
                        ).clone()
                    )
                return plan, outputs

            history_positions = list(range(K))
            accepted_positions = []
            scores_cpu = torch.zeros(context, dtype=torch.float32)

            def set_step(base_len):
                key_rows[:, 0] = -8.0
                scores_cpu.zero_()
                history = torch.tensor(history_positions, dtype=torch.long)
                scores_cpu[history] = 8.0
                accepted = None
                if accepted_positions:
                    accepted = torch.tensor(accepted_positions, dtype=torch.long)
                    scores_cpu[accepted] = 16.0
                current = torch.arange(base_len, base_len + Q, dtype=torch.long)
                scores_cpu[current] = 20.0
                history_dev = history.to(device)
                current_dev = current.to(device)
                accepted_dev = (
                    None if accepted is None else accepted.to(device)
                )
                for row in range(batch):
                    base = row * context
                    key_rows[base + history_dev, 0] = 8.0
                    if accepted_dev is not None:
                        key_rows[base + accepted_dev, 0] = 16.0
                    key_rows[base + current_dev, 0] = 20.0
                positions = []
                physical = []
                for row in range(batch):
                    positions.extend(range(base_len, base_len + Q))
                    physical.extend(mapping[row, base_len : base_len + Q].tolist())
                inputs.seq_lens.copy_(
                    torch.tensor([base_len] * batch, dtype=torch.int32, device=device)
                )
                inputs.seq_lens_cpu = torch.tensor(
                    [base_len] * batch, dtype=torch.int32
                )
                inputs.positions.copy_(torch.tensor(positions, dtype=torch.int64, device=device))
                inputs.out_cache_loc.copy_(
                    torch.tensor(physical, dtype=torch.int64, device=device)
                )
                return physical

            def poison_current_host(physical):
                idx = torch.tensor(physical, dtype=torch.long)
                for layer_id in range(num_layers):
                    manager.host_k_buffer[layer_id].view(-1, 512)[idx] = -99.0
                    manager.host_v_buffer[layer_id].view(-1, 64)[idx] = 77.0

            def check_step(plan, outputs, base_len, step):
                torch.npu.synchronize()
                loc_cpu = inputs.out_cache_loc.cpu().tolist()
                for layer_id in range(num_layers):
                    fresh_cpu = fresh[layer_id].cpu().view(token_rows, 576)
                    for idx in range(token_rows):
                        expected_payloads[layer_id][int(loc_cpu[idx])] = fresh_cpu[idx]
                for idx in range(token_rows):
                    col = idx % Q
                    visible = base_len + col + 1
                    assert_lim_topk_matches_scores(
                        plan.source_ids[idx][None],
                        scores_cpu[:visible].unsqueeze(0),
                    )
                for layer_id in range(num_layers):
                    host = torch.cat(
                        (
                            manager.host_k_buffer[layer_id].reshape(-1, 512),
                            manager.host_v_buffer[layer_id].reshape(-1, 64),
                        ),
                        dim=-1,
                    )
                    selected = plan.source_ids.cpu().long()
                    for idx in range(token_rows):
                        valid_ids = selected[idx]
                        valid_ids = valid_ids[valid_ids >= 0]
                        row = idx // Q
                        physical_ids = mapping[row, valid_ids]
                        extra = torch.tensor(
                            [int(loc_cpu[idx])], dtype=torch.long
                        )
                        checks = torch.unique(torch.cat((physical_ids, extra)))
                        torch.testing.assert_close(
                            host[checks],
                            expected_payloads[layer_id][checks],
                            rtol=0,
                            atol=0,
                        )
                    actual = outputs[layer_id].cpu().float().view(
                        token_rows, heads, 512
                    )
                    ids = plan.source_ids.cpu().long()
                    for idx in range(token_rows):
                        row = idx // Q
                        col = idx % Q
                        visible = base_len + col + 1
                        row_ids = ids[idx]
                        row_ids = row_ids[row_ids >= 0]
                        assert torch.all(row_ids < visible)
                        assert base_len + col in row_ids.tolist()
                        payload = expected_payloads[layer_id][
                            row * context : row * context + visible
                        ]
                        expected = reference_attention(
                            query[idx].cpu(),
                            rope[idx].cpu(),
                            payload,
                            row_ids,
                            layers[layer_id].scaling,
                        )
                        torch.testing.assert_close(
                            actual[idx], expected, rtol=0.01, atol=0.002
                        )
                states = manager.lim_adapter._pre_states[:batch].cpu().tolist()
                misses = plan.miss_counts.cpu().tolist()
                caches = manager.lim_adapter._pre_cache_sizes[:batch].cpu().tolist()
                if step == 0:
                    assert states == [-2] * batch
                    assert misses == [capacity] * batch
                else:
                    assert states == [-1] * batch
                    assert misses == [Q] * batch
                assert caches == [capacity] * batch

            base_len = 16380
            physical = set_step(base_len)
            poison_current_host(physical)
            plan, outputs = run()
            check_step(plan, outputs, base_len, 0)

            captured = None
            if graph:
                captured = torch.npu.NPUGraph()
                with torch.npu.graph(captured):
                    plan, outputs = run()

            previous_base = base_len
            for step, accept_len in enumerate(accept_lens, start=1):
                accepted_positions.extend(
                    range(previous_base, previous_base + accept_len)
                )
                base_len = previous_base + accept_len
                physical = set_step(base_len)
                poison_current_host(physical)
                for layer_id in range(num_layers):
                    fresh[layer_id].copy_(
                        torch.randn(
                            fresh[layer_id].shape,
                            generator=generator,
                        ).to(device=device, dtype=torch.bfloat16)
                    )
                if graph:
                    captured.replay()
                else:
                    plan, outputs = run()
                check_step(plan, outputs, base_len, step)
                previous_base = base_len
    finally:
        cleanup_manager(manager)
