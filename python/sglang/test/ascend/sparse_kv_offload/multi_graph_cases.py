"""G01: multi-NPUGraph interleaving across dense/sparse/MTP/prefill paths."""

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
from sglang.test.ascend.sparse_kv_offload.reference_lim import (
    assert_lim_topk_matches_scores,
)


K = 2048
HEADS = 32
DIM = 128
CAPACITY = 8192
CONTEXT = 8704
PAGES = CONTEXT // 128


def _index_query(tokens):
    query = torch.zeros((tokens, HEADS, DIM), dtype=torch.bfloat16, device="npu")
    query[:, :, 0] = 1
    weights = torch.full(
        (tokens, HEADS), 1.0 / HEADS, dtype=torch.bfloat16, device="npu"
    )
    return query, weights


def _write_host_from_expected(manager, expected):
    manager.host_k_buffer[0].view(-1, 512).copy_(expected[:, :512])
    manager.host_v_buffer[0].view(-1, 64).copy_(expected[:, 512:])


def _host(manager):
    return torch.cat(
        (
            manager.host_k_buffer[0].view(-1, 512),
            manager.host_v_buffer[0].view(-1, 64),
        ),
        dim=-1,
    )


def run_multi_graph_interleave():
    torch.npu.set_device(0)
    torch.manual_seed(9800)
    device = "npu"
    key = torch.full(
        (4 * PAGES, 128, 1, DIM), -8.0, dtype=torch.bfloat16, device=device
    )
    key_rows = key.view(-1, DIM)
    table_a = torch.zeros((2, PAGES), dtype=torch.int32, device=device)
    for row in range(2):
        table_a[row] = (
            torch.arange(PAGES, dtype=torch.int32, device=device) + row * PAGES
        )
    table_b = (
        torch.arange(PAGES, dtype=torch.int32, device=device) + 2 * PAGES
    ).view(1, PAGES)
    table_c = (
        torch.arange(PAGES, dtype=torch.int32, device=device) + 3 * PAGES
    ).view(1, PAGES)
    pool = ReqToTokenPool(4, CONTEXT, device, False)
    for req_id in (1, 2, 3, 4):
        pool.req_to_token[req_id, :CONTEXT] = (
            torch.arange(CONTEXT, dtype=torch.int64, device=device)
            + (req_id - 1) * CONTEXT
        )
    index_pool = IndexPool(key, num_layers=1)
    budget = make_budget(
        request_rows=pool.req_to_token.shape[0],
        context_len=CONTEXT,
        cache_tokens=CAPACITY,
        num_layers=1,
        top_k=K,
        copy_sfa_query_heads=4,
        max_query_width=4,
    )
    bind_budget(budget, index_pool)
    layer = SimpleNamespace(
        layer_id=0, tp_k_head_num=1, tp_q_head_num=4, scaling=576**-0.5
    )
    manager = None
    try:
        with single_rank_parallel_context(), get_context().override_server_args(
            disaggregation_mode="null"
        ):
            manager = FusedSparseKVCacheManager(
                pool, K, index_k_pool=index_pool
            )
            generator = torch.Generator().manual_seed(9801)
            baseline = torch.randn(
                4 * CONTEXT, 576, generator=generator
            ).to(torch.bfloat16)
            expected = baseline.clone()
            _write_host_from_expected(manager, expected)

            inputs_a = SimpleNamespace(
                batch_size=2,
                forward_mode=ForwardMode.DECODE,
                req_pool_indices=torch.tensor(
                    [1, 2], dtype=torch.int32, device=device
                ),
                seq_lens=torch.empty(2, dtype=torch.int32, device=device),
                seq_lens_cpu=torch.empty(2, dtype=torch.int32),
                positions=torch.empty(2, dtype=torch.int64, device=device),
                out_cache_loc=torch.empty(2, dtype=torch.int64, device=device),
                spec_info=None,
            )
            inputs_b = SimpleNamespace(
                batch_size=1,
                forward_mode=ForwardMode.DECODE,
                req_pool_indices=torch.tensor([3], dtype=torch.int32, device=device),
                seq_lens=torch.tensor([CAPACITY + 1], dtype=torch.int32, device=device),
                seq_lens_cpu=torch.tensor([CAPACITY + 1], dtype=torch.int32),
                positions=torch.tensor([CAPACITY], dtype=torch.int64, device=device),
                out_cache_loc=torch.tensor(
                    [2 * CONTEXT + CAPACITY], dtype=torch.int64, device=device
                ),
                spec_info=None,
            )
            base_c = CAPACITY
            inputs_c = SimpleNamespace(
                batch_size=1,
                forward_mode=ForwardMode.TARGET_VERIFY,
                req_pool_indices=torch.tensor([4], dtype=torch.int32, device=device),
                seq_lens=torch.tensor([base_c], dtype=torch.int32, device=device),
                seq_lens_cpu=torch.tensor([base_c], dtype=torch.int32),
                positions=torch.tensor(
                    list(range(base_c, base_c + 4)),
                    dtype=torch.int64,
                    device=device,
                ),
                out_cache_loc=torch.tensor(
                    [3 * CONTEXT + base_c + i for i in range(4)],
                    dtype=torch.int64,
                    device=device,
                ),
                spec_info=SimpleNamespace(num_tokens_per_req=4),
            )
            iq_a, wa = _index_query(2)
            iq_b, wb = _index_query(1)
            iq_c, wc = _index_query(4)
            qa = torch.randn(2, 4, 512, generator=generator).to(
                device=device, dtype=torch.bfloat16
            )
            ra = torch.randn(2, 4, 64, generator=generator).to(
                device=device, dtype=torch.bfloat16
            )
            fa = torch.randn(2, 1, 576, generator=generator).to(
                device=device, dtype=torch.bfloat16
            )
            qb = torch.randn(1, 4, 512, generator=generator).to(
                device=device, dtype=torch.bfloat16
            )
            rb = torch.randn(1, 4, 64, generator=generator).to(
                device=device, dtype=torch.bfloat16
            )
            fb = torch.randn(1, 1, 576, generator=generator).to(
                device=device, dtype=torch.bfloat16
            )
            qc = torch.randn(4, 4, 512, generator=generator).to(
                device=device, dtype=torch.bfloat16
            )
            rc = torch.randn(4, 4, 64, generator=generator).to(
                device=device, dtype=torch.bfloat16
            )
            fc = torch.randn(4, 1, 576, generator=generator).to(
                device=device, dtype=torch.bfloat16
            )
            offload_k = torch.randn(8, 1, 512, generator=generator).to(
                device=device, dtype=torch.bfloat16
            )
            offload_v = torch.randn(8, 1, 64, generator=generator).to(
                device=device, dtype=torch.bfloat16
            )
            prefill_dest = [
                126,
                127,
                128,
                129,
                CONTEXT + 66,
                CONTEXT + 67,
                CONTEXT + 68,
                CONTEXT + 69,
            ]
            prefill_batch = make_extend_batch(
                req_ids=[1, 2],
                seq_lens=[130, 70],
                prefixes=[126, 66],
                extends=[4, 4],
                out_cache_loc=prefill_dest,
                device=device,
            )
            backend_a = SimpleNamespace(
                graph_mode=True,
                device=device,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                sparse_kv_manager=manager,
                forward_metadata=SimpleNamespace(
                    sparse_kv_lim_plan=None,
                    sparse_kv_offload_rows=None,
                ),
            )
            backend_b = SimpleNamespace(
                graph_mode=True,
                device=device,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                sparse_kv_manager=manager,
                forward_metadata=SimpleNamespace(
                    sparse_kv_lim_plan=None,
                    sparse_kv_offload_rows=None,
                ),
            )
            backend_c = SimpleNamespace(
                graph_mode=True,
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
            resident = manager.resident_pool

            def set_inputs_a(length):
                inputs_a.seq_lens.copy_(
                    torch.tensor([length, length], dtype=torch.int32, device=device)
                )
                inputs_a.seq_lens_cpu = torch.tensor([length, length], dtype=torch.int32)
                inputs_a.positions.copy_(
                    torch.tensor(
                        [length - 1, length - 1], dtype=torch.int64, device=device
                    )
                )
                inputs_a.out_cache_loc.copy_(
                    torch.tensor(
                        [length - 1, CONTEXT + length - 1],
                        dtype=torch.int64,
                        device=device,
                    )
                )

            def reset_key_blocks(bases):
                for base in bases:
                    key_rows[base : base + CONTEXT, 0] = -8.0

            def write_key_high(bases, high_positions, value=16.0):
                high = torch.tensor(
                    high_positions, dtype=torch.long, device=device
                )
                for base in bases:
                    key_rows[base + high, 0] = value

            def run_a():
                plan = adapter.select(
                    query=iq_a,
                    weights=wa,
                    key=key,
                    block_table=table_a,
                    forward_batch=inputs_a,
                    slot_pool=resident.device_slot_map[0],
                )
                manager.prepare_copy_sfa_plan(plan)
                backend_a.forward_metadata.sparse_kv_lim_plan = plan
                output = forward_fused_sparse_kv_offload(
                    backend_a,
                    qa,
                    fa[..., :512].contiguous(),
                    None,
                    layer,
                    inputs_a,
                    q_rope=ra,
                    k_rope=fa[..., 512:].contiguous(),
                    topk_indices=plan.source_ids,
                ).clone()
                return plan, output

            def run_b():
                plan = adapter.select(
                    query=iq_b,
                    weights=wb,
                    key=key,
                    block_table=table_b,
                    forward_batch=inputs_b,
                    slot_pool=resident.device_slot_map[0],
                )
                manager.prepare_copy_sfa_plan(plan)
                backend_b.forward_metadata.sparse_kv_lim_plan = plan
                output = forward_fused_sparse_kv_offload(
                    backend_b,
                    qb,
                    fb[..., :512].contiguous(),
                    None,
                    layer,
                    inputs_b,
                    q_rope=rb,
                    k_rope=fb[..., 512:].contiguous(),
                    topk_indices=plan.source_ids,
                ).clone()
                return plan, output

            def run_c():
                plan = adapter.select(
                    query=iq_c,
                    weights=wc,
                    key=key,
                    block_table=table_c,
                    forward_batch=inputs_c,
                    slot_pool=resident.device_slot_map[0],
                )
                manager.prepare_copy_sfa_plan(plan)
                backend_c.forward_metadata.sparse_kv_lim_plan = plan
                output = forward_fused_sparse_kv_offload(
                    backend_c,
                    qc,
                    fc[..., :512].contiguous(),
                    None,
                    layer,
                    inputs_c,
                    q_rope=rc,
                    k_rope=fc[..., 512:].contiguous(),
                    topk_indices=plan.source_ids,
                ).clone()
                return plan, output

            def run_prefill():
                manager.offload_v2(
                    offload_k,
                    offload_v,
                    layer,
                    prefill_batch,
                )
                return manager.get_forward_kv(0, prefill_batch, plan=None)

            # Warm up all four graph paths, then reset persistent state.
            set_inputs_a(5000)
            reset_key_blocks([0, CONTEXT, 2 * CONTEXT, 3 * CONTEXT])
            write_key_high([0, CONTEXT], list(range(K)))
            write_key_high([2 * CONTEXT], list(range(K)))
            write_key_high(
                [3 * CONTEXT], list(range(2040))
            )
            for _ in range(3):
                run_a()
                run_b()
                run_c()
                run_prefill()
            torch.npu.synchronize()
            resident.reset_rows([1, 2, 3, 4])
            torch.npu.synchronize()
            expected = baseline.clone()
            _write_host_from_expected(manager, expected)

            graph_a = torch.npu.NPUGraph()
            with torch.npu.graph(graph_a):
                plan_a, out_a = run_a()
            graph_b = torch.npu.NPUGraph()
            with torch.npu.graph(graph_b):
                plan_b, out_b = run_b()
            graph_c = torch.npu.NPUGraph()
            with torch.npu.graph(graph_c):
                plan_c, out_c = run_c()
            graph_prefill = torch.npu.NPUGraph()
            with torch.npu.graph(graph_prefill):
                prefill_out = run_prefill()
            torch.npu.synchronize()
            # Capture-time execution is not assumed to perform host writes.
            # Reset all persistent state/host payloads and let the first
            # explicit graph replay (round 0 below) initialize and validate data.
            resident.reset_rows([1, 2, 3, 4])
            torch.npu.synchronize()
            expected = baseline.clone()
            _write_host_from_expected(manager, expected)

            prefill_rows = torch.cat(
                (
                    pool.req_to_token[1, :130].long(),
                    pool.req_to_token[2, :70].long(),
                )
            ).cpu()

            def check_decode(
                plan,
                output,
                inputs,
                attn_q,
                rope,
                fresh,
                bases,
                width,
                high_set,
                expected_miss,
            ):
                locs = inputs.out_cache_loc.cpu().tolist()
                length = int(inputs.positions[-1].cpu().item()) + 1
                ids = plan.source_ids.cpu().long()
                for token, loc in enumerate(locs):
                    row = token // width
                    expected[loc] = fresh[token].cpu().view(576)
                    selected = ids[token][ids[token] >= 0]
                    assert set(selected.tolist()) == high_set
                    visible = length - width + (token % width) + 1
                    assert torch.all(selected < visible)
                    base = bases[row]
                    host = _host(manager)
                    checks = torch.unique(
                        torch.cat(
                            (
                                selected + base,
                                torch.tensor([loc], dtype=torch.long),
                            )
                        )
                    )
                    torch.testing.assert_close(
                        host[checks], expected[checks], rtol=0, atol=0
                    )
                    expected_row = reference_attention(
                        attn_q[token].cpu(),
                        rope[token].cpu(),
                        expected[base : base + visible],
                        selected,
                        layer.scaling,
                    )
                    actual_row = output.cpu().float().view(len(locs), 4, 512)[token]
                    torch.testing.assert_close(
                        actual_row, expected_row, rtol=0.025, atol=0.025
                    )
                assert plan.miss_counts.cpu().tolist() == expected_miss
                return ids

            set_a = set(range(K))
            set_a2 = set(range(K, 2 * K))
            s1 = set(range(K))
            s2 = {CAPACITY} | set(range(300, 2347))
            assert len(s2) == K
            c0_hist = list(range(0, 2040))
            c1_hist = list(range(6000, 8036)) + [8188, 8189, 8190, 8191]
            assert len(c1_hist) == 2040

            for round_idx in range(3):
                # Graph A: short decode, dense path with rotating hot sets.
                high_a = set_a if round_idx != 1 else set_a2
                length_a = (5000, 5010, 4990)[round_idx]
                reset_key_blocks([0, CONTEXT, 2 * CONTEXT, 3 * CONTEXT])
                write_key_high([0, CONTEXT], sorted(high_a))
                set_inputs_a(length_a)
                fa.copy_(
                    torch.randn(fa.shape, generator=generator).to(
                        device=device, dtype=torch.bfloat16
                    )
                )
                graph_a.replay()
                torch.npu.synchronize()
                check_decode(
                    plan_a,
                    out_a,
                    inputs_a,
                    qa,
                    ra,
                    fa,
                    [0, CONTEXT],
                    1,
                    high_a,
                    [0, 0],
                )

                # Graph B: long sparse decode; hit, then swap to a new set.
                high_b = s1 if round_idx < 2 else s2
                reset_key_blocks([2 * CONTEXT, 3 * CONTEXT])
                write_key_high([2 * CONTEXT], sorted(high_b))
                fb.copy_(
                    torch.randn(fb.shape, generator=generator).to(
                        device=device, dtype=torch.bfloat16
                    )
                )
                graph_b.replay()
                torch.npu.synchronize()
                miss_b = (CAPACITY, 0, 1)[round_idx]
                check_decode(
                    plan_b,
                    out_b,
                    inputs_b,
                    qb,
                    rb,
                    fb,
                    [2 * CONTEXT],
                    1,
                    high_b,
                    [miss_b],
                )

                # Graph C: Q4 verify over sparse resident history.
                hist = c0_hist if round_idx != 1 else c1_hist
                reset_key_blocks([2 * CONTEXT, 3 * CONTEXT])
                write_key_high([3 * CONTEXT], hist, value=8.0)
                write_key_high(
                    [3 * CONTEXT],
                    list(range(base_c, base_c + 4)),
                    value=16.0,
                )
                fc.copy_(
                    torch.randn(fc.shape, generator=generator).to(
                        device=device, dtype=torch.bfloat16
                    )
                )
                graph_c.replay()
                torch.npu.synchronize()
                locs_c = inputs_c.out_cache_loc.cpu().tolist()
                length_c = int(inputs_c.positions[-1].cpu().item()) + 1
                for token, loc in enumerate(locs_c):
                    expected[loc] = fc[token].cpu().view(576)
                for token in range(4):
                    visible = length_c - 4 + token + 1
                    scores = torch.zeros(visible, dtype=torch.float32)
                    hist_t = torch.tensor(hist, dtype=torch.long)
                    scores[hist_t] = 8.0
                    for cur in range(base_c, base_c + token + 1):
                        if cur < visible:
                            scores[cur] = 16.0
                    assert_lim_topk_matches_scores(
                        plan_c.source_ids[token][None], scores.unsqueeze(0)
                    )
                ids_c = plan_c.source_ids.cpu().long()
                actual_c = out_c.cpu().float().view(4, 4, 512)
                host = _host(manager)
                for token in range(4):
                    visible = length_c - 4 + token + 1
                    selected = ids_c[token][ids_c[token] >= 0]
                    assert torch.all(selected < visible)
                    base = 3 * CONTEXT
                    checks = torch.unique(
                        torch.cat(
                            (
                                selected + base,
                                torch.tensor([locs_c[token]], dtype=torch.long),
                            )
                        )
                    )
                    torch.testing.assert_close(
                        host[checks], expected[checks], rtol=0, atol=0
                    )
                    expected_row = reference_attention(
                        qc[token].cpu(),
                        rc[token].cpu(),
                        expected[base : base + visible],
                        selected,
                        layer.scaling,
                    )
                    torch.testing.assert_close(
                        actual_c[token], expected_row, rtol=0.025, atol=0.025
                    )
                miss_c = plan_c.miss_counts.cpu().tolist()[0]
                if round_idx == 0:
                    assert miss_c == CAPACITY
                else:
                    assert miss_c >= 4

                # Prefill graph: publish current KV through offload_v2, gather.
                offload_k.copy_(
                    torch.randn(offload_k.shape, generator=generator).to(
                        device=device, dtype=torch.bfloat16
                    )
                )
                offload_v.copy_(
                    torch.randn(offload_v.shape, generator=generator).to(
                        device=device, dtype=torch.bfloat16
                    )
                )
                graph_prefill.replay()
                torch.npu.synchronize()
                offload_cpu = torch.cat(
                    (
                        offload_k.cpu().view(8, 512),
                        offload_v.cpu().view(8, 64),
                    ),
                    dim=-1,
                )
                for idx, loc in enumerate(prefill_dest):
                    expected[loc] = offload_cpu[idx]
                nope, rope_out = prefill_out
                torch.testing.assert_close(
                    nope.cpu().view(-1, 512),
                    expected[prefill_rows, :512],
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    rope_out.cpu().view(-1, 64),
                    expected[prefill_rows, 512:],
                    rtol=0,
                    atol=0,
                )
                assert resident.short_resident_end[0, 1].cpu().item() == -1
                assert resident.short_resident_end[0, 2].cpu().item() == -1
    finally:
        cleanup_manager(manager)
