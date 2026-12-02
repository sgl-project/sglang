"""Compare QSA CP prefill backends with a dense reference."""

import sys
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.kernels.ops.attention import qsa_flashattn
from sglang.srt.layers.attention import qwen_sparse_attn_backend
from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend
from sglang.srt.layers.cp import base as cp_base
from sglang.srt.layers.cp import interleave, zigzag
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.mem_cache_utils import routed

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")


@pytest.mark.parametrize(
    "strategy_name,rank,cache_dtype,sharded,path",
    [
        (name, rank, dtype, sharded, "paged")
        for name, rank in (
            ("zigzag", 0),
            ("zigzag", 1),
            ("interleave", 0),
            ("interleave", 3),
            ("short_tail", 0),
        )
        for dtype in (
            (torch.float8_e4m3fn,)
            if name == "short_tail"
            else (torch.bfloat16, torch.float8_e4m3fn)
        )
        for sharded in (False, True)
    ]
    + [("interleave", 3, torch.bfloat16, False, "packed")]
    + [
        ("interleave", 0, dtype, False, "fa3")
        for dtype in (torch.bfloat16, torch.float8_e4m3fn)
    ],
)
def test_qsa_cp_prefill_matches_dense_reference(
    monkeypatch, strategy_name, rank, cache_dtype, sharded, path
):
    device = "cuda"
    head_dim = 256 if path == "fa3" else 64
    if (
        path == "fa3"
        and qwen_sparse_attn_backend._resolve_ppu_fa3_qsa_with_kvcache() is None
    ):
        pytest.skip("requires a QSA-enabled SAIL FlashAttention build")
    prefix_lens = [0, 0] if path == "packed" else [5, 9]
    extend_lens = {
        "zigzag": [8, 5],
        "interleave": [2, 11],
        "short_tail": [1, 2],
    }[strategy_name]
    monkeypatch.setenv("SGLANG_SAIL_QSA_FA3_SPARSE_ATTN", str(int(path == "fa3")))
    seq_lens = [prefix + extend for prefix, extend in zip(prefix_lens, extend_lens)]
    monkeypatch.setattr(
        cp_base, "get_parallel", lambda: SimpleNamespace(attn_cp_rank=rank)
    )
    monkeypatch.setattr(zigzag, "get_device", lambda: SimpleNamespace(device=device))
    strategy = meta = None
    if strategy_name != "short_tail":
        strategy = (
            zigzag.ZigzagCPStrategy(cp_size=2)
            if strategy_name == "zigzag"
            else interleave.InterleaveCPStrategy(cp_size=4)
        )
        meta = strategy.build_metadata(sum(extend_lens), seq_lens, extend_lens)
        meta.per_rank_logical_token = meta.per_rank_actual_token
        meta.per_rank_actual_token = [8] * strategy.cp_size
        meta.max_rank_len = [8] * strategy.cp_size
    monkeypatch.setattr(qwen_sparse_attn_backend, "get_cp_strategy", lambda: strategy)

    generator = torch.Generator(device=device).manual_seed(42)
    queries = torch.randn(
        sum(extend_lens),
        4,
        head_dim,
        generator=generator,
        device=device,
        dtype=torch.bfloat16,
    )
    keys, values = [
        [
            torch.randn(length, 2, head_dim, generator=generator, device=device).to(
                torch.bfloat16
            )
            for length in seq_lens
        ]
        for _ in range(2)
    ]
    new_k = torch.cat([key[prefix:] for key, prefix in zip(keys, prefix_lens)])
    new_v = torch.cat([value[prefix:] for value, prefix in zip(values, prefix_lens)])

    # Logical slots and scratch rows are disjoint when sharded. Keep the wrong
    # slots in bounds and zero-filled so a regression fails numerically without
    # poisoning the CUDA context with an illegal memory access.
    capacity = 64
    logical_offset = capacity if sharded else 0
    slots = torch.randperm(capacity - 1, generator=generator, device=device) + 1
    slot_table = torch.zeros((2, max(seq_lens)), dtype=torch.int32, device=device)
    k_cache = torch.zeros((2 * capacity, 2, head_dim), dtype=cache_dtype, device=device)
    v_cache = torch.zeros_like(k_cache)
    out_cache_locs = []
    offset = 0
    for row, (length, prefix) in enumerate(zip(seq_lens, prefix_lens)):
        request_slots = slots[offset : offset + length]
        offset += length
        slot_table[row, :length] = request_slots.to(torch.int32)
        k_cache[request_slots[:prefix]] = keys[row][:prefix].to(cache_dtype)
        v_cache[request_slots[:prefix]] = values[row][:prefix].to(cache_dtype)
        out_cache_locs.append(request_slots[prefix:] + logical_offset)

    def store_kv(layer, locations, k, v):
        scratch_rows = locations.long() - logical_offset
        k_cache[scratch_rows] = k.to(cache_dtype)
        v_cache[scratch_rows] = v.to(cache_dtype)

    pool = SimpleNamespace(
        set_kv_buffer=Mock(side_effect=store_kv),
        get_key_buffer=lambda _: k_cache,
        get_value_buffer=lambda _: v_cache,
        get_kv_buffer=lambda _: (k_cache, v_cache),
    )
    # Different request-pool order from batch order, plus an invalid physical
    # slot referenced by a logical selection in the FA3 case.
    req_to_token = slot_table.flip(0).contiguous()
    req_to_token[:, 1] = k_cache.shape[0]
    backend = SimpleNamespace(
        token_to_kv_pool=routed(pool),
        kv_layers=pool.layer_router,
        req_to_token=req_to_token,
        _kv_shard_pool=object() if sharded else None,
        _pad_extend_output=QwenSparseAttnBackend._pad_extend_output,
        _resolve_metadata=lambda _: SimpleNamespace(
            token_slot_table=slot_table + logical_offset,
            kv_shard_slot_table=slot_table if sharded else None,
            sequence_lengths=torch.tensor(seq_lens, dtype=torch.int32, device=device),
            row_req_pool_indices=torch.tensor([1, 0], dtype=torch.int32, device=device),
            token_to_batch_idx=torch.arange(
                2, dtype=torch.int32, device=device
            ).repeat_interleave(torch.tensor(extend_lens, device=device)),
            is_cuda_graph=False,
        ),
        _cp_kv_pending=None,
        _try_fused_kv_attention=lambda *args: None,
        _is_speculative_paged_mode=QwenSparseAttnBackend._is_speculative_paged_mode,
    )
    if path == "fa3":
        for name in ("_fa3_qsa_supported", "_forward_fa3_qsa_sparse"):
            setattr(
                backend, name, MethodType(getattr(QwenSparseAttnBackend, name), backend)
            )
        monkeypatch.setattr(
            qwen_sparse_attn_backend,
            "cp_shard_hidden_states",
            strategy.shard_hidden_states,
        )

    batch = SimpleNamespace(
        attn_cp_metadata=meta,
        seq_lens_cpu=seq_lens,
        extend_seq_lens_cpu=extend_lens,
        extend_seq_lens=torch.tensor(extend_lens, dtype=torch.int32, device=device),
        forward_mode=ForwardMode.EXTEND,
        out_cache_loc=torch.cat(out_cache_locs),
    )
    rows = torch.arange(sum(extend_lens), device=device)
    if strategy is None:
        local_q, local_k, local_v = queries, new_k, new_v
        num_local = rows.numel()
        local_rows = rows
    else:
        local_q, local_k, local_v = [
            strategy.shard_hidden_states(tensor, batch)
            for tensor in (queries, new_k, new_v)
        ]
        num_local = (
            meta.total_q_prev_tokens + meta.total_q_next_tokens
            if strategy_name == "zigzag"
            else meta.per_rank_logical_token[rank]
        )
        local_rows = strategy.shard_hidden_states(rows, batch)[:num_local]
    positions = torch.cat(
        [
            torch.arange(prefix, length, device=device)
            for prefix, length in zip(prefix_lens, seq_lens)
        ]
    )[local_rows]
    if path == "fa3":
        topk = torch.tensor(
            [-1, 0, -1, 1, -1, max(seq_lens)],
            dtype=torch.int32,
            device=device,
        ).repeat(num_local, 1)
        topk[:, 2] = positions
        topk[-1].fill_(-1)
    else:
        candidates = torch.arange(max(seq_lens), dtype=torch.int32, device=device)
        topk = torch.where(candidates <= positions[:, None], candidates, -1)
    monkeypatch.setattr(
        qwen_sparse_attn_backend,
        "_gather_cp_kv",
        lambda *args: (new_k, new_v),
    )
    paged_attention = Mock(
        wraps=qwen_sparse_attn_backend.sparse_gqa_paged_prefill_triton
    )
    monkeypatch.setattr(
        qwen_sparse_attn_backend, "sparse_gqa_paged_prefill_triton", paged_attention
    )
    packed_attention = Mock(
        wraps=qwen_sparse_attn_backend.sparse_gqa_fwd_interface_triton_ck
    )
    monkeypatch.setattr(
        qwen_sparse_attn_backend, "sparse_gqa_fwd_interface_triton_ck", packed_attention
    )
    fa3_attention = Mock(wraps=qsa_flashattn.sparse_qsa_flashattn)
    monkeypatch.setattr(qsa_flashattn, "sparse_qsa_flashattn", fa3_attention)
    layer = SimpleNamespace(
        layer_id=0, tp_q_head_num=4, head_dim=head_dim, scaling=head_dim**-0.5
    )
    pack_kv = Mock(side_effect=AssertionError("paged prefill must read the KV pool"))
    monkeypatch.setattr(qwen_sparse_attn_backend, "pack_qsa_prefill_kv", pack_kv)
    if strategy is None:
        actual = QwenSparseAttnBackend.forward_extend(
            backend, local_q, local_k, local_v, layer, batch, topk_indices=topk
        )
    else:
        actual = QwenSparseAttnBackend._forward_extend_cp(
            backend, local_q, local_k, local_v, layer, batch, topk, True
        )
    pack_kv.assert_not_called()
    attention_calls = {
        "paged": paged_attention,
        "packed": packed_attention,
        "fa3": fa3_attention,
    }
    for name, call in attention_calls.items():
        assert call.call_count == int(name == path), name
    pool.set_kv_buffer.assert_called_once()

    if strategy_name == "interleave" and rank == 3:
        # The first two global rows belong to request 0, so rank 3 has no
        # queries for it. Its three queries for request 1 have positions
        # prefix + [1, 5, 9] and must use request 1's K/V.
        args, kwargs = attention_calls[path].call_args
        cu_q, kv_lens = (args[5], args[6]) if path == "paged" else (args[4], args[6])
        assert kwargs["q_stride"] == 4
        assert cu_q.tolist() == [0, 0, 3]
        assert kv_lens[1].item() == prefix_lens[1] + 10
    if path == "fa3":
        assert fa3_attention.call_args.kwargs["row_to_batch"].tolist() == [0, 1, 1, 1]

    # Independent reference against each request's logical K/V, including
    # storage rounding. FA3 selects position 0 and the current position.
    expected = []
    for query_row, position in zip(local_rows.tolist(), positions.tolist()):
        row = int(query_row >= extend_lens[0])
        fp8_fa3 = path == "fa3" and cache_dtype == torch.float8_e4m3fn
        query = queries[query_row]
        if fp8_fa3:
            query = query.to(cache_dtype)
        if path == "fa3" and len(expected) == num_local - 1:
            expected.append(torch.zeros_like(query, dtype=torch.float32))
            continue
        selected = [0, position] if path == "fa3" else slice(position + 1)
        key = keys[row][selected].to(cache_dtype).float().repeat_interleave(2, dim=1)
        value = (
            values[row][selected].to(cache_dtype).float().repeat_interleave(2, dim=1)
        )
        scores = torch.einsum("hd,nhd->hn", query.float(), key) * layer.scaling
        if fp8_fa3:
            # Both selected keys fit one tile. FA3 scales the exponentials
            # by 2**8 and rounds them to E4M3 before PV and normalization.
            weights = (
                (256 * (scores - scores.amax(-1, keepdim=True)).exp())
                .to(cache_dtype)
                .float()
            )
            probabilities = weights / weights.sum(-1, keepdim=True)
        else:
            probabilities = scores.softmax(-1)
        expected.append(torch.einsum("hn,nhd->hd", probabilities, value))
    expected = torch.stack(expected).flatten(1)
    if path == "fa3":
        assert torch.count_nonzero(actual[num_local - 1]).item() == 0
    torch.testing.assert_close(
        actual[:num_local].float(), expected, atol=2e-2, rtol=2e-2
    )
    assert actual.shape == (local_q.shape[0], 4 * head_dim)
    torch.testing.assert_close(actual[num_local:], torch.zeros_like(actual[num_local:]))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
