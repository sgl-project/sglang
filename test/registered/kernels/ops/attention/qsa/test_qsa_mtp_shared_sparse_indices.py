# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Correctness and CUDA graph tests for Triton-fused QSA MTP shared sparse indices."""

import sys

import pytest
import torch

from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
    QSAMTPSharedSparseIndices,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is required for Triton QSA MTP shared sparse indices",
)


def _reference_capture(
    state: QSAMTPSharedSparseIndices,
    topk_indices: torch.Tensor,
    req_pool_indices: torch.Tensor,
    extend_lens: torch.Tensor,
    accept_tokens: torch.Tensor | None,
    front_tokens: int,
    seqlens_expanded: torch.Tensor,
    bs: int,
    layer_id: int,
) -> None:
    request_extend_lens = extend_lens[:bs].long()
    block_ends = request_extend_lens.cumsum(0) - 1
    if accept_tokens is not None and accept_tokens.numel() >= bs:
        anchor_rows = block_ends - (
            request_extend_lens - front_tokens - accept_tokens[:bs].long()
        )
    else:
        anchor_rows = block_ends
    anchor_rows = anchor_rows.clamp(min=0, max=topk_indices.shape[0] - 1)
    req_pool_rows = req_pool_indices[:bs].long()
    req_rows = torch.where(
        (request_extend_lens > 0) & (req_pool_rows > 0),
        req_pool_rows,
        state.trash_row,
    )
    captured_lens = seqlens_expanded[anchor_rows]
    state.capture(
        topk_indices.index_select(0, anchor_rows),
        req_rows,
        captured_lens,
        layer_id,
    )


def _reference_lookup(
    state: QSAMTPSharedSparseIndices,
    req_pool_indices: torch.Tensor,
    current_positions: torch.Tensor,
    layer_id: int,
) -> torch.Tensor:
    slot = state.layer_slots[int(layer_id)]
    frozen_width = state.indices.shape[2] - state.tail_width
    rows = req_pool_indices.to(torch.long)
    out = state.indices[slot, rows].clone()
    base = state.captured_len[slot, rows].to(torch.int64)
    tail = base.unsqueeze(1) + state._tail_offsets.unsqueeze(0)
    valid = tail <= current_positions.to(torch.int64).unsqueeze(1)
    frozen_count = (out[:, :frozen_width] >= 0).sum(dim=1, keepdim=True)
    out[:, frozen_width:] = -1
    dst_cols = (frozen_count + state._tail_offsets.unsqueeze(0)).clamp(
        max=out.shape[1] - 1
    )
    out.scatter_(1, dst_cols, torch.where(valid, tail, -1).to(out.dtype))
    return out


@pytest.mark.parametrize("has_accept", [False, True])
@pytest.mark.parametrize("token_topk,tail_width", [(128, 3), (2048, 4)])
@torch.inference_mode()
def test_qsa_mtp_capture_and_lookup_bitwise_parity(has_accept, token_topk, tail_width):
    device = torch.device("cuda")
    num_requests = 32
    bs = 12
    layer_ids = [3, 7]
    layer_id = 7

    ref_state = QSAMTPSharedSparseIndices(
        layer_ids=layer_ids,
        num_requests=num_requests,
        token_topk=token_topk,
        tail_width=tail_width,
        device=device,
    )
    triton_state = QSAMTPSharedSparseIndices(
        layer_ids=layer_ids,
        num_requests=num_requests,
        token_topk=token_topk,
        tail_width=tail_width,
        device=device,
    )

    gen = torch.Generator(device=device).manual_seed(123 + token_topk)
    # Include regular requests, a short-sequence request, a zero-extend dummy, and req_pool=0.
    extend_lens = torch.tensor(
        [4, 4, 3, 0, 4, 2, 4, 4, 1, 4, 3, 4], dtype=torch.int32, device=device
    )
    req_pool_indices = torch.tensor(
        [1, 5, 9, 12, 0, 14, 18, 20, 22, 25, 28, 31], dtype=torch.int32, device=device
    )
    accept_tokens = (
        torch.tensor(
            [2, 0, 1, 0, 3, 0, 2, 1, 0, 3, 1, 2], dtype=torch.int32, device=device
        )
        if has_accept
        else None
    )
    total_rows = int(extend_lens.sum().item())
    topk_indices = torch.full(
        (total_rows, token_topk), -1, dtype=torch.int32, device=device
    )
    seqlens_expanded = torch.empty(total_rows, dtype=torch.int32, device=device)
    cursor = 0
    for i in range(bs):
        el = int(extend_lens[i])
        base_seq = 40 if i % 3 == 0 else (token_topk + 500)
        for step in range(el):
            ctx_len = base_seq + step
            seqlens_expanded[cursor] = ctx_len
            valid_n = min(ctx_len, token_topk)
            topk_indices[cursor, :valid_n] = torch.randint(
                0, ctx_len, (valid_n,), dtype=torch.int32, device=device, generator=gen
            )
            cursor += 1

    _reference_capture(
        ref_state,
        topk_indices,
        req_pool_indices,
        extend_lens,
        accept_tokens,
        1,
        seqlens_expanded,
        bs,
        layer_id,
    )
    triton_state.capture_fused_extend_lens(
        topk_indices,
        req_pool_indices,
        extend_lens,
        accept_tokens,
        1,
        seqlens_expanded,
        bs,
        layer_id,
    )

    slot = ref_state.layer_slots[layer_id]
    valid_req_rows = req_pool_indices[(extend_lens > 0) & (req_pool_indices > 0)].long()
    assert torch.equal(
        triton_state.indices[slot, valid_req_rows, :token_topk],
        ref_state.indices[slot, valid_req_rows, :token_topk],
    )
    assert torch.equal(
        triton_state.captured_len[slot, valid_req_rows],
        ref_state.captured_len[slot, valid_req_rows],
    )
    assert torch.equal(
        triton_state.valid_count[slot, valid_req_rows],
        ref_state.valid_count[slot, valid_req_rows],
    )

    for step in range(tail_width):
        cur_pos = ref_state.captured_len[slot, valid_req_rows] + step
        actual_out = triton_state.lookup(
            valid_req_rows.to(torch.int32), cur_pos, layer_id
        )
        ref_out = _reference_lookup(
            ref_state, valid_req_rows.to(torch.int32), cur_pos, layer_id
        )
        assert torch.equal(actual_out, ref_out)


@torch.inference_mode()
def test_qsa_mtp_capture_and_lookup_cuda_graph():
    device = torch.device("cuda")
    bs = 8
    token_topk = 256
    tail_width = 3
    state = QSAMTPSharedSparseIndices(
        layer_ids=[0],
        num_requests=16,
        token_topk=token_topk,
        tail_width=tail_width,
        device=device,
    )
    extend_lens = torch.full((bs,), 4, dtype=torch.int32, device=device)
    req_pool_indices = torch.arange(1, bs + 1, dtype=torch.int32, device=device)
    accept_tokens = torch.tensor(
        [0, 1, 2, 3, 1, 2, 0, 3], dtype=torch.int32, device=device
    )
    topk_indices = (
        torch.arange(token_topk, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(bs * 4, token_topk)
        .contiguous()
    )
    seqlens_expanded = torch.full((bs * 4,), 512, dtype=torch.int32, device=device)
    cur_pos = torch.full((bs,), 514, dtype=torch.int32, device=device)

    state.capture_fused_extend_lens(
        topk_indices,
        req_pool_indices,
        extend_lens,
        accept_tokens,
        1,
        seqlens_expanded,
        bs,
        0,
    )
    eager = state.lookup(req_pool_indices, cur_pos, 0)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        state.capture_fused_extend_lens(
            topk_indices,
            req_pool_indices,
            extend_lens,
            accept_tokens,
            1,
            seqlens_expanded,
            bs,
            0,
        )
        state.lookup(req_pool_indices, cur_pos, 0)
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        state.capture_fused_extend_lens(
            topk_indices,
            req_pool_indices,
            extend_lens,
            accept_tokens,
            1,
            seqlens_expanded,
            bs,
            0,
        )
        replayed = state.lookup(req_pool_indices, cur_pos, 0)
    for _ in range(2):
        graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(eager, replayed)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
