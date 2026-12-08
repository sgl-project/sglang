"""Exactness tests for gfx950 sampled-threshold one-read DSA prefill top-k."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.attention.dsa.sampled_topk_hip import (
    SAMPLED_TOPK_K,
    SAMPLED_TOPK_MIN_COLS,
    SAMPLED_TOPK_MIN_ROWS,
    can_use_sampled_topk,
    dsa_sampled_topk_transform_fused,
    dsa_sampled_topk_transform_ragged_fused,
    dsa_sampled_topk_v2,
    try_dsa_sampled_topk_transform,
)
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx95_supported()),
    reason="gfx950 (MI35x) only",
)


def _assert_exact(scores, out, lengths, row_starts=None):
    for row_idx in range(scores.shape[0]):
        start = int(row_starts[row_idx].item()) if row_starts is not None else 0
        length = int(lengths[row_idx].item())
        got = out[row_idx]
        if length <= SAMPLED_TOPK_K:
            expected = torch.arange(length, dtype=torch.int32, device=scores.device)
            assert torch.equal(got[:length], expected)
            assert (got[length:] == -1).all()
            continue
        assert got.min().item() >= 0 and got.max().item() < length
        assert got.unique().numel() == SAMPLED_TOPK_K
        row = scores[row_idx, start : start + length]
        got_vals = row[got.long()].sort(descending=True).values
        ref_vals = torch.topk(row, SAMPLED_TOPK_K).values.sort(descending=True).values
        assert torch.equal(got_vals, ref_vals)


def test_can_use_sampled_topk_thresholds():
    device = "cuda"
    wide = torch.empty((SAMPLED_TOPK_MIN_ROWS, SAMPLED_TOPK_MIN_COLS), device=device)
    wide_cpu = torch.empty((SAMPLED_TOPK_MIN_ROWS, SAMPLED_TOPK_MIN_COLS), device="cpu")
    narrow = torch.empty(
        (SAMPLED_TOPK_MIN_ROWS, SAMPLED_TOPK_MIN_COLS - 1), device=device
    )
    short_batch = torch.empty(
        (SAMPLED_TOPK_MIN_ROWS - 1, SAMPLED_TOPK_MIN_COLS), device=device
    )
    assert can_use_sampled_topk(wide, SAMPLED_TOPK_K)
    assert not can_use_sampled_topk(wide_cpu, SAMPLED_TOPK_K)
    assert not can_use_sampled_topk(narrow, SAMPLED_TOPK_K)
    assert not can_use_sampled_topk(short_batch, SAMPLED_TOPK_K)
    assert not can_use_sampled_topk(wide, 1024)


def test_sampled_topk_exact_and_fallbacks():
    gen = torch.Generator(device="cuda").manual_seed(77)

    # Realistic sink + local window distribution (hits the 1-read sampled path).
    real = torch.randn(64, 70000, device="cuda", dtype=torch.float32, generator=gen)
    real *= 0.25
    real[:, :256] += 3.0
    real[:, -1024:] += 2.0
    lengths = torch.full((64,), 70000, device="cuda", dtype=torch.int32)
    _assert_exact(real, dsa_sampled_topk_v2(real, lengths, SAMPLED_TOPK_K), lengths)

    # Hidden spike between head and middle sample lines (exercises underflow fallback).
    spike = torch.randn(8, 70000, device="cuda", dtype=torch.float32, generator=gen)
    spike[:, 2000:4500] = 100.0
    spike_lens = torch.full((8,), 70000, device="cuda", dtype=torch.int32)
    _assert_exact(
        spike, dsa_sampled_topk_v2(spike, spike_lens, SAMPLED_TOPK_K), spike_lens
    )

    # All-equal and heavy ties (exercises overflow rescan fallback) + signed zeros.
    ties = torch.full((8, 70000), 3.14159, device="cuda", dtype=torch.float32)
    ties[:4, :500] = 9.0
    ties[4:, :] = 0.0
    ties[4:, 1000:5000] = -0.0
    ties[4:, :1000] = 1.0
    _assert_exact(
        ties, dsa_sampled_topk_v2(ties, spike_lens, SAMPLED_TOPK_K), spike_lens
    )

    # Mixed lengths including <= topk and unaligned row_starts.
    mixed = torch.randn(12, 72000, device="cuda", dtype=torch.float32, generator=gen)
    row_starts = torch.tensor(
        [0, 1, 2, 3, 5, 7, 13, 17, 1, 2, 3, 4], dtype=torch.int32, device="cuda"
    )
    mixed_lens = torch.tensor(
        [0, 500, 2048, 3000, 6143, 6144, 65536, 70000, 1, 2047, 2049, 71900],
        dtype=torch.int32,
        device="cuda",
    )
    _assert_exact(
        mixed,
        dsa_sampled_topk_v2(mixed, mixed_lens, SAMPLED_TOPK_K, row_starts=row_starts),
        mixed_lens,
        row_starts=row_starts,
    )


def test_sampled_topk_paged_and_ragged_transforms():
    from sgl_kernel import (
        fast_topk_transform_fused,
        fast_topk_transform_ragged_fused,
    )

    gen = torch.Generator(device="cuda").manual_seed(91)
    scores = torch.randn(64, 70000, device="cuda", dtype=torch.float32, generator=gen)
    lengths = torch.full((64,), 70000, device="cuda", dtype=torch.int32)
    # Distinct page-table rows verify per-request cu_seqlens_q routing.
    page_table = torch.stack(
        [
            torch.randperm(70000, device="cuda", dtype=torch.int32, generator=gen),
            torch.randperm(70000, device="cuda", dtype=torch.int32, generator=gen)
            + 100000,
        ]
    )
    cu_seqlens_q = torch.tensor([0, 32, 64], dtype=torch.int32, device="cuda")

    out_paged = dsa_sampled_topk_transform_fused(
        scores, lengths, page_table, cu_seqlens_q, SAMPLED_TOPK_K
    )
    ref_paged = fast_topk_transform_fused(
        scores, lengths, page_table, cu_seqlens_q, SAMPLED_TOPK_K
    )
    for row_idx in range(64):
        assert torch.equal(
            out_paged[row_idx].sort().values, ref_paged[row_idx].sort().values
        )

    # Empty first request with prefill_bs == batch must still honor cu_seqlens_q.
    small_scores = scores[:2].contiguous()
    small_lens = lengths[:2].contiguous()
    skewed_cu = torch.tensor([0, 0, 2], dtype=torch.int32, device="cuda")
    out_skewed = dsa_sampled_topk_transform_fused(
        small_scores, small_lens, page_table, skewed_cu, SAMPLED_TOPK_K
    )
    assert (out_skewed >= 100000).all()

    # Zero-copy row_to_batch routing (avoids materializing page_table[batch_idx_list]).
    r2b = torch.cat(
        [
            torch.zeros(32, dtype=torch.int32, device="cuda"),
            torch.ones(32, dtype=torch.int32, device="cuda"),
        ]
    )
    out_r2b = dsa_sampled_topk_transform_fused(
        scores, lengths, page_table, None, SAMPLED_TOPK_K, row_to_batch=r2b
    )
    for row_idx in range(64):
        assert torch.equal(
            out_r2b[row_idx].sort().values, ref_paged[row_idx].sort().values
        )

    offsets = torch.arange(64, dtype=torch.int32, device="cuda") * 1000
    out_ragged = dsa_sampled_topk_transform_ragged_fused(
        scores, lengths, offsets, SAMPLED_TOPK_K
    )
    ref_ragged = fast_topk_transform_ragged_fused(
        scores, lengths, offsets, SAMPLED_TOPK_K
    )
    for row_idx in range(64):
        assert torch.equal(
            out_ragged[row_idx].sort().values, ref_ragged[row_idx].sort().values
        )


def test_sampled_topk_nan_signed_zero_and_graph_replay():
    from sgl_kernel import fast_topk_v2

    def order_key_u32(vals: torch.Tensor) -> torch.Tensor:
        bits = vals.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        neg = (bits & 0x80000000) != 0
        return torch.where(neg, (~bits) & 0xFFFFFFFF, bits | 0x80000000)

    gen = torch.Generator(device="cuda").manual_seed(123)
    scores = torch.randn(64, 70000, device="cuda", dtype=torch.float32, generator=gen)
    # Inject +NaN, -NaN, +0.0, and -0.0 and compare ordered uint32 keys against sgl_kernel.
    scores[:, 10] = float("nan")
    scores[:, 11] = -float("nan")
    scores[:, 100:2500] = 0.0
    scores[:, 2500:5000] = -0.0
    lengths = torch.full((64,), 70000, device="cuda", dtype=torch.int32)
    got = dsa_sampled_topk_v2(scores, lengths, SAMPLED_TOPK_K)
    ref = fast_topk_v2(scores, lengths, SAMPLED_TOPK_K)
    for row_idx in range(64):
        got_keys = order_key_u32(scores[row_idx, got[row_idx].long()]).sort().values
        ref_keys = order_key_u32(scores[row_idx, ref[row_idx].long()]).sort().values
        assert torch.equal(got_keys, ref_keys)

    # CUDA graph capture and replay with updated lengths and row_starts.
    g_scores = torch.randn(64, 72000, device="cuda", dtype=torch.float32, generator=gen)
    g_lengths = torch.full((64,), 66000, device="cuda", dtype=torch.int32)
    g_starts = torch.zeros(64, device="cuda", dtype=torch.int32)
    _ = dsa_sampled_topk_v2(g_scores, g_lengths, SAMPLED_TOPK_K, row_starts=g_starts)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_out = dsa_sampled_topk_v2(
            g_scores, g_lengths, SAMPLED_TOPK_K, row_starts=g_starts
        )
    g_lengths.fill_(70000)
    g_starts.copy_(torch.arange(64, dtype=torch.int32, device="cuda") * 17)
    graph.replay()
    torch.cuda.synchronize()
    _assert_exact(g_scores, g_out, g_lengths, row_starts=g_starts)


def test_try_sampled_topk_request_selector_and_paged_graph_replay():
    rows, cols = 64, 65536
    gen = torch.Generator(device="cuda").manual_seed(2025)
    scores = torch.randn(
        (rows, cols), device="cuda", generator=gen, dtype=torch.float32
    )
    lengths = torch.full((rows,), cols, device="cuda", dtype=torch.int32)
    page_table = torch.arange(2 * cols, device="cuda", dtype=torch.int32).view(2, cols)
    cu_q = torch.tensor([0, 32, 64], device="cuda", dtype=torch.int32)

    row_to_batch = torch.zeros((rows,), device="cuda", dtype=torch.int32)
    # Only the chunk caller knows that a tensor is a token map rather than a request selector.
    for selector, cu in (([1, 0], cu_q), (row_to_batch, None)):
        assert (
            try_dsa_sampled_topk_transform(
                logits=scores,
                lengths=lengths,
                topk=2048,
                is_paged=True,
                page_table_1=page_table,
                cu_seqlens_q=cu,
                batch_idx_list=selector,
            )
            is None
        )

    # Without batch_idx_list, cu_seqlens_q paged transform succeeds and matches reference.
    out_cu = try_dsa_sampled_topk_transform(
        logits=scores,
        lengths=lengths,
        topk=2048,
        is_paged=True,
        page_table_1=page_table,
        cu_seqlens_q=cu_q,
    )
    assert out_cu is not None
    ref_raw = torch.topk(scores, 2048, dim=-1).indices.to(torch.int32)
    ref_cu = torch.empty_like(ref_raw)
    ref_cu[:32] = page_table[0][ref_raw[:32]]
    ref_cu[32:] = page_table[1][ref_raw[32:]]
    assert torch.equal(
        torch.sort(out_cu, dim=-1).values, torch.sort(ref_cu, dim=-1).values
    )

    # Per-row device row_to_batch supports CUDA graph capture + in-place mutation replay.
    _ = dsa_sampled_topk_transform_fused(
        scores, lengths, page_table, None, SAMPLED_TOPK_K, row_to_batch=row_to_batch
    )
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_g = dsa_sampled_topk_transform_fused(
            scores, lengths, page_table, None, SAMPLED_TOPK_K, row_to_batch=row_to_batch
        )
    assert out_g is not None

    # Mutate row_to_batch in place to select batch 1 for upper half and batch 0 for lower half.
    row_to_batch[:32].fill_(1)
    row_to_batch[32:].fill_(0)
    g.replay()
    torch.cuda.synchronize()
    ref_mut = torch.empty_like(ref_raw)
    ref_mut[:32] = page_table[1][ref_raw[:32]]
    ref_mut[32:] = page_table[0][ref_raw[32:]]
    assert torch.equal(
        torch.sort(out_g, dim=-1).values, torch.sort(ref_mut, dim=-1).values
    )


@pytest.mark.parametrize("rows", [63, 64])
def test_paged_indexer_row_chunk(rows):
    """A TP slice crossing a request boundary maps packed score positions to local slots."""
    from sglang.kernels.ops.attention.dsa import sampled_topk_hip
    from sglang.srt.environ import envs
    from sglang.srt.layers.attention.dsa.dsa_indexer_hip import paged_chunk_topk
    from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import DSAIndexerMetadata
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod

    i32 = dict(device="cuda", dtype=torch.int32)
    width = 65536
    local = torch.arange(width, **i32)
    table = torch.stack((local + 2 * width, local.flip([0])))
    metadata = DSAIndexerMetadata(
        attn_metadata=SimpleNamespace(page_table_1=table),
        topk_transform_method=TopkTransformMethod.PAGED,
    )
    ids = torch.arange(rows + 4, **i32).ge(31).int()[4:]
    starts = ids * width
    lengths = width - torch.arange(rows, **i32)
    scores = torch.arange(2 * width, device="cuda", dtype=torch.float32)
    scores = scores.expand(rows, -1).contiguous()
    with (
        envs.SGLANG_DSA_FUSE_TOPK.override(True),
        envs.SGLANG_OPT_USE_TOPK_V2.override(False),
        patch.object(
            sampled_topk_hip,
            "dsa_sampled_topk_transform_fused",
            wraps=dsa_sampled_topk_transform_fused,
        ) as sampled,
    ):
        got = paged_chunk_topk(
            metadata,
            scores,
            SAMPLED_TOPK_K,
            row_starts=starts,
            lengths=lengths,
            row_to_batch=ids,
        )
    if rows >= SAMPLED_TOPK_MIN_ROWS:
        assert sampled.call_args.kwargs["page_table_size_1"] is table
        assert sampled.call_args.kwargs["row_to_batch"] is ids
    else:
        sampled.assert_not_called()
    positions = lengths[:, None] - 1 - torch.arange(SAMPLED_TOPK_K, **i32)
    expected = table[ids[:, None], positions]
    assert torch.equal(got.sort(dim=1).values, expected.sort(dim=1).values)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
