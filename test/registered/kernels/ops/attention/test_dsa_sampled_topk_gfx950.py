"""Exactness tests for gfx950 sampled-threshold one-read DSA prefill top-k."""

import sys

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


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
