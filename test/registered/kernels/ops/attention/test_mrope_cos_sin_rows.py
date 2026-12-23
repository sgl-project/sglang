"""Unit tests for single-launch PDL MRoPE cos_sin_rows (+ arange indices) kernel."""

from __future__ import annotations

import sys
import unittest

import pytest
import torch

from sglang.kernels.ops.attention.mrope_cos_sin_rows import (
    can_use_mrope_cos_sin_rows,
    mrope_cos_sin_rows,
)
from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")


def _ref_cos_sin_rows(
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    row_axes: torch.Tensor,
) -> torch.Tensor:
    row_lanes = torch.arange(cos_sin_cache.shape[1], device=cos_sin_cache.device)
    return cos_sin_cache[positions[row_axes].t(), row_lanes].float()


@unittest.skipIf(not torch.cuda.is_available(), "CUDA required")
@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("pos_dtype", [torch.int64, torch.int32])
@pytest.mark.parametrize("num_tokens", [0, 1, 4, 16, 32, 513])
@pytest.mark.parametrize("rotary_dim", [64, 128])
def test_mrope_cos_sin_rows_bit_exact(
    cache_dtype: torch.dtype,
    pos_dtype: torch.dtype,
    num_tokens: int,
    rotary_dim: int,
):
    device = torch.device("cuda")
    torch.manual_seed(17)
    max_pos = 2048
    cos_sin_cache = torch.randn((max_pos, rotary_dim), dtype=cache_dtype, device=device)
    half = rotary_dim // 2
    axis_map = torch.tensor(
        [i % 3 for i in range(half)], dtype=torch.int64, device=device
    )
    row_axes = axis_map.repeat(2)
    positions = torch.randint(
        0, max_pos, (3, num_tokens), dtype=pos_dtype, device=device
    )

    assert can_use_mrope_cos_sin_rows(cos_sin_cache, positions, row_axes)
    ref = _ref_cos_sin_rows(cos_sin_cache, positions, row_axes)

    got_rows = mrope_cos_sin_rows(
        cos_sin_cache, positions, row_axes, return_indices=False
    )
    assert got_rows.dtype == torch.float32
    assert torch.equal(got_rows, ref)

    got_rows2, got_idx = mrope_cos_sin_rows(
        cos_sin_cache, positions, row_axes, return_indices=True
    )
    assert torch.equal(got_rows2, ref)
    assert got_idx.dtype == torch.int64
    assert torch.equal(got_idx, torch.arange(num_tokens, device=device))


@unittest.skipIf(not torch.cuda.is_available(), "CUDA required")
def test_mrope_cos_sin_rows_sliced_positions_and_cuda_graph():
    device = torch.device("cuda")
    torch.manual_seed(23)
    rope = MRotaryEmbedding(
        head_size=64,
        rotary_dim=64,
        max_position_embeddings=4096,
        base=8000000,
        is_neox_style=True,
        dtype=torch.bfloat16,
        mrope_section=[8, 12, 12],
        mrope_interleaved=True,
        mrope_interleaved_glm=True,
    ).to(device)

    # Non-contiguous row stride (sliced from a larger static graph buffer).
    backing = torch.randint(0, 4096, (3, 128), dtype=torch.int64, device=device)
    positions = backing[:, :4]
    assert positions.stride(0) == 128 and positions.stride(1) == 1

    ref_rows = _ref_cos_sin_rows(rope.cos_sin_cache, positions, rope._row_axes)
    got_rows, got_idx = rope.cos_sin_rows_and_indices(positions)
    assert torch.equal(got_rows, ref_rows)
    assert torch.equal(got_idx, torch.arange(4, device=device))

    # Capture + replay with mutated backing positions.
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        cap_rows, cap_idx = rope.cos_sin_rows_and_indices(positions)
    backing[:, :4].copy_(
        torch.randint(0, 4096, (3, 4), dtype=torch.int64, device=device)
    )
    g.replay()
    torch.cuda.synchronize()
    expected = _ref_cos_sin_rows(rope.cos_sin_cache, positions, rope._row_axes)
    assert torch.equal(cap_rows, expected)
    assert torch.equal(cap_idx, torch.arange(4, device=device))


@unittest.skipIf(not torch.cuda.is_available(), "CUDA required")
def test_mrope_cos_sin_rows_pdl_chained_with_fused_indexer():
    """Back-to-back PDL launch into fused_k_indexer_norm_rope_store and
    fused_q_indexer_rope_first_quant must wait on PDL before reading pos_indices."""
    from sglang.kernels.ops.attention.dsa.indexer_k import (
        fused_k_indexer_norm_rope_store,
    )
    from sglang.kernels.ops.attention.dsa.indexer_q import (
        fused_q_indexer_rope_first_quant,
    )

    device = torch.device("cuda")
    torch.manual_seed(31)
    rope = MRotaryEmbedding(
        head_size=64,
        rotary_dim=64,
        max_position_embeddings=4096,
        base=8000000,
        is_neox_style=False,
        dtype=torch.bfloat16,
        mrope_section=[8, 12, 12],
        mrope_interleaved=True,
        mrope_interleaved_glm=True,
    ).to(device)

    page_size = 64
    cache = torch.zeros((4, page_size * 132), dtype=torch.uint8, device=device)
    k_weight = torch.ones(128, dtype=torch.float32, device=device)
    k_bias = torch.zeros(128, dtype=torch.float32, device=device)
    q_weight = torch.ones((4, 32), dtype=torch.bfloat16, device=device)

    # Poison allocator blocks with huge OOB int64 values so any pre-PDL read
    # of uninitialized pos_indices triggers an immediate illegal memory access.
    for num_tokens in (1, 4):
        k_in = torch.randn((num_tokens, 128), dtype=torch.bfloat16, device=device)
        q_in = torch.randn((num_tokens, 32, 128), dtype=torch.bfloat16, device=device)
        locs = torch.arange(num_tokens, dtype=torch.int64, device=device)
        pos = torch.randint(0, 4096, (3, num_tokens), dtype=torch.int64, device=device)
        for _ in range(100):
            poison = torch.full(
                (num_tokens,), 1 << 40, dtype=torch.int64, device=device
            )
            del poison
            rows, idx = rope.cos_sin_rows_and_indices(pos)
            fused_k_indexer_norm_rope_store(
                k_in,
                cache,
                locs,
                k_weight,
                k_bias,
                1e-6,
                rows,
                idx,
                page_size,
                hadamard=True,
                neox_style=False,
            )
            fused_q_indexer_rope_first_quant(
                q_in,
                q_weight[:num_tokens],
                1.0,
                rows,
                idx,
                hadamard=True,
                neox_style=False,
            )
        torch.cuda.synchronize()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
