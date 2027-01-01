# SPDX-License-Identifier: Apache-2.0
"""Correctness and boundary tests for triton_mrope_fused, including partial RoPE."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.attention.rotary_triton import triton_mrope_fused
from sglang.srt.layers.rotary_embedding.mrope import (
    MRotaryEmbedding,
    apply_interleaved_rope,
)
from sglang.srt.layers.rotary_embedding.utils import apply_rotary_emb
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")


def _make_cos_sin_cache(
    max_position: int, rotary_dim: int, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    inv_freq = 1.0 / (
        10000.0
        ** (
            torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device)
            / rotary_dim
        )
    )
    t = torch.arange(max_position, dtype=torch.float32, device=device)
    freqs = torch.einsum("i,j->ij", t, inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(dtype).contiguous()


def _build_axis_map(
    mrope_section: list[int],
    rotary_dim: int,
    is_interleaved: bool,
    is_interleaved_glm: bool,
    cos_sin_cache: torch.Tensor,
) -> torch.Tensor:
    return MRotaryEmbedding._build_axis_map(
        SimpleNamespace(
            mrope_section=mrope_section,
            rotary_dim=rotary_dim,
            mrope_interleaved=is_interleaved,
            mrope_interleaved_glm=is_interleaved_glm,
            cos_sin_cache=cos_sin_cache,
        )
    )


def _reference_mrope(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    head_size: int,
    rotary_dim: int,
    mrope_section: list[int],
    is_interleaved: bool,
    is_interleaved_glm: bool,
    is_neox_style: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos_sin = cos_sin_cache[positions]
    cos, sin = cos_sin.chunk(2, dim=-1)
    if is_interleaved and is_interleaved_glm:
        num_pairs = rotary_dim // 2
        axes = []
        spent = [0, 0, 0]
        for lane in range(num_pairs):
            axis = lane % 3
            while spent[axis] >= mrope_section[axis]:
                axis = (axis + 1) % 3
            spent[axis] += 1
            axes.append(axis)
        axis_map = torch.tensor(axes, dtype=torch.long, device=positions.device)
        lanes = torch.arange(num_pairs, device=positions.device)
        cos = cos[axis_map, :, lanes].T
        sin = sin[axis_map, :, lanes].T
    elif is_interleaved:
        cos = apply_interleaved_rope(cos, mrope_section)
        sin = apply_interleaved_rope(sin, mrope_section)
    else:
        cos = torch.cat(
            [m[i] for i, m in enumerate(cos.split(mrope_section, dim=-1))], dim=-1
        )
        sin = torch.cat(
            [m[i] for i, m in enumerate(sin.split(mrope_section, dim=-1))], dim=-1
        )

    def _rotate(x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_3d = x.view(orig_shape[0], -1, head_size)
        x_rot = apply_rotary_emb(x_3d[..., :rotary_dim], cos, sin, is_neox_style)
        return torch.cat((x_rot, x_3d[..., rotary_dim:]), dim=-1).reshape(orig_shape)

    return _rotate(query), _rotate(key)


@pytest.mark.parametrize(
    "head_size,rotary_dim,mrope_section",
    [
        (256, 64, [11, 11, 10]),  # Qwen3.5 partial rotary (4x head_size / rotary_dim)
        (128, 64, [16, 8, 8]),  # 0.5 partial rotary
        (128, 96, [16, 16, 16]),  # non-pow2 rotary_dim (half_rd=48 < pad_rd//2=64)
        (256, 64, [1, 1, 30]),  # skewed section where 3 * mrope_section_w > half_rd
        (128, 128, [24, 20, 20]),  # full rotary (Qwen3-VL)
    ],
)
@pytest.mark.parametrize(
    "layout", ["sections", "interleaved", "interleaved_glm", "glm_only"]
)
@pytest.mark.parametrize("use_axis_map", [True, False])
@pytest.mark.parametrize("is_neox_style", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_triton_mrope_fused_matches_reference(
    head_size: int,
    rotary_dim: int,
    mrope_section: list[int],
    layout: str,
    use_axis_map: bool,
    is_neox_style: bool,
    dtype: torch.dtype,
):
    """Fused Triton MRoPE matches reference and preserves unrotated tail dims."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if layout == "interleaved_glm" and not use_axis_map:
        pytest.skip("GLM interleaved layout requires axis_map")

    torch.manual_seed(0)
    device = torch.device("cuda")
    max_pos = 64
    num_tokens = 17
    n_qh, n_kh = 8, 2

    cache = _make_cos_sin_cache(max_pos, rotary_dim, dtype, device)
    base_pos = torch.arange(num_tokens, device=device, dtype=torch.int64)
    positions = torch.stack(
        [
            (max_pos - 1 - base_pos) % max_pos,
            (base_pos * 7 + max_pos - 1) % max_pos,
            (base_pos * 13 + max_pos - 1) % max_pos,
        ],
        dim=0,
    ).contiguous()

    q_orig = torch.randn(num_tokens, n_qh * head_size, device=device, dtype=dtype)
    k_orig = torch.randn(num_tokens, n_kh * head_size, device=device, dtype=dtype)

    is_interleaved = layout in ("interleaved", "interleaved_glm")
    is_interleaved_glm = layout in ("interleaved_glm", "glm_only")
    axis_map = _build_axis_map(
        mrope_section, rotary_dim, is_interleaved, is_interleaved_glm, cache
    )

    q_ref, k_ref = _reference_mrope(
        positions,
        q_orig.clone(),
        k_orig.clone(),
        cache,
        head_size,
        rotary_dim,
        mrope_section,
        is_interleaved,
        is_interleaved_glm,
        is_neox_style,
    )

    q_got = q_orig.clone()
    k_got = k_orig.clone()
    triton_mrope_fused(
        q_got,
        k_got,
        cache,
        positions,
        mrope_section,
        head_size,
        rotary_dim,
        is_interleaved,
        is_interleaved_glm,
        is_neox_style,
        axis_map if use_axis_map else None,
    )
    torch.cuda.synchronize()

    tol = (
        dict(rtol=1e-5, atol=1e-5)
        if dtype == torch.float32
        else dict(rtol=1e-2, atol=2e-2)
    )
    torch.testing.assert_close(q_got, q_ref, **tol)
    torch.testing.assert_close(k_got, k_ref, **tol)

    if rotary_dim < head_size:
        q_got_3d = q_got.view(num_tokens, n_qh, head_size)
        q_orig_3d = q_orig.view(num_tokens, n_qh, head_size)
        k_got_3d = k_got.view(num_tokens, n_kh, head_size)
        k_orig_3d = k_orig.view(num_tokens, n_kh, head_size)
        assert torch.equal(q_got_3d[..., rotary_dim:], q_orig_3d[..., rotary_dim:])
        assert torch.equal(k_got_3d[..., rotary_dim:], k_orig_3d[..., rotary_dim:])


@pytest.mark.parametrize(
    "head_size,rotary_dim,mrope_section,is_interleaved,is_interleaved_glm,use_axis_map",
    [
        (256, 64, [11, 11, 10], True, False, True),
        (256, 64, [11, 11, 10], True, False, False),
        (128, 96, [16, 16, 16], True, False, True),
        (128, 96, [16, 16, 16], True, False, False),
        (256, 64, [1, 1, 30], True, False, True),
        (128, 64, [16, 8, 8], True, True, True),
    ],
)
def test_partial_rotary_boundary_positions_no_oob(
    head_size: int,
    rotary_dim: int,
    mrope_section: list[int],
    is_interleaved: bool,
    is_interleaved_glm: bool,
    use_axis_map: bool,
):
    """Tight cache and axis_map at position == max_pos - 1 must not read OOB."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    device = torch.device("cuda")
    # Tight 1-row cache allocated last so unmasked OOB loads fall past the
    # cudaMalloc boundary under PYTORCH_NO_CUDA_MEMORY_CACHING=1 memcheck.
    max_pos = 1
    num_tokens = 8
    positions = torch.full(
        (3, num_tokens), max_pos - 1, dtype=torch.int64, device=device
    )
    q = torch.randn(num_tokens, 4 * head_size, dtype=torch.bfloat16, device=device)
    k = torch.randn(num_tokens, 2 * head_size, dtype=torch.bfloat16, device=device)
    cache = _make_cos_sin_cache(max_pos, rotary_dim, torch.bfloat16, device)
    axis_map = (
        _build_axis_map(
            mrope_section, rotary_dim, is_interleaved, is_interleaved_glm, cache
        )
        if use_axis_map
        else None
    )

    triton_mrope_fused(
        q,
        k,
        cache,
        positions,
        mrope_section,
        head_size,
        rotary_dim,
        is_interleaved,
        is_interleaved_glm,
        True,
        axis_map,
    )
    torch.cuda.synchronize()


@pytest.mark.parametrize(
    "head_size,rotary_dim,mrope_section,mrope_interleaved,mrope_interleaved_glm,is_neox_style,dtype",
    [
        (256, 64, [11, 11, 10], True, False, True, torch.bfloat16),
        (128, 128, [16, 24, 24], True, True, True, torch.float32),
        (128, 64, [8, 12, 12], True, True, True, torch.float32),
        (128, 128, [16, 24, 24], False, True, False, torch.float32),
        (128, 128, [16, 24, 24], False, True, False, torch.bfloat16),
        (128, 64, [16, 8, 8], False, True, True, torch.float32),
        (128, 128, [16, 24, 24], False, False, False, torch.float32),
    ],
)
def test_mrotary_embedding_cuda_matches_native(
    head_size: int,
    rotary_dim: int,
    mrope_section: list[int],
    mrope_interleaved: bool,
    mrope_interleaved_glm: bool,
    is_neox_style: bool,
    dtype: torch.dtype,
):
    """MRotaryEmbedding.forward_cuda matches forward_native across layouts."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    torch.manual_seed(7)
    device = torch.device("cuda")
    max_pos = 64
    rope = MRotaryEmbedding(
        head_size=head_size,
        rotary_dim=rotary_dim,
        max_position_embeddings=max_pos,
        base=10000,
        is_neox_style=is_neox_style,
        dtype=dtype,
        mrope_section=mrope_section,
        mrope_interleaved=mrope_interleaved,
        mrope_interleaved_glm=mrope_interleaved_glm,
    ).to(device)

    num_tokens = 16
    positions = torch.stack(
        [
            torch.full((num_tokens,), max_pos - 1, dtype=torch.int64, device=device),
            torch.arange(num_tokens, dtype=torch.int64, device=device),
            (max_pos - 1 - torch.arange(num_tokens, dtype=torch.int64, device=device)),
        ],
        dim=0,
    )
    q = torch.randn(num_tokens, 8 * head_size, dtype=dtype, device=device)
    k = torch.randn(num_tokens, 2 * head_size, dtype=dtype, device=device)

    q_cuda, k_cuda = rope.forward_cuda(positions, q.clone(), k.clone())
    q_ref, k_ref = rope.forward_native(positions, q.clone(), k.clone())
    torch.cuda.synchronize()

    tol = (
        dict(rtol=1e-5, atol=1e-5)
        if dtype == torch.float32
        else dict(rtol=1e-2, atol=2e-2)
    )
    torch.testing.assert_close(q_cuda, q_ref, **tol)
    torch.testing.assert_close(k_cuda, k_ref, **tol)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
