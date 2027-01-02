"""CUDA JIT parity, sentinel-slot, and CUDA-graph tests for FusedQKNorm."""

from __future__ import annotations

import functools

import pytest
import torch

from sglang.kernels.jit.utils.compile.parallel import parallel_compile
from sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store import (
    FusedQKNorm,
    _jit_qk_norm_rope_store_module,
)
from sglang.kernels.spec import KernelBackend
from sglang.srt.layers.rotary_embedding import RotaryEmbedding
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_DTYPES = (torch.bfloat16, torch.float16)
_HEAD_DIMS = (64, 128, 256)
_ROPE_MODES = ("none", "gptj", "neox")
_MAX_POS = 4096
_EPS = 1e-5


@pytest.fixture(scope="module", autouse=True)
def _build_all():
    parallel_compile(
        functools.partial(_jit_qk_norm_rope_store_module, dtype, head_dim)
        for dtype in _DTYPES
        for head_dim in _HEAD_DIMS
    )


def _cos_sin_cache(head_dim: int):
    inv_freq = 1.0 / (
        500000.0
        ** (torch.arange(0, head_dim, 2, device="cuda", dtype=torch.float32) / head_dim)
    )
    freqs = torch.outer(
        torch.arange(_MAX_POS, device="cuda", dtype=torch.float32), inv_freq
    )
    return torch.cat([freqs.cos(), freqs.sin()], dim=-1).contiguous()


def _assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    tol = 2e-2 if actual.dtype == torch.bfloat16 else 3e-3
    torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)


def _make_qkvg(
    num_tokens: int, num_q: int, num_kv: int, head_dim: int, dtype, padding=0
):
    width = (2 * num_q + 2 * num_kv) * head_dim
    return torch.randn(num_tokens, width + padding, device="cuda", dtype=dtype)[
        :, :width
    ]


def _rope_args(rope_mode: str, positions: torch.Tensor, head_dim: int):
    if rope_mode == "none":
        return (None, None), {}
    return (positions, _cos_sin_cache(head_dim)), {"is_neox_style": rope_mode == "neox"}


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("head_dim", _HEAD_DIMS)
@pytest.mark.parametrize("rope_mode", _ROPE_MODES)
@pytest.mark.parametrize("num_tokens", [0, 1, 17])
def test_jit_matches_native_no_store(dtype, head_dim, rope_mode, num_tokens):
    """No-store JIT matches forward_native across dtypes, head dims, RoPE modes, and empty batches."""
    torch.manual_seed(num_tokens + head_dim)
    num_q, num_kv = 32, 2
    op = FusedQKNorm(
        head_dim=head_dim, num_q_heads=num_q, num_kv_heads=num_kv, eps=_EPS
    )
    qkvg = _make_qkvg(num_tokens, num_q, num_kv, head_dim, dtype)
    gate_before = qkvg[:, (num_q + 2 * num_kv) * head_dim :].clone()
    positions = torch.randint(
        0, _MAX_POS, (num_tokens,), device="cuda", dtype=torch.int64
    )
    args, kwargs = _rope_args(rope_mode, positions, head_dim)

    assert op.backend_eligible(KernelBackend.JIT, qkvg, *args, **kwargs)
    q, k = op(qkvg, *args, **kwargs, backend=KernelBackend.JIT)
    assert q.shape == (num_tokens, num_q * head_dim)
    assert k is not None and k.shape == (num_tokens, num_kv * head_dim)
    if num_tokens > 0:
        ref_q, ref_k = op.forward_native(qkvg, *args, **kwargs)
        _assert_close(q, ref_q)
        _assert_close(k, ref_k)
    assert torch.equal(qkvg[:, (num_q + 2 * num_kv) * head_dim :], gate_before)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("head_dim", _HEAD_DIMS)
@pytest.mark.parametrize("rope_mode", _ROPE_MODES)
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_jit_kv_store_sentinels_and_rotary_parity(
    dtype, head_dim, rope_mode, idx_dtype
):
    """Fused KV store preserves slot 0 / -1 skip sentinels, matches Triton & RotaryEmbedding, and leaves gate intact."""
    torch.manual_seed(head_dim)
    num_tokens, num_q, num_kv, num_slots = 19, 32, 2, 128
    op = FusedQKNorm(
        head_dim=head_dim, num_q_heads=num_q, num_kv_heads=num_kv, eps=_EPS
    )
    qkvg = _make_qkvg(num_tokens, num_q, num_kv, head_dim, dtype)
    gate_before = qkvg[:, (num_q + 2 * num_kv) * head_dim :].clone()
    positions = torch.randint(
        0, _MAX_POS, (num_tokens,), device="cuda", dtype=idx_dtype
    )
    if rope_mode == "none":
        args, kwargs = (None, None), {}
    else:
        rotary = RotaryEmbedding(
            head_size=head_dim,
            rotary_dim=head_dim,
            max_position_embeddings=_MAX_POS,
            base=500000,
            is_neox_style=rope_mode == "neox",
            dtype=dtype,
        ).to("cuda")
        args, kwargs = (
            (positions, rotary.cos_sin_cache),
            {"is_neox_style": rope_mode == "neox"},
        )

    raw_slots = torch.randperm(num_slots - 1, device="cuda")[:num_tokens] + 1
    raw_slots[0], raw_slots[5], raw_slots[-1] = 0, -1, -1
    cache_loc = torch.cat([raw_slots, torch.tensor([0, -1], device="cuda")]).to(
        idx_dtype
    )

    base_k = torch.randn(num_slots, num_kv * head_dim, device="cuda", dtype=dtype)
    base_v = torch.randn(num_slots, num_kv * head_dim, device="cuda", dtype=dtype)
    ref_k, ref_v = base_k.clone(), base_v.clone()
    jit_k, jit_v = base_k.clone(), base_v.clone()
    tri_k, tri_v = base_k.clone(), base_v.clone()

    ref_q, ref_k_out = op.forward_native(
        qkvg, *args, kv_store=(ref_k, ref_v, cache_loc), **kwargs
    )
    q_jit, k_jit = op(
        qkvg,
        *args,
        kv_store=(jit_k, jit_v, cache_loc),
        **kwargs,
        backend=KernelBackend.JIT,
    )
    q_tri, k_tri = op(
        qkvg,
        *args,
        kv_store=(tri_k, tri_v, cache_loc),
        **kwargs,
        backend=KernelBackend.TRITON,
    )

    for q_out, k_out, kc, vc in (
        (q_jit, k_jit, jit_k, jit_v),
        (q_tri, k_tri, tri_k, tri_v),
    ):
        _assert_close(q_out, ref_q)
        _assert_close(k_out, ref_k_out)
        _assert_close(kc, ref_k)
        _assert_close(vc, ref_v)
        assert torch.equal(kc[0], base_k[0]) and torch.equal(vc[0], base_v[0])
    assert torch.equal(qkvg[:, (num_q + 2 * num_kv) * head_dim :], gate_before)


@pytest.mark.parametrize("rope_mode", _ROPE_MODES)
@pytest.mark.parametrize("padding", [0, 16])
def test_jit_cuda_graph_capture_and_replay(rope_mode, padding):
    """Captured graph reads mutated QKVG, positions, and sentinel cache slots on replay."""
    torch.manual_seed(7)
    num_tokens, num_q, num_kv, head_dim, num_slots = 16, 32, 2, 128, 64
    op = FusedQKNorm(
        head_dim=head_dim, num_q_heads=num_q, num_kv_heads=num_kv, eps=_EPS
    )
    cos_sin = _cos_sin_cache(head_dim)
    qkvg = _make_qkvg(num_tokens, num_q, num_kv, head_dim, torch.bfloat16, padding)
    positions = torch.randint(
        0, _MAX_POS, (num_tokens,), device="cuda", dtype=torch.int32
    )
    cache_loc = torch.arange(1, num_tokens + 1, device="cuda", dtype=torch.int32)
    kv_width = num_kv * head_dim
    k_storage = torch.zeros(
        num_slots, kv_width + padding, device="cuda", dtype=torch.bfloat16
    )
    v_storage = torch.zeros_like(k_storage)
    k_cache, v_cache = k_storage[:, :kv_width], v_storage[:, :kv_width]
    args = (positions, cos_sin) if rope_mode != "none" else (None, None)
    kwargs = {"is_neox_style": rope_mode == "neox"} if rope_mode != "none" else {}

    op(
        qkvg,
        *args,
        kv_store=(k_cache, v_cache, cache_loc),
        **kwargs,
        backend=KernelBackend.JIT,
    )
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        q_graph, k_graph = op(
            qkvg,
            *args,
            kv_store=(k_cache, v_cache, cache_loc),
            **kwargs,
            backend=KernelBackend.JIT,
        )

    new_loc = torch.arange(20, 20 + num_tokens, device="cuda", dtype=torch.int32)
    new_loc[0], new_loc[1] = 0, -1
    k_cache.zero_()
    v_cache.zero_()
    ref_k, ref_v = k_cache.clone(), v_cache.clone()
    qkvg.copy_(_make_qkvg(num_tokens, num_q, num_kv, head_dim, torch.bfloat16))
    positions.copy_(
        torch.randint(0, _MAX_POS, (num_tokens,), device="cuda", dtype=torch.int32)
    )
    cache_loc.copy_(new_loc)
    graph.replay()
    torch.cuda.synchronize()

    ref_q, ref_k_out = op.forward_native(
        qkvg, *args, kv_store=(ref_k, ref_v, new_loc), **kwargs
    )
    _assert_close(q_graph, ref_q)
    _assert_close(k_graph, ref_k_out)
    _assert_close(k_cache, ref_k)
    _assert_close(v_cache, ref_v)
    assert torch.equal(k_cache[0], torch.zeros_like(k_cache[0]))
    for storage in (k_storage, v_storage):
        assert torch.count_nonzero(storage[:, kv_width:]) == 0


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
