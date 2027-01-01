# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Blackwell (SM100/SM103) FLUX.2 strided QKNorm+RoPE(+V) fusion."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.diffusion.rope import flux2_qknorm_rope_triton as fqr
from sglang.multimodal_gen.runtime.layers.layernorm import (
    RMSNorm,
    apply_qk_norm_with_optional_rope,
)
from sglang.multimodal_gen.runtime.models.dits import flux_2
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum


class _FakeArch:
    def __init__(self, major: int, minor: int) -> None:
        self.major = major
        self.minor = minor

    def is_sm(self, major: int, minor: int) -> bool:
        return (self.major, self.minor) == (major, minor)


def _fake_strided_qkv(tokens: int, heads: int, mlp_mult: int = 6):
    inner = heads * 128
    token_stride = (3 + mlp_mult) * inner

    def _view(offset: int):
        return SimpleNamespace(
            is_cuda=True,
            dtype=torch.bfloat16,
            device=torch.device("cuda", 0),
            ndim=4,
            shape=(1, tokens, heads, 128),
            numel=lambda: tokens * heads * 128,
            is_contiguous=lambda: False,
            stride=lambda dim=None: (
                (tokens * token_stride, token_stride, 128, 1)
                if dim is None
                else (tokens * token_stride, token_stride, 128, 1)[dim]
            ),
            data_ptr=lambda: 65536 + offset * 2,
            is_neg=lambda: False,
        )

    return _view(0), _view(inner), _view(2 * inner)


@pytest.mark.parametrize(
    ("arch", "tokens", "heads", "expected_paired"),
    [
        ((10, 0), 4608, 24, 8),
        ((10, 0), 16896, 48, 8),
        ((10, 0), 4608, 12, 4),
        ((10, 3), 4608, 24, 8),
        ((10, 0), 128, 24, 0),  # numel < 8192 * 128 stays off paired kernel
        ((10, 0), 4608, 6, 0),  # heads % 4 != 0
        ((9, 0), 4608, 24, 0),
        ((12, 0), 4608, 24, 0),
        ((8, 0), 4608, 24, 0),
    ],
)
def test_paired_rows_arch_and_shape_guards(arch, tokens, heads, expected_paired):
    q, k, _ = _fake_strided_qkv(tokens, heads)
    with patch.object(fqr, "current_arch", return_value=_FakeArch(*arch)):
        assert fqr._paired_rows(q, k) == expected_paired


def test_flux2_attn_prefers_dense_qkv_routing(monkeypatch):
    monkeypatch.setattr(flux_2, "get_world_size", lambda: 1)
    buf = torch.randn(1, 16, 3 * 4 * 128, dtype=torch.bfloat16)
    q, k, v = (t.unflatten(-1, (4, 128)) for t in buf.chunk(3, dim=-1))

    attn_dense = SimpleNamespace(
        backend=AttentionBackendEnum.DYNAMIC_CUDNN_SDPA,
        attn_impl=SimpleNamespace(prefers_dense_qkv=lambda *_a: True),
    )
    attn_cudnn = SimpleNamespace(
        backend=AttentionBackendEnum.DYNAMIC_CUDNN_SDPA,
        attn_impl=SimpleNamespace(prefers_dense_qkv=lambda *_a: False),
    )
    attn_fa = SimpleNamespace(
        backend=AttentionBackendEnum.FA,
        attn_impl=SimpleNamespace(prefers_dense_qkv=lambda *_a: True),
    )

    assert flux_2._flux2_attn_prefers_dense_qkv(attn_dense, q, k, v, tp_size=1) is True
    assert flux_2._flux2_attn_prefers_dense_qkv(attn_cudnn, q, k, v, tp_size=1) is False
    assert flux_2._flux2_attn_prefers_dense_qkv(attn_fa, q, k, v, tp_size=1) is False
    # Contiguous V needs no dense copy fusion.
    assert (
        flux_2._flux2_attn_prefers_dense_qkv(attn_dense, q, k, v.contiguous(), 1)
        is False
    )
    # SP > 1 (world_size != tp_size) keeps the non-QKV path.
    monkeypatch.setattr(flux_2, "get_world_size", lambda: 2)
    assert flux_2._flux2_attn_prefers_dense_qkv(attn_dense, q, k, v, tp_size=1) is False


@torch.no_grad()
@pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability() in ((10, 0), (10, 3))
    ),
    reason="Blackwell SM100/SM103 CUDA required",
)
@pytest.mark.parametrize(
    ("tokens", "heads"),
    [
        (4608, 24),
        (16896, 24),
        (4608, 12),
        (4608, 48),
    ],
)
def test_flux2_strided_qknorm_rope_and_qkv_bit_exact_blackwell(tokens, heads):
    device = torch.device("cuda")
    torch.manual_seed(17)
    inner = heads * 128
    buf = torch.randn(1, tokens, 9 * inner, dtype=torch.bfloat16, device=device)
    q, k, v = (
        t.unflatten(-1, (heads, 128)) for t in buf[..., : 3 * inner].chunk(3, -1)
    )
    qn = RMSNorm(128, eps=1e-6).to(device=device, dtype=torch.bfloat16)
    kn = RMSNorm(128, eps=1e-6).to(device=device, dtype=torch.bfloat16)
    qn.weight.data.normal_(1.0, 0.1)
    kn.weight.data.normal_(1.0, 0.1)
    angles = torch.randn(tokens, 64, dtype=torch.float32, device=device)
    cache = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).contiguous()

    assert fqr.can_use_flux2_strided_qknorm_rope(q, k, qn.weight, kn.weight, cache)
    assert fqr.can_use_flux2_strided_qknorm_rope_qkv(
        q, k, v, qn.weight, kn.weight, cache
    )

    q_ref, k_ref = apply_qk_norm_with_optional_rope(
        q=q,
        k=k,
        q_norm=qn,
        k_norm=kn,
        head_dim=128,
        cos_sin_cache=cache,
        is_neox=False,
        allow_inplace=True,
        allow_strided_qk=False,
    )
    v_ref = v.contiguous()

    q_qk, k_qk = fqr.flux2_strided_qknorm_rope(
        q, k, qn.weight, kn.weight, cache, qn.variance_epsilon
    )
    assert q_qk.is_contiguous() and k_qk.is_contiguous()
    assert torch.equal(q_qk.view(torch.int16), q_ref.view(torch.int16))
    assert torch.equal(k_qk.view(torch.int16), k_ref.view(torch.int16))

    q_qkv, k_qkv, v_qkv = fqr.flux2_strided_qknorm_rope_qkv(
        q, k, v, qn.weight, kn.weight, cache, qn.variance_epsilon
    )
    assert q_qkv.is_contiguous() and k_qkv.is_contiguous() and v_qkv.is_contiguous()
    assert torch.equal(q_qkv.view(torch.int16), q_ref.view(torch.int16))
    assert torch.equal(k_qkv.view(torch.int16), k_ref.view(torch.int16))
    assert torch.equal(v_qkv.view(torch.int16), v_ref.view(torch.int16))


@torch.no_grad()
@pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability() in ((10, 0), (10, 3))
    ),
    reason="Blackwell SM100/SM103 CUDA required",
)
def test_flux2_strided_qknorm_rope_cuda_graph_mutated_replay():
    device = torch.device("cuda")
    tokens, heads = 4608, 24
    inner = heads * 128
    buf = torch.randn(1, tokens, 9 * inner, dtype=torch.bfloat16, device=device)
    q, k, v = (
        t.unflatten(-1, (heads, 128)) for t in buf[..., : 3 * inner].chunk(3, -1)
    )
    qn = RMSNorm(128, eps=1e-6).to(device=device, dtype=torch.bfloat16)
    kn = RMSNorm(128, eps=1e-6).to(device=device, dtype=torch.bfloat16)
    angles = torch.randn(tokens, 64, dtype=torch.float32, device=device)
    cache = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).contiguous()

    # Warm up both gates before graph capture and prove Triton kernels verified.
    flux_2._FLUX2_STRIDED_QK_ROPE.verified_sigs.clear()
    flux_2._FLUX2_STRIDED_QKV_ROPE.verified_sigs.clear()
    _ = flux_2._flux2_single_qk_rope(q, k, qn, kn, 128, cache, None)
    _ = flux_2._flux2_single_qk_rope_qkv(q, k, v, qn, kn, 128, cache, None)
    assert len(flux_2._FLUX2_STRIDED_QK_ROPE.verified_sigs) == 1
    assert len(flux_2._FLUX2_STRIDED_QKV_ROPE.verified_sigs) == 1
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        qo_cg, ko_cg = flux_2._flux2_single_qk_rope(q, k, qn, kn, 128, cache, None)
        qov_cg, kov_cg, vov_cg = flux_2._flux2_single_qk_rope_qkv(
            q, k, v, qn, kn, 128, cache, None
        )
    torch.cuda.synchronize()

    buf.normal_()
    g.replay()
    torch.cuda.synchronize()

    q_ref, k_ref = apply_qk_norm_with_optional_rope(
        q=q,
        k=k,
        q_norm=qn,
        k_norm=kn,
        head_dim=128,
        cos_sin_cache=cache,
        is_neox=False,
        allow_inplace=True,
        allow_strided_qk=False,
    )
    assert torch.equal(qo_cg.view(torch.int16), q_ref.view(torch.int16))
    assert torch.equal(ko_cg.view(torch.int16), k_ref.view(torch.int16))
    assert torch.equal(qov_cg.view(torch.int16), q_ref.view(torch.int16))
    assert torch.equal(kov_cg.view(torch.int16), k_ref.view(torch.int16))
    assert torch.equal(vov_cg.view(torch.int16), v.contiguous().view(torch.int16))
