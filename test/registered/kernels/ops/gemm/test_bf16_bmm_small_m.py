"""Tests for few-row SM100 PDL BF16 batched GEMM (MLA W_UK / W_UV)."""

from __future__ import annotations

import sys

import pytest
import torch

from sglang.kernels.ops.attention.glm_loop_decode_prep import glm_loop_decode_prep
from sglang.kernels.ops.gemm.bf16_bmm_small_m import (
    bf16_bmm_small_m,
    bf16_bmm_small_m_mxfp8,
    bf16_bmm_small_m_with_decode_prep,
    can_use_bf16_bmm_small_m,
    can_use_bf16_bmm_small_m_mxfp8,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_requires_sm90 = pytest.mark.skipif(
    torch.version.cuda is None
    or getattr(torch.version, "hip", None) is not None
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] < 9,
    reason="bf16_bmm_small_m requires CUDA SM90+",
)


@_requires_sm90
@pytest.mark.parametrize(
    "h,k,n", [(8, 192, 512), (8, 512, 256), (16, 192, 512), (16, 512, 256)]
)
@pytest.mark.parametrize("m", [1, 2, 4, 8, 9, 12, 16])
def test_bf16_bmm_small_m_accuracy_and_determinism(h, k, n, m):
    g = torch.Generator(device="cuda").manual_seed(1000 + h + k + n + m)
    x = (torch.randn(m, h, k, device="cuda", generator=g) * 0.5).to(torch.bfloat16)
    w_t = (
        (torch.randn(h, n, k, device="cuda", generator=g) * 0.1)
        .to(torch.bfloat16)
        .contiguous()
    )
    w = w_t.transpose(1, 2)
    assert can_use_bf16_bmm_small_m(x, w)

    ref = torch.bmm(x.transpose(0, 1), w).transpose(0, 1)
    out = bf16_bmm_small_m(x, w)
    again = bf16_bmm_small_m(x, w)
    assert torch.equal(out, again)
    torch.testing.assert_close(out.float(), ref.float(), rtol=1e-2, atol=1e-2)


@_requires_sm90
def test_bf16_bmm_small_m_strided_out_and_graph_replay():
    m, h, k, n = 4, 8, 192, 512
    g = torch.Generator(device="cuda").manual_seed(42)
    x = (torch.randn(m, h, k, device="cuda", generator=g) * 0.5).to(torch.bfloat16)
    w = (
        (torch.randn(h, n, k, device="cuda", generator=g) * 0.1)
        .to(torch.bfloat16)
        .contiguous()
        .transpose(1, 2)
    )
    padded = torch.zeros(m, h, 576, dtype=torch.bfloat16, device="cuda")
    x_buf = x.clone()
    bf16_bmm_small_m(x_buf, w, out=padded[:, :h, :n])

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        bf16_bmm_small_m(x_buf, w, out=padded[:, :h, :n])

    x_new = (torch.randn(m, h, k, device="cuda", generator=g) * 0.5).to(torch.bfloat16)
    x_buf.copy_(x_new)
    graph.replay()

    ref = torch.bmm(x_new.transpose(0, 1), w).transpose(0, 1)
    torch.testing.assert_close(
        padded[:, :h, :n].float(), ref.float(), rtol=1e-2, atol=1e-2
    )
    assert torch.equal(
        padded[:, :h, n:], torch.zeros(m, h, 64, dtype=torch.bfloat16, device="cuda")
    )


class _DummyMRoPE:
    def __init__(self, device: torch.device):
        self.cos_sin_cache = torch.randn(4096, 64, dtype=torch.bfloat16, device=device)
        self.axis_map = torch.tensor([0, 1, 2] * 10 + [0, 1], dtype=torch.int32)
        self.is_neox_style = False
        self.rotary_dim = 64
        self.head_size = 64

    def _match_cos_sin_cache_dtype(self, x: torch.Tensor) -> None:
        pass


@_requires_sm90
@pytest.mark.parametrize("m", [1, 4, 8, 12, 16])
@pytest.mark.parametrize("h", [8, 16])
def test_bf16_bmm_small_m_with_decode_prep_bit_exact(m, h):
    device = torch.device("cuda")
    k, n = 192, 512
    g = torch.Generator(device=device).manual_seed(2026 + m * 31 + h)
    mrope = _DummyMRoPE(device)
    x = (torch.randn(m, h, k, device=device, generator=g) * 0.5).to(torch.bfloat16)
    w = (
        (torch.randn(h, n, k, device=device, generator=g) * 0.1)
        .to(torch.bfloat16)
        .contiguous()
        .transpose(1, 2)
    )
    k_nope = torch.randn(m, 512, dtype=torch.bfloat16, device=device, generator=g)
    k_rope = torch.randn(m, 64, dtype=torch.bfloat16, device=device, generator=g)
    q_rope = torch.randn(m, h, 64, dtype=torch.bfloat16, device=device, generator=g)
    loc = torch.arange(m, dtype=torch.int64, device=device) + 7
    pos = torch.randint(0, 1024, (3, m), dtype=torch.int64, device=device, generator=g)

    kv_ref = torch.zeros(64, 576, dtype=torch.float8_e4m3fn, device=device)
    q_out_ref = torch.empty_like(q_rope)
    bmm_ref = bf16_bmm_small_m(x, w)
    glm_loop_decode_prep(kv_ref, loc, k_nope, k_rope, q_rope, q_out_ref, mrope, pos)

    kv_got = torch.zeros_like(kv_ref)
    q_out_got = torch.empty_like(q_rope)
    bmm_got = bf16_bmm_small_m_with_decode_prep(
        x,
        w,
        kv_buffer=kv_got,
        loc=loc,
        k_nope=k_nope,
        k_rope=k_rope,
        q_rope=q_rope,
        q_out=q_out_got,
        rotary_emb=mrope,
        positions=pos,
    )
    torch.cuda.synchronize()
    assert torch.equal(bmm_got, bmm_ref)
    assert torch.equal(q_out_got, q_out_ref)
    assert torch.equal(kv_got.view(torch.uint8), kv_ref.view(torch.uint8))


@_requires_sm90
@pytest.mark.parametrize("h", [16, 32, 64])
@pytest.mark.parametrize("m", [1, 4, 8])
def test_bf16_bmm_small_m_mxfp8_bit_exact(m, h):
    from flashinfer import mxfp8_quantize

    device = torch.device("cuda")
    k, n = 512, 256
    g = torch.Generator(device=device).manual_seed(3030 + m * 37 + h)
    x = (torch.randn(m, h, k, device=device, generator=g) * 0.5).to(torch.bfloat16)
    w = (
        (torch.randn(h, n, k, device=device, generator=g) * 0.1)
        .to(torch.bfloat16)
        .contiguous()
        .transpose(1, 2)
    )
    assert can_use_bf16_bmm_small_m_mxfp8(x, w)

    bf16_ref = bf16_bmm_small_m(x, w, config=(8, 2, 2)).reshape(m, h * n)
    q_ref, sf_ref = mxfp8_quantize(bf16_ref, is_sf_swizzled_layout=True, alignment=32)
    q_got, sf_got = bf16_bmm_small_m_mxfp8(x, w)
    torch.cuda.synchronize()
    assert torch.equal(q_got.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(
        sf_got.view(torch.uint8).reshape(-1), sf_ref.view(torch.uint8).reshape(-1)
    )


def test_bf16_bmm_small_m_rejects_unaligned_weight_head_stride(monkeypatch):
    from sglang.kernels.ops.gemm import bf16_bmm_small_m as bmm_mod

    class _FakeCudaTensor:
        def __init__(self, shape, strides, data_ptr=0):
            self.shape = shape
            self._strides = strides
            self._data_ptr = data_ptr
            self.is_cuda = True
            self.device = torch.device("cuda:0")
            self.dtype = torch.bfloat16
            self.ndim = len(shape)

        def stride(self, dim):
            return self._strides[dim]

        def data_ptr(self):
            return self._data_ptr

    monkeypatch.setattr(bmm_mod, "is_cuda_sm_at_least", lambda major, device=None: True)
    x = _FakeCudaTensor((9, 8, 192), (8 * 192, 192, 1))
    w_aligned = _FakeCudaTensor((8, 192, 512), (98304, 1, 192))
    w_unaligned = _FakeCudaTensor((8, 192, 512), (98305, 1, 192))

    assert bmm_mod.can_use_bf16_bmm_small_m(x, w_aligned)
    assert not bmm_mod.can_use_bf16_bmm_small_m(x, w_unaligned)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
