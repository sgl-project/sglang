# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the SM120 cuDNN Frontend DSL dense attention fast path."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from sglang.multimodal_gen.runtime.layers.attention.backends import (
    cudnn_sm120_dsl as sm120_dsl,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.sdpa import (
    CudnnSDPAImpl,
    DynamicCudnnSDPAImpl,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context

_IS_SM120 = (
    torch.cuda.is_available()
    and torch.version.hip is None
    and torch.cuda.get_device_capability()[0] == 12
)
_NEED_SM120 = pytest.mark.skipif(not _IS_SM120, reason="requires SM120 CUDA device")


def test_sm120_cudnn_dsl_guards_and_fallbacks(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA device")
    device = torch.device("cuda:0")
    q = torch.randn((1, 1024, 16, 128), device=device, dtype=torch.bfloat16)
    k = torch.randn((1, 1024, 16, 128), device=device, dtype=torch.bfloat16)
    v = torch.randn((1, 1024, 16, 128), device=device, dtype=torch.bfloat16)

    # Short sequences below _MIN_SEQ_LEN (e.g. text cross-attention Sk=512) stay on PT cuDNN.
    k_short = torch.randn((1, 512, 16, 128), device=device, dtype=torch.bfloat16)
    v_short = torch.randn((1, 512, 16, 128), device=device, dtype=torch.bfloat16)
    assert sm120_dsl.try_sm120_cudnn_dsl_attention(q, k_short, v_short) is None

    # Unsupported head dims / dtypes / uneven GQA must return None.
    q96 = torch.randn((1, 1024, 16, 96), device=device, dtype=torch.bfloat16)
    assert sm120_dsl.try_sm120_cudnn_dsl_attention(q96, q96, q96) is None
    q32 = q.float()
    assert sm120_dsl.try_sm120_cudnn_dsl_attention(q32, q32, q32) is None
    k_uneven = torch.randn((1, 1024, 5, 128), device=device, dtype=torch.bfloat16)
    assert sm120_dsl.try_sm120_cudnn_dsl_attention(q, k_uneven, k_uneven) is None

    # Non-SM120 device capability must never dispatch.
    sm120_dsl._is_sm120.cache_clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (9, 0))
    try:
        assert not sm120_dsl.sm120_cudnn_dsl_available(device)
        assert sm120_dsl.try_sm120_cudnn_dsl_attention(q, k, v) is None
    finally:
        sm120_dsl._is_sm120.cache_clear()


@_NEED_SM120
@pytest.mark.parametrize(
    ("batch", "sq", "sk", "hq", "hkv", "head_dim", "dtype"),
    [
        (1, 1024, 1024, 24, 24, 128, torch.bfloat16),
        (1, 2048, 1536, 24, 24, 128, torch.bfloat16),
        (2, 1024, 1024, 16, 16, 128, torch.bfloat16),
        (1, 1024, 1024, 32, 8, 128, torch.bfloat16),
        (1, 1024, 1024, 16, 16, 64, torch.bfloat16),
        (1, 1024, 1024, 16, 16, 128, torch.float16),
        (1, 1024, 1024, 18, 18, 256, torch.bfloat16),
    ],
)
def test_sm120_cudnn_dsl_fp32_oracle_and_forward_into(
    batch: int,
    sq: int,
    sk: int,
    hq: int,
    hkv: int,
    head_dim: int,
    dtype: torch.dtype,
):
    if not sm120_dsl.sm120_cudnn_dsl_available(torch.device("cuda:0")):
        pytest.skip("requires nvidia-cudnn-frontend on SM120")

    gen = torch.Generator(device="cuda").manual_seed(777 + sq + sk + hq + head_dim)
    q = torch.randn(
        (batch, sq, hq, head_dim), device="cuda", dtype=dtype, generator=gen
    )
    k = torch.randn(
        (batch, sk, hkv, head_dim), device="cuda", dtype=dtype, generator=gen
    )
    v = torch.randn(
        (batch, sk, hkv, head_dim), device="cuda", dtype=dtype, generator=gen
    )
    scale = 1.0 / math.sqrt(head_dim)

    out = sm120_dsl.try_sm120_cudnn_dsl_attention(q, k, v, softmax_scale=scale)
    assert out is not None
    assert out.shape == q.shape and out.dtype == dtype

    out_into = torch.empty_like(q)
    assert sm120_dsl.try_sm120_cudnn_dsl_attention_into(
        q, k, v, out_into, softmax_scale=scale
    )
    assert torch.equal(out, out_into)

    kw = {"scale": scale}
    if hq != hkv:
        kw["enable_gqa"] = True
    ref_backend = (
        SDPBackend.FLASH_ATTENTION if head_dim > 128 else SDPBackend.CUDNN_ATTENTION
    )
    with sdpa_kernel(ref_backend):
        ref_pt = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), **kw
        ).transpose(1, 2)

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with sdpa_kernel(SDPBackend.MATH):
            ref32 = F.scaled_dot_product_attention(
                q[:, :128].transpose(1, 2).float(),
                k.transpose(1, 2).float(),
                v.transpose(1, 2).float(),
                **kw,
            ).transpose(1, 2)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    rms_pt = (ref_pt[:, :128].float() - ref32).pow(2).mean().sqrt().item()
    rms_dsl = (out[:, :128].float() - ref32).pow(2).mean().sqrt().item()
    assert rms_dsl <= rms_pt * 1.15 + 1e-5
    assert (out.float() - ref_pt.float()).abs().max().item() < 1e-2


@_NEED_SM120
def test_sm120_cudnn_dsl_strided_packed_qkv_and_exact_quality_gate():
    if not sm120_dsl.sm120_cudnn_dsl_available(torch.device("cuda:0")):
        pytest.skip("requires nvidia-cudnn-frontend on SM120")

    gen = torch.Generator(device="cuda").manual_seed(2026)
    qkv = torch.randn(
        (1, 1024, 3, 24, 128), device="cuda", dtype=torch.bfloat16, generator=gen
    )
    q, k, v = qkv.unbind(2)
    assert not q.is_contiguous()
    scale = 1.0 / math.sqrt(128)

    impl = CudnnSDPAImpl(num_heads=24, head_size=128, causal=False, softmax_scale=scale)
    with set_forward_context(0, None, quality="lossless"):
        out_dsl = impl.forward(q, k, v, None)
    with set_forward_context(0, None, quality="exact"):
        out_exact = impl.forward(q, k, v, None)
    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
        ref_pt = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=scale
        ).transpose(1, 2)

    # quality="exact" must stay bit-identical to PyTorch SDPBackend.CUDNN_ATTENTION.
    assert torch.equal(out_exact, ref_pt)
    assert (out_dsl.float() - ref_pt.float()).abs().max().item() < 1e-2


@_NEED_SM120
def test_sm120_cudnn_dsl_cuda_graph_non_default_stream_and_varlen():
    if not sm120_dsl.sm120_cudnn_dsl_available(torch.device("cuda:0")):
        pytest.skip("requires nvidia-cudnn-frontend on SM120")

    scale = 1.0 / math.sqrt(128)
    q = torch.randn((1, 1024, 24, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((1, 1024, 24, 128), device="cuda", dtype=torch.bfloat16)
    v = torch.randn((1, 1024, 24, 128), device="cuda", dtype=torch.bfloat16)

    # Warm outside capture on a non-default stream.
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        warm = sm120_dsl.try_sm120_cudnn_dsl_attention(q, k, v, softmax_scale=scale)
    stream.synchronize()
    assert warm is not None

    # Capture + dynamic replay with fresh inputs.
    sq, sk, sv = q.clone(), k.clone(), v.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_out = sm120_dsl.try_sm120_cudnn_dsl_attention(sq, sk, sv, softmax_scale=scale)
    assert g_out is not None

    nq, nk, nv = torch.randn_like(q), torch.randn_like(k), torch.randn_like(v)
    sq.copy_(nq)
    sk.copy_(nk)
    sv.copy_(nv)
    g.replay()
    eager = sm120_dsl.try_sm120_cudnn_dsl_attention(nq, nk, nv, softmax_scale=scale)
    torch.cuda.synchronize()
    assert eager is not None
    assert torch.equal(g_out, eager)

    # Cold uncached shape during capture must safely return None.
    sm120_dsl._GRAPH_CACHE.clear()
    cq = torch.randn((1, 1152, 24, 128), device="cuda", dtype=torch.bfloat16)
    g_cold = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_cold):
        cold_out = sm120_dsl.try_sm120_cudnn_dsl_attention(
            cq, cq, cq, softmax_scale=scale
        )
    assert cold_out is None

    # DynamicCudnnSDPAImpl.forward_varlen exercises in-place forward_into on unequal segments.
    dyn = DynamicCudnnSDPAImpl(
        num_heads=24, head_size=128, causal=False, softmax_scale=scale
    )
    q_var = torch.randn((2176, 24, 128), device="cuda", dtype=torch.bfloat16)
    k_var = torch.randn((2176, 24, 128), device="cuda", dtype=torch.bfloat16)
    v_var = torch.randn((2176, 24, 128), device="cuda", dtype=torch.bfloat16)
    cu = torch.tensor([0, 1024, 2176], device="cuda", dtype=torch.int32)
    with set_forward_context(0, None, quality="lossless"):
        out_var = dyn.forward_varlen(
            q_var,
            k_var,
            v_var,
            cu_seqlens=cu,
            max_seqlen=1152,
            cu_seqlens_host=(0, 1024, 2176),
        )
    with set_forward_context(0, None, quality="exact"):
        ref_var = dyn.forward_varlen(
            q_var,
            k_var,
            v_var,
            cu_seqlens=cu,
            max_seqlen=1152,
            cu_seqlens_host=(0, 1024, 2176),
        )
    assert out_var.shape == q_var.shape
    assert (out_var.float() - ref_var.float()).abs().max().item() < 1e-2


@_NEED_SM120
def test_sm120_cudnn_dsl_d256_varlen_with_short_tail_does_not_poison_cudnn():
    if not sm120_dsl.sm120_cudnn_dsl_available(torch.device("cuda:0")):
        pytest.skip("requires nvidia-cudnn-frontend on SM120")

    scale = 1.0 / math.sqrt(256)
    dyn = DynamicCudnnSDPAImpl(
        num_heads=18, head_size=256, causal=False, softmax_scale=scale
    )
    # Segment 0 (512 tokens) hits SM120 cuDNN DSL; short tail (40 tokens) stays on FA2.
    q_var = torch.randn((552, 18, 256), device="cuda", dtype=torch.bfloat16)
    k_var = torch.randn((552, 18, 256), device="cuda", dtype=torch.bfloat16)
    v_var = torch.randn((552, 18, 256), device="cuda", dtype=torch.bfloat16)
    cu = torch.tensor([0, 512, 552], device="cuda", dtype=torch.int32)
    with set_forward_context(0, None, quality="lossless"):
        out_var = dyn.forward_varlen(
            q_var,
            k_var,
            v_var,
            cu_seqlens=cu,
            max_seqlen=512,
            cu_seqlens_host=(0, 512, 552),
        )
    assert not dyn._cudnn_failed
    with set_forward_context(0, None, quality="exact"):
        ref_var = dyn.forward_varlen(
            q_var,
            k_var,
            v_var,
            cu_seqlens=cu,
            max_seqlen=512,
            cu_seqlens_host=(0, 512, 552),
        )
    assert not dyn._cudnn_failed
    assert (out_var.float() - ref_var.float()).abs().max().item() < 1e-2


@_NEED_SM120
def test_sm120_cudnn_dsl_no_refcycle_leak_when_gc_disabled():
    if not sm120_dsl.sm120_cudnn_dsl_available(torch.device("cuda:0")):
        pytest.skip("requires nvidia-cudnn-frontend on SM120")

    import gc

    sm120_dsl._GRAPH_CACHE.clear()
    torch.cuda.synchronize()
    gc.collect()
    base_alloc = torch.cuda.memory_allocated()
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        q = torch.randn((1, 512, 18, 256), device="cuda", dtype=torch.bfloat16)
        k = torch.randn((1, 512, 18, 256), device="cuda", dtype=torch.bfloat16)
        v = torch.randn((1, 512, 18, 256), device="cuda", dtype=torch.bfloat16)
        out = torch.empty_like(q)
        assert sm120_dsl.try_sm120_cudnn_dsl_attention_into(
            q, k, v, out, softmax_scale=1.0 / math.sqrt(256)
        )
        del q, k, v, out
        torch.cuda.synchronize()
        after_alloc = torch.cuda.memory_allocated()
    finally:
        if was_enabled:
            gc.enable()
    # Allow <=1 MiB for any reusable workspace tensor; operands (~18 MiB) must be freed.
    assert after_alloc - base_alloc < 1 * 1024 * 1024
