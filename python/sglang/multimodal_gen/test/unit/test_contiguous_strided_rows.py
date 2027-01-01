# SPDX-License-Identifier: Apache-2.0
"""Unit and CUDA tests for bit-exact Triton strided-row contiguous copy."""

from __future__ import annotations

import pytest
import torch

from sglang.kernels.ops.diffusion.layout import head_group_copy_triton as mod


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "shape",
    [
        (512, 3840),
        (1, 512, 3840),
        (2, 300, 3072),
        (1, 300, 192),  # non-power-of-2 width
    ],
)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_contiguous_strided_rows_bit_exact(dtype, shape):
    packed_shape = (*shape[:-1], shape[-1] * 3)
    packed = torch.randn(packed_shape, device="cuda", dtype=dtype)
    q, k, v = packed.chunk(3, dim=-1)
    for t in (q, k, v):
        assert not t.is_contiguous()
        out = mod.contiguous_strided_rows(t)
        assert out.is_contiguous()
        assert torch.equal(out, t.contiguous())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_contiguous_strided_rows_already_contiguous_is_zero_copy():
    x = torch.randn(1, 512, 3840, device="cuda", dtype=torch.bfloat16)
    out = mod.contiguous_strided_rows(x)
    assert out is x


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_contiguous_strided_rows_falls_back_cleanly(monkeypatch):
    packed = torch.randn(1, 512, 3 * 3840, device="cuda", dtype=torch.bfloat16)
    v = packed[..., 2 * 3840 :]

    # Autograd enabled -> falls back to PyTorch .contiguous() preserving grad_fn
    packed_req = packed.clone().requires_grad_(True)
    v_req = packed_req[..., 2 * 3840 :]
    out_req = mod.contiguous_strided_rows(v_req)
    assert out_req.requires_grad
    assert torch.equal(out_req.detach(), v_req.detach().contiguous())

    # Cold stream capture -> falls back instead of JIT-compiling inside capture
    called = {"count": 0}
    orig_copy = mod.copy_head_groups

    def spy_copy(src, dst):
        called["count"] += 1
        return orig_copy(src, dst)

    with torch.no_grad():
        monkeypatch.setattr(mod, "copy_head_groups", spy_copy)
        monkeypatch.setattr(mod, "_WARMED_COPY_KEYS", set())
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        out_cold = mod.contiguous_strided_rows(v)
        assert called["count"] == 0
        assert torch.equal(out_cold, v.contiguous())

        # ROCm -> falls back
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        monkeypatch.setattr(torch.version, "hip", "6.3")
        out_hip = mod.contiguous_strided_rows(v)
        assert called["count"] == 0
        assert torch.equal(out_hip, v.contiguous())
        monkeypatch.setattr(torch.version, "hip", None)

        # Small rows (<256) -> falls back
        out_small = mod.contiguous_strided_rows(packed[:, :32, 2 * 3840 :])
        assert called["count"] == 0
        assert torch.equal(out_small, packed[:, :32, 2 * 3840 :].contiguous())

        # CPU tensor -> falls back
        v_cpu = packed.cpu()[..., 2 * 3840 :]
        out_cpu = mod.contiguous_strided_rows(v_cpu)
        assert called["count"] == 0
        assert torch.equal(out_cpu, v_cpu.contiguous())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_contiguous_strided_rows_cuda_graph_mutated_replay():
    if torch.version.hip is not None:
        pytest.skip("CUDA-only Triton fast path")
    # Warm up eagerly once so _WARMED_COPY_KEYS covers this width/dtype
    warm = torch.randn(1, 512, 3 * 3840, device="cuda", dtype=torch.bfloat16)
    _ = mod.contiguous_strided_rows(warm[..., 2 * 3840 :])
    torch.cuda.synchronize()

    # Capture a different sequence length inside CUDAGraph
    packed = torch.randn(1, 1024, 3 * 3840, device="cuda", dtype=torch.bfloat16)
    v = packed[..., 2 * 3840 :]
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_g = mod.contiguous_strided_rows(v)
    packed.normal_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_g, v.contiguous())
