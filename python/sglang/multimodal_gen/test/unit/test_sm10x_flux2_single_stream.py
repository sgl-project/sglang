# SPDX-License-Identifier: Apache-2.0
"""Unit and SM100 CUDA tests for FLUX.2 single-stream split SwiGLU + addmm path."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.diffusion.gemm import sm10x_flux2_single_stream as mod


class _FakeLinear(nn.Module):
    def __init__(
        self,
        weight: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        gather_output: bool = False,
        input_is_parallel: bool = True,
        tp_size: int = 1,
        reduce_results: bool = True,
    ):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.bias = bias
        self.gather_output = gather_output
        self.input_is_parallel = input_is_parallel
        self.tp_size = tp_size
        self.reduce_results = reduce_results
        self.quant_config = None
        self.quant_method = None


class _FakeAct(nn.Module):
    def forward(self, x):
        half = x.shape[-1] // 2
        return F.silu(x[..., :half]) * x[..., half:]


def _make_cuda_fixture(
    seq_len: int = 1024, dim: int = 1024, mlp_dim: int = 1024, dtype=torch.bfloat16
):
    device = torch.device("cuda")
    x = torch.randn(1, seq_len, dim, device=device, dtype=dtype)
    w_in = torch.randn(3 * dim + 2 * mlp_dim, dim, device=device, dtype=dtype) * 0.02
    w_out = torch.randn(dim, dim + mlp_dim, device=device, dtype=dtype) * 0.02
    proj_in = _FakeLinear(w_in, gather_output=False)
    proj_out = _FakeLinear(w_out, input_is_parallel=True, tp_size=1)
    act = _FakeAct()
    return x, proj_in, proj_out, act


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_arch_and_rocm_guards(monkeypatch):
    x, proj_in, proj_out, act = _make_cuda_fixture()
    monkeypatch.setattr(mod, "_ARCH_OK_CACHE", {})
    monkeypatch.setattr(mod, "_load_quack_swiglu", lambda: (object(), object()))
    for cap, expected in [
        ((9, 0), False),
        ((12, 0), False),
        ((10, 0), True),
        ((10, 3), True),
    ]:
        mod._ARCH_OK_CACHE.clear()
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: cap)
        monkeypatch.setattr(torch.version, "hip", None)
        assert (
            mod.can_use_sm10x_flux2_single_stream(
                proj_in, proj_out, act, x, attn_dim=1024, mlp_dim=1024
            )
            is expected
        )
    mod._ARCH_OK_CACHE.clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (10, 0))
    monkeypatch.setattr(torch.version, "hip", "6.3")
    assert not mod.can_use_sm10x_flux2_single_stream(
        proj_in, proj_out, act, x, attn_dim=1024, mlp_dim=1024
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_module_and_shape_guards(monkeypatch):
    x, proj_in, proj_out, act = _make_cuda_fixture()
    monkeypatch.setattr(mod, "_is_sm10x_cuda_device", lambda _d: True)
    monkeypatch.setattr(mod, "_load_quack_swiglu", lambda: (object(), object()))
    assert mod.can_use_sm10x_flux2_single_stream(
        proj_in, proj_out, act, x, attn_dim=1024, mlp_dim=1024
    )

    # Small M rejected
    assert not mod.can_use_sm10x_flux2_single_stream(
        proj_in, proj_out, act, x[:, :256, :].contiguous(), attn_dim=1024, mlp_dim=1024
    )
    # Bias rejected
    proj_in.bias = torch.zeros(3 * 1024 + 2 * 1024, device="cuda", dtype=torch.bfloat16)
    assert not mod.can_use_sm10x_flux2_single_stream(
        proj_in, proj_out, act, x, attn_dim=1024, mlp_dim=1024
    )
    proj_in.bias = None

    # LoRA rejected
    proj_out.lora_A = object()
    assert not mod.can_use_sm10x_flux2_single_stream(
        proj_in, proj_out, act, x, attn_dim=1024, mlp_dim=1024
    )
    del proj_out.lora_A

    # Quantization rejected
    proj_in.quant_method = SimpleNamespace()
    assert not mod.can_use_sm10x_flux2_single_stream(
        proj_in, proj_out, act, x, attn_dim=1024, mlp_dim=1024
    )
    proj_in.quant_method = None

    # TP>1 with reduce_results rejected
    proj_out.tp_size = 2
    proj_out.reduce_results = True
    assert not mod.can_use_sm10x_flux2_single_stream(
        proj_in, proj_out, act, x, attn_dim=1024, mlp_dim=1024
    )
    proj_out.tp_size = 1

    # Forward hook rejected on proj_in, proj_out, and act
    for target in (proj_in, proj_out, act):
        h = target.register_forward_hook(lambda _m, _i, o: o)
        try:
            assert not mod.can_use_sm10x_flux2_single_stream(
                proj_in, proj_out, act, x, attn_dim=1024, mlp_dim=1024
            )
        finally:
            h.remove()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_cold_capture_and_error_latch_guards(monkeypatch):
    x, proj_in, proj_out, act = _make_cuda_fixture()
    monkeypatch.setattr(mod, "_is_sm10x_cuda_device", lambda _d: True)
    monkeypatch.setattr(mod, "_WARMED_KEYS", set())

    # Cold stream capture declines before warmup
    monkeypatch.setattr(mod, "_load_quack_swiglu", lambda: (object(), object()))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert not mod.can_use_sm10x_flux2_single_stream(
        proj_in, proj_out, act, x, attn_dim=1024, mlp_dim=1024
    )
    mod._WARMED_KEYS.add(
        (0 if x.device.index is None else int(x.device.index), x.dtype)
    )
    assert mod.can_use_sm10x_flux2_single_stream(
        proj_in, proj_out, act, x, attn_dim=1024, mlp_dim=1024
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    # Transient OOM does NOT latch permanent failure
    def raise_oom(*_a, **_kw):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(mod, "_load_quack_swiglu", lambda: (raise_oom, object()))
    assert (
        mod.try_sm10x_flux2_single_stream_in(
            proj_in, proj_out, act, x, attn_dim=1024, mlp_dim=1024
        )
        is None
    )
    assert not getattr(proj_in, "_sgl_sm10x_single_stream_failed", False)

    # Deterministic RuntimeError latches permanent failure on that module
    def raise_det(*_a, **_kw):
        raise RuntimeError("unsupported layout")

    monkeypatch.setattr(mod, "_load_quack_swiglu", lambda: (raise_det, object()))
    assert (
        mod.try_sm10x_flux2_single_stream_in(
            proj_in, proj_out, act, x, attn_dim=1024, mlp_dim=1024
        )
        is None
    )
    assert getattr(proj_in, "_sgl_sm10x_single_stream_failed", False)
    assert not mod.can_use_sm10x_flux2_single_stream(
        proj_in, proj_out, act, x, attn_dim=1024, mlp_dim=1024
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_sm100_live_fp64_oracle_and_mutated_cuda_graph_replay():
    if torch.version.hip is not None or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("Requires Blackwell SM100/SM103 CUDA GPU")
    if mod._load_quack_swiglu() is None:
        pytest.skip("quack not installed")

    torch.manual_seed(0)
    seq_len, dim, mlp_dim = 1024, 3072, 9216
    x, proj_in, proj_out, act = _make_cuda_fixture(
        seq_len=seq_len, dim=dim, mlp_dim=mlp_dim
    )
    attn_out = torch.randn(1, seq_len, dim, device="cuda", dtype=torch.bfloat16)

    # Eager warmup + correctness vs FP64 oracle and unfused BF16 reference
    res = mod.try_sm10x_flux2_single_stream_in(
        proj_in, proj_out, act, x, attn_dim=dim, mlp_dim=mlp_dim
    )
    assert res is not None
    qkv_fused, mlp_post = res
    y_fused = mod.sm10x_flux2_single_stream_out(
        proj_out, attn_out, mlp_post, attn_dim=dim
    )

    h_ref = F.linear(x, proj_in.weight)
    qkv_ref, mlp_ref = torch.split(h_ref, [3 * dim, 2 * mlp_dim], dim=-1)
    mlp_act_ref = act(mlp_ref)
    y_ref = F.linear(torch.cat([attn_out, mlp_act_ref], dim=-1), proj_out.weight)

    # FP64 oracle on first 64 tokens
    n = 64
    x64 = x[0, :n].double()
    w_mlp = proj_in.weight[3 * dim :]
    mlp64 = F.silu(x64 @ w_mlp[:mlp_dim].double().t()) * (
        x64 @ w_mlp[mlp_dim:].double().t()
    )
    ora64 = (
        attn_out[0, :n].double() @ proj_out.weight[:, :dim].double().t()
        + mlp64 @ proj_out.weight[:, dim:].double().t()
    )
    rms_ref = (y_ref[0, :n].double() - ora64).pow(2).mean().sqrt().item()
    rms_fused = (y_fused[0, :n].double() - ora64).pow(2).mean().sqrt().item()
    assert rms_fused < rms_ref, f"expected fused RMS {rms_fused} < ref RMS {rms_ref}"
    assert (qkv_fused.float() - qkv_ref.float()).abs().max().item() <= 0.125

    # Cross-shape CUDA Graph capture + mutated replay parity
    x2 = torch.randn(1, 2048, dim, device="cuda", dtype=torch.bfloat16)
    ao2 = torch.randn(1, 2048, dim, device="cuda", dtype=torch.bfloat16)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        r2 = mod.try_sm10x_flux2_single_stream_in(
            proj_in, proj_out, act, x2, attn_dim=dim, mlp_dim=mlp_dim
        )
        assert r2 is not None
        qkv_g, mlp_g = r2
        y_g = mod.sm10x_flux2_single_stream_out(proj_out, ao2, mlp_g, attn_dim=dim)
    x2.normal_()
    ao2.normal_()
    g.replay()
    torch.cuda.synchronize()

    r2_eager = mod.try_sm10x_flux2_single_stream_in(
        proj_in, proj_out, act, x2, attn_dim=dim, mlp_dim=mlp_dim
    )
    assert r2_eager is not None
    qkv_e, mlp_e = r2_eager
    y_e = mod.sm10x_flux2_single_stream_out(proj_out, ao2, mlp_e, attn_dim=dim)
    assert torch.equal(qkv_g, qkv_e)
    assert torch.equal(y_g, y_e)
