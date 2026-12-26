# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Hopper SM90 per-shape FP8 GEMM backend dispatch."""

from __future__ import annotations

import pytest
import torch

from sglang.multimodal_gen.runtime.layers.quantization import fp8_sm90_dispatch as mod

_IS_SM90 = (
    torch.cuda.is_available()
    and torch.version.hip is None
    and torch.cuda.get_device_capability() == (9, 0)
)


def test_is_hopper_sm90_matches_device_capability():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        assert mod.is_hopper_sm90(0) is False
    else:
        major, minor = torch.cuda.get_device_capability(0)
        assert mod.is_hopper_sm90(0) is (major == 9 and minor == 0)


def test_heuristic_fallback_thresholds():
    assert mod._heuristic_fallback(16896, 6144, 55296) == "torch_rc"
    assert mod._heuristic_fallback(4608, 6144, 55296) == "torch_rc"
    assert mod._heuristic_fallback(4608, 24576, 6144) == "torch_rc"
    assert mod._heuristic_fallback(2048, 3072, 9216) == "cutlass"


def test_ineligible_inputs_return_none():
    q = torch.zeros((4096, 64), dtype=torch.float8_e4m3fn)
    w = torch.zeros((64, 64), dtype=torch.float8_e4m3fn)
    xs = torch.ones((1,), dtype=torch.float32)
    ws = torch.ones((64,), dtype=torch.float32)
    assert (
        mod.maybe_apply_sm90_fp8_linear(
            qinput=q,
            weight=w,
            x_scale=xs,
            weight_scale=ws,
            output_dtype=torch.bfloat16,
            bias=None,
            output_shape=[4096, 64],
        )
        is None
    )


@pytest.mark.skipif(not _IS_SM90, reason="Hopper SM90 (9, 0) CUDA GPU required")
@pytest.mark.parametrize("shape", [(4096, 1024, 2048), (16896, 6144, 18432)])
def test_sm90_torch_rc_no_bias_bit_exact_with_cutlass(shape):
    """Without bias, torch_rc must match cutlass bit-for-bit even for non-pow2 scales."""
    m, k, n = shape
    torch.manual_seed(42)
    q = torch.randn((m, k), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    w = (
        torch.randn((n, k), device="cuda", dtype=torch.bfloat16)
        .to(torch.float8_e4m3fn)
        .t()
    )
    xs = torch.tensor([0.037], device="cuda", dtype=torch.float32)
    ws = torch.linspace(0.013, 0.271, n, device="cuda", dtype=torch.float32)

    out_cut = mod._run_backend("cutlass", q, w, xs, ws, torch.bfloat16, None)
    out_rc = mod._run_backend("torch_rc", q, w, xs, ws, torch.bfloat16, None)
    assert torch.equal(out_cut, out_rc)


@pytest.mark.skipif(not _IS_SM90, reason="Hopper SM90 (9, 0) CUDA GPU required")
def test_sm90_biased_linear_returns_none_without_caching():
    """Biased FP8 GEMMs bypass SM90 dispatch immediately with zero cache/warmup overhead."""
    mod.clear_sm90_fp8_dispatch_cache()
    m, k, n = 4096, 3072, 3072
    torch.manual_seed(17)
    q = torch.randn((m, k), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    w = (
        torch.randn((n, k), device="cuda", dtype=torch.bfloat16)
        .to(torch.float8_e4m3fn)
        .t()
    )
    xs = torch.tensor([0.037], device="cuda", dtype=torch.float32)
    ws = torch.linspace(0.013, 0.271, n, device="cuda", dtype=torch.float32)
    bias = torch.randn((n,), device="cuda", dtype=torch.bfloat16)

    out = mod.maybe_apply_sm90_fp8_linear(
        qinput=q,
        weight=w,
        x_scale=xs,
        weight_scale=ws,
        output_dtype=torch.bfloat16,
        bias=bias,
        output_shape=[1, m, n],
    )
    assert out is None
    assert len(mod._BACKEND_CACHE) == 0


@pytest.mark.skipif(not _IS_SM90, reason="Hopper SM90 (9, 0) CUDA GPU required")
def test_sm90_non_bit_exact_candidate_stays_on_cutlass(monkeypatch):
    """A faster candidate that is not torch.equal to cutlass must be rejected."""
    mod.clear_sm90_fp8_dispatch_cache()
    m, k, n = 4096, 2048, 2048
    torch.manual_seed(23)
    q = torch.randn((m, k), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    w = (
        torch.randn((n, k), device="cuda", dtype=torch.bfloat16)
        .to(torch.float8_e4m3fn)
        .t()
    )
    xs = torch.tensor([0.05], device="cuda", dtype=torch.float32)
    ws = torch.linspace(0.02, 0.2, n, device="cuda", dtype=torch.float32)
    ref = mod._run_backend("cutlass", q, w, xs, ws, torch.bfloat16, None)
    shifted = ref.clone()
    shifted[0, 0] = shifted[0, 0] + torch.tensor(
        1.0, device="cuda", dtype=torch.bfloat16
    )

    call_idx = {"i": 0}

    def fake_time_candidate(fn, warmup=3, iters=6):
        idx = call_idx["i"]
        call_idx["i"] += 1
        if idx == 0:
            return 10.0, ref
        return 1.0, shifted

    monkeypatch.setattr(mod, "_time_candidate", fake_time_candidate)
    out = mod.maybe_apply_sm90_fp8_linear(
        qinput=q,
        weight=w,
        x_scale=xs,
        weight_scale=ws,
        output_dtype=torch.bfloat16,
        bias=None,
        output_shape=[1, m, n],
    )
    assert out is not None
    assert torch.equal(out, ref.view(1, m, n))
    assert mod._BACKEND_CACHE[(0, m, k, n, False, torch.bfloat16)] == "cutlass"


@pytest.mark.skipif(not _IS_SM90, reason="Hopper SM90 (9, 0) CUDA GPU required")
def test_sm90_dispatch_cache_small_m_guard_and_capture():
    mod.clear_sm90_fp8_dispatch_cache()
    torch.manual_seed(7)

    # Small M < _MIN_M falls through to None without touching cache.
    q_sm = torch.randn((512, 1024), device="cuda", dtype=torch.bfloat16).to(
        torch.float8_e4m3fn
    )
    w_sm = (
        torch.randn((1024, 1024), device="cuda", dtype=torch.bfloat16)
        .to(torch.float8_e4m3fn)
        .t()
    )
    xs = torch.tensor([0.25], device="cuda", dtype=torch.float32)
    ws_sm = torch.ones((1024,), device="cuda", dtype=torch.float32) * 0.2
    assert (
        mod.maybe_apply_sm90_fp8_linear(
            qinput=q_sm,
            weight=w_sm,
            x_scale=xs,
            weight_scale=ws_sm,
            output_dtype=torch.bfloat16,
            bias=None,
            output_shape=[1, 512, 1024],
        )
        is None
    )
    assert len(mod._BACKEND_CACHE) == 0

    # Eligible shape populates cache and returns bit-exact 3D output.
    m, k, n = 4096, 2048, 4096
    q = torch.randn((m, k), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    w = (
        torch.randn((n, k), device="cuda", dtype=torch.bfloat16)
        .to(torch.float8_e4m3fn)
        .t()
    )
    ws = torch.linspace(0.05, 0.2, n, device="cuda", dtype=torch.float32)
    out = mod.maybe_apply_sm90_fp8_linear(
        qinput=q,
        weight=w,
        x_scale=xs,
        weight_scale=ws,
        output_dtype=torch.bfloat16,
        bias=None,
        output_shape=[1, m, n],
    )
    assert out is not None and list(out.shape) == [1, m, n]
    assert (0, m, k, n, False, torch.bfloat16) in mod._BACKEND_CACHE

    ref = mod._run_backend("cutlass", q, w, xs, ws, torch.bfloat16, None).view(1, m, n)
    assert torch.equal(out, ref)

    # CUDA Graph replay must succeed cleanly on a cached shape and remain bit-exact.
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_g = mod.maybe_apply_sm90_fp8_linear(
            qinput=q,
            weight=w,
            x_scale=xs,
            weight_scale=ws,
            output_dtype=torch.bfloat16,
            bias=None,
            output_shape=[1, m, n],
        )
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_g, ref)

    # Unseen shape inside CUDA Graph capture falls back cleanly without syncing.
    mod.clear_sm90_fp8_dispatch_cache()
    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2):
        out_g2 = mod.maybe_apply_sm90_fp8_linear(
            qinput=q,
            weight=w,
            x_scale=xs,
            weight_scale=ws,
            output_dtype=torch.bfloat16,
            bias=None,
            output_shape=[1, m, n],
        )
    g2.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_g2, ref)
    assert len(mod._BACKEND_CACHE) == 0
