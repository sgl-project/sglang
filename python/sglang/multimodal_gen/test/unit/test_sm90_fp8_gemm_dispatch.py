# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from unittest.mock import Mock

import pytest
import torch

from sglang.multimodal_gen.runtime.layers.quantization import fp8_sm90_dispatch as mod

_IS_SM90 = (
    torch.cuda.is_available()
    and torch.version.hip is None
    and torch.cuda.get_device_capability() == (9, 0)
)


requires_sm90 = pytest.mark.skipif(
    not _IS_SM90, reason="Hopper SM90 (9, 0) CUDA GPU required"
)


def _inputs(m, k, n, *, scale=0.037, lo=0.013, hi=0.271):
    q = torch.randn(m, k, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    w = (
        torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
        .to(torch.float8_e4m3fn)
        .t()
    )
    xs = torch.tensor([scale], device="cuda", dtype=torch.float32)
    ws = torch.linspace(lo, hi, n, device="cuda", dtype=torch.float32)
    return q, w, xs, ws


def _dispatch(q, w, xs, ws, *, bias=None):
    return mod.maybe_apply_sm90_fp8_linear(
        qinput=q,
        weight=w,
        x_scale=xs,
        weight_scale=ws,
        output_dtype=torch.bfloat16,
        bias=bias,
        output_shape=[1, q.shape[0], w.shape[1]],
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


@requires_sm90
@pytest.mark.parametrize("shape", [(4096, 1024, 2048), (16896, 6144, 18432)])
def test_sm90_torch_rc_no_bias_bit_exact_with_cutlass(shape):
    torch.manual_seed(42)
    args = (*_inputs(*shape), torch.bfloat16, None)
    assert torch.equal(
        mod._run_backend("cutlass", *args), mod._run_backend("torch_rc", *args)
    )


@requires_sm90
def test_sm90_biased_linear_returns_none_without_caching():
    mod.clear_sm90_fp8_dispatch_cache()
    m, k, n = 4096, 3072, 3072
    torch.manual_seed(17)
    inputs = _inputs(m, k, n)
    bias = torch.randn((n,), device="cuda", dtype=torch.bfloat16)

    assert _dispatch(*inputs, bias=bias) is None
    assert not mod._BACKEND_CACHE


@requires_sm90
def test_sm90_non_bit_exact_candidate_stays_on_cutlass(monkeypatch):
    mod.clear_sm90_fp8_dispatch_cache()
    m, k, n = 4096, 2048, 2048
    torch.manual_seed(23)
    inputs = _inputs(m, k, n, scale=0.05, lo=0.02, hi=0.2)
    ref = mod._run_backend("cutlass", *inputs, torch.bfloat16, None)
    shifted = ref.clone()
    shifted[0, 0] += 1
    # The faster candidate differs at a single output element.
    timings = Mock(side_effect=[(10.0, ref), (1.0, shifted)])
    monkeypatch.setattr(mod, "_time_candidate", timings)
    out = _dispatch(*inputs)
    assert timings.call_count == 2
    assert torch.equal(out, ref.view(1, m, n))
    key = (inputs[0].device.index, m, k, n, False, torch.bfloat16)
    assert mod._BACKEND_CACHE[key] == "cutlass"


@requires_sm90
def test_sm90_dispatch_cache_small_m_guard_and_capture():
    mod.clear_sm90_fp8_dispatch_cache()
    torch.manual_seed(7)

    small = _inputs(512, 1024, 1024, scale=0.25, lo=0.2, hi=0.2)
    assert _dispatch(*small) is None
    assert not mod._BACKEND_CACHE

    m, k, n = 4096, 2048, 4096
    inputs = _inputs(m, k, n, scale=0.25, lo=0.05, hi=0.2)
    out = _dispatch(*inputs)
    key = (inputs[0].device.index, m, k, n, False, torch.bfloat16)
    assert key in mod._BACKEND_CACHE
    ref = mod._run_backend("cutlass", *inputs, torch.bfloat16, None).view(1, m, n)
    assert torch.equal(out, ref)

    for cached in (True, False):
        if not cached:
            mod.clear_sm90_fp8_dispatch_cache()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replay = _dispatch(*inputs)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(replay, ref)
        if cached:
            assert key in mod._BACKEND_CACHE
        else:
            assert not mod._BACKEND_CACHE
