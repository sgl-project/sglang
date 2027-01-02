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
        qinput=q.unsqueeze(0),
        weight=w,
        x_scale=xs,
        weight_scale=ws,
        output_dtype=torch.bfloat16,
        bias=bias,
    )


@requires_sm90
@pytest.mark.parametrize("shape", [(4096, 1024, 2048), (16896, 6144, 18432)])
def test_sm90_torch_rc_no_bias_bit_exact_with_cutlass(shape):
    torch.manual_seed(42)
    args = _inputs(*shape)
    assert torch.equal(
        mod._run_backend("cutlass", *args), mod._run_backend("torch_rc", *args)
    )


@requires_sm90
def test_sm90_bias_and_per_row_scales_skip_tuning():
    mod._BACKEND_CACHE.clear()
    m, k, n = 4096, 3072, 3072
    torch.manual_seed(17)
    inputs = _inputs(m, k, n)
    bias = torch.randn((n,), device="cuda", dtype=torch.bfloat16)

    assert _dispatch(*inputs, bias=bias) is None
    q, w, xs, ws = inputs
    assert _dispatch(q, w, xs.repeat(m, 1), ws) is None
    assert not mod._BACKEND_CACHE


@requires_sm90
def test_sm90_prequantized_fp8_preserves_fp16_output():
    """Prequantized activations must retain the linear layer's FP16 output dtype."""
    from sglang.multimodal_gen.runtime.layers.linear import ReplicatedLinear
    from sglang.multimodal_gen.runtime.layers.quantization.fp8 import Fp8Config
    from sglang.multimodal_gen.runtime.layers.quantization.modelopt.fp8 import (
        ModelOptFp8Config,
    )

    mod._BACKEND_CACHE.clear()
    q, w, xs, _ = _inputs(2048, 128, 128)
    for config in (
        Fp8Config(is_checkpoint_fp8_serialized=True, activation_scheme="static"),
        ModelOptFp8Config(),
    ):
        with torch.device("cuda"), torch.no_grad():
            layer = ReplicatedLinear(
                128, 128, bias=False, params_dtype=torch.float16, quant_config=config
            )
            layer.weight.copy_(w.t())
            layer.weight_scale.fill_(0.125)
            layer.input_scale.copy_(xs)
            layer.quant_method.process_weights_after_loading(layer)
            out, _ = layer(q)
        assert out.dtype is torch.float16
        assert not mod._BACKEND_CACHE


@requires_sm90
def test_sm90_non_bit_exact_candidate_stays_on_cutlass(monkeypatch):
    mod._BACKEND_CACHE.clear()
    m, k, n = 4096, 2048, 2048
    torch.manual_seed(23)
    inputs = _inputs(m, k, n, scale=0.05, lo=0.02, hi=0.2)
    ref = mod._run_backend("cutlass", *inputs)
    shifted = ref.clone()
    shifted[0, 0] += 1
    # The faster candidate differs at a single output element.
    timings = Mock(side_effect=[(10.0, ref), (1.0, shifted)])
    monkeypatch.setattr(mod, "_time_candidate", timings)
    out = _dispatch(*inputs)
    assert timings.call_count == 2
    assert torch.equal(out, ref.view(1, m, n))
    key = (inputs[0].device.index, m, k, n)
    assert mod._BACKEND_CACHE[key] == "cutlass"


@requires_sm90
def test_sm90_dispatch_cache_small_m_guard_and_capture():
    mod._BACKEND_CACHE.clear()
    torch.manual_seed(7)

    small = _inputs(512, 1024, 1024, scale=0.25, lo=0.2, hi=0.2)
    assert _dispatch(*small) is None
    assert not mod._BACKEND_CACHE

    m, k, n = 4096, 2048, 4096
    inputs = _inputs(m, k, n, scale=0.25, lo=0.05, hi=0.2)
    out = _dispatch(*inputs)
    key = (inputs[0].device.index, m, k, n)
    assert key in mod._BACKEND_CACHE
    ref = mod._run_backend("cutlass", *inputs).view(1, m, n)
    assert torch.equal(out, ref)

    for cached in (True, False):
        if not cached:
            mod._BACKEND_CACHE.clear()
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
