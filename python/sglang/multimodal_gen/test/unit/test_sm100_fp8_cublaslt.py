# SPDX-License-Identifier: Apache-2.0
"""Unit tests for SM100 per-tensor FP8 cuBLASLt (torch._scaled_mm) dispatch."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

from sglang.multimodal_gen.runtime.layers.quantization.modelopt import fp8 as fp8_mod


def _make_cpu_inputs(m: int, n: int, k: int):
    x = torch.randn((m, k), dtype=torch.bfloat16)
    w = torch.randn((n, k), dtype=torch.bfloat16).to(torch.float8_e4m3fn).t()
    ws = torch.full((n, 1), 0.05, dtype=torch.float32)
    ins = torch.tensor(0.05, dtype=torch.float32)
    bias = torch.randn((n,), dtype=torch.bfloat16)
    return x, w, ws, ins, bias


def test_cpu_tensors_fall_back():
    x, w, ws, ins, bias = _make_cpu_inputs(512, 512, 512)
    out = fp8_mod.try_sm100_per_tensor_fp8_linear(
        input=x,
        weight=w,
        weight_scale=ws,
        input_scale=ins,
        bias=bias,
        uniform_weight_scale=True,
    )
    assert out is None


def test_non_uniform_channelwise_scale_falls_back():
    x, w, ws, ins, bias = _make_cpu_inputs(512, 512, 512)
    with (
        patch.object(fp8_mod, "_is_sm100_cuda_device", return_value=True),
        patch.object(
            torch.Tensor, "is_cuda", new_callable=lambda: property(lambda s: True)
        ),
    ):
        out = fp8_mod.try_sm100_per_tensor_fp8_linear(
            input=x,
            weight=w,
            weight_scale=ws,
            input_scale=ins,
            bias=bias,
            uniform_weight_scale=False,
        )
    assert out is None


def test_small_m_below_threshold_falls_back():
    x, w, ws, ins, bias = _make_cpu_inputs(256, 512, 512)
    with (
        patch.object(fp8_mod, "_is_sm100_cuda_device", return_value=True),
        patch.object(
            torch.Tensor, "is_cuda", new_callable=lambda: property(lambda s: True)
        ),
    ):
        out = fp8_mod.try_sm100_per_tensor_fp8_linear(
            input=x,
            weight=w,
            weight_scale=ws,
            input_scale=ins,
            bias=bias,
            uniform_weight_scale=True,
        )
    assert out is None


def test_batch_invariant_mode_falls_back():
    x, w, ws, ins, bias = _make_cpu_inputs(512, 512, 512)
    with (
        patch.object(fp8_mod, "_is_sm100_cuda_device", return_value=True),
        patch.object(
            torch.Tensor, "is_cuda", new_callable=lambda: property(lambda s: True)
        ),
        patch.object(fp8_mod, "is_batch_invariant_mode_enabled", return_value=True),
    ):
        out = fp8_mod.try_sm100_per_tensor_fp8_linear(
            input=x,
            weight=w,
            weight_scale=ws,
            input_scale=ins,
            bias=bias,
            uniform_weight_scale=True,
        )
    assert out is None


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
    reason="Requires SM100 (B200) GPU",
)
@pytest.mark.parametrize("prequant", [False, True])
@pytest.mark.parametrize("with_bias", [True, False])
def test_sm100_per_tensor_fp8_matches_fp64_oracle_and_cuda_graph(prequant, with_bias):
    from sglang.kernels.ops.quantization.fp8_kernel import static_quant_fp8
    from sglang.srt.layers.quantization.fp8_utils import apply_fp8_linear

    torch.manual_seed(0)
    m, n, k = 512, 1024, 1024
    x = torch.randn((1, m, k), device="cuda", dtype=torch.bfloat16) * 1.5
    w_kn = (
        (torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.5)
        .to(torch.float8_e4m3fn)
        .t()
    )
    ins = torch.tensor(0.03, device="cuda", dtype=torch.float32)
    ws_scalar = torch.tensor(0.02, device="cuda", dtype=torch.float32)
    ws_chan = torch.full((n, 1), 0.02, device="cuda", dtype=torch.float32)
    bias = torch.randn((n,), device="cuda", dtype=torch.bfloat16) if with_bias else None

    q_flat, _ = static_quant_fp8(x.view(-1, k), ins, repeat_scale=False)
    inp = q_flat.view(1, m, k) if prequant else x

    out_sm100 = fp8_mod.try_sm100_per_tensor_fp8_linear(
        input=inp,
        weight=w_kn,
        weight_scale=ws_chan,
        input_scale=ins,
        bias=bias,
        uniform_weight_scale=True,
    )
    assert out_sm100 is not None
    assert out_sm100.shape == (1, m, n)
    assert out_sm100.dtype == torch.bfloat16

    out_cutlass = apply_fp8_linear(
        input=inp,
        weight=w_kn,
        weight_scale=ws_chan,
        input_scale=ins,
        bias=bias,
        cutlass_fp8_supported=True,
    )

    # Verify against exact FP64 oracle: RMS error must be <= CUTLASS + 1e-5.
    ref64 = (q_flat.to(torch.float64) @ w_kn.to(torch.float64)) * (
        ins.item() * ws_scalar.item()
    )
    if bias is not None:
        ref64 = ref64 + bias.to(torch.float64)
    rms_sm100 = (
        (out_sm100.view(-1, n).to(torch.float64) - ref64).pow(2).mean().sqrt().item()
    )
    rms_cut = (
        (out_cutlass.view(-1, n).to(torch.float64) - ref64).pow(2).mean().sqrt().item()
    )
    assert rms_sm100 <= rms_cut + 1e-5

    # Verify CUDA Graph capture and deterministic replay.
    graph = torch.cuda.CUDAGraph()
    graph_out = torch.empty_like(out_sm100)
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        captured = fp8_mod.try_sm100_per_tensor_fp8_linear(
            input=inp,
            weight=w_kn,
            weight_scale=ws_chan,
            input_scale=ins,
            bias=bias,
            uniform_weight_scale=True,
        )
        assert captured is not None
        graph_out.copy_(captured)
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_sm100, graph_out)
