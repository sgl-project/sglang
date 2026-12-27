# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

from sglang.multimodal_gen.runtime.layers.quantization.modelopt import fp8 as fp8_mod


@pytest.mark.parametrize(
    "device,rows,uniform,invariant",
    [
        ("cpu", 512, True, False),
        ("cuda", 512, False, False),
        ("cuda", 256, True, False),
        ("cuda", 512, True, True),
    ],
)
def test_unsupported_inputs_fall_back(device, rows, uniform, invariant):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with (
        FakeTensorMode(),
        patch.object(fp8_mod, "_is_sm100_cuda_device", return_value=True),
        patch.object(
            fp8_mod, "is_batch_invariant_mode_enabled", return_value=invariant
        ),
    ):
        result = fp8_mod.try_sm100_per_tensor_fp8_linear(
            input=torch.empty(rows, 512, device=device, dtype=torch.bfloat16),
            weight=torch.empty(512, 512, device=device, dtype=torch.float8_e4m3fn).t(),
            weight_scale=torch.full((512, 1), 0.05),
            input_scale=torch.tensor(0.05),
            uniform_weight_scale=uniform,
        )
    assert result is None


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

    args = dict(
        input=inp, weight=w_kn, weight_scale=ws_chan, input_scale=ins, bias=bias
    )

    def run():
        return fp8_mod.try_sm100_per_tensor_fp8_linear(
            **args, uniform_weight_scale=True
        )

    out_sm100 = run()
    assert out_sm100 is not None
    assert out_sm100.shape == (1, m, n)
    assert out_sm100.dtype == torch.bfloat16
    out_cutlass = apply_fp8_linear(**args, cutlass_fp8_supported=True)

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

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    graph.replay()
    torch.testing.assert_close(captured, out_sm100, rtol=0, atol=0)
    inp.zero_()
    graph.replay()
    torch.testing.assert_close(captured, run(), rtol=0, atol=0)
