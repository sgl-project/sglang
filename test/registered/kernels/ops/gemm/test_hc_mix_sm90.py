# SPDX-License-Identifier: Apache-2.0
"""Check Qwen4 HC mix across the 16-row boundary on Hopper."""

import sys

import pytest
import torch
import torch.nn.functional as F
from sglang.kernels.ops.gemm import hc_mix
from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="Requires SM90",
)


@pytest.fixture
def inputs():
    config = HyperConnectionConfig(
        hc_count=4,
        hidden_size=2048,
        hc_lowrank=256,
        hc_per_branch_norm=True,
        params_dtype=torch.bfloat16,
    )
    layer = GatedResidual(config, use_combine=False).cuda().requires_grad_(False)
    gen = torch.Generator(device="cuda").manual_seed(109)
    for proj in (layer.input_mix_weight_down, layer.input_mix_weight_up):
        proj.weight.normal_(std=0.02, generator=gen)
    x = torch.randn(33, 8192, dtype=torch.bfloat16, device="cuda", generator=gen)
    return x, layer


def _mix(layer, x):
    # Supply the same normalized rows to isolate the mix dispatch.
    return layer.mix(x, prepared_norm=x)[0]


def test_qwen4_hc_mix_verify_rows(inputs):
    x, layer = inputs
    x = x[:32]
    expected = _mix(layer, x).clone()
    t = F.silu(F.linear(x.double(), layer.input_mix_weight_down.weight.double()) / 4)
    gates = torch.sigmoid(F.linear(t, layer.input_mix_weight_up.weight.double()))
    ref = (x.double() * gates).view(32, 4, 2048).mean(1)
    torch.testing.assert_close(expected.double(), ref, rtol=1e-2, atol=5e-3)

    # An eight-token verification block can occupy any slot in a batch.
    for rows in (1, 8, 16, 17, 24, 32):
        assert torch.equal(_mix(layer, x[:rows]), expected[:rows])
    for start in (8, 16, 24):
        block = x[start : start + 8]
        assert torch.equal(_mix(layer, block), expected[start : start + 8])


def test_qwen4_hc_mix_replay(inputs):
    x, layer = inputs
    expected = _mix(layer, x[:32]).clone()
    static_x = x[:24].clone()
    _mix(layer, static_x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _mix(layer, static_x)

    for start in (0, 8, 0):
        static_x.copy_(x[start : start + 24])
        graph.replay()
        assert torch.equal(out, expected[start : start + 24])


def test_qwen4_hc_mix_eager_rebind(inputs):
    x, layer = inputs
    ref = _mix(layer, x[:32]).clone()
    # Reuse a launch plan with another input pointer and keep the first result live.
    a = _mix(layer, x[:8].clone())
    b = _mix(layer, x[8:16].clone())
    assert torch.equal(a, ref[:8])
    assert torch.equal(b, ref[8:16])


def test_qwen4_hc_mix_dispatch_limits(inputs, monkeypatch):
    x, layer = inputs
    down = layer.input_mix_weight_down.weight
    up = layer.input_mix_weight_up.weight
    supported = hc_mix.fused_hc_mix_supported
    assert supported(x[:24], down, up, hc=4, hs=2048)
    assert not supported(x[:24], down, up)
    assert not supported(x[:24], down, up, hc=2, hs=4096)
    assert not supported(x, down, up, hc=4, hs=2048)
    assert not supported(x[:24].half(), down.half(), up.half(), hc=4, hs=2048)
    monkeypatch.setattr(hc_mix, "_deterministic_inference", lambda: True)
    assert not supported(x[:24], down, up, hc=4, hs=2048)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
