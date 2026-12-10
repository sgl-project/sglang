"""Qwen4 small-row HC numerical, dispatch and graph regressions on Hopper."""

import sys
from contextlib import nullcontext

import pytest
import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="SM90 small HC requires Hopper",
)


def inputs(rows):
    torch.manual_seed(42)
    x = torch.randn(rows, 8192, device="cuda", dtype=torch.bfloat16)
    down = torch.randn(256, 8192, device="cuda", dtype=x.dtype) * 0.02
    up = torch.randn(8192, 256, device="cuda", dtype=x.dtype) * 0.02
    return x, down, up


@pytest.mark.parametrize("rows", [1, 2, 4, 8])
def test_fp64_reference(rows):
    from sglang.kernels.ops.gemm.hopper_hc_small import hc_small_mix

    x, down, up = inputs(rows)
    low = F.silu(F.linear(x.double(), down.double()) / 4)
    gates = torch.sigmoid(F.linear(low, up.double()))
    ref = (gates * x.double()).view(rows, 4, 2048).mean(1)
    out = hc_small_mix(x, down, up)
    torch.testing.assert_close(out.double(), ref, rtol=0.01, atol=0.005)
    eager_low = F.silu(F.linear(x, down) / 4)
    eager = (torch.sigmoid(F.linear(eager_low, up)) * x).view(rows, 4, 2048).mean(1)
    assert (out.double() - ref).abs().max() <= (
        (eager.double() - ref).abs().max() * 1.5 + 1e-6
    )


def make_layer(rows):
    from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig

    x, down, up = inputs(rows)
    layer = (
        GatedResidual(
            HyperConnectionConfig(
                hidden_size=2048, hc_lowrank=256, hc_per_branch_norm=True
            ),
            use_combine=False,
        )
        .cuda()
        .bfloat16()
    )
    with torch.no_grad():
        layer.input_mix_weight_down.weight.copy_(down)
        layer.input_mix_weight_up.weight.copy_(up)
    return layer, x


@pytest.mark.parametrize("rows", [1, 2, 4, 8])
def test_consumer_dispatch_and_graph(rows, monkeypatch):
    from sglang.srt.environ import envs

    layer, x = make_layer(rows)
    with torch.inference_mode(), envs.SGLANG_QWEN4_HC_SMALL.override(True):
        expected = layer.mix(x)[0]
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as profile:
            layer.mix(x)
            torch.cuda.synchronize()
        assert any("HcUpGateMixSmallM" in e.name for e in profile.events())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = layer.mix(x)[0]
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        x.add_(0.1)
        expected_new = layer.mix(x)[0]
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(actual, expected_new, rtol=0, atol=0)


@pytest.mark.parametrize("rows", [0, 3, 7, 9, 16, 32])
def test_unsupported_rows_keep_baseline(rows):
    from sglang.srt.environ import envs

    layer, x = make_layer(rows)
    with torch.inference_mode():
        with envs.SGLANG_QWEN4_HC_SMALL.override(False):
            expected = layer.mix(x)[0]
        with envs.SGLANG_QWEN4_HC_SMALL.override(True):
            actual = layer.mix(x)[0]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["batch_invariant", "deterministic", "compiling"])
def test_guarded_modes_keep_baseline(mode, monkeypatch):
    from sglang.srt.batch_invariant_ops import set_batch_invariant_mode
    from sglang.srt.environ import envs

    layer, x = make_layer(1)
    if mode == "compiling":
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    if mode == "deterministic":
        monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
    context = set_batch_invariant_mode() if mode == "batch_invariant" else nullcontext()
    with torch.inference_mode(), context:
        with envs.SGLANG_QWEN4_HC_SMALL.override(False):
            expected = layer.mix(x)[0]
        with envs.SGLANG_QWEN4_HC_SMALL.override(True):
            actual = layer.mix(x)[0]
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as profile:
                layer.mix(x)
                torch.cuda.synchronize()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert not any("HcUpGateMixSmallM" in e.name for e in profile.events())


def test_layout_dtype_and_device_guards():
    from sglang.kernels.ops.gemm.hopper_hc_small import hc_small_supported

    x, down, up = inputs(1)
    assert hc_small_supported(x, down, up)
    assert not hc_small_supported(x.float(), down, up)
    assert not hc_small_supported(x.cpu(), down.cpu(), up.cpu())
    assert not hc_small_supported(x, down.t().contiguous().t(), up)
    assert not hc_small_supported(x, down, up[:, :128])
    storage = torch.empty(8193, device="cuda", dtype=x.dtype)
    assert not hc_small_supported(storage[1:].view(1, 8192), down, up)


def test_configured_output_dtype_keeps_baseline():
    from sglang.srt.environ import envs

    layer, x = make_layer(1)
    # Tensor conversion does not update the layer's configured output dtype.
    layer.params_dtype = torch.float32
    with torch.inference_mode():
        with envs.SGLANG_QWEN4_HC_SMALL.override(False):
            expected = layer.mix(x)[0]
        with envs.SGLANG_QWEN4_HC_SMALL.override(True):
            actual = layer.mix(x)[0]
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as profile:
                layer.mix(x)
                torch.cuda.synchronize()
        assert actual.dtype == expected.dtype == torch.float32
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert not any("HcUpGateMixSmallM" in e.name for e in profile.events())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
