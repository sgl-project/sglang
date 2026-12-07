"""SM120 Qwen4 HC prefill compared with the unfused GatedResidual paths."""

import sys
from unittest.mock import patch

import pytest
import torch

from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None,
    reason="requires CUDA",
)


@pytest.fixture
def layer():
    torch.manual_seed(42)
    config = HyperConnectionConfig(
        hidden_size=2048, hc_count=4, hc_lowrank=256, hc_per_branch_norm=True
    )
    module = GatedResidual(config).cuda().bfloat16()
    with torch.no_grad():
        module.hc_norm.weight.uniform_(-0.25, 0.25)
    return module


def _rand(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)


@pytest.mark.parametrize("rows", [4096, 8192])
@torch.no_grad()
def test_prefill(layer, rows):
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires SM120")
    from sglang.kernels.ops.gemm import hc_mix_sm120_prefill as prefill

    y, r, n = _rand(rows, 2048), _rand(rows, 8192), _rand(rows, 8192)

    def run():
        out, prepared = layer.combine_and_normalize(y, (r, n, None), layer.hc_norm)
        assert prepared is not None
        mixed, _ = layer.mix(out, prepared)
        return out, prepared, mixed

    def check(outputs):
        ref = layer.combine(y, (r, n, None))
        normalized = layer.hc_norm(ref)
        mixed = layer._mix_compute(
            normalized,
            layer.input_mix_weight_down.weight,
            layer.input_mix_weight_up.weight,
            4,
            2048,
        )
        for got, expected in zip(outputs, (ref, normalized, mixed)):
            assert torch.equal(got, expected)

    with patch.object(prefill, "hc_mix_prefill", wraps=prefill.hc_mix_prefill) as mix:
        check(run())
        assert mix.call_count == int(rows == 8192)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = run()
    for scale in (0.0, 1.0):
        r.normal_().mul_(scale)
        y.normal_().mul_(scale)
        graph.replay()
        check(outputs)


@torch.no_grad()
def test_combine_fallback(layer):
    # An offset of eight BF16 elements meets the original 16-byte alignment
    # but is insufficient for the fused 32-byte vector loads.
    for rows, offset in ((2048, 0), (4096, 8), (4096, 0)):
        y = _rand(rows, 2048)
        r = _rand(rows * 8192 + offset)[offset:].view(rows, 8192)
        residuals = (r, _rand(rows, 8192), None)
        norm = None if rows == 4096 and offset == 0 else layer.hc_norm
        out, prepared = layer.combine_and_normalize(y, residuals, norm)
        assert prepared is None
        assert torch.equal(out, layer.combine(y, residuals))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
