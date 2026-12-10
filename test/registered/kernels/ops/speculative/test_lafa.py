"""Training-arithmetic and graph-replay checks for the FLOW kernels."""

import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.speculative.lafa import (
    lafa_gated_residual,
    lafa_grouped_conv,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=35, stage="base-b-kernel-unit", runner_config="1-gpu-small")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def reference(hidden, dynamic, base, block_size, group_size):
    blocks = hidden.reshape(-1, block_size, hidden.shape[-1])
    coefficients = dynamic.repeat_interleave(group_size, -1).reshape(
        blocks.shape[0], block_size, base.shape[0], hidden.shape[-1]
    )
    result = torch.zeros_like(blocks)
    for tap in range(base.shape[0]):
        values = blocks if tap == 0 else F.pad(blocks[:, :-tap], (0, 0, tap, 0))
        result = result + base[tap] * values
        result = torch.addcmul(result, coefficients[:, :, tap], values)
    return result.reshape_as(hidden)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("block_size,taps", [(16, 2), (8, 2), (5, 3)])
@pytest.mark.parametrize("batch", [0, 1, 8])
def test_convolution_preserves_training_rounding_and_block_boundaries(
    dtype, block_size, taps, batch
):
    generator = torch.Generator(device="cuda").manual_seed(19)
    tokens, hidden, group = batch * block_size, 5120, 16
    x = torch.randn(
        tokens, hidden * 2, device="cuda", dtype=dtype, generator=generator
    )[:, ::2]
    dynamic = torch.randn(
        tokens,
        2,
        taps,
        hidden // group,
        device="cuda",
        dtype=dtype,
        generator=generator,
    )[:, 1]
    base = torch.randn(taps, hidden, device="cuda", dtype=dtype, generator=generator)
    result = lafa_grouped_conv(
        x, dynamic, base, block_size=block_size, group_size=group
    )
    expected = reference(x, dynamic, base, block_size, group) if batch else x
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_gated_residual_and_graph_replay(dtype):
    x = torch.randn(8, 16, 5120, device="cuda", dtype=dtype)
    branch = torch.randn_like(x)
    # Non-contiguous gate, as produced by chunking AdaLN's four outputs.
    gate = torch.randn(16, 4 * 5120, device="cuda", dtype=dtype)[:, :5120]
    expected = x + gate * branch
    actual = lafa_gated_residual(x, branch, gate)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            lafa_gated_residual(x, branch, gate)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = lafa_gated_residual(x, branch, gate)
    for _ in range(3):
        x.normal_()
        branch.normal_()
        gate.normal_()
        graph.replay()
        torch.testing.assert_close(captured, x + gate * branch, rtol=0, atol=0)


def test_convolution_graph_replay_and_invalid_shapes():
    x = torch.randn(32, 5120, device="cuda", dtype=torch.bfloat16)
    dynamic = torch.randn(32, 2, 320, device="cuda", dtype=torch.bfloat16)
    base = torch.randn(2, 5120, device="cuda", dtype=torch.bfloat16)
    for _ in range(3):
        lafa_grouped_conv(x, dynamic, base, block_size=16, group_size=16)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = lafa_grouped_conv(x, dynamic, base, block_size=16, group_size=16)
    for _ in range(3):
        x.normal_()
        dynamic.normal_()
        base.normal_()
        graph.replay()
        torch.testing.assert_close(
            captured, reference(x, dynamic, base, 16, 16), rtol=0, atol=0
        )
    with pytest.raises(ValueError, match="matching blocks"):
        lafa_grouped_conv(x[:17], dynamic[:17], base, block_size=16, group_size=16)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
