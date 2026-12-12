import math
import sys

import pytest
import torch

from sglang.kernels.ops.elementwise.qwen4_gate import (
    can_fuse_qwen4_gate_reduce,
    can_fuse_qwen4_gate_value,
    fused_qwen4_gate_reduce,
    fused_qwen4_gate_value,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")

DEVICE = "cuda"


def _reference_gate_value(gate: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gate = torch.sigmoid(gate)
    return gate * value.unsqueeze(-2)


def _reference_gate_reduce(
    key: torch.Tensor, query: torch.Tensor, value: torch.Tensor
) -> torch.Tensor:
    hidden_size = key.shape[-1]
    gate = (key * query).sum(dim=-1, keepdim=True)
    gate = gate / math.sqrt(hidden_size)
    return _reference_gate_value(gate, value)


@pytest.mark.parametrize("hidden_size", [1536, 2048, 2560, 4096, 8192])
@pytest.mark.parametrize("hc_count", [4, 5])
@pytest.mark.parametrize("num_tokens", [0, 1, 4, 16, 64, 256])
def test_fused_qwen4_gate_reduce_correctness(hidden_size, hc_count, num_tokens):
    torch.manual_seed(0)
    key = torch.randn(
        num_tokens, hc_count, hidden_size, dtype=torch.bfloat16, device=DEVICE
    )
    query = torch.randn(
        num_tokens, hc_count, hidden_size, dtype=torch.bfloat16, device=DEVICE
    )
    value = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device=DEVICE)

    assert can_fuse_qwen4_gate_reduce(key, query, value)
    out = fused_qwen4_gate_reduce(key, query, value)
    ref = _reference_gate_reduce(key, query, value)

    assert out.shape == ref.shape
    assert out.dtype == ref.dtype
    assert out.is_contiguous()
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("hidden_size", [1536, 2048, 2560, 4096, 8192])
@pytest.mark.parametrize("hc_count", [4, 5])
@pytest.mark.parametrize("num_tokens", [0, 1, 4, 16, 64, 256])
def test_fused_qwen4_gate_value_correctness(hidden_size, hc_count, num_tokens):
    torch.manual_seed(1)
    gate = torch.randn(num_tokens, hc_count, 1, dtype=torch.bfloat16, device=DEVICE)
    value = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device=DEVICE)

    assert can_fuse_qwen4_gate_value(gate, value)
    out = fused_qwen4_gate_value(gate, value)
    ref = _reference_gate_value(gate, value)

    assert out.shape == ref.shape
    assert out.dtype == ref.dtype
    assert out.is_contiguous()
    assert torch.equal(out, ref)


def test_fused_qwen4_gate_edge_values():
    hidden_size, hc_count = 2048, 4
    gate = torch.tensor(
        [[[0.0], [1e-8], [-1e-8], [-10.0]], [[10.0], [-1.0], [1.0], [1e-6]]],
        dtype=torch.bfloat16,
        device=DEVICE,
    )
    value = torch.randn(2, hidden_size, dtype=torch.bfloat16, device=DEVICE)
    assert torch.equal(
        fused_qwen4_gate_value(gate, value), _reference_gate_value(gate, value)
    )

    key = torch.zeros(2, hc_count, hidden_size, dtype=torch.bfloat16, device=DEVICE)
    query = torch.zeros_like(key)
    assert torch.equal(
        fused_qwen4_gate_reduce(key, query, value),
        _reference_gate_reduce(key, query, value),
    )


def test_fused_qwen4_gate_cuda_graph():
    hidden_size, hc_count, num_tokens = 2048, 4, 8
    key = torch.randn(
        num_tokens, hc_count, hidden_size, dtype=torch.bfloat16, device=DEVICE
    )
    query = torch.randn_like(key)
    value = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device=DEVICE)

    # Warmup before capture
    _ = fused_qwen4_gate_reduce(key, query, value)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fused_qwen4_gate_reduce(key, query, value)

    key.copy_(torch.randn_like(key))
    query.copy_(torch.randn_like(query))
    value.copy_(torch.randn_like(value))
    graph.replay()
    torch.cuda.synchronize()

    ref = _reference_gate_reduce(key, query, value)
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


def test_can_fuse_qwen4_gate_rejects_invalid_inputs():
    key = torch.randn(4, 4, 2048, dtype=torch.bfloat16, device=DEVICE)
    query = torch.randn_like(key)
    value = torch.randn(4, 2048, dtype=torch.bfloat16, device=DEVICE)
    gate = torch.randn(4, 4, 1, dtype=torch.bfloat16, device=DEVICE)

    assert not can_fuse_qwen4_gate_reduce(key.float(), query.float(), value.float())
    assert not can_fuse_qwen4_gate_reduce(key.cpu(), query.cpu(), value.cpu())
    assert not can_fuse_qwen4_gate_reduce(
        key[:, :, ::2], query[:, :, ::2], value[:, ::2]
    )
    assert not can_fuse_qwen4_gate_reduce(
        torch.randn(4, 4, 16384, dtype=torch.bfloat16, device=DEVICE),
        torch.randn(4, 4, 16384, dtype=torch.bfloat16, device=DEVICE),
        torch.randn(4, 16384, dtype=torch.bfloat16, device=DEVICE),
    )

    assert not can_fuse_qwen4_gate_value(gate.float(), value.float())
    assert not can_fuse_qwen4_gate_value(gate.cpu(), value.cpu())
    assert not can_fuse_qwen4_gate_value(gate, value[:, ::2])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
