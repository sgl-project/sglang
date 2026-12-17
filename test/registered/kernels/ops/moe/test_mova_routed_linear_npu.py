"""Ascend NPU correctness coverage for MoVA's production routed projection."""

import pytest
import torch

from sglang.srt.layers import mova
from sglang.srt.layers.mova import routed_linear, routed_linear_reference
from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=10, suite="extra-b-test-1-npu-a3")

pytestmark = pytest.mark.skipif(not is_npu(), reason="NPU is required")

# Expert 1 is never selected and the experts of a token are not sorted, so a
# route-order error in the grouped matmul changes the result.
_SELECTED_EXPERTS = [[0, 3], [3, 0], [4, 3]]


def _inputs(device: str):
    torch.manual_seed(0)
    num_tokens, num_experts = len(_SELECTED_EXPERTS), 5
    input_size, output_size, top_k = 128, 96, 2

    hidden_states = torch.randn(
        num_tokens, input_size, device=device, dtype=torch.bfloat16
    )
    expert_weights = (
        torch.randn(
            num_experts, output_size, input_size, device=device, dtype=torch.bfloat16
        )
        * input_size**-0.5
    ).contiguous()
    selected_experts = torch.tensor(_SELECTED_EXPERTS, device=device, dtype=torch.int32)
    routing_weights = torch.rand(num_tokens, top_k, device=device)
    routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
    return hidden_states, expert_weights, routing_weights, selected_experts


def test_mova_routed_linear_partial_final_chunk_matches_reference(monkeypatch):
    """Three tokens with a chunk size of two leave a one-token final chunk."""

    monkeypatch.setattr(mova, "_ROUTED_LINEAR_NPU_CHUNK_TOKENS", 2)
    inputs = _inputs("npu")

    actual = routed_linear(*inputs)
    expected = routed_linear_reference(*inputs)

    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual.float(), expected.float(), rtol=2e-2, atol=2e-2)


def test_mova_routed_linear_cpu_tensors_fall_back_to_reference():
    """The NPU chunk needs NPU tensors; CPU inputs in an NPU process fall back."""

    inputs = _inputs("cpu")

    actual = routed_linear(*inputs)

    assert actual.device.type == "cpu"
    torch.testing.assert_close(actual, routed_linear_reference(*inputs))


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
