# SPDX-License-Identifier: Apache-2.0
"""Numerical parity and CUDA graph tests for SM120 routed BF16 MoE kernels."""

import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.moe.routed_bf16_sm120 import (
    can_use_routed_bf16_sm120,
    routed_bf16_sm120,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")

if not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)):
    pytest.skip("SM120 required", allow_module_level=True)


def _reference_routed_bf16(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    tokens, hidden = x.shape
    top_k = topk_ids.shape[1]
    inter = w2.shape[2]
    out = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=x.device)
    for t in range(tokens):
        acc = torch.zeros((hidden,), dtype=torch.float32, device=x.device)
        for j in range(top_k):
            e = int(topk_ids[t, j].item())
            if e < 0:
                continue
            w = float(topk_weights[t, j].item())
            gate = (x[t].float() @ w1[e, :inter].float().T).to(torch.bfloat16).float()
            up = (x[t].float() @ w1[e, inter:].float().T).to(torch.bfloat16).float()
            act = (F.silu(gate) * up).to(torch.bfloat16).float()
            down = ((act @ w2[e].float().T) * w).to(torch.bfloat16).float()
            acc = acc + down
        out[t] = acc.to(torch.bfloat16)
    return out


def _make_inputs(tokens: int, num_experts: int = 256, seed: int = 0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = (
        torch.randn((tokens, 2048), dtype=torch.bfloat16, device="cuda", generator=gen)
        * 0.25
    )
    w1 = (
        torch.randn(
            (num_experts, 1024, 2048),
            dtype=torch.bfloat16,
            device="cuda",
            generator=gen,
        )
        * 0.05
    )
    w2 = (
        torch.randn(
            (num_experts, 2048, 512), dtype=torch.bfloat16, device="cuda", generator=gen
        )
        * 0.05
    )
    # Guarantee distinct experts per token while allowing cross-token sharing.
    scores = torch.randn(
        (tokens, num_experts), dtype=torch.float32, device="cuda", generator=gen
    )
    vals, ids = torch.topk(scores, 8, dim=-1)
    weights = torch.softmax(vals, dim=-1).contiguous()
    return x, w1, w2, weights, ids.to(torch.int32).contiguous()


@pytest.mark.parametrize("tokens", [1, 2, 3, 4, 5, 8, 12, 16])
@torch.inference_mode()
def test_routed_bf16_sm120_parity(tokens: int):
    x, w1, w2, weights, ids = _make_inputs(tokens, num_experts=64, seed=100 + tokens)
    assert can_use_routed_bf16_sm120(x, w1, w2, weights, ids)
    actual = routed_bf16_sm120(x, w1, w2, weights, ids)
    expected = _reference_routed_bf16(x, w1, w2, weights, ids)
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
    # Determinism across repeated launches and inplace equivalence.
    actual2 = routed_bf16_sm120(x, w1, w2, weights, ids)
    assert torch.equal(actual, actual2)
    x_inplace = x.clone()
    out_inplace = routed_bf16_sm120(x_inplace, w1, w2, weights, ids, inplace=True)
    assert out_inplace.data_ptr() == x_inplace.data_ptr()
    assert torch.equal(out_inplace, actual)


# Expert id -1 (a padded token or a dropped route) must add zero, not fault.
@pytest.mark.parametrize("tokens", [1, 4, 8])
@torch.inference_mode()
def test_routed_bf16_sm120_dropped_routes(tokens: int):
    x, w1, w2, weights, ids = _make_inputs(tokens, num_experts=64, seed=400 + tokens)
    ids[0, 3] = -1
    if tokens > 1:
        ids[-1] = -1
    actual = routed_bf16_sm120(x, w1, w2, weights, ids)
    expected = _reference_routed_bf16(x, w1, w2, weights, ids)
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)


# A verify batch whose routes are all dropped computes nothing and returns zeros.
@pytest.mark.parametrize("tokens", [1, 4, 5, 8, 16])
@torch.inference_mode()
def test_routed_bf16_sm120_all_routes_dropped(tokens: int):
    x, w1, w2, weights, ids = _make_inputs(tokens, num_experts=64, seed=450 + tokens)
    ids.fill_(-1)
    actual = routed_bf16_sm120(x, w1, w2, weights, ids)
    assert torch.equal(actual, torch.zeros_like(actual))


@pytest.mark.parametrize("tokens", [1, 4, 8, 16])
@torch.inference_mode()
def test_routed_bf16_sm120_cuda_graph(tokens: int):
    x, w1, w2, weights, ids = _make_inputs(tokens, num_experts=256, seed=200 + tokens)
    expected = routed_bf16_sm120(x, w1, w2, weights, ids)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        captured = routed_bf16_sm120(x, w1, w2, weights, ids)
    g.replay()
    assert torch.equal(captured, expected)


@pytest.mark.parametrize("tokens", [1, 4, 16])
@torch.inference_mode()
def test_triton_runner_dispatches_routed_bf16_sm120(tokens: int, monkeypatch):
    from sglang.kernels.ops.moe import routed_bf16_sm120 as mod
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.moe_runner.triton import (
        TritonMoeQuantInfo,
        fused_experts_none_to_triton,
    )
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.layers.quantization import unquant

    x, w1, w2, weights, ids = _make_inputs(tokens, num_experts=64, seed=300 + tokens)
    called = []
    orig = mod.routed_bf16_sm120

    def spy(*args, **kwargs):
        called.append(args[0].shape[0])
        return orig(*args, **kwargs)

    monkeypatch.setattr(mod, "routed_bf16_sm120", spy)
    monkeypatch.setattr(unquant, "_sm120_qwen_request_rows", 16)
    out = fused_experts_none_to_triton(
        StandardDispatchOutput(
            hidden_states=x,
            hidden_states_scale=None,
            topk_output=StandardTopKOutput(weights, ids, None),
        ),
        TritonMoeQuantInfo(w13_weight=w1, w2_weight=w2),
        MoeRunnerConfig(num_experts=64, num_local_experts=64, inplace=False),
    )
    assert called == [tokens]
    expected = _reference_routed_bf16(x, w1, w2, weights, ids)
    torch.testing.assert_close(out.hidden_states, expected, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    "request_rows, tokens, used",
    [
        (8, 1, True),
        (8, 8, True),
        (8, 9, False),
        (4, 5, False),
        (32, 16, True),
        (32, 17, False),
        (0, 1, False),
    ],
)
@torch.inference_mode()
def test_routed_bf16_sm120_serves_one_qwen_request(
    request_rows: int, tokens: int, used: bool, monkeypatch
):
    """Up to one request's rows (0 off SM120 or for non-Qwen models), at most 16."""
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.moe_runner.triton import (
        TritonMoeQuantInfo,
        _try_routed_bf16_sm120,
    )
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.layers.quantization import unquant

    monkeypatch.setattr(unquant, "_sm120_qwen_request_rows", request_rows)
    x = torch.randn((tokens, 2048), dtype=torch.bfloat16, device="cuda")
    w1 = torch.zeros((8, 1024, 2048), dtype=torch.bfloat16, device="cuda")
    w2 = torch.zeros((8, 2048, 512), dtype=torch.bfloat16, device="cuda")
    ids = torch.arange(8, dtype=torch.int32, device="cuda").repeat(tokens, 1)
    weights = torch.full((tokens, 8), 0.125, dtype=torch.float32, device="cuda")
    out = _try_routed_bf16_sm120(
        StandardDispatchOutput(
            hidden_states=x,
            hidden_states_scale=None,
            topk_output=StandardTopKOutput(weights, ids, None),
        ),
        TritonMoeQuantInfo(w13_weight=w1, w2_weight=w2),
        MoeRunnerConfig(num_experts=8, num_local_experts=8, inplace=False),
    )
    assert (out is not None) == used


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
