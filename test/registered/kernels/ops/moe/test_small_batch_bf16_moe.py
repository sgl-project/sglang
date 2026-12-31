# SPDX-License-Identifier: Apache-2.0
import sys
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.moe.small_batch_bf16_moe import (
    SMALL_BATCH_BF16_MOE_MAX_TOKENS,
    can_use_small_batch_bf16_moe,
    small_batch_bf16_moe,
)
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton import (
    TritonMoeQuantInfo,
    _try_small_batch_bf16_moe,
    fused_experts_none_to_triton,
)
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_experts
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.model_executor.runner_utils.capture_mode import model_capture_mode
from sglang.srt.model_executor.runner_utils.prefill_graph import prefill_graph_scope
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import published_topology

register_cuda_ci(est_time=45, stage="base-b", runner_config="1-gpu-small")

if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)


@pytest.fixture(autouse=True)
def runtime():
    with published_topology(role="scheduler"), get_parallel().override(tp_group=None):
        yield


def _reference_routed_bf16(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    routed_scaling_factor: float = 1.0,
) -> torch.Tensor:
    tokens, hidden = x.shape
    num_experts, _, inter = w2.shape
    top_k = topk_ids.shape[1]
    out = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=x.device)
    for t in range(tokens):
        acc = torch.zeros((hidden,), dtype=torch.float32, device=x.device)
        for j in range(top_k):
            e = int(topk_ids[t, j].item())
            if e < 0 or e >= num_experts:
                continue
            w = float(topk_weights[t, j].item())
            gate = (x[t].float() @ w1[e, :inter].float().T).to(torch.bfloat16).float()
            up = (x[t].float() @ w1[e, inter:].float().T).to(torch.bfloat16).float()
            act = (F.silu(gate) * up).to(torch.bfloat16).float()
            down = ((act @ w2[e].float().T) * w).to(torch.bfloat16).float()
            acc = acc + down
        out[t] = (acc * routed_scaling_factor).to(torch.bfloat16)
    return out


def _make_inputs(
    tokens: int,
    *,
    hidden_size: int = 512,
    inter_size: int = 128,
    num_experts: int = 32,
    top_k: int = 10,
    routing: str = "uniform",
    ids_dtype: torch.dtype = torch.int32,
    weights_dtype: torch.dtype = torch.float32,
    seed: int = 0,
):
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def rand(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=gen)

    x = rand(tokens, hidden_size) * 0.25
    w1 = rand(num_experts, 2 * inter_size, hidden_size) * 0.05
    w2 = rand(num_experts, hidden_size, inter_size) * 0.05

    if routing == "uniform":
        scores = torch.randn(
            (tokens, num_experts), dtype=torch.float32, device="cuda", generator=gen
        )
        vals, ids = torch.topk(scores, top_k, dim=-1)
        weights = torch.softmax(vals, dim=-1)
    elif routing == "skewed":
        ids = (
            torch.arange(top_k, dtype=torch.int64, device="cuda")
            .unsqueeze(0)
            .expand(tokens, top_k)
            .clone()
        )
        weights = torch.softmax(
            torch.randn(
                (tokens, top_k), dtype=torch.float32, device="cuda", generator=gen
            ),
            dim=-1,
        )
    elif routing == "duplicate_within_token":
        # Every token selects the same expert across all top_k slots.
        ids = torch.full((tokens, top_k), 3, dtype=torch.int64, device="cuda")
        weights = torch.full(
            (tokens, top_k), 1.0 / top_k, dtype=torch.float32, device="cuda"
        )
    else:
        raise ValueError(f"Unknown routing mode: {routing}")
    return (
        x.contiguous(),
        w1.contiguous(),
        w2.contiguous(),
        weights.to(weights_dtype).contiguous(),
        ids.to(ids_dtype).contiguous(),
    )


@pytest.mark.parametrize(
    "tokens,routing",
    [
        (1, "uniform"),
        (2, "duplicate_within_token"),
        (3, "skewed"),
        (4, "uniform"),
        (6, "skewed"),
        (8, "uniform"),
        (12, "duplicate_within_token"),
        (16, "uniform"),
    ],
)
@torch.inference_mode()
def test_small_batch_bf16_moe_parity(tokens: int, routing: str):
    x, w1, w2, weights, ids = _make_inputs(
        tokens,
        routing=routing,
        seed=100 + tokens,
    )
    assert can_use_small_batch_bf16_moe(x, w1, w2, weights, ids)
    actual = small_batch_bf16_moe(x, w1, w2, weights, ids)
    expected = _reference_routed_bf16(x, w1, w2, weights, ids)
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)

    actual2 = small_batch_bf16_moe(x, w1, w2, weights, ids)
    assert torch.equal(actual, actual2)
    x_inplace = x.clone()
    out_inplace = small_batch_bf16_moe(x_inplace, w1, w2, weights, ids, inplace=True)
    assert out_inplace.data_ptr() == x_inplace.data_ptr()
    assert torch.equal(out_inplace, actual)


@pytest.mark.parametrize("tokens", [1, 4, 8, 16])
@torch.inference_mode()
def test_small_batch_bf16_moe_qwen35_mtp_shape_matches_triton(tokens: int):
    x, w1, w2, weights, ids = _make_inputs(
        tokens,
        hidden_size=4096,
        inter_size=1024,
        num_experts=64,
        seed=200 + tokens,
    )
    runner_cfg = MoeRunnerConfig(
        num_experts=64, num_local_experts=64, top_k=10, inplace=False
    )
    topk_out = StandardTopKOutput(weights, ids, None)
    triton_ref = fused_experts(x, w1, w2, topk_out, runner_cfg)
    actual = small_batch_bf16_moe(x, w1, w2, weights, ids)
    torch.testing.assert_close(actual, triton_ref, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("tokens", [1, 4, 8])
@pytest.mark.parametrize("top_k", [2, 6, 8, 10])
@torch.inference_mode()
def test_small_batch_bf16_moe_topk_and_scaling(tokens: int, top_k: int):
    x, w1, w2, weights, ids = _make_inputs(
        tokens,
        inter_size=256,
        top_k=top_k,
        ids_dtype=torch.int64,
        weights_dtype=torch.bfloat16,
        seed=300 + tokens * 17 + top_k,
    )
    scale = 2.5
    actual = small_batch_bf16_moe(x, w1, w2, weights, ids, routed_scaling_factor=scale)
    expected = _reference_routed_bf16(
        x, w1, w2, weights, ids, routed_scaling_factor=scale
    )
    torch.testing.assert_close(actual, expected, atol=3e-2, rtol=3e-2)


@pytest.mark.parametrize("tokens", [1, 4, 8])
@torch.inference_mode()
def test_small_batch_bf16_moe_dropped_and_nonlocal_routes(tokens: int):
    x, w1, w2, weights, ids = _make_inputs(
        tokens,
        seed=400 + tokens,
    )
    ids[0, 3] = -1
    ids[0, 7] = 32  # out-of-range / non-local expert
    if tokens > 1:
        ids[-1] = -1
    actual = small_batch_bf16_moe(x, w1, w2, weights, ids)
    expected = _reference_routed_bf16(x, w1, w2, weights, ids)
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)

    ids.fill_(-1)
    all_dropped = small_batch_bf16_moe(x, w1, w2, weights, ids)
    assert torch.equal(all_dropped, torch.zeros_like(x))


@pytest.mark.parametrize("tokens", [1, 4, 8, 16])
@torch.inference_mode()
def test_small_batch_bf16_moe_cuda_graph(tokens: int):
    x, w1, w2, weights, ids = _make_inputs(
        tokens,
        seed=500 + tokens,
    )
    expected = small_batch_bf16_moe(x, w1, w2, weights, ids)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        captured = small_batch_bf16_moe(x, w1, w2, weights, ids)
    g.replay()
    assert torch.equal(captured, expected)

    x2, _, _, weights2, ids2 = _make_inputs(
        tokens,
        routing="skewed",
        seed=600 + tokens,
    )
    x.copy_(x2)
    weights.copy_(weights2)
    ids.copy_(ids2)
    expected2 = small_batch_bf16_moe(x, w1, w2, weights, ids)
    g.replay()
    assert torch.equal(captured, expected2)


@pytest.mark.parametrize("tokens", [1, 4, 8, 16])
@torch.inference_mode()
def test_triton_runner_dispatches_small_batch_bf16_moe(tokens: int):
    x, w1, w2, weights, ids = _make_inputs(tokens, seed=700 + tokens)
    topk = StandardTopKOutput(weights, ids, None)
    config = MoeRunnerConfig(
        num_experts=32, num_local_experts=32, top_k=10, inplace=False
    )
    dispatch = StandardDispatchOutput(x, None, topk)
    quant = TritonMoeQuantInfo(w13_weight=w1, w2_weight=w2)
    with patch(
        "sglang.kernels.ops.moe.small_batch_bf16_moe.small_batch_bf16_moe",
        wraps=small_batch_bf16_moe,
    ) as kernel:
        with model_capture_mode():
            with prefill_graph_scope(full_graph=True):
                prefill = fused_experts_none_to_triton(
                    dispatch, quant, config
                ).hidden_states
            kernel.assert_not_called()
            out = fused_experts_none_to_triton(dispatch, quant, config).hidden_states
    kernel.assert_called_once()
    expected = _reference_routed_bf16(x, w1, w2, weights, ids)
    torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)
    triton_out = fused_experts(x, w1, w2, topk, config)
    torch.testing.assert_close(out, triton_out, atol=1e-2, rtol=1e-2)
    assert torch.equal(prefill, triton_out)


@torch.inference_mode()
def test_triton_runner_above_token_limit():
    x, w1, w2, weights, ids = _make_inputs(
        SMALL_BATCH_BF16_MOE_MAX_TOKENS + 1, seed=800
    )
    dispatch = StandardDispatchOutput(x, None, StandardTopKOutput(weights, ids, None))
    qinfo = TritonMoeQuantInfo(w13_weight=w1, w2_weight=w2)
    rcfg = MoeRunnerConfig(
        num_experts=32, num_local_experts=32, top_k=10, inplace=False
    )
    assert _try_small_batch_bf16_moe(dispatch, qinfo, rcfg) is None
    fallback = fused_experts_none_to_triton(dispatch, qinfo, rcfg).hidden_states
    expected = _reference_routed_bf16(x, w1, w2, weights, ids)
    torch.testing.assert_close(fallback, expected, atol=2e-2, rtol=2e-2)


@torch.inference_mode()
def test_triton_runner_unsupported_options():
    x, w1, w2, weights, ids = _make_inputs(4, seed=801)
    topk = StandardTopKOutput(weights, ids, None)
    dispatch = StandardDispatchOutput(x, None, topk)
    qinfo = TritonMoeQuantInfo(w13_weight=w1, w2_weight=w2)
    config = MoeRunnerConfig(
        num_experts=32, num_local_experts=32, top_k=10, inplace=False
    )
    assert _try_small_batch_bf16_moe(dispatch, qinfo, config) is not None

    for option in (
        dict(activation="gelu"),
        dict(no_combine=True),
        dict(apply_router_weight_on_input=True),
    ):
        assert (
            _try_small_batch_bf16_moe(dispatch, qinfo, replace(config, **option))
            is None
        ), option

    biased = TritonMoeQuantInfo(
        w13_weight=w1, w2_weight=w2, b13=w1.new_zeros(w1.shape[:2])
    )
    assert _try_small_batch_bf16_moe(dispatch, biased, config) is None

    half = StandardDispatchOutput(x.half(), None, topk)
    half_weights = TritonMoeQuantInfo(w13_weight=w1.half(), w2_weight=w2.half())
    assert _try_small_batch_bf16_moe(half, half_weights, config) is None

    top1 = StandardTopKOutput(
        weights[:, :1].contiguous(), ids[:, :1].contiguous(), None
    )
    single = StandardDispatchOutput(x, None, top1)
    assert _try_small_batch_bf16_moe(single, qinfo, replace(config, top_k=1)) is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
