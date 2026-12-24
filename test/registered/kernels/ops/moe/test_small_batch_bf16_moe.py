# SPDX-License-Identifier: Apache-2.0
"""Numerical parity, routing edge-case, CUDA graph, and dispatch tests for small-batch BF16 MoE."""

import sys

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
from sglang.srt.runtime_context import get_parallel
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=45, stage="base-b", runner_config="1-gpu-small")

if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
get_parallel().override_permanently(tp_group=None)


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
    x = (
        torch.randn(
            (tokens, hidden_size), dtype=torch.bfloat16, device="cuda", generator=gen
        )
        * 0.25
    )
    w1 = (
        torch.randn(
            (num_experts, 2 * inter_size, hidden_size),
            dtype=torch.bfloat16,
            device="cuda",
            generator=gen,
        )
        * 0.05
    )
    w2 = (
        torch.randn(
            (num_experts, hidden_size, inter_size),
            dtype=torch.bfloat16,
            device="cuda",
            generator=gen,
        )
        * 0.05
    )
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


@pytest.mark.parametrize("tokens", [1, 2, 3, 4, 6, 8, 12, 16])
@pytest.mark.parametrize("routing", ["uniform", "skewed", "duplicate_within_token"])
@torch.inference_mode()
def test_small_batch_bf16_moe_parity(tokens: int, routing: str):
    x, w1, w2, weights, ids = _make_inputs(
        tokens,
        hidden_size=512,
        inter_size=128,
        num_experts=32,
        top_k=10,
        routing=routing,
        seed=100 + tokens,
    )
    assert can_use_small_batch_bf16_moe(x, w1, w2, weights, ids)
    actual = small_batch_bf16_moe(x, w1, w2, weights, ids)
    expected = _reference_routed_bf16(x, w1, w2, weights, ids)
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)

    # Determinism across repeated launches and inplace equivalence.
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
        top_k=10,
        routing="uniform",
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
        hidden_size=512,
        inter_size=256,
        num_experts=32,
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
        hidden_size=512,
        inter_size=128,
        num_experts=32,
        top_k=10,
        seed=400 + tokens,
    )
    ids[0, 3] = -1
    ids[0, 7] = 32  # out-of-range / non-local expert
    if tokens > 1:
        ids[-1] = -1
    actual = small_batch_bf16_moe(x, w1, w2, weights, ids)
    expected = _reference_routed_bf16(x, w1, w2, weights, ids)
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)

    # All routes dropped -> exact zeros.
    ids.fill_(-1)
    all_dropped = small_batch_bf16_moe(x, w1, w2, weights, ids)
    assert torch.equal(all_dropped, torch.zeros_like(x))


@pytest.mark.parametrize("tokens", [1, 4, 8, 16])
@torch.inference_mode()
def test_small_batch_bf16_moe_cuda_graph(tokens: int):
    x, w1, w2, weights, ids = _make_inputs(
        tokens,
        hidden_size=512,
        inter_size=128,
        num_experts=32,
        top_k=10,
        seed=500 + tokens,
    )
    expected = small_batch_bf16_moe(x, w1, w2, weights, ids)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        captured = small_batch_bf16_moe(x, w1, w2, weights, ids)
    g.replay()
    assert torch.equal(captured, expected)

    # Mutate inputs in-place and replay to verify zero captured-data staleness.
    x2, _, _, weights2, ids2 = _make_inputs(
        tokens,
        hidden_size=512,
        inter_size=128,
        num_experts=32,
        top_k=10,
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
def test_triton_runner_dispatches_small_batch_bf16_moe(tokens: int, monkeypatch):
    from sglang.kernels.ops.moe import small_batch_bf16_moe as mod

    x, w1, w2, weights, ids = _make_inputs(
        tokens,
        hidden_size=512,
        inter_size=128,
        num_experts=32,
        top_k=10,
        seed=700 + tokens,
    )
    called = []
    orig = mod.small_batch_bf16_moe

    def spy(*args, **kwargs):
        called.append(args[0].shape[0])
        return orig(*args, **kwargs)

    monkeypatch.setattr(mod, "small_batch_bf16_moe", spy)
    out = fused_experts_none_to_triton(
        StandardDispatchOutput(
            hidden_states=x,
            hidden_states_scale=None,
            topk_output=StandardTopKOutput(weights, ids, None),
        ),
        TritonMoeQuantInfo(w13_weight=w1, w2_weight=w2),
        MoeRunnerConfig(num_experts=32, num_local_experts=32, top_k=10, inplace=False),
    )
    assert called == [tokens]
    expected = _reference_routed_bf16(x, w1, w2, weights, ids)
    torch.testing.assert_close(out.hidden_states, expected, atol=2e-2, rtol=2e-2)


@torch.inference_mode()
def test_triton_runner_fallback_outside_supported_envelope():
    # Tokens > MAX_TOKENS falls back to standard Triton MoE.
    over_m = SMALL_BATCH_BF16_MOE_MAX_TOKENS + 1
    x, w1, w2, weights, ids = _make_inputs(
        over_m, hidden_size=512, inter_size=128, num_experts=32, top_k=10, seed=800
    )
    dispatch = StandardDispatchOutput(
        hidden_states=x,
        hidden_states_scale=None,
        topk_output=StandardTopKOutput(weights, ids, None),
    )
    qinfo = TritonMoeQuantInfo(w13_weight=w1, w2_weight=w2)
    rcfg = MoeRunnerConfig(
        num_experts=32, num_local_experts=32, top_k=10, inplace=False
    )
    assert _try_small_batch_bf16_moe(dispatch, qinfo, rcfg) is None
    # Verify fallback still executes cleanly end-to-end.
    fallback_out = fused_experts_none_to_triton(dispatch, qinfo, rcfg).hidden_states
    expected = _reference_routed_bf16(x, w1, w2, weights, ids)
    torch.testing.assert_close(fallback_out, expected, atol=2e-2, rtol=2e-2)

    # Unsupported runner / quant / activation / top_k options must return None.
    x1, w1, w2, weights1, ids1 = _make_inputs(
        4, hidden_size=512, inter_size=128, num_experts=32, top_k=10, seed=801
    )
    d1 = StandardDispatchOutput(x1, None, StandardTopKOutput(weights1, ids1, None))
    assert (
        _try_small_batch_bf16_moe(
            d1,
            qinfo,
            MoeRunnerConfig(num_experts=32, num_local_experts=32, activation="gelu"),
        )
        is None
    )
    assert (
        _try_small_batch_bf16_moe(
            d1,
            qinfo,
            MoeRunnerConfig(num_experts=32, num_local_experts=32, no_combine=True),
        )
        is None
    )
    assert (
        _try_small_batch_bf16_moe(
            d1,
            qinfo,
            MoeRunnerConfig(
                num_experts=32, num_local_experts=32, apply_router_weight_on_input=True
            ),
        )
        is None
    )
    b13 = torch.zeros((32, 256), dtype=torch.bfloat16, device="cuda")
    assert (
        _try_small_batch_bf16_moe(
            d1, TritonMoeQuantInfo(w13_weight=w1, w2_weight=w2, b13=b13), rcfg
        )
        is None
    )
    # fp16 falls back cleanly.
    d_fp16 = StandardDispatchOutput(
        x1.half(), None, StandardTopKOutput(weights1, ids1, None)
    )
    assert (
        _try_small_batch_bf16_moe(
            d_fp16, TritonMoeQuantInfo(w13_weight=w1.half(), w2_weight=w2.half()), rcfg
        )
        is None
    )
    # top_k == 1 falls back cleanly.
    d_k1 = StandardDispatchOutput(
        x1,
        None,
        StandardTopKOutput(
            weights1[:, :1].contiguous(), ids1[:, :1].contiguous(), None
        ),
    )
    assert _try_small_batch_bf16_moe(d_k1, qinfo, rcfg) is None


@pytest.mark.parametrize("tokens", [1, 4, 8])
@torch.inference_mode()
def test_qwen35_mtp_moe_with_shared_expert_and_gate(tokens: int):
    """Preserve separate shared expert + sigmoid gate + routed weighted sum."""
    hidden_size, inter_size, num_experts, top_k = 512, 128, 32, 10
    x, w1, w2, weights, ids = _make_inputs(
        tokens,
        hidden_size=hidden_size,
        inter_size=inter_size,
        num_experts=num_experts,
        top_k=top_k,
        seed=900 + tokens,
    )
    gen = torch.Generator(device="cuda").manual_seed(950 + tokens)
    shared_w13 = (
        torch.randn(
            (2 * inter_size, hidden_size),
            dtype=torch.bfloat16,
            device="cuda",
            generator=gen,
        )
        * 0.05
    )
    shared_w2 = (
        torch.randn(
            (hidden_size, inter_size),
            dtype=torch.bfloat16,
            device="cuda",
            generator=gen,
        )
        * 0.05
    )
    shared_gate_w = (
        torch.randn(
            (1, hidden_size), dtype=torch.bfloat16, device="cuda", generator=gen
        )
        * 0.05
    )

    def _shared_branch(inp: torch.Tensor) -> torch.Tensor:
        gu = F.linear(inp, shared_w13)
        gate, up = gu.chunk(2, dim=-1)
        se_out = F.linear(F.silu(gate) * up, shared_w2)
        return F.sigmoid(F.linear(inp, shared_gate_w)) * se_out

    topk_out = StandardTopKOutput(weights, ids, None)
    rcfg = MoeRunnerConfig(
        num_experts=num_experts,
        num_local_experts=num_experts,
        top_k=top_k,
        inplace=False,
    )
    qinfo = TritonMoeQuantInfo(w13_weight=w1, w2_weight=w2)
    shared = _shared_branch(x)
    ref_total = fused_experts(x, w1, w2, topk_out, rcfg) + shared
    opt_total = (
        fused_experts_none_to_triton(
            StandardDispatchOutput(x, None, topk_out), qinfo, rcfg
        ).hidden_states
        + shared
    )
    torch.testing.assert_close(opt_total, ref_total, atol=1e-2, rtol=1e-2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
