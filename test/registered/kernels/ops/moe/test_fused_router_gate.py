import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import sglang.srt.models.deepseek_v2 as deepseek_v2_mod
from sglang.kernels.ops.moe.fused_router_gate import (
    can_use_fused_fp32_router_gate,
    fused_fp32_router_gate,
    is_supported_fused_fp32_router_gate_arch,
)
from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.layers.moe.topk import TopK, TopKOutputFormat, biased_grouped_topk_impl
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.models.deepseek_v2 import DeepseekV2MoE
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")

_SM90_SKIP = pytest.mark.skipif(
    not is_supported_fused_fp32_router_gate_arch(),
    reason="fused_fp32_router_gate requires NVIDIA CUDA SM9x/SM10x/SM12x",
)


@_SM90_SKIP
@pytest.mark.parametrize("m", [1, 8, 32, 64])
@pytest.mark.parametrize(
    "params",
    [
        (256, 6144, 1, 1, 8),  # GLM-5.2
        (256, 7168, 8, 4, 8),  # DeepSeek-V3/R1
        (288, 6144, 1, 1, 8),  # Non-pow2 experts (ungrouped)
    ],
)
@pytest.mark.parametrize("scale", [1.0, 2.5])
def test_fused_fp32_router_gate_parity(m, params, scale):
    num_experts, hidden_size, num_group, topk_group, top_k = params
    torch.manual_seed(m + num_experts)
    x = torch.randn(m, hidden_size, device="cuda", dtype=torch.bfloat16) * 0.5
    w = torch.randn(num_experts, hidden_size, device="cuda", dtype=torch.float32) * 0.02
    bias = (torch.randn(num_experts, device="cuda", dtype=torch.float32) - 0.5) * 0.2

    assert can_use_fused_fp32_router_gate(
        x, w, bias, top_k=top_k, num_expert_group=num_group, topk_group=topk_group
    )
    w_out, idx_out = fused_fp32_router_gate(
        x,
        w,
        bias,
        top_k=top_k,
        renormalize=True,
        routed_scaling_factor=scale,
        num_expert_group=num_group,
        topk_group=topk_group,
    )
    logits = F.linear(x.float(), w)
    ref_w, ref_idx = biased_grouped_topk_impl(
        x,
        logits,
        bias,
        topk=top_k,
        renormalize=True,
        num_expert_group=num_group,
        topk_group=topk_group,
        routed_scaling_factor=scale,
        apply_routed_scaling_factor_on_output=True,
    )
    assert idx_out.dtype == torch.int32 and w_out.dtype == torch.float32
    assert torch.equal(
        idx_out.sort(dim=-1).values, ref_idx.to(torch.int32).sort(dim=-1).values
    )
    got_scatter = torch.zeros(m, num_experts, device="cuda", dtype=torch.float32)
    ref_scatter = torch.zeros_like(got_scatter)
    got_scatter.scatter_(1, idx_out.long(), w_out)
    ref_scatter.scatter_(1, ref_idx.long(), ref_w)
    torch.testing.assert_close(got_scatter, ref_scatter, rtol=1e-3, atol=5e-4)


@_SM90_SKIP
def test_can_use_fused_fp32_router_gate_guards():
    x = torch.randn(8, 6144, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(256, 6144, device="cuda", dtype=torch.float32)
    b = torch.randn(256, device="cuda", dtype=torch.float32)
    assert can_use_fused_fp32_router_gate(x, w, b, top_k=8)
    assert not can_use_fused_fp32_router_gate(
        torch.randn(65, 6144, device="cuda", dtype=torch.bfloat16), w, b, top_k=8
    )
    assert not can_use_fused_fp32_router_gate(x, w.bfloat16(), b, top_k=8)
    assert not can_use_fused_fp32_router_gate(x.float(), w, b, top_k=8)
    assert not can_use_fused_fp32_router_gate(
        x,
        torch.randn(288, 6144, device="cuda", dtype=torch.float32),
        torch.randn(288, device="cuda", dtype=torch.float32),
        top_k=8,
        num_expert_group=8,
        topk_group=4,
    )


@_SM90_SKIP
def test_fused_fp32_router_gate_cuda_graph():
    torch.manual_seed(0)
    x = torch.randn(16, 7168, device="cuda", dtype=torch.bfloat16) * 0.5
    w = torch.randn(256, 7168, device="cuda", dtype=torch.float32) * 0.02
    bias = torch.randn(256, device="cuda", dtype=torch.float32) * 0.1
    kwargs = dict(top_k=8, num_expert_group=8, topk_group=4, routed_scaling_factor=2.5)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        ref_w, ref_idx = fused_fp32_router_gate(x, w, bias, **kwargs)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cg_w, cg_idx = fused_fp32_router_gate(x, w, bias, **kwargs)
    x.mul_(-1.0)
    ref_w, ref_idx = fused_fp32_router_gate(x, w, bias, **kwargs)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(cg_idx, ref_idx)
    torch.testing.assert_close(cg_w, ref_w, rtol=0, atol=0)


@_SM90_SKIP
def test_fused_fp32_router_gate_edges():
    torch.manual_seed(7)
    x = torch.randn(8, 6144, device="cuda", dtype=torch.bfloat16) * 0.5
    w = torch.randn(288, 6144, device="cuda", dtype=torch.float32) * 0.02
    bias_bf16 = (torch.randn(288, device="cuda", dtype=torch.bfloat16) - 0.5) * 0.2
    logits = F.linear(x.float(), w)
    for top_k in (1, 2, 4):
        w_out, idx_out = fused_fp32_router_gate(
            x, w, bias_bf16, top_k=top_k, renormalize=False, routed_scaling_factor=2.5
        )
        ref_w, ref_idx = biased_grouped_topk_impl(
            x,
            logits,
            bias_bf16,
            topk=top_k,
            renormalize=False,
            num_expert_group=1,
            topk_group=1,
            routed_scaling_factor=2.5,
            apply_routed_scaling_factor_on_output=True,
        )
        assert torch.equal(
            idx_out.sort(-1).values, ref_idx.to(torch.int32).sort(-1).values
        )
        got = torch.zeros(8, 288, device="cuda").scatter_(1, idx_out.long(), w_out)
        ref = torch.zeros_like(got).scatter_(1, ref_idx.long(), ref_w)
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)

    # -0.0 == +0.0 tie-break (lowest expert ID wins) and NaN / non-pow2 bounds
    z_x = torch.zeros(1, 6144, device="cuda", dtype=torch.bfloat16)
    z_w = torch.zeros(288, 6144, device="cuda", dtype=torch.float32)
    tie_b = torch.full((288,), -1.0, device="cuda", dtype=torch.float32)
    tie_b[0], tie_b[1] = -0.5, -0.5  # choice = sigmoid(0) - 0.5 = 0.0
    _, tie_idx = fused_fp32_router_gate(z_x, z_w, tie_b, top_k=2)
    assert tie_idx[0].tolist() == [0, 1]

    nan_b = torch.full((288,), float("-nan"), device="cuda", dtype=torch.float32)
    _, nan_idx = fused_fp32_router_gate(z_x, z_w, nan_b, top_k=8)
    assert int(nan_idx.min()) >= 0 and int(nan_idx.max()) < 288

    one_nan_b = torch.zeros(288, device="cuda", dtype=torch.float32)
    one_nan_b[0] = float("nan")
    one_w, one_idx = fused_fp32_router_gate(z_x, z_w, one_nan_b, top_k=8)
    assert 0 not in one_idx[0].tolist() and torch.isfinite(one_w).all()

    # Grouped topk_group=1, top_k=1 path
    gx = torch.randn(4, 6144, device="cuda", dtype=torch.bfloat16) * 0.5
    gw = torch.randn(256, 6144, device="cuda", dtype=torch.float32) * 0.02
    gb = torch.randn(256, device="cuda", dtype=torch.float32) * 0.1
    gw_out, gi_out = fused_fp32_router_gate(
        gx, gw, gb, top_k=1, num_expert_group=8, topk_group=1
    )
    rw1, ri1 = biased_grouped_topk_impl(
        gx,
        F.linear(gx.float(), gw),
        gb,
        topk=1,
        renormalize=True,
        num_expert_group=8,
        topk_group=1,
    )
    assert torch.equal(gi_out, ri1.to(torch.int32))
    torch.testing.assert_close(gw_out, rw1, rtol=1e-4, atol=1e-4)


@_SM90_SKIP
def test_deepseek_v2_try_fused_fp32_gate_topk_forward_context(monkeypatch):
    torch.manual_seed(3)
    x = torch.randn(4, 6144, device="cuda", dtype=torch.bfloat16) * 0.5
    w = torch.randn(256, 6144, device="cuda", dtype=torch.float32) * 0.02
    bias = (torch.randn(256, device="cuda", dtype=torch.float32) - 0.5) * 0.2
    fake_exec = SimpleNamespace(
        deterministic=SimpleNamespace(enable_deterministic_inference=False)
    )
    monkeypatch.setattr(deepseek_v2_mod, "get_exec", lambda: fake_exec)
    topk = TopK(
        top_k=8,
        layer_id=0,
        is_draft=False,
        scoring_func="sigmoid",
        correction_bias=bias,
        renormalize=True,
        routed_scaling_factor=2.5,
        apply_routed_scaling_factor_on_output=True,
        output_format=TopKOutputFormat.STANDARD,
        shared_experts=SharedExpertsConfig(),
    )
    monkeypatch.setattr(topk, "routing_inputs", lambda: (None, None))
    stub = SimpleNamespace(is_hash=False, gate=SimpleNamespace(weight=w), topk=topk)
    stub._fused_fp32_gate_cfg = DeepseekV2MoE._init_fused_fp32_gate_cfg(stub)
    with forward_context(
        ForwardContext(attn_backend=None, moe_dp_real_rows=lambda: None)
    ):
        out = DeepseekV2MoE._try_fused_fp32_gate_topk(stub, x)
        assert out is not None and out.topk_ids.shape == (4, 8)
    dp_rows = torch.tensor([4], device="cuda", dtype=torch.int32)
    with forward_context(
        ForwardContext(attn_backend=None, moe_dp_real_rows=lambda: dp_rows)
    ):
        assert DeepseekV2MoE._try_fused_fp32_gate_topk(stub, x) is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
