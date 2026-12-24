import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.moe.fused_router_gate import (
    can_use_fused_fp32_router_gate,
    fused_fp32_router_gate,
)
from sglang.srt.layers.moe.topk import biased_grouped_topk_impl
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")

_SM90_SKIP = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0),
    reason="fused_fp32_router_gate requires CUDA SM90+",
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
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(cg_idx, ref_idx)
    torch.testing.assert_close(cg_w, ref_w, rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
