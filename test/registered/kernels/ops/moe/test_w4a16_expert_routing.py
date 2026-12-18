"""w4a16_expert_routing must match the stable-argsort torch routing it replaces."""

import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=25, stage="base-a-jit-kernel-unit", runner_config="amd")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a GPU for the Triton kernel"
)


def _torch_routing(topk_ids, topk_weights, num_experts):
    flat = topk_ids.reshape(-1).to(torch.int64)
    flat = torch.where(flat >= 0, flat, num_experts)
    combine = torch.argsort(flat, stable=True).to(torch.int32)
    gather = torch.div(combine, topk_ids.shape[-1], rounding_mode="trunc")
    counts = torch.zeros(num_experts + 1, dtype=torch.int32, device=flat.device)
    counts.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.int32))
    gammas = topk_weights.reshape(-1).to(torch.float32)[combine]
    return combine, gather, gammas, counts


@pytest.mark.parametrize("num_experts", [128, 8])
@pytest.mark.parametrize("num_tokens", [1, 3, 16, 64, 255, 1024])
@pytest.mark.parametrize("top_k", [4, 8])
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("weights_dtype", [torch.float32, torch.bfloat16])
def test_matches_torch_routing(
    num_experts, num_tokens, top_k, ids_dtype, weights_dtype
):
    from sglang.kernels.ops.moe.w4a16_expert_routing import (
        MAX_SLOTS,
        can_use_w4a16_expert_routing,
        w4a16_expert_routing,
    )

    g = torch.Generator(device="cuda").manual_seed(num_tokens * top_k)
    logits = torch.randn(num_tokens, num_experts, device="cuda", generator=g)
    topk_weights, topk_ids = torch.topk(logits.softmax(-1), top_k, dim=-1)
    topk_ids = topk_ids.to(ids_dtype)
    topk_weights = topk_weights.to(weights_dtype)
    if num_tokens > 1:
        topk_ids[1, 0] = -1  # an expert on another EP rank
        topk_ids[-1] = -1  # a token routed only to other ranks
    fits = num_tokens * top_k <= MAX_SLOTS
    assert can_use_w4a16_expert_routing(topk_ids) == fits
    if not fits:
        return

    got = w4a16_expert_routing(topk_ids, topk_weights, num_experts)
    expected = _torch_routing(topk_ids, topk_weights, num_experts)
    for name, a, b in zip(("combine", "gather", "gammas", "counts"), got, expected):
        assert torch.equal(a, b), name


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
