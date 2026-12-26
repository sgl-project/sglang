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


def _routing_inputs(num_tokens, top_k, num_experts, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.randn(num_tokens, num_experts, device="cuda", generator=g)
    topk_weights, topk_ids = torch.topk(logits.softmax(-1), top_k, dim=-1)
    topk_ids = topk_ids.to(torch.int32)
    if num_tokens > 1:
        topk_ids[1, 0] = -1  # an expert on another EP rank
        topk_ids[-1] = -1  # a token routed only to other ranks
    return topk_ids, topk_weights


def test_production_dispatch_spy(monkeypatch):
    """The production Triton/PyTorch switch (_route_w4a16_experts) must pick the
    right path per arch and slot count, and both paths must equal the stable-sort
    reference. Spying the fused call catches a dropped size guard: at top-4,
    1024 tokens = 4096 slots fits (Triton on gfx942), 1025 = 4100 overflows
    (PyTorch), and consumer RDNA stays on PyTorch even at 4096 slots.
    """
    import sglang.kernels.ops.moe.w4a16_expert_routing as routing
    from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4_moe import (
        _route_w4a16_experts,
    )

    calls = {"n": 0}
    real = routing.w4a16_expert_routing

    def _spy(topk_ids, topk_weights, num_experts):
        calls["n"] += 1
        return real(topk_ids, topk_weights, num_experts)

    monkeypatch.setattr(routing, "w4a16_expert_routing", _spy)

    num_experts, top_k = 128, 4
    for arch, num_tokens, expect_triton in (
        ("gfx942", 1024, True),
        ("gfx942", 1025, False),
        ("gfx1200", 1024, False),
    ):
        topk_ids, topk_weights = _routing_inputs(
            num_tokens, top_k, num_experts, seed=num_tokens
        )
        before = calls["n"]
        got = _route_w4a16_experts(arch, topk_ids, topk_weights, num_experts)
        used_triton = calls["n"] > before
        assert used_triton == expect_triton, (arch, num_tokens, used_triton)
        expected = _torch_routing(topk_ids, topk_weights, num_experts)
        for name, a, b in zip(("combine", "gather", "gammas", "counts"), got, expected):
            assert torch.equal(a, b), (arch, num_tokens, name)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
