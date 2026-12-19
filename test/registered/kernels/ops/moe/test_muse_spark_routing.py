"""Muse Spark MoE routing: fused Triton/JIT backends against the torch reference."""

import pytest
import torch

from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
    fused_post_expert_norm_weighted_sum,
)
from sglang.kernels.ops.moe.muse_spark_routing import (
    FusedMuseSparkRouting,
    fused_muse_spark_routing,
    pack_topk_ids_native,
)
from sglang.kernels.spec import KernelBackend
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _routing_op(num_experts, eps, multiplier, ep_map, num_valid):
    op = FusedMuseSparkRouting(
        expert_bias=0.1 * torch.randn(num_experts, device="cuda"),
        route_scale=2.5,
        router_output_multiplier=multiplier,
        router_score_division_eps=eps,
    )
    if ep_map:
        op.set_local_expert_mapping(
            torch.randperm(num_experts, device="cuda", dtype=torch.int32)
        )
    if num_valid is not None:
        op.set_num_valid_tokens(
            torch.tensor([num_valid], device="cuda", dtype=torch.int32)
        )
    return op


@pytest.mark.parametrize("backend", [KernelBackend.TRITON, KernelBackend.JIT])
@pytest.mark.parametrize("num_tokens", [1, 33, 600])
@pytest.mark.parametrize("num_experts, topk", [(256, 8), (128, 4)])
@pytest.mark.parametrize(
    "eps, multiplier, ep_map, padded",
    [(None, None, False, False), (1e-20, 0.5, True, True)],
)
def test_routing_matches_native(
    backend, num_tokens, num_experts, topk, eps, multiplier, ep_map, padded
):
    torch.manual_seed(num_tokens * num_experts + topk)
    num_valid = max(num_tokens - 3, 0) if padded else None
    op = _routing_op(num_experts, eps, multiplier, ep_map, num_valid)
    logits = torch.randn(num_tokens, num_experts, device="cuda")
    hidden = torch.empty(num_tokens, 1, device="cuda")

    ref_w, ref_ids, ref_packed = op.forward_native(
        hidden, logits, topk, True, want_packed=True
    )
    w, ids, packed = op(hidden, logits, topk, True, want_packed=True, backend=backend)

    assert torch.equal(ids, ref_ids)
    assert torch.equal(packed >> 16, ref_packed >> 16)
    valid = slice(None) if num_valid is None else slice(0, num_valid)
    torch.testing.assert_close(w[valid], ref_w[valid], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("num_tokens", [1, 33, 4096])
@pytest.mark.parametrize(
    "eps, multiplier, ep_map, padded",
    [(1e-20, 0.5, False, False), (None, None, False, False), (1e-15, 3.0, True, True)],
)
def test_jit_routing_matches_triton(num_tokens, eps, multiplier, ep_map, padded):
    torch.manual_seed(num_tokens)
    num_valid = max(num_tokens - 3, 0) if padded else None
    op = _routing_op(256, eps, multiplier, ep_map, num_valid)
    logits = torch.randn(num_tokens, 256, device="cuda")
    hidden = torch.empty(num_tokens, 1, device="cuda")
    triton_w, triton_ids, triton_packed = op(
        hidden, logits, 8, True, want_packed=True, backend=KernelBackend.TRITON
    )
    jit_w, jit_ids, jit_packed = op(
        hidden, logits, 8, True, want_packed=True, backend=KernelBackend.JIT
    )
    assert torch.equal(jit_ids, triton_ids)
    assert torch.equal(jit_packed >> 16, triton_packed >> 16)
    # Padded rows leave the weights unwritten.
    valid = slice(None) if num_valid is None else slice(0, num_valid)
    torch.testing.assert_close(jit_w[valid], triton_w[valid], rtol=1e-6, atol=1e-6)


def _post_expert_reference(x, scores, weight, eps, weight_first, ids):
    f = x.float()
    if ids is not None:
        f = torch.where((ids >= 0).unsqueeze(-1), f, torch.zeros_like(f))
        scores = torch.where(ids >= 0, scores, torch.zeros_like(scores))
    w = weight.float()
    if weight_first:
        f = f * w
        y = f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + eps)
    else:
        y = f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + eps) * w
    return (y * scores.float().unsqueeze(-1)).sum(dim=1)


@pytest.mark.parametrize("num_tokens", [1, 31, 32])
@pytest.mark.parametrize("weight_first", [True, False])
@pytest.mark.parametrize("with_ids", [False, True])
def test_post_expert_finalize_triton(num_tokens, weight_first, with_ids):
    torch.manual_seed(num_tokens)
    topk, hidden = 8, 1024
    x = torch.randn(num_tokens, topk, hidden, device="cuda", dtype=torch.bfloat16)
    scores = torch.rand(num_tokens, topk, device="cuda")
    weight = 1.0 + 0.1 * torch.randn(hidden, device="cuda", dtype=torch.bfloat16)
    ids = None
    if with_ids:
        ids = (
            torch.tensor([0, 1, -1, 2, -1, 3, 0, -1], device="cuda", dtype=torch.int32)
            .expand(num_tokens, -1)
            .clone()
        )
        ids[0].fill_(-1)
        poison = torch.tensor(
            [float("nan"), float("inf")] * (topk // 2), device="cuda"
        ).expand(num_tokens, -1)
        x = torch.where((ids < 0).unsqueeze(-1), poison.unsqueeze(-1), x).to(x.dtype)
        scores = torch.where(ids < 0, poison, scores)
    out = fused_post_expert_norm_weighted_sum(
        x, scores, weight, eps=1e-6, weight_first=weight_first, slot_expert_ids=ids
    )
    ref = _post_expert_reference(x, scores, weight, 1e-6, weight_first, ids)
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)
    assert torch.isfinite(out).all()
    if with_ids:
        assert torch.count_nonzero(out[0]) == 0


@pytest.mark.parametrize("strided_input", ["ids", "weight"])
def test_post_expert_finalize_preserves_input_layout(strided_input):
    """Small-batch finalization respects transposed IDs and sliced norm weights."""
    tokens, topk, hidden = 2, 2, 8
    x = torch.ones((tokens, topk, hidden), device="cuda", dtype=torch.bfloat16)
    scores = torch.ones((tokens, topk), device="cuda")
    ids = torch.tensor([[0, 0], [-1, -1]], device="cuda", dtype=torch.int32)
    weight = torch.ones(hidden, device="cuda", dtype=torch.bfloat16)
    if strided_input == "ids":
        ids = ids.T.contiguous().T
        assert not ids.is_contiguous()
    else:
        weight = torch.arange(1, 2 * hidden + 1, device="cuda", dtype=torch.bfloat16)[
            ::2
        ]
        assert not weight.is_contiguous()
    out = fused_post_expert_norm_weighted_sum(
        x, scores, weight, eps=1e-6, slot_expert_ids=ids
    )
    ref = _post_expert_reference(x, scores, weight, 1e-6, True, ids)
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)
    assert torch.count_nonzero(out[1]) == 0


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_post_expert_fallback_preserves_product_rounding(dtype):
    """Fallback rounds each product before summing and ignores poisoned slots."""
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import (
        finalize_identity_with_post_expert_norm,
    )

    one = torch.ones((), device="cuda", dtype=dtype)
    a = torch.nextafter(one, torch.full_like(one, float("inf")))
    x = torch.empty((2, 3, 1), device="cuda", dtype=dtype)
    x[0, :, 0] = torch.stack((a, -a, torch.full_like(a, float("nan"))))
    x[1, :, 0] = torch.tensor(
        [float("nan"), float("inf"), -float("inf")], device="cuda", dtype=dtype
    )
    scores = torch.empty((2, 3), device="cuda", dtype=dtype)
    scores[0] = torch.stack((a, one, torch.full_like(a, float("nan"))))
    scores[1] = x[1, :, 0]
    ids = torch.tensor([[0, 1, -1], [-1, -1, -1]], device="cuda", dtype=torch.int32)

    out = finalize_identity_with_post_expert_norm(
        expert_outputs=x,
        topk_scores=scores,
        post_expert_norm=torch.nn.Identity(),
        out_dtype=dtype,
        slot_expert_ids=ids,
    )
    expected = torch.stack((a * a, -a)).sum()
    unrounded = (a.float() * a.float() - a.float()).to(dtype)
    assert expected != unrounded
    torch.testing.assert_close(out[0, 0], expected, rtol=0, atol=0)
    assert torch.isfinite(out).all()
    assert torch.count_nonzero(out[1]) == 0


@pytest.mark.parametrize("topk", [3, 6, 8])
@pytest.mark.parametrize("num_experts", [12, 64])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("multiplier", [None, 0.0, 1.5])
@pytest.mark.parametrize("eps", [None, 1e-6])
def test_fused_muse_spark_routing_dtypes_and_non_pow2_topk(
    topk, num_experts, dtype, multiplier, eps
):
    """Direct fused_muse_spark_routing supports fp32/bf16/fp16, non-pow2 topk
    and num_experts, and multiplier == 0.0."""
    torch.manual_seed(0)
    num_tokens = 16
    bias = torch.linspace(-0.5, 0.5, num_experts, dtype=torch.float32, device="cuda")
    op = FusedMuseSparkRouting(
        expert_bias=bias,
        route_scale=2.5,
        router_output_multiplier=multiplier,
        router_score_division_eps=eps,
    )
    logits = torch.randn(num_tokens, num_experts, dtype=dtype, device="cuda")
    hidden = torch.empty(num_tokens, 1, device="cuda")

    got_w, got_ids, got_packed = fused_muse_spark_routing(
        logits,
        bias,
        topk=topk,
        route_scale=2.5,
        router_output_multiplier=multiplier,
        router_score_division_eps=eps,
    )
    ref_w, ref_ids = op.forward_native(hidden, logits.float(), topk, True)

    assert got_packed is None
    assert torch.equal(got_ids, ref_ids)
    torch.testing.assert_close(got_w, ref_w, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("topk", [3, 6, 8])
@pytest.mark.parametrize("num_valid", [0, 3, 8])
def test_non_pow2_topk_with_num_valid_tokens_and_packed(topk, num_valid):
    """Padded rows (>= num_valid_tokens) work for non-power-of-two topk, emit
    topk_id=-1 and packed=-1<<16, leave preallocated weights and trailing buffer
    columns untouched, and match full packed words on valid rows including
    experts remapped to -1."""
    torch.manual_seed(1)
    num_tokens, num_experts = 8, 20
    logits = torch.randn(num_tokens, num_experts, dtype=torch.bfloat16, device="cuda")
    bias = torch.randn(num_experts, dtype=torch.float32, device="cuda")
    local_map = torch.full((num_experts,), -1, dtype=torch.int32, device="cuda")
    local_map[:10] = torch.arange(10, dtype=torch.int32, device="cuda")
    num_valid_t = torch.tensor(num_valid, dtype=torch.int32, device="cuda")

    weight_sentinel = 9.5
    id_sentinel = 77
    backing_w = torch.full(
        (num_tokens, topk + 2), weight_sentinel, dtype=torch.float32, device="cuda"
    )
    backing_ids = torch.full(
        (num_tokens, topk + 2), id_sentinel, dtype=torch.int32, device="cuda"
    )

    got_w, got_ids, got_packed = fused_muse_spark_routing(
        logits,
        bias,
        topk=topk,
        route_scale=1.75,
        router_score_division_eps=1e-6,
        topk_weights=backing_w,
        topk_ids=backing_ids,
        local_expert_mapping=local_map,
        num_valid_tokens=num_valid_t,
        want_packed=True,
    )
    op = FusedMuseSparkRouting(
        expert_bias=bias,
        route_scale=1.75,
        router_score_division_eps=1e-6,
    )
    op.set_local_expert_mapping(local_map)
    op.set_num_valid_tokens(num_valid_t)
    ref_w, ref_ids, _ = op.forward_native(
        torch.empty(num_tokens, 1, device="cuda"),
        logits.float(),
        topk,
        True,
        want_packed=True,
    )

    assert got_packed is not None
    assert torch.equal(got_ids, ref_ids)
    assert (backing_ids[:, topk:] == id_sentinel).all()
    assert (backing_w[:, topk:] == weight_sentinel).all()
    if num_valid > 0:
        torch.testing.assert_close(
            got_w[:num_valid], ref_w[:num_valid], atol=1e-4, rtol=1e-4
        )
        expected_packed_valid = pack_topk_ids_native(
            ref_ids[:num_valid], got_w[:num_valid]
        )
        assert torch.equal(got_packed[:num_valid], expected_packed_valid)
    if num_valid < num_tokens:
        assert (got_ids[num_valid:] == -1).all()
        assert (got_packed[num_valid:] == (-1 << 16)).all()
        assert (got_w[num_valid:] == weight_sentinel).all()


@pytest.mark.parametrize("backend", [KernelBackend.TRITON, KernelBackend.JIT])
@pytest.mark.parametrize("topk", [6, 8])
@pytest.mark.parametrize("eps", [None, 0.0])
def test_zero_score_sum_returns_zero_without_nan(backend, topk, eps):
    """Underflowing sigmoid scores (score_sum == 0) emit 0.0, not NaN, across
    both Triton and CUDA JIT backends."""
    num_tokens, num_experts = 4, 64
    logits = torch.full(
        (num_tokens, num_experts), -100.0, dtype=torch.float32, device="cuda"
    )
    bias = torch.arange(num_experts, dtype=torch.float32, device="cuda") * 0.01
    hidden = torch.empty(num_tokens, 1, device="cuda")
    op = FusedMuseSparkRouting(
        expert_bias=bias,
        route_scale=2.0,
        router_score_division_eps=eps,
    )

    ref_w, ref_ids, ref_packed = op.forward_native(
        hidden, logits, topk, True, want_packed=True
    )
    got_w, got_ids, got_packed = op(
        hidden, logits, topk, True, want_packed=True, backend=backend
    )

    assert torch.isfinite(ref_w).all()
    assert torch.equal(ref_w, torch.zeros_like(ref_w))
    assert torch.isfinite(got_w).all()
    assert torch.equal(got_w, torch.zeros_like(got_w))
    assert torch.equal(got_ids, ref_ids)
    assert torch.equal(got_packed, ref_packed)


@pytest.mark.parametrize("backend", [KernelBackend.TRITON, KernelBackend.JIT])
@pytest.mark.parametrize("topk", [6, 8])
def test_negative_mapped_expert_packed_word_parity(backend, topk):
    """Valid tokens whose selected experts map to -1 under EP must zero the
    packed bf16 weight bits consistently across native, Triton, and JIT."""
    torch.manual_seed(7)
    num_tokens, num_experts = 8, 64
    logits = torch.randn(num_tokens, num_experts, dtype=torch.float32, device="cuda")
    bias = torch.randn(num_experts, dtype=torch.float32, device="cuda")
    # Map odd experts to -1 so valid rows contain both local and non-local ids.
    local_map = torch.where(
        torch.arange(num_experts, device="cuda") % 2 == 0,
        torch.arange(num_experts, device="cuda", dtype=torch.int32) // 2,
        torch.full((num_experts,), -1, dtype=torch.int32, device="cuda"),
    )
    hidden = torch.empty(num_tokens, 1, device="cuda")
    op = FusedMuseSparkRouting(
        expert_bias=bias,
        route_scale=2.5,
        router_score_division_eps=1e-6,
    )
    op.set_local_expert_mapping(local_map)

    ref_w, ref_ids, ref_packed = op.forward_native(
        hidden, logits, topk, True, want_packed=True
    )
    got_w, got_ids, got_packed = op(
        hidden, logits, topk, True, want_packed=True, backend=backend
    )

    assert (got_ids == -1).any()
    assert torch.equal(got_ids, ref_ids)
    torch.testing.assert_close(got_w, ref_w, rtol=1e-5, atol=1e-6)
    expected_packed = pack_topk_ids_native(ref_ids, got_w)
    assert torch.equal(got_packed, expected_packed)
    assert (got_packed[got_ids < 0] == (-1 << 16)).all()


@pytest.mark.parametrize("topk", [6, 8])
def test_bf16_multiplier_near_cutoff_parity(topk):
    """Native, forward_triton, and direct BF16 fused_muse_spark_routing must
    agree on expert selection near a top-k cutoff when router_output_multiplier
    is set (cast to fp32 before multiplying)."""
    num_experts = 16
    logits = torch.full((1, num_experts), -10.0, dtype=torch.bfloat16, device="cuda")
    bias = torch.zeros(num_experts, dtype=torch.float32, device="cuda")
    # Fill topk - 1 strictly descending guaranteed winners well above the cutoff.
    logits[0, : topk - 1] = torch.linspace(
        6.0, 4.0, topk - 1, dtype=torch.bfloat16, device="cuda"
    )
    # Candidate A: bf16(1.0078125) * 0.75 = 0.755859375 in fp32 (sigmoid ~ 0.680454)
    # vs bf16(0.7578125) if multiplied before casting (sigmoid ~ 0.680878).
    # Competing Candidate B sits at biased score 0.68065 between the two.
    logits[0, topk - 1] = torch.tensor(1.0078125, dtype=torch.bfloat16, device="cuda")
    logits[0, topk] = torch.tensor(0.0, dtype=torch.bfloat16, device="cuda")
    bias[topk] = 0.68065 - 0.5  # sigmoid(0.0) + bias = 0.68065

    op = FusedMuseSparkRouting(
        expert_bias=bias,
        route_scale=2.5,
        router_output_multiplier=0.75,
        router_score_division_eps=1e-6,
    )
    hidden = torch.empty(1, 1, device="cuda")
    ref_w, ref_ids = op.forward_native(hidden, logits, topk, True)
    triton_w, triton_ids = op(hidden, logits, topk, True, backend=KernelBackend.TRITON)
    direct_w, direct_ids, _ = fused_muse_spark_routing(
        logits,
        bias,
        topk=topk,
        route_scale=2.5,
        router_output_multiplier=0.75,
        router_score_division_eps=1e-6,
    )

    # Under fp32 multiply-after-cast, Candidate B (0.68065) beats Candidate A (~0.68045).
    assert ref_ids[0, topk - 1].item() == topk
    assert torch.equal(triton_ids, ref_ids)
    assert torch.equal(direct_ids, ref_ids)
    torch.testing.assert_close(triton_w, ref_w, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(direct_w, ref_w, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("topk", [6, 8])
def test_empty_batch_returns_empty(topk):
    gating_output = torch.empty((0, 16), dtype=torch.bfloat16, device="cuda")
    bias = torch.zeros(16, dtype=torch.float32, device="cuda")
    got_w, got_ids, got_packed = fused_muse_spark_routing(
        gating_output, bias, topk=topk, route_scale=1.0, want_packed=True
    )
    assert got_w.shape == (0, topk)
    assert got_ids.shape == (0, topk)
    assert got_packed is not None and got_packed.shape == (0, topk)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
