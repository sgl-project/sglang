"""Triton routing must match independent math and supported production routes."""

from __future__ import annotations

import sys
import unittest.mock
from typing import Optional, Tuple

import pytest
import torch

from sglang.kernels.jit.utils import get_ci_test_range
from sglang.kernels.ops.moe import moe_fused_gate as moe_fused_gate_mod
from sglang.kernels.ops.moe.map_local_experts import map_topk_ids_to_local_experts
from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=45, stage="base-a-jit-kernel-unit", runner_config="amd")

DEVICE = "cuda"


def _scatter_by_expert(
    weights: torch.Tensor, indices: torch.Tensor, num_columns: int
) -> torch.Tensor:
    """Scatter (weight, id) pairs into a dense ``[M, num_columns]`` tensor.

    Makes the comparison independent of the per-row slot order, so the test does
    not depend on how ties between equal scores are broken.
    """
    dense = torch.zeros(
        (weights.shape[0], num_columns), dtype=torch.float32, device=weights.device
    )
    dense.scatter_(1, indices.long(), weights.float())
    return dense


def _reference_gate(
    scores: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    scoring_func: str,
    num_fused_shared_experts: int,
    renormalize: bool,
    routed_scaling_factor: float,
    apply_routed_scaling_factor_on_output: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Definition-based eager reference for the fused-gate semantics."""
    if scoring_func == "sigmoid":
        activated = scores.sigmoid()
    else:
        activated = torch.nn.functional.softplus(scores).sqrt()

    biased = activated + bias.unsqueeze(0)
    num_experts = scores.size(1)
    num_routed = topk - num_fused_shared_experts

    # Top-k_routed by biased score; lowest expert id wins on ties (matches kernel).
    bs = biased.size(0)
    work = biased.clone()
    arange = torch.arange(num_experts, device=scores.device).unsqueeze(0)
    routed_idx = torch.empty(bs, num_routed, dtype=torch.int32, device=scores.device)
    routed_wgt = torch.empty(bs, num_routed, dtype=torch.float32, device=scores.device)
    for k in range(num_routed):
        vals, _ = work.max(dim=1, keepdim=True)
        lane = torch.where(work == vals, arange, num_experts + 1)
        winner = lane.min(dim=1).values.to(torch.int32)
        routed_idx[:, k] = winner
        routed_wgt[:, k] = activated.gather(1, winner.long().unsqueeze(1)).squeeze(1)
        work.scatter_(1, winner.long().unsqueeze(1), float("-inf"))

    routed_sum = routed_wgt.sum(dim=1, keepdim=True)
    if renormalize:
        norm = torch.where(routed_sum > 0.0, routed_sum, torch.ones_like(routed_sum))
        routed_wgt = routed_wgt / norm
    if apply_routed_scaling_factor_on_output:
        routed_wgt = routed_wgt * routed_scaling_factor
    weights = torch.empty(bs, topk, dtype=torch.float32, device=scores.device)
    indices = torch.empty(bs, topk, dtype=torch.int32, device=scores.device)
    weights[:, :num_routed] = routed_wgt
    indices[:, :num_routed] = routed_idx
    if num_fused_shared_experts > 0:
        weights[:, num_routed:] = (
            1.0
            if apply_routed_scaling_factor_on_output
            else 1.0 / routed_scaling_factor
        )
        for j in range(num_fused_shared_experts):
            indices[:, num_routed + j] = num_experts + j

    return weights, indices


def _make_inputs(M: int, num_experts: int, seed: int):
    torch.manual_seed(seed)
    scores = torch.randn(M, num_experts, dtype=torch.float32, device=DEVICE) * 2.0
    bias = torch.randn(num_experts, dtype=torch.float32, device=DEVICE) * 0.5
    return scores, bias


# Keep CI coverage representative without exploding into a large cartesian grid.
_REFERENCE_CASES = get_ci_test_range(
    [
        (1, 128, 4, "sigmoid", 0, True, True),
        (7, 256, 6, "sqrtsoftplus", 1, False, False),
        (64, 384, 8, "sigmoid", 0, False, True),
        (256, 384, 6, "sqrtsoftplus", 0, True, False),
        (1024, 128, 4, "sigmoid", 1, False, False),
        (1024, 512, 8, "sqrtsoftplus", 1, True, True),
        (7, 512, 4, "sigmoid", 1, True, False),
        (256, 256, 8, "sqrtsoftplus", 0, False, True),
    ],
    [
        (1, 128, 4, "sigmoid", 0, True, True),
        (7, 256, 6, "sqrtsoftplus", 1, False, False),
        (64, 384, 8, "sigmoid", 0, False, True),
        (256, 384, 6, "sqrtsoftplus", 0, True, False),
        (1024, 128, 4, "sigmoid", 1, False, False),
        (1024, 512, 8, "sqrtsoftplus", 1, True, True),
    ],
)


@pytest.mark.parametrize(
    "M,num_experts,topk,scoring_func,num_shared,renormalize,apply_scale",
    _REFERENCE_CASES,
)
def test_moe_fused_gate_matches_reference(
    M: int,
    num_experts: int,
    topk: int,
    scoring_func: str,
    num_shared: int,
    renormalize: bool,
    apply_scale: bool,
) -> None:
    scores, bias = _make_inputs(M, num_experts, seed=num_experts * 100 + topk)
    scale = 2.5

    kwargs = dict(
        topk=topk,
        scoring_func=scoring_func,
        num_fused_shared_experts=num_shared,
        renormalize=renormalize,
        routed_scaling_factor=scale,
        apply_routed_scaling_factor_on_output=apply_scale,
    )
    triton_w, triton_i = moe_fused_gate(scores, bias, **kwargs)
    ref_w, ref_i = _reference_gate(scores, bias, **kwargs)
    torch.cuda.synchronize()

    num_columns = num_experts + num_shared
    torch.testing.assert_close(
        _scatter_by_expert(triton_w, triton_i, num_columns),
        _scatter_by_expert(ref_w, ref_i, num_columns),
        rtol=1e-4,
        atol=1e-5,
    )


@pytest.mark.parametrize(
    "M,num_experts,topk,num_shared,scoring_func",
    [
        # DeepSeek-V4-ish: sqrtsoftplus, ungrouped
        (8192, 256, 6, 0, "sqrtsoftplus"),
        (8192, 384, 6, 0, "sqrtsoftplus"),
        # Kimi-K2 family: 384 experts, sigmoid, ungrouped
        (8192, 384, 8, 0, "sigmoid"),
        # Generic large MoE with a fused shared expert
        (8192, 512, 8, 1, "sigmoid"),
    ],
)
def test_moe_fused_gate_matches_reference_at_model_shapes(
    M: int, num_experts: int, topk: int, num_shared: int, scoring_func: str
) -> None:
    scores, bias = _make_inputs(M, num_experts, seed=123)

    kwargs = dict(
        topk=topk,
        scoring_func=scoring_func,
        num_fused_shared_experts=num_shared,
        renormalize=True,
        routed_scaling_factor=2.5,
        apply_routed_scaling_factor_on_output=True,
    )
    triton_w, triton_i = moe_fused_gate(scores, bias, **kwargs)
    ref_w, ref_i = _reference_gate(scores, bias, **kwargs)
    torch.cuda.synchronize()

    num_columns = num_experts + num_shared
    torch.testing.assert_close(
        _scatter_by_expert(triton_w, triton_i, num_columns),
        _scatter_by_expert(ref_w, ref_i, num_columns),
        rtol=1e-4,
        atol=1e-5,
    )


@pytest.mark.parametrize("num_experts,topk", [(256, 6), (384, 8), (512, 8)])
@pytest.mark.parametrize("apply_scale", [True, False])
@pytest.mark.parametrize("renormalize", [True, False])
def test_moe_fused_gate_matches_production_impl(
    num_experts: int, topk: int, apply_scale: bool, renormalize: bool
) -> None:
    """Match production ``biased_grouped_topk_impl`` on the path it replaces.

    Compare ungrouped sigmoid routing without shared slots, with normalization
    and explicit routed scaling enabled independently.
    """
    from sglang.srt.layers.moe.topk import biased_grouped_topk_impl

    M = 128
    scores, bias = _make_inputs(M, num_experts, seed=7)
    scale = 2.5

    triton_w, triton_i = moe_fused_gate(
        scores,
        bias,
        topk=topk,
        scoring_func="sigmoid",
        renormalize=renormalize,
        routed_scaling_factor=scale,
        apply_routed_scaling_factor_on_output=apply_scale,
    )
    hidden_states = torch.empty((M, 1), dtype=torch.float32, device=DEVICE)
    ref_w, ref_i = biased_grouped_topk_impl(
        hidden_states,
        scores,
        bias,
        topk,
        renormalize,
        num_expert_group=1,
        topk_group=1,
        routed_scaling_factor=scale,
        apply_routed_scaling_factor_on_output=apply_scale,
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(
        _scatter_by_expert(triton_w, triton_i, num_experts),
        _scatter_by_expert(ref_w, ref_i, num_experts),
        rtol=1e-4,
        atol=1e-5,
    )


def test_moe_fused_gate_shapes_and_dtypes() -> None:
    """Output shapes/dtypes and renormalized weights for a DeepSeek-V4 config."""
    M, N, K = 64, 256, 8
    scores, bias = _make_inputs(M, N, seed=0)

    w, i = moe_fused_gate(scores, bias, topk=K, scoring_func="sqrtsoftplus")
    assert w.shape == (M, K)
    assert i.shape == (M, K)
    assert w.dtype == torch.float32
    assert i.dtype == torch.int32

    # Selected expert ids are valid (no shared experts here).
    assert (i >= 0).all() and (i < N).all()
    # Renormalized weights sum to 1 per row.
    torch.testing.assert_close(
        w.sum(dim=1), torch.ones(M, device=DEVICE), rtol=1e-4, atol=1e-5
    )


def _reference_softmax(
    gating: torch.Tensor, topk: int, renormalize: bool
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Plain-softmax topk reference (the AOT ``topk_softmax`` semantics)."""
    num_experts = gating.size(1)
    probs = torch.softmax(gating.float(), dim=-1)
    work = gating.float().clone()
    arange = torch.arange(num_experts, device=gating.device).unsqueeze(0)
    M = gating.size(0)
    idx = torch.empty(M, topk, dtype=torch.int32, device=gating.device)
    wgt = torch.empty(M, topk, dtype=torch.float32, device=gating.device)
    for k in range(topk):
        vals, _ = work.max(dim=1, keepdim=True)
        lane = torch.where(work == vals, arange, num_experts + 1)
        winner = lane.min(dim=1).values.to(torch.int32)
        idx[:, k] = winner
        wgt[:, k] = probs.gather(1, winner.long().unsqueeze(1)).squeeze(1)
        work.scatter_(1, winner.long().unsqueeze(1), float("-inf"))
    if renormalize:
        wgt = wgt / wgt.sum(dim=1, keepdim=True)
    return wgt, idx


_SOFTMAX_AOT_CASES = get_ci_test_range(
    [
        (1, 128, 4, True, torch.float32),
        (1, 256, 8, False, torch.float32),
        (200, 128, 4, False, torch.bfloat16),
        (200, 256, 8, True, torch.bfloat16),
        (1024, 512, 6, False, torch.float32),
        (1024, 512, 6, True, torch.bfloat16),
    ],
    [
        (1, 128, 4, True, torch.float32),
        (200, 256, 8, False, torch.bfloat16),
        (1024, 512, 6, False, torch.float32),
    ],
)


@pytest.mark.parametrize(
    "M,num_experts,topk,renormalize,dtype",
    _SOFTMAX_AOT_CASES,
)
def test_moe_fused_gate_softmax_matches_aot(
    M: int, num_experts: int, topk: int, renormalize: bool, dtype: torch.dtype
) -> None:
    """Triton softmax path matches the AOT ``topk_softmax`` it replaces in fused_topk."""
    sgl_kernel = pytest.importorskip("sgl_kernel")
    torch.manual_seed(num_experts * 13 + topk)
    gating = torch.randn(M, num_experts, dtype=dtype, device=DEVICE) * 2.0
    zero_bias = torch.zeros(num_experts, dtype=torch.float32, device=DEVICE)

    tri_w, tri_i = moe_fused_gate(
        gating, zero_bias, topk=topk, scoring_func="softmax", renormalize=renormalize
    )
    ref_w, ref_i = _reference_softmax(gating, topk, renormalize)

    aot_w = torch.empty(M, topk, dtype=torch.float32, device=DEVICE)
    aot_i = torch.empty(M, topk, dtype=torch.int32, device=DEVICE)
    sgl_kernel.topk_softmax(aot_w, aot_i, gating, renormalize)
    torch.cuda.synchronize()

    dense_tri = _scatter_by_expert(tri_w, tri_i, num_experts)
    torch.testing.assert_close(
        dense_tri, _scatter_by_expert(ref_w, ref_i, num_experts), rtol=1e-3, atol=1e-3
    )
    torch.testing.assert_close(
        dense_tri, _scatter_by_expert(aot_w, aot_i, num_experts), rtol=1e-3, atol=1e-3
    )


@pytest.mark.parametrize("M", [1, 8, 32])
def test_moe_fused_gate_softmax_none_bias_matches_zero_bias(M: int) -> None:
    torch.manual_seed(M)
    scores = torch.randn(M, 256, dtype=torch.float32, device=DEVICE)
    zero_bias = torch.zeros(256, dtype=torch.float32, device=DEVICE)

    none_w, none_i = moe_fused_gate(
        scores, None, topk=8, scoring_func="softmax", renormalize=True
    )
    zero_w, zero_i = moe_fused_gate(
        scores, zero_bias, topk=8, scoring_func="softmax", renormalize=True
    )

    torch.testing.assert_close(none_w, zero_w, rtol=0, atol=0)
    torch.testing.assert_close(none_i, zero_i, rtol=0, atol=0)


_SIGMOID_AOT_CASES = get_ci_test_range(
    [
        (1, 128, 4, True, True, torch.float32),
        (1, 256, 8, False, True, torch.float32),
        (200, 128, 4, False, False, torch.bfloat16),
        (200, 256, 8, True, False, torch.bfloat16),
        (1024, 128, 4, True, False, torch.float32),
        (1024, 256, 8, False, True, torch.bfloat16),
    ],
    [
        (1, 128, 4, True, True, torch.float32),
        (200, 128, 4, False, False, torch.bfloat16),
        (200, 256, 8, True, False, torch.bfloat16),
        (1024, 256, 8, False, True, torch.float32),
    ],
)


@pytest.mark.parametrize(
    "M,num_experts,topk,renormalize,with_bias,dtype",
    _SIGMOID_AOT_CASES,
)
def test_moe_fused_gate_sigmoid_matches_aot(
    M: int,
    num_experts: int,
    topk: int,
    renormalize: bool,
    with_bias: bool,
    dtype: torch.dtype,
) -> None:
    """Triton sigmoid path matches the AOT ``topk_sigmoid`` it replaces in fused_topk."""
    sgl_kernel = pytest.importorskip("sgl_kernel")
    torch.manual_seed(num_experts * 17 + topk)
    gating = torch.randn(M, num_experts, dtype=dtype, device=DEVICE) * 2.0
    bias = (
        torch.randn(num_experts, dtype=torch.float32, device=DEVICE) * 0.5
        if with_bias
        else torch.zeros(num_experts, dtype=torch.float32, device=DEVICE)
    )

    tri_w, tri_i = moe_fused_gate(
        gating, bias, topk=topk, scoring_func="sigmoid", renormalize=renormalize
    )
    aot_w = torch.empty(M, topk, dtype=torch.float32, device=DEVICE)
    aot_i = torch.empty(M, topk, dtype=torch.int32, device=DEVICE)
    sgl_kernel.topk_sigmoid(
        aot_w, aot_i, gating, renormalize, bias if with_bias else None
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(
        _scatter_by_expert(tri_w, tri_i, num_experts),
        _scatter_by_expert(aot_w, aot_i, num_experts),
        rtol=1e-3,
        atol=1e-3,
    )


@pytest.mark.parametrize(
    "num_experts,num_expert_group,topk_group,topk",
    [
        (256, 8, 4, 8),  # DeepSeek-V3
        (128, 8, 4, 6),
        (256, 4, 2, 8),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_moe_fused_gate_grouped_matches_production_impl(
    num_experts: int,
    num_expert_group: int,
    topk_group: int,
    topk: int,
    dtype: torch.dtype,
) -> None:
    """Grouped Triton routing must match the definitional biased_grouped_topk_impl.

    The kernel adds DeepSeek-V3 grouped routing (per-group top-2-sum group scores,
    keep topk_group groups, then top-k within). biased_grouped_topk_impl is the
    eager reference the production grouped path is defined against.
    """
    from sglang.srt.layers.moe.topk import biased_grouped_topk_impl

    M = 256
    torch.manual_seed(num_experts * 7 + num_expert_group * 13 + topk)
    gating = torch.randn(M, num_experts, dtype=dtype, device=DEVICE) * 2.0
    bias = torch.randn(num_experts, dtype=torch.float32, device=DEVICE) * 0.5
    hidden = torch.randn(M, 16, dtype=dtype, device=DEVICE)

    tri_w, tri_i = moe_fused_gate(
        gating,
        bias,
        topk=topk,
        scoring_func="sigmoid",
        renormalize=True,
        num_expert_group=num_expert_group,
        topk_group=topk_group,
    )
    ref_w, ref_i = biased_grouped_topk_impl(
        hidden,
        gating,
        bias,
        topk,
        True,
        num_expert_group=num_expert_group,
        topk_group=topk_group,
        num_fused_shared_experts=0,
        routed_scaling_factor=1.0,
        apply_routed_scaling_factor_on_output=False,
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(
        _scatter_by_expert(tri_w, tri_i, num_experts),
        _scatter_by_expert(ref_w, ref_i, num_experts),
        rtol=1e-3,
        atol=1e-3,
    )


@pytest.mark.parametrize(
    "num_experts,num_expert_group,topk_group,topk,num_fused_shared_experts",
    [
        (256, 8, 4, 8, 0),  # DeepSeek-V3
        (256, 8, 4, 9, 1),  # DeepSeek-V3 + one fused shared expert
    ],
)
def test_grouped_dispatch_flag_matches_default(
    num_experts: int,
    num_expert_group: int,
    topk_group: int,
    topk: int,
    num_fused_shared_experts: int,
) -> None:
    """The opt-in SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK dispatch must match the
    default grouped path (flashinfer/AOT) that biased_grouped_topk_gpu selects when
    the flag is off. This covers the wiring, not just the raw kernel — validated
    bit-exact on DeepSeek-V3.2 e2e; here we assert parity against the default path.
    """
    from sglang.srt.environ import envs
    from sglang.srt.layers.moe.topk import biased_grouped_topk_gpu

    M = 256
    torch.manual_seed(num_experts * 3 + num_expert_group * 5 + topk)
    # fp32 gating: both the default (flashinfer upcasts to fp32) and the Triton
    # dispatch (also upcasts) operate on the same fp32 scores, so no bf16
    # borderline-expert divergence is expected.
    gating = torch.randn(M, num_experts, dtype=torch.float32, device=DEVICE) * 2.0
    bias = torch.randn(num_experts, dtype=torch.float32, device=DEVICE) * 0.5
    hidden = torch.randn(M, 16, dtype=torch.float32, device=DEVICE)

    kwargs = dict(
        num_expert_group=num_expert_group,
        topk_group=topk_group,
        num_fused_shared_experts=num_fused_shared_experts,
        routed_scaling_factor=2.5,
        apply_routed_scaling_factor_on_output=False,
    )
    with envs.SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK.override(False):
        def_w, def_i = biased_grouped_topk_gpu(
            hidden, gating, bias, topk, True, **kwargs
        )
    with envs.SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK.override(True):
        jit_w, jit_i = biased_grouped_topk_gpu(
            hidden, gating, bias, topk, True, **kwargs
        )
    torch.cuda.synchronize()

    # Compare routed experts only (shared-expert slot ids are placeholders the
    # downstream fusion overwrites; the routed selection + weights are what matter).
    topk_routed = topk - num_fused_shared_experts
    torch.testing.assert_close(
        _scatter_by_expert(def_w[:, :topk_routed], def_i[:, :topk_routed], num_experts),
        _scatter_by_expert(jit_w[:, :topk_routed], jit_i[:, :topk_routed], num_experts),
        rtol=1e-3,
        atol=1e-3,
    )


@pytest.mark.parametrize("strided_bias", [False, True])
def test_grouped_tied_group_max_through_biased_grouped_topk_gpu(
    strided_bias: bool,
) -> None:
    """A group whose max appears twice scores max + max, not max + the next value.

    A strided bias leaves moe_route_warp and reaches the Triton router.
    """
    from sglang.srt.layers.moe.topk import (
        biased_grouped_topk_gpu,
        biased_grouped_topk_impl,
    )

    num_experts, num_expert_group, topk_group, topk = 512, 8, 4, 8
    group_size = num_experts // num_expert_group
    gating = torch.full((4, num_experts), -10.0, device=DEVICE)
    gating[:, [0, 1]] = 2.0  # group 0: tied max
    for g in range(1, 5):  # groups 1-4: max + distinct lower second values
        gating[:, g * group_size] = 2.0
        gating[:, g * group_size + 1] = 2.0 - 0.1 * g
    bias = torch.zeros(2 * num_experts, device=DEVICE)
    bias = bias[::2] if strided_bias else bias[:num_experts]
    hidden = torch.empty(4, 16, device=DEVICE)

    kwargs = dict(num_expert_group=num_expert_group, topk_group=topk_group)
    w, i = biased_grouped_topk_gpu(hidden, gating, bias, topk, True, **kwargs)
    ref_w, ref_i = biased_grouped_topk_impl(hidden, gating, bias, topk, True, **kwargs)
    assert (ref_i == 1).any(-1).all(), "input must make group 0 win"
    torch.testing.assert_close(
        _scatter_by_expert(w, i, num_experts),
        _scatter_by_expert(ref_w, ref_i, num_experts),
        rtol=1e-5,
        atol=1e-6,
    )


@pytest.mark.parametrize("bias_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("scoring_func", ["sigmoid", "sqrtsoftplus"])
def test_moe_fused_gate_accepts_non_fp32_bias(
    bias_dtype: torch.dtype, scoring_func: str
) -> None:
    """A non-fp32 correction bias must route identically to its fp32 copy.

    DeepSeek-V4 stores ``e_score_correction_bias`` in bf16 and topk.py now passes
    it straight through (no host-side fp32 copy per MoE invocation). The kernel
    upcasts the bias to fp32 on load, so a bf16/fp16 bias must be bit-identical to
    casting it to fp32 first -- this guards both the relaxed dtype assertion and
    the removed per-call cast. (top-6 exercises the DSV4 non-pow2 routing width.)
    """
    M, num_experts, topk = 256, 128, 6
    torch.manual_seed(num_experts * 11 + topk)
    gating = torch.randn(M, num_experts, dtype=torch.float32, device=DEVICE) * 2.0
    bias_lowp = torch.randn(num_experts, dtype=bias_dtype, device=DEVICE) * 0.5
    bias_fp32 = bias_lowp.to(torch.float32)

    lowp_w, lowp_i = moe_fused_gate(
        gating, bias_lowp, topk=topk, scoring_func=scoring_func, renormalize=True
    )
    fp32_w, fp32_i = moe_fused_gate(
        gating, bias_fp32, topk=topk, scoring_func=scoring_func, renormalize=True
    )
    torch.cuda.synchronize()

    # Widening bf16/fp16 -> fp32 is exact, so the two routings must match exactly.
    torch.testing.assert_close(
        _scatter_by_expert(lowp_w, lowp_i, num_experts),
        _scatter_by_expert(fp32_w, fp32_i, num_experts),
        rtol=0,
        atol=0,
    )


def _reference_unfused_ep_gate(
    scores: torch.Tensor,
    bias: Optional[torch.Tensor],
    topk: int,
    *,
    scoring_func: str,
    renormalize: bool = True,
    num_fused_shared_experts: int = 0,
    routed_scaling_factor: float = 1.0,
    apply_routed_scaling_factor_on_output: bool = False,
    num_expert_group: int = 1,
    topk_group: int = 1,
    num_token_non_padded: Optional[torch.Tensor] = None,
    ep_size: int = 2,
    ep_rank: int = 0,
    interleaved: bool = False,
):
    with unittest.mock.patch.object(
        moe_fused_gate_mod.moe_route_warp, "covered", return_value=False
    ):
        w_ref, ids_ref = moe_fused_gate(
            scores,
            bias,
            topk,
            scoring_func=scoring_func,
            num_fused_shared_experts=num_fused_shared_experts,
            renormalize=renormalize,
            routed_scaling_factor=routed_scaling_factor,
            apply_routed_scaling_factor_on_output=apply_routed_scaling_factor_on_output,
            num_expert_group=num_expert_group,
            topk_group=topk_group,
            num_token_non_padded=None,
        )
    m_rows, num_experts = scores.shape
    if num_token_non_padded is not None and m_rows > 0:
        rows = torch.arange(m_rows, device=scores.device)[:, None]
        pad_mask = rows >= num_token_non_padded
        w_ref = torch.where(pad_mask, torch.zeros_like(w_ref), w_ref)
        ids_ref = torch.where(pad_mask, -1, ids_ref)

    num_local_routed = num_experts // ep_size
    mapping = torch.full(
        (num_experts + num_fused_shared_experts,),
        -1,
        dtype=torch.int32,
        device=scores.device,
    )
    if interleaved:
        mapping[ep_rank:num_experts:ep_size] = torch.arange(
            num_local_routed, dtype=torch.int32, device=scores.device
        )
    else:
        mapping[ep_rank * num_local_routed : (ep_rank + 1) * num_local_routed] = (
            torch.arange(num_local_routed, dtype=torch.int32, device=scores.device)
        )
    if num_fused_shared_experts > 0:
        mapping[num_experts:] = torch.arange(
            num_local_routed,
            num_local_routed + num_fused_shared_experts,
            dtype=torch.int32,
            device=scores.device,
        )
    ids_mapped = torch.where(ids_ref < 0, -1, mapping[ids_ref.clamp_min(0)])
    return w_ref, ids_mapped


@pytest.mark.parametrize("m_rows", [0, 1, 7, 48, 64, 1025])
@pytest.mark.parametrize("ep_size", [2, 4])
@pytest.mark.parametrize("interleaved", [False, True])
def test_moe_fused_gate_ep_remap_boundary_tokens_and_padding(
    m_rows: int, ep_size: int, interleaved: bool
) -> None:
    torch.manual_seed(42 + m_rows + ep_size)
    num_experts, topk = 128, 8
    scores = torch.randn((m_rows, num_experts), dtype=torch.bfloat16, device=DEVICE)

    non_padded_options = [None, 0, 1]
    if m_rows >= 2:
        non_padded_options.append(m_rows // 2)
    if m_rows >= 1:
        non_padded_options.append(m_rows)

    for non_padded_val in non_padded_options:
        num_non_padded = (
            None
            if non_padded_val is None
            else torch.tensor([non_padded_val], dtype=torch.int32, device=DEVICE)
        )
        for ep_rank in range(ep_size):
            w_ref, ids_ref = _reference_unfused_ep_gate(
                scores,
                None,
                topk,
                scoring_func="softmax",
                num_token_non_padded=num_non_padded,
                ep_size=ep_size,
                ep_rank=ep_rank,
                interleaved=interleaved,
            )
            kwargs = (
                {"ep_interleaved_size": ep_size, "ep_rank": ep_rank}
                if interleaved
                else {
                    "ep_start": ep_rank * (num_experts // ep_size),
                    "ep_end": (ep_rank + 1) * (num_experts // ep_size),
                }
            )
            w_fused, ids_fused = moe_fused_gate(
                scores,
                None,
                topk,
                scoring_func="softmax",
                renormalize=True,
                num_token_non_padded=num_non_padded,
                **kwargs,
            )
            assert torch.equal(ids_ref, ids_fused)
            assert torch.allclose(w_ref, w_fused, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize(
    "num_experts,topk,shared,scoring,bias_dtype,n_group,topk_group,apply_scale,ep_size",
    [
        (128, 8, 0, "softmax", None, 1, 1, False, 2),
        (128, 8, 0, "softmax", None, 1, 1, True, 4),
        (384, 8, 0, "sigmoid", torch.bfloat16, 1, 1, False, 2),
        (384, 8, 0, "sigmoid", torch.float32, 1, 1, True, 4),
        (256, 9, 1, "sqrtsoftplus", torch.bfloat16, 1, 1, False, 2),
        (256, 9, 1, "softmax", None, 1, 1, True, 4),
        (256, 8, 0, "sigmoid", torch.float32, 8, 4, True, 4),
    ],
)
@pytest.mark.parametrize("interleaved", [False, True])
def test_moe_fused_gate_ep_remap_topologies_and_scoring_funcs(
    num_experts: int,
    topk: int,
    shared: int,
    scoring: str,
    bias_dtype: Optional[torch.dtype],
    n_group: int,
    topk_group: int,
    apply_scale: bool,
    ep_size: int,
    interleaved: bool,
) -> None:
    torch.manual_seed(123)
    m_rows = 37
    scores = torch.randn((m_rows, num_experts), dtype=torch.bfloat16, device=DEVICE)
    bias = (
        None
        if bias_dtype is None
        else torch.randn((num_experts,), dtype=bias_dtype, device=DEVICE) * 0.1
    )
    num_non_padded = torch.tensor([23], dtype=torch.int32, device=DEVICE)
    scale = 2.5

    for ep_rank in (0, ep_size - 1):
        w_ref, ids_ref = _reference_unfused_ep_gate(
            scores,
            bias,
            topk,
            scoring_func=scoring,
            renormalize=True,
            num_fused_shared_experts=shared,
            routed_scaling_factor=scale,
            apply_routed_scaling_factor_on_output=apply_scale,
            num_expert_group=n_group,
            topk_group=topk_group,
            num_token_non_padded=num_non_padded,
            ep_size=ep_size,
            ep_rank=ep_rank,
            interleaved=interleaved,
        )
        kwargs = (
            {"ep_interleaved_size": ep_size, "ep_rank": ep_rank}
            if interleaved
            else {
                "ep_start": ep_rank * (num_experts // ep_size),
                "ep_end": (ep_rank + 1) * (num_experts // ep_size),
            }
        )
        w_fused, ids_fused = moe_fused_gate(
            scores,
            bias,
            topk,
            scoring_func=scoring,
            num_fused_shared_experts=shared,
            renormalize=True,
            routed_scaling_factor=scale,
            apply_routed_scaling_factor_on_output=apply_scale,
            num_expert_group=n_group,
            topk_group=topk_group,
            num_token_non_padded=num_non_padded,
            **kwargs,
        )
        assert torch.equal(ids_ref, ids_fused)
        assert torch.allclose(w_ref, w_fused, atol=1e-6, rtol=1e-5)


def test_moe_fused_gate_ep_remap_offset_strided_and_warp_bypass() -> None:
    torch.manual_seed(7)
    buf = torch.randn((160, 256), dtype=torch.bfloat16, device=DEVICE)
    offset_scores = buf[16:80, :128]
    strided_scores = buf[16:80, ::2]
    num_non_padded = torch.tensor([41], dtype=torch.int32, device=DEVICE)

    for view in (offset_scores, strided_scores):
        for ep_rank in (0, 1):
            w_ref, ids_ref = _reference_unfused_ep_gate(
                view,
                None,
                8,
                scoring_func="softmax",
                num_token_non_padded=num_non_padded,
                ep_size=2,
                ep_rank=ep_rank,
            )
            w_view, ids_view = moe_fused_gate(
                view,
                None,
                8,
                scoring_func="softmax",
                num_token_non_padded=num_non_padded,
                ep_start=ep_rank * 64,
                ep_end=(ep_rank + 1) * 64,
            )
            assert torch.equal(ids_ref, ids_view)
            assert torch.allclose(w_ref, w_view, atol=1e-6, rtol=1e-5)

    warp_scores = torch.randn((8, 128), dtype=torch.bfloat16, device=DEVICE)
    w_warp_bypass, ids_warp_bypass = moe_fused_gate(
        warp_scores,
        None,
        8,
        scoring_func="softmax",
        renormalize=True,
        ep_start=64,
        ep_end=128,
    )
    w_warp_ref, ids_warp_ref = _reference_unfused_ep_gate(
        warp_scores,
        None,
        8,
        scoring_func="softmax",
        ep_size=2,
        ep_rank=1,
    )
    assert torch.equal(ids_warp_bypass, ids_warp_ref)
    assert torch.allclose(w_warp_bypass, w_warp_ref, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("m_rows", [0, 1, 64])
def test_map_topk_ids_to_local_experts_matches_eager_and_oob(
    dtype: torch.dtype, m_rows: int
) -> None:
    torch.manual_seed(17)
    num_experts = 128
    mapping = torch.full((num_experts,), -1, dtype=torch.int32, device=DEVICE)
    mapping[64:128] = torch.arange(64, dtype=torch.int32, device=DEVICE)

    raw = torch.randint(-1, num_experts, (m_rows, 8), dtype=dtype, device=DEVICE)
    if m_rows > 0:
        raw[0, :5] = torch.tensor(
            [-1, 0, 63, 64, num_experts - 1], dtype=dtype, device=DEVICE
        )
    expected = torch.where(
        raw < 0,
        -1,
        mapping[raw.clamp(0, num_experts - 1)],
    )

    out_triton = map_topk_ids_to_local_experts(
        topk_ids=raw, local_expert_mapping=mapping
    )
    assert out_triton.dtype == mapping.dtype
    assert torch.equal(out_triton, expected)

    if m_rows > 0:
        oob = raw.clone()
        oob[0, 0] = num_experts
        oob[0, 1] = num_experts + 5
        out_oob = map_topk_ids_to_local_experts(
            topk_ids=oob, local_expert_mapping=mapping
        )
        assert out_oob.dtype == mapping.dtype
        assert int(out_oob[0, 0].item()) == -1
        assert int(out_oob[0, 1].item()) == -1


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
