"""The ROCm Muse Spark FFN boundary (FusedPostNormResidualPreNorm) fed the MoE unpooler's two FP32 split-K partials
returns the bits it returns when fed the unpooler's BF16 output (the row-major GEMM followed by its sum kernel), at
the widths where that GEMM splits K two ways (65-128 rows), on the Triton path and the torch reference; and
the MoE's unpool_partials followed by the boundary matches its unpool followed by the boundary."""

import itertools

import pytest
import torch
from torch import nn

from sglang.kernels.ops.gemm.bf16_tiled_small_m_gemm import (
    rowmajor_gemm,
    rowmajor_gemm_partials,
    rowmajor_gemm_partials_split,
)
from sglang.srt.rocm_muse_spark import model as muse_model
from sglang.srt.rocm_muse_spark.fused_norm_residual import (
    FusedPostNormResidualPreNorm,
)
from sglang.srt.rocm_muse_spark.layers import (
    MuseSpark1xNormPreservingResidualConnection,
    MuseSpark1xRMSNorm,
    MuseSpark1xRMSNormWithInputScale,
)
from sglang.srt.utils import is_gfx1250_supported
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=60, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU kernel")
needs_split_k = pytest.mark.skipif(
    is_gfx1250_supported(), reason="gfx1250 does not split K at 65-128 rows"
)

H, K = 8192, 4096


def _init(module):
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(0.1 * torch.randn_like(p))
    return module.to(device="cuda", dtype=torch.bfloat16)


def _boundary(post_input_scale, channel_wise, pre_has_weight):
    post_cls = (
        MuseSpark1xRMSNormWithInputScale if post_input_scale else MuseSpark1xRMSNorm
    )
    post_norm = _init(post_cls(H, eps=1e-5, has_weight=True, zero_centered_gamma=True))
    residual = _init(
        MuseSpark1xNormPreservingResidualConnection(H, channel_wise=channel_wise)
    )
    pre_norm = _init(
        MuseSpark1xRMSNorm(
            H, eps=1e-6, has_weight=pre_has_weight, zero_centered_gamma=True
        )
    )
    return FusedPostNormResidualPreNorm(post_norm, residual, pre_norm)


def _bits(outputs):
    return [t.view(torch.uint8) for t in outputs if t is not None]


@needs_split_k
def test_two_way_split_at_65_to_128_rows():
    assert all(rowmajor_gemm_partials_split(m, H, K) == 2 for m in (65, 96, 128))
    assert rowmajor_gemm_partials_split(64, H, K) == 1


def test_fold_applies_only_where_the_boundary_runs_triton(monkeypatch):
    boundary = object()
    monkeypatch.setattr(muse_model, "_TLX_BOUNDARY_NORM", False)
    assert muse_model.fold_unpool_applies(boundary, None, False)
    assert not muse_model.fold_unpool_applies(None, None, False)
    assert not muse_model.fold_unpool_applies(boundary, object(), False)
    assert not muse_model.fold_unpool_applies(boundary, None, True)
    # The TLX boundary takes only a BF16 branch: folding would switch kernels and lose bitwise equality.
    monkeypatch.setattr(muse_model, "_TLX_BOUNDARY_NORM", True)
    assert not muse_model.fold_unpool_applies(boundary, None, False)


@needs_gpu
@needs_split_k
@pytest.mark.parametrize("m", [65, 104, 128])
def test_partials_match_summed_branch(m):
    torch.manual_seed(m)
    x = (torch.randn(m, K, device="cuda") * 0.5).bfloat16()
    w = (torch.randn(H, K, device="cuda") * 0.02).bfloat16()
    partials = rowmajor_gemm_partials(x, w)
    assert partials.shape == (2, m, H) and partials.dtype == torch.float32
    branch = rowmajor_gemm(x, w)
    stream = torch.randn(m, H, device="cuda") * 10
    for post_input_scale, channel_wise, pre_has_weight in itertools.product(
        (False, True), repeat=3
    ):
        op = _boundary(post_input_scale, channel_wise, pre_has_weight)
        flags = (post_input_scale, channel_wise, pre_has_weight)
        for pre_norm_dtype in (None, torch.bfloat16):
            ref = op.forward_triton(stream, branch, pre_norm_dtype=pre_norm_dtype)
            got = op.forward_triton(stream, partials, pre_norm_dtype=pre_norm_dtype)
            for a, b in zip(_bits(ref), _bits(got)):
                assert torch.equal(a, b), (flags, pre_norm_dtype)
        ref = op.forward_fp8(stream, branch)
        got = op.forward_fp8(stream, partials)
        for a, b in zip(_bits(ref), _bits(got)):
            assert torch.equal(a, b), (flags, "fp8")


def _unpooler():
    """The MoE unpooler (all unpool / unpool_partials read), random [8192, 4096] weight."""
    proj = nn.Linear(K, H, bias=False)
    with torch.no_grad():
        proj.weight.normal_(std=0.02)
    return proj.to(device="cuda", dtype=torch.bfloat16)


@needs_gpu
@needs_split_k
@pytest.mark.parametrize("m", [65, 104, 128])
def test_unpool_partials_then_boundary_matches_unpool_then_boundary(m):
    torch.manual_seed(m)
    proj = _unpooler()
    expert_output = (torch.randn(m, K, device="cuda") * 0.5).bfloat16()
    stream = torch.randn(m, H, device="cuda") * 10
    partials = muse_model._unpool_partials(expert_output, proj)
    assert partials.shape == (2, m, H) and partials.dtype == torch.float32
    branch = muse_model._unpool(expert_output, proj)
    assert branch.shape == (m, H) and branch.dtype == torch.bfloat16
    for post_input_scale, channel_wise in itertools.product((False, True), repeat=2):
        op = _boundary(post_input_scale, channel_wise, True)
        flags = (post_input_scale, channel_wise)
        ref = op.forward(stream, branch, branch_dtype=torch.bfloat16)
        got = op.forward(stream, partials, branch_dtype=torch.bfloat16)
        for a, b in zip(_bits(ref), _bits(got)):
            assert torch.equal(a, b), flags
        ref = op.forward_fp8(stream, branch)
        got = op.forward_fp8(stream, partials)
        for a, b in zip(_bits(ref), _bits(got)):
            assert torch.equal(a, b), (flags, "fp8")


@needs_gpu
def test_more_than_two_partials_rejected():
    stream = torch.randn(96, H, device="cuda")
    partials = torch.randn(3, 96, H, device="cuda")
    op = _boundary(True, True, True)
    with pytest.raises(AssertionError):
        op.forward_triton(stream, partials)
    with pytest.raises(AssertionError):
        op.forward_native(stream, partials)


@needs_gpu
def test_native_sums_partials_like_the_gemm():
    torch.manual_seed(0)
    x = (torch.randn(96, K, device="cuda") * 0.5).bfloat16()
    w = (torch.randn(H, K, device="cuda") * 0.02).bfloat16()
    partials = rowmajor_gemm_partials(x, w)
    stream = torch.randn(96, H, device="cuda") * 10
    op = _boundary(True, True, True)
    ref = op.forward_native(stream, rowmajor_gemm(x, w))
    got = op.forward_native(stream, partials)
    for a, b in zip(_bits(ref), _bits(got)):
        assert torch.equal(a, b)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
