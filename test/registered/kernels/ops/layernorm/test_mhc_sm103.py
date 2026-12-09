"""SM103a fast mHC HC-mix/Sinkhorn and post-combine-norm decode tests."""

import sys

import pytest
import torch

from sglang.kernels.arch import current_arch
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.cuda is None
    or not current_arch().is_sm(10, 3),
    reason="SM103a-specific mHC fast kernels require SM103a",
)

HIDDEN = 5120
EPS = 1e-6


def _post_inputs(m: int, seed: int = 0):
    g = torch.Generator(device="cuda").manual_seed(seed + m)
    x = torch.randn((m, HIDDEN), device="cuda", dtype=torch.bfloat16, generator=g)
    residual = (
        torch.randn((m, 4, HIDDEN), device="cuda", dtype=torch.bfloat16, generator=g)
        * 4
    )
    post = torch.rand((m, 4), device="cuda", generator=g) * 2
    comb = torch.softmax(
        torch.randn((m, 4, 4), device="cuda", generator=g), -1
    ).contiguous()
    pre = torch.rand((m, 4), device="cuda", generator=g)
    weight = (torch.rand((HIDDEN,), device="cuda", generator=g) + 0.5).to(
        torch.bfloat16
    )
    return x, residual, post, comb, pre, weight


def _hc_mix_inputs(m: int, *, large_logits: bool = False, seed: int = 100):
    g = torch.Generator(device="cuda").manual_seed(seed + m)
    x = torch.randn((m, 4 * HIDDEN), device="cuda", dtype=torch.bfloat16, generator=g)
    w = torch.randn(
        (24, 4 * HIDDEN), device="cuda", dtype=torch.float32, generator=g
    ) * (0.2 if large_logits else 0.02)
    scale = torch.rand((3,), device="cuda", dtype=torch.float32, generator=g) * (
        3.0 if large_logits else 0.2
    )
    base = torch.randn((24,), device="cuda", dtype=torch.float32, generator=g) * (
        4.0 if large_logits else 0.1
    )
    return x, w, scale, base


@pytest.mark.parametrize("m", [0, 16, 32, 33, 128, 152, 153, 256, 640, 641])
@pytest.mark.parametrize("quant", [False, True])
def test_post_combine_sm103_matches_fallback_across_boundaries(
    m: int, quant: bool, monkeypatch: pytest.MonkeyPatch
):
    from sglang.kernels.ops.layernorm.mhc_post_combine_norm_decode import (
        mhc_post_combine_norm_decode,
    )

    x, residual, post, comb, pre, weight = _post_inputs(m)

    monkeypatch.setenv("SGLANG_ENABLE_SM103_FAST_MHC", "0")
    ref_upd, ref_y, ref_q, ref_sf = mhc_post_combine_norm_decode(
        x, residual, post, comb, pre, weight, EPS, quant=quant
    )

    monkeypatch.setenv("SGLANG_ENABLE_SM103_FAST_MHC", "1")
    for prefetch_residual in (False, True):
        upd, y, q, sf = mhc_post_combine_norm_decode(
            x,
            residual,
            post,
            comb,
            pre,
            weight,
            EPS,
            quant=quant,
            residual_ready_before_pdl=prefetch_residual,
        )
        assert torch.equal(upd, ref_upd)
        torch.testing.assert_close(y.float(), ref_y.float(), rtol=1e-2, atol=1e-2)
        if quant:
            assert q is not None and ref_q is not None
            assert sf is not None and ref_sf is not None
            assert torch.equal(sf, ref_sf)
            assert torch.equal(q.view(torch.uint8), ref_q.view(torch.uint8))


def test_post_combine_sm103_back_to_back_pdl_no_race():
    """Chaining two calls directly on the updated residual must be race-free by default."""
    from sglang.kernels.ops.layernorm.mhc_post_combine_norm_decode import (
        mhc_post_combine_norm_decode,
    )

    m = 48
    x1, r0, post1, comb1, pre1, w1 = _post_inputs(m, seed=11)
    x2, _, post2, comb2, pre2, w2 = _post_inputs(m, seed=29)

    r1_ref, _, _, _ = mhc_post_combine_norm_decode(x1, r0, post1, comb1, pre1, w1, EPS)
    torch.cuda.synchronize()
    r2_ref, y2_ref, _, _ = mhc_post_combine_norm_decode(
        x2, r1_ref, post2, comb2, pre2, w2, EPS
    )

    for _ in range(32):
        r1, _, _, _ = mhc_post_combine_norm_decode(x1, r0, post1, comb1, pre1, w1, EPS)
        r2, y2, _, _ = mhc_post_combine_norm_decode(x2, r1, post2, comb2, pre2, w2, EPS)
        assert torch.equal(r2, r2_ref)
        assert torch.equal(y2, y2_ref)


def test_post_combine_sm103_unaligned_and_cuda_graph():
    from sglang.kernels.ops.layernorm.mhc_post_combine_norm_decode import (
        mhc_post_combine_norm_decode,
    )

    m = 32
    x, residual, post, comb, pre, weight = _post_inputs(m, seed=7)

    # Unaligned contiguous x falls back out of SM103 fast path (generic path also requires 16B BF16 alignment).
    x_buf = torch.empty(m * HIDDEN + 1, device="cuda", dtype=torch.bfloat16)
    x_unaligned = x_buf[1:].view(m, HIDDEN).copy_(x)
    assert x_unaligned.is_contiguous() and (x_unaligned.data_ptr() & 15) != 0
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        mhc_post_combine_norm_decode(
            x_unaligned, residual, post, comb, pre, weight, EPS
        )

    # CUDA Graph capture & replay (both quant=True and residual_ready_before_pdl=True).
    ref_upd, ref_y, ref_q, ref_sf = mhc_post_combine_norm_decode(
        x,
        residual,
        post,
        comb,
        pre,
        weight,
        EPS,
        quant=True,
        residual_ready_before_pdl=True,
    )
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_upd, g_y, g_q, g_sf = mhc_post_combine_norm_decode(
            x,
            residual,
            post,
            comb,
            pre,
            weight,
            EPS,
            quant=True,
            residual_ready_before_pdl=True,
        )
    g.replay()
    assert torch.equal(g_upd, ref_upd)
    assert torch.equal(g_y, ref_y)
    assert torch.equal(g_q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(g_sf, ref_sf)


@pytest.mark.parametrize("m", [1, 16, 32, 33, 128, 256])
@pytest.mark.parametrize("large_logits", [False, True])
def test_hc_mix_sinkhorn_sm103_matches_fallback(
    m: int, large_logits: bool, monkeypatch: pytest.MonkeyPatch
):
    from sglang.kernels.ops.layernorm.mhc import (
        hc_mix_stats_sinkhorn_bf16x3,
        split_bf16_hc_weight,
    )

    x, w, scale, base = _hc_mix_inputs(m, large_logits=large_logits)

    monkeypatch.setenv("SGLANG_ENABLE_SM103_FAST_MHC", "0")
    parts_ref = split_bf16_hc_weight(w)
    pre_ref, post_ref, comb_ref = hc_mix_stats_sinkhorn_bf16x3(
        x, parts_ref, scale, base, 20, EPS, EPS, decode_grid=True
    )

    monkeypatch.setenv("SGLANG_ENABLE_SM103_FAST_MHC", "1")
    parts = split_bf16_hc_weight(w)
    pre, post, comb = hc_mix_stats_sinkhorn_bf16x3(
        x, parts, scale, base, 20, EPS, EPS, decode_grid=True
    )

    torch.testing.assert_close(pre, pre_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(post, post_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(comb, comb_ref, rtol=1e-4, atol=1e-4)


def test_hc_mix_sinkhorn_sm103_cache_invalidation_and_cuda_graph(
    monkeypatch: pytest.MonkeyPatch,
):
    from sglang.kernels.ops.layernorm.mhc import (
        hc_mix_stats_sinkhorn_bf16x3,
        split_bf16_hc_weight,
    )

    monkeypatch.setenv("SGLANG_ENABLE_SM103_FAST_MHC", "1")
    x, w1, scale, base = _hc_mix_inputs(48, seed=31)
    _, w2, _, _ = _hc_mix_inputs(48, seed=53)

    # First call without prepack (cache miss -> PDL disabled on that call).
    monkeypatch.setenv("SGLANG_ENABLE_SM103_FAST_MHC", "0")
    parts = split_bf16_hc_weight(w1)
    monkeypatch.setenv("SGLANG_ENABLE_SM103_FAST_MHC", "1")
    pre1, post1, comb1 = hc_mix_stats_sinkhorn_bf16x3(
        x, parts, scale, base, 20, EPS, EPS, decode_grid=True
    )

    # In-place weight update bumps _version and must invalidate cached packed weight.
    w_hi2, w_mid2, w_lo2 = split_bf16_hc_weight(w2)
    parts[0].copy_(w_hi2)
    parts[1].copy_(w_mid2)
    parts[2].copy_(w_lo2)
    pre2, post2, comb2 = hc_mix_stats_sinkhorn_bf16x3(
        x, parts, scale, base, 20, EPS, EPS, decode_grid=True
    )
    pre2_ref, post2_ref, comb2_ref = hc_mix_stats_sinkhorn_bf16x3(
        x, (w_hi2, w_mid2, w_lo2), scale, base, 20, EPS, EPS, decode_grid=True
    )
    assert not torch.allclose(comb1, comb2)
    torch.testing.assert_close(pre2, pre2_ref, rtol=0, atol=0)
    torch.testing.assert_close(post2, post2_ref, rtol=0, atol=0)
    torch.testing.assert_close(comb2, comb2_ref, rtol=0, atol=0)

    # CUDA Graph capture & replay.
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_pre, g_post, g_comb = hc_mix_stats_sinkhorn_bf16x3(
            x, parts, scale, base, 20, EPS, EPS, decode_grid=True
        )
    g.replay()
    torch.testing.assert_close(g_pre, pre2_ref, rtol=0, atol=0)
    torch.testing.assert_close(g_post, post2_ref, rtol=0, atol=0)
    torch.testing.assert_close(g_comb, comb2_ref, rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
