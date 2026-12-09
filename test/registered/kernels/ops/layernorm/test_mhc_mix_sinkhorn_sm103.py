"""SM103a fast mHC HC-mix and Sinkhorn decode kernel tests."""

import sys

import pytest
import torch

from sglang.kernels.arch import current_arch
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.cuda is None
    or not current_arch().is_sm(10, 3),
    reason="SM103a-specific mHC HC-mix/Sinkhorn kernel requires SM103a",
)

HIDDEN = 5120
EPS = 1e-6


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

    monkeypatch.setenv("SGLANG_ENABLE_SM103_MHC_MIX", "0")
    parts_ref = split_bf16_hc_weight(w)
    pre_ref, post_ref, comb_ref = hc_mix_stats_sinkhorn_bf16x3(
        x, parts_ref, scale, base, 20, EPS, EPS, decode_grid=True
    )

    monkeypatch.setenv("SGLANG_ENABLE_SM103_MHC_MIX", "1")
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

    monkeypatch.setenv("SGLANG_ENABLE_SM103_MHC_MIX", "1")
    x, w1, scale, base = _hc_mix_inputs(48, seed=31)
    _, w2, _, _ = _hc_mix_inputs(48, seed=53)

    # First call without prepack (cache miss -> PDL disabled on that call).
    monkeypatch.setenv("SGLANG_ENABLE_SM103_MHC_MIX", "0")
    parts = split_bf16_hc_weight(w1)
    monkeypatch.setenv("SGLANG_ENABLE_SM103_MHC_MIX", "1")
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
