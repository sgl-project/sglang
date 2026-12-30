"""SM100a/SM103a fast mHC HC-mix and Sinkhorn decode kernel tests."""

import sys
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.arch import current_arch
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="4-gpu-b200")
register_cuda_ci(est_time=20, stage="base-c", runner_config="2-gpu-gb300")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.cuda is None
    or not (current_arch().is_sm(10, 0) or current_arch().is_sm(10, 3)),
    reason="mHC HC-mix/Sinkhorn kernel requires SM100a or SM103a",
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
def test_hc_mix_sinkhorn_sm103_matches_fallback(m: int, large_logits: bool):
    from sglang.kernels.ops.layernorm import mhc_mix_sinkhorn_sm103 as sm103
    from sglang.kernels.ops.layernorm.mhc import (
        hc_mix_stats_sinkhorn_bf16x3,
        split_bf16_hc_weight,
    )

    x, w, scale, base = _hc_mix_inputs(m, large_logits=large_logits)

    parts = split_bf16_hc_weight(w)
    w_packed = sm103.pack_hc_weight_sm103(parts[0], parts[1])

    with patch.object(
        sm103, "hc_mix_stats_sinkhorn_sm103", wraps=sm103.hc_mix_stats_sinkhorn_sm103
    ) as spy:
        pre_ref, post_ref, comb_ref = hc_mix_stats_sinkhorn_bf16x3(
            x, parts, scale, base, 20, EPS, EPS, decode_grid=True
        )
        spy.assert_not_called()

        pre, post, comb = hc_mix_stats_sinkhorn_bf16x3(
            x, parts, scale, base, 20, EPS, EPS, decode_grid=True, sm103_packed=w_packed
        )
        spy.assert_called_once()

    torch.testing.assert_close(pre, pre_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(post, post_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(comb, comb_ref, rtol=1e-4, atol=1e-4)


def test_hc_mix_sinkhorn_sm103_repack_and_cuda_graph():
    from sglang.kernels.ops.layernorm import mhc_mix_sinkhorn_sm103 as sm103
    from sglang.kernels.ops.layernorm.mhc import (
        hc_mix_stats_sinkhorn_bf16x3,
        split_bf16_hc_weight,
    )

    x, w1, scale, base = _hc_mix_inputs(48, seed=31)
    _, w2, _, _ = _hc_mix_inputs(48, seed=53)

    parts1 = split_bf16_hc_weight(w1)
    w_packed1 = sm103.pack_hc_weight_sm103(parts1[0], parts1[1])
    _, _, comb1 = hc_mix_stats_sinkhorn_bf16x3(
        x, parts1, scale, base, 20, EPS, EPS, decode_grid=True, sm103_packed=w_packed1
    )

    parts2 = split_bf16_hc_weight(w2)
    w_packed2 = sm103.pack_hc_weight_sm103(parts2[0], parts2[1])
    pre2, post2, comb2 = hc_mix_stats_sinkhorn_bf16x3(
        x, parts2, scale, base, 20, EPS, EPS, decode_grid=True, sm103_packed=w_packed2
    )
    assert not torch.allclose(comb1, comb2)

    # CUDA Graph capture & replay.
    g = torch.cuda.CUDAGraph()
    with (
        patch.object(
            sm103,
            "hc_mix_stats_sinkhorn_sm103",
            wraps=sm103.hc_mix_stats_sinkhorn_sm103,
        ) as spy,
        torch.cuda.graph(g),
    ):
        g_pre, g_post, g_comb = hc_mix_stats_sinkhorn_bf16x3(
            x,
            parts2,
            scale,
            base,
            20,
            EPS,
            EPS,
            decode_grid=True,
            sm103_packed=w_packed2,
        )
    spy.assert_called_once()
    g.replay()
    torch.testing.assert_close(g_pre, pre2, rtol=0, atol=0)
    torch.testing.assert_close(g_post, post2, rtol=0, atol=0)
    torch.testing.assert_close(g_comb, comb2, rtol=0, atol=0)


@pytest.mark.parametrize("m", [1, 3, 7, 15, 31, 64, 192, 256])
def test_hc_mix_sinkhorn_sm103_doubly_stochastic_invariants(m: int):
    from sglang.kernels.ops.layernorm import mhc_mix_sinkhorn_sm103 as sm103
    from sglang.kernels.ops.layernorm.mhc import split_bf16_hc_weight

    for large_logits in (False, True):
        x, w, scale, base = _hc_mix_inputs(m, large_logits=large_logits, seed=2026)
        parts = split_bf16_hc_weight(w)
        w_packed = sm103.pack_hc_weight_sm103(parts[0], parts[1])

        pre, post, comb = sm103.hc_mix_stats_sinkhorn_sm103(
            x, w_packed, scale, base, EPS, EPS
        )
        assert pre.shape == (m, 4) and post.shape == (m, 4) and comb.shape == (m, 4, 4)
        assert torch.isfinite(pre).all()
        assert torch.isfinite(post).all()
        assert torch.isfinite(comb).all()
        assert bool((pre >= EPS).all() and (pre <= 1.0 + 2 * EPS).all())
        assert bool((post >= 0.0).all() and (post <= 2.0 + 2 * EPS).all())
        # Each iteration ends with column normalization. Large logits can
        # require more than 20 iterations for the rows to converge.
        torch.testing.assert_close(
            comb.sum(dim=-2), torch.ones((m, 4), device="cuda"), rtol=1e-4, atol=1e-4
        )
        if not large_logits:
            torch.testing.assert_close(
                comb.sum(dim=-1),
                torch.ones((m, 4), device="cuda"),
                rtol=1e-3,
                atol=1e-3,
            )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
