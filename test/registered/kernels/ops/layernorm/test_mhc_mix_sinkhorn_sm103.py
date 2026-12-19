"""SM103a fast mHC HC-mix and Sinkhorn decode kernel tests."""

import sys
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.arch import current_arch
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-c", runner_config="2-gpu-gb300")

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


def _hc_mix_fp32_ref(
    x: torch.Tensor,
    w: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    iters: int = 20,
    rms_eps: float = EPS,
    hc_eps: float = EPS,
):
    x_f32 = x.float()
    inv_rms = torch.rsqrt(x_f32.square().mean(dim=-1, keepdim=True) + rms_eps)
    mix = (x_f32 @ w.t()) * inv_rms
    pre = torch.sigmoid(mix[:, :4] * scale[0] + base[:4]) + hc_eps
    post = 2.0 * torch.sigmoid(mix[:, 4:8] * scale[1] + base[4:8])
    comb = (mix[:, 8:24] * scale[2] + base[8:24]).view(-1, 4, 4)
    comb = torch.softmax(comb, dim=-1) + hc_eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + hc_eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    return pre, post, comb


@pytest.mark.parametrize(
    "m",
    [
        1,
        16,
        32,
        33,
        96,
        128,
        192,
        256,
        257,
        288,
        300,
        512,
        645,
        768,
        960,
        1024,
        1536,
        2047,
        2048,
    ],
)
@pytest.mark.parametrize("large_logits", [False, True])
def test_hc_mix_sinkhorn_sm103_matches_fallback(
    m: int, large_logits: bool, monkeypatch: pytest.MonkeyPatch
):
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
        monkeypatch.setenv("SGLANG_ENABLE_SM103_MHC_MIX", "0")
        pre_ref, post_ref, comb_ref = hc_mix_stats_sinkhorn_bf16x3(
            x, parts, scale, base, 20, EPS, EPS, decode_grid=True, sm103_packed=w_packed
        )
        spy.assert_not_called()

        monkeypatch.setenv("SGLANG_ENABLE_SM103_MHC_MIX", "1")
        pre, post, comb = hc_mix_stats_sinkhorn_bf16x3(
            x, parts, scale, base, 20, EPS, EPS, decode_grid=True, sm103_packed=w_packed
        )
        spy.assert_called_once()

    torch.testing.assert_close(pre, pre_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(post, post_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(comb, comb_ref, rtol=1e-4, atol=1e-4)

    pre_f32, post_f32, comb_f32 = _hc_mix_fp32_ref(x, w, scale, base)
    torch.testing.assert_close(pre, pre_f32, rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(post, post_f32, rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(comb, comb_f32, rtol=2e-4, atol=2e-4)


def test_hc_mix_sinkhorn_sm103_empty_and_above_max_fallback(
    monkeypatch: pytest.MonkeyPatch,
):
    from sglang.kernels.ops.layernorm import mhc_mix_sinkhorn_sm103 as sm103
    from sglang.kernels.ops.layernorm.mhc import (
        hc_mix_stats_sinkhorn_bf16x3,
        split_bf16_hc_weight,
    )

    monkeypatch.setenv("SGLANG_ENABLE_SM103_MHC_MIX", "1")
    x0, w, scale, base = _hc_mix_inputs(0, seed=7)
    parts = split_bf16_hc_weight(w)
    w_packed = sm103.pack_hc_weight_sm103(parts[0], parts[1])
    pre0, post0, comb0 = sm103.hc_mix_stats_sinkhorn_sm103(
        x0, w_packed, scale, base, EPS, EPS
    )
    assert pre0.shape == (0, 4)
    assert post0.shape == (0, 4)
    assert comb0.shape == (0, 4, 4)

    x_big, w_big, scale_big, base_big = _hc_mix_inputs(2049, seed=9)
    parts_big = split_bf16_hc_weight(w_big)
    w_packed_big = sm103.pack_hc_weight_sm103(parts_big[0], parts_big[1])
    with patch.object(
        sm103, "hc_mix_stats_sinkhorn_sm103", wraps=sm103.hc_mix_stats_sinkhorn_sm103
    ) as spy:
        pre_b, post_b, comb_b = hc_mix_stats_sinkhorn_bf16x3(
            x_big,
            parts_big,
            scale_big,
            base_big,
            20,
            EPS,
            EPS,
            decode_grid=True,
            sm103_packed=w_packed_big,
        )
        spy.assert_not_called()
    assert pre_b.shape == (2049, 4)
    assert post_b.shape == (2049, 4)
    assert comb_b.shape == (2049, 4, 4)


@pytest.mark.parametrize("m", [48, 960])
def test_hc_mix_sinkhorn_sm103_repack_and_cuda_graph(
    m: int, monkeypatch: pytest.MonkeyPatch
):
    from sglang.kernels.ops.layernorm import mhc_mix_sinkhorn_sm103 as sm103
    from sglang.kernels.ops.layernorm.mhc import (
        hc_mix_stats_sinkhorn_bf16x3,
        split_bf16_hc_weight,
    )

    monkeypatch.setenv("SGLANG_ENABLE_SM103_MHC_MIX", "1")
    x, w1, scale, base = _hc_mix_inputs(m, seed=31)
    _, w2, _, _ = _hc_mix_inputs(m, seed=53)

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


def test_hc_mix_sinkhorn_sm103_direct_packed_fallback():
    from sglang.kernels.ops.layernorm import mhc_mix_sinkhorn_sm103 as sm103
    from sglang.kernels.ops.layernorm.mhc import split_bf16_hc_weight

    x, w, scale, base = _hc_mix_inputs(960, large_logits=False, seed=77)
    parts = split_bf16_hc_weight(w)
    w_packed = sm103.pack_hc_weight_sm103(parts[0], parts[1])
    pre, post, comb = sm103.hc_mix_stats_sinkhorn_sm103(
        x, w_packed, scale, base, EPS, EPS
    )
    pre_ref, post_ref, comb_ref = _hc_mix_fp32_ref(x, w, scale, base)
    torch.testing.assert_close(pre, pre_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(post, post_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(comb, comb_ref, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
