# SPDX-License-Identifier: Apache-2.0
"""Unit tests for native spatial padding delegation in WanCausalConv3d."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sglang.multimodal_gen.configs.models.vaes.wanvae import (
    WanVAEArchConfig,
    WanVAEConfig,
)
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    VaeFastPathGate,
    use_vae_decode_quality,
)
from sglang.multimodal_gen.runtime.models.vaes.wan_vae_cuda_opt import (
    maybe_optimize_wan_vae,
)
from sglang.multimodal_gen.runtime.models.vaes.wanvae import (
    AutoencoderKLWan,
    WanCausalConv3d,
    _run_cached_causal_conv,
    _split_native_spatial_padding,
)


def _make_cl3d_conv(
    cin: int,
    cout: int,
    kernel_size: int | tuple[int, int, int] = 3,
    padding: int | tuple[int, int, int] = 1,
    dtype: torch.dtype = torch.float32,
    gate: VaeFastPathGate | None = None,
) -> WanCausalConv3d:
    conv = WanCausalConv3d(cin, cout, kernel_size, padding=padding).to(
        device="cuda", dtype=dtype
    )
    conv.weight.data = conv.weight.data.to(memory_format=torch.channels_last_3d)
    conv.eval()
    if gate is not None:
        conv._sgl_gate = gate
    return conv


def test_split_native_spatial_padding_guardrails():
    conv = WanCausalConv3d(16, 16, 3, padding=1)
    assert _split_native_spatial_padding(conv) is None

    gate = VaeFastPathGate()
    conv._sgl_gate = gate
    assert _split_native_spatial_padding(conv) is None

    gate.enabled = True
    assert _split_native_spatial_padding(conv) == ((0, 0, 0, 0, 2, 0), (0, 1, 1))

    # Asymmetric spatial padding must not split.
    conv._padding = (1, 1, 1, 0, 2, 0)
    assert _split_native_spatial_padding(conv) is None

    # Temporal-only (3, 1, 1) and pointwise (1, 1, 1) convs have zero spatial pad.
    t_conv = WanCausalConv3d(16, 16, (3, 1, 1), padding=(1, 0, 0))
    t_conv._sgl_gate = gate
    assert _split_native_spatial_padding(t_conv) is None

    pw_conv = WanCausalConv3d(16, 16, 1, padding=0)
    pw_conv._sgl_gate = gate
    assert _split_native_spatial_padding(pw_conv) is None

    # Non-zeros padding mode must not split.
    conv._padding = (1, 1, 1, 1, 2, 0)
    conv.padding_mode = "replicate"
    assert _split_native_spatial_padding(conv) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cached_causal_conv_delegates_spatial_padding_and_matches_oracle(
    dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
):
    torch.manual_seed(0)
    gate = VaeFastPathGate()
    conv = _make_cl3d_conv(32, 32, 3, padding=1, dtype=dtype, gate=gate)

    chunks = [
        torch.randn(1, 32, t, 32, 48, device="cuda", dtype=dtype).to(
            memory_format=torch.channels_last_3d
        )
        for t in (1, 1, 4, 4)
    ]
    residuals = [
        torch.randn(1, 32, t, 32, 48, device="cuda", dtype=dtype).to(
            memory_format=torch.channels_last_3d
        )
        for t in (1, 1, 4, 4)
    ]

    recorded_paddings: list[tuple[int, int, int]] = []
    orig_conv3d = F.conv3d

    def spy_conv3d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        recorded_paddings.append(
            tuple(padding) if isinstance(padding, tuple) else padding
        )
        return orig_conv3d(input, weight, bias, stride, padding, dilation, groups)

    monkeypatch.setattr(F, "conv3d", spy_conv3d)

    # Gate OFF ("exact"): must pass padding=(0, 0, 0) and match ungated reference bit-for-bit.
    gate.enabled = False
    cache_exact: list = [None]
    outs_exact = []
    with torch.inference_mode():
        for x, r in zip(chunks, residuals):
            outs_exact.append(
                _run_cached_causal_conv(conv, x, cache_exact, 0, residual=r)
            )
    assert recorded_paddings == [(0, 0, 0)] * len(chunks)

    # Compare against completely ungated conv -> 100% bitwise identical.
    del conv._sgl_gate
    cache_ref: list = [None]
    outs_ref = []
    with torch.inference_mode():
        for x, r in zip(chunks, residuals):
            outs_ref.append(_run_cached_causal_conv(conv, x, cache_ref, 0, residual=r))
    for a, b in zip(outs_exact, outs_ref):
        assert torch.equal(a, b)
    assert torch.equal(cache_exact[0], cache_ref[0])

    # Gate ON ("lossless"): must delegate padding=(0, 1, 1) to F.conv3d.
    conv._sgl_gate = gate
    gate.enabled = True
    recorded_paddings.clear()
    cache_fast: list = [None]
    outs_fast = []
    with torch.inference_mode():
        for x, r in zip(chunks, residuals):
            outs_fast.append(
                _run_cached_causal_conv(conv, x, cache_fast, 0, residual=r)
            )
    assert recorded_paddings == [(0, 1, 1)] * len(chunks)
    assert torch.equal(cache_fast[0], cache_ref[0])

    for fast, ref in zip(outs_fast, outs_ref):
        if dtype == torch.bfloat16:
            assert torch.equal(fast, ref)
        else:
            assert torch.allclose(fast, ref, atol=2e-3, rtol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cached_causal_conv_fp32_strict_oracle_parity():
    torch.manual_seed(7)
    gate = VaeFastPathGate()
    conv = _make_cl3d_conv(64, 64, 3, padding=1, dtype=torch.float32, gate=gate)
    x = torch.randn(1, 64, 4, 32, 64, device="cuda", dtype=torch.float32).to(
        memory_format=torch.channels_last_3d
    )
    prev_tf32 = torch.backends.cudnn.allow_tf32
    try:
        # Strict FP32 non-TF32 oracle (reference pad=(0,0,0) and native pad=(0,1,1)).
        torch.backends.cudnn.allow_tf32 = False
        with torch.inference_mode():
            gate.enabled = False
            out_fp32_ref = _run_cached_causal_conv(conv, x, [None], 0)
            gate.enabled = True
            out_fp32_native = _run_cached_causal_conv(conv, x, [None], 0)
        assert torch.allclose(out_fp32_native, out_fp32_ref, atol=1e-5, rtol=1e-5)

        # TF32 mode: native spatial padding must have no worse RMS error vs strict FP32 oracle.
        torch.backends.cudnn.allow_tf32 = True
        with torch.inference_mode():
            gate.enabled = False
            out_tf32_ref = _run_cached_causal_conv(conv, x, [None], 0)
            gate.enabled = True
            out_tf32_native = _run_cached_causal_conv(conv, x, [None], 0)
        rms_ref = (out_tf32_ref - out_fp32_ref).pow(2).mean().sqrt().item()
        rms_native = (out_tf32_native - out_fp32_ref).pow(2).mean().sqrt().item()
        assert rms_native <= rms_ref * 1.15 + 1e-6
    finally:
        torch.backends.cudnn.allow_tf32 = prev_tf32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("pad_t", [0, 1])
def test_uncached_forward_delegates_spatial_padding(
    pad_t: int, monkeypatch: pytest.MonkeyPatch
):
    torch.manual_seed(11)
    gate = VaeFastPathGate()
    conv = _make_cl3d_conv(
        32,
        32,
        (2 * pad_t + 1, 3, 3),
        padding=(pad_t, 1, 1),
        dtype=torch.bfloat16,
        gate=gate,
    )
    x = torch.randn(1, 32, 3, 32, 48, device="cuda", dtype=torch.bfloat16).to(
        memory_format=torch.channels_last_3d
    )

    seen: list[tuple[int, int, int]] = []
    orig_conv3d = F.conv3d

    def spy_conv3d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        seen.append(tuple(padding) if isinstance(padding, tuple) else padding)
        return orig_conv3d(input, weight, bias, stride, padding, dilation, groups)

    monkeypatch.setattr(F, "conv3d", spy_conv3d)

    with torch.inference_mode():
        gate.enabled = False
        ref = conv(x)
        assert seen == [(0, 0, 0)]

        seen.clear()
        gate.enabled = True
        out = conv(x)
        assert seen == [(0, 1, 1)]
        assert torch.equal(out, ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("wan22", [False, True])
def test_maybe_optimize_wan_vae_gates_only_decoder_causal_convs(wan22: bool):
    z_dim = 4
    channels = 12 if wan22 else 3
    config = WanVAEConfig(
        arch_config=WanVAEArchConfig(
            base_dim=8,
            z_dim=z_dim,
            dim_mult=(1, 2, 2, 2),
            num_res_blocks=1,
            latents_mean=(0.0,) * z_dim,
            latents_std=(1.0,) * z_dim,
            is_residual=wan22,
            in_channels=channels,
            out_channels=channels,
            patch_size=2 if wan22 else None,
        ),
        load_encoder=True,
    )
    torch.manual_seed(0)
    vae = AutoencoderKLWan(config).cuda().eval()
    for m in vae.modules():
        if isinstance(m, torch.nn.Conv3d):
            m.weight.data = m.weight.data.to(memory_format=torch.channels_last_3d)

    maybe_optimize_wan_vae(vae)

    dec_convs = [m for m in vae.decoder.modules() if type(m) is WanCausalConv3d]
    enc_convs = [m for m in vae.encoder.modules() if type(m) is WanCausalConv3d]
    assert len(dec_convs) > 0
    assert len(enc_convs) > 0
    assert all(getattr(m, "_sgl_gate", None) is not None for m in dec_convs)
    assert all(getattr(m, "_sgl_gate", None) is None for m in enc_convs)

    z = torch.randn(1, z_dim, 3, 4, 4, device="cuda", dtype=torch.float32)
    with torch.inference_mode():
        with use_vae_decode_quality(vae, "exact"):
            assert all(not m._sgl_gate.enabled for m in dec_convs)
            out_exact = vae.decode(z)
        with use_vae_decode_quality(vae, "lossless"):
            assert all(m._sgl_gate.enabled for m in dec_convs)
            out_lossless = vae.decode(z)
    assert out_exact.shape == out_lossless.shape
    assert torch.allclose(out_lossless, out_exact, atol=5e-3, rtol=1e-2)
