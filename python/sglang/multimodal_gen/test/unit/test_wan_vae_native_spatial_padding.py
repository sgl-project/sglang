# SPDX-License-Identifier: Apache-2.0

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
from sglang.multimodal_gen.test.quality_tier_admission import (
    assert_error_no_worse_than_reference,
)

# ROCm keeps the spatial padding in F.pad even with the fast path enabled.
_ENABLED_PADDING = (0, 1, 1) if torch.version.hip is None else (0, 0, 0)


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


@torch.inference_mode()
def _check_lossless_bf16(conv, x, baseline, candidate, residual=None):
    # Native padding can change cuDNN's reduction order. Score both paths
    # against one causal convolution over the full sequence.
    reference = F.conv3d(
        F.pad(x.double(), conv._padding), conv.weight.double(), conv.bias.double()
    )
    if residual is not None:
        reference += residual.double()
    assert torch.isfinite(baseline).all() and torch.isfinite(candidate).all()
    assert_error_no_worse_than_reference(
        reference_fp64=reference,
        baseline=baseline,
        candidate=candidate,
        max_error_ratio=1.05,
    )


@pytest.fixture
def paddings(monkeypatch):
    seen = []
    conv3d = F.conv3d

    def record(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        seen.append(padding)
        return conv3d(input, weight, bias, stride, padding, dilation, groups)

    monkeypatch.setattr(F, "conv3d", record)
    return seen


def test_split_native_spatial_padding_guardrails():
    conv = WanCausalConv3d(16, 16, 3, padding=1)
    assert _split_native_spatial_padding(conv) is None

    gate = VaeFastPathGate()
    conv._sgl_gate = gate
    assert _split_native_spatial_padding(conv) is None

    gate.enabled = True
    expected = ((0, 0, 0, 0, 2, 0), (0, 1, 1)) if torch.version.hip is None else None
    assert _split_native_spatial_padding(conv) == expected

    # Asymmetric spatial padding must not split.
    conv._padding = (1, 1, 1, 0, 2, 0)
    assert _split_native_spatial_padding(conv) is None

    conv._padding = (0, 0, 0, 0, 2, 0)
    assert _split_native_spatial_padding(conv) is None

    conv._padding = (1, 1, 1, 1, 2, 0)
    conv.padding_mode = "replicate"
    assert _split_native_spatial_padding(conv) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cached_spatial_padding_preserves_frames_and_history(
    dtype: torch.dtype, paddings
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
    residuals = [torch.randn_like(chunk) for chunk in chunks]

    @torch.inference_mode()
    def run(expected_padding):
        paddings.clear()
        cache = [None]
        outputs = [
            _run_cached_causal_conv(conv, x, cache, 0, residual=r)
            for x, r in zip(chunks, residuals, strict=True)
        ]
        assert paddings == [expected_padding] * len(chunks)
        return torch.cat(outputs, dim=2), cache[0]

    del conv._sgl_gate
    outs_ref, cache_ref = run((0, 0, 0))
    conv._sgl_gate = gate
    gate.enabled = False
    outs_exact, cache_exact = run((0, 0, 0))
    assert torch.equal(outs_exact, outs_ref)
    assert torch.equal(cache_exact, cache_ref)

    gate.enabled = True
    outs_fast, cache_fast = run(_ENABLED_PADDING)
    assert torch.equal(cache_fast, cache_ref)
    if dtype == torch.bfloat16:
        _check_lossless_bf16(
            conv,
            torch.cat(chunks, dim=2),
            outs_ref,
            outs_fast,
            torch.cat(residuals, dim=2),
        )
    else:
        torch.testing.assert_close(outs_fast, outs_ref, atol=2e-3, rtol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cached_causal_conv_fp32_strict_oracle_parity(monkeypatch):
    torch.manual_seed(7)
    gate = VaeFastPathGate()
    conv = _make_cl3d_conv(64, 64, 3, padding=1, dtype=torch.float32, gate=gate)
    x = torch.randn(1, 64, 4, 32, 64, device="cuda", dtype=torch.float32).to(
        memory_format=torch.channels_last_3d
    )

    @torch.inference_mode()
    def compare(tf32):
        monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", tf32)
        gate.enabled = False
        reference = _run_cached_causal_conv(conv, x, [None], 0)
        gate.enabled = True
        native = _run_cached_causal_conv(conv, x, [None], 0)
        return reference, native

    oracle, native = compare(False)
    torch.testing.assert_close(native, oracle, atol=1e-5, rtol=1e-5)
    ref_tf32, native_tf32 = compare(True)
    rms_ref = (ref_tf32 - oracle).square().mean().sqrt()
    rms_native = (native_tf32 - oracle).square().mean().sqrt()
    assert rms_native <= rms_ref * 1.15 + 1e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("pad_t", [0, 1])
def test_uncached_forward_spatial_padding(pad_t: int, paddings):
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

    with torch.inference_mode():
        gate.enabled = False
        ref = conv(x)
        assert paddings == [(0, 0, 0)]

        paddings.clear()
        gate.enabled = True
        out = conv(x)
        assert paddings == [_ENABLED_PADDING]
        _check_lossless_bf16(conv, x, ref, out)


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
    assert dec_convs and enc_convs
    assert all(getattr(m, "_sgl_gate", None) is None for m in enc_convs)

    z = torch.randn(1, z_dim, 3, 4, 4, device="cuda", dtype=torch.float32)
    with torch.inference_mode():
        with use_vae_decode_quality(vae, "exact"):
            assert all(not m._sgl_gate.enabled for m in dec_convs)
            out_exact = vae.decode(z)
        with use_vae_decode_quality(vae, "lossless"):
            assert all(m._sgl_gate.enabled for m in dec_convs)
            out_lossless = vae.decode(z)
    torch.testing.assert_close(out_lossless, out_exact, atol=5e-3, rtol=1e-2)
