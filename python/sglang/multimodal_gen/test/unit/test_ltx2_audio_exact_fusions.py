# SPDX-License-Identifier: Apache-2.0
"""LTX audio VAE exact fast path must reproduce the eager modules bit for bit.

``LTX2AudioCausalConv2d`` takes ``silu(LTX2AudioPixelNorm(x))`` as a fused
prologue written straight into its padded NCHW input (the ``pixel_norm_silu_2d``
kernel), replacing pow -> mean -> div -> SiLU -> pad -> conv cast. The oracle
is the same module with the kernel unmounted, which runs the original aten chain.
"""

from contextlib import contextmanager
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    BitExactFusionGate,
    can_use_pixel_norm_silu_2d,
    pixel_norm_silu_2d,
)
from sglang.multimodal_gen.runtime.models.vaes import ltx_2_audio as vae_module
from sglang.multimodal_gen.runtime.models.vaes.ltx_2_audio import (
    LTX2AudioCausalConv2d,
    LTX2AudioDecoder,
    LTX2AudioEncoder,
    LTX2AudioPixelNorm,
    LTX2AudioResnetBlock,
)
from sglang.multimodal_gen.runtime.platforms import current_platform

# ROCm also reports torch.cuda.is_available(); the kernels mount on CUDA only.
cuda_only = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="needs the CUDA kernels"
)

# (weight dtype, autocast dtype or None)
PRECISIONS = [
    (torch.bfloat16, torch.bfloat16),
    (torch.float16, torch.float16),
    (torch.float32, torch.bfloat16),
    (torch.float32, None),
]


@contextmanager
def _eager():
    with mock.patch.multiple(
        vae_module,
        pixel_norm_silu_2d=None,
        can_use_pixel_norm_silu_2d=None,
    ):
        yield


@contextmanager
def _precision(autocast_dtype):
    with (
        torch.no_grad(),
        torch.autocast(
            "cuda",
            dtype=autocast_dtype or torch.bfloat16,
            enabled=autocast_dtype is not None,
        ),
    ):
        yield


@contextmanager
def _counting(name):
    calls = []
    real = getattr(vae_module, name)

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    with mock.patch.object(vae_module, name, spy):
        yield calls


def _bits(t):
    return t.contiguous().view(torch.int16)


def _reference_pad(norm, x, padding, out_dtype, eps):
    """Eager ``F.pad(F.silu(norm(x)), padding)`` rounded to the conv dtype."""
    xf = x.float()
    rms = torch.sqrt(torch.mean(xf**2, dim=1, keepdim=True) + eps)
    return F.pad(F.silu(xf / rms), padding).to(out_dtype)


@cuda_only
@pytest.mark.parametrize(
    "x_dtype,out_dtype",
    [(torch.bfloat16, torch.bfloat16), (torch.float32, torch.float32)],
)
@pytest.mark.parametrize("shape", [(1, 64, 7, 5), (2, 128, 9, 16), (1, 512, 4, 12)])
def test_pixel_norm_silu_2d_matches_reference(x_dtype, out_dtype, shape):
    torch.manual_seed(0)
    eps = 1e-6
    x = (torch.randn(shape, device="cuda") * 1.5).to(x_dtype).contiguous()
    b, c, t, f = shape
    out = torch.zeros(b, c, t + 2, f + 2, dtype=out_dtype, device="cuda")
    assert can_use_pixel_norm_silu_2d(x, eps, out)
    pixel_norm_silu_2d(x, eps, out, pad_top=2, pad_left=1)
    ref = _reference_pad(
        LTX2AudioPixelNorm(dim=1, eps=eps), x, (1, 1, 2, 0), out_dtype, eps
    )
    assert torch.equal(_bits(out), _bits(ref))
    # borders stay zero
    assert out[:, :, :2].abs().max().item() == 0.0
    assert out[:, :, :, 0].abs().max().item() == 0.0
    assert out[:, :, :, -1].abs().max().item() == 0.0


def test_pixel_norm_silu_2d_rejects_unsupported_inputs():
    x = torch.randn(1, 8, 4, 4)
    out = torch.zeros(1, 8, 6, 6)
    assert not can_use_pixel_norm_silu_2d(x, 1e-6, out)  # CPU
    if not current_platform.is_cuda():
        return
    xg = x.cuda().bfloat16()
    assert not can_use_pixel_norm_silu_2d(
        xg, 1e-6, torch.zeros(1, 8, 3, 6, dtype=torch.bfloat16, device="cuda")
    )
    assert not can_use_pixel_norm_silu_2d(
        xg, 1e-6, torch.zeros(1, 4, 6, 6, dtype=torch.bfloat16, device="cuda")
    )
    assert not can_use_pixel_norm_silu_2d(
        xg,
        1e-6,
        torch.zeros(1, 8, 6, 6, dtype=torch.bfloat16, device="cuda").transpose(2, 3),
    )
    with pytest.raises(ValueError):
        pixel_norm_silu_2d(
            xg,
            1e-6,
            torch.zeros(1, 8, 6, 6, dtype=torch.bfloat16, device="cuda"),
            pad_top=4,
            pad_left=0,
        )


@cuda_only
@pytest.mark.parametrize("x_dtype,autocast_dtype", PRECISIONS)
def test_causal_conv_norm_prologue_matches_eager(x_dtype, autocast_dtype):
    torch.manual_seed(0)
    wdt = autocast_dtype or x_dtype
    conv = (
        LTX2AudioCausalConv2d(24, 32, kernel_size=3, causality_axis="height")
        .to("cuda", wdt)
        .eval()
    )
    norm = LTX2AudioPixelNorm(dim=1, eps=1e-6)
    x = torch.randn(2, 24, 9, 7, device="cuda").to(x_dtype)
    with _precision(autocast_dtype):
        with _eager():
            ref = conv(F.silu(norm(x)))
        with _counting("pixel_norm_silu_2d") as norms:
            out = conv(x, norm=norm)
    assert len(norms) == 1
    assert not vae_module._NORM_SILU_FUSION.disabled
    assert out.dtype == ref.dtype
    assert torch.equal(_bits(out), _bits(ref))


@cuda_only
@pytest.mark.parametrize("x_dtype,autocast_dtype", PRECISIONS)
def test_audio_resnet_block_matches_eager(x_dtype, autocast_dtype):
    torch.manual_seed(0)
    wdt = autocast_dtype or x_dtype
    block = (
        LTX2AudioResnetBlock(
            in_channels=32,
            out_channels=32,
            temb_channels=0,
            dropout=0.0,
            norm_type="pixel",
            causality_axis="height",
        )
        .to("cuda", wdt)
        .eval()
    )
    x = torch.randn(1, 32, 6, 5, device="cuda").to(x_dtype)
    with _precision(autocast_dtype):
        with _eager():
            ref = block(x)
        with _counting("pixel_norm_silu_2d") as norms:
            out = block(x)
    assert len(norms) == 2
    assert torch.equal(_bits(out), _bits(ref))


@cuda_only
def test_decoder_and_encoder_match_eager():
    torch.manual_seed(0)
    kw = dict(
        base_channels=32,
        output_channels=2,
        num_res_blocks=1,
        attn_resolutions=None,
        in_channels=2,
        resolution=64,
        latent_channels=8,
        ch_mult=(1, 2, 4),
        norm_type="pixel",
        causality_axis="height",
        dropout=0.0,
        mid_block_add_attention=False,
        sample_rate=16000,
        mel_hop_length=160,
        is_causal=True,
        mel_bins=16,
    )
    dec = LTX2AudioDecoder(**kw).cuda().to(torch.bfloat16).eval()
    z = torch.randn(1, 8, 12, 4, device="cuda", dtype=torch.bfloat16) * 0.5
    with _precision(torch.bfloat16):
        with _eager():
            dref = dec(z)
        dout = dec(z)
    assert torch.equal(_bits(dout), _bits(dref))

    enc = LTX2AudioEncoder(**kw).cuda().to(torch.bfloat16).eval()
    mel = torch.randn(1, 2, 45, 16, device="cuda", dtype=torch.bfloat16)
    with _precision(torch.bfloat16):
        mref = enc(mel)
        mout = enc(mel)
    assert torch.equal(_bits(mout), _bits(mref))


@cuda_only
def test_mismatch_keeps_eager_chain():
    torch.manual_seed(0)
    conv = (
        LTX2AudioCausalConv2d(16, 16, kernel_size=3, causality_axis="height")
        .cuda()
        .to(torch.bfloat16)
        .eval()
    )
    norm = LTX2AudioPixelNorm(dim=1, eps=1e-6)
    x = torch.randn(1, 16, 5, 4, device="cuda", dtype=torch.bfloat16)

    def wrong(x, eps, out, **kwargs):
        return out.fill_(1.0)

    gate = BitExactFusionGate("test LTX audio pixel norm", per_signature=True)
    with _precision(torch.bfloat16):
        with _eager():
            ref = conv(F.silu(norm(x)))
        with mock.patch.multiple(
            vae_module, pixel_norm_silu_2d=wrong, _NORM_SILU_FUSION=gate
        ):
            assert torch.equal(conv(x, norm=norm), ref)
            assert gate.disabled
            assert torch.equal(conv(x, norm=norm), ref)
