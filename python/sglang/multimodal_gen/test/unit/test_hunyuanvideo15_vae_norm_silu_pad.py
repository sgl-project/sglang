# SPDX-License-Identifier: Apache-2.0

import contextlib

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    BitExactFusionGate,
    can_use_rmsnorm_silu_causal_pad,
    rmsnorm_silu_causal_pad,
)
from sglang.multimodal_gen.configs.models.vaes.hunyuanvae import (
    HunyuanVideo15VAEArchConfig,
)
from sglang.multimodal_gen.runtime.models.vaes import hunyuanvae
from sglang.multimodal_gen.runtime.models.vaes.hunyuanvae import (
    HunyuanVideo15Decoder3D,
    HunyuanVideo15Encoder3D,
    HunyuanVideo15ResnetBlock,
)
from sglang.multimodal_gen.runtime.models.vaes.wanvae import WanRMS_norm

CAUSAL_PAD = (1, 1, 1, 1, 2, 0)


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.view(torch.int16 if tensor.element_size() == 2 else torch.int32)


def _equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == b.dtype and torch.equal(_bits(a), _bits(b))


def _autocast(dtype):
    return (
        contextlib.nullcontext()
        if dtype == torch.float32
        else torch.autocast("cuda", dtype=dtype)
    )


def _randomize_gamma(module: torch.nn.Module) -> None:
    with torch.no_grad():
        for name, param in module.named_parameters():
            if name.endswith("gamma"):
                param.copy_(torch.randn_like(param) * 0.2 + 1.0)


def _small_arch() -> HunyuanVideo15VAEArchConfig:
    return HunyuanVideo15VAEArchConfig(
        latent_channels=2,
        block_out_channels=(8, 16),
        layers_per_block=1,
        spatial_compression_ratio=2,
        temporal_compression_ratio=1,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(1, 12, 2, 5, 7), (2, 8, 1, 3, 9), (1, 24, 3, 4, 5)])
def test_rmsnorm_silu_causal_pad_is_bit_exact(dtype, shape):
    torch.manual_seed(0)
    x = torch.randn(shape, device="cuda", dtype=dtype)
    gamma = torch.randn(shape[1], 1, 1, 1, device="cuda", dtype=dtype) * 0.2 + 1.0
    scale = shape[1] ** 0.5
    b, c, t, h, w = shape
    out = torch.empty((b, c, t + 2, h + 2, w + 2), dtype=dtype, device="cuda")
    with _autocast(dtype):
        denominator = x.norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
        reference = F.pad(
            F.silu(F.normalize(x, dim=1) * scale * gamma + 0.0),
            CAUSAL_PAD,
            mode="replicate",
        ).to(dtype)
    assert denominator.dtype == torch.float32
    assert can_use_rmsnorm_silu_causal_pad(x, denominator, gamma, out)
    rmsnorm_silu_causal_pad(x, denominator, gamma, scale, out)
    assert _equal(out, reference)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_rmsnorm_silu_causal_pad_rejects_unsupported_inputs():
    torch.manual_seed(0)
    x = torch.randn(1, 12, 2, 5, 7, device="cuda", dtype=torch.float16)
    gamma = torch.ones(12, 1, 1, 1, device="cuda", dtype=torch.float16)
    out = torch.empty((1, 12, 4, 7, 9), device="cuda", dtype=torch.float16)
    # Outside autocast the norm stays half precision: the half chain is not
    # replayed by this kernel.
    denominator = x.norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
    assert denominator.dtype == torch.float16
    assert not can_use_rmsnorm_silu_causal_pad(x, denominator, gamma, out)
    fp32_denominator = denominator.float()
    assert not can_use_rmsnorm_silu_causal_pad(
        x.to(memory_format=torch.channels_last_3d), fp32_denominator, gamma, out
    )
    assert not can_use_rmsnorm_silu_causal_pad(
        x,
        fp32_denominator,
        gamma,
        torch.empty((1, 12, 4, 7, 8), device="cuda", dtype=torch.float16),
    )
    with pytest.raises(ValueError):
        rmsnorm_silu_causal_pad(x, denominator, gamma, 12**0.5, out)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_resnet_block_fused_path_is_bit_exact(monkeypatch):
    torch.manual_seed(0)
    block = HunyuanVideo15ResnetBlock(8, 16).cuda().to(torch.float16)
    _randomize_gamma(block)
    x = torch.randn(1, 8, 2, 5, 6, device="cuda", dtype=torch.float16)
    calls = []
    kernel = hunyuanvae.rmsnorm_silu_causal_pad

    def counting(*args, **kwargs):
        calls.append(1)
        return kernel(*args, **kwargs)

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        monkeypatch.setattr(hunyuanvae, "rmsnorm_silu_causal_pad", counting)
        fused = block(x)
        monkeypatch.setattr(hunyuanvae, "rmsnorm_silu_causal_pad", None)
        eager = block(x)
    assert len(calls) == 2
    assert _equal(fused, eager)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_decoder_fused_path_is_bit_exact(monkeypatch):
    torch.manual_seed(1)
    decoder = HunyuanVideo15Decoder3D(_small_arch()).cuda().to(torch.float16)
    _randomize_gamma(decoder)
    z = torch.randn(1, 2, 1, 4, 4, device="cuda", dtype=torch.float16)
    calls = []
    kernel = hunyuanvae.rmsnorm_silu_causal_pad

    def counting(*args, **kwargs):
        calls.append(1)
        return kernel(*args, **kwargs)

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        monkeypatch.setattr(hunyuanvae, "rmsnorm_silu_causal_pad", counting)
        fused = decoder(z)
        fused_calls = len(calls)
        monkeypatch.setattr(hunyuanvae, "rmsnorm_silu_causal_pad", None)
        eager = decoder(z)
    assert fused_calls > 0
    assert _equal(fused, eager)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_encoder_fused_path_is_bit_exact(monkeypatch):
    torch.manual_seed(2)
    encoder = HunyuanVideo15Encoder3D(_small_arch()).cuda().to(torch.float16)
    _randomize_gamma(encoder)
    x = torch.randn(1, 3, 3, 8, 8, device="cuda", dtype=torch.float16)
    calls = []
    kernel = hunyuanvae.rmsnorm_silu_causal_pad

    def counting(*args, **kwargs):
        calls.append(1)
        return kernel(*args, **kwargs)

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        monkeypatch.setattr(hunyuanvae, "rmsnorm_silu_causal_pad", counting)
        fused = encoder(x)
        fused_calls = len(calls)
        monkeypatch.setattr(hunyuanvae, "rmsnorm_silu_causal_pad", None)
        eager = encoder(x)
    assert fused_calls > 0
    assert _equal(fused, eager)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_norm_silu_causal_conv_declines_unsupported_inputs():
    torch.manual_seed(0)
    norm = WanRMS_norm(8, images=False).cuda().to(torch.float16)
    conv = hunyuanvae.HunyuanVideoCausalConv3d(8, 8, kernel_size=3)
    conv = conv.cuda().to(torch.float16)
    x = torch.randn(1, 8, 2, 4, 4, device="cuda", dtype=torch.float16)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        assert hunyuanvae._norm_silu_causal_conv(norm, conv, x) is not None
        non_contiguous = x.to(memory_format=torch.channels_last_3d)
        assert hunyuanvae._norm_silu_causal_conv(norm, conv, non_contiguous) is None
        with torch.enable_grad():
            assert hunyuanvae._norm_silu_causal_conv(norm, conv, x) is None
        affine = WanRMS_norm(8, images=False, bias=True).cuda().to(torch.float16)
        assert hunyuanvae._norm_silu_causal_conv(affine, conv, x) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    "x_dtype,autocast_dtype",
    [
        (torch.float16, torch.bfloat16),
        (torch.bfloat16, torch.float16),
        (torch.float32, torch.bfloat16),
        (torch.float32, torch.float16),
    ],
)
def test_norm_silu_causal_conv_rounds_to_conv_autocast_dtype(
    x_dtype, autocast_dtype, monkeypatch
):
    """The fused store rounds once to the dtype the Conv3d reads, like the
    eager autocast cast, even when ``x.dtype`` differs from the autocast dtype."""
    torch.manual_seed(0)
    norm = WanRMS_norm(8, images=False).cuda().to(autocast_dtype)
    _randomize_gamma(norm)
    conv = hunyuanvae.HunyuanVideoCausalConv3d(8, 8, kernel_size=3)
    conv = conv.cuda().to(autocast_dtype)
    x = torch.randn(1, 8, 2, 4, 4, device="cuda", dtype=x_dtype)
    calls = []
    kernel = hunyuanvae.rmsnorm_silu_causal_pad

    def counting(*args, **kwargs):
        calls.append(1)
        return kernel(*args, **kwargs)

    gate = BitExactFusionGate("test", per_signature=True)
    with torch.no_grad(), torch.autocast("cuda", dtype=autocast_dtype):
        monkeypatch.setattr(hunyuanvae, "_RMSNORM_SILU_PAD_FUSION", gate)
        monkeypatch.setattr(hunyuanvae, "rmsnorm_silu_causal_pad", counting)
        fused = hunyuanvae._norm_silu_causal_conv(norm, conv, x)
        monkeypatch.setattr(hunyuanvae, "rmsnorm_silu_causal_pad", None)
        eager = conv(F.silu(norm(x)))
    assert len(calls) == 1
    assert not gate.disabled and gate.verified
    assert fused is not None and fused.dtype == eager.dtype == autocast_dtype
    assert _equal(fused, eager)
