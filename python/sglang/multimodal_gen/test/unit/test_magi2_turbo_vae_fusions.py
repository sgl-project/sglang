# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 Turbo VAE channel RMSNorm + activation fusion must match eager bit for bit.

``rms_norm_channels`` followed by the block activation runs as several full-size
passes per norm in eager. The fused kernel keeps aten's fp32 channel mean and
replays the pointwise tail; the oracle is the same module with the kernel
unmounted, which runs the original aten chain.
"""

from contextlib import contextmanager
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    BitExactFusionGate,
    can_use_channel_rms_norm_act,
    channel_rms_norm_act,
)
from sglang.multimodal_gen.configs.models.vaes.magi2 import Magi2TurboVAEConfig
from sglang.multimodal_gen.runtime.models.vaes import magi2_turbo_vae as vae_module
from sglang.multimodal_gen.runtime.models.vaes.magi2_turbo_vae import (
    RESNET_INNER_NORM_EPS,
    Magi2TurboDecoder3d,
    Magi2TurboResnetBlock,
    Magi2TurboVAE,
    rms_norm_channels,
)
from sglang.multimodal_gen.runtime.platforms import current_platform

cuda_only = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="needs the CUDA Triton kernel"
)


@contextmanager
def _eager():
    with mock.patch.multiple(
        vae_module,
        channel_rms_norm_act=None,
        can_use_channel_rms_norm_act=None,
    ):
        yield


def _reference(x, eps, act):
    h = rms_norm_channels(x, eps)
    if act == "silu":
        return F.silu(h)
    if act == "relu":
        return F.relu(h)
    return h


def _small_resnet(in_channels, out_channels, after_upsample=False):
    return (
        Magi2TurboResnetBlock(
            in_channels=in_channels,
            out_channels=out_channels,
            norm_eps=1e-6,
            is_dw_conv=False,
            dw_kernel_size=5,
            after_upsample=after_upsample,
        )
        .cuda()
        .bfloat16()
        .eval()
    )


@cuda_only
@pytest.mark.parametrize("act", ["silu", "relu", "none"])
@pytest.mark.parametrize(
    "shape",
    [
        (1, 48, 2, 4, 5),
        (2, 32, 2, 5, 7),
        (1, 64, 8, 8),
        (1, 512, 2, 3, 3),
    ],
)
def test_kernel_matches_eager_bit_for_bit(shape, act):
    torch.manual_seed(0)
    x = (torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 3).clamp(-6, 6)
    assert can_use_channel_rms_norm_act(x, act)
    got = channel_rms_norm_act(x, RESNET_INNER_NORM_EPS, act)
    ref = _reference(x, RESNET_INNER_NORM_EPS, act)
    assert torch.equal(got.view(torch.int16), ref.view(torch.int16))


@cuda_only
def test_unsupported_inputs_stay_out_of_the_kernel():
    bf16 = torch.randn(1, 16, 2, 4, 4, device="cuda", dtype=torch.bfloat16)
    assert not can_use_channel_rms_norm_act(bf16.float(), "silu")
    assert not can_use_channel_rms_norm_act(bf16, "gelu")
    assert not can_use_channel_rms_norm_act(bf16.transpose(3, 4), "silu")
    assert not can_use_channel_rms_norm_act(bf16[:, :1], "silu")
    with pytest.raises(ValueError):
        channel_rms_norm_act(bf16.float(), RESNET_INNER_NORM_EPS, "silu")


@cuda_only
def test_resnet_block_matches_eager():
    torch.manual_seed(0)
    for in_channels, out_channels, after_upsample in (
        (64, 64, False),
        (64, 128, False),
        (128, 128, True),
    ):
        block = _small_resnet(in_channels, out_channels, after_upsample)
        x = torch.randn(1, in_channels, 3, 4, 5, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad(), _eager():
            ref = block(x)
        with torch.no_grad():
            out = block(x)
        assert torch.equal(out.view(torch.int16), ref.view(torch.int16))


@cuda_only
def test_decoder_matches_eager_and_uses_the_kernel():
    torch.manual_seed(0)
    decoder = (
        Magi2TurboDecoder3d(arch_config=Magi2TurboVAEConfig().arch_config)
        .cuda()
        .bfloat16()
        .eval()
    )
    z = torch.randn(1, 48, 7, 4, 4, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad(), _eager():
        ref = decoder(z, is_first_chunk=True).clone()
    calls = []
    real = vae_module.channel_rms_norm_act

    def spy(x, eps, act):
        calls.append(act)
        return real(x, eps, act)

    with torch.no_grad(), mock.patch.object(vae_module, "channel_rms_norm_act", spy):
        out = decoder(z, is_first_chunk=True)
    # 34 norms in the decoder: entry (silu/relu), second (silu) and shortcut
    # (none) of every resnet block, plus the decoder-wide norm before conv_out.
    assert len(calls) == 34
    assert set(calls) == {"silu", "relu", "none"}
    assert not vae_module._NORM_ACT_GATE.disabled
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))


@cuda_only
def test_vae_decode_matches_eager():
    torch.manual_seed(0)
    vae = Magi2TurboVAE(Magi2TurboVAEConfig()).cuda().bfloat16().eval()
    z = torch.randn(1, 48, 9, 2, 2, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad(), _eager():
        ref = vae.decode(z).clone()
    with torch.no_grad():
        out = vae.decode(z)
    assert out.shape == ref.shape
    assert out.shape[2] == (z.shape[2] - 1) * vae.temporal_compression_ratio + 1
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))


@cuda_only
def test_mismatching_kernel_falls_back_to_eager():
    torch.manual_seed(0)
    block = _small_resnet(64, 64)
    x = torch.randn(1, 64, 3, 4, 5, device="cuda", dtype=torch.bfloat16)
    gate = BitExactFusionGate("test MAGI-2 norm act", per_signature=True)

    def wrong(x, eps, act):
        return torch.zeros_like(x)

    with torch.no_grad(), _eager():
        ref = block(x).clone()
    with (
        torch.no_grad(),
        mock.patch.multiple(
            vae_module, channel_rms_norm_act=wrong, _NORM_ACT_GATE=gate
        ),
    ):
        assert torch.equal(block(x).view(torch.int16), ref.view(torch.int16))
        assert gate.disabled
        assert torch.equal(block(x).view(torch.int16), ref.view(torch.int16))


def test_cpu_stays_eager():
    torch.manual_seed(0)
    x = torch.randn(1, 16, 2, 3, 3, dtype=torch.bfloat16)
    assert not can_use_channel_rms_norm_act(x, "silu")
    got = vae_module._norm_act(x, RESNET_INNER_NORM_EPS, "silu")
    assert torch.equal(got, _reference(x, RESNET_INNER_NORM_EPS, "silu"))
    # A non-contiguous activation (the post-upsample rearrange) is made
    # contiguous before the kernel and still matches the eager chain.
    x_nc = torch.randn(1, 16, 3, 4, 5, dtype=torch.bfloat16).permute(0, 1, 4, 2, 3)
    assert not x_nc.is_contiguous()
    got = vae_module._norm_act(x_nc, RESNET_INNER_NORM_EPS, "relu")
    assert torch.equal(got, _reference(x_nc, RESNET_INNER_NORM_EPS, "relu"))
