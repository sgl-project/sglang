"""HunyuanImage-3 VAE fp32 GroupNorm+swish: sigmoid+mul fused behind aten's GroupNorm.

Oracle: the eager chain ``h = F.group_norm(x, 32, w, b, 1e-6);
h * torch.sigmoid(h)`` (the model's own ``swish``, not ``F.silu``) in plain
fp32. aten's GroupNorm statistics are kept as-is; only ``torch.sigmoid`` and
the multiply become one Triton pass, and must reproduce every fp32 bit.
"""

import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import can_use_group_norm_swish, group_norm_swish
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")

DEVICE = "cuda"
GROUPS = 32
EPS = 1e-6


def _bits(t):
    return t.contiguous().view(torch.int32)


def _eager(x, weight, bias):
    h = F.group_norm(x, GROUPS, weight=weight, bias=bias, eps=EPS)
    return h * torch.sigmoid(h)


def _make(shape):
    channels = shape[1]
    x = torch.randn(shape, device=DEVICE, dtype=torch.float32)
    weight = torch.randn(channels, device=DEVICE, dtype=torch.float32)
    bias = torch.randn(channels, device=DEVICE, dtype=torch.float32)
    return x, weight, bias


@torch.no_grad()
@pytest.mark.parametrize(
    "shape",
    [
        (1, 128, 4, 16, 16),  # decoder block level 4 (128 channels)
        (1, 256, 4, 8, 8),  # level 3
        (1, 512, 2, 8, 8),  # level 2
        (1, 1024, 1, 4, 4),  # level 0-1
        (2, 32, 2, 7, 13),  # odd spatial size, batch 2
    ],
)
def test_group_norm_swish_matches_eager(shape):
    x, weight, bias = _make(shape)
    assert can_use_group_norm_swish(x, weight, bias, GROUPS, EPS)
    out = group_norm_swish(x, weight, bias, GROUPS, EPS)
    assert torch.equal(_bits(out), _bits(_eager(x, weight, bias)))


@torch.no_grad()
@pytest.mark.parametrize("scale", [0.0, 1e-6, 1e-3, 30.0, 3e3])
def test_group_norm_swish_value_ranges(scale):
    x = torch.randn(1, 64, 2, 9, 11, device=DEVICE) * scale
    weight = torch.randn(64, device=DEVICE)
    bias = torch.randn(64, device=DEVICE)
    out = group_norm_swish(x, weight, bias, GROUPS, EPS)
    assert torch.equal(_bits(out), _bits(_eager(x, weight, bias)))


@torch.no_grad()
def test_group_norm_swish_special_values():
    # -0, +-inf and NaN inputs: sigmoid(+-inf) must give 0/1 and x*sigmoid(x)
    # must match the eager bit pattern (NaN payloads included).
    x, weight, bias = _make((1, 64, 1, 4, 4))
    x[0, :32, 0, 0, 0] = 0.0
    x[0, :32, 0, 0, 1] = -0.0
    x[0, :32, 0, 0, 2] = 88.7
    x[0, :32, 0, 0, 3] = -88.7
    x[0, 32:, 0, 0, 0] = float("inf")
    x[0, 32:, 0, 0, 1] = float("-inf")
    x[0, 32:, 0, 0, 2] = float("nan")
    out = group_norm_swish(x, weight, bias, GROUPS, EPS)
    ref = _eager(x, weight, bias)
    assert torch.equal(_bits(out), _bits(ref))


@torch.no_grad()
def test_group_norm_swish_rejects_unsupported_inputs():
    x, weight, bias = _make((1, 32, 2, 6, 6))
    assert can_use_group_norm_swish(x, weight, bias, GROUPS, EPS)
    assert not can_use_group_norm_swish(x.bfloat16(), weight, bias, GROUPS, EPS)
    assert not can_use_group_norm_swish(x.cpu(), weight, bias, GROUPS, EPS)
    assert not can_use_group_norm_swish(
        x.transpose(3, 4), weight, bias, GROUPS, EPS
    )  # non-contiguous
    assert not can_use_group_norm_swish(x, weight[:16], bias[:16], GROUPS, EPS)
    assert not can_use_group_norm_swish(x, weight, bias, 24, EPS)  # C % G != 0
    with torch.enable_grad():
        assert not can_use_group_norm_swish(
            x.clone().requires_grad_(True), weight, bias, GROUPS, EPS
        )
    with pytest.raises(ValueError):
        group_norm_swish(x.bfloat16(), weight, bias, GROUPS, EPS)


@torch.no_grad()
def test_hunyuan_image3_vae_decoder_mounts_the_fused_chain():
    from sglang.multimodal_gen.runtime.models.vaes import (
        autoencoder_kl_conv3d_hunyuan_image3 as hi3_vae,
    )

    torch.manual_seed(0)
    decoder = (
        hi3_vae.Decoder(
            z_channels=8,
            out_channels=3,
            block_out_channels=(32, 32, 32, 32, 32),
            num_res_blocks=1,
            ffactor_spatial=16,
            ffactor_temporal=4,
        )
        .eval()
        .to(DEVICE)
        .float()
    )
    latent = torch.randn(1, 8, 1, 4, 4, device=DEVICE, dtype=torch.float32)
    gate = hi3_vae._GROUP_NORM_SWISH_FUSION
    saved = (gate.disabled, gate.verified, gate.verified_sigs)
    try:
        # Eager reference: the gate off runs the model's own norm -> swish.
        gate.disabled = True
        eager = decoder(latent)
        # Fused: first sight verifies every signature bit for bit.
        gate.disabled = False
        gate.verified = False
        gate.verified_sigs = set()
        fused = decoder(latent)
        assert gate.verified_sigs, "fused chain was never reached"
        assert not gate.disabled, "fused chain failed first-sight verification"
        assert torch.equal(_bits(fused), _bits(eager))
    finally:
        gate.disabled, gate.verified, gate.verified_sigs = saved


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
