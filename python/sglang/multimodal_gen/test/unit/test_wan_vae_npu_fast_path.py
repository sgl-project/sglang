# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Ascend NPU fast paths on Wan 2.1/2.2 and Qwen-Image VAEs."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    use_vae_fast_path,
    vae_fast_path_state,
)
from sglang.multimodal_gen.runtime.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_npu(),
    reason="Ascend NPU only",
)


def _reference_wan_rmsnorm_silu(
    x: torch.Tensor,
    gamma: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    rms_scale: float,
    conv_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    y = x.float()
    if conv_bias is not None:
        y = y + conv_bias.float().view(1, -1, 1, 1, 1)
    y = F.normalize(y, dim=1) * rms_scale * gamma.float().view(1, -1, 1, 1, 1)
    if bias is not None:
        y = y + bias.float().view(1, -1, 1, 1, 1)
    return F.silu(y).to(x.dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("channels", [96, 256, 512, 768])
@pytest.mark.parametrize("frames", [1, 4])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("with_conv_bias", [False, True])
def test_wan_rmsnorm_silu_npu_kernel_accuracy(
    dtype: torch.dtype,
    channels: int,
    frames: int,
    with_bias: bool,
    with_conv_bias: bool,
) -> None:
    from sglang.kernels.ops.diffusion import (
        can_use_wan_rmsnorm_silu_npu,
        wan_rmsnorm_silu_npu,
    )

    device = torch.device("npu")
    torch.manual_seed(42)
    x = torch.randn((2, channels, frames, 12, 16), device=device, dtype=dtype)
    gamma = torch.randn((channels, 1, 1, 1), device=device, dtype=dtype)
    bias = (
        torch.randn((channels, 1, 1, 1), device=device, dtype=dtype)
        if with_bias
        else None
    )
    conv_bias = (
        torch.randn((channels,), device=device, dtype=dtype) if with_conv_bias else None
    )
    scale = float(channels**0.5)

    with torch.no_grad():
        assert can_use_wan_rmsnorm_silu_npu(x, gamma, bias, conv_bias)
        got = wan_rmsnorm_silu_npu(x, gamma, bias, rms_scale=scale, conv_bias=conv_bias)
        ref = _reference_wan_rmsnorm_silu(
            x, gamma, bias, rms_scale=scale, conv_bias=conv_bias
        )

    atol = {torch.bfloat16: 5e-2, torch.float16: 1e-2, torch.float32: 1e-4}[dtype]
    torch.testing.assert_close(got, ref, atol=atol, rtol=atol)


def test_wan_rmsnorm_silu_npu_grid_chunking_over_65535() -> None:
    from sglang.kernels.ops.diffusion import wan_rmsnorm_silu_npu

    device = torch.device("npu")
    torch.manual_seed(42)
    # 4 * 1024 * 1024 / 32 = 131072 blocks > 65535.
    x = torch.randn((1, 64, 4, 1024, 1024), device=device, dtype=torch.bfloat16)
    gamma = torch.randn((64, 1, 1, 1), device=device, dtype=torch.bfloat16)
    scale = float(64**0.5)

    with torch.no_grad():
        got = wan_rmsnorm_silu_npu(x, gamma, rms_scale=scale)
        ref = _reference_wan_rmsnorm_silu(x, gamma, rms_scale=scale)

    torch.testing.assert_close(got, ref, atol=5e-2, rtol=5e-2)


def test_wan_rmsnorm_silu_npu_rejects_invalid_inputs() -> None:
    from sglang.kernels.ops.diffusion import wan_rmsnorm_silu_npu

    device = torch.device("npu")
    x = torch.randn((1, 16, 2, 4, 4), device=device, dtype=torch.bfloat16)
    g = torch.ones((16, 1, 1, 1), device=device, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="5D"):
        wan_rmsnorm_silu_npu(x[:, :, 0], g, rms_scale=4.0)
    with pytest.raises(ValueError, match="gamma"):
        wan_rmsnorm_silu_npu(
            x,
            torch.ones((8, 1, 1, 1), device=device, dtype=torch.bfloat16),
            rms_scale=4.0,
        )
    with pytest.raises(ValueError, match="Expected gamma on"):
        wan_rmsnorm_silu_npu(x, g.cpu(), rms_scale=4.0)
    with pytest.raises(ValueError, match="conv_bias"):
        wan_rmsnorm_silu_npu(
            x,
            g,
            rms_scale=4.0,
            conv_bias=torch.zeros((8,), device=device, dtype=torch.bfloat16),
        )


def test_npu_wan_upsample2x_bit_exact() -> None:
    from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import VaeFastPathGate
    from sglang.multimodal_gen.runtime.models.vaes.wan_vae_npu_opt import (
        NpuWanUpsample2x,
    )
    from sglang.multimodal_gen.runtime.models.vaes.wanvae import WanUpsample

    device = torch.device("npu")
    torch.manual_seed(42)
    base = WanUpsample(scale_factor=(2.0, 2.0), mode="nearest-exact")
    gate = VaeFastPathGate()
    wrapped = NpuWanUpsample2x(base, gate)

    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        x = torch.randn((2, 32, 16, 20), device=device, dtype=dtype)
        with torch.no_grad():
            ref = base(x)
            gate.enabled = False
            exact = wrapped(x)
            gate.enabled = True
            fast = wrapped(x)
        assert torch.equal(exact, ref)
        assert torch.equal(fast, ref)


@pytest.mark.parametrize("is_residual", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_wan_vae_npu_exact_and_lossless_parity(
    is_residual: bool, dtype: torch.dtype
) -> None:
    from sglang.multimodal_gen.configs.models.vaes.wanvae import (
        WanVAEArchConfig,
        WanVAEConfig,
    )
    from sglang.multimodal_gen.runtime.models.vaes.wan_vae_npu_opt import (
        maybe_optimize_wan_vae_npu,
    )
    from sglang.multimodal_gen.runtime.models.vaes.wanvae import AutoencoderKLWan

    device = torch.device("npu")
    torch.manual_seed(42)
    cfg = WanVAEConfig(
        arch_config=WanVAEArchConfig(
            base_dim=16,
            z_dim=4,
            dim_mult=(1, 2, 2),
            num_res_blocks=1,
            temperal_downsample=(True, False),
            is_residual=is_residual,
            in_channels=3,
            out_channels=3,
            patch_size=None,
            latents_mean=(0.0,) * 4,
            latents_std=(1.0,) * 4,
        ),
        use_parallel_decode=False,
    )

    vae = AutoencoderKLWan(cfg).to(device=device, dtype=dtype).eval()
    keys_before = list(vae.state_dict().keys())

    z = torch.randn((1, 4, 2, 8, 8), device=device, dtype=dtype)
    with torch.no_grad():
        ref = vae.decode(z).clone()

    maybe_optimize_wan_vae_npu(vae)
    # Idempotent install preserves state_dict keys.
    maybe_optimize_wan_vae_npu(vae)
    assert list(vae.state_dict().keys()) == keys_before
    assert vae_fast_path_state(vae) == (False, False)

    with torch.no_grad():
        with use_vae_fast_path(vae, False):
            exact = vae.decode(z)
        assert torch.equal(exact, ref)

        with use_vae_fast_path(vae, True):
            assert vae_fast_path_state(vae) == (True, False)
            fast = vae.decode(z)
        assert vae_fast_path_state(vae) == (False, False)

    cos = F.cosine_similarity(
        fast.float().reshape(-1), ref.float().reshape(-1), dim=0
    ).item()
    rel_l2 = (
        (fast.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)
    ).item()
    if dtype == torch.float32:
        torch.testing.assert_close(fast, ref, atol=2e-3, rtol=2e-3)
    else:
        assert cos > 0.999, f"cos={cos}"
        assert rel_l2 < 3e-2, f"rel_l2={rel_l2}"


def test_qwen_image_vae_npu_exact_lossless_and_compile_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sglang.multimodal_gen.configs.models.vaes.qwenimage import (
        QwenImageVAEArchConfig,
        QwenImageVAEConfig,
    )
    from sglang.multimodal_gen.runtime.models.vaes.autoencoder_kl_qwenimage import (
        AutoencoderKLQwenImage,
    )
    from sglang.multimodal_gen.runtime.models.vaes.wan_vae_npu_opt import (
        maybe_optimize_qwen_image_vae_npu,
    )

    device = torch.device("npu")
    torch.manual_seed(42)
    cfg = QwenImageVAEConfig(
        arch_config=QwenImageVAEArchConfig(
            base_dim=16,
            z_dim=4,
            dim_mult=(1, 2),
            num_res_blocks=1,
            temperal_downsample=(False,),
        ),
        use_parallel_decode=False,
    )
    cfg.arch_config.latents_mean = [0.0] * 4
    cfg.arch_config.latents_std = [1.0] * 4
    cfg.post_init()

    vae = AutoencoderKLQwenImage(cfg).to(device=device, dtype=torch.bfloat16).eval()
    keys_before = list(vae.state_dict().keys())

    z = torch.randn((1, 4, 1, 8, 8), device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        ref = vae.decode(z).clone()

    maybe_optimize_qwen_image_vae_npu(vae)
    maybe_optimize_qwen_image_vae_npu(vae)
    assert list(vae.state_dict().keys()) == keys_before

    with torch.no_grad():
        with use_vae_fast_path(vae, False):
            exact = vae.decode(z)
        assert torch.equal(exact, ref)

        with use_vae_fast_path(vae, True):
            fast = vae.decode(z)

    cos = F.cosine_similarity(
        fast.float().reshape(-1), ref.float().reshape(-1), dim=0
    ).item()
    rel_l2 = (
        (fast.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)
    ).item()
    assert cos > 0.999, f"cos={cos}"
    assert rel_l2 < 2e-2, f"rel_l2={rel_l2}"

    # torch.compiler.is_compiling() must fall back to bit-exact aten path.
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    with torch.no_grad(), use_vae_fast_path(vae, True):
        got_compile = vae.decode(z)
    assert torch.equal(got_compile, ref)


def test_wrapper_fallback_reads_assigned_state_dict_params() -> None:
    from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
        VaeFastPathGate,
    )
    from sglang.multimodal_gen.runtime.models.vaes.wan_vae_npu_opt import (
        NpuFusedWanRMSNormSiLU,
    )
    from sglang.multimodal_gen.runtime.models.vaes.wanvae import WanRMS_norm

    torch.manual_seed(7)
    norm = WanRMS_norm(16, channel_first=True, images=False, bias=True).eval()
    gate = VaeFastPathGate()
    gate.enabled = False
    wrapped = NpuFusedWanRMSNormSiLU(norm, gate).eval()

    x = torch.randn((1, 16, 2, 4, 4), dtype=torch.float32)
    conv_bias = torch.randn((16,), dtype=torch.float32)

    new_gamma = torch.randn_like(wrapped.gamma)
    new_bias = torch.randn_like(wrapped.bias)
    wrapped.load_state_dict({"gamma": new_gamma, "bias": new_bias}, assign=True)

    ref = F.silu(
        F.normalize(x + conv_bias.view(1, -1, 1, 1, 1), dim=1)
        * float(norm.scale)
        * new_gamma
        + new_bias
    )
    with torch.no_grad():
        got = wrapped(x, conv_bias)
    assert torch.equal(got, ref)
