# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Ascend NPU fast paths on ``AutoencoderDC`` (SANA / SANA 1.5)."""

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


def _reference_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    *,
    eps: float = 1e-5,
    residual: torch.Tensor | None = None,
    act_type: int = 0,
) -> torch.Tensor:
    y = x.float()
    inv_rms = torch.rsqrt(y.pow(2).mean(dim=1, keepdim=True) + eps)
    y = y * inv_rms
    if weight is not None:
        y = y * weight.float().view(1, -1, 1, 1)
    if bias is not None:
        y = y + bias.float().view(1, -1, 1, 1)
    if act_type == 1:
        y = F.silu(y)
    elif act_type == 2:
        y = F.relu(y)
    if residual is not None:
        y = y + residual.float()
    return y.to(x.dtype)


def _build_tiny_dc_vae(device: torch.device, dtype: torch.dtype):
    from diffusers import AutoencoderDC as DiffusersAutoencoderDC

    vae = DiffusersAutoencoderDC(
        in_channels=3,
        latent_channels=4,
        encoder_block_types=("ResBlock", "EfficientViTBlock"),
        decoder_block_types=("ResBlock", "EfficientViTBlock"),
        encoder_block_out_channels=(16, 32),
        decoder_block_out_channels=(16, 32),
        encoder_layers_per_block=(1, 1),
        decoder_layers_per_block=(1, 1),
        encoder_qkv_multiscales=((), (3,)),
        decoder_qkv_multiscales=((), (3,)),
        upsample_block_type="interpolate",
        downsample_block_type="Conv",
        decoder_norm_types="rms_norm",
        decoder_act_fns="relu",
        scaling_factor=0.41407,
    ).to(device=device, dtype=dtype)
    vae.eval()
    return vae


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("channels", [128, 512, 768])
@pytest.mark.parametrize("act_type", [0, 1, 2])
@pytest.mark.parametrize("with_residual", [False, True])
def test_autoencoder_dc_rmsnorm_npu_kernel_accuracy(
    dtype: torch.dtype,
    channels: int,
    act_type: int,
    with_residual: bool,
) -> None:
    from sglang.kernels.ops.diffusion import (
        autoencoder_dc_rmsnorm_npu,
        can_use_autoencoder_dc_rmsnorm_npu,
    )

    device = torch.device("npu")
    torch.manual_seed(42)
    x = torch.randn((2, channels, 16, 16), device=device, dtype=dtype)
    w = torch.randn((channels,), device=device, dtype=dtype)
    b = torch.randn((channels,), device=device, dtype=dtype)
    res = torch.randn_like(x) if with_residual else None

    with torch.no_grad():
        assert can_use_autoencoder_dc_rmsnorm_npu(x, w, b, res)
        got = autoencoder_dc_rmsnorm_npu(
            x, w, b, eps=1e-5, residual=res, act_type=act_type
        )
        got_inplace = autoencoder_dc_rmsnorm_npu(
            x.clone(), w, b, eps=1e-5, residual=res, act_type=act_type, inplace=True
        )
        ref = _reference_rmsnorm(x, w, b, eps=1e-5, residual=res, act_type=act_type)

    atol = {torch.bfloat16: 5e-2, torch.float16: 1e-2, torch.float32: 1e-4}[dtype]
    torch.testing.assert_close(got, ref, atol=atol, rtol=atol)
    assert torch.equal(got_inplace, got)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_autoencoder_dc_glu_silu_mul_npu_kernel_accuracy(dtype: torch.dtype) -> None:
    from sglang.kernels.ops.diffusion import (
        autoencoder_dc_glu_silu_mul_npu,
        can_use_autoencoder_dc_glu_silu_mul_npu,
    )

    device = torch.device("npu")
    torch.manual_seed(42)
    x = torch.randn((2, 256, 32, 32), device=device, dtype=dtype)

    with torch.no_grad():
        assert can_use_autoencoder_dc_glu_silu_mul_npu(x)
        got = autoencoder_dc_glu_silu_mul_npu(x)
        v, g = torch.chunk(x.float(), 2, dim=1)
        ref = (v * F.silu(g)).to(dtype)

    atol = {torch.bfloat16: 5e-2, torch.float16: 1e-2, torch.float32: 1e-4}[dtype]
    torch.testing.assert_close(got, ref, atol=atol, rtol=atol)


def test_autoencoder_dc_npu_kernels_grid_chunking_over_65535() -> None:
    from sglang.kernels.ops.diffusion import (
        autoencoder_dc_glu_silu_mul_npu,
        autoencoder_dc_rmsnorm_npu,
    )

    device = torch.device("npu")
    torch.manual_seed(42)
    # 2048 * 2048 / 32 = 131072 blocks > 65535 for RMSNorm.
    x = torch.randn((1, 64, 2048, 2048), device=device, dtype=torch.bfloat16)
    w = torch.randn((64,), device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        got = autoencoder_dc_rmsnorm_npu(x, w, eps=1e-5, act_type=1)
        ref = _reference_rmsnorm(x, w, eps=1e-5, act_type=1)
    torch.testing.assert_close(got, ref, atol=5e-2, rtol=5e-2)

    # 64 * 2048 * 1024 / 1024 = 131072 blocks > 65535 for GLU.
    xg = torch.randn((1, 128, 1024, 1024), device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        got_g = autoencoder_dc_glu_silu_mul_npu(xg)
        v, g = torch.chunk(xg.float(), 2, dim=1)
        ref_g = (v * F.silu(g)).to(torch.bfloat16)
    torch.testing.assert_close(got_g, ref_g, atol=5e-2, rtol=5e-2)


def test_autoencoder_dc_npu_kernels_reject_invalid_inputs() -> None:
    from sglang.kernels.ops.diffusion import (
        autoencoder_dc_glu_silu_mul_npu,
        autoencoder_dc_rmsnorm_npu,
    )

    device = torch.device("npu")
    x = torch.randn((1, 16, 4, 4), device=device, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="4D"):
        autoencoder_dc_rmsnorm_npu(x.unsqueeze(0))
    with pytest.raises(ValueError, match="act_type"):
        autoencoder_dc_rmsnorm_npu(x, act_type=9)
    with pytest.raises(ValueError, match="weight"):
        autoencoder_dc_rmsnorm_npu(
            x, weight=torch.ones((8,), device=device, dtype=torch.bfloat16)
        )
    with pytest.raises(ValueError, match="Expected weight on"):
        autoencoder_dc_rmsnorm_npu(x, weight=torch.ones((16,), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="residual"):
        autoencoder_dc_rmsnorm_npu(
            x, residual=torch.zeros((1, 16, 2, 2), device=device, dtype=torch.bfloat16)
        )
    with pytest.raises(ValueError, match="even"):
        autoencoder_dc_glu_silu_mul_npu(
            torch.randn((1, 15, 4, 4), device=device, dtype=torch.bfloat16)
        )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_autoencoder_dc_npu_exact_and_lossless_parity(dtype: torch.dtype) -> None:
    from sglang.multimodal_gen.runtime.models.vaes.autoencoder_dc_npu_opt import (
        maybe_optimize_autoencoder_dc_npu,
    )

    device = torch.device("npu")
    torch.manual_seed(42)
    vae = _build_tiny_dc_vae(device, dtype)
    keys_before = list(vae.state_dict().keys())

    z = torch.randn((1, 4, 8, 8), device=device, dtype=dtype)
    img = torch.randn((1, 3, 16, 16), device=device, dtype=dtype)

    with torch.no_grad():
        ref_dec = vae.decode(z).sample.clone()
        ref_enc = vae.encode(img).latent.clone()

    maybe_optimize_autoencoder_dc_npu(vae)
    # Idempotent install preserves state_dict keys.
    maybe_optimize_autoencoder_dc_npu(vae)
    assert list(vae.state_dict().keys()) == keys_before
    assert vae_fast_path_state(vae) == (False, False)

    with torch.no_grad():
        # Gate off ("exact") must be bit-identical.
        with use_vae_fast_path(vae, False):
            exact_dec = vae.decode(z).sample
            exact_enc = vae.encode(img).latent
        assert torch.equal(exact_dec, ref_dec)
        assert torch.equal(exact_enc, ref_enc)

        # Gate on ("lossless") runs fused Triton NPU path.
        with use_vae_fast_path(vae, True):
            assert vae_fast_path_state(vae) == (True, False)
            fast_dec = vae.decode(z).sample
            fast_enc = vae.encode(img).latent
        assert vae_fast_path_state(vae) == (False, False)

    # Check numerical parity on unclamped outputs.
    for fast, ref in ((fast_dec, ref_dec), (fast_enc, ref_enc)):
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
            assert rel_l2 < 2e-2, f"rel_l2={rel_l2}"


def test_autoencoder_dc_npu_fallback_on_compiling_and_hooks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sglang.multimodal_gen.runtime.models.vaes.autoencoder_dc_npu_opt import (
        maybe_optimize_autoencoder_dc_npu,
    )

    device = torch.device("npu")
    torch.manual_seed(42)
    vae = _build_tiny_dc_vae(device, torch.bfloat16)
    z = torch.randn((1, 4, 8, 8), device=device, dtype=torch.bfloat16)

    with torch.no_grad():
        ref = vae.decode(z).sample.clone()

    maybe_optimize_autoencoder_dc_npu(vae)

    # torch.compiler.is_compiling() must fall back to bit-exact aten path.
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    with torch.no_grad(), use_vae_fast_path(vae, True):
        got_compile = vae.decode(z).sample
    assert torch.equal(got_compile, ref)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)

    # Forward hooks on decoder.norm_out must be honored.
    hook_calls = 0

    def _hook(_mod, _inp, out):
        nonlocal hook_calls
        hook_calls += 1
        return out

    handle = vae.decoder.norm_out.register_forward_hook(_hook)
    try:
        with torch.no_grad(), use_vae_fast_path(vae, True):
            _ = vae.decode(z).sample
    finally:
        handle.remove()
    assert hook_calls == 1
