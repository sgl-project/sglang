# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Ascend NPU fast paths on FLUX.2 and KL VAEs."""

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


def _build_tiny_kl_vae(device: torch.device, dtype: torch.dtype):
    from diffusers import AutoencoderKL

    vae = AutoencoderKL(
        in_channels=3,
        out_channels=3,
        down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
        up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
        block_out_channels=(64, 128),
        layers_per_block=1,
        act_fn="silu",
        latent_channels=4,
        norm_num_groups=32,
        use_quant_conv=False,
        use_post_quant_conv=False,
    ).to(device=device, dtype=dtype)
    vae.eval()
    return vae


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("channels", [96, 128, 384, 512])
@pytest.mark.parametrize("apply_silu", [False, True])
def test_group_norm_silu_npu_kernel_accuracy(
    dtype: torch.dtype,
    channels: int,
    apply_silu: bool,
) -> None:
    from sglang.kernels.ops.diffusion import (
        can_use_group_norm_silu_npu,
        group_norm_silu_npu,
    )

    device = torch.device("npu")
    torch.manual_seed(42)
    x = torch.randn((2, channels, 32, 32), device=device, dtype=dtype)
    w = torch.randn((channels,), device=device, dtype=dtype)
    b = torch.randn((channels,), device=device, dtype=dtype)

    with torch.no_grad():
        assert can_use_group_norm_silu_npu(x, w, b, 32, min_hw=1)
        got = group_norm_silu_npu(
            x, w, b, 32, eps=1e-6, apply_silu=apply_silu, num_splits=8
        )
        got_ip = group_norm_silu_npu(
            x.clone(),
            w,
            b,
            32,
            eps=1e-6,
            apply_silu=apply_silu,
            inplace=True,
            num_splits=8,
        )
        ref = F.group_norm(x.float(), 32, w.float(), b.float(), 1e-6)
        if apply_silu:
            ref = F.silu(ref)
        ref = ref.to(dtype)

    atol = {torch.bfloat16: 5e-2, torch.float16: 1e-2, torch.float32: 1e-4}[dtype]
    torch.testing.assert_close(got, ref, atol=atol, rtol=atol)
    assert torch.equal(got_ip, got)


def test_group_norm_silu_npu_no_affine_and_splits() -> None:
    from sglang.kernels.ops.diffusion import group_norm_silu_npu

    device = torch.device("npu")
    torch.manual_seed(42)
    x = torch.randn((1, 128, 64, 64), device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        ref = F.silu(F.group_norm(x.float(), 32, None, None, 1e-6)).to(torch.bfloat16)
        for splits in (4, 8, 16):
            got = group_norm_silu_npu(x, None, None, 32, eps=1e-6, num_splits=splits)
            torch.testing.assert_close(got, ref, atol=5e-2, rtol=5e-2)


def test_group_norm_silu_npu_rejects_invalid_inputs() -> None:
    from sglang.kernels.ops.diffusion import group_norm_silu_npu

    device = torch.device("npu")
    x = torch.randn((1, 64, 8, 8), device=device, dtype=torch.bfloat16)
    w = torch.ones((64,), device=device, dtype=torch.bfloat16)
    b = torch.zeros((64,), device=device, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="4D"):
        group_norm_silu_npu(x.unsqueeze(0), w, b, 32)
    with pytest.raises(ValueError, match="num_groups"):
        group_norm_silu_npu(x, w, b, 30)
    with pytest.raises(ValueError, match="Expected weight on"):
        group_norm_silu_npu(x, w.cpu(), b, 32)
    with pytest.raises(ValueError, match="weight"):
        group_norm_silu_npu(
            x, torch.ones((32,), device=device, dtype=torch.bfloat16), b, 32
        )
    with pytest.raises(ValueError, match="num_splits"):
        group_norm_silu_npu(x, w, b, 32, num_splits=3)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_autoencoder_kl_npu_exact_and_lossless_parity(dtype: torch.dtype) -> None:
    from sglang.multimodal_gen.runtime.models.vaes.flux2_vae_npu_opt import (
        maybe_optimize_autoencoder_kl_npu,
    )

    device = torch.device("npu")
    torch.manual_seed(42)
    vae = _build_tiny_kl_vae(device, dtype)
    keys_before = list(vae.state_dict().keys())

    # Latent 256x256 -> decoded 512x512 triggers the 2-stage GN kernel on both 950 & 910B.
    z = torch.randn((1, 4, 32, 32), device=device, dtype=dtype)
    img = torch.randn((1, 3, 64, 64), device=device, dtype=dtype)
    with torch.no_grad():
        ref_dec = vae.decode(z).sample.clone()
        ref_enc = vae.encode(img).latent_dist.mean.clone()

    maybe_optimize_autoencoder_kl_npu(vae)
    # Idempotent install preserves state_dict keys.
    maybe_optimize_autoencoder_kl_npu(vae)
    assert list(vae.state_dict().keys()) == keys_before
    assert vae.supports_fast_encode is True
    assert vae_fast_path_state(vae) == (False, False)
    assert vae_fast_path_state(vae.encoder) == (False, False)

    with torch.no_grad():
        with use_vae_fast_path(vae, False), use_vae_fast_path(vae.encoder, False):
            exact_dec = vae.decode(z).sample
            exact_enc = vae.encode(img).latent_dist.mean
        assert torch.equal(exact_dec, ref_dec)
        assert torch.equal(exact_enc, ref_enc)

        with use_vae_fast_path(vae, True):
            assert vae_fast_path_state(vae) == (True, False)
            fast_dec = vae.decode(z).sample
        with use_vae_fast_path(vae.encoder, True):
            assert vae_fast_path_state(vae.encoder) == (True, False)
            fast_enc = vae.encode(img).latent_dist.mean
        assert vae_fast_path_state(vae) == (False, False)
        assert vae_fast_path_state(vae.encoder) == (False, False)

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
            assert rel_l2 < 3e-2, f"rel_l2={rel_l2}"


def test_autoencoder_kl_npu_large_hw_exercises_fused_path_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sglang.multimodal_gen.runtime.models.vaes.flux2_vae_npu_opt import (
        maybe_optimize_autoencoder_kl_npu,
    )

    device = torch.device("npu")
    torch.manual_seed(42)
    vae = _build_tiny_kl_vae(device, torch.bfloat16)
    # 256x256 latent -> 512x512 output (H*W = 262144 >= 910B & 950 threshold).
    z = torch.randn((1, 4, 256, 256), device=device, dtype=torch.bfloat16)

    with torch.no_grad():
        ref = vae.decode(z).sample.clone()

    maybe_optimize_autoencoder_kl_npu(vae)

    with torch.no_grad(), use_vae_fast_path(vae, True):
        fast = vae.decode(z).sample
    cos = F.cosine_similarity(
        fast.float().reshape(-1), ref.float().reshape(-1), dim=0
    ).item()
    assert cos > 0.999, f"cos={cos}"

    # torch.compiler.is_compiling() must fall back bit-for-bit.
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    with torch.no_grad(), use_vae_fast_path(vae, True):
        got_compile = vae.decode(z).sample
    assert torch.equal(got_compile, ref)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)

    # Forward hooks on decoder.conv_norm_out must be honored.
    hook_calls = 0

    def _hook(_mod, _inp, out):
        nonlocal hook_calls
        hook_calls += 1
        return out

    handle = vae.decoder.conv_norm_out.register_forward_hook(_hook)
    try:
        with torch.no_grad(), use_vae_fast_path(vae, True):
            _ = vae.decode(z).sample
    finally:
        handle.remove()
    assert hook_calls == 1


def test_preexisting_norm_hooks_and_npu_autocast_preserved() -> None:
    from sglang.multimodal_gen.runtime.models.vaes.flux2_vae_npu_opt import (
        NpuFusedGroupNormSiLU,
        maybe_optimize_autoencoder_kl_npu,
    )

    device = torch.device("npu")
    torch.manual_seed(7)
    vae = _build_tiny_kl_vae(device, torch.float32)
    z = torch.randn((1, 4, 16, 16), device=device, dtype=torch.float32)

    pre_hook_calls = 0

    def _pre_hook(_mod, _inp, out):
        nonlocal pre_hook_calls
        pre_hook_calls += 1
        return out

    # Register hook BEFORE optimization; the hooked norm must not be replaced.
    handle = vae.decoder.conv_norm_out.register_forward_hook(_pre_hook)
    try:
        maybe_optimize_autoencoder_kl_npu(vae)
        assert not isinstance(vae.decoder.conv_norm_out, NpuFusedGroupNormSiLU)

        with torch.no_grad(), use_vae_fast_path(vae, True):
            # Autocast must skip folded_vproj cache population on FP32 VAE.
            with torch.autocast("npu", dtype=torch.bfloat16):
                _ = vae.decode(z).sample
            attn = vae.decoder.mid_block.attentions[0]
            assert not getattr(attn, "_sgl_vproj_cache", None)
    finally:
        handle.remove()
    assert pre_hook_calls == 1
