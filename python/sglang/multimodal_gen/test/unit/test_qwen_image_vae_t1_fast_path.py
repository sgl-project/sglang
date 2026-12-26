import math

import pytest
import torch
import torch.nn as nn

from sglang.multimodal_gen.configs.models.vaes.qwenimage import (
    QwenImageVAEConfig,
)
from sglang.multimodal_gen.runtime.models.vaes.autoencoder_kl_qwenimage import (
    AutoencoderKLQwenImage,
    QwenImageAttentionBlock,
    QwenImageCausalConv3d,
)
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    VaeFastPathGate,
    use_vae_decode_quality,
)
from sglang.multimodal_gen.runtime.models.vaes.wan_vae_cuda_opt import (
    FusedWanUpsample2xConv,
    maybe_optimize_qwen_image_vae,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for Qwen-Image VAE fast path"
)


def _make_tiny_qwen_vae() -> AutoencoderKLQwenImage:
    cfg = QwenImageVAEConfig()
    cfg.update_model_arch(
        {
            "base_dim": 16,
            "z_dim": 4,
            "dim_mult": [1, 2, 2],
            "num_res_blocks": 1,
            "temperal_downsample": [False, True],
            "latents_mean": [0.0, 0.0, 0.0, 0.0],
            "latents_std": [1.0, 1.0, 1.0, 1.0],
        }
    )
    vae = AutoencoderKLQwenImage(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    for m in vae.modules():
        if isinstance(m, nn.Conv3d):
            m.weight.data = m.weight.data.to(memory_format=torch.channels_last_3d)
    return vae


def _psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = ((a.float() - b.float()) ** 2).mean().item()
    return float("inf") if mse == 0.0 else 10.0 * math.log10(4.0 / mse)


@torch.no_grad()
def test_qwen_vae_t1_fast_path_matches_reference_and_preserves_exact_and_video() -> (
    None
):
    torch.manual_seed(0)
    ref = _make_tiny_qwen_vae()
    opt = _make_tiny_qwen_vae()
    opt.load_state_dict(ref.state_dict())
    # Parameter keys stay identical after optimization install.
    ref_keys = list(ref.state_dict().keys())
    opt = maybe_optimize_qwen_image_vae(opt)
    assert list(opt.state_dict().keys()) == ref_keys
    assert any(isinstance(m, FusedWanUpsample2xConv) for m in opt.decoder.modules())

    z_img = torch.randn(1, 4, 1, 16, 16, device="cuda", dtype=torch.bfloat16) * 0.5
    ref_out = ref.decode(z_img)

    # Exact mode must stay bit-identical to unoptimized reference.
    with use_vae_decode_quality(opt, "exact"):
        exact_out = opt.decode(z_img)
    assert torch.equal(exact_out, ref_out)

    # Lossless mode activates T=1 Conv2d NHWC + fused upsample + bias fusions.
    with use_vae_decode_quality(opt, "lossless"):
        fast_out = opt.decode(z_img)
    assert _psnr(ref_out, fast_out) > 48.0

    # Multi-frame video (T > 1) must keep causal Conv3d + feature cache intact.
    z_vid = torch.randn(1, 4, 2, 16, 16, device="cuda", dtype=torch.bfloat16) * 0.5
    ref_vid = ref.decode(z_vid)
    with use_vae_decode_quality(opt, "exact"):
        exact_vid = opt.decode(z_vid)
    assert torch.equal(exact_vid, ref_vid)

    # Reloading weights must invalidate cached 2D Conv weights and folded upsamples.
    new_sd = {k: v * 0.5 for k, v in ref.state_dict().items()}
    ref.load_state_dict(new_sd)
    opt.load_state_dict(new_sd)
    ref_out2 = ref.decode(z_img)
    with use_vae_decode_quality(opt, "lossless"):
        fast_out2 = opt.decode(z_img)
    assert _psnr(ref_out2, fast_out2) > 48.0


@torch.no_grad()
def test_qwen_vae_t1_encode_matches_cached_encode() -> None:
    torch.manual_seed(1)
    vae = _make_tiny_qwen_vae()
    x = torch.randn(1, 3, 1, 32, 32, device="cuda", dtype=torch.bfloat16) * 0.5
    out_t1 = vae._encode(x)
    # Reference: force the feature-cache path directly.
    with vae._fresh_feature_cache():
        vae._enc_conv_idx = [0]
        ref_enc = vae.quant_conv(
            vae.encoder(x, feat_cache=vae._enc_feat_map, feat_idx=vae._enc_conv_idx)
        )
    assert torch.equal(out_t1, ref_enc)


@torch.no_grad()
def test_qwen_vae_attention_tiled_gemm_matches_sdpa() -> None:
    torch.manual_seed(2)
    attn = QwenImageAttentionBlock(384).to(device="cuda", dtype=torch.bfloat16).eval()
    gate = VaeFastPathGate()
    attn._sgl_gate = gate
    x = (
        torch.randn(1, 384, 1, 128, 128, device="cuda", dtype=torch.bfloat16) * 0.2
    ).contiguous(memory_format=torch.channels_last_3d)
    gate.enabled = False
    out_sdpa = attn(x)
    gate.enabled = True
    out_tiled = attn(x)
    assert out_tiled.is_contiguous(memory_format=torch.channels_last_3d)
    assert _psnr(out_sdpa, out_tiled) > 70.0


@torch.no_grad()
def test_qwen_causal_conv3d_t1_conv2d_matches_fp64_oracle() -> None:
    torch.manual_seed(3)
    conv = QwenImageCausalConv3d(32, 32, 3, padding=1).to(
        device="cuda", dtype=torch.bfloat16
    )
    conv.weight.data = conv.weight.data.to(memory_format=torch.channels_last_3d)
    gate = VaeFastPathGate()
    conv._sgl_gate = gate
    x = (
        torch.randn(1, 32, 1, 32, 32, device="cuda", dtype=torch.bfloat16) * 0.5
    ).contiguous(memory_format=torch.channels_last_3d)

    gate.enabled = False
    y3d = conv(x)
    gate.enabled = True
    y2d = conv(x)

    # FP64 exact reference
    w64 = conv.weight.double()[:, :, -1, :, :]
    b64 = conv.bias.double()
    ref64 = torch.nn.functional.conv2d(
        x.squeeze(2).double(), w64, b64, padding=1
    ).unsqueeze(2)
    err3d = ((y3d.double() - ref64) ** 2).mean().sqrt().item()
    err2d = ((y2d.double() - ref64) ** 2).mean().sqrt().item()
    assert err2d <= err3d * 1.15
    assert _psnr(y3d, y2d) > 60.0
