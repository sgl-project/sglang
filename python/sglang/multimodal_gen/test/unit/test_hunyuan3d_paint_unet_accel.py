# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Hunyuan3D Paint UNet & TexGenStage acceleration."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from diffusers.image_processor import VaeImageProcessor
from PIL import Image

from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits import hunyuan3d_paint as hp
from sglang.multimodal_gen.runtime.models.dits.hunyuan3d_paint import (
    Hunyuan3DPaintUNet,
    _ChannelsLastTransformer2DModel,
    _paint_sdpa,
)
from sglang.multimodal_gen.runtime.models.dits.stable_diffusion import (
    StableDiffusionUNetConfig,
    Transformer2DModel,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.hunyuan3d.paint import (
    Hunyuan3DPaintTexGenStage,
)


def _tiny_unet_config() -> StableDiffusionUNetConfig:
    return StableDiffusionUNetConfig.from_dict(
        {
            "sample_size": 8,
            "in_channels": 4,
            "out_channels": 4,
            "center_input_sample": False,
            "flip_sin_to_cos": True,
            "freq_shift": 0,
            "down_block_types": (
                "CrossAttnDownBlock2D",
                "CrossAttnDownBlock2D",
                "CrossAttnDownBlock2D",
                "DownBlock2D",
            ),
            "up_block_types": (
                "UpBlock2D",
                "CrossAttnUpBlock2D",
                "CrossAttnUpBlock2D",
                "CrossAttnUpBlock2D",
            ),
            "block_out_channels": (32, 32, 32, 32),
            "layers_per_block": 2,
            "downsample_padding": 1,
            "dropout": 0.0,
            "norm_num_groups": 8,
            "norm_eps": 1e-5,
            "cross_attention_dim": 16,
            "attention_head_dim": (8, 8, 8, 8),
            "transformer_layers_per_block": 1,
            "use_linear_projection": True,
        }
    )


def _reference_pil_views_to_tensor(
    images: list[Image.Image],
    size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    tensors = []
    for image in images:
        image = image.resize((size, size), Image.Resampling.BICUBIC)
        if image.mode == "L":
            image = image.point(lambda value: 255 if value > 1 else 0).convert("RGB")
        pixels = np.asarray(image, dtype=np.float32) / 255
        if pixels.shape[-1] == 4:
            alpha = pixels[..., 3:]
            pixels = pixels[..., :3] * alpha + (1 - alpha)
        tensors.append(torch.from_numpy(pixels).permute(2, 0, 1).contiguous())
    return torch.stack(tensors).unsqueeze(0).to(device=device, dtype=dtype)


def test_channels_last_transformer2d_preserves_layout_and_state_dict():
    torch.manual_seed(0)
    ref = Transformer2DModel(
        channels=32, num_heads=4, cross_attention_dim=16, norm_num_groups=8
    ).eval()
    opt = Transformer2DModel(
        channels=32, num_heads=4, cross_attention_dim=16, norm_num_groups=8
    ).eval()
    opt.load_state_dict(ref.state_dict(), strict=True)
    opt.__class__ = _ChannelsLastTransformer2DModel
    assert isinstance(opt, Transformer2DModel)
    assert list(opt.state_dict().keys()) == list(ref.state_dict().keys())

    x_nchw = torch.randn(2, 32, 8, 8)
    x_nhwc = x_nchw.to(memory_format=torch.channels_last)
    enc = torch.randn(2, 5, 16)
    with torch.no_grad():
        out_ref = ref(x_nchw, enc)
        out_nhwc = opt(x_nhwc, enc)
        out_nchw = opt(x_nchw, enc)
    assert out_nhwc.is_contiguous(memory_format=torch.channels_last)
    assert out_nchw.is_contiguous()
    torch.testing.assert_close(out_nhwc, out_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out_nchw, out_ref, rtol=1e-5, atol=1e-5)


def test_quality_exact_disables_fast_paint_attn():
    exact_req = SimpleNamespace(sampling_params=SimpleNamespace(quality="exact"))
    lossless_req = SimpleNamespace(sampling_params=SimpleNamespace(quality="lossless"))
    assert hp._allow_fast_paint_attn() is True
    with set_forward_context(0, None, forward_batch=exact_req):
        assert hp._allow_fast_paint_attn() is False
    with set_forward_context(0, None, forward_batch=lossless_req):
        assert hp._allow_fast_paint_attn() is True
    with set_forward_context(0, None):
        assert hp._allow_fast_paint_attn() is True


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L"])
def test_pil_views_to_tensor_matches_reference_exact(mode: str):
    rng = np.random.default_rng(123)
    if mode == "RGB":
        imgs = [
            Image.fromarray(rng.integers(0, 256, (128, 128, 3), dtype=np.uint8), "RGB")
            for _ in range(6)
        ]
    elif mode == "RGBA":
        imgs = [
            Image.fromarray(rng.integers(0, 256, (128, 128, 4), dtype=np.uint8), "RGBA")
            for _ in range(4)
        ]
    else:
        imgs = [
            Image.fromarray(rng.integers(0, 4, (128, 128), dtype=np.uint8), "L")
            for _ in range(4)
        ]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    expected = _reference_pil_views_to_tensor(imgs, 64, device, dtype)
    actual = Hunyuan3DPaintTexGenStage._pil_views_to_tensor(imgs, 64, device, dtype)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.device == expected.device
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_paint_sdpa_matches_pytorch_reference():
    torch.manual_seed(0)
    device = torch.device("cuda")
    for shape in [(2, 4096, 5, 64), (4, 256, 4, 64)]:
        q = torch.randn(shape, device=device, dtype=torch.float16)
        k = torch.randn(shape, device=device, dtype=torch.float16)
        v = torch.randn(shape, device=device, dtype=torch.float16)
        with torch.no_grad():
            actual = _paint_sdpa(q, k, v)
            expected = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            ).transpose(1, 2)
        torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_paint_unet_cfg_fast_path_kv_cache_and_offload_reload_parity():
    torch.manual_seed(7)
    cfg = _tiny_unet_config()
    device = torch.device("cuda")
    dtype = torch.float16

    model_opt = (
        Hunyuan3DPaintUNet(cfg, is_turbo=False).to(device=device, dtype=dtype).eval()
    )
    model_ref = (
        Hunyuan3DPaintUNet(cfg, is_turbo=False).to(device=device, dtype=dtype).eval()
    )
    model_ref.load_state_dict(model_opt.state_dict(), strict=True)

    # Run reference in exact mode with fast CUDA paths disabled
    def _run_two_steps(model: Hunyuan3DPaintUNet, seed: int, use_fast: bool):
        g = torch.Generator(device=device).manual_seed(seed)
        sample = torch.randn((2, 3, 4, 8, 8), generator=g, device=device, dtype=dtype)
        ref_lat = torch.randn((1, 1, 4, 8, 8), generator=g, device=device, dtype=dtype)
        ref_lat = torch.cat([torch.zeros_like(ref_lat), ref_lat])
        norm_lat = torch.randn((2, 3, 4, 8, 8), generator=g, device=device, dtype=dtype)
        pos_lat = torch.randn((2, 3, 4, 8, 8), generator=g, device=device, dtype=dtype)
        cam_gen = torch.zeros((2, 3), device=device, dtype=torch.int64)
        cam_ref = torch.zeros((2, 1), device=device, dtype=torch.int64)
        ref_scale = torch.tensor([0.0, 1.0], device=device, dtype=dtype)
        prompt = torch.cat(
            [torch.zeros_like(model.learned_text_clip_gen), model.learned_text_clip_gen]
        )
        cond_dict: dict[str, torch.Tensor] = {}
        outs = []
        ctx = (
            patch.object(hp, "_allow_fast_paint_attn", return_value=True)
            if use_fast
            else patch.object(hp, "_allow_fast_paint_attn", return_value=False)
        )
        with torch.no_grad(), ctx:
            for ts in (500, 250):
                if not use_fast:
                    # Force standard slow path via grad-disabled CPU-like check? Compare directly
                    with patch.object(
                        Hunyuan3DPaintUNet, "_is_layerwise_offloaded", return_value=True
                    ):
                        out = model(
                            sample,
                            torch.tensor(ts, device=device),
                            prompt,
                            ref_latents=ref_lat,
                            num_in_batch=3,
                            condition_embed_dict=cond_dict,
                            normal_imgs=norm_lat,
                            position_imgs=pos_lat,
                            camera_info_gen=cam_gen,
                            camera_info_ref=cam_ref,
                            ref_scale=ref_scale,
                            return_dict=False,
                        )[0]
                else:
                    out = model(
                        sample,
                        torch.tensor(ts, device=device),
                        prompt,
                        ref_latents=ref_lat,
                        num_in_batch=3,
                        condition_embed_dict=cond_dict,
                        normal_imgs=norm_lat,
                        position_imgs=pos_lat,
                        camera_info_gen=cam_gen,
                        camera_info_ref=cam_ref,
                        ref_scale=ref_scale,
                        return_dict=False,
                    )[0]
                outs.append(out)
                sample = sample + 0.05
        return outs, set(cond_dict.keys())

    ref_outs1, ref_keys = _run_two_steps(model_ref, seed=42, use_fast=False)
    opt_outs1, opt_keys = _run_two_steps(model_opt, seed=42, use_fast=True)
    # condition_embed_dict must never be polluted with internal cache keys
    assert opt_keys == ref_keys
    for o_opt, o_ref in zip(opt_outs1, ref_outs1):
        torch.testing.assert_close(o_opt, o_ref, rtol=5e-3, atol=5e-3)

    # Simulate component CPU offload -> reload between requests and verify second request parity
    model_opt.to("cpu")
    model_opt.to(device)
    ref_outs2, _ = _run_two_steps(model_ref, seed=99, use_fast=False)
    opt_outs2, _ = _run_two_steps(model_opt, seed=99, use_fast=True)
    for o_opt, o_ref in zip(opt_outs2, ref_outs2):
        torch.testing.assert_close(o_opt, o_ref, rtol=5e-3, atol=5e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_decode_postprocess_matches_vae_image_processor():
    torch.manual_seed(0)
    decoded = torch.randn((4, 3, 64, 64), device="cuda", dtype=torch.float16).clamp(
        -1.2, 1.2
    )
    proc = VaeImageProcessor(vae_scale_factor=8)
    expected_pils = proc.postprocess(decoded, output_type="pil")
    imgs_u8 = (
        decoded.float()
        .mul(0.5)
        .add_(0.5)
        .clamp_(0.0, 1.0)
        .mul_(255.0)
        .round_()
        .to(torch.uint8)
        .permute(0, 2, 3, 1)
        .cpu()
        .numpy()
    )
    actual_pils = [Image.fromarray(imgs_u8[i]) for i in range(imgs_u8.shape[0])]
    for act, exp in zip(actual_pils, expected_pils):
        diff = np.abs(np.asarray(act, dtype=np.int16) - np.asarray(exp, dtype=np.int16))
        assert int(diff.max()) <= 1
