# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import copy
import math
from contextlib import contextmanager

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.diffusion.attention import flux2_vae as vae_attn_mod
from sglang.kernels.ops.diffusion.attention.flux2_vae import try_flux2_vae_attention
from sglang.multimodal_gen.runtime.models.vaes import flux2_vae_cuda_opt as vae_opt
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    use_vae_decode_quality,
)

requires_sm90_cuda = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or not current_arch().is_sm_at_least(9),
    reason="Requires NVIDIA SM90+ CUDA GPU",
)


@contextmanager
def _count_tiled_attention():
    calls = {"count": 0}
    orig = vae_attn_mod.try_flux2_vae_attention

    def wrapped(q, k, v):
        calls["count"] += 1
        return orig(q, k, v)

    vae_attn_mod.try_flux2_vae_attention = wrapped
    try:
        yield calls
    finally:
        vae_attn_mod.try_flux2_vae_attention = orig


@requires_sm90_cuda
@pytest.mark.parametrize(
    ("batch", "tokens"),
    [
        (1, 4096),
        (1, 12000),  # non-power-of-two resolution (e.g. 1280x720 / rectangular)
        (1, 16384),  # 1024x1024 image latent (128x128)
        (2, 4096),
    ],
)
@torch.no_grad()
def test_try_flux2_vae_attention_fp64_oracle(batch: int, tokens: int) -> None:
    torch.manual_seed(batch * 100000 + tokens)
    device = torch.device("cuda")
    width = 512
    q = torch.randn(batch, tokens, width, device=device, dtype=torch.bfloat16) * 0.5
    k = torch.randn(batch, tokens, width, device=device, dtype=torch.bfloat16) * 0.5
    v = torch.randn(batch, tokens, width, device=device, dtype=torch.bfloat16) * 0.5

    out = try_flux2_vae_attention(q, k, v)
    assert out is not None
    assert out.shape == q.shape and out.dtype == torch.bfloat16

    ref_sdpa = F.scaled_dot_product_attention(
        q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1)
    ).squeeze(1)

    # Check fp64 oracle on first 256 rows of every batch item.
    rows = min(256, tokens)
    for b in range(batch):
        q64 = q[b, :rows].double()
        k64 = k[b].double()
        v64 = v[b].double()
        ref64 = torch.softmax((q64 @ k64.T) * (1.0 / math.sqrt(width)), dim=-1) @ v64
        err_fast = out[b, :rows].double() - ref64
        err_sdpa = ref_sdpa[b, :rows].double() - ref64
        rms_fast = err_fast.pow(2).mean().sqrt().item()
        rms_sdpa = err_sdpa.pow(2).mean().sqrt().item()
        max_fast = err_fast.abs().max().item()
        max_sdpa = err_sdpa.abs().max().item()
        assert rms_fast <= rms_sdpa * 1.15
        assert max_fast <= max_sdpa * 1.35
        assert abs(err_fast.mean().item()) < 1e-4


@requires_sm90_cuda
@torch.no_grad()
def test_try_flux2_vae_attention_guards_and_nan() -> None:
    device = torch.device("cuda")
    # Unsupported token count, head width, dtype, or non-contiguous layout returns None.
    q_small = torch.randn(1, 2048, 512, device=device, dtype=torch.bfloat16)
    assert try_flux2_vae_attention(q_small, q_small, q_small) is None

    q_w256 = torch.randn(1, 4096, 256, device=device, dtype=torch.bfloat16)
    assert try_flux2_vae_attention(q_w256, q_w256, q_w256) is None

    q_fp16 = torch.randn(1, 4096, 512, device=device, dtype=torch.float16)
    assert try_flux2_vae_attention(q_fp16, q_fp16, q_fp16) is None

    q_nc = torch.randn(1, 8192, 512, device=device, dtype=torch.bfloat16)[:, ::2, :]
    assert try_flux2_vae_attention(q_nc, q_nc, q_nc) is None

    # NaN in row 0 propagates to row 0 without poisoning row 1.
    q = torch.randn(1, 4096, 512, device=device, dtype=torch.bfloat16) * 0.25
    k = torch.randn_like(q) * 0.25
    v = torch.randn_like(q) * 0.25
    q[0, 0, 0] = float("nan")
    out = try_flux2_vae_attention(q, k, v)
    assert out is not None
    assert torch.isnan(out[0, 0]).all()
    assert torch.isfinite(out[0, 1]).all()


@requires_sm90_cuda
@torch.no_grad()
def test_kl_vae_mid_block_attention_activates_and_respects_exact_mode() -> None:
    from diffusers.models.autoencoders.vae import Decoder

    class _MidAttnVAE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.decoder = Decoder(
                in_channels=16,
                out_channels=3,
                up_block_types=("UpDecoderBlock2D",),
                block_out_channels=(512,),
                layers_per_block=1,
                norm_num_groups=32,
                act_fn="silu",
            )

        def decode(self, z: torch.Tensor) -> torch.Tensor:
            return self.decoder(z)

    device = torch.device("cuda")
    torch.manual_seed(77)
    with torch.device(device):
        torch.set_default_dtype(torch.bfloat16)
        vae = _MidAttnVAE().eval()
        torch.set_default_dtype(torch.float32)
    for p in vae.parameters():
        p.data.normal_(0.0, 0.02)
    vae_orig = copy.deepcopy(vae)
    vae_ref = copy.deepcopy(vae)

    vae_opt._install_decoder_fast_paths(vae, "MidAttn-opt", wide_attention=True)
    vae_opt._install_decoder_fast_paths(vae_ref, "MidAttn-ref", wide_attention=False)

    # 64x64 latent -> 4096 tokens, 512 channels -> hits tiled wide attention!
    z = torch.randn(1, 16, 64, 64, device=device, dtype=torch.bfloat16)

    with _count_tiled_attention() as calls, use_vae_decode_quality(vae, "lossless"):
        y_opt = vae.decode(z)
    with use_vae_decode_quality(vae_ref, "lossless"):
        y_ref = vae_ref.decode(z)

    assert calls["count"] == 1
    assert torch.isfinite(y_opt).all()
    assert (y_opt.float() - y_ref.float()).abs().max().item() < 1e-2

    # quality="exact" must bypass tiled attention and stay bit-identical to diffusers.
    with _count_tiled_attention() as exact_calls, use_vae_decode_quality(vae, "exact"):
        y_exact = vae.decode(z)
    y_orig = vae_orig.decode(z)
    assert exact_calls["count"] == 0
    assert torch.equal(y_exact.view(torch.int16), y_orig.view(torch.int16))


@requires_sm90_cuda
def test_select_tile_shape_hopper_and_fallback() -> None:
    if current_arch().is_sm(9, 0):
        assert vae_attn_mod._select_tile_shape(4096) == (4096, 4096)
        assert vae_attn_mod._select_tile_shape(16384) == (8192, 8192)
        assert vae_attn_mod._select_tile_shape(65536) == (8192, 8192)
    else:
        assert vae_attn_mod._select_tile_shape(16384) == (4096, 4096)
