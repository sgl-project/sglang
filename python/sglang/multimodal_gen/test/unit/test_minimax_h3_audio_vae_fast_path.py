# SPDX-License-Identifier: Apache-2.0
"""Unit tests for MiniMax-H3 Audio VAE CUDA fast path and multi-GPU tile plan."""

import pytest
import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import weight_norm
from torch.nn.utils.parametrize import is_parametrized

from sglang.multimodal_gen.runtime.models.vaes.alias_free import (
    DownSample1d,
    UpSample1d,
)
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    VaeFastPathGate,
    use_vae_fast_path,
)
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_vae_cuda_opt import (
    _optimize_minimax_h3_audio_vae,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.decoding import (
    MiniMaxH3DecodingStage,
)
from sglang.multimodal_gen.runtime.platforms import current_platform

requires_cuda = pytest.mark.skipif(
    not (current_platform.is_cuda() and not current_platform.is_rocm()),
    reason="CUDA Triton alias-free kernels require NVIDIA CUDA",
)


@requires_cuda
@pytest.mark.parametrize(
    "channels,length",
    [(512, 1035), (128, 10350), (16, 82800), (8, 7), (4, 1)],
)
def test_triton_upsample1d_beats_or_matches_eager_against_fp64_oracle(channels, length):
    from sglang.kernels.ops.diffusion import alias_free_upsample1d_r2_k12

    torch.manual_seed(0)
    up = UpSample1d(ratio=2, kernel_size=12).cuda().eval()
    up64 = UpSample1d(ratio=2, kernel_size=12).cuda().double().eval()
    x = torch.randn(2, channels, length, device="cuda", dtype=torch.float32)

    with torch.inference_mode():
        eager = up(x)
        oracle = up64(x.double())
        triton_out = alias_free_upsample1d_r2_k12(x, up.filter)
        # Non-contiguous input parity
        x_nc = x.transpose(1, 2).contiguous().transpose(1, 2)
        triton_nc = alias_free_upsample1d_r2_k12(x_nc, up.filter)

    assert triton_out.shape == eager.shape
    assert torch.equal(triton_out, triton_nc)
    rms_eager = (eager.double() - oracle).pow(2).mean().sqrt().item()
    rms_triton = (triton_out.double() - oracle).pow(2).mean().sqrt().item()
    max_eager = (eager.double() - oracle).abs().max().item()
    max_triton = (triton_out.double() - oracle).abs().max().item()
    assert rms_triton <= max(rms_eager * 1.1, 1e-7)
    assert max_triton <= max(max_eager * 1.1, 1e-6)


@requires_cuda
@pytest.mark.parametrize(
    "channels,length",
    [(512, 2070), (128, 20700), (16, 165600), (8, 14), (4, 2)],
)
def test_triton_downsample1d_beats_or_matches_eager_against_fp64_oracle(
    channels, length
):
    from sglang.kernels.ops.diffusion import alias_free_downsample1d_s2_k12

    torch.manual_seed(0)
    dn = DownSample1d(ratio=2, kernel_size=12).cuda().eval()
    dn64 = DownSample1d(ratio=2, kernel_size=12).cuda().double().eval()
    x = torch.randn(2, channels, length, device="cuda", dtype=torch.float32)

    with torch.inference_mode():
        eager = dn(x)
        oracle = dn64(x.double())
        triton_out = alias_free_downsample1d_s2_k12(x, dn.lowpass.filter)
        x_nc = x.transpose(1, 2).contiguous().transpose(1, 2)
        triton_nc = alias_free_downsample1d_s2_k12(x_nc, dn.lowpass.filter)

    assert triton_out.shape == eager.shape
    assert torch.equal(triton_out, triton_nc)
    rms_eager = (eager.double() - oracle).pow(2).mean().sqrt().item()
    rms_triton = (triton_out.double() - oracle).pow(2).mean().sqrt().item()
    max_eager = (eager.double() - oracle).abs().max().item()
    max_triton = (triton_out.double() - oracle).abs().max().item()
    assert rms_triton <= max(rms_eager * 1.1, 1e-7)
    assert max_triton <= max(max_eager * 1.1, 1e-6)


@requires_cuda
def test_triton_alias_free_nan_inf_parity():
    from sglang.kernels.ops.diffusion import (
        alias_free_downsample1d_s2_k12,
        alias_free_upsample1d_r2_k12,
    )

    up = UpSample1d(ratio=2, kernel_size=12).cuda().eval()
    dn = DownSample1d(ratio=2, kernel_size=12).cuda().eval()
    x = torch.zeros(1, 2, 32, device="cuda", dtype=torch.float32)
    x[0, 0, 10] = float("nan")
    x[0, 1, 15] = float("inf")

    with torch.inference_mode():
        u_ref, u_tri = up(x), alias_free_upsample1d_r2_k12(x, up.filter)
        d_ref, d_tri = dn(x), alias_free_downsample1d_s2_k12(x, dn.lowpass.filter)
    assert torch.equal(torch.isnan(u_tri), torch.isnan(u_ref))
    assert torch.equal(torch.isinf(u_tri), torch.isinf(u_ref))
    assert torch.equal(torch.isnan(d_tri), torch.isnan(d_ref))
    assert torch.equal(torch.isinf(d_tri), torch.isinf(d_ref))


@requires_cuda
def test_audio_vae_optimizer_folds_weight_norm_bit_exact_and_gates_resampling():
    class TinyAudioBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = weight_norm(nn.Conv1d(16, 16, kernel_size=3, padding=1))
            self.up = UpSample1d(ratio=2, kernel_size=12)
            self.dn = DownSample1d(ratio=2, kernel_size=12)

        def forward(self, x):
            return self.dn(self.up(self.conv(x)))

    torch.manual_seed(0)
    model = TinyAudioBlock().cuda().eval()
    x = torch.randn(2, 16, 128, device="cuda", dtype=torch.float32)

    with torch.inference_mode():
        ref = model(x)

    assert is_parametrized(model.conv, "weight")
    _optimize_minimax_h3_audio_vae(model, fast_resample=True)
    assert not is_parametrized(model.conv, "weight")
    assert isinstance(model._sgl_gate, VaeFastPathGate)
    assert model.up._sgl_gate is model._sgl_gate
    assert model.dn.lowpass._sgl_gate is model._sgl_gate

    # Gate closed (quality="exact"): 100% bit-exact to original parameterized eager
    with torch.inference_mode(), use_vae_fast_path(model, False):
        exact_out = model(x)
    assert torch.equal(exact_out, ref)

    # Gate open (quality="lossless"): runs fused Triton resampling cleanly
    with torch.inference_mode(), use_vae_fast_path(model, True):
        fast_out = model(x)
    torch.testing.assert_close(fast_out, ref, rtol=1e-5, atol=1e-5)
    assert not model._sgl_gate.enabled


def test_overlap_audio_tile_budget_scales_with_world_size_arch_and_duration():
    fn = MiniMaxH3DecodingStage._overlap_audio_tile_budget
    # SM90 fast audio (~32ms / 5s): 2-GPU hands 1 tile on Window 0 only (not 12 across all windows!)
    assert fn(2, fast_audio=True, audio_latent_frames=207, sm10_plus=False) == 1
    assert fn(4, fast_audio=True, audio_latent_frames=207, sm10_plus=False) == 2
    assert fn(8, fast_audio=True, audio_latent_frames=207, sm10_plus=False) == 2
    # SM10x+ GPUs run FP16 video tiles ~2.5x faster relative to FP32 audio -> keep larger head start
    assert fn(2, fast_audio=True, audio_latent_frames=207, sm10_plus=True) == 6
    assert fn(4, fast_audio=True, audio_latent_frames=207, sm10_plus=True) == 9
    assert fn(8, fast_audio=True, audio_latent_frames=207, sm10_plus=True) == 10
    # Longer clips (15s = 621 frames) scale proportionally without exceeding cap
    assert fn(2, fast_audio=True, audio_latent_frames=621, sm10_plus=False) == 3
    assert fn(8, fast_audio=True, audio_latent_frames=621, sm10_plus=False) == 5
    assert fn(4, fast_audio=True, audio_latent_frames=621, sm10_plus=True) == 12
    # Exact/unfused audio (~102ms / 5s on SM90) still avoids 12-tile over-stealing on 2 GPUs
    assert fn(2, fast_audio=False, audio_latent_frames=207, sm10_plus=False) == 4
    assert fn(8, fast_audio=False, audio_latent_frames=207, sm10_plus=False) == 7
    assert fn(1, fast_audio=True, audio_latent_frames=207, sm10_plus=False) == 0
