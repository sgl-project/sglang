# SPDX-License-Identifier: Apache-2.0
"""Unit tests for LTX-2 Video VAE use_slicing fix, Upsampler3d residual, and Triton AdaLN fusion."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    use_vae_decode_quality,
    vae_fast_path_state,
)
from sglang.multimodal_gen.runtime.models.vaes.ltx_2_vae import (
    AutoencoderKLLTX2Video,
    LTX2VideoDecoder3d,
    LTXVideoUpsampler3d,
)
from sglang.multimodal_gen.runtime.models.vaes.ltx_2_vae_opt import (
    _HAS_TRITON,
    maybe_optimize_ltx2_vae,
)
from sglang.multimodal_gen.runtime.platforms import current_platform

_HAS_SUPPORTED_ACCEL = current_platform.is_cuda() or current_platform.is_npu()
_ACCEL_DEVICE = "cuda" if current_platform.is_cuda() else "npu"


@pytest.mark.parametrize("batch_size", [2, 3])
@pytest.mark.parametrize("temb_mode", ["per_sample", "broadcast", "scalar"])
def test_decode_use_slicing_with_temb_pairs_slices_with_zip(
    batch_size: int, temb_mode: str
) -> None:
    """Regression test: decode() with use_slicing=True and temb!=None must pair (z_slice, t_slice)."""
    seen_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []

    class _StubVAE:
        use_slicing = True
        use_framewise_decoding = False
        tile_sample_min_num_frames = 16
        temporal_compression_ratio = 8

        def _decode(self, z_slice, t_slice=None, causal=None, on_frames=None):
            seen_pairs.append((z_slice, t_slice))
            assert z_slice.ndim == 5 and z_slice.shape[0] == 1
            assert t_slice is not None
            return SimpleNamespace(sample=z_slice + t_slice.reshape(1, 1, 1, 1, 1))

    z = torch.arange(batch_size * 4 * 2 * 2 * 2, dtype=torch.float32).reshape(
        batch_size, 4, 2, 2, 2
    )
    if temb_mode == "per_sample":
        temb = torch.arange(batch_size, dtype=torch.float32) * 10.0
        expected = z + temb.view(batch_size, 1, 1, 1, 1)
    elif temb_mode == "broadcast":
        temb = torch.tensor([5.0], dtype=torch.float32)
        expected = z + 5.0
    else:
        temb = torch.tensor(5.0, dtype=torch.float32)
        expected = z + 5.0

    out = AutoencoderKLLTX2Video.decode(_StubVAE(), z, temb=temb, return_dict=True)
    assert len(seen_pairs) == batch_size
    assert torch.equal(out.sample, expected)


def test_upsampler3d_deferred_residual_bit_exact_and_autograd_safe() -> None:
    torch.manual_seed(42)
    up = LTXVideoUpsampler3d(
        in_channels=16, stride=(2, 2, 2), residual=True, upscale_factor=2
    ).eval()
    x = torch.randn(1, 16, 3, 4, 4, requires_grad=True)

    def ref_forward(inp: torch.Tensor) -> torch.Tensor:
        b, _c, t, h, w = inp.shape
        r = inp.reshape(b, -1, 2, 2, 2, t, h, w)
        r = r.permute(0, 1, 5, 2, 6, 3, 7, 4).flatten(6, 7).flatten(4, 5).flatten(2, 3)
        r = r.repeat(1, 4, 1, 1, 1)[:, :, 1:]
        y = up.conv(inp)
        y = y.reshape(b, -1, 2, 2, 2, t, h, w)
        y = y.permute(0, 1, 5, 2, 6, 3, 7, 4).flatten(6, 7).flatten(4, 5).flatten(2, 3)
        return y[:, :, 1:] + r

    with torch.no_grad():
        y_ref = ref_forward(x.detach())
        y_opt = up(x.detach())
    assert torch.equal(y_opt, y_ref)

    y_grad = up(x)
    y_grad.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_maybe_optimize_ltx2_vae_installer_and_idempotency() -> None:
    plain = torch.nn.Linear(4, 4)
    assert maybe_optimize_ltx2_vae(plain) is plain

    class _TinyLTX2(AutoencoderKLLTX2Video):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)
            self.decoder = LTX2VideoDecoder3d(
                in_channels=8,
                out_channels=3,
                block_out_channels=(16, 32),
                spatio_temporal_scaling=(True, True),
                layers_per_block=(1, 1, 1),
                patch_size=1,
                patch_size_t=1,
                timestep_conditioning=True,
                upsample_residual=(True, True),
                upsample_factor=(2, 2),
            )

    vae = _TinyLTX2()
    keys_before = set(vae.state_dict().keys())

    with (
        patch(
            "sglang.multimodal_gen.runtime.models.vaes.ltx_2_vae_opt._HAS_TRITON",
            True,
        ),
        patch(
            "sglang.multimodal_gen.runtime.models.vaes.ltx_2_vae_opt.current_platform"
        ) as plat,
    ):
        plat.is_cuda.return_value = True
        plat.is_npu.return_value = False
        maybe_optimize_ltx2_vae(vae)
        gate1 = vae._sgl_ltx2_gate
        maybe_optimize_ltx2_vae(vae)
        assert vae._sgl_ltx2_gate is gate1

    assert set(vae.state_dict().keys()) == keys_before
    assert getattr(vae.decoder, "_sgl_gate", None) is gate1
    assert vae_fast_path_state(vae) == (False, False)


@pytest.mark.skipif(
    not _HAS_TRITON or not _HAS_SUPPORTED_ACCEL,
    reason="NVIDIA CUDA or Ascend NPU with Triton required",
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("channels", [128, 256, 1024])
@pytest.mark.parametrize("frames", [1, 3])
def test_fused_norm_adaln_silu_matches_eager(
    dtype: torch.dtype, channels: int, frames: int
) -> None:
    from sglang.kernels.ops.diffusion import ltx2_pixel_norm_adaln_silu

    torch.manual_seed(42)
    x = torch.randn(2, channels, frames, 8, 8, device=_ACCEL_DEVICE, dtype=dtype)
    scale = torch.randn(2, channels, 1, 1, 1, device=_ACCEL_DEVICE, dtype=dtype) * 0.1
    shift = torch.randn(2, channels, 1, 1, 1, device=_ACCEL_DEVICE, dtype=dtype) * 0.1

    with torch.no_grad():
        ref = torch.nn.functional.silu(
            (x / torch.sqrt(torch.mean(x**2, dim=1, keepdim=True) + 1e-8)) * (1 + scale)
            + shift
        )
        got = ltx2_pixel_norm_adaln_silu(x, 1e-8, scale, shift)

    atol = (
        7e-2 if dtype == torch.bfloat16 else (2e-2 if dtype == torch.float16 else 1e-4)
    )
    torch.testing.assert_close(got, ref, atol=atol, rtol=1e-2)

    if current_platform.is_cuda():
        x_cl = x.contiguous(memory_format=torch.channels_last_3d)
        with torch.no_grad():
            got_cl = ltx2_pixel_norm_adaln_silu(x_cl, 1e-8, scale, shift)
        assert got_cl.is_contiguous(memory_format=torch.channels_last_3d)
        torch.testing.assert_close(got_cl, ref, atol=atol, rtol=1e-2)


@pytest.mark.skipif(
    not _HAS_TRITON or not _HAS_SUPPORTED_ACCEL,
    reason="NVIDIA CUDA or Ascend NPU with Triton required",
)
def test_fused_norm_adaln_silu_raises_on_mismatched_adaln() -> None:
    from sglang.kernels.ops.diffusion import ltx2_pixel_norm_adaln_silu

    x = torch.randn(2, 16, 1, 4, 4, device=_ACCEL_DEVICE, dtype=torch.bfloat16)
    bad_scale = torch.randn(2, 8, 1, 1, 1, device=_ACCEL_DEVICE, dtype=torch.bfloat16)
    shift = torch.randn(2, 16, 1, 1, 1, device=_ACCEL_DEVICE, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="scale/shift shape"):
        ltx2_pixel_norm_adaln_silu(x, 1e-8, bad_scale, shift)


@pytest.mark.skipif(
    not _HAS_TRITON or not _HAS_SUPPORTED_ACCEL,
    reason="NVIDIA CUDA or Ascend NPU with Triton required",
)
def test_ltx2_decoder_exact_bit_identity_and_lossless_accuracy() -> None:
    torch.manual_seed(42)

    class _TinyLTX2(AutoencoderKLLTX2Video):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)
            self.decoder = LTX2VideoDecoder3d(
                in_channels=16,
                out_channels=3,
                block_out_channels=(16, 32),
                spatio_temporal_scaling=(True, True),
                layers_per_block=(1, 1, 1),
                patch_size=1,
                patch_size_t=1,
                timestep_conditioning=True,
                upsample_residual=(True, True),
                upsample_factor=(2, 2),
            )

    vae = _TinyLTX2().to(device=_ACCEL_DEVICE, dtype=torch.bfloat16).eval()
    ref = copy.deepcopy(vae).eval()
    maybe_optimize_ltx2_vae(vae)

    z = torch.randn(1, 16, 2, 4, 4, device=_ACCEL_DEVICE, dtype=torch.bfloat16)
    temb = torch.tensor([0.05], device=_ACCEL_DEVICE, dtype=torch.bfloat16)

    with torch.no_grad():
        ref_out = ref.decoder(z, temb)
        with use_vae_decode_quality(vae, "lossless"):
            opt_out = vae.decoder(z, temb)
        with use_vae_decode_quality(vae, "exact"):
            exact_out = vae.decoder(z, temb)

    assert torch.equal(exact_out, ref_out)
    cos = torch.nn.functional.cosine_similarity(
        opt_out.float().flatten(), ref_out.float().flatten(), dim=0
    ).item()
    rel_l2 = (
        (opt_out.float() - ref_out.float()).norm()
        / ref_out.float().norm().clamp_min(1e-6)
    ).item()
    assert cos > 0.999, f"cosine similarity too low: {cos}"
    assert rel_l2 < 2e-2, f"relative L2 error too high: {rel_l2}"
