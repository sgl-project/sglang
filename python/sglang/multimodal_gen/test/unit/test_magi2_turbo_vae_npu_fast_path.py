# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Ascend NPU fast paths in ``Magi2TurboVAE``."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    can_use_magi2_rmsnorm_act_pad_npu,
    magi2_rmsnorm_act_pad_ncdhw_npu,
)
from sglang.multimodal_gen.configs.models.vaes.magi2 import (
    Magi2TurboVAEArchConfig,
    Magi2TurboVAEConfig,
)
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    use_vae_decode_quality,
)
from sglang.multimodal_gen.runtime.models.vaes.magi2_turbo_vae import (
    Magi2TurboDecoder3d,
    Magi2TurboResnetBlock,
    Magi2TurboUpsample,
    Magi2TurboVAE,
    pad_time_replicate,
    rms_norm_channels,
)
from sglang.multimodal_gen.runtime.models.vaes.magi2_turbo_vae_npu_opt import (
    NpuMagi2TurboResnetBlock,
    NpuMagi2TurboUpsample,
    maybe_optimize_magi2_turbo_vae_npu,
)

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None

HAS_NPU = torch_npu is not None and hasattr(torch, "npu") and torch.npu.is_available()
skip_no_npu = pytest.mark.skipif(not HAS_NPU, reason="Requires Ascend NPU")


def _ref_rmsnorm_act_pad(
    x: torch.Tensor,
    *,
    eps: float,
    act_mode: int,
    pad_t: int,
    conv_bias: torch.Tensor | None,
) -> torch.Tensor:
    if conv_bias is not None:
        x = x + conv_bias.view(1, -1, 1, 1, 1)
    y = rms_norm_channels(x, eps=eps)
    if act_mode == 1:
        y = F.silu(y)
    elif act_mode == 2:
        y = F.relu(y)
    if pad_t > 0:
        y = pad_time_replicate(y, 2 * pad_t + 1)
    return y


def _tiny_vae_config() -> Magi2TurboVAEConfig:
    arch = Magi2TurboVAEArchConfig(
        latent_channels=16,
        decoder_block_out_channels=(32, 64),
        decoder_layers_per_block=(1, 1, 1),
        decoder_spatio_temporal_scaling=(False, True),
        decoder_spatio_only=(False, False),
        decoder_is_dw_conv=(False, False, False),
        first_chunk_size=3,
        step_size=3,
    )
    return Magi2TurboVAEConfig(arch_config=arch)


def test_cpu_guard_and_validation():
    x = torch.randn(1, 64, 3, 8, 8, dtype=torch.bfloat16)
    assert not can_use_magi2_rmsnorm_act_pad_npu(x)
    if HAS_NPU:
        with pytest.raises(ValueError, match="NPU tensor"):
            magi2_rmsnorm_act_pad_ncdhw_npu(x)


@skip_no_npu
@pytest.mark.parametrize("c", [32, 64, 128, 256, 512])
@pytest.mark.parametrize("act_mode", [0, 1, 2])
@pytest.mark.parametrize("pad_t", [0, 1, 2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_magi2_rmsnorm_act_pad_kernel_accuracy(c, act_mode, pad_t, dtype):
    torch.manual_seed(42)
    dev = torch.device("npu:0")
    x = torch.randn(1, c, 3, 12, 16, device=dev, dtype=dtype)
    bias = torch.randn(c, device=dev, dtype=dtype) * 0.2

    with torch.no_grad():
        assert can_use_magi2_rmsnorm_act_pad_npu(x, pad_t=pad_t, conv_bias=bias)
        out = magi2_rmsnorm_act_pad_ncdhw_npu(
            x, eps=1e-6, act_mode=act_mode, pad_t=pad_t, conv_bias=bias
        )
        ref = _ref_rmsnorm_act_pad(
            x, eps=1e-6, act_mode=act_mode, pad_t=pad_t, conv_bias=bias
        )

    atol = (
        2e-2 if dtype == torch.bfloat16 else (5e-3 if dtype == torch.float16 else 1e-4)
    )
    rtol = (
        2e-2 if dtype == torch.bfloat16 else (5e-3 if dtype == torch.float16 else 1e-4)
    )
    assert out.shape == ref.shape
    torch.testing.assert_close(out.float(), ref.float(), atol=atol, rtol=rtol)


@skip_no_npu
def test_magi2_rmsnorm_act_pad_single_frame_and_inplace():
    torch.manual_seed(9)
    dev = torch.device("npu:0")
    x = torch.randn(2, 64, 1, 10, 12, device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        out_pad = magi2_rmsnorm_act_pad_ncdhw_npu(x, eps=1e-6, act_mode=1, pad_t=1)
        ref_pad = _ref_rmsnorm_act_pad(x, eps=1e-6, act_mode=1, pad_t=1, conv_bias=None)
        torch.testing.assert_close(
            out_pad.float(), ref_pad.float(), atol=2e-2, rtol=2e-2
        )

        x_clone = x.clone()
        out_inp = magi2_rmsnorm_act_pad_ncdhw_npu(
            x_clone, eps=1e-6, act_mode=2, pad_t=0, inplace=True
        )
        ref_inp = _ref_rmsnorm_act_pad(x, eps=1e-6, act_mode=2, pad_t=0, conv_bias=None)
        assert out_inp.data_ptr() == x_clone.data_ptr()
        torch.testing.assert_close(
            out_inp.float(), ref_inp.float(), atol=2e-2, rtol=2e-2
        )

    with pytest.raises(ValueError, match="inplace=True"):
        magi2_rmsnorm_act_pad_ncdhw_npu(x, pad_t=1, inplace=True)
    with pytest.raises(ValueError, match="act_mode"):
        magi2_rmsnorm_act_pad_ncdhw_npu(x, act_mode=3)


@skip_no_npu
@pytest.mark.parametrize("in_ch,out_ch,after_up", [(64, 64, False), (64, 32, True)])
def test_npu_resnet_block_parity(in_ch, out_ch, after_up):
    torch.manual_seed(13)
    dev = torch.device("npu:0")
    ref_blk = (
        Magi2TurboResnetBlock(
            in_channels=in_ch,
            out_channels=out_ch,
            norm_eps=1e-6,
            is_dw_conv=False,
            dw_kernel_size=5,
            after_upsample=after_up,
        )
        .to(device=dev, dtype=torch.bfloat16)
        .eval()
    )

    x = torch.randn(1, in_ch, 3, 12, 16, device=dev, dtype=torch.bfloat16)
    x_orig = x.clone()
    with torch.no_grad():
        ref_out = ref_blk(x)

    from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import VaeFastPathGate

    gate = VaeFastPathGate()
    gate.enabled = True
    npu_blk = NpuMagi2TurboResnetBlock(ref_blk, gate)
    with torch.no_grad():
        fast_out = npu_blk(x)
        # Ensure in-place residual add does not mutate caller input x
        assert torch.equal(x, x_orig)
        torch.testing.assert_close(
            fast_out.float(), ref_out.float(), atol=5e-2, rtol=3e-2
        )

        gate.enabled = False
        exact_out = npu_blk(x)
        assert torch.equal(exact_out, ref_out)


@skip_no_npu
@pytest.mark.parametrize("temporal", [False, True])
@pytest.mark.parametrize("is_first_chunk", [True, False])
def test_npu_upsample_parity(temporal, is_first_chunk):
    torch.manual_seed(21)
    dev = torch.device("npu:0")
    ref_up = (
        Magi2TurboUpsample(dim=64, temporal=temporal)
        .to(device=dev, dtype=torch.bfloat16)
        .eval()
    )
    x = torch.randn(1, 64, 3, 10, 14, device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        ref_out = ref_up(x, is_first_chunk=is_first_chunk)

    from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import VaeFastPathGate

    gate = VaeFastPathGate()
    gate.enabled = True
    npu_up = NpuMagi2TurboUpsample(ref_up, gate)
    with torch.no_grad():
        fast_out = npu_up(x, is_first_chunk=is_first_chunk)
        torch.testing.assert_close(
            fast_out.float(), ref_out.float(), atol=2e-2, rtol=2e-2
        )


@skip_no_npu
def test_full_magi2_turbo_vae_quality_gate_and_idempotence(monkeypatch):
    torch.manual_seed(77)
    dev = torch.device("npu:0")
    vae = Magi2TurboVAE(_tiny_vae_config()).to(device=dev, dtype=torch.bfloat16).eval()
    z = torch.randn(1, 16, 3, 8, 8, device=dev, dtype=torch.bfloat16)

    with torch.no_grad():
        ref_out = vae.decoder(z, is_first_chunk=True)
        ref_u8 = vae.decoder(z, is_first_chunk=True, uint8_thwc_trim=(0, 1))

    opt_vae = maybe_optimize_magi2_turbo_vae_npu(vae)
    assert opt_vae is vae
    # Keep Magi2TurboDecoder3d type and named_modules() paths intact for layerwise offload
    assert isinstance(vae.decoder, Magi2TurboDecoder3d)
    assert "decoder.up_blocks" in dict(vae.named_modules())
    assert "forward" in vars(vae.decoder)
    # Calling twice is idempotent
    maybe_optimize_magi2_turbo_vae_npu(vae)
    assert isinstance(vae.decoder, Magi2TurboDecoder3d)

    with torch.no_grad():
        with use_vae_decode_quality(vae, "exact"):
            exact_out = vae.decoder(z, is_first_chunk=True)
            assert torch.equal(exact_out, ref_out)

        with use_vae_decode_quality(vae, "lossless"):
            fast_out = vae.decoder(z, is_first_chunk=True)
            fast_u8 = vae.decoder(z, is_first_chunk=True, uint8_thwc_trim=(0, 1))
            torch.testing.assert_close(
                fast_out.float(), ref_out.float(), atol=8e-2, rtol=4e-2
            )
            assert fast_u8.dtype == torch.uint8
            assert fast_u8.shape == ref_u8.shape
            assert (fast_u8.int() - ref_u8.int()).abs().max().item() <= 4

        # torch.compiler.is_compiling() cleanly falls back to eager path
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
        with use_vae_decode_quality(vae, "lossless"):
            compiling_out = vae.decoder(z, is_first_chunk=True)
            assert torch.equal(compiling_out, ref_out)
        monkeypatch.undo()
