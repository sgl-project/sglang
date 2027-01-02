# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Qwen-Image 2.1 VAE CUDA encoder/tiled & Ascend NPU fast paths."""

from __future__ import annotations

import copy
from unittest.mock import patch

import pytest
import torch

from sglang.multimodal_gen.configs.models.vaes.qwenimage21 import (
    QwenImage21VAEArchConfig,
    QwenImage21VAEConfig,
)
from sglang.multimodal_gen.runtime.models.vaes.autoencoder_kl_qwenimage21 import (
    AutoencoderKLQwenImage21,
)
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    use_vae_decode_quality,
    vae_fast_path_state,
)
from sglang.multimodal_gen.runtime.models.vaes.qwen_image21_vae_npu_opt import (
    NpuExpand2xUpsample,
    NpuFoldedPadConv2d,
    NpuFusedChannelRMSNormSiLU,
    maybe_optimize_qwen_image21_vae_npu,
)
from sglang.multimodal_gen.runtime.platforms import current_platform


def _tiny_qwen21_vae(
    *,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    use_tiling: bool = False,
) -> AutoencoderKLQwenImage21:
    torch.manual_seed(42)
    arch = QwenImage21VAEArchConfig(
        in_channels=4,
        out_channels=4,
        base_dim=16,
        decoder_base_dim=16,
        z_dim=8,
        dim_mult=(1, 2, 4, 4),
        num_res_blocks=1,
        temperal_downsample=(False, False, False),
        is_residual=True,
        scale_factor_spatial=8,
        spatial_compression_ratio=8,
        vae_scale_factor=8,
    )
    cfg = QwenImage21VAEConfig(
        arch_config=arch,
        use_tiling=use_tiling,
        use_temporal_tiling=False,
        use_parallel_tiling=False,
    )
    model = AutoencoderKLQwenImage21(cfg).to(device=device, dtype=dtype).eval()
    if use_tiling:
        ratio = model.spatial_compression_ratio
        model.tile_sample_min_height = 8 * ratio
        model.tile_sample_min_width = 8 * ratio
        model.tile_sample_stride_height = 6 * ratio
        model.tile_sample_stride_width = 6 * ratio
    return model


def test_context_tiled_preserves_channels_last_when_layout_enabled() -> None:
    """_context_tiled calls branch._sgl_ensure_layout() and keeps channels_last_3d."""
    model = _tiny_qwen21_vae(use_tiling=True)
    assert model._context_tiles_supported is True
    seen_channels_last: list[bool] = []
    ensure_calls = 0

    def _ensure_layout() -> bool:
        nonlocal ensure_calls
        ensure_calls += 1
        return True

    model.decoder._sgl_ensure_layout = _ensure_layout

    def _hook(_mod, inp):
        seen_channels_last.append(
            inp[0].is_contiguous(memory_format=torch.channels_last_3d)
        )

    handle = model.decoder.up_blocks[0].register_forward_pre_hook(_hook)
    try:
        z = torch.randn(1, 8, 1, 10, 10)
        with torch.inference_mode():
            model.decode(z)
    finally:
        handle.remove()

    assert ensure_calls == 1
    assert seen_channels_last and all(seen_channels_last)


def test_context_tiled_exact_preserves_initial_slice_layout() -> None:
    """When channels_last fast path is off, _context_prefix leaves the initial slice layout unchanged."""
    model = _tiny_qwen21_vae(use_tiling=True)
    assert model._context_tiles_supported is True
    seen_strides: list[tuple[int, ...]] = []

    def _hook(_mod, inp):
        seen_strides.append(inp[0].stride())

    handle = model.encoder.conv_in.register_forward_pre_hook(_hook)
    try:
        img = torch.randn(1, 4, 1, 80, 80).contiguous(
            memory_format=torch.channels_last_3d
        )
        with torch.inference_mode():
            model.encode(img)
    finally:
        handle.remove()

    assert seen_strides
    assert all(
        s[-4] == 1 for s in seen_strides
    )  # channel stride stays 1 (channels-last)


def test_npu_installer_passthrough_and_state_dict_keys() -> None:
    plain = torch.nn.Linear(4, 4)
    assert maybe_optimize_qwen_image21_vae_npu(plain) is plain

    model = _tiny_qwen21_vae()
    keys_before = set(model.state_dict().keys())

    with (
        patch(
            "sglang.multimodal_gen.runtime.models.vaes.qwen_image21_vae_npu_opt._HAS_TRITON",
            True,
        ),
        patch(
            "sglang.multimodal_gen.runtime.models.vaes.qwen_image21_vae_npu_opt.current_platform"
        ) as plat,
    ):
        plat.is_npu.return_value = True
        maybe_optimize_qwen_image21_vae_npu(model)
        # Idempotent
        maybe_optimize_qwen_image21_vae_npu(model)

    assert set(model.state_dict().keys()) == keys_before
    assert any(isinstance(m, NpuFusedChannelRMSNormSiLU) for m in model.modules())
    assert any(isinstance(m, NpuFoldedPadConv2d) for m in model.modules())
    assert any(isinstance(m, NpuExpand2xUpsample) for m in model.modules())
    assert vae_fast_path_state(model) == (False, False)


@pytest.mark.skipif(
    not current_platform.is_npu(),
    reason="Ascend NPU required",
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_npu_fast_path_accuracy_and_exact_bit_identity(dtype: torch.dtype) -> None:
    model = _tiny_qwen21_vae(device="npu", dtype=dtype)
    ref = copy.deepcopy(model).eval()
    maybe_optimize_qwen_image21_vae_npu(model)

    z = torch.randn(1, 8, 1, 8, 8, device="npu", dtype=dtype)
    img = torch.randn(1, 4, 1, 64, 64, device="npu", dtype=dtype)

    with torch.no_grad():
        ref_dec = ref.decode(z)
        ref_enc = ref.encode(img).mode()

        with use_vae_decode_quality(model, "lossless"):
            opt_dec = model.decode(z)
            opt_enc = model.encode(img).mode()

        with use_vae_decode_quality(model, "exact"):
            exact_dec = model.decode(z)
            exact_enc = model.encode(img).mode()

    # FP32 Conv2d on Ascend NPU defaults to HF32 Cube accumulation (~1e-3), so
    # use 2e-3 for fp32 lossless checks while exact mode stays bit-identical.
    atol = (
        5e-2 if dtype == torch.bfloat16 else (2e-2 if dtype == torch.float16 else 2e-3)
    )
    torch.testing.assert_close(opt_dec, ref_dec, atol=atol, rtol=2e-2)
    torch.testing.assert_close(opt_enc, ref_enc, atol=atol, rtol=2e-2)
    assert torch.equal(exact_dec, ref_dec)
    assert torch.equal(exact_enc, ref_enc)


@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="NVIDIA CUDA required",
)
@pytest.mark.parametrize("use_tiling", [False, True])
def test_cuda_encoder_and_tiled_fast_path_accuracy_and_exact_identity(
    use_tiling: bool,
) -> None:
    from sglang.multimodal_gen.runtime.models.vaes.qwen_image21_vae_cuda_opt import (
        maybe_optimize_qwen_image21_vae,
    )

    model = _tiny_qwen21_vae(device="cuda", dtype=torch.bfloat16, use_tiling=use_tiling)
    ref = copy.deepcopy(model).eval()
    keys_before = set(model.state_dict().keys())

    maybe_optimize_qwen_image21_vae(model)
    # Idempotency
    gate = model.encoder._sgl_gate
    maybe_optimize_qwen_image21_vae(model)
    assert model.encoder._sgl_gate is gate
    assert set(model.state_dict().keys()) == keys_before

    img = torch.randn(1, 4, 1, 80, 80, device="cuda", dtype=torch.bfloat16)
    z = torch.randn(1, 8, 1, 10, 10, device="cuda", dtype=torch.bfloat16)

    with torch.no_grad():
        ref_enc = ref.encode(img).mode()
        ref_dec = ref.decode(z)

        with use_vae_decode_quality(model, "lossless"):
            opt_enc = model.encode(img).mode()
            opt_dec = model.decode(z)

        with use_vae_decode_quality(model, "exact"):
            exact_enc = model.encode(img).mode()
            exact_dec = model.decode(z)

    # Encoder latents are unclamped (random-weight magnitudes can exceed ~10 in BF16,
    # where 1 ULP is ~0.0625 across channels_last vs NCHW cuDNN accumulation), so
    # verify high cosine similarity and bounded relative L2 error, while exact mode
    # must remain bit-for-bit identical.
    enc_cos = torch.nn.functional.cosine_similarity(
        opt_enc.float().flatten(), ref_enc.float().flatten(), dim=0
    ).item()
    enc_rel_l2 = (
        (opt_enc.float() - ref_enc.float()).norm()
        / ref_enc.float().norm().clamp_min(1e-6)
    ).item()
    assert enc_cos > 0.999, f"encoder cosine similarity too low: {enc_cos}"
    assert enc_rel_l2 < 3e-2, f"encoder relative L2 error too high: {enc_rel_l2}"
    torch.testing.assert_close(opt_dec, ref_dec, atol=5e-2, rtol=2e-2)
    assert torch.equal(exact_enc, ref_enc)
    assert torch.equal(exact_dec, ref_dec)
