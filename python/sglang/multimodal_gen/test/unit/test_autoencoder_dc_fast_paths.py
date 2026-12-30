# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the AutoencoderDC CUDA decoder fast paths."""

from __future__ import annotations

import copy
import math

import pytest
import torch
from diffusers import AutoencoderDC as DiffusersAutoencoderDC

from sglang.multimodal_gen.configs.models.vaes.sana import SanaVAEConfig
from sglang.multimodal_gen.runtime.models.vaes.autoencoder_dc import AutoencoderDC
from sglang.multimodal_gen.runtime.models.vaes.autoencoder_dc_cuda_opt import (
    _HAS_TRITON,
    maybe_optimize_autoencoder_dc,
)
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    use_vae_decode_quality,
    vae_fast_path_state,
)

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and _HAS_TRITON),
    reason="CUDA and Triton are required for AutoencoderDC CUDA fast-path tests",
)


def _make_tiny_dc_wrapper(
    *,
    latent_channels: int = 8,
    block_out_channels: tuple[int, ...] = (16, 32, 64),
    layers_per_block: tuple[int, ...] = (1, 1, 1),
    block_types: tuple[str, ...] = ("ResBlock", "ResBlock", "EfficientViTBlock"),
    qkv_multiscales: tuple[tuple[int, ...], ...] = ((), (), (5,)),
    attention_head_dim: int = 16,
    in_shortcut: bool = True,
    upsample_block_type: str = "interpolate",
    dtype: torch.dtype = torch.float32,
) -> tuple[AutoencoderDC, DiffusersAutoencoderDC]:
    torch.manual_seed(42)
    config = SanaVAEConfig()
    for key, value in dict(
        in_channels=3,
        latent_channels=latent_channels,
        attention_head_dim=attention_head_dim,
        encoder_block_types=block_types,
        decoder_block_types=block_types,
        encoder_block_out_channels=block_out_channels,
        decoder_block_out_channels=block_out_channels,
        encoder_layers_per_block=layers_per_block,
        decoder_layers_per_block=layers_per_block,
        encoder_qkv_multiscales=qkv_multiscales,
        decoder_qkv_multiscales=qkv_multiscales,
        decoder_norm_types="rms_norm",
        decoder_act_fns="silu",
        upsample_block_type=upsample_block_type,
        decoder_in_shortcut=in_shortcut,
        decoder_conv_act_fn="relu",
    ).items():
        setattr(config.arch_config, key, value)

    wrapper = AutoencoderDC(config)
    wrapper._ensure_inner_model()
    wrapper._inner_model = wrapper._inner_model.to(device="cuda", dtype=dtype).eval()
    ref = copy.deepcopy(wrapper._inner_model).eval()
    return wrapper, ref


def _psnr_db(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = ((a.float() - b.float()) ** 2).mean().item()
    return 10.0 * math.log10(4.0 / max(mse, 1e-12))


def test_passthrough_and_idempotency() -> None:
    plain = torch.nn.Linear(4, 4).cuda()
    assert maybe_optimize_autoencoder_dc(plain) is plain

    bare = AutoencoderDC()
    assert maybe_optimize_autoencoder_dc(bare) is bare
    assert bare._inner_model is None

    wrapper, _ = _make_tiny_dc_wrapper()
    wrapper._spatial_parallel_decode_enabled = True
    assert maybe_optimize_autoencoder_dc(wrapper) is wrapper
    assert getattr(wrapper._inner_model.decoder, "_sgl_gate", None) is None

    wrapper._spatial_parallel_decode_enabled = False
    maybe_optimize_autoencoder_dc(wrapper)
    gate1 = wrapper._inner_model.decoder._sgl_gate
    assert gate1 is not None
    maybe_optimize_autoencoder_dc(wrapper)
    assert wrapper._inner_model.decoder._sgl_gate is gate1


def test_lazy_load_weights_triggers_install() -> None:
    wrapper, ref = _make_tiny_dc_wrapper()
    state = {k: v.clone() for k, v in ref.state_dict().items()}

    lazy = AutoencoderDC(wrapper._config)
    lazy.load_weights(state.items())
    assert lazy._inner_model is None
    maybe_optimize_autoencoder_dc(lazy)
    assert lazy._inner_model is not None
    assert getattr(lazy._inner_model.decoder, "_sgl_gate", None) is not None


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_decoder_fast_path_accuracy_and_exact_bit_identity(
    batch_size: int, dtype: torch.dtype
) -> None:
    wrapper, ref = _make_tiny_dc_wrapper(dtype=dtype)
    # State dict must remain identical (no persistent extra buffers)
    keys_before = set(wrapper.state_dict().keys())
    maybe_optimize_autoencoder_dc(wrapper)
    assert set(wrapper.state_dict().keys()) == keys_before

    z = torch.randn(batch_size, 8, 8, 8, device="cuda", dtype=dtype) * 0.25

    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.no_grad():
            expected = ref.decode(z).sample

            with use_vae_decode_quality(wrapper, "lossless"):
                assert vae_fast_path_state(wrapper) == (True, False)
                out_lossless = wrapper.decode(z).sample

            with use_vae_decode_quality(wrapper, "high"):
                assert vae_fast_path_state(wrapper) == (True, True)
                out_high = wrapper.decode(z).sample

            # Switching back to quality="exact" must restore NCHW and match bit-for-bit!
            with use_vae_decode_quality(wrapper, "exact"):
                assert vae_fast_path_state(wrapper) == (False, False)
                out_exact = wrapper.decode(z).sample

        assert out_lossless.is_contiguous()
        assert out_lossless.shape == expected.shape
        assert out_lossless.dtype == expected.dtype
        assert torch.equal(out_exact, expected), (
            f"quality='exact' diverged from reference (max={(out_exact - expected).abs().max().item()})"
        )

        if dtype == torch.float32:
            tol = 5e-4
            min_psnr = 75.0
        elif dtype == torch.bfloat16:
            tol = 5e-2
            min_psnr = 45.0
        else:
            tol = 2e-2
            min_psnr = 55.0
        assert (out_lossless - expected).abs().max().item() < tol
        assert _psnr_db(out_lossless, expected) >= min_psnr
        assert (out_high - expected).abs().max().item() < tol
        assert _psnr_db(out_high, expected) >= min_psnr
    finally:
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32


def test_non_power_of_two_channels_small_head_dim_and_dc_up_conv_out() -> None:
    # Non-power-of-2 channels (24, 48), head_dim=4 (PyTorch linear-attn fallback),
    # layers_per_block[0]=0 (conv_out is DCUpBlock2d with shortcut=False),
    # in_shortcut=False, and multiple multiscale kernels (3, 5).
    wrapper, ref = _make_tiny_dc_wrapper(
        latent_channels=12,
        block_out_channels=(24, 24, 48),
        layers_per_block=(0, 1, 1),
        block_types=("ResBlock", "ResBlock", "EfficientViTBlock"),
        qkv_multiscales=((), (), (3, 5)),
        attention_head_dim=4,
        in_shortcut=False,
        dtype=torch.float32,
    )
    maybe_optimize_autoencoder_dc(wrapper)
    z = torch.randn(1, 12, 8, 8, device="cuda", dtype=torch.float32) * 0.25

    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.no_grad():
            expected = ref.decode(z).sample
            with use_vae_decode_quality(wrapper, "lossless"):
                actual = wrapper.decode(z).sample
        assert actual.is_contiguous()
        assert (actual - expected).abs().max().item() < 5e-4
    finally:
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32


def test_weight_reload_invalidates_folds_and_hooks_fire() -> None:
    wrapper, ref = _make_tiny_dc_wrapper(dtype=torch.float32)
    maybe_optimize_autoencoder_dc(wrapper)
    z = torch.randn(1, 8, 8, 8, device="cuda", dtype=torch.float32) * 0.25

    # Warm up folded buffers
    with torch.no_grad(), use_vae_decode_quality(wrapper, "lossless"):
        out1 = wrapper.decode(z).sample

    # Reload scaled weights -> folded buffers must refresh
    new_state = {k: v * 0.5 for k, v in ref.state_dict().items()}
    wrapper.load_state_dict(new_state)
    ref.load_state_dict(new_state)

    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.no_grad():
            expected = ref.decode(z).sample
            with use_vae_decode_quality(wrapper, "lossless"):
                out2 = wrapper.decode(z).sample
        assert not torch.allclose(out1, out2)
        assert (out2 - expected).abs().max().item() < 5e-4

        # Forward hooks on inner ops must still fire
        fired: list[str] = []
        dec = wrapper._inner_model.decoder
        h1 = dec.up_blocks[0][1].conv1.register_forward_hook(
            lambda _m, _i, _o: fired.append("res_conv1")
        )
        h2 = dec.up_blocks[2][0].attn.to_q.register_forward_hook(
            lambda _m, _i, _o: fired.append("attn_to_q")
        )
        try:
            with torch.no_grad(), use_vae_decode_quality(wrapper, "lossless"):
                out_hook = wrapper.decode(z).sample
            assert "res_conv1" in fired
            assert "attn_to_q" in fired
            assert (out_hook - expected).abs().max().item() < 5e-4
        finally:
            h1.remove()
            h2.remove()
    finally:
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32


def test_tiled_decode_with_fast_paths() -> None:
    wrapper, ref = _make_tiny_dc_wrapper(dtype=torch.float32)
    maybe_optimize_autoencoder_dc(wrapper)
    wrapper.enable_tiling(
        tile_sample_min_height=32,
        tile_sample_min_width=32,
        tile_sample_stride_height=24,
        tile_sample_stride_width=24,
    )
    ref.enable_tiling(
        tile_sample_min_height=32,
        tile_sample_min_width=32,
        tile_sample_stride_height=24,
        tile_sample_stride_width=24,
    )
    z = torch.randn(1, 8, 12, 12, device="cuda", dtype=torch.float32) * 0.25

    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.no_grad():
            expected = ref.decode(z).sample
            with use_vae_decode_quality(wrapper, "lossless"):
                actual = wrapper.decode(z).sample
        assert (actual - expected).abs().max().item() < 5e-4
    finally:
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32


def test_triton_kernels_int64_offsets_above_int32_max() -> None:
    """Regression test: 4K+ tensors (>2^31 elements) must not overflow int32 offsets."""
    from diffusers.models.normalization import RMSNorm as DiffusersRMSNorm

    from sglang.multimodal_gen.runtime.models.vaes.autoencoder_dc_cuda_opt import (
        _dc_in_bias_shortcut_inplace_kernel,
        _dc_up_bias_shortcut_inplace_kernel,
        _fused_nhwc_bias_silu_inplace,
        _fused_nhwc_rmsnorm,
    )

    total_mem_gib = torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).total_memory / (1024**3)
    if total_mem_gib < 12.0:
        pytest.skip(
            f"Requires >=12 GiB VRAM for >2^31-element tensor test ({total_mem_gib:.1f} GiB)"
        )

    # 1 * 128 * 4096 * 4112 = 2,155,872,256 > 2^31 - 1 (~4.02 GiB in bf16)
    b, c, h, w = 1, 128, 4096, 4112
    assert b * c * h * w > (1 << 31) - 1

    with torch.no_grad():
        # 1. _fused_nhwc_bias_silu_inplace (allocate directly in channels_last to halve peak VRAM)
        x = torch.empty(
            (b, c, h, w),
            device="cuda",
            dtype=torch.bfloat16,
            memory_format=torch.channels_last,
        ).fill_(0.5)
        bias = torch.full((c,), 0.25, device="cuda", dtype=torch.bfloat16)
        y = _fused_nhwc_bias_silu_inplace(x, bias)
        torch.cuda.synchronize()
        expected_silu = torch.nn.functional.silu(
            torch.tensor(0.75, device="cuda", dtype=torch.float32)
        ).to(torch.bfloat16)
        assert torch.allclose(y[0, :, 0, 0], expected_silu.expand(c), atol=1e-2, rtol=0)
        assert torch.allclose(
            y[0, :, -1, -1], expected_silu.expand(c), atol=1e-2, rtol=0
        )

        # 2. _fused_nhwc_rmsnorm (in-place on the same >2^31 buffer)
        x.fill_(2.0)
        norm = DiffusersRMSNorm(c, eps=1e-5, elementwise_affine=True, bias=True).to(
            device="cuda", dtype=torch.bfloat16
        )
        norm.weight.fill_(1.5)
        norm.bias.fill_(0.25)
        y = _fused_nhwc_rmsnorm(x, norm, inplace=True)
        torch.cuda.synchronize()
        expected_norm = torch.tensor(1.75, device="cuda", dtype=torch.bfloat16)
        assert torch.allclose(y[0, :, 0, 0], expected_norm.expand(c), atol=1e-2, rtol=0)
        assert torch.allclose(
            y[0, :, -1, -1], expected_norm.expand(c), atol=1e-2, rtol=0
        )

        # 3. _dc_in_bias_shortcut_inplace_kernel (reuses the same >2^31 NHWC buffer)
        x.fill_(1.0)
        x_nhwc = x.permute(0, 2, 3, 1)
        z_nhwc = torch.full((b, h, w, 32), 2.0, device="cuda", dtype=torch.bfloat16)
        _dc_in_bias_shortcut_inplace_kernel[(b * h * w,)](
            x_nhwc,
            z_nhwc,
            bias,
            C_OUT=c,
            BLOCK_C=128,
            C_IN=32,
            REPEATS=4,
            HAS_BIAS=True,
            HAS_SHORTCUT=True,
            num_warps=4,
        )
        torch.cuda.synchronize()
        expected_in = torch.tensor(3.25, device="cuda", dtype=torch.bfloat16)
        assert torch.allclose(x_nhwc[0, 0, 0], expected_in.expand(c), atol=1e-2, rtol=0)
        assert torch.allclose(
            x_nhwc[0, -1, -1], expected_in.expand(c), atol=1e-2, rtol=0
        )
        del x, y, x_nhwc, z_nhwc, bias, norm
        torch.cuda.empty_cache()

        # 4. _dc_up_bias_shortcut_inplace_kernel (output 4096x4112x128 > 2^31)
        h_in, w_in, c_in, c_out = h // 2, w // 2, 256, c
        out_nhwc = torch.ones((b, h, w, c_out), device="cuda", dtype=torch.bfloat16)
        h_nhwc = torch.full(
            (b, h_in, w_in, c_in), 2.0, device="cuda", dtype=torch.bfloat16
        )
        bias_up = torch.full((c_out,), 0.5, device="cuda", dtype=torch.bfloat16)
        _dc_up_bias_shortcut_inplace_kernel[(b * h_in * w_in,)](
            out_nhwc,
            h_nhwc,
            bias_up,
            h_in,
            w_in,
            C_OUT=c_out,
            BLOCK_C=128,
            C_IN=c_in,
            REPEATS=2,
            HAS_BIAS=True,
            HAS_SHORTCUT=True,
            num_warps=4,
        )
        torch.cuda.synchronize()
        expected_up = torch.tensor(3.5, device="cuda", dtype=torch.bfloat16)
        assert torch.allclose(
            out_nhwc[0, 0, 0], expected_up.expand(c_out), atol=1e-2, rtol=0
        )
        assert torch.allclose(
            out_nhwc[0, -1, -1], expected_up.expand(c_out), atol=1e-2, rtol=0
        )
        del out_nhwc, h_nhwc, bias_up
        torch.cuda.empty_cache()
