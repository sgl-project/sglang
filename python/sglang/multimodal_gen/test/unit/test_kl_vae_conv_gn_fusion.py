# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import copy
from contextlib import contextmanager

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.diffusion import conv_bias_epilogue
from sglang.kernels.ops.diffusion.norm.group_norm_silu_twopass_triton import (
    can_use_conv_bias_epilogue_gn_stats,
    can_use_group_norm_silu_4d,
    can_use_group_norm_silu_rows,
    conv_bias_epilogue_gn_stats,
    group_norm_silu_4d,
    group_norm_silu_rows,
)
from sglang.multimodal_gen.runtime.models.vaes import flux2_vae_cuda_opt as vae_opt
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    _VAE_FAST_PATH_GATES,
    use_vae_decode_quality,
)

requires_nvidia_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="Requires NVIDIA CUDA GPU",
)

requires_sm100_cuda = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or not current_arch().is_sm_at_least(10),
    reason="Requires NVIDIA SM100+ CUDA GPU",
)


@requires_nvidia_cuda
@pytest.mark.parametrize(
    "shape,num_groups,dtype",
    [
        ((1, 128, 37, 53), 32, torch.bfloat16),
        ((2, 256, 32, 32), 32, torch.bfloat16),
        ((1, 96, 65, 49), 32, torch.float32),
        ((1, 192, 32, 32), 32, torch.float32),
        ((1, 384, 17, 23), 32, torch.float32),
        ((1, 96, 32, 32), 32, torch.float16),
    ],
)
@pytest.mark.parametrize("apply_silu", [True, False])
@torch.no_grad()
def test_twopass_gn_non_pow2_and_pow2_parity(
    shape: tuple[int, int, int, int],
    num_groups: int,
    dtype: torch.dtype,
    apply_silu: bool,
) -> None:
    torch.manual_seed(7)
    n, c, h, w = shape
    x = torch.randn(shape, device="cuda", dtype=dtype).to(
        memory_format=torch.channels_last
    )
    weight = torch.randn(c, device="cuda", dtype=dtype)
    bias = torch.randn(c, device="cuda", dtype=dtype)
    assert can_use_group_norm_silu_4d(x, weight, bias, num_groups)

    y = group_norm_silu_4d(x, weight, bias, num_groups, 1e-6, apply_silu=apply_silu)
    assert y.is_contiguous(memory_format=torch.channels_last)

    ref = F.group_norm(x.float(), num_groups, weight.float(), bias.float(), 1e-6)
    if apply_silu:
        ref = F.silu(ref)
    ref = ref.to(dtype)

    atol = 1e-4 if dtype == torch.float32 else 2e-2
    rtol = 1e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(y, ref, atol=atol, rtol=rtol)

    # Also test 3D rows entry point (used by mid_block attention with C=384).
    x3 = x.permute(0, 2, 3, 1).reshape(n, h * w, c).contiguous()
    assert can_use_group_norm_silu_rows(x3, weight, bias, num_groups)
    y3 = group_norm_silu_rows(x3, weight, bias, num_groups, 1e-6, apply_silu=apply_silu)
    assert torch.equal(y3, y.permute(0, 2, 3, 1).reshape(n, h * w, c))


@requires_nvidia_cuda
@pytest.mark.parametrize(
    "shape,num_groups,dtype",
    [
        ((1, 128, 37, 53), 32, torch.bfloat16),
        ((2, 256, 33, 29), 32, torch.bfloat16),
        ((1, 96, 65, 49), 32, torch.float32),
        ((1, 384, 19, 25), 32, torch.float32),
        ((1, 128, 32, 32), 32, torch.float16),
    ],
)
@pytest.mark.parametrize("inplace", [False, True])
@torch.no_grad()
def test_gn_fused_conv_bias_bit_exact(
    shape: tuple[int, int, int, int],
    num_groups: int,
    dtype: torch.dtype,
    inplace: bool,
) -> None:
    torch.manual_seed(11)
    _, c, _, _ = shape
    x = torch.randn(shape, device="cuda", dtype=dtype).to(
        memory_format=torch.channels_last
    )
    conv_bias = torch.randn(c, device="cuda", dtype=dtype)
    weight = torch.randn(c, device="cuda", dtype=dtype)
    bias = torch.randn(c, device="cuda", dtype=dtype)

    ref_x = conv_bias_epilogue(x.clone(), conv_bias, None, inplace=True)
    ref_y = group_norm_silu_4d(ref_x, weight, bias, num_groups, 1e-6, apply_silu=True)

    x_in = x.clone()
    out = group_norm_silu_4d(
        x_in,
        weight,
        bias,
        num_groups,
        1e-6,
        apply_silu=True,
        conv_bias=conv_bias,
        inplace=inplace,
    )
    if inplace:
        assert out is x_in
    if dtype == torch.float32:
        torch.testing.assert_close(out, ref_y, atol=1e-5, rtol=1e-5)
    else:
        assert torch.equal(out, ref_y)


@requires_nvidia_cuda
@pytest.mark.parametrize(
    "shape,num_groups,dtype",
    [
        ((1, 128, 37, 53), 32, torch.bfloat16),
        ((2, 256, 33, 29), 32, torch.bfloat16),
        ((1, 96, 65, 49), 32, torch.float32),
        ((1, 384, 19, 25), 32, torch.float32),
        ((1, 128, 32, 32), 32, torch.float16),
    ],
)
@pytest.mark.parametrize(
    "has_res,has_res_bias",
    [(False, False), (True, False), (True, True)],
)
@torch.no_grad()
def test_conv_bias_epilogue_gn_stats_bit_exact(
    shape: tuple[int, int, int, int],
    num_groups: int,
    dtype: torch.dtype,
    has_res: bool,
    has_res_bias: bool,
) -> None:
    torch.manual_seed(17)
    _, c, _, _ = shape
    x = torch.randn(shape, device="cuda", dtype=dtype).to(
        memory_format=torch.channels_last
    )
    res = (
        torch.randn(shape, device="cuda", dtype=dtype).to(
            memory_format=torch.channels_last
        )
        if has_res
        else None
    )
    bias = torch.randn(c, device="cuda", dtype=dtype)
    res_bias = torch.randn(c, device="cuda", dtype=dtype) if has_res_bias else None
    weight = torch.randn(c, device="cuda", dtype=dtype)
    gn_bias = torch.randn(c, device="cuda", dtype=dtype)

    assert can_use_conv_bias_epilogue_gn_stats(x, bias, res, res_bias)

    ref_res = (
        conv_bias_epilogue(res.clone(), res_bias, None, inplace=True)
        if (res is not None and res_bias is not None)
        else res
    )
    ref_out = conv_bias_epilogue(x.clone(), bias, ref_res, inplace=True)
    ref_y = group_norm_silu_4d(
        ref_out, weight, gn_bias, num_groups, 1e-6, apply_silu=True
    )

    out, stats = conv_bias_epilogue_gn_stats(
        x.clone(), bias, res, res_bias=res_bias, inplace=True
    )
    assert torch.equal(out, ref_out)
    y = group_norm_silu_4d(
        out,
        weight,
        gn_bias,
        num_groups,
        1e-6,
        apply_silu=True,
        precomputed_stats=stats,
    )
    assert torch.equal(y, ref_y)


def _build_mini_kl_vae(
    device: torch.device,
    *,
    dtype: torch.dtype = torch.bfloat16,
    block_out_channels: tuple[int, ...] = (64, 128),
) -> nn.Module:
    from diffusers.models.autoencoders.vae import Decoder

    class _MiniKL(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.decoder = Decoder(
                in_channels=16,
                out_channels=3,
                up_block_types=("UpDecoderBlock2D",) * len(block_out_channels),
                block_out_channels=block_out_channels,
                layers_per_block=2,
                norm_num_groups=32,
                act_fn="silu",
            )

        def decode(self, z: torch.Tensor) -> torch.Tensor:
            return self.decoder(z)

    torch.manual_seed(123)
    with torch.device(device):
        torch.set_default_dtype(dtype)
        vae = _MiniKL().eval()
        torch.set_default_dtype(torch.float32)
    for p in vae.parameters():
        p.data.normal_(0.0, 0.05)
    return vae


@contextmanager
def _count_fusions():
    counts = {"gn_stats_emit": 0, "gn_stats_pop_hit": 0, "gn_cb_fused": 0}
    orig_emit = vae_opt.conv_bias_epilogue_gn_stats
    orig_pop = vae_opt.VaeFastPathGate.pop_gn_stats
    orig_fwb = vae_opt.FusedGroupNormSiLU.forward_with_conv_bias

    def wrap_emit(*args, **kwargs):
        counts["gn_stats_emit"] += 1
        return orig_emit(*args, **kwargs)

    def wrap_pop(self, tensor):
        res = orig_pop(self, tensor)
        if res is not None:
            counts["gn_stats_pop_hit"] += 1
        return res

    def wrap_fwb(self, x, conv_bias, *, inplace=False):
        counts["gn_cb_fused"] += 1
        return orig_fwb(self, x, conv_bias, inplace=inplace)

    vae_opt.conv_bias_epilogue_gn_stats = wrap_emit
    vae_opt.VaeFastPathGate.pop_gn_stats = wrap_pop
    vae_opt.FusedGroupNormSiLU.forward_with_conv_bias = wrap_fwb
    try:
        yield counts
    finally:
        vae_opt.conv_bias_epilogue_gn_stats = orig_emit
        vae_opt.VaeFastPathGate.pop_gn_stats = orig_pop
        vae_opt.FusedGroupNormSiLU.forward_with_conv_bias = orig_fwb


@requires_sm100_cuda
@pytest.mark.parametrize(
    "dtype,channels",
    [
        (torch.bfloat16, (64, 128)),
        (torch.float32, (96, 192)),
    ],
)
def test_kl_vae_decoder_fusion_activations_and_inference_mode(
    dtype: torch.dtype,
    channels: tuple[int, ...],
) -> None:
    device = torch.device("cuda")
    vae_ref = _build_mini_kl_vae(device, dtype=dtype, block_out_channels=channels)
    vae_fast = copy.deepcopy(vae_ref)
    vae_base = copy.deepcopy(vae_ref)
    vae_opt._install_decoder_fast_paths(vae_base, "MiniBase", vectorize_conv_bias=False)
    vae_opt._install_decoder_fast_paths(vae_fast, "MiniFast", vectorize_conv_bias=True)
    gate = _VAE_FAST_PATH_GATES[vae_fast]

    z = torch.randn(1, 16, 16, 16, device=device, dtype=dtype)

    # Test under BOTH torch.no_grad() and torch.inference_mode() (which disables _version).
    for ctx_fn in (torch.no_grad, torch.inference_mode):
        with ctx_fn():
            exact_ref = vae_ref.decode(z)
            with use_vae_decode_quality(vae_fast, "exact"):
                exact_out = vae_fast.decode(z)
            assert torch.equal(exact_out, exact_ref)

            with use_vae_decode_quality(vae_base, "lossless"):
                base_out = vae_base.decode(z)
            with (
                _count_fusions() as counts,
                use_vae_decode_quality(vae_fast, "lossless"),
            ):
                fast_out = vae_fast.decode(z)

            assert gate._gn_stats is None
            # 2 mid resnets + 2 * (layers_per_block + 1) up resnets = 8
            assert counts["gn_cb_fused"] == 8
            assert counts["gn_stats_emit"] == 7
            assert counts["gn_stats_pop_hit"] == 7
            if dtype == torch.float32:
                torch.testing.assert_close(fast_out, base_out, atol=1e-4, rtol=1e-4)
            else:
                assert torch.equal(fast_out, base_out)


@requires_sm100_cuda
def test_kl_vae_gn_stats_invalidated_by_hook_and_inplace_mutation() -> None:
    device = torch.device("cuda")
    vae = _build_mini_kl_vae(device, dtype=torch.bfloat16, block_out_channels=(64, 128))
    vae_clean = copy.deepcopy(vae)
    vae_opt._install_decoder_fast_paths(vae, "MiniHook", vectorize_conv_bias=True)
    vae_opt._install_decoder_fast_paths(
        vae_clean, "MiniClean", vectorize_conv_bias=False
    )

    z = torch.randn(1, 16, 16, 16, device=device, dtype=torch.bfloat16)

    # Attach an in-place forward hook on up_blocks[0].resnets[0] to mutate output;
    # stats emission must be disabled for that emitter even under inference_mode!
    def _inplace_scale_hook(_mod, _inp, out):
        out.mul_(0.5)
        return out

    h1 = vae.decoder.up_blocks[0].resnets[0].register_forward_hook(_inplace_scale_hook)
    h2 = (
        vae_clean.decoder.up_blocks[0]
        .resnets[0]
        .register_forward_hook(_inplace_scale_hook)
    )
    try:
        for ctx_fn in (torch.no_grad, torch.inference_mode):
            with ctx_fn():
                with use_vae_decode_quality(vae_clean, "lossless"):
                    expected = vae_clean.decode(z)
                with use_vae_decode_quality(vae, "lossless"):
                    actual = vae.decode(z)
                assert torch.equal(actual, expected)
    finally:
        h1.remove()
        h2.remove()

    # Also verify gate._version invalidation directly under no_grad.
    gate = _VAE_FAST_PATH_GATES[vae]
    with torch.no_grad():
        t = torch.randn(1, 64, 8, 8, device=device, dtype=torch.bfloat16)
        gate.set_gn_stats(t, ("dummy",))
        t.mul_(2.0)
        assert gate.pop_gn_stats(t) is None
