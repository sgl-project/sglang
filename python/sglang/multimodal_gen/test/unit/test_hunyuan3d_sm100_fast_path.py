# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Hunyuan3D-2 SM100 fused ShapeVAE/DiT kernels and fast paths."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    hunyuan3d_add_bias_layernorm_dot1,
    hunyuan3d_add_layernorm,
    hunyuan3d_gelu_tanh_cat,
    hunyuan3d_grid_embed_layernorm,
    hunyuan3d_head_layernorm_64,
)
from sglang.multimodal_gen.configs.models.dits.hunyuan3d import Hunyuan3DDiTConfig
from sglang.multimodal_gen.runtime.managers.forward_context import (
    set_forward_context,
)
from sglang.multimodal_gen.runtime.models.dits.hunyuan3d import Hunyuan3D2DiT
from sglang.multimodal_gen.runtime.models.vaes.hunyuan3d_vae import (
    CrossAttentionDecoder,
    FourierEmbedder,
    MCSurfaceExtractor,
    VanillaVolumeDecoder,
    hunyuan3d_sm100_fast_path,
    is_hunyuan3d_sm100_fast_path_enabled,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for Hunyuan3D Triton tests"
)


def _ln_fp64(
    x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float
) -> torch.Tensor:
    xd = x.double()
    mean = xd.mean(dim=-1, keepdim=True)
    var = ((xd - mean) ** 2).mean(dim=-1, keepdim=True)
    return (xd - mean) * torch.rsqrt(var + eps) * w.double() + b.double()


def _rms(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.sqrt(torch.mean((a.double() - b.double()) ** 2)).item())


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_grid_embed_layernorm_matches_fp64_oracle(dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    gx, gy, gz, width = 9, 11, 13, 256
    ex = torch.randn((gx, width), device="cuda", dtype=dtype) * 0.5
    ey = torch.randn((gy, width), device="cuda", dtype=dtype) * 0.5
    ez = torch.randn((gz, width), device="cuda", dtype=dtype) * 0.5
    lw = torch.randn((width,), device="cuda", dtype=dtype)
    lb = torch.randn((width,), device="cuda", dtype=dtype)

    # Non-zero start_idx crossing both z and y boundaries, non-multiple of ROWS=16
    start_idx = 37
    count = 319
    x_out, ln_out = hunyuan3d_grid_embed_layernorm(
        ex,
        ey,
        ez,
        lw,
        lb,
        start_idx=start_idx,
        count=count,
        gy=gy,
        gz=gz,
        eps=1e-6,
    )

    idx = torch.arange(start_idx, start_idx + count, device="cuda")
    iz = idx % gz
    tmp = idx // gz
    iy = tmp % gy
    ix = tmp // gy

    x_ref_fp64 = ex.double()[ix] + ey.double()[iy] + ez.double()[iz]
    ln_ref_fp64 = _ln_fp64(x_ref_fp64, lw, lb, 1e-6)
    x_eager = ex[ix] + ey[iy] + ez[iz]
    ln_eager = F.layer_norm(x_eager, (width,), lw, lb, 1e-6)

    assert _rms(x_out.squeeze(0), x_ref_fp64) <= _rms(x_eager, x_ref_fp64) * 1.05 + 1e-6
    assert (
        _rms(ln_out.squeeze(0), ln_ref_fp64)
        <= _rms(ln_eager, ln_ref_fp64) * 1.05 + 1e-6
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_head_layernorm_64_matches_eager(dtype: torch.dtype) -> None:
    torch.manual_seed(1)
    q = torch.randn((1, 1029, 16, 64), device="cuda", dtype=dtype)
    w = torch.randn((64,), device="cuda", dtype=dtype)
    b = torch.randn((64,), device="cuda", dtype=dtype)

    ref_fp64 = _ln_fp64(q, w, b, 1e-6)
    eager = F.layer_norm(q, (64,), w, b, 1e-6)
    fused = hunyuan3d_head_layernorm_64(q.clone(), w, b, eps=1e-6)

    assert _rms(fused, ref_fp64) <= _rms(eager, ref_fp64) * 1.05 + 1e-6
    assert (fused.float() - eager.float()).abs().max().item() < 2e-2


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_add_layernorm_matches_fp64_oracle(dtype: torch.dtype) -> None:
    torch.manual_seed(2)
    rows, width = 517, 512
    x = torch.randn((rows, width), device="cuda", dtype=dtype)
    res = torch.randn((rows, width), device="cuda", dtype=dtype)
    lw = torch.randn((width,), device="cuda", dtype=dtype)
    lb = torch.randn((width,), device="cuda", dtype=dtype)

    sum_fp64 = x.double() + res.double()
    ln_fp64 = _ln_fp64(sum_fp64, lw, lb, 1e-6)
    sum_eager = x + res
    ln_eager = F.layer_norm(sum_eager, (width,), lw, lb, 1e-6)

    sum_out, ln_out = hunyuan3d_add_layernorm(x, res.clone(), lw, lb, eps=1e-6)
    assert torch.equal(sum_out, sum_eager)
    assert _rms(ln_out, ln_fp64) <= _rms(ln_eager, ln_fp64) * 1.05 + 1e-6


@pytest.mark.parametrize("has_biases", [True, False])
def test_add_bias_layernorm_dot1_matches_fp64_oracle(has_biases: bool) -> None:
    torch.manual_seed(3)
    rows, width = 333, 512
    res = torch.randn((rows, width), device="cuda", dtype=torch.float16)
    mlp = torch.randn((rows, width), device="cuda", dtype=torch.float16)
    mb = (
        torch.randn((width,), device="cuda", dtype=torch.float16)
        if has_biases
        else None
    )
    lw = torch.randn((width,), device="cuda", dtype=torch.float16)
    lb = torch.randn((width,), device="cuda", dtype=torch.float16)
    ow = torch.randn((width,), device="cuda", dtype=torch.float16)
    ob = torch.randn((1,), device="cuda", dtype=torch.float16) if has_biases else None

    s_fp64 = res.double() + mlp.double() + (mb.double() if mb is not None else 0.0)
    h_fp64 = _ln_fp64(s_fp64, lw, lb, 1e-5)
    dot_fp64 = (h_fp64 * ow.double()).sum(dim=-1) + (
        ob.double() if ob is not None else 0.0
    )

    s_eager = res + (mlp + mb if mb is not None else mlp)
    h_eager = F.layer_norm(s_eager, (width,), lw, lb, 1e-5)
    dot_eager = F.linear(h_eager, ow.unsqueeze(0), ob).squeeze(-1).float()

    dot_fused = hunyuan3d_add_bias_layernorm_dot1(
        res, mlp, mb, lw, lb, ow, ob, eps=1e-5
    )
    assert dot_fused.dtype == torch.float32
    assert _rms(dot_fused, dot_fp64) <= _rms(dot_eager, dot_fp64) * 1.05 + 1e-5


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gelu_tanh_cat_strided_matches_fp64_oracle(dtype: torch.dtype) -> None:
    torch.manual_seed(4)
    # Match _FluxSingleStreamBlock strided split layout
    lin1 = torch.randn((2, 137, 3 * 256 + 1024), device="cuda", dtype=dtype)
    _, mlp = torch.split(lin1, [3 * 256, 1024], dim=-1)
    assert not mlp.is_contiguous()
    attn = torch.randn((2, 137, 256), device="cuda", dtype=dtype)

    ref_fp64 = torch.cat(
        [attn.double(), F.gelu(mlp.double(), approximate="tanh")], dim=-1
    )
    eager = torch.cat([attn, F.gelu(mlp, approximate="tanh")], dim=-1)
    fused = hunyuan3d_gelu_tanh_cat(attn, mlp)

    assert fused.shape == eager.shape
    assert torch.equal(fused[..., :256], attn)
    assert _rms(fused, ref_fp64) <= _rms(eager, ref_fp64) * 1.05 + 1e-6


def test_vanilla_volume_decoder_sm100_fused_matches_eager() -> None:
    torch.manual_seed(5)
    embedder = FourierEmbedder(num_freqs=8, include_pi=False)
    geo_decoder = (
        CrossAttentionDecoder(
            fourier_embedder=embedder,
            out_channels=1,
            num_latents=64,
            mlp_expand_ratio=4,
            downsample_ratio=1,
            enable_ln_post=True,
            width=256,
            heads=4,
            qkv_bias=False,
            qk_norm=True,
            label_type="binary",
        )
        .cuda()
        .half()
        .eval()
    )
    latents = torch.randn((1, 64, 256), device="cuda", dtype=torch.float16)
    decoder = VanillaVolumeDecoder()

    with (
        torch.inference_mode(),
        set_forward_context(current_timestep=0, attn_metadata=None),
    ):
        with hunyuan3d_sm100_fast_path(False):
            ref = decoder(
                latents,
                geo_decoder,
                bounds=1.01,
                octree_resolution=24,
                num_chunks=2048,
                enable_pbar=False,
            )
            assert not is_hunyuan3d_sm100_fast_path_enabled()

        # Call fused helper directly so the test validates math on any CUDA SM
        x_1d = torch.linspace(-1.01, 1.01, 25, device="cuda", dtype=torch.float32)
        fused = decoder._call_sm100_fused(
            latents=latents,
            geo_decoder=geo_decoder,
            x_1d=x_1d,
            y_1d=x_1d,
            z_1d=x_1d,
            grid_size=[25, 25, 25],
            num_chunks=2048,
        )

    assert fused.shape == ref.shape
    assert fused.dtype == ref.dtype
    mse = float(((fused.float() - ref.float()) ** 2).mean().item())
    val_range = float((ref.float().max() - ref.float().min()).item())
    psnr = 10.0 * np.log10((val_range * val_range) / max(mse, 1e-12))
    assert psnr >= 55.0, f"Unexpectedly low VolumeDecoder PSNR: {psnr:.2f} dB"
    assert (fused.float() - ref.float()).abs().max().item() < 2e-2


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_mc_surface_extractor_tight_bbox_parity(sign: float) -> None:
    ext = MCSurfaceExtractor()
    g = torch.linspace(-1.0, 1.0, 49, device="cuda", dtype=torch.float32)
    x, y, z = torch.meshgrid(g, g, g, indexing="ij")
    vol = sign * (0.30 - (x * x + y * y + z * z))

    with hunyuan3d_sm100_fast_path(False):
        v_ref, f_ref = ext.run(vol, mc_level=0.0, bounds=1.01, octree_resolution=48)
    with hunyuan3d_sm100_fast_path(True):
        v_fast, f_fast = ext.run(vol, mc_level=0.0, bounds=1.01, octree_resolution=48)

    assert np.array_equal(f_ref, f_fast)
    assert float(np.max(np.abs(v_ref - v_fast))) < 1e-5


def test_hunyuan3d_dit_monolithic_cuda_graph_replay_and_cleanup() -> None:
    if torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("SM100+ monolithic DiT graph test")

    torch.manual_seed(6)
    import socket

    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        maybe_init_distributed_environment_and_model_parallel,
    )
    from sglang.multimodal_gen.runtime.layers.attention.backends.flash_attn import (
        set_fa_ver,
    )
    from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

    set_fa_ver(4)

    if not torch.distributed.is_initialized():
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        maybe_init_distributed_environment_and_model_parallel(
            1, 1, distributed_init_method=f"tcp://127.0.0.1:{port}"
        )

    cfg = Hunyuan3DDiTConfig()
    cfg.arch_config.in_channels = 16
    cfg.arch_config.context_in_dim = 64
    cfg.arch_config.hidden_size = 256
    cfg.arch_config.num_attention_heads = 4
    cfg.arch_config.num_layers = 1
    cfg.arch_config.num_single_layers = 1
    cfg.arch_config.axes_dim = [64]
    cfg.arch_config.mlp_ratio = 4.0

    dit = (
        Hunyuan3D2DiT(
            cfg, supported_attention_backends={AttentionBackendEnum.TORCH_SDPA}
        )
        .cuda()
        .half()
        .eval()
    )
    with torch.no_grad():
        for p in dit.parameters():
            if p.ndim >= 2:
                torch.nn.init.normal_(p, mean=0.0, std=0.02)
            else:
                torch.nn.init.zeros_(p)
    x1 = torch.randn((2, 32, 16), device="cuda", dtype=torch.float16)
    x2 = torch.randn((2, 32, 16), device="cuda", dtype=torch.float16)
    t1 = torch.tensor([0.5, 0.5], device="cuda", dtype=torch.float16)
    t2 = torch.tensor([0.2, 0.2], device="cuda", dtype=torch.float16)
    cond = torch.randn((2, 16, 64), device="cuda", dtype=torch.float16)
    guidance = torch.tensor([6.0, 6.0], device="cuda", dtype=torch.float16)

    with (
        torch.inference_mode(),
        set_forward_context(current_timestep=0, attn_metadata=None),
    ):
        with hunyuan3d_sm100_fast_path(False):
            out_exact_a = dit(x1, t1, {"main": cond}, guidance=guidance).clone()
            out_exact_b = dit(x1, t1, {"main": cond}, guidance=guidance).clone()
        assert torch.equal(out_exact_a, out_exact_b)
        assert len(dit._monolithic_graphs) == 0

        with hunyuan3d_sm100_fast_path(True):
            # Call 1: warmup, Call 2: capture, Call 3: replay
            y_warm = dit(x1, t1, {"main": cond}, guidance=guidance).clone()
            y_cap = dit(x1, t1, {"main": cond}, guidance=guidance).clone()
            y_rep1 = dit(x1, t1, {"main": cond}, guidance=guidance).clone()
            y_rep2 = dit(x2, t2, {"main": cond}, guidance=guidance).clone()

        assert len(dit._monolithic_graphs) == 1
        assert torch.equal(y_cap, y_rep1)
        assert (y_warm.float() - y_rep1.float()).abs().max().item() < 1e-3
        assert not torch.equal(y_rep1, y_rep2)

        dit.release_cuda_graphs()
        assert len(dit._monolithic_graphs) == 0
