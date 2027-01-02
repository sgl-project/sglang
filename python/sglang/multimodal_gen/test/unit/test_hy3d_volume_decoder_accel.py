# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Hunyuan3D-2 ShapeVAE CUDA volume decoder, MC bbox crop, and fast OBJ export."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.diffusion import (
    can_use_hy3d_grid_fourier,
    can_use_hy3d_head_layernorm,
    can_use_hy3d_layernorm,
    can_use_hy3d_res_layernorm,
    can_use_hy3d_res_ln_proj1,
    hy3d_export_obj_fast,
    hy3d_grid_fourier_embed,
    hy3d_head_layernorm,
    hy3d_layernorm,
    hy3d_res_layernorm,
    hy3d_res_ln_proj1,
)
from sglang.kernels.ops.diffusion.norm.hy3d_volume_decoder_jit import (
    SUPPORTED_CUDA_CAPABILITIES,
)
from sglang.multimodal_gen.runtime.models.vaes.hunyuan3d_vae import (
    CrossAttentionDecoder,
    FourierEmbedder,
    MCSurfaceExtractor,
)


def _require_supported_cuda_arch() -> None:
    cuda = current_arch().cuda
    if cuda is None or cuda.capability not in SUPPORTED_CUDA_CAPABILITIES:
        pytest.skip("Requires supported NVIDIA CUDA GPU")


def test_hy3d_grid_fourier_embed_matches_reference() -> None:
    _require_supported_cuda_arch()
    device = torch.device("cuda")
    fe = FourierEmbedder(num_freqs=8, include_input=True, include_pi=False).to(device)
    grid_size = (33, 33, 33)
    bbox_min = (-1.01, -1.01, -1.01)
    bbox_max = (1.01, 1.01, 1.01)
    step = tuple((bbox_max[i] - bbox_min[i]) / (grid_size[i] - 1) for i in range(3))

    xs = torch.from_numpy(
        np.linspace(bbox_min[0], bbox_max[0], grid_size[0], dtype=np.float32)
    ).to(device, dtype=torch.float16)
    ys = torch.from_numpy(
        np.linspace(bbox_min[1], bbox_max[1], grid_size[1], dtype=np.float32)
    ).to(device, dtype=torch.float16)
    zs = torch.from_numpy(
        np.linspace(bbox_min[2], bbox_max[2], grid_size[2], dtype=np.float32)
    ).to(device, dtype=torch.float16)
    xg, yg, zg = torch.meshgrid(xs, ys, zs, indexing="ij")
    xyz = torch.stack((xg, yg, zg), dim=-1).reshape(-1, 3)

    assert can_use_hy3d_grid_fourier(
        fe.frequencies, fe.num_freqs, fe.include_input, torch.float16, device
    )
    start, n_pts = 1000, 4096
    ref = fe(xyz[start : start + n_pts]).to(torch.float16)
    out = hy3d_grid_fourier_embed(
        fe.frequencies, start, n_pts, grid_size, bbox_min, step
    )
    assert torch.allclose(out, ref, atol=1e-3, rtol=1e-3)


def test_hy3d_layernorm_and_fused_epilogue_kernels() -> None:
    _require_supported_cuda_arch()
    device = torch.device("cuda")
    torch.manual_seed(0)
    rows = 2048

    # Head LayerNorm (D=64)
    ln64 = nn.LayerNorm(64, eps=1e-6).to(device=device, dtype=torch.float16)
    ln64.weight.data.normal_()
    ln64.bias.data.normal_()
    qh = torch.randn(rows, 16, 64, device=device, dtype=torch.float16)
    assert can_use_hy3d_head_layernorm(qh, ln64.weight, ln64.bias)
    ref_qh = ln64(qh)
    out_qh = hy3d_head_layernorm(qh, ln64.weight, ln64.bias, 1e-6)
    assert torch.allclose(out_qh, ref_qh, atol=5e-3, rtol=5e-3)

    # LayerNorm (W=1024)
    ln1024 = nn.LayerNorm(1024, eps=1e-6).to(device=device, dtype=torch.float16)
    ln1024.weight.data.normal_()
    ln1024.bias.data.normal_()
    x = torch.randn(rows, 1024, device=device, dtype=torch.float16)
    sub = torch.randn(rows, 1024, device=device, dtype=torch.float16)
    assert can_use_hy3d_layernorm(x, ln1024.weight, ln1024.bias)
    out_ln = hy3d_layernorm(x, ln1024.weight, ln1024.bias, 1e-6)
    assert torch.allclose(out_ln, ln1024(x), atol=5e-3, rtol=5e-3)

    # Residual + LayerNorm (W=1024)
    assert can_use_hy3d_res_layernorm(x, sub, ln1024.weight, ln1024.bias)
    res_out, norm_out = hy3d_res_layernorm(x, sub, ln1024.weight, ln1024.bias, 1e-6)
    ref_res = x + sub
    assert torch.equal(res_out, ref_res)
    assert torch.allclose(norm_out, ln1024(ref_res), atol=5e-3, rtol=5e-3)

    # Residual + LayerNorm + Proj(1024 -> 1) -> FP32
    proj = nn.Linear(1024, 1).to(device=device, dtype=torch.float16)
    proj.weight.data.normal_(0, 0.05)
    proj.bias.data.normal_()
    assert can_use_hy3d_res_ln_proj1(x, sub, proj.weight, ln1024.weight, ln1024.bias)
    out_f32 = torch.empty(rows, device=device, dtype=torch.float32)
    hy3d_res_ln_proj1(
        x,
        sub,
        proj.weight,
        proj.bias.item(),
        out_f32,
        ln_weight=ln1024.weight,
        ln_bias=ln1024.bias,
        eps=1e-6,
    )
    ref_f32 = proj(ln1024(ref_res)).squeeze(-1).float()
    assert torch.allclose(out_f32, ref_f32, atol=5e-3, rtol=5e-3)


def test_hy3d_cross_attention_decoder_fast_volume_grid() -> None:
    _require_supported_cuda_arch()
    device = torch.device("cuda")
    torch.manual_seed(2)
    fe = FourierEmbedder(num_freqs=8, include_input=True, include_pi=False)
    decoder = CrossAttentionDecoder(
        num_latents=128,
        out_channels=1,
        fourier_embedder=fe,
        width=1024,
        heads=16,
        mlp_expand_ratio=4,
        downsample_ratio=1,
        enable_ln_post=True,
        qkv_bias=False,
        qk_norm=True,
    ).to(device=device, dtype=torch.float16)
    decoder.eval()

    latents = torch.randn(1, 128, 1024, device=device, dtype=torch.float16)
    assert decoder._can_use_fast_volume_decode(latents)

    gs = [17, 17, 17]
    bmin = np.array([-1.01, -1.01, -1.01], dtype=np.float32)
    bmax = np.array([1.01, 1.01, 1.01], dtype=np.float32)

    with torch.no_grad():
        xs = torch.from_numpy(
            np.linspace(bmin[0], bmax[0], gs[0], dtype=np.float32)
        ).to(device, dtype=torch.float16)
        ys = torch.from_numpy(
            np.linspace(bmin[1], bmax[1], gs[1], dtype=np.float32)
        ).to(device, dtype=torch.float16)
        zs = torch.from_numpy(
            np.linspace(bmin[2], bmax[2], gs[2], dtype=np.float32)
        ).to(device, dtype=torch.float16)
        xg, yg, zg = torch.meshgrid(xs, ys, zs, indexing="ij")
        xyz = torch.stack((xg, yg, zg), dim=-1).reshape(1, -1, 3)
        ref = decoder(queries=xyz, latents=latents).view(1, *gs).float()
        fast = decoder.forward_fast_volume_grid(
            latents, gs, bmin, bmax, num_chunks=2048
        )

    assert torch.allclose(fast, ref, atol=1e-2, rtol=1e-2)
    assert (fast - ref).pow(2).mean().sqrt().item() < 2e-3


def test_mc_surface_extractor_active_bbox_crop_exact() -> None:
    _require_supported_cuda_arch()
    from skimage import measure

    device = torch.device("cuda")
    coords = torch.linspace(-1.0, 1.0, 65, device=device)
    sx, sy, sz = torch.meshgrid(coords, coords, coords, indexing="ij")
    sphere = 0.45 - torch.sqrt(sx * sx + sy * sy + sz * sz)

    mc = MCSurfaceExtractor()
    v_full, f_full, _, _ = measure.marching_cubes(
        sphere.cpu().numpy(), 0.0, method="lewiner"
    )
    grid_size, bbox_min, bbox_size = mc._compute_box_stat(1.01, 64)
    v_full = v_full / grid_size * bbox_size + bbox_min

    v_crop, f_crop = mc.run(sphere, mc_level=0.0, bounds=1.01, octree_resolution=64)
    assert np.allclose(v_full, v_crop, atol=1e-6, rtol=0.0)
    assert np.array_equal(f_full, f_crop)


def test_fast_obj_export_matches_trimesh(tmp_path) -> None:
    _require_supported_cuda_arch()
    import trimesh

    rng = np.random.default_rng(7)
    verts = rng.uniform(-1.0, 1.0, size=(512, 3)).astype(np.float32)
    faces = rng.integers(0, 512, size=(1024, 3), dtype=np.int64)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)

    ref_path = str(tmp_path / "ref.obj")
    fast_path = str(tmp_path / "fast.obj")
    mesh.export(ref_path)
    hy3d_export_obj_fast(torch.from_numpy(verts), torch.from_numpy(faces), fast_path)

    m_ref = trimesh.load(ref_path, process=False)
    m_fast = trimesh.load(fast_path, process=False)
    assert np.array_equal(m_ref.vertices, m_fast.vertices)
    assert np.array_equal(m_ref.faces, m_fast.faces)
