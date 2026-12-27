# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import numpy as np
import pytest
import torch
import trimesh
from PIL import Image

from sglang.kernels.ops.diffusion import qemDecimate
from sglang.multimodal_gen.runtime.geometry import mesh as mesh_utils


def test_qem_decimate_cpp_closed_sphere_watertight_and_accurate():
    sphere = trimesh.creation.icosphere(subdivisions=5, radius=1.0)
    verts, faces = qemDecimate(sphere.vertices, sphere.faces, target_faces=3000)
    assert verts.dtype == np.float64
    assert faces.dtype == np.int64
    assert faces.shape[1] == 3
    assert 2500 < len(faces) <= 3000

    decimated = trimesh.Trimesh(vertices=verts, faces=faces)
    assert decimated.is_watertight
    radii = np.linalg.norm(decimated.vertices, axis=1)
    assert np.abs(radii - 1.0).max() < 0.02
    assert abs(decimated.area - sphere.area) / sphere.area < 0.01


def test_qem_decimate_cpp_preserves_open_boundary():
    sphere = trimesh.creation.icosphere(subdivisions=5)
    half = trimesh.Trimesh(
        sphere.vertices, sphere.faces[sphere.triangles_center[:, 2] > 0]
    )
    verts, faces = qemDecimate(half.vertices, half.faces, target_faces=2000)
    decimated = trimesh.Trimesh(vertices=verts, faces=faces)
    assert len(decimated.faces) <= 2000

    def boundary_count(m):
        return (np.bincount(m.edges_unique_inverse) == 1).sum()

    assert boundary_count(decimated) == boundary_count(half)


def test_qem_decimate_already_below_target_returns_copy():
    sphere = trimesh.creation.icosphere(subdivisions=2)
    verts, faces = mesh_utils._qem_decimate(
        sphere.vertices, sphere.faces, target_faces=1000
    )
    for result, original in ((verts, sphere.vertices), (faces, sphere.faces)):
        np.testing.assert_array_equal(result, original)
        assert not np.shares_memory(result, original)


def test_compute_vertex_normals_matches_trimesh():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sphere = trimesh.creation.icosphere(subdivisions=3)
    renderer = mesh_utils.MeshRender(
        default_resolution=64, texture_size=64, device=device
    )
    renderer.load_mesh(sphere)

    world_mesh = trimesh.Trimesh(
        vertices=renderer.vtx_pos[:, :3].cpu().numpy(),
        faces=renderer.pos_idx.cpu().numpy(),
        process=False,
    )
    expected = trimesh.geometry.mean_vertex_normals(
        vertex_count=len(world_mesh.vertices),
        faces=world_mesh.faces,
        face_normals=world_mesh.face_normals,
    )
    normals = renderer._get_abs_vertex_normals()
    np.testing.assert_allclose(normals.cpu().numpy(), expected, atol=1e-5, rtol=1e-5)
    assert renderer._get_abs_vertex_normals() is normals


def _textured_renderer(device, size, subdivisions=3):
    sphere = trimesh.creation.icosphere(subdivisions=subdivisions)
    uv = np.clip((sphere.vertices[:, :2] + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)
    sphere.visual = trimesh.visual.TextureVisuals(
        uv=uv, material=trimesh.visual.material.SimpleMaterial()
    )
    renderer = mesh_utils.MeshRender(
        default_resolution=size, texture_size=size, device=device
    )
    renderer.load_mesh(sphere)
    return renderer


def test_set_texture_and_save_mesh_fast_path_exact():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    renderer = _textured_renderer(device, 64, subdivisions=2)

    rng = np.random.default_rng(7)
    tex_u8 = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    tex_gpu = torch.from_numpy(tex_u8).to(device=device, dtype=torch.float32) / 255.0

    renderer.set_texture(tex_gpu)
    saved = renderer.save_mesh()
    out_u8 = np.asarray(saved.visual.material.image)
    np.testing.assert_array_equal(out_u8, tex_u8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_render_normal_and_position_multiview_matches_separate():
    renderer = _textured_renderer("cuda", 128)
    elevs, azims = [0, 20], [0, 90]

    n_sep = renderer.render_normal_multiview(elevs, azims, use_abs_coor=True)
    p_sep = renderer.render_position_multiview(elevs, azims)
    n_fused, p_fused = renderer.render_normal_and_position_multiview(
        elevs, azims, use_abs_coor=True
    )

    for separate, fused in ((n_sep, n_fused), (p_sep, p_fused)):
        assert len(separate) == len(fused) == len(elevs)
        for expected, actual in zip(separate, fused, strict=True):
            np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_back_project_fused_matches_with_and_without_boundary():
    renderer = _textured_renderer("cuda", 128)
    rng = np.random.default_rng(12)
    view = Image.fromarray(rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8))

    tex_b, cos_b, bnd_b = renderer.back_project(view, 0.0, 0.0, return_boundary=True)
    tex_nb, cos_nb, bnd_nb = renderer.back_project(
        view, 0.0, 0.0, return_boundary=False
    )
    assert bnd_b is not None
    assert bnd_nb is None
    torch.testing.assert_close(tex_nb, tex_b, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(cos_nb, cos_b, atol=1e-6, rtol=1e-6)
