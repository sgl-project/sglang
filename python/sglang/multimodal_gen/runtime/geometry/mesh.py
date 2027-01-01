# SPDX-License-Identifier: Apache-2.0
"""Mesh processing, projection and rasterization shared by 3D pipelines."""

from __future__ import annotations

import math
from typing import Any, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from PIL import Image

from sglang.kernels.ops.diffusion import meshVerticeInpaint, qemDecimate
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


def transform_pos(
    mtx: Union[np.ndarray, torch.Tensor],
    pos: torch.Tensor,
    keepdim: bool = False,
) -> torch.Tensor:
    """Transform positions by a matrix."""
    t_mtx = torch.from_numpy(mtx).to(pos.device) if isinstance(mtx, np.ndarray) else mtx

    if pos.shape[-1] == 3:
        posw = torch.cat([pos, torch.ones([pos.shape[0], 1]).to(pos.device)], axis=1)
    else:
        posw = pos

    if keepdim:
        return torch.matmul(posw, t_mtx.t())[...]
    else:
        return torch.matmul(posw, t_mtx.t())[None, ...]


def get_mv_matrix(
    elev: float,
    azim: float,
    camera_distance: float,
    center: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute model-view matrix from camera parameters."""
    elev = -elev
    azim += 90

    elev_rad = math.radians(elev)
    azim_rad = math.radians(azim)

    camera_position = np.array(
        [
            camera_distance * math.cos(elev_rad) * math.cos(azim_rad),
            camera_distance * math.cos(elev_rad) * math.sin(azim_rad),
            camera_distance * math.sin(elev_rad),
        ]
    )

    if center is None:
        center = np.array([0, 0, 0])
    else:
        center = np.array(center)

    lookat = center - camera_position
    lookat = lookat / np.linalg.norm(lookat)

    up = np.array([0, 0, 1.0])
    right = np.cross(lookat, up)
    right = right / np.linalg.norm(right)
    up = np.cross(right, lookat)
    up = up / np.linalg.norm(up)

    c2w = np.concatenate(
        [np.stack([right, up, -lookat], axis=-1), camera_position[:, None]], axis=-1
    )

    w2c = np.zeros((4, 4))
    w2c[:3, :3] = np.transpose(c2w[:3, :3], (1, 0))
    w2c[:3, 3:] = -np.matmul(np.transpose(c2w[:3, :3], (1, 0)), c2w[:3, 3:])
    w2c[3, 3] = 1.0

    return w2c.astype(np.float32)


def get_orthographic_projection_matrix(
    left: float = -1,
    right: float = 1,
    bottom: float = -1,
    top: float = 1,
    near: float = 0,
    far: float = 2,
) -> np.ndarray:
    """Compute orthographic projection matrix."""
    ortho_matrix = np.eye(4, dtype=np.float32)
    ortho_matrix[0, 0] = 2 / (right - left)
    ortho_matrix[1, 1] = 2 / (top - bottom)
    ortho_matrix[2, 2] = -2 / (far - near)
    ortho_matrix[0, 3] = -(right + left) / (right - left)
    ortho_matrix[1, 3] = -(top + bottom) / (top - bottom)
    ortho_matrix[2, 3] = -(far + near) / (far - near)
    return ortho_matrix


def get_perspective_projection_matrix(
    fovy: float,
    aspect_wh: float,
    near: float,
    far: float,
) -> np.ndarray:
    """Compute perspective projection matrix."""
    fovy_rad = math.radians(fovy)
    return np.array(
        [
            [1.0 / (math.tan(fovy_rad / 2.0) * aspect_wh), 0, 0, 0],
            [0, 1.0 / math.tan(fovy_rad / 2.0), 0, 0],
            [0, 0, -(far + near) / (far - near), -2.0 * far * near / (far - near)],
            [0, 0, -1, 0],
        ]
    ).astype(np.float32)


def export_to_trimesh(mesh_output: Any) -> Any:
    """Convert mesh output to trimesh format."""
    if isinstance(mesh_output, list):
        outputs = []
        for mesh in mesh_output:
            if mesh is None:
                outputs.append(None)
            else:
                # Reverse face winding
                mesh.mesh_f = mesh.mesh_f[:, ::-1]
                mesh_obj = trimesh.Trimesh(mesh.mesh_v, mesh.mesh_f)
                outputs.append(mesh_obj)
        return outputs
    else:
        mesh_output.mesh_f = mesh_output.mesh_f[:, ::-1]
        return trimesh.Trimesh(mesh_output.mesh_v, mesh_output.mesh_f)


# Hunyuan3D-2.1's use_remesh decimates to this many faces before UV unwrapping.
REMESH_TARGET_FACES = 40000


def _qem_vertex_quadrics(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Sum of the plane quadrics of the faces around each vertex, (V, 4, 4)."""
    p0 = v[f[:, 0]]
    n = np.cross(v[f[:, 1]] - p0, v[f[:, 2]] - p0)
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-20)[:, None]
    plane = np.concatenate([n, -(n * p0).sum(1, keepdims=True)], axis=1)
    idx = f.T.ravel()
    q = np.empty((len(v), 4, 4), dtype=np.float64)
    for i in range(4):
        for j in range(i, 4):
            weights = np.tile(plane[:, i] * plane[:, j], 3)
            total = np.bincount(idx, weights=weights, minlength=len(v))
            q[:, i, j] = total
            q[:, j, i] = total
    return q


def _qem_collapse_targets(
    q: np.ndarray, va: np.ndarray, vb: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Optimal position and quadric error for collapsing each edge (va, vb)."""
    mid = (va + vb) / 2
    x = mid.copy()
    a = q[:, :3, :3]
    solvable = np.abs(np.linalg.det(a)) > 1e-12
    if solvable.any():
        x[solvable] = np.linalg.solve(a[solvable], -q[solvable, :3, 3:])[:, :, 0]
        # an optimum far from the edge is unstable; use the midpoint instead
        far = np.linalg.norm(x - mid, axis=1) > 2 * np.linalg.norm(vb - va, axis=1)
        x[far] = mid[far]
    xh = np.concatenate([x, np.ones((len(x), 1))], axis=1)
    return x, np.maximum(np.einsum("ni,nij,nj->n", xh, q, xh), 0)


def _qem_decimate(
    vertices: np.ndarray, faces: np.ndarray, target_faces: int, max_rounds: int = 100
) -> Tuple[np.ndarray, np.ndarray]:
    """Quadric-error edge-collapse decimation, vectorized in numpy.

    Each round collapses a set of edges at once: an edge is taken if it is the
    cheapest edge of both its endpoints, so no two collapses share a vertex. The
    cheapest such edges are taken up to the remaining face budget, skipping any
    collapse that would flip a triangle. Boundary edges and vertices are kept.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if len(f) <= target_faces:
        return v.copy(), f.copy()
    try:
        return qemDecimate(v, f, int(target_faces), int(max_rounds))
    except (ImportError, OSError, RuntimeError) as exc:
        logger.debug("Falling back to NumPy _qem_decimate: %s", exc)
    v = v.copy()
    f = f.copy()
    for _ in range(max_rounds):
        if len(f) <= target_faces:
            break
        nv = len(v)
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        key, count = np.unique(e[:, 0] * nv + e[:, 1], return_counts=True)
        e = np.stack([key // nv, key % nv], axis=1)
        on_boundary = np.zeros(nv, dtype=bool)
        on_boundary[e[count == 1].ravel()] = True
        e = e[(count == 2) & ~on_boundary[e[:, 0]] & ~on_boundary[e[:, 1]]]
        q = _qem_vertex_quadrics(v, f)
        x, cost = _qem_collapse_targets(q[e[:, 0]] + q[e[:, 1]], v[e[:, 0]], v[e[:, 1]])
        normals = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        budget = max(1, (len(f) - target_faces) // 2)  # a collapse removes ~2 faces

        def collapse(idx):
            new_v, remap = v.copy(), np.arange(nv)
            new_v[e[idx, 0]] = x[idx]
            remap[e[idx, 1]] = e[idx, 0]
            new_f = remap[f]
            live = (
                (new_f[:, 0] != new_f[:, 1])
                & (new_f[:, 1] != new_f[:, 2])
                & (new_f[:, 0] != new_f[:, 2])
            )
            new_normals = np.cross(
                new_v[new_f[:, 1]] - new_v[new_f[:, 0]],
                new_v[new_f[:, 2]] - new_v[new_f[:, 0]],
            )
            flipped = live & ((normals * new_normals).sum(1) <= 0)
            owner = np.full(nv, -1)
            owner[e[idx, 0]] = owner[e[idx, 1]] = np.arange(len(idx))
            bad = np.unique(owner[f[flipped]].ravel())
            return new_v, new_f[live], bad[bad >= 0]

        blocked = np.zeros(len(e), dtype=bool)
        idx, bad = np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        for _ in range(8):
            c = np.where(blocked, np.inf, cost)
            best = np.full(nv, np.inf)
            np.minimum.at(best, e[:, 0], c)
            np.minimum.at(best, e[:, 1], c)
            idx = np.flatnonzero(
                np.isfinite(c) & (c == best[e[:, 0]]) & (c == best[e[:, 1]])
            )
            idx = idx[np.argsort(cost[idx])[:budget]]
            if len(idx) == 0:
                break
            new_v, new_f, bad = collapse(idx)
            if len(bad) == 0:
                break
            blocked[idx[bad]] = True
        for _ in range(8):
            if len(idx) == 0 or len(bad) == 0:
                break
            idx = np.delete(idx, bad)
            if len(idx):
                new_v, new_f, bad = collapse(idx)
        if len(idx) == 0 or len(bad):
            break
        # collapses can leave two faces on the same vertices; keep one
        _, first = np.unique(np.sort(new_f, axis=1), axis=0, return_index=True)
        v, f = new_v, new_f[np.sort(first)]
    used = np.unique(f)
    remap = np.full(len(v), -1)
    remap[used] = np.arange(len(used))
    return v[used], remap[f]


def mesh_simplify(mesh: Any, target_faces: int = REMESH_TARGET_FACES) -> Any:
    """Decimate mesh to at most target_faces faces (Hunyuan3D-2.1 remesh)."""
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    if len(mesh.faces) <= target_faces:
        return mesh
    vertices, faces = _qem_decimate(mesh.vertices, mesh.faces, target_faces)
    return trimesh.Trimesh(vertices=vertices, faces=faces)


def mesh_uv_wrap(mesh: Any) -> Any:
    """Apply UV unwrapping to mesh. In-place like native Hunyuan3D-2 for same layout."""
    try:
        import xatlas
    except ImportError:
        logger.warning("xatlas not available, skipping UV unwrap")
        return mesh

    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)

    if len(mesh.faces) > 500000000:
        raise ValueError(
            "The mesh has more than 500,000,000 faces, which is not supported."
        )

    vmapping, indices, uvs = xatlas.parametrize(mesh.vertices, mesh.faces)

    mesh.vertices = mesh.vertices[vmapping]
    mesh.faces = indices
    if not hasattr(mesh.visual, "uv"):
        mesh.visual = trimesh.visual.TextureVisuals(
            uv=uvs, material=trimesh.visual.material.SimpleMaterial()
        )
    else:
        mesh.visual.uv = uvs

    return mesh


def stride_from_shape(shape: Tuple[int, ...]) -> List[int]:
    """Compute stride from shape for scatter operations."""
    stride = [1]
    for x in reversed(shape[1:]):
        stride.append(stride[-1] * x)
    return list(reversed(stride))


def scatter_add_nd_with_count(
    input: torch.Tensor,
    count: torch.Tensor,
    indices: torch.Tensor,
    values: torch.Tensor,
    weights: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Scatter add with counting for texture baking."""
    D = indices.shape[-1]
    C = input.shape[-1]
    size = input.shape[:-1]
    stride = stride_from_shape(size)

    assert len(size) == D

    input = input.view(-1, C)
    count = count.view(-1, 1)

    flatten_indices = (
        indices * torch.tensor(stride, dtype=torch.long, device=indices.device)
    ).sum(-1)

    if weights is None:
        weights = torch.ones_like(values[..., :1])

    input.scatter_add_(0, flatten_indices.unsqueeze(1).repeat(1, C), values)
    count.scatter_add_(0, flatten_indices.unsqueeze(1), weights)

    return input.view(*size, C), count.view(*size, 1)


def linear_grid_put_2d(
    H: int,
    W: int,
    coords: torch.Tensor,
    values: torch.Tensor,
    return_count: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Put values into a 2D grid using linear interpolation."""
    C = values.shape[-1]

    indices = coords * torch.tensor(
        [H - 1, W - 1], dtype=torch.float32, device=coords.device
    )
    indices_00 = indices.floor().long()
    indices_00[:, 0].clamp_(0, H - 2)
    indices_00[:, 1].clamp_(0, W - 2)
    indices_01 = indices_00 + torch.tensor(
        [0, 1], dtype=torch.long, device=indices.device
    )
    indices_10 = indices_00 + torch.tensor(
        [1, 0], dtype=torch.long, device=indices.device
    )
    indices_11 = indices_00 + torch.tensor(
        [1, 1], dtype=torch.long, device=indices.device
    )

    h = indices[..., 0] - indices_00[..., 0].float()
    w = indices[..., 1] - indices_00[..., 1].float()
    w_00 = (1 - h) * (1 - w)
    w_01 = (1 - h) * w
    w_10 = h * (1 - w)
    w_11 = h * w

    result = torch.zeros(H, W, C, device=values.device, dtype=values.dtype)
    count = torch.zeros(H, W, 1, device=values.device, dtype=values.dtype)
    weights = torch.ones_like(values[..., :1])

    result, count = scatter_add_nd_with_count(
        result,
        count,
        indices_00,
        values * w_00.unsqueeze(1),
        weights * w_00.unsqueeze(1),
    )
    result, count = scatter_add_nd_with_count(
        result,
        count,
        indices_01,
        values * w_01.unsqueeze(1),
        weights * w_01.unsqueeze(1),
    )
    result, count = scatter_add_nd_with_count(
        result,
        count,
        indices_10,
        values * w_10.unsqueeze(1),
        weights * w_10.unsqueeze(1),
    )
    result, count = scatter_add_nd_with_count(
        result,
        count,
        indices_11,
        values * w_11.unsqueeze(1),
        weights * w_11.unsqueeze(1),
    )

    if return_count:
        return result, count

    mask = count.squeeze(-1) > 0
    result[mask] = result[mask] / count[mask].repeat(1, C)

    return result


class MeshRender:
    """Mesh renderer using CUDA rasterization for texture generation."""

    def __init__(
        self,
        camera_distance: float = 1.45,
        camera_type: str = "orth",
        default_resolution: int = 1024,
        texture_size: int = 1024,
        bake_mode: str = "linear",
        device: str = "cuda",
    ):
        """Initialize the mesh renderer."""
        self.device = device

        self.set_default_render_resolution(default_resolution)
        self.set_default_texture_resolution(texture_size)

        self.camera_distance = camera_distance
        self.bake_angle_thres = 75
        self.bake_unreliable_kernel_size = int(
            (2 / 512) * max(self.default_resolution[0], self.default_resolution[1])
        )

        # Set up camera projection matrix
        if camera_type == "orth":
            self.ortho_scale = 1.2
            self.camera_proj_mat = get_orthographic_projection_matrix(
                left=-self.ortho_scale * 0.5,
                right=self.ortho_scale * 0.5,
                bottom=-self.ortho_scale * 0.5,
                top=self.ortho_scale * 0.5,
                near=0.1,
                far=100,
            )
        elif camera_type == "perspective":
            self.camera_proj_mat = get_perspective_projection_matrix(
                49.13,
                self.default_resolution[1] / self.default_resolution[0],
                0.01,
                100.0,
            )
        else:
            raise ValueError(f"Unknown camera type: {camera_type}")

        # Mesh data
        self.vtx_pos = None
        self.pos_idx = None
        self.vtx_uv = None
        self.uv_idx = None
        self.tex = None
        self.mesh_copy = None
        self.scale_factor = 1.0

    def set_default_render_resolution(
        self, default_resolution: Union[int, Tuple[int, int]]
    ):
        """Set default rendering resolution."""
        if isinstance(default_resolution, int):
            default_resolution = (default_resolution, default_resolution)
        self.default_resolution = default_resolution

    def set_default_texture_resolution(self, texture_size: Union[int, Tuple[int, int]]):
        """Set default texture resolution."""
        if isinstance(texture_size, int):
            texture_size = (texture_size, texture_size)
        self.texture_size = texture_size

    def _rasterize(
        self,
        pos_clip: torch.Tensor,
        tri: torch.Tensor,
        resolution: Tuple[int, int],
    ) -> torch.Tensor:
        """Rasterize using CUDA rasterizer."""
        from sglang.kernels.ops.diffusion import rasterize

        if pos_clip.dim() == 2:
            pos_clip = pos_clip.unsqueeze(0)

        findices, barycentric = rasterize(pos_clip, tri, resolution)
        rast_out = torch.cat((barycentric, findices.unsqueeze(-1).float()), dim=-1)
        rast_out = rast_out.unsqueeze(0)
        return rast_out

    def _interpolate(
        self,
        attr: torch.Tensor,
        rast_out: torch.Tensor,
        tri: torch.Tensor,
    ) -> torch.Tensor:
        """Interpolate vertex attributes."""
        from sglang.kernels.ops.diffusion import interpolate

        barycentric = rast_out[0, ..., :-1]
        findices = rast_out[0, ..., -1].int()

        if attr.dim() == 2:
            attr = attr.unsqueeze(0)

        result = interpolate(attr, findices, barycentric, tri)
        return result

    def load_mesh(
        self,
        mesh: Union[trimesh.Trimesh, trimesh.Scene],
        scale_factor: float = 1.15,
        auto_center: bool = True,
    ):
        """Load a mesh for rendering."""
        if isinstance(mesh, trimesh.Scene):
            mesh = mesh.dump(concatenate=True)

        self.mesh_copy = mesh.copy()

        vtx_pos = mesh.vertices.astype(np.float32)
        pos_idx = mesh.faces.astype(np.int32)

        # Get UV coordinates if available
        if hasattr(mesh.visual, "uv") and mesh.visual.uv is not None:
            vtx_uv = mesh.visual.uv.astype(np.float32)
            uv_idx = pos_idx.copy()
        else:
            vtx_uv = None
            uv_idx = None

        self.vtx_pos = torch.from_numpy(vtx_pos).to(self.device).float()
        self.pos_idx = torch.from_numpy(pos_idx).to(self.device).to(torch.int32)

        if vtx_uv is not None and uv_idx is not None:
            self.vtx_uv = torch.from_numpy(vtx_uv).to(self.device).float()
            self.uv_idx = torch.from_numpy(uv_idx).to(self.device).to(torch.int32)
        else:
            self.vtx_uv = None
            self.uv_idx = None

        # Coordinate transformation (Y-up to Z-up)
        self.vtx_pos[:, [0, 1]] = -self.vtx_pos[:, [0, 1]]
        self.vtx_pos[:, [1, 2]] = self.vtx_pos[:, [2, 1]]
        if self.vtx_uv is not None:
            self.vtx_uv[:, 1] = 1.0 - self.vtx_uv[:, 1]

        if auto_center:
            max_bb = (self.vtx_pos - 0).max(0)[0]
            min_bb = (self.vtx_pos - 0).min(0)[0]
            center = (max_bb + min_bb) / 2
            scale = torch.norm(self.vtx_pos - center, dim=1).max() * 2.0
            self.vtx_pos = (self.vtx_pos - center) * (scale_factor / float(scale))
            self.scale_factor = scale_factor
        self._cached_abs_vertex_normals = None

    def _compute_vertex_normals(self, pos: torch.Tensor) -> torch.Tensor:
        """Compute unit vertex normals on GPU by averaging incident face normals."""
        pos_idx_long = self.pos_idx[:, :3].long()
        tri_pos = pos[pos_idx_long]
        face_normals = F.normalize(
            torch.cross(
                tri_pos[:, 1, :] - tri_pos[:, 0, :],
                tri_pos[:, 2, :] - tri_pos[:, 0, :],
                dim=-1,
            ),
            dim=-1,
        )
        vtx_normals = torch.zeros(
            (pos.shape[0], 3), dtype=face_normals.dtype, device=face_normals.device
        )
        vtx_normals.index_add_(0, pos_idx_long[:, 0], face_normals)
        vtx_normals.index_add_(0, pos_idx_long[:, 1], face_normals)
        vtx_normals.index_add_(0, pos_idx_long[:, 2], face_normals)
        return F.normalize(vtx_normals, dim=-1).contiguous()

    def _get_abs_vertex_normals(self) -> torch.Tensor:
        if self._cached_abs_vertex_normals is None:
            self._cached_abs_vertex_normals = self._compute_vertex_normals(
                self.vtx_pos[:, :3]
            )
        return self._cached_abs_vertex_normals

    def save_mesh(self) -> trimesh.Trimesh:
        """Save mesh with current texture, reusing the original mesh object."""
        if self.tex is None:
            width, height = self.texture_size
            texture_u8 = np.full((height, width, 3), 255, dtype=np.uint8)
        else:
            texture_u8 = (
                (self.tex * 255.0).clamp_(0.0, 255.0).to(torch.uint8).cpu().numpy()
            )
        texture_img = Image.fromarray(texture_u8)

        material = trimesh.visual.material.SimpleMaterial(
            image=texture_img, diffuse=(255, 255, 255)
        )
        self.mesh_copy.visual = trimesh.visual.TextureVisuals(
            uv=self.mesh_copy.visual.uv, image=texture_img, material=material
        )
        return self.mesh_copy

    def get_mesh(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Get mesh data with inverse coordinate transformation."""
        vtx_pos = self.vtx_pos.cpu().numpy().copy()
        pos_idx = self.pos_idx.cpu().numpy()

        # Inverse coordinate transformation
        vtx_pos[:, [1, 2]] = vtx_pos[:, [2, 1]]
        vtx_pos[:, [0, 1]] = -vtx_pos[:, [0, 1]]

        if self.vtx_uv is not None:
            vtx_uv = self.vtx_uv.cpu().numpy().copy()
            vtx_uv[:, 1] = 1.0 - vtx_uv[:, 1]
            uv_idx = self.uv_idx.cpu().numpy()
        else:
            vtx_uv = None
            uv_idx = None

        return vtx_pos, pos_idx, vtx_uv, uv_idx

    def set_texture(self, tex: Union[np.ndarray, torch.Tensor, Image.Image]):
        """Set texture for the mesh."""
        target_w, target_h = self.texture_size
        if (
            isinstance(tex, torch.Tensor)
            and tex.ndim == 3
            and tex.shape[0] == target_h
            and tex.shape[1] == target_w
            and tex.shape[2] == 3
        ):
            t = tex.to(device=self.device, dtype=torch.float32)
            if float(t.max()) > 1.0:
                t = t * (1.0 / 255.0)
            self.tex = t.contiguous()
            return
        if isinstance(tex, np.ndarray):
            if tex.max() <= 1.0:
                tex = (tex * 255).astype(np.uint8)
            tex = Image.fromarray(tex.astype(np.uint8))
        elif isinstance(tex, torch.Tensor):
            tex_np = tex.cpu().numpy()
            if tex_np.max() <= 1.0:
                tex_np = (tex_np * 255).astype(np.uint8)
            tex = Image.fromarray(tex_np.astype(np.uint8))

        if tex.size != self.texture_size:
            tex = tex.resize(self.texture_size)
        if tex.mode != "RGB":
            tex = tex.convert("RGB")
        self.tex = (
            torch.from_numpy(np.asarray(tex, dtype=np.uint8).copy())
            .to(device=self.device, dtype=torch.float32)
            .mul_(1.0 / 255.0)
        )

    def get_texture(self) -> np.ndarray:
        """Get current texture as numpy array."""
        if self.tex is None:
            width, height = self.texture_size
            return np.ones((height, width, 3), dtype=np.float32)
        return self.tex.cpu().numpy()

    def _get_pos_from_mvp(
        self,
        elev: float,
        azim: float,
        camera_distance: Optional[float] = None,
        center: Optional[np.ndarray] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get camera-space and clip-space positions."""
        proj = self.camera_proj_mat
        r_mv = get_mv_matrix(
            elev=elev,
            azim=azim,
            camera_distance=(
                self.camera_distance if camera_distance is None else camera_distance
            ),
            center=center,
        )

        pos_camera = transform_pos(r_mv, self.vtx_pos, keepdim=True)
        pos_clip = transform_pos(proj, pos_camera)

        return pos_camera, pos_clip

    def render_normal(
        self,
        elev: float,
        azim: float,
        camera_distance: Optional[float] = None,
        center: Optional[np.ndarray] = None,
        resolution: Optional[Tuple[int, int]] = None,
        bg_color: List[float] = [1, 1, 1],
        use_abs_coor: bool = False,
        normalize_rgb: bool = True,
        return_type: str = "th",
    ) -> Union[torch.Tensor, np.ndarray, Image.Image]:
        """Render normal map from a viewpoint."""
        pos_camera, pos_clip = self._get_pos_from_mvp(
            elev, azim, camera_distance, center
        )

        if resolution is None:
            resolution = self.default_resolution
        if isinstance(resolution, (int, float)):
            resolution = (int(resolution), int(resolution))

        rast_out = self._rasterize(pos_clip, self.pos_idx, resolution)

        # Compute vertex normals on GPU (cached for world-space abs coordinates)
        if use_abs_coor:
            vertex_normals = self._get_abs_vertex_normals()
        else:
            pos_camera_3d = pos_camera[:, :3] / pos_camera[:, 3:4]
            vertex_normals = self._compute_vertex_normals(pos_camera_3d)

        # Interpolate normals
        normal = self._interpolate(vertex_normals[None, ...], rast_out, self.pos_idx)

        # Apply visibility mask
        visible_mask = torch.clamp(rast_out[..., -1:], 0, 1)
        bg_tensor = torch.tensor(bg_color, dtype=torch.float32, device=self.device)
        normal = normal * visible_mask + bg_tensor * (1 - visible_mask)

        if normalize_rgb:
            normal = (normal + 1) * 0.5

        image = normal[0, ...]

        if return_type == "np":
            image = image.cpu().numpy()
        elif return_type == "pl":
            image = Image.fromarray((image * 255.0).to(torch.uint8).cpu().numpy())

        return image

    def render_position(
        self,
        elev: float,
        azim: float,
        camera_distance: Optional[float] = None,
        center: Optional[np.ndarray] = None,
        resolution: Optional[Tuple[int, int]] = None,
        bg_color: List[float] = [1, 1, 1],
        return_type: str = "th",
    ) -> Union[torch.Tensor, np.ndarray, Image.Image]:
        """Render position map from a viewpoint."""
        pos_camera, pos_clip = self._get_pos_from_mvp(
            elev, azim, camera_distance, center
        )

        if resolution is None:
            resolution = self.default_resolution
        if isinstance(resolution, (int, float)):
            resolution = (int(resolution), int(resolution))

        rast_out = self._rasterize(pos_clip, self.pos_idx, resolution)

        # Position colors (normalized vertex positions)
        tex_position = 0.5 - self.vtx_pos[:, :3] / self.scale_factor
        tex_position = tex_position.contiguous()

        # Interpolate positions
        position = self._interpolate(tex_position[None, ...], rast_out, self.pos_idx)

        # Apply visibility mask
        visible_mask = torch.clamp(rast_out[..., -1:], 0, 1)
        bg_tensor = torch.tensor(bg_color, dtype=torch.float32, device=self.device)
        position = position * visible_mask + bg_tensor * (1 - visible_mask)

        image = position[0, ...]

        if return_type == "np":
            image = image.cpu().numpy()
        elif return_type == "pl":
            image = Image.fromarray((image * 255.0).to(torch.uint8).cpu().numpy())

        return image

    def render_normal_multiview(
        self,
        camera_elevs: List[float],
        camera_azims: List[float],
        use_abs_coor: bool = True,
    ) -> List[Image.Image]:
        """Render normal maps from multiple viewpoints."""
        normal_maps = []
        for elev, azim in zip(camera_elevs, camera_azims):
            normal_map = self.render_normal(
                elev, azim, use_abs_coor=use_abs_coor, return_type="pl"
            )
            normal_maps.append(normal_map)
        return normal_maps

    def render_position_multiview(
        self,
        camera_elevs: List[float],
        camera_azims: List[float],
    ) -> List[Image.Image]:
        """Render position maps from multiple viewpoints."""
        position_maps = []
        for elev, azim in zip(camera_elevs, camera_azims):
            position_map = self.render_position(elev, azim, return_type="pl")
            position_maps.append(position_map)
        return position_maps

    def render_normal_and_position_multiview(
        self,
        camera_elevs: List[float],
        camera_azims: List[float],
        use_abs_coor: bool = True,
        bg_color: List[float] = [1, 1, 1],
    ) -> Tuple[List[Image.Image], List[Image.Image]]:
        """Render normal and position maps from multiple viewpoints sharing one raster pass."""
        resolution = self.default_resolution
        bg_tensor = torch.tensor(bg_color, dtype=torch.float32, device=self.device)
        abs_vertex_normals = (
            self._get_abs_vertex_normals()[None, ...] if use_abs_coor else None
        )
        tex_position = (0.5 - self.vtx_pos[:, :3] / self.scale_factor).contiguous()[
            None, ...
        ]
        normal_maps: List[Image.Image] = []
        position_maps: List[Image.Image] = []
        for elev, azim in zip(camera_elevs, camera_azims):
            pos_camera, pos_clip = self._get_pos_from_mvp(elev, azim)
            rast_out = self._rasterize(pos_clip, self.pos_idx, resolution)
            visible_mask = torch.clamp(rast_out[..., -1:], 0, 1)

            if abs_vertex_normals is not None:
                vtx_normals = abs_vertex_normals
            else:
                pos_camera_3d = pos_camera[:, :3] / pos_camera[:, 3:4]
                vtx_normals = self._compute_vertex_normals(pos_camera_3d)[None, ...]

            normal = self._interpolate(vtx_normals, rast_out, self.pos_idx)
            normal = (
                normal * visible_mask + bg_tensor * (1.0 - visible_mask) + 1.0
            ) * 0.5
            normal_u8 = (normal[0] * 255.0).to(torch.uint8).cpu().numpy()
            normal_maps.append(Image.fromarray(normal_u8))

            position = self._interpolate(tex_position, rast_out, self.pos_idx)
            position = position * visible_mask + bg_tensor * (1.0 - visible_mask)
            pos_u8 = (position[0] * 255.0).to(torch.uint8).cpu().numpy()
            position_maps.append(Image.fromarray(pos_u8))
        return normal_maps, position_maps

    def _render_sketch_from_depth(self, depth_image: torch.Tensor) -> torch.Tensor:
        """Render sketch from depth using edge detection."""
        depth_image_np = depth_image.cpu().numpy()
        depth_image_np = (depth_image_np * 255).astype(np.uint8)
        depth_edges = cv2.Canny(depth_image_np, 30, 80)
        sketch_image = (
            torch.from_numpy(depth_edges).to(depth_image.device).float() / 255.0
        )
        sketch_image = sketch_image.unsqueeze(-1)
        return sketch_image

    def back_project(
        self,
        image: Union[Image.Image, np.ndarray, torch.Tensor],
        elev: float,
        azim: float,
        camera_distance: Optional[float] = None,
        center: Optional[np.ndarray] = None,
        return_boundary: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Back-project an image onto mesh UV space."""
        if isinstance(image, Image.Image):
            image = (
                torch.from_numpy(np.asarray(image).copy())
                .to(device=self.device, dtype=torch.float32)
                .mul_(1.0 / 255.0)
            )
        elif isinstance(image, np.ndarray):
            image = torch.from_numpy(image).to(device=self.device, dtype=torch.float32)
        else:
            image = image.to(device=self.device, dtype=torch.float32)
        if image.dim() == 2:
            image = image.unsqueeze(-1)
        resolution = image.shape[:2]
        channel = image.shape[-1]

        pos_camera, pos_clip = self._get_pos_from_mvp(
            elev, azim, camera_distance, center
        )

        rast_out = self._rasterize(pos_clip, self.pos_idx, resolution)
        visible_mask = torch.clamp(rast_out[..., -1:], 0, 1)[0, ...]

        # Compute vertex normals on GPU for angle-based weighting
        pos_camera_3d = pos_camera[:, :3] / pos_camera[:, 3:4]
        vertex_normals = self._compute_vertex_normals(pos_camera_3d)

        # Interpolate normals and UVs
        normal = self._interpolate(vertex_normals[None, ...], rast_out, self.pos_idx)
        normal = normal[0, ...]

        if self.vtx_uv is not None:
            uv = self._interpolate(self.vtx_uv[None, ...], rast_out, self.uv_idx)
        else:
            # No UV coordinates
            texture = torch.zeros(
                self.texture_size[1], self.texture_size[0], channel, device=self.device
            )
            cos_map = torch.zeros(
                self.texture_size[1], self.texture_size[0], 1, device=self.device
            )
            boundary_map = torch.zeros_like(cos_map)
            return texture, cos_map, boundary_map

        # Compute depth for sketch
        tex_depth = pos_camera_3d[:, 2].reshape(1, -1, 1).contiguous()
        depth = self._interpolate(tex_depth, rast_out, self.pos_idx)[0, ...]
        depth_masked = depth[visible_mask > 0]
        if depth_masked.numel() > 0:
            depth_max, depth_min = depth_masked.max(), depth_masked.min()
            depth_normalized = (depth - depth_min) / (depth_max - depth_min + 1e-8)
        else:
            depth_normalized = depth
        depth_image = depth_normalized * visible_mask

        sketch_image = self._render_sketch_from_depth(depth_image)

        # Cosine weighting
        lookat = torch.tensor([[0, 0, -1]], device=self.device)
        cos_image = torch.nn.functional.cosine_similarity(lookat, normal.view(-1, 3))
        cos_image = cos_image.view(normal.shape[0], normal.shape[1], 1)

        cos_thres = np.cos(self.bake_angle_thres / 180 * np.pi)
        cos_image[cos_image < cos_thres] = 0

        # Shrink visible mask
        kernel_size = self.bake_unreliable_kernel_size * 2 + 1
        kernel = torch.ones((1, 1, kernel_size, kernel_size), dtype=torch.float32).to(
            sketch_image.device
        )

        visible_mask_proc = visible_mask.permute(2, 0, 1).unsqueeze(0).float()
        visible_mask_proc = F.conv2d(
            1.0 - visible_mask_proc, kernel, padding=kernel_size // 2
        )
        visible_mask_proc = 1.0 - (visible_mask_proc > 0).float()
        visible_mask_proc = visible_mask_proc.squeeze(0).permute(1, 2, 0)

        sketch_proc = sketch_image.permute(2, 0, 1).unsqueeze(0)
        sketch_proc = F.conv2d(sketch_proc, kernel, padding=kernel_size // 2)
        sketch_proc = (sketch_proc > 0).float()
        sketch_proc = sketch_proc.squeeze(0).permute(1, 2, 0)
        visible_mask_proc = visible_mask_proc * (sketch_proc < 0.5)

        cos_image[visible_mask_proc == 0] = 0

        # Linear baking (fuse channels sharing identical UV scatter indices)
        proj_mask = (visible_mask_proc != 0).view(-1)
        uv_flat = uv.squeeze(0).contiguous().view(-1, 2)[proj_mask]
        image_flat = image.squeeze(0).contiguous().view(-1, channel)[proj_mask]
        cos_flat = cos_image.contiguous().view(-1, 1)[proj_mask]
        uv_yx = uv_flat[..., [1, 0]]
        if return_boundary:
            sketch_flat = sketch_image.contiguous().view(-1, 1)[proj_mask]
            packed = torch.cat([image_flat, cos_flat, sketch_flat], dim=-1)
            baked = linear_grid_put_2d(
                self.texture_size[1], self.texture_size[0], uv_yx, packed
            )
            texture = baked[..., :channel]
            cos_map = baked[..., channel : channel + 1]
            boundary_map = baked[..., channel + 1 :]
        else:
            packed = torch.cat([image_flat, cos_flat], dim=-1)
            baked = linear_grid_put_2d(
                self.texture_size[1], self.texture_size[0], uv_yx, packed
            )
            texture = baked[..., :channel]
            cos_map = baked[..., channel : channel + 1]
            boundary_map = None

        return texture, cos_map, boundary_map

    def bake_from_multiview(
        self,
        views: List[Image.Image],
        camera_elevs: List[float],
        camera_azims: List[float],
        view_weights: List[float],
        method: str = "fast",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Bake texture from multiple views."""
        project_textures, project_weighted_cos_maps = [], []
        bake_exp = 4

        for view, camera_elev, camera_azim, weight in zip(
            views, camera_elevs, camera_azims, view_weights
        ):
            project_texture, project_cos_map, _ = self.back_project(
                view, camera_elev, camera_azim, return_boundary=False
            )
            project_cos_map = weight * (project_cos_map**bake_exp)
            project_textures.append(project_texture)
            project_weighted_cos_maps.append(project_cos_map)

        if method == "fast":
            texture, ori_trust_map = self.fast_bake_texture(
                project_textures, project_weighted_cos_maps
            )
        else:
            raise ValueError(f"Unknown bake method: {method}")

        return texture, ori_trust_map > 1e-8

    @torch.no_grad()
    def fast_bake_texture(
        self,
        textures: List[torch.Tensor],
        cos_maps: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fast texture baking by weighted averaging."""
        channel = textures[0].shape[-1]
        width, height = self.texture_size
        texture_merge = torch.zeros(height, width, channel).to(self.device)
        trust_map_merge = torch.zeros(height, width, 1).to(self.device)

        for texture, cos_map in zip(textures, cos_maps):
            view_sum = (cos_map > 0).sum()
            painted_sum = ((cos_map > 0) * (trust_map_merge > 0)).sum()
            if view_sum > 0 and painted_sum / view_sum > 0.99:
                continue
            texture_merge += texture * cos_map
            trust_map_merge += cos_map

        texture_merge = texture_merge / torch.clamp(trust_map_merge, min=1e-8)
        texture_merge = texture_merge.clamp(0.0, 1.0)

        return texture_merge, trust_map_merge > 1e-8

    def texture_inpaint(
        self,
        texture: torch.Tensor,
        mask: Union[torch.Tensor, np.ndarray],
    ) -> torch.Tensor:
        """Inpaint missing regions in UV texture using mesh-aware method."""
        if isinstance(texture, torch.Tensor):
            texture_np = texture.cpu().numpy()
        else:
            texture_np = texture

        if isinstance(mask, torch.Tensor):
            mask_np = mask.cpu().numpy()
        else:
            mask_np = mask

        # Ensure proper format
        if texture_np.max() <= 1.0:
            texture_np = texture_np.astype(np.float32)
        else:
            texture_np = (texture_np / 255.0).astype(np.float32)

        if mask_np.ndim == 3:
            mask_np = mask_np.squeeze(-1)
        if mask_np.dtype == np.uint8:
            mask_uint8 = mask_np
        else:
            mask_uint8 = ((mask_np > 0) * 255).astype(np.uint8)

        # Get mesh data for mesh-aware inpainting
        vtx_pos, pos_idx, vtx_uv, uv_idx = self.get_mesh()

        if vtx_uv is not None and uv_idx is not None:
            texture_np, mask_uint8 = meshVerticeInpaint(
                texture_np, mask_uint8, vtx_pos, vtx_uv, pos_idx, uv_idx
            )

        # Final OpenCV inpainting for remaining holes
        texture_uint8 = (texture_np * 255).astype(np.uint8)
        inpaint_mask = 255 - mask_uint8
        texture_inpainted = cv2.inpaint(texture_uint8, inpaint_mask, 3, cv2.INPAINT_NS)

        return (
            torch.from_numpy(texture_inpainted)
            .to(device=self.device, dtype=torch.float32)
            .mul_(1.0 / 255.0)
        )


__all__ = [
    "transform_pos",
    "get_mv_matrix",
    "get_orthographic_projection_matrix",
    "get_perspective_projection_matrix",
    "export_to_trimesh",
    "mesh_uv_wrap",
    "meshVerticeInpaint",
    "stride_from_shape",
    "scatter_add_nd_with_count",
    "linear_grid_put_2d",
    "MeshRender",
]
