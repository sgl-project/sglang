# SPDX-License-Identifier: Apache-2.0
"""Camera rays, UCPE projection and Plucker coordinates."""

from typing import Callable, List, Optional, Tuple

import torch
import torch.nn.functional as F


def _apply_ray_projmat(feats: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """Per-token 4x4 projmat applied to channels grouped by 4.

    feats: (B, H, N, D), matrix: (B, N, 4, 4).
    """
    B, Hh, N, D = feats.shape
    return torch.einsum(
        "bnij,bhnkj->bhnki",
        matrix,
        feats.reshape(B, Hh, N, -1, 4),
    ).reshape(feats.shape)


def _apply_complex_rope(
    hidden_states: torch.Tensor, freqs: torch.Tensor, inverse: bool = False
) -> torch.Tensor:
    if inverse:
        freqs = freqs.conj()
    x_real = hidden_states.to(torch.float64)
    if x_real.stride(-1) != 1:
        x_real = x_real.contiguous()
    x_c = torch.view_as_complex(x_real.unflatten(-1, (-1, 2)))
    return torch.view_as_real(x_c * freqs).flatten(-2, -1).type_as(hidden_states)


def _apply_block_diagonal(
    feats: torch.Tensor,
    func_size_pairs: List[Tuple[Callable[[torch.Tensor], torch.Tensor], int]],
) -> torch.Tensor:
    funcs, block_sizes = zip(*func_size_pairs)
    assert feats.shape[-1] == sum(block_sizes), (feats.shape, block_sizes)
    x_blocks = torch.split(feats, list(block_sizes), dim=-1)
    return torch.cat([f(b) for f, b in zip(funcs, x_blocks)], dim=-1)


def _invert_SE3(transforms: torch.Tensor) -> torch.Tensor:
    Rinv = transforms[..., :3, :3].transpose(-1, -2)
    out = torch.zeros_like(transforms)
    out[..., :3, :3] = Rinv
    out[..., :3, 3] = -torch.einsum("...ij,...j->...i", Rinv, transforms[..., :3, 3])
    out[..., 3, 3] = 1.0
    return out


def _slice_rope_for_cam(
    rotary_emb: Optional[torch.Tensor],
    head_dim: int,
    rope_dim: int,
) -> Optional[torch.Tensor]:
    """Re-slice WanRotaryPosEmbed output to a smaller rope_dim."""
    if rotary_emb is None:
        return None
    orig_t_size = head_dim // 2 - 2 * (head_dim // 6)
    orig_h_size = head_dim // 6
    new_t_size = rope_dim // 2 - 2 * (rope_dim // 6)
    new_h_size = rope_dim // 6
    new_w_size = rope_dim // 6
    t_part = rotary_emb[..., :new_t_size]
    h_part = rotary_emb[..., orig_t_size : orig_t_size + new_h_size]
    w_part = rotary_emb[
        ..., orig_t_size + orig_h_size : orig_t_size + orig_h_size + new_w_size
    ]
    return torch.cat([t_part, h_part, w_part], dim=-1)


def _build_ucpe_apply_fns(
    head_dim: int,
    raymats: torch.Tensor,  # (B, N, 4, 4) -- ray<-world
    rotary_emb: Optional[torch.Tensor],
) -> Tuple[Callable, Callable, Callable]:
    """Build the (apply_q, apply_kv, apply_o) callables used in the camera
    branch.  Splits the head_dim in two: half for 4x4 projmat tiling, half
    for complex-RoPE rotation.
    """
    P = raymats
    P_T = P.transpose(-1, -2)
    P_inv = _invert_SE3(P)

    rotary_emb_cam = _slice_rope_for_cam(rotary_emb, head_dim, head_dim // 2)
    if rotary_emb_cam is not None:

        def rope_fn(x: torch.Tensor) -> torch.Tensor:
            return _apply_complex_rope(x, rotary_emb_cam, inverse=False)

        def rope_fn_inv(x: torch.Tensor) -> torch.Tensor:
            return _apply_complex_rope(x, rotary_emb_cam, inverse=True)

    else:

        def rope_fn(x: torch.Tensor) -> torch.Tensor:
            return x

        def rope_fn_inv(x: torch.Tensor) -> torch.Tensor:
            return x

    half = head_dim // 2

    def ray_proj_t(y: torch.Tensor) -> torch.Tensor:
        return _apply_ray_projmat(y, P_T)

    def ray_proj_inv(y: torch.Tensor) -> torch.Tensor:
        return _apply_ray_projmat(y, P_inv)

    def ray_proj(y: torch.Tensor) -> torch.Tensor:
        return _apply_ray_projmat(y, P)

    def apply_q(x: torch.Tensor) -> torch.Tensor:
        return _apply_block_diagonal(x, [(ray_proj_t, half), (rope_fn, half)])

    def apply_kv(x: torch.Tensor) -> torch.Tensor:
        return _apply_block_diagonal(x, [(ray_proj_inv, half), (rope_fn, half)])

    def apply_o(x: torch.Tensor) -> torch.Tensor:
        return _apply_block_diagonal(x, [(ray_proj, half), (rope_fn_inv, half)])

    return apply_q, apply_kv, apply_o


def _compute_fov_from_focal(focal: torch.Tensor, image_size: int) -> torch.Tensor:
    """fov = 2 * atan(image_size / (2 * focal))"""
    return 2.0 * torch.atan(image_size / (2.0 * focal.clamp(min=1e-6)))


def _unproject_grid(
    x_fov: torch.Tensor,
    y_fov: torch.Tensor,
    H: int,
    W: int,
    cx: torch.Tensor,
    cy: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Compute camera-space unit ray directions for each latent token.

    Returns (B, F, H, W, 3).
    """
    B, F_dim = x_fov.shape
    # Upstream `create_grid` uses integer pixel coordinates [0, W-1] /
    # [0, H-1] rather than half-pixel centers.
    u = torch.arange(W, device=device, dtype=dtype)
    v = torch.arange(H, device=device, dtype=dtype)
    u = u.view(1, 1, 1, W).expand(B, F_dim, H, W)
    v = v.view(1, 1, H, 1).expand(B, F_dim, H, W)
    cx_e = cx.view(B, F_dim, 1, 1)
    cy_e = cy.view(B, F_dim, 1, 1)
    tan_x = torch.tan(x_fov / 2.0).view(B, F_dim, 1, 1)
    tan_y = torch.tan(y_fov / 2.0).view(B, F_dim, 1, 1)
    # Map pixel (u, v) -> (x_dir, y_dir) on the z=1 plane.
    dx = (u - cx_e) / max(W, 1) * 2.0 * tan_x
    dy = (v - cy_e) / max(H, 1) * 2.0 * tan_y
    dz = torch.ones_like(dx)
    d = torch.stack([dx, dy, dz], dim=-1)  # (B, F, H, W, 3)
    return F.normalize(d, dim=-1)


def process_camera_conditions_ucpe(
    camera_conditions: torch.Tensor,  # (B, F, 20)
    HW: Tuple[int, int, int],
    patch_size: Tuple[int, int, int] = (1, 1, 1),
) -> torch.Tensor:
    """Convert ``(B, F, 20)`` flat camera conditions into ``raymats``.

    Layout: first 16 = c2w 4x4 flatten, last 4 = ``(fx, fy, cx, cy)``.
    Returns ``raymats`` of shape ``(B, F, H, W, 4, 4)`` (ray<-world).
    """
    B, F_dim, _ = camera_conditions.shape
    _, H, W = HW
    device = camera_conditions.device
    dtype = camera_conditions.dtype

    c2w_flat = camera_conditions[..., :16]
    C_to_W = c2w_flat.view(B, F_dim, 4, 4)

    fx = camera_conditions[..., 16]
    fy = camera_conditions[..., 17]
    cx = camera_conditions[..., 18]
    cy = camera_conditions[..., 19]

    image_h = H * patch_size[1]
    image_w = W * patch_size[2]
    x_fov = _compute_fov_from_focal(fx, image_w)
    y_fov = _compute_fov_from_focal(fy, image_h)

    # cx/cy are in pixel units -- scale to latent grid like upstream
    # (``cx / patch_size[2]``).
    cx_lat = cx / float(patch_size[2])
    cy_lat = cy / float(patch_size[1])

    d_cam = _unproject_grid(
        x_fov, y_fov, H, W, cx_lat, cy_lat, device, dtype
    )  # (B,F,H,W,3)

    # Build per-token "ray<-world" 4x4 following upstream `world_to_ray_mats`.
    R_c2w = C_to_W[..., :3, :3]  # (B, F, 3, 3)
    t_c2w = C_to_W[..., :3, 3]  # (B, F, 3)
    d_world = torch.einsum("bfij,bfhwj->bfhwi", R_c2w, d_cam)
    z_ray = F.normalize(d_world, dim=-1, eps=1e-6)
    cam_y = R_c2w[..., :, 1].view(B, F_dim, 1, 1, 3).expand(B, F_dim, H, W, 3)
    x_ray = F.normalize(torch.cross(cam_y, z_ray, dim=-1), dim=-1, eps=1e-6)
    y_ray = F.normalize(torch.cross(z_ray, x_ray, dim=-1), dim=-1, eps=1e-6)
    R_ray_to_world = torch.stack([x_ray, y_ray, z_ray], dim=-1)

    # P = ray<-world = inverse of [R_ray_to_world | t_c2w]
    R_w_to_ray = R_ray_to_world.transpose(-1, -2)
    t_w_to_ray = -torch.einsum(
        "bfhwij,bfj->bfhwi",
        R_w_to_ray,
        t_c2w,
    )
    raymats = torch.zeros(B, F_dim, H, W, 4, 4, device=device, dtype=dtype)
    raymats[..., :3, :3] = R_w_to_ray
    raymats[..., :3, 3] = t_w_to_ray
    raymats[..., 3, 3] = 1.0
    # torch.where, not `if invalid.any(): raymats[invalid] = eye`: both sync the host
    invalid = torch.isnan(d_world).any(dim=-1)
    eye = torch.eye(4, device=device, dtype=dtype)
    return torch.where(invalid[..., None, None], eye, raymats)


def compute_chunk_plucker(
    camera_conditions: torch.Tensor,  # (B, F_orig, 20)
    HW: Tuple[int, int, int],  # latent (T, H, W)
    vae_temporal_stride: int = 8,
    patch_size: Tuple[int, int, int] = (1, 1, 1),
) -> torch.Tensor:
    """Compute the 48-channel packed Plücker raymap consumed by
    ``plucker_embedder``.

    Official SANA-WM centers each chunk on the latent-frame timestamp:
    ``0, stride, 2*stride, ...``. For timestamp 0 the chunk is clamped to the
    first ``stride`` frames; for later timestamps it uses the preceding
    ``stride - 1`` frames plus the current frame. Short tail chunks are padded
    by repeating the final available frame.

    Each latent frame packs ``vae_temporal_stride`` original-frame Plücker
    coords ``[d, o x d]`` (6D each) into 48 channels. Output shape is
    ``(B, 48, T, H, W)`` for direct consumption by Conv3d.
    """
    B, F_orig, _ = camera_conditions.shape
    T, H, W = HW
    device = camera_conditions.device
    dtype = camera_conditions.dtype

    c2w = camera_conditions[..., :16].view(B, F_orig, 4, 4)
    fx = camera_conditions[..., 16]
    fy = camera_conditions[..., 17]
    cx = camera_conditions[..., 18]
    cy = camera_conditions[..., 19]

    image_h = H * patch_size[1]
    image_w = W * patch_size[2]
    x_fov = _compute_fov_from_focal(fx, image_w)
    y_fov = _compute_fov_from_focal(fy, image_h)

    d_cam = _unproject_grid(
        x_fov,
        y_fov,
        H,
        W,
        cx / float(patch_size[2]),
        cy / float(patch_size[1]),
        device,
        dtype,
    )  # (B, F_orig, H, W, 3)

    R = c2w[..., :3, :3]
    o = c2w[..., :3, 3]  # (B, F_orig, 3)
    d_world = F.normalize(torch.einsum("bfij,bfhwj->bfhwi", R, d_cam), dim=-1)
    o_exp = o.view(B, F_orig, 1, 1, 3).expand_as(d_world)
    moment = torch.cross(o_exp, d_world, dim=-1)
    plucker = torch.cat([d_world, moment], dim=-1)  # (B, F_orig, H, W, 6)

    # host indices: only Python slicing reads them, a device copy needs a sync
    time_indices = list(range(0, F_orig, vae_temporal_stride))
    if len(time_indices) < T:
        last = time_indices[-1] if time_indices else 0
        time_indices += [last] * (T - len(time_indices))
    time_indices = time_indices[:T]

    chunks = []
    for time_index in time_indices:
        start = max(0, int(time_index) - vae_temporal_stride + 1)
        end = min(start + vae_temporal_stride, F_orig)
        chunk = plucker[:, start:end]
        if chunk.shape[1] < vae_temporal_stride:
            pad = vae_temporal_stride - chunk.shape[1]
            pad_chunk = chunk[:, -1:].repeat(1, pad, 1, 1, 1)
            chunk = torch.cat([chunk, pad_chunk], dim=1)
        chunks.append(chunk)

    plucker = torch.stack(chunks, dim=1)  # (B, T, stride, H, W, 6)
    plucker = plucker.permute(0, 1, 3, 4, 2, 5).reshape(
        B, T, H, W, vae_temporal_stride * 6
    )
    # (B, 48, T, H, W) for Conv3d
    plucker = plucker.permute(0, 4, 1, 2, 3).contiguous()
    return plucker


def _downscale_to_reference_rms(
    ref: torch.Tensor,
    transformed: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Clamp UCPE-transformed channel RMS to the pre-transform envelope.

    The UCPE matrices include translations that can inflate transformed Q/K/V
    magnitudes; downscale per (batch, head, token) before the camera recurrence
    so inference stays on the training distribution.
    """
    ref_rms = ref.square().mean(dim=2, keepdim=True).add(eps).sqrt()
    transformed_rms = transformed.square().mean(dim=2, keepdim=True).add(eps).sqrt()
    scale = (ref_rms / transformed_rms.clamp_min(eps)).clamp(max=1.0)
    return transformed * scale
