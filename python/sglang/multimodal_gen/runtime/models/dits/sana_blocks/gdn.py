# SPDX-License-Identifier: Apache-2.0
"""Bidirectional and state-carrying gated delta scans for SANA-WM."""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import BitExactFusionGate, tensors_equal
from sglang.multimodal_gen.runtime.models.dits.sana_blocks.chunks import (
    _sana_wm_normalize_chunk_index,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

# Chunk-causal cached scans for the streaming `forward_long` path: the FORWARD
# (inclusive) pass carries recurrent state across chunks; the BACKWARD
# (exclusive) pass is recomputed intra-chunk and stateless. A single chunk with
# no carried state reduces exactly to the bidirectional scans, while a sequence
# processed chunk-by-chunk stays continuous in the forward direction.

_SANA_WM_GDN_REVERSE = BitExactFusionGate(
    "SANA-WM reverse GDN scan", per_signature=True
)


def _compute_frame_gates(
    x: torch.Tensor,  # (B, N, C)
    HW: Tuple[int, int, int],
    heads: int,
    beta_proj: nn.Linear,
    gate_proj: nn.Linear,
    dt_bias: torch.Tensor,
    A_log: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Frame-level beta/decay gates.

    Returns:
        beta:  (B, H, T, S)   in (0, 1) via sigmoid
        decay: (B, H, T)      in (0, 1) via exp(-A * softplus(.))
    """
    B, N, C = x.shape
    T, H, W = HW
    S = H * W
    beta = beta_proj(x).sigmoid().reshape(B, T, S, heads).permute(0, 3, 1, 2)
    x_frame = x.reshape(B, T, S, C).mean(dim=2)
    a_out = gate_proj(x_frame).float()
    dt = dt_bias.float().view(1, 1, -1)
    A_val = A_log.float().exp().view(1, 1, -1)
    decay = (-A_val * F.softplus(a_out + dt)).exp().transpose(1, 2)  # (B, H, T)
    return beta, decay


def _gdn_scan_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_rot: torch.Tensor,
    k_rot: torch.Tensor,
    beta: torch.Tensor,
    decay: torch.Tensor,
    eps: float = 1e-6,
    return_components: bool = False,
) -> torch.Tensor:
    """Causal recurrent GDN scan over T. Tensors are in (B, H, D, N=T*S) layout."""
    B, H, D, N = q.shape
    T = beta.shape[2]
    S = N // T

    def fold(x):
        return x.view(B, H, D, T, S).permute(0, 1, 3, 2, 4)  # (B, H, T, D, S)

    q, k, v = fold(q), fold(k), fold(v)
    q_rot, k_rot = fold(q_rot), fold(k_rot)
    if beta.ndim == 4:
        beta_e = beta.unsqueeze(3)  # (B, H, T, 1, S)
    else:
        beta_e = beta.view(B, H, T, 1, 1)
    decay_e = decay.view(B, H, T, 1, 1)

    state_kv = torch.zeros(B, H, D, D, device=q.device, dtype=q.dtype)
    state_z = torch.zeros(B, H, D, 1, device=q.device, dtype=q.dtype)
    num_list, den_list = [], []
    target_z = 1.0
    for t in range(T):
        qt, kt, vt = q[:, :, t], k[:, :, t], v[:, :, t]
        qrt, krt = q_rot[:, :, t], k_rot[:, :, t]
        bt, gt = beta_e[:, :, t], decay_e[:, :, t]
        state_kv = state_kv * gt
        state_z = state_z * gt
        v_pred = torch.matmul(state_kv, krt)
        delta_v = (vt - v_pred) * bt
        state_kv = state_kv + torch.matmul(delta_v, krt.transpose(-1, -2))
        z_pred = torch.matmul(state_z.transpose(-1, -2), kt)
        delta_z = (target_z - z_pred) * bt
        state_z = state_z + torch.matmul(kt, delta_z.transpose(-1, -2))
        num_list.append(torch.matmul(state_kv, qrt))  # (B, H, D, S)
        den_list.append(torch.matmul(state_z.transpose(-1, -2), qt))  # (B, H, 1, S)

    num_stacked = torch.stack(num_list, dim=2)  # (B, H, T, D, S)
    den_stacked = torch.stack(den_list, dim=2)  # (B, H, T, 1, S)

    def restore(tensor, d_out):
        return tensor.permute(0, 1, 3, 2, 4).reshape(B, H, d_out, N)

    num = restore(num_stacked, D)
    den = restore(den_stacked, 1)
    if return_components:
        return num, den
    return num / (den + eps)


def _gdn_scan_forward_stateful(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_rot: torch.Tensor,
    k_rot: torch.Tensor,
    beta: torch.Tensor,
    decay: torch.Tensor,
    *,
    init_state_kv: Optional[torch.Tensor] = None,
    init_state_z: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    return_components: bool = False,
    return_state: bool = False,
):
    """Main-branch GDN causal scan that carries KV/Z state across chunks.

    The state is seeded from
    ``init_state_kv``/``init_state_z`` (None → zeros, i.e. the first chunk) and,
    when ``return_state`` is set, the final ``(state_kv, state_z)`` is returned so
    the next chunk continues the recurrence. Tensors are ``(B, H, D, N=T*S)``.
    """
    B, H, D, N = q.shape
    T = beta.shape[2]
    S = N // T

    def fold(x):
        return x.view(B, H, D, T, S).permute(0, 1, 3, 2, 4)

    q, k, v = fold(q), fold(k), fold(v)
    q_rot, k_rot = fold(q_rot), fold(k_rot)
    beta_e = beta.unsqueeze(3) if beta.ndim == 4 else beta.view(B, H, T, 1, 1)
    decay_e = decay.view(B, H, T, 1, 1)

    state_kv = (
        torch.zeros(B, H, D, D, device=q.device, dtype=q.dtype)
        if init_state_kv is None
        else init_state_kv.to(device=q.device, dtype=q.dtype).clone()
    )
    state_z = (
        torch.zeros(B, H, D, 1, device=q.device, dtype=q.dtype)
        if init_state_z is None
        else init_state_z.to(device=q.device, dtype=q.dtype).clone()
    )
    num_list, den_list = [], []
    target_z = 1.0
    for t in range(T):
        qt, kt, vt = q[:, :, t], k[:, :, t], v[:, :, t]
        qrt, krt = q_rot[:, :, t], k_rot[:, :, t]
        bt, gt = beta_e[:, :, t], decay_e[:, :, t]
        state_kv = state_kv * gt
        state_z = state_z * gt
        delta_v = (vt - torch.matmul(state_kv, krt)) * bt
        state_kv = state_kv + torch.matmul(delta_v, krt.transpose(-1, -2))
        delta_z = (target_z - torch.matmul(state_z.transpose(-1, -2), kt)) * bt
        state_z = state_z + torch.matmul(kt, delta_z.transpose(-1, -2))
        num_list.append(torch.matmul(state_kv, qrt))
        den_list.append(torch.matmul(state_z.transpose(-1, -2), qt))

    num = torch.stack(num_list, dim=2).permute(0, 1, 3, 2, 4).reshape(B, H, D, N)
    den = torch.stack(den_list, dim=2).permute(0, 1, 3, 2, 4).reshape(B, H, 1, N)
    out = (num, den) if return_components else num / (den + eps)
    if return_state:
        return out, (state_kv, state_z)
    return out


def _single_path_delta_scan_forward_stateful(
    q_rot: torch.Tensor,
    k_rot: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    decay: torch.Tensor,
    *,
    init_state_kv: Optional[torch.Tensor] = None,
    return_state: bool = False,
):
    """Camera-branch (numerator-only) delta-rule scan that carries state across
    chunks via a seedable / returnable ``state_kv`` for chunked autoregressive
    generation.
    """
    B, H, D, N = q_rot.shape
    T = beta.shape[2]
    S = N // T

    def fold(x):
        return x.view(B, H, D, T, S).permute(0, 1, 3, 2, 4)

    q_rot, k_rot, v = fold(q_rot), fold(k_rot), fold(v)
    beta_e = beta.unsqueeze(3) if beta.ndim == 4 else beta.view(B, H, T, 1, 1)
    decay_e = decay.view(B, H, T, 1, 1)

    state_kv = (
        torch.zeros(B, H, D, D, device=q_rot.device, dtype=q_rot.dtype)
        if init_state_kv is None
        else init_state_kv.to(device=q_rot.device, dtype=q_rot.dtype).clone()
    )
    out_list = []
    for t in range(T):
        qrt, krt, vt = q_rot[:, :, t], k_rot[:, :, t], v[:, :, t]
        bt, gt = beta_e[:, :, t], decay_e[:, :, t]
        state_kv = state_kv * gt
        delta_v = (vt - torch.matmul(state_kv, krt)) * bt
        state_kv = state_kv + torch.matmul(delta_v, krt.transpose(-1, -2))
        out_list.append(torch.matmul(state_kv, qrt))

    out = torch.stack(out_list, dim=2).permute(0, 1, 3, 2, 4).reshape(B, H, D, N)
    if return_state:
        return out, state_kv
    return out


def _gdn_chunk_scan_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_rot: torch.Tensor,
    k_rot: torch.Tensor,
    beta: torch.Tensor,
    decay: torch.Tensor,
    chunk_size: Optional[int] = 21,
    eps: float = 1e-6,
    return_components: bool = False,
) -> torch.Tensor:
    """Chunk-scan form of SANA GDN.

    Computes W/U per chunk instead of materializing all temporal transitions at
    once, keeping peak memory closer to the recurrent path on long videos.
    """
    B, H, D, N = q.shape
    T = beta.shape[2]
    S = N // T

    def fold(x: torch.Tensor) -> torch.Tensor:
        return x.view(B, H, D, T, S).permute(0, 1, 3, 2, 4)

    q, k, v = fold(q), fold(k), fold(v)
    q_rot, k_rot = fold(q_rot), fold(k_rot)
    if beta.ndim == 4:
        beta_e = beta.unsqueeze(3)
    else:
        beta_e = beta.view(B, H, T, 1, 1)
    decay_e = decay.view(B, H, T, 1, 1)

    if chunk_size is None or int(chunk_size) <= 0:
        boundaries = [0, T]
    else:
        boundaries = _sana_wm_normalize_chunk_index(
            None,
            T,
            chunk_size=int(chunk_size),
            chunk_split_strategy="uniform",
        )

    eye = torch.eye(D, device=q.device, dtype=q.dtype).view(1, 1, 1, D, D)
    state_kv = torch.zeros(B, H, D, D, device=q.device, dtype=q.dtype)
    state_z = torch.zeros(B, H, D, 1, device=q.device, dtype=q.dtype)
    num_chunks, den_chunks = [], []

    for start, end in zip(boundaries[:-1], boundaries[1:]):
        q_c = q[:, :, start:end]
        k_c = k[:, :, start:end]
        v_c = v[:, :, start:end]
        q_rot_c = q_rot[:, :, start:end]
        k_rot_c = k_rot[:, :, start:end]
        beta_c = beta_e[:, :, start:end]
        decay_c = decay_e[:, :, start:end]

        k_rot_beta = k_rot_c * beta_c
        w_kv = decay_c * (eye - torch.matmul(k_rot_beta, k_rot_c.transpose(-1, -2)))
        u_kv = torch.matmul(v_c * beta_c, k_rot_c.transpose(-1, -2))

        k_beta = k_c * beta_c
        w_z = decay_c * (eye - torch.matmul(k_beta, k_c.transpose(-1, -2)))
        u_z = k_beta.sum(dim=-1, keepdim=True)

        state_kv_frames, state_z_frames = [], []
        for offset in range(end - start):
            state_kv = torch.matmul(state_kv, w_kv[:, :, offset]) + u_kv[:, :, offset]
            state_z = torch.matmul(w_z[:, :, offset], state_z) + u_z[:, :, offset]
            state_kv_frames.append(state_kv)
            state_z_frames.append(state_z)

        state_kv_all = torch.stack(state_kv_frames, dim=2)
        state_z_all = torch.stack(state_z_frames, dim=2)
        num_chunks.append(torch.matmul(state_kv_all, q_rot_c))
        den_chunks.append(torch.matmul(state_z_all.transpose(-1, -2), q_c))

    num = torch.cat(num_chunks, dim=2)
    den = torch.cat(den_chunks, dim=2)

    def restore(tensor: torch.Tensor, d_out: int) -> torch.Tensor:
        return tensor.permute(0, 1, 3, 2, 4).reshape(B, H, d_out, N)

    num = restore(num, D)
    den = restore(den, 1)
    if return_components:
        return num, den
    return num / (den + eps)


def _flip_and_shift(x: torch.Tensor, dim: int, shift_val: float = 0.0) -> torch.Tensor:
    """Flip along ``dim`` then shift by one with ``shift_val`` filling the head.
    Used for the backward pass of bidirectional GDN."""
    x_flipped = x.flip(dim)
    idx = [slice(None)] * x.ndim
    idx[dim] = slice(0, 1)
    head = torch.full_like(x_flipped[tuple(idx)], shift_val)
    idx[dim] = slice(0, -1)
    return torch.cat([head, x_flipped[tuple(idx)]], dim=dim)


def _gdn_scan_bidirectional(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_rot: torch.Tensor,
    k_rot: torch.Tensor,
    beta: torch.Tensor,
    decay: torch.Tensor,
    HW: Tuple[int, int, int],
    chunk_size: Optional[int] = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Bidirectional GDN: forward (inclusive) + backward (exclusive) scan, summed in numerator/denominator space."""

    def run_scan(
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        q_rot_in: torch.Tensor,
        k_rot_in: torch.Tensor,
        beta_in: torch.Tensor,
        decay_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if chunk_size is None:
            return _gdn_scan_forward(
                q_in,
                k_in,
                v_in,
                q_rot_in,
                k_rot_in,
                beta_in,
                decay_in,
                eps=eps,
                return_components=True,
            )
        return _gdn_chunk_scan_forward(
            q_in,
            k_in,
            v_in,
            q_rot_in,
            k_rot_in,
            beta_in,
            decay_in,
            chunk_size=chunk_size,
            eps=eps,
            return_components=True,
        )

    num_fwd, den_fwd = run_scan(q, k, v, q_rot, k_rot, beta, decay)

    # Backward pass: flip Q, flip+shift K/V/k_rot/beta and shift decay-by-1.
    B, H, D, N = q.shape
    T, H_sp, W_sp = HW
    S = H_sp * W_sp

    def to_time(x, d):
        return x.view(B, H, d, T, S).permute(0, 1, 3, 2, 4)

    def from_time(x, d):
        return x.permute(0, 1, 3, 2, 4).reshape(B, H, d, N)

    q_t = to_time(q, D)
    k_t = to_time(k, D)
    v_t = to_time(v, D)
    q_rot_t = to_time(q_rot, D)
    k_rot_t = to_time(k_rot, D)

    q_bwd = torch.flip(q_t, dims=[2])
    q_rot_bwd = torch.flip(q_rot_t, dims=[2])
    k_bwd = _flip_and_shift(k_t, dim=2, shift_val=0.0)
    v_bwd = _flip_and_shift(v_t, dim=2, shift_val=0.0)
    k_rot_bwd = _flip_and_shift(k_rot_t, dim=2, shift_val=0.0)
    beta_bwd = _flip_and_shift(beta, dim=2, shift_val=0.0)
    decay_bwd = _flip_and_shift(decay, dim=2, shift_val=1.0)

    q_bwd_f = from_time(q_bwd, D)
    k_bwd_f = from_time(k_bwd, D)
    v_bwd_f = from_time(v_bwd, D)
    q_rot_bwd_f = from_time(q_rot_bwd, D)
    k_rot_bwd_f = from_time(k_rot_bwd, D)

    num_bwd_flipped, den_bwd_flipped = run_scan(
        q_bwd_f,
        k_bwd_f,
        v_bwd_f,
        q_rot_bwd_f,
        k_rot_bwd_f,
        beta_bwd,
        decay_bwd,
    )

    def flip_back(tensor):
        d_actual = tensor.shape[2]
        t_struct = tensor.view(B, H, d_actual, T, S)
        return torch.flip(t_struct, dims=[3]).reshape(B, H, d_actual, N)

    num_bwd = flip_back(num_bwd_flipped)
    den_bwd = flip_back(den_bwd_flipped)
    return (num_fwd + num_bwd) / (den_fwd + den_bwd + eps)


def _single_path_delta_scan_forward(
    q_rot: torch.Tensor,
    k_rot: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    decay: torch.Tensor,
) -> torch.Tensor:
    """Numerator-only camera delta-rule recurrence.

    This is intentionally separate from ``_gdn_scan_forward``: the SANA-WM
    camera branch does not use the GDN denominator path; reusing the
    main-branch GDN recurrence here changes the latent distribution
    substantially once camera conditioning is enabled.
    """
    B, H, D, N = q_rot.shape
    T = beta.shape[2]
    S = N // T

    def fold(x: torch.Tensor) -> torch.Tensor:
        return x.view(B, H, D, T, S).permute(0, 1, 3, 2, 4)

    q_rot = fold(q_rot)
    k_rot = fold(k_rot)
    v = fold(v)

    if beta.ndim == 4:
        beta_e = beta.unsqueeze(3)
    else:
        beta_e = beta.view(B, H, T, 1, 1)
    decay_e = decay.view(B, H, T, 1, 1)

    state_kv = torch.zeros(B, H, D, D, device=q_rot.device, dtype=q_rot.dtype)
    out_list = []
    for t in range(T):
        qrt = q_rot[:, :, t]
        krt = k_rot[:, :, t]
        vt = v[:, :, t]
        bt = beta_e[:, :, t]
        gt = decay_e[:, :, t]

        state_kv = state_kv * gt
        v_pred = torch.matmul(state_kv, krt)
        delta_v = (vt - v_pred) * bt
        state_kv = state_kv + torch.matmul(delta_v, krt.transpose(-1, -2))
        out_list.append(torch.matmul(state_kv, qrt))

    out = torch.stack(out_list, dim=2)
    return out.permute(0, 1, 3, 2, 4).reshape(B, H, D, N)


def _single_path_delta_chunk_scan_forward(
    q_rot: torch.Tensor,
    k_rot: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    decay: torch.Tensor,
    chunk_size: Optional[int] = 21,
) -> torch.Tensor:
    """Chunk-scan form of the camera single-path delta rule."""
    B, H, D, N = q_rot.shape
    T = beta.shape[2]
    S = N // T

    def fold(x: torch.Tensor) -> torch.Tensor:
        return x.view(B, H, D, T, S).permute(0, 1, 3, 2, 4)

    q_rot = fold(q_rot)
    k_rot = fold(k_rot)
    v = fold(v)
    if beta.ndim == 4:
        beta_e = beta.unsqueeze(3)
    else:
        beta_e = beta.view(B, H, T, 1, 1)
    decay_e = decay.view(B, H, T, 1, 1)

    if chunk_size is None or int(chunk_size) <= 0:
        boundaries = [0, T]
    else:
        boundaries = _sana_wm_normalize_chunk_index(
            None,
            T,
            chunk_size=int(chunk_size),
            chunk_split_strategy="uniform",
        )

    eye = torch.eye(D, device=q_rot.device, dtype=q_rot.dtype).view(1, 1, 1, D, D)
    state_kv = torch.zeros(B, H, D, D, device=q_rot.device, dtype=q_rot.dtype)
    out_chunks = []

    for start, end in zip(boundaries[:-1], boundaries[1:]):
        q_rot_c = q_rot[:, :, start:end]
        k_rot_c = k_rot[:, :, start:end]
        v_c = v[:, :, start:end]
        beta_c = beta_e[:, :, start:end]
        decay_c = decay_e[:, :, start:end]

        k_rot_beta = k_rot_c * beta_c
        w_kv = decay_c * (eye - torch.matmul(k_rot_beta, k_rot_c.transpose(-1, -2)))
        u_kv = torch.matmul(v_c * beta_c, k_rot_c.transpose(-1, -2))

        state_frames = []
        for offset in range(end - start):
            state_kv = torch.matmul(state_kv, w_kv[:, :, offset]) + u_kv[:, :, offset]
            state_frames.append(state_kv)

        state_all = torch.stack(state_frames, dim=2)
        out_chunks.append(torch.matmul(state_all, q_rot_c))

    out = torch.cat(out_chunks, dim=2)
    return out.permute(0, 1, 3, 2, 4).reshape(B, H, D, N)


def _single_path_delta_scan_bidirectional(
    q_rot: torch.Tensor,
    k_rot: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    decay: torch.Tensor,
    HW: Tuple[int, int, int],
    chunk_size: Optional[int] = None,
) -> torch.Tensor:
    """Bidirectional single-path camera scan: inclusive forward + exclusive backward (``flip_and_shift`` on K/V, beta, decay)."""
    scan_forward = (
        _single_path_delta_chunk_scan_forward
        if chunk_size is not None
        else _single_path_delta_scan_forward
    )
    if chunk_size is None:
        out_fwd = scan_forward(q_rot, k_rot, v, beta, decay)
    else:
        out_fwd = scan_forward(q_rot, k_rot, v, beta, decay, chunk_size=chunk_size)

    B, H, D, N = q_rot.shape
    T, H_sp, W_sp = HW
    S = H_sp * W_sp

    def to_time(x: torch.Tensor) -> torch.Tensor:
        return x.view(B, H, D, T, S).permute(0, 1, 3, 2, 4)

    def from_time(x: torch.Tensor) -> torch.Tensor:
        return x.permute(0, 1, 3, 2, 4).reshape(B, H, D, N)

    q_rot_t = to_time(q_rot)
    k_rot_t = to_time(k_rot)
    v_t = to_time(v)

    q_rot_bwd = torch.flip(q_rot_t, dims=[2])
    k_rot_bwd = _flip_and_shift(k_rot_t, dim=2, shift_val=0.0)
    v_bwd = _flip_and_shift(v_t, dim=2, shift_val=0.0)
    beta_bwd = _flip_and_shift(beta, dim=2, shift_val=0.0)
    decay_bwd = _flip_and_shift(decay, dim=2, shift_val=1.0)

    if chunk_size is None:
        out_bwd_flipped = scan_forward(
            from_time(q_rot_bwd),
            from_time(k_rot_bwd),
            from_time(v_bwd),
            beta_bwd,
            decay_bwd,
        )
    else:
        out_bwd_flipped = scan_forward(
            from_time(q_rot_bwd),
            from_time(k_rot_bwd),
            from_time(v_bwd),
            beta_bwd,
            decay_bwd,
            chunk_size=chunk_size,
        )
    out_bwd = torch.flip(
        out_bwd_flipped.view(B, H, D, T, S),
        dims=[3],
    ).reshape(B, H, D, N)
    return out_fwd + out_bwd


def _gdn_scan_backward_reference(q, k, v, q_rot, k_rot, beta, decay, eps):
    B, H, D, N = q.shape
    T = beta.shape[2]
    S = N // T

    def to_time(x, d):
        return x.view(B, H, d, T, S).permute(0, 1, 3, 2, 4)

    def from_time(x, d):
        return x.permute(0, 1, 3, 2, 4).reshape(B, H, d, N)

    q_bwd = from_time(torch.flip(to_time(q, D), dims=[2]), D)
    q_rot_bwd = from_time(torch.flip(to_time(q_rot, D), dims=[2]), D)
    k_bwd = from_time(_flip_and_shift(to_time(k, D), dim=2, shift_val=0.0), D)
    v_bwd = from_time(_flip_and_shift(to_time(v, D), dim=2, shift_val=0.0), D)
    k_rot_bwd = from_time(_flip_and_shift(to_time(k_rot, D), dim=2, shift_val=0.0), D)
    beta_bwd = _flip_and_shift(beta, dim=2, shift_val=0.0)
    decay_bwd = _flip_and_shift(decay, dim=2, shift_val=1.0)

    num_bwd_flipped, den_bwd_flipped = _gdn_scan_forward(
        q_bwd,
        k_bwd,
        v_bwd,
        q_rot_bwd,
        k_rot_bwd,
        beta_bwd,
        decay_bwd,
        eps=eps,
        return_components=True,
    )

    def flip_back(tensor, d):
        return torch.flip(tensor.view(B, H, d, T, S), dims=[3]).reshape(B, H, d, N)

    num_bwd = flip_back(num_bwd_flipped, D)
    den_bwd = flip_back(den_bwd_flipped, 1)
    return num_bwd, den_bwd


def _single_path_delta_scan_backward_reference(q_rot, k_rot, v, beta, decay):
    B, H, D, N = q_rot.shape
    T = beta.shape[2]
    S = N // T

    def to_time(x):
        return x.view(B, H, D, T, S).permute(0, 1, 3, 2, 4)

    def from_time(x):
        return x.permute(0, 1, 3, 2, 4).reshape(B, H, D, N)

    q_rot_bwd = from_time(torch.flip(to_time(q_rot), dims=[2]))
    k_rot_bwd = from_time(_flip_and_shift(to_time(k_rot), dim=2, shift_val=0.0))
    v_bwd = from_time(_flip_and_shift(to_time(v), dim=2, shift_val=0.0))
    beta_bwd = _flip_and_shift(beta, dim=2, shift_val=0.0)
    decay_bwd = _flip_and_shift(decay, dim=2, shift_val=1.0)

    out_bwd_flipped = _single_path_delta_scan_forward(
        q_rot_bwd,
        k_rot_bwd,
        v_bwd,
        beta_bwd,
        decay_bwd,
    )
    out_bwd = torch.flip(out_bwd_flipped.view(B, H, D, T, S), dims=[3]).reshape(
        B, H, D, N
    )
    return out_bwd


def _sana_wm_reverse_scan_impl(q_rot, k_rot, v, beta, decay, q=None, k=None):
    """Traverse the exclusive backward recurrence without flipped full videos.

    The old flip/shift cat followed by reshape materializes contiguous K/V.
    Keep that layout so cuBLAS sees the same leading dimensions. Queries can
    be selected directly from their original layout. The synthetic first
    update has zero K/V/beta and unit decay, leaving the zero state unchanged.
    Its query matmuls are retained, including their nonfinite-input behavior.
    """
    B, H, D, N = q_rot.shape
    T = beta.shape[2]
    S = N // T
    k_rot = k_rot.contiguous().view(B, H, D, T, S)
    v = v.contiguous().view(B, H, D, T, S)
    q_rot = q_rot.view(B, H, D, T, S)
    main_branch = q is not None
    if main_branch:
        q = q.view(B, H, D, T, S)
        k = k.contiguous().view(B, H, D, T, S)
    beta = beta.unsqueeze(3) if beta.ndim == 4 else beta.view(B, H, T, 1, 1)
    decay = decay.view(B, H, T, 1, 1)
    state_kv = torch.zeros(B, H, D, D, device=q_rot.device, dtype=q_rot.dtype)
    state_z = (
        torch.zeros(B, H, D, 1, device=q_rot.device, dtype=q_rot.dtype)
        if main_branch
        else None
    )
    nums, dens = [None] * T, [None] * T
    for i in range(T - 1, -1, -1):
        if i + 1 < T:
            j = i + 1
            kt, vt = k_rot[:, :, :, j], v[:, :, :, j]
            bt, gt = beta[:, :, j], decay[:, :, j]
            state_kv = state_kv * gt
            if main_branch:
                state_z = state_z * gt
            delta_v = (vt - torch.matmul(state_kv, kt)) * bt
            state_kv = state_kv + torch.matmul(delta_v, kt.transpose(-1, -2))
            if main_branch:
                key = k[:, :, :, j]
                delta_z = (1.0 - torch.matmul(state_z.transpose(-1, -2), key)) * bt
                state_z = state_z + torch.matmul(key, delta_z.transpose(-1, -2))
        nums[i] = torch.matmul(state_kv, q_rot[:, :, :, i])
        if main_branch:
            dens[i] = torch.matmul(state_z.transpose(-1, -2), q[:, :, :, i])
    num = torch.stack(nums, dim=2).permute(0, 1, 3, 2, 4).reshape(B, H, D, N)
    if not main_branch:
        return num
    den = torch.stack(dens, dim=2).permute(0, 1, 3, 2, 4).reshape(B, H, 1, N)
    return num, den


def _sana_wm_reverse_scan(q_rot, k_rot, v, beta, decay, *, reference, q=None, k=None):
    inputs = (q_rot, k_rot, v, beta, decay) + (() if q is None else (q, k))
    if (
        not _SANA_WM_GDN_REVERSE.disabled
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and all(
            x.is_cuda and x.dtype is torch.float32 and x.numel() > 0 for x in inputs
        )
    ):
        sig = (
            q is not None,
            tuple((x.shape, x.stride(), x.device, x.dtype) for x in inputs),
            torch.get_float32_matmul_precision(),
        )
        verified = _SANA_WM_GDN_REVERSE.is_verified(sig)
        if verified or not torch.cuda.is_current_stream_capturing():
            try:
                out = _sana_wm_reverse_scan_impl(q_rot, k_rot, v, beta, decay, q, k)
            except Exception as exc:
                _SANA_WM_GDN_REVERSE.on_exception(exc, logger=logger)
            else:
                if verified:
                    return out
                return _SANA_WM_GDN_REVERSE.accept_or_fallback(
                    out, reference(), sig=sig, equal=tensors_equal, logger=logger
                )
    return reference()


def _gdn_scan_cached(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_rot: torch.Tensor,
    k_rot: torch.Tensor,
    beta: torch.Tensor,
    decay: torch.Tensor,
    *,
    init_state_kv: Optional[torch.Tensor] = None,
    init_state_z: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Chunk-causal main-branch GDN scan for streaming `forward_long`.

    The forward pass seeds/returns ``(state_kv, state_z)`` so chunks stay
    continuous; the backward pass is intra-chunk and stateless. Returns
    ``(out, (state_kv, state_z))``.
    """
    (num_fwd, den_fwd), (state_kv, state_z) = _gdn_scan_forward_stateful(
        q,
        k,
        v,
        q_rot,
        k_rot,
        beta,
        decay,
        init_state_kv=init_state_kv,
        init_state_z=init_state_z,
        eps=eps,
        return_components=True,
        return_state=True,
    )

    num_bwd, den_bwd = _sana_wm_reverse_scan(
        q_rot,
        k_rot,
        v,
        beta,
        decay,
        q=q,
        k=k,
        reference=lambda: _gdn_scan_backward_reference(
            q, k, v, q_rot, k_rot, beta, decay, eps
        ),
    )
    out = (num_fwd + num_bwd) / (den_fwd + den_bwd + eps)
    return out, (state_kv, state_z)


def _single_path_delta_scan_cached(
    q_rot: torch.Tensor,
    k_rot: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    decay: torch.Tensor,
    *,
    init_state_kv: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunk-causal camera single-path delta scan for streaming `forward_long`.

    The forward pass carries ``state_kv`` across chunks; the backward pass is
    intra-chunk/stateless. Returns ``(out, state_kv)``.
    """
    out_fwd, state_kv = _single_path_delta_scan_forward_stateful(
        q_rot,
        k_rot,
        v,
        beta,
        decay,
        init_state_kv=init_state_kv,
        return_state=True,
    )

    out_bwd = _sana_wm_reverse_scan(
        q_rot,
        k_rot,
        v,
        beta,
        decay,
        reference=lambda: _single_path_delta_scan_backward_reference(
            q_rot, k_rot, v, beta, decay
        ),
    )
    return out_fwd + out_bwd, state_kv
