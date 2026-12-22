# SPDX-License-Identifier: Apache-2.0
"""Pure-PyTorch gfx950 weight and E8M0 scale preshuffle helpers (no AITER dependency)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def shuffle_weight(
    x: torch.Tensor,
    layout: tuple[int, int] = (16, 16),
    use_int4: bool = False,
    is_guinterleave: bool = False,
    gate_up: bool = False,
    pad_k_to: int = 0,
    allow_unaligned_k: bool = False,
) -> torch.Tensor:
    """Preshuffle 2D/3D weights into gfx950 MFMA tile layout."""
    x_type = x.dtype
    is_packed_fp4 = (
        hasattr(torch, "float4_e2m1fn_x2") and x_type == torch.float4_e2m1fn_x2
    )
    if is_packed_fp4:
        x = x.view(torch.uint8)

    original_k = x.shape[-1]
    if pad_k_to:
        if pad_k_to < 0:
            raise ValueError(f"pad_k_to must be non-negative, got {pad_k_to}")
        if use_int4 or is_guinterleave:
            raise NotImplementedError("pad_k_to unsupported with int4/guinterleave")
        padded_k = ((original_k + pad_k_to - 1) // pad_k_to) * pad_k_to
        if padded_k != original_k:
            x = F.pad(x.contiguous(), (0, padded_k - original_k), value=0)

    if is_guinterleave:
        experts_cnt, n_dim, k_pk = x.shape
        if gate_up:
            n_dim = n_dim // 2
        n_lane, k_pack = layout
        k_lane = 64 // n_lane
        n0 = n_dim // n_lane
        k0 = k_pk // (k_lane * k_pack)
        if gate_up:
            x_ = x.view(experts_cnt, 2, n0, n_lane, k0, k_lane, k_pack)
            x_ = x_.permute(0, 2, 1, 4, 5, 3, 6).contiguous()
        else:
            x_ = x.view(experts_cnt, n0, n_lane, k0, k_lane, k_pack)
            x_ = x_.permute(0, 1, 3, 4, 2, 5).contiguous()
        x_ = x_.view(*x.shape).contiguous().view(x_type)
        x_.is_shuffled = True
        x_.aiter_shuffle_layout = tuple(layout)
        x_.aiter_shuffle_is_guinterleave = True
        x_.gate_up_interleave = gate_up
        return x_

    in_dim, ik_dim = layout
    bk = ik_dim if is_packed_fp4 else ik_dim * 2
    k_vec = 16 // x.element_size() if not use_int4 else 32
    bn = in_dim
    if allow_unaligned_k and x.shape[-1] % bk != 0 and x.shape[-1] % k_vec == 0:
        bk = k_vec
    elif (
        allow_unaligned_k
        and x.shape[-1] % k_vec != 0
        and x.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
        and x.shape[-1] % (k_vec // 2) == 0
    ):
        k_vec //= 2
        bk = k_vec
    assert x.shape[-2] % bn == 0, f"{x.shape[-2]} % {bn} != 0"
    assert x.shape[-1] % bk == 0, f"{x.shape[-1]} % {bk} != 0"

    x_ = x.view(-1, x.shape[-2] // bn, bn, x.shape[-1] // bk, bk // k_vec, k_vec)
    x_ = x_.permute(0, 1, 3, 4, 2, 5).contiguous().view(*x.shape).view(x_type)
    x_.is_shuffled = True
    x_.aiter_shuffle_layout = tuple(layout)
    x_.aiter_shuffle_is_guinterleave = False
    if pad_k_to:
        x_.aiter_original_k = original_k
        x_.aiter_padded_k = x.shape[-1]
    return x_


def shuffle_scale(
    src: torch.Tensor,
    experts_cnt: int | None = None,
    is_guinterleave: bool = False,
    gate_up: bool = False,
) -> torch.Tensor:
    """Preshuffle 2D E8M0 block scales for gfx950 MFMA MXFP8/MXFP4 kernels."""
    if src is None or src.dtype == torch.float32:
        return src
    assert src.ndim == 2, "scale must be a 2D tensor"

    if not is_guinterleave:
        m, n = src.shape
        scale_padded = torch.empty(
            (m + 255) // 256 * 256,
            (n + 7) // 8 * 8,
            dtype=src.dtype,
            device=src.device,
        )
        if scale_padded.element_size() == 1:
            scale_padded.view(torch.uint8).fill_(0x7F)
        else:
            scale_padded.fill_(1.0)
        scale_padded[:m, :n] = src
        sm, sn = scale_padded.shape
        scale = scale_padded.view(sm // 32, 2, 16, sn // 8, 2, 4)
        scale = scale.permute(0, 3, 5, 2, 4, 1).contiguous()
        return scale.view(sm, sn)

    if experts_cnt is None:
        raise ValueError("experts_cnt is required when is_guinterleave=True")

    n_experts, k_ = src.shape
    if k_ % 8 != 0:
        k_padded = (k_ + 7) // 8 * 8
        scale_padded = torch.empty(
            n_experts, k_padded, dtype=src.dtype, device=src.device
        )
        if scale_padded.element_size() == 1:
            scale_padded.view(torch.uint8).fill_(0x7F)
        else:
            scale_padded.fill_(1)
        scale_padded[:, :k_] = src
        src = scale_padded
        k_ = k_padded

    n_ = n_experts // experts_cnt
    k_pack, n_pack, n_lane = 2, 2, 16
    k_lane = 64 // n_lane  # 4
    k1 = k_ // k_pack // k_lane
    n1 = n_ // n_lane // n_pack
    assert 32 * k_ * k_pack * k_lane >= 256
    if gate_up:
        shfl_scale = src.view(experts_cnt, n_pack, n1, n_lane, k1, k_pack, k_lane)
        shfl_scale = shfl_scale.permute(0, 2, 4, 6, 3, 5, 1).contiguous()
    else:
        shfl_scale = src.view(experts_cnt, n1, n_pack, n_lane, k1, k_pack, k_lane)
        shfl_scale = shfl_scale.permute(0, 1, 4, 6, 3, 5, 2).contiguous()
    out = shfl_scale.view(*src.shape).contiguous()
    out.gate_up_interleave = gate_up
    return out


def shuffle_scale_a16w4(
    src: torch.Tensor, experts_cnt: int, gate_up: bool
) -> torch.Tensor:
    return shuffle_scale(
        src, experts_cnt=experts_cnt, is_guinterleave=True, gate_up=gate_up
    )


def e8m0_shuffle(scale: torch.Tensor) -> torch.Tensor:
    return shuffle_scale(scale)
