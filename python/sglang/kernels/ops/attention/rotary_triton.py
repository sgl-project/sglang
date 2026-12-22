"""Triton JIT kernels for multimodal rotary positional embeddings."""

from __future__ import annotations

from typing import List

import torch
import triton
import triton.language as tl


@triton.jit
def _native_bf16_rope_tensor(
    x_ptr,
    out_ptr,
    row,
    stride: tl.constexpr,
    heads: tl.constexpr,
    cos,
    sin,
    HD: tl.constexpr,
    RD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK)
    dim = offsets % HD
    mask = offsets < heads * HD
    x = tl.load(x_ptr + row * stride + offsets, mask=mask, other=0).to(tl.float32)
    partner_dim = tl.where(dim < RD // 2, dim + RD // 2, dim - RD // 2)
    partner = tl.load(
        x_ptr + row * stride + offsets - dim + partner_dim,
        mask=mask & (dim < RD),
        other=0,
    ).to(tl.float32)
    # utils.apply_rotary_emb is eager BF16: EACH product rounds before add/sub.
    # A fp32 FMA (or rounding only the output) is a different contract.
    a = (x * cos).to(tl.bfloat16).to(tl.float32)
    b = (partner * sin).to(tl.bfloat16).to(tl.float32)
    rotated = tl.where(dim < RD // 2, a - b, a + b)
    tl.store(
        out_ptr + row * heads * HD + offsets, tl.where(dim < RD, rotated, x), mask=mask
    )


@triton.jit
def _native_bf16_rope(
    Q,
    K,
    QOut,
    KOut,
    Cache,
    Positions,
    QS: tl.constexpr,
    KS: tl.constexpr,
    PS: tl.constexpr,
    QH: tl.constexpr,
    KH: tl.constexpr,
    HD: tl.constexpr,
    RD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    pos = tl.load(Positions + row * PS)
    lane = tl.arange(0, BLOCK) % HD % (RD // 2)
    cos = tl.load(Cache + pos * RD + lane).to(tl.bfloat16).to(tl.float32)
    sin = tl.load(Cache + pos * RD + RD // 2 + lane).to(tl.bfloat16).to(tl.float32)
    if QH:
        _native_bf16_rope_tensor(Q, QOut, row, QS, QH, cos, sin, HD, RD, BLOCK)
    _native_bf16_rope_tensor(K, KOut, row, KS, KH, cos, sin, HD, RD, BLOCK)


def native_bf16_rope(
    positions: torch.Tensor,
    query: torch.Tensor | None,
    key: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    head_size: int = 256,
    rotary_dim: int = 64,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Text-only neox RoPE with eager BF16 product rounding, optionally K-only.

    CUDA BF16 [tokens, heads * 256], rotary_dim=64; rows may be strided.
    Inputs are not modified. Outputs are contiguous, as in MRoPE.forward_native.
    No attention-backend or block/verify-width assumption is made.
    """
    assert head_size == 256 and rotary_dim == 64
    assert positions.ndim == 1 and positions.dtype in (torch.int32, torch.int64)
    assert cos_sin_cache.is_contiguous() and cos_sin_cache.shape[1] == rotary_dim
    assert cos_sin_cache.device == key.device == positions.device
    for x in (key,) if query is None else (query, key):
        assert x.is_cuda and x.dtype == torch.bfloat16 and x.ndim == 2
        assert x.shape[0] == positions.numel() and x.shape[1] % head_size == 0
        assert x.stride(1) == 1 and x.device == key.device
    qh = 0 if query is None else query.shape[1] // head_size
    kh = key.shape[1] // head_size
    q_out = (
        None
        if query is None
        else torch.empty_like(query, memory_format=torch.contiguous_format)
    )
    k_out = torch.empty_like(key, memory_format=torch.contiguous_format)
    if key.shape[0]:
        _native_bf16_rope[(key.shape[0],)](
            query,
            key,
            q_out,
            k_out,
            cos_sin_cache,
            positions,
            0 if query is None else query.stride(0),
            key.stride(0),
            positions.stride(0),
            qh,
            kh,
            head_size,
            rotary_dim,
            triton.next_power_of_2(max(qh, kh) * head_size),
            enable_fp_fusion=False,
        )
    return q_out, k_out


@triton.jit
def _triton_mrope_forward_fused(
    q_ptr,
    k_ptr,
    cos_sin_cache_ptr,
    positions_ptr,
    q_stride,
    k_stride,
    positions_stride,
    n_qh: tl.constexpr,
    n_kh: tl.constexpr,
    hd: tl.constexpr,
    rd: tl.constexpr,
    pad_n_qh: tl.constexpr,
    pad_n_kh: tl.constexpr,
    pad_rd: tl.constexpr,
    mrope_section_t: tl.constexpr,
    mrope_section_h: tl.constexpr,
    mrope_section_w: tl.constexpr,
    is_interleaved: tl.constexpr,
    is_neox_style: tl.constexpr,
    use_axis_map: tl.constexpr,
    axis_map_ptr,
):
    pid = tl.program_id(0)
    q_ptr = q_ptr + pid * q_stride
    k_ptr = k_ptr + pid * k_stride
    half_rd = rd // 2
    cos_offsets = tl.arange(0, pad_rd // 2)
    valid_rd = cos_offsets < half_rd
    if use_axis_map:
        axis = tl.load(axis_map_ptr + cos_offsets, mask=valid_rd, other=0)
        pos = tl.load(
            positions_ptr + axis * positions_stride + pid, mask=valid_rd, other=0
        ).to(tl.int64)
        cos_row = tl.load(
            cos_sin_cache_ptr + pos * rd + cos_offsets, mask=valid_rd, other=0
        )
        sin_row = tl.load(
            cos_sin_cache_ptr + pos * rd + half_rd + cos_offsets,
            mask=valid_rd,
            other=0,
        )
    else:
        t = tl.load(positions_ptr + 0 * positions_stride + pid)
        h = tl.load(positions_ptr + 1 * positions_stride + pid)
        w = tl.load(positions_ptr + 2 * positions_stride + pid)
        t_cos = cos_sin_cache_ptr + t * rd
        h_cos = cos_sin_cache_ptr + h * rd
        w_cos = cos_sin_cache_ptr + w * rd
        t_sin = t_cos + half_rd
        h_sin = h_cos + half_rd
        w_sin = w_cos + half_rd
        if is_interleaved:
            h_mask = (
                ((cos_offsets % 3) == 1)
                & (cos_offsets < 3 * mrope_section_h)
                & valid_rd
            )
            w_mask = (
                ((cos_offsets % 3) == 2)
                & (cos_offsets < 3 * mrope_section_w)
                & valid_rd
            )
            t_mask = ~(h_mask | w_mask) & valid_rd
        else:
            t_end = mrope_section_t
            h_end = t_end + mrope_section_h
            t_mask = (cos_offsets < mrope_section_t) & valid_rd
            h_mask = (t_end <= cos_offsets) & (cos_offsets < h_end) & valid_rd
            w_mask = (h_end <= cos_offsets) & valid_rd
        t_cos_row = tl.load(t_cos + cos_offsets, mask=t_mask, other=0)
        t_sin_row = tl.load(t_sin + cos_offsets, mask=t_mask, other=0)
        h_cos_row = tl.load(h_cos + cos_offsets, mask=h_mask, other=0)
        h_sin_row = tl.load(h_sin + cos_offsets, mask=h_mask, other=0)
        w_cos_row = tl.load(w_cos + cos_offsets, mask=w_mask, other=0)
        w_sin_row = tl.load(w_sin + cos_offsets, mask=w_mask, other=0)
        cos_row = t_cos_row + h_cos_row + w_cos_row
        sin_row = t_sin_row + h_sin_row + w_sin_row
    if is_neox_style:
        fhq = tl.arange(0, pad_n_qh)[:, None] * hd + cos_offsets[None, :]
        fhk = tl.arange(0, pad_n_kh)[:, None] * hd + cos_offsets[None, :]
        fqm = (tl.arange(0, pad_n_qh)[:, None] < n_qh) & valid_rd[None, :]
        fkm = (tl.arange(0, pad_n_kh)[:, None] < n_kh) & valid_rd[None, :]
        q1 = tl.load(q_ptr + fhq, mask=fqm, other=0).to(sin_row.dtype)
        k1 = tl.load(k_ptr + fhk, mask=fkm, other=0).to(sin_row.dtype)
        shq = fhq + half_rd
        shk = fhk + half_rd
        q2 = tl.load(q_ptr + shq, mask=fqm, other=0).to(sin_row.dtype)
        k2 = tl.load(k_ptr + shk, mask=fkm, other=0).to(sin_row.dtype)
        tl.store(q_ptr + fhq, q1 * cos_row - q2 * sin_row, mask=fqm)
        tl.store(q_ptr + shq, q2 * cos_row + q1 * sin_row, mask=fqm)
        tl.store(k_ptr + fhk, k1 * cos_row - k2 * sin_row, mask=fkm)
        tl.store(k_ptr + shk, k2 * cos_row + k1 * sin_row, mask=fkm)
    else:
        bq = tl.arange(0, pad_n_qh)[:, None] * hd
        bk = tl.arange(0, pad_n_kh)[:, None] * hd
        ei = 2 * cos_offsets[None, :]
        oi = ei + 1
        im = valid_rd[None, :]
        qm = (tl.arange(0, pad_n_qh)[:, None] < n_qh) & im
        km = (tl.arange(0, pad_n_kh)[:, None] < n_kh) & im
        qe = tl.load(q_ptr + bq + ei, mask=qm, other=0).to(sin_row.dtype)
        qo = tl.load(q_ptr + bq + oi, mask=qm, other=0).to(sin_row.dtype)
        ke = tl.load(k_ptr + bk + ei, mask=km, other=0).to(sin_row.dtype)
        ko = tl.load(k_ptr + bk + oi, mask=km, other=0).to(sin_row.dtype)
        tl.store(q_ptr + bq + ei, qe * cos_row - qo * sin_row, mask=qm)
        tl.store(q_ptr + bq + oi, qo * cos_row + qe * sin_row, mask=qm)
        tl.store(k_ptr + bk + ei, ke * cos_row - ko * sin_row, mask=km)
        tl.store(k_ptr + bk + oi, ko * cos_row + ke * sin_row, mask=km)


def triton_mrope_fused(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    mrope_section: List[int],
    head_size: int,
    rotary_dim: int,
    mrope_interleaved: bool,
    mrope_interleaved_glm: bool,
    is_neox_style: bool,
    axis_map: torch.Tensor | None = None,
) -> None:
    num_tokens, n_q_dim = q.shape
    n_k_dim = k.shape[1]
    n_qh = n_q_dim // head_size
    n_kh = n_k_dim // head_size
    pad_n_qh = triton.next_power_of_2(n_qh)
    pad_n_kh = triton.next_power_of_2(n_kh)
    pad_rd = triton.next_power_of_2(rotary_dim)
    _triton_mrope_forward_fused[(num_tokens,)](
        q,
        k,
        cos_sin_cache,
        positions,
        q.stride(0),
        k.stride(0),
        positions.stride(0),
        n_qh,
        n_kh,
        head_size,
        rotary_dim,
        pad_n_qh,
        pad_n_kh,
        pad_rd,
        mrope_section[0],
        mrope_section[1],
        mrope_section[2],
        mrope_interleaved,
        is_neox_style,
        axis_map is not None,
        axis_map,
    )


@triton.jit
def _triton_ernie45_rope_qk_fused(
    q_ptr,
    k_ptr,
    cos_sin_cache_ptr,
    positions_ptr,
    q_stride0: tl.constexpr,
    k_stride0: tl.constexpr,
    pos_stride0: tl.constexpr,
    n_qh: tl.constexpr,
    n_kh: tl.constexpr,
    hd: tl.constexpr,
    rd: tl.constexpr,
    pad_n_qh: tl.constexpr,
    pad_n_kh: tl.constexpr,
    pad_hd: tl.constexpr,
    section_hw: tl.constexpr,
    is_neox_style: tl.constexpr,
    match_cuda_rope: tl.constexpr,
):
    pid = tl.program_id(0)
    q_ptr = q_ptr + pid * q_stride0
    k_ptr = k_ptr + pid * k_stride0
    half_rd = rd // 2
    tpos = tl.load(positions_ptr + 0 * pos_stride0 + pid).to(tl.int32)
    hpos = tl.load(positions_ptr + 1 * pos_stride0 + pid).to(tl.int32)
    wpos = tl.load(positions_ptr + 2 * pos_stride0 + pid).to(tl.int32)
    ridx = tl.arange(0, pad_hd // 2)
    rmask = ridx < half_rd
    use_hw = ridx < section_hw
    use_h = (ridx & 1) == 0
    pos = tl.where(use_hw, tl.where(use_h, hpos, wpos), tpos)
    cos = tl.load(cos_sin_cache_ptr + pos * rd + ridx, mask=rmask, other=0.0)
    sin = tl.load(
        cos_sin_cache_ptr + pos * rd + (ridx + half_rd), mask=rmask, other=0.0
    )
    if is_neox_style:
        qh = tl.arange(0, pad_n_qh)[:, None]
        kh = tl.arange(0, pad_n_kh)[:, None]
        d = tl.arange(0, pad_hd // 2)[None, :]
        qm = (qh < n_qh) & (d < half_rd)
        km = (kh < n_kh) & (d < half_rd)
        qo0 = qh * hd + d
        ko0 = kh * hd + d
        qo1 = qo0 + half_rd
        ko1 = ko0 + half_rd
        q0 = tl.load(q_ptr + qo0, mask=qm, other=0.0).to(cos.dtype)
        q1 = tl.load(q_ptr + qo1, mask=qm, other=0.0).to(cos.dtype)
        k0 = tl.load(k_ptr + ko0, mask=km, other=0.0).to(cos.dtype)
        k1 = tl.load(k_ptr + ko1, mask=km, other=0.0).to(cos.dtype)
        cb = cos[None, :]
        sb = sin[None, :]
        if match_cuda_rope:
            # Contract like the CUDA rope kernel: fma(x, cos, -(y*sin)) and
            # fma(y, cos, x*sin); other orders can cross a BF16 rounding boundary.
            tl.store(q_ptr + qo0, tl.fma(q0, cb, -(q1 * sb)), mask=qm)
            tl.store(q_ptr + qo1, tl.fma(q1, cb, q0 * sb), mask=qm)
            tl.store(k_ptr + ko0, tl.fma(k0, cb, -(k1 * sb)), mask=km)
            tl.store(k_ptr + ko1, tl.fma(k1, cb, k0 * sb), mask=km)
        else:
            tl.store(q_ptr + qo0, q0 * cb - q1 * sb, mask=qm)
            tl.store(q_ptr + qo1, q1 * cb + q0 * sb, mask=qm)
            tl.store(k_ptr + ko0, k0 * cb - k1 * sb, mask=km)
            tl.store(k_ptr + ko1, k1 * cb + k0 * sb, mask=km)
    else:
        qh = tl.arange(0, pad_n_qh)[:, None]
        kh = tl.arange(0, pad_n_kh)[:, None]
        p = tl.arange(0, pad_hd // 2)[None, :]
        qm = (qh < n_qh) & (p < half_rd)
        km = (kh < n_kh) & (p < half_rd)
        even = 2 * p
        odd = even + 1
        qe = tl.load(q_ptr + qh * hd + even, mask=qm, other=0.0).to(cos.dtype)
        qo = tl.load(q_ptr + qh * hd + odd, mask=qm, other=0.0).to(cos.dtype)
        ke = tl.load(k_ptr + kh * hd + even, mask=km, other=0.0).to(cos.dtype)
        ko = tl.load(k_ptr + kh * hd + odd, mask=km, other=0.0).to(cos.dtype)
        cb = cos[None, :]
        sb = sin[None, :]
        if match_cuda_rope:
            tl.store(q_ptr + qh * hd + even, tl.fma(qe, cb, -(qo * sb)), mask=qm)
            tl.store(q_ptr + qh * hd + odd, tl.fma(qo, cb, qe * sb), mask=qm)
            tl.store(k_ptr + kh * hd + even, tl.fma(ke, cb, -(ko * sb)), mask=km)
            tl.store(k_ptr + kh * hd + odd, tl.fma(ko, cb, ke * sb), mask=km)
        else:
            tl.store(q_ptr + qh * hd + even, qe * cb - qo * sb, mask=qm)
            tl.store(q_ptr + qh * hd + odd, qo * cb + qe * sb, mask=qm)
            tl.store(k_ptr + kh * hd + even, ke * cb - ko * sb, mask=km)
            tl.store(k_ptr + kh * hd + odd, ko * cb + ke * sb, mask=km)


def triton_ernie45_rope_fused_inplace(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    mrope_section: list,
    head_size: int,
    rotary_dim: int,
    is_neox_style: bool,
    match_cuda_rope: bool = False,
) -> None:
    num_tokens = q.shape[0]
    n_qh = q.shape[1] // head_size
    n_kh = k.shape[1] // head_size
    rd = rotary_dim
    section_h, section_w, section_t = mrope_section
    assert section_h == section_w, "Ernie4.5 layout assumes section_h == section_w"
    assert section_h + section_w + section_t == rd // 2
    if cos_sin_cache.device != q.device:
        cos_sin_cache = cos_sin_cache.to(device=q.device)
    # Empty Q/K views enable key-only rotation; Triton still needs a nonzero tile.
    pad_n_qh = max(1, triton.next_power_of_2(n_qh))
    pad_n_kh = max(1, triton.next_power_of_2(n_kh))
    pad_hd = triton.next_power_of_2(head_size)
    num_warps = 4 if (pad_n_qh * pad_hd) <= 8192 else 8
    _triton_ernie45_rope_qk_fused[(num_tokens,)](
        q,
        k,
        cos_sin_cache,
        positions,
        q.stride(0),
        k.stride(0),
        positions.stride(0),
        n_qh=n_qh,
        n_kh=n_kh,
        hd=head_size,
        rd=rd,
        pad_n_qh=pad_n_qh,
        pad_n_kh=pad_n_kh,
        pad_hd=pad_hd,
        section_hw=section_h + section_w,
        is_neox_style=is_neox_style,
        match_cuda_rope=match_cuda_rope,
        num_warps=num_warps,
    )
