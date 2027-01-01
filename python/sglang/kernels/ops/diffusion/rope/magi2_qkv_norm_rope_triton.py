# SPDX-License-Identifier: Apache-2.0
"""Fused Triton kernel for MAGI-2-Base Q/K modality RMSNorm + inv_perm + partial RoPE + V gather.

Replaces the entire eager QKV post-projection chain in ``magi2_base.py:_Attention``:
  - ``q_norm(q, ids, out_dtype=fp32)[inv_perm] -> apply_partial_rope -> bf16``
  - ``k_norm(k, ids, out_dtype=fp32)[inv_perm] -> apply_partial_rope -> bf16``
  - ``v[inv_perm]``
  - AND when ``pack_ulysses_world_size > 1``, writes directly into the destination-major
    GQA packed all-to-all send buffer ``[W, T, H_q/W + 2 * H_kv/W, D]`` so all three
    tensors cross Ulysses in ONE collective with zero pre-A2A transpose copies.

Portable across NVIDIA CUDA and AMD ROCm (HIP).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _head_rstd(x, eps, HEADS: tl.constexpr, D: tl.constexpr, CUDA_ORDER: tl.constexpr):
    if CUDA_ORDER:
        # Match torch.mean on a contiguous 128-wide row: each lane first
        # accumulates its four adjacent values, then the warp reduces them.
        ac, bd = tl.split(tl.reshape(x * x, (HEADS, 32, 2, 2)))
        a, c = tl.split(ac)
        b, d = tl.split(bd)
        total = tl.sum(((a + b) + c) + d, axis=1)
    elif D == 128:
        # Explicit pairwise binary tree reduction over D=128 makes FP32
        # summation 100% invariant to HEADS (BLOCK_HQ / BLOCK_HKV) and
        # num_warps on ROCm wave64, ensuring bit-exact (0-ULP) parity between
        # packed/unpacked and per-group direct-to-SDMA kernels.
        s = x * x
        a, b = tl.split(tl.reshape(s, (HEADS, 64, 2)))
        s = a + b
        a, b = tl.split(tl.reshape(s, (HEADS, 32, 2)))
        s = a + b
        a, b = tl.split(tl.reshape(s, (HEADS, 16, 2)))
        s = a + b
        a, b = tl.split(tl.reshape(s, (HEADS, 8, 2)))
        s = a + b
        a, b = tl.split(tl.reshape(s, (HEADS, 4, 2)))
        s = a + b
        a, b = tl.split(tl.reshape(s, (HEADS, 2, 2)))
        s = a + b
        a, b = tl.split(s)
        total = a + b
    else:
        total = tl.sum(x * x, axis=1)
    return tl.rsqrt(total * (1.0 / D) + eps)


@triton.jit
def _rank_token(WORLD_SIZE: tl.constexpr, SWAP_GRID: tl.constexpr):
    if SWAP_GRID:
        # Flatten (grid_r, tokens) into 1D grid.x so tokens > 65,535 never hits
        # HIP's maxGridSize[1] == 65,535 cap while preserving L2 dispatch order.
        pid = tl.program_id(0).to(tl.int64)
        r = pid % WORLD_SIZE
        dst_t = pid // WORLD_SIZE
    else:
        dst_t = tl.program_id(0).to(tl.int64)
        r = tl.program_id(1).to(tl.int64)

    return r, dst_t


@triton.jit
def _rope_token(
    dst_t,
    inv_perm_ptr,
    ids_ptr,
    cos_ptr,
    sin_ptr,
    HAS_INV_PERM: tl.constexpr,
    NUM_MODALITY: tl.constexpr,
    D: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    # Look up modality in source order, but use the destination position for RoPE.
    src_t = tl.load(inv_perm_ptr + dst_t).to(tl.int64) if HAS_INV_PERM else dst_t
    mod = tl.load(ids_ptr + src_t).to(tl.int64) if NUM_MODALITY > 1 else 0
    HALF: tl.constexpr = ROTARY_DIM // 2
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D
    lo = d_offs < HALF
    hi = (d_offs >= HALF) & (d_offs < ROTARY_DIM)
    rot_mask = d_offs < ROTARY_DIM
    angle_idx = tl.where(lo, d_offs, tl.where(hi, d_offs - HALF, 0))
    partner = tl.where(lo, d_offs + HALF, tl.where(hi, d_offs - HALF, d_offs))

    cos_row = cos_ptr + dst_t * HALF
    sin_row = sin_ptr + dst_t * HALF
    cos_d = tl.load(cos_row + angle_idx, mask=rot_mask, other=0.0).to(tl.float32)
    sin_d = tl.load(sin_row + angle_idx, mask=rot_mask, other=0.0).to(tl.float32)

    return src_t, d_offs, d_mask, (mod * D, partner, lo, hi, cos_d, sin_d)


@triton.jit
def _norm_weight(w_ptr, d_offs, d_mask, rope):
    base = w_ptr + rope[0]
    w_d = tl.load(base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    w_p = tl.load(base + rope[1], mask=d_mask, other=0.0).to(tl.float32)
    return w_d, w_p


@triton.jit
def _norm_rope(
    ptr,
    mask,
    d_offs,
    rope,
    weights,
    eps,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    CUDA_ORDER: tl.constexpr,
):
    _, partner, lo, hi, cos_d, sin_d = rope
    w_d, w_p = weights
    x_d = tl.load(ptr + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
    x_p = tl.load(ptr + partner[None, :], mask=mask, other=0.0).to(tl.float32)
    rstd = _head_rstd(x_d, eps, HEADS, D, CUDA_ORDER)
    y = (x_d * rstd[:, None]) * w_d[None, :]
    yp = (x_p * rstd[:, None]) * w_p[None, :]
    return tl.where(
        lo[None, :],
        y * cos_d[None, :] - yp * sin_d[None, :],
        tl.where(hi[None, :], y * cos_d[None, :] + yp * sin_d[None, :], y),
    )


@triton.jit(do_not_specialize=["T"])
def _magi2_qkv_norm_rope_pack_kernel(
    qkv_ptr,
    qw_ptr,
    kw_ptr,
    ids_ptr,
    cos_ptr,
    sin_ptr,
    inv_perm_ptr,
    pack_out_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    T,
    qkv_stride_t,
    q_eps,
    k_eps,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    D: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    NUM_MODALITY: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    PACKED: tl.constexpr,
    HAS_INV_PERM: tl.constexpr,
    BLOCK_HQ: tl.constexpr,
    BLOCK_HKV: tl.constexpr,
    BLOCK_D: tl.constexpr,
    CUDA_ORDER: tl.constexpr,
    SWAP_GRID: tl.constexpr = False,
):
    """Process one destination token ``dst_t`` and one Ulysses rank slice ``r``."""
    r, dst_t = _rank_token(WORLD_SIZE, SWAP_GRID)
    src_t, d_offs, d_mask, rope = _rope_token(
        dst_t,
        inv_perm_ptr,
        ids_ptr,
        cos_ptr,
        sin_ptr,
        HAS_INV_PERM,
        NUM_MODALITY,
        D,
        ROTARY_DIM,
        BLOCK_D,
    )
    qw = _norm_weight(qw_ptr, d_offs, d_mask, rope)
    kw = _norm_weight(kw_ptr, d_offs, d_mask, rope)

    H_Q_LOCAL: tl.constexpr = H_Q // WORLD_SIZE
    H_KV_LOCAL: tl.constexpr = H_KV // WORLD_SIZE
    PACK_HEADS: tl.constexpr = H_Q_LOCAL + 2 * H_KV_LOCAL

    src_row = qkv_ptr + src_t * qkv_stride_t
    pack_row = pack_out_ptr + (r * T + dst_t) * (PACK_HEADS * D)
    r_hq_base = (r * H_Q_LOCAL).to(tl.int32)
    r_hkv_base = (r * H_KV_LOCAL).to(tl.int32)

    # 1. Q heads: RMSNorm + partial RoPE -> BF16
    hq_step = tl.arange(0, BLOCK_HQ)
    for hq_cur in tl.static_range(0, H_Q_LOCAL, BLOCK_HQ):
        hl = hq_cur + hq_step
        hl_mask = hl < H_Q_LOCAL
        gh = r_hq_base + hl
        q_in_base = src_row + gh[:, None] * D
        mask = hl_mask[:, None] & d_mask[None, :]

        q_rot = _norm_rope(
            q_in_base, mask, d_offs, rope, qw, q_eps, BLOCK_HQ, D, CUDA_ORDER
        )
        if PACKED:
            tl.store(
                pack_row + hl[:, None] * D + d_offs[None, :],
                q_rot.to(pack_out_ptr.dtype.element_ty),
                mask=mask,
            )
        else:
            q_row = q_out_ptr + dst_t * (H_Q * D)
            tl.store(
                q_row + gh[:, None] * D + d_offs[None, :],
                q_rot.to(q_out_ptr.dtype.element_ty),
                mask=mask,
            )

    # 2. K heads: RMSNorm + partial RoPE -> BF16
    # 3. V heads: direct gather -> BF16
    hkv_step = tl.arange(0, BLOCK_HKV)
    k_col_offset: tl.constexpr = H_Q * D
    v_col_offset: tl.constexpr = (H_Q + H_KV) * D
    for hkv_cur in tl.static_range(0, H_KV_LOCAL, BLOCK_HKV):
        kvl = hkv_cur + hkv_step
        kvl_mask = kvl < H_KV_LOCAL
        gkv = r_hkv_base + kvl
        mask = kvl_mask[:, None] & d_mask[None, :]

        k_in_base = src_row + k_col_offset + gkv[:, None] * D
        k_rot = _norm_rope(
            k_in_base, mask, d_offs, rope, kw, k_eps, BLOCK_HKV, D, CUDA_ORDER
        )

        v_val = tl.load(
            src_row + v_col_offset + gkv[:, None] * D + d_offs[None, :],
            mask=mask,
            other=0.0,
        )

        if PACKED:
            tl.store(
                pack_row + (H_Q_LOCAL + kvl)[:, None] * D + d_offs[None, :],
                k_rot.to(pack_out_ptr.dtype.element_ty),
                mask=mask,
            )
            tl.store(
                pack_row
                + (H_Q_LOCAL + H_KV_LOCAL + kvl)[:, None] * D
                + d_offs[None, :],
                v_val.to(pack_out_ptr.dtype.element_ty),
                mask=mask,
            )
        else:
            k_row = k_out_ptr + dst_t * (H_KV * D)
            v_row = v_out_ptr + dst_t * (H_KV * D)
            tl.store(
                k_row + gkv[:, None] * D + d_offs[None, :],
                k_rot.to(k_out_ptr.dtype.element_ty),
                mask=mask,
            )
            tl.store(
                v_row + gkv[:, None] * D + d_offs[None, :],
                v_val.to(v_out_ptr.dtype.element_ty),
                mask=mask,
            )


def magi2_qkv_norm_rope_perm(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    modality_ids: torch.Tensor | None = None,
    inv_perm: torch.Tensor | None = None,
    num_modality: int = 1,
    q_eps: float = 1e-6,
    k_eps: float = 1e-6,
    pack_ulysses_world_size: int = 1,
    pack_out: torch.Tensor | None = None,
    cuda_order: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Q/K modality RMSNorm + inv_perm + partial RoPE + V gather (+ optional Ulysses GQA pack)."""
    if qkv.ndim != 2:
        raise ValueError(
            f"Expected 2D qkv [T, (H_q + 2*H_kv)*D], got {tuple(qkv.shape)}"
        )
    qkv, cos, sin, inv_perm = _rope_inputs(qkv.contiguous(), cos, sin, inv_perm)

    if cuda_order and head_dim != 128:
        raise ValueError("CUDA ordered reduction requires head_dim=128")
    tokens = qkv.shape[0]
    rotary_dim = cos.shape[-1] * 2
    if rotary_dim > head_dim:
        raise ValueError(f"rotary_dim {rotary_dim} exceeds head_dim {head_dim}")

    eff_mod, (eff_qw, eff_kw), eff_ids = _prepare_modality_weights(
        (q_weight, k_weight), modality_ids, num_modality, head_dim
    )

    packed = pack_ulysses_world_size > 1
    if packed:
        if (
            num_heads % pack_ulysses_world_size
            or num_kv_heads % pack_ulysses_world_size
        ):
            raise ValueError(
                f"pack_ulysses_world_size={pack_ulysses_world_size} must divide "
                f"num_heads={num_heads} and num_kv_heads={num_kv_heads}"
            )
        pack_heads = (num_heads + 2 * num_kv_heads) // pack_ulysses_world_size
        expected_shape = (pack_ulysses_world_size, tokens, pack_heads, head_dim)
        if pack_out is not None:
            out_buf = pack_out
        else:
            out_buf = torch.empty(expected_shape, dtype=qkv.dtype, device=qkv.device)
        q_out = k_out = v_out = out_buf
        grid_r = pack_ulysses_world_size
    else:
        q_out = torch.empty(
            (1, tokens, num_heads, head_dim), dtype=qkv.dtype, device=qkv.device
        )
        k_out = torch.empty(
            (1, tokens, num_kv_heads, head_dim), dtype=qkv.dtype, device=qkv.device
        )
        v_out = torch.empty(
            (1, tokens, num_kv_heads, head_dim), dtype=qkv.dtype, device=qkv.device
        )
        out_buf = q_out
        grid_r = 1
        # On ROCm (MI355X), GR=4 with swapped (grid_r, tokens) grid and NW=2
        # maximizes L2 reuse of cos/sin/inv_perm/weights (4.74 TB/s vs 3.97 TB/s).
        cands = (
            (4, 8, 2)
            if (torch.version.hip is not None and not cuda_order)
            else (8, 4, 2)
        )
        for cand in cands:
            if num_heads % cand == 0 and num_kv_heads % cand == 0:
                grid_r = cand
                break

    if tokens == 0:
        return out_buf if packed else (q_out, k_out, v_out)

    h_q_local = num_heads // grid_r
    h_kv_local = num_kv_heads // grid_r
    if cuda_order:
        # One warp per head keeps the exact 32-lane torch.mean warp-shuffle tree
        # while capping block_hq=2 eliminates register spills (+33-53% faster).
        block_hq = min(2, triton.next_power_of_2(h_q_local))
        block_hkv = min(block_hq, triton.next_power_of_2(h_kv_local))
    else:
        block_hq = min(8, triton.next_power_of_2(h_q_local))
        block_hkv = min(8, triton.next_power_of_2(h_kv_local))
    block_d = triton.next_power_of_2(head_dim)
    swap_grid = torch.version.hip is not None and not cuda_order
    grid = (grid_r * tokens,) if swap_grid else (tokens, grid_r)

    _magi2_qkv_norm_rope_pack_kernel[grid](
        qkv,
        eff_qw,
        eff_kw,
        eff_ids if eff_mod > 1 else qkv,
        cos,
        sin,
        inv_perm if inv_perm is not None else qkv,
        out_buf,
        q_out,
        k_out,
        v_out,
        tokens,
        qkv.stride(0),
        float(q_eps),
        float(k_eps),
        H_Q=num_heads,
        H_KV=num_kv_heads,
        D=head_dim,
        ROTARY_DIM=rotary_dim,
        NUM_MODALITY=eff_mod,
        WORLD_SIZE=grid_r,
        PACKED=packed,
        HAS_INV_PERM=inv_perm is not None,
        BLOCK_HQ=block_hq,
        BLOCK_HKV=block_hkv,
        BLOCK_D=block_d,
        CUDA_ORDER=cuda_order,
        SWAP_GRID=swap_grid,
        num_warps=block_hq if cuda_order else (2 if block_hq * block_d <= 1024 else 4),
        enable_fp_fusion=False,
    )
    return out_buf if packed else (q_out, k_out, v_out)


@triton.jit(do_not_specialize=["T", "kv_stride_t", "k_col_offset", "v_col_offset"])
def _magi2_kv_norm_rope_to_sdma_kernel(
    kv_ptr,
    kw_ptr,
    ids_ptr,
    cos_ptr,
    sin_ptr,
    inv_perm_ptr,
    k_send_ptr,
    v_send_ptr,
    own_k_ptr,
    own_v_ptr,
    T,
    kv_stride_t,
    k_col_offset,
    v_col_offset,
    k_eps,
    WORLD: tl.constexpr,
    H_KV_LOCAL: tl.constexpr,
    KV_H0: tl.constexpr,
    KVC: tl.constexpr,
    D: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    NUM_MODALITY: tl.constexpr,
    LOCAL_RANK: tl.constexpr,
    HAS_INV_PERM: tl.constexpr,
    BLOCK_HKV: tl.constexpr,
    BLOCK_D: tl.constexpr,
    CUDA_ORDER: tl.constexpr,
    SWAP_GRID: tl.constexpr,
):
    """Fused K modality RMSNorm + partial RoPE + V gather written directly to
    SDMA peer send buffers (``r != LOCAL_RANK``) and local receive slots
    (``r == LOCAL_RANK``)."""
    r, dst_t = _rank_token(WORLD, SWAP_GRID)
    T_i64 = T.to(tl.int64)
    src_t, d_offs, d_mask, rope = _rope_token(
        dst_t,
        inv_perm_ptr,
        ids_ptr,
        cos_ptr,
        sin_ptr,
        HAS_INV_PERM,
        NUM_MODALITY,
        D,
        ROTARY_DIM,
        BLOCK_D,
    )
    kw = _norm_weight(kw_ptr, d_offs, d_mask, rope)

    src_row = kv_ptr + src_t * kv_stride_t.to(tl.int64)
    r_hkv_base = (r * H_KV_LOCAL + KV_H0).to(tl.int32)
    k_col_i64 = k_col_offset.to(tl.int64)
    v_col_i64 = v_col_offset.to(tl.int64)

    hkv_step = tl.arange(0, BLOCK_HKV)
    for hkv_cur in tl.static_range(0, KVC, BLOCK_HKV):
        kvl = hkv_cur + hkv_step
        kvl_mask = kvl < KVC
        gkv = r_hkv_base + kvl
        mask = kvl_mask[:, None] & d_mask[None, :]

        k_in_base = src_row + k_col_i64 + gkv[:, None] * D
        k_rot = _norm_rope(
            k_in_base, mask, d_offs, rope, kw, k_eps, BLOCK_HKV, D, CUDA_ORDER
        )

        v_val = tl.load(
            src_row + v_col_i64 + gkv[:, None] * D + d_offs[None, :],
            mask=mask,
            other=0.0,
        )

        # Keep stores inside the branch so scf.if yields nothing: on ROCm,
        # TritonAMDGPUCanonicalizePointers fails if one branch has
        # tt.pointer_range=32 (<4 GiB send scratch) and the other does not
        # (>4 GiB SDMA ring buffer at 10s).
        k_out_val = k_rot.to(k_send_ptr.dtype.element_ty)
        v_out_val = v_val.to(v_send_ptr.dtype.element_ty)
        elem_off = kvl[:, None] * D + d_offs[None, :]
        if r == LOCAL_RANK:
            own_row = dst_t * (KVC * D)
            tl.store(own_k_ptr + own_row + elem_off, k_out_val, mask=mask)
            tl.store(own_v_ptr + own_row + elem_off, v_out_val, mask=mask)
        else:
            peer_row = (r * T_i64 + dst_t) * (KVC * D)
            tl.store(k_send_ptr + peer_row + elem_off, k_out_val, mask=mask)
            tl.store(v_send_ptr + peer_row + elem_off, v_out_val, mask=mask)


@triton.jit(do_not_specialize=["T", "q_stride_t", "q_col_offset"])
def _magi2_q_group_norm_rope_to_sdma_kernel(
    q_ptr,
    qw_ptr,
    ids_ptr,
    cos_ptr,
    sin_ptr,
    inv_perm_ptr,
    q_send_ptr,
    own_q_ptr,
    T,
    q_stride_t,
    q_col_offset,
    q_eps,
    WORLD: tl.constexpr,
    H_Q_LOCAL: tl.constexpr,
    Q_H0: tl.constexpr,
    GH: tl.constexpr,
    D: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    NUM_MODALITY: tl.constexpr,
    LOCAL_RANK: tl.constexpr,
    HAS_INV_PERM: tl.constexpr,
    BLOCK_HQ: tl.constexpr,
    BLOCK_D: tl.constexpr,
    CUDA_ORDER: tl.constexpr,
    SWAP_GRID: tl.constexpr,
):
    """Fused Q modality RMSNorm + partial RoPE for one head group ``(Q_H0, GH)``
    written directly to SDMA peer send buffers (``r != LOCAL_RANK``) and local
    receive slots (``r == LOCAL_RANK``)."""
    r, dst_t = _rank_token(WORLD, SWAP_GRID)
    T_i64 = T.to(tl.int64)
    src_t, d_offs, d_mask, rope = _rope_token(
        dst_t,
        inv_perm_ptr,
        ids_ptr,
        cos_ptr,
        sin_ptr,
        HAS_INV_PERM,
        NUM_MODALITY,
        D,
        ROTARY_DIM,
        BLOCK_D,
    )
    qw = _norm_weight(qw_ptr, d_offs, d_mask, rope)

    src_row = q_ptr + src_t * q_stride_t.to(tl.int64) + q_col_offset.to(tl.int64)
    r_hq_base = (r * H_Q_LOCAL + Q_H0).to(tl.int32)

    hq_step = tl.arange(0, BLOCK_HQ)
    for hq_cur in tl.static_range(0, GH, BLOCK_HQ):
        hl = hq_cur + hq_step
        hl_mask = hl < GH
        gh_idx = r_hq_base + hl
        q_in_base = src_row + gh_idx[:, None] * D
        mask = hl_mask[:, None] & d_mask[None, :]

        q_rot = _norm_rope(
            q_in_base, mask, d_offs, rope, qw, q_eps, BLOCK_HQ, D, CUDA_ORDER
        )
        q_out_val = q_rot.to(q_send_ptr.dtype.element_ty)
        elem_off = hl[:, None] * D + d_offs[None, :]
        if r == LOCAL_RANK:
            tl.store(
                own_q_ptr + dst_t * (GH * D) + elem_off,
                q_out_val,
                mask=mask,
            )
        else:
            tl.store(
                q_send_ptr + (r * T_i64 + dst_t) * (GH * D) + elem_off,
                q_out_val,
                mask=mask,
            )


@triton.jit(do_not_specialize=["T", "kv_stride_t", "k_col_offset", "v_col_offset"])
def _magi2_kv_norm_rope_to_sdma_allranks_kernel(
    kv_ptr,
    kw_ptr,
    ids_ptr,
    cos_ptr,
    sin_ptr,
    inv_perm_ptr,
    k_send_ptr,
    v_send_ptr,
    own_k_ptr,
    own_v_ptr,
    T,
    kv_stride_t,
    k_col_offset,
    v_col_offset,
    k_eps,
    WORLD: tl.constexpr,
    D: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    NUM_MODALITY: tl.constexpr,
    LOCAL_RANK: tl.constexpr,
    HAS_INV_PERM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """MI355X fast path (H_KV_LOCAL == KVC == 1): one CTA per token processes all
    ``WORLD`` ranks in one contiguous ``[WORLD, D]`` load (2.3x faster than
    1-head-per-CTA) with masked stores (zero ``scf.if`` pointer yields)."""
    dst_t = tl.program_id(0).to(tl.int64)
    T_i64 = T.to(tl.int64)
    src_t, d_offs, d_mask, rope = _rope_token(
        dst_t,
        inv_perm_ptr,
        ids_ptr,
        cos_ptr,
        sin_ptr,
        HAS_INV_PERM,
        NUM_MODALITY,
        D,
        ROTARY_DIM,
        BLOCK_D,
    )
    kw = _norm_weight(kw_ptr, d_offs, d_mask, rope)

    src_row = kv_ptr + src_t * kv_stride_t.to(tl.int64)
    r_offs = tl.arange(0, WORLD)
    r_i64 = r_offs.to(tl.int64)
    mask = d_mask[None, :]

    k_in = src_row + k_col_offset.to(tl.int64) + r_i64[:, None] * D
    k_rot = _norm_rope(k_in, mask, d_offs, rope, kw, k_eps, WORLD, D, False)
    v_val = tl.load(
        src_row + v_col_offset.to(tl.int64) + r_i64[:, None] * D + d_offs[None, :],
        mask=mask,
        other=0.0,
    )

    k_out = k_rot.to(k_send_ptr.dtype.element_ty)
    v_out = v_val.to(v_send_ptr.dtype.element_ty)
    peer_mask = (r_offs != LOCAL_RANK)[:, None] & mask
    peer_off = (r_i64[:, None] * T_i64 + dst_t) * D + d_offs[None, :]
    tl.store(k_send_ptr + peer_off, k_out, mask=peer_mask)
    tl.store(v_send_ptr + peer_off, v_out, mask=peer_mask)

    own_mask = (r_offs == LOCAL_RANK)[:, None] & mask
    own_off = (r_offs * 0).to(tl.int64)[:, None] + dst_t * D + d_offs[None, :]
    tl.store(own_k_ptr + own_off, k_out, mask=own_mask)
    tl.store(own_v_ptr + own_off, v_out, mask=own_mask)


@triton.jit(do_not_specialize=["T", "q_stride_t", "q_col_offset"])
def _magi2_q_group_norm_rope_to_sdma_allranks_kernel(
    q_ptr,
    qw_ptr,
    ids_ptr,
    cos_ptr,
    sin_ptr,
    inv_perm_ptr,
    q_send_ptr,
    own_q_ptr,
    T,
    q_stride_t,
    q_col_offset,
    q_eps,
    WORLD: tl.constexpr,
    H_Q_LOCAL: tl.constexpr,
    Q_H0: tl.constexpr,
    GH: tl.constexpr,
    D: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    NUM_MODALITY: tl.constexpr,
    LOCAL_RANK: tl.constexpr,
    HAS_INV_PERM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """MI355X fast path for narrow groups (``GH <= 2``): vectorizes all
    ``WORLD * GH`` heads of one token in a single CTA (1.42x faster than
    2-head-per-CTA at 10s ``G=4``) with masked stores."""
    dst_t = tl.program_id(0).to(tl.int64)
    T_i64 = T.to(tl.int64)
    src_t, d_offs, d_mask, rope = _rope_token(
        dst_t,
        inv_perm_ptr,
        ids_ptr,
        cos_ptr,
        sin_ptr,
        HAS_INV_PERM,
        NUM_MODALITY,
        D,
        ROTARY_DIM,
        BLOCK_D,
    )
    qw = _norm_weight(qw_ptr, d_offs, d_mask, rope)

    src_row = q_ptr + src_t * q_stride_t.to(tl.int64) + q_col_offset.to(tl.int64)
    N_H: tl.constexpr = WORLD * GH
    idx = tl.arange(0, N_H)
    r_idx = (idx // GH).to(tl.int64)
    h_idx = (idx % GH).to(tl.int64)
    g_head = r_idx * H_Q_LOCAL + Q_H0 + h_idx
    mask = d_mask[None, :]

    q_in = src_row + g_head[:, None] * D
    q_rot = _norm_rope(q_in, mask, d_offs, rope, qw, q_eps, N_H, D, False)
    q_out = q_rot.to(q_send_ptr.dtype.element_ty)

    peer_mask = (r_idx != LOCAL_RANK)[:, None] & mask
    send_off = (
        (r_idx[:, None] * T_i64 + dst_t) * (GH * D)
        + h_idx[:, None] * D
        + d_offs[None, :]
    )
    tl.store(q_send_ptr + send_off, q_out, mask=peer_mask)

    own_mask = (r_idx == LOCAL_RANK)[:, None] & mask
    own_off = dst_t * (GH * D) + h_idx[:, None] * D + d_offs[None, :]
    tl.store(own_q_ptr + own_off, q_out, mask=own_mask)


@triton.jit(do_not_specialize=["T", "q_stride_t", "q_col_offset"])
def _magi2_q_3groups_norm_rope_to_sdma_kernel(
    q_ptr,
    qw_ptr,
    ids_ptr,
    cos_ptr,
    sin_ptr,
    inv_perm_ptr,
    q1_send_ptr,
    own1_ptr,
    q2_send_ptr,
    own2_ptr,
    q3_send_ptr,
    own3_ptr,
    T,
    q_stride_t,
    q_col_offset,
    q_eps,
    WORLD: tl.constexpr,
    H_Q_LOCAL: tl.constexpr,
    Q_H1: tl.constexpr,
    Q_H2: tl.constexpr,
    Q_H3: tl.constexpr,
    GH: tl.constexpr,
    D: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    NUM_MODALITY: tl.constexpr,
    LOCAL_RANK: tl.constexpr,
    HAS_INV_PERM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    RANKS_PER_CTA: tl.constexpr,
    GROUPED: tl.constexpr,
):
    """Fused 3-group Q RMSNorm + partial RoPE directly into SDMA buffers.

    Runs groups 1..3 in a single launch after group 0 is already posted on SDMA,
    supporting both head-major (``GROUPED=False``) and reversed contiguous
    group-major ``[sub3, sub2, sub1]`` (``GROUPED=True``) layouts; stores stay
    inside each ``if r == LOCAL_RANK`` branch so ``scf.if`` yields nothing
    (>4 GiB safe).
    """
    R_BLOCKS: tl.constexpr = WORLD // RANKS_PER_CTA
    pid = tl.program_id(0).to(tl.int64)
    rb = pid % R_BLOCKS
    dst_t = pid // R_BLOCKS
    T_i64 = T.to(tl.int64)
    src_t, d_offs, d_mask, rope = _rope_token(
        dst_t,
        inv_perm_ptr,
        ids_ptr,
        cos_ptr,
        sin_ptr,
        HAS_INV_PERM,
        NUM_MODALITY,
        D,
        ROTARY_DIM,
        BLOCK_D,
    )
    qw = _norm_weight(qw_ptr, d_offs, d_mask, rope)

    src_row = q_ptr + src_t * q_stride_t.to(tl.int64) + q_col_offset.to(tl.int64)
    hl = tl.arange(0, GH)
    mask = d_mask[None, :]
    if GROUPED:
        SUB_COLS: tl.constexpr = WORLD * GH * D
        hl_i64 = hl.to(tl.int64)
        elem_off = hl_i64[:, None] * D + d_offs[None, :]
    else:
        elem_off = hl[:, None] * D + d_offs[None, :]

    for dr in tl.static_range(0, RANKS_PER_CTA):
        r = rb * RANKS_PER_CTA + dr
        for gi in tl.static_range(0, 3):
            qs = q1_send_ptr if gi == 0 else (q2_send_ptr if gi == 1 else q3_send_ptr)
            oq = own1_ptr if gi == 0 else (own2_ptr if gi == 1 else own3_ptr)
            if GROUPED:
                sub_col = (2 - gi) * SUB_COLS
                q_in = src_row + sub_col + (r * GH + hl_i64)[:, None] * D
            else:
                h_off = Q_H1 if gi == 0 else (Q_H2 if gi == 1 else Q_H3)
                gh_idx = (r * H_Q_LOCAL + h_off).to(tl.int32) + hl
                q_in = src_row + gh_idx[:, None] * D
            q_rot = _norm_rope(q_in, mask, d_offs, rope, qw, q_eps, GH, D, False)
            q_out = q_rot.to(q1_send_ptr.dtype.element_ty)
            if r == LOCAL_RANK:
                tl.store(oq + dst_t * (GH * D) + elem_off, q_out, mask=mask)
            else:
                tl.store(
                    qs + (r * T_i64 + dst_t) * (GH * D) + elem_off,
                    q_out,
                    mask=mask,
                )


@triton.jit(
    do_not_specialize=[
        "T",
        "kv_q0_stride_t",
        "k_col_offset",
        "v_col_offset",
    ]
)
def _magi2_kv_q0_norm_rope_to_sdma_allranks_kernel(
    kv_q0_ptr,
    qw_ptr,
    kw_ptr,
    ids_ptr,
    cos_ptr,
    sin_ptr,
    inv_perm_ptr,
    q0_send_ptr,
    own_q0_ptr,
    k_send_ptr,
    v_send_ptr,
    own_k_ptr,
    own_v_ptr,
    T,
    kv_q0_stride_t,
    k_col_offset,
    v_col_offset,
    q_eps,
    k_eps,
    WORLD: tl.constexpr,
    SUB_H: tl.constexpr,
    N_SUB_G0: tl.constexpr,
    D: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    NUM_MODALITY: tl.constexpr,
    LOCAL_RANK: tl.constexpr,
    HAS_INV_PERM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Fused K/V + Q_g0 modality RMSNorm + partial RoPE + V gather written
    directly to SDMA peer send buffers and local receive slots from contiguous
    group-major ``[Q_sub_{N_SUB_G0-1}, ..., Q_sub_0, K, V]``.

    One CTA per token processes all ``WORLD`` ranks with contiguous loads and
    masked stores (zero ``scf.if`` pointer yields; >4 GiB SDMA ring safe).
    """
    dst_t = tl.program_id(0).to(tl.int64)
    T_i64 = T.to(tl.int64)
    src_t, d_offs, d_mask, rope = _rope_token(
        dst_t,
        inv_perm_ptr,
        ids_ptr,
        cos_ptr,
        sin_ptr,
        HAS_INV_PERM,
        NUM_MODALITY,
        D,
        ROTARY_DIM,
        BLOCK_D,
    )
    src_row = kv_q0_ptr + src_t * kv_q0_stride_t.to(tl.int64)
    mask = d_mask[None, :]

    # 1. K + V (H_KV_LOCAL == KVC == 1, contiguous [WORLD, D] each).
    kw = _norm_weight(kw_ptr, d_offs, d_mask, rope)
    r_offs = tl.arange(0, WORLD)
    r_i64 = r_offs.to(tl.int64)

    k_in = src_row + k_col_offset.to(tl.int64) + r_i64[:, None] * D
    k_rot = _norm_rope(k_in, mask, d_offs, rope, kw, k_eps, WORLD, D, False)
    v_val = tl.load(
        src_row + v_col_offset.to(tl.int64) + r_i64[:, None] * D + d_offs[None, :],
        mask=mask,
        other=0.0,
    )

    k_out = k_rot.to(k_send_ptr.dtype.element_ty)
    v_out = v_val.to(v_send_ptr.dtype.element_ty)
    kv_peer_mask = (r_offs != LOCAL_RANK)[:, None] & mask
    kv_peer_off = (r_i64[:, None] * T_i64 + dst_t) * D + d_offs[None, :]
    tl.store(k_send_ptr + kv_peer_off, k_out, mask=kv_peer_mask)
    tl.store(v_send_ptr + kv_peer_off, v_out, mask=kv_peer_mask)

    kv_own_mask = (r_offs == LOCAL_RANK)[:, None] & mask
    kv_own_off = (r_offs * 0).to(tl.int64)[:, None] + dst_t * D + d_offs[None, :]
    tl.store(own_k_ptr + kv_own_off, k_out, mask=kv_own_mask)
    tl.store(own_v_ptr + kv_own_off, v_out, mask=kv_own_mask)

    # 2. Q_g0: N_SUB_G0 reversed subgroups [sub_{N_SUB_G0-1}, ..., sub_0],
    #    each contiguous [WORLD, SUB_H, D].
    qw = _norm_weight(qw_ptr, d_offs, d_mask, rope)

    N_H: tl.constexpr = WORLD * SUB_H
    GH0: tl.constexpr = N_SUB_G0 * SUB_H
    SUB_COLS: tl.constexpr = N_H * D
    idx = tl.arange(0, N_H)
    idx_i64 = idx.to(tl.int64)
    r_idx = (idx // SUB_H).to(tl.int64)
    j_idx = (idx % SUB_H).to(tl.int64)
    q_peer_mask = (r_idx != LOCAL_RANK)[:, None] & mask
    q_own_mask = (r_idx == LOCAL_RANK)[:, None] & mask
    base_send_off = (r_idx[:, None] * T_i64 + dst_t) * (GH0 * D) + d_offs[None, :]
    base_own_off = dst_t * (GH0 * D) + d_offs[None, :]

    for u in tl.static_range(0, N_SUB_G0):
        sub_col = (N_SUB_G0 - 1 - u) * SUB_COLS
        q_in = src_row + sub_col + idx_i64[:, None] * D
        q_rot = _norm_rope(q_in, mask, d_offs, rope, qw, q_eps, N_H, D, False)
        q_out = q_rot.to(q0_send_ptr.dtype.element_ty)
        h_off = (u * SUB_H + j_idx)[:, None] * D
        tl.store(q0_send_ptr + base_send_off + h_off, q_out, mask=q_peer_mask)
        tl.store(own_q0_ptr + base_own_off + h_off, q_out, mask=q_own_mask)


@triton.jit(do_not_specialize=["T", "q_stride_t", "q_col_offset"])
def _magi2_q_group_grouped_norm_rope_to_sdma_kernel(
    q_ptr,
    qw_ptr,
    ids_ptr,
    cos_ptr,
    sin_ptr,
    inv_perm_ptr,
    q_send_ptr,
    own_q_ptr,
    T,
    q_stride_t,
    q_col_offset,
    q_eps,
    WORLD: tl.constexpr,
    SUB_H: tl.constexpr,
    N_SUB: tl.constexpr,
    D: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    NUM_MODALITY: tl.constexpr,
    LOCAL_RANK: tl.constexpr,
    HAS_INV_PERM: tl.constexpr,
    BLOCK_SUB_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    CUDA_ORDER: tl.constexpr,
    SWAP_GRID: tl.constexpr,
):
    """Portable fallback for group-major Q RMSNorm + partial RoPE directly into
    SDMA buffers (stores stay inside each branch so ``scf.if`` yields nothing)."""
    r, dst_t = _rank_token(WORLD, SWAP_GRID)
    T_i64 = T.to(tl.int64)
    src_t, d_offs, d_mask, rope = _rope_token(
        dst_t,
        inv_perm_ptr,
        ids_ptr,
        cos_ptr,
        sin_ptr,
        HAS_INV_PERM,
        NUM_MODALITY,
        D,
        ROTARY_DIM,
        BLOCK_D,
    )
    qw = _norm_weight(qw_ptr, d_offs, d_mask, rope)

    src_row = q_ptr + src_t * q_stride_t.to(tl.int64) + q_col_offset.to(tl.int64)
    GH: tl.constexpr = N_SUB * SUB_H
    SUB_COLS: tl.constexpr = WORLD * SUB_H * D
    j_step = tl.arange(0, BLOCK_SUB_H)

    for u in tl.static_range(0, N_SUB):
        sub_base = src_row + (N_SUB - 1 - u) * SUB_COLS + (r * SUB_H) * D
        for j_cur in tl.static_range(0, SUB_H, BLOCK_SUB_H):
            jl = j_cur + j_step
            jl_mask = jl < SUB_H
            mask = jl_mask[:, None] & d_mask[None, :]
            q_in = sub_base + jl.to(tl.int64)[:, None] * D
            q_rot = _norm_rope(
                q_in, mask, d_offs, rope, qw, q_eps, BLOCK_SUB_H, D, CUDA_ORDER
            )
            q_out_val = q_rot.to(q_send_ptr.dtype.element_ty)
            hl = (u * SUB_H + jl).to(tl.int64)
            elem_off = hl[:, None] * D + d_offs[None, :]
            if r == LOCAL_RANK:
                tl.store(own_q_ptr + dst_t * (GH * D) + elem_off, q_out_val, mask=mask)
            else:
                tl.store(
                    q_send_ptr + (r * T_i64 + dst_t) * (GH * D) + elem_off,
                    q_out_val,
                    mask=mask,
                )


def _prepare_modality_weights(
    weights: tuple[torch.Tensor, ...],
    modality_ids: torch.Tensor | None,
    num_modality: int,
    head_dim: int,
) -> tuple[int, tuple[torch.Tensor, ...], torch.Tensor | None]:
    weights = tuple(w.contiguous() for w in weights)
    if num_modality <= 1:
        return 1, weights, None
    if modality_ids is None:
        raise ValueError("modality_ids is required when num_modality > 1")
    if modality_ids.numel() == 1:
        # A scalar GPU index needs just one host read for both Q and K.
        idx = int(modality_ids[0])
        return 1, tuple(w.view(num_modality, head_dim)[idx] for w in weights), None
    return num_modality, weights, modality_ids.contiguous()


def _rope_inputs(x, cos, sin, inv_perm):
    # Preserve the row stride when the caller passes a slice of a projection.
    if x.stride(-1) != 1:
        x = x.contiguous()
    if inv_perm is not None:
        inv_perm = inv_perm.contiguous()
    return x, cos.contiguous(), sin.contiguous(), inv_perm


def _try_three_groups(
    q,
    q_weight,
    cos,
    sin,
    specs,
    world_size,
    local_rank,
    head_dim,
    q_col_offset,
    modality_ids,
    inv_perm,
    num_modality,
    q_eps,
    cuda_order,
    *,
    num_heads=None,
    sub_heads=None,
):
    """Share the launch for equal-sized SDMA groups in both Q layouts."""
    gh = specs[0][1]
    grouped = sub_heads is not None
    if not (
        len(specs) == 3
        and (not grouped or gh == sub_heads)
        and torch.version.hip is not None
        and not cuda_order
        and gh in (1, 2, 4)
        and all(count == gh for _, count, _, _ in specs)
    ):
        return False
    q, cos, sin, inv_perm = _rope_inputs(q, cos, sin, inv_perm)
    rotary_dim = cos.shape[-1] * 2
    if grouped and rotary_dim > head_dim:
        raise ValueError(f"rotary_dim {rotary_dim} exceeds head_dim {head_dim}")
    eff_mod, (weight,), ids = _prepare_modality_weights(
        (q_weight,), modality_ids, num_modality, head_dim
    )
    rpc = 4 if world_size % 4 == 0 else (2 if world_size % 2 == 0 else 1)
    r_blocks = world_size // rpc
    (h1, _, q1, o1), (h2, _, q2, o2), (h3, _, q3, o3) = specs
    _magi2_q_3groups_norm_rope_to_sdma_kernel[(q.shape[0] * r_blocks,)](
        q,
        weight,
        ids if eff_mod > 1 else q,
        cos,
        sin,
        inv_perm if inv_perm is not None else q,
        q1,
        o1,
        q2,
        o2,
        q3,
        o3,
        q.shape[0],
        q.stride(0),
        q_col_offset,
        float(q_eps),
        WORLD=world_size,
        H_Q_LOCAL=0 if grouped else num_heads // world_size,
        Q_H1=0 if grouped else h1,
        Q_H2=0 if grouped else h2,
        Q_H3=0 if grouped else h3,
        GH=gh,
        D=head_dim,
        ROTARY_DIM=rotary_dim,
        NUM_MODALITY=eff_mod,
        LOCAL_RANK=local_rank,
        HAS_INV_PERM=inv_perm is not None,
        BLOCK_D=triton.next_power_of_2(head_dim),
        RANKS_PER_CTA=rpc,
        GROUPED=grouped,
        num_warps=1 if gh <= 2 else 2,
        enable_fp_fusion=False,
    )
    return True


def magi2_kv_norm_rope_to_sdma(
    kv: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_send: torch.Tensor,
    v_send: torch.Tensor,
    own_k: torch.Tensor,
    own_v: torch.Tensor,
    *,
    world_size: int,
    local_rank: int,
    num_kv_heads: int,
    head_dim: int,
    kv_head_offset: int = 0,
    kv_head_count: int | None = None,
    k_col_offset: int = 0,
    v_col_offset: int | None = None,
    modality_ids: torch.Tensor | None = None,
    inv_perm: torch.Tensor | None = None,
    num_modality: int = 1,
    k_eps: float = 1e-6,
    cuda_order: bool = False,
) -> None:
    """Zero-copy K RMSNorm + partial RoPE + V gather directly into SDMA buffers.

    Writes peers (``r != local_rank``) into ``k_send[r]`` / ``v_send[r]`` and
    this rank's own shard directly into ``own_k`` / ``own_v`` (the receive slot),
    eliminating intermediate K/V allocations, ``copy_head_groups`` packing, and
    local slot copies.
    """
    if kv.ndim != 2:
        raise ValueError(f"Expected 2D kv tensor, got {tuple(kv.shape)}")
    kv, cos, sin, inv_perm = _rope_inputs(kv, cos, sin, inv_perm)
    if cuda_order and head_dim != 128:
        raise ValueError("CUDA ordered reduction requires head_dim=128")

    tokens = kv.shape[0]
    h_kv_local = num_kv_heads // world_size
    kvc = h_kv_local if kv_head_count is None else kv_head_count
    if tokens == 0 or kvc == 0:
        return

    rotary_dim = cos.shape[-1] * 2
    if rotary_dim > head_dim:
        raise ValueError(f"rotary_dim {rotary_dim} exceeds head_dim {head_dim}")
    eff_v_col = (
        k_col_offset + num_kv_heads * head_dim if v_col_offset is None else v_col_offset
    )
    eff_mod, (eff_kw,), eff_ids = _prepare_modality_weights(
        (k_weight,), modality_ids, num_modality, head_dim
    )

    block_hkv = min(8, triton.next_power_of_2(kvc))
    block_d = triton.next_power_of_2(head_dim)
    if (
        torch.version.hip is not None
        and not cuda_order
        and kvc == 1
        and h_kv_local == 1
        and kv_head_offset == 0
        and world_size in (2, 4, 8)
    ):
        kernel = _magi2_kv_norm_rope_to_sdma_allranks_kernel
        grid = (tokens,)
        options = dict(num_warps=2)
    else:
        kernel = _magi2_kv_norm_rope_to_sdma_kernel
        swap_grid = torch.version.hip is not None and not cuda_order
        grid = (world_size * tokens,) if swap_grid else (tokens, world_size)
        options = dict(
            H_KV_LOCAL=h_kv_local,
            KV_H0=kv_head_offset,
            KVC=kvc,
            BLOCK_HKV=block_hkv,
            CUDA_ORDER=cuda_order,
            SWAP_GRID=swap_grid,
            num_warps=block_hkv if cuda_order else 2,
        )

    kernel[grid](
        kv,
        eff_kw,
        eff_ids if eff_mod > 1 else kv,
        cos,
        sin,
        inv_perm if inv_perm is not None else kv,
        k_send,
        v_send,
        own_k,
        own_v,
        tokens,
        kv.stride(0),
        k_col_offset,
        eff_v_col,
        float(k_eps),
        WORLD=world_size,
        D=head_dim,
        ROTARY_DIM=rotary_dim,
        NUM_MODALITY=eff_mod,
        LOCAL_RANK=local_rank,
        HAS_INV_PERM=inv_perm is not None,
        BLOCK_D=block_d,
        enable_fp_fusion=False,
        **options,
    )


def magi2_q_group_norm_rope_to_sdma(
    q_raw: torch.Tensor,
    q_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_send: torch.Tensor,
    own_q: torch.Tensor,
    *,
    world_size: int,
    local_rank: int,
    num_heads: int,
    head_dim: int,
    q_head_offset: int,
    q_head_count: int,
    q_col_offset: int = 0,
    modality_ids: torch.Tensor | None = None,
    inv_perm: torch.Tensor | None = None,
    num_modality: int = 1,
    q_eps: float = 1e-6,
    cuda_order: bool = False,
) -> None:
    """Zero-copy Q RMSNorm + partial RoPE for one head group directly into SDMA buffers.

    Writes peers (``r != local_rank``) into ``q_send[r]`` and this rank's own
    shard directly into ``own_q`` (the receive slot), so the caller can post
    group ``g`` on SDMA immediately while producing later groups.
    """
    if q_raw.ndim != 2:
        raise ValueError(f"Expected 2D q_raw tensor, got {tuple(q_raw.shape)}")
    q_raw, cos, sin, inv_perm = _rope_inputs(q_raw, cos, sin, inv_perm)
    if cuda_order and head_dim != 128:
        raise ValueError("CUDA ordered reduction requires head_dim=128")

    tokens = q_raw.shape[0]
    if tokens == 0 or q_head_count == 0:
        return

    rotary_dim = cos.shape[-1] * 2
    if rotary_dim > head_dim:
        raise ValueError(f"rotary_dim {rotary_dim} exceeds head_dim {head_dim}")
    h_q_local = num_heads // world_size
    eff_mod, (eff_qw,), eff_ids = _prepare_modality_weights(
        (q_weight,), modality_ids, num_modality, head_dim
    )

    block_hq = min(8, triton.next_power_of_2(q_head_count))
    block_d = triton.next_power_of_2(head_dim)
    if (
        torch.version.hip is not None
        and not cuda_order
        and q_head_count in (1, 2)
        and world_size in (2, 4, 8)
        and world_size * q_head_count <= 16
    ):
        kernel = _magi2_q_group_norm_rope_to_sdma_allranks_kernel
        grid = (tokens,)
        options = dict(num_warps=2)
    else:
        kernel = _magi2_q_group_norm_rope_to_sdma_kernel
        swap_grid = torch.version.hip is not None and not cuda_order
        grid = (world_size * tokens,) if swap_grid else (tokens, world_size)
        options = dict(
            BLOCK_HQ=block_hq,
            CUDA_ORDER=cuda_order,
            SWAP_GRID=swap_grid,
            num_warps=(
                block_hq if cuda_order else (2 if block_hq * block_d <= 1024 else 4)
            ),
        )

    kernel[grid](
        q_raw,
        eff_qw,
        eff_ids if eff_mod > 1 else q_raw,
        cos,
        sin,
        inv_perm if inv_perm is not None else q_raw,
        q_send,
        own_q,
        tokens,
        q_raw.stride(0),
        q_col_offset,
        float(q_eps),
        WORLD=world_size,
        H_Q_LOCAL=h_q_local,
        Q_H0=q_head_offset,
        GH=q_head_count,
        D=head_dim,
        ROTARY_DIM=rotary_dim,
        NUM_MODALITY=eff_mod,
        LOCAL_RANK=local_rank,
        HAS_INV_PERM=inv_perm is not None,
        BLOCK_D=block_d,
        enable_fp_fusion=False,
        **options,
    )


def magi2_q_groups_norm_rope_to_sdma(
    q_raw: torch.Tensor,
    q_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    group_specs: list[tuple[int, int, torch.Tensor, torch.Tensor]],
    *,
    world_size: int,
    local_rank: int,
    num_heads: int,
    head_dim: int,
    q_col_offset: int = 0,
    modality_ids: torch.Tensor | None = None,
    inv_perm: torch.Tensor | None = None,
    num_modality: int = 1,
    q_eps: float = 1e-6,
    cuda_order: bool = False,
) -> None:
    """Fused multi-group Q RMSNorm + partial RoPE directly into SDMA buffers.

    When ``len(group_specs) == 3`` with identical power-of-two ``gh`` on ROCm
    (the 10s ``G=4`` groups 1..3 path), runs a single fused launch instead of 3
    separate launches; falls back cleanly to per-group calls otherwise.
    """
    if not group_specs or q_raw.shape[0] == 0:
        return
    if _try_three_groups(
        q_raw,
        q_weight,
        cos,
        sin,
        group_specs,
        world_size,
        local_rank,
        head_dim,
        q_col_offset,
        modality_ids,
        inv_perm,
        num_modality,
        q_eps,
        cuda_order,
        num_heads=num_heads,
    ):
        return

    for h0, gh, q_send, own_q in group_specs:
        magi2_q_group_norm_rope_to_sdma(
            q_raw,
            q_weight,
            cos,
            sin,
            q_send,
            own_q,
            world_size=world_size,
            local_rank=local_rank,
            num_heads=num_heads,
            head_dim=head_dim,
            q_head_offset=h0,
            q_head_count=gh,
            q_col_offset=q_col_offset,
            modality_ids=modality_ids,
            inv_perm=inv_perm,
            num_modality=num_modality,
            q_eps=q_eps,
            cuda_order=cuda_order,
        )


def magi2_q_group_grouped_norm_rope_to_sdma(
    q_raw: torch.Tensor,
    q_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_send: torch.Tensor,
    own_q: torch.Tensor,
    *,
    world_size: int,
    local_rank: int,
    sub_heads: int,
    n_sub: int,
    head_dim: int,
    q_col_offset: int = 0,
    modality_ids: torch.Tensor | None = None,
    inv_perm: torch.Tensor | None = None,
    num_modality: int = 1,
    q_eps: float = 1e-6,
    cuda_order: bool = False,
) -> None:
    """Zero-copy Q RMSNorm + partial RoPE for one group made of ``n_sub``
    reversed contiguous subgroups ``[sub_{n_sub-1}, ..., sub_0]``."""
    if q_raw.ndim != 2:
        raise ValueError(f"Expected 2D q_raw tensor, got {tuple(q_raw.shape)}")
    q_raw, cos, sin, inv_perm = _rope_inputs(q_raw, cos, sin, inv_perm)
    if cuda_order and head_dim != 128:
        raise ValueError("CUDA ordered reduction requires head_dim=128")

    tokens = q_raw.shape[0]
    if tokens == 0 or sub_heads == 0 or n_sub == 0:
        return
    rotary_dim = cos.shape[-1] * 2
    if rotary_dim > head_dim:
        raise ValueError(f"rotary_dim {rotary_dim} exceeds head_dim {head_dim}")
    eff_mod, (eff_qw,), eff_ids = _prepare_modality_weights(
        (q_weight,), modality_ids, num_modality, head_dim
    )
    block_d = triton.next_power_of_2(head_dim)
    block_sub_h = min(8, triton.next_power_of_2(sub_heads))
    swap_grid = torch.version.hip is not None and not cuda_order
    grid = (world_size * tokens,) if swap_grid else (tokens, world_size)
    _magi2_q_group_grouped_norm_rope_to_sdma_kernel[grid](
        q_raw,
        eff_qw,
        eff_ids if eff_mod > 1 else q_raw,
        cos,
        sin,
        inv_perm if inv_perm is not None else q_raw,
        q_send,
        own_q,
        tokens,
        q_raw.stride(0),
        q_col_offset,
        float(q_eps),
        WORLD=world_size,
        SUB_H=sub_heads,
        N_SUB=n_sub,
        D=head_dim,
        ROTARY_DIM=rotary_dim,
        NUM_MODALITY=eff_mod,
        LOCAL_RANK=local_rank,
        HAS_INV_PERM=inv_perm is not None,
        BLOCK_SUB_H=block_sub_h,
        BLOCK_D=block_d,
        CUDA_ORDER=cuda_order,
        SWAP_GRID=swap_grid,
        num_warps=(
            block_sub_h if cuda_order else (2 if block_sub_h * block_d <= 1024 else 4)
        ),
        enable_fp_fusion=False,
    )


def magi2_kv_q0_norm_rope_to_sdma(
    kv_q0: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q0_send: torch.Tensor,
    own_q0: torch.Tensor,
    kv_specs: list[
        tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ],
    *,
    world_size: int,
    local_rank: int,
    num_kv_heads: int,
    head_dim: int,
    sub_heads: int,
    n_sub_g0: int,
    modality_ids: torch.Tensor | None = None,
    inv_perm: torch.Tensor | None = None,
    num_modality: int = 1,
    q_eps: float = 1e-6,
    k_eps: float = 1e-6,
    cuda_order: bool = False,
    fused_kv_q0: bool = True,
) -> None:
    """Zero-copy K/V + Q_g0 modality RMSNorm + partial RoPE + V gather directly
    into SDMA buffers from contiguous group-major ``[Q_g0, K, V]``."""
    if kv_q0.ndim != 2:
        raise ValueError(f"Expected 2D kv_q0 tensor, got {tuple(kv_q0.shape)}")
    kv_q0, cos, sin, inv_perm = _rope_inputs(kv_q0, cos, sin, inv_perm)
    tokens = kv_q0.shape[0]
    if tokens == 0:
        return
    q0_width = world_size * n_sub_g0 * sub_heads * head_dim
    k_width = num_kv_heads * head_dim
    h_kv_local = num_kv_heads // world_size

    if (
        fused_kv_q0
        and torch.version.hip is not None
        and not cuda_order
        and len(kv_specs) == 1
        and kv_specs[0][0] == 0
        and kv_specs[0][1] == 1
        and h_kv_local == 1
        and world_size in (2, 4, 8)
        and sub_heads in (1, 2, 4, 8)
        and world_size * sub_heads <= 16
        and n_sub_g0 in (1, 2)
    ):
        rotary_dim = cos.shape[-1] * 2
        if rotary_dim > head_dim:
            raise ValueError(f"rotary_dim {rotary_dim} exceeds head_dim {head_dim}")
        eff_mod, (eff_qw, eff_kw), eff_ids = _prepare_modality_weights(
            (q_weight, k_weight), modality_ids, num_modality, head_dim
        )
        _, _, k_send, v_send, own_k, own_v = kv_specs[0]
        block_d = triton.next_power_of_2(head_dim)
        _magi2_kv_q0_norm_rope_to_sdma_allranks_kernel[(tokens,)](
            kv_q0,
            eff_qw,
            eff_kw,
            eff_ids if eff_mod > 1 else kv_q0,
            cos,
            sin,
            inv_perm if inv_perm is not None else kv_q0,
            q0_send,
            own_q0,
            k_send,
            v_send,
            own_k,
            own_v,
            tokens,
            kv_q0.stride(0),
            q0_width,
            q0_width + k_width,
            float(q_eps),
            float(k_eps),
            WORLD=world_size,
            SUB_H=sub_heads,
            N_SUB_G0=n_sub_g0,
            D=head_dim,
            ROTARY_DIM=rotary_dim,
            NUM_MODALITY=eff_mod,
            LOCAL_RANK=local_rank,
            HAS_INV_PERM=inv_perm is not None,
            BLOCK_D=block_d,
            num_warps=2,
            enable_fp_fusion=False,
        )
        return

    for kv0, kvc, k_send, v_send, own_k, own_v in kv_specs:
        magi2_kv_norm_rope_to_sdma(
            kv_q0,
            k_weight,
            cos,
            sin,
            k_send,
            v_send,
            own_k,
            own_v,
            world_size=world_size,
            local_rank=local_rank,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            kv_head_offset=kv0,
            kv_head_count=kvc,
            k_col_offset=q0_width,
            v_col_offset=q0_width + k_width,
            modality_ids=modality_ids,
            inv_perm=inv_perm,
            num_modality=num_modality,
            k_eps=k_eps,
            cuda_order=cuda_order,
        )
    magi2_q_group_grouped_norm_rope_to_sdma(
        kv_q0,
        q_weight,
        cos,
        sin,
        q0_send,
        own_q0,
        world_size=world_size,
        local_rank=local_rank,
        sub_heads=sub_heads,
        n_sub=n_sub_g0,
        head_dim=head_dim,
        q_col_offset=0,
        modality_ids=modality_ids,
        inv_perm=inv_perm,
        num_modality=num_modality,
        q_eps=q_eps,
        cuda_order=cuda_order,
    )


def magi2_q_groups_grouped_norm_rope_to_sdma(
    q_rest: torch.Tensor,
    q_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rest_specs: list[tuple[int, int, torch.Tensor, torch.Tensor]],
    *,
    world_size: int,
    local_rank: int,
    sub_heads: int,
    head_dim: int,
    q_col_offset: int = 0,
    modality_ids: torch.Tensor | None = None,
    inv_perm: torch.Tensor | None = None,
    num_modality: int = 1,
    q_eps: float = 1e-6,
    cuda_order: bool = False,
) -> None:
    """Fused multi-group Q RMSNorm + partial RoPE from contiguous reversed
    group-major ``Q_rest = [sub3, sub2, sub1]`` directly into SDMA buffers."""
    if not rest_specs or q_rest.shape[0] == 0:
        return
    if _try_three_groups(
        q_rest,
        q_weight,
        cos,
        sin,
        rest_specs,
        world_size,
        local_rank,
        head_dim,
        q_col_offset,
        modality_ids,
        inv_perm,
        num_modality,
        q_eps,
        cuda_order,
        sub_heads=sub_heads,
    ):
        return

    sub_width = world_size * sub_heads * head_dim
    n_rest_subs = sum(gh // sub_heads for _, gh, _, _ in rest_specs)
    sub_cursor = 0
    for _, gh, q_send, own_q in rest_specs:
        n_sub = gh // sub_heads
        # In reversed layout [sub_{total-1}, ..., sub_{g0_subs}], group spanning
        # rest subgroups [sub_cursor .. sub_cursor + n_sub - 1] sits at:
        col_off = q_col_offset + (n_rest_subs - sub_cursor - n_sub) * sub_width
        magi2_q_group_grouped_norm_rope_to_sdma(
            q_rest,
            q_weight,
            cos,
            sin,
            q_send,
            own_q,
            world_size=world_size,
            local_rank=local_rank,
            sub_heads=sub_heads,
            n_sub=n_sub,
            head_dim=head_dim,
            q_col_offset=col_off,
            modality_ids=modality_ids,
            inv_perm=inv_perm,
            num_modality=num_modality,
            q_eps=q_eps,
            cuda_order=cuda_order,
        )
        sub_cursor += n_sub


__all__ = [
    "magi2_kv_norm_rope_to_sdma",
    "magi2_kv_q0_norm_rope_to_sdma",
    "magi2_q_group_grouped_norm_rope_to_sdma",
    "magi2_q_group_norm_rope_to_sdma",
    "magi2_q_groups_grouped_norm_rope_to_sdma",
    "magi2_q_groups_norm_rope_to_sdma",
    "magi2_qkv_norm_rope_perm",
]
