"""Fused Q/K GemmaRMSNorm + NeoX RoPE + gate deinterleave (Triton).

Single kernel launch fusing per-head GemmaRMSNorm, partial NeoX RoPE over 1-D or
mrope positions, and gate deinterleave for Qwen3.5's interleaved Q+Gate layout.
"""

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch

try:
    from triton.language.extra.cuda import libdevice
except Exception:  # noqa: BLE001
    # ROCm / non-CUDA Triton may not ship the CUDA libdevice shim. libdevice is
    # only dereferenced under EXPLICIT_ROPE_FMA (constexpr, default False), which
    # Triton prunes, so a None placeholder keeps the kernel importable on gfx950.
    libdevice = None


def _decompose_pass_blocks(head_dim: int, rotary_dim: int) -> Tuple[int, int, bool]:
    """Split pass-through tail [rotary_dim, head_dim) into up to two aligned pow2 chunks.

    Returns (pass1_block, pass2_block, pass1_masked). When pass_dim is a power of 2
    (e.g. 64 or 128) or a sum of two naturally aligned powers of 2 (e.g. 192 = 64 + 128
    at rotary_dim=64 for Qwen3.5 D=256), both chunks are unmasked and naturally aligned
    for wide vectorized loads/stores with zero redundant loads.
    """
    pass_dim = head_dim - rotary_dim
    if pass_dim <= 0:
        return 0, 0, False
    if (pass_dim & (pass_dim - 1)) == 0:
        return pass_dim, 0, False
    p1 = pass_dim & -pass_dim
    p2 = pass_dim - p1
    if p2 > 0 and (p2 & (p2 - 1)) == 0 and (rotary_dim % p1 == 0):
        return p1, p2, False
    return triton.next_power_of_2(pass_dim), 0, True


@triton.jit
def _fused_qk_rmsnorm_rope_gate_kernel(
    q_gate_ptr,
    k_ptr,
    q_out_ptr,
    k_out_ptr,
    gate_out_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_cache_ptr,
    positions_ptr,
    mrope_axis_map_ptr,
    stride_qg_t,
    stride_k_t,
    stride_qo_t,
    stride_ko_t,
    stride_gate_t,
    stride_cos_t,
    stride_pos_axis,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    HALF_ROTARY: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    ROT_HALF_BLOCK: tl.constexpr,
    EPS: tl.constexpr,
    FP16: tl.constexpr,
    HAS_PASS: tl.constexpr,
    HAS_GATE: tl.constexpr,
    MROPE: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
    WEIGHT_SHIFT: tl.constexpr = 1.0,
    EXPLICIT_ROPE_FMA: tl.constexpr = False,
    COPY_GATE: tl.constexpr = True,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    token = tl.program_id(0).to(tl.int64)  # token * stride_qg_t overflows int32
    head = tl.program_id(1)
    is_k = head >= NUM_Q_HEADS
    local_head = tl.where(is_k, head - NUM_Q_HEADS, head)
    out_dtype = tl.float16 if FP16 else tl.bfloat16

    if is_k:
        in_base = k_ptr + token * stride_k_t + local_head * HEAD_DIM
        w_ptr = k_weight_ptr
        out_base = k_out_ptr + token * stride_ko_t + local_head * HEAD_DIM
    else:
        if HAS_GATE:
            in_base = q_gate_ptr + token * stride_qg_t + local_head * 2 * HEAD_DIM
        else:
            in_base = q_gate_ptr + token * stride_qg_t + local_head * HEAD_DIM
        w_ptr = q_weight_ptr
        out_base = q_out_ptr + token * stride_qo_t + local_head * HEAD_DIM

    # Full load -> RMSNorm variance
    head_offs = tl.arange(0, HEAD_BLOCK)
    head_mask = head_offs < HEAD_DIM
    x = tl.load(in_base + head_offs, mask=head_mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + head_offs, mask=head_mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / HEAD_DIM
    inv_rms = tl.rsqrt(var + EPS)
    x_norm = (x * inv_rms * (w + WEIGHT_SHIFT)).to(out_dtype).to(tl.float32)

    # Pass-through tail [rotary_dim, head_dim)
    if HAS_PASS:
        pass_mask = head_mask & (head_offs >= ROTARY_DIM)
        tl.store(out_base + head_offs, x_norm, mask=pass_mask)

    # Reload rotary portion from L1 -> re-norm -> RoPE
    rot_offs = tl.arange(0, ROT_HALF_BLOCK)
    rot_mask = rot_offs < HALF_ROTARY
    xr1 = tl.load(in_base + rot_offs, mask=rot_mask, other=0.0).to(tl.float32)
    xr2 = tl.load(in_base + HALF_ROTARY + rot_offs, mask=rot_mask, other=0.0).to(
        tl.float32
    )
    wr1 = tl.load(w_ptr + rot_offs, mask=rot_mask, other=0.0).to(tl.float32)
    wr2 = tl.load(w_ptr + HALF_ROTARY + rot_offs, mask=rot_mask, other=0.0).to(
        tl.float32
    )
    xr1 = (xr1 * inv_rms * (wr1 + WEIGHT_SHIFT)).to(out_dtype).to(tl.float32)
    xr2 = (xr2 * inv_rms * (wr2 + WEIGHT_SHIFT)).to(out_dtype).to(tl.float32)

    if MROPE:
        axis = tl.load(mrope_axis_map_ptr + rot_offs, mask=rot_mask, other=0)
        pos = tl.load(
            positions_ptr + axis * stride_pos_axis + token, mask=rot_mask, other=0
        )
    else:
        pos = tl.load(positions_ptr + token)
    cache_off = pos.to(tl.int64) * stride_cos_t
    cos = tl.load(
        cos_sin_cache_ptr + cache_off + rot_offs, mask=rot_mask, other=0.0
    ).to(tl.float32)
    sin = tl.load(
        cos_sin_cache_ptr + cache_off + HALF_ROTARY + rot_offs, mask=rot_mask, other=0.0
    ).to(tl.float32)
    if EXPLICIT_ROPE_FMA:
        first = tl.fma(xr1, cos, -libdevice.mul_rn(xr2, sin))
        second = tl.fma(xr2, cos, libdevice.mul_rn(xr1, sin))
    else:
        first = xr1 * cos - xr2 * sin
        second = xr2 * cos + xr1 * sin
    tl.store(out_base + rot_offs, first, mask=rot_mask)
    tl.store(out_base + HALF_ROTARY + rot_offs, second, mask=rot_mask)

    # Gate copy (Q heads only)
    if HAS_GATE and COPY_GATE and not is_k:
        gate_in = in_base + HEAD_DIM
        gate_out = gate_out_ptr + token * stride_gate_t + local_head * HEAD_DIM
        g = tl.load(gate_in + head_offs, mask=head_mask, other=0.0)
        tl.store(gate_out + head_offs, g, mask=head_mask)

    # PDL: signal dependent kernels (attention/allreduce) can start early.
    # Only available on NVIDIA Hopper+ (sm_90+); guarded for AMD/other backends.
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _fused_qk_rmsnorm_rope_gate_2d_kernel(
    q_gate_ptr,
    k_ptr,
    q_out_ptr,
    k_out_ptr,
    gate_out_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_cache_ptr,
    positions_ptr,
    mrope_axis_map_ptr,
    stride_qg_t,
    stride_k_t,
    stride_qo_t,
    stride_ko_t,
    stride_gate_t,
    stride_cos_t,
    stride_pos_axis,
    T,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    HALF_ROTARY: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    ROT_HALF_BLOCK: tl.constexpr,
    PASS1_BLOCK: tl.constexpr,
    PASS2_BLOCK: tl.constexpr,
    PASS1_MASKED: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ITERS: tl.constexpr,
    Q_BLOCKS_PER_TOK: tl.constexpr,
    EPS: tl.constexpr,
    FP16: tl.constexpr,
    HAS_GATE: tl.constexpr,
    COPY_GATE: tl.constexpr,
    MROPE: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
    WEIGHT_SHIFT: tl.constexpr = 1.0,
):
    """Multi-head 2D tiled kernel with single-pass split loads and packed KV CTAs.

    - Each Q CTA handles CHUNK_H = BLOCK_H * ITERS heads of one token, sharing
      weight and cos/sin loads across all heads in the tile.
    - Each K CTA packs CHUNK_H (token, kv_head) rows across consecutive tokens,
      avoiding underfilled K CTAs under GQA (num_kv_heads << num_q_heads).
    - Rotary halves [0, HALF_ROTARY), [HALF_ROTARY, ROTARY_DIM) and pass-through
      chunks [ROTARY_DIM, HEAD_DIM) are loaded once each and kept in registers,
      eliminating redundant L1 reloads and duplicate RMSNorm computation while
      preserving the exact out_dtype rounding boundary before NeoX RoPE.
    """
    pid = tl.program_id(0)
    num_q_blks = T * Q_BLOCKS_PER_TOK
    is_k = pid >= num_q_blks
    out_dtype = tl.float16 if FP16 else tl.bfloat16
    CHUNK_H: tl.constexpr = BLOCK_H * ITERS
    ROT_EXACT: tl.constexpr = ROT_HALF_BLOCK == HALF_ROTARY
    HEAD_EXACT: tl.constexpr = HEAD_BLOCK == HEAD_DIM

    rot_offs = tl.arange(0, ROT_HALF_BLOCK)
    rot_mask = rot_offs < HALF_ROTARY
    h_offs = tl.arange(0, BLOCK_H)

    # Static weights and mrope_axis_map do not depend on the preceding QKV GEMM;
    # preload them before gdc_wait so they overlap with the producer tail under PDL.
    w_ptr = k_weight_ptr if is_k else q_weight_ptr
    if ROT_EXACT:
        wr1 = tl.load(w_ptr + rot_offs).to(tl.float32) + WEIGHT_SHIFT
        wr2 = tl.load(w_ptr + HALF_ROTARY + rot_offs).to(tl.float32) + WEIGHT_SHIFT
    else:
        wr1 = (
            tl.load(w_ptr + rot_offs, mask=rot_mask, other=0.0).to(tl.float32)
            + WEIGHT_SHIFT
        )
        wr2 = (
            tl.load(w_ptr + HALF_ROTARY + rot_offs, mask=rot_mask, other=0.0).to(
                tl.float32
            )
            + WEIGHT_SHIFT
        )

    if PASS1_BLOCK > 0:
        p1_offs = ROTARY_DIM + tl.arange(0, PASS1_BLOCK)
        if PASS1_MASKED:
            p1_mask = p1_offs < HEAD_DIM
            wp1 = (
                tl.load(w_ptr + p1_offs, mask=p1_mask, other=0.0).to(tl.float32)
                + WEIGHT_SHIFT
            )
        else:
            wp1 = tl.load(w_ptr + p1_offs).to(tl.float32) + WEIGHT_SHIFT
    if PASS2_BLOCK > 0:
        p2_offs = ROTARY_DIM + PASS1_BLOCK + tl.arange(0, PASS2_BLOCK)
        wp2 = tl.load(w_ptr + p2_offs).to(tl.float32) + WEIGHT_SHIFT

    if MROPE:
        if ROT_EXACT:
            axis = tl.load(mrope_axis_map_ptr + rot_offs).to(tl.int64)
        else:
            axis = tl.load(mrope_axis_map_ptr + rot_offs, mask=rot_mask, other=0).to(
                tl.int64
            )

    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()

    if not is_k:
        token = (pid // Q_BLOCKS_PER_TOK).to(tl.int64)
        h_blk = pid % Q_BLOCKS_PER_TOK
        if MROPE:
            if ROT_EXACT:
                q_pos = tl.load(positions_ptr + axis * stride_pos_axis + token)
            else:
                q_pos = tl.load(
                    positions_ptr + axis * stride_pos_axis + token,
                    mask=rot_mask,
                    other=0,
                )
        else:
            q_pos = tl.load(positions_ptr + token)
        q_cache_off = q_pos.to(tl.int64) * stride_cos_t
        if ROT_EXACT:
            q_cos = tl.load(cos_sin_cache_ptr + q_cache_off + rot_offs).to(tl.float32)
            q_sin = tl.load(
                cos_sin_cache_ptr + q_cache_off + HALF_ROTARY + rot_offs
            ).to(tl.float32)
        else:
            q_cos = tl.load(
                cos_sin_cache_ptr + q_cache_off + rot_offs, mask=rot_mask, other=0.0
            ).to(tl.float32)
            q_sin = tl.load(
                cos_sin_cache_ptr + q_cache_off + HALF_ROTARY + rot_offs,
                mask=rot_mask,
                other=0.0,
            ).to(tl.float32)

        in_stride_h: tl.constexpr = 2 * HEAD_DIM if HAS_GATE else HEAD_DIM
        Q_DIVISIBLE: tl.constexpr = (NUM_Q_HEADS % CHUNK_H) == 0
        head_offs = tl.arange(0, HEAD_BLOCK)
        head_mask = head_offs < HEAD_DIM

        for it in tl.static_range(ITERS):
            lh = h_blk * CHUNK_H + it * BLOCK_H + h_offs
            h_mask = lh < NUM_Q_HEADS
            q_in_base = q_gate_ptr + token * stride_qg_t + lh[:, None] * in_stride_h
            q_out_base = q_out_ptr + token * stride_qo_t + lh[:, None] * HEAD_DIM

            if Q_DIVISIBLE and ROT_EXACT:
                qxr1 = tl.load(q_in_base + rot_offs[None, :]).to(tl.float32)
                qxr2 = tl.load(q_in_base + HALF_ROTARY + rot_offs[None, :]).to(
                    tl.float32
                )
            else:
                q_rmask = h_mask[:, None] & rot_mask[None, :]
                qxr1 = tl.load(
                    q_in_base + rot_offs[None, :], mask=q_rmask, other=0.0
                ).to(tl.float32)
                qxr2 = tl.load(
                    q_in_base + HALF_ROTARY + rot_offs[None, :],
                    mask=q_rmask,
                    other=0.0,
                ).to(tl.float32)

            q_ss = tl.sum(qxr1 * qxr1 + qxr2 * qxr2, axis=1)

            if PASS1_BLOCK > 0:
                if Q_DIVISIBLE and not PASS1_MASKED:
                    qxp1 = tl.load(q_in_base + p1_offs[None, :]).to(tl.float32)
                elif PASS1_MASKED:
                    q_p1m = h_mask[:, None] & (p1_offs[None, :] < HEAD_DIM)
                    qxp1 = tl.load(
                        q_in_base + p1_offs[None, :], mask=q_p1m, other=0.0
                    ).to(tl.float32)
                else:
                    qxp1 = tl.load(
                        q_in_base + p1_offs[None, :], mask=h_mask[:, None], other=0.0
                    ).to(tl.float32)
                q_ss = q_ss + tl.sum(qxp1 * qxp1, axis=1)

            if PASS2_BLOCK > 0:
                if Q_DIVISIBLE:
                    qxp2 = tl.load(q_in_base + p2_offs[None, :]).to(tl.float32)
                else:
                    qxp2 = tl.load(
                        q_in_base + p2_offs[None, :], mask=h_mask[:, None], other=0.0
                    ).to(tl.float32)
                q_ss = q_ss + tl.sum(qxp2 * qxp2, axis=1)

            if HAS_GATE and COPY_GATE:
                if Q_DIVISIBLE and HEAD_EXACT:
                    g = tl.load(q_in_base + HEAD_DIM + head_offs[None, :])
                else:
                    g = tl.load(
                        q_in_base + HEAD_DIM + head_offs[None, :],
                        mask=h_mask[:, None] & head_mask[None, :],
                        other=0.0,
                    )

            q_inv_rms = tl.rsqrt(q_ss / HEAD_DIM + EPS)[:, None]

            if PASS1_BLOCK > 0:
                qxp1_out = (qxp1 * q_inv_rms * wp1[None, :]).to(out_dtype)
                if Q_DIVISIBLE and not PASS1_MASKED:
                    tl.store(q_out_base + p1_offs[None, :], qxp1_out)
                elif PASS1_MASKED:
                    tl.store(
                        q_out_base + p1_offs[None, :],
                        qxp1_out,
                        mask=h_mask[:, None] & (p1_offs[None, :] < HEAD_DIM),
                    )
                else:
                    tl.store(
                        q_out_base + p1_offs[None, :], qxp1_out, mask=h_mask[:, None]
                    )

            if PASS2_BLOCK > 0:
                qxp2_out = (qxp2 * q_inv_rms * wp2[None, :]).to(out_dtype)
                if Q_DIVISIBLE:
                    tl.store(q_out_base + p2_offs[None, :], qxp2_out)
                else:
                    tl.store(
                        q_out_base + p2_offs[None, :], qxp2_out, mask=h_mask[:, None]
                    )

            qxr1 = (qxr1 * q_inv_rms * wr1[None, :]).to(out_dtype).to(tl.float32)
            qxr2 = (qxr2 * q_inv_rms * wr2[None, :]).to(out_dtype).to(tl.float32)
            q_first = (qxr1 * q_cos[None, :] - qxr2 * q_sin[None, :]).to(out_dtype)
            q_second = (qxr2 * q_cos[None, :] + qxr1 * q_sin[None, :]).to(out_dtype)
            if Q_DIVISIBLE and ROT_EXACT:
                tl.store(q_out_base + rot_offs[None, :], q_first)
                tl.store(q_out_base + HALF_ROTARY + rot_offs[None, :], q_second)
            else:
                q_rmask = h_mask[:, None] & rot_mask[None, :]
                tl.store(q_out_base + rot_offs[None, :], q_first, mask=q_rmask)
                tl.store(
                    q_out_base + HALF_ROTARY + rot_offs[None, :],
                    q_second,
                    mask=q_rmask,
                )

            if HAS_GATE and COPY_GATE:
                gate_ptrs = (
                    gate_out_ptr
                    + token * stride_gate_t
                    + lh[:, None] * HEAD_DIM
                    + head_offs[None, :]
                )
                if Q_DIVISIBLE and HEAD_EXACT:
                    tl.store(gate_ptrs, g)
                else:
                    tl.store(gate_ptrs, g, mask=h_mask[:, None] & head_mask[None, :])
    else:
        k_pid = (pid - num_q_blks).to(tl.int64)
        for it in tl.static_range(ITERS):
            row_idx = k_pid * CHUNK_H + it * BLOCK_H + h_offs
            tok_idx = row_idx // NUM_KV_HEADS
            kh_idx = row_idx % NUM_KV_HEADS
            row_mask = tok_idx < T
            k_rmask = row_mask[:, None] & rot_mask[None, :]

            if MROPE:
                k_pos = tl.load(
                    positions_ptr + axis[None, :] * stride_pos_axis + tok_idx[:, None],
                    mask=k_rmask,
                    other=0,
                )
                k_cache_off = k_pos.to(tl.int64) * stride_cos_t
            else:
                k_pos = tl.load(positions_ptr + tok_idx, mask=row_mask, other=0)
                k_cache_off = k_pos.to(tl.int64)[:, None] * stride_cos_t

            k_cos = tl.load(
                cos_sin_cache_ptr + k_cache_off + rot_offs[None, :],
                mask=k_rmask,
                other=0.0,
            ).to(tl.float32)
            k_sin = tl.load(
                cos_sin_cache_ptr + k_cache_off + HALF_ROTARY + rot_offs[None, :],
                mask=k_rmask,
                other=0.0,
            ).to(tl.float32)

            k_in_base = (
                k_ptr + tok_idx[:, None] * stride_k_t + kh_idx[:, None] * HEAD_DIM
            )
            k_out_base = (
                k_out_ptr + tok_idx[:, None] * stride_ko_t + kh_idx[:, None] * HEAD_DIM
            )

            kxr1 = tl.load(k_in_base + rot_offs[None, :], mask=k_rmask, other=0.0).to(
                tl.float32
            )
            kxr2 = tl.load(
                k_in_base + HALF_ROTARY + rot_offs[None, :], mask=k_rmask, other=0.0
            ).to(tl.float32)
            k_ss = tl.sum(kxr1 * kxr1 + kxr2 * kxr2, axis=1)

            if PASS1_BLOCK > 0:
                if PASS1_MASKED:
                    k_p1m = row_mask[:, None] & (p1_offs[None, :] < HEAD_DIM)
                    kxp1 = tl.load(
                        k_in_base + p1_offs[None, :], mask=k_p1m, other=0.0
                    ).to(tl.float32)
                else:
                    kxp1 = tl.load(
                        k_in_base + p1_offs[None, :], mask=row_mask[:, None], other=0.0
                    ).to(tl.float32)
                k_ss = k_ss + tl.sum(kxp1 * kxp1, axis=1)

            if PASS2_BLOCK > 0:
                kxp2 = tl.load(
                    k_in_base + p2_offs[None, :], mask=row_mask[:, None], other=0.0
                ).to(tl.float32)
                k_ss = k_ss + tl.sum(kxp2 * kxp2, axis=1)

            k_inv_rms = tl.rsqrt(k_ss / HEAD_DIM + EPS)[:, None]

            if PASS1_BLOCK > 0:
                kxp1_out = (kxp1 * k_inv_rms * wp1[None, :]).to(out_dtype)
                if PASS1_MASKED:
                    tl.store(
                        k_out_base + p1_offs[None, :],
                        kxp1_out,
                        mask=row_mask[:, None] & (p1_offs[None, :] < HEAD_DIM),
                    )
                else:
                    tl.store(
                        k_out_base + p1_offs[None, :],
                        kxp1_out,
                        mask=row_mask[:, None],
                    )

            if PASS2_BLOCK > 0:
                kxp2_out = (kxp2 * k_inv_rms * wp2[None, :]).to(out_dtype)
                tl.store(
                    k_out_base + p2_offs[None, :], kxp2_out, mask=row_mask[:, None]
                )

            kxr1 = (kxr1 * k_inv_rms * wr1[None, :]).to(out_dtype).to(tl.float32)
            kxr2 = (kxr2 * k_inv_rms * wr2[None, :]).to(out_dtype).to(tl.float32)
            tl.store(
                k_out_base + rot_offs[None, :],
                (kxr1 * k_cos - kxr2 * k_sin).to(out_dtype),
                mask=k_rmask,
            )
            tl.store(
                k_out_base + HALF_ROTARY + rot_offs[None, :],
                (kxr2 * k_cos + kxr1 * k_sin).to(out_dtype),
                mask=k_rmask,
            )

    # PDL: signal dependent kernels (attention/allreduce) can start early.
    # Only available on NVIDIA Hopper+ (sm_90+); guarded for AMD/other backends.
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def fused_qk_gemma_rmsnorm_rope_gate(
    q_gate: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    has_gate: bool = True,
    mrope_axis_map: Optional[torch.Tensor] = None,
    copy_gate: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Fused QK GemmaRMSNorm + NeoX RoPE + gate deinterleave.

    Args:
        q_gate: [T, num_q_heads * (1 + has_gate) * head_dim] — interleaved Q+Gate if has_gate
        k: [T, num_kv_heads * head_dim]
        q_weight, k_weight: [head_dim] — raw GemmaRMSNorm weights (kernel adds +1.0)
        cos_sin_cache: [max_seq_len, rotary_dim] — [cos..., sin...]
        positions: [T] token positions, or [3, T] mrope rows (temporal, height, width)
        mrope_axis_map: [rotary_dim // 2] — the axis owning each rotary lane, from
            MRotaryEmbedding
        copy_gate: if False, the returned gate is a [T, num_q_heads, head_dim]
            strided view of q_gate instead of a contiguous copy
    """
    assert positions.dim() in (1, 2), f"want [T] or [3, T], got {positions.shape}"
    mrope = positions.dim() == 2
    assert mrope == (mrope_axis_map is not None), "mrope_axis_map needs [3, T]"
    if mrope:
        assert positions.shape[0] == 3 and positions.stride(1) == 1, (
            f"want [3, T] contiguous over T, got {positions.shape} "
            f"stride {positions.stride()}"
        )
        lanes = rotary_dim // 2
        assert mrope_axis_map.shape == (lanes,), f"want one axis per lane ({lanes})"
    T = q_gate.shape[0]
    q_size = num_q_heads * head_dim
    kv_size = num_kv_heads * head_dim

    q_out = torch.empty(T, q_size, dtype=q_gate.dtype, device=q_gate.device)
    k_out = torch.empty(T, kv_size, dtype=k.dtype, device=k.device)
    gate_out = None
    if has_gate:
        gate_out = (
            q_gate.new_empty((T, num_q_heads, head_dim))
            if copy_gate
            else q_gate.unflatten(-1, (num_q_heads, 2 * head_dim))[..., head_dim:]
        )
    if T == 0:
        return q_out, k_out, gate_out

    half_rotary = rotary_dim // 2
    head_block = triton.next_power_of_2(head_dim)
    rot_half_block = triton.next_power_of_2(half_rotary)
    if torch.version.cuda is None:
        # Keep the single-wavefront ROCm kernel for each (token, head).
        kernel = _fused_qk_rmsnorm_rope_gate_kernel
        grid = (T, num_q_heads + num_kv_heads)
        launch = dict(
            HAS_PASS=rotary_dim < head_dim, num_warps=1 if torch.version.hip else 4
        )
    else:
        pass1_block, pass2_block, pass1_masked = _decompose_pass_blocks(
            head_dim, rotary_dim
        )

        large_masked_pass = pass1_masked and pass1_block >= 512
        elem_budget = 1024 if large_masked_pass else 2048
        max_block_h = max(1, elem_budget // head_block)
        block_h = min(8, max_block_h, triton.next_power_of_2(num_q_heads))
        iters = (
            2
            if (T >= 256 and num_q_heads >= 2 * block_h and not large_masked_pass)
            else 1
        )
        chunk_h = block_h * iters
        q_blocks_per_tok = triton.cdiv(num_q_heads, chunk_h)
        total_blocks = T * q_blocks_per_tok + triton.cdiv(T * num_kv_heads, chunk_h)
        kernel = _fused_qk_rmsnorm_rope_gate_2d_kernel
        grid = (total_blocks,)
        launch = dict(
            T=T,
            PASS1_BLOCK=pass1_block,
            PASS2_BLOCK=pass2_block,
            PASS1_MASKED=pass1_masked,
            BLOCK_H=block_h,
            ITERS=iters,
            Q_BLOCKS_PER_TOK=q_blocks_per_tok,
            num_warps=4 if block_h >= 4 else 2,
        )
    use_pdl = current_arch().supports_pdl
    if use_pdl:
        launch["launch_pdl"] = True
    gate_arg = gate_out if has_gate and copy_gate else q_out
    kernel[grid](
        q_gate,
        k,
        q_out,
        k_out,
        gate_arg,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        mrope_axis_map,
        q_gate.stride(0),
        k.stride(0),
        q_out.stride(0),
        k_out.stride(0),
        gate_arg.stride(0),
        cos_sin_cache.stride(0),
        positions.stride(0),
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        ROTARY_DIM=rotary_dim,
        HALF_ROTARY=half_rotary,
        HEAD_BLOCK=head_block,
        ROT_HALF_BLOCK=rot_half_block,
        EPS=eps,
        FP16=q_gate.dtype == torch.float16,
        HAS_GATE=has_gate,
        MROPE=mrope,
        ENABLE_PDL=use_pdl,
        COPY_GATE=copy_gate,
        **launch,
    )
    return q_out, k_out, gate_out
