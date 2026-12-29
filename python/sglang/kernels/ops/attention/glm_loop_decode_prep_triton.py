"""GLM LoopLM decode prep in one Triton launch (ROCm ``triton`` DSA route).

The MRoPE of the query's and the key's RoPE parts and the store of the latent KV row
``[k_nope | rotate(k_rope)]`` into the pool, which the unfused path runs as
``_triton_mrope_forward_fused`` (one program per token) plus
``set_mla_kv_buffer(_fp8_quant)_kernel``. Program ``(t, 0)`` writes token ``t``'s KV
row; programs ``(t, 1 + b)`` rotate its query heads ``[b * BLOCK_QH, (b + 1) *
BLOCK_QH)``, so a 64-head rank spreads over more than one program per token.

Bit for bit the unfused path: the rotation is ``_triton_mrope_forward_fused``'s
(adjacent pairs, GLM axis map, arithmetic in the cos/sin cache dtype), the rotated
key is rounded to the key dtype before the pool's cast on store, as
``set_mla_kv_buffer_fp8_quant_kernel`` casts the rotated bf16 key.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.mla_v_absorb_fp8_quant import absorb_bmm_tile

_NOPE = 512
_ROPE = 64
_BLOCK_QH = 16  # query heads a program


@triton.jit
def _decode_prep_program(
    t,
    pid,
    kv_ptr,
    loc_ptr,
    skip_loc,
    k_nope_ptr,
    k_rope_ptr,
    q_ptr,
    q_out_ptr,
    cos_sin_ptr,
    positions_ptr,
    axis_map_ptr,
    stride_kv,
    stride_kn,
    stride_kr,
    stride_q0,
    stride_q1,
    stride_qo0,
    stride_qo1,
    positions_stride,
    H: tl.constexpr,
    NOPE: tl.constexpr,
    RD: tl.constexpr,
    BLOCK_QH: tl.constexpr,
):
    HALF: tl.constexpr = RD // 2

    # cos / sin of each adjacent pair, as _triton_mrope_forward_fused (GLM interleave)
    pos_t = tl.load(positions_ptr + 0 * positions_stride + t)
    pos_h = tl.load(positions_ptr + 1 * positions_stride + t)
    pos_w = tl.load(positions_ptr + 2 * positions_stride + t)
    j = tl.arange(0, HALF)
    axes = tl.load(axis_map_ptr + j)
    t_mask = axes == 0
    h_mask = axes == 1
    w_mask = axes == 2
    t_cos = cos_sin_ptr + pos_t * RD
    h_cos = cos_sin_ptr + pos_h * RD
    w_cos = cos_sin_ptr + pos_w * RD
    t_cos_row = tl.load(t_cos + j, mask=t_mask, other=0)
    t_sin_row = tl.load(t_cos + HALF + j, mask=t_mask, other=0)
    h_cos_row = tl.load(h_cos + j, mask=h_mask, other=0)
    h_sin_row = tl.load(h_cos + HALF + j, mask=h_mask, other=0)
    w_cos_row = tl.load(w_cos + j, mask=w_mask, other=0)
    w_sin_row = tl.load(w_cos + HALF + j, mask=w_mask, other=0)
    cos_row = (t_cos_row + h_cos_row + w_cos_row)[None, :]
    sin_row = (t_sin_row + h_sin_row + w_sin_row)[None, :]
    ei = 2 * j[None, :]
    oi = ei + 1

    if pid == 0:
        loc = tl.load(loc_ptr + t).to(tl.int64)
        if loc != skip_loc:
            row = kv_ptr + loc * stride_kv
            d = tl.arange(0, NOPE)
            nope = tl.load(k_nope_ptr + t * stride_kn + d)
            tl.store(row + d, nope)
            kr = k_rope_ptr + t * stride_kr
            ke = tl.load(kr + ei).to(cos_row.dtype)
            ko = tl.load(kr + oi).to(cos_row.dtype)
            k_dtype = k_rope_ptr.dtype.element_ty
            # Round to the key dtype first, as the unfused path stores the bf16 key.
            re = (ke * cos_row - ko * sin_row).to(k_dtype)
            ro = (ko * cos_row + ke * sin_row).to(k_dtype)
            tl.store(row + NOPE + ei, re)
            tl.store(row + NOPE + oi, ro)
    else:
        h = (pid - 1) * BLOCK_QH + tl.arange(0, BLOCK_QH)[:, None]
        hm = h < H
        qb = q_ptr + t * stride_q0 + h * stride_q1
        qe = tl.load(qb + ei, mask=hm, other=0).to(cos_row.dtype)
        qo = tl.load(qb + oi, mask=hm, other=0).to(cos_row.dtype)
        ob = q_out_ptr + t * stride_qo0 + h * stride_qo1
        tl.store(ob + ei, qe * cos_row - qo * sin_row, mask=hm)
        tl.store(ob + oi, qo * cos_row + qe * sin_row, mask=hm)


@triton.jit
def _glm_loop_decode_prep_kernel(
    kv_ptr,
    loc_ptr,
    skip_loc,
    k_nope_ptr,
    k_rope_ptr,
    q_ptr,
    q_out_ptr,
    cos_sin_ptr,
    positions_ptr,
    axis_map_ptr,
    stride_kv,
    stride_kn,
    stride_kr,
    stride_q0,
    stride_q1,
    stride_qo0,
    stride_qo1,
    positions_stride,
    H: tl.constexpr,
    NOPE: tl.constexpr,
    RD: tl.constexpr,
    BLOCK_QH: tl.constexpr,
):
    _decode_prep_program(
        tl.program_id(0), tl.program_id(1), kv_ptr, loc_ptr, skip_loc, k_nope_ptr, k_rope_ptr, q_ptr, q_out_ptr, cos_sin_ptr, positions_ptr, axis_map_ptr, stride_kv, stride_kn, stride_kr, stride_q0, stride_q1, stride_qo0, stride_qo1, positions_stride, H, NOPE, RD, BLOCK_QH,
    )  # fmt: skip


@triton.jit
def _glm_loop_decode_prep_absorb_kernel(
    kv_ptr,
    loc_ptr,
    skip_loc,
    k_nope_ptr,
    k_rope_ptr,
    q_ptr,
    q_out_ptr,
    cos_sin_ptr,
    positions_ptr,
    axis_map_ptr,
    stride_kv,
    stride_kn,
    stride_kr,
    stride_q0,
    stride_q1,
    stride_qo0,
    stride_qo1,
    positions_stride,
    H: tl.constexpr,
    NOPE: tl.constexpr,
    RD: tl.constexpr,
    BLOCK_QH: tl.constexpr,
    a_ptr,
    b_ptr,
    b_scale_ptr,
    c_ptr,
    M,
    stride_am,
    stride_ab,
    stride_bb,
    stride_bk,
    stride_bn,
    N: tl.constexpr,
    K: tl.constexpr,
    NUM_BMM,
    PREP_PROGRAMS: tl.constexpr,
    DTYPE_MAX: tl.constexpr,
    DTYPE_MIN: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    cache_modifier: tl.constexpr,
):
    """Programs [0, NUM_BMM): the query absorb q_nope @ w_kc into c [H, M, N] bf16
    (aiter's fp8 batched GEMM, mla_v_absorb_fp8_quant.absorb_bmm_tile); the rest: the
    decode prep, PREP_PROGRAMS per token as (t, pid) of _glm_loop_decode_prep_kernel."""
    pid = tl.program_id(0)
    if pid < NUM_BMM:
        num_pid_n: tl.constexpr = N // BLOCK_SIZE_N
        tiles = tl.cdiv(M, BLOCK_SIZE_M) * num_pid_n
        batch_id = (pid // tiles).to(tl.int64)
        tile = pid % tiles
        pid_m = (tile // num_pid_n).to(tl.int64)
        pid_n = (tile % num_pid_n).to(tl.int64)
        acc = absorb_bmm_tile(
            a_ptr, b_ptr, b_scale_ptr, batch_id, pid_m, pid_n, M,
            stride_am, stride_ab, stride_bb, stride_bk, stride_bn,
            K, DTYPE_MAX, DTYPE_MIN, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K,
            cache_modifier,
        )  # fmt: skip
        rows = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        cols = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        tl.store(
            c_ptr + (batch_id * M + rows[:, None]) * N + cols[None, :],
            acc.to(c_ptr.dtype.element_ty),
            mask=rows[:, None] < M,
        )
    else:
        q = pid - NUM_BMM
        _decode_prep_program(
            q // PREP_PROGRAMS, q % PREP_PROGRAMS, kv_ptr, loc_ptr, skip_loc, k_nope_ptr, k_rope_ptr, q_ptr, q_out_ptr, cos_sin_ptr, positions_ptr, axis_map_ptr, stride_kv, stride_kn, stride_kr, stride_q0, stride_q1, stride_qo0, stride_qo1, positions_stride, H, NOPE, RD, BLOCK_QH,
        )  # fmt: skip


def glm_loop_decode_prep_triton(
    kv_buffer: torch.Tensor,
    loc: torch.Tensor,
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
    q_rope: torch.Tensor,
    q_out: torch.Tensor,
    rotary_emb,
    positions: torch.Tensor,
    skip_loc: int = -1,
    q_absorb: Optional[tuple] = None,
) -> Optional[torch.Tensor]:
    """Rotate ``q_rope`` [B, H, 64] into ``q_out`` [B, H, 64] and store
    ``[k_nope | rotate(k_rope)]`` into ``kv_buffer`` [slots, (1,) >= 576] (bf16, or fp8
    cast on store) at ``loc`` [B], skipping rows at ``skip_loc``. ``k_nope`` [B, 512]
    and ``k_rope`` [B, 64] bf16; ``positions`` [3, B]; ``rotary_emb`` is the layer's
    GLM-interleaved MRoPE (adjacent pairs).

    ``q_absorb`` = ``(q_nope [B, H, K] bf16, w [H, N, K] fp8, w_scale [1], config)``:
    the same launch also runs the query absorb that ``rocm_absorb_q_bmm`` would (aiter's
    fp8 batched GEMM with that tile ``config``) and returns its ``[H, B, N]`` bf16."""
    rows, heads, rd = q_rope.shape
    assert rd == _ROPE and k_nope.shape[-1] == _NOPE and k_rope.shape[-1] == _ROPE
    if kv_buffer.dim() == 3:  # [slots, 1, D], a pool's per-layer buffer
        assert kv_buffer.shape[1] == 1
        kv_buffer = kv_buffer[:, 0]
    assert kv_buffer.dim() == 2 and kv_buffer.shape[-1] >= _NOPE + _ROPE
    assert kv_buffer.stride(-1) == 1 and k_nope.stride(-1) == k_rope.stride(-1) == 1
    assert q_rope.stride(-1) == q_out.stride(-1) == 1
    assert positions.dim() == 2 and positions.shape[0] == 3
    if rows == 0:
        if q_absorb is None:
            return None
        x, w = q_absorb[:2]
        return x.new_empty((w.shape[0], 0, w.shape[1]))
    rotary_emb._match_cos_sin_cache_dtype(q_rope)
    k_nope = k_nope.reshape(rows, _NOPE)
    k_rope = k_rope.reshape(rows, _ROPE)
    prep_args = (
        kv_buffer,
        loc,
        skip_loc,
        k_nope,
        k_rope,
        q_rope,
        q_out,
        rotary_emb.cos_sin_cache,
        positions,
        rotary_emb.axis_map,
        kv_buffer.stride(0),
        k_nope.stride(0),
        k_rope.stride(0),
        q_rope.stride(0),
        q_rope.stride(1),
        q_out.stride(0),
        q_out.stride(1),
        positions.stride(0),
    )
    prep_meta = dict(H=heads, NOPE=_NOPE, RD=_ROPE, BLOCK_QH=_BLOCK_QH)
    prep_programs = 1 + triton.cdiv(heads, _BLOCK_QH)
    if q_absorb is None:
        _glm_loop_decode_prep_kernel[(rows, prep_programs)](
            *prep_args, **prep_meta, num_warps=2
        )
        return None
    x, w, w_scale, cfg = q_absorb
    m, h, k = x.shape
    n = w.shape[1]
    assert w.shape == (h, n, k) and x.stride(-1) == 1 and x.dtype == torch.bfloat16
    assert w.dtype == torch.float8_e4m3fn and cfg["GROUP_SIZE_M"] == 1
    block_m, block_n = cfg["BLOCK_SIZE_M"], cfg["BLOCK_SIZE_N"]
    assert n % block_n == 0
    c = torch.empty((h, m, n), dtype=torch.bfloat16, device=x.device)
    num_bmm = h * triton.cdiv(m, block_m) * (n // block_n)
    finfo = torch.finfo(w.dtype)
    _glm_loop_decode_prep_absorb_kernel[(num_bmm + rows * prep_programs,)](
        *prep_args,
        **prep_meta,
        a_ptr=x,
        b_ptr=w,
        b_scale_ptr=w_scale,
        c_ptr=c,
        M=m,
        stride_am=x.stride(0),
        stride_ab=x.stride(1),
        stride_bb=w.stride(0),
        stride_bk=w.stride(2),
        stride_bn=w.stride(1),
        N=n,
        K=k,
        NUM_BMM=num_bmm,
        PREP_PROGRAMS=prep_programs,
        DTYPE_MAX=finfo.max,
        DTYPE_MIN=-finfo.max,
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_N=block_n,
        BLOCK_SIZE_K=128,
        cache_modifier=cfg["cache_modifier"],
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
        waves_per_eu=cfg["waves_per_eu"],
        matrix_instr_nonkdim=cfg["matrix_instr_nonkdim"],
    )
    return c
