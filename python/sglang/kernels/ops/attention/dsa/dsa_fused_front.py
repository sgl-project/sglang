"""Kimi-K3.1 DSA decode front in one launch (gfx950): the FP8 indexer prologue and the
fp8_ds_mla latent KV store, after TokenSpeed's ``_index_k_write_pack_query_mla_kernel``
(lightseekorg/tokenspeed#3755).

Three disjoint program ranges of one grid, each the arithmetic of the kernel it replaces:

- ``[0, Q)``: ``indexer_q_quant_head_gate`` (query FP8 + BF16 head-gate weights);
- ``[Q, Q + K)``: the index key LayerNorm + ue8m0 FP8 index-K store
  (``index_k_norm_store`` / ``index_qk_prep_fp8``'s key half);
- ``[Q + K, Q + K + V)``: ``_quantize_k_cache_fast_kernel`` + ``set_mla_kv_buffer``'s
  scatter into the 656-byte fp8_ds_mla rows (``fp8_ds_mla_store``).

The query and key halves are ``dsa_prologue_hip._index_qk_prep_fp8_kernel``'s, and the
KV half is ``dsa_prologue_hip._fp8_ds_mla_store_kernel``'s; 4 launches -> 1 per layer.
"""

from __future__ import annotations

from typing import Optional

import msgspec
import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.dsa.dsa_prologue_hip import (
    _Q_ROWS_PER_PROGRAM,
    HEAD_DIM,
    _check_key_norm,
    _check_query_gate,
    _key_layer_norm,
    _local_slot,
)


class KvRowsStore(msgspec.Struct, frozen=True):
    """An fp8_ds_mla latent write as ``_write_mla_kv_buffer`` would launch it."""

    kv_buffer: torch.Tensor
    loc: torch.Tensor
    k_nope: torch.Tensor
    k_rope: Optional[torch.Tensor]
    scale_ue8m0: bool
    dcp_size: int = 1
    dcp_rank: int = 0
    reserved_skip_index: int = 0


@triton.jit
def _query_rows(
    Q,
    G,
    Q8,
    W,
    pid,
    Q_ROWS,
    HEADS: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
    GATE_SCALE: tl.constexpr,
    SOFTMAX_SCALE: tl.constexpr,
    ROUND_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    cols = tl.arange(0, 128)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    q = tl.load(
        Q + rows[:, None] * 128 + cols[None, :], rows[:, None] < Q_ROWS, other=0
    ).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(q), 1), 1e-4)
    scale = amax * (1.0 / 448.0)
    if ROUND_SCALE:
        scale = tl.exp2(tl.ceil(tl.log2(scale)))
    quant = tl.minimum(tl.maximum(q / scale[:, None], -448.0), 448.0)
    tl.store(Q8 + rows[:, None] * 128 + cols[None, :], quant, rows[:, None] < Q_ROWS)
    gate = tl.load(
        G + rows // HEADS * GATE_STRIDE + rows % HEADS, rows < Q_ROWS, other=0
    ).to(tl.float32)
    gate = (gate * GATE_SCALE).to(tl.bfloat16).to(tl.float32)
    tl.store(W + rows, gate * scale * SOFTMAX_SCALE, rows < Q_ROWS)


@triton.jit
def _index_key(
    K,
    NW,
    NB,
    LOC,
    CACHE_Q,
    CACHE_S,
    t,
    k_stride,
    eps,
    ROUND_SCALE: tl.constexpr,
    PAGE: tl.constexpr,
    TOK_STRIDE: tl.constexpr,
    PRESHUFFLE: tl.constexpr,
    DCP_SIZE: tl.constexpr,
    DCP_RANK: tl.constexpr,
):
    cols = tl.arange(0, 128)
    slot = _local_slot(LOC, t, DCP_SIZE, DCP_RANK)
    if slot >= 0:
        y = _key_layer_norm(K, t, k_stride, NW, NB, eps, 128)
        amax = tl.max(tl.abs(y), axis=1)
        scale = tl.maximum(amax, 1e-4) / 448.0
        if ROUND_SCALE:
            scale = tl.exp2(tl.ceil(tl.log2(scale)))
        inv = 1.0 / scale
        kq = tl.clamp(y * inv[:, None], -448.0, 448.0).to(CACHE_Q.dtype.element_ty)
        page_base = (slot // PAGE) * (PAGE * TOK_STRIDE)
        tok = slot % PAGE
        if PRESHUFFLE:
            dst = (
                page_base
                + (tok // 16) * (16 * 128)
                + (cols // 16) * 256
                + (tok % 16) * 16
                + cols % 16
            )
        else:
            dst = page_base + tok * 128 + cols
        tl.store(CACHE_Q + dst[None, :], kq)
        tl.store(
            CACHE_S + (page_base + PAGE * 128 + tok * 4) // 4 + tl.arange(0, 1),
            scale,
        )


@triton.jit
def _kv_row(
    NOPE,
    ROPE,
    KV_LOC,
    DST_Q,
    DST_S,
    DST_R,
    t,
    nope_stride,
    rope_stride,
    reserved_skip_index,
    ROW_STRIDE: tl.constexpr,
    DIM_NOPE: tl.constexpr,
    DIM_ROPE: tl.constexpr,
    TILES: tl.constexpr,
    SCALE_UE8M0: tl.constexpr,
    FP8_MIN: tl.constexpr,
    FP8_MAX: tl.constexpr,
    KV_DCP_SIZE: tl.constexpr,
    KV_DCP_RANK: tl.constexpr,
):
    t = t.to(tl.int64)
    loc = tl.load(KV_LOC + t).to(tl.int64)
    if (loc != reserved_skip_index) & (loc % KV_DCP_SIZE == KV_DCP_RANK):
        row = loc // KV_DCP_SIZE
        tiles = tl.arange(0, TILES)
        offs = tl.arange(0, 128)
        y = tl.load(NOPE + t * nope_stride + tiles[:, None] * 128 + offs[None, :]).to(
            tl.float32
        )
        y_s = tl.max(tl.abs(y), axis=1) / FP8_MAX
        if SCALE_UE8M0:
            bits = tl.maximum(y_s, 1e-4).to(tl.int32, bitcast=True)
            e = (bits >> 23) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
            y_s = (e << 23).to(tl.float32, bitcast=True)
        y_s_inv = 1.0 / y_s
        y_q = tl.clamp(y * y_s_inv[:, None], FP8_MIN, FP8_MAX).to(
            DST_Q.dtype.element_ty
        )
        tl.store(DST_Q + row * ROW_STRIDE + tiles[:, None] * 128 + offs[None, :], y_q)
        tl.store(DST_S + row * (ROW_STRIDE // 4) + DIM_NOPE // 4 + tiles, y_s)
        if DIM_ROPE > 0:
            r = tl.arange(0, DIM_ROPE)
            tl.store(
                DST_R + row * (ROW_STRIDE // 2) + (DIM_NOPE + 4 * TILES) // 2 + r,
                tl.load(ROPE + t * rope_stride + r),
            )


@triton.jit(do_not_specialize=["Q_ROWS", "NUM_Q", "NUM_K", "k_stride"])
def _dsa_front_fp8_kernel(
    Q,
    G,
    Q8,
    W,
    K,
    NW,
    NB,
    LOC,
    CACHE_Q,
    CACHE_S,
    NOPE,
    ROPE,
    KV_LOC,
    DST_Q,
    DST_S,
    DST_R,
    Q_ROWS,
    NUM_Q,
    NUM_K,
    k_stride,
    eps,
    nope_stride,
    rope_stride,
    reserved_skip_index,
    HEADS: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
    GATE_SCALE: tl.constexpr,
    SOFTMAX_SCALE: tl.constexpr,
    ROUND_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    PAGE: tl.constexpr,
    TOK_STRIDE: tl.constexpr,
    PRESHUFFLE: tl.constexpr,
    DCP_SIZE: tl.constexpr,
    DCP_RANK: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    DIM_NOPE: tl.constexpr,
    DIM_ROPE: tl.constexpr,
    TILES: tl.constexpr,
    SCALE_UE8M0: tl.constexpr,
    FP8_MIN: tl.constexpr,
    FP8_MAX: tl.constexpr,
    KV_DCP_SIZE: tl.constexpr,
    KV_DCP_RANK: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < NUM_Q:
        _query_rows(
            Q, G, Q8, W, pid, Q_ROWS, HEADS, GATE_STRIDE, GATE_SCALE, SOFTMAX_SCALE,
            ROUND_SCALE, BLOCK_M,
        )  # fmt: skip
    elif pid < NUM_Q + NUM_K:
        _index_key(
            K, NW, NB, LOC, CACHE_Q, CACHE_S, pid - NUM_Q, k_stride, eps, ROUND_SCALE,
            PAGE, TOK_STRIDE, PRESHUFFLE, DCP_SIZE, DCP_RANK,
        )  # fmt: skip
    else:
        _kv_row(
            NOPE, ROPE, KV_LOC, DST_Q, DST_S, DST_R, pid - NUM_Q - NUM_K, nope_stride,
            rope_stride, reserved_skip_index, ROW_STRIDE, DIM_NOPE, DIM_ROPE, TILES,
            SCALE_UE8M0, FP8_MIN, FP8_MAX, KV_DCP_SIZE, KV_DCP_RANK,
        )  # fmt: skip


def _kv_launch_args(kv: KvRowsStore) -> tuple[int, tuple, dict]:
    """(rows, positional args, constexprs) of the KV half, as fp8_ds_mla_store checks."""
    k_nope = kv.k_nope
    nope = k_nope.reshape(k_nope.shape[0], -1) if k_nope.ndim == 3 else k_nope
    dim_nope = nope.shape[1]
    k_rope = kv.k_rope
    if k_rope is None or k_rope.numel() == 0:
        rope, dim_rope = nope, 0
    else:
        rope = k_rope.reshape(k_rope.shape[0], -1) if k_rope.ndim == 3 else k_rope
        dim_rope = rope.shape[1]
    assert nope.dtype == torch.bfloat16 and nope.stride(-1) == 1
    assert dim_rope == 0 or (rope.dtype == torch.bfloat16 and rope.stride(-1) == 1)
    assert dim_nope % 128 == 0 and dim_rope in (0, 64)
    tiles = dim_nope // 128
    row_bytes = dim_nope + 4 * tiles + 2 * dim_rope
    buf = kv.kv_buffer
    row_stride = buf.stride(0) * buf.element_size()
    assert buf.shape[-1] * buf.element_size() == row_bytes
    assert row_stride % 4 == 0 and buf.stride(-1) == 1
    flat = torch.as_strided(
        buf.view(torch.uint8), ((buf.shape[0] - 1) * row_stride + row_bytes,), (1,)
    )
    fp8 = torch.float8_e4m3fn
    rows = min(nope.shape[0], kv.loc.numel())
    args = (
        nope,
        rope,
        kv.loc,
        flat.view(fp8),
        flat.view(torch.float32),
        flat.view(torch.bfloat16),
    )
    scalars = (nope.stride(0), rope.stride(0), kv.reserved_skip_index)
    constexprs = dict(
        ROW_STRIDE=row_stride,
        DIM_NOPE=dim_nope,
        DIM_ROPE=dim_rope,
        TILES=tiles,
        SCALE_UE8M0=kv.scale_ue8m0,
        FP8_MIN=torch.finfo(fp8).min,
        FP8_MAX=torch.finfo(fp8).max,
        KV_DCP_SIZE=kv.dcp_size,
        KV_DCP_RANK=kv.dcp_rank,
    )
    return rows, args + scalars, constexprs


def dsa_front_fp8(
    query: torch.Tensor,
    gate: torch.Tensor,
    softmax_scale: float,
    scale_fmt: Optional[str],
    key: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    eps: float,
    index_k_cache: Optional[torch.Tensor],
    loc: torch.Tensor,
    kv: KvRowsStore,
    *,
    page_size: int = 64,
    preshuffle: bool = True,
    dcp_size: int = 1,
    dcp_rank: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``index_qk_prep_fp8`` (same arguments and returns) plus ``kv``'s fp8_ds_mla
    latent write, in one launch."""
    tokens, heads = _check_query_gate(query, gate)
    num_keys = _check_key_norm(key, norm_weight, norm_bias, loc)
    if index_k_cache is None:
        num_keys = 0
    q8 = torch.empty_like(query, dtype=torch.float8_e4m3fn)
    weights = torch.empty((tokens, heads, 1), device=query.device, dtype=torch.float32)
    q_programs = triton.cdiv(tokens * heads, _Q_ROWS_PER_PROGRAM)
    kv_rows, kv_args, kv_constexprs = _kv_launch_args(kv)
    if q_programs + num_keys + kv_rows == 0:
        return q8, weights
    if index_k_cache is None:
        flat = q8.view(-1)
        scales = weights.view(-1)
    else:
        flat = index_k_cache.reshape(-1).view(torch.uint8).view(torch.float8_e4m3fn)
        scales = flat.view(torch.uint8).view(torch.float32)
    _dsa_front_fp8_kernel[(q_programs + num_keys + kv_rows,)](
        query,
        gate,
        q8,
        weights,
        key,
        norm_weight,
        norm_bias,
        loc,
        flat,
        scales,
        *kv_args[:6],
        tokens * heads,
        q_programs,
        num_keys,
        key.stride(0),
        eps,
        *kv_args[6:],
        HEADS=heads,
        GATE_STRIDE=gate.stride(0),
        GATE_SCALE=heads**-0.5,
        SOFTMAX_SCALE=softmax_scale,
        ROUND_SCALE=scale_fmt is not None,
        BLOCK_M=_Q_ROWS_PER_PROGRAM,
        PAGE=page_size,
        TOK_STRIDE=HEAD_DIM + 4,
        PRESHUFFLE=preshuffle,
        DCP_SIZE=dcp_size,
        DCP_RANK=dcp_rank,
        **kv_constexprs,
    )
    return q8, weights
