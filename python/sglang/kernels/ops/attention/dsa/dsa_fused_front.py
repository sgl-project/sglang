"""Kimi-K3.1 DSA verify front in one launch (gfx950): the FP8 indexer prologue and the
fp8_ds_mla latent KV store, after TokenSpeed's ``_index_k_write_pack_query_mla_kernel``
(lightseekorg/tokenspeed#3755).

Three disjoint program ranges of one grid, each running the device code of the launch
it replaces (``dsa_prologue_hip``'s ``@triton.jit`` helpers):

- ``[0, Q)``: the query FP8 quant + BF16 head-gate weights (``_index_query_rows``);
- ``[Q, Q + K)``: the index key LayerNorm + ue8m0 FP8 index-K store (``_index_key_fp8``);
- ``[Q + K, Q + K + V)``: the fp8_ds_mla tile quant + scatter (``_fp8_ds_mla_row``).

``index_qk_prep_fp8`` + ``fp8_ds_mla_store``: 2 launches -> 1 per layer (4 -> 1 against
the stock indexer prologue and KV write).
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
    _fp8_ds_mla_args,
    _fp8_ds_mla_row,
    _index_k_pages,
    _index_key_fp8,
    _index_query_rows,
    index_qk_prep_fp8,
)


class KvRowsStore(msgspec.Struct, frozen=True):
    """One fp8_ds_mla latent write: ``fp8_ds_mla_store``'s arguments."""

    kv_buffer: torch.Tensor
    loc: torch.Tensor
    k_nope: torch.Tensor
    k_rope: Optional[torch.Tensor]
    scale_ue8m0: bool
    dcp_size: int = 1
    dcp_rank: int = 0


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
        _index_query_rows(
            Q, G, Q8, W, pid, Q_ROWS, HEADS, GATE_STRIDE, GATE_SCALE, SOFTMAX_SCALE,
            ROUND_SCALE, BLOCK_M,
        )  # fmt: skip
    elif pid < NUM_Q + NUM_K:
        _index_key_fp8(
            K, NW, NB, LOC, CACHE_Q, CACHE_S, pid - NUM_Q, k_stride, eps, ROUND_SCALE,
            PAGE, TOK_STRIDE, PRESHUFFLE, DCP_SIZE, DCP_RANK,
        )  # fmt: skip
    else:
        _fp8_ds_mla_row(
            NOPE, ROPE, KV_LOC, DST_Q, DST_S, DST_R, pid - NUM_Q - NUM_K, nope_stride,
            rope_stride, reserved_skip_index, ROW_STRIDE, DIM_NOPE, DIM_ROPE, TILES,
            SCALE_UE8M0, FP8_MIN, FP8_MAX, KV_DCP_SIZE, KV_DCP_RANK,
        )  # fmt: skip


def dsa_front_fp8(
    query: torch.Tensor,
    gate: torch.Tensor,
    softmax_scale: float,
    scale_fmt: Optional[str],
    key: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    eps: float,
    index_k_cache: torch.Tensor,
    loc: torch.Tensor,
    *,
    kv: KvRowsStore,
    page_size: int = 64,
    preshuffle: bool = True,
    dcp_size: int = 1,
    dcp_rank: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``index_qk_prep_fp8`` (same arguments, checks and returns) plus ``kv``'s
    ``fp8_ds_mla_store``, in one launch."""
    tokens, heads = _check_query_gate(query, gate)
    num_keys = _check_key_norm(key, norm_weight, norm_bias, loc)
    kv_rows, kv_args, kv_constexprs = _fp8_ds_mla_args(
        kv.kv_buffer, kv.loc, kv.k_nope, kv.k_rope, scale_ue8m0=kv.scale_ue8m0
    )
    if kv_rows == 0:
        return index_qk_prep_fp8(
            query,
            gate,
            softmax_scale,
            scale_fmt,
            key,
            norm_weight,
            norm_bias,
            eps,
            index_k_cache,
            loc,
            page_size=page_size,
            preshuffle=preshuffle,
            dcp_size=dcp_size,
            dcp_rank=dcp_rank,
        )
    q8 = torch.empty_like(query, dtype=torch.float8_e4m3fn)
    weights = torch.empty((tokens, heads, 1), device=query.device, dtype=torch.float32)
    q_programs = triton.cdiv(tokens * heads, _Q_ROWS_PER_PROGRAM)
    if q_programs + num_keys + kv_rows == 0:
        return q8, weights
    flat, scales = _index_k_pages(index_k_cache, page_size)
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
        KV_DCP_SIZE=kv.dcp_size,
        KV_DCP_RANK=kv.dcp_rank,
        **kv_constexprs,
    )
    return q8, weights
