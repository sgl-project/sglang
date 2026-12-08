"""NoPE DSA front: FP8 query/gates, preshuffled FP8 index-K, and MXFP4 MLA KV."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.kvcache.dsa_quant_mxfp4 import _mxfp4_ds_mla_row


class Mxfp4DsMlaRows(NamedTuple):
    k_nope: torch.Tensor
    k_pe: torch.Tensor
    kv_cache: torch.Tensor
    loc: torch.Tensor
    dcp_size: int = 1
    dcp_rank: int = 0


@triton.jit
def _index_query_rows(
    pid,
    Q,
    G,
    Q8,
    W,
    ROWS,
    HEADS: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
    GATE_SCALE: tl.constexpr,
    SOFTMAX_SCALE: tl.constexpr,
    ROUND_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    # Match indexer_q_quant_head_gate, including the BF16 gate rounding point.
    rows = pid.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, 128)
    offsets = rows[:, None] * 128 + cols[None, :]
    q = tl.load(Q + offsets, rows[:, None] < ROWS, other=0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(q), 1), 1e-4)
    scale = amax * (1.0 / 448.0)
    if ROUND_SCALE:
        scale = tl.exp2(tl.ceil(tl.log2(scale)))
    quant = tl.minimum(tl.maximum(q / scale[:, None], -448.0), 448.0)
    tl.store(
        Q8 + offsets,
        quant.to(Q8.dtype.element_ty),
        rows[:, None] < ROWS,
    )
    gate = tl.load(
        G + (rows // HEADS) * tl.cast(GATE_STRIDE, tl.int64) + rows % HEADS,
        rows < ROWS,
        other=0,
    ).to(tl.float32)
    gate = (gate * GATE_SCALE).to(tl.bfloat16).to(tl.float32)
    tl.store(W + rows, gate * scale * SOFTMAX_SCALE, rows < ROWS)


@triton.jit
def _index_key_fp8(t, K, W, B, SLOT, CACHE_Q, CACHE_S, KS, SS, eps, INDEX_CAP):
    t = t.to(tl.int64)
    slot = tl.load(SLOT + t * tl.cast(SS, tl.int64)).to(tl.int64)
    # Like index_k_norm_store: skip negative locations, but write index slot 0.
    # Bound this branch independently: the MLA assertion is in another CTA.
    tl.device_assert(slot < INDEX_CAP, "fused FP8 index-K location is out of bounds")
    if (slot >= 0) & (slot < INDEX_CAP):
        D: tl.constexpr = 128
        PAGE: tl.constexpr = 64
        TOK_STRIDE: tl.constexpr = 132
        cols = tl.arange(0, D)
        x = tl.load(K + t * tl.cast(KS, tl.int64) + cols).to(tl.float32)[None, :]
        mean = tl.sum(x, axis=1) / D
        xbar = x - mean[:, None]
        var = tl.sum(xbar * xbar, axis=1) / D
        rstd = tl.rsqrt(var + eps)
        w = tl.load(W + cols).to(tl.float32)
        b = tl.load(B + cols).to(tl.float32)
        y = (x - mean[:, None]) * rstd[:, None] * w[None, :] + b[None, :]
        y = y.to(tl.bfloat16).to(tl.float32)
        amax = tl.max(tl.abs(y), axis=1)
        scale = tl.exp2(tl.ceil(tl.log2(tl.maximum(amax, 1e-4) / 448.0)))
        q = tl.clamp(y / scale[:, None], -448.0, 448.0).to(CACHE_Q.dtype.element_ty)
        page_base = (slot // PAGE) * (PAGE * TOK_STRIDE)
        tok = slot % PAGE
        dst = (
            page_base
            + (tok // 16) * (16 * D)
            + (cols // 16) * 256
            + (tok % 16) * 16
            + cols % 16
        )
        tl.store(CACHE_Q + dst[None, :], q)
        tl.store(
            CACHE_S + (page_base + PAGE * D + tok * 4) // 4 + tl.arange(0, 1), scale
        )


@triton.jit(do_not_specialize=["NUM_TOKENS", "Q_ROWS", "NUM_Q", "KV_CAP"])
def _dsa_fused_front_mxfp4_kernel(
    Q,
    G,
    Q8,
    W,
    K,
    NORM_W,
    NORM_B,
    SLOT,
    INDEX_Q,
    INDEX_S,
    K_NOPE,
    K_PE,
    KV_CACHE,
    NUM_TOKENS,
    Q_ROWS,
    NUM_Q,
    KV_CAP,
    INDEX_CAP,
    eps,
    HEADS: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
    GATE_SCALE: tl.constexpr,
    SOFTMAX_SCALE: tl.constexpr,
    ROUND_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    KS: tl.constexpr,
    XS: tl.constexpr,
    XC: tl.constexpr,
    RS: tl.constexpr,
    RC: tl.constexpr,
    SS: tl.constexpr,
    DCP_SIZE: tl.constexpr,
    DCP_RANK: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < NUM_Q:
        _index_query_rows(
            pid,
            Q,
            G,
            Q8,
            W,
            Q_ROWS,
            HEADS,
            GATE_STRIDE,
            GATE_SCALE,
            SOFTMAX_SCALE,
            ROUND_SCALE,
            BLOCK_M,
        )
    elif pid < NUM_Q + NUM_TOKENS:
        _index_key_fp8(
            pid - NUM_Q,
            K,
            NORM_W,
            NORM_B,
            SLOT,
            INDEX_Q,
            INDEX_S,
            KS,
            SS,
            eps,
            INDEX_CAP,
        )
    else:
        _mxfp4_ds_mla_row(
            (pid - NUM_Q - NUM_TOKENS).to(tl.int64),
            K_NOPE,
            K_PE,
            SLOT,
            KV_CACHE,
            XS,
            XC,
            RS,
            RC,
            SS,
            KV_CAP,
            DCP_SIZE=DCP_SIZE,
            DCP_RANK=DCP_RANK,
            SKIP_NEGATIVE=True,
        )


def dsa_fused_front_mxfp4(
    query: torch.Tensor,
    gate: torch.Tensor,
    key: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    eps: float,
    index_k_cache: torch.Tensor,
    mla_rows: Mxfp4DsMlaRows,
    softmax_scale: float,
    scale_fmt: str | None = "ue8m0",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scatter into the two caches at shared logical locations; return Q8 and gates.

    Index-K uses page-64 [FP8 tiles | fp32 scales], including slot 0. MLA uses
    400-byte rows and reserves local slot 0. Negative locations skip both stores.
    """
    assert query.ndim == 3 and query.shape[-1] == 128 and query.is_contiguous()
    tokens, heads, _ = query.shape
    assert heads > 0 and query.dtype == gate.dtype == key.dtype == torch.bfloat16
    assert gate.shape == (tokens, heads) and gate.stride(-1) == 1
    assert key.shape == (tokens, 128) and key.stride(-1) == 1
    for param in (norm_weight, norm_bias):
        assert param.shape == (128,) and param.dtype == torch.float32
        assert param.is_contiguous()
    assert index_k_cache.shape[1:] == (64, 132) and index_k_cache.is_contiguous()
    assert index_k_cache.dtype == torch.float8_e4m3fn
    k_nope, k_pe, kv_cache, loc, dcp_size, dcp_rank = mla_rows
    assert dcp_size >= 1 and 0 <= dcp_rank < dcp_size
    assert kv_cache.shape[1:] == (1, 400) and kv_cache.is_contiguous()
    assert kv_cache.dtype == torch.uint8
    assert loc.shape == (tokens,) and loc.dtype in (torch.int32, torch.int64)
    assert k_nope.shape == (tokens, 1, 512) and k_pe.shape == (tokens, 1, 64)
    assert k_nope.dtype == k_pe.dtype == torch.bfloat16
    assert all(
        t.device == query.device
        for t in (
            gate,
            key,
            norm_weight,
            norm_bias,
            index_k_cache,
            k_nope,
            k_pe,
            kv_cache,
            loc,
        )
    )
    assert scale_fmt in ("ue8m0", None)

    q8 = torch.empty_like(query, dtype=torch.float8_e4m3fn)
    weights = torch.empty((tokens, heads, 1), device=query.device, dtype=torch.float32)
    if tokens == 0:
        return q8, weights
    flat = index_k_cache.view(-1)
    block_m = 32
    num_q = triton.cdiv(tokens * heads, block_m)
    _dsa_fused_front_mxfp4_kernel[(num_q + 2 * tokens,)](
        query,
        gate,
        q8,
        weights,
        key,
        norm_weight,
        norm_bias,
        loc,
        flat,
        flat.view(torch.uint8).view(torch.float32),
        k_nope,
        k_pe,
        kv_cache,
        tokens,
        tokens * heads,
        num_q,
        kv_cache.shape[0],
        index_k_cache.shape[0] * 64,
        eps,
        heads,
        gate.stride(0),
        heads**-0.5,
        softmax_scale,
        scale_fmt is not None,
        block_m,
        key.stride(0),
        k_nope.stride(0),
        k_nope.stride(2),
        k_pe.stride(0),
        k_pe.stride(2),
        loc.stride(0),
        dcp_size,
        dcp_rank,
        num_warps=4,
        num_stages=0 if scale_fmt is not None else 2,
    )
    return q8, weights
