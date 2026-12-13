"""MXFP4 index keys of the Kimi-K3.1 DSA indexer on gfx950, in AITER's FP4 MQA-logits pages.

A 64-key page holds the e2m1 payload as [4 chunks, 64 keys, 16 bytes] (4096 B) and the
ue8m0 exponents as [4 chunks, 64 keys] with the key axis a transposed 16 x 4 tile (256 B);
chunk c covers head dims [32c, 32c + 32). Decode and target verify score the pages with
AITER's row-group kernel, a request's rows off one read of each key; prefill gathers the
keys of every DCP rank and scores them, staged back into pages, with its prefill kernel.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple, Optional

import torch
import triton
import triton.language as tl
from triton.language.target_info import is_hip_cdna4

from sglang.kernels.ops.kvcache.mla_buffer import (
    Fp8DsMlaRows,
    fp8_ds_mla_row_views,
    set_mla_kv_buffer_fp8_ds_mla_covered,
    store_fp8_ds_mla_block,
)
from sglang.kernels.ops.quantization.fp4_indexer_quant import _fp4_e2m1_code_rne

PAGE_KEYS = 64
HEAD_DIM = 128
PAYLOAD_PAGE_BYTES = PAGE_KEYS * HEAD_DIM // 2
SCALE_PAGE_BYTES = PAGE_KEYS * HEAD_DIM // 32
# a gathered key: 64 payload bytes, then its 4 exponents in chunk order
ROW_BYTES = HEAD_DIM // 2 + HEAD_DIM // 32
_Q_HEADS_PER_PROGRAM = 16
_FRONT_Q_HEADS_PER_PROGRAM = 4


@dataclass(frozen=True)
class Fp4IndexQuery:
    """MXFP4 indexer queries; they slice by row like the FP8 query tensor they replace."""

    payload: torch.Tensor  # [T, H, 64] e2m1
    # [T, 1, 4, 16, 4] ue8m0, head h of chunk c at [t, 0, c, h % 16, h // 16]
    scale: torch.Tensor

    @property
    def shape(self) -> torch.Size:
        return self.payload.shape

    @property
    def device(self) -> torch.device:
        return self.payload.device

    def __getitem__(self, rows: slice) -> Fp4IndexQuery:
        return Fp4IndexQuery(self.payload[rows], self.scale[rows])


class Fp4IndexKeys(NamedTuple):
    """Gathered FP4 keys staged into pages in order, the first num_keys of them real."""

    payload: torch.Tensor  # [P, 4096]
    scale: torch.Tensor  # [P, 256]
    num_keys: int


@triton.jit
def _pack_fp4_groups(values, HEAD_ROWS: tl.constexpr):
    """Match software RNE: NaNs encode as +6 and zero nibbles have no sign bit."""
    groups = tl.reshape(values, (HEAD_ROWS, 4, 32))
    amax = tl.max(tl.abs(groups), axis=2)
    bits = tl.maximum(amax / 6.0, 1.0e-4).to(tl.int32, bitcast=True)
    exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0)
    exp = tl.minimum(tl.maximum(exp, 1), 254)
    scale = (exp << 23).to(tl.float32, bitcast=True)[:, :, None]
    if is_hip_cdna4():
        lo, hi = tl.split(
            tl.reshape(tl.minimum(groups, float("inf")), (HEAD_ROWS, 4, 16, 2))
        )
        packed = tl.inline_asm_elementwise(
            "v_cvt_scalef32_pk_fp4_f32 $0, $1, $2, $3",
            "=v,v,v,v",
            [lo, hi, tl.broadcast_to(scale, lo.shape)],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        ).to(tl.uint8)
        nonzero_sign_bits = ((packed & 0x77) + 0x77) & 0x88
        packed &= 0x77 | nonzero_sign_bits
    else:
        lo, hi = tl.split(tl.reshape(groups / scale, (HEAD_ROWS, 4, 16, 2)))
        packed = _fp4_e2m1_code_rne(lo) | (_fp4_e2m1_code_rne(hi) << 4)
    return tl.reshape(packed, (HEAD_ROWS, 64)), exp.to(tl.uint8)


@triton.jit
def _pack_q_fp4_head_gate_block(
    t,
    g,
    Q,
    G,
    QP,
    QS,
    W,
    HEADS: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
    GATE_SCALE: tl.constexpr,
    SOFTMAX_SCALE: tl.constexpr,
    HB: tl.constexpr,
):
    # HB of a token's heads, as quantize_fp4_indexer_row quantizes each of them; the
    # scale tile spans 64 heads and AITER reads the unused slots, which get 0
    h = g * HB + tl.arange(0, HB)
    values = tl.load(
        Q + (t * HEADS + h)[:, None] * 128 + tl.arange(0, 128)[None, :],
    ).to(tl.float32)
    packed, exp = _pack_fp4_groups(values, HB)
    tl.store(
        QP + (t * HEADS + h)[:, None] * 64 + tl.arange(0, 64)[None, :],
        packed,
    )
    chunks = tl.arange(0, 4)
    tl.store(
        QS + t * 256 + chunks[None, :] * 64 + (h % 16 * 4 + h // 16)[:, None],
        exp.to(tl.uint8),
    )
    # Real-head programs also zero the unused 16-head scale tiles so no padding-only
    # programs are launched.
    if HEADS == 32:
        tl.store(
            QS + t * 256 + chunks[None, :] * 64 + (h % 16 * 4 + h // 16 + 2)[:, None],
            tl.zeros((HB, 4), dtype=tl.uint8),
        )
    elif HEADS < 64:
        if g < (16 // HB):
            pad_h = g * HB + tl.arange(0, HB)
            for pad_tile in tl.static_range(HEADS // 16, 4):
                tl.store(
                    QS
                    + t * 256
                    + chunks[None, :] * 64
                    + (pad_h * 4 + pad_tile)[:, None],
                    tl.zeros((HB, 4), dtype=tl.uint8),
                )
    # the FP8 path's BF16 rounding point of the gate, without a query scale
    gate = tl.load(G + t * GATE_STRIDE + h).to(tl.float32)
    gate = (gate * GATE_SCALE).to(tl.bfloat16).to(tl.float32)
    tl.store(W + t * HEADS + h, (gate * SOFTMAX_SCALE).to(W.dtype.element_ty))


@triton.jit
def _quant_store_fp4_index_k_row(values, loc, PAYLOAD, SCALE):
    packed, exp = _pack_fp4_groups(values, 1)
    page, slot = loc // 64, loc % 64
    byte = tl.arange(0, 64)
    tl.store(
        PAYLOAD + page * 4096 + byte // 16 * 1024 + slot * 16 + byte % 16,
        tl.reshape(packed, (64,)),
    )
    chunks = tl.arange(0, 4)
    tl.store(
        SCALE + page * 256 + chunks * 64 + slot % 16 * 4 + slot // 16,
        tl.reshape(exp, (4,)),
    )


@triton.jit
def _q_fp4_head_gate_kernel(
    Q,
    G,
    QP,
    QS,
    W,
    HEADS: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
    GATE_SCALE: tl.constexpr,
    SOFTMAX_SCALE: tl.constexpr,
    HB: tl.constexpr,
):
    _pack_q_fp4_head_gate_block(
        tl.program_id(0),
        tl.program_id(1),
        Q,
        G,
        QP,
        QS,
        W,
        HEADS,
        GATE_STRIDE,
        GATE_SCALE,
        SOFTMAX_SCALE,
        HB,
    )


def indexer_q_fp4_head_gate(
    query: torch.Tensor,
    gate: torch.Tensor,
    softmax_scale: float,
    weights_dtype: torch.dtype = torch.float32,
) -> tuple[Fp4IndexQuery, torch.Tensor]:
    """MXFP4 of the no-RoPE indexer query and its weights
    float(bf16(gate * heads**-0.5)) * softmax_scale [T, H, 1], as indexer_q_quant_head_gate returns
    them but without a query scale (the kernels apply the group scales). The prefill kernel reads
    bf16 weights: pass softmax_scale 1 and apply it as its weight_scale."""
    assert query.is_cuda and query.dtype == torch.bfloat16
    assert query.ndim == 3 and query.shape[-1] == HEAD_DIM and query.is_contiguous()
    tokens, heads, _ = query.shape
    assert heads % 16 == 0 and heads <= 64, (
        f"{heads} heads: AITER takes 16-head groups up to 64"
    )
    assert gate.shape == (tokens, heads) and gate.stride(-1) == 1
    payload = torch.empty(
        (tokens, heads, HEAD_DIM // 2), dtype=torch.uint8, device=query.device
    )
    scale = torch.empty((tokens, 1, 4, 16, 4), dtype=torch.uint8, device=query.device)
    weights = torch.empty((tokens, heads, 1), dtype=weights_dtype, device=query.device)
    if tokens:
        hb = _Q_HEADS_PER_PROGRAM
        _q_fp4_head_gate_kernel[(tokens, heads // hb)](
            query,
            gate,
            payload,
            scale,
            weights,
            heads,
            gate.stride(0),
            heads**-0.5,
            softmax_scale,
            hb,
        )
    return Fp4IndexQuery(payload, scale), weights


@triton.jit
def _store_fp4_index_k_kernel(K, LOC, PAYLOAD, SCALE, K_STRIDE: tl.constexpr):
    t = tl.program_id(0)
    loc = tl.load(LOC + t).to(tl.int64)
    if loc < 0:
        return
    values = tl.load(K + t * K_STRIDE + tl.arange(0, 128)).to(tl.float32)
    _quant_store_fp4_index_k_row(values, loc, PAYLOAD, SCALE)


def store_fp4_index_k(
    key: torch.Tensor, payload: torch.Tensor, scale: torch.Tensor, loc: torch.Tensor
) -> None:
    """Quantize [T, 128] keys into their pages at row ``loc``; a negative loc skips the key."""
    assert key.shape[-1] == HEAD_DIM and key.stride(-1) == 1
    assert payload.dtype == scale.dtype == torch.uint8
    assert payload.shape[1:] == (PAYLOAD_PAGE_BYTES,) and scale.shape[1:] == (
        SCALE_PAGE_BYTES,
    )
    tokens = min(key.shape[0], loc.shape[0])
    if tokens:
        _store_fp4_index_k_kernel[(tokens,)](key, loc, payload, scale, key.stride(0))


@triton.jit
def _fp4_k_norm_store_and_q_head_gate_kernel(
    K,
    KN_W,
    KN_B,
    LOC,
    K_PAYLOAD,
    K_SCALE,
    Q,
    G,
    QP,
    QS,
    W,
    Q_TOKENS,
    K_TOKENS,
    K_STRIDE: tl.constexpr,
    LOC_STRIDE,
    KN_EPS,
    HEADS: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
    GATE_SCALE: tl.constexpr,
    SOFTMAX_SCALE: tl.constexpr,
    HB: tl.constexpr,
    Q_GROUPS: tl.constexpr,
    K_DCP_RANK: tl.constexpr,
    K_DCP_WORLD_SIZE: tl.constexpr,
    MLA_DCP_RANK: tl.constexpr,
    MLA_DCP_WORLD_SIZE: tl.constexpr,
    MLA_Q,
    MLA_S,
    MLA_ROPE,
    MLA_K_NOPE,
    MLA_K_ROPE,
    mla_k_nope_stride,
    mla_k_rope_stride,
    MLA_ROW_BYTES: tl.constexpr,
    MLA_NOPE_BLOCKS: tl.constexpr,
    MLA_DIM_ROPE: tl.constexpr,
    FP8_MIN: tl.constexpr,
    FP8_MAX: tl.constexpr,
    MLA_SCALE_UE8M0: tl.constexpr,
):
    t = tl.program_id(0)
    g = tl.program_id(1)
    if MLA_NOPE_BLOCKS > 0:
        if g > Q_GROUPS:
            if t >= K_TOKENS:
                return
            loc = tl.load(LOC + t * LOC_STRIDE).to(tl.int64)
            # slot 0 is the pool's reserved padding row
            if loc <= 0 or loc % MLA_DCP_WORLD_SIZE != MLA_DCP_RANK:
                return
            store_fp8_ds_mla_block(
                t.to(tl.int64),
                g - Q_GROUPS - 1,
                loc // MLA_DCP_WORLD_SIZE * MLA_ROW_BYTES,
                MLA_Q,
                MLA_S,
                MLA_ROPE,
                MLA_K_NOPE,
                MLA_K_ROPE,
                mla_k_nope_stride,
                mla_k_rope_stride,
                MLA_NOPE_BLOCKS,
                MLA_DIM_ROPE,
                FP8_MIN,
                FP8_MAX,
                MLA_SCALE_UE8M0,
            )
            return
    if g == Q_GROUPS:
        if t >= K_TOKENS:
            return
        loc = tl.load(LOC + t * LOC_STRIDE).to(tl.int64)
        # slot 0 is the reserved padding row; padding programs must not write it concurrently
        if loc <= 0:
            return
        if K_DCP_WORLD_SIZE > 1:
            if loc % K_DCP_WORLD_SIZE != K_DCP_RANK:
                return
            loc = loc // K_DCP_WORLD_SIZE
        cols = tl.arange(0, 128)
        # 2D [1, 128] axis=1 reduction matches Fp32LayerNormHip / layernorm_gated tree order.
        x = tl.load(K + t * K_STRIDE + cols[None, :]).to(tl.float32)
        mean = tl.sum(x, axis=1) / 128.0
        xbar = x - mean[:, None]
        var = tl.sum(xbar * xbar, axis=1) / 128.0
        rstd = tl.rsqrt(var + KN_EPS)
        w = tl.load(KN_W + cols).to(tl.float32)
        b = tl.load(KN_B + cols).to(tl.float32)
        values = tl.reshape(
            ((x - mean[:, None]) * rstd[:, None] * w[None, :] + b[None, :])
            .to(tl.bfloat16)
            .to(tl.float32),
            (128,),
        )
        _quant_store_fp4_index_k_row(values, loc, K_PAYLOAD, K_SCALE)
        return

    if t >= Q_TOKENS:
        return
    _pack_q_fp4_head_gate_block(
        t,
        g,
        Q,
        G,
        QP,
        QS,
        W,
        HEADS,
        GATE_STRIDE,
        GATE_SCALE,
        SOFTMAX_SCALE,
        HB,
    )


def front_covered(
    heads: int, norm_weight: torch.Tensor, norm_bias: Optional[torch.Tensor]
) -> bool:
    """Whether indexer_fp4_front_prenorm takes an indexer of ``heads`` 128-dim
    heads and this k_norm: AITER's FP4 query layout packs 16-head groups, at most
    64 heads, and the fused LayerNorm is FP32 affine with a bias over 128."""
    return (
        heads % 16 == 0
        and 0 < heads <= 64
        and norm_bias is not None
        and norm_weight.dtype == norm_bias.dtype == torch.float32
        and norm_weight.shape == norm_bias.shape == (HEAD_DIM,)
        and norm_weight.is_contiguous()
        and norm_bias.is_contiguous()
    )


def _check_front_tensors(key, norm, loc, k_payload, k_scale, query, gate) -> None:
    if k_payload.shape[0] != k_scale.shape[0]:
        raise ValueError(
            f"k_payload pages ({k_payload.shape[0]}) and k_scale pages "
            f"({k_scale.shape[0]}) must match"
        )
    device = query.device
    assert query.is_cuda and all(
        t.device == device for t in (key, *norm, loc, k_payload, k_scale, gate)
    )
    assert key.dtype == query.dtype == gate.dtype == torch.bfloat16
    assert key.ndim == 2 and key.shape[-1] == HEAD_DIM and key.stride(-1) == 1
    assert loc.ndim == 1
    assert loc.dtype in (torch.int32, torch.int64)
    assert k_payload.dtype == k_scale.dtype == torch.uint8
    assert k_payload.is_contiguous() and k_scale.is_contiguous()
    assert k_payload.shape[1:] == (PAYLOAD_PAGE_BYTES,)
    assert k_scale.shape[1:] == (SCALE_PAGE_BYTES,)
    assert query.ndim == 3 and query.shape[-1] == HEAD_DIM and query.is_contiguous()
    assert gate.shape == query.shape[:2] and gate.stride(-1) == 1


def front_operands_covered(
    *,
    key: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: Optional[torch.Tensor],
    k_payload: torch.Tensor,
    k_scale: torch.Tensor,
    loc: torch.Tensor,
    query: torch.Tensor,
    gate: torch.Tensor,
) -> bool:
    """Full operand coverage check for indexer_fp4_front_prenorm."""
    if query.ndim != 3 or key.ndim != 2 or loc.ndim != 1 or gate.ndim != 2:
        return False
    heads = query.shape[1]
    if not front_covered(heads, norm_weight, norm_bias):
        return False
    device = query.device
    return (
        query.is_cuda
        and all(
            t.device == device
            for t in (key, norm_weight, norm_bias, loc, k_payload, k_scale, gate)
        )
        and key.dtype == query.dtype == gate.dtype == torch.bfloat16
        and key.shape[-1] == HEAD_DIM
        and key.stride(-1) == 1
        and loc.dtype in (torch.int32, torch.int64)
        and k_payload.dtype == k_scale.dtype == torch.uint8
        and k_payload.is_contiguous()
        and k_scale.is_contiguous()
        and k_payload.shape[0] == k_scale.shape[0]
        and k_payload.shape[1:] == (PAYLOAD_PAGE_BYTES,)
        and k_scale.shape[1:] == (SCALE_PAGE_BYTES,)
        and query.shape[-1] == HEAD_DIM
        and query.is_contiguous()
        and gate.shape == query.shape[:2]
        and gate.stride(-1) == 1
    )


class _FrontMlaArgs(NamedTuple):
    """The MLA store's kernel arguments; zero nope blocks compile it out."""

    tensors: tuple
    nope: int = 0
    rope: int = 0
    row_bytes: int = 0


def _front_mla_args(
    key: torch.Tensor,
    k_tokens: int,
    mla_rows: Optional[Fp8DsMlaRows],
    mla_kv_buffer: Optional[torch.Tensor],
) -> _FrontMlaArgs:
    if mla_rows is None:
        return _FrontMlaArgs(tensors=(key,) * 5 + (0, 0))
    k_nope, k_rope = mla_rows.k_nope, mla_rows.k_rope
    if mla_kv_buffer is None:
        raise ValueError("mla_rows requires mla_kv_buffer")
    if {mla_kv_buffer.device, k_nope.device, k_rope.device} != {key.device}:
        raise ValueError(
            f"MLA KV buffer on {mla_kv_buffer.device}, k_nope on {k_nope.device}, "
            f"k_rope on {k_rope.device} must all be on the indexer device {key.device}"
        )
    assert set_mla_kv_buffer_fp8_ds_mla_covered(mla_kv_buffer, k_nope, k_rope)
    if (
        k_nope.ndim != 2
        or k_rope.ndim != 2
        or k_nope.shape[0] != k_rope.shape[0]
        or k_nope.shape[0] < k_tokens
    ):
        raise ValueError(
            f"MLA k_nope {tuple(k_nope.shape)} and k_rope {tuple(k_rope.shape)} "
            f"must be 2-D with equal row counts >= {k_tokens}"
        )
    nope, rope = k_nope.shape[-1], k_rope.shape[-1]
    return _FrontMlaArgs(
        tensors=(
            *fp8_ds_mla_row_views(mla_kv_buffer, nope, rope),
            k_nope,
            k_rope,
            k_nope.stride(0),
            k_rope.stride(0),
        ),
        nope=nope,
        rope=rope,
        row_bytes=mla_kv_buffer.shape[-1],
    )


def indexer_fp4_front_prenorm(
    *,
    key: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    norm_eps: float,
    k_payload: torch.Tensor,
    k_scale: torch.Tensor,
    loc: torch.Tensor,
    query: torch.Tensor,
    gate: torch.Tensor,
    softmax_scale: float,
    k_dcp_world_size: int = 1,
    k_dcp_rank: int = 0,
    mla_rows: Optional[Fp8DsMlaRows] = None,
    mla_kv_buffer: Optional[torch.Tensor] = None,
    mla_scale_ue8m0: bool = False,
    mla_dcp_world_size: int = 1,
    mla_dcp_rank: int = 0,
) -> tuple[Fp4IndexQuery, torch.Tensor]:
    """k_norm, the MXFP4 index-K store and the MXFP4 indexer query/gate pack in
    one launch, plus the fp8_ds_mla store of ``mla_rows`` when given.

    Takes BF16 key [Tk, 128], query [Tq, H, 128] and gate [Tq, H] (front_covered
    for H and the norm), contiguous 64-key uint8 pages (4096 B payload, 256 B
    scale) and int32/int64 loc, a negative loc skipping its key. A row's
    LayerNorm is Fp32LayerNormHip's single-row kernel bit for bit (its multi-row
    tiles differ by FP32 summation order). ``mla_rows`` use the MLA pool's own
    DCP ownership independently of the index keys, byte for byte as
    set_mla_kv_buffer_fp8_ds_mla_triton; ``mla_rows.stored`` is then set.
    """
    tokens, heads, _ = query.shape
    assert front_covered(heads, norm_weight, norm_bias), heads
    _check_front_tensors(
        key, (norm_weight, norm_bias), loc, k_payload, k_scale, query, gate
    )
    if k_dcp_world_size < 1 or not (0 <= k_dcp_rank < k_dcp_world_size):
        raise ValueError(
            f"invalid k_dcp rank/world: rank={k_dcp_rank}, world={k_dcp_world_size}"
        )
    if not 0 <= mla_dcp_rank < mla_dcp_world_size:
        raise ValueError(
            f"invalid MLA DCP rank/world: {mla_dcp_rank}/{mla_dcp_world_size}"
        )
    device = query.device
    q_payload = torch.empty(
        (tokens, heads, HEAD_DIM // 2), dtype=torch.uint8, device=device
    )
    q_scale = torch.empty((tokens, 1, 4, 16, 4), dtype=torch.uint8, device=device)
    weights = torch.empty((tokens, heads, 1), dtype=torch.float32, device=device)
    k_tokens = min(key.shape[0], loc.shape[0])
    fuse_mla = mla_rows if 0 < k_tokens == loc.shape[0] else None
    mla = _front_mla_args(key, k_tokens, fuse_mla, mla_kv_buffer)
    mla_blocks = mla.nope // 128
    rows = max(tokens, k_tokens)
    if rows:
        fp8 = torch.finfo(torch.float8_e4m3fn)
        hb = _FRONT_Q_HEADS_PER_PROGRAM
        q_groups = heads // hb
        grid_y = q_groups + ((2 + mla_blocks if mla_blocks else 1) if k_tokens else 0)
        _fp4_k_norm_store_and_q_head_gate_kernel[(rows, grid_y)](
            key,
            norm_weight,
            norm_bias,
            loc,
            k_payload,
            k_scale,
            query,
            gate,
            q_payload,
            q_scale,
            weights,
            tokens,
            k_tokens,
            key.stride(0),
            loc.stride(0),
            float(norm_eps),
            heads,
            gate.stride(0),
            heads**-0.5,
            softmax_scale,
            hb,
            q_groups,
            k_dcp_rank,
            k_dcp_world_size,
            mla_dcp_rank,
            mla_dcp_world_size,
            *mla.tensors,
            MLA_ROW_BYTES=mla.row_bytes,
            MLA_NOPE_BLOCKS=mla_blocks,
            MLA_DIM_ROPE=mla.rope,
            FP8_MIN=fp8.min,
            FP8_MAX=fp8.max,
            MLA_SCALE_UE8M0=mla_scale_ue8m0,
            num_warps=1,
        )
        if fuse_mla is not None:
            fuse_mla.stored = True
    return Fp4IndexQuery(q_payload, q_scale), weights


@triton.jit
def _gather_fp4_rows_kernel(
    PAYLOAD, SCALE, TABLE, LENS, CU, OUT, TABLE_STRIDE, BLOCK: tl.constexpr
):
    b = tl.program_id(0)
    rows = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = rows < tl.load(LENS + b)
    page = tl.load(TABLE + b * TABLE_STRIDE + rows // 64, valid, 0).to(tl.int64)
    slot = rows % 64
    dst = (tl.load(CU + b) + rows).to(tl.int64) * 68
    byte = tl.arange(0, 64)
    keys = tl.load(
        PAYLOAD
        + page[:, None] * 4096
        + byte[None, :] // 16 * 1024
        + slot[:, None] * 16
        + byte[None, :] % 16,
        valid[:, None],
    )
    tl.store(OUT + dst[:, None] + byte[None, :], keys, valid[:, None])
    chunks = tl.arange(0, 4)
    exps = tl.load(
        SCALE
        + page[:, None] * 256
        + chunks[None, :] * 64
        + slot[:, None] % 16 * 4
        + slot[:, None] // 16,
        valid[:, None],
    )
    tl.store(OUT + dst[:, None] + 64 + chunks[None, :], exps, valid[:, None])


def gather_fp4_index_k_rows(
    payload: torch.Tensor,
    scale: torch.Tensor,
    page_table: torch.Tensor,
    lens: torch.Tensor,
    total: int,
    max_len: int,
) -> torch.Tensor:
    """Each request's first ``lens`` keys from its pages, back to back as [total, 68] bytes."""
    out = torch.empty((total, ROW_BYTES), dtype=torch.uint8, device=payload.device)
    if total:
        cu = torch.cumsum(lens, 0, dtype=torch.int64) - lens
        block = 32
        _gather_fp4_rows_kernel[(lens.shape[0], triton.cdiv(max_len, block))](
            payload, scale, page_table, lens, cu, out, page_table.stride(0), block
        )
    return out


@lru_cache(maxsize=1024)
def _rowgroup_plan(
    num_seqs: int, max_qlen: int, num_rows: int, heads: int, max_seq_len: int
):
    from aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_rowgroup import (
        make_fp4_mqa_plan,
    )

    return make_fp4_mqa_plan(
        num_seqs=num_seqs,
        max_qlen=max_qlen,
        num_rows=num_rows,
        heads=heads,
        page_size=PAGE_KEYS,
        max_seq_len=max_seq_len,
    )


def fp4_paged_mqa_logits(
    query: Fp4IndexQuery,
    weights: torch.Tensor,
    payload: torch.Tensor,
    scale: torch.Tensor,
    block_tables: torch.Tensor,
    query_start_loc: torch.Tensor,
    row_ends: torch.Tensor,
    max_seq_len: int,
) -> torch.Tensor:
    """[rows, max_seq_len] logits of each request's ``query_start_loc`` rows over its
    ``block_tables`` pages; row r's columns past row_ends[r] are left unwritten."""
    from aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_rowgroup import (
        flydsl_pa_mqa_logits_fp4_rowgroup,
    )

    rows, heads = query.shape[:2]
    num_seqs = block_tables.shape[0]
    plan = _rowgroup_plan(
        num_seqs, max(1, rows // max(num_seqs, 1)), rows, heads, max_seq_len
    )
    logits = torch.empty(
        (rows, max_seq_len), dtype=torch.float32, device=payload.device
    )
    return flydsl_pa_mqa_logits_fp4_rowgroup(
        plan,
        query.payload,
        query.scale,
        payload.view(-1, 1, 4, PAGE_KEYS, 16),
        scale.view(-1, 1, 4, PAGE_KEYS),
        block_tables,
        weights,
        query_start_loc,
        row_ends,
        out=logits,
    )


@triton.jit
def _stage_fp4_rows_kernel(ROWS, PAYLOAD, SCALE, N, BLOCK: tl.constexpr):
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = r < N
    src = r.to(tl.int64)[:, None] * 68
    page, slot = (r // 64).to(tl.int64)[:, None], (r % 64)[:, None]
    byte = tl.arange(0, 64)[None, :]
    keys = tl.load(ROWS + src + byte, valid[:, None])
    tl.store(
        PAYLOAD + page * 4096 + byte // 16 * 1024 + slot * 16 + byte % 16,
        keys,
        valid[:, None],
    )
    chunks = tl.arange(0, 4)[None, :]
    exps = tl.load(ROWS + src + 64 + chunks, valid[:, None])
    tl.store(
        SCALE + page * 256 + chunks * 64 + slot % 16 * 4 + slot // 16,
        exps,
        valid[:, None],
    )


def stage_fp4_index_k_rows(rows: torch.Tensor) -> Fp4IndexKeys:
    """[N, 68] keys -> the pages they fill in order."""
    n = rows.shape[0]
    pages = max(triton.cdiv(n, PAGE_KEYS), 1)
    payload = torch.empty(
        (pages, PAYLOAD_PAGE_BYTES), dtype=torch.uint8, device=rows.device
    )
    scale = torch.empty(
        (pages, SCALE_PAGE_BYTES), dtype=torch.uint8, device=rows.device
    )
    if n:
        block = 32
        _stage_fp4_rows_kernel[(triton.cdiv(n, block),)](rows, payload, scale, n, block)
    return Fp4IndexKeys(payload, scale, n)


def fp4_ragged_mqa_logits(
    query: Fp4IndexQuery,
    weights: torch.Tensor,
    weight_scale: float,
    keys: Fp4IndexKeys,
    ks: torch.Tensor,
    ke: torch.Tensor,
    plans: Optional[dict] = None,
    ks_cpu: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Prefill logits [rows, num_keys] of each row over keys [ks, ke), as fp8_mqa_logits
    lays them out; AITER writes only each row's window. weights: bf16 [rows, H], scaled
    by weight_scale in the kernel. plans, a dict that lives as long as the batch whose
    ks/ke these rows slice, keeps their schedules for the batch's other layers.
    ks_cpu: ks on the host, read back when None."""
    rows = query.shape[0]
    logits = torch.empty(
        (rows, keys.num_keys), dtype=torch.float32, device=keys.payload.device
    )
    if rows == 0:
        return logits
    # ks/ke rows of the batch's metadata, read the same by every layer
    key = (ks.data_ptr(), ke.data_ptr(), rows, keys.payload.shape[0], keys.num_keys)
    runs = None if plans is None else plans.get(key)
    if runs is None:
        runs = _fp4_request_runs(keys, ks, ke, ks_cpu)
        if plans is not None:
            plans[key] = runs
    from aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_prefill import (
        flydsl_pa_mqa_logits_fp4_prefill,
    )

    total_pages = keys.payload.shape[0]
    for run in runs:
        rows_q = query[run.r0 : run.r1]
        out = logits[run.r0 : run.r1, run.base :]
        flydsl_pa_mqa_logits_fp4_prefill(
            rows_q.payload,
            rows_q.scale,
            keys.payload.view(total_pages, 1, 4, PAGE_KEYS, 16),
            keys.scale.view(total_pages, 1, 4, PAGE_KEYS),
            run.table,
            weights[run.r0 : run.r1],
            run.row_to_batch,
            run.ks,
            run.ke,
            out.shape[1],
            weight_scale=weight_scale,
            cta_info=run.cta_info,
            n_ctas=run.n_ctas,
            out=out,
        )
    return logits


class _Fp4RequestRun(NamedTuple):
    """One request's rows [r0, r1) of a ragged prefill and the AITER schedule that
    scores them on a key table starting at the request's first page (key base)."""

    r0: int
    r1: int
    base: int
    table: torch.Tensor
    row_to_batch: torch.Tensor
    ks: torch.Tensor
    ke: torch.Tensor
    cta_info: torch.Tensor
    n_ctas: int


def _fp4_request_runs(
    keys: Fp4IndexKeys,
    ks: torch.Tensor,
    ke: torch.Tensor,
    ks_cpu: Optional[torch.Tensor],
) -> list[_Fp4RequestRun]:
    from aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_prefill import (
        compute_prefill_schedule,
    )

    rows = ks.shape[0]
    total_pages = keys.payload.shape[0]
    device = keys.payload.device
    # AITER scans keys [0, ke) of a row's table, so each request (a run of rows with one
    # ks) gets a table starting at its first page instead of paying for the keys before it
    ks_cpu = ks.cpu() if ks_cpu is None else ks_cpu
    cuts = (torch.nonzero(ks_cpu[1:] != ks_cpu[:-1]).flatten() + 1).tolist()
    runs = []
    for r0, r1 in zip([0, *cuts], [*cuts, rows]):
        base = int(ks_cpu[r0]) // PAGE_KEYS * PAGE_KEYS
        first_page = base // PAGE_KEYS
        pages = total_pages - first_page
        # AITER compiles per table width: a power of two (the pages plus the block the
        # scorer prefetches past the last) keeps one variant per doubling of the context
        width = max(1024, 1 << (pages + 4 - 1).bit_length())
        table = torch.zeros((1, width), dtype=torch.int32, device=device)
        table[0, :pages] = torch.arange(
            first_page, total_pages, dtype=torch.int32, device=device
        )
        row_to_batch = torch.zeros(r1 - r0, dtype=torch.int32, device=device)
        run_ks, run_ke = ks[r0:r1] - base, ke[r0:r1] - base
        # a precomputed schedule spares the kernel its -inf fill of every column
        _, cta_info, n_ctas = compute_prefill_schedule(
            row_to_batch, run_ks, run_ke, 256, max(4096, r1 - r0), width * PAGE_KEYS
        )
        runs.append(
            _Fp4RequestRun(
                r0, r1, base, table, row_to_batch, run_ks, run_ke, cta_info, n_ctas
            )
        )
    return runs


# ---- the DSA pool's FP4 index-K (DSATokenToKVPool with --enable-dsa-fp4-indexer)


@lru_cache(maxsize=1)
def aiter_has_fp4_mqa_logits() -> bool:
    try:
        from aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_prefill import (  # noqa: F401
            compute_prefill_schedule,
            flydsl_pa_mqa_logits_fp4_prefill,
        )
        from aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_rowgroup import (  # noqa: F401
            flydsl_pa_mqa_logits_fp4_rowgroup,
            make_fp4_mqa_plan,
        )
    except ImportError:
        return False
    return True


def check_pool(dcp_replicated: bool, index_kpool: int, page_size: int) -> None:
    """Refuse a pool these keys cannot serve."""
    from sglang.srt.layers.attention.dsa.utils import (
        aiter_can_use_preshuffle_paged_mqa,
    )
    from sglang.srt.utils import is_gfx95_supported

    if not (
        is_gfx95_supported()
        and aiter_can_use_preshuffle_paged_mqa()
        and aiter_has_fp4_mqa_logits()
        and not dcp_replicated
        and index_kpool == 1
        and page_size == 64
    ):
        raise ValueError(
            "--enable-dsa-fp4-indexer needs AITER's FP4 logits (ROCm gfx950) on 64-key "
            "pages with index_kpool=1 and non-replicated index-K"
        )


def scale_pool_info(index_info, scale_buffers):
    """The INDEXER_SCALE pool: the exponents of index_info's FP4 keys, in their own
    buffers on the same page ids and model layers."""
    import msgspec

    from sglang.srt.mem_cache.device_pool_info import IndexKeyLayout
    from sglang.srt.mem_cache.hicache_storage import PoolName

    return msgspec.structs.replace(
        index_info,
        pool_name=PoolName.INDEXER_SCALE,
        buffer_info=msgspec.structs.replace(
            index_info.buffer_info,
            buffers=tuple(scale_buffers),
            key_layout=IndexKeyLayout.PAGED_FP4_SCALES,
        ),
    )
