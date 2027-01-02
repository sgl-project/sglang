from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import aligned_new_empty
from sglang.kernels.ops.attention.deep_select import get_input_stride_alignment_bytes
from sglang.kernels.ops.quantization.fp4_fake_quant import FP4_AMAX_FLOOR
from sglang.kernels.ops.quantization.fp4_indexer_quant import (
    _ceil_ue8m0_exp,
    _fp4_e2m1_code_rne,
)

from .candidate_table import CANDIDATE_BLOCK_SIZE

INDEX_HEAD_DIM = 128
# One index-K slot: 64 packed e2m1 bytes and four ue8m0 block exponents.
INDEX_K_PAYLOAD_BYTES = tl.constexpr(64)
INDEX_K_SCALE_BYTES = tl.constexpr(4)
INDEX_K_SLOT_BYTES = INDEX_K_PAYLOAD_BYTES.value + INDEX_K_SCALE_BYTES.value
# Paged decode batches up to this many rows split all rows' tiles evenly over the GPU;
# scores are bitwise identical to the per-row grid.
_PAGED_BALANCED_MAX_BATCH = 4096
# Shorter contexts cost less to score directly than to compact and gather.
_SPARSE_MIN_LEN = 65536
# Stacked key tiles are 256 positions; eight warps hold their accumulators.
_STACKED_TILE_BLOCKS = 32


@triton.jit(do_not_specialize=["length"])
def _finish_prefill_indexer_topk_kernel(
    indices,
    slots,
    tokens,
    lengths,
    raw,
    pages,
    length,
    K: tl.constexpr,
    I0: tl.constexpr,
    I1: tl.constexpr,
    S: tl.constexpr,
    T: tl.constexpr,
    L: tl.constexpr,
    R0: tl.constexpr,
    R1: tl.constexpr,
    P0: tl.constexpr,
    P1: tl.constexpr,
    WRITE_PAGES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    idx = tl.load(indices + row * I0 + cols * I1, cols < K, -1).to(tl.int32)
    idx = tl.sort(tl.where((idx >= 0) & (idx < length), idx, length), descending=False)
    token = tl.load(tokens + row * T).to(tl.int64)
    visible = tl.minimum(tl.load(lengths + row * L), length)
    valid = (cols < K) & (idx < visible)
    if WRITE_PAGES:
        slot = tl.load(slots + idx * S, valid, -1)
        tl.store(pages + token * P0 + cols * P1, slot, cols < K)
    tl.store(raw + token * R0 + cols * R1, tl.where(valid, idx, -1), cols < K)


def finish_prefill_indexer_topk(
    indices: torch.Tensor,
    slots: torch.Tensor,
    tokens: torch.Tensor,
    lengths: torch.Tensor,
    raw_indices: torch.Tensor,
    page_indices: torch.Tensor | None,
    length: int,
) -> None:
    """Sort selected positions and write their physical slots in one launch."""
    rows, k = indices.shape
    if rows and k:
        _finish_prefill_indexer_topk_kernel[(rows,)](
            indices,
            slots,
            tokens,
            lengths,
            raw_indices,
            page_indices,
            length,
            k,
            *indices.stride(),
            slots.stride(0),
            tokens.stride(0),
            lengths.stride(0),
            *raw_indices.stride(),
            *(page_indices.stride() if page_indices is not None else (0, 0)),
            page_indices is not None,
            triton.next_power_of_2(k),
            num_warps=4,
        )


@triton.jit(do_not_specialize=["BATCH"])
def _finish_paged_indexer_topk_kernel(
    Indices,
    Scores,
    Lengths,
    Requests,
    ReqTable,
    Pages,
    Raw,
    Blocks,
    BATCH,
    K: tl.constexpr,
    WIDTH: tl.constexpr,
    OUT_WIDTH: tl.constexpr,
    IDX_STRIDE: tl.constexpr,
    SCORE_STRIDE: tl.constexpr,
    TABLE_STRIDE: tl.constexpr,
    PAGE_STRIDE: tl.constexpr,
    RAW_STRIDE: tl.constexpr,
    BLOCK_STRIDE: tl.constexpr,
    CAND_BLOCK: tl.constexpr,
    RATIO: tl.constexpr,
    MASK_SCORES: tl.constexpr,
    HAS_BLOCKS: tl.constexpr,
    WRITE_RAW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    SENTINEL: tl.constexpr = 0x7FFFFFFF
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    idx = tl.load(Indices + row * IDX_STRIDE + col, (row < BATCH) & (col < K), SENTINEL)
    if HAS_BLOCKS:
        valid = (row < BATCH) & (col < K) & (idx >= 0) & (idx < WIDTH)
        score = tl.load(Scores + row * SCORE_STRIDE + idx, valid, -float("inf"))
        blk = tl.load(Blocks + row * BLOCK_STRIDE + (idx // CAND_BLOCK), valid, -1)
        mapped = blk * CAND_BLOCK + (idx % CAND_BLOCK)
        idx = tl.where(valid & (score > -float("inf")) & (blk >= 0), mapped, SENTINEL)
    elif MASK_SCORES:
        valid = (row < BATCH) & (col < K) & (idx >= 0) & (idx < WIDTH)
        score = tl.load(Scores + row * SCORE_STRIDE + idx, valid, -float("inf"))
        idx = tl.where(valid & (score > -float("inf")), idx, SENTINEL)
    idx = tl.sort(tl.where(idx >= 0, idx, SENTINEL), descending=False)
    length = tl.load(Lengths + row, row < BATCH, 0)
    req = tl.load(Requests + row, row < BATCH, 0)
    valid = (row < BATCH) & (col < K) & (idx < length)
    slot = tl.load(
        ReqTable + req.to(tl.int64) * TABLE_STRIDE + idx.to(tl.int64) * RATIO,
        valid,
        0,
    )
    tl.store(
        Pages + row * PAGE_STRIDE + col,
        tl.where(valid, slot.to(tl.int64) // RATIO, -1),
        col < OUT_WIDTH,
    )
    if WRITE_RAW:
        tl.store(
            Raw + row * RAW_STRIDE + col, tl.where(valid, idx, -1), col < OUT_WIDTH
        )


def finish_paged_indexer_topk(
    indices: torch.Tensor,
    scores: torch.Tensor,
    lengths: torch.Tensor,
    req: torch.Tensor,
    req_table: torch.Tensor,
    page_indices: torch.Tensor,
    raw_indices: torch.Tensor | None,
    ratio: int,
    mask_scores: bool,
    blocks: torch.Tensor | None = None,
    candidate_block_size: int = CANDIDATE_BLOCK_SIZE,
) -> None:
    """Sort selected positions and map them to compressed KV slots.

    Candidate consumers discard selected masked scores, including top-k underfill.
    The entire output (including padded rows/columns) is written, with -1 padding.
    """
    if not page_indices.shape[0]:
        return
    _finish_paged_indexer_topk_kernel[(page_indices.shape[0],)](
        indices,
        scores,
        lengths,
        req,
        req_table,
        page_indices,
        raw_indices,
        blocks if blocks is not None else indices,
        lengths.numel(),
        indices.shape[1],
        scores.shape[1],
        page_indices.shape[1],
        indices.stride(0),
        scores.stride(0),
        req_table.stride(0),
        page_indices.stride(0),
        raw_indices.stride(0) if raw_indices is not None else 0,
        blocks.stride(0) if blocks is not None else 0,
        candidate_block_size,
        ratio,
        mask_scores,
        blocks is not None,
        raw_indices is not None,
        triton.next_power_of_2(max(page_indices.shape[1], indices.shape[1])),
        num_warps=4,
    )


@triton.jit
def _flat_selection_slots_kernel(
    Raw,
    Starts,
    Slots,
    Pages,
    K: tl.constexpr,
    RAW_STRIDE: tl.constexpr,
    PAGE_STRIDE: tl.constexpr,
    RATIO: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    raw = tl.load(Raw + row * RAW_STRIDE + col, col < K, -1)
    chosen = raw >= 0
    slot = tl.load(
        Slots + (tl.load(Starts + row) + raw.to(tl.int64) * RATIO), chosen, -1
    )
    slot = tl.where(chosen, slot.to(tl.int64) // RATIO, -1)
    tl.store(Pages + row * PAGE_STRIDE + col, slot.to(tl.int32), col < K)


def flat_selection_slots(
    raw_indices: torch.Tensor,
    request_starts: torch.Tensor,
    slots: torch.Tensor,
    page_indices: torch.Tensor,
    ratio: int = 1,
) -> None:
    """``page_indices[r, j] = slots[request_starts[r] + raw_indices[r, j] * ratio] // ratio``,
    or -1 where the request-local position ``raw_indices[r, j]`` is negative."""
    rows, k = raw_indices.shape
    if not rows or not k:
        return
    assert raw_indices.dtype == torch.int32 and raw_indices.stride(1) == 1
    assert request_starts.shape == (rows,) and request_starts.is_contiguous()
    assert slots.ndim == 1 and slots.is_contiguous()
    assert page_indices.shape[0] >= rows and page_indices.shape[1] >= k
    assert page_indices.dtype == torch.int32 and page_indices.stride(1) == 1
    _flat_selection_slots_kernel[(rows,)](
        raw_indices,
        request_starts,
        slots,
        page_indices,
        k,
        raw_indices.stride(0),
        page_indices.stride(0),
        ratio,
        triton.next_power_of_2(k),
        num_warps=4,
    )


@triton.jit
def _index_k_rope_pack_kernel(
    X,
    F,
    Pos,
    Payload,
    Scale,
    Cache,
    Loc,
    F_STRIDE: tl.constexpr,
    HEADS: tl.constexpr,
    RD: tl.constexpr,
    INDEXED: tl.constexpr,
    STORE_CACHE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    CACHE_STRIDE: tl.constexpr,
    AMAX_FLOOR: tl.constexpr,
):
    row = tl.program_id(0)
    token = row // HEADS
    frow = tl.load(Pos + token) if INDEXED else token
    offsets = tl.arange(0, 128)
    value = tl.load(X + row * 128 + offsets).to(tl.float32)
    tail = offsets >= 128 - RD
    pair = (offsets - (128 - RD)) // 2
    imaginary = (offsets % 2) == 1
    real = tl.load(X + row * 128 + 128 - RD + 2 * pair, tail, 0).to(tl.float32)
    imag = tl.load(X + row * 128 + 128 - RD + 2 * pair + 1, tail, 0).to(tl.float32)
    fr = tl.load(F + frow * F_STRIDE + 2 * pair, tail, 1.0)
    fi = tl.load(F + frow * F_STRIDE + 2 * pair + 1, tail, 0.0)
    rotated = tl.where(imaginary, real * fi + imag * fr, real * fr - imag * fi)
    value = tl.where(tail, rotated.to(tl.bfloat16).to(tl.float32), value)

    blocks = tl.reshape(value, (4, 32))
    amax = tl.maximum(tl.max(tl.abs(blocks), 1), AMAX_FLOOR) * (1.0 / 6.0)
    bits = amax.to(tl.int32, bitcast=True)
    exponent = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    fake_scale = (exponent << 23).to(tl.float32, bitcast=True)
    scaled = tl.minimum(tl.maximum(blocks / fake_scale[:, None], -6.0), 6.0)
    magnitude = tl.abs(scaled)
    step = tl.where(magnitude < 2.0, 0.5, tl.where(magnitude < 4.0, 1.0, 2.0))
    sign = tl.where(scaled > 0, 1.0, tl.where(scaled < 0, -1.0, 0.0))
    rounded = libdevice.rint(magnitude / step) * step * sign
    # Preserve the BF16 intermediate before recomputing the indexer scale.
    dequantized = (rounded * fake_scale[:, None]).to(tl.bfloat16).to(tl.float32)
    pack_amax = tl.max(tl.abs(dequantized), 1)
    pack_exponent = _ceil_ue8m0_exp(tl.maximum(pack_amax / 6.0, 1.0e-4))
    pack_scale = (pack_exponent << 23).to(tl.float32, bitcast=True)
    codes = _fp4_e2m1_code_rne(dequantized / pack_scale[:, None])
    low, high = tl.split(tl.reshape(codes, (64, 2)))
    payload = low | (high << 4)
    sf = tl.sum(pack_exponent.to(tl.uint32) << (tl.arange(0, 4) * 8), 0)
    byte_offsets = tl.arange(0, 64)
    if STORE_CACHE:
        location = tl.load(Loc + token)
        page = location // PAGE_SIZE
        slot = location % PAGE_SIZE
        tl.store(Cache + page * CACHE_STRIDE + slot * 64 + byte_offsets, payload)
        scale_bytes = (sf >> (tl.arange(0, 4) * 8)) & 0xFF
        tl.store(
            Cache + page * CACHE_STRIDE + PAGE_SIZE * 64 + slot * 4 + tl.arange(0, 4),
            scale_bytes,
        )
    else:
        tl.store(Payload + row * 64 + byte_offsets, payload)
        tl.store(Scale + row, sf)


def index_k_rope_pack(
    x: torch.Tensor,
    freqs: torch.Tensor,
    rope_dim: int,
    *,
    positions: torch.Tensor | None = None,
    cache: torch.Tensor | None = None,
    loc: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """RoPE, fake fp4 quantization and the indexer pack in one launch: packed
    ``[T*heads, 64]`` / ``[T*heads]`` when ``cache`` is None, else the paged index-K
    cache write. Without positions, freqs is already gathered per token; otherwise
    the kernel reads freqs[positions] directly, removing the gather launch.

    Both quantization stages stay: the indexer packer has a different scale floor
    from fake_quant_fp4, so packing the first stage directly is not equivalent.
    """
    assert x.dtype == torch.bfloat16 and x.shape[-1] == 128
    assert 0 <= rope_dim <= 128 and rope_dim % 2 == 0
    x = x.contiguous()
    rows = x.numel() // 128
    heads = x[0].numel() // 128 if x.shape[0] else 1
    f = torch.view_as_real(freqs.contiguous())
    if cache is None:
        payload = torch.empty((rows, 64), dtype=torch.int8, device=x.device)
        scale = torch.empty((rows,), dtype=torch.int32, device=x.device)
        page_size = cache_stride = 0
    else:
        assert heads == 1 and loc is not None and loc.numel() == rows
        assert cache.ndim == 2 and cache.shape[1] % INDEX_K_SLOT_BYTES == 0
        payload = scale = None
        page_size, cache_stride = cache.shape[1] // INDEX_K_SLOT_BYTES, cache.stride(0)
    if rows:
        _index_k_rope_pack_kernel[(rows,)](
            x,
            f,
            positions,
            payload,
            scale,
            cache,
            loc,
            F_STRIDE=f.stride(0),
            HEADS=heads,
            RD=rope_dim,
            INDEXED=positions is not None,
            STORE_CACHE=cache is not None,
            PAGE_SIZE=page_size,
            CACHE_STRIDE=cache_stride,
            AMAX_FLOOR=FP4_AMAX_FLOOR,
            num_warps=4,
        )
    return (payload, scale) if cache is None else None


@triton.jit
def _e2m1_decode(code):
    # code: uint 0..15 -> e2m1 value. exp = bits 2..1, mantissa = bit 0, sign = bit 3.
    e = (code >> 1) & 3
    m = (code & 1).to(tl.float32)
    sub = m * 0.5
    nor = (1.0 + m * 0.5) * tl.exp2((e - 1).to(tl.float32))
    v = tl.where(e == 0, sub, nor)
    return tl.where((code >> 3) == 1, -v, v)


@triton.jit
def _fp4_index_logits_tile(
    q_ptr,
    w_ptr,
    table_ptr,
    b,
    slot,
    valid,
    page_size,
    row_stride,
    stride_qb,
    stride_qh,
    stride_wb,
    H: tl.constexpr,
    HALF_D: tl.constexpr,
):
    offs_h = tl.arange(0, H)
    offs_i = tl.arange(0, HALF_D)
    page = slot // page_size
    off = slot % page_size
    row_base = page * row_stride
    # K payload: [BLOCK_L, HALF_D] uint8
    pay = tl.load(
        table_ptr
        + row_base[:, None]
        + off[:, None] * INDEX_K_PAYLOAD_BYTES
        + offs_i[None, :],
        mask=valid[:, None],
        other=0,
    )
    low = _e2m1_decode(pay & 0x0F)
    high = _e2m1_decode((pay >> 4) & 0x0F)
    # e8m0 block scales: element j uses block j // 32 -> byte i uses block i // 16.
    sc_idx = offs_i // 16
    exps = tl.load(
        table_ptr
        + row_base[:, None]
        + page_size * INDEX_K_PAYLOAD_BYTES
        + off[:, None] * INDEX_K_SCALE_BYTES
        + sc_idx[None, :],
        mask=valid[:, None],
        other=127,
    )
    scale = tl.exp2(exps.to(tl.float32) - 127.0)
    k_low = (low * scale).to(tl.bfloat16)  # [BLOCK_L, HALF_D] elements 2i
    k_high = (high * scale).to(tl.bfloat16)  # elements 2i+1

    # queries: even / odd elements, [H, HALF_D] bf16
    q_even = tl.load(
        q_ptr + b * stride_qb + offs_h[:, None] * stride_qh + 2 * offs_i[None, :]
    )
    q_odd = tl.load(
        q_ptr + b * stride_qb + offs_h[:, None] * stride_qh + 2 * offs_i[None, :] + 1
    )

    acc = tl.dot(q_even, tl.trans(k_low))  # [H, BLOCK_L] fp32
    acc += tl.dot(q_odd, tl.trans(k_high))
    # reference rounding points: bf16 dot -> relu -> * bf16 weight -> bf16 -> sum -> bf16
    s = acc.to(tl.bfloat16).to(tl.float32)
    s = tl.maximum(s, 0.0)
    w = tl.load(w_ptr + b * stride_wb + offs_h).to(tl.float32)
    s = (s * w[:, None]).to(tl.bfloat16).to(tl.float32)
    logit = tl.sum(s, axis=0).to(tl.bfloat16).to(tl.float32)
    logit = tl.where(valid, logit, float("-inf"))
    return logit


@triton.jit
def _fp4_index_logits_kernel(
    q_ptr,  # [B, H, D] bf16, fq4 queries (already rope'd)
    w_ptr,  # [B, H] bf16 head weights (softmax scale folded in)
    slots_ptr,  # [B, L] int64 pool slots per (request, compressed position)
    lens_ptr,  # [B] int64 visible compressed positions per request
    table_ptr,  # [num_pages, page_size * 64 + page_size * 4] uint8
    out_ptr,  # [B, L] fp32 logits, -inf beyond lens
    L,
    page_size,
    row_stride,
    stride_qb,
    stride_qh,
    stride_wb,
    H: tl.constexpr,
    HALF_D: tl.constexpr,  # D // 2 == 64 nibble-pairs per row
    BLOCK_L: tl.constexpr,
):
    # The caller returns for L == 0 and makes q contiguous. Exclude singleton
    # heads, whose stride is not constrained by PyTorch contiguity.
    tl.assume(L > 0)
    if H > 1:
        tl.assume(stride_qh == HALF_D * 2)
    b = tl.program_id(0)
    lb = tl.program_id(1)
    offs_l = lb * BLOCK_L + tl.arange(0, BLOCK_L)
    n_vis = tl.load(lens_ptr + b)
    # Graph replay keeps the capacity-sized grid even for short live contexts.
    # Skip whole invisible tiles using the current device-side length; masking
    # only the K loads would still run dequantization, dot products and reduction.
    if lb * BLOCK_L >= n_vis:
        tl.store(out_ptr + b * L + offs_l, float("-inf"), mask=offs_l < L)
    else:
        valid = offs_l < tl.minimum(n_vis, L)
        slot = tl.load(slots_ptr + b * L + offs_l, mask=offs_l < L, other=0).to(
            tl.int64
        )
        logit = _fp4_index_logits_tile(
            q_ptr,
            w_ptr,
            table_ptr,
            b,
            slot,
            valid,
            page_size,
            row_stride,
            stride_qb,
            stride_qh,
            stride_wb,
            H,
            HALF_D,
        )
        tl.store(out_ptr + b * L + offs_l, logit, mask=offs_l < L)


def fp4_index_logits_decode(
    q: torch.Tensor,
    weights: torch.Tensor,
    slots: torch.Tensor,
    lens: torch.Tensor,
    table: torch.Tensor,
    page_size: int,
) -> torch.Tensor:
    """Decode index logits from the fp4 index-K pool. q [B, H, 128] bf16, weights
    [B, H], slots [B, L] int64, lens [B] int64, table = the layer's index-K page
    buffer (uint8, 2D). Returns [B, L] fp32 logits, -inf at positions >= lens,
    rounded as the torch reference does."""
    assert q.dtype == torch.bfloat16 and q.shape[-1] == INDEX_HEAD_DIM
    B, H, _ = q.shape
    L = slots.shape[1]
    assert table.dtype == torch.uint8 and table.dim() == 2
    q = q.contiguous()
    weights = weights.to(torch.bfloat16).contiguous()
    slots = slots.contiguous()
    out = torch.empty((B, L), dtype=torch.float32, device=q.device)
    if L == 0:
        return out
    BLOCK_L = 64
    grid = (B, triton.cdiv(L, BLOCK_L))
    _fp4_index_logits_kernel[grid](
        q,
        weights,
        slots,
        lens.to(torch.int64).contiguous(),
        table,
        out,
        L,
        page_size,
        table.stride(0),
        q.stride(0),
        q.stride(1),
        weights.stride(0),
        H=H,
        HALF_D=INDEX_HEAD_DIM // 2,
        BLOCK_L=BLOCK_L,
        num_warps=4,
    )
    return out


@triton.jit
def _fp4_index_logits_paged_kernel(
    q_ptr,
    w_ptr,
    req_ptr,
    req_table_ptr,
    lens_ptr,
    table_ptr,
    mask_ptr,
    out_ptr,
    L,
    page_size,
    row_stride,
    req_stride,
    mask_stride,
    out_stride,
    stride_qb,
    stride_qh,
    stride_wb,
    H: tl.constexpr,
    HALF_D: tl.constexpr,
    RATIO: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    b = tl.program_id(0)
    n_vis = tl.minimum(tl.load(lens_ptr + b), L)
    req = tl.load(req_ptr + b).to(tl.int64)
    for tile in range(tl.program_id(1), tl.cdiv(n_vis, BLOCK_L), tl.num_programs(1)):
        offs_l = tile * BLOCK_L + tl.arange(0, BLOCK_L)
        valid = offs_l < n_vis
        if HAS_MASK:
            valid = valid & tl.load(
                mask_ptr + b * mask_stride + offs_l, mask=offs_l < n_vis, other=False
            )
        slot = (
            tl.load(
                req_table_ptr + req * req_stride + offs_l * RATIO, mask=valid, other=0
            ).to(tl.int64)
            // RATIO
        )
        logit = _fp4_index_logits_tile(
            q_ptr,
            w_ptr,
            table_ptr,
            b,
            slot,
            valid,
            page_size,
            row_stride,
            stride_qb,
            stride_qh,
            stride_wb,
            H,
            HALF_D,
        )
        tl.store(out_ptr + b * out_stride + offs_l, logit, mask=offs_l < L)


@dataclass
class VerifyWorkspace:
    """One published mask, consumed sequentially within a forward pass.

    The first consumer initializes the scores to -inf and builds the union.
    Each consumer overwrites every column in the union, including rejected
    positions. All other visible scores stay at -inf until the next replay.
    """

    layout: tuple[int, int, int, int] | None = None
    blocks: torch.Tensor | None = None
    counts: torch.Tensor | None = None
    scores: torch.Tensor | None = None


def fp4_index_logits_paged(
    q: torch.Tensor,
    weights: torch.Tensor,
    req: torch.Tensor,
    req_table: torch.Tensor,
    lens: torch.Tensor,
    table: torch.Tensor,
    page_size: int,
    max_len: int,
    ratio: int,
    candidate_mask: torch.Tensor | None = None,
    *,
    rows_per_request: int = 1,
    workspace: VerifyWorkspace | None = None,
) -> torch.Tensor:
    """Score visible compressed positions directly from the request table.

    The output has graph-stable capacity, but only the first ``lens[b]`` values
    are initialized. Consumers must use the current device-side lengths.
    The FP4 decoding and BF16 rounding are shared with the dense-slot path.
    Groups wider than one must contain consecutive rows of the same request.
    """
    assert q.dtype == torch.bfloat16 and q.shape[-1] == INDEX_HEAD_DIM
    assert table.dtype == torch.uint8 and table.ndim == 2
    assert ratio in (1, 2) and max_len <= req_table.shape[1] // ratio
    # Each slot's four e8m0 exponents are read as one int32.
    assert table.data_ptr() % 4 == 0 and table.stride(0) % 4 == 0
    assert req_table.stride(1) == 1
    if candidate_mask is not None:
        assert candidate_mask.shape[1] >= max_len and candidate_mask.stride(1) == 1
    batch, heads, _ = q.shape
    q = q.contiguous()
    weights = weights.to(torch.bfloat16).contiguous()
    req = req.contiguous()
    lens = lens.contiguous()
    union = counts = None
    layout = (batch, max_len, ratio, rows_per_request)
    if (
        workspace is not None
        and workspace.layout == layout
        and candidate_mask is not None
        and heads == 32
    ):
        union, counts, out = workspace.blocks, workspace.counts, workspace.scores
    else:
        # Rows aligned for DeepSelect top-k (128B) also suit candidate-amax (8 floats).
        out = aligned_new_empty(
            shape=(batch, max_len),
            dtype=torch.float32,
            device=q.device,
            alignment_bytes=get_input_stride_alignment_bytes(),
        )
    if not batch or not max_len:
        return out
    if (
        candidate_mask is None
        and 1 < rows_per_request <= 8
        and batch % rows_per_request == 0
        and heads == 32
        and current_arch().is_sm(9)
    ):
        groups = batch // rows_per_request
        workers = min(
            triton.cdiv(max_len, _STACKED_TILE_BLOCKS * CANDIDATE_BLOCK_SIZE),
            triton.cdiv(current_arch().num_sms * 4, groups),
        )
        _launch_fp4_index_logits_paged_stacked(
            q,
            weights,
            req,
            req_table,
            lens,
            table,
            out,
            page_size,
            max_len,
            ratio,
            rows_per_request,
            workers,
        )
        return out
    if (
        1 < rows_per_request <= 16
        and batch % rows_per_request == 0
        and heads == 32
        and current_arch().is_sm(9)
    ):
        groups = batch // rows_per_request
        # More waves keep SMs busy as shorter requests finish their tiles.
        workers = min(
            triton.cdiv(max_len, 128), triton.cdiv(current_arch().num_sms * 20, groups)
        )
        if union is None and candidate_mask is not None and max_len >= _SPARSE_MIN_LEN:
            union = torch.empty(
                (groups, triton.cdiv(max_len, CANDIDATE_BLOCK_SIZE)),
                dtype=torch.int32,
                device=q.device,
            )
            counts = torch.zeros(groups, dtype=torch.int32, device=q.device)
            _compact_candidate_mask_kernel[
                (groups, triton.cdiv(current_arch().num_sms * 4, groups))
            ](
                lens,
                candidate_mask,
                union,
                counts,
                out,
                max_len,
                candidate_mask.stride(0),
                union.stride(0),
                out.stride(0),
                GROUP=rows_per_request,
                LANES=triton.next_power_of_2(rows_per_request),
                BLOCK=CANDIDATE_BLOCK_SIZE,
                CHUNK=1024,
                MIN_LEN=_SPARSE_MIN_LEN,
            )
            if workspace is not None:
                workspace.layout = layout
                workspace.blocks, workspace.counts = union, counts
                workspace.scores = out
        _fp4_index_logits_paged_grouped_kernel[(groups, workers)](
            q,
            weights,
            req,
            req_table,
            lens,
            table,
            candidate_mask,
            union,
            counts,
            out,
            max_len,
            page_size,
            table.stride(0),
            req_table.stride(0),
            candidate_mask.stride(0) if candidate_mask is not None else 0,
            union.stride(0) if union is not None else 0,
            out.stride(0),
            q.stride(0),
            q.stride(1),
            weights.stride(0),
            RATIO=ratio,
            HAS_MASK=candidate_mask is not None,
            GROUP=rows_per_request,
            LANES=triton.next_power_of_2(rows_per_request),
            MIN_LEN=_SPARSE_MIN_LEN,
            BLOCK=CANDIDATE_BLOCK_SIZE,
            BLOCK_L=128,
            HALF_D=INDEX_HEAD_DIM // 2,
            H=heads,
            num_warps=4,
        )
        return out
    if batch <= _PAGED_BALANCED_MAX_BATCH:
        launch = _launch_fp4_index_logits_paged_balanced
        if _paged_gluon_supported(heads):
            launch = _launch_fp4_index_logits_paged_balanced_gluon
        launch(
            q,
            weights,
            req,
            req_table,
            lens,
            table,
            candidate_mask,
            out,
            page_size,
            max_len,
            ratio,
        )
        return out
    num_sms = current_arch().num_sms
    workers = min(triton.cdiv(max_len, 64), triton.cdiv(num_sms * 4, batch))
    _fp4_index_logits_paged_kernel[(batch, workers)](
        q,
        weights,
        req,
        req_table,
        lens,
        table,
        candidate_mask,
        out,
        max_len,
        page_size,
        table.stride(0),
        req_table.stride(0),
        candidate_mask.stride(0) if candidate_mask is not None else 0,
        out.stride(0),
        q.stride(0),
        q.stride(1),
        weights.stride(0),
        H=heads,
        HALF_D=INDEX_HEAD_DIM // 2,
        RATIO=ratio,
        HAS_MASK=candidate_mask is not None,
        BLOCK_L=64,
        num_warps=4,
    )
    return out


# Exact fp4 -> bf16 decode, two elements per fma. The e2m1 code s|eem placed into a bf16
# as s << 15 | eem << 6 reads as e2m1 * 2^-126 (e == 0 lands on bf16 subnormals); a
# multiply by 2^126 and then by the block scale 2^(e8m0 - 127) is exact for the
# exponents the quantizer writes (1..254), so values match _e2m1_decode * exp2 -> bf16
# bit for bit, -0.0 included. One asm instance (pack=4) decodes one nibble of 4 payload
# bytes ($2) into $0 = bf16x2(byte 0, byte 1) and $1 = bf16x2(byte 2, byte 3); $3 holds
# the row's four packed e8m0 bytes and $7 the bit offset of this column's block.
_FP4_BF16X2_PROLOGUE = """
.reg .b32 s, a, c, z, x, m, n;
bfe.u32 s, $3, $7, 8;
mul.lo.u32 a, s, 0x00800080;
mov.b32 c, 0x7E807E80;
mov.b32 z, 0x80008000;
"""
_FP4_BF16X2_PAIR = """
prmt.b32 x, $2, 0, {sel};
and.b32 m, x, {mag};
and.b32 n, x, {sign};
mad.lo.u32 m, n, 64, m;
shl.b32 m, m, {shl};
fma.rn.bf16x2 m, m, c, z;
fma.rn.bf16x2 {out}, m, a, z;
"""


def _fp4_bf16x2_asm(high: bool) -> str:
    mag, sign, shl = (
        ("0x00700070", "0x00800080", 2) if high else ("0x00070007", "0x00080008", 6)
    )
    pairs = "".join(
        _FP4_BF16X2_PAIR.format(sel=sel, mag=mag, sign=sign, shl=shl, out=out)
        for sel, out in (("0x4140", "$0"), ("0x4342", "$1"))
    )
    return "{" + _FP4_BF16X2_PROLOGUE + pairs + "}"


_FP4_LOW_BF16_ASM = tl.constexpr(_fp4_bf16x2_asm(high=False))
_FP4_HIGH_BF16_ASM = tl.constexpr(_fp4_bf16x2_asm(high=True))


@triton.jit
def _fp4_nibble_to_bf16(pay, packed_exps, shift, ASM: tl.constexpr):
    return tl.inline_asm_elementwise(
        ASM,
        "=r,=r,r,r,r,r,r,r,r,r,r",
        [pay, packed_exps, shift],
        dtype=tl.bfloat16,
        is_pure=True,
        pack=4,
    )


@triton.jit
def _fp4_index_k_tile(
    table_ptr,
    slot,
    valid,
    page_size,
    row_stride,
    BLOCK_L: tl.constexpr,
    HALF_D: tl.constexpr,
):
    """One tile of index-K rows as the BF16 even/odd halves _fp4_index_logits_tile builds."""
    offs_i = tl.arange(0, HALF_D)
    page = slot // page_size
    off = slot % page_size
    row_base = page * row_stride
    pay_off = tl.multiple_of(row_base + off * INDEX_K_PAYLOAD_BYTES, 16)
    pay = tl.load(
        table_ptr + pay_off[:, None] + offs_i[None, :], mask=valid[:, None], other=0
    )
    sc_off = row_base + page_size * INDEX_K_PAYLOAD_BYTES + off * INDEX_K_SCALE_BYTES
    # The four e8m0 exponents of a row as one word; masked rows get scale 1.
    packed = tl.load(
        (table_ptr + sc_off).to(tl.pointer_type(tl.int32)),
        mask=valid,
        other=0x7F7F7F7F,
    )
    packed = tl.broadcast_to(packed[:, None], (BLOCK_L, HALF_D))
    # Byte i holds elements 2i and 2i+1, which use e8m0 block i // 16.
    shift = 8 * (offs_i // (HALF_D // INDEX_K_SCALE_BYTES))
    shift = tl.broadcast_to(shift[None, :], (BLOCK_L, HALF_D))
    k_low = _fp4_nibble_to_bf16(pay, packed, shift, _FP4_LOW_BF16_ASM)
    k_high = _fp4_nibble_to_bf16(pay, packed, shift, _FP4_HIGH_BF16_ASM)
    return k_low, k_high


@triton.jit
def _fp4_index_logits_from_k(q_even, q_odd, w, k_low, k_high, valid):
    return _fp4_index_logits_from_kt(
        q_even, q_odd, w, tl.trans(k_low), tl.trans(k_high), valid
    )


@triton.jit
def _fp4_index_logits_from_kt(q_even, q_odd, w, kt_low, kt_high, valid):
    """_fp4_index_logits_from_k on keys already transposed to [HALF_D, BLOCK_L]."""
    acc = tl.dot(q_even, kt_low)  # [H, BLOCK_L] fp32
    acc += tl.dot(q_odd, kt_high)
    # Same rounding points as _fp4_index_logits_tile.
    s = acc.to(tl.bfloat16).to(tl.float32)
    s = tl.maximum(s, 0.0)
    s = (s * w[:, None]).to(tl.bfloat16).to(tl.float32)
    logit = tl.sum(s, axis=0).to(tl.bfloat16).to(tl.float32)
    return tl.where(valid, logit, float("-inf"))


@triton.jit
def _fp4_index_row_query(
    q_ptr,
    w_ptr,
    b,
    stride_qb,
    stride_qh,
    stride_wb,
    H: tl.constexpr,
    HALF_D: tl.constexpr,
):
    offs_h = tl.arange(0, H)
    offs_i = tl.arange(0, HALF_D)
    q = q_ptr + b * stride_qb + offs_h[:, None] * stride_qh + 2 * offs_i[None, :]
    q_even = tl.load(q)
    q_odd = tl.load(q + 1)
    w = tl.load(w_ptr + b * stride_wb + offs_h).to(tl.float32)
    return q_even, q_odd, w


@triton.jit
def _compact_candidate_mask_kernel(
    lens,
    mask,
    union,
    counts,
    out,
    width,
    mask_stride,
    union_stride,
    out_stride,
    GROUP: tl.constexpr,
    LANES: tl.constexpr,
    BLOCK: tl.constexpr,
    CHUNK: tl.constexpr,
    MIN_LEN: tl.constexpr,
):
    """Append each block selected by any row once. Initialize skipped scores."""
    group = tl.program_id(0)
    lanes = tl.arange(0, LANES)
    rows = group * GROUP + lanes
    length = tl.minimum(tl.max(tl.load(lens + rows, lanes < GROUP, 0), 0), width)
    if length < MIN_LEN:
        return
    for tile in range(tl.program_id(1), tl.cdiv(length, CHUNK), tl.num_programs(1)):
        cols = tile * CHUNK + tl.arange(0, CHUNK)
        live = (lanes[:, None] < GROUP) & (cols[None, :] < length)
        selected = tl.load(
            mask + rows[:, None] * mask_stride + cols[None, :], live, False
        )
        tl.store(out + rows[:, None] * out_stride + cols[None, :], -float("inf"), live)
        any_row = tl.max(selected.to(tl.int32), 0)
        keep = tl.max(tl.reshape(any_row, (CHUNK // BLOCK, BLOCK)), 1)
        base = tl.atomic_add(counts + group, tl.sum(keep, 0), sem="relaxed")
        blocks = tile * (CHUNK // BLOCK) + tl.arange(0, CHUNK // BLOCK)
        tl.store(
            union + group * union_stride + base + tl.cumsum(keep, 0) - 1,
            blocks,
            keep != 0,
        )


@triton.jit
def _fp4_index_logits_paged_grouped_kernel(
    q,
    weights,
    req,
    req_table,
    lens,
    table,
    mask,
    union,
    counts,
    out,
    width,
    page_size,
    cache_stride,
    req_stride,
    mask_stride,
    union_stride,
    out_stride,
    stride_qb,
    stride_qh,
    stride_wb,
    RATIO: tl.constexpr,
    HAS_MASK: tl.constexpr,
    GROUP: tl.constexpr,
    LANES: tl.constexpr,
    MIN_LEN: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_L: tl.constexpr,
    HALF_D: tl.constexpr,
    H: tl.constexpr,
):
    first = tl.program_id(0) * GROUP
    lanes = tl.arange(0, LANES)
    max_len = tl.minimum(
        tl.max(tl.load(lens + first + lanes, lanes < GROUP, 0), 0), width
    )
    request = tl.load(req + first).to(tl.int64)
    size = max_len
    if union is not None:
        # Captured capacity can cover both short and sparse requests at replay.
        sparse = max_len >= MIN_LEN
        size = tl.where(sparse, tl.load(counts + tl.program_id(0)) * BLOCK, max_len)
    for tile in range(tl.program_id(1), tl.cdiv(size, BLOCK_L), tl.num_programs(1)):
        cols = tile * BLOCK_L + tl.arange(0, BLOCK_L)
        if union is not None:
            if sparse:
                block = tl.load(
                    union + tl.program_id(0) * union_stride + cols // BLOCK,
                    cols < size,
                    width // BLOCK + 1,
                )
                cols = block * BLOCK + cols % BLOCK
        valid = cols < max_len
        slots = (
            tl.load(req_table + request * req_stride + cols * RATIO, valid, 0).to(
                tl.int64
            )
            // RATIO
        )
        k_low, k_high = _fp4_index_k_tile(
            table, slots, valid, page_size, cache_stride, BLOCK_L, HALF_D
        )
        # Transposed here, once per tile: Triton 3.9 otherwise stages the operand
        # into shared memory again for every row of the group.
        kt_low, kt_high = tl.trans(k_low), tl.trans(k_high)
        for offset in tl.range(GROUP, loop_unroll_factor=1):
            row = first + offset
            q_even, q_odd, w = _fp4_index_row_query(
                q, weights, row, stride_qb, stride_qh, stride_wb, H, HALF_D
            )
            visible = cols < tl.minimum(tl.load(lens + row), width)
            if HAS_MASK:
                visible = visible & tl.load(
                    mask + row * mask_stride + cols, mask=visible, other=False
                )
            logits = _fp4_index_logits_from_kt(
                q_even, q_odd, w, kt_low, kt_high, visible
            )
            tl.store(out + row * out_stride + cols, logits, cols < width)


@triton.jit
def _fp4_index_logits_paged_balanced_kernel(
    q_ptr,
    w_ptr,
    req_ptr,
    req_table_ptr,
    lens_ptr,
    table_ptr,
    mask_ptr,
    out_ptr,
    B,
    L,
    page_size,
    row_stride,
    req_stride,
    mask_stride,
    out_stride,
    stride_qb,
    stride_qh,
    stride_wb,
    H: tl.constexpr,
    HALF_D: tl.constexpr,
    RATIO: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    # Every program takes an equal, contiguous share of all rows' tiles, so one long
    # row is spread over the whole GPU instead of a fixed number of CTAs per row.
    rows = tl.arange(0, BLOCK_B)
    tiles = tl.cdiv(
        tl.minimum(tl.load(lens_ptr + rows, mask=rows < B, other=0), L), BLOCK_L
    ).to(tl.int64)
    total = tl.sum(tiles, 0)
    pid = tl.program_id(0).to(tl.int64)
    start = pid * total // tl.num_programs(0)
    end = (pid + 1) * total // tl.num_programs(0)
    b = tl.sum((tl.cumsum(tiles, 0) <= start).to(tl.int32), 0)
    row_start = tl.sum(tl.where(rows < b, tiles, 0), 0)
    t = start
    # One pass per row in the share; the inner loop body has no row bookkeeping.
    while t < end:
        n_vis = tl.minimum(tl.load(lens_ptr + b), L)
        row_end = row_start + tl.cdiv(n_vis, BLOCK_L)
        stop = tl.minimum(row_end, end)
        req = tl.load(req_ptr + b).to(tl.int64)
        q_even, q_odd, w = _fp4_index_row_query(
            q_ptr, w_ptr, b, stride_qb, stride_qh, stride_wb, H, HALF_D
        )
        for tile in range(t, stop):
            offs_l = (tile - row_start) * BLOCK_L + tl.arange(0, BLOCK_L)
            valid = offs_l < n_vis
            if HAS_MASK:
                valid = valid & tl.load(
                    mask_ptr + b * mask_stride + offs_l,
                    mask=offs_l < n_vis,
                    other=False,
                )
            slot = (
                tl.load(
                    req_table_ptr + req * req_stride + offs_l * RATIO,
                    mask=valid,
                    other=0,
                ).to(tl.int64)
                // RATIO
            )
            k_low, k_high = _fp4_index_k_tile(
                table_ptr, slot, valid, page_size, row_stride, BLOCK_L, HALF_D
            )
            logit = _fp4_index_logits_from_k(q_even, q_odd, w, k_low, k_high, valid)
            tl.store(out_ptr + b * out_stride + offs_l, logit, mask=offs_l < L)
        t = stop
        b += 1
        row_start = row_end


def _paged_gluon_supported(heads: int) -> bool:
    from .fp4_indexer_gluon import fp4_index_logits_paged_gluon_supported

    return fp4_index_logits_paged_gluon_supported(heads)


def _launch_fp4_index_logits_paged_balanced_gluon(*args):
    """Same scores as _launch_fp4_index_logits_paged_balanced, bit for bit."""
    from .fp4_indexer_gluon import launch_fp4_index_logits_paged_balanced_gluon

    launch_fp4_index_logits_paged_balanced_gluon(*args)


def _launch_fp4_index_logits_paged_balanced(
    q,
    weights,
    req,
    req_table,
    lens,
    table,
    candidate_mask,
    out,
    page_size,
    max_len,
    ratio,
    programs_per_sm=8,
    num_warps=4,
    block_l=128,
):
    batch, heads, _ = q.shape
    num_sms = current_arch().num_sms
    _fp4_index_logits_paged_balanced_kernel[(num_sms * programs_per_sm,)](
        q,
        weights,
        req,
        req_table,
        lens,
        table,
        candidate_mask,
        out,
        batch,
        max_len,
        page_size,
        table.stride(0),
        req_table.stride(0),
        candidate_mask.stride(0) if candidate_mask is not None else 0,
        out.stride(0),
        q.stride(0),
        q.stride(1),
        weights.stride(0),
        H=heads,
        HALF_D=INDEX_HEAD_DIM // 2,
        RATIO=ratio,
        HAS_MASK=candidate_mask is not None,
        BLOCK_L=block_l,
        BLOCK_B=triton.next_power_of_2(batch),
        num_warps=num_warps,
    )


@triton.jit
def _fp4_index_queries_t(
    q,
    weights,
    first_row,
    stride_qb,
    stride_qh,
    stride_wb,
    R: tl.constexpr,
    H: tl.constexpr,
    HALF_D: tl.constexpr,
):
    """R rows' query halves as [HALF_D, R * H] dot operands, with their head weights."""
    n = tl.arange(0, R * H)
    row = (first_row + n // H).to(tl.int64)
    offs_i = tl.arange(0, HALF_D)
    ptr = (
        q
        + row[:, None] * stride_qb
        + (n % H)[:, None] * stride_qh
        + 2 * offs_i[None, :]
    )
    w = tl.load(weights + row * stride_wb + n % H).to(tl.float32)
    return tl.trans(tl.load(ptr)), tl.trans(tl.load(ptr + 1)), w


@triton.jit
def _fp4_index_rows_logits(
    q_even_t,
    q_odd_t,
    w,
    k_low,
    k_high,
    R: tl.constexpr,
    H: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    """[R, BLOCK_L] logits of R rows against one key tile, heads on the dot's N axis."""
    acc = tl.dot(k_low, q_even_t)  # [BLOCK_L, R * H] fp32
    acc += tl.dot(k_high, q_odd_t)
    s = acc.to(tl.bfloat16).to(tl.float32)
    s = tl.maximum(s, 0.0)
    s = (s * w[None, :]).to(tl.bfloat16).to(tl.float32)
    logits = tl.sum(tl.reshape(s, (BLOCK_L, R, H)), axis=2)
    return tl.trans(logits.to(tl.bfloat16).to(tl.float32))


@triton.jit
def _fp4_index_store_dense_rows(
    out,
    lens,
    logits,
    first_row,
    cols,
    valid,
    width,
    out_stride,
    R: tl.constexpr,
):
    r = tl.arange(0, R)
    rows = (first_row + r).to(tl.int64)
    row_lens = tl.minimum(tl.load(lens + first_row + r), width)
    visible = valid[None, :] & (cols[None, :] < row_lens[:, None])
    tl.store(
        out + rows[:, None] * out_stride + cols[None, :],
        tl.where(visible, logits, float("-inf")),
        (cols[None, :] < width) & (r[:, None] < R),
    )


@triton.jit
def _fp4_index_logits_paged_stacked_kernel(
    q,
    weights,
    req,
    req_table,
    lens,
    table,
    out,
    width,
    page_size,
    cache_stride,
    req_stride,
    out_stride,
    stride_qb,
    stride_qh,
    stride_wb,
    RATIO: tl.constexpr,
    GROUP: tl.constexpr,
    LANES: tl.constexpr,
    BLOCK_L: tl.constexpr,
    HALF_D: tl.constexpr,
    H: tl.constexpr,
    R_A: tl.constexpr,
    R_B: tl.constexpr,
    R_C: tl.constexpr,
):
    """Score a verify request's rows on shared key tiles using Hopper wgmma
    (6 rows -> 4 + 2), keeping each piece's queries resident across tiles."""
    g = tl.program_id(0)
    first = g * GROUP
    lanes = tl.arange(0, LANES)
    max_len = tl.minimum(
        tl.max(tl.load(lens + first + lanes, lanes < GROUP, 0), 0), width
    )
    request = tl.load(req + first).to(tl.int64)
    qa_even, qa_odd, wa = _fp4_index_queries_t(
        q, weights, first, stride_qb, stride_qh, stride_wb, R_A, H, HALF_D
    )
    if R_B > 0:
        qb_even, qb_odd, wb = _fp4_index_queries_t(
            q, weights, first + R_A, stride_qb, stride_qh, stride_wb, R_B, H, HALF_D
        )
    if R_C > 0:
        qc_even, qc_odd, wc = _fp4_index_queries_t(
            q,
            weights,
            first + R_A + R_B,
            stride_qb,
            stride_qh,
            stride_wb,
            R_C,
            H,
            HALF_D,
        )
    tiles = tl.cdiv(max_len, BLOCK_L)
    for tile in range(tl.program_id(1), tiles, tl.num_programs(1)):
        cols = tile * BLOCK_L + tl.arange(0, BLOCK_L)
        valid = cols < max_len
        slots = (
            tl.load(
                req_table + request * req_stride + cols.to(tl.int64) * RATIO,
                valid,
                0,
            ).to(tl.int64)
            // RATIO
        )
        k_low, k_high = _fp4_index_k_tile(
            table, slots, valid, page_size, cache_stride, BLOCK_L, HALF_D
        )
        logits = _fp4_index_rows_logits(
            qa_even, qa_odd, wa, k_low, k_high, R_A, H, BLOCK_L
        )
        _fp4_index_store_dense_rows(
            out, lens, logits, first, cols, valid, width, out_stride, R_A
        )
        if R_B > 0:
            logits = _fp4_index_rows_logits(
                qb_even, qb_odd, wb, k_low, k_high, R_B, H, BLOCK_L
            )
            _fp4_index_store_dense_rows(
                out, lens, logits, first + R_A, cols, valid, width, out_stride, R_B
            )
        if R_C > 0:
            logits = _fp4_index_rows_logits(
                qc_even, qc_odd, wc, k_low, k_high, R_C, H, BLOCK_L
            )
            _fp4_index_store_dense_rows(
                out,
                lens,
                logits,
                first + R_A + R_B,
                cols,
                valid,
                width,
                out_stride,
                R_C,
            )


def _stacked_row_pieces(rows: int) -> tuple[int, int, int]:
    pieces = []
    while rows:
        pieces.append(min(4, 1 << (rows.bit_length() - 1)))
        rows -= pieces[-1]
    assert len(pieces) <= 3
    return tuple(pieces + [0] * (3 - len(pieces)))


def _launch_fp4_index_logits_paged_stacked(
    q: torch.Tensor,
    weights: torch.Tensor,
    req: torch.Tensor,
    req_table: torch.Tensor,
    lens: torch.Tensor,
    table: torch.Tensor,
    out: torch.Tensor,
    page_size: int,
    max_len: int,
    ratio: int,
    rows_per_request: int,
    workers: int,
) -> None:
    r_a, r_b, r_c = _stacked_row_pieces(rows_per_request)
    groups = q.shape[0] // rows_per_request
    _fp4_index_logits_paged_stacked_kernel[(groups, workers)](
        q,
        weights,
        req,
        req_table,
        lens,
        table,
        out,
        max_len,
        page_size,
        table.stride(0),
        req_table.stride(0),
        out.stride(0),
        q.stride(0),
        q.stride(1),
        weights.stride(0),
        RATIO=ratio,
        GROUP=rows_per_request,
        LANES=triton.next_power_of_2(rows_per_request),
        BLOCK_L=_STACKED_TILE_BLOCKS * CANDIDATE_BLOCK_SIZE,
        HALF_D=INDEX_HEAD_DIM // 2,
        H=q.shape[1],
        R_A=r_a,
        R_B=r_b,
        R_C=r_c,
        num_warps=8,
    )


@triton.jit
def _fp4_index_logits_paged_compact_kernel(
    q_ptr,
    w_ptr,
    req_ptr,
    req_table_ptr,
    lens_ptr,
    table_ptr,
    blocks_ptr,
    compact_lens_ptr,
    out_ptr,
    compact_width,
    page_size,
    table_stride,
    req_stride,
    blocks_stride,
    out_stride,
    stride_qb,
    stride_qh,
    stride_wb,
    RATIO: tl.constexpr,
    CAND_BLOCK: tl.constexpr,
    BLOCK_L: tl.constexpr,
    HALF_D: tl.constexpr,
    H: tl.constexpr,
):
    """Score only each row's published candidate blocks into a compact [B, compact_width]
    float32 tensor using Hopper wgmma, keeping queries resident across tiles."""
    b = tl.program_id(0)
    n_compact = tl.minimum(tl.load(compact_lens_ptr + b), compact_width)
    row_len = tl.load(lens_ptr + b)
    req = tl.load(req_ptr + b).to(tl.int64)
    q_even_t, q_odd_t, w = _fp4_index_queries_t(
        q_ptr, w_ptr, b, stride_qb, stride_qh, stride_wb, 1, H, HALF_D
    )
    for tile in range(
        tl.program_id(1), tl.cdiv(n_compact, BLOCK_L), tl.num_programs(1)
    ):
        offs = tile * BLOCK_L + tl.arange(0, BLOCK_L)
        in_range = offs < n_compact
        blk = tl.load(
            blocks_ptr + b * blocks_stride + (offs // CAND_BLOCK),
            mask=in_range,
            other=-1,
        )
        pos = blk * CAND_BLOCK + (offs % CAND_BLOCK)
        valid = in_range & (blk >= 0) & (pos < row_len)
        slots = (
            tl.load(
                req_table_ptr + req * req_stride + pos.to(tl.int64) * RATIO,
                mask=valid,
                other=0,
            ).to(tl.int64)
            // RATIO
        )
        k_low, k_high = _fp4_index_k_tile(
            table_ptr, slots, valid, page_size, table_stride, BLOCK_L, HALF_D
        )
        acc = tl.dot(k_low, q_even_t)
        acc += tl.dot(k_high, q_odd_t)
        s = acc.to(tl.bfloat16).to(tl.float32)
        s = tl.maximum(s, 0.0)
        s = (s * w[None, :]).to(tl.bfloat16).to(tl.float32)
        logit = tl.sum(s, axis=1).to(tl.bfloat16).to(tl.float32)
        logit = tl.where(valid, logit, float("-inf"))
        tl.store(out_ptr + b * out_stride + offs, logit, mask=offs < compact_width)


def fp4_index_logits_paged_compact(
    q: torch.Tensor,
    weights: torch.Tensor,
    req: torch.Tensor,
    req_table: torch.Tensor,
    lens: torch.Tensor,
    table: torch.Tensor,
    page_size: int,
    blocks: torch.Tensor,
    compact_lens: torch.Tensor,
    compact_width: int,
    ratio: int,
    candidate_block_size: int = CANDIDATE_BLOCK_SIZE,
) -> torch.Tensor:
    """Score each row's published candidate blocks into a compact [B, compact_width] tensor."""
    assert q.dtype == torch.bfloat16 and q.shape[-1] == INDEX_HEAD_DIM
    assert table.dtype == torch.uint8 and table.ndim == 2
    assert ratio in (1, 2)
    assert table.data_ptr() % 4 == 0 and table.stride(0) % 4 == 0
    assert req_table.stride(1) == 1
    assert blocks.dtype == torch.int32 and blocks.stride(1) == 1
    batch, heads, _ = q.shape
    q = q.contiguous()
    weights = weights.to(torch.bfloat16).contiguous()
    req = req.contiguous()
    lens = lens.contiguous()
    compact_lens = compact_lens.contiguous()
    out = aligned_new_empty(
        shape=(batch, compact_width),
        dtype=torch.float32,
        device=q.device,
        alignment_bytes=get_input_stride_alignment_bytes(),
    )
    if not batch or not compact_width:
        return out
    BLOCK_L = 128
    workers = min(
        triton.cdiv(compact_width, BLOCK_L),
        triton.cdiv(current_arch().num_sms * 4, batch),
    )
    _fp4_index_logits_paged_compact_kernel[(batch, workers)](
        q,
        weights,
        req,
        req_table,
        lens,
        table,
        blocks,
        compact_lens,
        out,
        compact_width,
        page_size,
        table.stride(0),
        req_table.stride(0),
        blocks.stride(0),
        out.stride(0),
        q.stride(0),
        q.stride(1),
        weights.stride(0),
        RATIO=ratio,
        CAND_BLOCK=candidate_block_size,
        BLOCK_L=BLOCK_L,
        HALF_D=INDEX_HEAD_DIM // 2,
        H=heads,
        num_warps=4,
    )
    return out
