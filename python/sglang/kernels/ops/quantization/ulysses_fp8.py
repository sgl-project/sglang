# SPDX-License-Identifier: Apache-2.0
"""FP8 records for a Ulysses all-to-all: E4M3 rows with one FP32 scale each.

Each (token, head) row of up to three [B, S, H, D] tensors is quantized with
scale = max(amax / 448, 1e-12) into a record of N * D E4M3 bytes
followed by N FP32 scales. quantize_records() writes the records grouped by the
rank they go to, split by head (the input exchange, records
[world, B, S, H / world]) or by token (the output exchange, records
[world, B, S / world, H]). dequantize_records() reads records back into BF16 or
FP16 tensors, gathering the heads or tokens the same split scattered.

Coverage: CUDA SM89+ (E4M3FN) via Triton; D a multiple of 4 up to 256; the feature
dimension contiguous. Ulysses exchange layouts only, not a general quantizer.
"""

import torch
import triton
import triton.language as tl

SPLIT_NONE = 0
SPLIT_HEADS = 1
SPLIT_TOKENS = 2
FP8_MAX = tl.constexpr(448.0)
# Floor scale well above FP32 FLT_MIN (~1.18e-38) so FTZ cannot flush amax / 448 to 0.
MIN_SCALE = tl.constexpr(1e-12)


@triton.jit
def _record_index(b, t, h, batch, tokens, heads, world, SPLIT: tl.constexpr):
    """Record of (b, t, h) on the tensor side [batch, tokens, heads]."""
    if SPLIT == 1:
        local_heads = heads // world
        rank = h // local_heads
        return ((rank * batch + b) * tokens + t) * local_heads + h % local_heads
    elif SPLIT == 2:
        local_tokens = tokens // world
        rank = t // local_tokens
        return ((rank * batch + b) * local_tokens + t % local_tokens) * heads + h
    else:
        return (b * tokens + t) * heads + h


@triton.jit
def _quantize_one(
    x,
    payload,
    scales,
    source,
    record,
    columns,
    rows,
    mask,
    operand: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
):
    tile = tl.load(x + source[:, None] + columns[None, :], mask=mask, other=0.0)
    tile = tile.to(tl.float32)
    amax = tl.max(tl.abs(tile), axis=1)
    scale = tl.maximum(amax / FP8_MAX, MIN_SCALE)
    quantized = tl.clamp(tile / scale[:, None], -FP8_MAX, FP8_MAX)
    record_bytes: tl.constexpr = N * (D + 4)
    tl.store(
        payload + record[:, None] * record_bytes + operand * D + columns[None, :],
        quantized.to(tl.float8e4nv),
        mask=mask,
    )
    tl.store(
        scales + record * (record_bytes // 4) + (N * D) // 4 + operand,
        scale,
        mask=rows,
    )


@triton.jit
def _quantize_records(
    x0,
    x1,
    x2,
    payload,
    scales,
    batch,
    tokens,
    heads,
    world,
    stride_b: tl.int64,
    stride_t: tl.int64,
    stride_h: tl.int64,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK: tl.constexpr,
    SPLIT: tl.constexpr,
):
    t = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    h = tl.program_id(1)
    b = tl.program_id(2)
    columns = tl.arange(0, BLOCK_D)
    rows = t < tokens
    mask = rows[:, None] & (columns < D)[None, :]
    t64 = t.to(tl.int64)
    record = _record_index(b, t64, h, batch, tokens, heads, world, SPLIT)
    source = b.to(tl.int64) * stride_b + t64 * stride_t + h * stride_h
    _quantize_one(x0, payload, scales, source, record, columns, rows, mask, 0, N, D)
    if N > 1:
        _quantize_one(x1, payload, scales, source, record, columns, rows, mask, 1, N, D)
    if N > 2:
        _quantize_one(x2, payload, scales, source, record, columns, rows, mask, 2, N, D)


@triton.jit
def _dequantize_one(
    y,
    payload,
    scales,
    target,
    record,
    columns,
    rows,
    mask,
    operand: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
):
    record_bytes: tl.constexpr = N * (D + 4)
    quantized = tl.load(
        payload + record[:, None] * record_bytes + operand * D + columns[None, :],
        mask=mask,
        other=0.0,
    )
    scale = tl.load(
        scales + record * (record_bytes // 4) + (N * D) // 4 + operand,
        mask=rows,
        other=1.0,
    )
    value = quantized.to(tl.float32) * scale[:, None]
    tl.store(
        y + target[:, None] + columns[None, :],
        value.to(y.dtype.element_ty),
        mask=mask,
    )


@triton.jit
def _dequantize_records(
    y0,
    y1,
    y2,
    payload,
    scales,
    batch,
    tokens,
    heads,
    world,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK: tl.constexpr,
    SPLIT: tl.constexpr,
):
    t = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    h = tl.program_id(1)
    b = tl.program_id(2)
    columns = tl.arange(0, BLOCK_D)
    rows = t < tokens
    mask = rows[:, None] & (columns < D)[None, :]
    t64 = t.to(tl.int64)
    record = _record_index(b, t64, h, batch, tokens, heads, world, SPLIT)
    target = ((b.to(tl.int64) * tokens + t64) * heads + h) * D
    _dequantize_one(y0, payload, scales, target, record, columns, rows, mask, 0, N, D)
    if N > 1:
        _dequantize_one(
            y1, payload, scales, target, record, columns, rows, mask, 1, N, D
        )
    if N > 2:
        _dequantize_one(
            y2, payload, scales, target, record, columns, rows, mask, 2, N, D
        )


_BLOCK = 32


def record_bytes(operands: int, head_dim: int) -> int:
    """Bytes of one (token, head) record holding ``operands`` rows."""
    return operands * (head_dim + 4)


def _check_records(records: torch.Tensor, count: int, operands: int, head_dim: int):
    if (
        records.dtype != torch.uint8
        or not records.is_contiguous()
        or records.numel() != count * record_bytes(operands, head_dim)
    ):
        raise ValueError(
            f"records must be contiguous uint8 holding {count} records of "
            f"{record_bytes(operands, head_dim)} bytes"
        )


def quantize_records(
    tensors: tuple[torch.Tensor, ...],
    records: torch.Tensor,
    world: int = 1,
    split: int = SPLIT_NONE,
) -> None:
    """Write 1-3 [B, S, H, D] tensors with one stride set into ``records``.

    SPLIT_HEADS orders the records [world, B, S, H / world], SPLIT_TOKENS
    [world, B, S / world, H] and SPLIT_NONE [B, S, H].
    """
    first = tensors[0]
    batch, tokens, heads, head_dim = first.shape
    if not 1 <= len(tensors) <= 3 or any(
        x.shape != first.shape or x.stride() != first.stride() for x in tensors
    ):
        raise ValueError("1-3 tensors of one shape and stride set")
    if first.stride(-1) != 1 or head_dim % 4 or head_dim > 256:
        raise ValueError("head_dim must be a contiguous multiple of 4 up to 256")
    if (split == SPLIT_HEADS and heads % world) or (
        split == SPLIT_TOKENS and tokens % world
    ):
        raise ValueError(f"the split dimension must divide by world={world}")
    _check_records(records, batch * tokens * heads, len(tensors), head_dim)
    padded = list(tensors) + [first] * (3 - len(tensors))
    with torch.get_device_module(first.device).device(first.device):
        _quantize_records[(triton.cdiv(tokens, _BLOCK), heads, batch)](
            *padded,
            records.view(torch.float8_e4m3fn),
            records.view(torch.float32),
            batch,
            tokens,
            heads,
            world,
            first.stride(0),
            first.stride(1),
            first.stride(2),
            N=len(tensors),
            D=head_dim,
            BLOCK_D=triton.next_power_of_2(head_dim),
            BLOCK=_BLOCK,
            SPLIT=split,
        )


def dequantize_records(
    records: torch.Tensor,
    tensors: tuple[torch.Tensor, ...],
    world: int = 1,
    split: int = SPLIT_NONE,
) -> None:
    """Fill 1-3 contiguous [B, S, H, D] tensors from ``records``.

    ``split`` names how the records are grouped by rank, as in
    quantize_records(); (b, t, h) of the tensors reads its record from there.
    """
    first = tensors[0]
    batch, tokens, heads, head_dim = first.shape
    if not 1 <= len(tensors) <= 3 or any(
        x.shape != first.shape or not x.is_contiguous() for x in tensors
    ):
        raise ValueError("1-3 contiguous tensors of one shape")
    _check_records(records, batch * tokens * heads, len(tensors), head_dim)
    padded = list(tensors) + [first] * (3 - len(tensors))
    with torch.get_device_module(first.device).device(first.device):
        _dequantize_records[(triton.cdiv(tokens, _BLOCK), heads, batch)](
            *padded,
            records.view(torch.float8_e4m3fn),
            records.view(torch.float32),
            batch,
            tokens,
            heads,
            world,
            N=len(tensors),
            D=head_dim,
            BLOCK_D=triton.next_power_of_2(head_dim),
            BLOCK=_BLOCK,
            SPLIT=split,
        )
