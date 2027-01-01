# SPDX-License-Identifier: Apache-2.0
"""Fused FP8 preparation for the SM120 kernel: two Triton passes into the workspace.

Replaces a Torch chain (FP32 copy, amax, divide, cast,
padded copy, V transpose copy) with one per-head amax pass and one pack pass that
writes the kernel's own buffers directly:

    Q/K  [H, padded_S, 128]   same token/column order as the input
    V    [H, 128, padded_S]   transposed here, so the kernel stays unchanged

Scales stay per head and the quantization recipe is the same (amax/448, div.rn,
clamp, E4M3), so the kernel's numerics do not move. The pack pass writes every
position of the padded buffers, padding included, because the workspace comes
from torch.empty.

The same passes split for a Ulysses exchange in the kernel's format: each rank
folds its sequence shard into the per-head maximums (a max, so any reduction
order gives the same bytes), the group all-reduces them,
quantize_heads_destination_major() writes the E4M3 bytes grouped by the rank
that owns each head, and pack_quantized() moves the received bytes into the
workspace. The bytes match fused_prepare() on the gathered BF16 sequence.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches

# Power of two >= 16: the V^T key permutation works in groups of 16 tokens.
BLOCK_TOKENS = 64


# Triton's `/` lowers to div.full.f32 (approximate); Torch divides with div.rn.
# The FP8 bytes must match the Torch prepare() path, so the exact division is kept.
@triton.jit
def _divide_rn(numerator, denominator):
    return tl.inline_asm_elementwise(
        "div.rn.f32 $0, $1, $2;",
        "=f,f,f",
        [numerator, denominator],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _load_tile(
    base,
    head,
    tokens,
    columns,
    valid,
    head_stride: tl.constexpr,
    token_stride: tl.constexpr,
):
    offsets = head * head_stride + tokens[:, None] * token_stride + columns[None, :]
    return tl.load(base + offsets, mask=valid, other=0.0).to(tl.float32)


@triton.jit
def _quantize(values, scale):
    scaled = _divide_rn(values, scale)
    scaled = tl.maximum(tl.minimum(scaled, 448.0), -448.0)
    return scaled.to(tl.float8e4nv)


# Pass 1: one program per (head, token block); each reduces its Q/K/V tile to
# three scalars and folds them into maximums[operand, head].
@triton.jit
def _head_amax_qkv(
    q,
    k,
    v,
    maximums,
    sequence,
    head_stride: tl.constexpr,
    token_stride: tl.constexpr,
    heads: tl.constexpr,
    block_tokens: tl.constexpr,
):
    head = tl.program_id(0)
    tokens = tl.program_id(1) * block_tokens + tl.arange(0, block_tokens)
    columns = tl.arange(0, 128)
    valid = tokens[:, None] < sequence

    q_tile = _load_tile(q, head, tokens, columns, valid, head_stride, token_stride)
    tl.atomic_max(maximums + 0 * heads + head, tl.max(tl.abs(q_tile)))

    k_tile = _load_tile(k, head, tokens, columns, valid, head_stride, token_stride)
    tl.atomic_max(maximums + 1 * heads + head, tl.max(tl.abs(k_tile)))

    v_tile = _load_tile(v, head, tokens, columns, valid, head_stride, token_stride)
    tl.atomic_max(maximums + 2 * heads + head, tl.max(tl.abs(v_tile)))


# Torch evaluates `tensor / 448.0` as `tensor * (1/448)` with the reciprocal in
# FP32 (CPU-scalar divisor fast path). The same product keeps the scales bit-equal.
# The device is explicit: models first import this backend while they are built
# under a meta-device context, where .item() fails.
INVERSE_FP8_MAX = (torch.ones((), dtype=torch.float32, device="cpu") / 448.0).item()


# scales[operand, head] = amax * (1/448), or 1 for an all-zero head.
@triton.jit
def _head_scales(
    maximums,
    scales,
    inverse_fp8_max,
    count: tl.constexpr,
    block: tl.constexpr,
):
    offsets = tl.arange(0, block)
    valid = offsets < count
    maximum = tl.load(maximums + offsets, mask=valid, other=0.0)
    scale = tl.where(maximum > 0.0, maximum * inverse_fp8_max, 1.0)
    tl.store(scales + offsets, scale, mask=valid)


# Pass 2: one program per (head, token block) up to padded_queries. Q/K tiles go
# out in [token, column] order; the V tile is transposed in registers/shared and
# goes out in [column, token]. Loads are masked on the input token, stores on the
# buffer position, so padding positions receive quantized zeros.
# Both pack kernels use runtime extents so changing S does not recompile them.
# The padded strides are always multiples of 128 and 32, respectively, so they
# retain Triton's normal alignment specialization even as their values change.
@triton.jit(do_not_specialize=["sequence"])
def _pack_qkv(
    q,
    k,
    v,
    q_fp8,
    k_fp8,
    v_fp8,
    scales,
    sequence,
    head_stride: tl.constexpr,
    token_stride: tl.constexpr,
    padded_queries,
    padded_keys,
    heads: tl.constexpr,
    block_tokens: tl.constexpr,
):
    head = tl.program_id(0)
    tokens = tl.program_id(1) * block_tokens + tl.arange(0, block_tokens)
    columns = tl.arange(0, 128)
    valid = tokens[:, None] < sequence

    q_scale = tl.load(scales + 0 * heads + head)
    k_scale = tl.load(scales + 1 * heads + head)
    v_scale = tl.load(scales + 2 * heads + head)

    # Q is padded to the 128-row query tile, K/V to the 32-key tile.
    hsd_offsets = head * padded_queries * 128 + tokens[:, None] * 128 + columns[None, :]
    k_offsets = head * padded_keys * 128 + tokens[:, None] * 128 + columns[None, :]
    in_queries = tokens[:, None] < padded_queries
    in_keys = tokens[:, None] < padded_keys

    q_tile = _load_tile(q, head, tokens, columns, valid, head_stride, token_stride)
    tl.store(q_fp8 + hsd_offsets, _quantize(q_tile, q_scale), mask=in_queries)

    k_tile = _load_tile(k, head, tokens, columns, valid, head_stride, token_stride)
    tl.store(k_fp8 + k_offsets, _quantize(k_tile, k_scale), mask=in_keys)

    # The kernel packs P straight from the score fragment; V^T's stored key
    # order must follow it: stored position p holds key
    # p//16*16 + 8*((p%4)//2) + 2*((p%16)//4) + p%2.
    # The permutation is applied on the LOAD side as a row gather: every gathered
    # row is still 256 contiguous bytes, and the transposed store stays contiguous.
    # Permuting the store instead scatters bytes inside 16 B windows and doubled
    # the prepare time.
    source_tokens = (
        tokens // 16 * 16
        + 8 * ((tokens % 4) // 2)
        + 2 * ((tokens % 16) // 4)
        + tokens % 2
    )
    valid_source = source_tokens[:, None] < sequence

    hds_offsets = (
        head * 128 * padded_keys + columns[:, None] * padded_keys + tokens[None, :]
    )
    in_keys_transposed = tokens[None, :] < padded_keys

    v_tile = _load_tile(
        v, head, source_tokens, columns, valid_source, head_stride, token_stride
    )
    tl.store(
        v_fp8 + hds_offsets,
        tl.trans(_quantize(v_tile, v_scale)),
        mask=in_keys_transposed,
    )


# Prescale bounds so hoisted rcp.approx.ftz.f32 stays normal without mantissa rounding.
_SCALE_TINY = tl.constexpr(2.0**-64)
_SCALE_HUGE = tl.constexpr(2.0**64)
_PRESCALE_UP = tl.constexpr(2.0**96)
_PRESCALE_DOWN = tl.constexpr(2.0**-96)


# Scalar-hoisted rcp + 1-step NR + FMA residual matches div.rn.f32 bit-for-bit across
# all BF16 values and positive finite FP32 scales; float8e4nv saturates +-512 to +-448.
@triton.jit
def _quantize_hoisted_rn(values, scale):
    values = values.to(tl.float32)
    if (scale < _SCALE_TINY) | (scale > _SCALE_HUGE):
        factor = tl.where(scale < _SCALE_TINY, _PRESCALE_UP, _PRESCALE_DOWN)
        scale = scale * factor
        values = values * factor
    limit = scale * 512.0
    x = tl.maximum(tl.minimum(values, limit), -limit)
    # scale is in [2^-64, 2^64], so .ftz avoids the software subnormal guard wrapper.
    y0 = tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;",
        "=f,f",
        [scale],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    inv_scale = tl.fma(y0, tl.fma(-scale, y0, 1.0), y0)
    q0 = x * inv_scale
    q = tl.fma(inv_scale, tl.fma(-scale, q0, x), q0)
    # Preserve -0.0 sign bit (fma(-s, -0.0, -0.0) returns +0.0 in IEEE RN).
    q = tl.inline_asm_elementwise(
        "copysign.f32 $0, $1, $2;",
        "=f,f,f",
        [x, q],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    return q.to(tl.float8e4nv)


# One program per (token block, head) of the local shard: Q, K and V of a
# (token, head) go out as one 384-byte record at
# records[head // local_heads, token, head % local_heads], the layout of a
# destination-major Ulysses exchange. Reverse-LIFO traversal across all heads
# reuses _head_amax_qkv's L2 tail, and .cs loads on SM120/SM121 evict dead BF16
# inputs first so unread inputs and written FP8 records stay L2-resident.
@triton.jit(do_not_specialize=["sequence"])
def _quantize_destination_major(
    q,
    k,
    v,
    records,
    scales,
    sequence,
    head_stride: tl.constexpr,
    token_stride: tl.constexpr,
    heads: tl.constexpr,
    local_heads: tl.constexpr,
    block_tokens: tl.constexpr,
    load_cache_modifier: tl.constexpr,
):
    pid = tl.program_id(0)
    head = pid % heads
    token_block = (tl.cdiv(sequence, block_tokens) - 1) - (pid // heads)
    destination = head // local_heads
    local_head = head % local_heads

    tokens = token_block * block_tokens + tl.arange(0, block_tokens)
    columns = tl.arange(0, 128)
    valid = tokens[:, None] < sequence

    q_scale = tl.load(scales + 0 * heads + head)
    k_scale = tl.load(scales + 1 * heads + head)
    v_scale = tl.load(scales + 2 * heads + head)

    tokens64 = tokens.to(tl.int64)
    in_offsets = (
        head.to(tl.int64) * head_stride
        + tokens64[:, None] * token_stride
        + columns[None, :]
    )
    rows = destination.to(tl.int64) * sequence + tokens64
    out_offsets = (rows[:, None] * local_heads + local_head) * 384 + columns[None, :]

    # Issue all three BF16 loads before FP32 casts to overlap DRAM latency at half
    # the live register footprint.
    q_tile = tl.load(q + in_offsets, mask=valid, cache_modifier=load_cache_modifier)
    k_tile = tl.load(k + in_offsets, mask=valid, cache_modifier=load_cache_modifier)
    v_tile = tl.load(v + in_offsets, mask=valid, cache_modifier=load_cache_modifier)

    tl.store(records + out_offsets, _quantize_hoisted_rn(q_tile, q_scale), mask=valid)
    tl.store(
        records + out_offsets + 128, _quantize_hoisted_rn(k_tile, k_scale), mask=valid
    )
    tl.store(
        records + out_offsets + 256, _quantize_hoisted_rn(v_tile, v_scale), mask=valid
    )


# _pack_qkv for operands that are already E4M3: the same stores, fed by byte
# loads instead of the quantization. Masked positions load 0, the byte the
# quantization writes for a zero.
@triton.jit(do_not_specialize=["sequence"])
def _pack_quantized(
    q,
    k,
    v,
    q_fp8,
    k_fp8,
    v_fp8,
    sequence,
    head_stride: tl.constexpr,
    token_stride: tl.constexpr,
    padded_queries,
    padded_keys,
    block_tokens: tl.constexpr,
):
    head = tl.program_id(0)
    tokens = tl.program_id(1) * block_tokens + tl.arange(0, block_tokens)
    columns = tl.arange(0, 128)
    valid = tokens[:, None] < sequence

    hsd_offsets = head * padded_queries * 128 + tokens[:, None] * 128 + columns[None, :]
    k_offsets = head * padded_keys * 128 + tokens[:, None] * 128 + columns[None, :]
    in_queries = tokens[:, None] < padded_queries
    in_keys = tokens[:, None] < padded_keys
    source = head * head_stride + tokens[:, None] * token_stride + columns[None, :]

    tl.store(
        q_fp8 + hsd_offsets, tl.load(q + source, mask=valid, other=0), mask=in_queries
    )
    tl.store(k_fp8 + k_offsets, tl.load(k + source, mask=valid, other=0), mask=in_keys)

    source_tokens = (
        tokens // 16 * 16
        + 8 * ((tokens % 4) // 2)
        + 2 * ((tokens % 16) // 4)
        + tokens % 2
    )
    valid_source = source_tokens[:, None] < sequence
    hds_offsets = (
        head * 128 * padded_keys + columns[:, None] * padded_keys + tokens[None, :]
    )
    v_source = (
        head * head_stride + source_tokens[:, None] * token_stride + columns[None, :]
    )
    tl.store(
        v_fp8 + hds_offsets,
        tl.trans(tl.load(v + v_source, mask=valid_source, other=0)),
        mask=tokens[None, :] < padded_keys,
    )


def head_maximums(q, k, v, maximums):
    """Fold max |x| of each head of [H, S, 128] views into ``maximums`` [3, H] FP32.

    ``maximums`` starts at zero, or at the maximums of other tokens of the same heads.
    """
    heads, sequence = q.shape[:2]
    with torch.cuda.device(q.device):
        _head_amax_qkv[(heads, triton.cdiv(sequence, BLOCK_TOKENS))](
            q,
            k,
            v,
            maximums,
            sequence,
            head_stride=q.stride(0),
            token_stride=q.stride(1),
            heads=heads,
            block_tokens=BLOCK_TOKENS,
            num_warps=8,
        )


def head_scales(maximums, scales):
    """scales[operand, head] = maximums * (1/448), or 1 for an all-zero head."""
    count = maximums.numel()
    with torch.cuda.device(maximums.device):
        _head_scales[(1,)](
            maximums,
            scales,
            INVERSE_FP8_MAX,
            count=count,
            block=triton.next_power_of_2(count),
            num_warps=1,
        )


@torch.compiler.assume_constant_result
def _dest_major_load_cache_modifier() -> str:
    # .cs (LDG.E.EF.128) helps SM120/SM121 GDDR7 L2 lifecycle; hurts HBM3/HBM3e cold reads.
    arch = current_arch()
    return ".cs" if arch.is_sm(12, 0) or arch.is_sm(12, 1) else ""


@replay_launches
def quantize_heads_destination_major(q, k, v, scales, world, records):
    """Quantize [H, S, 128] views with ``scales`` [3, H] into the exchange records.

    ``records`` is [world, S, H / world, 384] E4M3: block p holds the heads rank p
    owns, each (token, head) as its Q, K and V bytes in order.
    """
    heads, sequence = q.shape[:2]
    # 16 tokens x 128 cols across 4 warps gives 16 elems/thread (LDG.128 + STG.128).
    block_tokens = 16
    with torch.cuda.device(q.device):
        _quantize_destination_major[(heads * triton.cdiv(sequence, block_tokens),)](
            q,
            k,
            v,
            records,
            scales,
            sequence,
            head_stride=q.stride(0),
            token_stride=q.stride(1),
            heads=heads,
            local_heads=heads // world,
            block_tokens=block_tokens,
            load_cache_modifier=_dest_major_load_cache_modifier(),
            num_warps=4,
        )


def pack_quantized(q, k, v, workspace):
    """Move [H, S, 128] E4M3 views into the workspace as fused_prepare() lays it out."""
    heads, sequence = q.shape[:2]
    padded_queries = workspace.q_fp8.shape[1]
    with torch.cuda.device(q.device):
        _pack_quantized[(heads, triton.cdiv(padded_queries, BLOCK_TOKENS))](
            q.view(torch.uint8),
            k.view(torch.uint8),
            v.view(torch.uint8),
            workspace.q_fp8.view(torch.uint8),
            workspace.k_fp8.view(torch.uint8),
            workspace.v_fp8.view(torch.uint8),
            sequence,
            head_stride=q.stride(0),
            token_stride=q.stride(1),
            padded_queries=padded_queries,
            padded_keys=workspace.k_fp8.shape[1],
            block_tokens=BLOCK_TOKENS,
            num_warps=8,
        )


def fused_prepare(q, k, v, workspace):
    """Three launches: per-head amax, scale finalize, direct pack into the workspace.

    q, k, v are [H, S, 128] views with one shared stride set; the workspace buffers are
    sized for this S and H.
    """
    heads = q.shape[0]
    sequence = q.shape[1]
    padded_queries = workspace.q_fp8.shape[1]
    padded_keys = workspace.k_fp8.shape[1]
    head_stride = q.stride(0)
    token_stride = q.stride(1)

    head_maximums(q, k, v, workspace.maximums)
    head_scales(workspace.maximums, workspace.scales)
    with torch.cuda.device(q.device):
        _pack_qkv[(heads, triton.cdiv(padded_queries, BLOCK_TOKENS))](
            q,
            k,
            v,
            workspace.q_fp8,
            workspace.k_fp8,
            workspace.v_fp8,
            workspace.scales,
            sequence,
            head_stride=head_stride,
            token_stride=token_stride,
            padded_queries=padded_queries,
            padded_keys=padded_keys,
            heads=heads,
            block_tokens=BLOCK_TOKENS,
            num_warps=8,
        )
