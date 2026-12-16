"""Hopper wgmma scoring for the decode/verify FP4 indexer (Gluon).

Same logits as ``sm90_fp4_indexer`` with one difference in where the work
runs: keys are the wgmma M dimension, (row, head) pairs the N dimension, so a
request's DSpark verify rows share each decoded key tile and the MMA issues
from shared memory instead of per-row register fragments.

Numerics. The epilogue keeps the per-row kernel's rounding points (bf16 dot,
relu, bf16 weighted score, fp32 head sum, bf16 logit) and its exact head-sum
tree: ``S_g = ((h_g + h_{g+8}) + h_{g+16}) + h_{g+24}``, then pairs over the
bits 2, 1, 0 of g. The dot accumulates the 128 products in natural k order,
which differs from the per-row kernel's register-operand order. Results are
bit-identical whenever every fp32 partial sum is exact, which holds when the
combined block-scale exponents of a query/key pair (four 32-wide blocks) span
at most 2^9; wider spans may round differently.
"""

import functools

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared,
    mbarrier,
    tma,
    warpgroup_mma,
    warpgroup_mma_wait,
)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

# Triton before 3.9 only has the private _reinterpret; older Triton uses
# async_copy_global_to_shared instead of async_load.
if not hasattr(gl.shared_memory_descriptor, "reinterpret"):
    gl.shared_memory_descriptor.reinterpret = gl.shared_memory_descriptor._reinterpret
if not hasattr(tma, "async_load") and hasattr(tma, "async_copy_global_to_shared"):
    tma.async_load = tma.async_copy_global_to_shared

from sglang.srt.environ import envs

# wgmma M: keys per tile (one warpgroup).
BLOCK_K = gl.constexpr(64)
# Heads per query row; a 64-wide wgmma N holds two rows.
HEADS = 32
# Bounded-grid CTA targets; measured on H20 (32 requests x 6 rows, 61K-69K
# context). Per-row candidate programs are lighter; 2048-8192 are within 3%.
_GRID_CTAS = 2048
_CANDIDATE_GRID_CTAS = 4096
# 168 registers keep three CTAs (64 KiB shared memory each) resident per SM;
# measured on H20, the few spills cost less than dropping to two CTAs.
_MAX_REGS = 168
# Fixed groups use one group per thread in the CTA-local scan.
_MAX_BALANCED_GROUPS = 128
# A ragged batch may have one group per input row. At 256 the record table
# uses 4 KiB, and each of the 128 scan threads has two int32 values.
MAX_RAGGED_GROUPS = 256
_BALANCED_CTAS_PER_SM = 3


@functools.lru_cache(maxsize=8)
def _device_num_sms(dev_idx: int) -> int:
    return int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)


def _balanced_grid_cap(device: torch.device, default_ctas_per_sm: int) -> int:
    override = envs.SGLANG_OPT_DSV41_INDEXER_CTAS_PER_SM.get()
    ctas_per_sm = override if override > 0 else default_ctas_per_sm
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    return _device_num_sms(dev_idx) * ctas_per_sm


def _balanced_wgmma_enabled() -> bool:
    return envs.SGLANG_OPT_DSV41_INDEXER_BALANCED_WGMMA.get()


@triton.jit
def _max_i32(a, b):
    return tl.maximum(a, b)


@triton.jit
def _plan_ragged_groups_kernel(
    req_ptr,
    starts_ptr,
    lens_ptr,
    B,
    stride_req,
    GROUP: tl.constexpr,
    SIZE: tl.constexpr,
):
    row = tl.arange(0, SIZE)
    req = tl.load(req_ptr + row * stride_req, mask=row < B, other=0)
    prev = tl.load(
        req_ptr + (row - 1) * stride_req, mask=(row > 0) & (row < B), other=0
    )
    after = tl.load(req_ptr + (row + 1) * stride_req, mask=row + 1 < B, other=0)
    run_start = tl.associative_scan(tl.where(req != prev, row, 0), 0, _max_i32)
    length = (row - run_start) % GROUP + 1
    end = (row < B) & ((length == GROUP) | (row + 1 == B) | (req != after))
    ends = end.to(tl.int32)
    inclusive = tl.cumsum(ends, 0)
    count = tl.sum(ends, 0)
    # End rows own the compact prefix in row order. All other lanes own the
    # zero suffix in row order, so every slot has exactly one writer.
    dest = tl.where(end, inclusive - 1, count + row - inclusive)
    tl.store(starts_ptr + dest, tl.where(end, row + 1 - length, 0))
    tl.store(lens_ptr + dest, tl.where(end, length, 0))


def _plan_ragged_groups(req_indices: torch.Tensor, rows_per_group: int):
    """Split each consecutive request run into groups, padding the plan with zeros."""
    B = req_indices.shape[0]
    assert B <= MAX_RAGGED_GROUPS and 1 <= rows_per_group <= 8
    capacity = triton.next_power_of_2(B) if B else 0
    starts = torch.empty(capacity, dtype=torch.int32, device=req_indices.device)
    lengths = torch.empty_like(starts)
    if B:
        _plan_ragged_groups_kernel[(1,)](
            req_indices,
            starts,
            lengths,
            B,
            req_indices.stride(0),
            rows_per_group,
            capacity,
        )
    return starts, lengths


@gluon.jit
def _relu_weight(acc, w):
    # rn_bf16(relu(rn_bf16(acc)) * w) as fp32 on bf16x2 pairs; bf16 * bf16 is
    # exact in fp32, so the paired multiply rounds the same product once.
    return gl.inline_asm_elementwise(
        """
        {
        .reg .b32 t, z;
        mov.b32 z, 0;
        cvt.rn.bf16x2.f32 t, $3, $2;
        max.bf16x2 t, t, z;
        mul.rn.bf16x2 t, t, $4;
        shl.b32 $0, t, 16;
        and.b32 $1, t, 0xffff0000;
        }
        """,
        "=r,=r,r,r,r",
        [acc, w],
        dtype=gl.float32,
        is_pure=True,
        pack=2,
    )


@gluon.jit
def _head_sum(s):
    # s: [keys, 64], column 32 * row + 8a + 2q + e holds head 8a + g, g = 2q + e.
    # Reproduces the per-row kernel's reduction (in-thread over a, then
    # butterflies over g bits 2, 1, 0); each size-2 sum is one commutative add.
    x = gl.reshape(s, [BLOCK_K, 2, 2, 2, 4, 2])  # key, row, a1, a0, q, e
    x = gl.permute(x, [0, 1, 2, 4, 5, 3])
    x0, x1 = gl.split(x)  # a0 = 0 / 1
    x0 = gl.permute(x0, [0, 1, 3, 4, 2])
    x1 = gl.permute(x1, [0, 1, 3, 4, 2])
    h0, h2 = gl.split(x0)
    h1, h3 = gl.split(x1)
    partial = ((h0 + h1) + h2) + h3  # [keys, row, q, e]
    even, odd = gl.split(partial)
    even = gl.sum(gl.sum(gl.reshape(even, [BLOCK_K, 2, 2, 2]), axis=2), axis=2)
    odd = gl.sum(gl.sum(gl.reshape(odd, [BLOCK_K, 2, 2, 2]), axis=2), axis=2)
    return even + odd  # [keys, row]


@gluon.jit
def _row_head_sum(s):
    # One row's [keys, 32] heads; same tree as _head_sum.
    x = gl.reshape(s, [BLOCK_K, 2, 2, 4, 2])  # key, a1, a0, q, e
    x = gl.permute(x, [0, 1, 3, 4, 2])
    x0, x1 = gl.split(x)
    x0 = gl.permute(x0, [0, 2, 3, 1])
    x1 = gl.permute(x1, [0, 2, 3, 1])
    h0, h2 = gl.split(x0)
    h1, h3 = gl.split(x1)
    partial = ((h0 + h1) + h2) + h3  # [keys, q, e]
    even, odd = gl.split(partial)
    even = gl.sum(gl.sum(gl.reshape(even, [BLOCK_K, 2, 2]), axis=1), axis=1)
    odd = gl.sum(gl.sum(gl.reshape(odd, [BLOCK_K, 2, 2]), axis=1), axis=1)
    return even + odd


@gluon.jit
def _max_nan(a, b):
    return gl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@gluon.jit
def _tile_slots(
    slots_ptr,
    req,
    tile,
    visible,
    stride_slots,
    RATIO: gl.constexpr,
    key_l: gl.constexpr,
):
    keys = tile * BLOCK_K + gl.arange(0, BLOCK_K, layout=key_l)
    valid = keys < visible
    slot = gl.load(slots_ptr + req * stride_slots + keys * RATIO, mask=valid, other=0)
    return slot.to(gl.int64) // RATIO, valid


@gluon.jit
def _candidate_slots(
    slots_ptr,
    blocks_ptr,
    req,
    tile,
    count,
    stride_slots,
    COMPRESS_RATIO: gl.constexpr,
    CANDIDATE_BLOCK_SIZE: gl.constexpr,
    key_l: gl.constexpr,
):
    # Compact column c holds logical position blocks[c // size] * size + c % size.
    cols = tile * BLOCK_K + gl.arange(0, BLOCK_K, layout=key_l)
    valid = cols < count
    block = gl.load(blocks_ptr + cols // CANDIDATE_BLOCK_SIZE, mask=valid, other=0)
    logical = block.to(gl.int64) * CANDIDATE_BLOCK_SIZE + cols % CANDIDATE_BLOCK_SIZE
    slot = gl.load(
        slots_ptr + req * stride_slots + logical * COMPRESS_RATIO, mask=valid, other=0
    )
    return slot.to(gl.int64) // COMPRESS_RATIO, valid


@gluon.jit
def _tile_payload(table_ptr, slot, valid, page_size, row_stride, L3: gl.constexpr):
    # [keys, 4 scale blocks, 16 bytes] e2m1 payload and [keys, 4] e8m0 scales.
    page_base = (slot // page_size) * row_stride
    off = slot % page_size
    blk = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(2, L3)))
    byte = gl.arange(0, 16, layout=gl.SliceLayout(0, gl.SliceLayout(1, L3)))
    cols = gl.expand_dims(gl.expand_dims(blk * 16, 0), 2) + gl.expand_dims(
        gl.expand_dims(byte, 0), 1
    )
    row = gl.expand_dims(gl.expand_dims(page_base + off * 64, 1), 2)
    payload = gl.load(
        table_ptr + row + cols,
        mask=gl.expand_dims(gl.expand_dims(valid, 1), 2),
        other=0,
    )
    scale_row = gl.expand_dims(page_base + page_size * 64 + off * 4, 1)
    scales = gl.load(
        table_ptr + scale_row + gl.expand_dims(blk, 0),
        mask=gl.expand_dims(valid, 1),
        other=127,
    )
    return payload, scales


@gluon.jit
def _decode_tile(payload, scales):
    # [keys, 128] bf16 in natural element order (2i: low nibble of byte i).
    # e2m1 bits at the fp32 exponent LSBs read as value * 2^-126; the 2^126
    # multiply restores it exactly before the e8m0 scale.
    payload = payload.to(gl.int32)
    scale = gl.expand_dims((scales.to(gl.int32) << 23).to(gl.float32, bitcast=True), 2)
    lo = ((payload & 7) << 22) | ((payload & 8) << 28)
    hi = ((payload & 0x70) << 18) | ((payload & 0x80) << 24)
    lo = lo.to(gl.float32, bitcast=True) * 8.507059173023462e37 * scale
    hi = hi.to(gl.float32, bitcast=True) * 8.507059173023462e37 * scale
    return gl.reshape(gl.join(lo, hi), [BLOCK_K, 128]).to(gl.bfloat16)


@gluon.jit
def _add_i32(a, b):
    return a + b


@gluon.jit
def _field_i32(rec, ar, j: gl.constexpr):
    return gl.sum(gl.where(ar == j, rec, 0), axis=0)


@gluon.jit
def _store_pair_cached(
    acc,
    w,
    lens_ptr,
    out_ptr,
    block_scores_ptr,
    row0,
    rows_left,
    tile,
    L,
    stride_out,
    stride_block_scores,
    WRITE_BLOCK_SCORES: gl.constexpr,
    CANDIDATE_BLOCK_SIZE: gl.constexpr,
):
    OUT_BF16: gl.constexpr = out_ptr.dtype.element_ty == gl.bfloat16
    BLK_BF16: gl.constexpr = block_scores_ptr.dtype.element_ty == gl.bfloat16
    s = _relu_weight(acc, gl.broadcast(gl.expand_dims(w, 0), acc)[0])
    logit_bf16 = _head_sum(s).to(gl.bfloat16)
    LL: gl.constexpr = logit_bf16.type.layout
    keys = tile * BLOCK_K + gl.arange(0, BLOCK_K, layout=gl.SliceLayout(1, LL))
    pair = gl.arange(0, 2, layout=gl.SliceLayout(0, LL))
    live = pair < rows_left
    n_vis = gl.load(lens_ptr + row0 + pair, mask=live, other=0)
    n_vis = gl.minimum(gl.maximum(n_vis, 0), L)
    in_bounds = gl.expand_dims(keys, 1) < gl.expand_dims(n_vis, 0)
    row = gl.expand_dims((row0 + pair).to(gl.int64), 0)
    out_ptrs = out_ptr + row * stride_out + gl.expand_dims(keys, 1)
    out_mask = gl.expand_dims(live, 0) & gl.expand_dims(keys < stride_out, 1)
    if OUT_BF16:
        # Keep logit in bf16 directly (no fp32->bf16 XU-pipe roundtrip).
        neg_inf_bf16 = gl.full([BLOCK_K, 2], float("-inf"), gl.bfloat16, layout=LL)
        logit_bf16 = gl.where(in_bounds, logit_bf16, neg_inf_bf16)
        gl.store(out_ptrs, logit_bf16, mask=out_mask)
        if WRITE_BLOCK_SCORES:
            logit = logit_bf16.to(gl.float32)
    else:
        logit = gl.where(in_bounds, logit_bf16.to(gl.float32), float("-inf"))
        gl.store(out_ptrs, logit, mask=out_mask)
    if WRITE_BLOCK_SCORES:
        blocks_per_tile: gl.constexpr = BLOCK_K // CANDIDATE_BLOCK_SIZE
        maxima = gl.reduce(
            gl.reshape(logit, [blocks_per_tile, CANDIDATE_BLOCK_SIZE, 2]), 1, _max_nan
        )
        BL: gl.constexpr = maxima.type.layout
        blocks = tile * blocks_per_tile + gl.arange(
            0, blocks_per_tile, layout=gl.SliceLayout(1, BL)
        )
        pair_b = gl.arange(0, 2, layout=gl.SliceLayout(0, BL))
        n_vis_b = gl.convert_layout(n_vis, gl.SliceLayout(0, BL))
        last = gl.expand_dims((n_vis_b - 1) // CANDIDATE_BLOCK_SIZE, 0)
        maxima = gl.where(
            gl.expand_dims(n_vis_b > 0, 0) & (gl.expand_dims(blocks, 1) == last),
            float("inf"),
            maxima,
        )
        blk_ptrs = (
            block_scores_ptr
            + gl.expand_dims((row0 + pair_b).to(gl.int64), 0) * stride_block_scores
            + gl.expand_dims(blocks, 1)
        )
        blk_mask = gl.expand_dims(pair_b < rows_left, 0) & gl.expand_dims(
            blocks < stride_block_scores, 1
        )
        if BLK_BF16:
            # Every element of maxima is already an exact bf16 value (or +/-inf)
            # widened to fp32 (low 16 bits are zero); shift avoids XU cvt.rn.bf16.
            maxima_bf16 = (
                (maxima.to(gl.uint32, bitcast=True) >> 16)
                .to(gl.uint16)
                .to(gl.bfloat16, bitcast=True)
            )
            gl.store(blk_ptrs, maxima_bf16, mask=blk_mask)
        else:
            gl.store(blk_ptrs, maxima, mask=blk_mask)


@gluon.jit
def _store_pair(
    acc,
    w_ptr,
    lens_ptr,
    out_ptr,
    block_scores_ptr,
    row0,
    rows_left,
    tile,
    L,
    stride_wb,
    stride_out,
    stride_block_scores,
    WRITE_BLOCK_SCORES: gl.constexpr,
    CANDIDATE_BLOCK_SIZE: gl.constexpr,
):
    cols = gl.arange(0, 64, layout=gl.SliceLayout(0, acc.type.layout))
    w = gl.load(
        w_ptr + (row0 + cols // 32) * stride_wb + cols % 32,
        mask=cols // 32 < rows_left,
        other=0.0,
    )
    _store_pair_cached(
        acc,
        w,
        lens_ptr,
        out_ptr,
        block_scores_ptr,
        row0,
        rows_left,
        tile,
        L,
        stride_out,
        stride_block_scores,
        WRITE_BLOCK_SCORES,
        CANDIDATE_BLOCK_SIZE,
    )


@gluon.jit
def _score_tile(
    k_tile,
    q_smem,
    acc_a,
    acc_b,
    w_ptr,
    lens_ptr,
    out_ptr,
    block_scores_ptr,
    first,
    num_rows,
    tile,
    L,
    stride_wb,
    stride_out,
    stride_block_scores,
    NUM_PAIRS: gl.constexpr,
    WRITE_BLOCK_SCORES: gl.constexpr,
    CANDIDATE_BLOCK_SIZE: gl.constexpr,
):
    # Row pair p + 1 multiplies while pair p runs its epilogue. acc_a / acc_b
    # are recycled registers (use_acc=False): no non-wgmma write to an
    # accumulator while another wgmma is in flight.
    acc_a = warpgroup_mma(
        k_tile, q_smem.index(0).permute((1, 0)), acc_a, use_acc=False, is_async=True
    )
    for p in gl.static_range(NUM_PAIRS):
        if p + 1 < NUM_PAIRS:
            acc_b = warpgroup_mma(
                k_tile,
                q_smem.index(p + 1).permute((1, 0)),
                acc_b,
                use_acc=False,
                is_async=True,
            )
            acc_a = warpgroup_mma_wait(1, deps=[acc_a])
        else:
            acc_a = warpgroup_mma_wait(0, deps=[acc_a])
        if 2 * p < num_rows:
            _store_pair(
                acc_a,
                w_ptr,
                lens_ptr,
                out_ptr,
                block_scores_ptr,
                first + 2 * p,
                num_rows - 2 * p,
                tile,
                L,
                stride_wb,
                stride_out,
                stride_block_scores,
                WRITE_BLOCK_SCORES,
                CANDIDATE_BLOCK_SIZE,
            )
        if p + 1 < NUM_PAIRS:
            acc_a, acc_b = acc_b, acc_a
    return acc_a, acc_b


@gluon.jit
def _grouped_wgmma_kernel(
    q_desc,  # [B * HEADS, 128] bf16, blocks of two rows
    w_ptr,  # [B, HEADS] bf16
    slots_ptr,  # [num_reqs, context] request-to-token table
    req_ptr,  # [B] request IDs
    lens_ptr,  # [B] int64 visible compressed positions per row
    table_ptr,
    out_ptr,
    block_scores_ptr,
    B,
    L,
    page_size,
    row_stride,
    stride_wb,
    stride_slots,
    stride_out,
    stride_block_scores,
    COMPRESS_RATIO: gl.constexpr,
    GROUP: gl.constexpr,
    NUM_PAIRS: gl.constexpr,
    WRITE_BLOCK_SCORES: gl.constexpr,
    CANDIDATE_BLOCK_SIZE: gl.constexpr,
):
    # Scores groups of GROUP rows that hold one request; groups mixing requests
    # are left to the Triton grouped kernel in sm90_fp4_indexer (SKIP_UNIFORM).
    mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16]
    )
    L3: gl.constexpr = gl.BlockedLayout([1, 1, 16], [8, 4, 1], [4, 1, 1], [2, 1, 0])
    key_l: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, L3))
    group_l: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    k_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        [BLOCK_K, 128], gl.bfloat16
    )

    q_smem = gl.allocate_shared_memory(gl.bfloat16, [NUM_PAIRS, 64, 128], q_desc.layout)
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [BLOCK_K, 128], k_layout)
    bar = mbarrier.allocate_mbarrier()

    first = gl.program_id(0) * GROUP
    lane = gl.program_id(1)
    stride = gl.num_programs(1)
    offs_g = gl.arange(0, 8, layout=group_l)
    in_group = (offs_g < GROUP) & (first + offs_g < B)
    group_req = gl.load(req_ptr + first + offs_g, mask=in_group, other=-1)
    req = gl.load(req_ptr + first)
    mixed = gl.max(gl.where(in_group & (group_req != req), 1, 0), axis=0)
    num_rows = gl.minimum(B - first, GROUP)
    visible = gl.load(lens_ptr + first + offs_g, mask=in_group, other=0)
    visible = gl.max(gl.minimum(gl.maximum(visible, 0), L), axis=0).to(gl.int32)
    # Groups mixing requests score no tiles here (see SKIP_UNIFORM).
    visible = gl.where(mixed == 0, visible, 0)
    num_tiles = gl.cdiv(visible, BLOCK_K)
    # CTA-uniform: a lane past the group's live tiles writes nothing (the
    # prefix-only contract leaves the tail unset), so it skips the query TMA.
    if lane >= num_tiles:
        return
    req = req.to(gl.int64)

    mbarrier.init(bar, count=1)
    mbarrier.expect(bar, NUM_PAIRS * 64 * 128 * 2)
    for p in gl.static_range(NUM_PAIRS):
        tma.async_load(
            q_desc, [(first + 2 * p) * 32, 0], bar, q_smem.index(p)
        )
    mbarrier.wait(bar, 0)
    mbarrier.invalidate(bar)

    acc_a = gl.zeros([BLOCK_K, 64], gl.float32, layout=mma_layout)
    acc_b = gl.zeros([BLOCK_K, 64], gl.float32, layout=mma_layout)
    # Two-deep prefetch: the payload of the next tile, the slots after it.
    slot, valid = _tile_slots(
        slots_ptr, req, lane, visible, stride_slots, COMPRESS_RATIO, key_l
    )
    payload, scales = _tile_payload(table_ptr, slot, valid, page_size, row_stride, L3)
    slot, valid = _tile_slots(
        slots_ptr, req, lane + stride, visible, stride_slots, COMPRESS_RATIO, key_l
    )
    for tile in range(lane, num_tiles, stride):
        k_tile = _decode_tile(payload, scales)
        payload, scales = _tile_payload(
            table_ptr, slot, valid, page_size, row_stride, L3
        )
        slot, valid = _tile_slots(
            slots_ptr,
            req,
            tile + 2 * stride,
            visible,
            stride_slots,
            COMPRESS_RATIO,
            key_l,
        )
        gl.barrier()  # the previous tile's wgmmas have retired
        k_smem.store(k_tile)
        fence_async_shared()
        gl.barrier()
        acc_a, acc_b = _score_tile(
            k_smem,
            q_smem,
            acc_a,
            acc_b,
            w_ptr,
            lens_ptr,
            out_ptr,
            block_scores_ptr,
            first,
            num_rows,
            tile,
            L,
            stride_wb,
            stride_out,
            stride_block_scores,
            NUM_PAIRS,
            WRITE_BLOCK_SCORES,
            CANDIDATE_BLOCK_SIZE,
        )


@gluon.jit
def _score_tile_cached(
    k_tile,
    q_smem,
    w_smem,
    acc_a,
    acc_b,
    lens_ptr,
    out_ptr,
    block_scores_ptr,
    first,
    num_rows,
    tile,
    L,
    stride_out,
    stride_block_scores,
    NUM_PAIRS: gl.constexpr,
    WRITE_BLOCK_SCORES: gl.constexpr,
    CANDIDATE_BLOCK_SIZE: gl.constexpr,
):
    acc_a = warpgroup_mma(
        k_tile, q_smem.index(0).permute((1, 0)), acc_a, use_acc=False, is_async=True
    )
    for p in gl.static_range(NUM_PAIRS):
        if p + 1 < NUM_PAIRS:
            acc_b = warpgroup_mma(
                k_tile,
                q_smem.index(p + 1).permute((1, 0)),
                acc_b,
                use_acc=False,
                is_async=True,
            )
            acc_a = warpgroup_mma_wait(1, deps=[acc_a])
        else:
            acc_a = warpgroup_mma_wait(0, deps=[acc_a])
        if 2 * p < num_rows:
            w = w_smem.index(p).load(gl.SliceLayout(0, acc_a.type.layout))
            _store_pair_cached(
                acc_a,
                w,
                lens_ptr,
                out_ptr,
                block_scores_ptr,
                first + 2 * p,
                num_rows - 2 * p,
                tile,
                L,
                stride_out,
                stride_block_scores,
                WRITE_BLOCK_SCORES,
                CANDIDATE_BLOCK_SIZE,
            )
        if p + 1 < NUM_PAIRS:
            acc_a, acc_b = acc_b, acc_a
    return acc_a, acc_b


@gluon.jit
def _lookup_vis_group(
    u, groups, rec_tab, ar_rec, rec_l: gl.constexpr, RAGGED: gl.constexpr
):
    """Rightmost start <= u. For a live tile this skips all empty groups."""
    lo_i = 0
    hi_i = groups
    while hi_i - lo_i > 1:
        mid = (lo_i + hi_i) // 2
        mid_rec = rec_tab.index(mid).load(rec_l)
        mid_lo = _field_i32(mid_rec, ar_rec, 0)
        right = mid_lo <= u
        lo_i = gl.where(right, mid, lo_i)
        hi_i = gl.where(right, hi_i, mid)
    rec = rec_tab.index(lo_i).load(rec_l)
    g_lo = _field_i32(rec, ar_rec, 0)
    g_hi = _field_i32(rec, ar_rec, 1)
    g_vis = _field_i32(rec, ar_rec, 2)
    if RAGGED:
        group = _field_i32(rec, ar_rec, 3)
    else:
        group = lo_i
    return group, g_lo, g_hi, g_vis


@gluon.jit
def _group_rows(group, B, GROUP: gl.constexpr, RAGGED: gl.constexpr):
    if RAGGED:
        return group >> 4, group & 15
    else:
        first = group * GROUP
        return first, gl.minimum(B - first, GROUP)


@gluon.jit
def _resolve_prefetch_tile(
    u,
    v_end,
    groups,
    rec_tab,
    req_ptr,
    pf_g,
    pf_lo,
    pf_hi,
    pf_vis,
    pf_req,
    GROUP: gl.constexpr,
    ar_rec,
    rec_l: gl.constexpr,
    RAGGED: gl.constexpr,
):
    if (u < v_end) & (u >= pf_hi):
        pf_g, pf_lo, pf_hi, pf_vis = _lookup_vis_group(
            u, groups, rec_tab, ar_rec, rec_l, RAGGED
        )
        if RAGGED:
            pf_first = pf_g >> 4
        else:
            pf_first = pf_g * GROUP
        pf_req = gl.load(req_ptr + pf_first).to(gl.int64)
    u_tile = gl.where(u < v_end, u - pf_lo, 0)
    u_vis = gl.where(u < v_end, pf_vis, 0)
    return pf_g, pf_lo, pf_hi, pf_vis, pf_req, u_tile, u_vis


@gluon.jit
def _load_group_qw(
    q_desc,
    q_bar,
    q_smem,
    w_ptr,
    w_smem,
    first,
    num_rows,
    stride_wb,
    q_phase,
    cols_w,
    NUM_PAIRS: gl.constexpr,
    LIVE_PAIRS: gl.constexpr = False,
):
    # The group lookup only returns groups with visible work (num_rows >= 1).
    # Specialize the byte count and copy list together for each live pair count.
    for issued_pairs in gl.static_range(1 if LIVE_PAIRS else NUM_PAIRS, NUM_PAIRS + 1):
        if not LIVE_PAIRS or gl.cdiv(num_rows, 2) == issued_pairs:
            for p in gl.static_range(issued_pairs):
                row0_p = first + 2 * p
                rows_left_p = num_rows - 2 * p
                w_p = gl.load(
                    w_ptr + (row0_p + cols_w // 32) * stride_wb + cols_w % 32,
                    mask=(2 * p < num_rows) & (cols_w // 32 < rows_left_p),
                    other=0.0,
                )
                w_smem.index(p).store(w_p)
            mbarrier.expect(q_bar, issued_pairs * 64 * 128 * 2)
            # TMA coordinates are nonnegative multiples of 32 in the [B*32, 128]
            # descriptor. Final pairs can extend past B; their OOB lanes are unused.
            for p in gl.static_range(issued_pairs):
                tma.async_load(
                    q_desc, [(first + 2 * p) * 32, 0], q_bar, q_smem.index(p)
                )
    mbarrier.wait(q_bar, q_phase)
    return q_phase ^ 1


@gluon.jit(do_not_specialize=["B", "L", "groups"])
def _balanced_grouped_wgmma_kernel(
    q_desc,  # [B * HEADS, 128] bf16, blocks of two rows
    w_ptr,  # [B, HEADS] bf16
    slots_ptr,  # [num_reqs, context] request-to-token table
    req_ptr,  # [B] request IDs
    lens_ptr,  # [B] int64 visible compressed positions per row
    starts_ptr,
    group_lens_ptr,
    table_ptr,
    out_ptr,
    block_scores_ptr,
    B,
    L,
    groups,
    page_size,
    row_stride,
    stride_wb,
    stride_slots,
    stride_out,
    stride_block_scores,
    COMPRESS_RATIO: gl.constexpr,
    GROUP: gl.constexpr,
    NUM_PAIRS: gl.constexpr,
    WRITE_BLOCK_SCORES: gl.constexpr,
    CANDIDATE_BLOCK_SIZE: gl.constexpr,
    MAX_GROUPS: gl.constexpr,
    RAGGED: gl.constexpr,
    LIVE_PAIRS: gl.constexpr,
):
    # Persistent work-balanced grouped WGMMA kernel: all 128 threads scan
    # the groups and partition total visible 64-key tiles
    # evenly across all resident CTAs (3 CTAs/SM * 78 SMs = 234 CTAs on H20),
    # binary-search SMEM prefix_tiles[0..groups] on group transitions, and reload
    # q_smem + w_smem only when g != cur_g.
    mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16]
    )
    L3: gl.constexpr = gl.BlockedLayout([1, 1, 16], [8, 4, 1], [4, 1, 1], [2, 1, 0])
    key_l: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, L3))
    grp2_l: gl.constexpr = gl.BlockedLayout([1, 8], [32, 1], [4, 1], [1, 0])
    grp1_l: gl.constexpr = gl.SliceLayout(1, grp2_l)
    rec_l: gl.constexpr = gl.BlockedLayout([4], [32], [4], [0])
    k_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        [BLOCK_K, 128], gl.bfloat16
    )

    q_smem = gl.allocate_shared_memory(gl.bfloat16, [NUM_PAIRS, 64, 128], q_desc.layout)
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [BLOCK_K, 128], k_layout)
    w_smem = gl.allocate_shared_memory(
        gl.bfloat16, [NUM_PAIRS, 64], gl.SwizzledSharedLayout(1, 1, 1, order=[0])
    )
    meta_smem = gl.allocate_shared_memory(
        gl.int32, [MAX_GROUPS, 4], gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])
    )
    q_bar = mbarrier.allocate_mbarrier()

    g_idx = gl.arange(0, MAX_GROUPS, layout=grp1_l)
    r_idx = gl.arange(0, 8, layout=gl.SliceLayout(0, grp2_l))
    if RAGGED:
        first_g = gl.load(starts_ptr + g_idx)
        len_g = gl.load(group_lens_ptr + g_idx)
        row_idx = first_g[:, None] + r_idx[None, :]
        in_group = r_idx[None, :] < len_g[:, None]
    else:
        first_g = g_idx * GROUP
        row_idx = first_g[:, None] + r_idx[None, :]
        valid_g = (g_idx < groups) & (first_g < B)
        in_group = valid_g[:, None] & (r_idx[None, :] < GROUP) & (row_idx < B)
        group_req = gl.load(req_ptr + row_idx, mask=in_group, other=-1)
        req0 = gl.load(req_ptr + first_g, mask=valid_g, other=-1)
        mixed = gl.max(gl.where(in_group & (group_req != req0[:, None]), 1, 0), axis=1)
    vis_rows = gl.load(lens_ptr + row_idx, mask=in_group, other=0)
    vis_g = gl.max(gl.minimum(gl.maximum(vis_rows, 0), L), axis=1).to(gl.int32)
    if not RAGGED:
        vis_g = gl.where(valid_g & (mixed == 0), vis_g, 0)
    tiles_g = gl.cdiv(vis_g, BLOCK_K)
    scan_l: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    incl_g = gl.convert_layout(
        gl.associative_scan(gl.convert_layout(tiles_g, scan_l), 0, _add_i32),
        grp1_l,
    )
    excl_g = incl_g - tiles_g
    total_vis_tiles = gl.sum(tiles_g, axis=0)

    pid = gl.program_id(0)
    num_ctas = gl.num_programs(0)
    v0 = (pid.to(gl.int64) * total_vis_tiles // num_ctas).to(gl.int32)
    v1 = ((pid.to(gl.int64) + 1) * total_vis_tiles // num_ctas).to(gl.int32)
    if v0 >= v1:
        return

    if RAGGED:
        # GROUP <= 8, leaving the low four bits for the live row count.
        row_info = (first_g << 4) | len_g
    else:
        row_info = tiles_g * 0
    rec_init = gl.reshape(
        gl.join(gl.join(excl_g, vis_g), gl.join(incl_g, row_info)),
        [MAX_GROUPS, 4],
    )
    meta_smem.store(rec_init)
    mbarrier.init(q_bar, count=1)
    gl.barrier()
    rec_tab = meta_smem.reinterpret(
        gl.int32, [MAX_GROUPS, 4], gl.SwizzledSharedLayout(1, 1, 1, order=[0])
    )
    ar_rec = gl.arange(0, 4, layout=rec_l)

    pf_g = 0
    pf_lo = 0
    pf_hi = 0
    pf_vis = 0
    pf_req = pid.to(gl.int64) * 0
    pf_g, pf_lo, pf_hi, pf_vis, pf_req, u_tile, u_vis = _resolve_prefetch_tile(
        v0,
        v1,
        groups,
        rec_tab,
        req_ptr,
        pf_g,
        pf_lo,
        pf_hi,
        pf_vis,
        pf_req,
        GROUP,
        ar_rec,
        rec_l,
        RAGGED,
    )
    cur_g = pf_g
    cur_lo = pf_lo
    cur_hi = pf_hi
    slot, valid = _tile_slots(
        slots_ptr, pf_req, u_tile, u_vis, stride_slots, COMPRESS_RATIO, key_l
    )
    payload, scales = _tile_payload(table_ptr, slot, valid, page_size, row_stride, L3)
    pf_g, pf_lo, pf_hi, pf_vis, pf_req, u_tile, u_vis = _resolve_prefetch_tile(
        v0 + 1,
        v1,
        groups,
        rec_tab,
        req_ptr,
        pf_g,
        pf_lo,
        pf_hi,
        pf_vis,
        pf_req,
        GROUP,
        ar_rec,
        rec_l,
        RAGGED,
    )
    slot, valid = _tile_slots(
        slots_ptr, pf_req, u_tile, u_vis, stride_slots, COMPRESS_RATIO, key_l
    )

    cols_w = gl.arange(0, 64, layout=gl.SliceLayout(0, mma_layout))
    first, num_rows = _group_rows(cur_g, B, GROUP, RAGGED)
    q_phase = _load_group_qw(
        q_desc,
        q_bar,
        q_smem,
        w_ptr,
        w_smem,
        first,
        num_rows,
        stride_wb,
        0,
        cols_w,
        NUM_PAIRS,
        LIVE_PAIRS,
    )

    acc_a = gl.zeros([BLOCK_K, 64], gl.float32, layout=mma_layout)
    acc_b = gl.zeros([BLOCK_K, 64], gl.float32, layout=mma_layout)
    for v in range(v0, v1):
        if v >= cur_hi:
            gl.barrier()  # previous group's wgmmas and w_smem reads have retired
            cur_g, cur_lo, cur_hi, _ = _lookup_vis_group(
                v, groups, rec_tab, ar_rec, rec_l, RAGGED
            )
            first, num_rows = _group_rows(cur_g, B, GROUP, RAGGED)
            q_phase = _load_group_qw(
                q_desc,
                q_bar,
                q_smem,
                w_ptr,
                w_smem,
                first,
                num_rows,
                stride_wb,
                q_phase,
                cols_w,
                NUM_PAIRS,
                LIVE_PAIRS,
            )

        k_tile = _decode_tile(payload, scales)
        payload, scales = _tile_payload(
            table_ptr, slot, valid, page_size, row_stride, L3
        )
        pf_g, pf_lo, pf_hi, pf_vis, pf_req, u_tile, u_vis = _resolve_prefetch_tile(
            v + 2,
            v1,
            groups,
            rec_tab,
            req_ptr,
            pf_g,
            pf_lo,
            pf_hi,
            pf_vis,
            pf_req,
            GROUP,
            ar_rec,
            rec_l,
            RAGGED,
        )
        slot, valid = _tile_slots(
            slots_ptr, pf_req, u_tile, u_vis, stride_slots, COMPRESS_RATIO, key_l
        )
        # Both barriers around k_smem.store are REQUIRED on Hopper single-buffered
        # SMEM: (1) WAR before store because L3 writes rows across different warps
        # than NVMMADistributedLayout reads and wgmma.wait_group 0 != bar.sync;
        # (2) RAW after fence_async_shared() (per-thread proxy fence) before
        # cross-warp async warpgroup_mma and generic w_smem.load.
        gl.barrier()  # previous tile's wgmmas retired (cross-warp WAR on k_smem)
        k_smem.store(k_tile)
        fence_async_shared()
        gl.barrier()  # k_smem + w_smem writes visible across warps (RAW)
        for issued_pairs in gl.static_range(
            1 if LIVE_PAIRS else NUM_PAIRS, NUM_PAIRS + 1
        ):
            if not LIVE_PAIRS or gl.cdiv(num_rows, 2) == issued_pairs:
                acc_a, acc_b = _score_tile_cached(
                    k_smem,
                    q_smem,
                    w_smem,
                    acc_a,
                    acc_b,
                    lens_ptr,
                    out_ptr,
                    block_scores_ptr,
                    first,
                    num_rows,
                    v - cur_lo,
                    L,
                    stride_out,
                    stride_block_scores,
                    issued_pairs,
                    WRITE_BLOCK_SCORES,
                    CANDIDATE_BLOCK_SIZE,
                )
    gl.barrier()
    mbarrier.invalidate(q_bar)


def fp4_index_logits_grouped_wgmma(
    q: torch.Tensor,
    weights: torch.Tensor,
    slots: torch.Tensor,
    req_indices: torch.Tensor,
    lens: torch.Tensor,
    table: torch.Tensor,
    page_size: int,
    out: torch.Tensor,
    block_scores: torch.Tensor,
    *,
    compress_ratio: int,
    rows_per_group: int,
    write_block_scores: bool,
    candidate_block_size: int,
    ragged_groups: bool = False,
) -> None:
    """Prefix-only logits (and block maxima) for groups that hold one request.

    out / block_scores follow ``fp4_index_logits_decode``'s prefix contract.
    With fixed groups the caller scores groups mixing requests. Ragged groups
    cover every row by splitting at changes in request ID.
    """
    B = q.shape[0]
    L = out.shape[1]
    if B == 0 or L == 0:
        return
    q_layout = gl.NVMMASharedLayout.get_default_for([64, 128], gl.bfloat16)
    q_desc = TensorDescriptor.from_tensor(q.view(B * HEADS, 128), [64, 128], q_layout)
    groups = B if ragged_groups else triton.cdiv(B, rows_per_group)
    max_groups = triton.next_power_of_2(B) if ragged_groups else _MAX_BALANCED_GROUPS
    num_pairs = triton.cdiv(rows_per_group, 2)
    tiles_per_group = triton.cdiv(L, 64)
    balanced = (
        _balanced_wgmma_enabled()
        and groups <= (MAX_RAGGED_GROUPS if ragged_groups else _MAX_BALANCED_GROUPS)
        and (not write_block_scores or BLOCK_K % candidate_block_size == 0)
    )
    if ragged_groups and not balanced:
        raise ValueError("Ragged groups require the balanced WGMMA kernel")
    if balanced:
        starts, group_lens = (
            _plan_ragged_groups(req_indices, rows_per_group)
            if ragged_groups
            else (None, None)
        )
        ctas_per_sm = 2 if num_pairs >= 4 else _BALANCED_CTAS_PER_SM
        max_ctas = _balanced_grid_cap(q.device, ctas_per_sm)
        num_ctas = max(1, min(max_ctas, groups * tiles_per_group))
        _balanced_grouped_wgmma_kernel[(num_ctas,)](
            q_desc,
            weights,
            slots,
            req_indices,
            lens,
            starts,
            group_lens,
            table,
            out,
            block_scores,
            B,
            L,
            groups,
            page_size,
            table.stride(0),
            weights.stride(0),
            slots.stride(0),
            out.stride(0),
            block_scores.stride(0),
            COMPRESS_RATIO=compress_ratio,
            GROUP=rows_per_group,
            NUM_PAIRS=num_pairs,
            WRITE_BLOCK_SCORES=write_block_scores,
            CANDIDATE_BLOCK_SIZE=candidate_block_size,
            MAX_GROUPS=max_groups,
            RAGGED=ragged_groups,
            LIVE_PAIRS=envs.SGLANG_OPT_DSV41_INDEXER_H20_LIVE_PAIRS.get(),
            num_warps=4,
            maxnreg=_MAX_REGS,
        )
        return

    lanes = min(tiles_per_group, triton.cdiv(_GRID_CTAS, groups))
    _grouped_wgmma_kernel[(groups, lanes)](
        q_desc,
        weights,
        slots,
        req_indices,
        lens,
        table,
        out,
        block_scores,
        B,
        L,
        page_size,
        table.stride(0),
        weights.stride(0),
        slots.stride(0),
        out.stride(0),
        block_scores.stride(0),
        COMPRESS_RATIO=compress_ratio,
        GROUP=rows_per_group,
        NUM_PAIRS=num_pairs,
        WRITE_BLOCK_SCORES=write_block_scores,
        CANDIDATE_BLOCK_SIZE=candidate_block_size,
        num_warps=4,
        maxnreg=_MAX_REGS,
    )


@gluon.jit
def _candidate_wgmma_kernel(
    q_desc,  # [B * HEADS, 128] bf16, blocks of one row
    w_ptr,  # [B, HEADS] bf16
    slots_ptr,  # [num_reqs, context] request-to-token table
    req_ptr,  # [B] request IDs
    blocks_ptr,  # [B, K] sorted logical candidate blocks
    counts_ptr,  # [B] int64 valid compact columns per row
    table_ptr,
    out_ptr,  # [B, K * block size] fp32 compact logits
    L,
    page_size,
    row_stride,
    stride_wb,
    stride_slots,
    stride_blocks,
    stride_out,
    COMPRESS_RATIO: gl.constexpr,
    CANDIDATE_BLOCK_SIZE: gl.constexpr,
):
    # One row per program: its candidates are its own, so K tiles are not
    # shared; wgmma (N = 32 heads) replaces the per-row register MMA.
    mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 32, 16]
    )
    L3: gl.constexpr = gl.BlockedLayout([1, 1, 16], [8, 4, 1], [4, 1, 1], [2, 1, 0])
    key_l: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, L3))
    k_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        [BLOCK_K, 128], gl.bfloat16
    )
    q_smem = gl.allocate_shared_memory(gl.bfloat16, [32, 128], q_desc.layout)
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [BLOCK_K, 128], k_layout)
    bar = mbarrier.allocate_mbarrier()

    row = gl.program_id(0)
    lane = gl.program_id(1)
    stride = gl.num_programs(1)
    count = gl.load(counts_ptr + row)
    count = gl.minimum(gl.maximum(count, 0), L).to(gl.int32)
    num_tiles = gl.cdiv(count, BLOCK_K)
    # CTA-uniform: a lane past the row's live tiles writes nothing.
    if lane >= num_tiles:
        return
    req = gl.load(req_ptr + row).to(gl.int64)
    blocks_row = blocks_ptr + row.to(gl.int64) * stride_blocks
    mbarrier.init(bar, count=1)
    mbarrier.expect(bar, 32 * 128 * 2)
    tma.async_load(q_desc, [row * 32, 0], bar, q_smem)
    mbarrier.wait(bar, 0)
    mbarrier.invalidate(bar)

    cols = gl.arange(0, 32, layout=gl.SliceLayout(0, mma_layout))
    w = gl.load(w_ptr + row * stride_wb + cols)
    acc = gl.zeros([BLOCK_K, 32], gl.float32, layout=mma_layout)
    w = gl.broadcast(gl.expand_dims(w, 0), acc)[0]
    slot, valid = _candidate_slots(
        slots_ptr,
        blocks_row,
        req,
        lane,
        count,
        stride_slots,
        COMPRESS_RATIO,
        CANDIDATE_BLOCK_SIZE,
        key_l,
    )
    payload, scales = _tile_payload(table_ptr, slot, valid, page_size, row_stride, L3)
    slot, valid = _candidate_slots(
        slots_ptr,
        blocks_row,
        req,
        lane + stride,
        count,
        stride_slots,
        COMPRESS_RATIO,
        CANDIDATE_BLOCK_SIZE,
        key_l,
    )
    for tile in range(lane, num_tiles, stride):
        k_tile = _decode_tile(payload, scales)
        payload, scales = _tile_payload(
            table_ptr, slot, valid, page_size, row_stride, L3
        )
        slot, valid = _candidate_slots(
            slots_ptr,
            blocks_row,
            req,
            tile + 2 * stride,
            count,
            stride_slots,
            COMPRESS_RATIO,
            CANDIDATE_BLOCK_SIZE,
            key_l,
        )
        gl.barrier()  # the previous tile's wgmma has retired
        k_smem.store(k_tile)
        fence_async_shared()
        gl.barrier()
        OUT_BF16: gl.constexpr = out_ptr.dtype.element_ty == gl.bfloat16
        acc = warpgroup_mma(k_smem, q_smem.permute((1, 0)), acc, use_acc=False)
        logit_bf16 = _row_head_sum(_relu_weight(acc, w)).to(gl.bfloat16)
        LL: gl.constexpr = logit_bf16.type.layout
        keys = tile * BLOCK_K + gl.arange(0, BLOCK_K, layout=LL)
        out_ptrs = out_ptr + row.to(gl.int64) * stride_out + keys
        if OUT_BF16:
            neg_inf_bf16 = gl.full([BLOCK_K], float("-inf"), gl.bfloat16, layout=LL)
            gl.store(
                out_ptrs,
                gl.where(keys < count, logit_bf16, neg_inf_bf16),
                mask=keys < stride_out,
            )
        else:
            logit = gl.where(keys < count, logit_bf16.to(gl.float32), float("-inf"))
            gl.store(out_ptrs, logit, mask=keys < stride_out)


@gluon.jit
def _candidate_wgmma_dbuf_kernel(
    q_desc,  # [B * HEADS, 128] bf16, blocks of one row
    w_ptr,  # [B, HEADS] bf16
    slots_ptr,  # [num_reqs, context] request-to-token table
    req_ptr,  # [B] request IDs
    blocks_ptr,  # [B, K] sorted logical candidate blocks
    counts_ptr,  # [B] int64 valid compact columns per row
    table_ptr,
    out_ptr,  # [B, K * block size] fp32 compact logits
    L,
    page_size,
    row_stride,
    stride_wb,
    stride_slots,
    stride_blocks,
    stride_out,
    COMPRESS_RATIO: gl.constexpr,
    CANDIDATE_BLOCK_SIZE: gl.constexpr,
):
    # Two-stage software-pipelined candidate scorer: double-buffered k_smem
    # ([2, BLOCK_K, 128] = 32 KiB + 8 KiB q_smem = 40 KiB/CTA) cuts gl.barrier()
    # from two to one per 64-key tile and overlaps tile t+1's FP4 decode, smem
    # store, and 2-deep prefetch with tile t's async warpgroup_mma.
    mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 32, 16]
    )
    L3: gl.constexpr = gl.BlockedLayout([1, 1, 16], [8, 4, 1], [4, 1, 1], [2, 1, 0])
    key_l: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, L3))
    k_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        [BLOCK_K, 128], gl.bfloat16
    )
    q_smem = gl.allocate_shared_memory(gl.bfloat16, [32, 128], q_desc.layout)
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BLOCK_K, 128], k_layout)
    bar = mbarrier.allocate_mbarrier()

    row = gl.program_id(0)
    lane = gl.program_id(1)
    stride = gl.num_programs(1)
    count = gl.load(counts_ptr + row)
    count = gl.minimum(gl.maximum(count, 0), L).to(gl.int32)
    num_tiles = gl.cdiv(count, BLOCK_K)
    # CTA-uniform: a lane past the row's live tiles writes nothing.
    if lane >= num_tiles:
        return
    req = gl.load(req_ptr + row).to(gl.int64)
    blocks_row = blocks_ptr + row.to(gl.int64) * stride_blocks
    mbarrier.init(bar, count=1)
    mbarrier.expect(bar, 32 * 128 * 2)
    tma.async_load(q_desc, [row * 32, 0], bar, q_smem)
    mbarrier.wait(bar, 0)
    mbarrier.invalidate(bar)

    cols = gl.arange(0, 32, layout=gl.SliceLayout(0, mma_layout))
    w = gl.load(w_ptr + row * stride_wb + cols)
    acc = gl.zeros([BLOCK_K, 32], gl.float32, layout=mma_layout)
    w = gl.broadcast(gl.expand_dims(w, 0), acc)[0]

    n_iter = (num_tiles - 1 - lane) // stride
    last_tile = lane + n_iter * stride

    # Prologue: decode and stage tile 0 into k_smem[0]; when this lane owns
    # multiple tiles, prime the 2-deep prefetch (payload for tile 1, slots for
    # tile 2). Single-tile lanes skip extra prefetches completely.
    slot, valid = _candidate_slots(
        slots_ptr,
        blocks_row,
        req,
        lane,
        count,
        stride_slots,
        COMPRESS_RATIO,
        CANDIDATE_BLOCK_SIZE,
        key_l,
    )
    payload, scales = _tile_payload(table_ptr, slot, valid, page_size, row_stride, L3)
    if n_iter > 0:
        slot, valid = _candidate_slots(
            slots_ptr,
            blocks_row,
            req,
            lane + stride,
            count,
            stride_slots,
            COMPRESS_RATIO,
            CANDIDATE_BLOCK_SIZE,
            key_l,
        )
    k_tile = _decode_tile(payload, scales)
    k_smem.index(0).store(k_tile)
    fence_async_shared()
    if n_iter > 0:
        payload, scales = _tile_payload(
            table_ptr, slot, valid, page_size, row_stride, L3
        )
        slot, valid = _candidate_slots(
            slots_ptr,
            blocks_row,
            req,
            lane + 2 * stride,
            count,
            stride_slots,
            COMPRESS_RATIO,
            CANDIDATE_BLOCK_SIZE,
            key_l,
        )

    buf = 0
    for tile in range(lane, last_tile, stride):
        # Single CTA-wide barrier per tile satisfies both Hopper SMEM hazards:
        # (1) RAW on k_smem[buf] (written + fenced before this barrier);
        # (2) WAR on k_smem[1 - buf] (all warps retired warpgroup_mma_wait(0)
        #     on k_smem[1 - buf] in the prior iteration before this barrier).
        gl.barrier()
        acc = warpgroup_mma(
            k_smem.index(buf),
            q_smem.permute((1, 0)),
            acc,
            use_acc=False,
            is_async=True,
        )
        next_k = _decode_tile(payload, scales)
        k_smem.index(1 - buf).store(next_k)
        fence_async_shared()
        payload, scales = _tile_payload(
            table_ptr, slot, valid, page_size, row_stride, L3
        )
        slot, valid = _candidate_slots(
            slots_ptr,
            blocks_row,
            req,
            tile + 3 * stride,
            count,
            stride_slots,
            COMPRESS_RATIO,
            CANDIDATE_BLOCK_SIZE,
            key_l,
        )
        acc = warpgroup_mma_wait(0, deps=[acc])
        OUT_BF16: gl.constexpr = out_ptr.dtype.element_ty == gl.bfloat16
        logit_bf16 = _row_head_sum(_relu_weight(acc, w)).to(gl.bfloat16)
        LL: gl.constexpr = logit_bf16.type.layout
        keys = tile * BLOCK_K + gl.arange(0, BLOCK_K, layout=LL)
        out_ptrs = out_ptr + row.to(gl.int64) * stride_out + keys
        if OUT_BF16:
            neg_inf_bf16 = gl.full([BLOCK_K], float("-inf"), gl.bfloat16, layout=LL)
            gl.store(
                out_ptrs,
                gl.where(keys < count, logit_bf16, neg_inf_bf16),
                mask=keys < stride_out,
            )
        else:
            logit = gl.where(keys < count, logit_bf16.to(gl.float32), float("-inf"))
            gl.store(out_ptrs, logit, mask=keys < stride_out)
        buf = 1 - buf

    # Final tile (already decoded & fenced into k_smem[buf]).
    gl.barrier()
    acc = warpgroup_mma(
        k_smem.index(buf), q_smem.permute((1, 0)), acc, use_acc=False
    )
    OUT_BF16_LAST: gl.constexpr = out_ptr.dtype.element_ty == gl.bfloat16
    logit_bf16 = _row_head_sum(_relu_weight(acc, w)).to(gl.bfloat16)
    LL: gl.constexpr = logit_bf16.type.layout
    keys = last_tile * BLOCK_K + gl.arange(0, BLOCK_K, layout=LL)
    out_ptrs = out_ptr + row.to(gl.int64) * stride_out + keys
    if OUT_BF16_LAST:
        neg_inf_bf16 = gl.full([BLOCK_K], float("-inf"), gl.bfloat16, layout=LL)
        gl.store(
            out_ptrs,
            gl.where(keys < count, logit_bf16, neg_inf_bf16),
            mask=keys < stride_out,
        )
    else:
        logit = gl.where(keys < count, logit_bf16.to(gl.float32), float("-inf"))
        gl.store(out_ptrs, logit, mask=keys < stride_out)


def fp4_index_logits_candidates_wgmma(
    q: torch.Tensor,
    weights: torch.Tensor,
    slots: torch.Tensor,
    req_indices: torch.Tensor,
    candidate_blocks: torch.Tensor,
    counts: torch.Tensor,
    table: torch.Tensor,
    page_size: int,
    out: torch.Tensor,
    *,
    compress_ratio: int,
    candidate_block_size: int,
    use_dbuf: bool | None = None,
) -> None:
    """Prefix-only compact logits of candidate consumers, one row per program."""
    B = q.shape[0]
    L = out.shape[1]
    if B == 0 or L == 0:
        return
    q_layout = gl.NVMMASharedLayout.get_default_for([32, 128], gl.bfloat16)
    q_desc = TensorDescriptor.from_tensor(q.view(B * HEADS, 128), [32, 128], q_layout)
    lanes = min(triton.cdiv(L, 64), triton.cdiv(_CANDIDATE_GRID_CTAS, B))
    dbuf = (
        envs.SGLANG_OPT_DSV41_INDEXER_CAND_DBUF.get()
        if use_dbuf is None
        else bool(use_dbuf)
    )
    kernel = _candidate_wgmma_dbuf_kernel if dbuf else _candidate_wgmma_kernel
    kernel[(B, lanes)](
        q_desc,
        weights,
        slots,
        req_indices,
        candidate_blocks,
        counts,
        table,
        out,
        L,
        page_size,
        table.stride(0),
        weights.stride(0),
        slots.stride(0),
        candidate_blocks.stride(0),
        out.stride(0),
        COMPRESS_RATIO=compress_ratio,
        CANDIDATE_BLOCK_SIZE=candidate_block_size,
        num_warps=4,
    )
