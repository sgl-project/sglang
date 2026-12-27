"""Split-K sparse MLA decode over one or two KV banks, with fp32 partials.

A GLM LoopLM later-cycle slot attends two banks in one softmax: the paired cycle-0
slot's KV at its Top-K and the slot's own KV over a causal window. This kernel runs the
splits of both banks in one launch and one reduce combines all of them, so the two
banks merge in fp32 inside the reduce instead of as two rounded outputs. A slot with a
single bank passes ``topk_b == 0``.

Shapes (last dim contiguous):
  q:      [rows, >= H, 576] bf16, the first H heads are read (a head-padded query is fine),
          or [rows, >= H, 512] with its RoPE part in q_rope [rows, >= H, 64]
  kv_*:   [slots, 1, 576] bf16 or fp8 e4m3 at unit scale, V is the first 512 dims of a
          row; fp8 rows widen to bf16 exactly, so the query and the softmax weights stay
          bf16 either way. Packed DSA FP4 uses 512-byte rows with refined E2M1
          latent values, block-16 UE8M0 scales, and 64 BF16 RoPE values
  idx_*:  [rows, topk_*] int32 physical slots, -1 masked
  out:    [rows, H, 512] bf16

Small row counts only: the split count shrinks with the rows, and past a few dozen
rows FlashMLA's sparse prefill kernel is as fast.
"""

from __future__ import annotations

import functools
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.attention.glm_loop_fp8_sparse_decode import (
    fp8_sparse_decode_supported,
    sparse_mla_decode_fp8,
)
from sglang.kernels.ops.kvcache.dsa_fp4 import (
    DSA_FP4_ROPE_OFFSET,
    DSA_FP4_ROW_BYTES,
    load_dsa_fp4_tiles,
)
from sglang.kernels.ops.kvcache.paged_rows import paged_layout

_LOG2E = 1.4426950408889634
_G = tl.constexpr(128)
_NEG_LARGE = tl.constexpr(-3.4028234663852886e38)
_BLOCK_H = 16
_BLOCK_K = 64
_PACKED_FP8_ROW_DIM = 656
_SM90_PACKED_MAX_SPLITS = 16
SM90_PACKED_FP8_LOW_HEAD_MAX_ROWS = 512
SM90_PACKED_FP8_DUAL_BANK_MAX_ROWS = 128
# Programs per launch the split heuristic aims at; measured on B300 (148 SMs).
_TARGET_PROGRAMS = 296
_DECODE_CONFIGS = {
    (3, 32): (32, 8, 148),
    (4, 32): (32, 8, 148),
    (8, 32): (32, 4, 296),
    (12, 32): (32, 8, 148),
    (16, 32): (32, 8, 148),
    (2, 64): (32, 8, 148),
    (3, 64): (32, 8, 148),
    (4, 64): (32, 4, 296),
    (8, 64): (32, 8, 148),
    (12, 64): (32, 4, 296),
    (16, 64): (32, 4, 296),
}


def _sm107_decode_config(rows: int, num_heads: int):
    """SM107 (212 SMs), measured at 8 / 16 / 32 / 64 local heads and 2..64 rows.

    Four warps win at every shape. The head block follows the local head count, except
    that 32 heads below 4 rows fill too few programs with a 32-head block; 8-head blocks
    are light enough for 512 programs to stay inside one wave.
    """
    if num_heads <= 8:
        return 8, 4, 512
    if num_heads <= 16 or (num_heads <= 32 and rows < 4):
        return 16, 4, _TARGET_PROGRAMS
    return 32, 4, _TARGET_PROGRAMS


def _sm90_packed_fp8_decode_config(num_heads: int):
    """Hopper H200 (132 SMs) tile and target CTA count for packed 656B FP8 decode."""
    if num_heads >= 64:
        return 64, 8, 128
    if num_heads > 16:
        return 32, 4, 256
    return 16, 4, 256


def _sm90_packed_fp8_row_workspace_entries(rows: int, num_heads: int) -> int:
    p_bh, _, p_target = _sm90_packed_fp8_decode_config(num_heads)
    p_hb = triton.cdiv(num_heads, p_bh)
    p_sa = min(_SM90_PACKED_MAX_SPLITS, _splits(rows, p_hb, 2048, p_target))
    return rows * (p_sa + 1) * p_hb * p_bh


@functools.lru_cache(maxsize=64)
def sm90_packed_fp8_reserved_entries(num_heads: int) -> int:
    max_rows = (
        SM90_PACKED_FP8_LOW_HEAD_MAX_ROWS
        if num_heads <= 16
        else SM90_PACKED_FP8_DUAL_BANK_MAX_ROWS
    )
    return max(
        _sm90_packed_fp8_row_workspace_entries(rows, num_heads)
        for rows in range(1, max_rows + 1)
    )


def _sm90_packed_fp8_split_plan(
    *,
    rows: int,
    num_heads: int,
    topk_a: int,
    topk_b: int = 0,
):
    block_h, num_warps, target = _sm90_packed_fp8_decode_config(num_heads)
    head_blocks = triton.cdiv(num_heads, block_h)
    splits_a = min(
        _SM90_PACKED_MAX_SPLITS,
        _splits(rows, head_blocks, topk_a, target),
    )
    splits_b = 0
    if topk_b:
        splits_b = max(1, min(splits_a * topk_b // topk_a, topk_b // _BLOCK_K))
    splits = splits_a + splits_b
    h_pad = head_blocks * block_h
    entries = 0 if splits == 1 else rows * splits * h_pad
    return block_h, num_warps, head_blocks, splits_a, splits_b, h_pad, entries


def packed_fp8_decode_plan_supported(
    *,
    rows: int,
    num_heads: int,
    topk_a: int,
    topk_b: int = 0,
    workspace: Optional[SparseDecodeWorkspace] = None,
) -> bool:
    if (
        rows <= 0
        or num_heads <= 0
        or topk_a <= 0
        or topk_b < 0
        or topk_a % _BLOCK_K != 0
        or topk_b % _BLOCK_K != 0
    ):
        return False
    _, _, _, splits_a, splits_b, _, entries = _sm90_packed_fp8_split_plan(
        rows=rows, num_heads=num_heads, topk_a=topk_a, topk_b=topk_b
    )
    if (topk_a // _BLOCK_K) % splits_a != 0:
        return False
    if topk_b and (topk_b // _BLOCK_K) % splits_b != 0:
        return False
    reserved = sm90_packed_fp8_reserved_entries(num_heads)
    if workspace is not None:
        if workspace.lse is None or workspace.acc is None:
            return entries == 0
        reserved = min(reserved, workspace.lse.numel(), workspace.acc.numel() // 512)
    return entries <= reserved


def packed_fp8_decode_supported(
    kv_a: torch.Tensor,
    kv_b: Optional[torch.Tensor] = None,
) -> bool:
    if not current_arch().is_sm(9, 0):
        return False
    for kv in (kv_a,) if kv_b is None else (kv_a, kv_b):
        if (
            kv.dtype != torch.float8_e4m3fn
            or kv.shape[-1] != _PACKED_FP8_ROW_DIM
            or not kv.is_contiguous()
            or paged_layout(kv) is not None
        ):
            return False
    return True


def _decode_config(rows: int, num_heads: int, device=None):
    """``(block_h, num_warps, target_programs)`` of a ``rows`` x ``num_heads`` call."""
    capability = torch.cuda.get_device_capability(device)
    if capability == (10, 7):
        return _sm107_decode_config(rows, num_heads)
    if capability[0] == 10 and (rows, num_heads) in _DECODE_CONFIGS:
        return _DECODE_CONFIGS[rows, num_heads]
    return _BLOCK_H, 4, _TARGET_PROGRAMS


@triton.jit
def _load_dsa_fp4_latent(base, valid, group: tl.constexpr):
    """Load 128 latent columns from the packed DSA row as a BF16 dot operand."""
    n: tl.constexpr = base.shape[0]
    rows = tl.broadcast_to(base, (n, 2)).reshape((2 * n,))
    tiles = 2 * group + tl.arange(0, 2)[None, :]
    tiles = tl.broadcast_to(tiles, (n, 2)).reshape((2 * n,))
    mask = tl.broadcast_to(valid[:, None], (n, 2)).reshape((2 * n,))
    values = load_dsa_fp4_tiles(rows, tiles, mask).reshape((n, _G))
    # Keep the BF16 attention kernel's MMA K packing and accumulation order.
    # Without this barrier Triton traces the operand back to the FP4 byte load.
    return tl.inline_asm_elementwise(
        asm="mov.b16 $0, $1;",
        constraints="=h,h",
        args=[values],
        dtype=tl.bfloat16,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _split_kernel(
    q_ptr,
    stride_qt,
    stride_qh,
    q_rope_ptr,
    stride_rt,
    stride_rh,
    kv_a_ptr,
    stride_ka,
    idx_a_ptr,
    stride_ia,
    kv_b_ptr,
    stride_kb,
    idx_b_ptr,
    stride_ib,
    lse_ws_ptr,
    acc_ws_ptr,
    qk_scale,
    H: tl.constexpr,
    D_V: tl.constexpr,
    D_TAIL: tl.constexpr,
    SPLITS_A: tl.constexpr,
    SPLITS_B: tl.constexpr,
    TILES_A: tl.constexpr,
    TILES_B: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
    COMPACT_KV: tl.constexpr,
    DSA_FP4: tl.constexpr,
    KV_STAGES: tl.constexpr,
    OUT,
    DIRECT_OUTPUT: tl.constexpr,
):
    """grid = (rows, head_blocks, SPLITS_A + SPLITS_B); one (row, head block, split),
    each split ``TILES_*`` tiles of ``BLOCK_K`` keys of its bank."""
    t = tl.program_id(0)
    pid_h = tl.program_id(1)
    s = tl.program_id(2)
    SPLITS: tl.constexpr = SPLITS_A + SPLITS_B

    if s < SPLITS_A:
        kv_ptr = kv_a_ptr
        stride_k = stride_ka
        idx_row = idx_a_ptr + t * stride_ia
        tiles = TILES_A
        tile_start = s * TILES_A
        keys_per_query = SPLITS_A * TILES_A * BLOCK_K
    else:
        kv_ptr = kv_b_ptr
        stride_k = stride_kb
        idx_row = idx_b_ptr + t * stride_ib
        tiles = TILES_B
        tile_start = (s - SPLITS_A) * TILES_B
        keys_per_query = SPLITS_B * TILES_B * BLOCK_K

    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    g = tl.arange(0, _G)
    dt = tl.arange(0, D_TAIL)
    q_row = q_ptr + t * stride_qt + h_offs[:, None] * stride_qh
    q0 = tl.load(q_row + g[None, :], mask=h_mask[:, None], other=0.0)
    q1 = tl.load(q_row + (_G + g)[None, :], mask=h_mask[:, None], other=0.0)
    q2 = tl.load(q_row + (2 * _G + g)[None, :], mask=h_mask[:, None], other=0.0)
    q3 = tl.load(q_row + (3 * _G + g)[None, :], mask=h_mask[:, None], other=0.0)
    q_rope_row = q_rope_ptr + t * stride_rt + h_offs[:, None] * stride_rh
    q_tail = tl.load(q_rope_row + dt[None, :], mask=h_mask[:, None], other=0.0)

    m_i = tl.full((BLOCK_H,), _NEG_LARGE, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_H, _G), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_H, _G), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_H, _G), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_H, _G), dtype=tl.float32)

    k_offs = tl.arange(0, BLOCK_K)
    for j in tl.range(tile_start, tile_start + tiles, num_stages=KV_STAGES):
        key = j * BLOCK_K + k_offs
        slot = tl.load(idx_row + key)
        valid = slot >= 0
        if COMPACT_KV:
            # The index supplies the mask. Dequantized rows follow query/key order.
            slot = t * keys_per_query + key
        kv_base = kv_ptr + tl.where(valid, slot, 0).to(tl.int64)[:, None] * stride_k
        if DSA_FP4:
            readable = slot > 0
            kv0 = _load_dsa_fp4_latent(kv_base, readable, 0)
            kv1 = _load_dsa_fp4_latent(kv_base, readable, 1)
            kv2 = _load_dsa_fp4_latent(kv_base, readable, 2)
            kv3 = _load_dsa_fp4_latent(kv_base, readable, 3)
            rope_base = (kv_base + DSA_FP4_ROPE_OFFSET).to(tl.pointer_type(tl.bfloat16))
            kv_tail = tl.load(
                rope_base + dt[None, :], mask=readable[:, None], other=0.0
            )
        else:
            kv0 = tl.load(kv_base + g[None, :], mask=valid[:, None], other=0.0)
            kv1 = tl.load(kv_base + (_G + g)[None, :], mask=valid[:, None], other=0.0)
            kv2 = tl.load(
                kv_base + (2 * _G + g)[None, :], mask=valid[:, None], other=0.0
            )
            kv3 = tl.load(
                kv_base + (3 * _G + g)[None, :], mask=valid[:, None], other=0.0
            )
            kv_tail = tl.load(
                kv_base + (D_V + dt)[None, :], mask=valid[:, None], other=0.0
            )
            kv0 = kv0.to(tl.bfloat16)
            kv1 = kv1.to(tl.bfloat16)
            kv2 = kv2.to(tl.bfloat16)
            kv3 = kv3.to(tl.bfloat16)
            kv_tail = kv_tail.to(tl.bfloat16)

        scores = tl.dot(q0, tl.trans(kv0))
        scores += tl.dot(q1, tl.trans(kv1))
        scores += tl.dot(q2, tl.trans(kv2))
        scores += tl.dot(q3, tl.trans(kv3))
        scores += tl.dot(q_tail, tl.trans(kv_tail))
        scores = tl.where(valid[None, :], scores * qk_scale, _NEG_LARGE)

        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(scores - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        p_dot = p.to(tl.bfloat16)
        acc0 = acc0 * alpha[:, None] + tl.dot(p_dot, kv0)
        acc1 = acc1 * alpha[:, None] + tl.dot(p_dot, kv1)
        acc2 = acc2 * alpha[:, None] + tl.dot(p_dot, kv2)
        acc3 = acc3 * alpha[:, None] + tl.dot(p_dot, kv3)
        m_i = m_new

    has_data = l_i > 0.0
    inv = 1.0 / tl.where(has_data, l_i, 1.0)
    if DIRECT_OUTPUT:
        # With one split the reduce has a single weight of one.
        acc_row = OUT + (t * H + h_offs[:, None]) * D_V
    else:
        lse = tl.where(
            has_data, tl.log2(tl.where(has_data, l_i, 1.0)) + m_i, _NEG_LARGE
        )
        row = (t * SPLITS + s) * (tl.num_programs(1) * BLOCK_H) + h_offs
        tl.store(lse_ws_ptr + row, lse)
        acc_row = acc_ws_ptr + row[:, None] * D_V
    tl.store(acc_row + g[None, :], acc0 * inv[:, None])
    tl.store(acc_row + (_G + g)[None, :], acc1 * inv[:, None])
    tl.store(acc_row + (2 * _G + g)[None, :], acc2 * inv[:, None])
    tl.store(acc_row + (3 * _G + g)[None, :], acc3 * inv[:, None])


@triton.jit
def _split_packed_fp8_kernel(
    q_ptr,
    stride_qt,
    stride_qh,
    q_rope_ptr,
    stride_rt,
    stride_rh,
    kv_a_q_ptr,
    stride_ka_q,
    kv_a_s_ptr,
    stride_ka_s,
    kv_a_r_ptr,
    stride_ka_r,
    idx_a_ptr,
    stride_ia,
    kv_b_q_ptr,
    stride_kb_q,
    kv_b_s_ptr,
    stride_kb_s,
    kv_b_r_ptr,
    stride_kb_r,
    idx_b_ptr,
    stride_ib,
    lse_ws_ptr,
    acc_ws_ptr,
    out_ptr,
    stride_ot,
    stride_oh,
    valid_ptr,
    qk_scale,
    H: tl.constexpr,
    D_V: tl.constexpr,
    D_TAIL: tl.constexpr,
    SPLITS_A: tl.constexpr,
    SPLITS_B: tl.constexpr,
    TILES_A: tl.constexpr,
    TILES_B: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
    DIRECT_OUT: tl.constexpr,
    HAS_VALID: tl.constexpr,
):
    t = tl.program_id(0)
    pid_h = tl.program_id(1)
    s = tl.program_id(2)
    SPLITS: tl.constexpr = SPLITS_A + SPLITS_B

    if s < SPLITS_A:
        kv_q_ptr, stride_kq = kv_a_q_ptr, stride_ka_q
        kv_s_ptr, stride_ks = kv_a_s_ptr, stride_ka_s
        kv_r_ptr, stride_kr = kv_a_r_ptr, stride_ka_r
        idx_row = idx_a_ptr + t * stride_ia
        tiles = TILES_A
        tile_start = s * TILES_A
    else:
        kv_q_ptr, stride_kq = kv_b_q_ptr, stride_kb_q
        kv_s_ptr, stride_ks = kv_b_s_ptr, stride_kb_s
        kv_r_ptr, stride_kr = kv_b_r_ptr, stride_kb_r
        idx_row = idx_b_ptr + t * stride_ib
        tiles = TILES_B
        tile_start = (s - SPLITS_A) * TILES_B

    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    g = tl.arange(0, _G)
    dt = tl.arange(0, D_TAIL)
    q_row = q_ptr + t * stride_qt + h_offs[:, None] * stride_qh
    q0 = tl.load(q_row + g[None, :], mask=h_mask[:, None], other=0.0)
    q1 = tl.load(q_row + (_G + g)[None, :], mask=h_mask[:, None], other=0.0)
    q2 = tl.load(q_row + (2 * _G + g)[None, :], mask=h_mask[:, None], other=0.0)
    q3 = tl.load(q_row + (3 * _G + g)[None, :], mask=h_mask[:, None], other=0.0)
    q_rope_row = q_rope_ptr + t * stride_rt + h_offs[:, None] * stride_rh
    q_tail = tl.load(q_rope_row + dt[None, :], mask=h_mask[:, None], other=0.0)

    m_i = tl.full((BLOCK_H,), _NEG_LARGE, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_H, _G), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_H, _G), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_H, _G), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_H, _G), dtype=tl.float32)

    k_offs = tl.arange(0, BLOCK_K)
    for j in tl.range(tile_start, tile_start + tiles, num_stages=3):
        key = j * BLOCK_K + k_offs
        slot = tl.load(idx_row + key)
        valid = slot >= 0
        safe_slot = tl.where(valid, slot, 0).to(tl.int64)
        q_base = kv_q_ptr + safe_slot[:, None] * stride_kq
        s_base = kv_s_ptr + safe_slot * stride_ks
        r_base = kv_r_ptr + safe_slot[:, None] * stride_kr

        s0 = tl.load(s_base + 0, mask=valid, other=0.0)
        s1 = tl.load(s_base + 1, mask=valid, other=0.0)
        s2 = tl.load(s_base + 2, mask=valid, other=0.0)
        s3 = tl.load(s_base + 3, mask=valid, other=0.0)

        kv0 = (
            tl.load(q_base + g[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
            * s0[:, None]
        ).to(tl.bfloat16)
        kv1 = (
            tl.load(q_base + (_G + g)[None, :], mask=valid[:, None], other=0.0).to(
                tl.float32
            )
            * s1[:, None]
        ).to(tl.bfloat16)
        kv2 = (
            tl.load(q_base + (2 * _G + g)[None, :], mask=valid[:, None], other=0.0).to(
                tl.float32
            )
            * s2[:, None]
        ).to(tl.bfloat16)
        kv3 = (
            tl.load(q_base + (3 * _G + g)[None, :], mask=valid[:, None], other=0.0).to(
                tl.float32
            )
            * s3[:, None]
        ).to(tl.bfloat16)
        kv_tail = tl.load(r_base + dt[None, :], mask=valid[:, None], other=0.0)

        scores = tl.dot(q0, tl.trans(kv0))
        scores += tl.dot(q1, tl.trans(kv1))
        scores += tl.dot(q2, tl.trans(kv2))
        scores += tl.dot(q3, tl.trans(kv3))
        scores += tl.dot(q_tail, tl.trans(kv_tail))
        scores = tl.where(valid[None, :], scores * qk_scale, _NEG_LARGE)

        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(scores - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        p_dot = p.to(tl.bfloat16)
        acc0 = acc0 * alpha[:, None] + tl.dot(p_dot, kv0)
        acc1 = acc1 * alpha[:, None] + tl.dot(p_dot, kv1)
        acc2 = acc2 * alpha[:, None] + tl.dot(p_dot, kv2)
        acc3 = acc3 * alpha[:, None] + tl.dot(p_dot, kv3)
        m_i = m_new

    has_data = l_i > 0.0
    inv = 1.0 / tl.where(has_data, l_i, 1.0)
    if DIRECT_OUT:
        if HAS_VALID:
            inv = tl.where(tl.load(valid_ptr + t) != 0, inv, 0.0)
        o_row = out_ptr + t * stride_ot + h_offs[:, None] * stride_oh
        tl.store(
            o_row + g[None, :],
            (acc0 * inv[:, None]).to(tl.bfloat16),
            mask=h_mask[:, None],
        )
        tl.store(
            o_row + (_G + g)[None, :],
            (acc1 * inv[:, None]).to(tl.bfloat16),
            mask=h_mask[:, None],
        )
        tl.store(
            o_row + (2 * _G + g)[None, :],
            (acc2 * inv[:, None]).to(tl.bfloat16),
            mask=h_mask[:, None],
        )
        tl.store(
            o_row + (3 * _G + g)[None, :],
            (acc3 * inv[:, None]).to(tl.bfloat16),
            mask=h_mask[:, None],
        )
    else:
        lse = tl.where(
            has_data, tl.log2(tl.where(has_data, l_i, 1.0)) + m_i, _NEG_LARGE
        )
        row = (t * SPLITS + s) * (tl.num_programs(1) * BLOCK_H) + h_offs
        tl.store(lse_ws_ptr + row, lse)
        acc_row = acc_ws_ptr + row[:, None] * D_V
        tl.store(acc_row + g[None, :], acc0 * inv[:, None])
        tl.store(acc_row + (_G + g)[None, :], acc1 * inv[:, None])
        tl.store(acc_row + (2 * _G + g)[None, :], acc2 * inv[:, None])
        tl.store(acc_row + (3 * _G + g)[None, :], acc3 * inv[:, None])


def _split_packed_fp8_views(kv: torch.Tensor):
    rows = kv.view(-1, _PACKED_FP8_ROW_DIM)
    return (
        rows[:, :512],
        rows[:, 512:528].view(torch.float32),
        rows[:, 528:656].view(torch.bfloat16),
    )


def _sparse_mla_decode_packed_fp8(
    *,
    q: torch.Tensor,
    q_rope: torch.Tensor,
    num_heads: int,
    kv_a: torch.Tensor,
    idx_a: torch.Tensor,
    kv_b: Optional[torch.Tensor],
    idx_b: Optional[torch.Tensor],
    sm_scale: float,
    d_v: int,
    workspace: SparseDecodeWorkspace,
    valid_rows: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    rows = q.shape[0]
    assert q.dtype == q_rope.dtype == torch.bfloat16
    assert q.stride(-1) == 1 and q_rope.stride(-1) == 1
    assert d_v == 512 and q_rope.shape[-1] == 64
    assert idx_a.dtype == torch.int32 and idx_a.stride(-1) == 1
    topk_a = idx_a.shape[1]
    topk_b = 0 if idx_b is None else idx_b.shape[1]
    assert topk_a % _BLOCK_K == 0 and topk_b % _BLOCK_K == 0, (topk_a, topk_b)

    block_h, num_warps, head_blocks, splits_a, splits_b, h_pad, entries = (
        _sm90_packed_fp8_split_plan(
            rows=rows, num_heads=num_heads, topk_a=topk_a, topk_b=topk_b
        )
    )
    if topk_b:
        assert (topk_b // _BLOCK_K) % splits_b == 0
    assert (topk_a // _BLOCK_K) % splits_a == 0
    splits = splits_a + splits_b
    direct_out = splits == 1
    out = torch.empty((rows, num_heads, d_v), dtype=torch.bfloat16, device=q.device)
    if rows == 0:
        return out
    if direct_out:
        lse_ws = acc_ws = out
    else:
        lse_ws, acc_ws = workspace.take(entries=entries, d_v=d_v, device=q.device)
    qa, sa, ra = _split_packed_fp8_views(kv_a)
    if kv_b is None:
        qb, sb, rb, idx_b_arg = qa, sa, ra, idx_a
    else:
        qb, sb, rb = _split_packed_fp8_views(kv_b)
        idx_b_arg = idx_b
    _split_packed_fp8_kernel[(rows, head_blocks, splits)](
        q,
        q.stride(0),
        q.stride(1),
        q_rope,
        q_rope.stride(0),
        q_rope.stride(1),
        qa,
        qa.stride(0),
        sa,
        sa.stride(0),
        ra,
        ra.stride(0),
        idx_a,
        idx_a.stride(0),
        qb,
        qb.stride(0),
        sb,
        sb.stride(0),
        rb,
        rb.stride(0),
        idx_b_arg,
        idx_b_arg.stride(0),
        lse_ws,
        acc_ws,
        out,
        out.stride(0),
        out.stride(1),
        valid_rows if valid_rows is not None else out,
        float(sm_scale) * _LOG2E,
        H=num_heads,
        D_V=d_v,
        D_TAIL=64,
        SPLITS_A=splits_a,
        SPLITS_B=splits_b,
        TILES_A=topk_a // _BLOCK_K // splits_a,
        TILES_B=topk_b // _BLOCK_K // splits_b if splits_b else 0,
        BLOCK_H=block_h,
        BLOCK_K=_BLOCK_K,
        DIRECT_OUT=direct_out,
        HAS_VALID=valid_rows is not None,
        num_warps=num_warps,
        num_stages=2,
    )
    if not direct_out:
        d_chunk = 128
        _reduce_kernel[(rows, num_heads, d_v // d_chunk)](
            lse_ws,
            acc_ws,
            out,
            out.stride(0),
            out.stride(1),
            valid_rows if valid_rows is not None else out,
            H=num_heads,
            H_PAD=h_pad,
            D_V=d_v,
            SPLITS=splits,
            SPLITS_POW2=triton.next_power_of_2(splits),
            D_CHUNK=d_chunk,
            HAS_VALID=valid_rows is not None,
            num_warps=4,
        )
    return out


@triton.jit
def _reduce_kernel(
    lse_ws_ptr,
    acc_ws_ptr,
    out_ptr,
    stride_ot,
    stride_oh,
    valid_ptr,
    H: tl.constexpr,
    H_PAD: tl.constexpr,
    D_V: tl.constexpr,
    SPLITS: tl.constexpr,
    SPLITS_POW2: tl.constexpr,
    D_CHUNK: tl.constexpr,
    HAS_VALID: tl.constexpr,
):
    """grid = (rows, H, D_V // D_CHUNK): one softmax over every split of both banks."""
    t = tl.program_id(0)
    h = tl.program_id(1)
    dc = tl.program_id(2)
    s_offs = tl.arange(0, SPLITS_POW2)
    s_mask = s_offs < SPLITS
    d_offs = dc * D_CHUNK + tl.arange(0, D_CHUNK)
    row = (t * SPLITS + s_offs) * H_PAD + h
    lse = tl.load(lse_ws_ptr + row, mask=s_mask, other=_NEG_LARGE)
    acc = tl.load(
        acc_ws_ptr + row[:, None] * D_V + d_offs[None, :],
        mask=s_mask[:, None],
        other=0.0,
    )
    lse_max = tl.max(lse, axis=0)
    w = tl.exp2(lse - lse_max)
    out = tl.sum(acc * w[:, None], axis=0) / tl.sum(w, axis=0)
    if HAS_VALID:
        out = tl.where(tl.load(valid_ptr + t) != 0, out, 0.0)
    tl.store(out_ptr + t * stride_ot + h * stride_oh + d_offs, out.to(tl.bfloat16))


def _splits(
    rows: int, head_blocks: int, topk: int, target_programs: int = _TARGET_PROGRAMS
) -> int:
    """Splits of a ``topk``-key bank: about _TARGET_PROGRAMS programs in all."""
    per_row = max(1, target_programs // max(1, rows * head_blocks))
    splits = 1 << (per_row.bit_length() - 1)
    return max(1, min(splits, topk // _BLOCK_K))


class SparseDecodeWorkspace:
    """Grow-only fp32 split partials shared by the calls of one stream.

    Calls run one after another on one stream, so each reuses the same buffers; a
    CUDA graph records the addresses, so the buffers must never shrink or move once
    a graph has captured them (``reserve`` before capture).
    """

    __slots__ = ("lse", "acc")

    def __init__(self):
        self.lse = None
        self.acc = None

    def reserve(self, *, entries: int, d_v: int, device: torch.device) -> None:
        if self.lse is None or self.lse.numel() < entries:
            self.lse = torch.empty(entries, dtype=torch.float32, device=device)
            self.acc = torch.empty(entries * d_v, dtype=torch.float32, device=device)

    def take(self, *, entries: int, d_v: int, device: torch.device):
        self.reserve(entries=entries, d_v=d_v, device=device)
        return self.lse[:entries], self.acc[: entries * d_v]


def max_workspace_entries(*, rows: int, num_heads: int) -> int:
    block_h, _, target = _decode_config(rows, num_heads)
    head_blocks = triton.cdiv(num_heads, block_h)
    splits = 2 * _splits(rows, head_blocks, 2048, target)
    return rows * splits * head_blocks * block_h


def _slot_stride(kv: torch.Tensor) -> int:
    """Elements from one KV slot to the next: the row width on a static pool,
    the whole entry on a unified pool's per-layer view of its arena."""
    assert kv.dim() in (2, 3) and kv.stride(-1) == 1, (
        f"GLM LoopLM sparse decode reads [slots, (1,) {kv.shape[-1]}] rows of "
        f"contiguous values; got shape {tuple(kv.shape)}, stride {kv.stride()}"
    )
    if kv.dtype == torch.uint8:
        # The RoPE suffix in each packed FP4 row is read through a BF16 pointer.
        assert kv.storage_offset() % 2 == 0 and kv.stride(0) % 2 == 0
    return kv.stride(0)


def sparse_mla_decode(
    *,
    q: torch.Tensor,
    num_heads: int,
    kv_a: torch.Tensor,
    idx_a: torch.Tensor,
    kv_b: Optional[torch.Tensor],
    idx_b: Optional[torch.Tensor],
    sm_scale: float,
    d_v: int,
    workspace: SparseDecodeWorkspace,
    valid_rows: Optional[torch.Tensor] = None,
    q_rope: Optional[torch.Tensor] = None,
    fused_fp8: bool = False,
    compact_kv: bool = False,
    enable_single_split_output: bool = False,
    packed_fp8: bool = False,
) -> torch.Tensor:
    """``[rows, num_heads, d_v]`` bf16: one softmax over bank a (and bank b).

    ``fused_fp8`` runs an fp8 KV cache on the fused CUDA kernels
    (``glm_loop_fp8_sparse_decode``) where they apply; the split-K below serves the rest.
    With ``compact_kv``, the BF16 KV banks contain one row per index in query/key
    order; the original indices still mark masked keys. Packed DSA FP4 uses physical
    indices and converts the selected rows inside the attention kernel on Blackwell.
    With ``packed_fp8``, the SM90 kernel reads 656B tile-scaled FP8 rows directly.
    """
    if q_rope is None:
        q_rope = q[..., d_v:]
    if packed_fp8:
        return _sparse_mla_decode_packed_fp8(
            q=q,
            q_rope=q_rope,
            num_heads=num_heads,
            kv_a=kv_a,
            idx_a=idx_a,
            kv_b=kv_b,
            idx_b=idx_b,
            sm_scale=sm_scale,
            d_v=d_v,
            workspace=workspace,
            valid_rows=valid_rows,
        )
    if fused_fp8 and fp8_sparse_decode_supported(
        kv_dtype=kv_a.dtype, num_heads=num_heads
    ):
        return sparse_mla_decode_fp8(
            q=q,
            q_rope=q_rope,
            num_heads=num_heads,
            kv_a=kv_a,
            idx_a=idx_a,
            kv_b=kv_b,
            idx_b=idx_b,
            sm_scale=sm_scale,
            valid_rows=valid_rows,
        )
    rows = q.shape[0]
    assert q.dtype == q_rope.dtype == torch.bfloat16
    assert q.stride(-1) == 1 and q_rope.stride(-1) == 1
    dsa_fp4 = kv_a.dtype == torch.uint8
    assert dsa_fp4 or kv_a.dtype in (torch.bfloat16, torch.float8_e4m3fn), kv_a.dtype
    assert kv_b is None or kv_b.dtype == kv_a.dtype
    d_tail = q_rope.shape[-1]
    assert d_v == 512 and d_tail == 64
    kv_width = DSA_FP4_ROW_BYTES if dsa_fp4 else d_v + d_tail
    assert kv_a.shape[-1] == kv_width
    assert kv_b is None or kv_b.shape[-1] == kv_width
    assert idx_a.dtype == torch.int32 and idx_a.stride(-1) == 1
    if compact_kv:
        assert kv_a.dtype == torch.bfloat16 and kv_a.shape[0] == idx_a.numel()
        assert kv_b is None or (idx_b is not None and kv_b.shape[0] == idx_b.numel())
    topk_a = idx_a.shape[1]
    topk_b = 0 if idx_b is None else idx_b.shape[1]
    assert topk_a % _BLOCK_K == 0 and topk_b % _BLOCK_K == 0, (topk_a, topk_b)
    block_h, num_warps, target = _decode_config(rows, num_heads, q.device)
    head_blocks = triton.cdiv(num_heads, block_h)
    splits_a = _splits(rows, head_blocks, topk_a, target)
    splits_b = 0
    if topk_b:
        # The same keys per split in both banks, so every split costs alike.
        splits_b = max(1, min(splits_a * topk_b // topk_a, topk_b // _BLOCK_K))
        assert (topk_b // _BLOCK_K) % splits_b == 0
    assert (topk_a // _BLOCK_K) % splits_a == 0
    splits = splits_a + splits_b
    # Keep the reference's key partitions while tuning the FP4 loads on SM100.
    kv_stages = 3
    if dsa_fp4 and num_heads == 64:
        if rows in (4, 12, 16):
            kv_stages = 1
        elif rows == 42 and splits == 1 and enable_single_split_output:
            block_h = 32
            head_blocks = triton.cdiv(num_heads, block_h)
    h_pad = head_blocks * block_h
    entries = rows * splits * h_pad
    out = torch.empty((rows, num_heads, d_v), dtype=torch.bfloat16, device=q.device)
    if rows == 0:
        return out
    direct_output = (
        enable_single_split_output
        and splits == 1
        and valid_rows is None
        and h_pad == num_heads
    )
    if direct_output:
        lse_ws = acc_ws = out
    else:
        lse_ws, acc_ws = workspace.take(entries=entries, d_v=d_v, device=q.device)
    kv_b_arg = kv_a if kv_b is None else kv_b
    idx_b_arg = idx_a if idx_b is None else idx_b
    _split_kernel[(rows, head_blocks, splits)](
        q,
        q.stride(0),
        q.stride(1),
        q_rope,
        q_rope.stride(0),
        q_rope.stride(1),
        kv_a,
        _slot_stride(kv_a),
        idx_a,
        idx_a.stride(0),
        kv_b_arg,
        _slot_stride(kv_b_arg),
        idx_b_arg,
        idx_b_arg.stride(0),
        lse_ws,
        acc_ws,
        float(sm_scale) * _LOG2E,
        H=num_heads,
        D_V=d_v,
        D_TAIL=d_tail,
        SPLITS_A=splits_a,
        SPLITS_B=splits_b,
        TILES_A=topk_a // _BLOCK_K // splits_a,
        TILES_B=topk_b // _BLOCK_K // splits_b if splits_b else 0,
        BLOCK_H=block_h,
        BLOCK_K=_BLOCK_K,
        COMPACT_KV=compact_kv,
        DSA_FP4=dsa_fp4,
        KV_STAGES=kv_stages,
        OUT=out,
        DIRECT_OUTPUT=direct_output,
        num_warps=num_warps,
        num_stages=2,
    )
    if direct_output:
        return out
    d_chunk = 128
    _reduce_kernel[(rows, num_heads, d_v // d_chunk)](
        lse_ws,
        acc_ws,
        out,
        out.stride(0),
        out.stride(1),
        valid_rows if valid_rows is not None else out,
        H=num_heads,
        H_PAD=h_pad,
        D_V=d_v,
        SPLITS=splits,
        SPLITS_POW2=triton.next_power_of_2(splits),
        D_CHUNK=d_chunk,
        HAS_VALID=valid_rows is not None,
        num_warps=4,
    )
    return out
