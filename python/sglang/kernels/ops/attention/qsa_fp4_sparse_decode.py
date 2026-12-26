# SPDX-License-Identifier: Apache-2.0
"""QSA sparse decode/verify attention straight from the KV pool (FP4 or BF16).

Each query row attends to the positions in its row of ``topk_indices`` (logical,
block-expanded; out-of-range or negative entries are skipped). K/V are read from
the FP4 pool through ``req_to_token`` and dequantized in registers, so no BF16
copy of the selected rows is materialized. Split-K over the selected positions
with an online softmax; a second kernel merges the splits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import triton
import triton.language as tl

_DEFAULT_WORKSPACE_CAP_BYTES = 21 * 1024 * 1024
_BATCH_INVARIANT_WORKSPACE_CAP_BYTES = 72 * 1024 * 1024
_BATCH_INVARIANT_CHUNK = 128
_BATCH_INVARIANT_BLOCK_N = 64


def _normalize_device(device: torch.device | str) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def _same_device(lhs: Optional[torch.device], rhs: torch.device) -> bool:
    if lhs is None or lhs.type != rhs.type:
        return False
    if lhs.index is None or rhs.index is None:
        return True
    return lhs.index == rhs.index


@dataclass
class QsaSparseDecodeWorkspace:
    """Reusable CUDA-graph-safe split-K scratch buffers for QSA sparse decode."""

    m: Optional[torch.Tensor] = None
    l: Optional[torch.Tensor] = None
    acc: Optional[torch.Tensor] = None

    def preallocate_for_cap(
        self,
        dim: int,
        device: torch.device | str,
        batch_invariant: bool = False,
    ) -> None:
        """Pre-allocate worst-case split workspace before CUDA graph capture."""
        dev = _normalize_device(device)
        cap_bytes = (
            _BATCH_INVARIANT_WORKSPACE_CAP_BYTES
            if batch_invariant
            else _DEFAULT_WORKSPACE_CAP_BYTES
        )
        max_splits = max(1, cap_bytes // (8 + dim * 4))
        if (
            self.m is None
            or not _same_device(self.m.device, dev)
            or self.m.numel() < max_splits
            or self.acc is None
            or self.acc.shape[1] != dim
        ):
            self.m = torch.empty((max_splits,), dtype=torch.float32, device=dev)
            self.l = torch.empty((max_splits,), dtype=torch.float32, device=dev)
            self.acc = torch.empty(
                (max_splits, dim), dtype=torch.float32, device=dev
            )

    def bind(
        self,
        rows: int,
        heads_q: int,
        num_splits: int,
        dim: int,
        device: torch.device | str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dev = _normalize_device(device)
        total_splits = rows * heads_q * num_splits
        needs_alloc = (
            self.m is None
            or not _same_device(self.m.device, dev)
            or self.m.numel() < total_splits
            or self.acc is None
            or self.acc.shape[1] != dim
        )
        if needs_alloc:
            # Never mutate persistent workspace references during CUDA graph capture,
            # or graph-private pool tensors would leak across subsequent graphs.
            if dev.type == "cuda" and torch.cuda.is_current_stream_capturing():
                return (
                    torch.empty((total_splits,), dtype=torch.float32, device=dev),
                    torch.empty((total_splits,), dtype=torch.float32, device=dev),
                    torch.empty((total_splits, dim), dtype=torch.float32, device=dev),
                )
            self.m = torch.empty((total_splits,), dtype=torch.float32, device=dev)
            self.l = torch.empty((total_splits,), dtype=torch.float32, device=dev)
            self.acc = torch.empty(
                (total_splits, dim), dtype=torch.float32, device=dev
            )
        return (
            self.m[:total_splits],
            self.l[:total_splits],
            self.acc[:total_splits],
        )


def _split_workspace_bytes(
    rows: int, heads_q: int, num_splits: int, dim: int
) -> int:
    # M_OUT (fp32) + L_OUT (fp32) + ACC_OUT (fp32[dim])
    return rows * heads_q * num_splits * (8 + dim * 4)


# (positions per split, positions per inner step); measured on RTX PRO 6000 at
# 2,051 positions per row: FP4 8 rows 13.8 us, 4 rows 11.0 us; BF16 8 rows 22.1 us.
# Multi-request SM120 batches (rows <= 256) widen CHUNK to keep split workspace <= 21 MiB
# while filling SM120's 170 SMs cleanly. Batch-invariant mode fixes CHUNK=128 (<= 72 MiB).
def _tiling(rows: int, fp4: bool, batch_invariant: bool) -> tuple[int, int]:
    if batch_invariant:
        return (_BATCH_INVARIANT_CHUNK, _BATCH_INVARIANT_BLOCK_N)
    if rows <= 7:
        return (32, 32)
    if rows == 8:
        return (64, 64) if fp4 else (32, 32)
    if rows <= 64:
        return (128, 64)
    if rows <= 128:
        return (256, 64)
    return (512, 64)


@triton.jit
def _e2m1_times_scale(nib, scale):
    """Exact E2M1 nibble value (built from its bits) times an FP32 scale."""
    e = (nib >> 1) & 3
    m = nib & 1
    bits = tl.where(e > 0, ((e + 126) << 23) | (m << 22), m * 0x3F000000)
    bits = bits | ((nib & 8) << 28)
    return bits.to(tl.float32, bitcast=True) * scale


@triton.jit
def _load_fp4_rows(CODES, SCALES, kv_row, valid, HALF: tl.constexpr):
    """Even/odd dimensions [BLOCK_N, HALF] of the selected FP4 rows, in BF16."""
    cols = tl.arange(0, HALF)
    vmask = valid[:, None]
    byte = tl.load(
        CODES + kv_row[:, None] * HALF + cols[None, :], mask=vmask, other=0
    ).to(tl.int32)
    sc_cols = tl.arange(0, HALF // 8)
    sc = tl.load(
        SCALES + kv_row[:, None] * (HALF // 8) + sc_cols[None, :], mask=vmask, other=0
    )
    sc = sc.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    sc = tl.reshape(
        tl.broadcast_to(sc[:, :, None], (sc.shape[0], HALF // 8, 8)),
        (sc.shape[0], HALF),
    )
    lo = _e2m1_times_scale(byte & 15, sc).to(tl.bfloat16)
    hi = _e2m1_times_scale(byte >> 4, sc).to(tl.bfloat16)
    return lo, hi


@triton.jit
def _load_bf16_rows(POOL, kv_row, valid, HALF: tl.constexpr):
    """Even/odd dimensions [BLOCK_N, HALF] of the selected BF16 rows."""
    cols = tl.arange(0, HALF)
    base = POOL + kv_row[:, None] * (2 * HALF)
    vmask = valid[:, None]
    even = tl.load(base + 2 * cols[None, :], mask=vmask, other=0.0)
    odd = tl.load(base + 2 * cols[None, :] + 1, mask=vmask, other=0.0)
    return even.to(tl.bfloat16), odd.to(tl.bfloat16)


@triton.jit
def _qsa_fp4_split_kernel(
    Q,
    KC,
    VC,
    KS,
    VS,
    REQ_TO_TOKEN,
    ROW_REQ,
    IDX,
    SEQ_LENS,
    M_OUT,
    L_OUT,
    ACC_OUT,
    scale,
    stride_q_row,
    req_stride,
    idx_stride,
    topk,
    num_splits,
    HEADS_KV: tl.constexpr,
    GROUP: tl.constexpr,
    GROUP_PAD: tl.constexpr,
    D: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    FP4: tl.constexpr,
    PAGE: tl.constexpr,
):
    row = tl.program_id(0)
    kvh = tl.program_id(1)
    split = tl.program_id(2)
    heads_q: tl.constexpr = HEADS_KV * GROUP
    HALF: tl.constexpr = D // 2
    g = tl.arange(0, GROUP_PAD)
    half = tl.arange(0, HALF)
    q_rows = Q + row * stride_q_row + (kvh * GROUP + g)[:, None] * D
    gmask = (g < GROUP)[:, None]
    # Even and odd dimensions pair with the low and high nibble of each code byte.
    q_even = tl.load(q_rows + 2 * half[None, :], mask=gmask, other=0.0)
    q_odd = tl.load(q_rows + 2 * half[None, :] + 1, mask=gmask, other=0.0)
    length = tl.load(SEQ_LENS + row)
    req = tl.load(ROW_REQ + row).to(tl.int64)

    m_i = tl.full((GROUP_PAD,), float("-inf"), tl.float32)
    l_i = tl.zeros((GROUP_PAD,), tl.float32)
    acc_even = tl.zeros((GROUP_PAD, HALF), tl.float32)
    acc_odd = tl.zeros((GROUP_PAD, HALF), tl.float32)
    start = split * CHUNK
    for n0 in range(0, CHUNK, BLOCK_N):
        cols = start + n0 + tl.arange(0, BLOCK_N)
        pos = tl.load(IDX + row * idx_stride + cols, mask=cols < topk, other=-1)
        valid = (pos >= 0) & (pos < length)
        slot = tl.load(
            REQ_TO_TOKEN + req * req_stride + tl.where(valid, pos, 0),
            mask=valid,
            other=0,
        ).to(tl.int64)
        if PAGE == 0:
            kv_row = slot * HEADS_KV + kvh
        else:
            # HND pool [pages, heads_kv, PAGE, D]: a page holds each head's rows together.
            kv_row = ((slot // PAGE) * HEADS_KV + kvh) * PAGE + slot % PAGE
        if FP4:
            k_lo, k_hi = _load_fp4_rows(KC, KS, kv_row, valid, HALF)
        else:
            k_lo, k_hi = _load_bf16_rows(KC, kv_row, valid, HALF)
        s = tl.dot(q_even, tl.trans(k_lo)) + tl.dot(q_odd, tl.trans(k_hi))
        s = tl.where(valid[None, :], s * scale, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp(s - m_safe[:, None])
        alpha = tl.exp(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        if FP4:
            v_lo, v_hi = _load_fp4_rows(VC, VS, kv_row, valid, HALF)
        else:
            v_lo, v_hi = _load_bf16_rows(VC, kv_row, valid, HALF)
        pb = p.to(tl.bfloat16)
        acc_even = acc_even * alpha[:, None] + tl.dot(pb, v_lo)
        acc_odd = acc_odd * alpha[:, None] + tl.dot(pb, v_hi)
        m_i = m_new

    head = kvh * GROUP + g
    base = (row * heads_q + head).to(tl.int64) * num_splits + split
    keep = g < GROUP
    tl.store(M_OUT + base, m_i, mask=keep)
    tl.store(L_OUT + base, l_i, mask=keep)
    out_rows = ACC_OUT + base[:, None] * D
    tl.store(out_rows + 2 * half[None, :], acc_even, mask=keep[:, None])
    tl.store(out_rows + 2 * half[None, :] + 1, acc_odd, mask=keep[:, None])


@triton.jit
def _qsa_fp4_merge_kernel(
    M_OUT,
    L_OUT,
    ACC_OUT,
    OUT,
    num_splits,
    D: tl.constexpr,
    SPLITS_PAD: tl.constexpr,
):
    rh = tl.program_id(0).to(tl.int64)
    s = tl.arange(0, SPLITS_PAD)
    dims = tl.arange(0, D)
    smask = s < num_splits
    m = tl.load(M_OUT + rh * num_splits + s, mask=smask, other=float("-inf"))
    l = tl.load(L_OUT + rh * num_splits + s, mask=smask, other=0.0)
    m_max = tl.max(m, axis=0)
    m_safe = tl.where(m_max == float("-inf"), 0.0, m_max)
    w = tl.where(smask, tl.exp(m - m_safe), 0.0)
    acc = tl.load(
        ACC_OUT + (rh * num_splits + s)[:, None] * D + dims[None, :],
        mask=smask[:, None],
        other=0.0,
    )
    total = tl.sum(w * l, axis=0)
    out = tl.sum(w[:, None] * acc, axis=0) / tl.where(total > 0, total, 1.0)
    tl.store(OUT + rh * D + dims, out.to(OUT.dtype.element_ty))


def qsa_fp4_sparse_decode(
    q: torch.Tensor,
    k_codes: torch.Tensor,
    v_codes: torch.Tensor,
    k_scales: torch.Tensor | None,
    v_scales: torch.Tensor | None,
    req_to_token: torch.Tensor,
    row_requests: torch.Tensor,
    topk_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
    batch_invariant: bool = False,
    workspace: Optional[QsaSparseDecodeWorkspace] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """q [rows, heads_q, D] BF16; an FP4 pool as codes [slots, heads_kv, D/2] uint8
    with scales [slots, heads_kv, D/16] E4M3 bytes, or a BF16 pool [slots, heads_kv,
    D] or HND [pages, heads_kv, page, D] with scales None; topk_indices [rows, topk] int32 logical positions.
    Returns [rows, heads_q, D] in q's dtype. batch_invariant fixes the split size
    so a row's result does not depend on how many rows share the launch."""
    if q.dtype != torch.bfloat16:
        raise ValueError(f"qsa_fp4_sparse_decode needs BF16 queries, got {q.dtype}")
    fp4 = k_scales is not None
    rows, heads_q, dim = q.shape
    hnd = k_codes.dim() == 4
    if hnd and fp4:
        raise ValueError("an FP4 pool must be [slots, heads_kv, D/2]")
    heads_kv = k_codes.shape[1]
    page = k_codes.shape[2] if hnd else 0
    group = heads_q // heads_kv
    topk = topk_indices.shape[1]
    chunk, block_n = _tiling(rows, fp4, batch_invariant)
    num_splits = triton.cdiv(topk, chunk)
    if out is None:
        out = torch.empty_like(q)
    if rows == 0:
        return out
    cap_bytes = (
        _BATCH_INVARIANT_WORKSPACE_CAP_BYTES
        if batch_invariant
        else _DEFAULT_WORKSPACE_CAP_BYTES
    )
    per_row_bytes = max(1, _split_workspace_bytes(1, heads_q, num_splits, dim))
    max_slice_rows = max(1, cap_bytes // per_row_bytes)
    alloc_rows = min(rows, max_slice_rows)
    if workspace is not None:
        m, l, acc = workspace.bind(alloc_rows, heads_q, num_splits, dim, q.device)
    else:
        total_splits = alloc_rows * heads_q * num_splits
        m = torch.empty((total_splits,), dtype=torch.float32, device=q.device)
        l = torch.empty_like(m)
        acc = torch.empty((total_splits, dim), dtype=torch.float32, device=q.device)
    for row_start in range(0, rows, max_slice_rows):
        row_end = min(row_start + max_slice_rows, rows)
        slice_rows = row_end - row_start
        slice_splits = slice_rows * heads_q * num_splits
        _qsa_fp4_split_kernel[(slice_rows, heads_kv, num_splits)](
            q[row_start:row_end],
            k_codes,
            v_codes,
            k_scales if fp4 else k_codes,
            v_scales if fp4 else v_codes,
            req_to_token,
            row_requests[row_start:row_end],
            topk_indices[row_start:row_end],
            seq_lens[row_start:row_end],
            m[:slice_splits],
            l[:slice_splits],
            acc[:slice_splits],
            scale,
            q.stride(0),
            req_to_token.stride(0),
            topk_indices.stride(0),
            topk,
            num_splits,
            HEADS_KV=heads_kv,
            GROUP=group,
            GROUP_PAD=max(16, triton.next_power_of_2(group)),
            D=dim,
            CHUNK=chunk,
            BLOCK_N=block_n,
            FP4=fp4,
            PAGE=page,
            num_warps=4,
        )
        _qsa_fp4_merge_kernel[(slice_rows * heads_q,)](
            m[:slice_splits],
            l[:slice_splits],
            acc[:slice_splits],
            out[row_start:row_end],
            num_splits,
            D=dim,
            SPLITS_PAD=triton.next_power_of_2(num_splits),
            num_warps=4,
        )
    return out
