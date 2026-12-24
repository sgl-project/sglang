"""Triton attention-residual aggregation for Kimi-K3 on ROCm.

The HIP counterpart of attn_res.py: same aggregation point (score the bank rows
against the current prefix, softmax, weighted sum, output RMSNorm), one launch,
but built for a GPU with no TMA and no tcgen05. See _agg_kernel for why the
shape differs so much from the SM100 kernel's.
"""

from __future__ import annotations

import os
from functools import cache
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.utils import is_gfx95_supported


@cache_once
def _attn_res_gfx950_module():
    return load_jit(
        "attn_res_gfx950",
        cuda_files=["attention/attn_res_gfx950.cuh"],
        cuda_wrappers=[("run", "AttnResGfx950Kernel::run")],
        extra_cuda_cflags=["-O3"],
    )


def _use_attn_res_gfx950_hip(
    prefix_sum: torch.Tensor,
    bank: torch.Tensor,
    cw: torch.Tensor,
    ow: Optional[torch.Tensor],
    out: torch.Tensor,
    nvb: int,
    addend: Optional[torch.Tensor],
    prefix_out: Optional[torch.Tensor],
) -> bool:
    """Use native gfx950 streaming non-temporal HIP kernel for H=7168 prefill/large-batch."""
    # Keep Triton as the reference path unless native HIP is explicitly requested.
    if os.environ.get("SGLANG_ROCM_ATTN_RES_HIP", "0") != "1":
        return False
    if not (
        is_gfx95_supported()
        and prefix_sum.shape[1] == 7168
        and 1 <= nvb <= 8
        and (prefix_sum.shape[0] <= 4096 or nvb >= 5)
        and prefix_sum.dtype == torch.bfloat16
        and bank.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
        and cw.dtype == torch.float32
        and cw.is_contiguous()
        and prefix_sum.stride(-1) == 1
        and bank.stride(-1) == 1
        and out.stride(-1) == 1
        and prefix_sum.stride(0) % 8 == 0
        and bank.stride(0) % 8 == 0
        and bank.stride(1) % 8 == 0
        and out.stride(0) % 8 == 0
        and prefix_sum.data_ptr() % 16 == 0
        and bank.data_ptr() % 16 == 0
        and out.data_ptr() % 16 == 0
    ):
        return False
    if ow is not None and not (
        ow.dtype == torch.bfloat16 and ow.is_contiguous() and ow.data_ptr() % 16 == 0
    ):
        return False
    if addend is not None:
        if prefix_out is None or not (
            addend.dtype == torch.bfloat16
            and prefix_out.dtype == torch.bfloat16
            and addend.stride(-1) == 1
            and prefix_out.stride(-1) == 1
            and addend.stride(0) % 8 == 0
            and prefix_out.stride(0) % 8 == 0
            and addend.data_ptr() % 16 == 0
            and prefix_out.data_ptr() % 16 == 0
        ):
            return False
    return True

# _agg_kernel keeps a next_pow2(nvb) x next_pow2(H) fp32 tile in registers, and
# that is the whole basis of its speed. Past this budget it spills and loses to
# the 2-kernel Triton pipeline it replaces: measured at T=4 on MI355X,
# next_pow2(nvb)=8 is 2.0x faster, 16 is 1.2x, 32 is 0.2x. K3 sits right at the
# limit with H=7168 (one masked tile of 8192) and nvb <= 8.
MAX_REGISTER_TILE: int = 8 * 8192

# gfx950: a bank of more than 4 rows is walked in 2-row tiles. An 8-row tile needs
# 8 warps, which leaves one CTA per CU where 4 warps run two. Measured on MI355X,
# H=7168, against one 8-row tile: a launch at nvb 5..8 takes 0.61-0.79x at
# 560..16384 tokens. Fixed per nvb so that a row's bits do not depend on its batch.
_SINGLE_TILE_ROWS: int = 4
_TILE_ROWS: int = 2


@cache
def supports_attn_res_hip(hidden_size: int, nvb: int) -> bool:
    """Whether this shape fits the register budget. Callers must additionally
    check that they are on ROCm; this is only the shape constraint."""
    return _tile_size(hidden_size, nvb) <= MAX_REGISTER_TILE


def _tile_size(hidden_size: int, nvb: int) -> int:
    return triton.next_power_of_2(max(nvb, 1)) * triton.next_power_of_2(hidden_size)


def _tile_rows(nvb: int) -> int:
    if is_gfx95_supported() and nvb > _SINGLE_TILE_ROWS:
        return _TILE_ROWS
    return triton.next_power_of_2(nvb)


@triton.jit
def _score_tile(
    bank_ptr,  # this token's bank rows
    cw,
    offs_r,  # bank rows of the tile
    offs,
    mask,
    stride_bb,
    score_eps,
    H: tl.constexpr,
    NVB: tl.constexpr,
):
    mask_r = offs_r < NVB
    tile = tl.load(
        bank_ptr + offs_r[:, None] * stride_bb + offs[None, :],
        mask=mask_r[:, None] & mask[None, :],
        other=0.0,
    ).to(tl.float32)
    score = tl.sum(tile * cw[None, :], axis=1) / tl.sqrt(
        tl.sum(tile * tile, axis=1) / H + score_eps
    )
    return tile, score, mask_r


@triton.jit
def _agg_kernel(
    prefix_ptr,  # [T, H]
    addend_ptr,  # [T, H]; the pending residual, or prefix_ptr when not HAS_ADD
    prefix_out_ptr,  # [T, H]; materialized prefix, written when HAS_ADD
    bank_ptr,  # [T, NB, H]
    cw_ptr,  # [H] fp32; score_norm weight * score_proj weight
    ow_ptr,  # [H]; out RMSNorm weight, unread when not APPLY_OUT_NORM
    out_ptr,  # [T, H]
    score_eps,
    out_eps,
    stride_pm,
    stride_am,
    stride_om,
    stride_bm,
    stride_bb,
    stride_o,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NVB: tl.constexpr,
    R_TILE: tl.constexpr,
    HAS_ADD: tl.constexpr,
    WRITE_BANK: tl.constexpr,
    APPLY_OUT_NORM: tl.constexpr,
):
    """One CTA per token: score the NVB+1 rows, softmax, mix, apply the output
    RMSNorm, all in one launch.

    T is the decode batch size, so this runs a handful of CTAs on a 256-CU GPU
    and what binds is the load latency and bandwidth of a *single* CU. That is
    what dictates the shape, and why it is not a port of the SM100 kernel. That
    one's online softmax reads each row once but chains one block-wide reduction
    per row; here each link in that chain costs a full HBM round-trip —
    measured 1.1us/row, dead linear in NVB, because there is no TMA pipeline to
    hide it behind. Scoring the rows as one [R_TILE, BLOCK_H] tile instead puts
    every row's load in flight at once, and keeping that tile in registers lets
    the mix reuse it rather than re-reading the bank, which at one active CU is
    the difference between ~9us and ~12.5us at NVB=8.

    Holding the tile is why NVB is a constexpr and why MAX_REGISTER_TILE caps
    the shape: the register budget is what this trades away. A bank of more
    than R_TILE rows is walked tile by tile, the softmax taken online across
    the tiles (see _tile_rows).

    The prefix row streams through anyway, so the pending residual add and the
    bank snapshot ride along for free — no other program reads bank row NVB, so
    those stores need no synchronization.

    A bank that is one tile takes the global max before exponentiating, which
    makes it bit-comparable to the 2-kernel pipeline rather than to the SM100
    kernel.
    """
    t = tl.program_id(0).to(tl.int64)  # t * stride_bm overflows int32
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H

    # The prefix row is score row NVB, and the only row that needs writing back.
    row = tl.load(prefix_ptr + t * stride_pm + offs, mask=mask, other=0.0)
    if HAS_ADD:
        # Round to the storage dtype before scoring: downstream readers see
        # these bits, so the score has to as well.
        row = (
            row.to(tl.float32)
            + tl.load(addend_ptr + t * stride_am + offs, mask=mask, other=0.0).to(
                tl.float32
            )
        ).to(prefix_out_ptr.dtype.element_ty)
        tl.store(prefix_out_ptr + t * stride_om + offs, row, mask=mask)
    if WRITE_BANK:
        tl.store(bank_ptr + t * stride_bm + NVB * stride_bb + offs, row, mask=mask)
    pv = row.to(tl.float32)

    cw = tl.load(cw_ptr + offs, mask=mask, other=0.0)
    p_score = tl.sum(pv * cw) / tl.sqrt(tl.sum(pv * pv) / H + score_eps)

    bank_t = bank_ptr + t * stride_bm
    offs_r = tl.arange(0, R_TILE)
    if NVB <= R_TILE:
        # The whole bank, in registers: every row's load is in flight at once,
        # and the mix below reuses it instead of going back to HBM.
        tile, b_score, mask_r = _score_tile(
            bank_t, cw, offs_r, offs, mask, stride_bb, score_eps, H, NVB
        )
        m = tl.maximum(tl.max(tl.where(mask_r, b_score, -float("inf"))), p_score)
        b_w = tl.where(mask_r, tl.exp(b_score - m), 0.0)
        p_w = tl.exp(p_score - m)
        inv = 1.0 / (tl.sum(b_w) + p_w)

        acc = pv * (p_w * inv) + tl.sum(b_w[:, None] * inv * tile, axis=0)
    else:
        # acc and z are the mix and its weight sum in units of exp(m), m the
        # largest score so far: each tile rescales them to its own maximum.
        m = p_score
        z = 1.0
        acc = pv
        for r0 in tl.static_range(0, NVB, R_TILE):
            tile, b_score, mask_r = _score_tile(
                bank_t, cw, r0 + offs_r, offs, mask, stride_bb, score_eps, H, NVB
            )
            m_tile = tl.maximum(tl.max(tl.where(mask_r, b_score, -float("inf"))), m)
            decay = tl.exp(m - m_tile)
            b_w = tl.where(mask_r, tl.exp(b_score - m_tile), 0.0)
            acc = acc * decay + tl.sum(b_w[:, None] * tile, axis=0)
            z = z * decay + tl.sum(b_w)
            m = m_tile
        acc = acc * (1.0 / z)

    if APPLY_OUT_NORM:
        scale = 1.0 / tl.sqrt(tl.sum(acc * acc) / H + out_eps)
        ow = tl.load(ow_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        acc = acc * scale * ow
    tl.store(out_ptr + t * stride_o + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


def attn_res_hip(
    prefix_sum: torch.Tensor,
    bank: torch.Tensor,
    cw: torch.Tensor,
    ow: Optional[torch.Tensor],
    out: torch.Tensor,
    nvb: int,
    score_eps: float,
    out_eps: float,
    *,
    addend: Optional[torch.Tensor] = None,
    prefix_out: Optional[torch.Tensor] = None,
    write_prefix: bool = False,
) -> None:
    """Single-kernel attention-residual aggregation for ROCm.

    Restrictions: nvb >= 1, and the shape must pass supports_attn_res_hip().

    Parameters
    ----------
    prefix_sum : [T, H] bf16 — the running prefix, or its first term if addend
                 is given
    bank       : [T, NB, H] bf16 (rows 0..nvb-1 are aggregated)
    cw         : [H] fp32 — precomputed score_norm weight * proj weight
    ow         : [H] output RMSNorm weight, or None to return the pre-norm
                 softmax mixture (the aggregate-stream value)
    out        : [T, H] bf16 output buffer
    nvb        : number of valid bank rows (>= 1)
    score_eps, out_eps : RMSNorm epsilons; unlike the SM100 kernel these need
                 not be equal
    addend     : fold a pending residual add in, so the aggregated prefix is
                 prefix_sum + addend; requires prefix_out
    prefix_out : [T, H] bf16 buffer receiving that materialized prefix
    write_prefix : also snapshot the prefix row into bank[:, nvb, :] (bit-exact
                 copy, fused into the score pass which already has the row in
                 registers); requires NB > nvb
    """
    T, H = prefix_sum.shape
    assert nvb >= 1, "nvb == 0 has nothing to aggregate; the caller must handle it"
    assert supports_attn_res_hip(H, nvb), (
        f"attn_res_hip: register tile {_tile_size(H, nvb)} exceeds "
        f"{MAX_REGISTER_TILE} (H={H}, nvb={nvb})"
    )
    has_add = addend is not None
    assert not has_add or prefix_out is not None, "addend requires prefix_out"

    # Triton needs a real pointer for every argument; the flags decide whether
    # these are ever dereferenced.
    addend_arg = addend if has_add else prefix_sum
    prefix_out_arg = prefix_out if has_add else prefix_sum
    ow_arg = ow if ow is not None else prefix_sum

    if _use_attn_res_gfx950_hip(
        prefix_sum, bank, cw, ow, out, nvb, addend, prefix_out
    ):
        _attn_res_gfx950_module().run(
            prefix_sum,
            addend_arg,
            prefix_out_arg,
            bank,
            cw,
            ow_arg,
            out,
            nvb,
            float(score_eps),
            float(out_eps),
            has_add,
            write_prefix,
            ow is not None,
        )
        return

    ow_arg = ow if ow is not None else cw

    _agg_kernel[(T,)](
        prefix_sum,
        addend_arg,
        prefix_out_arg,
        bank,
        cw,
        ow_arg,
        out,
        score_eps,
        out_eps,
        prefix_sum.stride(0),
        addend_arg.stride(0),
        prefix_out_arg.stride(0),
        bank.stride(0),
        bank.stride(1),
        out.stride(0),
        H=H,
        BLOCK_H=triton.next_power_of_2(H),
        NVB=nvb,
        R_TILE=_tile_rows(nvb),
        HAS_ADD=has_add,
        WRITE_BANK=write_prefix,
        APPLY_OUT_NORM=ow is not None,
        num_warps=4,
    )
