# SPDX-License-Identifier: Apache-2.0
"""Merge the three SSA2 partitions in log space and undo query sorting."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

if TYPE_CHECKING:
    from sglang.kernels.kda_kernels.ssa2 import SSA2Plan


@triton.jit
def _merge(
    Selected,
    SelectedLSE,
    Missed,
    MissedLSE,
    Context,
    ContextLSE,
    Order,
    QInt8,
    QScale,
    KMean,
    Sinks,
    Output,
    N: tl.constexpr,
    SH: tl.constexpr,
    SN: tl.constexpr,
    LH: tl.constexpr,
    LN: tl.constexpr,
    CH: tl.constexpr,
    CN: tl.constexpr,
    ZH: tl.constexpr,
    ZN: tl.constexpr,
    OH: tl.constexpr,
    ON: tl.constexpr,
    GROUPS: tl.constexpr,
    SCALE: tl.constexpr,
    ROWS: tl.constexpr,
):
    head = tl.program_id(1).to(tl.int64)
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    d = tl.arange(0, 128)
    # The exact and missed outputs are sorted. The dense partition and
    # destination use the original order, including the video prefix offset.
    idx = head * N + row
    dst = tl.load(Order + idx).to(tl.int64)
    sel = tl.load(Selected + head * SH + row[:, None] * SN + d[None, :]).to(tl.float32)
    ls = tl.load(SelectedLSE + head * LH + row * LN)
    if GROUPS:
        # The SM120 quantizer subtracts mean(K). This cancels within a row,
        # but changes its softmax mass relative to the other two partitions.
        q = tl.load(QInt8 + idx[:, None] * 128 + d[None, :]).to(tl.float32)
        scale = tl.load(QScale + head * GROUPS + row // 32)
        mean = tl.load(KMean + head * 128 + d).to(tl.float32)
        ls += tl.sum(q * mean[None, :], 1) * scale * SCALE

    missed = tl.load(Missed + idx[:, None] * 128 + d[None, :]).to(tl.float32)
    lm = tl.load(MissedLSE + idx)
    ctx = tl.load(Context + head * CH + dst[:, None] * CN + d[None, :]).to(tl.float32)
    lc = tl.load(ContextLSE + head * ZH + dst * ZN)
    # FlashAttention can use +inf as the sentinel for an empty row.
    ls = tl.where(ls == float("inf"), -float("inf"), ls)
    lc = tl.where(lc == float("inf"), -float("inf"), lc)
    peak = tl.maximum(tl.maximum(ls, lm), lc)
    if Sinks is not None:
        sink = tl.load(Sinks + head).to(tl.float32)
        peak = tl.maximum(peak, sink)
    peak = tl.where(peak == -float("inf"), 0.0, peak)
    a, b, c = tl.exp(ls - peak), tl.exp(lm - peak), tl.exp(lc - peak)
    total = a + b + c
    if Sinks is not None:
        total += tl.exp(sink - peak)
    total = tl.maximum(total, 1.0e-30)
    out = sel * (a / total)[:, None]
    out += missed * (b / total)[:, None]
    out += ctx * (c / total)[:, None]
    tl.store(Output + head * OH + dst[:, None] * ON + d[None, :], out)


def ssa2_merge(
    selected: torch.Tensor,
    selected_lse: torch.Tensor,
    plan: SSA2Plan,
    context: torch.Tensor,
    context_lse: torch.Tensor,
    out: torch.Tensor,
    *,
    sinks: torch.Tensor | None = None,
    centering: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> None:
    """Combine head-major selected values and token-major context into out.

    Supply sinks only if the dense context excludes them. All LSEs are
    head-major natural logarithms. Each token has exactly one destination.
    """
    heads, n, dim = selected.shape
    if (
        not selected.is_cuda
        or min(heads, n) < 1
        or dim != 128
        or plan.q_order.dtype != torch.int32
        or any(
            x.device != selected.device
            for x in (
                selected_lse,
                plan.missed,
                plan.missed_lse,
                plan.q_order,
                context,
                context_lse,
                out,
            )
        )
        or any(
            x.dtype != torch.float32
            for x in (selected_lse, plan.missed_lse, context_lse)
        )
        or n % 64
        or out.shape != (n, heads, 128)
        or context.shape != out.shape
        or any(
            t.shape != (heads, n)
            for t in (selected_lse, context_lse, plan.q_order, plan.missed_lse)
        )
        or plan.missed.shape != selected.shape
        or any(t.stride(-1) != 1 for t in (selected, context, out))
        or not all(
            t.is_contiguous() for t in (plan.missed, plan.missed_lse, plan.q_order)
        )
    ):
        raise ValueError("Invalid SSA2 partition layout")
    if sinks is not None and (
        sinks.device != selected.device
        or sinks.shape != (heads,)
        or not sinks.is_contiguous()
    ):
        raise ValueError("Expected one contiguous sink logit per head")
    qi, qs, km = centering if centering is not None else (None, None, None)
    if centering is not None and (
        any(t.device != selected.device for t in centering)
        or qi.shape != (1, heads, n, 128)
        or qs.shape != (1, heads, triton.cdiv(n, 128) * 4)
        or km.shape != (1, heads, 128)
        or not all(x.is_contiguous() for x in centering)
    ):
        raise ValueError("Invalid SSA2 key-centering operands")
    rows = 16
    with torch.cuda.device(selected.device):
        _merge[(n // rows, heads)](
            selected,
            selected_lse,
            plan.missed,
            plan.missed_lse,
            context,
            context_lse,
            plan.q_order,
            qi,
            qs,
            km,
            sinks,
            out,
            n,
            selected.stride(0),
            selected.stride(1),
            *selected_lse.stride(),
            context.stride(1),
            context.stride(0),
            *context_lse.stride(),
            out.stride(1),
            out.stride(0),
            qs.shape[-1] if qs is not None else 0,
            128**-0.5,
            rows,
        )
