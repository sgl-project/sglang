"""RMSNorm with the MXFP8 epilogue of ``ops.quantization.mxfp8_epilogue``."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.kernels.ops.quantization.mxfp8_epilogue import mxfp8_epilogue


@triton.jit
def _sumsq_8warp_order(v):
    """``tl.sum(v * v, 0)`` of a 2048-element row in the order 8 warps reduce it
    (8 contiguous elements per thread, warp butterfly 16..1, then warps 4, 2, 1),
    spelled out as size-2 reductions: each is one add per output, so fewer warps
    produce the same bits."""
    # warp, lane bits 16..1, element bits 4, 2, 1
    sq = tl.reshape(v * v, (8, 2, 2, 2, 2, 2, 2, 2, 2))
    sq = tl.sum(sq, 7)  # (e0 + e2), (e1 + e3), (e4 + e6), (e5 + e7)
    sq = tl.sum(sq, 6)  # even / odd halves
    sq = tl.sum(sq, 6)  # thread total
    for _ in tl.static_range(5):  # lane butterfly 16, 8, 4, 2, 1
        sq = tl.sum(sq, 1)
    sq = tl.reshape(sq, (2, 2, 2))  # warps 4, 2, 1
    for _ in tl.static_range(3):
        sq = tl.sum(sq, 0)
    return sq


@triton.jit
def _rmsnorm_mxfp8_kernel(
    X,
    W,
    SCALE,
    Y,
    Q,
    S,
    SX: tl.constexpr,
    M,
    K: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
    GROUPS: tl.constexpr,
    ORDER_8WARP: tl.constexpr,
    HAS_SCALE: tl.constexpr = False,
    STORE_Y: tl.constexpr = True,
    USE_GDC: tl.constexpr = False,
):
    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0)
    if row < M:
        row_i64 = row.to(tl.int64)
        h = tl.arange(0, BLOCK)
        mask = h < K
        weight = tl.load(W + h, mask, 0).to(tl.float32)
        v = tl.load(X + row_i64 * SX + h, mask, 0).to(tl.float32)
        if ORDER_8WARP:
            ss = _sumsq_8warp_order(v)
        else:
            ss = tl.sum(v * v, 0)
        inv = tl.rsqrt(ss / K + EPS)
        y = (v * inv * weight).to(tl.bfloat16)
        if HAS_SCALE:
            mod = tl.load(SCALE + h, mask, 0).to(tl.bfloat16)
            one_plus = (mod.to(tl.float32) + 1.0).to(tl.bfloat16)
            y = (y.to(tl.float32) * one_plus.to(tl.float32)).to(tl.bfloat16)
        if STORE_Y:
            tl.store(Y + row_i64 * K + h, y, mask)
        mxfp8_epilogue(y, row_i64, Q, S, K, BLOCK, GROUPS, 0, GROUPS)
    else:
        # Padding scale entries are disjoint from the live rows above.
        last = (tl.cdiv(M, 128) - 1) * 128
        local = (row - M) * 512 + tl.arange(0, 512)
        pad_row = last + ((local // 4) % 4) * 32 + ((local // 16) % 32)
        tl.store(
            S + last.to(tl.int64) * GROUPS + local,
            0,
            (local < GROUPS * 128) & (pad_row >= M),
        )


def _num_warps(m: int, block: int) -> int:
    # 8 warps leave 3 of them fully masked at k=1280; 2 warps with the 8-warp
    # sum order spelled out give the same bits and pay once the grid is deep.
    return 2 if block == 2048 and m >= 1024 else 8


def rmsnorm_mxfp8(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    scale: torch.Tensor | None = None,
    return_bf16: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """RMSNorm (optionally multiplied by ``1 + scale``) returning ``(y_bf16 | None, y_q, y_sf)``."""
    lead = x.shape[:-1]
    k = x.shape[-1]
    x2 = x.reshape(-1, k) if x.ndim > 2 else x
    m = x2.shape[0]
    assert k % 128 == 0
    assert x2.dtype == weight.dtype == torch.bfloat16 and x2.stride(1) == 1
    if scale is not None:
        assert scale.dtype == torch.bfloat16 and scale.numel() == k
        scale = scale.reshape(k).contiguous()
    y = (
        torch.empty_like(x2, memory_format=torch.contiguous_format)
        if return_bf16
        else None
    )
    q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty(
        (k // 32) * triton.cdiv(m, 128) * 128, dtype=torch.uint8, device=x.device
    )
    if m == 0:
        return (
            y.reshape(*lead, k) if y is not None and x.ndim > 2 else y,
            q.reshape(*lead, k) if x.ndim > 2 else q,
            s,
        )
    block = triton.next_power_of_2(k)
    num_warps = _num_warps(m, block)
    pdl_kwargs = {"USE_GDC": True, "launch_pdl": True} if is_arch_support_pdl() else {}
    with torch.get_device_module().device(x.device):
        _rmsnorm_mxfp8_kernel[(m + triton.cdiv((k // 32) * 128, 512),)](
            x2,
            weight,
            scale if scale is not None else weight,
            y if y is not None else q,
            q,
            s,
            SX=x2.stride(0),
            M=m,
            K=k,
            EPS=eps,
            BLOCK=block,
            GROUPS=k // 32,
            ORDER_8WARP=num_warps != 8,
            HAS_SCALE=scale is not None,
            STORE_Y=return_bf16,
            num_warps=num_warps,
            enable_fp_fusion=False,
            **pdl_kwargs,
        )
    return (
        y.reshape(*lead, k) if y is not None and x.ndim > 2 else y,
        q.reshape(*lead, k) if x.ndim > 2 else q,
        s,
    )
