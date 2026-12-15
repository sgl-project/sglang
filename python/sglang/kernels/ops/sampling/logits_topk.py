"""Sorted top-k of wide logits rows in about one read of the logits (SGLANG_Q38_LOGIT_TOPK).

Order: a NaN ranks above every number (the first NaN first), then larger values, and equal values
(-0.0 == +0.0 included) go to the lower index: ATen's ``ArgMaxOps`` order, so column 0 is
``torch.argmax`` bit for bit, and the result equals a stable descending sort's first k columns.
Values are exact copies of the input (FP32, BF16 or FP16), ids int64.

Two launches, no host sync, CUDA-graph capturable:
  1. group keys, grid (rows, groups / BG): the max of each 128-element group as an int32 key whose
     signed order is the order above (one streaming read of the row).
  2. select, grid (rows,): tau = the k-th largest group key; exactly k groups are picked (every group
     above tau, then the lowest-index groups at tau). They hold the row's top-k: k elements >= tau
     sit in them, and an element in an unpicked group is <= tau and loses the tie to an element of
     each picked tau group (lower index). k reductions over their k * 128 elements give the result.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.speculative.row_argmax import _argmax_pair

MAX_K = 64
_GW = 128  # elements per group (contiguous)


@triton.jit
def _order_key(x, valid):
    """int32 key whose signed order is the canonical order of the values (NaN highest, -0.0 == +0.0)."""
    x = tl.where(x == 0, 0.0, x)
    b = x.to(tl.int32, bitcast=True)
    key = b ^ ((b >> 31) & 0x7FFFFFFF)
    key = tl.where(x != x, 0x7FFFFFFF, key)
    return tl.where(valid, key, -2147483648)


@triton.jit
def _group_key_max_kernel(X, SX, N, GK, NG, GW: tl.constexpr, BG: tl.constexpr):
    row = tl.program_id(0)
    g = tl.program_id(1) * BG + tl.arange(0, BG)
    ix = g[:, None] * GW + tl.arange(0, GW)[None, :]
    valid = ix < N
    x = tl.load(X + row.to(tl.int64) * SX + ix, valid, float("-inf")).to(tl.float32)
    m = tl.max(_order_key(x, valid), axis=1)
    tl.store(GK + row * NG + g, m, g < NG)


@triton.jit
def _topk_from_groups_kernel(
    X, SX, N, GK, NG, GID, OV, OI,
    K: tl.constexpr, GW: tl.constexpr, NGP: tl.constexpr, CG: tl.constexpr,
):
    row = tl.program_id(0)
    g = tl.arange(0, NGP)
    key = tl.load(GK + row * NG + g, g < NG, -2147483648)
    # tau = the K-th largest group key (ties counted)
    kk = key
    cum = row * 0
    tau = row * 0  # always set below: at least K real groups
    for t in range(K):
        m = tl.max(kk, axis=0)
        c = tl.sum((kk == m).to(tl.int32), axis=0)
        tau = tl.where((cum < K) & (cum + c >= K), m, tau)
        cum = cum + c
        kk = tl.where(kk == m, -2147483648, kk)
    # exactly K groups: every group above tau, then the lowest-index groups at tau
    gt = key > tau
    eq = (key == tau).to(tl.int32)
    n_gt = tl.sum(gt.to(tl.int32), axis=0)
    sel = gt | ((eq == 1) & ((tl.cumsum(eq, axis=0) - eq) < K - n_gt))
    s32 = sel.to(tl.int32)
    pos = tl.cumsum(s32, axis=0) - s32
    tl.store(GID + row * CG + pos, g, sel)
    tl.debug_barrier()
    j = tl.arange(0, CG)
    gid = tl.load(GID + row * CG + j, j < K, 0)
    ix = gid[:, None] * GW + tl.arange(0, GW)[None, :]
    valid = (j < K)[:, None] & (ix < N)
    v = tl.load(X + row.to(tl.int64) * SX + ix, valid, float("-inf")).to(tl.float32)
    v = tl.where(valid, v, float("-inf"))
    i = tl.where(valid, ix, 0x7FFFFFFF)
    for t in range(K):
        bv, bi = tl.reduce((v, i), 1, _argmax_pair)
        bv, bi = tl.reduce((bv, bi), 0, _argmax_pair)
        tl.store(OV + row * K + t, bv.to(OV.dtype.element_ty))
        tl.store(OI + row * K + t, bi.to(tl.int64))
        dead = i == bi
        v = tl.where(dead, float("-inf"), v)
        i = tl.where(dead, 0x7FFFFFFF, i)


def logits_topk_applies(x: torch.Tensor, k: int) -> bool:
    return bool(
        x.is_cuda
        and x.dim() == 2
        and x.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and 1 <= k <= MAX_K
        and k * _GW <= x.shape[1] < 2**31 - _GW
    )


def logits_topk(
    x: torch.Tensor,
    k: int,
    *,
    bg: int = 32,
    warps_a: int = 4,
    warps_b: int = 0,
    stage: str = "ab",
) -> tuple[torch.Tensor, torch.Tensor]:
    """(values [rows, k] in x's dtype, ids [rows, k] int64): each row's k largest in the order of
    the module docstring. x: [rows, vocab] on CUDA (a strided view is copied).
    stage="a" / "b" runs one pass only (benchmark use)."""
    assert logits_topk_applies(x, k), (tuple(x.shape), x.dtype, k)
    if x.stride(1) != 1:
        x = x.contiguous()
    rows, n = x.shape
    out_v = torch.empty((rows, k), dtype=x.dtype, device=x.device)
    out_i = torch.empty((rows, k), dtype=torch.int64, device=x.device)
    if rows == 0:
        return out_v, out_i
    ng = triton.cdiv(n, _GW)
    cg = triton.next_power_of_2(k)
    gk = torch.empty((rows * ng,), dtype=torch.int32, device=x.device)
    gid = torch.empty((rows * cg,), dtype=torch.int32, device=x.device)
    if "a" in stage:
        _group_key_max_kernel[(rows, triton.cdiv(ng, bg))](x, x.stride(0), n, gk, ng, GW=_GW, BG=bg, num_warps=warps_a)
    if "b" in stage:
        _topk_from_groups_kernel[(rows,)](
            x, x.stride(0), n, gk, ng, gid, out_v, out_i,
            K=k, GW=_GW, NGP=triton.next_power_of_2(ng), CG=cg, num_warps=warps_b or (8 if rows <= 212 else 4),
        )
    return out_v, out_i
