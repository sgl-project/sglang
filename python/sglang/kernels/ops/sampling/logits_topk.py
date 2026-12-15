"""Sorted top-k of wide logits rows in one read of the logits (SGLANG_Q38_LOGIT_TOPK).

Order: a NaN ranks above every number (the first NaN first), then larger values, and equal values
(-0.0 == +0.0 included) go to the lower index: ATen's ``ArgMaxOps`` order, so column 0 is
``torch.argmax`` bit for bit, and the result equals a stable descending sort's first k columns.
Values are exact copies of the input (FP32, BF16 or FP16), ids int64.

Two launches, no host sync, CUDA-graph capturable:
  1. chunk filter, grid (rows, chunks of G * GS): a chunk is a [GS, G] tile whose column g holds
     elements g, g + G, ... (strided, so a partial last chunk still fills every group). tau = the
     k-th largest of the G group maxima; k groups hold an element >= tau, so every element of the
     chunk's top-k is >= tau. The elements >= tau (about k + a few on real logits) go to CAPC slots;
     a chunk with more (ties at tau, masked rows) writes its exact top-k by k reductions instead.
  2. merge, grid (rows,): k reductions over the row's candidate slots in the order above.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.speculative.row_argmax import _argmax_pair

_G = 64  # groups per chunk: the filter's tau is the k-th largest group max, so k <= G
_GS = 128  # elements per group
_CAPC = 64  # candidate slots per chunk
MAX_K = _G


@triton.jit
def _topk_chunk_kernel(
    X,
    SX,
    N,
    CV,
    CI,
    CN,
    S,
    K: tl.constexpr,
    G: tl.constexpr,
    GS: tl.constexpr,
    CAPC: tl.constexpr,
):
    row = tl.program_id(0)
    s = tl.program_id(1)
    jj = tl.arange(0, GS)[:, None]
    gg = tl.arange(0, G)[None, :]
    ix = s * (G * GS) + jj * G + gg
    valid = ix < N
    x = tl.load(X + row.to(tl.int64) * SX + ix, valid, float("-inf")).to(tl.float32)
    # filter key: a NaN ranks above every number
    xf = tl.where(x != x, float("inf"), x)
    xf = tl.where(valid, xf, float("-inf"))
    gsorted = tl.sort(tl.max(xf, axis=0), descending=True)
    tau = tl.max(tl.where(tl.arange(0, G) == K - 1, gsorted, float("-inf")), axis=0)
    keep = (xf >= tau) & valid
    k32 = keep.to(tl.int32)
    rowcnt = tl.sum(k32, axis=1)
    cnt = tl.sum(rowcnt, axis=0)
    slot = (row * S + s) * CAPC
    if cnt <= CAPC:
        pos = (tl.cumsum(rowcnt, axis=0) - rowcnt)[:, None] + (tl.cumsum(k32, axis=1) - k32)
        tl.store(CV + slot + pos, x, keep)
        tl.store(CI + slot + pos, ix, keep)
        tl.store(CN + row * S + s, cnt)
    else:
        v = tl.where(valid, x, float("-inf"))
        i = tl.where(valid, ix, 0x7FFFFFFF)
        for t in range(K):
            bv, bi = tl.reduce((v, i), 1, _argmax_pair)
            bv, bi = tl.reduce((bv, bi), 0, _argmax_pair)
            tl.store(CV + slot + t, bv)
            tl.store(CI + slot + t, bi)
            dead = i == bi
            v = tl.where(dead, float("-inf"), v)
            i = tl.where(dead, 0x7FFFFFFF, i)
        tl.store(CN + row * S + s, cnt * 0 + K)


@triton.jit
def _topk_merge_kernel(
    CV,
    CI,
    CN,
    OV,
    OI,
    S,
    K: tl.constexpr,
    CAPC: tl.constexpr,
    SP: tl.constexpr,
):
    row = tl.program_id(0)
    o = tl.arange(0, SP * CAPC)
    chunk = o // CAPC
    n = tl.load(CN + row * S + chunk, chunk < S, 0)
    live = (o % CAPC) < n
    v = tl.load(CV + row * S * CAPC + o, live, float("-inf"))
    i = tl.load(CI + row * S * CAPC + o, live, 0x7FFFFFFF)
    for t in range(K):
        bv, bi = tl.reduce((v, i), 0, _argmax_pair)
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
        and x.shape[1] >= k
        and x.shape[1] < 2**31 - _G * _GS
    )


def logits_topk(
    x: torch.Tensor,
    k: int,
    *,
    num_warps: int = 8,
    merge_warps: int = 8,
    gs: int = _GS,
    capc: int = _CAPC,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(values [rows, k] in x's dtype, ids [rows, k] int64): each row's k largest in the order of
    the module docstring. x: [rows, vocab] on CUDA (a strided view is copied)."""
    assert logits_topk_applies(x, k), (tuple(x.shape), x.dtype, k)
    if x.stride(1) != 1:
        x = x.contiguous()
    rows, n = x.shape
    out_v = torch.empty((rows, k), dtype=x.dtype, device=x.device)
    out_i = torch.empty((rows, k), dtype=torch.int64, device=x.device)
    if rows == 0:
        return out_v, out_i
    chunks = triton.cdiv(n, _G * gs)
    cand_v = torch.empty((rows * chunks * capc,), dtype=torch.float32, device=x.device)
    cand_i = torch.empty((rows * chunks * capc,), dtype=torch.int32, device=x.device)
    cand_n = torch.empty((rows * chunks,), dtype=torch.int32, device=x.device)
    _topk_chunk_kernel[(rows, chunks)](
        x, x.stride(0), n, cand_v, cand_i, cand_n, chunks,
        K=k, G=_G, GS=gs, CAPC=capc, num_warps=num_warps,
    )
    _topk_merge_kernel[(rows,)](
        cand_v, cand_i, cand_n, out_v, out_i, chunks,
        K=k, CAPC=capc, SP=triton.next_power_of_2(chunks), num_warps=merge_warps,
    )
    return out_v, out_i
