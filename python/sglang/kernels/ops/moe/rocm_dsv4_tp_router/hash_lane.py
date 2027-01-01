# SPDX-License-Identifier: Apache-2.0
"""Hash lane of the DeepSeek-V4 TP router (HashTopK layers): ids tid2eid[input_ids] (6 routed)
+ shared id 384, weights sqrt(softplus(logit)) / sum (sglang's Triton hash top-k numerics) and
shared weight 1 / routed_scaling_factor, plus the MXFP8 quant of x in route_lane's layout, in one
launch. The sort is route_lane's."""

from typing import Tuple

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

N_COLS = 7168
NGRP = N_COLS // 32


@triton.jit
def _hash_route_kernel(
    logits_ptr,
    stride_lm,
    iid_ptr,
    tid_ptr,
    w_ptr,
    ids_ptr,
    M,
    shared_w,
    x_ptr,
    q_ptr,
    s_ptr,
    n_groups,
    n_route_progs,
    TOPK: tl.constexpr,
    NE: tl.constexpr,
    BLOCK_R: tl.constexpr,
    QG: tl.constexpr,
):
    WIDTH: tl.constexpr = TOPK + 1
    pid = tl.program_id(0)
    if pid < n_route_progs:
        rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
        kcol = tl.arange(0, 8)
        rmask = rows < M
        rmask2 = rmask[:, None] & (kcol[None, :] < TOPK)
        tok = tl.load(iid_ptr + rows, mask=rmask, other=0).to(tl.int64)
        eid = tl.load(
            tid_ptr + tok[:, None] * TOPK + kcol[None, :], mask=rmask2, other=0
        ).to(tl.int32)
        lg = tl.load(
            logits_ptr + rows.to(tl.int64)[:, None] * stride_lm + eid,
            mask=rmask2,
            other=0.0,
        ).to(tl.float32)
        sp = tl.maximum(lg, 0.0) + libdevice.log1p(tl.exp(-tl.abs(lg)))
        wt = tl.sqrt(sp)
        wt = tl.where(rmask2, wt, 0.0)
        s = tl.sum(wt, axis=1)
        is_sh = kcol[None, :] == TOPK
        out_w = tl.where(is_sh, shared_w, wt / (s[:, None] + 1e-20))
        out_i = tl.where(is_sh, NE, eid)
        wm = rmask[:, None] & (kcol[None, :] < WIDTH)
        off = rows[:, None] * WIDTH + kcol[None, :]
        tl.store(w_ptr + off, out_w, mask=wm)
        tl.store(ids_ptr + off, out_i, mask=wm)
    else:
        g = (pid - n_route_progs) * QG + tl.arange(0, QG)
        j = tl.arange(0, 32)
        gmask = g < n_groups
        offs = g.to(tl.int64)[:, None] * 32 + j[None, :]
        xv = tl.load(x_ptr + offs, mask=gmask[:, None], other=0.0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(xv), axis=1), 1e-10)
        sf = amax * (1.0 / 448.0)
        bits = sf.to(tl.int32, bitcast=True)
        ex = (bits >> 23) & 0xFF
        ex = tl.where((bits & 0x7FFFFF) != 0, ex + 1, ex)
        qs = ((254 - ex) << 23).to(tl.float32, bitcast=True)
        qv = tl.clamp(xv * qs[:, None], -448.0, 448.0)
        tl.store(q_ptr + offs, qv.to(q_ptr.dtype.element_ty), mask=gmask[:, None])
        tl.store(s_ptr + g, ex.to(tl.uint8), mask=gmask)


def _cfg(M: int) -> Tuple[int, int, int]:
    # (rows per route program, warps, groups per quant program); MI355X. At most 8 rows per
    # warp: with more, tl.sum over the 6 routed weights takes another reduction order than
    # sglang's hash top-k (one row per program) and the weights drift by 1 ulp
    if M > 3072:
        return 32, 4, 128
    if M > 512:
        return 16, 2, 64
    return 8, 1, 64


def hash_route_quant(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    tid2eid: torch.Tensor,
    x: torch.Tensor,
    shared_weight: float,
    num_routed: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(ids [M, topk + 1] i32, weights fp32, a1 [M, 7168] fp8, comp [M, 224] u8 e8m0)."""
    M = logits.shape[0]
    dev = logits.device
    topk = tid2eid.shape[1]
    ids = torch.empty((M, topk + 1), dtype=torch.int32, device=dev)
    w = torch.empty((M, topk + 1), dtype=torch.float32, device=dev)
    a1 = torch.empty((M, N_COLS), dtype=torch.float8_e4m3fn, device=dev)
    comp = torch.empty((M, NGRP), dtype=torch.uint8, device=dev)
    br, nw, qg = _cfg(M)
    n_route = triton.cdiv(M, br)
    n_groups = M * NGRP
    _hash_route_kernel[(n_route + triton.cdiv(n_groups, qg),)](
        logits, logits.stride(0), input_ids, tid2eid, w, ids, M, float(shared_weight),
        x, a1, comp, n_groups, n_route,
        TOPK=topk, NE=num_routed, BLOCK_R=br, QG=qg, num_warps=nw,
    )  # fmt: skip
    return ids, w, a1, comp
