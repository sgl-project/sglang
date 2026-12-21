# Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Skinny bf16-weight GEMM ``out[M, N] = x[M, K] @ w[N, K]^T`` for M = 1..32.

Low-latency ERNIE 5.5 decode runs the HCA compressor ``wkv_gate`` (bf16 W
[1024, 4096] -> fp32 kv_score) and the target ``lm_head`` (bf16 W [50304, 4096]
-> bf16 logits) at M = T tokens (up to 32). cuBLAS selects nvjet split-K plus a
separate ``splitKreduce`` launch for ``wkv_gate`` and reads ``lm_head`` at lower
HBM bandwidth; this one-launch Triton kernel streams the weight once.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import is_arch_support_pdl

_CONFIGS = {
    (1024, 4096, 16): (32, 256, 4, 4, 3),
    (1024, 4096, 32): (32, 256, 4, 4, 3),
    (192, 4096, 16): (16, 256, 8, 4, 3),
    (192, 4096, 32): (16, 256, 8, 4, 3),
    (50304, 4096, 16): (64, 128, 1, 4, 3),
    (50304, 4096, 32): (64, 128, 1, 4, 3),
}
MAX_M = 32

_WORKSPACE: dict = {}


@triton.jit
def _skinny_gemm_kernel(
    X,
    W,
    OUT,
    WS,
    CNT,
    M,
    SXM,
    SWN,
    SOM,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SPLIT: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    OUT_BF16: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    pn = tl.program_id(0)
    ps = tl.program_id(1)
    KS: tl.constexpr = K // SPLIT
    rn = pn * BN + tl.arange(0, BN)
    rm = tl.arange(0, BM)
    rk = tl.arange(0, BK)
    nmask = rn < N
    w_ptr = W + rn.to(tl.int64)[:, None] * SWN + (ps * KS + rk)[None, :]
    x_ptr = X + rm[:, None] * SXM + (ps * KS + rk)[None, :]
    xmask = rm[:, None] < M
    acc = tl.zeros([BN, BM], dtype=tl.float32)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    for k0 in tl.range(0, KS, BK, num_stages=NUM_STAGES):
        w = tl.load(w_ptr + k0, mask=nmask[:, None], other=0.0)
        x = tl.load(x_ptr + k0, mask=xmask, other=0.0)
        acc = tl.dot(w, tl.trans(x), acc)

    out_ptr = OUT + rm[None, :] * SOM + rn[:, None]
    omask = (rm[None, :] < M) & nmask[:, None]
    if SPLIT == 1:
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        if OUT_BF16:
            tl.store(out_ptr, acc.to(tl.bfloat16), mask=omask)
        else:
            tl.store(out_ptr, acc, mask=omask)
    else:
        tile = (pn * BN + tl.arange(0, BN))[:, None] * BM + rm[None, :]
        tl.store(WS + ps * (N * BM) + tile, acc, mask=nmask[:, None])
        tl.debug_barrier()
        arrived = tl.atomic_add(CNT + pn, 1, sem="acq_rel", scope="gpu")
        if arrived == SPLIT - 1:
            if USE_PDL:
                tl.extra.cuda.gdc_launch_dependents()
            tot = tl.zeros([BN, BM], dtype=tl.float32)
            for s in tl.static_range(SPLIT):
                tot += tl.load(
                    WS + s * (N * BM) + tile,
                    mask=nmask[:, None],
                    other=0.0,
                    cache_modifier=".cg",
                )
            if OUT_BF16:
                tl.store(out_ptr, tot.to(tl.bfloat16), mask=omask)
            else:
                tl.store(out_ptr, tot, mask=omask)
            tl.atomic_xchg(CNT + pn, 0, sem="relaxed", scope="gpu")


def _workspace(device, n, bm, split, bn):
    key = (device, torch.cuda.current_stream(device).cuda_stream, n, bm, split, bn)
    ws = _WORKSPACE.get(key)
    if ws is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        ws = _WORKSPACE[key] = (
            torch.empty(split * n * bm, dtype=torch.float32, device=device),
            torch.zeros(triton.cdiv(n, bn), dtype=torch.int32, device=device),
        )
    return ws


def skinny_config(m: int, n: int, k: int):
    """Return the tuned Triton skinny GEMM config and padded M block size."""
    if not 0 < m <= MAX_M:
        return None
    bm = 16 if m <= 16 else 32
    return _CONFIGS.get((n, k, bm)), bm


def skinny_linear_bf16(
    x: torch.Tensor, w: torch.Tensor, out_dtype: torch.dtype, config=None
) -> Optional[torch.Tensor]:
    """``x @ w.T`` (x [M, K] bf16, w [N, K] bf16) in ``out_dtype`` (fp32 or bf16),
    or None when the shape / layout is not covered (caller keeps cuBLAS)."""
    if x.dim() != 2 or w.dim() != 2 or x.shape[1] != w.shape[1]:
        return None
    if x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16 or not x.is_cuda:
        return None
    if out_dtype not in (torch.float32, torch.bfloat16):
        return None
    if x.stride(-1) != 1 or w.stride(-1) != 1:
        return None
    m, k = x.shape
    n = w.shape[0]
    found = skinny_config(m, n, k)
    if found is None:
        return None
    cfg, bm = found
    if config is not None:
        cfg = config
    if cfg is None:
        return None
    bn, bk, split, warps, stages = cfg
    if k % (split * bk) != 0:
        return None
    if split > 1:
        found = _workspace(x.device, n, bm, split, bn)
        if found is None:
            return None
        ws, cnt = found
    out = torch.empty((m, n), dtype=out_dtype, device=x.device)
    if split == 1:
        ws = cnt = out
    use_pdl = is_arch_support_pdl()
    _skinny_gemm_kernel[(triton.cdiv(n, bn), split)](
        x,
        w,
        out,
        ws,
        cnt,
        m,
        x.stride(0),
        w.stride(0),
        out.stride(0),
        N=n,
        K=k,
        BM=bm,
        BN=bn,
        BK=bk,
        SPLIT=split,
        NUM_STAGES=stages,
        OUT_BF16=out_dtype == torch.bfloat16,
        USE_PDL=use_pdl,
        num_warps=warps,
        launch_pdl=use_pdl,
    )
    return out
