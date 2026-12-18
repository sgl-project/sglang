# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""SGLANG_Q38_GDN_VERIFY_CONV_EPILOGUE: the verify conv runs as the epilogue of the GDN in_proj (mid_mm_conv_bf16), which saves
the raw verify rows to xsave and writes no conv window; the commit rebuilds the accepted conv windows from xsave and
the pool here. TRT-LLM's gdn_conv_lean promote_x (qwen4_exp ops/ssm/gdn_conv_lean.py, TRT 96033e95, Apache-2.0)
without its replay bookkeeping, with separate source and destination slots for the radix track target."""
import functools
import os

import torch
import triton
import triton.language as tl

GDN_VERIFY_CONV_EPILOGUE = os.environ.get("SGLANG_Q38_GDN_VERIFY_CONV_EPILOGUE", "0") == "1"
# Padded verify rows the epilogue serves; outside this range the stock in_proj + conv is faster.
# DEPSTACK3: SGLANG_Q38_GDN_VERIFY_CONV_EPI_ROWS=LO-HI overrides it (FOLD1 epif wins at 64 rows, loses at 96).
_MIN_ROWS, _MAX_ROWS = (int(x) for x in (os.environ.get("SGLANG_Q38_GDN_VERIFY_CONV_EPI_ROWS", "") or "17-48").split("-"))
BLOCK_N = 2048


@functools.lru_cache(maxsize=None)
def verify_conv_epilogue_rows_ok(m: int, draft: int) -> bool:
    from sglang.kernels.ops.gemm.mid_rows import mid_plan

    mp = mid_plan(m, 16480, 2560)
    return _MIN_ROWS <= m <= _MAX_ROWS and m % draft == 0 and mp is not None and mp[1].ks == 1


@triton.jit
def _promote_x_kernel(xs_ptr, pool_ptr, step_ptr, src_ptr, dst_ptr, num_gens, num_slots, xs_s_layer, pool_s_layer,
                      pool_s_slot, C: tl.constexpr, T: tl.constexpr, SKIP_AS_ALL: tl.constexpr, BLOCK: tl.constexpr):
    pair = tl.program_id(0)
    tile = tl.program_id(1)
    layer = (pair // num_gens).to(tl.int64)
    g = pair % num_gens
    k = tl.load(step_ptr + g).to(tl.int32) + 1
    if SKIP_AS_ALL:
        # the stock verify conv already left the all-accepted window in a live slot the commit then skips
        k = tl.where(k <= 0, T, k)
    elif k <= 0:
        return
    dst = tl.load(dst_ptr + g).to(tl.int64)
    src = tl.load(src_ptr + g).to(tl.int64)
    if (dst < 0) | (dst >= num_slots) | (src < 0) | (src >= num_slots):
        return
    feats = tile * BLOCK + tl.arange(0, BLOCK)
    live = feats < C
    sbase = pool_ptr + layer * pool_s_layer + src * pool_s_slot + feats * 3
    dbase = pool_ptr + layer * pool_s_layer + dst * pool_s_slot + feats * 3
    xbase = xs_ptr + layer * xs_s_layer + (g.to(tl.int64) * T) * C + feats
    # new window = elements k, k+1, k+2 of [pool[src, :, 0:3], xsave rows 0..T-1]; all loads before the stores
    e0 = k
    e1 = k + 1
    p0 = tl.load(sbase + tl.minimum(e0, 2), mask=live & (e0 < 3), other=0.0)
    x0 = tl.load(xbase + tl.maximum(e0 - 3, 0).to(tl.int64) * C, mask=live & (e0 >= 3), other=0.0)
    p1 = tl.load(sbase + tl.minimum(e1, 2), mask=live & (e1 < 3), other=0.0)
    x1 = tl.load(xbase + tl.maximum(e1 - 3, 0).to(tl.int64) * C, mask=live & (e1 >= 3), other=0.0)
    x2 = tl.load(xbase + (k - 1).to(tl.int64) * C, mask=live)
    tl.store(dbase, tl.where(e0 < 3, p0, x0), mask=live)
    tl.store(dbase + 1, tl.where(e1 < 3, p1, x1), mask=live)
    tl.store(dbase + 2, x2, mask=live)


def promote_x(pool: torch.Tensor, xsave: torch.Tensor, src_slots: torch.Tensor, dst_slots: torch.Tensor,
              steps: torch.Tensor, skip_as_all: bool = False) -> None:
    """pool[l, dst_slots[g]] <- the conv window after accepted step steps[g] of request g (batch row g of xsave),
    over the pre-verify window pool[l, src_slots[g]]; as fused_conv_window_scatter_with_mask, rows with a step < 0
    or a slot outside the pool are skipped (skip_as_all, the live slots: a step < 0 promotes all T rows, the window the
    stock verify conv leaves in the pool). pool [layers, slots, C, 3] contiguous; xsave [layers, rows, T, C]."""
    layers, num_slots, c, w = pool.shape
    assert w == 3 and pool.stride(2) == 3 and pool.stride(3) == 1
    assert xsave.is_contiguous() and xsave.shape[0] == layers and xsave.shape[3] == c
    n = steps.shape[0]
    if n == 0:
        return
    assert n <= xsave.shape[1] and src_slots.shape[0] >= n and dst_slots.shape[0] >= n
    _promote_x_kernel[(layers * n, triton.cdiv(c, BLOCK_N))](
        xsave, pool, steps.contiguous(), src_slots.contiguous(), dst_slots.contiguous(), n, num_slots,
        xsave.stride(0), pool.stride(0), pool.stride(1), C=c, T=xsave.shape[2], SKIP_AS_ALL=skip_as_all, BLOCK=BLOCK_N, num_warps=4)
