# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TensorRT-LLM's mid-rows bf16 GEMM (vendored from the qwen4_exp modeling_v2 ops) at TRT's DEP8 dispatch plans,
for the 17..256-row decode GEMMs whose weight streams before griddepcontrol.wait. SGLANG_Q38_MID_ROWS_GEMM=1."""
import os

import torch

from .mid_rows_mm import Plan, default_plan, mid_mm_raw, mma_rows

# (rows hi, mpad rule, plan): modeling.py _INPROJ_RELEASE_PLANS (GDN / attention in_proj, K=2560)
_INPROJ = ((64, "op", Plan(1, 8, 5, 2, 16)), (96, "fine", Plan(1, 4, 8, 4, 16)), (128, "op", Plan(1, 4, 6, 4, 16)), (256, "fine", Plan(1, 4, 5, 1, 16)))
# (rows lo, hi, mpad, plan): modeling.py _OUT_PROJ_TABLE (N=2560, K=6144)
_OUT = ((17, 28, 32, Plan(12, 2, 8, 2)), (29, 32, 32, Plan(6, 4, 10, 1)), (33, 36, 48, Plan(6, 4, 10, 1)), (37, 40, 48, Plan(6, 4, 8, 2)),
        (41, 48, 48, Plan(6, 4, 10, 1)), (49, 64, 64, Plan(6, 4, 8, 2)), (65, 80, 80, Plan(6, 4, 4, 2)), (81, 96, 96, Plan(6, 4, 8, 2)),
        (97, 112, 112, Plan(6, 4, 8, 2)), (113, 128, 128, Plan(6, 4, 6, 2)), (129, 144, 144, Plan(6, 4, 6, 2)))
_INPROJ_N = (16480, 14080, 13312)  # GDN in; TRT attn in (qkv + index qk); SGLang attn qkv (index qk is separate)
# in_proj rows up to which mid_rows runs (and the up kernel in front releases early).
INPROJ_MAX_ROWS = int(os.environ.get("SGLANG_Q38_MID_ROWS_INPROJ_MAX_ROWS", "256"))
# Below 17 rows, GDN out_proj from this row count runs TRT's 32-row plan (used with the HC out_proj fold).
_OUT_LO = int(os.environ.get("SGLANG_Q38_MID_ROWS_OUT_MIN_ROWS", "17"))
# The MoE router (N=512; TRT's DEP8 MidMm plan, grid 10x4) and the QSA index qk projection (N=640) on mid_rows at
# every row count; cuBLAS split-K otherwise.
_MID_ROUTER = os.environ.get("SGLANG_Q38_MID_ROWS_ROUTER", "0") == "1"
MID_ROUTER_MAX_ROWS = int(os.environ.get("SGLANG_Q38_MID_ROWS_ROUTER_MAX_ROWS", "256"))


def mid_plan(m: int, n: int, k: int):
    """(mpad, plan) for an [m, k] x [n, k]^T bf16 GEMM, or None where TRT's DEP8 run does not use mid_rows_mm."""
    if _MID_ROUTER and k == 2560 and n in (512, 640) and m <= MID_ROUTER_MAX_ROWS:
        return mma_rows(m), (Plan(10, 4, 4, 0) if n == 512 else default_plan(n, k, m, False))
    if n == 2560 and k == 6144 and _OUT_LO <= m < 17:
        return 32, Plan(6, 4, 10, 1)
    if m < 17:
        return None
    if k == 2560 and n in _INPROJ_N and m <= INPROJ_MAX_ROWS:
        for hi, rule, p in _INPROJ:
            if m <= hi:
                return (mma_rows(m) if rule == "op" else -(-m // 16) * 16), p
    if n == 2560 and k == 6144:
        for lo, hi, mp, p in _OUT:
            if lo <= m <= hi:
                return mp, p
    return None


def mid_gemm(x: torch.Tensor, w: torch.Tensor, mp_plan) -> torch.Tensor:
    return mid_mm_raw(x, w, mp_plan[1], mpad=mp_plan[0], pdl=True)
