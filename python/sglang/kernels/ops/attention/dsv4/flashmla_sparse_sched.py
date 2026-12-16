"""Tile-scheduler metadata for the FlashMLA SM90 sparse decode kernel.

FlashMLA's get_mla_metadata_kernel runs its greedy split on one thread
(~16-40 us per call on H20, 3-4 calls per decode step) and charges every
split piece 5 blocks of overhead, which on H20 (MMA-bound, ~5 us per 64-token
block) can leave SMs idle: 48 rows x 10 blocks run on 48 of 78 SMs. The JIT
kernel (csrc/deepseek_v4/flashmla_sparse_sched.cuh) runs the same greedy for a
few candidate overheads, one warp each, scores each schedule with a cost
model fitted on H20 and writes the best; candidates (5,) is the stock
schedule bit for bit.
"""

from __future__ import annotations

import functools
import os
from typing import TYPE_CHECKING, Optional, Sequence, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.environ import envs

from .utils import make_name

if TYPE_CHECKING:
    from tvm_ffi.module import Module

SCHED_META_INTS = 8
STOCK_OVERHEAD = 5
# Cost model in 0.1 us: per 64-token block, per piece, per split piece, once
# if any request splits. Fitted on H20 to FlashMLA sparse decode wall times
# (kernel + combine; 6..320 rows, 2..10 blocks/row, uniform, padded and
# random lengths x overheads 0..5; picks the oracle schedule within 0.1%);
# re-fit when the kernel or the GPU changes.
DEFAULT_COST = (50, 20, 20, 40)
DEFAULT_OVERHEADS = (STOCK_OVERHEAD, 3, 2, 1)
# H20 v2 schedule (measured on 78-SM 96GB H20):
# * flash_fwd_mla_combine_kernel takes 6.7 us (67), preventing net-negative SWA
#   2-block and partial-context splits;
# * candidate overhead 0 unlocks 5+5 balanced splits across 72/78 SMs at b=36
#   (360 blocks: max 5 blocks/SM instead of 6 with ov=1..3).
H20_V2_COST = (50, 20, 20, 67)
H20_V2_OVERHEADS = (STOCK_OVERHEAD, 3, 1, 0)
# Tuned H20 cost model: PDL overlaps flash_fwd_mla_combine_kernel down to
# ~0.58 us SOLO (3.31 us sum), so combine penalty 24 (2.4 us) unlocks balanced
# splits (e.g. b=60 Sparse 10->8 blocks/SM, b=48 partial 6->4) that H20_V2_COST (67) rejected.
H20_TUNED_COST = (50, 20, 20, 24)
# Q8KV8 FP8 decode cost model: each 64-token KV block runs ~3.4 us (vs 5.0 us
# BF16 HGMMA), while split requests pay FP32 o_accum + combine (~6.5 us).
# Prevents over-splitting at M_dp=128 (saves ~10.5 us/L vs H20_TUNED_COST).
H20_Q8KV8_COST = (35, 35, 35, 65)
H20_SWA_NOSPLIT_MIN_BATCH = 40
H20_SWA_NOSPLIT_MAX_TOPK = 128
H20_NUM_SM_PARTS = 78
_H20_DEVICES = ("NVIDIA H20", "NVIDIA H20-3e")


def use_h20_mla_sched_v2(device: torch.device) -> bool:
    return (
        os.environ.get("SGLANG_OPT_DSV41_H20_MLA_SCHED_V2", "1") != "0"
        and torch.cuda.get_device_name(device) in _H20_DEVICES
    )


def use_h20_mla_sched_cost_tuned(device: torch.device) -> bool:
    return (
        envs.SGLANG_OPT_DSV41_H20_FLASHMLA_COST_TUNED.get()
        and use_h20_mla_sched_v2(device)
    )


def resolve_h20_mla_sched_cost(
    device: torch.device, *, use_q8kv8_cost: bool = False
) -> Tuple[int, int, int, int]:
    if not use_h20_mla_sched_v2(device):
        return DEFAULT_COST
    if use_q8kv8_cost:
        return H20_Q8KV8_COST
    return H20_TUNED_COST if use_h20_mla_sched_cost_tuned(device) else H20_V2_COST


def can_use_h20_swa_nosplit(
    *,
    b: int,
    topk: int,
    extra_topk: int,
    num_sm_parts: int,
    extra_topk_length: Optional[torch.Tensor],
    device: torch.device,
) -> bool:
    """True when a window_128 SWA/Draft decode step on 78-SM H20 can bypass
    flashmla_sparse_sched_par_kernel and emit the exact 1-req/SM unsplit
    DecodingSchedMeta in one lightweight pass.

    Invariant:
    - extra_topk == 0 and 0 < topk <= 128 => <= 2 64-token KV blocks/row.
    - num_sm_parts == 78 and 40 <= b <= 78 => 2 * b >= 80 > 78, so splitting
      cannot reduce max blocks/SM below 2, while b <= num_sm_parts gives every
      request its own dedicated SM (0 splits, 0 combine, immune to length skew).
    - Reads live topk_length on GPU so meta[q, 3] (end_block_idx) stays exact
      for every active and idle partition (zero UB under variable/padded lengths).
    """
    return (
        envs.SGLANG_OPT_DSV41_H20_FLASHMLA_SWA_NOSPLIT.get()
        and extra_topk == 0
        and extra_topk_length is None
        and 0 < topk <= H20_SWA_NOSPLIT_MAX_TOPK
        and num_sm_parts == H20_NUM_SM_PARTS
        and H20_SWA_NOSPLIT_MIN_BATCH <= b <= num_sm_parts
        and torch.cuda.get_device_name(device) in _H20_DEVICES
    )


@functools.lru_cache(maxsize=1)
def _get_swa_nosplit_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def _flashmla_swa_nosplit_sched_kernel(
        topk_length_ptr,
        meta_ptr,
        num_splits_ptr,
        b,
        num_sm_parts: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        offs = tl.arange(0, BLOCK_P)
        p_mask = offs < num_sm_parts
        active = offs < b
        len_idx = tl.where(active, offs, b - 1)
        seq_len = tl.load(topk_length_ptr + len_idx, mask=p_mask, other=1)
        # Exact mirror of sched_num_blocks (flashmla_sparse_sched.cuh:58-69):
        # s = topk_length[i]; if s == 0: s = 1; last = max(s - 1, 0); nb = last // 64 + 1.
        nb = (tl.maximum(seq_len, 1) - 1) // 64 + 1
        begin_req = tl.where(active, offs, b).to(tl.int32)
        end_req = tl.where(active, offs, b - 1).to(tl.int32)
        zero = tl.zeros([BLOCK_P], dtype=tl.int32)
        base = offs * 8
        tl.store(meta_ptr + base + 0, begin_req, mask=p_mask)
        tl.store(meta_ptr + base + 1, end_req, mask=p_mask)
        tl.store(meta_ptr + base + 2, zero, mask=p_mask)
        tl.store(meta_ptr + base + 3, nb.to(tl.int32), mask=p_mask)
        tl.store(meta_ptr + base + 4, zero, mask=p_mask)
        tl.store(meta_ptr + base + 5, zero, mask=p_mask)
        tl.store(meta_ptr + base + 6, zero, mask=p_mask)
        tl.store(meta_ptr + base + 7, zero, mask=p_mask)
        s_mask = offs <= b
        tl.store(num_splits_ptr + offs, offs.to(tl.int32), mask=s_mask)

    return _flashmla_swa_nosplit_sched_kernel


@functools.lru_cache(maxsize=1)
def _get_swa_nosplit_skip_ghost_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def _flashmla_swa_nosplit_sched_skip_ghost_kernel(
        topk_length_ptr,
        live_num_tokens_ptr,
        meta_ptr,
        num_splits_ptr,
        b,
        num_sm_parts: tl.constexpr,
        BLOCK_P: tl.constexpr,
        HAS_LIVE: tl.constexpr,
    ):
        offs = tl.arange(0, BLOCK_P)
        p_mask = offs < num_sm_parts
        limit = b
        if HAS_LIVE:
            lv = tl.load(live_num_tokens_ptr).to(tl.int32)
            limit = tl.where((lv >= 0) & (lv < b), lv, b)
        in_limit = offs < limit
        seq_len_scan = tl.load(topk_length_ptr + offs, mask=in_limit, other=0).to(
            tl.int32
        )
        b_eff = tl.max(tl.where(in_limit & (seq_len_scan > 0), offs + 1, 0), axis=0)
        has_live = b_eff > 0
        active = offs < b_eff
        last_idx = tl.maximum(b_eff - 1, 0)
        len_idx = tl.where(active, offs, last_idx)
        seq_len = tl.load(
            topk_length_ptr + len_idx, mask=p_mask & has_live, other=1
        ).to(tl.int32)
        nb = tl.where(has_live, (tl.maximum(seq_len, 1) - 1) // 64 + 1, 0)
        begin_req = tl.where(has_live, tl.where(active, offs, b_eff), 0).to(tl.int32)
        end_req = tl.where(has_live, tl.where(active, offs, b_eff - 1), -1).to(tl.int32)
        zero = tl.zeros([BLOCK_P], dtype=tl.int32)
        base = offs * 8
        tl.store(meta_ptr + base + 0, begin_req, mask=p_mask)
        tl.store(meta_ptr + base + 1, end_req, mask=p_mask)
        tl.store(meta_ptr + base + 2, zero, mask=p_mask)
        tl.store(meta_ptr + base + 3, nb.to(tl.int32), mask=p_mask)
        tl.store(meta_ptr + base + 4, zero, mask=p_mask)
        tl.store(meta_ptr + base + 5, zero, mask=p_mask)
        tl.store(meta_ptr + base + 6, zero, mask=p_mask)
        tl.store(meta_ptr + base + 7, zero, mask=p_mask)
        s_mask = offs <= b
        splits_val = tl.minimum(offs, b_eff).to(tl.int32)
        tl.store(num_splits_ptr + offs, splits_val, mask=s_mask)

    return _flashmla_swa_nosplit_sched_skip_ghost_kernel


def flashmla_swa_nosplit_sched_meta(
    *,
    topk_length: torch.Tensor,
    num_sm_parts: int,
    skip_ghost_rows: bool = False,
    live_num_tokens: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Emit exact 1-req/SM unsplit DecodingSchedMeta ([num_sm_parts, 8] int32)
    and num_splits ([b + 1] int32 = [0..b]) reading live topk_length."""
    b = topk_length.shape[0]
    assert topk_length.dtype == torch.int32, (
        f"topk_length must be torch.int32, got {topk_length.dtype}"
    )
    assert 1 <= b <= num_sm_parts, (b, num_sm_parts)
    device = topk_length.device
    if topk_length.is_cuda:
        meta = torch.empty(
            (num_sm_parts, SCHED_META_INTS), dtype=torch.int32, device=device
        )
        num_splits = torch.empty((b + 1,), dtype=torch.int32, device=device)
        block_p = 1 << (max(num_sm_parts, b + 1) - 1).bit_length()
        if skip_ghost_rows:
            has_live = live_num_tokens is not None
            live_arg = (
                live_num_tokens.to(dtype=torch.int32).reshape(1).contiguous()
                if has_live
                else topk_length
            )
            _get_swa_nosplit_skip_ghost_kernel()[(1,)](
                topk_length.contiguous(),
                live_arg,
                meta,
                num_splits,
                b,
                num_sm_parts=num_sm_parts,
                BLOCK_P=block_p,
                HAS_LIVE=has_live,
                num_warps=2,
            )
        else:
            _get_swa_nosplit_kernel()[(1,)](
                topk_length.contiguous(),
                meta,
                num_splits,
                b,
                num_sm_parts=num_sm_parts,
                BLOCK_P=block_p,
                num_warps=2,
            )
        return meta, num_splits
    meta = torch.zeros(
        (num_sm_parts, SCHED_META_INTS), dtype=torch.int32, device=device
    )
    if skip_ghost_rows:
        limit = b
        if live_num_tokens is not None:
            lv = int(live_num_tokens.item())
            if 0 <= lv < limit:
                limit = lv
        live_mask = topk_length[:limit] > 0
        b_eff = int(torch.nonzero(live_mask, as_tuple=False)[-1].item()) + 1 if live_mask.any() else 0
        if b_eff == 0:
            meta[:, 0] = 0
            meta[:, 1] = -1
            return meta, torch.zeros((b + 1,), dtype=torch.int32, device=device)
        num_splits = torch.arange(b + 1, dtype=torch.int32, device=device).clamp_max(b_eff)
        nb = (topk_length[:b_eff].to(torch.int32).clamp_min(1) - 1) // 64 + 1
        req = torch.arange(b_eff, dtype=torch.int32, device=device)
        meta[:b_eff, 0] = req
        meta[:b_eff, 1] = req
        meta[:b_eff, 3] = nb
        if b_eff < num_sm_parts:
            meta[b_eff:, 0] = b_eff
            meta[b_eff:, 1] = b_eff - 1
            meta[b_eff:, 3] = nb[b_eff - 1]
        return meta, num_splits
    num_splits = torch.arange(b + 1, dtype=torch.int32, device=device)
    nb = (topk_length.to(torch.int32).clamp_min(1) - 1) // 64 + 1
    req = torch.arange(b, dtype=torch.int32, device=device)
    meta[:b, 0] = req
    meta[:b, 1] = req
    meta[:b, 3] = nb
    if b < num_sm_parts:
        meta[b:, 0] = b
        meta[b:, 1] = b - 1
        meta[b:, 3] = nb[b - 1]
    return meta, num_splits


@cache_once
def _jit_module() -> Module:
    return load_jit(
        make_name("flashmla_sparse_sched"),
        cuda_files=["deepseek_v4/flashmla_sparse_sched.cuh"],
        cuda_wrappers=[("run", "FlashMLASparseSchedKernel::run")],
        extra_cuda_cflags=["-O3"],
    )


@cache_once
def _jit_module_skip_ghost() -> Module:
    return load_jit(
        make_name("flashmla_sparse_sched_skip_ghost"),
        cuda_files=["deepseek_v4/flashmla_sparse_sched.cuh"],
        cuda_wrappers=[("run", "FlashMLASparseSchedKernel::run_skip_ghost")],
        extra_cuda_cflags=["-O3"],
    )


def flashmla_sparse_sched_meta(
    *,
    topk_length: torch.Tensor,
    extra_topk_length: Optional[torch.Tensor],
    topk: int,
    extra_topk: int,
    num_sm_parts: int,
    overheads: Optional[Sequence[int]] = None,
    cost: Optional[Tuple[int, int, int, int]] = None,
    per_part: bool = False,
    skip_ghost_rows: Optional[bool] = None,
    live_num_tokens: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """(tile_scheduler_metadata [num_sm_parts, 8], num_splits [b + 1]) int32
    for flash_mla_with_kvcache sparse decode with s_q = 1. topk_length [b]
    int32 is required; extra_topk = 0 means no extra KV cache. On ties the
    earlier candidate wins, so list the stock overhead first. per_part walks
    the greedy one partition per step (same output, fewer serial steps)."""
    device = topk_length.device
    b = topk_length.shape[0]
    use_skip_ghost = (
        envs.SGLANG_OPT_DSV41_FLASHMLA_SKIP_GHOST_ROWS.get()
        if skip_ghost_rows is None
        else bool(skip_ghost_rows)
    )
    if (
        overheads is None
        and cost is None
        and can_use_h20_swa_nosplit(
            b=b,
            topk=topk,
            extra_topk=extra_topk,
            num_sm_parts=num_sm_parts,
            extra_topk_length=extra_topk_length,
            device=device,
        )
    ):
        return flashmla_swa_nosplit_sched_meta(
            topk_length=topk_length,
            num_sm_parts=num_sm_parts,
            skip_ghost_rows=use_skip_ghost,
            live_num_tokens=live_num_tokens if use_skip_ghost else None,
        )
    if overheads is None or cost is None:
        v2 = use_h20_mla_sched_v2(device)
        if overheads is None:
            overheads = H20_V2_OVERHEADS if v2 else DEFAULT_OVERHEADS
        if cost is None:
            cost = resolve_h20_mla_sched_cost(device)
    assert 1 <= len(overheads) <= 4
    meta = torch.empty(
        (num_sm_parts, SCHED_META_INTS), dtype=torch.int32, device=device
    )
    num_splits = torch.empty((b + 1,), dtype=torch.int32, device=device)
    ovs = list(overheads) + [STOCK_OVERHEAD] * (4 - len(overheads))
    if use_skip_ghost:
        has_live = live_num_tokens is not None
        live_arg = (
            live_num_tokens.to(dtype=torch.int32).reshape(1).contiguous()
            if has_live
            else topk_length[:1]
        )
        _jit_module_skip_ghost().run(
            topk_length,
            topk_length if extra_topk_length is None else extra_topk_length,
            meta,
            num_splits,
            topk,
            extra_topk,
            int(extra_topk_length is not None),
            len(overheads),
            *ovs,
            *cost,
            int(per_part),
            live_arg,
            int(has_live),
        )
    else:
        _jit_module().run(
            topk_length,
            topk_length if extra_topk_length is None else extra_topk_length,
            meta,
            num_splits,
            topk,
            extra_topk,
            int(extra_topk_length is not None),
            len(overheads),
            *ovs,
            *cost,
            int(per_part),
        )
    return meta, num_splits
