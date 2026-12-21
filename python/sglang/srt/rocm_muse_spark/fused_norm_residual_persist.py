"""Persistent, software-pipelined form of the fused norm-residual boundary kernel (gfx1250 prefill).

``FusedPostNormResidualPreNorm.forward_triton`` launches ``_fused_norm_residual_triton_kernel`` with one program per
row: each program loads its row, reduces it twice (post norm, pre norm) and stores, so between rows a CU waits on
DRAM. Here a grid of ``PROGRAMS_PER_CU`` programs per CU walks the rows with ``tl.range(num_stages=2)``, so the next
row's loads are in flight while the current row reduces, and the per-channel vectors (gate alpha / beta, norm
weights) are loaded once per program instead of once per row. Ported from METAMD PR 100 (recipe 1130,
SGLANG_META_GFX1250_NORM_RESIDUAL_PERSIST), where at the 16k SP prefill shape (2048 x 8192 rows per rank) it took
the attention boundary from ~46 to ~37 us and the FFN boundary from ~43 to ~32 us.

Bitwise the stock kernel: the per-row math and its order are the stock kernel's, and the launch takes the stock
kernel's resolved config (``fused_op_tuning``: 16 warps / 1 stage on gfx1250), so the block layout and hence the
reduction tree match. Served (SGLANG_ROCM_MUSE_NORM_RESIDUAL_PERSIST, gfx1250 only): rows >=
SGLANG_ROCM_MUSE_NORM_RESIDUAL_PERSIST_MIN_ROWS, a power-of-two hidden, the gated residual (channel-wise or scalar),
a weighted pre norm, a pre-norm input in fp32 or bf16 (``pre_norm_dtype``), router copy none / fp32, no FP8 copy;
both boundaries of every Muse Spark layer at gfx1250 SP prefill widths are served. Everything else keeps the stock
launch.
"""

from __future__ import annotations

import logging
from functools import cache

import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs
from sglang.srt.rocm_muse_spark import fused_op_tuning

logger = logging.getLogger(__name__)

# Programs per CU of the persistent grid (METAMD PR 100's setting).
PROGRAMS_PER_CU = 2
MIN_ROWS = envs.SGLANG_ROCM_MUSE_NORM_RESIDUAL_PERSIST_MIN_ROWS.get()


@cache
def _enabled() -> bool:
    if not envs.SGLANG_ROCM_MUSE_NORM_RESIDUAL_PERSIST.get():
        return False
    if fused_op_tuning._hardware_key() != "gfx1250":
        return False
    logger.info(
        "Persistent norm-residual boundary kernel for >= %d rows, %d programs / CU",
        MIN_ROWS,
        PROGRAMS_PER_CU,
    )
    return True


def serves(op, m: int, h: int, router_dtype, fp8_out: bool) -> bool:
    """Whether ``forward_triton``'s launch of these (already ``_triton_supported``) arguments takes the persistent
    kernel (``op``: the ``FusedPostNormResidualPreNorm``)."""
    if fp8_out or not _enabled():
        return False
    if m < MIN_ROWS:
        return False
    if h != triton.next_power_of_2(h):
        return False
    if router_dtype is not None and router_dtype != torch.float32:
        return False
    return op._use_residual_gate and op._pre_norm.has_weight


@triton.jit
def _fused_norm_residual_persist_kernel(
    BRANCH,
    STREAM,
    OUTPUT,
    NEW_STREAM_OUT,
    ROUTER_OUT,
    POST_WEIGHT,
    PRE_WEIGHT,
    ALPHA,
    BETA,
    post_norm_eps,
    pre_norm_eps,
    M,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    POST_NORM_IS_INPUT_SCALE: tl.constexpr,
    RESIDUAL_GATE_CHANNEL_WISE: tl.constexpr,
    POST_NORM_HAS_WEIGHT: tl.constexpr,
    HAS_ROUTER: tl.constexpr,
    PRE_NORM_BF16: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    # Per-channel vectors once per program (the stock kernel reloads them per row).
    if RESIDUAL_GATE_CHANNEL_WISE:
        alpha = tl.load(ALPHA + offs, mask=mask, other=0.0).to(tl.float32)
        beta = tl.load(BETA + offs, mask=mask, other=0.0).to(tl.float32)
    else:
        alpha = tl.load(ALPHA).to(tl.float32)
        beta = tl.load(BETA).to(tl.float32)
    pre_weight = tl.load(PRE_WEIGHT + offs, mask=mask, other=0.0).to(tl.float32)
    post_weight = pre_weight
    if POST_NORM_HAS_WEIGHT:
        post_weight = tl.load(POST_WEIGHT + offs, mask=mask, other=0.0).to(tl.float32)
    # num_stages=2: the next row's loads are issued while this row reduces.
    for row in tl.range(tl.program_id(0), M, tl.num_programs(0), num_stages=2):
        branch = tl.load(BRANCH + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        stream = tl.load(STREAM + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        if POST_NORM_IS_INPUT_SCALE:
            post_input = branch
            if POST_NORM_HAS_WEIGHT:
                post_input = (post_input * post_weight).to(tl.bfloat16).to(tl.float32)
            post_sum_sq = tl.sum(tl.where(mask, post_input * post_input, 0.0))
            post_rstd = tl.rsqrt(post_sum_sq / H + post_norm_eps)
            normed_branch = post_input * post_rstd
        else:
            post_sum_sq = tl.sum(tl.where(mask, branch * branch, 0.0))
            post_rstd = tl.rsqrt(post_sum_sq / H + post_norm_eps)
            normed_branch = branch * post_rstd
            if POST_NORM_HAS_WEIGHT:
                normed_branch = normed_branch * post_weight
        # MuseSpark1x norm modules return the input dtype: the bf16 round-trip
        # before the residual add, as in the stock kernel.
        normed_branch = normed_branch.to(tl.bfloat16).to(tl.float32)
        new_stream = alpha * stream + beta * normed_branch
        tl.store(NEW_STREAM_OUT + row * H + offs, new_stream, mask=mask)
        pre_input = new_stream
        if PRE_NORM_BF16:
            pre_input = pre_input.to(tl.bfloat16).to(tl.float32)
        pre_sum_sq = tl.sum(tl.where(mask, pre_input * pre_input, 0.0))
        pre_rstd = tl.rsqrt(pre_sum_sq / H + pre_norm_eps)
        normed = pre_input * pre_rstd
        normed = normed * pre_weight
        if PRE_NORM_BF16:
            normed = normed.to(tl.bfloat16).to(tl.float32)
        tl.store(OUTPUT + row * H + offs, normed, mask=mask)
        if HAS_ROUTER:
            tl.store(ROUTER_OUT + row * H + offs, normed, mask=mask)


_num_programs: dict[int, int] = {}


def _grid(device: torch.device, m: int) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _num_programs:
        props = torch.cuda.get_device_properties(idx)
        _num_programs[idx] = props.multi_processor_count * PROGRAMS_PER_CU
    return min(m, _num_programs[idx])


def forward(
    op,
    stream: torch.Tensor,
    branch: torch.Tensor,
    branch_dtype: torch.dtype,
    router_dtype: torch.dtype | None,
    pre_norm_dtype: torch.dtype | None,
    num_warps: int,
    num_stages: int,
    extra: dict,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """The persistent launch of a call :func:`serves`, at the stock kernel's resolved config ``(num_warps,
    num_stages, extra)`` (``op._ensure_cached_weights`` already called)."""
    m, h = branch.shape
    output = torch.empty(m, h, dtype=branch_dtype, device=branch.device)
    new_stream_out = torch.empty(m, h, dtype=torch.float32, device=branch.device)
    router_out = (
        torch.empty(m, h, dtype=torch.float32, device=branch.device)
        if router_dtype is not None
        else op._cc_empty_fp32
    )
    _fused_norm_residual_persist_kernel[(_grid(branch.device, m),)](
        branch,
        stream,
        output,
        new_stream_out,
        router_out,
        op._cc_post_weight,
        op._cc_pre_weight,
        op._cc_alpha,
        op._cc_beta,
        op._post_norm.eps,
        op._pre_norm.eps,
        m,
        h,
        h,
        op._post_norm_is_input_scale,
        op._residual_add.gate.numel() == op._hidden_size,
        op._post_norm.has_weight,
        router_dtype is not None,
        pre_norm_dtype is torch.bfloat16,
        num_warps=num_warps,
        num_stages=num_stages,
        **extra,
    )
    return output, new_stream_out, (router_out if router_dtype is not None else None)
