"""MXFP4-weight MoE for many tokens on ROCm (gfx950), BF16 or (opt-in) MXFP8 activations.

Non-gated ReLU² experts in the checkpoint MXFP4 layout (as in
``mxfp4_w4a16_moe_rocm``), tiled for passes where every local expert sees tens to
hundreds of routes. Only this rank's routes are computed and stored: the output is
one unweighted BF16 row per local route, in expert-sorted order, plus each route's
row index (-1 for a route to another rank's expert):

  * the routes are sorted with other ranks' experts as one extra expert id after
    the local ones, so the local routes take the first sorted positions and their
    rows are written by sorted position;
  * one 1-D grid per projection, walked in groups of ``GROUP_M`` row blocks so that
    neighbouring workgroups share a weight tile and the same activation rows;
  * both projections skip routes to other ranks' experts; the down projection
    writes their row index -1;
  * passes of more than ``ONE_WINDOW_TOKENS`` tokens walk the expert-sorted
    routes in windows of ``WINDOW_ROWS`` sorted positions (smaller passes take
    all of them as one window): the up projection writes a window's rows by
    position into one reused ``[WINDOW_ROWS, I]`` buffer and the down projection
    reads them from there, so the intermediate rows stay bounded while every tile
    computes the same rows as one pass over all routes.

By default every pass runs the BF16-activation Triton kernel below (W4A16). With
``SGLANG_ERGO_MOE_W4A8=1``, experts whose projections both have a multiple of 256
columns and a depth that is a multiple of 512 (Ergo's) run the FlyDSL kernels of
``mxfp4_w4a8_moe_large_m_gfx950`` on 64-row blocks at every pass size: the activations
quantized to MXFP8 (E4M3, one UE8M0 scale a 32-value block along K) and the scaled
MFMA, so their rows are not the BF16 activations' (lossy). Explicit tiles always run
the Triton kernel.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.moe import mxfp4_w4a8_moe_large_m_gfx950 as w4a8
from sglang.srt.environ import envs
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)

_ACTIVATIONS = {None: 0, "relu2": 1}

# Sorted route positions per window: bounds the up projection's BF16 rows to
# WINDOW_ROWS * I (128 MiB at I = 4096). A multiple of every tile's block_m.
WINDOW_ROWS = 16384
# Up to this many tokens the routes run as one window (up rows <= ~300 MiB at
# I = 4096): every extra window is two more launches.
ONE_WINDOW_TOKENS = 4096


@dataclass(frozen=True)
class TileConfig:
    block_m: int
    block_n: int
    block_k: int
    group_m: int
    num_warps: int
    num_stages: int
    waves_per_eu: int = 0
    matrix_instr_nonkdim: int = 16


# Tiles measured on gfx950 at 8192 x 4096 experts, 64 local experts of 256, top-8
# (tens to hundreds of routes per expert); all are bitwise equal to the
# 64 x 128 x 128 tile of the small-M kernel.
_FEW_ROUTES = TileConfig(64, 256, 128, 8, 4, 2)
# 2048-4096 tokens (a split pass's micro-batches): most local experts get a few
# to a few dozen routes, so 64-row tiles pad less than 128-row ones.
_MID_ROUTES = TileConfig(64, 256, 128, 1, 4, 2)
_MANY_ROUTES_UP = TileConfig(128, 256, 128, 8, 8, 2)
_MANY_ROUTES_DOWN = TileConfig(128, 256, 128, 1, 8, 0)


def tile_configs(num_tokens: int) -> tuple[TileConfig, TileConfig]:
    """The up and down projections' tiles for a pass of ``num_tokens`` tokens."""
    if num_tokens < 2048:
        return _FEW_ROUTES, _FEW_ROUTES
    if num_tokens <= ONE_WINDOW_TOKENS:
        return _MID_ROUTES, _MID_ROUTES
    return _MANY_ROUTES_UP, _MANY_ROUTES_DOWN


# The per-pass counts stay unspecialized, so each projection and tile set has one
# compiled variant at any pass size, which build() compiles at weight load.
@triton.jit(do_not_specialize=["num_valid_tokens", "num_m_blocks_max", "first_m_block"])
def _mxfp4_w4a16_large_m_kernel(
    a_ptr,
    b_ptr,
    b_scale_ptr,
    c_ptr,
    route_index_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    num_experts,
    N,
    K,
    num_valid_tokens,
    num_m_blocks_max,
    first_m_block,
    stride_am,
    stride_ak,
    stride_be,
    stride_bn,
    stride_bk,
    stride_bse,
    stride_bsn,
    stride_bsk,
    stride_cm,
    stride_cn,
    A_DIV: tl.constexpr,
    ACTIVATION: tl.constexpr,
    ROUTE_INDEX: tl.constexpr,
    A_BY_POSITION: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    num_n_blocks = tl.cdiv(N, BLOCK_N)
    pid = tl.program_id(0)
    pids_per_group = GROUP_M * num_n_blocks
    first_m = (pid // pids_per_group) * GROUP_M
    group_rows = tl.minimum(num_m_blocks_max - first_m, GROUP_M)
    pid_in_group = pid % pids_per_group
    window_m = first_m + pid_in_group % group_rows
    pid_n = pid_in_group // group_rows
    pid_m = first_m_block + window_m

    if pid_m * BLOCK_M >= tl.load(num_tokens_post_padded_ptr):
        return
    off_e = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    foreign = (off_e < 0) | (off_e >= num_experts)
    if not ROUTE_INDEX:
        if foreign:
            return

    offs_tid = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_token = tl.load(sorted_token_ids_ptr + offs_tid).to(tl.int64)
    token_mask = offs_token < num_valid_tokens
    if ROUTE_INDEX:
        # One workgroup of the row block writes its routes' rows: their sorted
        # positions, -1 for another rank's expert.
        if pid_n == 0:
            route_rows = tl.where(foreign, -1, offs_tid)
            tl.store(route_index_ptr + offs_token, route_rows, mask=token_mask)
        if foreign:
            return
    # A route's row in a window buffer: its sorted position within the window.
    offs_pos = (window_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    # Output rows by sorted position with the route index, else by window position.
    c_row = offs_tid.to(tl.int64) if ROUTE_INDEX else offs_pos
    c_ptrs = c_ptr + c_row[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = token_mask[:, None] & n_mask[None, :]

    offs_k = tl.arange(0, BLOCK_K)
    offs_kb = tl.arange(0, BLOCK_K // 2)
    offs_ks = tl.arange(0, BLOCK_K // 32)
    a_row = offs_pos if A_BY_POSITION else offs_token // A_DIV
    a_ptrs = a_ptr + a_row[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = (
        b_ptr
        + off_e * stride_be
        + offs_n[:, None] * stride_bn
        + offs_kb[None, :] * stride_bk
    )
    bs_ptrs = (
        b_scale_ptr
        + off_e * stride_bse
        + offs_n[:, None] * stride_bsn
        + offs_ks[None, :] * stride_bsk
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K // BLOCK_K):
        a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
        b = tl.load(b_ptrs, mask=n_mask[:, None], other=0)
        bs = tl.load(bs_ptrs, mask=n_mask[:, None], other=0)
        # fast_math: no per-element handling of the UE8M0 scale bytes 0 and 255
        # (the only special cases); for scale bytes 1-254 the products are the same.
        acc = tl.dot_scaled(a, None, "bf16", b.T, bs, "e2m1", acc, fast_math=True)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += (BLOCK_K // 2) * stride_bk
        bs_ptrs += (BLOCK_K // 32) * stride_bsk

    out = acc.to(c_ptr.dtype.element_ty)
    if ACTIVATION == 1:
        # ReLU² of the rounded product, computed in fp32.
        x = tl.maximum(out.to(tl.float32), 0.0)
        out = (x * x).to(c_ptr.dtype.element_ty)
    tl.store(c_ptrs, out, mask=c_mask)


def grouped_gemm(
    a: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    *,
    num_routes: int,
    a_div: int,
    activation: Optional[str],
    cfg: TileConfig,
    out: torch.Tensor,
    first_m_block: int = 0,
    num_m_blocks: Optional[int] = None,
    a_by_position: bool = False,
    route_index: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """This rank's route rows times their expert's ``w`` (``[E, N, K / 2]``) into
    ``out``, for the ``num_m_blocks`` sorted blocks from ``first_m_block`` (default:
    all); routes to other ranks' experts (ids outside ``[0, E)``) are skipped. A
    route's activation row is ``route // a_div`` of ``a``, or its position in the
    window with ``a_by_position``. Its output row is its position in the window;
    with ``route_index`` (int32, one entry per route) it is the route's sorted
    position, which ``route_index[route]`` receives (-1 for another rank's expert)."""
    num_experts, n, k_packed = w.shape
    k = 2 * k_packed
    if a.shape[-1] != k or k % cfg.block_k != 0:
        raise ValueError(
            f"MXFP4 MoE needs K = 2 * packed K, a multiple of {cfg.block_k}; got "
            f"activation width {a.shape[-1]} and weights {tuple(w.shape)}"
        )
    if num_m_blocks is None:
        num_m_blocks = triton.cdiv(sorted_token_ids.shape[0], cfg.block_m)
    grid = (num_m_blocks * triton.cdiv(n, cfg.block_n),)
    _mxfp4_w4a16_large_m_kernel[grid](
        a,
        w,
        w_scale,
        out,
        route_index if route_index is not None else sorted_token_ids,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        num_experts,
        n,
        k,
        num_routes,
        num_m_blocks,
        first_m_block,
        a.stride(0),
        a.stride(1),
        w.stride(0),
        w.stride(1),
        w.stride(2),
        w_scale.stride(0),
        w_scale.stride(1),
        w_scale.stride(2),
        out.stride(0),
        out.stride(1),
        A_DIV=a_div,
        ACTIVATION=_ACTIVATIONS[activation],
        ROUTE_INDEX=route_index is not None,
        A_BY_POSITION=a_by_position,
        BLOCK_M=cfg.block_m,
        BLOCK_N=cfg.block_n,
        BLOCK_K=cfg.block_k,
        GROUP_M=cfg.group_m,
        num_warps=cfg.num_warps,
        # 0: the compiler's default pipelining depth.
        **({"num_stages": cfg.num_stages} if cfg.num_stages else {}),
        waves_per_eu=cfg.waves_per_eu,
        matrix_instr_nonkdim=cfg.matrix_instr_nonkdim,
    )
    return out


def _flydsl_fits(w1: torch.Tensor, w2: torch.Tensor) -> bool:
    """Whether these experts run the W4A8 FlyDSL kernels: opted in, and shapes that fit."""
    return (
        envs.SGLANG_ERGO_MOE_W4A8.get()
        and w4a8.fits(w1.shape[1], 2 * w1.shape[2])
        and w4a8.fits(w2.shape[1], 2 * w2.shape[2])
    )


def fused_experts_mxfp4_w4a16_large_m(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    local_ids: torch.Tensor,
    *,
    up_cfg: Optional[TileConfig] = None,
    down_cfg: Optional[TileConfig] = None,
    window_rows: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Non-gated ReLU² MXFP4 experts on ``hidden_states`` ``[T, K]`` (BF16).

    ``w1`` ``[E, I, K / 2]``, ``w2`` ``[E, H, I / 2]`` with their UE8M0 scales;
    ``local_ids`` (int32 ``[T, top_k]``) are this rank's local expert ids, ``E``
    for a route to another rank's expert. Returns ``(rows, route_index)``: the
    unweighted BF16 row of each local route, in expert-sorted order (``rows`` has
    room for every route to be local; rows no route maps to are not written), and
    the int32 ``[T, top_k]`` index of each route's row, -1 for another rank's
    expert. Explicit ``up_cfg`` / ``down_cfg`` run the Triton kernel with those
    tiles (else the default tiles; with ``SGLANG_ERGO_MOE_W4A8``, shapes that fit
    run the FlyDSL MXFP8-activation kernels on 64-row blocks). Both
    projections share one route alignment, so ``up_cfg.block_m`` must
    equal ``down_cfg.block_m``; the routes run in windows of ``window_rows``
    sorted positions, a multiple of it (default: one window up to
    ``ONE_WINDOW_TOKENS`` tokens, ``WINDOW_ROWS`` above).
    """
    num_tokens, top_k = local_ids.shape
    if local_ids.dtype != torch.int32:
        raise TypeError(f"local expert ids must be int32, got {local_ids.dtype}")
    flydsl = up_cfg is None and _flydsl_fits(w1, w2)
    if flydsl:
        block_m = w4a8.BLOCK_M
    else:
        if up_cfg is None:
            up_cfg, down_cfg = tile_configs(num_tokens)
        block_m = up_cfg.block_m
    if not flydsl and block_m != down_cfg.block_m:
        raise ValueError("up and down projections share one route alignment")
    num_routes = num_tokens * top_k
    num_local_experts = w1.shape[0]
    # Other ranks' experts sort as one more expert after the local ones, so the
    # local routes take the first sorted positions.
    sorted_ids, expert_ids, num_post = moe_align_block_size(
        local_ids, block_m, num_local_experts + 1
    )
    hidden_states = hidden_states.contiguous()
    total_blocks = triton.cdiv(sorted_ids.shape[0], block_m)
    if window_rows is None:
        window_rows = (
            total_blocks * block_m if num_tokens <= ONE_WINDOW_TOKENS else WINDOW_ROWS
        )
    if window_rows % block_m:
        raise ValueError(f"{window_rows=} is not a multiple of {block_m}")
    window_blocks = min(window_rows // block_m, total_blocks)
    # The up projection's rows of a window: BF16, or MXFP8 values and scales.
    up = torch.empty(
        (window_blocks * block_m, w1.shape[1]),
        dtype=torch.uint8 if flydsl else hidden_states.dtype,
        device=hidden_states.device,
    )
    if flydsl:
        up_scale = torch.empty(
            (window_blocks * block_m, w1.shape[1] // 32),
            dtype=torch.uint8,
            device=hidden_states.device,
        )
        x, x_scale = w4a8.quantize_rows(hidden_states)
    # Each local expert's routes are padded to a multiple of block_m.
    rows = torch.empty(
        (num_routes + num_local_experts * (block_m - 1), w2.shape[1]),
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    route_index = torch.empty(
        (num_tokens, top_k), dtype=torch.int32, device=hidden_states.device
    )
    for first in range(0, total_blocks, window_blocks):
        blocks = min(window_blocks, total_blocks - first)
        if flydsl:
            sort = (sorted_ids, expert_ids, num_post)
            w4a8.grouped_gemm(
                x,
                x_scale,
                w1,
                w1_scale,
                *sort,
                num_routes=num_routes,
                a_div=top_k,
                out=up,
                out_scale=up_scale,
                first_m_block=first,
                num_m_blocks=blocks,
            )
            w4a8.grouped_gemm(
                up,
                up_scale,
                w2,
                w2_scale,
                *sort,
                num_routes=num_routes,
                a_div=1,
                out=rows,
                first_m_block=first,
                num_m_blocks=blocks,
                route_index=route_index,
            )
            continue
        grouped_gemm(
            hidden_states,
            w1,
            w1_scale,
            sorted_ids,
            expert_ids,
            num_post,
            num_routes=num_routes,
            a_div=top_k,
            activation="relu2",
            cfg=up_cfg,
            out=up,
            first_m_block=first,
            num_m_blocks=blocks,
        )
        grouped_gemm(
            up,
            w2,
            w2_scale,
            sorted_ids,
            expert_ids,
            num_post,
            num_routes=num_routes,
            a_div=1,
            activation=None,
            cfg=down_cfg,
            out=rows,
            first_m_block=first,
            num_m_blocks=blocks,
            a_by_position=True,
            route_index=route_index,
        )
    return rows, route_index


def build(
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    *,
    top_k: int,
) -> None:
    """Compiles both projections' kernels on these weights (the FlyDSL pair and
    the row quantizer, or the Triton kernels of every tile set), so that no pass size compiles one when
    it first runs. Each launch has no local routes, so every workgroup returns at
    once."""
    device = w1.device
    hidden, inter = 2 * w1.shape[2], w1.shape[1]
    no_routes = torch.zeros(1, dtype=torch.int32, device=device)
    if _flydsl_fits(w1, w2):
        # A batch with no routes: every workgroup returns at once, no weights are read.
        fused_experts_mxfp4_w4a16_large_m(
            torch.zeros((1, hidden), dtype=torch.bfloat16, device=device),
            w1,
            w2,
            w1_scale,
            w2_scale,
            torch.full((1, top_k), w1.shape[0], dtype=torch.int32, device=device),
        )
        return
    for up_cfg, down_cfg in (
        tile_configs(1),
        tile_configs(ONE_WINDOW_TOKENS),
        tile_configs(1 << 20),
    ):
        block_m = up_cfg.block_m
        sorted_ids = torch.zeros(block_m, dtype=torch.int32, device=device)
        expert_ids = torch.zeros(1, dtype=torch.int32, device=device)
        x = torch.zeros((block_m, hidden), dtype=torch.bfloat16, device=device)
        up = torch.empty((block_m, inter), dtype=torch.bfloat16, device=device)
        out = torch.empty((block_m, w2.shape[1]), dtype=torch.bfloat16, device=device)
        route_index = torch.empty(block_m, dtype=torch.int32, device=device)
        common = dict(num_routes=block_m, cfg=up_cfg, num_m_blocks=1)
        grouped_gemm(
            x,
            w1,
            w1_scale,
            sorted_ids,
            expert_ids,
            no_routes,
            a_div=top_k,
            activation="relu2",
            out=up,
            **common,
        )
        common["cfg"] = down_cfg
        grouped_gemm(
            up,
            w2,
            w2_scale,
            sorted_ids,
            expert_ids,
            no_routes,
            a_div=1,
            activation=None,
            out=out,
            a_by_position=True,
            route_index=route_index,
            **common,
        )
