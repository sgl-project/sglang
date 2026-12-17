# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""CUDA JIT MoE router logits for few tokens: fp32 logits = bf16 x @ bf16 w^T in one launch.

Ergo's router weights are bf16-rounded, so bf16 storage is exact and every product is exact; the tensor cores
accumulate in fp32 and the partials are summed in a fixed order (deterministic). It replaces the cuBLAS bf16 GEMM with
fp32 output (``linear_bf16_fp32``) for decode-size batches, whose fp32 summation order differs.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

# 16 K slices per tile of 32 experts. Measured on VR200 at Ergo's shapes (K 8192, 256 experts).
_TILE_E = 32
_SLICES = 16
MAX_TOKENS = 64


def router_gemv_covered(num_tokens: int, hidden: int, num_experts: int) -> bool:
    return (
        0 < num_tokens <= MAX_TOKENS
        and hidden % (_SLICES * 8 * 16) == 0
        and num_experts % _TILE_E == 0
    )


def router_gemv(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    max_tokens: Optional[int] = None,
    slices_per_cta: int = 1,
    stage_weights: bool = False,
) -> torch.Tensor:
    """fp32 [M, E] logits of bf16 x [M, K] and w [E, K]; M <= MAX_TOKENS (``router_gemv_covered``).

    ``out``: caller-owned [M, E] fp32 storage. ``max_tokens``: the staging capacity the kernel is built for (default
    MAX_TOKENS; a smaller bucket >= M only shrinks shared memory, the logits are bit-identical). ``slices_per_cta``: K
    slices per CTA (fewer, longer CTAs; same logits); ``stage_weights``: the CTA copies its weight slab to shared
    memory with 16-byte cp.async first (same fragments, same logits)."""
    if out is None:
        out = torch.empty(
            (x.shape[0], w.shape[0]), dtype=torch.float32, device=x.device
        )
    cap = MAX_TOKENS if max_tokens is None else max_tokens
    slices_per_cta = _fit_slices_per_cta(x.shape[1], slices_per_cta, cap, stage_weights)
    partials, arrivals = _flat_workspace(x.device, w.shape[0], _SLICES, cap)
    _jit_router_gemv_flat_module(
        x.shape[1], _SLICES, slices_per_cta, cap, stage_weights
    ).run(x, w, out, partials, arrivals)
    return out


def _fit_slices_per_cta(k: int, slices_per_cta: int, cap: int, stage_weights: bool) -> int:
    """``slices_per_cta``, halved until the CTA's staging (its rows' x and weight slab over all of its slices) fits
    in shared memory; logged once per build when clamped."""
    if slices_per_cta < 1 or _SLICES % slices_per_cta:
        raise ValueError(f"slices_per_cta {slices_per_cta} must divide {_SLICES}")
    requested = slices_per_cta
    while (
        slices_per_cta > 1
        and _flat_smem_bytes(k, _SLICES, slices_per_cta, cap, stage_weights)
        > _FLAT_SMEM_BYTES
    ):
        slices_per_cta //= 2
    if slices_per_cta != requested:
        _log_slices_clamp(requested, slices_per_cta, k, _SLICES, cap, stage_weights)
    return slices_per_cta


def router_gemv_route(
    x: torch.Tensor,
    w: torch.Tensor,
    logits: torch.Tensor,
    *,
    max_tokens: int,
    slices_per_cta: int,
    stage_weights: bool,
    route_build: tuple,
    route_args: tuple,
) -> None:
    """``router_gemv(x, w, out=logits, ...)`` and the route_warp launch that reads ``logits`` as one launch
    (SGLANG_OPT_ERGO_ROUTER_ROUTE_FUSED): the same logits and routes, bit for bit.

    ``route_build``: (num_experts, routed topk, groups, topk groups, scoring func, bias dtype, has bias, token bias,
    trigger after wait) of the route_warp build; ``route_args``: its launch arguments after the logits (bias, out_w,
    out_i, out_packed, num_non_padded, num_shared, scale, renorm_eps, renormalize, apply_scale, input_ids, bias_alt,
    bias_alt_token_id, dp_real_rows). Only fp32 logits and non-MuseSpark routing (``moe_route_warp``'s callers)."""
    slices_per_cta = _fit_slices_per_cta(
        x.shape[1], slices_per_cta, max_tokens, stage_weights
    )
    partials, arrivals = _flat_workspace(x.device, w.shape[0], _SLICES, max_tokens)
    _jit_router_route_module(
        x.shape[1], slices_per_cta, max_tokens, stage_weights, *route_build
    ).run(x, w, logits, partials, arrivals, _route_arrivals(x.device), *route_args)


def router_gemv_token_bucket(num_tokens: int) -> int:
    """The smallest staging capacity (8, 16, 32 or MAX_TOKENS rows) that holds ``num_tokens`` rows."""
    for cap in (8, 16, 32):
        if num_tokens <= cap:
            return cap
    return MAX_TOKENS


@cache_once
def _jit_router_gemv_flat_module(
    k: int, slices: int, slices_per_cta: int, max_tokens: int, stage_weights: bool
) -> Module:
    args = make_cpp_args(
        k, slices, slices_per_cta, max_tokens, stage_weights, is_arch_support_pdl()
    )
    return load_jit(
        "ergo_router_gemv_flat",
        *args,
        cuda_files=["moe/ergo_router_gemv.cuh"],
        cuda_wrappers=[("run", f"ErgoRouterGemvFlatKernel<{args}>::run")],
    )


@cache_once
def _jit_router_route_module(
    k: int,
    slices_per_cta: int,
    max_tokens: int,
    stage_weights: bool,
    num_experts: int,
    topk: int,
    num_groups: int,
    topk_groups: int,
    scoring_func: str,
    bias_dtype: torch.dtype,
    has_bias: bool,
    token_bias: bool,
    trigger_after_wait: bool,
) -> Module:
    from sglang.kernels.ops.moe.moe_route_warp import Scoring

    args = make_cpp_args(
        k,
        _SLICES,
        slices_per_cta,
        max_tokens,
        stage_weights,
        num_experts,
        topk,
        num_groups,
        topk_groups,
        Scoring(scoring_func).cpp_name,
        bias_dtype,
        has_bias,
        is_arch_support_pdl(),
        token_bias,
        trigger_after_wait,
    )
    return load_jit(
        "ergo_router_route",
        *args,
        cuda_files=["moe/ergo_router_route.cuh"],
        cuda_wrappers=[("run", f"ErgoRouterRouteKernel<{args}>::run")],
    )


_ROUTE_ARRIVALS: dict = {}


def _route_arrivals(device: torch.device) -> torch.Tensor:
    """The fused router's per-device routing arrival counter, [1] int32, zero between launches."""
    counter = _ROUTE_ARRIVALS.get(device)
    if counter is None:
        counter = torch.zeros((1,), dtype=torch.int32, device=device)
        _ROUTE_ARRIVALS[device] = counter
    return counter


_FLAT_WORKSPACES: dict = {}
_FLAT_SMEM_BYTES = 200 << 10
_LOGGED_CLAMPS: set = set()


def _log_slices_clamp(
    requested: int,
    effective: int,
    k: int,
    slices: int,
    cap: int,
    stage_weights: bool,
) -> None:
    """Log, once per build, that the kernel runs fewer K slices per CTA than requested (shared memory)."""
    key = (requested, effective, k, slices, cap, stage_weights)
    if key in _LOGGED_CLAMPS:
        return
    _LOGGED_CLAMPS.add(key)
    logger.info(
        "router_gemv: slices_per_cta %d clamped to %d (K %d, %d slices, %d-row bucket, stage_weights %s: "
        "%d B shared memory over the %d B limit)",
        requested,
        effective,
        k,
        slices,
        cap,
        stage_weights,
        _flat_smem_bytes(k, slices, requested, cap, stage_weights),
        _FLAT_SMEM_BYTES,
    )


def _flat_smem_bytes(
    k: int, slices: int, slices_per_cta: int, cap: int, stage_weights: bool
) -> int:
    """Dynamic shared memory of a build (kRouterFlatDynSmem)."""
    cta_k = k // slices * slices_per_cta
    return (
        cap * cta_k * 2
        + 8 * _TILE_E * cap * 4
        + (_TILE_E * (cta_k + 8) * 2 if stage_weights else 0)
    )


def _flat_workspace(
    device: torch.device, num_experts: int, slices: int, max_tokens: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-device partials [E / 32, slices, 32, max_tokens] fp32 and zeroed arrival counters [E / 32] int32 of the
    kernel, shared by every layer (launches on one device run one after another)."""
    key = (device, num_experts, slices, max_tokens)
    ws = _FLAT_WORKSPACES.get(key)
    if ws is None:
        tiles = num_experts // _TILE_E
        ws = (
            torch.empty(
                (tiles, slices, _TILE_E, max_tokens), dtype=torch.float32, device=device
            ),
            torch.zeros((tiles,), dtype=torch.int32, device=device),
        )
        _FLAT_WORKSPACES[key] = ws
    return ws
