# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4 TP MoE router on ROCm gfx950 (384 routed experts + 1 fused shared, hidden 7168,
top-6): the router gate also writes the stage1 MXFP8 quant of its rows, and the sort of its
routes places their scales, so aiter's sort and stage1 quant launches go away.

Stock chain after the router GEMM (DeepseekV2MoE on the aiter runner):

    aiter topk_gating (sqrtsoftplus) | hash top-k -> shared-expert append -> aiter moe sorting
    -> fused_dynamic_mxfp8_quant_moe_sort(x) -> stage1 -> fused_dynamic_mxfp8_quant_moe_sort(a2)

Per armed MoE call (any forward mode, 1..16384 rows):

    gate layers (route_lane.py): gate + quant launch, then the K2 sort (<= 292 rows;
        route_k2.hip where it builds, Triton otherwise) or the prefill sort (prefill_sort.py).
    HashTopK layers (hash_lane.py): hash top-k + quant launch, then the same sort.

Both write the shared slot as id 384 with rocm_router_gate's weight (1.0 for the gate,
1 / routed_scaling_factor for the hash top-k, as the stock kernels), so select_experts'
post-processing runs unchanged on its output. Output layouts are aiter's:
  sorted_ids[i]        = (topk_slot << 24) | token   (padding: (topk << 24) | M)
  sorted_weights       = pair weight                 (padding: 0)
  sorted_expert_ids[b] = expert of block b
  num_valid_ids        = [num_blocks * block_size, M]
  quant                = fp8 rows in token order; e8m0 RoundUp scale byte per (sorted_row,
                         group) at aiter's mx_scale_shuffle_idx address

The aiter wrappers of moe_sorting_small take the sort and quant launches only for the exact
ids / weights tensors the armed router returned; anything else keeps the stock path. Other
implementations of these contracts: rocm_router_gate (gate + append, no quant),
moe_sorting_small's small sort with the fused stage1 quant, aiter's sorts and quant.
"""

from __future__ import annotations

import contextlib
from contextvars import ContextVar
from typing import Iterator, Optional, Tuple

import msgspec
import torch
import triton

from sglang.kernels.ops.moe.rocm_dsv4_tp_router import (
    hash_lane,
    prefill_sort,
    route_k2_hip,
    route_lane,
)

NUM_ROUTED_EXPERTS = 384
HIDDEN_SIZE = route_lane.N_COLS
ROUTED_TOPK = route_lane.TOPK
# Rows the router serves: the prefill sort's measured envelope (MI355X).
MAX_ROWS = 16384


class RouterSortInput(msgspec.Struct):
    """Carried in router_logits_partials while a scope is armed for this gate: the router
    logits are already computed, and the gate also quantizes hidden_states."""

    hidden_states: torch.Tensor


class _Routes(msgspec.Struct):
    topk_ids: torch.Tensor  # [M, 7] i32, the router's output
    topk_weights: torch.Tensor  # [M, 7] fp32
    hidden_states: torch.Tensor  # [M, 7168] bf16, the quantized rows
    qout: torch.Tensor  # [M, 7168] fp8, token order
    exps: torch.Tensor  # [M, 224] u8 e8m0 exponents, token order


# the MoEGate (or the HashTopK of a hash layer) whose next router call is served
_armed: ContextVar[Optional[torch.nn.Module]] = ContextVar(
    "dsv4_tp_router_armed", default=None
)
# routes the router wrote and the sort has not taken yet
_routes: ContextVar[Optional[_Routes]] = ContextVar(
    "dsv4_tp_router_routes", default=None
)


@contextlib.contextmanager
def router_sort_scope(owner: torch.nn.Module) -> Iterator[None]:
    """Serve the next router call of owner (one MoE forward) with the fused router and sort."""
    tokens = (_armed.set(owner), _routes.set(None))
    try:
        yield
    finally:
        _routes.reset(tokens[1])
        _armed.reset(tokens[0])


def _take_armed(owner: torch.nn.Module) -> bool:
    if _armed.get() is not owner:
        return False
    _armed.set(None)
    return True


def take_router_sort_input(
    gate: torch.nn.Module, hidden_states: torch.Tensor
) -> Optional[RouterSortInput]:
    """The router-sort input for gate's call on hidden_states, or None outside its scope."""
    if not _take_armed(gate):
        return None
    return RouterSortInput(hidden_states=hidden_states)


def router_gate_supported(
    *, num_experts: int, hidden_size: int, topk: int, num_shared: int
) -> bool:
    return (
        num_experts == NUM_ROUTED_EXPERTS
        and hidden_size == HIDDEN_SIZE
        and topk == ROUTED_TOPK
        and num_shared == 1
    )


def _rows_supported(x: torch.Tensor, M: int) -> bool:
    return (
        0 < M <= MAX_ROWS
        and x.shape == (M, HIDDEN_SIZE)
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
    )


def router_gate_quant(
    gating_output: torch.Tensor,
    correction_bias: Optional[torch.Tensor],
    topk: int,
    renormalize: bool,
    routed_scaling_factor: Optional[float],
    *,
    sort_input: RouterSortInput,
    num_shared: int,
    num_token_non_padded: Optional[torch.Tensor],
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """rocm_router_gate(..., num_shared=1) on the router logits (fp32 weights and int32 ids
    [M, 7], shared slot id 384 weight 1.0), plus the stage1 MXFP8 quant of
    sort_input.hidden_states, which the sort of these routes hands to aiter. None (nothing
    launched) when the call is not covered; padded rows are, as the sorts do not take them."""
    x = sort_input.hidden_states
    M, num_experts = gating_output.shape
    if not (
        num_token_non_padded is None
        and topk == ROUTED_TOPK
        and num_shared == 1
        and num_experts == NUM_ROUTED_EXPERTS
        and gating_output.stride(1) == 1
        and gating_output.dtype in (torch.bfloat16, torch.float32)
        and (
            correction_bias is None
            or (
                correction_bias.shape == (num_experts,)
                and correction_bias.is_contiguous()
            )
        )
        and _rows_supported(x, M)
    ):
        return None
    ids, weights, qout, exps = route_lane.route_quant(
        gating_output, correction_bias, x, renormalize, routed_scaling_factor
    )
    _routes.set(
        _Routes(
            topk_ids=ids, topk_weights=weights, hidden_states=x, qout=qout, exps=exps
        )
    )
    return weights, ids


def hash_router_supported(*, num_experts: int, topk: int, num_shared: int) -> bool:
    return num_experts == NUM_ROUTED_EXPERTS and topk == ROUTED_TOPK and num_shared == 1


def hash_router_quant(
    topk_layer: torch.nn.Module,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    input_ids: torch.Tensor,
    tid2eid: torch.Tensor,
    routed_scaling_factor: float,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """The fused hash top-k (fp32 weights, int32 ids [M, 7], shared slot id 384 weight
    1 / routed_scaling_factor) of topk_layer (a HashTopK) inside its scope, plus the stage1
    quant of hidden_states for the sort; None outside the scope or when not covered."""
    if not _take_armed(topk_layer):
        return None
    M = router_logits.shape[0]
    if not (
        _rows_supported(hidden_states, M)
        and router_logits.shape == (M, NUM_ROUTED_EXPERTS)
        and router_logits.stride(1) == 1
        and router_logits.dtype in (torch.bfloat16, torch.float32)
        and tid2eid.dim() == 2
        and tid2eid.shape[1] == ROUTED_TOPK
        and tid2eid.dtype == torch.int32
        and tid2eid.is_contiguous()
        and input_ids.shape == (M,)
        and input_ids.dtype in (torch.int32, torch.int64)
        and input_ids.is_contiguous()
        and routed_scaling_factor
    ):
        return None
    ids, weights, qout, exps = hash_lane.hash_route_quant(
        router_logits,
        input_ids,
        tid2eid,
        hidden_states,
        1.0 / routed_scaling_factor,
        NUM_ROUTED_EXPERTS,
    )
    _routes.set(
        _Routes(
            topk_ids=ids,
            topk_weights=weights,
            hidden_states=hidden_states,
            qout=qout,
            exps=exps,
        )
    )
    return weights, ids


def load_route_k2() -> bool:
    """Build the HIP sort ahead of the first armed call (never inside a graph capture)."""
    return route_k2_hip.load()


def take_sorted_routes(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    num_experts: int,
    model_dim: int,
    moebuf_dtype: torch.dtype,
    block_size: int,
    accumulate: bool,
    output: Optional[torch.Tensor],
) -> Optional[Tuple[tuple, Tuple[torch.Tensor, torch.Tensor]]]:
    """aiter _moe_sorting_impl of the routes the armed router wrote, with the stage1 quant
    of their rows: ((sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, moe_buf),
    (a1, a1_scale)). None when these are not those routes or the sort is not covered."""
    routes = _routes.get()
    if routes is None or topk_ids is not routes.topk_ids:
        return None
    _routes.set(None)
    M, topk = topk_ids.shape
    if not (
        topk_weights is routes.topk_weights
        and block_size in (16, 32, 64, 128)
        and num_experts == NUM_ROUTED_EXPERTS + 1
        and model_dim == HIDDEN_SIZE
        and (
            output is None
            or (
                accumulate
                and output.is_contiguous()
                and output.dtype == moebuf_dtype
                and output.shape == (M, model_dim)
            )
        )
    ):
        return None
    device = topk_ids.device
    max_pad = M * topk + num_experts * block_size - topk
    max_blocks = triton.cdiv(max_pad, block_size)
    max_pad = max_blocks * block_size
    sorted_ids = torch.empty(max_pad, dtype=torch.int32, device=device)
    sorted_weights = torch.empty(max_pad, dtype=torch.float32, device=device)
    sorted_expert_ids = torch.empty(max_blocks, dtype=torch.int32, device=device)
    num_valid_ids = torch.empty(2, dtype=torch.int32, device=device)
    if accumulate:
        moe_buf = (
            output
            if output is not None
            else torch.empty((M, model_dim), dtype=moebuf_dtype, device=device)
        )
    else:
        moe_buf = torch.empty((0, 0), dtype=moebuf_dtype, device=device)
    scalen_pad = route_lane.SCALEN_PAD
    qscale = torch.empty(
        (triton.cdiv(max_pad, 32) * 32, scalen_pad), dtype=torch.uint8, device=device
    )
    zero_buf = moe_buf if accumulate else None
    sort_out = (sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, moe_buf)
    if M <= route_lane.K2_MAX_ROWS:
        if (
            block_size == 32
            and M <= route_k2_hip.MAX_M
            and topk_ids.is_contiguous()
            and topk_weights.is_contiguous()
            and route_k2_hip.load()
        ):
            route_k2_hip.launch(
                topk_ids, topk_weights, routes.exps, *sort_out[:4], qscale, zero_buf
            )
        else:
            route_lane.sort_routes(
                topk_ids,
                topk_weights,
                routes.exps,
                *sort_out[:4],
                qscale,
                zero_buf,
                block_size,
            )
    else:
        prefill_sort.prefill_sort(
            topk_ids,
            topk_weights,
            routes.exps,
            *sort_out[:4],
            qscale,
            zero_buf,
            block_size,
            num_experts,
            ROUTED_TOPK,
        )
    return sort_out, (routes.qout, qscale.view(torch.float8_e8m0fnu))
