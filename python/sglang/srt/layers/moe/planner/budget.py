# Copyright 2023-2026 SGLang Team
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
"""Unified MoE token-budget and peak workspace memory estimator."""

from __future__ import annotations

import math

import msgspec

from sglang.srt.layers.moe.planner.facts import (
    MoeLaunch,
    MoeModelFacts,
    MoePlatformFacts,
)

# Default per-rank A2A dispatch capacities matching sglang/srt/environ.py.
DEFAULT_DEEPEP_CAPACITY = 128
DEFAULT_DEEPEP_V2_CAPACITY = 128
DEFAULT_FLASHINFER_A2A_FLOOR = 4096
DEFAULT_MORI_CAPACITY = 4096
DEFAULT_PPLX_CAPACITY = 128
DEFAULT_NIXL_CAPACITY = 128
DEFAULT_SYMM_EP_CAPACITY = 256

_SYMM_EP_SLOT_ALIGN = 128
_SYMM_EP_WORKSPACE_ALIGN = 1024
_SYMM_EP_FP8_GROUP_SIZE = 128

_STANDARD_EP_WARN_BYTES = 1 << 30
_FP8_WIRE_QUANTS = frozenset({"fp8", "w8a8_fp8", "mxfp8", "modelopt_fp8"})
_FP4_WIRE_QUANTS = frozenset(
    {"modelopt_fp4", "nvfp4_online", "mxfp4", "quark_mxfp4", "minimax_m3_nvfp4"}
)


class MoeCapacityBudget(msgspec.Struct, frozen=True, kw_only=True):
    """Per-rank MoE token ceiling, buffer footprint, and capacity diagnostics."""

    a2a_backend: str
    ep_size: int
    max_dispatch_tokens_per_rank: int
    max_prefill_tokens_per_rank: int
    estimated_dispatch_buffer_bytes: int
    estimated_activation_workspace_bytes: int
    estimated_total_moe_workspace_bytes: int
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()


def _wire_element_bytes(model_facts: MoeModelFacts) -> float:
    if model_facts.quantization in _FP4_WIRE_QUANTS:
        return 0.5
    if model_facts.quantization in _FP8_WIRE_QUANTS:
        return 1.0
    return float(model_facts.dtype_bytes)


def _decode_graph_tokens_per_rank(launch: MoeLaunch) -> int:
    if launch.disaggregation_mode == "prefill" or not launch.enable_cuda_graph:
        return 0
    graph_bs = launch.cuda_graph_max_bs or 0
    attn_dp = max(1, launch.attn_dp_size if launch.attn_dp_enabled else 1)
    if launch.max_running_requests is not None:
        pool_bs = max(1, launch.max_running_requests // attn_dp)
        graph_bs = min(graph_bs, pool_bs) if graph_bs > 0 else pool_bs
    return graph_bs * max(1, launch.speculative_num_draft_tokens)


def _prefill_chunk_ceiling(launch: MoeLaunch) -> int:
    if launch.disaggregation_mode == "decode":
        return 0
    chunk = (
        launch.chunked_prefill_size
        if launch.chunked_prefill_size and launch.chunked_prefill_size > 0
        else 0
    )
    ceiling = chunk if chunk > 0 else (launch.max_prefill_tokens or 16384)
    return max(0, ceiling, launch.prefill_cuda_graph_max_bs or 0)


def _activation_workspace_bytes(
    routed_slots: int, model_facts: MoeModelFacts, moe_tp_size: int
) -> int:
    if routed_slots <= 0:
        return 0
    local_inter = max(1, model_facts.moe_intermediate_size // max(1, moe_tp_size))
    gate_up = 2 * local_inter if model_facts.is_gated else local_inter
    elems = gate_up + local_inter + model_facts.hidden_size
    return routed_slots * elems * model_facts.dtype_bytes


def _ceil_align(nbytes: int, align: int) -> int:
    return (nbytes + align - 1) // align * align


def symm_ep_push_slot_bytes(
    max_tokens_per_rank: int,
    hidden_size: int,
    top_k: int,
    dtype_bytes: int = 2,
) -> int:
    """Compute per-sender SymmEP symmetric push-slot bytes (matching PR #59594)."""
    m = max(1, max_tokens_per_rank)
    num_groups = math.ceil(hidden_size / _SYMM_EP_FP8_GROUP_SIZE)
    max_tiles = max(m, DEFAULT_SYMM_EP_CAPACITY)

    fp8_payload = _ceil_align(m * hidden_size, _SYMM_EP_SLOT_ALIGN)
    fp8_scales = _ceil_align(fp8_payload + m * num_groups * 4, _SYMM_EP_SLOT_ALIGN)
    fp8_ids = _ceil_align(fp8_scales + m * top_k * 4, _SYMM_EP_SLOT_ALIGN)
    fp8_weights = _ceil_align(fp8_ids + m * top_k * 4, _SYMM_EP_SLOT_ALIGN)
    fp8_total = _ceil_align(fp8_weights + max_tiles * 4, _SYMM_EP_SLOT_ALIGN)

    bf16_payload = _ceil_align(m * hidden_size * dtype_bytes, _SYMM_EP_SLOT_ALIGN)
    bf16_ids = _ceil_align(bf16_payload + m * top_k * 4, _SYMM_EP_SLOT_ALIGN)
    bf16_weights = _ceil_align(bf16_ids + m * top_k * 4, _SYMM_EP_SLOT_ALIGN)
    bf16_total = _ceil_align(bf16_weights + max_tiles * 4, _SYMM_EP_SLOT_ALIGN)
    return _ceil_align(max(fp8_total, bf16_total), _SYMM_EP_WORKSPACE_ALIGN)


def _symmetric_slab_bytes(
    tokens: int, ep: int, hidden: int, wire_bytes: float, dtype_bytes: int
) -> int:
    return int(math.ceil(tokens * ep * hidden * (wire_bytes + dtype_bytes)))


def compute_moe_capacity_budget(
    launch: MoeLaunch,
    model_facts: MoeModelFacts,
    platform_facts: MoePlatformFacts,
) -> MoeCapacityBudget:
    """Compute unified MoE token ceilings and peak workspace memory per rank.

    Models per-rank dispatch budgets matching ``moe_hook.py`` for DeepEP v2,
    FlashInfer A2A, MoRI, PPLX, and NIXL, the ``O(ep_size)`` AllGather
    activation expansion of ``StandardDispatcher`` (``none`` with ``ep > 1``),
    and the ``symm_ep`` symmetric lane (``2 * ep_size * push_slot_bytes``
    bounded by ``cap = min(max_tokens_per_rank, 256)`` when chunked) plus its
    ``[ep_size * M, H]`` active-batch recv buffer (``O(ep_size * M * H)``).
    """
    a2a = launch.a2a_backend
    ep = max(1, launch.ep_size)
    tp = max(1, launch.tp_size)
    moe_tp = max(1, launch.moe_tp_size)
    attn_dp = max(1, launch.attn_dp_size if launch.attn_dp_enabled else 1)
    hidden, top_k, dtype_bytes = (
        model_facts.hidden_size,
        model_facts.top_k,
        model_facts.dtype_bytes,
    )
    wire_bytes = _wire_element_bytes(model_facts)

    prefill_ceiling = _prefill_chunk_ceiling(launch)
    chunk_tokens = (
        launch.chunked_prefill_size
        if launch.chunked_prefill_size and launch.chunked_prefill_size > 0
        else 0
    )
    decode_tokens = _decode_graph_tokens_per_rank(launch)
    scatter_ranks = max(1, tp // attn_dp)
    scattered_prefill = (
        math.ceil(prefill_ceiling / scatter_ranks) if prefill_ceiling > 0 else 0
    )

    warnings: list[str] = []
    errors: list[str] = []
    configured = launch.configured_max_dispatch_tokens_per_rank

    if a2a == "none":
        max_prefill_per_rank = prefill_ceiling
        max_dispatch_per_rank = max(max_prefill_per_rank, decode_tokens)
        active_tokens = ep * max_dispatch_per_rank if ep > 1 else max_dispatch_per_rank
        dispatch_bytes = active_tokens * hidden * dtype_bytes if ep > 1 else 0
    elif a2a == "deepep_v2":
        cap = configured if configured is not None else DEFAULT_DEEPEP_V2_CAPACITY
        max_prefill_per_rank = scattered_prefill
        max_dispatch_per_rank = max(max_prefill_per_rank, decode_tokens)
        active_tokens = max_dispatch_per_rank
        if launch.disaggregation_mode != "decode" and max_prefill_per_rank > cap:
            errors.append(
                "DeepEP v2 per-rank prefill budget exceeds "
                f"SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK: "
                f"required={max_prefill_per_rank}, capacity={cap}."
            )
        if decode_tokens > cap:
            errors.append(
                "DeepEP v2 per-rank decode CUDA graph exceeds "
                f"SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK: "
                f"required={decode_tokens}, capacity={cap}."
            )
        if (
            launch.disaggregation_mode != "decode"
            and configured is None
            and cap == DEFAULT_DEEPEP_V2_CAPACITY
        ):
            warnings.append(
                f"SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK is at its "
                f"default ({DEFAULT_DEEPEP_V2_CAPACITY}); prefill workloads often exceed it."
            )
        dispatch_bytes = _symmetric_slab_bytes(cap, ep, hidden, wire_bytes, dtype_bytes)
    elif a2a == "flashinfer_nvlink_one_sided":
        if launch.disaggregation_mode != "decode" and chunk_tokens <= 0:
            errors.append(
                "FlashInfer MoE A2A requires chunked prefill (--chunked-prefill-size > 0)."
            )
        max_prefill_per_rank = (
            0
            if launch.disaggregation_mode == "decode"
            else max(chunk_tokens, launch.prefill_cuda_graph_max_bs or 0)
        )
        max_dispatch_per_rank = max(max_prefill_per_rank, decode_tokens)
        active_tokens = max_dispatch_per_rank
        cap = (
            configured
            if configured is not None
            else max(chunk_tokens, DEFAULT_FLASHINFER_A2A_FLOOR)
        )
        if max_dispatch_per_rank > cap:
            errors.append(
                "FlashInfer MoE A2A per-rank token budget exceeds its workspace: "
                f"required={max_dispatch_per_rank}, capacity={cap}."
            )
        dispatch_bytes = _symmetric_slab_bytes(cap, ep, hidden, wire_bytes, dtype_bytes)
    elif a2a == "mori":
        cap = configured if configured is not None else DEFAULT_MORI_CAPACITY
        max_prefill_per_rank = (
            0
            if launch.disaggregation_mode == "decode"
            else (chunk_tokens or prefill_ceiling)
        )
        max_dispatch_per_rank = max(max_prefill_per_rank, decode_tokens)
        active_tokens = max_dispatch_per_rank
        if launch.disaggregation_mode != "decode" and chunk_tokens > cap:
            errors.append(
                "MoRI per-rank dispatch tokens exceed SGLANG_MORI_NUM_MAX_DISPATCH_TOKENS_PER_RANK: "
                f"required={chunk_tokens}, capacity={cap}."
            )
        dispatch_bytes = _symmetric_slab_bytes(cap, ep, hidden, wire_bytes, dtype_bytes)
    elif a2a == "pplx":
        cap = configured if configured is not None else DEFAULT_PPLX_CAPACITY
        max_prefill_per_rank = (
            0 if launch.disaggregation_mode == "decode" else chunk_tokens
        )
        max_dispatch_per_rank = max(max_prefill_per_rank, decode_tokens)
        active_tokens = max_dispatch_per_rank
        if not launch.attn_dp_enabled or launch.attn_dp_size < 2:
            errors.append(
                "moe_a2a_backend='pplx' requires attention DP (--attn-dp-size >= 2)."
            )
        if (
            launch.disaggregation_mode != "decode"
            and chunk_tokens > 0
            and max_dispatch_per_rank > cap
        ):
            errors.append(
                "PPLX per-rank dispatch tokens exceed SGLANG_PPLX_NUM_MAX_DISPATCH_TOKENS_PER_RANK: "
                f"required={max_dispatch_per_rank}, capacity={cap}."
            )
        dispatch_bytes = _symmetric_slab_bytes(cap, ep, hidden, wire_bytes, dtype_bytes)
    elif a2a == "nixl":
        cap = configured if configured is not None else DEFAULT_NIXL_CAPACITY
        max_prefill_per_rank = scattered_prefill
        max_dispatch_per_rank = max(max_prefill_per_rank, decode_tokens)
        active_tokens = max_dispatch_per_rank
        if decode_tokens > cap:
            errors.append(
                "NIXL EP per-rank decode/warmup batch exceeds "
                f"SGLANG_NIXL_EP_NUM_MAX_DISPATCH_TOKENS_PER_RANK: "
                f"required={decode_tokens}, capacity={cap}."
            )
        if launch.disaggregation_mode != "decode" and max_prefill_per_rank > cap:
            warnings.append(
                "NIXL EP per-rank prefill exceeds low-latency "
                f"SGLANG_NIXL_EP_NUM_MAX_DISPATCH_TOKENS_PER_RANK: "
                f"prefill={max_prefill_per_rank}, capacity={cap}."
            )
        dispatch_bytes = _symmetric_slab_bytes(cap, ep, hidden, wire_bytes, dtype_bytes)
    elif a2a == "symm_ep":
        # PR #59594 SymmEP allocates:
        # 1) A double-buffered symmetric lane: 2 * ep_size * push_slot_bytes(symm_ep_cap),
        #    bounded by cap = min(max_tokens_per_rank, 256) under default chunking
        #    (or SGLANG_SYMM_EP_MAX_TOKENS_PER_RANK when explicitly configured).
        # 2) An active-batch recv buffer [ep_size * M, H] = O(ep_size * M * H),
        #    while local MoE GEMMs operate on the rank's routed share (M * top_k).
        max_prefill_per_rank = scattered_prefill
        max_dispatch_per_rank = max(max_prefill_per_rank, decode_tokens)
        active_tokens = max_dispatch_per_rank
        slab_limit = configured if configured is not None else DEFAULT_SYMM_EP_CAPACITY
        symm_ep_cap = (
            configured
            if configured is not None
            else (
                min(max_dispatch_per_rank, slab_limit)
                if max_dispatch_per_rank > 0
                else slab_limit
            )
        )
        if configured is not None and decode_tokens > configured:
            errors.append(
                f"SymmEP per-rank decode CUDA graph exceeds capacity: "
                f"required={decode_tokens}, capacity={configured}."
            )
        if ep > 1 and not platform_facts.has_symm_mem:
            warnings.append(
                "SymmEP NVLink A2A requires CUDA symmetric memory (has_symm_mem=True on SM90+)."
            )
        push_slot_bytes = symm_ep_push_slot_bytes(
            symm_ep_cap, hidden, top_k, dtype_bytes
        )
        symm_slab_bytes = 2 * ep * push_slot_bytes
        recv_tokens = ep * max_dispatch_per_rank
        is_fp8_b128 = (
            model_facts.quantization in ("fp8", "w8a8_fp8")
            and model_facts.fp8_block_shape == (128, 128)
            and hidden % _SYMM_EP_FP8_GROUP_SIZE == 0
        )
        if is_fp8_b128:
            # recv_x_fp8 ([EP*M, H] FP8) + recv_x_scale ([EP*M, H/128] FP32)
            # + BF16 runner output placeholder ([EP*M, H] BF16) + routing metadata.
            recv_bytes = recv_tokens * (
                hidden * (1 + dtype_bytes)
                + (hidden // _SYMM_EP_FP8_GROUP_SIZE) * 4
                + top_k * 8
                + 1
            )
        else:
            recv_bytes = recv_tokens * (hidden * dtype_bytes + top_k * 8 + 1)
        dispatch_bytes = symm_slab_bytes + recv_bytes
    else:
        default_cap = DEFAULT_DEEPEP_CAPACITY if a2a == "deepep" else None
        cap = configured if configured is not None else default_cap
        max_prefill_per_rank = scattered_prefill
        max_dispatch_per_rank = max(max_prefill_per_rank, decode_tokens)
        active_tokens = max_dispatch_per_rank
        if cap is not None and decode_tokens > cap:
            warnings.append(
                f"A2A backend {a2a!r} decode graph tokens ({decode_tokens}) exceed capacity ({cap})."
            )
        dispatch_bytes = _symmetric_slab_bytes(
            cap if cap is not None else max_dispatch_per_rank,
            ep,
            hidden,
            wire_bytes,
            dtype_bytes,
        )

    activation_bytes = _activation_workspace_bytes(
        active_tokens * top_k, model_facts, moe_tp
    )
    total_bytes = dispatch_bytes + activation_bytes

    if a2a == "none" and ep > 1 and total_bytes >= _STANDARD_EP_WARN_BYTES:
        warnings.append(
            f"StandardDispatcher (moe_a2a_backend='none') with ep_size={ep} performs an "
            f"O(ep_size) AllGather expanding {max_dispatch_per_rank} tokens/rank to "
            f"{active_tokens} tokens (~{total_bytes / float(1 << 30):.2f} GiB peak MoE "
            "workspace/rank). Consider deepep_v2, flashinfer_nvlink_one_sided, or symm_ep."
        )

    return MoeCapacityBudget(
        a2a_backend=a2a,
        ep_size=ep,
        max_dispatch_tokens_per_rank=max_dispatch_per_rank,
        max_prefill_tokens_per_rank=max_prefill_per_rank,
        estimated_dispatch_buffer_bytes=dispatch_bytes,
        estimated_activation_workspace_bytes=activation_bytes,
        estimated_total_moe_workspace_bytes=total_bytes,
        warnings=tuple(warnings),
        errors=tuple(errors),
    )
