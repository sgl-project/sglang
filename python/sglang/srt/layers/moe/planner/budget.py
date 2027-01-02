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
    """Per-rank MoE token ceiling, buffer footprint, and capacity diagnostics.

    Distinguishes:
    - ``resident_comm_slab_bytes``: static communication pool allocated at init
      (independent of current batch size ``M``).
    - ``active_dispatch_buffer_bytes``: per-batch dispatch/receive buffers live
      during MoE execution.
    - ``estimated_activation_workspace_bytes``: tensor-lifetime peak activation
      workspace for the resolved runner (Triton / DeepGEMM) over the actual
      number of allocated rows ``runner_input_rows``.
    - ``estimated_peak_workspace_upper_bound_bytes``: conservative OOM-admission
      upper bound including worst-case TMA padding, out-of-place outputs,
      CUDA-graph non-disposal, and caching-allocator headroom.
    """

    a2a_backend: str
    ep_size: int
    max_dispatch_tokens_per_rank: int
    max_prefill_tokens_per_rank: int
    estimated_dispatch_buffer_bytes: int
    estimated_activation_workspace_bytes: int
    estimated_total_moe_workspace_bytes: int
    resident_comm_slab_bytes: int = 0
    active_dispatch_buffer_bytes: int = 0
    runner_input_rows: int = 0
    comm_chunks_per_dispatch: int = 1
    runner_backend: str = "triton"
    estimated_peak_workspace_upper_bound_bytes: int = 0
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


def _is_block128_fp8(model_facts: MoeModelFacts) -> bool:
    return (
        model_facts.quantization in ("fp8", "w8a8_fp8")
        and model_facts.fp8_block_shape == (128, 128)
        and model_facts.hidden_size % _SYMM_EP_FP8_GROUP_SIZE == 0
    )


def _is_any_fp8(model_facts: MoeModelFacts) -> bool:
    return model_facts.quantization in _FP8_WIRE_QUANTS


def _compact_all_tokens(
    num_assignments: int, num_experts: int, block_e: int = 128
) -> int:
    """Exact mirror of ``deep_gemm._get_compact_all_tokens``."""
    if num_assignments <= 0:
        return 0
    max_nonempty = min(num_assignments, num_experts)
    return block_e * (max_nonempty + (num_assignments - max_nonempty) // block_e)


def _estimate_triton_activation_bytes(
    *,
    runner_input_rows: int,
    model_facts: MoeModelFacts,
    ep_size: int,
    moe_tp_size: int,
    has_pre_quant_a1: bool,
    block_size_m: int = 64,
    include_out_buffer: bool = True,
) -> int:
    """Tensor-lifetime peak activation workspace for Triton ``_fused_moe_kernel_sequence``.

    Matches upstream ``fused_moe.py`` lines 666-1083:
    - Line 730 aliases ``gemm1_out = intermediate_cache1 = torch.empty(...)`` while
      line 983 only executes ``del intermediate_cache1``, leaving ``gemm1_out``
      holding ``intermediate_cache1``'s storage alive through GEMM2!
    - Therefore at Stage 2 (down GEMM + optional FP8 TMA ``per_token_group_quant``),
      ``gemm1_out/cache1``, ``intermediate_cache2``, optional ``a2_q/a2_scale``,
      ``intermediate_cache3 [runner_input_rows, K, H]``, and ``out_hidden_states``
      are simultaneously live (verified on H20 within <1% of ``max_memory_allocated``).
    """
    if runner_input_rows <= 0:
        return 0
    top_k = model_facts.top_k
    hidden = model_facts.hidden_size
    dtype_bytes = model_facts.dtype_bytes
    local_inter = max(1, model_facts.moe_intermediate_size // max(1, moe_tp_size))
    gate_up = 2 * local_inter if model_facts.is_gated else local_inter
    e_local = max(
        1,
        math.ceil(
            (model_facts.num_experts + model_facts.num_redundant_experts)
            / max(1, ep_size)
        ),
    )

    raw_slots = runner_input_rows * top_k
    tma_pad_tokens = min(raw_slots, e_local + 1) * max(0, block_size_m - 1)
    total_tokens = raw_slots + tma_pad_tokens

    # moe_align_block_size metadata: sorted_token_ids + expert_ids.
    align_meta = (total_tokens + (e_local + 1) * block_size_m) * 4 + 256
    out_bytes = runner_input_rows * hidden * dtype_bytes if include_out_buffer else 0

    is_fp8 = _is_any_fp8(model_facts)
    a1_quant_temp = 0
    a2_quant_temp = 0
    if is_fp8:
        block_k = (
            model_facts.fp8_block_shape[1]
            if model_facts.fp8_block_shape is not None
            else 128
        )
        if not has_pre_quant_a1:
            a1_quant_temp = runner_input_rows * (
                hidden + math.ceil(hidden / block_k) * 4
            )
        a2_quant_temp = total_tokens * (
            local_inter + math.ceil(local_inter / block_k) * 4
        )

    cache1 = total_tokens * gate_up * dtype_bytes
    cache2 = total_tokens * local_inter * dtype_bytes
    cache3 = raw_slots * hidden * dtype_bytes

    stage1_peak = cache1 + max(a1_quant_temp, cache2)
    # ``gemm1_out`` aliases ``cache1`` until ``_fused_moe_kernel_sequence`` returns.
    stage2_peak = cache1 + cache2 + a2_quant_temp + cache3
    return align_meta + out_bytes + max(stage1_peak, stage2_peak)


def _estimate_deepgemm_activation_bytes(
    *,
    runner_input_rows: int,
    effective_assignments: int,
    model_facts: MoeModelFacts,
    platform_facts: MoePlatformFacts,
    ep_size: int,
    moe_tp_size: int,
    is_cuda_graph: bool,
    use_masked_layout: bool = False,
    masked_capacity: int = 0,
) -> int:
    """Tensor-lifetime peak activation workspace for DeepGEMM runner.

    Matches ``deep_gemm.py`` lines 171-212 (masked layout) and 1319-1555
    (compact contiguous layout). Under CUDA graph capture, ``dispose_tensor`` is
    disabled so input, intermediate, and output buffers overlap simultaneously.
    """
    if runner_input_rows <= 0 and not use_masked_layout:
        return 0
    hidden = model_facts.hidden_size
    dtype_bytes = model_facts.dtype_bytes
    local_inter = max(1, model_facts.moe_intermediate_size // max(1, moe_tp_size))
    gate_up = 2 * local_inter if model_facts.is_gated else local_inter
    e_local = max(
        1,
        math.ceil(
            (model_facts.num_experts + model_facts.num_redundant_experts)
            / max(1, ep_size)
        ),
    )

    is_fp8 = _is_any_fp8(model_facts)
    act_bytes = 1 if is_fp8 else dtype_bytes
    block_k = (
        model_facts.fp8_block_shape[1]
        if model_facts.fp8_block_shape is not None
        else 128
    )
    packed_scales = (
        model_facts.quantization == "mxfp8" or platform_facts.deepgemm_uses_ue8m0
    )
    scale_elem_bytes = 1 if packed_scales else 4
    in_scale_row = (math.ceil(hidden / block_k) * scale_elem_bytes) if is_fp8 else 0
    down_scale_row = (
        (math.ceil(local_inter / block_k) * scale_elem_bytes) if is_fp8 else 0
    )

    in_row = hidden * act_bytes + in_scale_row
    gateup_row = gate_up * dtype_bytes
    down_in_row = local_inter * act_bytes + down_scale_row
    down_out_row = hidden * dtype_bytes

    if use_masked_layout:
        padded_m = (max(1, masked_capacity) // 256 + 1) * 256
        peak_row = in_row + down_in_row + max(gateup_row, down_out_row)
        return e_local * padded_m * peak_row

    all_tokens = _compact_all_tokens(effective_assignments, e_local, block_e=128)
    out_bytes = runner_input_rows * hidden * dtype_bytes
    meta_bytes = (all_tokens + runner_input_rows * model_facts.top_k + e_local) * 4
    if is_cuda_graph:
        # Graph capture disables dispose_tensor; packed_input stays live through down GEMM.
        peak_row = in_row + gateup_row + down_in_row + down_out_row
    else:
        peak_row = max(
            in_row + gateup_row,
            gateup_row + down_in_row,
            down_in_row + down_out_row,
        )
    return meta_bytes + out_bytes + all_tokens * peak_row


def _activation_workspace_bytes(
    routed_slots: int, model_facts: MoeModelFacts, moe_tp_size: int
) -> int:
    """Legacy simple activation workspace helper retained for non-Triton/DeepGEMM backends."""
    if routed_slots <= 0:
        return 0
    local_inter = max(1, model_facts.moe_intermediate_size // max(1, moe_tp_size))
    gate_up = 2 * local_inter if model_facts.is_gated else local_inter
    # Stage 1: cache1 (gate_up) + cache2 (local_inter); Stage 2: cache2 + cache3 (hidden).
    peak_elems = max(gate_up + local_inter, local_inter + model_facts.hidden_size)
    return routed_slots * peak_elems * model_facts.dtype_bytes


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
    *,
    runner_backend: str | None = None,
) -> MoeCapacityBudget:
    """Compute unified MoE token ceilings and peak workspace memory per rank.

    Accurately models:
    - Resident communication slabs allocated once at init (independent of ``M``)
      vs active-batch dispatch/receive tensors.
    - Communication chunking vs compute chunking (``symm_ep`` chunks NVLink
      communication at ``cap`` tokens/rank while still assembling a dense
      ``[ep_size * M, H]`` receive tensor for Triton/DeepGEMM).
    - Runner-specific tensor-lifetime activation peaks (Triton ``cache1/2/3``
      with TMA padding and FP8 temp quantization vs DeepGEMM compact/masked
      buffers and CUDA-graph non-disposal).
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

    resolved_runner = runner_backend or launch.runner_backend
    if resolved_runner == "auto":
        if a2a == "deepep_v2":
            resolved_runner = "deep_gemm"
        else:
            resolved_runner = "triton"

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

    resident_slab_bytes = 0
    active_dispatch_bytes = 0
    chunk_temp_bytes = 0
    comm_chunks = 1
    has_pre_quant_a1 = False
    use_deepgemm_masked = False
    masked_capacity = 0

    if a2a == "none":
        max_prefill_per_rank = prefill_ceiling
        max_dispatch_per_rank = max(max_prefill_per_rank, decode_tokens)
        # StandardDispatcher AllGathers across DP ranks when DP attention is enabled.
        # Without DP attention, each rank already holds the global batch (no AllGather).
        if launch.attn_dp_enabled and attn_dp > 1:
            runner_input_rows = attn_dp * max_dispatch_per_rank
            active_dispatch_bytes = runner_input_rows * hidden * dtype_bytes
        else:
            runner_input_rows = max_dispatch_per_rank
            active_dispatch_bytes = 0
        effective_assignments = runner_input_rows * top_k
    elif a2a == "deepep_v2":
        cap = configured if configured is not None else DEFAULT_DEEPEP_V2_CAPACITY
        max_prefill_per_rank = scattered_prefill
        max_dispatch_per_rank = max(max_prefill_per_rank, decode_tokens)
        # DeepEP v2 compresses dispatched rows to local experts only.
        runner_input_rows = max_dispatch_per_rank
        effective_assignments = max_dispatch_per_rank * top_k
        use_deepgemm_masked = launch.disaggregation_mode == "decode"
        masked_capacity = cap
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
        resident_slab_bytes = _symmetric_slab_bytes(
            cap, ep, hidden, wire_bytes, dtype_bytes
        )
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
        runner_input_rows = max_dispatch_per_rank
        effective_assignments = max_dispatch_per_rank * top_k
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
        resident_slab_bytes = _symmetric_slab_bytes(
            cap, ep, hidden, wire_bytes, dtype_bytes
        )
    elif a2a == "mori":
        cap = configured if configured is not None else DEFAULT_MORI_CAPACITY
        max_prefill_per_rank = (
            0
            if launch.disaggregation_mode == "decode"
            else (chunk_tokens or prefill_ceiling)
        )
        max_dispatch_per_rank = max(max_prefill_per_rank, decode_tokens)
        runner_input_rows = max_dispatch_per_rank
        effective_assignments = max_dispatch_per_rank * top_k
        if launch.disaggregation_mode != "decode" and chunk_tokens > cap:
            errors.append(
                "MoRI per-rank dispatch tokens exceed SGLANG_MORI_NUM_MAX_DISPATCH_TOKENS_PER_RANK: "
                f"required={chunk_tokens}, capacity={cap}."
            )
        resident_slab_bytes = _symmetric_slab_bytes(
            cap, ep, hidden, wire_bytes, dtype_bytes
        )
    elif a2a == "pplx":
        cap = configured if configured is not None else DEFAULT_PPLX_CAPACITY
        max_prefill_per_rank = (
            0 if launch.disaggregation_mode == "decode" else chunk_tokens
        )
        max_dispatch_per_rank = max(max_prefill_per_rank, decode_tokens)
        runner_input_rows = max_dispatch_per_rank
        effective_assignments = max_dispatch_per_rank * top_k
        use_deepgemm_masked = True
        masked_capacity = cap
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
        resident_slab_bytes = _symmetric_slab_bytes(
            cap, ep, hidden, wire_bytes, dtype_bytes
        )
    elif a2a == "nixl":
        cap = configured if configured is not None else DEFAULT_NIXL_CAPACITY
        max_prefill_per_rank = scattered_prefill
        max_dispatch_per_rank = max(max_prefill_per_rank, decode_tokens)
        runner_input_rows = max_dispatch_per_rank
        effective_assignments = max_dispatch_per_rank * top_k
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
        resident_slab_bytes = _symmetric_slab_bytes(
            cap, ep, hidden, wire_bytes, dtype_bytes
        )
    elif a2a == "symm_ep":
        # PR #59594 SymmEP runtime memory profile:
        # 1) Resident double-buffered symmetric lane allocated once at init for
        #    slab_cap = SGLANG_SYMM_EP_MAX_TOKENS_PER_RANK (default 256),
        #    independent of current batch size M.
        # 2) Transparent communication chunking in ceil(M / slab_cap) epochs for
        #    BOTH prefill and decode (including CUDA graph capture, where M and
        #    slab_cap are static capture-time ints).
        # 3) Assembled active-batch recv tensor [EP * M, H] passed uncompressed
        #    into the MoE runner (Triton / DeepGEMM), so the runner allocates
        #    activation workspaces sized for runner_input_rows = EP * M.
        max_prefill_per_rank = scattered_prefill
        max_dispatch_per_rank = max(max_prefill_per_rank, decode_tokens)
        slab_cap = configured if configured is not None else DEFAULT_SYMM_EP_CAPACITY
        if slab_cap <= 0:
            errors.append(
                "SymmEP SGLANG_SYMM_EP_MAX_TOKENS_PER_RANK must be > 0, "
                f"got {slab_cap}."
            )
            slab_cap = DEFAULT_SYMM_EP_CAPACITY
        comm_chunks = (
            max(1, math.ceil(max_dispatch_per_rank / slab_cap))
            if max_dispatch_per_rank > 0
            else 1
        )
        if decode_tokens > slab_cap:
            decode_chunks = math.ceil(decode_tokens / slab_cap)
            warnings.append(
                f"SymmEP per-rank decode CUDA graph tokens ({decode_tokens}) exceed "
                f"single-launch slab capacity ({slab_cap}); runtime will transparently "
                f"chunk across {decode_chunks} static epochs per dispatch/combine. "
                f"Raise SGLANG_SYMM_EP_MAX_TOKENS_PER_RANK >= {decode_tokens} for "
                "single-launch decode."
            )
        if ep > 1 and not platform_facts.has_symm_mem:
            warnings.append(
                "SymmEP NVLink A2A requires CUDA symmetric memory (has_symm_mem=True on SM90+)."
            )
        push_slot_bytes = symm_ep_push_slot_bytes(slab_cap, hidden, top_k, dtype_bytes)
        resident_slab_bytes = 2 * ep * push_slot_bytes
        runner_input_rows = ep * max_dispatch_per_rank
        # Both Triton and DeepGEMM (compact) size their buffers from the full
        # [EP * M, K] topk_ids tensor without host sync.
        effective_assignments = runner_input_rows * top_k
        is_fp8_b128 = _is_block128_fp8(model_facts) and (
            resolved_runner in ("triton", "triton_splitk_fp8")
            or (
                resolved_runner == "deep_gemm"
                and not platform_facts.deepgemm_uses_ue8m0
                and platform_facts.sm_version != 120
            )
        )
        has_pre_quant_a1 = is_fp8_b128
        if is_fp8_b128:
            # recv_q ([EP*M, H] FP8) + recv_s ([EP*M, H/128] FP32)
            # + BF16 placeholder ([EP*M, H] BF16) + routing metadata.
            row_bytes_recv = (
                hidden * (1 + dtype_bytes)
                + (hidden // _SYMM_EP_FP8_GROUP_SIZE) * 4
                + top_k * 8
                + 1
            )
            chunk_row_bytes = (
                hidden + (hidden // _SYMM_EP_FP8_GROUP_SIZE) * 4 + top_k * 8 + 1
            )
        else:
            row_bytes_recv = hidden * dtype_bytes + top_k * 8 + 1
            chunk_row_bytes = row_bytes_recv
        active_dispatch_bytes = runner_input_rows * row_bytes_recv
        if max_dispatch_per_rank > slab_cap:
            chunk_temp_bytes = ep * slab_cap * chunk_row_bytes
    else:
        default_cap = DEFAULT_DEEPEP_CAPACITY if a2a == "deepep" else None
        cap = configured if configured is not None else default_cap
        max_prefill_per_rank = scattered_prefill
        max_dispatch_per_rank = max(max_prefill_per_rank, decode_tokens)
        runner_input_rows = max_dispatch_per_rank
        effective_assignments = max_dispatch_per_rank * top_k
        if cap is not None and decode_tokens > cap:
            warnings.append(
                f"A2A backend {a2a!r} decode graph tokens ({decode_tokens}) exceed capacity ({cap})."
            )
        resident_slab_bytes = _symmetric_slab_bytes(
            cap if cap is not None else max_dispatch_per_rank,
            ep,
            hidden,
            wire_bytes,
            dtype_bytes,
        )

    dispatch_bytes = resident_slab_bytes + active_dispatch_bytes

    if resolved_runner in ("triton", "triton_splitk_fp8"):
        activation_bytes = _estimate_triton_activation_bytes(
            runner_input_rows=runner_input_rows,
            model_facts=model_facts,
            ep_size=ep,
            moe_tp_size=moe_tp,
            has_pre_quant_a1=has_pre_quant_a1,
            block_size_m=64,
            include_out_buffer=True,
        )
        conservative_act = _estimate_triton_activation_bytes(
            runner_input_rows=runner_input_rows,
            model_facts=model_facts,
            ep_size=ep,
            moe_tp_size=moe_tp,
            has_pre_quant_a1=has_pre_quant_a1,
            block_size_m=128,
            include_out_buffer=True,
        )
    elif resolved_runner == "deep_gemm":
        activation_bytes = _estimate_deepgemm_activation_bytes(
            runner_input_rows=runner_input_rows,
            effective_assignments=effective_assignments,
            model_facts=model_facts,
            platform_facts=platform_facts,
            ep_size=ep,
            moe_tp_size=moe_tp,
            is_cuda_graph=launch.enable_cuda_graph,
            use_masked_layout=use_deepgemm_masked,
            masked_capacity=masked_capacity,
        )
        conservative_act = _estimate_deepgemm_activation_bytes(
            runner_input_rows=runner_input_rows,
            effective_assignments=effective_assignments,
            model_facts=model_facts,
            platform_facts=platform_facts,
            ep_size=ep,
            moe_tp_size=moe_tp,
            is_cuda_graph=True,
            use_masked_layout=use_deepgemm_masked,
            masked_capacity=masked_capacity,
        )
    else:
        activation_bytes = _activation_workspace_bytes(
            effective_assignments, model_facts, moe_tp
        )
        conservative_act = activation_bytes

    total_bytes = dispatch_bytes + max(activation_bytes, chunk_temp_bytes)
    combine_out_bytes = (
        max_dispatch_per_rank * hidden * dtype_bytes if a2a == "symm_ep" else 0
    )
    # Conservative OOM-admission upper bound: worst-case padding + combine output
    # + chunk temp + 15% PyTorch caching-allocator block-rounding headroom + 16 MiB
    # small-batch segment floor when active.
    raw_upper = dispatch_bytes + max(
        conservative_act + combine_out_bytes, chunk_temp_bytes
    )
    upper_bound_bytes = (
        int(math.ceil(raw_upper * 1.15)) + (16 << 20) if raw_upper > 0 else 0
    )

    if (
        a2a == "none"
        and launch.attn_dp_enabled
        and attn_dp > 1
        and total_bytes >= _STANDARD_EP_WARN_BYTES
    ):
        warnings.append(
            f"StandardDispatcher (moe_a2a_backend='none') with attn_dp_size={attn_dp} "
            f"and ep_size={ep} performs an O(attn_dp) AllGather expanding "
            f"{max_dispatch_per_rank} tokens/rank to {runner_input_rows} tokens "
            f"(~{total_bytes / float(1 << 30):.2f} GiB peak MoE workspace/rank). "
            "Consider a token-compressing A2A backend such as deepep_v2 or flashinfer_nvlink_one_sided."
        )

    return MoeCapacityBudget(
        a2a_backend=a2a,
        ep_size=ep,
        max_dispatch_tokens_per_rank=max_dispatch_per_rank,
        max_prefill_tokens_per_rank=max_prefill_per_rank,
        estimated_dispatch_buffer_bytes=dispatch_bytes,
        estimated_activation_workspace_bytes=activation_bytes,
        estimated_total_moe_workspace_bytes=total_bytes,
        resident_comm_slab_bytes=resident_slab_bytes,
        active_dispatch_buffer_bytes=active_dispatch_bytes,
        runner_input_rows=runner_input_rows,
        comm_chunks_per_dispatch=comm_chunks,
        runner_backend=resolved_runner,
        estimated_peak_workspace_upper_bound_bytes=upper_bound_bytes,
        warnings=tuple(warnings),
        errors=tuple(errors),
    )
