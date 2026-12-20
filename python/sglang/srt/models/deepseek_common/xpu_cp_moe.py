"""XPU prefill-CP MoE that all-gathers MXFP4 rows instead of bf16 rows.

The default CP MoE gathers every CP rank's bf16 tokens, routes and runs the
experts on all of them, and reduce-scatters the result. Here each rank routes
its own tokens, runs the replicated shared expert on them, quantizes them to
the experts' MXFP4 A operand and all-gathers one packed byte row per token
(E2M1 data, E8M0 exponents, top-k weights and ids), about 0.27x the bf16 bytes.
The quantization is per token, so the experts see the same bytes as before.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.layers.dp_attention import attn_cp_all_gather_into_tensor
from sglang.srt.layers.moe import get_moe_a2a_backend
from sglang.srt.layers.moe.topk import StandardTopKOutput, TopKOutputChecker
from sglang.srt.models.deepseek_common import dsv41_xpu
from sglang.srt.runtime_context import get_parallel

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

_MXFP4_GROUP = 32


def xpu_cp_prequant_moe_enabled(moe) -> bool:
    """Static half of the gate: DeepSeek-V4.1 XPU CP, parallel layout and MoE shape."""
    if not (dsv41_xpu.cp_enabled() and dsv41_xpu.moe_mxfp4_input_enabled()):
        return False

    parallel = get_parallel()
    return (
        _experts_take_mxfp4_rows(moe.experts)
        and parallel.attn_cp_size > 1
        and parallel.attn_cp_size == parallel.tp_size
        and get_moe_a2a_backend().is_none()
        and moe._shared_expert_tp1
        and moe.num_fused_shared_experts == 0
        and not moe.is_hash
        and moe.gate.e_score_correction_bias_vl is None
        and moe.config.hidden_size % _MXFP4_GROUP == 0
    )


def _experts_take_mxfp4_rows(experts) -> bool:
    """The experts' XPU apply hands pre-quantized MXFP4 rows to fused_experts."""
    from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsFusedMoEMethod,
    )
    from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a16_mxfp4_moe import (
        CompressedTensorsW4A16Mxfp4MoE,
    )

    # Exact type: the W4A4 subclass runs a kernel without that input.
    return (
        isinstance(experts.quant_method, CompressedTensorsFusedMoEMethod)
        and type(experts.scheme) is CompressedTensorsW4A16Mxfp4MoE
    )


def _pack_rows(q, s, topk_weights, topk_ids) -> torch.Tensor:
    # One uint8 row per token: [E2M1 | E8M0 | fp32 weights | int32 ids].
    parts = [
        q,
        s,
        topk_weights.to(torch.float32).contiguous().view(torch.uint8),
        topk_ids.to(torch.int32).contiguous().view(torch.uint8),
    ]
    return torch.cat(parts, dim=1)


def _unpack_rows(packed: torch.Tensor, hidden: int, topk: int):
    q_bytes, s_bytes, k_bytes = hidden // 2, hidden // _MXFP4_GROUP, 4 * topk
    q = packed[:, :q_bytes]
    s = packed[:, q_bytes : q_bytes + s_bytes].contiguous()
    off = q_bytes + s_bytes
    topk_weights = packed[:, off : off + k_bytes].contiguous().view(torch.float32)
    topk_ids = packed[:, off + k_bytes : off + 2 * k_bytes].contiguous()
    return q, s, topk_weights, topk_ids.view(torch.int32)


def run_xpu_cp_prequant_moe(
    moe,
    hidden_states: torch.Tensor,
    forward_batch: ForwardBatch,
    reduce_to_local,
) -> Optional[torch.Tensor]:
    """MoE output for this CP rank's rows, or None when the batch must take the
    bf16 path (top-k in a non-standard format). ``reduce_to_local`` sums the
    rank-major routed output over TP and returns this rank's rows."""
    from sgl_kernel.mxfp4_act_quant import quantize_mxfp4_rows

    from sglang.srt.models.deepseek_common.moe_transport import every_row_routed

    num_local, hidden = hidden_states.shape
    with every_row_routed(forward_batch, num_local):
        router_logits = moe.gate(hidden_states, None)
        topk_output = moe.topk(hidden_states, router_logits)
    if not TopKOutputChecker.format_is_standard(topk_output):
        return None
    topk = topk_output.topk_ids.shape[1]
    shared = moe._forward_shared_experts(hidden_states)

    q, s = quantize_mxfp4_rows(hidden_states.contiguous())
    local = _pack_rows(q, s, topk_output.topk_weights, topk_output.topk_ids)
    del q, s
    gathered = local.new_empty(
        (num_local * get_parallel().attn_cp_size, local.shape[1])
    )
    attn_cp_all_gather_into_tensor(gathered, local)
    del local
    target = _fp8_combine_target(hidden_states, gathered.shape[0])
    if target is not None:
        from sgl_kernel.fp8_reduce_scatter import fp8_push_reduce_scatter_quantized
        from sgl_kernel.moe_combine_triton import combine_to_fp8_blocks

        with combine_to_fp8_blocks(target) as written:
            routed = _run_experts(moe, gathered, hidden, topk, forward_batch)
        # Every rank must enter the same collective. A rank whose experts got no
        # rows never combines and its routed output is zeros: send zero blocks.
        if not written[0]:
            target.q.view(torch.uint8).zero_()
            target.s.zero_()
        out = torch.empty_like(hidden_states)
        return fp8_push_reduce_scatter_quantized(
            target.q,
            target.s,
            routed[target.own_start : target.own_end],
            get_parallel().tp_group.device_group,
            out,
            add=None if shared is None else shared.contiguous(),
        )
    routed = _run_experts(moe, gathered, hidden, topk, forward_batch)
    out = reduce_to_local(routed)
    if shared is not None:
        out += shared
    return out


def _fp8_combine_target(hidden_states: torch.Tensor, rows: int):
    """Where the MoE combine writes e4m3 rows for the FP8 reduce-scatter, or None
    when the CP reduce does not take that path."""
    if not dsv41_xpu.cp_fp8_comm_enabled():
        return None
    from sgl_kernel import ccl
    from sgl_kernel.moe_combine_triton import Fp8BlockTarget, use_triton_combine

    parallel = get_parallel()
    num_local, hidden = hidden_states.shape
    # The same condition as cp_reduce_to_local_shard's reduce-scatter branch.
    if not (
        parallel.attn_cp_size == parallel.tp_size
        and parallel.tp_rank == parallel.attn_cp_rank
        and use_triton_combine()
        and hidden % 128 == 0
        and hidden_states.dtype == torch.bfloat16
        and ccl.fp8_reduce_scatter_enabled(parallel.tp_group.device_group)
    ):
        return None
    start = parallel.attn_cp_rank * num_local
    return Fp8BlockTarget(
        q=hidden_states.new_empty((rows, hidden), dtype=torch.float8_e4m3fn),
        s=hidden_states.new_empty((rows, hidden // 128), dtype=torch.float32),
        own_start=start,
        own_end=start + num_local,
    )


def _run_experts(moe, gathered, hidden, topk, forward_batch) -> torch.Tensor:
    """Routed (scale-final) output of the gathered packed rows, rank-major."""
    from sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe import (
        maybe_fuse_routed_scale_and_shared_add,
    )
    from sglang.srt.models.deepseek_common.moe_transport import every_row_routed

    q_all, s_all, weights_all, ids_all = _unpack_rows(gathered, hidden, topk)
    num_rows = gathered.shape[0]
    # Shape and dtype only: the experts read the MXFP4 rows.
    placeholder = q_all.new_empty((1, hidden), dtype=torch.bfloat16).expand(
        num_rows, hidden
    )
    with every_row_routed(forward_batch, num_rows):
        routed = moe.experts(
            placeholder,
            StandardTopKOutput(weights_all, ids_all, None),
            pre_quant_input=(q_all, s_all),
        )
    return maybe_fuse_routed_scale_and_shared_add(
        moe.experts, routed, None, moe.routed_scaling_factor
    )
