"""Gather a CP extend's MoE rows as FP8, routed and quantized on each rank.

Each CP rank routes and FP8-quantizes its own BF16 rows and packs the values,
scales, routing weights and expert ids into one payload; a single gather over
attention CP replaces the BF16 gather. The residual stays on the source rows,
and the output returns to them with the reduce-scatter of the BF16 path.
"""

import logging
from contextlib import contextmanager, nullcontext
from functools import cached_property
from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.layers import layernorm_sp
from sglang.srt.layers.cp.interleave import attn_cp_interleave_gather
from sglang.srt.layers.layer_boundary.contracts import BatchVariant
from sglang.srt.layers.layer_boundary.layout import (
    CpTransportPolicy,
    Layout,
    SumGroup,
    TokenAxis,
    resolve_cp_transport_policy,
    token_axis_sizes,
)
from sglang.srt.layers.layer_boundary.ops import attn_cp_interleave_reduce_scatter
from sglang.srt.layers.layer_boundary.row_transport import (
    ComputeTransport,
    RowTransport,
    TransportRows,
)
from sglang.srt.layers.moe.utils import get_moe_a2a_backend, get_moe_runner_backend
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.models.deepseek_common.moe_transport import every_row_routed
from sglang.srt.runtime_context import get_exec, get_forward, get_parallel

logger = logging.getLogger(__name__)

_bf16_fallback_logged = False


def _log_bf16_fallback(reason: str) -> None:
    global _bf16_fallback_logged
    if not _bf16_fallback_logged:
        _bf16_fallback_logged = True
        logger.info(
            "SGLANG_OPT_CP_MOE_FP8_TRANSPORT: keeping the BF16 gather: %s", reason
        )


def cp_moe_fp8_transport_enabled() -> bool:
    """Whether the opt-in is set and the parallel topology supports it. A
    model resolves this once, before declaring its layers."""
    if not envs.SGLANG_OPT_CP_MOE_FP8_TRANSPORT.get():
        return False
    p = get_parallel()
    runner = get_moe_runner_backend()
    supported = (
        p.enable_prefill_cp
        and p.enable_cp_tp_group_sharing
        and p.cp_strategy == "interleave"
        and p.attn_cp_size == p.tp_size
        and p.attn_cp_size > 1
        and p.attn_tp_size == 1
        and p.attn_dp_size == 1
        and p.moe_dp_size == 1
        and p.moe_ep_size == 1
        and p.pp_size == 1
        and not p.enable_cp_decode_attn_tp
        and not p.enable_attn_tp_input_scattered
        and not layernorm_sp.layernorm_sp_enabled()
        and get_moe_a2a_backend().is_none()
        and (runner.is_triton() or runner.is_deep_gemm())
        # The gather and the return are the equal-shard attention-CP pair.
        and resolve_cp_transport_policy() is CpTransportPolicy.ATTN_CP_EQUAL
    )
    if not supported:
        _log_bf16_fallback("unsupported parallel topology or MoE backend")
    return supported


def cp_moe_fp8_row_transport(bind=None) -> RowTransport:
    """A sparse MoE stage's rows: a CP extend computes on rows gathered over
    attention CP; every other batch keeps the stage's own rows."""
    axes = token_axis_sizes(cp_active=True)
    source = Layout.sharded_over(TokenAxis.ATTN_DP, TokenAxis.ATTN_CP, axis_sizes=axes)
    rows = dict.fromkeys(BatchVariant)
    rows[BatchVariant.CONTEXT_PARALLEL] = TransportRows(
        source, Layout.sharded_over(axis_sizes=axes), source, SumGroup.MOE_OUTPUT
    )
    return RowTransport(rows, bind)


def _fp8_ineligible_reason(moe) -> Optional[str]:
    """Why this MoE layer cannot take FP8 rows, or None when it can."""
    if (
        moe.reduce_results
        or moe.is_hash
        or moe.gate.e_score_correction_bias_vl is not None
        or get_exec().moe.enable_eplb
    ):
        return "requires a standard, unreduced MoE"
    eligible, reason = moe.compute_routed_moe_prequant_eligible()
    if not eligible:
        return reason
    if moe.num_fused_shared_experts != 1:
        eligible, reason = moe.compute_shared_moe_prequant_eligible()
        if not eligible:
            return reason
    runner = moe.experts.quant_method.runner
    if runner.runner_backend.is_triton():
        if runner.fused_func is None:
            return "triton fused func unavailable"
    elif runner.runner_backend.is_deep_gemm():
        from sglang.srt.layers import deep_gemm_wrapper
        from sglang.srt.layers.moe.moe_runner import deep_gemm_sm120

        if (
            torch.cuda.get_device_capability() != (9, 0)
            or deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
            or not deep_gemm_sm120.use_swizzle()
        ):
            return "DeepGEMM prequant requires SM90 and FP32 scales"
    else:
        return "requires the triton or deep_gemm MoE runner"
    return None


class CpMoeFp8Bind:
    def __init__(self, moe):
        self.moe = moe

    @cached_property
    def runner_backend(self):
        """The routed runner backend that takes FP8 rows, or None. Read at the
        first forward: weight loading finalizes the runner."""
        reason = _fp8_ineligible_reason(self.moe)
        if reason is not None:
            _log_bf16_fallback(reason)
            return None
        return self.moe.experts.quant_method.runner.runner_backend

    def __call__(self, hidden_states, forward_batch, context, rows, overlapped):
        return CpMoeFp8Transport(self, hidden_states, forward_batch, rows)


class CpMoeFp8Transport(ComputeTransport):
    """One CP extend's MoE operand: FP8 rows routed on each rank, or the BF16
    rows when not every rank can take FP8."""

    sum_in_return = True

    def __init__(self, bind, hidden_states, forward_batch, rows):
        self.moe = bind.moe
        self.runner_backend = bind.runner_backend
        self.rows = rows
        self.batch = forward_batch
        self.source_rows = hidden_states.shape[0]
        self.input = hidden_states
        self.prepared = None
        if self._takes_fp8(hidden_states):
            self.prepared = self._gather_fp8(hidden_states)
        else:
            self.input = attn_cp_interleave_gather(hidden_states)

    def _takes_fp8(self, hidden_states) -> bool:
        # All CP ranks join one gather, so every check must agree across them.
        num_rows = hidden_states.shape[0]
        if (
            self.runner_backend is None
            or hidden_states.dtype != torch.bfloat16
            or not hidden_states.is_contiguous()
            # The shared expert takes the gathered scales column-major, which
            # needs a row count that is a multiple of 4.
            or not num_rows
            or num_rows % 4
            # The piecewise-graph MoE op drops a prequantized input.
            or is_in_tc_piecewise_cuda_graph()
        ):
            return False
        if not self.runner_backend.is_deep_gemm():
            return True
        from sglang.srt.layers.moe.moe_runner import deep_gemm_sm120
        from sglang.srt.layers.moe.moe_runner.deep_gemm import (
            rank_uniform_masked_layout_choice,
        )

        if not deep_gemm_sm120.allows_masked_standard_layout():
            return True
        # Prequantized rows take only the compact layout: keep BF16 where the
        # masked layout is chosen, or is not yet decided alike on every rank.
        experts = self.moe.experts
        masked = rank_uniform_masked_layout_choice(
            experts.moe_runner_config,
            experts.quant_method.get_deep_gemm_quant_info(experts),
            num_rows * get_parallel().attn_cp_size,
            hidden_states.shape[1],
        )
        return masked is False

    def _gather_fp8(self, hidden_states):
        from sglang.kernels.ops.quantization.fp8_kernel import (
            sglang_per_token_group_quant_fp8,
        )
        from sglang.kernels.ops.quantization.moe_fp8_packet import (
            pack_moe_fp8,
            unpack_moe_fp8,
        )
        from sglang.srt.layers.moe.topk import TopKOutputChecker

        moe = self.moe
        # Route the BF16 rows, never their FP8 reconstruction.
        topk = moe.gate_and_topk(hidden_states)
        assert TopKOutputChecker.format_is_standard(topk)
        q, scale = sglang_per_token_group_quant_fp8(hidden_states, 128)
        payload = pack_moe_fp8(q, scale, topk.topk_weights, topk.topk_ids)
        return unpack_moe_fp8(
            attn_cp_interleave_gather(payload),
            hidden_states.shape[1],
            topk.topk_ids.shape[1],
        )

    @contextmanager
    def scope(self):
        with (
            get_forward().scoped(defer_moe_finalize=False),
            (
                every_row_routed(self.batch, self.input.shape[0])
                if self.prepared is None
                else nullcontext()
            ),
        ):
            yield

    def forward(self, gemm_output_zero_allocator=None):
        if self.prepared is None:
            return self.moe(self.input, self.batch, gemm_output_zero_allocator)
        from sglang.srt.layers.moe.topk import StandardTopKOutput

        q, scale, weights, ids = self.prepared
        return self.moe.forward_gathered_prequant(
            self.input.new_empty(q.shape),
            StandardTopKOutput(weights, ids, None),
            (q, scale),
        )

    def return_output(self, output):
        output = attn_cp_interleave_reduce_scatter(output)
        if output.shape[0] != self.source_rows:
            raise ValueError("CP MoE transport did not return its source rows")
        return output

    def release(self):
        self.input = self.prepared = None
