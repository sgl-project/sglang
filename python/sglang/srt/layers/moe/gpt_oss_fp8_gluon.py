"""Native SGLang integration of the gfx1250 Gluon FP8 MoE for GPT-OSS."""

from __future__ import annotations

import logging
from typing import Optional

import torch

from sglang.srt.layers.moe.gluon_backend import GluonMoeBackend

logger = logging.getLogger(__name__)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _is_per_tensor_fp8(quant_method) -> bool:
    from sglang.srt.layers.quantization.fp8 import Fp8MoEMethod

    return (
        isinstance(quant_method, Fp8MoEMethod)
        and not quant_method.block_quant
        and not quant_method.use_mxfp8
        and not quant_method.is_fp4_expert
    )


def _expert_contract_gaps(experts) -> list[str]:
    runner_config = experts.moe_runner_config
    checks = {
        "gated SwiGLU with alpha and clamp limit": runner_config.is_gated
        and runner_config.gemm1_alpha is not None
        and runner_config.gemm1_clamp_limit is not None,
        "interleaved gate/up": runner_config.gate_up_interleaved,
        "router weight applied after the experts": not runner_config.apply_router_weight_on_input,
        "expert biases": experts.with_bias,
    }
    return [name for name, valid in checks.items() if not valid]


def validate_gluon_quant_method(layer, quant_method) -> None:
    """Accept only the GPT-OSS per-tensor FP8 expert ABI consumed by this backend."""

    gaps = _expert_contract_gaps(layer)
    if gaps:
        raise ValueError(
            "--moe-runner-backend gluon with FP8 experts is implemented only for "
            "GPT-OSS; this MoE layer does not match its expert contract: "
            + ", ".join(gaps)
        )
    if not _is_per_tensor_fp8(quant_method):
        raise ValueError(
            "--moe-runner-backend gluon supports only per-tensor FP8 experts "
            "(--quantization fp8) for GPT-OSS; block, MXFP8 and FP4 experts "
            f"are not supported (got {type(quant_method).__name__})."
        )


def _ep_sort(
    *,
    routing_mod,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    expert_map: torch.Tensor,
    num_local_experts: int,
    num_valid: torch.Tensor,
    n_expts_tot: int,
):
    # Gates owned by other ranks get no GEMM block and are masked out by gate_valid;
    # num_valid is the non-padded token count, a (1,) int32 tensor.
    import triton

    num_tokens, topk = topk_ids.shape
    n_gates = num_tokens * topk
    device = topk_ids.device

    # Same block_m heuristic as aiter ``routing()``, keyed off the global expert count.
    tokens_per_expt = max(1, n_gates // n_expts_tot)
    block_m = max(16, min(triton.next_power_of_2(tokens_per_expt), 128))
    expt_data_bufs = routing_mod._compute_expt_data_internal(
        num_local_experts, n_gates, block_m, device
    )
    token_offs_raw, token_offs_pad, block_pid_map = expt_data_bufs[:3]

    hist_full, gather_idx, scatter_idx, gate_scal, gate_valid, _ = (
        routing_mod.ep_sort_routing(
            topk_weights,
            topk_ids,
            expert_map,
            num_local_experts,
            num_valid,
            num_tokens,
            topk,
            n_gates,
            expt_data_bufs,
        )
    )
    hist = hist_full[:num_local_experts]
    expt_data = routing_mod.ExptData(
        hist, token_offs_raw, token_offs_pad, block_pid_map
    )
    routing_data = routing_mod.RoutingData(
        block_m, gate_scal, hist, num_local_experts, topk, expt_data
    )
    return routing_data, gather_idx, scatter_idx, gate_valid


class GptOssFp8GluonMoeBackend(GluonMoeBackend):
    """Strict GPT-OSS W8A8 per-tensor FP8 MoE on gfx1250 with EP-aware routing."""

    def __init__(self) -> None:
        self.layer = None
        self.experts = None
        self.parameters = None

    def bind(self, layer: torch.nn.Module, experts) -> None:
        from sglang.srt import utils
        from sglang.srt.layers.moe import get_moe_a2a_backend
        from sglang.srt.layers.moe.fused_moe_triton.aiter_mxfp4_w4a8_moe import (
            _import_aiter_w4a8,
        )
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
        from sglang.srt.runtime_context import get_exec, get_parallel

        runner_config = experts.moe_runner_config
        checks = {
            "gfx1250 GPU": utils.is_gfx1250_supported(),
            # Exact type: DeepEPMoE subclasses FusedMoE with an A2A forward contract.
            "FusedMoE experts": type(experts) is FusedMoE,
            "per-tensor FP8 experts": _is_per_tensor_fp8(experts.quant_method),
            "no A2A MoE": get_moe_a2a_backend().is_none(),
            "MoE TP size 1": experts.moe_tp_size == 1,
            "no EPLB or redundant experts": not get_exec().moe.enable_eplb
            and get_exec().moe.ep_num_redundant_experts == 0,
            "no DWDP": get_parallel().dwdp_size == 1,
            "MoE DP size 1": get_parallel().moe_dp_size == 1,
            "aiter routing available": _import_aiter_w4a8() is not None,
        }
        unsupported = _expert_contract_gaps(experts) + [
            name for name, valid in checks.items() if not valid
        ]
        _require(
            not unsupported,
            f"GPT-OSS Gluon MoE layer {layer.layer_id} has unsupported contract: "
            + ", ".join(unsupported),
        )

        self.layer = layer
        self.experts = experts
        self.top_k = experts.top_k
        self.num_experts = experts.num_experts
        self.num_local_experts = experts.num_local_experts
        self.ep_rank = experts.moe_ep_rank
        self.alpha = float(runner_config.gemm1_alpha)
        self.limit = float(runner_config.gemm1_clamp_limit)
        self.routing_mod = _import_aiter_w4a8()[0]

    def prepare_weights(self) -> None:
        from sglang.srt.layers.moe.fused_moe_triton.aiter_mxfp4_w4a8_moe import (
            build_ep_expert_map,
        )

        _require(
            not torch.cuda.is_current_stream_capturing(),
            "GPT-OSS Gluon weights must be prepared before CUDA graph capture",
        )
        e = self.experts
        w13, w2 = e.w13_weight, e.w2_weight
        w13_scale, w2_scale = e.w13_weight_scale, e.w2_weight_scale
        b13, b2 = e.w13_weight_bias, e.w2_weight_bias
        local = self.num_local_experts
        _require(
            w13.dtype == torch.float8_e4m3fn and w2.dtype == torch.float8_e4m3fn,
            f"GPT-OSS Gluon MoE needs float8_e4m3fn experts, got {w13.dtype}/{w2.dtype}",
        )
        _require(
            w13.dim() == 3
            and w2.dim() == 3
            and w13.shape[0] == local
            and w2.shape[0] == local
            and w13.shape[1] == 2 * w2.shape[2]
            and w13.shape[2] == w2.shape[1]
            and w13.stride(-1) == 1
            and w2.stride(-1) == 1,
            f"Unsupported expert layout w13={tuple(w13.shape)} w2={tuple(w2.shape)}",
        )
        _require(
            w13_scale.numel() == local and w2_scale.numel() == local,
            "GPT-OSS Gluon MoE needs one weight scale per expert, got "
            f"{tuple(w13_scale.shape)}/{tuple(w2_scale.shape)}",
        )
        _require(
            b13.shape[0] == local
            and b13.shape[1] <= w13.shape[1]
            and tuple(b2.shape) == (local, w2.shape[1]),
            "GPT-OSS Gluon MoE needs gate_up and down biases, got "
            f"{tuple(b13.shape)}/{tuple(b2.shape)} for "
            f"w13={tuple(w13.shape)} w2={tuple(w2.shape)}",
        )
        if b13.shape[1] < w13.shape[1]:
            # Padded gate/up rows carry zero weights; give them zero bias too.
            _require(
                w13[:, b13.shape[1] :].float().abs().amax().item() == 0.0,
                "gate_up weight rows past the bias width are not zero padding",
            )
            b13 = torch.nn.functional.pad(b13, (0, w13.shape[1] - b13.shape[1]))
        if self.layer.layer_id == 0:
            logger.info(
                "GPT-OSS Gluon FP8 MoE: w13=%s w2=%s b13=%s/%s b2=%s/%s "
                "local_experts=%d ep_rank=%d",
                tuple(w13.shape),
                tuple(w2.shape),
                tuple(e.w13_weight_bias.shape),
                b13.dtype,
                tuple(b2.shape),
                b2.dtype,
                local,
                self.ep_rank,
            )
        self.hidden_size = w13.shape[2]
        self.intermediate_size = w2.shape[2]
        self.parameters = (
            w13,
            w13_scale.reshape(local).float().contiguous(),
            b13.contiguous(),
            w2,
            w2_scale.reshape(local).float().contiguous(),
            b2.contiguous(),
        )
        # None for dynamic activation quant (the --quantization fp8 online path).
        self.a13_scale = e.w13_input_scale
        self.a2_scale = e.w2_input_scale
        self.expert_map = build_ep_expert_map(
            num_experts=self.num_experts,
            num_local_experts=local,
            ep_rank=self.ep_rank,
            device=w13.device,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        gemm_output_zero_allocator=None,
        input_ids: Optional[torch.Tensor] = None,
        input_ids_global: Optional[torch.Tensor] = None,
        skip_shared_experts: bool = False,
        num_token_non_padded: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from sglang.srt.layers.moe.topk import resolve_routing_inputs

        _require(
            self.parameters is not None,
            "GPT-OSS Gluon weights were not prepared after checkpoint loading",
        )
        _require(
            hidden_states.ndim == 2
            and hidden_states.shape[1] == self.hidden_size
            and hidden_states.dtype == torch.bfloat16,
            f"GPT-OSS Gluon MoE requires BF16 [M, {self.hidden_size}] input",
        )
        if hidden_states.shape[0] == 0:
            return hidden_states.new_empty(hidden_states.shape)

        num_token_non_padded, _ = resolve_routing_inputs(
            layer_id=self.layer.layer_id,
            is_draft=False,
            num_token_non_padded=num_token_non_padded,
        )
        router_logits, _ = self.layer.router(hidden_states)
        topk_output = self.layer.topk(
            hidden_states, router_logits, num_token_non_padded=num_token_non_padded
        )
        return self._run_experts(
            hidden_states=hidden_states,
            topk_weights=topk_output.topk_weights,
            topk_ids=topk_output.topk_ids,
            num_token_non_padded=num_token_non_padded,
        )

    def _run_experts(
        self,
        *,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        num_token_non_padded: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """This rank's partial MoE output; the caller's all-reduce sums the EP ranks."""
        from aiter.ops.triton.moe.reduce import reduce_grouped

        from sglang.kernels.ops.moe.gluon_moe_gfx1250.moe_gemm_a8w8 import (
            moe_gemm_a8w8,
        )
        from sglang.kernels.ops.quantization.fp8_kernel import scaled_fp8_quant

        num_tokens = hidden_states.shape[0]
        w13, w13_scale, b13, w2, w2_scale, b2 = self.parameters
        top_k = self.top_k
        if num_token_non_padded is None:
            num_valid = torch.full(
                (1,), num_tokens, dtype=torch.int32, device=hidden_states.device
            )
        else:
            num_valid = num_token_non_padded.to(torch.int32).reshape(1)
        routing_data, gather_idx, scatter_idx, gate_valid = _ep_sort(
            routing_mod=self.routing_mod,
            topk_ids=topk_ids.to(torch.int32).contiguous(),
            topk_weights=topk_weights.to(torch.float32).contiguous(),
            expert_map=self.expert_map,
            num_local_experts=self.num_local_experts,
            num_valid=num_valid,
            n_expts_tot=self.num_experts,
        )

        n_gates = num_tokens * top_k
        x_fp8, x_scale = scaled_fp8_quant(hidden_states, self.a13_scale)
        # Rows of gates owned by another rank are never written; keep them zero
        # so the dynamic per-tensor scale of the intermediate ignores them.
        intermediate = torch.zeros(
            (n_gates, self.intermediate_size),
            dtype=torch.bfloat16,
            device=hidden_states.device,
        )
        moe_gemm_a8w8(
            x=x_fp8,
            x_scale=x_scale,
            w=w13,
            w_scale=w13_scale,
            bias=b13,
            routing_data=routing_data,
            gather_indx=gather_idx,
            apply_swiglu=True,
            alpha=self.alpha,
            limit=self.limit,
            out=intermediate,
        )
        h_fp8, h_scale = scaled_fp8_quant(intermediate, self.a2_scale)
        expert_out = moe_gemm_a8w8(
            x=h_fp8,
            x_scale=h_scale,
            w=w2,
            w_scale=w2_scale,
            bias=b2,
            routing_data=routing_data,
            gammas=routing_data.gate_scal,
            out_dtype=torch.bfloat16,
        )
        output = torch.empty_like(hidden_states)
        return reduce_grouped(
            expert_out[None],
            scatter_idx.view(-1, top_k),
            output,
            indx_valid=gate_valid.view(-1, top_k),
        )
