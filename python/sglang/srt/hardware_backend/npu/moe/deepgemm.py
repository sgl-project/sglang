# SPDX-License-Identifier: Apache-2.0
"""DeepGEMM-Ascend MegaMoE for MXFP4 routed experts and MXFP8 shared experts.

Weight packing adapted from randgun/sglang's dsv41-perf-1202.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from sglang.srt.hardware_backend.npu.moe.mega_moe import _BUFFER_NAME
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.layers.moe.utils import is_sbo_enabled, is_tbo_enabled
from sglang.srt.runtime_context import (
    get_buffer,
    get_disagg,
    get_exec,
    get_parallel,
    get_schedule,
    max_speculative_num_draft_tokens,
)

if TYPE_CHECKING:
    from deep_gemm import SymmBuffer

    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher.ascend_ops import _MegaMoEState
    from sglang.srt.runtime_context import ParallelContext

# DeepGEMM's low-latency path reserves 16 blocks of 256 routing slots
# per source rank and expert (kNumFastSrcSlotsPerExpert).
LOW_LATENCY_MAX_ROWS = 4096
_COMBINE_MASK_BITS = 32


def workspace_capacity(prefill_rows: int) -> int:
    """Maximum token rows per rank across the phases this worker serves."""
    pd = get_disagg()
    fixed_role = None if pd.enable_pd_role_switch else pd.disaggregation_mode
    schedule = get_schedule()
    if fixed_role == "decode":
        prefill_rows = 0
    elif (schedule.chunked_prefill_size or 0) <= 0:
        # Without chunking, the first prompt can exceed max_prefill_tokens.
        raise ValueError("DeepGEMM MegaMoE requires --chunked-prefill-size > 0")
    if fixed_role == "prefill":
        return prefill_rows

    max_requests = schedule.max_running_requests
    if max_requests is None:
        # KV sizing runs later. Match the per-worker cap in resolve_max_num_reqs.
        requests_per_rank = 4096
    else:
        requests_per_rank = max(1, max_requests // get_parallel().attn_dp_size)
    tokens_per_request = max_speculative_num_draft_tokens() or 1
    decode_rows = requests_per_rank * tokens_per_request
    return max(prefill_rows, decode_rows)


def should_scale_in_topk(top_k: int) -> bool:
    """Choose where to scale routed experts before the router is constructed."""
    if not 1 <= top_k <= _COMBINE_MASK_BITS:
        raise ValueError(
            f"DeepGEMM requires routed Top-K in [1, {_COMBINE_MASK_BITS}], got {top_k}"
        )

    from sgl_kernel_npu.operators.moe import get_deepgemm_mega_moe_capabilities

    # Post-scaling needs one extra mask bit for the shared FFN.
    caps = get_deepgemm_mega_moe_capabilities()
    return top_k == _COMBINE_MASK_BITS or not caps.supports_post_scale


def _validate_runtime_config(
    config: MoeRunnerConfig, parallel: ParallelContext
) -> None:
    from sglang.srt.hardware_backend.npu.quantization.fp4_moe_methods import (
        NPUW4A8MXFP4FusedMoEMethod,
    )
    from sglang.srt.runtime_context import get_model

    execution = get_exec()
    if execution.deterministic.enable_deterministic_inference:
        raise ValueError("DeepGEMM MegaMoE does not support deterministic inference")
    if execution.features.enable_memory_saver:
        raise ValueError("DeepGEMM MegaMoE does not support --enable-memory-saver")
    if get_model().weight_cache_mode != "off":
        raise ValueError("DeepGEMM packed weights require --weight-cache-mode off")

    tp, ep = parallel.tp_group, parallel.moe_ep_group
    if not is_npu_arch35():
        raise ValueError("DeepGEMM MegaMoE requires NPU arch35")
    if tp.ranks != ep.ranks or parallel.attn_dp_size != ep.world_size:
        raise ValueError(
            "DeepGEMM requires TP and EP ranks in the same order and one "
            "attention DP shard per EP rank (e.g. --tp-size 8 --attn-dp-size 8 "
            "--ep-size 8)"
        )
    if is_sbo_enabled() or is_tbo_enabled():
        raise ValueError(
            "DeepGEMM MegaMoE shares one workspace and cannot overlap batches"
        )

    # The NPU EPLB migrator cannot move DeepGEMM's packed expert weights.
    if execution.moe.enable_eplb:
        raise ValueError("DeepGEMM requires fixed expert placement. Disable EPLB.")

    # Online W4A8 uses the same GMM kernels but skips the DeepGEMM packing step.
    method = config.layer.quant_method
    if not isinstance(method, NPUW4A8MXFP4FusedMoEMethod):
        raise ValueError(
            "DeepGEMM MegaMoE requires the DeepSeek V4 MXFP4 checkpoint loader, "
            f"got {type(method).__name__}. Check --quantization and fused_op_provider."
        )

    if (
        config.activation != "silu"
        or config.gemm1_alpha is not None
        or config.gemm1_clamp_limit is not None
    ):
        raise ValueError(
            "DeepGEMM requires SiLU gating without gemm1_alpha or gemm1_clamp_limit"
        )


_WeightPair = tuple[torch.Tensor, torch.Tensor]
_ExpertWeights = tuple[_WeightPair, _WeightPair]


def _routed_mxfp4_pair(weight: torch.Tensor, scale: torch.Tensor) -> _WeightPair:
    if weight.ndim != 3 or weight.dtype != torch.uint8:
        raise ValueError("Packed FP4 expert weights must be a 3D uint8 tensor")
    if scale.dtype != torch.uint8 or scale.size(-1) % 2:
        raise ValueError("Expected pairs of uint8 E8M0 scales")

    # Each int8 holds two FP4 weights and each int16 holds two E8M0 scales.
    packed_weights = weight.detach().contiguous().view(torch.int8)
    paired_scales = scale.detach().contiguous().view(torch.int16)
    return packed_weights, paired_scales


def _shared_mxfp8_pair(weight: torch.Tensor, scales: torch.Tensor) -> _WeightPair:
    k, n = weight.shape

    # Each E8M0 pair covers two consecutive blocks of 32 weights along K.
    if weight.dtype != torch.float8_e4m3fn or k % 64 != 0:
        raise ValueError("Expected FP8 E4M3 weights [K, N] with K divisible by 64")
    if scales.shape != (k // 64, n, 2) or scales.element_size() != 1:
        raise ValueError("Expected one-byte E8M0 scales with shape [K/64, N, 2]")

    paired_scales = scales.detach().transpose(0, 1).contiguous().view(torch.int16)
    return weight.detach().T.contiguous(), paired_scales.squeeze(-1)


def _stage_activations(buffer: SymmBuffer, hidden_states: torch.Tensor) -> None:
    num_rows = hidden_states.shape[0]
    quantized_states, scales = torch.ops.npu.npu_dynamic_mx_quant(
        hidden_states.contiguous(),
        axis=1,
        round_mode="rint",
        dst_type=torch.float8_e4m3fn,
        block_size=32,
    )
    buffer.x[:num_rows].copy_(quantized_states)

    # DeepGEMM stores two E8M0 scale bytes per int16 without a numeric cast.
    scale_buffer = buffer.x_sf[:num_rows]
    paired_scales = scales.contiguous().view(scale_buffer.dtype)
    scale_buffer.copy_(paired_scales.view_as(scale_buffer))


class DeepGemmMegaMoE:
    """Per-layer packed weights with a workspace shared across MoE layers."""

    def __init__(self, config: MoeRunnerConfig, capacity: int):
        parallel = get_parallel()
        _validate_runtime_config(config, parallel)

        from sgl_kernel_npu.operators.moe import (
            deepgemm_mega_moe,
            get_deepgemm_mega_moe_capabilities,
        )

        self._mega_moe = deepgemm_mega_moe
        caps = get_deepgemm_mega_moe_capabilities()
        cores = caps.num_cores
        if cores != 32 and not caps.supports_num_ai_cores:
            raise ValueError(
                f"This DeepGEMM build requires 32 AI cores, got {cores}. "
                "Use a build with num_ai_cores support or select the CANN provider."
            )
        # On 28-core EP8, the default 20-core MTE grid can leave stale rows
        # after a 4K prefill. Use all cores for this configuration.
        self.num_ai_cores = (
            cores if cores == 28 and parallel.moe_ep_group.world_size == 8 else None
        )

        # DeepGEMM uses the TP process group for EP traffic. The rank order must match.
        self.group = parallel.tp_group.device_group
        self.swiglu_limit = config.swiglu_limit
        self.capacity = capacity
        self.geometry = dict(
            num_experts=config.num_experts,
            num_topk=config.top_k,
            hidden=config.hidden_size,
            intermediate_hidden=config.intermediate_size_per_partition,
            num_max_tokens_per_rank=self.capacity,
        )
        self.routed_weights: _ExpertWeights | None = None
        self.shared_weights: _ExpertWeights | None = None

    def configure_layer(self, moe) -> None:
        if not moe._shared_expert_tp1 or moe.n_shared_experts not in (1, 2):
            raise ValueError("DeepGEMM requires one or two replicated shared experts")
        # The shared FFN packs all shared experts into one wider projection.
        self.geometry["num_shared_experts"] = moe.n_shared_experts

        # Hash routes can repeat experts. Keep all layers on general Combine
        # because switching modes on the same workspace can expose stale rows.
        has_hash_layers = getattr(moe.config, "num_hash_layers", 0) > 0
        force_general = has_hash_layers or self.capacity > LOW_LATENCY_MAX_ROWS
        self.low_latency = False if force_general else None

        # None skips Combine scaling when Top-K already applied it. Even 1.0
        # would round the routed sum to BF16 before adding the shared output.
        self.routed_post_scale = (
            None
            if moe.routed_scaling_factor_fused_in_topk
            else moe.routed_scaling_factor
        )

    @staticmethod
    def _pack_and_replace_weights(
        gate_up: _WeightPair,
        down: _WeightPair,
        prepare_pair: Callable[[torch.Tensor, torch.Tensor], _WeightPair],
    ) -> _ExpertWeights:
        from sgl_kernel_npu.operators.moe import transform_weights_for_mega_moe

        packed = transform_weights_for_mega_moe(
            prepare_pair(*gate_up), prepare_pair(*down)
        )
        # Replace storage without rebinding the registered Parameters.
        for (weight, scale), packed_pair in zip((gate_up, down), packed, strict=True):
            weight.data, scale.data = packed_pair
        return gate_up, down

    def pack_routed_weights(self, layer: torch.nn.Module) -> None:
        if self.routed_weights is not None:
            raise RuntimeError("DeepGEMM routed weights can only be packed once")

        self.routed_weights = self._pack_and_replace_weights(
            (layer.w13_weight, layer.w13_weight_scale_inv),
            (layer.w2_weight, layer.w2_weight_scale_inv),
            _routed_mxfp4_pair,
        )
        layer._derived_weight_cache_error = (
            "Online weight updates are unsupported for packed Ascend DeepGEMM weights. "
            "Restart the worker to load a different checkpoint."
        )

    def pack_shared_weights(self, shared_experts: torch.nn.Module) -> None:
        """Pack after both MXFP8 linear layers finish checkpoint processing."""
        if self.routed_weights is None:
            raise RuntimeError("DeepGEMM requires packed MXFP4 routed experts")
        gate_up = shared_experts.gate_up_proj
        down = shared_experts.down_proj
        self.shared_weights = self._pack_and_replace_weights(
            (gate_up.weight, gate_up.weight_scale_inv),
            (down.weight, down.weight_scale_inv),
            _shared_mxfp8_pair,
        )

    def buffer_key(self, is_draft: bool):
        return self.group, "deepgemm", is_draft, self.low_latency

    def route_slots(
        self, is_draft: bool, rows: int
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Only borrow existing slots. Allocation requires every EP rank."""
        if rows > self.capacity:
            return None
        buffers = get_buffer(_BUFFER_NAME, dict)
        geometry, buffer = buffers.get(self.buffer_key(is_draft), (None, None))
        if geometry != self.geometry:
            return None
        return buffer.topk_idx[:rows], buffer.topk_weights[:rows]

    def run(
        self, x: torch.Tensor, buffer: SymmBuffer, state: _MegaMoEState
    ) -> torch.Tensor:
        if (
            x.dtype != torch.bfloat16
            or x.ndim != 2
            or x.size(1) != self.geometry["hidden"]
        ):
            raise ValueError("DeepGEMM expects token-major BF16 input")

        # Idle ranks skip staging but still join the collective.
        rows = x.shape[0]
        if rows:
            ids, weights = state.topk_ids, state.topk_weights
            _stage_activations(buffer, x)
            if ids.data_ptr() != buffer.topk_idx.data_ptr():
                buffer.topk_idx[:rows].copy_(ids)
            if weights.data_ptr() != buffer.topk_weights.data_ptr():
                buffer.topk_weights[:rows].copy_(weights)

        gate_up, down = self.routed_weights
        shared_gate_up, shared_down = self.shared_weights
        output = x.new_empty(x.shape)
        self._mega_moe(
            output,
            gate_up,
            down,
            buffer,
            shared_l1_weights=shared_gate_up,
            shared_l2_weights=shared_down,
            activation_clamp=self.swiglu_limit,
            shared_routed_post_scale=self.routed_post_scale,
            num_ai_cores=self.num_ai_cores,
            low_latency=self.low_latency,
        )
        return output
