# SPDX-License-Identifier: Apache-2.0
"""DeepGEMM-Ascend MegaMoE for MXFP4 experts and one shared MXFP8 FFN.

Weight packing and tiled execution adapted from randgun/sglang's dsv41-perf-1202.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache, partial
from inspect import signature
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from sglang.srt.hardware_backend.npu.moe.mega_moe import _BUFFER_NAME
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.layers.moe.mega_moe import MegaMoeInput, _mega_moe_input_in_buffer
from sglang.srt.layers.moe.utils import is_sbo_enabled, is_tbo_enabled
from sglang.srt.runtime_context import get_buffer, get_exec, get_parallel

if TYPE_CHECKING:
    from deep_gemm.mega.inference import SymmBuffer

    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher.ascend_ops import _MegaMoEState
    from sglang.srt.runtime_context import ParallelContext

# DeepGEMM's low-latency path reserves 16 blocks of 256 routing slots
# per source rank and expert (kNumFastSrcSlotsPerExpert).
LOW_LATENCY_MAX_ROWS = 4096
_COMBINE_MASK_BITS = 32


@cache
def _mega_moe_parameters(op: Callable) -> frozenset[str]:
    return frozenset(signature(op).parameters)


def should_scale_in_topk(top_k: int) -> bool:
    """Choose where to scale routed experts before the router is constructed."""
    if not 1 <= top_k <= _COMBINE_MASK_BITS:
        raise ValueError(
            f"DeepGEMM requires routed Top-K in [1, {_COMBINE_MASK_BITS}], got {top_k}"
        )

    from deep_gemm.mega import inference

    # Post-scaling needs one extra mask bit for the shared FFN.
    params = _mega_moe_parameters(inference.fp8_fp4_mega_moe)
    return top_k == _COMBINE_MASK_BITS or "shared_routed_post_scale" not in params


def _validate_runtime_config(
    config: MoeRunnerConfig, parallel: ParallelContext
) -> None:
    """Check resolved settings when AscendOps selects the DeepGEMM provider."""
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
        raise ValueError("DeepGEMM MegaMoE requires Ascend 950")
    # Each EP rank indexes its own attention DP row count when planning tiles.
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

    # TopK resolves physical expert IDs before dispatch. Online EPLB also
    # moves packed weights, whose storage layout the NPU migrator rejects.
    if execution.moe.enable_eplb:
        raise ValueError("DeepGEMM requires fixed expert placement. Disable EPLB.")

    if (
        config.activation != "silu"
        or config.gemm1_alpha is not None
        or config.gemm1_clamp_limit is not None
    ):
        raise ValueError("DeepGEMM requires SwiGLU")


_WeightPair = tuple[torch.Tensor, torch.Tensor]
_ExpertWeights = tuple[_WeightPair, _WeightPair]


def _install_packed_weights(
    params: _ExpertWeights, packed: _ExpertWeights
) -> _ExpertWeights:
    """Keep the registered parameters and replace their storage with packed data."""
    (gate_up_weight, gate_up_scale), (down_weight, down_scale) = params
    packed_gate_up, packed_down = packed

    gate_up_weight.data, gate_up_scale.data = packed_gate_up
    down_weight.data, down_scale.data = packed_down
    return params


def _routed_fp4_pair(weight: torch.Tensor, scale: torch.Tensor) -> _WeightPair:
    """Expose packed FP4 weights and E8M0 scales in DeepGEMM's storage format."""
    if weight.ndim != 3 or weight.dtype != torch.uint8:
        raise ValueError("Packed FP4 expert weights must be a 3D uint8 tensor")
    if weight.device != scale.device:
        raise ValueError("FP4 weights and E8M0 scales must be on the same device")
    if scale.dtype != torch.uint8 or scale.size(-1) % 2:
        raise ValueError("Expected pairs of uint8 E8M0 scales")

    # Each int8 holds two FP4 weights and each int16 holds two E8M0 scales.
    packed_weights = weight.detach().contiguous().view(torch.int8)
    paired_scales = scale.detach().contiguous().view(torch.int16)
    return packed_weights, paired_scales


def _shared_mxfp8_pair(linear: torch.nn.Module) -> _WeightPair:
    """Transpose shared-expert MXFP8 weights and their paired E8M0 scales."""
    weight = linear.weight.detach()
    scales = linear.weight_scale_inv.detach()
    k, n = weight.shape

    # Each E8M0 pair covers two consecutive blocks of 32 weights along K.
    if weight.dtype != torch.float8_e4m3fn or k % 64 != 0:
        raise ValueError("Expected FP8 E4M3 weights [K, N] with K divisible by 64")
    if scales.shape != (k // 64, n, 2) or scales.element_size() != 1:
        raise ValueError("Expected one-byte E8M0 scales with shape [K/64, N, 2]")

    paired_scales = scales.transpose(0, 1).contiguous().view(torch.int16)
    return weight.T.contiguous(), paired_scales.squeeze(-1)


def _stage_activations(
    buffer: SymmBuffer, hidden_states: torch.Tensor, quantize: Callable
) -> None:
    num_rows = hidden_states.shape[0]
    quantized_states, scales = quantize(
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


def _stage_tile(
    buffer: SymmBuffer,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    quantize: Callable,
) -> None:
    """Stage only the inputs that MegaMHC and MegaGate did not write directly."""
    num_rows = hidden_states.shape[0]
    if num_rows == 0:
        # An idle rank still joins the collective, with no local inputs.
        return

    if not _mega_moe_input_in_buffer(hidden_states, buffer, num_rows):
        _stage_activations(buffer, hidden_states, quantize)

    # Direct MegaGate outputs are contiguous prefix views from route_slots().
    if topk_ids.data_ptr() != buffer.topk_idx.data_ptr():
        buffer.topk_idx[:num_rows].copy_(topk_ids)
    if topk_weights.data_ptr() != buffer.topk_weights.data_ptr():
        buffer.topk_weights[:num_rows].copy_(topk_weights)


class DeepGemmMegaMoE:
    """Pack one layer's experts and use the EP group's shared workspace.

    configure_layer binds the shared FFN and Combine policy before loading.
    Pack routed weights at load time and shared weights after linear postprocessing.
    """

    def __init__(self, config: MoeRunnerConfig, capacity: int):
        from deep_gemm import get_num_sms
        from deep_gemm.mega import inference

        parallel = get_parallel()
        _validate_runtime_config(config, parallel)
        # Fixed-grid builds check the core count only at launch, after weight packing.
        cores = get_num_sms()
        params = _mega_moe_parameters(inference.fp8_fp4_mega_moe)
        if "num_ai_cores" not in params and cores != 32:
            raise ValueError(
                f"This DeepGEMM build requires 32 AI cores, got {cores}. "
                "Use a build with num_ai_cores support or select the CANN provider."
            )

        self.ops = inference
        self._quantize = torch.ops.npu.npu_dynamic_mx_quant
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
        self.routed: _ExpertWeights | None = None
        self.shared: _ExpertWeights | None = None
        self._shared_expert: torch.nn.Module | None = None

    def configure_layer(self, moe) -> None:
        if not moe._shared_expert_tp1 or moe.n_shared_experts not in (1, 2):
            raise ValueError("DeepGEMM requires one or two replicated shared experts")
        # The shared FFN packs all shared experts into one wider projection.
        self.geometry["num_shared_experts"] = moe.n_shared_experts
        # Hash routes may repeat an expert. Use general Combine for the whole
        # model because switching modes on one workspace can expose stale rows.
        has_hash_layers = getattr(moe.config, "num_hash_layers", 0) > 0
        self.low_latency = (
            False if has_hash_layers or self.capacity > LOW_LATENCY_MAX_ROWS else None
        )
        # Match the separate FFN path: round the routed sum to BF16, scale
        # it, then add the unscaled shared output. Bind this once per layer.
        self._mega_moe = self.ops.fp8_fp4_mega_moe
        if not moe.routed_scaling_factor_fused_in_topk:
            self._mega_moe = partial(
                self._mega_moe, shared_routed_post_scale=moe.routed_scaling_factor
            )
        self._shared_expert = moe.shared_experts

    def pack_routed_weights(self, layer: torch.nn.Module) -> None:
        """Keep the checkpoint parameters registered and reuse their packed views."""
        if self.routed is not None:
            raise RuntimeError("DeepGEMM weights can only be packed once")

        gate_up = (layer.w13_weight, layer.w13_weight_scale_inv)
        down = (layer.w2_weight, layer.w2_weight_scale_inv)
        packed = self.ops.transform_weights_for_mega_moe(
            _routed_fp4_pair(*gate_up), _routed_fp4_pair(*down)
        )
        self.routed = _install_packed_weights((gate_up, down), packed)
        layer._derived_weight_cache_error = (
            "Online weight updates are unsupported for packed Ascend DeepGEMM weights. "
            "Restart the worker to load a different checkpoint."
        )

    def pack_shared_weights(self) -> None:
        """Pack each shared FFN once after checkpoint processing, before KV sizing."""
        if self.shared is not None:
            return
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError(
                "Warm up DeepGEMM before graph capture to pack shared weights"
            )
        if self.routed is None:
            raise RuntimeError("DeepGEMM requires packed MXFP4 routed experts")
        if self._shared_expert is None:
            raise RuntimeError("DeepGEMM requires a replicated MXFP8 shared FFN")
        gate_up = self._shared_expert.gate_up_proj
        down = self._shared_expert.down_proj
        packed = self.ops.transform_weights_for_mega_moe(
            _shared_mxfp8_pair(gate_up), _shared_mxfp8_pair(down)
        )
        self.shared = _install_packed_weights(
            (
                (gate_up.weight, gate_up.weight_scale_inv),
                (down.weight, down.weight_scale_inv),
            ),
            packed,
        )
        self._shared_expert = None

    def buffer_key(self, is_draft: bool):
        return self.group, "deepgemm", is_draft, self.low_latency

    def _registered_buffer(self, *, is_draft: bool, rows: int) -> SymmBuffer | None:
        """Borrow existing slots. Only a collective call can allocate the buffer."""
        if rows > self.capacity:
            return None
        entry = get_buffer(_BUFFER_NAME, dict).get(self.buffer_key(is_draft))
        if entry is None or entry[0] != self.geometry:
            return None
        return entry[1]

    def route_slots(
        self, is_draft: bool, rows: int
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        buffer = self._registered_buffer(is_draft=is_draft, rows=rows)
        if buffer is None:
            return None
        return buffer.topk_idx[:rows], buffer.topk_weights[:rows]

    def bind_mhc_input(self) -> Callable[[torch.Tensor], MegaMoeInput | None]:
        """Use the same MXFP8 scale rule whether or not a batch fits in one tile."""
        # MegaMHC uses ceil(log2(max(amax, 1e-4) / 448)) per block.
        self._quantize = partial(
            torch.ops.npu.npu_dynamic_mx_quant, scale_alg=1, max_low_bound=1e-4
        )
        return self.mhc_input

    def mhc_input(self, x: torch.Tensor) -> MegaMoeInput | None:
        """Borrow activation slots for the target model's next single-tile MoE."""
        rows = x.shape[0]
        buffer = self._registered_buffer(is_draft=False, rows=rows)
        if buffer is None:
            return None
        # On Ascend the shared and routed experts read the same MXFP8 scales.
        return MegaMoeInput(buffer, rows, buffer.x[:rows], buffer.x_sf[:rows], None, 0)

    def run(
        self, x: torch.Tensor, buffer: SymmBuffer, state: _MegaMoEState, max_rows: int
    ) -> torch.Tensor:
        if (
            x.dtype != torch.bfloat16
            or x.ndim != 2
            or x.size(1) != self.geometry["hidden"]
        ):
            raise ValueError("DeepGEMM expects token-major BF16 input")

        return _run_tiles(
            x,
            state,
            max_rows,
            device_group=self.group,
            buffer=buffer,
            run_tile=self._run_tile,
        )

    def _run_tile(self, buffer: SymmBuffer, x, ids, weights, out) -> None:
        _stage_tile(buffer, x, ids, weights, self._quantize)
        gate_up, down = self.routed
        shared_gate_up, shared_down = self.shared
        self._mega_moe(
            out,
            gate_up,
            down,
            buffer,
            shared_l1_weights=shared_gate_up,
            shared_l2_weights=shared_down,
            activation_clamp=self.swiglu_limit,
            low_latency=self.low_latency,
        )


def _run_tiles(
    x: torch.Tensor,
    state: _MegaMoEState,
    max_rows: int,
    *,
    device_group: dist.ProcessGroup,
    buffer: SymmBuffer,
    run_tile: Callable,
) -> torch.Tensor:
    """Every EP rank serves the longest peer, even after exhausting its own rows."""
    capacity = state.buffer_capacity
    if max_rows <= capacity:
        output = x.new_empty(x.shape)
        run_tile(buffer, x, state.topk_ids, state.topk_weights, output)
        return output

    if torch.npu.is_current_stream_capturing():
        raise RuntimeError(
            f"DeepGEMM graph needs {max_rows} rows per rank, but the workspace "
            f"holds {capacity}. Use smaller graph buckets."
        )
    if device_group is None:
        raise RuntimeError("Tiled MegaMoE requires a TP device group")
    output = x.new_empty(x.shape)
    stream = torch.npu.current_stream(x.device)
    for start in range(0, max_rows, capacity):
        tile = slice(start, start + capacity)
        # A longer peer can force tiling even if all local rows fit. A slice
        # would lose the tag that identifies MegaMHC's prequantized input.
        reuse_input = start == 0 and x.shape[0] <= capacity
        local = x if reuse_input else x[tile]
        run_tile(
            buffer, local, state.topk_ids[tile], state.topk_weights[tile], output[tile]
        )
        # Finish local reads, then rendezvous on the same HCCL group as the
        # workspace. Even ranks with no rows must wait before reusing it.
        stream.synchronize()
        dist.barrier(group=device_group)
    return output
