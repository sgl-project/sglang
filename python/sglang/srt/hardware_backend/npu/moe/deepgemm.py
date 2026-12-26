# SPDX-License-Identifier: Apache-2.0
"""DeepGEMM-Ascend MegaMoE for MXFP4 experts and one shared MXFP8 FFN.

Weight packing and tiled execution adapted from randgun/sglang's dsv41-perf-1202.
"""

from __future__ import annotations

from functools import lru_cache, partial
from inspect import signature
from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.distributed as dist

from sglang.srt.hardware_backend.npu.moe.mega_moe import _BUFFER_NAME
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.layers.moe.utils import is_sbo_enabled, is_tbo_enabled
from sglang.srt.runtime_context import get_buffer, get_exec, get_parallel, get_schedule

if TYPE_CHECKING:
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher.ascend_ops import _MegaMoEState

# The low-latency kernel accepts at most 4096 rows per rank. Reuse a
# workspace of this size once a prefill chunk would fill at least two tiles.
_TILE_ROWS = 4096


def _validate_runtime_config() -> None:
    """Check resolved settings when AscendOps selects the DeepGEMM provider."""
    from sglang.srt.model_executor.cuda_graph_config import Backend
    from sglang.srt.runtime_context import get_model

    execution = get_exec()
    if execution.graph.cuda_graph_config.prefill.backend != Backend.DISABLED:
        raise ValueError("DeepGEMM MegaMoE requires eager prefill")
    if (
        execution.deterministic.enable_deterministic_inference
        or execution.features.enable_memory_saver
        or get_model().weight_cache_mode != "off"
    ):
        raise ValueError(
            "DeepGEMM packed weights are incompatible with deterministic inference, "
            "memory saver or weight caching"
        )


@lru_cache(maxsize=1)
def _provider():
    from deep_gemm.mega import inference

    parameters = signature(inference.fp8_fp4_mega_moe).parameters
    if "shared_routed_post_scale" not in parameters:
        raise RuntimeError(
            "Install DeepGEMM-Ascend with shared_routed_post_scale support"
        )
    return inference


def pack_routed_weights(layer: torch.nn.Module, *, up_first: bool) -> None:
    """Pack checkpoint bytes directly, without retaining a second weight layout."""
    if up_first:
        raise ValueError("DeepGEMM requires gate-first FP4 checkpoint weights")
    if getattr(layer, "_deepgemm_weights_ready", False):
        raise RuntimeError("DeepGEMM weights can only be packed once")
    gate_up = (layer.w13_weight, layer.w13_weight_scale_inv)
    down = (layer.w2_weight, layer.w2_weight_scale_inv)

    def as_vendor_pair(pair):
        weight, scale = pair
        # DeepGEMM checks projection dimensions. Check the raw byte layout
        # before reinterpreting FP4 data and pairs of block scales.
        if (
            weight.ndim != 3
            or weight.dtype != torch.uint8
            or scale.dtype != torch.uint8
        ):
            raise ValueError("Expected packed FP4 weights and E8M0 scales")
        if weight.device != scale.device or scale.shape[-1] % 2:
            raise ValueError("Expected paired E8M0 scales on the weight device")
        return (
            weight.detach().contiguous().view(torch.int8),
            scale.detach().contiguous().view(torch.int16),
        )

    l1, l2 = _provider().transform_weights_for_mega_moe(
        as_vendor_pair(gate_up), as_vendor_pair(down)
    )
    for original, packed in ((gate_up, l1), (down, l2)):
        for param, tensor in zip(original, packed, strict=True):
            param.data = tensor
    layer._deepgemm_weights_ready = True
    layer._derived_weight_cache_error = (
        "Online weight updates are unsupported for packed Ascend DeepGEMM weights. "
        "Restart the worker to load a different checkpoint."
    )


class PackedSharedExpert(NamedTuple):
    gate_up: tuple[torch.Tensor, torch.Tensor]
    down: tuple[torch.Tensor, torch.Tensor]
    routed_post_scale: float


def pack_shared_weights(shared, routed_post_scale: float) -> PackedSharedExpert:
    """Convert the NPU linear layout [K,N] with paired E8M0 scales to MegaMoE."""

    def pair(linear):
        weight, scales = linear.weight.detach(), linear.weight_scale_inv.detach()
        if (
            weight.ndim != 2
            or weight.dtype != torch.float8_e4m3fn
            or weight.size(0) % 64
            or scales.shape != (weight.size(0) // 64, weight.size(1), 2)
            or scales.element_size() != 1
            or scales.device != weight.device
            or linear.bias is not None
        ):
            raise ValueError(
                "Expected a bias-free MXFP8 projection [K,N] with paired "
                "E8M0 scales [K/64,N,2] on the same device"
            )
        # One vendor scale word holds two adjacent block-32 E8M0 bytes.
        # Keep the pair together when transposing from [K/64, N, 2].
        k, n = weight.shape
        return (
            weight.T.contiguous(),
            scales.transpose(0, 1).contiguous().view(torch.int16).reshape(n, k // 64),
        )

    gate_up, down = _provider().transform_weights_for_mega_moe(
        pair(shared.gate_up_proj), pair(shared.down_proj)
    )
    return PackedSharedExpert(gate_up, down, routed_post_scale)


def _stage_tile(buffer, x, ids, weights):
    rows = x.shape[0]
    if not rows:
        # Idle ranks still have to serve remote expert traffic.
        buffer.x[:1].zero_()
        buffer.x_sf[:1].zero_()
        buffer.topk_idx[:1].fill_(-1)
        buffer.topk_weights[:1].zero_()
        return

    quant, scales = torch.ops.npu.npu_dynamic_mx_quant(
        x.contiguous(),
        axis=1,
        round_mode="rint",
        dst_type=torch.float8_e4m3fn,
        block_size=32,
    )
    buffer.x[:rows].copy_(quant)
    dst = buffer.x_sf[:rows]
    dst.copy_(scales.contiguous().view(dst.dtype).view_as(dst))
    buffer.topk_idx[:rows].copy_(ids)
    buffer.topk_weights[:rows].copy_(weights)


class DeepGemmMegaMoE:
    """Own one layer's shared weights and reuse a workspace across its model."""

    def __init__(self, config: MoeRunnerConfig, capacity: int, decode_capacity: int):
        _validate_runtime_config()
        parallel = get_parallel()
        tp, ep = parallel.tp_group, parallel.moe_ep_group
        if not is_npu_arch35() or ep.world_size not in (8, 16):
            raise ValueError("DeepGEMM MegaMoE requires Ascend 950 with EP8 or EP16")
        if (
            tp.ranks != ep.ranks
            or parallel.attn_dp_size != ep.world_size
            or parallel.attn_dp_rank != ep.rank_in_group
            or parallel.attn_cp_size != 1
        ):
            raise ValueError(
                "DeepGEMM requires matching TP, attention DP and EP groups"
            )
        moe = get_exec().moe
        if (
            is_sbo_enabled()
            or is_tbo_enabled()
            or moe.enable_eplb
            or moe.ep_dispatch_algorithm not in (None, "static")
        ):
            raise ValueError(
                "DeepGEMM requires fixed expert placement without SBO, TBO or EPLB"
            )
        if (
            config.activation != "silu"
            or config.gemm1_alpha is not None
            or config.gemm1_clamp_limit is not None
        ):
            raise ValueError("DeepGEMM requires SwiGLU")
        self.provider = _provider()
        if ep.world_size == 16:
            from deep_gemm import get_num_sms

            if get_num_sms() != 32:
                raise ValueError(
                    "DeepGEMM EP16 low-latency Combine requires 32 AI cores"
                )
        self.ep_size = ep.world_size
        self.ep_rank = ep.rank_in_group
        self.group = tp.device_group
        self.cpu_group = tp.cpu_group
        self.allow_low_latency = False
        self.decode_capacity = min(decode_capacity, _TILE_ROWS)
        chunk = get_schedule().chunked_prefill_size or 0
        self.capacity = (
            min(capacity, _TILE_ROWS) if chunk >= 2 * _TILE_ROWS else capacity
        )
        self.geometry = dict(
            num_experts=config.num_experts,
            num_topk=config.top_k,
            hidden=config.hidden_size,
            intermediate_hidden=config.intermediate_size_per_partition,
            num_max_tokens_per_rank=self.capacity,
            num_shared_experts=1,
        )
        self.shared = None

    def validate_rows(
        self,
        num_tokens: int,
        max_rows: int,
        dp_rows: list[int] | None,
        is_prefill: bool,
    ) -> None:
        # Verify can mark a batch as extend. All EP ranks must agree on the
        # number of tiles, even when a rank has no local tokens.
        tiled = max_rows > self.capacity
        if (is_prefill or tiled) and (dp_rows is None or len(dp_rows) != self.ep_size):
            raise ValueError("DeepGEMM prefill requires per-rank DP row counts")
        if tiled and (dp_rows[self.ep_rank] != num_tokens or min(dp_rows) < 0):
            raise ValueError("Tiled DeepGEMM requires unpadded DP row counts")

    def configure_layer(self, moe):
        if not (
            moe.config.model_type == "deepseek_v41"
            and moe.n_shared_experts == 1
            and moe._shared_expert_tp1
            and moe.shared_experts is not None
        ):
            raise ValueError(
                "DeepGEMM requires DeepSeek V4.1 with one replicated shared expert"
            )
        # Low-latency Combine requires distinct routes per token. Hash tables
        # need not guarantee this. Decide once for all ranks without a device read.
        self.allow_low_latency = not moe.is_hash

    def prepare_shared_expert(self, moe):
        # Linear postprocessing must finish before we can pack the FP8 weights.
        if self.shared is not None:
            return
        # An explicit unit scale still selects weighting after requantization.
        scale = (
            1.0
            if moe.routed_scaling_factor_fused_in_topk
            else moe.routed_scaling_factor
        )
        self.shared = pack_shared_weights(moe.shared_experts, scale)

    def get_workspace(self, device, is_draft):
        # Draft and target can have different expert counts or FFN widths.
        key = (self.group, "deepgemm", is_draft)
        buffers = get_buffer(_BUFFER_NAME, dict)
        entry = buffers.get(key)
        if entry is None:
            if torch.npu.is_current_stream_capturing():
                raise RuntimeError(
                    "Warm up DeepGEMM before graph capture to register its EP workspace"
                )
            backend = self.group._get_backend(device)
            backend.get_hccl_comm_name(self.group.rank(), init_comm=True)
            buffer = self.provider.SymmBuffer(self.group, **self.geometry)
            buffers[key] = (self.geometry, buffer)
            return buffer
        registered, buffer = entry
        if registered != self.geometry:
            raise ValueError(
                "Layers sharing a DeepGEMM workspace require the same geometry"
            )
        return buffer

    def run(
        self, x: torch.Tensor, config: MoeRunnerConfig, state: _MegaMoEState
    ) -> torch.Tensor:
        layer = config.layer
        if self.shared is None or not getattr(layer, "_deepgemm_weights_ready", False):
            raise RuntimeError("DeepGEMM requires packed routed and shared weights")
        if x.dtype != torch.bfloat16 or x.ndim != 2 or x.size(1) != config.hidden_size:
            raise ValueError("DeepGEMM expects token-major BF16 input")

        buffer = self.get_workspace(x.device, layer.is_draft)
        if state.max_rows <= self.capacity:
            rows, hidden = x.shape
            # Even an idle rank must participate in the collective.
            output = x.new_empty((max(rows, 1), hidden))
            # Let DeepGEMM select the transport it prepared for small batches.
            # Hash routes and larger batches require the general Combine path.
            use_auto = self.allow_low_latency and state.max_rows <= self.decode_capacity
            self._run_tile(
                buffer,
                config,
                x,
                state.topk_ids,
                state.topk_weights,
                output,
                low_latency=None if use_auto else False,
            )
            return output if rows else output[:0]

        run_tile = partial(self._run_tile, buffer, config, low_latency=False)
        return _run_prefill_tiles(x, state, self.capacity, self.cpu_group, run_tile)

    def _run_tile(self, buffer, config, x, ids, weights, out, *, low_latency):
        layer = config.layer
        _stage_tile(buffer, x, ids, weights)
        self.provider.fp8_fp4_mega_moe(
            out,
            (layer.w13_weight, layer.w13_weight_scale_inv),
            (layer.w2_weight, layer.w2_weight_scale_inv),
            buffer,
            shared_l1_weights=self.shared.gate_up,
            shared_l2_weights=self.shared.down,
            shared_routed_post_scale=self.shared.routed_post_scale,
            activation_clamp=config.swiglu_limit,
            low_latency=low_latency,
        )


def _run_prefill_tiles(x, state, capacity, cpu_group, run_tile):
    """Every EP rank serves the longest peer, even after exhausting its own rows."""
    if cpu_group is None or torch.npu.is_current_stream_capturing():
        raise RuntimeError("Tiled MegaMoE requires eager prefill and a TP CPU group")
    output = x.new_empty(x.shape)
    idle_output = None
    stream = torch.npu.current_stream(x.device)
    for start in range(0, state.max_rows, capacity):
        tile = slice(start, start + capacity)
        if start < x.shape[0]:
            out = output[tile]
        else:
            if idle_output is None:
                idle_output = x.new_empty((1, x.shape[1]))
            out = idle_output
        run_tile(x[tile], state.topk_ids[tile], state.topk_weights[tile], out)
        # The local stream can complete while peers still read this workspace.
        stream.synchronize()
        dist.barrier(group=cpu_group)
    return output
