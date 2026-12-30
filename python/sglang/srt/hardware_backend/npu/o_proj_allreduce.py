# SPDX-License-Identifier: Apache-2.0
"""Opt-in W8A8 attention output projection and TP sum for GLM DSA on Ascend A3."""

import logging

import msgspec
import torch

from sglang._lazy_import import LazyImport
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)
_in_capture_mode = LazyImport(
    "sglang.srt.model_executor.runner_utils.capture_mode", "get_is_capture_mode"
)
_WEIGHT_CACHE_ERROR = (
    "Fused o_proj AllReduce retains packed W8A8 weights in decode graphs. "
    "Restart with SGLANG_NPU_ENABLE_FUSED_O_PROJ_ALLREDUCE=0 for online updates."
)


class ReducedAttentionOutput(msgspec.Struct, frozen=True):
    value: torch.Tensor

    def record(self, boundary, batch):
        # GLM's attention sum is complete. Leave just the usual residual
        # update for the FFN, without declaring a second TP reduction.
        return batch.residual_stream.record(self.value, boundary.declaration.update)


class OProjFusion:
    """Share one kernel context between all bound projections and graph buckets."""

    def __init__(self, context, eager: bool, operator):
        self.context = context
        self.operator = operator
        self.eager = eager
        self.warmup_stream = None
        self.layers = []

    def can_submit(self) -> bool:
        if self.eager:
            return True

        # A graph miss must not launch on a second stream sharing the window.
        if not _in_capture_mode():
            return False
        # NPU warmups run on the capture stream. Only rebind during warmup,
        # never synchronize inside a graph or modify its workspace on replay.
        if not torch.npu.is_current_stream_capturing():
            stream = torch.npu.current_stream()
            if self.warmup_stream is not None and self.warmup_stream != stream:
                self.context.reset_stream()
            self.warmup_stream = stream
        return True

    def close(self) -> None:
        for attn in self.layers:
            del attn.o_proj_allreduce
            del attn.o_proj._derived_weight_cache_error
        self.layers.clear()
        self.context.close()


class _Projection:
    fusion: OProjFusion

    def __init__(self, layer, pack_weight, max_batch_size: int):
        self.weight = pack_weight(layer.weight)
        self.k, self.n = layer.weight.shape
        self.max_batch_size = max_batch_size
        self.dynamic = layer.scheme.is_dynamic
        self.scale = self.weight.new_ones(1, dtype=torch.float32)
        self.offset = torch.zeros_like(self.scale)
        self.bias = self.weight.new_zeros(self.n, dtype=torch.int32)
        if self.dynamic:
            self.deq = layer.weight_scale.reshape(self.n).float().contiguous()
        else:
            # ModelSlim expands a single activation scale and offset to K.
            self.scale.copy_(layer.aclnn_input_scale_reciprocal[:1])
            self.offset.copy_(layer.aclnn_input_offset[:1])
            self.deq = layer.deq_scale.reshape(self.n).float().contiguous()
            if layer.tp_group.rank_in_group == 0:
                self.bias.copy_(layer.quant_bias.reshape(self.n))

    def can_run(self, x: torch.Tensor, batch) -> bool:
        # During capture this is the physical bucket size. Quantization, GEMM
        # and the TP sum are row-wise. SGLang pads inputs and trims outputs.
        return (
            batch.forward_mode.is_decode()
            and batch.spec_info is None
            and not batch.attn_tp_sequence_sharded
            and 1 <= batch.batch_size <= self.max_batch_size
            and x.shape == (batch.batch_size, self.k)
            and x.dtype == torch.bfloat16
            and x.device == self.weight.device
            and not torch.compiler.is_compiling()
            and self.fusion.can_submit()
        )

    def __call__(self, x: torch.Tensor) -> ReducedAttentionOutput:
        output = self.fusion.operator(
            x,
            self.weight,
            self.scale,
            self.offset,
            self.deq,
            self.bias,
            self.dynamic,
            self.fusion.context,
            impl="ascendc",
        )
        return ReducedAttentionOutput(output)


def _is_local_shard(layer, tp, device):
    # ModelSlim transposes each local shard to [K, N] after loading.
    return (
        layer.tp_group is tp
        and not layer.reduce_results
        and layer.input_is_parallel
        and layer.bias is None
        and layer.params_dtype == torch.bfloat16
        and layer.weight.device.type == "npu"
        and layer.weight.device.index == device
        and layer.weight.shape == (layer.input_size_per_partition, layer.output_size)
    )


def _layers(model, tp):
    from sglang.srt.layers.linear import RowParallelLinear
    from sglang.srt.layers.quantization.modelslim.schemes import ModelSlimW8A8Int8
    from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA

    device = torch.npu.current_device()
    for name, attn in model.named_modules():
        if not isinstance(attn, DeepseekV2AttentionMLA):
            continue
        layer = getattr(attn, "o_proj", None)
        if (
            type(layer) is not RowParallelLinear
            or type(layer.scheme) is not ModelSlimW8A8Int8
            or not _is_local_shard(layer, tp, device)
            or hasattr(layer, "_derived_weight_cache_error")
            or hasattr(attn, "o_proj_allreduce")
        ):
            continue
        yield name, attn


def _decode_backend():
    from sglang.srt.layers.dp_attention import require_gathered_buffer
    from sglang.srt.model_executor.cuda_graph_config import Backend
    from sglang.srt.runtime_context import (
        attention_backends,
        get_disagg,
        get_exec,
        get_lora,
        get_parallel,
        get_spec,
    )

    # Prefill never uses the packed weights. Switching roles can change graph
    # mode after binding and mix capture and eager streams on one HCCL window.
    disagg = get_disagg()
    if disagg.disaggregation_mode == "prefill" or disagg.enable_pd_role_switch:
        return None

    parallel = get_parallel()
    execution = get_exec()
    _, decode_attention = attention_backends()
    graph = execution.graph.cuda_graph_config
    decode = graph.decode.backend if graph is not None else Backend.DISABLED
    if (
        get_spec().speculative_algorithm is not None
        or get_lora().enable_lora
        or decode_attention != "ascend"
        or parallel.attn_tp_size != parallel.tp_size
        or parallel.dp_size != 1
        or parallel.pp_size != 1
        or parallel.attn_cp_size != 1
        or parallel.dcp_size != 1
        or require_gathered_buffer()
        or execution.overlap.enable_two_batch_overlap
        or execution.features.enable_memory_saver
        or execution.offload.cpu_offload_gb > 0
        or execution.offload.offload_group_size > 0
        or execution.deterministic.enable_deterministic_inference
        or execution.graph.enable_torch_compile
        or decode not in (Backend.DISABLED, Backend.FULL)
    ):
        return None
    return decode


@torch.no_grad()
def maybe_bind(model) -> OProjFusion | None:
    """Called by the GLM DSA target model after weight placement, before capture."""
    from sglang.srt.model_executor.cuda_graph_config import Backend
    from sglang.srt.runtime_context import get_parallel

    tp = get_parallel().attn_tp_group
    if tp is None or tp.world_size <= 1:
        return None
    # Vote once at startup, including ranks with the switch off. Otherwise a
    # mismatched environment could strand peers in communicator creation.
    enabled = envs.SGLANG_NPU_ENABLE_FUSED_O_PROJ_ALLREDUCE.get()
    backend = _decode_backend() if enabled else None
    if any(peer != backend for peer in tp.all_gather_object(backend)):
        logger.warning("Fused o_proj AllReduce settings differ across TP ranks")
        return None
    if backend is None:
        if enabled:
            logger.warning("Unsupported configuration for fused o_proj AllReduce")
        return None

    from sglang.srt.distributed.parallel_state import in_the_same_node_as

    if not all(in_the_same_node_as(tp.cpu_group)):
        logger.warning("Fused o_proj AllReduce requires one host")
        return None

    return _bind_layers(model, tp, eager=backend == Backend.DISABLED)


def _load_kernel():
    from sgl_kernel_npu.operators.attention import (
        OProjAllReduce,
        o_proj_allreduce,
        pack_o_proj_weight,
    )

    return OProjAllReduce, o_proj_allreduce, pack_o_proj_weight


def _bind_layers(model, tp, eager: bool) -> OProjFusion | None:
    # An older wheel, unsupported layer or failed allocation on just one
    # rank must never leave another rank entering a device collective alone.
    prepared = {}
    try:
        OProjAllReduce, o_proj_allreduce, pack_o_proj_weight = _load_kernel()
        for name, attn in _layers(model, tp):
            layer = attn.o_proj
            limit = OProjAllReduce.max_batch_size(layer.weight, tp.world_size)
            if limit:
                prepared[name] = (attn, _Projection(layer, pack_o_proj_weight, limit))
    except (ImportError, OSError, AttributeError, RuntimeError, ValueError) as exc:
        prepared.clear()
        logger.warning(
            "Cannot prepare fused o_proj on rank %d: %s", tp.rank_in_group, exc
        )
    # Every peer must select the same collective for each physical graph bucket.
    plan = [
        (name, op.k, op.n, op.dynamic, op.max_batch_size)
        for name, (_, op) in prepared.items()
    ]
    plans = tp.all_gather_object(plan)
    if not plan or any(peer != plan for peer in plans):
        logger.warning("No matching W8A8 o_proj plan across attention TP ranks")
        return None

    context = OProjAllReduce.create(tp.cpu_group, tp.device_group)
    if context is None:
        logger.warning("Fused o_proj AllReduce unavailable, using native attention TP")
        return None
    fusion = OProjFusion(context, eager, o_proj_allreduce)
    tp.on_destroy(fusion.close)
    for attn, op in prepared.values():
        op.fusion = fusion
        attn.o_proj_allreduce = op
        attn.o_proj._derived_weight_cache_error = _WEIGHT_CACHE_ERROR
        fusion.layers.append(attn)
    logger.info(
        "Enabled AscendC W8A8 o_proj AllReduce for %d GLM DSA layers", len(plan)
    )
    return fusion
