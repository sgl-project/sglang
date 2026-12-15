# SPDX-License-Identifier: Apache-2.0
"""Async TP for Cosmos3 BF16 and ModelOpt FP8 generation."""

from functools import partial
from typing import NamedTuple

import torch
import torch.distributed as dist

from sglang.kernels.fused_op import get_fused_op_backend
from sglang.kernels.ops.diffusion.common.partial_sum import PartialSum
from sglang.kernels.ops.gemm import fp8_scaled_mm_out
from sglang.kernels.ops.quantization.fp8_kernel import static_quant_fp8
from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.distributed import get_tp_group, get_tp_world_size
from sglang.multimodal_gen.runtime.distributed.device_communicators.async_tp import (
    ASYNC_TP,
    AsyncTpPlan,
    PendingPartials,
)
from sglang.multimodal_gen.runtime.layers.activation import SiluAndMul
from sglang.multimodal_gen.runtime.layers.layernorm import RMSNorm
from sglang.multimodal_gen.runtime.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization.modelopt_fp8_step_precision import (
    GENERATION_PATH,
    MODELOPT_FP8_LINEAR_METHODS,
    StepMixedPrecisionFp8LinearMethod,
    dequantize_fp8_w8a16_weight,
)
from sglang.multimodal_gen.runtime.server_args import get_global_server_args
from sglang.srt.batch_invariant_ops.batch_invariant_ops import (
    is_batch_invariant_mode_enabled,
)
from sglang.srt.layers.quantization.fp8_utils import use_triton_w8a8_fp8_kernel

# Execution plan


class Tp2Plan(NamedTuple):
    attention: AsyncTpPlan
    down: AsyncTpPlan


def _band_plan(rows: int) -> AsyncTpPlan:
    # The final chunk is always published, including for one or two rows.
    return AsyncTpPlan(4, tuple(i for i in (1, 2) if i < rows))


def _has_hooks(module):
    return (
        "forward" in vars(module)
        or module._forward_hooks
        or module._forward_pre_hooks
        or torch.nn.modules.module._global_forward_hooks
        or torch.nn.modules.module._global_forward_pre_hooks
    )


def _standard_norm(norm) -> bool:
    return (
        type(norm) is RMSNorm
        and norm._forward_method == norm.forward_cuda
        and not norm.cast_x_before_out_mul
        and norm.variance_size_override is None
    )


def supports_tp2_projections(layer, controller, group=None) -> bool:
    """Check all four native projections before bypassing their forwards."""
    attn, mlp = layer.cross_attention, layer.mlp
    for projection, expected in (
        (attn.to_qkv, MergedColumnParallelLinear),
        (attn.to_out, RowParallelLinear),
        (mlp.gate_up_proj, MergedColumnParallelLinear),
        (mlp.down_proj, RowParallelLinear),
    ):
        if (
            type(projection) is not expected
            or projection.tp_size != 2
            or (group is not None and projection.tp_group is not group)
            or projection.bias is not None
        ):
            return False
        method = projection.quant_method
        if controller is None:
            if (
                type(method) is not UnquantizedLinearMethod
                or projection.weight.dtype is not torch.bfloat16
            ):
                return False
        elif not (
            type(method) is StepMixedPrecisionFp8LinearMethod
            and method.controller is controller
            and method.path == GENERATION_PATH
            and type(method.base_method) in MODELOPT_FP8_LINEAR_METHODS
            and method.base_method.cutlass_fp8_supported
        ):
            return False
    return True


def _standard_layer(layer, controller, group, width) -> bool:
    from sglang.multimodal_gen.runtime.models.dits.cosmos3video import (
        Cosmos3CrossAttention,
        Cosmos3GatedMLP,
        Cosmos3GenDecoderLayer,
    )

    if (
        type(layer) is not Cosmos3GenDecoderLayer
        or type(layer.mlp) is not Cosmos3GatedMLP
        or type(layer.cross_attention) is not Cosmos3CrossAttention
    ):
        return False
    attn, mlp = layer.cross_attention, layer.mlp
    return (
        _standard_norm(layer.input_layernorm)
        and _standard_norm(layer.post_attention_layernorm)
        and type(mlp.act_fn) is SiluAndMul
        and mlp.act_fn._forward_method == mlp.act_fn.forward_cuda
        and supports_tp2_projections(layer, controller, group)
        and attn.to_qkv.input_size_per_partition == width
        and mlp.gate_up_proj.input_size_per_partition == width
        and attn.to_out.output_size == width
        and mlp.down_proj.output_size == width
        and not attn.to_qkv.gather_output
        and not mlp.gate_up_proj.gather_output
        and all(
            row.input_is_parallel and row.reduce_results
            for row in (attn.to_out, mlp.down_proj)
        )
        and not any(
            _has_hooks(module)
            for module in (
                layer,
                layer.input_layernorm,
                layer.post_attention_layernorm,
                attn,
                attn.to_qkv,
                attn.to_out,
                mlp,
                mlp.gate_up_proj,
                mlp.act_fn,
                mlp.down_proj,
            )
        )
    )


def _column_key(layer, m: int, k: int):
    return (
        "cosmos3-column",
        layer.quant_method,
        layer.prefix,
        m,
        layer.output_size_per_partition,
        k,
    )


def _precision(controller) -> str:
    if controller is None:
        return "bf16"
    return "w8a16" if controller.use_high_precision(GENERATION_PATH) else "w8a8"


def _agree_on_mode(group, device, eligible: bool, precision: str) -> bool:
    # Both ranks must agree on the same precision before publishing any slices.
    modes = torch.tensor(
        [eligible and precision == mode for mode in ("bf16", "w8a8", "w8a16")],
        dtype=torch.int32,
        device=device,
    )
    dist.all_reduce(modes, op=dist.ReduceOp.MIN, group=group.device_group)
    return any(modes.tolist())


def plan_tp2(layers, hidden, controller) -> list[Tp2Plan] | None:
    """Agree on one schedule before starting this forward's TP2 collectives."""
    if (
        torch.compiler.is_compiling()
        or not hidden.is_cuda
        or hidden.numel() == 0
        or get_tp_world_size() != 2
        or not get_global_server_args().enable_async_tp
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    state = ASYNC_TP
    group = get_tp_group()
    width = hidden.shape[-1]
    # Agree on this forward before any per-projection collectives, even
    # when a hook is present on only one rank.
    eligible = (
        envs.SGLANG_DIFFUSION_TP_PEER_PARTIALS
        and hidden.dtype is torch.bfloat16
        and hidden.is_contiguous()
        and not torch.is_grad_enabled()
        and not is_batch_invariant_mode_enabled()
        and get_fused_op_backend() is None
        and (controller is None or not use_triton_w8a8_fp8_kernel)
        and all(_standard_layer(layer, controller, group, width) for layer in layers)
    )
    precision = _precision(controller)
    if not _agree_on_mode(group, hidden.device, eligible, precision):
        return None
    if not state.ready(group):
        return None
    if precision == "w8a16":
        # At M=10560, swapping these counts changes cuBLAS accumulation order.
        return [Tp2Plan(AsyncTpPlan(5), AsyncTpPlan(4))] * len(layers)

    rows = hidden.numel() // width
    bands = _band_plan(rows)
    whole = AsyncTpPlan(bands.chunks)

    def for_column(column):
        if state.projection_checks.get(_column_key(column, rows, width)):
            return bands
        return whole

    # Check new shapes against the native column before consuming bands.
    # Only the last down projection has no subsequent QKV consumer.
    return [
        Tp2Plan(
            for_column(layer.mlp.gate_up_proj),
            for_column(layers[i + 1].cross_attention.to_qkv)
            if i + 1 < len(layers)
            else whole,
        )
        for i, layer in enumerate(layers)
    ]


def _has_static_fp8_scales(layer, rows) -> bool:
    scale_a, scale_b = layer.input_scale, layer.weight_scale
    return (
        scale_a is not None
        and scale_b is not None
        and scale_a.numel() == 1
        and scale_b.numel() == layer.output_size_per_partition
        and scale_a.device == scale_b.device == rows.device
        and scale_a.dtype is scale_b.dtype is torch.float32
        and scale_a.is_contiguous()
        and scale_b.is_contiguous()
    )


def _write_fp8_rows(layer, rows, output):
    fp8_scaled_mm_out(
        rows,
        layer.weight,
        layer.input_scale,
        layer.weight_scale,
        out=output,
    )


# Row-parallel producers


def _matches_native_partial(layer, hidden, activation, write_rows, plan):
    """Check local output bits before any rank publishes a staged projection."""
    m, n = activation.shape[0], layer.output_size
    staged = torch.empty((m, n), device=hidden.device, dtype=torch.bfloat16)
    for region in plan.producer_slices(m):
        write_rows(activation[region], staged[region])
    native, _ = layer.apply_quant_method(hidden)
    return torch.equal(staged.view(torch.int16), native.reshape(m, n).view(torch.int16))


def _prepare_projection(layer, rows, precision):
    if precision == "bf16":
        return rows, layer.partial_into
    if precision == "w8a16":
        weight = dequantize_fp8_w8a16_weight(layer, rows.dtype).t()

        def write_bf16(chunk, output):
            torch.mm(chunk, weight, out=output)

        return rows, write_bf16

    activation = static_quant_fp8(rows, layer.input_scale)[0]
    return activation, partial(_write_fp8_rows, layer)


def cosmos3_row_parallel(
    layer,
    hidden: torch.Tensor,
    like: torch.Tensor,
    *,
    plan: AsyncTpPlan | None = None,
) -> torch.Tensor | PendingPartials:
    """Only a rank-agreed plan may bypass the row projection's all-reduce."""
    if plan is None or type(layer) is not RowParallelLinear:
        return layer(hidden)[0]

    method = layer.quant_method
    precision = _precision(getattr(method, "controller", None))
    rows = hidden.reshape(-1, hidden.shape[-1]).contiguous()
    m, k = rows.shape
    key = (
        "cosmos3-row",
        method,
        precision,
        layer.prefix,
        m,
        layer.output_size,
        k,
        hidden.dtype,
        plan.chunks,
    )
    state = ASYNC_TP
    prepared = None

    def matches_native():
        nonlocal prepared
        if precision == "w8a8" and not _has_static_fp8_scales(layer, rows):
            return False
        prepared = _prepare_projection(layer, rows, precision)
        return _matches_native_partial(layer, hidden, *prepared, plan)

    if not state.validate_projection(key, matches_native):
        return layer(hidden)[0]
    if prepared is None:
        prepared = _prepare_projection(layer, rows, precision)
    activation, write_rows = prepared
    result = state.submit(layer, activation, like, write_rows=write_rows, plan=plan)
    if result is None:
        return layer(hidden)[0]
    if isinstance(result, PendingPartials):
        return result
    return result.reduce().view(like.shape)


# Column-parallel consumers


def _write_column_rows(layer, rows: torch.Tensor, output: torch.Tensor) -> None:
    """Write a contiguous row range of an approved projection into BF16 output."""
    if type(layer.quant_method) is UnquantizedLinearMethod:
        torch.mm(rows, layer.weight.t(), out=output)
        return
    rows = static_quant_fp8(rows, layer.input_scale)[0]
    _write_fp8_rows(layer, rows, output)


def project_ready_rows(pending: PendingPartials, norm, column, residual):
    """Reduce and normalize each band before applying the column projection."""
    rows = residual.view(-1, residual.shape[-1])
    n = column.output_size_per_partition
    output = residual.new_empty((rows.shape[0], n))

    def consume_rows(region: slice, parts: PartialSum) -> None:
        normalized, _ = norm(parts.reduce(), rows[region])
        _write_column_rows(column, normalized, output[region])

    pending.consume(consume_rows)
    return output.view(*residual.shape[:-1], n)


def cosmos3_column_parallel(layer, hidden: torch.Tensor) -> torch.Tensor:
    """Return the native column and check its future consumer slices once."""
    native, _ = layer(hidden)
    if type(layer) is not MergedColumnParallelLinear:
        return native
    precision = _precision(getattr(layer.quant_method, "controller", None))
    if precision == "w8a16":
        return native

    rows = hidden.view(-1, hidden.shape[-1])
    m, k = rows.shape
    plan = _band_plan(m)
    if not plan.publish_after:
        return native
    key = _column_key(layer, m, k)

    def matches_native():
        if precision == "w8a8" and not _has_static_fp8_scales(layer, rows):
            return False
        n = layer.output_size_per_partition
        output = hidden.new_empty((m, n))
        for band in plan.consumer_slices(m):
            _write_column_rows(layer, rows[band], output[band])
        return torch.equal(
            output.view(torch.int16), native.view(m, n).view(torch.int16)
        )

    ASYNC_TP.validate_projection(key, matches_native)
    return native
