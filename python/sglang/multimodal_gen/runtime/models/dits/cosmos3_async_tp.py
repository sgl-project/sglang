# SPDX-License-Identifier: Apache-2.0
"""Async TP for Cosmos3 BF16 and ModelOpt FP8 generation."""

from functools import cache, partial
from typing import NamedTuple

import torch
import torch.distributed as dist

from sglang.kernels.fused_op import get_fused_op_backend
from sglang.kernels.ops.diffusion.common.partial_sum import PartialSum
from sglang.kernels.ops.gemm import fp8_scaled_mm_out
from sglang.kernels.ops.quantization.fp8_kernel import static_quant_fp8
from sglang.kernels.selector import get_kernel
from sglang.kernels.spec import KernelBackend
from sglang.multimodal_gen.runtime.distributed import get_tp_group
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
from sglang.multimodal_gen.runtime.layers.quantization.modelopt.step_precision import (
    GENERATION_PATH,
    MODELOPT_FP8_LINEAR_METHODS,
    StepMixedPrecisionFp8LinearMethod,
    dequantize_fp8_w8a16_weight,
)
from sglang.srt.batch_invariant_ops.batch_invariant_ops import (
    is_batch_invariant_mode_enabled,
)
from sglang.srt.layers.quantization.fp8_utils import use_triton_w8a8_fp8_kernel

# Execution plan


class LayerPlan(NamedTuple):
    attention: AsyncTpPlan
    down: AsyncTpPlan


def _band_plan(rows: int, chunks: int) -> AsyncTpPlan:
    plan = AsyncTpPlan(chunks)
    # Publish every actual chunk. The final publication is implicit.
    num_chunks = len(plan.producer_slices(rows))
    return AsyncTpPlan(plan.chunks, tuple(range(1, num_chunks)))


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


def supports_projections(layer, controller, precision: str, group=None) -> bool:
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
            and (precision != "w8a8" or _supports_fp8_out(projection))
        ):
            return False
    return True


def _standard_layer(layer, controller, precision, group, width) -> bool:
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
        and supports_projections(layer, controller, precision, group)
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


def _agree_on_mode(group, device, eligible: bool, precision: str) -> bool:
    # All ranks must agree on the same precision before publishing any slices.
    modes = torch.tensor(
        [eligible and precision == mode for mode in ("bf16", "w8a8", "w8a16")],
        dtype=torch.int32,
        device=device,
    )
    dist.all_reduce(modes, op=dist.ReduceOp.MIN, group=group.device_group)
    return any(modes.tolist())


def plan_projections(
    layers, hidden, controller, precision: str, *, allowed: bool
) -> list[LayerPlan] | None:
    """All ranks must accept the model's choice before publishing any rows."""
    width = hidden.shape[-1]
    rows = hidden.numel() // width
    # On PCIe, short projections cannot hide the launch overhead. Use the
    # checkpoint mode shared by both ranks before voting on step precision.
    min_rows = 512
    if controller is not None:
        min_rows = 1280 if width == 4096 else 768
    if rows < min_rows:
        return None

    group = get_tp_group()
    eligible = (
        allowed
        and hidden.dtype is torch.bfloat16
        and hidden.is_contiguous()
        and not torch.is_grad_enabled()
        and not is_batch_invariant_mode_enabled()
        and get_fused_op_backend() is None
        and (controller is None or not use_triton_w8a8_fp8_kernel)
        and all(
            _standard_layer(layer, controller, precision, group, width)
            for layer in layers
        )
    )
    if not _agree_on_mode(group, hidden.device, eligible, precision):
        return None
    if not ASYNC_TP.ready(group) or ASYNC_TP.copy_stream is None:
        return None
    if precision == "w8a16":
        # At M=10560, swapping these counts changes cuBLAS accumulation order.
        return [LayerPlan(AsyncTpPlan(5), AsyncTpPlan(4))] * len(layers)

    chunks = 1 if rows < 768 else min(6, 2 + rows // 2560)
    bands = _band_plan(rows, chunks)
    # Only the last down projection has no subsequent QKV consumer.
    final = AsyncTpPlan(bands.chunks)
    return [
        LayerPlan(bands, bands if i + 1 < len(layers) else final)
        for i in range(len(layers))
    ]


@cache
def _fp8_gemm() -> str | None:
    try:
        import sgl_kernel
    except (ImportError, OSError):
        return None
    # The Python package and loaded CUDA extension can be from different builds.
    for name in ("fp8_scaled_mm_out", "fp8_scaled_mm"):
        if hasattr(sgl_kernel, name) and hasattr(torch.ops.sgl_kernel, name):
            return name
    return None


def _supports_fp8_out(layer) -> bool:
    weight = layer.weight
    scale_a, scale_b = layer.input_scale, layer.weight_scale
    k, n = layer.input_size_per_partition, layer.output_size_per_partition
    return (
        weight.dtype is torch.float8_e4m3fn
        and weight.shape == (k, n)
        and weight.stride() == (1, k)
        and k % 16 == n % 16 == 0
        and weight.data_ptr() % 16 == 0
        and scale_a is not None
        and scale_b is not None
        and scale_a.numel() == 1
        and scale_b.numel() == n
        and scale_a.device == scale_b.device == weight.device
        and scale_a.dtype is scale_b.dtype is torch.float32
        and scale_a.is_contiguous()
        and scale_b.is_contiguous()
        # SM100+ loads column scales elementwise in fp8_scaled_mm_out.
        and (
            scale_b.data_ptr() % 16 == 0
            or (
                weight.is_cuda
                and torch.cuda.get_device_capability(weight.device)[0] >= 10
            )
        )
    )


def _write_fp8_rows(layer, rows, output):
    scale = layer.input_scale
    if rows.is_cuda and torch.cuda.get_device_capability(rows.device)[0] < 9:
        # Older CUTLASS epilogues require one scale per row.
        scale = scale.repeat(rows.shape[0])
    if _fp8_gemm() == "fp8_scaled_mm_out":
        fp8_scaled_mm_out(rows, layer.weight, scale, layer.weight_scale, out=output)
    else:
        # Keep the same CUTLASS GEMM on wheels without the out variant.
        gemm = get_kernel("gemm.fp8_scaled_mm", KernelBackend.AOT)
        output.copy_(gemm(rows, layer.weight, scale, layer.weight_scale, output.dtype))


def _prepare_projection(layer, dtype):
    method = layer.quant_method
    if type(method) is UnquantizedLinearMethod:
        if type(layer) is RowParallelLinear:
            return None, layer.partial_into
        weight = layer.weight.t()
    elif method.controller.use_high_precision(method.path):
        weight = dequantize_fp8_w8a16_weight(layer, dtype).t()
    else:

        def quantize(rows):
            return static_quant_fp8(rows, layer.input_scale)[0]

        return quantize, partial(_write_fp8_rows, layer)

    def write_bf16(rows, output):
        torch.mm(rows, weight, out=output)

    return None, write_bf16


def _projector(layer, dtype):
    quantize, project = _prepare_projection(layer, dtype)
    if quantize is None:
        return project

    def write(rows, output):
        project(quantize(rows), output)

    return write


def cosmos3_row_parallel(
    layer,
    hidden: torch.Tensor,
    like: torch.Tensor,
    *,
    plan: AsyncTpPlan | None = None,
) -> torch.Tensor | PendingPartials:
    """Only a rank-agreed plan may bypass the row projection's all-reduce."""
    if plan is None:
        return layer(hidden)[0]

    rows = hidden.reshape(-1, hidden.shape[-1]).contiguous()
    quantize, write_rows = _prepare_projection(layer, rows.dtype)
    if quantize is not None:
        rows = quantize(rows)
    result = ASYNC_TP.submit(layer, rows, like, write_rows=write_rows, plan=plan)
    if result is None:
        return layer(hidden)[0]
    if isinstance(result, PendingPartials):
        return result
    return result.reduce().view(like.shape)


# Column-parallel consumers


def project_ready_rows(pending: PendingPartials, norm, column, residual):
    """Reduce and normalize each band before applying the column projection."""
    rows = residual.view(-1, residual.shape[-1])
    n = column.output_size_per_partition
    output = residual.new_empty((rows.shape[0], n))
    project = _projector(column, rows.dtype)

    def consume_rows(region: slice, parts: PartialSum) -> None:
        normalized, _ = norm(parts.reduce(), rows[region])
        project(normalized, output[region])

    pending.consume(consume_rows)
    return output.view(*residual.shape[:-1], n)


def project_mlp_rows(
    pending: PendingPartials, norm, mlp, residual: torch.Tensor, plan: AsyncTpPlan
) -> torch.Tensor | PendingPartials:
    """Enqueue each Down projection before waiting for the next attention band."""
    rows = residual.view(-1, residual.shape[-1])
    column = mlp.gate_up_proj
    gate_up_proj = _projector(column, rows.dtype)
    down_proj = _projector(mlp.down_proj, rows.dtype)

    def write_rows(region: slice, parts: PartialSum, dst: torch.Tensor) -> None:
        normalized, _ = norm(parts.reduce(), rows[region])
        gate_up = rows.new_empty((len(normalized), column.output_size_per_partition))
        gate_up_proj(normalized, gate_up)
        down_proj(mlp.act_fn(gate_up), dst)

    result = pending.consume_into(
        mlp.down_proj, residual, plan=plan, write_rows=write_rows
    )
    if isinstance(result, PendingPartials):
        return result
    return result.reduce().view(residual.shape)
