from __future__ import annotations

import logging
from typing import Callable, Optional

import torch

from sglang.srt.layers.quantization.marlin_utils import (
    USE_FP32_REDUCE_DEFAULT,
    marlin_make_workspace,
    marlin_permute_bias,
    marlin_permute_scales,
    should_use_atomic_add_reduce,
)
from sglang.srt.layers.quantization.utils import get_scalar_types
from sglang.srt.utils import is_cuda
from sglang.srt.utils.common import round_up
from sglang.srt.utils.custom_op import register_custom_op

_is_cuda = is_cuda()

if _is_cuda:
    from sglang.kernels.ops.gemm.gptq_marlin import gptq_marlin_gemm
    from sglang.kernels.ops.quantization.gptq_marlin_repack import gptq_marlin_repack

ScalarType, scalar_types = get_scalar_types()
logger = logging.getLogger(__name__)


def nvfp4_marlin_process_scales(marlin_scales: torch.Tensor) -> torch.Tensor:
    if not (marlin_scales >= 0).all():
        # NVFP4 ModelOpt scales are expected to be non-negative. Keep this as
        # a warning so unusual checkpoints can still load for diagnosis.
        logger.warning_once(
            "NVFP4 Marlin assumes non-negative scales, but negative scales "
            "were found. Accuracy may be degraded."
        )

    marlin_scales = marlin_scales.to(torch.half)
    marlin_scales = marlin_scales.view(-1, 4)[:, [0, 2, 1, 3]].view(
        marlin_scales.size(0), -1
    )
    marlin_scales = (marlin_scales * (2**7)).view(torch.int16) << 1
    marlin_scales = marlin_scales.view(torch.float8_e4m3fn)
    return marlin_scales[:, 1::2].contiguous()


def nvfp4_marlin_process_global_scale(global_scale: torch.Tensor) -> torch.Tensor:
    assert global_scale.dtype in [torch.half, torch.bfloat16]
    global_scale_shape = global_scale.shape
    fp4_exponent = 2
    if global_scale.dtype == torch.half:
        target_exponent = 5
    elif global_scale.dtype == torch.bfloat16:
        target_exponent = 8
    exponent_bias = 2 ** (target_exponent - 1) - 2 ** (fp4_exponent - 1)
    global_scale = global_scale * (2.0 ** (exponent_bias - 7))
    if global_scale_shape == torch.Size([]):
        global_scale = global_scale.reshape(1)
    return global_scale


def fake_apply_fp4_marlin_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_global_scale: torch.Tensor | None,
    workspace: torch.Tensor,
    size_n: int,
    size_k: int,
    bias: torch.Tensor | None = None,
    use_fp32_reduce: bool = USE_FP32_REDUCE_DEFAULT,
    batch_invariant: bool = False,
) -> torch.Tensor:
    del weight, weight_scale, weight_global_scale, workspace, size_k, bias
    out_shape = input.shape[:-1] + (size_n,)
    return input.new_empty(out_shape)


@register_custom_op(fake_impl=fake_apply_fp4_marlin_linear)
def apply_fp4_marlin_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_global_scale: torch.Tensor | None,
    workspace: torch.Tensor,
    size_n: int,
    size_k: int,
    bias: torch.Tensor | None = None,
    use_fp32_reduce: bool = USE_FP32_REDUCE_DEFAULT,
    batch_invariant: bool = False,
) -> torch.Tensor:
    if input.dtype not in (torch.float16, torch.bfloat16):
        raise RuntimeError("FP4 Marlin requires FP16 or BF16 activations.")

    reshaped_x = input.reshape(-1, input.shape[-1])
    out_shape = input.shape[:-1] + (size_n,)
    # Recover the physical Marlin tile dimensions from the repacked weight.
    # They can exceed the logical TP shard dimensions when preparation padded a
    # misaligned shard (e.g. N=928 -> 960 for TP=4).
    padded_size_k = weight.size(0) * 16
    padded_size_n = weight.size(1) * 8 // 16
    if padded_size_k != size_k:
        reshaped_x = torch.nn.functional.pad(reshaped_x, (0, padded_size_k - size_k))

    use_atomic_add = should_use_atomic_add_reduce(
        m=reshaped_x.size(0),
        n=padded_size_n,
        k=padded_size_k,
        device=input.device,
        dtype=input.dtype,
    )

    output = gptq_marlin_gemm(
        a=reshaped_x,
        c=None,
        b_q_weight=weight,
        b_scales=weight_scale,
        global_scale=weight_global_scale,
        b_zeros=None,
        g_idx=None,
        perm=None,
        workspace=workspace,
        b_q_type=scalar_types.float4_e2m1f,
        size_m=reshaped_x.size(0),
        size_n=padded_size_n,
        size_k=padded_size_k,
        is_k_full=True,
        use_atomic_add=use_atomic_add,
        use_fp32_reduce=use_fp32_reduce,
        batch_invariant=batch_invariant,
    )

    # A narrowed N dimension has the padded row stride, so materialize it
    # before reshaping. This is only needed for a TP shard that was padded.
    if padded_size_n != size_n:
        output = output[:, :size_n].contiguous()

    # This GEMM takes no bias, so it is added here, to the output in logical
    # channel order: `bias` is the layer's unpermuted, unpadded bias.
    if bias is not None:
        output.add_(bias)
    return output.reshape(out_shape)


def prepare_nvfp4_layer_for_marlin(layer: torch.nn.Module) -> None:
    if getattr(layer, "quant_config", None) is not None:
        group_size = layer.quant_config.group_size
        if group_size != 16:
            raise ValueError(f"NVFP4 Marlin requires group_size=16, got {group_size}.")

    part_size_n = layer.output_size_per_partition
    part_size_k = layer.input_size_per_partition
    param_dtype = getattr(layer, "params_dtype", getattr(layer, "orig_dtype", None))
    if param_dtype not in (torch.float16, torch.bfloat16):
        raise RuntimeError("NVFP4 Marlin requires FP16 or BF16 activation dtype.")

    assert layer.weight.shape == (part_size_n, part_size_k // 2)

    # Marlin accepts either N%64/K%128 or N%128/K%64. Select the smaller
    # padded shape, matching vLLM's marlin_padded_nk helper.
    padded_size_n, padded_size_k = min(
        (
            ((part_size_n + 63) // 64 * 64, (part_size_k + 127) // 128 * 128),
            ((part_size_n + 127) // 128 * 128, (part_size_k + 63) // 64 * 64),
        ),
        key=lambda nk: (nk[0] * nk[1], nk[0] + nk[1]),
    )

    if (padded_size_n, padded_size_k) != (part_size_n, part_size_k):
        pad_rows = padded_size_n - part_size_n
        pad_cols = (padded_size_k - part_size_k) // 2
        scale_pad_cols = (padded_size_k - part_size_k) // 16
        layer.weight = torch.nn.Parameter(
            torch.nn.functional.pad(layer.weight, (0, pad_cols, 0, pad_rows)),
            requires_grad=False,
        )
        layer.weight_scale = torch.nn.Parameter(
            torch.nn.functional.pad(
                layer.weight_scale, (0, scale_pad_cols, 0, pad_rows)
            ),
            requires_grad=False,
        )

    device = layer.weight.device
    layer.workspace = marlin_make_workspace(device)

    perm = torch.empty(0, dtype=torch.int, device=device)
    qweight = layer.weight.view(torch.int32).T.contiguous()
    marlin_qweight = gptq_marlin_repack(
        b_q_weight=qweight,
        perm=perm,
        size_k=padded_size_k,
        size_n=padded_size_n,
        num_bits=4,
    )
    layer.weight = torch.nn.Parameter(marlin_qweight, requires_grad=False)

    weight_scale = layer.weight_scale.T.contiguous().to(param_dtype)
    weight_scale = marlin_permute_scales(
        s=weight_scale,
        size_k=padded_size_k,
        size_n=padded_size_n,
        group_size=16,
    )
    weight_scale = nvfp4_marlin_process_scales(weight_scale)
    layer.weight_scale = torch.nn.Parameter(weight_scale, requires_grad=False)

    weight_global_scale = layer.weight_global_scale.to(param_dtype)
    weight_global_scale = nvfp4_marlin_process_global_scale(weight_global_scale)
    layer.weight_global_scale = torch.nn.Parameter(
        weight_global_scale, requires_grad=False
    )
    # layer.bias is left in logical order and length: apply_fp4_marlin_linear
    # adds it after the GEMM, and with skip_bias_add the linear layer returns it
    # to its caller. Only the MoE kernel, which applies bias in-kernel, needs it
    # permuted.


def prepare_mxfp4_layer_for_marlin(layer: torch.nn.Module) -> None:
    group_size = 32
    if getattr(layer, "quant_config", None) is not None:
        configured = layer.quant_config.group_size
        if configured != group_size:
            raise ValueError(
                f"MXFP4 Marlin requires group_size={group_size}, got {configured}."
            )

    part_size_n = layer.output_size_per_partition
    part_size_k = layer.input_size_per_partition
    param_dtype = getattr(layer, "params_dtype", getattr(layer, "orig_dtype", None))
    # The E8M0 scale decoder is only instantiated for bf16; see marlin/dequant.h.
    if param_dtype != torch.bfloat16:
        raise RuntimeError("MXFP4 Marlin requires BF16 activation dtype.")

    assert layer.weight.shape == (part_size_n, part_size_k // 2)

    # Marlin accepts either N%64/K%128 or N%128/K%64. Select the smaller
    # padded shape, matching vLLM's marlin_padded_nk helper.
    padded_size_n, padded_size_k = min(
        (
            ((part_size_n + 63) // 64 * 64, (part_size_k + 127) // 128 * 128),
            ((part_size_n + 127) // 128 * 128, (part_size_k + 63) // 64 * 64),
        ),
        key=lambda nk: (nk[0] * nk[1], nk[0] + nk[1]),
    )

    if (padded_size_n, padded_size_k) != (part_size_n, part_size_k):
        pad_rows = padded_size_n - part_size_n
        pad_cols = (padded_size_k - part_size_k) // 2
        scale_pad_cols = (padded_size_k - part_size_k) // group_size
        layer.weight = torch.nn.Parameter(
            torch.nn.functional.pad(layer.weight, (0, pad_cols, 0, pad_rows)),
            requires_grad=False,
        )
        layer.weight_scale = torch.nn.Parameter(
            torch.nn.functional.pad(
                layer.weight_scale, (0, scale_pad_cols, 0, pad_rows)
            ),
            requires_grad=False,
        )

    device = layer.weight.device
    layer.workspace = marlin_make_workspace(device)

    perm = torch.empty(0, dtype=torch.int, device=device)
    qweight = layer.weight.view(torch.int32).T.contiguous()
    marlin_qweight = gptq_marlin_repack(
        b_q_weight=qweight,
        perm=perm,
        size_k=padded_size_k,
        size_n=padded_size_n,
        num_bits=4,
    )
    layer.weight = torch.nn.Parameter(marlin_qweight, requires_grad=False)

    # Scales are raw E8M0 exponent bytes: reinterpret rather than convert, then
    # permute and repack in the same order as prepare_moe_mxfp4_layer_for_marlin.
    weight_scale = _normalize_scale_tensor(layer.weight_scale, param_dtype)
    weight_scale = weight_scale.T.contiguous()
    weight_scale = marlin_permute_scales(
        s=weight_scale,
        size_k=padded_size_k,
        size_n=padded_size_n,
        group_size=group_size,
    )
    weight_scale = mxfp4_marlin_process_scales(weight_scale, input_dtype=param_dtype)
    layer.weight_scale = torch.nn.Parameter(weight_scale, requires_grad=False)
    # layer.bias stays in logical order and length; see
    # prepare_nvfp4_layer_for_marlin.


def mxfp4_marlin_process_scales(
    marlin_scales: torch.Tensor,
    input_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if input_dtype is None or input_dtype.itemsize == 2:
        marlin_scales = marlin_scales.view(-1, 4)[:, [0, 2, 1, 3]].view(
            marlin_scales.size(0), -1
        )
    marlin_scales = marlin_scales.to(torch.float8_e8m0fnu)
    if input_dtype == torch.float8_e4m3fn:
        marlin_scales = marlin_scales.view(torch.uint8)
        assert marlin_scales.max() <= 249
        # exponent_bias (fp4->fp8) = 2 ** 3 - 2 ** 1 = 6
        marlin_scales = marlin_scales + 6
        marlin_scales = marlin_scales.view(torch.float8_e8m0fnu)
    return marlin_scales


def _normalize_scale_tensor(
    scales: torch.Tensor, target_dtype: torch.dtype
) -> torch.Tensor:
    # The kernel consumes E8M0 exponents. Regardless of the placeholder dtype
    # the loader used, we want the *numerical* value 2**e in ``target_dtype``.
    # float32/bfloat16/float16 containers hold the numerical 2**e directly
    # (they were filled via a dtype-promoting copy from uint8/e8m0).
    # uint8/int8 containers hold the raw E8M0 byte and must be reinterpreted.
    if scales.dtype == torch.float8_e8m0fnu:
        return scales.to(target_dtype)
    if scales.dtype == torch.uint8:
        return scales.view(torch.float8_e8m0fnu).to(target_dtype)
    if scales.dtype == torch.int8:
        return scales.view(torch.uint8).view(torch.float8_e8m0fnu).to(target_dtype)
    if scales.dtype in (torch.float32, torch.bfloat16, torch.float16):
        return scales.to(target_dtype)
    raise TypeError(f"Unsupported MXFP4 scale dtype for Marlin: {scales.dtype}")


def _get_optional_param(layer: torch.nn.Module, *names: str) -> torch.Tensor | None:
    for name in names:
        value = getattr(layer, name, None)
        if value is not None:
            return value
    return None


def deinterleave_moe_mxfp4_w13_for_marlin(layer: torch.nn.Module) -> None:
    """Convert GPT-OSS interleaved w13 rows to Marlin's contiguous halves.

    GPT-OSS stores gate/up rows as [gate0, up0, gate1, up1, ...]. The Marlin
    fused activation consumes [all_gate_rows, all_up_rows].
    """

    w13 = layer.w13_weight.data
    w13_scale = _get_optional_param(layer, "w13_weight_scale", "w13_weight_scale_inv")
    w13_bias = _get_optional_param(layer, "w13_weight_bias", "w13_bias")

    if w13.shape[1] % 2 != 0:
        raise ValueError(f"Expected even w13 row dimension, got {w13.shape}.")

    e, n, k = w13.shape
    layer.w13_weight.data = (
        w13.view(e, n // 2, 2, k).permute(0, 2, 1, 3).contiguous().view(e, n, k)
    )

    if w13_scale is not None:
        scale = w13_scale.data
        if scale.shape[1] != n:
            raise ValueError(
                f"Expected w13 scale row dimension {n}, got {scale.shape}."
            )
        w13_scale.data = (
            scale.view(e, n // 2, 2, scale.shape[-1])
            .permute(0, 2, 1, 3)
            .contiguous()
            .view(e, n, scale.shape[-1])
        )

    if w13_bias is not None:
        bias = w13_bias.data
        if bias.shape[1] != n:
            raise ValueError(f"Expected w13 bias row dimension {n}, got {bias.shape}.")
        w13_bias.data = bias.view(e, n // 2, 2).permute(0, 2, 1).contiguous().view(e, n)


def _repack_moe_fp4_weight_for_marlin(
    weight: torch.Tensor,
    *,
    num_experts: int,
    size_n: int,
    size_k: int,
    perm: torch.Tensor,
    in_place: bool = False,
) -> torch.Tensor:
    assert weight.shape == (num_experts, size_n, size_k // 2)
    assert weight.is_contiguous() or not in_place

    # The Marlin layout has the same byte count as the packed checkpoint layout, so a
    # layer's own weight can take the repacked experts one at a time (no second copy).
    out = (
        weight
        if in_place
        else torch.empty_like(weight, memory_format=torch.contiguous_format)
    )
    for i in range(num_experts):
        qweight = weight[i].view(torch.int32).T.contiguous()
        marlin_qweight = gptq_marlin_repack(
            b_q_weight=qweight,
            perm=perm,
            size_k=size_k,
            size_n=size_n,
            num_bits=4,
        )
        out[i].view(torch.int32).view(-1).copy_(marlin_qweight.view(-1))
    return out.view(torch.int32).view(num_experts, size_k // 16, size_n * 2)


# Input scale bytes per chunk of experts. Measured on 256 experts of
# [1024, 128] BF16 scales: peak extra memory below the per-expert loop's.
_SCALE_CHUNK_BYTES = 4 * 1024 * 1024


def _permute_moe_fp4_scales_for_marlin(
    scales: torch.Tensor,
    *,
    num_experts: int,
    size_n: int,
    size_k: int,
    group_size: int,
    process_scales: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    # The permutation and every process_scales work on whole rows of one expert,
    # so a chunk of experts goes through at once: a few host syncs per chunk, not
    # per expert. Chunks bound the temporaries to about _SCALE_CHUNK_BYTES each.
    expert_bytes = scales[0].numel() * scales.element_size()
    chunk = max(1, _SCALE_CHUNK_BYTES // expert_bytes)
    out = None
    for start in range(0, num_experts, chunk):
        end = min(start + chunk, num_experts)
        scale = scales[start:end].transpose(1, 2).contiguous()
        marlin_scales = marlin_permute_scales(
            s=scale,
            size_k=size_k,
            size_n=size_n,
            group_size=group_size,
        )
        processed = process_scales(marlin_scales)
        processed = processed.reshape(end - start, -1, processed.shape[-1])
        if out is None:
            out = processed.new_empty((num_experts, *processed.shape[1:]))
        out[start:end] = processed
    return out


def _pad_w13_shards(
    x: torch.Tensor, *, num_shards: int, padded_size: int
) -> torch.Tensor:
    """Zero-pad each of the ``num_shards`` row blocks of an MoE w13 tensor
    ``[experts, num_shards * size, ...]`` (gate and up, or the one non-gated
    block) to ``padded_size`` rows, since a gated activation splits the GEMM
    output in half."""
    num_experts, rows = x.shape[:2]
    size = rows // num_shards
    x = x.reshape(num_experts, num_shards, size, *x.shape[2:])
    pad = (0, 0) * (x.dim() - 3) + (0, padded_size - size)
    x = torch.nn.functional.pad(x, pad)
    return x.reshape(num_experts, num_shards * padded_size, *x.shape[3:])


def prepare_moe_mxfp4_layer_for_marlin(layer: torch.nn.Module) -> None:
    group_size = 32
    w13 = layer.w13_weight.data
    w2 = layer.w2_weight.data
    w13_scale = _get_optional_param(layer, "w13_weight_scale", "w13_weight_scale_inv")
    w2_scale = _get_optional_param(layer, "w2_weight_scale", "w2_weight_scale_inv")
    w13_bias = _get_optional_param(layer, "w13_weight_bias", "w13_bias")
    w2_bias = _get_optional_param(layer, "w2_weight_bias", "w2_bias")

    if w13_scale is None or w2_scale is None:
        raise ValueError("MXFP4 Marlin requires w13/w2 weight scales.")

    w13_scale_data = w13_scale.data if hasattr(w13_scale, "data") else w13_scale
    w2_scale_data = w2_scale.data if hasattr(w2_scale, "data") else w2_scale
    w13_bias_data = w13_bias.data if hasattr(w13_bias, "data") else w13_bias
    w2_bias_data = w2_bias.data if hasattr(w2_bias, "data") else w2_bias

    # Gated experts fuse gate and up into w13; non-gated experts have only up.
    # Layers built without a runner config (the fused GPT-OSS paths) are gated.
    moe_runner_config = getattr(layer, "moe_runner_config", None)
    num_shards = (
        1 if moe_runner_config is not None and not moe_runner_config.is_gated else 2
    )

    num_experts = w13.shape[0]
    intermediate_size = w13.shape[1] // num_shards
    hidden_size = w13.shape[2] * 2
    if hidden_size % 128 == 0:
        padded_intermediate_size = ((intermediate_size + 63) // 64) * 64
    else:
        if hidden_size % 64 != 0:
            raise ValueError(
                f"MXFP4 Marlin requires hidden_size to be divisible by 64, "
                f"got {hidden_size}."
            )
        padded_intermediate_size = ((intermediate_size + 127) // 128) * 128
    param_dtype = getattr(
        layer,
        "orig_dtype",
        w13_bias_data.dtype if w13_bias_data is not None else torch.bfloat16,
    )

    device = w13.device
    layer.workspace = marlin_make_workspace(device, 4)
    perm = torch.empty(0, dtype=torch.int, device=device)

    def _pad_w13(x: torch.Tensor) -> torch.Tensor:
        if padded_intermediate_size == intermediate_size:
            return x
        return _pad_w13_shards(
            x, num_shards=num_shards, padded_size=padded_intermediate_size
        )

    def _pad_w2(x: torch.Tensor, packing: int) -> torch.Tensor:
        if padded_intermediate_size == intermediate_size:
            return x
        return torch.nn.functional.pad(
            x, (0, (padded_intermediate_size - intermediate_size) // packing)
        )

    w13 = _pad_w13(w13)
    w2 = _pad_w2(w2, packing=2)
    w13_scale_data = _pad_w13(_normalize_scale_tensor(w13_scale_data, param_dtype))
    w2_scale_data = _pad_w2(
        _normalize_scale_tensor(w2_scale_data, param_dtype),
        packing=group_size,
    )
    if w13_bias_data is not None:
        w13_bias_data = _pad_w13(w13_bias_data.unsqueeze(-1)).squeeze(-1)

    w13_size_n, w13_size_k = padded_intermediate_size * num_shards, hidden_size
    w2_size_n, w2_size_k = hidden_size, padded_intermediate_size

    def _process_scales(marlin_scales: torch.Tensor) -> torch.Tensor:
        return mxfp4_marlin_process_scales(marlin_scales, input_dtype=param_dtype)

    def _permute_bias(bias: torch.Tensor | None) -> torch.Tensor | None:
        if bias is None:
            return None
        tensor_list = []
        for i in range(num_experts):
            tensor_list.append(marlin_permute_bias(bias[i].to(param_dtype)))
        return torch.stack(tensor_list)

    w13_marlin = _repack_moe_fp4_weight_for_marlin(
        w13,
        num_experts=num_experts,
        size_n=w13_size_n,
        size_k=w13_size_k,
        perm=perm,
        in_place=True,
    )
    w2_marlin = _repack_moe_fp4_weight_for_marlin(
        w2,
        num_experts=num_experts,
        size_n=w2_size_n,
        size_k=w2_size_k,
        perm=perm,
        in_place=True,
    )
    w13_scale_marlin = _permute_moe_fp4_scales_for_marlin(
        w13_scale_data,
        num_experts=num_experts,
        size_n=w13_size_n,
        size_k=w13_size_k,
        group_size=group_size,
        process_scales=_process_scales,
    )
    w2_scale_marlin = _permute_moe_fp4_scales_for_marlin(
        w2_scale_data,
        num_experts=num_experts,
        size_n=w2_size_n,
        size_k=w2_size_k,
        group_size=group_size,
        process_scales=_process_scales,
    )

    layer.w13_weight = torch.nn.Parameter(w13_marlin, requires_grad=False)
    layer.w2_weight = torch.nn.Parameter(w2_marlin, requires_grad=False)
    layer.w13_weight_scale = torch.nn.Parameter(w13_scale_marlin, requires_grad=False)
    layer.w2_weight_scale = torch.nn.Parameter(w2_scale_marlin, requires_grad=False)

    if w13_bias_data is not None:
        layer.w13_weight_bias = torch.nn.Parameter(
            _permute_bias(w13_bias_data), requires_grad=False
        )
    if w2_bias_data is not None:
        layer.w2_weight_bias = torch.nn.Parameter(
            _permute_bias(w2_bias_data), requires_grad=False
        )

    # Marlin uses the repacked scales; release the loader-format parameters.
    for stale in ("w13_weight_scale_inv", "w2_weight_scale_inv"):
        if hasattr(layer, stale):
            delattr(layer, stale)


def _nvfp4_moe_marlin_padded_intermediate_size(
    intermediate_size: int, *, num_shards: int
) -> int:
    # GEMM1's N (num_shards * intermediate size) needs a multiple of 128.
    return round_up(intermediate_size, 128 // num_shards)


def check_gated_w13_scale_collapse_for_marlin(
    *,
    intermediate_size: int,
    w1_global_scale: torch.Tensor,
    w3_global_scale: torch.Tensor,
) -> None:
    """Refuse a gated layer whose w1 and w3 global scale columns are not
    exactly equal when Marlin pads its shard."""
    # Stopgap until #48931 applies the up projection's own global scale. Such
    # shards did not run on Marlin before it padded them; refuse them rather
    # than run w3 on w1's scale. Exact: 2e-9 and 8e-9 pass torch.allclose.
    if intermediate_size % 16 != 0:
        return  # prep refuses a split block-scale group with its own error
    padded_size = _nvfp4_moe_marlin_padded_intermediate_size(
        intermediate_size, num_shards=2
    )
    if padded_size != intermediate_size and not torch.equal(
        w1_global_scale, w3_global_scale
    ):
        raise ValueError(
            "The gate (w1) and up (w3) global weight scales of this NVFP4 MoE "
            "layer differ, and NVFP4 Marlin MoE applies the gate's global scale "
            "to both halves of w13. The intermediate size per partition "
            f"{intermediate_size} is padded to {padded_size}, and Marlin does "
            "not take such a layer until it applies the up projection's own "
            "global scale, a pending fix. A checkpoint whose w1 and w3 share one "
            "global scale per expert loads."
        )


def prepare_moe_nvfp4_layer_for_marlin(
    layer: torch.nn.Module, group_size: Optional[int] = None
) -> None:
    # compressed-tensors carries the group size on the per-layer scheme rather
    # than on layer.quant_config (which the MoE weight loader owns), so callers
    # outside ModelOpt pass it in.
    if group_size is None:
        group_size = layer.quant_config.group_size
    if group_size != 16:
        raise ValueError(f"NVFP4 Marlin MoE requires group_size=16, got {group_size}.")

    w13 = layer.w13_weight.data
    w2 = layer.w2_weight.data
    w13_scale = layer.w13_weight_scale.data
    w2_scale = layer.w2_weight_scale.data
    w13_global_scale = layer.w13_weight_scale_2.data
    w2_global_scale = layer.w2_weight_scale_2.data
    w13_bias = getattr(layer, "w13_bias", None)
    w2_bias = getattr(layer, "w2_bias", None)

    num_experts = w13.shape[0]
    num_shards = 2 if layer.moe_runner_config.is_gated else 1
    intermediate_size = w13.shape[1] // num_shards
    hidden_size = w13.shape[2] * 2
    param_dtype = layer.params_dtype
    if param_dtype not in (torch.float16, torch.bfloat16):
        raise RuntimeError("NVFP4 Marlin MoE requires FP16 or BF16 activations.")
    # moe_wna16_marlin.cuh's thread configs tile N by 128 or 256 and K by 64 or
    # 128, so both GEMMs' N (num_shards * intermediate size, hidden_size) need
    # a multiple of 128 and GEMM2's K (intermediate size) one of 64.
    if hidden_size % 128 != 0:
        raise ValueError(
            f"NVFP4 Marlin MoE needs hidden_size divisible by 128, got {hidden_size}."
        )
    # w2's block scales group GEMM2's K (the intermediate size) by 16, so a
    # shard that splits a group (MoE TP over an intermediate size not divisible
    # by 16 * TP) has no scale layout to pad.
    if intermediate_size % 16 != 0:
        raise ValueError(
            "NVFP4 Marlin MoE needs the intermediate size per partition divisible "
            f"by 16, one block-scale group, got {intermediate_size}."
        )

    device = w13.device
    layer.workspace = marlin_make_workspace(device, 4)
    perm = torch.empty(0, dtype=torch.int, device=device)

    padded_intermediate_size = _nvfp4_moe_marlin_padded_intermediate_size(
        intermediate_size, num_shards=num_shards
    )
    intermediate_size_pad = padded_intermediate_size - intermediate_size
    if intermediate_size_pad:
        w13 = _pad_w13_shards(
            w13, num_shards=num_shards, padded_size=padded_intermediate_size
        )
        w13_scale = _pad_w13_shards(
            w13_scale, num_shards=num_shards, padded_size=padded_intermediate_size
        )
        w2 = torch.nn.functional.pad(w2, (0, intermediate_size_pad // 2))
        w2_scale = torch.nn.functional.pad(w2_scale, (0, intermediate_size_pad // 16))
        if w13_bias is not None:
            w13_bias = _pad_w13_shards(
                w13_bias, num_shards=num_shards, padded_size=padded_intermediate_size
            )
        intermediate_size = padded_intermediate_size

    w13_size_n, w13_size_k = intermediate_size * num_shards, hidden_size
    w2_size_n, w2_size_k = hidden_size, intermediate_size

    def _process_global_scale(global_scale: torch.Tensor) -> torch.Tensor:
        return nvfp4_marlin_process_global_scale(global_scale.to(param_dtype))

    def _permute_bias(bias: torch.Tensor | None) -> torch.Tensor | None:
        if bias is None:
            return None
        tensor_list = []
        for i in range(num_experts):
            tensor_list.append(marlin_permute_bias(bias[i].to(param_dtype)))
        return torch.stack(tensor_list)

    layer.w13_weight = torch.nn.Parameter(
        _repack_moe_fp4_weight_for_marlin(
            w13,
            num_experts=num_experts,
            size_n=w13_size_n,
            size_k=w13_size_k,
            perm=perm,
            in_place=True,
        ),
        requires_grad=False,
    )
    layer.w2_weight = torch.nn.Parameter(
        _repack_moe_fp4_weight_for_marlin(
            w2,
            num_experts=num_experts,
            size_n=w2_size_n,
            size_k=w2_size_k,
            perm=perm,
            in_place=True,
        ),
        requires_grad=False,
    )
    layer.w13_weight_scale = torch.nn.Parameter(
        _permute_moe_fp4_scales_for_marlin(
            w13_scale.to(param_dtype),
            num_experts=num_experts,
            size_n=w13_size_n,
            size_k=w13_size_k,
            group_size=16,
            process_scales=nvfp4_marlin_process_scales,
        ),
        requires_grad=False,
    )
    layer.w2_weight_scale = torch.nn.Parameter(
        _permute_moe_fp4_scales_for_marlin(
            w2_scale.to(param_dtype),
            num_experts=num_experts,
            size_n=w2_size_n,
            size_k=w2_size_k,
            group_size=16,
            process_scales=nvfp4_marlin_process_scales,
        ),
        requires_grad=False,
    )
    layer.w13_weight_scale_2 = torch.nn.Parameter(
        _process_global_scale(w13_global_scale), requires_grad=False
    )
    layer.w2_weight_scale_2 = torch.nn.Parameter(
        _process_global_scale(w2_global_scale), requires_grad=False
    )

    if w13_bias is not None:
        layer.w13_bias = torch.nn.Parameter(
            _permute_bias(w13_bias), requires_grad=False
        )
    if w2_bias is not None:
        layer.w2_bias = torch.nn.Parameter(_permute_bias(w2_bias), requires_grad=False)
