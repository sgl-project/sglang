from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import regex as re
import torch
from humming import dtypes
from humming.layer import HummingInputSchema, HummingMethod
from humming.schema import BaseWeightSchema, HummingWeightSchema

from sglang.srt.environ import envs
from sglang.srt.layers.moe import get_moe_a2a_backend
from sglang.srt.runtime_context import get_exec

if TYPE_CHECKING:
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE


def humming_is_layer_skipped(config: dict[str, Any], prefix: str):
    if not config:
        return True

    keys = ["ignored_layers", "ignore", "modules_to_not_convert"]
    ignored_layers: list[str] = []
    for key in keys:
        if key in config:
            ignored_layers = config[key] or []
            break

    if any(module_name in prefix for module_name in ignored_layers):
        return True
    if "lm_head" in prefix:
        return True

    for regex in config.get("dynamic", {}):
        if regex[:1] != "-":
            continue
        if re.match(regex[2:], prefix):
            return True

    return False


def _set_humming_dispatcher_output_dtype(
    layer: torch.nn.Module, output_dtype: str
) -> None:
    dispatcher = getattr(layer, "dispatcher", None)
    if dispatcher is None:
        return

    quant_config = dict(getattr(dispatcher, "quant_config", None) or {})
    quant_config["dispatcher_output_dtype"] = output_dtype
    dispatcher.set_quant_config(quant_config)


def configure_humming_deepep_dispatch(layer: torch.nn.Module) -> bool:
    if not get_moe_a2a_backend().is_deepep():
        layer._humming_uses_deepep_fp8_dispatch = False
        _set_humming_dispatcher_output_dtype(layer, "bf16")
        return False

    output_dtype = get_exec().moe.deepep_dispatcher_output_dtype
    if output_dtype == "auto":
        output_dtype = "bf16" if envs.SGLANG_DEEPEP_BF16_DISPATCH.get() else "fp8"
    if output_dtype not in ("bf16", "fp8"):
        raise ValueError(
            f"Humming does not support DeepEP {output_dtype} dispatch; "
            "use --deepep-dispatcher-output-dtype=bf16 or fp8."
        )

    _set_humming_dispatcher_output_dtype(layer, output_dtype)
    use_fp8 = output_dtype == "fp8"
    layer._humming_uses_deepep_fp8_dispatch = use_fp8
    return use_fp8


def make_humming_deepep_input_schema(
    sublayer_name: str,
    shape_k: int,
    *,
    weight_schema: HummingWeightSchema | None = None,
    param_dtype: torch.dtype | None = None,
) -> HummingInputSchema:
    if shape_k % 128 != 0:
        raise ValueError(
            f"Humming FP8 dispatch requires {sublayer_name} K={shape_k} "
            "to be divisible by 128."
        )
    input_schema = HummingInputSchema(
        a_dtype="float8e4m3",
        input_scale_group_size=128,
        input_scale_dtype="float32",
        input_quant_mode="dynamic_group",
    )
    if weight_schema is not None and not input_schema.is_compatible_with(
        weight_schema, param_dtype
    ):
        raise ValueError(
            f"Humming FP8 dispatch is incompatible with {sublayer_name} weights "
            "on this device: it requires FP8 inputs with FP32 group-128 scales. "
            "Use --deepep-dispatcher-output-dtype=bf16."
        )
    return input_schema


def humming_pad_multiples(
    input_schema: HummingInputSchema,
    weight_schema: Any,
    param_dtype: torch.dtype,
) -> tuple[int, int]:
    """Smallest (n, k) multiples humming's weight transform accepts.

    `transform_humming_weight` asserts `padded_n % 64 == 0` and
    `padded_k % (2 * 256 // a_dtype.num_bits) == 0`; a group-quantized
    activation or weight scale adds its own divisibility along K. Anything
    beyond that adds work. For example, fixed 256/128 alignment increases
    W13 N from 640 to 768 and W2 K from 320 to 384.
    """
    a_dtype = input_schema.a_dtype or dtypes.DataType.from_torch_dtype(param_dtype)
    pad_k = 2 * (256 // a_dtype.num_bits)
    for group_size in (
        input_schema.input_scale_group_size,
        getattr(weight_schema, "weight_scale_group_size", 0),
    ):
        if group_size:
            pad_k = max(pad_k, group_size)
    return 64, pad_k


def humming_moe_padded_intermediate(
    intermediate: int,
    input_schema: HummingInputSchema,
    weight_schema: HummingWeightSchema,
    param_dtype: torch.dtype,
    tensor_names: set[str],
) -> int:
    # On SM90, Humming 0.1.18 can read W2 scales with the unpadded
    # stride. Give both GEMMs the same aligned intermediate before packing.
    if (
        input_schema.a_dtype != dtypes.float8e4m3
        or input_schema.input_scale_group_size != 32
        or input_schema.input_scale_dtype not in (None, dtypes.float32)
        or weight_schema.b_dtype != dtypes.float4e2m1
        or weight_schema.has_zero_point
        or not tensor_names <= {"weight", "weight_scale"}
    ):
        return intermediate
    pad_n, pad_k = humming_pad_multiples(input_schema, weight_schema, param_dtype)
    multiple = math.lcm(pad_k, pad_n // 2)
    return -(-intermediate // multiple) * multiple


def pad_humming_moe_intermediate(
    sublayer_name: str,
    tensors: dict[str, torch.Tensor],
    intermediate: int,
    padded: int,
) -> dict[str, torch.Tensor]:
    # Pad W13 as [gate | 0 | up | 0] so SiLU-and-mul splits it at the midpoint.
    # Pad W2 along K. Reuse each expert's maximum scale for padding to
    # preserve its E8M0 exponent range.
    out = {}
    for key, tensor in tensors.items():
        is_e8m0 = tensor.dtype == torch.float8_e8m0fnu
        src = tensor.view(torch.uint8) if is_e8m0 else tensor
        if sublayer_name == "w13":
            shape = (src.size(0), 2 * padded, src.size(2))
        else:
            cols, rem = divmod(src.size(-1) * padded, intermediate)
            assert rem == 0, f"{key}: K width {src.size(-1)} cannot pad to {padded}"
            shape = (src.size(0), src.size(1), cols)
        if key == "weight_scale":
            fill = src.amax(dim=(1, 2), keepdim=True)
            dst = fill.expand(shape).contiguous()
        else:
            dst = src.new_zeros(shape)
        if sublayer_name == "w13":
            dst[:, :intermediate] = src[:, :intermediate]
            dst[:, padded : padded + intermediate] = src[:, intermediate:]
        else:
            dst[..., : src.size(-1)] = src
        out[key] = dst.view(torch.float8_e8m0fnu) if is_e8m0 else dst
    return out


def prepare_humming_moe_layer(layer: FusedMoE, quant_config: dict):
    weight_schema = BaseWeightSchema.from_config(quant_config)
    input_quant_config = envs.SGLANG_HUMMING_INPUT_QUANT_CONFIG.get() or {}
    if humming_is_layer_skipped(input_quant_config, layer.layer_name):
        input_schema = HummingInputSchema()
    else:
        # TODO: read input_quant_config from quant_config
        input_schema = HummingInputSchema.from_config(input_quant_config)

    use_deepep_fp8_dispatch = configure_humming_deepep_dispatch(layer)

    shape_config = {
        "w13": (
            layer.intermediate_size_per_partition * 2,
            layer.hidden_size,
        ),
        "w2": (
            layer.hidden_size,
            layer.intermediate_size_per_partition,
        ),
    }

    layer.weight_schemas = {}
    layer.input_schemas = {}

    align_intermediate = getattr(
        getattr(layer, "quant_config", None), "requires_aligned_moe_intermediate", False
    )
    padded_intermediate = None
    for sublayer_name, (shape_n, shape_k) in shape_config.items():
        padded_intermediate = _prepare_humming_moe_sublayer(
            padded_intermediate=padded_intermediate,
            align_intermediate=align_intermediate,
            layer=layer,
            sublayer_name=sublayer_name,
            shape_n=shape_n,
            shape_k=shape_k,
            weight_schema=weight_schema,
            input_schema=input_schema,
            use_deepep_fp8_dispatch=use_deepep_fp8_dispatch,
        )
        # Free the replaced blocks before later allocations split them and strand
        # the rest.
        torch.cuda.empty_cache()

    if align_intermediate:
        layer.humming_padded_intermediate_size = padded_intermediate

    if not hasattr(layer, "locks"):
        device = layer.w13_weight.device
        locks = torch.zeros(1024, dtype=torch.int32, device=device)
        layer.register_buffer("locks", locks)


def _prepare_humming_moe_sublayer(
    layer: FusedMoE,
    sublayer_name: str,
    shape_n: int,
    shape_k: int,
    weight_schema: BaseWeightSchema,
    input_schema: HummingInputSchema,
    use_deepep_fp8_dispatch: bool,
    padded_intermediate: int | None,
    align_intermediate: bool,
) -> int:
    # Release old-weight references before the next sublayer.
    # Step 1: convert weight to humming standard format
    checkpoint_tensors: dict[str, torch.Tensor] = dict(
        (key.removeprefix(sublayer_name + "_"), value)
        for key, value in layer.state_dict().items()
        if key.startswith(sublayer_name + "_")
    )

    shape_n_stacks = [shape_n]
    shape_k_stacks = [shape_k]
    if sublayer_name == "w13":
        shape_n_stacks = [shape_n // 2] * 2

    weight_schema_new, tensors = weight_schema.convert_humming(
        tensors=checkpoint_tensors,
        shape_n_stacks=shape_n_stacks,
        shape_k_stacks=shape_k_stacks,
        num_experts=layer.num_local_experts,
        param_dtype=layer.params_dtype,
    )
    tensors = tensors.copy()
    tensors.pop("input_scale", None)
    tensors.pop("input_scale_2", None)

    layer.weight_schemas[sublayer_name] = weight_schema_new
    if use_deepep_fp8_dispatch:
        sub_input_schema = make_humming_deepep_input_schema(
            sublayer_name,
            shape_k,
            weight_schema=weight_schema_new,
            param_dtype=layer.params_dtype,
        )
    else:
        sub_input_schema, input_tensors = input_schema.convert_humming(
            tensors=checkpoint_tensors,
            shape_n_stacks=shape_n_stacks,
            shape_k_stacks=shape_k_stacks,
            num_experts=layer.num_local_experts,
            param_dtype=layer.params_dtype,
        )
        tensors.update(input_tensors)
    layer.input_schemas[sublayer_name] = sub_input_schema

    intermediate = layer.intermediate_size_per_partition
    if not align_intermediate:
        padded_intermediate = intermediate
    elif padded_intermediate is None:
        padded_intermediate = humming_moe_padded_intermediate(
            intermediate,
            sub_input_schema,
            weight_schema_new,
            layer.params_dtype,
            set(tensors),
        )
    if padded_intermediate != intermediate:
        tensors = pad_humming_moe_intermediate(
            sublayer_name, tensors, intermediate, padded_intermediate
        )
        if sublayer_name == "w13":
            shape_n = 2 * padded_intermediate
        else:
            shape_k = padded_intermediate

    # Preparing integer activations can replace E0Mx weight tensors. Register
    # the resulting tensors only after this conversion has completed.
    # Keep the standard Humming layout for all other models.
    pad_n_to_multiple, pad_k_to_multiple = 256, 128
    if align_intermediate:
        pad_n_to_multiple, pad_k_to_multiple = humming_pad_multiples(
            sub_input_schema, weight_schema_new, layer.params_dtype
        )
    HummingMethod.prepare_layer_meta(
        layer=layer,
        shape_n=shape_n,
        shape_k=shape_k,
        pad_n_to_multiple=pad_n_to_multiple,
        pad_k_to_multiple=pad_k_to_multiple,
        input_schema=sub_input_schema,
        weight_schema=weight_schema_new,
        has_bias=layer.with_bias,
        num_experts=layer.num_local_experts,
        torch_dtype=layer.params_dtype,
        sublayer_name=sublayer_name,
        tensors=tensors,
    )

    if padded_intermediate != intermediate:
        meta = layer.humming_metas[sublayer_name]
        extra_pad = meta.pad_shape_n if sublayer_name == "w13" else meta.pad_shape_k
        assert extra_pad == 0, (
            f"{sublayer_name} still has Humming padding after aligning "
            f"the intermediate to {padded_intermediate}"
        )

    for name, _ in list(layer.named_parameters()):
        if not name.startswith(sublayer_name + "_"):
            continue
        delattr(layer, name)

    for name, tensor in tensors.items():
        name = f"{sublayer_name}_{name}"
        param = torch.nn.Parameter(tensor, requires_grad=False)
        setattr(layer, name, param)

    # Step 2: transform weight (humming standard format) for forwarding
    HummingMethod.transform_humming_layer(layer, sublayer_name=sublayer_name)
    return padded_intermediate
