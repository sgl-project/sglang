"""MXFP4 knowledge that only SAIL needs.

``layers/quantization/mxfp4.py`` describes the checkpoint format and is shared
with the NVIDIA backends. The pieces that depend on SAIL's DeepGEMM build live
here instead: the dense FP4xFF4 linear method, the W4A16 mode guards and the
E8M0 scale preprocessing. The shared module imports them on the SAIL path only,
so neither the vendor entrypoint nor the platform guards have to appear in a
file every platform loads.

The W4A16 guards are shared with ``arg_groups/platform_hook``: the hook checks
the argument combination before the runtime flags exist, while
``Mxfp4MoEMethod`` reads both opt-ins and applies that same check plus the
hardware requirements, because the quant method can also be built on its own.
"""

from typing import List, Optional, Tuple

import torch
from torch.nn.parameter import Parameter

from sglang.srt.environ import envs
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.moe.utils import get_moe_a2a_backend, get_moe_runner_backend
from sglang.srt.layers.parameter import GroupQuantScaleParameter, ModelWeightParameter
from sglang.srt.layers.quantization.base_config import LinearMethodBase
from sglang.srt.runtime_context import get_exec
from sglang.srt.utils import get_device_sm, is_sail

_is_sail = is_sail()


def make_mixed_mxfp4_config(config_cls, config, serialized):
    """Keep SAIL's mixed checkpoint policy out of the shared format parser."""
    return config_cls(
        ignored_layers=config_cls.get_from_keys_or(
            config, ["ignore", "ignored_layers", "modules_to_not_convert"], None
        ),
        is_checkpoint_mxfp4_serialized=serialized,
        fp8_channelwise_layers=config_cls.get_from_keys_or(
            config, ["fp8_channelwise_layers"], None
        ),
        packed_modules_mapping=config_cls.get_from_keys_or(
            config, ["packed_modules_mapping"], None
        ),
    )


def resolve_mixed_mxfp4_method(config, layer, prefix):
    """Select SAIL's BF16, FP8 and MXFP4 methods without changing other platforms."""
    from sglang.srt.layers.linear import LinearBase
    from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
    from sglang.srt.layers.quantization.compressed_tensors.utils import (
        should_ignore_layer,
    )
    from sglang.srt.layers.quantization.mxfp4 import (
        Mxfp4DynamicQuantMoEMethod,
        Mxfp4MoEMethod,
    )
    from sglang.srt.layers.quantization.unquant import (
        UnquantizedFusedMoEMethod,
        UnquantizedLinearMethod,
    )
    from sglang.srt.layers.quantization.utils import is_layer_skipped

    if not isinstance(layer, (LinearBase, FusedMoE)):
        return None
    if config.fp8_channelwise_layers and is_layer_skipped(
        prefix=prefix,
        ignored_layers=config.fp8_channelwise_layers,
        fused_mapping=config.packed_modules_mapping,
    ):
        from sglang.srt.layers.quantization.w8a8_fp8 import W8A8Fp8Config

        return W8A8Fp8Config(is_checkpoint_fp8_serialized=True).get_quant_method(
            layer, prefix
        )
    if isinstance(layer, LinearBase):
        if config.ignored_layers and is_layer_skipped(
            prefix=prefix,
            ignored_layers=config.ignored_layers,
            fused_mapping=config.packed_modules_mapping,
        ):
            return UnquantizedLinearMethod()
        if config.is_checkpoint_mxfp4_serialized:
            return Mxfp4LinearMethod(prefix=prefix)
        raise NotImplementedError
    if config.ignored_layers and should_ignore_layer(
        prefix,
        ignore=config.ignored_layers,
        fused_mapping=config.packed_modules_mapping,
    ):
        return UnquantizedFusedMoEMethod()
    if config.is_checkpoint_mxfp4_serialized:
        return Mxfp4MoEMethod(prefix=prefix)
    return Mxfp4DynamicQuantMoEMethod()


def apply_weight_name_mapper(config, hf_to_sglang_mapper):
    """Match mixed-precision lists to runtime module names before allocation."""
    if config.ignored_layers:
        config.ignored_layers = hf_to_sglang_mapper.apply_list(config.ignored_layers)
    if config.fp8_channelwise_layers:
        config.fp8_channelwise_layers = hf_to_sglang_mapper.apply_list(
            config.fp8_channelwise_layers
        )


def shared_experts_fusion_disable_reason(text_config, quant_config):
    """Prevent fused slots from mixing SAIL checkpoint precisions."""
    if quant_config is None or quant_config.get_name() != "mxfp4":
        return None
    from sglang.srt.layers.quantization.utils import is_layer_skipped

    def precision(prefix):
        if is_layer_skipped(
            prefix,
            quant_config.fp8_channelwise_layers or [],
            quant_config.packed_modules_mapping,
        ):
            return "fp8"
        if is_layer_skipped(
            prefix,
            quant_config.ignored_layers or [],
            quant_config.packed_modules_mapping,
        ):
            return "unquantized"
        return "mxfp4"

    first_sparse_layer = getattr(text_config, "first_k_dense_replace", 0)
    for layer_id in range(first_sparse_layer, text_config.num_hidden_layers):
        moe_prefix = f"model.layers.{layer_id}.mlp"
        routed_precision = precision(f"{moe_prefix}.experts")
        if any(
            precision(f"{moe_prefix}.shared_experts.{projection}") != routed_precision
            for projection in ("gate_up_proj", "down_proj")
        ):
            return (
                "SAIL MXFP4 shared and routed experts use different precisions; "
                "shared experts must remain standalone."
            )
    return None


def preprocess_sail_mxfp4_scales(scales: torch.Tensor) -> torch.Tensor:
    from deep_gemm import preprocess_mxfp4_scales

    return preprocess_mxfp4_scales(scales)


def mega_moe_precision() -> str:
    """Select SAIL MegaMoE precision using the framework's internal labels."""
    w4a8 = envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A8.get()
    w4a16 = (
        envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16.get()
        or envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16_MMA.get()
    )
    if w4a8 and w4a16:
        raise ValueError("SAIL MegaMoE W4A8 and W4A16 are mutually exclusive.")
    return "fp8xmxfp4" if w4a8 else "bf16xmxfp4" if w4a16 else "mxf4xmxf4"


def mixed_fp4_scale_kwargs(method) -> dict:
    """Keep raw E8M0 bytes for mixed MegaMoE checkpoints only."""
    if method.is_fp4_expert and get_moe_a2a_backend().is_megamoe():
        return {"fp4_scale_dtype": torch.uint8}
    return {}


def configure_moe_method(method) -> None:
    """MegaMoE owns precision selection instead of the ordinary W4A16 runner."""
    if method.use_mega_moe:
        method._mega_moe_mma_type = mega_moe_precision()
        method.use_deepgemm_mxfp4_w4a16_valu = False
        method.use_deepgemm_mxfp4_w4a16_mma = False
    else:
        (
            method.use_deepgemm_mxfp4_w4a16_valu,
            method.use_deepgemm_mxfp4_w4a16_mma,
        ) = resolved_w4a16_modes()


def prepare_moe_layer(method, layer) -> None:
    if method.use_mega_moe:
        layer._mega_moe_mma_type = method._mega_moe_mma_type


def process_mixed_mega_moe_weights(method, layer) -> bool:
    """Claim packed FP4 experts before the shared FP8 post-load processors."""
    if not (method.is_fp4_expert and get_moe_a2a_backend().is_megamoe()):
        return False
    if method.dequant_fp4_to_fp8:
        raise ValueError(
            "SAIL mixed FP8/MXFP4 MegaMoE requires packed FP4 experts; "
            "unset SGLANG_DSV4_FP4_DEQUANT."
        )
    process_mega_moe_weights(
        layer,
        mma_type=mega_moe_precision(),
        with_bias=method.with_bias,
        scale_names=("w13_weight_scale_inv", "w2_weight_scale_inv"),
    )
    return True


def process_moe_weights(method, layer) -> bool:
    if not method.use_mega_moe:
        return False
    process_mega_moe_weights(
        layer, mma_type=method._mega_moe_mma_type, with_bias=method.with_bias
    )
    return True


def validate_mega_moe_eplb(mma_type: str, enable_eplb: bool) -> None:
    if mma_type == "fp8xmxfp4" and enable_eplb:
        raise ValueError(
            "SAIL W4A8 MegaMoE does not support --enable-eplb: inverse scales "
            "are bank-local and cannot follow mixed-source expert migration."
        )


def _raw_mxfp4_scales(scales: torch.Tensor) -> torch.Tensor:
    """Normalize raw E8M0 bytes or FP32 multipliers from mixed FP8 checkpoints."""
    if scales.dtype == torch.uint8:
        return scales.contiguous()
    if scales.dtype == getattr(torch, "float8_e8m0fnu", None):
        return scales.view(torch.uint8).contiguous()
    if scales.dtype != torch.float32:
        raise ValueError("SAIL MegaMoE requires raw E8M0 or FP32 MXFP4 scales.")
    exponents = scales.contiguous().view(torch.int32).bitwise_right_shift(23)
    restored = torch.ldexp(torch.ones_like(scales), exponents - 127)
    if not torch.equal(scales, restored) or not bool((exponents < 255).all()):
        raise ValueError("SAIL MegaMoE MXFP4 scales must be finite E8M0 powers of two.")
    return exponents.to(torch.uint8)


def process_mega_moe_weights(
    layer,
    *,
    mma_type: str,
    with_bias: bool,
    scale_names: Tuple[str, str] = ("w13_weight_scale", "w2_weight_scale"),
) -> None:
    """Build SAIL MegaMoE weights before regular scale preprocessing."""
    if mma_type == "fp8xmxfp4":
        validate_mega_moe_eplb(mma_type, get_exec().moe.enable_eplb)
    if getattr(layer, "_mega_moe_weights_built", False):
        return
    if with_bias:
        raise ValueError("SAIL MegaMoE does not support expert bias")
    import deep_gemm

    transform = getattr(
        deep_gemm,
        {
            "mxf4xmxf4": "transform_weights_for_mega_moe",
            "fp8xmxfp4": "transform_weights_for_w4a8_mega_moe",
            "bf16xmxfp4": "transform_weights_for_w4a16_mega_moe",
        }[mma_type],
    )
    w13_scale, w2_scale = (getattr(layer, name) for name in scale_names)
    l1_pair, l2_pair = transform(
        (layer.w13_weight.data.view(torch.uint8), _raw_mxfp4_scales(w13_scale.data)),
        (layer.w2_weight.data.view(torch.uint8), _raw_mxfp4_scales(w2_scale.data)),
    )
    layer.mega_l1_weights = l1_pair
    layer.mega_l2_weights = l2_pair
    layer.w13_weight.data = l1_pair[0]
    w13_scale.data = l1_pair[1]
    layer.w2_weight.data = l2_pair[0]
    w2_scale.data = l2_pair[1]
    layer._mega_moe_mma_type = mma_type
    layer._mega_moe_weights_localized = True
    layer._mega_moe_weights_built = True
    layer._mxfp4_backend = "deep_gemm"
    torch.cuda.empty_cache()


def _uses_deepgemm(backend) -> bool:
    """Accept either the resolved enum or the raw server argument."""
    if isinstance(backend, str):
        return backend == "deep_gemm"
    return backend is not None and backend.is_deep_gemm()


def _is_none_or_deepep(backend) -> bool:
    if isinstance(backend, str):
        return backend in ("none", "deepep")
    return backend is None or backend.is_none() or backend.is_deepep()


def validate_w4a16_modes(
    valu_enabled: bool,
    mma_enabled: bool,
    *,
    runner_backend=None,
    a2a_backend=None,
    check_hardware: bool = True,
) -> None:
    """Reject the W4A16 mode combinations SAIL cannot serve.

    ``runner_backend`` and ``a2a_backend`` default to the resolved flags. The
    argument hook passes the values it is still resolving, which the flags do
    not carry yet, together with ``check_hardware=False``: probing the device and
    the DeepGEMM build while the arguments are being parsed would fail before
    the hook could report the combination, so that half of the check stays with
    ``Mxfp4MoEMethod``.
    """
    # Resolve explicit backends during parsing; do not read flags without W4A16.
    if not (valu_enabled or mma_enabled):
        return
    backend = get_moe_a2a_backend() if a2a_backend is None else a2a_backend
    if backend == "megamoe" or (
        backend is not None and not isinstance(backend, str) and backend.is_megamoe()
    ):
        mega_moe_precision()
        return
    if valu_enabled and mma_enabled:
        raise ValueError("SAIL MXFP4 W4A16 VALU and MMA modes are mutually exclusive.")
    if check_hardware and mma_enabled and get_device_sm() < 89:
        raise ValueError("SAIL MXFP4 W4A16 MMA requires SM89+.")
    if not _uses_deepgemm(
        get_moe_runner_backend() if runner_backend is None else runner_backend
    ):
        raise ValueError("SAIL MXFP4 W4A16 requires --moe-runner-backend deep_gemm.")
    if not _is_none_or_deepep(
        get_moe_a2a_backend() if a2a_backend is None else a2a_backend
    ):
        raise ValueError(
            "SAIL MXFP4 W4A16 only supports --moe-a2a-backend none or deepep."
        )
    if check_hardware and not deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM:
        raise RuntimeError(
            "SAIL MXFP4 W4A16 requires an available DeepGEMM; check the "
            "dependencies and SGLANG_ENABLE_JIT_DEEPGEMM."
        )


def resolved_w4a16_modes() -> Tuple[bool, bool]:
    """Read both W4A16 opt-ins and reject what SAIL cannot serve."""
    valu_enabled = envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16.get()
    mma_enabled = envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16_MMA.get()
    validate_w4a16_modes(valu_enabled, mma_enabled)
    return valu_enabled, mma_enabled


def deepgemm_moe_runner_backend_enabled() -> bool:
    """Only select SAIL FP4xFP4; the NVIDIA W4A8 backend is left unchanged."""
    moe_runner_backend = get_moe_runner_backend()
    sm_supported = get_device_sm() >= 89
    if moe_runner_backend.is_deep_gemm():
        if not (sm_supported and deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM):
            raise RuntimeError(
                "SAIL MXFP4 MoE requires SM89+ and an available DeepGEMM."
            )
        return True
    if not (moe_runner_backend.is_auto() and sm_supported):
        return False

    # Which layers the DeepGEMM engines take -- the DeepEP-family rule and the
    # opt-in one -- is their own knowledge. Imported here rather than at module
    # scope so the argument hook, which imports this module to validate the
    # W4A16 flags, stays off the engine path.
    from sglang.srt.hardware_backend.sail.moe.deepgemm_moe import (
        deepgemm_moe_selected_for_a2a,
        deepgemm_moe_selected_for_auto,
    )

    return deepgemm_moe_selected_for_a2a() or deepgemm_moe_selected_for_auto()


class Mxfp4LinearMethod(LinearMethodBase):
    def __init__(
        self,
        prefix: str,
    ):
        if not (
            _is_sail and get_device_sm() >= 89 and deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
        ):
            raise RuntimeError(
                "SAIL MXFP4 dense requires SM89+ and an available DeepGEMM."
            )
        self.prefix = prefix

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        weight_loader = extra_weight_attrs.get("weight_loader")
        self.logical_widths = output_partition_sizes
        weight_dtype = torch.uint8
        scale_dtype = torch.uint8
        mxfp4_block = 32
        extra_weight_attrs.update({"quant_method": "group"})

        if input_size_per_partition % mxfp4_block != 0:
            raise ValueError(
                f"Weight input_size_per_partition = {input_size_per_partition} is not divisible by {mxfp4_block}."
            )

        weight = ModelWeightParameter(
            data=torch.empty(
                sum(output_partition_sizes),
                input_size_per_partition // 2,
                dtype=weight_dtype,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)

        weight_scale = GroupQuantScaleParameter(
            data=torch.empty(
                sum(output_partition_sizes),
                input_size_per_partition // mxfp4_block,
                dtype=scale_dtype,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight_scale", weight_scale)

    def process_weights_after_loading(self, layer):
        layer.weight = Parameter(layer.weight.t(), requires_grad=False)

        weight_scale = layer.weight_scale
        processed_scale = preprocess_sail_mxfp4_scales(weight_scale)
        layer.weight_scale = Parameter(processed_scale, requires_grad=False)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ):
        from sglang.kernels.ops.quantization.sail_mxfp4 import downcast_to_mxfp4
        from sglang.srt.hardware_backend.sail.deep_gemm.sail_fused_deepgemm_ops import (
            gemm_nt_f4f4bf16,
        )

        output_shape = (*x.shape[:-1], layer.weight.shape[1])
        x_flat = x.reshape(-1, x.shape[-1])
        if x_flat.shape[0] == 0:
            return torch.empty(output_shape, dtype=x.dtype, device=x.device)
        if bias is not None:
            bias = bias.to(torch.float32)
        x_q, x_scale = downcast_to_mxfp4(x_flat, axis=1)
        out = torch.empty(
            (x_q.shape[0], layer.weight.shape[1]),
            dtype=torch.bfloat16,
            device=x_q.device,
        )
        gemm_nt_f4f4bf16(x_q, x_scale, layer.weight.t(), layer.weight_scale, bias, out)
        return out.to(x.dtype).reshape(output_shape)
