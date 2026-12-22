"""SAIL channelwise FP8 MegaMoE quantization, layout, and runner contracts."""

from __future__ import annotations

from sglang.srt.layers.moe.utils import get_moe_runner_backend
from sglang.srt.runtime_context import get_exec, get_platform, process_model_config

CHANNELWISE_FP8_ARCHS = frozenset(
    {
        "Glm5NextForConditionalGeneration",
        "MiniMaxM3SparseForCausalLM",
        "MiniMaxM3SparseForConditionalGeneration",
    }
)
MINIMAX_ARCHS = CHANNELWISE_FP8_ARCHS - {"Glm5NextForConditionalGeneration"}


def check_shapes(hidden: int, intermediate: int) -> None:
    if min(hidden, intermediate) <= 0 or hidden % 256 or intermediate % 128:
        raise ValueError(
            "DeepGEMM MegaMoE (fp8xfp8) needs positive hidden_size divisible by "
            f"256 and moe_intermediate_size divisible by 128; got {hidden}, {intermediate}."
        )


def is_channelwise_fp8(weight_quant, input_quant) -> bool:
    return (
        weight_quant.strategy == "channel"
        and input_quant.strategy == "token"
        and input_quant.dynamic is True
    )


def validate_quantization(weight_quant, input_quant) -> None:
    if get_platform().device_sm != 89:
        raise ValueError("PPU FP8 MegaMoE requires SM89.")
    if not is_channelwise_fp8(weight_quant, input_quant):
        raise ValueError(
            "PPU FP8 MegaMoE requires channelwise weights and dynamic "
            "per-token activation quantization."
        )
    if process_model_config().hf_config.architectures[0] not in CHANNELWISE_FP8_ARCHS:
        raise ValueError(
            "PPU compressed-tensors FP8 MegaMoE supports only GLM-5.3-Flash "
            "and MiniMax M3 architectures with no ordinary-runner fallback."
        )
    offload = get_exec().offload
    if offload.cpu_offload_gb > 0 or offload.offload_group_size > 0:
        raise ValueError(
            "PPU FP8 MegaMoE does not support CPU or layer-group weight offloading; "
            "disable --cpu-offload-gb and --offload-group-size."
        )
    backend = get_moe_runner_backend()
    if not (backend.is_auto() or backend.is_deep_gemm()):
        raise ValueError(
            "PPU FP8 MegaMoE calls DeepGEMM directly; use "
            "--moe-runner-backend auto or deep_gemm."
        )
    from sglang.srt.hardware_backend.sail.moe.mega_moe import require_precision_apis

    require_precision_apis("fp8xfp8")


def configure_weights(layer, hidden_size, intermediate_size, extra_weight_attrs):
    if extra_weight_attrs.get("with_bias", False) or getattr(layer, "with_bias", False):
        raise ValueError("PPU FP8 MegaMoE does not support expert bias.")
    if layer.num_fused_shared_experts:
        raise ValueError("PPU FP8 MegaMoE requires separate shared experts.")
    if getattr(layer, "moe_tp_size", 1) != 1:
        raise ValueError("PPU FP8 MegaMoE requires unsharded expert matrices.")
    check_shapes(hidden_size, intermediate_size)
    layer._mega_moe_mma_type = "fp8xfp8"
    layer._derived_weight_cache_error = (
        "Online weight updates are not supported for PPU FP8 MegaMoE repacked "
        "experts. Restart the server with the new checkpoint."
    )
    layer._weight_export_error = (
        "Packed PPU FP8 MegaMoE expert weights cannot be exported."
    )


def prepare_weights(layer):
    if getattr(layer, "_mega_moe_weights_built", False):
        return
    from deep_gemm import transform_weights_for_fp8_mega_moe

    l1, l2 = transform_weights_for_fp8_mega_moe(
        (layer.w13_weight.data, layer.w13_weight_scale.data),
        (layer.w2_weight.data, layer.w2_weight_scale.data),
        quantization="channelwise",
    )
    # Keep Parameters backed by kernel storage so EPLB moves weights and scales together.
    layer.w13_weight.data, layer.w13_weight_scale.data = l1
    layer.w2_weight.data, layer.w2_weight_scale.data = l2
    layer.mega_l1_weights = (layer.w13_weight, layer.w13_weight_scale)
    layer.mega_l2_weights = (layer.w2_weight, layer.w2_weight_scale)
    layer._mega_moe_weights_built = True


def restore_weights_before_loading(layer):
    if getattr(layer, "_mega_moe_weights_built", False):
        raise RuntimeError("In-place reload is not supported for packed FP8 MegaMoE.")


def validate_runner(config):
    if (
        not config.is_gated
        or config.apply_router_weight_on_input
        or getattr(config, "no_combine", False)
        or (
            process_model_config().hf_config.architectures[0]
            == "Glm5NextForConditionalGeneration"
            and config.activation != "silu"
        )
    ):
        raise ValueError(
            "PPU FP8 MegaMoE requires gated experts and router weights applied "
            "at combine, not on input, with a supported activation."
        )
