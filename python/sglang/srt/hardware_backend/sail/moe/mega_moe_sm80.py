# SPDX-License-Identifier: Apache-2.0
"""SAIL SM80 INT8 MegaMoE weight packing and checkpoint loading contracts."""

from __future__ import annotations

import torch

SM80_INT8_MMA_TYPE = "int8xint8"


def selected() -> bool:
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend
    from sglang.srt.runtime_context import get_platform

    platform = get_platform()
    return (
        platform.is_sail
        and platform.device_sm == 80
        and get_moe_a2a_backend().is_megamoe()
    )


def require_sm80_int8_mega_moe_apis() -> None:
    from sglang.srt.hardware_backend.sail.moe.mega_moe import require_precision_apis

    require_precision_apis(SM80_INT8_MMA_TYPE)


def build_sm80_mega_moe_experts_weights(experts) -> None:
    if getattr(experts, "_mega_moe_weights_built", False):
        return
    from deep_gemm import transform_weights_for_mega_moe

    l1, l2 = transform_weights_for_mega_moe(
        (experts.w13_weight.data, experts.w13_weight_scale.data.squeeze(-1)),
        (experts.w2_weight.data, experts.w2_weight_scale.data.squeeze(-1)),
    )
    experts.w13_weight.data, experts.w13_weight_scale.data = l1
    experts.w2_weight.data, experts.w2_weight_scale.data = l2
    experts._weight_export_error = (
        "PPU SM80 INT8 MegaMoE uses packed expert weights that cannot be exported."
    )
    experts._derived_weight_cache_error = (
        "Online weight updates are not supported with packed PPU SM80 INT8 "
        "MegaMoE expert weights."
    )
    experts._mega_moe_mma_type = SM80_INT8_MMA_TYPE
    experts._mega_moe_weights_built = True


def process_weights_after_loading(layer) -> None:
    from sglang.srt.runtime_context import get_model

    if get_model().load_format != "dummy" and not getattr(
        layer.w13_weight, "_sm80_int8_checkpoint_validated", False
    ):
        raise ValueError(
            "PPU SM80 INT8 MegaMoE requires a loader that validates checkpoint "
            "expert weights and channel scales before packing."
        )
    build_sm80_mega_moe_experts_weights(layer)


def restore_weights_before_loading(layer) -> None:
    if getattr(layer, "_mega_moe_weights_built", False):
        raise RuntimeError("In-place reload is not supported for packed INT8 MegaMoE.")


def validate_sm80_int8_expert_tensor(
    name: str, tensor: torch.Tensor, weight_shape: tuple[int, int], *, is_scale: bool
) -> torch.Tensor:
    """Validate raw checkpoint tensors before fused-loader conversion or slicing."""
    if is_scale:
        channels = weight_shape[0]
        if tensor.is_floating_point():
            if tensor.shape == (channels,):
                return tensor.unsqueeze(-1)
            if tensor.shape == (channels, 1):
                return tensor
        expected = f"a floating-point channel scale of shape ({channels}, 1)"
    else:
        if tensor.dtype == torch.int8 and tensor.shape == weight_shape:
            return tensor
        expected = f"an INT8 weight of shape {weight_shape}"
    raise ValueError(
        f"PPU SM80 INT8 MegaMoE expected {name} to be {expected}, "
        f"got {tensor.dtype} with shape {tuple(tensor.shape)}."
    )


def can_fuse_shared_expert_at(quant_config, prefix: str) -> bool:
    from sglang.srt.layers.quantization.compressed_tensors.utils import (
        should_ignore_layer,
    )

    return not should_ignore_layer(prefix, ignore=quant_config.ignore) and not any(
        should_ignore_layer(f"{prefix}.{projection}", ignore=quant_config.ignore)
        for projection in ("gate_proj", "up_proj", "gate_up_proj", "down_proj")
    )


def shared_experts_fusion_disable_reason(hf_config, quant_config):
    from sglang.srt.layers.quantization.w8a8_int8 import W8A8Int8Config

    if isinstance(quant_config, W8A8Int8Config) and any(
        not can_fuse_shared_expert_at(
            quant_config, f"model.layers.{layer_id}.mlp.shared_experts"
        )
        for layer_id in range(
            hf_config.num_hidden_layers
            + (getattr(hf_config, "num_nextn_predict_layers", None) or 0)
        )
    ):
        return "W8A8 INT8 cannot fuse shared experts excluded from quantization."
    return None


class ExpertCheckpointValidator:
    """Track raw expert weight/scale shards and check completeness after async loading."""

    def __init__(self, model, params_dict):
        self.model = model
        self.params_dict = params_dict
        self.shards = {
            name: set()
            for name in params_dict
            if name.endswith(
                (
                    ".experts.w13_weight",
                    ".experts.w2_weight",
                    ".experts.w13_weight_scale",
                    ".experts.w2_weight_scale",
                )
            )
        }

    def validate(self, resolved_name, name, tensor, expert_id, shard_id):
        if resolved_name not in self.shards:
            return tensor
        shape = (self.model.config.moe_intermediate_size, self.model.config.hidden_size)
        if shard_id == "w2":
            shape = shape[::-1]
        tensor = validate_sm80_int8_expert_tensor(
            name, tensor, shape, is_scale=resolved_name.endswith("_scale")
        )
        self.shards[resolved_name].add((expert_id, shard_id))
        return tensor

    def finish(self):
        count = self.model.config.n_routed_experts + self.model.num_fused_shared_experts
        for name, shards in self.shards.items():
            expected = count * (2 if ".experts.w13_" in name else 1)
            if len(shards) != expected:
                raise ValueError(
                    f"PPU SM80 INT8 MegaMoE checkpoint is missing expert shards "
                    f"for {name}: loaded {len(shards)} of {expected}."
                )
        for name in self.shards:
            if name.endswith(".experts.w13_weight"):
                self.params_dict[name]._sm80_int8_checkpoint_validated = True


def checkpoint_validator(model, params_dict):
    from sglang.srt.layers.quantization.w8a8_int8 import W8A8Int8Config

    if selected() and isinstance(model.quant_config, W8A8Int8Config):
        return ExpertCheckpointValidator(model, params_dict)
    return None


def defer_expert_layout() -> bool:
    """SM80 decides INT8 versus FP4 after quantization and load-format resolution."""
    from sglang.srt.utils import get_device_sm

    return get_device_sm() == 80


def finalize_expert_layout(model_config, quantization_config, routed_quant_method):
    from sglang.srt.configs.model_config import is_deepseek_v4

    if (
        is_deepseek_v4(model_config.hf_config)
        and routed_quant_method is None
        and defer_expert_layout()
    ):
        infer_expert_layout(model_config, quantization_config)


def infer_expert_layout(model_config, quantization_config):
    import logging

    from sglang.srt.environ import envs

    int8_experts = (
        model_config.quantization == "w8a8_int8"
        or str(quantization_config.get("expert_dtype", "")).lower() == "int8"
    )
    model_config.is_fp4_experts = (
        False if int8_experts else envs.SGLANG_DSV4_FP4_EXPERTS.get()
    )
    if not int8_experts and (
        not envs.SGLANG_DSV4_FP4_EXPERTS.is_set()
        or envs.SGLANG_DSV4_FP4_DEQUANT.is_set()
    ):
        from sglang.srt.configs.deepseek_v4 import try_detect_fp4_experts

        detected = try_detect_fp4_experts(model_config.model_path)
        if detected is not None:
            model_config.is_fp4_experts = detected
            logging.getLogger(__name__).info(
                "Auto-detected DSV4 routed-expert layout: is_fp4_experts=%s", detected
            )
    if envs.SGLANG_DSV4_FP4_DEQUANT.get():
        envs.SGLANG_DSV4_FP4_DEQUANT.set(model_config.is_fp4_experts is not None)
