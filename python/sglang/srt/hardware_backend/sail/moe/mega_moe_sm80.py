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

    if getattr(layer, "_mega_moe_weights_built", False):
        return
    if get_model().load_format != "dummy" and not getattr(
        layer.w13_weight, "_sm80_int8_checkpoint_validated", False
    ):
        validator = getattr(layer.w13_weight, "weight_loader", None)
        if not isinstance(validator, ExpertCheckpointValidator):
            raise ValueError(
                "PPU SM80 INT8 MegaMoE requires a loader that validates checkpoint "
                "expert weights and channel scales before packing."
            )
        validator.finish()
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


def requires_separate_shared_experts(quant_config) -> bool:
    return (
        quant_config is not None
        and selected()
        and quant_config.get_name() == "w8a8_int8"
    )


def remap_exclusions(quant_config, mapper):
    if quant_config.ignore and selected():
        quant_config.ignore = list(
            dict.fromkeys(mapper.apply_list(quant_config.ignore))
        )


def remap_nextn_exclusions(model, config, quant_config):
    """GLM NextN renames only the draft block. Keep the target's ignore list intact."""
    import copy

    if not requires_separate_shared_experts(quant_config):
        return quant_config
    n = config.num_hidden_layers
    prefix = f"model.layers.{0 if n == 1 else n}"
    draft = copy.copy(quant_config)
    draft.ignore = [
        model._map_mtp_ckpt_name(name, prefix)
        if name.startswith(prefix + ".")
        else name
        for name in quant_config.ignore
    ]
    return draft


class ExpertCheckpointValidator:
    """Validate raw shards at the quantization boundary, before slicing or casting.

    The existing FusedMoE loader fans a logical expert out to all its local
    destinations, including EPLB replicas. Record a shard only after it returns.
    """

    def __init__(self, layer, loader, hidden, intermediate):
        self.layer = layer
        self.loader = loader
        self.gate_shape = (intermediate, hidden)
        self.loaded = set()

    def __call__(self, param, loaded_weight, weight_name, shard_id, expert_id):
        layer = self.layer
        restore_weights_before_loading(layer)
        if expert_id is None:
            # Reuse the same validation for stacked, unsharded checkpoints.
            for idx, tensor in enumerate(loaded_weight):
                self(param, tensor, weight_name, shard_id, idx)
            return
        down = shard_id == "w2"
        is_scale = param is layer.w2_weight_scale or param is layer.w13_weight_scale
        if shard_id not in ("w1", "w2", "w3") or down != (
            param is layer.w2_weight or param is layer.w2_weight_scale
        ):
            raise ValueError(
                f"Invalid INT8 MegaMoE shard {shard_id} for {weight_name}."
            )
        tensor = validate_sm80_int8_expert_tensor(
            weight_name,
            loaded_weight,
            self.gate_shape[::-1] if down else self.gate_shape,
            is_scale=is_scale,
        )
        result = self.loader(
            param, tensor, weight_name, shard_id=shard_id, expert_id=expert_id
        )
        self.loaded.add((expert_id, shard_id, is_scale))
        return result

    def finish(self, logical_count: int | None = None):
        """Called by post-load processing after all loader futures have succeeded."""
        from sglang.srt.runtime_context import get_exec, get_spec

        layer = self.layer
        count = layer.num_global_routed_experts
        if logical_count is not None:
            count = logical_count
        elif layer.is_draft:
            # GLM allocates unused replica slots. V4 DSpark uses its own stage
            # expert count, with the same replica-free layout as V4 NextN.
            if get_spec().speculative_algorithm != "DSPARK":
                count -= get_exec().moe.ep_num_redundant_experts
        elif layer.uses_expert_location:
            from sglang.srt.eplb.expert_location import (
                get_global_expert_location_metadata,
            )

            metadata = get_global_expert_location_metadata()
            if metadata is not None:
                count = metadata.num_logical_experts
        for expert in range(count):
            # All four W8A8 parameters use the same local EP layout.
            if (
                next(layer._weight_loader_expert_ids(layer.w13_weight, expert), None)
                is None
            ):
                continue
            for shard in ("w1", "w3", "w2"):
                for scale in (False, True):
                    if (expert, shard, scale) not in self.loaded:
                        kind = "channel scale" if scale else "weight"
                        raise ValueError(
                            f"PPU SM80 INT8 MegaMoE checkpoint is missing expert shards "
                            f"for layer {layer.layer_id}, expert {expert}, {shard} {kind}."
                        )
        self.loaded.clear()
        layer.w13_weight._sm80_int8_checkpoint_validated = True


def checkpoint_validator(model, params_dict):
    """Scope async shard accounting to one DeepSeek load, including retries."""
    if not requires_separate_shared_experts(model.quant_config):
        return None
    loaders = []
    for name, param in params_dict.items():
        if name.endswith(".experts.w13_weight"):
            loader = getattr(param, "weight_loader", None)
            if isinstance(loader, ExpertCheckpointValidator):
                restore_weights_before_loading(loader.layer)
                loader.loaded.clear()
                param._sm80_int8_checkpoint_validated = False
                loaders.append(loader)

    def finish():
        for loader in loaders:
            # DeepSeek NextN allocates no redundant slots, even when the
            # target uses EPLB. Count logical experts from this checkpoint.
            loader.finish(model.config.n_routed_experts)

    return finish


def defer_expert_layout() -> bool:
    """All SAIL SM80 runners need the resolved INT8 layout, including ordinary MoE."""
    from sglang.srt.runtime_context import get_platform

    return get_platform().device_sm == 80


def fp4_expert_override(
    quantization: str | None, expert_dtype: str | None
) -> bool | None:
    """Skip the FP4 checkpoint probe when the resolved expert layout is INT8."""
    if quantization == "w8a8_int8" or str(expert_dtype).lower() == "int8":
        return False
    return None
