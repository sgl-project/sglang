# SPDX-License-Identifier: Apache-2.0
"""SAIL MegaMoE for FP8 checkpoints with MXFP4 routed experts."""

import torch

from sglang.srt.hardware_backend.sail.quantization.mxfp4 import (
    _raw_mxfp4_scales,
    mega_moe_precision,
    mixed_fp4_scale_kwargs,
    process_mega_moe_weights,
)
from sglang.srt.layers.quantization.fp8 import Fp8MoEMethod


def _wrap_scale_loader(layer, loader):
    def load(param, loaded_weight, weight_name, shard_id, expert_id):
        if expert_id is None:
            for index, shard in enumerate(loaded_weight):
                load(param, shard, weight_name, shard_id, index)
            return

        # Fused shared experts arrive as block FP8. Leave their original
        # scales intact until FusedMoE has requantized the weight to MXFP4.
        shared = layer.num_fused_shared_experts and any(
            i >= layer._num_local_routed
            for i in layer._weight_loader_expert_ids(param, expert_id)
        )
        if not shared:
            loaded_weight = _raw_mxfp4_scales(loaded_weight).view(param.dtype)
        return loader(param, loaded_weight, weight_name, shard_id, expert_id)

    return load


class SailFp8MoEMethod(Fp8MoEMethod):
    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        with_bias: bool = False,
        **extra_weight_attrs,
    ):
        if self.dequant_fp4_to_fp8:
            raise ValueError(
                "SAIL mixed FP8/MXFP4 MegaMoE requires packed FP4 experts; "
                "unset SGLANG_DSV4_FP4_DEQUANT."
            )
        super().create_weights(
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            with_bias=with_bias,
            **mixed_fp4_scale_kwargs(layer),
            **extra_weight_attrs,
        )
        if "weight_loader" in extra_weight_attrs:
            for scale in (layer.w13_weight_scale_inv, layer.w2_weight_scale_inv):
                scale.weight_loader = _wrap_scale_loader(layer, scale.weight_loader)

    def process_weights_after_loading_block_quant(self, layer: torch.nn.Module) -> None:
        process_mega_moe_weights(
            layer,
            mma_type=mega_moe_precision(),
            with_bias=self.with_bias,
            scale_names=("w13_weight_scale_inv", "w2_weight_scale_inv"),
        )
