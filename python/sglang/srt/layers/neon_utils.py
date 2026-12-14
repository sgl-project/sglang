# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Weight packing for AArch64 BF16 MoE."""

import torch

from sglang.srt.utils.device import cpu_has_neon_support

_WEIGHT_BLOCK_BYTES = 32 << 20


def cpu_prepack_moe_weight(weight: torch.Tensor, isa: str) -> torch.Tensor:
    output = torch.empty_like(weight)
    torch.ops.sgl_kernel.prepack_moe_weight(weight, output, isa)
    return output


def _weight_blocks(layer):
    w13, w2 = layer.w13_weight, layer.w2_weight
    # W13 is the larger projection. Always fit at least one complete expert.
    capacity = max(w13[0].numel(), _WEIGHT_BLOCK_BYTES // w13.element_size())
    for weight in (w13, w2):
        experts_per_block = capacity // weight[0].numel()
        yield from weight.split(experts_per_block)


def _neon_moe_activation(config):
    if (
        not config.is_gated
        or config.no_combine
        or config.swiglu_limit is not None
        or config.gemm1_beta is not None
        or config.routed_scaling_factor not in (None, 1.0)
        or (config.apply_router_weight_on_input and config.top_k != 1)
    ):
        return None
    if config.gemm1_alpha is not None or config.gemm1_clamp_limit is not None:
        if (
            config.activation == "silu"
            and config.gate_up_interleaved
            and config.gemm1_alpha == 1.702
            and config.gemm1_clamp_limit == 7.0
        ):
            return "swigluoai"
        return None
    if config.activation in ("silu", "gelu", "gelu_tanh"):
        return config.activation
    return None


@torch.no_grad()
def prepare_neon_moe(layer):
    """Pack supported weights in place and return the kernel activation."""
    weights = (layer.w13_weight, layer.w2_weight)
    w13, w2 = weights
    activation = _neon_moe_activation(layer.moe_runner_config)
    if (
        activation is None
        or any(w.device.type != "cpu" or w.dtype != torch.bfloat16 for w in weights)
        or not all(w.is_contiguous() for w in weights)
        or any(w.numel() >= 2**31 for w in weights)
        or not all(w2.shape)
        or w13.shape != (w2.shape[0], 2 * w2.shape[2], w2.shape[1])
        or w2.shape[1] % 32
        or w2.shape[2] % 32
    ):
        return None
    if not cpu_has_neon_support():
        return None

    for name in ("w13_weight_bias", "w2_weight_bias"):
        bias = getattr(layer, name, None)
        if bias is not None:
            layer.register_buffer(
                "_neon_" + name, bias.to(torch.bfloat16).contiguous(), persistent=False
            )
    blocks = list(_weight_blocks(layer))
    for index, block in enumerate(blocks):
        try:
            block.copy_(cpu_prepack_moe_weight(block, "neon"))
        except Exception:
            _restore_weight_blocks(blocks[:index])
            raise
    layer.neon_moe_activation = activation
    layer.use_arm_neon_backend = True
    return activation


def _restore_weight_blocks(blocks):
    if not blocks:
        return
    scratch = blocks[0].new_empty(max(block.numel() for block in blocks))
    for block in blocks:
        experts, rows, cols = block.shape
        # NEON groups 8 rows for each group of 4 columns. Undo that permutation.
        tiles = block.view(experts, rows // 8, cols // 4, 8, 4)
        canonical = scratch[: block.numel()].view_as(block)
        canonical.view(experts, rows // 8, 8, cols // 4, 4).copy_(tiles.transpose(2, 3))
        block.copy_(canonical)


@torch.no_grad()
def restore_neon_moe_weights(layer):
    """Restore checkpoint layout before full or partial expert weight updates."""
    _restore_weight_blocks(list(_weight_blocks(layer)))
    layer.use_arm_neon_backend = False
    layer.neon_moe_activation = None
