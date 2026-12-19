"""DSpark fixed-width verify inputs for the plain virtual-slot path."""

import torch

from sglang.srt.hardware_backend.npu.dsv4.fused_ops import get_dsv41_fused_op
from sglang.srt.runtime_context import get_context, process_model_config


def try_uniform_verify_window(
    indices: torch.Tensor,
    table: torch.Tensor,
    prefixes: torch.Tensor,
    bonus: torch.Tensor | None,
    positions: torch.Tensor | None,
    anchors: torch.Tensor,
    batch: int,
    width: int,
) -> torch.Tensor | None:
    """Return None before any writes when this is not the DSpark layout."""
    if (
        not batch
        or not 1 <= width <= 64
        or bonus is None
        or positions is None
        or positions.shape != (batch, width)
        or anchors.ndim != 2
        or anchors.shape[0] != batch
        or not anchors.shape[1]
        or table.ndim != 2
        or not table.numel()
        or table.dtype != torch.int32
        or positions.dtype != torch.int64
        or anchors.dtype != torch.int64
        or not positions.is_contiguous()
        or not anchors.is_contiguous()
        or torch.compiler.is_compiling()
    ):
        return None
    for vector in (indices, prefixes, bonus):
        if vector.shape != (batch,) or vector.dtype not in (torch.int32, torch.int64):
            return None
    if any(
        tensor.device != table.device
        for tensor in (indices, prefixes, bonus, positions, anchors)
    ):
        return None
    if not get_context().is_config_namespace_published("model"):
        return None
    config = getattr(process_model_config(), "hf_config", None)
    if getattr(config, "model_type", None) != "deepseek_v41":
        return None
    build = get_dsv41_fused_op(
        table.device.type, "speculative", "build_uniform_verify_window"
    )
    if build is None:
        return None
    return build(
        indices, table, prefixes, bonus, positions_out=positions, anchor_out=anchors
    )
