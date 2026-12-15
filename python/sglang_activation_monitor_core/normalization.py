"""Checkpoint-declared input normalization shared by pointwise probe math."""

import torch
import torch.nn.functional as F
from sglang_activation_monitor_core.schemas import RMSNormalization


def rms_normalize(
    value: torch.Tensor,
    *,
    normalization: RMSNormalization,
    norm_weight: torch.Tensor | None,
) -> torch.Tensor:
    """Round to the input dtype, normalize in FP32, round back to the input dtype,
    then cast to the output dtype."""
    value = value.to(getattr(torch, normalization.input_dtype))
    value = F.rms_norm(
        value.float(),
        (value.shape[-1],),
        norm_weight,
        normalization.epsilon,
    ).to(value.dtype)
    return value.to(getattr(torch, normalization.output_dtype))
