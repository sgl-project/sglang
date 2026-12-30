"""Pointwise MLP math with caller-owned output storage."""

import torch
import torch.nn.functional as F
from sglang_activation_monitor_core.projection import projected_chunks


def mlp_scores_into(
    hidden: torch.Tensor,
    out: torch.Tensor,
    *,
    feature_weight: torch.Tensor,
    feature_bias: torch.Tensor,
    readout_weight: torch.Tensor,
    readout_bias: torch.Tensor,
    compute_dtype: torch.dtype,
    normalization,
    norm_weight: torch.Tensor | None,
) -> None:
    """Preserve checkpoint rounding and the native 1024-row scratch partition.

    Callers allocate FP32 output storage and place/cast weights before capture.
    This function writes only the active output rows and never changes hidden.
    """
    with torch.autocast(hidden.device.type, enabled=False):
        for rows, features in projected_chunks(
            hidden,
            feature_weight,
            feature_bias,
            compute_dtype=compute_dtype,
            normalization=normalization,
            norm_weight=norm_weight,
        ):
            torch.mm(F.gelu(features).float(), readout_weight.t(), out=out[rows])
            out[rows].add_(readout_bias)
