"""Chunked pointwise projections with checkpoint-declared input normalization."""

from collections.abc import Iterator

import torch
import torch.nn.functional as F
from sglang_activation_monitor_core.schemas import RMSNormalization

TORCH_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}

_CHUNK_ROWS = 1024


def rms_normalize(
    value: torch.Tensor,
    *,
    normalization: RMSNormalization,
    norm_weight: torch.Tensor | None,
) -> torch.Tensor:
    """Round to the input dtype, normalize in FP32, round back to the input dtype,
    then cast to the output dtype."""
    value = value.to(TORCH_DTYPES[normalization.input_dtype])
    value = F.rms_norm(
        value.float(),
        (value.shape[-1],),
        norm_weight,
        normalization.epsilon,
    ).to(value.dtype)
    return value.to(TORCH_DTYPES[normalization.output_dtype])


def projected_chunks(
    hidden: torch.Tensor,
    feature_weight: torch.Tensor,
    feature_bias: torch.Tensor,
    *,
    compute_dtype: torch.dtype,
    normalization: RMSNormalization | None,
    norm_weight: torch.Tensor | None,
) -> Iterator[tuple[slice, torch.Tensor]]:
    """Bound normalization and noncontiguous flattening to one chunk."""
    for start in range(0, hidden.shape[0], _CHUNK_ROWS):
        rows = slice(start, min(start + _CHUNK_ROWS, hidden.shape[0]))
        value = hidden[rows].flatten(1)
        if normalization is not None:
            value = rms_normalize(
                value, normalization=normalization, norm_weight=norm_weight
            )
        yield rows, F.linear(value.to(compute_dtype), feature_weight, feature_bias)
