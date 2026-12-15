"""Covariance probe projection and cumulative covariance readout math."""

import torch
import torch.nn.functional as F
from sglang_activation_monitor_core.normalization import rms_normalize

# Rows scored per block, the projections' partition;
# bounds the FP64 (rows, rank, rank) scratch whatever the caller's chunk size.
_BLOCK_ROWS = 1024


def covariance_features_into(
    hidden: torch.Tensor,
    out: torch.Tensor,
    *,
    weight: torch.Tensor,
    bias: torch.Tensor,
    compute_dtype: torch.dtype,
    normalization,
    norm_weight: torch.Tensor | None,
) -> None:
    """Project residual activations into [u, v] pairs in 1024-row chunks."""
    with torch.autocast(hidden.device.type, enabled=False):
        for start in range(0, hidden.shape[0], 1024):
            end = min(start + 1024, hidden.shape[0])
            value = hidden[start:end].flatten(1)
            if normalization is not None:
                value = rms_normalize(
                    value, normalization=normalization, norm_weight=norm_weight
                )
            out[start:end].copy_(F.linear(value.to(compute_dtype), weight, bias))


def covariance_scores(
    features: torch.Tensor,
    *,
    readout_weight: torch.Tensor,
    readout_bias: torch.Tensor,
    position: int = 0,
    sum_u: torch.Tensor | None = None,
    sum_v: torch.Tensor | None = None,
    sum_uv: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute cumulative centered cross-covariance scores and FP64 running sums.

    Each block's scan starts from the sums so far,
    so a running sum does not depend on the block or chunk boundaries.
    """
    rank = readout_weight.shape[1]
    count = features.shape[0]
    width = 2 * rank
    scores = features.new_empty((count, readout_weight.shape[0]), dtype=torch.float32)
    prefix_u = features.new_empty((count, rank), dtype=torch.float64)
    prefix_v = features.new_empty((count, rank), dtype=torch.float64)
    prefix_uv = features.new_empty((count, rank, rank), dtype=torch.float64)
    # One [sum_u | sum_v | sum_uv] row per token: one scan and one carry per block.
    block = features.new_empty(
        (min(count, _BLOCK_ROWS), width + rank * rank), dtype=torch.float64
    )
    carry = features.new_zeros(width + rank * rank, dtype=torch.float64)
    if sum_u is not None:
        carry[:rank] = sum_u
    if sum_v is not None:
        carry[rank:width] = sum_v
    if sum_uv is not None:
        carry[width:] = sum_uv.flatten()
    readout = readout_weight.float()
    bias = readout_bias.float()
    for start in range(0, count, _BLOCK_ROWS):
        end = min(start + _BLOCK_ROWS, count)
        pair = features[start:end].double()
        sums = block[: end - start]
        sums[:, :width] = pair
        u, v = sums[:, :rank], sums[:, rank:width]
        uv = sums[:, width:].unflatten(1, (rank, rank))
        torch.mul(pair[:, :rank, None], pair[:, None, rank:], out=uv)
        # Seed row 0 so the scan adds this block's rows to the carried sums in order;
        # adding the carry after the scan would make the sums depend on the boundary.
        sums[0] += carry
        sums.cumsum_(dim=0)
        carry = sums[-1].clone()
        counts = torch.arange(
            position + start + 1,
            position + end + 1,
            device=features.device,
            dtype=torch.float64,
        )
        mean_u = u / counts[:, None]
        mean_v = v / counts[:, None]
        cov = uv / counts[:, None, None] - mean_u[:, :, None] * mean_v[:, None, :]
        scores[start:end] = torch.einsum("tij,oij->to", cov.float(), readout) + bias
        prefix_u[start:end] = u
        prefix_v[start:end] = v
        prefix_uv[start:end] = uv
    return scores, prefix_u, prefix_v, prefix_uv
