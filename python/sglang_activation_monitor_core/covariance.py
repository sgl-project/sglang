"""Covariance probe projection and cumulative covariance readout math."""

import torch
import torch.nn.functional as F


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
                value = value.to(getattr(torch, normalization.input_dtype))
                value = F.rms_norm(
                    value.float(),
                    (value.shape[-1],),
                    norm_weight,
                    normalization.epsilon,
                ).to(value.dtype)
                value = value.to(getattr(torch, normalization.output_dtype))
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
    """Compute cumulative centered cross-covariance scores and updated sums."""
    rank = readout_weight.shape[1]
    count = features.shape[0]
    device = features.device
    if count == 0:
        return (
            features.new_empty((0, readout_weight.shape[0]), dtype=torch.float32),
            features.new_empty((0, rank), dtype=torch.float32),
            features.new_empty((0, rank), dtype=torch.float32),
            features.new_empty((0, rank, rank), dtype=torch.float32),
        )
    u, v = features.double().chunk(2, dim=-1)
    prefix_u = u.cumsum(dim=0)
    prefix_v = v.cumsum(dim=0)
    prefix_uv = (u[:, :, None] * v[:, None, :]).cumsum(dim=0)
    if sum_u is not None:
        prefix_u = prefix_u + sum_u.double()
    if sum_v is not None:
        prefix_v = prefix_v + sum_v.double()
    if sum_uv is not None:
        prefix_uv = prefix_uv + sum_uv.double()
    counts = torch.arange(
        position + 1, position + count + 1, device=device, dtype=torch.float64
    )
    mean_u = prefix_u / counts[:, None]
    mean_v = prefix_v / counts[:, None]
    cov = prefix_uv / counts[:, None, None] - mean_u[:, :, None] * mean_v[:, None, :]
    scores = (
        torch.einsum("tij,oij->to", cov.float(), readout_weight.float())
        + readout_bias.float()
    )
    return scores, prefix_u.float(), prefix_v.float(), prefix_uv.float()
