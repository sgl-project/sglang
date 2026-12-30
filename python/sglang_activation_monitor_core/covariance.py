"""Cumulative centered cross-covariance over projected [u, v] pairs."""

import torch

# Bound FP64 (rows, rank, rank) scratch independently of the scoring call size.
_BLOCK_ROWS = 1024


def covariance_scores(
    features: torch.Tensor,
    *,
    readout_weight: torch.Tensor,
    readout_bias: torch.Tensor,
    position: int,
    memory: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return scores and one packed FP64 [sum_u | sum_v | sum_uv] row per token."""
    rank = readout_weight.shape[1]
    count, width = features.shape
    scores = features.new_empty((count, readout_weight.shape[0]), dtype=torch.float32)
    state = memory.new_empty((count, memory.numel()))
    for start in range(0, count, _BLOCK_ROWS):
        end = min(start + _BLOCK_ROWS, count)
        sums = state[start:end]
        sums[:, :width].copy_(features[start:end])
        u, v = sums[:, :width].chunk(2, dim=1)
        uv = sums[:, width:].unflatten(1, (rank, rank))
        torch.mul(u[:, :, None], v[:, None, :], out=uv)
        # Seed the scan before summing so rounding is independent of call boundaries.
        sums[0].add_(memory)
        sums.cumsum_(dim=0)
        memory = sums[-1]
        counts = torch.arange(
            position + start + 1,
            position + end + 1,
            device=features.device,
            dtype=torch.float64,
        )
        mean_u = u / counts[:, None]
        mean_v = v / counts[:, None]
        cov = uv / counts[:, None, None] - mean_u[:, :, None] * mean_v[:, None, :]
        scores[start:end] = (
            torch.einsum("tij,oij->to", cov.float(), readout_weight) + readout_bias
        )
    return scores, state
