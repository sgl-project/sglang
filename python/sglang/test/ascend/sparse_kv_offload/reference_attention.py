"""Independent torch attention reference used by fused sparse KV device tests."""

from __future__ import annotations

import torch


def reference_attention(
    query: torch.Tensor,
    query_rope: torch.Tensor,
    payload: torch.Tensor,
    ids: torch.Tensor,
    scale: float,
    *,
    latent_dim: int = 512,
    rope_dim: int = 64,
) -> torch.Tensor:
    """Compute MLA attention over explicit payload rows and selected ids.

    ``query`` is ``[heads, latent_dim]``, ``query_rope`` is ``[heads, rope_dim]``,
    ``payload`` is ``[tokens, latent_dim + rope_dim]`` and ``ids`` selects rows.
    """
    kv = payload[ids].float()
    latent = kv[..., :latent_dim]
    rope = kv[..., latent_dim : latent_dim + rope_dim]
    scores = (
        query.float() @ latent.T + query_rope.float() @ rope.T
    ) * scale
    return scores.softmax(dim=-1) @ latent
