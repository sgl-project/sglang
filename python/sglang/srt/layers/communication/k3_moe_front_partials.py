"""Storage for the Kimi-K3 fused MoE front's TP-partial latent and shared-expert
sums: one flat buffer for the all-reduce, or two SP partials for the
reduce-scatter."""

from __future__ import annotations

import torch

from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.layers.communication import k3_ar_fusion, k3_sp_collective
from sglang.srt.layers.dp_attention import is_allocation_symmetric
from sglang.srt.runtime_context import get_parallel


class MoeFrontPartials:
    def __init__(self, *, latent_size: int, hidden_size: int):
        self.latent_size = latent_size
        self.hidden_size = hidden_size
        width = latent_size + hidden_size
        self._all_reduce_buffer = (
            k3_ar_fusion.request_buffer("moe_latent_shared", width)
            if k3_ar_fusion.enabled()
            else None
        )
        self._latent_buffer = k3_sp_collective.request_partial(
            "moe_latent", latent_size
        )
        self._shared_buffer = k3_sp_collective.request_partial(
            "moe_shared", hidden_size
        )

    def flat(self, like: torch.Tensor) -> torch.Tensor:
        """``[latent | shared]`` flattened for one all-reduce over the pair."""
        rows = like.shape[0]
        if self._all_reduce_buffer is not None and self._all_reduce_buffer.fits(rows):
            # The fused AR is pull-only: every rank must resolve the same offset.
            return self._all_reduce_buffer.rows(rows, like.dtype).view(-1)
        group = get_parallel().tp_group
        with use_symmetric_memory(group, disabled=not is_allocation_symmetric()):
            return like.new_empty(rows * (self.latent_size + self.hidden_size))

    def split(self, flat: torch.Tensor, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The ``(latent, shared)`` views of a :meth:`flat` buffer."""
        latent_numel = rows * self.latent_size
        return (
            flat[:latent_numel].view(rows, self.latent_size),
            flat[latent_numel:].view(rows, self.hidden_size),
        )

    def scattered(self, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(latent, shared)`` that sp_reduce_scatter can read in place."""
        latent = k3_sp_collective.sp_partial_rows(self._latent_buffer, like)
        return latent, k3_sp_collective.sp_partial_rows(self._shared_buffer, like)
