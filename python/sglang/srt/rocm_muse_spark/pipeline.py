"""Checkpoint ownership and the ROCm Muse Spark pipeline wire format."""

import re

import torch

from sglang.srt.distributed import get_pp_indices
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors


class PipelineStage:
    def __init__(
        self, num_layers: int, rank: int, size: int, *, replicate_embedding: bool
    ):
        self.start, self.end = get_pp_indices(num_layers, rank, size)
        if self.start == self.end:
            raise ValueError("Each Muse Spark pipeline stage needs at least one layer")
        self.is_first = rank == 0
        self.is_last = rank == size - 1
        self.has_embedding = self.is_first or (self.is_last and replicate_embedding)

    def skips_weight(self, name: str) -> bool:
        """Only filter checkpoint tensors known to belong to another stage."""
        layer = re.search(r"\.layers\.(\d+)\.", name)
        if layer is not None:
            return not self.start <= int(layer.group(1)) < self.end
        if ".embed_tokens." in name:
            return not self.has_embedding
        if name.startswith("lm_head.") or ".language_model.norm." in name:
            return not self.is_last
        return False

    def incoming_dtypes(
        self, residual_dtype: torch.dtype, layers_to_capture: list[int]
    ) -> dict[str, torch.dtype]:
        # Each earlier layer contributes at most one DFlash capture. Graph
        # replay must keep the residual in FP32 even when the model is BF16.
        count = sum(i < self.start for i in set(layers_to_capture))
        return _streams(residual_dtype, [torch.bfloat16] * count)


def _streams(residual, captures):
    return {
        "hidden_states": residual,
        **{f"aux_hidden_{i:03d}": capture for i, capture in enumerate(captures)},
    }


def pack_proxy(stream: torch.Tensor, captures: list[torch.Tensor]) -> PPProxyTensors:
    return PPProxyTensors(_streams(stream, captures))


def unpack_captures(tensors: dict[str, torch.Tensor]) -> list[torch.Tensor]:
    return [tensors[key] for key in sorted(tensors) if key.startswith("aux_hidden_")]
