# SPDX-License-Identifier: Apache-2.0
"""DINOv3 stages: images -> pixel batch -> hidden states -> feature arrays."""

import time
from collections.abc import Sequence

import numpy as np
import torch
from torchvision.transforms.v2 import InterpolationMode
from torchvision.transforms.v2 import functional as tvF

from sglang.multimodal_gen.configs.pipeline_configs.dinov3 import DINOv3PipelineConfig
from sglang.multimodal_gen.runtime.models.encoders.dinov3 import DINOv3ViT
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.vla import (
    vla_state,
    vla_timings,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import ServerArgs


def preprocess_images(
    images: Sequence[np.ndarray],
    *,
    size: tuple[int, int],
    config: DINOv3PipelineConfig,
) -> torch.Tensor:
    """[H, W, 3] uint8 arrays -> [B, 3, *size], as transformers' DINOv3ViTImageProcessor."""
    resized = []
    for image in images:
        # Rescaled first, like the reference: resizing uint8 pixels would round them.
        pixels = torch.tensor(image, dtype=torch.float32).mul_(config.rescale_factor)
        resized.append(
            tvF.resize(
                pixels.permute(2, 0, 1),
                list(size),
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            )
        )
    return tvF.normalize(
        torch.stack(resized), mean=list(config.image_mean), std=list(config.image_std)
    )


class DINOv3PreprocessStage(PipelineStage):
    def __init__(self, *, model: DINOv3ViT, config: DINOv3PipelineConfig):
        super().__init__()
        self._model = model
        self._config = config

    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        start = time.perf_counter()
        pixels = preprocess_images(batch.images, size=batch.size, config=self._config)
        vla_state(batch)["pixels"] = pixels.to(
            device=self._model.device, dtype=self._model.dtype
        )
        vla_timings(batch)["preprocess_ms"] = (time.perf_counter() - start) * 1000
        return batch


class DINOv3EncodeStage(PipelineStage):
    def __init__(self, *, model: DINOv3ViT):
        super().__init__()
        self._model = model

    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        start = time.perf_counter()
        state = vla_state(batch)
        state["hidden"] = self._model(state.pop("pixels"), layers=batch.layers)
        current_platform.synchronize()
        vla_timings(batch)["encode_ms"] = (time.perf_counter() - start) * 1000
        return batch


class DINOv3PostprocessStage(PipelineStage):
    def __init__(self, *, config: DINOv3PipelineConfig):
        super().__init__()
        self._config = config

    def _split(
        self, hidden: torch.Tensor, *, patch_grid: tuple[int, int]
    ) -> dict[str, torch.Tensor]:
        first_patch = 1 + self._config.num_register_tokens
        return {
            "cls": hidden[..., 0, :],
            "registers": hidden[..., 1:first_patch, :],
            "patch": hidden[..., first_patch:, :].unflatten(-2, patch_grid),
        }

    def forward(self, batch: Req, server_args: ServerArgs) -> OutputBatch:
        start = time.perf_counter()
        patch_grid = self._config.patch_grid(batch.size)
        parts = self._split(vla_state(batch).pop("hidden"), patch_grid=patch_grid)
        # Contiguous, because the JSON encoder takes no strided arrays; numpy has no bf16.
        features = [
            parts[name].contiguous().float().cpu().numpy() for name in batch.outputs
        ]
        payload = {
            "request_id": batch.request_id,
            "outputs": list(batch.outputs),
            "parameters": {
                "size": list(batch.size),
                "patch_grid": list(patch_grid),
                "layers": None if batch.layers is None else list(batch.layers),
                "dtype": self._config.materialize_dtype,
            },
        }
        if batch.return_timing:
            timings = vla_timings(batch)
            timings["postprocess_ms"] = (time.perf_counter() - start) * 1000
            payload["timings"] = timings
        # One array per output, all images in it, in a list: large arrays there reach the
        # HTTP process through shared memory.
        return OutputBatch(output=[[payload, features]], metrics=batch.metrics)
