# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from sglang.multimodal_gen.configs.pipeline_configs.dinov3 import (
    FEATURE_OUTPUTS,
    DINOv3PipelineConfig,
)
from sglang.multimodal_gen.configs.sample.action import ActionSamplingParams


def _as_uint8_array(image: Any, *, index: int) -> np.ndarray:
    """A PIL image in display orientation, or [H, W, 3] uint8 values -> uint8 array."""
    if isinstance(image, Image.Image):
        image = ImageOps.exif_transpose(image).convert("RGB")
    array = np.asarray(image)
    if (
        array.ndim != 3
        or array.shape[2] != 3
        or array.size == 0
        or array.dtype != np.uint8
    ):
        raise ValueError(
            f"images[{index}] must be an image or a non-empty [H, W, 3] uint8 array, "
            f"got {array.dtype} with shape {array.shape}"
        )
    return array


@dataclass
class DINOv3SamplingParams(ActionSamplingParams):
    """Request parameters for DINOv3 feature extraction."""

    # PIL images or [H, W, 3] uint8 arrays; arrays once validated.
    images: list[Any] = field(
        default_factory=list, metadata={"batch_sig_exclude": True}
    )
    outputs: tuple[str, ...] = ("cls", "patch")
    # Block indices, negative ones from the end; None returns the final output only.
    layers: tuple[int, ...] | None = None
    # [height, width] every image is resized to; None selects the checkpoint's size.
    size: tuple[int, int] | None = None
    return_timing: bool = True

    def build_request_extra(self) -> dict[str, Any]:
        extra = super().build_request_extra()
        extra["vla"] = {}
        return extra

    def _validate_with_pipeline_config(
        self, pipeline_config: DINOv3PipelineConfig
    ) -> None:
        super()._validate_with_pipeline_config(pipeline_config)
        self.resolve_parameters(pipeline_config)
        self.images = [
            _as_uint8_array(image, index=index)
            for index, image in enumerate(self.images)
        ]

    def resolve_parameters(self, pipeline_config: DINOv3PipelineConfig) -> None:
        """Check and resolve all but the image contents; callable before they are loaded."""
        limit = pipeline_config.max_images_per_request
        if not 0 < len(self.images) <= limit:
            raise ValueError(
                f"images must hold 1 to {limit} images, got {len(self.images)}"
            )
        if not self.outputs or not set(self.outputs) <= set(FEATURE_OUTPUTS):
            raise ValueError(
                f"outputs must name some of {list(FEATURE_OUTPUTS)}, got {self.outputs}"
            )
        # Each once, however often the request names it.
        self.outputs = tuple(name for name in FEATURE_OUTPUTS if name in self.outputs)
        self._resolve_size(pipeline_config)
        self._resolve_layers(pipeline_config)
        self._check_tokens(pipeline_config)

    def _resolve_size(self, pipeline_config: DINOv3PipelineConfig) -> None:
        if self.size is None:
            self.size = pipeline_config.image_size
        patch_size = pipeline_config.patch_size
        if any(edge <= 0 or edge % patch_size for edge in self.size):
            raise ValueError(
                f"size must be positive multiples of {patch_size}, got {list(self.size)}"
            )

    def _resolve_layers(self, pipeline_config: DINOv3PipelineConfig) -> None:
        if self.layers is None:
            return
        count = pipeline_config.num_hidden_layers
        if not self.layers or not all(-count <= layer < count for layer in self.layers):
            raise ValueError(
                f"layers must name blocks in [{-count}, {count - 1}], "
                f"got {list(self.layers)}"
            )
        self.layers = tuple(layer % count for layer in self.layers)

    def _check_tokens(self, pipeline_config: DINOv3PipelineConfig) -> None:
        tokens = pipeline_config.request_tokens(
            images=len(self.images), size=self.size, layers=self.layers
        )
        if tokens > pipeline_config.max_request_tokens:
            raise ValueError(
                f"request needs {tokens} tokens (images x layers x tokens per image), "
                f"over the limit of {pipeline_config.max_request_tokens}"
            )
