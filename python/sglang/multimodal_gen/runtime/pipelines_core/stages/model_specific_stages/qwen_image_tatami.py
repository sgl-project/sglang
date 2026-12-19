# SPDX-License-Identifier: Apache-2.0
"""Stages for single-step image-to-map Qwen-Image-Edit LoRAs (Comfy Tatami)."""

import torch
from safetensors.torch import load_file

from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.latent_preparation import (
    LatentPreparationStage,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs

# Tensor name ComfyUI's Save Conditioning / Load Conditioning nodes use:
# https://github.com/comfyanonymous/ComfyUI/blob/d54bc8caa78b93b53f1c04a6e807331fa6d2922d/comfy_extras/nodes_cond.py
_CONDITIONING_KEY = "conditioning"


def load_precomputed_prompt_embeds(path: str) -> torch.Tensor:
    """Read the [1, seq_len, dim] prompt embedding a ComfyUI conditioning file holds."""
    state = load_file(path)
    if _CONDITIONING_KEY not in state:
        raise ValueError(
            f"{path!r} has no {_CONDITIONING_KEY!r} tensor; found {sorted(state)}"
        )
    embeds = state[_CONDITIONING_KEY]
    if embeds.ndim != 3 or embeds.shape[0] != 1:
        raise ValueError(
            f"{path!r}: expected a [1, seq_len, dim] prompt embedding, "
            f"got shape {tuple(embeds.shape)}"
        )
    return embeds


class PrecomputedPromptEmbedsStage(PipelineStage):
    """Condition every request on one prompt embedding loaded from a file."""

    def __init__(self, prompt_embeds_path: str, dtype: torch.dtype) -> None:
        super().__init__()
        self.prompt_embeds = load_precomputed_prompt_embeds(prompt_embeds_path).to(
            dtype
        )

    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        self.prompt_embeds = self.prompt_embeds.to(self.device)
        batch.prompt_embeds = [self.prompt_embeds]
        return batch


class CleanImageLatentPreparationStage(LatentPreparationStage):
    """Start denoising from the encoded input image itself, with no noise."""

    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        if batch.image_latent is None:
            raise ValueError("This pipeline requires an input image")
        # The image is the sample being transformed, not a reference next to it.
        batch.latents = batch.image_latent
        batch.image_latent = None
        return super().forward(batch, server_args)
