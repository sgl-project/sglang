# SPDX-License-Identifier: Apache-2.0
"""Stages for single-step image-to-map Qwen-Image-Edit LoRAs (Comfy Tatami)."""

from collections.abc import Iterable

import torch
import torch.nn as nn
from safetensors.torch import load_file

from sglang.multimodal_gen.runtime.loader.component_loaders.vae_loader import (
    VAELoader,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.decoding import DecodingStage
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
    """Condition each request on its preset's prompt embedding, loaded from a file."""

    def __init__(self, prompt_embeds_paths: Iterable[str], dtype: torch.dtype) -> None:
        super().__init__()
        self.prompt_embeds = {
            path: load_precomputed_prompt_embeds(path).to(dtype)
            for path in set(prompt_embeds_paths)
        }

    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        path = server_args.pipeline_config.resolve_preset(batch).prompt_embeds_path
        embeds = self.prompt_embeds[path] = self.prompt_embeds[path].to(self.device)
        batch.prompt_embeds = [embeds]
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


def load_decoder_vaes(
    vae: nn.Module, server_args: ServerArgs, vae_weights_paths: Iterable[str]
) -> dict[str | None, nn.Module]:
    """A VAE per decoder checkpoint, all sharing ``vae``'s encoder; None is ``vae``.

    Each checkpoint goes through the VAE loader, so it decodes exactly as it
    would as the server's own VAE. Whole VAEs are kept, not bare decoders:
    the decode fast path is gated per VAE object.
    """
    vaes = {None: vae}
    server_weights = server_args.component_weights_paths.get("vae")
    if server_weights is not None:
        vaes[server_weights] = vae
    loader = VAELoader()
    server_overrides = server_args.component_weights_paths
    try:
        for path in vae_weights_paths:
            if path in vaes:
                continue
            server_args.component_weights_paths = {**server_overrides, "vae": path}
            other, _ = loader.load(
                server_args.model_paths["vae"],
                server_args,
                component_name="vae",
                transformers_or_diffusers=loader.expected_library,
            )
            other.encoder, other.quant_conv = vae.encoder, vae.quant_conv
            vaes[path] = other
    finally:
        server_args.component_weights_paths = server_overrides
    return vaes


class RoutedDecoderDecodingStage(DecodingStage):
    """Decode each request with the VAE its preset names.

    The VAEs stay on the device beside the server's own.
    """

    def __init__(self, *args, vaes: dict[str | None, nn.Module], **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.vaes = vaes

    def forward(self, batch: Req, server_args: ServerArgs):
        preset = server_args.pipeline_config.resolve_preset(batch)
        self.vae = self.vaes[preset.vae_weights_path]
        return super().forward(batch, server_args)
