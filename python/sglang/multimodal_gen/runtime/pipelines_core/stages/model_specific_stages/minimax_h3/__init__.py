# SPDX-License-Identifier: Apache-2.0

"""MiniMax H3-specific pipeline stages."""

from importlib import import_module

_EXPORTS = {
    "MiniMaxH3AudioEncodingStage": ".stages.audio_encoding",
    "MiniMaxH3ComfyUIStepStage": ".stages.comfyui_step",
    "MiniMaxH3DecodingStage": ".stages.decoding",
    "MiniMaxH3DenoisingStage": ".stages.denoising",
    "MiniMaxH3LatentPreparationStage": ".stages.latent_preparation",
    "MiniMaxH3TextEncodingStage": ".stages.text_encoding",
    "MiniMaxH3TimestepPreparationStage": ".stages.timestep_preparation",
    "MiniMaxH3VisualEncodingStage": ".stages.visual_encoding",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value
