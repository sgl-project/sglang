# SPDX-License-Identifier: Apache-2.0
"""Kandinsky S2V 1.0: an avatar video from a reference frame and a speech track.

Text and speech conditioning come from Qwen2.5-Omni (Thinker hidden states for
the prompt, audio-tower features for the speech); CLIP-L supplies a pooled text
embedding. Both encoders load as their transformers classes; the stages own
the prompt template and the slicing, so this config carries no text-encoder
pre/post-processing."""

from dataclasses import dataclass, field
from typing import Any, Callable

from sglang.multimodal_gen.configs.models import EncoderConfig
from sglang.multimodal_gen.configs.models.dits.kandinsky_s2v import KandinskyS2VConfig
from sglang.multimodal_gen.configs.models.encoders import CLIPTextConfig
from sglang.multimodal_gen.configs.models.vaes.base import VAEConfig
from sglang.multimodal_gen.configs.models.vaes.hunyuanvae import HunyuanVAEConfig
from sglang.multimodal_gen.configs.pipeline_configs.base import (
    PipelineConfig,
    postprocess_text,
)
from sglang.multimodal_gen.configs.task_type import ModelTaskType

# Resolution buckets the checkpoints were trained at, as (height, width).
KANDINSKY_S2V_BUCKETS = ((512, 512), (768, 512), (512, 768))
KANDINSKY_S2V_AUDIO_SAMPLE_RATE = 16000
# larger than any bucket, so the VAE never tiles spatially
_NO_SPATIAL_TILE = 1 << 16


@dataclass
class KandinskyS2VPipelineConfig(PipelineConfig):
    task_type: ModelTaskType = ModelTaskType.S2V
    native_only_components: tuple[str, ...] = ("transformer", "vae")
    # the reference frame is resized and cropped by the reference-encoding stage
    skip_input_image_preprocess: bool = True

    dit_config: KandinskyS2VConfig = field(default_factory=KandinskyS2VConfig)
    dit_precision: str = "bf16"

    # Decoded as Diffusers does by default: temporal tiles (16 frames, stride 12),
    # never spatial ones, on one device. Spatial tiles shift pixels at the seams;
    # they stay available for memory through --vae-tiling true. A whole chunk
    # cannot go in one piece: the mid-block's dense causal mask over 32 latent
    # frames is 144 GiB, which is why the spatial-shard decode is rejected.
    vae_config: HunyuanVAEConfig = field(
        default_factory=lambda: HunyuanVAEConfig(
            use_tiling=True,
            use_temporal_tiling=True,
            tile_sample_min_height=_NO_SPATIAL_TILE,
            tile_sample_min_width=_NO_SPATIAL_TILE,
            use_parallel_tiling=False,
            use_parallel_decode=False,
        )
    )
    vae_precision: str = "bf16"
    vae_tiling: bool = False

    # Qwen2.5-Omni Thinker and CLIP-L, both loaded as transformers models in bf16.
    # The text funcs are placeholders the base contract counts; the stages apply
    # the prompt template and slice the hidden states themselves.
    text_encoder_configs: tuple[EncoderConfig, ...] = field(
        default_factory=lambda: (EncoderConfig(), CLIPTextConfig())
    )
    text_encoder_precisions: tuple[str, ...] = field(
        default_factory=lambda: ("bf16", "bf16")
    )
    text_encoder_extra_args: list[dict] = field(default_factory=lambda: [{}, {}])
    preprocess_text_funcs: tuple[None, ...] = (None, None)
    postprocess_text_funcs: tuple[Callable[..., Any], ...] = (
        postprocess_text,
        postprocess_text,
    )

    def __post_init__(self) -> None:
        # the reference frame goes through the VAE encoder; the chunks through its decoder
        self.vae_config.load_encoder = True
        self.vae_config.load_decoder = True

    def validate_server_args(self, server_args: Any) -> None:
        super().validate_server_args(server_args)
        if self.vae_config.use_parallel_decode:
            raise ValueError(
                "Kandinsky S2V does not support the spatial-shard VAE decode: it "
                "decodes a chunk's 125 frames in one piece and runs out of memory. "
                "For a lower decode peak use --vae-tiling true, and add "
                "--vae-config.use-parallel-tiling true to spread the tiles over GPUs."
            )
        # --vae-tiling lands after __post_init__ and the stages never read it, so
        # it takes effect here, before the VAE is built: the default spatial tile,
        # unless --vae-config.* set one
        if self.vae_tiling:
            vae = self.vae_config
            if vae.tile_sample_min_height == _NO_SPATIAL_TILE:
                vae.tile_sample_min_height = VAEConfig.tile_sample_min_height
            if vae.tile_sample_min_width == _NO_SPATIAL_TILE:
                vae.tile_sample_min_width = VAEConfig.tile_sample_min_width

    def supports_disaggregation(self) -> bool:
        # the chunk loop carries FramePack memory across chunks within one request
        return False


def _is_kandinsky_s2v_distilled(model_id: str) -> bool:
    normalized = model_id.lower().replace("-", "").replace("_", "")
    return "kandinskys2v" in normalized and "distill" in normalized


def register():
    from sglang.multimodal_gen.configs.sample.kandinsky_s2v import (
        KandinskyS2VDistilledSamplingParams,
    )
    from sglang.multimodal_gen.registry import register_configs

    register_configs(
        sampling_param_cls=KandinskyS2VDistilledSamplingParams,
        pipeline_config_cls=KandinskyS2VPipelineConfig,
        hf_model_paths=[
            "kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers",
            "kandinskylab/Kandinsky-S2V-1.0-Pro-distill-Diffusers",
        ],
        model_detectors=[_is_kandinsky_s2v_distilled],
    )


__all__ = [
    "KANDINSKY_S2V_AUDIO_SAMPLE_RATE",
    "KANDINSKY_S2V_BUCKETS",
    "KandinskyS2VPipelineConfig",
]
