# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypedDict

import numpy as np
import PIL.Image
import torch

from sglang.multimodal_gen.configs.models import DiTConfig, EncoderConfig, VAEConfig
from sglang.multimodal_gen.configs.models.dits import (
    HunyuanVideo15Config,
    HunyuanVideoConfig,
)
from sglang.multimodal_gen.configs.models.encoders import (
    BaseEncoderOutput,
    CLIPTextConfig,
    ImageEncoderConfig,
    LlamaConfig,
)
from sglang.multimodal_gen.configs.models.encoders.qwen_image import (
    Qwen2_5VLConfig,
    QwenImageArchConfig,
)
from sglang.multimodal_gen.configs.models.encoders.t5 import T5ArchConfig, T5Config
from sglang.multimodal_gen.configs.models.vaes import (
    HunyuanVAEConfig,
    HunyuanVideo15VAEConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.base import (
    PipelineConfig,
    TextConditioningOutput,
)
from sglang.multimodal_gen.configs.pipeline_configs.model_deployment_config import (
    ModelDeploymentConfig,
)
from sglang.multimodal_gen.configs.task_type import ModelTaskType
from sglang.multimodal_gen.runtime.distributed.cfg_policy import CFGPolicy

PROMPT_TEMPLATE_ENCODE_VIDEO = (
    "<|start_header_id|>system<|end_header_id|>\n\nDescribe the video by detailing the following aspects: "
    "1. The main content and theme of the video."
    "2. The color, shape, size, texture, quantity, text, and spatial relationships of the objects."
    "3. Actions, events, behaviors temporal relationships, physical movement changes of the objects."
    "4. background environment, light, style and atmosphere."
    "5. camera angles, movements, and transitions used in the video:<|eot_id|>"
    "<|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|>"
)


class PromptTemplate(TypedDict):
    template: str
    crop_start: int


prompt_template_video: PromptTemplate = {
    "template": PROMPT_TEMPLATE_ENCODE_VIDEO,
    "crop_start": 95,
}


def llama_preprocess_text(prompt: str) -> str:
    return prompt_template_video["template"].format(prompt)


def llama_postprocess_text(
    outputs: BaseEncoderOutput, _text_inputs
) -> TextConditioningOutput:
    hidden_state_skip_layer = 2
    assert outputs.hidden_states is not None
    hidden_states: tuple[torch.Tensor, ...] = outputs.hidden_states
    last_hidden_state: torch.Tensor = hidden_states[-(hidden_state_skip_layer + 1)]
    crop_start = prompt_template_video.get("crop_start", -1)
    last_hidden_state = last_hidden_state[:, crop_start:]
    attention_mask = _text_inputs.attention_mask.to(
        device=last_hidden_state.device, dtype=torch.bool
    )
    if crop_start < 0:
        attention_mask = attention_mask[:, crop_start:]
    else:
        attention_mask = attention_mask[
            :, crop_start : crop_start + last_hidden_state.shape[1]
        ]
    seq_lens = [int(x) for x in attention_mask.to(torch.int64).sum(dim=1).tolist()]
    return TextConditioningOutput(last_hidden_state, attention_mask, seq_lens)


def clip_postprocess_text(
    outputs: BaseEncoderOutput, _text_inputs
) -> TextConditioningOutput:
    pooler_output: torch.Tensor = outputs.pooler_output
    batch_size = int(pooler_output.shape[0])
    prompt_embeds_mask = torch.ones(
        (batch_size, 1), dtype=torch.bool, device=pooler_output.device
    )
    return TextConditioningOutput(pooler_output, prompt_embeds_mask, [1] * batch_size)


@dataclass
class HunyuanConfig(PipelineConfig):
    """Base configuration for HunYuan pipeline architecture."""

    task_type: ModelTaskType = ModelTaskType.T2V
    light_decoder_arch: str | None = "taehv"

    # HunyuanConfig-specific parameters with defaults
    # DiT
    dit_config: DiTConfig = field(default_factory=HunyuanVideoConfig)
    # VAE
    vae_config: VAEConfig = field(
        default_factory=lambda: HunyuanVAEConfig(parallel_decode_mode="tiled")
    )
    # Denoising stage
    embedded_cfg_scale: int = 6
    flow_shift: int = 7

    # Text encoding stage
    text_encoder_configs: tuple[EncoderConfig, ...] = field(
        default_factory=lambda: (LlamaConfig(), CLIPTextConfig())
    )
    preprocess_text_funcs: tuple[Callable[[str], str] | None, ...] = field(
        default_factory=lambda: (llama_preprocess_text, None)
    )
    postprocess_text_funcs: tuple[Callable[[BaseEncoderOutput], torch.tensor], ...] = (
        field(default_factory=lambda: (llama_postprocess_text, clip_postprocess_text))
    )

    # Precision for each component
    dit_precision: str = "bf16"
    vae_precision: str = "fp16"
    text_encoder_precisions: tuple[str, ...] = field(
        default_factory=lambda: ("fp16", "fp16")
    )

    def __post_init__(self):
        self.vae_config.load_encoder = False
        self.vae_config.load_decoder = True

    def get_text_encoder_pooler_output(self, outputs, encoder_index):
        if encoder_index == 1:
            return outputs.pooler_output
        return None

    def get_pos_prompt_embeds(self, batch):
        return batch.prompt_embeds[0]

    def get_neg_prompt_embeds(self, batch):
        return batch.negative_prompt_embeds[0]

    def prepare_pos_cond_kwargs(self, batch, device, rotary_emb, dtype):
        prompt_attention_mask = batch.prompt_attention_mask[0]
        return {
            "encoder_attention_mask": prompt_attention_mask,
            "encoder_hidden_states_mask": prompt_attention_mask,
            "pooled_projections": (
                batch.pooled_embeds[0] if batch.pooled_embeds else None
            ),
        }

    def prepare_neg_cond_kwargs(self, batch, device, rotary_emb, dtype):
        negative_attention_mask = batch.negative_attention_mask[0]
        return {
            "encoder_attention_mask": negative_attention_mask,
            "encoder_hidden_states_mask": negative_attention_mask,
            "pooled_projections": (
                batch.neg_pooled_embeds[0] if batch.neg_pooled_embeds else None
            ),
        }


@dataclass
class FastHunyuanConfig(HunyuanConfig):
    """Configuration specifically optimized for FastHunyuan weights."""

    # Override HunyuanConfig defaults
    flow_shift: int = 17

    # No need to re-specify guidance_scale or embedded_cfg_scale as they
    # already have the desired values from HunyuanConfig

    def get_model_deployment_config(self) -> ModelDeploymentConfig:
        return ModelDeploymentConfig(
            keep_resident_min_available_gb=60,
            keep_resident_components=("dit", "vae"),
        )


# HunyuanVideo-1.5: Qwen2.5-VL prompt template; the first 108 tokens are the
# system turn and are cropped from the conditioning.
HUNYUANVIDEO15_SYSTEM_MESSAGE = (
    "You are a helpful assistant. Describe the video by detailing the following aspects: \
        1. The main content and theme of the video. \
        2. The color, shape, size, texture, quantity, text, and spatial relationships of the objects. \
        3. Actions, events, behaviors temporal relationships, physical movement changes of the objects. \
        4. background environment, light, style and atmosphere. \
        5. camera angles, movements, and transitions used in the video."
)
HUNYUANVIDEO15_TEXT_CROP_START = 108
HUNYUANVIDEO15_TEXT_MAX_LENGTH = 1000
HUNYUANVIDEO15_GLYPH_MAX_LENGTH = 256
_GLYPH_PATTERN = re.compile(r"\"(.*?)\"|\u201c(.*?)\u201d")


def hunyuanvideo15_chat_prompt(prompt: str) -> str:
    # an empty prompt becomes one space, as in the reference
    return (
        f"<|im_start|>system\n{HUNYUANVIDEO15_SYSTEM_MESSAGE}<|im_end|>\n"
        f"<|im_start|>user\n{prompt or ' '}<|im_end|>\n<|im_start|>assistant\n"
    )


def hunyuanvideo15_glyph_prompt(prompt: str) -> str:
    """Quoted text the ByT5 glyph encoder renders; empty when there is none."""
    texts = [a or b for a, b in _GLYPH_PATTERN.findall(prompt)]
    if len(texts) > 1:
        texts = list(dict.fromkeys(texts))
    if not texts:
        return ""
    return ". ".join(f'Text "{text}"' for text in texts) + ". "


def _masked_conditioning(
    embeds: torch.Tensor, mask: torch.Tensor
) -> TextConditioningOutput:
    mask = mask.to(device=embeds.device, dtype=torch.bool)
    seq_lens = [int(n) for n in mask.sum(dim=1).tolist()]
    return TextConditioningOutput(embeds, mask, seq_lens)


def hunyuanvideo15_postprocess_text(
    outputs: BaseEncoderOutput, text_inputs
) -> TextConditioningOutput:
    # third-to-last hidden state, before the final norm
    embeds = outputs.hidden_states[-3][:, HUNYUANVIDEO15_TEXT_CROP_START:]
    mask = text_inputs["attention_mask"][:, HUNYUANVIDEO15_TEXT_CROP_START:]
    return _masked_conditioning(embeds, mask)


def hunyuanvideo15_postprocess_glyph(
    outputs: BaseEncoderOutput, text_inputs
) -> TextConditioningOutput:
    mask = text_inputs["attention_mask"]
    # an empty glyph prompt tokenizes to the end-of-sequence token alone
    has_glyph = (mask.sum(dim=1, keepdim=True) > 1).to(mask.dtype)
    return _masked_conditioning(outputs.last_hidden_state, mask * has_glyph)


def _valid_text_tokens(
    embeds: list[torch.Tensor], seq_lens: list[list[int]]
) -> list[torch.Tensor]:
    """Drop the padded rows of each encoder's output; the reference masks them
    out of every attention. The DiT then sees the lengths as tensor shapes."""
    valid = []
    for states, lens in zip(embeds, seq_lens, strict=True):
        if len(set(lens)) != 1:
            raise NotImplementedError(
                f"HunyuanVideo-1.5 batches need one text length per encoder, got {lens}"
            )
        valid.append(states[:, : lens[0]])
    return valid


def hunyuanvideo15_bucket_size(
    height: int, width: int, target_size: int, patch: int = 16
) -> tuple[int, int]:
    """(height, width) of the reference's aspect-ratio bucket at target_size."""
    num_patches = round((target_size / patch) ** 2)
    buckets = []
    rows, cols = num_patches, 1
    while rows > 0:
        if max(rows, cols) / min(rows, cols) <= 4.0:
            buckets.append((rows * patch, cols * patch))
        if (cols + 1) * rows <= num_patches:
            cols += 1
        else:
            rows -= 1
    aspect = height / width
    # a landscape request takes the closest bucket no wider, a portrait one no taller
    candidates = [
        (h, w)
        for h, w in buckets
        if (round(h / w, 5) <= aspect if aspect >= 1 else round(h / w, 5) >= aspect)
    ]
    return min(candidates, key=lambda hw: abs(round(hw[0] / hw[1], 5) - aspect))


@dataclass
class HunyuanVideo15PipelineConfig(PipelineConfig):
    """HunyuanVideo-1.5 text-to-video."""

    task_type: ModelTaskType = ModelTaskType.T2V

    dit_config: DiTConfig = field(default_factory=HunyuanVideo15Config)
    vae_config: VAEConfig = field(default_factory=HunyuanVideo15VAEConfig)
    text_encoder_configs: tuple[EncoderConfig, ...] = field(
        default_factory=lambda: (
            Qwen2_5VLConfig(
                arch_config=QwenImageArchConfig(
                    text_len=HUNYUANVIDEO15_TEXT_CROP_START
                    + HUNYUANVIDEO15_TEXT_MAX_LENGTH
                )
            ),
            T5Config(
                arch_config=T5ArchConfig(text_len=HUNYUANVIDEO15_GLYPH_MAX_LENGTH)
            ),
        )
    )
    preprocess_text_funcs: tuple[Callable[[str], str] | None, ...] = field(
        default_factory=lambda: (
            hunyuanvideo15_chat_prompt,
            hunyuanvideo15_glyph_prompt,
        )
    )
    postprocess_text_funcs: tuple[Callable[..., TextConditioningOutput], ...] = field(
        default_factory=lambda: (
            hunyuanvideo15_postprocess_text,
            hunyuanvideo15_postprocess_glyph,
        )
    )

    # the reference runs the DiT in bf16, the prompt encoder and VAE in fp16
    dit_precision: str = "bf16"
    vae_precision: str = "fp16"
    text_encoder_precisions: tuple[str, ...] = field(
        default_factory=lambda: ("fp16", "fp32")
    )
    # CFG parallel combines the branches as the serial path does
    cfg_policy: CFGPolicy = field(
        default_factory=lambda: CFGPolicy(parallel_uses_serial_arithmetic=True)
    )

    def __post_init__(self):
        self.vae_config.load_encoder = self.task_type == ModelTaskType.I2V
        self.vae_config.load_decoder = True

    def tokenize_prompt(self, prompt: list[str], tokenizer, tok_kwargs) -> dict:
        return tokenizer(prompt, **{**tok_kwargs, "padding": "max_length"})

    def supports_dynamic_batching(self):
        # the DiT takes each prompt's valid text rows, so prompts of different
        # token counts cannot share a batch
        return False

    def prepare_sigmas(self, sigmas, num_inference_steps):
        # the reference shifts n points of a uniform grid from 1 toward 0, once
        if sigmas is None:
            sigmas = np.linspace(1.0, 0.0, num_inference_steps + 1)[:-1]
        return sigmas

    def shard_latents_for_sp(self, batch, latents):
        # the DiT splits its joint token sequence across SP ranks itself
        return latents, False

    def get_pos_prompt_embeds(self, batch):
        return _valid_text_tokens(batch.prompt_embeds, batch.prompt_seq_lens)

    def get_neg_prompt_embeds(self, batch):
        return _valid_text_tokens(
            batch.negative_prompt_embeds, batch.negative_prompt_seq_lens
        )


@dataclass
class HunyuanVideo15I2VPipelineConfig(HunyuanVideo15PipelineConfig):
    """HunyuanVideo-1.5 image-to-video: SigLIP tokens join the condition stream
    and the encoded first frame is concatenated to the noise latent."""

    task_type: ModelTaskType = ModelTaskType.I2V

    image_encoder_config: EncoderConfig = field(default_factory=ImageEncoderConfig)
    image_encoder_precision: str = "fp16"

    def preprocess_vae_encode(self, image, vae):
        # the reference encodes the reference frame alone
        return image[:, :, :1]

    def postprocess_image_latent(self, latent_condition, batch):
        """[first-frame latent, zero frames | frame mask] condition channels."""
        temporal = self.vae_config.arch_config.temporal_compression_ratio
        num_latent_frames = (batch.num_frames - 1) // temporal + 1
        b, c, _, h, w = latent_condition.shape
        condition = latent_condition.new_zeros(b, c + 1, num_latent_frames, h, w)
        condition[:, :c, :1] = latent_condition[:, :, :1]
        condition[:, c, 0] = 1.0
        return condition

    def resize_condition_image(
        self, image: PIL.Image.Image, height: int, width: int
    ) -> PIL.Image.Image:
        """Cover (height, width) with a Lanczos resize, then center-crop."""
        scale = max(width / image.width, height / image.height)
        resized = image.convert("RGB").resize(
            (round(image.width * scale), round(image.height * scale)),
            PIL.Image.Resampling.LANCZOS,
        )
        # the reference crops at the float center, which PIL rounds half to even
        left = round((resized.width - width) / 2)
        top = round((resized.height - height) / 2)
        return resized.crop((left, top, left + width, top + height))


HUNYUANVIDEO15_REPO = "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-"


def hunyuanvideo15_local_variant(model_path: str) -> str | None:
    """The released repo a local HunyuanVideo-1.5 checkpoint corresponds to, read
    from its pipeline class, transformer config and guider; None otherwise."""
    root = Path(model_path).expanduser()
    try:
        index = json.loads((root / "model_index.json").read_text())
        transformer = json.loads((root / "transformer" / "config.json").read_text())
    except (OSError, ValueError):
        return None
    task = {
        "HunyuanVideo15Pipeline": "t2v",
        "HunyuanVideo15ImageToVideoPipeline": "i2v",
    }.get(index.get("_class_name"))
    resolution = {640: "480p", 960: "720p"}.get(transformer.get("target_size"))
    if task is None or resolution is None:
        return None
    if transformer.get("use_meanflow"):
        suffix = "_step_distilled"
    else:
        try:
            guider = json.loads((root / "guider" / "guider_config.json").read_text())
        except (OSError, ValueError):
            guider = {}
        suffix = "_distilled" if guider.get("guidance_scale") == 1.0 else ""
    return f"{HUNYUANVIDEO15_REPO}{resolution}_{task}{suffix}"


def register():
    from sglang.multimodal_gen.configs.sample.hunyuan import (
        FastHunyuanSamplingParam,
        HunyuanSamplingParams,
        HunyuanVideo15DistilledSamplingParams,
        HunyuanVideo15SamplingParams,
        HunyuanVideo15StepDistilledSamplingParams,
        HunyuanVideo15720pDistilledSamplingParams,
        HunyuanVideo15720pSamplingParams,
    )
    from sglang.multimodal_gen.registry import register_configs

    repo = HUNYUANVIDEO15_REPO
    for sampling_param_cls, pipeline_config_cls, variant in (
        (HunyuanVideo15SamplingParams, HunyuanVideo15PipelineConfig, "480p_t2v"),
        (
            HunyuanVideo15DistilledSamplingParams,
            HunyuanVideo15PipelineConfig,
            "480p_t2v_distilled",
        ),
        (HunyuanVideo15720pSamplingParams, HunyuanVideo15PipelineConfig, "720p_t2v"),
        (HunyuanVideo15SamplingParams, HunyuanVideo15I2VPipelineConfig, "480p_i2v"),
        (
            HunyuanVideo15DistilledSamplingParams,
            HunyuanVideo15I2VPipelineConfig,
            "480p_i2v_distilled",
        ),
        (
            HunyuanVideo15StepDistilledSamplingParams,
            HunyuanVideo15I2VPipelineConfig,
            "480p_i2v_step_distilled",
        ),
        (HunyuanVideo15720pSamplingParams, HunyuanVideo15I2VPipelineConfig, "720p_i2v"),
        (
            HunyuanVideo15720pDistilledSamplingParams,
            HunyuanVideo15I2VPipelineConfig,
            "720p_i2v_distilled",
        ),
    ):
        register_configs(
            sampling_param_cls=sampling_param_cls,
            pipeline_config_cls=pipeline_config_cls,
            hf_model_paths=[repo + variant],
        )
    # Repos that are not registered resolve by their pipeline class with 480p
    # defaults; registered before the HunyuanVideo detector, which also matches.
    register_configs(
        sampling_param_cls=HunyuanVideo15SamplingParams,
        pipeline_config_cls=HunyuanVideo15I2VPipelineConfig,
        model_detectors=[lambda name: "hunyuanvideo15imagetovideopipeline" in name],
    )
    register_configs(
        sampling_param_cls=HunyuanVideo15SamplingParams,
        pipeline_config_cls=HunyuanVideo15PipelineConfig,
        model_detectors=[lambda name: "hunyuanvideo15pipeline" in name],
    )

    register_configs(
        sampling_param_cls=HunyuanSamplingParams,
        pipeline_config_cls=HunyuanConfig,
        hf_model_paths=[
            "hunyuanvideo-community/HunyuanVideo",
        ],
        model_detectors=[lambda hf_id: "hunyuanvideo" in hf_id.lower()],
    )
    register_configs(
        sampling_param_cls=FastHunyuanSamplingParam,
        pipeline_config_cls=FastHunyuanConfig,
        hf_model_paths=[
            "FastVideo/FastHunyuan-diffusers",
        ],
    )
