import json
import math
import os
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import PIL
import torch
from diffusers.image_processor import VaeImageProcessor

from sglang.multimodal_gen.configs.models import DiTConfig, EncoderConfig, VAEConfig
from sglang.multimodal_gen.configs.models.dits.flux import FluxConfig
from sglang.multimodal_gen.configs.models.encoders import (
    BaseEncoderOutput,
    CLIPTextConfig,
    Flux2MistralTextConfig,
    T5Config,
    build_flux2_text_messages,
)
from sglang.multimodal_gen.configs.models.encoders.qwen3 import Qwen3TextConfig
from sglang.multimodal_gen.configs.models.vaes.flux import Flux2VAEConfig, FluxVAEConfig
from sglang.multimodal_gen.configs.pipeline_configs.base import (
    ImagePipelineConfig,
    pack_latents_2x2,
    shard_rotary_emb_for_sp,
)
from sglang.multimodal_gen.configs.pipeline_configs.hunyuan import (
    clip_postprocess_text,
)
from sglang.multimodal_gen.configs.sample.sampling_params import quality_allows
from sglang.multimodal_gen.configs.task_type import ModelTaskType
from sglang.multimodal_gen.runtime.distributed import (
    get_local_torch_device,
    get_sp_world_size,
)
from sglang.multimodal_gen.runtime.utils.vision import preprocess_image

# Lowercase NVFP4 repo name -> the repo that holds its config and
# non-transformer components; BFL's NVFP4 repos ship transformer weights only.
FLUX2_NVFP4_BASE_MODELS = {
    "flux.2-dev-nvfp4": "black-forest-labs/FLUX.2-dev",
    "flux.2-klein-4b-nvfp4": "black-forest-labs/FLUX.2-klein-4B",
    "flux.2-klein-9b-nvfp4": "black-forest-labs/FLUX.2-klein-9B",
    "flux.2-klein-base-4b-nvfp4": "black-forest-labs/FLUX.2-klein-base-4B",
    "flux.2-klein-base-9b-nvfp4": "black-forest-labs/FLUX.2-klein-base-9B",
}


def t5_postprocess_text(outputs: BaseEncoderOutput, _text_inputs) -> torch.Tensor:
    return outputs.last_hidden_state


@dataclass
class FluxPipelineConfig(ImagePipelineConfig):
    """Configuration for the FLUX pipeline."""

    embedded_cfg_scale: float = 3.5
    light_decoder_arch: str | None = "taef1"

    task_type: ModelTaskType = ModelTaskType.T2I

    vae_tiling: bool = False

    vae_sp: bool = False

    dit_config: DiTConfig = field(default_factory=FluxConfig)
    # VAE
    vae_config: VAEConfig = field(default_factory=FluxVAEConfig)
    vae_precision: str = "bf16"

    enable_autocast: bool = False

    # Text encoding stage
    text_encoder_configs: tuple[EncoderConfig, ...] = field(
        default_factory=lambda: (CLIPTextConfig(), T5Config())
    )

    text_encoder_precisions: tuple[str, ...] = field(
        default_factory=lambda: ("bf16", "bf16")
    )

    preprocess_text_funcs: tuple[Callable[[str], str] | None, ...] = field(
        default_factory=lambda: (None, None),
    )

    postprocess_text_funcs: tuple[Callable[[str], str], ...] = field(
        default_factory=lambda: (clip_postprocess_text, t5_postprocess_text)
    )

    text_encoder_extra_args: list[dict] = field(
        default_factory=lambda: [
            dict(
                max_length=77,
                padding="max_length",
                truncation=True,
                return_overflowing_tokens=False,
                return_length=False,
            ),
            dict(
                max_length=512,
                padding="max_length",
                truncation=True,
                return_overflowing_tokens=False,
                return_length=False,
            ),
        ]
    )

    def is_flux_v1(self) -> bool:
        return True

    def get_text_encoder_attention_mask(self, text_inputs, encoder_index):
        # Flux v1 does not use attention masks for text encoders.
        return None

    def build_text_conditioning_mask(
        self,
        text_inputs: dict,
        text_encoder_attention_mask: "torch.Tensor | None",
        prompt_embeds: "torch.Tensor",
        encoder_index: int,
    ) -> "torch.Tensor":
        """Use all-valid fixed-length masks for Flux v1 text embeddings."""
        if prompt_embeds.ndim < 2:
            raise ValueError(
                "prompt_embeds must have shape [batch, seq, ...] or [seq, ...]"
            )
        if prompt_embeds.ndim == 2:
            shape = (1, prompt_embeds.shape[0])
        else:
            shape = prompt_embeds.shape[:2]
        return torch.ones(shape, dtype=torch.bool)

    @staticmethod
    def seq_lens_from_text_conditioning_mask(mask: "torch.Tensor") -> list[int]:
        if mask.ndim != 2:
            raise ValueError("text conditioning mask must have shape [batch, seq]")
        return [int(mask.shape[1])] * int(mask.shape[0])

    def get_text_encoder_pooler_output(self, outputs, encoder_index):
        return outputs.pooler_output

    def prepare_sigmas(self, sigmas, num_inference_steps):
        return self._prepare_sigmas(sigmas, num_inference_steps)

    def get_classifier_free_guidance_scale(self, batch, guidance_scale: float) -> float:
        # true_cfg_scale is the CFG weight when given, as in diffusers FluxPipeline.
        if batch.true_cfg_scale is not None:
            return batch.true_cfg_scale
        return guidance_scale

    def prepare_latent_shape(self, batch, batch_size, num_frames):
        height = 2 * (
            batch.height // (self.vae_config.arch_config.vae_scale_factor * 2)
        )
        width = 2 * (batch.width // (self.vae_config.arch_config.vae_scale_factor * 2))
        num_channels_latents = self.dit_config.arch_config.in_channels // 4
        shape = (batch_size, num_channels_latents, height, width)
        return shape

    def maybe_pack_latents(self, latents, batch_size, batch):
        height = 2 * (
            batch.height // (self.vae_config.arch_config.vae_scale_factor * 2)
        )
        width = 2 * (batch.width // (self.vae_config.arch_config.vae_scale_factor * 2))
        num_channels_latents = self.dit_config.arch_config.in_channels // 4
        # pack latents
        return pack_latents_2x2(
            latents, batch_size, num_channels_latents, height, width
        )

    def get_pos_prompt_embeds(self, batch):
        return batch.prompt_embeds[1]

    def get_neg_prompt_embeds(self, batch):
        return batch.negative_prompt_embeds[1]

    def _prepare_latent_image_ids(self, original_height, original_width, device):
        vae_scale_factor = self.vae_config.arch_config.vae_scale_factor
        height = int(original_height) // (vae_scale_factor * 2)
        width = int(original_width) // (vae_scale_factor * 2)
        latent_image_ids = torch.zeros(height, width, 3, device=device)
        latent_image_ids[..., 1] = (
            latent_image_ids[..., 1] + torch.arange(height, device=device)[:, None]
        )
        latent_image_ids[..., 2] = (
            latent_image_ids[..., 2] + torch.arange(width, device=device)[None, :]
        )

        latent_image_id_height, latent_image_id_width, latent_image_id_channels = (
            latent_image_ids.shape
        )

        latent_image_ids = latent_image_ids.reshape(
            latent_image_id_height * latent_image_id_width, latent_image_id_channels
        )

        return latent_image_ids

    @staticmethod
    def _validate_fixed_text_seq_lens(prompt_embeds, txt_seq_lens):
        if prompt_embeds.ndim < 3:
            raise ValueError(
                "Flux text conditioning expects prompt_embeds with shape [batch, seq, dim]"
            )
        batch_size, seq_len = prompt_embeds.shape[:2]
        if len(txt_seq_lens) != batch_size:
            raise ValueError(
                f"Flux text sequence lengths have {len(txt_seq_lens)} entries, expected {batch_size}."
            )
        if any(int(seq_len_i) != seq_len for seq_len_i in txt_seq_lens):
            raise ValueError(
                "Flux currently requires fixed-length text conditioning; "
                f"got seq_lens={txt_seq_lens}, expected all {seq_len}."
            )

    def get_freqs_cis(
        self, prompt_embeds, width, height, device, rotary_emb, batch, txt_seq_lens
    ):
        self._validate_fixed_text_seq_lens(prompt_embeds, txt_seq_lens)
        txt_ids = torch.zeros(prompt_embeds.shape[1], 3, device=device)
        img_ids = self._prepare_latent_image_ids(
            original_height=height,
            original_width=width,
            device=device,
        )

        # NOTE(mick): prepare it here, to avoid unnecessary computations
        img_cos, img_sin = rotary_emb.forward(img_ids)
        img_cos = shard_rotary_emb_for_sp(img_cos)
        img_sin = shard_rotary_emb_for_sp(img_sin)

        txt_cos, txt_sin = rotary_emb.forward(txt_ids)

        cos = torch.cat([txt_cos, img_cos], dim=0).to(device=device)
        sin = torch.cat([txt_sin, img_sin], dim=0).to(device=device)
        return cos, sin

    def post_denoising_loop(self, latents, batch):
        # unpack latents for flux
        (
            latents,
            batch_size,
            channels,
            height,
            width,
        ) = self._unpad_and_unpack_latents(latents, batch)
        latents = latents.reshape(batch_size, channels // (2 * 2), height, width)
        return latents

    def prepare_pos_cond_kwargs(self, batch, device, rotary_emb, dtype):
        """Build Flux positive-conditioning kwargs from encoded text state.

        Flux v1 uses encoder index 1 (the T5 encoder) as the token stream that
        is concatenated with image tokens for rotary position embeddings. The
        text encoding stage stores per-request sequence lengths in
        batch.prompt_seq_lens; read them here instead of inferring from padded
        embeddings so grouped multi-output requests preserve their explicit
        text-conditioning contract.
        """
        txt_seq_lens = self.require_text_seq_lens(
            batch,
            1,
            negative=False,
            expected_batch_size=batch.prompt_embeds[1].shape[0],
        )
        return {
            "freqs_cis": self.get_freqs_cis(
                batch.prompt_embeds[1],
                batch.width,
                batch.height,
                device,
                rotary_emb,
                batch,
                txt_seq_lens,
            ),
            "pooled_projections": (
                batch.pooled_embeds[0] if batch.pooled_embeds else None
            ),
        } | self.prepare_control_residual_kwargs(batch, device, dtype)

    def prepare_control_residual_kwargs(self, batch, device, dtype):
        """Map ComfyUI ControlNet residuals in ``batch.extra`` to DiT kwargs.

        Residuals arrive full-length on the sender's device and dtype; move
        them to the compute dtype and shard them like the image latents.
        """
        control = (batch.extra or {}).get("comfyui_control")
        if not control:
            return {}

        # Blocks that share one residual object share one prepared tensor.
        prepared: dict[int, torch.Tensor] = {}

        def prepare_one(residual):
            residual = residual.to(device=device, dtype=dtype)
            if batch.did_sp_shard_latents:
                residual, _ = self.shard_latents_for_sp(batch, residual)
            return residual

        def prepare(residuals):
            out = []
            for residual in residuals:
                if residual is not None:
                    key = id(residual)
                    if key not in prepared:
                        prepared[key] = prepare_one(residual)
                    residual = prepared[key]
                out.append(residual)
            return out

        kwargs = {}
        if control.get("input"):
            kwargs["controlnet_block_samples"] = prepare(control["input"])
        if control.get("output"):
            kwargs["controlnet_single_block_samples"] = prepare(control["output"])
        return kwargs

    def prepare_neg_cond_kwargs(self, batch, device, rotary_emb, dtype):
        """Build Flux negative-conditioning kwargs using T5 sequence lengths."""
        txt_seq_lens = self.require_text_seq_lens(
            batch,
            1,
            negative=True,
            expected_batch_size=batch.negative_prompt_embeds[1].shape[0],
        )
        return {
            "freqs_cis": self.get_freqs_cis(
                batch.negative_prompt_embeds[1],
                batch.width,
                batch.height,
                device,
                rotary_emb,
                batch,
                txt_seq_lens,
            ),
            "pooled_projections": (
                batch.neg_pooled_embeds[0] if batch.neg_pooled_embeds else None
            ),
        }


def _prepare_latent_ids(
    latents: torch.Tensor,  # (B, C, H, W)
):
    r"""
    Generates 4D position coordinates (T, H, W, L) for latent tensors.

    Args:
        latents (torch.Tensor):
            Latent tensor of shape (B, C, H, W)

    Returns:
        torch.Tensor:
            Position IDs tensor of shape (B, H*W, 4) All batches share the same coordinate structure: T=0,
            H=[0..H-1], W=[0..W-1], L=0
    """

    batch_size, _, height, width = latents.shape

    t = torch.arange(1)  # [0] - time dimension
    h = torch.arange(height)
    w = torch.arange(width)
    layer = torch.arange(1)  # [0] - layer dimension

    # Create position IDs: (H*W, 4)
    latent_ids = torch.cartesian_prod(t, h, w, layer)

    # Expand to batch: (B, H*W, 4)
    latent_ids = latent_ids.unsqueeze(0).expand(batch_size, -1, -1)
    return latent_ids


def _unpack_latents_with_ids(
    x: torch.Tensor, x_ids: torch.Tensor
) -> list[torch.Tensor]:
    """
    using position ids to scatter tokens into place
    """
    x_list = []
    x_ids = x_ids.to(device=x.device)
    for data, pos in zip(x, x_ids):
        _, ch = data.shape  # noqa: F841
        h_ids = pos[:, 1].to(torch.int64)
        w_ids = pos[:, 2].to(torch.int64)

        h = torch.max(h_ids) + 1
        w = torch.max(w_ids) + 1

        flat_ids = h_ids * w + w_ids

        out = torch.zeros((h * w, ch), device=data.device, dtype=data.dtype)
        out.scatter_(0, flat_ids.unsqueeze(1).expand(-1, ch), data)

        # reshape from (H * W, C) to (H, W, C) and permute to (C, H, W)

        out = out.view(h, w, ch).permute(2, 0, 1)
        x_list.append(out)

    return torch.stack(x_list, dim=0)


def _patchify_latents(latents):
    batch_size, num_channels_latents, height, width = latents.shape
    latents = latents.view(
        batch_size, num_channels_latents, height // 2, 2, width // 2, 2
    )
    latents = latents.permute(0, 1, 3, 5, 2, 4)
    latents = latents.reshape(
        batch_size, num_channels_latents * 4, height // 2, width // 2
    )
    return latents


def flux2_vae_bn_stats(vae, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mean = vae.bn.running_mean.view(1, -1, 1, 1).to(like)
    variance = vae.bn.running_var.view(1, -1, 1, 1)
    std = torch.sqrt(variance + vae.config.arch_config.batch_norm_eps).to(like)
    return mean, std


def _unpatchify_latents(latents):
    batch_size, num_channels_latents, height, width = latents.shape
    latents = latents.reshape(
        batch_size, num_channels_latents // (2 * 2), 2, 2, height, width
    )
    latents = latents.permute(0, 1, 4, 2, 5, 3)
    latents = latents.reshape(
        batch_size, num_channels_latents // (2 * 2), height * 2, width * 2
    )
    return latents


def _prepare_text_ids(
    x: torch.Tensor,  # (B, L, D) or (L, D)
    t_coord: Optional[torch.Tensor] = None,
):
    B, L, _ = x.shape
    out_ids = []

    for i in range(B):
        t = torch.arange(1) if t_coord is None else t_coord[i]
        h = torch.arange(1)
        w = torch.arange(1)
        layer = torch.arange(L)

        coords = torch.cartesian_prod(t, h, w, layer)
        out_ids.append(coords)

    return torch.stack(out_ids)


def _prepare_image_ids(
    image_latents: List[torch.Tensor],  # [(1, C, H, W), (1, C, H, W), ...]
    scale: int = 10,
):
    if not isinstance(image_latents, list):
        raise ValueError(
            f"Expected `image_latents` to be a list, got {type(image_latents)}."
        )

    # create time offset for each reference image
    t_coords = [scale + scale * t for t in torch.arange(0, len(image_latents))]
    t_coords = [t.view(-1) for t in t_coords]

    image_latent_ids = []
    for x, t in zip(image_latents, t_coords):
        x = x.squeeze(0)
        _, height, width = x.shape

        x_ids = torch.cartesian_prod(
            t, torch.arange(height), torch.arange(width), torch.arange(1)
        )
        image_latent_ids.append(x_ids)

    image_latent_ids = torch.cat(image_latent_ids, dim=0)
    image_latent_ids = image_latent_ids.unsqueeze(0)

    return image_latent_ids


# Text encoder hidden states that FLUX.2 reads (hidden_states[k] is the input
# of decoder layer k). The loader drops the layers after these.
FLUX2_TEXT_ENCODER_OUTPUT_LAYERS = (10, 20, 30)
FLUX2_KLEIN_TEXT_ENCODER_OUTPUT_LAYERS = (9, 18, 27)


def _stack_text_encoder_layers(
    outputs: BaseEncoderOutput, layers: tuple[int, ...]
) -> torch.Tensor:
    out = torch.stack([outputs.hidden_states[k] for k in layers], dim=1)
    batch_size, num_channels, seq_len, hidden_dim = out.shape
    return out.permute(0, 2, 1, 3).reshape(
        batch_size, seq_len, num_channels * hidden_dim
    )


def flux2_postprocess_text(outputs: BaseEncoderOutput, _text_inputs) -> torch.Tensor:
    return _stack_text_encoder_layers(outputs, FLUX2_TEXT_ENCODER_OUTPUT_LAYERS)


def flux2_klein_postprocess_text(
    outputs: BaseEncoderOutput, _text_inputs
) -> torch.Tensor:
    return _stack_text_encoder_layers(outputs, FLUX2_KLEIN_TEXT_ENCODER_OUTPUT_LAYERS)


# Copied from diffusers.pipelines.qwenimage.pipeline_qwenimage.QwenImagePipeline._pack_latents
def flux2_pack_latents(latents):
    batch_size, num_channels, height, width = latents.shape
    latents = latents.reshape(batch_size, num_channels, height * width).permute(0, 2, 1)

    return latents


@dataclass
class Flux2PipelineConfig(FluxPipelineConfig):
    embedded_cfg_scale: float = 4.0
    light_decoder_arch: str | None = "taef2"

    task_type: ModelTaskType = ModelTaskType.TI2I

    vae_precision: str = "bf16"

    text_encoder_precisions: tuple[str, ...] = field(default_factory=lambda: ("bf16",))

    text_encoder_configs: tuple[EncoderConfig, ...] = field(
        default_factory=lambda: (Flux2MistralTextConfig(),)
    )
    preprocess_text_funcs: tuple[Callable[[str], str], ...] = field(
        default_factory=lambda: (None,),
    )

    postprocess_text_funcs: tuple[Callable[[str], str], ...] = field(
        default_factory=lambda: (flux2_postprocess_text,)
    )

    # The hidden states postprocess_text_funcs reads; the loader drops the
    # layers after them. A read-only property rather than a field, so a
    # pipeline config file cannot change the pruning without the postprocess.
    @property
    def text_encoder_output_layers(self) -> tuple[int, ...]:
        return FLUX2_TEXT_ENCODER_OUTPUT_LAYERS

    vae_config: VAEConfig = field(default_factory=Flux2VAEConfig)
    text_encoder_extra_args: list[dict] = field(
        default_factory=lambda: [
            dict(
                max_length=512,
                padding="max_length",
                truncation=True,
                return_overflowing_tokens=False,
                return_length=False,
            )
        ]
    )

    def is_flux_v1(self) -> bool:
        return False

    def get_text_encoder_attention_mask(self, text_inputs, encoder_index):
        # Flux2 uses standard attention masks (unlike Flux v1).
        return text_inputs.get("attention_mask")

    def get_text_encoder_pooler_output(self, outputs, encoder_index):
        # Flux2 does not use pooler output.
        return None

    def supports_dynamic_batching(self):
        """Allow batching for Flux2 text-only requests.

        Flux2 is a TI2I pipeline, so image-input requests are rejected by the
        scheduler's request-level batching checks.
        """
        return True

    def tokenize_prompt(self, prompts: list[str], tokenizer, tok_kwargs) -> dict:
        messages = build_flux2_text_messages(prompts)
        effective_max_length = tok_kwargs.pop("max_length", 512)
        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=False,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            # 2048 from official github repo, 512 from diffusers
            max_length=effective_max_length,
        )

        return inputs

    def prepare_latent_shape(self, batch, batch_size, num_frames):
        height = 2 * (
            batch.height // (self.vae_config.arch_config.vae_scale_factor * 2)
        )
        width = 2 * (batch.width // (self.vae_config.arch_config.vae_scale_factor * 2))
        num_channels_latents = self.dit_config.arch_config.in_channels
        shape = (batch_size, num_channels_latents, height // 2, width // 2)
        return shape

    def get_pos_prompt_embeds(self, batch):
        return batch.prompt_embeds[0]

    def get_neg_prompt_embeds(self, batch):
        return batch.negative_prompt_embeds[0]

    def calculate_condition_image_size(
        self, image, width, height
    ) -> Optional[tuple[int, int]]:
        vae_scale_factor = self.vae_config.arch_config.vae_scale_factor
        multiple_of = vae_scale_factor * 2

        target_area: int = 1024 * 1024
        if width is not None and height is not None:
            new_width, new_height = width, height
            if width * height > target_area:
                scale = math.sqrt(target_area / (width * height))
                new_width = int(width * scale)
                new_height = int(height * scale)

            # Flux requires multiples of (VAE scale 8 * Patch size 2)
            new_width = (new_width // multiple_of) * multiple_of
            new_height = (new_height // multiple_of) * multiple_of

            if new_width != width or new_height != height:
                return new_width, new_height

        return None

    def output_size_condition_image(self, images):
        # diffusers' Flux2 pipelines size the output from the first reference image.
        return images[0]

    def prepare_calculated_size(self, image):
        # An image that needs no resize still sets the output size, as in diffusers.
        return super().prepare_calculated_size(image) or (image.width, image.height)

    def preprocess_condition_image(
        self, image, target_width, target_height, vae_image_processor: VaeImageProcessor
    ):
        target_area = 1024 * 1024
        if image.mode == "RGB":
            width, height = image.size
            size = None
            if width * height > target_area:
                scale = math.sqrt(target_area / (width * height))
                width, height = int(width * scale), int(height * scale)
                size = (width, height)
            multiple = self.vae_config.arch_config.vae_scale_factor * 2
            out_w, out_h = width // multiple * multiple, height // multiple * multiple
            # Flux2 crops to the aligned canvas without a second resample
            pixels = preprocess_image(
                image,
                device=get_local_torch_device(),
                size=size,
                crop=(
                    (height - out_h) // 2,
                    (width - out_w) // 2,
                    out_h,
                    out_w,
                ),
            )
            return pixels, (out_w, out_h)
        img = image
        if image.width * image.height > target_area:
            resize_to_target_area = getattr(
                vae_image_processor, "_resize_to_target_area", None
            )
            if callable(resize_to_target_area):
                img = resize_to_target_area(image, target_area)
            else:
                scale = math.sqrt(target_area / (image.width * image.height))
                resized_width = int(image.width * scale)
                resized_height = int(image.height * scale)
                img = image.resize(
                    (resized_width, resized_height), PIL.Image.Resampling.LANCZOS
                )

        image_width, image_height = img.size
        vae_scale_factor = self.vae_config.arch_config.vae_scale_factor
        multiple_of = vae_scale_factor * 2
        image_width = (image_width // multiple_of) * multiple_of
        image_height = (image_height // multiple_of) * multiple_of
        img = vae_image_processor.preprocess(
            img, height=image_height, width=image_width, resize_mode="crop"
        )
        return img, (image_width, image_height)

    def postprocess_image_latent(self, latent_condition, batch):
        batch_size = batch.batch_size
        # latent: (1, 128, 32, 32)
        packed = self.maybe_pack_latents(
            latent_condition, None, batch
        )  # (1, 1024, 128)
        packed = packed.squeeze(0)  # (1024, 128) - remove batch dim

        # Concatenate all reference tokens along sequence dimension
        image_latents = packed.unsqueeze(0)  # (1, N*1024, 128)
        image_latents = image_latents.repeat(batch_size, 1, 1)
        return image_latents

    def prepare_condition_image_latent_ids(self, image_latents, batch):
        image_latent_ids = _prepare_image_ids(image_latents)
        image_latent_ids = image_latent_ids.repeat(batch.batch_size, 1, 1)
        batch.condition_image_latent_ids = image_latent_ids.to(get_local_torch_device())

    def get_freqs_cis(
        self, prompt_embeds, width, height, device, rotary_emb, batch, txt_seq_lens
    ):
        self._validate_fixed_text_seq_lens(prompt_embeds, txt_seq_lens)
        txt_ids = _prepare_text_ids(prompt_embeds).to(device=device)

        img_ids = batch.latent_ids
        if img_ids.ndim == 3:
            img_ids = img_ids[0]
        if txt_ids.ndim == 3:
            txt_ids = txt_ids[0]

        # NOTE(mick): prepare it here, to avoid unnecessary computations
        img_cos, img_sin = rotary_emb.forward(img_ids)
        img_cos = shard_rotary_emb_for_sp(img_cos)
        img_sin = shard_rotary_emb_for_sp(img_sin)

        if batch.image_latent is not None:
            cond_ids = batch.condition_image_latent_ids
            if cond_ids.ndim == 3:
                cond_ids = cond_ids[0]
            cond_cos, cond_sin = rotary_emb.forward(cond_ids)
            cond_cos = shard_rotary_emb_for_sp(cond_cos)
            cond_sin = shard_rotary_emb_for_sp(cond_sin)
            img_cos = torch.cat([img_cos, cond_cos], dim=0)
            img_sin = torch.cat([img_sin, cond_sin], dim=0)

        txt_cos, txt_sin = rotary_emb.forward(txt_ids)

        cos = torch.cat([txt_cos, img_cos], dim=0).to(device=device)
        sin = torch.cat([txt_sin, img_sin], dim=0).to(device=device)
        return cos, sin

    def prepare_pos_cond_kwargs(self, batch, device, rotary_emb, dtype):
        """Build Flux2 positive-conditioning kwargs from encoded text state.

        Flux2 uses encoder index 0 for the Mistral text stream. The stored
        sequence lengths are passed through to rotary-position preparation so
        grouped requests use the same text-length metadata that was produced
        during text encoding.
        """
        txt_seq_lens = self.require_text_seq_lens(
            batch,
            0,
            negative=False,
            expected_batch_size=batch.prompt_embeds[0].shape[0],
        )
        return {
            "freqs_cis": self.get_freqs_cis(
                batch.prompt_embeds[0],
                batch.width,
                batch.height,
                device,
                rotary_emb,
                batch,
                txt_seq_lens,
            )
        }

    def prepare_neg_cond_kwargs(self, batch, device, rotary_emb, dtype):
        return {}

    def maybe_pack_latents(self, latents, batch_size, batch):
        return flux2_pack_latents(latents)

    def maybe_prepare_latent_ids(self, latents):
        return _prepare_latent_ids(latents)

    def postprocess_vae_encode(self, image_latents, vae):
        # patchify
        image_latents = _patchify_latents(image_latents)
        return image_latents

    def normalize_vae_encode(self, image_latents, vae):
        if not self._check_vae_has_bn(vae):
            return None

        latents_bn_mean = vae.bn.running_mean.view(1, -1, 1, 1).to(
            image_latents.device, image_latents.dtype
        )
        latents_bn_std = torch.sqrt(
            vae.bn.running_var.view(1, -1, 1, 1)
            + self.vae_config.arch_config.batch_norm_eps
        ).to(image_latents.device, image_latents.dtype)
        return (image_latents - latents_bn_mean) / latents_bn_std

    def _check_vae_has_bn(self, vae):
        """Check if VAE has bn attribute (cached check to avoid repeated hasattr calls)."""
        if not hasattr(self, "_vae_has_bn_cache"):
            self._vae_has_bn_cache = hasattr(vae, "bn") and vae.bn is not None
        return self._vae_has_bn_cache

    def preprocess_decoding(self, latents, server_args=None, vae=None):
        """Preprocess latents before decoding.

        Dynamically adapts based on VAE type:
        - Standard Flux2 VAE (has bn): needs unpatchify (128 channels -> 32 channels)
        - Distilled VAE (no bn): keeps patchified latents (128 channels)
        """
        if vae is not None and self._check_vae_has_bn(vae):
            return _unpatchify_latents(latents)
        return latents

    def get_decode_scale_and_shift(self, device, dtype, vae):
        """Get scale and shift for decoding.

        Dynamically adapts based on VAE type:
        - Standard Flux2 VAE (has bn): uses BatchNorm statistics
        - Distilled VAE (no bn): uses scaling_factor from config
        """
        vae_arch_config = self.vae_config.arch_config

        if self._check_vae_has_bn(vae):
            # Standard Flux2 VAE: use BatchNorm statistics
            latents_bn_mean = vae.bn.running_mean.view(1, -1, 1, 1).to(device, dtype)
            latents_bn_std = torch.sqrt(
                vae.bn.running_var.view(1, -1, 1, 1) + vae_arch_config.batch_norm_eps
            ).to(device, dtype)
            return 1 / latents_bn_std, latents_bn_mean

        # Distilled VAE or unknown: use scaling_factor
        scaling_factor = (
            getattr(vae.config, "scaling_factor", None)
            if hasattr(vae, "config")
            else getattr(vae, "scaling_factor", None)
        ) or getattr(vae_arch_config, "scaling_factor", 0.13025)

        scale = torch.tensor(scaling_factor, device=device, dtype=dtype).view(
            1, 1, 1, 1
        )
        return 1 / scale, None

    def post_denoising_loop(self, latents, batch):
        latent_ids = batch.latent_ids
        latents = _unpack_latents_with_ids(latents, latent_ids)

        return latents

    def slice_noise_pred(self, noise, latents):
        # remove noise over input image
        noise = noise[:, : latents.size(1) :]
        return noise


@dataclass
class Flux2KleinPipelineConfig(Flux2PipelineConfig):
    # Klein is distilled, so no guidance embeddings
    should_use_guidance: bool = False

    text_encoder_precisions: tuple[str, ...] = field(default_factory=lambda: ("bf16",))

    text_encoder_configs: tuple[EncoderConfig, ...] = field(
        default_factory=lambda: (Qwen3TextConfig(),)
    )

    preprocess_text_funcs: tuple[Callable[[str], str] | None, ...] = field(
        default_factory=lambda: (None,),
    )

    postprocess_text_funcs: tuple[Callable[[str], str], ...] = field(
        default_factory=lambda: (flux2_klein_postprocess_text,)
    )

    @property
    def text_encoder_output_layers(self) -> tuple[int, ...]:
        return FLUX2_KLEIN_TEXT_ENCODER_OUTPUT_LAYERS

    def tokenize_prompt(self, prompts: list[str], tokenizer, tok_kwargs) -> dict:
        if prompts and isinstance(prompts[0], list):
            prompts = [p for prompt in prompts for p in prompt]

        def _apply_chat_template(prompt: str) -> str:
            messages = [{"role": "user", "content": prompt}]
            try:
                return tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                return tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )

        texts = [_apply_chat_template(prompt) for prompt in prompts]

        tok_kwargs = dict(tok_kwargs or {})
        tok_kwargs.pop("max_length", None)
        # Flux2 Klein uses max_length 512.
        max_length = 512
        padding = tok_kwargs.pop("padding", "max_length")
        truncation = tok_kwargs.pop("truncation", True)
        return_tensors = tok_kwargs.pop("return_tensors", "pt")

        return tokenizer(
            texts,
            padding=padding,
            truncation=truncation,
            max_length=max_length,
            return_tensors=return_tensors,
            **tok_kwargs,
        )


@dataclass
class Flux2KleinKVCachePipelineConfig(Flux2KleinPipelineConfig):
    """Klein KV checkpoint: fixed-timestep, isolated reference-image tokens."""

    def prepare_pos_cond_kwargs(self, batch, device, rotary_emb, dtype):
        kwargs = super().prepare_pos_cond_kwargs(batch, device, rotary_emb, dtype)
        if batch.image_latent is not None:
            if get_sp_world_size() != 1:
                raise ValueError("FLUX.2 Klein KV image editing requires SP degree 1")
            kwargs["num_ref_tokens"] = batch.image_latent.shape[1]
            # Owned by this denoising loop, including its exception/abort path.
            kwargs["reference_kv_cache"] = (
                {}
                if quality_allows(batch.sampling_params.quality, "lossless")
                else None
            )
        return kwargs

    def prepare_neg_cond_kwargs(self, batch, device, rotary_emb, dtype):
        # Klein's positive and negative text streams both use 512 positions.
        # Each CFG branch must own its cache.
        return self.prepare_pos_cond_kwargs(batch, device, rotary_emb, dtype)


@dataclass
class Flux2KleinBasePipelineConfig(Flux2KleinPipelineConfig):
    # Undistilled Klein base model, with guidance embeddings
    should_use_guidance: bool = True

    def prepare_neg_cond_kwargs(self, batch, device, rotary_emb, dtype):
        txt_seq_lens = self.require_text_seq_lens(
            batch,
            0,
            negative=True,
            expected_batch_size=batch.negative_prompt_embeds[0].shape[0],
        )
        return {
            "freqs_cis": self.get_freqs_cis(
                batch.negative_prompt_embeds[0],
                batch.width,
                batch.height,
                device,
                rotary_emb,
                batch,
                txt_seq_lens,
            )
        }


_FLUX1_SCHNELL_HF_IDS = frozenset(
    {"black-forest-labs/flux.1-schnell", "unsloth/flux.1-schnell"}
)
_FLUX1_SCHNELL_CACHE_DIRS = frozenset(
    f"models--{hf_id.replace('/', '--')}" for hf_id in _FLUX1_SCHNELL_HF_IDS
)


def _transformer_guidance_embeds(transformer_dir: str) -> bool | None:
    """guidance_embeds from a transformer's config.json; None when the config cannot be
    read or does not set the key."""
    try:
        with open(os.path.join(transformer_dir, "config.json")) as f:
            config = json.load(f)
    except (OSError, ValueError):
        return None
    return config.get("guidance_embeds") if isinstance(config, dict) else None


def _transformer_config_disables_guidance(model_path: str) -> bool:
    """Whether the checkpoint's own transformer config sets guidance_embeds to false,
    as FLUX.1-schnell's does; a missing, unreadable or malformed config does not."""
    return (
        _transformer_guidance_embeds(os.path.join(model_path, "transformer")) is False
    )


def _hub_component_repo_id(component_path: str) -> str | None:
    """The repo id a component path names on the Hub, or None for a local path (an absolute
    or existing one).

    Reading that config here would mean downloading it, so a Hub override decides by name."""
    if os.path.isabs(component_path) or os.path.exists(component_path):
        return None
    return "/".join(component_path.replace("\\", "/").split("/")[:2])


def _path_names_schnell(path: str) -> bool:
    """Whether a checkpoint path names one of the two schnell repos: the repo id as a
    suffix, or its HuggingFace cache snapshot triple."""
    lowered = os.path.normpath(path.replace("\\", "/")).lower()
    if any(
        lowered == hf_id or lowered.endswith("/" + hf_id)
        for hf_id in _FLUX1_SCHNELL_HF_IDS
    ):
        return True
    parts = lowered.split("/")
    return (
        len(parts) >= 3
        and parts[-2] == "snapshots"
        and parts[-3] in _FLUX1_SCHNELL_CACHE_DIRS
    )


def effective_transformer_is_flux1_schnell(
    model_path: str, transformer_path: str | None = None
) -> bool:
    """Whether the transformer this launch loads is FLUX.1-schnell's: a base checkpoint
    whose Hub id or local directory name is one of the two repo ids (or the cache triple)
    and whose transformer config sets guidance_embeds to false; a readable local
    ``--component-paths.transformer`` replacement by the same rule on the directory that
    holds it; a Hub override by the repo id it names (the two schnell ids, or not schnell).
    A local override whose config cannot be read leaves the decision to the base
    checkpoint, as without one; the caller establishes that the pipeline class is FLUX.1's.

    A base checkpoint's name is normalized and its config is read from the path as given, so
    a symlink followed by ``..`` reads the checkpoint the loader reads; an override's name
    comes from the directory that holds it, not from a link's target."""
    if transformer_path is not None:
        override = os.path.expanduser(transformer_path)
        override_embeds = _transformer_guidance_embeds(override)
        if override_embeds is not None:
            # A readable replacement is judged like a base checkpoint: its own config has to
            # disable guidance and the directory that holds it has to name a schnell repo.
            return override_embeds is False and _path_names_schnell(
                os.path.dirname(override.rstrip("/\\"))
            )
        repo_id = _hub_component_repo_id(override)
        if repo_id is not None:
            return repo_id.lower() in _FLUX1_SCHNELL_HF_IDS
    path = os.path.expanduser(model_path)
    if not os.path.exists(path):
        return os.path.normpath(model_path.replace("\\", "/")).lower() in (
            _FLUX1_SCHNELL_HF_IDS
        )
    return _path_names_schnell(path) and _transformer_config_disables_guidance(path)


def register():
    from sglang.multimodal_gen.configs.sample.flux import (
        Flux2KleinBaseSamplingParams,
        Flux2KleinSamplingParams,
        Flux2SamplingParams,
        FluxSamplingParams,
    )
    from sglang.multimodal_gen.registry import register_configs

    register_configs(
        sampling_param_cls=FluxSamplingParams,
        pipeline_config_cls=FluxPipelineConfig,
        hf_model_paths=[
            "black-forest-labs/FLUX.1-dev",
        ],
        model_detectors=[lambda hf_id: "flux.1" in hf_id.lower()],
    )
    register_configs(
        sampling_param_cls=Flux2KleinSamplingParams,
        pipeline_config_cls=Flux2KleinKVCachePipelineConfig,
        hf_model_paths=["black-forest-labs/FLUX.2-klein-9b-kv"],
    )
    register_configs(
        sampling_param_cls=Flux2KleinSamplingParams,
        pipeline_config_cls=Flux2KleinPipelineConfig,
        hf_model_paths=[
            "black-forest-labs/FLUX.2-klein-4B",
            "black-forest-labs/FLUX.2-klein-9B",
            "black-forest-labs/FLUX.2-klein-4b-nvfp4",
            "black-forest-labs/FLUX.2-klein-9b-nvfp4",
        ],
        model_detectors=[
            lambda hf_id: (
                ("flux.2-klein" in hf_id.lower() or "flux2-klein" in hf_id.lower())
                and "base" not in hf_id.lower()
            )
        ],
    )
    register_configs(
        sampling_param_cls=Flux2KleinBaseSamplingParams,
        pipeline_config_cls=Flux2KleinBasePipelineConfig,
        hf_model_paths=[
            "black-forest-labs/FLUX.2-klein-base-4B",
            "black-forest-labs/FLUX.2-klein-base-9B",
            "black-forest-labs/FLUX.2-klein-base-4b-nvfp4",
            "black-forest-labs/FLUX.2-klein-base-9b-nvfp4",
        ],
        model_detectors=[
            lambda hf_id: (
                ("flux.2-klein" in hf_id.lower() or "flux2-klein" in hf_id.lower())
                and "base" in hf_id.lower()
            )
        ],
    )
    register_configs(
        sampling_param_cls=Flux2SamplingParams,
        pipeline_config_cls=Flux2PipelineConfig,
        hf_model_paths=[
            "black-forest-labs/FLUX.2-dev",
            "black-forest-labs/FLUX.2-dev-NVFP4",
        ],
        model_detectors=[
            lambda hf_id: "flux.2" in hf_id.lower() and "klein" not in hf_id.lower()
        ],
    )
