# Krea-2 (K2) pipeline config.
from dataclasses import dataclass, field

import torch
from diffusers.image_processor import VaeImageProcessor

from sglang.multimodal_gen.configs.models import DiTConfig, VAEConfig
from sglang.multimodal_gen.configs.models.dits.krea2 import Krea2DitConfig
from sglang.multimodal_gen.configs.models.vaes.base import (
    get_channelwise_decode_scale_and_shift,
)
from sglang.multimodal_gen.configs.models.vaes.qwenimage import QwenImageVAEConfig
from sglang.multimodal_gen.configs.pipeline_configs.base import ImagePipelineConfig
from sglang.multimodal_gen.configs.post_training.denoising_env import (
    register_denoising_env_args,
)
from sglang.multimodal_gen.configs.task_type import ModelTaskType
from sglang.multimodal_gen.runtime.distributed import (
    get_sp_parallel_rank,
    get_sp_world_size,
)

# Resolution-interpolation endpoints for the time-shift `mu` (reference sampler):
# mu is linear in image-token count between (min_res, 0.5) and (max_res, 1.15).
_MU_MIN_RES = 256
_MU_MAX_RES = 1280
_MU_Y1 = 0.5
_MU_Y2 = 1.15


@register_denoising_env_args(
    [
        "encoder_hidden_states",
        "pos",
        "mask",
        # The DiT ignores it but miles_diffusion's Krea-2 training reads it.
        # TODO(Rockdu): drop once that training derives its text mask from "mask".
        "encoder_hidden_states_mask",
    ]
)
@dataclass
class Krea2PipelineConfig(ImagePipelineConfig):
    """Krea-2 single-stream MMDiT, text-to-image.

    Reuses the Qwen-Image VAE (same checkpoint) and its latent pack/unpack +
    decode de-normalization. K2-specific pieces are the 3-axis joint-stream RoPE
    positions and key-padding mask (``prepare_pos_cond_kwargs``), the 4-D
    layer-stacked text conditioning (``get_pos_prompt_embeds``), and the flow
    time-shift ``mu``.
    """

    task_type: ModelTaskType = ModelTaskType.T2I
    should_use_guidance: bool = False
    enable_autocast: bool = False
    vae_tiling: bool = False
    vae_sp: bool = False
    vae_precision: str = "bf16"
    # The released Qwen3-VL text encoder is bf16 (text_encoder/config.json dtype);
    # the base loader defaults to fp32, which perturbs the conditioning embeddings.
    text_encoder_precisions: tuple[str, ...] = field(default_factory=lambda: ("bf16",))

    dit_config: DiTConfig = field(default_factory=Krea2DitConfig)
    vae_config: VAEConfig = field(default_factory=QwenImageVAEConfig)

    # Pinned time-shift mu (distilled `oss_turbo`); set None to derive from resolution.
    pinned_mu: float | None = 1.15

    def __post_init__(self):
        self.vae_scale_factor = self.vae_config.get_vae_scale_factor()
        self.image_processor = VaeImageProcessor(vae_scale_factor=self.vae_scale_factor)

    def get_vae_scale_factor(self):
        return self.vae_config.get_vae_scale_factor()

    # --- text conditioning: K2 feeds the raw layer-stacked encoder states ---
    def get_pos_prompt_embeds(self, batch):
        return batch.prompt_embeds[0]

    def get_neg_prompt_embeds(self, batch):
        return batch.negative_prompt_embeds[0]

    # --- joint-stream RoPE positions + key-padding mask ---
    def _build_pos_and_mask(self, context, text_mask, batch, device):
        b, txt_len = context.shape[0], context.shape[1]
        patch = self.dit_config.arch_config.patch
        vsf = self.get_vae_scale_factor()
        h_tok = int(batch.height) // vsf // patch
        w_tok = int(batch.width) // vsf // patch

        img_ids = torch.zeros(h_tok, w_tok, 3, device=device)
        img_ids[..., 1] = torch.arange(h_tok, device=device)[:, None]
        img_ids[..., 2] = torch.arange(w_tok, device=device)[None, :]
        img_pos = img_ids.reshape(h_tok * w_tok, 3).unsqueeze(0).expand(b, -1, -1)
        txt_pos = torch.zeros(b, txt_len, 3, device=device)

        sp_world_size = get_sp_world_size()
        if sp_world_size > 1:
            # Shard the image RoPE positions to match the denoise stage's latent
            # sharding; the text prefix stays replicated (kept out of the all-to-all
            # via num_replicated_prefix). The masked path is incompatible with
            # replicated-prefix, so ragged multi-prompt batches aren't supported.
            if text_mask is not None and not bool(text_mask.all()):
                raise ValueError(
                    "Krea-2 sequence parallelism does not support ragged/padded "
                    "multi-prompt batches; use a single prompt or --tp-size."
                )
            img_pos = self._shard_img_pos_for_sp(img_pos, sp_world_size)
            return {"pos": torch.cat([txt_pos, img_pos], dim=1), "mask": None}

        pos = torch.cat([txt_pos, img_pos], dim=1)
        # decided once per request: a mask check in every forward syncs each step
        if text_mask is None or bool(text_mask.all()):
            return {"pos": pos, "mask": None}
        img_mask = torch.ones(b, h_tok * w_tok, dtype=torch.bool, device=device)
        txt_mask = text_mask.to(device=device).bool()
        mask = torch.cat([txt_mask, img_mask], dim=1)
        return {"pos": pos, "mask": mask}

    @staticmethod
    def _shard_img_pos_for_sp(img_pos, sp_world_size):
        # This rank's contiguous image-position slice, padded to a multiple of
        # sp_world_size (mirrors the latent sharder).
        s = img_pos.shape[1]
        if s % sp_world_size != 0:
            pad = img_pos[:, -1:].repeat(1, sp_world_size - (s % sp_world_size), 1)
            img_pos = torch.cat([img_pos, pad], dim=1)
        local = img_pos.shape[1] // sp_world_size
        rank = get_sp_parallel_rank()
        return img_pos[:, rank * local : (rank + 1) * local]

    def prepare_pos_cond_kwargs(self, batch, device, rotary_emb, dtype):
        text_mask = batch.prompt_embeds_mask[0] if batch.prompt_embeds_mask else None
        return self._build_pos_and_mask(
            batch.prompt_embeds[0], text_mask, batch, device
        )

    def prepare_neg_cond_kwargs(self, batch, device, rotary_emb, dtype):
        text_mask = (
            batch.negative_prompt_embeds_mask[0]
            if batch.negative_prompt_embeds_mask
            else None
        )
        return self._build_pos_and_mask(
            batch.negative_prompt_embeds[0], text_mask, batch, device
        )

    # --- timestep shift ---
    def compute_mu(self, image_seq_len: int) -> float:
        if self.pinned_mu is not None:
            return self.pinned_mu
        patch = self.dit_config.arch_config.patch
        vsf = self.get_vae_scale_factor()
        x1 = (_MU_MIN_RES // (vsf * patch)) ** 2
        x2 = (_MU_MAX_RES // (vsf * patch)) ** 2
        slope = (_MU_Y2 - _MU_Y1) / (x2 - x1)
        return slope * image_seq_len + (_MU_Y1 - slope * x1)

    def prepare_sigmas(self, sigmas, num_inference_steps):
        return self._prepare_sigmas(sigmas, num_inference_steps)

    # --- VAE decode (same as Qwen-Image: latents * std + mean) ---
    def get_decode_scale_and_shift(self, device, dtype, vae):
        return get_channelwise_decode_scale_and_shift(
            self.vae_config.arch_config, device, dtype
        )

    def post_denoising_loop(self, latents, batch):
        latents, batch_size, channels, height, width = self._unpad_and_unpack_latents(
            latents, batch
        )
        latents = latents.reshape(batch_size, channels // (2 * 2), 1, height, width)
        return latents


def register():
    from sglang.multimodal_gen.configs.sample.krea2 import (
        Krea2SamplingParams,
    )
    from sglang.multimodal_gen.registry import register_configs

    register_configs(
        sampling_param_cls=Krea2SamplingParams,
        pipeline_config_cls=Krea2PipelineConfig,
        hf_model_paths=["krea/Krea-2"],
        model_detectors=[lambda hf_id: "krea-2" in hf_id.lower()],
    )
