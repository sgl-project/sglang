# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

import math
from dataclasses import dataclass, field
from typing import Callable

import msgspec
import torch
import torch.nn.functional as F

from sglang.multimodal_gen.configs.cfg_policy import CFGPolicy
from sglang.multimodal_gen.configs.models import DiTConfig, EncoderConfig, VAEConfig
from sglang.multimodal_gen.configs.models.dits.qwenimage import (
    QwenImageDitConfig,
    QwenImageEditPlus_2511_DitConfig,
)
from sglang.multimodal_gen.configs.models.encoders.qwen_image import Qwen2_5VLConfig
from sglang.multimodal_gen.configs.models.vaes.base import (
    get_channelwise_decode_scale_and_shift,
)
from sglang.multimodal_gen.configs.models.vaes.qwenimage import QwenImageVAEConfig
from sglang.multimodal_gen.configs.pipeline_configs.base import (
    ImagePipelineConfig,
    hidden_states_only,
    maybe_unpad_latents,
    pack_latents_2x2,
    pad_text_embeddings_with_mask,
    shard_rotary_emb_for_sp,
)
from sglang.multimodal_gen.configs.pipeline_configs.model_deployment_config import (
    ModelDeploymentConfig,
)
from sglang.multimodal_gen.configs.task_type import ModelTaskType
from sglang.multimodal_gen.runtime.distributed import get_local_torch_device
from sglang.multimodal_gen.runtime.postprocess.map_output import (
    MARIGOLD_PREDICTIONS,
    OUTPUT_BIT_DEPTHS,
    OUTPUT_CHANNELS,
    format_map_pixels,
    marigold_postprocess,
)
from sglang.multimodal_gen.runtime.utils.condition_expansion import (
    PromptToSampleBatchExpander,
)
from sglang.multimodal_gen.runtime.utils.vision import preprocess_image, resize


def _calculate_dimensions(target_area, ratio):
    width = math.sqrt(target_area * ratio)
    height = width / ratio

    width = round(width / 32) * 32
    height = round(height / 32) * 32

    return width, height, None


def _extract_masked_hidden(hidden_states: torch.Tensor, mask: torch.Tensor):
    bool_mask = mask.bool()
    valid_lengths = bool_mask.sum(dim=1)
    selected = hidden_states[bool_mask]
    split_result = torch.split(selected, valid_lengths.tolist(), dim=0)

    return split_result


def qwen_image_preprocess_text(prompt):
    prompt_template_encode = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"

    template = prompt_template_encode
    txt = template.format(prompt)
    return txt


def qwen_image_postprocess_text(
    outputs, _text_inputs, drop_idx=34, return_attention_mask=False
):
    """Postprocess Qwen text embeddings.

    Returns padded embeddings by default, or TextConditioningOutput when
    embedding-aligned masks are requested.
    """
    # squeeze the batch dim
    hidden_states = outputs.hidden_states[-1]
    split_hidden_states = _extract_masked_hidden(
        hidden_states, _text_inputs.attention_mask
    )
    split_hidden_states = [e[drop_idx:] for e in split_hidden_states]
    conditioning = pad_text_embeddings_with_mask(split_hidden_states)
    if return_attention_mask:
        return conditioning
    return conditioning.prompt_embeds


@hidden_states_only
def qwen_image_edit_postprocess_text(outputs, _text_inputs):
    return qwen_image_postprocess_text(outputs, _text_inputs, drop_idx=64)


def _normalize_prompt_list(prompt):
    return [prompt] if isinstance(prompt, str) else prompt


def _normalize_image_list(images):
    if images is None:
        return []
    return images if isinstance(images, list) else [images]


def _build_qwen_edit_image_prompt(num_images: int) -> str:
    img_prompt_template = "Picture {}: <|vision_start|><|image_pad|><|vision_end|>"
    return "".join(img_prompt_template.format(i + 1) for i in range(num_images))


def _resolve_qwen_edit_per_prompt_images(prompt_list, image_list):
    if len(prompt_list) <= 1:
        return [image_list]

    if len(image_list) <= 1:
        return [list(image_list) for _ in prompt_list]

    if len(image_list) != len(prompt_list):
        raise ValueError(
            "QwenImageEditPlus expects either one shared condition image or "
            "the same number of condition images and prompts."
        )

    return [[image] for image in image_list]


def _shard_qwen_edit_img_cache_for_sp(
    img_cache: torch.Tensor, noisy_img_seq_len: int, device: torch.device
) -> torch.Tensor:
    noisy_img_cache = shard_rotary_emb_for_sp(img_cache[:noisy_img_seq_len, :])
    condition_img_cache = shard_rotary_emb_for_sp(img_cache[noisy_img_seq_len:, :])
    return torch.cat([noisy_img_cache, condition_img_cache], dim=0).to(device=device)


def _shard_qwen_edit_freqs_cis_for_sp(freqs_cis, noisy_img_seq_len, device):
    if isinstance(freqs_cis[0], torch.Tensor) and freqs_cis[0].dim() == 2:
        img_cache, txt_cache = freqs_cis
        return (
            _shard_qwen_edit_img_cache_for_sp(img_cache, noisy_img_seq_len, device),
            txt_cache,
        )

    (img_cos, img_sin), (txt_cos, txt_sin) = freqs_cis
    return (
        (
            _shard_qwen_edit_img_cache_for_sp(img_cos, noisy_img_seq_len, device),
            _shard_qwen_edit_img_cache_for_sp(img_sin, noisy_img_seq_len, device),
        ),
        (txt_cos, txt_sin),
    )


@dataclass
class QwenImagePipelineConfig(ImagePipelineConfig):
    """Configuration for the QwenImage pipeline."""

    should_use_guidance: bool = False
    task_type: ModelTaskType = ModelTaskType.T2I

    vae_tiling: bool = False

    vae_sp: bool = False

    vae_precision: str = "bf16"

    dit_config: DiTConfig = field(default_factory=QwenImageDitConfig)
    # VAE
    vae_config: VAEConfig = field(default_factory=QwenImageVAEConfig)

    enable_autocast: bool = False

    # Text encoding stage
    text_encoder_configs: tuple[EncoderConfig, ...] = field(
        default_factory=lambda: (Qwen2_5VLConfig(),)
    )

    text_encoder_precisions: tuple[str, ...] = field(default_factory=lambda: ("bf16",))

    preprocess_text_funcs: tuple[Callable[[str], str], ...] = field(
        default_factory=lambda: (qwen_image_preprocess_text,)
    )

    postprocess_text_funcs: tuple[Callable[[str], str], ...] = field(
        default_factory=lambda: (qwen_image_postprocess_text,)
    )

    text_encoder_extra_args: list[dict] = field(
        default_factory=lambda: [
            dict(
                padding=True,
                truncation=True,
            ),
            None,
        ]
    )

    def get_model_deployment_config(self) -> ModelDeploymentConfig:
        # The 20B DiT is 38 GiB in BF16: component offload moves it onto the
        # GPU whole, so a smaller card must stream it layer by layer.
        return ModelDeploymentConfig(dit_layerwise_offload_modes=("memory",))

    def expand_conditioning_to_sample_batch(self, batch):
        expander = PromptToSampleBatchExpander.from_batch(batch)
        if expander is None:
            return batch

        for field_name in (
            "prompt_embeds",
            "negative_prompt_embeds",
            "prompt_attention_mask",
            "negative_attention_mask",
            "prompt_embeds_mask",
            "negative_prompt_embeds_mask",
            "prompt_seq_lens",
            "negative_prompt_seq_lens",
        ):
            expander.expand_field(batch, field_name)
        return batch

    def tokenize_prompt(self, prompts: list[str], tokenizer, tok_kwargs) -> dict:
        tok_kwargs.setdefault("truncation", True)

        if tok_kwargs.get("max_length") is not None:
            tok_kwargs["padding"] = "max_length"
        else:
            tok_kwargs.setdefault("max_length", 1024)
            tok_kwargs["padding"] = True
        return tokenizer(prompts, **tok_kwargs)

    def prepare_sigmas(self, sigmas, num_inference_steps):
        return self._prepare_sigmas(sigmas, num_inference_steps)

    def get_classifier_free_guidance_scale(self, batch, guidance_scale: float) -> float:
        if batch.true_cfg_scale is not None:
            return batch.true_cfg_scale
        return guidance_scale

    def postprocess_cfg_noise(
        self,
        batch,
        noise_pred: torch.Tensor,
        noise_pred_cond: torch.Tensor,
    ) -> torch.Tensor:
        # Qwen-Image follows the official diffusers true-CFG behavior:
        # after combining cond/uncond with true_cfg_scale, match the per-token norm
        # back to the conditional branch.
        cfg_scale = (
            batch.true_cfg_scale
            if batch.true_cfg_scale is not None
            else batch.guidance_scale
        )
        if (
            cfg_scale is None
            or cfg_scale <= 1.0
            or not batch.do_classifier_free_guidance
        ):
            return noise_pred

        cond_norm = torch.norm(noise_pred_cond, dim=-1, keepdim=True)
        noise_norm = torch.norm(noise_pred, dim=-1, keepdim=True).clamp_min(1e-12)
        return noise_pred * (cond_norm / noise_norm)

    def prepare_image_processor_kwargs(self, batch, neg=False):
        prompt = batch.prompt if not neg else batch.negative_prompt
        if prompt:
            prompt_template_encode = "<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, background), then explain how the user's text instruction should alter or modify the image. Generate a new image that meets the user's requirements while maintaining consistency with the original input where appropriate.<|im_end|>\n<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{}<|im_end|>\n<|im_start|>assistant\n"
            prompt_list = _normalize_prompt_list(prompt)
            txt = [
                prompt_template_encode.format(cur_prompt) for cur_prompt in prompt_list
            ]
            return dict(text=txt, padding=True)
        else:
            return {}

    def get_vae_scale_factor(self):
        return getattr(
            self.vae_config.arch_config,
            "vae_scale_factor",
            self.vae_config.get_vae_scale_factor(),
        )

    def prepare_latent_shape(self, batch, batch_size, num_frames):
        vae_scale_factor = self.get_vae_scale_factor()
        height = 2 * (batch.height // (vae_scale_factor * 2))
        width = 2 * (batch.width // (vae_scale_factor * 2))
        num_channels_latents = self.dit_config.arch_config.in_channels // 4
        shape = (batch_size, 1, num_channels_latents, height, width)
        return shape

    def maybe_pack_latents(self, latents, batch_size, batch):
        vae_scale_factor = self.get_vae_scale_factor()
        height = 2 * (batch.height // (vae_scale_factor * 2))
        width = 2 * (batch.width // (vae_scale_factor * 2))
        num_channels_latents = self.dit_config.arch_config.in_channels // 4
        # pack latents
        return pack_latents_2x2(
            latents, batch_size, num_channels_latents, height, width
        )

    def get_decode_scale_and_shift(self, device, dtype, vae):
        return get_channelwise_decode_scale_and_shift(
            self.vae_config.arch_config, device, dtype
        )

    @staticmethod
    def get_freqs_cis(img_shapes, txt_seq_lens, rotary_emb, device, dtype):
        # img_shapes: for global entire image
        img_freqs, txt_freqs = rotary_emb(img_shapes, txt_seq_lens, device=device)

        max_txt_seq_len = max(txt_seq_lens) if txt_seq_lens else 0
        txt_cache_len = int(txt_freqs.shape[0])
        if max_txt_seq_len > txt_cache_len:
            overflow = max_txt_seq_len - txt_cache_len
            raise ValueError(
                "QwenImage RoPE text cache overflow before denoising: "
                f"required_txt_seq_len={max_txt_seq_len}, txt_cache_len={txt_cache_len}, "
                f"overflow={overflow}. "
                "Please reduce the number of input images, shorten the prompt, "
                "or lower the requested resolution."
            )

        # flashinfer RoPE expects a float32 cos/sin cache concatenated on the last dim
        img_cos_half = img_freqs.real.to(dtype=torch.float32).contiguous()
        img_sin_half = img_freqs.imag.to(dtype=torch.float32).contiguous()
        txt_cos_half = txt_freqs.real.to(dtype=torch.float32).contiguous()
        txt_sin_half = txt_freqs.imag.to(dtype=torch.float32).contiguous()

        img_cos_sin_cache = torch.cat([img_cos_half, img_sin_half], dim=-1)
        txt_cos_sin_cache = torch.cat([txt_cos_half, txt_sin_half], dim=-1)
        return (img_cos_sin_cache, txt_cos_sin_cache), (img_freqs, txt_freqs)

    def prepare_rollout_cond_kwargs(self, batch, cond_kwargs, rotary_emb):
        if cond_kwargs.get("freqs_cis") is None or (
            batch is not None and not getattr(batch, "did_sp_shard_latents", True)
        ):
            return cond_kwargs
        # Edit models shard noisy and reference images separately. Rebuild both
        # cache formats in their original order, without SP padding or collectives.
        img_cache, _ = cond_kwargs["freqs_cis"]
        freqs_cis, freqs_complex = self.get_freqs_cis(
            cond_kwargs["img_shapes"],
            cond_kwargs["txt_seq_lens"],
            rotary_emb,
            img_cache.device,
            img_cache.dtype,
        )
        return dict(cond_kwargs, freqs_cis=freqs_cis, freqs_complex=freqs_complex)

    def _prepare_cond_kwargs(
        self, batch, prompt_embeds, rotary_emb, device, dtype, *, negative=False
    ):
        """Build Qwen DiT conditioning kwargs for positive or negative prompts.

        The kwargs include text lengths for RoPE construction and optional
        encoder masks for cross-attention.
        """
        batch_size = prompt_embeds[0].shape[0]
        text_seq_len = prompt_embeds[0].shape[1]
        height = batch.height
        width = batch.width
        vae_scale_factor = self.get_vae_scale_factor()

        img_shapes = [
            [
                (
                    1,
                    height // vae_scale_factor // 2,
                    width // vae_scale_factor // 2,
                )
            ]
        ] * batch_size
        txt_seq_lens, encoder_hidden_states_mask = self._prepare_text_conditioning(
            batch, 0, text_seq_len, batch_size, negative=negative
        )

        if rotary_emb is None:
            cond_kwargs = {
                "img_shapes": img_shapes,
                "txt_seq_lens": txt_seq_lens,
                "freqs_cis": None,
                "freqs_complex": None,
                "encoder_hidden_states_mask": encoder_hidden_states_mask,
            }
            return cond_kwargs

        freqs_cis, freqs_complex = self.get_freqs_cis(
            img_shapes, txt_seq_lens, rotary_emb, device, dtype
        )

        img_cache, txt_cache = freqs_cis
        img_cache = shard_rotary_emb_for_sp(img_cache)

        img_complex, txt_complex = freqs_complex
        img_complex = shard_rotary_emb_for_sp(img_complex)
        cond_kwargs = {
            "txt_seq_lens": txt_seq_lens,
            "freqs_cis": (img_cache, txt_cache),
            "freqs_complex": (img_complex, txt_complex),
            "img_shapes": img_shapes,
            "encoder_hidden_states_mask": encoder_hidden_states_mask,
        }
        return cond_kwargs

    def _prepare_text_conditioning(
        self,
        batch,
        encoder_index: int,
        text_seq_len: int,
        batch_size: int,
        *,
        negative: bool = False,
    ):
        """Return Qwen text lengths and an optional DiT attention mask.

        Single-request execution uses the full padded length. Batched execution
        uses stored per-request lengths and masks from text encoding.
        """
        if batch_size == 1:
            return [text_seq_len], None

        txt_seq_lens = self.require_text_seq_lens(
            batch, encoder_index, negative=negative, expected_batch_size=batch_size
        )
        encoder_hidden_states_mask = self._prepare_encoder_hidden_states_mask(
            batch,
            encoder_index,
            txt_seq_lens,
            text_seq_len,
            batch_size,
            negative=negative,
        )
        return txt_seq_lens, encoder_hidden_states_mask

    def _prepare_encoder_hidden_states_mask(
        self,
        batch,
        encoder_index: int,
        txt_seq_lens: list[int],
        text_seq_len: int,
        batch_size: int,
        *,
        negative: bool = False,
    ):
        """Return the text attention mask passed to the Qwen image DiT.

        Qwen image batches can contain prompts with different semantic text
        lengths after tokenization/postprocessing. The transformer still sees a
        padded `encoder_hidden_states` tensor with shape [batch, text_seq_len,
        dim], so we pass a [batch, text_seq_len] boolean mask to keep attention
        on real text tokens and ignore padding.

        If every request uses the full padded length, no mask is needed and this
        returns None. Otherwise, prefer the embedding-aligned mask stored by the
        text encoding stage. If that is unavailable, rebuild the same mask from
        `txt_seq_lens`: position j is valid for row i when
        `j < txt_seq_lens[i]`.
        """
        if all(seq_len == text_seq_len for seq_len in txt_seq_lens):
            return None

        masks_by_encoder = (
            batch.negative_prompt_embeds_mask if negative else batch.prompt_embeds_mask
        )
        if masks_by_encoder is not None and encoder_index < len(masks_by_encoder):
            mask = masks_by_encoder[encoder_index]
            if mask.shape != (batch_size, text_seq_len):
                raise ValueError(
                    "QwenImage text conditioning mask has shape "
                    f"{tuple(mask.shape)}, expected {(batch_size, text_seq_len)}."
                )
            return mask

        # TODO: cache positions by (device, text_seq_len) if this allocation shows up hot.
        positions = torch.arange(text_seq_len, device=batch.prompt_embeds[0].device)
        seq_lens = torch.tensor(
            txt_seq_lens,
            device=batch.prompt_embeds[0].device,
            dtype=torch.long,
        )
        return positions.unsqueeze(0) < seq_lens.unsqueeze(1)

    def prepare_pos_cond_kwargs(self, batch, device, rotary_emb, dtype):
        return self._prepare_cond_kwargs(
            batch, batch.prompt_embeds, rotary_emb, device, dtype, negative=False
        )

    def prepare_neg_cond_kwargs(self, batch, device, rotary_emb, dtype):
        return self._prepare_cond_kwargs(
            batch,
            batch.negative_prompt_embeds,
            rotary_emb,
            device,
            dtype,
            negative=True,
        )

    _CFG_BRANCH_KEYS = frozenset(
        (
            "encoder_hidden_states",
            "encoder_hidden_states_mask",
            "txt_seq_lens",
            "img_shapes",
            "freqs_cis",
            "freqs_complex",
        )
    )

    def batch_cfg_branch_kwargs(self, cond_kwargs, uncond_kwargs):
        # Same layout as a multi-request batch: text right-padded to the longer
        # prompt with a mask of real tokens. Both branches share img_shapes, and
        # the text RoPE table is indexed by position, so the longer branch's
        # tables serve both rows.
        if (
            cond_kwargs.keys() != uncond_kwargs.keys()
            or not self._CFG_BRANCH_KEYS - {"freqs_complex"} <= cond_kwargs.keys()
        ):
            return None
        for key in cond_kwargs.keys() - self._CFG_BRANCH_KEYS:
            a, b = cond_kwargs[key], uncond_kwargs[key]
            if a is not b and (isinstance(a, torch.Tensor) or a != b):
                return None
        if (
            cond_kwargs.get("encoder_hidden_states_mask") is not None
            or uncond_kwargs.get("encoder_hidden_states_mask") is not None
            or cond_kwargs.get("freqs_cis") is None
            or cond_kwargs.get("img_shapes") != uncond_kwargs.get("img_shapes")
            or len(cond_kwargs["img_shapes"]) != 1
        ):
            return None
        embeds = []
        for kwargs in (cond_kwargs, uncond_kwargs):
            e = kwargs.get("encoder_hidden_states")
            if isinstance(e, (list, tuple)) and len(e) == 1:
                e = e[0]
            if not isinstance(e, torch.Tensor) or e.dim() != 3 or e.shape[0] != 1:
                return None
            if list(kwargs.get("txt_seq_lens") or []) != [e.shape[1]]:
                return None
            embeds.append(e)
        lens = [e.shape[1] for e in embeds]
        max_len = max(lens)
        mask = None
        if lens[0] != lens[1]:
            mask = torch.ones(2, max_len, dtype=torch.bool, device=embeds[0].device)
            for row, n in enumerate(lens):
                mask[row, n:] = False
        longer = cond_kwargs if lens[0] >= lens[1] else uncond_kwargs
        merged = {
            k: v for k, v in cond_kwargs.items() if k not in self._CFG_BRANCH_KEYS
        }
        merged.update(
            encoder_hidden_states=torch.cat(
                [F.pad(e, (0, 0, 0, max_len - e.shape[1])) for e in embeds]
            ),
            encoder_hidden_states_mask=mask,
            txt_seq_lens=lens,
            img_shapes=cond_kwargs["img_shapes"] * 2,
            freqs_cis=longer["freqs_cis"],
        )
        if "freqs_complex" in cond_kwargs:
            merged["freqs_complex"] = longer["freqs_complex"]
        return merged

    # Estimated activation memory of one CFG row of the DiT forward, in hidden-size
    # rows per token. The extra peak of the batch-2 forward at 1024x1024 measured
    # on H200 (Qwen-Image 318 MiB, Edit-2509 636 MiB, Edit-2511 734 MiB) is 13 to
    # 15 rows; 16 covers all three.
    _CFG_ROW_ACTIVATION_ROWS_PER_TOKEN = 16

    def batch_cfg_row_bytes(self, latent_tokens, text_tokens, dtype):
        """Estimated activation bytes of one CFG row of the DiT forward."""
        hidden = self.dit_config.arch_config.hidden_size
        return (
            self._CFG_ROW_ACTIVATION_ROWS_PER_TOKEN
            * (latent_tokens + text_tokens)
            * hidden
            * dtype.itemsize
        )

    def post_denoising_loop(self, latents, batch):
        # unpack latents for qwen-image
        (
            latents,
            batch_size,
            channels,
            height,
            width,
        ) = self._unpad_and_unpack_latents(latents, batch)
        latents = latents.reshape(batch_size, channels // (2 * 2), 1, height, width)
        return latents


@dataclass
class QwenImageEditPipelineConfig(QwenImagePipelineConfig):
    """Configuration for the QwenImageEdit pipeline."""

    task_type: ModelTaskType = ModelTaskType.I2I
    postprocess_text_funcs: tuple[Callable[[str], str], ...] = field(
        default_factory=lambda: (qwen_image_edit_postprocess_text,)
    )

    def supports_sequential_multi_output_inference(self):
        # The edit stages handle one sample per forward; n > 1 runs the outputs one by one.
        return True

    def _prepare_edit_cond_kwargs(
        self, batch, prompt_embeds, rotary_emb, device, dtype, *, negative=False
    ):
        batch_size = batch.latents.shape[0]
        assert batch_size == 1
        text_seq_len = prompt_embeds[0].shape[1]
        height = batch.height
        width = batch.width
        image_size = batch.original_condition_image_size
        edit_width, edit_height, _ = _calculate_dimensions(
            1024 * 1024, image_size[0] / image_size[1]
        )
        vae_scale_factor = self.get_vae_scale_factor()

        img_shapes = [
            [
                (
                    1,
                    height // vae_scale_factor // 2,
                    width // vae_scale_factor // 2,
                ),
                (
                    1,
                    edit_height // vae_scale_factor // 2,
                    edit_width // vae_scale_factor // 2,
                ),
            ],
        ] * batch_size
        txt_seq_lens, encoder_hidden_states_mask = self._prepare_text_conditioning(
            batch, 0, text_seq_len, batch_size, negative=negative
        )

        if rotary_emb is None:
            cond_kwargs = {
                "img_shapes": img_shapes,
                "txt_seq_lens": txt_seq_lens,
                "freqs_cis": None,
                "freqs_complex": None,
                "encoder_hidden_states_mask": encoder_hidden_states_mask,
            }
            return cond_kwargs

        freqs_cis, freqs_complex = QwenImagePipelineConfig.get_freqs_cis(
            img_shapes, txt_seq_lens, rotary_emb, device, dtype
        )

        # perform sp shard on noisy image tokens
        noisy_img_seq_len = (
            1 * (height // vae_scale_factor // 2) * (width // vae_scale_factor // 2)
        )

        img_cache, txt_cache = _shard_qwen_edit_freqs_cis_for_sp(
            freqs_cis, noisy_img_seq_len, device
        )
        img_complex, txt_complex = _shard_qwen_edit_freqs_cis_for_sp(
            freqs_complex, noisy_img_seq_len, device
        )
        cond_kwargs = {
            "txt_seq_lens": txt_seq_lens,
            "freqs_cis": (img_cache, txt_cache),
            "freqs_complex": (img_complex, txt_complex),
            "img_shapes": img_shapes,
            "encoder_hidden_states_mask": encoder_hidden_states_mask,
        }
        return cond_kwargs

    def preprocess_condition_image(
        self, image, target_width, target_height, _vae_image_processor
    ):
        return resize(image, target_height, target_width, resize_mode="default"), (
            target_width,
            target_height,
        )

    def postprocess_image_latent(self, latent_condition, batch):
        batch_size = batch.batch_size
        if batch_size > latent_condition.shape[0]:
            if batch_size % latent_condition.shape[0] == 0:
                # expand init_latents for batch_size
                additional_image_per_prompt = batch_size // latent_condition.shape[0]
                image_latents = latent_condition.repeat(
                    additional_image_per_prompt, 1, 1, 1
                )
            else:
                raise ValueError(
                    f"Cannot duplicate `image` of batch size {latent_condition.shape[0]} to {batch_size} text prompts."
                )
        else:
            image_latents = latent_condition
        image_latent_height, image_latent_width = image_latents.shape[3:]
        num_channels_latents = self.dit_config.arch_config.in_channels // 4
        image_latents = pack_latents_2x2(
            image_latents,
            batch_size,
            num_channels_latents,
            image_latent_height,
            image_latent_width,
        )

        return image_latents

    def prepare_pos_cond_kwargs(self, batch, device, rotary_emb, dtype):
        return self._prepare_edit_cond_kwargs(
            batch, batch.prompt_embeds, rotary_emb, device, dtype, negative=False
        )

    def prepare_neg_cond_kwargs(self, batch, device, rotary_emb, dtype):
        return self._prepare_edit_cond_kwargs(
            batch,
            batch.negative_prompt_embeds,
            rotary_emb,
            device,
            dtype,
            negative=True,
        )

    def calculate_condition_image_size(self, image, width, height) -> tuple[int, int]:
        calculated_width, calculated_height, _ = _calculate_dimensions(
            1024 * 1024, width / height
        )
        return calculated_width, calculated_height

    def slice_noise_pred(self, noise, latents):
        # remove noise over input image
        noise = noise[:, : latents.size(1)]
        return noise


CONDITION_IMAGE_SIZE = 384 * 384
VAE_IMAGE_SIZE = 1024 * 1024


@dataclass
class QwenImageEditPlusPipelineConfig(QwenImageEditPipelineConfig):
    task_type: ModelTaskType = ModelTaskType.I2I

    def prepare_image_processor_kwargs(self, batch, neg=False) -> dict:
        prompt = batch.prompt if not neg else batch.negative_prompt
        if not prompt:
            return {}

        prompt_list = _normalize_prompt_list(prompt)
        image_list = _normalize_image_list(batch.condition_image)
        per_prompt_images = _resolve_qwen_edit_per_prompt_images(
            prompt_list, image_list
        )

        prompt_template_encode = (
            "<|im_start|>system\nDescribe the key features of the input image "
            "(color, shape, size, texture, objects, background), then explain how "
            "the user's text instruction should alter or modify the image. Generate "
            "a new image that meets the user's requirements while maintaining "
            "consistency with the original input where appropriate.<|im_end|>\n"
            "<|im_start|>user\n{}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        txt = [
            prompt_template_encode.format(
                _build_qwen_edit_image_prompt(len(prompt_images)) + prompt_text
            )
            for prompt_text, prompt_images in zip(prompt_list, per_prompt_images)
        ]

        return dict(text=txt, padding=True, per_prompt_images=per_prompt_images)

    def prepare_calculated_size(self, image):
        return self.calculate_vae_image_size(image, image.width, image.height)

    def calculate_condition_image_size(self, image, width, height) -> tuple[int, int]:
        calculated_width, calculated_height, _ = _calculate_dimensions(
            CONDITION_IMAGE_SIZE, width / height
        )
        return calculated_width, calculated_height

    def calculate_vae_image_size(self, image, width, height) -> tuple[int, int]:
        calculated_width, calculated_height, _ = _calculate_dimensions(
            VAE_IMAGE_SIZE, width / height
        )
        return calculated_width, calculated_height

    def preprocess_vae_image(self, batch, vae_image_processor):
        if not isinstance(batch.condition_image, list):
            batch.condition_image = [batch.condition_image]
        new_images = []
        vae_image_sizes = []
        for img in batch.condition_image:
            width, height = self.calculate_vae_image_size(img, img.width, img.height)
            new_images.append(
                preprocess_image(
                    img, device=get_local_torch_device(), size=(width, height)
                )
            )
            vae_image_sizes.append((width, height))
        batch.vae_image = new_images
        batch.vae_image_sizes = vae_image_sizes
        return batch

    def _prepare_edit_cond_kwargs(
        self, batch, prompt_embeds, rotary_emb, device, dtype, *, negative=False
    ):
        batch_size = batch.latents.shape[0]
        assert batch_size == 1
        text_seq_len = prompt_embeds[0].shape[1]
        height = batch.height
        width = batch.width

        vae_scale_factor = self.get_vae_scale_factor()

        img_shapes = [
            [
                (1, height // vae_scale_factor // 2, width // vae_scale_factor // 2),
                *[
                    (
                        1,
                        vae_height // vae_scale_factor // 2,
                        vae_width // vae_scale_factor // 2,
                    )
                    for vae_width, vae_height in batch.vae_image_sizes
                ],
            ],
        ] * batch_size
        txt_seq_lens, encoder_hidden_states_mask = self._prepare_text_conditioning(
            batch, 0, text_seq_len, batch_size, negative=negative
        )

        freqs_cis, freqs_complex = QwenImageEditPlusPipelineConfig.get_freqs_cis(
            img_shapes, txt_seq_lens, rotary_emb, device, dtype
        )

        # perform sp shard on noisy image tokens
        noisy_img_seq_len = (
            1 * (height // vae_scale_factor // 2) * (width // vae_scale_factor // 2)
        )

        cond_kwargs = {
            "txt_seq_lens": txt_seq_lens,
            "freqs_cis": _shard_qwen_edit_freqs_cis_for_sp(
                freqs_cis, noisy_img_seq_len, device
            ),
            "freqs_complex": _shard_qwen_edit_freqs_cis_for_sp(
                freqs_complex, noisy_img_seq_len, device
            ),
            "img_shapes": img_shapes,
            "encoder_hidden_states_mask": encoder_hidden_states_mask,
        }
        return cond_kwargs


@dataclass
class QwenImageEditPlus_2511_PipelineConfig(QwenImageEditPlusPipelineConfig):
    dit_config: DiTConfig = field(default_factory=QwenImageEditPlus_2511_DitConfig)


class TatamiPreset(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """What one Tatami LoRA needs besides its own weights."""

    # Conditioning file holding the prompt embedding.
    prompt_embeds_path: str
    # Qwen-Image VAE checkpoint whose decoder renders the map; None is the server's VAE.
    vae_weights_path: str | None = None
    marigold_prediction: str = "albedo"
    output_channels: str = "rgb"
    output_bit_depth: int = 8

    def __post_init__(self):
        for name, value, supported in (
            ("marigold_prediction", self.marigold_prediction, MARIGOLD_PREDICTIONS),
            ("output_channels", self.output_channels, OUTPUT_CHANNELS),
            ("output_bit_depth", self.output_bit_depth, OUTPUT_BIT_DEPTHS),
        ):
            if value not in supported:
                raise ValueError(
                    f"Unsupported {name} {value!r}; supported: {supported}"
                )
        if self.output_bit_depth == 16 and self.output_channels != "grayscale":
            raise ValueError(
                "output_bit_depth 16 needs output_channels 'grayscale'; "
                f"got {self.output_channels!r}"
            )


@dataclass
class QwenImageTatamiPipelineConfig(QwenImageEditPlusPipelineConfig):
    """Single-step image-to-map LoRAs for Qwen-Image-Edit (Comfy Tatami).

    The input image latent is the sample itself: no noise, no reference tokens,
    no text encoder and no CFG.
    """

    # One map per server: these fields are its preset.
    prompt_embeds_path: str | None = None
    marigold_prediction: str = "albedo"
    output_channels: str = "rgb"
    output_bit_depth: int = 8
    # Several maps per server: presets keyed by the --lora-paths name of their
    # LoRA; a request selects one with its lora field.
    presets: dict[str, TatamiPreset] = field(default_factory=dict)
    # Load every preset's LoRA at startup; otherwise a map's first request loads it.
    preload_preset_loras: bool = True

    def __post_init__(self):
        if self.presets and self.prompt_embeds_path is not None:
            raise ValueError("Set either presets or prompt_embeds_path, not both")
        self.presets = {
            name: msgspec.convert(preset, TatamiPreset)
            for name, preset in self.presets.items()
        }
        # built even without a path, so a bad single-map setting fails at startup
        single = TatamiPreset(
            prompt_embeds_path=self.prompt_embeds_path or "",
            marigold_prediction=self.marigold_prediction,
            output_channels=self.output_channels,
            output_bit_depth=self.output_bit_depth,
        )
        self._single_preset = single if self.prompt_embeds_path is not None else None

    def all_presets(self) -> tuple[TatamiPreset, ...]:
        if self.presets:
            return tuple(self.presets.values())
        return () if self._single_preset is None else (self._single_preset,)

    def preset_for(self, adapters) -> TatamiPreset:
        """The preset of the map a request's LoRA adapters select."""
        if not self.presets:
            return self._single_preset
        names = [adapter.name for adapter in adapters or ()]
        if len(names) != 1 or names[0] not in self.presets:
            raise ValueError(
                "Select one map with the request's lora field, e.g. "
                f'lora={{"name": "{next(iter(self.presets))}"}}; got '
                f"{names or 'no adapter'}, available: {sorted(self.presets)}"
            )
        return self.presets[names[0]]

    def resolve_preset(self, batch) -> TatamiPreset:
        return self.preset_for(batch.sampling_params.lora)

    def supports_dynamic_batching_for_request(self, batch) -> bool:
        # the stages run one image and one preset per forward
        return False

    def calculate_condition_image_size(self, image, width, height) -> None:
        # only the text encoder reads the resized condition image
        return None

    def calculate_vae_image_size(self, image, width, height) -> tuple[int, int]:
        multiple_of = self.get_vae_scale_factor() * 2
        return width // multiple_of * multiple_of, height // multiple_of * multiple_of

    def preprocess_vae_image(self, batch, vae_image_processor):
        images = batch.condition_image
        if len(images) != 1:
            raise ValueError(f"Expected one input image, got {len(images)}")
        image = images[0]
        # The output has the input's size unless the request asks for another one.
        explicit_fields = set(batch.extra.get("explicit_fields", []))
        size = self.calculate_vae_image_size(
            image,
            batch.width if "width" in explicit_fields else image.width,
            batch.height if "height" in explicit_fields else image.height,
        )
        batch.vae_image = [
            preprocess_image(image, device=get_local_torch_device(), size=size)
        ]
        batch.vae_image_sizes = [size]
        return batch

    def prepare_sigmas(self, sigmas, num_inference_steps):
        # The LoRAs are trained for one step at this fixed timestep.
        return [0.5] if sigmas is None else sigmas

    def prepare_pos_cond_kwargs(self, batch, device, rotary_emb, dtype):
        return self._prepare_cond_kwargs(
            batch, batch.prompt_embeds, rotary_emb, device, dtype, negative=False
        )

    def prepare_decoded_frames(self, frames):
        # The VAE decodes in bf16, whose 8-bit mantissa bands a 16-bit map
        # once the output is shifted from [-1, 1] to [0, 1].
        return frames.float()

    def postprocess_decoded_batch(self, frames, batch, server_args):
        preset = self.resolve_preset(batch)
        frames = marigold_postprocess(frames, preset.marigold_prediction)
        return format_map_pixels(
            frames, channels=preset.output_channels, bit_depth=preset.output_bit_depth
        )


@dataclass
class QwenImageLayeredPipelineConfig(QwenImageEditPipelineConfig):
    resolution: int = 640
    vae_precision: str = "bf16"
    cfg_policy: CFGPolicy = field(
        default_factory=lambda: CFGPolicy(parallel_uses_serial_arithmetic=True)
    )
    # promoting the auxiliary components regresses first-request latency
    supports_auto_residency: bool = False

    def supports_sequential_multi_output_inference(self):
        # The Layered pipeline's first stage does not split an n > 1 request, so the
        # worker must not expect one result per output.
        return False

    def batch_cfg_branch_kwargs(self, cond_kwargs, uncond_kwargs):
        # additional_t_cond holds one row and is not stacked for a batch-2 forward
        return None

    def get_model_deployment_config(self) -> ModelDeploymentConfig:
        return ModelDeploymentConfig(
            dit_layerwise_offload_modes=("memory",),
            keep_resident_min_available_gb=70,
            keep_resident_components=("text_encoder", "vae"),
        )

    def postprocess_cfg_noise(
        self,
        batch,
        noise_pred: torch.Tensor,
        noise_pred_cond: torch.Tensor,
    ) -> torch.Tensor:
        if not batch.cfg_normalize:
            return noise_pred
        return super().postprocess_cfg_noise(batch, noise_pred, noise_pred_cond)

    def _prepare_edit_cond_kwargs(
        self, batch, prompt_embeds, rotary_emb, device, dtype, *, negative=False
    ):
        batch_size = batch.latents.shape[0]
        assert batch_size == 1
        text_seq_len = prompt_embeds[0].shape[1]
        height = batch.height
        width = batch.width

        vae_scale_factor = self.get_vae_scale_factor()

        img_shapes = batch.img_shapes
        txt_seq_lens, encoder_hidden_states_mask = self._prepare_text_conditioning(
            batch, 0, text_seq_len, batch_size, negative=negative
        )

        freqs_cis, freqs_complex = QwenImageEditPlusPipelineConfig.get_freqs_cis(
            img_shapes, txt_seq_lens, rotary_emb, device, dtype
        )

        # perform sp shard on noisy image tokens
        noisy_img_seq_len = (
            1 * (height // vae_scale_factor // 2) * (width // vae_scale_factor // 2)
        )

        img_cache, txt_cache = freqs_cis
        noisy_img_cache = shard_rotary_emb_for_sp(img_cache[:noisy_img_seq_len, :])
        img_cache = torch.cat(
            [noisy_img_cache, img_cache[noisy_img_seq_len:, :]], dim=0
        ).to(device=device)

        img_complex, txt_complex = freqs_complex
        noisy_img_complex = shard_rotary_emb_for_sp(img_complex[:noisy_img_seq_len, :])
        img_complex = torch.cat(
            [noisy_img_complex, img_complex[noisy_img_seq_len:, :]], dim=0
        ).to(device=device)

        # one tensor for both CFG branches, so the DiT's modulation cache hits
        additional_t_cond = batch.extra.get("qwen_layered_t_cond")
        if additional_t_cond is None:
            additional_t_cond = torch.zeros(1, device=device, dtype=torch.long)
            batch.extra["qwen_layered_t_cond"] = additional_t_cond
        cond_kwargs = {
            "txt_seq_lens": txt_seq_lens,
            "img_shapes": img_shapes,
            "freqs_cis": (img_cache, txt_cache),
            "freqs_complex": (img_complex, txt_complex),
            "additional_t_cond": additional_t_cond,
            "encoder_hidden_states_mask": encoder_hidden_states_mask,
        }
        return cond_kwargs

    def _unpad_and_unpack_latents(self, latents, batch):
        channels = self.dit_config.arch_config.in_channels
        batch_size = latents.shape[0]

        img_shapes = batch.img_shapes
        generated_shapes = img_shapes[0][:-1] if img_shapes and img_shapes[0] else []
        if not generated_shapes:
            raise ValueError("Qwen-Image-Layered requires generated latent shapes.")
        if len({tuple(shape) for shape in generated_shapes}) != 1:
            raise ValueError(
                "Qwen-Image-Layered generated latent shapes must match, got "
                f"{generated_shapes}."
            )
        layers = len(generated_shapes)
        _, latent_height, latent_width = generated_shapes[0]
        height = 2 * int(latent_height)
        width = 2 * int(latent_width)

        latents = maybe_unpad_latents(latents, batch)
        latents = latents.view(
            batch_size, layers, height // 2, width // 2, channels // 4, 2, 2
        )
        latents = latents.permute(0, 1, 4, 2, 5, 3, 6)

        latents = latents.reshape(
            batch_size, layers, channels // (2 * 2), height, width
        )
        latents = latents.permute(0, 2, 1, 3, 4)  # (b, c, f, h, w)
        return latents, batch_size, channels, height, width

    def allow_set_num_frames(self):
        return True

    def post_denoising_loop(self, latents, batch):
        # unpack latents for qwen-image
        (
            latents,
            batch_size,
            channels,
            height,
            width,
        ) = self._unpad_and_unpack_latents(latents, batch)
        b, c, f, h, w = latents.shape
        latents = latents[:, :, 1:]  # remove the first frame as it is the origin input
        latents = latents.permute(0, 2, 1, 3, 4).view(-1, c, 1, h, w)
        # latents = latents.reshape(batch_size, channels // (2 * 2), 1, height, width)
        return latents


def register():
    from sglang.multimodal_gen.configs.sample.qwenimage import (
        QwenImage2512SamplingParams,
        QwenImageEditPlusSamplingParams,
        QwenImageLayeredSamplingParams,
        QwenImageSamplingParams,
    )
    from sglang.multimodal_gen.registry import register_configs

    register_configs(
        sampling_param_cls=QwenImageSamplingParams,
        pipeline_config_cls=QwenImagePipelineConfig,
        hf_model_paths=["Qwen/Qwen-Image", "nvidia/Qwen-Image-NVFP4"],
        model_detectors=[
            lambda hf_id: (
                "qwen-image" in hf_id.lower()
                and "edit" not in hf_id.lower()
                and "layered" not in hf_id.lower()
                and "2512" not in hf_id.lower()
                and "qwen-image-2.1" not in hf_id.lower()
            )
        ],
    )
    register_configs(
        sampling_param_cls=QwenImage2512SamplingParams,
        pipeline_config_cls=QwenImagePipelineConfig,
        hf_model_paths=["Qwen/Qwen-Image-2512"],
        model_detectors=[lambda hf_id: "qwen-image-2512" in hf_id.lower()],
    )
    register_configs(
        sampling_param_cls=QwenImageSamplingParams,
        pipeline_config_cls=QwenImageEditPipelineConfig,
        hf_model_paths=["Qwen/Qwen-Image-Edit"],
        model_detectors=[
            lambda hf_id: (
                "qwen-image-edit" in hf_id.lower()
                and "2509" not in hf_id.lower()
                and "2511" not in hf_id.lower()
            )
        ],
    )
    register_configs(
        sampling_param_cls=QwenImageEditPlusSamplingParams,
        pipeline_config_cls=QwenImageEditPlusPipelineConfig,
        hf_model_paths=["Qwen/Qwen-Image-Edit-2509"],
        model_detectors=[lambda hf_id: "qwen-image-edit-2509" in hf_id.lower()],
    )
    register_configs(
        sampling_param_cls=QwenImageEditPlusSamplingParams,
        pipeline_config_cls=QwenImageEditPlus_2511_PipelineConfig,
        hf_model_paths=["Qwen/Qwen-Image-Edit-2511"],
        model_detectors=[lambda hf_id: "qwen-image-edit-2511" in hf_id.lower()],
    )
    register_configs(
        sampling_param_cls=QwenImageLayeredSamplingParams,
        pipeline_config_cls=QwenImageLayeredPipelineConfig,
        hf_model_paths=["Qwen/Qwen-Image-Layered"],
        model_detectors=[lambda hf_id: "qwen-image-layered" in hf_id.lower()],
    )
    register_configs(
        sampling_param_cls=QwenImageEditPlusSamplingParams,
        pipeline_config_cls=QwenImageEditPlusPipelineConfig,
        hf_model_paths=[
            "FireRedTeam/FireRed-Image-Edit-1.0",
            "FireRedTeam/FireRed-Image-Edit-1.1",
        ],
    )
