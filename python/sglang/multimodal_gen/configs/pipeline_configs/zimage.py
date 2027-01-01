# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo
import math
from dataclasses import dataclass, field
from typing import Callable, ClassVar

import torch
import torch.distributed as dist

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.configs.cfg_policy import (
    CFGPolicy,
    _apply_cfg_postprocess,
)
from sglang.multimodal_gen.configs.models import DiTConfig, EncoderConfig, VAEConfig
from sglang.multimodal_gen.configs.models.dits.zimage import ZImageDitConfig
from sglang.multimodal_gen.configs.models.encoders import BaseEncoderOutput
from sglang.multimodal_gen.configs.models.encoders.qwen3 import Qwen3TextConfig
from sglang.multimodal_gen.configs.models.vaes.flux import FluxVAEConfig
from sglang.multimodal_gen.configs.pipeline_configs.base import (
    ImagePipelineConfig,
    TextConditioningOutput,
    pad_text_embeddings_with_mask,
)
from sglang.multimodal_gen.configs.pipeline_configs.model_deployment_config import (
    ModelDeploymentConfig,
)
from sglang.multimodal_gen.configs.task_type import ModelTaskType, get_request_task_type
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_sp_group,
    get_sp_parallel_rank,
    get_sp_world_size,
    get_ulysses_parallel_world_size,
)


@dataclass
class ZImageCFGPolicy(CFGPolicy):
    parallel_uses_serial_arithmetic: bool = True

    def combine(
        self, predictions, batch, cfg_scale, pipeline_config, *, cfg_parallel=False
    ):
        if len(predictions) == 1:
            return predictions[0]
        # the DiT already negates its output; match diffusers' fp32 CFG arithmetic
        pos = predictions[0].float()
        neg = predictions[1].float()
        noise_pred = pos + cfg_scale * (pos - neg)
        return _apply_cfg_postprocess(noise_pred, pos, batch, pipeline_config)


def zimage_preprocess_text(prompt: str):
    messages = [
        {"role": "user", "content": prompt},
    ]
    return messages


def zimage_postprocess_text(
    outputs: BaseEncoderOutput, _text_inputs
) -> torch.Tensor | TextConditioningOutput:
    """Return unpadded Z-Image text embeddings.

    Batched outputs return TextConditioningOutput to preserve per-prompt text
    lengths.
    """
    device = outputs.hidden_states[-2].device
    prompt_mask = _text_inputs.attention_mask.to(device).bool()
    hidden_states = outputs.hidden_states[-2]
    if hidden_states.shape[0] == 1:
        return hidden_states[0][prompt_mask[0]]

    split_hidden_states = [
        hidden_states[idx][prompt_mask[idx]] for idx in range(hidden_states.shape[0])
    ]
    return pad_text_embeddings_with_mask(split_hidden_states)


@dataclass
class ZImagePipelineConfig(ImagePipelineConfig):
    cfg_policy: CFGPolicy = field(default_factory=ZImageCFGPolicy)
    should_use_guidance: bool = False
    task_type: ModelTaskType = ModelTaskType.T2I
    supported_task_types: ClassVar[tuple[ModelTaskType, ...]] = (
        ModelTaskType.T2I,
        ModelTaskType.I2I,
    )
    dit_config: DiTConfig = field(default_factory=ZImageDitConfig)
    vae_config: VAEConfig = field(default_factory=FluxVAEConfig)
    enable_autocast: bool = False
    vae_precision: str = "bf16"
    text_encoder_precisions: tuple[str, ...] = field(default_factory=lambda: ("bf16",))
    text_encoder_configs: tuple[EncoderConfig, ...] = field(
        default_factory=lambda: (Qwen3TextConfig(),)
    )

    preprocess_text_funcs: tuple[Callable, ...] = field(
        default_factory=lambda: (zimage_preprocess_text,)
    )
    postprocess_text_funcs: tuple[Callable, ...] = field(
        default_factory=lambda: (zimage_postprocess_text,)
    )

    SEQ_LEN_MULTIPLE: int = 32
    PATCH_SIZE: int = 2
    F_PATCH_SIZE: int = 1
    _allow_unpadded_sp: bool = field(default=False, init=False, repr=False)

    def supports_dynamic_batching(self):
        return True

    def supports_dynamic_batching_for_request(self, batch) -> bool:
        return get_request_task_type(batch, self) == ModelTaskType.T2I

    def calculate_condition_image_size(self, image, width, height):
        # Resize once, to the final output size, during img2img latent preparation.
        return None

    def prepare_calculated_size(self, image):
        multiple = self.vae_config.get_vae_scale_factor() * self.PATCH_SIZE
        return max(multiple, image.width), max(multiple, image.height)

    def validate_server_args(self, server_args) -> None:
        super().validate_server_args(server_args)
        self._allow_unpadded_sp = not (
            server_args.enable_torch_compile or server_args.enable_breakable_cuda_graph
        )

    def _can_use_unpadded_sp(self, batch, *, local_seq_lens, sp_size) -> bool:
        if (
            not self._allow_unpadded_sp
            or sp_size <= 1
            or sp_size != get_ulysses_parallel_world_size()
            or torch.is_grad_enabled()
            or torch.compiler.is_compiling()
            # A trainer replays the saved denoising env with gradients enabled,
            # where the model keeps the padded layout.
            or (batch.rollout and batch.rollout_return_denoising_env)
            or batch.enable_teacache
            or batch.enable_spectrum
            or (
                batch.enable_cache_dit
                if batch.enable_cache_dit is not None
                else envs.SGLANG_CACHE_DIT_ENABLED
            )
            or len(set(local_seq_lens)) != 1
            or min(local_seq_lens) <= 0
            or sum(local_seq_lens) % self.SEQ_LEN_MULTIPLE
        ):
            return False
        caption_lens = batch.prompt_seq_lens
        if caption_lens is None:
            return False
        lengths = list(caption_lens[0])
        if batch.do_classifier_free_guidance:
            if batch.negative_prompt_seq_lens is None:
                return False
            lengths.extend(batch.negative_prompt_seq_lens[0])
        padded_lengths = {
            self._ceil_to_multiple(length, self.SEQ_LEN_MULTIPLE) for length in lengths
        }
        return (
            bool(lengths)
            and min(lengths) > 0
            and len(padded_lengths) == 1
            and (sum(local_seq_lens) + next(iter(padded_lengths))) % sp_size == 0
        )

    def supports_sequential_multi_output_inference(self):
        # The DiT pairs one caption with each latent; n > 1 runs the outputs one by one.
        return True

    def get_model_deployment_config(self) -> ModelDeploymentConfig:
        return ModelDeploymentConfig(
            keep_resident_min_available_gb=30,
            fsdp_auto_min_available_memory_gb=40,
        )

    def prepare_sigmas(self, sigmas, num_inference_steps):
        return self._prepare_sigmas(sigmas, num_inference_steps)

    def tokenize_prompt(self, prompts: list[str], tokenizer, tok_kwargs) -> dict:
        rendered_prompts = [
            tokenizer.apply_chat_template(
                prompt,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            for prompt in prompts
        ]

        effective_max_length = tok_kwargs.pop("max_length", 512)
        return tokenizer(
            rendered_prompts,
            padding="max_length",
            max_length=effective_max_length,
            truncation=True,
            return_tensors="pt",
        )

    @staticmethod
    def _ceil_to_multiple(x: int, m: int) -> int:
        if m <= 0:
            return x
        return int(math.ceil(x / m) * m)

    @staticmethod
    def _split_evenly(total: int, parts: int) -> list[int]:
        base, remainder = divmod(total, parts)
        return [base + int(rank < remainder) for rank in range(parts)]

    def _get_zimage_sp_plan(self, batch) -> dict:
        """Build an SP plan that preserves native spatial layout for Z-Image."""
        sp_size = get_sp_world_size()
        rank = get_sp_parallel_rank()

        raw_latent_shape = getattr(batch, "raw_latent_shape", None)
        if raw_latent_shape is not None and len(raw_latent_shape) >= 5:
            H = int(raw_latent_shape[3])
            W = int(raw_latent_shape[4])
        else:
            H = int(
                batch.height // self.vae_config.arch_config.spatial_compression_ratio
            )
            W = int(
                batch.width // self.vae_config.arch_config.spatial_compression_ratio
            )

        # ZImage patchifies [C, F, H, W] latents in native F/H/W order, so shard
        # native H or W directly.
        H_tok = H // self.PATCH_SIZE
        W_tok = W // self.PATCH_SIZE

        shard_options = []
        for shard_axis, axis_tok, other_tok, tie_break in (
            ("h", H_tok, W_tok, 0),
            ("w", W_tok, H_tok, 1),
        ):
            axis_sizes = self._split_evenly(axis_tok, sp_size)
            local_seq_lens = [axis_size * other_tok for axis_size in axis_sizes]
            img_seq_target = self._ceil_to_multiple(
                max(local_seq_lens), self.SEQ_LEN_MULTIPLE
            )
            image_sp_unpadded = self._can_use_unpadded_sp(
                batch, local_seq_lens=local_seq_lens, sp_size=sp_size
            )
            if image_sp_unpadded:
                img_seq_target = local_seq_lens[rank]
            total_pad_tokens = img_seq_target * sp_size - (H_tok * W_tok)
            shard_options.append(
                (
                    total_pad_tokens,
                    -axis_tok,
                    tie_break,
                    shard_axis,
                    axis_sizes,
                    img_seq_target,
                    image_sp_unpadded,
                )
            )

        _, _, _, shard_axis, axis_sizes, img_seq_target, image_sp_unpadded = min(
            shard_options
        )
        axis_start_tok = sum(axis_sizes[:rank])
        axis_local_tok = axis_sizes[rank]

        if shard_axis == "h":
            h0_tok = axis_start_tok
            w0_tok = 0
            local_h_tok = axis_local_tok
            local_w_tok = W_tok
        else:
            h0_tok = 0
            w0_tok = axis_start_tok
            local_h_tok = H_tok
            local_w_tok = axis_local_tok

        plan = {
            "sp_size": sp_size,
            "rank": rank,
            "H": H,
            "W": W,
            "H_tok": H_tok,
            "W_tok": W_tok,
            "shard_axis": shard_axis,
            "shard_sizes_tok": axis_sizes,
            "h0_tok": h0_tok,
            "w0_tok": w0_tok,
            "local_h_tok": local_h_tok,
            "local_w_tok": local_w_tok,
            "img_seq_target": img_seq_target,
            "image_sp_unpadded": image_sp_unpadded,
        }
        return plan

    def _pad_text_embed_for_dit(self, embed: torch.Tensor) -> torch.Tensor:
        target_len = self._ceil_to_multiple(embed.shape[0], self.SEQ_LEN_MULTIPLE)
        if target_len == embed.shape[0]:
            return embed
        return torch.cat([embed, embed[-1:].repeat(target_len - embed.shape[0], 1)])

    def _split_text_embeds_for_dit(self, batch, *, negative: bool = False):
        """Return per-request text tensors, trimming padded batched embeddings."""
        embeds = batch.negative_prompt_embeds if negative else batch.prompt_embeds
        if embeds is None:
            return None

        if isinstance(embeds, (list, tuple)):
            if not embeds:
                return []
            embeds = embeds[0]

        if not torch.is_tensor(embeds):
            return embeds

        if embeds.ndim == 2:
            return [self._pad_text_embed_for_dit(embeds)]

        if embeds.ndim != 3:
            raise ValueError(
                "Z-Image text embeddings must have shape [seq, dim] or [batch, seq, dim]"
            )

        seq_lens = self.require_text_seq_lens(
            batch,
            0,
            negative=negative,
            expected_batch_size=int(embeds.shape[0]),
        )
        return [
            self._pad_text_embed_for_dit(embeds[idx, :seq_len].contiguous())
            for idx, seq_len in enumerate(seq_lens)
        ]

    def _caption_rope_length(self, prompt_embeds, batch, *, negative: bool = False):
        """Return the shared caption RoPE length for current text embeddings."""
        if torch.is_tensor(prompt_embeds):
            if prompt_embeds.ndim == 2:
                return int(prompt_embeds.shape[0])
            if prompt_embeds.ndim == 3:
                seq_lens = self.require_text_seq_lens(
                    batch,
                    0,
                    negative=negative,
                    expected_batch_size=int(prompt_embeds.shape[0]),
                )
                return max(seq_lens) if seq_lens else int(prompt_embeds.shape[1])

        if isinstance(prompt_embeds, (list, tuple)) and prompt_embeds:
            first = prompt_embeds[0]
            if torch.is_tensor(first):
                if first.ndim == 3:
                    seq_lens = self.require_text_seq_lens(
                        batch,
                        0,
                        negative=negative,
                        expected_batch_size=int(first.shape[0]),
                    )
                    return max(seq_lens) if seq_lens else int(first.shape[1])
                return max(int(item.shape[0]) for item in prompt_embeds)

        raise ValueError("Unable to infer Z-Image caption length for rotary embeddings")

    def get_pos_prompt_embeds(self, batch):
        return self._split_text_embeds_for_dit(batch, negative=False)

    def get_neg_prompt_embeds(self, batch):
        return self._split_text_embeds_for_dit(batch, negative=True)

    def get_latent_dtype(self, prompt_dtype: torch.dtype) -> torch.dtype:
        # Match the official diffusers Z-Image pipeline, which samples latents in fp32
        # and keeps scheduler state in fp32.
        return torch.float32

    def shard_latents_for_sp(self, batch, latents):
        sp_size = get_sp_world_size()
        if sp_size <= 1 or latents.dim() != 5:
            return latents, False

        plan = self._get_zimage_sp_plan(batch)
        if plan["shard_axis"] == "h":
            h0 = plan["h0_tok"] * self.PATCH_SIZE
            h1 = (plan["h0_tok"] + plan["local_h_tok"]) * self.PATCH_SIZE
            return latents[:, :, :, h0:h1, :].contiguous(), True

        w0 = plan["w0_tok"] * self.PATCH_SIZE
        w1 = (plan["w0_tok"] + plan["local_w_tok"]) * self.PATCH_SIZE
        return latents[:, :, :, :, w0:w1].contiguous(), True

    def gather_latents_for_sp(self, latents, batch):
        # Gather native H/W shards by padding to a common collective shape, then crop.
        latents = latents.contiguous()
        if get_sp_world_size() <= 1 or latents.dim() not in (4, 5, 6):
            return latents

        assert batch is not None
        plan = self._get_zimage_sp_plan(batch)
        if latents.dim() == 4:
            shard_dim = 2 if plan["shard_axis"] == "h" else 3
        elif latents.dim() == 5:
            shard_dim = 3 if plan["shard_axis"] == "h" else 4
        else:
            shard_dim = 4 if plan["shard_axis"] == "h" else 5
        max_axis_tok = max(plan["shard_sizes_tok"])
        max_axis_lat = max_axis_tok * self.PATCH_SIZE

        pad_shape = list(latents.shape)
        pad_shape[shard_dim] = max_axis_lat
        padded = latents.new_zeros(pad_shape)
        axis_len = latents.shape[shard_dim]
        padded_slices = [slice(None)] * latents.dim()
        padded_slices[shard_dim] = slice(axis_len)
        padded[tuple(padded_slices)] = latents

        gathered = [torch.empty_like(padded) for _ in range(plan["sp_size"])]
        dist.all_gather(gathered, padded, group=get_sp_group().device_group)

        pieces = []
        for rank, tensor in enumerate(gathered):
            axis_lat = plan["shard_sizes_tok"][rank] * self.PATCH_SIZE
            gather_slices = [slice(None)] * latents.dim()
            gather_slices[shard_dim] = slice(axis_lat)
            pieces.append(tensor[tuple(gather_slices)])
        return torch.cat(pieces, dim=shard_dim)

    def gather_noise_pred_for_sp(self, batch, noise_pred):
        return self.gather_latents_for_sp(noise_pred, batch=batch)

    def post_denoising_loop(self, latents, batch):
        raw_latent_shape = getattr(batch, "raw_latent_shape", None)
        if raw_latent_shape is not None and latents.dim() == 5:
            latents = latents[:, :, :, : raw_latent_shape[3], : raw_latent_shape[4]]

        bs, channels, num_frames, height, width = latents.shape
        if raw_latent_shape is not None and num_frames > raw_latent_shape[2]:
            latents = latents[:, :, : raw_latent_shape[2], :, :]
            num_frames = raw_latent_shape[2]
        if num_frames != 1:
            return latents[:, :, 0, :, :]
        return latents.view(bs, channels, height, width)

    @staticmethod
    def _rope_positions(size, start, device):
        axes = [
            torch.arange(x0, x0 + span, dtype=torch.int32, device=device)
            for x0, span in zip(start, size)
        ]
        return torch.stack(torch.meshgrid(axes, indexing="ij"), dim=-1).flatten(0, 2)

    def _image_rope(self, batch, cap_len, device, rotary_emb, plan):
        """Use the same token coordinates for local shards and full trainer replay."""
        if plan is None:
            scale = (
                self.vae_config.arch_config.spatial_compression_ratio * self.PATCH_SIZE
            )
            h, w = batch.height // scale, batch.width // scale
            h0 = w0 = 0
            frames = 1 // self.F_PATCH_SIZE
            target = self._ceil_to_multiple(frames * h * w, self.SEQ_LEN_MULTIPLE)
        else:
            frames = 1
            h, w = plan["local_h_tok"], plan["local_w_tok"]
            h0, w0 = plan["h0_tok"], plan["w0_tok"]
            target = plan["img_seq_target"]

        ids = self._rope_positions((frames, h, w), (cap_len + 1, h0, w0), device)
        padding = target - ids.shape[0]
        if padding:
            ids = torch.nn.functional.pad(ids, (0, 0, 0, padding))
        return rotary_emb(ids)

    def _prepare_cond_kwargs(self, batch, device, rotary_emb, *, negative):
        if rotary_emb is None:
            raise ValueError(
                "Z-Image transformer has no `rotary_emb`. It likely loaded via the "
                "native diffusers fallback; check the load logs for the real error."
            )
        negative = negative and batch.negative_prompt_embeds is not None
        embeds = batch.negative_prompt_embeds if negative else batch.prompt_embeds
        cap_len = self._caption_rope_length(embeds[0], batch, negative=negative)
        cap_len = self._ceil_to_multiple(cap_len, self.SEQ_LEN_MULTIPLE)
        cap_ids = self._rope_positions((cap_len, 1, 1), (1, 0, 0), device)
        plan = self._get_zimage_sp_plan(batch) if get_sp_world_size() > 1 else None
        return {
            "freqs_cis": (
                rotary_emb(cap_ids),
                self._image_rope(batch, cap_len, device, rotary_emb, plan),
            ),
            "image_seq_len_target": plan["img_seq_target"] if plan else None,
            "image_sp_unpadded": plan["image_sp_unpadded"] if plan else False,
            "caption_valid_lens": torch.tensor(
                self.require_text_seq_lens(batch, 0, negative=negative),
                device=device,
                dtype=torch.long,
            ),
        }

    def prepare_pos_cond_kwargs(self, batch, device, rotary_emb, dtype):
        return self._prepare_cond_kwargs(batch, device, rotary_emb, negative=False)

    def prepare_neg_cond_kwargs(self, batch, device, rotary_emb, dtype):
        return self._prepare_cond_kwargs(batch, device, rotary_emb, negative=True)

    def prepare_rollout_cond_kwargs(self, batch, cond_kwargs, rotary_emb):
        if cond_kwargs.get("freqs_cis") is None:
            return cond_kwargs
        caption, image = cond_kwargs["freqs_cis"]
        device = caption[0].device
        shared_cap_len = caption[0].shape[0]
        sharded = getattr(batch, "did_sp_shard_latents", True)
        valid_lens = cond_kwargs.get("caption_valid_lens")
        cap_lens = (
            [
                self._ceil_to_multiple(int(length), self.SEQ_LEN_MULTIPLE)
                for length in valid_lens.tolist()
            ]
            if isinstance(valid_lens, torch.Tensor) and valid_lens.ndim == 1
            else []
        )
        mixed_caps = len(set(cap_lens)) > 1
        if not mixed_caps and not sharded:
            return cond_kwargs
        # At SP=1 the DiT replaces the shared max-length table with per-row
        # offsets; at SP>1 it keeps the shared image offset while each split
        # sample still replays with its own padded caption prefix.
        per_sample_offsets = mixed_caps and get_sp_world_size() == 1
        if not per_sample_offsets and sharded:
            # Captions are replicated. Concatenating image shards would
            # interleave rows incorrectly on width splits and keep per-rank
            # padding.
            image = self._image_rope(
                batch, shared_cap_len, device, rotary_emb, plan=None
            )
        if mixed_caps:
            tables: dict[int, tuple] = {}
            freqs_cis = []
            for cap_len in cap_lens:
                if cap_len not in tables:
                    cap_rope = (
                        caption
                        if cap_len == shared_cap_len
                        else tuple(tensor[:cap_len] for tensor in caption)
                    )
                    img_rope = (
                        self._image_rope(batch, cap_len, device, rotary_emb, plan=None)
                        if per_sample_offsets
                        else image
                    )
                    tables[cap_len] = (cap_rope, img_rope)
                freqs_cis.append(tables[cap_len])
        else:
            freqs_cis = (caption, image)
        return dict(
            cond_kwargs,
            freqs_cis=freqs_cis,
            image_seq_len_target=None,
            image_sp_unpadded=False,
        )


def register():
    from sglang.multimodal_gen.configs.sample.zimage import (
        ZImageSamplingParams,
        ZImageTurboSamplingParams,
    )
    from sglang.multimodal_gen.registry import register_configs

    register_configs(
        sampling_param_cls=ZImageTurboSamplingParams,
        pipeline_config_cls=ZImagePipelineConfig,
        hf_model_paths=[
            "Tongyi-MAI/Z-Image-Turbo",
        ],
        model_detectors=[lambda hf_id: "z-image-turbo" in hf_id.lower()],
    )
    register_configs(
        sampling_param_cls=ZImageSamplingParams,
        pipeline_config_cls=ZImagePipelineConfig,
        hf_model_paths=[
            "Tongyi-MAI/Z-Image",
        ],
        model_detectors=[
            lambda hf_id: "z-image" in hf_id.lower() and "turbo" not in hf_id.lower()
        ],
    )
