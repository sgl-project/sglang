import dataclasses
import math
from collections import OrderedDict
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import msgspec
import torch
from diffusers.utils.torch_utils import randn_tensor
from torch.distributed.tensor import DTensor

from sglang.multimodal_gen.configs.pipeline_configs.ltx_2 import (
    is_ltx23_native_variant,
)
from sglang.multimodal_gen.configs.sample.sampling_params import quality_allows
from sglang.multimodal_gen.runtime.distributed import (
    get_local_torch_device,
    get_sp_world_size,
)
from sglang.multimodal_gen.runtime.distributed.communication_op import (
    cfg_model_parallel_all_reduce,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_classifier_free_guidance_rank,
    get_classifier_free_guidance_world_size,
)
from sglang.multimodal_gen.runtime.layers.linear import LinearBase
from sglang.multimodal_gen.runtime.layers.lora.linear import BaseLayerWithLoRA
from sglang.multimodal_gen.runtime.layers.quantization.weight_only_fp8 import (
    WeightOnlyFP8Linear,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    is_layerwise_offloaded_module,
)
from sglang.multimodal_gen.runtime.pipelines_core.diffusion_scheduler_utils import (
    clone_scheduler_runtime,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import (
    StageParallelismType,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
    DenoisingContext,
    DenoisingStage,
    DenoisingStepState,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.validators import (
    StageValidators as V,
)
from sglang.multimodal_gen.runtime.platforms import (
    current_platform,
)
from sglang.multimodal_gen.runtime.post_training.rollout_hooks import (
    rollout_step_kwargs,
)
from sglang.multimodal_gen.runtime.server_args import (
    ServerArgs,
    is_ltx2_two_stage_pipeline_name,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

LTX23_RES2S_STEP_NOISE_SEED = -1
LTX23_RES2S_SUBSTEP_NOISE_SEED = 9999
# Req.extra key for IC-LoRA references: packed clean "latents", per-reference
# latent "grids" (frames, height, width) and "downscale_factors".
LTX2_REFERENCE_KEY = "ltx2_reference"


class _PhaseLoRABCGState(msgspec.Struct, frozen=True):
    """LoRA forward-branch and backing weight storage snapshot for BCG replay checks."""

    base_only: bool
    reason: str | None
    storage: tuple[tuple, ...]
    dynamic_state: tuple[tuple, ...]


_LORA_WRAPPABLE_LINEAR_TYPES = (LinearBase, torch.nn.Linear, WeightOnlyFP8Linear)


def _tensor_storage_id(tensor: torch.Tensor | None) -> int | None:
    if tensor is None:
        return None
    data = tensor.data
    return id(data) if isinstance(data, DTensor) else data.data_ptr()


def _linear_weight_storage_entry(module: torch.nn.Module) -> tuple | None:
    weight = module._parameters.get("weight")
    if weight is None:
        weight = module._buffers.get("weight")
    if not isinstance(weight, torch.Tensor):
        return None
    weight_data = weight.data
    if isinstance(weight, DTensor):
        return (id(module), id(weight_data))
    return (
        id(module),
        weight_data.data_ptr(),
        tuple(weight_data.shape),
        tuple(weight_data.stride()),
        weight_data.dtype,
        weight_data.device,
    )


def _lora_layer_bcg_incompatibility_reason(module: BaseLayerWithLoRA) -> str | None:
    weight = module.weight
    if isinstance(weight, DTensor):
        return "FSDP DTensor weights do not merge in place"
    if not module.disable_lora and module.has_lora_output_offset:
        return "LoRA output offsets are active"
    if not module.disable_lora and not module.merged:
        return "dynamic (unmerged) LoRA is active"
    if not module.can_merge_base_weight:
        return "base weights cannot be merged in place"
    if weight.data.is_inference():
        return "inference-mode weight storage cannot be updated in place"
    if vars(module.base_layer).get("_packed_weight_cpu") is not None:
        return "offloaded CPU weight view is active"
    return None


def _lora_layer_dynamic_state(module: BaseLayerWithLoRA) -> tuple:
    active_entries = (
        tuple(
            (
                _tensor_storage_id(lora_a),
                _tensor_storage_id(lora_b),
                strength,
                rank,
                alpha,
                _tensor_storage_id(offset),
            )
            for lora_a, lora_b, _path, strength, rank, alpha, offset in module._active_lora_list()
        )
        if not module.disable_lora
        else ()
    )
    return (
        module.disable_lora,
        module.merged,
        module.has_lora_output_offset,
        active_entries,
    )


def _inspect_phase_lora_bcg_state(model: torch.nn.Module) -> _PhaseLoRABCGState:
    if is_layerwise_offloaded_module(model):
        return _PhaseLoRABCGState(
            base_only=False,
            reason="layerwise offload rebinds weight storage",
            storage=(),
            dynamic_state=(),
        )

    reason: str | None = None
    storage: list[tuple] = []
    dynamic_state: list[tuple] = []
    for module in model.modules():
        if isinstance(module, _LORA_WRAPPABLE_LINEAR_TYPES):
            entry = _linear_weight_storage_entry(module)
            if entry is not None:
                storage.append(entry)
        elif isinstance(module, BaseLayerWithLoRA):
            if reason is None:
                reason = _lora_layer_bcg_incompatibility_reason(module)
            dynamic_state.append(_lora_layer_dynamic_state(module))

    return _PhaseLoRABCGState(
        base_only=reason is None,
        reason=reason,
        storage=tuple(storage),
        dynamic_state=tuple(dynamic_state),
    )


@dataclass(slots=True)
class LTX2DenoisingContext(DenoisingContext):
    """Loop-scoped denoising state for joint LTX-2 video and audio generation."""

    audio_latents: torch.Tensor | None = None
    audio_scheduler: object | None = None
    is_ltx23_variant: bool = False
    use_ltx23_legacy_one_stage: bool = False
    replicate_audio_for_sp: bool = False
    stage: str = "one_stage"
    latent_num_frames_for_model: int = 0
    latent_height: int = 0
    latent_width: int = 0
    denoise_mask: torch.Tensor | None = None
    clean_latent: torch.Tensor | None = None
    last_denoised_video: torch.Tensor | None = None
    last_denoised_audio: torch.Tensor | None = None
    trajectory_audio_latents: list[torch.Tensor] = field(default_factory=list)
    use_native_hq_res2s_sde_noise: bool = False
    use_ltx23_hq_timestep_semantics: bool = False
    res2s_step_noise_generator: torch.Generator | None = None
    res2s_substep_noise_generator: torch.Generator | None = None
    # fp32 copies of scheduler.sigmas taken once per loop, so steps never sync on them
    sigmas_host: torch.Tensor | None = None
    sigmas_device: torch.Tensor | None = None
    # key of the prompt K/V the DiT projected for this loop (prepare_prompt_kv)
    prompt_kv_key: tuple[int, ...] | None = None


@dataclass(slots=True)
class LTX2ModelInputs:
    latent_model_input: torch.Tensor
    audio_latent_model_input: torch.Tensor
    audio_num_frames_latent: int
    video_coords: torch.Tensor | None
    audio_coords: torch.Tensor | None
    timestep_video: torch.Tensor
    timestep_audio: torch.Tensor
    prompt_timestep_video: torch.Tensor | None
    prompt_timestep_audio: torch.Tensor | None
    video_self_attention_mask: torch.Tensor | None
    audio_self_attention_mask: torch.Tensor | None
    a2v_cross_attention_mask: torch.Tensor | None
    v2a_cross_attention_mask: torch.Tensor | None


@dataclass(slots=True)
class LTX2GuidancePassSpec:
    name: str
    encoder_hidden_states: torch.Tensor
    audio_encoder_hidden_states: torch.Tensor
    encoder_attention_mask: torch.Tensor | None
    skip_video_self_attn_blocks: tuple[int, ...] = ()
    skip_audio_self_attn_blocks: tuple[int, ...] = ()
    disable_a2v_cross_attn: bool = False
    disable_v2a_cross_attn: bool = False


def _prepare_ltx2_rope_coords_for_bcg(
    *,
    enabled: bool,
    current_model,
    latent_model_input: torch.Tensor,
    audio_latent_model_input: torch.Tensor,
    video_coords: torch.Tensor | None,
    audio_coords: torch.Tensor | None,
    num_frames: int,
    video_start_frame: int,
    height: int,
    width: int,
    audio_num_frames: int,
    fps: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Build missing LTX-2 RoPE coordinates before CUDA graph capture.

    The legacy LTX-2.3 one-stage path normally builds these tensors inside the
    model forward. That performs an unpinned host-to-device copy, which CUDA
    graph capture rejects. Preparing the same coordinates before entering the
    graph preserves the eager values and makes both legacy and two-stage LTX
    forwards capturable.
    """
    if not enabled:
        return video_coords, audio_coords
    if video_coords is None:
        video_coords = current_model.rope.prepare_video_coords(
            batch_size=int(latent_model_input.shape[0]),
            num_frames=num_frames,
            height=height,
            width=width,
            device=latent_model_input.device,
            fps=fps,
            start_frame=video_start_frame,
        )
    if audio_coords is None:
        audio_coords = current_model.audio_rope.prepare_audio_coords(
            batch_size=int(audio_latent_model_input.shape[0]),
            num_frames=audio_num_frames,
            device=audio_latent_model_input.device,
        )
    return video_coords, audio_coords


class LTX2DenoisingStage(DenoisingStage):
    """
    LTX-2 specific denoising stage that handles joint video and audio generation.
    """

    _LTX2_BATCH_REPEATABLE_KWARG_KEYS = (
        "hidden_states",
        "audio_hidden_states",
        "timestep",
        "audio_timestep",
        "prompt_timestep",
        "audio_prompt_timestep",
        "video_coords",
        "audio_coords",
        "video_self_attention_mask",
        "audio_self_attention_mask",
        "a2v_cross_attention_mask",
        "v2a_cross_attention_mask",
        "encoder_attention_mask",
        "audio_encoder_attention_mask",
    )

    _phase_lora_bcg_bypass_reason: str | None = None
    _bcg_captured_phase_lora_states: (
        dict[tuple[int, str], _PhaseLoRABCGState] | None
    ) = None
    _phase_lora_bcg_bypass_logged: set[tuple[str, str]] | None = None

    def __init__(
        self,
        transformer,
        scheduler,
        vae=None,
        *,
        sampler_name: str = "euler",
        **kwargs,
    ):
        super().__init__(
            transformer=transformer, scheduler=scheduler, vae=vae, **kwargs
        )
        self.sampler_name = sampler_name
        # set per request by _prepare_denoising_loop before the cache-dit hook
        self._disable_cache_dit_for_request = False
        self._phase_lora_bcg_bypass_reason = None
        self._bcg_captured_phase_lora_states = {}
        self._phase_lora_bcg_bypass_logged = set()
        self._ltx2_coords_cache: OrderedDict[
            tuple, tuple[torch.Tensor | None, torch.Tensor | None]
        ] = OrderedDict()
        self._ltx2_coords_cache_max_entries = 4

    @staticmethod
    def _randn_like_with_batch_generators(
        reference_tensor: torch.Tensor, batch: Req
    ) -> torch.Tensor:
        generator = getattr(batch, "generator", None)
        if isinstance(generator, list):
            bsz = int(reference_tensor.shape[0])
            valid_generators = [g for g in generator if isinstance(g, torch.Generator)]
            if len(valid_generators) == 1:
                generator = valid_generators[0]
            elif len(valid_generators) >= bsz:
                generator = valid_generators[:bsz]
            else:
                generator = None
        elif not isinstance(generator, torch.Generator):
            generator = None

        return randn_tensor(
            reference_tensor.shape,
            generator=generator,
            device=reference_tensor.device,
            dtype=reference_tensor.dtype,
        )

    @property
    def parallelism_type(self) -> StageParallelismType:
        if self.server_args.enable_cfg_parallel:
            return StageParallelismType.CFG_PARALLEL
        return StageParallelismType.REPLICATED

    def cfg_parallel_local_batch_fields(
        self, batch: Req, server_args: ServerArgs
    ) -> tuple[str, ...]:
        if is_ltx23_native_variant(server_args.pipeline_config.vae_config.arch_config):
            return ("latents", "audio_latents")
        return ()

    @staticmethod
    def _combine_cfg_parallel_av(
        video: torch.Tensor,
        audio: torch.Tensor,
        guidance_scale: float,
        cfg_rank: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """All-reduce video and audio predictions across CFG ranks.

        Rank 0 (cond) contributes ``guidance_scale * pred``.
        Rank 1 (uncond) contributes ``(1 - guidance_scale) * pred``.
        Higher CFG ranks, if configured for multi-pass guidance, contribute
        zeros on the two-branch path.
        The sum reconstructs ``uncond + guidance_scale * (cond - uncond)``.
        """
        if cfg_rank == 0:
            video_partial = guidance_scale * video
            audio_partial = guidance_scale * audio
        elif cfg_rank == 1:
            video_partial = (1.0 - guidance_scale) * video
            audio_partial = (1.0 - guidance_scale) * audio
        else:
            video_partial = torch.zeros_like(video)
            audio_partial = torch.zeros_like(audio)
        return (
            cfg_model_parallel_all_reduce(video_partial),
            cfg_model_parallel_all_reduce(audio_partial),
        )

    @staticmethod
    def _get_video_latent_num_frames_for_model(
        batch: Req, server_args: ServerArgs, latents: torch.Tensor
    ) -> int:
        """Return the latent-frame length the DiT model should see.

        - If video latents were time-sharded for SP and are packed as token latents
          ([B, S, D]), the model only sees the local shard and must use the local
          latent-frame count (stored on the batch during SP sharding).
        - Otherwise, fall back to the global latent-frame count inferred from the
          requested output frames and the VAE temporal compression ratio.
        """
        did_sp_shard = bool(getattr(batch, "did_sp_shard_latents", False))
        is_token_latents = isinstance(latents, torch.Tensor) and latents.ndim == 3

        if did_sp_shard and is_token_latents:
            if not hasattr(batch, "sp_video_latent_num_frames"):
                raise ValueError(
                    "SP-sharded LTX2 token latents require `batch.sp_video_latent_num_frames` "
                    "to be set by `LTX2PipelineConfig.shard_latents_for_sp()`."
                )
            return int(batch.sp_video_latent_num_frames)

        pc = server_args.pipeline_config
        return int(
            (batch.num_frames - 1)
            // int(pc.vae_config.arch_config.temporal_compression_ratio)
            + 1
        )

    @staticmethod
    def _truncate_sp_padded_token_latents(
        batch: Req, latents: torch.Tensor
    ) -> torch.Tensor:
        """Remove token padding introduced by SP time-sharding (if applicable)."""
        did_sp_shard = bool(getattr(batch, "did_sp_shard_latents", False))
        if not did_sp_shard or not (
            isinstance(latents, torch.Tensor) and latents.ndim == 3
        ):
            return latents

        raw_shape = getattr(batch, "raw_latent_shape", None)
        if not (isinstance(raw_shape, tuple) and len(raw_shape) == 3):
            return latents

        orig_s = int(raw_shape[1])
        cur_s = int(latents.shape[1])
        if cur_s == orig_s:
            return latents
        if cur_s < orig_s:
            raise ValueError(
                f"Unexpected gathered token-latents seq_len {cur_s} < original seq_len {orig_s}."
            )
        return latents[:, :orig_s, :].contiguous()

    def _cache_dit_requested_for_batch(self, batch: Req) -> bool:
        """TI2V requests must not cache stale activations; reporting "not
        requested" lets the base stage unmount hooks a prior request left."""
        if self._disable_cache_dit_for_request:
            return False
        return super()._cache_dit_requested_for_batch(batch)

    def _get_ltx2_stage1_guider_params(
        self, batch: Req, stage: str
    ) -> dict[str, object] | None:
        if stage != "stage1":
            return None
        return batch.extra.get("ltx2_stage1_guider_params")

    @staticmethod
    def _ltx2_should_skip_step(step_index: int, skip_step: int) -> bool:
        if skip_step == 0:
            return False
        return step_index % (skip_step + 1) != 0

    @staticmethod
    def _ltx2_sp_whole_latent_gathers(batch: Req, server_args: ServerArgs):
        video_gather = audio_gather = None
        if getattr(batch, "did_sp_shard_latents", False):
            video_gather = lambda t: (
                server_args.pipeline_config.gather_noise_pred_for_sp(batch, t)
            )
        if getattr(batch, "did_sp_shard_audio_latents", False):
            audio_gather = lambda t: (
                server_args.pipeline_config.gather_audio_latents_for_sp(t, batch)
            )
        return video_gather, audio_gather

    @staticmethod
    def _ltx2_apply_rescale(
        cond: torch.Tensor,
        pred: torch.Tensor,
        rescale_scale: float,
        gather: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if rescale_scale == 0.0:
            return pred
        # The std is over the whole latent; under SP each rank holds only a slice.
        if gather is None:
            factor = cond.std() / pred.std()
        else:
            factor = gather(cond).std() / gather(pred).std()
        factor = rescale_scale * factor + (1.0 - rescale_scale)
        return pred * factor

    @classmethod
    def _ltx2_combine_guided_x0_parallel_av(
        cls,
        *,
        video_latents: torch.Tensor,
        audio_latents: torch.Tensor,
        local_video_velocities: dict[str, torch.Tensor],
        local_audio_velocities: dict[str, torch.Tensor],
        video_sigma: float | torch.Tensor,
        audio_sigma: float | torch.Tensor,
        video_cfg_scale: float,
        video_stg_scale: float,
        video_rescale_scale: float,
        video_modality_scale: float,
        audio_cfg_scale: float,
        audio_stg_scale: float,
        audio_rescale_scale: float,
        audio_modality_scale: float,
        video_gather: Callable[[torch.Tensor], torch.Tensor] | None = None,
        audio_gather: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct CFG branches once for both modalities before guider math."""
        first_video_velocity = next(iter(local_video_velocities.values()))
        first_audio_velocity = next(iter(local_audio_velocities.values()))
        video_template = cls._ltx2_velocity_to_x0(
            video_latents, first_video_velocity, video_sigma
        )
        audio_template = cls._ltx2_velocity_to_x0(
            audio_latents, first_audio_velocity, audio_sigma
        )
        video_numel = video_template.numel()
        branches: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

        for name in ("cond", "neg", "perturbed", "modality"):
            if name in local_video_velocities:
                local_video = cls._ltx2_velocity_to_x0(
                    video_latents, local_video_velocities[name], video_sigma
                )
                local_audio = cls._ltx2_velocity_to_x0(
                    audio_latents, local_audio_velocities[name], audio_sigma
                )
            else:
                local_video = torch.zeros_like(video_template)
                local_audio = torch.zeros_like(audio_template)
            flat = torch.cat((local_video.reshape(-1), local_audio.reshape(-1)))
            flat = cfg_model_parallel_all_reduce(flat)
            branches[name] = (
                flat[:video_numel].reshape_as(video_template),
                flat[video_numel:].reshape_as(audio_template),
            )

        # folding the coefficients changes bf16 rounding and drifts from single-GPU
        guided_video = cls._ltx2_calculate_guided_x0(
            cond=branches["cond"][0],
            uncond_text=branches["neg"][0],
            uncond_perturbed=branches["perturbed"][0],
            uncond_modality=branches["modality"][0],
            cfg_scale=video_cfg_scale,
            stg_scale=video_stg_scale,
            rescale_scale=video_rescale_scale,
            modality_scale=video_modality_scale,
            gather=video_gather,
        )
        guided_audio = cls._ltx2_calculate_guided_x0(
            cond=branches["cond"][1],
            uncond_text=branches["neg"][1],
            uncond_perturbed=branches["perturbed"][1],
            uncond_modality=branches["modality"][1],
            cfg_scale=audio_cfg_scale,
            stg_scale=audio_stg_scale,
            rescale_scale=audio_rescale_scale,
            modality_scale=audio_modality_scale,
            gather=audio_gather,
        )
        return guided_video, guided_audio

    @staticmethod
    def _ltx2_channelwise_normalize(noise: torch.Tensor) -> torch.Tensor:
        return noise.sub_(noise.mean(dim=(-2, -1), keepdim=True)).div_(
            noise.std(dim=(-2, -1), keepdim=True)
        )

    @classmethod
    def _ltx2_res2s_new_noise(
        cls,
        reference_tensor: torch.Tensor,
        generator: torch.Generator,
    ) -> torch.Tensor:
        noise = torch.randn(
            reference_tensor.shape,
            generator=generator,
            dtype=(
                torch.float32
                if not current_platform.is_float64_supported()
                else torch.float64
            ),
            device=reference_tensor.device,
        )
        noise = (noise - noise.mean()) / noise.std()
        return cls._ltx2_channelwise_normalize(noise)

    @staticmethod
    def _ltx2_init_res2s_noise_generators(ctx: LTX2DenoisingContext) -> None:
        reference_tensor = (
            ctx.latents if isinstance(ctx.latents, torch.Tensor) else ctx.audio_latents
        )
        if reference_tensor is None:
            raise ValueError("LTX-2 res2s requires video or audio latents.")
        device = reference_tensor.device
        ctx.res2s_step_noise_generator = torch.Generator(device=device).manual_seed(
            LTX23_RES2S_STEP_NOISE_SEED
        )
        ctx.res2s_substep_noise_generator = torch.Generator(device=device).manual_seed(
            LTX23_RES2S_SUBSTEP_NOISE_SEED
        )

    @classmethod
    def _ltx2_res2s_noise_like(
        cls,
        reference_tensor: torch.Tensor,
        ctx: LTX2DenoisingContext,
        *,
        substep: bool,
        batch: Req | None = None,
        is_audio: bool = False,
    ) -> torch.Tensor:
        generator = (
            ctx.res2s_substep_noise_generator
            if substep
            else ctx.res2s_step_noise_generator
        )
        if generator is None:
            raise ValueError("LTX-2 res2s noise generator was not initialized.")
        if batch is not None and get_sp_world_size() > 1 and reference_tensor.ndim == 3:
            full_shape = (
                getattr(batch, "raw_audio_latent_shape", None)
                if is_audio
                else getattr(batch, "raw_latent_shape", None)
            )
            did_shard = (
                getattr(batch, "did_sp_shard_audio_latents", False)
                if is_audio
                else getattr(batch, "did_sp_shard_latents", False)
            )
            if full_shape is not None and did_shard:
                # HQ res2s normalizes SDE noise over the complete latent. If
                # each SP rank normalizes only its local slice, the sampler
                # follows a different trajectory. Recreate the same full noise
                # on every rank, then keep the time slice owned by this rank.
                full_noise = cls._ltx2_res2s_new_noise(
                    torch.empty(
                        tuple(int(dim) for dim in full_shape),
                        device=reference_tensor.device,
                        dtype=reference_tensor.dtype,
                    ),
                    generator,
                )
                if is_audio:
                    start = int(batch.sp_audio_start_frame)
                    end = start + int(batch.sp_audio_latent_num_frames)
                else:
                    start = int(batch.sp_video_start_frame) * int(
                        batch.sp_video_tokens_per_frame
                    )
                    end = start + int(reference_tensor.shape[1])
                sliced = full_noise[:, start : min(end, int(full_noise.shape[1])), :]
                if int(sliced.shape[1]) < int(reference_tensor.shape[1]):
                    pad_len = int(reference_tensor.shape[1]) - int(sliced.shape[1])
                    pad = torch.zeros(
                        (sliced.shape[0], pad_len, sliced.shape[2]),
                        device=sliced.device,
                        dtype=sliced.dtype,
                    )
                    sliced = torch.cat([sliced, pad], dim=1)
                return sliced
        # The native HQ SDE path consumes this through `.float()`; keep the
        # original downcast boundary before that upcast to preserve the trajectory.
        return cls._ltx2_res2s_new_noise(reference_tensor, generator).to(
            dtype=reference_tensor.dtype
        )

    @staticmethod
    def _ltx2_apply_clean_latent_mask(
        latents: torch.Tensor,
        ctx: LTX2DenoisingContext,
    ) -> torch.Tensor:
        if ctx.denoise_mask is None or ctx.clean_latent is None:
            return latents
        return (
            latents.float() * ctx.denoise_mask
            + ctx.clean_latent.float() * (1.0 - ctx.denoise_mask)
        ).to(dtype=latents.dtype)

    @staticmethod
    def _ltx2_phi_1(neg_h: torch.Tensor) -> torch.Tensor:
        small = neg_h.abs() < 1e-4
        series = 1.0 + 0.5 * neg_h + (neg_h * neg_h) / 6.0
        return torch.where(small, series, torch.expm1(neg_h) / neg_h)

    @classmethod
    def _ltx2_phi_2(cls, neg_h: torch.Tensor) -> torch.Tensor:
        small = neg_h.abs() < 1e-4
        series = 0.5 + neg_h / 6.0 + (neg_h * neg_h) / 24.0
        exact = (torch.expm1(neg_h) - neg_h) / (neg_h * neg_h)
        return torch.where(small, series, exact)

    @classmethod
    def _ltx2_get_res2s_coefficients(
        cls, h: torch.Tensor, c2: float = 0.5
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        a21 = c2 * cls._ltx2_phi_1(-h * c2)
        b2 = cls._ltx2_phi_2(-h) / c2
        b1 = cls._ltx2_phi_1(-h) - b2
        return a21, b1, b2

    @staticmethod
    def _ltx2_phi_scalar(j: int, neg_h: float) -> float:
        if abs(neg_h) < 1e-10:
            return 1.0 / math.factorial(j)
        remainder = sum(neg_h**k / math.factorial(k) for k in range(j))
        return (math.exp(neg_h) - remainder) / (neg_h**j)

    @classmethod
    def _ltx2_get_res2s_coefficients_scalar(
        cls, h: float, c2: float = 0.5
    ) -> tuple[float, float, float]:
        a21 = c2 * cls._ltx2_phi_scalar(1, -h * c2)
        b2 = cls._ltx2_phi_scalar(2, -h) / c2
        b1 = cls._ltx2_phi_scalar(1, -h) - b2
        return a21, b1, b2

    @staticmethod
    def _ltx2_res2s_step_size_scalar(
        sigma: torch.Tensor, sigma_next: torch.Tensor
    ) -> float:
        return float(
            (
                -torch.log(
                    sigma_next.detach().double().cpu() / sigma.detach().double().cpu()
                )
            ).item()
        )

    @staticmethod
    def _ltx2_get_sde_coeff(
        sigma_next: torch.Tensor,
        *,
        sigma_up: torch.Tensor | None = None,
        sigma_down: torch.Tensor | None = None,
        sigma_max: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if sigma_down is not None:
            alpha_ratio = (1 - sigma_next) / (1 - sigma_down)
            sigma_up = (sigma_next**2 - sigma_down**2 * alpha_ratio**2).clamp(
                min=0
            ) ** 0.5
        elif sigma_up is not None:
            sigma_up.clamp_(max=sigma_next * 0.9999)
            sigmax = sigma_max if sigma_max is not None else torch.ones_like(sigma_next)
            sigma_signal = sigmax - sigma_next
            sigma_residual = (sigma_next**2 - sigma_up**2).clamp(min=0) ** 0.5
            alpha_ratio = sigma_signal + sigma_residual
            sigma_down = sigma_residual / alpha_ratio
        else:
            alpha_ratio = torch.ones_like(sigma_next)
            sigma_down = sigma_next
            sigma_up = torch.zeros_like(sigma_next)

        sigma_up = torch.nan_to_num(
            sigma_up if sigma_up is not None else torch.zeros_like(sigma_next), 0.0
        )
        # torch.where, not a 0-dim boolean index: that index syncs on its nonzero
        sigma_down = torch.where(
            torch.isnan(sigma_down), sigma_next.to(sigma_down.dtype), sigma_down
        )
        alpha_ratio = torch.nan_to_num(alpha_ratio, 1.0)
        return alpha_ratio, sigma_down, sigma_up

    @classmethod
    def _ltx2_res2s_sde_step(
        cls,
        *,
        sample: torch.Tensor,
        denoised_sample: torch.Tensor,
        sigma: torch.Tensor,
        sigma_next: torch.Tensor,
        noise: torch.Tensor,
        eta: float = 0.5,
        terminal: bool = False,
    ) -> torch.Tensor:
        # The caller decides terminal steps from Python scalars before entering
        # this helper. Keep that branch on host to avoid a CUDA bool sync in
        # every res2s SDE update.
        if terminal:
            return denoised_sample.to(dtype=sample.dtype)
        alpha_ratio, sigma_down, sigma_up = cls._ltx2_get_sde_coeff(
            sigma_next,
            sigma_up=sigma_next * eta,
        )
        eps_next = (sample - denoised_sample) / (sigma - sigma_next)
        denoised_next = sample - sigma * eps_next
        x_noised = (
            alpha_ratio * (denoised_next + sigma_down * eps_next) + sigma_up * noise
        )
        return x_noised.to(dtype=sample.dtype)

    @staticmethod
    def _ltx2_bongmath_anchor_refine(
        h: torch.Tensor | float,
        a21: torch.Tensor | float,
        x_mid: torch.Tensor,
        denoised: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Closed-form fixed point of the Bongmath anchor-refinement iteration.

        ``anchor = x_mid - c * eps1; eps1 = denoised - anchor`` (``c = h * a21``,
        in practice ``|c| <= 0.22``) is an affine contraction in ``eps1`` that
        converges to ``eps1* = (denoised - x_mid) / (1 - c)``; solving it in
        closed form skips the ~100 fp64 iterations the loop used to take to
        reach that same value.
        """
        c = h * a21
        eps1 = (denoised - x_mid) / (1 - c)
        anchor = x_mid - c * eps1
        return anchor, eps1

    def _ltx2_stage2_res2s_step(
        self,
        *,
        ctx: "LTX2DenoisingContext",
        batch: Req,
        sigma: torch.Tensor,
        sigma_next: torch.Tensor,
        model_video_velocity: torch.Tensor,
        model_audio_velocity: torch.Tensor,
        model_video_timestep: torch.Tensor | None,
        model_audio_timestep: torch.Tensor | None,
        midpoint_model_call,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """res2s RK2 step for unguided stage-2 refinement (HQ pipeline).

        Converts velocity -> x_0 denoised estimates, runs the official res2s
        update (midpoint SDE, bongmath anchor refinement, midpoint re-eval,
        final RK2 combination with SDE noise). Mirrors the guided stage-1 res2s
        math but without CFG/STG (stage-2 HQ uses the simple CFG path).
        Raw HQ model timesteps are only inputs to the DiT call; stage-2 res2s
        math stays in scheduler sigma space.
        """
        sigma_val = float(sigma.item())
        sigma_next_val = float(sigma_next.item())

        if sigma_val == 0.0:
            denoised_video = ctx.latents.float()
            denoised_audio = ctx.audio_latents.float()
        else:
            denoised_video = ctx.latents.float() - sigma * model_video_velocity.float()
            denoised_audio = (
                ctx.audio_latents.float() - sigma * model_audio_velocity.float()
            )

        if sigma_val == 0.0 or sigma_next_val == 0.0:
            next_video = denoised_video.to(dtype=ctx.latents.dtype)
            next_audio = denoised_audio.to(dtype=ctx.audio_latents.dtype)
            next_video = self._ltx2_apply_clean_latent_mask(next_video, ctx)
            return next_video, next_audio

        sigma_d = sigma.double()
        sigma_next_d = sigma_next.double()
        h = -torch.log(torch.clamp(sigma_next_d / sigma_d, min=1e-12))
        a21, b1, b2 = self._ltx2_get_res2s_coefficients(h)
        h_value = float(h.item())
        sub_sigma = torch.sqrt(torch.clamp(sigma_d * sigma_next_d, min=0.0))

        anchor_video = ctx.latents.double()
        anchor_audio = ctx.audio_latents.double()
        eps1_video = denoised_video.double() - anchor_video
        eps1_audio = denoised_audio.double() - anchor_audio

        midpoint_video_det = anchor_video + h * a21 * eps1_video
        midpoint_audio_det = anchor_audio + h * a21 * eps1_audio

        sub_noise_video = (
            self._ltx2_res2s_noise_like(
                ctx.latents, ctx, substep=True, batch=batch
            ).float()
            if ctx.use_native_hq_res2s_sde_noise
            else self._randn_like_with_batch_generators(ctx.latents, batch).float()
        )
        sub_noise_audio = (
            self._ltx2_res2s_noise_like(
                ctx.audio_latents, ctx, substep=True, batch=batch, is_audio=True
            ).float()
            if ctx.use_native_hq_res2s_sde_noise
            else self._randn_like_with_batch_generators(
                ctx.audio_latents, batch
            ).float()
        )
        midpoint_video_latents = self._ltx2_res2s_sde_step(
            sample=anchor_video,
            denoised_sample=midpoint_video_det,
            sigma=sigma_d,
            sigma_next=sub_sigma,
            noise=sub_noise_video,
            terminal=False,
        )
        midpoint_audio_latents = self._ltx2_res2s_sde_step(
            sample=anchor_audio,
            denoised_sample=midpoint_audio_det,
            sigma=sigma_d,
            sigma_next=sub_sigma,
            noise=sub_noise_audio,
            terminal=False,
        )
        midpoint_video_model_latents = self._ltx2_apply_clean_latent_mask(
            midpoint_video_latents.to(dtype=ctx.latents.dtype), ctx
        )
        midpoint_audio_model_latents = midpoint_audio_latents.to(
            dtype=ctx.audio_latents.dtype
        )

        # Bongmath anchor refinement for the first stage-2 step.
        if h_value < 0.5 and sigma_val > 0.03:
            x_mid_v = midpoint_video_latents.double()
            x_mid_a = midpoint_audio_latents.double()
            anchor_video, eps1_video = self._ltx2_bongmath_anchor_refine(
                h, a21, x_mid_v, denoised_video.double()
            )
            anchor_audio, eps1_audio = self._ltx2_bongmath_anchor_refine(
                h, a21, x_mid_a, denoised_audio.double()
            )

        mid_v, mid_a, mid_video_timestep, mid_audio_timestep = midpoint_model_call(
            midpoint_video_model_latents, midpoint_audio_model_latents, sub_sigma
        )

        midpoint_denoised_video = midpoint_video_latents.float() - sub_sigma * mid_v
        midpoint_denoised_audio = midpoint_audio_latents.float() - sub_sigma * mid_a

        eps2_video = midpoint_denoised_video.double() - anchor_video
        eps2_audio = midpoint_denoised_audio.double() - anchor_audio

        next_video_det = anchor_video + h * (b1 * eps1_video + b2 * eps2_video)
        next_audio_det = anchor_audio + h * (b1 * eps1_audio + b2 * eps2_audio)

        step_noise_video = (
            self._ltx2_res2s_noise_like(
                ctx.latents, ctx, substep=False, batch=batch
            ).float()
            if ctx.use_native_hq_res2s_sde_noise
            else self._randn_like_with_batch_generators(ctx.latents, batch).float()
        )
        step_noise_audio = (
            self._ltx2_res2s_noise_like(
                ctx.audio_latents, ctx, substep=False, batch=batch, is_audio=True
            ).float()
            if ctx.use_native_hq_res2s_sde_noise
            else self._randn_like_with_batch_generators(
                ctx.audio_latents, batch
            ).float()
        )
        next_video = self._ltx2_res2s_sde_step(
            sample=anchor_video,
            denoised_sample=next_video_det,
            sigma=sigma_d,
            sigma_next=sigma_next_d,
            noise=step_noise_video,
            terminal=False,
        )
        next_audio = self._ltx2_res2s_sde_step(
            sample=anchor_audio,
            denoised_sample=next_audio_det,
            sigma=sigma_d,
            sigma_next=sigma_next_d,
            noise=step_noise_audio,
            terminal=False,
        )

        next_video = self._ltx2_apply_clean_latent_mask(
            next_video.to(dtype=ctx.latents.dtype), ctx
        )
        next_audio = next_audio.to(dtype=ctx.audio_latents.dtype)
        return next_video, next_audio

    @staticmethod
    def _normalize_ltx2_condition_latents(
        image_latent: torch.Tensor | list[torch.Tensor] | None,
    ) -> list[torch.Tensor]:
        if image_latent is None:
            return []
        return image_latent if isinstance(image_latent, list) else [image_latent]

    @classmethod
    def _get_ltx2_condition_spans(
        cls,
        batch: Req,
        latents: torch.Tensor,
        image_latent: torch.Tensor | list[torch.Tensor] | None,
        num_img_tokens: int,
    ) -> list[tuple[int, torch.Tensor]]:
        if num_img_tokens <= 0:
            return []
        if not (isinstance(latents, torch.Tensor) and latents.ndim == 3):
            raise ValueError("LTX-2 TI2V expects packed token latents [B, S, D].")

        condition_latents = cls._normalize_ltx2_condition_latents(image_latent)
        if not condition_latents:
            return []
        if len(condition_latents) > 2:
            raise ValueError(
                "LTX-2 TI2V currently supports at most two conditioning images."
            )

        for cond in condition_latents:
            if not (isinstance(cond, torch.Tensor) and cond.ndim == 3):
                raise ValueError(
                    "Expected LTX-2 conditioning latents to be packed tensors [B, S, D]."
                )
            if int(cond.shape[1]) < int(num_img_tokens):
                raise ValueError(
                    "LTX-2 conditioning latent is shorter than one frame token span."
                )

        did_sp_shard = bool(getattr(batch, "did_sp_shard_latents", False))
        if not did_sp_shard:
            if int(latents.shape[1]) < int(num_img_tokens):
                raise ValueError(
                    "LTX-2 latent sequence is shorter than one conditioning frame."
                )
            if len(condition_latents) == 1:
                return [(0, condition_latents[0])]
            return [
                (0, condition_latents[0]),
                (int(latents.shape[1]) - int(num_img_tokens), condition_latents[1]),
            ]

        tokens_per_frame = int(getattr(batch, "sp_video_tokens_per_frame", 0))
        if tokens_per_frame <= 0:
            raise ValueError(
                "SP-sharded LTX-2 TI2V requires batch.sp_video_tokens_per_frame."
            )
        if int(num_img_tokens) != int(tokens_per_frame):
            raise ValueError(
                "LTX-2 conditioning token count must match one latent frame when using SP."
            )

        raw_shape = getattr(batch, "raw_latent_shape", None)
        if raw_shape is None:
            raise ValueError("SP-sharded LTX-2 TI2V requires batch.raw_latent_shape.")
        global_seq_len = int(raw_shape[1])
        if global_seq_len % tokens_per_frame != 0:
            raise ValueError(
                "SP-sharded LTX-2 TI2V expected raw seq_len divisible by tokens_per_frame."
            )

        global_num_frames = global_seq_len // tokens_per_frame
        local_start_frame = int(getattr(batch, "sp_video_start_frame", 0))
        local_num_frames = int(getattr(batch, "sp_video_latent_num_frames", 0))
        local_end_frame = local_start_frame + local_num_frames

        spans: list[tuple[int, torch.Tensor]] = []
        if local_start_frame == 0:
            spans.append((0, condition_latents[0]))

        if len(condition_latents) == 2:
            last_global_frame = global_num_frames - 1
            if local_start_frame <= last_global_frame < local_end_frame:
                local_last_frame = last_global_frame - local_start_frame
                spans.append(
                    (local_last_frame * tokens_per_frame, condition_latents[1])
                )

        return spans

    @classmethod
    def _prepare_ltx2_ti2v_clean_state(
        cls,
        batch: Req,
        latents: torch.Tensor,
        image_latent: torch.Tensor | list[torch.Tensor] | None,
        num_img_tokens: int,
        zero_clean_latent: bool,
        clean_latent_background: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        latents = latents.clone()
        denoise_mask = torch.ones(
            (latents.shape[0], latents.shape[1], 1),
            device=latents.device,
            dtype=torch.float32,
        )
        if clean_latent_background is not None:
            clean_latent = (
                clean_latent_background.detach()
                .clone()
                .to(device=latents.device, dtype=latents.dtype)
            )
        elif zero_clean_latent:
            clean_latent = torch.zeros_like(latents)
        else:
            clean_latent = latents.detach().clone()

        spans = cls._get_ltx2_condition_spans(
            batch=batch,
            latents=latents,
            image_latent=image_latent,
            num_img_tokens=num_img_tokens,
        )
        for start, cond in spans:
            stop = int(start) + int(num_img_tokens)
            conditioned = cls._repeat_batch_dim(
                cond[:, :num_img_tokens, :].to(
                    device=latents.device, dtype=latents.dtype
                ),
                int(latents.shape[0]),
            )
            latents[:, start:stop, :] = conditioned
            denoise_mask[:, start:stop, :] = 0.0
            clean_latent[:, start:stop, :] = conditioned
        return latents, denoise_mask, clean_latent

    @staticmethod
    def _ltx2_velocity_to_x0(
        sample: torch.Tensor,
        velocity: torch.Tensor,
        sigma: float | torch.Tensor,
    ) -> torch.Tensor:
        if isinstance(sigma, torch.Tensor):
            sigma = sigma.to(device=sample.device, dtype=torch.float32)
            while sigma.ndim < sample.ndim:
                sigma = sigma.unsqueeze(-1)
            return (sample.float() - sigma * velocity.float()).to(sample.dtype)
        return (sample.float() - float(sigma) * velocity.float()).to(sample.dtype)

    @staticmethod
    def _repeat_batch_dim(tensor: torch.Tensor, target_batch_size: int) -> torch.Tensor:
        """Repeat along batch dim while preserving any tokenwise timestep layout."""
        if tensor.shape[0] == int(target_batch_size):
            return tensor
        if tensor.shape[0] <= 0 or int(target_batch_size) % int(tensor.shape[0]) != 0:
            raise ValueError(
                "Cannot repeat tensor with batch="
                f"{tensor.shape[0]} to target_batch_size={target_batch_size}"
            )
        repeat_factor = int(target_batch_size) // int(tensor.shape[0])
        return tensor.repeat(repeat_factor, *([1] * (tensor.ndim - 1)))

    @staticmethod
    def _build_ltx2_sp_padding_mask(
        batch: Req,
        *,
        seq_len: int,
        batch_size: int,
        key: str,
        has_padding: bool,
        device: torch.device,
    ) -> torch.Tensor | None:
        valid = getattr(batch, key, None)
        if valid is None:
            return None
        valid = int(valid)
        # all SP ranks must agree on mask presence to preserve collective order
        # a locally all-valid shard still needs a mask when another rank has padding
        # eliding an all-valid mask changes attention kernel rounding
        # exact requests must keep the reference masked path
        if not has_padding and quality_allows(batch.quality, "lossless"):
            return None
        mask = torch.ones((batch_size, int(seq_len)), device=device, dtype=torch.bool)
        if valid < int(seq_len):
            mask[:, max(0, valid) :] = False
        return mask

    @staticmethod
    def _get_ltx_prompt_attention_mask(
        batch: Req,
        *,
        is_ltx23_variant: bool,
        negative: bool = False,
    ) -> torch.Tensor | None:
        if is_ltx23_variant:
            return None
        return (
            batch.negative_attention_mask if negative else batch.prompt_attention_mask
        )

    @classmethod
    def _should_use_ltx23_legacy_one_stage(
        cls,
        server_args: ServerArgs,
    ) -> bool:
        if not is_ltx23_native_variant(
            server_args.pipeline_config.vae_config.arch_config
        ):
            return False
        return not is_ltx2_two_stage_pipeline_name(server_args.pipeline_class_name)

    @classmethod
    def _ltx2_calculate_guided_x0(
        cls,
        *,
        cond: torch.Tensor,
        uncond_text: torch.Tensor | float,
        uncond_perturbed: torch.Tensor | float,
        uncond_modality: torch.Tensor | float,
        cfg_scale: float,
        stg_scale: float,
        rescale_scale: float,
        modality_scale: float,
        gather: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        pred = (
            cond
            + (cfg_scale - 1.0) * (cond - uncond_text)
            + stg_scale * (cond - uncond_perturbed)
            + (modality_scale - 1.0) * (cond - uncond_modality)
        )
        return cls._ltx2_apply_rescale(cond, pred, rescale_scale, gather)

    @staticmethod
    def _should_pass_ltx2_text_attention_mask(
        ctx: LTX2DenoisingContext,
    ) -> bool:
        return not (ctx.is_ltx23_variant and not ctx.use_ltx23_legacy_one_stage)

    @classmethod
    def _repeat_optional_batch_dim(
        cls,
        tensor: torch.Tensor | None,
        target_batch_size: int,
    ) -> torch.Tensor | None:
        if tensor is None:
            return None
        return cls._repeat_batch_dim(tensor, target_batch_size)

    @staticmethod
    def _get_audio_num_frames_latent(audio_latent_model_input: torch.Tensor) -> int:
        if audio_latent_model_input.ndim == 3:
            return int(audio_latent_model_input.shape[1])
        if audio_latent_model_input.ndim == 4:
            return int(audio_latent_model_input.shape[2])
        raise ValueError(
            "Unexpected audio latents rank: "
            f"{audio_latent_model_input.ndim}, shape={tuple(audio_latent_model_input.shape)}"
        )

    def _get_ltx2_rope_coords(
        self,
        ctx: LTX2DenoisingContext,
        step: DenoisingStepState,
        batch: Req,
        server_args: ServerArgs,
        latent_model_input: torch.Tensor,
        audio_latent_model_input: torch.Tensor,
        audio_num_frames_latent: int,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        video_sp_start = (
            int(batch.sp_video_start_frame) if batch.did_sp_shard_latents else None
        )
        audio_sp_start = (
            int(batch.sp_audio_start_frame)
            if batch.did_sp_shard_audio_latents
            else None
        )
        key = (
            id(step.current_model),
            id(server_args.pipeline_config),
            latent_model_input.device,
            audio_latent_model_input.device,
            tuple(latent_model_input.shape),
            tuple(audio_latent_model_input.shape),
            ctx.latent_num_frames_for_model,
            ctx.latent_height,
            ctx.latent_width,
            float(batch.fps),
            audio_num_frames_latent,
            ctx.use_ltx23_legacy_one_stage,
            server_args.enable_breakable_cuda_graph,
            video_sp_start,
            audio_sp_start,
        )
        cached = self._ltx2_coords_cache.get(key)
        if cached is not None:
            self._ltx2_coords_cache.move_to_end(key)
            return cached

        video_coords = None
        audio_coords = None
        if not ctx.use_ltx23_legacy_one_stage:
            video_coords = server_args.pipeline_config.prepare_video_rope_coords_for_sp(
                step.current_model,
                batch,
                latent_model_input,
                num_frames=ctx.latent_num_frames_for_model,
                height=ctx.latent_height,
                width=ctx.latent_width,
            )
            audio_coords = server_args.pipeline_config.prepare_audio_rope_coords_for_sp(
                step.current_model,
                batch,
                audio_latent_model_input,
                num_frames=audio_num_frames_latent,
            )
        coords = _prepare_ltx2_rope_coords_for_bcg(
            enabled=server_args.enable_breakable_cuda_graph,
            current_model=step.current_model,
            latent_model_input=latent_model_input,
            audio_latent_model_input=audio_latent_model_input,
            video_coords=video_coords,
            audio_coords=audio_coords,
            num_frames=ctx.latent_num_frames_for_model,
            video_start_frame=video_sp_start or 0,
            height=ctx.latent_height,
            width=ctx.latent_width,
            audio_num_frames=audio_num_frames_latent,
            fps=batch.fps,
        )
        self._ltx2_coords_cache[key] = coords
        if len(self._ltx2_coords_cache) > self._ltx2_coords_cache_max_entries:
            self._ltx2_coords_cache.popitem(last=False)
        return coords

    @staticmethod
    def _ltx23_token_timesteps(
        timestep: torch.Tensor, num_tokens: int, batch: Req
    ) -> torch.Tensor:
        """Per-token LTX-2.3 timesteps ``[B, num_tokens]``, or ``[B, 1]`` under lossless.

        Without a denoise mask every token carries the step's sigma, so the DiT can
        build one AdaLN row per sample and broadcast it instead of one per token.
        """
        timestep = timestep.view(-1, 1)
        if quality_allows(batch.quality, "lossless"):
            return timestep
        return timestep.expand(-1, num_tokens)

    def _prepare_ltx2_model_inputs(
        self,
        ctx: LTX2DenoisingContext,
        step: DenoisingStepState,
        batch: Req,
        server_args: ServerArgs,
        sigma: torch.Tensor,
    ) -> LTX2ModelInputs:
        latent_model_input = ctx.latents.to(ctx.target_dtype)
        audio_latent_model_input = ctx.audio_latents.to(ctx.target_dtype)
        audio_num_frames_latent = self._get_audio_num_frames_latent(
            audio_latent_model_input
        )

        video_coords, audio_coords = self._get_ltx2_rope_coords(
            ctx,
            step,
            batch,
            server_args,
            latent_model_input=latent_model_input,
            audio_latent_model_input=audio_latent_model_input,
            audio_num_frames_latent=audio_num_frames_latent,
        )

        batch_size = int(latent_model_input.shape[0])
        use_raw_sigma_timestep = ctx.use_ltx23_hq_timestep_semantics
        use_ltx23_two_stage_prompt_timestep = (
            ctx.is_ltx23_variant and not ctx.use_ltx23_legacy_one_stage
        )
        timestep = (
            sigma.to(device=ctx.latents.device, dtype=torch.float32).expand(batch_size)
            if use_raw_sigma_timestep
            else step.t_device.to(
                device=ctx.latents.device, dtype=torch.float32
            ).expand(batch_size)
        )
        if ctx.denoise_mask is not None:
            if use_raw_sigma_timestep:
                timestep_video = (
                    timestep.view(batch_size, *([1] * (ctx.denoise_mask.ndim - 1)))
                    * ctx.denoise_mask
                )
            else:
                timestep_video = timestep.unsqueeze(-1) * ctx.denoise_mask.squeeze(-1)
        elif use_raw_sigma_timestep:
            timestep_video = timestep.view(batch_size, 1, 1).expand(
                batch_size, int(latent_model_input.shape[1]), 1
            )
        elif use_ltx23_two_stage_prompt_timestep:
            timestep_video = self._ltx23_token_timesteps(
                timestep, int(latent_model_input.shape[1]), batch
            )
        else:
            timestep_video = timestep

        if use_raw_sigma_timestep and audio_latent_model_input.ndim == 3:
            timestep_audio = timestep.view(batch_size, 1, 1).expand(
                batch_size, int(audio_latent_model_input.shape[1]), 1
            )
        elif use_ltx23_two_stage_prompt_timestep and audio_latent_model_input.ndim == 3:
            timestep_audio = self._ltx23_token_timesteps(
                timestep, int(audio_latent_model_input.shape[1]), batch
            )
        else:
            timestep_audio = timestep

        prompt_timestep_video = None
        prompt_timestep_audio = None
        if ctx.use_ltx23_hq_timestep_semantics:
            prompt_timestep_video = sigma.to(
                device=ctx.latents.device, dtype=torch.float32
            ).expand(batch_size)
            prompt_timestep_audio = sigma.to(
                device=ctx.audio_latents.device, dtype=torch.float32
            ).expand(batch_size)
        elif use_ltx23_two_stage_prompt_timestep:
            timestep_scale_multiplier = float(
                getattr(step.current_model, "timestep_scale_multiplier", 1000)
            )
            prompt_timestep_video = (
                sigma.to(device=latent_model_input.device, dtype=torch.float32)
                * timestep_scale_multiplier
            ).expand(batch_size)
            prompt_timestep_audio = (
                sigma.to(device=audio_latent_model_input.device, dtype=torch.float32)
                * timestep_scale_multiplier
            ).expand(batch_size)

        if ctx.use_ltx23_legacy_one_stage:
            video_self_attention_mask = None
            audio_self_attention_mask = None
            a2v_cross_attention_mask = None
            v2a_cross_attention_mask = None
        else:
            video_self_attention_mask = self._build_ltx2_sp_padding_mask(
                batch,
                seq_len=int(latent_model_input.shape[1]),
                batch_size=batch_size,
                key="sp_video_valid_token_count",
                has_padding=batch.sp_video_has_padding,
                device=latent_model_input.device,
            )
            audio_self_attention_mask = self._build_ltx2_sp_padding_mask(
                batch,
                seq_len=audio_num_frames_latent,
                batch_size=batch_size,
                key="sp_audio_valid_token_count",
                has_padding=batch.sp_audio_has_padding,
                device=audio_latent_model_input.device,
            )
            a2v_cross_attention_mask = audio_self_attention_mask
            v2a_cross_attention_mask = video_self_attention_mask

        model_inputs = LTX2ModelInputs(
            latent_model_input=latent_model_input,
            audio_latent_model_input=audio_latent_model_input,
            audio_num_frames_latent=audio_num_frames_latent,
            video_coords=video_coords,
            audio_coords=audio_coords,
            timestep_video=timestep_video,
            timestep_audio=timestep_audio,
            prompt_timestep_video=prompt_timestep_video,
            prompt_timestep_audio=prompt_timestep_audio,
            video_self_attention_mask=video_self_attention_mask,
            audio_self_attention_mask=audio_self_attention_mask,
            a2v_cross_attention_mask=a2v_cross_attention_mask,
            v2a_cross_attention_mask=v2a_cross_attention_mask,
        )
        return self._append_ltx2_reference_tokens(ctx, step, batch, model_inputs)

    def _get_ltx2_reference_coords(
        self,
        ctx: LTX2DenoisingContext,
        step: DenoisingStepState,
        batch: Req,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        """RoPE coords of [target | references]; reference spatial axes scaled onto the target grid."""
        reference = ctx.extra[LTX2_REFERENCE_KEY]
        key = (id(step.current_model), batch_size, device)
        cached = reference.get("coords")
        if cached is not None and cached[0] == key:
            return cached[1]
        rope = step.current_model.rope
        coords = [
            rope.prepare_video_coords(
                batch_size,
                ctx.latent_num_frames_for_model,
                ctx.latent_height,
                ctx.latent_width,
                device,
                fps=batch.fps,
            )
        ]
        for (num_frames, height, width), factor in zip(
            reference["grids"], reference["downscale_factors"], strict=True
        ):
            ref_coords = rope.prepare_video_coords(
                batch_size, num_frames, height, width, device, fps=batch.fps
            )
            if factor != 1:
                ref_coords[:, 1:3] = ref_coords[:, 1:3] * factor
            coords.append(ref_coords)
        coords = torch.cat(coords, dim=2)
        reference["coords"] = (key, coords)
        return coords

    @staticmethod
    def _check_ltx2_reference_supported(reference) -> None:
        """IC-LoRA: reject setups the appended reference tokens do not handle yet."""
        if reference is None:
            return
        # SP shards the target tokens by frame and pads them to equal length per rank.
        # The reference tokens, their coords and the SP padding masks are not sharded
        # or extended to match, so reject SP rather than attend over mismatched tokens.
        if get_sp_world_size() > 1:
            raise ValueError(
                "IC-LoRA reference conditioning does not support sequence parallelism yet."
            )

    def _append_ltx2_reference_tokens(
        self,
        ctx: LTX2DenoisingContext,
        step: DenoisingStepState,
        batch: Req,
        model_inputs: LTX2ModelInputs,
    ) -> LTX2ModelInputs:
        """IC-LoRA: append the clean reference tokens after the target tokens, at timestep 0."""
        reference = ctx.extra.get(LTX2_REFERENCE_KEY)
        if reference is None:
            return model_inputs
        target = model_inputs.latent_model_input
        batch_size, num_target = int(target.shape[0]), int(target.shape[1])
        ref_latents = self._repeat_batch_dim(
            reference["latents"].to(device=target.device, dtype=target.dtype),
            batch_size,
        )
        timestep = model_inputs.timestep_video
        if timestep.ndim == 1:
            timestep = timestep.view(batch_size, 1)
        if timestep.shape[1] == 1:
            timestep = timestep.expand(batch_size, num_target, *timestep.shape[2:])
        ref_timestep = timestep.new_zeros(
            (batch_size, int(ref_latents.shape[1]), *timestep.shape[2:])
        )
        return dataclasses.replace(
            model_inputs,
            latent_model_input=torch.cat([target, ref_latents], dim=1),
            video_coords=self._get_ltx2_reference_coords(
                ctx, step, batch, batch_size, target.device
            ),
            timestep_video=torch.cat([timestep, ref_timestep], dim=1),
        )

    @staticmethod
    def _drop_ltx2_reference_tokens(ctx: LTX2DenoisingContext, outputs):
        """Keep the target tokens of the DiT video output."""
        reference = ctx.extra.get(LTX2_REFERENCE_KEY)
        if reference is None:
            return outputs
        video, audio = outputs
        return video[:, : reference["num_target_tokens"]], audio

    def _build_ltx2_base_model_kwargs(
        self,
        ctx: LTX2DenoisingContext,
        batch: Req,
        model_inputs: LTX2ModelInputs,
    ) -> dict[str, object]:
        kwargs: dict[str, object] = {
            "hidden_states": model_inputs.latent_model_input,
            "audio_hidden_states": model_inputs.audio_latent_model_input,
            "timestep": model_inputs.timestep_video,
            "audio_timestep": model_inputs.timestep_audio,
            "num_frames": ctx.latent_num_frames_for_model,
            "height": ctx.latent_height,
            "width": ctx.latent_width,
            "fps": batch.fps,
            "audio_num_frames": model_inputs.audio_num_frames_latent,
            "video_coords": model_inputs.video_coords,
            "audio_coords": model_inputs.audio_coords,
            "return_latents": False,
            "return_dict": False,
        }
        if batch.isolate_modalities:
            kwargs["disable_a2v_cross_attn"] = True
            kwargs["disable_v2a_cross_attn"] = True
        if not ctx.use_ltx23_legacy_one_stage:
            kwargs.update(
                {
                    "prompt_timestep": model_inputs.prompt_timestep_video,
                    "audio_prompt_timestep": model_inputs.prompt_timestep_audio,
                    "video_self_attention_mask": model_inputs.video_self_attention_mask,
                    "audio_self_attention_mask": model_inputs.audio_self_attention_mask,
                    "a2v_cross_attention_mask": model_inputs.a2v_cross_attention_mask,
                    "v2a_cross_attention_mask": model_inputs.v2a_cross_attention_mask,
                    "audio_replicated_for_sp": ctx.replicate_audio_for_sp,
                    "legacy_ltx23_one_stage_semantics": False,
                }
            )
        return kwargs

    def _build_ltx2_model_kwargs(
        self,
        ctx: LTX2DenoisingContext,
        base_model_kwargs: dict[str, object],
        *,
        encoder_hidden_states: torch.Tensor,
        audio_encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor | None,
        skip_video_self_attn_blocks: tuple[int, ...] | None = None,
        skip_audio_self_attn_blocks: tuple[int, ...] | None = None,
        disable_a2v_cross_attn: bool = False,
        disable_v2a_cross_attn: bool = False,
        perturbation_configs: tuple[dict[str, object], ...] | None = None,
    ) -> dict[str, object]:
        kwargs = dict(base_model_kwargs)
        kwargs["encoder_hidden_states"] = encoder_hidden_states
        kwargs["audio_encoder_hidden_states"] = audio_encoder_hidden_states
        if self._should_pass_ltx2_text_attention_mask(ctx):
            kwargs["encoder_attention_mask"] = encoder_attention_mask
            kwargs["audio_encoder_attention_mask"] = encoder_attention_mask
        else:
            kwargs["encoder_attention_mask"] = None
            kwargs["audio_encoder_attention_mask"] = None
        if skip_video_self_attn_blocks is not None:
            kwargs["skip_video_self_attn_blocks"] = skip_video_self_attn_blocks
        if skip_audio_self_attn_blocks is not None:
            kwargs["skip_audio_self_attn_blocks"] = skip_audio_self_attn_blocks
        if disable_a2v_cross_attn:
            kwargs["disable_a2v_cross_attn"] = True
        if disable_v2a_cross_attn:
            kwargs["disable_v2a_cross_attn"] = True
        if perturbation_configs is not None:
            kwargs["perturbation_configs"] = perturbation_configs
        if self.server_args.enable_cfg_parallel:
            device = get_local_torch_device()
            return {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in kwargs.items()
            }
        return kwargs

    @staticmethod
    def _ltx2_guidance_perturbation_config(
        pass_spec: LTX2GuidancePassSpec,
    ) -> dict[str, object]:
        return {
            "skip_video_self_attn_blocks": pass_spec.skip_video_self_attn_blocks,
            "skip_audio_self_attn_blocks": pass_spec.skip_audio_self_attn_blocks,
            "skip_a2v_cross_attn": pass_spec.disable_a2v_cross_attn,
            "skip_v2a_cross_attn": pass_spec.disable_v2a_cross_attn,
        }

    @classmethod
    def _build_ltx2_guidance_perturbation_configs(
        cls,
        pass_specs: list[LTX2GuidancePassSpec],
        batch_size: int,
    ) -> tuple[dict[str, object], ...]:
        return tuple(
            cls._ltx2_guidance_perturbation_config(pass_spec)
            for pass_spec in pass_specs
            for _ in range(batch_size)
        )

    def _ltx2_stg_shared_prefix_block(
        self,
        step: DenoisingStepState,
        pass_specs: list[LTX2GuidancePassSpec],
        cfg_parallel: bool,
    ) -> int | None:
        """First block where the STG pass leaves the cond pass, or None.

        The perturbed pass feeds the cond pass's text, mask, latents and
        timesteps and only skips self-attention in its STG blocks, so blocks
        before the first STG block compute the same rows for both passes.
        """
        names = [spec.name for spec in pass_specs]
        if cfg_parallel or "cond" not in names or "perturbed" not in names:
            return None
        cond = pass_specs[names.index("cond")]
        ptb = pass_specs[names.index("perturbed")]
        if (
            ptb.encoder_hidden_states is not cond.encoder_hidden_states
            or ptb.audio_encoder_hidden_states is not cond.audio_encoder_hidden_states
            or ptb.encoder_attention_mask is not cond.encoder_attention_mask
            or ptb.disable_a2v_cross_attn != cond.disable_a2v_cross_attn
            or ptb.disable_v2a_cross_attn != cond.disable_v2a_cross_attn
            or cond.skip_video_self_attn_blocks
            or cond.skip_audio_self_attn_blocks
        ):
            return None
        stg_blocks = set(ptb.skip_video_self_attn_blocks or ()) | set(
            ptb.skip_audio_self_attn_blocks or ()
        )
        model = step.current_model
        if (
            not stg_blocks
            or self._cache_dit_enabled
            or getattr(model, "layerwise_offload_managers", None)
        ):
            return None
        positions = [
            pos
            for pos, block in enumerate(model.transformer_blocks)
            if getattr(block, "idx", pos) in stg_blocks
        ]
        first = min(positions) if positions else 0
        return first if first > 0 else None

    @staticmethod
    def _ltx2_dit_has_quantized_linears(model) -> bool:
        """Whether any linear of the DiT runs a quantized method."""
        cached = getattr(model, "_ltx2_has_quantized_linears", None)
        if cached is None:
            from sglang.multimodal_gen.runtime.layers.linear import (
                UnquantizedLinearMethod,
            )

            cached = any(
                (method := getattr(module, "quant_method", None)) is not None
                and not isinstance(method, UnquantizedLinearMethod)
                for module in model.modules()
            )
            try:
                model._ltx2_has_quantized_linears = cached
            except AttributeError:
                pass
        return cached

    @staticmethod
    def _apply_ltx2_guidance_pass_kwargs(
        model_kwargs: dict[str, object],
        pass_spec: LTX2GuidancePassSpec,
    ) -> None:
        """Copy disable-attention options from pass_spec into model_kwargs."""
        if pass_spec.skip_video_self_attn_blocks:
            model_kwargs["skip_video_self_attn_blocks"] = (
                pass_spec.skip_video_self_attn_blocks
            )
        if pass_spec.skip_audio_self_attn_blocks:
            model_kwargs["skip_audio_self_attn_blocks"] = (
                pass_spec.skip_audio_self_attn_blocks
            )
        if pass_spec.disable_a2v_cross_attn:
            model_kwargs["disable_a2v_cross_attn"] = True
        if pass_spec.disable_v2a_cross_attn:
            model_kwargs["disable_v2a_cross_attn"] = True

    @classmethod
    def _repeat_ltx2_model_kwargs_batch(
        cls,
        model_kwargs: dict[str, object],
        target_batch_size: int,
    ) -> dict[str, object]:
        repeated_kwargs = dict(model_kwargs)
        for key in cls._LTX2_BATCH_REPEATABLE_KWARG_KEYS:
            repeated_kwargs[key] = cls._repeat_optional_batch_dim(
                repeated_kwargs.get(key), target_batch_size
            )
        return repeated_kwargs

    @staticmethod
    def _cat_or_none(
        items: list[torch.Tensor | None],
    ) -> torch.Tensor | None:
        if not items or items[0] is None:
            return None
        return torch.cat(items, dim=0)

    @staticmethod
    def _split_ltx2_model_kwargs(
        model_kwargs: dict[str, object],
        split_sizes: list[int],
    ) -> list[dict[str, object]]:
        split_kwargs = [dict() for _ in split_sizes]
        for key, value in model_kwargs.items():
            if torch.is_tensor(value):
                values = list(value.split(split_sizes, dim=0))
            else:
                values = [value] * len(split_sizes)
            for index, item in enumerate(values):
                split_kwargs[index][key] = item
        return split_kwargs

    def _preprocess_sp_latents(self, batch: Req, server_args: ServerArgs):
        """LTX-2 TI2V applies image_latent in token space *after* SP sharding,
        so the base implementation must not shard it."""
        saved = batch.image_latent
        batch.image_latent = None
        super()._preprocess_sp_latents(batch, server_args)
        batch.image_latent = saved

    @staticmethod
    def _should_use_native_hq_res2s_sde_noise(server_args: ServerArgs) -> bool:
        return server_args.pipeline_class_name == "LTX2TwoStageHQPipeline"

    @staticmethod
    def _should_use_ltx23_hq_timestep_semantics(server_args: ServerArgs) -> bool:
        return server_args.pipeline_class_name == "LTX2TwoStageHQPipeline"

    @staticmethod
    @contextmanager
    def _temporary_ltx23_hq_timestep_semantics(model, enabled: bool):
        attr = "_sglang_use_ltx23_hq_timestep_semantics"
        previous = bool(getattr(model, attr, False))
        setattr(model, attr, enabled)
        try:
            yield
        finally:
            setattr(model, attr, previous)

    @contextmanager
    def _ltx2_model_forward_context(
        self,
        ctx: LTX2DenoisingContext,
        step: DenoisingStepState,
    ):
        with self._temporary_ltx23_hq_timestep_semantics(
            step.current_model, ctx.use_ltx23_hq_timestep_semantics
        ):
            with set_forward_context(
                current_timestep=step.step_index,
                attn_metadata=step.attn_metadata,
                quality=self._mounted_quality or "exact",
            ):
                yield

    def _use_cached_ltx2_prompt_kv(
        self,
        ctx: LTX2DenoisingContext,
        step: DenoisingStepState,
        model_kwargs: dict[str, object],
    ) -> dict[str, object]:
        """Project the prompt K/V on the loop's first step and have every step read them.

        The text and the DiT weights are fixed for one loop (the LoRA phase switches
        before it), so the K/V each step would project are the same tensors.
        """
        model = step.current_model
        if (
            not model.caches_prompt_kv
            or model.layerwise_offload_managers
            or self._cache_dit_enabled
        ):
            return model_kwargs
        if ctx.prompt_kv_key is None:
            ctx.prompt_kv_key = model.prepare_prompt_kv(
                model_kwargs["encoder_hidden_states"],
                model_kwargs["audio_encoder_hidden_states"],
            )
        return {
            **model_kwargs,
            "encoder_hidden_states": None,
            "audio_encoder_hidden_states": None,
            "cached_prompt_kv": ctx.prompt_kv_key,
        }

    def _record_bcg_phase_lora_state(self, phase: str, model: object) -> None:
        if not isinstance(model, torch.nn.Module) or phase not in ("stage1", "stage2"):
            return
        if self._bcg_captured_phase_lora_states is None:
            self._bcg_captured_phase_lora_states = {}
        key = (id(model), phase)
        if key not in self._bcg_captured_phase_lora_states:
            self._bcg_captured_phase_lora_states[key] = _inspect_phase_lora_bcg_state(
                model
            )

    def _resolve_phase_lora_bcg_bypass_reason(
        self,
        pipeline: Any,
        phase: str,
        batch: Req,
    ) -> str | None:
        model = pipeline.phase_lora_model(phase)
        if not isinstance(model, torch.nn.Module):
            return None
        is_nondefault = pipeline.uses_nondefault_phase_lora(phase, batch)
        captured = (
            self._bcg_captured_phase_lora_states.get((id(model), phase))
            if self._bcg_captured_phase_lora_states is not None
            else None
        )
        if not is_nondefault and captured is None:
            return None

        current = _inspect_phase_lora_bcg_state(model)
        if captured is None:
            if not current.base_only:
                return current.reason
            if not pipeline.phase_default_uses_base_only_lora(phase):
                return "default phase LoRA uses dynamic execution"
            return None

        if current.storage != captured.storage:
            return "LoRA weight storage changed after graph capture"
        if captured.base_only:
            return None if current.base_only else current.reason
        if (
            is_nondefault
            or current.base_only != captured.base_only
            or current.dynamic_state != captured.dynamic_state
        ):
            return (
                current.reason
                or f"captured graph recorded non-base-only LoRA execution ({captured.reason})"
            )
        return None

    def _log_phase_lora_bcg_bypass_once(self, phase: str, reason: str) -> None:
        if self._phase_lora_bcg_bypass_logged is None:
            self._phase_lora_bcg_bypass_logged = set()
        key = (phase, reason)
        if key in self._phase_lora_bcg_bypass_logged:
            return
        self._phase_lora_bcg_bypass_logged.add(key)
        logger.info(
            "[Diffusion BCG] Bypassing breakable CUDA graph replay for LTX-2 %s "
            "phase LoRA override (%s); running eager.",
            phase,
            reason,
        )

    def _ltx2_call_current_model(
        self,
        ctx: "LTX2DenoisingContext",
        step: DenoisingStepState,
        model_kwargs: dict,
    ):
        """Run the LTX-2 DiT forward, replaying a breakable CUDA graph when
        one is captured for this input signature.

        LTX-2 builds its model kwargs locally instead of going through the
        generic ``predict_noise`` path, so BCG must be routed here. Capture is
        driven explicitly from the warmup request (``ctx.is_warmup``); LTX-2
        tokenizes prompts to a fixed max length, so every serving request
        shares the warmup signatures and no text bucketing is needed.
        """
        # Dense LTX attention can be captured, so a request that switches its
        # backend must not replay graphs recorded with the server default.
        runner = None
        if (
            self._attention_backend_active_override is None
            and not self._skip_softmax_forced_fa
        ):
            runner = self._maybe_get_bcg_runner(step.current_model)
        if runner is None:
            outputs = step.current_model(**model_kwargs)
        elif self._phase_lora_bcg_bypass_reason is not None:
            self._log_phase_lora_bcg_bypass_once(
                ctx.stage, self._phase_lora_bcg_bypass_reason
            )
            outputs = step.current_model(**model_kwargs)
        else:
            if ctx.is_warmup:
                if runner.capture(**model_kwargs):
                    self._record_bcg_phase_lora_state(ctx.stage, step.current_model)
            outputs = runner(**model_kwargs)
        return self._drop_ltx2_reference_tokens(ctx, outputs)

    def _prepare_denoising_loop(
        self,
        batch: Req,
        server_args: ServerArgs,
    ) -> LTX2DenoisingContext:
        """Extend the base context with LTX-2 audio, SP, and TI2V state."""
        reference = batch.extra.get(LTX2_REFERENCE_KEY)
        self._check_ltx2_reference_supported(reference)
        self._disable_cache_dit_for_request = (
            batch.image_path is not None or reference is not None
        )
        base_ctx = super()._prepare_denoising_loop(batch, server_args)
        ctx = LTX2DenoisingContext(**base_ctx.to_kwargs())
        ctx.is_ltx23_variant = is_ltx23_native_variant(
            server_args.pipeline_config.vae_config.arch_config
        )
        phase = batch.extra.get("ltx2_phase")
        ctx.use_ltx23_legacy_one_stage = self._should_use_ltx23_legacy_one_stage(
            server_args
        )
        ctx.use_native_hq_res2s_sde_noise = (
            ctx.is_ltx23_variant
            and self._should_use_native_hq_res2s_sde_noise(server_args)
        )
        ctx.use_ltx23_hq_timestep_semantics = (
            ctx.is_ltx23_variant
            and self._should_use_ltx23_hq_timestep_semantics(server_args)
        )
        ctx.stage = (
            phase
            if phase is not None
            else ("stage1" if ctx.use_ltx23_legacy_one_stage else "one_stage")
        )
        ctx.audio_latents = batch.audio_latents
        # Video and audio keep separate scheduler state throughout the denoising loop.
        ctx.audio_scheduler = clone_scheduler_runtime(ctx.scheduler)

        if ctx.use_ltx23_legacy_one_stage:
            batch.ltx23_audio_replicated_for_sp = False
            batch.did_sp_shard_audio_latents = False
        else:
            ctx.replicate_audio_for_sp = False
            batch.ltx23_audio_replicated_for_sp = bool(ctx.replicate_audio_for_sp)
            if (
                ctx.is_ltx23_variant
                and get_sp_world_size() > 1
                and server_args.pipeline_config.can_shard_audio_latents_for_sp(
                    batch.audio_latents
                )
                and not ctx.replicate_audio_for_sp
            ):
                (
                    batch.audio_latents,
                    batch.did_sp_shard_audio_latents,
                ) = server_args.pipeline_config.shard_audio_latents_for_sp(
                    batch, batch.audio_latents
                )
                ctx.audio_latents = batch.audio_latents
            else:
                batch.did_sp_shard_audio_latents = False

        # For LTX-2 packed token latents, SP sharding happens on the time dimension
        # (frames). The model must see local latent frames (RoPE offset is applied
        # inside the model using SP rank).
        ctx.latent_num_frames_for_model = self._get_video_latent_num_frames_for_model(
            batch=batch, server_args=server_args, latents=ctx.latents
        )
        ctx.latent_height = (
            batch.height
            // server_args.pipeline_config.vae_config.arch_config.spatial_compression_ratio
        )
        ctx.latent_width = (
            batch.width
            // server_args.pipeline_config.vae_config.arch_config.spatial_compression_ratio
        )
        ti2v_spans = self._get_ltx2_condition_spans(
            batch=batch,
            latents=ctx.latents,
            image_latent=batch.image_latent,
            num_img_tokens=int(getattr(batch, "ltx2_num_image_tokens", 0)),
        )
        do_ti2v = bool(ti2v_spans)
        if do_ti2v:
            if not (isinstance(ctx.latents, torch.Tensor) and ctx.latents.ndim == 3):
                raise ValueError("LTX-2 TI2V expects packed token latents [B, S, D].")
            clean_latent_background = getattr(
                batch, "ltx2_ti2v_clean_latent_background", None
            )
            if not (
                isinstance(clean_latent_background, torch.Tensor)
                and clean_latent_background.shape == ctx.latents.shape
            ):
                clean_latent_background = None
            # Keep conditioned tokens clean and reuse the mask during every step update.
            ctx.latents, ctx.denoise_mask, ctx.clean_latent = (
                self._prepare_ltx2_ti2v_clean_state(
                    batch=batch,
                    latents=ctx.latents,
                    image_latent=batch.image_latent,
                    num_img_tokens=int(getattr(batch, "ltx2_num_image_tokens", 0)),
                    zero_clean_latent=ctx.is_ltx23_variant,
                    clean_latent_background=clean_latent_background,
                )
            )

        if reference is not None:
            # loop-scoped copy: the coords cache must not outlive the request
            ctx.extra[LTX2_REFERENCE_KEY] = {
                **reference,
                "num_target_tokens": int(ctx.latents.shape[1]),
            }

        # Batch tensors are broadcast from CFG rank 0 and remain on its device.
        # Move every context tensor that will be used in model forward passes or
        # scheduler steps to the local device once here, before the loop begins.
        if server_args.enable_cfg_parallel:
            device = get_local_torch_device()
            ctx.latents = ctx.latents.to(device)
            ctx.timesteps = ctx.timesteps.to(device)
            if ctx.audio_latents is not None:
                ctx.audio_latents = ctx.audio_latents.to(device)
            if ctx.guidance is not None:
                ctx.guidance = ctx.guidance.to(device)
            if ctx.denoise_mask is not None:
                ctx.denoise_mask = ctx.denoise_mask.to(device)
            if ctx.clean_latent is not None:
                ctx.clean_latent = ctx.clean_latent.to(device)
            self._move_ltx2_scheduler_tensors_to_device(ctx.scheduler, device)
            self._move_ltx2_scheduler_tensors_to_device(ctx.audio_scheduler, device)

        sigmas = ctx.scheduler.sigmas
        if not isinstance(sigmas, torch.Tensor):
            raise ValueError("Expected scheduler.sigmas to be a tensor for LTX-2.")
        ctx.sigmas_host = sigmas.to(device="cpu", dtype=torch.float32)
        ctx.sigmas_device = sigmas.to(device=ctx.latents.device, dtype=torch.float32)
        return ctx

    @staticmethod
    def _move_ltx2_scheduler_tensors_to_device(scheduler: object, device) -> None:
        # cfg-parallel batches are broadcast from rank 0; scheduler state must be local
        for name in ("sigmas", "timesteps"):
            value = getattr(scheduler, name, None)
            if isinstance(value, torch.Tensor):
                setattr(scheduler, name, value.to(device))

    def _before_denoising_loop(
        self, ctx: LTX2DenoisingContext, batch: Req, server_args: ServerArgs
    ) -> None:
        """Reset the mirrored audio scheduler before the shared loop begins."""
        self._phase_lora_bcg_bypass_reason = None
        if is_ltx2_two_stage_pipeline_name(
            server_args.pipeline_class_name
        ) and ctx.stage in ("stage1", "stage2"):
            pipeline = self.pipeline() if self.pipeline else None
            if pipeline is not None:
                pipeline.switch_lora_phase(ctx.stage, batch=batch)
                self._phase_lora_bcg_bypass_reason = (
                    self._resolve_phase_lora_bcg_bypass_reason(
                        pipeline, ctx.stage, batch
                    )
                )
        super()._before_denoising_loop(ctx, batch, server_args)
        if ctx.audio_scheduler is None:
            raise ValueError("LTX-2 audio scheduler was not prepared.")
        ctx.audio_scheduler.set_begin_index(0)
        if self.sampler_name == "res2s" and ctx.use_native_hq_res2s_sde_noise:
            self._ltx2_init_res2s_noise_generators(ctx)

    def _prepare_step_attn_metadata(
        self,
        ctx: LTX2DenoisingContext,
        batch: Req,
        server_args: ServerArgs,
        step_index: int,
        t_int: int,
        timesteps_cpu: torch.Tensor,
    ):
        """Preserve the legacy LTX-2 attention-metadata contract."""
        # Legacy LTX-2 paths used the plain attention-metadata builder call here.
        return self._build_attn_metadata(step_index, batch, server_args)

    @staticmethod
    def _repeat_ltx2_prompts_to_latent_batch(batch: Req, latent_batch: int) -> None:
        # With num_outputs_per_prompt > 1 the latents hold one sample per output while
        # the prompt tensors hold one row per prompt. The guidance passes concatenate
        # prompt rows per pass, which no longer lines up with the repeated latents.
        for name in (
            "prompt_embeds",
            "audio_prompt_embeds",
            "negative_prompt_embeds",
            "negative_audio_prompt_embeds",
            "prompt_attention_mask",
            "negative_attention_mask",
        ):
            value = getattr(batch, name, None)
            in_list = isinstance(value, list)
            tensor = value[0] if in_list and value else value
            if not isinstance(tensor, torch.Tensor) or tensor.shape[0] == latent_batch:
                continue
            if latent_batch % tensor.shape[0] != 0:
                raise ValueError(
                    f"LTX-2 {name} batch {tensor.shape[0]} does not divide the "
                    f"latent batch {latent_batch}."
                )
            repeated = tensor.repeat_interleave(latent_batch // tensor.shape[0], dim=0)
            # A new list: the request may share the old one with an encoder cache.
            setattr(batch, name, [repeated, *value[1:]] if in_list else repeated)

    def _run_denoising_step(
        self,
        ctx: LTX2DenoisingContext,
        step: DenoisingStepState,
        batch: Req,
        server_args: ServerArgs,
    ) -> None:
        """Run one joint video/audio denoising step with LTX-2-specific guidance."""
        if ctx.audio_latents is None:
            raise ValueError("LTX-2 requires audio latents for denoising.")
        if ctx.audio_scheduler is None:
            raise ValueError("LTX-2 audio scheduler was not prepared.")

        self._repeat_ltx2_prompts_to_latent_batch(batch, int(ctx.latents.shape[0]))

        # 1. Read the sigma pair from the per-loop copies and derive the Euler delta.
        sigma = ctx.sigmas_device[step.step_index]
        sigma_next = ctx.sigmas_device[step.step_index + 1]
        dt = sigma_next - sigma
        sigma_val = float(ctx.sigmas_host[step.step_index])
        sigma_next_val = float(ctx.sigmas_host[step.step_index + 1])

        stage1_guider_params = self._get_ltx2_stage1_guider_params(batch, ctx.stage)
        model_inputs = self._prepare_ltx2_model_inputs(
            ctx, step, batch, server_args, sigma
        )
        batch_size = int(model_inputs.latent_model_input.shape[0])
        base_model_kwargs = self._build_ltx2_base_model_kwargs(ctx, batch, model_inputs)

        # 5. Run the branch-specific LTX forward path and apply CFG/guider logic.
        prompt_attention_mask = self._get_ltx_prompt_attention_mask(
            batch,
            is_ltx23_variant=(
                ctx.is_ltx23_variant and not ctx.use_ltx23_legacy_one_stage
            ),
        )
        use_official_cfg_path = stage1_guider_params is None
        if use_official_cfg_path:
            do_two_branch_cfg = batch.do_classifier_free_guidance
            if ctx.stage == "stage2" and is_ltx2_two_stage_pipeline_name(
                server_args.pipeline_class_name
            ):
                # official two-stage stage 2 is a distilled positive-only denoiser
                do_two_branch_cfg = False
            cfg_parallel = server_args.enable_cfg_parallel and do_two_branch_cfg
            cfg_rank = get_classifier_free_guidance_rank() if cfg_parallel else 0

            if cfg_parallel:
                if cfg_rank == 0:
                    encoder_hidden_states = batch.prompt_embeds[0]
                    audio_encoder_hidden_states = batch.audio_prompt_embeds[0]
                    encoder_attention_mask = prompt_attention_mask
                elif cfg_rank == 1:
                    encoder_hidden_states = batch.negative_prompt_embeds[0]
                    audio_encoder_hidden_states = batch.negative_audio_prompt_embeds[0]
                    encoder_attention_mask = self._get_ltx_prompt_attention_mask(
                        batch,
                        is_ltx23_variant=(
                            ctx.is_ltx23_variant and not ctx.use_ltx23_legacy_one_stage
                        ),
                        negative=True,
                    )
                else:
                    encoder_hidden_states = batch.prompt_embeds[0]
                    audio_encoder_hidden_states = batch.audio_prompt_embeds[0]
                    encoder_attention_mask = prompt_attention_mask
                model_kwargs = self._build_ltx2_model_kwargs(
                    ctx,
                    base_model_kwargs,
                    encoder_hidden_states=encoder_hidden_states,
                    audio_encoder_hidden_states=audio_encoder_hidden_states,
                    encoder_attention_mask=encoder_attention_mask,
                )
            else:
                model_kwargs = self._build_ltx2_model_kwargs(
                    ctx,
                    base_model_kwargs,
                    encoder_hidden_states=batch.prompt_embeds[0],
                    audio_encoder_hidden_states=batch.audio_prompt_embeds[0],
                    encoder_attention_mask=prompt_attention_mask,
                )
                if do_two_branch_cfg:
                    cfg_batch_size = batch_size * 2
                    model_kwargs = self._repeat_ltx2_model_kwargs_batch(
                        model_kwargs, cfg_batch_size
                    )
                    model_kwargs["encoder_hidden_states"] = torch.cat(
                        [batch.negative_prompt_embeds[0], batch.prompt_embeds[0]],
                        dim=0,
                    )
                    model_kwargs["audio_encoder_hidden_states"] = torch.cat(
                        [
                            batch.negative_audio_prompt_embeds[0],
                            batch.audio_prompt_embeds[0],
                        ],
                        dim=0,
                    )
                    if self._should_pass_ltx2_text_attention_mask(ctx):
                        repeated_attention_mask = self._cat_or_none(
                            [
                                self._get_ltx_prompt_attention_mask(
                                    batch,
                                    is_ltx23_variant=(
                                        ctx.is_ltx23_variant
                                        and not ctx.use_ltx23_legacy_one_stage
                                    ),
                                    negative=True,
                                ),
                                prompt_attention_mask,
                            ]
                        )
                        model_kwargs["encoder_attention_mask"] = repeated_attention_mask
                        model_kwargs["audio_encoder_attention_mask"] = (
                            repeated_attention_mask
                        )
            model_kwargs = self._use_cached_ltx2_prompt_kv(ctx, step, model_kwargs)

            with self._ltx2_model_forward_context(ctx, step):
                model_video, model_audio = self._ltx2_call_current_model(
                    ctx, step, model_kwargs
                )

            model_video = model_video.float()
            model_audio = model_audio.float()
            if cfg_parallel:
                model_video, model_audio = self._combine_cfg_parallel_av(
                    model_video, model_audio, float(batch.guidance_scale), cfg_rank
                )
            elif do_two_branch_cfg:
                model_video_uncond, model_video_text = model_video.chunk(2)
                model_audio_uncond, model_audio_text = model_audio.chunk(2)
                model_video = model_video_uncond + (
                    batch.guidance_scale * (model_video_text - model_video_uncond)
                )
                model_audio = model_audio_uncond + (
                    batch.guidance_scale * (model_audio_text - model_audio_uncond)
                )

            if self.sampler_name == "res2s":
                # HQ stage-2 uses RK2 res2s here to match official LTX-2.3 HQ
                # output. Without this path the scheduler falls back to Euler
                # and loses ~3.7 dB against the official canonical.
                def _stage2_midpoint_model_call(
                    video_latents: torch.Tensor,
                    audio_latents: torch.Tensor,
                    sigma_value: torch.Tensor,
                ) -> tuple[
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor | None,
                    torch.Tensor | None,
                ]:
                    original_video_latents = ctx.latents
                    original_audio_latents = ctx.audio_latents
                    ctx.latents = video_latents
                    ctx.audio_latents = audio_latents
                    try:
                        model_inputs_local = self._prepare_ltx2_model_inputs(
                            ctx, step, batch, server_args, sigma_value
                        )
                        batch_size_local = int(
                            model_inputs_local.latent_model_input.shape[0]
                        )
                        base_model_kwargs_local = self._build_ltx2_base_model_kwargs(
                            ctx, batch, model_inputs_local
                        )
                        model_kwargs_local = self._build_ltx2_model_kwargs(
                            ctx,
                            base_model_kwargs_local,
                            encoder_hidden_states=batch.prompt_embeds[0],
                            audio_encoder_hidden_states=batch.audio_prompt_embeds[0],
                            encoder_attention_mask=prompt_attention_mask,
                        )
                        if do_two_branch_cfg:
                            cfg_batch_size = batch_size_local * 2
                            model_kwargs_local = self._repeat_ltx2_model_kwargs_batch(
                                model_kwargs_local, cfg_batch_size
                            )
                            model_kwargs_local["encoder_hidden_states"] = torch.cat(
                                [
                                    batch.negative_prompt_embeds[0],
                                    batch.prompt_embeds[0],
                                ],
                                dim=0,
                            )
                            model_kwargs_local["audio_encoder_hidden_states"] = (
                                torch.cat(
                                    [
                                        batch.negative_audio_prompt_embeds[0],
                                        batch.audio_prompt_embeds[0],
                                    ],
                                    dim=0,
                                )
                            )
                            if self._should_pass_ltx2_text_attention_mask(ctx):
                                repeated_attention_mask = self._cat_or_none(
                                    [
                                        self._get_ltx_prompt_attention_mask(
                                            batch,
                                            is_ltx23_variant=(
                                                ctx.is_ltx23_variant
                                                and not ctx.use_ltx23_legacy_one_stage
                                            ),
                                            negative=True,
                                        ),
                                        prompt_attention_mask,
                                    ]
                                )
                                model_kwargs_local["encoder_attention_mask"] = (
                                    repeated_attention_mask
                                )
                                model_kwargs_local["audio_encoder_attention_mask"] = (
                                    repeated_attention_mask
                                )

                        with self._ltx2_model_forward_context(ctx, step):
                            mid_v, mid_a = self._ltx2_call_current_model(
                                ctx, step, model_kwargs_local
                            )

                        mid_v = mid_v.float()
                        mid_a = mid_a.float()
                        if do_two_branch_cfg:
                            mid_v_u, mid_v_t = mid_v.chunk(2)
                            mid_a_u, mid_a_t = mid_a.chunk(2)
                            mid_v = mid_v_u + batch.guidance_scale * (mid_v_t - mid_v_u)
                            mid_a = mid_a_u + batch.guidance_scale * (mid_a_t - mid_a_u)
                        return (
                            mid_v,
                            mid_a,
                            model_inputs_local.timestep_video,
                            model_inputs_local.timestep_audio,
                        )
                    finally:
                        ctx.latents = original_video_latents
                        ctx.audio_latents = original_audio_latents

                ctx.latents, ctx.audio_latents = self._ltx2_stage2_res2s_step(
                    ctx=ctx,
                    batch=batch,
                    sigma=sigma,
                    sigma_next=sigma_next,
                    model_video_velocity=model_video,
                    model_audio_velocity=model_audio,
                    model_video_timestep=model_inputs.timestep_video,
                    model_audio_timestep=model_inputs.timestep_audio,
                    midpoint_model_call=_stage2_midpoint_model_call,
                )
            else:
                ctx.latents = ctx.scheduler.step(
                    model_video,
                    step.t_device,
                    ctx.latents,
                    **rollout_step_kwargs(batch),
                    return_dict=False,
                )[0]
                ctx.audio_latents = ctx.audio_scheduler.step(
                    model_audio, step.t_device, ctx.audio_latents, return_dict=False
                )[0]
                if ctx.denoise_mask is not None and ctx.clean_latent is not None:
                    ctx.latents = (
                        ctx.latents.float() * ctx.denoise_mask
                        + ctx.clean_latent.float() * (1.0 - ctx.denoise_mask)
                    ).to(dtype=ctx.latents.dtype)
            ctx.latents = self.post_forward_for_ti2v_task(
                batch, server_args, ctx.reserved_frames_mask, ctx.latents, ctx.z
            )
            return

        encoder_hidden_states = batch.prompt_embeds[0]
        audio_encoder_hidden_states = batch.audio_prompt_embeds[0]
        encoder_attention_mask = prompt_attention_mask
        negative_encoder_hidden_states = batch.negative_prompt_embeds[0]
        negative_audio_encoder_hidden_states = batch.negative_audio_prompt_embeds[0]
        negative_encoder_attention_mask = self._get_ltx_prompt_attention_mask(
            batch,
            is_ltx23_variant=(
                ctx.is_ltx23_variant and not ctx.use_ltx23_legacy_one_stage
            ),
            negative=True,
        )

        video_skip = self._ltx2_should_skip_step(
            step.step_index, int(stage1_guider_params["video_skip_step"])
        )
        audio_skip = self._ltx2_should_skip_step(
            step.step_index, int(stage1_guider_params["audio_skip_step"])
        )
        need_perturbed = (
            float(stage1_guider_params["video_stg_scale"]) != 0.0
            or float(stage1_guider_params["audio_stg_scale"]) != 0.0
        )
        need_modality = (
            float(stage1_guider_params["video_modality_scale"]) != 1.0
            or float(stage1_guider_params["audio_modality_scale"]) != 1.0
        )
        # Legacy LTX-2.3 one-stage runs the same guidance passes, so CFG
        # parallel splits them across ranks like the other LTX-2 paths.
        stage1_cfg_parallel = server_args.enable_cfg_parallel
        stage1_cfg_rank = (
            get_classifier_free_guidance_rank() if stage1_cfg_parallel else 0
        )
        stage1_cfg_world_size = (
            get_classifier_free_guidance_world_size() if stage1_cfg_parallel else 1
        )
        video_gather, audio_gather = self._ltx2_sp_whole_latent_gathers(
            batch, server_args
        )
        # Legacy LTX-2.3 one-stage batches its guidance passes into one forward
        # (perturbation masks are exact per item; only GEMM/attention rounding
        # can move with the batch size). quality="exact" keeps the reference
        # one-pass-per-forward schedule, which is bit-identical to it.
        use_legacy_exact_passes = ctx.use_ltx23_legacy_one_stage and not (
            quality_allows(batch.quality, "lossless")
        )
        # NOTE: this flag must be identical across all SP ranks so that every
        # rank executes the same number of model-forward calls (each of which
        # contains NCCL collectives).
        use_split_stage1_guided_passes = (
            server_args.pipeline_class_name == "LTX2TwoStageHQPipeline"
            or use_legacy_exact_passes
            or (
                is_ltx2_two_stage_pipeline_name(server_args.pipeline_class_name)
                and int(getattr(batch, "ltx2_num_image_tokens", 0)) > 0
            )
        )
        # "Perturbation" means disabling selected attention paths
        # for that item (self-attention blocks or audio/video cross-attention)
        # to compute STG/modality guidance.
        #

        # Decide whether to use different pass kwargs for split model calls
        # 1. HQ splits the expanded batch into one-item model calls. Since each
        # call has only one perturbation setting, pass the disable options
        # directly as model arguments.
        # 2. TI2V/non-HQ may keep several expanded
        # items with different settings in one model call, so it needs
        # perturbation_configs: one config dict per expanded item.
        use_split_pass_kwargs = (
            server_args.pipeline_class_name == "LTX2TwoStageHQPipeline"
            or use_legacy_exact_passes
        )
        skip_v2a_cross_attn_for_video_gt = bool(
            batch.extra.get("ltx2_skip_v2a_cross_attn_for_video_gt", False)
        )

        def evaluate_stage1_guided_x0(
            *,
            video_latents: torch.Tensor,
            audio_latents: torch.Tensor,
            sigma_value: torch.Tensor,
            update_skip_cache: bool,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            original_video_latents = ctx.latents
            original_audio_latents = ctx.audio_latents
            ctx.latents = video_latents
            ctx.audio_latents = audio_latents
            try:
                model_inputs_local = self._prepare_ltx2_model_inputs(
                    ctx, step, batch, server_args, sigma_value
                )
                batch_size_local = int(model_inputs_local.latent_model_input.shape[0])
                base_model_kwargs_local = self._build_ltx2_base_model_kwargs(
                    ctx, batch, model_inputs_local
                )

                pass_specs: list[LTX2GuidancePassSpec] = [
                    LTX2GuidancePassSpec(
                        name="cond",
                        encoder_hidden_states=encoder_hidden_states,
                        audio_encoder_hidden_states=audio_encoder_hidden_states,
                        encoder_attention_mask=encoder_attention_mask,
                        disable_v2a_cross_attn=skip_v2a_cross_attn_for_video_gt,
                    ),
                    LTX2GuidancePassSpec(
                        name="neg",
                        encoder_hidden_states=negative_encoder_hidden_states,
                        audio_encoder_hidden_states=negative_audio_encoder_hidden_states,
                        encoder_attention_mask=negative_encoder_attention_mask,
                        disable_v2a_cross_attn=skip_v2a_cross_attn_for_video_gt,
                    ),
                ]
                if need_perturbed:
                    pass_specs.append(
                        LTX2GuidancePassSpec(
                            name="perturbed",
                            encoder_hidden_states=encoder_hidden_states,
                            audio_encoder_hidden_states=audio_encoder_hidden_states,
                            encoder_attention_mask=encoder_attention_mask,
                            skip_video_self_attn_blocks=tuple(
                                stage1_guider_params["video_stg_blocks"]
                            ),
                            skip_audio_self_attn_blocks=tuple(
                                stage1_guider_params["audio_stg_blocks"]
                            ),
                            disable_v2a_cross_attn=skip_v2a_cross_attn_for_video_gt,
                        )
                    )
                if need_modality:
                    pass_specs.append(
                        LTX2GuidancePassSpec(
                            name="modality",
                            encoder_hidden_states=encoder_hidden_states,
                            audio_encoder_hidden_states=audio_encoder_hidden_states,
                            encoder_attention_mask=encoder_attention_mask,
                            disable_a2v_cross_attn=True,
                            disable_v2a_cross_attn=True,
                        )
                    )

                execution_pass_specs = (
                    [
                        pass_spec
                        for index, pass_spec in enumerate(pass_specs)
                        if index % stage1_cfg_world_size == stage1_cfg_rank
                    ]
                    if stage1_cfg_parallel
                    else pass_specs
                )
                num_execution_passes = len(execution_pass_specs)
                if num_execution_passes == 0:
                    raise ValueError(
                        "LTX2 stage-1 CFG parallel degree exceeds guidance pass count."
                    )
                expanded_batch_size = batch_size_local * num_execution_passes

                def build_pass_kwargs(
                    specs: list[LTX2GuidancePassSpec],
                ) -> dict[str, object]:
                    kwargs = self._repeat_ltx2_model_kwargs_batch(
                        base_model_kwargs_local, batch_size_local * len(specs)
                    )
                    return self._build_ltx2_model_kwargs(
                        ctx,
                        kwargs,
                        encoder_hidden_states=torch.cat(
                            [spec.encoder_hidden_states for spec in specs], dim=0
                        ),
                        audio_encoder_hidden_states=torch.cat(
                            [spec.audio_encoder_hidden_states for spec in specs],
                            dim=0,
                        ),
                        encoder_attention_mask=self._cat_or_none(
                            [spec.encoder_attention_mask for spec in specs]
                        ),
                    )

                stg_prefix_block = self._ltx2_stg_shared_prefix_block(
                    step, execution_pass_specs, stage1_cfg_parallel
                )
                if use_split_stage1_guided_passes:
                    batched_model_kwargs = build_pass_kwargs(execution_pass_specs)
                    split_sizes = [1] * expanded_batch_size
                    split_pass_specs = tuple(
                        pass_spec
                        for pass_spec in execution_pass_specs
                        for _ in range(batch_size_local)
                    )
                    split_perturbation_configs = (
                        ()
                        if use_split_pass_kwargs
                        else self._build_ltx2_guidance_perturbation_configs(
                            execution_pass_specs, batch_size_local
                        )
                    )
                    # cond rows run before the perturbed rows (pass order), so
                    # each perturbed row resumes from its cond row's block input.
                    stg_captures: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                    batched_video_chunks = []
                    batched_audio_chunks = []
                    with self._ltx2_model_forward_context(ctx, step):
                        for index, (model_kwargs_chunk, pass_spec) in enumerate(
                            zip(
                                self._split_ltx2_model_kwargs(
                                    batched_model_kwargs, split_sizes
                                ),
                                split_pass_specs,
                                strict=True,
                            )
                        ):
                            if use_split_pass_kwargs:
                                self._apply_ltx2_guidance_pass_kwargs(
                                    model_kwargs_chunk, pass_spec
                                )
                            else:
                                model_kwargs_chunk["perturbation_configs"] = (
                                    split_perturbation_configs[index],
                                )
                            row = index % batch_size_local
                            capture = (
                                stg_prefix_block is not None
                                and pass_spec.name == "cond"
                            )
                            if capture:
                                model_kwargs_chunk["ltx2_stg_capture_block"] = (
                                    stg_prefix_block
                                )
                            elif (
                                stg_prefix_block is not None
                                and pass_spec.name == "perturbed"
                            ):
                                resume_video, resume_audio = stg_captures.pop(row)
                                model_kwargs_chunk.update(
                                    ltx2_stg_resume_block=stg_prefix_block,
                                    ltx2_stg_resume_hidden_states=resume_video,
                                    ltx2_stg_resume_audio_hidden_states=resume_audio,
                                )
                            outputs = self._ltx2_call_current_model(
                                ctx, step, model_kwargs_chunk
                            )
                            video_chunk, audio_chunk = outputs[0], outputs[1]
                            if capture:
                                stg_captures[row] = outputs[2]
                            batched_video_chunks.append(video_chunk)
                            batched_audio_chunks.append(audio_chunk)

                    batched_video = torch.cat(batched_video_chunks, dim=0)
                    batched_audio = torch.cat(batched_audio_chunks, dim=0)
                elif (
                    stg_prefix_block is not None
                    and quality_allows(batch.quality, "lossless")
                    and not self._ltx2_dit_has_quantized_linears(step.current_model)
                ):
                    # Splitting the batched call changes its batch size, which
                    # can move GEMM/attention rounding, so "exact" keeps the
                    # single batched forward. A quantized DiT keeps it too: an
                    # activation scale shared across the batch's rows (online
                    # FP8 on MI300X) would give the split-off STG rows other
                    # FP8 codes.
                    # One batched call for every pass but the perturbed one, which
                    # records the cond rows at the first STG block; then the
                    # perturbed pass runs only the blocks from there on.
                    main_specs = [
                        spec
                        for spec in execution_pass_specs
                        if spec.name != "perturbed"
                    ]
                    perturbed_spec = next(
                        spec
                        for spec in execution_pass_specs
                        if spec.name == "perturbed"
                    )
                    cond_pos = [spec.name for spec in main_specs].index("cond")
                    cond_rows = slice(
                        cond_pos * batch_size_local, (cond_pos + 1) * batch_size_local
                    )
                    main_kwargs = build_pass_kwargs(main_specs)
                    main_kwargs["perturbation_configs"] = (
                        self._build_ltx2_guidance_perturbation_configs(
                            main_specs, batch_size_local
                        )
                    )
                    main_kwargs["ltx2_stg_capture_block"] = stg_prefix_block
                    perturbed_kwargs = build_pass_kwargs([perturbed_spec])
                    perturbed_kwargs["perturbation_configs"] = (
                        self._build_ltx2_guidance_perturbation_configs(
                            [perturbed_spec], batch_size_local
                        )
                    )
                    with self._ltx2_model_forward_context(ctx, step):
                        main_video, main_audio, (block_video, block_audio) = (
                            self._ltx2_call_current_model(ctx, step, main_kwargs)
                        )
                        perturbed_kwargs.update(
                            ltx2_stg_resume_block=stg_prefix_block,
                            ltx2_stg_resume_hidden_states=block_video[cond_rows],
                            ltx2_stg_resume_audio_hidden_states=block_audio[cond_rows],
                        )
                        perturbed_video, perturbed_audio = (
                            self._ltx2_call_current_model(ctx, step, perturbed_kwargs)
                        )
                    by_name = {
                        spec.name: (video_chunk, audio_chunk)
                        for spec, video_chunk, audio_chunk in zip(
                            main_specs,
                            main_video.chunk(len(main_specs), dim=0),
                            main_audio.chunk(len(main_specs), dim=0),
                            strict=True,
                        )
                    }
                    by_name["perturbed"] = (perturbed_video, perturbed_audio)
                    batched_video = torch.cat(
                        [by_name[spec.name][0] for spec in execution_pass_specs], dim=0
                    )
                    batched_audio = torch.cat(
                        [by_name[spec.name][1] for spec in execution_pass_specs], dim=0
                    )
                else:
                    batched_model_kwargs = build_pass_kwargs(execution_pass_specs)
                    perturbation_configs = (
                        self._build_ltx2_guidance_perturbation_configs(
                            execution_pass_specs, batch_size_local
                        )
                    )
                    batched_model_kwargs["perturbation_configs"] = perturbation_configs
                    with self._ltx2_model_forward_context(ctx, step):
                        batched_video, batched_audio = self._ltx2_call_current_model(
                            ctx, step, batched_model_kwargs
                        )

                batched_video = batched_video.float()
                batched_audio = batched_audio.float()
                pass_outputs = {
                    pass_spec.name: (
                        video_chunk,
                        audio_chunk,
                    )
                    for pass_spec, video_chunk, audio_chunk in zip(
                        execution_pass_specs,
                        batched_video.chunk(num_execution_passes, dim=0),
                        batched_audio.chunk(num_execution_passes, dim=0),
                        strict=True,
                    )
                }
                if not stage1_cfg_parallel:
                    v_pos, a_v_pos = pass_outputs["cond"]
                    v_neg, a_v_neg = pass_outputs["neg"]
                    v_ptb, a_v_ptb = pass_outputs.get("perturbed", (None, None))
                    v_mod, a_v_mod = pass_outputs.get("modality", (None, None))

                # x0 scales by sigma in fp32 either way; the tensor form avoids a sync
                video_sigma_for_x0: torch.Tensor = sigma_value
                audio_sigma_for_x0: torch.Tensor = sigma_value
                if ctx.use_ltx23_hq_timestep_semantics:
                    video_sigma_for_x0 = model_inputs_local.timestep_video
                    audio_sigma_for_x0 = model_inputs_local.timestep_audio
                elif ctx.denoise_mask is not None:
                    video_sigma_for_x0 = sigma_value.to(
                        device=video_latents.device, dtype=torch.float32
                    ) * ctx.denoise_mask.squeeze(-1)

                if stage1_cfg_parallel:
                    guided_video, guided_audio = (
                        self._ltx2_combine_guided_x0_parallel_av(
                            video_latents=video_latents,
                            audio_latents=audio_latents,
                            local_video_velocities={
                                name: output[0] for name, output in pass_outputs.items()
                            },
                            local_audio_velocities={
                                name: output[1] for name, output in pass_outputs.items()
                            },
                            video_sigma=video_sigma_for_x0,
                            audio_sigma=audio_sigma_for_x0,
                            video_cfg_scale=float(
                                stage1_guider_params["video_cfg_scale"]
                            ),
                            video_stg_scale=float(
                                stage1_guider_params["video_stg_scale"]
                            ),
                            video_rescale_scale=float(
                                stage1_guider_params["video_rescale_scale"]
                            ),
                            video_modality_scale=float(
                                stage1_guider_params["video_modality_scale"]
                            ),
                            audio_cfg_scale=float(
                                stage1_guider_params["audio_cfg_scale"]
                            ),
                            audio_stg_scale=float(
                                stage1_guider_params["audio_stg_scale"]
                            ),
                            audio_rescale_scale=float(
                                stage1_guider_params["audio_rescale_scale"]
                            ),
                            audio_modality_scale=float(
                                stage1_guider_params["audio_modality_scale"]
                            ),
                            video_gather=video_gather,
                            audio_gather=audio_gather,
                        )
                    )
                    if video_skip and ctx.last_denoised_video is not None:
                        denoised_video_local = ctx.last_denoised_video
                    else:
                        denoised_video_local = guided_video
                        if update_skip_cache:
                            ctx.last_denoised_video = guided_video

                    if audio_skip and ctx.last_denoised_audio is not None:
                        denoised_audio_local = ctx.last_denoised_audio
                    else:
                        denoised_audio_local = guided_audio
                        if update_skip_cache:
                            ctx.last_denoised_audio = guided_audio
                else:
                    denoised_video_local = self._ltx2_velocity_to_x0(
                        video_latents, v_pos, video_sigma_for_x0
                    )
                    denoised_audio_local = self._ltx2_velocity_to_x0(
                        audio_latents, a_v_pos, audio_sigma_for_x0
                    )
                    denoised_video_neg = self._ltx2_velocity_to_x0(
                        video_latents, v_neg, video_sigma_for_x0
                    )
                    denoised_audio_neg = self._ltx2_velocity_to_x0(
                        audio_latents, a_v_neg, audio_sigma_for_x0
                    )
                    denoised_video_perturbed = (
                        None
                        if v_ptb is None
                        else self._ltx2_velocity_to_x0(
                            video_latents, v_ptb, video_sigma_for_x0
                        )
                    )
                    denoised_audio_perturbed = (
                        None
                        if a_v_ptb is None
                        else self._ltx2_velocity_to_x0(
                            audio_latents, a_v_ptb, audio_sigma_for_x0
                        )
                    )
                    denoised_video_modality = (
                        None
                        if v_mod is None
                        else self._ltx2_velocity_to_x0(
                            video_latents, v_mod, video_sigma_for_x0
                        )
                    )
                    denoised_audio_modality = (
                        None
                        if a_v_mod is None
                        else self._ltx2_velocity_to_x0(
                            audio_latents, a_v_mod, audio_sigma_for_x0
                        )
                    )

                    guided_video = self._ltx2_calculate_guided_x0(
                        cond=denoised_video_local,
                        uncond_text=denoised_video_neg,
                        uncond_perturbed=(
                            denoised_video_perturbed
                            if denoised_video_perturbed is not None
                            else 0.0
                        ),
                        uncond_modality=(
                            denoised_video_modality
                            if denoised_video_modality is not None
                            else 0.0
                        ),
                        cfg_scale=float(stage1_guider_params["video_cfg_scale"]),
                        stg_scale=float(stage1_guider_params["video_stg_scale"]),
                        rescale_scale=float(
                            stage1_guider_params["video_rescale_scale"]
                        ),
                        modality_scale=float(
                            stage1_guider_params["video_modality_scale"]
                        ),
                        gather=video_gather,
                    )
                    if video_skip and ctx.last_denoised_video is not None:
                        denoised_video_local = ctx.last_denoised_video
                    else:
                        denoised_video_local = guided_video
                        if update_skip_cache:
                            ctx.last_denoised_video = guided_video

                    guided_audio = self._ltx2_calculate_guided_x0(
                        cond=denoised_audio_local,
                        uncond_text=denoised_audio_neg,
                        uncond_perturbed=(
                            denoised_audio_perturbed
                            if denoised_audio_perturbed is not None
                            else 0.0
                        ),
                        uncond_modality=(
                            denoised_audio_modality
                            if denoised_audio_modality is not None
                            else 0.0
                        ),
                        cfg_scale=float(stage1_guider_params["audio_cfg_scale"]),
                        stg_scale=float(stage1_guider_params["audio_stg_scale"]),
                        rescale_scale=float(
                            stage1_guider_params["audio_rescale_scale"]
                        ),
                        modality_scale=float(
                            stage1_guider_params["audio_modality_scale"]
                        ),
                        gather=audio_gather,
                    )
                    if audio_skip and ctx.last_denoised_audio is not None:
                        denoised_audio_local = ctx.last_denoised_audio
                    else:
                        denoised_audio_local = guided_audio
                        if update_skip_cache:
                            ctx.last_denoised_audio = guided_audio

                denoised_video_local = self._ltx2_apply_clean_latent_mask(
                    denoised_video_local, ctx
                )
                return denoised_video_local, denoised_audio_local
            finally:
                ctx.latents = original_video_latents
                ctx.audio_latents = original_audio_latents

        denoised_video, denoised_audio = evaluate_stage1_guided_x0(
            video_latents=ctx.latents,
            audio_latents=ctx.audio_latents,
            sigma_value=sigma,
            update_skip_cache=True,
        )

        if self.sampler_name == "res2s":
            if sigma_val == 0.0 or sigma_next_val == 0.0:
                next_video_latents = denoised_video.to(dtype=ctx.latents.dtype)
                next_audio_latents = denoised_audio.to(dtype=ctx.audio_latents.dtype)
            else:
                sigma_d = sigma.double()
                sigma_next_d = sigma_next.double()
                if ctx.use_ltx23_hq_timestep_semantics:
                    # host copies of the same fp32 sigmas: reading the device ones syncs
                    h = self._ltx2_res2s_step_size_scalar(
                        torch.tensor(sigma_val, dtype=torch.float64),
                        torch.tensor(sigma_next_val, dtype=torch.float64),
                    )
                    a21, b1, b2 = self._ltx2_get_res2s_coefficients_scalar(h)
                    h_value = h
                else:
                    h = -torch.log(torch.clamp(sigma_next_d / sigma_d, min=1e-12))
                    a21, b1, b2 = self._ltx2_get_res2s_coefficients(h)
                    h_value = float(h.item())
                sub_sigma = torch.sqrt(torch.clamp(sigma_d * sigma_next_d, min=0.0))

                anchor_video = ctx.latents.double()
                anchor_audio = ctx.audio_latents.double()
                eps1_video = denoised_video.double() - anchor_video
                eps1_audio = denoised_audio.double() - anchor_audio

                midpoint_video_deterministic = anchor_video + h * a21 * eps1_video
                midpoint_audio_deterministic = anchor_audio + h * a21 * eps1_audio

                substep_video_noise = (
                    self._ltx2_res2s_noise_like(
                        ctx.latents, ctx, substep=True, batch=batch
                    ).float()
                    if ctx.use_native_hq_res2s_sde_noise
                    else self._randn_like_with_batch_generators(
                        ctx.latents, batch
                    ).float()
                )
                substep_audio_noise = (
                    self._ltx2_res2s_noise_like(
                        ctx.audio_latents,
                        ctx,
                        substep=True,
                        batch=batch,
                        is_audio=True,
                    ).float()
                    if ctx.use_native_hq_res2s_sde_noise
                    else self._randn_like_with_batch_generators(
                        ctx.audio_latents, batch
                    ).float()
                )

                midpoint_video_latents = self._ltx2_res2s_sde_step(
                    sample=anchor_video,
                    denoised_sample=midpoint_video_deterministic,
                    sigma=sigma_d,
                    sigma_next=sub_sigma,
                    noise=substep_video_noise,
                    terminal=False,
                )
                midpoint_audio_latents = self._ltx2_res2s_sde_step(
                    sample=anchor_audio,
                    denoised_sample=midpoint_audio_deterministic,
                    sigma=sigma_d,
                    sigma_next=sub_sigma,
                    noise=substep_audio_noise,
                    terminal=False,
                )

                midpoint_video_model_latents = self._ltx2_apply_clean_latent_mask(
                    midpoint_video_latents.to(dtype=ctx.latents.dtype),
                    ctx,
                )
                midpoint_audio_model_latents = midpoint_audio_latents.to(
                    dtype=ctx.audio_latents.dtype
                )

                if h_value < 0.5 and sigma_val > 0.03:
                    x_mid_v = midpoint_video_latents.double()
                    x_mid_a = midpoint_audio_latents.double()
                    anchor_video, eps1_video = self._ltx2_bongmath_anchor_refine(
                        h, a21, x_mid_v, denoised_video.double()
                    )
                    anchor_audio, eps1_audio = self._ltx2_bongmath_anchor_refine(
                        h, a21, x_mid_a, denoised_audio.double()
                    )

                midpoint_denoised_video, midpoint_denoised_audio = (
                    evaluate_stage1_guided_x0(
                        video_latents=midpoint_video_model_latents,
                        audio_latents=midpoint_audio_model_latents,
                        sigma_value=sub_sigma,
                        update_skip_cache=False,
                    )
                )
                eps2_video = midpoint_denoised_video.double() - anchor_video
                eps2_audio = midpoint_denoised_audio.double() - anchor_audio

                next_video_deterministic = anchor_video + h * (
                    b1 * eps1_video + b2 * eps2_video
                )
                next_audio_deterministic = anchor_audio + h * (
                    b1 * eps1_audio + b2 * eps2_audio
                )

                step_video_noise = (
                    self._ltx2_res2s_noise_like(
                        ctx.latents, ctx, substep=False, batch=batch
                    ).float()
                    if ctx.use_native_hq_res2s_sde_noise
                    else self._randn_like_with_batch_generators(
                        ctx.latents, batch
                    ).float()
                )
                step_audio_noise = (
                    self._ltx2_res2s_noise_like(
                        ctx.audio_latents,
                        ctx,
                        substep=False,
                        batch=batch,
                        is_audio=True,
                    ).float()
                    if ctx.use_native_hq_res2s_sde_noise
                    else self._randn_like_with_batch_generators(
                        ctx.audio_latents, batch
                    ).float()
                )
                sde_sigma = sigma if ctx.use_ltx23_hq_timestep_semantics else sigma_d
                sde_sigma_next = (
                    sigma_next if ctx.use_ltx23_hq_timestep_semantics else sigma_next_d
                )
                next_video_latents = self._ltx2_res2s_sde_step(
                    sample=anchor_video,
                    denoised_sample=next_video_deterministic,
                    sigma=sde_sigma,
                    sigma_next=sde_sigma_next,
                    noise=step_video_noise,
                    terminal=False,
                )
                next_audio_latents = self._ltx2_res2s_sde_step(
                    sample=anchor_audio,
                    denoised_sample=next_audio_deterministic,
                    sigma=sde_sigma,
                    sigma_next=sde_sigma_next,
                    noise=step_audio_noise,
                    terminal=False,
                )

                next_video_latents = self._ltx2_apply_clean_latent_mask(
                    next_video_latents.to(dtype=ctx.latents.dtype),
                    ctx,
                )
                next_audio_latents = next_audio_latents.to(
                    dtype=ctx.audio_latents.dtype
                )
        else:
            if sigma_val == 0.0:
                v_video = torch.zeros_like(denoised_video)
                v_audio = torch.zeros_like(denoised_audio)
            else:
                v_video = (
                    (ctx.latents.float() - denoised_video.float()) / sigma_val
                ).to(ctx.latents.dtype)
                v_audio = (
                    (ctx.audio_latents.float() - denoised_audio.float()) / sigma_val
                ).to(ctx.audio_latents.dtype)

            next_video_latents = (ctx.latents.float() + v_video.float() * dt).to(
                dtype=ctx.latents.dtype
            )
            next_audio_latents = (ctx.audio_latents.float() + v_audio.float() * dt).to(
                dtype=ctx.audio_latents.dtype
            )

        ctx.latents = next_video_latents
        ctx.audio_latents = next_audio_latents
        ctx.latents = self.post_forward_for_ti2v_task(
            batch, server_args, ctx.reserved_frames_mask, ctx.latents, ctx.z
        )

    def _record_trajectory(
        self,
        ctx: LTX2DenoisingContext,
        step: DenoisingStepState,
        batch: Req,
        server_args: ServerArgs,
    ) -> None:
        """Record audio trajectory alongside the base video trajectory."""
        super()._record_trajectory(ctx, step, batch, server_args)
        if batch.return_trajectory_latents and ctx.audio_latents is not None:
            ctx.trajectory_audio_latents.append(ctx.audio_latents)

    def _finalize_denoising_loop(
        self, ctx: LTX2DenoisingContext, batch: Req, server_args: ServerArgs
    ) -> None:
        """Expose audio latents before delegating to AV-aware postprocessing."""
        batch.audio_latents = ctx.audio_latents
        batch.extra.pop(LTX2_REFERENCE_KEY, None)
        self._post_denoising_loop(
            batch=batch,
            latents=ctx.latents,
            trajectory_latents=ctx.trajectory_latents,
            trajectory_timesteps=ctx.trajectory_timesteps,
            trajectory_audio_latents=ctx.trajectory_audio_latents,
            server_args=server_args,
            is_warmup=ctx.is_warmup,
        )

    def _post_denoising_loop(
        self,
        batch: Req,
        latents: torch.Tensor,
        trajectory_latents: list,
        trajectory_timesteps: list,
        server_args: ServerArgs,
        trajectory_audio_latents: list | None = None,
        is_warmup: bool = False,
        *args,
        **kwargs,
    ):
        """Trim SP token padding before delegating to the base finalizer."""
        if trajectory_audio_latents:
            batch.trajectory_audio_latents = torch.stack(
                trajectory_audio_latents, dim=1
            ).cpu()
        latents = self._truncate_sp_padded_token_latents(batch, latents)
        super()._post_denoising_loop(
            batch=batch,
            latents=latents,
            trajectory_latents=trajectory_latents,
            trajectory_timesteps=trajectory_timesteps,
            server_args=server_args,
            is_warmup=is_warmup,
        )

    def _get_prompt_embeds_validator(self, batch: Req):
        """Allow either tensor or list prompt embeddings for LTX-2 prompts."""
        return lambda x: V.is_tensor(x) or V.list_not_empty(x)

    def _get_negative_prompt_embeds_validator(self, batch: Req):
        """Allow either tensor or list negative prompt embeddings for LTX-2 CFG."""
        return lambda x: (
            (not batch.do_classifier_free_guidance)
            or V.is_tensor(x)
            or V.list_not_empty(x)
        )
