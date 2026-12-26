# SPDX-License-Identifier: Apache-2.0
"""
MOVA-specific pipeline stages.

Sequence Parallelism (SP) Support:
- Video latents are sharded along the sequence dimension (T*H*W) after patchify
- Audio latents are sharded along the sequence dimension (L) after patchify
- USPAttention handles all-to-all communication internally
- Latents are gathered before unpatchify to restore full sequence
"""

from __future__ import annotations

import functools
import inspect

import torch
import torch.nn as nn
from diffusers.utils.torch_utils import randn_tensor

from sglang.kernels.ops.diffusion import (
    MOVA_FUSED_OPS,
    can_use_mova_fused_norm,
    mova_gated_residual_layernorm,
)
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.distributed import (
    get_local_torch_device,
)
from sglang.multimodal_gen.runtime.distributed.communication_op import (
    cfg_model_parallel_all_reduce,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_cfg_group,
    get_classifier_free_guidance_rank,
)
from sglang.multimodal_gen.runtime.distributed.parallelism.sequence import (
    SpShard,
    gather_seq,
    shard_seq,
    tail_attn_meta,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentUse,
)
from sglang.multimodal_gen.runtime.models.bridges.mova_dual_tower import (
    rope_cos_sin_cache,
)

# Both audio and video DiT use the same sinusoidal_embedding_1d function
# Import from mova_video_dit where it's defined (mova_audio_dit re-exports it)
from sglang.multimodal_gen.runtime.models.dits.mova_video_dit import (
    sinusoidal_embedding_1d,
)
from sglang.multimodal_gen.runtime.observability.perf_logger import StageProfiler
from sglang.multimodal_gen.runtime.observability.profiler import SGLDiffusionProfiler
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import (
    PipelineStage,
    StageParallelismType,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.decoding import (
    _ensure_tensor_decode_output,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
    toggle_quality_fusions,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.validators import (
    StageValidators as V,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.validators import (
    VerificationResult,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import ServerArgs, get_global_server_args
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.utils.precision import (
    autocast_context as precision_autocast_context,
)
from sglang.multimodal_gen.runtime.utils.precision import (
    temporary_module_fp32_dtype,
    temporary_modules_fp32_dtype,
)
from sglang.multimodal_gen.runtime.utils.precision_types import PRECISION_TO_TYPE
from sglang.multimodal_gen.runtime.utils.torch_compile import (
    resolve_torch_compile_kwargs,
)

_is_npu = current_platform.is_npu()
logger = init_logger(__name__)


class MOVALatentPreparationStage(PipelineStage):
    """Prepare video/audio noise latents for MOVA."""

    def __init__(self, audio_vae, require_vae_embedding: bool = True) -> None:
        super().__init__()
        self.audio_vae = audio_vae
        self.require_vae_embedding = require_vae_embedding

    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        batch_size = batch.batch_size
        num_frames = batch.num_frames
        if num_frames is None:
            raise ValueError("num_frames is required for MOVA")

        audio_num_samples = int(self.audio_vae.sample_rate * num_frames / batch.fps)

        video_shape = server_args.pipeline_config.prepare_latent_shape(
            batch, batch_size, num_frames
        )
        audio_shape = server_args.pipeline_config.prepare_audio_latent_shape(
            batch_size, audio_num_samples, self.audio_vae
        )

        device = get_local_torch_device()
        generator = batch.generator
        if isinstance(generator, list) and len(generator) != batch_size:
            raise ValueError(
                f"You have passed a list of generators of length {len(generator)}, but requested an effective batch"
                f" size of {batch_size}. Make sure the batch size matches the length of the generators."
            )

        dit_dtype = PRECISION_TO_TYPE[server_args.pipeline_config.dit_precision]
        batch.latents = randn_tensor(
            video_shape, generator=generator, device=device, dtype=dit_dtype
        )
        batch.audio_latents = randn_tensor(
            audio_shape, generator=generator, device=device, dtype=dit_dtype
        )

        if batch.image_latent is not None:
            batch.y = batch.image_latent.to(device=device, dtype=dit_dtype)
        elif self.require_vae_embedding:
            raise ValueError("MOVA requires reference image latents for denoising")
        return batch


class MOVATimestepPreparationStage(PipelineStage):
    """Prepare paired timesteps for MOVA."""

    def __init__(self, scheduler) -> None:
        super().__init__()
        self.scheduler = scheduler

    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        scheduler = self.scheduler
        scheduler.set_timesteps(
            batch.num_inference_steps,
            denoising_strength=1.0,
            shift=getattr(batch, "sigma_shift", scheduler.shift),
        )
        scheduler.set_pair_postprocess_by_name(
            "dual_sigma_shift",
            visual_shift=getattr(batch, "visual_shift", 5.0),
            audio_shift=getattr(batch, "audio_shift", 5.0),
        )
        paired = scheduler.get_pairs()
        batch.paired_timesteps = paired
        batch.timesteps = paired
        batch.scheduler = scheduler
        return batch


class MOVADenoisingStage(PipelineStage):
    """Run MOVA dual-tower denoising loop."""

    def __init__(self, video_dit, video_dit_2, audio_dit, dual_tower_bridge, scheduler):
        super().__init__()
        self.video_dit = video_dit
        self.video_dit_2 = video_dit_2
        self.audio_dit = audio_dit
        self.dual_tower_bridge = dual_tower_bridge
        self.scheduler = scheduler
        self._cache_dit_enabled = False
        self._torch_compiled = False
        # _rope_freqs memo: the key it was built for and its RoPE tables
        self._rope_freqs_cache_key = None
        self._rope_freqs_cache = None
        self._self_rope_cos_sin_cache = None
        self._mounted_quality: str | None = None

    def component_uses(
        self, server_args: ServerArgs, stage_name: str | None = None
    ) -> list[ComponentUse]:
        stage_name = self._component_stage_name(stage_name)
        uses = [
            ComponentUse(stage_name, "audio_dit"),
            ComponentUse(stage_name, "dual_tower_bridge"),
            ComponentUse(
                stage_name,
                "video_dit",
                phase="video_dit",
                preferred_ready_after_request=True,
                memory_intensive=True,
            ),
        ]
        if self.video_dit_2 is not None:
            uses.append(
                ComponentUse(
                    stage_name,
                    "video_dit_2",
                    phase="video_dit_2",
                    memory_intensive=True,
                )
            )
        return uses

    @property
    def role_affinity(self) -> RoleType:
        return RoleType.DENOISER

    @property
    def parallelism_type(self) -> StageParallelismType:
        if get_global_server_args().enable_cfg_parallel:
            return StageParallelismType.CFG_PARALLEL
        return StageParallelismType.REPLICATED

    def _predict(
        self,
        visual_dit,
        visual_latents,
        audio_latents,
        y,
        context,
        timestep,
        audio_timestep,
        video_fps,
        timestep_index: int,
        attn_metadata,
        forward_batch: Req | None = None,
    ):
        quality = getattr(
            getattr(forward_batch, "sampling_params", None), "quality", "exact"
        )
        # Set forward context for distributed attention (USPAttention)
        with set_forward_context(
            current_timestep=timestep_index,
            attn_metadata=attn_metadata,
            forward_batch=forward_batch,
            quality=quality,
        ):
            return self.inference_single_step(
                visual_dit=visual_dit,
                visual_latents=visual_latents,
                audio_latents=audio_latents,
                y=y,
                context=context,
                timestep=timestep,
                audio_timestep=audio_timestep,
                video_fps=video_fps,
            )

    def _cfg_combine(self, pos, neg, guidance_scale, cfg_rank, enable_cfg_parallel):
        if not enable_cfg_parallel:
            return neg + guidance_scale * (pos - neg)
        if cfg_rank == 0:
            partial = guidance_scale * pos
        else:
            partial = (1 - guidance_scale) * neg
        return cfg_model_parallel_all_reduce(partial)

    def _maybe_enable_torch_compile(
        self,
        module: nn.Module,
        server_args: ServerArgs,
        model_config: object | None = None,
    ):
        """
        Compile a module with torch.compile, and enable inductor overlap tweak if available.
        No-op if torch compile is disabled or the object is not a nn.Module.
        """
        if not server_args.enable_torch_compile or not isinstance(module, nn.Module):
            return
        if current_platform.is_hip():
            logger.warning(
                "Skipping torch.compile for %s on ROCm because the current "
                "HIPRTC/Inductor path can emit invalid bf16 kernels.",
                module.__class__.__name__,
            )
            return
        compile_kwargs, mode = resolve_torch_compile_kwargs(
            "SGLANG_TORCH_COMPILE_MODE",
            config=model_config,
            default="max-autotune-no-cudagraphs",
            module=module,
            enable_inductor_compute_comm_overlap=True,
        )
        if current_platform.is_npu():
            logger.info(
                "Compiling %s with torchair backend on NPU",
                module.__class__.__name__,
            )
        else:
            logger.info("Compiling %s with mode: %s", module.__class__.__name__, mode)

        # TODO(triple-mu): support customized fullgraph and dynamic in the future
        module.compile(**compile_kwargs)

    def _maybe_compile_dits(self, server_args: ServerArgs):
        if self._torch_compiled or not server_args.enable_torch_compile:
            return
        module_configs = [
            (self.video_dit, server_args.pipeline_config.dit_config),
            (self.video_dit_2, server_args.pipeline_config.dit_config),
            (self.audio_dit, server_args.pipeline_config.audio_dit_config),
        ]
        for module, model_config in module_configs:
            if module is not None:
                self._maybe_enable_torch_compile(module, server_args, model_config)
        self._torch_compiled = True

    def verify_input(self, batch: Req, server_args: ServerArgs) -> VerificationResult:
        """Verify denoising stage inputs."""
        result = VerificationResult()
        result.add_check("y", batch.y, V.is_tensor)
        result.add_check("paired_timesteps", batch.paired_timesteps, V.is_tensor)
        result.add_check("latents", batch.latents, V.is_tensor)
        result.add_check("audio_latents", batch.audio_latents, V.is_tensor)
        result.add_check("prompt_embeds", batch.prompt_embeds, V.list_not_empty)
        result.add_check(
            "negative_prompt_embeds",
            batch.negative_prompt_embeds,
            lambda x: not batch.do_classifier_free_guidance or V.list_not_empty(x),
        )
        result.add_check(
            "num_inference_steps", batch.num_inference_steps, V.positive_int
        )
        result.add_check("guidance_scale", batch.guidance_scale, V.non_negative_float)
        result.add_check(
            "guidance_rescale", batch.guidance_rescale, V.non_negative_float
        )
        result.add_check(
            "do_classifier_free_guidance",
            batch.do_classifier_free_guidance,
            V.bool_value,
        )
        return result

    def verify_output(self, batch: Req, server_args: ServerArgs) -> VerificationResult:
        """Verify denoising stage outputs."""
        result = VerificationResult()
        result.add_check("latents", batch.latents, V.is_tensor)
        result.add_check("audio_latents", batch.audio_latents, V.is_tensor)
        return result

    def step_profile(self):
        profiler = SGLDiffusionProfiler.get_instance()
        if profiler:
            profiler.step_denoising_step()

    def rescale_noise_cfg(
        self, noise_cfg, noise_pred_text, guidance_rescale=0.0
    ) -> torch.Tensor:
        """
        Rescale noise prediction according to guidance_rescale.

        Based on findings of "Common Diffusion Noise Schedules and Sample Steps are Flawed"
        (https://arxiv.org/pdf/2305.08891.pdf), Section 3.4.
        """
        std_text = noise_pred_text.std(
            dim=list(range(1, noise_pred_text.ndim)), keepdim=True
        )
        std_cfg = noise_cfg.std(dim=list(range(1, noise_cfg.ndim)), keepdim=True)
        noise_pred_rescaled = noise_cfg * (std_text / std_cfg)
        noise_cfg = (
            guidance_rescale * noise_pred_rescaled + (1 - guidance_rescale) * noise_cfg
        )
        return noise_cfg

    def prepare_extra_func_kwargs(self, func, kwargs) -> dict[str, object]:
        if not kwargs:
            return {}

        if isinstance(func, functools.partial) and func.args:
            func = getattr(func.args[0], "_original_forward", func)

        target_func = inspect.unwrap(func)
        params = inspect.signature(target_func).parameters
        return {k: v for k, v in kwargs.items() if k in params}

    def _build_attn_metadata(
        self, i: int, batch: Req, server_args: ServerArgs
    ) -> object | None:
        return None

    def _select_visual_dit(
        self,
        timestep: float,
        boundary_ratio: float | None,
        scheduler,
    ):
        if boundary_ratio is None or self.video_dit_2 is None:
            self._manage_video_dit_use(self.video_dit, "video_dit")
            return self.video_dit

        boundary_timestep = boundary_ratio * scheduler.num_train_timesteps
        if timestep >= boundary_timestep:
            current_model = self.video_dit
            current_name = "video_dit"
        else:
            current_model = self.video_dit_2
            current_name = "video_dit_2"

        self._manage_video_dit_use(current_model, current_name)
        return current_model

    def _manage_video_dit_use(
        self, current_model: nn.Module, default_name: str
    ) -> bool:
        manager = self._component_residency_manager
        if manager is None:
            return False

        component_name = manager.component_name_for_module(current_model, default_name)
        use = ComponentUse(
            stage_name=self._active_component_stage_name(),
            component_name=component_name,
            phase=component_name,
            preferred_ready_after_request=component_name == "video_dit",
            memory_intensive=True,
        )
        manager.begin_use(use, module=current_model)
        return True

    def _ensure_shared_models_on_device(self):
        """Ensure shared denoising modules are on the active device when cpu offload is enabled."""
        manager = self._component_residency_manager
        if manager is None:
            return
        stage_name = self._active_component_stage_name()
        manager.ensure_ready(
            ComponentUse(stage_name, "audio_dit"),
            module=self.audio_dit,
        )
        manager.ensure_ready(
            ComponentUse(stage_name, "dual_tower_bridge"),
            module=self.dual_tower_bridge,
        )

    def _apply_guidance_rescale(
        self,
        noise_pred,
        noise_pred_text,
        guidance_rescale,
        cfg_rank,
        enable_cfg_parallel,
    ):
        if guidance_rescale <= 0.0:
            return noise_pred
        if enable_cfg_parallel:
            std_cfg = noise_pred.std(dim=list(range(1, noise_pred.ndim)), keepdim=True)
            if cfg_rank == 0:
                assert noise_pred_text is not None
                std_text = noise_pred_text.std(
                    dim=list(range(1, noise_pred_text.ndim)), keepdim=True
                )
            else:
                std_text = torch.empty_like(std_cfg)
            std_text = get_cfg_group().broadcast(std_text, src=0)
            noise_pred_rescaled = noise_pred * (std_text / std_cfg)
            return guidance_rescale * noise_pred_rescaled + (1 - guidance_rescale) * (
                noise_pred
            )
        return self.rescale_noise_cfg(noise_pred, noise_pred_text, guidance_rescale)

    def _maybe_toggle_quality_fusions(self, batch: Req) -> None:
        quality = getattr(
            getattr(batch, "sampling_params", None), "quality", "lossless"
        )
        if quality == getattr(self, "_mounted_quality", None):
            return
        modules = [
            m
            for m in (
                getattr(self, "video_dit", None),
                getattr(self, "video_dit_2", None),
                getattr(self, "audio_dit", None),
                getattr(self, "dual_tower_bridge", None),
            )
            if isinstance(m, nn.Module)
        ]
        if modules:
            toggle_quality_fusions(modules, quality)
        self._mounted_quality = quality

    @torch.no_grad()
    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        self._maybe_compile_dits(server_args)
        self._ensure_shared_models_on_device()
        self._maybe_toggle_quality_fusions(batch)

        paired_timesteps = batch.paired_timesteps
        if paired_timesteps is None:
            raise ValueError("paired_timesteps must be set for MOVA")
        scheduler = batch.scheduler
        if scheduler is None:
            raise ValueError("scheduler must be set for MOVA denoising")

        y = batch.y if batch.y is not None else batch.image_latent
        if getattr(self.video_dit, "require_vae_embedding", False) and y is None:
            raise ValueError("MOVA requires reference image latents for denoising")

        boundary_ratio = server_args.pipeline_config.boundary_ratio
        total_steps = paired_timesteps.shape[0]
        # device copy of the host schedule, uploaded once; the host one drives steps
        paired_timesteps_device = paired_timesteps.to(device=get_local_torch_device())
        cfg_rank = get_classifier_free_guidance_rank()
        enable_cfg_parallel = server_args.enable_cfg_parallel

        is_warmup = batch.is_warmup
        extra_step_kwargs = self.prepare_extra_func_kwargs(
            scheduler.step_from_to,
            getattr(batch, "extra_step_kwargs", None) or {},
        )

        metrics = getattr(batch, "metrics", None)
        perf_dump_path_provided = getattr(batch, "perf_dump_path", None) is not None

        with self.progress_bar(total=total_steps, batch=batch) as progress_bar:
            for idx_step in range(total_steps):
                with StageProfiler(
                    f"denoising_step_{idx_step}",
                    logger=logger,
                    metrics=metrics,
                    perf_dump_path_provided=perf_dump_path_provided,
                    record_as_step=True,
                ):
                    pair_t = paired_timesteps[idx_step]
                    pair_t_device = paired_timesteps_device[idx_step].unsqueeze(-1)
                    if getattr(pair_t, "shape", None) == (2,):
                        timestep, audio_timestep = pair_t
                        timestep_device, audio_timestep_device = pair_t_device
                    else:
                        timestep = pair_t
                        audio_timestep = pair_t
                        timestep_device = audio_timestep_device = pair_t_device

                    cur_visual_dit = self._select_visual_dit(
                        timestep.item(), boundary_ratio, scheduler
                    )

                    attn_metadata = self._build_attn_metadata(
                        idx_step, batch, server_args
                    )

                    if not batch.do_classifier_free_guidance:
                        visual_noise_pred, audio_noise_pred = self._predict(
                            cur_visual_dit,
                            batch.latents,
                            batch.audio_latents,
                            y,
                            batch.prompt_embeds[0],
                            timestep_device,
                            audio_timestep_device,
                            batch.fps,
                            idx_step,
                            attn_metadata,
                            batch,
                        )
                    else:
                        if enable_cfg_parallel:
                            if cfg_rank == 0:
                                pos = self._predict(
                                    cur_visual_dit,
                                    batch.latents,
                                    batch.audio_latents,
                                    y,
                                    batch.prompt_embeds[0],
                                    timestep_device,
                                    audio_timestep_device,
                                    batch.fps,
                                    idx_step,
                                    attn_metadata,
                                    batch,
                                )
                                neg = (None, None)
                            else:
                                pos = (None, None)
                                neg = self._predict(
                                    cur_visual_dit,
                                    batch.latents,
                                    batch.audio_latents,
                                    y,
                                    batch.negative_prompt_embeds[0],
                                    timestep_device,
                                    audio_timestep_device,
                                    batch.fps,
                                    idx_step,
                                    attn_metadata,
                                    batch,
                                )
                        else:
                            pos = self._predict(
                                cur_visual_dit,
                                batch.latents,
                                batch.audio_latents,
                                y,
                                batch.prompt_embeds[0],
                                timestep_device,
                                audio_timestep_device,
                                batch.fps,
                                idx_step,
                                attn_metadata,
                                batch,
                            )
                            neg = self._predict(
                                cur_visual_dit,
                                batch.latents,
                                batch.audio_latents,
                                y,
                                batch.negative_prompt_embeds[0],
                                timestep_device,
                                audio_timestep_device,
                                batch.fps,
                                idx_step,
                                attn_metadata,
                                batch,
                            )

                        visual_noise_pred = self._cfg_combine(
                            pos[0] if pos[0] is not None else neg[0],
                            neg[0] if neg[0] is not None else pos[0],
                            batch.guidance_scale,
                            cfg_rank,
                            enable_cfg_parallel,
                        )
                        audio_noise_pred = self._cfg_combine(
                            pos[1] if pos[1] is not None else neg[1],
                            neg[1] if neg[1] is not None else pos[1],
                            batch.guidance_scale,
                            cfg_rank,
                            enable_cfg_parallel,
                        )

                        if batch.guidance_rescale > 0.0:
                            visual_noise_pred = self._apply_guidance_rescale(
                                visual_noise_pred,
                                pos[0],
                                batch.guidance_rescale,
                                cfg_rank,
                                enable_cfg_parallel,
                            )
                            audio_noise_pred = self._apply_guidance_rescale(
                                audio_noise_pred,
                                pos[1],
                                batch.guidance_rescale,
                                cfg_rank,
                                enable_cfg_parallel,
                            )

                    if idx_step + 1 < total_steps:
                        next_pair_t = paired_timesteps[idx_step + 1]
                        if getattr(next_pair_t, "shape", None) == (2,):
                            next_timestep, next_audio_timestep = next_pair_t
                        else:
                            next_timestep = next_pair_t
                            next_audio_timestep = next_pair_t
                    else:
                        next_timestep = None
                        next_audio_timestep = None

                    batch.latents = scheduler.step_from_to(
                        visual_noise_pred,
                        timestep,
                        next_timestep,
                        batch.latents,
                        **extra_step_kwargs,
                    )
                    batch.audio_latents = scheduler.step_from_to(
                        audio_noise_pred,
                        audio_timestep,
                        next_audio_timestep,
                        batch.audio_latents,
                        **extra_step_kwargs,
                    )

                    self.check_cancelled(batch)
                    if progress_bar is not None:
                        progress_bar.update()
                    if not is_warmup:
                        self.step_profile()

        self._finish_active_component_use()
        # the tables are request-sized; free them before decoding
        self._rope_freqs_cache_key = self._rope_freqs_cache = None
        self._self_rope_cos_sin_cache = None

        return batch

    def _shard_sequence_for_sp(
        self, x: torch.Tensor, dim: int = 1
    ) -> tuple[torch.Tensor, SpShard]:
        """Tail-padded even shard along the sequence dim (sp_shard.shard_seq)."""
        return shard_seq(x, dim=dim)

    def _gather_sequence_from_sp(
        self, x: torch.Tensor, shard: SpShard, dim: int = 1
    ) -> torch.Tensor:
        """Gather an SP-sharded tensor and trim the tail padding."""
        return gather_seq(x, shard.orig_len, dim=dim)

    def _rope_freqs(
        self,
        visual_dit,
        grid_size: tuple[int, int, int],
        audio_len: int,
        video_fps: float,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """SP-sharded RoPE tables: (visual, audio) self-attention, (visual, audio) bridge.

        They depend only on the request's shape and fps, so they are built once and
        reused by every step: per forward, the self-attention tables were uploaded
        with blocking copies and every bridge layer rebuilt its cos/sin caches
        """
        key = (visual_dit, grid_size, audio_len, video_fps, dtype, device)
        if key == self._rope_freqs_cache_key:
            return self._rope_freqs_cache
        t, h, w = grid_size
        f = audio_len

        # Build visual freqs for full sequence
        visual_dit._init_freqs()
        if _is_npu:
            # TODO: remove this when torch.complex128 is supported for torch.cat on NPU
            visual_freqs = tuple(
                freq.to(device=device, dtype=torch.complex64)
                for freq in visual_dit.freqs
            )
        else:
            visual_freqs = tuple(freq.to(device) for freq in visual_dit.freqs)
        visual_freqs = torch.cat(
            [
                visual_freqs[0][:t].view(t, 1, 1, -1).expand(t, h, w, -1),
                visual_freqs[1][:h].view(1, h, 1, -1).expand(t, h, w, -1),
                visual_freqs[2][:w].view(1, 1, w, -1).expand(t, h, w, -1),
            ],
            dim=-1,
        ).reshape(t * h * w, 1, -1)

        # Build audio freqs for full sequence
        self.audio_dit._init_freqs()
        if _is_npu:
            # TODO: remove this when torch.complex128 is supported for torch.cat on NPU
            audio_freqs = tuple(
                freq.to(device=device, dtype=torch.complex64)
                for freq in self.audio_dit.freqs
            )
        else:
            audio_freqs = tuple(freq.to(device) for freq in self.audio_dit.freqs)
        audio_freqs = torch.cat(
            [
                audio_freqs[0][:f].view(f, -1).expand(f, -1),
                audio_freqs[1][:f].view(f, -1).expand(f, -1),
                audio_freqs[2][:f].view(f, -1).expand(f, -1),
            ],
            dim=-1,
        ).reshape(f, 1, -1)

        # Shard freqs to match local sequence length
        visual_freqs, _ = self._shard_sequence_for_sp(visual_freqs, dim=0)
        audio_freqs, _ = self._shard_sequence_for_sp(audio_freqs, dim=0)

        visual_bridge_freqs, audio_bridge_freqs = (
            self.dual_tower_bridge.build_aligned_freqs(
                video_fps=video_fps,
                grid_size=grid_size,
                audio_steps=audio_len,
                device=device,
                dtype=dtype,
            )
        )
        if visual_bridge_freqs is not None:
            visual_bridge_freqs = rope_cos_sin_cache(
                [
                    self._shard_sequence_for_sp(rope_cos_sin, dim=1)[0]
                    for rope_cos_sin in visual_bridge_freqs
                ]
            )
        if audio_bridge_freqs is not None:
            audio_bridge_freqs = rope_cos_sin_cache(
                [
                    self._shard_sequence_for_sp(rope_cos_sin, dim=1)[0]
                    for rope_cos_sin in audio_bridge_freqs
                ]
            )
        if device.type == "cuda":
            visual_self_cos_sin = torch.cat(
                [
                    visual_freqs.real.squeeze(1).to(dtype=torch.float32),
                    visual_freqs.imag.squeeze(1).to(dtype=torch.float32),
                ],
                dim=-1,
            ).contiguous()
            audio_self_cos_sin = torch.cat(
                [
                    audio_freqs.real.squeeze(1).to(dtype=torch.float32),
                    audio_freqs.imag.squeeze(1).to(dtype=torch.float32),
                ],
                dim=-1,
            ).contiguous()
            self._self_rope_cos_sin_cache = (visual_self_cos_sin, audio_self_cos_sin)
        else:
            self._self_rope_cos_sin_cache = (None, None)
        self._rope_freqs_cache_key = key
        self._rope_freqs_cache = (
            visual_freqs,
            audio_freqs,
            visual_bridge_freqs,
            audio_bridge_freqs,
        )
        return self._rope_freqs_cache

    def inference_single_step(
        self,
        visual_dit,
        visual_latents: torch.Tensor,
        audio_latents: torch.Tensor,
        y,
        context: torch.Tensor,
        timestep: torch.Tensor,
        audio_timestep: torch.Tensor,
        video_fps: float,
    ):
        """
        Single inference step for MOVA dual-tower denoising.

        Supports Sequence Parallelism (SP):
        - After patchify, sequences are sharded across SP ranks
        - USPAttention handles distributed attention communication
        - Before unpatchify, sequences are gathered back
        """
        model_dtype = visual_dit.time_embedding.fc_in.weight.dtype
        device = visual_latents.device

        visual_context = context.to(device=device, dtype=model_dtype)
        audio_context = context.to(device=device, dtype=model_dtype)

        # See [Note] Use temporary_module_fp32_dtype for the upcast on CPU.
        autocast_ctx = (
            torch.autocast(
                device_type=current_platform.device_type, dtype=torch.float32
            )
            if current_platform.device_type != "cpu"
            else temporary_modules_fp32_dtype(
                [
                    visual_dit.time_embedding,
                    visual_dit.time_projection,
                    self.audio_dit.time_embedding,
                    self.audio_dit.time_projection,
                ]
            )
        )
        with autocast_ctx:
            visual_t = visual_dit.time_embedding(
                sinusoidal_embedding_1d(visual_dit.freq_dim, timestep)
            )
            visual_t_mod, _ = visual_dit.time_projection(visual_t)
            visual_t_mod = visual_t_mod.unflatten(1, (6, visual_dit.dim))

            audio_t = self.audio_dit.time_embedding(
                sinusoidal_embedding_1d(self.audio_dit.freq_dim, audio_timestep)
            )
            audio_t_mod, _ = self.audio_dit.time_projection(audio_t)
            audio_t_mod = audio_t_mod.unflatten(1, (6, self.audio_dit.dim))

        visual_t = visual_t.to(model_dtype)
        visual_t_mod = visual_t_mod.to(model_dtype)
        audio_t = audio_t.to(model_dtype)
        audio_t_mod = audio_t_mod.to(model_dtype)

        visual_context_emb = visual_dit.text_embedding(visual_context)
        audio_context_emb = self.audio_dit.text_embedding(audio_context)

        visual_x = visual_latents.to(model_dtype)
        audio_x = audio_latents.to(model_dtype)

        if getattr(visual_dit, "require_vae_embedding", False):
            visual_x = torch.cat([visual_x, y], dim=1)

        # Patchify visual latents
        visual_x, (t, h, w) = visual_dit.patchify(visual_x)
        grid_size = (t, h, w)

        # Patchify audio latents
        audio_x, (f,) = self.audio_dit.patchify(audio_x, None)

        visual_freqs, audio_freqs, visual_bridge_freqs, audio_bridge_freqs = (
            self._rope_freqs(
                visual_dit, grid_size, f, video_fps, visual_x.dtype, visual_x.device
            )
        )

        # Shard sequences for SP
        visual_x, visual_shard = self._shard_sequence_for_sp(visual_x, dim=1)
        audio_x, audio_shard = self._shard_sequence_for_sp(audio_x, dim=1)

        # Tail-pad meta so self-attention excludes SP padding (built once per
        # step, shared by every block).
        visual_attn_meta = tail_attn_meta(
            visual_shard, visual_x.shape[0], visual_x.device
        )
        audio_attn_meta = tail_attn_meta(audio_shard, audio_x.shape[0], audio_x.device)

        self_cos_sin = getattr(self, "_self_rope_cos_sin_cache", None) or (None, None)
        visual_self_cos_sin, audio_self_cos_sin = self_cos_sin

        # Forward through dual-tower DiT
        visual_x, audio_x = self.forward_dual_tower_dit(
            visual_dit=visual_dit,
            visual_x=visual_x,
            audio_x=audio_x,
            visual_context=visual_context_emb,
            audio_context=audio_context_emb,
            visual_t_mod=visual_t_mod,
            audio_t_mod=audio_t_mod,
            visual_freqs=visual_freqs,
            audio_freqs=audio_freqs,
            visual_bridge_freqs=visual_bridge_freqs,
            audio_bridge_freqs=audio_bridge_freqs,
            grid_size=grid_size,
            visual_attn_meta=visual_attn_meta,
            audio_attn_meta=audio_attn_meta,
            visual_self_cos_sin=visual_self_cos_sin,
            audio_self_cos_sin=audio_self_cos_sin,
        )

        # Gather sequences back from SP before head/unpatchify
        visual_x = self._gather_sequence_from_sp(visual_x, visual_shard, dim=1)
        audio_x = self._gather_sequence_from_sp(audio_x, audio_shard, dim=1)

        visual_output = visual_dit.head(visual_x, visual_t)
        visual_output = visual_dit.unpatchify(visual_output, grid_size)

        audio_output = self.audio_dit.head(audio_x, audio_t)
        audio_output = self.audio_dit.unpatchify(audio_output, (f,))

        return visual_output.float(), audio_output.float()

    def forward_dual_tower_dit(
        self,
        visual_dit,
        visual_x: torch.Tensor,
        audio_x: torch.Tensor,
        visual_context: torch.Tensor,
        audio_context: torch.Tensor,
        visual_t_mod: torch.Tensor,
        audio_t_mod: torch.Tensor,
        visual_freqs: torch.Tensor,
        audio_freqs: torch.Tensor,
        visual_bridge_freqs: torch.Tensor | None,
        audio_bridge_freqs: torch.Tensor | None,
        grid_size: tuple[int, int, int],
        condition_scale: float | None = 1.0,
        a2v_condition_scale: float | None = None,
        v2a_condition_scale: float | None = None,
        visual_attn_meta: dict | None = None,
        audio_attn_meta: dict | None = None,
        visual_self_cos_sin: torch.Tensor | None = None,
        audio_self_cos_sin: torch.Tensor | None = None,
    ):
        """
        Forward pass through dual-tower DiT with cross-modal interaction.

        Sequence Parallelism (SP) Support:
        - visual_x and audio_x are already sharded along sequence dimension
        - visual_freqs and audio_freqs match the local sequence length
        - USPAttention in self-attention handles distributed communication
        - LocalAttention in cross-attention operates on local sequence vs replicated context
        - Cross-modal attention (dual_tower_bridge) uses LocalAttention (no SP communication)

        Args:
            visual_bridge_freqs: bridge RoPE cos_sin_cache of the visual sequence
            audio_bridge_freqs: bridge RoPE cos_sin_cache of the audio sequence
        """
        min_layers = min(len(visual_dit.blocks), len(self.audio_dit.blocks))
        visual_layers = len(visual_dit.blocks)

        use_fused = (
            MOVA_FUSED_OPS.is_enabled(visual_dit)
            and not getattr(self, "_torch_compiled", False)
            and can_use_mova_fused_norm(visual_x, visual_x)
            and can_use_mova_fused_norm(audio_x, audio_x)
        )
        if not use_fused:
            for layer_idx in range(min_layers):
                visual_block = visual_dit.blocks[layer_idx]
                audio_block = self.audio_dit.blocks[layer_idx]

                # Cross-modal interaction via dual tower bridge
                # Bridge operations (PerFrameAttentionPooling, RoPE) expect full sequences
                # When SP is enabled, we need to gather before bridge and shard after
                if self.dual_tower_bridge.should_interact(layer_idx, "a2v"):
                    visual_x, audio_x = self.dual_tower_bridge(
                        layer_idx,
                        visual_x,
                        audio_x,
                        x_freqs=visual_bridge_freqs,
                        y_freqs=audio_bridge_freqs,
                        a2v_condition_scale=a2v_condition_scale,
                        v2a_condition_scale=v2a_condition_scale,
                        condition_scale=condition_scale,
                        video_grid_size=grid_size,
                    )

                # Self-attention and FFN in DiT blocks
                visual_x = visual_block(
                    visual_x,
                    visual_context,
                    visual_t_mod,
                    visual_freqs,
                    attn_mask_meta=visual_attn_meta,
                )
                audio_x = audio_block(
                    audio_x,
                    audio_context,
                    audio_t_mod,
                    audio_freqs,
                    attn_mask_meta=audio_attn_meta,
                )

            # Process remaining visual layers (if visual has more layers than audio)
            for layer_idx in range(min_layers, visual_layers):
                visual_block = visual_dit.blocks[layer_idx]
                visual_x = visual_block(
                    visual_x,
                    visual_context,
                    visual_t_mod,
                    visual_freqs,
                    attn_mask_meta=visual_attn_meta,
                )

            return visual_x, audio_x

        bridge = self.dual_tower_bridge
        visual_y_normed: torch.Tensor | None = None
        audio_y_normed: torch.Tensor | None = None
        next_visual_input: torch.Tensor | None = None
        next_visual_mods: tuple[torch.Tensor, ...] | None = None
        next_audio_input: torch.Tensor | None = None
        next_audio_mods: tuple[torch.Tensor, ...] | None = None

        a2v_scale_arg = (
            a2v_condition_scale if a2v_condition_scale is not None else condition_scale
        )
        v2a_scale_arg = (
            v2a_condition_scale if v2a_condition_scale is not None else condition_scale
        )

        for layer_idx in range(min_layers):
            visual_block = visual_dit.blocks[layer_idx]
            audio_block = self.audio_dit.blocks[layer_idx]
            v_mods = (
                next_visual_mods
                if next_visual_mods is not None
                else visual_block.compute_modulations(visual_t_mod)
            )
            a_mods = (
                next_audio_mods
                if next_audio_mods is not None
                else audio_block.compute_modulations(audio_t_mod)
            )
            v_input = next_visual_input
            a_input = next_audio_input
            next_visual_input = None
            next_visual_mods = None
            next_audio_input = None
            next_audio_mods = None

            if bridge.should_interact(layer_idx, "a2v"):
                cond_v, v_scale = bridge.compute_conditional_features(
                    layer_idx=layer_idx,
                    direction="a2v",
                    primary_hidden_states=visual_x,
                    condition_hidden_states=audio_x,
                    x_freqs=visual_bridge_freqs,
                    y_freqs=audio_bridge_freqs,
                    condition_scale=a2v_scale_arg,
                    video_grid_size=grid_size,
                    y_normed=audio_y_normed,
                )
                cond_a, a_scale = bridge.compute_conditional_features(
                    layer_idx=layer_idx,
                    direction="v2a",
                    primary_hidden_states=audio_x,
                    condition_hidden_states=visual_x,
                    x_freqs=audio_bridge_freqs,
                    y_freqs=visual_bridge_freqs,
                    condition_scale=v2a_scale_arg,
                    video_grid_size=grid_size,
                    y_normed=visual_y_normed,
                )
                visual_y_normed = None
                audio_y_normed = None
                if cond_v is not None:
                    v_input, visual_x = mova_gated_residual_layernorm(
                        visual_x,
                        cond_v,
                        v_scale,
                        None,
                        None,
                        v_mods[1],
                        v_mods[0],
                        visual_block.norm1.eps,
                    )
                if cond_a is not None:
                    a_input, audio_x = mova_gated_residual_layernorm(
                        audio_x,
                        cond_a,
                        a_scale,
                        None,
                        None,
                        a_mods[1],
                        a_mods[0],
                        audio_block.norm1.eps,
                    )
            else:
                visual_y_normed = None
                audio_y_normed = None

            # Look ahead to fuse end-of-block FFN gated residual with next consumer norm.
            v_next_ln = None
            v_next_scale = None
            v_next_shift = None
            v_next_eps = None
            if (
                layer_idx + 1 < min_layers
                and bridge.should_interact(layer_idx + 1, "a2v")
                and bridge.should_interact(layer_idx + 1, "v2a")
            ):
                next_v2a = bridge.video_to_audio_conditioners[str(layer_idx + 1)]
                if not next_v2a.pooled_adaln:
                    v_next_ln = next_v2a.y_norm
            elif layer_idx + 1 < visual_layers and not (
                layer_idx + 1 < min_layers
                and bridge.should_interact(layer_idx + 1, "a2v")
            ):
                next_v_block = visual_dit.blocks[layer_idx + 1]
                next_visual_mods = next_v_block.compute_modulations(visual_t_mod)
                v_next_shift = next_visual_mods[0]
                v_next_scale = next_visual_mods[1]
                v_next_eps = next_v_block.norm1.eps

            visual_x, v_aux = visual_block.forward_fused(
                visual_x,
                visual_context,
                visual_t_mod,
                visual_freqs,
                attn_mask_meta=visual_attn_meta,
                cos_sin_cache=visual_self_cos_sin,
                pre_normed_input=v_input,
                mods=v_mods,
                next_ln=v_next_ln,
                next_scale=v_next_scale,
                next_shift=v_next_shift,
                next_ln_eps=v_next_eps,
            )
            if v_next_ln is not None:
                visual_y_normed = v_aux
            elif v_next_scale is not None:
                next_visual_input = v_aux

            a_next_ln = None
            a_next_scale = None
            a_next_shift = None
            a_next_eps = None
            if layer_idx + 1 < min_layers and bridge.should_interact(
                layer_idx + 1, "a2v"
            ):
                next_a2v = bridge.audio_to_video_conditioners[str(layer_idx + 1)]
                if not next_a2v.pooled_adaln:
                    a_next_ln = next_a2v.y_norm
            elif layer_idx + 1 < min_layers:
                next_a_block = self.audio_dit.blocks[layer_idx + 1]
                next_audio_mods = next_a_block.compute_modulations(audio_t_mod)
                a_next_shift = next_audio_mods[0]
                a_next_scale = next_audio_mods[1]
                a_next_eps = next_a_block.norm1.eps

            audio_x, a_aux = audio_block.forward_fused(
                audio_x,
                audio_context,
                audio_t_mod,
                audio_freqs,
                attn_mask_meta=audio_attn_meta,
                cos_sin_cache=audio_self_cos_sin,
                pre_normed_input=a_input,
                mods=a_mods,
                next_ln=a_next_ln,
                next_scale=a_next_scale,
                next_shift=a_next_shift,
                next_ln_eps=a_next_eps,
            )
            if a_next_ln is not None:
                audio_y_normed = a_aux
            elif a_next_scale is not None:
                next_audio_input = a_aux

        for layer_idx in range(min_layers, visual_layers):
            visual_block = visual_dit.blocks[layer_idx]
            v_mods = (
                next_visual_mods
                if next_visual_mods is not None
                else visual_block.compute_modulations(visual_t_mod)
            )
            v_input = next_visual_input
            next_visual_input = None
            next_visual_mods = None

            v_next_scale = None
            v_next_shift = None
            v_next_eps = None
            if layer_idx + 1 < visual_layers:
                next_v_block = visual_dit.blocks[layer_idx + 1]
                next_visual_mods = next_v_block.compute_modulations(visual_t_mod)
                v_next_shift = next_visual_mods[0]
                v_next_scale = next_visual_mods[1]
                v_next_eps = next_v_block.norm1.eps

            visual_x, v_aux = visual_block.forward_fused(
                visual_x,
                visual_context,
                visual_t_mod,
                visual_freqs,
                attn_mask_meta=visual_attn_meta,
                cos_sin_cache=visual_self_cos_sin,
                pre_normed_input=v_input,
                mods=v_mods,
                next_scale=v_next_scale,
                next_shift=v_next_shift,
                next_ln_eps=v_next_eps,
            )
            if v_next_scale is not None:
                next_visual_input = v_aux

        return visual_x, audio_x


class MOVADecodingStage(PipelineStage):
    """Decode video and audio outputs for MOVA."""

    def __init__(self, video_vae, audio_vae) -> None:
        super().__init__()
        self.video_vae = video_vae
        self.audio_vae = audio_vae

    def component_uses(
        self, server_args: ServerArgs, stage_name: str | None = None
    ) -> list[ComponentUse]:
        stage_name = self._component_stage_name(stage_name)
        vae_dtype = PRECISION_TO_TYPE[server_args.pipeline_config.vae_precision]
        return [
            ComponentUse(stage_name, "video_vae", target_dtype=vae_dtype),
            ComponentUse(stage_name, "audio_vae"),
        ]

    @property
    def role_affinity(self) -> RoleType:
        return RoleType.DECODER

    @property
    def parallelism_type(self) -> StageParallelismType:
        if get_global_server_args().enable_cfg_parallel:
            return StageParallelismType.MAIN_RANK_ONLY
        return StageParallelismType.REPLICATED

    @torch.no_grad()
    def forward(self, batch: Req, server_args: ServerArgs) -> OutputBatch:
        vae_dtype = PRECISION_TO_TYPE[server_args.pipeline_config.vae_precision]
        vae_autocast_enabled = (
            vae_dtype != torch.float32
        ) and not server_args.disable_autocast

        with self.use_declared_component(
            component_name="video_vae",
            module=self.video_vae,
        ) as video_vae:
            assert video_vae is not None
            self.video_vae = video_vae
            video_latents = server_args.pipeline_config.denormalize_video_latents(
                batch.latents, self.video_vae
            )

            with precision_autocast_context(
                dtype=vae_dtype,
                disable_autocast=server_args.disable_autocast,
                enabled=vae_autocast_enabled,
            ):
                if server_args.pipeline_config.vae_tiling:
                    self.video_vae.enable_tiling()
                if not vae_autocast_enabled:
                    video_latents = video_latents.to(vae_dtype)
                decode_output = self.video_vae.decode(video_latents)
                video = _ensure_tensor_decode_output(decode_output)

        video = (video / 2 + 0.5).clamp(0, 1)

        with self.use_declared_component(
            component_name="audio_vae",
            module=self.audio_vae,
        ) as audio_vae:
            assert audio_vae is not None
            self.audio_vae = audio_vae
            # See [Note] Use temporary_module_fp32_dtype for the upcast on CPU.
            audio_latents = (
                batch.audio_latents.float()
                if current_platform.device_type == "cpu"
                else batch.audio_latents
            )
            autocast_ctx = (
                torch.autocast(
                    device_type=current_platform.device_type, dtype=torch.float32
                )
                if current_platform.device_type != "cpu"
                else temporary_module_fp32_dtype(self.audio_vae)
            )
            with autocast_ctx:
                audio = self.audio_vae.decode(audio_latents)
        output_batch = OutputBatch(
            output=video,
            audio=audio,
            audio_sample_rate=getattr(self.audio_vae, "sample_rate", None),
            metrics=batch.metrics,
        )
        return output_batch
