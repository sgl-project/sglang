import weakref

import torch
from torch.distributed.tensor import DTensor

from sglang.multimodal_gen.configs.pipeline_configs.ltx_2 import is_ltx23_native_variant
from sglang.multimodal_gen.runtime.distributed import (
    get_decode_parallel_world_size,
    get_sp_world_size,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_cfg_sequence_parallel_group,
    use_sequence_parallel_group,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentUse,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.strategies import (
    is_fsdp_managed_module,
)
from sglang.multimodal_gen.runtime.pipelines_core.diffusion_scheduler_utils import (
    clone_scheduler_runtime,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import (
    StageParallelismType,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.ltx_2.denoising import (
    LTX2DenoisingStage,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

# stage-2 video tokens per rank from which Ulysses over the CFG ranks runs stage 2
# faster than the main rank alone (LTX-2, 2xH200 eager: +10% at 1920, -7% at 2304)
CFG_SP_MIN_TOKENS_PER_RANK = 2304


class LTX2AVDenoisingStage(LTX2DenoisingStage):
    """
    Thin AV layer that adds audio trajectory gathering and final unpacking on top of
    the LTX-2 denoising semantics.
    """

    def __init__(self, transformer, scheduler, vae=None, audio_vae=None, **kwargs):
        super().__init__(
            transformer=transformer, scheduler=scheduler, vae=vae, **kwargs
        )
        self.audio_vae = audio_vae

    def component_uses(
        self, server_args: ServerArgs, stage_name: str | None = None
    ) -> list[ComponentUse]:
        stage_name = self._component_stage_name(stage_name)
        return [
            ComponentUse(
                stage_name=stage_name,
                component_name="transformer",
                phase="stage1",
                preferred_ready_after_request=True,
                memory_intensive=True,
            )
        ]

    def _post_denoising_loop(
        self,
        batch: Req,
        latents: torch.Tensor,
        trajectory_latents: list,
        trajectory_timesteps: list,
        trajectory_audio_latents: list,
        server_args: ServerArgs,
        is_warmup: bool = False,
        *args,
        **kwargs,
    ):
        """Finalize AV requests by gathering audio latents and unpacking both streams."""
        if trajectory_latents:
            trajectory_tensor = torch.stack(trajectory_latents, dim=1)
            trajectory_timesteps_tensor = torch.stack(trajectory_timesteps, dim=0)
        else:
            trajectory_tensor = None
            trajectory_timesteps_tensor = None

        latents, trajectory_tensor = self._postprocess_sp_latents(
            batch, latents, trajectory_tensor
        )
        latents = self._truncate_sp_padded_token_latents(batch, latents)

        if trajectory_tensor is not None and trajectory_timesteps_tensor is not None:
            batch.trajectory_timesteps = trajectory_timesteps_tensor.cpu()
            batch.trajectory_latents = trajectory_tensor.cpu()

        if trajectory_audio_latents:
            trajectory_audio_tensor = torch.stack(trajectory_audio_latents, dim=1)
            batch.trajectory_audio_latents = trajectory_audio_tensor.cpu()

        audio_latents = batch.audio_latents
        if batch.did_sp_shard_audio_latents and isinstance(audio_latents, torch.Tensor):
            audio_latents = server_args.pipeline_config.gather_audio_latents_for_sp(
                audio_latents, batch
            )
            batch.audio_latents = audio_latents

        if self.vae is None or self.audio_vae is None:
            logger.warning(
                "VAE or Audio VAE not found in DenoisingStage. Skipping unpack and denormalize."
            )
            batch.latents = latents
            batch.audio_latents = audio_latents
        else:
            latents, audio_latents = (
                server_args.pipeline_config._unpad_and_unpack_latents(
                    latents, audio_latents, batch, self.vae, self.audio_vae
                )
            )
            batch.latents = latents
            batch.audio_latents = audio_latents


class LTX2RefinementStage(LTX2AVDenoisingStage):
    """Stage-2 refinement wrapper that re-noises distilled LTX latents once."""

    def __init__(
        self,
        transformer,
        scheduler,
        distilled_sigmas,
        vae=None,
        audio_vae=None,
        pipeline=None,
        sampler_name: str = "euler",
    ):
        super().__init__(
            transformer,
            scheduler,
            vae,
            audio_vae,
            pipeline=pipeline,
            sampler_name=sampler_name,
        )
        self.distilled_sigmas = torch.tensor(distilled_sigmas)
        self._fsdp_shard_width_cache: (
            tuple[weakref.ref[torch.nn.Module], int | None] | None
        ) = None

    def _refinement_component_name(self) -> str:
        pipeline = self.pipeline() if self.pipeline else None
        if pipeline is not None and "transformer_2" not in pipeline.modules:
            return "transformer"
        return "transformer_2"

    def component_uses(
        self, server_args: ServerArgs, stage_name: str | None = None
    ) -> list[ComponentUse]:
        stage_name = self._component_stage_name(stage_name)
        return [
            ComponentUse(
                stage_name=stage_name,
                component_name=self._refinement_component_name(),
                phase="stage2",
                memory_intensive=True,
            )
        ]

    def _fsdp_shard_width(self, transformer: torch.nn.Module) -> int | None:
        cached = self._fsdp_shard_width_cache
        if cached is not None and cached[0]() is transformer:
            return cached[1]
        shard_width: int | None = None
        for param in transformer.parameters():
            if isinstance(param, DTensor):
                shard_width = param.device_mesh.size(-1)
                break
        self._fsdp_shard_width_cache = (weakref.ref(transformer), shard_width)
        return shard_width

    def _fsdp_shards_across_cfg_ranks(self) -> bool:
        if self.transformer is not None and is_fsdp_managed_module(self.transformer):
            sp_size = get_sp_world_size() if model_parallel_is_initialized() else 1
            shard_width = self._fsdp_shard_width(self.transformer)
            return True if shard_width is None else sp_size % shard_width != 0
        return (
            self.server_args.should_use_fsdp_for_component(
                self._refinement_component_name()
            )
            and self.server_args.sp_degree % self.server_args.hsdp_shard_dim != 0
        )

    @property
    def parallelism_type(self) -> StageParallelismType:
        # stage 2 is distilled and runs without CFG, so under CFG parallel the
        # main rank runs it and sends the result only when the decoder uses
        # every rank. When FSDP shards the DiT across CFG ranks, every rank in
        # the shard group must enter the stage in lockstep to avoid deadlocking
        # FSDP's all-gather.
        if self.server_args.enable_cfg_parallel:
            if self._fsdp_shards_across_cfg_ranks():
                return StageParallelismType.REPLICATED
            if (
                model_parallel_is_initialized()
                and get_decode_parallel_world_size() > 1
                and self.vae is not None
                and self.vae.use_parallel_decode
            ):
                return StageParallelismType.MAIN_RANK_ONLY_AND_SEND_TO_OTHERS
            return StageParallelismType.MAIN_RANK_ONLY
        return StageParallelismType.REPLICATED

    def _heads_support_cfg_sp(self, cfg_sp_group) -> bool:
        if (
            self.server_args.kv_gather_degree > 1
            and self.server_args.ulysses_degree == 1
        ):
            return True
        num_heads = self.server_args._dit_num_attention_heads()
        if num_heads <= 0:
            return True
        local_heads = num_heads // self.server_args.tp_size
        return local_heads % cfg_sp_group.ulysses_world_size == 0

    def _will_shard_audio_for_folded_sp(
        self, audio_latents: object, cfg_sp_group
    ) -> bool:
        pipeline_config = self.server_args.pipeline_config
        if not is_ltx23_native_variant(pipeline_config.vae_config.arch_config):
            return False
        if self._should_use_ltx23_legacy_one_stage(self.server_args):
            return False
        with use_sequence_parallel_group(cfg_sp_group):
            return pipeline_config.can_shard_audio_latents_for_sp(audio_latents)

    def _ring_fold_avoids_padding_mask(self, reqs: list[Req], cfg_sp_group) -> bool:
        # USPAttention's masked path rejects explicit padding masks under ring > 1;
        # skip folding onto ring if either video frames or SP-sharded audio tokens
        # would pad.
        if cfg_sp_group.ring_world_size <= 1:
            return True
        if self._should_use_ltx23_legacy_one_stage(self.server_args):
            return True
        folded_sp = cfg_sp_group.world_size
        pipeline_config = self.server_args.pipeline_config
        for req in reqs:
            audio_latents = req.audio_latents
            if (
                self._will_shard_audio_for_folded_sp(audio_latents, cfg_sp_group)
                and int(audio_latents.shape[1]) % folded_sp != 0
            ):
                return False
            latents = req.latents
            if isinstance(latents, torch.Tensor) and latents.ndim == 3:
                if req.height is None or req.width is None:
                    return False
                try:
                    latent_frames, _ = (
                        pipeline_config._infer_video_latent_frames_and_tokens_per_frame(
                            req, int(latents.shape[1])
                        )
                    )
                except ValueError:
                    return False
                if latent_frames % folded_sp != 0:
                    return False
        return True

    def parallelism_type_for(self, batch: Req | list[Req]) -> StageParallelismType:
        # stage 1 leaves the same latents on every CFG rank, so CFG ranks can
        # fold with SP into one sequence-parallel group once it is long enough.
        # Blackwell only amortizes the additional dispatch under CUDA graphs.
        cfg_sp_group = get_cfg_sequence_parallel_group()
        if (
            self.server_args.enable_cfg_parallel
            and cfg_sp_group is not None
            and self._heads_support_cfg_sp(cfg_sp_group)
            and (
                current_platform.is_hopper()
                or (
                    current_platform.is_blackwell()
                    and self.server_args.enable_breakable_cuda_graph
                )
            )
        ):
            reqs = batch if isinstance(batch, list) else [batch]
            # packed stage-2 video latents [B, S, C], the same shape on every rank
            tokens = min(req.latents.shape[1] for req in reqs)
            # Warm short clips without changing which ring folds need padding.
            warmup = tokens >= cfg_sp_group.world_size and all(
                req.is_warmup for req in reqs
            )
            if (
                warmup
                or tokens // cfg_sp_group.world_size >= CFG_SP_MIN_TOKENS_PER_RANK
            ) and self._ring_fold_avoids_padding_mask(reqs, cfg_sp_group):
                return StageParallelismType.SEQUENCE_PARALLEL_OVER_CFG_RANKS
        return self.parallelism_type

    @staticmethod
    def _reset_stage2_generators(batch: Req) -> None:
        generator = getattr(batch, "generator", None)
        if isinstance(generator, list) and generator:
            generator_device = str(generator[0].device)
        elif isinstance(generator, torch.Generator):
            generator_device = str(generator.device)
        else:
            generator_device = "cpu"

        seeds = getattr(batch, "seeds", None)
        if not seeds:
            seed = getattr(batch, "seed", None)
            if seed is None:
                return
            seeds = [int(seed)]

        batch.generator = [
            torch.Generator(device=generator_device).manual_seed(int(seed))
            for seed in seeds
        ]

    @staticmethod
    def _should_reset_stage2_generators(server_args: ServerArgs) -> bool:
        arch_config = getattr(
            server_args.pipeline_config.vae_config, "arch_config", None
        )
        if arch_config is not None and is_ltx23_native_variant(arch_config):
            return False
        return "LTX-2.3" not in str(getattr(server_args, "model_path", ""))

    @staticmethod
    def _build_stage2_renoise_generator(
        batch: Req, reference_tensor: torch.Tensor
    ) -> torch.Generator:
        seeds = getattr(batch, "seeds", None)
        if seeds:
            seed = int(seeds[0])
        else:
            seed = int(getattr(batch, "seed", 10))
        device = reference_tensor.device
        dtype = reference_tensor.dtype
        generator = torch.Generator(device=device).manual_seed(seed)
        video_shape = batch.extra.get("ltx2_stage1_packed_video_shape")
        audio_shape = batch.extra.get("ltx2_stage1_packed_audio_shape")
        if video_shape is not None:
            _ = torch.randn(
                tuple(video_shape), device=device, dtype=dtype, generator=generator
            )
        if audio_shape is not None:
            _ = torch.randn(
                tuple(audio_shape), device=device, dtype=dtype, generator=generator
            )
        return generator

    @staticmethod
    def _ltx2_renoise_like(
        reference_tensor: torch.Tensor, generator: torch.Generator
    ) -> torch.Tensor:
        return torch.randn(
            reference_tensor.shape,
            device=reference_tensor.device,
            dtype=reference_tensor.dtype,
            generator=generator,
        )

    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        """Run the distilled refinement schedule on top of the shared AV denoiser."""
        batch.extra["ltx2_phase"] = "stage2"
        original_clean_latent_background = getattr(
            batch, "ltx2_ti2v_clean_latent_background", None
        )
        is_native_ti2v = (
            is_ltx23_native_variant(server_args.pipeline_config.vae_config.arch_config)
            and batch.image_path is not None
            and isinstance(batch.latents, torch.Tensor)
        )
        if is_native_ti2v:
            # Official two-stage TI2V keeps the upsampled stage-2 latent as the
            # clean background and only overwrites the conditioned frame tokens.
            batch.ltx2_ti2v_clean_latent_background = batch.latents.detach().clone()
        else:
            batch.ltx2_ti2v_clean_latent_background = None
        if self._should_reset_stage2_generators(server_args):
            self._reset_stage2_generators(batch)
        noise_scale = float(self.distilled_sigmas[0].item())
        is_ltx23 = is_ltx23_native_variant(
            server_args.pipeline_config.vae_config.arch_config
        )
        if is_ltx23:
            video_reference_for_gen = (
                batch.latents if isinstance(batch.latents, torch.Tensor) else None
            )
            if video_reference_for_gen is None:
                video_reference_for_gen = batch.audio_latents
            renoise_generator = self._build_stage2_renoise_generator(
                batch, video_reference_for_gen
            )
        else:
            renoise_generator = None
        if is_native_ti2v:
            prepared_latents, denoise_mask, _ = self._prepare_ltx2_ti2v_clean_state(
                batch=batch,
                latents=batch.latents,
                image_latent=batch.image_latent,
                num_img_tokens=int(getattr(batch, "ltx2_num_image_tokens", 0)),
                zero_clean_latent=True,
                clean_latent_background=batch.ltx2_ti2v_clean_latent_background,
            )
            if is_ltx23:
                video_noise = self._ltx2_renoise_like(
                    prepared_latents, renoise_generator
                )
            else:
                video_noise = self._randn_like_with_batch_generators(
                    prepared_latents, batch
                )
            scaled_mask = (
                denoise_mask.to(device=prepared_latents.device, dtype=torch.float32)
                * noise_scale
            )
            if is_ltx23:
                batch.latents = (
                    video_noise.float() * scaled_mask
                    + prepared_latents.float() * (1.0 - scaled_mask)
                ).to(prepared_latents.dtype)
            else:
                batch.latents = (
                    video_noise * scaled_mask + prepared_latents * (1 - scaled_mask)
                ).to(prepared_latents.dtype)
        else:
            if is_ltx23:
                video_noise = self._ltx2_renoise_like(batch.latents, renoise_generator)
                batch.latents = (
                    video_noise.float() * noise_scale
                    + batch.latents.float() * (1.0 - noise_scale)
                ).to(batch.latents.dtype)
            else:
                video_noise = self._randn_like_with_batch_generators(
                    batch.latents, batch
                )
                batch.latents = (
                    video_noise * noise_scale + batch.latents * (1 - noise_scale)
                ).to(batch.latents.dtype)

        if isinstance(batch.audio_latents, torch.Tensor):
            if is_ltx23:
                audio_noise = self._ltx2_renoise_like(
                    batch.audio_latents, renoise_generator
                )
                batch.audio_latents = (
                    audio_noise.float() * noise_scale
                    + batch.audio_latents.float() * (1.0 - noise_scale)
                ).to(batch.audio_latents.dtype)
            else:
                audio_noise = self._randn_like_with_batch_generators(
                    batch.audio_latents, batch
                )
                audio_scaled_mask = (
                    torch.ones_like(batch.audio_latents[..., :1], dtype=torch.float32)
                    * noise_scale
                )
                batch.audio_latents = (
                    audio_noise * audio_scaled_mask
                    + batch.audio_latents * (1 - audio_scaled_mask)
                ).to(batch.audio_latents.dtype)
        if not is_ltx23:
            batch.latents = batch.latents.to(
                device=batch.latents.device, dtype=torch.float32
            )
            if isinstance(batch.audio_latents, torch.Tensor):
                batch.audio_latents = batch.audio_latents.to(
                    device=batch.audio_latents.device, dtype=torch.float32
                )

        original_batch_scheduler = batch.scheduler
        original_batch_timesteps = batch.timesteps
        original_batch_num_inference_steps = batch.num_inference_steps

        scheduler = clone_scheduler_runtime(original_batch_scheduler or self.scheduler)
        distilled_device = scheduler.sigmas.device
        num_steps = len(self.distilled_sigmas) - 1
        # Inject `0.0011` before the terminal `0.0` to avoid the
        # `sigma_next==0` singularity in res2s' `(sample - denoised) /
        # (sigma - sigma_next)`. This changes the final sigma pair only; it
        # must not add an extra denoising timestep.
        if self.sampler_name == "res2s" and self.distilled_sigmas[-1].item() == 0.0:
            scheduler_sigmas = torch.cat(
                [
                    self.distilled_sigmas[:-1],
                    torch.tensor([0.0011, 0.0], dtype=self.distilled_sigmas.dtype),
                ],
                dim=0,
            )
        else:
            scheduler_sigmas = self.distilled_sigmas

        scheduler.sigmas = scheduler_sigmas
        scheduler.num_inference_steps = num_steps
        scheduler.timesteps = (self.distilled_sigmas[:num_steps] * 1000).to(
            distilled_device
        )
        scheduler._step_index = None
        scheduler._begin_index = None

        batch.scheduler = scheduler
        batch.timesteps = scheduler.timesteps
        batch.num_inference_steps = num_steps
        original_do_cfg = batch.do_classifier_free_guidance
        batch.do_classifier_free_guidance = False

        try:
            batch = super().forward(batch, server_args)
        finally:
            batch.scheduler = original_batch_scheduler
            batch.timesteps = original_batch_timesteps
            batch.num_inference_steps = original_batch_num_inference_steps
            batch.do_classifier_free_guidance = original_do_cfg
            batch.ltx2_ti2v_clean_latent_background = original_clean_latent_background

        return batch
