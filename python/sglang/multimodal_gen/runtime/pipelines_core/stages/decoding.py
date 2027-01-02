# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
"""
Decoding stage for diffusion pipelines.
"""

import weakref
from contextlib import nullcontext

import torch
import torch.nn as nn

from sglang.kernels.ops.diffusion import (
    BitExactFusionGate,
    can_use_unit_range_norm,
    unit_range_norm,
)
from sglang.multimodal_gen import envs as diffusion_envs
from sglang.multimodal_gen.runtime.distributed import (
    get_decode_parallel_world_size,
    get_local_torch_device,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.loader.component_loaders.vae_loader import VAELoader
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentUse,
)
from sglang.multimodal_gen.runtime.models.vaes.common import ParallelTiledVAE
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    use_vae_decode_quality,
)
from sglang.multimodal_gen.runtime.models.vaes.light_decoder import (
    LightDecoder,
    maybe_load_light_decoder,
    requested_light_decoder,
    requested_vae_decoder,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import (
    PipelineStage,
    StageParallelismType,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.encode_while_decoding import (
    EncodeWhileDecoding,
    streamed_video_output_path,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.validators import (
    VerificationResult,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import ServerArgs, get_global_server_args
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.utils.precision import (
    autocast_context,
    autocast_enabled,
    resolve_decode_precision,
    temporary_module_dtype,
)
from sglang.multimodal_gen.runtime.utils.torch_compile import (
    ActiveTargetCompiledCallable,
    resolve_torch_compile_kwargs,
)

logger = init_logger(__name__)


def decode_parallelism_type(vae) -> StageParallelismType:
    """Every rank decodes unless CFG parallel duplicates the latents on ranks
    whose output is dropped: then only the main CFG rank does, or all of them
    when the VAE shards the decode over the ranks."""
    if not get_global_server_args().enable_cfg_parallel:
        return StageParallelismType.REPLICATED
    if (
        model_parallel_is_initialized()
        and get_decode_parallel_world_size() > 1
        and vae.use_parallel_decode
    ):
        return StageParallelismType.REPLICATED
    return StageParallelismType.MAIN_RANK_ONLY


def scale_and_shift_latents(latents: torch.Tensor, server_args, vae) -> torch.Tensor:
    """De-normalize latents before VAE decode (single shared implementation).

    Used by DecodingStage.scale_and_shift and by realtime stages that decode
    outside a DecodingStage instance.
    """
    scaling_factor, shift_factor = (
        server_args.pipeline_config.get_decode_scale_and_shift(
            latents.device, latents.dtype, vae
        )
    )

    # 1. scale
    if isinstance(scaling_factor, torch.Tensor):
        latents = latents / scaling_factor.to(latents.device, latents.dtype)
    else:
        latents = latents / scaling_factor

    # 2. apply shifting if needed
    if shift_factor is not None:
        if isinstance(shift_factor, torch.Tensor):
            latents = latents + shift_factor.to(latents.device, latents.dtype)
        else:
            latents = latents + shift_factor
    return latents


def _ensure_tensor_decode_output(decode_output):
    """
    Ensure VAE decode output is a tensor.

    Some VAE implementations return DecoderOutput objects with a .sample attribute,
    tuples, or tensors directly. This function normalizes the output to always be a tensor.

    Args:
        decode_output: Output from VAE.decode(), can be DecoderOutput, tuple, or torch.Tensor

    Returns:
        torch.Tensor: The decoded image tensor
    """
    if isinstance(decode_output, tuple):
        return decode_output[0]
    if hasattr(decode_output, "sample"):
        return decode_output.sample
    return decode_output


_UNIT_RANGE_GATE = BitExactFusionGate(
    "Decoding unit-range normalize", per_signature=True
)


def _to_unit_range_eager(image: torch.Tensor, *, in_place: bool) -> torch.Tensor:
    if in_place:
        # A VAE can return inference tensors even when offload hooks require
        # the surrounding stage to run with inference mode disabled.
        context = torch.inference_mode() if image.is_inference() else nullcontext()
        with context:
            return image.div_(2).add_(0.5).clamp_(0, 1)
    return (image / 2 + 0.5).clamp(0, 1)


def _to_unit_range_bitexact(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def _to_unit_range_fused(
    image: torch.Tensor, sig: tuple, *, in_place: bool
) -> torch.Tensor:
    # A VAE can return inference tensors even when offload hooks require the
    # surrounding stage to run with inference mode disabled.
    context = torch.inference_mode() if image.is_inference() else nullcontext()
    if _UNIT_RANGE_GATE.is_verified(sig):
        try:
            with context:
                return unit_range_norm(image, out=image if in_place else None)
        except Exception as exc:
            _UNIT_RANGE_GATE.on_exception(exc, logger=logger)
            return _to_unit_range_eager(image, in_place=in_place)
    # First sight: keep the eager result before the fused write can clobber it.
    with context:
        try:
            reference = _to_unit_range_eager(image.clone(), in_place=True)
        except Exception as exc:
            # The verification copy can exceed device memory; the eager path
            # does not need it, so fall back instead of failing the request.
            _UNIT_RANGE_GATE.on_exception(exc, logger=logger)
            return _to_unit_range_eager(image, in_place=in_place)
        try:
            out = unit_range_norm(image, out=image if in_place else None)
        except Exception as exc:
            _UNIT_RANGE_GATE.on_exception(exc, logger=logger)
            return _to_unit_range_eager(image, in_place=in_place)
    return _UNIT_RANGE_GATE.accept_or_fallback(
        out, reference, sig=sig, equal=_to_unit_range_bitexact, logger=logger
    )


def _to_unit_range(image: torch.Tensor, *, in_place: bool = False) -> torch.Tensor:
    if can_use_unit_range_norm(image):
        sig = (image.dtype, image.shape)
        if _UNIT_RANGE_GATE.can_attempt(sig):
            return _to_unit_range_fused(image, sig, in_place=in_place)
    return _to_unit_range_eager(image, in_place=in_place)


class DecodingStage(PipelineStage):
    """
    Stage for decoding latent representations into pixel space.

    This stage handles the decoding of latent representations into the final
    output format (e.g., pixel values).
    """

    separate_postprocess: bool = False

    @property
    def role_affinity(self):
        from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType

        return RoleType.DECODER

    def __init__(
        self,
        vae,
        pipeline=None,
        component_name: str = "vae",
        separate_postprocess: bool = False,
    ) -> None:
        super().__init__()
        self.vae: ParallelTiledVAE = vae
        self.pipeline = weakref.ref(pipeline) if pipeline else None
        self.component_name = component_name
        self.separate_postprocess = separate_postprocess
        self._compiled_vae_decode = ActiveTargetCompiledCallable()

    def component_uses(
        self, server_args: ServerArgs, stage_name: str | None = None
    ) -> list[ComponentUse]:
        vae_dtype = resolve_decode_precision(server_args, self.component_name)
        stage_name = self._component_stage_name(stage_name)
        return [
            ComponentUse(
                stage_name,
                self.component_name,
                target_dtype=vae_dtype,
                keep_ready_after_warmup=True,
            )
        ]

    @property
    def parallelism_type(self) -> StageParallelismType:
        return decode_parallelism_type(self.vae)

    def verify_input(self, batch: Req, server_args: ServerArgs) -> VerificationResult:
        """Verify decoding stage inputs."""
        result = VerificationResult()
        # Denoised latents for VAE decoding: [batch_size, channels, frames, height_latents, width_latents]
        # result.add_check("latents", batch.latents, [V.is_tensor, V.with_dims(5)])
        return result

    def verify_output(self, batch: Req, server_args: ServerArgs) -> VerificationResult:
        """Verify decoding stage outputs."""
        result = VerificationResult()
        # Decoded video/images: [batch_size, channels, frames, height, width]
        # result.add_check("output", batch.output, [V.is_tensor, V.with_dims(5)])
        return result

    def scale_and_shift(self, latents: torch.Tensor, server_args):
        return scale_and_shift_latents(latents, server_args, self.vae)

    def _get_vae_decode_fn(
        self,
        vae,
        server_args: ServerArgs,
        *,
        decode_fn=None,
        compiled_callable: ActiveTargetCompiledCallable | None = None,
    ):
        decode_fn = decode_fn or vae.decode
        if not server_args.enable_torch_compile or not isinstance(vae, nn.Module):
            return decode_fn

        compiled_callable = compiled_callable or self._compiled_vae_decode

        will_compile = (
            compiled_callable.target_id != id(vae)
            or compiled_callable.compiled_module is None
        )
        compile_kwargs, mode = resolve_torch_compile_kwargs(
            "SGLANG_VAE_TORCH_COMPILE_MODE",
            "SGLANG_TORCH_COMPILE_MODE",
            default="default",
            module=vae,
        )
        if current_platform.is_npu():
            if will_compile:
                logger.info("Compiling VAE decode with torchair backend on NPU")
        else:
            if will_compile:
                logger.info("Compiling VAE decode with mode: %s", mode)

        return compiled_callable.get_or_compile(
            vae, decode_fn, compile_kwargs=compile_kwargs
        )

    @torch.no_grad()
    def decode(
        self,
        latents: torch.Tensor,
        server_args: ServerArgs,
        *,
        vae_dtype: torch.dtype,
        on_frames=None,
    ) -> torch.Tensor:
        """
        Decode latent representations into pixel space using VAE.

        Args:
            latents: Input latent tensor with shape (batch, channels, frames, height_latents, width_latents)
            server_args: Configuration containing:
                - disable_autocast: Whether to disable automatic mixed precision (default: False)
                - pipeline_config.vae_decode_precision: optional decode-only
                  VAE precision ("fp32", "fp16", "bf16")
                - pipeline_config.vae_precision: fallback VAE precision
                - pipeline_config.vae_tiling: Whether to enable VAE tiling for memory efficiency
            on_frames: Receives finished video frames in order. VAEs without a
                frame callback hand over the complete decoded clip once.

        Returns:
            Decoded video tensor with shape (batch, channels, frames, height, width),
            normalized to [0, 1] on the decode device.
        """
        normalized_on_frames = (
            (lambda frames: on_frames(_to_unit_range(frames)))
            if on_frames is not None
            and getattr(self.vae, "supports_decode_on_frames", False)
            else None
        )
        image = self.decode_raw(
            latents,
            server_args,
            vae_dtype=vae_dtype,
            on_frames=normalized_on_frames,
        )
        # Safe in place: image is decode_raw's fresh output, with no other
        # live reference to its pre-normalization values.
        image = _to_unit_range(image, in_place=True)
        if (
            on_frames is not None
            and normalized_on_frames is None
            and image.ndim == 5
            and image.shape[:2] == (1, 3)
        ):
            on_frames(image)
        return image

    @staticmethod
    def _effective_cuda_free_bytes(device: torch.device) -> int | None:
        try:
            free_bytes, _ = torch.cuda.mem_get_info(device)
        except Exception:
            return None
        cap_gib = diffusion_envs.SGLANG_DIFFUSION_TEST_CAP_DEVICE_MEMORY_GIB
        if cap_gib is not None:
            reserved = torch.cuda.memory_reserved(device)
            cap_free = max(0, int(cap_gib * (1024**3)) - reserved)
            return min(free_bytes, cap_free)
        return free_bytes

    @classmethod
    def _maybe_reclaim_cuda_cache_before_decode(
        cls,
        device: torch.device,
        *,
        tight_free_bytes: int = 16 * (1024**3),
        min_reclaimable_bytes: int = 1024**3,
    ) -> int | None:
        """Release cached denoising segments before VAE decode when VRAM is tight."""
        effective_free = cls._effective_cuda_free_bytes(device)
        if effective_free is None:
            return None
        reclaimable = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(
            device
        )
        if effective_free < tight_free_bytes and reclaimable >= min_reclaimable_bytes:
            torch.cuda.empty_cache()
            effective_free = cls._effective_cuda_free_bytes(device)
        return effective_free

    def _should_auto_enable_tiling_for_decode(
        self,
        latents: torch.Tensor,
        vae_dtype: torch.dtype,
        effective_free_bytes: int,
    ) -> bool:
        """Enable temporary VAE tiling only as a tight-VRAM safety valve."""
        if (
            latents.ndim != 5
            or getattr(self.vae, "use_tiling", False)
            or not hasattr(self.vae, "enable_tiling")
            or not hasattr(self.vae, "disable_tiling")
        ):
            return False
        spatial_scale = getattr(self.vae, "spatial_compression_ratio", 8)
        frame_pixels = (
            int(latents.shape[-2])
            * spatial_scale
            * int(latents.shape[-1])
            * spatial_scale
        )
        # Untiled 720p (~921k px) FP32 video VAE decode requires ~9 GiB of
        # peak activations + causal cache; only auto-tile when free VRAM is
        # genuinely below the estimated working set so normal runs stay bit-exact.
        if frame_pixels < 512 * 512:
            return False
        dtype_scale = 2.0 if vae_dtype == torch.float32 else 1.0
        estimated_working_bytes = int(frame_pixels * 5.0 * 1024 * dtype_scale)
        return effective_free_bytes < estimated_working_bytes

    @torch.no_grad()
    def decode_raw(
        self,
        latents: torch.Tensor,
        server_args: ServerArgs,
        *,
        vae_dtype: torch.dtype,
        on_frames=None,
    ) -> torch.Tensor:
        """Decode without pixel normalization, including for inter-clip conditioning."""
        latents = latents.to(get_local_torch_device())
        # The caller resolves the decode-only override before component use so
        # residency and execution agree on the target dtype.
        vae_autocast_enabled = autocast_enabled(vae_dtype, server_args.disable_autocast)

        # scale and shift
        latents = self.scale_and_shift(latents, server_args)
        # Preprocess latents before decoding (e.g., unpatchify for standard Flux2 VAE)
        latents = server_args.pipeline_config.preprocess_decoding(
            latents, server_args, vae=self.vae
        )
        temp_tiling_prev = None
        if latents.device.type == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()
        elif latents.device.type == "cuda" and latents.ndim == 5:
            # Only video VAEs (5D latents) allocate multi-GiB decode working
            # sets; skipping 4D image decodes avoids cudaFree latency spikes on
            # 24-32 GiB GPUs where free VRAM is routinely below 16 GiB.
            effective_free_bytes = self._maybe_reclaim_cuda_cache_before_decode(
                latents.device
            )
            if (
                not server_args.pipeline_config.vae_tiling
                and effective_free_bytes is not None
                and self._should_auto_enable_tiling_for_decode(
                    latents, vae_dtype, effective_free_bytes
                )
            ):
                temp_tiling_prev = getattr(self.vae, "use_tiling", False)
                self.vae.enable_tiling()

        # Decode latents
        try:
            with autocast_context(vae_dtype, server_args.disable_autocast):
                # not every VAE supports toggling tiling at runtime; say so instead
                # of dropping the request, since the OOM advice below points here
                if server_args.pipeline_config.vae_tiling:
                    try:
                        self.vae.enable_tiling()
                    except AttributeError:
                        logger.warning(
                            "--vae-tiling has no effect: %s does not support "
                            "enabling tiling at runtime. Whether it tiles is fixed "
                            "by its VAE config.",
                            type(self.vae).__name__,
                        )
                should_cast_vae = not vae_autocast_enabled
                if not vae_autocast_enabled:
                    latents = latents.to(vae_dtype)
                decode_kwargs = {}
                streams_frames = getattr(self.vae, "supports_decode_on_frames", False)
                if on_frames is not None and streams_frames:
                    decode_kwargs["on_frames"] = on_frames
                with temporary_module_dtype(
                    self.vae, vae_dtype, enabled=should_cast_vae
                ) as vae:
                    try:
                        decode_output = self._get_vae_decode_fn(vae, server_args)(
                            latents, **decode_kwargs
                        )
                    except Exception as error:
                        if "out of memory" in str(error).lower():
                            # decode runs after denoising, so the DiT and encoders
                            # are idle but may still hold VRAM; freeing them is the
                            # lever here. --vae-cpu-offload is not: it moves VAE
                            # weights, not the activations that overflow.
                            if not server_args.pipeline_config.vae_tiling:
                                logger.warning(
                                    "OOM detected during VAE decoding. Enable "
                                    "--vae-tiling to bound the decode working set, "
                                    "and free the components that finished earlier "
                                    "with --cpu-offload-components dit,text_encoder."
                                )
                            else:
                                logger.warning(
                                    "OOM detected during VAE decoding with tiling enabled. "
                                    "Free the components that finished earlier with "
                                    "--cpu-offload-components dit,text_encoder, then "
                                    "lower the tile size in the model's VAE config, "
                                    "then reduce resolution or frame count."
                                )
                        raise
                    image = _ensure_tensor_decode_output(decode_output)
        finally:
            if temp_tiling_prev is not None:
                if temp_tiling_prev:
                    self.vae.enable_tiling()
                else:
                    self.vae.disable_tiling()

        if (
            on_frames is not None
            and not streams_frames
            and image.ndim == 5
            and image.shape[:2] == (1, 3)
        ):
            on_frames(image)

        return image

    def load_model(self):
        # load vae if not already loaded (used for memory constrained devices)
        pipeline = self.pipeline() if self.pipeline else None
        if not self.server_args.model_loaded[self.component_name]:
            loader = VAELoader()
            self.vae, _ = loader.load(
                self.server_args.model_paths[self.component_name],
                self.server_args,
                component_name=self.component_name,
                transformers_or_diffusers=loader.expected_library,
            )
            if pipeline:
                pipeline.add_module(self.component_name, self.vae)
            self.server_args.model_loaded[self.component_name] = True

    def _encode_while_decoding(
        self, batch: Req, server_args: ServerArgs
    ) -> EncodeWhileDecoding | None:
        """An encoder to feed during the decode, if the frames go to the file as decoded."""
        if (
            type(self).forward is not DecodingStage.forward
            or type(self).decode is not DecodingStage.decode
            or not isinstance(self.vae, ParallelTiledVAE)
            or not self.vae.supports_decode_on_frames
            or batch.return_trajectory_decoded
            or not isinstance(batch.latents, torch.Tensor)
        ):
            return None
        save_file_path = streamed_video_output_path(
            batch, server_args, int(batch.latents.shape[0])
        )
        if save_file_path is None:
            return None
        return EncodeWhileDecoding(
            save_file_path, batch, use_nvenc=diffusion_envs.SGLANG_USE_NVENC
        )

    @torch.no_grad()
    def forward(
        self,
        batch: Req,
        server_args: ServerArgs,
    ) -> Req | OutputBatch:
        """
        Decode latent representations into pixel space.

        This method processes the batch through the VAE decoder, converting latent
        representations to pixel-space video/images. It also optionally decodes
        trajectory latents for visualization purposes.

        """
        light = self._requested_light_decoder(batch, server_args)
        if light is not None:
            return self._finish_decode(
                batch, server_args, *self._decode_light(batch, server_args, light)
            )

        # load vae if not already loaded (used for memory constrained devices)
        self.load_model()

        vae_dtype = resolve_decode_precision(
            server_args,
            self.component_name,
            quality=batch.sampling_params.quality,
        )
        stream = self._encode_while_decoding(batch, server_args)
        output_file_paths = None
        with self.use_declared_component(
            component_name=self.component_name,
            module=self.vae,
        ) as vae:
            assert vae is not None
            self.vae = vae

            with use_vae_decode_quality(vae, batch.sampling_params.quality):
                decode_latents = server_args.pipeline_config.prepare_decoding_latents(
                    batch, server_args=server_args, vae=vae
                )
                try:
                    if stream is None:
                        # Model-specific decode overrides need not support streaming.
                        frames = self.decode(
                            decode_latents, server_args, vae_dtype=vae_dtype
                        )
                    else:
                        frames = self.decode(
                            decode_latents,
                            server_args,
                            vae_dtype=vae_dtype,
                            on_frames=stream,
                        )
                        output_file_paths = stream.finish()
                except BaseException:
                    if stream is not None:
                        stream.abort()
                    raise

                # decode trajectory latents if needed
                if batch.return_trajectory_decoded:
                    assert batch.trajectory_latents is not None, (
                        "batch should have trajectory latents"
                    )

                    # 1. Batch trajectory decoding to improve GPU utilization
                    # batch.trajectory_latents is [batch_size, timesteps, channels, frames, height, width]
                    B, T, C, F, H, W = batch.trajectory_latents.shape
                    flat_latents = batch.trajectory_latents.view(B * T, C, F, H, W)

                    logger.info("decoding %s trajectory latents in batch", B * T)
                    # Use the optimized batch decode
                    all_decoded = self.decode(
                        flat_latents, server_args, vae_dtype=vae_dtype
                    )

                    # 2. Reshape back
                    # Keep on GPU to allow faster vectorized post-processing
                    decoded_tensor = all_decoded.view(B, T, *all_decoded.shape[1:])

                    # Convert to list of tensors (per timestep) as expected by OutputBatch
                    # Each element in list is [B, channels, frames, H_out, W_out]
                    trajectory_decoded = [decoded_tensor[:, i] for i in range(T)]
                else:
                    trajectory_decoded = None

        return self._finish_decode(
            batch, server_args, frames, output_file_paths, trajectory_decoded
        )

    @property
    def supports_light_decoder(self) -> bool:
        """Whether this stage honors vae_decoder="light"; model-specific
        stages that branch on it themselves override this."""
        cls = type(self)
        return (
            cls.forward is DecodingStage.forward
            and cls.decode is DecodingStage.decode
            and cls.decode_raw is DecodingStage.decode_raw
        )

    def _requested_light_decoder(
        self, batch: Req, server_args: ServerArgs
    ) -> LightDecoder | None:
        if requested_vae_decoder(batch, server_args) != "light":
            return None
        if not self.supports_light_decoder:
            raise ValueError(
                f'{type(self).__name__} does not support vae_decoder="light"'
            )
        # a no-op once loaded; covers a VAE that is still lazily unloaded
        maybe_load_light_decoder(server_args, self.component_name)
        return requested_light_decoder(batch, server_args, self.component_name)

    @torch.no_grad()
    def _decode_light(self, batch: Req, server_args: ServerArgs, light: LightDecoder):
        """Decode with the light decoder; the VAE is neither made resident nor run."""
        latents = server_args.pipeline_config.prepare_decoding_latents(
            batch, server_args=server_args, vae=self.vae
        )
        frames = light.decode(latents)
        trajectory_decoded = None
        if batch.return_trajectory_decoded:
            B, T, C, F, H, W = batch.trajectory_latents.shape
            decoded = light.decode(batch.trajectory_latents.view(B * T, C, F, H, W))
            decoded = decoded.view(B, T, *decoded.shape[1:])
            trajectory_decoded = [decoded[:, i] for i in range(T)]
        return frames, None, trajectory_decoded

    def _finish_decode(
        self,
        batch: Req,
        server_args: ServerArgs,
        frames,
        output_file_paths,
        trajectory_decoded,
    ) -> Req | OutputBatch:
        if self.separate_postprocess:
            batch.output = frames if output_file_paths is None else None
            batch.extra["decoded_output_paths"] = output_file_paths
            batch.extra["trajectory_decoded"] = trajectory_decoded
            return batch

        if output_file_paths is None:
            frames = server_args.pipeline_config.post_decoding(frames, server_args)
            frames = server_args.pipeline_config.postprocess_decoded_batch(
                frames, batch, server_args
            )
        else:
            frames = None

        # Update batch with decoded image
        output_batch = OutputBatch(
            output=frames,
            output_file_paths=output_file_paths,
            audio=batch.audio,
            audio_sample_rate=batch.audio_sample_rate,
            trajectory_timesteps=batch.trajectory_timesteps,
            trajectory_latents=batch.trajectory_latents,
            rollout_trajectory_data=batch.rollout_trajectory_data,
            trajectory_decoded=trajectory_decoded,
            metrics=batch.metrics,
            noise_pred=None,
            usage=batch.usage,
        )

        return output_batch
