# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch

from sglang.multimodal_gen.configs.sample.magi2 import (
    MAGI2_PREVIEW_FPS,
    MAGI2_REFINER_FPS,
)
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentUse,
)
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    use_vae_decode_quality,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import (
    OutputBatch,
    Req,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.torch_compile import (
    ActiveTargetCompiledCallable,
    build_torch_compile_kwargs,
    resolve_torch_compile_mode,
)


class Magi2DecodingStage(PipelineStage):
    """Three egress requirements fail silently: numpy THWC uint8 frames, audio inside the sample tuple, and fps on the request."""

    def __init__(
        self,
        *,
        video_vae,
        audio_vae,
        turbo_vae=None,
        latents_mean: tuple[float, ...],
        latents_std: tuple[float, ...],
    ) -> None:
        super().__init__()
        self.video_vae = video_vae
        self.audio_vae = audio_vae
        self.turbo_vae = turbo_vae
        self._compiled_decode = ActiveTargetCompiledCallable()
        self.latents_mean = torch.tensor(latents_mean).view(1, -1, 1, 1, 1)
        self.latents_std = torch.tensor(latents_std).view(1, -1, 1, 1, 1)

    @property
    def role_affinity(self) -> RoleType:
        return RoleType.DECODER

    def component_uses(
        self, server_args: ServerArgs, stage_name: str | None = None
    ) -> list[ComponentUse]:
        stage_name = self._component_stage_name(stage_name)
        # No target_dtype: the turbo decoder is loaded in the DiT dtype, not vae_precision.
        return [
            ComponentUse(
                stage_name=stage_name,
                component_name=name,
                keep_ready_after_warmup=True,
            )
            for name in (
                _video_decoder_name(server_args.pipeline_config.use_turbo_vae),
                "audio_vae",
            )
        ]

    def _decode_video(
        self,
        batch: Req,
        *,
        use_turbo: bool,
        server_args: ServerArgs,
        quality: str = "exact",
    ) -> torch.Tensor:
        _, channels, frames, height, width = batch.raw_latent_shape
        grid = (
            batch.latents.reshape(frames, height, width, channels)
            .permute(3, 0, 1, 2)
            .unsqueeze(0)
        )
        # Un-normalize: latents_std is < 1, so skipping this oversaturates.
        std = self.latents_std.to(device=grid.device, dtype=grid.dtype)
        mean = self.latents_mean.to(device=grid.device, dtype=grid.dtype)
        grid = grid * std + mean
        decoder = self.turbo_vae if use_turbo else self.video_vae
        with self.use_declared_component(
            component_name=_video_decoder_name(use_turbo), module=decoder
        ) as active_decoder:
            decoder = active_decoder if active_decoder is not None else decoder
            weight = next(decoder.parameters())
            decode = self._decode_fn(decoder, server_args)
            with use_vae_decode_quality(decoder, quality), torch.no_grad():
                return decode(grid.to(device=weight.device, dtype=weight.dtype))

    def _decode_fn(self, decoder, server_args: ServerArgs):
        """The decoder runs 9 windowed calls per clip, so a compiled graph
        amortizes inside one request."""
        if not server_args.enable_torch_compile:
            return decoder.decode

        mode = resolve_torch_compile_mode(
            "SGLANG_VAE_TORCH_COMPILE_MODE",
            "SGLANG_TORCH_COMPILE_MODE",
            default="default",
        )
        return self._compiled_decode.get_or_compile(
            decoder,
            decoder.decode,
            compile_kwargs=build_torch_compile_kwargs(mode=mode),
        )

    def _decode_audio(
        self, latents: torch.Tensor | None, *, quality: str = "exact"
    ) -> torch.Tensor | None:
        if latents is None or latents.numel() == 0:
            return None
        with self.use_declared_component(
            component_name="audio_vae", module=self.audio_vae
        ) as active_audio_vae:
            audio_vae = (
                active_audio_vae if active_audio_vae is not None else self.audio_vae
            )
            with use_vae_decode_quality(audio_vae, quality), torch.no_grad():
                return audio_vae.decode(latents.t().unsqueeze(0))

    def forward(self, batch: Req, server_args: ServerArgs) -> OutputBatch:
        config = server_args.pipeline_config
        refined = batch.extra["magi2_enable_refiner"]
        quality = (
            batch.sampling_params.quality
            if batch.sampling_params is not None
            else "exact"
        )

        batch.latents = batch.latents.contiguous()
        torch.cuda.empty_cache()

        pixels = self._decode_video(
            batch,
            use_turbo=config.use_turbo_vae,
            server_args=server_args,
            quality=quality,
        )
        # The refiner gets zero audio tokens, so the latent stays where handoff put it.
        audio_latents = (
            batch.extra["magi2_preview_audio_latents"]
            if refined
            else batch.audio_latents
        )
        audio = self._decode_audio(audio_latents, quality=quality)

        frames = _to_thwc_uint8(pixels)

        fps = MAGI2_REFINER_FPS if refined else MAGI2_PREVIEW_FPS
        if batch.sampling_params is not None:
            batch.sampling_params.fps = fps

        audio_np = None
        sample_rate = None
        if audio is not None:
            audio_np = audio.squeeze(0).float().cpu().numpy()
            sample_rate = config.output_audio_sample_rate

        # Audio rides in the tuple: the OutputBatch field alone is a silent track.
        sample = (frames, audio_np) if audio_np is not None else frames

        return OutputBatch(
            output=[sample],
            audio=audio_np,
            audio_sample_rate=sample_rate,
            # Client-side saves read this before the request's 25 fps default.
            fps=fps,
            metrics=batch.metrics,
        )


def _video_decoder_name(use_turbo: bool) -> str:
    return "turbo_vae" if use_turbo else "vae"


def _to_thwc_uint8(pixels: torch.Tensor):
    """A torch tensor would instead be read as (C, T, H, W) float and PIL would reject the frame count as a channel count."""
    clip = pixels[0].detach().permute(1, 2, 3, 0)
    non_blocking = clip.is_cuda and current_platform.is_cuda()
    if non_blocking:
        try:
            frames = torch.empty(
                clip.shape, dtype=torch.uint8, device="cpu", pin_memory=True
            )
        except RuntimeError:
            non_blocking = False
    if not non_blocking:
        frames = torch.empty(clip.shape, dtype=torch.uint8, device="cpu")

    chunk_size = 16
    scratch = clip.new_empty(clip[:chunk_size].shape, dtype=torch.float32)
    for src, dst in zip(clip.split(chunk_size), frames.split(chunk_size)):
        chunk = scratch[: src.shape[0]]
        chunk.copy_(src)
        chunk.clamp_(-1, 1).add_(1).mul_(127.5).round_()
        dst.copy_(chunk.to(torch.uint8), non_blocking=non_blocking)
    if non_blocking:
        torch.cuda.current_stream(clip.device).synchronize()
    return frames.numpy()
