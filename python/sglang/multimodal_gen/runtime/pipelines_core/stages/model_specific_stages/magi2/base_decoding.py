# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import torch
from torch import nn

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.configs.models.vaes.base import (
    get_channelwise_decode_scale_and_shift,
)
from sglang.multimodal_gen.configs.sample.magi2 import base_tail_frames
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_decode_parallel_group_coordinator,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentUse,
)
from sglang.multimodal_gen.runtime.models.vaes.common import has_decode_parallel_world
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    use_vae_decode_quality,
)
from sglang.multimodal_gen.runtime.models.vaes.magi2_turbo_vae import (
    Magi2TurboVAE,
    pixels_to_uint8_thwc,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import (
    PipelineStage,
    StageParallelismType,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import ServerArgs

# Cap each ping-pong pinned video bounce slot at 64 MiB (~23 720p frames, 128 MiB
# total across 2 slots) so OutputBatch retains zero pinned host RAM even on 30s clips.
_D2H_BOUNCE_MAX_SLOT_BYTES = 64 * 1024 * 1024
_D2H_BOUNCE_TARGET_FRAMES = 16


class _PinnedD2HBouncer:
    """Reusable bounded pinned-host staging buffers for GPU -> pageable CPU transfers."""

    def __init__(self) -> None:
        self._video_slots: list[torch.Tensor] = []
        self._audio_slot: torch.Tensor | None = None

    def _get_video_slots(self, slot_bytes: int, num_slots: int) -> list[torch.Tensor]:
        if len(self._video_slots) < num_slots or any(
            buf.numel() < slot_bytes for buf in self._video_slots[:num_slots]
        ):
            # Persistent staging buffers must not be inference tensors so calls
            # transitioning from torch.inference_mode() to torch.no_grad() can copy_.
            with torch.inference_mode(False), torch.no_grad():
                self._video_slots = [
                    torch.empty(slot_bytes, dtype=torch.uint8, pin_memory=True)
                    for _ in range(num_slots)
                ]
        return self._video_slots[:num_slots]

    def get_audio_slot(self, shape: tuple[int, ...]) -> torch.Tensor | None:
        numel = math.prod(shape)
        try:
            if self._audio_slot is None or self._audio_slot.numel() < numel:
                with torch.inference_mode(False), torch.no_grad():
                    self._audio_slot = torch.empty(
                        numel, dtype=torch.float32, pin_memory=True
                    )
            return self._audio_slot[:numel].view(shape)
        except RuntimeError:
            return None

    def copy_uint8_thwc_to_pageable(
        self, src_gpu: torch.Tensor, dst_cpu: torch.Tensor
    ) -> None:
        """Stream ``[T, H, W, 3]`` uint8 GPU tensor into pageable ``dst_cpu[:T]``."""
        t, h, w, c = src_gpu.shape
        if t == 0:
            return
        src = src_gpu.contiguous()
        frame_bytes = h * w * c
        limit = _D2H_BOUNCE_MAX_SLOT_BYTES // max(1, frame_bytes)
        chunk_frames = max(1, min(t, _D2H_BOUNCE_TARGET_FRAMES, limit))
        num_slots = 1 if chunk_frames >= t else 2
        slot_bytes = chunk_frames * frame_bytes
        try:
            slots = self._get_video_slots(slot_bytes, num_slots)
        except RuntimeError:
            dst_cpu[:t].copy_(src.cpu())
            return

        events = [torch.cuda.Event() for _ in range(num_slots)]
        stream = torch.cuda.current_stream(src.device)
        with torch.cuda.device(src.device):
            pending = None
            for i, part in enumerate(src.split(chunk_frames)):
                slot = i % num_slots
                buf = slots[slot][: part.numel()].view_as(part)
                buf.copy_(part, non_blocking=True)
                events[slot].record(stream)
                if pending is not None:
                    event, source, dest = pending
                    event.synchronize()
                    dest.copy_(source)
                start = i * chunk_frames
                pending = events[slot], buf, dst_cpu[start : start + len(part)]
            event, source, dest = pending
            event.synchronize()
            dest.copy_(source)


def _decode_npu_frames(turbo, z, group):
    """Decode to host THWC uint8 frames on rank zero. Other ranks return None."""
    num_frames = 1 + (z.shape[2] - 1) * turbo.temporal_compression_ratio
    frames = None
    offset = 0

    def write(window):
        nonlocal frames, offset
        if frames is None:
            frames = torch.empty(
                (num_frames, *window.shape[-2:], 3), dtype=torch.uint8, device="cpu"
            )
        for part in window[0].split(16, dim=1):
            rgb = part.float().mul(0.5).add_(0.5).clamp_(0, 1).mul_(255)
            end = offset + part.shape[1]
            frames[offset:end].copy_(rgb.permute(1, 2, 3, 0).to(torch.uint8))
            offset = end

    turbo.decode_npu_windows(z, group, write)
    return frames


def _video_frames(
    pixels: torch.Tensor,
    fps: float = 25,
    *,
    bouncer: _PinnedD2HBouncer | None = None,
) -> np.ndarray:
    tail = base_tail_frames(fps)
    if (
        pixels.is_cuda
        and pixels.ndim == 5
        and pixels.shape[1] == 3
        and pixels.shape[2] > 0
    ):
        pixels = pixels_to_uint8_thwc(pixels[0])
    if pixels.ndim == 4 and pixels.dtype == torch.uint8 and pixels.shape[-1] == 3:
        t, h, w, _ = pixels.shape
        out_cpu = torch.empty((t + tail, h, w, 3), dtype=torch.uint8)
        if pixels.is_cuda:
            (bouncer or _PinnedD2HBouncer()).copy_uint8_thwc_to_pageable(
                pixels, out_cpu
            )
        elif t:
            out_cpu[:t].copy_(pixels)
        if tail and t:
            out_cpu[t].copy_(out_cpu[t - 1])
        return out_cpu.numpy()

    # Work in small chunks to avoid a full extra FP32 video next to the resident transformer.
    chunks = []
    for part in pixels[0].split(16, dim=1):
        rgb = part.float().mul(0.5).add_(0.5).clamp_(0, 1).mul_(255)
        chunks.append(rgb.permute(1, 2, 3, 0).to(torch.uint8).cpu())
    if tail:
        chunks.append(chunks[-1][-1:])
    return torch.cat(chunks).numpy()


class Magi2BaseDecodingStage(PipelineStage):
    role_affinity = RoleType.DECODER
    parallelism_type = StageParallelismType.REPLICATED

    def __init__(self, turbo_vae, audio_vae):
        super().__init__()
        self.turbo_vae = turbo_vae
        self.audio_vae = audio_vae
        self._audio_stream: torch.cuda.Stream | None = None
        self._d2h_bouncer = _PinnedD2HBouncer()

    def component_uses(self, server_args, stage_name=None):
        return [
            ComponentUse(
                stage_name=self._component_stage_name(stage_name),
                component_name=name,
                start_at_stage_entry=not current_platform.is_npu(),
                keep_ready_after_warmup=not current_platform.is_npu(),
                release_after_use=current_platform.is_npu(),
                allow_prefetch=not current_platform.is_npu(),
            )
            for name in ("turbo_vae", "audio_vae")
        ]

    def _get_audio_stream(self, device: torch.device) -> torch.cuda.Stream:
        if self._audio_stream is None or self._audio_stream.device != device:
            self._audio_stream = torch.cuda.Stream(device=device)
        return self._audio_stream

    @torch.no_grad()
    def forward(self, batch: Req, server_args: ServerArgs) -> OutputBatch:
        fps = batch.fps
        refine = batch.extra.get("magi2_enable_refiner")
        if refine:
            # Rounding the half-rate Base grid up can add one latent frame.
            _, c, t, h, w = batch.raw_latent_shape
            video = batch.latents.reshape(t, h, w, c).permute(3, 0, 1, 2)
            batch.latents = video[:, : 1 + (batch.num_frames - 2) // 4]
            batch.audio_latents = batch.extra.pop("magi2_preview_audio_latents")
        quality = (
            getattr(getattr(batch, "sampling_params", None), "quality", None)
            or "lossless"
        )
        is_exact = quality == "exact"
        overlap_audio = (
            not is_exact
            and envs.SGLANG_MAGI2_AUDIO_OVERLAP
            and batch.audio_latents is not None
        )
        group = (
            get_decode_parallel_group_coordinator()
            if has_decode_parallel_world()
            else None
        )
        with self.use_declared_component(
            component_name="turbo_vae", module=self.turbo_vae
        ) as turbo:
            # The base decoder rounds the input to BF16 before FP32 denormalization.
            z = batch.latents.unsqueeze(0).to(next(turbo.parameters()))
            z_device = z.device
            scale, shift = get_channelwise_decode_scale_and_shift(
                server_args.pipeline_config.vae_config.arch_config,
                z_device,
                torch.float32,
            )
            with use_vae_decode_quality(turbo, quality):
                z_in = (z / scale + shift).to(z.dtype)
                if (
                    z.device.type == "npu"
                    and isinstance(turbo, Magi2TurboVAE)
                    and (group is not None or not turbo.use_tiling)
                ):
                    pixels = _decode_npu_frames(turbo, z_in, group)
                elif isinstance(turbo, Magi2TurboVAE):
                    pixels = turbo.decode(z_in, group=group, return_uint8_thwc=True)
                else:
                    pixels = turbo.decode(z_in, group=group)
            if pixels is None:
                if group is not None and group.world_size > 1:
                    Magi2TurboVAE.sync_group_error(
                        group, None, z_device, context="Stage 4 output assembly"
                    )
                return OutputBatch(output=None, fps=fps, metrics=batch.metrics)

        stage_exc: BaseException | None = None
        frames = None
        audio = None
        audio_sample_rate = None
        try:
            with (
                self.use_declared_component(
                    component_name="audio_vae", module=self.audio_vae
                ) as ear,
                use_vae_decode_quality(ear, quality),
            ):
                audio_sample_rate = ear.sample_rate
                if (
                    overlap_audio
                    and pixels.is_cuda
                    and not isinstance(ear, nn.Identity)
                    and not torch.compiler.is_compiling()
                ):
                    # Launch EAR-VAE decode on a dedicated side stream so GPU audio
                    # decode runs concurrently with _video_frames PCIe D2H DMA and
                    # CPU final-frame assembly (~0 ms exposed audio latency).
                    with torch.cuda.device(pixels.device):
                        audio_stream = self._get_audio_stream(pixels.device)
                        main_stream = torch.cuda.current_stream(pixels.device)
                        audio_stream.wait_stream(main_stream)
                    audio_gpu = None
                    audio_pinned = None
                    audio_latents = batch.audio_latents
                    if audio_latents.is_cuda:
                        audio_latents.record_stream(audio_stream)
                    try:
                        with torch.cuda.stream(audio_stream):
                            audio_gpu = ear.decode(audio_latents).float()
                            audio_pinned = self._d2h_bouncer.get_audio_slot(
                                tuple(audio_gpu.shape)
                            )
                            if audio_pinned is not None:
                                audio_pinned.copy_(audio_gpu, non_blocking=True)
                        frames = _video_frames(pixels, fps, bouncer=self._d2h_bouncer)
                    finally:
                        pixels = None
                        audio_stream.synchronize()
                    if audio_pinned is not None:
                        # Copy out of the reusable pinned slot so OutputBatch holds pageable RAM.
                        audio = np.array(audio_pinned.numpy(), copy=True)
                    else:
                        audio = audio_gpu.cpu().numpy()
                    del audio_gpu
                else:
                    frames = _video_frames(pixels, fps, bouncer=self._d2h_bouncer)
                    pixels = None
                    audio = ear.decode(batch.audio_latents).float().cpu().numpy()
                if refine:
                    # The stride-16 video decoder produces 1088 rows for 1080p.
                    top = (frames.shape[1] - batch.height) // 2
                    frames = frames[:, top : top + batch.height]
                    audio = audio[
                        ..., : round(batch.num_frames * audio_sample_rate / fps)
                    ]
        except Exception as exc:
            pixels = None
            stage_exc = exc

        if group is not None and group.world_size > 1:
            Magi2TurboVAE.sync_group_error(
                group, stage_exc, z_device, context="Stage 4 output assembly"
            )
        elif stage_exc is not None:
            raise stage_exc

        # The MP4 writer consumes a (THWC, stereo) tuple, even when audio is
        # also exposed as a standalone field to the client.
        return OutputBatch(
            output=[(frames, audio)],
            audio=audio,
            audio_sample_rate=audio_sample_rate,
            fps=fps,
            metrics=batch.metrics,
            rollout_trajectory_data=getattr(batch, "rollout_trajectory_data", None),
        )
