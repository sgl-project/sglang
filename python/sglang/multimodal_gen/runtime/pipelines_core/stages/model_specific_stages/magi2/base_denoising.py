# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 joint audio/video sampling with optional first-frame and reference latents."""

from __future__ import annotations

import hashlib
import math
import os
from itertools import groupby

import msgspec
import torch
import torch.nn.functional as F

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.configs.sample.magi2 import (
    MAGI2_BASE_SIZES,
    MAGI2_PREVIEW_FPS,
    MAGI2_REFINED_SIZE,
    Magi2BaseSamplingParams,
    base_decoded_frames,
)
from sglang.multimodal_gen.configs.sample.sampling_params import quality_allows
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_sp_group,
    get_ulysses_ctx,
)
from sglang.multimodal_gen.runtime.layers.attention.parallel.usp import (
    drop_a2a_staging_buffers,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentUse,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    streams_layers_every_forward,
)
from sglang.multimodal_gen.runtime.models.dits.magi2_layers import (
    MAGI2_MODALITY_AUDIO,
    MAGI2_MODALITY_TEXT,
    MAGI2_MODALITY_VIDEO,
    sinusoidal_embedding_1d,
)
from sglang.multimodal_gen.runtime.models.dits.magi2_moe import (
    clear_moe_workspace,
)
from sglang.multimodal_gen.runtime.observability.perf_logger import StageProfiler
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import DenoisingStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.base_media import (
    REFERENCE_VIDEO_FPS,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.base_rollout import (
    Magi2BaseRollout,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.denoising import (
    Magi2StageHandoffStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.packed_sequence import (
    grid_coords,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.preparation import (
    _request_seed,
    latent_grid,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.environ import envs as srt_envs

logger = init_logger(__name__)


def _ssa2_partition(
    grid: list[int], *, valid: int, sparsity: float, device: torch.device
) -> tuple[int, int] | None:
    """Return the sparse prefix length and the selected KV128 block count."""
    video_tokens = math.prod(grid)
    blocks = video_tokens // 64
    n = blocks * 64
    keep64 = blocks - math.floor(sparsity * blocks)
    if (
        not current_platform.is_cuda()
        or device.type != "cuda"
        or min(grid) < 1
        or video_tokens > valid
        or n >= valid
        or not 12 <= keep64 < blocks
        or 8 * blocks * blocks >= 2**31
    ):
        return None
    sm = torch.cuda.get_device_capability(device)
    if sm not in ((9, 0), (10, 0), (10, 3), (12, 0)):
        return None
    return n, (keep64 + 1) // 2


def _generator(seed: int, stream: str, device="cpu") -> torch.Generator:
    digest = hashlib.sha256(f"{seed}:{stream}".encode()).digest()
    return torch.Generator(device).manual_seed(
        int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)
    )


class Magi2EulerScheduler:
    """One pair of shifted FP32 schedules per request, including the final zero."""

    def __init__(self, steps: int, video_shift: float, audio_shift: float):
        if steps < 1:
            raise ValueError("MAGI-2 requires at least one denoising step")
        if not all(math.isfinite(s) and s > 0 for s in (video_shift, audio_shift)):
            raise ValueError("MAGI-2 shifts must be finite and positive")
        t = torch.linspace(1, 0, steps + 1, dtype=torch.float32, device="cpu")
        self.video = video_shift * t / (1 + (video_shift - 1) * t)
        self.audio = audio_shift * t / (1 + (audio_shift - 1) * t)
        self._dt_video_cpu = self.video[:-1] - self.video[1:]
        self._dt_audio_cpu = self.audio[:-1] - self.audio[1:]
        self._dt_device_cache: dict[
            torch.device, tuple[torch.Tensor, torch.Tensor]
        ] = {}

    def precompute_dts(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Pre-transfer all step deltas to ``device`` once before the denoising loop."""
        cached = self._dt_device_cache.get(device)
        if cached is None:
            cached = (
                self._dt_video_cpu.to(device=device),
                self._dt_audio_cpu.to(device=device),
            )
            self._dt_device_cache[device] = cached
        return cached

    def step(
        self,
        i,
        video,
        audio,
        v_video,
        v_audio,
        *,
        dt_v: torch.Tensor | None = None,
        dt_a: torch.Tensor | None = None,
    ):
        # Keep the two roundings of the reference multiply and subtract.
        if dt_v is None:
            cached = self._dt_device_cache.get(video.device)
            dt_v = (
                cached[0][i]
                if cached is not None
                else (self.video[i] - self.video[i + 1]).to(video.device)
            )
        if dt_a is None:
            cached = self._dt_device_cache.get(audio.device)
            dt_a = (
                cached[1][i]
                if cached is not None
                else (self.audio[i] - self.audio[i + 1]).to(audio.device)
            )
        return video - v_video * dt_v, audio - v_audio * dt_a


class Magi2BaseRefinerInputStage(PipelineStage):
    """Select the Base grid before encoding the first frame and references."""

    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        refine = (batch.width, batch.height) == MAGI2_REFINED_SIZE
        batch.extra["magi2_enable_refiner"] = refine
        if refine:
            batch.extra["magi2_output_frames"] = batch.num_frames
            batch.width, batch.height = MAGI2_BASE_SIZES["540p"]["16:9"]
            batch.fps = MAGI2_PREVIEW_FPS
            batch.num_frames = Magi2BaseSamplingParams._aligned_frames(
                batch.num_frames / 2, batch.fps
            )
        return batch


class Magi2BaseRefinerHandoffStage(Magi2StageHandoffStage):
    """Convert the Base CTHW latent to the Preview refiner's packed rows."""

    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        if not batch.extra["magi2_enable_refiner"]:
            return batch
        batch.width, batch.height = MAGI2_REFINED_SIZE
        batch.num_frames = batch.extra.pop("magi2_output_frames")
        batch.extra["magi2_preview_grid"] = batch.latents.shape[1:]
        arch = server_args.pipeline_config.refiner_dit_config.arch_config
        _, sy, sx = arch.vae_stride
        batch.extra["magi2_refiner_grid"] = (
            2 * batch.latents.shape[1] - 1,
            math.ceil(batch.height / sy),
            math.ceil(batch.width / sx),
        )
        batch.latents = batch.latents.movedim(0, -1).flatten(0, 2)
        batch.generator = _generator(
            _request_seed(batch), "refiner", batch.latents.device
        )
        batch.prompt_embeds = [batch.extra.pop("magi2_refiner_prompt")]
        batch.negative_prompt_embeds = [batch.extra.pop("magi2_refiner_negative")]
        batch.do_classifier_free_guidance = True
        return super().forward(batch, server_args)


class Magi2BasePreparationStage(PipelineStage):
    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        config = server_args.pipeline_config
        arch = config.dit_config.arch_config
        decoded_frames = base_decoded_frames(batch.num_frames, batch.fps)
        if len(batch.prompt_embeds) != 1 or batch.prompt_embeds[0].ndim != 2:
            raise ValueError("MAGI-2 requires a single sequence of text embeddings")
        device = batch.prompt_embeds[0].device
        # Audio covers all delivered frames, including the 25 fps tail.
        grid = latent_grid(
            height=batch.height,
            width=batch.width,
            frames=decoded_frames,
            vae_stride=(4, 16, 16),
        )
        audio_len = math.ceil(batch.num_frames / batch.fps * 44100 / 1024)
        batch.raw_latent_shape = (1, arch.num_channels_latents, *grid)
        batch.raw_audio_latent_shape = (1, audio_len, arch.audio_in_channels)
        seed = _request_seed(batch)
        batch.generator = [_generator(seed, s) for s in ("base_video", "base_audio")]
        batch.latents, batch.audio_latents = (
            torch.randn(shape, device="cpu", dtype=torch.float32, generator=rng)[0].to(
                device
            )
            for shape, rng in zip(
                (batch.raw_latent_shape, batch.raw_audio_latent_shape), batch.generator
            )
        )
        scheduler = Magi2EulerScheduler(
            batch.num_inference_steps, config.flow_shift, config.audio_shift
        )
        batch.scheduler = scheduler
        batch.timesteps = scheduler.video[:-1]
        batch.paired_timesteps = scheduler.audio[:-1]
        batch.sigmas = scheduler.video.tolist()
        return batch


# The checkpoint rounds the 44.1 kHz / 1024 latent rate when building RoPE.
_AUDIO_FPS = 43.066
_TIME_UNITS = 5.0


def _video_seconds(frames, fps):
    return (1 + 4 * (frames - 1)) / fps


def _clip_seconds(grid, audio_len, fps):
    return max(_video_seconds(grid[0], fps), audio_len / _AUDIO_FPS)


def _video_coords(grid, fps, seconds, device):
    frames, height, width = grid
    video = grid_coords(shape=grid, ref_shape=grid, device=device)
    times = video[:, 0].view(frames, height, width)
    if frames > 1:
        middle = torch.arange(frames - 1, device=device, dtype=torch.float32) + 0.5
        stride = (seconds - 1 / fps) / (frames - 1)
        times[1:] = ((1 / fps + stride * middle) * _TIME_UNITS)[:, None, None]
    return video


def _audio_coords(length, step, device):
    grid = (length, 1, 1)
    audio = grid_coords(shape=grid, ref_shape=grid, device=device)
    audio[:, 0] = (audio[:, 0] + 0.5) * step * _TIME_UNITS
    return audio


def _reference_rows(conditions, text_len, seconds):
    """Assign slots by source, then emit rows by modality in DiT order.

    A paired audio track shares the video's slot and time origin. Each
    independent source follows the longer of the preceding tracks by 1 s.
    """
    audios = conditions.get("ref_audios", [])
    parents = conditions.get("audio_parents", [])
    images = conditions.get("ref_images", [])
    videos = conditions.get("ref_videos", [])
    if len(parents) != len(audios) or any(p < -1 or p >= len(videos) for p in parents):
        raise ValueError("Invalid MAGI-2 reference audio parents")

    # Leave one text position empty after the prompt.
    position = 2 + text_len + 1
    start = (seconds + 1) * _TIME_UNITS

    def reserve(span):
        nonlocal position, start
        slot = position, start
        position += 1
        start += (span + 1) * _TIME_UNITS
        return slot

    audio_slots = {}
    paired_seconds = {}
    for i, (audio, parent) in enumerate(zip(audios, parents)):
        span = len(audio) / _AUDIO_FPS
        if parent == -1:
            audio_slots[i] = reserve(span)
        else:
            paired_seconds[parent] = span
    image_slots = [reserve(0) for _ in images]
    video_spans = [_video_seconds(v.shape[1], REFERENCE_VIDEO_FPS) for v in videos]
    video_slots = [
        reserve(max(span, paired_seconds.get(i, 0)))
        for i, span in enumerate(video_spans)
    ]

    for i, (audio, parent) in enumerate(zip(audios, parents)):
        group, offset = audio_slots[i] if parent == -1 else video_slots[parent]
        coords = _audio_coords(len(audio), 1 / _AUDIO_FPS, audio.device)
        coords[:, 0] += offset
        yield MAGI2_MODALITY_AUDIO, audio, F.pad(coords, (1, 0), value=group)
    for image, (group, offset) in zip(images, image_slots):
        grid = image.shape[1:]
        coords = grid_coords(shape=grid, ref_shape=grid, device=image.device)
        coords[:, 0] = offset
        yield (
            MAGI2_MODALITY_VIDEO,
            image.flatten(1).T,
            F.pad(coords, (1, 0), value=group),
        )
    for video, span, (group, offset) in zip(videos, video_spans, video_slots):
        coords = _video_coords(video.shape[1:], REFERENCE_VIDEO_FPS, span, video.device)
        coords[:, 0] += offset
        yield (
            MAGI2_MODALITY_VIDEO,
            video.flatten(1).T,
            F.pad(coords, (1, 0), value=group),
        )


def _coordinates(
    grid,
    audio_len,
    text_len,
    pad,
    device,
    refs=(),
    *,
    fps=25,
    seconds=None,
    group_by_modality: bool = False,
):
    """Text order, t/y/x, grid and reference extents. Audio and video share a clock."""
    if seconds is None:
        seconds = _clip_seconds(grid, audio_len, fps)
    video = _video_coords(grid, fps, seconds, device)
    audio = _audio_coords(audio_len, seconds / audio_len, device)
    tail = video.new_ones(text_len + pad, 9)
    tail[:, :3] = 0
    tail[:text_len, 3] = text_len
    tail[text_len:, 3] = tail[text_len:, 6] = pad
    coords = F.pad(torch.cat((video, audio, tail)), (1, 0))
    end = len(video) + audio_len
    coords[len(video) : end, 0] = 1
    coords[end : end + text_len, 0] = torch.arange(2, 2 + text_len, device=device)
    if refs:
        if group_by_modality:
            v_len = len(video)
            video_ref_coords = [c for tag, _, c in refs if tag == MAGI2_MODALITY_VIDEO]
            audio_ref_coords = [c for tag, _, c in refs if tag == MAGI2_MODALITY_AUDIO]
            coords = torch.cat(
                [
                    coords[:v_len],
                    *video_ref_coords,
                    coords[v_len:end],
                    *audio_ref_coords,
                    coords[end:],
                ]
            )
        else:
            split = end + text_len
            coords = torch.cat(
                [coords[:split], *(c for _, _, c in refs), coords[split:]]
            )
    return coords


def _release_denoising_workspaces(transformer) -> None:
    """Release transient denoising GPU scratch and Cache-DiT step buffers before
    decoding stages run.

    Multi-reference denoising can retain reusable MoE workspaces (~5-10 GiB),
    Ulysses staging buffers (~1-3.5 GiB), SDMA send scratch (~0.8-1.2 GiB), and
    Cache-DiT residual/TaylorSeer state (~12-17 GiB on 4xMI350X). Dropping them
    after ``_denoise`` (and on cancellation/error) hands free HBM back to
    ``Magi2BaseDecodingStage`` (TurboVAE + EAR-VAE) and the next request's
    reference/text encoders without unmounting Cache-DiT hooks or touching
    IPC-mapped SDMA ring buffers.
    """
    if (
        hasattr(transformer, "_context_manager")
        or hasattr(transformer, "_sglang_cache_dit_adapter")
        or hasattr(transformer, "_sglang_asym_cache_controller")
    ):
        from sglang.multimodal_gen.runtime.cache.magi2_cache import (
            release_cache_step_buffers,
        )

        release_cache_step_buffers(transformer)
    # Drain pending SDMA sends BEFORE clearing MoE send-scratch workspaces so
    # hardware engines never read freed staging storage.
    if torch.version.hip is not None and torch.cuda.is_available():
        from sglang.multimodal_gen.runtime.distributed.device_communicators.sdma_a2a import (
            SDMA_A2A,
        )

        if SDMA_A2A.inited:
            SDMA_A2A._drain()
        SDMA_A2A._send_scratch = None
    clear_moe_workspace()
    drop_a2a_staging_buffers()


def _mask_from_skipped_steps(*skipped: int) -> tuple[int, ...]:
    """Build the 16-step Cache-DiT mask from zero-based skip indices."""
    return tuple(int(step not in skipped) for step in range(16))


# Keep the first eight steps dense for speech onset in the default preset.
_MAGI2_BASE_DEFAULT_16STEP_SCM_MASK = _mask_from_skipped_steps(8, 10, 11, 13, 14)
_MAGI2_BASE_W6_S5_LEGACY_16STEP_SCM_MASK = _mask_from_skipped_steps(6, 8, 10, 11, 13)
_MAGI2_BASE_FAST_16STEP_SCM_MASK = _mask_from_skipped_steps(6, 8, 10, 11, 13, 14)
_MAGI2_BASE_S4_AUDIO_LOSSLESS_16STEP_SCM_MASK = _mask_from_skipped_steps(9, 11, 13, 14)
_MAGI2_BASE_S4_NONCONSEC_16STEP_SCM_MASK = _mask_from_skipped_steps(8, 10, 12, 14)
_MAGI2_BASE_S3_AUDIO_SAFE_16STEP_SCM_MASK = _mask_from_skipped_steps(7, 10, 13)
_MAGI2_BASE_ULTRA_7SKIP_16STEP_SCM_MASK = _mask_from_skipped_steps(
    5, 7, 9, 10, 11, 13, 14
)


def _preset(mask, canonical, *aliases):
    return dict.fromkeys((canonical, *aliases), (canonical, mask))


_MAGI2_BASE_16STEP_PRESETS = {
    **_preset(
        _MAGI2_BASE_DEFAULT_16STEP_SCM_MASK,
        "magi2_base_16step",
        "magi2_s5",
        "magi2_w8_s5",
        "balanced",
    ),
    **_preset(_MAGI2_BASE_W6_S5_LEGACY_16STEP_SCM_MASK, "magi2_w6_s5_legacy"),
    **_preset(
        _MAGI2_BASE_FAST_16STEP_SCM_MASK,
        "magi2_base_16step_fast",
        "magi2_fast",
        "magi2_s6",
        "fast",
    ),
    **_preset(
        _MAGI2_BASE_S4_AUDIO_LOSSLESS_16STEP_SCM_MASK,
        "magi2_s4_audio_lossless",
        "magi2_s4",
        "magi2_w9_s4",
        "magi2_audio_lossless",
    ),
    **_preset(
        _MAGI2_BASE_S4_NONCONSEC_16STEP_SCM_MASK, "magi2_s4_nonconsec", "magi2_w8_s4"
    ),
    **_preset(
        _MAGI2_BASE_S3_AUDIO_SAFE_16STEP_SCM_MASK, "magi2_s3_audio_safe", "magi2_s3"
    ),
    **_preset(
        _MAGI2_BASE_ULTRA_7SKIP_16STEP_SCM_MASK,
        "magi2_s7_ultra",
        "magi2_s7",
        "magi2_ultra",
    ),
}
_MAGI2_BASE_DEFAULT_AUDIO_CALIBRATOR = "ts_o1"
_MAGI2_BASE_DEFAULT_TEXT_CALIBRATOR = "plain"
_MAGI2_BASE_DEFAULT_AUDIO_NEVER_SKIP = True
_MAGI2_BASE_SCM_OVERRIDE_KEYS = (
    "scm_preset",
    "scm_compute_bins",
    "scm_cache_bins",
    "scm_policy",
)
_MAGI2_BASE_SCM_ENV_NAMES = tuple(
    f"SGLANG_CACHE_DIT_{key.upper()}" for key in _MAGI2_BASE_SCM_OVERRIDE_KEYS
)
_MAGI2_BASE_DEFAULT_CACHE_DIT_KNOBS: dict[str, tuple[str, object]] = {
    "Fn_compute_blocks": ("SGLANG_CACHE_DIT_FN", 2),
    "Bn_compute_blocks": ("SGLANG_CACHE_DIT_BN", 2),
    "max_warmup_steps": ("SGLANG_CACHE_DIT_WARMUP", 8),
    "residual_diff_threshold": ("SGLANG_CACHE_DIT_RDT", 0.08),
    "max_continuous_cached_steps": ("SGLANG_CACHE_DIT_MC", 2),
    "enable_taylorseer": ("SGLANG_CACHE_DIT_TAYLORSEER", True),
    "taylorseer_order": ("SGLANG_CACHE_DIT_TS_ORDER", 2),
}


class _DenoiseChunk(msgspec.Struct, frozen=True):
    """Frame range ``[start, stop)`` of the latent timeline."""

    start: int
    stop: int
    guide: int  # leading frames clamped to the previous chunk's tail


def plan_chunks(frames: int, count: int, guide: int = 1) -> list[_DenoiseChunk]:
    """Split ``frames`` into ``count`` overlapping chunks.

    Each seam shares ``guide`` frames: the previous chunk's tail is the guide
    for the next. Chunks differ by at most one frame, and their union covers the
    whole timeline.
    """
    if count < 1:
        raise ValueError(f"Chunk count must be at least 1, got {count}")
    if frames < 1:
        raise ValueError(f"Cannot chunk {frames} frames")
    if count == 1 or frames <= count:
        return [_DenoiseChunk(0, frames, 0)]
    if not 1 <= guide < frames:
        raise ValueError(f"Guide must be in [1, {frames}), got {guide}")
    # Content each chunk contributes beyond its guide, summing to `frames`.
    content = frames - (count - 1) * guide
    if content < count:
        raise ValueError(
            f"Cannot fit {count} chunks with a {guide}-frame guide in {frames} frames"
        )
    base, wider = divmod(content, count)
    chunks, start = [], 0
    for index in range(count):
        new_frames = base + (index < wider)  # frames this chunk contributes
        # A chunk spans the guide it inherits plus what it contributes. Every
        # chunk but the last also carries the guide the next chunk inherits.
        span = (
            new_frames + (guide if index else 0) + (guide if index + 1 < count else 0)
        )
        chunks.append(_DenoiseChunk(start, start + span, guide if index else 0))
        start = start + span - guide  # the next chunk starts on this guide tail
    return chunks


class Magi2BaseDenoisingStage(DenoisingStage):
    def __init__(self, transformer, pipeline=None):
        super().__init__(transformer=transformer, scheduler=None, pipeline=pipeline)
        self._cache_dit_steps = None

    def component_uses(self, server_args, stage_name=None):
        if not current_platform.is_npu():
            return super().component_uses(server_args, stage_name)
        return [
            ComponentUse(
                stage_name=self._component_stage_name(stage_name),
                component_name="transformer",
                phase="transformer",
                start_at_stage_entry=False,
                release_after_use=True,
            )
        ]

    def _cache_dit_has_separate_cfg(self, batch: Req) -> bool:
        # MAGI-2 Base runs one joint forward pass per Euler step (no CFG).
        return False

    def _cache_dit_requested_for_batch(self, batch: Req) -> bool:
        enable = getattr(batch.sampling_params, "enable_cache_dit", None)
        if enable is None:
            return self._cache_dit_requested()
        return enable

    def _adaptive_rdt_requested(self) -> bool:
        overrides = self._cache_dit_request_overrides
        if "enable_adaptive_rdt" in overrides:
            return overrides["enable_adaptive_rdt"]
        return (
            current_platform.is_npu() and srt_envs.SGLANG_CACHE_DIT_ADAPTIVE_RDT.get()
        )

    def _cache_dit_scm_masks(
        self, primary_num_steps: int, secondary_num_steps: int | None = None
    ) -> tuple[str, str, list[int] | None, list[int] | None]:
        overrides = self._cache_dit_request_overrides
        # Explicit bins take precedence over a server-wide 16-step preset.
        compute, cache, preset = self._parse_cache_dit_scm_bins()
        if compute is not None and cache is not None:
            return super()._cache_dit_scm_masks(primary_num_steps, secondary_num_steps)

        entry = _MAGI2_BASE_16STEP_PRESETS.get(str(preset).strip().lower())
        if entry is not None:
            name, mask = entry
            if primary_num_steps != len(mask):
                raise ValueError(
                    f"cache_dit_params.scm_preset {preset!r} applies to a 16-step "
                    f"request, got {primary_num_steps} steps. Omit the preset or "
                    "pass scm_compute_bins and scm_cache_bins."
                )
            policy = overrides.get(
                "scm_policy", os.environ.get("SGLANG_CACHE_DIT_SCM_POLICY", "static")
            )
            return name, policy, list(mask), None

        if (
            primary_num_steps == len(_MAGI2_BASE_DEFAULT_16STEP_SCM_MASK)
            and not self._adaptive_rdt_requested()
            and "residual_diff_threshold" not in overrides
            and "SGLANG_CACHE_DIT_RDT" not in os.environ
            and not any(key in overrides for key in _MAGI2_BASE_SCM_OVERRIDE_KEYS)
            and not any(key in os.environ for key in _MAGI2_BASE_SCM_ENV_NAMES)
        ):
            return (
                "magi2_base_16step",
                "static",
                list(_MAGI2_BASE_DEFAULT_16STEP_SCM_MASK),
                None,
            )
        return super()._cache_dit_scm_masks(primary_num_steps, secondary_num_steps)

    def _cache_dit_knob(self, key, env_value, env_secondary_value, *, secondary):
        if not secondary:
            overrides = self._cache_dit_request_overrides
            if key in overrides:
                return overrides[key]
            default = _MAGI2_BASE_DEFAULT_CACHE_DIT_KNOBS.get(key)
            if default is not None:
                env_name, calibrated_value = default
                if env_name not in os.environ:
                    # Do not collide with explicit DMD opt-in when TaylorSeer
                    # was not explicitly requested.
                    if key == "enable_taylorseer" and (
                        overrides.get("enable_dmd") or envs.SGLANG_CACHE_DIT_DMD
                    ):
                        return False
                    return calibrated_value
        return super()._cache_dit_knob(
            key, env_value, env_secondary_value, secondary=secondary
        )

    def _ring_size(self, transformer=None, server_args=None) -> int:
        t = self.transformer if transformer is None else transformer
        sa = self.server_args if server_args is None else server_args
        return max(
            int(getattr(t, "ring_size", 1)),
            int(getattr(sa, "ring_degree", None) or 1),
        )

    def _build_cache_dit_config(
        self,
        num_inference_steps: int,
        steps_computation_mask: list[int] | None,
        scm_policy: str,
        *,
        secondary: bool = False,
    ):
        adaptive = self._adaptive_rdt_requested()
        if type(adaptive) is not bool:
            raise ValueError("enable_adaptive_rdt must be a boolean")
        cfg = super()._build_cache_dit_config(
            num_inference_steps,
            steps_computation_mask,
            scm_policy,
            secondary=secondary,
        )
        if secondary:
            return cfg
        overrides = self._cache_dit_request_overrides
        if (
            scm_policy == "static"
            and steps_computation_mask
            and 0 in steps_computation_mask
        ):
            if (
                "max_warmup_steps" not in overrides
                and "SGLANG_CACHE_DIT_WARMUP" not in os.environ
            ):
                cfg.max_warmup_steps = steps_computation_mask.index(0)
            if (
                "max_continuous_cached_steps" not in overrides
                and "SGLANG_CACHE_DIT_MC" not in os.environ
            ):
                max_run = max(
                    sum(1 for _ in run)
                    for flag, run in groupby(steps_computation_mask)
                    if flag == 0
                )
                cfg.max_continuous_cached_steps = max(
                    cfg.max_continuous_cached_steps, max_run
                )

        def setting(key, default):
            return overrides.get(
                key, os.environ.get(f"SGLANG_CACHE_DIT_{key.upper()}", default)
            )

        if cfg.enable_taylorseer and not cfg.enable_dmd:
            cfg.modality_audio_calibrator = setting(
                "modality_audio_calibrator", _MAGI2_BASE_DEFAULT_AUDIO_CALIBRATOR
            )
            cfg.modality_text_calibrator = setting(
                "modality_text_calibrator", _MAGI2_BASE_DEFAULT_TEXT_CALIBRATOR
            )
            cfg.modality_audio_alpha1 = float(setting("modality_audio_alpha1", 1.0))
            cfg.modality_audio_beta2 = float(setting("modality_audio_beta2", 0.5))
            pipeline = getattr(self.server_args, "pipeline_config", None)
            cfg.modality_audio_schedule_shift = float(
                overrides.get(
                    "modality_audio_schedule_shift",
                    getattr(pipeline, "audio_shift", 3.0),
                )
            )
        is_ring = self._ring_size() > 1
        explicit_audio_never_skip = False
        if "audio_never_skip" in overrides:
            audio_never_skip = overrides["audio_never_skip"]
            if not isinstance(audio_never_skip, bool):
                raise ValueError("cache_dit_params.audio_never_skip must be a boolean")
            cfg.audio_never_skip = audio_never_skip
            explicit_audio_never_skip = audio_never_skip
        elif "SGLANG_CACHE_DIT_AUDIO_NEVER_SKIP" in os.environ:
            cfg.audio_never_skip = os.environ[
                "SGLANG_CACHE_DIT_AUDIO_NEVER_SKIP"
            ].strip().lower() in ("1", "true", "yes", "on")
            explicit_audio_never_skip = cfg.audio_never_skip
        else:
            cfg.audio_never_skip = (
                _MAGI2_BASE_DEFAULT_AUDIO_NEVER_SKIP
                and not current_platform.is_npu()
                and not is_ring
            ) or cfg.modality_audio_calibrator == "never_skip"
        if is_ring and (
            explicit_audio_never_skip or cfg.modality_audio_calibrator == "never_skip"
        ):
            raise ValueError(
                "MAGI-2 Cache-DiT audio_never_skip is not supported with "
                "ring_degree > 1; omit it or set audio_never_skip=False to use "
                "modality-split TaylorSeer."
            )
        cfg.enable_adaptive_rdt = adaptive
        if adaptive:
            if (
                not cfg.enable_taylorseer
                or cfg.enable_dmd
                or steps_computation_mask is not None
            ):
                raise ValueError(
                    "Adaptive RDT requires TaylorSeer without DMD or a fixed step mask"
                )
            if self._cache_dit_request_overrides.get("audio_never_skip"):
                raise ValueError(
                    "Adaptive RDT cannot be combined with audio_never_skip"
                )
            cfg.audio_never_skip = False
            cfg.modality_audio_calibrator = cfg.modality_text_calibrator = "same"
        return cfg

    def _maybe_enable_cache_dit(
        self, num_inference_steps: int | tuple[int, int], batch: Req
    ) -> None:
        sp = batch.sampling_params
        if not hasattr(sp, "cache_dit_params"):
            if (
                not self._cache_dit_requested_for_batch(batch)
                and not self._cache_dit_enabled
            ):
                return
            # Minimal unit-test namespaces may omit cache_dit_params.
            sp = type(sp)(**vars(sp), cache_dit_params=None)
            batch = type(batch)(**{**vars(batch), "sampling_params": sp})
        # Cache-DiT refresh merges non-None fields, so an old 16-step mask
        # survives a switch to a different schedule without a mask.
        if self._cache_dit_enabled and self._cache_dit_steps != num_inference_steps:
            self._unmount_cache_dit()
        super()._maybe_enable_cache_dit(num_inference_steps, batch)
        self._cache_dit_steps = num_inference_steps

    @staticmethod
    def _can_use_bcg(
        transformer,
        *,
        step_plan,
        enable_breakable_cuda_graph: bool,
        rollout: bool,
        quality: str,
        cache_dit_enabled: bool,
        device: torch.device | None = None,
    ) -> bool:
        """Whether full-graph resident BCG is safe for this MAGI-2 denoising loop."""
        if not (
            step_plan is not None
            and enable_breakable_cuda_graph
            and not rollout
            and quality != "exact"
            and not streams_layers_every_forward(transformer)
            and not cache_dit_enabled
            and int(getattr(transformer, "ring_size", 1)) == 1
            and getattr(transformer, "_sglang_asym_cache_controller", None) is None
        ):
            return False
        from sglang.multimodal_gen.runtime.layers.lora.magi2_modality import (
            has_active_lora_delta,
        )

        if any(has_active_lora_delta(m) for m in transformer.modules()):
            return False
        # Blackwell SM10x grouped BF16 MoE calls counts.tolist() for small-expert
        # cuBLAS correction, which cannot be captured inside a CUDA graph.
        # On multi-GPU ROCm with active SDMA pipelining, keep the pipelined SDMA
        # path instead of falling back to serial RCCL inside a graph.
        if device is not None and device.type == "cuda":
            from sglang.kernels.ops.diffusion.common.platform import is_cuda_sm
            from sglang.multimodal_gen.runtime.models.dits.magi2_base import _MoE

            if torch.version.hip is not None and get_ulysses_ctx()[0] > 1:
                from sglang.multimodal_gen.runtime.distributed.device_communicators.sdma_a2a import (
                    sdma_a2a_ready,
                )

                if envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS not in (
                    0,
                    1,
                ) and sdma_a2a_ready(get_sp_group().ulysses_group, opt_in=True):
                    return False

            if any(
                isinstance(b.mlp, _MoE)
                and (
                    b.mlp.moe_mlp.experts._gptq_int4 is not None
                    or (
                        is_cuda_sm(12, device)
                        and b.mlp.moe_mlp.experts._blackwell_fp4 is not None
                    )
                )
                for b in getattr(transformer, "blocks", ())
            ):
                return False
            if is_cuda_sm(10, device):
                blocks = getattr(transformer, "blocks", ())
                if any(
                    isinstance(b.mlp, _MoE) and not b.mlp.moe_mlp.experts.grouped_fp8
                    for b in blocks
                ):
                    return False
        return True

    def _denoise(self, batch: Req, server_args: ServerArgs) -> Req:
        count = getattr(batch.sampling_params, "magi2_chunk_count", 1)
        if count != 1 and getattr(batch, "rollout", False):
            raise ValueError("MAGI-2 latent chunking does not support rollout")
        with self.use_declared_component(
            component_name="transformer", module=self.transformer
        ) as transformer:
            if count == 1:
                self._denoise_once(batch, server_args, transformer=transformer)
            else:
                self._denoise_chunks(batch, server_args, transformer, count)
        return batch

    def _denoise_chunks(self, batch, server_args, transformer, count):
        latent = batch.latents
        frames = latent.shape[1]

        plan = plan_chunks(frames, count, guide=1)
        # Keep copies: each chunk rewrites the conditions with its own guide.
        conditions = dict(batch.extra.get("magi2_conditions", {}))
        audio = batch.audio_latents
        if len(audio) < frames:
            raise ValueError(
                "MAGI-2 chunking requires at least one audio row per latent frame"
            )
        try:
            for index, chunk in enumerate(plan):
                batch.latents = latent[:, chunk.start : chunk.stop].clone()
                committed_start = chunk.start + (chunk.guide if index else 0)
                audio_start = committed_start * len(audio) // frames
                audio_stop = chunk.stop * len(audio) // frames
                batch.audio_latents = audio[audio_start:audio_stop]
                guide = (
                    conditions.get("first_frame")
                    if index == 0
                    else latent[:, chunk.start : chunk.start + 1].clone()
                )
                batch.extra["magi2_conditions"] = {**conditions, "first_frame": guide}
                self._denoise_once(
                    batch,
                    server_args,
                    transformer=transformer,
                    frames=(chunk.start, chunk.stop),
                    whole=frames,
                    audio_start=audio_start,
                    whole_audio=len(audio),
                )
                # Only the guide is reused. Commit into the original noise buffers.
                latent[:, committed_start : chunk.stop].copy_(
                    batch.latents[:, chunk.guide :]
                )
                audio[audio_start:audio_stop].copy_(batch.audio_latents)
        finally:
            batch.latents = latent
            batch.audio_latents = audio
            batch.extra["magi2_conditions"] = conditions

    def _denoise_once(
        self,
        batch,
        server_args,
        *,
        transformer,
        frames=None,
        whole=None,
        audio_start=0,
        whole_audio=0,
    ):
        video, audio = batch.latents, batch.audio_latents
        text = batch.prompt_embeds[0]
        channels, *grid = video.shape
        v = math.prod(grid)
        end = v + len(audio)
        conditions = batch.extra.get("magi2_conditions", {})
        first_frame = conditions.get("first_frame")
        if first_frame is not None:
            if first_frame.shape != video[:, :1].shape:
                raise ValueError("MAGI-2 first frame must match the video latent grid")
            first_frame = first_frame.to(video)
            video = torch.cat((first_frame, video[:, 1:]), dim=1)
        seconds = _clip_seconds(
            (whole or grid[0], *grid[1:]), whole_audio or len(audio), batch.fps
        )
        refs = list(_reference_rows(conditions, len(text), seconds))
        text_len = len(text)
        start = end + text_len
        valid = start + sum(len(rows) for _, rows, _ in refs)
        sp_size = int(getattr(self.transformer, "sp_size", self.transformer.size))
        pad = -valid % sp_size
        # Group references with their modality for contiguous MoE and Cache-DiT
        # paths. Exact preserves source order and rollout needs a static suffix.
        rollout = getattr(batch, "rollout", False)
        group_by_modality = (
            bool(refs)
            and whole is None
            and not current_platform.is_npu()
            and not rollout
            and quality_allows(batch.sampling_params.quality, "lossless")
        )
        coords = _coordinates(
            tuple(grid),
            len(audio),
            text_len,
            pad,
            video.device,
            refs,
            fps=batch.fps,
            seconds=seconds,
            group_by_modality=group_by_modality,
        )
        if whole is not None:
            whole_coords = _coordinates(
                (whole, *grid[1:]),
                whole_audio,
                len(text),
                0,
                video.device,
                (),
                fps=batch.fps,
                seconds=seconds,
            )
            per_frame = grid[1] * grid[2]
            coords[:v, :4] = whole_coords[
                frames[0] * per_frame : frames[1] * per_frame, :4
            ]
            offset = whole * per_frame + audio_start
            coords[v:end, :4] = whole_coords[offset : offset + len(audio), :4]
        text = F.pad(text, (0, 0, 0, pad))
        x = video.new_zeros(valid + pad, audio.shape[1])
        modality = x.new_full((valid + pad,), MAGI2_MODALITY_TEXT, dtype=torch.long)

        # _reference_rows emits audio, then images and videos. In grouped
        # layouts place the visual references before the generated audio.
        audio_start = v
        if group_by_modality:
            audio_start += sum(
                len(rows) for tag, rows, _ in refs if tag == MAGI2_MODALITY_VIDEO
            )
        audio_end = audio_start + len(audio)
        modality[:v] = MAGI2_MODALITY_VIDEO
        modality[audio_start:audio_end] = MAGI2_MODALITY_AUDIO

        # Only generated rows use noisy time. Clone before tagging clean refs.
        time_ids = modality.clone()
        if first_frame is not None:
            time_ids[: v // grid[0]] = MAGI2_MODALITY_TEXT

        cursor = audio_end if group_by_modality else start
        ref_img_start = None
        for tag, rows, _ in refs:
            if tag == MAGI2_MODALITY_VIDEO and ref_img_start is None:
                if group_by_modality:
                    cursor = v
                ref_img_start = cursor
            stop = cursor + len(rows)
            x[cursor:stop, : rows.shape[1]] = rows
            modality[cursor:stop] = tag
            cursor = stop

        # Protect identity-critical video anchors (first_frame + ref_images) as
        # force-dense blocks whenever gfx950 Sol-Attn sparse routing runs.
        sol_anchor_ranges: list[tuple[int, int]] = []
        if first_frame is not None:
            sol_anchor_ranges.append((0, v // grid[0]))
        if ref_img_start is not None:
            image_rows = sum(
                math.prod(img.shape[1:]) for img in conditions.get("ref_images", ())
            )
            if image_rows:
                sol_anchor_ranges.append((ref_img_start, ref_img_start + image_rows))

        times = torch.stack(
            (
                batch.timesteps,
                batch.paired_timesteps,
                torch.zeros_like(batch.timesteps),
            ),
            dim=1,
        )
        arch = server_args.pipeline_config.dit_config.arch_config
        dim = arch.time_channel_dim
        features = sinusoidal_embedding_1d(dim, times.to(video.device) * 1000.0)
        sampler = batch.scheduler
        dt_v_all = dt_a_all = None
        if rollout:
            seed = _request_seed(batch)
            sampler = Magi2BaseRollout(
                batch,
                first_frame,
                _generator(seed, "rollout_video", video.device),
                _generator(seed, "rollout_audio", audio.device),
            )
            if batch.rollout_return_denoising_env:
                sampler.set_env(text, coords, modality, time_ids, valid, x[end:])
        elif isinstance(sampler, Magi2EulerScheduler):
            dt_v_all, dt_a_all = sampler.precompute_dts(video.device)

        if server_args.tp_size > 1 and (
            self._cache_dit_requested_for_batch(batch)
            or batch.sampling_params.quality == "exact"
        ):
            raise ValueError("MAGI-2 DiT TP requires non-exact BF16 with Cache-DiT off")
        if (
            self._ring_size(transformer, server_args) > 1
            and batch.sampling_params.quality == "exact"
        ):
            raise ValueError(
                "MAGI-2 Ring Attention (ring_degree > 1) does not support "
                "quality='exact'; use quality='lossless' or quality='high'."
            )
        self._maybe_enable_cache_dit(len(times), batch)
        ssa2 = server_args.pipeline_config.ssa2_config
        partition = None
        # Only the generated video grid defines the sparse prefix. Visual
        # references follow it even when grouped into the same modality.
        if (
            ssa2 is not None
            and ssa2[1] < len(times)
            and batch.sampling_params.quality == "high"
            and first_frame is None
            and not rollout
            and self._ring_size(transformer, server_args) == 1
            and arch.head_dim == 128
            and arch.num_attention_heads == 8 * arch.num_query_groups
        ):
            partition = _ssa2_partition(
                grid, valid=valid, sparsity=ssa2[0], device=video.device
            )
        if sol_anchor_ranges:
            batch.extra["_magi2_sol_anchor_ranges"] = tuple(sol_anchor_ranges)
        batch.extra["_magi2_has_video_ref"] = bool(conditions.get("ref_videos"))
        try:
            with (
                self.progress_bar(
                    total=len(times), batch=batch, desc="MAGI-2 denoising"
                ) as bar,
            ):
                self._maybe_toggle_quality_fusions(batch)
                step_plan = (
                    transformer.prepare_step_plan(
                        text,
                        coords,
                        modality,
                        valid,
                        force_dense_video_ranges=tuple(
                            batch.extra.get("_magi2_sol_anchor_ranges") or ()
                        ),
                    )
                    if hasattr(transformer, "prepare_step_plan")
                    else None
                )
                dense_steps = ssa2[1] if partition is not None else len(times)
                bcg_runner = (
                    self._maybe_get_bcg_runner(transformer)
                    if self._can_use_bcg(
                        transformer,
                        step_plan=step_plan,
                        enable_breakable_cuda_graph=server_args.enable_breakable_cuda_graph,
                        rollout=rollout,
                        quality=batch.sampling_params.quality,
                        cache_dit_enabled=self._cache_dit_enabled,
                        device=x.device,
                    )
                    else None
                )
                bcg_plan_kwargs = (
                    step_plan.bcg_kwargs() if bcg_runner is not None else None
                )
                attention_kwargs = {}
                for i in range(len(times)):
                    self.check_cancelled(batch)
                    if i == dense_steps:
                        # The runner keys graphs by the partition tuple. Block IDs
                        # remain data-dependent and are recomputed on every replay.
                        attention_kwargs["ssa2_partition"] = partition
                        logger.info_once(
                            "MAGI-2 enabling SSA2 after %d dense steps.", dense_steps
                        )
                    x[:v, :channels] = video.flatten(1).T
                    x[audio_start:audio_end] = audio
                    time = features[i].index_select(0, time_ids)
                    time[valid:] = 0
                    with (
                        StageProfiler(
                            f"denoising_step_{i}",
                            logger=logger,
                            metrics=batch.metrics,
                            perf_dump_path_provided=batch.perf_dump_path is not None,
                            record_as_step=True,
                        ),
                        set_forward_context(
                            current_timestep=i,
                            attn_metadata=None,
                            forward_batch=batch,
                            quality=batch.sampling_params.quality,
                        ),
                    ):
                        if bcg_runner is not None:
                            step_phase = transformer.bcg_step_phase(
                                i,
                                quality=batch.sampling_params.quality,
                                device=x.device,
                            )
                            velocity = bcg_runner(
                                x=x,
                                time_features=time,
                                plan_step_phase=step_phase,
                                **bcg_plan_kwargs,
                                **attention_kwargs,
                            )
                        elif step_plan is not None:
                            velocity = transformer(
                                x,
                                time_features=time,
                                step_plan=step_plan,
                                **attention_kwargs,
                            )
                        else:
                            velocity = transformer(
                                x,
                                text,
                                coords,
                                modality,
                                time,
                                valid,
                                **attention_kwargs,
                            )
                    deltas = (
                        {"dt_v": dt_v_all[i], "dt_a": dt_a_all[i]}
                        if dt_v_all is not None and dt_a_all is not None
                        else {}
                    )
                    video, audio = sampler.step(
                        i,
                        video,
                        audio,
                        velocity[:v, :channels].T.reshape_as(video),
                        velocity[audio_start:audio_end],
                        **deltas,
                    )
                    if first_frame is not None and not rollout:
                        video[:, :1] = first_frame
                    # Keep the previous prediction from splitting a large free block
                    # during the next transformer call.
                    del time, velocity
                    bar.update()
        finally:
            batch.extra.pop("_magi2_sol_anchor_ranges", None)
            _release_denoising_workspaces(self.transformer)
        batch.latents, batch.audio_latents = video, audio
        if rollout:
            batch.rollout_trajectory_data = sampler.finish(video, audio)
        return batch
