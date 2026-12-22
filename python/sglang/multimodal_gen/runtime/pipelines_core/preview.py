# SPDX-License-Identifier: Apache-2.0
"""Previews of the denoised estimate, decoded by the light decoder while the
model is still denoising.

The denoising loop launches a reduced-size decode on a side stream and moves
on; a worker thread waits for the copy to the host, encodes and sends it. A
preview that comes due while the previous one is still in flight is skipped,
never queued.
"""

from __future__ import annotations

import io
import math
import os
import tempfile
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext

import torch

from sglang.multimodal_gen.runtime.managers.progress_reporter import (
    get_progress_reporter,
)
from sglang.multimodal_gen.runtime.models.vaes.light_decoder import (
    LightDecoder,
    get_light_decoder,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

# libx264 CRF of preview clips; they are looked at once and thrown away.
_PREVIEW_VIDEO_QUALITY = 4.5
_PREVIEW_JPEG_QUALITY = 85
# A preview is decoded no larger than this on its long side: at 832x480 that
# is a quarter of the GPU work and memory, so fewer, larger chunks and fewer
# kernels for the denoising thread to launch.
_PREVIEW_MAX_SIDE = 512
# What the side stream's cached blocks settle at stays reserved for later
# previews; 512 MiB chunks kept 2.9 GiB reserved for Wan2.1 on H200.
_PREVIEW_CHUNK_BYTES = 128 << 20

_ENCODER: ThreadPoolExecutor | None = None
# One side stream per device for the life of the process: the caching
# allocator keeps a stream's freed blocks for that stream, so a stream per
# request would strand its preview memory after the request.
_STREAMS: dict[int, torch.cuda.Stream] = {}


def _encoder() -> ThreadPoolExecutor:
    global _ENCODER
    if _ENCODER is None:
        _ENCODER = ThreadPoolExecutor(1, thread_name_prefix="latent-preview")
    return _ENCODER


def _side_stream(device: torch.device) -> torch.cuda.Stream:
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _STREAMS:
        _STREAMS[index] = torch.cuda.Stream(device=index)
    return _STREAMS[index]


def encode_preview(pixels: torch.Tensor, fps: int) -> tuple[bytes, str]:
    """Encode one sample, uint8 [C, H, W] or [C, T, H, W], as JPEG or MP4."""
    if pixels.ndim == 4 and pixels.shape[1] == 1:
        pixels = pixels[:, 0]
    if pixels.ndim == 3:
        from PIL import Image

        buffer = io.BytesIO()
        Image.fromarray(pixels[:3].permute(1, 2, 0).numpy()).save(
            buffer, format="JPEG", quality=_PREVIEW_JPEG_QUALITY
        )
        return buffer.getvalue(), "image/jpeg"

    from sglang.multimodal_gen.runtime.postprocess.ffmpeg_video_encoder import (
        save_video_ffmpeg,
    )

    frames = list(pixels[:3].permute(1, 2, 3, 0).numpy())
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "preview.mp4")
        save_video_ffmpeg(
            path,
            frames,
            fps=fps,
            quality=_PREVIEW_VIDEO_QUALITY,
            x264_preset="ultrafast",
        )
        with open(path, "rb") as f:
            return f.read(), "video/mp4"


def flow_denoised_estimate(
    scheduler, sample: torch.Tensor, model_output: torch.Tensor
) -> torch.Tensor | None:
    """x0 of the flow-matching step just taken from ``sample`` (where
    x_t = (1 - sigma) x0 + sigma noise); None for any other scheduler."""
    config = getattr(scheduler, "config", None)
    if not (
        "FlowMatch" in type(scheduler).__name__
        or getattr(config, "prediction_type", None) == "flow_prediction"
    ):
        return None
    sigmas = getattr(scheduler, "sigmas", None)
    step_index = getattr(scheduler, "step_index", None)
    if sigmas is None or not step_index or step_index > len(sigmas):
        return None
    # step() has already advanced the index past this step
    sigma = sigmas[step_index - 1].to(device=sample.device, dtype=torch.float32)
    return sample.float() - sigma * model_output.float()


def _shrink(latents: torch.Tensor, decoder: LightDecoder) -> torch.Tensor:
    """Average-pool the latents so the decoded long side is at most _PREVIEW_MAX_SIDE."""
    upscale = decoder.spatial_upscale
    factor = math.ceil(max(latents.shape[-2:]) * upscale / _PREVIEW_MAX_SIDE)
    if factor <= 1:
        return latents
    lead = latents.shape[:-2]
    pooled = torch.nn.functional.avg_pool2d(
        latents.reshape(-1, *latents.shape[-2:]).float(),
        factor,
        ceil_mode=True,
    )
    return pooled.reshape(*lead, *pooled.shape[-2:])


class LatentPreviewer:
    """Sends a preview of a request every ``interval`` denoising steps."""

    def __init__(
        self,
        decoder: LightDecoder,
        *,
        interval: int,
        num_steps: int,
        request_ids: list[str | None],
        fps: int,
        reporter,
        num_outputs_per_request: list[int] | None = None,
    ):
        self.decoder = decoder
        self.interval = interval
        self.num_steps = num_steps
        self.request_ids = list(request_ids)
        self.num_outputs_per_request = (
            list(num_outputs_per_request)
            if num_outputs_per_request is not None
            else None
        )
        self.fps = fps
        self.reporter = reporter
        self._inflight: Future | None = None
        self._stream = (
            _side_stream(decoder.device) if decoder.device.type == "cuda" else None
        )

    @property
    def has_targets(self) -> bool:
        return any(rid is not None for rid in self.request_ids)

    @classmethod
    def for_request(
        cls, batch, *, num_steps: int, component_name: str = "vae"
    ) -> LatentPreviewer | None:
        """A previewer when the request asked for previews and they can be sent."""
        interval = getattr(batch.sampling_params, "preview_interval", 0) or 0
        if interval <= 0 or batch.is_warmup or not batch.report_progress:
            return None
        decoder = get_light_decoder(component_name)
        if decoder is None:
            return None

        request_ids: list[str | None]
        num_outputs_per_request: list[int] | None = None
        extra = getattr(batch, "extra", None)
        if (
            isinstance(extra, dict)
            and isinstance(extra.get("dynamic_batch_original_request_ids"), list)
            and isinstance(extra.get("dynamic_batch_active_request_indices"), list)
            and isinstance(extra.get("dynamic_batch_num_outputs_per_request"), list)
        ):
            orig_ids = extra["dynamic_batch_original_request_ids"]
            active_indices = extra["dynamic_batch_active_request_indices"]
            all_counts = extra["dynamic_batch_num_outputs_per_request"]
            report_flags = extra.get("dynamic_batch_member_report_progress")
            if (
                len(orig_ids) == len(all_counts)
                and active_indices
                and all(0 <= int(idx) < len(orig_ids) for idx in active_indices)
            ):
                if isinstance(report_flags, list) and len(report_flags) == len(
                    orig_ids
                ):
                    request_ids = [
                        (
                            str(orig_ids[int(idx)])
                            if report_flags[int(idx)] and orig_ids[int(idx)] is not None
                            else None
                        )
                        for idx in active_indices
                    ]
                else:
                    request_ids = [
                        (
                            str(orig_ids[int(idx)])
                            if orig_ids[int(idx)] is not None
                            else None
                        )
                        for idx in active_indices
                    ]
                num_outputs_per_request = [
                    max(1, int(all_counts[int(idx)])) for idx in active_indices
                ]
            else:
                request_ids = list(batch.client_request_ids())
        else:
            request_ids = list(batch.client_request_ids())

        if not any(rid is not None for rid in request_ids):
            return None
        # Every rank of the replica gets one, so they agree on when to gather
        # the latents; only the rank that reports progress decodes and sends.
        return cls(
            decoder,
            interval=interval,
            num_steps=num_steps,
            request_ids=request_ids,
            fps=int(getattr(batch, "fps", None) or 16),
            reporter=get_progress_reporter(),
            num_outputs_per_request=num_outputs_per_request,
        )

    def update_targets(
        self,
        request_ids: list[str | None],
        num_outputs_per_request: list[int] | None = None,
    ) -> None:
        """Replace target ids after dynamic-batch compaction without mutating in flight."""
        self.request_ids = list(request_ids)
        self.num_outputs_per_request = (
            list(num_outputs_per_request)
            if num_outputs_per_request is not None
            else None
        )

    def due(self, step_index: int) -> bool:
        done = step_index + 1
        # the final step's output arrives as the result itself
        return done % self.interval == 0 and done < self.num_steps

    def submit(self, step_index: int, latents: torch.Tensor) -> None:
        """Decode ``latents`` (decode layout, diffusion space) and send them.

        The decode is launched here, on a side stream, at a reduced size: a
        few hundred small kernels. A worker thread would starve instead: while
        the GPU's launch queue is full, this thread blocks in a launch holding
        the GIL. The worker only waits for the copy, encodes (mostly outside
        the GIL) and sends.
        """
        if self.reporter is None or (
            self._inflight is not None and not self._inflight.done()
        ):
            return
        sample_targets = self._sample_targets(latents.shape[0])
        if not sample_targets:
            return
        sample_indices = [sample_idx for sample_idx, _, _ in sample_targets]
        if sample_indices != list(range(latents.shape[0])):
            idx_tensor = torch.as_tensor(
                sample_indices, dtype=torch.long, device=latents.device
            )
            latents = latents.index_select(0, idx_tensor)
        targets = [(request_id, out_idx) for _, request_id, out_idx in sample_targets]
        stream = self._stream
        if stream is not None:
            stream.wait_stream(torch.cuda.current_stream(latents.device))
            # The decoder can enqueue work before a later allocation fails.
            latents.record_stream(stream)
        try:
            with torch.cuda.stream(stream) if stream is not None else nullcontext():
                frames = self.decoder.decode(
                    _shrink(latents, self.decoder), chunk_bytes=_PREVIEW_CHUNK_BYTES
                )
                pixels = frames.mul(255).round_().to(torch.uint8)
                host = torch.empty(
                    pixels.shape, dtype=torch.uint8, pin_memory=pixels.is_cuda
                )
                host.copy_(pixels, non_blocking=True)
                copied = None
                if stream is not None:
                    copied = torch.cuda.Event(blocking=True)
                    copied.record(stream)
        except torch.OutOfMemoryError:
            logger.warning(
                "Skipping latent preview at step %d: out of memory", step_index + 1
            )
            return
        self._inflight = _encoder().submit(
            self._send, copied, host, step_index + 1, targets
        )

    def _send(
        self,
        copied,
        host: torch.Tensor,
        step: int,
        targets: list[tuple[str, int]] | None = None,
    ) -> None:
        try:
            if copied is not None:
                copied.synchronize()
            resolved_targets = (
                targets if targets is not None else self._targets(host.shape[0])
            )
            for index, (request_id, output) in enumerate(resolved_targets):
                if index >= host.shape[0]:
                    break
                payload, mime = encode_preview(host[index], self.fps)
                self.reporter.preview(
                    request_id=request_id,
                    output_index=output,
                    step=step,
                    total=self.num_steps,
                    mime=mime,
                    payload=payload,
                )
        except Exception:
            logger.warning("Failed to send a latent preview", exc_info=True)

    def _sample_targets(self, num_samples: int) -> list[tuple[int, str, int]]:
        """(sample index, request id, output index) for reporting samples only."""
        if not self.request_ids or num_samples <= 0:
            return []
        if (
            self.num_outputs_per_request is not None
            and len(self.num_outputs_per_request) == len(self.request_ids)
            and sum(self.num_outputs_per_request) == num_samples
        ):
            resolved: list[tuple[int, str, int]] = []
            sample_idx = 0
            for request_id, count in zip(
                self.request_ids, self.num_outputs_per_request
            ):
                for out_idx in range(count):
                    if request_id is not None:
                        resolved.append((sample_idx, request_id, out_idx))
                    sample_idx += 1
            return resolved
        if len(self.request_ids) == num_samples:
            return [
                (sample_idx, request_id, 0)
                for sample_idx, request_id in enumerate(self.request_ids)
                if request_id is not None
            ]
        # one request carrying several outputs
        if len(self.request_ids) == 1 and self.request_ids[0] is not None:
            return [(i, self.request_ids[0], i) for i in range(num_samples)]
        return []

    def _targets(self, num_samples: int) -> list[tuple[str, int]]:
        """(request id, output index) of each reporting sample."""
        return [
            (request_id, out_idx)
            for _, request_id, out_idx in self._sample_targets(num_samples)
        ]
