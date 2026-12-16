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
        request_ids: list[str],
        fps: int,
        reporter,
    ):
        self.decoder = decoder
        self.interval = interval
        self.num_steps = num_steps
        self.request_ids = request_ids
        self.fps = fps
        self.reporter = reporter
        self._inflight: Future | None = None
        self._stream = (
            _side_stream(decoder.device) if decoder.device.type == "cuda" else None
        )

    @classmethod
    def for_request(
        cls, batch, *, num_steps: int, component_name: str = "vae"
    ) -> LatentPreviewer | None:
        """A previewer when the request asked for previews and they can be sent."""
        interval = getattr(batch.sampling_params, "preview_interval", 0) or 0
        if interval <= 0 or batch.is_warmup or not batch.report_progress:
            return None
        decoder = get_light_decoder(component_name)
        request_ids = batch.client_request_ids()
        if decoder is None or not request_ids:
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
        self._inflight = _encoder().submit(self._send, copied, host, step_index + 1)

    def _send(self, copied, host: torch.Tensor, step: int) -> None:
        try:
            if copied is not None:
                copied.synchronize()
            for index, (request_id, output) in enumerate(self._targets(host.shape[0])):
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

    def _targets(self, num_samples: int) -> list[tuple[str, int]]:
        """(request id, output index) of each decoded sample."""
        if len(self.request_ids) == num_samples:
            return [(request_id, 0) for request_id in self.request_ids]
        # one request carrying several outputs
        return [(self.request_ids[0], i) for i in range(num_samples)]
