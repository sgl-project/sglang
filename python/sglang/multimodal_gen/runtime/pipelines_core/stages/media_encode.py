# SPDX-License-Identifier: Apache-2.0
"""First-class media encoding stage supporting async-tail and streaming execution.

Boundary with tensor postprocessing:
    PostprocessStage (RoleType.DECODER, GPU/SYNC model tensor transforms)
        -> [optional neural frame enhancement]
        -> MediaEncodeStage (RoleType.POSTPROCESSOR, MEDIA_CODEC, async/streaming)
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any

import torch

from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.observability.logging import log_saved_output
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import (
    PipelineStage,
    StageExecutionDomain,
    StageExecutionMode,
    StageParallelismType,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.execution import (
    AsyncStageRunner,
    StageChannelCancelledError,
    StageChunkChannel,
    record_async_stage_metrics,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

# Hard upper bound on queued GPU frame bytes between decoding and media encoding.
STREAMED_VIDEO_QUEUE_BYTES = 256 * 1024 * 1024


class _StreamEncoderUnavailableError(RuntimeError):
    """Internal signal when no streaming encoder supports the target output."""


# ---------------------------------------------------------------------------
# Isolated media-encoder adapter
#
# On `main` these helpers live in `runtime/entrypoints/utils.py` and
# `runtime/postprocess/nvenc_video_encoder.py`. Once #59725 lands
# (`runtime/postprocess/video/`), update only this adapter block.
# ---------------------------------------------------------------------------
def _get_cuda_video_encoder_cls():
    from sglang.multimodal_gen.runtime.entrypoints.utils import CudaVideoEncoder

    return CudaVideoEncoder


def _get_nvenc_video_encoder_cls():
    from sglang.multimodal_gen.runtime.postprocess.nvenc_video_encoder import (
        NvencVideoEncoder,
    )

    return NvencVideoEncoder


def _mux_audio_into_mp4(**kwargs) -> None:
    from sglang.multimodal_gen.runtime.entrypoints.utils import (
        _maybe_mux_audio_into_mp4,
    )

    _maybe_mux_audio_into_mp4(**kwargs)


def _save_outputs(**kwargs):
    from sglang.multimodal_gen.runtime.entrypoints.utils import save_outputs

    return save_outputs(**kwargs)


def _req_to_output_batch(req: Req) -> OutputBatch:
    return OutputBatch(
        output=req.output,
        output_file_paths=req.extra.get("decoded_output_paths"),
        audio=getattr(req, "audio", None),
        audio_sample_rate=getattr(req, "audio_sample_rate", None),
        fps=getattr(req, "fps", None),
        metrics=req.metrics,
        usage=getattr(req, "usage", None),
        trajectory_timesteps=getattr(req, "trajectory_timesteps", None),
        trajectory_latents=getattr(req, "trajectory_latents", None),
        rollout_trajectory_data=getattr(req, "rollout_trajectory_data", None),
        noise_pred=getattr(req, "noise_pred", None),
        trajectory_decoded=req.extra.get("trajectory_decoded"),
    )


class MediaEncodeStreamSession:
    """Consumer session for streaming frame chunks over a bounded StageChunkChannel.

    Producer calls ``push(frames)`` (or calls the session directly as a callable)
    with decoded chunks while a lazily spawned consumer thread drains the channel
    and feeds the media encoder on a dedicated CUDA stream.

    Memory bound:
    - When using the built-in ``CudaVideoEncoder`` / ``NvencVideoEncoder``, the
      total ``max_bytes`` budget (default 256 MiB) is split between the
      ``StageChunkChannel`` and the encoder's internal queue so combined live
      GPU frame copies never exceed ``max_bytes``.
    - When using a custom ``encoder_factory``, ``StageChunkChannel`` enforces
      the full ``max_bytes`` ceiling directly.
    """

    def __init__(
        self,
        save_file_path: str,
        batch: Req,
        *,
        finish_frames: Callable[[torch.Tensor], torch.Tensor] | None = None,
        audio: Any = None,
        audio_sample_rate: int | None = None,
        use_nvenc: bool = False,
        max_bytes: int = STREAMED_VIDEO_QUEUE_BYTES,
        max_chunks: int | None = None,
        encoder_factory: Callable[[str, torch.Tensor, dict[str, Any]], Any]
        | None = None,
        stage_name: str = "MediaEncodeStage",
        record_metrics: bool = True,
    ) -> None:
        if max_bytes <= 0:
            raise ValueError(f"max_bytes must be positive, got {max_bytes}")
        self.save_file_path = save_file_path
        self._batch = batch
        self._finish_frames = finish_frames
        self._audio = audio
        self._audio_sample_rate = audio_sample_rate
        self._use_nvenc = use_nvenc
        self._max_bytes = int(max_bytes)
        self._encoder_factory = encoder_factory
        self._stage_name = stage_name
        self._record_metrics = record_metrics

        if encoder_factory is None:
            # Split the budget across the stage channel and encoder queue so
            # combined queued GPU frame bytes stay bounded by max_bytes.
            self._channel_max_bytes = max(1, self._max_bytes // 2)
            self._encoder_queue_bytes = max(
                1, self._max_bytes - self._channel_max_bytes
            )
        else:
            self._channel_max_bytes = self._max_bytes
            self._encoder_queue_bytes = self._max_bytes

        self._channel: StageChunkChannel[tuple[torch.Tensor, Any]] = StageChunkChannel(
            max_bytes=self._channel_max_bytes,
            max_chunks=max_chunks,
        )
        self._state_lock = threading.Lock()
        self._consumer_thread: threading.Thread | None = None
        self._encoder: Any = None
        self._encoder_aborted = False
        self._nvenc_started = False
        self._encoded_frames = 0
        self._encode_duration_s = 0.0
        self._failed = False
        self._aborted = False
        self._warned_failure = False
        self._error: BaseException | None = None

    @property
    def channel(self) -> StageChunkChannel[tuple[torch.Tensor, Any]]:
        return self._channel

    @property
    def encoded_frames(self) -> int:
        return self._encoded_frames

    @property
    def encode_duration_s(self) -> float:
        return self._encode_duration_s

    @property
    def error(self) -> BaseException | None:
        return self._error

    def _ensure_consumer_started(self) -> None:
        with self._state_lock:
            if self._consumer_thread is not None or self._aborted:
                return
            thread = threading.Thread(
                target=self._consume_loop,
                name="sgl-media-encode-stream",
                daemon=True,
            )
            self._consumer_thread = thread
            thread.start()

    def _join_consumer(self) -> None:
        with self._state_lock:
            thread = self._consumer_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join()

    def _abort_encoder_once(self) -> None:
        with self._state_lock:
            if self._encoder_aborted or self._encoder is None:
                return
            self._encoder_aborted = True
            encoder = self._encoder
        try:
            encoder.abort()
        except Exception:
            logger.debug("Ignoring encoder abort error", exc_info=True)

    def _log_failure_once(self, exc: BaseException | None = None) -> None:
        with self._state_lock:
            if self._warned_failure:
                return
            self._warned_failure = True
        logger.warning_once(
            "Encoding the video while it decodes failed; saving it after the "
            "decode instead. Enable debug logging for exception details."
        )
        if exc is not None:
            logger.debug(
                "Streamed video encode failure",
                exc_info=(type(exc), exc, exc.__traceback__),
            )
        else:
            logger.debug("Streamed video encode failure", exc_info=True)

    def _mark_failed(self, exc: BaseException | None = None) -> None:
        with self._state_lock:
            self._failed = True
            if exc is not None and self._error is None:
                self._error = exc

    def open_encoder(self, frames: torch.Tensor):
        """Open the underlying media encoder for ``[3, T, H, W]`` frames."""
        height, width = int(frames.shape[-2]), int(frames.shape[-1])
        os.makedirs(os.path.dirname(self.save_file_path) or ".", exist_ok=True)
        kwargs = dict(
            device=frames.device,
            height=height,
            width=width,
            fps=self._batch.fps,
            num_frames=self._batch.num_frames or int(frames.shape[1]),
            audio_sample_rate=self._audio_sample_rate,
            output_compression=self._batch.output_compression,
            x264_preset=self._batch.x264_preset,
        )
        if self._encoder_factory is not None:
            return self._encoder_factory(self.save_file_path, frames, kwargs)

        if self._use_nvenc:
            nvenc_cls = _get_nvenc_video_encoder_cls()
            encoder = nvenc_cls.try_open(
                self.save_file_path,
                audio=None,
                **kwargs,
                # Queued frames stay FP32 until the NVENC worker converts them.
                max_queued_frames=max(
                    1, self._encoder_queue_bytes // max(1, 12 * height * width)
                ),
            )
            if encoder is not None:
                self._nvenc_started = True
                return encoder

        cuda_cls = _get_cuda_video_encoder_cls()
        return cuda_cls.open(
            self.save_file_path,
            audio=self._audio,
            **kwargs,
            max_queued_frames=max(
                1, self._encoder_queue_bytes // max(1, 3 * height * width)
            ),
        )

    def push(self, frames: torch.Tensor) -> None:
        """Push ``[1, 3, t, H, W]`` (or ``[3, t, H, W]``) decoded frames into the channel."""
        if self._failed or self._aborted:
            return
        try:
            # Untiled decoders can hand over an entire clip. Bound FP32
            # postprocessing too, not just the queued frame copies.
            height, width = int(frames.shape[-2]), int(frames.shape[-1])
            float_frame_bytes = max(1, 3 * height * width * 4)
            chunk_frames = max(1, (self._max_bytes // 4) // float_frame_bytes)
            split_dim = 2 if frames.ndim == 5 else 1
            for chunk in frames.split(chunk_frames, dim=split_dim):
                if self._failed or self._aborted:
                    return
                if self._finish_frames is not None:
                    chunk = self._finish_frames(chunk)
                if chunk.ndim == 5:
                    chunk = chunk[0]
                ready_event = None
                if chunk.is_cuda and torch.cuda.is_available():
                    ready_event = torch.cuda.Event()
                    ready_event.record(torch.cuda.current_stream(chunk.device))
                nbytes = int(chunk.numel() * chunk.element_size())
                self._ensure_consumer_started()
                self._channel.put((chunk, ready_event), nbytes)
        except _StreamEncoderUnavailableError:
            self._mark_failed()
        except StageChannelCancelledError:
            self._mark_failed()
        except Exception as exc:
            self._mark_failed(exc)
            self._channel.fail(exc)
            self.abort()
            self._log_failure_once(exc)

    __call__ = push

    def _consume_loop(self) -> None:
        started_at: float | None = None
        consumer_stream = None
        stream_device = None
        try:
            for chunk, ready_event in self._channel.iter_chunks():
                if started_at is None:
                    started_at = time.perf_counter()
                if self._encoder is None:
                    encoder = self.open_encoder(chunk)
                    if encoder is None:
                        raise _StreamEncoderUnavailableError(
                            f"No streaming encoder available for {self.save_file_path}"
                        )
                    with self._state_lock:
                        self._encoder = encoder
                        if self._aborted:
                            break

                if (
                    ready_event is not None
                    and chunk.is_cuda
                    and torch.cuda.is_available()
                ):
                    with torch.cuda.device(chunk.device):
                        if consumer_stream is None or stream_device != chunk.device:
                            consumer_stream = torch.cuda.Stream(device=chunk.device)
                            stream_device = chunk.device
                        consumer_stream.wait_event(ready_event)
                        chunk.record_stream(consumer_stream)
                        with torch.cuda.stream(consumer_stream):
                            self._encoder.write(chunk)
                else:
                    self._encoder.write(chunk)

                self._encoded_frames += int(chunk.shape[1])
                del chunk, ready_event

            if self._aborted:
                self._abort_encoder_once()
                return

            if self._encoder is not None:
                if consumer_stream is not None and stream_device is not None:
                    with torch.cuda.device(stream_device):
                        consumer_stream.synchronize()
                self._encoder.close()
                if self._nvenc_started and self._audio is not None:
                    _mux_audio_into_mp4(
                        save_file_path=self.save_file_path,
                        audio=self._audio,
                        frames=range(self._encoded_frames),
                        fps=self._batch.fps,
                        audio_sample_rate=self._audio_sample_rate,
                    )
                if started_at is not None:
                    self._encode_duration_s = time.perf_counter() - started_at
        except StageChannelCancelledError:
            self._abort_encoder_once()
        except _StreamEncoderUnavailableError as exc:
            self._mark_failed()
            self._channel.fail(exc)
            self._abort_encoder_once()
        except BaseException as exc:
            self._mark_failed(exc)
            self._channel.fail(exc)
            self._abort_encoder_once()

    def finish(self) -> list[str] | None:
        """Close the channel, drain the consumer, and return saved path or None."""
        self._channel.close()
        self._join_consumer()
        if self._failed or self._aborted or self._encoder is None:
            if self._error is not None:
                self._log_failure_once(self._error)
            return None
        if self._record_metrics and self._encode_duration_s > 0.0:
            record_async_stage_metrics(
                self._stage_name,
                getattr(self._batch, "metrics", None),
                self._encode_duration_s,
            )
        log_saved_output(logger, self.save_file_path)
        return [self.save_file_path]

    def abort(self) -> None:
        """Cancel the channel, abort any active encoder, and join the consumer thread."""
        with self._state_lock:
            self._aborted = True
        self._channel.cancel("MediaEncodeStreamSession aborted")
        self._abort_encoder_once()
        self._join_consumer()


class MediaEncodeStage(PipelineStage):
    """First-class media encoding and output serialization stage.

    Supports two unified execution paths under one stage contract:
    1. Async-tail batch mode (``forward`` / ``execute_tail`` / ``run_async``):
       runs output materialization and media encoding off the main GPU compute
       stream via ``AsyncStageRunner`` ordered after ``done_event``.
    2. Streaming chunk mode (``open_stream_session``): consumes bounded frame
       chunks from a ``StageChunkChannel`` concurrently while decoding runs.
    """

    execution_domain: StageExecutionDomain = StageExecutionDomain.MEDIA_CODEC
    execution_mode: StageExecutionMode = StageExecutionMode.ASYNC_TAIL

    @property
    def parallelism_type(self) -> StageParallelismType:
        return StageParallelismType.MAIN_RANK_ONLY

    @property
    def role_affinity(self) -> RoleType:
        return RoleType.POSTPROCESSOR

    def __init__(
        self,
        *,
        max_inflight: int = 2,
        max_workers: int = 1,
        device_index: int | None = None,
        stream_queue_bytes: int = STREAMED_VIDEO_QUEUE_BYTES,
        materialize_fn: Callable[[OutputBatch, Req], None] | None = None,
    ) -> None:
        try:
            super().__init__()
        except ValueError:
            # Allow lightweight construction in tests or standalone workers
            # before global ServerArgs are installed.
            self.server_args = None
            self._component_residency_manager = None
            self._registered_stage_name = None
            self._profile_stage_name = None
        self._max_inflight = max_inflight
        self._max_workers = max_workers
        self._device_index = device_index
        self._stream_queue_bytes = stream_queue_bytes
        self._materialize_fn = materialize_fn
        self._runner_lock = threading.Lock()
        self._runner: AsyncStageRunner | None = None

    @property
    def runner(self) -> AsyncStageRunner:
        """Lazily create the bounded background AsyncStageRunner on first async use."""
        with self._runner_lock:
            if self._runner is None:
                self._runner = AsyncStageRunner(
                    max_inflight=self._max_inflight,
                    max_workers=self._max_workers,
                    thread_name_prefix="sgl-media-encode",
                    device_index=self._device_index,
                )
            return self._runner

    def encode_output_batch(
        self,
        output_batch: OutputBatch,
        req: Req,
    ) -> OutputBatch:
        """Materialize and save an OutputBatch synchronously on the current thread."""
        if self._materialize_fn is not None:
            self._materialize_fn(output_batch, req)
            return output_batch

        if output_batch.output is None or output_batch.output_file_paths is not None:
            return output_batch
        if not (req.save_output or req.return_image_bytes):
            return output_batch

        num_outputs = len(output_batch.output)
        image_bytes = [] if req.return_image_bytes else None
        output_batch.output_file_paths = _save_outputs(
            outputs=output_batch.output,
            data_type=req.data_type,
            fps=req.fps,
            save_output=req.save_output,
            build_output_path=lambda idx: req.output_file_path(num_outputs, idx),
            audio=output_batch.audio,
            audio_sample_rate=output_batch.audio_sample_rate,
            image_bytes_out=image_bytes,
            output_compression=req.output_compression,
            x264_preset=req.x264_preset,
            enable_frame_interpolation=req.enable_frame_interpolation,
            frame_interpolation_exp=req.frame_interpolation_exp,
            frame_interpolation_scale=req.frame_interpolation_scale,
            frame_interpolation_model_path=req.frame_interpolation_model_path,
            enable_upscaling=req.enable_upscaling,
            upscaling_model_path=req.upscaling_model_path,
            upscaling_scale=req.upscaling_scale,
        )
        output_batch.output_image_bytes = image_bytes
        if req.return_file_paths_only:
            output_batch.output = None
            output_batch.audio = None
            output_batch.audio_sample_rate = None
        return output_batch

    def forward(
        self,
        batch: Req,
        server_args: ServerArgs,
    ) -> OutputBatch:
        del server_args
        output_batch = _req_to_output_batch(batch)
        return self.encode_output_batch(output_batch, batch)

    def _make_batch_work(
        self,
        output_batch: OutputBatch,
        req: Req,
        finalize_fn: Callable[[OutputBatch, Req], None] | None,
    ) -> Callable[[], OutputBatch]:
        def _work() -> OutputBatch:
            if finalize_fn is not None:
                finalize_fn(output_batch, req)
                return output_batch
            return self.encode_output_batch(output_batch, req)

        return _work

    def execute_tail(
        self,
        output_batch: OutputBatch,
        req: Req,
        *,
        finalize_fn: Callable[[OutputBatch, Req], None] | None = None,
        done_event: Any = None,
        device_index: int | None = None,
        output_metrics: Any = None,
        stream_getter: Callable[[Any], Any] | None = None,
    ) -> OutputBatch:
        """Run batch encoding ordered after ``done_event`` on the caller's finalize thread."""
        resolved_device = self._device_index if device_index is None else device_index
        metrics = output_batch.metrics if output_metrics is None else output_metrics
        return AsyncStageRunner.execute_ordered_on_stream(
            self._make_batch_work(output_batch, req, finalize_fn),
            device_index=resolved_device,
            done_event=done_event,
            stage_name=self._active_profile_stage_name(),
            metrics=metrics,
            stream_getter=stream_getter,
        )

    def run_async(
        self,
        output_batch: OutputBatch,
        req: Req,
        *,
        finalize_fn: Callable[[OutputBatch, Req], None] | None = None,
        done_event: Any = None,
        device_index: int | None = None,
        output_metrics: Any = None,
        timeout: float | None = None,
    ) -> Future[OutputBatch]:
        """Submit batch media encoding to this stage's bounded AsyncStageRunner."""
        metrics = output_batch.metrics if output_metrics is None else output_metrics
        return self.runner.submit(
            self._make_batch_work(output_batch, req, finalize_fn),
            stage_name=self._active_profile_stage_name(),
            metrics=metrics,
            done_event=done_event,
            device_index=device_index,
            timeout=timeout,
        )

    def open_stream_session(
        self,
        save_file_path: str,
        batch: Req,
        *,
        finish_frames: Callable[[torch.Tensor], torch.Tensor] | None = None,
        audio: Any = None,
        audio_sample_rate: int | None = None,
        use_nvenc: bool = False,
        max_bytes: int | None = None,
        max_chunks: int | None = None,
        encoder_factory: Callable[[str, torch.Tensor, dict[str, Any]], Any]
        | None = None,
        record_metrics: bool = True,
    ) -> MediaEncodeStreamSession:
        """Open a bounded streaming session consuming decoded frame chunks."""
        return MediaEncodeStreamSession(
            save_file_path,
            batch,
            finish_frames=finish_frames,
            audio=audio,
            audio_sample_rate=audio_sample_rate,
            use_nvenc=use_nvenc,
            max_bytes=(self._stream_queue_bytes if max_bytes is None else max_bytes),
            max_chunks=max_chunks,
            encoder_factory=encoder_factory,
            stage_name=self._active_profile_stage_name(),
            record_metrics=record_metrics,
        )

    def close(
        self,
        *,
        wait: bool = True,
        timeout: float | None = None,
        cancel_pending: bool = False,
    ) -> None:
        """Shut down the lazy AsyncStageRunner if it was created."""
        with self._runner_lock:
            runner = self._runner
            self._runner = None
        if runner is not None:
            runner.close(wait=wait, timeout=timeout, cancel_pending=cancel_pending)
