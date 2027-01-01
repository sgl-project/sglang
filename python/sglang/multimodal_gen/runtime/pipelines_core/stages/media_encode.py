# SPDX-License-Identifier: Apache-2.0
"""First-class media encoding stage supporting async-tail and streaming execution.

Boundary with tensor postprocessing:
    PostprocessStage (GPU/SYNC model tensor transforms)
        -> [optional neural frame enhancement]
        -> MediaEncodeStage (MEDIA_CODEC, async-tail / streaming serialization)
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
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
    StageChannelCancelledError,
    StageChunkChannel,
    detach_error,
    execute_ordered_on_stream,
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
# ---------------------------------------------------------------------------
def _get_cuda_video_encoder_cls():
    from sglang.multimodal_gen.runtime.postprocess.video.encoder import (
        CudaVideoEncoder,
    )

    return CudaVideoEncoder


def _get_nvenc_video_encoder_cls():
    from sglang.multimodal_gen.runtime.postprocess.video.nvenc import (
        NvencVideoEncoder,
    )

    return NvencVideoEncoder


def _mux_audio_into_mp4(**kwargs) -> None:
    from sglang.multimodal_gen.runtime.postprocess.video.encoder import (
        _maybe_mux_audio_into_mp4,
    )

    _maybe_mux_audio_into_mp4(**kwargs)


def _compact_chunk_for_queue(chunk: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Ensure a queued frame chunk does not pin a larger backing allocation.

    Sliced views from multi-frame decode windows (e.g. a trailing 2-frame slice
    from a 12-frame window) would otherwise keep the entire window alive in GPU
    memory while only charging visible bytes. Compact-copying when backing
    storage exceeds visible bytes enforces a true hard memory ceiling with zero
    copy overhead when ``chunk`` already owns compact storage.
    """
    visible_bytes = int(chunk.numel() * chunk.element_size())
    try:
        storage_bytes = int(chunk.untyped_storage().nbytes())
    except Exception:
        storage_bytes = visible_bytes
    if storage_bytes > visible_bytes:
        chunk = chunk.clone(memory_format=torch.contiguous_format)
        try:
            storage_bytes = int(chunk.untyped_storage().nbytes())
        except Exception:
            storage_bytes = visible_bytes
    return chunk, max(visible_bytes, storage_bytes)


class MediaEncodeStreamSession:
    """Consumer session for streaming frame chunks over a bounded StageChunkChannel.

    Producer calls ``push(frames)`` (or calls the session directly) with decoded
    chunks while a lazily spawned consumer thread drains the channel and feeds
    the media encoder on a dedicated CUDA stream.

    Memory bound:
    - Each queued chunk is detached from larger backing storages before
      enqueueing so retained GPU memory matches charged channel bytes.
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
        self._completed = False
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

    @staticmethod
    def _safe_abort_encoder(encoder: Any) -> None:
        try:
            encoder.abort()
        except Exception:
            logger.debug("Ignoring encoder abort error", exc_info=True)

    def _pop_live_encoder(self, *, mark_aborted: bool = False) -> Any:
        with self._state_lock:
            if mark_aborted:
                self._aborted = True
            encoder = self._encoder
            self._encoder = None
        return encoder

    def _abort_live_encoder(self, *, mark_aborted: bool = False) -> None:
        encoder = self._pop_live_encoder(mark_aborted=mark_aborted)
        if encoder is not None:
            self._safe_abort_encoder(encoder)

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

    def _record_failure(self, exc: BaseException) -> None:
        # Log with the full traceback now, then retain only a traceback-free
        # copy so neither stack locals nor GPU chunks stay pinned.
        self._log_failure_once(exc)
        detached = detach_error(exc)
        self._mark_failed(detached)
        self._channel.fail(detached)

    def _mark_failed(self, exc: BaseException | None = None) -> None:
        detached = detach_error(exc) if exc is not None else None
        with self._state_lock:
            self._failed = True
            if detached is not None and self._error is None:
                self._error = detached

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
            request_quality=getattr(self._batch, "quality", "exact"),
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
                chunk, nbytes = _compact_chunk_for_queue(chunk)
                ready_event = None
                if chunk.is_cuda and torch.cuda.is_available():
                    ready_event = torch.cuda.Event()
                    ready_event.record(torch.cuda.current_stream(chunk.device))
                self._ensure_consumer_started()
                self._channel.put((chunk, ready_event), nbytes)
                del chunk, ready_event
        except _StreamEncoderUnavailableError:
            self._mark_failed()
        except StageChannelCancelledError:
            self._mark_failed()
        except Exception as exc:
            self._record_failure(exc)
            self.abort()

    __call__ = push

    def _is_aborted(self) -> bool:
        with self._state_lock:
            return self._aborted

    def _acquire_encoder(self, chunk: torch.Tensor) -> Any:
        """Return the active encoder, opening it lazily unless already aborted."""
        with self._state_lock:
            if self._aborted:
                return None
            if self._encoder is not None:
                return self._encoder
        opened = self.open_encoder(chunk)
        if opened is None:
            raise _StreamEncoderUnavailableError(
                f"No streaming encoder available for {self.save_file_path}"
            )
        with self._state_lock:
            if not self._aborted:
                self._encoder = opened
                return opened
        self._safe_abort_encoder(opened)
        return None

    def _consume_loop(self) -> None:
        started_at: float | None = None
        consumer_stream = None
        stream_device = None
        try:
            for chunk, ready_event in self._channel.iter_chunks():
                if started_at is None:
                    started_at = time.perf_counter()
                encoder = self._acquire_encoder(chunk)
                if encoder is None:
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
                        if self._is_aborted():
                            break
                        with torch.cuda.stream(consumer_stream):
                            encoder.write(chunk)
                else:
                    if self._is_aborted():
                        break
                    encoder.write(chunk)

                self._encoded_frames += int(chunk.shape[1])
                del chunk, ready_event, encoder

            with self._state_lock:
                encoder = None if self._aborted else self._encoder
            if encoder is None:
                return

            if consumer_stream is not None and stream_device is not None:
                with torch.cuda.device(stream_device):
                    consumer_stream.synchronize()
            if self._is_aborted():
                return
            encoder.close()
            if self._nvenc_started and self._audio is not None:
                if self._is_aborted():
                    return
                _mux_audio_into_mp4(
                    save_file_path=self.save_file_path,
                    audio=self._audio,
                    frames=range(self._encoded_frames),
                    fps=self._batch.fps,
                    audio_sample_rate=self._audio_sample_rate,
                )
            with self._state_lock:
                self._encoder = None
                if not self._aborted:
                    self._completed = True
            if started_at is not None:
                self._encode_duration_s = time.perf_counter() - started_at
        except StageChannelCancelledError:
            self._abort_live_encoder()
        except _StreamEncoderUnavailableError as exc:
            self._mark_failed()
            self._channel.fail(detach_error(exc))
            self._abort_live_encoder()
        except BaseException as exc:
            with self._state_lock:
                aborted = self._aborted
            if not aborted:
                self._record_failure(exc)
            self._abort_live_encoder()

    def finish(self) -> list[str] | None:
        """Close the channel, drain the consumer, and return saved path or None."""
        self._channel.close()
        self._join_consumer()
        if self._failed or self._aborted or not self._completed:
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
        encoder = self._pop_live_encoder(mark_aborted=True)
        self._channel.cancel("MediaEncodeStreamSession aborted")
        if encoder is not None:
            self._safe_abort_encoder(encoder)
            del encoder
        self._join_consumer()


class MediaEncodeStage(PipelineStage):
    """Media encoding and deferred output finalization stage.

    Supports two runtime entry points under one stage contract:
    1. ``execute_tail``: runs deferred output finalization on a dedicated device
       stream ordered after ``done_event`` (invoked by ``GPUWorker._finalize_deferred``
       on ``Scheduler``'s bounded finalize thread).
    2. ``open_stream_session``: consumes bounded frame chunks over a
       ``StageChunkChannel`` while decoding runs (invoked by ``EncodeWhileDecoding``).
    """

    execution_domain: StageExecutionDomain = StageExecutionDomain.MEDIA_CODEC
    execution_mode: StageExecutionMode = StageExecutionMode.ASYNC_TAIL

    @property
    def parallelism_type(self) -> StageParallelismType:
        return StageParallelismType.MAIN_RANK_ONLY

    # Runs on the decoder worker until a dedicated postprocessor coordinator
    # route is wired end-to-end.
    @property
    def role_affinity(self) -> RoleType:
        return RoleType.DECODER

    def __init__(
        self,
        *,
        device_index: int | None = None,
        stream_queue_bytes: int = STREAMED_VIDEO_QUEUE_BYTES,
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
        self._device_index = device_index
        self._stream_queue_bytes = stream_queue_bytes

    def forward(
        self,
        batch: Req,
        server_args: ServerArgs,
    ) -> OutputBatch:
        del batch, server_args
        raise NotImplementedError(
            "MediaEncodeStage executes via execute_tail() or open_stream_session()."
        )

    def execute_tail(
        self,
        output_batch: OutputBatch,
        req: Req,
        *,
        finalize_fn: Callable[[OutputBatch, Req], None],
        done_event: Any = None,
        device_index: int | None = None,
        output_metrics: Any = None,
        stream_getter: Callable[[Any], Any] | None = None,
    ) -> OutputBatch:
        """Run deferred finalization ordered after ``done_event`` on the finalize thread."""
        resolved_device = self._device_index if device_index is None else device_index
        metrics = output_batch.metrics if output_metrics is None else output_metrics
        # Skip encoding attribution when media was already encoded and saved
        # while decoding (EncodeWhileDecoding), so finalizing the empty output
        # does not overwrite the actual streamed encode duration.
        already_encoded = output_batch.output is None and bool(
            output_batch.output_file_paths
        )
        stage_name = None if already_encoded else self._active_profile_stage_name()

        def _work() -> OutputBatch:
            finalize_fn(output_batch, req)
            return output_batch

        return execute_ordered_on_stream(
            _work,
            device_index=resolved_device,
            done_event=done_event,
            stage_name=stage_name,
            metrics=metrics,
            stream_getter=stream_getter,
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
