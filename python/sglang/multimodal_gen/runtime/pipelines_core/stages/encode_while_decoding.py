# SPDX-License-Identifier: Apache-2.0
"""Encode a video request's MP4 while its decoding stage is still producing frames."""

from __future__ import annotations

import os
from collections.abc import Callable

import torch

from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.task_type import DataType
from sglang.multimodal_gen.runtime.distributed import (
    get_decode_parallel_group_coordinator,
    get_replica_group,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.observability.logging import log_saved_output
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

# Converted frames the encoder may hold on the GPU before the decode waits for it.
_STREAMED_VIDEO_QUEUE_BYTES = 256 * 1024 * 1024


def can_encode_while_decoding(
    batch: Req, server_args: ServerArgs, batch_size: int
) -> bool:
    """Rank-independent eligibility, including ranks that only decode audio/video."""
    return (
        batch.save_output
        and batch.return_file_paths_only
        and not batch.return_raw_frames
        and not (batch.extra or {}).get("retain_decoded_frames", False)
        and batch.data_type == DataType.VIDEO
        and not batch.enable_frame_interpolation
        and not batch.enable_upscaling
        and batch_size == 1
        and not (batch.extra or {}).get("dynamic_batch_output_paths")
        and not server_args.enable_torch_compile
        and type(server_args.pipeline_config).post_decoding
        is PipelineConfig.post_decoding
        # S2V trims its reference/motion frames there and muxes audio after.
        and type(server_args.pipeline_config).postprocess_decoded_batch
        is PipelineConfig.postprocess_decoded_batch
    )


def output_rank_video_path(
    batch: Req,
    server_args: ServerArgs,
    batch_size: int,
    *,
    device: torch.device | None = None,
) -> str | None:
    """Where the output rank can write the MP4 during the decode, on every rank."""
    if not can_encode_while_decoding(batch, server_args, batch_size):
        return None
    save_file_path = batch.output_file_path(1, 0)
    if device is not None:
        from sglang.multimodal_gen.runtime.postprocess.video.encoder import (
            CudaVideoEncoder,
        )

        if not CudaVideoEncoder.can_open(
            save_file_path,
            device=device,
            output_compression=batch.output_compression,
        ):
            return None
    return save_file_path


def streamed_video_output_path(
    batch: Req,
    server_args: ServerArgs,
    batch_size: int,
    *,
    device: torch.device | None = None,
) -> str | None:
    """Where the output rank can write the MP4 during the decode, if anywhere."""
    if model_parallel_is_initialized() and get_replica_group().rank_in_group != 0:
        return None
    return output_rank_video_path(batch, server_args, batch_size, device=device)


def output_rank_saved(saved: bool) -> bool:
    """The output rank's ``saved``, on every VAE decode rank.

    Every rank of the decode group calls it exactly when the output rank streams.
    """
    if not model_parallel_is_initialized():
        return saved
    group = get_decode_parallel_group_coordinator()
    if group.world_size == 1:
        return saved
    decision = torch.tensor([int(saved)], dtype=torch.int32)
    torch.distributed.broadcast(
        decision, src=get_replica_group().first_rank, group=group.cpu_group
    )
    return bool(decision.item())


class EncodeWhileDecoding:
    """Feed each run of finished frames to the MP4 encoder while the VAE decodes the rest.

    ``audio`` may be a zero-argument callable resolved by either encoder path.
    """

    def __init__(
        self,
        save_file_path: str,
        batch: Req,
        finish_frames: Callable[[torch.Tensor], torch.Tensor] | None = None,
        audio=None,
        audio_sample_rate: int | None = None,
        use_nvenc: bool = False,
    ):
        self.save_file_path = save_file_path
        self._batch = batch
        self._finish_frames = finish_frames
        self._audio = audio
        self._audio_sample_rate = audio_sample_rate
        self._use_nvenc = use_nvenc
        self._encoder = None
        self._failed = False
        self._nvenc_started = False
        self._encoded_frames = 0

    def __call__(self, frames: torch.Tensor) -> None:
        """Encode frames that are [1, 3, t, H, W] in [0, 1] after ``finish_frames``."""
        if self._failed:
            return
        try:
            # Untiled decoders can hand over an entire clip. Bound FP32
            # postprocessing too, not just the queued uint8 frame copies.
            height, width = frames.shape[-2:]
            float_frame_bytes = 3 * height * width * 4
            chunk_frames = max(
                1, (_STREAMED_VIDEO_QUEUE_BYTES // 4) // float_frame_bytes
            )
            for chunk in frames.split(chunk_frames, dim=2):
                if self._finish_frames is not None:
                    chunk = self._finish_frames(chunk)
                chunk = chunk[0]
                if self._encoder is None:
                    self._encoder = self._open(chunk)
                    if self._encoder is None:
                        self._failed = True
                        return
                self._encoder.write(chunk)
                self._encoded_frames += int(chunk.shape[1])
        except Exception:
            self._fail()

    def _open(self, frames: torch.Tensor):
        from sglang.multimodal_gen.runtime.postprocess.video.encoder import (
            CudaVideoEncoder,
        )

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
        if self._use_nvenc:
            from sglang.multimodal_gen.runtime.postprocess.video.nvenc import (
                NvencVideoEncoder,
            )

            encoder = NvencVideoEncoder.try_open(
                self.save_file_path,
                audio=None,
                **kwargs,
                # These queued frames are FP32 until the worker converts them.
                max_queued_frames=max(
                    1, _STREAMED_VIDEO_QUEUE_BYTES // (12 * height * width)
                ),
            )
            if encoder is not None:
                self._nvenc_started = True
                return encoder
        return CudaVideoEncoder.open(
            self.save_file_path,
            audio=self._audio,
            **kwargs,
            max_queued_frames=_STREAMED_VIDEO_QUEUE_BYTES // (3 * height * width),
        )

    def finish(self) -> list[str] | None:
        """The saved path, or None when the worker has to save the frames instead."""
        if self._failed or self._encoder is None:
            return None
        try:
            self._encoder.close()
            if self._nvenc_started and self._audio is not None:
                from sglang.multimodal_gen.runtime.postprocess.video.encoder import (
                    _maybe_mux_audio_into_mp4,
                )

                # NVENC writes a silent MP4, so deferred audio resolves here.
                audio = self._audio() if callable(self._audio) else self._audio
                if audio is not None:
                    _maybe_mux_audio_into_mp4(
                        save_file_path=self.save_file_path,
                        audio=audio,
                        frames=range(self._encoded_frames),
                        fps=self._batch.fps,
                        audio_sample_rate=self._audio_sample_rate,
                    )
        except Exception:
            self._fail()
            return None
        log_saved_output(logger, self.save_file_path)
        return [self.save_file_path]

    def abort(self) -> None:
        if self._encoder is not None:
            self._encoder.abort()

    def _fail(self) -> None:
        self._failed = True
        self.abort()
        logger.warning_once(
            "Encoding the video while it decodes failed; saving it after the "
            "decode instead. Enable debug logging for exception details."
        )
        logger.debug("Streamed video encode failure", exc_info=True)
