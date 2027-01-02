# SPDX-License-Identifier: Apache-2.0
"""Encode a video request's MP4 while its decoding stage is still producing frames."""

from __future__ import annotations

from collections.abc import Callable

import torch

from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.task_type import DataType
from sglang.multimodal_gen.runtime.distributed import (
    get_decode_parallel_group_coordinator,
    get_replica_group,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.media_encode import (
    STREAMED_VIDEO_QUEUE_BYTES,
    MediaEncodeStage,
    MediaEncodeStreamSession,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs

# Converted frames the encoder may hold on the GPU before the decode waits for it.
_STREAMED_VIDEO_QUEUE_BYTES = STREAMED_VIDEO_QUEUE_BYTES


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

    Delegates bounded chunk buffering and encoder lifecycle to
    :class:`MediaEncodeStage` / :class:`MediaEncodeStreamSession`.
    ``audio`` may be a zero-argument callable (``CudaVideoEncoder.open``).
    """

    discard_returned_frames: bool = True

    def __init__(
        self,
        save_file_path: str,
        batch: Req,
        finish_frames: Callable[[torch.Tensor], torch.Tensor] | None = None,
        audio=None,
        audio_sample_rate: int | None = None,
        use_nvenc: bool = False,
        stage: MediaEncodeStage | None = None,
    ):
        self.save_file_path = save_file_path
        self._use_nvenc = use_nvenc
        self._stage = stage if stage is not None else MediaEncodeStage()
        self._session: MediaEncodeStreamSession = self._stage.open_stream_session(
            save_file_path,
            batch,
            finish_frames=finish_frames,
            audio=audio,
            audio_sample_rate=audio_sample_rate,
            use_nvenc=use_nvenc,
            max_bytes=_STREAMED_VIDEO_QUEUE_BYTES,
        )

    @property
    def session(self) -> MediaEncodeStreamSession:
        return self._session

    def __call__(self, frames: torch.Tensor) -> None:
        """Encode frames that are [1, 3, t, H, W] in [0, 1] after ``finish_frames``."""
        self._session.push(frames)

    def _open(self, frames: torch.Tensor):
        return self._session.open_encoder(frames)

    def finish(self) -> list[str] | None:
        """The saved path, or None when the worker has to save the frames instead."""
        return self._session.finish()

    def abort(self) -> None:
        self._session.abort()
