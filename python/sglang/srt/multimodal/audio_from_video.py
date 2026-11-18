# Copyright 2025 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Decode audio from media containers with PyAV."""

import io
import logging
from typing import BinaryIO

import numpy as np

from sglang.srt.multimodal.media_budget import (
    MAX_DECODED_BYTES,
    ByteBudget,
    MediaBudgetExceeded,
)
from sglang.srt.observability.log_redaction import redact_exception

logger = logging.getLogger(__name__)

_AUDIO_CONTAINER_SIGNATURES = (
    ((4, b"ftyp"),),
    ((0, b"RIFF"), (8, b"AVI ")),
    ((0, b"#!AMR\n"),),
    ((0, b"#!AMR-WB\n"),),
    # EBML magic: WebM / Matroska (e.g. browser MediaRecorder output)
    ((0, b"\x1a\x45\xdf\xa3"),),
)


class AudioContainerDecodeError(ValueError):
    """A public diagnostic that never contains codec output or media contents."""

    def __init__(self):
        super().__init__(
            "Invalid input_audio: no decodable audio stream was found in the media container."
        )


def is_audio_container(data: bytes) -> bool:
    """Return whether the header identifies a supported media container."""
    return any(
        all(data[offset : offset + len(magic)] == magic for offset, magic in signature)
        for signature in _AUDIO_CONTAINER_SIGNATURES
    )


def _append_resampled_frames(
    chunks: list[np.ndarray],
    frames,
    budget: ByteBudget,
    *,
    mono: bool,
) -> None:
    for frame in frames:
        budget.charge(frame.samples * len(frame.layout.channels) * 4)
        array = frame.to_ndarray()
        chunks.append(array.reshape(-1) if mono else array.T)


def decode_audio_container(
    source: bytes | str | BinaryIO,
    *,
    target_sr: int,
    mono: bool,
) -> np.ndarray:
    """Strictly decode the first audio stream from a supported container."""
    if not isinstance(target_sr, int) or target_sr <= 0:
        raise AudioContainerDecodeError()
    if isinstance(source, bytes) and not source:
        raise AudioContainerDecodeError()
    if isinstance(source, str) and source.startswith(("http://", "https://")):
        from sglang.srt.multimodal.media_io import (
            download_remote_media,
            media_url_timeout,
        )

        source = download_remote_media(source, timeout=media_url_timeout(5))

    try:
        import av

        input_source = io.BytesIO(source) if isinstance(source, bytes) else source
        # Client bytes must not make a demuxer fetch the URLs a playlist names.
        options = {} if isinstance(source, str) else {"protocol_whitelist": "data"}
        with av.open(input_source, options=options) as container:
            if not container.streams.audio:
                raise AudioContainerDecodeError()

            audio_stream = container.streams.audio[0]
            if mono:
                resampler = av.audio.resampler.AudioResampler(
                    format="fltp", layout="mono", rate=target_sr
                )
            else:
                resampler = av.audio.resampler.AudioResampler(
                    format="fltp", rate=target_sr
                )

            budget = ByteBudget(MAX_DECODED_BYTES)
            chunks: list[np.ndarray] = []
            skipped_packets = 0
            first_decode_error = None
            for packet in container.demux(audio_stream):
                try:
                    for frame in packet.decode():
                        _append_resampled_frames(
                            chunks,
                            resampler.resample(frame),
                            budget,
                            mono=mono,
                        )
                except av.error.FFmpegError as error:
                    skipped_packets += 1
                    if first_decode_error is None:
                        first_decode_error = error

            _append_resampled_frames(
                chunks,
                resampler.resample(None),
                budget,
                mono=mono,
            )
            if skipped_packets:
                logger.warning(
                    "Skipped %d undecodable audio packet(s); kept %d decoded "
                    "chunk(s). First decode error: %s",
                    skipped_packets,
                    len(chunks),
                    redact_exception(first_decode_error),
                )
    except (AudioContainerDecodeError, MediaBudgetExceeded):
        raise
    except Exception as error:
        raise AudioContainerDecodeError() from error

    if not chunks:
        if first_decode_error is not None:
            raise AudioContainerDecodeError() from first_decode_error
        raise AudioContainerDecodeError()

    waveform = np.concatenate(chunks, axis=0)
    expected_ndim = 1 if mono else 2
    if waveform.ndim != expected_ndim or waveform.size == 0:
        raise AudioContainerDecodeError()
    return np.ascontiguousarray(waveform, dtype=np.float32)


def extract_audio_from_video_bytes(
    video_bytes: bytes,
    target_sr: int = 16000,
) -> np.ndarray | None:
    """Extract optional mono audio for callers that accept silent videos."""
    try:
        return decode_audio_container(
            video_bytes,
            target_sr=target_sr,
            mono=True,
        )
    except MediaBudgetExceeded:
        raise
    except Exception:
        logger.warning("Error extracting audio from video", exc_info=True)
        return None
