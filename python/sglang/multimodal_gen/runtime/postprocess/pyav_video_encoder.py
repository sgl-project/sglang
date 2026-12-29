# SPDX-License-Identifier: Apache-2.0
"""CPU H.264/AAC output with bounded parallel frame conversion."""

import os
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, suppress
from fractions import Fraction
from functools import lru_cache

import numpy as np

from sglang.multimodal_gen.runtime.postprocess.video.ffmpeg import X264_PRESET
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

try:
    import av
except ModuleNotFoundError as exc:
    if exc.name != "av":
        raise
    av = None
else:
    from av.codec import Codec
    from av.video.reformatter import VideoReformatter

logger = init_logger(__name__)

_MAX_CONVERSION_THREADS = 8
_MAX_PENDING_FRAMES = 16
_frame_state = threading.local()


@lru_cache(maxsize=1)
def _frame_executor() -> ThreadPoolExecutor:
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError) as exc:
        logger.warning("Cannot read CPU affinity (%s), using os.cpu_count()", exc)
        cpus = os.cpu_count() or 1
    return ThreadPoolExecutor(
        max_workers=min(_MAX_CONVERSION_THREADS, cpus), thread_name_prefix="video-yuv"
    )


def _prepare_frame(frame: np.ndarray, width: int, height: int):
    channels = frame.shape[2] if frame.ndim == 3 else 1
    pixel_format = {1: "gray", 3: "rgb24", 4: "rgba"}[channels]
    if channels == 1:
        frame = frame.reshape(frame.shape[:2])
    source = av.VideoFrame.from_ndarray(
        np.ascontiguousarray(frame), format=pixel_format
    )
    reformatter = getattr(_frame_state, "reformatter", None)
    if reformatter is None:
        reformatter = _frame_state.reformatter = VideoReformatter()
    return reformatter.reformat(
        source, width=width, height=height, format="yuv420p", interpolation="BICUBIC"
    )


def _iter_prepared_frames(frames: list, width: int, height: int):
    executor = _frame_executor()
    pending = deque()
    shape = np.asarray(frames[0]).shape
    try:
        for frame in frames:
            frame = np.asarray(frame)
            if frame.shape != shape or frame.dtype != np.uint8:
                raise ValueError(
                    "video frames must have matching shapes and uint8 dtype"
                )
            pending.append(executor.submit(_prepare_frame, frame, width, height))
            if len(pending) == _MAX_PENDING_FRAMES:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
    finally:
        for future in pending:
            future.cancel()


def _encode_audio(container, audio: np.ndarray, sample_rate: int) -> None:
    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim == 1:
        samples = samples[:, None]
    layout = av.AudioLayout(f"{samples.shape[1]}c").name
    rates = Codec("aac", "w").audio_rates
    output_rate = min(rates, key=lambda rate: abs(rate - sample_rate))
    stream = container.add_stream("aac", rate=output_rate)
    stream.layout = layout
    frame = av.AudioFrame.from_ndarray(
        np.ascontiguousarray(samples.T), format="fltp", layout=layout
    )
    frame.sample_rate = sample_rate
    frame.pts = 0
    frame.time_base = Fraction(1, sample_rate)
    for packet in stream.encode(frame):
        container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)


def save_video_pyav(
    save_file_path: str,
    frames: list,
    *,
    fps: int,
    quality: float,
    x264_preset: str | None = None,
    audio: np.ndarray | None = None,
    audio_sample_rate: int | None = None,
) -> None:
    """Encode uint8 frames and optional sample-major audio directly into an MP4.

    Prepare up to 16 frames ahead, with one reformatter per conversion thread.
    Encode and mux on the calling thread to preserve frame order.
    """
    if av is None:
        raise ImportError("PyAV video encoding requires the av package")

    if not frames:
        raise ValueError("video output requires at least one frame")
    if not 1 <= quality <= 10:
        raise ValueError("video quality must be between 1 and 10")
    height, width = np.asarray(frames[0]).shape[:2]
    # Preserve the existing output's macroblock alignment.
    macro_block_size = 16
    output_width = (width + macro_block_size - 1) // macro_block_size * macro_block_size
    output_height = (
        (height + macro_block_size - 1) // macro_block_size * macro_block_size
    )
    rate = Fraction(str(fps))
    while True:
        with ExitStack() as stack:
            container = stack.enter_context(
                av.open(save_file_path, mode="w", format="mp4")
            )
            video_stream = container.add_stream("libx264", rate=rate)
            video_stream.width = output_width
            video_stream.height = output_height
            video_stream.pix_fmt = "yuv420p"
            video_stream.options = {
                "preset": x264_preset or X264_PRESET,
                "crf": str(int((1 - quality / 10.0) * 51)),
            }
            if audio is not None and audio.size:
                try:
                    if not audio_sample_rate:
                        raise ValueError("audio output requires a sample rate")
                    # Encode audio first so the muxer can interleave video as it arrives.
                    _encode_audio(container, audio, audio_sample_rate)
                except Exception as exc:
                    logger.warning(
                        "Failed to encode MP4 audio, saving silent video: %s", exc
                    )
                    # Discard the container, which may already contain AAC packets.
                    with suppress(av.FFmpegError):
                        stack.close()
                    audio = None
                    continue

            with closing(
                _iter_prepared_frames(frames, output_width, output_height)
            ) as prepared:
                for index, frame in enumerate(prepared):
                    frame.pts = index
                    frame.time_base = 1 / rate
                    for packet in video_stream.encode(frame):
                        container.mux(packet)
            for packet in video_stream.encode():
                container.mux(packet)
            return
