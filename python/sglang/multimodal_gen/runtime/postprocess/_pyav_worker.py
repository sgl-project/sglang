# SPDX-License-Identifier: Apache-2.0
"""Isolated worker process for CPU H.264/AAC MP4 encoding via PyAV.

Invoked directly as a script by ``pyav_video_encoder.py`` over stdin/stdout JSON
lines with raw frames and audio transferred through POSIX shared memory. Running
as a standalone script avoids importing ``sglang`` or ``torch`` in the child and
isolates ``libavcodec``/``libswscale`` C-extension crashes from GPU workers.
"""

from __future__ import annotations

import ctypes
import json
import os
import signal
import sys
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, suppress
from fractions import Fraction
from multiprocessing import shared_memory

# Remove this module's directory from sys.path so sibling modules never shadow
# stdlib or third-party imports when invoked as a direct script.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != _SCRIPT_DIR]

import av
import numpy as np
from av.codec import Codec
from av.video.reformatter import VideoReformatter


class _FrameThreadState(threading.local):
    def __init__(self) -> None:
        self.reformatter = VideoReformatter()


_frame_state = _FrameThreadState()
_executor: ThreadPoolExecutor | None = None
_executor_workers = 0


def _arm_parent_death_signal() -> None:
    if sys.platform != "linux":
        return
    try:
        parent_pid = os.getppid()
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        # PR_SET_PDEATHSIG = 1
        if libc.prctl(1, signal.SIGKILL) == 0 and os.getppid() != parent_pid:
            os.kill(os.getpid(), signal.SIGKILL)
    except OSError:
        pass


def _open_shared_memory(name: str) -> shared_memory.SharedMemory:
    # Parent owns shm lifecycle and unlinks it; disable child resource_tracker
    # registration so the child never warns or prematurely unlinks parent shm.
    if sys.version_info >= (3, 13):
        return shared_memory.SharedMemory(name=name, create=False, track=False)
    shm = shared_memory.SharedMemory(name=name, create=False)
    if os.name == "posix":
        from multiprocessing import resource_tracker

        resource_tracker.unregister(shm._name, "shared_memory")
    return shm


def _get_frame_executor(max_workers: int) -> ThreadPoolExecutor:
    global _executor, _executor_workers
    workers = max(1, max_workers)
    if _executor is not None and _executor_workers != workers:
        _executor.shutdown(wait=True)
        _executor = None
    if _executor is None:
        _executor = ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="video-yuv",
        )
        _executor_workers = workers
    return _executor


def _prepare_frame(frame: np.ndarray, width: int, height: int):
    channels = frame.shape[2] if frame.ndim == 3 else 1
    pixel_format = {1: "gray", 3: "rgb24", 4: "rgba"}[channels]
    if channels == 1 and frame.ndim == 3:
        frame = frame.reshape(frame.shape[:2])
    source = av.VideoFrame.from_ndarray(
        np.ascontiguousarray(frame), format=pixel_format
    )
    return _frame_state.reformatter.reformat(
        source, width=width, height=height, format="yuv420p", interpolation="BICUBIC"
    )


def _iter_prepared_frames(
    frames_view: np.ndarray,
    width: int,
    height: int,
    executor: ThreadPoolExecutor,
    max_pending_frames: int,
):
    pending: deque = deque()
    limit = max(1, max_pending_frames)
    try:
        for index in range(frames_view.shape[0]):
            pending.append(
                executor.submit(_prepare_frame, frames_view[index], width, height)
            )
            if len(pending) == limit:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
    finally:
        for future in pending:
            future.cancel()
        # Drain already-running tasks so no worker thread reads shm after munmap.
        for future in pending:
            if not future.cancelled():
                with suppress(Exception):
                    future.result()


def _encode_audio(container, audio: np.ndarray, sample_rate: int) -> None:
    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim == 1:
        samples = samples[:, None]
    if not np.all(np.isfinite(samples)):
        raise ValueError("audio samples contain non-finite values")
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
    if sample_rate != output_rate:
        resampler = av.AudioResampler(format="fltp", layout=layout, rate=output_rate)
        audio_frames = [*resampler.resample(frame), *resampler.resample(None)]
    else:
        audio_frames = [frame]
    for audio_frame in audio_frames:
        for packet in stream.encode(audio_frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)


def _encode_audio_from_shm(
    container,
    shm: shared_memory.SharedMemory,
    audio_shape: tuple[int, ...],
    sample_rate: int,
) -> None:
    view = np.ndarray(audio_shape, dtype=np.float32, buffer=shm.buf)
    try:
        _encode_audio(container, view, sample_rate)
    finally:
        del view


def _open_output_container(
    temp_file_path: str,
    *,
    output_width: int,
    output_height: int,
    rate: Fraction,
    preset: str,
    crf: str,
    x264_threads: int,
):
    container = av.open(temp_file_path, mode="w", format="mp4")
    try:
        video_stream = container.add_stream("libx264", rate=rate)
        video_stream.width = output_width
        video_stream.height = output_height
        video_stream.pix_fmt = "yuv420p"
        video_stream.options = {
            "preset": preset,
            "crf": crf,
            "threads": str(x264_threads),
        }
        return container, video_stream
    except Exception:
        with suppress(Exception):
            container.close()
        raise


def _error_payload(exc: Exception) -> dict:
    return {
        "error_type": type(exc).__name__,
        "errno": exc.errno if isinstance(exc, OSError) else None,
        "detail": str(exc),
    }


class _EncodeSession:
    def __init__(
        self,
        *,
        shm: shared_memory.SharedMemory,
        container,
        video_stream,
        save_file_path: str,
        temp_file_path: str,
        frame_shape: tuple[int, ...],
        output_width: int,
        output_height: int,
        time_base: Fraction,
        executor: ThreadPoolExecutor,
        max_pending_frames: int,
    ) -> None:
        self.shm: shared_memory.SharedMemory | None = shm
        self.container = container
        self.video_stream = video_stream
        self.save_file_path = save_file_path
        self.temp_file_path: str | None = temp_file_path
        self.frame_shape = frame_shape
        self.output_width = output_width
        self.output_height = output_height
        self.time_base = time_base
        self.executor = executor
        self.max_pending_frames = max(1, max_pending_frames)
        self.frame_index = 0

    def encode_chunk(self, count: int) -> None:
        if self.shm is None or self.container is None:
            raise RuntimeError("PyAV encode session is not open")
        view = np.ndarray(
            (count, *self.frame_shape), dtype=np.uint8, buffer=self.shm.buf
        )
        try:
            with closing(
                _iter_prepared_frames(
                    view,
                    self.output_width,
                    self.output_height,
                    self.executor,
                    self.max_pending_frames,
                )
            ) as prepared:
                for frame in prepared:
                    frame.pts = self.frame_index
                    frame.time_base = self.time_base
                    self.frame_index += 1
                    for packet in self.video_stream.encode(frame):
                        self.container.mux(packet)
        finally:
            del view

    def finish(self) -> None:
        if self.container is None or self.temp_file_path is None:
            raise RuntimeError("PyAV encode session is not open")
        for packet in self.video_stream.encode():
            self.container.mux(packet)
        container = self.container
        self.container = None
        container.close()
        temp_path = self.temp_file_path
        self.temp_file_path = None
        os.replace(temp_path, self.save_file_path)
        if self.shm is not None:
            shm = self.shm
            self.shm = None
            shm.close()

    def abort(self) -> None:
        if self.container is not None:
            container = self.container
            self.container = None
            with suppress(av.FFmpegError, OSError):
                container.close()
        if self.temp_file_path is not None:
            temp_path = self.temp_file_path
            self.temp_file_path = None
            with suppress(OSError):
                os.unlink(temp_path)
        if self.shm is not None:
            shm = self.shm
            self.shm = None
            with suppress(OSError):
                shm.close()


def _begin_session(msg: dict) -> tuple[_EncodeSession, dict | None]:
    shm = _open_shared_memory(msg["shm_name"])
    temp_file_path = msg["temp_file_path"]
    output_width = int(msg["output_width"])
    output_height = int(msg["output_height"])
    rate = Fraction(msg["fps"])
    preset = msg["x264_preset"]
    crf = msg["crf"]
    x264_threads = int(msg["x264_threads"])
    executor = _get_frame_executor(int(msg["conversion_threads"]))
    max_pending_frames = int(msg["max_pending_frames"])
    audio_shape = msg.get("audio_shape")
    audio_sample_rate = msg.get("audio_sample_rate")
    audio_warning: dict | None = None

    container = None
    try:
        while True:
            container, video_stream = _open_output_container(
                temp_file_path,
                output_width=output_width,
                output_height=output_height,
                rate=rate,
                preset=preset,
                crf=crf,
                x264_threads=x264_threads,
            )
            if audio_shape is not None:
                try:
                    if not audio_sample_rate:
                        raise ValueError("audio output requires a sample rate")
                    # Encode audio first so the muxer can interleave video as it arrives.
                    _encode_audio_from_shm(
                        container, shm, tuple(audio_shape), int(audio_sample_rate)
                    )
                except Exception as exc:
                    audio_warning = _error_payload(exc)
                    with suppress(av.FFmpegError, OSError):
                        container.close()
                    container = None
                    with suppress(OSError):
                        os.unlink(temp_file_path)
                    audio_shape = None
                    continue
            break
    except Exception:
        if container is not None:
            with suppress(av.FFmpegError, OSError):
                container.close()
        with suppress(OSError):
            os.unlink(temp_file_path)
        with suppress(OSError):
            shm.close()
        raise

    session = _EncodeSession(
        shm=shm,
        container=container,
        video_stream=video_stream,
        save_file_path=msg["save_file_path"],
        temp_file_path=temp_file_path,
        frame_shape=tuple(msg["frame_shape"]),
        output_width=output_width,
        output_height=output_height,
        time_base=1 / rate,
        executor=executor,
        max_pending_frames=max_pending_frames,
    )
    return session, audio_warning


def _serve(proto_out) -> None:
    session: _EncodeSession | None = None
    try:
        for raw_line in sys.stdin.buffer:
            if not raw_line:
                break
            response: dict
            try:
                msg = json.loads(raw_line)
                cmd = msg["cmd"]
                if cmd == "begin":
                    if session is not None:
                        session.abort()
                        session = None
                    session, audio_warning = _begin_session(msg)
                    response = {"ok": True}
                    if audio_warning is not None:
                        response["audio_warning"] = audio_warning
                elif cmd == "frames":
                    if session is None:
                        raise RuntimeError("PyAV worker received frames without begin")
                    session.encode_chunk(int(msg["count"]))
                    response = {"ok": True}
                elif cmd == "finish":
                    if session is None:
                        raise RuntimeError("PyAV worker received finish without begin")
                    active = session
                    session = None
                    try:
                        active.finish()
                    except Exception:
                        active.abort()
                        raise
                    response = {"ok": True}
                elif cmd == "abort":
                    if session is not None:
                        session.abort()
                        session = None
                    response = {"ok": True}
                else:
                    raise ValueError(f"unknown PyAV worker command: {cmd!r}")
            except Exception as exc:
                if session is not None:
                    session.abort()
                    session = None
                response = {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    **_error_payload(exc),
                }

            proto_out.write((json.dumps(response) + "\n").encode("utf-8"))
            proto_out.flush()
    finally:
        if session is not None:
            session.abort()
        if _executor is not None:
            _executor.shutdown(wait=True)


def main() -> None:
    _arm_parent_death_signal()
    # Reserve the original stdout pipe for JSON-line IPC and route fd 1 to stderr
    # so C-level library prints can never corrupt the protocol stream.
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    with os.fdopen(proto_fd, "wb", buffering=0) as proto_out:
        _serve(proto_out)


if __name__ == "__main__":
    main()
