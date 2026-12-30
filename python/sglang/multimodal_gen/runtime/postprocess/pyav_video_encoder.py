# SPDX-License-Identifier: Apache-2.0
"""CPU H.264/AAC MP4 encoding in a crash-isolated reusable PyAV subprocess."""

from __future__ import annotations

import atexit
import importlib.util
import json
import os
import selectors
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from contextlib import suppress
from multiprocessing import shared_memory
from typing import Sequence

import numpy as np

from sglang.multimodal_gen.runtime.postprocess.video.ffmpeg import (
    X264_PRESET,
    x264_auto_thread_count,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.utils.process import local_media_subprocess_env
from sglang.srt.utils.process import available_cpu_count

logger = init_logger(__name__)

_MAX_CONVERSION_THREADS = 8
_MAX_PENDING_FRAMES = 16
# Bound shared-memory staging per chunk so long high-res clips stay within
# default 64 MiB container /dev/shm mounts without duplicating the full clip.
_MAX_SHM_FRAMES_BYTES = 48 * 1024 * 1024
_ENCODE_TIMEOUT_SECONDS = 120.0
_STDERR_TAIL_LINES = 64
_WORKER_SCRIPT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "_pyav_worker.py"
)

_worker_lock = threading.Lock()
_worker: _PyAVWorker | None = None


class _PyAVWorker:
    def __init__(self) -> None:
        self.process = subprocess.Popen(
            [sys.executable, _WORKER_SCRIPT],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=local_media_subprocess_env(),
        )
        self._stderr_lines: deque[str] = deque(maxlen=_STDERR_TAIL_LINES)
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr,
            name="pyav-worker-stderr",
            daemon=True,
        )
        self._stderr_thread.start()

    def _drain_stderr(self) -> None:
        stderr = self.process.stderr
        if stderr is None:
            return
        try:
            for raw_line in stderr:
                self._stderr_lines.append(
                    raw_line.decode("utf-8", errors="replace").rstrip()
                )
        except (OSError, ValueError):
            pass

    def is_alive(self) -> bool:
        return self.process.poll() is None

    def request(self, payload: dict, *, timeout: float) -> dict:
        if self.process.stdin is None or self.process.stdout is None:
            raise RuntimeError("PyAV worker pipes are closed")
        line = (json.dumps(payload) + "\n").encode("utf-8")
        try:
            self.process.stdin.write(line)
            self.process.stdin.flush()
        except OSError as exc:
            raise RuntimeError(self._crash_message(f"write failed: {exc}")) from exc

        raw = self._read_line(timeout)
        try:
            response = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                self._crash_message(f"malformed worker response: {raw!r}")
            ) from exc
        if not isinstance(response, dict):
            raise RuntimeError(
                self._crash_message(f"unexpected worker response: {response!r}")
            )
        return response

    def _read_line(self, timeout: float) -> bytes:
        stdout = self.process.stdout
        assert stdout is not None
        if os.name != "posix":
            raw = stdout.readline()
            if not raw:
                raise RuntimeError(self._crash_message("unexpected EOF"))
            return raw

        fd = stdout.fileno()
        deadline = time.monotonic() + timeout
        buf = bytearray()
        with selectors.DefaultSelector() as selector:
            selector.register(fd, selectors.EVENT_READ)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    raise TimeoutError(
                        self._crash_message(f"timed out after {timeout:.1f}s")
                    )
                chunk = os.read(fd, 4096)
                if not chunk:
                    raise RuntimeError(self._crash_message("unexpected EOF"))
                buf.extend(chunk)
                newline = buf.find(b"\n")
                if newline != -1:
                    return bytes(buf[: newline + 1])

    def _crash_message(self, reason: str) -> str:
        if self.process.poll() is None:
            with suppress(subprocess.TimeoutExpired):
                self.process.wait(timeout=0.2)
        self._stderr_thread.join(timeout=0.2)
        detail = f"PyAV worker {reason} (returncode={self.process.returncode})"
        stderr = "\n".join(self._stderr_lines)
        if stderr:
            detail = f"{detail}: {stderr}"
        return detail

    def close(self, *, force: bool = False) -> None:
        if self.process.stdin is not None:
            with suppress(OSError):
                self.process.stdin.close()
        if force and self.process.poll() is None:
            with suppress(OSError):
                self.process.kill()
        elif self.process.poll() is None:
            try:
                self.process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                with suppress(OSError):
                    self.process.terminate()
                try:
                    self.process.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    with suppress(OSError):
                        self.process.kill()
        with suppress(OSError, subprocess.TimeoutExpired):
            self.process.wait(timeout=2.0)
        for stream in (self.process.stdout, self.process.stderr):
            if stream is not None:
                with suppress(OSError):
                    stream.close()
        self._stderr_thread.join(timeout=0.5)


def _get_worker() -> _PyAVWorker:
    global _worker
    if _worker is None or not _worker.is_alive():
        if _worker is not None:
            _worker.close(force=True)
        _worker = _PyAVWorker()
    return _worker


def _reset_worker(*, force: bool = True) -> None:
    global _worker
    worker = _worker
    _worker = None
    if worker is not None:
        worker.close(force=force)


def _shutdown_worker() -> None:
    with _worker_lock:
        _reset_worker(force=False)


def _reset_after_fork() -> None:
    global _worker, _worker_lock
    _worker = None
    _worker_lock = threading.Lock()


atexit.register(_shutdown_worker)
if os.name == "posix":
    os.register_at_fork(after_in_child=_reset_after_fork)


def _pyav_available() -> bool:
    return importlib.util.find_spec("av") is not None


def _validate_frames(frames: Sequence) -> tuple[list[np.ndarray], tuple[int, ...]]:
    arrays = [np.asarray(frame) for frame in frames]
    if not arrays:
        raise ValueError("video output requires at least one frame")
    first = arrays[0]
    if first.ndim not in (2, 3) or first.dtype != np.uint8 or first.size == 0:
        raise ValueError("video frames must have matching shapes and uint8 dtype")
    channels = first.shape[2] if first.ndim == 3 else 1
    if channels not in (1, 3, 4):
        raise ValueError(f"unsupported video channel count: {channels}")
    for arr in arrays[1:]:
        if arr.shape != first.shape or arr.dtype != np.uint8:
            raise ValueError("video frames must have matching shapes and uint8 dtype")
    return arrays, first.shape


def _prepare_audio(
    audio: np.ndarray | None,
    audio_sample_rate: int | None,
) -> tuple[np.ndarray | None, int | None]:
    if audio is None:
        return None, None
    samples = np.asarray(audio, dtype=np.float32)
    if samples.size == 0:
        return None, None
    if not audio_sample_rate or audio_sample_rate <= 0:
        logger.warning(
            "Failed to encode MP4 audio, saving silent video: "
            "audio output requires a sample rate"
        )
        return None, None
    if samples.ndim not in (1, 2):
        logger.warning(
            "Failed to encode MP4 audio, saving silent video: "
            "unsupported audio shape %s",
            samples.shape,
        )
        return None, None
    return samples, int(audio_sample_rate)


def _copy_audio_to_shm(shm: shared_memory.SharedMemory, audio: np.ndarray) -> None:
    view = np.ndarray(audio.shape, dtype=np.float32, buffer=shm.buf)
    try:
        np.copyto(view, audio)
    finally:
        del view


def _copy_frames_to_shm(
    shm: shared_memory.SharedMemory,
    frames: list[np.ndarray],
    start: int,
    count: int,
    frame_shape: tuple[int, ...],
) -> None:
    view = np.ndarray((count, *frame_shape), dtype=np.uint8, buffer=shm.buf)
    try:
        for offset in range(count):
            np.copyto(view[offset], frames[start + offset])
    finally:
        del view


def _send_checked(worker: _PyAVWorker, payload: dict, *, timeout: float) -> dict:
    try:
        response = worker.request(payload, timeout=timeout)
    except Exception:
        _reset_worker(force=True)
        raise
    if not response.get("ok"):
        error = response.get("error", "unknown worker error")
        raise RuntimeError(f"PyAV video encoding failed: {error}")
    return response


def _encode_via_worker(
    *,
    shm: shared_memory.SharedMemory,
    arrays: list[np.ndarray],
    frame_shape: tuple[int, ...],
    chunk_frames: int,
    audio_arr: np.ndarray | None,
    begin_payload: dict,
) -> None:
    with _worker_lock:
        worker = _get_worker()
        session_open = False
        try:
            if audio_arr is not None:
                _copy_audio_to_shm(shm, audio_arr)
            begin_resp = _send_checked(
                worker,
                begin_payload,
                timeout=_ENCODE_TIMEOUT_SECONDS,
            )
            session_open = True
            warning = begin_resp.get("warning")
            if warning:
                logger.warning("%s", warning)

            for start in range(0, len(arrays), chunk_frames):
                count = min(chunk_frames, len(arrays) - start)
                _copy_frames_to_shm(shm, arrays, start, count, frame_shape)
                chunk_timeout = max(_ENCODE_TIMEOUT_SECONDS, count * 2.0)
                _send_checked(
                    worker,
                    {"cmd": "frames", "count": count},
                    timeout=chunk_timeout,
                )

            _send_checked(
                worker,
                {"cmd": "finish"},
                timeout=_ENCODE_TIMEOUT_SECONDS,
            )
            session_open = False
        except BaseException:
            if session_open and _worker is worker and worker.is_alive():
                # Ensure the child releases its shm mapping before we unlink it.
                try:
                    worker.request({"cmd": "abort"}, timeout=5.0)
                except Exception:
                    _reset_worker(force=True)
            raise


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
    """Encode uint8 frames and optional sample-major audio into an MP4 via an isolated PyAV subprocess.

    Frames and audio move through bounded shared memory while a reusable child
    process runs parallel frame conversion and libx264/AAC encoding, keeping
    C-extension state out of the GPU worker process.
    """
    if not _pyav_available():
        raise ImportError("PyAV video encoding requires the av package")
    if not 1 <= quality <= 10:
        raise ValueError("video quality must be between 1 and 10")
    if fps <= 0:
        raise ValueError("video fps must be positive")

    arrays, frame_shape = _validate_frames(frames)
    height, width = frame_shape[:2]
    macro_block_size = 16
    output_width = (width + macro_block_size - 1) // macro_block_size * macro_block_size
    output_height = (
        (height + macro_block_size - 1) // macro_block_size * macro_block_size
    )

    audio_arr, selected_sr = _prepare_audio(audio, audio_sample_rate)
    frame_bytes = arrays[0].nbytes
    chunk_frames = min(len(arrays), max(1, _MAX_SHM_FRAMES_BYTES // frame_bytes))
    audio_bytes = audio_arr.nbytes if audio_arr is not None else 0
    shm_size = max(chunk_frames * frame_bytes, audio_bytes)

    save_abs = os.path.abspath(save_file_path)
    parent_dir, filename = os.path.split(save_abs)
    temp_file_path = os.path.join(
        parent_dir,
        f".{filename}.pyav.{os.getpid()}.{uuid.uuid4().hex}.tmp.mp4",
    )

    shm = shared_memory.SharedMemory(create=True, size=shm_size)
    try:
        _encode_via_worker(
            shm=shm,
            arrays=arrays,
            frame_shape=frame_shape,
            chunk_frames=chunk_frames,
            audio_arr=audio_arr,
            begin_payload={
                "cmd": "begin",
                "shm_name": shm.name,
                "save_file_path": save_abs,
                "temp_file_path": temp_file_path,
                "frame_shape": list(frame_shape),
                "output_width": output_width,
                "output_height": output_height,
                "fps": str(fps),
                "crf": str(int((1 - quality / 10.0) * 51)),
                "x264_preset": x264_preset or X264_PRESET,
                "x264_threads": x264_auto_thread_count(output_height),
                "conversion_threads": min(
                    _MAX_CONVERSION_THREADS, available_cpu_count()
                ),
                "audio_shape": (
                    list(audio_arr.shape) if audio_arr is not None else None
                ),
                "audio_sample_rate": selected_sr,
            },
        )
    finally:
        with suppress(OSError):
            shm.close()
        with suppress(FileNotFoundError, OSError):
            shm.unlink()
        with suppress(FileNotFoundError, OSError):
            os.unlink(temp_file_path)
