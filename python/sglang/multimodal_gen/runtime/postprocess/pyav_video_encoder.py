# SPDX-License-Identifier: Apache-2.0
"""CPU H.264/AAC MP4 encoding in a crash-isolated reusable PyAV subprocess."""

from __future__ import annotations

import atexit
import errno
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
from logging import Logger
from multiprocessing import shared_memory
from typing import Sequence

import numpy as np

from sglang.multimodal_gen import envs as diffusion_envs
from sglang.multimodal_gen.runtime.postprocess.video.ffmpeg import (
    X264_PRESET,
    x264_auto_thread_count,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.utils.process import local_media_subprocess_env
from sglang.srt.utils.process import available_cpu_count

logger = init_logger(__name__)

_MAX_CONVERSION_THREADS = 8
# Authoritative queue limit forwarded to _pyav_worker.py in each `begin` message.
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


class PyAVEncodeError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        category: str,
        err_no: int | None = None,
        detail: str | None = None,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.err_no = err_no
        self.detail = detail


class PyAVTimeoutError(TimeoutError):
    def __init__(
        self,
        message: str,
        *,
        category: str,
        detail: str | None = None,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.err_no: int | None = None
        self.detail = detail


def _parse_error_payload(payload: object) -> tuple[str, int | None, str | None]:
    if isinstance(payload, dict):
        category = str(payload.get("error_type") or "RuntimeError")
        err_no = payload.get("errno")
        detail = payload.get("detail")
        return (
            category,
            err_no
            if isinstance(err_no, int) and not isinstance(err_no, bool)
            else None,
            str(detail) if detail else None,
        )
    return "RuntimeError", None, str(payload) if payload else None


def _format_error_category(category: str, err_no: int | None = None) -> str:
    if err_no is None:
        return category
    return f"{category}, errno={errno.errorcode.get(err_no, str(err_no))}"


def _log_redacted_warning(
    target_logger: Logger,
    prefix: str,
    suffix: str,
    *,
    category: str,
    err_no: int | None = None,
    detail: str | None = None,
) -> None:
    summary = _format_error_category(category, err_no)
    if diffusion_envs.SGLANG_DIFFUSION_CI_DIAGNOSTICS and detail:
        target_logger.warning("%s (%s)%s: %s", prefix, summary, suffix, detail)
    else:
        target_logger.warning("%s (%s)%s", prefix, summary, suffix)


def log_pyav_fallback_warning(target_logger: Logger, exc: Exception) -> None:
    if isinstance(exc, (PyAVEncodeError, PyAVTimeoutError)):
        category = exc.category
        err_no = exc.err_no
        detail = exc.detail
    elif isinstance(exc, OSError):
        category = type(exc).__name__
        err_no = exc.errno
        detail = str(exc)
    else:
        category = type(exc).__name__
        err_no = None
        detail = str(exc)
    _log_redacted_warning(
        target_logger,
        "PyAV video encoding failed",
        "; falling back to ffmpeg",
        category=category,
        err_no=err_no,
        detail=detail,
    )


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
            raise PyAVEncodeError(
                "PyAV worker pipes are closed",
                category="worker pipes closed",
            )
        line = (json.dumps(payload) + "\n").encode("utf-8")
        try:
            self.process.stdin.write(line)
            self.process.stdin.flush()
        except OSError as exc:
            raise self._crash_error(
                "worker write failed",
                f"write failed: {exc}",
                err_no=exc.errno,
            ) from exc

        raw = self._read_line(timeout)
        try:
            response = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise self._crash_error(
                "worker protocol error",
                f"malformed worker response: {raw!r}",
            ) from exc
        if not isinstance(response, dict):
            raise self._crash_error(
                "worker protocol error",
                f"unexpected worker response: {response!r}",
            )
        return response

    def _read_line(self, timeout: float) -> bytes:
        stdout = self.process.stdout
        assert stdout is not None
        if os.name != "posix":
            raw = stdout.readline()
            if not raw:
                raise self._crash_error("worker eof", "unexpected EOF")
            return raw

        fd = stdout.fileno()
        deadline = time.monotonic() + timeout
        buf = bytearray()
        with selectors.DefaultSelector() as selector:
            selector.register(fd, selectors.EVENT_READ)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    raise self._crash_error(
                        "worker timeout",
                        f"timed out after {timeout:.1f}s",
                        timeout=True,
                    )
                chunk = os.read(fd, 4096)
                if not chunk:
                    raise self._crash_error("worker eof", "unexpected EOF")
                buf.extend(chunk)
                newline = buf.find(b"\n")
                if newline != -1:
                    return bytes(buf[: newline + 1])

    def _crash_error(
        self,
        kind: str,
        reason: str,
        *,
        err_no: int | None = None,
        timeout: bool = False,
    ) -> PyAVEncodeError | PyAVTimeoutError:
        if self.process.poll() is None:
            with suppress(subprocess.TimeoutExpired):
                self.process.wait(timeout=0.2)
        self._stderr_thread.join(timeout=0.2)
        rc = self.process.returncode
        category = f"{kind}, returncode={rc}"
        detail = f"PyAV worker {reason} (returncode={rc})"
        stderr = "\n".join(self._stderr_lines.copy())
        if stderr:
            detail = f"{detail}: {stderr}"
        if timeout:
            return PyAVTimeoutError(detail, category=category, detail=detail)
        return PyAVEncodeError(detail, category=category, err_no=err_no, detail=detail)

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


def is_pyav_available() -> bool:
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


def _create_shared_memory(size: int) -> shared_memory.SharedMemory:
    shm = shared_memory.SharedMemory(create=True, size=size)
    try:
        if sys.platform == "linux":
            # SharedMemory only ftruncates; reserve tmpfs pages up front so
            # /dev/shm exhaustion raises OSError (ENOSPC) instead of SIGBUS.
            os.posix_fallocate(shm._fd, 0, shm.size)
    except BaseException:
        with suppress(OSError):
            shm.close()
        with suppress(FileNotFoundError, OSError):
            shm.unlink()
        raise
    return shm


def _send_checked(worker: _PyAVWorker, payload: dict, *, timeout: float) -> dict:
    try:
        response = worker.request(payload, timeout=timeout)
    except Exception:
        _reset_worker(force=True)
        raise
    if not response.get("ok"):
        category, err_no, detail = _parse_error_payload(response.get("error"))
        formatted = f"{category}: {detail}" if detail else category
        raise PyAVEncodeError(
            f"PyAV video encoding failed: {formatted}",
            category=category,
            err_no=err_no,
            detail=detail,
        )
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
            audio_warning = begin_resp.get("audio_warning")
            if audio_warning is not None:
                category, err_no, detail = _parse_error_payload(audio_warning)
                _log_redacted_warning(
                    logger,
                    "Failed to encode MP4 audio, saving silent video",
                    "",
                    category=category,
                    err_no=err_no,
                    detail=detail,
                )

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
    if not is_pyav_available():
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
    if frame_bytes > _MAX_SHM_FRAMES_BYTES:
        raise OSError(
            errno.ENOSPC,
            f"single video frame ({frame_bytes} bytes) exceeds PyAV "
            f"shared-memory limit ({_MAX_SHM_FRAMES_BYTES} bytes)",
        )
    chunk_frames = min(len(arrays), _MAX_SHM_FRAMES_BYTES // frame_bytes)
    audio_bytes = audio_arr.nbytes if audio_arr is not None else 0
    shm_size = max(chunk_frames * frame_bytes, audio_bytes)

    save_abs = os.path.abspath(save_file_path)
    parent_dir, filename = os.path.split(save_abs)
    temp_file_path = os.path.join(
        parent_dir,
        f".{filename}.pyav.{os.getpid()}.{uuid.uuid4().hex}.tmp.mp4",
    )

    shm = _create_shared_memory(shm_size)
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
                "max_pending_frames": _MAX_PENDING_FRAMES,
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
