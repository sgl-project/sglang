# SPDX-License-Identifier: Apache-2.0
"""Encode video frames, including direct CUDA output and optional audio muxing."""

# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

import atexit
import math

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    fcntl = None  # type: ignore[assignment]
import mmap
import os
import queue
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch

try:
    import scipy.io.wavfile as scipy_wavfile
except ImportError:  # pragma: no cover
    scipy_wavfile = None

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.observability.profiler import maybe_record_function
from sglang.multimodal_gen.runtime.postprocess.video import ffmpeg as x264
from sglang.multimodal_gen.runtime.utils.logging_utils import (
    init_logger,
)
from sglang.multimodal_gen.runtime.utils.process import local_media_subprocess_env

logger = init_logger(__name__)

_MAX_CACHED_CUDA_VIDEO_BUFFER_BYTES = 1024 * 1024 * 1024
_MAX_CUDA_VIDEO_CONVERSION_CHUNK_BYTES = 128 * 1024 * 1024
_MAX_PARALLEL_CUDA_VIDEO_SAVES = 2
# 1 MiB (Linux unprivileged fs.pipe-max-size default) avoids 64 KiB pipe wakeups
# between the writer thread and ffmpeg's rawvideo demuxer.
_FFMPEG_STDIN_PIPE_BYTES = 1024 * 1024
_cuda_video_buffer_cache_lock = threading.Lock()
_cached_cuda_video_buffer: "_CudaMemfdVideoBuffer | None" = None


class _CudaMemfdVideoBuffer:
    """CUDA-registered memfd mapping that stages raw frames for ffmpeg."""

    def __init__(self, shape: tuple[int, ...]):
        self.shape = shape
        self.nbytes = int(np.prod(shape, dtype=np.int64))
        self.fd = -1
        self.mapping: mmap.mmap | None = None
        self.array: np.ndarray | None = None
        self.tensor: torch.Tensor | None = None
        self._registered = False

        try:
            self.fd = os.memfd_create(
                "sglang-video-frames",
                flags=getattr(os, "MFD_CLOEXEC", 0),
            )
            os.ftruncate(self.fd, self.nbytes)
            self.mapping = mmap.mmap(
                self.fd,
                self.nbytes,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )
            self.array = np.ndarray(shape, dtype=np.uint8, buffer=self.mapping)
            error = torch.cuda.cudart().cudaHostRegister(
                self.array.ctypes.data,
                self.nbytes,
                0,
            )
            if error != 0:
                raise RuntimeError(f"cudaHostRegister failed: {error}")
            self._registered = True
            self.tensor = torch.from_numpy(self.array)
            if not self.tensor.is_pinned():
                raise RuntimeError("CUDA-registered memfd is not pinned")
        except Exception:
            self.close()
            raise

    def view(self, shape: tuple[int, ...]) -> tuple[np.ndarray, torch.Tensor]:
        """The first bytes as ``shape``, an array and a pinned tensor."""
        nbytes = int(np.prod(shape, dtype=np.int64))
        return (
            self.array.reshape(-1)[:nbytes].reshape(shape),
            self.tensor.view(-1)[:nbytes].view(shape),
        )

    def close(self) -> None:
        if self._registered and self.array is not None:
            try:
                torch.cuda.cudart().cudaHostUnregister(self.array.ctypes.data)
            except Exception:
                pass
            self._registered = False
        self.tensor = None
        self.array = None
        if self.mapping is not None:
            self.mapping.close()
            self.mapping = None
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1


@contextmanager
def _acquire_cuda_video_buffer(shape: tuple[int, ...]):
    """A staging buffer as ``(array, pinned tensor)`` views of ``shape``. The
    cached one serves every request it is large enough for: registering a new
    one with CUDA costs ~20 ms on B300 at each change of frame size."""
    global _cached_cuda_video_buffer

    buffer = None
    stale_buffer = None
    with _cuda_video_buffer_cache_lock:
        if _cached_cuda_video_buffer is not None:
            if _cached_cuda_video_buffer.nbytes >= np.prod(shape, dtype=np.int64):
                buffer = _cached_cuda_video_buffer
            else:
                stale_buffer = _cached_cuda_video_buffer
            _cached_cuda_video_buffer = None

    if stale_buffer is not None:
        stale_buffer.close()

    if buffer is None:
        buffer = _CudaMemfdVideoBuffer(shape)

    try:
        yield buffer.view(shape)
    finally:
        with _cuda_video_buffer_cache_lock:
            if (
                buffer.nbytes <= _MAX_CACHED_CUDA_VIDEO_BUFFER_BYTES
                and _cached_cuda_video_buffer is None
            ):
                _cached_cuda_video_buffer = buffer
                buffer = None
        if buffer is not None:
            buffer.close()


def _close_cached_cuda_video_buffer() -> None:
    global _cached_cuda_video_buffer

    with _cuda_video_buffer_cache_lock:
        buffer = _cached_cuda_video_buffer
        _cached_cuda_video_buffer = None
    if buffer is not None:
        buffer.close()


atexit.register(_close_cached_cuda_video_buffer)


def _normalize_audio_to_numpy(audio: Any) -> np.ndarray | None:
    """Convert audio (torch / numpy) into a float32 numpy array in [-1, 1], best-effort."""
    if audio is None:
        return None
    if isinstance(audio, torch.Tensor):
        audio_np = audio.detach().float().clamp(-1.0, 1.0).cpu().numpy()
    elif isinstance(audio, np.ndarray):
        audio_np = audio.astype(np.float32, copy=False)
        audio_np = np.clip(audio_np, -1.0, 1.0)
    else:
        return None

    # 1. Squeeze leading singleton dimensions (Batch, etc.)
    while audio_np.ndim > 1 and audio_np.shape[0] == 1:
        audio_np = audio_np.squeeze(0)

    # 2. Handle (C, L) -> (L, C)
    if audio_np.ndim == 2 and audio_np.shape[0] < audio_np.shape[1]:
        audio_np = audio_np.transpose(1, 0)

    return audio_np


def _pick_audio_sample_rate(
    *,
    audio_np: np.ndarray,
    audio_sample_rate: Optional[int],
    fps: int,
    num_frames: int,
) -> int:
    """Pick a plausible sample rate, falling back to inferring from video duration."""
    selected_sr = int(audio_sample_rate) if audio_sample_rate is not None else None
    if selected_sr is None or not (8000 <= selected_sr <= 192000):
        selected_sr = 24000
        try:
            duration_s = float(num_frames) / float(fps) if fps else 0.0
            if duration_s > 0:
                audio_len = (
                    int(audio_np.shape[0])
                    if audio_np.ndim == 2
                    else int(audio_np.shape[-1])
                )
                inferred_sr = int(round(float(audio_len) / duration_s))
                if 8000 <= inferred_sr <= 192000:
                    selected_sr = inferred_sr
        except Exception:
            pass
    return selected_sr


def _conversion_chunk_frames(
    num_frames: int, height: int, width: int, element_size: int
) -> int:
    temporary_bytes_per_frame = 3 * height * width * (element_size + 2)
    return min(
        num_frames,
        max(1, _MAX_CUDA_VIDEO_CONVERSION_CHUNK_BYTES // temporary_bytes_per_frame),
    )


def _cuda_video_conversion_chunk_frames(video: torch.Tensor) -> int:
    _, num_frames, height, width = video.shape
    return _conversion_chunk_frames(num_frames, height, width, video.element_size())


# BT.601 limited range, as in ffmpeg's rgb24 -> yuv420p conversion:
# (offset, (R, G, B weights)) for Y, U and V.
_BT601_LIMITED_YUV = (
    (16.0, (0.256788, 0.504129, 0.097906)),
    (128.0, (-0.148223, -0.290993, 0.439216)),
    (128.0, (0.439216, -0.367788, -0.071427)),
)


def _rgb24_to_yuv420p(rgb: torch.Tensor) -> torch.Tensor:
    """[3, t, H, W] uint8 RGB -> [t, H * W * 3 // 2] uint8 yuv420p frames, each
    chroma sample from its 2x2 block's mean color."""
    num_frames, height, width = rgb.shape[1:]
    out = torch.empty(
        (num_frames, height * width * 3 // 2), dtype=torch.uint8, device=rgb.device
    )
    start = 0
    for index, (offset, (red, green, blue)) in enumerate(_BT601_LIMITED_YUV):
        # one float32 plane at a time keeps within _conversion_chunk_frames' budget
        plane = rgb[0].float().mul_(red)
        plane = plane.add_(rgb[1], alpha=green).add_(rgb[2], alpha=blue)
        if index:
            plane = torch.nn.functional.avg_pool2d(plane, 2)
        plane = plane.add_(offset).round_().clamp_(0, 255).view(num_frames, -1)
        out[:, start : start + plane.shape[1]] = plane
        start += plane.shape[1]
    return out


def _enlarge_ffmpeg_stdin_pipe(pipe: Any) -> None:
    """Enlarge ffmpeg stdin pipe to 1 MiB on Linux to reduce pipe wakeups."""
    if pipe is None or fcntl is None:
        return
    setpipe_sz = getattr(fcntl, "F_SETPIPE_SZ", None)
    if setpipe_sz is None:
        return
    try:
        fcntl.fcntl(pipe.fileno(), setpipe_sz, _FFMPEG_STDIN_PIPE_BYTES)
    except OSError as error:
        # A lowered fs.pipe-max-size or exhausted per-user pipe quota keeps
        # the default pipe size (same bytes, only slower).
        logger.warning_once(
            "Could not enlarge ffmpeg's stdin pipe (%s); encoding is slower",
            error,
        )


def _write_all(fd: int, data: memoryview) -> None:
    while data:
        data = data[os.write(fd, data) :]


def _remove_quietly(path: Optional[str]) -> None:
    if path:
        try:
            os.remove(path)
        except OSError:
            pass


class CudaVideoEncoder:
    """Encode [3, T, H, W] CUDA frames in [0, 1] to an MP4 as they arrive.

    ``write`` only queues the uint8 conversion on the current stream; a writer
    thread stages each chunk in registered host memory and pipes it to ffmpeg,
    so a caller that produces frames in pieces keeps its own GPU work going.
    """

    @classmethod
    def can_open(
        cls,
        save_file_path: str,
        *,
        device: torch.device,
        output_compression: Optional[int] = None,
    ) -> bool:
        """Whether this output target is eligible for CUDA video encoding."""
        if "memfd_create" not in vars(os) or device.type != "cuda":
            return False
        if os.path.splitext(save_file_path)[1].lower() != ".mp4":
            return False
        quality = output_compression / 10 if output_compression is not None else 5
        return 1 <= quality <= 10

    @classmethod
    def open(
        cls,
        save_file_path: str,
        *,
        device: torch.device,
        height: int,
        width: int,
        fps: int,
        num_frames: int,
        element_size: int = 4,
        audio: Any = None,
        audio_sample_rate: Optional[int] = None,
        output_compression: Optional[int] = None,
        x264_preset: Optional[str] = None,
        max_queued_frames: int = 0,
    ) -> "CudaVideoEncoder | None":
        """Start ffmpeg, or return None when this output cannot use the path.

        ``audio`` may be a zero-argument callable, for audio still being decoded
        elsewhere: the writer thread then calls it and starts ffmpeg once it
        returns, and the frames written until then wait in the queue.
        """
        if not cls.can_open(
            save_file_path,
            device=device,
            output_compression=output_compression,
        ):
            return None
        quality = output_compression / 10 if output_compression is not None else 5
        crf = int((1 - quality / 10.0) * 51)
        deferred_audio = audio if callable(audio) else None
        audio_np = None if deferred_audio else _normalize_audio_to_numpy(audio)
        if (deferred_audio or audio_np is not None) and scipy_wavfile is None:
            return None
        # odd sizes stay rgb24: yuv420p rounds its chroma planes up
        yuv420p = (
            not envs.SGLANG_DIFFUSION_DISABLE_GPU_YUV420P
            and height % 2 == 0
            and width % 2 == 0
        )

        def write_wav(audio_np: np.ndarray) -> None:
            selected_sr = _pick_audio_sample_rate(
                audio_np=audio_np,
                audio_sample_rate=audio_sample_rate,
                fps=fps,
                num_frames=num_frames,
            )
            scipy_wavfile.write(wav_path, selected_sr, audio_np)

        wav_path = None
        try:
            if deferred_audio or audio_np is not None:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                    wav_path = f.name
            if audio_np is not None:
                write_wav(audio_np)
            command = x264.cuda_video_ffmpeg_command(
                save_file_path,
                width=width,
                height=height,
                fps=fps,
                crf=crf,
                x264_preset=x264_preset,
                wav_path=wav_path,
                input_pix_fmt="yuv420p" if yuv420p else "rgb24",
            )
            chunk_frames = _conversion_chunk_frames(
                max(1, num_frames), height, width, element_size
            )
            return cls(
                command,
                save_file_path,
                device=device,
                height=height,
                width=width,
                chunk_frames=chunk_frames,
                queued_chunks=max(1, -(-max_queued_frames // chunk_frames)),
                wav_path=wav_path,
                yuv420p=yuv420p,
                write_audio=(
                    (lambda: write_wav(_normalize_audio_to_numpy(deferred_audio())))
                    if deferred_audio
                    else None
                ),
            )
        except BaseException:
            _remove_quietly(wav_path)
            raise

    def __init__(
        self,
        command: list[str],
        save_file_path: str,
        *,
        device: torch.device,
        height: int,
        width: int,
        chunk_frames: int,
        queued_chunks: int,
        wav_path: Optional[str],
        write_audio: Optional[Callable[[], None]] = None,
        yuv420p: bool = False,
    ):
        self.save_file_path = save_file_path
        self._command = command
        self._device = device
        self._height = height
        self._width = width
        self._yuv420p = yuv420p
        # one frame as ffmpeg reads it from the pipe
        self._frame_shape = (
            (height * width * 3 // 2,) if yuv420p else (height, width, 3)
        )
        self._chunk_frames = chunk_frames
        self._wav_path = wav_path
        self._frames_queued = 0
        self._error: BaseException | None = None
        self._finished = False
        self._queue: queue.Queue = queue.Queue(maxsize=queued_chunks)
        self._stderr = tempfile.TemporaryFile()
        self._process: Optional[subprocess.Popen] = None
        # writes the WAV of deferred audio; the writer thread then starts ffmpeg
        self._write_audio = write_audio
        if write_audio is None:
            try:
                self._start_ffmpeg()
            except BaseException:
                self._stderr.close()
                raise
        self._thread = threading.Thread(
            target=self._pipe_frames, name="sglang-video-encoder", daemon=True
        )
        self._thread.start()

    def _start_ffmpeg(self) -> None:
        self._process = subprocess.Popen(
            self._command,
            env=local_media_subprocess_env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=self._stderr,
        )
        _enlarge_ffmpeg_stdin_pipe(self._process.stdin)

    def write(self, frames: torch.Tensor) -> None:
        """Queue [3, t, H, W] frames; raise once the encoder has failed."""
        if self._finished:
            raise RuntimeError("video encoder is closed")
        if frames.dim() == 3:
            frames = frames.unsqueeze(1)
        if (
            frames.device != self._device
            or int(frames.shape[0]) != 3
            or tuple(frames.shape[2:]) != (self._height, self._width)
        ):
            raise ValueError(
                f"expected [3, t, {self._height}, {self._width}] frames on "
                f"{self._device}, got {tuple(frames.shape)} on {frames.device}"
            )
        stream = torch.cuda.current_stream(frames.device)
        num_frames = int(frames.shape[1])
        for start in range(0, num_frames, self._chunk_frames):
            end = min(start + self._chunk_frames, num_frames)
            first = self._frames_queued
            with maybe_record_function(
                f"VIDEO_CHUNK frames {first}-{first + end - start} convert"
            ):
                chunk = (frames[:, start:end] * 255).clamp_(0, 255).to(torch.uint8)
                if self._yuv420p:
                    chunk = _rgb24_to_yuv420p(chunk)
                else:
                    chunk = chunk.permute(1, 2, 3, 0).contiguous()
                ready = torch.cuda.Event()
                ready.record(stream)
            self._put((chunk, ready))
            self._frames_queued += end - start

    def close(self) -> None:
        """Finish the MP4; on failure clean up as ``abort`` does and raise."""
        if self._finished:
            return
        try:
            with maybe_record_function("FFMPEG_FLUSH stdin_close+wait"):
                self._stop_thread()
                if self._error is not None:
                    if self._process is not None and self._process.poll():
                        raise self._ffmpeg_error() from self._error
                    raise RuntimeError("video encoder failed") from self._error
                self._process.stdin.close()
                if self._process.wait():
                    raise self._ffmpeg_error()
        except BaseException:
            self.abort()
            raise
        self._finished = True
        self._release()

    def abort(self) -> None:
        """Stop ffmpeg and remove the partial file."""
        if self._finished:
            return
        self._finished = True
        if self._process is not None and self._process.poll() is None:
            self._process.kill()
        self._stop_thread()
        if self._process is not None:
            # the writer thread may have started a deferred ffmpeg after the kill above
            if self._process.poll() is None:
                self._process.kill()
            try:
                self._process.stdin.close()
            except OSError:
                pass
            self._process.wait()
        self._release()
        _remove_quietly(self.save_file_path)

    def _ffmpeg_error(self) -> subprocess.CalledProcessError:
        self._stderr.seek(0)
        return subprocess.CalledProcessError(
            self._process.returncode, self._command, stderr=self._stderr.read()
        )

    def _put(self, item) -> None:
        # never blocks for good: after a failure the writer keeps draining
        if self._error is not None:
            raise RuntimeError("video encoder failed") from self._error
        if self._finished:
            raise RuntimeError("video encoder is closed")
        self._queue.put(item)

    def _stop_thread(self) -> None:
        self._queue.put(None)
        self._thread.join()

    def _pipe_frames(self) -> None:
        frame_bytes = math.prod(self._frame_shape)
        try:
            if self._write_audio is not None:
                self._write_audio()
                if self._finished:
                    raise RuntimeError("video encoder aborted before ffmpeg started")
                self._start_ffmpeg()
            stdin = self._process.stdin
            if stdin is None:
                raise RuntimeError("ffmpeg stdin pipe was not created")
            with (
                torch.cuda.device(self._device),
                _acquire_cuda_video_buffer(
                    (self._chunk_frames, *self._frame_shape)
                ) as (array, frames),
                memoryview(array).cast("B") as staged,
            ):
                copy_stream = torch.cuda.Stream()
                # A blocking event lets this thread sleep until the producer
                # reaches the recorded point.
                copied = torch.cuda.Event(blocking=True)
                while (item := self._queue.get()) is not None:
                    chunk, ready = item
                    del item
                    count = int(chunk.shape[0])
                    copy_stream.wait_event(ready)
                    with torch.cuda.stream(copy_stream):
                        frames[:count].copy_(chunk, non_blocking=True)
                    copied.record(copy_stream)
                    copied.synchronize()
                    # the copy is done, so the allocator may hand this block out again
                    del chunk, ready
                    # write() copies into the pipe; sendfile would only lend it these
                    # pages, and the next chunk overwrites them before ffmpeg reads
                    _write_all(stdin.fileno(), staged[: count * frame_bytes])
        except BaseException as exc:
            self._error = exc
            while self._queue.get() is not None:
                pass

    def _release(self) -> None:
        self._stderr.close()
        _remove_quietly(self._wav_path)
        self._wav_path = None


def _try_save_cuda_video_direct(
    *,
    save_file_path: str,
    sample: Any,
    fps: int,
    audio_sample_rate: Optional[int],
    output_compression: Optional[int],
    x264_preset: Optional[str] = None,
) -> bool:
    """Save CUDA frames, or CPU tensor frames with NVENC enabled."""
    video, audio = _split_sample_audio(sample)
    use_nvenc = envs.SGLANG_USE_NVENC
    if not (
        isinstance(video, torch.Tensor)
        and video.dim() in (3, 4)
        and video.shape[0] == 3
        and (
            video.device.type == "cuda"
            or (use_nvenc and video.device.type == "cpu" and torch.cuda.is_available())
        )
    ):
        return False
    if video.dim() == 3:
        video = video.unsqueeze(1)
    _, num_frames, height, width = video.shape
    device = (
        video.device
        if video.device.type == "cuda"
        else torch.device("cuda", torch.cuda.current_device())
    )
    encoder = None
    using_nvenc = False
    try:
        encoder_kwargs = dict(
            device=device,
            height=height,
            width=width,
            fps=fps,
            num_frames=num_frames,
            element_size=video.element_size(),
            audio_sample_rate=audio_sample_rate,
            output_compression=output_compression,
            x264_preset=x264_preset,
        )
        if use_nvenc:
            from sglang.multimodal_gen.runtime.postprocess.video.nvenc import (
                NvencVideoEncoder,
            )

            encoder = NvencVideoEncoder.try_open(
                save_file_path, audio=None, **encoder_kwargs
            )
            using_nvenc = encoder is not None
        if encoder is None:
            if video.device.type != "cuda":
                return False
            encoder = CudaVideoEncoder.open(
                save_file_path, audio=audio, **encoder_kwargs
            )
            if encoder is None:
                return False
        if using_nvenc and video.device.type == "cpu":
            chunk_frames = min(
                4,
                _conversion_chunk_frames(
                    num_frames, height, width, video.element_size()
                ),
            )
            for chunk in video.split(chunk_frames, dim=1):
                encoder.write(chunk.to(device))
        else:
            encoder.write(video)
        encoder.close()
        if using_nvenc and audio is not None:
            _maybe_mux_audio_into_mp4(
                save_file_path=save_file_path,
                audio=audio,
                frames=range(num_frames),
                fps=fps,
                audio_sample_rate=audio_sample_rate,
            )
        return True
    except Exception:
        if encoder is not None:
            encoder.abort()
        logger.warning_once(
            "%s video save failed; falling back to CPU ffmpeg encoding. "
            "Enable debug logging for exception details.",
            "NVENC" if using_nvenc else "Direct CUDA",
        )
        logger.debug("Direct video save failure", exc_info=True)
        return False


def _try_save_cuda_videos_direct(
    samples: Sequence[Any],
    save_file_paths: Sequence[str],
    *,
    fps: int,
    audio_sample_rate: Optional[int],
    output_compression: Optional[int],
    x264_preset: Optional[str] = None,
) -> list[bool] | None:
    """Save independent CUDA videos concurrently when memory permits."""
    if (
        envs.SGLANG_USE_NVENC
        or len(samples) < 2
        or len(samples) != len(save_file_paths)
    ):
        return None

    videos = []
    for sample, save_file_path in zip(samples, save_file_paths):
        video, _ = _split_sample_audio(sample)
        if not (
            isinstance(video, torch.Tensor)
            and video.device.type == "cuda"
            and video.dim() in (3, 4)
            and int(video.shape[0]) == 3
            and os.path.splitext(save_file_path)[1].lower() == ".mp4"
        ):
            return None
        if video.dim() == 3:
            video = video.unsqueeze(1)
        if videos and video.device != videos[0].device:
            return None
        videos.append(video)

    # Each direct save creates one multiply result and two uint8 layouts for a
    # temporal chunk. Keep two such chunks below 25% of currently free device
    # memory so postprocessing cannot turn a tight inference into an OOM.
    temporary_bytes = sorted(
        (
            _cuda_video_conversion_chunk_frames(video)
            * 3
            * int(video.shape[-2])
            * int(video.shape[-1])
            * (int(video.element_size()) + 2)
            for video in videos
        ),
        reverse=True,
    )[:_MAX_PARALLEL_CUDA_VIDEO_SAVES]
    try:
        free_bytes, _ = torch.cuda.mem_get_info(videos[0].device)
    except (RuntimeError, TypeError):
        return None
    if sum(temporary_bytes) > int(free_bytes) // 4:
        return None
    try:
        available_cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        available_cpus = os.cpu_count() or 1
    encoder_threads = sorted(
        (x264.x264_auto_thread_count(int(video.shape[-2])) for video in videos),
        reverse=True,
    )[:_MAX_PARALLEL_CUDA_VIDEO_SAVES]
    if sum(encoder_threads) > available_cpus:
        return None

    def save_one(idx: int) -> bool:
        return _try_save_cuda_video_direct(
            save_file_path=save_file_paths[idx],
            sample=samples[idx],
            fps=fps,
            audio_sample_rate=audio_sample_rate,
            output_compression=output_compression,
            x264_preset=x264_preset,
        )

    try:
        with ThreadPoolExecutor(max_workers=_MAX_PARALLEL_CUDA_VIDEO_SAVES) as pool:
            return list(pool.map(save_one, range(len(samples))))
    except Exception:
        logger.warning_once(
            "Parallel CUDA video save failed; falling back to serial output. "
            "Enable debug logging for exception details."
        )
        logger.debug("Parallel CUDA video save failure", exc_info=True)
        return None


def _mux_audio_np_into_mp4(
    *,
    save_file_path: str,
    audio_np: np.ndarray,
    sample_rate: int,
    ffmpeg_exe: str,
) -> None:
    merged_path = save_file_path.rsplit(".", 1)[0] + ".tmp_mux.mp4"
    tmp_wav_path = None
    try:
        if scipy_wavfile is None:
            raise RuntimeError(
                "scipy is required to mux audio into mp4 (pip install scipy)"
            )
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            tmp_wav_path = f.name
        scipy_wavfile.write(tmp_wav_path, sample_rate, audio_np)
        subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-i",
                save_file_path,
                "-i",
                tmp_wav_path,
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-strict",
                "experimental",
                merged_path,
            ],
            env=local_media_subprocess_env(),
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        os.replace(merged_path, save_file_path)
    finally:
        if tmp_wav_path:
            try:
                os.remove(tmp_wav_path)
            except OSError:
                pass
        if os.path.exists(merged_path):
            try:
                os.remove(merged_path)
            except OSError:
                pass


def _maybe_mux_audio_into_mp4(
    *,
    save_file_path: str,
    audio: Any,
    frames: list,
    fps: int,
    audio_sample_rate: Optional[int],
) -> None:
    """Best-effort mux audio into an already-written mp4 at save_file_path.

    Any failure should keep the silent video and only log a warning.
    """
    audio_np = _normalize_audio_to_numpy(audio)
    if audio_np is None:
        return
    selected_sr = _pick_audio_sample_rate(
        audio_np=audio_np,
        audio_sample_rate=audio_sample_rate,
        fps=fps,
        num_frames=len(frames),
    )

    try:
        ffmpeg_exe = x264.resolve_ffmpeg_exe()
        _mux_audio_np_into_mp4(
            save_file_path=save_file_path,
            audio_np=audio_np,
            sample_rate=selected_sr,
            ffmpeg_exe=ffmpeg_exe,
        )
    except Exception as e:
        logger.warning(
            "Failed to mux audio into mp4 (saved silent video): %s",
            str(e),
        )


def _try_save_video_with_audio(
    *,
    save_file_path: str,
    frames: list,
    fps: int,
    audio: Any,
    audio_sample_rate: Optional[int],
    quality: float,
    x264_preset: Optional[str] = None,
) -> bool:
    """Encode video and audio in one ffmpeg pass when audio is available."""
    audio_np = _normalize_audio_to_numpy(audio)
    if audio_np is None:
        return False

    selected_sr = _pick_audio_sample_rate(
        audio_np=audio_np,
        audio_sample_rate=audio_sample_rate,
        fps=fps,
        num_frames=len(frames),
    )
    tmp_wav_path = None
    try:
        if scipy_wavfile is None:
            raise RuntimeError(
                "scipy is required to mux audio into mp4 (pip install scipy)"
            )
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            tmp_wav_path = f.name
        scipy_wavfile.write(tmp_wav_path, selected_sr, audio_np)
        x264.save_video_ffmpeg(
            save_file_path,
            frames,
            fps=fps,
            quality=quality,
            audio_path=tmp_wav_path,
            x264_preset=x264_preset,
        )
        return True
    except Exception as e:
        logger.warning(
            "Failed to encode video and audio in one pass; "
            "falling back to the compatible two-pass path: %s",
            str(e),
        )
        return False
    finally:
        if tmp_wav_path:
            try:
                os.remove(tmp_wav_path)
            except OSError:
                pass


def attach_audio_to_video_sample(
    sample: Any,
    audio: Any,
    output_idx: int,
    num_outputs: int,
) -> Any:
    """Attach per-sample audio for video outputs when available."""
    audio = select_output_audio(audio, output_idx, num_outputs)
    if audio is None:
        return sample
    if not (isinstance(sample, (tuple, list)) and len(sample) == 2):
        return (sample, audio)
    return sample


def select_output_audio(
    audio: Any, output_idx: int, num_outputs: int | None = None
) -> Any:
    """Audio of output ``output_idx``.

    A leading dim is indexed as the output dim for 3D+ audio. 2D audio is indexed
    only when ``num_outputs`` is unknown or equals ``shape[0]``; otherwise it is one
    track (``(C, L)`` or ``(L, C)``, e.g. stereo) and kept whole.
    """
    if not isinstance(audio, (torch.Tensor, np.ndarray)) or audio.ndim < 2:
        return audio
    if audio.ndim == 2 and num_outputs is not None and audio.shape[0] != num_outputs:
        return audio
    return audio[output_idx] if audio.shape[0] > output_idx else None


def _split_sample_audio(sample: Any) -> tuple[Any, Any]:
    if isinstance(sample, (tuple, list)) and len(sample) == 2:
        return sample[0], sample[1]
    return sample, None
