"""Unified video decoder: torchcodec preferred, decord as fallback."""

import logging
import os
import threading
from functools import cached_property

import numpy as np

from sglang.srt.environ import envs
from sglang.srt.utils.process import available_cpu_count

logger = logging.getLogger(__name__)

try:
    from torchcodec.decoders import VideoDecoder

    _BACKEND = "torchcodec"
except (ImportError, RuntimeError):
    _BACKEND = "decord"


_cuda_backend_enabled: bool | None = None

_AUTO_CPU_THREAD_BUDGET = 32
_AUTO_CPU_MAX_DECODERS = 8
_AUTO_CPU_MAX_FFMPEG_THREADS = 4


def _default_cpu_ffmpeg_threads(cpus: int) -> int:
    if cpus >= 8:
        return _AUTO_CPU_MAX_FFMPEG_THREADS
    if cpus >= 4:
        return 2
    return 1


def _resolve_cpu_parallel_threading(
    num_frames: int,
    num_decode_threads: int,
    num_ffmpeg_threads: int,
) -> tuple[int, int]:
    """Return ``(num_decoders, num_ffmpeg_threads)`` for CPU parallel decoding.

    When both counts are auto (<= 0), split a capped CPU budget (up to 32
    threads) across up to 8 decoder instances with up to 4 FFmpeg threads each
    (e.g., 8x4 on >=32 CPUs, 4x4 on 16 CPUs, 2x4 on 8 CPUs, 2x2 on 4 CPUs).
    Compared to 16 single-threaded decoders, this reduces redundant GOP prefix
    decoding and lowers peak decoder RSS across short and long GOPs.
    """
    budget = min(available_cpu_count(), _AUTO_CPU_THREAD_BUDGET)
    if num_decode_threads > 0 and num_ffmpeg_threads > 0:
        return min(num_decode_threads, num_frames), num_ffmpeg_threads
    if num_decode_threads <= 0 and num_ffmpeg_threads <= 0:
        ff_threads = _default_cpu_ffmpeg_threads(budget)
        decoders = max(1, min(_AUTO_CPU_MAX_DECODERS, budget // ff_threads, num_frames))
        return decoders, ff_threads
    if num_decode_threads <= 0:
        decoders = max(1, min(16, budget // num_ffmpeg_threads, num_frames))
        return decoders, num_ffmpeg_threads
    decoders = min(num_decode_threads, num_frames)
    ff_threads = min(_AUTO_CPU_MAX_FFMPEG_THREADS, max(1, budget // decoders))
    return decoders, ff_threads


def _try_cuda_backend() -> bool:
    """Try to enable torchcodec CUDA backend. Caches result after first call."""
    global _cuda_backend_enabled
    if _cuda_backend_enabled is not None:
        return _cuda_backend_enabled
    try:
        from torchcodec.decoders import set_cuda_backend

        set_cuda_backend("beta")
        _cuda_backend_enabled = True
    except Exception:
        _cuda_backend_enabled = False
    return _cuda_backend_enabled


class VideoDecoderWrapper:
    """Unified video decoder that uses torchcodec when available, decord as fallback.

    All frames are returned in NHWC uint8 numpy format for consistency.
    """

    def __init__(
        self,
        source,
        device: str = "cpu",
        num_decode_threads: int = 0,
        num_ffmpeg_threads: int = 0,
    ):
        """source: file path (str) or video bytes.
        device: "cpu" or "cuda". GPU decoding only supported with torchcodec.
        num_decode_threads: number of parallel decoder instances for frame
            extraction (torchcodec only). 0 = auto (falls back to
            ``SGLANG_VIDEO_DECODE_THREADS`` if set, else auto-sized for CPU/CUDA),
            1 = single decoder. Set > 1 to split frame indices across multiple
            decoders in parallel threads.
        num_ffmpeg_threads: FFmpeg decoder threads per torchcodec VideoDecoder
            instance. 0 = auto (falls back to ``SGLANG_VIDEO_FFMPEG_THREADS`` if
            set, else up to 4 on CPU and 1 on CUDA); >= 1 = explicit count.
        """
        if isinstance(source, str) and source.startswith(("http://", "https://")):
            from sglang.srt.multimodal.media_io import get_video_bytes

            source = get_video_bytes(source)
        if num_decode_threads == 0:
            num_decode_threads = envs.SGLANG_VIDEO_DECODE_THREADS.get()
        if num_ffmpeg_threads == 0:
            num_ffmpeg_threads = envs.SGLANG_VIDEO_FFMPEG_THREADS.get()
        self._source = source
        self._num_decode_threads = num_decode_threads
        self._num_ffmpeg_threads = num_ffmpeg_threads
        self._source_bytes = source if isinstance(source, bytes) else None
        self._source_path = source if isinstance(source, str) else None
        self._tmp_path = None
        if _BACKEND == "torchcodec":
            import torch

            kwargs = {"dimension_order": "NHWC"}
            is_cuda = (
                device == "cuda" and _try_cuda_backend() and torch.cuda.is_available()
            )
            if is_cuda:
                # Readers on other threads resolve bare "cuda" to their own current GPU,
                # so pin the GPU this thread selected.
                kwargs["device"] = f"cuda:{torch.cuda.current_device()}"
            init_ffmpeg_threads = (
                num_ffmpeg_threads
                if num_ffmpeg_threads > 0
                else (
                    1 if is_cuda else _default_cpu_ffmpeg_threads(available_cpu_count())
                )
            )
            if init_ffmpeg_threads != 1:
                kwargs["num_ffmpeg_threads"] = init_ffmpeg_threads
            self._tc_kwargs = kwargs
            try:
                self._decoder = VideoDecoder(source, **kwargs)
            except RuntimeError:
                if "device" in kwargs:
                    logger.warning("CUDA video decoding failed, falling back to CPU.")
                    kwargs.pop("device")
                    cpu_ffmpeg_threads = (
                        num_ffmpeg_threads
                        if num_ffmpeg_threads > 0
                        else _default_cpu_ffmpeg_threads(available_cpu_count())
                    )
                    if cpu_ffmpeg_threads != 1:
                        kwargs["num_ffmpeg_threads"] = cpu_ffmpeg_threads
                    self._tc_kwargs = kwargs
                    self._decoder = VideoDecoder(source, **kwargs)
                else:
                    raise
        else:
            from decord import VideoReader, cpu

            if isinstance(source, bytes):
                import tempfile

                fd, tmp_path = tempfile.mkstemp(suffix=".mp4")
                try:
                    os.write(fd, source)
                finally:
                    os.close(fd)
                self._tmp_path = tmp_path
                self._decoder = VideoReader(tmp_path, ctx=cpu(0))
            else:
                self._decoder = VideoReader(source, ctx=cpu(0))

    def __len__(self):
        return len(self._decoder)

    def __getitem__(self, idx):
        """Return one NHWC uint8 frame (numpy on CPU, tensor on CUDA)."""
        count = len(range(*idx.indices(len(self)))) if isinstance(idx, slice) else 1
        self._check_batch_size(count)
        if _BACKEND == "torchcodec":
            frame = self._decoder[idx]
            data = frame.data if hasattr(frame, "data") else frame
            return data if data.is_cuda else data.numpy()
        else:
            frame = self._decoder[idx]
            return frame.asnumpy() if hasattr(frame, "asnumpy") else np.array(frame)

    @property
    def avg_fps(self) -> float:
        if _BACKEND == "torchcodec":
            return self._decoder.metadata.average_fps
        else:
            return self._decoder.get_avg_fps()

    @property
    def decodes_on_cuda(self) -> bool:
        if _BACKEND != "torchcodec":
            return False
        import torch

        return torch.device(self._tc_kwargs.get("device", "cpu")).type == "cuda"

    @cached_property
    def frame_shape(self) -> tuple[int, int]:
        if _BACKEND == "torchcodec":
            metadata = self._decoder.metadata
            height = getattr(metadata, "height", None)
            width = getattr(metadata, "width", None)
            if height and width:
                return int(height), int(width)
        shape = self._decoder[0].shape
        return int(shape[-3]), int(shape[-2])

    def _check_batch_size(self, count):
        from sglang.srt.multimodal.media_budget import check_decoded_bytes

        height, width = self.frame_shape
        check_decoded_bytes(height * width * 3 * count)

    def get_frames_at(self, indices: list):
        """Return NHWC uint8 frames (numpy on CPU, tensor on CUDA)."""
        self._check_batch_size(len(indices))
        if _BACKEND == "torchcodec":
            batch = self._decoder.get_frames_at(indices)
            return batch.data if batch.data.is_cuda else batch.data.numpy()
        else:
            return self._decoder.get_batch(indices).asnumpy()

    def get_frames_as_tensor(self, indices: list):
        """Return frames at given indices as a torch tensor (NHWC, uint8)."""
        import torch

        self._check_batch_size(len(indices))
        if (
            _BACKEND == "torchcodec"
            and self._num_decode_threads != 1
            and len(indices) > 1
        ):
            is_cuda = torch.device(self._tc_kwargs.get("device", "cpu")).type == "cuda"
            if is_cuda:
                num_threads = self._num_decode_threads
                if num_threads <= 0:
                    num_threads = min(os.cpu_count() or 8, 16)
                num_threads = min(num_threads, len(indices))
                ff_threads = getattr(self, "_num_ffmpeg_threads", 0)
            else:
                num_threads, ff_threads = _resolve_cpu_parallel_threading(
                    len(indices),
                    self._num_decode_threads,
                    getattr(self, "_num_ffmpeg_threads", 0),
                )
            if num_threads > 1:
                return self._parallel_decode(
                    indices, num_threads, num_ffmpeg_threads=ff_threads
                )

        if _BACKEND == "torchcodec":
            return self._decoder.get_frames_at(indices).data
        else:
            arr = self._decoder.get_batch(indices).asnumpy()
            return torch.from_numpy(arr)

    def _parallel_decode(
        self, indices, num_threads, *, num_ffmpeg_threads: int | None = None
    ):
        """Decode frames using multiple VideoDecoder instances in parallel threads."""
        from concurrent.futures import ThreadPoolExecutor, as_completed

        import torch

        chunks = [list(c) for c in np.array_split(indices, num_threads) if len(c) > 0]
        source = self._source
        kwargs = dict(self._tc_kwargs)
        is_cuda = torch.device(kwargs.get("device", "cpu")).type == "cuda"
        if num_ffmpeg_threads is not None:
            if num_ffmpeg_threads <= 1:
                kwargs.pop("num_ffmpeg_threads", None)
            else:
                kwargs["num_ffmpeg_threads"] = num_ffmpeg_threads

        # On CPU, lazily pre-allocate one contiguous NHWC uint8 buffer from the
        # first decoded chunk's actual shape (avoiding wasted allocations on
        # rotated-metadata streams) and let each worker copy its slice directly
        # via single-threaded NumPy memcpy (GIL released, zero OpenMP contention).
        prealloc_output = None
        prealloc_lock = threading.Lock()
        expected_frame_shape = None
        chunk_offsets: list[tuple[int, int]] = []
        offset = 0
        for chunk in chunks:
            end = offset + len(chunk)
            chunk_offsets.append((offset, end))
            offset = end

        def _decode_chunk(idx, chunk):
            nonlocal prealloc_output, expected_frame_shape
            d = VideoDecoder(source, **kwargs)
            frames = d.get_frames_at(chunk).data
            if (
                not is_cuda
                and isinstance(frames, torch.Tensor)
                and frames.device.type == "cpu"
                and frames.dtype == torch.uint8
                and frames.is_contiguous()
                and frames.ndim == 4
                and frames.shape[0] == len(chunk)
            ):
                frame_shape = tuple(frames.shape[1:])
                with prealloc_lock:
                    if prealloc_output is None:
                        expected_frame_shape = frame_shape
                        prealloc_output = torch.empty(
                            (len(indices), *frame_shape), dtype=torch.uint8
                        )
                    target = (
                        prealloc_output if frame_shape == expected_frame_shape else None
                    )
                if target is not None:
                    start, end = chunk_offsets[idx]
                    target[start:end].reshape(-1).numpy()[:] = frames.reshape(
                        -1
                    ).numpy()
                    return None
            return frames

        with ThreadPoolExecutor(max_workers=len(chunks)) as executor:
            future_to_idx = {
                executor.submit(_decode_chunk, idx, chunk): idx
                for idx, chunk in enumerate(chunks)
            }
            results = [None] * len(chunks)
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                results[idx] = future.result()

        if prealloc_output is not None and all(part is None for part in results):
            return prealloc_output
        if prealloc_output is not None:
            assembled = [
                (
                    prealloc_output[chunk_offsets[i][0] : chunk_offsets[i][1]]
                    if part is None
                    else part
                )
                for i, part in enumerate(results)
            ]
            return torch.cat(assembled, dim=0)
        return torch.cat(results, dim=0)

    @property
    def source_bytes(self) -> bytes | None:
        """Return raw video bytes if available (needed for audio extraction)."""
        if self._source_bytes is not None:
            return self._source_bytes
        path = self._tmp_path or self._source_path
        if path is not None:
            if os.path.isfile(path):
                with open(path, "rb") as f:
                    return f.read()
        return None

    def close(self):
        self._decoder = None
        self._source = None
        self._source_bytes = None
        self._source_path = None
        if getattr(self, "_tmp_path", None) is not None:
            if os.path.exists(self._tmp_path):
                os.unlink(self._tmp_path)
            self._tmp_path = None

    def __del__(self):
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def on_cpu(self):
        return VideoDecoderWrapper(
            self._source,
            device="cpu",
            num_decode_threads=self._num_decode_threads,
            num_ffmpeg_threads=getattr(self, "_num_ffmpeg_threads", 0),
        )
