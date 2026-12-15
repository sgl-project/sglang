"""Video decoding behind pluggable backends; torchcodec and decord are built in."""

import logging
import operator
import os
from abc import ABC, abstractmethod
from collections.abc import Callable
from functools import cached_property

import numpy as np

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# What "auto" selects; load_audio also reads it as "torchcodec is importable".
try:
    from torchcodec.decoders import VideoDecoder

    _BACKEND = "torchcodec"
except (ImportError, RuntimeError):
    _BACKEND = "decord"


_cuda_backend_enabled: bool | None = None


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


def _contiguous(frames):
    # torch.from_numpy rejects a view with negative strides, such as bgr[..., ::-1].
    return np.ascontiguousarray(frames) if isinstance(frames, np.ndarray) else frames


class VideoDecoderBackend(ABC):
    """One opened video; subclass it to add a decoder library.

    A registered factory builds it: factory(source, *, device, num_decode_threads).
    source is a local path or the encoded bytes, device is "cpu" or a hardware
    decode request such as "cuda", and num_decode_threads is a hint (0 = auto).
    "cuda" is the opening thread's current GPU; reads may come from other threads.
    Opening decodes at most one frame; frame_shape sizes each read for the budget.
    Frames are NHWC uint8 RGB, numpy on the host and a torch tensor on a device,
    and stay valid after later reads; a numpy view is copied if not C-contiguous.
    Raise ImportError when the library is missing; any other error at open is
    reported to the client as an undecodable video.
    """

    @abstractmethod
    def __len__(self) -> int:
        """Frame count."""

    @property
    @abstractmethod
    def avg_fps(self) -> float:
        """Average frames per second."""

    @property
    @abstractmethod
    def frame_shape(self) -> tuple[int, int]:
        """(height, width) of a decoded frame, as positive integers."""

    @abstractmethod
    def get_frames_at(self, indices: list):
        """len(indices) frames in request order; indices may repeat."""

    def get_frames_as_tensor(self, indices: list):
        """The frames of get_frames_at as a torch tensor."""
        import torch

        frames = _contiguous(self.get_frames_at(indices))
        return frames if isinstance(frames, torch.Tensor) else torch.from_numpy(frames)

    def __getitem__(self, idx):
        """One frame for an int, a batch for a slice."""
        if isinstance(idx, slice):
            return self.get_frames_at(list(range(*idx.indices(len(self)))))
        return self.get_frames_at([range(len(self))[idx]])[0]

    @property
    def device(self) -> str:
        """Torch device the frames are decoded on."""
        return "cpu"

    def close(self) -> None:
        """Release what the backend holds; not called after a failed open."""


VideoDecoderBackendFactory = Callable[..., VideoDecoderBackend]

_VIDEO_DECODER_BACKENDS: dict[str, VideoDecoderBackendFactory] = {}


def register_video_decoder_backend(
    name: str, factory: VideoDecoderBackendFactory
) -> None:
    """Make SGLANG_VIDEO_DECODER_BACKEND=name open videos with factory."""
    if name == "auto":
        raise ValueError('Video decoder backend name "auto" is reserved')
    # A name is never re-pointed, so a plugin cannot replace a built-in backend.
    if _VIDEO_DECODER_BACKENDS.setdefault(name, factory) != factory:
        raise ValueError(f"Video decoder backend {name!r} is already registered")


def get_video_decoder_backend(name: str) -> VideoDecoderBackendFactory:
    """Factory registered as name; "auto" is torchcodec if importable, else decord."""
    if name == "auto":
        name = _BACKEND
    factory = _VIDEO_DECODER_BACKENDS.get(name)
    if factory is None:
        # ImportError, not ValueError: load_video reports ValueError as a bad payload.
        raise ImportError(
            f"SGLANG_VIDEO_DECODER_BACKEND={name!r} is not registered. "
            f"Registered backends: {sorted(_VIDEO_DECODER_BACKENDS)}"
        )
    return factory


class VideoDecoderWrapper:
    """A video opened by the backend SGLANG_VIDEO_DECODER_BACKEND selects.

    Frames are NHWC uint8: numpy on the host, a torch tensor on a device.
    """

    # Class default: subclasses may skip __init__, and __del__ follows a failed open.
    _backend: VideoDecoderBackend | None = None

    def __init__(self, source, device: str = "cpu", num_decode_threads: int = 0):
        """source: file path (str) or video bytes.
        device: "cpu" or "cuda"; a backend that cannot serve it decodes on CPU.
        num_decode_threads: number of parallel decoder instances for frame
            extraction (torchcodec only). 0 = auto (capped at 16),
            1 = single decoder. Set > 1 to split frame indices across
            multiple decoders in parallel threads.
        """
        if isinstance(source, str) and source.startswith(("http://", "https://")):
            from sglang.srt.multimodal.media_io import get_video_bytes

            source = get_video_bytes(source)
        self._source = source
        self._num_decode_threads = num_decode_threads
        self._source_bytes = source if isinstance(source, bytes) else None
        self._source_path = source if isinstance(source, str) else None
        # Resolved per video: plugins register after this module is imported.
        name = envs.SGLANG_VIDEO_DECODER_BACKEND.get() or "auto"
        try:
            self._backend = get_video_decoder_backend(name)(
                source, device=device, num_decode_threads=num_decode_threads
            )
        except ImportError as e:
            # Request errors keep only the exception type, so log the reason here.
            logger.error("Video decoder backend %r is unavailable: %s", name, e)
            raise

    def __len__(self):
        return len(self._backend)

    def __getitem__(self, idx):
        """Return one NHWC uint8 frame (numpy on CPU, tensor on CUDA)."""
        count = len(range(*idx.indices(len(self)))) if isinstance(idx, slice) else 1
        self._check_batch_size(count)
        return _contiguous(self._backend[idx])

    @property
    def avg_fps(self) -> float:
        return self._backend.avg_fps

    @property
    def decodes_on_cuda(self) -> bool:
        import torch

        return torch.device(self._backend.device).type == "cuda"

    @cached_property
    def frame_shape(self) -> tuple[int, int]:
        # Python ints: a backend's fixed-width sizes would wrap the byte budget.
        height, width = map(operator.index, self._backend.frame_shape)
        if height <= 0 or width <= 0:
            raise ValueError(f"Invalid video frame shape: {height}x{width}")
        return height, width

    def _check_batch_size(self, count):
        from sglang.srt.multimodal.media_budget import check_decoded_bytes

        height, width = self.frame_shape
        check_decoded_bytes(height * width * 3 * count)

    def get_frames_at(self, indices: list):
        """Return NHWC uint8 frames (numpy on CPU, tensor on CUDA)."""
        self._check_batch_size(len(indices))
        return _contiguous(self._backend.get_frames_at(indices))

    def get_frames_as_tensor(self, indices: list):
        """Return frames at given indices as a torch tensor (NHWC, uint8)."""
        self._check_batch_size(len(indices))
        return self._backend.get_frames_as_tensor(indices)

    @property
    def source_bytes(self) -> bytes | None:
        """Return raw video bytes if available (needed for audio extraction)."""
        if self._source_bytes is not None:
            return self._source_bytes
        path = self._source_path
        if path is not None:
            if os.path.isfile(path):
                with open(path, "rb") as f:
                    return f.read()
        return None

    def close(self):
        if self._backend is not None:
            self._backend.close()
            self._backend = None
        self._source = None
        self._source_bytes = None
        self._source_path = None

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
        )


class TorchCodecBackend(VideoDecoderBackend):
    """torchcodec. Device plugin seams: _resolve_device, _open, _read, __getitem__."""

    def __init__(self, source, *, device: str, num_decode_threads: int):
        if _BACKEND != "torchcodec":
            raise ImportError("torchcodec is not importable")
        self._source = source
        self._num_decode_threads = num_decode_threads
        self._tc_kwargs = {"dimension_order": "NHWC"}
        device = self._resolve_device(device)
        if device is not None:
            self._tc_kwargs["device"] = device
        try:
            self._decoder = self._open()
        except RuntimeError:
            if device is None:
                raise
            logger.warning(
                "%s video decoding failed, falling back to CPU.",
                device.split(":")[0].upper(),
            )
            del self._tc_kwargs["device"]
            self._decoder = self._open()

    def _resolve_device(self, device: str) -> str | None:
        import torch

        if device == "cuda" and _try_cuda_backend() and torch.cuda.is_available():
            # Readers on other threads resolve bare "cuda" to their own current GPU,
            # so pin the GPU this thread selected.
            return f"cuda:{torch.cuda.current_device()}"
        return None

    def _open(self):
        return VideoDecoder(self._source, **self._tc_kwargs)

    def _read(self, decoder, indices):
        return decoder.get_frames_at(indices).data

    def __len__(self):
        return len(self._decoder)

    def __getitem__(self, idx):
        data = self._decoder[idx]
        return data if data.device.type != "cpu" else data.numpy()

    @property
    def avg_fps(self) -> float:
        return self._decoder.metadata.average_fps

    @property
    def device(self) -> str:
        return self._tc_kwargs.get("device", "cpu")

    @property
    def frame_shape(self) -> tuple[int, int]:
        metadata = self._decoder.metadata
        if metadata.height and metadata.width:
            return int(metadata.height), int(metadata.width)
        shape = self._decoder[0].shape
        return int(shape[-3]), int(shape[-2])

    def get_frames_at(self, indices: list):
        data = self._read(self._decoder, indices)
        return data if data.device.type != "cpu" else data.numpy()

    def get_frames_as_tensor(self, indices: list):
        if self._num_decode_threads != 1 and len(indices) > 1:
            num_threads = self._num_decode_threads
            if num_threads <= 0:
                num_threads = min(os.cpu_count() or 8, 16)
            num_threads = min(num_threads, len(indices))
            if num_threads > 1:
                return self._parallel_decode(indices, num_threads)
        return self._read(self._decoder, indices)

    def _parallel_decode(self, indices, num_threads):
        """Decode frames using multiple VideoDecoder instances in parallel threads."""
        from concurrent.futures import ThreadPoolExecutor, as_completed

        import torch

        chunks = [list(c) for c in np.array_split(indices, num_threads) if len(c) > 0]

        def _decode_chunk(chunk):
            return self._read(self._open(), chunk)

        with ThreadPoolExecutor(max_workers=len(chunks)) as executor:
            future_to_idx = {
                executor.submit(_decode_chunk, chunk): idx
                for idx, chunk in enumerate(chunks)
            }
            results = [None] * len(chunks)
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                results[idx] = future.result()

        return torch.cat(results, dim=0)


class DecordBackend(VideoDecoderBackend):
    def __init__(self, source, *, device: str, num_decode_threads: int):
        from decord import VideoReader, cpu

        self._tmp_path = None
        if isinstance(source, bytes):
            import tempfile

            fd, tmp_path = tempfile.mkstemp(suffix=".mp4")
            try:
                os.write(fd, source)
            finally:
                os.close(fd)
            self._tmp_path = source = tmp_path
        try:
            self._decoder = VideoReader(source, ctx=cpu(0))
        except BaseException:
            # The wrapper never holds a backend that failed to open.
            self.close()
            raise

    def __len__(self):
        return len(self._decoder)

    def __getitem__(self, idx):
        return self._decoder[idx].asnumpy()

    @property
    def avg_fps(self) -> float:
        return self._decoder.get_avg_fps()

    @property
    def frame_shape(self) -> tuple[int, int]:
        shape = self._decoder[0].shape
        return int(shape[-3]), int(shape[-2])

    def get_frames_at(self, indices: list):
        return self._decoder.get_batch(indices).asnumpy()

    def close(self) -> None:
        # Release the reader first: it holds the temp file open.
        self._decoder = None
        if self._tmp_path is not None:
            if os.path.exists(self._tmp_path):
                os.unlink(self._tmp_path)
            self._tmp_path = None


register_video_decoder_backend("torchcodec", TorchCodecBackend)
register_video_decoder_backend("decord", DecordBackend)
