"""Video decoding behind pluggable backends; torchcodec and decord are built in."""

import logging
import operator
import os
from abc import ABC, abstractmethod
from functools import cached_property
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)


def _normalize_host_frames(frames):
    # NumPy can mark a singleton axis with a negative stride as contiguous.
    # torch.from_numpy rejects all negative strides.
    if isinstance(frames, np.ndarray) and (
        not frames.flags.c_contiguous or any(s < 0 for s in frames.strides)
    ):
        return frames.copy()
    return frames


class VideoDecoderBackend(ABC):
    """One opened video; subclass it to add a decoder library.

    A registered factory builds it: factory(source, *, device, num_decode_threads).
    source is a local path or the encoded bytes, device is the requested torch
    device type, and num_decode_threads is a hint (0 = auto).
    Resolve the device on the opening thread. Reads may come from other threads.
    Opening decodes at most one frame; frame_shape sizes each read for the budget.
    Frames are NHWC uint8 RGB, numpy on the host and a torch tensor on a device,
    and stay valid after later reads.
    Raise ImportError for a missing library. load_video propagates that error,
    MemoryError and torch.OutOfMemoryError. Other open errors indicate bad input.
    """

    @abstractmethod
    def __len__(self) -> int:
        """Frame count."""

    @property
    @abstractmethod
    def avg_fps(self) -> float:
        """Average frames per second."""

    @property
    def frame_shape(self) -> tuple[int, int]:
        """Override when metadata provides (height, width) without decoding."""
        height, width, _ = self[0].shape
        return height, width

    @abstractmethod
    def get_frames_at(self, indices: list):
        """len(indices) frames in request order; indices may repeat."""

    def get_frames_as_tensor(self, indices: list):
        """The frames of get_frames_at as a torch tensor."""
        import torch

        frames = _normalize_host_frames(self.get_frames_at(indices))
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


class VideoDecoderBackendFactory(Protocol):
    def __call__(
        self, source: str | bytes, /, *, device: str, num_decode_threads: int
    ) -> VideoDecoderBackend: ...


_VIDEO_DECODER_BACKENDS: dict[str, VideoDecoderBackendFactory] = {}
_selected_backend = "auto"


def register_video_decoder_backend(
    name: str, factory: VideoDecoderBackendFactory
) -> None:
    """Make --video-decoder-backend name open videos with factory."""
    if name == "auto":
        raise ValueError('Video decoder backend name "auto" is reserved')
    # A name is never re-pointed, so a plugin cannot replace a built-in backend.
    if _VIDEO_DECODER_BACKENDS.setdefault(name, factory) != factory:
        raise ValueError(f"Video decoder backend {name!r} is already registered")


def select_video_decoder_backend(name: str) -> None:
    """Open this process's videos with the backend registered as name."""
    global _selected_backend
    _selected_backend = name


def get_video_decoder_backend(name: str) -> VideoDecoderBackendFactory:
    """Factory registered as name; "auto" is torchcodec if importable, else decord."""
    if name == "auto":
        try:
            TorchCodecBackend._import_decoder()
        except ImportError:
            name = "decord"
        else:
            name = "torchcodec"
    factory = _VIDEO_DECODER_BACKENDS.get(name)
    if factory is None:
        # ImportError, not ValueError: load_video reports ValueError as a bad payload.
        raise ImportError(
            f"--video-decoder-backend {name!r} is not registered. "
            f"Registered backends: {sorted(_VIDEO_DECODER_BACKENDS)}"
        )
    return factory


class VideoDecoderWrapper:
    """A video opened by the backend --video-decoder-backend selects.

    Frames are NHWC uint8: numpy on the host, a torch tensor on a device.
    """

    # Class default: subclasses may skip __init__, and __del__ follows a failed open.
    _backend: VideoDecoderBackend | None = None

    def __init__(self, source, device: str = "cpu", num_decode_threads: int = 0):
        """source: file path (str) or video bytes.
        device: requested torch device type. The backend may fall back to CPU.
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
        # Resolved per video: plugins register after this module is imported.
        name = _selected_backend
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
        """Return one HWC uint8 frame or an NHWC batch for a slice."""
        count = len(range(*idx.indices(len(self)))) if isinstance(idx, slice) else 1
        self._check_batch_size(count)
        return _normalize_host_frames(self._backend[idx])

    @property
    def avg_fps(self) -> float:
        return self._backend.avg_fps

    @property
    def device(self) -> str:
        """Actual decoding device, including any backend fallback."""
        return self._backend.device

    @property
    def decodes_on_cuda(self) -> bool:
        import torch

        return torch.device(self.device).type == "cuda"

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
        """Return NHWC uint8 frames (NumPy on CPU, tensor on an accelerator)."""
        self._check_batch_size(len(indices))
        return _normalize_host_frames(self._backend.get_frames_at(indices))

    def get_frames_as_tensor(self, indices: list):
        """Return frames at given indices as a torch tensor (NHWC, uint8)."""
        self._check_batch_size(len(indices))
        return self._backend.get_frames_as_tensor(indices)

    @property
    def source_bytes(self) -> bytes | None:
        """Return raw video bytes if available (needed for audio extraction)."""
        source = self._source
        if isinstance(source, bytes):
            return source
        if isinstance(source, str) and os.path.isfile(source):
            with open(source, "rb") as f:
                return f.read()
        return None

    def close(self):
        backend, self._backend = self._backend, None
        self._source = None
        if backend is not None:
            backend.close()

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

        if device == "cuda" and torch.cuda.is_available():
            # Readers on other threads resolve bare "cuda" to their own current GPU,
            # so pin the GPU this thread selected.
            return f"cuda:{torch.cuda.current_device()}"
        return None

    @staticmethod
    def _import_decoder():
        try:
            from torchcodec.decoders import VideoDecoder
        except (OSError, RuntimeError) as e:
            raise ImportError(f"Could not load torchcodec: {e}") from e
        return VideoDecoder

    def _open(self):
        decoder = self._import_decoder()
        return decoder(self._source, **self._tc_kwargs)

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
            return metadata.height, metadata.width
        return super().frame_shape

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
        try:
            from decord import VideoReader, cpu
        except (OSError, RuntimeError) as e:
            raise ImportError(f"Could not load decord: {e}") from e

        self._tmp_path = None
        try:
            if isinstance(source, bytes):
                import tempfile

                with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
                    self._tmp_path = f.name
                    f.write(source)
                source = self._tmp_path
            self._decoder = VideoReader(source, ctx=cpu(0))
        except BaseException:
            # The wrapper never holds a backend that failed to open.
            self.close()
            raise

    def __len__(self):
        return len(self._decoder)

    @property
    def avg_fps(self) -> float:
        return self._decoder.get_avg_fps()

    def get_frames_at(self, indices: list):
        import torch

        frames = self._decoder.get_batch(indices)
        # Decord's torch bridge returns a CPU tensor instead of an NDArray.
        return frames.numpy() if isinstance(frames, torch.Tensor) else frames.asnumpy()

    def close(self) -> None:
        # Release the reader first: it holds the temp file open.
        self._decoder = None
        if self._tmp_path is not None:
            if os.path.exists(self._tmp_path):
                os.unlink(self._tmp_path)
            self._tmp_path = None


register_video_decoder_backend("torchcodec", TorchCodecBackend)
register_video_decoder_backend("decord", DecordBackend)
