"""Unified video decoder: torchcodec preferred, decord as fallback."""

import logging
import os
from functools import cached_property

import numpy as np

logger = logging.getLogger(__name__)

_BACKEND_CACHE: str | None = None
_VIDEO_DECODER_CLS = None


def _get_backend() -> str:
    if "_BACKEND" in globals():
        return globals()["_BACKEND"]
    global _BACKEND_CACHE, _VIDEO_DECODER_CLS
    if _BACKEND_CACHE is None:
        try:
            from torchcodec.decoders import VideoDecoder as _VD

            _VIDEO_DECODER_CLS = _VD
            _BACKEND_CACHE = "torchcodec"
        except (ImportError, RuntimeError):
            _BACKEND_CACHE = "decord"
    return _BACKEND_CACHE


def _get_video_decoder_cls():
    if "VideoDecoder" in globals():
        return globals()["VideoDecoder"]
    _get_backend()
    return _VIDEO_DECODER_CLS


def __getattr__(name: str):
    if name == "_BACKEND":
        return _get_backend()
    if name == "VideoDecoder":
        cls = _get_video_decoder_cls()
        if cls is None:
            raise AttributeError(name)
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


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


class VideoDecoderWrapper:
    """Unified video decoder that uses torchcodec when available, decord as fallback.

    All frames are returned in NHWC uint8 numpy format for consistency.
    """

    def __init__(self, source, device: str = "cpu", num_decode_threads: int = 0):
        """source: file path (str) or video bytes.
        device: "cpu" or "cuda". GPU decoding only supported with torchcodec.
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
        self._tmp_path = None
        if _get_backend() == "torchcodec":
            import torch

            kwargs = {"dimension_order": "NHWC"}
            if device == "cuda" and _try_cuda_backend() and torch.cuda.is_available():
                # Readers on other threads resolve bare "cuda" to their own current GPU,
                # so pin the GPU this thread selected.
                kwargs["device"] = f"cuda:{torch.cuda.current_device()}"
            self._tc_kwargs = kwargs
            video_decoder_cls = _get_video_decoder_cls()
            try:
                self._decoder = video_decoder_cls(source, **kwargs)
            except RuntimeError:
                if "device" in kwargs:
                    logger.warning("CUDA video decoding failed, falling back to CPU.")
                    kwargs.pop("device")
                    self._tc_kwargs = kwargs
                    self._decoder = video_decoder_cls(source, **kwargs)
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
        if _get_backend() == "torchcodec":
            frame = self._decoder[idx]
            data = frame.data if hasattr(frame, "data") else frame
            return data if data.is_cuda else data.numpy()
        else:
            frame = self._decoder[idx]
            return frame.asnumpy() if hasattr(frame, "asnumpy") else np.array(frame)

    @property
    def avg_fps(self) -> float:
        if _get_backend() == "torchcodec":
            return self._decoder.metadata.average_fps
        else:
            return self._decoder.get_avg_fps()

    @property
    def decodes_on_cuda(self) -> bool:
        if _get_backend() != "torchcodec":
            return False
        import torch

        return torch.device(self._tc_kwargs.get("device", "cpu")).type == "cuda"

    @cached_property
    def frame_shape(self) -> tuple[int, int]:
        if _get_backend() == "torchcodec":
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
        if _get_backend() == "torchcodec":
            batch = self._decoder.get_frames_at(indices)
            return batch.data if batch.data.is_cuda else batch.data.numpy()
        else:
            return self._decoder.get_batch(indices).asnumpy()

    def get_frames_as_tensor(self, indices: list):
        """Return frames at given indices as a torch tensor (NHWC, uint8)."""
        import torch

        self._check_batch_size(len(indices))
        if (
            _get_backend() == "torchcodec"
            and self._num_decode_threads != 1
            and len(indices) > 1
        ):
            num_threads = self._num_decode_threads
            if num_threads <= 0:
                num_threads = min(os.cpu_count() or 8, 16)
            num_threads = min(num_threads, len(indices))
            if num_threads > 1:
                return self._parallel_decode(indices, num_threads)

        if _get_backend() == "torchcodec":
            return self._decoder.get_frames_at(indices).data
        else:
            arr = self._decoder.get_batch(indices).asnumpy()
            return torch.from_numpy(arr)

    def _parallel_decode(self, indices, num_threads):
        """Decode frames using multiple VideoDecoder instances in parallel threads."""
        from concurrent.futures import ThreadPoolExecutor, as_completed

        import torch

        chunks = [list(c) for c in np.array_split(indices, num_threads) if len(c) > 0]
        source = self._source
        kwargs = self._tc_kwargs
        video_decoder_cls = _get_video_decoder_cls()

        def _decode_chunk(chunk):
            d = video_decoder_cls(source, **kwargs)
            return d.get_frames_at(chunk).data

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
        )
