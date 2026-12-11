"""Unified video decoder: torchcodec preferred, decord as fallback."""

import logging
import os
from functools import cached_property

import numpy as np

logger = logging.getLogger(__name__)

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


def _is_cpu_engine() -> bool:
    # Lazy import to avoid circular dependency issues and unnecessary imports on module load
    from sglang.srt.utils.device import is_cpu

    return is_cpu()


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
        self._requested_device = device
        self._num_decode_threads = num_decode_threads
        self._source_bytes = source if isinstance(source, bytes) else None
        self._source_path = source if isinstance(source, str) else None
        self._tmp_path = None
        if _BACKEND == "torchcodec":
            kwargs = {"dimension_order": "NHWC"}
            if device == "cuda" and _try_cuda_backend():
                kwargs["device"] = "cuda"
            self._tc_kwargs = kwargs
            try:
                self._decoder = VideoDecoder(source, **kwargs)
            except RuntimeError:
                if "device" in kwargs:
                    self._fallback_to_cpu()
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
        """Return NHWC uint8 tensors; CPU frames may be pageable or pinned."""
        try:
            return self._get_frames_as_tensor(indices)
        except RuntimeError:
            # Opening a CUDA decoder can succeed while decoding or joining
            # its frames fails. Retry on CPU once; propagate any CPU error.
            if _BACKEND != "torchcodec" or self._tc_kwargs.get("device") != "cuda":
                raise
            self._fallback_to_cpu()
            return self._get_frames_as_tensor(indices)

    def _fallback_to_cpu(self):
        logger.warning("CUDA video decoding failed, falling back to CPU.")
        self._decoder = None
        self._tc_kwargs = {
            key: value for key, value in self._tc_kwargs.items() if key != "device"
        }
        self._decoder = VideoDecoder(self._source, **self._tc_kwargs)

    def _maybe_pin_cpu_frames(self, output):
        import torch

        if output.is_cuda or _is_cpu_engine():
            return output
        if self._requested_device == "cuda" and (
            _BACKEND != "torchcodec" or self._tc_kwargs.get("device") != "cuda"
        ):
            # CPU fallback must not re-enter CUDA just to pin host frames.
            return output
        if (
            torch.version.cuda is not None or torch.version.hip is not None
        ) and not torch.cuda.is_initialized():
            # In a tokenizer process pin_memory() can create a CUDA context,
            # consuming VRAM reserved for the separate inference process.
            return output
        try:
            return output.pin_memory()
        except RuntimeError:
            # Pinning is an optional transfer optimization, not part of decode.
            logger.warning("Could not pin video frames; using pageable CPU memory.")
            return output

    def _get_frames_as_tensor(self, indices: list):
        import torch

        self._check_batch_size(len(indices))
        if (
            _BACKEND == "torchcodec"
            and self._num_decode_threads != 1
            and len(indices) > 1
        ):
            num_threads = self._num_decode_threads
            if num_threads <= 0:
                num_threads = min(os.cpu_count() or 8, 16)
            num_threads = min(num_threads, len(indices))
            if num_threads > 1:
                return self._parallel_decode(indices, num_threads)

        if _BACKEND == "torchcodec":
            batch = self._decoder.get_frames_at(indices)
            return self._maybe_pin_cpu_frames(batch.data)
        else:
            arr = self._decoder.get_batch(indices).asnumpy()
            return self._maybe_pin_cpu_frames(torch.from_numpy(arr))

    def _parallel_decode(self, indices, num_threads):
        """Decode frames using multiple VideoDecoder instances in parallel threads."""
        from concurrent.futures import ThreadPoolExecutor, as_completed

        import torch

        chunks = [list(c) for c in np.array_split(indices, num_threads) if len(c) > 0]
        source = self._source
        kwargs = self._tc_kwargs
        cuda_device = None
        if kwargs.get("device") == "cuda":
            cuda_device = torch.cuda.current_device()

        def _decode_chunk(chunk):
            # CUDA's current device is thread-local.  Without this, decoder
            # workers created by TP rank > 0 silently default to GPU 0.
            if cuda_device is not None:
                torch.cuda.set_device(cuda_device)
            d = VideoDecoder(source, **kwargs)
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

        output = torch.cat(results, dim=0)
        return self._maybe_pin_cpu_frames(output)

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
