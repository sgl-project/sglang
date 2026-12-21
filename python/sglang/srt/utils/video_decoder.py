"""Unified video decoder: torchcodec preferred, decord then pyav as fallback."""

import io
import logging
import os
from functools import cached_property

import numpy as np

logger = logging.getLogger(__name__)

try:
    from torchcodec.decoders import VideoDecoder

    _BACKEND = "torchcodec"
except (ImportError, RuntimeError):
    try:
        import decord  # noqa: F401

        _BACKEND = "decord"
    except ImportError:
        try:
            import av  # noqa: F401

            _BACKEND = "pyav"
        except ImportError:
            _BACKEND = "decord"


class _PyAVVideoReader:
    """Lightweight bounded PyAV fallback implementing the decord.VideoReader subset.

    Probes container metadata without decoding every frame upfront, and decodes
    only requested indices directly into a single pre-allocated buffer after
    enforcing the decoded-media memory budget.
    """

    def __init__(self, source):
        self._source = source
        self._avg_fps = 24.0
        self._num_frames = 0
        self._height = 0
        self._width = 0
        self._seq_container = None
        self._seq_iter = None
        self._seq_next_idx = 0
        self._seq_last_idx = -1
        self._seq_last_rgb = None
        with self._open_container() as container:
            stream = container.streams.video[0]
            if stream.average_rate:
                self._avg_fps = float(stream.average_rate)
            elif stream.base_rate:
                self._avg_fps = float(stream.base_rate)
            if self._avg_fps <= 0:
                self._avg_fps = 24.0
            self._height = int(getattr(stream.codec_context, "height", 0) or 0)
            self._width = int(getattr(stream.codec_context, "width", 0) or 0)
            if stream.frames and stream.frames > 0:
                self._num_frames = int(stream.frames)
            else:
                # Count decoded frames without retaining RGB arrays when
                # container headers omit total frame count (e.g. MKV / raw H.264).
                count = 0
                for frame in container.decode(stream):
                    if self._height <= 0 or self._width <= 0:
                        self._height, self._width = int(frame.height), int(frame.width)
                    count += 1
                self._num_frames = count
        if self._num_frames <= 0:
            raise ValueError("PyAV found zero video frames.")
        if self._height <= 0 or self._width <= 0:
            with self._open_container() as container:
                stream = container.streams.video[0]
                first = next(container.decode(stream), None)
                if first is None:
                    raise ValueError("PyAV decoded zero video frames.")
                self._height, self._width = int(first.height), int(first.width)

    def _open_container(self):
        import av

        input_source = (
            io.BytesIO(self._source)
            if isinstance(self._source, (bytes, bytearray, memoryview))
            else self._source
        )
        # Client bytes must not make a demuxer fetch URLs named in a playlist.
        options = (
            {} if isinstance(self._source, str) else {"protocol_whitelist": "data"}
        )
        return av.open(input_source, options=options)

    def _close_seq(self):
        if self._seq_container is not None:
            try:
                self._seq_container.close()
            except Exception:
                pass
        self._seq_container = None
        self._seq_iter = None
        self._seq_next_idx = 0
        self._seq_last_idx = -1
        self._seq_last_rgb = None

    def close(self):
        self._close_seq()

    def __del__(self):
        self.close()

    @property
    def frame_shape(self) -> tuple[int, int]:
        return self._height, self._width

    def __len__(self):
        return self._num_frames

    def _get_single_frame(self, idx: int) -> np.ndarray:
        from sglang.srt.multimodal.media_budget import check_decoded_bytes

        norm_idx = int(idx)
        if norm_idx < 0:
            norm_idx += self._num_frames
        if not (0 <= norm_idx < self._num_frames):
            raise IndexError(
                f"Frame index {norm_idx} out of bounds for video with {self._num_frames} frames."
            )
        check_decoded_bytes(self._height * self._width * 3)
        if norm_idx == self._seq_last_idx and self._seq_last_rgb is not None:
            return self._seq_last_rgb.copy()

        if self._seq_iter is None or norm_idx < self._seq_next_idx:
            self._close_seq()
            try:
                self._seq_container = self._open_container()
                stream = self._seq_container.streams.video[0]
                self._seq_iter = self._seq_container.decode(stream)
                self._seq_next_idx = 0
            except Exception:
                self._close_seq()
                raise

        rgb = None
        while self._seq_next_idx <= norm_idx:
            frame = next(self._seq_iter, None)
            if frame is None:
                self._close_seq()
                raise IndexError(
                    f"PyAV reached end of stream before decoding frame index {norm_idx}."
                )
            if self._seq_next_idx == norm_idx:
                rgb = frame.to_ndarray(format="rgb24")
            self._seq_next_idx += 1

        self._seq_last_idx = norm_idx
        self._seq_last_rgb = rgb
        return rgb.copy()

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return self.get_batch(range(*idx.indices(self._num_frames)))
        return self._get_single_frame(int(idx))

    def get_avg_fps(self) -> float:
        return self._avg_fps

    def get_batch(self, indices):
        from sglang.srt.multimodal.media_budget import check_decoded_bytes

        idx_list = [int(i) for i in indices]
        count = len(idx_list)
        if count == 0:
            return np.empty((0, self._height, self._width, 3), dtype=np.uint8)

        norm_indices = []
        for idx in idx_list:
            if idx < 0:
                idx += self._num_frames
            if not (0 <= idx < self._num_frames):
                raise IndexError(
                    f"Frame index {idx} out of bounds for video with {self._num_frames} frames."
                )
            norm_indices.append(idx)

        check_decoded_bytes(self._height * self._width * 3 * count)
        out = np.empty((count, self._height, self._width, 3), dtype=np.uint8)
        needed: dict[int, list[int]] = {}
        for out_pos, frame_idx in enumerate(norm_indices):
            needed.setdefault(frame_idx, []).append(out_pos)
        max_idx = max(needed)
        remaining = len(needed)

        with self._open_container() as container:
            stream = container.streams.video[0]
            for frame_idx, frame in enumerate(container.decode(stream)):
                positions = needed.get(frame_idx)
                if positions is not None:
                    rgb = frame.to_ndarray(format="rgb24")
                    for pos in positions:
                        out[pos] = rgb
                    remaining -= 1
                    if remaining == 0:
                        break
                if frame_idx >= max_idx:
                    break
        if remaining != 0:
            raise IndexError(
                f"PyAV reached end of stream before decoding all requested indices (max={max_idx})."
            )
        return out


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
        if _BACKEND == "torchcodec":
            import torch

            kwargs = {"dimension_order": "NHWC"}
            if device == "cuda" and _try_cuda_backend() and torch.cuda.is_available():
                # Readers on other threads resolve bare "cuda" to their own current GPU,
                # so pin the GPU this thread selected.
                kwargs["device"] = f"cuda:{torch.cuda.current_device()}"
            self._tc_kwargs = kwargs
            try:
                self._decoder = VideoDecoder(source, **kwargs)
            except RuntimeError:
                if "device" in kwargs:
                    logger.warning("CUDA video decoding failed, falling back to CPU.")
                    kwargs.pop("device")
                    self._tc_kwargs = kwargs
                    self._decoder = VideoDecoder(source, **kwargs)
                else:
                    raise
        elif _BACKEND == "pyav":
            self._decoder = _PyAVVideoReader(source)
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
        if _BACKEND == "pyav":
            return self._decoder.frame_shape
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
        elif _BACKEND == "pyav":
            return self._decoder.get_batch(indices)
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
            num_threads = self._num_decode_threads
            if num_threads <= 0:
                num_threads = min(os.cpu_count() or 8, 16)
            num_threads = min(num_threads, len(indices))
            if num_threads > 1:
                return self._parallel_decode(indices, num_threads)

        if _BACKEND == "torchcodec":
            return self._decoder.get_frames_at(indices).data
        elif _BACKEND == "pyav":
            return torch.from_numpy(self._decoder.get_batch(indices))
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

        def _decode_chunk(chunk):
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
        if getattr(self, "_decoder", None) is not None and hasattr(
            self._decoder, "close"
        ):
            self._decoder.close()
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
