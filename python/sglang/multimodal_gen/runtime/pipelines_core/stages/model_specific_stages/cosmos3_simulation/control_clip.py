# SPDX-License-Identifier: Apache-2.0
"""Control clip of a Cosmos-Dreams-Transfer request, decoded in one pass.

A thread decodes the clip straight into one host buffer, so the frames are
copied once and a reader can take the early ones while the later ones decode.
"""

import threading
from contextlib import ExitStack, closing

import numpy as np
import torch

from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import RequestResource
from sglang.multimodal_gen.runtime.utils.vision import (
    iter_video_frames,
    local_video_path,
    rgb_hwc_uint8,
)
from sglang.srt.multimodal.media_budget import check_decoded_bytes


class ControlClipDecode(RequestResource):
    """A control clip decoding on a thread into one ``uint8 [T, H, W, 3]`` buffer.

    Frames become final in order, and ``frames`` may read any frame that ``wait``
    has reported, also after ``close``. ``local_path`` is the clip as a file until
    ``close``: a URL is fetched once, under the media URL policy.
    """

    def __init__(self, path: str, *, max_frames: int) -> None:
        if max_frames <= 0:
            raise ValueError(f"max_frames must be positive, got {max_frames}.")
        self.path = path
        self.max_frames = max_frames
        self._staged = ExitStack()
        self.local_path = self._staged.enter_context(local_video_path(path))
        self._changed = threading.Condition()
        self._raw = bytearray()
        self._frame_shape: tuple[int, int, int] | None = None
        self._frame_bytes = 0
        self._buffer: torch.Tensor | None = None
        self._decoded = 0
        self._ended = False
        self._closed = False
        self._error: BaseException | None = None
        self._thread = threading.Thread(
            target=self._decode, name="sglang-control-decode", daemon=True
        )
        self._thread.start()

    def wait(self, num_frames: int | None = None) -> int:
        """``num_frames`` None waits for the end of the clip."""
        with self._changed:
            self._changed.wait_for(
                lambda: (
                    self._ended
                    or (num_frames is not None and self._decoded >= num_frames)
                )
            )
            if self._error is not None:
                raise self._error
            return self._decoded

    @property
    def source_hw(self) -> tuple[int, int]:
        if self.wait(1) == 0:
            raise ValueError("No frames decoded from control video.")
        frame = self.frames(0, 1)
        return int(frame.shape[2]), int(frame.shape[3])

    def frames(self, start: int, stop: int) -> torch.Tensor:
        with self._changed:
            if self._frame_shape is None:
                return torch.empty((3, 0, 0, 0), dtype=torch.uint8)
            start_idx, stop_idx, _ = slice(start, stop).indices(self._decoded)
            count = max(0, stop_idx - start_idx)
            if count == 0:
                return torch.empty(
                    (3, 0, self._frame_shape[0], self._frame_shape[1]),
                    dtype=torch.uint8,
                )
            if self._ended:
                if self._buffer is None:
                    self._buffer = torch.frombuffer(self._raw, dtype=torch.uint8).view(
                        self._decoded, *self._frame_shape
                    )
                return self._buffer[start_idx:stop_idx].permute(3, 0, 1, 2)
            byte_start = start_idx * self._frame_bytes
            byte_stop = stop_idx * self._frame_bytes
            out = torch.empty((count, *self._frame_shape), dtype=torch.uint8)
            with (
                memoryview(self._raw) as raw_view,
                memoryview(out.numpy()).cast("B") as dst_view,
            ):
                dst_view[:] = raw_view[byte_start:byte_stop]
            return out.permute(3, 0, 1, 2)

    def close(self) -> None:
        with self._changed:
            self._closed = True
        self._thread.join()
        self._staged.close()

    def _decode(self) -> None:
        try:
            with closing(
                iter_video_frames(self.local_path, max_frames=self.max_frames)
            ) as decoded_frames:
                for index, frame in enumerate(decoded_frames):
                    pixels = np.ascontiguousarray(rgb_hwc_uint8(frame))
                    frame_shape = (
                        int(pixels.shape[0]),
                        int(pixels.shape[1]),
                        int(pixels.shape[2]),
                    )
                    with memoryview(pixels).cast("B") as raw_view:
                        with self._changed:
                            if self._closed:
                                break
                            if self._frame_shape is None:
                                self._frame_shape = frame_shape
                                self._frame_bytes = pixels.nbytes
                            elif frame_shape != self._frame_shape:
                                raise ValueError(
                                    f"Control video frames must all decode to "
                                    f"{list(self._frame_shape)}, got {list(frame_shape)}."
                                )
                            check_decoded_bytes(len(self._raw) + pixels.nbytes)
                            self._raw.extend(raw_view)
                            self._decoded = index + 1
                            self._changed.notify_all()
                            if self._closed:
                                break
        except BaseException as error:
            with self._changed:
                self._error = error
        finally:
            with self._changed:
                self._ended = True
                self._changed.notify_all()
