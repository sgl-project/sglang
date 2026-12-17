# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Reusable per-stream device padding rows for DP-attention batch padding.

During DP-attention ``MAX_LEN`` padding, each decode step pads per-request
metadata tensors (``input_ids``, ``positions``, ``seq_lens``,
``req_pool_indices``, ``out_cache_loc``, etc.) up to the largest DP replica's
row count. Allocating and filling a fresh padding tensor with ``new_zeros`` /
``new_full`` launches a fill kernel on every tensor on every step.

Because the padding values are constant, caching one read-only device buffer
per ``(stream, dtype, row_shape, value)`` lets each pad reuse a prefix slice
and launch only ``torch.cat``. Buffers are scoped per stream so no reader on
another stream can observe an unfilled buffer, bounded by an LRU cap, and
excluded from wide activation rows, large prefill pads, tracing/compilation,
dispatch modes, and stream capture.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable
from functools import lru_cache
from typing import TypeVar

import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode

# Rows wider than this (e.g., hidden-state embeddings) use the normal path so
# the cache never retains activation-sized buffers.
_MAX_CACHED_ROW_NUMEL = 16
# Pads longer than this (large prefill chunks) are not cached.
_MAX_CACHED_PAD_ROWS = 8192
_MAX_FILLS = 64
_UNCACHED_DEVICE_TYPES = ("cpu", "meta")

StreamKey = tuple[str, int | None, int]
_T = TypeVar("_T")


def _on_device(device: torch.device, fn: Callable[[], _T]) -> _T:
    """Invoke ``fn()`` with ``device`` active so per-device queries target it."""
    module = getattr(torch, device.type, None)
    device_scope = getattr(module, "device", None)
    if device_scope is None:
        return fn()
    with device_scope(device):
        return fn()


def current_stream_key(device: torch.device) -> StreamKey | None:
    """Return ``(device.type, device.index, stream_id)`` or ``None``."""
    module = getattr(torch, device.type, None)
    current_stream = getattr(module, "current_stream", None)
    if current_stream is None:
        return None
    try:
        stream = _on_device(device, lambda: current_stream(device))
    except RuntimeError:
        return None
    stream_id = getattr(stream, "stream_id", None)
    if not isinstance(stream_id, int):
        return None
    return (device.type, device.index, stream_id)


def _stream_is_capturing(device: torch.device) -> bool:
    """Whether ``device``'s current stream is capturing; ``True`` if unknown."""
    module = getattr(torch, device.type, None)
    is_capturing = getattr(module, "is_current_stream_capturing", None)
    if is_capturing is None:
        return False
    try:
        return bool(_on_device(device, is_capturing))
    except RuntimeError:
        return True


def _value_key(value: bool | int | float) -> tuple[object, ...]:
    # Distinguish 1, 1.0, and True, and keep -0.0 distinct from +0.0.
    if isinstance(value, float):
        return (float, value, math.copysign(1.0, value))
    return (type(value), value)


def admit(like: torch.Tensor, value: object = 0) -> StreamKey | None:
    """Return the active stream key if ``like`` may pad from a cached buffer.

    Only plain strided eager device tensors with narrow rows, padded with a
    non-NaN scalar outside compilation, tracing, Python dispatch modes, and
    stream capture, on a device whose current stream can be identified, are
    admitted.
    """
    if type(like) is not torch.Tensor or like.device.type in _UNCACHED_DEVICE_TYPES:
        return None
    if like.ndim < 1 or like.layout != torch.strided:
        return None
    if not isinstance(value, (bool, int, float)) or (
        isinstance(value, float) and math.isnan(value)
    ):
        return None
    if math.prod(like.shape[1:]) > _MAX_CACHED_ROW_NUMEL:
        return None
    if (
        torch.compiler.is_compiling()
        or torch.jit.is_tracing()
        or _get_current_dispatch_mode() is not None
        or _stream_is_capturing(like.device)
    ):
        return None
    return current_stream_key(like.device)


class PadRows:
    """Bounded per-stream LRU cache of constant-filled device padding buffers."""

    def __init__(self) -> None:
        self._fills: OrderedDict[tuple[object, ...], torch.Tensor] = OrderedDict()

    @staticmethod
    def cacheable(like: torch.Tensor, value: object = 0) -> bool:
        return admit(like, value) is not None

    def clear(self) -> None:
        self._fills.clear()

    def rows(
        self,
        like: torch.Tensor,
        count: int,
        value: bool | int | float,
        stream: object = None,
    ) -> torch.Tensor:
        """Return a read-only ``(count, *like.shape[1:])`` view filled with ``value``."""
        if count < 0:
            raise ValueError(f"pad row count must be non-negative, got {count}")
        if count > _MAX_CACHED_PAD_ROWS:
            return like.new_full((count, *like.shape[1:]), value)
        if stream is None:
            stream = current_stream_key(like.device) or (
                like.device.type,
                like.device.index,
                None,
            )
        key = (stream, like.dtype, tuple(like.shape[1:]), _value_key(value))
        fill = self._fills.get(key)
        if fill is None or fill.shape[0] < count:
            # Replacing a smaller buffer is stream-safe: any prior reader ran on
            # this same stream, so the device allocator reuses it only afterward.
            grown = min(
                _MAX_CACHED_PAD_ROWS,
                max(count, 2 * fill.shape[0] if fill is not None else count),
            )
            # Allocate as a normal tensor even under inference_mode so later
            # callers outside inference_mode can read the cached slice safely.
            with torch.inference_mode(False), torch.no_grad():
                fill = like.new_full((grown, *like.shape[1:]), value)
            self._fills[key] = fill
            while len(self._fills) > _MAX_FILLS:
                self._fills.popitem(last=False)
        self._fills.move_to_end(key)
        return fill[:count]

    def pad(
        self,
        tensor: torch.Tensor,
        size: int,
        value: bool | int | float,
        stream: object = None,
    ) -> torch.Tensor:
        """Extend ``tensor`` along dim 0 to ``size`` rows filled with ``value``."""
        missing = size - tensor.shape[0]
        if missing < 0:
            raise ValueError(f"cannot pad {tensor.shape[0]} rows down to {size}")
        if missing == 0:
            return tensor
        return torch.cat([tensor, self.rows(tensor, missing, value, stream)], dim=0)


@lru_cache(maxsize=1)
def pad_rows() -> PadRows:
    return PadRows()


def clear_pad_rows_cache() -> None:
    """Release all cached device padding buffers."""
    pad_rows().clear()
