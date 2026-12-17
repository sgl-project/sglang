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
"""Reusable per-stream device padding buffers for ``ForwardBatch._pad_tensor_to_size``.

During DP-attention ``MAX_LEN`` padding, each step pads per-request metadata
tensors up to the largest DP replica's row count. Caching one read-only flat 1-D
device buffer per ``(stream, dtype, value)`` lets each pad reuse a contiguous
slice reshaped to ``(missing, *tensor.shape[1:])``, eliminating the per-tensor
fill kernel while keeping a single contiguous ``torch.cat`` launch.

Callers must not populate this cache while allocating inside custom/pauseable
memory pools (e.g. ``torch.cuda.use_mem_pool`` or ``torch_memory_saver.region``);
cached buffers are released on ``clear_pad_rows_cache()``.
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict

import torch
from torch.overrides import _get_current_function_mode_stack
from torch.utils._device import DeviceContext

_MAX_CACHED_BYTES = 1 << 20  # 1 MiB per buffer
_MAX_ENTRIES = 64
_UNCACHED_DEVICES = ("cpu", "meta")

_IS_FAKE_TENSOR = getattr(torch._C, "_is_fake_tensor", None)
_IS_FUNCTIONAL_TENSOR = getattr(torch, "_is_functional_tensor", None)
_LEN_PRE_DISPATCH = getattr(torch._ops, "_len_torch_dispatch_stack_pre_dispatch", None)
_LEN_FUNCTION_STACK = getattr(torch._C, "_len_torch_function_stack", None)
_LEN_DISPATCH_STACK = getattr(torch._C, "_len_torch_dispatch_stack", None)
_GET_DISPATCH_MODE = getattr(torch._C, "_get_dispatch_mode", None)
_DISPATCH_MODE_KEY = getattr(torch._C, "_TorchDispatchModeKey", None)
_FAKE_DISPATCH_KEY = getattr(_DISPATCH_MODE_KEY, "FAKE", None)
_FUNCTORCH = getattr(torch._C, "_functorch", None)
_GET_FUNCTORCH_DEPTH = getattr(_FUNCTORCH, "get_dynamic_layer_stack_depth", None)
_IS_FUNCTORCH_WRAPPED = getattr(_FUNCTORCH, "is_functorch_wrapped_tensor", None)
_IS_LEGACY_BATCHED = getattr(_FUNCTORCH, "is_legacy_batchedtensor", None)

StreamKey = tuple[str, int | None, int]
_CacheKey = tuple[StreamKey, torch.dtype, tuple[object, ...]]

_LOCK = threading.Lock()
_CACHE: OrderedDict[_CacheKey, torch.Tensor] = OrderedDict()
_GENERATION = 0


def _is_plain_int(x: object) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _is_positive_zero(value: object) -> bool:
    if isinstance(value, float):
        return value == 0.0 and math.copysign(1.0, value) > 0.0
    return isinstance(value, (bool, int)) and value == 0


def _value_key(value: bool | int | float) -> tuple[object, ...]:
    if isinstance(value, float):
        return (float, value, math.copysign(1.0, value))
    return (type(value), value)


def _alloc_fill(
    like: torch.Tensor, shape: tuple[int, ...], value: object
) -> torch.Tensor:
    if _is_positive_zero(value):
        return like.new_zeros(shape)
    return like.new_full(shape, value)


def _is_eager_plain_tensor(tensor: torch.Tensor) -> bool:
    if type(tensor) is not torch.Tensor or tensor.device.type in _UNCACHED_DEVICES:
        return False
    if (
        torch.compiler.is_compiling()
        or torch.jit.is_tracing()
        or (_LEN_DISPATCH_STACK is not None and _LEN_DISPATCH_STACK() > 0)
        or (
            _GET_DISPATCH_MODE is not None
            and _FAKE_DISPATCH_KEY is not None
            and _GET_DISPATCH_MODE(_FAKE_DISPATCH_KEY) is not None
        )
        or (_LEN_PRE_DISPATCH is not None and _LEN_PRE_DISPATCH() > 0)
        or (_GET_FUNCTORCH_DEPTH is not None and _GET_FUNCTORCH_DEPTH() > 0)
        or (
            (_LEN_FUNCTION_STACK is None or _LEN_FUNCTION_STACK() > 0)
            and any(
                type(m) is not DeviceContext for m in _get_current_function_mode_stack()
            )
        )
    ):
        return False
    if (
        tensor.ndim < 1
        or tensor.layout != torch.strided
        or tensor.is_nested
        or tensor.is_quantized
        or (_IS_FAKE_TENSOR is not None and _IS_FAKE_TENSOR(tensor))
        or (_IS_FUNCTIONAL_TENSOR is not None and _IS_FUNCTIONAL_TENSOR(tensor))
        or (_IS_FUNCTORCH_WRAPPED is not None and _IS_FUNCTORCH_WRAPPED(tensor))
        or (_IS_LEGACY_BATCHED is not None and _IS_LEGACY_BATCHED(tensor))
    ):
        return False
    return True


def _active_stream_key(device: torch.device) -> StreamKey | None:
    """Return ``(device_type, device_index, stream_id)`` if eager and not capturing."""
    module = getattr(torch, device.type, None)
    current_stream = getattr(module, "current_stream", None)
    if current_stream is None:
        return None
    is_capturing = getattr(module, "is_current_stream_capturing", None)
    device_scope = getattr(module, "device", None)

    def _query() -> StreamKey | None:
        if is_capturing is not None and bool(is_capturing()):
            return None
        used_noarg_fallback = False
        try:
            stream = current_stream(device)
        except TypeError:
            if device_scope is not None:
                return None
            used_noarg_fallback = True
            stream = current_stream()
        stream_id = getattr(stream, "stream_id", None)
        if not _is_plain_int(stream_id):
            return None
        dev_idx = getattr(stream, "device_index", None)
        if _is_plain_int(dev_idx):
            if device.index is not None and dev_idx != device.index:
                return None
            resolved_idx = dev_idx
        else:
            if used_noarg_fallback and device.index is not None:
                return None
            resolved_idx = device.index
        return (device.type, resolved_idx, stream_id)

    try:
        if device_scope is None:
            return _query()
        with device_scope(device):
            return _query()
    except (RuntimeError, AssertionError, TypeError):
        return None


def _cached_fill(
    like: torch.Tensor,
    missing: int,
    value: bool | int | float,
    stream: StreamKey,
) -> torch.Tensor | None:
    numel = missing * math.prod(like.shape[1:])
    if numel == 0:
        return like.new_empty((missing, *like.shape[1:]))
    if numel * like.element_size() > _MAX_CACHED_BYTES:
        return None
    key: _CacheKey = (stream, like.dtype, _value_key(value))
    with _LOCK:
        buf = _CACHE.get(key)
        if buf is not None and buf.numel() >= numel:
            _CACHE.move_to_end(key)
            return buf[:numel].view(missing, *like.shape[1:])
        cur = buf.numel() if buf is not None else 0
        gen = _GENERATION

    max_elems = max(1, _MAX_CACHED_BYTES // max(1, like.element_size()))
    grown = min(max_elems, max(numel, 2 * cur))
    # Allocate as a normal tensor even under inference_mode so later callers
    # outside inference_mode (including autograd-enabled tensors) can read it.
    with torch.inference_mode(False), torch.no_grad():
        fresh = _alloc_fill(like, (grown,), value)

    with _LOCK:
        if _GENERATION != gen:
            return fresh[:numel].view(missing, *like.shape[1:])
        existing = _CACHE.get(key)
        if existing is None or existing.numel() < fresh.numel():
            _CACHE[key] = fresh
            buf = fresh
        else:
            buf = existing
        _CACHE.move_to_end(key)
        while len(_CACHE) > _MAX_ENTRIES:
            _CACHE.popitem(last=False)
        return buf[:numel].view(missing, *like.shape[1:])


def pad_tensor_to_size(
    tensor: torch.Tensor,
    size: int,
    *,
    value: bool | int | float = 0,
) -> torch.Tensor:
    """Pad ``tensor`` along dim 0 to ``size`` rows filled with ``value``.

    Returns ``tensor`` unchanged when ``tensor.shape[0] == size``. For eager
    device tensors whose pad fits within ``_MAX_CACHED_BYTES``, reuses a
    per-stream read-only buffer to avoid launching a per-call fill kernel.
    """
    missing = size - tensor.shape[0]
    if missing == 0:
        return tensor
    if missing < 0:
        raise ValueError(f"cannot pad {tensor.shape[0]} rows down to {size}")
    if (
        isinstance(value, (bool, int, float))
        and not (isinstance(value, float) and math.isnan(value))
        and _is_eager_plain_tensor(tensor)
        and (stream := _active_stream_key(tensor.device)) is not None
    ):
        fill = _cached_fill(tensor, missing, value, stream)
        if fill is not None:
            return torch.cat([tensor, fill], dim=0)
    return torch.cat(
        [tensor, _alloc_fill(tensor, (missing, *tensor.shape[1:]), value)],
        dim=0,
    )


def clear_pad_rows_cache() -> int:
    """Release all cached device padding buffers and return how many were dropped."""
    global _GENERATION
    with _LOCK:
        _GENERATION += 1
        cleared = len(_CACHE)
        _CACHE.clear()
        return cleared
