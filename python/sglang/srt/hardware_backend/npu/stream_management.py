"""Unified NPU stream management for SGLang.

Historically the NPU stream helpers were duplicated between
``hardware_backend/npu/cmo.py`` and ``hardware_backend/npu/utils.py``: each
module kept its own ``share_stream`` global, had its own wait helpers, and
created streams with slightly different device-module lookups.  This module
owns a single per-device stream registry and all stream getters/setters/waits
and stream-fork helpers.  ``cmo.py`` and ``utils.py`` re-export the public
names for backward compatibility.
"""

import threading
from typing import Any, Callable, Optional

import torch

CMO_STREAM = "cmo"
SHARE_STREAM = "share"
ROUTED_STREAM = "routed"
INDEXER_WEIGHT_STREAM = "indexer_weight"

_lock = threading.RLock()
_streams: dict[tuple[Optional[int], str], Any] = {}


def _device_module():
    """Return the active accelerator module (torch.npu on NPU hosts)."""
    if hasattr(torch, "npu"):
        return torch.npu
    return torch.get_device_module()


def _device_key(device: Optional[int] = None) -> Optional[int]:
    if device is not None:
        return int(device)
    module = _device_module()
    if hasattr(module, "current_device"):
        try:
            return int(module.current_device())
        except (RuntimeError, AssertionError):
            return None
    return None


def _key(name: str, device: Optional[int] = None) -> tuple[Optional[int], str]:
    return (_device_key(device), name)


def reset_npu_streams(device: Optional[int] = None) -> None:
    """Drop registered streams (mainly for tests and backend re-initialization)."""
    with _lock:
        if device is None:
            _streams.clear()
        else:
            key = int(device)
            for k in [k for k in _streams if k[0] == key]:
                del _streams[k]


def get_npu_stream(name: str, device: Optional[int] = None):
    """Return the stream registered for ``name`` on ``device``, or ``None``."""
    with _lock:
        return _streams.get(_key(name, device))


def set_npu_stream(name: str, stream, device: Optional[int] = None) -> None:
    """Register ``stream`` for ``name`` on ``device``."""
    with _lock:
        _streams[_key(name, device)] = stream


def get_or_create_npu_stream(name: str, device: Optional[int] = None):
    """Return the stream for ``name``, creating and registering it if needed."""
    key = _key(name, device)
    with _lock:
        stream = _streams.get(key)
        if stream is None:
            stream = _device_module().Stream()
            _streams[key] = stream
        return stream


def wait_npu_stream(name: str, device: Optional[int] = None) -> None:
    """Make the current stream wait for the named stream, if registered."""
    stream = get_npu_stream(name, device)
    if stream is not None:
        _device_module().current_stream().wait_stream(stream)


def run_on_npu_stream(
    name: str, forward_func: Callable, *args, **kwargs
):
    """Fork ``forward_func`` onto a named stream after syncing with the caller.

    The named stream waits for the caller's current stream before executing,
    so any inputs produced on the caller stream are visible.  ``forward_func``
    runs inside ``with device_module.stream(stream)``; its result is returned
    and the caller is responsible for joining via ``wait_npu_stream(name)``.
    """
    stream = get_or_create_npu_stream(name)
    stream.wait_stream(_device_module().current_stream())
    with _device_module().stream(stream):
        return forward_func(*args, **kwargs)


# --- CMO prefetch stream ---------------------------------------------------


def get_cmo_stream():
    """Return the CMO prefetch stream, or ``None`` if not created yet."""
    return get_npu_stream(CMO_STREAM)


def set_cmo_stream(stream) -> None:
    set_npu_stream(CMO_STREAM, stream)


def wait_cmo_stream() -> None:
    wait_npu_stream(CMO_STREAM)


# --- Shared / routed expert streams ----------------------------------------


def get_share_stream():
    return get_npu_stream(SHARE_STREAM)


def set_share_stream(stream) -> None:
    set_npu_stream(SHARE_STREAM, stream)


def wait_share_stream() -> None:
    wait_npu_stream(SHARE_STREAM)


def get_routed_stream():
    return get_npu_stream(ROUTED_STREAM)


def set_routed_stream(stream) -> None:
    set_npu_stream(ROUTED_STREAM, stream)


def wait_routed_stream() -> None:
    wait_npu_stream(ROUTED_STREAM)


def shared_expert_on_independent_stream(hidden_states, forward_func):
    """Legacy name from ``cmo.py`` for running shared experts on the share stream."""
    return run_on_npu_stream(SHARE_STREAM, forward_func, hidden_states)


def process_shared_expert(hidden_states, forward_func):
    """Legacy name from ``utils.py`` for running shared experts on the share stream."""
    return shared_expert_on_independent_stream(hidden_states, forward_func)


def process_routed_expert(hidden_states, topk_output, forward_func):
    return run_on_npu_stream(ROUTED_STREAM, forward_func, hidden_states, topk_output)


# --- DSA indexer weight stream ---------------------------------------------


def get_indexer_weight_stream():
    """Return the indexer weight stream, creating it lazily on first use."""
    return get_or_create_npu_stream(INDEXER_WEIGHT_STREAM)
