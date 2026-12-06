# SPDX-License-Identifier: Apache-2.0
"""Centralized NPU stream management for SGLang hardware backend.

Streams are stored on ``RuntimeContext.resources.streams`` (named slots),
not module-level globals.
"""

from __future__ import annotations

import torch

from sglang.srt.runtime_context import get_context

_STREAM_CMO = "npu_cmo"
_STREAM_SHARE = "npu_share"
_STREAM_INDEXER_WEIGHT = "npu_indexer_weight"


def _device_module():
    return torch.get_device_module()


def _streams() -> dict:
    return get_context().resources.streams


# --- CMO (cache management / weight prefetch) streams ---


def get_cmo_stream():
    """Return the CMO prefetch stream, or None if not initialized."""
    return _streams().get(_STREAM_CMO)


def set_cmo_stream(stream):
    return get_context().set_stream(_STREAM_CMO, stream)


def prepare_weight_cache(handle, cache, PREFETCH_MAX_SIZE=1000000000):
    """Prefetch weight tensors on a dedicated stream for overlap with compute."""
    if cache is None:
        return

    from sgl_kernel_npu.operators import data_move as npu_data_move_ops

    from sglang.srt.hardware_backend.npu.utils import is_npu_op_supported

    if not is_npu_op_supported(npu_data_move_ops.prefetch):
        return

    stream = get_cmo_stream()
    if stream is None:
        stream = torch.npu.Stream()
        set_cmo_stream(stream)
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        if isinstance(cache, list):
            for weight in cache:
                npu_data_move_ops.prefetch(
                    weight,
                    handle,
                    PREFETCH_MAX_SIZE,
                )
        else:
            npu_data_move_ops.prefetch(
                cache,
                handle,
                PREFETCH_MAX_SIZE,
            )


def wait_cmo_stream():
    stream = get_cmo_stream()
    if stream is not None:
        torch.npu.current_stream().wait_stream(stream)


# --- Shared expert streams ---


def get_share_stream():
    return _streams().get(_STREAM_SHARE)


def set_share_stream(stream):
    return get_context().set_stream(_STREAM_SHARE, stream)


def wait_share_stream():
    stream = get_share_stream()
    if stream is not None:
        _device_module().current_stream().wait_stream(stream)


def process_shared_expert(hidden_states, forward_func):
    stream = get_share_stream()
    dev = _device_module()
    if stream is None:
        stream = dev.Stream()
        set_share_stream(stream)
    stream.wait_stream(dev.current_stream())
    with dev.stream(stream):
        return forward_func(hidden_states)


# Backward-compatible alias used by qwen2_moe
shared_expert_on_independent_stream = process_shared_expert


# --- Indexer weight stream (DSA) ---


def get_indexer_weight_stream():
    stream = _streams().get(_STREAM_INDEXER_WEIGHT)
    if stream is None:
        stream = torch.npu.Stream()
        get_context().set_stream(_STREAM_INDEXER_WEIGHT, stream)
    return stream


def clear_npu_streams_for_test() -> None:
    """Drop NPU named streams from RuntimeContext (unit tests only)."""
    streams = _streams()
    for name in (_STREAM_CMO, _STREAM_SHARE, _STREAM_INDEXER_WEIGHT):
        streams.pop(name, None)
