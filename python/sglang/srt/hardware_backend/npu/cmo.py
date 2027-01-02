# SPDX-License-Identifier: Apache-2.0
"""CMO helpers — stream state lives in stream_management; prefetch stays here."""

import torch

from sglang.srt.hardware_backend.npu.stream_management import (
    get_cmo_stream,
    set_cmo_stream,
    wait_cmo_stream,
)

__all__ = [
    "get_cmo_stream",
    "set_cmo_stream",
    "prepare_weight_cache",
    "wait_cmo_stream",
]

# Cached once so prepare_weight_cache does not re-import on the forward hot path.
_npu_data_move_ops = None


def _get_npu_data_move_ops():
    global _npu_data_move_ops
    if _npu_data_move_ops is None:
        from sgl_kernel_npu.operators import data_move as npu_data_move_ops

        _npu_data_move_ops = npu_data_move_ops
    return _npu_data_move_ops


def prepare_weight_cache(handle, cache, PREFETCH_MAX_SIZE=1000000000):
    """
    PREFETCH_MAX_SIZE: maximum size (bytes) for each prefetch operation.
    This affects the time spent in prefetch:
        time ≈ PREFETCH_MAX_SIZE / system_bandwidth
    """
    if cache is None:
        return

    from sglang.srt.hardware_backend.npu.utils import is_npu_op_supported

    npu_data_move_ops = _get_npu_data_move_ops()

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
