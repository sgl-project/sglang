import torch
from sgl_kernel_npu.operators import data_move as npu_data_move_ops

from sglang.srt.hardware_backend.npu.stream_management import (
    CMO_STREAM,
    get_cmo_stream,
    get_or_create_npu_stream,
    get_share_stream,
    set_cmo_stream,
    set_share_stream,
    shared_expert_on_independent_stream,
    wait_cmo_stream,
    wait_share_stream,
)

__all__ = [
    "get_cmo_stream",
    "set_cmo_stream",
    "wait_cmo_stream",
    "get_share_stream",
    "set_share_stream",
    "wait_share_stream",
    "shared_expert_on_independent_stream",
    "prepare_weight_cache",
]


def __getattr__(name):
    # Backward compatibility for legacy module-level stream globals.
    if name == "cmo_stream":
        return get_cmo_stream()
    if name == "share_stream":
        return get_share_stream()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def prepare_weight_cache(handle, cache, PREFETCH_MAX_SIZE=1000000000):
    """
    PREFETCH_MAX_SIZE: maximum size (bytes) for each prefetch operation.
    This affects the time spent in prefetch:
        time ≈ PREFETCH_MAX_SIZE / system_bandwidth
    """
    if cache is None:
        return

    from sglang.srt.hardware_backend.npu.utils import is_npu_op_supported

    if not is_npu_op_supported(npu_data_move_ops.prefetch):
        return

    stream = get_cmo_stream()
    if stream is None:
        stream = get_or_create_npu_stream(CMO_STREAM)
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
