from sgl_kernel_npu.operators import data_move as npu_data_move_ops

from sglang.srt.hardware_backend.npu.stream_management import (
    CMO_STREAM,
    get_cmo_stream,
    get_share_stream,
    set_cmo_stream,
    set_share_stream,
    shared_expert_on_independent_stream,
    use_npu_stream,
    wait_cmo_stream,
    wait_share_stream,
)

# Preserve the public helpers historically imported from this module.
__all__ = [
    "CMO_STREAM",
    "get_cmo_stream",
    "get_share_stream",
    "prepare_weight_cache",
    "set_cmo_stream",
    "set_share_stream",
    "shared_expert_on_independent_stream",
    "use_npu_stream",
    "wait_cmo_stream",
    "wait_share_stream",
]


def prepare_weight_cache(handle, cache, PREFETCH_MAX_SIZE=1000000000):
    """
    PREFETCH_MAX_SIZE: maximum size (bytes) for each prefetch operation.
    This affects the time spent in prefetch:
        time ≈ PREFETCH_MAX_SIZE / system_bandwidth
    """
    if cache is None or (isinstance(cache, list) and not cache):
        return

    from sglang.srt.hardware_backend.npu.utils import is_npu_op_supported

    if not is_npu_op_supported(npu_data_move_ops.prefetch):
        return

    with use_npu_stream(CMO_STREAM):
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
