"""Bounded DCP runtime headroom for the packed read and gather prefetch."""

from sglang.srt.hardware_backend.npu.dcp_extend_gather import (
    DCP_EXTEND_GATHER_PIECE_ROWS,
)
from sglang.srt.runtime_context import get_parallel


def runtime_gather_reserve_bytes(
    model,
    tokens,
    *,
    context_tokens=0,
    kv_element_size=2,
    page_size=128,
    prefill_requests=1,
    total_context_tokens=None,
):
    """Device bytes the DCP extend gather needs beyond the KV pool, so the
    pool sizing leaves them free. The caller gates on DCP enabled.
    """
    row_bytes = 0
    prefix_row_bytes = 0
    for layer in model.modules():
        # Prepared projection rings are already resident in the free-memory sample.
        projection = getattr(layer, "w_vc_qrep", None)
        if projection is None:
            projection = getattr(layer, "w_vc_stream_shard", None)
        if projection is None:
            projection = getattr(layer, "w_vc", None)
        if projection is not None and getattr(layer, "use_dsa", False):
            hidden = layer.o_proj.output_size
            row_bytes = max(row_bytes, 2 * tokens * hidden * projection.element_size())
            prefix_row_bytes = max(
                prefix_row_bytes,
                (layer.kv_lora_rank + layer.qk_rope_head_dim) * kv_element_size,
            )
    if not prefix_row_bytes or not context_tokens:
        return 0
    parallel = get_parallel()
    # The two packed slots and the position-ordered fallback use distinct
    # cache keys, so all three outputs and fallback scratch can stay resident.
    dcp_size = parallel.dcp_size
    cycle = page_size * dcp_size
    padded_context = context_tokens + page_size * (dcp_size - 1)
    local_rows = ((context_tokens + cycle - 1) // cycle) * page_size
    fallback_rows = prefill_requests * context_tokens
    if total_context_tokens is not None:
        fallback_rows = min(fallback_rows, total_context_tokens)
    padded_fallback = fallback_rows + prefill_requests * page_size * (dcp_size - 1)
    fallback_piece_rows = min(padded_fallback, max(cycle, DCP_EXTEND_GATHER_PIECE_ROWS))
    prefix_bytes = (
        2 * padded_context + fallback_rows + fallback_piece_rows + tokens
    ) * prefix_row_bytes
    fallback_local_rows = (padded_fallback + dcp_size - 1) // dcp_size
    local_sends = 4 * max(local_rows, fallback_local_rows) * prefix_row_bytes
    # Native EP kernels also need non-Torch memory.
    native_headroom = (1 << 30) if parallel.moe_ep_size > 1 else 0
    return row_bytes + prefix_bytes + local_sends + native_headroom
