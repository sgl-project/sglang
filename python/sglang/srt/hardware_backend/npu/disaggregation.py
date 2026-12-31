"""PD adapters for NPU token KV and replicated indexer state."""

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.utils import remap_draft_layer_ids


def _merge_draft_into_tail_halves(target: list, draft: list) -> list:
    """Insert draft tail entries at the tail of each half of a tail list.

    The DSA_TAIL send pairs entries positionally through a [start, end)
    layer window with two equal halves (slice_dsa_tail_dst_ptrs_for_pp), so
    the draft entries must sit at the same in-half offset on both sides.
    Appending them as a third block would shift the score half and break
    prefill sides that report fewer target layers (layer split, PP).
    """
    target_half = len(target) // 2
    draft_half = len(draft) // 2
    return (
        target[:target_half]
        + draft[:draft_half]
        + target[target_half:]
        + draft[draft_half:]
    )


def register_npu_indexer_state(add, pool, draft_pool, total_kv_layers):
    """Register replicated index-K, scales and request tails beside token KV."""
    from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMLATokenToKVPool

    if pool.index_head_dim is None:
        return
    ptrs, lens, item_lens, layer_ids = [], [], [], []
    if not pool.pd_index_k_with_kv:
        ptrs, lens, item_lens = pool.get_state_buf_infos()
        layer_ids = pool.get_state_layer_ids()
    tail_ptrs, tail_lens, tail_items = pool.get_compress_tail_buf_infos()
    if draft_pool is not None:
        draft_pool = draft_pool.layer_router.wrapped_view() or draft_pool
        if (
            isinstance(draft_pool, NPUMLATokenToKVPool)
            and draft_pool.index_head_dim is not None
        ):
            draft_ptrs, draft_lens, draft_items = draft_pool.get_state_buf_infos()
            ptrs += draft_ptrs
            lens += draft_lens
            item_lens += draft_items
            layer_ids += remap_draft_layer_ids(
                draft_pool.get_state_layer_ids(), total_kv_layers
            )
            draft_ptrs, draft_lens, draft_items = (
                draft_pool.get_compress_tail_buf_infos()
            )
            tail_ptrs = _merge_draft_into_tail_halves(tail_ptrs, draft_ptrs)
            tail_lens = _merge_draft_into_tail_halves(tail_lens, draft_lens)
            tail_items = _merge_draft_into_tail_halves(tail_items, draft_items)
    if ptrs or not pool.pd_index_k_with_kv:
        add(StateType.DSA, ptrs, lens, item_lens, layer_ids=layer_ids)
    # A compress pool always carries the DSA_TAIL component: a layer-split
    # rank owning no DSA layers reports an empty list, and the component
    # still has to occupy its wire slot (check_state_wire pairs entries by
    # position).
    if tail_ptrs or pool.kpool_use_compress:
        add(StateType.DSA_TAIL, tail_ptrs, tail_lens, tail_items)
