"""Repoint existing attention groups, leaving weights, EP and KV storage fixed."""

from sglang.srt.disaggregation.role_switch.local.role_switch_config import (
    local_role_switch_enabled,
)
from sglang.srt.runtime_context import get_disagg, get_parallel


def _set_cp_strategy(*, enable_prefill_cp, cp_size, cp_strategy):
    from sglang.srt.layers.cp.base import init_cp_strategy

    init_cp_strategy(
        enable_prefill_cp=enable_prefill_cp, cp_size=cp_size, cp_strategy=cp_strategy
    )


def _repoint_parallel_width_for_role_switch(new_role, scheduler):
    parallel = get_parallel()
    saved = getattr(scheduler, "_pd_saved_cp_topology", None)
    if new_role == "decode":
        if saved is None:
            scheduler._pd_saved_cp_topology = dict(
                attn_cp_size=parallel.attn_cp_size,
                attn_cp_rank=parallel.attn_cp_rank,
                attn_cp_group=parallel.attn_cp_group,
                cp_strategy=parallel.cp_strategy,
            )
        parallel.override_permanently(
            attn_cp_size=1,
            attn_cp_rank=0,
            attn_cp_group=None,
            attn_dp_size=parallel.tp_size // max(1, parallel.attn_tp_size),
            attn_dp_rank=parallel.tp_rank // max(1, parallel.attn_tp_size),
        )
        _set_cp_strategy(enable_prefill_cp=False, cp_size=1, cp_strategy="zigzag")
        return 1
    saved = saved or dict(
        attn_cp_size=parallel.attn_cp_size,
        attn_cp_rank=parallel.attn_cp_rank,
        attn_cp_group=parallel.attn_cp_group,
        cp_strategy=parallel.cp_strategy,
    )
    parallel.override_permanently(
        attn_cp_size=saved["attn_cp_size"],
        attn_cp_rank=saved["attn_cp_rank"],
        attn_cp_group=saved["attn_cp_group"],
        attn_dp_size=1,
        attn_dp_rank=0,
    )
    _set_cp_strategy(
        enable_prefill_cp=saved["attn_cp_size"] > 1,
        cp_size=saved["attn_cp_size"],
        cp_strategy=saved["cp_strategy"] or "zigzag",
    )
    return max(1, saved["attn_cp_size"])


def relayout_kv_shard_for_role_switch(allocator, new_role, scheduler=None):
    if not local_role_switch_enabled():
        return
    from sglang.srt.mem_cache.allocator.page_interleave import (
        PageInterleavePoolAllocator,
    )

    if isinstance(allocator, PageInterleavePoolAllocator):
        raise RuntimeError("Local role switching does not support page-interleave KV")
    _repoint_parallel_width_for_role_switch(new_role, scheduler)


def shard_group(original, use_mla_backend):
    if not local_role_switch_enabled():
        return original(use_mla_backend)
    parallel = get_parallel()
    return (
        parallel.attn_tp_group
        if get_disagg().disaggregation_mode == "decode"
        else parallel.attn_cp_group
    )
