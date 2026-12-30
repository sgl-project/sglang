"""Fault-tolerance configuration and EP fault detection."""

from typing import Optional

from sglang.srt.runtime_context import get_context


def is_fault_tolerance_enabled() -> bool:
    """Return False until exec configuration is published, then its FT flag."""
    context = get_context()
    if not context.is_config_namespace_published("exec"):
        return False
    return context.config_bag("exec").features.enable_fault_tolerance


def get_ft_strategy() -> Optional[str]:
    from sglang.srt.runtime_context import get_exec

    if not is_fault_tolerance_enabled():
        return None
    return get_exec().features.fault_tolerance_on_error_strategy


def make_ft_recovery_update(ranks_to_recover: list[int]):
    if get_ft_strategy() != "continue":
        return None

    from sglang.srt.elastic_ep.topology import (
        attn_replica_size,
        physical_ep_rank_to_dp_rank,
    )
    from sglang.srt.managers.io_struct import FaultToleranceDPRecoveredOutput

    width = attn_replica_size()
    return FaultToleranceDPRecoveredOutput(
        dp_ranks=sorted(
            {physical_ep_rank_to_dp_rank(r, width) for r in ranks_to_recover}
        )
    )


def poll_ft_rank_faults(state, buffer_cls) -> None:
    """Fold transport faults into the existing post-forward mask check on device."""
    from sglang.srt.utils.device import is_device_stream_capturing

    ep = buffer_cls._state()
    if ep.buffer is None or is_device_stream_capturing(state.active_ranks.device):
        return
    if ep.mask_buffer is None:
        ep.mask_buffer = state.active_ranks.new_empty(ep.buffer.group_size)
    ep.buffer.query_mask_buffer(ep.mask_buffer)
    # Never reactivate a slot removed by a previous FT scale-down.
    n = state.effective_ep_size
    state.active_ranks[:n].masked_fill_(ep.mask_buffer[:n].bool(), 0)
