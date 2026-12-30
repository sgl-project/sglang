"""Verify real SGLang optional-branch invariants used by live-update targets."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize(
    "loaded,stop,reason",
    [
        (False, None, None),
        (False, "rejected", "rejected"),
        (True, None, "failed"),
    ],
)
def test_metric_does_not_control_prefetch_cleanup(loaded, stop, reason):
    from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
        UnifiedCacheLinkerWrapper,
    )

    state = SimpleNamespace(
        lookup_future=None,
        load_future=Mock() if loaded else None,
        stop_reason=stop,
        key=[0],
        anchor_node_id=2,
        anchor_lock=3,
        component_transfers=[],
    )
    wrapper = Mock(spec=UnifiedCacheLinkerWrapper)
    wrapper.prefetches = {1: state}
    wrapper.cache = Mock()
    wrapper.metrics = Mock()
    UnifiedCacheLinkerWrapper._finish_prefetch(wrapper, 1, publish=False)
    counter = wrapper.metrics.increment_linker_prefetch_requests
    if reason:
        counter.assert_called_once_with(reason)
    else:
        counter.assert_not_called()
    wrapper._update_load.assert_called_once()
    wrapper.cache.dec_lock_ref.assert_called_once_with(2, 3)
    assert not wrapper.prefetches


def test_moe_bypass_keeps_deepseek_scores():
    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
        _use_bf16_routing_logits,
    )
    from sglang.srt.layers.moe.utils import RoutingMethodType

    for method in RoutingMethodType:
        assert _use_bf16_routing_logits(int(method)) == (
            method != RoutingMethodType.DeepSeekV3
        )


def test_prefill_respects_request_capacity_and_reserved_beam_rows():
    from sglang.srt.managers import scheduler

    owner = SimpleNamespace(
        get_admission_cap=lambda: 10,
        running_batch=SimpleNamespace(),
        req_to_token_pool=SimpleNamespace(available_size=lambda: 15),
        beam_coordinator=SimpleNamespace(
            pending_member_rows=lambda _: 2, pending_member_rows_of=lambda _: 1
        ),
    )
    apply = scheduler.Scheduler.get_num_allocatable_reqs
    assert apply(owner, 3, beam_width=3) == 4
    assert apply(owner, 3) == 7
    assert apply(owner, 9) == 1
    assert apply(owner, 10) == 0
    assert apply(owner, 11) == -1


def test_chunk_load_counts_only_tokens_beyond_prefix_and_allocation(monkeypatch):
    from sglang.srt.managers.scheduler_components import load_inquirer as loads
    from sglang.srt.observability.metrics_collector import SchedulerStats

    monkeypatch.setattr(
        loads, "current_disaggregation_mode", lambda: loads.DisaggregationMode.NULL
    )
    monkeypatch.setattr(loads, "get_lora", lambda: SimpleNamespace(enable_lora=False))
    monkeypatch.setattr(loads, "get_parallel", lambda: SimpleNamespace(dp_rank=0))
    chunk = SimpleNamespace(
        prefix_len=3, seqlen=11, kv=SimpleNamespace(kv_allocated_len=5)
    )
    stats = SimpleNamespace(get_kv_token_stats=lambda: (20, 0.2))
    inquirer = loads.SchedulerLoadInquirer(
        max_total_num_tokens=100,
        get_max_running_requests=lambda: 8,
        pool_stats_observer=SimpleNamespace(get_pool_stats=lambda: stats),
        tp_worker=None,
        token_to_kv_pool_allocator=None,
        spec_algorithm=SimpleNamespace(is_none=lambda: True),
        get_running_batch=lambda: SimpleNamespace(reqs=[]),
        get_waiting_queue=list,
        waiting_queue_prefix_matched=lambda: False,
        get_recent_cache_hit_rate=lambda: 0.0,
        get_stats=SchedulerStats,
        get_chunked_req=lambda: chunk,
        get_request_lists=dict,
        get_disagg_decode_prealloc_queue=None,
        get_disagg_prefill_bootstrap_queue=None,
        get_spec_total_num_accept_tokens=None,
        get_spec_total_num_forward_ct=None,
        get_total_prefill_uncached_tokens=lambda: 0,
        get_total_prefill_busy_us=lambda: 0,
        get_decode_moment_totals=lambda: (0,),
    )
    for prefix, allocated, expected in ((3, 5, 26), (7, 5, 24), (3, 12, 20)):
        chunk.prefix_len = prefix
        chunk.kv.kv_allocated_len = allocated
        snapshot = inquirer.get_loads()
        assert snapshot.num_total_tokens == snapshot.num_active_tokens == expected


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
