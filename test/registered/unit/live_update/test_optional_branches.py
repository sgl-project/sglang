"""Verify the limits of optional request paths and isolated decisions."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sglang.srt.live_update import plan
from sglang.srt.live_update.contracts import LEGACY_ENTRIES
from sglang.srt.live_update.recorder import ProcessRole, Stage, StageRecord
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

SCHED = "srt/managers/scheduler.py"
SAMPLER = "srt/layers/sampler.py"
MOE = "srt/layers/moe/moe_runner/flashinfer_trtllm.py"
LINK = "srt/mem_cache/unified_cache/unified_cache_linker.py"


def rank(path, index=0, stages=None, **kwargs):
    return StageRecord(
        pid=10 + index,
        role=ProcessRole.RANK,
        rank=index,
        coverage_complete=True,
        loaded_files=(path,),
        functions={
            path + "::" + f: {s: () for s in ss} for f, ss in (stages or {}).items()
        },
        **kwargs,
    )


def decide(path, old, new, *records):
    return plan.plan(
        [plan.FileChange(path=path, old=old, new=new)],
        records,
        backend_certified=True,
        allow_live_runtime=True,
    )


@pytest.mark.parametrize(
    "path,caller,old",
    [
        (
            SCHED,
            "Scheduler._get_new_batch_prefill_raw",
            "class Scheduler:\n    def _coalesce_pending_tokens(self): return 1",
        ),
        (
            SAMPLER,
            "Sampler._sample_from_probs",
            "def top_k_top_p_min_p_filter_sorted_probs_torch(x): return 1",
        ),
        (
            SAMPLER,
            "Sampler._sample_from_probs",
            "def top_k_top_p_min_p_sampling_from_probs_torch(x): return 1",
        ),
    ],
)
def test_request_evidence_is_per_rank(path, caller, old):
    new = old.replace("1", "2")
    served = {caller: [Stage.SERVE]}
    first = rank(path, stages=served)
    assert (
        decide(path, old, new, first, rank(path, 1, served)).level == plan.Level.RUNTIME
    )
    for other in (
        rank(path, 1),
        rank(path, 1, served, live_entries={}),
        rank(path, 1, {caller: [Stage.SERVE, Stage.WEIGHTS]}),
    ):
        assert not decide(path, old, new, first, other).live_eligible


def test_preserve_graph_and_weight_evidence():
    symbol = "Scheduler._coalesce_pending_tokens"
    old = f"class Scheduler:\n    def {symbol.split('.')[1]}(self): return 1"
    new = old.replace("1", "2")
    for stage in (Stage.GRAPHS, Stage.WEIGHTS):
        record = rank(
            SCHED,
            stages={
                "Scheduler._get_new_batch_prefill_raw": [Stage.SERVE],
                symbol: [stage],
            },
        )
        result = decide(SCHED, old, new, record)
        if stage == Stage.GRAPHS:
            assert result.rebuild_graphs
        else:
            assert not result.live_eligible


@pytest.mark.parametrize(
    "path,old,ok,bad",
    [
        (
            SCHED,
            "class Scheduler:\n    def _coalesce_pending_tokens(self): return min(1,2)",
            "min(1,2) + 1",
            "self.tree_cache.min(1,2)",
        ),
        (
            SAMPLER,
            "def top_k_top_p_min_p_filter_sorted_probs_torch(top_ps): return 0",
            "1",
            "torch.manual_seed(0)",
        ),
        (
            MOE,
            "def _use_bf16_routing_logits(routing_method): return True",
            "routing_method != RoutingMethodType.DeepSeekV3",
            "routing_method.other",
        ),
        (
            LINK,
            "class UnifiedCacheLinkerWrapper:\n    @staticmethod\n    def _count_prefetch(load_started,stopped): return True",
            "load_started or stopped",
            "hidden(load_started)",
        ),
    ],
)
def test_optional_path_cannot_add_dispatch(path, old, ok, bad):
    record = rank(
        path,
        stages={
            "Sampler._sample_from_probs": [Stage.SERVE],
            "Scheduler._get_new_batch_prefill_raw": [Stage.SERVE],
        },
        live_entries=dict(LEGACY_ENTRIES),
    )
    prefix = old.split("return ")[0] + "return "
    result = decide(path, old, prefix + ok, record)
    if path == LINK:
        assert not result.live_eligible
    else:
        assert result.live_eligible and result.rebuild_graphs == (path == MOE)
    assert not decide(path, old, prefix + bad, record).live_eligible
    assert not decide(path, old, prefix + ok, record, rank("other.py", 1)).live_eligible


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


def test_three_forward_grants_without_runtime_prefetch():
    for name in ("_defer_bias", "_skip_redundant_copies", "_use_bf16_routing_logits"):
        entries = [entry for key, entry in LEGACY_ENTRIES.items() if key.endswith(name)]
        assert len(entries) == 1 and entries[0].mode == "forward"
    assert not any(key.endswith("_count_prefetch") for key in LEGACY_ENTRIES)


def test_moe_bypass_keeps_deepseek_scores():
    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
        _use_bf16_routing_logits,
    )
    from sglang.srt.layers.moe.utils import RoutingMethodType

    for method in RoutingMethodType:
        assert _use_bf16_routing_logits(int(method)) == (
            method != RoutingMethodType.DeepSeekV3
        )


@pytest.mark.parametrize(
    "path, name, args",
    [
        (SCHED, "_prefill_slot_limit", "available, running"),
        (
            "srt/managers/scheduler_components/load_inquirer.py",
            "_unaccounted_chunk_tokens",
            "prefix, allocated, length",
        ),
    ],
)
def test_bounded_integer_policies_require_exact_grants(path, name, args):
    key = path + "::" + name
    src = f"def {name}({args}): return "
    first = args.split(",")[0]
    policy = LEGACY_ENTRIES[key]
    assert policy.profile == "bounded_int"
    old = src + first
    updated = src + f"1 if {first}>1 else {first}"
    a = rank(path, live_entries={key: policy})
    b = rank(path, 1, live_entries={key: policy})
    assert decide(path, old, updated, a, b).level == plan.Level.RUNTIME
    assert not decide(path, old, updated, a, rank(path, 1)).live_eligible
    assert not decide(
        path, old, updated, a, rank(path, 1, live_entries={})
    ).live_eligible
    for expr in (
        "unknown()",
        f"{first}.cache",
        f"{first}[0]",
        "True",
        "limit",
        "1 << 4",
        "3.0",
        "1 / 0",
    ):
        assert not decide(path, old, src + expr, a, b).live_eligible


def test_candidate_can_only_reduce_a_positive_admission_budget(monkeypatch):
    from types import SimpleNamespace as NS

    from sglang.srt.managers import scheduler

    owner = NS(
        live_update_adapter=object(),
        get_admission_cap=lambda: 10,
        running_batch=NS(),
        req_to_token_pool=NS(available_size=lambda: 15),
        beam_coordinator=NS(
            pending_member_rows=lambda _: 2, pending_member_rows_of=lambda _: 1
        ),
    )
    apply = scheduler.Scheduler.get_num_allocatable_reqs
    assert apply(owner, 3, beam_width=3) == 4
    monkeypatch.setattr(scheduler, "_prefill_slot_limit", lambda a, b: 10**6)
    assert apply(owner, 3, beam_width=3) == 4
    monkeypatch.setattr(scheduler, "_prefill_slot_limit", lambda a, b: -5)
    assert apply(owner, 3, beam_width=3) == 1
    assert apply(owner, 10) == 0
    assert apply(owner, 11) == -1


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
