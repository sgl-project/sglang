"""Packed MTP discovery and host-state transfer regressions without model weights."""

import sys
from types import SimpleNamespace

import pytest

from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
from sglang.srt.speculative import base_spec_worker as spec
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _kv_pool(state_pool):
    """A KV pool whose router binds ``state_pool`` as the recurrent state."""
    return SimpleNamespace(
        layer_router=SimpleNamespace(part_view=lambda part: state_pool),
        state_pool=state_pool,
    )


def _worker(monkeypatch, draft_config, target_pool, draft_pools):
    monkeypatch.setattr(
        spec, "get_memory", lambda: SimpleNamespace(enable_hierarchical_cache=True)
    )
    target = SimpleNamespace(
        spec_algorithm=SpeculativeAlgorithm.EAGLE,
        token_to_kv_pool=_kv_pool(target_pool),
    )
    runners = tuple(
        SimpleNamespace(
            model_config=draft_config,
            token_to_kv_pool=_kv_pool(pool),
            runner_ids=SimpleNamespace(is_fused_draft=False),
        )
        for pool in draft_pools
    )
    worker = SimpleNamespace(
        target_worker=SimpleNamespace(model_runner=target),
        _draft_model_runners=lambda: runners,
    )
    return worker, target, runners


@pytest.mark.parametrize("has_state", [False, True])
def test_shared_target_state_is_not_packed_twice(monkeypatch, has_state):
    pool = object() if has_state else None
    worker, target, _ = _worker(
        monkeypatch, SimpleNamespace(num_nextn_predict_layers=3), pool, (pool,) * 3
    )
    target.mtp_draft_mamba_pools = (object(),)
    plan = spec.BaseSpecWorker._build_hicache_draft_plan(worker)
    assert plan.mode == spec.HiCacheDraftMode.PACKED
    assert target.mtp_draft_mamba_pools == ()


def _dsv4_pool_stub(swa_row_bytes):
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

    pool = DeepSeekV4TokenToKVPool.__new__(DeepSeekV4TokenToKVPool)
    pool.swa_kv_pool = SimpleNamespace(
        paged_buffer_info=lambda: SimpleNamespace(page_bytes=swa_row_bytes)
    )
    pool.layer_router = SimpleNamespace(part_view=lambda part: None)
    return pool


@pytest.mark.parametrize(
    "draft_row_bytes, expected_mode",
    [
        (544 * 128, spec.HiCacheDraftMode.PACKED),
        # A V4 DSpark draft under a V4.1 target keeps 608 B rows.
        (608 * 128, spec.HiCacheDraftMode.SIDECAR),
    ],
)
def test_dspark_draft_swa_rows_decide_the_hicache_layout(
    monkeypatch, draft_row_bytes, expected_mode
):
    target_pool = _dsv4_pool_stub(544 * 128)
    draft_pool = _dsv4_pool_stub(draft_row_bytes)
    monkeypatch.setattr(spec, "_can_pack_hicache_mtp", lambda *_: True)
    monkeypatch.setattr(
        spec,
        "get_memory",
        lambda: SimpleNamespace(
            enable_hierarchical_cache=True,
            enable_unified_cache_external_linker=False,
        ),
    )
    target = SimpleNamespace(spec_algorithm=None, token_to_kv_pool=target_pool)
    runner = SimpleNamespace(
        model_config=SimpleNamespace(num_nextn_predict_layers=0),
        token_to_kv_pool=draft_pool,
        runner_ids=SimpleNamespace(is_fused_draft=False),
    )
    worker = SimpleNamespace(
        target_worker=SimpleNamespace(model_runner=target),
        _draft_model_runners=lambda: (runner,),
    )

    plan = spec.BaseSpecWorker._build_hicache_draft_plan(worker)

    assert plan.mode == expected_mode
    if expected_mode == spec.HiCacheDraftMode.PACKED:
        assert target.mtp_draft_device_pools == (draft_pool,)
    else:
        assert plan.device_pools == (draft_pool,)
        assert target.mtp_draft_device_pools == ()


def test_linker_only_keeps_packed_for_differing_draft_rows(monkeypatch):
    target_pool = _dsv4_pool_stub(544 * 128)
    draft_pool = _dsv4_pool_stub(608 * 128)
    monkeypatch.setattr(spec, "_can_pack_hicache_mtp", lambda *_: True)
    monkeypatch.setattr(
        spec,
        "get_memory",
        lambda: SimpleNamespace(
            enable_hierarchical_cache=False,
            enable_unified_cache_external_linker=True,
        ),
    )
    monkeypatch.setattr(
        spec,
        "get_disagg",
        lambda: SimpleNamespace(disaggregation_decode_retraction_backup=None),
    )
    target = SimpleNamespace(spec_algorithm=None, token_to_kv_pool=target_pool)
    runner = SimpleNamespace(
        model_config=SimpleNamespace(num_nextn_predict_layers=0),
        token_to_kv_pool=draft_pool,
        runner_ids=SimpleNamespace(is_fused_draft=False),
    )
    worker = SimpleNamespace(
        target_worker=SimpleNamespace(model_runner=target),
        _draft_model_runners=lambda: (runner,),
    )

    plan = spec.BaseSpecWorker._build_hicache_draft_plan(worker)

    assert plan.mode == spec.HiCacheDraftMode.PACKED
    assert target.mtp_draft_device_pools == (draft_pool,)


@pytest.mark.parametrize("missing_target", [False, True])
def test_separate_state_requires_compatible_slot_ownership(monkeypatch, missing_target):
    target_pool = None if missing_target else object()
    pools = (object(),) * 3 if missing_target else (object(), target_pool, object())
    worker, _, _ = _worker(
        monkeypatch, SimpleNamespace(num_nextn_predict_layers=3), target_pool, pools
    )
    with pytest.raises(AssertionError, match="target Mamba slot|separate state"):
        spec.BaseSpecWorker._build_hicache_draft_plan(worker)


def _dsa_draft_worker(monkeypatch, *, nextn_layers, dcp_replicated, dcp_size=4):
    monkeypatch.setattr(
        spec, "get_parallel", lambda: SimpleNamespace(attn_dcp_size=dcp_size)
    )
    worker, _, runners = _worker(
        monkeypatch,
        SimpleNamespace(num_nextn_predict_layers=nextn_layers),
        None,
        (None,),
    )
    monkeypatch.setattr(
        spec,
        "get_memory",
        lambda: SimpleNamespace(
            enable_hierarchical_cache=True, enable_unified_cache_external_linker=False
        ),
    )
    pool = DSATokenToKVPool.__new__(DSATokenToKVPool)
    pool.dcp_replicated = dcp_replicated
    runners[0].token_to_kv_pool = pool
    return worker


@pytest.mark.parametrize(
    "nextn_layers, dcp_replicated, error",
    [
        (1, True, "replicated across the DCP group"),
        (0, False, "DCP-sharded"),
    ],
)
def test_dcp_rejects_a_dsa_draft_layout_the_plan_would_misread(
    monkeypatch, nextn_layers, dcp_replicated, error
):
    worker = _dsa_draft_worker(
        monkeypatch, nextn_layers=nextn_layers, dcp_replicated=dcp_replicated
    )
    with pytest.raises(NotImplementedError, match=error):
        spec.BaseSpecWorker._build_hicache_draft_plan(worker)


if __name__ == "__main__":
    args = [arg for arg in sys.argv[1:] if arg != "-f"]
    raise SystemExit(pytest.main([__file__, "-v", "-x", *args]))
