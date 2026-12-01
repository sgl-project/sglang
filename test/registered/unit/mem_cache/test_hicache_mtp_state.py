"""Packed MTP discovery and host-state transfer regressions without model weights."""

import sys
from types import SimpleNamespace

import pytest

from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler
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


def _worker(monkeypatch, draft_config, target_pool, draft_pools, *, fused=False):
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
            runner_ids=SimpleNamespace(is_fused_draft=fused),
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


def _fused_plan(monkeypatch, *, backend=None, nextn=True, algorithm="EAGLE"):
    """The plan for draft runners whose KV the binder fused into the target."""
    draft_config = SimpleNamespace(
        num_nextn_predict_layers=1 if nextn else None,
        hf_config=SimpleNamespace(architectures=["DraftForCausalLM"]),
    )
    worker, target, runners = _worker(
        monkeypatch, draft_config, None, (None, None), fused=True
    )
    monkeypatch.setattr(
        spec,
        "get_memory",
        lambda: SimpleNamespace(
            enable_hierarchical_cache=True, hicache_storage_backend=backend
        ),
    )
    target.spec_algorithm = SpeculativeAlgorithm.from_string(algorithm)
    target.kv_cache_configurator = SimpleNamespace()
    return spec.BaseSpecWorker._build_hicache_draft_plan(worker), target, runners


def test_whole_entries_carry_a_fused_draft(monkeypatch):
    """A host pool of whole entries copies the draft's rows with them: the plan
    backs up nothing of its own, once the shared check passes. Packed layers would
    be a second copy of the same bytes."""
    for backend in (None, "file", "mori"):
        checks = []
        monkeypatch.setattr(
            hybrid_pool_assembler,
            "validate_fused_hicache_draft",
            lambda **kwargs: checks.append(kwargs),
        )
        plan, target, runners = _fused_plan(monkeypatch, backend=backend)
        pools = tuple(r.token_to_kv_pool for r in runners)
        assert plan.mode == spec.HiCacheDraftMode.FUSED
        assert plan.device_pools == pools
        assert checks == [
            dict(target_config=target.kv_cache_configurator, draft_device_pools=pools)
        ]
        assert target.mtp_draft_device_pools == ()


def test_a_row_backend_packs_a_fused_nextn_head(monkeypatch):
    plan, target, runners = _fused_plan(monkeypatch, backend="mooncake")
    assert plan.mode == spec.HiCacheDraftMode.PACKED
    assert target.mtp_draft_device_pools == tuple(r.token_to_kv_pool for r in runners)


def test_a_fused_draft_that_does_not_pack_stays_fused(monkeypatch):
    """A fused draft that does not pack gets no sidecar over a device pool it
    does not have: it stays fused, and registration refuses a host pool that
    does not keep its rows."""
    monkeypatch.setattr(
        hybrid_pool_assembler, "validate_fused_hicache_draft", lambda **kwargs: None
    )
    for kwargs in (
        dict(nextn=False),
        dict(algorithm="EAGLE3"),
        dict(algorithm="DFLASH"),
        dict(algorithm="DSPARK"),
    ):
        plan, target, _ = _fused_plan(monkeypatch, backend="mooncake", **kwargs)
        assert plan.mode == spec.HiCacheDraftMode.FUSED, kwargs
        assert target.mtp_draft_device_pools == (), kwargs


def test_a_fused_dsv4_dspark_draft_stays_fused(monkeypatch):
    """The DSV4 predicate speaks for its private pool; fused, only the EAGLE
    family packs, even for a backend that copies rows."""
    monkeypatch.setattr(
        hybrid_pool_assembler, "validate_fused_hicache_draft", lambda **kwargs: None
    )
    config = SimpleNamespace(
        num_nextn_predict_layers=None,
        hf_config=SimpleNamespace(architectures=["DeepseekV4ForCausalLMDSpark"]),
    )
    worker, target, _ = _worker(monkeypatch, config, None, (None,), fused=True)
    monkeypatch.setattr(
        spec,
        "get_memory",
        lambda: SimpleNamespace(
            enable_hierarchical_cache=True, hicache_storage_backend="mooncake"
        ),
    )
    target.spec_algorithm = SpeculativeAlgorithm.DSPARK
    target.kv_cache_configurator = SimpleNamespace()
    plan = spec.BaseSpecWorker._build_hicache_draft_plan(worker)
    assert plan.mode == spec.HiCacheDraftMode.FUSED
    assert target.mtp_draft_device_pools == ()


def test_a_private_dsv4_dspark_draft_still_packs(monkeypatch):
    """The private-pool route is untouched: the predicate, not fusion, decides."""
    config = SimpleNamespace(
        num_nextn_predict_layers=None,
        hf_config=SimpleNamespace(architectures=["DeepseekV4ForCausalLMDSpark"]),
    )
    worker, target, _ = _worker(monkeypatch, config, None, (None,))
    target.spec_algorithm = SpeculativeAlgorithm.DSPARK
    plan = spec.BaseSpecWorker._build_hicache_draft_plan(worker)
    assert plan.mode == spec.HiCacheDraftMode.PACKED


def test_a_private_nextn_draft_still_packs_with_any_backend(monkeypatch):
    for backend in (None, "mooncake"):
        draft_config = SimpleNamespace(num_nextn_predict_layers=1)
        worker, target, runners = _worker(monkeypatch, draft_config, None, (None,))
        monkeypatch.setattr(
            spec,
            "get_memory",
            lambda: SimpleNamespace(
                enable_hierarchical_cache=True, hicache_storage_backend=backend
            ),
        )
        plan = spec.BaseSpecWorker._build_hicache_draft_plan(worker)
        assert plan.mode == spec.HiCacheDraftMode.PACKED


if __name__ == "__main__":
    args = [arg for arg in sys.argv[1:] if arg != "-f"]
    raise SystemExit(pytest.main([__file__, "-v", "-x", *args]))
