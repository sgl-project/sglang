"""EvenMoE replica tables, initial placement and per-step expert statistics."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

import importlib.util
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

requires_evenmoe = pytest.mark.skipif(
    importlib.util.find_spec("evenmoe") is None, reason="evenmoe is not installed"
)

from sglang.srt.eplb.expert_location import (
    ExpertLocationMetadata,
    ModelConfigForExpertLocation,
    _compute_logical_to_all_physical_map,
    append_trivial_expert_slots,
    compute_replica_tables,
)
from sglang.srt.runtime_context import get_context

# ---------------------------------------------------------------------------
# 1. LPLB must see the same replica tables on every EP rank
# ---------------------------------------------------------------------------


def _trivial_p2l(num_logical, num_redundant):
    base = torch.arange(num_logical).unsqueeze(0)
    return append_trivial_expert_slots(base, num_redundant, num_logical)


def test_replica_tables_list_every_replica_in_ascending_order():
    p2l = torch.tensor([[0, 1, 0, 2, 1, 0]])
    candidates, count = compute_replica_tables(p2l, num_logical_experts=3)
    assert count.tolist() == [[3, 2, 1]]
    assert candidates.tolist() == [[[0, 2, 5], [1, 4, -1], [3, -1, -1]]]


@requires_evenmoe
@pytest.mark.parametrize("algorithm", ["lplb", "lplb+waterfill"])
def test_default_placement_gives_every_rank_the_same_lplb_view(algorithm):
    """The bug: SGLang narrows an expert to its replica on the local rank, so
    ranks disagreed on how many experts had several replicas. LPLB enters its
    count all-reduce only when some expert does, so the ranks diverged."""
    # DeepSeek-V3: 256 logical + 32 redundant experts on one 8-GPU node.
    num_logical, num_redundant, ep_size = 256, 32, 8
    p2l = _trivial_p2l(num_logical, num_redundant)

    def metadata_of(rank):
        with get_context().override_server_args(
            ep_size=ep_size,
            nnodes=1,
            moe_a2a_backend="deepep",
            moe_load_balancer_algorithm=algorithm,
            ep_num_redundant_experts=num_redundant,
        ):
            narrowed = _compute_logical_to_all_physical_map(
                p2l, num_logical, ep_size, rank
            )
            return ExpertLocationMetadata._init_raw(
                ep_size=ep_size,
                physical_to_logical_map=p2l,
                logical_to_all_physical_map=narrowed,
                moe_ep_rank=rank,
            )

    from evenmoe.adapters.sglang import to_placement_snapshot

    ranks = range(ep_size)
    metadata = {rank: metadata_of(rank) for rank in ranks}

    # Precondition, i.e. the old behaviour: the narrowed map disagrees.
    narrowed_redundancy = {
        rank: bool((m.logical_to_all_physical_map_num_valid > 1).any())
        for rank, m in metadata.items()
    }
    assert len(set(narrowed_redundancy.values())) > 1

    snapshots = {rank: to_placement_snapshot(m, 0) for rank, m in metadata.items()}
    # LPLB's own predicate (``is_replicated.any()``) is now the same everywhere.
    redundancy = {
        rank: bool((s.logical_to_physical_count > 1).any())
        for rank, s in snapshots.items()
    }
    assert set(redundancy.values()) == {True}
    reference = snapshots[0]
    for snapshot in snapshots.values():
        assert torch.equal(
            snapshot.logical_to_physical_count, reference.logical_to_physical_count
        )
        assert torch.equal(
            snapshot.logical_to_physical_candidates,
            reference.logical_to_physical_candidates,
        )
    # Every redundant slot is a listed replica of its logical expert.
    assert int(reference.logical_to_physical_count.sum()) == p2l.shape[1]


def test_locality_preference_stays_in_the_default_dispatch_map():
    """The narrowed, local-first answer is still what the static dispatch reads."""
    p2l = _trivial_p2l(8, 4)
    with get_context().override_server_args(
        ep_size=4, nnodes=1, moe_a2a_backend="deepep"
    ):
        narrowed = _compute_logical_to_all_physical_map(p2l, 8, 4, 3)
    # Rank 3 holds slots 9..11; logical 1 has replicas 1 and 9, so it narrows to 9.
    row = narrowed[0, 1]
    assert row[0].item() == 9 and int((row != -1).sum()) == 1


@requires_evenmoe
def test_a_plans_own_tables_are_kept():
    p2l = _trivial_p2l(4, 2)
    own = {0: {"logical_to_physical_candidates": "plan", "other": 1}}
    with get_context().override_server_args(
        ep_size=2, nnodes=1, moe_load_balancer_algorithm="lplb"
    ):
        metadata = ExpertLocationMetadata._init_raw(
            ep_size=2,
            physical_to_logical_map=p2l,
            logical_to_all_physical_map=_compute_logical_to_all_physical_map(
                p2l, 4, 2, None
            ),
            mlb_routing_metadata=own,
        )
    assert metadata.mlb_routing_metadata[0]["logical_to_physical_candidates"] == "plan"
    assert metadata.mlb_routing_metadata[0]["other"] == 1
    assert "logical_to_physical_count" in metadata.mlb_routing_metadata[0]


@pytest.mark.parametrize("algorithm", [None, "static", "waterfill", "ultraep"])
def test_no_extra_replica_tables(algorithm):
    if algorithm is not None:
        pytest.importorskip("evenmoe")
    p2l = _trivial_p2l(4, 2)
    with get_context().override_server_args(
        ep_size=2, nnodes=1, moe_load_balancer_algorithm=algorithm
    ):
        metadata = ExpertLocationMetadata._init_raw(
            ep_size=2,
            physical_to_logical_map=p2l,
            logical_to_all_physical_map=_compute_logical_to_all_physical_map(
                p2l, 4, 2, None
            ),
            moe_ep_rank=0,
        )
    assert metadata.mlb_routing_metadata == {}


@requires_evenmoe
def test_tile_waterfill_keeps_dynamic_replica_locality(monkeypatch):
    from evenmoe.adapters.sglang import to_placement_snapshot

    # Rank 3 owns slot 9, the local replica of logical expert 1.
    monkeypatch.setenv("EVENMOE_WATERFILL_TILE_ROWS", "64")
    p2l = _trivial_p2l(8, 4)
    with get_context().override_server_args(
        ep_size=4,
        nnodes=1,
        moe_a2a_backend="deepep",
        moe_load_balancer_algorithm="dynamic+waterfill",
        ep_num_redundant_experts=4,
    ):
        metadata = ExpertLocationMetadata._init_raw(
            ep_size=4,
            physical_to_logical_map=p2l,
            logical_to_all_physical_map=_compute_logical_to_all_physical_map(
                p2l, 8, 4, 3
            ),
            moe_ep_rank=3,
        )
    snapshot = to_placement_snapshot(metadata, 0)
    assert snapshot.logical_to_physical_count[1].item() == 1
    assert snapshot.logical_to_physical_candidates[1, 0].item() == 9


@requires_evenmoe
@pytest.mark.parametrize("algorithm", ["dynamic", "dynamic_random"])
def test_dynamic_routing_uses_live_slots_after_failure_and_shrink(algorithm):
    from evenmoe.adapters.sglang import to_placement_snapshot

    with get_context().override_server_args(
        ep_size=3, nnodes=1, moe_load_balancer_algorithm=algorithm
    ):
        # Rank 1 is inactive. Its two zero-fill slots are not replicas of expert 0.
        live = ExpertLocationMetadata._init_raw(
            ep_size=3,
            physical_to_logical_map=torch.tensor([[1, 2, 0, 0, 0, 3]]),
            logical_to_all_physical_map=torch.tensor([[[4], [0], [1], [5]]]),
        )
        snapshot = to_placement_snapshot(live, 0)
        assert snapshot.logical_to_physical_count.tolist() == [1, 1, 1, 1]
        assert snapshot.logical_to_physical_candidates[:, 0].tolist() == [4, 0, 1, 5]

        shrunk = ExpertLocationMetadata._init_raw(
            ep_size=2,
            physical_to_logical_map=torch.tensor([[1, 2, 0, 3]]),
            logical_to_all_physical_map=torch.tensor([[[2], [0], [1], [3]]]),
            physical_capacity=6,
        )
        live.adopt_scaled_in_place(shrunk)
        # The original snapshot sees the in-place update too.
        assert snapshot.logical_to_physical_candidates[:, 0].tolist() == [2, 0, 1, 3]
        assert to_placement_snapshot(live, 0).logical_to_physical_candidates.equal(
            snapshot.logical_to_physical_candidates
        )


@requires_evenmoe
def test_one_layer_refresh_publishes_tables_under_the_model_layer_id():
    live_p2l = _trivial_p2l(4, 2).repeat(3, 1)
    plan_p2l = torch.tensor([[0, 1, 2, 3, 3, 3]])
    with get_context().override_server_args(
        ep_size=2, nnodes=1, moe_load_balancer_algorithm="lplb"
    ):
        live = ExpertLocationMetadata._init_raw(
            ep_size=2,
            physical_to_logical_map=live_p2l,
            logical_to_all_physical_map=_compute_logical_to_all_physical_map(
                live_p2l, 4, 2, None
            ),
        )
        plan = ExpertLocationMetadata._init_raw(
            ep_size=2,
            physical_to_logical_map=plan_p2l,
            logical_to_all_physical_map=_compute_logical_to_all_physical_map(
                plan_p2l, 4, 2, None
            ),
            layer_ids=[2],
        )
    assert set(plan.mlb_routing_metadata) == {2}
    live.physical_to_logical_map_cpu = live.physical_to_logical_map.cpu()
    live.update(plan, [2])
    assert live.mlb_routing_metadata[2]["logical_to_physical_count"].tolist() == [
        1,
        1,
        1,
        3,
    ]
    assert live.mlb_routing_metadata[0]["logical_to_physical_count"].tolist() == [
        2,
        2,
        1,
        1,
    ]


# ---------------------------------------------------------------------------
# 2. Elastic EP placement uses the current EP width
# ---------------------------------------------------------------------------


@requires_evenmoe
def test_initial_placement_treats_every_rank_as_healthy_before_elastic_state():
    plan_kwargs = {}

    def to_placement_request(logical_count, **kwargs):
        plan_kwargs.update(kwargs)
        return "request"

    maps = SimpleNamespace(
        physical_to_logical_map=torch.tensor([[0, 1, 2, 3, 0, 1]]),
        logical_to_all_physical_map=torch.tensor([[[0, 4], [1, 5], [2, -1], [3, -1]]]),
        routing_metadata={},
    )
    common = dict(
        ep_size=2,
        num_physical_experts=6,
        physical_capacity=6,
        model_config_for_expert_location=SimpleNamespace(
            num_layers=1, num_logical_experts=4, num_groups=None
        ),
    )
    with (
        get_context().override_server_args(device="cpu"),
        patch.object(ExpertLocationMetadata, "_init_common", return_value=common),
        patch("evenmoe.adapters.sglang.to_placement_request", to_placement_request),
        patch("evenmoe.adapters.sglang.to_sglang_maps", return_value=maps),
        patch(
            "sglang.srt.elastic_ep.elastic_ep.ElasticEPStateManager.instance",
            return_value=None,
        ),
        patch(
            "sglang.srt.elastic_ep.elastic_ep.ElasticEPStateManager._select_device",
            return_value=torch.device("cpu"),
        ),
        patch.object(ExpertLocationMetadata, "_init_raw"),
    ):
        ExpertLocationMetadata.init_by_eplb(
            object(), torch.ones(1, 4), moe_load_balancer=Mock()
        )
    # Sized for the placement's EP topology, not the process group's world size.
    assert plan_kwargs["active_ranks"].tolist() == [1, 1]


@pytest.mark.parametrize("algorithm", [None, "static"])
def test_fault_placement_excludes_reserved_ranks(algorithm):
    from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager

    balancer = None
    if algorithm:
        balancer = pytest.importorskip("evenmoe").MoELoadBalancer.from_algorithm(
            algorithm, ep_size=2, source_rank=1, experts_per_rank=4
        )
    # Rank 0 failed, rank 1 is live, and ranks 2 and 3 have not joined.
    state = ElasticEPStateManager._build_state(ep_size=4, device=torch.device("cpu"))
    state.original_ep_size = state.effective_ep_size = 2
    state.deactivate_ranks([0, 2, 3])
    ctx = get_context()
    with (
        ctx.override_server_args(
            device="cpu",
            tp_size=2,
            ep_size=2,
            attn_dp_size=2,
            elastic_ep_initial_size=2,
            max_ep_size=4,
            ep_num_redundant_experts=4,
            eplb_algorithm="elasticity_aware",
            moe_load_balancer_algorithm=algorithm,
        ),
        ctx.resources.override(
            mlb_model_info={"num_logical_experts": 4, "num_groups": None}
        ),
        patch.object(ElasticEPStateManager, "_instance", state),
        patch.object(
            ModelConfigForExpertLocation,
            "from_model_config",
            return_value=ModelConfigForExpertLocation(1, 4, None),
        ),
        patch("torch.distributed.get_rank", return_value=1),
    ):
        metadata = ExpertLocationMetadata.init_by_eplb(
            object(), torch.tensor([[7, 1, 6, 4]]), moe_load_balancer=balancer
        )
    assert metadata.num_physical_experts == 8
    slots = metadata.logical_to_all_physical_map
    assert sorted(slots[slots >= 0].tolist()) == [4, 5, 6, 7]


# ---------------------------------------------------------------------------
# 3. Recorded counts stay attributed to the placement they were routed with
# ---------------------------------------------------------------------------


def test_stat_approx_moves_host_counts_to_the_placement_device():
    from sglang.srt.eplb import expert_distribution as ed

    # Stand in for a CUDA placement without requiring a GPU on CPU CI.
    metadata = SimpleNamespace(
        num_layers=1,
        num_physical_experts=4,
        num_local_physical_experts=2,
        num_logical_experts=2,
        physical_to_logical_map=torch.empty((1, 4), device="meta", dtype=torch.long),
    )
    with (
        get_context().override_server_args(
            device="cpu",
            moe_a2a_backend="deepep",
            deepep_mode="normal",
            expert_distribution_recorder_mode="stat_approx",
            expert_distribution_recorder_buffer_size=1,
            expert_balancedness_report_mode="off",
        ),
        patch("torch.distributed.get_rank", return_value=0),
    ):
        gatherer = ed._SinglePassGatherer.init_new(metadata, rank=0)
        gatherer.on_deepep_dispatch_normal(0, [7, 5], None, None, None)
        accumulator = ed._StatAccumulator(metadata, rank=0)
        with patch.object(
            accumulator._logical_count_of_buffered_step, "append"
        ) as write:
            accumulator.append(0, "primary", gatherer.collect(), {})
    (logical,) = write.call_args.args
    assert logical.device == metadata.physical_to_logical_map.device
    assert logical.dtype == torch.int32


@pytest.mark.parametrize("buffer_size", [2, -1])
def test_recorded_counts_survive_a_slot_changing_occupant(buffer_size):
    from sglang.srt.eplb import expert_distribution as ed

    p2l = torch.tensor([[0, 0, 1, 1]])
    metadata = SimpleNamespace(
        num_layers=1,
        num_physical_experts=4,
        num_logical_experts=2,
        physical_to_logical_map=p2l,
    )
    with (
        get_context().override_server_args(
            device="cpu",
            expert_distribution_recorder_mode="stat",
            expert_distribution_recorder_buffer_size=buffer_size,
            expert_balancedness_report_mode="off",
        ),
        patch.object(ed, "get_device", return_value="cpu"),
        patch.object(torch.get_device_module(), "empty_cache", create=True),
        patch("torch.distributed.all_reduce"),
    ):
        recorder = ed._ExpertDistributionRecorderReal(metadata, rank=0)
        recorder.start_record()

        def record(step, count):
            with recorder.with_forward_pass(step, None), recorder.with_current_layer(0):
                recorder.on_select_experts(torch.ones((count, 1), dtype=torch.int32))

        record(0, 7)
        p2l[0, 1] = 1  # Slot 1 changes from logical expert 0 to expert 1.
        record(1, 5)
        first = recorder.dump_record("object")["logical_count"]
        record(2, 3)
        second = recorder.dump_record("object")["logical_count"]

    assert first.sum(dim=0).tolist() == [[7, 5]]
    assert second.sum(dim=0).tolist() == [[0, 3]]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
