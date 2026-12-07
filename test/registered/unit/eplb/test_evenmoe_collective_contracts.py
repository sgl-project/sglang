"""Contracts the EvenMoE integration relies on so EP collectives never mismatch:
every rank sees the same replica tables, every rank routes every MoE layer
through the balancer (empty ranks included, for any model), the initial placement loads under Elastic EP, and recorded statistics stay
attributed to the placement they were routed with."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

import importlib.util
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("evenmoe") is None, reason="evenmoe is not installed"
)

from sglang.srt.eplb.expert_location import (
    ExpertLocationMetadata,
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


def test_default_placement_gives_every_rank_the_same_lplb_view():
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
            moe_load_balancer_algorithm="lplb",
            ep_num_redundant_experts=num_redundant,
        ):
            narrowed = _compute_logical_to_all_physical_map(
                p2l, num_logical, ep_size, rank
            )
            with patch(
                "sglang.srt.eplb.expert_location._mlb_requires_dispatch_map",
                return_value=False,
            ):
                return ExpertLocationMetadata._init_raw(
                    ep_size=ep_size,
                    physical_to_logical_map=p2l,
                    logical_to_all_physical_map=narrowed,
                    moe_ep_rank=rank,
                )

    from evenmoe.adapters.sglang import to_placement_snapshot

    ranks = [0, ep_size - 1, 1]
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


def test_native_routing_publishes_no_extra_tables():
    p2l = _trivial_p2l(4, 2)
    with get_context().override_server_args(
        ep_size=2, nnodes=1, moe_load_balancer_algorithm=None
    ):
        metadata = ExpertLocationMetadata._init_raw(
            ep_size=2,
            physical_to_logical_map=p2l,
            logical_to_all_physical_map=_compute_logical_to_all_physical_map(
                p2l, 4, 2, None
            ),
        )
    assert metadata.mlb_routing_metadata == {}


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
# 2. Every EP rank routes every MoE layer through the balancer, for any model
# ---------------------------------------------------------------------------


class _Router:
    """Stands in for a (Hash)TopK bound to the balancer."""

    def __init__(self, layer_id):
        self.layer_id = layer_id
        self.routed = []

    def empty_topk_output(self, device):
        from sglang.srt.eplb.moe_routing_ledger import mark_routed

        # The real router marks the routing through route_topk_with_mlb.
        mark_routed(self.layer_id)
        self.routed.append(device)
        return f"empty-routing-{self.layer_id}"


@pytest.fixture
def ledger():
    from sglang.srt.eplb.moe_routing_ledger import register_router

    with get_context().resources.override(moe_routing_ledger=None):
        routers = {layer: _Router(layer) for layer in (3, 4)}
        for router in routers.values():
            register_router(router)
        yield routers


def test_routed_layer_dispatches():
    """A rank that routed a layer dispatches it unchanged."""
    from sglang.srt.eplb.moe_routing_ledger import (
        ensure_routed,
        mark_routed,
        register_router,
    )

    with get_context().resources.override(moe_routing_ledger=None):
        register_router(_Router(3))
        mark_routed(3)
        assert ensure_routed(3, 8, torch.device("cpu")) is None
        # The routing is consumed: a second dispatch would be unrouted.
        with pytest.raises(RuntimeError, match="not routed"):
            ensure_routed(3, 8, torch.device("cpu"))


def test_empty_rank_that_skipped_routing_is_routed_at_dispatch(ledger):
    """The bug: a model's empty DP-attention rank skipped TopK, so it never
    entered the balancer's collectives the other ranks were waiting in."""
    from sglang.srt.eplb.moe_routing_ledger import ensure_routed

    assert ensure_routed(3, 0, torch.device("cpu")) == "empty-routing-3"
    assert len(ledger[3].routed) == 1 and not ledger[4].routed
    # Nothing is left pending for the next dispatch.
    with pytest.raises(RuntimeError, match="not routed"):
        ensure_routed(3, 1, torch.device("cpu"))


def test_tokens_that_bypassed_the_balancer_raise_instead_of_hanging(ledger):
    from sglang.srt.eplb.moe_routing_ledger import ensure_routed

    with pytest.raises(RuntimeError, match="layer 4 is dispatching 5 tokens"):
        ensure_routed(4, 5, torch.device("cpu"))


def test_layers_without_a_balancer_are_not_checked():
    from sglang.srt.eplb.moe_routing_ledger import ensure_routed, mark_routed

    with get_context().resources.override(moe_routing_ledger=None):
        mark_routed(3)
        assert ensure_routed(3, 5, torch.device("cpu")) is None
    with get_context().resources.override(moe_routing_ledger=None):
        from sglang.srt.eplb.moe_routing_ledger import register_router

        register_router(_Router(3))
        assert ensure_routed(9, 5, torch.device("cpu")) is None


def test_overlapped_sub_batches_route_before_either_dispatches(ledger):
    """Two-batch overlap routes both sub-batches of a layer, then dispatches them."""
    from sglang.srt.eplb.moe_routing_ledger import ensure_routed, mark_routed

    mark_routed(3)
    mark_routed(3)
    assert ensure_routed(3, 4, torch.device("cpu")) is None
    assert ensure_routed(3, 4, torch.device("cpu")) is None
    assert not ledger[3].routed


def test_a_new_forward_drops_routings_nothing_dispatched(ledger):
    from sglang.srt.eplb.moe_routing_ledger import (
        ensure_routed,
        mark_routed,
        reset_routing_ledger,
    )

    mark_routed(3)
    reset_routing_ledger()
    with pytest.raises(RuntimeError, match="not routed"):
        ensure_routed(3, 4, torch.device("cpu"))


@pytest.mark.parametrize(
    "suspend",
    [
        "torch.compiler.is_compiling",
        "sglang.srt.model_executor.runner_utils.capture_mode.get_is_capture_mode",
        "sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph."
        "context_manager.is_in_tc_piecewise_cuda_graph",
    ],
    ids=["torch-compile", "graph-capture", "piecewise-graph"],
)
def test_graphs_and_tracing_are_not_checked(ledger, suspend):
    """A captured graph replays without rerunning the Python routing."""
    from sglang.srt.eplb.moe_routing_ledger import ensure_routed

    with patch(suspend, return_value=True):
        assert ensure_routed(4, 5, torch.device("cpu")) is None
    assert not ledger[4].routed


class _TwoStageDispatcher:
    """Mirrors DeepEP: dispatch() runs its own dispatch_a()."""

    def __init__(self):
        self.received = []

    def dispatch(self, hidden_states, topk_output):
        self.dispatch_a(hidden_states, topk_output)
        return self.received[-1]

    def dispatch_a(self, hidden_states, topk_output):
        self.received.append(topk_output)


@pytest.mark.parametrize("entry", ["dispatch", "dispatch_a"])
def test_dispatcher_checks_each_dispatch_once(ledger, entry):
    from sglang.srt.eplb.moe_routing_ledger import install_dispatch_check, mark_routed

    dispatcher = _TwoStageDispatcher()
    install_dispatch_check(dispatcher, 3)
    install_dispatch_check(dispatcher, 3)
    mark_routed(3)
    getattr(dispatcher, entry)(hidden_states=torch.empty(2, 4), topk_output="routed")
    assert dispatcher.received == ["routed"]
    # The empty rank's skipped routing is substituted, by keyword or position.
    getattr(dispatcher, entry)(torch.empty(0, 4), "skipped")
    dispatcher.dispatch(hidden_states=(torch.empty(0, 4), None), topk_output="x")
    assert dispatcher.received[1:] == ["empty-routing-3", "empty-routing-3"]


def test_routing_glue_marks_the_layer_routed():
    import evenmoe.adapters.sglang as adapter

    from sglang.srt.eplb import moe_load_balancer_glue as glue

    marks = []
    output = SimpleNamespace(
        topk_weights=None,
        topk_ids=None,
        router_logits=None,
        recorded_physical_topk_ids=None,
    )
    with (
        patch.object(adapter, "to_routing_request", return_value="request"),
        patch.object(adapter, "to_sglang_routing_output", return_value=output),
        patch.object(glue, "mark_routed", marks.append),
        get_context().resources.override(
            mlb_placement_refresh=None,
            expert_distribution_recorder=Mock(),
        ),
    ):
        glue.route_topk_with_mlb(
            moe_load_balancer=Mock(),
            layer_id=7,
            topk_output=SimpleNamespace(
                topk_ids=None, topk_weights=None, router_logits=None
            ),
            num_tokens=0,
            num_token_non_padded=None,
            routed_scaling_factor=1.0,
        )
    assert marks == [7]


def test_mega_moe_checks_the_layer_before_its_fused_dispatch(ledger, monkeypatch):
    """MegaMoE's fused kernel dispatches past the dispatcher, so the entry every
    MegaMoE model shares routes a skipped empty rank before the kernel runs."""
    from sglang.srt.layers.moe.mega_moe import run_mega_routed_experts

    experts = SimpleNamespace(checks_balancer_routing=True, layer_id=3)
    # Stops at the kernel import, after the check.
    monkeypatch.setitem(sys.modules, "deep_gemm", None)
    with pytest.raises(ImportError):
        run_mega_routed_experts(
            experts,
            torch.empty(0, 4),
            None,
            None,
            hidden_size=4,
            intermediate_size=4,
            top_k=2,
            num_tokens=0,
        )
    assert len(ledger[3].routed) == 1


# ---------------------------------------------------------------------------
# 3. Recorded placement loads before Elastic EP state exists
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 4. Recorded counts stay attributed to the placement they were routed with
# ---------------------------------------------------------------------------


def test_recorded_counts_survive_a_slot_changing_occupant():
    """Physical slot 1 holds logical 0, then (after a per-layer refresh) logical 1.
    Its 7 earlier routes belong to logical 0 even after the refresh."""
    from sglang.srt.eplb import expert_distribution as ed

    p2l = torch.tensor([[0, 0, 1, 1]])
    accumulator = object.__new__(ed._StatAccumulator)
    accumulator._expert_location_metadata = SimpleNamespace(
        num_layers=1, num_logical_experts=2, physical_to_logical_map=p2l
    )
    accumulator._logical_count_of_buffered_step = ed._Buffer.init_new(
        (1, 2), -1, torch.int32, torch.device("cpu")
    )
    accumulator._first_dump = False
    accumulator._rank = 0
    accumulator._communication_group = None
    accumulator._get_global_average_utilization_rate = lambda: None

    def record(physical_count):
        with patch.object(ed._UtilizationRateAccumulatorMixin, "append"):
            accumulator.append(
                0,
                "primary",
                {
                    "global_physical_count": torch.tensor(
                        [physical_count], dtype=torch.int32
                    )
                },
                {},
            )

    record([0, 7, 0, 0])
    # The refresh commits in place, as ExpertLocationMetadata.update does.
    p2l.copy_(torch.tensor([[0, 1, 1, 1]]))
    record([0, 5, 0, 0])

    with (
        patch.object(ed, "_keeps_per_source_rank_statistics", return_value=False),
        patch("torch.distributed.all_reduce"),
    ):
        output = accumulator.dump("object")
    assert output["logical_count"].sum(dim=0).tolist() == [[7, 5]]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
