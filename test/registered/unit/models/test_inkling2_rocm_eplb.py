"""Inkling2 expert placement (--init-expert-location, --ep-num-redundant-experts) on the
ROCm expert path: each rank loads the logical experts its physical slots name, the
gate's logical ids go to physical ones that every rank agrees on, and the ranks'
partial sums preserve the expert contributions within the documented numerical
tolerance. Moving experts across ranks changes the grouping before BF16 rounding
and the all-reduce, so nontrivial placement is not bitwise-equivalent."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci, register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")
register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd")

_ON_ROCM = torch.cuda.is_available() and torch.version.hip is not None

NUM_EXPERTS, TOP_K, EP = 8, 2, 2
# 10 physical slots, 5 per rank: logical 3 and 6 have a replica on each rank
PLACED = [3, 0, 5, 1, 6, 2, 7, 4, 6, 3]
# no replicas: a permutation, mapped after logical top-k
PERMUTED = [5, 2, 7, 0, 3, 6, 1, 4]


def _config():
    return SimpleNamespace(
        hidden_size=256,
        intermediate_size=256,
        mlp_gate_softcap=4,
        mlp_up_softcap=25,
        num_experts_per_tok=TOP_K,
        route_scale=8.0,
    )


def _dispatch_info(physical_to_logical):
    from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo

    replicas = [
        [p for p, e in enumerate(physical_to_logical) if e == logical]
        for logical in range(NUM_EXPERTS)
    ]
    width = max(map(len, replicas))
    table = torch.tensor([r + [-1] * (width - len(r)) for r in replicas])
    return ExpertLocationDispatchInfo(
        ep_dispatch_algorithm="dynamic",
        partial_logical_to_rank_dispatch_physical_map=None,
        partial_logical_to_all_physical_map=table,
        partial_logical_to_all_physical_map_num_valid=(table >= 0).sum(-1),
        num_physical_experts=len(physical_to_logical),
        rank_invariant=True,
    )


def _patch(monkeypatch, moe, parallel, physical_to_logical, ep_size=EP):
    monkeypatch.setattr(moe, "get_parallel", lambda: parallel)
    monkeypatch.setattr(
        moe,
        "get_exec",
        lambda: SimpleNamespace(
            deterministic=SimpleNamespace(enable_deterministic_inference=False)
        ),
    )
    if physical_to_logical is None:
        monkeypatch.setattr(moe, "get_global_expert_location_metadata", lambda: None)
        return
    placement = SimpleNamespace(
        num_logical_experts=NUM_EXPERTS,
        ep_size=ep_size,
        num_physical_experts=len(physical_to_logical),
        num_local_physical_experts=len(physical_to_logical) // ep_size,
        physical_to_logical_map_cpu=torch.tensor([physical_to_logical], device="cpu"),
    )
    monkeypatch.setattr(moe, "get_global_expert_location_metadata", lambda: placement)
    info = _dispatch_info(physical_to_logical)
    if _ON_ROCM:
        info.partial_logical_to_all_physical_map = (
            info.partial_logical_to_all_physical_map.cuda()
        )
        info.partial_logical_to_all_physical_map_num_valid = (
            info.partial_logical_to_all_physical_map_num_valid.cuda()
        )
    monkeypatch.setattr(
        moe, "ExpertLocationDispatchInfo", SimpleNamespace(init_new=lambda _: info)
    )


def test_model_config_for_expert_location():
    from sglang.srt.models.inkling2 import Inkling2ForConditionalGeneration

    text = SimpleNamespace(num_hidden_layers=48, n_routed_experts=384)
    cfg = Inkling2ForConditionalGeneration.get_model_config_for_expert_location(
        SimpleNamespace(text_config=text)
    )
    assert (cfg.num_layers, cfg.num_logical_experts, cfg.num_groups) == (48, 384, None)


@pytest.mark.skipif(_ON_ROCM, reason="CPU check of the placement plumbing")
@pytest.mark.parametrize("placed", [False, True])
def test_placement_needs_rocm_expert_path(monkeypatch, placed):
    """Off the ROCm quantized path a non-trivial placement is rejected; the trivial
    one (what every server gets without the placement flags) changes nothing."""
    from sglang.srt.models.inkling_common import inkling2_moe as moe

    parallel = SimpleNamespace(
        moe_tp_size=1, moe_tp_rank=0, moe_ep_size=EP, moe_ep_rank=1
    )
    trivial = list(range(NUM_EXPERTS))
    _patch(monkeypatch, moe, parallel, PLACED if placed else trivial)
    if placed:
        with pytest.raises(ValueError, match="ROCm quantized expert path"):
            moe.Inkling2Experts(_config(), NUM_EXPERTS, "p.", None, layer_id=0)
        return
    # the trivial placement still dispatches through the identity table
    monkeypatch.setattr(
        moe, "ExpertLocationDispatchInfo", SimpleNamespace(init_new=lambda _: None)
    )
    experts = moe.Inkling2Experts(_config(), NUM_EXPERTS, "p.", None, layer_id=0)
    assert experts.local_logical_experts is None and experts.dispatch_info is None
    assert experts.num_physical_experts == NUM_EXPERTS
    assert experts.w13_weight.shape[0] == NUM_EXPERTS // EP


@pytest.mark.skipif(_ON_ROCM, reason="CPU check of the placement plumbing")
@pytest.mark.parametrize(
    "physical_to_logical,ep_size,match",
    [
        ([3, 0, 5, 1, 6, 2, 3, 4, 6, 3], EP, r"logical experts \[7\]"),
        (PLACED, 5, "do not split"),
        (PLACED + [0], EP, "do not split"),
    ],
    ids=["missing-expert", "rank-mismatch", "uneven"],
)
def test_bad_placement_is_rejected(monkeypatch, physical_to_logical, ep_size, match):
    from sglang.srt.models.inkling_common import inkling2_moe as moe

    parallel = SimpleNamespace(
        moe_tp_size=1, moe_tp_rank=0, moe_ep_size=EP, moe_ep_rank=0
    )
    _patch(monkeypatch, moe, parallel, physical_to_logical, ep_size)
    with pytest.raises(ValueError, match=match):
        moe.Inkling2Experts(_config(), NUM_EXPERTS, "p.", None, layer_id=0)


@pytest.mark.skipif(_ON_ROCM, reason="CPU check of the placement plumbing")
def test_redundant_experts_without_dispatch_rejected(monkeypatch):
    from sglang.srt.models.inkling_common import inkling2_moe as moe

    parallel = SimpleNamespace(
        moe_tp_size=1, moe_tp_rank=0, moe_ep_size=EP, moe_ep_rank=0
    )
    _patch(monkeypatch, moe, parallel, list(range(NUM_EXPERTS)) + [0, 1])
    monkeypatch.setattr(
        moe, "ExpertLocationDispatchInfo", SimpleNamespace(init_new=lambda _: None)
    )
    monkeypatch.setattr(moe.Inkling2Experts, "uses_hip_path", lambda self: True)
    with pytest.raises(ValueError, match="rank-invariant dispatch"):
        moe.Inkling2Experts(_config(), NUM_EXPERTS, "p.", None, layer_id=0)


@pytest.mark.skipif(not _ON_ROCM, reason="Requires a ROCm GPU")
@pytest.mark.parametrize("precision", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("tokens", [3, 40, 600])
@pytest.mark.parametrize("placement", [PLACED, PERMUTED], ids=["replicas", "perm"])
def test_placed_experts_sum_to_trivial(monkeypatch, precision, tokens, placement):
    from sglang.srt.layers.quantization.inkling2 import Inkling2QuantConfig
    from sglang.srt.model_loader.utils import set_default_torch_dtype
    from sglang.srt.models.inkling_common import inkling2_moe as moe
    from sglang.srt.models.inkling_common import inkling2_moe_hip as moe_hip
    from sglang.test.inkling2_test_utils import precision_group

    prefix = "model.llm.layers.0.mlp.experts."
    names = [prefix + name + "_weight" for name in ("w13", "w2")]
    quant = Inkling2QuantConfig(
        {"model": {"parameter_groups": [precision_group(precision, names)]}}
    )
    parallel = SimpleNamespace(
        moe_tp_size=1,
        moe_tp_rank=0,
        moe_ep_size=1,
        moe_ep_rank=0,
        moe_ep_group=SimpleNamespace(all_reduce=lambda x: x),
    )
    monkeypatch.setattr(moe_hip, "get_parallel", lambda: parallel)
    torch.manual_seed(tokens)
    with torch.no_grad(), torch.device("cuda"), set_default_torch_dtype(torch.bfloat16):
        _patch(monkeypatch, moe, parallel, None)
        full = moe.Inkling2Experts(_config(), NUM_EXPERTS, prefix, quant, layer_id=0)
        checkpoint = {}
        for name, value in full.named_parameters():
            if name.endswith("outer_scale_denominator"):
                checkpoint[name] = torch.full_like(value, 2688)
            elif value.dtype == torch.uint8:
                checkpoint[name] = (
                    torch.randint_like(value, 0, 256)
                    if precision == "nvfp4"
                    else torch.randint_like(value, 120, 130)
                )
            else:
                checkpoint[name] = (torch.rand(value.shape) + 0.125).to(value.dtype)
        # Compare prepared serving layouts, independently of the sharded loader.
        for name, value in full.named_parameters():
            value.weight_loader(value, checkpoint[name].cpu())
        full.swizzle_nvfp4_scales()
        moe_hip.prepare_experts(full)
        x = torch.randn(tokens, 256)
        ids = torch.randint(0, NUM_EXPERTS, (tokens, TOP_K), dtype=torch.int32)
        gammas = torch.rand(tokens, TOP_K, dtype=torch.float32)

        def ep_sum(physical_to_logical):
            total = 0
            for rank in range(EP):
                parallel.moe_ep_size, parallel.moe_ep_rank = EP, rank
                _patch(monkeypatch, moe, parallel, physical_to_logical)
                experts = moe.Inkling2Experts(
                    _config(), NUM_EXPERTS, prefix, quant, layer_id=0
                )
                for name, value in experts.named_parameters():
                    # checkpoints load from host memory
                    value.weight_loader(value, checkpoint[name].cpu())
                experts.swizzle_nvfp4_scales()
                moe_hip.prepare_experts(experts)
                routed = ids
                if physical_to_logical is not None:
                    n = len(physical_to_logical) // EP
                    slots = physical_to_logical[rank * n : rank * n + n]
                    assert experts.local_logical_experts == slots
                    assert torch.equal(experts.w2_weight, full.w2_weight[slots])
                out = experts(x, gammas, routed, combine=False)
                total = total + out.rows.double()
            return total

        trivial = ep_sum(None)
        placed = ep_sum(placement)
    # Each (token, expert) pair is summed once (a double count is an O(1) error); only
    # the grouping of the ranks' partial sums moves: FP32 for NVFP4 up to
    # BF16_COMBINE_MIN_TOKENS tokens, BF16-rounded for MXFP8 and above it.
    fp32 = precision == "nvfp4" and tokens <= moe.BF16_COMBINE_MIN_TOKENS
    tol = 1e-5 if fp32 else 2e-2
    rel = (placed - trivial).norm() / trivial.norm()
    assert rel < tol, rel


@pytest.mark.skipif(not _ON_ROCM, reason="Requires a ROCm GPU")
@pytest.mark.parametrize("tokens", [1, 48, 700])
def test_logical_gate_survives_placed_state_roundtrip_and_topk_ties(tokens):
    from sglang.srt.models.inkling_common import inkling2_moe as moe

    config = SimpleNamespace(
        num_experts_per_tok=8,
        route_scale=2.5,
        n_routed_experts=64,
        hidden_size=512,
        use_gate_bias=True,
    )
    gate = moe.Inkling2Gate(config).cuda()
    with torch.no_grad():
        gate.weight.zero_()
        gate.bias.zero_()
    # Exactly tied logits at the top-8 boundary must keep baseline logical IDs.
    x = torch.zeros(tokens, 512, device="cuda")
    weights, ids = gate(x)
    restored = moe.Inkling2Gate(config).cuda()
    for _ in range(2):
        restored.load_state_dict(gate.state_dict())
        actual_weights, actual_ids = restored(x)
        assert torch.equal(actual_ids, ids)
        assert torch.equal(actual_weights, weights)
    # A non-involutive physical placement maps IDs after selection.
    order = torch.arange(64, device="cuda").roll(3)
    table = order.argsort()[:, None]
    info = _dispatch_info(list(range(NUM_EXPERTS)))
    info.partial_logical_to_all_physical_map = table
    info.partial_logical_to_all_physical_map_num_valid = torch.ones(
        64, dtype=torch.int64, device="cuda"
    )
    mapped = moe.logical_to_physical(ids, info)
    assert torch.equal(order[mapped.long()], ids.long())


@pytest.mark.parametrize(
    "invalid", ["mori", "rank-local", "deterministic", "deterministic-startup"]
)
def test_replica_dispatch_constraints_before_weight_allocation(monkeypatch, invalid):
    from sglang.srt.models.inkling_common import inkling2_moe as moe

    parallel = SimpleNamespace(
        moe_tp_size=1, moe_tp_rank=0, moe_ep_size=EP, moe_ep_rank=0
    )
    _patch(monkeypatch, moe, parallel, PLACED)
    monkeypatch.setattr(moe.Inkling2Experts, "uses_hip_path", lambda self: True)
    monkeypatch.setattr(
        moe,
        "get_moe_a2a_backend",
        lambda: SimpleNamespace(is_none=lambda: invalid != "mori"),
    )
    info = _dispatch_info(PLACED)
    if invalid == "rank-local":
        info.rank_invariant = False
    monkeypatch.setattr(
        moe, "ExpertLocationDispatchInfo", SimpleNamespace(init_new=lambda _: info)
    )
    monkeypatch.setattr(
        moe, "is_batch_invariant_mode_enabled", lambda: invalid == "deterministic"
    )
    monkeypatch.setattr(
        moe,
        "get_exec",
        lambda: SimpleNamespace(
            deterministic=SimpleNamespace(
                enable_deterministic_inference=invalid == "deterministic-startup"
            )
        ),
    )
    with pytest.raises(ValueError, match="replicas"):
        moe.Inkling2Experts(_config(), NUM_EXPERTS, "p.", None, layer_id=0)


def test_record_counts_mask_padded_rows_and_physical_owner():
    from sglang.kernels.ops.moe.eplb_map_record import mask_record_ids

    ids = torch.arange(8, dtype=torch.int32).repeat(4, 1)
    live = torch.tensor(3)
    totals = torch.zeros(8, dtype=torch.int32)
    for rank in range(4):
        recorded = mask_record_ids(ids, live, rank * 2, 2)
        valid = recorded[recorded >= 0]
        totals += torch.bincount(valid, minlength=8).int()
    assert totals.tolist() == [3] * 8
    assert totals.sum().item() == 24


def test_recorder_disabled_does_not_enter_context(monkeypatch):
    from sglang.srt.models.inkling_common import inkling2_moe as moe

    monkeypatch.setattr(
        moe,
        "get_global_expert_distribution_recorder",
        lambda: pytest.fail("recorder accessed while unconfigured"),
    )
    moe.Inkling2MoE.record_experts(
        SimpleNamespace(_record_distribution=False), torch.zeros(1, 8), None
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))


def test_repeated_post_load_hooks_leave_gate_rows_logical():
    from torch import nn

    from sglang.srt.models.inkling2 import Inkling2ForConditionalGeneration
    from sglang.srt.models.inkling_common import inkling2_moe as moe

    block = moe.Inkling2MoE.__new__(moe.Inkling2MoE)
    nn.Module.__init__(block)
    block.gate = nn.Linear(4, 8, bias=True)
    block.experts = nn.Module()
    # Non-involutive physical placement must never reorder checkpoint router rows.
    block.experts.gate_order = torch.arange(8).roll(3)
    model = nn.Sequential(block)
    checkpoint = {name: value.clone() for name, value in model.state_dict().items()}
    for _ in range(3):
        Inkling2ForConditionalGeneration.post_load_weights(model)
        assert all(
            torch.equal(value, checkpoint[name])
            for name, value in model.state_dict().items()
        )
    # A bias-only checkpoint reload also preserves all untouched weight rows.
    model.load_state_dict({"0.gate.bias": torch.ones(8)}, strict=False)
    Inkling2ForConditionalGeneration.post_load_weights(model)
    assert torch.equal(block.gate.weight, checkpoint["0.gate.weight"])
    assert torch.equal(block.gate.bias, torch.ones(8))


@pytest.mark.parametrize(
    "mode, visits, hip, backend_none, error",
    [
        ("per_token", 2, True, True, "looped visits"),
        ("stat", 1, False, True, "requires ROCm"),
        ("stat", 1, True, False, "backend=none"),
    ],
)
def test_model_rejects_unsupported_recording_before_build(
    monkeypatch, mode, visits, hip, backend_none, error
):
    from sglang.srt.models import inkling2 as model

    monkeypatch.setattr(
        model,
        "get_disagg",
        lambda: SimpleNamespace(encoder_only=False, language_only=False),
    )
    monkeypatch.setattr(
        model,
        "get_parallel",
        lambda: SimpleNamespace(
            dp_size=1, attn_cp_size=1, pp_group=SimpleNamespace(world_size=1)
        ),
    )
    monkeypatch.setattr(
        model,
        "get_exec",
        lambda: SimpleNamespace(
            comm=SimpleNamespace(enable_scattered_sconv=False),
            moe=SimpleNamespace(expert_distribution_recorder_mode=mode),
        ),
    )
    monkeypatch.setattr(model, "get_platform", lambda: SimpleNamespace(is_hip=hip))
    monkeypatch.setattr(
        model,
        "get_moe_a2a_backend",
        lambda: SimpleNamespace(is_none=lambda: backend_none),
    )
    with pytest.raises(ValueError, match=error):
        model.Inkling2ForConditionalGeneration(
            SimpleNamespace(
                text_config=SimpleNamespace(
                    num_layer_visits=visits, num_hidden_layers=1
                )
            )
        )


@pytest.mark.skipif(not _ON_ROCM, reason="Requires a ROCm GPU")
def test_recording_mask_updates_live_rows_under_graph_replay():
    from sglang.kernels.ops.moe.eplb_map_record import (
        mask_record_ids,
        record_physical_counts,
    )

    ids = torch.arange(8, dtype=torch.int32, device="cuda").repeat(4, 1)
    live = torch.tensor(3, dtype=torch.int32, device="cuda")
    counts = torch.zeros(8, dtype=torch.int32, device="cuda")

    def record():
        for rank in range(4):
            record_physical_counts(mask_record_ids(ids, live, rank * 2, 2), counts)

    record()  # warm compilation outside capture
    counts.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        record()
    counts.zero_()
    graph.replay()
    assert counts.tolist() == [3] * 8
    counts.zero_()
    live.fill_(1)
    graph.replay()
    assert counts.tolist() == [1] * 8


def test_identity_detection_checks_the_full_layer_row(monkeypatch):
    from sglang.srt.models.inkling_common import inkling2_moe as moe

    parallel = SimpleNamespace(
        moe_ep_size=EP, moe_ep_rank=0, moe_tp_size=1, moe_tp_rank=0
    )
    for order, identity in (
        (list(range(NUM_EXPERTS)), True),
        ([0, 1, 2, 3, 4, 5, 7, 6], False),
    ):
        _patch(monkeypatch, moe, parallel, order)
        experts = SimpleNamespace(num_global_experts=NUM_EXPERTS, ep_size=EP, ep_rank=0)
        moe.Inkling2Experts._init_placement(experts, 0, True)
        assert (experts.dispatch_info is None) == identity


def test_stopped_recorder_skips_mask_and_live_count_lookup(monkeypatch):
    from sglang.srt.models.inkling_common import inkling2_moe as moe

    monkeypatch.setattr(
        moe,
        "get_global_expert_distribution_recorder",
        lambda: SimpleNamespace(_hook_enabled=lambda: False),
    )
    monkeypatch.setattr(
        moe,
        "mask_record_ids",
        lambda *args: pytest.fail("mask allocated after recording stopped"),
    )
    moe.Inkling2MoE.record_experts(
        SimpleNamespace(_record_distribution=True), torch.zeros(2, 8), None
    )


def test_record_experts_checks_hook_once_before_masking(monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import Mock

    from sglang.srt.eplb.expert_distribution import _ExpertDistributionRecorderReal
    from sglang.srt.models.inkling_common import inkling2_moe as moe

    gather = Mock()
    recorder = _ExpertDistributionRecorderReal.__new__(_ExpertDistributionRecorderReal)
    recorder._hook_enabled = Mock(return_value=True)
    recorder._current_layer_idx = SimpleNamespace(value=0)
    recorder._current_debug_name = SimpleNamespace(value=None)
    recorder._accumulator = SimpleNamespace(
        get_single_pass_gatherer_key=lambda _: "stat"
    )
    recorder._single_pass_gatherers = {
        "stat": SimpleNamespace(on_select_experts=gather)
    }
    recorder.with_current_layer = lambda _: nullcontext()
    monkeypatch.setattr(
        moe, "get_global_expert_distribution_recorder", lambda: recorder
    )
    ids = torch.tensor([[0, 2], [1, 3], [0, 3]], dtype=torch.int32)
    moe.Inkling2MoE.record_experts(
        SimpleNamespace(
            _record_distribution=True,
            layer_id=0,
            experts=SimpleNamespace(num_physical_experts=4, ep_size=2, ep_rank=0),
        ),
        ids,
        SimpleNamespace(global_num_token_non_padded=torch.tensor(2)),
    )
    recorder._hook_enabled.assert_called_once_with()
    assert gather.call_args.kwargs["topk_ids"].tolist() == [[0, -1], [1, -1], [-1, -1]]


def test_placed_route_skips_logical_schedule_geometry(monkeypatch):
    from unittest.mock import Mock

    from sglang.kernels.ops.moe import inkling2_route_hip as route

    launch = Mock()
    monkeypatch.setattr(route, "_route_topk_metadata", {(1,): launch})
    monkeypatch.setattr(
        route.triton,
        "cdiv",
        lambda *_: pytest.fail("planned the discarded logical schedule"),
    )
    weights, ids, metadata, quantized = route.route_topk_metadata(
        torch.zeros(1, 2, 8), None, 1.0, torch.ones(1), 0, 8, 1, build_route=False
    )
    assert weights.shape == ids.shape == (2, 8)
    assert metadata is quantized is None
    assert not launch.call_args.kwargs["BUILD_ROUTE"]


def test_placed_gate_defers_tile_selection_to_physical_experts(monkeypatch):
    from unittest.mock import Mock

    from sglang.srt.models.inkling_common import inkling2_moe_hip as hip

    x = torch.zeros(2, 256, dtype=torch.bfloat16)
    monkeypatch.setattr(hip, "is_batch_invariant_mode_enabled", lambda: False)
    monkeypatch.setattr(hip, "_route_partials", lambda *_: True)
    monkeypatch.setattr(
        hip, "linear_k_group_partials", lambda *_, **__: torch.zeros(1, 2, 8)
    )
    monkeypatch.setattr(
        hip.experts_hip,
        "default_config",
        lambda *_: pytest.fail("picked a discarded logical tile"),
    )
    monkeypatch.setattr(hip.experts_hip, "activation_dtype", lambda _: torch.bfloat16)
    routed = Mock(return_value=(torch.zeros(2, 8), torch.zeros(2, 8), None, (x, None)))
    monkeypatch.setattr(hip, "route_topk_metadata", routed)
    gate = SimpleNamespace(
        topk=8,
        weight=x,
        bias=None,
        route_scale=1.0,
        _one=torch.ones(1),
        _native_k_group_stages=False,
    )
    experts = SimpleNamespace(
        w13_weight=torch.zeros(8, 1, dtype=torch.uint8),
        ep_rank=0,
        num_global_experts=8,
        dispatch_info=object(),
    )
    _, _, metadata, quantized = hip.gate_and_route(gate, experts, x)
    assert metadata is None
    assert quantized[0] is x
    assert not routed.call_args.kwargs["build_route"]


@pytest.mark.parametrize("consumes_count", [False, True])
def test_ep1_recorder_only_allocates_count_for_consumers(monkeypatch, consumes_count):
    from sglang.srt.model_executor import forward_batch_info as fb

    monkeypatch.setattr(fb, "get_parallel", lambda: SimpleNamespace(moe_ep_size=1))
    monkeypatch.setattr(
        fb,
        "get_exec",
        lambda: SimpleNamespace(
            moe=SimpleNamespace(expert_distribution_recorder_mode="stat")
        ),
    )
    monkeypatch.setattr(
        fb, "_inkling2_recorder_needs_token_count", lambda: consumes_count
    )
    monkeypatch.setattr(fb, "world_dp_gather_enabled", lambda: False)
    monkeypatch.setattr(fb, "_dp_tp_moe_masks_pad_rows", lambda: False)
    from sglang.srt.layers.moe import utils

    monkeypatch.setattr(
        utils,
        "get_moe_a2a_backend",
        lambda: SimpleNamespace(is_customized=lambda: False),
    )
    assert not fb.enable_num_token_non_padded()
    assert fb.enable_global_num_token_non_padded() == consumes_count


@pytest.mark.parametrize("local_consumer", [False, True])
def test_eager_batch_only_localizes_for_local_consumers(monkeypatch, local_consumer):
    from unittest.mock import Mock

    from sglang.srt.model_executor import model_runner as runner

    monkeypatch.setattr(runner, "enable_num_token_non_padded", lambda: local_consumer)
    monkeypatch.setattr(runner, "is_dsa_enable_prefill_cp", lambda: False)
    monkeypatch.setattr(runner, "is_mla_cp_enabled", lambda: False)
    localize = Mock()
    batch = SimpleNamespace(
        global_num_tokens_cpu=None,
        prepare_attn_tp_scatter_input=lambda _: None,
        global_num_token_non_padded=torch.tensor(2),
        attn_tp_sequence_sharded=True,
        set_local_num_token_non_padded=localize,
    )
    runner.ModelRunner._prepare_eager_forward_batch(
        SimpleNamespace(lora_manager=None, hisparse_coordinator=None), batch
    )
    assert localize.call_count == int(local_consumer)
    if local_consumer:
        localize.assert_called_once_with(sharded=True)


@pytest.mark.parametrize("recording", [False, True])
@pytest.mark.parametrize("host_count", [False, True])
@pytest.mark.parametrize("live", [0, 2, 4])
def test_ragged_recording_uses_live_prefix_without_changing_other_models(
    monkeypatch, recording, host_count, live
):
    from sglang.srt.model_executor import forward_batch_info as fb
    from sglang.srt.model_executor.forward_mode import ForwardMode

    monkeypatch.setattr(fb, "enable_global_num_token_non_padded", lambda: True)
    monkeypatch.setattr(fb, "enable_inkling2_recorder_token_count", lambda: recording)
    monkeypatch.setattr(fb, "_kernel_writes_metadata", lambda _: False)
    batch = SimpleNamespace(
        input_ids=torch.arange(4),
        forward_mode=ForwardMode.TARGET_VERIFY,
        ragged_verify_layout=SimpleNamespace(
            total_verify_tokens=live if host_count else None,
            qo_indptr_device=torch.tensor([0, live], dtype=torch.int32),
        ),
        num_token_non_padded=None,
    )
    fb.ForwardBatch._init_num_token_non_padded(
        batch, device=torch.device("cpu"), is_draft_worker=False
    )
    assert int(batch.global_num_token_non_padded) == (live if recording else 4)
    assert batch.global_num_token_non_padded_cpu == (
        (live if host_count else None) if recording else 4
    )
    assert batch.num_token_non_padded is None


@pytest.mark.parametrize("tp_size, ep_size", [(1, 1), (4, 1), (1, 2)])
def test_tensor_shards_record_once_and_expert_shards_keep_ownership(
    monkeypatch, tp_size, ep_size
):
    from contextlib import nullcontext

    from sglang.srt.models.inkling_common import inkling2_moe as moe

    monkeypatch.setattr(
        moe,
        "get_exec",
        lambda: SimpleNamespace(
            moe=SimpleNamespace(expert_distribution_recorder_mode="stat")
        ),
    )
    monkeypatch.setattr(moe, "Inkling2Gate", lambda _: None)
    counts = torch.zeros(4, dtype=torch.int64)

    def gather(recorded, **_):
        ids = recorded.flatten()
        valid = ids >= 0
        counts.scatter_add_(0, ids.masked_fill(~valid, 0).long(), valid.long())

    recorder = SimpleNamespace(
        _hook_enabled=lambda: True,
        with_current_layer=lambda _: nullcontext(),
        on_select_experts=gather,
    )
    monkeypatch.setattr(
        moe, "get_global_expert_distribution_recorder", lambda: recorder
    )
    ids = torch.tensor([[0, 2], [1, 3], [0, 3], [1, 2]], dtype=torch.int32)
    batch = SimpleNamespace(global_num_token_non_padded=torch.tensor(2))
    for ep_rank in range(ep_size):
        for tp_rank in range(tp_size):
            parallel = SimpleNamespace(
                moe_dp_size=1,
                moe_ep_size=ep_size,
                moe_ep_rank=ep_rank,
                moe_tp_size=tp_size,
                moe_tp_rank=tp_rank,
            )
            monkeypatch.setattr(moe, "get_parallel", lambda: parallel)
            monkeypatch.setattr(
                moe,
                "Inkling2Experts",
                lambda *args: SimpleNamespace(
                    num_physical_experts=4,
                    ep_size=ep_size,
                    ep_rank=ep_rank,
                    uses_hip_path=lambda: True,
                ),
            )
            layer = moe.Inkling2MoE(SimpleNamespace(n_routed_experts=4), 0, "p", None)
            assert layer._record_distribution == (tp_rank == 0)
            layer.record_experts(ids, batch)
    assert counts.tolist() == [1, 1, 1, 1]


@pytest.mark.skipif(not _ON_ROCM, reason="Requires a ROCm GPU")
@pytest.mark.parametrize("runner", ["decode", "prefill"])
@pytest.mark.parametrize("host_count", [False, True])
def test_ragged_live_prefix_records_in_eager_and_captured_replay(
    monkeypatch, runner, host_count
):
    from contextlib import nullcontext

    from sglang.kernels.ops.moe.eplb_map_record import record_physical_counts
    from sglang.srt.model_executor import forward_batch_info as fb
    from sglang.srt.model_executor.cuda_graph_buffer_registry import (
        build_decode_registry,
        build_prefill_registry,
    )
    from sglang.srt.models.inkling_common import inkling2_moe as moe
    from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout

    monkeypatch.setattr(fb, "enable_global_num_token_non_padded", lambda: True)
    monkeypatch.setattr(fb, "enable_inkling2_recorder_token_count", lambda: True)
    monkeypatch.setattr(fb, "_kernel_writes_metadata", lambda _: False)

    def layout_for(live):
        if host_count:
            return RaggedVerifyLayout.from_verify_lens(
                verify_lens_cpu=[1] * live, device=torch.device("cuda"), grid=[4]
            )
        return RaggedVerifyLayout.from_verify_lens_device(
            verify_lens=torch.ones(live, dtype=torch.int32, device="cuda"),
            graph_num_tokens=4,
        )

    original = SimpleNamespace(
        input_ids=torch.arange(4, device="cuda"),
        ragged_verify_layout=layout_for(2),
        num_token_non_padded=None,
    )
    fb.ForwardBatch._init_num_token_non_padded(
        original, device=torch.device("cuda"), is_draft_worker=False
    )
    counts = torch.zeros(4, dtype=torch.int64, device="cuda")
    ids = torch.tensor([[0, 2], [1, 3], [0, 3], [1, 2]], device="cuda")
    recorder = SimpleNamespace(
        _hook_enabled=lambda: True,
        with_current_layer=lambda _: nullcontext(),
        on_select_experts=lambda recorded, **_: record_physical_counts(
            recorded, counts
        ),
    )
    monkeypatch.setattr(
        moe, "get_global_expert_distribution_recorder", lambda: recorder
    )
    layer = SimpleNamespace(
        _record_distribution=True,
        layer_id=0,
        experts=SimpleNamespace(num_physical_experts=4, ep_size=1, ep_rank=0),
    )
    moe.Inkling2MoE.record_experts(layer, ids, original)
    assert counts.tolist() == [1, 1, 1, 1]
    kwargs = dict(
        device=torch.device("cuda"),
        max_bs=4,
        max_num_token=4,
        cache_loc_dtype=torch.int64,
        enable_global_num_token_non_padded=True,
        share_pool=False,
    )
    builder = build_prefill_registry
    if runner == "decode":
        builder = build_decode_registry
        kwargs.update(seq_len_fill_value=0, register_global_num_tokens=False)
    registry = builder(**kwargs)
    scalar = registry.get_slot("global_num_token_non_padded").buffer
    scalar.fill_(4)
    pointer = scalar.data_ptr()
    captured = SimpleNamespace(
        global_num_token_non_padded=scalar,
        ragged_verify_layout=original.ragged_verify_layout.padded_to_bucket(
            padded_bs=4, cap=4
        ),
    )
    assert int(captured.ragged_verify_layout.qo_indptr_device[-1]) == 4

    def record():
        moe.Inkling2MoE.record_experts(layer, ids, captured)

    record()  # warm all kernels outside capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        record()
    for live, expected in ((2, [1, 1, 1, 1]), (1, [1, 0, 1, 0])):
        original.ragged_verify_layout = layout_for(live)
        # Existing row metadata deliberately still describes the four-row tier.
        original.global_num_token_non_padded_cpu = 4
        original.global_num_token_non_padded = torch.tensor(4, device="cuda")
        registry.fill_from(
            original,
            raw_bs=live,
            padded_bs=4,
            raw_num_tokens=4,
            padded_num_tokens=4,
        )
        assert scalar.data_ptr() == pointer
        counts.zero_()
        graph.replay()
        assert counts.tolist() == expected


@pytest.mark.skipif(not _ON_ROCM, reason="Requires a ROCm GPU")
def test_replicated_input_records_global_live_rows_during_replay(monkeypatch):
    from contextlib import nullcontext

    from sglang.kernels.ops.moe.eplb_map_record import record_physical_counts
    from sglang.srt.models.inkling_common import inkling2_moe as moe

    ids = torch.tensor([[0, 2], [1, 3], [0, 3]], dtype=torch.int32, device="cuda")
    live = torch.tensor(2, dtype=torch.int32, device="cuda")
    batch = SimpleNamespace(
        global_num_token_non_padded=live,
        num_token_non_padded=torch.tensor(1, device="cuda"),
    )
    counts = torch.zeros(1, 4, dtype=torch.int64, device="cuda")
    for rank in range(2):
        recorder = SimpleNamespace(
            _hook_enabled=lambda: True,
            with_current_layer=lambda _: nullcontext(),
            on_select_experts=lambda recorded, **_: record_physical_counts(
                recorded, counts
            ),
        )
        monkeypatch.setattr(
            moe, "get_global_expert_distribution_recorder", lambda: recorder
        )
        obj = SimpleNamespace(
            _record_distribution=True,
            layer_id=0,
            experts=SimpleNamespace(num_physical_experts=4, ep_size=2, ep_rank=rank),
        )

        def record():
            moe.Inkling2MoE.record_experts(obj, ids, batch)

        record()
        counts.zero_()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            record()
        counts.zero_()
        graph.replay()
        expected = torch.tensor(
            [[1, 1, 0, 0]] if rank == 0 else [[0, 0, 1, 1]], device="cuda"
        )
        assert torch.equal(counts, expected)
        live.fill_(1)
        counts.zero_()
        graph.replay()
        assert int(counts.sum()) == 1
        live.fill_(2)


@pytest.mark.skipif(not _ON_ROCM, reason="Requires a ROCm GPU")
@pytest.mark.parametrize("runner", ["decode", "prefill"])
def test_graph_registry_replay_records_only_global_live_rows(monkeypatch, runner):
    from contextlib import nullcontext

    from sglang.kernels.ops.moe.eplb_map_record import record_physical_counts
    from sglang.srt.model_executor.cuda_graph_buffer_registry import (
        build_decode_registry,
        build_prefill_registry,
    )
    from sglang.srt.models.inkling_common import inkling2_moe as moe

    kwargs = {
        "device": torch.device("cuda"),
        "max_bs": 4,
        "max_num_token": 4,
        "cache_loc_dtype": torch.int64,
        "enable_global_num_token_non_padded": True,
        "share_pool": False,
    }
    builder = build_prefill_registry
    if runner == "decode":
        builder = build_decode_registry
        kwargs.update(seq_len_fill_value=0, register_global_num_tokens=False)
    registry = builder(**kwargs)
    global_count = registry.get_slot("global_num_token_non_padded").buffer
    global_count.fill_(4)
    ids = torch.tensor([[0, 2], [1, 3], [0, 3], [1, 2]], device="cuda")
    counts = torch.zeros(1, 4, dtype=torch.int64, device="cuda")
    recorder = SimpleNamespace(
        _hook_enabled=lambda: True,
        with_current_layer=lambda _: nullcontext(),
        on_select_experts=lambda recorded, **_: record_physical_counts(
            recorded, counts
        ),
    )
    monkeypatch.setattr(
        moe, "get_global_expert_distribution_recorder", lambda: recorder
    )
    batch = SimpleNamespace(global_num_token_non_padded=global_count)

    def record():
        for rank in range(2):
            moe.Inkling2MoE.record_experts(
                SimpleNamespace(
                    _record_distribution=True,
                    layer_id=0,
                    experts=SimpleNamespace(
                        num_physical_experts=4, ep_size=2, ep_rank=rank
                    ),
                ),
                ids,
                batch,
            )

    record()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        record()
    for live, expected in ((2, [1, 1, 1, 1]), (0, [0, 0, 0, 0])):
        registry.fill_from(
            SimpleNamespace(
                global_num_token_non_padded_cpu=live,
                global_num_token_non_padded=None,
                num_token_non_padded=None,
            ),
            raw_bs=live,
            padded_bs=4,
            raw_num_tokens=live,
            padded_num_tokens=4,
        )
        counts.zero_()
        graph.replay()
        assert counts.tolist() == [expected]


def test_small_single_pass_per_token_recording_reaches_model_build(monkeypatch):
    from sglang.srt.models import inkling2 as model

    monkeypatch.setattr(
        model,
        "get_disagg",
        lambda: SimpleNamespace(encoder_only=False, language_only=False),
    )
    monkeypatch.setattr(
        model,
        "get_parallel",
        lambda: SimpleNamespace(
            dp_size=1, attn_cp_size=1, pp_group=SimpleNamespace(world_size=1)
        ),
    )
    monkeypatch.setattr(
        model,
        "get_exec",
        lambda: SimpleNamespace(
            comm=SimpleNamespace(enable_scattered_sconv=False),
            moe=SimpleNamespace(
                expert_distribution_recorder_mode="per_token", enable_eplb=False
            ),
        ),
    )
    monkeypatch.setattr(model, "get_platform", lambda: SimpleNamespace(is_hip=True))
    monkeypatch.setattr(
        model, "get_moe_a2a_backend", lambda: SimpleNamespace(is_none=lambda: True)
    )

    class ReachedModelBuild(Exception):
        pass

    def build(*args):
        raise ReachedModelBuild()

    monkeypatch.setattr(model, "Inkling2CausalLLM", build)
    with pytest.raises(ReachedModelBuild):
        model.Inkling2ForConditionalGeneration(
            SimpleNamespace(
                text_config=SimpleNamespace(num_layer_visits=48, num_hidden_layers=48)
            )
        )


def test_context_parallel_recording_rejected_before_model_build(monkeypatch):
    from sglang.srt.models import inkling2 as model

    monkeypatch.setattr(
        model,
        "get_disagg",
        lambda: SimpleNamespace(encoder_only=False, language_only=False),
    )
    monkeypatch.setattr(
        model,
        "get_parallel",
        lambda: SimpleNamespace(
            dp_size=1, attn_cp_size=2, pp_group=SimpleNamespace(world_size=1)
        ),
    )
    monkeypatch.setattr(
        model,
        "get_exec",
        lambda: SimpleNamespace(
            comm=SimpleNamespace(enable_scattered_sconv=False),
            moe=SimpleNamespace(expert_distribution_recorder_mode="stat"),
        ),
    )
    with pytest.raises(ValueError, match="does not support context parallelism"):
        model.Inkling2ForConditionalGeneration(None)


@pytest.mark.skipif(not _ON_ROCM, reason="Requires a ROCm GPU")
@pytest.mark.parametrize("tokens", [1, 2, 4])
@pytest.mark.parametrize("quant", ["nvfp4", "mxfp8"])
def test_placed_route_skips_logical_schedule_without_changing_gate_or_quant(
    tokens, quant
):
    from sglang.kernels.ops.moe.inkling2_route_hip import route_topk_metadata

    torch.manual_seed(33)
    partials = torch.randn(2, tokens, 64, device="cuda")
    x = torch.randn(tokens, 256, device="cuda").bfloat16()
    args = (
        partials,
        None,
        2.5,
        torch.ones(1, device="cuda"),
        0,
        32,
        16,
        x,
        quant,
        torch.bfloat16,
    )
    ref = route_topk_metadata(*args)
    got = route_topk_metadata(*args, build_route=False)
    assert got[2] is None and ref[2] is not None
    assert torch.equal(ref[0], got[0]) and torch.equal(ref[1], got[1])
    for expected, actual in zip(ref[3], got[3]):
        assert (expected is None and actual is None) or torch.equal(expected, actual)
