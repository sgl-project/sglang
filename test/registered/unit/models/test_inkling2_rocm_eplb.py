"""Inkling2 expert placement (--init-expert-location, --ep-num-redundant-experts) on the
ROCm expert path: each rank loads the logical experts its physical slots name, the
gate's logical ids go to physical ones that every rank agrees on, and the ranks'
partial sums add up to the same output as the trivial placement."""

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
# no replicas: a permutation, which the gate absorbs (Inkling2MoE.order_gate)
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
def test_redundant_experts_without_placement_warn(monkeypatch, caplog):
    """--ep-num-redundant-experts without --init-expert-location: no dispatch, so the
    replicas are loaded but never routed to."""
    from sglang.srt.models.inkling_common import inkling2_moe as moe

    parallel = SimpleNamespace(
        moe_tp_size=1, moe_tp_rank=0, moe_ep_size=EP, moe_ep_rank=0
    )
    _patch(monkeypatch, moe, parallel, list(range(NUM_EXPERTS)) + [0, 1])
    monkeypatch.setattr(
        moe, "ExpertLocationDispatchInfo", SimpleNamespace(init_new=lambda _: None)
    )
    monkeypatch.setattr(moe, "_warned", set())
    monkeypatch.setattr(moe.Inkling2Experts, "uses_hip_path", lambda self: True)
    with caplog.at_level("WARNING", logger=moe.__name__):
        experts = moe.Inkling2Experts(_config(), NUM_EXPERTS, "p.", None, layer_id=0)
    assert "--init-expert-location" in caplog.text
    assert experts.dispatch_info is None and experts.num_physical_experts == 10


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
                    assert torch.equal(
                        experts.w2_weight, checkpoint["w2_weight"][slots]
                    )
                if physical_to_logical is PERMUTED:
                    # the reordered gate emits physical ids; nothing maps them
                    assert experts.dispatch_info is None
                    assert experts.gate_order.tolist() == PERMUTED
                    routed = torch.tensor(PERMUTED).argsort().cuda()[ids].int()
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
def test_ordered_gate_routes_to_physical_experts(tokens):
    """order_gate's router rows in physical order pick the same experts, as physical
    ids, with the same weights."""
    from sglang.srt.model_loader.utils import set_default_torch_dtype
    from sglang.srt.models.inkling_common import inkling2_moe as moe

    num_experts = 64
    order = torch.randperm(num_experts, generator=torch.Generator().manual_seed(1))
    config = SimpleNamespace(
        num_experts_per_tok=8,
        route_scale=2.5,
        n_routed_experts=num_experts,
        hidden_size=512,
        use_gate_bias=True,
    )
    torch.manual_seed(tokens)
    with torch.no_grad(), torch.device("cuda"), set_default_torch_dtype(torch.bfloat16):
        gate = moe.Inkling2Gate(config)
        gate.weight.normal_()
        gate.bias.normal_(std=0.1)
        x = torch.randn(tokens, 512)
        weights, ids = gate(x)
        stand_in = SimpleNamespace(experts=SimpleNamespace(gate_order=order), gate=gate)
        moe.Inkling2MoE.order_gate(stand_in)
        physical_weights, physical_ids = gate(x)
    assert torch.equal(order.cuda()[physical_ids.long()], ids.long())
    assert torch.equal(physical_weights, weights)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
