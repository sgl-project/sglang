"""Dispatch gate, fallback and load order of the opt-in two-launch MoE front (SGLANG_OPT_USE_INKLING2_MOE_FRONT2K) in
Inkling2's AITER MoE module, and on gfx950 the rows the gate opens with the in-tree fused-MoE table. No kernels run;
the kernels' bitwise check against AITER's chain is test_fused_front_matches_aiter_chain in test_inkling2_moe_rocm.py."""

import os
import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=20, suite="base-b-test-1-gpu-small-amd-mi35x")

moe = pytest.importorskip("sglang.srt.models.inkling_common.inkling2_moe_aiter")


def _experts(front, front2k):
    return SimpleNamespace(aiter_moe=SimpleNamespace(front=front, front2k=front2k))


def _x(rows):
    return SimpleNamespace(shape=(rows, 4608))


GATE = SimpleNamespace(topk=8, bias=object())


def test_knob_off_state_is_none():
    assert envs.SGLANG_OPT_USE_INKLING2_MOE_FRONT2K.default is False
    with envs.SGLANG_OPT_USE_INKLING2_MOE_FRONT2K.override(False):
        assert moe._front2k_state(SimpleNamespace(), SimpleNamespace()) is None


def test_small_batches_keep_the_fused_front_rule():
    assert moe.uses_fused_front(_experts(object(), None), GATE, _x(16))
    assert not moe.uses_fused_front(_experts(None, None), GATE, _x(16))


def test_front2k_rows_only_where_the_layer_covers_them():
    experts = _experts(object(), frozenset(range(65, 513)))
    assert moe.uses_fused_front(experts, GATE, _x(65))
    assert moe.uses_fused_front(experts, GATE, _x(512))
    # between the fronts: AITER's own path
    assert not moe.uses_fused_front(experts, GATE, _x(17))
    assert not moe.uses_fused_front(experts, GATE, _x(513))
    # knob off / layer not covered
    assert not moe.uses_fused_front(_experts(object(), None), GATE, _x(128))


def test_other_gates_fall_back():
    experts = _experts(object(), frozenset({128}))
    assert not moe.uses_fused_front(
        experts, SimpleNamespace(topk=4, bias=object()), _x(128)
    )
    assert not moe.uses_fused_front(
        experts, SimpleNamespace(topk=8, bias=None), _x(128)
    )


def test_spans():
    assert moe._spans({65, 66, 67, 70}) == "65-67, 70"


def _prepare(monkeypatch, front2k):
    """moe.prepare on stand-in experts with AITER's conversions stubbed and front2k standing in for _front2k_state.
    Returns the experts and what front2k saw: the layout it was given and the w13 weight at that moment."""
    experts = torch.nn.Module()
    for name in ("w13", "w2"):
        for suffix, shape in (
            ("_weight", (2, 4, 4)),
            ("_scale", (2, 4, 1)),
            ("_amax", (2,)),
            ("_outer_scale_denominator", (1,)),
        ):
            dtype = torch.uint8 if suffix in ("_weight", "_scale") else torch.float32
            param = torch.nn.Parameter(
                torch.zeros(shape, dtype=dtype), requires_grad=False
            )
            setattr(experts, name + suffix, param)
    experts.ep_rank, experts.num_global_experts = 0, 2
    converted = {
        name: (
            torch.ones(2, 4, 4, dtype=torch.uint8),
            torch.ones(2, 4, 1, dtype=torch.uint8),
        )
        for name in ("w13", "w2")
    }
    seen = {}

    def front2k_state(experts, layout):
        seen["layout"], seen["w13"] = layout, experts.w13_weight.data.clone()
        return front2k(experts, layout)

    monkeypatch.setattr(moe, "_converted", lambda experts, tensors: converted)
    monkeypatch.setattr(
        moe,
        "_weight_view",
        lambda experts, name: getattr(experts, name + "_weight").data,
    )
    monkeypatch.setattr(
        moe, "_scale_view", lambda experts, name: getattr(experts, name + "_scale").data
    )
    monkeypatch.setattr(moe, "_quant_dtype", lambda fp8: "quant_dtype")
    monkeypatch.setattr(moe, "_front_state", lambda experts, layout: None)
    monkeypatch.setattr(moe, "_front2k_state", front2k_state)
    return experts, seen


def test_front2k_is_resolved_before_the_weights_are_converted(monkeypatch):
    """AITER's config lookup can raise: the layer must still be as it was, so the load can be retried."""

    def fails(experts, layout):
        raise RuntimeError("no config")

    experts, _ = _prepare(monkeypatch, fails)
    with pytest.raises(RuntimeError, match="no config"):
        moe.prepare(experts)
    assert not experts.w13_weight.data.any() and not experts.w2_weight.data.any()
    assert not experts.w13_scale.data.any() and not experts.w2_scale.data.any()
    monkeypatch.setattr(moe, "_front2k_state", lambda experts, layout: None)
    moe.prepare(experts)  # the retry
    assert experts.w13_weight.data.all() and experts.w2_weight.data.all()


@pytest.mark.parametrize("rows", [None, frozenset({65, 66})])
def test_state_always_carries_front2k(monkeypatch, rows):
    experts, seen = _prepare(monkeypatch, lambda experts, layout: rows)
    state = moe.prepare(experts)
    assert state.front2k == rows
    # resolved from the layout the front is resolved from, before the weights moved
    assert {"w13", "w2", "gate_mode", "quant_dtype"} <= set(vars(seen["layout"]))
    assert not seen["w13"].any() and experts.w13_weight.data.all()


_needs_gfx950 = pytest.mark.skipif(
    torch.version.hip is None
    or not torch.cuda.is_available()
    or "gfx95" not in torch.cuda.get_device_properties(0).gcnArchName,
    reason="the in-tree fused-MoE rows are gfx950's",
)


@_needs_gfx950
@pytest.mark.parametrize("fp8", [False, True])
def test_intree_table_opens_every_front2k_row(monkeypatch, tmp_path, fp8):
    """With the knob on and the in-tree fused-MoE rows installed, AITER's own resolver picks, at every row count of
    65-256 on Inkling-2-Small at TP8, a two-stage config that reads the two-launch front's input (block_m 32,
    pre-quantized MX). The 512-token rows (257-512) are block_m 64 since #58965, so the front stays off there; a row
    tuned again with another tile or mode would turn it off at that row too, with only a log."""
    pytest.importorskip("aiter")
    import aiter.fused_moe as fused_moe
    from aiter import dtypes

    from sglang.srt.utils.aiter_tuned_tables import TABLES, install_intree_table

    table = next(t for t in TABLES if t.env == "AITER_CONFIG_FMOE")
    if table.env in os.environ:
        monkeypatch.setenv(table.env, os.environ[table.env])
    else:
        monkeypatch.delenv(table.env, raising=False)
    monkeypatch.setattr(fused_moe, "cfg_2stages", None)
    fused_moe.get_2stage_cfgs.cache_clear()
    install_intree_table(table, table.csv_paths(), out_dir=str(tmp_path))
    # one EP8 rank of Inkling-2-Small: 48 local experts, hidden 4608, intermediate 2304 (FP4 packs two per byte),
    # and its gate and up caps
    pack = 1 if fp8 else 2
    state = SimpleNamespace(
        w13=torch.empty(48, 2 * 2304, 4608 // pack, device="meta"),
        w2=torch.empty(48, 4608, 2304 // pack, device="meta"),
        gate_mode="interleave" if fp8 else "separated",
        quant_dtype=dtypes.fp8 if fp8 else dtypes.fp4x2,
    )
    experts = SimpleNamespace(gate_cap=4.0, up_cap=25.0)
    try:
        with envs.SGLANG_OPT_USE_INKLING2_MOE_FRONT2K.override(True):
            rows = moe._front2k_state(experts, state)
    finally:
        fused_moe.get_2stage_cfgs.cache_clear()
    assert rows == frozenset(range(65, 257))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
