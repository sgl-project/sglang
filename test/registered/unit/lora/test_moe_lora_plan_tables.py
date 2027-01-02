from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from sglang.kernels.ops.lora.moe.activation import ActivationFn
from sglang.srt.lora.moe import plan as ep
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _packaged_plans(monkeypatch):
    monkeypatch.delenv("SGLANG_LORA_MOE_CONFIG_DIR", raising=False)
    ep._load_plans.cache_clear()
    try:
        yield
    finally:
        ep._load_plans.cache_clear()


@pytest.fixture
def override_table(tmp_path, monkeypatch):
    path = tmp_path / "sm100.plans.json"
    data = json.loads((Path(ep._CONFIG_DIR) / path.name).read_text())
    monkeypatch.setenv("SGLANG_LORA_MOE_CONFIG_DIR", str(tmp_path))

    def write():
        path.write_text(json.dumps(data))
        ep._load_plans.cache_clear()

    return data, write


_EPILOGUE_ROW = "prefill.per_expert.cutedsl_blockscaled"


def _select(
    family,
    vendor,
    rank,
    *,
    shared=False,
    experts=256,
    hidden=4096,
    act_scale="static",
    arch="sm100",
):
    return ep.resolve_plans(
        quant_family=family,
        vendor=vendor,
        architecture=arch,
        is_shared_outer=shared,
        physical_rank=rank,
        activation=ActivationFn.SILU,
        hidden_size=hidden,
        num_local_experts=experts,
        act_scale=act_scale,
    )


def test_decode_down_a():
    def width(row, tokens):
        return row.for_tokens(tokens).tiles.config_for(tokens).down_a["BLOCK_SIZE_N"]

    # H=5120 exceeds the SM90 domain, so the fallback must also get the tile.
    fallback = _select(
        "mxfp4", "marlin", 64, shared=True, experts=96, hidden=5120, arch="sm90"
    )[ep.Phase.DECODE]
    assert width(fallback, 32) == 16
    assert width(fallback, 33) == 64
    for rank, n in ((8, 16), (16, 8)):
        row = _select("mxfp4", "marlin", rank, arch="sm90")[ep.Phase.DECODE]
        assert width(row, 32) == n

    per_row = _select("mxfp4", "cutedsl_w4a16", 4, shared=True)[ep.Phase.DECODE]
    assert width(per_row, 32) == 8
    for experts, limit in ((96, 32), (97, 16)):
        row = _select("mxfp4", "cutedsl", 64, shared=True, experts=experts)[
            ep.Phase.DECODE
        ]
        assert width(row, limit) == 16
        assert width(row, limit + 1) == 64
        assert width(row, 24) == (16 if experts == 96 else 64)
    wide = _select("mxfp4", "cutedsl_w4a16", 129, shared=True)[ep.Phase.DECODE]
    assert width(wide, 8) == 64


def test_decode_down_a_override(override_table):
    data, write = override_table

    def width():
        write()
        row = _select("mxfp4", "marlin", 64, shared=True)[ep.Phase.DECODE]
        return row.for_tokens(32).tiles.config_for(32).down_a["BLOCK_SIZE_N"]

    assert width() == 8
    rule = next(t for t in data["decode_down_a"] if t["family"] == "per_row")
    rule["block_size_n"] = 16
    assert width() == 16
    # The packaged per-expert row already has its own token ladder.
    explicit = _select("mxfp4", "marlin", 64)[ep.Phase.DECODE]
    assert explicit.for_tokens(8).tiles.bounds[:2] == (4, 16)
    assert explicit.for_tokens(8).tiles.config_for(8).down_a["BLOCK_SIZE_N"] == 64
    del data["decode_down_a"]
    assert width() == 64


@pytest.mark.parametrize("layout", ["route_major", "expert_major"])
def test_fixed_mxfp4_single_layout(override_table, monkeypatch, layout):
    from unittest.mock import Mock

    import torch

    from sglang.srt.environ import envs
    from sglang.srt.layers.moe.utils import MoeRunnerBackend
    from sglang.srt.lora.moe import runner

    data, write = override_table
    for row in (*data["scenarios"], *data["fallback"]):
        row["base_gemm_rows"] = layout
    write()
    layer = Mock(hidden_size=5120, num_local_experts=192, intermediate_size=2304)
    layer.moe_runner_config = Mock(activation="silu", top_k=6, swiglu_limit=None)
    layer.w2_weight.device.type = "cuda"
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (10, 3))
    monkeypatch.setattr(runner.MoeLoraRunner, "_admit", lambda _: "mxfp4")
    monkeypatch.setattr(
        runner, "get_moe_runner_backend", lambda: MoeRunnerBackend.LORA_CUTEDSL
    )

    # Exercise the real schedule and provider lookup without CUDA initialization.
    provider = runner.select_provider_cls(layout, "mxfp4", "cutedsl_w4a16")

    def bind(self, info):
        self.quant_info, self._gate_up_slices = info, 2

    convert = Mock(return_value=layer)
    monkeypatch.setattr(provider.contract.quant_info_cls, "from_layer", convert)
    monkeypatch.setattr(provider, "__init__", bind)
    with envs.SGLANG_LORA_MOE_W4A16.override(True):
        bound = runner.MoeLoraRunner.from_layer(
            layer, physical_rank=64, is_shared_outer=True
        )
    assert bound.providers["route_major"] is bound.providers["expert_major"]
    assert all(
        v.base_gemm_rows == layout for p in bound.plans.values() for v in p.variants
    )
    convert.assert_called_once_with(layer)


def test_small_w4a16_plan(override_table):
    data, write = override_table

    def choose(rank, quant="mxfp4", phase=ep.Phase.DECODE, experts=192):
        return _select(quant, "cutedsl_w4a16", rank, shared=True, experts=experts)[
            phase
        ]

    write()
    for r in (32, 64):
        schedule = choose(r)
        small = schedule.for_tokens(32)
        assert small.name == "decode.shared.cutedsl_w4a16"
        assert small.tiles.config_for(32).down_a["BLOCK_SIZE_N"] == 8
        assert schedule.bounds == (32, 960, 1 << 30)
        grouped = schedule.for_tokens(33)
        assert grouped.plan.gate_up_a.family is ep.AFamily.TOKEN_GROUPED
        assert schedule.for_tokens(960) is grouped
        assert schedule.for_tokens(961).name == "decode.shared"
    assert choose(32, experts=96).for_tokens(36).name == "decode.shared"
    assert choose(64, experts=384).for_tokens(36).name == grouped.name
    unbounded = choose(16).for_tokens(33)
    assert unbounded.name == "decode.shared.cutedsl_w4a16"
    assert unbounded.max_tokens is None
    for rank in (48, 96):
        assert choose(rank).for_tokens(32).name == "decode.shared"
        assert choose(rank).for_tokens(33).name == "decode.shared"
    assert choose(64, "nvfp4").for_tokens(32).name == "decode.shared"
    assert choose(64, phase=ep.Phase.PREFILL).for_tokens(32).name == "prefill.shared"

    row = next(r for r in data["scenarios"] if "when" in r)
    row["max_rank"] = row.pop("when")[0]["max_rank"]
    write()
    assert choose(64).for_tokens(16).name == grouped.name


def test_schedule_first_match_and_bounds(override_table):
    data, write = override_table
    row = next(r for r in data["scenarios"] if "when" in r)
    row["when"] = [{"max_tokens": n} for n in (8, 4, 32)]
    row["tiles"] = [{"max_tokens": 16}, {"max_tokens": 48}, {}]
    write()
    # Keep the packaged large-batch scenario out of this synthetic ladder.
    schedule = _select("mxfp4", "cutedsl_w4a16", 64, shared=True, experts=96)[
        ep.Phase.DECODE
    ]
    assert [p.max_tokens for p in schedule.variants] == [8, 32, None]
    assert schedule.bounds == (8, 16, 32, 1 << 30)
    assert [schedule.for_tokens(n) for n in (8, 9, 33)] == list(schedule.variants)


def test_invalid_when(override_table):
    data, write = override_table
    row = next(r for r in data["scenarios"] if "when" in r)
    for clauses in (
        [],
        [{}],
        [{"when": []}],
        [{"layout": "shared"}],
        [{"plan": {}}],
        [{"unknown": 1}],
    ):
        row["when"] = clauses
        write()
        with pytest.raises(ValueError, match=r"decode.shared.cutedsl_w4a16.*when"):
            ep._load_plans("sm100")


def test_shared_decode_plan_respects_vendor_and_family():
    def row(family, vendor, experts=256):
        return _select(family, vendor, 16, shared=True, experts=experts)[
            ep.Phase.DECODE
        ].for_tokens(32)

    for family in ("nvfp4", "mxfp4", "fp8", "fp8_channel", "fp8_tensor", "mxfp8"):
        assert row(family, "marlin").name == "decode.shared.marlin", family
    assert row("fp8", "cutedsl").name == "decode.shared"
    assert row("nvfp4", "cutedsl_w4a16").name == "decode.shared.cutedsl_w4a16"
    wide = _select("nvfp4", "cutedsl_w4a16", 32, shared=True)[ep.Phase.DECODE]
    assert wide.for_tokens(32).name == "decode.shared"
    assert row("fp8", "marlin", experts=512).name == "decode.shared.marlin"
    for vendor in ("cutedsl", "triton"):
        large_fp8 = row("fp8", vendor, experts=512)
        assert (large_fp8.name, large_fp8.base_gemm_rows) == (
            "decode.shared.fp8.e_ge512",
            "expert_major",
        )


@pytest.mark.parametrize(
    "defect",
    (
        "wildcard",
        "token_dense_b_act",
        "epilogue_with_shared_finalize",
        "per_expert_token_a",
        "rank_multiple",
        "act_scale",
    ),
)
def test_invalid_unselected_rows_fail_at_load(override_table, defect):
    data, write = override_table
    rows = {row["name"]: row for row in (*data["scenarios"], *data["fallback"])}
    if defect == "rank_multiple":
        rows[_EPILOGUE_ROW]["rank_multiple"] = 0
        error = "rank_multiple"
    elif defect == "act_scale":
        rows[_EPILOGUE_ROW]["act_scale"] = ["per_block"]
        error = "act_scale"
    elif defect == "wildcard":
        row = rows["decode.shared"]
        row["layout"] = None
        error = "requires shared-outer down-B ownership"
    elif defect == "token_dense_b_act":
        row = rows["prefill.shared"]
        row["plan"]["gate_up_a_family"] = "token_dense"
        error = "only a standalone per_row gate/up B"
    elif defect == "epilogue_with_shared_finalize":
        rows["prefill.shared"]["plan"]["down_b_family"] = "epilogue"
        error = "epilogue down-B requires a materialized finalize"
    else:
        row = rows["fallback.prefill.per_expert"]
        row["plan"]["gate_up_a_family"] = "token_grouped"
        error = "requires shared-outer A ownership"
    write()
    with pytest.raises(ValueError, match=error):
        _select("bf16", "cutedsl", 16)  # selects none of the rows above


@pytest.mark.parametrize(
    "family,vendor,rank,scale_mode,fused",
    [
        ("nvfp4", "cutedsl", 0, "static", False),
        ("nvfp4", "cutedsl", 8, "static", True),
        ("nvfp4", "cutedsl", 9, "static", False),
        ("nvfp4", "cutedsl", 16, "per_token", True),
        ("nvfp4", "cutedsl", 24, "per_token", False),
        ("nvfp4", "marlin", 16, "static", False),
        ("mxfp4", "cutedsl", 16, "static", True),
        ("mxfp8", "cutedsl", 16, "static", True),
    ],
)
def test_epilogue_selection(family, vendor, rank, scale_mode, fused):
    prefill = _select(family, vendor, rank, act_scale=scale_mode)[
        ep.Phase.PREFILL
    ].for_tokens(32)
    assert prefill.name == (_EPILOGUE_ROW if fused else "prefill.per_expert")
    assert prefill.plan.down_b.family is (
        ep.BFamily.EPILOGUE if fused else ep.BFamily.GROUPED
    )


def test_override_tables_may_set_a_rank_floor(override_table):
    data, write = override_table
    next(r for r in data["scenarios"] if r["name"] == _EPILOGUE_ROW)["min_rank"] = 16
    write()
    assert (
        _select("nvfp4", "cutedsl", 8)[ep.Phase.PREFILL].for_tokens(32).name
        == "prefill.per_expert"
    )
    assert (
        _select("nvfp4", "cutedsl", 16)[ep.Phase.PREFILL].for_tokens(32).name
        == _EPILOGUE_ROW
    )


def test_epilogue_down_b_plans_need_the_bridge_and_own_the_delta():
    plan = _select("nvfp4", "cutedsl", 16)[ep.Phase.PREFILL].for_tokens(32).plan
    for late in (dict(down_overlap=ep.DownOverlap.DOWN_A), dict(down_b_into_base=True)):
        with pytest.raises(ValueError, match="epilogue down-B"):
            replace(plan, **late)
    for site, is_shared_outer in ((ep.Site.GATE_UP, False), (ep.Site.DOWN, True)):
        with pytest.raises(ValueError, match="per-expert down delta"):
            ep.BSpec(site, ep.BFamily.EPILOGUE, is_shared_outer=is_shared_outer)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
