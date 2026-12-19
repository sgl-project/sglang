import json
from dataclasses import replace

import pytest

from sglang.srt.lora.dense import plan
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def test_plan_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("SGLANG_LORA_DENSE_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(plan, "load_plans", plan.load_plans.__wrapped__)
    path = tmp_path / "test.plans.json"
    data = {
        "rows": [
            {
                "name": "wo",
                "phase": "decode",
                "kinds": ["grouped_wo_a"],
                "spec": {"block_size": 32},
            },
            {"name": "explicit", "phase": "decode", "spec": {"overlap": "ab_delta"}},
            {"name": "tile", "max_rank": 64, "spec": {"block_size": 32}},
        ],
        "overlaps": [
            {"name": "keep", "kinds": ["linear"], "max_tokens": 8, "overlap": "none"},
            {
                "name": "add",
                "kinds": ["linear"],
                "when": [{"max_tokens": 96}],
                "overlap": "a",
            },
        ],
    }
    path.write_text(json.dumps(data))
    select = plan.DensePlanTable("test", 64).plan_for
    linear, prefill = plan.DenseLoraKind.LINEAR, plan.Phase.PREFILL
    tile = plan.DensePlan(block_size=32)
    # Only the overlap rules split these token buckets.
    assert select(linear, prefill, 8) == select(linear, prefill, 97) == tile
    assert select(linear, prefill, 96) == replace(tile, overlap=plan.Overlap.A)
    assert select(linear, plan.Phase.DECODE, 96).overlap is plan.Overlap.AB_DELTA
    assert select(plan.DenseLoraKind.EMBEDDING, prefill, 96) == tile
    assert (
        plan.DensePlanTable("test", 65).plan_for(linear, prefill, 96)
        == plan._prefill_default()
    )

    grouped = plan.DenseLoraKind.GROUPED_WO_A
    assert select(grouped, plan.Phase.DECODE, 32) == tile
    assert select(grouped, prefill, 32) == plan._mla_plan(prefill)

    data["rows"][0]["spec"]["a_tiles"] = {"SPLIT_K": 4}
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="grouped_wo_a"):
        plan.DensePlanTable("test", 64)

    data["rows"].pop(0)
    data["overlaps"][1]["when"].append({"overlap": "none"})
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=r"add\.when\[1\]"):
        plan.DensePlanTable("test", 64)


def test_grouped_wo_a_plans():
    grouped = plan.DenseLoraKind.GROUPED_WO_A
    decode, prefill = plan.Phase.DECODE, plan.Phase.PREFILL

    default = plan.DensePlanTable("default", 32).plan_for
    assert default(grouped, decode, 13, groups=2) == plan._mla_plan(decode)
    sm90 = plan.DensePlanTable("sm90", 2).plan_for
    assert sm90(grouped, decode, 32).a_tiles["BLOCK_SIZE_N"] == 16
    high = plan.DensePlanTable("sm100", 65).plan_for
    assert high(grouped, decode, 32).a_tiles["BLOCK_SIZE_N"] == 16
    assert high(grouped, decode, 33) == plan._mla_plan(decode)

    select = plan.DensePlanTable("sm100", 64).plan_for
    assert select(grouped, decode, 16, groups=8).a_tiles["BLOCK_SIZE_N"] == 16
    assert select(grouped, decode, 17, groups=8).a_tiles["BLOCK_SIZE_N"] == 64
    # Same token bucket, different pair buckets. Check both cache directions.
    for m, groups, n in ((48, 2, 16), (72, 2, 64), (48, 4, 64), (48, 2, 16)):
        tile = select(grouped, prefill, m, groups=groups)
        assert tile.a_tiles["BLOCK_SIZE_N"] == n and tile.overlap is plan.Overlap.A
    large = replace(plan._mla_plan(prefill), overlap=plan.Overlap.A)
    assert select(grouped, prefill, 97) == select(grouped, prefill, 576) == large
    assert select(grouped, prefill, 577) == plan._mla_plan(prefill)
    for rank, expected in ((32, plan._mla_plan(prefill)), (48, large)):
        table = plan.DensePlanTable("sm100", rank)
        assert table.plan_for(grouped, prefill, 384, groups=8) == large
        assert table.plan_for(grouped, prefill, 385, groups=8) == expected
        assert table.plan_for(grouped, prefill, 576, groups=4) == large


def test_small_prefill_dense_plans():
    linear, prefill = plan.DenseLoraKind.LINEAR, plan.Phase.PREFILL
    select = plan.DensePlanTable("sm100", 64).plan_for
    for k, n, a_width, b_width in ((2048, 12288, 16, 128), (5120, 4608, 64, 64)):
        original = select(linear, prefill, 97, k, n)
        assert original.overlap is plan.Overlap.NONE
        assert original.a_tiles["BLOCK_SIZE_N"] == a_width
        assert original.b_tiles["BLOCK_SIZE_N"] == b_width
        assert "SPLIT_K" not in original.a_tiles
        assert select(linear, prefill, 96, k, n) == replace(
            original, overlap=plan.Overlap.A
        )
        embedding = select(plan.DenseLoraKind.EMBEDDING, prefill, 96, k, n)
        assert embedding.overlap is plan.Overlap.NONE

    for rank, k, n in ((32, 5120, 1280), (48, 4096, 5120), (64, 1280, 16384)):
        select = plan.DensePlanTable("sm100", rank).plan_for
        original = select(linear, prefill, 385, k, n)
        assert original.overlap is plan.Overlap.NONE
        assert original.b_tiles["BLOCK_SIZE_N"] == (128 if n == 1280 else 64)
        small = replace(original, overlap=plan.Overlap.A)
        assert select(linear, prefill, 96, k, n) == small
        large = replace(small, b_tiles={**small.b_tiles, "BLOCK_SIZE_N": 128})
        for m in (97, 384):
            assert select(linear, prefill, m, k, n) == large
