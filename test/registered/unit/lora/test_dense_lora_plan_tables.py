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

    data["overlaps"][1]["when"].append({"overlap": "none"})
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=r"add\.when\[1\]"):
        plan.DensePlanTable("test", 64)
