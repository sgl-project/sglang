"""CPU checks for the Kimi K3 replicated shared-expert prefill weights."""

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.models.kimi_k3_amd import moe
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


@pytest.mark.parametrize(
    "enabled,start,layer,expected",
    [
        (False, None, 45, False),
        (False, 45, 45, False),
        (True, None, 1, True),
        (True, 45, 44, False),
        (True, 45, 45, True),
        (True, 45, 92, True),
        (True, 93, 92, False),
    ],
)
def test_shared_expert_replication(monkeypatch, enabled, start, layer, expected):
    monkeypatch.setenv(
        "SGLANG_ENABLE_ROCM_K3_REPLICATED_PREFILL_SHARED_EXPERTS", str(int(enabled))
    )
    key = "SGLANG_ROCM_K3_PREFILL_SHARED_EXPERTS_START_LAYER"
    if start is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, str(start))
    group = object()
    tp = SimpleNamespace(tp_size=2, tp_group=SimpleNamespace(device_group=group))
    monkeypatch.setattr(moe, "get_parallel", lambda: tp)
    gate_up = torch.arange(12, dtype=torch.bfloat16).view(4, 3)
    down = torch.arange(6, dtype=torch.bfloat16).view(3, 2)
    shared = SimpleNamespace(
        gate_up_proj=SimpleNamespace(weight=gate_up.clone()),
        down_proj=SimpleNamespace(weight=down.clone()),
    )
    owner = SimpleNamespace(
        moe=SimpleNamespace(shared_experts=shared, layer_idx=layer),
        _row_front_on=True,
        _prefill_shared_gu_w=None,
        _prefill_shared_dn_w=None,
    )
    calls = []

    def gather(out, x, group):
        calls.append(group)
        out.copy_(torch.cat([x, x + 20]))

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)
    moe.KimiK3MoEHip._build_replicated_prefill_shared_experts(owner)
    assert torch.equal(shared.gate_up_proj.weight, gate_up)
    assert torch.equal(shared.down_proj.weight, down)
    if expected:
        assert calls == [group] * 3
        gate, up = gate_up.chunk(2)
        assert torch.equal(
            owner._prefill_shared_gu_w, torch.cat([gate, gate + 20, up, up + 20])
        )
        assert torch.equal(owner._prefill_shared_dn_w, torch.cat([down, down + 20], 1))
    else:
        assert not calls
        assert owner._prefill_shared_gu_w is None
        assert owner._prefill_shared_dn_w is None
