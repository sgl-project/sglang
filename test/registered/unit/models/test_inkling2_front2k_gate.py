"""Dispatch gate and fallback of the opt-in two-launch MoE front (SGLANG_INKLING2_MOE_FRONT2K) in Inkling2's
AITER MoE module. Gate logic only (no kernels run); the kernel's own bitwise check needs a ROCm GPU."""

import sys
from types import SimpleNamespace

import pytest

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=20, suite="base-b-test-1-gpu-small-amd-mi35x")

moe = pytest.importorskip("sglang.srt.models.inkling_common.inkling2_moe_aiter")


def _experts(front, front2k):
    return SimpleNamespace(aiter_moe=SimpleNamespace(front=front, front2k=front2k))


def _x(rows):
    return SimpleNamespace(shape=(rows, 4608))


GATE = SimpleNamespace(topk=8, bias=object())


def test_knob_off_state_is_none(monkeypatch):
    monkeypatch.setattr(moe, "_FRONT2K", False)
    assert moe._front2k_state(SimpleNamespace(), SimpleNamespace()) is None


def test_small_batches_keep_the_fused_front_rule():
    assert moe.uses_fused_front(_experts(object(), None), GATE, _x(16))
    assert not moe.uses_fused_front(_experts(None, None), GATE, _x(16))


def test_front2k_rows_only_where_the_layer_covers_them():
    experts = _experts(object(), frozenset(range(65, 513)))
    assert moe.uses_fused_front(experts, GATE, _x(65))
    assert moe.uses_fused_front(experts, GATE, _x(512))
    assert not moe.uses_fused_front(experts, GATE, _x(17))  # between the fronts: AITER's own path
    assert not moe.uses_fused_front(experts, GATE, _x(513))
    assert not moe.uses_fused_front(_experts(object(), None), GATE, _x(128))  # knob off / layer not covered


def test_other_gates_fall_back():
    experts = _experts(object(), frozenset({128}))
    assert not moe.uses_fused_front(experts, SimpleNamespace(topk=4, bias=object()), _x(128))
    assert not moe.uses_fused_front(experts, SimpleNamespace(topk=8, bias=None), _x(128))


def test_spans():
    assert moe._spans({65, 66, 67, 70}) == "65-67, 70"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
