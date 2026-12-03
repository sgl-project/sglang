"""Threshold for the balanced split-KV verify plan.

``SGLANG_ROCM_MUSE_VERIFY_BALANCED_MIN_SEQS`` unset or 0 keeps the built-in threshold
(4 requests at 4 KV heads per rank, 6 at 2). A value from 1 to ``MAX_REQUESTS`` replaces
it for both head counts; negative values and larger ones raise ValueError.
``use_balanced_full`` takes the balanced plan from that threshold up to
``MAX_REQUESTS``. Host-only checks: nothing is launched on the GPU.
"""

import pytest

from sglang.kernels.ops.attention import muse_verify_balanced as mvb
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=10, stage="base-a-jit-kernel-unit", runner_config="amd")

VAR = envs.SGLANG_ROCM_MUSE_VERIFY_BALANCED_MIN_SEQS


def test_unset_keeps_built_in_threshold(monkeypatch):
    monkeypatch.delenv(VAR.name, raising=False)
    VAR.clear()
    assert mvb.balanced_min_seqs(4) == 4
    assert mvb.balanced_min_seqs(2) == 6


def test_zero_keeps_built_in_threshold():
    with VAR.override(0):
        assert mvb.balanced_min_seqs(4) == 4
        assert mvb.balanced_min_seqs(8) == 4
        assert mvb.balanced_min_seqs(2) == 6
        assert not mvb.use_balanced_full(5, 2)
        assert mvb.use_balanced_full(6, 2)
        assert not mvb.use_balanced_full(3, 4)
        assert mvb.use_balanced_full(4, 4)


@pytest.mark.parametrize("min_seqs", [1, 3, 4, 9])
def test_variable_sets_threshold(min_seqs):
    with VAR.override(min_seqs):
        for kv_heads in (2, 4):
            assert mvb.balanced_min_seqs(kv_heads) == min_seqs
            assert mvb.use_balanced_full(min_seqs, kv_heads)
            assert not mvb.use_balanced_full(min_seqs - 1, kv_heads)


@pytest.mark.parametrize("bad", [-1, -6])
def test_negative_rejected(bad):
    with VAR.override(bad):
        with pytest.raises(ValueError):
            mvb.balanced_min_seqs(2)


def test_above_plan_capacity_rejected():
    with VAR.override(mvb.MAX_REQUESTS + 1):
        with pytest.raises(ValueError):
            mvb.use_balanced_full(4, 2)
    with VAR.override(mvb.MAX_REQUESTS):
        assert mvb.use_balanced_full(mvb.MAX_REQUESTS, 2)


def test_upper_bound_unchanged():
    with VAR.override(4):
        assert mvb.use_balanced_full(mvb.MAX_REQUESTS, 2)
        assert not mvb.use_balanced_full(mvb.MAX_REQUESTS + 1, 2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
