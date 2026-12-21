import sys

import pytest

import sglang.kernels.ops.layernorm.hy4_ihc as hy4_ihc
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def test_ihc_policy_threshold_and_mode_scope():
    try:
        with (
            envs.SGLANG_HY4_IHC_DECODE_POLICY.override("batch"),
            envs.SGLANG_HY4_IHC_PRE_T_THRESHOLD.override(37),
        ):
            hy4_ihc._ihc_policy.cache_clear()
            assert hy4_ihc._ihc_policy() == ("batch", 37)
        with envs.SGLANG_HY4_IHC_DECODE_POLICY.override("typo"):
            hy4_ihc._ihc_policy.cache_clear()
            with pytest.raises(ValueError, match="SGLANG_HY4_IHC_DECODE_POLICY"):
                hy4_ihc._ihc_policy()
    finally:
        hy4_ihc._ihc_policy.cache_clear()

    with hy4_ihc.hy4_ihc_forward_mode(True):
        with pytest.raises(RuntimeError), hy4_ihc.hy4_ihc_forward_mode(False):
            assert not hy4_ihc._ihc_decode_forward.get()
            raise RuntimeError
        assert hy4_ihc._ihc_decode_forward.get()
    assert not hy4_ihc._ihc_decode_forward.get()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
