import subprocess

import pytest

from sglang.srt.distributed.device_communicators import custom_all_reduce_utils
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def test_hung_p2p_probe_fails_with_actionable_error(monkeypatch, tmp_path):
    # A peer copy stuck in the driver used to block server startup forever,
    # because the probe subprocess ran without a timeout.
    monkeypatch.setenv("SGLANG_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(custom_all_reduce_utils, "_gpu_p2p_access_cache", None)
    monkeypatch.setattr(custom_all_reduce_utils.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(custom_all_reduce_utils.torch.cuda, "device_count", lambda: 2)

    def hung_probe(cmd, **kwargs):
        assert kwargs.get("timeout"), "P2P probe subprocess must have a timeout"
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr(custom_all_reduce_utils.subprocess, "run", hung_probe)

    with pytest.raises(RuntimeError, match="SGLANG_SKIP_P2P_CHECK"):
        custom_all_reduce_utils.gpu_p2p_access_check(0, 1)
    assert not list(tmp_path.glob("gpu_p2p_access_cache_for_*.json"))
