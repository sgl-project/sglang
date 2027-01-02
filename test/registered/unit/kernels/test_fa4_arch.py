"""FA4's Hopper relative-bias kernel requires NVIDIA CUDA."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.attention.flash_attention_v4 import _legacy_rel_bias_ok
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=1, stage="base-a-jit-kernel-unit", runner_config="amd")


@pytest.mark.parametrize(
    "hip,capability,expected",
    [
        ("7.1", (9, 4), False),
        ("7.1", (9, 5), False),
        (None, (8, 0), False),
        (None, (9, 0), True),
        (None, (10, 0), True),
    ],
)
def test_legacy_rel_bias_requires_cuda(monkeypatch, hip, capability, expected):
    """A HIP device with major 9 must not select the SM90 CuTe kernel."""
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    q = SimpleNamespace(device=torch.device("cuda"), shape=(1, 1, 8, 128))
    bias = SimpleNamespace(shape=(8, 128))
    eligible = _legacy_rel_bias_ok(
        q,
        q,
        q,
        bias,
        rel_bias_presheared=False,
        causal=False,
        window_size=(None, None),
        pack_gqa=None,
    )
    assert eligible is expected


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
